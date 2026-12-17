//! A destination the bulk `#[serde(with = ...)]` helpers lend the decoder, so a
//! streamed array payload is read straight into the field's own `Vec`.
//!
//! serde's data model gives a visitor only borrowed or owned *bytes*, so a
//! decoder that cannot lend a slice of its input (the streaming one: a reader
//! has nothing to lend) used to read each payload into a `Vec<u8>` and hand
//! that over, for the visitor to copy into the `Vec<T>` it returns. That is an
//! extra allocation the size of the array and an extra pass over it, per array.
//!
//! Instead, while one of [`crate::typed`] / [`crate::complex_array`]'s
//! `deserialize` functions runs, it lends a typed destination through a
//! thread-local slot keyed by its marker name ([`lend_vec`]). A decoder that
//! recognizes the marker fills it in place ([`fill`]) and tells the visitor so
//! with `visit_unit`; the visitor then returns what was filled. A decoder that
//! does not look -- another serde format, or a wire shape that takes the
//! element-wise path -- leaves it untouched, and the helper behaves exactly as
//! before. Either way the returned `Vec` is the same: this is a throughput
//! change, never a semantic one.
//!
//! The destination lives on the helper's stack frame and the slot holds only a
//! type-erased pointer to it, so a lend costs no allocation: the helpers run
//! for every array under every deserializer, most of which never fill it. The
//! slot is only ever occupied for the span of one helper call, restored on the
//! way out (an unwind included), and taken at most once: an array of scalars
//! cannot nest another bulk field inside it.

use std::cell::Cell;

use bytemuck::AnyBitPattern;

use crate::error::{Error, Result};

/// A chunk writer, called as [`crate::fast::fill_le_vec`] describes: with
/// consecutive zeroed byte chunks, each a whole number of values, to fill with
/// their little-endian bytes.
pub(crate) type Write<'a> = dyn FnMut(&mut [u8]) -> Result<()> + 'a;

/// The destination of one [`lend_vec`] call, type-erased so the decoder needs
/// no type parameter for it.
#[derive(Clone, Copy)]
struct Lent {
    marker: &'static str,
    /// The lending frame's `Cell<Option<Vec<E>>>`.
    dest: *const (),
    scalar_size: usize,
    /// `fill_dest::<E>`, for the same `E` as `dest`.
    fill: unsafe fn(*const (), usize, usize, usize, &mut Write<'_>) -> Result<()>,
}

thread_local! {
    static LENT: Cell<Option<Lent>> = const { Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Lends taken on this thread. A decode that falls back to staging the
    /// payload returns the same values, so only this tells the routes apart.
    static TAKEN: Cell<usize> = const { Cell::new(0) };
}

/// Lends taken on this thread so far.
#[cfg(test)]
pub(crate) fn taken() -> usize {
    TAKEN.with(Cell::get)
}

/// Run `f` with a `Vec<E>` of `scalar_size`-byte scalars lent to whichever
/// decoder meets `marker` next on this thread. `f` receives the cell a filled
/// vector lands in, for its visitor to collect. The lend is withdrawn when `f`
/// returns or unwinds, whether or not a decoder took it.
pub(crate) fn lend_vec<E: AnyBitPattern, R>(
    marker: &'static str,
    scalar_size: usize,
    f: impl FnOnce(&Cell<Option<Vec<E>>>) -> R,
) -> R {
    let dest = Cell::new(None);
    let lent = Lent {
        marker,
        dest: (&raw const dest).cast(),
        scalar_size,
        fill: fill_dest::<E>,
    };
    // `try_with`: while the thread's locals are being torn down there is no
    // slot to publish in, and the helper runs without a lend, as for any other
    // decoder.
    let Ok(previous) = LENT.try_with(|slot| slot.replace(Some(lent))) else {
        return f(&dest);
    };
    let _restore = Restore(previous);
    f(&dest)
}

/// Puts back the lend [`lend_vec`] displaced, on return and unwind alike. So
/// the slot only ever holds the destination of the innermost `lend_vec` frame
/// still running, which is what makes [`fill`]'s dereference sound.
struct Restore(Option<Lent>);

impl Drop for Restore {
    fn drop(&mut self) {
        // `try_with`: past teardown the slot is gone, and nothing can read it.
        let _ = LENT.try_with(|slot| slot.set(self.0));
    }
}

/// Fill the destination lent for `marker`, if one is, with `len` values of
/// `value_size` bytes that `write` produces. Returns `None`, without calling
/// `write`, when nothing is lent for `marker`.
///
/// The first call naming the marker takes the lend, so it is filled at most
/// once. `value_size` is the width the decoder sized the array by; a
/// destination of another width refuses it rather than reading a different
/// number of bytes than the wire holds.
pub(crate) fn fill(
    marker: &str,
    len: usize,
    value_size: usize,
    write: &mut Write<'_>,
) -> Option<Result<()>> {
    let lent = LENT
        .try_with(|slot| match slot.get() {
            Some(lent) if lent.marker == marker => {
                slot.set(None);
                Some(lent)
            }
            _ => None,
        })
        .ok()
        .flatten()?;
    #[cfg(test)]
    TAKEN.with(|t| t.set(t.get() + 1));
    // SAFETY: only `lend_vec` publishes, and its `Restore` keeps the slot to
    // the innermost `lend_vec` frame still running. Whatever runs on this
    // thread while the slot is occupied runs inside that frame's `f`, so
    // `lent.dest` is that frame's live `Cell<Option<Vec<E>>>`, for the `E`
    // `lent.fill` was instantiated with. Clearing the slot above keeps any
    // other caller from reaching it during the fill.
    Some(unsafe { (lent.fill)(lent.dest, lent.scalar_size, len, value_size, write) })
}

/// [`fill`] for a destination of element type `E`.
///
/// # Safety
///
/// `dest` must point to a live `Cell<Option<Vec<E>>>`.
unsafe fn fill_dest<E: AnyBitPattern>(
    dest: *const (),
    scalar_size: usize,
    len: usize,
    value_size: usize,
    write: &mut Write<'_>,
) -> Result<()> {
    if value_size != core::mem::size_of::<E>() {
        return Err(Error::Unsupported(
            "lent destination's element width does not match the array",
        ));
    }
    // SAFETY: the lending helpers lend only scalars and `ComplexElement`s
    // (two scalars, layout checked by `assert_complex_layout` before the
    // lend): no padding, and `E: AnyBitPattern` accepts every bit pattern.
    let filled = unsafe { crate::fast::fill_le_vec::<E>(len, scalar_size, write) }?;
    // SAFETY: the caller's contract. A `Cell` is written through a shared
    // reference, so the visitor's own reference to it may coexist.
    let dest = unsafe { &*dest.cast::<Cell<Option<Vec<E>>>>() };
    dest.set(Some(filled));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fill `marker`'s lend, if any, with `bytes`.
    fn fill_with(marker: &str, len: usize, value_size: usize, bytes: &[u8]) -> Option<Result<()>> {
        fill(marker, len, value_size, &mut |dst| {
            dst.copy_from_slice(bytes);
            Ok(())
        })
    }

    #[test]
    fn a_lend_is_withdrawn_when_its_helper_returns() {
        lend_vec::<u32, _>("m", 4, |_| ());
        assert!(fill_with("m", 0, 4, &[]).is_none());
    }

    #[test]
    fn a_lend_is_withdrawn_when_its_helper_unwinds() {
        let unwound = std::panic::catch_unwind(|| lend_vec::<u32, _>("m", 4, |_| panic!("helper")));
        assert!(unwound.is_err());
        assert!(fill_with("m", 0, 4, &[]).is_none());
    }

    #[test]
    fn a_lend_answers_only_its_own_marker_and_only_once() {
        let got = lend_vec::<u32, _>("m", 4, |dest| {
            assert!(fill_with("other", 0, 4, &[]).is_none());
            fill_with("m", 3, 4, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0])
                .expect("lent")
                .unwrap();
            assert!(fill_with("m", 0, 4, &[]).is_none());
            dest.take()
        });
        assert_eq!(got, Some(vec![1, 2, 3]));
    }

    #[test]
    fn a_lend_refuses_an_array_of_another_width() {
        lend_vec::<u32, _>("m", 4, |dest| {
            let filled = fill("m", 3, 8, &mut |_| unreachable!()).expect("lent");
            assert!(filled.is_err());
            assert!(dest.take().is_none());
        });
    }

    #[test]
    fn an_inner_lend_restores_the_outer_one() {
        lend_vec::<u8, _>("outer", 1, |outer| {
            lend_vec::<u8, _>("inner", 1, |_| {
                assert!(fill_with("outer", 0, 1, &[]).is_none());
            });
            fill_with("outer", 1, 1, &[7]).expect("lent").unwrap();
            assert_eq!(outer.take(), Some(vec![7]));
        });
    }
}
