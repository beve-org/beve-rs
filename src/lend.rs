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
//! thread-local slot keyed by its marker name ([`Lend::new`]). A decoder that
//! recognizes the marker takes it ([`take`]), fills it in place
//! ([`Sink::fill`]), and tells the visitor so with `visit_unit`; the visitor
//! then returns what was filled. A decoder that does not look -- another serde
//! format, or a wire shape that takes the element-wise path -- leaves it
//! untouched, and the helper behaves exactly as before. Either way the
//! returned `Vec` is the same: this is a throughput change, never a semantic
//! one.
//!
//! The slot is only ever occupied for the span of one helper call, restored
//! on the way out (an unwind included), and taken at most once: an array of
//! scalars cannot nest another bulk field inside it.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use bytemuck::AnyBitPattern;

use crate::error::{Error, Result};

/// A typed destination, behind a trait object so the decoder needs no type
/// parameter for it.
pub(crate) trait Sink {
    /// Build the destination's `len` values of `value_size` bytes from
    /// `write`, which is called as [`crate::fast::fill_le_vec`] describes: with
    /// consecutive zeroed byte chunks, each a whole number of values, to fill
    /// with their little-endian bytes.
    ///
    /// `value_size` is the width the decoder sized the array by; a destination
    /// of another width refuses it rather than reading a different number of
    /// bytes than the wire holds.
    fn fill(
        &mut self,
        len: usize,
        value_size: usize,
        write: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<()>;
}

/// A destination `Vec<E>`, published to the lending helper through `slot`.
struct VecSink<E> {
    slot: Rc<Cell<Option<Vec<E>>>>,
    scalar_size: usize,
}

impl<E: AnyBitPattern> Sink for VecSink<E> {
    fn fill(
        &mut self,
        len: usize,
        value_size: usize,
        write: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        if value_size != core::mem::size_of::<E>() {
            return Err(Error::Unsupported(
                "lent destination's element width does not match the array",
            ));
        }
        // SAFETY: the lending helpers lend only scalars and `ComplexElement`s
        // (two scalars, layout checked by `assert_complex_layout` before the
        // lend): no padding, and `E: AnyBitPattern` accepts every bit pattern.
        let filled = unsafe { crate::fast::fill_le_vec::<E>(len, self.scalar_size, write) }?;
        self.slot.set(Some(filled));
        Ok(())
    }
}

/// What occupies the slot: the destination and the marker it was lent for.
struct Lent {
    marker: &'static str,
    sink: Box<dyn Sink>,
}

thread_local! {
    static LENT: RefCell<Option<Lent>> = const { RefCell::new(None) };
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

/// A destination lent for the span of one helper call. Dropping it withdraws
/// the lend if no decoder took it.
pub(crate) struct Lend<E> {
    slot: Rc<Cell<Option<Vec<E>>>>,
    previous: Option<Lent>,
}

impl<E: AnyBitPattern> Lend<E> {
    /// Lend a `Vec<E>` of `scalar_size`-byte scalars to whichever decoder
    /// meets `marker` next on this thread.
    pub(crate) fn new(marker: &'static str, scalar_size: usize) -> Self {
        let slot = Rc::new(Cell::new(None));
        let sink = Box::new(VecSink {
            slot: Rc::clone(&slot),
            scalar_size,
        });
        let previous = LENT.with(|lent| lent.borrow_mut().replace(Lent { marker, sink }));
        Self { slot, previous }
    }

    /// Where a filled destination lands, for the visitor to collect.
    pub(crate) fn slot(&self) -> Rc<Cell<Option<Vec<E>>>> {
        Rc::clone(&self.slot)
    }
}

impl<E> Drop for Lend<E> {
    fn drop(&mut self) {
        let previous = self.previous.take();
        // `try_with`: a lend dropped while the thread's locals are being torn
        // down has nothing left to restore.
        let _ = LENT.try_with(|lent| *lent.borrow_mut() = previous);
    }
}

/// Take the destination lent for `marker`, if one is. Taken rather than
/// borrowed, so it is filled at most once.
pub(crate) fn take(marker: &str) -> Option<Box<dyn Sink>> {
    LENT.with(|lent| {
        let mut lent = lent.borrow_mut();
        if lent.as_ref().is_some_and(|l| l.marker == marker) {
            #[cfg(test)]
            TAKEN.with(|t| t.set(t.get() + 1));
            lent.take().map(|l| l.sink)
        } else {
            None
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lend_is_withdrawn_when_its_helper_returns() {
        {
            let _lend = Lend::<u32>::new("m", 4);
        }
        assert!(take("m").is_none());
    }

    #[test]
    fn a_lend_answers_only_its_own_marker_and_only_once() {
        let lend = Lend::<u32>::new("m", 4);
        assert!(take("other").is_none());
        let mut sink = take("m").expect("lent");
        assert!(take("m").is_none());
        assert!(sink.fill(3, 8, &mut |_| unreachable!()).is_err());
        sink.fill(3, 4, &mut |dst| {
            dst.copy_from_slice(&[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
            Ok(())
        })
        .unwrap();
        assert_eq!(lend.slot().take(), Some(vec![1, 2, 3]));
    }

    #[test]
    fn an_inner_lend_restores_the_outer_one() {
        let _outer = Lend::<u8>::new("outer", 1);
        {
            let _inner = Lend::<u8>::new("inner", 1);
            assert!(take("outer").is_none());
        }
        assert!(take("outer").is_some());
    }
}
