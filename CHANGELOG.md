# Changelog

This crate follows [Semantic Versioning](https://semver.org/). Dates are the crates.io publication date.

Through 9.x there was one exemption, for the `mat` feature's hdf5-pure version. 10.0.0 removed the coupling that made it necessary, and with it the exemption.

Entries for 4.0.0 and earlier were written after the fact, from the tagged releases and their merged pull requests, so they summarize each release rather than enumerate it. 5.0.0 onward is written as part of the change.

## 11.2.1 - 2026-12-17

Faster bulk-array decoding in `from_reader_streaming`. No API change, and the bytes beve writes and the values it decodes are unchanged.

### Changed

- `from_reader_streaming` reads each `beve::typed::*` and `beve::complex_array::*` array straight into the field's `Vec`, dropping a temporary buffer and a copy per array. A complex array widened to another class (in-memory or streaming) is converted straight into the field too. Decoded values are unchanged. ([#70](https://github.com/beve-org/beve-rs/pull/70))

## 11.2.0 - 2026-11-25

`beve::typed::option` and `beve::typed::vec` gain `usize` and `isize`. No breaking change, and the bytes beve writes are unchanged.

### Added

- `beve::typed::option::{usize, isize}` and `beve::typed::vec::{usize, isize}`, written as typed `u64` / `i64` arrays like `typed::usize`. Naming them before failed to compile with a misleading "module is private" error. ([#69](https://github.com/beve-org/beve-rs/pull/69))

### Changed

- A path to an element the `typed::option` / `typed::vec` helpers lack now fails to compile as "not found" rather than "module is private". ([#69](https://github.com/beve-org/beve-rs/pull/69))

## 11.1.0 - 2026-11-25

Newtype structs and all-`Some` option arrays now decode, and `beve::typed` gains helpers for optional, nested and pointer-width arrays. No breaking change. The bytes beve writes are unchanged, except that a newtype object key, refused before, is now written as its inner key.

### Added

- `beve::typed::option::<scalar>` for `Option<Vec<scalar>>` fields and `beve::typed::vec::<scalar>` for `Vec<Vec<scalar>>` fields: each array is a typed array, an empty one included, encoded and decoded in bulk. Non-empty arrays are the bytes plain serde writes. ([#68](https://github.com/beve-org/beve-rs/pull/68))
- `beve::typed::usize` and `beve::typed::isize`, written as typed `u64` / `i64` arrays (what plain serde writes for a non-empty `Vec<usize>`). ([#68](https://github.com/beve-org/beve-rs/pull/68))
- `beve::field_bytes(bytes, pointer)`: the encoded bytes of the value at a JSON pointer. With `read_typed_slice`, which accepts only a typed array, it checks how a field was written; decoding stays lenient. ([#68](https://github.com/beve-org/beve-rs/pull/68))
- A newtype struct can be an object key; it is written as its inner key. ([#68](https://github.com/beve-org/beve-rs/pull/68))

### Fixed

- Newtype structs did not decode from bytes (`from_slice`, `from_reader_streaming`): the decoders handed a derived newtype visitor the inner value without `visit_newtype_struct`, so `struct Meters(f64)` failed with "expected tuple struct", whether a value, an array element (numeric, complex, string or bool) or a map key. Through `Value` (`from_value`), only map keys were affected. ([#68](https://github.com/beve-org/beve-rs/pull/68))
- An array of `Option`s that were all `Some`, such as `vec![Some(1.0)]`, did not decode: it is written as a typed (or bool, string or complex) array, and the decoders did not read its elements as `Some`. ([#68](https://github.com/beve-org/beve-rs/pull/68))

## 11.0.1 - 2026-11-24

A security fix for the `mat` feature. No API change, and no change to the bytes written for input within the recursion limit.

### Fixed

- **Security: the `mat` converters had no recursion limit, so deeply nested input aborted the process.** They now refuse input nested past `MAX_RECURSION_DEPTH` with `Error::RecursionLimitExceeded`, like the decoders. This affects every `beve_*_to_mat_v73_*` function and `beve-cli to-mat` since 9.0.0. The fix was in [#50](https://github.com/beve-org/beve-rs/pull/50) but never reached main; it landed in [#67](https://github.com/beve-org/beve-rs/pull/67).

## 11.0.0 - 2026-11-20

A major for the deprecated Version 1 type tag only. Everything else is additive or a decoding fix, and nothing beve writes by default changes except an empty `ComplexSlice`.

### Breaking

- The deprecated Version 1 type tag (`0x0E`) now reads its variant index as the compressed SIZE the spec defines, as Glaze writes it. beve 1.x through 4.x wrote a headered number or string there instead, so its data-carrying variants and its unit variants in a sequence (such as a `Vec` of a unit-only enum) no longer decode. The JSON converter does not detect these and may produce wrong output. ([#60](https://github.com/beve-org/beve-rs/issues/60))

### Added

- **`beve::wire`**: the SIZE codec (`write_size`, `read_size`, `size_encoded_len`, `MAX_SIZE`) and header writers for objects, object keys, generic arrays, typed arrays and complex arrays, so a writer can stream a payload too large to hold. Each writes exactly what beve's own encoders write.

### Changed

- An empty `ComplexSlice` (and the `complex_array::*` / `complex::*_array` helpers) now writes a zero-length complex array instead of `05 00`, matching `TypedSlice` and `to_vec_complex_slice`. Both forms still decode. A plain empty `Vec<Complex<T>>` still writes `05 00`.

### Fixed

- `skip_value`, `from_field` and `from_field_slice` sized a `bf16` as 1 byte instead of 2, so a document containing one desynchronized. ([#58](https://github.com/beve-org/beve-rs/issues/58))
- Decoders read an aligned typed array as a boolean array and desynchronized, and accepted the undefined kinds 3 through 7 of that category and padding as wide as an element. `read_typed_slice` and `read_typed_slice_from_reader` now read aligned arrays too. ([#59](https://github.com/beve-org/beve-rs/issues/59))
- Decoders read an aligned complex array (complex kind 2, which Glaze writes) as a single complex value and desynchronized, and accepted the undefined kinds 3 through 7.

## 10.0.1 - 2026-10-26

Dependency update only. No API change and no change to the bytes written.

### Changed

- The `mat` feature moves to **hdf5-pure 0.47** (was 0.41). No beve API change and no change to the bytes written: 86,400 conversions (40 payload shapes, the full cross product of every `MatV73Options` setting, both root bindings) were run under both versions and compared byte for byte, error strings included. All are identical. Upstream's changes in between are read-side, in-place editing, or names beve never uses; the `mat` policy enums are unchanged, so there is nothing new to mirror.

## 10.0.0 - 2026-08-29

A major for the `mat` feature only. `hdf5-pure` is no longer part of beve's public API, which retires the semver exemption above: beve's version of it is now beve's business, and a consumer of both crates is free to pick its own. Nothing about the `.mat` files beve writes changes: 1344 conversions — every payload class against every option setting and both root bindings — were run under 9.0.2 and under this release and compared byte for byte, error strings included. All are identical. A persisted `MatV73Options` also serializes identically across the two, so a stored 9.x configuration still loads. A default (mat-off) build is untouched.

### Changed

- **The `mat` option enums are beve's own.** `Compression`, `InvalidNamePolicy`, `NullPolicy`, `UnsupportedPolicy`, `OneDimensionalMode`, `RowMajorPolicy` and `LibVer` were re-exports of hdf5-pure's types, which put another crate's types in `MatV73Options`'s public fields. They are beve's own types now, with the same names, the same variants and the same meanings; `MatV73Options::to_pure` is the single place the two vocabularies meet.

  The names still resolve and still construct, so `MatV73Options { null_policy: NullPolicy::Omit, ..Default::default() }` compiles unchanged. **Breaking** in two ways: the types are no longer *the same type* as hdf5-pure's, so code that handed a `beve::Compression` to an hdf5-pure API needs `hdf5_pure::mat::Compression` there instead; and `beve::LibVer` no longer carries the inherent items it inherited from the re-export — `LATEST`, `WRITER_DEFAULT`, `WRITER_OLDEST`, `name()` and `from_superblock_version()` are gone. Name the variant you want (`LibVer::V114` for `LATEST`), or reach for `hdf5_pure::LibVer` if you need the rest. They describe hdf5-pure's writer and its *read* path, neither of which is beve's to state, so they were not mirrored; ask if you want them back, since adding them later is not breaking.

- **Breaking: `beve::mat::StringClass` and `beve::mat::EmptyMarkerEncoding` are gone.** Both were re-exported but named nothing a beve caller could set: `MatV73Options` pins `string_class` to the modern MATLAB `string` class and leaves the empty marker at the encoding beve has always written. They were surface with no meaning behind it.

- **Breaking: `From<hdf5_pure::Error>` and `From<hdf5_pure::FormatError>` for `beve::Error` are gone.** Neither was reachable from beve's own code — the `mat` path converts through `MatError` — and a public `From` impl naming an hdf5-pure type is exactly the coupling this release removes. Errors from hdf5-pure still arrive as `Error::MessageOwned` with the same text.

- **A stored `MatV73Options` keeps loading after the struct gains a field.** `MatV73Options` is `Serialize`/`Deserialize` so a configuration can be persisted, but every field was required on the way back in, so adding one broke every blob written before it. That already happened: `libver` arrived in 6.0.0, and a configuration stored under 5.x has failed to load ever since with "missing field `libver`". Such a blob loads again, and `#[serde(default)]` now sits on the struct rather than on each field, so the next addition cannot repeat it.

  What is written is byte-for-byte unchanged — this is a deserialize-side attribute. The trade is that a truncated or hand-written blob missing a field no longer fails on it; it loads under that field's default.

- **Adding a policy variant is now a compile error rather than a runtime refusal.** Matching on the upstream `#[non_exhaustive]` enums forced `_` arms, so an unhandled policy failed at conversion time with "unrecognized null policy". The enums are beve's own now, so those arms are gone and the four match sites spell out every variant they refuse. This binds beve's own additions; a variant added *upstream* is unreachable until it is mirrored here by hand. That is the one real cost of the decoupling, and it is cheap — beve only writes MAT files, and the write-side policy set has been stable across ten upstream releases.

## 9.0.2 - 2026-08-29

A security fix, found by the fuzz targets this release adds. No API change.

### Fixed

- **Security: decoding into `Value` sized an allocation from an untrusted element count.** `Value`'s sequence visitor passed the wire's count straight to `Vec::reserve`, so a nine-byte document claiming 2^40 elements asked for 35 TB. As with the recursion limit in 9.0.0, this is not an ordinary parse failure: `Vec` answers an impossible request by **aborting** the process, so no `Result` carries it and `catch_unwind` cannot contain it.

  Reserves now clamp to `MAX_PREALLOC_BYTES` (8 MiB), the ceiling the bulk-array markers have used since 7.3.0. Only the up-front reserve is capped — a genuinely large array still grows to whatever elements actually arrive — so no valid document decodes differently. Upgrade if you decode untrusted input into `beve::Value`.

  The ceiling is per-reserve, not per-decode, so nested arrays still stack it up to `MAX_RECURSION_DEPTH` levels: roughly 1 KB of input can reach 1 GiB. That is bounded and does not abort, but a global budget is not in place.

### Changed

- **The test suite gains libFuzzer targets and drops proptest.** `fuzz/` holds two targets: arbitrary bytes into the slice decoders, asserting no panic and bounded allocation, and a generated value through every encoder/decoder pairing. Their bodies are shared with `tests/fuzz_seeds.rs`, which replays the committed seed corpus on stable in every `cargo test`, so a crash found on nightly becomes a permanent regression test. The dev-dependency tree loses 37 crates.

## 9.0.1 - 2026-08-28

Development tooling only. No code, API, or output changes.

### Changed

- **The benchmarks move from criterion to [benchit](https://crates.io/crates/benchit).** The dev-dependency tree loses 51 crates — clap, plotters, rayon, crossbeam, wasm-bindgen/web-sys, regex, ciborium and walkdir among them — and gains one with no dependencies of its own.

  Nearly every benchmark group here is a paired A/B: a bulk reader against the serde path, `#[serde(with = ...)]` against the unannotated field. criterion runs case A to completion before case B, which puts whatever frequency scaling and thermal drift happened in between onto the ratio; benchit interleaves a group's cases in rounds and reports the median and interquartile range of the per-round paired ratios.

- **`serde`, `half`, and `bytemuck` are dropped from `[dev-dependencies]`.** All three are normal dependencies and so were already in scope for tests and benches; the second listing only duplicated a version and feature set that could drift out of step with the real one.

- **Encode and decode benchmarks are separate groups.** A benchit group's ratio column is relative to its first case, so mixing the two made rows compare a decode against an encode. `numeric_arrays_f64`, `complex_arrays_f64`, `bool_arrays`, `string_arrays` and `large_vecs_{n}` are now `.../encode` and `.../decode` pairs. The roundtrip groups, which hold exactly one of each, are unchanged.

- **`[profile.dev]` turns off incremental compilation and trims debuginfo** to `line-tables-only`, with dependency debuginfo off entirely, which keeps a development `target/` small. Panics and backtraces keep their file and line numbers, and `RUSTFLAGS="-C debuginfo=2"` restores the rest. Cargo ignores a dependency's profile settings, so this reaches only work in this repository.

## 9.0.0 - 2026-08-27

A major for a security fix. The decoders had no recursion limit, so nested input aborted the process — a Rust stack overflow **aborts** rather than unwinding, so no `Result` carries it and `catch_unwind` cannot contain it. Input nested past `beve::MAX_RECURSION_DEPTH` (128) is now refused with the new `Error::RecursionLimitExceeded`, and `Error` is `#[non_exhaustive]`; that is what makes the release major, since an exhaustive `match` on it no longer compiles.

The `mat` feature also moves to hdf5-pure 0.41, with no change to the bytes it writes.

### Changed

- The `mat` feature moves to **hdf5-pure 0.41** (was 0.39). No beve API change and no change to the bytes written: twenty-one payload shapes were converted under both versions and compared byte for byte — scalars, numeric and complex arrays, bools, strings and string arrays, empty typed and generic arrays, `null`, a row-major matrix, a struct, a nested object, a mixed cell array, a workspace-object root, and the deflate/`V110` chunked writes among them. All twenty-one are identical.

  Upstream's breaking changes do not reach beve. The new refusals, the `AttrValue` widening, and 0.41's change to how a variable-length string attribute reads back are all read-side; beve only writes, and the `AttrValue::VarLenAsciiArray` → `VarLenAsciiCharArray` rename is a variant beve never names — the struct-field attribute written through it keeps the same bytes. beve converts hdf5-pure errors through `Display` rather than matching on them, so the new `Error::NotAGroup`/`NotANamedDatatype` are outside its surface. The option enums it re-exports (`Compression`, `NullPolicy`, `LibVer`, ...) are unchanged, the transitive dependency set is unchanged, and the declared MSRV stays 1.96.1. The bulk of these two releases is write-gathering, free-space reuse, read-write-session correctness and dense attribute storage, which the `mat` path — a single-pass build and `finish` — does not go through; `MatV73Options::libver` still pins `LibVer::V18`, so MATLAB still loads what beve writes.

  If you depend on hdf5-pure directly as well, move to 0.41 in step with this release — beve's public API is typed by the re-exported enums, so the versions must agree.

- **A `.mat` walk failure keeps its `Error` variant.** Converting a BEVE object or array walks its members inside a `MatBuilder` closure, whose signature admits only hdf5-pure's `MatError`, so a beve error raised there had to cross into hdf5-pure and back. It crossed as `MatError::Custom(e.to_string())` and came back as `Error::MessageOwned` — the error was flattened to a string and rebuilt on a round trip that never leaves this crate, and a caller that could have matched `Error::Eof` got text instead.

  It now crosses as `MatError::Source`, which 0.40 added for exactly this, and is downcast back on the way out. A truncated payload inside a struct field reports `Error::Eof` where it reported `Error::MessageOwned("unexpected end of input")`. **The message is unchanged** — both `MatError` variants print the inner error bare — so only a caller matching on the variant sees a difference, and what it sees is the variant it wanted. Errors from hdf5-pure itself still arrive as `Error::MessageOwned`, as before.

### Fixed

- **Security: the decoders had no recursion limit, so nested input aborted the process.** Nesting is declared by the input, not by the destination type, so a decoder without a ceiling recursed as far as an attacker asked. This is not an ordinary parse failure: a Rust stack overflow **aborts** rather than unwinding, so no `Result` carries it, `catch_unwind` cannot contain it, and a server decoding an untrusted body loses every other connection it was serving along with the request that caused it.

  Reproduced at 40 KB — `[0x05, 0x04]` repeated 20,000 times, i.e. nested empty generic arrays — against a REPE gateway, where one unauthenticated request killed the process and the server co-hosted with it. On a 2 MiB stack the threshold was about 8 KB of input, so no body-size limit a caller would plausibly set could have helped.

  Input nesting past `beve::MAX_RECURSION_DEPTH` (128, matching `serde_json`) is now refused with the new `Error::RecursionLimitExceeded`. Every path that walks a value is bounded on the same counter: `from_slice`, `validate_slice`, `from_reader_streaming`, `from_field`, `skip_value`, and both JSON converters, and all of them report the refusal as that one variant.

  `from_field` is the one place the ceiling is not also a bound on the whole document: navigating a JSON Pointer is a loop rather than recursion, so it costs no stack, and the decode that follows is bounded from the pointer's target. A document nested past the ceiling can still be navigated, and a shallow subtree of it decoded.

### Breaking

- **`Error` has a new variant, `RecursionLimitExceeded`, and is now `#[non_exhaustive]`.** An exhaustive `match` on `Error` no longer compiles; add a wildcard arm. The variant is what makes the fix above actionable — a caller that could not distinguish "nested too deep" from any other decode failure could not answer the request with a 400 rather than a 500. `#[non_exhaustive]` lands in the same release so that the next variant costs downstream nothing.

- **`beve_slice_to_json` and `json_slice_to_beve` now bound nesting at 128 rather than 256.** They already had a private ceiling, but at a different value from the one the decoders now enforce, which left the crate giving two answers to "how deep may input nest" — a document one path accepted and another refused. Worse in one direction: `json_slice_to_beve` would emit a 200-deep document that `from_slice` then aborted the process on. Documents nested 129–256 deep that previously converted are now refused.

## 8.0.0 - 2026-08-17

A major, for one reason: the bulk complex-array helpers took an unconstrained `T` and checked it with `size_of` and `align_of` at run time, which cannot express what reading a type as raw bytes actually requires. They now take `ComplexElement`, an unsafe trait carrying that promise, and name the component class in the bound.

### Added

- **`beve::ComplexElement`**, an unsafe trait declaring that a type is exactly two contiguous `Component` scalars, real part first, with no padding and every byte initialized. Implemented for `beve::Complex<T>` at every scalar BEVE encodes.

- **The `num-complex` feature**, adding `ComplexElement` for `num_complex::Complex<T>` at each of the twelve scalars with a bulk helper. The orphan rule means these impls can only ship from this crate, so a caller cannot supply them; for the same reason the feature turns on `num-complex/bytemuck` (the `AnyBitPattern` the bulk decode requires) and `num-complex/serde` (the `Serialize`/`Deserialize` the `complex_array::*` modules take on top of `ComplexElement`). Without those, the feature would compile and then fail at every use site.

  The dependency is `num-complex = "0.4.1"`, not `"0.4"`: the `bytemuck` feature did not exist in 0.4.0, so a consumer locked there — or any `-Z minimal-versions` job — would fail at resolve time with no way forward.

### Changed

- **Breaking: `beve::complex::*_array` and `beve::complex_array::*` require `T: ComplexElement<Component = <scalar>>`.** Both families reinterpret a caller's `&[T]` as `&[Complex<scalar>]` and read `size_of_val` bytes out of it. The old guard was `size_of` plus `align_of`, and neither can see padding, field order, or whether a byte is initialized at all.

  Two things that used to compile now do not, and both were bugs:

  - **A padded type was undefined behavior.** `#[repr(C)] struct { re: i16, tag: u8 }` is size 4, align 2 — identical to `Complex<i16>` — so it passed both asserts, and the encoder read its uninitialized padding byte and wrote it into the output. That is UB plus an uninitialized-memory disclosure into a file or over a socket. The same hole let a pointer-bearing `T` write ASLR'd addresses, wherever its width and alignment happened to match the component class in use.
  - **A same-width class crossed silently.** `complex::f32_array` accepted pairs of `i32`, since the two have the same size and alignment, and produced a file whose readers saw `1.4e-45`. `Component` is now part of the bound, so this is a type error.

  Migration: `beve::Complex<T>` and, with the new feature, `num_complex::Complex<T>` work unchanged. For your own complex type, add `unsafe impl beve::ComplexElement for MyIq { type Component = f32; }` — the `unsafe` is the point, since the layout promise is yours to make. No other trait is required; `ComplexElement` has no supertrait, so a non-`Copy` element compiles as before. A genuinely complex-shaped type keeps working once that impl is added; a padded or wrong-class one was already broken.

  Size and **alignment** remain as run-time backstops against a wrong `unsafe impl`. Alignment is not implied by the rest of the contract: `#[repr(C, packed)] struct { re: f64, im: f64 }` has no padding, puts the real part first and initializes every byte, yet drops to align 1 where the `&[Complex<f64>]` these helpers build needs align 8. The safety contract now states the alignment requirement, and the assert covers empty slices too — the reference is built before any emptiness check and must be aligned at length zero.

  No wire, format, or behavior change. `ComplexSlice` and `read_complex_slice` are untouched — they were never generic over a caller's type and so never had the hole.

- The declared **MSRV moves to 1.96.1** (was 1.89). Both the default and `--all-features` builds check clean on that toolchain; the CI MSRV job pins it.

## 7.3.0 - 2026-08-17

A minor: no signature in the public API changes. A `beve::complex_array::*` field now decodes a complex array whose component class differs from its own, where it returned `Error::Mismatch` — a loosening that brings the annotated field in line with the unannotated one, and 34x faster than the element-wise path it replaces. An element count on the wire can no longer abort the process through a `beve::typed::*` or `beve::complex_array::*` field. And the `mat` feature moves to hdf5-pure 0.39, a minor under the exemption above, which makes a complex `.mat` write about 1.8x faster and leaves the bytes it writes unchanged.

### Changed

- The `mat` feature moves to **hdf5-pure 0.39** (was 0.35; 0.37 was never published). No beve API change, and — unlike the last two moves — no change to the bytes written: every payload shape checked is byte-identical to 7.2.0, numeric and complex arrays, strings, structs, cell arrays, matrices, empty values, `null`, workspace-object roots, and the compressed (chunked) writes among them, with the same shapes, datatypes and attributes reading back.

  What you gain is speed. A complex `.mat` write is about 1.8x faster end to end, since beve writes through `MatBuilder`'s complex writers and 0.36 rewrote them: one million `Complex<f64>` convert in 1.8 ms where they took 3.3 ms, and one million `Complex<i16>` in 0.9 ms where they took 1.6 ms. A real array is unchanged at 1.3 ms, as expected. 0.38 also cut what a write allocates — a deflated write by about thirty-five fold — which the `mat` path inherits without naming it.

  Upstream's breaking changes do not reach beve. It converts hdf5-pure errors through `Display` rather than matching on them, so the removed variants (`FormatError::NoDataAllocated` in 0.39, four more in 0.38) are outside its surface; `CompoundTypeBuilder::build` returning a `Result`, `FormatError::ShapeDataMismatch`'s narrowed field, and the removed `parallel` feature are all names beve never uses. The option enums it re-exports (`Compression`, `NullPolicy`, `LibVer`, ...) are unchanged, and the declared MSRV stays 1.89. The bulk of 0.39 is chunked-write, scale-offset and fill-value correctness against the reference C library, which matters for files other tools wrote rather than for what this crate emits — `MatV73Options::libver` still pins `LibVer::V18`, so MATLAB still loads what beve writes.

  If you depend on hdf5-pure directly as well, move to 0.39 in step with this release — beve's public API is typed by the re-exported enums, so the versions must agree.

- **`beve::complex_array::*` decodes a complex array whose component class differs from the field's**, instead of rejecting it. A complex `i16` array read into a `Vec<Complex<f32>>` field is converted in one pass over the payload; class pairs the bulk path cannot convert correctly fall back to the element-wise path rather than erroring.

  This is a behavior change: those pairs now decode where they returned `Error::Mismatch`. The annotated field was disagreeing with the unannotated one, which already accepted the same bytes and converted them, so `#[serde(with = ...)]` — documented as a throughput change — was quietly a semantic one too. Anything relying on the old strictness as a schema check now needs its own check. Nothing relying on decoded *values* changes: the element-wise path is the oracle the bulk path is now tested against, class by class and length by length.

  Integer destinations keep their range checking. The element-wise path refuses a float component into an integer and rejects an out-of-range one, so the bulk path routes those to it rather than truncating or wrapping. Both decoders are covered, the streaming one included; it cannot rewind, so it decides from the parsed header whether to bulk-read at all, and a unit test pins that predicate to the converter over every encodable class pair. A lone complex *value* is still not a complex array of one, through either decoder.

  `beve::read_complex_slice` is unchanged and still rejects a class other than the `T` you name: naming `T` is that function's whole interface, so it is taken as an assertion. Decode through serde if you want the conversion.

  Measured on a 125 MiB capture: a complex `i16` payload into `Vec<Complex<f32>>` goes from 35 ns/sample to 1.0 ns/sample (34x), and the same-class `f32` case from 9.5 to 0.6 (14x). Both land within about 25% of a plain `memcpy` of the same bytes, so what is left is memory bandwidth.

### Fixed

- **An element count on the wire can no longer abort the process.** The `beve::typed::*` and `beve::complex_array::*` visitors sized their result `Vec` from a sequence's `size_hint`, which is a length field off untrusted input: a 27-byte message claiming 2^55 elements reached `Vec::with_capacity`, which aborts rather than returning an error. The reserve is now capped — the same 8 MiB ceiling the streaming reader already put on a raw payload read — and the fill grows as elements actually arrive. Reachable in 7.2.0 through `from_reader_streaming` with a `beve::typed::*` field whose class differs from the wire's; the element-wise fallback above would have opened the same door for `beve::complex_array::*` and for `from_slice`.

## 7.2.0 - 2026-08-13

A minor: the new `From` conversions are additive API, and everything else is a speedup, a fix, or internal. `ComplexSlice` writes a complex array in one bulk copy, 85x faster to encode with byte-identical output. Three pre-existing bugs are fixed, all of them the same mis-sizing of a `Complex<bf16>` payload — which is why a `bf16` complex could not be written by the streaming serializer, read back by the streaming deserializer, or skipped past by `from_field`.

### Added

- `Number` converts from every primitive integer and float with `From`, so `Value::Number(1i64.into())` compiles. Building a `Value` by hand no longer means naming the variant and picking the right one — `Number::I64(1)` versus `Number::U64(1)` versus `Number::F64(1.0)` — which is friction that lands hardest in tests and repro cases. Signedness follows the type rather than the magnitude, so `1u8` becomes `U64`; a 128-bit value that still fits 64 bits takes the unboxed variant, the same narrowing `Key` already does.

- `Value` converts from `Number`, and from `usize` and `isize`. It already accepted every other primitive integer and float.

### Changed

- **`ComplexSlice` writes a complex array in one bulk copy** instead of a `serialize_element` per value. Both families of complex-array helpers route through it, so a field using either gets the speedup with no code change: the `beve::complex::*_array` `serialize_with` helpers, and the encode half of the `beve::complex_array::*` `serde(with)` helpers. Encoding 4096 `Complex<f64>` goes from 110 µs to 1.3 µs, matching the bulk *reader* it now mirrors; the win scales with the array, and on a multi-gigabyte payload it is the difference between an encode that is CPU-bound and one that is memcpy-bound.

  The bytes are unchanged. Three cases keep the element-wise path deliberately: human-readable formats still see a portable sequence, big-endian targets still convert per scalar, and an **empty** slice still encodes as a generic empty array rather than becoming a zero-length complex array — consumers that read the element type off the header, the MATLAB export among them, can tell those apart.

- `Value`'s numeric `From` impls delegate to `Number`'s instead of restating them, so the two cannot drift about which variant a primitive lands in. No existing conversion changes.

- Internal only, no API change: the complex-array marker table is now one table rather than two. There were two `complex_array_tag` functions with the same name and the same `Option<(u8, u8, usize)>` signature, keyed on the same marker strings, whose third element meant different things — one the width of a whole complex value, the other the width of one component. Swapping one for the other would have compiled silently and produced a document off by a factor of two in either direction. The writers now get the doubled width from `complex_elem_bytes` instead, which lets both directions share the single table, and the `serde(with)` helpers name the marker constants rather than repeating the string literals.

- A complex-array payload that is not a whole number of elements is now an `Error::Mismatch` in both serializers rather than a `debug_assert` that vanishes in release, where the SIZE prefix would have truncated it and the reader would have read the remainder as the next sibling value.

### Fixed

- **`Complex<bf16>` can be written by the streaming serializer.** It sized a complex payload as `(1 << byte_code) * 2`, which is right for every width except `bf16` — 2 bytes wide but byte code 0 — so `to_writer_streaming` rejected every `Complex<bf16>`, single or array, as `Mismatch("invalid complex payload size")`. Both writers now share `complex_elem_bytes`. The buffered serializer was never affected.

- **Half-float complex values can be read back by the streaming deserializer.** `from_reader_streaming` refused byte codes 0 and 1 with `Unsupported("unsupported complex float width")`, so a `Complex<f16>` or `Complex<bf16>` that `from_slice` decoded without complaint could not be decoded from a reader. It now decodes the same four float widths the slice deserializer always has.

- **`from_field` can read past a `Complex<bf16>`.** `skip_value` sized a complex payload with the generic `1 << byte_code` scalar width, which is 1 byte for `bf16` — 2 bytes wide at byte code 0 — so it advanced half the payload and left the reader misaligned. Every field after a `bf16` complex was then garbage: `from_field` returned `Eof` past an array, or an `InvalidType` on a key that was no longer a key, for a document `from_slice` decoded correctly. Only `bf16` was affected; `f16` shares the 2-byte exception but happens to match the generic formula at byte code 1.

  The width rule now lives in one place, `header::complex_component_bytes`, which both serializers and all three readers share. It had been written out three times — once in `ser.rs`, correctly; once in `json.rs`, correctly; and once in `field.rs`, wrongly — with nothing tying the copies together.

## 7.1.0 - 2026-08-10

A minor under the hdf5-pure exemption above. No beve API change and no change to what the output means. The `.mat` bytes do change for a value that interns objects under `#refs#` — a cell array or a struct — since each interned object now carries the `H5PATH` attribute MATLAB writes; everything else is byte-identical to 7.0.1.

### Changed

- The `mat` feature moves to **hdf5-pure 0.35** (was 0.34). No beve API change, but the bytes change for some values: every object a `.mat` write interns under `#refs#` — the elements of a cell array, the fields of a struct — now carries the `H5PATH` attribute MATLAB writes on its own, which hdf5-pure wrote on none. Output that interns nothing, such as a numeric array or an empty array, is byte-identical to 7.0.1; output that interns grows by 59 bytes per interned object. Files written by earlier versions still read, and the on-disk format is unchanged — `MatV73Options::libver` still pins `LibVer::V18`, so MATLAB still loads what this crate writes.

  Upstream's two breaking changes do not reach the BEVE walker. `beve::mat` deliberately does not mirror `empty_sequence_policy`, so the empty-cell-array change (`0x1` to `0x0`) applies only to hdf5-pure's serde writer; beve reads the shape out of the BEVE document instead of choosing it. And beve's cell arrays already took the orientation `one_dimensional_mode` asked for, so upstream giving cells that option changes nothing here — verified by comparing shapes across both versions.

  If you depend on hdf5-pure directly as well, move to 0.35 in step with this release — beve's public API is typed by the re-exported enums, so the versions must agree.

- The README no longer claims a MATIO-based oracle validates the `mat` output. That oracle was real until the `.mat` path moved to hdf5-pure, which removed the build wiring for it; the claim outlived it. What the limit actually is — MATLAB `string` coverage is structural, against MATLAB-generated fixtures — is unchanged and still documented. Repo hygiene only: the dead `tests/cpp/matio_oracle.cpp` and the system packages CI installed for it are gone too.

## 7.0.1 - 2026-08-10

Documentation only. No code, API, or output changes.

### Fixed

- [docs.rs](https://docs.rs/beve) documents the `mat` module. docs.rs builds a crate with its default features, and `mat` is off by default, so the entire MATLAB export API — `MatV73Options`, `RootBinding`, the re-exported option enums, and the conversion functions — was missing from the published documentation through 7.0.0. The crate now sets `all-features = true` for its docs.rs build. The `mat` module also says which feature it needs, which is otherwise not visible from the rendered page.

## 7.0.0 - 2026-08-10

A major rather than a minor, despite the hdf5-pure exemption above: the exemption covers the dependency coupling, and this release also breaks beve's own surface. `MatV73Options` gains a public field, `compression` stops working until `libver` is raised, and the bytes written change.

### Added

- `MatV73Options::libver` selects the newest HDF5 on-disk format a MAT file may use, defaulting to `LibVer::V18`. `LibVer` is re-exported from hdf5-pure alongside the option enums. **Breaking** for a caller who builds `MatV73Options` with a struct literal that names every field; `..Default::default()` is unaffected.

### Changed

- The `mat` feature moves to **hdf5-pure 0.34** (was 0.33).

  If you depend on hdf5-pure directly as well, move to 0.34 in step with this release — beve's public API is typed by the re-exported enums, so the versions must agree.

- **Breaking:** an empty array is written as MATLAB `0x0` rather than `0x1`. `0x0` is MATLAB's canonical empty and what MATLAB itself overwhelmingly writes; an empty vector has no orientation for `OneDimensionalMode` to preserve, and the difference is visible, since `[[], 1]` is `1` where `[zeros(0, 1), 1]` is a dimension mismatch.

- **Breaking:** `Compression` now requires `libver = LibVer::V110`, and is refused with an error naming the option otherwise. Compression needs chunked storage, whose chunk indices arrived in HDF5 1.10, so it cannot hold against the new 1.8 default. The pair is refused rather than resolved either way: dropping the compression loses what was asked for, and raising the format silently produces a file MATLAB cannot `load`.

### Fixed

- **MAT files beve writes now load in MATLAB.** Output is written in the HDF5 1.8 format instead of 1.10, so `load` accepts it. A version 3 superblock is an HDF5 1.10 addition and MATLAB's MAT v7.3 loader refuses one — even on releases whose own libhdf5 reads it without difficulty — so every file beve produced through 6.1.0 failed to `load`, typically as "Not a binary MAT-file". Files remain readable by h5py, `h5dump`, and hdf5-pure as before, and `MatV73Options::libver` takes the old format back.

- A build of the published crate no longer warns `Failed to build Glaze interop helper` when no C++23 compiler is present. The C++ test fixtures under `tests/cpp/` were shipping in the `.crate` while the Glaze headers they `#include` were not, so `build.rs` tried to compile them and failed on every such downstream build rather than skipping them, as it already does when the sources are absent. `tests/cpp/` is now excluded from the package.

## 6.1.0 - 2026-08-03

### Changed

- The `mat` feature moves to **hdf5-pure 0.33** (was 0.31). The conversion API, the re-exported option enums, and the files beve writes are all unchanged. What you gain is better error text: 0.32 gave HDF5's descriptive types (`Datatype`, `Filter`, `Layout`, ...) a `Display` that reads as HDF5 rather than as a Rust value.

  If you depend on hdf5-pure directly as well, move to 0.33 in step with this release — beve's public API is typed by the re-exported enums, so the versions must agree.

### Added

- A documented versioning policy for the `mat` feature's hdf5-pure dependency: an hdf5-pure move ships as a beve minor version, not a major. (Retired in 10.0.0, which removed the coupling behind it.)

## 6.0.0 - 2026-07-30

### Changed

- **Breaking:** the `mat` feature moves to **hdf5-pure 0.31** (was 0.30). The conversion API is unchanged, and so are the option enums this crate re-exports (`Compression`, `NullPolicy`, ...), but beve's public API is typed by them, so a caller who enables `mat` and also depends on hdf5-pure directly must move to 0.31 for a single major version to resolve. 0.31 fixes attribute round-tripping: an attribute reads back as the variant it was written from, `repack` no longer re-encodes the attributes it copies, and an empty-string attribute is written with a datatype libhdf5 accepts (a single one previously made every attribute on that object unreadable to the C library). Files beve wrote with earlier versions still read.

## 5.0.2 - 2026-07-30

### Fixed

- A map whose body does not match the header written ahead of it is now caught at `end`, closing the gap 5.0.1 left open when it added the same guard for structs. A known-length map writes its entry count into the header on the first key and can never revise it, so a `len` that disagrees with the body leaves a header promising entries the reader never finds. Serde's own container impls always declare an honest `len`; a hand-written `Serialize` typically gets here by declaring `Some(collection.len())` and then filtering entries out of the loop.

  Note one case that changes from valid output to an error: declaring entries and then writing none previously emitted a well-formed empty object, because the no-keys-written fallback writes its own zero-count header and never consulted the declared length. That was the same mistake getting a pass on an accident of the empty-map path, and it corrupts as soon as one entry survives the filter.

- A key with no value following it is also reported. `serialize_key` has already written key bytes, so a missing `serialize_value` leaves half an entry on the wire. This one corrupts unknown-length maps (`serialize_map(None)`) too, where the count is patched afterwards from the number of *values* and so cannot account for the orphan (#36).

## 5.0.1 - 2026-07-30

### Fixed

- **`#[serde(skip_serializing_if = ...)]` works again.** 5.0.0 made `SerializeStruct::skip_field` return `Unsupported` on both struct serializers, so serializing a struct failed whenever such a field was actually skipped. (A value whose predicate was false still encoded, which is what let the regression through: the attribute alone is harmless, only the skip fails.) The premise was wrong: serde's contract is that the `len` given to `serialize_struct` is "the number of data fields that will be serialized", excluding skipped ones, and `serde_derive` honors it, emitting that count as `... + if skip_serializing_if(&field) { 0 } else { 1 }` per field. The object header is therefore already correct by the time a skip is reported, so `skip_field` is a no-op, as it is in every other format. (The 5.0.0 note claiming serde's derive never calls `skip_field` was also wrong; it does.)

  Struct *variants* were never affected, because neither variant serializer overrode `skip_field`. 5.0.0 accepted a skipped field inside `Enum::Variant { .. }` while rejecting the identical field on a plain struct.

- A struct whose body does not match the `len` it declared is now caught at `end`, with a message naming both counts, instead of writing an object header that promises a field the reader never finds. This is the corruption 5.0.0 was reaching for; verifying the tally catches over- and under-declaring alike without breaking the derive, and only a hand-written `Serialize` can trip it. Maps are not covered by this guard: a hand-written `serialize_map(Some(n))` that writes a different number of entries still produces a document `validate_slice` rejects (#35).

## 5.0.0 - 2026-07-30

BEVE **Version 2** compliance. Variants are now ordinary values, and the crate writes exactly what `serde_json` writes.

### Breaking: the wire format for enums changed

This affects every caller, including those who never touched serializer options.

| Variant kind | 4.x wrote | 5.0 writes |
| --- | --- | --- |
| unit | type-tag extension, or a bare index | the name as a string, `"Beta"` |
| newtype / tuple / struct | type-tag extension + tag + payload | `{ "VariantName": payload }` |

Version 2 deprecates and reserves the type tag extension (id `1`, header byte `0x0E`). This crate no longer emits it. Both Version 1 forms still **decode**, so existing documents load unchanged, but a peer pinned to a pre-Version-2 decoder cannot read what this version writes.

Consequence for MAT output: a unit variant now lands as a MATLAB `string` where it was a `uint32` scalar, so compare it with `strcmp` rather than `==`.

### Breaking: the serializer options API is removed

Variant shape is a per-type concern, which serde already models with attributes; a serializer-global switch could not express three of serde's four representations. Select the shape with serde instead:

| Removed | Replacement |
| --- | --- |
| `EnumEncoding`, `SerializerOptions` | serde attributes on the type (see below) |
| `to_vec_with_options`, `to_vec_into_with_options` | `to_vec`, `to_vec_into` |
| `to_writer_with_options` | `to_writer` |
| `to_writer_streaming_with_options` | `to_writer_streaming` |
| `serialized_size_with_options` | `serialized_size` |
| `Serializer::with_options`, `Serializer::with_capacity_and_options` | `Serializer::new`, `Serializer::with_capacity` |
| `StreamingSerializer::with_options` | `StreamingSerializer::new` |

`EnumEncoding::String` was the closest thing to a default, and it is now simply the behavior. Callers who passed options only for that can drop the argument. For any other shape, annotate the type: `#[serde(tag = "...")]` for internally tagged (the shape a Glaze `std::variant` with `tag`/`ids` produces), `#[serde(tag = "...", content = "...")]` for adjacently tagged, `#[serde(untagged)]` for a bare value.

### Added: streaming MAT v7.3 conversion

`beve_slice_to_mat_v73_writer` converts a BEVE payload into a MATLAB v7.3 file written front-to-back onto a `Write` sink. It produces byte-for-byte what `beve_slice_to_mat_v73_bytes` returns, but never holds the assembled file, so the output size no longer bounds what can be converted. The sink is never seeked, so it may be a socket as readily as a file.

The `mat` feature now requires **hdf5-pure 0.30** (was 0.28), which brings `NullPolicy::Omit`.

### Fixed

- An unknown-length sequence whose first element was a newtype variant wrote an array header counting one element too few, so the tail decoded as trailing data and `from_slice` silently returned a short sequence.
- A unit-variant target reading a variant that carries a payload behaved differently in the two readers: the streaming reader substituted the discarded payload for the next element, while the buffered reader guessed from how many bytes were left in the whole document and could consume a sibling. Both now discard exactly one value and report a malformed one instead of swallowing the error. This is not only schema drift: version 4 wrote a unit variant leading a sequence as the type-tag extension plus an explicit `null`, so a 4.x-written `Vec<SomeUnitEnum>` depends on that value being consumed.
- A truncated single-key variant object, whose header promises a value that is not present, is now rejected rather than decoding as a unit variant.
- `is_human_readable` was missing on the buffered reader and the sequence-element serializer, both of which then defaulted to `true` where every other impl returns `false`. `from_slice::<Ipv4Addr>` could not read this crate's own output, and a `Vec<Ipv4Addr>` encoded as strings through one writer and as octets through the other.
- `SerializeStruct::skip_field` wrote a document whose object header counted a field that was not on the wire, so `validate_slice` reported EOF. Both struct serializers now refuse it. Serde's derive never calls it; a hand-written `Serialize` can.
- A null cell-array element under `NullPolicy::Omit` left the element referencing an object that was never written, which MATLAB could not dereference. A cell array's element count is fixed by its dims, so `Omit` has nothing to omit there; such an element now takes the empty-struct-array marker.

### Notes

- `docs/enums.md` is rewritten for Version 2.
- Interop against a pre-Version-2 Glaze cannot exercise variants; those cases are gated behind `GLAZE_INTEROP_V2=1` pending `stephenberry/glaze#2707`.

## 4.0.0 - 2026-07-28

**Breaking:** the `mat` feature moves to hdf5-pure 0.28 (was 0.21). The crate re-exports that crate's option enums (`Compression`, `InvalidNamePolicy`, `NullPolicy`, ...) and `MatV73Options` has public fields typed by them, so the bump is incompatible even though the conversion API itself is unchanged. If you enable `mat` and also depend on hdf5-pure directly, move your own dependency to 0.28.

**Breaking:** five error strings no longer occur, so code matching on them needs updating: `only floating-point complex supported in MAT conversion at {path}`, the same for `MAT matrix conversion`, `unsupported complex element width at {path}`, `unsupported complex scalar width at {path}`, and `unsupported complex matrix element width at {path}`.

MAT conversion now keys on the element type carried in the BEVE complex header, so an integer complex payload keeps its width instead of being rejected: `i8`–`i64` and `u8`–`u64` become the matching MATLAB integer complex class, `f32`/`f64` are unchanged, `f16`/`bf16` widen to `single` only under `UnsupportedPolicy::LossyNumericWidening`, and `i128`/`u128` are an error because MATLAB has no 128-bit class. Nothing on this path promotes an integer to a float: a file reporting `single` for `int16` samples misstates its own provenance undetectably. Scalars, arrays, and matrix-extension payloads all take the same path. The bulk readers in the MAT codec also bound a wire-supplied length before allocating (#33).

## 3.0.0 - 2026-07-13

**Breaking:** the `mat` feature moves to hdf5-pure 0.21 (was 0.5), incompatible for the same public-re-export reason as 4.0.0, and the declared MSRV moves to **1.89** (was 1.88) because hdf5-pure 0.21 requires it. The conversion API keeps its names and signatures, and a default build is unaffected.

## 2.5.0 - 2026-06-11

`beve::typed::<scalar>` and `beve::complex_array::<scalar>` are `#[serde(with = ...)]` helpers that decode a numeric or complex `Vec<T>` struct field at memcpy speed, the counterpart to the bulk encode the crate already did (~43 GiB/s against ~0.85 GiB/s element-wise). The complex path is bounded on `bytemuck::AnyBitPattern` for soundness, and both stay format-agnostic, so a JSON round-trip still works through the portable element form. MSRV is now declared (`rust-version = "1.88"`), and CI gained a big-endian (s390x) job that exercises the byte-swap branches (#32).

## 2.4.0 - 2026-06-11

- `read_typed_slice_from_reader` and `read_complex_slice_from_reader` are the `Read`-based counterparts of the in-memory bulk readers, decoding a large numeric or complex buffer straight from a stream without first materializing the encoded bytes. The payload is read in capped allocation steps, so a corrupt or hostile length fails gracefully rather than forcing one huge up-front allocation (#30).
- Per-element integer typed-array decode converts at native width instead of widening every element through a 16-byte buffer and a `u128`/`i128` round-trip. 8- and 16-byte widths keep the previous path, which was already optimal, so their output is byte-identical (#31).

## 2.3.0 - 2026-06-09

`write_aligned_typed_slice_at(out, slice, base_offset)` sizes the padding run for the marker's eventual frame offset rather than its position within `out`, so a body built in a standalone buffer stays borrowable once concatenated behind a fixed prefix. `write_aligned_typed_slice` is now defined in terms of it and is byte-for-byte unchanged (#29).

## 2.2.0 - 2026-06-09

The BEVE spec's aligned typed array wire type (`0x5C`): write, owned read, zero-copy borrow, and offset-aware size, in a new `aligned` module (#28).

## 2.1.0 - 2026-06-09

`to_writer_complex_slice` is the streaming counterpart of `to_vec_complex_slice`, writing the complex header, the SIZE prefix, and then the interleaved payload with a single bulk `write_all` on little-endian targets. `complex_slice_size` gives the O(1) encoded length from the same SIZE codec the writer uses, so it cannot drift. Together they allow zero-body-buffer framing of complex arrays (#27).

## 2.0.0 - 2026-06-08

**Breaking:** `mat` is no longer a default feature. The default build is lean (serde, half, simdutf8) and no longer pulls in hdf5-pure and its compression stack for callers who only use core BEVE ser/de. Migration is one line: `beve = { version = "2", features = ["mat"] }`. Removing a feature from the default set is breaking under Cargo's semver rules, hence the major bump (#26).

## 1.6.0 - 2026-06-08

- `read_typed_slice` is the bulk decode counterpart of `to_vec_typed_slice` for plain numeric arrays, which previously fell back to per-element serde. This completes the typed-slice read/write family (#24).
- `Complex<f16>` and `Complex<bf16>` work through serde. They had neither a `Serialize` impl nor a deserializer arm for the half-float byte codes, though the bulk path already handled them (#25).

## 1.5.0 - 2026-06-01

`read_complex_slice` decodes a complex array in bulk after validating the extension header, replacing the per-element visitor dispatch that dominated the cost of `from_slice::<Vec<Complex<T>>>` (#23).

## 1.4.0 - 2026-05-30

- `serialized_size` computes the exact byte length `to_writer_streaming` will emit, without producing the bytes, by driving the same encoder through a counting sink — so it cannot drift from what is actually written. This enables single-pass length-prefixed framing over a non-seekable transport: measure the body, write the prefix, stream the body once. It is O(1) for `serialize_bytes` and `TypedSlice<T>` bodies, O(N) for a bare numeric `Vec<T>`, and rejects unknown-length containers exactly as the streaming writer does (#22).
- `TypedSlice<T>`, `to_writer_typed_slice`, and the closed-form `typed_slice_size` give O(1) encoding and measuring of a contiguous numeric slice: header, SIZE prefix, and one bulk `write_all` on little-endian targets, with a per-element fallback on big-endian (#21).
- The `field` module is now public, surfacing its JSON Pointer (RFC 6901) reference documentation. Additive: `from_field`, `from_field_slice`, and `skip_value` remain re-exported at the crate root.

## 1.3.0 - 2026-04-30

The `mat` feature moves to hdf5-pure 0.5 (was 0.4).

## 1.2.0 - 2026-04-27

MAT v7.3 conversion is driven through hdf5-pure 0.4's `MatBuilder`, which owns the MATLAB conventions (`MATLAB_class`, empty markers, the lazy `#refs#` group, the `#subsystem#`/MCOS subsystem). `src/mat.rs` is now a thin BEVE wire-format walker rather than a second implementation of that machinery (#19).

## 1.1.0 - 2026-04-09

`DATA_DELIMITER` and `write_delimiter` frame consecutive BEVE values in one stream, the role `\n` plays in NDJSON. The deserializers skip delimiter bytes transparently; `validate_slice` still expects exactly one value with no trailing bytes, so it rejects a delimited stream (#18).

## 1.0.0 - 2026-04-07

**Breaking:** the fixed-width complex helpers `to_vec_complex32`, `to_vec_complex64`, `to_vec_complex32_slice`, and `to_vec_complex64_slice` are replaced by the generic `ext::complex` module, which covers every complex element type across the buffered and streaming paths (#17).

## 0.8.0 - 2026-03-27

- Streaming serialization and deserialization: `to_writer_streaming` and `from_reader_streaming` encode and decode against `Write`/`Read` without holding the whole document (#16).
- Selective field loading: `from_field` and `from_field_slice` read one field out of a document by JSON Pointer (RFC 6901) instead of decoding all of it, and `skip_value` steps over one encoded value. Adds the `docs/` set covering enums, JSON interop, typed arrays, zero-copy, and this path (#15).

## 0.7.0 - 2026-03-16

`beve-cli`, a command-line converter with `to-json`, `from-json`, and `to-mat` subcommands (#14).

## 0.6.1 - 2026-03-15

Documentation only.

## 0.6.0 - 2026-03-14

- MATLAB `.mat` support is backed by the pure-Rust `hdf5-pure` instead of `hdf5_metno`, so the export path needs no system HDF5 library (#13).
- Zero-copy strings and typed `u8` arrays on the read path (#12).

## 0.5.0 - 2026-03-13

MATLAB v7.3 `.mat` conversion from BEVE, with the output cross-checked against matio (#11).

## 0.4.3 - 2026-03-05

Fixed: an empty hash map did not round-trip (#10).

## 0.4.2 - 2026-02-27

- Matrix support gains owned and raw forms alongside the borrowed one (`MatrixOwned<T>`, `RawMatrix`, `DecodedMatrix<T>`) and `decode_matrix_slice`, whose `MatrixDecodeMode` chooses whether the payload is decoded or left raw (#9).
- `to_vec_into` encodes into a caller-supplied `Vec`, so a repeated encode can reuse one buffer (#9).

## 0.4.1 - 2026-02-24

`validate_slice` and `validate_reader` check that a document is well formed without decoding it into a type (#8).

## 0.4.0 - 2025-12-02

- `beve::Value` and `from_value` for dynamic documents, where the type is not known at compile time (#5).
- 128-bit numbers move behind a boxed `BigInt` (and `BigIntKey` for object keys), so the common `Number` and `Key` cases no longer pay for the width of the largest variant (#6).
- Value conversion failures report through a `ValueError` enum rather than a string (#7).

## 0.3.0 - 2025-10-16

Complex number support and boolean typed arrays (#4).

## 0.2.0 - 2025-10-16

JSON round-trip conversion (#3).

## 0.1.2 - 2025-09-24

Crate metadata and documentation links.

## 0.1.1 - 2025-09-24

Fixed the repository link in the crate metadata.

## 0.1.0 - 2025-09-24

First release: BEVE serialization and deserialization with serde, half-precision float support, property tests, and cross-language interop tests against Glaze.
