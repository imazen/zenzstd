//! A pure-Rust implementation of the [Zstandard compression format](https://www.rfc-editor.org/rfc/rfc8878.pdf) (RFC 8878).
//!
//! `zenzstd` is unconditionally `#![forbid(unsafe_code)]` and `#![no_std] + alloc`,
//! with optional runtime-dispatched SIMD acceleration (`simd` feature).
//!
//! Originally forked from [`ruzstd`](https://crates.io/crates/ruzstd) for RFC 8878
//! frame and block parsing, `zenzstd` has rewritten the decode hot paths (zero-`tzcnt`
//! 4-stream Huffman literals, pure-leaf fused packed-FSE sequence execution) and added a full
//! compressor (fast negative levels `-131_072..=-1` through optimal-parse level 22),
//! Long-Distance Matching (LDM), `#![no_std]` dictionary training ([`dict`]),
//! decompression-bomb limits, and cooperative cancellation ([`enough::Stop`]).
//!
//! ## Quick start
//!
//! For isolated calls, use the one-shot [`compress`] and [`decompress`] helpers:
//!
//! ```
//! use zenzstd::CompressionLevel;
//!
//! let data = b"the quick brown fox jumps over the lazy dog, again and again";
//! let compressed = zenzstd::compress(data, CompressionLevel::Default);
//! let restored = zenzstd::decompress(&compressed, 64 * 1024).unwrap();
//! assert_eq!(restored, data);
//! ```
//!
//! Reuse [`Compressor`] and [`Decompressor`] across payloads to amortize
//! internal table and scratch buffer allocations:
//!
//! ```
//! use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};
//!
//! let data = b"the quick brown fox jumps over the lazy dog, again and again";
//! let mut comp = Compressor::new(CompressionLevel::Default);
//! let compressed = comp.compress_to_vec(data, Unstoppable).unwrap();
//!
//! let mut dec = Decompressor::new().with_max_output_size(Some(64 * 1024));
//! let restored = dec.decompress_to_vec(&compressed, Unstoppable).unwrap();
//! assert_eq!(restored, data);
//! ```
//!
//! ## Modules
//! - Crate root: [`compress`], [`decompress`], [`Compressor`], [`Decompressor`],
//!   [`CompressionLevel`], [`ChecksumPolicy`], [`DecompressOutcome`],
//!   [`CompressError`], [`DecompressError`], [`DEFAULT_DECODE_OUTPUT_CAP`].
//! - [`dict`]: `#![no_std] + alloc` RFC 8878 dictionary training and
//!   [`dict::EncoderDictionary`] / [`dict::DecoderDictionary`].
//! - `stream` (`std` feature): `std::io` one-shot helpers (`encode_all`, `decode_all`,
//!   `copy_encode`, `copy_decode`) plus streaming `Encoder` (`Write`) and `Decoder` (`Read`).
//! - `decoding`, `encoding`, `io` (`ruzstd-compat` feature, opt-in): legacy `ruzstd`
//!   compatibility API (`FrameDecoder`, `StreamingDecoder`, `FrameCompressor`,
//!   `decoding::errors`).
//!
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(trivial_casts, trivial_numeric_casts)]

#[cfg(feature = "std")]
extern crate std;

extern crate alloc;

#[cfg(feature = "std")]
pub(crate) const VERBOSE: bool = false;

macro_rules! vprintln {
    ($($x:expr),*) => {
        #[cfg(feature = "std")]
        if crate::VERBOSE {
            std::println!($($x),*);
        }
    }
}

mod bit_io;
mod common;
mod compressor;
#[cfg(feature = "ruzstd-compat")]
#[cfg_attr(docsrs, doc(cfg(feature = "ruzstd-compat")))]
pub mod decoding;
#[cfg(not(feature = "ruzstd-compat"))]
#[allow(dead_code, unused_imports)]
pub(crate) mod decoding;
mod decompressor;
pub mod dict;
#[cfg(feature = "dict_builder")]
#[cfg_attr(docsrs, doc(cfg(feature = "dict_builder")))]
pub mod dictionary;
#[cfg(feature = "ruzstd-compat")]
#[cfg_attr(docsrs, doc(cfg(feature = "ruzstd-compat")))]
pub mod encoding;
#[cfg(not(feature = "ruzstd-compat"))]
#[allow(dead_code, unused_imports)]
pub(crate) mod encoding;
mod error;

pub use compressor::Compressor;
pub use decoding::DEFAULT_DECODE_OUTPUT_CAP;
pub use decompressor::{ChecksumPolicy, DecompressOutcome, Decompressor};
pub use encoding::CompressionLevel;
pub use enough::{Stop, StopReason, Unstoppable};
pub use error::{CompressError, DecompressError};

/// Compress a whole buffer into a standalone Zstandard frame in one call.
///
/// Allocates a fresh [`Compressor`] per call; in hot loops or over many
/// messages, reuse [`Compressor`] directly to avoid reallocating match-finder
/// tables.
///
/// ```
/// use zenzstd::CompressionLevel;
///
/// let data = b"the quick brown fox jumps over the lazy dog, again and again";
/// let compressed = zenzstd::compress(data, CompressionLevel::Default);
/// let restored = zenzstd::decompress(&compressed, 64 * 1024).unwrap();
/// assert_eq!(restored, data);
/// ```
pub fn compress(data: &[u8], level: CompressionLevel) -> alloc::vec::Vec<u8> {
    Compressor::new(level)
        .compress_to_vec(data, Unstoppable)
        .expect("Unstoppable compression into Vec cannot fail")
}

/// Decompress one or more concatenated Zstandard frames in one call, capping
/// total output at `max_output_size` bytes.
///
/// Allocates a fresh [`Decompressor`] per call; in hot loops, reuse
/// [`Decompressor`] directly. Verifies 32-bit XXH64 content checksums and
/// declared `Frame_Content_Size`, and skips RFC 8878 skippable frames.
///
/// ```
/// use zenzstd::CompressionLevel;
///
/// let data = b"the quick brown fox jumps over the lazy dog, again and again";
/// let compressed = zenzstd::compress(data, CompressionLevel::Default);
/// let restored = zenzstd::decompress(&compressed, 64 * 1024).unwrap();
/// assert_eq!(restored, data);
/// ```
pub fn decompress(
    data: &[u8],
    max_output_size: usize,
) -> Result<alloc::vec::Vec<u8>, DecompressError> {
    Decompressor::new()
        .with_max_output_size(Some(max_output_size))
        .decompress_to_vec(data, Unstoppable)
}

/// Dev-only access to the match-length kernel, for `benches/kernel_tiers.rs`.
///
/// NOT public API. `count_match` is the LZ inner loop — it runs at every
/// candidate position during encode — and lives in a `pub(crate)` module. The
/// existing benches measure whole compression, which cannot reveal this kernel
/// being SLOWER than its own scalar fallback; that failure mode was real in
/// the 2026-07-28 aarch64 sweep (three zenfilters NEON kernels lost to their
/// scalar tier).
#[doc(hidden)]
pub mod __bench_match {
    pub fn count_match(a: &[u8], b: &[u8]) -> usize {
        crate::encoding::simd::count_match(a, b)
    }
}

pub(crate) mod blocks;

#[cfg(feature = "fuzz_exports")]
pub mod fse;
#[cfg(feature = "fuzz_exports")]
pub mod huff0;

#[cfg(not(feature = "fuzz_exports"))]
pub(crate) mod fse;
#[cfg(not(feature = "fuzz_exports"))]
pub(crate) mod huff0;

pub(crate) mod xxhash64;

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub mod stream;

/// Minimal `Read`/`Write`/`Error` I/O abstraction (legacy `ruzstd-compat` surface).
#[cfg(all(feature = "ruzstd-compat", feature = "std"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "ruzstd-compat", feature = "std"))))]
#[path = "io_std.rs"]
pub mod io;

#[cfg(all(not(feature = "ruzstd-compat"), feature = "std"))]
#[allow(dead_code, unused_imports)]
#[path = "io_std.rs"]
pub(crate) mod io;

/// Minimal `Read`/`Write`/`Error` I/O abstraction (legacy `ruzstd-compat` surface).
#[cfg(all(feature = "ruzstd-compat", not(feature = "std")))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "ruzstd-compat", not(feature = "std")))))]
#[path = "io_nostd.rs"]
pub mod io;

#[cfg(all(not(feature = "ruzstd-compat"), not(feature = "std")))]
#[allow(dead_code, unused_imports)]
#[path = "io_nostd.rs"]
pub(crate) mod io;

mod tests;
