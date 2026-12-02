//! A pure Rust implementation of the [Zstandard compression format](https://www.rfc-editor.org/rfc/rfc8878.pdf).
//!
//! `zenzstd` is a `#![forbid(unsafe_code)]` fork of [`ruzstd`](https://crates.io/crates/ruzstd),
//! extended with full compression support (levels 1-22), SIMD acceleration, and conformance testing.
//!
//! ## Quick start
//! One-shot helpers cover the common case — compress a buffer, or decompress a
//! buffer with a mandatory output ceiling that guards against decompression
//! bombs. See [`compress`] and [`decompress`].
//!
//! ```
//! use zenzstd::CompressionLevel;
//!
//! let data: &[u8] = b"the quick brown fox jumps over the lazy dog, again and again";
//! let compressed = zenzstd::compress(data, CompressionLevel::Default);
//! // Cap output at 64 KiB: ample for this payload, fatal for a bomb.
//! let restored = zenzstd::decompress(&compressed, 64 * 1024).unwrap();
//! assert_eq!(restored, data);
//! ```
//!
//! ## Decompression
//! The [decoding] module contains the code for decompression.
//! Decompression can be achieved by using the [`decoding::StreamingDecoder`]
//! or the more low-level [`decoding::FrameDecoder`]
//!
//! ## Compression
//! The [encoding] module contains the code for compression.
//! Compression can be achieved by using the [`encoding::compress`]/[`encoding::compress_to_vec`]
//! functions or [`encoding::FrameCompressor`]
//!
#![no_std]
// Safe by default. The `unsafe-decompress` and `unsafe-compress` features
// enable targeted unsafe optimizations in hot paths (unchecked indexing,
// raw pointer copies). All unsafe code is isolated in `unsafe_ops` modules
// and only active when the feature is explicitly opted into.
#![cfg_attr(
    not(any(feature = "unsafe-decompress", feature = "unsafe-compress")),
    forbid(unsafe_code)
)]
#![cfg_attr(
    any(feature = "unsafe-decompress", feature = "unsafe-compress"),
    deny(unsafe_code)
)]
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
pub mod decoding;
pub mod dict;
#[cfg(feature = "dict_builder")]
#[cfg_attr(docsrs, doc(cfg(feature = "dict_builder")))]
pub mod dictionary;
pub mod encoding;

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

/// Streaming compression/decompression API matching the `zstd` crate.
///
/// Provides `encode_all`, `decode_all`, `copy_encode`, `copy_decode`,
/// plus `Encoder` and `Decoder` type aliases.
#[cfg(feature = "std")]
pub mod stream;

#[cfg(feature = "std")]
pub mod io_std;

#[cfg(feature = "std")]
pub use io_std as io;

#[cfg(not(feature = "std"))]
pub mod io_nostd;

#[cfg(not(feature = "std"))]
pub use io_nostd as io;

/// The compression level / preset used by the one-shot [`compress`] helper.
///
/// Re-exported at the crate root from [`encoding::CompressionLevel`] so the
/// one-shot API is self-contained. [`CompressionLevel::Default`] (zstd level 3)
/// is a sensible default.
pub use encoding::CompressionLevel;

/// Compress a whole buffer into a standalone Zstandard frame in one call.
///
/// This is the one-shot convenience wrapper over [`encoding::compress_to_vec`]:
/// it takes the input as a byte slice and returns a freshly allocated `Vec`
/// holding the complete frame. Compression into a `Vec` cannot fail, so there is
/// no `Result` — allocation follows the crate's infallible `Vec` policy.
///
/// `level` selects the speed/ratio tradeoff — see [`CompressionLevel`].
/// [`CompressionLevel::Default`] (zstd level 3) is a sensible default.
///
/// For streaming input, compressing into a caller-owned buffer, or custom
/// dictionaries, see [`encoding::FrameCompressor`],
/// [`encoding::StreamingEncoder`], [`encoding::compress_to_vec_with_dict`],
/// [`dict::train_dictionary`], or the `std`-only [`crate::stream`] helpers.
///
/// ```
/// use zenzstd::CompressionLevel;
///
/// let data: &[u8] = b"the quick brown fox jumps over the lazy dog, again and again";
/// let compressed = zenzstd::compress(data, CompressionLevel::Default);
/// let restored = zenzstd::decompress(&compressed, 64 * 1024).unwrap();
/// assert_eq!(restored, data);
/// ```
pub fn compress(data: &[u8], level: CompressionLevel) -> alloc::vec::Vec<u8> {
    encoding::compress_to_vec(data, level)
}

/// Decompress one or more concatenated Zstandard frames in one call, capping
/// total output at `max_output_size` bytes.
///
/// A zstd frame carries an attacker-controlled content size, and a few KB of
/// crafted RLE blocks can expand to terabytes of output. `max_output_size` is a
/// hard ceiling on the total decompressed length across all frames in `data`:
/// if a frame declares a larger `Frame_Content_Size` or decoding would emit
/// more bytes, this returns [`DecompressError::OutputSizeExceeded`] instead of
/// allocating unbounded memory. Pass `usize::MAX` only for fully trusted input.
///
/// Handles single frames, concatenated multi-frame streams, and RFC 8878
/// skippable frames, verifies 32-bit XXH64 content checksums on every frame
/// that carries one, and verifies declared `Frame_Content_Size` against the
/// actual decoded length. Uses [`decoding::FrameDecoder`]'s direct-to-slice
/// engine when a frame's declared size fits safely within the input and cap,
/// falling back to bounded block-by-block decoding otherwise.
///
/// For cooperative cancellation, see [`decompress_with_stop`]. For dictionary
/// decompression, see [`decoding::decode_with_dict`] /
/// [`decoding::decode_all_with_dict`]. For incremental decoding into a
/// caller-owned buffer, drive [`decoding::FrameDecoder`] /
/// [`decoding::StreamingDecoder`], or use the `std`-only [`crate::stream`]
/// helpers.
///
/// ```
/// use zenzstd::CompressionLevel;
///
/// let data: &[u8] = b"the quick brown fox jumps over the lazy dog, again and again";
/// let compressed = zenzstd::compress(data, CompressionLevel::Default);
/// // Cap output at 64 KiB: ample for this payload, fatal for a bomb.
/// let restored = zenzstd::decompress(&compressed, 64 * 1024).unwrap();
/// assert_eq!(restored, data);
/// ```
pub fn decompress(
    data: &[u8],
    max_output_size: usize,
) -> Result<alloc::vec::Vec<u8>, DecompressError> {
    decoding::decode_one_shot(data, max_output_size, None)
}

/// Decompress one or more concatenated Zstandard frames in one call with a
/// hard output ceiling and cooperative cancellation.
///
/// Behaves identically to [`decompress`], additionally polling `stop` before
/// each frame and once per Zstandard block (up to 128 KiB of decoded data per
/// block). When `stop` signals cancellation, decoding aborts promptly with
/// [`DecompressError::Cancelled`]. Pass `&enough::Unstoppable` (or call
/// [`decompress`]) when cancellation is not needed.
///
/// ```
/// use zenzstd::CompressionLevel;
///
/// let data: &[u8] = b"the quick brown fox jumps over the lazy dog, again and again";
/// let compressed = zenzstd::compress(data, CompressionLevel::Default);
/// let restored =
///     zenzstd::decompress_with_stop(&compressed, 64 * 1024, &enough::Unstoppable).unwrap();
/// assert_eq!(restored, data);
/// ```
pub fn decompress_with_stop(
    data: &[u8],
    max_output_size: usize,
    stop: &dyn enough::Stop,
) -> Result<alloc::vec::Vec<u8>, DecompressError> {
    decoding::decode_one_shot(data, max_output_size, Some(stop))
}

/// Error returned by the one-shot [`decompress`] and [`decompress_with_stop`]
/// helpers.
///
/// Distinguishes distinct failure modes so callers can react cleanly without
/// parsing error strings: malformed headers ([`Self::InvalidInput`]),
/// decompression-bomb cap hits ([`Self::OutputSizeExceeded`]), corrupted
/// payloads caught by RFC 8878 XXH64 checksums ([`Self::ChecksumMismatch`]),
/// block-level decode failures ([`Self::Decompressor`]), and cooperative
/// cancellation ([`Self::Cancelled`]).
///
/// Implements [`core::fmt::Display`] and [`core::error::Error`]
/// unconditionally (including in `#![no_std]` builds).
#[derive(Debug)]
#[non_exhaustive]
pub enum DecompressError {
    /// The input is empty or a frame header could not be parsed as valid
    /// Zstandard — bad magic number, invalid frame descriptor, oversized
    /// window, truncated skippable frame, missing dictionary, and so on.
    InvalidInput(decoding::errors::FrameDecoderError),
    /// Decoding would have produced more than `max_output_size` bytes of
    /// output (detected either immediately from a frame's declared
    /// `Frame_Content_Size` or incrementally while decoding blocks). Raise the
    /// cap if the input is fully trusted, or treat this as a likely
    /// decompression bomb.
    OutputSizeExceeded {
        /// The cap that was passed to [`decompress`] / [`decompress_with_stop`].
        max_output_size: usize,
    },
    /// A frame's 32-bit XXH64 content checksum did not match the decoded
    /// payload.
    ChecksumMismatch {
        /// Checksum stored at the end of the frame.
        expected: u32,
        /// Checksum computed over the decoded bytes.
        got: u32,
    },
    /// A frame header parsed successfully, but decoding its block data failed
    /// — corrupt sequences or literals, a truncated stream, a declared
    /// `Frame_Content_Size` mismatch, and so on.
    Decompressor(decoding::errors::FrameDecoderError),
    /// Cooperative cancellation was triggered via [`decompress_with_stop`].
    Cancelled(enough::StopReason),
}

impl From<enough::StopReason> for DecompressError {
    fn from(reason: enough::StopReason) -> Self {
        Self::Cancelled(reason)
    }
}

impl core::fmt::Display for DecompressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DecompressError::InvalidInput(e) => write!(f, "invalid zstd frame: {e}"),
            DecompressError::OutputSizeExceeded { max_output_size } => write!(
                f,
                "decompressed output exceeded max_output_size ({max_output_size} bytes)"
            ),
            DecompressError::ChecksumMismatch { expected, got } => write!(
                f,
                "zstd content checksum mismatch: expected 0x{expected:08X}, got 0x{got:08X}"
            ),
            DecompressError::Decompressor(e) => write!(f, "zstd decompression failed: {e}"),
            DecompressError::Cancelled(reason) => {
                write!(f, "zstd decompression cancelled: {reason}")
            }
        }
    }
}

impl core::error::Error for DecompressError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            DecompressError::InvalidInput(e) | DecompressError::Decompressor(e) => Some(e),
            DecompressError::OutputSizeExceeded { .. }
            | DecompressError::ChecksumMismatch { .. }
            | DecompressError::Cancelled(_) => None,
        }
    }
}

mod tests;
