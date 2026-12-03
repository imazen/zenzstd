//! Streaming compression and decompression with `std::io::{Read, Write}`.
//!
//! Provides one-shot helpers mirroring `zstd::stream` (`encode_all`,
//! `decode_all`, `copy_encode`, `copy_decode`) plus incremental [`Encoder`]
//! (`Write`) and [`Decoder`] (`Read`).
//!
//! ```rust
//! use std::io::{Read, Write};
//! use zenzstd::CompressionLevel;
//! use zenzstd::stream::{self, Decoder, Encoder};
//!
//! // One-shot helpers
//! let compressed = stream::encode_all(&b"hello hello hello world"[..], 3).unwrap();
//! let original = stream::decode_all(&compressed[..]).unwrap();
//! assert_eq!(original, b"hello hello hello world");
//!
//! // Incremental Write / Read streaming
//! let mut buf = Vec::new();
//! let mut enc = Encoder::new(&mut buf, CompressionLevel::Default);
//! enc.write_all(b"streamed payload").unwrap();
//! enc.finish().unwrap();
//!
//! let mut dec = Decoder::new(&buf[..]).unwrap();
//! let mut out = Vec::new();
//! dec.read_to_end(&mut out).unwrap();
//! assert_eq!(out, b"streamed payload");
//! ```

#[cfg(feature = "std")]
use alloc::sync::Arc;
#[cfg(feature = "std")]
use std::io;

/// Compress all data from `source` at the given compression level.
///
/// Equivalent to `zstd::stream::encode_all`.
#[cfg(feature = "std")]
pub fn encode_all<R: io::Read>(mut source: R, level: i32) -> io::Result<alloc::vec::Vec<u8>> {
    let mut input = alloc::vec::Vec::new();
    source.read_to_end(&mut input)?;
    let level = crate::CompressionLevel::Level(level);
    Ok(crate::compress(&input, level))
}

/// Decompress all data from `source`.
///
/// Equivalent to `zstd::stream::decode_all`, but applies a 1 GiB output-size
/// cap ([`crate::DEFAULT_DECODE_OUTPUT_CAP`]) to defend against decompression
/// bombs (chained RLE blocks can expand a few KB of compressed input into
/// terabytes of output). Returns [`io::ErrorKind::InvalidData`] if the cap
/// would be exceeded.
///
/// For a custom cap, use [`decode_all_with_max`]. For trusted sources where
/// the input is known not to be hostile, use [`decode_all_unbounded`].
#[cfg(feature = "std")]
pub fn decode_all<R: io::Read>(source: R) -> io::Result<alloc::vec::Vec<u8>> {
    decode_all_with_max(source, Some(crate::DEFAULT_DECODE_OUTPUT_CAP))
}

/// Decompress all data from `source` with an explicit output-size cap.
///
/// `max_output_size` of `None` disables the cap (equivalent to
/// [`decode_all_unbounded`]). Otherwise reads past the cap return
/// [`io::ErrorKind::InvalidData`].
#[cfg(feature = "std")]
pub fn decode_all_with_max<R: io::Read>(
    source: R,
    max_output_size: Option<usize>,
) -> io::Result<alloc::vec::Vec<u8>> {
    let mut decoder = Decoder::new(source)?.with_max_output_size(max_output_size);
    let mut result = alloc::vec::Vec::new();
    io::Read::read_to_end(&mut decoder, &mut result)?;
    Ok(result)
}

/// Decompress all data from `source` with no output-size cap. Use only when
/// the source is fully trusted — a malicious zstd stream can expand to
/// arbitrarily large output and exhaust memory.
#[cfg(feature = "std")]
pub fn decode_all_unbounded<R: io::Read>(source: R) -> io::Result<alloc::vec::Vec<u8>> {
    decode_all_with_max(source, None)
}

/// Copy data from `source` to `destination`, compressing at the given level.
///
/// Equivalent to `zstd::stream::copy_encode`.
#[cfg(feature = "std")]
pub fn copy_encode<R: io::Read, W: io::Write>(
    mut source: R,
    destination: W,
    level: i32,
) -> io::Result<()> {
    let mut input = alloc::vec::Vec::new();
    source.read_to_end(&mut input)?;
    let mut encoder = Encoder::new(destination, crate::CompressionLevel::Level(level));
    io::Write::write_all(&mut encoder, &input)?;
    encoder.finish()?;
    Ok(())
}

/// Copy data from `source` to `destination`, decompressing.
///
/// Equivalent to `zstd::stream::copy_decode`, but applies a 1 GiB output-size
/// cap to defend against decompression bombs. Returns
/// [`io::ErrorKind::InvalidData`] if the cap would be exceeded.
///
/// For a custom cap, use [`copy_decode_with_max`]. For trusted sources, use
/// [`copy_decode_unbounded`].
#[cfg(feature = "std")]
pub fn copy_decode<R: io::Read, W: io::Write>(source: R, destination: W) -> io::Result<()> {
    copy_decode_with_max(source, destination, Some(crate::DEFAULT_DECODE_OUTPUT_CAP))
}

/// Copy data from `source` to `destination`, decompressing with an explicit
/// output-size cap. `None` disables the cap (use only on trusted sources).
#[cfg(feature = "std")]
pub fn copy_decode_with_max<R: io::Read, W: io::Write>(
    source: R,
    mut destination: W,
    max_output_size: Option<usize>,
) -> io::Result<()> {
    let mut decoder = Decoder::new(source)?.with_max_output_size(max_output_size);
    io::copy(&mut decoder, &mut destination)?;
    Ok(())
}

/// Copy data from `source` to `destination`, decompressing without any
/// output-size cap. Use only when the source is fully trusted.
#[cfg(feature = "std")]
pub fn copy_decode_unbounded<R: io::Read, W: io::Write>(
    source: R,
    destination: W,
) -> io::Result<()> {
    copy_decode_with_max(source, destination, None)
}

/// Incremental `std::io::Write` Zstandard streaming encoder.
#[cfg(feature = "std")]
pub use crate::encoding::StreamingEncoder as Encoder;

/// Incremental `std::io::Read` Zstandard streaming decoder.
///
/// Enforces a 1 GiB output-size cap ([`crate::DEFAULT_DECODE_OUTPUT_CAP`]) and
/// verifies RFC 8878 32-bit XXH64 content checksums by default.
#[cfg(feature = "std")]
pub struct Decoder<R: io::Read> {
    inner: crate::decoding::StreamingDecoder<R, crate::decoding::FrameDecoder>,
}

#[cfg(feature = "std")]
impl<R: io::Read> core::fmt::Debug for Decoder<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Decoder")
            .field("max_output_size", &self.inner.max_output_size())
            .finish()
    }
}

#[cfg(feature = "std")]
impl<R: io::Read> Decoder<R> {
    /// Wrap `source` in a streaming Zstandard decoder (1 GiB default output cap).
    pub fn new(source: R) -> io::Result<Self> {
        let mut inner = crate::decoding::StreamingDecoder::new(source)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, alloc::format!("{e:?}")))?;
        inner.set_max_output_size(Some(crate::DEFAULT_DECODE_OUTPUT_CAP));
        Ok(Self { inner })
    }

    /// Wrap `source` in a streaming Zstandard decoder with a pre-parsed
    /// [`crate::dict::DecoderDictionary`].
    pub fn with_dictionary(source: R, dict: crate::dict::DecoderDictionary) -> io::Result<Self> {
        let mut inner = crate::decoding::StreamingDecoder::new_with_dict(source, dict)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, alloc::format!("{e:?}")))?;
        inner.set_max_output_size(Some(crate::DEFAULT_DECODE_OUTPUT_CAP));
        Ok(Self { inner })
    }

    /// Wrap `source` in a streaming Zstandard decoder using a formatted RFC 8878
    /// dictionary.
    pub fn with_dictionary_bytes(source: R, raw_dict: &[u8]) -> io::Result<Self> {
        let dict = crate::dict::DecoderDictionary::from_formatted(raw_dict)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Self::with_dictionary(source, dict)
    }

    /// Builder-style setter for the maximum decompressed output size in bytes.
    ///
    /// Pass `None` only for fully trusted input.
    pub fn with_max_output_size(mut self, max: Option<usize>) -> Self {
        self.inner.set_max_output_size(max);
        self
    }

    /// Set the maximum decompressed output size in bytes.
    pub fn set_max_output_size(&mut self, max: Option<usize>) -> &mut Self {
        self.inner.set_max_output_size(max);
        self
    }

    /// Returns the configured maximum decompressed output size, if any.
    #[inline]
    pub fn max_output_size(&self) -> Option<usize> {
        self.inner.max_output_size()
    }

    /// Builder-style installation of a cooperative cancellation token
    /// (polled once per Zstandard block).
    pub fn with_stop(mut self, stop: Arc<dyn crate::Stop>) -> Self {
        self.inner.set_stop(stop);
        self
    }

    /// Install a cooperative cancellation token (polled once per Zstandard block).
    pub fn set_stop(&mut self, stop: Arc<dyn crate::Stop>) -> &mut Self {
        self.inner.set_stop(stop);
        self
    }

    /// Shared reference to the underlying reader.
    pub fn get_ref(&self) -> &R {
        self.inner.get_ref()
    }

    /// Mutable reference to the underlying reader.
    pub fn get_mut(&mut self) -> &mut R {
        self.inner.get_mut()
    }

    /// Consume the decoder and return the underlying reader.
    pub fn into_inner(self) -> R {
        self.inner.into_inner()
    }
}

#[cfg(feature = "std")]
impl<R: io::Read> io::Read for Decoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    extern crate std;
    use std::io::Cursor;

    #[test]
    fn encode_decode_roundtrip() {
        let data = b"Hello, zenzstd stream API! ".repeat(100);
        let compressed = super::encode_all(Cursor::new(&data), 3).unwrap();
        let decoded = super::decode_all(Cursor::new(&compressed)).unwrap();
        assert_eq!(data.as_slice(), decoded.as_slice());
    }

    #[test]
    fn copy_encode_decode_roundtrip() {
        let data = b"Copy encode/decode test data ".repeat(100);
        let mut compressed = std::vec::Vec::new();
        super::copy_encode(Cursor::new(&data), &mut compressed, 3).unwrap();
        let mut decoded = std::vec::Vec::new();
        super::copy_decode(Cursor::new(&compressed), &mut decoded).unwrap();
        assert_eq!(data.as_slice(), decoded.as_slice());
    }

    #[test]
    fn empty_roundtrip() {
        let data: &[u8] = &[];
        let compressed = super::encode_all(Cursor::new(data), 3).unwrap();
        let decoded = super::decode_all(Cursor::new(&compressed)).unwrap();
        assert_eq!(data, decoded.as_slice());
    }

    #[test]
    fn decode_all_caps_decompression_bomb() {
        let bomb_raw = std::vec![0u8; 16 * 1024 * 1024];
        let compressed = crate::compress(&bomb_raw, crate::CompressionLevel::Fastest);
        assert!(
            compressed.len() < bomb_raw.len() / 100,
            "expected high compression ratio, got {} -> {}",
            compressed.len(),
            bomb_raw.len()
        );

        let err = super::decode_all_with_max(Cursor::new(&compressed), Some(1024 * 1024))
            .expect_err("decode_all_with_max should reject output past the cap");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        let decoded = super::decode_all_unbounded(Cursor::new(&compressed)).unwrap();
        assert_eq!(decoded.len(), bomb_raw.len());

        let decoded = super::decode_all(Cursor::new(&compressed)).unwrap();
        assert_eq!(decoded.len(), bomb_raw.len());
    }

    #[test]
    fn copy_decode_caps_decompression_bomb() {
        let bomb_raw = std::vec![0u8; 16 * 1024 * 1024];
        let compressed = crate::compress(&bomb_raw, crate::CompressionLevel::Fastest);

        let mut sink = std::vec::Vec::new();
        let err =
            super::copy_decode_with_max(Cursor::new(&compressed), &mut sink, Some(1024 * 1024))
                .expect_err("copy_decode_with_max should reject output past the cap");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        let mut sink2 = std::vec::Vec::new();
        super::copy_decode_unbounded(Cursor::new(&compressed), &mut sink2).unwrap();
        assert_eq!(sink2.len(), bomb_raw.len());
    }

    #[test]
    fn streaming_decoder_max_output_cap_at_exact_boundary() {
        let raw = std::vec![0xABu8; 4096];
        let compressed = crate::compress(&raw, crate::CompressionLevel::Fastest);
        let mut decoder = super::Decoder::new(Cursor::new(&compressed))
            .unwrap()
            .with_max_output_size(Some(raw.len()));
        let mut decoded = std::vec::Vec::new();
        std::io::Read::read_to_end(&mut decoder, &mut decoded).unwrap();
        assert_eq!(decoded, raw);
        assert_eq!(decoder.max_output_size(), Some(raw.len()));

        let mut decoder = super::Decoder::new(Cursor::new(&compressed))
            .unwrap()
            .with_max_output_size(Some(raw.len() - 1));
        let mut decoded = std::vec::Vec::new();
        let err = std::io::Read::read_to_end(&mut decoder, &mut decoded).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn interop_with_c_zstd() {
        let data = b"Interop test ".repeat(200);
        let compressed = super::encode_all(Cursor::new(&data), 3).unwrap();
        let mut decoded = std::vec::Vec::new();
        zstd::stream::copy_decode(compressed.as_slice(), &mut decoded).unwrap();
        assert_eq!(data.as_slice(), decoded.as_slice());

        let c_compressed = zstd::stream::encode_all(Cursor::new(&data), 3).unwrap();
        let decoded = super::decode_all(Cursor::new(&c_compressed)).unwrap();
        assert_eq!(data.as_slice(), decoded.as_slice());
    }
}
