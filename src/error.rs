//! Unified, allocation-free error types for [`crate::Compressor`] and
//! [`crate::Decompressor`].

use core::fmt;

/// Error returned by [`crate::Compressor`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompressError {
    /// The caller-supplied output slice was smaller than the compressed frame.
    /// Size the buffer with [`crate::Compressor::compress_bound`] or use
    /// [`crate::Compressor::compress_to_vec`] / [`crate::Compressor::compress_into`].
    InsufficientSpace {
        /// Compressed frame size in bytes.
        needed: usize,
        /// Length of the caller-supplied output slice.
        available: usize,
    },
    /// The supplied dictionary bytes were not a valid RFC 8878 formatted
    /// Zstandard dictionary.
    InvalidDictionary,
    /// Cooperative cancellation was triggered via [`enough::Stop`].
    Cancelled(enough::StopReason),
}

impl From<enough::StopReason> for CompressError {
    #[inline]
    fn from(reason: enough::StopReason) -> Self {
        Self::Cancelled(reason)
    }
}

impl fmt::Display for CompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientSpace { needed, available } => write!(
                f,
                "output buffer too small for compressed frame (need {needed} bytes, have {available})"
            ),
            Self::InvalidDictionary => write!(f, "invalid formatted Zstandard dictionary"),
            Self::Cancelled(reason) => write!(f, "zstd compression cancelled: {reason}"),
        }
    }
}

impl core::error::Error for CompressError {}

/// Error returned by [`crate::Decompressor`] and [`crate::decompress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecompressError {
    /// Input is empty or a frame header / skippable frame could not be parsed
    /// (bad magic, malformed descriptor, unsupported window > 128 MiB,
    /// truncated skippable frame).
    InvalidHeader,
    /// A frame header parsed, but block data was corrupt or truncated.
    CorruptData,
    /// Declared `Frame_Content_Size` or decoded bytes exceeded the configured
    /// `max_output_size` ceiling.
    OutputSizeExceeded {
        /// The active output-size cap in bytes.
        max_output_size: usize,
    },
    /// A frame's 32-bit XXH64 content checksum did not match the decoded output.
    ChecksumMismatch {
        /// Checksum stored at the end of the frame.
        expected: u32,
        /// Checksum computed over the decoded bytes.
        got: u32,
    },
    /// A frame's decoded byte count did not match its declared
    /// `Frame_Content_Size` (RFC 8878 §3.1.1.1.4).
    ContentSizeMismatch {
        /// Byte count declared in the frame header.
        declared: u64,
        /// Actual decoded byte count, if decoding reached the end of the frame.
        actual: Option<u64>,
    },
    /// The frame requires a dictionary ID that was not registered on the
    /// [`crate::Decompressor`].
    DictNotProvided {
        /// Required dictionary ID from the frame header.
        dict_id: u32,
    },
    /// The supplied dictionary bytes could not be parsed as a valid RFC 8878
    /// Zstandard dictionary.
    InvalidDictionary,
    /// The caller-supplied output slice in [`crate::Decompressor::decompress`]
    /// was too small to hold the decompressed output.
    InsufficientSpace,
    /// Cooperative cancellation was triggered via [`enough::Stop`].
    Cancelled(enough::StopReason),
}

impl From<enough::StopReason> for DecompressError {
    #[inline]
    fn from(reason: enough::StopReason) -> Self {
        Self::Cancelled(reason)
    }
}

impl fmt::Display for DecompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => write!(f, "invalid Zstandard frame header"),
            Self::CorruptData => write!(f, "corrupt or truncated Zstandard block data"),
            Self::OutputSizeExceeded { max_output_size } => write!(
                f,
                "decompressed output exceeded max_output_size ({max_output_size} bytes)"
            ),
            Self::ChecksumMismatch { expected, got } => write!(
                f,
                "zstd content checksum mismatch: expected 0x{expected:08X}, got 0x{got:08X}"
            ),
            Self::ContentSizeMismatch {
                declared,
                actual: Some(actual),
            } => write!(
                f,
                "decoded frame size ({actual} bytes) does not match declared Frame_Content_Size ({declared} bytes)"
            ),
            Self::ContentSizeMismatch {
                declared,
                actual: None,
            } => write!(
                f,
                "decoded frame exceeded declared Frame_Content_Size ({declared} bytes)"
            ),
            Self::DictNotProvided { dict_id } => {
                write!(f, "frame requires unregistered dictionary id 0x{dict_id:X}")
            }
            Self::InvalidDictionary => write!(f, "invalid Zstandard dictionary"),
            Self::InsufficientSpace => write!(f, "output slice too small for decompressed frame"),
            Self::Cancelled(reason) => write!(f, "zstd decompression cancelled: {reason}"),
        }
    }
}

impl core::error::Error for DecompressError {}

impl DecompressError {
    pub(crate) fn from_header_error(err: crate::decoding::errors::FrameDecoderError) -> Self {
        use crate::decoding::errors::FrameDecoderError as E;
        match err {
            E::Cancelled(r) => Self::Cancelled(r),
            E::DictNotProvided { dict_id } => Self::DictNotProvided { dict_id },
            E::DictionaryDecodeError(_) => Self::InvalidDictionary,
            E::ContentSizeMismatch { declared, actual } => {
                Self::ContentSizeMismatch { declared, actual }
            }
            E::TargetTooSmall => Self::InsufficientSpace,
            _ => Self::InvalidHeader,
        }
    }

    pub(crate) fn from_body_error(err: crate::decoding::errors::FrameDecoderError) -> Self {
        use crate::decoding::errors::FrameDecoderError as E;
        match err {
            E::Cancelled(r) => Self::Cancelled(r),
            E::DictNotProvided { dict_id } => Self::DictNotProvided { dict_id },
            E::DictionaryDecodeError(_) => Self::InvalidDictionary,
            E::ContentSizeMismatch { declared, actual } => {
                Self::ContentSizeMismatch { declared, actual }
            }
            E::TargetTooSmall => Self::InsufficientSpace,
            _ => Self::CorruptData,
        }
    }
}
