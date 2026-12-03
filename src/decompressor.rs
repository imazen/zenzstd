//! Reusable, allocation-amortized Zstandard decompressor.

use alloc::vec::Vec;

use crate::DEFAULT_DECODE_OUTPUT_CAP;
use crate::decoding::FrameDecoder;
use crate::dict::DecoderDictionary;
use crate::error::DecompressError;

/// Controls how [`Decompressor`] handles RFC 8878 32-bit XXH64 content
/// checksums present in Zstandard frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChecksumPolicy {
    /// Verify the 32-bit XXH64 content checksum whenever a frame carries one,
    /// returning [`DecompressError::ChecksumMismatch`] on mismatch (default).
    #[default]
    Verify,
    /// Skip XXH64 checksum computation and verification.
    Ignore,
}

/// Byte counts returned by slice- and buffer-oriented [`Decompressor`] methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecompressOutcome {
    input_consumed: usize,
    output_written: usize,
}

impl DecompressOutcome {
    /// Number of compressed input bytes consumed.
    #[inline]
    pub const fn input_consumed(&self) -> usize {
        self.input_consumed
    }

    /// Number of decompressed output bytes written.
    #[inline]
    pub const fn output_written(&self) -> usize {
        self.output_written
    }
}

/// Reusable Zstandard decompressor with configurable bomb caps, checksum
/// policy, dictionaries, and cooperative cancellation.
///
/// Reusing a single `Decompressor` across payloads amortizes internal decode
/// table and scratch buffer allocations.
///
/// Defaults:
/// - `max_output_size`: `Some(1 GiB)` ([`DEFAULT_DECODE_OUTPUT_CAP`])
/// - `checksum_policy`: [`ChecksumPolicy::Verify`]
///
/// ```
/// use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};
///
/// let data = b"the quick brown fox jumps over the lazy dog, again and again";
/// let mut comp = Compressor::new(CompressionLevel::Default);
/// let compressed = comp.compress_to_vec(data, Unstoppable).unwrap();
///
/// let mut dec = Decompressor::new().with_max_output_size(Some(64 * 1024));
/// let restored = dec.decompress_to_vec(&compressed, Unstoppable).unwrap();
/// assert_eq!(restored, data);
/// ```
pub struct Decompressor {
    decoder: FrameDecoder,
    max_output_size: Option<usize>,
    checksum_policy: ChecksumPolicy,
}

impl core::fmt::Debug for Decompressor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Decompressor")
            .field("max_output_size", &self.max_output_size)
            .field("checksum_policy", &self.checksum_policy)
            .finish()
    }
}

impl Default for Decompressor {
    fn default() -> Self {
        Self::new()
    }
}

impl Decompressor {
    /// Create a new decompressor with a 1 GiB output-size cap and checksum
    /// verification enabled.
    pub fn new() -> Self {
        Self {
            decoder: FrameDecoder::new(),
            max_output_size: Some(DEFAULT_DECODE_OUTPUT_CAP),
            checksum_policy: ChecksumPolicy::Verify,
        }
    }

    /// Builder-style setter for the maximum decompressed output size in bytes.
    ///
    /// Pass `None` only for fully trusted input.
    pub fn with_max_output_size(mut self, max: Option<usize>) -> Self {
        self.max_output_size = max;
        self
    }

    /// Set the maximum decompressed output size in bytes.
    pub fn set_max_output_size(&mut self, max: Option<usize>) -> &mut Self {
        self.max_output_size = max;
        self
    }

    /// Returns the configured maximum decompressed output size, if any.
    #[inline]
    pub fn max_output_size(&self) -> Option<usize> {
        self.max_output_size
    }

    /// Builder-style setter for content-checksum handling.
    pub fn with_checksum_policy(mut self, policy: ChecksumPolicy) -> Self {
        self.checksum_policy = policy;
        self
    }

    /// Set the content-checksum handling policy.
    pub fn set_checksum_policy(&mut self, policy: ChecksumPolicy) -> &mut Self {
        self.checksum_policy = policy;
        self
    }

    /// Returns the active content-checksum policy.
    #[inline]
    pub fn checksum_policy(&self) -> ChecksumPolicy {
        self.checksum_policy
    }

    /// Builder-style registration of a pre-parsed [`DecoderDictionary`].
    pub fn with_dictionary(mut self, dict: DecoderDictionary) -> Self {
        self.add_dictionary(dict);
        self
    }

    /// Builder-style parsing and registration of a formatted RFC 8878 dictionary.
    pub fn with_dictionary_bytes(mut self, raw_dict: &[u8]) -> Result<Self, DecompressError> {
        self.add_dictionary_bytes(raw_dict)?;
        Ok(self)
    }

    /// Register a pre-parsed [`DecoderDictionary`] for frames referencing its ID.
    pub fn add_dictionary(&mut self, dict: DecoderDictionary) -> &mut Self {
        let _ = self.decoder.add_dict(dict);
        self
    }

    /// Parse and register a formatted RFC 8878 dictionary, returning its ID.
    pub fn add_dictionary_bytes(&mut self, raw_dict: &[u8]) -> Result<u32, DecompressError> {
        self.decoder
            .add_dict_bytes(raw_dict)
            .map_err(|_| DecompressError::InvalidDictionary)
    }

    /// Remove all registered dictionaries.
    pub fn clear_dictionaries(&mut self) -> &mut Self {
        self.decoder.clear_dicts();
        self
    }

    /// Decompress all frames in `input` directly into `output` without
    /// allocating an output buffer.
    ///
    /// Handles single frames, concatenated multi-frame streams, and RFC 8878
    /// skippable frames. Polls `stop` before each frame and once per block.
    pub fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        stop: impl enough::Stop,
    ) -> Result<DecompressOutcome, DecompressError> {
        let stop: &dyn enough::Stop = &stop;
        self.decompress_slice_dyn(input, output, stop.live())
    }

    fn decompress_slice_dyn(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        stop: Option<&dyn enough::Stop>,
    ) -> Result<DecompressOutcome, DecompressError> {
        let verify = matches!(self.checksum_policy, ChecksumPolicy::Verify);
        let (input_consumed, output_written) = self.decoder.decompress_into_slice(
            input,
            output,
            self.max_output_size,
            verify,
            stop,
        )?;
        Ok(DecompressOutcome {
            input_consumed,
            output_written,
        })
    }

    /// Decompress all frames in `input`, appending decoded bytes into `output`.
    ///
    /// On error, `output` is truncated back to its original length.
    pub fn decompress_into(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        stop: impl enough::Stop,
    ) -> Result<DecompressOutcome, DecompressError> {
        let stop: &dyn enough::Stop = &stop;
        self.decompress_into_dyn(input, output, stop.live())
    }

    fn decompress_into_dyn(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<DecompressOutcome, DecompressError> {
        let verify = matches!(self.checksum_policy, ChecksumPolicy::Verify);
        let (input_consumed, output_written) =
            self.decoder
                .decompress_into_vec(input, output, self.max_output_size, verify, stop)?;
        Ok(DecompressOutcome {
            input_consumed,
            output_written,
        })
    }

    /// Decompress all frames in `input` into a freshly allocated `Vec<u8>`.
    pub fn decompress_to_vec(
        &mut self,
        input: &[u8],
        stop: impl enough::Stop,
    ) -> Result<Vec<u8>, DecompressError> {
        let mut out = Vec::new();
        let stop: &dyn enough::Stop = &stop;
        self.decompress_into_dyn(input, &mut out, stop.live())?;
        Ok(out)
    }
}
