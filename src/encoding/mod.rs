//! Structures and utilities used for compressing/encoding data into the Zstd format.

pub(crate) mod block_header;
pub(crate) mod block_splitter;
pub(crate) mod blocks;
pub(crate) mod compress_params;
pub(crate) mod frame_header;
pub(crate) mod hash;
pub(crate) mod ldm;
pub(crate) mod match_generator;
pub(crate) mod match_state;
pub(crate) mod simd;
pub(crate) mod util;
pub(crate) mod zstd_fast;
pub(crate) mod zstd_lazy;
pub(crate) mod zstd_match;
pub(crate) mod zstd_opt;

pub(crate) mod frame_compressor;
pub(crate) mod levels;
#[cfg(feature = "std")]
mod streaming_encoder;
pub use frame_compressor::FrameCompressor;
pub use match_generator::MatchGeneratorDriver;
#[cfg(feature = "std")]
pub use streaming_encoder::StreamingEncoder;

use crate::io::{Read, Write};
use alloc::vec::Vec;
#[cfg(feature = "ruzstd-compat")]
use core::convert::TryInto;

/// A dictionary that can be used during compression to improve compression ratio
/// on small or repetitive data.
///
/// Dictionaries are created by training on representative samples of the data
/// to be compressed (see [`crate::dict::train_from_samples`]). This struct
/// holds a pre-parsed dictionary for use with the encoder.
///
/// The dictionary can be either a "formatted" dictionary (with the zstd magic
/// number, entropy tables, and repeat offsets) or "raw content" (just bytes to
/// use as match history). For raw content dictionaries, a non-zero ID must be
/// provided.
///
/// # Examples
/// ```
/// use zenzstd::dict::EncoderDictionary;
///
/// // Create a raw content dictionary
/// let dict_content = b"repeated phrase repeated phrase repeated phrase";
/// let dict = EncoderDictionary::new_raw(42, dict_content.to_vec());
/// assert_eq!(dict.id(), 42);
/// ```
#[derive(Clone)]
pub struct EncoderDictionary {
    /// Dictionary ID. Must be non-zero. The decoder uses this to verify
    /// it has the matching dictionary.
    #[cfg(feature = "ruzstd-compat")]
    pub id: u32,
    #[cfg(not(feature = "ruzstd-compat"))]
    pub(crate) id: u32,
    /// The raw content of the dictionary, used as match history that
    /// logically precedes the data to compress.
    #[cfg(feature = "ruzstd-compat")]
    pub content: Vec<u8>,
    #[cfg(not(feature = "ruzstd-compat"))]
    pub(crate) content: Vec<u8>,
    /// Initial repeat offsets. A formatted dictionary specifies these;
    /// for raw content dictionaries the zstd defaults `[1, 4, 8]` are used.
    #[cfg(feature = "ruzstd-compat")]
    pub offset_hist: [u32; 3],
    #[cfg(not(feature = "ruzstd-compat"))]
    pub(crate) offset_hist: [u32; 3],
    /// Pre-parsed Huffman literal encoder table from a formatted dictionary
    /// (enables zero-header Treeless literals on block 0).
    pub(crate) huff_table: Option<crate::huff0::huff0_encoder::HuffmanTable>,
    /// Pre-parsed literal-length FSE encoder table from a formatted dictionary
    /// (enables zero-header Repeat_Mode on block 0).
    pub(crate) fse_ll: Option<crate::fse::fse_encoder::FSETable>,
    /// Pre-parsed match-length FSE encoder table from a formatted dictionary.
    pub(crate) fse_ml: Option<crate::fse::fse_encoder::FSETable>,
    /// Pre-parsed offset-code FSE encoder table from a formatted dictionary.
    pub(crate) fse_of: Option<crate::fse::fse_encoder::FSETable>,
    /// Monotonic identity token used by `EntropyScratch` and `Compressor` to
    /// reuse cached dictionary entropy and match tables across frames.
    pub(crate) uid: u64,
}

fn next_enc_dict_uid() -> u64 {
    #[cfg(target_has_atomic = "64")]
    {
        use core::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
    #[cfg(not(target_has_atomic = "64"))]
    {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed) as u64
    }
}

impl core::fmt::Debug for EncoderDictionary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EncoderDictionary")
            .field("id", &self.id)
            .field("content_len", &self.content.len())
            .field("offset_hist", &self.offset_hist)
            .field("has_huff_table", &self.huff_table.is_some())
            .field(
                "has_fse_tables",
                &(self.fse_ll.is_some() && self.fse_ml.is_some() && self.fse_of.is_some()),
            )
            .finish()
    }
}

impl EncoderDictionary {
    /// Return the dictionary ID.
    #[inline]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// Return the dictionary content bytes used as initial match history.
    #[inline]
    pub fn content(&self) -> &[u8] {
        &self.content
    }

    /// Return the initial repeat offset history `[offset1, offset2, offset3]`.
    #[inline]
    pub const fn offset_history(&self) -> [u32; 3] {
        self.offset_hist
    }

    /// Create a raw content dictionary with the given ID and content bytes.
    ///
    /// The ID must be non-zero. The default repeat offsets `[1, 4, 8]` are used.
    ///
    /// # Panics
    /// Panics if `id` is zero.
    pub fn new_raw(id: u32, content: Vec<u8>) -> Self {
        assert!(id != 0, "dictionary ID must be non-zero");
        Self {
            id,
            content,
            offset_hist: [1, 4, 8],
            huff_table: None,
            fse_ll: None,
            fse_ml: None,
            fse_of: None,
            uid: next_enc_dict_uid(),
        }
    }

    /// Parse a formatted RFC 8878 zstd dictionary (magic number `0xEC30A437`,
    /// dictionary ID, entropy tables, repeat offsets, and content).
    ///
    /// Extracts the dictionary ID, content, repeat offsets, and pre-trained
    /// Huffman and FSE tables so the encoder can reuse them on the first block
    /// via Treeless literals and FSE Repeat mode.
    #[inline(never)]
    pub fn from_formatted(raw: &[u8]) -> Result<Self, crate::CompressError> {
        let decoded = crate::decoding::dictionary::Dictionary::decode_dict_inner(raw)
            .map_err(|_| crate::CompressError::InvalidDictionary)?;

        let huff_table = decoded.huf.table.full_weights().map(|(w, len, max_bits)| {
            crate::huff0::huff0_encoder::HuffmanTable::build_from_weights_u8(&w[..len], max_bits)
        });

        let build_fse = |t: &crate::fse::FSETable| {
            if t.accuracy_log >= 5 && !t.symbol_probabilities.is_empty() {
                Some(crate::fse::fse_encoder::build_table_from_probabilities(
                    &t.symbol_probabilities,
                    t.accuracy_log,
                ))
            } else {
                None
            }
        };

        let fse_ll = build_fse(&decoded.fse.literal_lengths);
        let fse_ml = build_fse(&decoded.fse.match_lengths);
        let fse_of = build_fse(&decoded.fse.offsets);

        Ok(Self {
            id: decoded.id,
            content: decoded.dict_content,
            offset_hist: decoded.offset_hist,
            huff_table,
            fse_ll,
            fse_ml,
            fse_of,
            uid: next_enc_dict_uid(),
        })
    }

    /// Parse a formatted zstd dictionary (with magic number, entropy tables,
    /// and repeat offsets).
    ///
    /// Returns `None` if the dictionary is too short, has an invalid magic
    /// number, or has malformed entropy tables. See [`Self::from_formatted`]
    /// for structured error reporting.
    #[cfg(feature = "ruzstd-compat")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ruzstd-compat")))]
    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < 8 {
            return None;
        }
        let magic: [u8; 4] = raw[..4].try_into().ok()?;
        if magic != crate::decoding::dictionary::MAGIC_NUM {
            return None;
        }
        Self::from_formatted(raw).ok()
    }
}

/// Convenience function to compress some source into a target without reusing any resources of the compressor
/// ```rust
/// # #[cfg(feature = "ruzstd-compat")]
/// # {
/// use zenzstd::encoding::{compress, CompressionLevel};
/// let data: &[u8] = &[0,0,0,0,0,0,0,0,0,0,0,0];
/// let mut target = Vec::new();
/// compress(data, &mut target, CompressionLevel::Fastest);
/// # }
/// ```
pub fn compress<R: Read, W: Write>(source: R, target: W, level: CompressionLevel) {
    let mut frame_enc = FrameCompressor::new(level);
    frame_enc.set_source(source);
    frame_enc.set_drain(target);
    frame_enc.compress();
}

/// Convenience function to compress some source into a Vec without reusing any resources of the compressor
/// ```rust
/// # #[cfg(feature = "ruzstd-compat")]
/// # {
/// use zenzstd::encoding::{compress_to_vec, CompressionLevel};
/// let data: &[u8] = &[0,0,0,0,0,0,0,0,0,0,0,0];
/// let compressed = compress_to_vec(data, CompressionLevel::Fastest);
/// # }
/// ```
pub fn compress_to_vec<R: Read>(source: R, level: CompressionLevel) -> Vec<u8> {
    let mut vec = Vec::new();
    compress(source, &mut vec, level);
    vec
}

/// Convenience function to compress with a dictionary.
///
/// ```rust
/// # #[cfg(feature = "ruzstd-compat")]
/// # {
/// use zenzstd::encoding::{compress_with_dict, CompressionLevel, EncoderDictionary};
/// let dict = EncoderDictionary::new_raw(1, b"some dictionary content here".to_vec());
/// let data: &[u8] = &[0,0,0,0,0,0,0,0,0,0,0,0];
/// let mut target = Vec::new();
/// compress_with_dict(data, &mut target, CompressionLevel::Default, &dict);
/// # }
/// ```
pub fn compress_with_dict<R: Read, W: Write>(
    source: R,
    target: W,
    level: CompressionLevel,
    dict: &EncoderDictionary,
) {
    let mut frame_enc = FrameCompressor::new(level);
    frame_enc.set_dictionary(dict.clone());
    frame_enc.set_source(source);
    frame_enc.set_drain(target);
    frame_enc.compress();
}

/// Convenience function to compress with a dictionary into a Vec.
///
/// ```rust
/// # #[cfg(feature = "ruzstd-compat")]
/// # {
/// use zenzstd::encoding::{compress_to_vec_with_dict, CompressionLevel, EncoderDictionary};
/// let dict = EncoderDictionary::new_raw(1, b"some dictionary content here".to_vec());
/// let data: &[u8] = &[0,0,0,0,0,0,0,0,0,0,0,0];
/// let compressed = compress_to_vec_with_dict(data, CompressionLevel::Default, &dict);
/// # }
/// ```
pub fn compress_to_vec_with_dict<R: Read>(
    source: R,
    level: CompressionLevel,
    dict: &EncoderDictionary,
) -> Vec<u8> {
    let mut vec = Vec::new();
    compress_with_dict(source, &mut vec, level, dict);
    vec
}

/// The compression mode used impacts the speed of compression,
/// and resulting compression ratios. Faster compression will result
/// in worse compression ratios, and vice versa.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CompressionLevel {
    /// This level does not compress the data at all, and simply wraps
    /// it in a Zstandard frame.
    Uncompressed,
    /// This level is roughly equivalent to Zstd compression level 1.
    /// Uses the legacy ruzstd matcher.
    Fastest,
    /// Zstd compression level 3 (the default when no level is specified).
    #[default]
    Default,
    /// Zstd compression level 7.
    Better,
    /// Zstd compression level 11.
    Best,
    /// Explicit zstd compression level (`-131_072..=22`).
    ///
    /// - `1..=22`: standard Zstandard compression levels matching `libzstd`.
    /// - `-131_072..=-1`: fast acceleration levels equivalent to `libzstd`'s
    ///   `--fast=N` (e.g. `Level(-1)` is `--fast=1`, `Level(-7)` is `--fast=7`).
    ///   Higher acceleration skips more positions on misses for higher throughput
    ///   at lower compression ratio.
    /// - `0`: maps to level `1`.
    Level(i32),
}

impl CompressionLevel {
    /// Construct a fast negative compression level equivalent to `libzstd`'s
    /// `--fast=accel` (`CompressionLevel::Level(-accel)`).
    ///
    /// `accel` is clamped to `1..=131_072`.
    #[inline]
    pub const fn fast(accel: u32) -> Self {
        let clamped = if accel == 0 {
            1
        } else if accel > 131_072 {
            131_072
        } else {
            accel
        };
        CompressionLevel::Level(-(clamped as i32))
    }

    /// Returns `true` if this level is a negative fast-acceleration level.
    #[inline]
    pub const fn is_fast(self) -> bool {
        matches!(self, CompressionLevel::Level(n) if n < 0)
    }

    /// Convert to a numeric zstd level (`-131_072..=22`; `0` for `Uncompressed`).
    #[inline]
    pub const fn to_level(self) -> i32 {
        match self {
            CompressionLevel::Uncompressed => 0,
            CompressionLevel::Fastest => 1,
            CompressionLevel::Default => 3,
            CompressionLevel::Better => 7,
            CompressionLevel::Best => 11,
            CompressionLevel::Level(n) => {
                if n < -131_072 {
                    -131_072
                } else if n < 0 {
                    n
                } else if n < 1 {
                    1
                } else if n > 22 {
                    22
                } else {
                    n
                }
            }
        }
    }
}

/// Trait used by the encoder that users can use to extend the matching facilities with their own algorithm
/// making their own tradeoffs between runtime, memory usage and compression ratio
///
/// This trait operates on buffers that represent the chunks of data the matching algorithm wants to work on.
/// Each one of these buffers is referred to as a *space*. One or more of these buffers represent the window
/// the decoder will need to decode the data again.
///
/// This library asks the Matcher for a new buffer using `get_next_space` to allow reusing of allocated buffers when they are no longer part of the
/// window of data that is being used for matching.
///
/// The library fills the buffer with data that is to be compressed and commits them back to the matcher using `commit_space`.
///
/// Then it will either call `start_matching` or, if the space is deemed not worth compressing, `skip_matching` is called.
///
/// This is repeated until no more data is left to be compressed.
pub trait Matcher {
    /// Get a space where we can put data to be matched on. Will be encoded as one block. The maximum allowed size is 128 kB.
    fn get_next_space(&mut self) -> alloc::vec::Vec<u8>;
    /// Get a reference to the last commited space
    fn get_last_space(&mut self) -> &[u8];
    /// Commit a space to the matcher so it can be matched against
    fn commit_space(&mut self, space: alloc::vec::Vec<u8>);
    /// Just process the data in the last commited space for future matching
    fn skip_matching(&mut self);
    /// Process the data in the last commited space for future matching AND generate matches for the data
    fn start_matching(&mut self, handle_sequence: impl for<'a> FnMut(Sequence<'a>));
    /// Reset this matcher so it can be used for the next new frame
    fn reset(&mut self, level: CompressionLevel);
    /// The size of the window the decoder will need to execute all sequences produced by this matcher
    ///
    /// May change after a call to reset with a different compression level
    fn window_size(&self) -> u64;
}

#[derive(PartialEq, Eq, Debug)]
/// Sequences that a [`Matcher`] can produce
pub enum Sequence<'data> {
    /// Is encoded as a sequence for the decoder sequence execution.
    ///
    /// First the literals will be copied to the decoded data,
    /// then `match_len` bytes are copied from `offset` bytes back in the decoded data
    Triple {
        literals: &'data [u8],
        offset: usize,
        match_len: usize,
    },
    /// This is returned as the last sequence in a block
    ///
    /// These literals will just be copied at the end of the sequence execution by the decoder
    Literals { literals: &'data [u8] },
}
