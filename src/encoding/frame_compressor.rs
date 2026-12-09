//! Utilities and interfaces for encoding an entire frame. Allows reusing resources

use crate::xxhash64::XxHash64;
use alloc::vec::Vec;
use core::convert::TryInto;

use super::{
    CompressionLevel, EncoderDictionary, Matcher, block_header::BlockHeader,
    compress_params::encoder_params_for_level, frame_header::FrameHeader, levels::*,
    match_generator::MatchGeneratorDriver, zstd_match::MatchState,
};
use crate::fse::fse_encoder::{FSETable, default_ll_table, default_ml_table, default_of_table};

use crate::io::{Read, Write};

/// An interface for compressing arbitrary data with the ZStandard compression algorithm.
///
/// `FrameCompressor` will generally be used by:
/// 1. Initializing a compressor by providing a buffer of data using `FrameCompressor::new()`
/// 2. Starting compression and writing that compression into a vec using `FrameCompressor::begin`
///
/// # Examples
/// ```
/// # #[cfg(feature = "ruzstd-compat")]
/// # {
/// use zenzstd::encoding::{FrameCompressor, CompressionLevel};
/// let mock_data: &[_] = &[0x1, 0x2, 0x3, 0x4];
/// let mut output = std::vec::Vec::new();
/// // Initialize a compressor.
/// let mut compressor = FrameCompressor::new(CompressionLevel::Uncompressed);
/// compressor.set_source(mock_data);
/// compressor.set_drain(&mut output);
///
/// // `compress` writes the compressed output into the provided buffer.
/// compressor.compress();
/// # }
/// ```
pub struct FrameCompressor<R: Read, W: Write, M: Matcher> {
    uncompressed_data: Option<R>,
    compressed_data: Option<W>,
    compression_level: CompressionLevel,
    dictionary: Option<EncoderDictionary>,
    state: CompressState<M>,
    /// Cross-block match state for levels >= 3 (zstd match finder).
    /// Created lazily on the first block and reused across blocks within a frame.
    match_state: Option<MatchState>,
    /// Whether to append an RFC 8878 32-bit XXH64 content checksum footer
    /// (defaults to `false`, matching reference `libzstd`).
    content_checksum: bool,
    hasher: XxHash64,
}

/// Ping-pong pair of reusable `FSETable`s (`active` in `0..2` = previous table,
/// `2` = none). Committing a newly built table or resetting between frames is a
/// single byte write with zero heap allocations and zero struct copies.
pub(crate) struct FseTableSlot {
    tables: [FSETable; 2],
    active: u8,
}

impl FseTableSlot {
    pub(crate) fn new() -> Self {
        Self {
            tables: [FSETable::empty(), FSETable::empty()],
            active: 2,
        }
    }

    #[inline]
    pub(crate) fn previous(&self) -> Option<&FSETable> {
        if self.active < 2 {
            Some(&self.tables[self.active as usize])
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn scratch_idx(&self) -> usize {
        if self.active == 0 { 1 } else { 0 }
    }

    #[inline]
    pub(crate) fn split_prev_and_scratch(&mut self) -> (Option<&FSETable>, &mut FSETable) {
        let (t0, t1) = self.tables.split_at_mut(1);
        match self.active {
            0 => (Some(&t0[0]), &mut t1[0]),
            1 => (Some(&t1[0]), &mut t0[0]),
            _ => (None, &mut t0[0]),
        }
    }

    #[inline]
    pub(crate) fn scratch_ref(&self) -> &FSETable {
        &self.tables[self.scratch_idx()]
    }

    #[inline]
    pub(crate) fn commit_scratch(&mut self) {
        self.active = self.scratch_idx() as u8;
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.active = 2;
    }

    pub(crate) fn set_from_option(&mut self, table: Option<&FSETable>) {
        match table {
            Some(t) => {
                self.tables[0].copy_from(t);
                self.active = 0;
            }
            None => self.active = 2,
        }
    }
}

pub(crate) struct FseTables {
    pub(crate) ll_default: FSETable,
    pub(crate) ll_slot: FseTableSlot,
    pub(crate) ml_default: FSETable,
    pub(crate) ml_slot: FseTableSlot,
    pub(crate) of_default: FSETable,
    pub(crate) of_slot: FseTableSlot,
}

impl FseTables {
    pub fn new() -> Self {
        Self {
            ll_default: default_ll_table(),
            ll_slot: FseTableSlot::new(),
            ml_default: default_ml_table(),
            ml_slot: FseTableSlot::new(),
            of_default: default_of_table(),
            of_slot: FseTableSlot::new(),
        }
    }
}

/// Non-generic entropy table history and per-block reusable scratch buffers.
/// Factored out of `CompressState<M>` so the zstd-level block encoder never
/// monomorphizes per `Matcher` type.
pub(crate) struct EntropyScratch {
    pub(crate) last_huff_table: Option<crate::huff0::huff0_encoder::HuffmanTable>,
    pub(crate) fse_tables: FseTables,
    /// Reusable FSE table scratch for Huffman weight header encoding (zero allocs).
    pub(crate) huff_fse_scratch: FSETable,
    /// Persistent never-shrinking bitstream scratch buffer shared by Huffman
    /// and FSE sequence encoders (avoids per-block `memset` zero-fills).
    pub(crate) block_scratch: Vec<u8>,
    /// Reusable per-block literals buffer for `MatchState::compress_block_into`.
    pub(crate) lit_buf: Vec<u8>,
    /// Reusable per-block sequences buffer for `MatchState::compress_block_into`.
    pub(crate) seq_buf: Vec<super::zstd_match::SequenceOut>,
    /// Reusable pre-computed packed sequence codes (`ll | (ml << 8) | (of << 16)`),
    /// computed once during histogramming and reused during reverse FSE encoding.
    pub(crate) seq_codes: Vec<u32>,
    /// `EncoderDictionary::uid` whose initial entropy tables are cached here
    /// (`0` when no dictionary is loaded).
    pub(crate) loaded_dict_uid: u64,
    pub(crate) huff_dirty: bool,
    pub(crate) ll_dirty: bool,
    pub(crate) ml_dirty: bool,
    pub(crate) of_dirty: bool,
}

impl EntropyScratch {
    pub(crate) fn new() -> Self {
        Self {
            last_huff_table: None,
            fse_tables: FseTables::new(),
            huff_fse_scratch: FSETable::empty(),
            block_scratch: Vec::new(),
            lit_buf: Vec::new(),
            seq_buf: Vec::new(),
            seq_codes: Vec::new(),
            loaded_dict_uid: 0,
            huff_dirty: true,
            ll_dirty: true,
            ml_dirty: true,
            of_dirty: true,
        }
    }

    pub(crate) fn reset_for_dict(&mut self, dict: Option<&EncoderDictionary>) {
        if let Some(dict) = dict {
            if self.loaded_dict_uid == dict.uid {
                if self.huff_dirty {
                    self.last_huff_table = dict.huff_table.clone();
                    self.huff_dirty = false;
                }
                if self.ll_dirty {
                    self.fse_tables
                        .ll_slot
                        .set_from_option(dict.fse_ll.as_ref());
                    self.ll_dirty = false;
                }
                if self.ml_dirty {
                    self.fse_tables
                        .ml_slot
                        .set_from_option(dict.fse_ml.as_ref());
                    self.ml_dirty = false;
                }
                if self.of_dirty {
                    self.fse_tables
                        .of_slot
                        .set_from_option(dict.fse_of.as_ref());
                    self.of_dirty = false;
                }
            } else {
                self.last_huff_table = dict.huff_table.clone();
                self.fse_tables
                    .ll_slot
                    .set_from_option(dict.fse_ll.as_ref());
                self.fse_tables
                    .ml_slot
                    .set_from_option(dict.fse_ml.as_ref());
                self.fse_tables
                    .of_slot
                    .set_from_option(dict.fse_of.as_ref());
                self.loaded_dict_uid = dict.uid;
                self.huff_dirty = false;
                self.ll_dirty = false;
                self.ml_dirty = false;
                self.of_dirty = false;
            }
        } else {
            self.loaded_dict_uid = 0;
            self.last_huff_table = None;
            self.fse_tables.ll_slot.clear();
            self.fse_tables.ml_slot.clear();
            self.fse_tables.of_slot.clear();
            self.huff_dirty = true;
            self.ll_dirty = true;
            self.ml_dirty = true;
            self.of_dirty = true;
        }
    }
}

pub(crate) struct CompressState<M: Matcher> {
    pub(crate) matcher: M,
    pub(crate) entropy: EntropyScratch,
}

/// The `Window_Size` the frame header must declare for `level`.
///
/// A decoder sizes its history buffer from this number, so it has to be at
/// least the largest back-reference distance the match finder that will
/// *actually run* for `level` can emit. Getting it from the wrong match finder
/// is issue #9: the header said 128 KiB for every level while `MatchState`
/// reached up to 4 MiB back, and C zstd — which, unlike our own decoder, keeps
/// exactly what it was told to keep — read the far offsets as garbage.
///
/// So this function must stay the *only* place either encoder computes the
/// declared window, and each arm must ask the same source the corresponding
/// match finder is bounded by:
///
/// * `Uncompressed` emits raw blocks and no back-references at all; the
///   driver's window is an honest over-declaration.
/// * `Fastest` matches through the [`Matcher`], so ask the matcher.
/// * Every other level matches through [`MatchState`], whose search bounds
///   `dist <= encoder_params_for_level(level, None).window_size()` and whose
///   retained history is capped at the same value.
pub(crate) fn header_window_size<M: Matcher>(level: CompressionLevel, matcher: &M) -> u64 {
    match level {
        CompressionLevel::Uncompressed | CompressionLevel::Fastest => matcher.window_size(),
        CompressionLevel::Default
        | CompressionLevel::Better
        | CompressionLevel::Best
        | CompressionLevel::Level(_) => {
            encoder_params_for_level(level.to_level(), None).window_size() as u64
        }
    }
}

impl<R: Read, W: Write> FrameCompressor<R, W, MatchGeneratorDriver> {
    /// Create a new `FrameCompressor`
    pub fn new(compression_level: CompressionLevel) -> Self {
        Self {
            uncompressed_data: None,
            compressed_data: None,
            compression_level,
            dictionary: None,
            state: CompressState {
                matcher: MatchGeneratorDriver::new(1024 * 128, 1),
                entropy: EntropyScratch::new(),
            },
            match_state: None,
            content_checksum: false,
            hasher: XxHash64::with_seed(0),
        }
    }
}

impl<R: Read, W: Write, M: Matcher> FrameCompressor<R, W, M> {
    /// Create a new `FrameCompressor` with a custom matching algorithm implementation
    pub fn new_with_matcher(matcher: M, compression_level: CompressionLevel) -> Self {
        Self {
            uncompressed_data: None,
            compressed_data: None,
            dictionary: None,
            state: CompressState {
                matcher,
                entropy: EntropyScratch::new(),
            },
            match_state: None,
            compression_level,
            content_checksum: false,
            hasher: XxHash64::with_seed(0),
        }
    }

    /// Before calling [FrameCompressor::compress] you need to set the source.
    ///
    /// This is the data that is compressed and written into the drain.
    pub fn set_source(&mut self, uncompressed_data: R) -> Option<R> {
        self.uncompressed_data.replace(uncompressed_data)
    }

    /// Before calling [FrameCompressor::compress] you need to set the drain.
    ///
    /// As the compressor compresses data, the drain serves as a place for the output to be writte.
    pub fn set_drain(&mut self, compressed_data: W) -> Option<W> {
        self.compressed_data.replace(compressed_data)
    }

    /// Set a dictionary to use during compression.
    ///
    /// When a dictionary is set, the dictionary ID is written into the frame header
    /// and the dictionary content is used as match history for finding back-references.
    /// The decoder must use the same dictionary (matched by ID) to decompress.
    pub fn set_dictionary(&mut self, dictionary: EncoderDictionary) -> Option<EncoderDictionary> {
        self.dictionary.replace(dictionary)
    }

    /// Clear the dictionary so subsequent frames are compressed without one.
    pub fn clear_dictionary(&mut self) -> Option<EncoderDictionary> {
        self.dictionary.take()
    }

    /// Enable or disable the RFC 8878 32-bit XXH64 content checksum footer
    /// (defaults to `false`, matching reference `libzstd`).
    pub fn set_content_checksum(&mut self, enable: bool) {
        self.content_checksum = enable;
    }

    /// Returns whether frames compressed by this compressor include an RFC 8878
    /// 32-bit XXH64 content checksum footer.
    #[inline]
    pub fn content_checksum(&self) -> bool {
        self.content_checksum
    }

    /// Compress the uncompressed data from the provided source as one Zstd frame and write it to the provided drain
    ///
    /// This will repeatedly call [Read::read] on the source to fill up blocks until the source returns 0 on the read call.
    /// Also [Write::write_all] will be called on the drain after each block has been encoded.
    ///
    /// To avoid endlessly encoding from a potentially endless source (like a network socket) you can use the
    /// [Read::take] function
    pub fn compress(&mut self) {
        // Clearing buffers to allow re-using of the compressor
        self.state.matcher.reset(self.compression_level);
        self.state.entropy.reset_for_dict(self.dictionary.as_ref());
        let mut match_state_reset = false;
        if self.content_checksum {
            self.hasher = XxHash64::with_seed(0);
        }
        let source = self.uncompressed_data.as_mut().unwrap();
        let drain = self.compressed_data.as_mut().unwrap();
        let output: &mut Vec<u8> = &mut Vec::with_capacity(1024 * 130);

        let dict_id = self.dictionary.as_ref().map(|d| d.id as u64);
        // When a dictionary is set, route `Fastest` through Level 1 so the
        // dictionary history and trained entropy tables are actually used.
        let effective_level = if self.dictionary.is_some()
            && matches!(self.compression_level, CompressionLevel::Fastest)
        {
            CompressionLevel::Level(1)
        } else {
            self.compression_level
        };

        let header = FrameHeader {
            frame_content_size: None,
            single_segment: false,
            content_checksum: self.content_checksum,
            dictionary_id: dict_id,
            window_size: Some(header_window_size(effective_level, &self.state.matcher)),
        };
        header.serialize(output);

        let mut is_first_block = true;
        // Reusable 128 KiB read buffer for non-Fastest levels (avoids allocating
        // and zero-filling a fresh 128 KiB Vec from `matcher.get_next_space()` on
        // every block only to drop it immediately afterward).
        let use_legacy_matcher = matches!(effective_level, CompressionLevel::Fastest);
        let mut reusable_block: Vec<u8> = if use_legacy_matcher {
            Vec::new()
        } else {
            alloc::vec![0u8; 1024 * 128]
        };

        loop {
            let mut uncompressed_data = if use_legacy_matcher {
                self.state.matcher.get_next_space()
            } else {
                reusable_block.resize(1024 * 128, 0);
                core::mem::take(&mut reusable_block)
            };
            let mut read_bytes = 0;
            let last_block;
            'read_loop: loop {
                let new_bytes = source.read(&mut uncompressed_data[read_bytes..]).unwrap();
                if new_bytes == 0 {
                    last_block = true;
                    break 'read_loop;
                }
                read_bytes += new_bytes;
                if read_bytes == uncompressed_data.len() {
                    last_block = false;
                    break 'read_loop;
                }
            }
            uncompressed_data.truncate(read_bytes);
            if self.content_checksum {
                self.hasher.write(&uncompressed_data);
            }
            if uncompressed_data.is_empty() {
                let header = BlockHeader {
                    last_block: true,
                    block_type: crate::blocks::block::BlockType::Raw,
                    block_size: 0,
                };
                header.serialize(output);
                drain.write_all(output).unwrap();
                output.clear();
                break;
            }

            let dict_content = self.dictionary.as_ref().map(|d| d.content.as_slice());
            let dict_rep = self.dictionary.as_ref().map(|d| d.offset_hist);

            match effective_level {
                CompressionLevel::Uncompressed => {
                    let header = BlockHeader {
                        last_block,
                        block_type: crate::blocks::block::BlockType::Raw,
                        block_size: read_bytes.try_into().unwrap(),
                    };
                    header.serialize(output);
                    output.extend_from_slice(&uncompressed_data);
                    reusable_block = uncompressed_data;
                }
                CompressionLevel::Fastest => {
                    compress_fastest(&mut self.state, last_block, uncompressed_data, output)
                }
                CompressionLevel::Default
                | CompressionLevel::Better
                | CompressionLevel::Best
                | CompressionLevel::Level(_) => {
                    let level = effective_level.to_level();

                    // Lazily create the cross-block match state on the first
                    // zstd-level block. This persists across all blocks in
                    // the frame, allowing cross-block match references.
                    //
                    // `encoder_params_for_level`, with the same arguments
                    // `header_window_size` used above — that is what keeps the
                    // declared window equal to the reachable one.
                    let params = encoder_params_for_level(level, None);
                    if !match_state_reset {
                        match &mut self.match_state {
                            Some(ms) => ms.reset(&params),
                            None => self.match_state = Some(MatchState::new(&params)),
                        }
                        match_state_reset = true;
                    }

                    // Pre-split: determine sub-block boundaries based on byte
                    // distribution fingerprints. This allows per-block entropy
                    // tables tuned to local statistics, significantly improving
                    // compression ratio on mixed data.
                    let boundaries =
                        super::block_splitter::find_split_points(&uncompressed_data, level);
                    let num_sub_blocks = boundaries.len() - 1;

                    for (sub_idx, window) in boundaries.windows(2).enumerate() {
                        let sub_start = window[0];
                        let sub_end = window[1];
                        let sub_data = &uncompressed_data[sub_start..sub_end];
                        let is_last_sub_block = sub_idx == num_sub_blocks - 1;
                        let sub_last_block = last_block && is_last_sub_block;

                        // Dict content/rep are passed on first block for seeding;
                        // MatchState handles subsequent blocks via its window.
                        let dict_for_block = if is_first_block && sub_idx == 0 {
                            dict_content
                        } else {
                            None
                        };
                        let rep_for_block = if is_first_block && sub_idx == 0 {
                            dict_rep
                        } else {
                            None
                        };
                        super::levels::zstd_levels::compress_level(
                            &mut self.state.entropy,
                            sub_last_block,
                            sub_data,
                            level,
                            None,
                            output,
                            dict_for_block,
                            rep_for_block,
                            self.match_state.as_mut(),
                        );
                    }

                    // Recycle the block buffer for the next iteration (zero alloc).
                    reusable_block = uncompressed_data;
                }
            }
            is_first_block = false;
            drain.write_all(output).unwrap();
            output.clear();
            if last_block {
                break;
            }
        }

        // If content checksums are enabled, write the low 32 bits of XXH64 at
        // the end of the frame (RFC 8878 Section 3.1.2).
        if self.content_checksum {
            let content_checksum = self.hasher.finish();
            drain
                .write_all(&(content_checksum as u32).to_le_bytes())
                .unwrap();
        }
    }

    /// Get a mutable reference to the source
    pub fn source_mut(&mut self) -> Option<&mut R> {
        self.uncompressed_data.as_mut()
    }

    /// Get a mutable reference to the drain
    pub fn drain_mut(&mut self) -> Option<&mut W> {
        self.compressed_data.as_mut()
    }

    /// Get a reference to the source
    pub fn source(&self) -> Option<&R> {
        self.uncompressed_data.as_ref()
    }

    /// Get a reference to the drain
    pub fn drain(&self) -> Option<&W> {
        self.compressed_data.as_ref()
    }

    /// Retrieve the source
    pub fn take_source(&mut self) -> Option<R> {
        self.uncompressed_data.take()
    }

    /// Retrieve the drain
    pub fn take_drain(&mut self) -> Option<W> {
        self.compressed_data.take()
    }

    /// Before calling [FrameCompressor::compress] you can replace the matcher
    pub fn replace_matcher(&mut self, mut match_generator: M) -> M {
        core::mem::swap(&mut match_generator, &mut self.state.matcher);
        match_generator
    }

    /// Before calling [FrameCompressor::compress] you can replace the compression level
    pub fn set_compression_level(
        &mut self,
        compression_level: CompressionLevel,
    ) -> CompressionLevel {
        let old = self.compression_level;
        self.compression_level = compression_level;
        old
    }

    /// Get the current compression level
    pub fn compression_level(&self) -> CompressionLevel {
        self.compression_level
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::FrameCompressor;
    use crate::common::MAGIC_NUM;
    use crate::decoding::FrameDecoder;
    use alloc::vec::Vec;

    #[test]
    fn frame_starts_with_magic_num() {
        let mock_data = [1_u8, 2, 3].as_slice();
        let mut output: Vec<u8> = Vec::new();
        let mut compressor = FrameCompressor::new(super::CompressionLevel::Uncompressed);
        compressor.set_source(mock_data);
        compressor.set_drain(&mut output);

        compressor.compress();
        assert!(output.starts_with(&MAGIC_NUM.to_le_bytes()));
    }

    #[test]
    fn very_simple_raw_compress() {
        let mock_data = [1_u8, 2, 3].as_slice();
        let mut output: Vec<u8> = Vec::new();
        let mut compressor = FrameCompressor::new(super::CompressionLevel::Uncompressed);
        compressor.set_source(mock_data);
        compressor.set_drain(&mut output);

        compressor.compress();
    }

    #[test]
    fn very_simple_compress() {
        let mut mock_data = vec![0; 1 << 17];
        mock_data.extend(vec![1; (1 << 17) - 1]);
        mock_data.extend(vec![2; (1 << 18) - 1]);
        mock_data.extend(vec![2; 1 << 17]);
        mock_data.extend(vec![3; (1 << 17) - 1]);
        let mut output: Vec<u8> = Vec::new();
        let mut compressor = FrameCompressor::new(super::CompressionLevel::Uncompressed);
        compressor.set_source(mock_data.as_slice());
        compressor.set_drain(&mut output);

        compressor.compress();

        let mut decoder = FrameDecoder::new();
        let mut decoded = Vec::with_capacity(mock_data.len());
        decoder.decode_all_to_vec(&output, &mut decoded).unwrap();
        assert_eq!(mock_data, decoded);

        let mut decoded = Vec::new();
        zstd::stream::copy_decode(output.as_slice(), &mut decoded).unwrap();
        assert_eq!(mock_data, decoded);
    }

    #[test]
    fn rle_compress() {
        let mock_data = vec![0; 1 << 19];
        let mut output: Vec<u8> = Vec::new();
        let mut compressor = FrameCompressor::new(super::CompressionLevel::Uncompressed);
        compressor.set_source(mock_data.as_slice());
        compressor.set_drain(&mut output);

        compressor.compress();

        let mut decoder = FrameDecoder::new();
        let mut decoded = Vec::with_capacity(mock_data.len());
        decoder.decode_all_to_vec(&output, &mut decoded).unwrap();
        assert_eq!(mock_data, decoded);
    }

    #[test]
    fn aaa_compress() {
        let mock_data = vec![0, 1, 3, 4, 5];
        let mut output: Vec<u8> = Vec::new();
        let mut compressor = FrameCompressor::new(super::CompressionLevel::Uncompressed);
        compressor.set_source(mock_data.as_slice());
        compressor.set_drain(&mut output);

        compressor.compress();

        let mut decoder = FrameDecoder::new();
        let mut decoded = Vec::with_capacity(mock_data.len());
        decoder.decode_all_to_vec(&output, &mut decoded).unwrap();
        assert_eq!(mock_data, decoded);

        let mut decoded = Vec::new();
        zstd::stream::copy_decode(output.as_slice(), &mut decoded).unwrap();
        assert_eq!(mock_data, decoded);
    }

    #[cfg(feature = "std")]
    #[test]
    fn fuzz_targets() {
        use std::io::Read;
        fn decode_ruzstd(data: &mut dyn std::io::Read) -> Vec<u8> {
            let mut decoder = crate::decoding::StreamingDecoder::new(data).unwrap();
            let mut result: Vec<u8> = Vec::new();
            decoder.read_to_end(&mut result).expect("Decoding failed");
            result
        }

        fn decode_ruzstd_writer(mut data: impl Read) -> Vec<u8> {
            let mut decoder = crate::decoding::FrameDecoder::new();
            decoder.reset(&mut data).unwrap();
            let mut result = vec![];
            while !decoder.is_finished() || decoder.can_collect() > 0 {
                decoder
                    .decode_blocks(
                        &mut data,
                        crate::decoding::BlockDecodingStrategy::UptoBytes(1024 * 1024),
                    )
                    .unwrap();
                decoder.collect_to_writer(&mut result).unwrap();
            }
            result
        }

        fn encode_zstd(data: &[u8]) -> Result<Vec<u8>, std::io::Error> {
            zstd::stream::encode_all(std::io::Cursor::new(data), 3)
        }

        fn encode_ruzstd_uncompressed(data: &mut dyn std::io::Read) -> Vec<u8> {
            let mut input = Vec::new();
            data.read_to_end(&mut input).unwrap();

            crate::encoding::compress_to_vec(
                input.as_slice(),
                crate::encoding::CompressionLevel::Uncompressed,
            )
        }

        fn encode_ruzstd_compressed(data: &mut dyn std::io::Read) -> Vec<u8> {
            let mut input = Vec::new();
            data.read_to_end(&mut input).unwrap();

            crate::encoding::compress_to_vec(
                input.as_slice(),
                crate::encoding::CompressionLevel::Fastest,
            )
        }

        fn decode_zstd(data: &[u8]) -> Result<Vec<u8>, std::io::Error> {
            let mut output = Vec::new();
            zstd::stream::copy_decode(data, &mut output)?;
            Ok(output)
        }
        if std::fs::exists("fuzz/artifacts/interop").unwrap_or(false) {
            for file in std::fs::read_dir("fuzz/artifacts/interop").unwrap() {
                if file.as_ref().unwrap().file_type().unwrap().is_file() {
                    let data = std::fs::read(file.unwrap().path()).unwrap();
                    let data = data.as_slice();
                    // Decoding
                    let compressed = encode_zstd(data).unwrap();
                    let decoded = decode_ruzstd(&mut compressed.as_slice());
                    let decoded2 = decode_ruzstd_writer(&mut compressed.as_slice());
                    assert!(
                        decoded == data,
                        "Decoded data did not match the original input during decompression"
                    );
                    assert_eq!(
                        decoded2, data,
                        "Decoded data did not match the original input during decompression"
                    );

                    // Encoding
                    // Uncompressed encoding
                    let mut input = data;
                    let compressed = encode_ruzstd_uncompressed(&mut input);
                    let decoded = decode_zstd(&compressed).unwrap();
                    assert_eq!(
                        decoded, data,
                        "Decoded data did not match the original input during compression"
                    );
                    // Compressed encoding
                    let mut input = data;
                    let compressed = encode_ruzstd_compressed(&mut input);
                    let decoded = decode_zstd(&compressed).unwrap();
                    assert_eq!(
                        decoded, data,
                        "Decoded data did not match the original input during compression"
                    );
                }
            }
        }
    }

    // -------------------------------------------------------------------
    // Dictionary compression tests
    // -------------------------------------------------------------------

    fn make_test_dict_content() -> Vec<u8> {
        let mut content = Vec::new();
        for _ in 0..20 {
            content.extend_from_slice(b"the quick brown fox jumps over the lazy dog ");
        }
        content
    }

    fn make_raw_dict(id: u32, content: &[u8]) -> super::EncoderDictionary {
        super::EncoderDictionary::new_raw(id, content.to_vec())
    }

    #[test]
    fn dict_compress_default_roundtrip_our_decoder() {
        let dict_content = make_test_dict_content();
        let dict = make_raw_dict(42, &dict_content);

        let mut data = Vec::new();
        data.extend_from_slice(b"the quick brown fox jumps over ");
        data.extend_from_slice(b"something unique here ");
        data.extend_from_slice(b"the lazy dog the quick brown fox ");
        for _ in 0..10 {
            data.extend_from_slice(b"the quick brown fox jumps over the lazy dog ");
        }

        let compressed = crate::encoding::compress_to_vec_with_dict(
            data.as_slice(),
            super::CompressionLevel::Default,
            &dict,
        );

        let mut decoder = FrameDecoder::new();
        let decoding_dict =
            crate::decoding::dictionary::Dictionary::new_raw(42, dict_content.clone());
        decoder.add_dict(decoding_dict).unwrap();
        let mut decoded = Vec::with_capacity(data.len() + 1024);
        decoder
            .decode_all_to_vec(&compressed, &mut decoded)
            .unwrap();
        assert_eq!(decoded, data, "our decoder: dictionary roundtrip failed");
    }

    #[test]
    fn dict_compress_c_zstd_can_decompress() {
        let phrase = b"the quick brown fox jumps over the lazy dog ";
        let mut samples: Vec<Vec<u8>> = Vec::new();
        for i in 0..100 {
            let mut sample = Vec::new();
            for _ in 0..(3 + i % 5) {
                sample.extend_from_slice(phrase);
            }
            sample.extend_from_slice(alloc::format!(" sample {i} ").as_bytes());
            samples.push(sample);
        }
        let sample_refs: Vec<&[u8]> = samples.iter().map(|s| s.as_slice()).collect();
        let trained_dict = zstd::dict::from_samples(&sample_refs, 4096)
            .expect("failed to train dictionary with C zstd");

        let encoder_dict = super::EncoderDictionary::from_formatted(&trained_dict)
            .expect("failed to parse trained dictionary");

        let mut data = Vec::new();
        for _ in 0..15 {
            data.extend_from_slice(phrase);
        }
        data.extend_from_slice(b"and some unique trailing data!");

        let compressed = crate::encoding::compress_to_vec_with_dict(
            data.as_slice(),
            super::CompressionLevel::Default,
            &encoder_dict,
        );

        let mut decompressor = zstd::bulk::Decompressor::with_dictionary(&trained_dict)
            .expect("C zstd failed to create decompressor with dictionary");
        let decompressed = decompressor
            .decompress(&compressed, 1 << 20)
            .expect("C zstd failed to decompress with dictionary");

        assert_eq!(
            decompressed, data,
            "C zstd: dictionary decompression mismatch"
        );
    }

    #[test]
    fn dict_compress_improves_ratio() {
        let dict_content = make_test_dict_content();
        let dict = make_raw_dict(99, &dict_content);

        let mut data = Vec::new();
        for _ in 0..5 {
            data.extend_from_slice(b"the quick brown fox jumps over the lazy dog ");
        }

        let compressed_with = crate::encoding::compress_to_vec_with_dict(
            data.as_slice(),
            super::CompressionLevel::Default,
            &dict,
        );
        let compressed_without =
            crate::encoding::compress_to_vec(data.as_slice(), super::CompressionLevel::Default);

        assert!(
            compressed_with.len() <= compressed_without.len(),
            "dict should not be worse: with={}, without={}",
            compressed_with.len(),
            compressed_without.len(),
        );
    }

    #[test]
    fn dict_compress_multiple_levels() {
        let dict_content = make_test_dict_content();
        let dict = make_raw_dict(1, &dict_content);

        let mut data = Vec::new();
        for _ in 0..10 {
            data.extend_from_slice(b"the quick brown fox jumps over the lazy dog ");
        }
        data.extend_from_slice(b"unique tail bytes");

        for level in [
            super::CompressionLevel::Default,
            super::CompressionLevel::Better,
            super::CompressionLevel::Best,
            super::CompressionLevel::Level(5),
            super::CompressionLevel::Level(9),
        ] {
            let compressed =
                crate::encoding::compress_to_vec_with_dict(data.as_slice(), level, &dict);
            let mut decoder = FrameDecoder::new();
            let decoding_dict =
                crate::decoding::dictionary::Dictionary::new_raw(1, dict_content.clone());
            decoder.add_dict(decoding_dict).unwrap();
            let mut decoded = Vec::with_capacity(data.len() + 1024);
            decoder
                .decode_all_to_vec(&compressed, &mut decoded)
                .unwrap();
            assert_eq!(
                decoded, data,
                "dictionary roundtrip failed at level {level:?}"
            );
        }
    }

    #[test]
    fn dict_frame_header_contains_dict_id() {
        let dict = make_raw_dict(123, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let data = vec![0u8; 100];
        let compressed = crate::encoding::compress_to_vec_with_dict(
            data.as_slice(),
            super::CompressionLevel::Default,
            &dict,
        );
        let (header, _) = crate::decoding::frame::read_frame_header(compressed.as_slice()).unwrap();
        assert_eq!(
            header.dictionary_id(),
            Some(123),
            "frame header should contain dictionary ID 123"
        );
    }

    #[test]
    fn dict_compress_empty_input() {
        let dict = make_raw_dict(1, &make_test_dict_content());
        let data: &[u8] = &[];
        let compressed = crate::encoding::compress_to_vec_with_dict(
            data,
            super::CompressionLevel::Default,
            &dict,
        );
        let mut decoder = FrameDecoder::new();
        let decoding_dict =
            crate::decoding::dictionary::Dictionary::new_raw(1, make_test_dict_content());
        decoder.add_dict(decoding_dict).unwrap();
        let mut decoded = Vec::with_capacity(1024);
        decoder
            .decode_all_to_vec(&compressed, &mut decoded)
            .unwrap();
        assert!(decoded.is_empty());
    }

    #[test]
    fn encoder_dictionary_new_raw() {
        let dict = super::EncoderDictionary::new_raw(42, vec![1, 2, 3]);
        assert_eq!(dict.id, 42);
        assert_eq!(dict.content, vec![1, 2, 3]);
        assert_eq!(dict.offset_hist, [1, 4, 8]);
    }

    #[test]
    #[should_panic(expected = "dictionary ID must be non-zero")]
    fn encoder_dictionary_rejects_zero_id() {
        super::EncoderDictionary::new_raw(0, vec![1, 2, 3]);
    }
}
