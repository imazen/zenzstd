//! Reusable, allocation-amortized Zstandard compressor.

use alloc::vec::Vec;

use crate::common::MAX_BLOCK_SIZE;
use crate::dict::EncoderDictionary;
use crate::encoding::CompressionLevel;
use crate::encoding::block_header::BlockHeader;
use crate::encoding::block_splitter;
use crate::encoding::compress_params::encoder_params_for_level;
use crate::encoding::frame_compressor::EntropyScratch;
use crate::encoding::frame_header::FrameHeader;
use crate::encoding::ldm::{LdmMatch, LdmState, MAX_LDM_WINDOW_LOG, MIN_WINDOW_LOG};
use crate::encoding::levels::zstd_levels::{
    compress_level, compress_level_attached_dict, compress_level_slice, compress_level_slice_ldm,
};
use crate::encoding::match_state::DictMatchCache;
use crate::encoding::zstd_match::MatchState;
use crate::error::CompressError;
use crate::xxhash64::XxHash64;

/// Reusable Zstandard compressor with configurable level, content checksum,
/// dictionary, and cooperative cancellation.
///
/// Reusing a single `Compressor` across payloads amortizes match-finder hash
/// tables, FSE/Huffman scratch tables, and intermediate buffers, avoiding
/// per-call multi-megabyte allocations.
///
/// ```
/// use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};
///
/// let data = b"the quick brown fox jumps over the lazy dog, again and again";
/// let mut comp = Compressor::new(CompressionLevel::Default).with_checksum(true);
/// let compressed = comp.compress_to_vec(data, Unstoppable).unwrap();
///
/// let mut dec = Decompressor::new();
/// let restored = dec.decompress_to_vec(&compressed, Unstoppable).unwrap();
/// assert_eq!(restored, data);
/// ```
pub struct Compressor {
    level: CompressionLevel,
    content_checksum: bool,
    ldm: bool,
    window_log: Option<u32>,
    dictionary: Option<EncoderDictionary>,
    dict_match_cache: Option<DictMatchCache>,
    state: EntropyScratch,
    match_state: Option<MatchState>,
    ldm_state: Option<LdmState>,
    ldm_matches: Vec<LdmMatch>,
    frame_scratch: Vec<u8>,
}

impl core::fmt::Debug for Compressor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Compressor")
            .field("level", &self.level)
            .field("content_checksum", &self.content_checksum)
            .field("ldm", &self.ldm)
            .field("window_log", &self.window_log)
            .field("dictionary_id", &self.dictionary.as_ref().map(|d| d.id))
            .finish()
    }
}

impl Default for Compressor {
    fn default() -> Self {
        Self::new(CompressionLevel::Default)
    }
}

impl Compressor {
    /// Create a new compressor at `level` (checksum and long-distance matching
    /// disabled by default, matching reference `libzstd`).
    pub fn new(level: CompressionLevel) -> Self {
        Self {
            level,
            content_checksum: false,
            ldm: false,
            window_log: None,
            dictionary: None,
            dict_match_cache: None,
            state: EntropyScratch::new(),
            match_state: None,
            ldm_state: None,
            ldm_matches: Vec::new(),
            frame_scratch: Vec::new(),
        }
    }

    /// Builder-style setter for the compression level.
    pub fn with_level(mut self, level: CompressionLevel) -> Self {
        self.level = level;
        self
    }

    /// Set the compression level for subsequent frames.
    pub fn set_level(&mut self, level: CompressionLevel) -> &mut Self {
        self.level = level;
        self
    }

    /// Returns the active compression level.
    #[inline]
    pub fn level(&self) -> CompressionLevel {
        self.level
    }

    /// Builder-style setter for the RFC 8878 32-bit XXH64 content checksum
    /// footer (defaults to `false`).
    pub fn with_checksum(mut self, enable: bool) -> Self {
        self.content_checksum = enable;
        self
    }

    /// Enable or disable the RFC 8878 32-bit XXH64 content checksum footer.
    pub fn set_checksum(&mut self, enable: bool) -> &mut Self {
        self.content_checksum = enable;
        self
    }

    /// Returns whether frames include an RFC 8878 content checksum footer.
    #[inline]
    pub fn checksum(&self) -> bool {
        self.content_checksum
    }

    /// Builder-style setter for Long-Distance Matching (LDM), matching
    /// `libzstd`'s `--long` / `ZSTD_c_enableLongDistanceMatching`.
    ///
    /// When enabled (defaults to `false`), a content-defined 64-byte rolling
    /// hash finds repeated blocks separated by up to 128 MiB (`window_log = 27`,
    /// or [`Self::with_window_log`] if overridden) while the normal level
    /// strategy compresses the gaps between them.
    pub fn with_ldm(mut self, enable: bool) -> Self {
        self.ldm = enable;
        self
    }

    /// Enable or disable Long-Distance Matching (LDM) for subsequent frames.
    pub fn set_ldm(&mut self, enable: bool) -> &mut Self {
        self.ldm = enable;
        self
    }

    /// Returns whether Long-Distance Matching (LDM) is enabled.
    #[inline]
    pub fn ldm(&self) -> bool {
        self.ldm
    }

    /// Builder-style override for the maximum match window size as a power of
    /// two (`10..=27`, i.e., 1 KiB..=128 MiB; `None` selects the level default,
    /// or auto-sizes up to 128 MiB when LDM is enabled).
    pub fn with_window_log(mut self, window_log: Option<u32>) -> Self {
        self.window_log = window_log.map(|w| w.clamp(MIN_WINDOW_LOG, MAX_LDM_WINDOW_LOG));
        self
    }

    /// Override the maximum match window size (`10..=27`, or `None` for automatic).
    pub fn set_window_log(&mut self, window_log: Option<u32>) -> &mut Self {
        self.window_log = window_log.map(|w| w.clamp(MIN_WINDOW_LOG, MAX_LDM_WINDOW_LOG));
        self
    }

    /// Returns the explicit `window_log` override, if any.
    #[inline]
    pub fn window_log(&self) -> Option<u32> {
        self.window_log
    }

    /// Builder-style setter for an [`EncoderDictionary`].
    pub fn with_dictionary(mut self, dict: EncoderDictionary) -> Self {
        self.dictionary = Some(dict);
        self.dict_match_cache = None;
        self
    }

    /// Parse a formatted RFC 8878 dictionary and attach it to this compressor.
    pub fn with_formatted_dictionary(mut self, raw_dict: &[u8]) -> Result<Self, CompressError> {
        self.set_formatted_dictionary(raw_dict)?;
        Ok(self)
    }

    /// Set an [`EncoderDictionary`] for subsequent frames.
    pub fn set_dictionary(&mut self, dict: EncoderDictionary) -> &mut Self {
        self.dictionary = Some(dict);
        self.dict_match_cache = None;
        self
    }

    /// Parse a formatted RFC 8878 dictionary and set it for subsequent frames.
    pub fn set_formatted_dictionary(
        &mut self,
        raw_dict: &[u8],
    ) -> Result<&mut Self, CompressError> {
        let dict = EncoderDictionary::from_formatted(raw_dict)
            .map_err(|_| CompressError::InvalidDictionary)?;
        self.dictionary = Some(dict);
        self.dict_match_cache = None;
        Ok(self)
    }

    /// Remove any attached dictionary.
    pub fn clear_dictionary(&mut self) -> &mut Self {
        self.dictionary = None;
        self.dict_match_cache = None;
        self
    }

    /// Conservative upper bound on the compressed Zstandard frame size (in
    /// bytes) for an input of `input_len` bytes, matching `ZSTD_compressBound`.
    #[inline]
    pub const fn compress_bound(input_len: usize) -> usize {
        let extra = if input_len < 128 * 1024 {
            (128 * 1024 - input_len) >> 11
        } else {
            0
        };
        input_len
            .saturating_add(input_len >> 8)
            .saturating_add(extra)
            .saturating_add(64)
    }

    /// Compress `input` into the caller-supplied `output` slice, returning the
    /// number of bytes written.
    ///
    /// Size `output` with [`Self::compress_bound`] to guarantee enough room;
    /// returns [`CompressError::InsufficientSpace`] if `output` is too small.
    /// Polls `stop` before every Zstandard block (up to 128 KiB).
    pub fn compress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        stop: impl enough::Stop,
    ) -> Result<usize, CompressError> {
        let stop: &dyn enough::Stop = &stop;
        self.compress_slice_dyn(input, output, stop.live())
    }

    fn compress_slice_dyn(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        stop: Option<&dyn enough::Stop>,
    ) -> Result<usize, CompressError> {
        let mut scratch = core::mem::take(&mut self.frame_scratch);
        scratch.clear();
        let res = self.compress_into_dyn(input, &mut scratch, stop);
        let res = match res {
            Ok(written) => {
                if written > output.len() {
                    Err(CompressError::InsufficientSpace {
                        needed: written,
                        available: output.len(),
                    })
                } else {
                    output[..written].copy_from_slice(&scratch[..written]);
                    Ok(written)
                }
            }
            Err(e) => Err(e),
        };
        self.frame_scratch = scratch;
        res
    }

    /// Compress `input`, appending the resulting Zstandard frame into `output`
    /// and returning the number of bytes appended.
    ///
    /// On error (e.g., cancellation), `output` is truncated back to its
    /// original length.
    pub fn compress_into(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        stop: impl enough::Stop,
    ) -> Result<usize, CompressError> {
        let stop: &dyn enough::Stop = &stop;
        self.compress_into_dyn(input, output, stop.live())
    }

    /// Compress `input` into a freshly allocated `Vec<u8>`.
    pub fn compress_to_vec(
        &mut self,
        input: &[u8],
        stop: impl enough::Stop,
    ) -> Result<Vec<u8>, CompressError> {
        let mut out = Vec::new();
        let stop: &dyn enough::Stop = &stop;
        self.compress_into_dyn(input, &mut out, stop.live())?;
        Ok(out)
    }

    fn compress_into_dyn(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<usize, CompressError> {
        let start_len = output.len();
        match self.compress_frame_inner(input, output, stop) {
            Ok(()) => Ok(output.len() - start_len),
            Err(e) => {
                output.truncate(start_len);
                Err(e)
            }
        }
    }

    fn compress_frame_inner(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<(), CompressError> {
        if let Some(s) = stop {
            s.check()?;
        }

        // Seed or clear per-frame entropy table history.
        self.state.reset_for_dict(self.dictionary.as_ref());

        let src_len_u64 = input.len() as u64;
        let dict_id = self
            .dictionary
            .as_ref()
            .and_then(|d| (d.id != 0).then_some(u64::from(d.id)));

        if matches!(self.level, CompressionLevel::Uncompressed) || input.is_empty() {
            let single_segment = self.dictionary.is_none();
            let header = FrameHeader {
                frame_content_size: Some(src_len_u64),
                single_segment,
                content_checksum: self.content_checksum,
                dictionary_id: dict_id,
                window_size: if single_segment {
                    None
                } else {
                    Some(src_len_u64.max(1024))
                },
            };
            header.serialize(output);

            if input.is_empty() {
                let bh = BlockHeader {
                    last_block: true,
                    block_type: crate::blocks::block::BlockType::Raw,
                    block_size: 0,
                };
                bh.serialize(output);
            } else {
                let max_block = MAX_BLOCK_SIZE as usize;
                let mut offset = 0usize;
                while offset < input.len() {
                    if let Some(s) = stop {
                        s.check()?;
                    }
                    let end = (offset + max_block).min(input.len());
                    let chunk = &input[offset..end];
                    let last_block = end == input.len();
                    let bh = BlockHeader {
                        last_block,
                        block_type: crate::blocks::block::BlockType::Raw,
                        block_size: chunk.len() as u32,
                    };
                    bh.serialize(output);
                    output.extend_from_slice(chunk);
                    offset = end;
                }
            }

            if self.content_checksum {
                let mut hasher = XxHash64::with_seed(0);
                hasher.write(input);
                let checksum = hasher.finish() as u32;
                output.extend_from_slice(&checksum.to_le_bytes());
            }
            return Ok(());
        }

        let level_num = self.level.to_level();
        // Match C libzstd's `ZSTD_getCParams(level, srcSize, dictSize)`: size table
        // selection accounts for `srcSize + dictSize` so a 1 KiB payload with a
        // 16 KiB dictionary selects the 128 KiB parameter table instead of the
        // 16 KiB table (avoiding tiny window truncation and over-splitting).
        let dict_len_u64 = self
            .dictionary
            .as_ref()
            .map_or(0, |d| d.content.len() as u64);
        let param_src_size = Some(src_len_u64.saturating_add(dict_len_u64));
        let mut params = encoder_params_for_level(level_num, param_src_size);

        let effective_window_log = match (self.ldm, self.window_log) {
            (_, Some(wl)) => wl.clamp(MIN_WINDOW_LOG, MAX_LDM_WINDOW_LOG),
            (true, None) => {
                let in_log = src_len_u64.max(1024).next_power_of_two().ilog2();
                params.window_log.max(in_log.min(MAX_LDM_WINDOW_LOG))
            }
            (false, None) => params.window_log,
        };
        if (!self.ldm && self.window_log.is_some()) || params.window_log > effective_window_log {
            params.window_log = effective_window_log;
        }
        let window_size = 1u64 << effective_window_log;

        let single_segment = src_len_u64 <= window_size;
        let header = FrameHeader {
            frame_content_size: Some(src_len_u64),
            single_segment,
            content_checksum: self.content_checksum,
            dictionary_id: dict_id,
            window_size: if single_segment {
                None
            } else {
                Some(window_size)
            },
        };
        header.serialize(output);

        // RFC 8878 §3.1.1.2: Block_Maximum_Size = min(Window_Size, 128 KiB).
        let max_block = (MAX_BLOCK_SIZE as usize).min(window_size as usize);

        // Fast attached read-only dictionary (`dictMatchState`) path for single-block
        // frames: hashes the dictionary once per `(dict, params)` and compresses each
        // call in O(input.len()) with generational epoch reset and zero dict copies.
        if !self.ldm
            && input.len() <= max_block
            && DictMatchCache::supports(&params)
            && let Some(dict) = self.dictionary.as_ref()
            && !dict.content.is_empty()
        {
            let win_usize = window_size as usize;
            let dict_tail = &dict.content[dict.content.len().saturating_sub(win_usize)..];
            let cache_hit = self
                .dict_match_cache
                .as_ref()
                .is_some_and(|c| c.matches(dict.uid, &params));
            if !cache_hit {
                self.dict_match_cache = Some(DictMatchCache::build(dict.uid, dict_tail, &params));
            }
            let dict_cache = self.dict_match_cache.as_ref().unwrap();
            let ms = match &mut self.match_state {
                Some(ms) => {
                    ms.prepare_for_slice(&params, input.len());
                    ms
                }
                None => {
                    let mut fresh = MatchState::new(&params);
                    fresh.prepare_for_slice(&params, input.len());
                    self.match_state.insert(fresh)
                }
            };
            compress_level_attached_dict(
                &mut self.state,
                input,
                dict_tail,
                dict_cache,
                level_num,
                &params,
                &dict.offset_hist,
                output,
                ms,
            );
            if self.content_checksum {
                let mut hasher = XxHash64::with_seed(0);
                hasher.write(input);
                let checksum = hasher.finish() as u32;
                output.extend_from_slice(&checksum.to_le_bytes());
            }
            return Ok(());
        }

        // Reuse MatchState across calls with generational epoch reset (no per-call
        // table zeroing) and zero-copy slice indexing when no dictionary is active.
        let use_zero_copy_slice = self.dictionary.is_none() && input.len() < (1usize << 29);
        let use_ldm = self.ldm && use_zero_copy_slice;
        let ms = match &mut self.match_state {
            Some(ms) => {
                if use_zero_copy_slice {
                    ms.prepare_for_slice(&params, input.len());
                } else {
                    ms.reset(&params);
                }
                ms
            }
            None => {
                let mut fresh = MatchState::new(&params);
                if use_zero_copy_slice {
                    fresh.prepare_for_slice(&params, input.len());
                }
                self.match_state.insert(fresh)
            }
        };

        let mut ldm_state_opt = if use_ldm {
            let ls = self
                .ldm_state
                .get_or_insert_with(|| LdmState::new(effective_window_log));
            ls.prepare_for_slice(effective_window_log, input.len());
            Some(ls)
        } else {
            None
        };
        let ldm_window_size = window_size as usize;

        let mut offset = 0usize;
        let mut is_first_block = true;
        let mut prev_block_savings: i64 = 0;
        let mut hasher = if self.content_checksum {
            Some(XxHash64::with_seed(0))
        } else {
            None
        };

        let dict_content = self.dictionary.as_ref().map(|d| d.content.as_slice());
        let dict_rep = self.dictionary.as_ref().map(|d| d.offset_hist);

        while offset < input.len() {
            if let Some(s) = stop {
                s.check()?;
            }
            let end = (offset + max_block).min(input.len());
            let chunk = &input[offset..end];
            let last_block = end == input.len();

            if let Some(h) = &mut hasher {
                h.write(chunk);
            }

            let out_before = output.len();

            if level_num <= 0
                || chunk.len() < max_block
                || (!is_first_block && prev_block_savings < 3)
            {
                // Skip fingerprint pre-splitting on negative fast levels, partial blocks,
                // and after incompressible blocks.
                if let Some(ls) = ldm_state_opt.as_deref_mut() {
                    compress_level_slice_ldm(
                        &mut self.state,
                        last_block,
                        &input[..end],
                        offset,
                        level_num,
                        &params,
                        ldm_window_size,
                        output,
                        ms,
                        ls,
                        &mut self.ldm_matches,
                    );
                } else if use_zero_copy_slice {
                    compress_level_slice(
                        &mut self.state,
                        last_block,
                        &input[..end],
                        offset,
                        level_num,
                        &params,
                        output,
                        ms,
                    );
                } else {
                    compress_level(
                        &mut self.state,
                        last_block,
                        chunk,
                        level_num,
                        &params,
                        output,
                        if is_first_block { dict_content } else { None },
                        if is_first_block { dict_rep } else { None },
                        Some(ms),
                    );
                }
                is_first_block = false;
            } else {
                let boundaries = block_splitter::find_split_points(chunk, level_num);
                let num_sub = boundaries.len() - 1;
                for (sub_idx, win) in boundaries.windows(2).enumerate() {
                    if let Some(s) = stop {
                        s.check()?;
                    }
                    let sub_start = offset + win[0];
                    let sub_end = offset + win[1];
                    let sub_last = last_block && (sub_idx + 1 == num_sub);
                    if let Some(ls) = ldm_state_opt.as_deref_mut() {
                        compress_level_slice_ldm(
                            &mut self.state,
                            sub_last,
                            &input[..sub_end],
                            sub_start,
                            level_num,
                            &params,
                            ldm_window_size,
                            output,
                            ms,
                            ls,
                            &mut self.ldm_matches,
                        );
                    } else if use_zero_copy_slice {
                        compress_level_slice(
                            &mut self.state,
                            sub_last,
                            &input[..sub_end],
                            sub_start,
                            level_num,
                            &params,
                            output,
                            ms,
                        );
                    } else {
                        let sub_data = &chunk[win[0]..win[1]];
                        compress_level(
                            &mut self.state,
                            sub_last,
                            sub_data,
                            level_num,
                            &params,
                            output,
                            if is_first_block { dict_content } else { None },
                            if is_first_block { dict_rep } else { None },
                            Some(ms),
                        );
                    }
                    is_first_block = false;
                }
            }

            let comp_bytes = output.len() - out_before;
            prev_block_savings = (chunk.len() as i64) - (comp_bytes as i64);
            offset = end;
        }

        if let Some(h) = hasher {
            let checksum = h.finish() as u32;
            output.extend_from_slice(&checksum.to_le_bytes());
        }

        Ok(())
    }
}
