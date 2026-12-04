//! Compression for levels 1-22 using the zstd match finder.

use alloc::vec::Vec;

use crate::common::MAX_BLOCK_SIZE;
use crate::encoding::block_header::BlockHeader;
use crate::encoding::block_splitter;
use crate::encoding::compress_params::encoder_params_for_level;
use crate::encoding::frame_compressor::EntropyScratch;
use crate::encoding::ldm::{LdmMatch, LdmState};
use crate::encoding::match_state::DictMatchCache;
use crate::encoding::zstd_match::{MatchState, RepCodes, SequenceOut, compress_block_zstd};

/// Compress a single-block payload directly against a pre-hashed read-only
/// attached dictionary (`dictMatchState`), with zero dictionary copying and
/// O(1) generational table reset.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_level_attached_dict(
    state: &mut EntropyScratch,
    input: &[u8],
    dict_tail: &[u8],
    dict_cache: &DictMatchCache,
    level: i32,
    params: &crate::encoding::compress_params::CompressionParams,
    initial_rep: &[u32; 3],
    output: &mut Vec<u8>,
    match_state: &mut MatchState,
) {
    let block_size = input.len() as u32;
    if !input.is_empty() && input.iter().all(|&x| x == input[0]) {
        let header = BlockHeader {
            last_block: true,
            block_type: crate::blocks::block::BlockType::RLE,
            block_size,
        };
        header.serialize(output);
        output.push(input[0]);
        return;
    }

    let mut lit_buf = core::mem::take(&mut state.lit_buf);
    let mut seq_buf = core::mem::take(&mut state.seq_buf);
    let lit_len = match_state.compress_attached_dict_block_into(
        input,
        dict_tail,
        dict_cache,
        params,
        initial_rep,
        &mut lit_buf,
        &mut seq_buf,
    );

    encode_block_after_match(
        state,
        true,
        input,
        level,
        &lit_buf[..lit_len],
        &seq_buf,
        output,
    );
    state.lit_buf = lit_buf;
    state.seq_buf = seq_buf;
}

/// Compress a single block directly from a contiguous slice prefix `full_prefix`
/// (`&input[..block_end]`) starting at `block_start`, avoiding any copy into
/// `MatchState`'s internal history buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_level_slice(
    state: &mut EntropyScratch,
    last_block: bool,
    full_prefix: &[u8],
    block_start: usize,
    level: i32,
    params: &crate::encoding::compress_params::CompressionParams,
    output: &mut Vec<u8>,
    match_state: &mut MatchState,
) {
    let uncompressed_data = &full_prefix[block_start..];
    let block_size = uncompressed_data.len() as u32;

    if !uncompressed_data.is_empty() && uncompressed_data.iter().all(|&x| x == uncompressed_data[0])
    {
        let header = BlockHeader {
            last_block,
            block_type: crate::blocks::block::BlockType::RLE,
            block_size,
        };
        header.serialize(output);
        output.push(uncompressed_data[0]);
        match_state.skip_slice_rle(full_prefix.len());
        return;
    }

    debug_assert_eq!(
        match_state.window_size(),
        params.window_size(),
        "match window disagrees with the window the frame header declared (level {level})"
    );

    let mut lit_buf = core::mem::take(&mut state.lit_buf);
    let mut seq_buf = core::mem::take(&mut state.seq_buf);
    let lit_len = match_state.compress_slice_block_into(
        full_prefix,
        block_start,
        params,
        &mut lit_buf,
        &mut seq_buf,
    );

    encode_block_after_match(
        state,
        last_block,
        uncompressed_data,
        level,
        &lit_buf[..lit_len],
        &seq_buf,
        output,
    );
    state.lit_buf = lit_buf;
    state.seq_buf = seq_buf;
}

/// Compress a single block in zero-copy slice mode with Long-Distance Matching (LDM).
///
/// Pre-scans `[block_start..full_prefix.len()]` with `ldm_state` up to
/// `ldm_window_size` (up to 128 MiB). When LDM finds long-distance matches,
/// compresses the gaps between them using the active `MatchState` strategy and
/// merges the sequences in strict order; when no LDM matches are found, falls
/// through to [`compress_level_slice`] with zero extra buffer copies.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_level_slice_ldm(
    state: &mut EntropyScratch,
    last_block: bool,
    full_prefix: &[u8],
    block_start: usize,
    level: i32,
    params: &crate::encoding::compress_params::CompressionParams,
    ldm_window_size: usize,
    output: &mut Vec<u8>,
    match_state: &mut MatchState,
    ldm_state: &mut LdmState,
    ldm_matches: &mut Vec<LdmMatch>,
) {
    let uncompressed_data = &full_prefix[block_start..];
    let block_size = uncompressed_data.len() as u32;

    if !uncompressed_data.is_empty() && uncompressed_data.iter().all(|&x| x == uncompressed_data[0])
    {
        let header = BlockHeader {
            last_block,
            block_type: crate::blocks::block::BlockType::RLE,
            block_size,
        };
        header.serialize(output);
        output.push(uncompressed_data[0]);
        match_state.skip_slice_rle(full_prefix.len());
        ldm_state.skip_block(full_prefix.len());
        return;
    }

    ldm_state.generate_matches(full_prefix, block_start, ldm_window_size, ldm_matches);
    if ldm_matches.is_empty() {
        compress_level_slice(
            state,
            last_block,
            full_prefix,
            block_start,
            level,
            params,
            output,
            match_state,
        );
        return;
    }

    debug_assert_eq!(
        match_state.window_size(),
        params.window_size(),
        "match window disagrees with the active level params (level {level})"
    );

    let mut tmp_lits = core::mem::take(&mut state.lit_buf);
    let mut tmp_seqs = core::mem::take(&mut state.seq_buf);
    let mut merged_lits: Vec<u8> = Vec::with_capacity(uncompressed_data.len().min(32 * 1024));
    let mut merged_seqs: Vec<SequenceOut> = Vec::with_capacity(ldm_matches.len() * 4 + 16);

    let block_end = full_prefix.len();
    let mut cursor = block_start;

    for m in ldm_matches.iter() {
        let gap_end = m.match_start;
        let pending_lits = if gap_end > cursor {
            let gap_len = gap_end - cursor;
            let gap_lit_len = match_state.compress_slice_block_into(
                &full_prefix[..gap_end],
                cursor,
                params,
                &mut tmp_lits,
                &mut tmp_seqs,
            );
            merged_lits.extend_from_slice(&tmp_lits[..gap_lit_len]);
            let covered: usize = tmp_seqs
                .iter()
                .map(|s| s.lit_len as usize + s.match_len as usize)
                .sum();
            merged_seqs.extend_from_slice(&tmp_seqs);
            gap_len - covered
        } else {
            0
        };

        let ll = pending_lits as u32;
        let mut rep = RepCodes {
            rep: *match_state.rep_offsets(),
        };
        let mut off_base = m.offset + 3;
        for rep_idx in 0..3 {
            if rep.get_offset(rep_idx, ll) == m.offset {
                off_base = RepCodes::off_base_for_rep(rep_idx);
                break;
            }
        }
        rep.update(off_base, ll);
        *match_state.rep_offsets_mut() = rep.rep;

        merged_seqs.push(SequenceOut {
            off_base,
            lit_len: ll,
            match_len: m.match_len as u32,
        });

        cursor = m.match_start + m.match_len;
        match_state.skip_slice_rle(cursor);
    }

    if cursor < block_end {
        let tail_lit_len = match_state.compress_slice_block_into(
            full_prefix,
            cursor,
            params,
            &mut tmp_lits,
            &mut tmp_seqs,
        );
        merged_lits.extend_from_slice(&tmp_lits[..tail_lit_len]);
        merged_seqs.extend_from_slice(&tmp_seqs);
    }

    state.lit_buf = tmp_lits;
    state.seq_buf = tmp_seqs;

    encode_block_after_match(
        state,
        last_block,
        uncompressed_data,
        level,
        &merged_lits,
        &merged_seqs,
        output,
    );
}

/// Compress a single block at the specified zstd compression level (`-131072..=22`).
///
/// When `match_state` is `Some`, cross-block match history is used: the window
/// from previous blocks serves as match history and rep offsets carry over.
/// When `None`, each block is compressed independently (legacy behavior).
///
/// `dict_content` and `dict_rep_offsets` are only used for the first block
/// when a dictionary is active; for cross-block history, use `match_state`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_level(
    state: &mut EntropyScratch,
    last_block: bool,
    uncompressed_data: &[u8],
    level: i32,
    src_size: Option<u64>,
    output: &mut Vec<u8>,
    dict_content: Option<&[u8]>,
    dict_rep_offsets: Option<[u32; 3]>,
    match_state: Option<&mut MatchState>,
) {
    let block_size = uncompressed_data.len() as u32;

    // Check for RLE (entire block is one byte repeated)
    if !uncompressed_data.is_empty() && uncompressed_data.iter().all(|&x| x == uncompressed_data[0])
    {
        let header = BlockHeader {
            last_block,
            block_type: crate::blocks::block::BlockType::RLE,
            block_size,
        };
        header.serialize(output);
        output.push(uncompressed_data[0]);

        // Even for RLE blocks, seed dictionary (if first block) and update the
        // match state so cross-block history stays consistent for subsequent blocks.
        if let Some(ms) = match_state {
            if ms.window().is_empty() {
                if let Some(dict) = dict_content {
                    if !dict.is_empty() {
                        let rep = dict_rep_offsets.as_ref().unwrap_or(&[1, 4, 8]);
                        ms.seed_from_dict(dict, rep);
                    }
                }
            }
            // No sequences emitted, but window must include this data.
            ms.update_window_only(uncompressed_data);
        }
        return;
    }

    // Get compression parameters for this level. `encoder_params_for_level`,
    // not `params_for_level`: the match finders bound `dist` by
    // `params.window_size()`, and the frame header has already declared that
    // exact number (see `frame_compressor::header_window_size`). Widening it
    // here would let the encoder reach past the window the decoder was told to
    // keep — issue #9.
    let params = encoder_params_for_level(level, src_size);

    // Run the match finder into reusable state buffers (avoids per-block Vec allocs).
    let mut lit_buf = core::mem::take(&mut state.lit_buf);
    let mut seq_buf = core::mem::take(&mut state.seq_buf);
    let lit_len = if let Some(ms) = match_state {
        // The header declared the window this `MatchState` was built with. If
        // the search params disagree with it — e.g. a caller starts passing a
        // `src_size` that selects a different table — the declaration is stale
        // and we would be back to emitting offsets past the declared window.
        debug_assert_eq!(
            ms.window_size(),
            params.window_size(),
            "match window disagrees with the window the frame header declared \
             (level {level}, src_size {src_size:?})"
        );
        // On the first block, if dict_content is provided, seed the match state
        // window with dict content so cross-block history includes the dictionary.
        if ms.window().is_empty() {
            if let Some(dict) = dict_content {
                if !dict.is_empty() {
                    let rep = dict_rep_offsets.as_ref().unwrap_or(&[1, 4, 8]);
                    ms.seed_from_dict(dict, rep);
                }
            }
        }
        ms.compress_block_into(uncompressed_data, &params, &mut lit_buf, &mut seq_buf)
    } else {
        // No cross-block state: legacy per-block behavior
        let block = match dict_content {
            Some(dict) if !dict.is_empty() => {
                let rep = dict_rep_offsets.as_ref().unwrap_or(&[1, 4, 8]);
                super::super::zstd_match::compress_block_zstd_with_dict(
                    uncompressed_data,
                    &params,
                    dict,
                    rep,
                )
            }
            _ => compress_block_zstd(uncompressed_data, &params),
        };
        lit_buf = block.literals;
        seq_buf = block.sequences;
        lit_buf.len()
    };

    encode_block_after_match(
        state,
        last_block,
        uncompressed_data,
        level,
        &lit_buf[..lit_len],
        &seq_buf,
        output,
    );
    state.lit_buf = lit_buf;
    state.seq_buf = seq_buf;
}

/// Entropy-encode (and optionally post-split for L13+) a matched block into `output`.
#[inline(never)]
fn encode_block_after_match(
    state: &mut EntropyScratch,
    last_block: bool,
    uncompressed_data: &[u8],
    level: i32,
    lit_buf: &[u8],
    seq_buf: &[crate::encoding::zstd_match::SequenceOut],
    output: &mut Vec<u8>,
) {
    let block_size = uncompressed_data.len() as u32;

    // If no sequences were found, store as raw — unless a positive level has a
    // trained Huffman table already loaded (e.g., from a formatted dictionary),
    // in which case Treeless literals can still beat a raw block.
    if seq_buf.is_empty()
        && (level < 0 || state.last_huff_table.is_none() || uncompressed_data.len() < 4)
    {
        let header = BlockHeader {
            last_block,
            block_type: crate::blocks::block::BlockType::Raw,
            block_size,
        };
        header.serialize(output);
        output.extend_from_slice(uncompressed_data);
        return;
    }

    // Post-match sequence splitting trial-encodes candidate halves with fresh
    // entropy tables, so reserve it for high (BT/optimal) levels where that
    // cost is small relative to match finding. Levels 1-12 already get
    // fingerprint-based pre-splitting before match finding, and skipping the
    // Vec<BlockPartition> wrapper here avoids cloning literals and sequences.
    if level < 13 {
        encode_single_block(
            state,
            last_block,
            uncompressed_data,
            lit_buf,
            seq_buf,
            level < 0,
            output,
        );
        return;
    }

    let partitions = block_splitter::split_sequences(lit_buf, seq_buf);

    if partitions.len() <= 1 {
        // No splitting: encode as a single block (common case for small/uniform data)
        encode_single_block(
            state,
            last_block,
            uncompressed_data,
            lit_buf,
            seq_buf,
            false,
            output,
        );
    } else {
        // Multiple partitions: encode each as a separate zstd block.
        // Track the source bytes consumed by each partition to compute
        // per-block source sizes for raw fallback.
        let n_parts = partitions.len();
        let mut src_offset = 0;

        for (i, partition) in partitions.iter().enumerate() {
            let is_last_partition = i == n_parts - 1;
            let sub_last_block = last_block && is_last_partition;

            // Compute how many source bytes this partition covers:
            // sum of lit_len + match_len for each sequence
            let mut part_src_bytes: usize = partition
                .sequences
                .iter()
                .map(|s| s.lit_len as usize + s.match_len as usize)
                .sum();

            // The last partition also gets trailing literals
            if is_last_partition {
                part_src_bytes = uncompressed_data.len() - src_offset;
            }

            let part_src = &uncompressed_data[src_offset..src_offset + part_src_bytes];

            if partition.sequences.is_empty() {
                // Partition with no sequences: emit as raw
                let header = BlockHeader {
                    last_block: sub_last_block,
                    block_type: crate::blocks::block::BlockType::Raw,
                    block_size: part_src_bytes as u32,
                };
                header.serialize(output);
                output.extend_from_slice(part_src);
            } else {
                encode_single_block(
                    state,
                    sub_last_block,
                    part_src,
                    &partition.literals,
                    &partition.sequences,
                    false,
                    output,
                );
            }

            src_offset += part_src_bytes;
        }
    }
}

/// Encode a single compressed block from literals and sequences directly into `output`.
/// Patches the 3-byte block header in place or truncates and falls back to a raw block
/// if compression doesn't save space (eliminates the full-block copy from scratch).
#[inline(never)]
fn encode_single_block(
    state: &mut EntropyScratch,
    last_block: bool,
    uncompressed_data: &[u8],
    literals: &[u8],
    sequences: &[crate::encoding::zstd_match::SequenceOut],
    fast_huff: bool,
    output: &mut Vec<u8>,
) {
    let raw_limit = uncompressed_data.len().min(MAX_BLOCK_SIZE as usize);
    let hdr_pos = output.len();
    output.extend_from_slice(&[0u8; 3]);
    let payload_start = output.len();

    let committed = crate::encoding::blocks::encode_compressed_block_checked(
        literals, sequences, state, output, raw_limit, fast_huff,
    );
    let comp_len = output.len() - payload_start;

    if !committed || comp_len >= raw_limit {
        output.truncate(hdr_pos);
        let header = BlockHeader {
            last_block,
            block_type: crate::blocks::block::BlockType::Raw,
            block_size: uncompressed_data.len() as u32,
        };
        header.serialize(output);
        output.extend_from_slice(uncompressed_data);
    } else {
        let block_header = ((comp_len as u32) << 3) | (2u32 << 1) | u32::from(last_block);
        output[hdr_pos..hdr_pos + 3].copy_from_slice(&block_header.to_le_bytes()[..3]);
    }
}
