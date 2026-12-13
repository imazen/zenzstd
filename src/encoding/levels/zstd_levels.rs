//! Compression for levels 1-22 using the zstd match finder.

use alloc::vec::Vec;

use crate::common::MAX_BLOCK_SIZE;
use crate::encoding::block_header::BlockHeader;
use crate::encoding::block_splitter;
use crate::encoding::compress_params::CompressionParams;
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
    let post_match_rep = *match_state.rep_offsets();

    let emitted_rep = encode_block_after_match(
        state,
        true,
        input,
        level,
        &lit_buf[..lit_len],
        &seq_buf,
        *initial_rep,
        post_match_rep,
        output,
    );
    *match_state.rep_offsets_mut() = emitted_rep;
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

    let initial_rep = *match_state.rep_offsets();
    let mut lit_buf = core::mem::take(&mut state.lit_buf);
    let mut seq_buf = core::mem::take(&mut state.seq_buf);
    let lit_len = match_state.compress_slice_block_into(
        full_prefix,
        block_start,
        params,
        &mut lit_buf,
        &mut seq_buf,
    );
    let post_match_rep = *match_state.rep_offsets();

    let emitted_rep = encode_block_after_match(
        state,
        last_block,
        uncompressed_data,
        level,
        &lit_buf[..lit_len],
        &seq_buf,
        initial_rep,
        post_match_rep,
        output,
    );
    *match_state.rep_offsets_mut() = emitted_rep;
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

    let initial_rep = *match_state.rep_offsets();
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
    let post_match_rep = *match_state.rep_offsets();

    state.lit_buf = tmp_lits;
    state.seq_buf = tmp_seqs;

    let emitted_rep = encode_block_after_match(
        state,
        last_block,
        uncompressed_data,
        level,
        &merged_lits,
        &merged_seqs,
        initial_rep,
        post_match_rep,
        output,
    );
    *match_state.rep_offsets_mut() = emitted_rep;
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
    params: &CompressionParams,
    output: &mut Vec<u8>,
    dict_content: Option<&[u8]>,
    dict_rep_offsets: Option<[u32; 3]>,
    mut match_state: Option<&mut MatchState>,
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

    // Run the match finder into reusable state buffers (avoids per-block Vec allocs).
    let mut lit_buf = core::mem::take(&mut state.lit_buf);
    let mut seq_buf = core::mem::take(&mut state.seq_buf);
    let (lit_len, initial_rep, post_match_rep) = if let Some(ms) = match_state.as_deref_mut() {
        // The header declared the window this `MatchState` was built with.
        debug_assert_eq!(
            ms.window_size(),
            params.window_size(),
            "match window disagrees with the window the frame header declared (level {level})"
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
        let initial_rep = *ms.rep_offsets();
        let lit_len = ms.compress_block_into(uncompressed_data, params, &mut lit_buf, &mut seq_buf);
        let post_match_rep = *ms.rep_offsets();
        (lit_len, initial_rep, post_match_rep)
    } else {
        // No cross-block state: legacy per-block behavior
        let initial_rep = dict_rep_offsets.unwrap_or([1, 4, 8]);
        let block = match dict_content {
            Some(dict) if !dict.is_empty() => {
                super::super::zstd_match::compress_block_zstd_with_dict(
                    uncompressed_data,
                    params,
                    dict,
                    &initial_rep,
                )
            }
            _ => compress_block_zstd(uncompressed_data, params),
        };
        lit_buf = block.literals;
        seq_buf = block.sequences;
        let mut rep = RepCodes { rep: initial_rep };
        for s in &seq_buf {
            rep.update(s.off_base, s.lit_len);
        }
        (lit_buf.len(), initial_rep, rep.rep)
    };

    let emitted_rep = encode_block_after_match(
        state,
        last_block,
        uncompressed_data,
        level,
        &lit_buf[..lit_len],
        &seq_buf,
        initial_rep,
        post_match_rep,
        output,
    );
    if let Some(ms) = match_state {
        *ms.rep_offsets_mut() = emitted_rep;
    }
    state.lit_buf = lit_buf;
    state.seq_buf = seq_buf;
}

/// Rewrite a split partition's sequences when an earlier partition fell back to
/// a Raw block (so the decoder's `actual_rep` diverged from the match finder's
/// `sim_rep`). Resolves each sequence's true byte offset under `sim_rep` and
/// re-encodes it against `actual_rep`.
fn rewrite_partition_sequences(
    sequences: &[SequenceOut],
    sim_rep: &RepCodes,
    actual_rep: &RepCodes,
) -> (Vec<SequenceOut>, RepCodes) {
    let mut sim = sim_rep.clone();
    let mut act = actual_rep.clone();
    let mut out = Vec::with_capacity(sequences.len());
    for &seq in sequences {
        let real_offset = if seq.off_base >= 4 {
            seq.off_base - 3
        } else {
            sim.get_offset((seq.off_base - 1) as usize, seq.lit_len)
        };
        debug_assert!(
            real_offset > 0,
            "resolved zero match offset during split rewrite"
        );
        sim.update(seq.off_base, seq.lit_len);

        let mut new_off_base = real_offset + 3;
        for rep_idx in 0..3 {
            if act.get_offset(rep_idx, seq.lit_len) == real_offset {
                new_off_base = RepCodes::off_base_for_rep(rep_idx);
                break;
            }
        }
        act.update(new_off_base, seq.lit_len);
        out.push(SequenceOut {
            off_base: new_off_base,
            lit_len: seq.lit_len,
            match_len: seq.match_len,
        });
    }
    (out, act)
}

/// Entropy-encode (and optionally post-split for L13+) a matched block into `output`,
/// returning the exact repeat-offset state that the decoder will hold after this block.
///
/// Per RFC 8878, Raw blocks do NOT modify `Repeated_Offset1/2/3`. Returning the
/// emitted repeat-offset state ensures `MatchState::rep_offsets` is rolled back to
/// `initial_rep` whenever a block falls back to Raw (and keeps subsequent L13+
/// split partitions synchronized if an earlier partition falls back to Raw).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_block_after_match(
    state: &mut EntropyScratch,
    last_block: bool,
    uncompressed_data: &[u8],
    level: i32,
    lit_buf: &[u8],
    seq_buf: &[crate::encoding::zstd_match::SequenceOut],
    initial_rep: [u32; 3],
    post_match_rep: [u32; 3],
    output: &mut Vec<u8>,
) -> [u32; 3] {
    let block_size = uncompressed_data.len() as u32;

    #[cfg(debug_assertions)]
    debug_verify_block_sequences(
        uncompressed_data,
        lit_buf,
        seq_buf,
        initial_rep,
        Some(post_match_rep),
    );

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
        return initial_rep;
    }

    // Post-match sequence splitting trial-encodes candidate halves with fresh
    // entropy tables, so reserve it for high (BT/optimal) levels where that
    // cost is small relative to match finding. Levels 1-12 already get
    // fingerprint-based pre-splitting before match finding, and skipping the
    // Vec<BlockPartition> wrapper here avoids cloning literals and sequences.
    if level < 13 {
        let compressed = encode_single_block(
            state,
            last_block,
            uncompressed_data,
            lit_buf,
            seq_buf,
            level < 0,
            output,
        );
        return if compressed {
            post_match_rep
        } else {
            initial_rep
        };
    }

    let partitions = block_splitter::split_sequences(lit_buf, seq_buf);

    if partitions.len() <= 1 {
        // No splitting: encode as a single block (common case for small/uniform data)
        let compressed = encode_single_block(
            state,
            last_block,
            uncompressed_data,
            lit_buf,
            seq_buf,
            false,
            output,
        );
        if compressed {
            post_match_rep
        } else {
            initial_rep
        }
    } else {
        // Multiple partitions: encode each as a separate zstd block.
        // Track both the match-finder's assumed rep state (`sim_rep`) and the
        // decoder's actual rep state (`actual_rep`) so a Raw fallback in one
        // partition never corrupts repcodes in subsequent partitions or blocks.
        let n_parts = partitions.len();
        let mut src_offset = 0;
        let mut sim_rep = RepCodes { rep: initial_rep };
        let mut actual_rep = RepCodes { rep: initial_rep };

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
                // Partition with no sequences: emit as raw (rep state unchanged).
                let header = BlockHeader {
                    last_block: sub_last_block,
                    block_type: crate::blocks::block::BlockType::Raw,
                    block_size: part_src_bytes as u32,
                };
                header.serialize(output);
                output.extend_from_slice(part_src);
            } else {
                let mut next_sim_rep = sim_rep.clone();
                for s in &partition.sequences {
                    next_sim_rep.update(s.off_base, s.lit_len);
                }

                if sim_rep.rep == actual_rep.rep {
                    let compressed = encode_single_block(
                        state,
                        sub_last_block,
                        part_src,
                        &partition.literals,
                        &partition.sequences,
                        false,
                        output,
                    );
                    if compressed {
                        actual_rep = next_sim_rep.clone();
                    }
                } else {
                    let (rewritten, next_actual_rep) =
                        rewrite_partition_sequences(&partition.sequences, &sim_rep, &actual_rep);
                    let compressed = encode_single_block(
                        state,
                        sub_last_block,
                        part_src,
                        &partition.literals,
                        &rewritten,
                        false,
                        output,
                    );
                    if compressed {
                        actual_rep = next_actual_rep;
                    }
                }

                sim_rep = next_sim_rep;
            }

            src_offset += part_src_bytes;
        }

        actual_rep.rep
    }
}

/// Debug-only invariant checker for block literals, sequences, and repcode transitions.
///
/// Catches any encoder-side sequence corruption (invalid `match_len` / `off_base`,
/// zero resolved offset, repcode drift, literal/match byte mismatch within the block,
/// or block length mismatch) at the exact offending sequence during debug/test runs.
#[cfg(debug_assertions)]
fn debug_verify_block_sequences(
    uncompressed: &[u8],
    literals: &[u8],
    sequences: &[crate::encoding::zstd_match::SequenceOut],
    initial_rep: [u32; 3],
    expected_post_rep: Option<[u32; 3]>,
) {
    let mut rep = RepCodes { rep: initial_rep };
    let mut lit_pos = 0usize;
    let mut out_pos = 0usize;

    for (idx, seq) in sequences.iter().enumerate() {
        let ll = seq.lit_len as usize;
        let ml = seq.match_len as usize;
        debug_assert!(
            ml >= 3,
            "seq[{idx}]: match_len {ml} < 3 (off_base={}, ll={ll})",
            seq.off_base
        );
        debug_assert!(
            seq.off_base >= 1,
            "seq[{idx}]: off_base == 0 (ll={ll}, ml={ml})"
        );
        debug_assert!(
            lit_pos + ll <= literals.len(),
            "seq[{idx}]: literals overflow ({lit_pos} + {ll} > {})",
            literals.len()
        );
        debug_assert!(
            out_pos + ll + ml <= uncompressed.len(),
            "seq[{idx}]: block overflow ({out_pos} + {ll} + {ml} > {})",
            uncompressed.len()
        );
        debug_assert_eq!(
            &literals[lit_pos..lit_pos + ll],
            &uncompressed[out_pos..out_pos + ll],
            "seq[{idx}]: literal bytes mismatch at out_pos={out_pos}"
        );
        lit_pos += ll;
        let match_dst = out_pos + ll;

        let actual_off = if seq.off_base > 3 {
            (seq.off_base - 3) as usize
        } else {
            let rep_idx = (seq.off_base - 1) as usize;
            rep.get_offset(rep_idx, seq.lit_len) as usize
        };
        debug_assert!(
            actual_off >= 1,
            "seq[{idx}]: resolved offset == 0 (off_base={}, ll={ll}, rep={:?})",
            seq.off_base,
            rep.rep
        );
        if actual_off <= match_dst {
            // Within current block: verify every match byte (handling overlapping RLE/periodic copies).
            let src_start = match_dst - actual_off;
            for i in 0..ml {
                let expected = uncompressed[src_start + (i % actual_off)];
                let actual = uncompressed[match_dst + i];
                debug_assert_eq!(
                    actual, expected,
                    "seq[{idx}]: match byte mismatch at +{i} (dst={match_dst}, off={actual_off}, ml={ml})"
                );
            }
        }
        rep.update(seq.off_base, seq.lit_len);
        out_pos = match_dst + ml;
    }

    let trailing = literals.len() - lit_pos;
    debug_assert_eq!(
        out_pos + trailing,
        uncompressed.len(),
        "reconstructed block len {} != uncompressed len {}",
        out_pos + trailing,
        uncompressed.len()
    );
    debug_assert_eq!(
        &literals[lit_pos..],
        &uncompressed[out_pos..],
        "trailing literals mismatch at out_pos={out_pos}"
    );
    if let Some(exp) = expected_post_rep {
        debug_assert_eq!(
            rep.rep, exp,
            "post_match_rep {:?} != replayed rep {:?}",
            exp, rep.rep
        );
    }
}

/// Encode a single compressed block from literals and sequences directly into `output`.
/// Patches the 3-byte block header in place or truncates and falls back to a raw block
/// if compression doesn't save space (eliminates the full-block copy from scratch).
///
/// Returns `true` if a Compressed block was emitted, or `false` if it fell back to Raw.
#[inline(never)]
fn encode_single_block(
    state: &mut EntropyScratch,
    last_block: bool,
    uncompressed_data: &[u8],
    literals: &[u8],
    sequences: &[crate::encoding::zstd_match::SequenceOut],
    fast_huff: bool,
    output: &mut Vec<u8>,
) -> bool {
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
        false
    } else {
        let block_header = ((comp_len as u32) << 3) | (2u32 << 1) | u32::from(last_block);
        output[hdr_pos..hdr_pos + 3].copy_from_slice(&block_header.to_le_bytes()[..3]);
        true
    }
}
