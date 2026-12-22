//! Greedy, Lazy, Lazy2, and BtLazy2 match-finding strategies.
//!
//! Port of C zstd's `zstd_lazy.c`. Key algorithms:
//!
//! - **Greedy** (level 5): Hash chain search, take best match immediately.
//! - **Lazy** (levels 6-7): Search at pos, then pos+1; take better match.
//! - **Lazy2** (levels 8-12): Lazy + also check pos+2.
//! - **BtLazy2** (levels 13-15): Binary tree match finder + lazy2 evaluation.
//!
//! CRITICAL fix in this file: The binary tree match finder now uses the
//! `nextToUpdate` concept from C zstd's `ZSTD_DUBT_findBestMatch`. After
//! finding a match, `next_to_update` is set to `match_end_idx - 8`, which
//! skips over repetitive positions that would otherwise cause O(n^2) behavior.
//! This fixes the hang on 1MB repetitive text at L15/L19.

use alloc::vec;
use alloc::vec::Vec;

use super::compress_params::CompressionParams;
use super::hash::{PRIME_5, PRIME_6, PRIME_7, count_match, hash_ptr};
use super::match_state::{
    CompressedBlock, MatchCandidate, MatchFound, RepCodes, SequenceOut, build_block,
    build_block_dict, emit_match_fast, insert_hash_chain_ext, prefill_hash_chain_ext,
    restore_hoisted_rep, search_hash_chain_ext,
};
use super::simd::{ScalarTagMatcher, TagMatcher};

// ---------------------------------------------------------------------------
// 16-way SIMD Row-Based Hash Table (levels 5-9: Greedy / Lazy / Lazy2)
// ---------------------------------------------------------------------------

/// Inline 4-byte little-endian load.
#[inline(always)]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap())
}

/// Inline 8-byte little-endian load.
#[inline(always)]
fn read_u64_le(src: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap())
}

/// Inline 8-byte XOR match length counter (single-cycle `tzcnt` inside AVX2/BMI2
/// arcane bodies with zero out-of-line call overhead on common matches).
#[inline(always)]
fn count_match_u64_inline(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= len {
        let va = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return i + (diff.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }
    while i < len && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Wildcopy `src[anchor..pos]` into persistent `lit_buf[lit_pos..]` without
/// calling `libc::memmove` on common short literal runs (<= 16 B).
#[inline(always)]
fn copy_lits_wild(src: &[u8], anchor: usize, pos: usize, lit_buf: &mut [u8], lit_pos: &mut usize) {
    let lit_len = pos - anchor;
    if lit_len == 0 {
        return;
    }
    let lp = *lit_pos;
    if lit_len <= 8 && anchor + 8 <= src.len() {
        lit_buf[lp..lp + 8].copy_from_slice(&src[anchor..anchor + 8]);
    } else if lit_len <= 16 && anchor + 16 <= src.len() {
        lit_buf[lp..lp + 16].copy_from_slice(&src[anchor..anchor + 16]);
    } else {
        lit_buf[lp..lp + lit_len].copy_from_slice(&src[anchor..pos]);
    }
    *lit_pos = lp + lit_len;
}

/// Compute `(row_index, tag_byte)` for a `RowHashTable` from an already-loaded `u64`.
/// Precomputed `(shift, prime)` for `row_hash_and_tag` from `min_match` (4..=7).
/// Avoids const-generic duplication across MML while keeping the exact same
/// 2-instruction `(val << shift).wrapping_mul(prime)` hash.
#[inline(always)]
fn row_hash_params(min_match: u32) -> (u32, u64) {
    match min_match {
        5 => (24, PRIME_5),
        6 => (16, PRIME_6),
        7 => (8, PRIME_7),
        // 4-byte key shifted into top 32 bits for full 64-bit avalanche into row + tag.
        _ => (32, PRIME_5),
    }
}

/// Compute `(row_index, tag_byte)` from an already-loaded `u64` with hoisted shifts.
#[inline(always)]
fn row_hash_and_tag_fast(
    val: u64,
    row_shift: u32,
    tag_shift: u32,
    mml_shift: u32,
    mml_prime: u64,
) -> (usize, u8) {
    let full = (val << mml_shift).wrapping_mul(mml_prime);
    let row = (full >> row_shift) as usize;
    let tag = 0x80u8 | (((full >> tag_shift) & 0x7F) as u8);
    (row, tag)
}

/// Advance the inline row head stored at `tags[base_chunk][0]` backwards over
/// `1..=slot_mask` (slot 0 holds the head byte itself, mirroring C `ZSTD_row_nextIndex`).
#[inline(always)]
fn row_next_slot(tag_head: &mut u8, slot_mask: usize) -> usize {
    let mut next = (tag_head.wrapping_sub(1) as usize) & slot_mask;
    if next == 0 {
        next = slot_mask;
    }
    *tag_head = next as u8;
    next
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn row_insert_raw(
    tags: &mut [[u8; 16]],
    entries: &mut [[u32; 16]],
    row_mask: usize,
    row_shift: u32,
    tag_shift: u32,
    chunks_shift: u32,
    slot_mask: usize,
    src: &[u8],
    pos: usize,
    buf_base: u32,
    mml_shift: u32,
    mml_prime: u64,
) {
    let v = read_u64_le(src, pos);
    let (row, tag) = row_hash_and_tag_fast(v, row_shift, tag_shift, mml_shift, mml_prime);
    let row_idx = row & row_mask;
    let base_chunk = row_idx << chunks_shift;
    let slot = row_next_slot(&mut tags[base_chunk][0], slot_mask);
    let chunk = base_chunk | (slot >> 4);
    let lane = slot & 15;
    tags[chunk][lane] = tag;
    entries[chunk][lane] = buf_base + pos as u32;
}

/// 16-, 32-, or 64-way SIMD row-based hash table for Greedy/Lazy/Lazy2 (`search_log <= 6`).
///
/// Each row stores `16 * chunks - 1` positions in a ring buffer (`entries`) alongside
/// `chunks` packed 16-byte tag vectors (`tags`). Slot 0 of each row's first tag chunk
/// stores the ring-buffer head index (mirroring C libzstd `zstd_lazy.c`), eliminating
/// a separate `heads` array and cutting random cache-line touches per probe from 3 to 2.
/// `chunks` is `1` (`search_log <= 4`), `2` (`search_log == 5`, L10), or `4`
/// (`search_log == 6`, L11-L12).
pub(crate) struct RowHashTable {
    tags: Vec<[u8; 16]>,
    entries: Vec<[u32; 16]>,
    pub(crate) row_log: u32,
    pub(crate) chunks: usize,
    pub(crate) next_to_update: usize,
}

impl RowHashTable {
    /// Compute `(row_log, chunks)` for the given compression parameters.
    #[inline]
    pub(crate) fn row_params(params: &CompressionParams) -> (u32, usize) {
        let row_bits = params.search_log.clamp(4, 6);
        let chunks = 1usize << (row_bits - 4);
        let row_log = params.hash_log.saturating_sub(row_bits).clamp(6, 17);
        (row_log, chunks)
    }

    pub(crate) fn new(row_log: u32, chunks: usize) -> Self {
        debug_assert!(matches!(chunks, 1 | 2 | 4));
        let num_rows = 1usize << row_log;
        Self {
            tags: vec![[0u8; 16]; num_rows * chunks],
            entries: vec![[0u32; 16]; num_rows * chunks],
            row_log,
            chunks,
            next_to_update: 0,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.tags.fill([0u8; 16]);
        self.entries.fill([0u32; 16]);
        self.next_to_update = 0;
    }

    /// Reset per-frame cursor without zeroing `tags`/`entries`; stale
    /// entries from earlier frames are rejected via `buf_base` epoch checks.
    #[inline]
    pub(crate) fn reset_epoch(&mut self) {
        self.next_to_update = 0;
    }

    /// Shift stored positions down by `drop` after history compaction; clear tags
    /// for expired entries (preserving inline row heads in `tags[base_chunk][0]`).
    pub(crate) fn reduce(&mut self, drop: usize) {
        let drop32 = drop.min(u32::MAX as usize) as u32;
        let num_rows = 1usize << self.row_log;
        for r in 0..num_rows {
            let base = r * self.chunks;
            for c in 0..self.chunks {
                let row_entries = &mut self.entries[base + c];
                let row_tags = &mut self.tags[base + c];
                let start_s = if c == 0 { 1 } else { 0 };
                for s in start_s..16 {
                    let e = row_entries[s];
                    if e <= drop32 {
                        row_entries[s] = 0;
                        row_tags[s] = 0;
                    } else {
                        row_entries[s] = e - drop32;
                    }
                }
            }
        }
        self.next_to_update = self.next_to_update.saturating_sub(drop);
    }

    pub(crate) fn prefill_dict(
        &mut self,
        src: &[u8],
        dict_len: usize,
        min_match: u32,
        buf_base: u32,
    ) {
        let (mml_shift, mml_prime) = row_hash_params(min_match);
        let row_mask = (1usize << self.row_log) - 1;
        let row_shift = 64 - self.row_log;
        let tag_shift = 57 - self.row_log;
        let chunks_shift = self.chunks.trailing_zeros().min(2);
        let slot_mask = (16usize << chunks_shift) - 1;
        let end = dict_len.saturating_sub(7);
        for p in 0..end {
            row_insert_raw(
                &mut self.tags,
                &mut self.entries,
                row_mask,
                row_shift,
                tag_shift,
                chunks_shift,
                slot_mask,
                src,
                p,
                buf_base,
                mml_shift,
                mml_prime,
            );
        }
        self.next_to_update = dict_len;
    }
}

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    )
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn row_insert_const<const CHUNKS: usize>(
    tags: &mut [[u8; 16]],
    entries: &mut [[u32; 16]],
    row_mask: usize,
    row_shift: u32,
    tag_shift: u32,
    src: &[u8],
    pos: usize,
    buf_base: u32,
    mml_shift: u32,
    mml_prime: u64,
) {
    let slot_mask = CHUNKS * 16 - 1;
    let v = read_u64_le(src, pos);
    let (row, tag) = row_hash_and_tag_fast(v, row_shift, tag_shift, mml_shift, mml_prime);
    let row_idx = row & row_mask;
    let base_chunk = row_idx * CHUNKS;
    let slot = row_next_slot(&mut tags[base_chunk][0], slot_mask);
    let chunk = base_chunk + (slot >> 4);
    let lane = slot & 15;
    tags[chunk][lane] = tag;
    entries[chunk][lane] = buf_base + pos as u32;
}

/// Search `row_table` at `pos` using `matcher` (compile-time 16-, 32-, or 64-way
/// SIMD tag comparison), catching up uninserted positions (matching C libzstd's
/// `ZSTD_row_update_internal` with 384-byte skip threshold -> 96+32 inserts),
/// and inserting `pos` into the row right after searching while hot in L1.
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    )
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn search_row_const<const CHUNKS: usize, M: TagMatcher>(
    matcher: M,
    src: &[u8],
    pos: usize,
    buf_base: u32,
    tags: &mut [[u8; 16]],
    entries: &mut [[u32; 16]],
    row_mask: usize,
    row_shift: u32,
    tag_shift: u32,
    next_to_update: &mut usize,
    depth_mask: u64,
    window_size: usize,
    mml_shift: u32,
    mml_prime: u64,
    min_req_len: usize,
    lazy_skipping: bool,
) -> Option<MatchCandidate> {
    let src_len = src.len();
    if pos + 8 > src_len {
        return None;
    }

    let slot_mask = CHUNKS * 16 - 1;

    // 1. Catch up uninserted positions up to `pos` (mirrors C `ZSTD_row_update_internal`:
    //    inserts every interior position of matches <= 384 B; for longer matches inserts
    //    first 96 + last 32 positions so repetitive data stays O(n)).
    let mut idx = *next_to_update;
    if idx < pos {
        if lazy_skipping {
            if idx + 8 <= src_len {
                row_insert_const::<CHUNKS>(
                    tags, entries, row_mask, row_shift, tag_shift, src, idx, buf_base, mml_shift,
                    mml_prime,
                );
            }
        } else {
            const SKIP_THRESHOLD: usize = 384;
            const MAX_MATCH_START_UPDATE: usize = 96;
            const MAX_MATCH_END_UPDATE: usize = 32;
            let catch_end = pos.min(src_len.saturating_sub(7));
            if catch_end.saturating_sub(idx) > SKIP_THRESHOLD {
                let bound = idx + MAX_MATCH_START_UPDATE;
                while idx < bound {
                    row_insert_const::<CHUNKS>(
                        tags, entries, row_mask, row_shift, tag_shift, src, idx, buf_base,
                        mml_shift, mml_prime,
                    );
                    idx += 1;
                }
                idx = catch_end - MAX_MATCH_END_UPDATE;
            }
            while idx < catch_end {
                row_insert_const::<CHUNKS>(
                    tags, entries, row_mask, row_shift, tag_shift, src, idx, buf_base, mml_shift,
                    mml_prime,
                );
                idx += 1;
            }
        }
    }

    // 2. SIMD 16/32/64-tag compare on the hot row using a single `u64` load
    //    (AVX2 uses 1x or 2x 256-bit `match32` for CHUNKS=2/4). Slot 0 holds
    //    the inline row head and is masked out (`& !1`) before rotating.
    let v = read_u64_le(src, pos);
    let target4 = v as u32;
    let (row, tag) = row_hash_and_tag_fast(v, row_shift, tag_shift, mml_shift, mml_prime);
    let row_idx = row & row_mask;
    let base_chunk = row_idx * CHUNKS;

    let head = (tags[base_chunk][0] as usize) & slot_mask;
    let mut rot_mask: u64 = if CHUNKS == 1 {
        let m0 = matcher.match16(&tags[base_chunk], tag) & !1u16;
        (m0.rotate_right(head as u32) as u64) & depth_mask
    } else if CHUNKS == 2 {
        let flat = tags.as_flattened();
        let b = base_chunk * 16;
        let b0: &[u8; 32] = flat[b..b + 32].try_into().unwrap();
        let raw = matcher.match32(b0, tag) & !1u32;
        (raw.rotate_right(head as u32) as u64) & depth_mask
    } else {
        let flat = tags.as_flattened();
        let b = base_chunk * 16;
        let b0: &[u8; 32] = flat[b..b + 32].try_into().unwrap();
        let b1: &[u8; 32] = flat[b + 32..b + 64].try_into().unwrap();
        let raw =
            ((matcher.match32(b0, tag) & !1u32) as u64) | ((matcher.match32(b1, tag) as u64) << 32);
        raw.rotate_right(head as u32) & depth_mask
    };

    let mut best: Option<MatchCandidate> = None;
    let mut req_len = min_req_len.max(4);
    let cur_vpos = buf_base + pos as u32;
    let low_pos = pos.saturating_sub(window_size);

    if rot_mask != 0 && pos + req_len <= src_len {
        let mut tail_off = req_len - 4;
        let mut tail4 = read_u32_le(src, pos + tail_off);
        let row_chunks: &[[u32; 16]; CHUNKS] = (&entries[base_chunk..base_chunk + CHUNKS])
            .try_into()
            .unwrap();

        while rot_mask != 0 {
            let rel = rot_mask.trailing_zeros() as usize;
            rot_mask &= rot_mask - 1;
            let slot = (head + rel) & slot_mask;
            let cand_v = row_chunks[slot >> 4][slot & 15];
            let cand = cand_v.wrapping_sub(buf_base) as usize;
            if cand >= pos || cand < low_pos {
                // Entries in the row are ordered newest-to-oldest across epochs:
                // once a slot is older than window/buf_base (or empty), all remaining slots are too.
                break;
            }

            // 4-byte tail check rejects shorter or equal-length older candidates in 1 compare.
            if read_u32_le(src, cand + tail_off) != tail4 {
                continue;
            }
            if read_u32_le(src, cand) != target4 {
                continue;
            }

            let ml = 4 + count_match_u64_inline(&src[pos + 4..], &src[cand + 4..]);
            if ml >= req_len {
                best = Some(MatchCandidate {
                    off_base: (pos - cand) as u32 + 3,
                    match_len: ml as u32,
                });
                req_len = ml + 1;
                if pos + req_len > src_len {
                    break;
                }
                tail_off = req_len - 4;
                tail4 = read_u32_le(src, pos + tail_off);
            }
        }
    }

    // 3. Insert `pos` into the same already-hot row (skipping slot 0).
    let mut new_slot = head.wrapping_sub(1) & slot_mask;
    if new_slot == 0 {
        new_slot = slot_mask;
    }
    tags[base_chunk][0] = new_slot as u8;
    let ins_chunk = base_chunk + (new_slot >> 4);
    let ins_lane = new_slot & 15;
    tags[ins_chunk][ins_lane] = tag;
    entries[ins_chunk][ins_lane] = cur_vpos;
    *next_to_update = pos + 1;

    best
}

/// Const-`CHUNKS` SIMD row-hash compression kernel shared across `min_match`
/// and `lazy_level` (0=Greedy, 1=Lazy, 2=Lazy2).
///
/// Mirrors C libzstd's `ZSTD_compressBlock_lazy_generic`: hoists repcode range
/// validity once per block, checks `offset_1` at `pos + 1` (accepting `ml >= 4`
/// even when `min_match == 5`), routes `pos`/`pos+1`/`pos+2` through one lexical
/// `search_row_const` site with exact lossless `min_req_len` pruning, preserves
/// full interior match updates (`<= 384 B`), and runs an immediate `offset_2` loop
/// after every emitted match.
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    )
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compress_row_chunks_t<const CHUNKS: usize, M: TagMatcher>(
    matcher: M,
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    sequences.clear();

    let src_len = src.len() - dict_len;
    if literals.len() < src_len + 16 {
        literals.resize(src_len + 16, 0);
    }
    let lit_out = &mut literals[..src_len + 16];
    let mut lit_pos = 0usize;
    sequences.reserve(src_len / 32 + 4);

    let min_match = if params.min_match == 5 { 5 } else { 4 };
    let (mml_shift, mml_prime) = row_hash_params(min_match as u32);
    let window_size = params.window_size();
    let max_slots = CHUNKS * 16;
    let depth = params.search_depth().min(max_slots);
    let depth_mask: u64 = if depth >= 64 {
        u64::MAX
    } else {
        (1u64 << depth) - 1
    };

    let row_shift = 64 - row_table.row_log;
    let tag_shift = 57 - row_table.row_log;
    let num_rows = 1usize << row_table.row_log;
    let row_mask = num_rows - 1;
    let tags: &mut [[u8; 16]] = row_table.tags.as_mut_slice();
    let entries: &mut [[u32; 16]] = row_table.entries.as_mut_slice();
    assert_eq!(tags.len(), num_rows * CHUNKS);
    assert_eq!(entries.len(), num_rows * CHUNKS);
    let mut next_to_update = if row_table.next_to_update == 0 {
        dict_len
    } else {
        row_table.next_to_update
    };

    let mut anchor = dict_len;
    let mut pos = dict_len;
    let end = src.len().saturating_sub(8);

    if pos >= end {
        let tail = src.len() - anchor;
        if tail > 0 {
            lit_out[..tail].copy_from_slice(&src[anchor..]);
            lit_pos = tail;
        }
        return (lit_pos, *initial_rep);
    }

    let mut offset_1 = initial_rep[0] as usize;
    let mut offset_2 = initial_rep[1] as usize;
    let mut offset_3 = initial_rep[2] as usize;

    // Immediate `rep[1]` check on block entry when history/dict exists (`pos == anchor`).
    while pos == anchor && pos < end {
        if offset_2 == 0 || offset_2 > pos || offset_2 > window_size {
            break;
        }
        let rp = pos - offset_2;
        if read_u32_le(src, pos) != read_u32_le(src, rp) {
            break;
        }
        let rml = 4 + count_match_u64_inline(&src[pos + 4..], &src[rp + 4..]);
        core::mem::swap(&mut offset_1, &mut offset_2);
        sequences.push(SequenceOut {
            off_base: 1,
            lit_len: 0,
            match_len: rml as u32,
        });
        pos += rml;
        anchor = pos;
    }

    if pos == 0 {
        pos = 1;
    }

    // Hoist repcode range validity once per block (mirrors C zstd_lazy.c:1596-1602).
    let mut saved1 = 0usize;
    let mut saved2 = 0usize;
    let max_rep = pos.min(window_size);
    if offset_2 > max_rep {
        saved2 = offset_2;
        offset_2 = 0;
    }
    if offset_1 > max_rep {
        saved1 = offset_1;
        offset_1 = 0;
    }

    let mut lazy_skipping = false;

    while pos < end {
        let mut match_len = 0usize;
        let mut off_base = 1u32;
        let mut best_pos = pos + 1;

        // 0. Check `offset_1` at `pos + 1` (always `> anchor`, accepts `ml >= 4`).
        if offset_1 > 0 && pos + 1 < end {
            let rpos = pos + 1 - offset_1;
            if read_u32_le(src, rpos) == read_u32_le(src, pos + 1) {
                match_len = 4 + count_match_u64_inline(&src[pos + 5..], &src[rpos + 4..]);
            }
        }

        // 1. Single-lexical-site row search + lazy (depth 1) + lazy2 (depth 2).
        let mut ip = pos;
        let mut probe_stage: u8 = if lazy_level == 0 && match_len >= 4 {
            3
        } else {
            0
        };
        let mut probe_pos = pos;
        let mut probe_min_len = if match_len >= 4 { match_len + 1 } else { 4 };
        let mut probe_skip = lazy_skipping;

        while probe_stage < 3 {
            if probe_stage >= 1 {
                // C zstd_lazy.c:1676/1712: check `offset_1` at `probe_pos`.
                if offset_1 > 0
                    && read_u32_le(src, probe_pos) == read_u32_le(src, probe_pos - offset_1)
                {
                    let ml_rep = 4 + count_match_u64_inline(
                        &src[probe_pos + 4..],
                        &src[probe_pos - offset_1 + 4..],
                    );
                    let mult: i32 = if probe_stage == 1 { 3 } else { 4 };
                    let gain2 = (ml_rep as i32) * mult;
                    let gain1 = (match_len as i32) * mult - (off_base.ilog2() as i32) + 1;
                    if gain2 > gain1 {
                        match_len = ml_rep;
                        off_base = 1;
                        best_pos = probe_pos;
                    }
                }
                let bonus: i32 = if probe_stage == 1 { 4 } else { 7 };
                let gain1 = (match_len as i32) * 4 - (off_base.ilog2() as i32) + bonus;
                probe_min_len = ((gain1 + 6) / 4).max(4) as usize;
            }

            let found = search_row_const::<CHUNKS, _>(
                matcher,
                src,
                probe_pos,
                buf_base,
                tags,
                entries,
                row_mask,
                row_shift,
                tag_shift,
                &mut next_to_update,
                depth_mask,
                window_size,
                mml_shift,
                mml_prime,
                probe_min_len,
                probe_skip,
            );

            if probe_stage == 0 {
                if let Some(m0) = found {
                    match_len = m0.match_len as usize;
                    off_base = m0.off_base;
                    best_pos = pos;
                }
                if match_len < 4 {
                    let step = ((pos - anchor) >> 8) + 1;
                    pos += step;
                    lazy_skipping = step > K_LAZY_SKIPPING_STEP;
                    break;
                }
                if lazy_level >= 1 && ip + 1 < end {
                    ip += 1;
                    probe_stage = 1;
                    probe_pos = ip;
                    probe_skip = false;
                    continue;
                }
                break;
            } else {
                let bonus: i32 = if probe_stage == 1 { 4 } else { 7 };
                let gain1 = (match_len as i32) * 4 - (off_base.ilog2() as i32) + bonus;
                if let Some(m) = found
                    && (m.match_len as i32) * 4 - (m.off_base.ilog2() as i32) > gain1
                {
                    match_len = m.match_len as usize;
                    off_base = m.off_base;
                    best_pos = probe_pos;
                    if ip + 1 < end {
                        ip += 1;
                        probe_stage = 1;
                        probe_pos = ip;
                        probe_skip = false;
                        continue;
                    }
                    break;
                } else if probe_stage == 1 && lazy_level >= 2 && ip + 1 < end {
                    ip += 1;
                    probe_stage = 2;
                    probe_pos = ip;
                    probe_skip = false;
                    continue;
                }
                break;
            }
        }

        if match_len < 4 {
            continue;
        }

        // 2. Backward match extension up to `anchor` for regular matches (mirrors C zstd_lazy.c:1751).
        let mut m_pos = best_pos;
        if off_base >= 4 {
            let real_off = (off_base - 3) as usize;
            let mut r_pos = m_pos - real_off;
            while m_pos > anchor && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
                m_pos -= 1;
                r_pos -= 1;
                match_len += 1;
            }
            offset_3 = offset_2;
            offset_2 = offset_1;
            offset_1 = real_off;
        }

        copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
        sequences.push(SequenceOut {
            off_base,
            lit_len: (m_pos - anchor) as u32,
            match_len: match_len as u32,
        });

        pos = m_pos + match_len;
        anchor = pos;
        lazy_skipping = false;

        // 3. Immediate `offset_2` (`rep[1]`) chain when `lit_len == 0` (C zstd_lazy.c:1801-1811).
        if offset_2 > 0 {
            while pos < end && read_u32_le(src, pos) == read_u32_le(src, pos - offset_2) {
                let rml = 4 + count_match_u64_inline(&src[pos + 4..], &src[pos - offset_2 + 4..]);
                core::mem::swap(&mut offset_1, &mut offset_2);
                sequences.push(SequenceOut {
                    off_base: 1,
                    lit_len: 0,
                    match_len: rml as u32,
                });
                pos += rml;
                anchor = pos;
            }
        }
    }

    row_table.next_to_update = next_to_update;
    let final_rep = restore_hoisted_rep(
        initial_rep,
        sequences,
        offset_1,
        offset_2,
        offset_3,
        saved1,
        saved2,
    );

    let tail = src.len() - anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&src[anchor..]);
        lit_pos += tail;
    }
    (lit_pos, final_rep)
}

/// Compact runtime-`chunks` scalar fallback (never instantiated on AVX2/NEON/WASM128
/// hot paths; avoids 3x codegen duplication for the cold pre-2013 scalar tier).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn compress_row_impl_scalar(
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    sequences.clear();

    let src_len = src.len() - dict_len;
    if literals.len() < src_len + 16 {
        literals.resize(src_len + 16, 0);
    }
    let lit_out = &mut literals[..src_len + 16];
    let mut lit_pos = 0usize;
    sequences.reserve(src_len / 32 + 4);

    let min_match = if params.min_match == 5 { 5 } else { 4 };
    let (mml_shift, mml_prime) = row_hash_params(min_match as u32);
    let window_size = params.window_size();
    let chunks_shift = row_table.chunks.trailing_zeros().min(2);
    let chunks = 1usize << chunks_shift;
    let max_slots = 16usize << chunks_shift;
    let slot_mask = max_slots - 1;
    let depth = params.search_depth().min(max_slots);
    let depth_mask: u64 = if depth >= 64 {
        u64::MAX
    } else {
        (1u64 << depth) - 1
    };

    let row_shift = 64 - row_table.row_log;
    let tag_shift = 57 - row_table.row_log;
    let row_mask = (1usize << row_table.row_log) - 1;
    let tags: &mut [[u8; 16]] = row_table.tags.as_mut_slice();
    let entries: &mut [[u32; 16]] = row_table.entries.as_mut_slice();
    let mut next_to_update = if row_table.next_to_update == 0 {
        dict_len
    } else {
        row_table.next_to_update
    };

    let mut anchor = dict_len;
    let mut pos = dict_len;
    let end = src.len().saturating_sub(8);

    if pos >= end {
        let tail = src.len() - anchor;
        if tail > 0 {
            lit_out[..tail].copy_from_slice(&src[anchor..]);
            lit_pos = tail;
        }
        return (lit_pos, *initial_rep);
    }

    let mut offset_1 = initial_rep[0] as usize;
    let mut offset_2 = initial_rep[1] as usize;
    let mut offset_3 = initial_rep[2] as usize;

    while pos == anchor && pos < end {
        if offset_2 == 0 || offset_2 > pos || offset_2 > window_size {
            break;
        }
        let rp = pos - offset_2;
        if read_u32_le(src, pos) != read_u32_le(src, rp) {
            break;
        }
        let rml = 4 + count_match_u64_inline(&src[pos + 4..], &src[rp + 4..]);
        core::mem::swap(&mut offset_1, &mut offset_2);
        sequences.push(SequenceOut {
            off_base: 1,
            lit_len: 0,
            match_len: rml as u32,
        });
        pos += rml;
        anchor = pos;
    }

    if pos == 0 {
        pos = 1;
    }

    let mut saved1 = 0usize;
    let mut saved2 = 0usize;
    let max_rep = pos.min(window_size);
    if offset_2 > max_rep {
        saved2 = offset_2;
        offset_2 = 0;
    }
    if offset_1 > max_rep {
        saved1 = offset_1;
        offset_1 = 0;
    }

    let mut lazy_skipping = false;

    while pos < end {
        let mut match_len = 0usize;
        let mut off_base = 1u32;
        let mut best_pos = pos + 1;

        if offset_1 > 0 && pos + 1 < end {
            let rpos = pos + 1 - offset_1;
            if read_u32_le(src, rpos) == read_u32_le(src, pos + 1) {
                match_len = 4 + count_match_u64_inline(&src[pos + 5..], &src[rpos + 4..]);
            }
        }

        let mut ip = pos;
        let mut probe_stage: u8 = if lazy_level == 0 && match_len >= 4 {
            3
        } else {
            0
        };
        let mut probe_pos = pos;
        let mut probe_min_len = if match_len >= 4 { match_len + 1 } else { 4 };
        let mut probe_skip = lazy_skipping;

        while probe_stage < 3 {
            if probe_stage >= 1 {
                if offset_1 > 0
                    && read_u32_le(src, probe_pos) == read_u32_le(src, probe_pos - offset_1)
                {
                    let ml_rep = 4 + count_match_u64_inline(
                        &src[probe_pos + 4..],
                        &src[probe_pos - offset_1 + 4..],
                    );
                    let mult: i32 = if probe_stage == 1 { 3 } else { 4 };
                    let gain2 = (ml_rep as i32) * mult;
                    let gain1 = (match_len as i32) * mult - (off_base.ilog2() as i32) + 1;
                    if gain2 > gain1 {
                        match_len = ml_rep;
                        off_base = 1;
                        best_pos = probe_pos;
                    }
                }
                let bonus: i32 = if probe_stage == 1 { 4 } else { 7 };
                let gain1 = (match_len as i32) * 4 - (off_base.ilog2() as i32) + bonus;
                probe_min_len = ((gain1 + 6) / 4).max(4) as usize;
            }

            let found = if probe_pos + 8 > src.len() {
                None
            } else {
                let mut idx = next_to_update;
                if idx < probe_pos {
                    if probe_skip {
                        if idx + 8 <= src.len() {
                            row_insert_raw(
                                tags,
                                entries,
                                row_mask,
                                row_shift,
                                tag_shift,
                                chunks_shift,
                                slot_mask,
                                src,
                                idx,
                                buf_base,
                                mml_shift,
                                mml_prime,
                            );
                        }
                    } else {
                        let catch_end = probe_pos.min(src.len().saturating_sub(7));
                        if catch_end.saturating_sub(idx) > 384 {
                            let bound = idx + 96;
                            while idx < bound {
                                row_insert_raw(
                                    tags,
                                    entries,
                                    row_mask,
                                    row_shift,
                                    tag_shift,
                                    chunks_shift,
                                    slot_mask,
                                    src,
                                    idx,
                                    buf_base,
                                    mml_shift,
                                    mml_prime,
                                );
                                idx += 1;
                            }
                            idx = catch_end - 32;
                        }
                        while idx < catch_end {
                            row_insert_raw(
                                tags,
                                entries,
                                row_mask,
                                row_shift,
                                tag_shift,
                                chunks_shift,
                                slot_mask,
                                src,
                                idx,
                                buf_base,
                                mml_shift,
                                mml_prime,
                            );
                            idx += 1;
                        }
                    }
                }

                let v = read_u64_le(src, probe_pos);
                let target4 = v as u32;
                let (row, tag) =
                    row_hash_and_tag_fast(v, row_shift, tag_shift, mml_shift, mml_prime);
                let row_idx = row & row_mask;
                let base_chunk = row_idx << chunks_shift;
                let head = (tags[base_chunk][0] as usize) & slot_mask;
                let mut raw = 0u64;
                for c in 0..chunks {
                    raw |=
                        (ScalarTagMatcher.match16(&tags[base_chunk + c], tag) as u64) << (c * 16);
                }
                raw &= !1u64;
                let mut rot_mask = match chunks_shift {
                    0 => ((raw as u16).rotate_right(head as u32) as u64) & depth_mask,
                    1 => ((raw as u32).rotate_right(head as u32) as u64) & depth_mask,
                    _ => raw.rotate_right(head as u32) & depth_mask,
                };

                let mut best: Option<MatchCandidate> = None;
                let mut req_len = probe_min_len.max(4);
                let cur_vpos = buf_base + probe_pos as u32;
                let low_pos = probe_pos.saturating_sub(window_size);
                if rot_mask != 0 && probe_pos + req_len <= src.len() {
                    let mut tail_off = req_len - 4;
                    let mut tail4 = read_u32_le(src, probe_pos + tail_off);
                    while rot_mask != 0 {
                        let rel = rot_mask.trailing_zeros() as usize;
                        rot_mask &= rot_mask - 1;
                        let slot = (head + rel) & slot_mask;
                        let cand_v = entries[base_chunk | (slot >> 4)][slot & 15];
                        let cand = cand_v.wrapping_sub(buf_base) as usize;
                        if cand >= probe_pos || cand < low_pos {
                            break;
                        }
                        if read_u32_le(src, cand + tail_off) != tail4
                            || read_u32_le(src, cand) != target4
                        {
                            continue;
                        }
                        let ml =
                            4 + count_match_u64_inline(&src[probe_pos + 4..], &src[cand + 4..]);
                        if ml >= req_len {
                            best = Some(MatchCandidate {
                                off_base: (probe_pos - cand) as u32 + 3,
                                match_len: ml as u32,
                            });
                            req_len = ml + 1;
                            if probe_pos + req_len > src.len() {
                                break;
                            }
                            tail_off = req_len - 4;
                            tail4 = read_u32_le(src, probe_pos + tail_off);
                        }
                    }
                }
                let mut new_slot = head.wrapping_sub(1) & slot_mask;
                if new_slot == 0 {
                    new_slot = slot_mask;
                }
                tags[base_chunk][0] = new_slot as u8;
                let ins_chunk = base_chunk | (new_slot >> 4);
                tags[ins_chunk][new_slot & 15] = tag;
                entries[ins_chunk][new_slot & 15] = cur_vpos;
                next_to_update = probe_pos + 1;
                best
            };

            if probe_stage == 0 {
                if let Some(m0) = found {
                    match_len = m0.match_len as usize;
                    off_base = m0.off_base;
                    best_pos = pos;
                }
                if match_len < 4 {
                    let step = ((pos - anchor) >> 8) + 1;
                    pos += step;
                    lazy_skipping = step > K_LAZY_SKIPPING_STEP;
                    break;
                }
                if lazy_level >= 1 && ip + 1 < end {
                    ip += 1;
                    probe_stage = 1;
                    probe_pos = ip;
                    probe_skip = false;
                    continue;
                }
                break;
            } else {
                let bonus: i32 = if probe_stage == 1 { 4 } else { 7 };
                let gain1 = (match_len as i32) * 4 - (off_base.ilog2() as i32) + bonus;
                if let Some(m) = found
                    && (m.match_len as i32) * 4 - (m.off_base.ilog2() as i32) > gain1
                {
                    match_len = m.match_len as usize;
                    off_base = m.off_base;
                    best_pos = probe_pos;
                    if ip + 1 < end {
                        ip += 1;
                        probe_stage = 1;
                        probe_pos = ip;
                        probe_skip = false;
                        continue;
                    }
                    break;
                } else if probe_stage == 1 && lazy_level >= 2 && ip + 1 < end {
                    ip += 1;
                    probe_stage = 2;
                    probe_pos = ip;
                    probe_skip = false;
                    continue;
                }
                break;
            }
        }

        if match_len < 4 {
            continue;
        }

        let mut m_pos = best_pos;
        if off_base >= 4 {
            let real_off = (off_base - 3) as usize;
            let mut r_pos = m_pos - real_off;
            while m_pos > anchor && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
                m_pos -= 1;
                r_pos -= 1;
                match_len += 1;
            }
            offset_3 = offset_2;
            offset_2 = offset_1;
            offset_1 = real_off;
        }

        copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
        sequences.push(SequenceOut {
            off_base,
            lit_len: (m_pos - anchor) as u32,
            match_len: match_len as u32,
        });

        pos = m_pos + match_len;
        anchor = pos;
        lazy_skipping = false;

        if offset_2 > 0 {
            while pos < end && read_u32_le(src, pos) == read_u32_le(src, pos - offset_2) {
                let rml = 4 + count_match_u64_inline(&src[pos + 4..], &src[pos - offset_2 + 4..]);
                core::mem::swap(&mut offset_1, &mut offset_2);
                sequences.push(SequenceOut {
                    off_base: 1,
                    lit_len: 0,
                    match_len: rml as u32,
                });
                pos += rml;
                anchor = pos;
            }
        }
    }

    row_table.next_to_update = next_to_update;
    let final_rep = restore_hoisted_rep(
        initial_rep,
        sequences,
        offset_1,
        offset_2,
        offset_3,
        saved1,
        saved2,
    );

    let tail = src.len() - anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&src[anchor..]);
        lit_pos += tail;
    }
    (lit_pos, final_rep)
}

/// Dispatch `CHUNKS` (`1`, `2`, `4`) inside a single SIMD tier function.
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    )
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compress_row_impl_t<M: TagMatcher>(
    matcher: M,
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    match row_table.chunks {
        1 => compress_row_chunks_t::<1, _>(
            matcher,
            src,
            dict_len,
            buf_base,
            params,
            row_table,
            initial_rep,
            lazy_level,
            literals,
            sequences,
        ),
        2 => compress_row_chunks_t::<2, _>(
            matcher,
            src,
            dict_len,
            buf_base,
            params,
            row_table,
            initial_rep,
            lazy_level,
            literals,
            sequences,
        ),
        _ => compress_row_chunks_t::<4, _>(
            matcher,
            src,
            dict_len,
            buf_base,
            params,
            row_table,
            initial_rep,
            lazy_level,
            literals,
            sequences,
        ),
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn compress_row_impl_v3(
    token: archmage::X64V3Token,
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    compress_row_impl_t(
        token,
        src,
        dict_len,
        buf_base,
        params,
        row_table,
        initial_rep,
        lazy_level,
        literals,
        sequences,
    )
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn compress_row_impl_neon(
    token: archmage::NeonToken,
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    compress_row_impl_t(
        token,
        src,
        dict_len,
        buf_base,
        params,
        row_table,
        initial_rep,
        lazy_level,
        literals,
        sequences,
    )
}

#[cfg(all(feature = "simd", target_arch = "wasm32"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn compress_row_impl_wasm128(
    token: archmage::Wasm128Token,
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    compress_row_impl_t(
        token,
        src,
        dict_len,
        buf_base,
        params,
        row_table,
        initial_rep,
        lazy_level,
        literals,
        sequences,
    )
}

/// Minimum match length required for a candidate at `pos + 1` to beat `cur` under `is_better_lazy`.
#[inline(always)]
fn lazy_min_useful_len(cur: &MatchCandidate, min_match: usize) -> usize {
    // Need `other.ml * 4 - offset_cost > cur.gain() + 4`, with `offset_cost >= 1`
    // => `other.ml * 4 >= cur.gain() + 6` => `other.ml >= (cur.gain() + 9) / 4`.
    ((cur.gain() + 9) / 4).max(min_match as i64) as usize
}

/// Minimum match length required for a candidate at `pos + 2` to beat `cur` in Lazy2.
#[inline(always)]
fn lazy2_min_useful_len(cur: &MatchCandidate, min_match: usize) -> usize {
    // Need `other.ml * 4 - offset_cost > cur.gain() + 6`, with `offset_cost >= 1`
    // => `other.ml * 4 >= cur.gain() + 8` => `other.ml >= (cur.gain() + 11) / 4`.
    ((cur.gain() + 11) / 4).max(min_match as i64) as usize
}

/// Entry point for SIMD 16/32/64-way row-hash compression (`lazy_level`: 0=Greedy, 1=Lazy, 2=Lazy2).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_row_dict_ext_into(
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64",
            target_arch = "wasm32"
        )
    ))]
    {
        use archmage::SimdToken as _;
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = archmage::X64V3Token::summon() {
            return compress_row_impl_v3(
                tok,
                src,
                dict_len,
                buf_base,
                params,
                row_table,
                initial_rep,
                lazy_level,
                literals,
                sequences,
            );
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(tok) = archmage::NeonToken::summon() {
            return compress_row_impl_neon(
                tok,
                src,
                dict_len,
                buf_base,
                params,
                row_table,
                initial_rep,
                lazy_level,
                literals,
                sequences,
            );
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(tok) = archmage::Wasm128Token::summon() {
            return compress_row_impl_wasm128(
                tok,
                src,
                dict_len,
                buf_base,
                params,
                row_table,
                initial_rep,
                lazy_level,
                literals,
                sequences,
            );
        }
    }
    compress_row_impl_scalar(
        src,
        dict_len,
        buf_base,
        params,
        row_table,
        initial_rep,
        lazy_level,
        literals,
        sequences,
    )
}

/// Check repcode offset `off` at `input[pos..]` against `input` or `dict`.
#[inline(always)]
fn check_rep_row_attached(
    input: &[u8],
    dict: &[u8],
    pos: usize,
    off: usize,
    target4: u32,
    window_size: usize,
) -> Option<usize> {
    if off == 0 || off > window_size {
        return None;
    }
    if off <= pos {
        let rp = pos - off;
        if read_u32_le(input, rp) == target4 {
            return Some(4 + count_match(&input[pos + 4..], &input[rp + 4..]));
        }
        return None;
    }
    let from_dict = off - pos;
    if from_dict > dict.len() {
        return None;
    }
    let dp = dict.len() - from_dict;
    if dp + 4 <= dict.len() {
        if read_u32_le(dict, dp) == target4 {
            return Some(4 + super::zstd_fast::count_match_dict(input, pos + 4, dict, dp + 4));
        }
        None
    } else {
        let ml = super::zstd_fast::count_match_dict(input, pos, dict, dp);
        if ml >= 4 { Some(ml) } else { None }
    }
}

/// Compute rotated SIMD tag-match bitmask for a `RowHashTable` row (`chunks` in `{1, 2, 4}`).
#[inline(always)]
fn match_row_mask<M: TagMatcher>(
    matcher: M,
    tags: &[[u8; 16]],
    base_chunk: usize,
    chunks: usize,
    head: usize,
    tag: u8,
    depth_mask: u64,
) -> u64 {
    if chunks == 1 {
        let m0 = matcher.match16(&tags[base_chunk], tag) & !1u16;
        (m0.rotate_right(head as u32) as u64) & depth_mask
    } else if chunks == 2 {
        let m0 = (matcher.match16(&tags[base_chunk], tag) & !1u16) as u32;
        let m1 = matcher.match16(&tags[base_chunk + 1], tag) as u32;
        let raw = m0 | (m1 << 16);
        (raw.rotate_right(head as u32) as u64) & depth_mask
    } else {
        let m0 = (matcher.match16(&tags[base_chunk], tag) & !1u16) as u64;
        let m1 = matcher.match16(&tags[base_chunk + 1], tag) as u64;
        let m2 = matcher.match16(&tags[base_chunk + 2], tag) as u64;
        let m3 = matcher.match16(&tags[base_chunk + 3], tag) as u64;
        let raw = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
        raw.rotate_right(head as u32) & depth_mask
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn search_row_attached<M: TagMatcher>(
    matcher: M,
    input: &[u8],
    dict: &[u8],
    dict_row: &RowHashTable,
    pos: usize,
    buf_base: u32,
    row_table: &mut RowHashTable,
    row_mask: usize,
    row_shift: u32,
    tag_shift: u32,
    chunks: usize,
    chunks_shift: u32,
    slot_mask: usize,
    next_to_update: &mut usize,
    rep: &RepCodes,
    lit_len: u32,
    depth_mask: u64,
    window_size: usize,
    min_match: usize,
    mml_shift: u32,
    mml_prime: u64,
    min_useful_len: usize,
    lazy_skipping: bool,
) -> Option<MatchCandidate> {
    let src_len = input.len();
    let dict_len = dict.len();
    if pos + 8 > src_len {
        return None;
    }

    let v = read_u64_le(input, pos);
    let target4 = v as u32;

    // 1. Check all 3 repcodes across `input` and `dict`.
    let rep_offs = if lit_len == 0 {
        [rep.rep[1], rep.rep[2], rep.rep[0].wrapping_sub(1)]
    } else {
        rep.rep
    };
    let mut best: Option<MatchCandidate> = None;
    for (rep_idx, &off_u32) in rep_offs.iter().enumerate() {
        if let Some(ml) =
            check_rep_row_attached(input, dict, pos, off_u32 as usize, target4, window_size)
        {
            if ml >= min_match && best.is_none_or(|b| ml > b.match_len as usize) {
                let mc = MatchCandidate {
                    off_base: (rep_idx as u32) + 1,
                    match_len: ml as u32,
                };
                if ml >= 128 {
                    *next_to_update = (*next_to_update).max(pos + 1);
                    return Some(mc);
                }
                best = Some(mc);
            }
        }
    }

    // 2. Catch up uninserted positions in `input`.
    let mut idx = *next_to_update;
    if idx < pos {
        if lazy_skipping {
            if idx + 8 <= src_len {
                row_insert_raw(
                    &mut row_table.tags,
                    &mut row_table.entries,
                    row_mask,
                    row_shift,
                    tag_shift,
                    chunks_shift,
                    slot_mask,
                    input,
                    idx,
                    buf_base,
                    mml_shift,
                    mml_prime,
                );
            }
        } else {
            if pos - idx > 64 {
                idx = pos - 64;
            }
            let catch_end = pos.min(src_len.saturating_sub(7));
            while idx < catch_end {
                row_insert_raw(
                    &mut row_table.tags,
                    &mut row_table.entries,
                    row_mask,
                    row_shift,
                    tag_shift,
                    chunks_shift,
                    slot_mask,
                    input,
                    idx,
                    buf_base,
                    mml_shift,
                    mml_prime,
                );
                idx += 1;
            }
        }
    }

    let (row, tag) = row_hash_and_tag_fast(v, row_shift, tag_shift, mml_shift, mml_prime);
    let row_idx = row & row_mask;
    let base_chunk = row_idx << chunks_shift;

    let mut req_len = match best {
        Some(b) => (b.match_len as usize) + 1,
        None => min_useful_len.max(min_match),
    };

    let cur_vpos = buf_base + pos as u32;
    let max_dist = pos.min(window_size) as u32;

    // 3. Search `input` row table first (closer offsets).
    let head = (row_table.tags[base_chunk][0] as usize) & slot_mask;
    let mut rot_mask = match_row_mask(
        matcher,
        &row_table.tags,
        base_chunk,
        chunks,
        head,
        tag,
        depth_mask,
    );
    if rot_mask != 0 && pos + req_len <= src_len {
        let mut tail_off = req_len - 4;
        let mut tail4 = read_u32_le(input, pos + tail_off);
        while rot_mask != 0 {
            let rel = rot_mask.trailing_zeros() as usize;
            rot_mask &= rot_mask - 1;
            let slot = (head + rel) & slot_mask;
            let cand_v = row_table.entries[base_chunk + (slot >> 4)][slot & 15];
            let dist = cur_vpos.wrapping_sub(cand_v);
            if dist.wrapping_sub(1) >= max_dist {
                break;
            }
            let cand = pos - dist as usize;
            if read_u32_le(input, cand + tail_off) != tail4 {
                continue;
            }
            if read_u32_le(input, cand) != target4 {
                continue;
            }
            let ml = 4 + count_match(&input[pos + 4..], &input[cand + 4..]);
            if ml >= req_len {
                best = Some(MatchCandidate {
                    off_base: dist + 3,
                    match_len: ml as u32,
                });
                req_len = ml + 1;
                if ml >= 128 || pos + req_len > src_len {
                    break;
                }
                tail_off = req_len - 4;
                tail4 = read_u32_le(input, pos + tail_off);
            }
        }
    }

    // 4. Search read-only pre-hashed dictionary row table.
    if pos + req_len <= src_len && req_len <= 128 {
        let d_head = (dict_row.tags[base_chunk][0] as usize) & slot_mask;
        let mut d_mask = match_row_mask(
            matcher,
            &dict_row.tags,
            base_chunk,
            chunks,
            d_head,
            tag,
            depth_mask,
        );
        if d_mask != 0 {
            let mut tail_off = req_len - 4;
            let mut tail4 = read_u32_le(input, pos + tail_off);
            while d_mask != 0 {
                let rel = d_mask.trailing_zeros() as usize;
                d_mask &= d_mask - 1;
                let slot = (d_head + rel) & slot_mask;
                let dv = dict_row.entries[base_chunk + (slot >> 4)][slot & 15];
                if dv == 0 {
                    break;
                }
                let dp = (dv - 1) as usize;
                let off = (dict_len - dp) + pos;
                if off > window_size {
                    break;
                }
                if dp + tail_off + 4 <= dict_len && read_u32_le(dict, dp + tail_off) != tail4 {
                    continue;
                }
                if read_u32_le(dict, dp) != target4 {
                    continue;
                }
                let ml = 4 + super::zstd_fast::count_match_dict(input, pos + 4, dict, dp + 4);
                if ml >= req_len {
                    best = Some(MatchCandidate {
                        off_base: (off as u32) + 3,
                        match_len: ml as u32,
                    });
                    req_len = ml + 1;
                    if ml >= 128 || pos + req_len > src_len {
                        break;
                    }
                    tail_off = req_len - 4;
                    tail4 = read_u32_le(input, pos + tail_off);
                }
            }
        }
    }

    // 5. Insert `pos` into `row_table` (leaving `dict_row` immutable).
    let mut new_slot = head.wrapping_sub(1) & slot_mask;
    if new_slot == 0 {
        new_slot = slot_mask;
    }
    row_table.tags[base_chunk][0] = new_slot as u8;
    let ins_chunk = base_chunk + (new_slot >> 4);
    let ins_lane = new_slot & 15;
    row_table.tags[ins_chunk][ins_lane] = tag;
    row_table.entries[ins_chunk][ins_lane] = cur_vpos;
    *next_to_update = pos + 1;

    best
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compress_row_attached_t<M: TagMatcher>(
    matcher: M,
    input: &[u8],
    dict: &[u8],
    dict_row: &RowHashTable,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) {
    literals.clear();
    sequences.clear();

    let src_len = input.len();
    literals.reserve(src_len);
    sequences.reserve(src_len / 32 + 4);

    let min_match = if params.min_match == 5 { 5 } else { 4 };
    let (mml_shift, mml_prime) = row_hash_params(min_match as u32);
    let window_size = params.window_size();
    let chunks = row_table.chunks;
    let chunks_shift = chunks.trailing_zeros().min(2);
    let max_slots = 16usize << chunks_shift;
    let slot_mask = max_slots - 1;
    let depth = params.search_depth().min(max_slots);
    let depth_mask: u64 = if depth >= 64 {
        u64::MAX
    } else {
        (1u64 << depth) - 1
    };
    let post_match_eager: usize = match lazy_level {
        0 => 2,
        1 => 3,
        _ => 4,
    };
    let lazy_stop_len: u32 = if lazy_level <= 1 { 64 } else { 128 };

    let row_shift = 64 - row_table.row_log;
    let tag_shift = 57 - row_table.row_log;
    let row_mask = (1usize << row_table.row_log) - 1;
    let mut next_to_update = 0usize;

    let mut rep = RepCodes { rep: *initial_rep };
    let mut anchor = 0usize;
    let mut pos = 0usize;
    let end = src_len.saturating_sub(8);
    let mut lazy_skipping = false;

    while pos < end {
        let mut best_pos = pos;
        let mut best_match: Option<MatchCandidate> = None;
        let mut probe_pos = pos;
        let mut probe_stage: u8 = 0;
        let mut probe_min_len = min_match;
        let mut probe_skip = lazy_skipping;

        loop {
            let probe_ll = (probe_pos - anchor) as u32;
            let found = search_row_attached(
                matcher,
                input,
                dict,
                dict_row,
                probe_pos,
                buf_base,
                row_table,
                row_mask,
                row_shift,
                tag_shift,
                chunks,
                chunks_shift,
                slot_mask,
                &mut next_to_update,
                &rep,
                probe_ll,
                depth_mask,
                window_size,
                min_match,
                mml_shift,
                mml_prime,
                probe_min_len,
                probe_skip,
            );
            if probe_stage == 0 {
                let Some(m0) = found else {
                    let step = ((pos - anchor) >> 7) + 1;
                    pos += step;
                    lazy_skipping = step > K_LAZY_SKIPPING_STEP;
                    break;
                };
                best_pos = pos;
                best_match = Some(m0);
            } else if probe_stage == 1 {
                let cur = best_match.unwrap();
                if let Some(m1) = found
                    && cur.is_better_lazy(&m1)
                {
                    best_pos += 1;
                    best_match = Some(m1);
                } else if lazy_level >= 2 && cur.match_len < 32 && best_pos + 2 < end {
                    probe_stage = 2;
                    probe_pos = best_pos + 2;
                    probe_min_len = lazy2_min_useful_len(&cur, min_match);
                    probe_skip = false;
                    continue;
                } else {
                    break;
                }
            } else {
                let cur = best_match.unwrap();
                if let Some(m2) = found
                    && m2.gain() > cur.gain() + 6
                {
                    best_pos += 2;
                    best_match = Some(m2);
                } else {
                    break;
                }
            }

            let cur = best_match.unwrap();
            if lazy_level >= 1 && cur.match_len < lazy_stop_len && best_pos + 1 < end {
                probe_stage = 1;
                probe_pos = best_pos + 1;
                probe_min_len = lazy_min_useful_len(&cur, min_match);
                probe_skip = false;
                continue;
            }
            break;
        }

        let Some(best_match) = best_match else {
            continue;
        };

        // Backward match extension across `input` and `dict`.
        let mut m_pos = best_pos;
        let mut ml = best_match.match_len as usize;
        let (real_off, min_pos) = if best_match.off_base >= 4 {
            ((best_match.off_base - 3) as usize, anchor)
        } else {
            let orig_ll = (best_pos - anchor) as u32;
            let off = rep.get_offset((best_match.off_base - 1) as usize, orig_ll) as usize;
            let mp = if best_pos > anchor {
                anchor + 1
            } else {
                anchor
            };
            (off, mp)
        };
        if real_off > 0 && real_off <= window_size {
            while m_pos > min_pos
                && m_pos > real_off
                && input[m_pos - 1] == input[m_pos - 1 - real_off]
            {
                m_pos -= 1;
                ml += 1;
            }
            if m_pos > min_pos && m_pos <= real_off {
                let from_dict = real_off - m_pos;
                if from_dict <= dict.len() {
                    let mut dp = dict.len() - from_dict;
                    while m_pos > min_pos && dp > 0 && input[m_pos - 1] == dict[dp - 1] {
                        m_pos -= 1;
                        dp -= 1;
                        ml += 1;
                    }
                }
            }
        }

        emit_match_fast(
            input,
            literals,
            sequences,
            &mut rep,
            anchor,
            m_pos,
            best_match.off_base,
            ml as u32,
        );

        let me = m_pos + ml;
        let limit = me.min(end);
        let start = next_to_update;
        if start < limit {
            let eager_end = (start + post_match_eager).min(limit);
            for p in start..eager_end {
                row_insert_raw(
                    &mut row_table.tags,
                    &mut row_table.entries,
                    row_mask,
                    row_shift,
                    tag_shift,
                    chunks_shift,
                    slot_mask,
                    input,
                    p,
                    buf_base,
                    mml_shift,
                    mml_prime,
                );
            }
            if limit >= eager_end + 2 {
                row_insert_raw(
                    &mut row_table.tags,
                    &mut row_table.entries,
                    row_mask,
                    row_shift,
                    tag_shift,
                    chunks_shift,
                    slot_mask,
                    input,
                    limit - 2,
                    buf_base,
                    mml_shift,
                    mml_prime,
                );
            }
        }
        next_to_update = me;
        pos = me;
        anchor = pos;
        lazy_skipping = false;
    }

    row_table.next_to_update = next_to_update;
    if anchor < src_len {
        literals.extend_from_slice(&input[anchor..]);
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn compress_row_attached_v3(
    token: archmage::X64V3Token,
    input: &[u8],
    dict: &[u8],
    dict_row: &RowHashTable,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) {
    compress_row_attached_t(
        token,
        input,
        dict,
        dict_row,
        buf_base,
        params,
        row_table,
        initial_rep,
        lazy_level,
        literals,
        sequences,
    );
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn compress_row_attached_neon(
    token: archmage::NeonToken,
    input: &[u8],
    dict: &[u8],
    dict_row: &RowHashTable,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) {
    compress_row_attached_t(
        token,
        input,
        dict,
        dict_row,
        buf_base,
        params,
        row_table,
        initial_rep,
        lazy_level,
        literals,
        sequences,
    );
}

#[cfg(all(feature = "simd", target_arch = "wasm32"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn compress_row_attached_wasm128(
    token: archmage::Wasm128Token,
    input: &[u8],
    dict: &[u8],
    dict_row: &RowHashTable,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) {
    compress_row_attached_t(
        token,
        input,
        dict,
        dict_row,
        buf_base,
        params,
        row_table,
        initial_rep,
        lazy_level,
        literals,
        sequences,
    );
}

/// Entry point for SIMD row-hash compression with a pre-hashed read-only dictionary.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_row_attached_dict_into(
    input: &[u8],
    dict: &[u8],
    dict_row: &RowHashTable,
    buf_base: u32,
    params: &CompressionParams,
    row_table: &mut RowHashTable,
    initial_rep: &[u32; 3],
    lazy_level: u8,
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) {
    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64",
            target_arch = "wasm32"
        )
    ))]
    {
        use archmage::SimdToken as _;
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = archmage::X64V3Token::summon() {
            compress_row_attached_v3(
                tok,
                input,
                dict,
                dict_row,
                buf_base,
                params,
                row_table,
                initial_rep,
                lazy_level,
                literals,
                sequences,
            );
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(tok) = archmage::NeonToken::summon() {
            compress_row_attached_neon(
                tok,
                input,
                dict,
                dict_row,
                buf_base,
                params,
                row_table,
                initial_rep,
                lazy_level,
                literals,
                sequences,
            );
            return;
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(tok) = archmage::Wasm128Token::summon() {
            compress_row_attached_wasm128(
                tok,
                input,
                dict,
                dict_row,
                buf_base,
                params,
                row_table,
                initial_rep,
                lazy_level,
                literals,
                sequences,
            );
            return;
        }
    }
    compress_row_attached_t(
        ScalarTagMatcher,
        input,
        dict,
        dict_row,
        buf_base,
        params,
        row_table,
        initial_rep,
        lazy_level,
        literals,
        sequences,
    );
}

// ---------------------------------------------------------------------------
// DUBT sentinel (from C zstd `ZSTD_DUBT_UNSORTED_MARK`)
// ---------------------------------------------------------------------------

/// Marks a binary-tree node as "inserted into the hash chain but not yet
/// sorted into the tree". Stored in a position's *larger* child slot.
///
/// C `libzstd` uses `ZSTD_DUBT_UNSORTED_MARK == 1` together with a 2-based
/// `ZSTD_WINDOW_START_INDEX = 2` so real positions never equal `1`. Because
/// `zenzstd`'s `BinaryTree` indexes positions from `0`, we use `u32::MAX`
/// (unreachable by any real buffer position `< 1 << 29` and never produced by
/// `saturating_sub` in [`BinaryTree::reduce`]) so live indices never collide
/// with the sentinel.
///
/// Dict-prefix positions are seeded as unsorted chains by
/// [`prefill_binary_tree`] (cheap, O(n)); the search lazily sorts them into the
/// tree on first use via [`BinaryTree::sort_unsorted_chain`], matching
/// `ZSTD_DUBT_findBestMatch`.
const DUBT_UNSORTED_MARK: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// Lazy skipping constant (from C zstd)
// ---------------------------------------------------------------------------

/// When step exceeds this, enable lazy skipping mode (fewer hash insertions).
const K_LAZY_SKIPPING_STEP: usize = 8;

// ---------------------------------------------------------------------------
// Greedy strategy
// ---------------------------------------------------------------------------

/// Insert up to `MAX_POST_MATCH_INSERTS` uninserted positions starting at
/// `next_to_update` (never re-inserting already-indexed positions, avoiding
/// self-loops in `chain`), then advance `next_to_update` to `match_end`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn insert_after_match(
    src: &[u8],
    buf_base: u32,
    next_to_update: &mut usize,
    match_end: usize,
    end: usize,
    htable: &mut [u32],
    chain: &mut [u32],
    params: &CompressionParams,
) {
    const MAX_EAGER: usize = 8;
    let limit = match_end.min(end);
    let start = *next_to_update;
    if start < limit {
        let eager_end = (start + MAX_EAGER).min(limit);
        for p in start..eager_end {
            insert_hash_chain_ext(src, p, buf_base, htable, chain, params);
        }
        // Also index near the end of long matches for cross-match chaining.
        if limit >= eager_end + 2 {
            insert_hash_chain_ext(src, limit - 2, buf_base, htable, chain, params);
        }
    }
    *next_to_update = match_end;
}

/// Greedy strategy using externally-owned hash + chain tables.
pub fn compress_greedy_ext(
    src: &[u8],
    params: &CompressionParams,
    htable: &mut [u32],
    chain: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    compress_greedy_dict_ext(src, 0, 1, params, htable, chain, initial_rep)
}

/// Greedy strategy with dict prefix, using externally-owned tables and epoch base `buf_base` (`>= 1`).
#[allow(clippy::too_many_arguments)]
pub fn compress_greedy_dict_ext(
    combined: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    chain: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let src_len = combined.len() - dict_len;
    let mut rep = RepCodes { rep: *initial_rep };
    let mut sequences: Vec<SequenceOut> = Vec::with_capacity(src_len / 32 + 4);
    let mut literals: Vec<u8> = Vec::with_capacity(src_len);
    let mut anchor = dict_len;
    let mut pos = dict_len;
    let end = combined.len().saturating_sub(8);
    let mut next_to_update: usize = dict_len;
    let mut lazy_skipping = false;

    while pos < end {
        let ll = (pos - anchor) as u32;
        let best = search_hash_chain_ext(
            combined,
            pos,
            buf_base,
            htable,
            chain,
            &rep,
            params,
            ll,
            &mut next_to_update,
            lazy_skipping,
        );
        if let Some(m) = best {
            literals.extend_from_slice(&combined[anchor..pos]);
            let seq = SequenceOut {
                off_base: m.off_base,
                lit_len: ll,
                match_len: m.match_len,
            };
            rep.update(seq.off_base, ll);
            sequences.push(seq);
            let me = pos + m.match_len as usize;
            insert_after_match(
                combined,
                buf_base,
                &mut next_to_update,
                me,
                end,
                htable,
                chain,
                params,
            );
            pos = me;
            anchor = pos;
            lazy_skipping = false;
        } else {
            let step = ((pos - anchor) >> 7) + 1;
            pos += step;
            lazy_skipping = step > K_LAZY_SKIPPING_STEP;
        }
    }
    build_block_dict(combined, dict_len, sequences, literals, anchor)
}

// ---------------------------------------------------------------------------
// Lazy strategy
// ---------------------------------------------------------------------------

/// Lazy strategy using externally-owned hash + chain tables.
pub fn compress_lazy_ext(
    src: &[u8],
    params: &CompressionParams,
    htable: &mut [u32],
    chain: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    compress_lazy_dict_ext(src, 0, 1, params, htable, chain, initial_rep)
}

/// Lazy strategy with dict prefix, using externally-owned tables and epoch base `buf_base` (`>= 1`).
#[allow(clippy::too_many_arguments)]
pub fn compress_lazy_dict_ext(
    combined: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    chain: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let src_len = combined.len() - dict_len;
    let mut rep = RepCodes { rep: *initial_rep };
    let mut sequences: Vec<SequenceOut> = Vec::with_capacity(src_len / 32 + 4);
    let mut literals: Vec<u8> = Vec::with_capacity(src_len);
    let mut anchor = dict_len;
    let mut pos = dict_len;
    let end = combined.len().saturating_sub(8);
    let mut next_to_update: usize = dict_len;
    let mut lazy_skipping = false;

    while pos < end {
        let ll = (pos - anchor) as u32;
        let m0 = match search_hash_chain_ext(
            combined,
            pos,
            buf_base,
            htable,
            chain,
            &rep,
            params,
            ll,
            &mut next_to_update,
            lazy_skipping,
        ) {
            Some(m) => m,
            None => {
                let step = ((pos - anchor) >> 7) + 1;
                pos += step;
                lazy_skipping = step > K_LAZY_SKIPPING_STEP;
                continue;
            }
        };
        if pos + 1 < end {
            let ll1 = (pos + 1 - anchor) as u32;
            if let Some(m1) = search_hash_chain_ext(
                combined,
                pos + 1,
                buf_base,
                htable,
                chain,
                &rep,
                params,
                ll1,
                &mut next_to_update,
                false,
            ) {
                if m0.is_better_lazy(&m1) {
                    let llo = (pos + 1 - anchor) as u32;
                    literals.extend_from_slice(&combined[anchor..pos + 1]);
                    let seq = SequenceOut {
                        off_base: m1.off_base,
                        lit_len: llo,
                        match_len: m1.match_len,
                    };
                    rep.update(seq.off_base, llo);
                    sequences.push(seq);
                    let me = pos + 1 + m1.match_len as usize;
                    insert_after_match(
                        combined,
                        buf_base,
                        &mut next_to_update,
                        me,
                        end,
                        htable,
                        chain,
                        params,
                    );
                    pos = me;
                    anchor = pos;
                    lazy_skipping = false;
                    continue;
                }
            }
        }
        literals.extend_from_slice(&combined[anchor..pos]);
        let seq = SequenceOut {
            off_base: m0.off_base,
            lit_len: ll,
            match_len: m0.match_len,
        };
        rep.update(seq.off_base, ll);
        sequences.push(seq);
        let me = pos + m0.match_len as usize;
        insert_after_match(
            combined,
            buf_base,
            &mut next_to_update,
            me,
            end,
            htable,
            chain,
            params,
        );
        pos = me;
        anchor = pos;
        lazy_skipping = false;
    }
    build_block_dict(combined, dict_len, sequences, literals, anchor)
}

// ---------------------------------------------------------------------------
// Lazy2 strategy
// ---------------------------------------------------------------------------

/// Lazy2 strategy using externally-owned hash + chain tables.
pub fn compress_lazy2_ext(
    src: &[u8],
    params: &CompressionParams,
    htable: &mut [u32],
    chain: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    compress_lazy2_dict_ext(src, 0, 1, params, htable, chain, initial_rep)
}

/// Lazy2 strategy with dict prefix, using externally-owned tables and epoch base `buf_base` (`>= 1`).
#[allow(clippy::too_many_arguments)]
pub fn compress_lazy2_dict_ext(
    combined: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    chain: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let src_len = combined.len() - dict_len;
    let mut rep = RepCodes { rep: *initial_rep };
    let mut sequences: Vec<SequenceOut> = Vec::with_capacity(src_len / 32 + 4);
    let mut literals: Vec<u8> = Vec::with_capacity(src_len);
    let mut anchor = dict_len;
    let mut pos = dict_len;
    let end = combined.len().saturating_sub(8);
    let mut next_to_update: usize = dict_len;
    let mut lazy_skipping = false;

    while pos < end {
        let ll = (pos - anchor) as u32;
        let m0 = match search_hash_chain_ext(
            combined,
            pos,
            buf_base,
            htable,
            chain,
            &rep,
            params,
            ll,
            &mut next_to_update,
            lazy_skipping,
        ) {
            Some(m) => m,
            None => {
                let step = ((pos - anchor) >> 7) + 1;
                pos += step;
                lazy_skipping = step > K_LAZY_SKIPPING_STEP;
                continue;
            }
        };
        let mut best_pos = pos;
        let mut best_match = m0;
        if pos + 1 < end {
            let ll1 = (pos + 1 - anchor) as u32;
            if let Some(m1) = search_hash_chain_ext(
                combined,
                pos + 1,
                buf_base,
                htable,
                chain,
                &rep,
                params,
                ll1,
                &mut next_to_update,
                false,
            ) {
                if best_match.is_better_lazy(&m1) {
                    best_pos = pos + 1;
                    best_match = m1;
                    if pos + 2 < end {
                        let ll2 = (pos + 2 - anchor) as u32;
                        if let Some(m2) = search_hash_chain_ext(
                            combined,
                            pos + 2,
                            buf_base,
                            htable,
                            chain,
                            &rep,
                            params,
                            ll2,
                            &mut next_to_update,
                            false,
                        ) {
                            if best_match.is_better_lazy(&m2) {
                                best_pos = pos + 2;
                                best_match = m2;
                            }
                        }
                    }
                }
            }
        }
        let llo = (best_pos - anchor) as u32;
        literals.extend_from_slice(&combined[anchor..best_pos]);
        let seq = SequenceOut {
            off_base: best_match.off_base,
            lit_len: llo,
            match_len: best_match.match_len,
        };
        rep.update(seq.off_base, llo);
        sequences.push(seq);
        let me = best_pos + best_match.match_len as usize;
        insert_after_match(
            combined,
            buf_base,
            &mut next_to_update,
            me,
            end,
            htable,
            chain,
            params,
        );
        pos = me;
        anchor = pos;
        lazy_skipping = false;
    }
    build_block_dict(combined, dict_len, sequences, literals, anchor)
}

// ---------------------------------------------------------------------------
// Binary Tree match finder (used by BtLazy2)
// ---------------------------------------------------------------------------

/// Binary tree table: each position has two entries (smaller_child, larger_child).
///
/// The C zstd reference calls this a "Dynamic Unsorted Binary Tree" (DUBT).
///
/// Memory layout: `tree[2 * (pos & bt_mask)]` = smaller child index,
///                `tree[2 * (pos & bt_mask) + 1]` = larger child index.
pub struct BinaryTree {
    /// Hash table: maps hash -> tree root position.
    pub hash_table: Vec<u32>,
    pub hash_log: u32,
    /// Binary tree storage: 2 entries per position (smaller, larger).
    pub tree: Vec<u32>,
    /// Mask for tree position indexing.
    pub bt_mask: u32,
    /// CRITICAL: Lazy insertion point. Positions from here to current pos
    /// have not been inserted into the tree yet. C zstd's `nextToUpdate`.
    pub next_to_update: usize,
}

impl BinaryTree {
    pub fn new(hash_log: u32, chain_log: u32) -> Self {
        let bt_log = chain_log.saturating_sub(1);
        let bt_size = 1usize << bt_log;
        Self {
            hash_table: vec![0; 1 << hash_log],
            hash_log,
            tree: vec![0; 2 * bt_size],
            bt_mask: (bt_size as u32).wrapping_sub(1),
            next_to_update: 0,
        }
    }

    pub fn clear(&mut self) {
        self.hash_table.fill(0);
        self.tree.fill(0);
        self.next_to_update = 0;
    }

    /// Get the (smaller_child, larger_child) pair indices for a position.
    #[inline]
    fn children_idx(&self, pos: u32) -> (usize, usize) {
        let base = 2 * (pos & self.bt_mask) as usize;
        (base, base + 1)
    }

    /// Sort one already-chained-but-unsorted position into the binary tree.
    ///
    /// Direct port of C zstd's `ZSTD_insertDUBT1`. The position `curr` was
    /// linked into the hash chain (its sorted successor is reachable through
    /// `tree[smaller]`; `tree[larger]` held the previous unsorted candidate,
    /// which the caller has already saved). This walks down from `curr`'s chain
    /// successor, comparing byte content, and rewrites `curr`'s two child slots
    /// so the subtree rooted at `curr` becomes a valid sorted DUBT.
    ///
    /// `window_low` is the lowest valid match index; `bt_low` is the lowest
    /// index still inside the tree window (`curr - bt_mask`, saturating).
    fn insert_dubt1(
        &mut self,
        src: &[u8],
        curr: usize,
        n_compares: usize,
        window_low: usize,
        bt_low: usize,
    ) {
        // `min_match` is unused here: C's `ZSTD_insertDUBT1` compares full byte
        // content and decides order on the first differing byte, regardless of
        // the minimum-match threshold (which only matters for *accepting* a
        // match, not for sorting the tree).
        let (smaller_idx, larger_idx) = self.children_idx(curr as u32);
        let mut smaller_slot = smaller_idx;
        let mut larger_slot = larger_idx;
        let mut terminate_smaller = true;
        let mut terminate_larger = true;
        // The unsorted node's sorted successor is reached through tree[smaller].
        let mut candidate = self.tree[smaller_idx] as usize;

        let mut common_len_smaller: usize = 0;
        let mut common_len_larger: usize = 0;
        let mut depth = n_compares;

        // Stop one byte before buffer end so `src[*+match_len]` is in-bounds.
        let iend = src.len();

        while depth > 0 && candidate > window_low && candidate < curr {
            let match_len_min = common_len_smaller.min(common_len_larger);
            let remaining_a = &src[curr + match_len_min..];
            let remaining_b = if candidate + match_len_min < iend {
                &src[candidate + match_len_min..]
            } else {
                &[][..]
            };
            let match_len = match_len_min + count_match(remaining_a, remaining_b);

            // Equal up to buffer end: can't decide order — drop to keep the tree
            // consistent (C: "miss a bit of compression, but other solutions can
            // corrupt tree").
            if curr + match_len >= iend || candidate + match_len >= iend {
                break;
            }

            let (child_smaller_idx, child_larger_idx) = self.children_idx(candidate as u32);
            if src[candidate + match_len] < src[curr + match_len] {
                // candidate is smaller than curr
                self.tree[smaller_slot] = candidate as u32;
                common_len_smaller = match_len;
                if candidate <= bt_low {
                    terminate_smaller = false;
                    break;
                }
                smaller_slot = child_larger_idx;
                candidate = self.tree[child_larger_idx] as usize;
            } else {
                // candidate is larger than curr
                self.tree[larger_slot] = candidate as u32;
                common_len_larger = match_len;
                if candidate <= bt_low {
                    terminate_larger = false;
                    break;
                }
                larger_slot = child_smaller_idx;
                candidate = self.tree[child_smaller_idx] as usize;
            }
            depth -= 1;
        }

        if terminate_smaller {
            self.tree[smaller_slot] = 0;
        }
        if terminate_larger {
            self.tree[larger_slot] = 0;
        }
    }

    /// Walk the unsorted candidate chain reachable from `head` and sort every
    /// unsorted entry into the tree, returning the first still-sorted index
    /// (the entry point for the subsequent sorted traversal).
    ///
    /// Direct port of the two leading loops of `ZSTD_DUBT_findBestMatch`
    /// ("reach end of unsorted candidates list" + "batch sort stacked
    /// candidates"). Without this, dict-prefix nodes seeded by
    /// [`prefill_binary_tree`] are traversed as if they were sorted tree nodes,
    /// which violates the `common_len` monotonicity invariant and produces
    /// matches whose back-reference bytes differ from the forward bytes — i.e.
    /// silent roundtrip corruption (issue #5).
    ///
    /// `unsort_limit = max(bt_low, window_low)`: below it, entries are out of the
    /// tree window and are never treated as unsorted.
    fn sort_unsorted_chain(
        &mut self,
        src: &[u8],
        head: usize,
        search_depth: usize,
        window_low: usize,
        bt_low: usize,
    ) {
        let unsort_limit = bt_low.max(window_low);
        let mut match_index = head;
        // `nbCandidates` in C: starts at the search budget, decremented while
        // walking the unsorted chain, then re-incremented and used as the
        // per-entry compare budget when sorting (so later entries — already
        // partly sorted — get a larger budget).
        let mut n_candidates = search_depth;
        let mut previous_candidate: u32 = 0;

        // Reach the end of the unsorted candidate list, reversing the chain via
        // the `larger` (unsortedMark) slots so we can walk back up and sort.
        while match_index > unsort_limit
            && n_candidates > 1
            && self.tree[self.children_idx(match_index as u32).1] == DUBT_UNSORTED_MARK
        {
            let (smaller_idx, larger_idx) = self.children_idx(match_index as u32);
            // unsortedMark becomes a reversed chain back to the previous entry.
            self.tree[larger_idx] = previous_candidate;
            previous_candidate = match_index as u32;
            match_index = self.tree[smaller_idx] as usize;
            n_candidates -= 1;
        }

        // Nullify the last candidate if it's still unsorted (C simplification:
        // detrimental to ratio, beneficial for speed — and keeps the tree sound).
        if match_index > unsort_limit {
            let (smaller_idx, larger_idx) = self.children_idx(match_index as u32);
            if self.tree[larger_idx] == DUBT_UNSORTED_MARK {
                self.tree[smaller_idx] = 0;
                self.tree[larger_idx] = 0;
            }
        }

        // Batch-sort the stacked candidates (the reversed chain) into the tree.
        let mut to_sort = previous_candidate;
        while to_sort != 0 {
            let (_smaller_idx, larger_idx) = self.children_idx(to_sort);
            let next = self.tree[larger_idx];
            self.insert_dubt1(src, to_sort as usize, n_candidates, window_low, bt_low);
            to_sort = next;
            n_candidates += 1;
        }
    }

    /// Chain-link `pos`: update the hash head and store the previous head as
    /// an unsorted chain entry — O(1). This is the inner step of C zstd's
    /// `ZSTD_updateDUBT`; the entry gets sorted into the tree lazily by
    /// [`BinaryTree::sort_unsorted_chain`] when a search reaches it.
    ///
    /// Does NOT advance `next_to_update` — callers guard with
    /// `pos >= next_to_update` so each position is linked exactly once.
    #[inline]
    fn chain_insert(&mut self, src: &[u8], pos: usize, min_match: usize) {
        if pos + 8 > src.len() {
            return;
        }
        let h = hash_ptr(&src[pos..], self.hash_log, min_match as u32);
        let match_index = self.hash_table[h];
        let (smaller_idx, larger_idx) = self.children_idx(pos as u32);
        self.hash_table[h] = pos as u32;
        self.tree[smaller_idx] = match_index;
        self.tree[larger_idx] = DUBT_UNSORTED_MARK;
    }

    /// Update the tree: chain-link positions from `next_to_update` up to
    /// (not including) `target`. This is C zstd's `ZSTD_updateDUBT` — O(1)
    /// per position, not a sorted insertion.
    pub fn update_tree(&mut self, src: &[u8], target: usize, min_match: usize) {
        while self.next_to_update < target {
            if self.next_to_update + 8 > src.len() {
                self.next_to_update = target;
                break;
            }
            self.chain_insert(src, self.next_to_update, min_match);
            self.next_to_update += 1;
        }
    }

    /// Insert `pos` into the tree and simultaneously search for the best match.
    ///
    /// CRITICAL FIX: After the search, sets `next_to_update = match_end_idx - 8`
    /// to skip repetitive patterns, matching C zstd's `ZSTD_DUBT_findBestMatch`.
    pub fn insert_and_find(
        &mut self,
        src: &[u8],
        pos: usize,
        min_match: usize,
        search_depth: usize,
        window_low: usize,
    ) -> Option<MatchCandidate> {
        if pos + 8 > src.len() {
            return None;
        }

        let h = hash_ptr(&src[pos..], self.hash_log, min_match as u32);
        let match_index = self.hash_table[h] as usize;

        let bt_low = pos.saturating_sub(self.bt_mask as usize);

        // Sort any unsorted candidates (e.g. dict-prefix nodes seeded by
        // `prefill_binary_tree`) into the tree before traversing it as sorted.
        // Must run while the hash chain still starts at `match_index`, i.e.
        // before overwriting the hash head with `pos`.
        self.sort_unsorted_chain(src, match_index, search_depth, window_low, bt_low);

        self.hash_table[h] = pos as u32;

        let (smaller_idx, larger_idx) = self.children_idx(pos as u32);
        let mut smaller_slot = smaller_idx;
        let mut larger_slot = larger_idx;

        let mut common_len_smaller: usize = 0;
        let mut common_len_larger: usize = 0;

        let mut best: Option<MatchCandidate> = None;
        let mut candidate = match_index;
        let mut depth = search_depth;

        // Track the furthest match end position (for nextToUpdate skip)
        let mut match_end_idx: usize = pos + 8 + 1;

        while depth > 0 && candidate > window_low && candidate < pos {
            let match_len_min = common_len_smaller.min(common_len_larger);

            let remaining_a = &src[pos + match_len_min..];
            let remaining_b = if candidate + match_len_min < src.len() {
                &src[candidate + match_len_min..]
            } else {
                &[]
            };
            let extra = count_match(remaining_a, remaining_b);
            let match_len = match_len_min + extra;

            if match_len >= min_match {
                // Track match_end_idx for the nextToUpdate skip
                if match_len > match_end_idx.wrapping_sub(candidate) {
                    match_end_idx = candidate + match_len;
                }

                let dist = pos - candidate;
                let cand = MatchCandidate {
                    off_base: dist as u32 + 3,
                    match_len: match_len as u32,
                };
                if best.is_none_or(|b| {
                    cand.match_len > b.match_len
                        || (cand.match_len == b.match_len && cand.gain() > b.gain())
                }) {
                    best = Some(cand);
                }
            }

            if pos + match_len >= src.len() || candidate + match_len >= src.len() {
                self.tree[smaller_slot] = 0;
                self.tree[larger_slot] = 0;
                // CRITICAL: Skip repetitive patterns
                self.next_to_update = match_end_idx.saturating_sub(8);
                return best;
            }

            let (child_smaller_idx, child_larger_idx) = self.children_idx(candidate as u32);

            if src[candidate + match_len] < src[pos + match_len] {
                self.tree[smaller_slot] = candidate as u32;
                common_len_smaller = match_len;
                if candidate <= bt_low {
                    self.tree[smaller_slot] = 0;
                    break;
                }
                smaller_slot = child_larger_idx;
                candidate = self.tree[child_larger_idx] as usize;
            } else {
                self.tree[larger_slot] = candidate as u32;
                common_len_larger = match_len;
                if candidate <= bt_low {
                    self.tree[larger_slot] = 0;
                    break;
                }
                larger_slot = child_smaller_idx;
                candidate = self.tree[child_smaller_idx] as usize;
            }

            depth -= 1;
        }

        self.tree[smaller_slot] = 0;
        self.tree[larger_slot] = 0;

        // CRITICAL: Skip repetitive patterns (C zstd line 381)
        // ms->nextToUpdate = matchEndIdx - 8;
        self.next_to_update = match_end_idx.saturating_sub(8);

        best
    }

    /// Insert `pos` into the tree and return ALL matches found, sorted by
    /// increasing length. Used by the optimal parser.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_and_find_all(
        &mut self,
        src: &[u8],
        pos: usize,
        min_match: usize,
        best_length_in: usize,
        search_depth: usize,
        window_low: usize,
        matches_out: &mut Vec<MatchFound>,
    ) {
        matches_out.clear();

        if pos + 8 > src.len() {
            return;
        }

        let h = hash_ptr(&src[pos..], self.hash_log, min_match as u32);
        let match_index = self.hash_table[h] as usize;
        let bt_low = pos.saturating_sub(self.bt_mask as usize);

        // Sort any unsorted chain entries (from `update_tree` / `prefill_binary_tree`)
        // before traversing the tree as a sorted BST; must run before overwriting
        // `self.hash_table[h]` with `pos`.
        self.sort_unsorted_chain(src, match_index, search_depth, window_low, bt_low);

        self.hash_table[h] = pos as u32;

        let (smaller_idx, larger_idx) = self.children_idx(pos as u32);
        let mut smaller_slot = smaller_idx;
        let mut larger_slot = larger_idx;

        let mut common_len_smaller: usize = 0;
        let mut common_len_larger: usize = 0;

        let mut best_length: usize = best_length_in;
        let mut candidate = match_index;
        let mut depth = search_depth;

        /// Maximum positions the optimal parser considers in one forward pass.
        const ZSTD_OPT_NUM: usize = 1 << 12;

        while depth > 0 && candidate > window_low && candidate < pos {
            let match_len_min = common_len_smaller.min(common_len_larger);

            let remaining_a = &src[pos + match_len_min..];
            let remaining_b = if candidate + match_len_min < src.len() {
                &src[candidate + match_len_min..]
            } else {
                &[]
            };
            let extra = count_match(remaining_a, remaining_b);
            let match_len = match_len_min + extra;

            if match_len > best_length {
                best_length = match_len;
                let dist = pos - candidate;
                matches_out.push(MatchFound {
                    off_base: dist as u32 + 3,
                    len: match_len as u32,
                });

                if match_len > ZSTD_OPT_NUM
                    || pos + match_len >= src.len()
                    || candidate + match_len >= src.len()
                {
                    self.tree[smaller_slot] = 0;
                    self.tree[larger_slot] = 0;
                    return;
                }
            }

            if pos + match_len >= src.len() || candidate + match_len >= src.len() {
                self.tree[smaller_slot] = 0;
                self.tree[larger_slot] = 0;
                return;
            }

            let (child_smaller_idx, child_larger_idx) = self.children_idx(candidate as u32);

            if src[candidate + match_len] < src[pos + match_len] {
                self.tree[smaller_slot] = candidate as u32;
                common_len_smaller = match_len;
                if candidate <= bt_low {
                    self.tree[smaller_slot] = 0;
                    break;
                }
                smaller_slot = child_larger_idx;
                candidate = self.tree[child_larger_idx] as usize;
            } else {
                self.tree[larger_slot] = candidate as u32;
                common_len_larger = match_len;
                if candidate <= bt_low {
                    self.tree[larger_slot] = 0;
                    break;
                }
                larger_slot = child_smaller_idx;
                candidate = self.tree[child_smaller_idx] as usize;
            }

            depth -= 1;
        }

        self.tree[smaller_slot] = 0;
        self.tree[larger_slot] = 0;
    }

    /// Subtract `drop` from every stored position and from `next_to_update`,
    /// keeping `DUBT_UNSORTED_MARK` sentinels intact.
    ///
    /// The caller guarantees `drop` is a multiple of `bt_mask + 1`, which
    /// preserves every node's `children_idx` slot — the DUBT stays correctly
    /// sorted. This mirrors C zstd's `ZSTD_reduceIndex` overflow correction.
    pub fn reduce(&mut self, drop: usize) {
        let drop32 = drop.min(u32::MAX as usize) as u32;
        for e in self.hash_table.iter_mut() {
            *e = e.saturating_sub(drop32);
        }
        for e in self.tree.iter_mut() {
            if *e != DUBT_UNSORTED_MARK {
                *e = e.saturating_sub(drop32);
            }
        }
        self.next_to_update = self.next_to_update.saturating_sub(drop);
    }
}

/// Search the binary tree for the best match at `pos`, including repcode checks.
///
/// CRITICAL: Uses `bt.update_tree()` before searching to catch up any deferred
/// positions, then calls `insert_and_find` which sets `next_to_update` to skip
/// repetitive patterns.
fn search_binary_tree(
    src: &[u8],
    pos: usize,
    bt: &mut BinaryTree,
    rep: &RepCodes,
    params: &CompressionParams,
    lit_len: u32,
) -> Option<MatchCandidate> {
    let min_match = params.min_match.max(4) as usize;
    let search_depth = params.search_depth();
    let window_size = params.window_size();
    let window_low = pos.saturating_sub(window_size);

    // CRITICAL: If we're in a skipped area (pos < next_to_update), return nothing.
    // This matches C zstd line 402: "if (ip < ms->window.base + ms->nextToUpdate) return 0;"
    if pos < bt.next_to_update {
        return None;
    }

    // Update tree: insert deferred positions from next_to_update to pos.
    bt.update_tree(src, pos, min_match);

    // Check repcodes first (they're free to encode)
    let mut best =
        super::match_state::try_repcodes(src, pos, rep, min_match as u32, lit_len, window_size);

    // Search the binary tree
    if let Some(bt_match) = bt.insert_and_find(src, pos, min_match, search_depth, window_low) {
        if best.is_none_or(|b| {
            bt_match.match_len > b.match_len
                || (bt_match.match_len == b.match_len && bt_match.gain() > b.gain())
        }) {
            best = Some(bt_match);
        }
    }

    best
}

/// Insert a position into the binary tree without searching.
#[inline]
fn insert_binary_tree(src: &[u8], pos: usize, bt: &mut BinaryTree, params: &CompressionParams) {
    let min_match = params.min_match.max(4) as usize;
    bt.chain_insert(src, pos, min_match);
}

// ---------------------------------------------------------------------------
// BtLazy2 strategy
// ---------------------------------------------------------------------------

/// BtLazy2: Binary tree match finder + lazy2 evaluation.
pub fn compress_btlazy2(src: &[u8], params: &CompressionParams) -> CompressedBlock {
    let mut bt = BinaryTree::new(params.hash_log, params.chain_log);
    let mut rep = RepCodes::new();
    let mut sequences: Vec<SequenceOut> = Vec::new();
    let mut literals: Vec<u8> = Vec::new();

    let mut anchor: usize = 0;
    let mut pos: usize = 0;
    let end = src.len().saturating_sub(8);

    while pos < end {
        let lit_len = (pos - anchor) as u32;
        let match0 = search_binary_tree(src, pos, &mut bt, &rep, params, lit_len);

        let match0 = match match0 {
            Some(m) => m,
            None => {
                pos += 1;
                continue;
            }
        };

        // Lazy evaluation: check pos+1
        let mut best_pos = pos;
        let mut best_match = match0;

        if pos + 1 < end {
            let lit_len1 = (pos + 1 - anchor) as u32;
            let match1 = search_binary_tree(src, pos + 1, &mut bt, &rep, params, lit_len1);

            if let Some(m1) = match1 {
                if best_match.is_better_lazy(&m1) {
                    best_pos = pos + 1;
                    best_match = m1;

                    // Lazy2: also check pos+2
                    if pos + 2 < end {
                        let lit_len2 = (pos + 2 - anchor) as u32;
                        let match2 =
                            search_binary_tree(src, pos + 2, &mut bt, &rep, params, lit_len2);
                        if let Some(m2) = match2 {
                            if best_match.is_better_lazy(&m2) {
                                best_pos = pos + 2;
                                best_match = m2;
                            }
                        }
                    }
                }
            }
        }

        // Emit the best match
        let lit_len_out = (best_pos - anchor) as u32;
        literals.extend_from_slice(&src[anchor..best_pos]);
        let seq = SequenceOut {
            off_base: best_match.off_base,
            lit_len: lit_len_out,
            match_len: best_match.match_len,
        };
        rep.update(seq.off_base, lit_len_out);
        sequences.push(seq);

        let match_end = best_pos + best_match.match_len as usize;
        // Insert skipped + match-interior positions.
        // search_binary_tree already used update_tree + insert_and_find for
        // the positions it searched, and set next_to_update to skip ahead.
        // We only need to insert positions not yet in the tree.
        for p in (pos + 1)..match_end.min(end) {
            // Only insert if not already handled by search_binary_tree
            if p >= bt.next_to_update {
                insert_binary_tree(src, p, &mut bt, params);
            }
        }
        bt.next_to_update = bt.next_to_update.max(match_end);
        pos = match_end;
        anchor = pos;
    }

    build_block(src, sequences, literals, anchor)
}

pub fn compress_btlazy2_dict(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let mut bt = BinaryTree::new(params.hash_log, params.chain_log);
    prefill_binary_tree(&mut bt, combined, dict_len, params);
    compress_btlazy2_dict_ext(combined, dict_len, params, initial_rep, &mut bt)
}

/// `compress_btlazy2_dict` over a caller-owned [`BinaryTree`].
///
/// The tree must have been built against the same contiguous `combined`
/// index space. It is *not* cleared: when `combined` is the caller's
/// persistent history buffer, dict-region positions are already inserted and
/// `next_to_update` carries over, so blocks cost O(block) instead of
/// O(window) apiece.
#[inline(never)]
pub fn compress_btlazy2_dict_ext(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    initial_rep: &[u32; 3],
    bt: &mut BinaryTree,
) -> CompressedBlock {
    let mut rep = RepCodes { rep: *initial_rep };
    let mut sequences: Vec<SequenceOut> = Vec::new();
    let mut literals: Vec<u8> = Vec::new();
    let mut anchor = dict_len;
    let mut pos = dict_len;
    let end = combined.len().saturating_sub(8);

    while pos < end {
        let ll = (pos - anchor) as u32;
        let m0 = match search_binary_tree(combined, pos, bt, &rep, params, ll) {
            Some(m) => m,
            None => {
                pos += 1;
                continue;
            }
        };
        let mut best_pos = pos;
        let mut best_match = m0;
        if pos + 1 < end {
            let ll1 = (pos + 1 - anchor) as u32;
            if let Some(m1) = search_binary_tree(combined, pos + 1, bt, &rep, params, ll1) {
                if best_match.is_better_lazy(&m1) {
                    best_pos = pos + 1;
                    best_match = m1;
                    if pos + 2 < end {
                        let ll2 = (pos + 2 - anchor) as u32;
                        if let Some(m2) =
                            search_binary_tree(combined, pos + 2, bt, &rep, params, ll2)
                        {
                            if best_match.is_better_lazy(&m2) {
                                best_pos = pos + 2;
                                best_match = m2;
                            }
                        }
                    }
                }
            }
        }
        let llo = (best_pos - anchor) as u32;
        literals.extend_from_slice(&combined[anchor..best_pos]);
        let seq = SequenceOut {
            off_base: best_match.off_base,
            lit_len: llo,
            match_len: best_match.match_len,
        };
        rep.update(seq.off_base, llo);
        sequences.push(seq);
        let me = best_pos + best_match.match_len as usize;
        for p in (pos + 1)..me.min(end) {
            if p >= bt.next_to_update {
                insert_binary_tree(combined, p, bt, params);
            }
        }
        bt.next_to_update = bt.next_to_update.max(me);
        pos = me;
        anchor = pos;
    }
    build_block_dict(combined, dict_len, sequences, literals, anchor)
}

// ---------------------------------------------------------------------------
// Standalone wrappers
// ---------------------------------------------------------------------------

pub fn compress_greedy(src: &[u8], params: &CompressionParams) -> CompressedBlock {
    let mut htable = vec![0u32; 1 << params.hash_log];
    let mut chain = vec![0u32; 1 << params.chain_log];
    compress_greedy_ext(src, params, &mut htable, &mut chain, &[1, 4, 8])
}

pub fn compress_lazy(src: &[u8], params: &CompressionParams) -> CompressedBlock {
    let mut htable = vec![0u32; 1 << params.hash_log];
    let mut chain = vec![0u32; 1 << params.chain_log];
    compress_lazy_ext(src, params, &mut htable, &mut chain, &[1, 4, 8])
}

pub fn compress_lazy2(src: &[u8], params: &CompressionParams) -> CompressedBlock {
    let mut htable = vec![0u32; 1 << params.hash_log];
    let mut chain = vec![0u32; 1 << params.chain_log];
    compress_lazy2_ext(src, params, &mut htable, &mut chain, &[1, 4, 8])
}

pub fn compress_greedy_dict(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let mut htable = vec![0u32; 1 << params.hash_log];
    let mut chain = vec![0u32; 1 << params.chain_log];
    prefill_hash_chain_ext(
        &mut htable,
        &mut chain,
        params.hash_log,
        combined,
        dict_len,
        1,
        params,
    );
    compress_greedy_dict_ext(
        combined,
        dict_len,
        1,
        params,
        &mut htable,
        &mut chain,
        initial_rep,
    )
}

pub fn compress_lazy_dict(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let mut htable = vec![0u32; 1 << params.hash_log];
    let mut chain = vec![0u32; 1 << params.chain_log];
    prefill_hash_chain_ext(
        &mut htable,
        &mut chain,
        params.hash_log,
        combined,
        dict_len,
        1,
        params,
    );
    compress_lazy_dict_ext(
        combined,
        dict_len,
        1,
        params,
        &mut htable,
        &mut chain,
        initial_rep,
    )
}

pub fn compress_lazy2_dict(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let mut htable = vec![0u32; 1 << params.hash_log];
    let mut chain = vec![0u32; 1 << params.chain_log];
    prefill_hash_chain_ext(
        &mut htable,
        &mut chain,
        params.hash_log,
        combined,
        dict_len,
        1,
        params,
    );
    compress_lazy2_dict_ext(
        combined,
        dict_len,
        1,
        params,
        &mut htable,
        &mut chain,
        initial_rep,
    )
}

/// Prefill the binary tree's HASH TABLE with dict positions.
///
/// Unlike the old approach that did full tree insertions for every dict position
/// (O(n * search_depth)), this only updates the hash table, matching C zstd's
/// `ZSTD_updateDUBT` which chains unsorted entries. The actual tree insertion
/// happens lazily during `update_tree` / `insert_and_find`.
///
/// This is critical for performance: a 2MB window with full tree prefill was
/// O(n^2), causing hangs on 1MB repetitive data at L15/L19.
pub fn prefill_binary_tree(
    bt: &mut BinaryTree,
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
) {
    if dict_len < 8 {
        bt.next_to_update = dict_len;
        return;
    }
    let min_match = params.min_match.max(4);
    let end = dict_len.saturating_sub(7);

    // Only prefill the hash table (like C zstd's ZSTD_updateDUBT).
    // Each position's hash points to the previous position with the same hash,
    // stored as an unsorted chain via the tree's smaller_child slot.
    for pos in 0..end {
        if pos + 8 <= combined.len() {
            let h = hash_ptr(&combined[pos..], bt.hash_log, min_match);
            let match_index = bt.hash_table[h];
            let (smaller_idx, larger_idx) = bt.children_idx(pos as u32);
            bt.hash_table[h] = pos as u32;
            // Store previous entry as unsorted chain
            bt.tree[smaller_idx] = match_index;
            // Mark as unsorted using sentinel that never collides with real positions.
            bt.tree[larger_idx] = DUBT_UNSORTED_MARK;
        }
    }
    // Set next_to_update to dict_len so the search knows dict positions
    // are in the hash table but may need sorting during the actual search.
    // The update_tree call in search_binary_tree will handle positions
    // from dict_len onward.
    bt.next_to_update = dict_len;
}
