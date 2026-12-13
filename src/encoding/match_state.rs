//! Shared state and types for all zstd match-finding strategies.
//!
//! This module corresponds to the shared types from `zstd_compress_internal.h`
//! in the C reference implementation. It contains:
//!
//! - [`MatchState`]: persistent cross-block state (window, rep offsets, tables)
//! - [`RepCodes`]: offset repeat-code state machine
//! - [`CompressedBlock`]: output of a compression pass (literals + sequences)
//! - [`SequenceOut`]: a single match sequence
//! - [`MatchCandidate`]: internal match candidate during search

use alloc::vec;
use alloc::vec::Vec;

use super::compress_params::{CompressionParams, Strategy};
use super::hash::{count_match, hash_ptr};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// A single output sequence from the match finder.
///
/// Uses the same offset encoding as `crate::blocks::sequence_section::Sequence`:
/// - `off_base` 1-3: repcode match (repeat offset 0, 1, 2)
/// - `off_base` >= 4: real offset, where the actual byte offset = `off_base - 3`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceOut {
    /// Encoded offset (1-3 = repcodes, >=4 = real offset + 3).
    pub off_base: u32,
    /// Number of literal bytes preceding this match.
    pub lit_len: u32,
    /// Length of the match in bytes (minimum 3).
    pub match_len: u32,
}

/// Result of `compress_block_zstd`: the sequences and literal bytes for one block.
#[derive(Debug, Clone)]
pub struct CompressedBlock {
    /// The literal bytes, in order. The sum of all `lit_len` fields plus any
    /// trailing literals equals `literals.len()`.
    pub literals: Vec<u8>,
    /// The match sequences in forward order.
    pub sequences: Vec<SequenceOut>,
}

// ---------------------------------------------------------------------------
// RepCodes
// ---------------------------------------------------------------------------

/// Offset repeat-code state, tracking the three most recent offsets.
///
/// Initialized to `[1, 4, 8]` per the zstd spec (these are the actual byte
/// offsets, not the off_base encoding).
#[derive(Debug, Clone)]
pub struct RepCodes {
    pub rep: [u32; 3],
}

impl RepCodes {
    /// Create a fresh repcode state with the zstd default initial offsets.
    pub fn new() -> Self {
        Self { rep: [1, 4, 8] }
    }

    /// Update repcodes after encoding a sequence with the given `off_base`.
    ///
    /// - `off_base` 1: `rep[0]` used, no rotation needed.
    /// - `off_base` 2: swap `rep[0]` and `rep[1]`.
    /// - `off_base` 3: rotate `rep[2]` to front.
    /// - `off_base >= 4`: push real offset, shift others down.
    #[inline]
    pub fn update(&mut self, off_base: u32, lit_len: u32) {
        if off_base >= 4 {
            // Real offset: push onto stack
            let real_offset = off_base - 3;
            self.rep[2] = self.rep[1];
            self.rep[1] = self.rep[0];
            self.rep[0] = real_offset;
        } else if off_base == 3 {
            if lit_len == 0 {
                // When ll==0, off_base 3 means rep[0]-1
                let new_off = self.rep[0].wrapping_sub(1);
                self.rep[2] = self.rep[1];
                self.rep[1] = self.rep[0];
                self.rep[0] = new_off;
            } else {
                let tmp = self.rep[2];
                self.rep[2] = self.rep[1];
                self.rep[1] = self.rep[0];
                self.rep[0] = tmp;
            }
        } else if off_base == 2 {
            if lit_len == 0 {
                // When ll==0, off_base 2 means rep[2]
                let tmp = self.rep[2];
                self.rep[2] = self.rep[1];
                self.rep[1] = self.rep[0];
                self.rep[0] = tmp;
            } else {
                self.rep.swap(0, 1);
            }
        }
        // off_base == 1: rep[0] stays as is (or rep[1] when ll==0)
        else if lit_len == 0 {
            // off_base 1 with ll==0 means rep[1]
            self.rep.swap(0, 1);
        }
    }

    /// Get the actual byte offset for a given repcode index (0, 1, 2)
    /// considering whether literal length is zero (which shifts semantics).
    #[inline]
    pub fn get_offset(&self, rep_idx: usize, lit_len: u32) -> u32 {
        if lit_len == 0 {
            match rep_idx {
                0 => self.rep[1],
                1 => self.rep[2],
                2 => self.rep[0].wrapping_sub(1),
                _ => 0,
            }
        } else {
            self.rep[rep_idx]
        }
    }

    /// Get the off_base value for a given repcode index.
    #[inline]
    pub fn off_base_for_rep(rep_idx: usize) -> u32 {
        (rep_idx as u32) + 1
    }
}

impl Default for RepCodes {
    fn default() -> Self {
        Self::new()
    }
}

/// Restore the final `[rep1, rep2, rep3]` after a Fast/DFast/RowHash block that
/// hoisted out-of-range `rep_offset1`/`rep_offset2` to `0` (`saved1`/`saved2`).
///
/// In the common case (`saved1 == 0 && saved2 == 0`, or all three final slots
/// are non-zero after >= 2-3 new matches), returns `[r1, r2, r3]` in O(1).
/// Only when hoisting occurred *and* a hoisted `0` slot is still live at block
/// end (0-2 new matches in the entire block) does it replay `RepCodes` over
/// `sequences`, guaranteeing exact agreement with RFC 8878 even for arbitrary
/// dictionary `initial_rep` values and immediate-repcode swaps.
#[inline]
pub(crate) fn restore_hoisted_rep(
    initial_rep: &[u32; 3],
    sequences: &[SequenceOut],
    r1: usize,
    r2: usize,
    r3: usize,
    saved1: usize,
    saved2: usize,
) -> [u32; 3] {
    if (saved1 == 0 && saved2 == 0) || (r1 != 0 && r2 != 0 && r3 != 0) {
        return [r1 as u32, r2 as u32, r3 as u32];
    }
    let mut rep = RepCodes { rep: *initial_rep };
    for seq in sequences {
        rep.update(seq.off_base, seq.lit_len);
    }
    rep.rep
}

#[cfg(debug_assertions)]
#[inline]
fn debug_verify_rep(initial_rep: &[u32; 3], sequences: &[SequenceOut], actual: &[u32; 3]) {
    let mut expected = RepCodes { rep: *initial_rep };
    for seq in sequences {
        expected.update(seq.off_base, seq.lit_len);
    }
    debug_assert_eq!(
        *actual,
        expected.rep,
        "match finder rep_offsets diverged from sequence replay (initial={initial_rep:?}, n_seqs={})",
        sequences.len(),
    );
}

// ---------------------------------------------------------------------------
// MatchCandidate
// ---------------------------------------------------------------------------

/// A match found by the binary tree, used by the optimal parser.
/// Matches are returned sorted by increasing length (each has a distinct offset).
#[derive(Debug, Clone, Copy)]
pub struct MatchFound {
    /// Encoded off_base (>=4 for real offsets).
    pub off_base: u32,
    /// Match length in bytes.
    pub len: u32,
}

/// Internal representation of a match candidate during search.
#[derive(Debug, Clone, Copy)]
pub struct MatchCandidate {
    /// Encoded off_base (1-3 for repcodes, >=4 for real offset + 3).
    pub off_base: u32,
    /// Match length in bytes.
    pub match_len: u32,
}

impl MatchCandidate {
    #[inline]
    pub fn gain(&self) -> i64 {
        // Heuristic from zstd: longer matches are better, closer offsets are better.
        // gain = match_len * 4 - log2(offset)
        let offset_cost = if self.off_base < 4 {
            // Repcode: very cheap
            1i64
        } else {
            let real_offset = self.off_base - 3;
            if real_offset == 0 {
                1
            } else {
                real_offset.ilog2() as i64 + 1
            }
        };
        (self.match_len as i64) * 4 - offset_cost
    }

    /// Returns true if `other` is a better match than `self` when found one
    /// position later (lazy evaluation). The +1 position costs one literal.
    #[inline]
    pub fn is_better_lazy(&self, other: &MatchCandidate) -> bool {
        // The new match at pos+1 needs to compensate for the literal we emit.
        // Standard heuristic: other is better if its gain exceeds ours + threshold.
        other.gain() > self.gain() + 4
    }
}

// ---------------------------------------------------------------------------
// Repcode checking helper
// ---------------------------------------------------------------------------

/// Try to find a repcode match at position `pos` in `src`.
/// Returns the best repcode match (longest) with offset `<= window_size`, or None.
#[inline]
pub fn try_repcodes(
    src: &[u8],
    pos: usize,
    rep: &RepCodes,
    min_match: u32,
    lit_len: u32,
    window_size: usize,
) -> Option<MatchCandidate> {
    let remaining = src.len() - pos;
    if remaining < min_match as usize {
        return None;
    }

    let mut best: Option<MatchCandidate> = None;
    let check4 = min_match >= 4 && remaining >= 4;
    let target4 = if check4 {
        u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap())
    } else {
        0
    };

    for rep_idx in 0..3 {
        let offset = rep.get_offset(rep_idx, lit_len);
        if offset == 0 || (offset as usize) > pos || (offset as usize) > window_size {
            continue;
        }
        let ref_pos = pos - offset as usize;

        if check4 {
            let cand4 = u32::from_le_bytes(src[ref_pos..ref_pos + 4].try_into().unwrap());
            if cand4 != target4 {
                continue;
            }
        }

        // Check if at least min_match bytes match
        let ml = if check4 {
            4 + count_match(&src[pos + 4..], &src[ref_pos + 4..])
        } else {
            count_match(&src[pos..], &src[ref_pos..])
        };
        if ml >= min_match as usize {
            let candidate = MatchCandidate {
                off_base: RepCodes::off_base_for_rep(rep_idx),
                match_len: ml as u32,
            };
            if best.is_none_or(|b| candidate.match_len > b.match_len) {
                best = Some(candidate);
            }
        }
    }

    best
}

// ---------------------------------------------------------------------------
// Emit helpers
// ---------------------------------------------------------------------------

/// Finalize the block: collect trailing literals and build CompressedBlock.
pub fn build_block(
    src: &[u8],
    sequences: Vec<SequenceOut>,
    literals: Vec<u8>,
    anchor: usize,
) -> CompressedBlock {
    let mut lits = literals;
    // Append any trailing literals after the last match
    if anchor < src.len() {
        lits.extend_from_slice(&src[anchor..]);
    }
    CompressedBlock {
        literals: lits,
        sequences,
    }
}

/// Build block for dict-mode: trailing literals from anchor to end of combined buffer.
pub fn build_block_dict(
    combined: &[u8],
    _dict_len: usize,
    sequences: Vec<SequenceOut>,
    literals: Vec<u8>,
    anchor: usize,
) -> CompressedBlock {
    let mut lits = literals;
    if anchor < combined.len() {
        lits.extend_from_slice(&combined[anchor..]);
    }
    CompressedBlock {
        literals: lits,
        sequences,
    }
}

/// Emit a match sequence: append literals, push the sequence, update repcodes.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn emit_match_fast(
    src: &[u8],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
    rep: &mut RepCodes,
    anchor: usize,
    pos: usize,
    off_base: u32,
    match_len: u32,
) {
    literals.extend_from_slice(&src[anchor..pos]);
    let lit_len = (pos - anchor) as u32;
    let seq = SequenceOut {
        off_base,
        lit_len,
        match_len,
    };
    rep.update(seq.off_base, lit_len);
    sequences.push(seq);
}

// ---------------------------------------------------------------------------
// Hash helpers
// ---------------------------------------------------------------------------

/// Prefill a raw hash table slice with dict positions using epoch base `buf_base` (`>= 1`).
pub fn prefill_hash_table_ext(
    table: &mut [u32],
    hash_log: u32,
    combined: &[u8],
    dict_len: usize,
    buf_base: u32,
    min_match: u32,
) {
    if dict_len < 8 {
        return;
    }
    let end = dict_len.saturating_sub(7);
    for pos in 0..end {
        let h = hash_ptr(&combined[pos..], hash_log, min_match);
        table[h] = buf_base + pos as u32;
    }
}

// ---------------------------------------------------------------------------
// Hash + Chain table helpers
// ---------------------------------------------------------------------------

/// Prefill raw hash + chain table slices with dict positions using epoch base `buf_base` (`>= 1`).
pub fn prefill_hash_chain_ext(
    htable: &mut [u32],
    chain: &mut [u32],
    hash_log: u32,
    combined: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
) {
    if dict_len < 8 {
        return;
    }
    let chain_mask = (chain.len() as u32).wrapping_sub(1);
    let end = dict_len.saturating_sub(7);
    for pos in 0..end {
        let vpos = buf_base + pos as u32;
        let h = hash_ptr(&combined[pos..], hash_log, params.min_match);
        let prev = htable[h];
        htable[h] = vpos;
        chain[(vpos & chain_mask) as usize] = prev;
    }
}

/// Search hash chain using raw table slices and epoch base `buf_base` (`>= 1`).
/// Returns best match at `pos`.
///
/// CRITICAL: This now implements the C zstd `nextToUpdate` concept.
/// The `next_to_update` parameter tracks where we stopped inserting.
/// Before searching, we catch up by inserting all deferred positions
/// from `next_to_update` to `pos`. When `lazy_skipping` is true, we
/// only insert one position (the current one) instead of catching up fully.
#[allow(clippy::too_many_arguments)]
pub fn search_hash_chain_ext(
    src: &[u8],
    pos: usize,
    buf_base: u32,
    htable: &mut [u32],
    chain: &mut [u32],
    rep: &RepCodes,
    params: &CompressionParams,
    lit_len: u32,
    next_to_update: &mut usize,
    lazy_skipping: bool,
) -> Option<MatchCandidate> {
    let min_match = params.min_match.max(4) as usize;
    let search_depth = params.search_depth();
    let window_size = params.window_size();
    let ht_mask = htable.len() - 1;
    let chain_mask = (chain.len() as u32).wrapping_sub(1);

    if pos + 8 > src.len() {
        return None;
    }

    // First check repcodes
    let mut best = try_repcodes(src, pos, rep, min_match as u32, lit_len, window_size);

    // Catch up: insert positions from next_to_update to pos
    let mut idx = *next_to_update;
    while idx < pos {
        if idx + 8 <= src.len() {
            let vpos = buf_base + idx as u32;
            let h = hash_ptr(&src[idx..], params.hash_log, params.min_match) & ht_mask;
            let prev = htable[h];
            htable[h] = vpos;
            chain[(vpos & chain_mask) as usize] = prev;
        }
        idx += 1;
        // When lazy skipping, only insert one position then jump to target
        if lazy_skipping {
            break;
        }
    }

    // Hash lookup at current position
    let cur_vpos = buf_base + pos as u32;
    let h = hash_ptr(&src[pos..], params.hash_log, params.min_match) & ht_mask;
    let mut cand_v = htable[h];

    // Insert current position into hash table + chain
    htable[h] = cur_vpos;
    chain[(cur_vpos & chain_mask) as usize] = cand_v;

    // Update next_to_update past current position
    *next_to_update = pos + 1;

    let max_dist = pos.min(window_size) as u32;
    let chain_floor = cur_vpos.saturating_sub(chain.len() as u32);
    let target4 = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap());
    let src_len = src.len();

    if let Some(b) = best {
        if b.match_len >= 128 {
            return best;
        }
    }

    let mut depth = search_depth;
    while depth > 0 {
        let dist = cur_vpos.wrapping_sub(cand_v);
        if dist.wrapping_sub(1) >= max_dist {
            break;
        }
        let candidate_pos = pos - dist as usize;

        // Fast 4-byte tail pre-check when we already have a best match, then 4-byte head check.
        let mut quick_reject = false;
        if let Some(ref b) = best {
            let blen = b.match_len as usize;
            if pos + blen <= src_len {
                let tail_off = blen - 4;
                let t_cur =
                    u32::from_le_bytes(src[pos + tail_off..pos + tail_off + 4].try_into().unwrap());
                let t_cand = u32::from_le_bytes(
                    src[candidate_pos + tail_off..candidate_pos + tail_off + 4]
                        .try_into()
                        .unwrap(),
                );
                if t_cur != t_cand {
                    quick_reject = true;
                }
            } else {
                quick_reject = true;
            }
        }
        if !quick_reject {
            let cand4 =
                u32::from_le_bytes(src[candidate_pos..candidate_pos + 4].try_into().unwrap());
            if cand4 == target4 {
                let ml = 4 + count_match(&src[pos + 4..], &src[candidate_pos + 4..]);
                if ml >= min_match {
                    let cand = MatchCandidate {
                        off_base: dist + 3,
                        match_len: ml as u32,
                    };
                    if best.is_none_or(|b| {
                        cand.match_len > b.match_len
                            || (cand.match_len == b.match_len && cand.gain() > b.gain())
                    }) {
                        best = Some(cand);
                        if ml >= 128 {
                            break;
                        }
                    }
                }
            }
        }

        // Walk the chain
        let next_v = chain[(cand_v & chain_mask) as usize];
        if next_v >= cand_v || next_v < buf_base || next_v <= chain_floor {
            break;
        }
        cand_v = next_v;
        depth -= 1;
    }

    best
}

/// Insert position into hash + chain tables (raw slices) without searching.
#[inline]
pub fn insert_hash_chain_ext(
    src: &[u8],
    pos: usize,
    buf_base: u32,
    htable: &mut [u32],
    chain: &mut [u32],
    params: &CompressionParams,
) {
    if pos + 8 > src.len() {
        return;
    }
    let vpos = buf_base + pos as u32;
    let chain_mask = (chain.len() as u32).wrapping_sub(1);
    let h = hash_ptr(&src[pos..], params.hash_log, params.min_match);
    let prev = htable[h];
    htable[h] = vpos;
    chain[(vpos & chain_mask) as usize] = prev;
}

// ---------------------------------------------------------------------------
// MatchState — persistent state across blocks for cross-block matching
// ---------------------------------------------------------------------------

/// Upper bound on virtual table indices before a one-time full table clear resets
/// the epoch back to `1`. Well below `u32::MAX - MAX_WINDOW_SIZE` so unsigned
/// wrapping distance checks (`cur_vpos.wrapping_sub(entry).wrapping_sub(1) < max_dist`)
/// can never false-match entries from previous frames or higher indices.
const EPOCH_WRAP_LIMIT: u64 = 1u64 << 30;

/// Persistent match state that carries across blocks within a frame.
///
/// When compressing multi-block data, each block can reference matches in
/// previous blocks (up to `window_size` bytes back). Without `MatchState`,
/// each block starts fresh and cannot find cross-block matches, hurting
/// compression ratio.
///
/// # Usage
///
/// ```ignore
/// let params = params_for_level(3, None);
/// let mut state = MatchState::new(&params);
///
/// let block1 = state.compress_block(&data[..block_size], &params);
/// let block2 = state.compress_block(&data[block_size..], &params);
/// // block2 can find matches that reference data from block1
/// ```
pub struct MatchState {
    /// Maximum window size in bytes.
    window_size: usize,
    /// Repeat offsets carried over from the previous block.
    rep_offsets: [u32; 3],
    /// Reusable hash table storage (avoids per-block allocation).
    hash_table: Vec<u32>,
    /// Reusable secondary hash table (for DFast long table).
    hash_table2: Vec<u32>,
    /// Reusable chain table storage (for Greedy/Lazy/Lazy2).
    chain_table: Vec<u32>,
    /// Current hash_log the tables are sized for.
    table_hash_log: u32,
    /// Current hash_log for the secondary table.
    table_hash_log2: u32,
    /// Current chain_log the chain table is sized for.
    table_chain_log: u32,
    /// Whether the hash/chain tables contain valid entries from a previous block.
    tables_populated: bool,
    /// Virtual index corresponding to byte 0 of the active buffer (`>= 1`).
    /// Advancing `buf_base` past `high_water_mark` on frame reset invalidates
    /// all stale table entries in O(1) without zeroing multi-megabyte tables.
    buf_base: u32,
    /// Strict exclusive upper bound on all virtual indices ever written into
    /// `hash_table`/`hash_table2`/`chain_table`/`row_hash` since the last clear.
    high_water_mark: u32,
    /// Continuous input history buffer for streaming/dict strategies. Positions
    /// index `history` directly; compaction only triggers once `history` exceeds
    /// `window_size + slack` and simply advances `buf_base` without scanning tables.
    history: Vec<u8>,
    /// Persistent 16-way SIMD row-based hash table for Greedy/Lazy/Lazy2 (`search_log <= 4`).
    row_hash: Option<super::zstd_lazy::RowHashTable>,
    /// Persistent binary-tree match finder state for `Strategy::Bt*` levels.
    bt: Option<super::zstd_lazy::BinaryTree>,
    /// Persistent 3-byte hash table for `min_match == 3` optimal strategies.
    hash3: Option<super::zstd_opt::Hash3Table>,
    /// Whether the BT history path is active (first BT block seen).
    bt_mode: bool,
    /// Whether the current `bt` has been seeded for this frame.
    bt_seeded: bool,
}

#[inline(always)]
fn use_row_hash(params: &CompressionParams) -> bool {
    matches!(
        params.strategy,
        Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2
    ) && params.search_log <= 6
}

#[inline(always)]
fn lazy_level_for_strategy(strategy: Strategy) -> u8 {
    match strategy {
        Strategy::Greedy => 0,
        Strategy::Lazy => 1,
        Strategy::Lazy2 => 2,
        _ => 0,
    }
}

impl MatchState {
    /// Create a new `MatchState` for the given compression parameters.
    pub fn new(params: &CompressionParams) -> Self {
        Self {
            window_size: params.window_size(),
            rep_offsets: [1, 4, 8],
            hash_table: Vec::new(),
            hash_table2: Vec::new(),
            chain_table: Vec::new(),
            table_hash_log: 0,
            table_hash_log2: 0,
            table_chain_log: 0,
            tables_populated: false,
            buf_base: 1,
            high_water_mark: 1,
            history: Vec::new(),
            row_hash: None,
            bt: None,
            hash3: None,
            bt_mode: false,
            bt_seeded: false,
        }
    }

    /// Reset the match state for a new frame (clears window, resets rep offsets,
    /// and advances the generational epoch without zeroing non-BT hash tables).
    pub fn reset(&mut self, params: &CompressionParams) {
        self.window_size = params.window_size();
        self.rep_offsets = [1, 4, 8];
        self.tables_populated = false;
        self.history.clear();
        self.buf_base = self.high_water_mark.max(1);
        if let Some(rh) = &mut self.row_hash {
            rh.reset_epoch();
        }
        self.bt_mode = false;
        self.bt_seeded = false;
        // Keep BT/hash3 allocations alive across frames; clear lazily only when
        // a BT frame actually runs.
        if let Some(bt) = &mut self.bt {
            bt.clear();
        }
        if let Some(h3) = &mut self.hash3 {
            h3.clear();
        }
    }

    /// Reset for a contiguous zero-copy slice frame of `total_len` bytes,
    /// clearing epoch tables only once every ~1 GiB of cumulative input.
    pub(crate) fn prepare_for_slice(&mut self, params: &CompressionParams, total_len: usize) {
        self.reset(params);
        if (self.buf_base as u64) + (total_len as u64) >= EPOCH_WRAP_LIMIT {
            self.clear_all_tables_and_reset_epoch();
        }
    }

    /// Clear every generational table and rewind the virtual epoch back to `1`.
    fn clear_all_tables_and_reset_epoch(&mut self) {
        self.hash_table.fill(0);
        self.hash_table2.fill(0);
        self.chain_table.fill(0);
        if let Some(rh) = &mut self.row_hash {
            rh.clear();
        }
        self.buf_base = 1;
        self.high_water_mark = 1;
    }

    /// Advance lazy-update cursors past an RLE block in zero-copy slice mode.
    pub(crate) fn skip_slice_rle(&mut self, block_end: usize) {
        if let Some(rh) = &mut self.row_hash {
            rh.next_to_update = rh.next_to_update.max(block_end);
        }
        if let Some(bt) = &mut self.bt {
            bt.next_to_update = bt.next_to_update.max(block_end);
        }
        if let Some(h3) = &mut self.hash3 {
            h3.advance_next_to_update(block_end);
        }
        self.high_water_mark = self
            .high_water_mark
            .max(self.buf_base.saturating_add(block_end as u32));
    }

    /// Get the current repeat offsets.
    pub fn rep_offsets(&self) -> &[u32; 3] {
        &self.rep_offsets
    }

    /// Mutable access to the repeat offsets (used by LDM sequence merging).
    pub(crate) fn rep_offsets_mut(&mut self) -> &mut [u32; 3] {
        &mut self.rep_offsets
    }

    /// Get the current window content (up to `window_size` most recent bytes).
    pub fn window(&self) -> &[u8] {
        let start = self.history.len().saturating_sub(self.window_size);
        &self.history[start..]
    }

    /// The maximum history this state retains, in bytes — i.e. the furthest a
    /// back-reference produced against it can reach.
    ///
    /// The frame header must declare at least this much (see
    /// `frame_compressor::header_window_size`).
    pub(crate) fn window_size(&self) -> usize {
        self.window_size
    }

    /// Compress a block using persistent cross-block state.
    ///
    /// Appends `src` directly to the continuous `history` buffer so hash/chain
    /// table positions stay valid across blocks without per-block window copies
    /// or table shifts. Compaction only triggers once `history` exceeds
    /// `window_size + slack`, and always drops a `chain_table.len()`-aligned
    /// prefix so `pos & chain_mask` slot alignment is preserved.
    #[cfg(test)]
    pub fn compress_block(&mut self, src: &[u8], params: &CompressionParams) -> CompressedBlock {
        let mut literals = Vec::new();
        let mut sequences = Vec::new();
        let lit_len = self.compress_block_into(src, params, &mut literals, &mut sequences);
        literals.truncate(lit_len);
        CompressedBlock {
            literals,
            sequences,
        }
    }

    /// Compress a block directly from a contiguous caller-owned slice prefix
    /// `full_prefix` (`&input[..block_end]`) starting at `block_start`, with
    /// zero copy into `self.history` and zero per-frame hash-table zeroing.
    ///
    /// Returns the number of valid literal bytes written into `literals[..lit_len]`.
    /// Caller must call [`Self::prepare_for_slice`] once before block 0 and
    /// guarantee `full_prefix.len() < (1 << 29)`.
    #[must_use]
    pub(crate) fn compress_slice_block_into(
        &mut self,
        full_prefix: &[u8],
        block_start: usize,
        params: &CompressionParams,
        literals: &mut Vec<u8>,
        sequences: &mut Vec<SequenceOut>,
    ) -> usize {
        if matches!(
            params.strategy,
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2
        ) {
            let block = self.compress_block_bt_on_slice(full_prefix, block_start, params);
            *literals = block.literals;
            *sequences = block.sequences;
            return literals.len();
        }
        sequences.clear();
        if block_start >= full_prefix.len() {
            return 0;
        }

        let rep = self.rep_offsets;
        self.init_tables_for_strategy_epoch(params);
        let buf_base = self.buf_base;

        let (lit_len, rep_from_core) = match params.strategy {
            Strategy::Fast => {
                let (ll, final_rep) = super::zstd_fast::compress_fast_dict_ext_into(
                    full_prefix,
                    block_start,
                    buf_base,
                    params,
                    &mut self.hash_table,
                    &rep,
                    literals,
                    sequences,
                );
                (ll, Some(final_rep))
            }
            Strategy::DFast => {
                let (ll, final_rep) = super::zstd_fast::compress_dfast_dict_ext_into(
                    full_prefix,
                    block_start,
                    buf_base,
                    params,
                    &mut self.hash_table,
                    &mut self.hash_table2,
                    &rep,
                    literals,
                    sequences,
                );
                (ll, Some(final_rep))
            }
            Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2 => {
                if use_row_hash(params) {
                    let row_table = self.row_hash.as_mut().unwrap();
                    let (ll, final_rep) = super::zstd_lazy::compress_row_dict_ext_into(
                        full_prefix,
                        block_start,
                        buf_base,
                        params,
                        row_table,
                        &rep,
                        lazy_level_for_strategy(params.strategy),
                        literals,
                        sequences,
                    );
                    (ll, Some(final_rep))
                } else {
                    literals.clear();
                    let block = match params.strategy {
                        Strategy::Greedy => super::zstd_lazy::compress_greedy_dict_ext(
                            full_prefix,
                            block_start,
                            buf_base,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        Strategy::Lazy => super::zstd_lazy::compress_lazy_dict_ext(
                            full_prefix,
                            block_start,
                            buf_base,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        Strategy::Lazy2 => super::zstd_lazy::compress_lazy2_dict_ext(
                            full_prefix,
                            block_start,
                            buf_base,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        _ => unreachable!(),
                    };
                    *literals = block.literals;
                    *sequences = block.sequences;
                    (literals.len(), None)
                }
            }
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2 => {
                unreachable!()
            }
        };

        self.high_water_mark = self
            .high_water_mark
            .max(buf_base.saturating_add(full_prefix.len() as u32));
        self.tables_populated = true;
        if let Some(final_rep) = rep_from_core {
            #[cfg(debug_assertions)]
            debug_verify_rep(&rep, sequences, &final_rep);
            self.rep_offsets = final_rep;
        } else {
            self.update_rep_offsets(sequences);
        }
        lit_len
    }

    /// Compress a block into caller-owned reusable `literals` and `sequences`
    /// buffers, avoiding per-block heap allocations.
    ///
    /// Returns the number of valid literal bytes written into `literals[..lit_len]`.
    #[must_use]
    pub(crate) fn compress_block_into(
        &mut self,
        src: &[u8],
        params: &CompressionParams,
        literals: &mut Vec<u8>,
        sequences: &mut Vec<SequenceOut>,
    ) -> usize {
        if matches!(
            params.strategy,
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2
        ) {
            let block = self.compress_block_bt(src, params);
            *literals = block.literals;
            *sequences = block.sequences;
            return literals.len();
        }
        sequences.clear();
        if src.is_empty() {
            return 0;
        }

        let rep = self.rep_offsets;
        let need_prefill = !self.tables_populated && !self.history.is_empty();
        let first_block = self.history.is_empty();

        if self.tables_populated {
            self.compact_history_non_bt(src.len());
        } else if (self.buf_base as u64) + (self.history.len() as u64) + (src.len() as u64)
            >= EPOCH_WRAP_LIMIT
        {
            self.clear_all_tables_and_reset_epoch();
        }
        let dict_len = self.history.len();
        self.history.extend_from_slice(src);
        self.init_tables_for_strategy_epoch(params);

        let buf_base = self.buf_base;
        if need_prefill {
            self.prefill_tables_for_strategy(params, dict_len, buf_base);
        }

        let (lit_len, rep_from_core) = match params.strategy {
            Strategy::Fast => {
                let (ll, final_rep) = super::zstd_fast::compress_fast_dict_ext_into(
                    &self.history,
                    dict_len,
                    buf_base,
                    params,
                    &mut self.hash_table,
                    &rep,
                    literals,
                    sequences,
                );
                (ll, Some(final_rep))
            }
            Strategy::DFast => {
                let (ll, final_rep) = super::zstd_fast::compress_dfast_dict_ext_into(
                    &self.history,
                    dict_len,
                    buf_base,
                    params,
                    &mut self.hash_table,
                    &mut self.hash_table2,
                    &rep,
                    literals,
                    sequences,
                );
                (ll, Some(final_rep))
            }
            Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2 => {
                if use_row_hash(params) {
                    let row_table = self.row_hash.as_mut().unwrap();
                    let (ll, final_rep) = super::zstd_lazy::compress_row_dict_ext_into(
                        &self.history,
                        dict_len,
                        buf_base,
                        params,
                        row_table,
                        &rep,
                        lazy_level_for_strategy(params.strategy),
                        literals,
                        sequences,
                    );
                    (ll, Some(final_rep))
                } else {
                    literals.clear();
                    let block = match params.strategy {
                        Strategy::Greedy => super::zstd_lazy::compress_greedy_dict_ext(
                            &self.history,
                            dict_len,
                            buf_base,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        Strategy::Lazy => super::zstd_lazy::compress_lazy_dict_ext(
                            &self.history,
                            dict_len,
                            buf_base,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        Strategy::Lazy2 => super::zstd_lazy::compress_lazy2_dict_ext(
                            &self.history,
                            dict_len,
                            buf_base,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        _ => unreachable!(),
                    };
                    *literals = block.literals;
                    *sequences = block.sequences;
                    (literals.len(), None)
                }
            }
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2 => {
                unreachable!()
            }
        };

        self.high_water_mark = self
            .high_water_mark
            .max(buf_base.saturating_add(self.history.len() as u32));
        if first_block || need_prefill {
            self.tables_populated = true;
        }
        if let Some(final_rep) = rep_from_core {
            #[cfg(debug_assertions)]
            debug_verify_rep(&rep, sequences, &final_rep);
            self.rep_offsets = final_rep;
        } else {
            self.update_rep_offsets(sequences);
        }
        lit_len
    }

    fn prefill_tables_for_strategy(
        &mut self,
        params: &CompressionParams,
        dict_len: usize,
        buf_base: u32,
    ) {
        match params.strategy {
            Strategy::Fast => {
                prefill_hash_table_ext(
                    &mut self.hash_table,
                    params.hash_log,
                    &self.history,
                    dict_len,
                    buf_base,
                    params.min_match.max(4),
                );
            }
            Strategy::DFast => {
                let short_hash_log = params.chain_log.min(params.hash_log);
                let long_hash_log = params.hash_log.min(27);
                prefill_hash_table_ext(
                    &mut self.hash_table,
                    short_hash_log,
                    &self.history,
                    dict_len,
                    buf_base,
                    params.min_match.max(4),
                );
                if dict_len >= 8 {
                    let end = dict_len.saturating_sub(7);
                    for pos in 0..end {
                        let lh = super::hash::hash8(&self.history[pos..], long_hash_log);
                        self.hash_table2[lh] = buf_base + pos as u32;
                    }
                }
            }
            Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2 => {
                if use_row_hash(params) {
                    if let Some(rh) = &mut self.row_hash {
                        rh.prefill_dict(&self.history, dict_len, params.min_match.max(4), buf_base);
                    }
                } else {
                    prefill_hash_chain_ext(
                        &mut self.hash_table,
                        &mut self.chain_table,
                        params.hash_log,
                        &self.history,
                        dict_len,
                        buf_base,
                        params,
                    );
                }
            }
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2 => {}
        }
    }

    fn ensure_row_hash_epoch(&mut self, row_log: u32, chunks: usize) {
        match &mut self.row_hash {
            Some(rh) if rh.row_log == row_log && rh.chunks == chunks => {}
            _ => {
                self.row_hash = Some(super::zstd_lazy::RowHashTable::new(row_log, chunks));
            }
        }
    }

    /// Ensure tables for `params` are allocated at the right size without
    /// clearing on steady-state reuse; stale entries are invalidated via `buf_base`.
    fn init_tables_for_strategy_epoch(&mut self, params: &CompressionParams) {
        match params.strategy {
            Strategy::Fast => {
                self.ensure_hash_table_no_clear(params.hash_log);
            }
            Strategy::DFast => {
                let short_hash_log = params.chain_log.min(params.hash_log);
                let long_hash_log = params.hash_log.min(27);
                self.ensure_hash_table_no_clear(short_hash_log);
                self.ensure_hash_table2_no_clear(long_hash_log);
            }
            Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2 => {
                if use_row_hash(params) {
                    let (row_log, chunks) = super::zstd_lazy::RowHashTable::row_params(params);
                    self.ensure_row_hash_epoch(row_log, chunks);
                } else {
                    self.ensure_hash_table_no_clear(params.hash_log);
                    self.ensure_chain_table_no_clear(params.chain_log);
                }
            }
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2 => {}
        }
    }

    /// Compact `history` for non-BT strategies once it outgrows `window_size + slack`.
    /// Because tables store virtual indices (`buf_base + pos`), normal compaction
    /// simply drains `history` and advances `buf_base` in O(1) without scanning tables.
    /// Only when `buf_base` nears `EPOCH_WRAP_LIMIT` (~1 GiB) do we rebase entries to `1`.
    fn compact_history_non_bt(&mut self, incoming_len: usize) {
        let near_wrap =
            (self.buf_base as u64) + (self.history.len() as u64) + (incoming_len as u64)
                >= EPOCH_WRAP_LIMIT;
        let slack = self.window_size.clamp(64 << 10, 16 << 20);
        if !near_wrap && self.history.len() + incoming_len <= self.window_size + slack {
            return;
        }
        let drop = self.history.len().saturating_sub(self.window_size);
        if drop > 0 {
            self.history.drain(..drop);
            self.buf_base = self.buf_base.saturating_add(drop as u32);
            if let Some(rh) = &mut self.row_hash {
                rh.next_to_update = rh.next_to_update.saturating_sub(drop);
            }
        }
        if near_wrap {
            // Rebase every stored virtual index down so `buf_base` becomes `1`,
            // preserving all in-window cross-block matches seamlessly across 1 GiB.
            // `chain_table` is indexed by `vpos & chain_mask`, so align `shift`
            // to `chain_table.len()` when a chain table is active (or clear it).
            let rebase_shift = self.buf_base.saturating_sub(1);
            if rebase_shift > 0 {
                for entry in self.hash_table.iter_mut() {
                    *entry = entry.saturating_sub(rebase_shift);
                }
                for entry in self.hash_table2.iter_mut() {
                    *entry = entry.saturating_sub(rebase_shift);
                }
                if !self.chain_table.is_empty() {
                    // Chain slots are keyed by `vpos & chain_mask`; clearing the
                    // chain table avoids slot misalignment after an unaligned rebase.
                    self.chain_table.fill(0);
                }
                if let Some(rh) = &mut self.row_hash {
                    let prev_ntu = rh.next_to_update;
                    rh.reduce(rebase_shift as usize);
                    rh.next_to_update = prev_ntu;
                }
                self.buf_base = 1;
                self.high_water_mark = 1 + self.history.len() as u32;
            }
        }
    }

    /// Run a binary-tree strategy directly on a slice prefix (`full_prefix`,
    /// block starting at `dict_len`), used by both zero-copy slice mode and
    /// `history`-backed streaming mode.
    fn compress_block_bt_on_slice(
        &mut self,
        full_prefix: &[u8],
        dict_len: usize,
        params: &CompressionParams,
    ) -> CompressedBlock {
        self.bt_mode = true;
        if dict_len >= full_prefix.len() {
            return CompressedBlock {
                literals: Vec::new(),
                sequences: Vec::new(),
            };
        }
        let rep = self.rep_offsets;

        let bt_fresh = match &self.bt {
            Some(b) => {
                b.hash_log != params.hash_log
                    || b.bt_mask as usize + 1 != 1usize << params.chain_log.saturating_sub(1)
            }
            None => true,
        };
        if bt_fresh {
            self.bt = Some(super::zstd_lazy::BinaryTree::new(
                params.hash_log,
                params.chain_log,
            ));
            self.bt_seeded = false;
        }
        if !self.bt_seeded {
            super::zstd_lazy::prefill_binary_tree(
                self.bt.as_mut().unwrap(),
                full_prefix,
                dict_len,
                params,
            );
            self.bt_seeded = true;
        }

        let block = match params.strategy {
            Strategy::BtLazy2 => super::zstd_lazy::compress_btlazy2_dict_ext(
                full_prefix,
                dict_len,
                params,
                &rep,
                self.bt.as_mut().unwrap(),
            ),
            _ => {
                let h3 = if params.min_match == 3 {
                    let want_log = params.window_log.min(17);
                    if self.hash3.as_ref().is_none_or(|h| h.hash_log != want_log) {
                        self.hash3 = Some(super::zstd_opt::Hash3Table::new(params.window_log));
                    }
                    self.hash3.as_mut()
                } else {
                    None
                };
                super::zstd_opt::compress_btopt_dict_ext(
                    full_prefix,
                    dict_len,
                    params,
                    &rep,
                    self.bt.as_mut().unwrap(),
                    h3,
                )
            }
        };

        self.update_rep_offsets(&block.sequences);
        block
    }

    /// Compress a block with a binary-tree strategy, using persistent tables.
    fn compress_block_bt(&mut self, src: &[u8], params: &CompressionParams) -> CompressedBlock {
        self.bt_mode = true;
        if src.is_empty() {
            return CompressedBlock {
                literals: Vec::new(),
                sequences: Vec::new(),
            };
        }
        self.history.extend_from_slice(src);
        self.compact_history();
        let dict_len = self.history.len() - src.len();
        let history = core::mem::take(&mut self.history);
        let block = self.compress_block_bt_on_slice(&history, dict_len, params);
        self.history = history;
        block
    }

    /// Drop the oldest `bt_size`-aligned chunk of `history` once it outgrows
    /// `window_size + slack`, subtracting the dropped length from every
    /// table entry.
    ///
    /// The alignment is what makes this sound: a node's children live at
    /// `tree[2 * (pos & bt_mask)]`, so shifting every stored position by a
    /// multiple of `bt_size` leaves each node's slot assignment (and hence
    /// the DUBT's sorted structure) unchanged — the same guarantee C zstd
    /// relies on in `ZSTD_reduceIndex` for overflow correction.
    fn compact_history(&mut self) {
        let Some(bt) = &self.bt else { return };
        let modulus = bt.bt_mask as usize + 1;
        let slack = (8usize * modulus).min(64 << 20);
        if self.history.len() <= self.window_size + slack {
            return;
        }
        let drop = ((self.history.len() - self.window_size) / modulus) * modulus;
        if drop == 0 {
            return;
        }
        self.history.drain(..drop);
        if let Some(bt) = &mut self.bt {
            bt.reduce(drop);
        }
        if let Some(h3) = &mut self.hash3 {
            h3.reduce(drop);
        }
    }

    /// Ensure hash table is sized correctly without clearing existing entries.
    /// Only clears if the size changed (which means old entries are meaningless anyway).
    fn ensure_hash_table_no_clear(&mut self, hash_log: u32) {
        let size = 1usize << hash_log;
        if self.table_hash_log != hash_log || self.hash_table.len() != size {
            self.hash_table.resize(size, 0);
            self.hash_table.fill(0);
            self.table_hash_log = hash_log;
        }
        // Do NOT clear — entries are valid from the previous block (shifted by caller).
    }

    /// Ensure secondary hash table is sized correctly without clearing.
    fn ensure_hash_table2_no_clear(&mut self, hash_log: u32) {
        let size = 1usize << hash_log;
        if self.table_hash_log2 != hash_log || self.hash_table2.len() != size {
            self.hash_table2.resize(size, 0);
            self.hash_table2.fill(0);
            self.table_hash_log2 = hash_log;
        }
    }

    /// Ensure chain table is sized correctly without clearing.
    fn ensure_chain_table_no_clear(&mut self, chain_log: u32) {
        let size = 1usize << chain_log;
        if self.table_chain_log != chain_log || self.chain_table.len() != size {
            self.chain_table.resize(size, 0);
            self.chain_table.fill(0);
            self.table_chain_log = chain_log;
        }
    }

    /// Replay sequences to compute the final rep_offsets after a block.
    fn update_rep_offsets(&mut self, sequences: &[SequenceOut]) {
        let mut rep = RepCodes {
            rep: self.rep_offsets,
        };
        for seq in sequences {
            rep.update(seq.off_base, seq.lit_len);
        }
        self.rep_offsets = rep.rep;
    }

    /// Seed the match state from a dictionary.
    pub fn seed_from_dict(&mut self, dict_content: &[u8], rep_offsets: &[u32; 3]) {
        self.rep_offsets = *rep_offsets;
        self.history.clear();
        self.tables_populated = false;
        self.bt_seeded = false;
        self.buf_base = self.high_water_mark.max(1);
        if let Some(rh) = &mut self.row_hash {
            rh.reset_epoch();
        }
        if let Some(bt) = &mut self.bt {
            bt.clear();
        }
        if let Some(h3) = &mut self.hash3 {
            h3.clear();
        }
        if dict_content.len() > self.window_size {
            self.history
                .extend_from_slice(&dict_content[dict_content.len() - self.window_size..]);
        } else {
            self.history.extend_from_slice(dict_content);
        }
    }

    /// Update window with block data stored as-is (RLE or raw).
    pub fn update_window_only(&mut self, src: &[u8]) {
        if self.bt_mode {
            self.history.extend_from_slice(src);
            self.compact_history();
        } else {
            self.compact_history_non_bt(src.len());
            self.history.extend_from_slice(src);
        }
    }

    /// Compress a single-block input directly against an attached read-only
    /// pre-hashed dictionary (`DictMatchCache`), touching zero dictionary table
    /// entries and using O(1) generational epoch reset on `self`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compress_attached_dict_block_into(
        &mut self,
        input: &[u8],
        dict_tail: &[u8],
        dict_cache: &DictMatchCache,
        params: &CompressionParams,
        initial_rep: &[u32; 3],
        literals: &mut Vec<u8>,
        sequences: &mut Vec<SequenceOut>,
    ) -> usize {
        sequences.clear();
        if input.is_empty() {
            return 0;
        }
        self.init_tables_for_strategy_epoch(params);
        let buf_base = self.buf_base;

        let (lit_len, rep_from_core) = match &dict_cache.tables {
            DictMatchTables::Fast { dict_hash } => {
                let (ll, final_rep) = super::zstd_fast::compress_fast_attached_dict_into(
                    input,
                    dict_tail,
                    dict_hash,
                    buf_base,
                    params,
                    &mut self.hash_table,
                    initial_rep,
                    literals,
                    sequences,
                );
                (ll, Some(final_rep))
            }
            DictMatchTables::DFast {
                dict_short,
                dict_long,
            } => {
                let (ll, final_rep) = super::zstd_fast::compress_dfast_attached_dict_into(
                    input,
                    dict_tail,
                    dict_short,
                    dict_long,
                    buf_base,
                    params,
                    &mut self.hash_table,
                    &mut self.hash_table2,
                    initial_rep,
                    literals,
                    sequences,
                );
                (ll, Some(final_rep))
            }
            DictMatchTables::RowHash { dict_row } => {
                literals.clear();
                let row_table = self.row_hash.as_mut().unwrap();
                super::zstd_lazy::compress_row_attached_dict_into(
                    input,
                    dict_tail,
                    dict_row,
                    buf_base,
                    params,
                    row_table,
                    initial_rep,
                    lazy_level_for_strategy(params.strategy),
                    literals,
                    sequences,
                );
                (literals.len(), None)
            }
        };

        self.high_water_mark = self
            .high_water_mark
            .max(buf_base.saturating_add(input.len() as u32));
        self.tables_populated = true;
        if let Some(final_rep) = rep_from_core {
            #[cfg(debug_assertions)]
            debug_verify_rep(initial_rep, sequences, &final_rep);
            self.rep_offsets = final_rep;
        } else {
            self.rep_offsets = *initial_rep;
            self.update_rep_offsets(sequences);
        }
        lit_len
    }
}

/// Pre-hashed read-only dictionary match tables cached per `(dict_uid, params)`
/// on `Compressor`, matching C libzstd's `dictMatchState` optimization.
pub(crate) enum DictMatchTables {
    Fast {
        dict_hash: Vec<u32>,
    },
    DFast {
        dict_short: Vec<u32>,
        dict_long: Vec<u32>,
    },
    RowHash {
        dict_row: super::zstd_lazy::RowHashTable,
    },
}

pub(crate) struct DictMatchCache {
    dict_uid: u64,
    strategy: Strategy,
    window_log: u32,
    hash_log: u32,
    chain_log: u32,
    search_log: u32,
    min_match: u32,
    pub(crate) tables: DictMatchTables,
}

impl DictMatchCache {
    /// Returns whether `params` is supported by the read-only attached
    /// dictionary match finder (`Fast`, `DFast`, or SIMD `RowHash`).
    #[inline]
    pub(crate) fn supports(params: &CompressionParams) -> bool {
        matches!(params.strategy, Strategy::Fast | Strategy::DFast) || use_row_hash(params)
    }

    #[inline]
    pub(crate) fn matches(&self, dict_uid: u64, params: &CompressionParams) -> bool {
        self.dict_uid == dict_uid
            && self.strategy == params.strategy
            && self.window_log == params.window_log
            && self.hash_log == params.hash_log
            && self.chain_log == params.chain_log
            && self.search_log == params.search_log
            && self.min_match == params.min_match
    }

    /// Build read-only match tables for `dict_tail` once (stored with `buf_base = 1`,
    /// so `0` means empty and `v != 0` maps to `dp = (v - 1) as usize`).
    #[inline(never)]
    pub(crate) fn build(dict_uid: u64, dict_tail: &[u8], params: &CompressionParams) -> Self {
        let dict_len = dict_tail.len();
        let tables = match params.strategy {
            Strategy::Fast => {
                let mut dict_hash = vec![0u32; 1usize << params.hash_log];
                prefill_hash_table_ext(
                    &mut dict_hash,
                    params.hash_log,
                    dict_tail,
                    dict_len,
                    1,
                    params.min_match.max(4),
                );
                DictMatchTables::Fast { dict_hash }
            }
            Strategy::DFast => {
                let short_hash_log = params.chain_log.min(params.hash_log);
                let long_hash_log = params.hash_log.min(27);
                let mut dict_short = vec![0u32; 1usize << short_hash_log];
                let mut dict_long = vec![0u32; 1usize << long_hash_log];
                prefill_hash_table_ext(
                    &mut dict_short,
                    short_hash_log,
                    dict_tail,
                    dict_len,
                    1,
                    params.min_match.max(4),
                );
                if dict_len >= 8 {
                    let end = dict_len.saturating_sub(7);
                    for pos in 0..end {
                        let lh = super::hash::hash8(&dict_tail[pos..], long_hash_log);
                        dict_long[lh] = 1 + pos as u32;
                    }
                }
                DictMatchTables::DFast {
                    dict_short,
                    dict_long,
                }
            }
            Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2 => {
                let (row_log, chunks) = super::zstd_lazy::RowHashTable::row_params(params);
                let mut dict_row = super::zstd_lazy::RowHashTable::new(row_log, chunks);
                dict_row.prefill_dict(dict_tail, dict_len, params.min_match.max(4), 1);
                DictMatchTables::RowHash { dict_row }
            }
            _ => unreachable!("DictMatchCache::build called for unsupported strategy"),
        };
        Self {
            dict_uid,
            strategy: params.strategy,
            window_log: params.window_log,
            hash_log: params.hash_log,
            chain_log: params.chain_log,
            search_log: params.search_log,
            min_match: params.min_match,
            tables,
        }
    }
}

#[cfg(test)]
mod epoch_tests {
    use super::*;
    use crate::encoding::compress_params::encoder_params_for_level;

    #[test]
    fn generational_epoch_wraparound_resets_cleanly() {
        let data: Vec<u8> = (0..12_000usize)
            .map(|i| ((i % 29) as u8).wrapping_add(((i / 29) % 7) as u8))
            .collect();
        for level in [-5i32, 1, 3, 7, 11] {
            let params = encoder_params_for_level(level, None);
            let mut ms = MatchState::new(&params);
            let mut lits = Vec::new();
            let mut seqs = Vec::new();

            // Prime tables at a normal epoch.
            ms.prepare_for_slice(&params, data.len());
            let _ = ms.compress_slice_block_into(&data, 0, &params, &mut lits, &mut seqs);
            assert!(ms.high_water_mark > 1);
            assert!(!seqs.is_empty());

            // Force epoch right below wrap limit so the next frame triggers wraparound.
            ms.high_water_mark = (EPOCH_WRAP_LIMIT as u32) - 1024;
            ms.prepare_for_slice(&params, data.len());
            assert_eq!(
                ms.buf_base, 1,
                "wraparound must reset buf_base for L{level}"
            );
            let _ = ms.compress_slice_block_into(&data, 0, &params, &mut lits, &mut seqs);
            assert!(!seqs.is_empty());

            // Also verify mid-frame history compaction wraparound.
            ms.reset(&params);
            ms.buf_base = (EPOCH_WRAP_LIMIT as u32) - (data.len() as u32) - 512;
            ms.high_water_mark = ms.buf_base;
            let _ = ms.compress_block_into(&data[..4096], &params, &mut lits, &mut seqs);
            let _ = ms.compress_block_into(&data[4096..], &params, &mut lits, &mut seqs);
            assert!(ms.buf_base < (EPOCH_WRAP_LIMIT as u32));
        }
    }

    #[test]
    fn restore_hoisted_rep_matches_exact_replay_all_cases() {
        // Exhaustively verify all hoisting combinations:
        // (saved1, saved2) x (0, 1, 2, 3 normal matches) x immediate-rep swaps,
        // including edge-case initial_rep with a zero entry.
        let initial_cases: [[u32; 3]; 5] = [
            [1, 4, 8],      // standard block 0: rep2 > max_rep=1
            [500, 1000, 8], // both hoisted
            [500, 4, 8],    // only rep1 hoisted
            [1, 500, 8],    // only rep2 hoisted
            [0, 500, 8],    // pathological dict with zero rep1 + hoisted rep2
        ];
        let max_rep = 10usize;
        let seq_patterns: [&[SequenceOut]; 6] = [
            &[],
            &[SequenceOut {
                off_base: 42 + 3,
                lit_len: 5,
                match_len: 4,
            }],
            &[
                SequenceOut {
                    off_base: 42 + 3,
                    lit_len: 5,
                    match_len: 4,
                },
                SequenceOut {
                    off_base: 99 + 3,
                    lit_len: 3,
                    match_len: 6,
                },
            ],
            &[
                SequenceOut {
                    off_base: 42 + 3,
                    lit_len: 5,
                    match_len: 4,
                },
                SequenceOut {
                    off_base: 99 + 3,
                    lit_len: 3,
                    match_len: 6,
                },
                SequenceOut {
                    off_base: 17 + 3,
                    lit_len: 2,
                    match_len: 5,
                },
            ],
            &[
                SequenceOut {
                    off_base: 42 + 3,
                    lit_len: 5,
                    match_len: 4,
                },
                SequenceOut {
                    off_base: 1,
                    lit_len: 0,
                    match_len: 4,
                },
            ],
            &[
                SequenceOut {
                    off_base: 42 + 3,
                    lit_len: 5,
                    match_len: 4,
                },
                SequenceOut {
                    off_base: 99 + 3,
                    lit_len: 3,
                    match_len: 6,
                },
                SequenceOut {
                    off_base: 1,
                    lit_len: 0,
                    match_len: 4,
                },
            ],
        ];

        for init in initial_cases {
            for seqs in seq_patterns {
                let mut o1 = init[0] as usize;
                let mut o2 = init[1] as usize;
                let mut o3 = init[2] as usize;
                let mut saved1 = 0usize;
                let mut saved2 = 0usize;
                if o2 > max_rep {
                    saved2 = o2;
                    o2 = 0;
                }
                if o1 > max_rep {
                    saved1 = o1;
                    o1 = 0;
                }
                // Simulate the core loop updates (skipping swap when o2 == 0)
                let mut active_seqs = Vec::new();
                for &s in seqs {
                    if s.off_base >= 4 {
                        o3 = o2;
                        o2 = o1;
                        o1 = (s.off_base - 3) as usize;
                        active_seqs.push(s);
                    } else if s.lit_len == 0 && o2 > 0 {
                        core::mem::swap(&mut o1, &mut o2);
                        active_seqs.push(s);
                    }
                }
                let restored = restore_hoisted_rep(&init, &active_seqs, o1, o2, o3, saved1, saved2);
                let mut expected = RepCodes { rep: init };
                for s in &active_seqs {
                    expected.update(s.off_base, s.lit_len);
                }
                assert_eq!(
                    restored, expected.rep,
                    "restore_hoisted_rep mismatch for init={init:?} active_seqs={active_seqs:?}"
                );
            }
        }
    }
}
