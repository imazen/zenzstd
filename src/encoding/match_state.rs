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
    /// - off_base 1: rep[0] used, no rotation needed.
    /// - off_base 2: swap rep[0] and rep[1].
    /// - off_base 3: rotate rep[2] to front.
    /// - off_base >= 4: push real offset, shift others down.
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
/// Returns the best repcode match (longest), or None.
#[inline]
pub fn try_repcodes(
    src: &[u8],
    pos: usize,
    rep: &RepCodes,
    min_match: u32,
    lit_len: u32,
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
        if offset == 0 || (offset as usize) > pos {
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

/// Prefill a raw hash table slice with dict positions.
pub fn prefill_hash_table_ext(
    table: &mut [u32],
    hash_log: u32,
    combined: &[u8],
    dict_len: usize,
    min_match: u32,
) {
    if dict_len < 8 {
        return;
    }
    let end = dict_len.saturating_sub(7);
    for pos in 0..end {
        let h = hash_ptr(&combined[pos..], hash_log, min_match);
        table[h] = pos as u32;
    }
}

// ---------------------------------------------------------------------------
// Hash + Chain table helpers
// ---------------------------------------------------------------------------

/// Prefill raw hash + chain table slices with dict positions.
pub fn prefill_hash_chain_ext(
    htable: &mut [u32],
    chain: &mut [u32],
    hash_log: u32,
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
) {
    if dict_len < 8 {
        return;
    }
    let chain_mask = (chain.len() as u32).wrapping_sub(1);
    let end = dict_len.saturating_sub(7);
    for pos in 0..end {
        let h = hash_ptr(&combined[pos..], hash_log, params.min_match);
        let prev = htable[h];
        htable[h] = pos as u32;
        chain[(pos as u32 & chain_mask) as usize] = prev;
    }
}

/// Search hash chain using raw table slices. Returns best match at `pos`.
///
/// CRITICAL: This now implements the C zstd `nextToUpdate` concept.
/// The `next_to_update` parameter tracks where we stopped inserting.
/// Before searching, we catch up by inserting all deferred positions
/// from `next_to_update` to `pos`. When `lazy_skipping` is true, we
/// only insert one position (the current one) instead of catching up fully.
pub fn search_hash_chain_ext(
    src: &[u8],
    pos: usize,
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
    let mut best = try_repcodes(src, pos, rep, min_match as u32, lit_len);

    // Catch up: insert positions from next_to_update to pos
    let mut idx = *next_to_update;
    while idx < pos {
        if idx + 8 <= src.len() {
            let h = hash_ptr(&src[idx..], params.hash_log, params.min_match) & ht_mask;
            let prev = htable[h];
            htable[h] = idx as u32;
            chain[(idx as u32 & chain_mask) as usize] = prev;
        }
        idx += 1;
        // When lazy skipping, only insert one position then jump to target
        if lazy_skipping {
            break;
        }
    }

    // Hash lookup at current position
    let h = hash_ptr(&src[pos..], params.hash_log, params.min_match) & ht_mask;
    let mut candidate_pos = htable[h] as usize;

    // Insert current position into hash table + chain
    let prev = htable[h];
    htable[h] = pos as u32;
    chain[(pos as u32 & chain_mask) as usize] = prev;

    // Update next_to_update past current position
    *next_to_update = pos + 1;

    let min_chain = pos.saturating_sub(chain.len());
    let target4 = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap());
    let src_len = src.len();

    if let Some(b) = best {
        if b.match_len >= 128 {
            return best;
        }
    }

    let mut depth = search_depth;
    while depth > 0 && candidate_pos > 0 && candidate_pos < pos {
        let dist = pos - candidate_pos;
        if dist > window_size {
            break;
        }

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
                        off_base: dist as u32 + 3,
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
        let next = chain[(candidate_pos as u32 & chain_mask) as usize] as usize;
        if next >= candidate_pos || next <= min_chain {
            break;
        }
        candidate_pos = next;
        depth -= 1;
    }

    best
}

/// Insert position into hash + chain tables (raw slices) without searching.
/// Updates next_to_update.
#[inline]
pub fn insert_hash_chain_ext(
    src: &[u8],
    pos: usize,
    htable: &mut [u32],
    chain: &mut [u32],
    params: &CompressionParams,
) {
    if pos + 8 > src.len() {
        return;
    }
    let chain_mask = (chain.len() as u32).wrapping_sub(1);
    let h = hash_ptr(&src[pos..], params.hash_log, params.min_match);
    let prev = htable[h];
    htable[h] = pos as u32;
    chain[(pos as u32 & chain_mask) as usize] = prev;
}

// ---------------------------------------------------------------------------
// MatchState — persistent state across blocks for cross-block matching
// ---------------------------------------------------------------------------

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
    /// Continuous input history buffer for all strategies. Positions index
    /// directly into `history` without per-block renumbering or window copying;
    /// compaction drops a chain/BT-aligned prefix only once `history` exceeds
    /// `window_size + slack`.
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
    ) && params.search_log <= 4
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
            history: Vec::new(),
            row_hash: None,
            bt: None,
            hash3: None,
            bt_mode: false,
            bt_seeded: false,
        }
    }

    /// Reset the match state for a new frame (clears window, resets rep offsets).
    pub fn reset(&mut self, params: &CompressionParams) {
        self.window_size = params.window_size();
        self.rep_offsets = [1, 4, 8];
        self.tables_populated = false;
        self.history.clear();
        if let Some(rh) = &mut self.row_hash {
            rh.clear();
        }
        self.bt_mode = false;
        self.bt_seeded = false;
        // Drop the BT tables: positions restart at 0 for the new frame, so
        // existing entries would be stale. `ensure_bt` re-allocates on demand.
        self.bt = None;
        self.hash3 = None;
    }

    /// Ensure the hash table is sized for `hash_log`, clearing it.
    pub fn ensure_hash_table(&mut self, hash_log: u32) {
        let size = 1usize << hash_log;
        if self.table_hash_log != hash_log || self.hash_table.len() != size {
            self.hash_table.resize(size, 0);
            self.table_hash_log = hash_log;
        }
        self.hash_table.fill(0);
    }

    /// Ensure the secondary hash table is sized for `hash_log`, clearing it.
    pub fn ensure_hash_table2(&mut self, hash_log: u32) {
        let size = 1usize << hash_log;
        if self.table_hash_log2 != hash_log || self.hash_table2.len() != size {
            self.hash_table2.resize(size, 0);
            self.table_hash_log2 = hash_log;
        }
        self.hash_table2.fill(0);
    }

    /// Ensure the chain table is sized for `chain_log`, clearing it.
    pub fn ensure_chain_table(&mut self, chain_log: u32) {
        let size = 1usize << chain_log;
        if self.table_chain_log != chain_log || self.chain_table.len() != size {
            self.chain_table.resize(size, 0);
            self.table_chain_log = chain_log;
        }
        self.chain_table.fill(0);
    }

    /// Get the current repeat offsets.
    pub fn rep_offsets(&self) -> &[u32; 3] {
        &self.rep_offsets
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

    /// Get mutable reference to hash table.
    pub fn hash_table_mut(&mut self) -> &mut Vec<u32> {
        &mut self.hash_table
    }

    /// Get mutable reference to secondary hash table.
    pub fn hash_table2_mut(&mut self) -> &mut Vec<u32> {
        &mut self.hash_table2
    }

    /// Get mutable reference to chain table.
    pub fn chain_table_mut(&mut self) -> &mut Vec<u32> {
        &mut self.chain_table
    }

    /// Compress a block using persistent cross-block state.
    ///
    /// Appends `src` directly to the continuous `history` buffer so hash/chain
    /// table positions stay valid across blocks without per-block window copies
    /// or table shifts. Compaction only triggers once `history` exceeds
    /// `window_size + slack`, and always drops a `chain_table.len()`-aligned
    /// prefix so `pos & chain_mask` slot alignment is preserved.
    pub fn compress_block(&mut self, src: &[u8], params: &CompressionParams) -> CompressedBlock {
        let mut literals = Vec::new();
        let mut sequences = Vec::new();
        self.compress_block_into(src, params, &mut literals, &mut sequences);
        CompressedBlock {
            literals,
            sequences,
        }
    }

    /// Compress a block into caller-owned reusable `literals` and `sequences`
    /// buffers, avoiding per-block heap allocations.
    pub(crate) fn compress_block_into(
        &mut self,
        src: &[u8],
        params: &CompressionParams,
        literals: &mut Vec<u8>,
        sequences: &mut Vec<SequenceOut>,
    ) {
        if matches!(
            params.strategy,
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2
        ) {
            let block = self.compress_block_bt(src, params);
            *literals = block.literals;
            *sequences = block.sequences;
            return;
        }
        literals.clear();
        sequences.clear();
        if src.is_empty() {
            return;
        }

        let rep = self.rep_offsets;
        let need_prefill = !self.tables_populated && !self.history.is_empty();
        let first_block = self.history.is_empty();

        if self.tables_populated {
            self.compact_history_non_bt(src.len());
        }
        let dict_len = self.history.len();
        self.history.extend_from_slice(src);
        self.init_tables_for_strategy(params, !self.tables_populated);

        if need_prefill {
            self.prefill_tables_for_strategy(params, dict_len);
        }

        match params.strategy {
            Strategy::Fast => super::zstd_fast::compress_fast_dict_ext_into(
                &self.history,
                dict_len,
                params,
                &mut self.hash_table,
                &rep,
                literals,
                sequences,
            ),
            Strategy::DFast => super::zstd_fast::compress_dfast_dict_ext_into(
                &self.history,
                dict_len,
                params,
                &mut self.hash_table,
                &mut self.hash_table2,
                &rep,
                literals,
                sequences,
            ),
            Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2 => {
                if use_row_hash(params) {
                    let row_table = self.row_hash.as_mut().unwrap();
                    super::zstd_lazy::compress_row_dict_ext_into(
                        &self.history,
                        dict_len,
                        params,
                        row_table,
                        &rep,
                        lazy_level_for_strategy(params.strategy),
                        literals,
                        sequences,
                    );
                } else {
                    let block = match params.strategy {
                        Strategy::Greedy => super::zstd_lazy::compress_greedy_dict_ext(
                            &self.history,
                            dict_len,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        Strategy::Lazy => super::zstd_lazy::compress_lazy_dict_ext(
                            &self.history,
                            dict_len,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        Strategy::Lazy2 => super::zstd_lazy::compress_lazy2_dict_ext(
                            &self.history,
                            dict_len,
                            params,
                            &mut self.hash_table,
                            &mut self.chain_table,
                            &rep,
                        ),
                        _ => unreachable!(),
                    };
                    *literals = block.literals;
                    *sequences = block.sequences;
                }
            }
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2 => {
                unreachable!()
            }
        }

        if first_block || need_prefill {
            self.tables_populated = true;
        }
        self.update_rep_offsets(sequences);
    }

    fn prefill_tables_for_strategy(&mut self, params: &CompressionParams, dict_len: usize) {
        match params.strategy {
            Strategy::Fast => {
                prefill_hash_table_ext(
                    &mut self.hash_table,
                    params.hash_log,
                    &self.history,
                    dict_len,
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
                    params.min_match.max(4),
                );
                if dict_len >= 8 {
                    let end = dict_len.saturating_sub(7);
                    for pos in 0..end {
                        let lh = super::hash::hash8(&self.history[pos..], long_hash_log);
                        self.hash_table2[lh] = pos as u32;
                    }
                }
            }
            Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2 => {
                if use_row_hash(params) {
                    if let Some(rh) = &mut self.row_hash {
                        rh.prefill_dict(&self.history, dict_len, params.min_match.max(4));
                    }
                } else {
                    prefill_hash_chain_ext(
                        &mut self.hash_table,
                        &mut self.chain_table,
                        params.hash_log,
                        &self.history,
                        dict_len,
                        params,
                    );
                }
            }
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2 => {}
        }
    }

    fn ensure_row_hash(&mut self, row_log: u32, clear: bool) {
        match &mut self.row_hash {
            Some(rh) if rh.row_log == row_log => {
                if clear {
                    rh.clear();
                }
            }
            _ => {
                self.row_hash = Some(super::zstd_lazy::RowHashTable::new(row_log));
            }
        }
    }

    fn init_tables_for_strategy(&mut self, params: &CompressionParams, clear: bool) {
        match params.strategy {
            Strategy::Fast => {
                if clear {
                    self.ensure_hash_table(params.hash_log);
                } else {
                    self.ensure_hash_table_no_clear(params.hash_log);
                }
            }
            Strategy::DFast => {
                let short_hash_log = params.chain_log.min(params.hash_log);
                let long_hash_log = params.hash_log.min(27);
                if clear {
                    self.ensure_hash_table(short_hash_log);
                    self.ensure_hash_table2(long_hash_log);
                } else {
                    self.ensure_hash_table_no_clear(short_hash_log);
                    self.ensure_hash_table2_no_clear(long_hash_log);
                }
            }
            Strategy::Greedy | Strategy::Lazy | Strategy::Lazy2 => {
                if use_row_hash(params) {
                    let row_log = super::zstd_lazy::RowHashTable::row_log_for_params(params);
                    self.ensure_row_hash(row_log, clear);
                } else if clear {
                    self.ensure_hash_table(params.hash_log);
                    self.ensure_chain_table(params.chain_log);
                } else {
                    self.ensure_hash_table_no_clear(params.hash_log);
                    self.ensure_chain_table_no_clear(params.chain_log);
                }
            }
            Strategy::BtLazy2 | Strategy::BtOpt | Strategy::BtUltra | Strategy::BtUltra2 => {}
        }
    }

    /// Compact `history` for non-BT strategies once it outgrows `window_size + slack`.
    /// Drops a `chain_table.len()`-aligned prefix so `chain[pos & chain_mask]` slot
    /// alignment stays invariant across compactions.
    fn compact_history_non_bt(&mut self, incoming_len: usize) {
        let modulus = if self.table_chain_log > 0 && !self.chain_table.is_empty() {
            self.chain_table.len()
        } else {
            1
        };
        let slack = self.window_size.max(modulus * 2).min(16 << 20);
        if self.history.len() + incoming_len <= self.window_size + slack {
            return;
        }
        let excess = self.history.len().saturating_sub(self.window_size);
        let drop = (excess / modulus) * modulus;
        if drop == 0 {
            return;
        }
        self.history.drain(..drop);
        let shift32 = drop as u32;
        for entry in self.hash_table.iter_mut() {
            *entry = entry.saturating_sub(shift32);
        }
        for entry in self.hash_table2.iter_mut() {
            *entry = entry.saturating_sub(shift32);
        }
        for entry in self.chain_table.iter_mut() {
            *entry = entry.saturating_sub(shift32);
        }
        if let Some(rh) = &mut self.row_hash {
            rh.reduce(drop);
        }
    }

    /// Compress a block with a binary-tree strategy, using persistent tables.
    ///
    /// `history` accumulates every byte seen in the frame (seeded once from
    /// the dict/window tail); positions index `history` directly and never
    /// renumber, so the DUBT's position-keyed slots and the `next_to_update`
    /// lazy-insertion cursor stay valid across blocks — no per-block
    /// allocation, zeroing, or window re-prefill.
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
            // Seed dict-region positions as an unsorted chain, exactly as the
            // standalone dict path does. Subsequent blocks need no prefill:
            // the tree already covers the window from earlier insertions.
            super::zstd_lazy::prefill_binary_tree(
                self.bt.as_mut().unwrap(),
                &self.history,
                dict_len,
                params,
            );
            self.bt_seeded = true;
        }

        let block = match params.strategy {
            Strategy::BtLazy2 => super::zstd_lazy::compress_btlazy2_dict_ext(
                &self.history,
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
                    &self.history,
                    dict_len,
                    params,
                    &rep,
                    self.bt.as_mut().unwrap(),
                    h3,
                )
            }
        };

        self.update_rep_offsets(&block.sequences);
        // `window` is only read to seed `history` on the first BT block or by
        // the non-BT combined-buffer path — skip maintaining it here.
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
}
