use crate::bit_io::BitWriter;
use alloc::vec::Vec;

pub(crate) struct FSEEncoder<'output, V: AsMut<Vec<u8>>> {
    pub(super) table: FSETable,
    writer: &'output mut BitWriter<V>,
}

impl<V: AsMut<Vec<u8>>> FSEEncoder<'_, V> {
    pub fn new(table: FSETable, writer: &mut BitWriter<V>) -> FSEEncoder<'_, V> {
        FSEEncoder { table, writer }
    }

    #[cfg(any(test, feature = "fuzz_exports"))]
    pub fn into_table(self) -> FSETable {
        self.table
    }

    /// Encodes the data using the provided table
    /// Writes
    /// * Table description
    /// * Encoded data
    /// * Last state index
    /// * Padding bits to fill up last byte
    #[cfg(any(test, feature = "fuzz_exports"))]
    pub fn encode(&mut self, data: &[u8]) {
        self.write_table();

        let mut state_idx = self.table.start_state_idx(data[data.len() - 1]);
        for x in data[0..data.len() - 1].iter().rev().copied() {
            let (next_idx, diff, nb) = self.table.encode_symbol(x, state_idx);
            self.writer.write_bits(diff as u64, nb);
            state_idx = next_idx;
        }
        self.writer
            .write_bits(state_idx as u64, self.acc_log() as usize);

        let bits_to_fill = self.writer.misaligned();
        if bits_to_fill == 0 {
            self.writer.write_bits(1u32, 8);
        } else {
            self.writer.write_bits(1u32, bits_to_fill);
        }
    }

    /// Encodes the data using the provided table but with two interleaved streams
    /// Writes
    /// * Table description
    /// * Encoded data with two interleaved states
    /// * Both Last state indexes
    /// * Padding bits to fill up last byte
    pub fn encode_interleaved(&mut self, data: &[u8]) {
        self.write_table();

        let mut state_1 = self.table.start_state_idx(data[data.len() - 1]);
        let mut state_2 = self.table.start_state_idx(data[data.len() - 2]);

        // The first two symbols are represented by the start states
        // Then encode the state transitions for two symbols at a time
        let mut idx = data.len() - 4;
        loop {
            {
                let x = data[idx + 1];
                let (next_idx, diff, nb) = self.table.encode_symbol(x, state_1);
                self.writer.write_bits(diff as u64, nb);
                state_1 = next_idx;
            }
            {
                let x = data[idx];
                let (next_idx, diff, nb) = self.table.encode_symbol(x, state_2);
                self.writer.write_bits(diff as u64, nb);
                state_2 = next_idx;
            }

            if idx < 2 {
                break;
            }
            idx -= 2;
        }

        // Determine if we have an even or odd number of symbols to encode
        // If odd we need to encode the last states transition and encode the final states in the flipped order
        if idx == 1 {
            let x = data[0];
            let (next_idx, diff, nb) = self.table.encode_symbol(x, state_1);
            self.writer.write_bits(diff as u64, nb);
            state_1 = next_idx;

            self.writer
                .write_bits(state_2 as u64, self.acc_log() as usize);
            self.writer
                .write_bits(state_1 as u64, self.acc_log() as usize);
        } else {
            self.writer
                .write_bits(state_1 as u64, self.acc_log() as usize);
            self.writer
                .write_bits(state_2 as u64, self.acc_log() as usize);
        }

        let bits_to_fill = self.writer.misaligned();
        if bits_to_fill == 0 {
            self.writer.write_bits(1u32, 8);
        } else {
            self.writer.write_bits(1u32, bits_to_fill);
        }
    }

    fn write_table(&mut self) {
        self.table.write_table(self.writer);
    }

    pub(super) fn acc_log(&self) -> u8 {
        self.table.acc_log()
    }
}

/// Per-symbol branchless O(1) FSE encoding parameters (16 bytes, power-of-2 stride).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SymEncode {
    /// Precomputed `((low_nb + 1) << 16) - (table_size + split)` so
    /// `nb = (state + delta_nb_bits) >> 16` without any branch.
    pub(super) delta_nb_bits: u32,
    /// Precomputed `offset - prob` so `slot = delta_find_state + (state >> nb)`
    /// maps both high-bit (`p..rounded_up`) and low-bit (`rounded_up..2*p`)
    /// ranges contiguously into `state_table[offset..offset + prob]`.
    pub(super) delta_find_state: i32,
    /// Normalized probability (`-1`, `0`, or `> 0`).
    pub(super) probability: i32,
    /// Initial encoded state (`table_size + table_idx`) for the first symbol.
    pub(super) start_state: u16,
}

#[derive(Debug, Clone)]
pub struct FSETable {
    /// Per-symbol O(1) encoding parameters, indexed by symbol byte.
    pub(super) syms: [SymEncode; 256],
    /// Compact hot-loop encoding table for sequence symbols `0..64`:
    /// low 32 bits = `delta_nb_bits`, high 32 bits = `delta_find_state as u32`.
    /// Fits in 512 bytes (8 cache lines) vs 4096 bytes for `syms`.
    pub(super) syms_fast: [u64; 64],
    /// Flat state table storing `table_size + table_idx` values, padded to at
    /// least 512 entries when `table_size <= 512` for bounds-check-free indexing.
    pub(super) state_table: Vec<u16>,
    /// Table size (`1 << acc_log`).
    pub(crate) table_size: usize,
    /// Accuracy log (`table_size.ilog2()`).
    pub(crate) acc_log_val: u8,
}

impl FSETable {
    /// Construct a zero-bit RLE pseudo-table (`acc_log == 0`, `table_size == 1`)
    /// for RFC 8878 `RLE_Mode` sequence sections where every sequence shares a
    /// single symbol code. `encode_state_512` emits 0 bits per transition and
    /// 0 final state bits with zero branches in the hot loop.
    pub(crate) fn new_rle(symbol: u8) -> Self {
        let mut syms = [SymEncode::default(); 256];
        syms[symbol as usize].probability = 1;
        Self {
            syms,
            syms_fast: [0u64; 64],
            state_table: alloc::vec![0u16; 512],
            table_size: 1,
            acc_log_val: 0,
        }
    }

    /// O(1) branchless FSE state transition on `table_idx` in `0..table_size`:
    /// returns `(next_table_idx, diff_bits, num_bits)`.
    #[inline(always)]
    pub(crate) fn encode_symbol(&self, symbol: u8, idx: usize) -> (usize, usize, usize) {
        let state = (self.table_size + idx) as u32;
        let info = &self.syms[symbol as usize];
        let nb = (state + info.delta_nb_bits) >> 16;
        let diff = (state & ((1u32 << nb) - 1)) as usize;
        let slot = (info.delta_find_state + (state >> nb) as i32) as usize;
        let next_idx = self.state_table[slot] as usize - self.table_size;
        (next_idx, diff, nb as usize)
    }

    /// Zero-branch, zero-bounds-check FSE transition operating directly on
    /// `state = table_size + table_idx` with a fixed `&[u16; 512]` state table
    /// (for all zstd sequence tables where `acc_log <= 9`, `table_size <= 512`,
    /// `symbol < 64`).
    #[inline(always)]
    pub(crate) fn encode_state_512(
        &self,
        symbol: u8,
        state: u32,
        st: &[u16; 512],
    ) -> (u32, u32, u32) {
        let packed = self.syms_fast[(symbol as usize) & 63];
        let delta_nb_bits = packed as u32;
        let delta_find_state = (packed >> 32) as i32;
        let nb = (state + delta_nb_bits) >> 16;
        let diff = state & ((1u32 << nb) - 1);
        let slot = (delta_find_state + (state >> nb) as i32) as usize;
        let next_state = st[slot & 511] as u32;
        (next_state, diff, nb)
    }

    /// Borrow the first 512 entries of `state_table` as a fixed array for
    /// bounds-check-free sequence encoding (`acc_log <= 9`).
    #[inline(always)]
    pub(crate) fn state_table_512(&self) -> &[u16; 512] {
        self.state_table[..512].try_into().unwrap()
    }

    /// Initial `state = table_size + table_idx` for `encode_state_512`.
    #[inline(always)]
    pub(crate) fn start_state(&self, symbol: u8) -> u32 {
        self.syms[symbol as usize].start_state as u32
    }

    #[inline(always)]
    pub(crate) fn start_state_idx(&self, symbol: u8) -> usize {
        self.syms[symbol as usize].start_state as usize - self.table_size
    }

    #[inline(always)]
    pub fn acc_log(&self) -> u8 {
        self.acc_log_val
    }

    /// Returns the probability assigned to the given symbol in this table.
    /// A probability of 0 means the symbol is not present.
    /// A probability of -1 means "less than 1" (very rare symbol).
    /// Positive values are the normalized count.
    #[inline(always)]
    pub(crate) fn symbol_probability(&self, symbol: u8) -> i32 {
        self.syms[symbol as usize].probability
    }

    /// Compute the exact serialized table description size in bits without
    /// allocating a temporary `Vec<u8>`.
    #[allow(dead_code)]
    pub(crate) fn table_description_bits(&self) -> usize {
        let mut bits = 4usize; // acc_log - 5
        let mut probability_counter = 0usize;
        let probability_sum = self.table_size;
        let mut prob_idx = 0usize;

        while probability_counter < probability_sum && prob_idx < self.syms.len() {
            let max_remaining_value = probability_sum - probability_counter + 1;
            let bits_to_write = max_remaining_value.ilog2() as usize + 1;
            let low_threshold = ((1usize << bits_to_write) - 1) - max_remaining_value;

            let prob = self.syms[prob_idx].probability;
            prob_idx += 1;
            let value = (prob + 1) as usize;
            if value < low_threshold {
                bits += bits_to_write - 1;
            } else {
                bits += bits_to_write;
            }

            if prob == -1 {
                probability_counter += 1;
            } else if prob > 0 {
                probability_counter += prob as usize;
            } else {
                let mut zeros = 0u8;
                while prob_idx < self.syms.len() && self.syms[prob_idx].probability == 0 {
                    zeros += 1;
                    prob_idx += 1;
                    if zeros == 3 {
                        bits += 2;
                        zeros = 0;
                    }
                }
                bits += 2;
            }
        }
        // Round up to byte boundary (matching `write_table`'s trailing alignment).
        bits.div_ceil(8) * 8
    }

    pub(crate) fn write_table<V: AsMut<Vec<u8>>>(&self, writer: &mut BitWriter<V>) {
        writer.write_bits(self.acc_log() - 5, 4);
        let mut probability_counter = 0usize;
        let probability_sum = 1 << self.acc_log();

        let mut prob_idx = 0;
        while probability_counter < probability_sum && prob_idx < self.syms.len() {
            let max_remaining_value = probability_sum - probability_counter + 1;
            let bits_to_write = max_remaining_value.ilog2() + 1;
            let low_threshold = ((1 << bits_to_write) - 1) - (max_remaining_value);
            let mask = (1 << (bits_to_write - 1)) - 1;

            let prob = self.syms[prob_idx].probability;
            prob_idx += 1;
            let value = (prob + 1) as u32;
            if value < low_threshold as u32 {
                writer.write_bits(value, bits_to_write as usize - 1);
            } else if value > mask {
                writer.write_bits(value + low_threshold as u32, bits_to_write as usize);
            } else {
                writer.write_bits(value, bits_to_write as usize);
            }

            if prob == -1 {
                probability_counter += 1;
            } else if prob > 0 {
                probability_counter += prob as usize;
            } else {
                let mut zeros = 0u8;
                while prob_idx < self.syms.len() && self.syms[prob_idx].probability == 0 {
                    zeros += 1;
                    prob_idx += 1;
                    if zeros == 3 {
                        writer.write_bits(3u8, 2);
                        zeros = 0;
                    }
                }
                writer.write_bits(zeros, 2);
            }
        }
        writer.write_bits(0u8, writer.misaligned());
    }
}

pub fn build_table_from_data(
    data: impl Iterator<Item = u8>,
    max_log: u8,
    avoid_0_numbit: bool,
) -> FSETable {
    let mut counts = [0; 256];
    let mut max_symbol = 0;
    for x in data {
        counts[x as usize] += 1;
    }
    for (idx, count) in counts.iter().copied().enumerate() {
        if count > 0 {
            max_symbol = idx;
        }
    }
    build_table_from_counts(&counts[..=max_symbol], max_log, avoid_0_numbit)
}

/// Compute the exact serialized FSE table description size in bits directly
/// from normalized probabilities (without constructing `FSETable`).
pub(crate) fn table_description_bits_from_probs(probs: &[i32], acc_log: u8) -> usize {
    let mut bits = 4usize; // acc_log - 5
    let mut probability_counter = 0usize;
    let probability_sum = 1usize << acc_log;
    let mut prob_idx = 0usize;

    while probability_counter < probability_sum && prob_idx < probs.len() {
        let max_remaining_value = probability_sum - probability_counter + 1;
        let bits_to_write = max_remaining_value.ilog2() as usize + 1;
        let low_threshold = ((1usize << bits_to_write) - 1) - max_remaining_value;

        let prob = probs[prob_idx];
        prob_idx += 1;
        let value = (prob + 1) as usize;
        if value < low_threshold {
            bits += bits_to_write - 1;
        } else {
            bits += bits_to_write;
        }

        if prob == -1 {
            probability_counter += 1;
        } else if prob > 0 {
            probability_counter += prob as usize;
        } else {
            let mut zeros = 0u8;
            while prob_idx < probs.len() && probs[prob_idx] == 0 {
                zeros += 1;
                prob_idx += 1;
                if zeros == 3 {
                    bits += 2;
                    zeros = 0;
                }
            }
            bits += 2;
        }
    }
    bits.div_ceil(8) * 8
}

/// Normalize symbol counts into `probs_out` (same length as `counts`) on the
/// stack and return `acc_log`, without allocating or building `FSETable`.
pub(crate) fn normalize_counts_into(
    counts: &[usize],
    max_log: u8,
    avoid_0_numbit: bool,
    probs: &mut [i32],
) -> u8 {
    probs.fill(0);
    let mut total = 0usize;
    let mut distinct = 0usize;
    let mut max_idx = 0usize;
    let mut max_count = 0usize;
    for (idx, &count) in counts.iter().enumerate() {
        if count > 0 {
            total += count;
            distinct += 1;
            if count > max_count {
                max_count = count;
                max_idx = idx;
            }
        }
    }
    assert!(total > 0);

    // Choose accuracy log proportional to input count and symbol diversity,
    // bounded to [5, min(max_log, 15)] so `2 * table_size <= 65536` fits in u16.
    let max_log = max_log.min(15);
    let min_log = if distinct <= 1 {
        5u8
    } else {
        (distinct.next_power_of_two().ilog2() as u8).max(5)
    };
    let mut acc_log = max_log.max(min_log);
    while acc_log > min_log && (1usize << acc_log) > (total >> 2).max(distinct * 2) {
        acc_log -= 1;
    }
    acc_log = acc_log.min(max_log).max(5);
    let table_size = 1usize << acc_log;

    if distinct <= 1 {
        probs[max_idx] = table_size as i32;
    } else {
        let half_total = (total as u64) >> 1;
        let ts64 = table_size as u64;
        let tot64 = total as u64;
        let mut sum = 0usize;
        for (idx, &count) in counts.iter().enumerate() {
            if count > 0 {
                let p = (((count as u64) * ts64 + half_total) / tot64).max(1) as i32;
                probs[idx] = p;
                sum += p as usize;
            }
        }

        if sum < table_size {
            probs[max_idx] += (table_size - sum) as i32;
        } else if sum > table_size {
            let mut excess = (sum - table_size) as i32;
            if probs[max_idx] > excess + 1 {
                probs[max_idx] -= excess;
            } else {
                while excess > 0 {
                    let mut best_i = 0;
                    let mut best_p = 1;
                    for (i, &p) in probs.iter().enumerate() {
                        if p > best_p {
                            best_p = p;
                            best_i = i;
                        }
                    }
                    let dec = ((best_p - 1) / 2).max(1).min(excess);
                    probs[best_i] -= dec;
                    excess -= dec;
                }
            }
        }
    }

    let half = 1i32 << (acc_log - 1);
    if avoid_0_numbit && probs[max_idx] > half {
        let redistribute = probs[max_idx] - half;
        probs[max_idx] = half;
        if let Some((second_i, _)) = probs
            .iter()
            .enumerate()
            .filter(|&(i, &p)| i != max_idx && p > 0)
            .max_by_key(|&(_, &p)| p)
        {
            probs[second_i] += redistribute;
            debug_assert!(probs[second_i] <= half);
        } else if let Some(dummy) = probs.iter_mut().find(|x| **x == 0) {
            *dummy = redistribute;
        } else {
            probs[max_idx] += redistribute;
        }
    }

    acc_log
}

pub(crate) fn build_table_from_counts(
    counts: &[usize],
    max_log: u8,
    avoid_0_numbit: bool,
) -> FSETable {
    let mut probs = [0i32; 256];
    let probs = &mut probs[..counts.len()];
    let acc_log = normalize_counts_into(counts, max_log, avoid_0_numbit, probs);
    build_table_from_probabilities(probs, acc_log)
}

/// Build a dictionary FSE table over `0..counts.len()` where every symbol has
/// non-zero probability: unseen symbols (`count == 0`) receive probability `-1`
/// ("less than 1") so any future frame can legally reuse the table via Repeat mode.
pub(crate) fn build_dict_table_from_counts(counts: &[usize], max_log: u8) -> FSETable {
    assert!(!counts.is_empty() && counts.len() <= 256);
    let max_log = max_log.clamp(5, 15);
    let n_syms = counts.len();
    let min_log = (n_syms.next_power_of_two().ilog2() as u8).max(5);
    let acc_log = max_log.max(min_log);
    let table_size = 1usize << acc_log;
    assert!(table_size >= n_syms);

    let mut probs = [0i32; 256];
    let probs = &mut probs[..n_syms];

    let mut total: u64 = 0;
    let mut unseen = 0usize;
    let mut max_idx = 0usize;
    let mut max_count = 0usize;
    for (idx, &c) in counts.iter().enumerate() {
        if c == 0 {
            probs[idx] = -1;
            unseen += 1;
        } else {
            total += c as u64;
            if c > max_count {
                max_count = c;
                max_idx = idx;
            }
        }
    }

    if total == 0 {
        // Uniform fallback when no sequences were observed.
        let base = (table_size / n_syms) as i32;
        let rem = table_size % n_syms;
        for (i, p) in probs.iter_mut().enumerate() {
            *p = base + i32::from(i < rem);
        }
        return build_table_from_probabilities(probs, acc_log);
    }

    let avail = table_size - unseen;
    let half_total = total >> 1;
    let mut pos_sum = 0usize;
    for (idx, &c) in counts.iter().enumerate() {
        if c > 0 {
            let p = (((c as u64) * (avail as u64) + half_total) / total).max(1) as i32;
            probs[idx] = p;
            pos_sum += p as usize;
        }
    }

    if pos_sum < avail {
        probs[max_idx] += (avail - pos_sum) as i32;
    } else if pos_sum > avail {
        let mut excess = (pos_sum - avail) as i32;
        if probs[max_idx] > excess + 1 {
            probs[max_idx] -= excess;
        } else {
            while excess > 0 {
                let mut best_i = 0;
                let mut best_p = 1;
                for (i, &p) in probs.iter().enumerate() {
                    if p > best_p {
                        best_p = p;
                        best_i = i;
                    }
                }
                let dec = ((best_p - 1) / 2).max(1).min(excess);
                probs[best_i] -= dec;
                excess -= dec;
            }
        }
    }

    build_table_from_probabilities(probs, acc_log)
}

pub(crate) fn build_table_from_probabilities(probs: &[i32], acc_log: u8) -> FSETable {
    let table_size = 1usize << acc_log;
    let mut syms = [SymEncode::default(); 256];
    // Pad small tables to 512 entries so sequence encoding can index `&[u16; 512]`
    // with `& 511` and zero bounds checks.
    let mut state_table = alloc::vec![0u16; table_size.max(512)];

    // Step 1: assign each table index 0..table_size to its symbol in O(table_size).
    let mut sym_at_stack = [0u8; 512];
    let mut sym_at_heap: Vec<u8>;
    let sym_at: &mut [u8] = if table_size <= 512 {
        &mut sym_at_stack[..table_size]
    } else {
        sym_at_heap = alloc::vec![0u8; table_size];
        &mut sym_at_heap
    };

    // Distribute -1 symbols at the top of the table.
    let mut negative_idx = table_size - 1;
    for (symbol, &prob) in probs.iter().enumerate() {
        if prob == -1 {
            sym_at[negative_idx] = symbol as u8;
            syms[symbol].probability = -1;
            negative_idx = negative_idx.wrapping_sub(1);
        }
    }

    // Distribute positive-probability symbols using the FSE step formula.
    let mut idx = 0usize;
    let high_threshold = negative_idx;
    let has_neg = negative_idx < table_size - 1;
    for (symbol, &prob) in probs.iter().enumerate() {
        if prob <= 0 {
            continue;
        }
        syms[symbol].probability = prob;
        for _ in 0..prob {
            sym_at[idx] = symbol as u8;
            idx = next_position(idx, table_size);
            if has_neg {
                while idx > high_threshold {
                    idx = next_position(idx, table_size);
                }
            }
        }
    }

    // Step 2: compute per-symbol prefix offsets and branchless transition metadata.
    let mut syms_fast = [0u64; 64];
    let mut sym_offset = [0u32; 256];
    let mut offset = 0u32;
    let ts32 = table_size as u32;
    for (symbol, &prob) in probs.iter().enumerate() {
        if prob == 0 {
            continue;
        }
        sym_offset[symbol] = offset;
        if prob == -1 {
            syms[symbol].delta_nb_bits = ((acc_log as u32) << 16) - ts32;
            syms[symbol].delta_find_state = offset as i32 - 1;
            offset += 1;
        } else {
            let p = prob as u32;
            let prob_log = if p.is_power_of_two() {
                p.ilog2()
            } else {
                p.ilog2() + 1
            };
            let rounded_up = 1u32 << prob_log;
            let double_states = rounded_up - p;
            let single_states = p - double_states;
            let low_nb = (acc_log - prob_log as u8) as u32;
            let split = single_states << low_nb;

            syms[symbol].delta_nb_bits = ((low_nb + 1) << 16) - (ts32 + split);
            syms[symbol].delta_find_state = offset as i32 - p as i32;
            offset += p;
        }
        if symbol < 64 {
            syms_fast[symbol] = (syms[symbol].delta_nb_bits as u64)
                | ((syms[symbol].delta_find_state as u32 as u64) << 32);
        }
    }
    debug_assert_eq!(offset as usize, table_size);

    // Step 3: single linear scan over `sym_at[0..table_size]` places every
    // `table_size + table_idx` directly at `sym_offset[s] + k` (zero sorting,
    // zero branching: double-states naturally occupy `[offset..offset+dbl)` and
    // single-states occupy `[offset+dbl..offset+p)`).
    let mut cursor = sym_offset;
    for (table_idx, &sym) in sym_at.iter().enumerate() {
        let s = sym as usize;
        let slot = cursor[s] as usize;
        cursor[s] = (slot + 1) as u32;
        state_table[slot] = (table_size + table_idx) as u16;
    }

    for (symbol, &prob) in probs.iter().enumerate() {
        if prob != 0 {
            syms[symbol].start_state = state_table[sym_offset[symbol] as usize];
        }
    }

    FSETable {
        syms,
        syms_fast,
        state_table,
        table_size,
        acc_log_val: acc_log,
    }
}

/// Calculate the position of the next entry of the table given the current
/// position and size of the table.
fn next_position(mut p: usize, table_size: usize) -> usize {
    p += (table_size >> 1) + (table_size >> 3) + 3;
    p &= table_size - 1;
    p
}

const ML_DIST: &[i32] = &[
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

const LL_DIST: &[i32] = &[
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];

const OF_DIST: &[i32] = &[
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

pub(crate) fn default_ml_table() -> FSETable {
    build_table_from_probabilities(ML_DIST, 6)
}

pub(crate) fn default_ll_table() -> FSETable {
    build_table_from_probabilities(LL_DIST, 6)
}

pub(crate) fn default_of_table() -> FSETable {
    build_table_from_probabilities(OF_DIST, 5)
}
