use alloc::vec::Vec;

use crate::{
    bit_io::BitWriter,
    fse::fse_encoder::{self, FSETable},
};

/// Maximum Huffman code bit length allowed by the Zstandard specification.
const MAX_HUFF_BITS: usize = 11;

pub(crate) struct HuffmanEncoder<'output, 'table, V: AsMut<Vec<u8>>> {
    table: &'table HuffmanTable,
    writer: &'output mut BitWriter<V>,
}

impl<V: AsMut<Vec<u8>>> HuffmanEncoder<'_, '_, V> {
    pub fn new<'o, 't>(
        table: &'t HuffmanTable,
        writer: &'o mut BitWriter<V>,
    ) -> HuffmanEncoder<'o, 't, V> {
        HuffmanEncoder { table, writer }
    }

    /// Encodes the data using the provided table
    /// Writes
    /// * Table description
    /// * Encoded data
    /// * Padding bits to fill up last byte
    #[cfg(any(test, feature = "fuzz_exports"))]
    pub fn encode(&mut self, data: &[u8], with_table: bool) {
        let ok = self.try_encode(data, with_table);
        assert!(ok, "Huffman table description exceeded 127 bytes");
    }

    /// Fallible variant of [`Self::encode`]; returns `false` if the weight
    /// header cannot be represented in `< 128` bytes.
    #[cfg(any(test, feature = "fuzz_exports"))]
    pub fn try_encode(&mut self, data: &[u8], with_table: bool) -> bool {
        let mut scratch = Vec::new();
        let mut fse_scratch = FSETable::empty();
        self.try_encode_with_scratch(data, with_table, &mut scratch, &mut fse_scratch)
    }

    /// Like [`Self::try_encode`], writing the bitstream into a persistent
    /// never-shrinking `scratch` buffer and reusing `fse_scratch` for weight encoding.
    pub fn try_encode_with_scratch(
        &mut self,
        data: &[u8],
        with_table: bool,
        scratch: &mut Vec<u8>,
        fse_scratch: &mut FSETable,
    ) -> bool {
        if with_table && !self.write_table(fse_scratch) {
            return false;
        }
        Self::encode_stream_with_scratch(self.table, self.writer, data, scratch);
        true
    }

    /// Encodes the data using the provided table in 4 concatenated streams
    /// Writes
    /// * Table description
    /// * Jumptable
    /// * Encoded data in 4 streams, each padded to fill the last byte
    #[allow(dead_code)]
    pub fn encode4x(&mut self, data: &[u8], with_table: bool) {
        let ok = self.try_encode4x(data, with_table);
        assert!(ok, "Huffman 4-stream encode exceeded format limits");
    }

    /// Fallible variant of [`Self::encode4x`]; returns `false` if the weight
    /// table or any stream size exceeds zstd format limits.
    #[allow(dead_code)]
    pub fn try_encode4x(&mut self, data: &[u8], with_table: bool) -> bool {
        let mut scratch = Vec::new();
        let mut fse_scratch = FSETable::empty();
        self.try_encode4x_with_scratch(data, with_table, &mut scratch, &mut fse_scratch)
    }

    /// Like [`Self::try_encode4x`], reusing `scratch` across all 4 streams and
    /// `fse_scratch` across blocks without per-block allocations or re-zeroing.
    #[inline(never)]
    pub fn try_encode4x_with_scratch(
        &mut self,
        data: &[u8],
        with_table: bool,
        scratch: &mut Vec<u8>,
        fse_scratch: &mut FSETable,
    ) -> bool {
        assert!(data.len() >= 4);

        // Split data in 4 equally sized parts (the last one might be a bit smaller than the rest)
        let split_size = data.len().div_ceil(4);
        let src1 = &data[..split_size];
        let src2 = &data[split_size..split_size * 2];
        let src3 = &data[split_size * 2..split_size * 3];
        let src4 = &data[split_size * 3..];

        // Write table description
        if with_table && !self.write_table(fse_scratch) {
            return false;
        }

        // Reserve space for the jump table, will be changed later
        let size_idx = self.writer.index();
        self.writer.write_bits(0u16, 16);
        self.writer.write_bits(0u16, 16);
        self.writer.write_bits(0u16, 16);

        // Write the 4 streams, noting the sizes of the encoded streams
        let index_before = self.writer.index();
        Self::encode_stream_with_scratch(self.table, self.writer, src1, scratch);
        let size1 = (self.writer.index() - index_before) / 8;

        let index_before = self.writer.index();
        Self::encode_stream_with_scratch(self.table, self.writer, src2, scratch);
        let size2 = (self.writer.index() - index_before) / 8;

        let index_before = self.writer.index();
        Self::encode_stream_with_scratch(self.table, self.writer, src3, scratch);
        let size3 = (self.writer.index() - index_before) / 8;

        Self::encode_stream_with_scratch(self.table, self.writer, src4, scratch);

        if size1 > u16::MAX as usize || size2 > u16::MAX as usize || size3 > u16::MAX as usize {
            return false;
        }

        // Update the jumptable with the real sizes
        self.writer.change_bits(size_idx, size1 as u64, 16);
        self.writer.change_bits(size_idx + 16, size2 as u64, 16);
        self.writer.change_bits(size_idx + 32, size3 as u64, 16);
        true
    }

    /// Encode one stream in reverse into a local scratch buffer, avoiding any
    /// per-block `memset` zero-fill once `scratch` reaches high-water mark.
    fn encode_stream_with_scratch<VV: AsMut<Vec<u8>>>(
        table: &HuffmanTable,
        writer: &mut BitWriter<VV>,
        data: &[u8],
        scratch: &mut Vec<u8>,
    ) {
        // Max 11 bits/symbol => `len * 11 / 8 + 16` <= `len + len/2 + 16`.
        let max_bytes = data.len() + (data.len() >> 1) + 16;
        if scratch.len() < max_bytes {
            scratch.resize(max_bytes, 0);
        }
        let p = huff_encode_stream_to_buf(&table.codes, data, &mut scratch[..max_bytes]);
        writer.append_bytes(&scratch[..p]);
    }

    pub(super) fn weights(&self) -> ([u8; 256], usize) {
        let max = self.table.max_bits;
        let len = self.table.len;
        let mut out = [0u8; 256];
        for (dst, &(_, nb)) in out[..len].iter_mut().zip(self.table.codes[..len].iter()) {
            *dst = if nb == 0 { 0 } else { max - nb + 1 };
        }
        (out, len)
    }

    fn write_direct_weights(&mut self, weights: &[u8]) {
        self.writer.write_bits(weights.len() as u8 + 127, 8);
        let (pairs, remainder) = weights.as_chunks::<2>();
        for pair in pairs {
            let weight1 = pair[0];
            let weight2 = pair[1];
            debug_assert!(weight1 < 16);
            debug_assert!(weight2 < 16);
            self.writer.write_bits(weight2, 4);
            self.writer.write_bits(weight1, 4);
        }
        if !remainder.is_empty() {
            let weight = remainder[0];
            debug_assert!(weight < 16);
            self.writer.write_bits(weight << 4, 8);
        }
    }

    #[inline(never)]
    fn write_table(&mut self, fse_scratch: &mut FSETable) -> bool {
        let (weights_buf, len) = self.weights();
        // Do not encode the last symbol's weight; the decoder infers it from Kraft sum.
        let weights = &weights_buf[..len - 1];
        if weights.len() <= 16 {
            self.write_direct_weights(weights);
            return true;
        }
        let reset_idx = self.writer.index();
        self.writer.write_bits(0u8, 8);
        let idx_before = self.writer.index();
        // Huffman weights are bounded by `MAX_HUFF_BITS = 11` (< 16), so count
        // and normalize directly in 16-entry stack arrays and reuse `fse_scratch`.
        let mut counts = [0usize; 16];
        let mut max_sym = 0usize;
        for &w in weights {
            let s = (w as usize) & 15;
            counts[s] += 1;
            if s > max_sym {
                max_sym = s;
            }
        }
        let mut probs = [0i32; 16];
        let probs_slice = &mut probs[..=max_sym];
        let acc_log = fse_encoder::normalize_counts_into(&counts[..=max_sym], 6, true, probs_slice);
        fse_encoder::build_table_from_probabilities_into(fse_scratch, probs_slice, acc_log);
        fse_encoder::encode_interleaved_with_table(fse_scratch, self.writer, weights);
        let encoded_len = (self.writer.index() - idx_before) / 8;
        // If direct 4-bit encoding is valid (<= 128 weights) and no larger than
        // FSE (or if FSE reached >= 128 bytes), emit direct weights instead.
        if weights.len() <= 128 && (encoded_len >= 128 || weights.len().div_ceil(2) <= encoded_len)
        {
            self.writer.reset_to(reset_idx);
            self.write_direct_weights(weights);
            return true;
        }
        if encoded_len >= 128 {
            self.writer.reset_to(reset_idx);
            return false;
        }
        self.writer.change_bits(reset_idx, encoded_len as u64, 8);
        true
    }
}

/// Reverse-encode a single Huffman stream into `out` using a 4-symbol unrolled
/// bit accumulator, returning the number of bytes written (`<= out.len()`).
/// Compiled with BMI2/AVX2 via `#[archmage::autoversion]` when `simd` is enabled.
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
fn huff_encode_stream_to_buf(codes: &[(u16, u8); 256], data: &[u8], out: &mut [u8]) -> usize {
    let mut acc: u64 = 0;
    let mut bits: u32 = 0;
    let mut p: usize = 0;

    // Main 4-symbol unrolled reverse loop: `bits` starts <= 7 and 4 codes
    // add at most 4 * 11 = 44 bits, so `bits <= 51 < 64` without branching.
    let mut rem = data.len();
    while rem >= 4 {
        rem -= 4;
        let w = u32::from_le_bytes(data[rem..rem + 4].try_into().unwrap());
        let (c3, b3) = codes[(w >> 24) as usize];
        let (c2, b2) = codes[((w >> 16) & 0xFF) as usize];
        let (c1, b1) = codes[((w >> 8) & 0xFF) as usize];
        let (c0, b0) = codes[(w & 0xFF) as usize];
        debug_assert!(b3 > 0 && b2 > 0 && b1 > 0 && b0 > 0);
        acc |= (c3 as u64) << bits;
        bits += b3 as u32;
        acc |= (c2 as u64) << bits;
        bits += b2 as u32;
        acc |= (c1 as u64) << bits;
        bits += b1 as u32;
        acc |= (c0 as u64) << bits;
        bits += b0 as u32;

        out[p..p + 8].copy_from_slice(&acc.to_le_bytes());
        let n = (bits >> 3) as usize;
        p += n;
        acc >>= n << 3;
        bits &= 7;
    }

    // Remaining 0..=3 symbols: `bits <= 7 + 33 = 40`.
    while rem > 0 {
        rem -= 1;
        let (c, b) = codes[data[rem] as usize];
        debug_assert!(b > 0);
        acc |= (c as u64) << bits;
        bits += b as u32;
    }

    // Sentinel 1-bit + zero-pad to next byte boundary (if already
    // byte-aligned, appends a full 0x01 byte, matching BitWriter).
    let fill = 8 - (bits & 7);
    acc |= 1u64 << bits;
    bits += fill;
    let n = (bits >> 3) as usize;
    out[p..p + 8].copy_from_slice(&acc.to_le_bytes());
    p += n;
    p
}

#[derive(Clone)]
pub struct HuffmanTable {
    /// Indexed by symbol (`0..256`). Values are `(code, num_bits)` with the code
    /// stored in the lower `num_bits` bits (`num_bits <= 11`, `0` = unused).
    codes: [(u16, u8); 256],
    /// `max_symbol + 1` (number of entries up to the highest used symbol).
    len: usize,
    /// Maximum code bit length across all present symbols (`1..=11`).
    max_bits: u8,
}

impl HuffmanTable {
    #[cfg(any(test, feature = "fuzz_exports"))]
    pub fn build_from_data(data: &[u8]) -> Self {
        let mut counts = [0u32; 256];
        crate::encoding::simd::histogram(data, &mut counts);
        let mut max_sym = 0usize;
        for (i, &c) in counts.iter().enumerate() {
            if c > 0 {
                max_sym = i;
            }
        }
        Self::build_from_counts_u32(&counts[..=max_sym])
    }

    #[cfg(any(test, feature = "fuzz_exports"))]
    pub fn build_from_counts(counts: &[usize]) -> Self {
        assert!(counts.len() <= 256);
        let mut counts32 = [0u32; 256];
        for (dst, &c) in counts32[..counts.len()].iter_mut().zip(counts.iter()) {
            *dst = c.min(u32::MAX as usize) as u32;
        }
        Self::build_from_counts_u32(&counts32[..counts.len()])
    }

    /// Compact Ciura-gap Shellsort for small `u64` arrays (`<= 256`), kept
    /// out-of-line so LLVM never unrolls gap passes or pulls `slice::sort`.
    #[inline(never)]
    fn sort_u64_small(arr: &mut [u64]) {
        const GAPS: [usize; 6] = [132, 57, 23, 10, 4, 1];
        let n = arr.len();
        let mut gi = 0usize;
        while gi < GAPS.len() {
            let gap = GAPS[gi];
            let mut i = gap;
            while i < n {
                let v = arr[i];
                let mut j = i;
                while j >= gap && arr[j - gap] > v {
                    arr[j] = arr[j - gap];
                    j -= gap;
                }
                arr[j] = v;
                i += 1;
            }
            gi += 1;
        }
    }

    /// Build sorted packed `(count << 8) | sym` leaves and unconstrained
    /// two-queue Huffman tree depths (shared between `build_from_counts_u32`
    /// and `build_optimal_from_counts_u32`).
    #[inline(never)]
    fn build_unconstrained_huffman(counts: &[u32]) -> ([u64; 256], usize, [u8; 512]) {
        assert!(counts.len() <= 256);
        let mut leaves = [0u64; 256];
        let mut n = 0usize;
        for (sym, &c) in counts.iter().enumerate() {
            if c > 0 {
                leaves[n] = ((c as u64) << 8) | (sym as u64);
                n += 1;
            }
        }
        assert!(n >= 2, "Huffman table requires at least 2 distinct symbols");

        Self::sort_u64_small(&mut leaves[..n]);

        // Two-queue Huffman tree construction over 2*n - 1 nodes (0..n = leaves,
        // n..2*n-1 = internal nodes). Both queues stay monotonically sorted.
        let mut node_weight = [0u64; 512];
        let mut parent = [0u16; 512];
        let mut leaf_idx = 0usize;
        let mut int_idx = n;

        for p in n..(2 * n - 1) {
            let (a, wa) = if leaf_idx < n
                && (int_idx == p || (leaves[leaf_idx] >> 8) <= node_weight[int_idx])
            {
                let idx = leaf_idx;
                leaf_idx += 1;
                (idx, leaves[idx] >> 8)
            } else {
                let idx = int_idx;
                int_idx += 1;
                (idx, node_weight[idx])
            };

            let (b, wb) = if leaf_idx < n
                && (int_idx == p || (leaves[leaf_idx] >> 8) <= node_weight[int_idx])
            {
                let idx = leaf_idx;
                leaf_idx += 1;
                (idx, leaves[idx] >> 8)
            } else {
                let idx = int_idx;
                int_idx += 1;
                (idx, node_weight[idx])
            };

            node_weight[p] = wa + wb;
            parent[a] = p as u16;
            parent[b] = p as u16;
        }

        // Compute depths in a single backward pass from root.
        let root = 2 * n - 2;
        let mut depth = [0u8; 512];
        for i in (0..root).rev() {
            depth[i] = depth[parent[i] as usize] + 1;
        }

        (leaves, n, depth)
    }

    #[inline(never)]
    fn finish_from_sym_bits(sym_bits: &[u8; 256], len: usize, max_bits: usize) -> Self {
        let mut weights = [0u8; 256];
        for sym in 0..len {
            let nb = sym_bits[sym];
            if nb > 0 {
                weights[sym] = (max_bits as u8) + 1 - nb;
            }
        }
        Self::build_from_weights_u8(&weights[..len], max_bits as u8)
    }

    /// Build a frequency-optimal length-limited (`<= 11` bits) canonical
    /// Huffman table directly from symbol counts with zero heap allocations.
    #[inline(never)]
    pub(crate) fn build_from_counts_u32(counts: &[u32]) -> Self {
        let (leaves, n, depth) = Self::build_unconstrained_huffman(counts);

        let raw_max = depth[0] as usize;
        let mut sym_bits = [0u8; 256];
        let max_bits: usize;

        if raw_max <= MAX_HUFF_BITS {
            max_bits = raw_max;
            for i in 0..n {
                sym_bits[(leaves[i] & 0xFF) as usize] = depth[i];
            }
        } else {
            // Length-limit to MAX_HUFF_BITS (11) while maintaining exact Kraft sum 2^11.
            max_bits = MAX_HUFF_BITS;
            let mut bl_count = [0u16; MAX_HUFF_BITS + 1];
            for &d in &depth[..n] {
                let clamped = (d as usize).min(MAX_HUFF_BITS);
                bl_count[clamped] += 1;
            }
            let target: i32 = 1 << MAX_HUFF_BITS;
            let mut kraft: i32 = 0;
            for (b, &cnt) in bl_count.iter().enumerate().skip(1) {
                kraft += (cnt as i32) << (MAX_HUFF_BITS - b);
            }

            // Demote deepest available non-max symbols until Kraft sum <= target.
            while kraft > target {
                for b in (1..MAX_HUFF_BITS).rev() {
                    if bl_count[b] > 0 {
                        bl_count[b] -= 1;
                        bl_count[b + 1] += 1;
                        kraft -= 1 << (MAX_HUFF_BITS - b - 1);
                        break;
                    }
                }
            }

            // Promote shortest affordable symbols if demotion overshot target.
            while kraft < target {
                let deficit = target - kraft;
                for b in 2..=MAX_HUFF_BITS {
                    let gain = 1 << (MAX_HUFF_BITS - b);
                    if bl_count[b] > 0 && gain <= deficit {
                        bl_count[b] -= 1;
                        bl_count[b - 1] += 1;
                        kraft += gain;
                        break;
                    }
                }
            }
            debug_assert_eq!(kraft, target);

            // Assign lengths in ascending frequency order: rarest get longest codes.
            let mut leaf_pos = 0usize;
            for b in (1..=MAX_HUFF_BITS).rev() {
                for _ in 0..bl_count[b] {
                    sym_bits[(leaves[leaf_pos] & 0xFF) as usize] = b as u8;
                    leaf_pos += 1;
                }
            }
            debug_assert_eq!(leaf_pos, n);
        }

        Self::finish_from_sym_bits(&sym_bits, counts.len(), max_bits)
    }

    /// Build a globally optimal length-limited (`<= 11` bits) canonical Huffman
    /// table using exact Package-Merge (Larmore-Hirschberg 1990).
    ///
    /// Used for dictionary training where all 256 byte values have non-zero
    /// floor counts and exact length-limited optimality avoids pushing real
    /// medium-frequency symbols down to 11 bits.
    #[inline(never)]
    pub(crate) fn build_optimal_from_counts_u32(counts: &[u32]) -> Self {
        let (leaves, n, depth) = Self::build_unconstrained_huffman(counts);

        let raw_max = depth[0] as usize;
        let mut sym_bits = [0u8; 256];
        let max_bits: usize;

        if raw_max <= MAX_HUFF_BITS {
            max_bits = raw_max;
            for i in 0..n {
                sym_bits[(leaves[i] & 0xFF) as usize] = depth[i];
            }
        } else {
            max_bits = MAX_HUFF_BITS;
            let mut prev_w = [0u64; 512];
            let mut cur_w = [0u64; 512];
            let mut pkg_w = [0u64; 256];
            let mut is_leaf = [[false; 512]; MAX_HUFF_BITS];

            for i in 0..n {
                prev_w[i] = leaves[i] >> 8;
                is_leaf[0][i] = true;
            }
            let mut prev_len = n;

            for level_flags in &mut is_leaf[1..MAX_HUFF_BITS] {
                let num_pkgs = prev_len / 2;
                for j in 0..num_pkgs {
                    pkg_w[j] = prev_w[2 * j].saturating_add(prev_w[2 * j + 1]);
                }

                let mut li = 0usize;
                let mut pi = 0usize;
                let mut out_len = 0usize;
                while li < n && pi < num_pkgs {
                    let lw = leaves[li] >> 8;
                    if lw < pkg_w[pi] {
                        cur_w[out_len] = lw;
                        level_flags[out_len] = true;
                        li += 1;
                    } else {
                        cur_w[out_len] = pkg_w[pi];
                        level_flags[out_len] = false;
                        pi += 1;
                    }
                    out_len += 1;
                }
                while li < n {
                    cur_w[out_len] = leaves[li] >> 8;
                    level_flags[out_len] = true;
                    li += 1;
                    out_len += 1;
                }
                while pi < num_pkgs {
                    cur_w[out_len] = pkg_w[pi];
                    level_flags[out_len] = false;
                    pi += 1;
                    out_len += 1;
                }

                prev_w[..out_len].copy_from_slice(&cur_w[..out_len]);
                prev_len = out_len;
            }

            let mut take = 2 * n - 2;
            debug_assert!(take <= prev_len);
            let mut leaf_bits = [0u8; 256];
            for level in (0..MAX_HUFF_BITS).rev() {
                let mut num_leaves = 0usize;
                let mut num_pkgs = 0usize;
                for &flag in &is_leaf[level][..take] {
                    if flag {
                        num_leaves += 1;
                    } else {
                        num_pkgs += 1;
                    }
                }
                for b in &mut leaf_bits[..num_leaves] {
                    *b += 1;
                }
                take = 2 * num_pkgs;
            }

            for i in 0..n {
                debug_assert!(leaf_bits[i] >= 1 && leaf_bits[i] <= MAX_HUFF_BITS as u8);
                sym_bits[(leaves[i] & 0xFF) as usize] = leaf_bits[i];
            }
        }

        Self::finish_from_sym_bits(&sym_bits, counts.len(), max_bits)
    }

    #[cfg(any(test, feature = "fuzz_exports"))]
    pub fn build_from_weights(weights: &[usize]) -> Self {
        assert!(weights.len() <= 256);
        let mut weight_sum = 0usize;
        let mut w_u8 = [0u8; 256];
        for (i, &w) in weights.iter().enumerate() {
            if w > 0 {
                weight_sum += 1usize << (w - 1);
                w_u8[i] = w as u8;
            }
        }
        if !weight_sum.is_power_of_two() {
            panic!("This is an internal error");
        }
        let max_num_bits = (highest_bit_set(weight_sum) - 1) as u8;
        Self::build_from_weights_u8(&w_u8[..weights.len()], max_num_bits)
    }

    /// Serialize this Huffman table's RFC 8878 weight description (1-byte header
    /// plus FSE-compressed or direct 4-bit weights). Returns `None` if the weight
    /// description cannot fit in `< 128` bytes.
    pub(crate) fn write_table_bytes(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(128);
        let mut writer = BitWriter::from(&mut out);
        let mut fse_scratch = FSETable::empty();
        let mut enc = HuffmanEncoder::new(self, &mut writer);
        if !enc.write_table(&mut fse_scratch) {
            return None;
        }
        writer.flush();
        Some(out)
    }

    /// Sum the exact Huffman bit cost of encoding `data` directly without
    /// building a 256-bin histogram. Returns `None` if any byte has zero weight.
    #[inline]
    pub(crate) fn estimate_bits_slice(&self, data: &[u8]) -> Option<usize> {
        let mut bits = 0usize;
        for &b in data {
            let nb = self.codes[b as usize].1;
            if nb == 0 {
                return None;
            }
            bits += nb as usize;
        }
        Some(bits)
    }

    /// Assign zstd canonical Huffman codes in ascending `(weight, symbol)` order
    /// using bucket counts (zero sorting, zero heap allocation).
    pub(crate) fn build_from_weights_u8(weights: &[u8], max_num_bits: u8) -> Self {
        let mut rank_count = [0u32; MAX_HUFF_BITS + 2];
        for &w in weights {
            if w > 0 {
                rank_count[w as usize] += 1;
            }
        }

        let mut next_code = [0u32; MAX_HUFF_BITS + 2];
        let mut code = 0u32;
        for w in 1..=(max_num_bits as usize) {
            next_code[w] = code;
            code = (code + rank_count[w]) >> 1;
        }

        let mut codes = [(0u16, 0u8); 256];
        for (sym, &w) in weights.iter().enumerate() {
            if w > 0 {
                let c = next_code[w as usize];
                next_code[w as usize] = c + 1;
                let nb = max_num_bits - w + 1;
                codes[sym] = (c as u16, nb);
            }
        }

        HuffmanTable {
            codes,
            len: weights.len(),
            max_bits: max_num_bits,
        }
    }

    /// Compute exact encoded payload bit count for `counts[..=max_sym]` using
    /// this table, or `None` if any present symbol is absent from the table.
    #[inline]
    pub(crate) fn estimate_bits(&self, counts: &[u32; 256], max_sym: usize) -> Option<usize> {
        let mut total = 0usize;
        for (&c, &(_, nb)) in counts[..=max_sym].iter().zip(&self.codes[..=max_sym]) {
            if c > 0 {
                if nb == 0 {
                    return None;
                }
                total += c as usize * nb as usize;
            }
        }
        Some(total)
    }

    /// Rough estimate of the weight-table header overhead in bits for table-reuse
    /// comparison.
    #[inline]
    pub(crate) fn estimated_header_bits(&self) -> usize {
        let n_weights = self.len.saturating_sub(1);
        if n_weights <= 16 {
            (1 + n_weights.div_ceil(2)) * 8
        } else {
            // Typical FSE-compressed Huffman weight table is ~25-70 bytes.
            (n_weights / 3).clamp(16, 72) * 8
        }
    }

    #[allow(dead_code)]
    pub fn can_encode(&self, other: &Self) -> Option<usize> {
        if other.len > self.len {
            return None;
        }
        let mut sum = 0;
        for (&(_, other_num_bits), &(_, self_num_bits)) in other.codes[..other.len]
            .iter()
            .zip(self.codes[..other.len].iter())
        {
            if other_num_bits != 0 && self_num_bits == 0 {
                return None;
            }
            sum += other_num_bits.abs_diff(self_num_bits) as usize;
        }
        Some(sum)
    }
}

/// Assert that the provided value is greater than zero, and returns index of the first set bit
#[cfg(any(test, feature = "fuzz_exports"))]
fn highest_bit_set(x: usize) -> usize {
    assert!(x > 0);
    usize::BITS as usize - x.leading_zeros() as usize
}

#[test]
fn huffman() {
    let table = HuffmanTable::build_from_weights(&[2, 2, 2, 1, 1]);
    assert_eq!(table.codes[0], (1, 2));
    assert_eq!(table.codes[1], (2, 2));
    assert_eq!(table.codes[2], (3, 2));
    assert_eq!(table.codes[3], (0, 3));
    assert_eq!(table.codes[4], (1, 3));

    let table = HuffmanTable::build_from_weights(&[4, 3, 2, 0, 1, 1]);
    assert_eq!(table.codes[0], (1, 1));
    assert_eq!(table.codes[1], (1, 2));
    assert_eq!(table.codes[2], (1, 3));
    assert_eq!(table.codes[3], (0, 0));
    assert_eq!(table.codes[4], (0, 4));
    assert_eq!(table.codes[5], (1, 4));
}

/// Distributes weights that add up to a clean power of two
#[cfg(test)]
fn distribute_weights(amount: usize) -> Vec<usize> {
    assert!(amount >= 2);
    assert!(amount <= 256);
    let mut weights = Vec::new();

    // This is the trivial power of two we always need
    weights.push(1);
    weights.push(1);

    // This is the weight we are adding right now
    let mut target_weight = 1;
    // Counts how many times we have added weights
    let mut weight_counter = 2;

    // We always add a power of 2 new weights so that the weights that we add equal
    // the weights are already in the vec if raised to the power of two.
    // This means we double the weights in the vec -> results in a new power of two
    //
    // Example: [1, 1]      -> [1,1,2]       (2^1 + 2^1 == 2^2)
    //
    // Example: [1, 1]      -> [1,1,1,1]     (2^1 + 2^1 == 2^1 + 2^1)
    //          [1,1,1,1]   -> [1,1,1,1,3]   (2^1 + 2^1 + 2^1 + 2^1 == 2^3)
    while weights.len() < amount {
        let mut add_new = 1 << (weight_counter - target_weight);
        let available_space = amount - weights.len();

        // If the amount of new weights needed to get to the next power of two would exceed amount
        // We instead add 1 of a bigger weight and start the cycle again
        if add_new > available_space {
            // TODO we could maybe instead do this until add_new <= available_space?
            //  target_weight += 1
            //  add_new /= 2
            target_weight = weight_counter;
            add_new = 1;
        }

        for _ in 0..add_new {
            weights.push(target_weight);
        }
        weight_counter += 1;
    }

    assert_eq!(amount, weights.len());

    weights
}

/// Sometimes distribute_weights generates weights that require too many bits to encode
/// This redistributes the weights to have less variance by raising the lower weights while still maintaining the
/// required attributes of the weight distribution
#[cfg(test)]
fn redistribute_weights(weights: &mut [usize], max_num_bits: usize) {
    let weight_sum_log = weights
        .iter()
        .copied()
        .map(|x| 1 << x)
        .sum::<usize>()
        .ilog2() as usize;

    // Nothing needs to be done, this is already fine
    if weight_sum_log < max_num_bits {
        return;
    }

    // We need to decrease the weight difference by the difference between weight_sum_log and max_num_bits
    let decrease_weights_by = weight_sum_log - max_num_bits + 1;

    // To do that we raise the lower weights up by that difference, recording how much weight we added in the process
    let mut added_weights = 0;
    for weight in weights.iter_mut() {
        if *weight < decrease_weights_by {
            for add in *weight..decrease_weights_by {
                added_weights += 1 << add;
            }
            *weight = decrease_weights_by;
        }
    }

    // Then we reduce weights until the added weights are equaled out
    while added_weights > 0 {
        // Find the highest weight that is still lower or equal to the added weight
        let mut current_idx = 0;
        let mut current_weight = 0;
        for (idx, weight) in weights.iter().copied().enumerate() {
            if 1 << (weight - 1) > added_weights {
                break;
            }
            if weight > current_weight {
                current_weight = weight;
                current_idx = idx;
            }
        }

        // Reduce that weight by 1
        added_weights -= 1 << (current_weight - 1);
        weights[current_idx] -= 1;
    }

    // At the end we normalize the weights so that they start at 1 again
    if weights[0] > 1 {
        let offset = weights[0] - 1;
        for weight in weights.iter_mut() {
            *weight -= offset;
        }
    }
}

#[test]
fn weights() {
    // assert_eq!(distribute_weights(5).as_slice(), &[1, 1, 2, 3, 4]);
    for amount in 2..=256 {
        let mut weights = distribute_weights(amount);
        assert_eq!(weights.len(), amount);
        let sum = weights
            .iter()
            .copied()
            .map(|weight| 1 << weight)
            .sum::<usize>();
        assert!(sum.is_power_of_two());

        for num_bit_limit in (amount.ilog2() as usize + 1)..=11 {
            redistribute_weights(&mut weights, num_bit_limit);
            let sum = weights
                .iter()
                .copied()
                .map(|weight| 1 << weight)
                .sum::<usize>();
            assert!(sum.is_power_of_two());
            assert!(
                sum.ilog2() <= 11,
                "Max bits too big: sum: {} {weights:?}",
                sum
            );

            let codes = HuffmanTable::build_from_weights(&weights).codes;
            for (code, num_bits) in codes.iter().copied() {
                for (code2, num_bits2) in codes.iter().copied() {
                    if num_bits == 0 || num_bits2 == 0 || (code, num_bits) == (code2, num_bits2) {
                        continue;
                    }
                    if num_bits <= num_bits2 {
                        let code2_shifted = code2 >> (num_bits2 - num_bits);
                        assert_ne!(
                            code, code2_shifted,
                            "{code:b},{num_bits:} is prefix of {code2:b},{num_bits2:}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn counts() {
    let counts = &[3, 0, 4, 1, 5];
    let table = HuffmanTable::build_from_counts(counts).codes;

    assert_eq!(table[1].1, 0);
    assert!(table[3].1 >= table[0].1);
    assert!(table[0].1 >= table[2].1);
    assert!(table[2].1 >= table[4].1);

    let counts = &[3, 0, 4, 0, 7, 2, 2, 2, 0, 2, 2, 1, 5];
    let table = HuffmanTable::build_from_counts(counts).codes;

    assert_eq!(table[1].1, 0);
    assert_eq!(table[3].1, 0);
    assert_eq!(table[8].1, 0);
    assert!(table[11].1 >= table[5].1);
    assert!(table[5].1 >= table[6].1);
    assert!(table[6].1 >= table[7].1);
    assert!(table[7].1 >= table[9].1);
    assert!(table[9].1 >= table[10].1);
    assert!(table[10].1 >= table[0].1);
    assert!(table[0].1 >= table[2].1);
    assert!(table[2].1 >= table[12].1);
    assert!(table[12].1 >= table[4].1);
}

#[test]
fn from_data() {
    let counts = &[3, 0, 4, 1, 5];
    let table = HuffmanTable::build_from_counts(counts).codes;

    let data = &[0, 2, 4, 4, 0, 3, 2, 2, 0, 2, 4, 4, 4];
    let table2 = HuffmanTable::build_from_data(data).codes;

    assert_eq!(table, table2);
}

#[test]
fn length_limited_fibonacci_kraft_exact() {
    // Fibonacci counts force raw Huffman tree depth up to 24 (> 11), exercising
    // the length-limiting Kraft clamp for every alphabet size 12..=30 and 256.
    let mut fib = [1u32; 30];
    for i in 2..30 {
        fib[i] = fib[i - 1] + fib[i - 2];
    }
    for n in 12..=30 {
        let table = HuffmanTable::build_from_counts_u32(&fib[..n]);
        assert!(table.max_bits as usize <= MAX_HUFF_BITS);
        let mut kraft = 0u32;
        for &(_, nb) in &table.codes[..n] {
            assert!(nb >= 1 && nb <= table.max_bits);
            kraft += 1u32 << (table.max_bits - nb);
        }
        assert_eq!(kraft, 1u32 << table.max_bits, "n={n}");
        // Most frequent symbol must get shortest code (1 bit for Fibonacci).
        assert_eq!(table.codes[n - 1].1, 1);
    }

    // Extreme skew with all 256 symbols present: one dominant symbol + 255 rare.
    let mut skewed = [1u32; 256];
    skewed[0] = 100_000;
    let table = HuffmanTable::build_from_counts_u32(&skewed);
    assert!(table.max_bits as usize <= MAX_HUFF_BITS);
    assert_eq!(table.codes[0].1, 1);
    let mut kraft = 0u32;
    for &(_, nb) in &table.codes {
        assert!(nb >= 1 && nb <= table.max_bits);
        kraft += 1u32 << (table.max_bits - nb);
    }
    assert_eq!(kraft, 1u32 << table.max_bits);
}
