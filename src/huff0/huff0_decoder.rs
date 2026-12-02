//! Utilities for decoding Huff0 encoded huffman data.

use crate::bit_io::BitReaderReversed;
use crate::decoding::errors::HuffmanTableError;
use crate::fse::FSETable;
use alloc::vec::Vec;

/// The Zstandard specification limits the maximum length of a code to 11 bits.
pub(crate) const MAX_MAX_NUM_BITS: u8 = 11;

/// Minimum table size: always at least `1 << MAX_MAX_NUM_BITS` = 2048 entries.
/// The table is padded to this constant size so the mask is known at compile time,
/// enabling LLVM to fold the `& mask` into addressing and elide bounds checks.
const TABLE_SIZE: usize = 1 << MAX_MAX_NUM_BITS;
#[allow(dead_code)]
const TABLE_MASK: usize = TABLE_SIZE - 1;
/// 12-bit double-symbol (X2) table size (`4096` entries = 16 KiB): captures
/// `6 + 6 = 12`, `5 + 7 = 12`, and `4 + 8 = 12` symbol pairs that an 11-bit X2
/// table misses.
pub(crate) const X2_TABLE_BITS: u8 = 12;
pub(crate) const X2_TABLE_SIZE: usize = 1 << X2_TABLE_BITS;
const X2_TABLE_MASK: usize = X2_TABLE_SIZE - 1;

#[allow(dead_code)]
pub struct HuffmanDecoder<'table> {
    /// Fixed-size reference to the decode table. Converting from Vec to
    /// `&[Entry; TABLE_SIZE]` once at construction proves to LLVM that
    /// all `& TABLE_MASK` indices are in-bounds, eliminating bounds checks
    /// from the entire decode hot path.
    decode: &'table [u16; TABLE_SIZE],
    /// State is used to index into the table. Width = `max_num_bits`.
    pub state: u64,
    /// Mask for the state register: `(1 << max_num_bits) - 1`.
    /// Cached here to avoid recomputing from the table on every transition.
    state_mask: u64,
    /// Shift to align `max_num_bits`-wide state to the 11-bit scaled table.
    pad_shift: u8,
    /// The actual maximum code length from the Huffman table.
    max_num_bits: u8,
}

#[allow(dead_code)]
impl<'t> HuffmanDecoder<'t> {
    /// Create a new decoder with the provided table.
    ///
    /// Converts the Vec-backed decode table to a fixed-size array reference,
    /// proving to LLVM that all TABLE_MASK-masked indices are in-bounds.
    pub fn new(table: &'t HuffmanTable) -> HuffmanDecoder<'t> {
        let decode: &[u16; TABLE_SIZE] = table.table_entries_u16();
        HuffmanDecoder {
            state_mask: (1u64 << table.max_num_bits) - 1,
            pad_shift: MAX_MAX_NUM_BITS - table.max_num_bits,
            max_num_bits: table.max_num_bits,
            decode,
            state: 0,
        }
    }

    /// Decode the symbol the internal state (cursor) is pointed at and return the
    /// decoded literal.
    #[inline(always)]
    pub fn decode_symbol(&self) -> u8 {
        (self.decode[((self.state as usize) << self.pad_shift) & TABLE_MASK] >> 8) as u8
    }

    /// Initialize internal state and prepare to decode data. Then, `decode_symbol` can be called
    /// to read the byte the internal cursor is pointing at, and `next_state` can be called to advance
    /// the cursor until the max number of bits has been read.
    pub fn init_state(&mut self, br: &mut BitReaderReversed<'_>) -> u8 {
        let num_bits = self.max_num_bits;
        let new_bits = br.get_bits(num_bits);
        self.state = new_bits;
        num_bits
    }

    /// Advance the internal cursor to the next symbol. After this, you can call `decode_symbol`
    /// to read from the new position.
    #[inline(always)]
    pub fn next_state(&mut self, br: &mut BitReaderReversed<'_>) -> u8 {
        let entry = self.decode[((self.state as usize) << self.pad_shift) & TABLE_MASK];
        let num_bits = entry as u8;
        let new_bits = br.get_bits(num_bits);
        self.state = ((self.state << num_bits) & self.state_mask) | new_bits;
        num_bits
    }

    /// Fused decode+next_state using `peek_and_advance` — caller must have
    /// already called `refill_unconditional` and guaranteed enough bits remain.
    /// Returns the decoded symbol.
    #[inline(always)]
    pub fn decode_and_advance_unchecked(&mut self, br: &mut BitReaderReversed<'_>) -> u8 {
        let entry = self.decode[((self.state as usize) << self.pad_shift) & TABLE_MASK];
        let sym = (entry >> 8) as u8;
        let n = entry as u8;
        let new_bits = br.peek_and_advance(n);
        self.state = ((self.state << n) & self.state_mask) | new_bits;
        sym
    }
}

/// A Huffman decoding table contains a list of Huffman prefix codes and their associated values
pub struct HuffmanTable {
    /// 2048-entry table scaled to full 11-bit width (`MAX_MAX_NUM_BITS`).
    /// Each packed `u16` stores `num_bits` in bits 0..8 and `symbol` in bits 8..16,
    /// so `b <<= entry as u8` compiles directly to `shlx` with zero shift/mask on
    /// the critical dependency chain, and `(bits >> 53)` indexes with zero bounds checks.
    decode: Vec<u16>,
    /// Lazily-built 4096-entry (12-bit) double-symbol (X2) table for 4-stream decoding.
    /// Packed `u32`: bits 0..8 = `total_bits` (1..=12), bits 8..16 = `sym0`,
    /// bits 16..24 = `sym1` (0 when single-symbol), bits 24..32 = output bit count
    /// (`8` for 1 symbol, `16` for 2 symbols).
    decode_x2: Vec<u32>,
    x2_ready: bool,
    /// True when at least half of the 12-bit table slots can decode 2 symbols at once,
    /// so building `decode_x2` pays off on large 4-stream literal blocks.
    x2_profitable: bool,
    /// Minimum code length in this Huffman table (1..=11), used to skip single-symbol
    /// prefix ranges when building `decode_x2`.
    min_num_bits: u8,
    /// Starting 11-bit `decode` table index for each code length `b` (`rank_start_x1[b]`
    /// is the exact boundary where codes of length `> b` end and codes `<= b` begin).
    rank_start_x1: [usize; 12],
    /// The weight of a symbol is the number of occurences in a table.
    /// This value is used in constructing a binary tree referred to as
    /// a Huffman tree. Once this tree is constructed, it can be used to build the
    /// lookup table
    weights: Vec<u8>,
    /// The maximum size in bits a prefix code in the encoded data can be.
    /// This value is used so that the decoder knows how many bits
    /// to read from the bitstream before checking the table. This
    /// value must be 11 or lower.
    pub max_num_bits: u8,
    bits: Vec<u8>,
    bit_ranks: Vec<u32>,
    rank_indexes: Vec<usize>,
    /// In some cases, the list of weights is compressed using FSE compression.
    fse_table: FSETable,
}

impl HuffmanTable {
    /// Create a new, empty table.
    pub fn new() -> HuffmanTable {
        HuffmanTable {
            decode: Vec::new(),
            decode_x2: Vec::new(),
            x2_ready: false,
            x2_profitable: false,
            min_num_bits: 0,
            rank_start_x1: [0; 12],

            weights: Vec::with_capacity(256),
            max_num_bits: 0,
            bits: Vec::with_capacity(256),
            bit_ranks: Vec::with_capacity(11),
            rank_indexes: Vec::with_capacity(11),
            fse_table: FSETable::new(255),
        }
    }

    /// Return the fixed-size `TABLE_SIZE` (2048-entry) packed `u16` decode table slice
    /// scaled to 11 bits (`entry = num_bits | (symbol << 8)`).
    #[inline(always)]
    pub(crate) fn table_entries_u16(&self) -> &[u16; TABLE_SIZE] {
        self.decode
            .as_slice()
            .try_into()
            .expect("decode table must be TABLE_SIZE entries")
    }

    /// Whether the 12-bit double-symbol (X2) table is worthwhile for this Huffman tree.
    #[inline(always)]
    pub(crate) fn is_x2_profitable(&self) -> bool {
        self.x2_profitable
    }

    /// Ensure the 4096-entry (12-bit) double-symbol (X2) decode table is built from
    /// `decode`, returning references to both `(x1, x2)` tables. Built lazily on first
    /// large 4-stream block and reused across `Treeless` blocks.
    #[inline(never)]
    pub(crate) fn ensure_tables_x1_x2(&mut self) -> (&[u16; TABLE_SIZE], &[u32; X2_TABLE_SIZE]) {
        if !self.x2_ready {
            self.build_x2_table();
        }
        let x1: &[u16; TABLE_SIZE] = self
            .decode
            .as_slice()
            .try_into()
            .expect("decode table must be TABLE_SIZE entries");
        let x2: &[u32; X2_TABLE_SIZE] = self
            .decode_x2
            .as_slice()
            .try_into()
            .expect("x2 decode table must be X2_TABLE_SIZE entries");
        (x1, x2)
    }

    fn build_x2_table(&mut self) {
        if self.decode_x2.len() < X2_TABLE_SIZE {
            self.decode_x2.resize(X2_TABLE_SIZE, 0);
        }
        let x1: &[u16; TABLE_SIZE] = self
            .decode
            .as_slice()
            .try_into()
            .expect("decode table must be TABLE_SIZE entries");
        let x2: &mut [u32; X2_TABLE_SIZE] = self
            .decode_x2
            .as_mut_slice()
            .try_into()
            .expect("x2 decode table must be X2_TABLE_SIZE entries");
        let max_bits = self.max_num_bits;
        let max_first_for_pair = X2_TABLE_BITS.saturating_sub(self.min_num_bits);
        fill_x2_table_inner(x1, x2, &self.rank_start_x1, max_bits, max_first_for_pair);
        let _ = X2_TABLE_MASK;
        self.x2_ready = true;
    }

    /// Completely empty the table then repopulate as a replica
    /// of `other`.
    pub fn reinit_from(&mut self, other: &Self) {
        self.reset();
        self.decode.clear();
        self.decode.extend_from_slice(&other.decode);
        self.x2_ready = false;
        self.x2_profitable = other.x2_profitable;
        self.min_num_bits = other.min_num_bits;
        self.rank_start_x1 = other.rank_start_x1;
        self.weights.extend_from_slice(&other.weights);
        self.max_num_bits = other.max_num_bits;
        self.bits.extend_from_slice(&other.bits);
        self.rank_indexes.extend_from_slice(&other.rank_indexes);
        self.fse_table.reinit_from(&other.fse_table);
    }

    /// Return the full symbol weight table (including the inferred final symbol's
    /// weight), its active symbol count (`max_symbol + 1`), and `max_num_bits`.
    /// Returns `None` if the table has not been initialized.
    pub(crate) fn full_weights(&self) -> Option<([u8; 256], usize, u8)> {
        if self.max_num_bits == 0 || self.weights.is_empty() || self.weights.len() >= 256 {
            return None;
        }
        let mut weight_sum: u32 = 0;
        let mut out = [0u8; 256];
        for (i, &w) in self.weights.iter().enumerate() {
            out[i] = w;
            if w > 0 {
                weight_sum += 1u32 << (w - 1);
            }
        }
        let target = 1u32 << self.max_num_bits;
        if weight_sum >= target {
            return None;
        }
        let left_over = target - weight_sum;
        if !left_over.is_power_of_two() {
            return None;
        }
        let last_weight = highest_bit_set(left_over) as u8;
        let len = self.weights.len();
        out[len] = last_weight;
        Some((out, len + 1, self.max_num_bits))
    }

    /// Completely empty the table of all data, keeping backing allocations warm.
    pub fn reset(&mut self) {
        self.x2_ready = false;
        self.x2_profitable = false;
        self.min_num_bits = 0;
        self.weights.clear();
        self.max_num_bits = 0;
        self.bits.clear();
        self.bit_ranks.clear();
        self.rank_indexes.clear();
        // Keep `fse_table.decode` backing vec warm (clearing accuracy_log suffices).
        self.fse_table.accuracy_log = 0;
    }

    /// Read from `source` and decode the input, populating the huffman decoding table.
    ///
    /// Returns the number of bytes read.
    #[inline(never)]
    pub fn build_decoder(&mut self, source: &[u8]) -> Result<u32, HuffmanTableError> {
        self.x2_ready = false;
        let bytes_used = self.read_weights(source)?;
        self.build_table_from_weights()?;
        Ok(bytes_used)
    }

    /// Read weights from the provided source.
    ///
    /// The huffman table is represented in the input data as a list of weights.
    /// After the header, weights are read, then a Huffman decoding table
    /// can be constructed using that list of weights.
    ///
    /// Returns the number of bytes read.
    fn read_weights(&mut self, source: &[u8]) -> Result<u32, HuffmanTableError> {
        use HuffmanTableError as err;

        if source.is_empty() {
            return Err(err::SourceIsEmpty);
        }
        let header = source[0];
        let mut bits_read = 8;

        match header {
            // If the header byte is less than 128, the series of weights
            // is compressed using two interleaved FSE streams that share
            // a distribution table.
            0..=127 => {
                let fse_stream = &source[1..];
                if header as usize > fse_stream.len() {
                    return Err(err::NotEnoughBytesForWeights {
                        got_bytes: fse_stream.len(),
                        expected_bytes: header,
                    });
                }
                //fse decompress weights
                let bytes_used_by_fse_header = self.fse_table.build_decoder(fse_stream, 6)?;

                if bytes_used_by_fse_header > header as usize {
                    return Err(err::FSETableUsedTooManyBytes {
                        used: bytes_used_by_fse_header,
                        available_bytes: header,
                    });
                }

                vprintln!(
                    "Building fse table for huffman weights used: {}",
                    bytes_used_by_fse_header
                );
                // Huffman headers are compressed using two interleaved
                // FSE bitstreams, where the first state (decoder) handles
                // even symbols, and the second handles odd symbols.
                let compressed_start = bytes_used_by_fse_header;
                let compressed_length = header as usize - bytes_used_by_fse_header;

                let compressed_weights = &fse_stream[compressed_start..];
                if compressed_weights.len() < compressed_length {
                    return Err(err::NotEnoughBytesToDecompressWeights {
                        have: compressed_weights.len(),
                        need: compressed_length,
                    });
                }
                let compressed_weights = &compressed_weights[..compressed_length];
                let mut br = BitReaderReversed::new(compressed_weights);

                bits_read += (bytes_used_by_fse_header + compressed_length) * 8;

                //skip the 0 padding at the end of the last byte of the bit stream and throw away the first 1 found
                let mut skipped_bits = 0;
                loop {
                    let val = br.get_bits(1);
                    skipped_bits += 1;
                    if val == 1 || skipped_bits > 8 {
                        break;
                    }
                }
                if skipped_bits > 8 {
                    //if more than 7 bits are 0, this is not the correct end of the bitstream. Either a bug or corrupted data
                    return Err(err::ExtraPadding { skipped_bits });
                }

                // Fast interleaved FSE weight decompression using table slice directly
                // and a stack buffer (eliminates per-symbol Vec::push + BitReader overhead).
                let fse_decode = &self.fse_table.decode;
                let fse_mask = fse_decode.len() - 1;
                let acc_log = self.fse_table.accuracy_log;
                if acc_log == 0 {
                    return Err(
                        crate::decoding::errors::FSEDecoderError::TableIsUninitialized.into(),
                    );
                }
                let mut st1 = fse_decode[(br.get_bits(acc_log) as usize) & fse_mask];
                let mut st2 = fse_decode[(br.get_bits(acc_log) as usize) & fse_mask];

                let mut wbuf = [0u8; 256];
                let mut wlen = 0usize;

                // Fast loop while plenty of bits remain (acc_log <= 6 => 2 updates <= 12 bits).
                while br.bits_remaining() >= 64 && wlen + 2 <= 255 {
                    if br.bits_consumed() > 48 {
                        br.refill_unconditional();
                    }
                    wbuf[wlen] = st1.symbol;
                    wbuf[wlen + 1] = st2.symbol;
                    wlen += 2;
                    let add1 = br.peek_and_advance(st1.num_bits) as usize;
                    let add2 = br.peek_and_advance(st2.num_bits) as usize;
                    st1 = fse_decode[(st1.base_line as usize + add1) & fse_mask];
                    st2 = fse_decode[(st2.base_line as usize + add2) & fse_mask];
                }

                // Exact tail loop matching the zstd end-of-stream check.
                loop {
                    wbuf[wlen] = st1.symbol;
                    wlen += 1;
                    let add1 = br.get_bits(st1.num_bits) as usize;
                    st1 = fse_decode[(st1.base_line as usize + add1) & fse_mask];

                    if br.bits_remaining() <= -1 {
                        if wlen > 255 {
                            return Err(err::TooManyWeights { got: wlen });
                        }
                        wbuf[wlen] = st2.symbol;
                        wlen += 1;
                        break;
                    }

                    if wlen >= 256 {
                        return Err(err::TooManyWeights { got: wlen });
                    }
                    wbuf[wlen] = st2.symbol;
                    wlen += 1;
                    let add2 = br.get_bits(st2.num_bits) as usize;
                    st2 = fse_decode[(st2.base_line as usize + add2) & fse_mask];

                    if br.bits_remaining() <= -1 {
                        if wlen > 255 {
                            return Err(err::TooManyWeights { got: wlen });
                        }
                        wbuf[wlen] = st1.symbol;
                        wlen += 1;
                        break;
                    }
                    if wlen > 255 {
                        return Err(err::TooManyWeights { got: wlen });
                    }
                }
                self.weights.clear();
                self.weights.extend_from_slice(&wbuf[..wlen]);
            }
            // If the header byte is greater than or equal to 128,
            // weights are directly represented, where each weight is
            // encoded directly as a 4 bit field. The weights will
            // always be encoded with full bytes, meaning if there's
            // an odd number of weights, the last weight will still
            // occupy a full byte.
            _ => {
                // weights are directly encoded
                let weights_raw = &source[1..];
                let num_weights = header - 127;
                self.weights.resize(num_weights as usize, 0);

                let bytes_needed = if num_weights.is_multiple_of(2) {
                    num_weights as usize / 2
                } else {
                    (num_weights as usize / 2) + 1
                };

                if weights_raw.len() < bytes_needed {
                    return Err(err::NotEnoughBytesInSource {
                        got: weights_raw.len(),
                        need: bytes_needed,
                    });
                }

                for idx in 0..num_weights {
                    if idx % 2 == 0 {
                        self.weights[idx as usize] = weights_raw[idx as usize / 2] >> 4;
                    } else {
                        self.weights[idx as usize] = weights_raw[idx as usize / 2] & 0xF;
                    }
                    bits_read += 4;
                }
            }
        }

        let bytes_read = if bits_read % 8 == 0 {
            bits_read / 8
        } else {
            (bits_read / 8) + 1
        };
        Ok(bytes_read as u32)
    }

    /// Once the weights have been read from the data, you can decode the weights
    /// into a table, and use that table to decode the actual compressed data.
    ///
    /// This function populates the rest of the table from the series of weights.
    ///
    /// The table is always padded to `TABLE_SIZE` (2048) entries regardless of
    /// the actual maximum code length. This means:
    /// - The table size is constant (2048 * 2 = 4KB), fits in L1 cache
    /// - The decode loop's table mask is a compile-time constant (`TABLE_MASK`)
    /// - LLVM can fold the `& TABLE_MASK` into addressing, eliding bounds checks
    ///
    /// `max_num_bits` retains the actual max code length (for `init_state` and
    /// end-of-stream detection). The state width matches `max_num_bits` as before;
    /// since `max_num_bits <= 11`, the state always indexes within the 2048-entry
    /// table, and the extra entries beyond `1 << max_num_bits` are never accessed.
    fn build_table_from_weights(&mut self) -> Result<(), HuffmanTableError> {
        use HuffmanTableError as err;

        let num_weights = self.weights.len();
        if num_weights >= 256 {
            return Err(err::TooManyWeights { got: num_weights });
        }

        let mut weight_sum: u32 = 0;
        for &w in &self.weights {
            if w > MAX_MAX_NUM_BITS {
                return Err(err::WeightBiggerThanMaxNumBits { got: w });
            }
            weight_sum += if w > 0 { 1_u32 << (w - 1) } else { 0 };
        }

        if weight_sum == 0 {
            return Err(err::MissingWeights);
        }

        let max_bits = highest_bit_set(weight_sum) as u8;
        let left_over = (1u32 << max_bits) - weight_sum;

        // left_over must be power of two
        if !left_over.is_power_of_two() {
            return Err(err::LeftoverIsNotAPowerOf2 { got: left_over });
        }

        let last_weight = highest_bit_set(left_over) as u8;
        if max_bits > MAX_MAX_NUM_BITS {
            return Err(err::MaxBitsTooHigh { got: max_bits });
        }

        self.max_num_bits = max_bits;

        let num_symbols = num_weights + 1;
        let mut bits = [0u8; 256];
        let mut bit_ranks = [0u32; 12];
        let max_bits_plus_1 = max_bits + 1;

        for (symbol, &w) in self.weights.iter().enumerate() {
            let b = if w > 0 { max_bits_plus_1 - w } else { 0 };
            bits[symbol] = b;
            bit_ranks[b as usize] += 1;
        }
        let last_bits = max_bits_plus_1 - last_weight;
        bits[num_weights] = last_bits;
        bit_ranks[last_bits as usize] += 1;

        // Compute `min_num_bits` and whether >= 25% of 12-bit table slots can hold
        // a 2-symbol pair (so lazy X2 table build pays off).
        let mut min_b = max_bits;
        for b in 1..=max_bits {
            if bit_ranks[b as usize] > 0 {
                min_b = b;
                break;
            }
        }
        self.min_num_bits = min_b;
        // X2 only pays off when a large share of the probability mass has short
        // codes (<= 6 bits) so consecutive pairs frequently fit within 12 bits.
        let mut short_mass = 0u32;
        let cap = 6u8.min(max_bits);
        for b in 1..=cap {
            short_mass += bit_ranks[b as usize] << (X2_TABLE_BITS - b);
        }
        self.x2_profitable = short_mass >= (X2_TABLE_SIZE as u32 / 2);

        // Ensure TABLE_SIZE (2048) backing entries exist once. Fill the full 11-bit
        // table (2048 entries) regardless of `max_bits` so the decoder can always
        // index with compile-time constant `bits >> 53` (zero shift register, zero mask).
        if self.decode.len() < TABLE_SIZE {
            self.decode.resize(TABLE_SIZE, 0);
        }

        // Starting codes for each rank, scaled directly to 11-bit table positions.
        let mut rank_indexes = [0usize; 12];
        rank_indexes[max_bits as usize] = 0;
        for b in (1..=max_bits).rev() {
            rank_indexes[b as usize - 1] = rank_indexes[b as usize]
                + (bit_ranks[b as usize] as usize) * (1usize << (MAX_MAX_NUM_BITS - b));
        }

        assert!(
            rank_indexes[0] == TABLE_SIZE,
            "rank_idx[0]: {} should be: {}",
            rank_indexes[0],
            TABLE_SIZE
        );
        self.rank_start_x1 = rank_indexes;

        let decode = &mut self.decode[..TABLE_SIZE];
        for (symbol, &bits_for_symbol) in bits[..num_symbols].iter().enumerate() {
            if bits_for_symbol != 0 {
                let base_idx = rank_indexes[bits_for_symbol as usize];
                let len = 1usize << (MAX_MAX_NUM_BITS - bits_for_symbol);
                rank_indexes[bits_for_symbol as usize] = base_idx + len;
                let packed = (bits_for_symbol as u16) | ((symbol as u16) << 8);
                decode[base_idx..base_idx + len].fill(packed);
            }
        }

        Ok(())
    }
}

impl Default for HuffmanTable {
    fn default() -> Self {
        Self::new()
    }
}

/// A single entry in the table contains the decoded symbol/literal and the
/// size of the prefix code.
#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
#[repr(C, align(2))]
pub struct Entry {
    /// The byte that the prefix code replaces during encoding.
    pub(crate) symbol: u8,
    /// The number of bits the prefix code occupies.
    pub(crate) num_bits: u8,
}

/// Populate the 4096-entry 12-bit X2 table from the 2048-entry 11-bit X1 table
/// using canonical-rank spans so single-symbol ranges compile to wide SIMD fills.
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
fn fill_x2_table_inner(
    x1: &[u16; TABLE_SIZE],
    x2: &mut [u32; X2_TABLE_SIZE],
    rank_start_x1: &[usize; 12],
    max_bits: u8,
    max_first_for_pair: u8,
) {
    let mut i1 = 0usize;
    while i1 < TABLE_SIZE {
        let e0 = x1[i1];
        let b0 = e0 as u8;
        let span1 = 1usize << (MAX_MAX_NUM_BITS - b0);
        let start2 = i1 << 1;
        let span2 = span1 << 1;
        let one = (e0 as u32) | (8u32 << 24);
        if b0 > max_first_for_pair {
            x2[start2..start2 + span2].fill(one);
        } else {
            let max_b1 = X2_TABLE_BITS - b0;
            let cutoff = if max_b1 >= max_bits {
                0
            } else {
                rank_start_x1[max_b1 as usize]
            };
            let step = 1usize << (b0 - 1);
            let first_pair = cutoff.div_ceil(step).min(span2);
            if first_pair > 0 {
                x2[start2..start2 + first_pair].fill(one);
            }
            let base_two = (b0 as u32) | ((e0 as u32) & 0xFF00) | (16u32 << 24);
            let mut rem = first_pair * step;
            for dst in &mut x2[start2 + first_pair..start2 + span2] {
                let e1 = x1[rem & TABLE_MASK];
                *dst = (base_two + (e1 as u8 as u32)) | (((e1 >> 8) as u32) << 16);
                rem += step;
            }
        }
        i1 += span1;
    }
}

/// Assert that the provided value is greater than zero, and returns the
/// 32 - the number of leading zeros
fn highest_bit_set(x: u32) -> u32 {
    assert!(x > 0);
    u32::BITS - x.leading_zeros()
}
