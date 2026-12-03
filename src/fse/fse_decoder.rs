use crate::bit_io::BitReaderReversed;
use crate::decoding::errors::{FSEDecoderError, FSETableError};
use alloc::vec::Vec;

pub struct FSEDecoder<'table> {
    /// An FSE state value represents an index in the FSE table.
    pub state: Entry,
    /// A reference to the table used for decoding.
    table: &'table FSETable,
}

impl<'t> FSEDecoder<'t> {
    /// Initialize a new Finite State Entropy decoder.
    pub fn new(table: &'t FSETable) -> FSEDecoder<'t> {
        FSEDecoder {
            state: table.decode.first().copied().unwrap_or(Entry {
                base_line: 0,
                num_bits: 0,
                symbol: 0,
            }),
            table,
        }
    }

    /// Returns the byte associated with the symbol the internal cursor is pointing at.
    #[allow(dead_code)]
    #[inline(always)]
    pub fn decode_symbol(&self) -> u8 {
        self.state.symbol
    }

    /// Initialize internal state and prepare for decoding. After this, `decode_symbol` can be called
    /// to read the first symbol and `update_state` can be called to prepare to read the next symbol.
    pub fn init_state(&mut self, bits: &mut BitReaderReversed<'_>) -> Result<(), FSEDecoderError> {
        if self.table.accuracy_log == 0 {
            return Err(FSEDecoderError::TableIsUninitialized);
        }
        let new_state = bits.get_bits(self.table.accuracy_log);
        let table_mask = self.table.decode.len() - 1;
        self.state = self.table.decode[new_state as usize & table_mask];

        Ok(())
    }

    /// Advance the internal state to decode the next symbol in the bitstream.
    #[allow(dead_code)]
    #[inline(always)]
    pub fn update_state(&mut self, bits: &mut BitReaderReversed<'_>) {
        let num_bits = self.state.num_bits;
        let add = bits.get_bits(num_bits);
        let base_line = self.state.base_line;
        let new_state = base_line + add as u32;
        let table_mask = self.table.decode.len() - 1;
        self.state = self.table.decode[new_state as usize & table_mask];
    }

    /// Read the number of bits needed for the state update and return (num_bits, base_line).
    /// The caller can batch the bit reads.
    #[allow(dead_code)] // kept for public API / fuzz harness compatibility
    #[inline(always)]
    pub fn state_update_params(&self) -> (u8, u32) {
        (self.state.num_bits, self.state.base_line)
    }

    /// Apply a pre-read bit value to update state. `add` is the value previously read
    /// using `state_update_params().0` bits.
    #[inline(always)]
    pub fn apply_state_update(&mut self, add: u64) {
        let new_state = self.state.base_line + add as u32;
        // Table size is always (1 << accuracy_log), a power of 2.
        // Masking helps LLVM prove the index is in-bounds and elide the bounds check.
        let table_mask = self.table.decode.len() - 1;
        self.state = self.table.decode[new_state as usize & table_mask];
    }

    /// Combined decode + state-update-params: returns (symbol, num_bits_for_update, baseline).
    /// Avoids redundant Entry field loads by doing both operations from the same cached state.
    #[inline(always)]
    pub fn decode_and_params(&self) -> (u8, u8, u32) {
        let entry = self.state;
        (entry.symbol, entry.num_bits, entry.base_line)
    }
}

/// FSE decoding involves a decoding table that describes the probabilities of
/// all literals from 0 to the highest present one
///
/// <https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#fse-table-description>
#[derive(Debug, Clone)]
pub struct FSETable {
    /// The maximum symbol in the table (inclusive). Limits the probabilities length to max_symbol + 1.
    max_symbol: u8,
    /// The actual table containing the decoded symbol and the compression data
    /// connected to that symbol.
    pub decode: Vec<Entry>, //used to decode symbols, and calculate the next state
    /// The size of the table is stored in logarithm base 2 format,
    /// with the **size of the table** being equal to `(1 << accuracy_log)`.
    /// This value is used so that the decoder knows how many bits to read from the bitstream.
    pub accuracy_log: u8,
    /// In this context, probability refers to the likelihood that a symbol occurs in the given data.
    /// Given this info, the encoder can assign shorter codes to symbols that appear more often,
    /// and longer codes that appear less often, then the decoder can use the probability
    /// to determine what code was assigned to what symbol.
    ///
    /// The probability of a single symbol is a value representing the proportion of times the symbol
    /// would fall within the data.
    ///
    /// If a symbol probability is set to `-1`, it means that the probability of a symbol
    /// occurring in the data is less than one.
    pub symbol_probabilities: Vec<i32>, //used while building the decode Vector
    /// Compact inline storage for sequence FSE probabilities parsed directly into
    /// packed tables (`max_symbol <= 52`), avoiding per-block stack zeroing and
    /// `Vec<i32>` copies unless `ensure_decode_built()` is lazily invoked.
    packed_probs: [i16; 64],
    pub(crate) packed_num_syms: u8,
}

impl FSETable {
    /// Initialize a new empty Finite State Entropy decoding table.
    pub fn new(max_symbol: u8) -> FSETable {
        FSETable {
            max_symbol,
            symbol_probabilities: Vec::new(),
            packed_probs: [0; 64],
            packed_num_syms: 0,
            decode: Vec::new(),
            accuracy_log: 0,
        }
    }

    /// Reset `self` and update `self`'s state to mirror the provided table.
    pub fn reinit_from(&mut self, other: &Self) {
        self.reset();
        self.symbol_probabilities
            .extend_from_slice(&other.symbol_probabilities);
        self.packed_probs = other.packed_probs;
        self.packed_num_syms = other.packed_num_syms;
        self.decode.extend_from_slice(&other.decode);
        self.accuracy_log = other.accuracy_log;
    }

    /// Empty the table and clear all internal state.
    pub fn reset(&mut self) {
        self.symbol_probabilities.clear();
        self.packed_num_syms = 0;
        self.decode.clear();
        self.accuracy_log = 0;
    }

    /// returns how many BYTEs (not bits) were read while building the decoder
    pub fn build_decoder(&mut self, source: &[u8], max_log: u8) -> Result<usize, FSETableError> {
        self.accuracy_log = 0;

        let bytes_read = self.read_probabilities(source, max_log)?;
        self.build_decoding_table()?;

        Ok(bytes_read)
    }

    /// Given the provided accuracy log, build a decoding table from that log.
    pub fn build_from_probabilities(
        &mut self,
        acc_log: u8,
        probs: &[i32],
    ) -> Result<(), FSETableError> {
        if acc_log == 0 {
            return Err(FSETableError::AccLogIsZero);
        }
        self.symbol_probabilities = probs.to_vec();
        self.accuracy_log = acc_log;
        self.build_decoding_table()
    }

    /// Restore this table from a pre-built decode array and accuracy log.
    /// This skips the `build_decoding_table` computation entirely.
    pub fn restore_from_prebuilt(&mut self, acc_log: u8, decode: &[Entry]) {
        self.accuracy_log = acc_log;
        self.decode.clear();
        self.decode.extend_from_slice(decode);
        self.symbol_probabilities.clear();
        self.packed_num_syms = 0;
    }

    /// Read probabilities from `source` and build directly into a pre-resolved
    /// packed `u64` sequence table (`dst[..1 << acc_log]`) in a single pass,
    /// avoiding building the intermediate `Vec<Entry>` table when decoding
    /// non-RLE sequence blocks.
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_packed_decoder(
        &mut self,
        source: &[u8],
        max_log: u8,
        dst: &mut [u64],
        sym_base: &[u64; 64],
        sym_buf: &mut [u8; 512],
        symbol_next: &mut [u16; 64],
    ) -> Result<usize, FSETableError> {
        self.build_packed_decoder_scalar(source, max_log, dst, sym_base, sym_buf, symbol_next)
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_packed_decoder_v3(
        &mut self,
        token: archmage::X64V3Token,
        source: &[u8],
        max_log: u8,
        dst: &mut [u64],
        sym_base: &[u64; 64],
        sym_buf: &mut [u8; 512],
        symbol_next: &mut [u16; 64],
    ) -> Result<usize, FSETableError> {
        build_packed_decoder_table_v3(
            token,
            self,
            source,
            max_log,
            dst,
            sym_base,
            sym_buf,
            symbol_next,
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_packed_decoder_scalar(
        &mut self,
        source: &[u8],
        max_log: u8,
        dst: &mut [u64],
        sym_base: &[u64; 64],
        sym_buf: &mut [u8; 512],
        symbol_next: &mut [u16; 64],
    ) -> Result<usize, FSETableError> {
        build_packed_decoder_table_body(self, source, max_log, dst, sym_base, sym_buf, symbol_next)
    }

    /// Lazily materialize `self.decode` from `self.packed_probs` or
    /// `self.symbol_probabilities` if a table was previously built directly
    /// into packed form and is later needed by the RLE sequence decoder or
    /// dictionary copy path.
    pub(crate) fn ensure_decode_built(&mut self) -> Result<(), FSETableError> {
        if self.accuracy_log > 0 && self.decode.len() != (1usize << self.accuracy_log) {
            if self.packed_num_syms > 0 {
                let n = self.packed_num_syms as usize;
                self.symbol_probabilities.clear();
                self.symbol_probabilities
                    .extend(self.packed_probs[..n].iter().map(|&p| p as i32));
            }
            if !self.symbol_probabilities.is_empty() {
                self.build_decoding_table()?;
            }
        }
        Ok(())
    }

    /// Build the actual decoding table after probabilities have been read into the table.
    /// After this function is called, the decoding process can begin.
    fn build_decoding_table(&mut self) -> Result<(), FSETableError> {
        let num_syms = self.symbol_probabilities.len();
        if num_syms > self.max_symbol as usize + 1 {
            return Err(FSETableError::TooManySymbols { got: num_syms });
        }

        let table_size = 1usize << self.accuracy_log;
        if self.decode.len() < table_size {
            self.decode.resize(
                table_size,
                Entry {
                    base_line: 0,
                    num_bits: 0,
                    symbol: 0,
                },
            );
        } else {
            self.decode.truncate(table_size);
        }

        let decode = &mut self.decode[..table_size];
        let mut negative_idx = table_size;
        let acc_log = self.accuracy_log;

        // First scan for all -1 probabilities and place them at the top of the table.
        for (symbol, &prob) in self.symbol_probabilities.iter().enumerate() {
            if prob == -1 {
                negative_idx -= 1;
                decode[negative_idx] = Entry {
                    symbol: symbol as u8,
                    base_line: 0,
                    num_bits: acc_log,
                };
            }
        }

        // Spread all positive-probability symbols across the table.
        let step = (table_size >> 1) + (table_size >> 3) + 3;
        let mask = table_size - 1;
        let mut position = 0usize;
        let mut symbol_next = [0u16; 256];
        let sym_next = &mut symbol_next[..num_syms];

        if negative_idx == table_size {
            for (idx, &prob) in self.symbol_probabilities.iter().enumerate() {
                if prob <= 0 {
                    continue;
                }
                sym_next[idx] = prob as u16;
                let symbol = idx as u8;
                for _ in 0..prob {
                    decode[position].symbol = symbol;
                    position = (position + step) & mask;
                }
            }
        } else {
            for (idx, &prob) in self.symbol_probabilities.iter().enumerate() {
                if prob <= 0 {
                    continue;
                }
                sym_next[idx] = prob as u16;
                let symbol = idx as u8;
                for _ in 0..prob {
                    decode[position].symbol = symbol;
                    position = (position + step) & mask;
                    while position >= negative_idx {
                        position = (position + step) & mask;
                    }
                }
            }
        }

        // Compute baselines and num_bits for all non-negative slots.
        let table_size_u32 = table_size as u32;
        for entry in &mut decode[..negative_idx] {
            let symbol = entry.symbol as usize;
            let next_state = sym_next[symbol] as u32;
            sym_next[symbol] = (next_state + 1) as u16;
            let high_bit = (u32::BITS - 1) - next_state.leading_zeros();
            let nb = acc_log - high_bit as u8;
            let bl = (next_state << nb) - table_size_u32;

            entry.base_line = bl;
            entry.num_bits = nb;
        }
        Ok(())
    }

    /// Read the accuracy log and the probability table from the source and return the number of bytes
    /// read. If the size of the table is larger than the provided `max_log`, return an error.
    fn read_probabilities(&mut self, source: &[u8], max_log: u8) -> Result<usize, FSETableError> {
        let mut probs = [0i16; 256];
        let (bytes_read, acc_log, num_syms) =
            read_probabilities_into(source, max_log, self.max_symbol as usize + 1, &mut probs)?;
        self.accuracy_log = acc_log;
        self.packed_num_syms = 0;
        self.symbol_probabilities.clear();
        self.symbol_probabilities
            .extend(probs[..num_syms].iter().map(|&p| p as i32));
        Ok(bytes_read)
    }
}

#[inline(always)]
fn load_prob_window(source: &[u8], byte_pos: usize) -> u64 {
    if byte_pos + 8 <= source.len() {
        u64::from_le_bytes(source[byte_pos..byte_pos + 8].try_into().unwrap())
    } else {
        let mut raw = 0u64;
        for (i, &b) in source[byte_pos.min(source.len())..].iter().enumerate() {
            raw |= (b as u64) << (i * 8);
        }
        raw
    }
}

/// Core FSE probability distribution header parser (`#[inline(always)]` so
/// `#[autoversion(v3)]` callers avoid redundant CPUID dispatch and inherit BMI1/BMI2).
#[inline(always)]
fn read_probabilities_into_body(
    source: &[u8],
    max_log: u8,
    max_syms: usize,
    probs: &mut [i16],
) -> Result<(usize, u8, usize), FSETableError> {
    use crate::bit_io::GetBitsError;

    let src_len = source.len();
    let total_bits = src_len * 8;
    if total_bits < 4 {
        return Err(FSETableError::GetBitsError(
            GetBitsError::NotEnoughRemainingBits {
                requested: 4,
                remaining: total_bits,
            },
        ));
    }
    let max_syms = max_syms.min(probs.len());

    let mut byte_pos = 0usize;
    let mut bit_buf = load_prob_window(source, 0);
    let mut bit_pos = 4u32;

    let acc_log = ACC_LOG_OFFSET + ((bit_buf & 0xF) as u8);
    if acc_log > max_log {
        return Err(FSETableError::AccLogTooBig {
            got: acc_log,
            max: max_log,
        });
    }
    if acc_log == 0 {
        return Err(FSETableError::AccLogIsZero);
    }

    let probability_sum = 1u32 << acc_log;
    let mut remaining = probability_sum + 1;
    let mut threshold = probability_sum;
    let mut nb_bits = (acc_log as u32) + 1;
    let mut n_syms = 0usize;

    while remaining > 1 {
        if bit_pos >= 32 {
            byte_pos += (bit_pos >> 3) as usize;
            bit_pos &= 7;
            bit_buf = load_prob_window(source, byte_pos);
        }

        let mask = threshold - 1;
        let max = (threshold << 1) - 1;
        let low_threshold = max - remaining;
        let peek = (bit_buf >> bit_pos) as u32;
        let small_value = peek & mask;

        if byte_pos + 8 > src_len {
            let consumed = byte_pos * 8 + bit_pos as usize;
            if consumed + (nb_bits as usize) > total_bits {
                let rem_bits = total_bits.saturating_sub(consumed);
                if !(rem_bits >= (nb_bits - 1) as usize && small_value < low_threshold) {
                    return Err(FSETableError::GetBitsError(
                        GetBitsError::NotEnoughRemainingBits {
                            requested: nb_bits as usize,
                            remaining: rem_bits,
                        },
                    ));
                }
            }
        }

        let value = if small_value < low_threshold {
            bit_pos += nb_bits - 1;
            small_value
        } else {
            bit_pos += nb_bits;
            let unchecked_value = peek & max;
            if unchecked_value > mask {
                unchecked_value - low_threshold
            } else {
                unchecked_value
            }
        };

        let prob = (value as i32) - 1;
        if n_syms >= max_syms {
            return Err(FSETableError::TooManySymbols { got: n_syms + 1 });
        }
        probs[n_syms] = prob as i16;
        n_syms += 1;

        if prob != 0 {
            let dec = if prob > 0 { prob as u32 } else { 1 };
            remaining -= dec;
            if remaining < threshold {
                if remaining <= 1 {
                    break;
                }
                nb_bits = 32 - remaining.leading_zeros();
                threshold = 1u32 << (nb_bits - 1);
            }
        } else {
            // Fast skip further zero probabilities (2 bits each).
            loop {
                if bit_pos >= 56 {
                    byte_pos += (bit_pos >> 3) as usize;
                    bit_pos &= 7;
                    bit_buf = load_prob_window(source, byte_pos);
                }
                if byte_pos + 8 > src_len {
                    let c = byte_pos * 8 + bit_pos as usize;
                    if c + 2 > total_bits {
                        return Err(FSETableError::GetBitsError(
                            GetBitsError::NotEnoughRemainingBits {
                                requested: 2,
                                remaining: total_bits.saturating_sub(c),
                            },
                        ));
                    }
                }
                let skip_amount = ((bit_buf >> bit_pos) & 3) as usize;
                bit_pos += 2;
                if skip_amount > 0 {
                    let new_len = n_syms + skip_amount;
                    if new_len > max_syms {
                        return Err(FSETableError::TooManySymbols { got: new_len });
                    }
                    // Explicit 1..=3 element zeroing avoids LLVM lowering `.fill(0)`
                    // into a libc `memset` GOT call for 2..=6 bytes.
                    let z = &mut probs[n_syms..new_len];
                    z[0] = 0;
                    if z.len() >= 2 {
                        z[1] = 0;
                        if z.len() == 3 {
                            z[2] = 0;
                        }
                    }
                    n_syms = new_len;
                }
                if skip_amount != 3 {
                    break;
                }
            }
        }
    }

    if remaining != 1 {
        return Err(prob_mismatch_err(
            probability_sum + 1 - remaining,
            probability_sum,
            &probs[..n_syms],
        ));
    }

    let bits_read = byte_pos * 8 + bit_pos as usize;
    Ok((bits_read.div_ceil(8), acc_log, n_syms))
}

#[cold]
#[inline(never)]
fn prob_mismatch_err(got: u32, expected_sum: u32, probs: &[i16]) -> FSETableError {
    FSETableError::ProbabilityCounterMismatch {
        got,
        expected_sum,
        symbol_probabilities: probs.iter().map(|&p| p as i32).collect(),
    }
}

#[inline(never)]
fn read_probabilities_into(
    source: &[u8],
    max_log: u8,
    max_syms: usize,
    probs: &mut [i16],
) -> Result<(usize, u8, usize), FSETableError> {
    read_probabilities_into_body(source, max_log, max_syms, probs)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[archmage::arcane]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_packed_decoder_table_v3(
    _token: archmage::X64V3Token,
    table: &mut FSETable,
    source: &[u8],
    max_log: u8,
    dst: &mut [u64],
    sym_base: &[u64; 64],
    sym_buf: &mut [u8; 512],
    symbol_next: &mut [u16; 64],
) -> Result<usize, FSETableError> {
    build_packed_decoder_table_body(table, source, max_log, dst, sym_base, sym_buf, symbol_next)
}

/// Fused single-dispatch probability parse + packed `u64` sequence FSE table build.
/// Uses precomputed compile-time `sym_base: &[u64; 64]` (zero runtime code-table packing)
/// and BMI1/BMI2 (`lzcnt` + `shlx`) in a 2x-unrolled branchless inner loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn build_packed_decoder_table_body(
    table: &mut FSETable,
    source: &[u8],
    max_log: u8,
    dst: &mut [u64],
    sym_base: &[u64; 64],
    sym_buf: &mut [u8; 512],
    symbol_next: &mut [u16; 64],
) -> Result<usize, FSETableError> {
    table.accuracy_log = 0;
    table.packed_num_syms = 0;
    let max_syms = (table.max_symbol as usize + 1).min(table.packed_probs.len());
    let (bytes_read, acc_log, num_syms) =
        read_probabilities_into_body(source, max_log, max_syms, &mut table.packed_probs)?;
    table.accuracy_log = acc_log;
    table.packed_num_syms = num_syms as u8;
    // Mark `table.decode` stale so `ensure_decode_built()` can lazily rebuild
    // it if an RLE block later repeats this table.
    table.decode.clear();

    let probs = &table.packed_probs[..num_syms];
    let table_size = 1usize << acc_log;
    debug_assert!(table_size <= 512 && dst.len() >= table_size && probs.len() <= 64);
    let dst = &mut dst[..table_size];

    let mut negative_idx = table_size;

    // 1. Place -1 probabilities at the top of the table directly in packed form.
    for (symbol, &prob) in probs.iter().enumerate() {
        if prob == -1 {
            negative_idx -= 1;
            let sb = sym_base[symbol & 63];
            dst[negative_idx] = sb | ((acc_log as u64) << 8);
        }
    }

    // 2. Spread positive-probability symbols into compact byte buffer.
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mask = table_size - 1;
    let mut position = 0usize;

    if negative_idx == table_size {
        for (idx, &prob) in probs.iter().enumerate() {
            if prob <= 0 {
                continue;
            }
            symbol_next[idx & 63] = prob as u16;
            let symbol = idx as u8;
            let mut rem = prob as usize;
            while rem >= 4 {
                sym_buf[position] = symbol;
                position = (position + step) & mask;
                sym_buf[position] = symbol;
                position = (position + step) & mask;
                sym_buf[position] = symbol;
                position = (position + step) & mask;
                sym_buf[position] = symbol;
                position = (position + step) & mask;
                rem -= 4;
            }
            for _ in 0..rem {
                sym_buf[position] = symbol;
                position = (position + step) & mask;
            }
        }
    } else {
        for (idx, &prob) in probs.iter().enumerate() {
            if prob <= 0 {
                continue;
            }
            symbol_next[idx & 63] = prob as u16;
            let symbol = idx as u8;
            let mut rem = prob as usize;
            while rem >= 2 {
                sym_buf[position] = symbol;
                position = (position + step) & mask;
                while position >= negative_idx {
                    position = (position + step) & mask;
                }
                sym_buf[position] = symbol;
                position = (position + step) & mask;
                while position >= negative_idx {
                    position = (position + step) & mask;
                }
                rem -= 2;
            }
            if rem != 0 {
                sym_buf[position] = symbol;
                position = (position + step) & mask;
                while position >= negative_idx {
                    position = (position + step) & mask;
                }
            }
        }
    }

    // 3. Emit packed entries directly in one branchless 2x-unrolled pass (`lzcnt` + `shlx`).
    //    `nb = acc_log - (31 - lz) = lz - (31 - acc_log)`.
    let table_size_u32 = table_size as u32;
    let shift_base = (u32::BITS - 1) - (acc_log as u32);
    let (dst_pairs, dst_rem) = dst[..negative_idx].as_chunks_mut::<2>();
    let (sym_pairs, sym_rem) = sym_buf[..negative_idx].as_chunks::<2>();
    for (d_pair, &[sym0, sym1]) in dst_pairs.iter_mut().zip(sym_pairs) {
        let s0 = (sym0 as usize) & 63;
        let ns0 = symbol_next[s0] as u32;
        symbol_next[s0] = (ns0 + 1) as u16;
        let nb0 = ns0.leading_zeros() - shift_base;
        let bl0 = ((ns0 << nb0) - table_size_u32) as u64;
        d_pair[0] = sym_base[s0] | ((nb0 as u64) << 8) | (bl0 << 16);

        let s1 = (sym1 as usize) & 63;
        let ns1 = symbol_next[s1] as u32;
        symbol_next[s1] = (ns1 + 1) as u16;
        let nb1 = ns1.leading_zeros() - shift_base;
        let bl1 = ((ns1 << nb1) - table_size_u32) as u64;
        d_pair[1] = sym_base[s1] | ((nb1 as u64) << 8) | (bl1 << 16);
    }
    if let (Some(slot), Some(&sym)) = (dst_rem.first_mut(), sym_rem.first()) {
        let s = (sym as usize) & 63;
        let ns = symbol_next[s] as u32;
        symbol_next[s] = (ns + 1) as u16;
        let nb = ns.leading_zeros() - shift_base;
        let bl = ((ns << nb) - table_size_u32) as u64;
        *slot = sym_base[s] | ((nb as u64) << 8) | (bl << 16);
    }
    Ok(bytes_read)
}

/// Inlineable weight FSE table builder (`max_log <= 6`, `<= 64` entries, max weight
/// symbol `12` per RFC 8878 §4.2.1.2) so `huff0::build_huffman_decoder` inherits
/// its caller's `#[autoversion(v3)]` CPUID dispatch with zero extra function calls.
///
/// Packed `u32` entry layout:
/// - bits  0..8 : `num_bits` (`0..=6`)
/// - bits  8..16: `base_line` (`0..=63`)
/// - bits 16..24: `symbol` (`0..=12`)
#[inline(always)]
pub(crate) fn build_weight_fse_u32_inline(
    source: &[u8],
    dst: &mut [u32; 64],
) -> Result<(usize, u8), FSETableError> {
    let mut probs = [0i16; 16];
    let (bytes_read, acc_log, num_syms) = read_probabilities_into_body(source, 6, 13, &mut probs)?;
    let table_size = 1usize << acc_log;
    let mut negative_idx = table_size;
    let mut sym_buf = [0u8; 64];
    let mut symbol_next = [0u16; 16];

    for (symbol, &prob) in probs[..num_syms].iter().enumerate() {
        if prob == -1 {
            negative_idx -= 1;
            dst[negative_idx] = (acc_log as u32) | ((symbol as u32) << 16);
        }
    }

    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mask = table_size - 1;
    let mut position = 0usize;

    if negative_idx == table_size {
        for (idx, &prob) in probs[..num_syms].iter().enumerate() {
            if prob <= 0 {
                continue;
            }
            symbol_next[idx & 15] = prob as u16;
            let symbol = idx as u8;
            for _ in 0..prob {
                sym_buf[position] = symbol;
                position = (position + step) & mask;
            }
        }
    } else {
        for (idx, &prob) in probs[..num_syms].iter().enumerate() {
            if prob <= 0 {
                continue;
            }
            symbol_next[idx & 15] = prob as u16;
            let symbol = idx as u8;
            for _ in 0..prob {
                sym_buf[position] = symbol;
                position = (position + step) & mask;
                while position >= negative_idx {
                    position = (position + step) & mask;
                }
            }
        }
    }

    let table_size_u32 = table_size as u32;
    let shift_base = (u32::BITS - 1) - (acc_log as u32);
    for (slot, &sym) in dst[..negative_idx].iter_mut().zip(&sym_buf[..negative_idx]) {
        let s = (sym as usize) & 15;
        let next_state = symbol_next[s] as u32;
        symbol_next[s] = (next_state + 1) as u16;
        let nb = next_state.leading_zeros() - shift_base;
        let bl = (next_state << nb) - table_size_u32;
        *slot = nb | (bl << 8) | ((sym as u32) << 16);
    }

    Ok((bytes_read, acc_log))
}

/// A single entry in an FSE table.
#[derive(Copy, Clone, Debug)]
pub struct Entry {
    /// This value is used as an offset value, and it is added
    /// to a value read from the stream to determine the next state value.
    pub base_line: u32,
    /// How many bits should be read from the stream when decoding this entry.
    pub num_bits: u8,
    /// The byte that should be put in the decode output when encountering this state.
    pub symbol: u8,
}

/// This value is added to the first 4 bits of the stream to determine the
/// `Accuracy_Log`
const ACC_LOG_OFFSET: u8 = 5;

/// A pre-resolved FSE table entry for sequence decoding that eliminates
/// the separate LL_CODE_TABLE / ML_CODE_TABLE lookups.
///
/// Mirrors C zstd's `ZSTD_seqSymbol` layout: 8 bytes, packed so that a
/// single table load gives everything needed to decode a sequence component.
///
/// Fields:
/// - `next_state`: base state for the FSE state transition (Entry::base_line)
/// - `state_bits`: bits to read for the state transition (Entry::num_bits)
/// - `extra_bits`: additional bits to read for the decoded value
/// - `base_value`: baseline value for the decoded output
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct SeqEntry {
    pub base_value: u32,
    pub next_state: u16,
    pub state_bits: u8,
    pub extra_bits: u8,
}

/// Decoder for pre-resolved sequence FSE tables.
///
/// Unlike `FSEDecoder` which returns a raw symbol code, this decoder
/// gives direct access to `base_value` and `extra_bits` without a
/// second lookup through LL_CODE_TABLE or ML_CODE_TABLE.
///
/// The table mask is precomputed to avoid a length load on every state update.
#[allow(dead_code)]
pub struct SeqFSEDecoder<'table> {
    pub state: usize,
    table: &'table [SeqEntry],
    /// Precomputed `table.len() - 1`. Table sizes are always powers of 2.
    mask: usize,
}

#[allow(dead_code)]
impl<'t> SeqFSEDecoder<'t> {
    #[inline(always)]
    pub fn new(table: &'t [SeqEntry]) -> SeqFSEDecoder<'t> {
        SeqFSEDecoder {
            state: 0,
            table,
            mask: table.len().wrapping_sub(1),
        }
    }

    /// Initialize state from the bitstream (reads accuracy_log bits).
    #[inline(always)]
    pub fn init_state(
        &mut self,
        bits: &mut crate::bit_io::BitReaderReversed<'_>,
        accuracy_log: u8,
    ) -> Result<(), FSEDecoderError> {
        if accuracy_log == 0 {
            return Err(FSEDecoderError::TableIsUninitialized);
        }
        let new_state = bits.get_bits(accuracy_log) as usize;
        self.state = new_state & self.mask;
        Ok(())
    }

    /// Read all decode parameters from the current state in one shot.
    /// Returns (base_value, extra_bits, next_state, state_bits).
    #[inline(always)]
    pub fn decode_params(&self) -> (u32, u8, u16, u8) {
        let entry = self.table[self.state];
        (
            entry.base_value,
            entry.extra_bits,
            entry.next_state,
            entry.state_bits,
        )
    }

    /// Apply a pre-read bit value to update state.
    #[inline(always)]
    pub fn apply_state_update(&mut self, next_state: u16, add: u64) {
        let new_state = next_state as usize + add as usize;
        self.state = new_state & self.mask;
    }
}

/// Populate `dst` in-place with pre-resolved SeqEntry values from `fse_table`
/// and `code_table`, reusing `dst`'s existing allocation.
pub(crate) fn build_seq_table_into(
    dst: &mut alloc::vec::Vec<SeqEntry>,
    fse_table: &FSETable,
    code_table: &[(u32, u8)],
) {
    let active_len = fse_table.decode.len();
    let cap = active_len.max(512);
    if dst.len() < cap {
        dst.resize(
            cap,
            SeqEntry {
                base_value: 0,
                extra_bits: 0,
                next_state: 0,
                state_bits: 0,
            },
        );
    }
    let out = &mut dst[..active_len];
    for (slot, entry) in out.iter_mut().zip(&fse_table.decode) {
        let (base_value, extra_bits) = if (entry.symbol as usize) < code_table.len() {
            code_table[entry.symbol as usize]
        } else {
            (0, 0)
        };
        *slot = SeqEntry {
            base_value,
            extra_bits,
            next_state: entry.base_line as u16,
            state_bits: entry.num_bits,
        };
    }
}

/// Build a pre-resolved SeqEntry table from an FSE decode table and a
/// code-to-(baseValue, extraBits) mapping.
///
/// `code_table` maps symbol code -> (base_value, extra_bits).
/// For LL this is LL_CODE_TABLE, for ML this is ML_CODE_TABLE.
/// For OF, base_value = (1 << code) and extra_bits = code.
#[allow(dead_code)]
pub fn build_seq_table(
    fse_table: &FSETable,
    code_table: &[(u32, u8)],
) -> alloc::vec::Vec<SeqEntry> {
    let mut seq = alloc::vec::Vec::new();
    build_seq_table_into(&mut seq, fse_table, code_table);
    seq
}

/// Populate `dst` in-place with pre-resolved offset SeqEntry values,
/// reusing `dst`'s existing allocation.
pub(crate) fn build_seq_table_offset_into(
    dst: &mut alloc::vec::Vec<SeqEntry>,
    fse_table: &FSETable,
) {
    let active_len = fse_table.decode.len();
    let cap = active_len.max(256);
    if dst.len() < cap {
        dst.resize(
            cap,
            SeqEntry {
                base_value: 1,
                extra_bits: 0,
                next_state: 0,
                state_bits: 0,
            },
        );
    }
    let out = &mut dst[..active_len];
    for (slot, entry) in out.iter_mut().zip(&fse_table.decode) {
        let code = entry.symbol;
        *slot = SeqEntry {
            base_value: 1u32.wrapping_shl(u32::from(code)),
            extra_bits: code,
            next_state: entry.base_line as u16,
            state_bits: entry.num_bits,
        };
    }
}

/// Build a pre-resolved SeqEntry table for offset codes.
/// Offset codes have base_value = (1 << code) and extra_bits = code.
#[allow(dead_code)]
pub fn build_seq_table_offset(fse_table: &FSETable) -> alloc::vec::Vec<SeqEntry> {
    let mut seq = alloc::vec::Vec::new();
    build_seq_table_offset_into(&mut seq, fse_table);
    seq
}
