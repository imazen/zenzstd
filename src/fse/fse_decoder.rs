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
    /// The number of times each symbol occurs (The first entry being 0x0, the second being 0x1) and so on
    /// up until the highest possible symbol (255).
    symbol_counter: Vec<u32>,
}

impl FSETable {
    /// Initialize a new empty Finite State Entropy decoding table.
    pub fn new(max_symbol: u8) -> FSETable {
        FSETable {
            max_symbol,
            symbol_probabilities: Vec::with_capacity(256), //will never be more than 256 symbols because u8
            symbol_counter: Vec::with_capacity(256), //will never be more than 256 symbols because u8
            decode: Vec::new(),                      //depending on acc_log.
            accuracy_log: 0,
        }
    }

    /// Reset `self` and update `self`'s state to mirror the provided table.
    pub fn reinit_from(&mut self, other: &Self) {
        self.reset();
        self.symbol_counter.extend_from_slice(&other.symbol_counter);
        self.symbol_probabilities
            .extend_from_slice(&other.symbol_probabilities);
        self.decode.extend_from_slice(&other.decode);
        self.accuracy_log = other.accuracy_log;
    }

    /// Empty the table and clear all internal state.
    pub fn reset(&mut self) {
        self.symbol_counter.clear();
        self.symbol_probabilities.clear();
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
        self.symbol_counter.clear();
    }

    /// Read probabilities from `source` and build directly into a pre-resolved
    /// packed `u64` sequence table (`dst[..1 << acc_log]`) in a single pass,
    /// avoiding building the intermediate `Vec<Entry>` table when decoding
    /// non-RLE sequence blocks.
    ///
    /// `code_table`: `Some(&LL_CODE_TABLE)` or `Some(&ML_CODE_TABLE)` for LL/ML,
    /// or `None` for offsets (`base_value = 1 << sym`, `extra_bits = sym`).
    pub(crate) fn build_packed_decoder(
        &mut self,
        source: &[u8],
        max_log: u8,
        dst: &mut [u64],
        code_table: Option<&[(u32, u8)]>,
    ) -> Result<usize, FSETableError> {
        self.accuracy_log = 0;
        let bytes_read = self.read_probabilities(source, max_log)?;
        self.build_packed_from_probabilities_inner(dst, code_table)?;
        // Mark `self.decode` stale so `ensure_decode_built()` can lazily rebuild
        // it if an RLE block later repeats this table.
        self.decode.clear();
        Ok(bytes_read)
    }

    /// Lazily materialize `self.decode` from `self.symbol_probabilities` if a
    /// table was previously built directly into packed form and is later needed
    /// by the RLE sequence decoder or dictionary copy path.
    pub(crate) fn ensure_decode_built(&mut self) -> Result<(), FSETableError> {
        if self.accuracy_log > 0
            && self.decode.len() != (1usize << self.accuracy_log)
            && !self.symbol_probabilities.is_empty()
        {
            self.build_decoding_table()?;
        }
        Ok(())
    }

    fn build_packed_from_probabilities_inner(
        &self,
        dst: &mut [u64],
        code_table: Option<&[(u32, u8)]>,
    ) -> Result<(), FSETableError> {
        use crate::decoding::scratch::pack_seq_entry;

        let num_syms = self.symbol_probabilities.len();
        if num_syms > self.max_symbol as usize + 1 {
            return Err(FSETableError::TooManySymbols { got: num_syms });
        }

        let acc_log = self.accuracy_log;
        let table_size = 1usize << acc_log;
        debug_assert!(table_size <= 512 && dst.len() >= table_size);
        let dst = &mut dst[..table_size];

        let mut negative_idx = table_size;
        let mut sym_buf = [0u8; 512];
        // Sequence tables have at most 53 symbols (LL<=36, ML<=53, OF<=32).
        let mut symbol_next = [0u16; 64];

        // 1. Place -1 probabilities at the top of the table directly in packed form.
        for (symbol, &prob) in self.symbol_probabilities.iter().enumerate() {
            if prob == -1 {
                negative_idx -= 1;
                let (base_value, extra_bits) = match code_table {
                    Some(ct) => {
                        if symbol < ct.len() {
                            ct[symbol]
                        } else {
                            (0, 0)
                        }
                    }
                    None => (1u32.wrapping_shl(symbol as u32), symbol as u8),
                };
                dst[negative_idx] = pack_seq_entry(base_value, 0, extra_bits, acc_log);
            }
        }

        // 2. Spread positive-probability symbols into compact byte buffer.
        let step = (table_size >> 1) + (table_size >> 3) + 3;
        let mask = table_size - 1;
        let mut position = 0usize;

        if negative_idx == table_size {
            for (idx, &prob) in self.symbol_probabilities.iter().enumerate() {
                if prob <= 0 {
                    continue;
                }
                symbol_next[idx] = prob as u16;
                let symbol = idx as u8;
                for _ in 0..prob {
                    sym_buf[position] = symbol;
                    position = (position + step) & mask;
                }
            }
        } else {
            for (idx, &prob) in self.symbol_probabilities.iter().enumerate() {
                if prob <= 0 {
                    continue;
                }
                symbol_next[idx] = prob as u16;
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

        // 3. Emit packed entries directly in one pass.
        let table_size_u32 = table_size as u32;
        match code_table {
            Some(ct) => {
                for (slot, &sym) in dst[..negative_idx].iter_mut().zip(&sym_buf[..negative_idx]) {
                    let s = sym as usize;
                    let next_state = symbol_next[s] as u32;
                    symbol_next[s] = (next_state + 1) as u16;
                    let high_bit = (u32::BITS - 1) - next_state.leading_zeros();
                    let nb = acc_log - high_bit as u8;
                    let bl = ((next_state << nb) - table_size_u32) as u16;
                    let (base_value, extra_bits) = if s < ct.len() { ct[s] } else { (0, 0) };
                    *slot = pack_seq_entry(base_value, bl, extra_bits, nb);
                }
            }
            None => {
                for (slot, &sym) in dst[..negative_idx].iter_mut().zip(&sym_buf[..negative_idx]) {
                    let s = sym as usize;
                    let next_state = symbol_next[s] as u32;
                    symbol_next[s] = (next_state + 1) as u16;
                    let high_bit = (u32::BITS - 1) - next_state.leading_zeros();
                    let nb = acc_log - high_bit as u8;
                    let bl = ((next_state << nb) - table_size_u32) as u16;
                    *slot = pack_seq_entry(1u32.wrapping_shl(s as u32), bl, sym, nb);
                }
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
        use crate::bit_io::GetBitsError;

        self.symbol_probabilities.clear();
        let total_bits = source.len() * 8;
        if total_bits < 4 {
            return Err(FSETableError::GetBitsError(
                GetBitsError::NotEnoughRemainingBits {
                    requested: 4,
                    remaining: total_bits,
                },
            ));
        }

        #[inline(always)]
        fn load_window(source: &[u8], byte_pos: usize) -> u64 {
            if byte_pos + 8 <= source.len() {
                u64::from_le_bytes(source[byte_pos..byte_pos + 8].try_into().unwrap())
            } else {
                let mut buf = [0u8; 8];
                let avail = source.len().saturating_sub(byte_pos);
                buf[..avail].copy_from_slice(&source[byte_pos..byte_pos + avail]);
                u64::from_le_bytes(buf)
            }
        }

        let mut byte_pos = 0usize;
        let mut bit_buf = load_window(source, 0);
        let mut bit_pos = 0u32;

        self.accuracy_log = ACC_LOG_OFFSET + ((bit_buf & 0xF) as u8);
        bit_pos += 4;
        if self.accuracy_log > max_log {
            return Err(FSETableError::AccLogTooBig {
                got: self.accuracy_log,
                max: max_log,
            });
        }
        if self.accuracy_log == 0 {
            return Err(FSETableError::AccLogIsZero);
        }

        let probability_sum = 1u32 << self.accuracy_log;
        let mut probability_counter = 0u32;
        let max_syms = self.max_symbol as usize + 1;

        while probability_counter < probability_sum {
            if bit_pos >= 32 {
                byte_pos += (bit_pos >> 3) as usize;
                bit_pos &= 7;
                bit_buf = load_window(source, byte_pos);
            }

            let max_remaining_value = probability_sum - probability_counter + 1;
            let bits_to_read = highest_bit_set(max_remaining_value);
            let consumed = byte_pos * 8 + bit_pos as usize;
            if consumed + bits_to_read as usize > total_bits {
                // Match BitReader's exact EOF error if fewer than `bits_to_read` bits remain
                // (unless the smaller code fits in remaining bits, wait: preserve strict check).
                let remaining = total_bits.saturating_sub(consumed);
                let low_threshold = ((1u32 << bits_to_read) - 1) - max_remaining_value;
                let mask = (1u32 << (bits_to_read - 1)) - 1;
                let peek = (bit_buf >> bit_pos) as u32;
                let small_value = peek & mask;
                if !(remaining >= (bits_to_read - 1) as usize && small_value < low_threshold) {
                    return Err(FSETableError::GetBitsError(
                        GetBitsError::NotEnoughRemainingBits {
                            requested: bits_to_read as usize,
                            remaining,
                        },
                    ));
                }
            }

            let unchecked_value = ((bit_buf >> bit_pos) as u32) & ((1u32 << bits_to_read) - 1);
            let low_threshold = ((1u32 << bits_to_read) - 1) - max_remaining_value;
            let mask = (1u32 << (bits_to_read - 1)) - 1;
            let small_value = unchecked_value & mask;

            let value = if small_value < low_threshold {
                bit_pos += bits_to_read - 1;
                small_value
            } else {
                bit_pos += bits_to_read;
                if unchecked_value > mask {
                    unchecked_value - low_threshold
                } else {
                    unchecked_value
                }
            };

            let prob = (value as i32) - 1;
            self.symbol_probabilities.push(prob);

            if prob != 0 {
                if prob > 0 {
                    probability_counter += prob as u32;
                } else {
                    debug_assert!(prob == -1);
                    probability_counter += 1;
                }
            } else {
                // Fast skip further zero probabilities (2 bits each).
                loop {
                    if bit_pos >= 56 {
                        byte_pos += (bit_pos >> 3) as usize;
                        bit_pos &= 7;
                        bit_buf = load_window(source, byte_pos);
                    }
                    let c = byte_pos * 8 + bit_pos as usize;
                    if c + 2 > total_bits {
                        return Err(FSETableError::GetBitsError(
                            GetBitsError::NotEnoughRemainingBits {
                                requested: 2,
                                remaining: total_bits.saturating_sub(c),
                            },
                        ));
                    }
                    let skip_amount = ((bit_buf >> bit_pos) & 3) as usize;
                    bit_pos += 2;
                    if skip_amount > 0 {
                        let new_len = self.symbol_probabilities.len() + skip_amount;
                        if new_len > max_syms {
                            return Err(FSETableError::TooManySymbols { got: new_len });
                        }
                        self.symbol_probabilities.resize(new_len, 0);
                    }
                    if skip_amount != 3 {
                        break;
                    }
                }
            }
            if self.symbol_probabilities.len() > max_syms {
                return Err(FSETableError::TooManySymbols {
                    got: self.symbol_probabilities.len(),
                });
            }
        }

        if probability_counter != probability_sum {
            return Err(FSETableError::ProbabilityCounterMismatch {
                got: probability_counter,
                expected_sum: probability_sum,
                symbol_probabilities: self.symbol_probabilities.clone(),
            });
        }

        let bits_read = byte_pos * 8 + bit_pos as usize;
        Ok(bits_read.div_ceil(8))
    }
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

fn highest_bit_set(x: u32) -> u32 {
    assert!(x > 0);
    u32::BITS - x.leading_zeros()
}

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
