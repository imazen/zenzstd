//! Utilities for decoding Huff0 encoded huffman data.

use crate::bit_io::BitReaderReversed;
use crate::decoding::errors::HuffmanTableError;
use alloc::vec::Vec;

/// The Zstandard specification limits the maximum length of a code to 11 bits.
pub(crate) const MAX_MAX_NUM_BITS: u8 = 11;

/// Minimum table size: always at least `1 << MAX_MAX_NUM_BITS` = 2048 entries.
/// The table is padded to this constant size so the mask is known at compile time,
/// enabling LLVM to fold the `& mask` into addressing and elide bounds checks.
const TABLE_SIZE: usize = 1 << MAX_MAX_NUM_BITS;
#[allow(dead_code)]
const TABLE_MASK: usize = TABLE_SIZE - 1;
/// 11-bit double-symbol (X2) table size (`2048` entries = 8 KiB): fits cleanly in L1d,
/// builds 2× faster than 12-bit, and allows 5 X2 lookups per 64-bit sentinel-bit refill
/// (`5 * 11 = 55 <= 56` bits, decoding up to 10 symbols per refill).
pub(crate) const X2_TABLE_BITS: u8 = 11;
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
#[derive(Clone)]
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
    rank_start_x1: [u16; 12],
    /// The weight of a symbol is the number of occurences in a table.
    /// Stored inline (256 bytes) to eliminate heap allocation and per-block
    /// stack-to-Vec copies; `weights[..num_weights + 1]` includes the inferred
    /// final symbol's weight after `build_decoder`.
    weights: [u8; 256],
    num_weights: u16,
    /// The maximum size in bits a prefix code in the encoded data can be.
    /// This value is used so that the decoder knows how many bits
    /// to read from the bitstream before checking the table. This
    /// value must be 11 or lower.
    pub max_num_bits: u8,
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
            weights: [0; 256],
            num_weights: 0,
            max_num_bits: 0,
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
        self.weights = other.weights;
        self.num_weights = other.num_weights;
        self.max_num_bits = other.max_num_bits;
    }

    /// Return the full symbol weight table (including the inferred final symbol's
    /// weight), its active symbol count (`max_symbol + 1`), and `max_num_bits`.
    /// Returns `None` if the table has not been initialized.
    pub(crate) fn full_weights(&self) -> Option<([u8; 256], usize, u8)> {
        let len = self.num_weights as usize;
        if self.max_num_bits == 0 || len == 0 || len >= 256 {
            return None;
        }
        let mut out = [0u8; 256];
        out[..=len].copy_from_slice(&self.weights[..=len]);
        Some((out, len + 1, self.max_num_bits))
    }

    /// Completely empty the table of all data, keeping backing allocations warm.
    pub fn reset(&mut self) {
        self.x2_ready = false;
        self.x2_profitable = false;
        self.min_num_bits = 0;
        self.num_weights = 0;
        self.max_num_bits = 0;
    }

    /// Read from `source` and decode the input, populating the huffman decoding table.
    ///
    /// Returns the number of bytes read.
    #[inline(never)]
    pub fn build_decoder(&mut self, source: &[u8]) -> Result<u32, HuffmanTableError> {
        let mut weight_fse = [0u32; 64];
        let mut sorted_syms = [0u8; 256];
        self.build_decoder_with_scratch(source, &mut weight_fse, &mut sorted_syms)
    }

    /// Single-dispatch `build_decoder` reusing caller-owned `weight_fse` and
    /// `sorted_syms` scratch buffers so hot Huffman block decodes avoid 512 bytes
    /// of stack zeroing and redundant CPUID dispatches.
    #[inline(always)]
    pub(crate) fn build_decoder_with_scratch(
        &mut self,
        source: &[u8],
        weight_fse: &mut [u32; 64],
        sorted_syms: &mut [u8; 256],
    ) -> Result<u32, HuffmanTableError> {
        self.x2_ready = false;
        if self.decode.len() < TABLE_SIZE {
            self.decode.resize(TABLE_SIZE, 0);
        }
        let decode: &mut [u16; TABLE_SIZE] = (&mut self.decode[..TABLE_SIZE])
            .try_into()
            .expect("decode table must be TABLE_SIZE entries");

        let (bytes_used, num_weights, max_bits, min_b, x2_prof) = build_huffman_decoder_fused(
            source,
            &mut self.weights,
            decode,
            &mut self.rank_start_x1,
            weight_fse,
            sorted_syms,
        )?;
        self.num_weights = num_weights;
        self.max_num_bits = max_bits;
        self.min_num_bits = min_b;
        self.x2_profitable = x2_prof;
        Ok(bytes_used)
    }
}

/// Fused single-CPUID-dispatch Huffman table builder: parses FSE/raw weights,
/// decodes the 2-stream weight FSE, counting-sorts symbols, and populates the
/// 2048-entry 11-bit X1 decode table in one `#[autoversion(v3)]` function.
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
fn build_huffman_decoder_fused(
    source: &[u8],
    weights: &mut [u8; 256],
    decode: &mut [u16; TABLE_SIZE],
    rank_start_x1: &mut [u16; 12],
    weight_fse: &mut [u32; 64],
    sorted_syms: &mut [u8; 256],
) -> Result<(u32, u16, u8, u8, bool), HuffmanTableError> {
    use HuffmanTableError as err;

    if source.is_empty() {
        return Err(err::SourceIsEmpty);
    }
    let header = source[0];
    let mut bits_read = 8usize;
    let num_weights: usize;

    match header {
        0..=127 => {
            let fse_stream = &source[1..];
            if header as usize > fse_stream.len() {
                return Err(err::NotEnoughBytesForWeights {
                    got_bytes: fse_stream.len(),
                    expected_bytes: header,
                });
            }
            let (bytes_used_by_fse_header, acc_log) =
                crate::fse::build_weight_fse_u32_inline(fse_stream, weight_fse)?;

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
            bits_read += (bytes_used_by_fse_header + compressed_length) * 8;

            num_weights =
                decode_fse_weights_stack(compressed_weights, weight_fse, acc_log, weights)?;
        }
        _ => {
            let weights_raw = &source[1..];
            num_weights = (header - 127) as usize;
            let bytes_needed = num_weights.div_ceil(2);

            if weights_raw.len() < bytes_needed {
                return Err(err::NotEnoughBytesInSource {
                    got: weights_raw.len(),
                    need: bytes_needed,
                });
            }

            let pairs = num_weights / 2;
            for i in 0..pairs {
                let b = weights_raw[i];
                weights[i * 2] = b >> 4;
                weights[i * 2 + 1] = b & 0xF;
            }
            if num_weights & 1 != 0 {
                weights[num_weights - 1] = weights_raw[pairs] >> 4;
            }
            bits_read += num_weights * 4;
        }
    }

    let (max_bits, min_b, x2_prof) =
        build_x1_from_weights(weights, num_weights, decode, rank_start_x1, sorted_syms)?;
    Ok((
        bits_read.div_ceil(8) as u32,
        num_weights as u16,
        max_bits,
        min_b,
        x2_prof,
    ))
}

/// Read `n` bits (`0..=6`) from MSB of left-aligned `u64` (branchless).
#[inline(always)]
fn take_top_weight_bits(b: &mut u64, n: u32) -> usize {
    let v = ((*b >> 1) >> (63 - n)) as usize;
    *b <<= n;
    v
}

/// Decode two interleaved FSE weight streams directly from a `[u32; 64]`
/// table without `BitReaderReversed` or heap allocations.
#[inline(always)]
fn decode_fse_weights_stack(
    src: &[u8],
    fse: &[u32; 64],
    acc_log: u8,
    wbuf: &mut [u8; 256],
) -> Result<usize, HuffmanTableError> {
    use HuffmanTableError as err;

    if acc_log == 0 {
        return Err(crate::decoding::errors::FSEDecoderError::TableIsUninitialized.into());
    }
    let Some(&last) = src.last() else {
        return Err(err::ExtraPadding { skipped_bits: 9 });
    };
    if last == 0 {
        return Err(err::ExtraPadding { skipped_bits: 9 });
    }
    let pad = last.leading_zeros() as isize + 1;
    let mut bits_rem = (src.len() as isize) * 8 - pad;
    let fse_mask = (1usize << acc_log) - 1;

    // Load initial `u64` window to read both initial states (`2 * acc_log <= 12` bits).
    let (mut st1, mut st2);
    if bits_rem >= 64 {
        let total_bytes = (bits_rem as usize).div_ceil(8);
        let idx = total_bytes - 8;
        let bit_off = (total_bytes * 8 - bits_rem as usize) as u32;
        let mut b = u64::from_le_bytes(src[idx..idx + 8].try_into().unwrap()) << bit_off;
        st1 = fse[take_top_weight_bits(&mut b, acc_log as u32) & fse_mask];
        st2 = fse[take_top_weight_bits(&mut b, acc_log as u32) & fse_mask];
        bits_rem -= (acc_log as isize) * 2;
    } else {
        let mut b = if bits_rem > 0 {
            let shift = 64 - bits_rem as usize;
            if src.len() >= 8 {
                u64::from_le_bytes(src[..8].try_into().unwrap()) << shift
            } else {
                let nbytes = (bits_rem as usize).div_ceil(8);
                let mut raw = 0u64;
                for (i, &byte) in src[..nbytes].iter().enumerate() {
                    raw |= (byte as u64) << (i * 8);
                }
                raw << shift
            }
        } else {
            0
        };
        st1 = fse[take_top_weight_bits(&mut b, acc_log as u32) & fse_mask];
        st2 = fse[take_top_weight_bits(&mut b, acc_log as u32) & fse_mask];
        bits_rem -= (acc_log as isize) * 2;
    }

    let mut wlen = 0usize;

    // Fast loop: reload once per 4+ weight pairs while `bits_rem >= 64`.
    while bits_rem >= 64 + 12 && wlen + 2 <= 255 {
        let total_bytes = (bits_rem as usize).div_ceil(8);
        let idx = total_bytes - 8;
        let bit_off = (total_bytes * 8 - bits_rem as usize) as u32;
        let mut b = u64::from_le_bytes(src[idx..idx + 8].try_into().unwrap()) << bit_off;
        let mut avail = 64 - bit_off as isize;
        while avail >= 12 && bits_rem >= 64 + 12 && wlen + 2 <= 255 {
            wbuf[wlen] = (st1 >> 16) as u8;
            wbuf[wlen + 1] = (st2 >> 16) as u8;
            wlen += 2;
            let n1 = st1 & 0xFF;
            let add1 = take_top_weight_bits(&mut b, n1);
            st1 = fse[(((st1 >> 8) & 0xFF) as usize + add1) & fse_mask];
            let n2 = st2 & 0xFF;
            let add2 = take_top_weight_bits(&mut b, n2);
            st2 = fse[(((st2 >> 8) & 0xFF) as usize + add2) & fse_mask];
            let tot = (n1 + n2) as isize;
            avail -= tot;
            bits_rem -= tot;
        }
    }

    // Drain 64..75 remaining bits (single 8-byte load).
    if bits_rem >= 64 {
        let total_bytes = (bits_rem as usize).div_ceil(8);
        let idx = total_bytes - 8;
        let bit_off = (total_bytes * 8 - bits_rem as usize) as u32;
        let mut b = u64::from_le_bytes(src[idx..idx + 8].try_into().unwrap()) << bit_off;
        while bits_rem >= 64 {
            if wlen > 255 {
                return Err(err::TooManyWeights { got: wlen });
            }
            wbuf[wlen] = (st1 >> 16) as u8;
            wlen += 1;
            let n1 = st1 & 0xFF;
            let add1 = take_top_weight_bits(&mut b, n1);
            bits_rem -= n1 as isize;
            st1 = fse[(((st1 >> 8) & 0xFF) as usize + add1) & fse_mask];
            if bits_rem < 0 {
                if wlen > 255 {
                    return Err(err::TooManyWeights { got: wlen });
                }
                wbuf[wlen] = (st2 >> 16) as u8;
                wlen += 1;
                return Ok(wlen);
            }
            if wlen >= 256 {
                return Err(err::TooManyWeights { got: wlen });
            }
            wbuf[wlen] = (st2 >> 16) as u8;
            wlen += 1;
            let n2 = st2 & 0xFF;
            let add2 = take_top_weight_bits(&mut b, n2);
            bits_rem -= n2 as isize;
            st2 = fse[(((st2 >> 8) & 0xFF) as usize + add2) & fse_mask];
            if bits_rem < 0 {
                if wlen > 255 {
                    return Err(err::TooManyWeights { got: wlen });
                }
                wbuf[wlen] = (st1 >> 16) as u8;
                wlen += 1;
                return Ok(wlen);
            }
            if wlen > 255 {
                return Err(err::TooManyWeights { got: wlen });
            }
        }
    }

    // Final <= 63 bits: load remaining prefix bytes left-aligned with zero pad
    // (single u64 load when `src.len() >= 8`, avoiding libc `memcpy` PLT calls).
    let mut b = if bits_rem > 0 {
        let shift = 64 - bits_rem as usize;
        if src.len() >= 8 {
            u64::from_le_bytes(src[..8].try_into().unwrap()) << shift
        } else {
            let nbytes = (bits_rem as usize).div_ceil(8);
            let mut raw = 0u64;
            for (i, &byte) in src[..nbytes].iter().enumerate() {
                raw |= (byte as u64) << (i * 8);
            }
            raw << shift
        }
    } else {
        0
    };

    loop {
        if wlen > 255 {
            return Err(err::TooManyWeights { got: wlen });
        }
        wbuf[wlen] = (st1 >> 16) as u8;
        wlen += 1;
        let n1 = st1 & 0xFF;
        let add1 = take_top_weight_bits(&mut b, n1);
        bits_rem -= n1 as isize;
        st1 = fse[(((st1 >> 8) & 0xFF) as usize + add1) & fse_mask];

        if bits_rem < 0 {
            if wlen > 255 {
                return Err(err::TooManyWeights { got: wlen });
            }
            wbuf[wlen] = (st2 >> 16) as u8;
            wlen += 1;
            break;
        }

        if wlen >= 256 {
            return Err(err::TooManyWeights { got: wlen });
        }
        wbuf[wlen] = (st2 >> 16) as u8;
        wlen += 1;
        let n2 = st2 & 0xFF;
        let add2 = take_top_weight_bits(&mut b, n2);
        bits_rem -= n2 as isize;
        st2 = fse[(((st2 >> 8) & 0xFF) as usize + add2) & fse_mask];

        if bits_rem < 0 {
            if wlen > 255 {
                return Err(err::TooManyWeights { got: wlen });
            }
            wbuf[wlen] = (st1 >> 16) as u8;
            wlen += 1;
            break;
        }
        if wlen > 255 {
            return Err(err::TooManyWeights { got: wlen });
        }
    }

    Ok(wlen)
}

/// Single fused pass: validate weights, count weight ranks, infer final weight,
/// counting-sort symbols directly by weight, and sequentially fill the 2048-entry
/// 11-bit X1 decode table using power-of-2 constant-width / AVX2 chunk stores.
#[inline(always)]
fn build_x1_from_weights(
    weights: &mut [u8; 256],
    num_weights: usize,
    decode: &mut [u16; TABLE_SIZE],
    rank_start_x1: &mut [u16; 12],
    sorted_syms: &mut [u8; 256],
) -> Result<(u8, u8, bool), HuffmanTableError> {
    use HuffmanTableError as err;

    if num_weights >= 256 {
        return Err(err::TooManyWeights { got: num_weights });
    }

    // 1. 4-lane branchless weight-rank histogram (`4 × [u16; 16]`) to avoid
    //    store-to-load forwarding stalls on consecutive zero weights (common in
    //    ASCII/text Huffman trees) and sum all 4 lanes with 3 `vpaddw` ops.
    let mut r0 = [0u16; 16];
    let mut r1 = [0u16; 16];
    let mut r2 = [0u16; 16];
    let mut r3 = [0u16; 16];
    let mut high_bits = 0u8;
    let (w_quads, w_rem) = weights[..num_weights].as_chunks::<4>();
    for &[a, b, c, d] in w_quads {
        high_bits |= (a | b | c | d) & 0xF0;
        r0[(a & 15) as usize] += 1;
        r1[(b & 15) as usize] += 1;
        r2[(c & 15) as usize] += 1;
        r3[(d & 15) as usize] += 1;
    }
    for &w in w_rem {
        high_bits |= w & 0xF0;
        r0[(w & 15) as usize] += 1;
    }
    let mut weight_ranks = [0u32; 16];
    for i in 0..16 {
        weight_ranks[i] = (r0[i] + r1[i] + r2[i] + r3[i]) as u32;
    }
    if high_bits != 0
        || (weight_ranks[12] | weight_ranks[13] | weight_ranks[14] | weight_ranks[15]) != 0
    {
        for &w in &weights[..num_weights] {
            if w > MAX_MAX_NUM_BITS {
                return Err(err::WeightBiggerThanMaxNumBits { got: w });
            }
        }
    }

    let mut weight_sum = 0u32;
    for (i, &cnt) in weight_ranks[1..=MAX_MAX_NUM_BITS as usize]
        .iter()
        .enumerate()
    {
        weight_sum += cnt << i;
    }
    if weight_sum == 0 {
        return Err(err::MissingWeights);
    }

    let max_bits = highest_bit_set(weight_sum) as u8;
    let left_over = (1u32 << max_bits) - weight_sum;
    if !left_over.is_power_of_two() {
        return Err(err::LeftoverIsNotAPowerOf2 { got: left_over });
    }

    let last_weight = highest_bit_set(left_over) as u8;
    if max_bits > MAX_MAX_NUM_BITS {
        return Err(err::MaxBitsTooHigh { got: max_bits });
    }

    weights[num_weights] = last_weight;
    weight_ranks[last_weight as usize] += 1;

    // 2. Compute rank offsets, canonical table starts, min_num_bits, and X2 heuristic
    //    in one tiny 1..=max_bits loop (`b = max_bits + 1 - w`).
    let mut rank_off = [0usize; 12];
    let mut acc = 0usize;
    rank_start_x1[max_bits as usize] = 0;
    let mut min_b = max_bits;
    let mut short_mass = 0u32;
    let cap = 5u8.min(max_bits);

    for w in 1..=max_bits as usize {
        let cnt = weight_ranks[w];
        rank_off[w] = acc;
        acc += cnt as usize;
        let b = (max_bits as usize) + 1 - w;
        rank_start_x1[b - 1] = rank_start_x1[b] + ((cnt as u16) << (MAX_MAX_NUM_BITS as usize - b));
        if cnt > 0 {
            min_b = b as u8;
            if (b as u8) <= cap {
                short_mass += cnt << (X2_TABLE_BITS - b as u8);
            }
        }
    }
    debug_assert_eq!(rank_start_x1[0] as usize, TABLE_SIZE);

    // 3. Counting-sort active symbols directly by weight into caller-provided scratch.
    let mut cursor = rank_off;
    for (sym, &w) in weights[..=num_weights].iter().enumerate() {
        if w != 0 {
            let wi = (w as usize) & 15;
            let idx = cursor[wi];
            cursor[wi] = idx + 1;
            sorted_syms[idx] = sym as u8;
        }
    }

    // 4. Fill `decode[0..2048]` strictly sequentially with power-of-2 specialized stores.
    let mut pos = 0usize;
    for w in 1..=max_bits as usize {
        let count = weight_ranks[w] as usize;
        if count == 0 {
            continue;
        }
        let b = (max_bits as usize) + 1 - w;
        let start = rank_off[w];
        let syms = &sorted_syms[start..start + count];
        let b_u16 = b as u16;
        match b {
            11 => {
                for &sym in syms {
                    decode[pos & TABLE_MASK] = b_u16 | ((sym as u16) << 8);
                    pos += 1;
                }
            }
            10 => {
                for &sym in syms {
                    let packed = b_u16 | ((sym as u16) << 8);
                    let at = pos & (TABLE_SIZE - 2);
                    decode[at..at + 2].copy_from_slice(&[packed; 2]);
                    pos += 2;
                }
            }
            9 => {
                for &sym in syms {
                    let packed = b_u16 | ((sym as u16) << 8);
                    let at = pos & (TABLE_SIZE - 4);
                    decode[at..at + 4].copy_from_slice(&[packed; 4]);
                    pos += 4;
                }
            }
            8 => {
                for &sym in syms {
                    let packed = b_u16 | ((sym as u16) << 8);
                    let at = pos & (TABLE_SIZE - 8);
                    decode[at..at + 8].copy_from_slice(&[packed; 8]);
                    pos += 8;
                }
            }
            _ => {
                let len = 1usize << (MAX_MAX_NUM_BITS as usize - b);
                for &sym in syms {
                    let packed = b_u16 | ((sym as u16) << 8);
                    if let Some(run) = decode.get_mut(pos..pos + len) {
                        run.as_chunks_mut::<16>().0.fill([packed; 16]);
                    }
                    pos += len;
                }
            }
        }
    }

    Ok((max_bits, min_b, short_mass >= (X2_TABLE_SIZE as u32 / 2)))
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

/// Populate the 2048-entry 11-bit X2 table from the 2048-entry 11-bit X1 table
/// using canonical-rank spans so single-symbol ranges compile to wide SIMD fills.
///
/// Packed `u32` entry layout:
/// - bits  0..8 : `total_bits` (1..=11)
/// - bits  8..16: `sym0`
/// - bits 16..24: `sym1` (0 when single-symbol)
/// - bits 24..32: symbol count (`1` or `2`)
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
fn fill_x2_table_inner(
    x1: &[u16; TABLE_SIZE],
    x2: &mut [u32; X2_TABLE_SIZE],
    rank_start_x1: &[u16; 12],
    max_bits: u8,
    max_first_for_pair: u8,
) {
    let mut i1 = 0usize;
    while i1 < TABLE_SIZE {
        let e0 = x1[i1];
        let b0 = e0 as u8;
        let span = 1usize << (MAX_MAX_NUM_BITS - b0);
        let one = (e0 as u32) | (1u32 << 24);
        if b0 > max_first_for_pair {
            x2[i1..i1 + span].fill(one);
        } else {
            let max_b1 = X2_TABLE_BITS - b0;
            let cutoff = if max_b1 >= max_bits {
                0
            } else {
                rank_start_x1[max_b1 as usize] as usize
            };
            let step = 1usize << b0;
            let first_pair = cutoff.div_ceil(step).min(span);
            if first_pair > 0 {
                x2[i1..i1 + first_pair].fill(one);
            }
            let base_two = (b0 as u32) | ((e0 as u32) & 0xFF00) | (2u32 << 24);
            let mut rem = first_pair * step;
            for dst in &mut x2[i1 + first_pair..i1 + span] {
                let e1 = x1[rem & TABLE_MASK];
                *dst = (base_two + (e1 as u8 as u32)) | (((e1 >> 8) as u32) << 16);
                rem += step;
            }
        }
        i1 += span;
    }
}

/// Assert that the provided value is greater than zero, and returns the
/// 32 - the number of leading zeros
fn highest_bit_set(x: u32) -> u32 {
    assert!(x > 0);
    u32::BITS - x.leading_zeros()
}
