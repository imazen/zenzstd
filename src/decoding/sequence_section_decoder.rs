use super::super::blocks::sequence_section::ModeType;
use super::super::blocks::sequence_section::Sequence;
use super::super::blocks::sequence_section::SequencesHeader;
use super::scratch::{DecodedSeq, DecoderScratch, FSEScratch, PackedSeqTables, SEQ_BATCH_SIZE};
use crate::bit_io::BitReaderReversed;
use crate::blocks::sequence_section::{
    MAX_LITERAL_LENGTH_CODE, MAX_MATCH_LENGTH_CODE, MAX_OFFSET_CODE,
};
use crate::decoding::errors::{DecodeSequenceError, DecompressBlockError, ExecuteSequencesError};
use crate::fse::FSEDecoder;
use alloc::vec::Vec;

/// Decode the provided source as a series of sequences into the supplied `target`.
/// This is the old two-pass decode path, kept as a fallback for testing/validation.
/// The fused decode_and_execute_sequences is used by default.
#[allow(dead_code)]
pub fn decode_sequences(
    section: &SequencesHeader,
    source: &[u8],
    scratch: &mut FSEScratch,
    target: &mut Vec<Sequence>,
) -> Result<(), DecodeSequenceError> {
    let bytes_read = maybe_update_fse_tables(section, source, scratch, None)?;
    scratch.ensure_decodes_built()?;

    vprintln!("Updating tables used {} bytes", bytes_read);

    let bit_stream = &source[bytes_read..];

    let mut br = BitReaderReversed::new(bit_stream);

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
        return Err(DecodeSequenceError::ExtraPadding { skipped_bits });
    }

    if scratch.ll_rle.is_some() || scratch.ml_rle.is_some() || scratch.of_rle.is_some() {
        decode_sequences_with_rle(section, &mut br, scratch, target)
    } else {
        decode_sequences_without_rle(section, &mut br, scratch, target)
    }
}

#[allow(clippy::needless_range_loop)] // indexed loop intentional: seq_idx drives last-sequence branching
fn decode_sequences_with_rle(
    section: &SequencesHeader,
    br: &mut BitReaderReversed<'_>,
    scratch: &FSEScratch,
    target: &mut Vec<Sequence>,
) -> Result<(), DecodeSequenceError> {
    let mut ll_dec = FSEDecoder::new(&scratch.literal_lengths);
    let mut ml_dec = FSEDecoder::new(&scratch.match_lengths);
    let mut of_dec = FSEDecoder::new(&scratch.offsets);

    if scratch.ll_rle.is_none() {
        ll_dec.init_state(br)?;
    }
    if scratch.of_rle.is_none() {
        of_dec.init_state(br)?;
    }
    if scratch.ml_rle.is_none() {
        ml_dec.init_state(br)?;
    }

    let num_sequences = section.num_sequences as usize;
    target.clear();
    target.resize(
        num_sequences,
        Sequence {
            ll: 0,
            ml: 0,
            of: 0,
        },
    );

    let ll_rle = scratch.ll_rle;
    let ml_rle = scratch.ml_rle;
    let of_rle = scratch.of_rle;

    for seq_idx in 0..num_sequences {
        // Get the codes from either the RLE byte or from the fused decode+params
        let (ll_code, ll_nbits) = match ll_rle {
            Some(rle) => (rle, 0u8),
            None => {
                let (sym, nbits, _baseline) = ll_dec.decode_and_params();
                (sym, nbits)
            }
        };
        let (ml_code, ml_nbits) = match ml_rle {
            Some(rle) => (rle, 0u8),
            None => {
                let (sym, nbits, _baseline) = ml_dec.decode_and_params();
                (sym, nbits)
            }
        };
        let (of_code, of_nbits) = match of_rle {
            Some(rle) => (rle, 0u8),
            None => {
                let (sym, nbits, _baseline) = of_dec.decode_and_params();
                (sym, nbits)
            }
        };

        let (ll_value, ll_extra_bits) = lookup_ll_code(ll_code);
        let (ml_value, ml_extra_bits) = lookup_ml_code(ml_code);

        if of_code > MAX_OFFSET_CODE {
            return Err(DecodeSequenceError::UnsupportedOffset {
                offset_code: of_code,
            });
        }

        let (obits, ml_add, ll_add);

        if seq_idx + 1 < num_sequences {
            let extra_sum = of_code + ml_extra_bits + ll_extra_bits;
            let state_sum = ll_nbits + ml_nbits + of_nbits;
            let total = extra_sum + state_sum;

            let (ll_state_add, ml_state_add, of_state_add);

            if total <= 56 {
                if br.bits_consumed() + total > 64 {
                    br.refill_unconditional();
                }
                obits = br.peek_and_advance(of_code);
                ml_add = br.peek_and_advance(ml_extra_bits);
                ll_add = br.peek_and_advance(ll_extra_bits);
                ll_state_add = br.peek_and_advance(ll_nbits);
                ml_state_add = br.peek_and_advance(ml_nbits);
                of_state_add = br.peek_and_advance(of_nbits);
            } else {
                (obits, ml_add, ll_add) = br.get_bits_triple(of_code, ml_extra_bits, ll_extra_bits);
                (ll_state_add, ml_state_add, of_state_add) =
                    br.get_bits_triple(ll_nbits, ml_nbits, of_nbits);
            }

            if ll_rle.is_none() {
                ll_dec.apply_state_update(ll_state_add);
            }
            if ml_rle.is_none() {
                ml_dec.apply_state_update(ml_state_add);
            }
            if of_rle.is_none() {
                of_dec.apply_state_update(of_state_add);
            }
        } else {
            (obits, ml_add, ll_add) = br.get_bits_triple(of_code, ml_extra_bits, ll_extra_bits);
        }

        let offset = obits as u32 + (1u32 << of_code);

        if offset == 0 {
            return Err(DecodeSequenceError::ZeroOffset);
        }

        target[seq_idx] = Sequence {
            ll: ll_value + ll_add as u32,
            ml: ml_value + ml_add as u32,
            of: offset,
        };

        if br.bits_remaining() < 0 {
            return Err(DecodeSequenceError::NotEnoughBytesForNumSequences);
        }
    }

    if br.bits_remaining() > 0 {
        Err(DecodeSequenceError::ExtraBits {
            bits_remaining: br.bits_remaining(),
        })
    } else {
        Ok(())
    }
}

fn decode_sequences_without_rle(
    section: &SequencesHeader,
    br: &mut BitReaderReversed<'_>,
    scratch: &FSEScratch,
    target: &mut Vec<Sequence>,
) -> Result<(), DecodeSequenceError> {
    let mut ll_dec = FSEDecoder::new(&scratch.literal_lengths);
    let mut ml_dec = FSEDecoder::new(&scratch.match_lengths);
    let mut of_dec = FSEDecoder::new(&scratch.offsets);

    ll_dec.init_state(br)?;
    of_dec.init_state(br)?;
    ml_dec.init_state(br)?;

    let num_sequences = section.num_sequences as usize;
    target.clear();
    // Pre-size the vec so we can write directly by index instead of pushing.
    // This eliminates the capacity check on every iteration.
    target.resize(
        num_sequences,
        Sequence {
            ll: 0,
            ml: 0,
            of: 0,
        },
    );

    decode_sequences_fast(br, &mut ll_dec, &mut ml_dec, &mut of_dec, target)
}

/// Core decode loop with single-refill-per-sequence optimization.
///
/// Each sequence needs at most ~45 bits (3 extra-bit reads + 3 state updates).
/// With a 64-bit container and max 8 bits consumed before a refill, we can do
/// one refill at the top of the loop and then extract all 6 values without any
/// intermediate refill checks.
///
/// The loop also fuses symbol decoding with state-update parameter extraction
/// using `decode_and_params()` to avoid redundant Entry reads.
///
/// The target slice is pre-sized by the caller; we write by index to avoid
/// per-iteration capacity checks from Vec::push.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // indexed loop intentional: seq_idx drives last-sequence branching
fn decode_sequences_fast(
    br: &mut BitReaderReversed<'_>,
    ll_dec: &mut FSEDecoder<'_>,
    ml_dec: &mut FSEDecoder<'_>,
    of_dec: &mut FSEDecoder<'_>,
    target: &mut [Sequence],
) -> Result<(), DecodeSequenceError> {
    let num_sequences = target.len();
    for seq_idx in 0..num_sequences {
        // Fuse decode_symbol + state_update_params into one Entry read each.
        let (of_code, of_nbits, _of_baseline) = of_dec.decode_and_params();
        let (ml_code, ml_nbits, _ml_baseline) = ml_dec.decode_and_params();
        let (ll_code, ll_nbits, _ll_baseline) = ll_dec.decode_and_params();

        let (ll_value, ll_extra_bits) = lookup_ll_code(ll_code);
        let (ml_value, ml_extra_bits) = lookup_ml_code(ml_code);

        if of_code > MAX_OFFSET_CODE {
            return Err(DecodeSequenceError::UnsupportedOffset {
                offset_code: of_code,
            });
        }

        // Total bits needed: of_code + ml_extra_bits + ll_extra_bits for values,
        // plus ll_nbits + ml_nbits + of_nbits for state updates.
        // Max per zstd spec: of_code<=31, ml_extra<=16, ll_extra<=16, states<=9+9+8=26
        // Worst case total: 31+16+16+26 = 89 bits > 56.
        // So we need up to two refills: one for extra bits, one for state updates.
        //
        // Strategy: use get_bits_triple for the extra bits (which handles its own
        // refill), then use get_bits_triple for the state updates.
        // But we can often do it in a single refill if the total is <= 56.
        let extra_sum = of_code + ml_extra_bits + ll_extra_bits;
        let state_sum = ll_nbits + ml_nbits + of_nbits;

        let (obits, ml_add, ll_add, ll_state_add, ml_state_add, of_state_add);

        if seq_idx + 1 < num_sequences {
            // Common case: both extra bits and state update bits fit in 56 total
            let total = extra_sum + state_sum;
            if total <= 56 {
                // Single refill covers everything
                if br.bits_consumed() + total > 64 {
                    br.refill_unconditional();
                }
                // Extract all values without any further refill checks
                obits = br.peek_and_advance(of_code);
                ml_add = br.peek_and_advance(ml_extra_bits);
                ll_add = br.peek_and_advance(ll_extra_bits);
                ll_state_add = br.peek_and_advance(ll_nbits);
                ml_state_add = br.peek_and_advance(ml_nbits);
                of_state_add = br.peek_and_advance(of_nbits);
            } else {
                // Need two refills: one for extra bits, one for state updates
                (obits, ml_add, ll_add) = br.get_bits_triple(of_code, ml_extra_bits, ll_extra_bits);
                (ll_state_add, ml_state_add, of_state_add) =
                    br.get_bits_triple(ll_nbits, ml_nbits, of_nbits);
            }

            ll_dec.apply_state_update(ll_state_add);
            ml_dec.apply_state_update(ml_state_add);
            of_dec.apply_state_update(of_state_add);
        } else {
            // Last sequence: no state update needed
            (obits, ml_add, ll_add) = br.get_bits_triple(of_code, ml_extra_bits, ll_extra_bits);
        }

        let offset = obits as u32 + (1u32 << of_code);

        if offset == 0 {
            return Err(DecodeSequenceError::ZeroOffset);
        }

        target[seq_idx] = Sequence {
            ll: ll_value + ll_add as u32,
            ml: ml_value + ml_add as u32,
            of: offset,
        };

        if br.bits_remaining() < 0 {
            return Err(DecodeSequenceError::NotEnoughBytesForNumSequences);
        }
    }

    if br.bits_remaining() > 0 {
        Err(DecodeSequenceError::ExtraBits {
            bits_remaining: br.bits_remaining(),
        })
    } else {
        Ok(())
    }
}

/// Look up the provided state value from a literal length table predefined
/// by the Zstandard reference document. Returns a tuple of (value, number of bits).
///
/// <https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#appendix-a---decoding-tables-for-predefined-codes>
/// Table-driven literal length lookup. Each entry is (baseline_value, extra_bits).
/// Indexed by literal length code (0..=35).
pub(crate) static LL_CODE_TABLE: [(u32, u8); 36] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (13, 0),
    (14, 0),
    (15, 0),
    (16, 1),
    (18, 1),
    (20, 1),
    (22, 1),
    (24, 2),
    (28, 2),
    (32, 3),
    (40, 3),
    (48, 4),
    (64, 6),
    (128, 7),
    (256, 8),
    (512, 9),
    (1024, 10),
    (2048, 11),
    (4096, 12),
    (8192, 13),
    (16384, 14),
    (32768, 15),
    (65536, 16),
];

#[inline(always)]
fn lookup_ll_code(code: u8) -> (u32, u8) {
    LL_CODE_TABLE[code as usize]
}

/// Look up the provided state value from a match length table predefined
/// by the Zstandard reference document. Returns a tuple of (value, number of bits).
///
/// <https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#appendix-a---decoding-tables-for-predefined-codes>
/// Table-driven match length lookup. Each entry is (baseline_value, extra_bits).
/// Indexed by match length code (0..=52).
pub(crate) static ML_CODE_TABLE: [(u32, u8); 53] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 0),
    (12, 0),
    (13, 0),
    (14, 0),
    (15, 0),
    (16, 0),
    (17, 0),
    (18, 0),
    (19, 0),
    (20, 0),
    (21, 0),
    (22, 0),
    (23, 0),
    (24, 0),
    (25, 0),
    (26, 0),
    (27, 0),
    (28, 0),
    (29, 0),
    (30, 0),
    (31, 0),
    (32, 0),
    (33, 0),
    (34, 0),
    (35, 1),
    (37, 1),
    (39, 1),
    (41, 1),
    (43, 2),
    (47, 2),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 5),
    (131, 7),
    (259, 8),
    (515, 9),
    (1027, 10),
    (2051, 11),
    (4099, 12),
    (8195, 13),
    (16387, 14),
    (32771, 15),
    (65539, 16),
];

const fn build_packed_base_from_table(table: &[(u32, u8)]) -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut i = 0usize;
    while i < table.len() && i < 64 {
        let (base_value, extra_bits) = table[i];
        out[i] = (extra_bits as u64) | ((base_value as u64) << 32);
        i += 1;
    }
    out
}

const fn build_packed_offset_base() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut i = 0usize;
    while i < 64 {
        out[i] = (i as u64) | ((1u32.wrapping_shl(i as u32) as u64) << 32);
        i += 1;
    }
    out
}

pub(crate) static LL_PACKED_BASE: [u64; 64] = build_packed_base_from_table(&LL_CODE_TABLE);
pub(crate) static ML_PACKED_BASE: [u64; 64] = build_packed_base_from_table(&ML_CODE_TABLE);
pub(crate) static OF_PACKED_BASE: [u64; 64] = build_packed_offset_base();

#[inline(always)]
fn lookup_ml_code(code: u8) -> (u32, u8) {
    ML_CODE_TABLE[code as usize]
}

// This info is buried in the symbol compression mode table
/// "The maximum allowed accuracy log for literals length and match length tables is 9"
pub const LL_MAX_LOG: u8 = 9;
/// "The maximum allowed accuracy log for literals length and match length tables is 9"
pub const ML_MAX_LOG: u8 = 9;
/// "The maximum accuracy log for the offset table is 8."
pub const OF_MAX_LOG: u8 = 8;

#[inline(never)]
fn maybe_update_fse_tables(
    section: &SequencesHeader,
    source: &[u8],
    scratch: &mut FSEScratch,
    lazy_dict_fse: Option<&FSEScratch>,
) -> Result<usize, DecodeSequenceError> {
    let modes = section
        .modes
        .ok_or(DecodeSequenceError::MissingCompressionMode)?;

    let mut bytes_read = 0;

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let v3_tok = {
        use archmage::SimdToken as _;
        archmage::X64V3Token::summon()
    };

    match modes.ll_mode() {
        ModeType::FSECompressed => {
            scratch.ll_dirty = true;
            scratch.ll_is_predefined = false;
            let bytes = scratch.build_fse_packed_ll(
                source,
                LL_MAX_LOG,
                &LL_PACKED_BASE,
                #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
                v3_tok,
            )?;
            bytes_read += bytes;

            vprintln!("Updating ll table");
            vprintln!("Used bytes: {}", bytes);
            scratch.ll_rle = None;
        }
        ModeType::RLE => {
            scratch.ll_dirty = true;
            scratch.ll_is_predefined = false;
            vprintln!("Use RLE ll table");
            if source.is_empty() {
                return Err(DecodeSequenceError::MissingByteForRleLlTable);
            }
            bytes_read += 1;
            if source[0] > MAX_LITERAL_LENGTH_CODE {
                return Err(DecodeSequenceError::MissingByteForRleMlTable);
            }
            scratch.ll_rle = Some(source[0]);
        }
        ModeType::Predefined => {
            scratch.ll_dirty = true;
            vprintln!("Use predefined ll table");
            scratch.build_predefined_ll_seq(
                LL_DEFAULT_ACC_LOG,
                &LITERALS_LENGTH_DEFAULT_DISTRIBUTION,
                &LL_CODE_TABLE,
            )?;
            scratch.ll_rle = None;
        }
        ModeType::Repeat => {
            vprintln!("Repeat ll table");
            if scratch.ll_dirty {
                if let Some(df) = lazy_dict_fse {
                    scratch.reinit_ll_from(df);
                    scratch.ll_dirty = false;
                }
            }
            if scratch.ll_rle.is_none()
                && scratch.literal_lengths.accuracy_log != 0
                && !scratch.packed_ll_ready
            {
                scratch.update_packed_ll(&LL_CODE_TABLE);
            }
        }
    };

    let of_source = &source[bytes_read..];

    match modes.of_mode() {
        ModeType::FSECompressed => {
            scratch.of_dirty = true;
            scratch.of_is_predefined = false;
            let bytes = scratch.build_fse_packed_of(
                of_source,
                OF_MAX_LOG,
                &OF_PACKED_BASE,
                #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
                v3_tok,
            )?;
            vprintln!("Updating of table");
            vprintln!("Used bytes: {}", bytes);
            bytes_read += bytes;
            scratch.of_rle = None;
        }
        ModeType::RLE => {
            scratch.of_dirty = true;
            scratch.of_is_predefined = false;
            vprintln!("Use RLE of table");
            if of_source.is_empty() {
                return Err(DecodeSequenceError::MissingByteForRleOfTable);
            }
            bytes_read += 1;
            if of_source[0] > MAX_OFFSET_CODE {
                return Err(DecodeSequenceError::MissingByteForRleMlTable);
            }
            scratch.of_rle = Some(of_source[0]);
        }
        ModeType::Predefined => {
            scratch.of_dirty = true;
            vprintln!("Use predefined of table");
            scratch.build_predefined_of_seq(OF_DEFAULT_ACC_LOG, &OFFSET_DEFAULT_DISTRIBUTION)?;
            scratch.of_rle = None;
        }
        ModeType::Repeat => {
            vprintln!("Repeat of table");
            if scratch.of_dirty {
                if let Some(df) = lazy_dict_fse {
                    scratch.reinit_of_from(df);
                    scratch.of_dirty = false;
                }
            }
            if scratch.of_rle.is_none()
                && scratch.offsets.accuracy_log != 0
                && !scratch.packed_of_ready
            {
                scratch.update_packed_of();
            }
        }
    };

    let ml_source = &source[bytes_read..];

    match modes.ml_mode() {
        ModeType::FSECompressed => {
            scratch.ml_dirty = true;
            scratch.ml_is_predefined = false;
            let bytes = scratch.build_fse_packed_ml(
                ml_source,
                ML_MAX_LOG,
                &ML_PACKED_BASE,
                &ML_CODE_TABLE,
                #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
                v3_tok,
            )?;
            bytes_read += bytes;
            vprintln!("Updating ml table");
            vprintln!("Used bytes: {}", bytes);
            scratch.ml_rle = None;
        }
        ModeType::RLE => {
            scratch.ml_dirty = true;
            scratch.ml_is_predefined = false;
            vprintln!("Use RLE ml table");
            if ml_source.is_empty() {
                return Err(DecodeSequenceError::MissingByteForRleMlTable);
            }
            bytes_read += 1;
            if ml_source[0] > MAX_MATCH_LENGTH_CODE {
                return Err(DecodeSequenceError::MissingByteForRleMlTable);
            }
            scratch.ml_rle = Some(ml_source[0]);
        }
        ModeType::Predefined => {
            scratch.ml_dirty = true;
            vprintln!("Use predefined ml table");
            scratch.build_predefined_ml_seq(
                ML_DEFAULT_ACC_LOG,
                &MATCH_LENGTH_DEFAULT_DISTRIBUTION,
                &ML_CODE_TABLE,
            )?;
            scratch.ml_rle = None;
        }
        ModeType::Repeat => {
            vprintln!("Repeat ml table");
            if scratch.ml_dirty {
                if let Some(df) = lazy_dict_fse {
                    scratch.reinit_ml_from(df);
                    scratch.ml_dirty = false;
                }
            }
            if scratch.ml_rle.is_none()
                && scratch.match_lengths.accuracy_log != 0
                && !scratch.packed_ml_ready
            {
                scratch.update_packed_ml(&ML_CODE_TABLE);
            }
        }
    };

    Ok(bytes_read)
}

// The default Literal Length decoding table uses an accuracy logarithm of 6 bits.
const LL_DEFAULT_ACC_LOG: u8 = 6;
/// If [ModeType::Predefined] is selected for a symbol type, its FSE decoding
/// table is generated using a predefined distribution table.
///
/// https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#literals-length
const LITERALS_LENGTH_DEFAULT_DISTRIBUTION: [i32; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];

// The default Match Length decoding table uses an accuracy logarithm of 6 bits.
const ML_DEFAULT_ACC_LOG: u8 = 6;
/// If [ModeType::Predefined] is selected for a symbol type, its FSE decoding
/// table is generated using a predefined distribution table.
///
/// https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#match-length
const MATCH_LENGTH_DEFAULT_DISTRIBUTION: [i32; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

// The default Match Length decoding table uses an accuracy logarithm of 5 bits.
const OF_DEFAULT_ACC_LOG: u8 = 5;
/// If [ModeType::Predefined] is selected for a symbol type, its FSE decoding
/// table is generated using a predefined distribution table.
///
/// https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#match-length
const OFFSET_DEFAULT_DISTRIBUTION: [i32; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

/// Error returned by direct-to-slice sequence decoding/execution.
pub(crate) enum DirectSeqError {
    Block(DecompressBlockError),
    TargetTooSmall,
}

impl From<DecompressBlockError> for DirectSeqError {
    #[inline(always)]
    fn from(e: DecompressBlockError) -> Self {
        DirectSeqError::Block(e)
    }
}

impl From<DecodeSequenceError> for DirectSeqError {
    #[inline(always)]
    fn from(e: DecodeSequenceError) -> Self {
        DirectSeqError::Block(e.into())
    }
}

impl From<ExecuteSequencesError> for DirectSeqError {
    #[inline(always)]
    fn from(e: ExecuteSequencesError) -> Self {
        DirectSeqError::Block(e.into())
    }
}

impl From<crate::decoding::errors::FSEDecoderError> for DirectSeqError {
    #[inline(always)]
    fn from(e: crate::decoding::errors::FSEDecoderError) -> Self {
        DirectSeqError::Block(e.into())
    }
}

/// Decode and execute a block's sequences directly into `out` starting at `*out_pos`.
///
/// Works for both direct-to-slice `FrameDecoder::decode_all` (`window_base = 0`,
/// `overflow_is_target_too_small = true`) and `FlatBuffer`-backed streaming decode
/// (`window_base = drain_pos`, `overflow_is_target_too_small = false`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_and_execute_sequences_to_slice(
    section: &SequencesHeader,
    seq_src: &[u8],
    fse: &mut FSEScratch,
    lazy_dict_fse: Option<&FSEScratch>,
    offset_hist: &mut [u32; 3],
    literals_buf: &[u8],
    literals_len: usize,
    out: &mut [u8],
    out_pos: &mut usize,
    total_out: &mut u64,
    window_base: usize,
    window_size: usize,
    dict_content: &[u8],
    block_limit: usize,
    overflow_is_target_too_small: bool,
) -> Result<(), DirectSeqError> {
    let all_predefined_ready = section.modes.is_some_and(|m| {
        matches!(m.ll_mode(), ModeType::Predefined)
            && matches!(m.of_mode(), ModeType::Predefined)
            && matches!(m.ml_mode(), ModeType::Predefined)
    }) && fse.ll_is_predefined
        && fse.ml_is_predefined
        && fse.of_is_predefined;

    let bit_stream = if all_predefined_ready {
        fse.literal_lengths.accuracy_log = LL_DEFAULT_ACC_LOG;
        fse.match_lengths.accuracy_log = ML_DEFAULT_ACC_LOG;
        fse.offsets.accuracy_log = OF_DEFAULT_ACC_LOG;
        fse.ll_rle = None;
        fse.ml_rle = None;
        fse.of_rle = None;
        fse.packed_ll_ready = true;
        fse.packed_ml_ready = true;
        fse.packed_of_ready = true;
        fse.ml_all_nonzero = true;
        fse.of_all_valid = true;
        fse.ll_dirty = true;
        fse.ml_dirty = true;
        fse.of_dirty = true;
        seq_src
    } else if section.modes.is_some_and(|m| {
        matches!(m.ll_mode(), ModeType::Repeat)
            && matches!(m.of_mode(), ModeType::Repeat)
            && matches!(m.ml_mode(), ModeType::Repeat)
    }) && fse.packed_ll_ready
        && fse.packed_ml_ready
        && fse.packed_of_ready
        && fse.ll_rle.is_none()
        && fse.ml_rle.is_none()
        && fse.of_rle.is_none()
        && !(lazy_dict_fse.is_some() && (fse.ll_dirty || fse.ml_dirty || fse.of_dirty))
    {
        seq_src
    } else {
        let bytes_read = maybe_update_fse_tables(section, seq_src, fse, lazy_dict_fse)?;
        &seq_src[bytes_read..]
    };

    if fse.ll_rle.is_some() || fse.ml_rle.is_some() || fse.of_rle.is_some() {
        fse.ensure_decodes_built()
            .map_err(DecodeSequenceError::from)?;
        return decode_execute_rle_to_slice(
            section,
            bit_stream,
            fse,
            offset_hist,
            &literals_buf[..literals_len],
            out,
            out_pos,
            total_out,
            window_base,
            window_size,
            dict_content,
            block_limit,
            overflow_is_target_too_small,
        );
    }

    batched_decode_execute_to_slice(
        section,
        bit_stream,
        fse,
        offset_hist,
        literals_buf,
        literals_len,
        out,
        out_pos,
        total_out,
        window_base,
        window_size,
        dict_content,
        block_limit,
        overflow_is_target_too_small,
    )
}

/// Extract the low `n` bits (`n <= 31`) of `val`.
#[inline(always)]
fn low_bits(val: u64, n: u8) -> u64 {
    val & ((1u64 << (n as u32)) - 1)
}

#[inline(always)]
fn pop_lsb(w: &mut u64, n: u8) -> u64 {
    let val = low_bits(*w, n);
    *w >>= n as u32;
    val
}

/// 16-byte periodic expansion shuffle masks for small match offsets `1..=15`
/// (index 0 is unused). Entry `off` has `mask[i] = (i % off) as u8`, so
/// shuffling `out[src..src + 16]` with `SMALL_OFF_SHUFFLE[off]` only selects
/// bytes `0..off` (guaranteed already-written history) and fills all 16 bytes
/// with the exact periodic match pattern.
#[allow(dead_code)]
const SMALL_OFF_SHUFFLE: [[u8; 16]; 16] = [
    [0; 16],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
    [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
    [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0],
    [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3],
    [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1],
    [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0],
];

/// Largest multiple of `off` that is `<= 16` for `off in 1..=15` (always `>= 9`).
#[allow(dead_code)]
const SMALL_OFF_STEP: [u8; 16] = [0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15];

#[inline(always)]
fn load_tail_u64(slice: &[u8]) -> u64 {
    let n = slice.len();
    let chunk: &[u8; 8] = slice[n - 8..n].try_into().unwrap();
    u64::from_le_bytes(*chunk)
}

#[inline(always)]
fn resolve_offset_rep(
    offset_value: u32,
    lit_len: u32,
    off1: &mut u32,
    off2: &mut u32,
    off3: &mut u32,
) -> u32 {
    let rep_idx = offset_value - u32::from(lit_len != 0);
    if rep_idx == 0 {
        return *off1;
    }
    let actual = if rep_idx == 1 {
        *off2
    } else if rep_idx == 2 {
        *off3
    } else {
        off1.wrapping_sub(1)
    };
    if rep_idx != 1 {
        *off3 = *off2;
    }
    *off2 = *off1;
    *off1 = actual;
    actual
}

#[inline(always)]
fn resolve_offset_reg(
    offset_value: u32,
    lit_len: u32,
    off1: &mut u32,
    off2: &mut u32,
    off3: &mut u32,
) -> u32 {
    if offset_value > 3 {
        let actual = offset_value - 3;
        *off3 = *off2;
        *off2 = *off1;
        *off1 = actual;
        return actual;
    }
    resolve_offset_rep(offset_value, lit_len, off1, off2, off3)
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
#[archmage::attune(wrap, import_intrinsics)]
#[inline(never)]
fn copy_match_small_offset_wild_wasm128(
    _token: archmage::Wasm128Token,
    out: &mut [u8],
    src: usize,
    pos: usize,
    actual_off: usize,
    ml: usize,
) {
    let end = pos + ml;
    let safe_end16 = out.len() - 16;
    let src16: &[u8; 16] = out[src..src + 16].try_into().unwrap();
    let v = v128_load(src16);
    let m = v128_load(&SMALL_OFF_SHUFFLE[actual_off & 15]);
    let pat = u8x16_swizzle(v, m);
    v128_store::<[u8; 16]>((&mut out[pos..pos + 16]).try_into().unwrap(), pat);
    if ml > 16 {
        let step = SMALL_OFF_STEP[actual_off & 15] as usize;
        let mut d = pos + step;
        while d < end && d <= safe_end16 {
            v128_store::<[u8; 16]>((&mut out[d..d + 16]).try_into().unwrap(), pat);
            d += step;
        }
    }
}

/// Fast safe wild-copy for small overlapping offsets `1..=15` when `pos + ml <= out.len() - 32`.
#[cold]
#[inline(never)]
fn copy_match_small_offset_wild(
    out: &mut [u8],
    src: usize,
    pos: usize,
    actual_off: usize,
    ml: usize,
) {
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        use archmage::SimdToken as _;
        if let Some(tok) = archmage::Wasm128Token::summon() {
            if out.len() >= 16 && src <= out.len() - 16 && pos <= out.len() - 16 {
                copy_match_small_offset_wild_wasm128(tok, out, src, pos, actual_off, ml);
                return;
            }
        }
    }
    let end = pos + ml;
    if actual_off >= 8 {
        if ml <= 8 {
            let tmp: [u8; 8] = out[src..src + 8].try_into().unwrap();
            out[pos..pos + 8].copy_from_slice(&tmp);
            return;
        }
        let mut s = src;
        let mut d = pos;
        let safe_end = out.len() - 8;
        while d < end && d <= safe_end && s <= safe_end {
            let tmp: [u8; 8] = out[s..s + 8].try_into().unwrap();
            out[d..d + 8].copy_from_slice(&tmp);
            s += 8;
            d += 8;
        }
        return;
    }

    let safe_end16 = out.len() - 16;
    match actual_off {
        1 => {
            let b = out[src];
            if ml <= 16 {
                out[pos..pos + 16].copy_from_slice(&[b; 16]);
            } else if ml <= 32 {
                out[pos..pos + 32].copy_from_slice(&[b; 32]);
            } else {
                let pat = [b; 16];
                let mut d = pos;
                while d < end && d <= safe_end16 {
                    out[d..d + 16].copy_from_slice(&pat);
                    d += 16;
                }
            }
        }
        2 => {
            let b0 = out[src];
            let b1 = out[src + 1];
            let pat = [
                b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1,
            ];
            let mut d = pos;
            while d < end && d <= safe_end16 {
                out[d..d + 16].copy_from_slice(&pat);
                d += 16;
            }
        }
        3 => {
            let b0 = out[src];
            let b1 = out[src + 1];
            let b2 = out[src + 2];
            let pat = [
                b0, b1, b2, b0, b1, b2, b0, b1, b2, b0, b1, b2, b0, b1, b2, b0,
            ];
            let mut d = pos;
            while d < end && d <= safe_end16 {
                out[d..d + 16].copy_from_slice(&pat);
                d += 15;
            }
        }
        4 => {
            let [b0, b1, b2, b3]: [u8; 4] = out[src..src + 4].try_into().unwrap();
            let pat = [
                b0, b1, b2, b3, b0, b1, b2, b3, b0, b1, b2, b3, b0, b1, b2, b3,
            ];
            let mut d = pos;
            while d < end && d <= safe_end16 {
                out[d..d + 16].copy_from_slice(&pat);
                d += 16;
            }
        }
        _ => {
            // actual_off is 5, 6, or 7
            let mut pat = [0u8; 16];
            pat[..actual_off].copy_from_slice(&out[src..src + actual_off]);
            for i in actual_off..16 {
                pat[i] = pat[i - actual_off];
            }
            let step = match actual_off {
                5 => 15,
                6 => 12,
                _ => 14,
            };
            let mut d = pos;
            while d < end && d <= safe_end16 {
                out[d..d + 16].copy_from_slice(&pat);
                d += step;
            }
        }
    }
}

/// Exact match copy into `out[pos..pos + ml]`, handling dictionary references,
/// window bounds, and exact tail (no over-writes past `pos + ml`).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_match_exact(
    out: &mut [u8],
    pos: usize,
    total_out: u64,
    window_base: usize,
    window_size: usize,
    dict_content: &[u8],
    actual_off: usize,
    ml: usize,
) -> Result<(), DirectSeqError> {
    let avail_buf = pos - window_base;
    if actual_off <= avail_buf {
        if actual_off > window_size && total_out > window_size as u64 {
            return Err(ExecuteSequencesError::DecodebufferError(
                crate::decoding::errors::DecodeBufferError::OffsetTooBig {
                    offset: actual_off,
                    buf_len: avail_buf,
                },
            )
            .into());
        }
        let src = pos - actual_off;
        if actual_off >= ml {
            out.copy_within(src..src + ml, pos);
        } else if actual_off == 1 {
            let b = out[src];
            out[pos..pos + ml].fill(b);
        } else {
            out.copy_within(src..src + actual_off, pos);
            let mut written = actual_off;
            while written < ml {
                let step = written.min(ml - written);
                out.copy_within(pos..pos + step, pos + written);
                written += step;
            }
        }
        return Ok(());
    }

    // Match extends into dictionary content.
    if total_out <= window_size as u64 {
        let bytes_from_dict = actual_off - avail_buf;
        if bytes_from_dict > dict_content.len() {
            return Err(ExecuteSequencesError::DecodebufferError(
                crate::decoding::errors::DecodeBufferError::NotEnoughBytesInDictionary {
                    got: dict_content.len(),
                    need: bytes_from_dict,
                },
            )
            .into());
        }
        let dict_start = dict_content.len() - bytes_from_dict;
        if bytes_from_dict >= ml {
            out[pos..pos + ml].copy_from_slice(&dict_content[dict_start..dict_start + ml]);
        } else {
            out[pos..pos + bytes_from_dict].copy_from_slice(&dict_content[dict_start..]);
            let rem = ml - bytes_from_dict;
            let dst_start = pos + bytes_from_dict;
            // Remainder comes from the start of the decoded frame (window_base).
            let avail_after = dst_start - window_base;
            if avail_after >= rem {
                out.copy_within(window_base..window_base + rem, dst_start);
            } else {
                out.copy_within(window_base..window_base + avail_after, dst_start);
                let mut written = avail_after;
                while written < rem {
                    let step = written.min(rem - written);
                    out.copy_within(dst_start..dst_start + step, dst_start + written);
                    written += step;
                }
            }
        }
        Ok(())
    } else {
        Err(ExecuteSequencesError::DecodebufferError(
            crate::decoding::errors::DecodeBufferError::OffsetTooBig {
                offset: actual_off,
                buf_len: avail_buf,
            },
        )
        .into())
    }
}

#[inline(always)]
fn check_out_space(
    pos: usize,
    add: usize,
    block_limit: usize,
    out_len: usize,
    overflow_is_target_too_small: bool,
) -> Result<(), DirectSeqError> {
    let Some(end) = pos.checked_add(add) else {
        return Err(ExecuteSequencesError::BlockContentTooLarge.into());
    };
    if end > block_limit {
        return Err(ExecuteSequencesError::BlockContentTooLarge.into());
    }
    if end > out_len {
        if overflow_is_target_too_small {
            return Err(DirectSeqError::TargetTooSmall);
        }
        return Err(ExecuteSequencesError::BlockContentTooLarge.into());
    }
    Ok(())
}

/// Out-of-line slow path for the rare sequence requiring >56 bits total
/// (extra bits + state transition bits). Takes `src_rem` and `bits_consumed`
/// by value (returning updated `(new_src_len, new_bits_consumed)`) so the hot
/// loop never takes their address and keeps both purely in GP registers.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_seq_over56(
    ll_e: u64,
    ml_e: u64,
    of_e: u64,
    extra_sum: u8,
    state_sum: u8,
    mut src_rem: &[u8],
    mut bits_consumed: u8,
    mut container: u64,
) -> (u32, u32, u32, usize, usize, usize, usize, u8) {
    let ll_eb = ll_e as u8;
    let ml_eb = ml_e as u8;
    let of_eb = of_e as u8;
    let ll_sb = (ll_e >> 8) as u8;
    let ml_sb = (ml_e >> 8) as u8;
    let of_sb = (of_e >> 8) as u8;

    let (obits, ml_add, ll_add);
    if extra_sum <= 56 {
        let shift = (64u8.wrapping_sub(bits_consumed).wrapping_sub(extra_sum)) & 63;
        let mut w = container >> shift;
        ll_add = pop_lsb(&mut w, ll_eb);
        ml_add = pop_lsb(&mut w, ml_eb);
        obits = low_bits(w, of_eb);
        bits_consumed += extra_sum;
    } else {
        let s1 = (64u8.wrapping_sub(bits_consumed).wrapping_sub(of_eb)) & 63;
        obits = low_bits(container >> s1, of_eb);
        bits_consumed += of_eb;
        let adv2 = ((bits_consumed >> 3) & 7) as usize;
        src_rem = &src_rem[..src_rem.len() - adv2];
        bits_consumed &= 7;
        container = load_tail_u64(src_rem);
        let ml_ll = ml_eb + ll_eb;
        let s2 = (64u8.wrapping_sub(bits_consumed).wrapping_sub(ml_ll)) & 63;
        let mut w2 = container >> s2;
        ll_add = pop_lsb(&mut w2, ll_eb);
        ml_add = low_bits(w2, ml_eb);
        bits_consumed += ml_ll;
    }
    let adv3 = ((bits_consumed >> 3) & 7) as usize;
    src_rem = &src_rem[..src_rem.len() - adv3];
    bits_consumed &= 7;
    container = load_tail_u64(src_rem);
    let s3 = (64u8.wrapping_sub(bits_consumed).wrapping_sub(state_sum)) & 63;
    let mut w3 = container >> s3;
    let of_st_add = pop_lsb(&mut w3, of_sb);
    let ml_st_add = pop_lsb(&mut w3, ml_sb);
    let ll_st_add = low_bits(w3, ll_sb);
    bits_consumed += state_sum;

    let ll = (ll_e >> 32) as u32 + ll_add as u32;
    let ml = (ml_e >> 32) as u32 + ml_add as u32;
    let of = (of_e >> 32) as u32 + obits as u32;
    let ll_st = ((ll_e >> 16) as u16) as usize + ll_st_add as usize;
    let ml_st = ((ml_e >> 16) as u16) as usize + ml_st_add as usize;
    let of_st = ((of_e >> 16) as u16) as usize + of_st_add as usize;
    (
        ll,
        ml,
        of,
        ll_st,
        ml_st,
        of_st,
        src_rem.len(),
        bits_consumed,
    )
}

/// Stage 1: decode up to `batch.len()` sequences from the reversed bitstream
/// into `batch` using single-load `u64`-packed entries in `PackedSeqTables`,
/// SWAR `extra_sum`/`state_sum`, branchless extra-bit extraction, and a
/// by-value `#[cold]` helper for `total > 56` so `src_rem` and `bits_consumed`
/// stay strictly in registers.
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
fn decode_seq_batch_fast(
    tabs: &PackedSeqTables,
    src_rem_io: &mut &[u8],
    bits_consumed_io: &mut u8,
    ll_st_io: &mut usize,
    ml_st_io: &mut usize,
    of_st_io: &mut usize,
    batch: &mut [DecodedSeq],
) -> (usize, u64) {
    let mut src_rem = *src_rem_io;
    let mut bits_consumed = *bits_consumed_io as usize;
    let mut ll_st = *ll_st_io;
    let mut ml_st = *ml_st_io;
    let mut of_st = *of_st_io;
    let mut packed_sums = 0u64;
    let batch_len = batch.len();
    let mut count = batch_len;
    let mut it = batch.iter_mut();

    while let Some(slot) = it.next() {
        if src_rem.len() < 24 {
            count = batch_len - 1 - it.len();
            break;
        }
        // Unconditional fast reload: <= 7 consumed bits => >= 57 valid bits.
        let adv = (bits_consumed >> 3) & 7;
        src_rem = &src_rem[..src_rem.len() - adv];
        bits_consumed &= 7;
        let container = load_tail_u64(src_rem);

        // Single 64-bit load per table; entries carry (extra_bits, state_bits, next_state, base_value).
        let ll_e = tabs.ll[ll_st & 511];
        let ml_e = tabs.ml[ml_st & 511];
        let of_e = tabs.of[of_st & 255];

        // SWAR sum: extra_bits sum <= 63 (< 256), state_bits sum <= 26 (< 256) => zero cross-byte carry.
        let sum_e = ll_e.wrapping_add(ml_e).wrapping_add(of_e);
        let extra_sum = sum_e as u8;
        let state_sum = (sum_e >> 8) as u8;
        let total = (extra_sum + state_sum) as usize;

        let (ll, ml, of);
        if total <= 56 {
            let shift = 64usize.wrapping_sub(bits_consumed).wrapping_sub(total) & 63;
            let mut w_st = container >> shift;
            let mut w_ex = w_st >> (state_sum as u32);
            let of_st_add = pop_lsb(&mut w_st, (of_e >> 8) as u8);
            let ml_st_add = pop_lsb(&mut w_st, (ml_e >> 8) as u8);
            let ll_st_add = low_bits(w_st, (ll_e >> 8) as u8);
            bits_consumed += total;

            ll_st = ((ll_e >> 16) as u16) as usize + ll_st_add as usize;
            ml_st = ((ml_e >> 16) as u16) as usize + ml_st_add as usize;
            of_st = ((of_e >> 16) as u16) as usize + of_st_add as usize;

            let ll_add = pop_lsb(&mut w_ex, ll_e as u8);
            let ml_add = pop_lsb(&mut w_ex, ml_e as u8);
            let obits = low_bits(w_ex, of_e as u8);
            ll = (ll_e >> 32) as u32 + ll_add as u32;
            ml = (ml_e >> 32) as u32 + ml_add as u32;
            of = (of_e >> 32) as u32 + obits as u32;
        } else {
            let (c_ll, c_ml, c_of, c_ll_st, c_ml_st, c_of_st, new_len, new_bc) = decode_seq_over56(
                ll_e,
                ml_e,
                of_e,
                extra_sum,
                state_sum,
                src_rem,
                bits_consumed as u8,
                container,
            );
            src_rem = &src_rem[..new_len];
            bits_consumed = new_bc as usize;
            ll = c_ll;
            ml = c_ml;
            of = c_of;
            ll_st = c_ll_st;
            ml_st = c_ml_st;
            of_st = c_of_st;
        }

        *slot = DecodedSeq { ll, ml, of };
        packed_sums += (ll as u64) | ((ml as u64) << 32);
    }

    *src_rem_io = src_rem;
    *bits_consumed_io = bits_consumed as u8;
    *ll_st_io = ll_st;
    *ml_st_io = ml_st;
    *of_st_io = of_st;
    (count, packed_sums)
}

/// Exit reason from `fused_decode_execute_direct_in_window_*`.
enum FusedExit {
    Done,
    Pending(DecodedSeq),
    /// Literals and offset history for the current sequence are already applied
    /// (`st.pos == lit_end`, `st.lit_pos == lit_stop`); caller only executes the
    /// rare overlapping match (`16 <= actual_off < ml`) and re-enters the fused loop.
    PendingMatch {
        actual_off: u32,
        ml: u32,
    },
    Over56,
}

/// Out-of-line helper called by `batched_decode_execute_to_slice` when the fused
/// loop exits on the rare `> 56`-bit sequence so the fused kernel stays a pure
/// leaf function with zero `call` instructions inside the hot loop.
#[cold]
#[inline(never)]
fn decode_fused_over56(tabs: &PackedSeqTables, fst: &mut FusedExecState<'_>) -> Option<DecodedSeq> {
    if fst.src_rem.len() < 24 {
        return None;
    }
    let container = load_tail_u64(fst.src_rem);
    let ll_e = tabs.ll[fst.ll_st & 511];
    let ml_e = tabs.ml[fst.ml_st & 511];
    let of_e = tabs.of[fst.of_st & 255];
    let sum_e = ll_e.wrapping_add(ml_e).wrapping_add(of_e);
    let extra_sum = sum_e as u8;
    let state_sum = (sum_e >> 8) as u8;
    let (ll, ml, of, ll_st, ml_st, of_st, new_len, new_bc) = decode_seq_over56(
        ll_e,
        ml_e,
        of_e,
        extra_sum,
        state_sum,
        fst.src_rem,
        fst.bits_consumed,
        container,
    );
    fst.src_rem = &fst.src_rem[..new_len];
    fst.bits_consumed = new_bc;
    fst.ll_st = ll_st;
    fst.ml_st = ml_st;
    fst.of_st = of_st;
    Some(DecodedSeq { ll, ml, of })
}

/// Out-of-line overlapping match copy (`16 <= actual_off < ml`) executed by the
/// caller after `FusedExit::PendingMatch` so the fused loop stays a pure leaf function.
#[cold]
#[inline(never)]
fn finish_pending_overlap_match(out: &mut [u8], pos: &mut usize, actual_off: usize, ml: usize) {
    let p = *pos;
    let src = p - actual_off;
    out.copy_within(src..src + actual_off, p);
    let mut written = actual_off;
    while written < ml {
        let step = written.min(ml - written);
        out.copy_within(p..p + step, p + written);
        written += step;
    }
    *pos = p + ml;
}

/// Compact mutable state passed to `fused_decode_execute_direct_in_window_*`
/// so the ABI stays within register arguments instead of spilling 10 `&mut`
/// pointers onto the stack frame.
struct FusedExecState<'a> {
    src_rem: &'a [u8],
    bits_consumed: u8,
    ll_st: usize,
    ml_st: usize,
    of_st: usize,
    pos: usize,
    lit_pos: usize,
    window_size: usize,
    off1: u32,
    off2: u32,
    off3: u32,
}

/// Shared body for single-pass fused sequence decode + wild-copy execution.
/// Strictly a leaf function (zero `call` instructions inside the hot loop) so
/// x86-64 avoids spilling caller-saved registers on every sequence.
macro_rules! fused_direct_in_window_body {
    (
        bzhi: |$w:ident, $n:ident| $bzhi_expr:expr,
        small_off: |$out_s:ident, $src_s:ident, $dst_s:ident, $off_s:ident, $ml_s:ident, $end_s:ident| $small_expr:expr,
        args: (
            $tabs:ident,
            $st:ident,
            $max_seqs:ident,
            $literals_buf:ident,
            $literals_len:ident,
            $out:ident,
            $exit_out:ident
        )
    ) => {{
        const IDX_MASK: usize = u32::MAX as usize;
        if $out.len() < 48 || $literals_buf.len() < 32 {
            return 0;
        }
        let out_cap = $out.len().min(IDX_MASK - 64);
        let out_w = &mut $out[..out_cap];
        let lits_cap = $literals_buf
            .len()
            .min($literals_len.saturating_add(32))
            .min(IDX_MASK - 64);
        let lits_w = &$literals_buf[..lits_cap];

        let mut src_rem = $st.src_rem;
        let mut bits_consumed = $st.bits_consumed as usize;
        let mut ll_st = $st.ll_st;
        let mut ml_st = $st.ml_st;
        let mut of_st = $st.of_st;
        let mut p = $st.pos;
        let mut lp = $st.lit_pos;
        let window_size = $st.window_size;
        let mut o1 = $st.off1;
        let mut o23: u64 = ($st.off2 as u64) | (($st.off3 as u64) << 32);

        let mut rem = $max_seqs;

        while rem > 0 {
            let adv = (bits_consumed >> 3) & 7;
            if src_rem.len() < adv + 8 {
                break;
            }
            src_rem = &src_rem[..src_rem.len() - adv];
            bits_consumed &= 7;
            let container = load_tail_u64(src_rem);

            let ll_e = $tabs.ll[ll_st & 511];
            let ml_e = $tabs.ml[ml_st & 511];
            let of_e = $tabs.of[of_st & 255];

            let sum_e = ll_e.wrapping_add(ml_e).wrapping_add(of_e);
            let extra_sum = sum_e as u8;
            let state_sum = (sum_e >> 8) as u8;
            let total = (extra_sum + state_sum) as usize;
            if total > 56 {
                *$exit_out = FusedExit::Over56;
                break;
            }

            let shift = 64usize.wrapping_sub(bits_consumed).wrapping_sub(total) & 63;
            let mut w_st = container >> shift;
            let mut w_ex = w_st >> (state_sum as u32);

            let of_sb = (of_e >> 8) as u8;
            let of_st_add = {
                let $w = w_st;
                let $n = of_sb;
                $bzhi_expr
            };
            w_st >>= of_sb as u32;

            let ml_sb = (ml_e >> 8) as u8;
            let ml_st_add = {
                let $w = w_st;
                let $n = ml_sb;
                $bzhi_expr
            };
            w_st >>= ml_sb as u32;

            let ll_sb = (ll_e >> 8) as u8;
            let ll_st_add = {
                let $w = w_st;
                let $n = ll_sb;
                $bzhi_expr
            };
            bits_consumed += total;

            ll_st = ((ll_e >> 16) as u16) as usize + ll_st_add as usize;
            ml_st = ((ml_e >> 16) as u16) as usize + ml_st_add as usize;
            of_st = ((of_e >> 16) as u16) as usize + of_st_add as usize;

            let ll_eb = ll_e as u8;
            let ll_add = {
                let $w = w_ex;
                let $n = ll_eb;
                $bzhi_expr
            };
            w_ex >>= ll_eb as u32;

            let ml_eb = ml_e as u8;
            let ml_add = {
                let $w = w_ex;
                let $n = ml_eb;
                $bzhi_expr
            };
            w_ex >>= ml_eb as u32;

            let of_eb = of_e as u8;
            let obits = {
                let $w = w_ex;
                let $n = of_eb;
                $bzhi_expr
            };

            let ll_u32 = (ll_e >> 32) as u32 + ll_add as u32;
            let ml_u32 = (ml_e >> 32) as u32 + ml_add as u32;
            let raw_of = (of_e >> 32) as u32 + obits as u32;

            let ll = ll_u32 as usize;
            let ml = ml_u32 as usize;
            let op = p & IDX_MASK;
            let lp_i = lp & IDX_MASK;
            let lit_stop = lp_i + ll;
            let lit_end = op + ll;
            let match_end = lit_end + ml;
            if lit_stop + 32 > lits_w.len() || match_end + 32 > out_w.len() {
                *$exit_out = FusedExit::Pending(DecodedSeq {
                    ll: ll_u32,
                    ml: ml_u32,
                    of: raw_of,
                });
                break;
            }

            let actual_off: usize;
            if raw_of > 3 {
                let actual_u32 = raw_of - 3;
                actual_off = actual_u32 as usize;
                if actual_off > lit_end || actual_off > window_size {
                    *$exit_out = FusedExit::Pending(DecodedSeq {
                        ll: ll_u32,
                        ml: ml_u32,
                        of: raw_of,
                    });
                    break;
                }
                o23 = (o1 as u64) | (o23 << 32);
                o1 = actual_u32;
            } else if raw_of == 1 && ll_u32 != 0 {
                actual_off = o1 as usize;
                if actual_off > lit_end {
                    *$exit_out = FusedExit::Pending(DecodedSeq {
                        ll: ll_u32,
                        ml: ml_u32,
                        of: raw_of,
                    });
                    break;
                }
            } else {
                let mut no1 = o1;
                let mut no2 = o23 as u32;
                let mut no3 = (o23 >> 32) as u32;
                let actual_u32 = resolve_offset_rep(raw_of, ll_u32, &mut no1, &mut no2, &mut no3);
                actual_off = actual_u32 as usize;
                if actual_u32 == 0 || actual_off > lit_end {
                    *$exit_out = FusedExit::Pending(DecodedSeq {
                        ll: ll_u32,
                        ml: ml_u32,
                        of: raw_of,
                    });
                    break;
                }
                o1 = no1;
                o23 = (no2 as u64) | ((no3 as u64) << 32);
            }

            // 32B ymm literal wildcopy + zero-bounds-check 32B chunks tail for `ll > 32`.
            out_w[op..op + 32].copy_from_slice(&lits_w[lp_i..lp_i + 32]);
            if ll > 32 {
                let n32 = (ll - 1) & !31;
                let d_slice = &mut out_w[op + 32..op + 32 + n32];
                let s_slice = &lits_w[lp_i + 32..lp_i + 32 + n32];
                for (d, s) in d_slice
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(s_slice.as_chunks::<32>().0)
                {
                    *d = *s;
                }
            }

            // 32B ymm match wildcopy for `actual_off >= 32` (zero-bounds-check chunks tail),
            // 16B xmm for `16..32`, and inline vpshufb for `1..15`. Rare overlapping
            // matches (`16 <= actual_off < ml`) exit cleanly to the caller so this
            // kernel stays a pure leaf function.
            if actual_off >= 32 {
                let src_start = lit_end - actual_off;
                let need_overlap = {
                    let (hist, cur) = out_w.split_at_mut(lit_end);
                    if let Some(src_slice) = hist.get(src_start..) {
                        cur[..32].copy_from_slice(&src_slice[..32]);
                        if ml > 32 {
                            let n32 = (ml + 31) & !31;
                            if actual_off >= n32 {
                                for (d, s) in cur[32..n32]
                                    .as_chunks_mut::<32>()
                                    .0
                                    .iter_mut()
                                    .zip(src_slice[32..n32].as_chunks::<32>().0)
                                {
                                    *d = *s;
                                }
                                false
                            } else {
                                true
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                if need_overlap {
                    lp = lit_stop;
                    p = lit_end;
                    *$exit_out = FusedExit::PendingMatch {
                        actual_off: actual_off as u32,
                        ml: ml_u32,
                    };
                    break;
                }
            } else if actual_off >= 16 {
                if ml > 16 {
                    lp = lit_stop;
                    p = lit_end;
                    *$exit_out = FusedExit::PendingMatch {
                        actual_off: actual_off as u32,
                        ml: ml_u32,
                    };
                    break;
                }
                let src_start = lit_end - actual_off;
                let (hist, cur) = out_w.split_at_mut(lit_end);
                if let Some(src_slice) = hist.get(src_start..) {
                    cur[..16].copy_from_slice(&src_slice[..16]);
                }
            } else {
                let $out_s = &mut *out_w;
                let $src_s = (lit_end - actual_off) & IDX_MASK;
                let $dst_s = lit_end;
                let $off_s = actual_off;
                let $ml_s = ml;
                let $end_s = match_end;
                $small_expr;
            }

            lp = lit_stop;
            p = match_end;
            rem -= 1;
        }

        $st.src_rem = src_rem;
        $st.bits_consumed = bits_consumed as u8;
        $st.ll_st = ll_st;
        $st.ml_st = ml_st;
        $st.of_st = of_st;
        $st.pos = p;
        $st.lit_pos = lp;
        $st.off1 = o1;
        $st.off2 = o23 as u32;
        $st.off3 = (o23 >> 32) as u32;
        $max_seqs - rem
    }};
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
fn fused_decode_execute_direct_in_window_v3(
    token: archmage::X64V3Token,
    tabs: &PackedSeqTables,
    st: &mut FusedExecState<'_>,
    max_seqs: usize,
    literals_buf: &[u8],
    literals_len: usize,
    out: &mut [u8],
    exit_out: &mut FusedExit,
) -> usize {
    use magetypes::simd::generic::u8x16;
    fused_direct_in_window_body!(
        bzhi: |w, n| core::arch::x86_64::_bzhi_u64(w, n as u32),
        small_off: |out_s, src_s, dst_s, off_s, ml_s, end_s| {
            let src16: [u8; 16] = out_s[src_s..src_s + 16].try_into().unwrap();
            let v = u8x16::load_t(token, &src16).into_repr();
            let m = u8x16::load_t(token, &SMALL_OFF_SHUFFLE[off_s & 15]).into_repr();
            let pat = u8x16::from_repr_t(token, core::arch::x86_64::_mm_shuffle_epi8(v, m))
                .to_array();
            out_s[dst_s..dst_s + 16].copy_from_slice(&pat);
            if ml_s > 16 {
                let step = SMALL_OFF_STEP[off_s & 15] as usize;
                let mut d = dst_s + step;
                while d < end_s {
                    out_s[d..d + 16].copy_from_slice(&pat);
                    d += step;
                }
            }
        },
        args: (tabs, st, max_seqs, literals_buf, literals_len, out, exit_out)
    )
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
#[archmage::attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn fused_decode_execute_direct_in_window_wasm128(
    _token: archmage::Wasm128Token,
    tabs: &PackedSeqTables,
    st: &mut FusedExecState<'_>,
    max_seqs: usize,
    literals_buf: &[u8],
    literals_len: usize,
    out: &mut [u8],
    exit_out: &mut FusedExit,
) -> usize {
    fused_direct_in_window_body!(
        bzhi: |w, n| low_bits(w, n),
        small_off: |out_s, src_s, dst_s, off_s, ml_s, end_s| {
            let src16: &[u8; 16] = out_s[src_s..src_s + 16].try_into().unwrap();
            let v = v128_load(src16);
            let m = v128_load(&SMALL_OFF_SHUFFLE[off_s & 15]);
            let pat = u8x16_swizzle(v, m);
            v128_store::<[u8; 16]>((&mut out_s[dst_s..dst_s + 16]).try_into().unwrap(), pat);
            if ml_s > 16 {
                let step = SMALL_OFF_STEP[off_s & 15] as usize;
                let mut d = dst_s + step;
                while d < end_s {
                    v128_store::<[u8; 16]>((&mut out_s[d..d + 16]).try_into().unwrap(), pat);
                    d += step;
                }
            }
        },
        args: (tabs, st, max_seqs, literals_buf, literals_len, out, exit_out)
    )
}

#[inline(never)]
fn fused_decode_execute_direct_in_window_scalar(
    tabs: &PackedSeqTables,
    st: &mut FusedExecState<'_>,
    max_seqs: usize,
    literals_buf: &[u8],
    literals_len: usize,
    out: &mut [u8],
    exit_out: &mut FusedExit,
) -> usize {
    fused_direct_in_window_body!(
        bzhi: |w, n| low_bits(w, n),
        small_off: |out_s, src_s, dst_s, off_s, ml_s, _end_s| {
            copy_match_small_offset_wild(out_s, src_s, dst_s, off_s, ml_s);
        },
        args: (tabs, st, max_seqs, literals_buf, literals_len, out, exit_out)
    )
}

/// Single-pass fused sequence decode + wild-copy execution for direct-to-slice
/// frames (`window_base == 0`, entire block within `window_size`).
#[inline(always)]
fn fused_decode_execute_direct_in_window(
    tabs: &PackedSeqTables,
    st: &mut FusedExecState<'_>,
    max_seqs: usize,
    literals_buf: &[u8],
    literals_len: usize,
    out: &mut [u8],
    exit_out: &mut FusedExit,
) -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use archmage::SimdToken as _;
        if let Some(tok) = archmage::X64V3Token::summon() {
            return fused_decode_execute_direct_in_window_v3(
                tok,
                tabs,
                st,
                max_seqs,
                literals_buf,
                literals_len,
                out,
                exit_out,
            );
        }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        use archmage::SimdToken as _;
        if let Some(tok) = archmage::Wasm128Token::summon() {
            return fused_decode_execute_direct_in_window_wasm128(
                tok,
                tabs,
                st,
                max_seqs,
                literals_buf,
                literals_len,
                out,
                exit_out,
            );
        }
    }
    fused_decode_execute_direct_in_window_scalar(
        tabs,
        st,
        max_seqs,
        literals_buf,
        literals_len,
        out,
        exit_out,
    )
}

/// Stage 2 (general fast executor for streaming `window_base > 0` or window crossings).
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
fn execute_batch_fast_inner(
    batch: &[DecodedSeq],
    literals_buf: &[u8],
    lit_pos: &mut usize,
    out: &mut [u8],
    pos: &mut usize,
    window_base: usize,
    window_size: usize,
    off1: &mut u32,
    off2: &mut u32,
    off3: &mut u32,
    above_window: bool,
) -> Result<(), usize> {
    if out.len() < 48 || literals_buf.len() < 16 {
        return Err(0);
    }
    let mut p = *pos;
    let mut lp = *lit_pos;
    let mut o1 = *off1;
    let mut o2 = *off2;
    let mut o3 = *off3;
    let safe_out_end = out.len() - 48;
    let safe_out16 = out.len() - 16;
    let lit_safe_end = literals_buf.len() - 16;

    for (idx, seq) in batch.iter().enumerate() {
        let ll = seq.ll as usize;
        let ml = seq.ml as usize;
        let raw_of = seq.of;

        if p > safe_out_end || lp > lit_safe_end {
            *pos = p;
            *lit_pos = lp;
            *off1 = o1;
            *off2 = o2;
            *off3 = o3;
            return Err(idx);
        }

        let p_before = p;
        let lp_before = lp;

        if ll <= 16 {
            let tmp: [u8; 16] = literals_buf[lp..lp + 16].try_into().unwrap();
            out[p..p + 16].copy_from_slice(&tmp);
            p += ll;
            lp += ll;
        } else {
            let p_end = p + ll;
            let lp_end = lp + ll;
            if p_end > safe_out_end || lp_end > lit_safe_end {
                *pos = p_before;
                *lit_pos = lp_before;
                *off1 = o1;
                *off2 = o2;
                *off3 = o3;
                return Err(idx);
            }
            let mut d = p;
            let mut s = lp;
            while d < p_end && d <= safe_out16 && s <= lit_safe_end {
                let tmp: [u8; 16] = literals_buf[s..s + 16].try_into().unwrap();
                out[d..d + 16].copy_from_slice(&tmp);
                d += 16;
                s += 16;
            }
            p = p_end;
            lp = lp_end;
        }

        let (actual_off, next_o1, next_o2, next_o3) = if raw_of > 3 {
            let actual = raw_of - 3;
            (actual as usize, actual, o1, o2)
        } else {
            let mut no1 = o1;
            let mut no2 = o2;
            let mut no3 = o3;
            let actual = resolve_offset_rep(raw_of, seq.ll, &mut no1, &mut no2, &mut no3);
            if actual == 0 {
                *pos = p_before;
                *lit_pos = lp_before;
                *off1 = o1;
                *off2 = o2;
                *off3 = o3;
                return Err(idx);
            }
            (actual as usize, no1, no2, no3)
        };

        let Some(src) = p.checked_sub(actual_off) else {
            *pos = p_before;
            *lit_pos = lp_before;
            *off1 = o1;
            *off2 = o2;
            *off3 = o3;
            return Err(idx);
        };
        if (above_window && actual_off > window_size) || (!above_window && src < window_base) {
            *pos = p_before;
            *lit_pos = lp_before;
            *off1 = o1;
            *off2 = o2;
            *off3 = o3;
            return Err(idx);
        }

        if actual_off >= 16 {
            if ml <= 16 {
                let tmp: [u8; 16] = out[src..src + 16].try_into().unwrap();
                out[p..p + 16].copy_from_slice(&tmp);
                p += ml;
            } else if ml <= 32 {
                let tmp0: [u8; 16] = out[src..src + 16].try_into().unwrap();
                out[p..p + 16].copy_from_slice(&tmp0);
                let tmp1: [u8; 16] = out[src + 16..src + 32].try_into().unwrap();
                out[p + 16..p + 32].copy_from_slice(&tmp1);
                p += ml;
            } else {
                let end = p + ml;
                if end > safe_out16 {
                    *pos = p_before;
                    *lit_pos = lp_before;
                    *off1 = o1;
                    *off2 = o2;
                    *off3 = o3;
                    return Err(idx);
                }
                let mut s = src;
                let mut d = p;
                while d < end && d <= safe_out16 && s <= safe_out16 {
                    let tmp: [u8; 16] = out[s..s + 16].try_into().unwrap();
                    out[d..d + 16].copy_from_slice(&tmp);
                    s += 16;
                    d += 16;
                }
                p = end;
            }
        } else {
            if p + ml > safe_out16 {
                *pos = p_before;
                *lit_pos = lp_before;
                *off1 = o1;
                *off2 = o2;
                *off3 = o3;
                return Err(idx);
            }
            copy_match_small_offset_wild(out, src, p, actual_off, ml);
            p += ml;
        }
        o1 = next_o1;
        o2 = next_o2;
        o3 = next_o3;
    }

    *pos = p;
    *lit_pos = lp;
    *off1 = o1;
    *off2 = o2;
    *off3 = o3;
    Ok(())
}

/// Exact fallback batch executor for tail batches, tight output buffers, or window crossings.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_batch_exact(
    batch: &[DecodedSeq],
    literals: &[u8],
    lit_pos: &mut usize,
    out: &mut [u8],
    pos: &mut usize,
    base_total_out: u64,
    window_base: usize,
    window_size: usize,
    dict_content: &[u8],
    block_limit: usize,
    overflow_is_target_too_small: bool,
    off1: &mut u32,
    off2: &mut u32,
    off3: &mut u32,
) -> Result<(), DirectSeqError> {
    let mut p = *pos;
    let mut lp = *lit_pos;
    let mut o1 = *off1;
    let mut o2 = *off2;
    let mut o3 = *off3;

    for seq in batch {
        let ll = seq.ll as usize;
        let ml = seq.ml as usize;
        if ll > 0 {
            let high = lp + ll;
            if high > literals.len() {
                *pos = p;
                *lit_pos = lp;
                *off1 = o1;
                *off2 = o2;
                *off3 = o3;
                return Err(ExecuteSequencesError::NotEnoughBytesForSequence {
                    wanted: high,
                    have: literals.len(),
                }
                .into());
            }
            check_out_space(p, ll, block_limit, out.len(), overflow_is_target_too_small)?;
            out[p..p + ll].copy_from_slice(&literals[lp..high]);
            p += ll;
            lp = high;
        }
        let actual_offset = resolve_offset_reg(seq.of, seq.ll, &mut o1, &mut o2, &mut o3);
        if actual_offset == 0 {
            *pos = p;
            *lit_pos = lp;
            *off1 = o1;
            *off2 = o2;
            *off3 = o3;
            return Err(ExecuteSequencesError::ZeroOffset.into());
        }
        if ml > 0 {
            check_out_space(p, ml, block_limit, out.len(), overflow_is_target_too_small)?;
            let cur_total = base_total_out + p as u64;
            copy_match_exact(
                out,
                p,
                cur_total,
                window_base,
                window_size,
                dict_content,
                actual_offset as usize,
                ml,
            )?;
            p += ml;
        }
    }

    *pos = p;
    *lit_pos = lp;
    *off1 = o1;
    *off2 = o2;
    *off3 = o3;
    Ok(())
}

/// Copy `1..=64` bytes between non-overlapping slices using at most two
/// overlapping power-of-2 loads/stores (zero libc `memcpy`/`memmove` calls).
#[inline(always)]
fn copy_small_nonoverlap(dst: &mut [u8], src: &[u8]) {
    let n = src.len();
    debug_assert!(n <= 64 && dst.len() == n);
    if n >= 32 {
        let a: [u8; 32] = src[..32].try_into().unwrap();
        let b: [u8; 32] = src[n - 32..n].try_into().unwrap();
        dst[..32].copy_from_slice(&a);
        dst[n - 32..n].copy_from_slice(&b);
    } else if n >= 16 {
        let a: [u8; 16] = src[..16].try_into().unwrap();
        let b: [u8; 16] = src[n - 16..n].try_into().unwrap();
        dst[..16].copy_from_slice(&a);
        dst[n - 16..n].copy_from_slice(&b);
    } else if n >= 8 {
        let a: [u8; 8] = src[..8].try_into().unwrap();
        let b: [u8; 8] = src[n - 8..n].try_into().unwrap();
        dst[..8].copy_from_slice(&a);
        dst[n - 8..n].copy_from_slice(&b);
    } else if n >= 4 {
        let a: [u8; 4] = src[..4].try_into().unwrap();
        let b: [u8; 4] = src[n - 4..n].try_into().unwrap();
        dst[..4].copy_from_slice(&a);
        dst[n - 4..n].copy_from_slice(&b);
    } else if n >= 2 {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[n - 1] = src[n - 1];
    } else if n == 1 {
        dst[0] = src[0];
    }
}

/// Copy `1..=64` non-overlapping match bytes inside `out` (`src + n <= pos`)
/// using at most two overlapping power-of-2 loads/stores (zero libc `memmove` calls).
#[inline(always)]
fn copy_small_match_in_slice(out: &mut [u8], src: usize, pos: usize, n: usize) {
    debug_assert!(n <= 64 && src + n <= pos);
    if n >= 32 {
        let a: [u8; 32] = out[src..src + 32].try_into().unwrap();
        let b: [u8; 32] = out[src + n - 32..src + n].try_into().unwrap();
        out[pos..pos + 32].copy_from_slice(&a);
        out[pos + n - 32..pos + n].copy_from_slice(&b);
    } else if n >= 16 {
        let a: [u8; 16] = out[src..src + 16].try_into().unwrap();
        let b: [u8; 16] = out[src + n - 16..src + n].try_into().unwrap();
        out[pos..pos + 16].copy_from_slice(&a);
        out[pos + n - 16..pos + n].copy_from_slice(&b);
    } else if n >= 8 {
        let a: [u8; 8] = out[src..src + 8].try_into().unwrap();
        let b: [u8; 8] = out[src + n - 8..src + n].try_into().unwrap();
        out[pos..pos + 8].copy_from_slice(&a);
        out[pos + n - 8..pos + n].copy_from_slice(&b);
    } else if n >= 4 {
        let a: [u8; 4] = out[src..src + 4].try_into().unwrap();
        let b: [u8; 4] = out[src + n - 4..src + n].try_into().unwrap();
        out[pos..pos + 4].copy_from_slice(&a);
        out[pos + n - 4..pos + n].copy_from_slice(&b);
    } else if n >= 2 {
        let b0 = out[src];
        let b1 = out[src + 1];
        let b2 = out[src + n - 1];
        out[pos] = b0;
        out[pos + 1] = b1;
        out[pos + n - 1] = b2;
    } else if n == 1 {
        out[pos] = out[src];
    }
}

/// Read `n` bits (`0 <= n <= 56`) from MSB of reversed bitstream `bit_stream`
/// when `*bits_rem` bits remain. Returns `None` if `*bits_rem < n`.
#[inline(always)]
fn read_rev_bits_u64(bit_stream: &[u8], bits_rem: &mut isize, n: usize) -> Option<u64> {
    if *bits_rem < n as isize {
        *bits_rem -= n as isize;
        return None;
    }
    if n == 0 {
        return Some(0);
    }
    let br = *bits_rem as usize;
    let val = if br >= 64 {
        let total_bytes = br.div_ceil(8);
        let bit_off = total_bytes * 8 - br;
        let raw = u64::from_le_bytes(bit_stream[total_bytes - 8..total_bytes].try_into().unwrap());
        (raw << bit_off) >> (64 - n)
    } else {
        let raw = if bit_stream.len() >= 8 {
            u64::from_le_bytes(bit_stream[..8].try_into().unwrap())
        } else {
            let nbytes = br.div_ceil(8);
            let mut v = 0u64;
            for (i, &b) in bit_stream[..nbytes].iter().enumerate() {
                v |= (b as u64) << (i * 8);
            }
            v
        };
        (raw >> (br - n)) & ((1u64 << n) - 1)
    };
    *bits_rem -= n as isize;
    Some(val)
}

/// Cold helper for a rare match that starts in `dict_content` and crosses into `out[0..]`.
#[cold]
#[inline(never)]
fn copy_dict_boundary_match(out: &mut [u8], pos: usize, dict_tail: &[u8], ml: usize) {
    let from_dict = dict_tail.len();
    out[pos..pos + from_dict].copy_from_slice(dict_tail);
    let rem = ml - from_dict;
    let dst_start = pos + from_dict;
    if dst_start >= rem {
        out.copy_within(0..rem, dst_start);
    } else {
        out.copy_within(0..dst_start, dst_start);
        let mut written = dst_start;
        while written < rem {
            let step = written.min(rem - written);
            out.copy_within(dst_start..dst_start + step, dst_start + written);
            written += step;
        }
    }
}

/// Execute a single exact sequence inside a direct-linear block
/// (`window_base == 0`, `base_total_out == 0`), supporting optional `dict_content`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn exec_direct_in_window_exact_one(
    ll_u32: u32,
    ml_u32: u32,
    raw_of: u32,
    literals: &[u8],
    lp: &mut usize,
    out: &mut [u8],
    p: &mut usize,
    window_size: usize,
    dict_content: &[u8],
    block_limit: usize,
    overflow_is_target_too_small: bool,
    o1: &mut u32,
    o2: &mut u32,
    o3: &mut u32,
) -> Result<(), DirectSeqError> {
    let ll = ll_u32 as usize;
    let ml = ml_u32 as usize;
    if ll > 0 {
        let high = *lp + ll;
        if high > literals.len() {
            return Err(ExecuteSequencesError::NotEnoughBytesForSequence {
                wanted: high,
                have: literals.len(),
            }
            .into());
        }
        check_out_space(*p, ll, block_limit, out.len(), overflow_is_target_too_small)?;
        if ll <= 64 {
            copy_small_nonoverlap(&mut out[*p..*p + ll], &literals[*lp..high]);
        } else {
            out[*p..*p + ll].copy_from_slice(&literals[*lp..high]);
        }
        *p += ll;
        *lp = high;
    }

    let actual_off = resolve_offset_reg(raw_of, ll_u32, o1, o2, o3) as usize;
    if actual_off == 0 {
        return Err(ExecuteSequencesError::ZeroOffset.into());
    }

    if ml > 0 {
        check_out_space(*p, ml, block_limit, out.len(), overflow_is_target_too_small)?;
        if *p > window_size {
            if actual_off > window_size {
                return Err(ExecuteSequencesError::DecodebufferError(
                    crate::decoding::errors::DecodeBufferError::OffsetTooBig {
                        offset: actual_off,
                        buf_len: *p,
                    },
                )
                .into());
            }
        } else if actual_off > *p {
            let bytes_from_dict = actual_off - *p;
            if bytes_from_dict > dict_content.len() {
                return Err(ExecuteSequencesError::DecodebufferError(
                    crate::decoding::errors::DecodeBufferError::NotEnoughBytesInDictionary {
                        got: dict_content.len(),
                        need: bytes_from_dict,
                    },
                )
                .into());
            }
            let dict_start = dict_content.len() - bytes_from_dict;
            if bytes_from_dict >= ml {
                if ml <= 64 {
                    copy_small_nonoverlap(
                        &mut out[*p..*p + ml],
                        &dict_content[dict_start..dict_start + ml],
                    );
                } else {
                    out[*p..*p + ml].copy_from_slice(&dict_content[dict_start..dict_start + ml]);
                }
            } else {
                copy_dict_boundary_match(out, *p, &dict_content[dict_start..], ml);
            }
            *p += ml;
            return Ok(());
        }
        let src = *p - actual_off;
        if actual_off >= ml {
            if ml <= 64 {
                copy_small_match_in_slice(out, src, *p, ml);
            } else {
                out.copy_within(src..src + ml, *p);
            }
        } else if actual_off == 1 {
            let b = out[src];
            out[*p..*p + ml].fill(b);
        } else if ml <= 16 {
            for i in 0..ml {
                out[*p + i] = out[src + i];
            }
        } else {
            out.copy_within(src..src + actual_off, *p);
            let mut written = actual_off;
            while written < ml {
                let step = written.min(ml - written);
                out.copy_within(*p..*p + step, *p + written);
                written += step;
            }
        }
        *p += ml;
    }
    Ok(())
}

/// Cold fallback for rare tail sequences requiring `> 56` bits.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_tail_seq_over56(
    bit_stream: &[u8],
    bits_rem: &mut isize,
    ll_e: u64,
    ml_e: u64,
    of_e: u64,
    state_sum: usize,
    is_last: bool,
    ll_st: &mut usize,
    ml_st: &mut usize,
    of_st: &mut usize,
) -> Option<(u32, u32, u32)> {
    let of_eb = of_e as u8;
    let ml_eb = ml_e as u8;
    let ll_eb = ll_e as u8;
    let obits = read_rev_bits_u64(bit_stream, bits_rem, of_eb as usize)?;
    let mut w_ml_ll = read_rev_bits_u64(bit_stream, bits_rem, (ml_eb + ll_eb) as usize)?;
    let ll_add = pop_lsb(&mut w_ml_ll, ll_eb) as u32;
    let ml_add = low_bits(w_ml_ll, ml_eb) as u32;
    if !is_last {
        let mut w_st = read_rev_bits_u64(bit_stream, bits_rem, state_sum)?;
        let of_sb = (of_e >> 8) as u8;
        let of_st_add = pop_lsb(&mut w_st, of_sb) as usize;
        let ml_sb = (ml_e >> 8) as u8;
        let ml_st_add = pop_lsb(&mut w_st, ml_sb) as usize;
        let ll_sb = (ll_e >> 8) as u8;
        let ll_st_add = low_bits(w_st, ll_sb) as usize;
        *ll_st = ((ll_e >> 16) as u16) as usize + ll_st_add;
        *ml_st = ((ml_e >> 16) as u16) as usize + ml_st_add;
        *of_st = ((of_e >> 16) as u16) as usize + of_st_add;
    }
    Some((
        (ll_e >> 32) as u32 + ll_add,
        (ml_e >> 32) as u32 + ml_add,
        (of_e >> 32) as u32 + obits as u32,
    ))
}

/// Fast direct-in-window tail & short-dict decoder + executor.
///
/// Maintains a live 64-bit bit container with lazy refills while `bits_rem >= 64`
/// and uses the preloaded bottom 64 bits (`raw_low`) for the final `< 64` bits
/// (supporting any `bit_stream.len() >= 1`).
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
#[allow(clippy::too_many_arguments)]
fn finish_direct_in_window_tail(
    tabs: &PackedSeqTables,
    bit_stream: &[u8],
    st: &mut FusedExecState<'_>,
    rem_to_decode: usize,
    literals: &[u8],
    out: &mut [u8],
    dict_content: &[u8],
    block_limit: usize,
    overflow_is_target_too_small: bool,
) -> Result<(), DirectSeqError> {
    let mut bits_rem: isize = (st.src_rem.len() * 8) as isize - st.bits_consumed as isize;
    let mut ll_st = st.ll_st;
    let mut ml_st = st.ml_st;
    let mut of_st = st.of_st;
    let mut p = st.pos;
    let mut lp = st.lit_pos;
    let mut o1 = st.off1;
    let mut o2 = st.off2;
    let mut o3 = st.off3;

    // Preload low 64 bits once (works for any `bit_stream.len() >= 1`).
    let raw_low = if bit_stream.len() >= 8 {
        u64::from_le_bytes(bit_stream[..8].try_into().unwrap())
    } else {
        let mut v = 0u64;
        for (i, &b) in bit_stream.iter().enumerate() {
            v |= (b as u64) << (i * 8);
        }
        v
    };

    let mut cur_end = st.src_rem.len();
    let mut cur_bc = st.bits_consumed as usize;
    let mut container = if cur_end >= 8 {
        u64::from_le_bytes(bit_stream[cur_end - 8..cur_end].try_into().unwrap())
    } else {
        raw_low
    };

    for i in 0..rem_to_decode {
        let is_last = i + 1 == rem_to_decode;
        let ll_e = tabs.ll[ll_st & 511];
        let ml_e = tabs.ml[ml_st & 511];
        let of_e = tabs.of[of_st & 255];

        let sum_e = ll_e.wrapping_add(ml_e).wrapping_add(of_e);
        let extra_sum = (sum_e as u8) as usize;
        let state_sum = if is_last {
            0usize
        } else {
            ((sum_e >> 8) as u8) as usize
        };
        let total = extra_sum + state_sum;

        let (ll_u32, ml_u32, raw_of);
        if total <= 56 {
            if bits_rem < total as isize {
                st.pos = p;
                st.lit_pos = lp;
                st.off1 = o1;
                st.off2 = o2;
                st.off3 = o3;
                return Err(DecodeSequenceError::NotEnoughBytesForNumSequences.into());
            }
            let br = bits_rem as usize;
            let w = if total == 0 {
                0
            } else if br < 64 {
                (raw_low >> (br - total)) & ((1u64 << total) - 1)
            } else {
                if cur_bc + total > 64 {
                    let adv = cur_bc >> 3;
                    cur_end -= adv;
                    cur_bc &= 7;
                    container =
                        u64::from_le_bytes(bit_stream[cur_end - 8..cur_end].try_into().unwrap());
                }
                let shift = 64 - cur_bc - total;
                cur_bc += total;
                (container >> shift) & ((1u64 << total) - 1)
            };
            bits_rem -= total as isize;

            let mut w_ex = if is_last {
                w
            } else {
                let mut w_st = w;
                let of_sb = (of_e >> 8) as u8;
                let of_st_add = pop_lsb(&mut w_st, of_sb) as usize;
                let ml_sb = (ml_e >> 8) as u8;
                let ml_st_add = pop_lsb(&mut w_st, ml_sb) as usize;
                let ll_sb = (ll_e >> 8) as u8;
                let ll_st_add = low_bits(w_st, ll_sb) as usize;
                ll_st = ((ll_e >> 16) as u16) as usize + ll_st_add;
                ml_st = ((ml_e >> 16) as u16) as usize + ml_st_add;
                of_st = ((of_e >> 16) as u16) as usize + of_st_add;
                w >> (state_sum as u32)
            };
            let ll_eb = ll_e as u8;
            let ll_add = pop_lsb(&mut w_ex, ll_eb) as u32;
            let ml_eb = ml_e as u8;
            let ml_add = pop_lsb(&mut w_ex, ml_eb) as u32;
            let of_eb = of_e as u8;
            let obits = low_bits(w_ex, of_eb) as u32;
            ll_u32 = (ll_e >> 32) as u32 + ll_add;
            ml_u32 = (ml_e >> 32) as u32 + ml_add;
            raw_of = (of_e >> 32) as u32 + obits;
        } else {
            let Some((c_ll, c_ml, c_of)) = decode_tail_seq_over56(
                bit_stream,
                &mut bits_rem,
                ll_e,
                ml_e,
                of_e,
                state_sum,
                is_last,
                &mut ll_st,
                &mut ml_st,
                &mut of_st,
            ) else {
                st.pos = p;
                st.lit_pos = lp;
                st.off1 = o1;
                st.off2 = o2;
                st.off3 = o3;
                return Err(DecodeSequenceError::NotEnoughBytesForNumSequences.into());
            };
            if bits_rem >= 64 {
                let br = bits_rem as usize;
                cur_end = br.div_ceil(8);
                cur_bc = cur_end * 8 - br;
                container =
                    u64::from_le_bytes(bit_stream[cur_end - 8..cur_end].try_into().unwrap());
            }
            ll_u32 = c_ll;
            ml_u32 = c_ml;
            raw_of = c_of;
        }

        if let Err(e) = exec_direct_in_window_exact_one(
            ll_u32,
            ml_u32,
            raw_of,
            literals,
            &mut lp,
            out,
            &mut p,
            st.window_size,
            dict_content,
            block_limit,
            overflow_is_target_too_small,
            &mut o1,
            &mut o2,
            &mut o3,
        ) {
            st.pos = p;
            st.lit_pos = lp;
            st.off1 = o1;
            st.off2 = o2;
            st.off3 = o3;
            return Err(e);
        }
    }

    if lp < literals.len() {
        let remaining = literals.len() - lp;
        if let Err(e) = check_out_space(
            p,
            remaining,
            block_limit,
            out.len(),
            overflow_is_target_too_small,
        ) {
            st.pos = p;
            st.lit_pos = lp;
            st.off1 = o1;
            st.off2 = o2;
            st.off3 = o3;
            return Err(e);
        }
        if remaining <= 64 {
            copy_small_nonoverlap(&mut out[p..p + remaining], &literals[lp..]);
        } else {
            out[p..p + remaining].copy_from_slice(&literals[lp..]);
        }
        p += remaining;
        lp = literals.len();
    }

    st.pos = p;
    st.lit_pos = lp;
    st.off1 = o1;
    st.off2 = o2;
    st.off3 = o3;

    if bits_rem > 0 {
        Err(DecodeSequenceError::ExtraBits {
            bits_remaining: bits_rem,
        }
        .into())
    } else {
        Ok(())
    }
}

/// Two-stage L1-batched (128 sequences per batch) decoder + executor writing
/// directly into `out`. Stage 1 (`decode_seq_batch_fast`) and Stage 2
/// (`execute_batch_fast_inner`) are isolated `#[autoversion]` functions so each
/// inner loop owns all x86-64 GP registers without spilling.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn batched_decode_execute_to_slice(
    section: &SequencesHeader,
    bit_stream: &[u8],
    fse: &mut FSEScratch,
    offset_hist: &mut [u32; 3],
    literals_buf: &[u8],
    literals_len: usize,
    out: &mut [u8],
    out_pos: &mut usize,
    total_out: &mut u64,
    window_base: usize,
    window_size: usize,
    dict_content: &[u8],
    block_limit: usize,
    overflow_is_target_too_small: bool,
) -> Result<(), DirectSeqError> {
    let ll_al = fse.literal_lengths.accuracy_log;
    let of_al = fse.offsets.accuracy_log;
    let ml_al = fse.match_lengths.accuracy_log;
    if ll_al == 0 || of_al == 0 || ml_al == 0 {
        return Err(DecodeSequenceError::FSEDecoderError(
            crate::decoding::errors::FSEDecoderError::TableIsUninitialized,
        )
        .into());
    }

    let of_all_valid = fse.of_all_valid;
    let ml_all_nonzero = fse.ml_all_nonzero;
    let num_sequences = section.num_sequences as usize;
    let last_idx = num_sequences - 1;

    let mut pos = *out_pos;
    let base_total_out = *total_out - pos as u64;
    let mut lit_pos = 0usize;
    let mut off1 = offset_hist[0];
    let mut off2 = offset_hist[1];
    let mut off3 = offset_hist[2];

    let mut seq_idx = 0usize;

    // Fast direct-linear path (zero `seq_batch` allocation, zero `BitReaderReversed`,
    // zero libc `memcpy`/`memmove` calls on small tail copies). Works for every
    // direct-to-slice frame up to 4 GiB, including blocks beyond `window_size`.
    let eff_out_limit = block_limit.min(out.len());
    let direct_linear =
        window_base == 0 && base_total_out == 0 && eff_out_limit <= (u32::MAX as usize) - 64;

    if direct_linear && !bit_stream.is_empty() && of_all_valid && ml_all_nonzero {
        let last_byte = bit_stream[bit_stream.len() - 1];
        if last_byte == 0 {
            return Err(DecodeSequenceError::ExtraPadding { skipped_bits: 9 }.into());
        }
        let mut bits_consumed = (last_byte.leading_zeros() + 1) as u8;
        let init_total = ll_al + of_al + ml_al;
        let total_bits = bit_stream.len() * 8;
        if total_bits < (bits_consumed as usize + init_total as usize) {
            return Err(DecodeSequenceError::NotEnoughBytesForNumSequences.into());
        }
        let init_container = if bit_stream.len() >= 8 {
            load_tail_u64(bit_stream)
        } else {
            let mut v = 0u64;
            for (i, &b) in bit_stream.iter().enumerate() {
                v |= (b as u64) << (i * 8);
            }
            v << (64 - total_bits)
        };
        let init_shift = (64u8.wrapping_sub(bits_consumed).wrapping_sub(init_total)) & 63;
        let mut iw = init_container >> init_shift;
        let ml_st = pop_lsb(&mut iw, ml_al) as usize;
        let of_st = pop_lsb(&mut iw, of_al) as usize;
        let ll_st = low_bits(iw, ll_al) as usize;
        bits_consumed += init_total;

        let tabs: &PackedSeqTables = fse
            .packed
            .as_deref()
            .expect("packed sequence tables initialized by maybe_update_fse_tables");

        let mut fst = FusedExecState {
            src_rem: bit_stream,
            bits_consumed,
            ll_st,
            ml_st,
            of_st,
            pos,
            lit_pos,
            window_size,
            off1,
            off2,
            off3,
        };
        // Short dictionary blocks hit `dict_content` on almost every sequence;
        // go straight to `finish_direct_in_window_tail` instead of bouncing
        // in and out of `fused_v3` on every match.
        let try_fused = bit_stream.len() >= 8
            && (dict_content.is_empty() || fst.pos >= window_size || num_sequences > 128);
        if try_fused && eff_out_limit >= 32 && literals_buf.len() >= 32 {
            let lit_limit = literals_len.min(literals_buf.len() - 32);
            let mut short_dict_exits = 0u32;
            while seq_idx < last_idx
                && fst.src_rem.len() >= ((fst.bits_consumed >> 3) as usize) + 8
                && fst.pos + 32 <= eff_out_limit
                && fst.lit_pos <= lit_limit
                && (fst.off1 as usize) <= window_size
                && (fst.off2 as usize) <= window_size
                && (fst.off3 as usize) <= window_size
            {
                let mut exit = FusedExit::Done;
                let done = fused_decode_execute_direct_in_window(
                    tabs,
                    &mut fst,
                    last_idx - seq_idx,
                    literals_buf,
                    literals_len,
                    &mut out[..eff_out_limit],
                    &mut exit,
                );
                seq_idx += done;
                let seq = match exit {
                    FusedExit::Pending(seq) => seq,
                    FusedExit::PendingMatch { actual_off, ml } => {
                        finish_pending_overlap_match(
                            &mut out[..eff_out_limit],
                            &mut fst.pos,
                            actual_off as usize,
                            ml as usize,
                        );
                        seq_idx += 1;
                        continue;
                    }
                    FusedExit::Over56 => {
                        let Some(seq) = decode_fused_over56(tabs, &mut fst) else {
                            break;
                        };
                        seq
                    }
                    FusedExit::Done => break,
                };
                seq_idx += 1;
                if let Err(e) = exec_direct_in_window_exact_one(
                    seq.ll,
                    seq.ml,
                    seq.of,
                    &literals_buf[..literals_len],
                    &mut fst.lit_pos,
                    out,
                    &mut fst.pos,
                    window_size,
                    dict_content,
                    block_limit,
                    overflow_is_target_too_small,
                    &mut fst.off1,
                    &mut fst.off2,
                    &mut fst.off3,
                ) {
                    *out_pos = fst.pos;
                    *total_out = base_total_out + fst.pos as u64;
                    offset_hist[0] = fst.off1;
                    offset_hist[1] = fst.off2;
                    offset_hist[2] = fst.off3;
                    return Err(e);
                }
                if !dict_content.is_empty() && fst.pos < window_size && done < 4 {
                    short_dict_exits += 1;
                    if short_dict_exits >= 2 {
                        break;
                    }
                }
            }
        }

        let res = finish_direct_in_window_tail(
            tabs,
            bit_stream,
            &mut fst,
            num_sequences - seq_idx,
            &literals_buf[..literals_len],
            out,
            dict_content,
            block_limit,
            overflow_is_target_too_small,
        );
        *out_pos = fst.pos;
        *total_out = base_total_out + fst.pos as u64;
        offset_hist[0] = fst.off1;
        offset_hist[1] = fst.off2;
        offset_hist[2] = fst.off3;
        return res;
    }

    fse.ensure_seq_batch();
    let tabs: &PackedSeqTables = fse
        .packed
        .as_deref()
        .expect("packed sequence tables initialized by maybe_update_fse_tables");
    let batch: &mut [DecodedSeq] = &mut fse.seq_batch[..SEQ_BATCH_SIZE];
    let ll_tab = &tabs.ll;
    let ml_tab = &tabs.ml;
    let of_tab = &tabs.of;

    let (mut br, mut ll_state, mut of_state, mut ml_state) =
        if bit_stream.len() >= 12 && of_all_valid && ml_all_nonzero {
            let last_byte = bit_stream[bit_stream.len() - 1];
            if last_byte == 0 {
                return Err(DecodeSequenceError::ExtraPadding { skipped_bits: 9 }.into());
            }
            let mut bits_consumed = (last_byte.leading_zeros() + 1) as u8;
            let mut src_rem = bit_stream;
            let init_container = load_tail_u64(src_rem);

            let init_total = ll_al + of_al + ml_al;
            let init_shift = (64u8.wrapping_sub(bits_consumed).wrapping_sub(init_total)) & 63;
            let mut iw = init_container >> init_shift;
            let mut ml_st = pop_lsb(&mut iw, ml_al) as usize;
            let mut of_st = pop_lsb(&mut iw, of_al) as usize;
            let mut ll_st = low_bits(iw, ll_al) as usize;
            bits_consumed += init_total;

            while seq_idx < last_idx && src_rem.len() >= 24 {
                let target = (last_idx - seq_idx).min(SEQ_BATCH_SIZE);
                let (count, packed_sums) = decode_seq_batch_fast(
                    tabs,
                    &mut src_rem,
                    &mut bits_consumed,
                    &mut ll_st,
                    &mut ml_st,
                    &mut of_st,
                    &mut batch[..target],
                );

                seq_idx += count;
                let batch_ll = (packed_sums & 0xFFFF_FFFF) as usize;
                let batch_ml = (packed_sums >> 32) as usize;
                let batch_out = batch_ll + batch_ml;
                let cur_total = base_total_out + pos as u64;
                let above_window =
                    cur_total > window_size as u64 && (pos - window_base) >= window_size;
                let below_window = cur_total + batch_out as u64 <= window_size as u64;

                // Enter the fast wild-copy executor whenever the batch is within
                // `block_limit` and `out.len()` (the fast loops already check
                // `safe_out_end = out.len() - 48` and `lit_safe_end = literals_buf.len() - 16`
                // and bail cleanly to `execute_batch_exact` for just the last ~2 sequences).
                let res: Result<(), DirectSeqError> = if (above_window || below_window)
                    && lit_pos + batch_ll <= literals_len
                    && pos + batch_out <= block_limit
                    && pos + batch_out <= out.len()
                    && out.len() >= 48
                    && literals_buf.len() >= 16
                {
                    let fast_res = execute_batch_fast_inner(
                        &batch[..count],
                        literals_buf,
                        &mut lit_pos,
                        out,
                        &mut pos,
                        window_base,
                        window_size,
                        &mut off1,
                        &mut off2,
                        &mut off3,
                        above_window,
                    );
                    match fast_res {
                        Ok(()) => Ok(()),
                        Err(bail_idx) => execute_batch_exact(
                            &batch[bail_idx..count],
                            &literals_buf[..literals_len],
                            &mut lit_pos,
                            out,
                            &mut pos,
                            base_total_out,
                            window_base,
                            window_size,
                            dict_content,
                            block_limit,
                            overflow_is_target_too_small,
                            &mut off1,
                            &mut off2,
                            &mut off3,
                        ),
                    }
                } else {
                    execute_batch_exact(
                        &batch[..count],
                        &literals_buf[..literals_len],
                        &mut lit_pos,
                        out,
                        &mut pos,
                        base_total_out,
                        window_base,
                        window_size,
                        dict_content,
                        block_limit,
                        overflow_is_target_too_small,
                        &mut off1,
                        &mut off2,
                        &mut off3,
                    )
                };
                if let Err(e) = res {
                    *out_pos = pos;
                    *total_out = base_total_out + pos as u64;
                    offset_hist[0] = off1;
                    offset_hist[1] = off2;
                    offset_hist[2] = off3;
                    return Err(e);
                }
            }

            let br = BitReaderReversed::from_fast_state(
                bit_stream,
                src_rem.len() - 8,
                bits_consumed,
                load_tail_u64(src_rem),
            );
            (br, ll_st, of_st, ml_st)
        } else {
            let mut br = BitReaderReversed::new(bit_stream);
            let mut skipped_bits = 0;
            loop {
                let val = br.get_bits(1);
                skipped_bits += 1;
                if val == 1 || skipped_bits > 8 {
                    break;
                }
            }
            if skipped_bits > 8 {
                return Err(DecodeSequenceError::ExtraPadding { skipped_bits }.into());
            }
            let ll_st = (br.get_bits(ll_al) as usize) & 511;
            let of_st = (br.get_bits(of_al) as usize) & 255;
            let ml_st = (br.get_bits(ml_al) as usize) & 511;
            (br, ll_st, of_st, ml_st)
        };

    // Tail sequences (typically final 1..=6 sequences): decode into `batch` and
    // execute in a single `execute_batch_exact` call to avoid per-sequence call overhead.
    let literals_exact = &literals_buf[..literals_len];
    while seq_idx < num_sequences {
        let mut tail_n = 0usize;
        while seq_idx < num_sequences && tail_n < batch.len() {
            let of_e = of_tab[of_state & 255];
            let ml_e = ml_tab[ml_state & 511];
            let ll_e = ll_tab[ll_state & 511];

            let of_extra = of_e as u8;
            if !of_all_valid && of_extra > MAX_OFFSET_CODE {
                if tail_n > 0 {
                    if let Err(e) = execute_batch_exact(
                        &batch[..tail_n],
                        literals_exact,
                        &mut lit_pos,
                        out,
                        &mut pos,
                        base_total_out,
                        window_base,
                        window_size,
                        dict_content,
                        block_limit,
                        overflow_is_target_too_small,
                        &mut off1,
                        &mut off2,
                        &mut off3,
                    ) {
                        *out_pos = pos;
                        *total_out = base_total_out + pos as u64;
                        offset_hist[0] = off1;
                        offset_hist[1] = off2;
                        offset_hist[2] = off3;
                        return Err(e);
                    }
                }
                *out_pos = pos;
                *total_out = base_total_out + pos as u64;
                offset_hist[0] = off1;
                offset_hist[1] = off2;
                offset_hist[2] = off3;
                return Err(DecodeSequenceError::UnsupportedOffset {
                    offset_code: of_extra,
                }
                .into());
            }

            let (obits, ml_add, ll_add) = br.get_bits_triple(of_extra, ml_e as u8, ll_e as u8);
            if seq_idx < last_idx {
                let (ll_st_add, ml_st_add, of_st_add) =
                    br.get_bits_triple((ll_e >> 8) as u8, (ml_e >> 8) as u8, (of_e >> 8) as u8);
                ll_state = ((ll_e >> 16) as u16) as usize + ll_st_add as usize;
                ml_state = ((ml_e >> 16) as u16) as usize + ml_st_add as usize;
                of_state = ((of_e >> 16) as u16) as usize + of_st_add as usize;
            }

            if !br.has_no_overread() && br.bits_remaining() < 0 {
                *out_pos = pos;
                *total_out = base_total_out + pos as u64;
                offset_hist[0] = off1;
                offset_hist[1] = off2;
                offset_hist[2] = off3;
                return Err(DecodeSequenceError::NotEnoughBytesForNumSequences.into());
            }

            batch[tail_n] = DecodedSeq {
                ll: (ll_e >> 32) as u32 + ll_add as u32,
                ml: (ml_e >> 32) as u32 + ml_add as u32,
                of: (of_e >> 32) as u32 + obits as u32,
            };
            tail_n += 1;
            seq_idx += 1;
        }
        if let Err(e) = execute_batch_exact(
            &batch[..tail_n],
            literals_exact,
            &mut lit_pos,
            out,
            &mut pos,
            base_total_out,
            window_base,
            window_size,
            dict_content,
            block_limit,
            overflow_is_target_too_small,
            &mut off1,
            &mut off2,
            &mut off3,
        ) {
            *out_pos = pos;
            *total_out = base_total_out + pos as u64;
            offset_hist[0] = off1;
            offset_hist[1] = off2;
            offset_hist[2] = off3;
            return Err(e);
        }
    }

    // Trailing literals
    if lit_pos < literals_len {
        let remaining = literals_len - lit_pos;
        if let Err(e) = check_out_space(
            pos,
            remaining,
            block_limit,
            out.len(),
            overflow_is_target_too_small,
        ) {
            *out_pos = pos;
            *total_out = base_total_out + pos as u64;
            offset_hist[0] = off1;
            offset_hist[1] = off2;
            offset_hist[2] = off3;
            return Err(e);
        }
        out[pos..pos + remaining].copy_from_slice(&literals_exact[lit_pos..]);
        pos += remaining;
    }

    *out_pos = pos;
    *total_out = base_total_out + pos as u64;
    offset_hist[0] = off1;
    offset_hist[1] = off2;
    offset_hist[2] = off3;

    if br.bits_remaining() > 0 {
        Err(DecodeSequenceError::ExtraBits {
            bits_remaining: br.bits_remaining(),
        }
        .into())
    } else {
        Ok(())
    }
}

/// RLE-mode sequence decode+execute directly into `out`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_execute_rle_to_slice(
    section: &SequencesHeader,
    bit_stream: &[u8],
    fse: &FSEScratch,
    offset_hist: &mut [u32; 3],
    literals: &[u8],
    out: &mut [u8],
    out_pos: &mut usize,
    total_out: &mut u64,
    window_base: usize,
    window_size: usize,
    dict_content: &[u8],
    block_limit: usize,
    overflow_is_target_too_small: bool,
) -> Result<(), DirectSeqError> {
    let mut br = BitReaderReversed::new(bit_stream);
    let mut skipped_bits = 0;
    loop {
        let val = br.get_bits(1);
        skipped_bits += 1;
        if val == 1 || skipped_bits > 8 {
            break;
        }
    }
    if skipped_bits > 8 {
        return Err(DecodeSequenceError::ExtraPadding { skipped_bits }.into());
    }

    let mut ll_dec = FSEDecoder::new(&fse.literal_lengths);
    let mut ml_dec = FSEDecoder::new(&fse.match_lengths);
    let mut of_dec = FSEDecoder::new(&fse.offsets);

    if fse.ll_rle.is_none() {
        ll_dec.init_state(&mut br)?;
    }
    if fse.of_rle.is_none() {
        of_dec.init_state(&mut br)?;
    }
    if fse.ml_rle.is_none() {
        ml_dec.init_state(&mut br)?;
    }

    let num_sequences = section.num_sequences as usize;
    let ll_rle = fse.ll_rle;
    let ml_rle = fse.ml_rle;
    let of_rle = fse.of_rle;

    let mut pos = *out_pos;
    let base_total_out = *total_out - pos as u64;
    let mut lit_pos = 0usize;
    let mut off1 = offset_hist[0];
    let mut off2 = offset_hist[1];
    let mut off3 = offset_hist[2];

    for seq_idx in 0..num_sequences {
        let (ll_code, ll_nbits) = match ll_rle {
            Some(rle) => (rle, 0u8),
            None => {
                let (sym, nbits, _) = ll_dec.decode_and_params();
                (sym, nbits)
            }
        };
        let (ml_code, ml_nbits) = match ml_rle {
            Some(rle) => (rle, 0u8),
            None => {
                let (sym, nbits, _) = ml_dec.decode_and_params();
                (sym, nbits)
            }
        };
        let (of_code, of_nbits) = match of_rle {
            Some(rle) => (rle, 0u8),
            None => {
                let (sym, nbits, _) = of_dec.decode_and_params();
                (sym, nbits)
            }
        };

        let (ll_value, ll_extra_bits) = lookup_ll_code(ll_code);
        let (ml_value, ml_extra_bits) = lookup_ml_code(ml_code);

        if of_code > MAX_OFFSET_CODE {
            return Err(DecodeSequenceError::UnsupportedOffset {
                offset_code: of_code,
            }
            .into());
        }

        let (obits, ml_add, ll_add) = br.get_bits_triple(of_code, ml_extra_bits, ll_extra_bits);
        if seq_idx + 1 < num_sequences {
            let (ll_state_add, ml_state_add, of_state_add) =
                br.get_bits_triple(ll_nbits, ml_nbits, of_nbits);
            if ll_rle.is_none() {
                ll_dec.apply_state_update(ll_state_add);
            }
            if ml_rle.is_none() {
                ml_dec.apply_state_update(ml_state_add);
            }
            if of_rle.is_none() {
                of_dec.apply_state_update(of_state_add);
            }
        }

        let offset = obits as u32 + (1u32 << of_code);
        if offset == 0 {
            return Err(DecodeSequenceError::ZeroOffset.into());
        }
        if br.bits_remaining() < 0 {
            return Err(DecodeSequenceError::NotEnoughBytesForNumSequences.into());
        }

        let seq = DecodedSeq {
            ll: ll_value + ll_add as u32,
            ml: ml_value + ml_add as u32,
            of: offset,
        };
        execute_batch_exact(
            core::slice::from_ref(&seq),
            literals,
            &mut lit_pos,
            out,
            &mut pos,
            base_total_out,
            window_base,
            window_size,
            dict_content,
            block_limit,
            overflow_is_target_too_small,
            &mut off1,
            &mut off2,
            &mut off3,
        )?;
    }

    if lit_pos < literals.len() {
        let remaining = literals.len() - lit_pos;
        check_out_space(
            pos,
            remaining,
            block_limit,
            out.len(),
            overflow_is_target_too_small,
        )?;
        out[pos..pos + remaining].copy_from_slice(&literals[lit_pos..]);
        pos += remaining;
    }

    *out_pos = pos;
    *total_out = base_total_out + pos as u64;
    offset_hist[0] = off1;
    offset_hist[1] = off2;
    offset_hist[2] = off3;

    if br.bits_remaining() > 0 {
        Err(DecodeSequenceError::ExtraBits {
            bits_remaining: br.bits_remaining(),
        }
        .into())
    } else {
        Ok(())
    }
}

/// Fused decode+execute: decode each sequence from the bitstream and immediately
/// execute it (copy literals + match) into the decode buffer.
pub fn decode_and_execute_sequences(
    section: &SequencesHeader,
    scratch: &mut DecoderScratch,
    seq_data_offset: usize,
    seq_data_len: usize,
) -> Result<(), DecompressBlockError> {
    // Reserve max block output + 32 bytes of wild-copy slack.
    scratch
        .buffer
        .reserve(crate::common::MAX_BLOCK_SIZE as usize + 32);

    let DecoderScratch {
        fse,
        buffer,
        offset_hist,
        literals_buffer,
        block_content_buffer,
        ..
    } = scratch;

    let seq_src = &block_content_buffer[seq_data_offset..seq_data_offset + seq_data_len];
    let literals_len = literals_buffer.len();
    let window_base = buffer.buffer.drain_pos;
    let window_size = buffer.window_size;
    let block_max_size = window_size.min(crate::common::MAX_BLOCK_SIZE as usize);
    let block_limit = buffer.buffer.pos + block_max_size;

    decode_and_execute_sequences_to_slice(
        section,
        seq_src,
        fse,
        None,
        offset_hist,
        literals_buffer,
        literals_len,
        &mut buffer.buffer.buf,
        &mut buffer.buffer.pos,
        &mut buffer.total_output_counter,
        window_base,
        window_size,
        &buffer.dict_content,
        block_limit,
        false,
    )
    .map_err(|e| match e {
        DirectSeqError::Block(be) => be,
        DirectSeqError::TargetTooSmall => ExecuteSequencesError::BlockContentTooLarge.into(),
    })
}

#[test]
fn test_ll_default() {
    let mut table = crate::fse::FSETable::new(MAX_LITERAL_LENGTH_CODE);
    table
        .build_from_probabilities(
            LL_DEFAULT_ACC_LOG,
            &Vec::from(&LITERALS_LENGTH_DEFAULT_DISTRIBUTION[..]),
        )
        .unwrap();

    #[cfg(feature = "std")]
    for (idx, entry) in table.decode.iter().enumerate() {
        std::println!(
            "{:3}: {:3} {:3} {:3}",
            idx,
            entry.symbol,
            entry.num_bits,
            entry.base_line
        );
    }

    assert!(table.decode.len() == 64);

    //just test a few values. TODO test all values
    assert!(table.decode[0].symbol == 0);
    assert!(table.decode[0].num_bits == 4);
    assert!(table.decode[0].base_line == 0);

    assert!(table.decode[19].symbol == 27);
    assert!(table.decode[19].num_bits == 6);
    assert!(table.decode[19].base_line == 0);

    assert!(table.decode[39].symbol == 25);
    assert!(table.decode[39].num_bits == 4);
    assert!(table.decode[39].base_line == 16);

    assert!(table.decode[60].symbol == 35);
    assert!(table.decode[60].num_bits == 6);
    assert!(table.decode[60].base_line == 0);

    assert!(table.decode[59].symbol == 24);
    assert!(table.decode[59].num_bits == 5);
    assert!(table.decode[59].base_line == 32);
}

#[test]
fn direct_linear_window_boundary_enforced() {
    use crate::decoding::errors::DecodeBufferError;

    let mut out = alloc::vec![0u8; 4096];
    let out_len = out.len();
    for (i, b) in out.iter_mut().enumerate().take(2048) {
        *b = (i as u8).wrapping_mul(31);
    }
    let window_size = 1024usize;
    let lits = [0xAAu8; 16];

    // 1. Below window_size: offset > pos => NotEnoughBytesInDictionary.
    let (mut p, mut lp, mut o1, mut o2, mut o3) = (512usize, 0usize, 1u32, 4u32, 8u32);
    let err = exec_direct_in_window_exact_one(
        0,
        4,
        513 + 3,
        &lits,
        &mut lp,
        &mut out,
        &mut p,
        window_size,
        &[],
        out_len,
        false,
        &mut o1,
        &mut o2,
        &mut o3,
    )
    .expect_err("must reject offset > pos");
    assert!(matches!(
        err,
        DirectSeqError::Block(DecompressBlockError::ExecuteSequencesError(
            ExecuteSequencesError::DecodebufferError(
                DecodeBufferError::NotEnoughBytesInDictionary { got: 0, need: 1 }
            )
        ))
    ));

    // 2. Above window_size: offset == window_size succeeds, offset == window_size + 1 => OffsetTooBig.
    let (mut p, mut lp, mut o1, mut o2, mut o3) = (2048usize, 0usize, 1u32, 4u32, 8u32);
    assert!(
        exec_direct_in_window_exact_one(
            0,
            8,
            (window_size as u32) + 3,
            &lits,
            &mut lp,
            &mut out,
            &mut p,
            window_size,
            &[],
            out_len,
            false,
            &mut o1,
            &mut o2,
            &mut o3,
        )
        .is_ok(),
        "offset == window_size must succeed"
    );
    assert_eq!(p, 2056);
    assert_eq!(&out[2048..2056], &out[1024..1032]);

    let err = exec_direct_in_window_exact_one(
        0,
        8,
        (window_size as u32 + 1) + 3,
        &lits,
        &mut lp,
        &mut out,
        &mut p,
        window_size,
        &[],
        out_len,
        false,
        &mut o1,
        &mut o2,
        &mut o3,
    )
    .expect_err("must reject offset > window_size when pos > window_size");
    assert!(matches!(
        err,
        DirectSeqError::Block(DecompressBlockError::ExecuteSequencesError(
            ExecuteSequencesError::DecodebufferError(DecodeBufferError::OffsetTooBig {
                offset: 1025,
                buf_len: 2056
            })
        ))
    ));
}

#[test]
fn consecutive_predefined_tiny_frames_and_block0_repeat_rejected() {
    // Tiny inputs with 1..5 sequences exercise both `< 8 B` direct sequence bitstreams
    // and O(1) cached predefined-table reuse across consecutive frames on one decoder.
    let samples: [&[u8]; 4] = [
        b"hello world hello world hello world",
        b"{\"id\":1,\"name\":\"alpha\",\"tags\":[\"alpha\",\"beta\",\"alpha\"]}",
        b"aaaaabbbbbcccccdddddaaaaabbbbbcccccddddd1234567890",
        b"{\"ok\":true,\"items\":[1,2,3,1,2,3,1,2,3,4,5,6]}",
    ];

    let mut dec = crate::decoding::FrameDecoder::new();
    let mut dst = alloc::vec![0u8; 512];
    let mut out_vec = alloc::vec::Vec::new();
    for sample in samples {
        for level in [-5, 1, 3] {
            let compressed = crate::compress(sample, crate::CompressionLevel::Level(level));
            out_vec.clear();
            let (_, written) = dec
                .decompress_into_vec(&compressed, &mut out_vec, Some(512), true, None)
                .expect("decompress_into_vec tiny");
            assert_eq!(written, sample.len());
            assert_eq!(out_vec.as_slice(), sample);

            let (_, n) = dec
                .decompress_into_slice(&compressed, &mut dst, Some(512), true, None)
                .expect("decompress_into_slice tiny");
            assert_eq!(&dst[..n], sample);
        }
    }

    // Craft a minimal valid zstd frame with a Compressed block whose sequence modes byte
    // requests Repeat (0b11_11_11_00 = 0xFC) on block 0. Even though `dec` just decoded
    // predefined frames (and kept packed predefined tables cached in scratch), block 0
    // MUST still reject ModeType::Repeat per RFC 8878 §3.1.1.3.2.1.
    let crafted_repeat_block0: &[u8] = &[
        0x28, 0xB5, 0x2F, 0xFD, // Zstd magic
        0x20, // FHD: single-segment, 1-byte FCS
        0x08, // FCS = 8 bytes
        // Block header (last=1, type=Compressed(2), size=7): (7 << 3) | (2 << 1) | 1 = 0x3D
        0x3D, 0x00, 0x00,
        // Literals section: Raw (type=0), size_format=0, regen_size=4 -> (4 << 3) = 0x20
        0x20, b'a', b'b', b'c', b'd',
        // Sequences section: 1 sequence, modes = Repeat/Repeat/Repeat (0xFC)
        0x01, 0xFC, // 1 dummy bitstream byte
        0x01,
    ];
    assert!(
        dec.decompress_into_slice(crafted_repeat_block0, &mut dst, Some(512), true, None)
            .is_err(),
        "Repeat mode on block 0 must be rejected even after cached predefined frames"
    );
    out_vec.clear();
    assert!(
        dec.decompress_into_vec(crafted_repeat_block0, &mut out_vec, Some(512), true, None)
            .is_err(),
        "Repeat mode on block 0 must be rejected in decompress_into_vec"
    );
}
