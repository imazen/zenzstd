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
    let bytes_read = maybe_update_fse_tables(section, source, scratch)?;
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

fn maybe_update_fse_tables(
    section: &SequencesHeader,
    source: &[u8],
    scratch: &mut FSEScratch,
) -> Result<usize, DecodeSequenceError> {
    let modes = section
        .modes
        .ok_or(DecodeSequenceError::MissingCompressionMode)?;

    let mut bytes_read = 0;

    match modes.ll_mode() {
        ModeType::FSECompressed => {
            let bytes = scratch.build_fse_packed_ll(source, LL_MAX_LOG, &LL_CODE_TABLE)?;
            bytes_read += bytes;

            vprintln!("Updating ll table");
            vprintln!("Used bytes: {}", bytes);
            scratch.ll_rle = None;
        }
        ModeType::RLE => {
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
            let bytes = scratch.build_fse_packed_of(of_source, OF_MAX_LOG)?;
            vprintln!("Updating of table");
            vprintln!("Used bytes: {}", bytes);
            bytes_read += bytes;
            scratch.of_rle = None;
        }
        ModeType::RLE => {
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
            vprintln!("Use predefined of table");
            scratch.build_predefined_of_seq(OF_DEFAULT_ACC_LOG, &OFFSET_DEFAULT_DISTRIBUTION)?;
            scratch.of_rle = None;
        }
        ModeType::Repeat => {
            vprintln!("Repeat of table");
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
            let bytes = scratch.build_fse_packed_ml(ml_source, ML_MAX_LOG, &ML_CODE_TABLE)?;
            bytes_read += bytes;
            vprintln!("Updating ml table");
            vprintln!("Used bytes: {}", bytes);
            scratch.ml_rle = None;
        }
        ModeType::RLE => {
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_and_execute_sequences_to_slice(
    section: &SequencesHeader,
    seq_src: &[u8],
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
    let bytes_read = maybe_update_fse_tables(section, seq_src, fse)?;
    let bit_stream = &seq_src[bytes_read..];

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
    let n = n as u32;
    let val = *w & ((1u64 << n) - 1);
    *w >>= n;
    val
}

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

/// Fast safe wild-copy for small overlapping offsets `1..=15` when `pos + ml <= out.len() - 32`.
#[inline(always)]
fn copy_match_small_offset_wild(
    out: &mut [u8],
    src: usize,
    pos: usize,
    actual_off: usize,
    ml: usize,
) {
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
#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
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

/// Single-pass fused sequence decode + wild-copy execution for direct-to-slice
/// frames (`window_base == 0`, entire block within `window_size`).
///
/// Fusing FSE bitstream decoding and literal/match execution lets an out-of-order
/// CPU overlap the next sequence's FSE table loads & bit extraction with the
/// current sequence's 16-byte literal/match copies, eliminating the intermediate
/// batch store/reload round-trip.
///
/// Returns `(executed_count, pending)` where `pending` is `Some(seq)` if a
/// sequence was already decoded from the bitstream before hitting a boundary,
/// dictionary reference, or error (which the caller immediately finishes via
/// `execute_batch_exact`).
#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn fused_decode_execute_direct_in_window(
    tabs: &PackedSeqTables,
    src_rem_io: &mut &[u8],
    bits_consumed_io: &mut u8,
    ll_st_io: &mut usize,
    ml_st_io: &mut usize,
    of_st_io: &mut usize,
    max_seqs: usize,
    literals_buf: &[u8],
    literals_len: usize,
    lit_pos_io: &mut usize,
    out: &mut [u8],
    pos_io: &mut usize,
    off1_io: &mut u32,
    off2_io: &mut u32,
    off3_io: &mut u32,
) -> (usize, Option<DecodedSeq>) {
    if out.len() < 48 || literals_buf.len() < 16 || literals_len < 16 {
        return (0, None);
    }
    let safe_out_end = out.len() - 48;
    let safe16 = out.len() - 16;
    let lit_safe_end = (literals_len - 16).min(literals_buf.len() - 16);

    let mut src_rem = *src_rem_io;
    let mut bits_consumed = *bits_consumed_io as usize;
    let mut ll_st = *ll_st_io;
    let mut ml_st = *ml_st_io;
    let mut of_st = *of_st_io;
    let mut p = *pos_io;
    let mut lp = *lit_pos_io;
    let mut o1 = *off1_io;
    let mut o23: u64 = (*off2_io as u64) | ((*off3_io as u64) << 32);

    let mut rem = max_seqs;
    let mut pending: Option<DecodedSeq> = None;

    while rem > 0 && src_rem.len() >= 24 && p <= safe_out_end && lp <= lit_safe_end {
        // --- 1. Decode next sequence from reversed FSE bitstream ---
        let adv = (bits_consumed >> 3) & 7;
        src_rem = &src_rem[..src_rem.len() - adv];
        bits_consumed &= 7;
        let container = load_tail_u64(src_rem);

        let ll_e = tabs.ll[ll_st & 511];
        let ml_e = tabs.ml[ml_st & 511];
        let of_e = tabs.of[of_st & 255];

        let sum_e = ll_e.wrapping_add(ml_e).wrapping_add(of_e);
        let extra_sum = sum_e as u8;
        let state_sum = (sum_e >> 8) as u8;
        let total = (extra_sum + state_sum) as usize;

        let (ll_u32, ml_u32, raw_of);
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
            ll_u32 = (ll_e >> 32) as u32 + ll_add as u32;
            ml_u32 = (ml_e >> 32) as u32 + ml_add as u32;
            raw_of = (of_e >> 32) as u32 + obits as u32;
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
            ll_u32 = c_ll;
            ml_u32 = c_ml;
            raw_of = c_of;
            ll_st = c_ll_st;
            ml_st = c_ml_st;
            of_st = c_of_st;
        }

        let ll = ll_u32 as usize;
        let ml = ml_u32 as usize;

        // --- 2. Execute literal copy (both arms guarantee `p_after <= out.len() - 32`) ---
        let p_after = if ll <= 16 {
            let lit16: [u8; 16] = literals_buf[lp..lp + 16].try_into().unwrap();
            out[p..p + 16].copy_from_slice(&lit16);
            p + ll
        } else {
            let p_end = p + ll;
            let lp_end = lp + ll;
            if p_end > safe_out_end || lp_end > lit_safe_end {
                pending = Some(DecodedSeq {
                    ll: ll_u32,
                    ml: ml_u32,
                    of: raw_of,
                });
                break;
            }
            let mut d = p;
            let mut s = lp;
            while d < p_end && d <= safe16 && s <= lit_safe_end {
                let tmp: [u8; 16] = literals_buf[s..s + 16].try_into().unwrap();
                out[d..d + 16].copy_from_slice(&tmp);
                d += 16;
                s += 16;
            }
            p_end
        };

        // --- 3. Explicit offset fast path (no live `next_o1`/`next_o23` across copy) ---
        if raw_of > 3 {
            let actual_u32 = raw_of - 3;
            let actual_off = actual_u32 as usize;
            let Some(src) = p_after.checked_sub(actual_off) else {
                pending = Some(DecodedSeq {
                    ll: ll_u32,
                    ml: ml_u32,
                    of: raw_of,
                });
                break;
            };
            if actual_off >= 16 {
                if ml <= 16 {
                    let m16: [u8; 16] = out[src..src + 16].try_into().unwrap();
                    out[p_after..p_after + 16].copy_from_slice(&m16);
                    lp += ll;
                    o23 = (o1 as u64) | (o23 << 32);
                    o1 = actual_u32;
                    p = p_after + ml;
                    rem -= 1;
                    continue;
                }
                if ml <= 32 {
                    let m0: [u8; 16] = out[src..src + 16].try_into().unwrap();
                    out[p_after..p_after + 16].copy_from_slice(&m0);
                    let m1: [u8; 16] = out[src + 16..src + 32].try_into().unwrap();
                    out[p_after + 16..p_after + 32].copy_from_slice(&m1);
                    lp += ll;
                    o23 = (o1 as u64) | (o23 << 32);
                    o1 = actual_u32;
                    p = p_after + ml;
                    rem -= 1;
                    continue;
                }
                let end = p_after + ml;
                if end > safe16 {
                    pending = Some(DecodedSeq {
                        ll: ll_u32,
                        ml: ml_u32,
                        of: raw_of,
                    });
                    break;
                }
                let mut s = src;
                let mut d = p_after;
                while d < end && d <= safe16 && s <= safe16 {
                    let tmp: [u8; 16] = out[s..s + 16].try_into().unwrap();
                    out[d..d + 16].copy_from_slice(&tmp);
                    s += 16;
                    d += 16;
                }
                lp += ll;
                o23 = (o1 as u64) | (o23 << 32);
                o1 = actual_u32;
                p = end;
                rem -= 1;
                continue;
            }
            let end = p_after + ml;
            if end > safe16 {
                pending = Some(DecodedSeq {
                    ll: ll_u32,
                    ml: ml_u32,
                    of: raw_of,
                });
                break;
            }
            copy_match_small_offset_wild(out, src, p_after, actual_off, ml);
            lp += ll;
            o23 = (o1 as u64) | (o23 << 32);
            o1 = actual_u32;
            p = end;
            rem -= 1;
            continue;
        }

        // --- 4. Repcode path (`raw_of in 1..=3`), `rep1` inlined ---
        let (actual_off, next_o1, next_o23) = if raw_of == 1 && ll_u32 != 0 {
            (o1 as usize, o1, o23)
        } else {
            let mut no1 = o1;
            let mut no2 = o23 as u32;
            let mut no3 = (o23 >> 32) as u32;
            let actual_u32 = resolve_offset_rep(raw_of, ll_u32, &mut no1, &mut no2, &mut no3);
            if actual_u32 == 0 {
                pending = Some(DecodedSeq {
                    ll: ll_u32,
                    ml: ml_u32,
                    of: raw_of,
                });
                break;
            }
            (
                actual_u32 as usize,
                no1,
                (no2 as u64) | ((no3 as u64) << 32),
            )
        };

        let Some(src) = p_after.checked_sub(actual_off) else {
            pending = Some(DecodedSeq {
                ll: ll_u32,
                ml: ml_u32,
                of: raw_of,
            });
            break;
        };

        if actual_off >= 16 && ml <= 16 {
            let m16: [u8; 16] = out[src..src + 16].try_into().unwrap();
            out[p_after..p_after + 16].copy_from_slice(&m16);
            p = p_after + ml;
        } else if actual_off >= 16 && ml <= 32 {
            let m0: [u8; 16] = out[src..src + 16].try_into().unwrap();
            out[p_after..p_after + 16].copy_from_slice(&m0);
            let m1: [u8; 16] = out[src + 16..src + 32].try_into().unwrap();
            out[p_after + 16..p_after + 32].copy_from_slice(&m1);
            p = p_after + ml;
        } else {
            let end = p_after + ml;
            if end > safe16 {
                pending = Some(DecodedSeq {
                    ll: ll_u32,
                    ml: ml_u32,
                    of: raw_of,
                });
                break;
            }
            if actual_off >= 16 {
                let mut s = src;
                let mut d = p_after;
                while d < end && d <= safe16 && s <= safe16 {
                    let tmp: [u8; 16] = out[s..s + 16].try_into().unwrap();
                    out[d..d + 16].copy_from_slice(&tmp);
                    s += 16;
                    d += 16;
                }
            } else {
                copy_match_small_offset_wild(out, src, p_after, actual_off, ml);
            }
            p = end;
        }

        lp += ll;
        o1 = next_o1;
        o23 = next_o23;
        rem -= 1;
    }

    *src_rem_io = src_rem;
    *bits_consumed_io = bits_consumed as u8;
    *ll_st_io = ll_st;
    *ml_st_io = ml_st;
    *of_st_io = of_st;
    *pos_io = p;
    *lit_pos_io = lp;
    *off1_io = o1;
    *off2_io = o23 as u32;
    *off3_io = (o23 >> 32) as u32;
    (max_seqs - rem, pending)
}

/// Stage 2a (specialized for direct-to-slice within-window batches: `window_base == 0`,
/// `above_window == false`): packs `(off2, off3)` into a single `u64`, uses pointer-style
/// slice iteration, and unifies literal + match execution (including inlined `rep1`) so
/// every hot path stays in GP registers without stack spills.
#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
fn execute_batch_fast_direct_in_window(
    batch: &[DecodedSeq],
    literals_buf: &[u8],
    lit_pos: &mut usize,
    out: &mut [u8],
    pos: &mut usize,
    off1: &mut u32,
    off2: &mut u32,
    off3: &mut u32,
) -> Result<(), usize> {
    if out.len() < 48 || literals_buf.len() < 16 {
        return Err(0);
    }
    let mut p = *pos;
    let mut lp = *lit_pos;
    let mut o1 = *off1;
    let mut o23: u64 = (*off2 as u64) | ((*off3 as u64) << 32);
    let safe_out_end = out.len() - 48;
    let lit_safe_end = literals_buf.len() - 16;
    let batch_len = batch.len();
    let mut it = batch.iter();

    while let Some(&seq) = it.next() {
        let ll = seq.ll as usize;
        let ml = seq.ml as usize;
        let raw_of = seq.of;

        if p > safe_out_end || lp > lit_safe_end {
            *pos = p;
            *lit_pos = lp;
            *off1 = o1;
            *off2 = o23 as u32;
            *off3 = (o23 >> 32) as u32;
            return Err(batch_len - 1 - it.len());
        }

        // 1. Copy literals into `out[p..p + ll]`. Both branches guarantee `p_after <= out.len() - 32`.
        let p_after = if ll <= 16 {
            let lit16: [u8; 16] = literals_buf[lp..lp + 16].try_into().unwrap();
            out[p..p + 16].copy_from_slice(&lit16);
            p + ll
        } else {
            let p_end = p + ll;
            let lp_end = lp + ll;
            if p_end > safe_out_end || lp_end > lit_safe_end {
                *pos = p;
                *lit_pos = lp;
                *off1 = o1;
                *off2 = o23 as u32;
                *off3 = (o23 >> 32) as u32;
                return Err(batch_len - 1 - it.len());
            }
            let safe16 = out.len() - 16;
            let mut d = p;
            let mut s = lp;
            while d < p_end && d <= safe16 && s <= lit_safe_end {
                let tmp: [u8; 16] = literals_buf[s..s + 16].try_into().unwrap();
                out[d..d + 16].copy_from_slice(&tmp);
                d += 16;
                s += 16;
            }
            p_end
        };
        lp += ll;

        // 2. Fast path for explicit offsets (> 3): keeps only `o1`/`o23` live (no
        // `next_o1`/`next_o23` temporaries) so `ml` and `actual_off` stay in GP registers.
        if raw_of > 3 {
            let actual_u32 = raw_of - 3;
            let actual_off = actual_u32 as usize;
            let Some(src) = p_after.checked_sub(actual_off) else {
                *pos = p;
                *lit_pos = lp - ll;
                *off1 = o1;
                *off2 = o23 as u32;
                *off3 = (o23 >> 32) as u32;
                return Err(batch_len - 1 - it.len());
            };
            if actual_off >= 16 {
                if ml <= 16 {
                    let m16: [u8; 16] = out[src..src + 16].try_into().unwrap();
                    out[p_after..p_after + 16].copy_from_slice(&m16);
                    o23 = (o1 as u64) | (o23 << 32);
                    o1 = actual_u32;
                    p = p_after + ml;
                    continue;
                }
                if ml <= 32 {
                    let m0: [u8; 16] = out[src..src + 16].try_into().unwrap();
                    out[p_after..p_after + 16].copy_from_slice(&m0);
                    let m1: [u8; 16] = out[src + 16..src + 32].try_into().unwrap();
                    out[p_after + 16..p_after + 32].copy_from_slice(&m1);
                    o23 = (o1 as u64) | (o23 << 32);
                    o1 = actual_u32;
                    p = p_after + ml;
                    continue;
                }
                let end = p_after + ml;
                let safe16 = out.len() - 16;
                if end > safe16 {
                    *pos = p;
                    *lit_pos = lp - ll;
                    *off1 = o1;
                    *off2 = o23 as u32;
                    *off3 = (o23 >> 32) as u32;
                    return Err(batch_len - 1 - it.len());
                }
                let mut s = src;
                let mut d = p_after;
                while d < end && d <= safe16 && s <= safe16 {
                    let tmp: [u8; 16] = out[s..s + 16].try_into().unwrap();
                    out[d..d + 16].copy_from_slice(&tmp);
                    s += 16;
                    d += 16;
                }
                o23 = (o1 as u64) | (o23 << 32);
                o1 = actual_u32;
                p = end;
                continue;
            }
            let end = p_after + ml;
            let safe16 = out.len() - 16;
            if end > safe16 {
                *pos = p;
                *lit_pos = lp - ll;
                *off1 = o1;
                *off2 = o23 as u32;
                *off3 = (o23 >> 32) as u32;
                return Err(batch_len - 1 - it.len());
            }
            copy_match_small_offset_wild(out, src, p_after, actual_off, ml);
            o23 = (o1 as u64) | (o23 << 32);
            o1 = actual_u32;
            p = end;
            continue;
        }

        // 3. Repcode path (`raw_of in 1..=3`), with `rep1` (`raw_of == 1 && ll > 0`) inlined.
        let (actual_off, next_o1, next_o23) = if raw_of == 1 && seq.ll != 0 {
            (o1 as usize, o1, o23)
        } else {
            let mut no1 = o1;
            let mut no2 = o23 as u32;
            let mut no3 = (o23 >> 32) as u32;
            let actual_u32 = resolve_offset_rep(raw_of, seq.ll, &mut no1, &mut no2, &mut no3);
            if actual_u32 == 0 {
                *pos = p;
                *lit_pos = lp - ll;
                *off1 = o1;
                *off2 = o23 as u32;
                *off3 = (o23 >> 32) as u32;
                return Err(batch_len - 1 - it.len());
            }
            (
                actual_u32 as usize,
                no1,
                (no2 as u64) | ((no3 as u64) << 32),
            )
        };

        let Some(src) = p_after.checked_sub(actual_off) else {
            *pos = p;
            *lit_pos = lp - ll;
            *off1 = o1;
            *off2 = o23 as u32;
            *off3 = (o23 >> 32) as u32;
            return Err(batch_len - 1 - it.len());
        };
        if actual_off >= 16 && ml <= 16 {
            let m16: [u8; 16] = out[src..src + 16].try_into().unwrap();
            out[p_after..p_after + 16].copy_from_slice(&m16);
            o1 = next_o1;
            o23 = next_o23;
            p = p_after + ml;
            continue;
        }
        if actual_off >= 16 && ml <= 32 {
            let m0: [u8; 16] = out[src..src + 16].try_into().unwrap();
            out[p_after..p_after + 16].copy_from_slice(&m0);
            let m1: [u8; 16] = out[src + 16..src + 32].try_into().unwrap();
            out[p_after + 16..p_after + 32].copy_from_slice(&m1);
            o1 = next_o1;
            o23 = next_o23;
            p = p_after + ml;
            continue;
        }
        let end = p_after + ml;
        let safe16 = out.len() - 16;
        if end > safe16 {
            *pos = p;
            *lit_pos = lp - ll;
            *off1 = o1;
            *off2 = o23 as u32;
            *off3 = (o23 >> 32) as u32;
            return Err(batch_len - 1 - it.len());
        }
        if actual_off >= 16 {
            let mut s = src;
            let mut d = p_after;
            while d < end && d <= safe16 && s <= safe16 {
                let tmp: [u8; 16] = out[s..s + 16].try_into().unwrap();
                out[d..d + 16].copy_from_slice(&tmp);
                s += 16;
                d += 16;
            }
        } else {
            copy_match_small_offset_wild(out, src, p_after, actual_off, ml);
        }
        o1 = next_o1;
        o23 = next_o23;
        p = end;
    }

    *pos = p;
    *lit_pos = lp;
    *off1 = o1;
    *off2 = o23 as u32;
    *off3 = (o23 >> 32) as u32;
    Ok(())
}

/// Stage 2b (general fast executor for streaming `window_base > 0` or `above_window == true`).
#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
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

/// Two-stage L1-batched (128 sequences per batch) decoder + executor writing
/// directly into `out`. Stage 1 (`decode_seq_batch_fast`) and Stage 2
/// (`execute_batch_fast_inner`) are isolated `#[autoversion]` functions so each
/// inner loop owns all x86-64 GP registers without spilling.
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

    fse.ensure_seq_batch();
    let of_all_valid = fse.of_all_valid;
    let ml_all_nonzero = fse.ml_all_nonzero;
    let tabs: &PackedSeqTables = fse
        .packed
        .as_deref()
        .expect("packed sequence tables initialized by maybe_update_fse_tables");
    let batch: &mut [DecodedSeq] = &mut fse.seq_batch[..SEQ_BATCH_SIZE];
    let ll_tab = &tabs.ll;
    let ml_tab = &tabs.ml;
    let of_tab = &tabs.of;

    let num_sequences = section.num_sequences as usize;
    let last_idx = num_sequences - 1;

    let mut pos = *out_pos;
    let base_total_out = *total_out - pos as u64;
    let mut lit_pos = 0usize;
    let mut off1 = offset_hist[0];
    let mut off2 = offset_hist[1];
    let mut off3 = offset_hist[2];

    let mut seq_idx = 0usize;

    let (mut br, mut ll_state, mut of_state, mut ml_state) =
        if bit_stream.len() >= 24 && of_all_valid && ml_all_nonzero {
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

            let eff_out_limit = block_limit.min(out.len());
            let whole_block_in_window =
                window_base == 0 && (base_total_out + eff_out_limit as u64) <= window_size as u64;

            if whole_block_in_window && eff_out_limit >= 48 && literals_len >= 16 {
                while seq_idx < last_idx
                    && src_rem.len() >= 24
                    && pos + 48 <= eff_out_limit
                    && lit_pos + 16 <= literals_len
                {
                    let (done, pending) = fused_decode_execute_direct_in_window(
                        tabs,
                        &mut src_rem,
                        &mut bits_consumed,
                        &mut ll_st,
                        &mut ml_st,
                        &mut of_st,
                        last_idx - seq_idx,
                        literals_buf,
                        literals_len,
                        &mut lit_pos,
                        &mut out[..eff_out_limit],
                        &mut pos,
                        &mut off1,
                        &mut off2,
                        &mut off3,
                    );
                    seq_idx += done;
                    let Some(seq) = pending else {
                        break;
                    };
                    if let Err(e) = execute_batch_exact(
                        core::slice::from_ref(&seq),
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
                    ) {
                        *out_pos = pos;
                        *total_out = base_total_out + pos as u64;
                        offset_hist[0] = off1;
                        offset_hist[1] = off2;
                        offset_hist[2] = off3;
                        return Err(e);
                    }
                    seq_idx += 1;
                }
            }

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
                    let fast_res = if window_base == 0 && below_window {
                        execute_batch_fast_direct_in_window(
                            &batch[..count],
                            literals_buf,
                            &mut lit_pos,
                            out,
                            &mut pos,
                            &mut off1,
                            &mut off2,
                            &mut off3,
                        )
                    } else {
                        execute_batch_fast_inner(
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
                        )
                    };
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

    // Tail sequences (remaining <= ~10 sequences plus the final sequence).
    let literals_exact = &literals_buf[..literals_len];
    while seq_idx < num_sequences {
        let of_e = of_tab[of_state & 255];
        let ml_e = ml_tab[ml_state & 511];
        let ll_e = ll_tab[ll_state & 511];

        let of_extra = of_e as u8;
        if !of_all_valid && of_extra > MAX_OFFSET_CODE {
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

        let seq = DecodedSeq {
            ll: (ll_e >> 32) as u32 + ll_add as u32,
            ml: (ml_e >> 32) as u32 + ml_add as u32,
            of: (of_e >> 32) as u32 + obits as u32,
        };
        if let Err(e) = execute_batch_exact(
            core::slice::from_ref(&seq),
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
        seq_idx += 1;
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

        let (obits, ml_add, ll_add);
        if seq_idx + 1 < num_sequences {
            let total = of_code + ml_extra_bits + ll_extra_bits + ll_nbits + ml_nbits + of_nbits;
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
    let block_limit = buffer.buffer.pos + crate::common::MAX_BLOCK_SIZE as usize;

    decode_and_execute_sequences_to_slice(
        section,
        seq_src,
        fse,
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
