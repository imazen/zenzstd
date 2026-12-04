//! Structures that wrap around various decoders to make decoding easier.

use super::super::blocks::sequence_section::Sequence;
use super::decode_buffer::DecodeBuffer;
use crate::decoding::dictionary::Dictionary;
use crate::fse::{FSETable, SeqEntry};
use crate::huff0::HuffmanTable;
use alloc::boxed::Box;
use alloc::vec::Vec;

/// Pack a sequence FSE entry into a single `u64` so the hot decoder loads all four
/// fields with one `movq` and computes `extra_sum`/`state_sum` via SWAR addition:
/// - bits  0..8 : `extra_bits` (`ll <= 16`, `ml <= 16`, `of <= 31`; sum <= 63, never carries)
/// - bits  8..16: `state_bits` (`ll <= 9`, `ml <= 9`, `of <= 8`; sum <= 26, never carries)
/// - bits 16..32: `next_state` (`0..=511`)
/// - bits 32..64: `base_value` (`u32`)
#[inline(always)]
pub(crate) const fn pack_seq_entry(
    base_value: u32,
    next_state: u16,
    extra_bits: u8,
    state_bits: u8,
) -> u64 {
    (extra_bits as u64)
        | ((state_bits as u64) << 8)
        | ((next_state as u64) << 16)
        | ((base_value as u64) << 32)
}

/// Decoded sequence tuple stored in `FSEScratch::seq_batch` between
/// Stage 1 (bitstream decode) and Stage 2 (literal + match execution).
#[derive(Copy, Clone, Default)]
pub(crate) struct DecodedSeq {
    pub(crate) ll: u32,
    pub(crate) ml: u32,
    pub(crate) of: u32,
}

pub(crate) const SEQ_BATCH_SIZE: usize = 128;

/// Contiguous storage for all three pre-resolved sequence FSE tables so the
/// hot sequence decoder uses a single base pointer register (`+0`, `+4096`, `+8192`)
/// and loads each entry as a single `u64` instead of four narrow fields.
/// Also holds reusable scratch arrays for `build_packed_table_inner` so building
/// sequence FSE tables never zeroes 1.1 KiB on the stack per table.
#[repr(C)]
#[derive(Clone)]
pub(crate) struct PackedSeqTables {
    pub ll: [u64; 512],
    pub ml: [u64; 512],
    pub of: [u64; 256],
    pub tmp_sym_buf: [u8; 512],
    pub tmp_flat_buf: [u8; 520],
    pub tmp_sym_next: [u16; 64],
}

impl PackedSeqTables {
    #[cold]
    #[inline(never)]
    pub(crate) fn new_boxed() -> Box<Self> {
        let zero = pack_seq_entry(0, 0, 0, 0);
        let zero_of = pack_seq_entry(1, 0, 0, 0);
        Box::new(PackedSeqTables {
            ll: [zero; 512],
            ml: [zero; 512],
            of: [zero_of; 256],
            tmp_sym_buf: [0; 512],
            tmp_flat_buf: [0; 520],
            tmp_sym_next: [0; 64],
        })
    }
}

use crate::blocks::sequence_section::{
    MAX_LITERAL_LENGTH_CODE, MAX_MATCH_LENGTH_CODE, MAX_OFFSET_CODE,
};

/// A block level decoding buffer.
pub struct DecoderScratch {
    /// The decoder used for Huffman blocks.
    pub huf: HuffmanScratch,
    /// The decoder used for FSE blocks.
    pub fse: FSEScratch,

    pub buffer: DecodeBuffer,
    pub offset_hist: [u32; 3],

    pub literals_buffer: Vec<u8>,
    pub sequences: Vec<Sequence>,
    pub block_content_buffer: Vec<u8>,
}

impl DecoderScratch {
    pub fn new(window_size: usize) -> DecoderScratch {
        DecoderScratch {
            huf: HuffmanScratch::new(),
            fse: FSEScratch::new(),
            buffer: DecodeBuffer::new(window_size),
            offset_hist: [1, 4, 8],

            block_content_buffer: Vec::new(),
            literals_buffer: Vec::new(),
            sequences: Vec::new(),
        }
    }

    pub fn reset(&mut self, window_size: usize) {
        self.fse.loaded_dict_uid = 0;
        self.offset_hist = [1, 4, 8];
        self.literals_buffer.clear();
        self.sequences.clear();
        // Don't clear block_content_buffer — it is fully overwritten by
        // read_exact on each block. Keeping its length avoids a memset
        // (resize from 0→128KB) on the first compressed block of each frame.

        self.buffer.reset(window_size);

        self.fse.literal_lengths.reset();
        self.fse.match_lengths.reset();
        self.fse.offsets.reset();
        self.fse.ll_rle = None;
        self.fse.ml_rle = None;
        self.fse.of_rle = None;
        self.fse.packed_ll_ready = false;
        self.fse.packed_ml_ready = false;
        self.fse.packed_of_ready = false;
        self.fse.ll_is_predefined = false;
        self.fse.ml_is_predefined = false;
        self.fse.of_is_predefined = false;

        self.huf.table.reset();
    }

    /// Reset for streaming decode without eagerly reserving `window_size` bytes
    /// in `FlatBuffer` (so a 128 MiB window header under a small `max_output_size`
    /// cap does not trigger a 128 MiB allocation).
    pub(crate) fn reset_lazy(&mut self, window_size: usize) {
        self.fse.loaded_dict_uid = 0;
        self.offset_hist = [1, 4, 8];
        self.literals_buffer.clear();
        self.sequences.clear();
        self.buffer.reset_without_reserve(window_size);
        self.buffer.hash = crate::xxhash64::XxHash64::with_seed(0);

        self.fse.literal_lengths.reset();
        self.fse.match_lengths.reset();
        self.fse.offsets.reset();
        self.fse.ll_rle = None;
        self.fse.ml_rle = None;
        self.fse.of_rle = None;
        self.fse.packed_ll_ready = false;
        self.fse.packed_ml_ready = false;
        self.fse.packed_of_ready = false;
        self.fse.ll_is_predefined = false;
        self.fse.ml_is_predefined = false;
        self.fse.of_is_predefined = false;

        self.huf.table.reset();
    }

    /// Lightweight reset for direct-to-slice `decode_all`: skips reserving
    /// `window_size` bytes in `FlatBuffer` (since output goes straight to the
    /// caller's slice) and preserves warm `literals_buffer` / table allocations.
    pub(crate) fn reset_for_direct(&mut self, window_size: usize) {
        self.fse.loaded_dict_uid = 0;
        self.offset_hist = [1, 4, 8];
        self.sequences.clear();
        self.buffer.reset_without_reserve(window_size);

        self.fse.literal_lengths.accuracy_log = 0;
        self.fse.match_lengths.accuracy_log = 0;
        self.fse.offsets.accuracy_log = 0;
        self.fse.ll_rle = None;
        self.fse.ml_rle = None;
        self.fse.of_rle = None;
        self.fse.packed_ll_ready = false;
        self.fse.packed_ml_ready = false;
        self.fse.packed_of_ready = false;
        self.fse.ll_dirty = true;
        self.fse.ml_dirty = true;
        self.fse.of_dirty = true;

        self.huf.table.reset();
        self.huf.dirty = true;
    }

    pub fn init_from_dict(&mut self, dict: &Dictionary) {
        self.fse.loaded_dict_uid = 0;
        self.fse.reinit_from(&dict.fse);
        self.huf.table.reinit_from(&dict.huf.table);
        self.offset_hist = dict.offset_hist;
        self.buffer.dict_content.clear();
        self.buffer
            .dict_content
            .extend_from_slice(&dict.dict_content);
    }

    /// Prepare scratch state for direct-to-slice decode, reusing pre-loaded
    /// dictionary Huffman/FSE tables with zero copies whenever the previous
    /// frame used the same dictionary and left them untouched.
    pub(crate) fn prepare_for_direct(&mut self, window_size: usize, dict: Option<&Dictionary>) {
        let Some(dict) = dict else {
            self.reset_for_direct(window_size);
            return;
        };
        self.offset_hist = dict.offset_hist;
        self.buffer.window_size = window_size;
        if self.fse.loaded_dict_uid == dict.fse.dict_uid {
            if self.huf.dirty {
                self.huf.table.reinit_from(&dict.huf.table);
                self.huf.dirty = false;
            }
        } else {
            self.fse.reinit_from(&dict.fse);
            self.huf.table.reinit_from(&dict.huf.table);
            self.fse.loaded_dict_uid = dict.fse.dict_uid;
            self.huf.dirty = false;
            self.fse.ll_dirty = false;
            self.fse.ml_dirty = false;
            self.fse.of_dirty = false;
        }
    }
}

#[derive(Clone)]
pub struct HuffmanScratch {
    pub table: HuffmanTable,
    pub(crate) weight_fse: [u32; 64],
    pub(crate) sorted_syms: [u8; 256],
    pub(crate) dirty: bool,
}

impl HuffmanScratch {
    pub fn new() -> HuffmanScratch {
        HuffmanScratch {
            table: HuffmanTable::new(),
            weight_fse: [0; 64],
            sorted_syms: [0; 256],
            dirty: true,
        }
    }
}

impl Default for HuffmanScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone)]
pub struct FSEScratch {
    pub offsets: FSETable,
    pub of_rle: Option<u8>,
    pub literal_lengths: FSETable,
    pub ll_rle: Option<u8>,
    pub match_lengths: FSETable,
    pub ml_rle: Option<u8>,

    /// Pre-resolved sequence tables: combine FSE state transition info
    /// with the LL/ML/OF code table lookups into a single entry.
    /// Built by `rebuild_seq_tables()` after any FSE table update.
    pub seq_ll: Vec<SeqEntry>,
    pub seq_ml: Vec<SeqEntry>,
    pub seq_of: Vec<SeqEntry>,

    /// Contiguous packed copy of `(ll, ml, of)` sequence tables for single-register
    /// addressing in the hot sequence decoder. Lazily allocated once per decoder.
    pub(crate) packed: Option<Box<PackedSeqTables>>,
    /// Reusable batch buffer for Stage 1 -> Stage 2 sequence decode/execute
    /// (avoids zeroing 1.5 KiB on the stack on every compressed block).
    pub(crate) seq_batch: Vec<DecodedSeq>,
    pub(crate) packed_ll_ready: bool,
    pub(crate) packed_ml_ready: bool,
    pub(crate) packed_of_ready: bool,
    /// Monotonic identity token assigned on creation so `DecoderScratch` can
    /// detect when a dictionary's tables are already loaded without re-copying.
    pub(crate) dict_uid: u64,
    /// `Dictionary::fse.dict_uid` whose entropy tables are currently loaded in
    /// `DecoderScratch`'s `huf`/`fse` (`0` when no dictionary tables are cached).
    pub(crate) loaded_dict_uid: u64,
    /// Per-table dirty flags tracking whether a block modified each table
    /// since the last dictionary load (reset lazily only if a subsequent
    /// block actually selects `ModeType::Repeat` on the first block of a frame).
    pub(crate) ll_dirty: bool,
    pub(crate) ml_dirty: bool,
    pub(crate) of_dirty: bool,
    /// True when the active table already holds the predefined distribution
    /// (lets consecutive `Predefined` frames skip re-copying the table).
    pub(crate) ll_is_predefined: bool,
    pub(crate) ml_is_predefined: bool,
    pub(crate) of_is_predefined: bool,
    /// Cached check: every active entry in `packed.of` has `extra_bits <= MAX_OFFSET_CODE`.
    pub(crate) of_all_valid: bool,
    /// Cached check: every active entry in `packed.ml` has `base_value >= 3`.
    pub(crate) ml_all_nonzero: bool,

    /// Cached predefined decode tables. Built once on first use, then
    /// `restore_from_prebuilt` copies the decode array instead of recomputing.
    predefined_ll: Option<PredefinedCache>,
    predefined_ml: Option<PredefinedCache>,
    predefined_of: Option<PredefinedCache>,
}

/// Cached prebuilt FSE decode + pre-resolved packed arrays for a predefined distribution.
#[derive(Clone)]
struct PredefinedCache {
    accuracy_log: u8,
    decode: Vec<crate::fse::Entry>,
    packed: Vec<u64>,
    #[cfg(feature = "fuzz_exports")]
    seq: Vec<SeqEntry>,
}

fn next_fse_uid() -> u64 {
    #[cfg(target_has_atomic = "64")]
    {
        use core::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
    #[cfg(not(target_has_atomic = "64"))]
    {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed) as u64
    }
}

impl FSEScratch {
    pub fn new() -> FSEScratch {
        FSEScratch {
            offsets: FSETable::new(MAX_OFFSET_CODE),
            of_rle: None,
            literal_lengths: FSETable::new(MAX_LITERAL_LENGTH_CODE),
            ll_rle: None,
            match_lengths: FSETable::new(MAX_MATCH_LENGTH_CODE),
            ml_rle: None,
            seq_ll: Vec::new(),
            seq_ml: Vec::new(),
            seq_of: Vec::new(),
            packed: None,
            seq_batch: Vec::new(),
            packed_ll_ready: false,
            packed_ml_ready: false,
            packed_of_ready: false,
            dict_uid: next_fse_uid(),
            loaded_dict_uid: 0,
            ll_dirty: true,
            ml_dirty: true,
            of_dirty: true,
            ll_is_predefined: false,
            ml_is_predefined: false,
            of_is_predefined: false,
            of_all_valid: false,
            ml_all_nonzero: false,
            predefined_ll: None,
            predefined_ml: None,
            predefined_of: None,
        }
    }

    /// Ensure `seq_batch` is allocated to `SEQ_BATCH_SIZE` once (never zeroed again).
    #[inline(always)]
    pub(crate) fn ensure_seq_batch(&mut self) {
        if self.seq_batch.len() < SEQ_BATCH_SIZE {
            self.seq_batch.resize(SEQ_BATCH_SIZE, DecodedSeq::default());
        }
    }

    /// Lazily materialize `decode: Vec<Entry>` on all active FSE tables when an
    /// RLE block or legacy decoder needs `FSEDecoder`.
    pub(crate) fn ensure_decodes_built(
        &mut self,
    ) -> Result<(), crate::decoding::errors::FSETableError> {
        self.literal_lengths.ensure_decode_built()?;
        self.match_lengths.ensure_decode_built()?;
        self.offsets.ensure_decode_built()?;
        Ok(())
    }

    /// Single-pass FSECompressed table decode directly into `packed.ll`.
    #[inline(always)]
    pub(crate) fn build_fse_packed_ll(
        &mut self,
        source: &[u8],
        max_log: u8,
        sym_base: &[u64; 64],
        #[cfg_attr(not(feature = "fuzz_exports"), allow(unused_variables))] code_table: &[(
            u32,
            u8,
        )],
        #[cfg(all(feature = "simd", target_arch = "x86_64"))] tok: Option<archmage::X64V3Token>,
    ) -> Result<usize, crate::decoding::errors::FSETableError> {
        let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let bytes = match tok {
            Some(t) => self.literal_lengths.build_packed_decoder_v3(
                t,
                source,
                max_log,
                &mut dst.ll,
                sym_base,
                &mut dst.tmp_sym_buf,
                &mut dst.tmp_flat_buf,
                &mut dst.tmp_sym_next,
            )?,
            None => self.literal_lengths.build_packed_decoder_scalar(
                source,
                max_log,
                &mut dst.ll,
                sym_base,
                &mut dst.tmp_sym_buf,
                &mut dst.tmp_flat_buf,
                &mut dst.tmp_sym_next,
            )?,
        };
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let bytes = self.literal_lengths.build_packed_decoder(
            source,
            max_log,
            &mut dst.ll,
            sym_base,
            &mut dst.tmp_sym_buf,
            &mut dst.tmp_flat_buf,
            &mut dst.tmp_sym_next,
        )?;
        #[cfg(feature = "fuzz_exports")]
        {
            self.literal_lengths.ensure_decode_built()?;
            crate::fse::build_seq_table_into(&mut self.seq_ll, &self.literal_lengths, code_table);
        }
        self.packed_ll_ready = true;
        self.ll_is_predefined = false;
        Ok(bytes)
    }

    /// Single-pass FSECompressed table decode directly into `packed.ml`.
    #[inline(always)]
    pub(crate) fn build_fse_packed_ml(
        &mut self,
        source: &[u8],
        max_log: u8,
        sym_base: &[u64; 64],
        code_table: &[(u32, u8)],
        #[cfg(all(feature = "simd", target_arch = "x86_64"))] tok: Option<archmage::X64V3Token>,
    ) -> Result<usize, crate::decoding::errors::FSETableError> {
        let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let bytes = match tok {
            Some(t) => self.match_lengths.build_packed_decoder_v3(
                t,
                source,
                max_log,
                &mut dst.ml,
                sym_base,
                &mut dst.tmp_sym_buf,
                &mut dst.tmp_flat_buf,
                &mut dst.tmp_sym_next,
            )?,
            None => self.match_lengths.build_packed_decoder_scalar(
                source,
                max_log,
                &mut dst.ml,
                sym_base,
                &mut dst.tmp_sym_buf,
                &mut dst.tmp_flat_buf,
                &mut dst.tmp_sym_next,
            )?,
        };
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let bytes = self.match_lengths.build_packed_decoder(
            source,
            max_log,
            &mut dst.ml,
            sym_base,
            &mut dst.tmp_sym_buf,
            &mut dst.tmp_flat_buf,
            &mut dst.tmp_sym_next,
        )?;
        // Every symbol in 0..=MAX_MATCH_LENGTH_CODE has base_value >= 3 in ML_CODE_TABLE.
        self.ml_all_nonzero = (self.match_lengths.packed_num_syms as usize) <= code_table.len();
        #[cfg(feature = "fuzz_exports")]
        {
            self.match_lengths.ensure_decode_built()?;
            crate::fse::build_seq_table_into(&mut self.seq_ml, &self.match_lengths, code_table);
        }
        self.packed_ml_ready = true;
        self.ml_is_predefined = false;
        Ok(bytes)
    }

    /// Single-pass FSECompressed table decode directly into `packed.of`.
    #[inline(always)]
    pub(crate) fn build_fse_packed_of(
        &mut self,
        source: &[u8],
        max_log: u8,
        sym_base: &[u64; 64],
        #[cfg(all(feature = "simd", target_arch = "x86_64"))] tok: Option<archmage::X64V3Token>,
    ) -> Result<usize, crate::decoding::errors::FSETableError> {
        let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let bytes = match tok {
            Some(t) => self.offsets.build_packed_decoder_v3(
                t,
                source,
                max_log,
                &mut dst.of,
                sym_base,
                &mut dst.tmp_sym_buf,
                &mut dst.tmp_flat_buf,
                &mut dst.tmp_sym_next,
            )?,
            None => self.offsets.build_packed_decoder_scalar(
                source,
                max_log,
                &mut dst.of,
                sym_base,
                &mut dst.tmp_sym_buf,
                &mut dst.tmp_flat_buf,
                &mut dst.tmp_sym_next,
            )?,
        };
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let bytes = self.offsets.build_packed_decoder(
            source,
            max_log,
            &mut dst.of,
            sym_base,
            &mut dst.tmp_sym_buf,
            &mut dst.tmp_flat_buf,
            &mut dst.tmp_sym_next,
        )?;
        // `offsets.max_symbol == MAX_OFFSET_CODE`, validated by `read_probabilities`.
        self.of_all_valid = (self.offsets.packed_num_syms as usize) <= MAX_OFFSET_CODE as usize + 1;
        #[cfg(feature = "fuzz_exports")]
        {
            self.offsets.ensure_decode_built()?;
            crate::fse::build_seq_table_offset_into(&mut self.seq_of, &self.offsets);
        }
        self.packed_of_ready = true;
        self.of_is_predefined = false;
        Ok(bytes)
    }

    #[inline(always)]
    pub(crate) fn ensure_packed(&mut self) -> &mut PackedSeqTables {
        self.packed.get_or_insert_with(PackedSeqTables::new_boxed)
    }

    pub fn reinit_from(&mut self, other: &Self) {
        self.offsets.reinit_from(&other.offsets);
        self.literal_lengths.reinit_from(&other.literal_lengths);
        self.match_lengths.reinit_from(&other.match_lengths);
        self.of_rle = other.of_rle;
        self.ll_rle = other.ll_rle;
        self.ml_rle = other.ml_rle;
        #[cfg(feature = "fuzz_exports")]
        {
            self.seq_ll.clear();
            self.seq_ll.extend_from_slice(&other.seq_ll);
            self.seq_ml.clear();
            self.seq_ml.extend_from_slice(&other.seq_ml);
            self.seq_of.clear();
            self.seq_of.extend_from_slice(&other.seq_of);
        }
        if let Some(ref other_packed) = other.packed {
            let dst = self.ensure_packed();
            let ll_n = other.literal_lengths.decode.len().min(512);
            let ml_n = other.match_lengths.decode.len().min(512);
            let of_n = other.offsets.decode.len().min(256);
            dst.ll[..ll_n].copy_from_slice(&other_packed.ll[..ll_n]);
            dst.ml[..ml_n].copy_from_slice(&other_packed.ml[..ml_n]);
            dst.of[..of_n].copy_from_slice(&other_packed.of[..of_n]);
            self.packed_ll_ready = other.packed_ll_ready;
            self.packed_ml_ready = other.packed_ml_ready;
            self.packed_of_ready = other.packed_of_ready;
            self.of_all_valid = other.of_all_valid;
            self.ml_all_nonzero = other.ml_all_nonzero;
        } else {
            self.packed_ll_ready = false;
            self.packed_ml_ready = false;
            self.packed_of_ready = false;
            self.of_all_valid = false;
            self.ml_all_nonzero = false;
        }
        self.ll_is_predefined = false;
        self.ml_is_predefined = false;
        self.of_is_predefined = false;
        // Don't copy predefined caches — they are decoder-lifetime, not per-frame.
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn reinit_ll_from(&mut self, other: &Self) {
        self.literal_lengths.reinit_from(&other.literal_lengths);
        self.ll_rle = other.ll_rle;
        self.ll_is_predefined = false;
        #[cfg(feature = "fuzz_exports")]
        {
            self.seq_ll.clear();
            self.seq_ll.extend_from_slice(&other.seq_ll);
        }
        if let Some(ref other_packed) = other.packed {
            let dst = self.ensure_packed();
            let ll_n = other.literal_lengths.decode.len().min(512);
            dst.ll[..ll_n].copy_from_slice(&other_packed.ll[..ll_n]);
            self.packed_ll_ready = other.packed_ll_ready;
        } else {
            self.packed_ll_ready = false;
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn reinit_ml_from(&mut self, other: &Self) {
        self.match_lengths.reinit_from(&other.match_lengths);
        self.ml_rle = other.ml_rle;
        self.ml_is_predefined = false;
        #[cfg(feature = "fuzz_exports")]
        {
            self.seq_ml.clear();
            self.seq_ml.extend_from_slice(&other.seq_ml);
        }
        if let Some(ref other_packed) = other.packed {
            let dst = self.ensure_packed();
            let ml_n = other.match_lengths.decode.len().min(512);
            dst.ml[..ml_n].copy_from_slice(&other_packed.ml[..ml_n]);
            self.packed_ml_ready = other.packed_ml_ready;
            self.ml_all_nonzero = other.ml_all_nonzero;
        } else {
            self.packed_ml_ready = false;
            self.ml_all_nonzero = false;
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn reinit_of_from(&mut self, other: &Self) {
        self.offsets.reinit_from(&other.offsets);
        self.of_rle = other.of_rle;
        self.of_is_predefined = false;
        #[cfg(feature = "fuzz_exports")]
        {
            self.seq_of.clear();
            self.seq_of.extend_from_slice(&other.seq_of);
        }
        if let Some(ref other_packed) = other.packed {
            let dst = self.ensure_packed();
            let of_n = other.offsets.decode.len().min(256);
            dst.of[..of_n].copy_from_slice(&other_packed.of[..of_n]);
            self.packed_of_ready = other.packed_of_ready;
            self.of_all_valid = other.of_all_valid;
        } else {
            self.packed_of_ready = false;
            self.of_all_valid = false;
        }
    }

    /// Populate `packed.ll` in-place from `self.literal_lengths`.
    pub(crate) fn update_packed_ll(&mut self, code_table: &[(u32, u8)]) {
        let active = self.literal_lengths.decode.len().min(512);
        let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
        for (slot, entry) in dst.ll[..active]
            .iter_mut()
            .zip(&self.literal_lengths.decode)
        {
            let (base_value, extra_bits) = if (entry.symbol as usize) < code_table.len() {
                code_table[entry.symbol as usize]
            } else {
                (0, 0)
            };
            *slot = pack_seq_entry(
                base_value,
                entry.base_line as u16,
                extra_bits,
                entry.num_bits,
            );
        }
        #[cfg(feature = "fuzz_exports")]
        crate::fse::build_seq_table_into(&mut self.seq_ll, &self.literal_lengths, code_table);
        self.packed_ll_ready = true;
    }

    /// Populate `packed.ml` in-place from `self.match_lengths`.
    pub(crate) fn update_packed_ml(&mut self, code_table: &[(u32, u8)]) {
        let active = self.match_lengths.decode.len().min(512);
        let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
        let mut all_nonzero = true;
        for (slot, entry) in dst.ml[..active].iter_mut().zip(&self.match_lengths.decode) {
            let (base_value, extra_bits) = if (entry.symbol as usize) < code_table.len() {
                code_table[entry.symbol as usize]
            } else {
                all_nonzero = false;
                (0, 0)
            };
            if base_value < 3 {
                all_nonzero = false;
            }
            *slot = pack_seq_entry(
                base_value,
                entry.base_line as u16,
                extra_bits,
                entry.num_bits,
            );
        }
        #[cfg(feature = "fuzz_exports")]
        crate::fse::build_seq_table_into(&mut self.seq_ml, &self.match_lengths, code_table);
        self.ml_all_nonzero = all_nonzero;
        self.packed_ml_ready = true;
    }

    /// Populate `packed.of` in-place from `self.offsets`.
    pub(crate) fn update_packed_of(&mut self) {
        let active = self.offsets.decode.len().min(256);
        let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
        let mut max_eb = 0u8;
        for (slot, entry) in dst.of[..active].iter_mut().zip(&self.offsets.decode) {
            let code = entry.symbol;
            max_eb = max_eb.max(code);
            *slot = pack_seq_entry(
                1u32.wrapping_shl(u32::from(code)),
                entry.base_line as u16,
                code,
                entry.num_bits,
            );
        }
        #[cfg(feature = "fuzz_exports")]
        crate::fse::build_seq_table_offset_into(&mut self.seq_of, &self.offsets);
        self.of_all_valid = max_eb <= MAX_OFFSET_CODE;
        self.packed_of_ready = true;
    }

    /// Build the predefined literal-lengths table, using a cached decode array
    /// if available. Returns `Ok(())` on success.
    pub fn build_predefined_ll(
        &mut self,
        acc_log: u8,
        probs: &[i32],
    ) -> Result<(), crate::decoding::errors::FSETableError> {
        self.packed_ll_ready = false;
        self.ll_is_predefined = false;
        if let Some(ref cache) = self.predefined_ll {
            self.literal_lengths
                .restore_from_prebuilt(cache.accuracy_log, &cache.decode);
            return Ok(());
        }
        self.literal_lengths
            .build_from_probabilities(acc_log, probs)?;
        self.predefined_ll = Some(PredefinedCache {
            accuracy_log: self.literal_lengths.accuracy_log,
            decode: self.literal_lengths.decode.clone(),
            packed: Vec::new(),
            #[cfg(feature = "fuzz_exports")]
            seq: Vec::new(),
        });
        Ok(())
    }

    /// Build predefined literal-lengths table AND restore cached pre-resolved `packed.ll`.
    pub(crate) fn build_predefined_ll_seq(
        &mut self,
        acc_log: u8,
        probs: &[i32],
        code_table: &[(u32, u8)],
    ) -> Result<(), crate::decoding::errors::FSETableError> {
        if self.ll_is_predefined {
            self.literal_lengths.accuracy_log = acc_log;
            self.packed_ll_ready = true;
            return Ok(());
        }
        if let Some(ref cache) = self.predefined_ll {
            if !cache.packed.is_empty() {
                self.literal_lengths
                    .restore_from_prebuilt(cache.accuracy_log, &cache.decode);
                let active = cache.packed.len();
                let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
                dst.ll[..active].copy_from_slice(&cache.packed);
                #[cfg(feature = "fuzz_exports")]
                {
                    if self.seq_ll.len() < 512 {
                        self.seq_ll.resize(512, cache.seq[0]);
                    }
                    self.seq_ll[..active].copy_from_slice(&cache.seq);
                }
                self.packed_ll_ready = true;
                self.ll_is_predefined = true;
                return Ok(());
            }
        }
        self.literal_lengths
            .build_from_probabilities(acc_log, probs)?;
        self.update_packed_ll(code_table);
        let active = self.literal_lengths.decode.len().min(512);
        let packed = self.packed.as_ref().unwrap().ll[..active].to_vec();
        self.predefined_ll = Some(PredefinedCache {
            accuracy_log: self.literal_lengths.accuracy_log,
            decode: self.literal_lengths.decode.clone(),
            packed,
            #[cfg(feature = "fuzz_exports")]
            seq: self.seq_ll[..active].to_vec(),
        });
        self.ll_is_predefined = true;
        Ok(())
    }

    /// Build the predefined match-lengths table, using a cached decode array
    /// if available. Returns `Ok(())` on success.
    pub fn build_predefined_ml(
        &mut self,
        acc_log: u8,
        probs: &[i32],
    ) -> Result<(), crate::decoding::errors::FSETableError> {
        self.packed_ml_ready = false;
        self.ml_is_predefined = false;
        if let Some(ref cache) = self.predefined_ml {
            self.match_lengths
                .restore_from_prebuilt(cache.accuracy_log, &cache.decode);
            return Ok(());
        }
        self.match_lengths
            .build_from_probabilities(acc_log, probs)?;
        self.predefined_ml = Some(PredefinedCache {
            accuracy_log: self.match_lengths.accuracy_log,
            decode: self.match_lengths.decode.clone(),
            packed: Vec::new(),
            #[cfg(feature = "fuzz_exports")]
            seq: Vec::new(),
        });
        Ok(())
    }

    /// Build predefined match-lengths table AND restore cached pre-resolved `packed.ml`.
    pub(crate) fn build_predefined_ml_seq(
        &mut self,
        acc_log: u8,
        probs: &[i32],
        code_table: &[(u32, u8)],
    ) -> Result<(), crate::decoding::errors::FSETableError> {
        if self.ml_is_predefined {
            self.match_lengths.accuracy_log = acc_log;
            self.ml_all_nonzero = true;
            self.packed_ml_ready = true;
            return Ok(());
        }
        if let Some(ref cache) = self.predefined_ml {
            if !cache.packed.is_empty() {
                self.match_lengths
                    .restore_from_prebuilt(cache.accuracy_log, &cache.decode);
                let active = cache.packed.len();
                let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
                dst.ml[..active].copy_from_slice(&cache.packed);
                #[cfg(feature = "fuzz_exports")]
                {
                    if self.seq_ml.len() < 512 {
                        self.seq_ml.resize(512, cache.seq[0]);
                    }
                    self.seq_ml[..active].copy_from_slice(&cache.seq);
                }
                self.ml_all_nonzero = true;
                self.packed_ml_ready = true;
                self.ml_is_predefined = true;
                return Ok(());
            }
        }
        self.match_lengths
            .build_from_probabilities(acc_log, probs)?;
        self.update_packed_ml(code_table);
        let active = self.match_lengths.decode.len().min(512);
        let packed = self.packed.as_ref().unwrap().ml[..active].to_vec();
        self.predefined_ml = Some(PredefinedCache {
            accuracy_log: self.match_lengths.accuracy_log,
            decode: self.match_lengths.decode.clone(),
            packed,
            #[cfg(feature = "fuzz_exports")]
            seq: self.seq_ml[..active].to_vec(),
        });
        self.ml_is_predefined = true;
        Ok(())
    }

    /// Build the predefined offsets table, using a cached decode array
    /// if available. Returns `Ok(())` on success.
    pub fn build_predefined_of(
        &mut self,
        acc_log: u8,
        probs: &[i32],
    ) -> Result<(), crate::decoding::errors::FSETableError> {
        self.packed_of_ready = false;
        self.of_is_predefined = false;
        if let Some(ref cache) = self.predefined_of {
            self.offsets
                .restore_from_prebuilt(cache.accuracy_log, &cache.decode);
            return Ok(());
        }
        self.offsets.build_from_probabilities(acc_log, probs)?;
        self.predefined_of = Some(PredefinedCache {
            accuracy_log: self.offsets.accuracy_log,
            decode: self.offsets.decode.clone(),
            packed: Vec::new(),
            #[cfg(feature = "fuzz_exports")]
            seq: Vec::new(),
        });
        Ok(())
    }

    /// Build predefined offsets table AND restore cached pre-resolved `packed.of`.
    pub(crate) fn build_predefined_of_seq(
        &mut self,
        acc_log: u8,
        probs: &[i32],
    ) -> Result<(), crate::decoding::errors::FSETableError> {
        if self.of_is_predefined {
            self.offsets.accuracy_log = acc_log;
            self.of_all_valid = true;
            self.packed_of_ready = true;
            return Ok(());
        }
        if let Some(ref cache) = self.predefined_of {
            if !cache.packed.is_empty() {
                self.offsets
                    .restore_from_prebuilt(cache.accuracy_log, &cache.decode);
                let active = cache.packed.len();
                let dst = self.packed.get_or_insert_with(PackedSeqTables::new_boxed);
                dst.of[..active].copy_from_slice(&cache.packed);
                #[cfg(feature = "fuzz_exports")]
                {
                    if self.seq_of.len() < 256 {
                        self.seq_of.resize(256, cache.seq[0]);
                    }
                    self.seq_of[..active].copy_from_slice(&cache.seq);
                }
                self.of_all_valid = true;
                self.packed_of_ready = true;
                self.of_is_predefined = true;
                return Ok(());
            }
        }
        self.offsets.build_from_probabilities(acc_log, probs)?;
        self.update_packed_of();
        let active = self.offsets.decode.len().min(256);
        let packed = self.packed.as_ref().unwrap().of[..active].to_vec();
        self.predefined_of = Some(PredefinedCache {
            accuracy_log: self.offsets.accuracy_log,
            decode: self.offsets.decode.clone(),
            packed,
            #[cfg(feature = "fuzz_exports")]
            seq: self.seq_of[..active].to_vec(),
        });
        self.of_is_predefined = true;
        Ok(())
    }

    /// Rebuild the pre-resolved SeqEntry tables from the current FSE decode tables,
    /// reusing existing allocations in-place.
    pub fn rebuild_seq_tables(&mut self, ll_code_table: &[(u32, u8)], ml_code_table: &[(u32, u8)]) {
        if self.ll_rle.is_none() {
            self.update_packed_ll(ll_code_table);
        }
        if self.ml_rle.is_none() {
            self.update_packed_ml(ml_code_table);
        }
        if self.of_rle.is_none() {
            self.update_packed_of();
        }
    }
}

impl Default for FSEScratch {
    fn default() -> Self {
        Self::new()
    }
}
