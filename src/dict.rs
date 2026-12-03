//! Pure-Rust, `#![no_std] + alloc` RFC 8878 Zstandard dictionary training and
//! pre-parsed dictionary handles.
//!
//! [`train_from_samples`] and [`train_from_samples_with_config`] produce
//! deterministic, RFC 8878 Section 5 formatted dictionaries (magic `0xEC30A437`,
//! non-zero dictionary ID, trained Huffman literal weights, trained FSE sequence
//! tables in OF/ML/LL order, trained repeat offsets, and FastCover-selected
//! dictionary content).
//!
//! Dictionaries produced by this module are directly consumable by both
//! `zenzstd` ([`EncoderDictionary::from_formatted`],
//! [`DecoderDictionary::from_formatted`],
//! [`crate::Compressor::with_formatted_dictionary`],
//! [`crate::Decompressor::with_dictionary_bytes`]) and reference C `libzstd`.
//!
//! # Example
//!
//! ```rust
//! use zenzstd::dict::train_from_samples;
//! use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};
//!
//! let samples: Vec<Vec<u8>> = (0..32)
//!     .map(|i| format!("{{\"kind\":\"event\",\"idx\":{i},\"status\":\"ok\",\"region\":\"us-west\"}}").into_bytes())
//!     .collect();
//! let refs: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
//!
//! let dict_bytes = train_from_samples(&refs, 4096).unwrap();
//! let mut comp = Compressor::new(CompressionLevel::Default)
//!     .with_formatted_dictionary(&dict_bytes)
//!     .unwrap();
//! let mut dec = Decompressor::new()
//!     .with_dictionary_bytes(&dict_bytes)
//!     .unwrap();
//!
//! let compressed = comp.compress_to_vec(refs[0], Unstoppable).unwrap();
//! let restored = dec.decompress_to_vec(&compressed, Unstoppable).unwrap();
//! assert_eq!(restored, refs[0]);
//! ```

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

pub use crate::decoding::Dictionary as DecoderDictionary;
pub use crate::encoding::EncoderDictionary;

use crate::bit_io::BitWriter;
use crate::decoding::dictionary::MAGIC_NUM;
use crate::encoding::CompressionLevel;
use crate::encoding::blocks::count_sequence_codes;
use crate::encoding::compress_params::encoder_params_for_level;
use crate::encoding::zstd_match::{MatchState, RepCodes, SequenceOut};
use crate::fse::fse_encoder::{FSETable, build_dict_table_from_counts};
use crate::huff0::huff0_encoder::HuffmanTable;

/// Minimum allowed dictionary size in bytes (RFC 8878 formatted header + content).
pub const MIN_DICT_SIZE: usize = 256;

/// Default maximum dictionary size in bytes (112 KiB, matching Zstandard's default).
pub const DEFAULT_MAX_DICT_SIZE: usize = 112 * 1024;

/// Maximum concatenated corpus size indexed during FastCover content selection.
const MAX_CORPUS_BYTES: usize = 4 * 1024 * 1024;

/// Maximum total sample bytes scanned when training final entropy tables.
const ENTROPY_TRAIN_BUDGET: usize = 512 * 1024;

/// Maximum number of samples scanned when training final entropy tables.
const MAX_ENTROPY_SAMPLES: usize = 128;

/// Maximum total sample bytes evaluated per `k` candidate during parameter optimization.
const TRIAL_BUDGET: usize = 64 * 1024;

/// Maximum number of samples evaluated per `k` candidate during parameter optimization.
const MAX_TRIAL_SAMPLES: usize = 48;

/// RFC 8878 Section 5 dictionary FSE symbol counts:
/// OF codes `0..=28` (29 symbols), ML codes `0..=52` (53 symbols), LL codes `0..=35` (36 symbols).
const DICT_OF_SYMBOLS: usize = 29;
const DICT_ML_SYMBOLS: usize = 53;
const DICT_LL_SYMBOLS: usize = 36;

/// RFC 8878 non-reserved auto-generated dictionary ID range: `32768 .. 2^31`.
const MIN_AUTO_DICT_ID: u32 = 32_768;
const AUTO_DICT_ID_SPAN: u32 = (1u32 << 31) - MIN_AUTO_DICT_ID;

const INVALID_HASH: u32 = u32::MAX;

/// Errors returned by [`train_from_samples`] and [`train_from_samples_with_config`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DictTrainError {
    /// No non-empty training samples were provided.
    EmptySamples,
    /// `max_dict_size` is smaller than [`MIN_DICT_SIZE`] (256 bytes).
    MaxDictSizeTooSmall {
        /// Requested maximum dictionary size.
        got: usize,
        /// Minimum supported dictionary size.
        min: usize,
    },
    /// Explicit dictionary ID was `0`, which RFC 8878 forbids for formatted dictionaries.
    InvalidDictId,
    /// One of the training parameters (`d`, `k`, or `steps`) was out of range.
    InvalidConfig {
        /// Human-readable description of the invalid parameter.
        detail: &'static str,
    },
}

impl fmt::Display for DictTrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySamples => write!(f, "cannot train dictionary from empty sample set"),
            Self::MaxDictSizeTooSmall { got, min } => {
                write!(
                    f,
                    "max_dict_size {got} is smaller than the minimum supported size ({min} bytes)"
                )
            }
            Self::InvalidDictId => write!(f, "formatted dictionary ID must be non-zero"),
            Self::InvalidConfig { detail } => write!(f, "invalid dictionary config: {detail}"),
        }
    }
}

impl core::error::Error for DictTrainError {}

/// Configuration for RFC 8878 Zstandard dictionary training.
///
/// Construct with [`DictTrainConfig::new`] or [`DictTrainConfig::default`] and
/// refine with builder methods.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DictTrainConfig {
    max_dict_size: usize,
    dict_id: Option<u32>,
    k: Option<usize>,
    d: usize,
    steps: usize,
    level: CompressionLevel,
}

impl Default for DictTrainConfig {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_DICT_SIZE)
    }
}

impl DictTrainConfig {
    /// Create a configuration targeting `max_dict_size` bytes.
    pub fn new(max_dict_size: usize) -> Self {
        Self {
            max_dict_size,
            dict_id: None,
            k: None,
            d: 8,
            steps: 4,
            level: CompressionLevel::Default,
        }
    }

    /// Set the maximum size of the returned formatted dictionary in bytes.
    ///
    /// Must be at least [`MIN_DICT_SIZE`] (256 bytes).
    pub fn with_max_dict_size(mut self, max_dict_size: usize) -> Self {
        self.max_dict_size = max_dict_size;
        self
    }

    /// Set an explicit non-zero dictionary ID.
    ///
    /// When omitted, a deterministic non-zero ID in the RFC 8878 non-reserved
    /// range `32768 .. (1 << 31)` is derived from the trained dictionary payload.
    pub fn with_dict_id(mut self, dict_id: u32) -> Self {
        self.dict_id = Some(dict_id);
        self
    }

    /// Fix the FastCover segment size `k` (in bytes) instead of optimizing it
    /// automatically across `steps` candidates.
    ///
    /// Must satisfy `d <= k <= 65536`.
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = Some(k);
        self
    }

    /// Set the FastCover d-mer length `d` in bytes (default: `8`, valid: `4..=16`).
    pub fn with_d(mut self, d: usize) -> Self {
        self.d = d;
        self
    }

    /// Set the number of candidate segment sizes evaluated when `k` is not fixed
    /// (default: `4`, valid: `>= 1`).
    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    /// Set the target compression level used when optimizing `k` and training
    /// dictionary entropy statistics (default: [`CompressionLevel::Default`]).
    pub fn with_level(mut self, level: CompressionLevel) -> Self {
        self.level = level;
        self
    }

    /// Configured maximum dictionary size in bytes.
    #[inline]
    pub fn max_dict_size(&self) -> usize {
        self.max_dict_size
    }

    /// Configured explicit dictionary ID, if any.
    #[inline]
    pub fn dict_id(&self) -> Option<u32> {
        self.dict_id
    }

    /// Configured fixed segment size `k`, if any.
    #[inline]
    pub fn k(&self) -> Option<usize> {
        self.k
    }

    /// Configured d-mer width `d`.
    #[inline]
    pub fn d(&self) -> usize {
        self.d
    }

    /// Configured optimization step count.
    #[inline]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Configured target compression level.
    #[inline]
    pub fn level(&self) -> CompressionLevel {
        self.level
    }
}

/// Train a formatted RFC 8878 Zstandard dictionary from representative `samples`.
///
/// The returned byte buffer starts with the Zstandard dictionary magic
/// `0xEC30A437`, has total length `<= max_dict_size`, and is deterministic for
/// identical inputs.
///
/// For finer control over segment size (`k`), d-mer width (`d`), optimization
/// steps, dictionary ID, or target compression level, use
/// [`train_from_samples_with_config`].
pub fn train_from_samples(
    samples: &[&[u8]],
    max_dict_size: usize,
) -> Result<Vec<u8>, DictTrainError> {
    let config = DictTrainConfig::new(max_dict_size);
    train_from_samples_with_config(samples, &config)
}

/// Train a formatted RFC 8878 Zstandard dictionary using explicit [`DictTrainConfig`].
pub fn train_from_samples_with_config(
    samples: &[&[u8]],
    config: &DictTrainConfig,
) -> Result<Vec<u8>, DictTrainError> {
    validate_config(config)?;

    // Collect non-empty samples while preserving caller order.
    let non_empty: Vec<&[u8]> = samples.iter().copied().filter(|s| !s.is_empty()).collect();
    if non_empty.is_empty() {
        return Err(DictTrainError::EmptySamples);
    }

    // Build deterministic bounded corpus (<= 4 MiB) with explicit sample spans.
    let corpus = Corpus::from_samples(&non_empty, MAX_CORPUS_BYTES);

    // Reserve compact header headroom for content selection; finalization
    // enforces exact `dict.len() <= max_dict_size` via front-trimming.
    let est_header = if config.max_dict_size >= 1024 {
        112
    } else {
        96
    };
    let content_budget = config.max_dict_size.saturating_sub(est_header).max(64);

    // Precompute d-mer hashes and cross-sample frequencies once across all k trials.
    let index = DmerIndex::build(&corpus, config.d);

    let best_content = if let Some(fixed_k) = config.k {
        select_content(&corpus, &index, fixed_k, content_budget)
    } else {
        let candidates = candidate_k_values(
            config.d,
            config.steps,
            content_budget,
            corpus.max_sample_len,
        );
        if candidates.len() <= 1 {
            let k = candidates.first().copied().unwrap_or(200).max(config.d);
            select_content(&corpus, &index, k, content_budget)
        } else {
            // Use an interleaved 75%/25% train/validation split when enough
            // samples exist so candidate `k` values are scored on held-out
            // generalization rather than overfitting copied training samples.
            let (opt_corpus, opt_index, trial_samples) = if non_empty.len() >= 8 {
                let mut build_set = Vec::with_capacity((non_empty.len() * 3) / 4 + 1);
                let mut val_set = Vec::with_capacity(non_empty.len() / 4 + 1);
                for (i, &s) in non_empty.iter().enumerate() {
                    // Deterministic aperiodic ~25% holdout so neither contiguous
                    // nor periodic (e.g. 4-group interleaved) corpora bias the split.
                    let bucket = (i.wrapping_mul(0x9E37_79B9) >> 24) & 3;
                    if bucket == 3 {
                        val_set.push(s);
                    } else {
                        build_set.push(s);
                    }
                }
                // Guard against degenerate tiny split if hash put everything on one side.
                if build_set.is_empty() || val_set.is_empty() {
                    build_set.clear();
                    val_set.clear();
                    for (i, &s) in non_empty.iter().enumerate() {
                        if i % 5 == 4 {
                            val_set.push(s);
                        } else {
                            build_set.push(s);
                        }
                    }
                }
                let bc = Corpus::from_samples(&build_set, MAX_CORPUS_BYTES);
                let bi = DmerIndex::build(&bc, config.d);
                let ts = select_sample_subset(&val_set, MAX_TRIAL_SAMPLES, TRIAL_BUDGET);
                (Some((bc, bi)), true, ts)
            } else {
                let ts = select_sample_subset(&non_empty, MAX_TRIAL_SAMPLES, TRIAL_BUDGET);
                (None, false, ts)
            };
            let trial_level = trial_compression_level(config.level);
            let mut best_k = candidates[0];
            let mut best_score = usize::MAX;

            for &k in &candidates {
                let candidate_content = if let Some((ref bc, ref bi)) = opt_corpus {
                    select_content(bc, bi, k, content_budget)
                } else {
                    select_content(&corpus, &index, k, content_budget)
                };
                let candidate_dict = finalize_dictionary(
                    &candidate_content,
                    &trial_samples,
                    config.max_dict_size,
                    config.dict_id,
                    trial_level,
                );
                let score = evaluate_dict_size(&candidate_dict, &trial_samples, trial_level);
                if score < best_score {
                    best_score = score;
                    best_k = k;
                }
            }

            let _ = opt_index;
            select_content(&corpus, &index, best_k, content_budget)
        }
    };

    let entropy_samples =
        select_sample_subset(&non_empty, MAX_ENTROPY_SAMPLES, ENTROPY_TRAIN_BUDGET);
    Ok(finalize_dictionary(
        &best_content,
        &entropy_samples,
        config.max_dict_size,
        config.dict_id,
        config.level,
    ))
}

fn validate_config(config: &DictTrainConfig) -> Result<(), DictTrainError> {
    if config.max_dict_size < MIN_DICT_SIZE {
        return Err(DictTrainError::MaxDictSizeTooSmall {
            got: config.max_dict_size,
            min: MIN_DICT_SIZE,
        });
    }
    if config.dict_id == Some(0) {
        return Err(DictTrainError::InvalidDictId);
    }
    if !(4..=16).contains(&config.d) {
        return Err(DictTrainError::InvalidConfig {
            detail: "d-mer length `d` must be in 4..=16",
        });
    }
    if config.steps == 0 {
        return Err(DictTrainError::InvalidConfig {
            detail: "`steps` must be at least 1",
        });
    }
    if let Some(k) = config.k {
        if k < config.d || k > 65_536 {
            return Err(DictTrainError::InvalidConfig {
                detail: "segment size `k` must satisfy d <= k <= 65536",
            });
        }
    }
    Ok(())
}

/// Deterministic strided subset of non-empty samples bounded by count and byte budget.
fn select_sample_subset<'a>(
    non_empty: &[&'a [u8]],
    max_samples: usize,
    max_bytes: usize,
) -> Vec<&'a [u8]> {
    let n = non_empty.len();
    let mut out = Vec::new();
    let mut used = 0usize;

    if n <= max_samples {
        for &s in non_empty {
            if !out.is_empty() && used + s.len() > max_bytes {
                // Keep scanning smaller samples only if we have room; otherwise stride below.
                break;
            }
            out.push(s);
            used += s.len();
        }
        if out.len() == n {
            return out;
        }
        out.clear();
        used = 0;
    }

    // Uniform deterministic stride across the entire sample list so multi-group
    // corpora remain evenly represented.
    let take = n.min(max_samples).max(1);
    for i in 0..take {
        let idx = (i * n) / take;
        let s = non_empty[idx];
        let slice = if s.len() > max_bytes {
            &s[..max_bytes]
        } else {
            s
        };
        if !out.is_empty() && used + slice.len() > max_bytes {
            let rem = max_bytes.saturating_sub(used);
            if rem >= 64 {
                out.push(&slice[..rem]);
            }
            break;
        }
        out.push(slice);
        used += slice.len();
    }

    if out.is_empty() {
        let first = non_empty[0];
        out.push(&first[..first.len().min(max_bytes)]);
    }
    out
}

/// Concatenated training corpus with explicit per-sample byte ranges.
struct Corpus {
    data: Vec<u8>,
    spans: Vec<(usize, usize)>,
    max_sample_len: usize,
}

impl Corpus {
    fn from_samples(non_empty: &[&[u8]], max_bytes: usize) -> Self {
        let total_bytes: usize = non_empty.iter().map(|s| s.len()).sum();
        let mut data = Vec::with_capacity(total_bytes.min(max_bytes));
        let mut spans = Vec::new();
        let mut max_sample_len = 0usize;

        if total_bytes <= max_bytes {
            for &s in non_empty {
                let start = data.len();
                data.extend_from_slice(s);
                let end = data.len();
                spans.push((start, end));
                max_sample_len = max_sample_len.max(s.len());
            }
        } else {
            // Deterministically pick evenly spaced samples across the full list
            // until `max_bytes` is filled.
            let n = non_empty.len();
            let avg = (total_bytes / n).max(1);
            let target_count = (max_bytes / avg).clamp(1, n);
            for i in 0..target_count {
                let idx = (i * n) / target_count;
                let s = non_empty[idx];
                let remaining = max_bytes.saturating_sub(data.len());
                if remaining == 0 {
                    break;
                }
                let take = s.len().min(remaining);
                let start = data.len();
                data.extend_from_slice(&s[..take]);
                let end = data.len();
                spans.push((start, end));
                max_sample_len = max_sample_len.max(take);
            }
        }

        Self {
            data,
            spans,
            max_sample_len,
        }
    }
}

/// Precomputed per-position d-mer hashes and cross-sample frequency table.
struct DmerIndex {
    d: usize,
    table_len: usize,
    hashes: Vec<u32>,
    freqs: Vec<u32>,
}

impl DmerIndex {
    #[inline(never)]
    fn build(corpus: &Corpus, d: usize) -> Self {
        let f = (corpus.data.len().max(256).next_power_of_two().ilog2() + 2).clamp(12, 18);
        let table_len = 1usize << f;
        let shift = 64 - f;

        let mut hashes = vec![INVALID_HASH; corpus.data.len()];
        let mut freqs = vec![0u32; table_len];
        let num_samples = corpus.spans.len();

        if num_samples <= 1 {
            for &(start, end) in &corpus.spans {
                if end - start < d {
                    continue;
                }
                let limit = end - d + 1;
                for (offset, slot) in hashes[start..limit].iter_mut().enumerate() {
                    let pos = start + offset;
                    let h = hash_dmer(&corpus.data[pos..pos + d], shift);
                    *slot = h;
                    freqs[h as usize] = freqs[h as usize].saturating_add(1);
                }
            }
            // Zero singletons when enough repeated d-mers exist.
            let repeated = freqs.iter().filter(|&&c| c >= 2).count();
            if repeated >= 16 {
                for c in &mut freqs {
                    if *c <= 1 {
                        *c = 0;
                    }
                }
            }
        } else {
            // Cross-sample weighting: every distinct sample containing d-mer `h`
            // adds +4; for tiny sample counts (< 4) also add +1 for within-sample
            // repeats so small corpora still rank repeated patterns.
            let mut last_sample = vec![u32::MAX; table_len];
            for (sid, &(start, end)) in corpus.spans.iter().enumerate() {
                if end - start < d {
                    continue;
                }
                let sid_u32 = sid as u32;
                let limit = end - d + 1;
                for (offset, slot) in hashes[start..limit].iter_mut().enumerate() {
                    let pos = start + offset;
                    let h = hash_dmer(&corpus.data[pos..pos + d], shift);
                    *slot = h;
                    let idx = h as usize;
                    if last_sample[idx] != sid_u32 {
                        last_sample[idx] = sid_u32;
                        freqs[idx] = freqs[idx].saturating_add(4);
                    } else if num_samples < 4 {
                        freqs[idx] = freqs[idx].saturating_add(1);
                    }
                }
            }

            // Demote/zero single-sample d-mers when sufficient cross-sample
            // patterns exist so per-sample noise doesn't crowd out shared tokens.
            let multi_sample = freqs.iter().filter(|&&c| c >= 8).count();
            let threshold = (corpus.data.len() / 64).clamp(16, 256);
            if multi_sample >= threshold {
                for c in &mut freqs {
                    if *c <= 4 {
                        *c = 0;
                    }
                }
            } else {
                for c in &mut freqs {
                    if *c <= 4 && *c > 0 {
                        *c = 1;
                    }
                }
            }
        }

        Self {
            d,
            table_len,
            hashes,
            freqs,
        }
    }
}

/// Fast deterministic multiplicative hash of a `d`-byte slice (`4 <= d <= 16`).
#[inline(always)]
fn hash_dmer(bytes: &[u8], shift: u32) -> u32 {
    const PRIME64: u64 = 0x9E37_79B9_7F4A_7C15;
    const PRIME64_B: u64 = 0xBF58_476D_1CE4_E5B9;

    let v = match bytes.len() {
        8 => u64::from_le_bytes(bytes.try_into().unwrap()),
        4 => u64::from(u32::from_le_bytes(bytes.try_into().unwrap())),
        len if len < 8 => {
            let mut buf = [0u8; 8];
            buf[..len].copy_from_slice(bytes);
            u64::from_le_bytes(buf)
        }
        len => {
            let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            let mut hi_buf = [0u8; 8];
            hi_buf[..len - 8].copy_from_slice(&bytes[8..]);
            let hi = u64::from_le_bytes(hi_buf);
            lo.wrapping_mul(PRIME64) ^ hi.wrapping_mul(PRIME64_B)
        }
    };
    (v.wrapping_mul(PRIME64) >> shift) as u32
}

#[derive(Clone, Copy)]
struct Segment {
    start: usize,
    end: usize,
    score: u64,
}

/// Select dictionary content bytes using FastCover segmented d-mer selection.
#[inline(never)]
fn select_content(corpus: &Corpus, index: &DmerIndex, k: usize, content_budget: usize) -> Vec<u8> {
    let data_len = corpus.data.len();
    if data_len == 0 || content_budget == 0 {
        return Vec::new();
    }

    let d = index.d;
    let mut freqs = index.freqs.clone();
    let mut active = vec![0u16; index.table_len];
    let mut segments: Vec<Segment> = Vec::new();
    let mut collected_bytes = 0usize;

    // Partition the corpus into `target_segs` epochs (1.0x budget) so every
    // region of the corpus gets to contribute complementary uncovered segments
    // without discarding late complementary epochs during budget trimming.
    let target_segs = content_budget.div_ceil(k.max(1)).max(1);
    let max_epochs = (data_len / k.max(1)).max(1);
    let base_epochs = target_segs.clamp(1, max_epochs);

    // Collect complementary non-redundant segments across up to 4 passes.
    // Keep segment width `k` constant across refill passes so short truncated
    // scraps never overwrite full templates at the end of the dictionary.
    let pass_k = k.max(d);
    for pass in 0..4usize {
        if collected_bytes >= content_budget {
            break;
        }
        let num_epochs = if pass == 0 {
            base_epochs
        } else {
            let rem = content_budget.saturating_sub(collected_bytes).max(pass_k);
            rem.div_ceil(pass_k).clamp(1, (data_len / pass_k).max(1))
        };

        let mut added_this_pass = 0usize;
        for epoch_idx in 0..num_epochs {
            let ep_start = (epoch_idx * data_len) / num_epochs;
            let ep_end = ((epoch_idx + 1) * data_len) / num_epochs;
            if ep_end <= ep_start {
                continue;
            }

            if let Some(seg) = select_best_segment_in_epoch(
                corpus,
                &index.hashes,
                &mut freqs,
                &mut active,
                d,
                pass_k,
                ep_start,
                ep_end,
            ) {
                let seg_len = seg.end - seg.start;
                collected_bytes += seg_len;
                added_this_pass += seg_len;
                segments.push(seg);
            }
        }

        if added_this_pass == 0 {
            break;
        }
    }

    if segments.is_empty() {
        // Fallback for completely unique / incompressible / tiny-sample corpora:
        // take the trailing `content_budget` bytes of the corpus.
        let keep = data_len.min(content_budget);
        return corpus.data[data_len - keep..].to_vec();
    }

    // Order segments ascending by score density (score / len) — Smith's rule —
    // so the highest-density segments sit at the END of the dictionary content,
    // receiving the smallest match offsets and cheapest FSE offset codes.
    // Compact Ciura-gap Shellsort avoids pulling `slice::sort::stable` (~4.4 KiB WASM).
    let seg_less = |a: Segment, b: Segment| -> bool {
        let len_a = (a.end - a.start) as u128;
        let len_b = (b.end - b.start) as u128;
        let lhs = u128::from(a.score) * len_b;
        let rhs = u128::from(b.score) * len_a;
        lhs < rhs || (lhs == rhs && (a.start < b.start || (a.start == b.start && a.end < b.end)))
    };
    let n_seg = segments.len();
    for &gap in &[701usize, 301, 132, 57, 23, 10, 4, 1] {
        for i in gap..n_seg {
            let v = segments[i];
            let mut j = i;
            while j >= gap && seg_less(v, segments[j - gap]) {
                segments[j] = segments[j - gap];
                j -= gap;
            }
            segments[j] = v;
        }
    }

    // Assemble content keeping the highest-density suffix within `content_budget`.
    let total_seg_bytes: usize = segments.iter().map(|s| s.end - s.start).sum();
    let mut skip = total_seg_bytes.saturating_sub(content_budget);
    let mut content = Vec::with_capacity(total_seg_bytes.min(content_budget));

    for seg in &segments {
        let seg_bytes = &corpus.data[seg.start..seg.end];
        if skip >= seg_bytes.len() {
            skip -= seg_bytes.len();
            continue;
        }
        if skip > 0 {
            content.extend_from_slice(&seg_bytes[skip..]);
            skip = 0;
        } else {
            content.extend_from_slice(seg_bytes);
        }
    }

    if content.is_empty() {
        let keep = data_len.min(content_budget);
        content.extend_from_slice(&corpus.data[data_len - keep..]);
    }
    content
}

/// Scan all sample slices overlapping `[ep_start, ep_end)` with a width-`k`
/// sliding window, pick the highest-scoring active-dmer window, trim dead edges,
/// and zero out the selected d-mers' frequencies.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn select_best_segment_in_epoch(
    corpus: &Corpus,
    hashes: &[u32],
    freqs: &mut [u32],
    active: &mut [u16],
    d: usize,
    k: usize,
    ep_start: usize,
    ep_end: usize,
) -> Option<Segment> {
    // Binary search for the first sample span whose `end > ep_start`.
    let first_span = corpus.spans.partition_point(|&(_, end)| end <= ep_start);
    let win_dmers = (k - d) + 1;

    let mut best_score = 0u64;
    let mut best_dmer_start = 0usize;
    let mut best_dmer_end = 0usize; // inclusive d-mer start index

    for &(s_start, s_end) in &corpus.spans[first_span..] {
        if s_start >= ep_end {
            break;
        }
        let sample_len = s_end - s_start;
        if sample_len < d {
            continue;
        }
        // Keep short samples (`<= k`) intact in the single epoch where they
        // start so epoch boundaries never slice a small record in half. For
        // longer samples, allow windows starting in `[lo, ep_end)` to extend up
        // to `k` bytes without crossing into the next sample.
        let (lo, hi) = if sample_len <= k {
            if s_start < ep_start {
                continue;
            }
            (s_start, s_end)
        } else {
            let lo = s_start.max(ep_start);
            let hi = s_end.min(ep_end.saturating_add(k - 1));
            (lo, hi)
        };
        if hi < lo + d {
            continue;
        }
        // Only d-mer starts `pos` with `pos + d <= s_end` have valid hashes.
        let dmer_hi = (hi - d).min(s_end - d);
        if dmer_hi < lo {
            continue;
        }

        let mut win_score = 0u64;
        let mut left = lo;

        for right in lo..=dmer_hi {
            let h = hashes[right];
            if h != INVALID_HASH {
                let idx = h as usize;
                if active[idx] == 0 {
                    win_score += u64::from(freqs[idx]);
                }
                active[idx] = active[idx].saturating_add(1);
            }

            if right - left + 1 > win_dmers {
                let old_h = hashes[left];
                if old_h != INVALID_HASH {
                    let idx = old_h as usize;
                    active[idx] = active[idx].saturating_sub(1);
                    if active[idx] == 0 {
                        win_score = win_score.saturating_sub(u64::from(freqs[idx]));
                    }
                }
                left += 1;
            }

            // Only evaluate once the window has reached full width `k` (or the
            // end of a sample shorter than `k`) so trailing context whose
            // d-mers were zeroed by earlier epochs is not prematurely chopped.
            if (right - left + 1 == win_dmers || right == dmer_hi) && win_score > best_score {
                best_score = win_score;
                best_dmer_start = left;
                best_dmer_end = right;
            }
        }

        // Drain active counts for the remaining window in O(win_dmers) instead of O(table_len).
        for &h in &hashes[left..=dmer_hi] {
            if h != INVALID_HASH {
                active[h as usize] = 0;
            }
        }
    }

    if best_score == 0 {
        return None;
    }

    // Keep the full winning `k`-byte window `[best_dmer_start .. best_dmer_end + d]`
    // intact so multi-token templates and inter-motif transitions stay contiguous
    // for long single-sequence matches, while zeroing all covered d-mers'
    // frequencies so subsequent epochs select complementary patterns.
    let seg_start = best_dmer_start;
    let seg_last = best_dmer_end;

    let mut exact_score = 0u64;
    for &h in &hashes[seg_start..=seg_last] {
        if h != INVALID_HASH {
            let idx = h as usize;
            let f = freqs[idx];
            if f > 0 {
                exact_score += u64::from(f);
                freqs[idx] = 0;
            }
        }
    }

    if exact_score == 0 {
        return None;
    }

    Some(Segment {
        start: seg_start,
        end: seg_last + d,
        score: exact_score,
    })
}

/// Build the deduplicated list of candidate `k` values for adaptive optimization.
fn candidate_k_values(
    d: usize,
    steps: usize,
    content_budget: usize,
    max_sample_len: usize,
) -> Vec<usize> {
    let min_k = d.max(24);
    let max_k = content_budget
        .min(max_sample_len.max(min_k))
        .min(2048)
        .max(min_k);

    if steps <= 1 || max_k <= min_k {
        return vec![200usize.clamp(min_k, max_k)];
    }

    let count = steps.min(10);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // Quadratic spacing from `min_k` to `max_k` concentrates candidates
        // around smaller/medium segments while still testing full-sample `max_k`.
        let num = i * i;
        let den = (count - 1) * (count - 1);
        let val = (min_k + ((max_k - min_k) * num) / den).clamp(min_k, max_k);
        if !out.contains(&val) {
            out.push(val);
        }
    }
    if out.is_empty() {
        out.push(min_k);
    }
    out
}

/// Choose a fast representative level for `k` trial evaluation.
fn trial_compression_level(level: CompressionLevel) -> CompressionLevel {
    let n = level.to_level().clamp(1, 3);
    CompressionLevel::Level(n)
}

/// Measure total compressed byte length of `trial_samples` using `dict_bytes`.
#[inline(never)]
fn evaluate_dict_size(
    dict_bytes: &[u8],
    trial_samples: &[&[u8]],
    level: CompressionLevel,
) -> usize {
    let Ok(enc_dict) = EncoderDictionary::from_formatted(dict_bytes) else {
        return usize::MAX;
    };
    let mut comp = crate::Compressor::new(level)
        .with_checksum(false)
        .with_dictionary(enc_dict);
    let mut scratch = Vec::new();
    let mut total = 0usize;
    for &sample in trial_samples {
        scratch.clear();
        if let Ok(n) = comp.compress_into(sample, &mut scratch, enough::Unstoppable) {
            total = total.saturating_add(n);
        } else {
            return usize::MAX;
        }
    }
    total
}

/// Train Huffman literal weights, FSE sequence tables (OF, ML, LL), and repeat
/// offsets against `content`, then serialize an RFC 8878 formatted dictionary
/// strictly bounded by `max_dict_size`.
#[inline(never)]
fn finalize_dictionary(
    content: &[u8],
    samples: &[&[u8]],
    max_dict_size: usize,
    explicit_dict_id: Option<u32>,
    level: CompressionLevel,
) -> Vec<u8> {
    let train_level = level.to_level().clamp(1, 3);
    let params = encoder_params_for_level(train_level, None);
    let mut ms = MatchState::new(&params);

    // Accumulate real observed literal counts separately, then scale them up
    // relative to the floor-1 unseen symbols so unseen bytes always take the
    // minimum legal Huffman weight (11 bits) without crowding out real literals.
    let mut obs_lits = [0u32; 256];
    let mut ll_counts = [0usize; DICT_LL_SYMBOLS];
    let mut ml_counts = [0usize; DICT_ML_SYMBOLS];
    let mut of_counts = [0usize; DICT_OF_SYMBOLS];
    let mut offset_hits: Vec<u64> = Vec::new();

    let mut lit_buf = Vec::new();
    let mut seq_buf: Vec<SequenceOut> = Vec::new();

    let default_rep = [1u32, 4, 8];
    let max_valid_off = content.len().max(1) as u32;

    for &sample in samples {
        if sample.is_empty() {
            continue;
        }
        ms.reset(&params);
        if !content.is_empty() {
            let init_rep = [
                default_rep[0].min(max_valid_off),
                default_rep[1].min(max_valid_off),
                default_rep[2].min(max_valid_off),
            ];
            ms.seed_from_dict(content, &init_rep);
        }

        let mut rep = RepCodes::default();
        let mut block_lits = [0u32; 256];
        let mut sample_seq_idx = 0usize;
        for chunk in sample.chunks(128 * 1024) {
            let lit_len = ms.compress_block_into(chunk, &params, &mut lit_buf, &mut seq_buf);
            crate::encoding::simd::histogram(&lit_buf[..lit_len], &mut block_lits);
            for i in 0..256 {
                obs_lits[i] = obs_lits[i].saturating_add(block_lits[i]);
            }

            if !seq_buf.is_empty() {
                let (ll_c, ll_max, ml_c, ml_max, of_c, of_max) = count_sequence_codes(&seq_buf);
                for i in 0..=ll_max.min(DICT_LL_SYMBOLS - 1) {
                    ll_counts[i] += ll_c[i];
                }
                for i in 0..=ml_max.min(DICT_ML_SYMBOLS - 1) {
                    ml_counts[i] += ml_c[i];
                }
                for i in 0..=of_max.min(DICT_OF_SYMBOLS - 1) {
                    of_counts[i] += of_c[i];
                }

                // Weight early sequences in each sample strongly: dictionary
                // initial repeat offsets are only live before later matches
                // evict them from the 3-slot repcode cache.
                for seq in &seq_buf {
                    let real_off = if seq.off_base <= 3 {
                        let rep_idx = (seq.off_base - 1) as usize;
                        rep.get_offset(rep_idx, seq.lit_len)
                    } else {
                        seq.off_base - 3
                    };
                    if real_off >= 1 && real_off <= max_valid_off {
                        let weight = match sample_seq_idx {
                            0 => 16u32,
                            1 => 8,
                            2..=4 => 4,
                            _ => 1,
                        };
                        offset_hits.push((u64::from(real_off) << 32) | u64::from(weight));
                    }
                    rep.update(seq.off_base, seq.lit_len);
                    sample_seq_idx += 1;
                }
            }
        }
    }

    // Build floor-1 literal histogram with real counts scaled so total real
    // count is at least 65536 (when any literals were observed), keeping unseen
    // bytes at weight 1 (11 bits) rather than stealing short codes.
    let mut lit_counts = [1u32; 256];
    let obs_total: u64 = obs_lits.iter().map(|&c| u64::from(c)).sum();
    if let Some(raw_scale) = 65_536u64.checked_div(obs_total) {
        let scale = raw_scale.clamp(1, 2048) as u32;
        for i in 0..256 {
            if obs_lits[i] > 0 {
                lit_counts[i] = obs_lits[i].saturating_mul(scale).max(1);
            }
        }
    }

    // Serialize entropy tables with automatic fallback to compact FSE logs /
    // damped Huffman weights when `max_dict_size` is very small (256..512 B).
    let total_seqs: usize = ll_counts.iter().sum();
    let (huff_bytes, of_bytes, ml_bytes, ll_bytes) = serialize_entropy_tables(
        &mut lit_counts,
        &of_counts,
        &ml_counts,
        &ll_counts,
        total_seqs,
        max_dict_size,
    );

    let header_len =
        4 + 4 + huff_bytes.len() + of_bytes.len() + ml_bytes.len() + ll_bytes.len() + 12;
    let avail_content = max_dict_size.saturating_sub(header_len).max(1);

    // Front-trim content if `header + content > max_dict_size`, preserving the
    // highest-density suffix at the end of the dictionary.
    let final_content = if content.len() > avail_content {
        &content[content.len() - avail_content..]
    } else {
        content
    };

    // Select 3 valid repeat offsets in `1..=final_content.len()`.
    // Standard Zstd defaults `[1, 4, 8]` match universal 1/4/8-byte strides
    // (RLE, RGBA pixels, u64 words) and avoid evicting short strides for
    // single-group offsets; only promote a custom offset if it dominates.
    let rep_offsets = select_rep_offsets(&mut offset_hits, final_content.len(), samples.len());

    // Assemble payload after the 8-byte (magic + dict_id) header so automatic
    // dictionary ID deterministically fingerprints the full dictionary payload.
    let total_len = header_len + final_content.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&MAGIC_NUM);
    out.extend_from_slice(&[0u8; 4]); // placeholder for dict_id
    out.extend_from_slice(&huff_bytes);
    out.extend_from_slice(&of_bytes);
    out.extend_from_slice(&ml_bytes);
    out.extend_from_slice(&ll_bytes);
    for off in rep_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(final_content);

    let dict_id = explicit_dict_id.unwrap_or_else(|| {
        let h = crate::xxhash64::xxhash64(&out[8..], 0) as u32;
        MIN_AUTO_DICT_ID + (h % AUTO_DICT_ID_SPAN)
    });
    out[4..8].copy_from_slice(&dict_id.to_le_bytes());

    debug_assert!(out.len() <= max_dict_size);
    out
}

/// Compute an accuracy log sized to `total_seqs` so small-sample dictionaries
/// do not pay oversized FSE initial-state bit headers in every frame.
fn optimal_dict_fse_log(total_seqs: usize, n_syms: usize, max_log: u8) -> u8 {
    let min_log = (n_syms.next_power_of_two().ilog2() as u8).max(5);
    if total_seqs < 32 {
        return min_log.min(max_log);
    }
    let est = (total_seqs.ilog2() as u8).saturating_sub(2);
    est.clamp(min_log, max_log)
}

/// Serialize Huffman + FSE (OF, ML, LL) dictionary tables while guaranteeing
/// the Huffman weight header fits in `< 128` bytes and the full header leaves
/// room for dictionary content inside `max_dict_size`.
#[inline(never)]
fn serialize_entropy_tables(
    lit_counts: &mut [u32; 256],
    of_counts: &[usize; DICT_OF_SYMBOLS],
    ml_counts: &[usize; DICT_ML_SYMBOLS],
    ll_counts: &[usize; DICT_LL_SYMBOLS],
    total_seqs: usize,
    max_dict_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    // 1. Huffman literal table (all 256 symbols have count >= 1).
    let mut huff_bytes = build_huff_table_bytes(lit_counts);

    // 2. Choose FSE accuracy logs proportional to observed sequence count while
    // leaving meaningful content room inside `max_dict_size`.
    let opt_of = optimal_dict_fse_log(total_seqs, DICT_OF_SYMBOLS, 8);
    let opt_ml = optimal_dict_fse_log(total_seqs, DICT_ML_SYMBOLS, 9);
    let opt_ll = optimal_dict_fse_log(total_seqs, DICT_LL_SYMBOLS, 9);
    let log_tiers: [(u8, u8, u8); 3] = if max_dict_size >= 768 {
        [
            (opt_of, opt_ml, opt_ll),
            (opt_of.min(6), opt_ml.min(7), opt_ll.min(7)),
            (5, 6, 6),
        ]
    } else {
        [
            (opt_of.min(6), opt_ml.min(7), opt_ll.min(7)),
            (5, 6, 6),
            (5, 6, 6),
        ]
    };

    let min_content = if max_dict_size >= 512 { 64 } else { 16 };
    let max_tables_len = max_dict_size.saturating_sub(20 + min_content);

    for (tier_idx, &(of_log, ml_log, ll_log)) in log_tiers.iter().enumerate() {
        let of_bytes = serialize_fse(&build_dict_table_from_counts(of_counts, of_log));
        let ml_bytes = serialize_fse(&build_dict_table_from_counts(ml_counts, ml_log));
        let ll_bytes = serialize_fse(&build_dict_table_from_counts(ll_counts, ll_log));

        let tables_len = huff_bytes.len() + of_bytes.len() + ml_bytes.len() + ll_bytes.len();
        if tables_len <= max_tables_len || tier_idx + 1 == log_tiers.len() {
            // If even the compact FSE tier exceeds budget (only possible on tiny
            // `max_dict_size` near 256 B with a large Huffman header), damp the
            // Huffman histogram until the tables fit cleanly.
            if tables_len > max_tables_len {
                for _ in 0..16 {
                    for c in lit_counts.iter_mut() {
                        *c = 1 + (*c >> 1);
                    }
                    huff_bytes = build_huff_table_bytes(lit_counts);
                    if huff_bytes.len() + of_bytes.len() + ml_bytes.len() + ll_bytes.len()
                        <= max_tables_len
                    {
                        break;
                    }
                }
            }
            return (huff_bytes, of_bytes, ml_bytes, ll_bytes);
        }
    }

    unreachable!("log_tiers is non-empty")
}

/// Build and serialize a 256-symbol Huffman table, damping counts if the weight
/// description ever hits or exceeds the 127-byte Zstd FSE weight-header limit.
#[inline(never)]
fn build_huff_table_bytes(lit_counts: &mut [u32; 256]) -> Vec<u8> {
    for _ in 0..32 {
        let table = HuffmanTable::build_optimal_from_counts_u32(lit_counts);
        if let Some(bytes) = table.write_table_bytes() {
            return bytes;
        }
        for c in lit_counts.iter_mut() {
            *c = 1 + (*c >> 1);
        }
    }
    // Guaranteed fallback: uniform weights across all 256 symbols.
    lit_counts.fill(1);
    let table = HuffmanTable::build_optimal_from_counts_u32(lit_counts);
    table
        .write_table_bytes()
        .expect("uniform 256-symbol Huffman table always fits in < 128 bytes")
}

fn serialize_fse(table: &FSETable) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    let mut writer = BitWriter::from(&mut out);
    table.write_table(&mut writer);
    writer.flush();
    out
}

/// Pick 3 valid repeat offsets in `1..=content_len`.
///
/// Defaults to clamped Zstd `[1, 4, 8]` (matching universal 1/4/8-byte strides)
/// and only promotes an observed opening offset when it occurs frequently across
/// samples (`>= 50%` of samples' weighted opening score).
#[inline(never)]
fn select_rep_offsets(offset_hits: &mut [u64], content_len: usize, num_samples: usize) -> [u32; 3] {
    let limit = content_len.max(1) as u32;
    let min_promote_weight = (num_samples.max(4) as u32).saturating_mul(8);

    // Compact heapsort on packed `(off << 32) | weight` keys: O(n log n)
    // worst-case with zero `BTreeMap` or `slice::sort` codegen bloat.
    let n = offset_hits.len();
    if n > 1 {
        let sift_down = |a: &mut [u64], mut root: usize, end: usize| loop {
            let mut child = root * 2 + 1;
            if child >= end {
                break;
            }
            if child + 1 < end && a[child] < a[child + 1] {
                child += 1;
            }
            if a[root] < a[child] {
                a.swap(root, child);
                root = child;
            } else {
                break;
            }
        };
        for start in (0..n / 2).rev() {
            sift_down(offset_hits, start, n);
        }
        for end in (1..n).rev() {
            offset_hits.swap(0, end);
            sift_down(offset_hits, 0, end);
        }
    }

    // Track the top 3 `(weight, off)` by `(weight desc, off asc)` directly in a
    // single linear pass over the sorted runs.
    let mut top: [(u32, u32); 3] = [(0, 0); 3];
    let mut i = 0usize;
    while i < n {
        let off = (offset_hits[i] >> 32) as u32;
        let mut total = 0u32;
        while i < n && (offset_hits[i] >> 32) as u32 == off {
            total = total.saturating_add(offset_hits[i] as u32);
            i += 1;
        }
        if off >= 1 && off <= limit && total >= min_promote_weight {
            let better = |cand: (u32, u32), cur: (u32, u32)| -> bool {
                cur.0 == 0 || cand.0 > cur.0 || (cand.0 == cur.0 && cand.1 < cur.1)
            };
            let cand = (total, off);
            if better(cand, top[0]) {
                top[2] = top[1];
                top[1] = top[0];
                top[0] = cand;
            } else if better(cand, top[1]) {
                top[2] = top[1];
                top[1] = cand;
            } else if better(cand, top[2]) {
                top[2] = cand;
            }
        }
    }

    let mut chosen = [0u32; 3];
    let mut count = 0usize;
    for &(w, off) in &top {
        if w > 0 && !chosen[..count].contains(&off) {
            chosen[count] = off;
            count += 1;
        }
    }

    for fallback in [1u32, 4, 8] {
        if count >= 3 {
            break;
        }
        let clamped = fallback.min(limit);
        if !chosen[..count].contains(&clamped) {
            chosen[count] = clamped;
            count += 1;
        }
    }

    // If `content_len < 3`, duplicates are legal per RFC 8878 as long as
    // `1 <= off <= content_len`.
    while count < 3 {
        chosen[count] = 1;
        count += 1;
    }

    chosen
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoding::{Dictionary, decode_all_with_dict, decode_with_dict};
    use crate::encoding::{CompressionLevel, EncoderDictionary, compress_to_vec_with_dict};
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    fn make_structured_samples(count: usize) -> Vec<Vec<u8>> {
        (0..count)
            .map(|i| {
                format!(
                    "{{\"event\":\"render_tile\",\"group\":{},\"tile_x\":{},\"tile_y\":{},\"filter\":\"paeth\",\"status\":\"ok\",\"codec\":\"zenzstd\",\"bytes\":{}}}",
                    i % 4,
                    (i * 17) % 1024,
                    (i * 31) % 768,
                    4096 + (i * 13) % 512,
                )
                .into_bytes()
            })
            .collect()
    }

    #[test]
    fn rejects_degenerate_inputs() {
        let empty: &[&[u8]] = &[];
        assert_eq!(
            train_from_samples(empty, 4096),
            Err(DictTrainError::EmptySamples)
        );

        let all_empty: &[&[u8]] = &[b"", b""];
        assert_eq!(
            train_from_samples(all_empty, 4096),
            Err(DictTrainError::EmptySamples)
        );

        let sample: &[&[u8]] = &[b"hello world repeated hello world"];
        assert_eq!(
            train_from_samples(sample, 255),
            Err(DictTrainError::MaxDictSizeTooSmall { got: 255, min: 256 })
        );
        assert_eq!(
            train_from_samples(sample, 0),
            Err(DictTrainError::MaxDictSizeTooSmall { got: 0, min: 256 })
        );

        let zero_id = DictTrainConfig::new(1024).with_dict_id(0);
        assert_eq!(
            train_from_samples_with_config(sample, &zero_id),
            Err(DictTrainError::InvalidDictId)
        );

        let bad_d = DictTrainConfig::new(1024).with_d(3);
        assert!(matches!(
            train_from_samples_with_config(sample, &bad_d),
            Err(DictTrainError::InvalidConfig { .. })
        ));

        let bad_k = DictTrainConfig::new(1024).with_d(8).with_k(4);
        assert!(matches!(
            train_from_samples_with_config(sample, &bad_k),
            Err(DictTrainError::InvalidConfig { .. })
        ));

        let zero_steps = DictTrainConfig::new(1024).with_steps(0);
        assert!(matches!(
            train_from_samples_with_config(sample, &zero_steps),
            Err(DictTrainError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn training_is_deterministic_and_valid_rfc8878() {
        let owned = make_structured_samples(40);
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let d1 = train_from_samples(&refs, 4096).unwrap();
        let d2 = train_from_samples(&refs, 4096).unwrap();
        assert_eq!(d1, d2, "dictionary training must be deterministic");
        assert!(d1.len() <= 4096);
        assert_eq!(&d1[..4], &MAGIC_NUM);

        let parsed = Dictionary::decode_dict(&d1).unwrap();
        assert!(parsed.id() >= MIN_AUTO_DICT_ID && parsed.id() < (1u32 << 31));
        assert!(!parsed.content().is_empty());
        for off in parsed.offset_history() {
            assert!(
                off >= 1 && (off as usize) <= parsed.content().len(),
                "invalid rep offset {off} for content len {}",
                parsed.content().len()
            );
        }
    }

    #[test]
    fn edge_cases_tiny_and_uniform_and_random() {
        // Minimum allowed dictionary size (256 bytes)
        let owned = make_structured_samples(24);
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let tiny_dict = train_from_samples(&refs, MIN_DICT_SIZE).unwrap();
        assert!(tiny_dict.len() <= MIN_DICT_SIZE);
        let parsed = Dictionary::decode_dict(&tiny_dict).unwrap();
        assert!(!parsed.content().is_empty());
        for off in parsed.offset_history() {
            assert!(off >= 1 && (off as usize) <= parsed.content().len());
        }

        // Single 1-byte sample
        let one_byte: &[&[u8]] = &[b"Z"];
        let d_one = train_from_samples(one_byte, MIN_DICT_SIZE).unwrap();
        assert!(d_one.len() <= MIN_DICT_SIZE);
        let p_one = Dictionary::decode_dict(&d_one).unwrap();
        assert_eq!(p_one.content(), b"Z");
        assert_eq!(p_one.offset_history(), [1, 1, 1]);

        // Uniform single-byte samples
        let uniform = vec![0xAAu8; 512];
        let u_refs: &[&[u8]] = &[&uniform, &uniform, &uniform];
        let d_uni = train_from_samples(u_refs, 1024).unwrap();
        let enc_u = EncoderDictionary::from_formatted(&d_uni).unwrap();
        let comp_u =
            compress_to_vec_with_dict(uniform.as_slice(), CompressionLevel::Default, &enc_u);
        assert_eq!(decode_with_dict(&comp_u, &d_uni).unwrap(), uniform);

        // Pseudo-random incompressible samples
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut rand_samples = Vec::new();
        for _ in 0..12 {
            let mut s = Vec::with_capacity(256);
            for _ in 0..256 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                s.push(rng as u8);
            }
            rand_samples.push(s);
        }
        let r_refs: Vec<&[u8]> = rand_samples.iter().map(Vec::as_slice).collect();
        let d_rand = train_from_samples(&r_refs, 1024).unwrap();
        assert!(d_rand.len() <= 1024);
        let enc_r = EncoderDictionary::from_formatted(&d_rand).unwrap();
        let comp_r = compress_to_vec_with_dict(r_refs[0], CompressionLevel::Default, &enc_r);
        assert_eq!(decode_with_dict(&comp_r, &d_rand).unwrap(), r_refs[0]);
    }

    #[test]
    fn nostd_roundtrip_multiple_levels_and_configs() {
        let owned = make_structured_samples(48);
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let cfg = DictTrainConfig::new(4096)
            .with_dict_id(0x0012_3456)
            .with_d(6)
            .with_steps(3);
        let dict_bytes = train_from_samples_with_config(&refs, &cfg).unwrap();
        let parsed = Dictionary::decode_dict(&dict_bytes).unwrap();
        assert_eq!(parsed.id(), 0x0012_3456);

        let enc_dict = EncoderDictionary::from_formatted(&dict_bytes).unwrap();
        assert_eq!(enc_dict.id, 0x0012_3456);

        for level in [
            CompressionLevel::Fastest,
            CompressionLevel::Level(1),
            CompressionLevel::Default,
            CompressionLevel::Level(6),
            CompressionLevel::Level(11),
            CompressionLevel::Level(16),
        ] {
            let payload = refs[7];
            let compressed = compress_to_vec_with_dict(payload, level, &enc_dict);
            let decoded = decode_with_dict(&compressed, &dict_bytes).unwrap();
            assert_eq!(decoded, payload, "mismatch at level {level:?}");

            let mut out = vec![0u8; payload.len()];
            let n = decode_all_with_dict(&compressed, &dict_bytes, &mut out).unwrap();
            assert_eq!(
                &out[..n],
                payload,
                "decode_all_with_dict mismatch at {level:?}"
            );
        }
    }
}
