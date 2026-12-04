//! Fast and DFast match-finding strategies.
//!
//! - **Fast** (levels 1-2): Single hash table lookup, linear miss-step
//!   acceleration, backward match extension, 2-point post-match hash update,
//!   and immediate repcode loop.
//! - **DFast** (levels 3-4): Dual hash tables (short + long 8-byte), long-first
//!   lookup with `+1` lookahead on short matches, linear miss-step acceleration,
//!   backward match extension, and 2-point post-match updates.

use alloc::vec;
use alloc::vec::Vec;

use super::compress_params::CompressionParams;
use super::hash::{PRIME_4, PRIME_5, PRIME_6, PRIME_7, PRIME_8, hash8};
use super::match_state::{CompressedBlock, RepCodes, SequenceOut, prefill_hash_table_ext};

/// Fast inline 8-byte XOR match length counter (compiles to single-cycle `tzcnt`
/// inside `#[archmage::autoversion]` V3 bodies with zero call overhead).
#[inline(always)]
fn count_match_u64_inline(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= len {
        let va = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return i + (diff.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }
    while i < len && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Wildcopy `src[anchor..pos]` into persistent `lit_buf[lit_pos..]` without
/// calling `libc::memmove` on common short literal runs (<= 16 B).
/// Caller guarantees `lit_buf.len() >= (src.len() - dict_len) + 16`.
#[inline(always)]
fn copy_lits_wild(src: &[u8], anchor: usize, pos: usize, lit_buf: &mut [u8], lit_pos: &mut usize) {
    let lit_len = pos - anchor;
    if lit_len == 0 {
        return;
    }
    let lp = *lit_pos;
    if lit_len <= 8 && anchor + 8 <= src.len() {
        lit_buf[lp..lp + 8].copy_from_slice(&src[anchor..anchor + 8]);
    } else if lit_len <= 16 && anchor + 16 <= src.len() {
        lit_buf[lp..lp + 16].copy_from_slice(&src[anchor..anchor + 16]);
    } else {
        lit_buf[lp..lp + lit_len].copy_from_slice(&src[anchor..pos]);
    }
    *lit_pos = lp + lit_len;
}

/// Inline 4-byte little-endian load.
#[inline(always)]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap())
}

/// Inline 8-byte little-endian load.
#[inline(always)]
fn read_u64_le(src: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap())
}

/// Hash 8 bytes directly from an already-loaded LE `u64`.
#[inline(always)]
fn hash8_val(val: u64, hash_log: u32) -> usize {
    (val.wrapping_mul(PRIME_8) >> (64 - hash_log)) as usize
}

/// Precomputed `(shift, prime)` for `fast_hash_val` from `min_match` (4..=7).
///
/// Notice that for `min_match <= 4`:
/// `((val << 32).wrapping_mul(PRIME_4 as u64) >> (64 - hash_log))` is
/// bit-for-bit identical to `((val as u32).wrapping_mul(PRIME_4) >> (32 - hash_log))`,
/// unifying all 4 hash key lengths into one branchless 3-instruction sequence
/// and eliminating 4x const-generic code duplication.
#[inline(always)]
fn fast_hash_params(min_match: u32) -> (u32, u64) {
    match min_match {
        5 => (24, PRIME_5),
        6 => (16, PRIME_6),
        7.. => (8, PRIME_7),
        _ => (32, PRIME_4 as u64),
    }
}

/// Branchless hash for `min_match` 4..=7 from an already-loaded `u64` with hoisted `h_shift = 64 - hash_log`.
#[inline(always)]
fn fast_hash_val(val: u64, mml_shift: u32, mml_prime: u64, h_shift: u32) -> usize {
    ((val << mml_shift).wrapping_mul(mml_prime) >> h_shift) as usize
}

/// Search strength shift for linear miss-step acceleration:
/// `step = ((pos - anchor) >> SEARCH_STRENGTH) + 1`.
const SEARCH_STRENGTH: u32 = 6;

// ---------------------------------------------------------------------------
// Fast strategy (levels 1-2 and negative fast levels)
// ---------------------------------------------------------------------------

/// Fast strategy writing directly into persistent caller buffers with epoch base
/// `buf_base` (`>= 1`), returning `(lit_len, final_rep)`.
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_fast_dict_ext_into(
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    sequences.clear();

    let (mml_shift, mml_prime) = fast_hash_params(params.min_match);
    let h_shift = 64 - htable.len().ilog2();
    let ht_mask = htable.len() - 1;
    let window_size = params.window_size();
    let src_len = src.len() - dict_len;

    if literals.len() < src_len + 16 {
        literals.resize(src_len + 16, 0);
    }
    let lit_out = &mut literals[..src_len + 16];
    let mut lit_pos = 0usize;
    sequences.reserve(src_len / 16 + 4);

    let mut rep = RepCodes { rep: *initial_rep };
    let mut anchor = dict_len;
    let mut pos = dict_len;
    let end = src.len().saturating_sub(8);
    let step_size = params.target_length.clamp(1, 4096) as usize;

    if pos >= end {
        let tail = src.len() - anchor;
        if tail > 0 {
            lit_out[..tail].copy_from_slice(&src[anchor..]);
            lit_pos = tail;
        }
        return (lit_pos, rep.rep);
    }

    // Immediate rep[1] check on block entry (when dict/history exists at `pos == anchor`).
    while pos == anchor && pos < end {
        let rep2 = rep.rep[1] as usize;
        if rep2 == 0 || rep2 > pos || rep2 > window_size {
            break;
        }
        let rp = pos - rep2;
        let vp = read_u64_le(src, pos);
        if (vp as u32) != read_u32_le(src, rp) {
            break;
        }
        let rml = 4 + count_match_u64_inline(&src[pos + 4..], &src[rp + 4..]);
        let hr = fast_hash_val(vp, mml_shift, mml_prime, h_shift) & ht_mask;
        htable[hr] = buf_base + pos as u32;
        rep.rep.swap(0, 1);
        sequences.push(SequenceOut {
            off_base: 1,
            lit_len: 0,
            match_len: rml as u32,
        });
        pos += rml;
        anchor = pos;
    }

    'outer: while pos < end {
        let v = read_u64_le(src, pos);
        let cur4 = v as u32;
        let cur_vpos = buf_base + pos as u32;
        let max_dist = pos.min(window_size) as u32;

        let found: Option<(usize, usize, bool)> = 'probe: {
            // 1. Check rep[0] at `pos + 1` (always `> anchor`, matching libzstd's
            //    `ZSTD_compressBlock_fast`; bytes `[pos+1..pos+5]` are already in `v >> 8`).
            if pos + 1 < end {
                let rep0 = rep.rep[0] as usize;
                if rep0 > 0 && rep0 <= pos + 1 && rep0 <= window_size {
                    let ref_pos = pos + 1 - rep0;
                    if read_u32_le(src, ref_pos) == ((v >> 8) as u32) {
                        let h0 = fast_hash_val(v, mml_shift, mml_prime, h_shift) & ht_mask;
                        htable[h0] = cur_vpos;
                        break 'probe Some((pos + 1, ref_pos, true));
                    }
                }
            }

            // 2. Hash lookup + insert at `pos` using already-loaded `v`.
            let h0 = fast_hash_val(v, mml_shift, mml_prime, h_shift) & ht_mask;
            let mp_v = htable[h0];
            htable[h0] = cur_vpos;

            let dist = cur_vpos.wrapping_sub(mp_v);
            if dist.wrapping_sub(1) < max_dist {
                let mp = pos - dist as usize;
                if read_u32_le(src, mp) == cur4 {
                    break 'probe Some((pos, mp, false));
                }
            }
            None
        };

        if let Some((mut m_pos, mut r_pos, is_rep)) = found {
            let mut ml = 4 + count_match_u64_inline(&src[m_pos + 4..], &src[r_pos + 4..]);
            let min_pos = if is_rep { anchor + 1 } else { anchor };
            while m_pos > min_pos && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
                m_pos -= 1;
                r_pos -= 1;
                ml += 1;
            }

            copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
            let off_base = if is_rep {
                // `m_pos >= anchor + 1` so `lit_len >= 1`: rep[0] stays at front.
                1u32
            } else {
                let real_offset = (m_pos - r_pos) as u32;
                rep.rep[2] = rep.rep[1];
                rep.rep[1] = rep.rep[0];
                rep.rep[0] = real_offset;
                real_offset + 3
            };
            sequences.push(SequenceOut {
                off_base,
                lit_len: (m_pos - anchor) as u32,
                match_len: ml as u32,
            });

            let match_end = m_pos + ml;
            // Fast post-match hash updates (skipped on aggressive `--fast` steps).
            if !is_rep && step_size == 1 && m_pos + 2 < end {
                let p1 = m_pos + 2;
                let h_a =
                    fast_hash_val(read_u64_le(src, p1), mml_shift, mml_prime, h_shift) & ht_mask;
                htable[h_a] = buf_base + p1 as u32;
            }
            if step_size < 4 && match_end >= 2 && match_end - 2 < end {
                let p2 = match_end - 2;
                let h_b =
                    fast_hash_val(read_u64_le(src, p2), mml_shift, mml_prime, h_shift) & ht_mask;
                htable[h_b] = buf_base + p2 as u32;
            }

            pos = match_end;
            anchor = pos;

            // Immediate repcode loop (`rep[1]` when `lit_len == 0`).
            while pos < end {
                let rep2 = rep.rep[1] as usize;
                if rep2 == 0 || rep2 > pos || rep2 > window_size {
                    break;
                }
                let r_pos = pos - rep2;
                let vp = read_u64_le(src, pos);
                if (vp as u32) != read_u32_le(src, r_pos) {
                    break;
                }
                let rml = 4 + count_match_u64_inline(&src[pos + 4..], &src[r_pos + 4..]);
                let hr = fast_hash_val(vp, mml_shift, mml_prime, h_shift) & ht_mask;
                htable[hr] = buf_base + pos as u32;
                rep.rep.swap(0, 1);
                sequences.push(SequenceOut {
                    off_base: 1,
                    lit_len: 0,
                    match_len: rml as u32,
                });
                pos += rml;
                anchor = pos;
            }
            continue 'outer;
        }

        // 3. Linear miss-step acceleration.
        pos += ((pos - anchor) >> SEARCH_STRENGTH) + step_size;
    }

    let tail = src.len() - anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&src[anchor..]);
        lit_pos += tail;
    }
    (lit_pos, rep.rep)
}

/// Fast strategy using an externally-owned hash table.
#[inline]
pub fn compress_fast_ext(
    src: &[u8],
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    compress_fast_dict_ext(src, 0, params, htable, initial_rep)
}

/// Fast strategy with dict prefix, using externally-owned hash table.
#[inline]
pub fn compress_fast_dict_ext(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let mut literals = Vec::new();
    let mut sequences = Vec::new();
    let (lit_len, _) = compress_fast_dict_ext_into(
        combined,
        dict_len,
        1,
        params,
        htable,
        initial_rep,
        &mut literals,
        &mut sequences,
    );
    literals.truncate(lit_len);
    CompressedBlock {
        literals,
        sequences,
    }
}

// ---------------------------------------------------------------------------
// DFast strategy (levels 3-4)
// ---------------------------------------------------------------------------

/// DFast strategy writing directly into persistent caller buffers with epoch base
/// `buf_base` (`>= 1`), returning `(lit_len, final_rep)`.
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_dfast_dict_ext_into(
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    short_table: &mut [u32],
    long_table: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    sequences.clear();

    let (mml_shift, mml_prime) = fast_hash_params(params.min_match);
    let short_h_shift = 64 - short_table.len().ilog2();
    let long_hash_log = long_table.len().ilog2();
    let short_mask = short_table.len() - 1;
    let long_mask = long_table.len() - 1;
    let window_size = params.window_size();
    let src_len = src.len() - dict_len;

    if literals.len() < src_len + 16 {
        literals.resize(src_len + 16, 0);
    }
    let lit_out = &mut literals[..src_len + 16];
    let mut lit_pos = 0usize;
    sequences.reserve(src_len / 16 + 4);

    let mut rep = RepCodes { rep: *initial_rep };
    let mut anchor = dict_len;
    let mut pos = dict_len;
    let end = src.len().saturating_sub(8);

    if pos >= end {
        let tail = src.len() - anchor;
        if tail > 0 {
            lit_out[..tail].copy_from_slice(&src[anchor..]);
            lit_pos = tail;
        }
        return (lit_pos, rep.rep);
    }

    // Immediate rep[1] check on block entry (when dict/history exists at `pos == anchor`).
    while pos == anchor && pos < end {
        let rep2 = rep.rep[1] as usize;
        if rep2 == 0 || rep2 > pos || rep2 > window_size {
            break;
        }
        let rp = pos - rep2;
        let vp = read_u64_le(src, pos);
        if (vp as u32) != read_u32_le(src, rp) {
            break;
        }
        let rml = 4 + count_match_u64_inline(&src[pos + 4..], &src[rp + 4..]);
        let vpos = buf_base + pos as u32;
        long_table[hash8_val(vp, long_hash_log) & long_mask] = vpos;
        short_table[fast_hash_val(vp, mml_shift, mml_prime, short_h_shift) & short_mask] = vpos;
        rep.rep.swap(0, 1);
        sequences.push(SequenceOut {
            off_base: 1,
            lit_len: 0,
            match_len: rml as u32,
        });
        pos += rml;
        anchor = pos;
    }

    'outer: while pos < end {
        let v = read_u64_le(src, pos);
        let cur4 = v as u32;
        let cur_vpos = buf_base + pos as u32;
        let max_dist = pos.min(window_size) as u32;

        // Compute both hashes from single `u64` load and update tables for `pos`.
        let lh = hash8_val(v, long_hash_log) & long_mask;
        let lp_v = long_table[lh];
        long_table[lh] = cur_vpos;

        let sh = fast_hash_val(v, mml_shift, mml_prime, short_h_shift) & short_mask;
        let sp_v = short_table[sh];
        short_table[sh] = cur_vpos;

        let found: Option<(usize, usize, bool)> = 'probe: {
            // 1. Check rep[0] at `pos + 1` (always valid because `pos + 1 > anchor`).
            if pos + 1 < end {
                let rep0 = rep.rep[0] as usize;
                if rep0 > 0 && rep0 <= pos + 1 && rep0 <= window_size {
                    let rp = pos + 1 - rep0;
                    // Bytes [pos+1..pos+5] live directly in `(v >> 8) as u32`!
                    if read_u32_le(src, rp) == ((v >> 8) as u32) {
                        break 'probe Some((pos + 1, rp, true));
                    }
                }
            }

            // 2. Check long (8-byte hash) candidate first; on hit, skip short candidate.
            let ldist = cur_vpos.wrapping_sub(lp_v);
            let sdist = cur_vpos.wrapping_sub(sp_v);
            if ldist.wrapping_sub(1) < max_dist && read_u32_le(src, pos - ldist as usize) == cur4 {
                break 'probe Some((pos, pos - ldist as usize, false));
            }
            if sdist.wrapping_sub(1) < max_dist && read_u32_le(src, pos - sdist as usize) == cur4 {
                // Short match hit: peek `pos + 1` in the long table for a better 8-byte match.
                let mut mp = pos;
                let mut rp = pos - sdist as usize;
                if pos + 1 < end {
                    let v1 = read_u64_le(src, pos + 1);
                    let lh1 = hash8_val(v1, long_hash_log) & long_mask;
                    let lp1_v = long_table[lh1];
                    let cur_vpos1 = cur_vpos + 1;
                    long_table[lh1] = cur_vpos1;
                    let ldist1 = cur_vpos1.wrapping_sub(lp1_v);
                    let max_dist1 = (pos + 1).min(window_size) as u32;
                    if ldist1.wrapping_sub(1) < max_dist1
                        && read_u32_le(src, pos + 1 - ldist1 as usize) == (v1 as u32)
                    {
                        mp = pos + 1;
                        rp = pos + 1 - ldist1 as usize;
                    }
                }
                break 'probe Some((mp, rp, false));
            }
            None
        };

        if let Some((mut m_pos, mut r_pos, is_rep)) = found {
            let mut ml = 4 + count_match_u64_inline(&src[m_pos + 4..], &src[r_pos + 4..]);
            let min_pos = if is_rep { anchor + 1 } else { anchor };
            while m_pos > min_pos && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
                m_pos -= 1;
                r_pos -= 1;
                ml += 1;
            }

            copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
            let off_base = if is_rep {
                // `m_pos >= anchor + 1` so `lit_len >= 1`: rep[0] stays at front!
                1u32
            } else {
                let real_offset = (m_pos - r_pos) as u32;
                rep.rep[2] = rep.rep[1];
                rep.rep[1] = rep.rep[0];
                rep.rep[0] = real_offset;
                real_offset + 3
            };
            sequences.push(SequenceOut {
                off_base,
                lit_len: (m_pos - anchor) as u32,
                match_len: ml as u32,
            });

            let match_end = m_pos + ml;
            // Fast 2-point post-match hash updates in both tables.
            if !is_rep && m_pos + 2 < end {
                let p1 = m_pos + 2;
                let v1 = read_u64_le(src, p1);
                let vp1 = buf_base + p1 as u32;
                long_table[hash8_val(v1, long_hash_log) & long_mask] = vp1;
                short_table[fast_hash_val(v1, mml_shift, mml_prime, short_h_shift) & short_mask] =
                    vp1;
            }
            if match_end >= 2 && match_end - 2 < end {
                let p2 = match_end - 2;
                let v2 = read_u64_le(src, p2);
                let vp2 = buf_base + p2 as u32;
                long_table[hash8_val(v2, long_hash_log) & long_mask] = vp2;
                short_table[fast_hash_val(v2, mml_shift, mml_prime, short_h_shift) & short_mask] =
                    vp2;
            }

            pos = match_end;
            anchor = pos;

            // Immediate repcode loop (`rep[1]` when `lit_len == 0`).
            while pos < end {
                let rep2 = rep.rep[1] as usize;
                if rep2 == 0 || rep2 > pos || rep2 > window_size {
                    break;
                }
                let rp = pos - rep2;
                let vp = read_u64_le(src, pos);
                if (vp as u32) != read_u32_le(src, rp) {
                    break;
                }
                let rml = 4 + count_match_u64_inline(&src[pos + 4..], &src[rp + 4..]);
                let vpos = buf_base + pos as u32;
                long_table[hash8_val(vp, long_hash_log) & long_mask] = vpos;
                short_table[fast_hash_val(vp, mml_shift, mml_prime, short_h_shift) & short_mask] =
                    vpos;
                rep.rep.swap(0, 1);
                sequences.push(SequenceOut {
                    off_base: 1,
                    lit_len: 0,
                    match_len: rml as u32,
                });
                pos += rml;
                anchor = pos;
            }
            continue 'outer;
        }

        // Miss: linear step-skipping acceleration.
        pos += ((pos - anchor) >> SEARCH_STRENGTH) + 1;
    }

    let tail = src.len() - anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&src[anchor..]);
        lit_pos += tail;
    }
    (lit_pos, rep.rep)
}

/// DFast strategy using externally-owned hash tables.
#[inline]
pub fn compress_dfast_ext(
    src: &[u8],
    params: &CompressionParams,
    short_table: &mut [u32],
    long_table: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    compress_dfast_dict_ext(src, 0, params, short_table, long_table, initial_rep)
}

/// DFast strategy with dict prefix, using externally-owned hash tables.
#[inline]
pub fn compress_dfast_dict_ext(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    short_table: &mut [u32],
    long_table: &mut [u32],
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let mut literals = Vec::new();
    let mut sequences = Vec::new();
    let (lit_len, _) = compress_dfast_dict_ext_into(
        combined,
        dict_len,
        1,
        params,
        short_table,
        long_table,
        initial_rep,
        &mut literals,
        &mut sequences,
    );
    literals.truncate(lit_len);
    CompressedBlock {
        literals,
        sequences,
    }
}

// ---------------------------------------------------------------------------
// Standalone wrappers (allocate own tables)
// ---------------------------------------------------------------------------

pub fn compress_fast(src: &[u8], params: &CompressionParams) -> CompressedBlock {
    let mut htable = vec![0u32; 1 << params.hash_log];
    compress_fast_ext(src, params, &mut htable, &[1, 4, 8])
}

pub fn compress_dfast(src: &[u8], params: &CompressionParams) -> CompressedBlock {
    let short_hash_log = params.chain_log.min(params.hash_log);
    let long_hash_log = params.hash_log.min(27);
    let mut short_table = vec![0u32; 1 << short_hash_log];
    let mut long_table = vec![0u32; 1 << long_hash_log];
    compress_dfast_ext(src, params, &mut short_table, &mut long_table, &[1, 4, 8])
}

pub fn compress_fast_dict(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let min_match = params.min_match.max(4);
    let mut htable = vec![0u32; 1 << params.hash_log];
    prefill_hash_table_ext(
        &mut htable,
        params.hash_log,
        combined,
        dict_len,
        1,
        min_match,
    );
    compress_fast_dict_ext(combined, dict_len, params, &mut htable, initial_rep)
}

pub fn compress_dfast_dict(
    combined: &[u8],
    dict_len: usize,
    params: &CompressionParams,
    initial_rep: &[u32; 3],
) -> CompressedBlock {
    let min_match = params.min_match.max(4);
    let short_hash_log = params.chain_log.min(params.hash_log);
    let long_hash_log = params.hash_log.min(27);
    let mut short_table = vec![0u32; 1 << short_hash_log];
    let mut long_table = vec![0u32; 1 << long_hash_log];
    prefill_hash_table_ext(
        &mut short_table,
        short_hash_log,
        combined,
        dict_len,
        1,
        min_match,
    );
    if dict_len >= 8 {
        let end = dict_len.saturating_sub(7);
        for pos in 0..end {
            let lh = hash8(&combined[pos..], long_hash_log);
            long_table[lh] = 1 + pos as u32;
        }
    }
    compress_dfast_dict_ext(
        combined,
        dict_len,
        params,
        &mut short_table,
        &mut long_table,
        initial_rep,
    )
}

// ---------------------------------------------------------------------------
// Attached read-only dictionary (`dictMatchState`) kernels
// ---------------------------------------------------------------------------

/// Count matching bytes between `input[pos..]` and `dict[dp..]`, seamlessly
/// continuing into `input[0..]` if the match reaches the end of `dict`.
#[inline(always)]
pub(crate) fn count_match_dict(input: &[u8], pos: usize, dict: &[u8], dp: usize) -> usize {
    let d_rem = dict.len() - dp;
    let s_rem = input.len() - pos;
    let n = count_match_u64_inline(&input[pos..], &dict[dp..]);
    if n == d_rem && n < s_rem {
        n + count_match_u64_inline(&input[pos + n..], input)
    } else {
        n
    }
}

/// Check if repeat offset `off` matches at least 4 bytes at `input[pos..]`
/// (looking in `input` when `off <= pos` or in `dict` when `off > pos`).
#[inline(always)]
fn check_rep_attached(
    input: &[u8],
    dict: &[u8],
    pos: usize,
    off: usize,
    target4: u32,
    window_size: usize,
) -> Option<usize> {
    if off == 0 || off > window_size {
        return None;
    }
    if off <= pos {
        let rp = pos - off;
        if read_u32_le(input, rp) == target4 {
            return Some(4 + count_match_u64_inline(&input[pos + 4..], &input[rp + 4..]));
        }
        return None;
    }
    let from_dict = off - pos;
    if from_dict > dict.len() {
        return None;
    }
    let dp = dict.len() - from_dict;
    if dp + 4 <= dict.len() {
        if read_u32_le(dict, dp) == target4 {
            return Some(4 + count_match_dict(input, pos + 4, dict, dp + 4));
        }
        None
    } else {
        let ml = count_match_dict(input, pos, dict, dp);
        if ml >= 4 { Some(ml) } else { None }
    }
}

/// Extend a match at `(m_pos, real_offset)` backward up to `min_pos`, crossing
/// smoothly from `input[0]` into `dict[dict.len() - 1]` if needed.
#[inline(always)]
fn extend_back_attached(
    input: &[u8],
    dict: &[u8],
    m_pos: &mut usize,
    ml: &mut usize,
    min_pos: usize,
    real_offset: usize,
) {
    let mut mp = *m_pos;
    let mut len = *ml;
    while mp > min_pos && mp > real_offset && input[mp - 1] == input[mp - 1 - real_offset] {
        mp -= 1;
        len += 1;
    }
    if mp > min_pos && mp <= real_offset {
        let from_dict = real_offset - mp;
        if from_dict <= dict.len() {
            let mut dp = dict.len() - from_dict;
            while mp > min_pos && dp > 0 && input[mp - 1] == dict[dp - 1] {
                mp -= 1;
                dp -= 1;
                len += 1;
            }
        }
    }
    *m_pos = mp;
    *ml = len;
}

/// Fast strategy with a pre-hashed read-only dictionary (`dictMatchState`).
///
/// Touches only `input.len()` positions with generational `buf_base` (zero
/// table zeroing, zero dictionary copy, zero per-frame dictionary re-hashing).
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_fast_attached_dict_into(
    input: &[u8],
    dict: &[u8],
    dict_htable: &[u32],
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    sequences.clear();
    let src_len = input.len();
    let dict_len = dict.len();

    let (mml_shift, mml_prime) = fast_hash_params(params.min_match);
    let h_shift = 64 - htable.len().ilog2();
    let ht_mask = htable.len() - 1;
    let window_size = params.window_size();

    if literals.len() < src_len + 16 {
        literals.resize(src_len + 16, 0);
    }
    let lit_out = &mut literals[..src_len + 16];
    let mut lit_pos = 0usize;
    sequences.reserve(src_len / 16 + 4);

    let mut rep = RepCodes { rep: *initial_rep };
    let mut anchor = 0usize;
    let mut pos = 0usize;
    let end = src_len.saturating_sub(8);
    let step_size = params.target_length.clamp(1, 4096) as usize;

    if pos >= end {
        if src_len > 0 {
            lit_out[..src_len].copy_from_slice(input);
            lit_pos = src_len;
        }
        return (lit_pos, rep.rep);
    }

    // Immediate rep[1] check on block entry (against dictionary history).
    while pos == anchor && pos < end {
        let rep2 = rep.rep[1] as usize;
        let vp = read_u64_le(input, pos);
        let Some(rml) = check_rep_attached(input, dict, pos, rep2, vp as u32, window_size) else {
            break;
        };
        let hr = fast_hash_val(vp, mml_shift, mml_prime, h_shift) & ht_mask;
        htable[hr] = buf_base + pos as u32;
        rep.rep.swap(0, 1);
        sequences.push(SequenceOut {
            off_base: 1,
            lit_len: 0,
            match_len: rml as u32,
        });
        pos += rml;
        anchor = pos;
    }

    'outer: while pos < end {
        let v = read_u64_le(input, pos);
        let cur4 = v as u32;
        let cur_vpos = buf_base + pos as u32;
        let max_dist = pos.min(window_size) as u32;

        // `(m_pos, real_offset, ml, is_rep)`
        let found: Option<(usize, usize, usize, bool)> = 'probe: {
            // 1. Check rep[0] at `pos + 1` (always `> anchor`).
            if pos + 1 < end {
                let rep0 = rep.rep[0] as usize;
                if let Some(rml) =
                    check_rep_attached(input, dict, pos + 1, rep0, (v >> 8) as u32, window_size)
                {
                    let h0 = fast_hash_val(v, mml_shift, mml_prime, h_shift) & ht_mask;
                    htable[h0] = cur_vpos;
                    break 'probe Some((pos + 1, rep0, rml, true));
                }
            }

            // 2. Hash lookup + insert in input table, then read-only fallback into dict table.
            let h0 = fast_hash_val(v, mml_shift, mml_prime, h_shift) & ht_mask;
            let mp_v = htable[h0];
            htable[h0] = cur_vpos;

            let dist = cur_vpos.wrapping_sub(mp_v);
            if dist.wrapping_sub(1) < max_dist {
                let mp = pos - dist as usize;
                if read_u32_le(input, mp) == cur4 {
                    let ml = 4 + count_match_u64_inline(&input[pos + 4..], &input[mp + 4..]);
                    break 'probe Some((pos, dist as usize, ml, false));
                }
            }

            let dv = dict_htable[h0];
            if dv != 0 {
                let dp = (dv - 1) as usize;
                let off = (dict_len - dp) + pos;
                if off <= window_size && read_u32_le(dict, dp) == cur4 {
                    let ml = 4 + count_match_dict(input, pos + 4, dict, dp + 4);
                    break 'probe Some((pos, off, ml, false));
                }
            }
            None
        };

        if let Some((mut m_pos, real_offset, mut ml, is_rep)) = found {
            let min_pos = if is_rep { anchor + 1 } else { anchor };
            extend_back_attached(input, dict, &mut m_pos, &mut ml, min_pos, real_offset);

            copy_lits_wild(input, anchor, m_pos, lit_out, &mut lit_pos);
            let off_base = if is_rep {
                1u32
            } else {
                let ro = real_offset as u32;
                rep.rep[2] = rep.rep[1];
                rep.rep[1] = rep.rep[0];
                rep.rep[0] = ro;
                ro + 3
            };
            sequences.push(SequenceOut {
                off_base,
                lit_len: (m_pos - anchor) as u32,
                match_len: ml as u32,
            });

            let match_end = m_pos + ml;
            if !is_rep && step_size == 1 && m_pos + 2 < end {
                let p1 = m_pos + 2;
                let h_a =
                    fast_hash_val(read_u64_le(input, p1), mml_shift, mml_prime, h_shift) & ht_mask;
                htable[h_a] = buf_base + p1 as u32;
            }
            if step_size < 4 && match_end >= 2 && match_end - 2 < end {
                let p2 = match_end - 2;
                let h_b =
                    fast_hash_val(read_u64_le(input, p2), mml_shift, mml_prime, h_shift) & ht_mask;
                htable[h_b] = buf_base + p2 as u32;
            }

            pos = match_end;
            anchor = pos;

            // Immediate rep[1] loop (`lit_len == 0`).
            while pos < end {
                let rep2 = rep.rep[1] as usize;
                let vp = read_u64_le(input, pos);
                let Some(rml) = check_rep_attached(input, dict, pos, rep2, vp as u32, window_size)
                else {
                    break;
                };
                let hr = fast_hash_val(vp, mml_shift, mml_prime, h_shift) & ht_mask;
                htable[hr] = buf_base + pos as u32;
                rep.rep.swap(0, 1);
                sequences.push(SequenceOut {
                    off_base: 1,
                    lit_len: 0,
                    match_len: rml as u32,
                });
                pos += rml;
                anchor = pos;
            }
            continue 'outer;
        }

        pos += ((pos - anchor) >> SEARCH_STRENGTH) + step_size;
    }

    let tail = src_len - anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&input[anchor..]);
        lit_pos += tail;
    }
    (lit_pos, rep.rep)
}

/// DFast strategy with pre-hashed read-only dictionary (`dictMatchState`).
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_dfast_attached_dict_into(
    input: &[u8],
    dict: &[u8],
    dict_short: &[u32],
    dict_long: &[u32],
    buf_base: u32,
    params: &CompressionParams,
    short_table: &mut [u32],
    long_table: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    sequences.clear();
    let src_len = input.len();
    let dict_len = dict.len();

    let (mml_shift, mml_prime) = fast_hash_params(params.min_match);
    let short_h_shift = 64 - short_table.len().ilog2();
    let long_hash_log = long_table.len().ilog2();
    let short_mask = short_table.len() - 1;
    let long_mask = long_table.len() - 1;
    let window_size = params.window_size();

    if literals.len() < src_len + 16 {
        literals.resize(src_len + 16, 0);
    }
    let lit_out = &mut literals[..src_len + 16];
    let mut lit_pos = 0usize;
    sequences.reserve(src_len / 16 + 4);

    let mut rep = RepCodes { rep: *initial_rep };
    let mut anchor = 0usize;
    let mut pos = 0usize;
    let end = src_len.saturating_sub(8);

    if pos >= end {
        if src_len > 0 {
            lit_out[..src_len].copy_from_slice(input);
            lit_pos = src_len;
        }
        return (lit_pos, rep.rep);
    }

    // Immediate rep[1] check on block entry.
    while pos == anchor && pos < end {
        let rep2 = rep.rep[1] as usize;
        let vp = read_u64_le(input, pos);
        let Some(rml) = check_rep_attached(input, dict, pos, rep2, vp as u32, window_size) else {
            break;
        };
        let vpos = buf_base + pos as u32;
        long_table[hash8_val(vp, long_hash_log) & long_mask] = vpos;
        short_table[fast_hash_val(vp, mml_shift, mml_prime, short_h_shift) & short_mask] = vpos;
        rep.rep.swap(0, 1);
        sequences.push(SequenceOut {
            off_base: 1,
            lit_len: 0,
            match_len: rml as u32,
        });
        pos += rml;
        anchor = pos;
    }

    'outer: while pos < end {
        let v = read_u64_le(input, pos);
        let cur4 = v as u32;
        let cur_vpos = buf_base + pos as u32;
        let max_dist = pos.min(window_size) as u32;

        let lh = hash8_val(v, long_hash_log) & long_mask;
        let lp_v = long_table[lh];
        long_table[lh] = cur_vpos;

        let sh = fast_hash_val(v, mml_shift, mml_prime, short_h_shift) & short_mask;
        let sp_v = short_table[sh];
        short_table[sh] = cur_vpos;

        let found: Option<(usize, usize, usize, bool)> = 'probe: {
            // 1. Rep[0] at `pos + 1`.
            if pos + 1 < end {
                let rep0 = rep.rep[0] as usize;
                if let Some(rml) =
                    check_rep_attached(input, dict, pos + 1, rep0, (v >> 8) as u32, window_size)
                {
                    break 'probe Some((pos + 1, rep0, rml, true));
                }
            }

            // 2. Long (8-byte hash) match in input, then in dict.
            let ldist = cur_vpos.wrapping_sub(lp_v);
            if ldist.wrapping_sub(1) < max_dist {
                let mp = pos - ldist as usize;
                if read_u32_le(input, mp) == cur4 {
                    let ml = 4 + count_match_u64_inline(&input[pos + 4..], &input[mp + 4..]);
                    break 'probe Some((pos, ldist as usize, ml, false));
                }
            }
            let dlv = dict_long[lh];
            if dlv != 0 {
                let dp = (dlv - 1) as usize;
                let off = (dict_len - dp) + pos;
                if off <= window_size && read_u32_le(dict, dp) == cur4 {
                    let ml = 4 + count_match_dict(input, pos + 4, dict, dp + 4);
                    break 'probe Some((pos, off, ml, false));
                }
            }

            // 3. Short match in input, else in dict; on hit peek `pos + 1` in long tables.
            let sdist = cur_vpos.wrapping_sub(sp_v);
            let short_hit: Option<(usize, usize)> = if sdist.wrapping_sub(1) < max_dist
                && read_u32_le(input, pos - sdist as usize) == cur4
            {
                let mp = pos - sdist as usize;
                Some((
                    sdist as usize,
                    4 + count_match_u64_inline(&input[pos + 4..], &input[mp + 4..]),
                ))
            } else {
                let dsv = dict_short[sh];
                if dsv != 0 {
                    let dp = (dsv - 1) as usize;
                    let off = (dict_len - dp) + pos;
                    if off <= window_size && read_u32_le(dict, dp) == cur4 {
                        Some((off, 4 + count_match_dict(input, pos + 4, dict, dp + 4)))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some((s_off, s_ml)) = short_hit {
                if pos + 1 < end {
                    let v1 = read_u64_le(input, pos + 1);
                    let cur4_1 = v1 as u32;
                    let lh1 = hash8_val(v1, long_hash_log) & long_mask;
                    let lp1_v = long_table[lh1];
                    let cur_vpos1 = cur_vpos + 1;
                    long_table[lh1] = cur_vpos1;
                    let ldist1 = cur_vpos1.wrapping_sub(lp1_v);
                    let max_dist1 = (pos + 1).min(window_size) as u32;
                    if ldist1.wrapping_sub(1) < max_dist1 {
                        let mp1 = pos + 1 - ldist1 as usize;
                        if read_u32_le(input, mp1) == cur4_1 {
                            let ml1 =
                                4 + count_match_u64_inline(&input[pos + 5..], &input[mp1 + 4..]);
                            break 'probe Some((pos + 1, ldist1 as usize, ml1, false));
                        }
                    }
                    let dlv1 = dict_long[lh1];
                    if dlv1 != 0 {
                        let dp1 = (dlv1 - 1) as usize;
                        let off1 = (dict_len - dp1) + (pos + 1);
                        if off1 <= window_size && read_u32_le(dict, dp1) == cur4_1 {
                            let ml1 = 4 + count_match_dict(input, pos + 5, dict, dp1 + 4);
                            break 'probe Some((pos + 1, off1, ml1, false));
                        }
                    }
                }
                break 'probe Some((pos, s_off, s_ml, false));
            }
            None
        };

        if let Some((mut m_pos, real_offset, mut ml, is_rep)) = found {
            let min_pos = if is_rep { anchor + 1 } else { anchor };
            extend_back_attached(input, dict, &mut m_pos, &mut ml, min_pos, real_offset);

            copy_lits_wild(input, anchor, m_pos, lit_out, &mut lit_pos);
            let off_base = if is_rep {
                1u32
            } else {
                let ro = real_offset as u32;
                rep.rep[2] = rep.rep[1];
                rep.rep[1] = rep.rep[0];
                rep.rep[0] = ro;
                ro + 3
            };
            sequences.push(SequenceOut {
                off_base,
                lit_len: (m_pos - anchor) as u32,
                match_len: ml as u32,
            });

            let match_end = m_pos + ml;
            if !is_rep && m_pos + 2 < end {
                let p1 = m_pos + 2;
                let v1 = read_u64_le(input, p1);
                let vp1 = buf_base + p1 as u32;
                long_table[hash8_val(v1, long_hash_log) & long_mask] = vp1;
                short_table[fast_hash_val(v1, mml_shift, mml_prime, short_h_shift) & short_mask] =
                    vp1;
            }
            if match_end >= 2 && match_end - 2 < end {
                let p2 = match_end - 2;
                let v2 = read_u64_le(input, p2);
                let vp2 = buf_base + p2 as u32;
                long_table[hash8_val(v2, long_hash_log) & long_mask] = vp2;
                short_table[fast_hash_val(v2, mml_shift, mml_prime, short_h_shift) & short_mask] =
                    vp2;
            }

            pos = match_end;
            anchor = pos;

            // Immediate rep[1] loop (`lit_len == 0`).
            while pos < end {
                let rep2 = rep.rep[1] as usize;
                let vp = read_u64_le(input, pos);
                let Some(rml) = check_rep_attached(input, dict, pos, rep2, vp as u32, window_size)
                else {
                    break;
                };
                let vpos = buf_base + pos as u32;
                long_table[hash8_val(vp, long_hash_log) & long_mask] = vpos;
                short_table[fast_hash_val(vp, mml_shift, mml_prime, short_h_shift) & short_mask] =
                    vpos;
                rep.rep.swap(0, 1);
                sequences.push(SequenceOut {
                    off_base: 1,
                    lit_len: 0,
                    match_len: rml as u32,
                });
                pos += rml;
                anchor = pos;
            }
            continue 'outer;
        }

        pos += ((pos - anchor) >> SEARCH_STRENGTH) + 1;
    }

    let tail = src_len - anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&input[anchor..]);
        lit_pos += tail;
    }
    (lit_pos, rep.rep)
}
