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

/// Search strength for miss-step acceleration (matches C libzstd `kSearchStrength = 8`).
const SEARCH_STRENGTH: u32 = 8;
/// Fast 2-way pair step increment: `1 << (kSearchStrength - 1) = 128`.
const FAST_STEP_INCR: usize = 1 << (SEARCH_STRENGTH - 1);
/// DFast step increment: `1 << kSearchStrength = 256`.
const DFAST_STEP_INCR: usize = 1 << SEARCH_STRENGTH;

// ---------------------------------------------------------------------------
// Fast strategy (levels 1-2 and negative fast levels)
// ---------------------------------------------------------------------------

/// Fast strategy writing directly into persistent caller buffers with epoch base
/// `buf_base` (`>= 1`), returning `(lit_len, final_rep)`.
///
/// Mirrors C libzstd's 2-way pipelined `ZSTD_compressBlock_fast_noDict_generic`:
/// probes adjacent pairs `(ip0, ip0 + 1)` separated by `step` (`targetLength + 1`,
/// min 2), pipelines `hash0`/`hash1` across the pair, checks `rep[0]` once per
/// pair at `ip2`, and uses branchless index selection (`cmov`) on hash misses.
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

    assert!(!htable.is_empty());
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

    let mut anchor = dict_len;
    let mut ip0 = dict_len;
    // Match C libzstd: `stepSize = targetLength + (targetLength == 0) + 1` (min 2).
    // Adjacent pair `(ip0, ip0 + 1)` advances by `step` (2 at L1-2 = every byte,
    // 6 at L-5 = 2 probes every 6 bytes).
    let step_size = params.target_length.clamp(1, 4096) as usize + 1;

    if src.len() <= dict_len + 8 {
        let tail = src.len() - anchor;
        if tail > 0 {
            lit_out[..tail].copy_from_slice(&src[anchor..]);
            lit_pos = tail;
        }
        return (lit_pos, *initial_rep);
    }
    let end = src.len() - 8;

    let mut rep_offset1 = initial_rep[0] as usize;
    let mut rep_offset2 = initial_rep[1] as usize;
    let mut rep_offset3 = initial_rep[2] as usize;

    // Immediate rep[1] check on block entry (when dict/history exists at `ip0 == anchor`).
    while ip0 == anchor && ip0 < end {
        if rep_offset2 == 0 || rep_offset2 > ip0 || rep_offset2 > window_size {
            break;
        }
        let rp = ip0 - rep_offset2;
        let vp = read_u64_le(src, ip0);
        if (vp as u32) != read_u32_le(src, rp) {
            break;
        }
        let rml = 4 + count_match_u64_inline(&src[ip0 + 4..], &src[rp + 4..]);
        let hr = fast_hash_val(vp, mml_shift, mml_prime, h_shift) & ht_mask;
        htable[hr] = buf_base + ip0 as u32;
        core::mem::swap(&mut rep_offset1, &mut rep_offset2);
        sequences.push(SequenceOut {
            off_base: 1,
            lit_len: 0,
            match_len: rml as u32,
        });
        ip0 += rml;
        anchor = ip0;
    }

    if ip0 == 0 {
        ip0 = 1;
    }

    // Hoist repcode range validity once per block (mirrors C zstd_fast.c):
    // once valid (`<= ip0.min(window_size)`), `rep_offset1`/`rep_offset2` remain
    // valid as `ip0` advances, eliminating per-iteration bounds/window branches.
    let mut saved1 = 0usize;
    let mut saved2 = 0usize;
    let max_rep = ip0.min(window_size);
    if rep_offset2 > max_rep {
        saved2 = rep_offset2;
        rep_offset2 = 0;
    }
    if rep_offset1 > max_rep {
        saved1 = rep_offset1;
        rep_offset1 = 0;
    }

    'start: loop {
        let mut step = step_size;
        let mut next_step = ip0 + FAST_STEP_INCR;
        let mut ip1 = ip0 + 1;
        let mut ip2 = ip0 + step;
        let mut ip3 = ip2 + 1;

        if ip3 >= end {
            break 'start;
        }

        let mut v0 = read_u64_le(src, ip0);
        let mut v1 = read_u64_le(src, ip1);
        let mut h0 = fast_hash_val(v0, mml_shift, mml_prime, h_shift) & ht_mask;
        let mut h1 = fast_hash_val(v1, mml_shift, mml_prime, h_shift) & ht_mask;
        let mut match_v = htable[h0];

        // Match outcome: `(m_pos, r_pos, orig_pos, is_rep)`
        let hit: Option<(usize, usize, usize, bool)> = loop {
            // Load repcode candidate at `ip2` unconditionally (`ip2 - rep_offset1` is
            // always in `0..end`, even when `rep_offset1 == 0`).
            let rpos2 = ip2 - rep_offset1;
            let rval = read_u32_le(src, rpos2);
            let v2_lo = read_u32_le(src, ip2);

            let cur_v0 = buf_base + ip0 as u32;
            htable[h0] = cur_v0;

            // 1. Check rep[0] at `ip2` (always `>= anchor + 2 > anchor`).
            if rep_offset1 > 0 && v2_lo == rval {
                htable[h1] = buf_base + ip1 as u32;
                break Some((ip2, rpos2, ip0, true));
            }

            // 2. Check hash match at `ip0` with branchless `cmov` index selection.
            let dist0 = cur_v0.wrapping_sub(match_v);
            let max_d0 = ip0.min(window_size) as u32;
            let valid0 = dist0.wrapping_sub(1) < max_d0;
            let cand0 = if valid0 { ip0 - dist0 as usize } else { 0 };
            if read_u32_le(src, cand0) == (v0 as u32) && valid0 {
                htable[h1] = buf_base + ip1 as u32;
                break Some((ip0, cand0, ip0, false));
            }

            // Pipeline: lookup `ip1`, hash `ip2`, advance to `(ip1, ip2, ip3)`.
            match_v = htable[h1];
            let v2 = read_u64_le(src, ip2);
            h0 = h1;
            h1 = fast_hash_val(v2, mml_shift, mml_prime, h_shift) & ht_mask;

            ip0 = ip1;
            ip1 = ip2;
            ip2 = ip3;
            v0 = v1;
            v1 = v2;

            let cur_v1 = buf_base + ip0 as u32;
            htable[h0] = cur_v1;

            // 3. Check hash match at former `ip1` with branchless `cmov`.
            let dist1 = cur_v1.wrapping_sub(match_v);
            let max_d1 = ip0.min(window_size) as u32;
            let valid1 = dist1.wrapping_sub(1) < max_d1;
            let cand1 = if valid1 { ip0 - dist1 as usize } else { 0 };
            if read_u32_le(src, cand1) == (v0 as u32) && valid1 {
                if step <= 4 {
                    htable[h1] = buf_base + ip1 as u32;
                }
                break Some((ip0, cand1, ip0, false));
            }

            // Pipeline: lookup `ip2`, hash `ip3`, advance by `step`.
            match_v = htable[h1];
            let v3 = read_u64_le(src, ip2);
            h0 = h1;
            h1 = fast_hash_val(v3, mml_shift, mml_prime, h_shift) & ht_mask;

            ip0 = ip1;
            ip1 = ip2;
            ip2 = ip0 + step;
            ip3 = ip1 + step;
            v0 = v1;
            v1 = v3;

            if ip2 >= next_step {
                step += 1;
                next_step += FAST_STEP_INCR;
            }
            if ip3 >= end {
                break None;
            }
        };

        let Some((mut m_pos, mut r_pos, orig_pos, is_rep)) = hit else {
            break 'start;
        };

        let mut ml = 4usize;
        let min_pos = if is_rep { anchor + 1 } else { anchor };
        while m_pos > min_pos && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
            m_pos -= 1;
            r_pos -= 1;
            ml += 1;
        }
        ml += count_match_u64_inline(&src[m_pos + ml..], &src[r_pos + ml..]);

        copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
        let off_base = if is_rep {
            1u32
        } else {
            let real_offset = m_pos - r_pos;
            rep_offset3 = rep_offset2;
            rep_offset2 = rep_offset1;
            rep_offset1 = real_offset;
            (real_offset as u32) + 3
        };
        sequences.push(SequenceOut {
            off_base,
            lit_len: (m_pos - anchor) as u32,
            match_len: ml as u32,
        });

        let match_end = m_pos + ml;
        ip0 = match_end;
        anchor = match_end;

        if ip0 < end {
            // 2-point post-match hash updates (matching C zstd_fast.c:407-408).
            if orig_pos + 2 < end {
                let p1 = orig_pos + 2;
                let h_a =
                    fast_hash_val(read_u64_le(src, p1), mml_shift, mml_prime, h_shift) & ht_mask;
                htable[h_a] = buf_base + p1 as u32;
            }
            if match_end >= 2 && match_end - 2 < end {
                let p2 = match_end - 2;
                let h_b =
                    fast_hash_val(read_u64_le(src, p2), mml_shift, mml_prime, h_shift) & ht_mask;
                htable[h_b] = buf_base + p2 as u32;
            }

            // Immediate repcode loop (`rep[1]` when `lit_len == 0`).
            if rep_offset2 > 0 {
                while ip0 < end {
                    let r_pos = ip0 - rep_offset2;
                    let vp = read_u64_le(src, ip0);
                    if (vp as u32) != read_u32_le(src, r_pos) {
                        break;
                    }
                    let rml = 4 + count_match_u64_inline(&src[ip0 + 4..], &src[r_pos + 4..]);
                    let hr = fast_hash_val(vp, mml_shift, mml_prime, h_shift) & ht_mask;
                    htable[hr] = buf_base + ip0 as u32;
                    core::mem::swap(&mut rep_offset1, &mut rep_offset2);
                    sequences.push(SequenceOut {
                        off_base: 1,
                        lit_len: 0,
                        match_len: rml as u32,
                    });
                    ip0 += rml;
                    anchor = ip0;
                }
            }
        }
    }

    if saved1 != 0 && rep_offset1 != 0 {
        saved2 = saved1;
    }
    let final_rep = [
        (if rep_offset1 != 0 {
            rep_offset1
        } else {
            saved1
        }) as u32,
        (if rep_offset2 != 0 {
            rep_offset2
        } else {
            saved2
        }) as u32,
        rep_offset3 as u32,
    ];

    let tail = src.len() - anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&src[anchor..]);
        lit_pos += tail;
    }
    (lit_pos, final_rep)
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
///
/// Mirrors C libzstd's `ZSTD_compressBlock_doubleFast_noDict_generic`:
/// software-pipelines the 8-byte `long_table` lookup one step ahead (`hl1`/`idxl1`),
/// checks full 8-byte equality on long matches, compares match lengths on `+1`
/// long lookahead after short matches, uses branchless `cmov` index selection,
/// and hoists repcode range validity once per block.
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

    assert!(!short_table.is_empty() && !long_table.is_empty());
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

    let mut anchor = dict_len;
    let mut ip = dict_len;

    if src.len() <= dict_len + 8 {
        let tail = src.len() - anchor;
        if tail > 0 {
            lit_out[..tail].copy_from_slice(&src[anchor..]);
            lit_pos = tail;
        }
        return (lit_pos, *initial_rep);
    }
    let end = src.len() - 8;

    let mut offset_1 = initial_rep[0] as usize;
    let mut offset_2 = initial_rep[1] as usize;
    let mut offset_3 = initial_rep[2] as usize;

    // Immediate rep[1] check on block entry (when dict/history exists at `ip == anchor`).
    while ip == anchor && ip < end {
        if offset_2 == 0 || offset_2 > ip || offset_2 > window_size {
            break;
        }
        let rp = ip - offset_2;
        let vp = read_u64_le(src, ip);
        if (vp as u32) != read_u32_le(src, rp) {
            break;
        }
        let rml = 4 + count_match_u64_inline(&src[ip + 4..], &src[rp + 4..]);
        let vpos = buf_base + ip as u32;
        long_table[hash8_val(vp, long_hash_log) & long_mask] = vpos;
        short_table[fast_hash_val(vp, mml_shift, mml_prime, short_h_shift) & short_mask] = vpos;
        core::mem::swap(&mut offset_1, &mut offset_2);
        sequences.push(SequenceOut {
            off_base: 1,
            lit_len: 0,
            match_len: rml as u32,
        });
        ip += rml;
        anchor = ip;
    }

    if ip == 0 {
        ip = 1;
    }

    // Hoist repcode range validity once per block (mirrors C zstd_double_fast.c).
    let mut saved1 = 0usize;
    let mut saved2 = 0usize;
    let max_rep = ip.min(window_size);
    if offset_2 > max_rep {
        saved2 = offset_2;
        offset_2 = 0;
    }
    if offset_1 > max_rep {
        saved1 = offset_1;
        offset_1 = 0;
    }

    'start: while ip < end {
        let mut step = 1usize;
        let mut next_step = ip + DFAST_STEP_INCR;
        let mut ip1 = ip + step;
        if ip1 >= end {
            break 'start;
        }

        let mut v0 = read_u64_le(src, ip);
        let mut hl0 = hash8_val(v0, long_hash_log) & long_mask;
        let mut idxl0 = long_table[hl0];

        // Hit kind: 0 = end, 1 = rep, 2 = long, 3 = short.
        let mut hit_kind: u8 = 0;
        let mut hit_cand: usize = 0;
        let mut hit_v1: u64 = 0;
        let mut hit_hl1: usize = 0;
        let mut hit_idxl1: u32 = 0;

        loop {
            let hs0 = fast_hash_val(v0, mml_shift, mml_prime, short_h_shift) & short_mask;
            let idxs0 = short_table[hs0];
            let cur_v = buf_base + ip as u32;

            long_table[hl0] = cur_v;
            short_table[hs0] = cur_v;

            // 1. Check rep[0] at `ip + 1` (bytes `[ip+1..ip+5]` live in `(v0 >> 8) as u32`).
            let rep_pos = ip + 1 - offset_1;
            if offset_1 > 0 && read_u32_le(src, rep_pos) == ((v0 >> 8) as u32) {
                hit_kind = 1;
                hit_cand = rep_pos;
                break;
            }

            // Pipeline next position's 8-byte hash while verifying current long candidate.
            let v1 = read_u64_le(src, ip1);
            let hl1 = hash8_val(v1, long_hash_log) & long_mask;

            // 2. Check 8-byte long match with branchless `cmov` index selection.
            let max_d = ip.min(window_size) as u32;
            let ldist = cur_v.wrapping_sub(idxl0);
            let lvalid = ldist.wrapping_sub(1) < max_d;
            let lcand = if lvalid { ip - ldist as usize } else { 0 };
            if read_u64_le(src, lcand) == v0 && lvalid {
                hit_kind = 2;
                hit_cand = lcand;
                hit_hl1 = hl1;
                break;
            }

            // Pipeline next position's long-table load while verifying short candidate.
            let idxl1 = long_table[hl1];

            // 3. Check 4-byte short match with branchless `cmov`.
            let sdist = cur_v.wrapping_sub(idxs0);
            let svalid = sdist.wrapping_sub(1) < max_d;
            let scand = if svalid { ip - sdist as usize } else { 0 };
            if read_u32_le(src, scand) == (v0 as u32) && svalid {
                hit_kind = 3;
                hit_cand = scand;
                hit_v1 = v1;
                hit_hl1 = hl1;
                hit_idxl1 = idxl1;
                break;
            }

            if ip1 >= next_step {
                step += 1;
                next_step += DFAST_STEP_INCR;
            }
            ip = ip1;
            ip1 += step;
            if ip1 >= end {
                break;
            }
            v0 = v1;
            hl0 = hl1;
            idxl0 = idxl1;
        }

        if hit_kind == 0 {
            break 'start;
        }

        let (m_pos, ml, orig_ip, is_rep) = match hit_kind {
            1 => {
                let m_pos = ip + 1;
                let ml = 4 + count_match_u64_inline(&src[m_pos + 4..], &src[hit_cand + 4..]);
                copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
                sequences.push(SequenceOut {
                    off_base: 1,
                    lit_len: (m_pos - anchor) as u32,
                    match_len: ml as u32,
                });
                (m_pos, ml, ip, true)
            }
            2 => {
                let mut m_pos = ip;
                let mut r_pos = hit_cand;
                let mut ml = 8 + count_match_u64_inline(&src[m_pos + 8..], &src[r_pos + 8..]);
                while m_pos > anchor && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
                    m_pos -= 1;
                    r_pos -= 1;
                    ml += 1;
                }
                let real_offset = m_pos - r_pos;
                offset_3 = offset_2;
                offset_2 = offset_1;
                offset_1 = real_offset;
                if step < 4 {
                    long_table[hit_hl1] = buf_base + ip1 as u32;
                }
                copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
                sequences.push(SequenceOut {
                    off_base: (real_offset as u32) + 3,
                    lit_len: (m_pos - anchor) as u32,
                    match_len: ml as u32,
                });
                (m_pos, ml, ip, false)
            }
            _ => {
                let orig_ip = ip;
                let mut m_pos = orig_ip;
                let mut r_pos = hit_cand;
                let mut ml = 4 + count_match_u64_inline(&src[orig_ip + 4..], &src[r_pos + 4..]);

                // Compare pipelined 8-byte long match at `ip1` and take it only if strictly longer.
                let low1 = ip1.saturating_sub(window_size);
                let lcand1 = hit_idxl1.wrapping_sub(buf_base) as usize;
                if lcand1 >= low1 && lcand1 < ip1 && read_u64_le(src, lcand1) == hit_v1 {
                    let l1_ml = 8 + count_match_u64_inline(&src[ip1 + 8..], &src[lcand1 + 8..]);
                    if l1_ml > ml {
                        m_pos = ip1;
                        r_pos = lcand1;
                        ml = l1_ml;
                    }
                }

                while m_pos > anchor && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
                    m_pos -= 1;
                    r_pos -= 1;
                    ml += 1;
                }
                let real_offset = m_pos - r_pos;
                offset_3 = offset_2;
                offset_2 = offset_1;
                offset_1 = real_offset;
                if step < 4 {
                    long_table[hit_hl1] = buf_base + ip1 as u32;
                }
                copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
                sequences.push(SequenceOut {
                    off_base: (real_offset as u32) + 3,
                    lit_len: (m_pos - anchor) as u32,
                    match_len: ml as u32,
                });
                (m_pos, ml, orig_ip, false)
            }
        };

        let _ = is_rep;
        let match_end = m_pos + ml;
        ip = match_end;
        anchor = match_end;

        if ip < end {
            // Complementary post-match insertions (matching C zstd_double_fast.c:300-305).
            if orig_ip + 2 < end {
                let p1 = orig_ip + 2;
                let v1 = read_u64_le(src, p1);
                let vp1 = buf_base + p1 as u32;
                long_table[hash8_val(v1, long_hash_log) & long_mask] = vp1;
                short_table[fast_hash_val(v1, mml_shift, mml_prime, short_h_shift) & short_mask] =
                    vp1;
            }
            if match_end >= 2 && match_end - 2 < end {
                let p2 = match_end - 2;
                let v2 = read_u64_le(src, p2);
                long_table[hash8_val(v2, long_hash_log) & long_mask] = buf_base + p2 as u32;
            }
            if match_end >= 1 && match_end - 1 < end {
                let p3 = match_end - 1;
                let v3 = read_u64_le(src, p3);
                short_table[fast_hash_val(v3, mml_shift, mml_prime, short_h_shift) & short_mask] =
                    buf_base + p3 as u32;
            }

            // Immediate repcode loop (`rep[1]` when `lit_len == 0`).
            if offset_2 > 0 {
                while ip < end {
                    let rp = ip - offset_2;
                    let vp = read_u64_le(src, ip);
                    if (vp as u32) != read_u32_le(src, rp) {
                        break;
                    }
                    let rml = 4 + count_match_u64_inline(&src[ip + 4..], &src[rp + 4..]);
                    let vpos = buf_base + ip as u32;
                    long_table[hash8_val(vp, long_hash_log) & long_mask] = vpos;
                    short_table
                        [fast_hash_val(vp, mml_shift, mml_prime, short_h_shift) & short_mask] =
                        vpos;
                    core::mem::swap(&mut offset_1, &mut offset_2);
                    sequences.push(SequenceOut {
                        off_base: 1,
                        lit_len: 0,
                        match_len: rml as u32,
                    });
                    ip += rml;
                    anchor = ip;
                }
            }
        }
    }

    if saved1 != 0 && offset_1 != 0 {
        saved2 = saved1;
    }
    let final_rep = [
        (if offset_1 != 0 { offset_1 } else { saved1 }) as u32,
        (if offset_2 != 0 { offset_2 } else { saved2 }) as u32,
        offset_3 as u32,
    ];

    let tail = src.len() - anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&src[anchor..]);
        lit_pos += tail;
    }
    (lit_pos, final_rep)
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

    assert!(!htable.is_empty());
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
            if match_end >= 2 && match_end - 2 < end {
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

    assert!(!short_table.is_empty() && !long_table.is_empty());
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
