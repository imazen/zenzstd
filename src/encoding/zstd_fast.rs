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

/// Compile-time specialized hash for `min_match` 4, 5, 6, or 7 from an already-loaded `u64`.
#[inline(always)]
fn fast_hash_val<const MML: u32>(val: u64, hash_log: u32) -> usize {
    match MML {
        5 => ((val << 24).wrapping_mul(PRIME_5) >> (64 - hash_log)) as usize,
        6 => ((val << 16).wrapping_mul(PRIME_6) >> (64 - hash_log)) as usize,
        7 => ((val << 8).wrapping_mul(PRIME_7) >> (64 - hash_log)) as usize,
        _ => ((val as u32).wrapping_mul(PRIME_4) >> (32 - hash_log)) as usize,
    }
}

/// Search strength shift for linear miss-step acceleration:
/// `step = ((pos - anchor) >> SEARCH_STRENGTH) + 1`.
const SEARCH_STRENGTH: u32 = 6;

// ---------------------------------------------------------------------------
// Fast strategy (levels 1-2)
// ---------------------------------------------------------------------------

/// Fast strategy core, const-specialized on hash key length `MML` (4..=7).
/// Writes literals into persistent never-shrinking `literals` (returning `(lit_len, final_rep)`)
/// to eliminate per-block `memset` and short-run `libc::memmove` calls.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compress_fast_core<const MML: u32>(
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

    let hash_log = htable.len().ilog2();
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
        let hr = fast_hash_val::<MML>(vp, hash_log) & ht_mask;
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

        // 1. Check rep[0] at `pos + 1` (always `> anchor`, matching libzstd's
        //    `ZSTD_compressBlock_fast`; bytes `[pos+1..pos+5]` are already in `v >> 8`).
        if pos + 1 < end {
            let rep0 = rep.rep[0] as usize;
            if rep0 > 0 && rep0 <= pos + 1 && rep0 <= window_size {
                let ref_pos = pos + 1 - rep0;
                if read_u32_le(src, ref_pos) == ((v >> 8) as u32) {
                    let mut m_pos = pos + 1;
                    let mut r_pos = ref_pos;
                    let mut rml = 4 + count_match_u64_inline(&src[m_pos + 4..], &src[r_pos + 4..]);
                    let min_pos = anchor + 1;
                    while m_pos > min_pos && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
                        m_pos -= 1;
                        r_pos -= 1;
                        rml += 1;
                    }
                    let h0 = fast_hash_val::<MML>(v, hash_log) & ht_mask;
                    htable[h0] = cur_vpos;
                    copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
                    // `m_pos >= anchor + 1` so `lit_len >= 1`: rep[0] stays at front.
                    sequences.push(SequenceOut {
                        off_base: 1,
                        lit_len: (m_pos - anchor) as u32,
                        match_len: rml as u32,
                    });
                    let match_end = m_pos + rml;
                    if step_size < 4 && match_end >= 2 && match_end - 2 < end {
                        let p2 = match_end - 2;
                        let h = fast_hash_val::<MML>(read_u64_le(src, p2), hash_log) & ht_mask;
                        htable[h] = buf_base + p2 as u32;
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
                        let hr = fast_hash_val::<MML>(vp, hash_log) & ht_mask;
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
            }
        }

        // 2. Hash lookup + insert at `pos` using already-loaded `v`.
        let h0 = fast_hash_val::<MML>(v, hash_log) & ht_mask;
        let mp_v = htable[h0];
        htable[h0] = cur_vpos;

        let dist = cur_vpos.wrapping_sub(mp_v);
        if dist.wrapping_sub(1) < max_dist {
            let mp = pos - dist as usize;
            if read_u32_le(src, mp) == cur4 {
                let mut m_pos = pos;
                let mut ref_pos = mp;
                let mut ml = 4 + count_match_u64_inline(&src[pos + 4..], &src[mp + 4..]);
                // Backward match extension up to `anchor` (offset `m_pos - ref_pos` stays constant).
                while m_pos > anchor && ref_pos > 0 && src[m_pos - 1] == src[ref_pos - 1] {
                    m_pos -= 1;
                    ref_pos -= 1;
                    ml += 1;
                }
                let real_offset = (m_pos - ref_pos) as u32;
                copy_lits_wild(src, anchor, m_pos, lit_out, &mut lit_pos);
                rep.rep[2] = rep.rep[1];
                rep.rep[1] = rep.rep[0];
                rep.rep[0] = real_offset;
                sequences.push(SequenceOut {
                    off_base: real_offset + 3,
                    lit_len: (m_pos - anchor) as u32,
                    match_len: ml as u32,
                });

                let match_end = m_pos + ml;
                // Fast post-match hash updates (skipped on aggressive `--fast` steps).
                if step_size == 1 && m_pos + 2 < end {
                    let p1 = m_pos + 2;
                    let h_a = fast_hash_val::<MML>(read_u64_le(src, p1), hash_log) & ht_mask;
                    htable[h_a] = buf_base + p1 as u32;
                }
                if step_size < 4 && match_end >= 2 && match_end - 2 < end {
                    let p2 = match_end - 2;
                    let h_b = fast_hash_val::<MML>(read_u64_le(src, p2), hash_log) & ht_mask;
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
                    let hr = fast_hash_val::<MML>(vp, hash_log) & ht_mask;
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

#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn compress_fast_m4(
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    compress_fast_core::<4>(
        src,
        dict_len,
        buf_base,
        params,
        htable,
        initial_rep,
        literals,
        sequences,
    )
}

#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn compress_fast_m5(
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    compress_fast_core::<5>(
        src,
        dict_len,
        buf_base,
        params,
        htable,
        initial_rep,
        literals,
        sequences,
    )
}

#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn compress_fast_m6(
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    compress_fast_core::<6>(
        src,
        dict_len,
        buf_base,
        params,
        htable,
        initial_rep,
        literals,
        sequences,
    )
}

#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn compress_fast_m7(
    src: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    compress_fast_core::<7>(
        src,
        dict_len,
        buf_base,
        params,
        htable,
        initial_rep,
        literals,
        sequences,
    )
}

/// Fast strategy writing directly into reusable caller buffers with epoch base `buf_base` (`>= 1`).
/// Returns `(lit_len, final_rep)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_fast_dict_ext_into(
    combined: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    htable: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    match params.min_match {
        5 => compress_fast_m5(
            combined,
            dict_len,
            buf_base,
            params,
            htable,
            initial_rep,
            literals,
            sequences,
        ),
        6 => compress_fast_m6(
            combined,
            dict_len,
            buf_base,
            params,
            htable,
            initial_rep,
            literals,
            sequences,
        ),
        7.. => compress_fast_m7(
            combined,
            dict_len,
            buf_base,
            params,
            htable,
            initial_rep,
            literals,
            sequences,
        ),
        _ => compress_fast_m4(
            combined,
            dict_len,
            buf_base,
            params,
            htable,
            initial_rep,
            literals,
            sequences,
        ),
    }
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

/// DFast strategy core, const-specialized on short-hash key length `MML` (4..=7).
/// Writes literals into persistent never-shrinking `literals` (returning `(lit_len, final_rep)`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compress_dfast_core<const MML: u32>(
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

    let short_hash_log = short_table.len().ilog2();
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
        short_table[fast_hash_val::<MML>(vp, short_hash_log) & short_mask] = vpos;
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

        let sh = fast_hash_val::<MML>(v, short_hash_log) & short_mask;
        let sp_v = short_table[sh];
        short_table[sh] = cur_vpos;

        // 1. Check rep[0] at `pos + 1` (always valid because `pos + 1 > anchor`).
        let mut matched = false;
        let mut m_pos = 0usize;
        let mut r_pos = 0usize;
        let mut is_rep = false;

        if pos + 1 < end {
            let rep0 = rep.rep[0] as usize;
            if rep0 > 0 && rep0 <= pos + 1 && rep0 <= window_size {
                let rp = pos + 1 - rep0;
                // Bytes [pos+1..pos+5] live directly in `(v >> 8) as u32`!
                if read_u32_le(src, rp) == ((v >> 8) as u32) {
                    matched = true;
                    is_rep = true;
                    m_pos = pos + 1;
                    r_pos = rp;
                }
            }
        }

        // 2. Check long (8-byte hash) candidate first; on hit, skip short candidate.
        if !matched {
            let ldist = cur_vpos.wrapping_sub(lp_v);
            let sdist = cur_vpos.wrapping_sub(sp_v);
            if ldist.wrapping_sub(1) < max_dist && read_u32_le(src, pos - ldist as usize) == cur4 {
                matched = true;
                m_pos = pos;
                r_pos = pos - ldist as usize;
            } else if sdist.wrapping_sub(1) < max_dist
                && read_u32_le(src, pos - sdist as usize) == cur4
            {
                // Short match hit: peek `pos + 1` in the long table for a better 8-byte match.
                matched = true;
                m_pos = pos;
                r_pos = pos - sdist as usize;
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
                        m_pos = pos + 1;
                        r_pos = pos + 1 - ldist1 as usize;
                    }
                }
            }
        }

        if matched {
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
                short_table[fast_hash_val::<MML>(v1, short_hash_log) & short_mask] = vp1;
            }
            if match_end >= 2 && match_end - 2 < end {
                let p2 = match_end - 2;
                let v2 = read_u64_le(src, p2);
                let vp2 = buf_base + p2 as u32;
                long_table[hash8_val(v2, long_hash_log) & long_mask] = vp2;
                short_table[fast_hash_val::<MML>(v2, short_hash_log) & short_mask] = vp2;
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
                short_table[fast_hash_val::<MML>(vp, short_hash_log) & short_mask] = vpos;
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

#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn compress_dfast_m4(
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
    compress_dfast_core::<4>(
        src,
        dict_len,
        buf_base,
        params,
        short_table,
        long_table,
        initial_rep,
        literals,
        sequences,
    )
}

#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn compress_dfast_m5(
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
    compress_dfast_core::<5>(
        src,
        dict_len,
        buf_base,
        params,
        short_table,
        long_table,
        initial_rep,
        literals,
        sequences,
    )
}

#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn compress_dfast_m6(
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
    compress_dfast_core::<6>(
        src,
        dict_len,
        buf_base,
        params,
        short_table,
        long_table,
        initial_rep,
        literals,
        sequences,
    )
}

#[cfg_attr(feature = "simd", archmage::autoversion)]
#[cfg_attr(not(feature = "simd"), inline(never))]
#[allow(clippy::too_many_arguments)]
fn compress_dfast_m7(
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
    compress_dfast_core::<7>(
        src,
        dict_len,
        buf_base,
        params,
        short_table,
        long_table,
        initial_rep,
        literals,
        sequences,
    )
}

/// DFast strategy writing directly into reusable caller buffers with epoch base `buf_base` (`>= 1`).
/// Returns `(lit_len, final_rep)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_dfast_dict_ext_into(
    combined: &[u8],
    dict_len: usize,
    buf_base: u32,
    params: &CompressionParams,
    short_table: &mut [u32],
    long_table: &mut [u32],
    initial_rep: &[u32; 3],
    literals: &mut Vec<u8>,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, [u32; 3]) {
    match params.min_match {
        5 => compress_dfast_m5(
            combined,
            dict_len,
            buf_base,
            params,
            short_table,
            long_table,
            initial_rep,
            literals,
            sequences,
        ),
        6 => compress_dfast_m6(
            combined,
            dict_len,
            buf_base,
            params,
            short_table,
            long_table,
            initial_rep,
            literals,
            sequences,
        ),
        7.. => compress_dfast_m7(
            combined,
            dict_len,
            buf_base,
            params,
            short_table,
            long_table,
            initial_rep,
            literals,
            sequences,
        ),
        _ => compress_dfast_m4(
            combined,
            dict_len,
            buf_base,
            params,
            short_table,
            long_table,
            initial_rep,
            literals,
            sequences,
        ),
    }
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
