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
use core::cell::Cell;

use super::compress_params::CompressionParams;
use super::hash::{PRIME_4, PRIME_5, PRIME_6, PRIME_7, PRIME_8, hash8};
use super::match_state::{
    CompressedBlock, RepCodes, SequenceOut, prefill_hash_table_ext, restore_hoisted_rep,
};

/// Fast inline 8-byte XOR match length counter (used by attached-dict helpers
/// and block-entry repcode checks).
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

/// Out-of-line tail for matches longer than 16 bytes (keeps hot Fast/DFast loops
/// compact and I-cache friendly).
#[inline(never)]
fn count_match_long(src: &[u8], ip: usize, m: usize) -> usize {
    count_match_u64_inline(&src[ip..], &src[m..])
}

/// Inline 2-word (16-byte) match length counter for `m < ip` within `src`:
/// checks one combined bounds guard covering both 16-byte loads, resolving >90%
/// of Fast/DFast matches inline without building slices or loop setup.
#[inline(always)]
fn count_match_behind(src: &[u8], ip: usize, m: usize) -> usize {
    let (ip, m) = (ip & (u32::MAX as usize), m & (u32::MAX as usize));
    if m < ip
        && let Some(a) = src.get(ip..ip + 16).and_then(<[u8]>::first_chunk::<16>)
        && let Some(b) = src.get(m..m + 16).and_then(<[u8]>::first_chunk::<16>)
    {
        let d0 = u64::from_le_bytes(a[0..8].try_into().unwrap())
            ^ u64::from_le_bytes(b[0..8].try_into().unwrap());
        if d0 != 0 {
            return (d0.trailing_zeros() >> 3) as usize;
        }
        let d1 = u64::from_le_bytes(a[8..16].try_into().unwrap())
            ^ u64::from_le_bytes(b[8..16].try_into().unwrap());
        if d1 != 0 {
            return 8 + (d1.trailing_zeros() >> 3) as usize;
        }
    }
    count_match_long(src, ip, m)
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

/// Inline 4-byte little-endian load (`pos` masked to `u32` so LLVM proves `pos + 4` cannot overflow).
#[inline(always)]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    let pos = pos & (u32::MAX as usize);
    u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap())
}

/// Inline 8-byte little-endian load (`pos` masked to `u32` so LLVM proves `pos + 8` cannot overflow).
#[inline(always)]
fn read_u64_le(src: &[u8], pos: usize) -> u64 {
    let pos = pos & (u32::MAX as usize);
    u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap())
}

/// Fallible 8-byte LE load combining the DFast loop exit test (`pos <= src.len() - 8`)
/// with the slice bounds check.
#[inline(always)]
fn try_load64(src: &[u8], pos: usize) -> Option<u64> {
    let pos = pos & (u32::MAX as usize);
    src.get(pos..pos + 8)
        .and_then(<[u8]>::first_chunk::<8>)
        .map(|w| u64::from_le_bytes(*w))
}

/// 9-byte probe window at `at` (covering `at..at+8` and `at+1..at+9`) while
/// `at + 1 < src.len() - 8` (`at + 10 <= src.len()`): combines the Fast loop
/// exit test with the bounds check for both adjacent 8-byte words.
#[inline(always)]
fn probe_window(src: &[u8], at: usize) -> Option<&[u8; 9]> {
    let at = at & (u32::MAX as usize);
    src.get(at..at + 10).and_then(<[u8]>::first_chunk::<9>)
}

/// Two 9-byte probe windows at `at` and `at + gap` under a single bounds check.
#[inline(always)]
fn probe_pair(src: &[u8], at: usize, gap: usize) -> Option<(&[u8; 9], &[u8; 9])> {
    let (at, gap) = (at & (u32::MAX as usize), gap & (u32::MAX as usize));
    let pair = src.get(at..at + gap + 10)?;
    match (
        pair.first_chunk::<9>(),
        pair.get(gap..).and_then(<[u8]>::first_chunk::<9>),
    ) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => None,
    }
}

/// Extract the LE `u64` at byte offset `OFF` (`0` or `1`) of a 9-byte probe window.
#[inline(always)]
fn window_word<const OFF: usize>(w: &[u8; 9]) -> u64 {
    u64::from_le_bytes(w[OFF..OFF + 8].try_into().unwrap())
}

/// Stand-in words whose byte 0 has opposite parity to the compared word so an
/// out-of-history candidate selected via `select_unpredictable` never matches.
const DUMMIES: [[u8; 8]; 2] = [
    [0x13, 0x35, 0x57, 0x79, 0x9b, 0xbd, 0xdf, 0xf1],
    [0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0],
];

/// Branchless single-test 4-byte candidate check for `Fast` when `history` starts
/// at the window floor (`at = cand_v.wrapping_sub(base)`). Clamping `at` into
/// `0..=history.len() - 4` eliminates the load bounds check while folding both
/// validity and 4-byte equality into one branch.
#[inline(always)]
fn matches32_clamped(history: &[u8], at: u32, word: u32) -> bool {
    let at = at as usize;
    let Some(limit) = history.len().checked_sub(4) else {
        return false;
    };
    let clamped = at.min(limit);
    let bytes = history[clamped..]
        .first_chunk::<4>()
        .copied()
        .unwrap_or_default();
    let diff = u32::from_le_bytes(bytes) ^ word;
    (diff as usize | (at ^ clamped)) == 0
}

/// Guaranteed-branchless (`cmov`) N-byte candidate check via `select_unpredictable`
/// so LLVM never splits stale-entry checks into mispredicted branches on filling tables.
#[inline(always)]
fn matches_cmov<const N: usize>(history: &[u8], at: u32, word: &[u8; N]) -> bool {
    let at = at as usize;
    let cand = at
        .checked_add(N)
        .and_then(|end| history.get(at..end))
        .and_then(<[u8]>::first_chunk::<N>);
    let dummy: &[u8; N] = DUMMIES[usize::from(word[0] & 1)][..N].try_into().unwrap();
    let picked = core::hint::select_unpredictable(cand.is_some(), cand.unwrap_or(dummy), dummy);
    *picked == *word
}

/// Hash 8 bytes directly from an already-loaded LE `u64`.
#[inline(always)]
fn hash8_val(val: u64, hash_log: u32) -> usize {
    (val.wrapping_mul(PRIME_8) >> (64 - hash_log)) as usize
}

/// Const-specialized 8-byte hash (`HL != 0` compiles shift to an immediate).
#[inline(always)]
fn hash8_const<const HL: u32>(val: u64, long_h_shift: u32) -> usize {
    let shift = if HL == 0 { long_h_shift } else { 64 - HL };
    (val.wrapping_mul(PRIME_8) >> shift) as usize
}

/// Precomputed `(shift, prime)` for `fast_hash_val` from `min_match` (4..=7).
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

/// Const-specialized hash (`MLS`/`HLOG` non-zero compile shifts and primes to immediates,
/// freeing 3-4 registers inside the Fast and DFast hot loops).
#[inline(always)]
fn hash_const<const MLS: u32, const HLOG: u32>(
    val: u64,
    mml_shift: u32,
    mml_prime: u64,
    h_shift: u32,
) -> usize {
    let shift = if HLOG == 0 { h_shift } else { 64 - HLOG };
    match MLS {
        4 => ((val as u32).wrapping_mul(PRIME_4) >> (shift - 32)) as usize,
        5 => ((val << 24).wrapping_mul(PRIME_5) >> shift) as usize,
        6 => ((val << 16).wrapping_mul(PRIME_6) >> shift) as usize,
        7 => ((val << 8).wrapping_mul(PRIME_7) >> shift) as usize,
        _ => ((val << mml_shift).wrapping_mul(mml_prime) >> shift) as usize,
    }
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

/// Core 2-way pipelined Fast loop (`ZSTD_compressBlock_fast_noDict_generic`).
///
/// When `MLS`/`HLOG` are non-zero and `IN_PREFIX` is true, hash shifts, primes,
/// and table masks become compile-time immediates and `window_size` drops out
/// of the inner loop entirely. Returns `(anchor, lit_pos, [rep1, rep2, rep3])`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compress_fast_core<const MLS: u32, const HLOG: u32, const IN_PREFIX: bool>(
    src: &[u8],
    mut anchor: usize,
    mut ip0: usize,
    base: u32,
    window_size: usize,
    step_size: usize,
    mml_shift: u32,
    mml_prime: u64,
    h_shift: u32,
    htable: &mut [u32],
    mut rep_offset1: usize,
    mut rep_offset2: usize,
    mut rep_offset3: usize,
    lit_out: &mut [u8],
    mut lit_pos: usize,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, usize, [usize; 3]) {
    let htable = if HLOG == 0 {
        htable
    } else {
        &mut htable[..1usize << HLOG]
    };
    let mask = if HLOG == 0 {
        htable.len().wrapping_sub(1)
    } else {
        (1usize << HLOG) - 1
    };
    assert!(!htable.is_empty() && htable.len() > mask);
    let table = Cell::from_mut(htable).as_slice_of_cells();
    let end = src.len().saturating_sub(8);

    'start: loop {
        let mut step = step_size;
        let mut next_step = ip0 + FAST_STEP_INCR;
        let mut ip2 = ip0 + step;

        let Some((mut w0, mut w2)) = probe_pair(src, ip0, step) else {
            break 'start;
        };

        let mut cand0_v = table
            [hash_const::<MLS, HLOG>(window_word::<0>(w0), mml_shift, mml_prime, h_shift) & mask]
            .replace(base + ip0 as u32);
        let mut cand1_v = table
            [hash_const::<MLS, HLOG>(window_word::<1>(w0), mml_shift, mml_prime, h_shift) & mask]
            .replace(base + ip0 as u32 + 1);

        let orig_pos;
        let mut m_pos;
        let mut r_pos;
        let is_rep;

        loop {
            // 1. Check rep[0] at `ip2` (always `>= anchor + 2 > anchor`).
            let rpos2 = ip2 - rep_offset1;
            let rval = read_u32_le(src, rpos2);
            if rep_offset1 > 0 && (window_word::<0>(w2) as u32) == rval {
                orig_pos = ip0;
                m_pos = ip2;
                r_pos = rpos2;
                is_rep = true;
                break;
            }

            // 2. Check hash match at `ip0`.
            let word0 = window_word::<0>(w0) as u32;
            let hit0 = if IN_PREFIX {
                let at0 = cand0_v.wrapping_sub(base);
                if matches32_clamped(src, at0, word0) {
                    debug_assert!(
                        (at0 as usize) < ip0,
                        "IN_PREFIX Fast hit0 at0={at0} >= ip0={ip0}"
                    );
                    Some(at0 as usize)
                } else {
                    None
                }
            } else {
                let cur_v0 = base + ip0 as u32;
                let dist0 = cur_v0.wrapping_sub(cand0_v);
                let max_d0 = ip0.min(window_size) as u32;
                let valid0 = dist0.wrapping_sub(1) < max_d0;
                let c0 = if valid0 { ip0 - dist0 as usize } else { 0 };
                if read_u32_le(src, c0) == word0 && valid0 {
                    Some(c0)
                } else {
                    None
                }
            };
            if let Some(c0) = hit0 {
                orig_pos = ip0;
                m_pos = ip0;
                r_pos = c0;
                is_rep = false;
                break;
            }

            // 3. Check hash match at `ip0 + 1`.
            let word1 = window_word::<1>(w0) as u32;
            let hit1 = if IN_PREFIX {
                let at1 = cand1_v.wrapping_sub(base);
                if matches32_clamped(src, at1, word1) {
                    debug_assert!(
                        (at1 as usize) < ip0 + 1,
                        "IN_PREFIX Fast hit1 at1={at1} >= ip0+1={}",
                        ip0 + 1
                    );
                    Some(at1 as usize)
                } else {
                    None
                }
            } else {
                let cur_v1 = base + (ip0 + 1) as u32;
                let dist1 = cur_v1.wrapping_sub(cand1_v);
                let max_d1 = (ip0 + 1).min(window_size) as u32;
                let valid1 = dist1.wrapping_sub(1) < max_d1;
                let c1 = if valid1 { ip0 + 1 - dist1 as usize } else { 0 };
                if read_u32_le(src, c1) == word1 && valid1 {
                    Some(c1)
                } else {
                    None
                }
            };
            if let Some(c1) = hit1 {
                ip0 += 1;
                orig_pos = ip0;
                m_pos = ip0;
                r_pos = c1;
                is_rep = false;
                if step <= 4 {
                    table[hash_const::<MLS, HLOG>(
                        window_word::<0>(w2),
                        mml_shift,
                        mml_prime,
                        h_shift,
                    ) & mask]
                        .set(base + ip2 as u32);
                }
                break;
            }

            // Advance by `step` and fetch next 9-byte window + hash pair.
            ip0 = ip2;
            w0 = w2;
            ip2 = ip0 + step;
            if ip2 >= next_step {
                step += 1;
                next_step += FAST_STEP_INCR;
            }
            match probe_window(src, ip2) {
                Some(w) => w2 = w,
                None => break 'start,
            }
            cand0_v =
                table[hash_const::<MLS, HLOG>(window_word::<0>(w0), mml_shift, mml_prime, h_shift)
                    & mask]
                    .replace(base + ip0 as u32);
            cand1_v =
                table[hash_const::<MLS, HLOG>(window_word::<1>(w0), mml_shift, mml_prime, h_shift)
                    & mask]
                    .replace(base + ip0 as u32 + 1);
        }

        let mut ml = 4usize;
        let min_pos = if is_rep { anchor + 1 } else { anchor };
        while m_pos > min_pos && r_pos > 0 && src[m_pos - 1] == src[r_pos - 1] {
            m_pos -= 1;
            r_pos -= 1;
            ml += 1;
        }
        ml += count_match_behind(src, m_pos + ml, r_pos + ml);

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
                    hash_const::<MLS, HLOG>(read_u64_le(src, p1), mml_shift, mml_prime, h_shift)
                        & mask;
                table[h_a].set(base + p1 as u32);
            }
            // Load 8 bytes at `ip0 - 2`: hashes `ip0 - 2` and supplies the first
            // 4 bytes at `ip0` in `(back2 >> 16) as u32` for the repcode check.
            let back2 = read_u64_le(src, ip0 - 2);
            let h_b = hash_const::<MLS, HLOG>(back2, mml_shift, mml_prime, h_shift) & mask;
            table[h_b].set(base + (ip0 - 2) as u32);

            // Immediate repcode loop (`rep[1]` when `lit_len == 0`).
            if rep_offset2 > 0 {
                let mut cur4 = (back2 >> 16) as u32;
                loop {
                    let r_pos = ip0 - rep_offset2;
                    if cur4 != read_u32_le(src, r_pos) {
                        break;
                    }
                    let rml = 4 + count_match_behind(src, ip0 + 4, r_pos + 4);
                    let hr = hash_const::<MLS, HLOG>(
                        read_u64_le(src, ip0),
                        mml_shift,
                        mml_prime,
                        h_shift,
                    ) & mask;
                    table[hr].set(base + ip0 as u32);
                    core::mem::swap(&mut rep_offset1, &mut rep_offset2);
                    sequences.push(SequenceOut {
                        off_base: 1,
                        lit_len: 0,
                        match_len: rml as u32,
                    });
                    ip0 += rml;
                    anchor = ip0;
                    if ip0 >= end {
                        break;
                    }
                    cur4 = read_u32_le(src, ip0);
                }
            }
        }
    }

    (anchor, lit_pos, [rep_offset1, rep_offset2, rep_offset3])
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn compress_fast_v3<const MLS: u32, const HLOG: u32, const IN_PREFIX: bool>(
    _token: archmage::X64V3Token,
    src: &[u8],
    anchor: usize,
    ip0: usize,
    base: u32,
    window_size: usize,
    step_size: usize,
    mml_shift: u32,
    mml_prime: u64,
    h_shift: u32,
    htable: &mut [u32],
    rep_offset1: usize,
    rep_offset2: usize,
    rep_offset3: usize,
    lit_out: &mut [u8],
    lit_pos: usize,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, usize, [usize; 3]) {
    compress_fast_core::<MLS, HLOG, IN_PREFIX>(
        src,
        anchor,
        ip0,
        base,
        window_size,
        step_size,
        mml_shift,
        mml_prime,
        h_shift,
        htable,
        rep_offset1,
        rep_offset2,
        rep_offset3,
        lit_out,
        lit_pos,
        sequences,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn compress_fast_scalar<const MLS: u32, const HLOG: u32, const IN_PREFIX: bool>(
    src: &[u8],
    anchor: usize,
    ip0: usize,
    base: u32,
    window_size: usize,
    step_size: usize,
    mml_shift: u32,
    mml_prime: u64,
    h_shift: u32,
    htable: &mut [u32],
    rep_offset1: usize,
    rep_offset2: usize,
    rep_offset3: usize,
    lit_out: &mut [u8],
    lit_pos: usize,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, usize, [usize; 3]) {
    compress_fast_core::<MLS, HLOG, IN_PREFIX>(
        src,
        anchor,
        ip0,
        base,
        window_size,
        step_size,
        mml_shift,
        mml_prime,
        h_shift,
        htable,
        rep_offset1,
        rep_offset2,
        rep_offset3,
        lit_out,
        lit_pos,
        sequences,
    )
}

/// Fast strategy writing directly into persistent caller buffers with epoch base
/// `buf_base` (`>= 1`), returning `(lit_len, final_rep)`.
///
/// Mirrors C libzstd's 2-way pipelined `ZSTD_compressBlock_fast_noDict_generic`,
/// dispatching hot `(min_match, hash_log)` tuples to dedicated out-of-line
/// const-specialized kernels on native x86_64/aarch64 (keeping WASM single-kernel).
#[inline(never)]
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
    let hlog = htable.len().ilog2();
    let h_shift = 64 - hlog;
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
    let rep_offset3 = initial_rep[2] as usize;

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

    // Hoist repcode range validity once per block (mirrors C zstd_fast.c).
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

    // Slice to the window floor once per block when all active repcodes and the
    // block itself lie within `[low_pos, src.len())`, removing `window_size` from
    // the inner search loop.
    let low_pos = src.len().saturating_sub(window_size);
    let in_prefix = low_pos <= anchor && rep_offset1.max(rep_offset2) <= ip0 - low_pos;
    let (win_src, win_anchor, win_ip0, win_base) = if in_prefix {
        (
            &src[low_pos..],
            anchor - low_pos,
            ip0 - low_pos,
            buf_base + low_pos as u32,
        )
    } else {
        (src, anchor, ip0, buf_base)
    };
    let exact_pow2 = htable.len() == (1usize << hlog);
    let mml = params.min_match;

    let (end_anchor, end_lit_pos, [r1, r2, r3]) = {
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use archmage::SimdToken;
            if let Some(tok) = archmage::X64V3Token::summon() {
                macro_rules! run_v3 {
                    ($m:literal, $h:literal, $p:literal) => {
                        compress_fast_v3::<$m, $h, $p>(
                            tok,
                            win_src,
                            win_anchor,
                            win_ip0,
                            win_base,
                            window_size,
                            step_size,
                            mml_shift,
                            mml_prime,
                            h_shift,
                            htable,
                            rep_offset1,
                            rep_offset2,
                            rep_offset3,
                            lit_out,
                            lit_pos,
                            sequences,
                        )
                    };
                }
                if in_prefix && exact_pow2 {
                    match (mml, hlog) {
                        (6, 13) => run_v3!(6, 13, true),
                        (7, 14) => run_v3!(7, 14, true),
                        (6, 16) => run_v3!(6, 16, true),
                        (5, 15) => run_v3!(5, 15, true),
                        _ => run_v3!(0, 0, true),
                    }
                } else {
                    run_v3!(0, 0, false)
                }
            } else {
                compress_fast_scalar::<0, 0, false>(
                    win_src,
                    win_anchor,
                    win_ip0,
                    win_base,
                    window_size,
                    step_size,
                    mml_shift,
                    mml_prime,
                    h_shift,
                    htable,
                    rep_offset1,
                    rep_offset2,
                    rep_offset3,
                    lit_out,
                    lit_pos,
                    sequences,
                )
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            macro_rules! run_sc {
                ($m:literal, $h:literal, $p:literal) => {
                    compress_fast_scalar::<$m, $h, $p>(
                        win_src,
                        win_anchor,
                        win_ip0,
                        win_base,
                        window_size,
                        step_size,
                        mml_shift,
                        mml_prime,
                        h_shift,
                        htable,
                        rep_offset1,
                        rep_offset2,
                        rep_offset3,
                        lit_out,
                        lit_pos,
                        sequences,
                    )
                };
            }
            if in_prefix && exact_pow2 {
                match (mml, hlog) {
                    (6, 13) => run_sc!(6, 13, true),
                    (7, 14) => run_sc!(7, 14, true),
                    (6, 16) => run_sc!(6, 16, true),
                    (5, 15) => run_sc!(5, 15, true),
                    _ => run_sc!(0, 0, true),
                }
            } else {
                run_sc!(0, 0, false)
            }
        }
        #[cfg(not(any(
            all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64"
        )))]
        {
            let _ = (exact_pow2, mml);
            compress_fast_scalar::<0, 0, false>(
                win_src,
                win_anchor,
                win_ip0,
                win_base,
                window_size,
                step_size,
                mml_shift,
                mml_prime,
                h_shift,
                htable,
                rep_offset1,
                rep_offset2,
                rep_offset3,
                lit_out,
                lit_pos,
                sequences,
            )
        }
    };

    lit_pos = end_lit_pos;
    let final_rep = restore_hoisted_rep(initial_rep, sequences, r1, r2, r3, saved1, saved2);

    let tail = win_src.len() - end_anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&win_src[end_anchor..]);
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

/// Core software-pipelined DFast loop (`ZSTD_compressBlock_doubleFast_noDict_generic`).
///
/// When `MLS`/`HL`/`HS` are non-zero and `IN_PREFIX` is true, hash shifts,
/// primes, and table masks compile to immediates, `&Cell<u32>` slot pointers
/// avoid re-indexing on writes, and `window_size` drops out of the inner loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compress_dfast_core<const MLS: u32, const HL: u32, const HS: u32, const IN_PREFIX: bool>(
    src: &[u8],
    mut anchor: usize,
    mut ip: usize,
    base: u32,
    window_size: usize,
    mml_shift: u32,
    mml_prime: u64,
    short_h_shift: u32,
    long_h_shift: u32,
    short_table: &mut [u32],
    long_table: &mut [u32],
    mut offset_1: usize,
    mut offset_2: usize,
    mut offset_3: usize,
    lit_out: &mut [u8],
    mut lit_pos: usize,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, usize, [usize; 3]) {
    let long_table = if HL == 0 {
        long_table
    } else {
        &mut long_table[..1usize << HL]
    };
    let short_table = if HS == 0 {
        short_table
    } else {
        &mut short_table[..1usize << HS]
    };
    let lmask = if HL == 0 {
        long_table.len().wrapping_sub(1)
    } else {
        (1usize << HL) - 1
    };
    let smask = if HS == 0 {
        short_table.len().wrapping_sub(1)
    } else {
        (1usize << HS) - 1
    };
    assert!(
        !long_table.is_empty()
            && long_table.len() > lmask
            && !short_table.is_empty()
            && short_table.len() > smask
    );
    let ltable = Cell::from_mut(long_table).as_slice_of_cells();
    let stable = Cell::from_mut(short_table).as_slice_of_cells();
    let end = src.len().saturating_sub(8);

    let Some(mut v0) = try_load64(src, ip) else {
        return (anchor, lit_pos, [offset_1, offset_2, offset_3]);
    };
    let mut slot_l0 = &ltable[hash8_const::<HL>(v0, long_h_shift) & lmask];

    'start: loop {
        let mut step = 1usize;
        let mut next_step = ip + DFAST_STEP_INCR;
        let mut ip1 = ip + 1;
        let Some(mut v1) = try_load64(src, ip1) else {
            break 'start;
        };
        let mut idxl0 = slot_l0.get();

        // Hit kind: 1 = rep, 2 = long, 3 = short.
        let hit_kind: u8;
        let hit_cand: usize;
        let mut hit_slot_l1 = slot_l0;
        let mut hit_idxl1: u32 = 0;

        loop {
            let cur_v = base + ip as u32;
            let slot_s0 =
                &stable[hash_const::<MLS, HS>(v0, mml_shift, mml_prime, short_h_shift) & smask];
            let idxs0 = slot_s0.replace(cur_v);
            slot_l0.set(cur_v);

            // 1. Check rep[0] at `ip + 1` (bytes `[ip+1..ip+5]` live in `(v0 >> 8) as u32`).
            let rep_pos = ip + 1 - offset_1;
            if offset_1 > 0 && read_u32_le(src, rep_pos) == ((v0 >> 8) as u32) {
                hit_kind = 1;
                hit_cand = rep_pos;
                break;
            }

            // Pipeline next position's 8-byte slot while verifying current long candidate.
            let slot_l1 = &ltable[hash8_const::<HL>(v1, long_h_shift) & lmask];

            // 2. Check 8-byte long match with guaranteed-branchless `select_unpredictable`.
            let lhit = if IN_PREFIX {
                let at = idxl0.wrapping_sub(base);
                if matches_cmov::<8>(src, at, &v0.to_le_bytes()) {
                    debug_assert!(
                        (at as usize) < ip,
                        "IN_PREFIX DFast lhit at={at} >= ip={ip}"
                    );
                    Some(at as usize)
                } else {
                    None
                }
            } else {
                let max_d = ip.min(window_size) as u32;
                let ldist = cur_v.wrapping_sub(idxl0);
                let lvalid = ldist.wrapping_sub(1) < max_d;
                let lc = if lvalid { ip - ldist as usize } else { 0 };
                if read_u64_le(src, lc) == v0 && lvalid {
                    Some(lc)
                } else {
                    None
                }
            };
            if let Some(lcand) = lhit {
                hit_kind = 2;
                hit_cand = lcand;
                hit_slot_l1 = slot_l1;
                break;
            }

            // Pipeline next position's long-table load while verifying short candidate.
            let idxl1 = slot_l1.get();

            // 3. Check 4-byte short match with guaranteed-branchless `select_unpredictable`.
            let shit = if IN_PREFIX {
                let at = idxs0.wrapping_sub(base);
                if matches_cmov::<4>(src, at, &(v0 as u32).to_le_bytes()) {
                    debug_assert!(
                        (at as usize) < ip,
                        "IN_PREFIX DFast shit at={at} >= ip={ip}"
                    );
                    Some(at as usize)
                } else {
                    None
                }
            } else {
                let max_d = ip.min(window_size) as u32;
                let sdist = cur_v.wrapping_sub(idxs0);
                let svalid = sdist.wrapping_sub(1) < max_d;
                let sc = if svalid { ip - sdist as usize } else { 0 };
                if read_u32_le(src, sc) == (v0 as u32) && svalid {
                    Some(sc)
                } else {
                    None
                }
            };
            if let Some(scand) = shit {
                hit_kind = 3;
                hit_cand = scand;
                hit_slot_l1 = slot_l1;
                hit_idxl1 = idxl1;
                break;
            }

            if ip1 >= next_step {
                step += 1;
                next_step += DFAST_STEP_INCR;
            }
            ip = ip1;
            ip1 += step;
            v0 = v1;
            slot_l0 = slot_l1;
            idxl0 = idxl1;
            match try_load64(src, ip1) {
                Some(next_v) => v1 = next_v,
                None => break 'start,
            }
        }

        let (m_pos, ml, orig_ip, is_rep) = match hit_kind {
            1 => {
                let m_pos = ip + 1;
                let ml = 4 + count_match_behind(src, m_pos + 4, hit_cand + 4);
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
                let mut ml = 8 + count_match_behind(src, m_pos + 8, r_pos + 8);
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
                    hit_slot_l1.set(base + ip1 as u32);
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
                let mut ml = 4 + count_match_behind(src, orig_ip + 4, r_pos + 4);

                // Compare pipelined 8-byte long match at `ip1` and take it only if strictly longer.
                let l1_cand = if IN_PREFIX {
                    let at1 = hit_idxl1.wrapping_sub(base);
                    if matches_cmov::<8>(src, at1, &v1.to_le_bytes()) {
                        debug_assert!(
                            (at1 as usize) < ip1,
                            "IN_PREFIX DFast l1_cand at1={at1} >= ip1={ip1}"
                        );
                        Some(at1 as usize)
                    } else {
                        None
                    }
                } else {
                    let low1 = ip1.saturating_sub(window_size);
                    let lc1 = hit_idxl1.wrapping_sub(base) as usize;
                    if lc1 >= low1 && lc1 < ip1 && read_u64_le(src, lc1) == v1 {
                        Some(lc1)
                    } else {
                        None
                    }
                };
                if let Some(lcand1) = l1_cand {
                    let l1_ml = 8 + count_match_behind(src, ip1 + 8, lcand1 + 8);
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
                    hit_slot_l1.set(base + ip1 as u32);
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
                let w1 = read_u64_le(src, p1);
                let vp1 = base + p1 as u32;
                ltable[hash8_const::<HL>(w1, long_h_shift) & lmask].set(vp1);
                stable[hash_const::<MLS, HS>(w1, mml_shift, mml_prime, short_h_shift) & smask]
                    .set(vp1);
            }
            if match_end >= 2 {
                let p2 = match_end - 2;
                let w2 = read_u64_le(src, p2);
                ltable[hash8_const::<HL>(w2, long_h_shift) & lmask].set(base + p2 as u32);
            }
            if match_end >= 1 {
                let p3 = match_end - 1;
                let w3 = read_u64_le(src, p3);
                stable[hash_const::<MLS, HS>(w3, mml_shift, mml_prime, short_h_shift) & smask]
                    .set(base + p3 as u32);
            }

            // Immediate repcode loop (`rep[1]` when `lit_len == 0`).
            if offset_2 > 0 {
                while let Some(vp) = try_load64(src, ip) {
                    let rp = ip - offset_2;
                    if (vp as u32) != read_u32_le(src, rp) {
                        break;
                    }
                    let rml = 4 + count_match_behind(src, ip + 4, rp + 4);
                    let vpos = base + ip as u32;
                    ltable[hash8_const::<HL>(vp, long_h_shift) & lmask].set(vpos);
                    stable[hash_const::<MLS, HS>(vp, mml_shift, mml_prime, short_h_shift) & smask]
                        .set(vpos);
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

        match try_load64(src, ip) {
            Some(w) => {
                v0 = w;
                slot_l0 = &ltable[hash8_const::<HL>(w, long_h_shift) & lmask];
            }
            None => break 'start,
        }
    }

    (anchor, lit_pos, [offset_1, offset_2, offset_3])
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn compress_dfast_v3<const MLS: u32, const HL: u32, const HS: u32, const IN_PREFIX: bool>(
    _token: archmage::X64V3Token,
    src: &[u8],
    anchor: usize,
    ip: usize,
    base: u32,
    window_size: usize,
    mml_shift: u32,
    mml_prime: u64,
    short_h_shift: u32,
    long_h_shift: u32,
    short_table: &mut [u32],
    long_table: &mut [u32],
    offset_1: usize,
    offset_2: usize,
    offset_3: usize,
    lit_out: &mut [u8],
    lit_pos: usize,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, usize, [usize; 3]) {
    compress_dfast_core::<MLS, HL, HS, IN_PREFIX>(
        src,
        anchor,
        ip,
        base,
        window_size,
        mml_shift,
        mml_prime,
        short_h_shift,
        long_h_shift,
        short_table,
        long_table,
        offset_1,
        offset_2,
        offset_3,
        lit_out,
        lit_pos,
        sequences,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn compress_dfast_scalar<const MLS: u32, const HL: u32, const HS: u32, const IN_PREFIX: bool>(
    src: &[u8],
    anchor: usize,
    ip: usize,
    base: u32,
    window_size: usize,
    mml_shift: u32,
    mml_prime: u64,
    short_h_shift: u32,
    long_h_shift: u32,
    short_table: &mut [u32],
    long_table: &mut [u32],
    offset_1: usize,
    offset_2: usize,
    offset_3: usize,
    lit_out: &mut [u8],
    lit_pos: usize,
    sequences: &mut Vec<SequenceOut>,
) -> (usize, usize, [usize; 3]) {
    compress_dfast_core::<MLS, HL, HS, IN_PREFIX>(
        src,
        anchor,
        ip,
        base,
        window_size,
        mml_shift,
        mml_prime,
        short_h_shift,
        long_h_shift,
        short_table,
        long_table,
        offset_1,
        offset_2,
        offset_3,
        lit_out,
        lit_pos,
        sequences,
    )
}

/// DFast strategy writing directly into persistent caller buffers with epoch base
/// `buf_base` (`>= 1`), returning `(lit_len, final_rep)`.
///
/// Mirrors C libzstd's `ZSTD_compressBlock_doubleFast_noDict_generic`,
/// dispatching hot `(min_match, long_log, short_log)` tuples to dedicated
/// out-of-line const-specialized kernels on native x86_64/aarch64.
#[inline(never)]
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
    let short_hash_log = short_table.len().ilog2();
    let long_hash_log = long_table.len().ilog2();
    let short_h_shift = 64 - short_hash_log;
    let long_h_shift = 64 - long_hash_log;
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
    let offset_3 = initial_rep[2] as usize;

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

    let low_pos = src.len().saturating_sub(window_size);
    let in_prefix = low_pos <= anchor && offset_1.max(offset_2) <= ip - low_pos;
    let (win_src, win_anchor, win_ip, win_base) = if in_prefix {
        (
            &src[low_pos..],
            anchor - low_pos,
            ip - low_pos,
            buf_base + low_pos as u32,
        )
    } else {
        (src, anchor, ip, buf_base)
    };
    let exact_pow2 = long_table.len() == (1usize << long_hash_log)
        && short_table.len() == (1usize << short_hash_log);
    let mml = params.min_match;

    let (end_anchor, end_lit_pos, [r1, r2, r3]) = {
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use archmage::SimdToken;
            if let Some(tok) = archmage::X64V3Token::summon() {
                macro_rules! run_v3 {
                    ($m:literal, $hl:literal, $hs:literal, $p:literal) => {
                        compress_dfast_v3::<$m, $hl, $hs, $p>(
                            tok,
                            win_src,
                            win_anchor,
                            win_ip,
                            win_base,
                            window_size,
                            mml_shift,
                            mml_prime,
                            short_h_shift,
                            long_h_shift,
                            short_table,
                            long_table,
                            offset_1,
                            offset_2,
                            offset_3,
                            lit_out,
                            lit_pos,
                            sequences,
                        )
                    };
                }
                if in_prefix && exact_pow2 {
                    match (mml, long_hash_log, short_hash_log) {
                        (5, 17, 16) => run_v3!(5, 17, 16, true),
                        (5, 18, 18) => run_v3!(5, 18, 18, true),
                        (4, 15, 14) => run_v3!(4, 15, 14, true),
                        _ => run_v3!(0, 0, 0, true),
                    }
                } else {
                    run_v3!(0, 0, 0, false)
                }
            } else {
                compress_dfast_scalar::<0, 0, 0, false>(
                    win_src,
                    win_anchor,
                    win_ip,
                    win_base,
                    window_size,
                    mml_shift,
                    mml_prime,
                    short_h_shift,
                    long_h_shift,
                    short_table,
                    long_table,
                    offset_1,
                    offset_2,
                    offset_3,
                    lit_out,
                    lit_pos,
                    sequences,
                )
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            macro_rules! run_sc {
                ($m:literal, $hl:literal, $hs:literal, $p:literal) => {
                    compress_dfast_scalar::<$m, $hl, $hs, $p>(
                        win_src,
                        win_anchor,
                        win_ip,
                        win_base,
                        window_size,
                        mml_shift,
                        mml_prime,
                        short_h_shift,
                        long_h_shift,
                        short_table,
                        long_table,
                        offset_1,
                        offset_2,
                        offset_3,
                        lit_out,
                        lit_pos,
                        sequences,
                    )
                };
            }
            if in_prefix && exact_pow2 {
                match (mml, long_hash_log, short_hash_log) {
                    (5, 17, 16) => run_sc!(5, 17, 16, true),
                    (5, 18, 18) => run_sc!(5, 18, 18, true),
                    (4, 15, 14) => run_sc!(4, 15, 14, true),
                    _ => run_sc!(0, 0, 0, true),
                }
            } else {
                run_sc!(0, 0, 0, false)
            }
        }
        #[cfg(not(any(
            all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64"
        )))]
        {
            let _ = (exact_pow2, mml);
            compress_dfast_scalar::<0, 0, 0, false>(
                win_src,
                win_anchor,
                win_ip,
                win_base,
                window_size,
                mml_shift,
                mml_prime,
                short_h_shift,
                long_h_shift,
                short_table,
                long_table,
                offset_1,
                offset_2,
                offset_3,
                lit_out,
                lit_pos,
                sequences,
            )
        }
    };

    lit_pos = end_lit_pos;
    let final_rep = restore_hoisted_rep(initial_rep, sequences, r1, r2, r3, saved1, saved2);

    let tail = win_src.len() - end_anchor;
    if tail > 0 {
        lit_out[lit_pos..lit_pos + tail].copy_from_slice(&win_src[end_anchor..]);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::compress_params::{Strategy, encoder_params_for_level};

    /// Build structured text/binary data with both short and long matches (>16 B),
    /// literal runs, and repcode chains.
    fn make_payload(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let phrases: [&[u8]; 4] = [
            b"pub(crate) fn compress_fast_kernel(src: &[u8], htable: &mut [u32]) -> usize {\n",
            b"    let mask = (1usize << HLOG) - 1; assert!(!htable.is_empty());\n",
            b"    // repeated long pattern spanning more than thirty-two bytes for count_match_long\n",
            b"    sequences.push(SequenceOut { off_base, lit_len, match_len });\n",
        ];
        let mut i = 0usize;
        while out.len() < len {
            let p = phrases[i % phrases.len()];
            let take = p.len().min(len - out.len());
            out.extend_from_slice(&p[..take]);
            if out.len() + 8 <= len && i.is_multiple_of(3) {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                out.extend_from_slice(&s.to_le_bytes());
            }
            i += 1;
        }
        out.truncate(len);
        out
    }

    #[test]
    fn specialized_fast_and_dfast_tuples_roundtrip() {
        // >256 KiB exercises DEFAULT_TABLE specialized tuples:
        // Fast (6,13) L-5, (7,14) L1, (6,16) L2; DFast (5,17,16) L3, (5,18,18) L4;
        // plus RowHash L5/L7/L10/L11.
        let large = make_payload(280 * 1024);
        for level in [-5, 1, 2, 3, 4, 5, 7, 10, 11] {
            let compressed = crate::compress(&large, crate::CompressionLevel::Level(level));
            let decoded = crate::decompress(&compressed, large.len()).unwrap();
            assert_eq!(decoded, large, "roundtrip mismatch on 280 KiB at L{level}");
        }

        // <=16 KiB exercises TABLE_16KB specialized tuples: Fast (5,15) L1, DFast (4,15,14) L3.
        let small = make_payload(4096);
        for level in [-5, 1, 2, 3] {
            let compressed = crate::compress(&small, crate::CompressionLevel::Level(level));
            let decoded = crate::decompress(&compressed, small.len()).unwrap();
            assert_eq!(decoded, small, "roundtrip mismatch on 4 KiB at L{level}");
        }
    }

    #[test]
    fn fast_and_dfast_fallback_when_window_smaller_than_block() {
        // Forces `in_prefix == false` (`low_pos > anchor`) in both Fast and DFast.
        let data = make_payload(8192);
        let mut fast_params = encoder_params_for_level(1, Some(4096));
        fast_params.window_log = 10; // 1 KiB window < 8 KiB input
        fast_params.strategy = Strategy::Fast;
        let mut ht = vec![0u32; 1usize << fast_params.hash_log];
        let blk = compress_fast_ext(&data, &fast_params, &mut ht, &[1, 4, 8]);
        assert!(!blk.sequences.is_empty());
        for seq in &blk.sequences {
            if seq.off_base >= 4 {
                assert!((seq.off_base - 3) as usize <= fast_params.window_size());
            }
        }

        let mut dfast_params = encoder_params_for_level(3, Some(4096));
        dfast_params.window_log = 10;
        dfast_params.strategy = Strategy::DFast;
        let mut st = vec![0u32; 1usize << dfast_params.chain_log];
        let mut lt = vec![0u32; 1usize << dfast_params.hash_log];
        let blk2 = compress_dfast_ext(&data, &dfast_params, &mut st, &mut lt, &[1, 4, 8]);
        assert!(!blk2.sequences.is_empty());
        for seq in &blk2.sequences {
            if seq.off_base >= 4 {
                assert!((seq.off_base - 3) as usize <= dfast_params.window_size());
            }
        }
    }
}
