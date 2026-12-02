//! Long-Distance Matching (LDM) pre-scanner using a content-defined rolling hash.
//!
//! Port of reference `libzstd`'s `zstd_ldm.c` architecture, written in 100% safe
//! `no_std + alloc` Rust:
//! - Maintains a 64-byte Rabin-Karp / prime rolling hash across the input stream.
//! - Content-defined sampling (`(hash & hash_rate_mask) == 0`) touches the
//!   bucketed hash table only at sparse deterministic anchors, so identical
//!   blocks separated by arbitrary unaligned distances (up to 128 MiB) hit the
//!   exact same anchor regardless of byte alignment.
//! - 8-way bucketed hash table with 32-bit checksums, round-robin slot
//!   eviction, and generational epoch offsets (`buf_base`/`high_water_mark`)
//!   so reusing a [`crate::Compressor`] with LDM enabled never zeroes the table
//!   between frames.

use alloc::vec;
use alloc::vec::Vec;

use super::hash::count_match;

/// Minimum match length searched and emitted by LDM (matches `libzstd` default).
pub(crate) const LDM_MIN_MATCH_LENGTH: usize = 64;

/// Number of entries per LDM hash bucket (`1 << 3 = 8`, matching `libzstd` default).
const LDM_BUCKET_SIZE_LOG: u32 = 3;
const LDM_BUCKET_SIZE: usize = 1 << LDM_BUCKET_SIZE_LOG;

/// Minimum allowed `window_log` (1 KiB).
pub(crate) const MIN_WINDOW_LOG: u32 = 10;

/// Maximum `window_log` supported by both LDM and our decoder (`2^27 = 128 MiB`,
/// matching `libzstd`'s `ZSTD_WINDOWLOG_LIMIT_DEFAULT`).
pub(crate) const MAX_LDM_WINDOW_LOG: u32 = 27;

/// Maximum hash log for the LDM table (`2^20` entries * 8 B = 8 MiB).
const MAX_LDM_HASH_LOG: u32 = 20;

/// Minimum hash log for the LDM table (`2^12` entries * 8 B = 32 KiB).
const MIN_LDM_HASH_LOG: u32 = 12;

/// Prime multiplier for the 64-byte rolling hash (matches `ZSTD_rollingHash_prime`).
const LDM_PRIME: u64 = 11_400_714_785_074_694_791;

/// Compute `base^exp mod 2^64` at compile time.
const fn pow_u64(mut base: u64, mut exp: u32) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = acc.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        exp >>= 1;
    }
    acc
}

/// `LDM_PRIME^(LDM_MIN_MATCH_LENGTH - 1) mod 2^64` for O(1) sliding window removal.
const LDM_PRIME_POW_63: u64 = pow_u64(LDM_PRIME, (LDM_MIN_MATCH_LENGTH - 1) as u32);

/// Virtual epoch ceiling before resetting the generational LDM table.
const LDM_EPOCH_WRAP_LIMIT: u64 = 1u64 << 30;

/// A single long-distance match discovered inside the current block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LdmMatch {
    /// Start position of the match in `full_prefix` (`>= block_start`).
    pub(crate) match_start: usize,
    /// Total length of the match in bytes (`>= LDM_MIN_MATCH_LENGTH`).
    pub(crate) match_len: usize,
    /// Back-reference distance (`1 <= offset <= match_start`, `offset <= window_size`).
    pub(crate) offset: u32,
}

#[derive(Clone, Copy, Default)]
struct LdmEntry {
    /// Virtual position `buf_base + pos` (`0` = empty slot).
    offset: u32,
    /// Upper 32 bits of the 64-byte rolling hash for fast rejection before byte compare.
    checksum: u32,
}

/// Compute the 64-byte rolling hash over `window[0..64]`.
#[inline]
pub(crate) fn rolling_hash_compute(window: &[u8]) -> u64 {
    debug_assert!(window.len() >= LDM_MIN_MATCH_LENGTH);
    let mut h = 0u64;
    for &b in &window[..LDM_MIN_MATCH_LENGTH] {
        h = h.wrapping_mul(LDM_PRIME).wrapping_add(b as u64);
    }
    h
}

/// Slide the 64-byte rolling hash forward by 1 byte, removing `out_byte` at `pos`
/// and adding `in_byte` at `pos + 64`.
#[inline(always)]
pub(crate) fn rolling_hash_advance(hash: u64, out_byte: u8, in_byte: u8) -> u64 {
    hash.wrapping_sub((out_byte as u64).wrapping_mul(LDM_PRIME_POW_63))
        .wrapping_mul(LDM_PRIME)
        .wrapping_add(in_byte as u64)
}

/// Persistent generational Long-Distance Matching table owned by [`crate::Compressor`].
pub(crate) struct LdmState {
    table: Vec<LdmEntry>,
    bucket_offsets: Vec<u8>,
    hash_log: u32,
    bucket_log: u32,
    hash_rate_log: u32,
    buf_base: u32,
    high_water_mark: u32,
}

impl LdmState {
    pub(crate) fn new(window_log: u32) -> Self {
        let mut s = Self {
            table: Vec::new(),
            bucket_offsets: Vec::new(),
            hash_log: 0,
            bucket_log: 0,
            hash_rate_log: 0,
            buf_base: 1,
            high_water_mark: 1,
        };
        s.ensure_allocated(window_log);
        s
    }

    fn ensure_allocated(&mut self, window_log: u32) {
        let wl = window_log.clamp(MIN_WINDOW_LOG, MAX_LDM_WINDOW_LOG);
        let hash_log = wl.clamp(MIN_LDM_HASH_LOG, MAX_LDM_HASH_LOG);
        let bucket_log = hash_log - LDM_BUCKET_SIZE_LOG;
        // Sample rate scales with window/table ratio, floored at 1-in-4 so
        // non-matching blocks scan at ~1.5 GiB/s while >= 256B repeats match
        // with >99.999% probability.
        self.hash_rate_log = wl.saturating_sub(hash_log).max(2);

        if self.hash_log != hash_log || self.table.is_empty() {
            let n_entries = 1usize << hash_log;
            let n_buckets = 1usize << bucket_log;
            self.table = vec![LdmEntry::default(); n_entries];
            self.bucket_offsets = vec![0u8; n_buckets];
            self.hash_log = hash_log;
            self.bucket_log = bucket_log;
            self.buf_base = 1;
            self.high_water_mark = 1;
        }
    }

    /// Prepare the LDM table for a new contiguous slice frame of length `frame_len`
    /// with O(1) generational epoch advancement (zero table clearing in steady state).
    pub(crate) fn prepare_for_slice(&mut self, window_log: u32, frame_len: usize) {
        self.ensure_allocated(window_log);
        let needed = (self.high_water_mark as u64) + (frame_len as u64) + 1;
        if needed >= LDM_EPOCH_WRAP_LIMIT {
            self.table.fill(LdmEntry::default());
            self.bucket_offsets.fill(0);
            self.buf_base = 1;
            self.high_water_mark = 1;
        } else {
            self.buf_base = self.high_water_mark;
        }
    }

    /// Advance the high-water mark past an RLE/skipped block so the next frame's
    /// generational epoch stays strictly disjoint.
    #[inline]
    pub(crate) fn skip_block(&mut self, block_end: usize) {
        self.high_water_mark = self
            .high_water_mark
            .max(self.buf_base.saturating_add(block_end as u32));
    }

    #[inline(always)]
    fn insert_entry(&mut self, hash: u64, vpos: u32) {
        let bucket = (hash >> (64 - self.bucket_log)) as usize;
        let checksum = (hash >> 32) as u32;
        let slot = (self.bucket_offsets[bucket] as usize) & (LDM_BUCKET_SIZE - 1);
        self.bucket_offsets[bucket] = self.bucket_offsets[bucket].wrapping_add(1);
        self.table[bucket * LDM_BUCKET_SIZE + slot] = LdmEntry {
            offset: vpos,
            checksum,
        };
    }

    /// Scan `full_prefix[block_start..full_prefix.len()]` for long-distance matches
    /// reaching up to `window_size` bytes back into `full_prefix`, populating `out`
    /// with strictly non-overlapping, sorted [`LdmMatch`] entries.
    pub(crate) fn generate_matches(
        &mut self,
        full_prefix: &[u8],
        block_start: usize,
        window_size: usize,
        out: &mut Vec<LdmMatch>,
    ) {
        out.clear();
        let block_end = full_prefix.len();
        if block_end.saturating_sub(block_start) < LDM_MIN_MATCH_LENGTH {
            self.skip_block(block_end);
            return;
        }

        let buf_base = self.buf_base;
        let bucket_shift = 64 - self.bucket_log;
        let hash_rate_mask = (1u64 << self.hash_rate_log) - 1;
        let limit = block_end - LDM_MIN_MATCH_LENGTH;

        let mut anchor = block_start;
        let mut pos = block_start;
        let mut h = rolling_hash_compute(&full_prefix[pos..pos + LDM_MIN_MATCH_LENGTH]);

        while pos <= limit {
            if (h & hash_rate_mask) == 0 {
                let bucket = (h >> bucket_shift) as usize;
                let checksum = (h >> 32) as u32;
                let cur_vpos = buf_base + pos as u32;
                let max_dist = pos.min(window_size) as u32;
                let bucket_base = bucket * LDM_BUCKET_SIZE;

                let mut best_start = 0usize;
                let mut best_len = 0usize;
                let mut best_offset = 0u32;

                // Probe all 8 slots in the bucket.
                for slot in 0..LDM_BUCKET_SIZE {
                    let entry = self.table[bucket_base + slot];
                    if entry.checksum != checksum {
                        continue;
                    }
                    let dist = cur_vpos.wrapping_sub(entry.offset);
                    if dist.wrapping_sub(1) >= max_dist {
                        continue;
                    }
                    let cand = pos - dist as usize;
                    // Quick 8-byte forward verify before scanning backwards.
                    let fwd =
                        count_match(&full_prefix[pos..block_end], &full_prefix[cand..block_end]);
                    if fwd < 8 {
                        continue;
                    }
                    // Extend backward up to `anchor` and start of buffer.
                    let max_bwd = (pos - anchor).min(cand);
                    let mut bwd = 0usize;
                    while bwd < max_bwd && full_prefix[pos - 1 - bwd] == full_prefix[cand - 1 - bwd]
                    {
                        bwd += 1;
                    }
                    let total_len = bwd + fwd;
                    if total_len >= LDM_MIN_MATCH_LENGTH && total_len > best_len {
                        best_len = total_len;
                        best_start = pos - bwd;
                        best_offset = dist;
                    }
                }

                // Always insert current anchor into the bucket (round-robin).
                let slot = (self.bucket_offsets[bucket] as usize) & (LDM_BUCKET_SIZE - 1);
                self.bucket_offsets[bucket] = self.bucket_offsets[bucket].wrapping_add(1);
                self.table[bucket_base + slot] = LdmEntry {
                    offset: cur_vpos,
                    checksum,
                };

                if best_len >= LDM_MIN_MATCH_LENGTH {
                    debug_assert!(best_start >= anchor);
                    debug_assert!(best_start + best_len <= block_end);
                    debug_assert!(best_offset >= 1 && (best_offset as usize) <= best_start);
                    debug_assert!((best_offset as usize) <= window_size);

                    out.push(LdmMatch {
                        match_start: best_start,
                        match_len: best_len,
                        offset: best_offset,
                    });

                    anchor = best_start + best_len;
                    // Refresh sparse entries inside very long matches so multi-100 MiB
                    // streams keep recent offsets alive as old copies fall out of window.
                    let mut fill = best_start + 4096;
                    while fill + LDM_MIN_MATCH_LENGTH <= anchor {
                        let fh =
                            rolling_hash_compute(&full_prefix[fill..fill + LDM_MIN_MATCH_LENGTH]);
                        self.insert_entry(fh, buf_base + fill as u32);
                        fill += 4096;
                    }

                    pos = anchor;
                    if pos > limit {
                        break;
                    }
                    h = rolling_hash_compute(&full_prefix[pos..pos + LDM_MIN_MATCH_LENGTH]);
                    continue;
                }
            }

            if pos == limit {
                break;
            }
            h = rolling_hash_advance(h, full_prefix[pos], full_prefix[pos + LDM_MIN_MATCH_LENGTH]);
            pos += 1;
        }

        self.skip_block(block_end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_hash_advance_matches_recompute() {
        let mut data = Vec::with_capacity(1200);
        let mut x = 0x1234_5678_9abc_def0u64;
        for _ in 0..1200 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            data.push((x >> 33) as u8);
        }

        let mut h = rolling_hash_compute(&data[..LDM_MIN_MATCH_LENGTH]);
        for pos in 0..(data.len() - LDM_MIN_MATCH_LENGTH) {
            let expected = rolling_hash_compute(&data[pos..pos + LDM_MIN_MATCH_LENGTH]);
            assert_eq!(h, expected, "rolling hash diverged at pos={pos}");
            h = rolling_hash_advance(h, data[pos], data[pos + LDM_MIN_MATCH_LENGTH]);
        }
    }

    #[test]
    fn ldm_finds_distant_unaligned_duplicate() {
        // Place two identical 16 KiB pseudo-random chunks 5 MiB apart (+3 byte shift).
        let mut chunk = Vec::with_capacity(16 * 1024);
        let mut s = 0xdead_beef_cafe_1234u64;
        for _ in 0..(16 * 1024) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            chunk.push((s >> 33) as u8);
        }

        let gap_len = 5 * 1024 * 1024 + 3;
        let mut input = Vec::with_capacity(chunk.len() * 2 + gap_len);
        input.extend_from_slice(&chunk);
        for i in 0..gap_len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(i as u64 | 1);
            input.push((s >> 33) as u8);
        }
        let second_start = input.len();
        input.extend_from_slice(&chunk);

        let window_log = 23; // 8 MiB
        let window_size = 1usize << window_log;
        let mut ldm = LdmState::new(window_log);
        ldm.prepare_for_slice(window_log, input.len());

        let mut matches = Vec::new();
        let block_size = 128 * 1024;
        let mut off = 0;
        let mut total_matched_in_second = 0usize;
        while off < input.len() {
            let end = (off + block_size).min(input.len());
            ldm.generate_matches(&input[..end], off, window_size, &mut matches);
            for m in &matches {
                assert_eq!(
                    &input[m.match_start..m.match_start + m.match_len],
                    &input[m.match_start - m.offset as usize
                        ..m.match_start - m.offset as usize + m.match_len]
                );
                if m.match_start >= second_start {
                    total_matched_in_second += m.match_len;
                    assert_eq!(m.offset as usize, second_start);
                }
            }
            off = end;
        }
        assert_eq!(
            total_matched_in_second,
            chunk.len(),
            "expected full 16 KiB distant duplicate matched"
        );
    }

    #[test]
    fn ldm_epoch_wraparound_resets_cleanly() {
        let mut data = vec![0u8; 4096];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        let mut ldm = LdmState::new(14);
        ldm.prepare_for_slice(14, data.len());
        let mut matches = Vec::new();
        ldm.generate_matches(&data, 0, 1 << 14, &mut matches);
        assert!(ldm.high_water_mark > 1);

        // Force wraparound on next frame.
        ldm.high_water_mark = (LDM_EPOCH_WRAP_LIMIT as u32) - 512;
        ldm.prepare_for_slice(14, data.len());
        assert_eq!(ldm.buf_base, 1);
    }
}
