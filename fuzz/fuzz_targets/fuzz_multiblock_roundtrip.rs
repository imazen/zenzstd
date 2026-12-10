#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use std::io::Write;
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable, stream};

/// Compact structured generator for multi-block payloads (up to 1.5 MiB) so
/// libFuzzer exercises block boundaries (128 KiB), window rollovers (512 KiB+),
/// Raw-block fallbacks (`RAW -> CMP`, `CMP -> RAW -> CMP`, `RAW -> RLE -> CMP`),
/// repcode propagation, L13+ post-match splitting, LDM, custom `window_log`,
/// and `Compressor` reuse from compact seeds.
#[derive(Debug, Arbitrary)]
struct MultiblockInput {
    level: u8,
    level2: u8,
    flags: u8,
    window_log_sel: u8,
    segments: Vec<Segment>,
}

#[derive(Debug, Arbitrary)]
enum Segment {
    /// High-entropy PRNG data with optional planted short repeats (triggers
    /// match-finder repcode updates followed by Raw-block fallback).
    Incompressible {
        seed: u64,
        len_units: u16,
        planted: Vec<PlantedMatch>,
    },
    /// Uniform byte run (triggers RLE blocks / RLE literals).
    Rle { byte: u8, len_units: u16 },
    /// Repeating structured pattern with periodic mutations.
    Pattern {
        seed_bytes: Vec<u8>,
        len_units: u16,
        mutate_stride: u8,
    },
    /// Explicit cross-block back-reference copy at a fuzzer-chosen distance.
    BackCopy { dist: u32, len: u16 },
    /// Raw fuzzer bytes.
    Literal(Vec<u8>),
}

#[derive(Debug, Arbitrary)]
struct PlantedMatch {
    pos_mod: u16,
    dist_mod: u16,
    len_mod: u8,
}

fn level_from_byte(b: u8) -> CompressionLevel {
    match b % 38 {
        0 => CompressionLevel::Uncompressed,
        1 => CompressionLevel::Fastest,
        2 => CompressionLevel::Default,
        3 => CompressionLevel::Better,
        4 => CompressionLevel::Best,
        5 => CompressionLevel::Level(-131_072),
        6 => CompressionLevel::Level(-1000),
        7 => CompressionLevel::Level(-100),
        8 => CompressionLevel::Level(-20),
        9 => CompressionLevel::Level(-10),
        10 => CompressionLevel::Level(-7),
        11 => CompressionLevel::Level(-5),
        12 => CompressionLevel::Level(-4),
        13 => CompressionLevel::Level(-3),
        14 => CompressionLevel::Level(-2),
        15 => CompressionLevel::Level(-1),
        n => CompressionLevel::Level((n - 15) as i32), // 1..=22
    }
}

fn expand_segments(segments: &[Segment], max_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_len.min(256 * 1024));
    for seg in segments.iter().take(12) {
        if out.len() >= max_len {
            break;
        }
        let rem = max_len - out.len();
        match seg {
            Segment::Incompressible {
                seed,
                len_units,
                planted,
            } => {
                // Scale up to ~192 KiB per segment to easily cross 128 KiB blocks.
                let len = ((*len_units as usize) * 3 + 1).min(192 * 1024).min(rem);
                let start = out.len();
                let mut s = *seed | 1;
                out.reserve(len);
                for _ in 0..len {
                    s = s
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    out.push((s >> 56) as u8);
                }
                for pm in planted.iter().take(8) {
                    if len < 16 {
                        break;
                    }
                    let mlen = (pm.len_mod as usize % 24) + 4;
                    let dist = (pm.dist_mod as usize % len.saturating_sub(mlen).max(1)) + 1;
                    let rel_pos = (pm.pos_mod as usize) % len.saturating_sub(mlen).max(1);
                    let abs_dst = start + rel_pos;
                    if abs_dst >= dist && abs_dst + mlen <= out.len() {
                        let abs_src = abs_dst - dist;
                        for k in 0..mlen {
                            let b = out[abs_src + k];
                            out[abs_dst + k] = b;
                        }
                    }
                }
            }
            Segment::Rle { byte, len_units } => {
                let len = ((*len_units as usize) * 3 + 1).min(160 * 1024).min(rem);
                out.resize(out.len() + len, *byte);
            }
            Segment::Pattern {
                seed_bytes,
                len_units,
                mutate_stride,
            } => {
                if seed_bytes.is_empty() {
                    continue;
                }
                let len = ((*len_units as usize) * 3 + 1).min(192 * 1024).min(rem);
                let pat = &seed_bytes[..seed_bytes.len().min(64)];
                let stride = (*mutate_stride as usize).saturating_add(16);
                out.reserve(len);
                for i in 0..len {
                    let mut b = pat[i % pat.len()];
                    if i % stride == 0 {
                        b = b.wrapping_add((i / stride) as u8);
                    }
                    out.push(b);
                }
            }
            Segment::BackCopy { dist, len } => {
                if out.is_empty() {
                    continue;
                }
                let d = ((*dist as usize) % out.len()) + 1;
                let copy_len = ((*len as usize) % 4096 + 4).min(rem);
                out.reserve(copy_len);
                for _ in 0..copy_len {
                    let b = out[out.len() - d];
                    out.push(b);
                }
            }
            Segment::Literal(bytes) => {
                let take = bytes.len().min(rem);
                out.extend_from_slice(&bytes[..take]);
            }
        }
    }
    out
}

fn verify_both(expected: &[u8], compressed: &[u8], dec: &mut Decompressor, ctx: &str) {
    let decoded = dec
        .decompress_to_vec(compressed, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd decode failed ({ctx}): {e:?}"));
    assert_eq!(expected, decoded.as_slice(), "zenzstd mismatch ({ctx})");

    let c_decoded = zstd::stream::decode_all(compressed)
        .unwrap_or_else(|e| panic!("C libzstd decode failed ({ctx}): {e}"));
    assert_eq!(expected, c_decoded.as_slice(), "C libzstd mismatch ({ctx})");
}

fuzz_target!(|input: MultiblockInput| {
    if input.segments.is_empty() {
        return;
    }

    let level = level_from_byte(input.level);
    // Keep optimal parser levels (16..=22) bounded so exec/s stays high while
    // still crossing multiple 128 KiB blocks and post-match split thresholds;
    // Fast/DFast/RowHash/BtLazy2 exercise full window rollover up to 1.5 MiB.
    let max_len = match level {
        CompressionLevel::Level(l) if l >= 16 => 320 * 1024,
        CompressionLevel::Level(l) if l >= 13 => 512 * 1024,
        _ => 1536 * 1024,
    };

    let data = expand_segments(&input.segments, max_len);
    let checksum = (input.flags & 1) != 0;
    let ldm = (input.flags & 2) != 0;
    let streaming = (input.flags & 4) != 0;
    let reuse = (input.flags & 8) != 0;
    let window_log = match input.window_log_sel % 9 {
        0..=2 => None,
        3 => Some(10), // 1 KiB (narrow block max)
        4 => Some(12), // 4 KiB
        5 => Some(15), // 32 KiB
        6 => Some(17), // 128 KiB
        7 => Some(18), // 256 KiB
        _ => Some(19), // 512 KiB
    };

    let mut dec = Decompressor::new();

    if streaming {
        let mut compressed = Vec::new();
        let mut enc = stream::Encoder::new(&mut compressed, level).with_content_checksum(checksum);
        enc.write_all(&data).expect("streaming write must succeed");
        enc.finish().expect("streaming finish must succeed");
        verify_both(
            &data,
            &compressed,
            &mut dec,
            &format!("stream level={level:?} len={}", data.len()),
        );
    } else {
        let mut comp = Compressor::new(level)
            .with_checksum(checksum)
            .with_ldm(ldm)
            .with_window_log(window_log);
        let compressed = comp
            .compress_to_vec(&data, Unstoppable)
            .expect("compress must succeed");
        verify_both(
            &data,
            &compressed,
            &mut dec,
            &format!(
                "oneshot level={level:?} wlog={window_log:?} ldm={ldm} len={}",
                data.len()
            ),
        );

        if reuse && !data.is_empty() {
            let level2 = level_from_byte(input.level2);
            let slice2 = if matches!(level2, CompressionLevel::Level(l) if l >= 16) {
                &data[..data.len().min(200 * 1024)]
            } else {
                &data
            };
            comp.set_level(level2).set_checksum(!checksum);
            let compressed2 = comp
                .compress_to_vec(slice2, Unstoppable)
                .expect("reuse compress must succeed");
            verify_both(
                slice2,
                &compressed2,
                &mut dec,
                &format!(
                    "reuse level2={level2:?} wlog={window_log:?} ldm={ldm} len={}",
                    slice2.len()
                ),
            );
        }
    }
});
