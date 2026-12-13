//! Multi-block encoder integrity & C libzstd differential regression tests.
//!
//! Guards against silent data corruption across:
//! - Raw-block fallback repeat-offset rollback (RFC 8878: Raw blocks do not
//!   modify `Repeated_Offset1/2/3`) across negative fast levels and levels 1..=22.
//! - L13+ post-match sequence splitting when an earlier partition falls back to Raw.
//! - `CompressionLevel::Fastest` Raw-block fallback entropy-table synchronization.
//! - Custom `window_log` honored on multi-block dictionary frames.
//! - LDM Raw-block fallback and cross-window rollover (> 1 MiB) with reused
//!   `Compressor` and `stream::Encoder`.

use std::io::Write;
use zenzstd::dict::{DecoderDictionary, EncoderDictionary, train_from_samples};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable, stream};

#[path = "support/encoder_inputs.rs"]
mod encoder_inputs;

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u8(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 56) as u8
    }
}

/// Inspect emitted Zstd block types (`0=Raw`, `1=RLE`, `2=Compressed`) in a frame.
fn frame_block_types(zst: &[u8]) -> Vec<u8> {
    assert!(zst.len() >= 8 && zst[..4] == [0x28, 0xB5, 0x2F, 0xFD]);
    let fhd = zst[4];
    let single_seg = (fhd & 0x20) != 0;
    let dict_flag = fhd & 0x03;
    let fcs_flag = fhd >> 6;
    let mut pos = 5usize;
    if !single_seg {
        pos += 1;
    }
    pos += match dict_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    pos += match fcs_flag {
        0 => usize::from(single_seg),
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let mut types = Vec::new();
    loop {
        let h = u32::from_le_bytes([zst[pos], zst[pos + 1], zst[pos + 2], 0]);
        pos += 3;
        let last = (h & 1) != 0;
        let btype = ((h >> 1) & 3) as u8;
        let bsize = (h >> 3) as usize;
        types.push(btype);
        pos += if btype == 1 { 1 } else { bsize };
        if last {
            break;
        }
    }
    types
}

fn verify_both(label: &str, expected: &[u8], compressed: &[u8]) {
    let mut dec = Decompressor::new();
    let ours = dec
        .decompress_to_vec(compressed, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd decode failed ({label}): {e:?}"));
    if ours != expected {
        let diff = ours.iter().zip(expected.iter()).position(|(a, b)| a != b);
        panic!(
            "zenzstd data mismatch ({label}): got {} bytes, expected {}, first diff at {diff:?}",
            ours.len(),
            expected.len()
        );
    }

    let c_out = zstd::stream::decode_all(compressed)
        .unwrap_or_else(|e| panic!("C libzstd decode failed ({label}): {e}"));
    if c_out != expected {
        let diff = c_out.iter().zip(expected.iter()).position(|(a, b)| a != b);
        panic!(
            "C libzstd data mismatch ({label}): got {} bytes, expected {}, first diff at {diff:?}",
            c_out.len(),
            expected.len()
        );
    }
}

#[test]
fn large_images_and_near_repeats_roundtrip_all_levels() {
    let numeric = (1..=22).chain(-7..=-1).map(CompressionLevel::Level);
    let levels: Vec<_> = numeric
        .chain([
            CompressionLevel::Level(-131_072),
            CompressionLevel::Uncompressed,
            CompressionLevel::Fastest,
            CompressionLevel::Default,
            CompressionLevel::Better,
            CompressionLevel::Best,
        ])
        .collect();

    for (name, data) in encoder_inputs::large_inputs() {
        for &level in &levels {
            for checksum in [false, true] {
                let label = format!("{name} {level:?} checksum={checksum}");
                let compressed = Compressor::new(level)
                    .with_checksum(checksum)
                    .compress_to_vec(&data, Unstoppable)
                    .unwrap();
                verify_both(&label, &data, &compressed);
            }
        }
    }
}

/// Regression test for the silent data-corruption bug where a block that found
/// matches (mutating `MatchState::rep_offsets`) fell back to `BlockType::Raw`
/// without rolling back `rep_offsets`, causing subsequent `Compressed` blocks to
/// emit repcodes referencing the discarded block's offsets.
#[test]
fn raw_block_fallback_preserves_repcodes_all_levels() {
    let mut rng = Lcg::new(0x1234_5678_9abc_def0);
    // Block 0: 128 KiB random bytes with a single planted 8-byte match at
    // distance 400 (pos 500) -> match finder updates rep[0]=400, then the block
    // cannot shrink below 128 KiB and MUST emit as BlockType::Raw.
    let mut b0: Vec<u8> = (0..131_072).map(|_| rng.next_u8()).collect();
    b0.copy_within(100..108, 500);

    // Block 1: starts with random bytes except at offset 1 (and also offset 6
    // for negative-level step_size), matching distance 400 into Block 0, then
    // compressible pattern so Block 1 emits as BlockType::Compressed.
    let mut data_p1 = b0.clone();
    let mut b1: Vec<u8> = (0..131_072)
        .map(|i| {
            if i < 64 {
                rng.next_u8()
            } else {
                b'A' + (i % 13) as u8
            }
        })
        .collect();
    let src1 = 131_072 + 1 - 400;
    b1[1..9].copy_from_slice(&data_p1[src1..src1 + 8]);
    let src6 = 131_072 + 24 - 400;
    b1[24..32].copy_from_slice(&data_p1[src6..src6 + 8]);
    data_p1.extend_from_slice(&b1);

    // Also test CMP -> RAW -> CMP and RAW -> RLE -> RAW -> CMP transitions.
    let mut data_multi = Vec::with_capacity(5 * 131_072);
    data_multi.extend((0..131_072).map(|i| b'a' + (i % 23) as u8)); // blk 0: CMP
    data_multi.extend_from_slice(&b0); // blk 1: RAW (with planted match)
    data_multi.extend(std::iter::repeat_n(0x5Au8, 131_072)); // blk 2: RLE
    let mut b3: Vec<u8> = (0..131_072).map(|_| rng.next_u8()).collect();
    b3.copy_within(200..216, 777); // blk 3: RAW (planted match at dist 577)
    data_multi.extend_from_slice(&b3);
    let mut b4: Vec<u8> = (0..131_072)
        .map(|i| {
            if i < 64 {
                rng.next_u8()
            } else {
                b'0' + (i % 17) as u8
            }
        })
        .collect();
    let src4 = data_multi.len() + 2 - 577;
    b4[2..10].copy_from_slice(&data_multi[src4..src4 + 8]);
    data_multi.extend_from_slice(&b4); // blk 4: CMP

    let all_levels = [
        CompressionLevel::Level(-131_072),
        CompressionLevel::Level(-1000),
        CompressionLevel::Level(-100),
        CompressionLevel::Level(-20),
        CompressionLevel::Level(-7),
        CompressionLevel::Level(-5),
        CompressionLevel::Level(-4),
        CompressionLevel::Level(-3),
        CompressionLevel::Level(-2),
        CompressionLevel::Level(-1),
        CompressionLevel::Uncompressed,
        CompressionLevel::Fastest,
        CompressionLevel::Level(1),
        CompressionLevel::Level(2),
        CompressionLevel::Level(3),
        CompressionLevel::Level(4),
        CompressionLevel::Level(5),
        CompressionLevel::Level(6),
        CompressionLevel::Level(7),
        CompressionLevel::Level(9),
        CompressionLevel::Level(11),
        CompressionLevel::Level(13),
        CompressionLevel::Level(15),
        CompressionLevel::Level(16),
        CompressionLevel::Level(18),
        CompressionLevel::Level(19),
    ];

    let mut comp = Compressor::new(CompressionLevel::Default);
    for &lvl in &all_levels {
        comp.set_level(lvl).set_checksum(true);
        let zst = comp.compress_to_vec(&data_p1, Unstoppable).unwrap();
        verify_both(&format!("oneshot/p1/{lvl:?}"), &data_p1, &zst);

        // Verify the test actually exercised a RAW -> CMP transition for compressed levels.
        if !matches!(lvl, CompressionLevel::Uncompressed) {
            let btypes = frame_block_types(&zst);
            assert!(
                btypes.windows(2).any(|w| w == [0, 2]),
                "expected RAW -> CMP block transition at {lvl:?}, got block types {btypes:?}"
            );
        }

        // Streaming encoder (history-backed MatchState path).
        if !matches!(lvl, CompressionLevel::Level(16..=22)) {
            let mut s_out = Vec::new();
            let mut enc = stream::Encoder::new(&mut s_out, lvl).with_content_checksum(true);
            enc.write_all(&data_p1).unwrap();
            enc.finish().unwrap();
            verify_both(&format!("stream/p1/{lvl:?}"), &data_p1, &s_out);
        }
    }

    // Multi-transition payload across every strategy family.
    for lvl in [
        CompressionLevel::Level(-1000),
        CompressionLevel::Level(-100),
        CompressionLevel::Level(-5),
        CompressionLevel::Level(-3),
        CompressionLevel::Level(-1),
        CompressionLevel::Fastest,
        CompressionLevel::Level(1),
        CompressionLevel::Level(3),
        CompressionLevel::Level(5),
        CompressionLevel::Level(7),
        CompressionLevel::Level(11),
        CompressionLevel::Level(13),
        CompressionLevel::Level(16),
    ] {
        comp.set_level(lvl).set_checksum(false);
        let zst = comp.compress_to_vec(&data_multi, Unstoppable).unwrap();
        verify_both(&format!("oneshot/multi/{lvl:?}"), &data_multi, &zst);
    }
}

/// Borderline high-entropy 16-bit medical/scientific-like multi-block stream
/// crossing 512 KiB and 1 MiB window boundaries (`low_pos > 0`, `IN_PREFIX`),
/// producing alternating RAW and barely-shrinking CMP blocks at negative fast
/// levels (the exact regime that triggered silent corruption in 0.2.0 on
/// silesia/x-ray, silesia/sao, and parquet metadata).
#[test]
fn multiblock_window_rollover_borderline_entropy_all_strategies() {
    let mut rng = Lcg::new(0xdead_beef_cafe_babe);
    let total = 12 * 131_072; // 1.5 MiB = 12 blocks (crosses 512 KiB and 1 MiB windows)
    let mut data = Vec::with_capacity(total);
    for blk in 0..12usize {
        let blk_start = data.len();
        // Mostly high-entropy 16-bit values with sparse local/cross-block repeats
        // so blocks sit right on the RAW vs CMP tipping point.
        for _ in 0..131_072 {
            data.push(rng.next_u8());
        }
        // Inject a small number of repeats (varies per block so some blocks emit RAW and others CMP).
        let n_reps = if blk % 3 == 0 { 1 } else { 25 };
        for r in 0..n_reps {
            let dst = blk_start + 1024 + r * 4096;
            let dist = if blk > 0 && r % 2 == 0 {
                131_072 + 512
            } else {
                384
            };
            if dst >= dist && dst + 24 <= data.len() {
                let src = dst - dist;
                for k in 0..24 {
                    let b = data[src + k];
                    data[dst + k] = b;
                }
            }
        }
    }

    let mut comp = Compressor::new(CompressionLevel::Default);
    for lvl in [
        -1000, -100, -20, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 7, 11, 13,
    ] {
        comp.set_level(CompressionLevel::Level(lvl))
            .set_checksum(true);
        let zst = comp.compress_to_vec(&data, Unstoppable).unwrap();
        verify_both(&format!("borderline-1.5m/L{lvl}"), &data, &zst);
    }

    // Also verify streaming Encoder on negative + positive levels across window rollover.
    for lvl in [-100, -5, -3, 1, 3, 11] {
        let mut s_out = Vec::new();
        let mut enc = stream::Encoder::new(&mut s_out, CompressionLevel::Level(lvl));
        enc.write_all(&data).unwrap();
        enc.finish().unwrap();
        verify_both(&format!("stream-borderline-1.5m/L{lvl}"), &data, &s_out);
    }
}

/// Verify `CompressionLevel::Fastest` keeps Huffman and FSE repeat tables in
/// sync across Raw-block fallbacks (including partial last blocks < 128 KiB).
#[test]
fn fastest_raw_block_fallback_preserves_entropy_tables() {
    let mut rng = Lcg::new(0xfeed_face_1234_5678);
    let mut b0: Vec<u8> = (0..131_072).map(|_| rng.next_u8()).collect();
    // Single 6-byte match -> 1 sequence (would commit RLE FSE tables), but block
    // is larger than 128 KiB so Fastest MUST fall back to Raw without committing.
    b0.copy_within(1000..1006, 2000);

    // Block 1: identical single sequence + compressible run so it emits Compressed
    // and would try Repeat_Mode if block 0 had leaked its FSE tables!
    let mut b1: Vec<u8> = (0..131_072).map(|_| rng.next_u8()).collect();
    b1.copy_within(1000..1006, 2000);
    b1[4000..12_000].fill(b'Z');

    // Block 2: small incompressible tail (< 128 KiB) -> must emit Raw, not oversized Compressed.
    let b2: Vec<u8> = (0..257).map(|_| rng.next_u8()).collect();

    let mut data = Vec::with_capacity(b0.len() + b1.len() + b2.len());
    data.extend_from_slice(&b0);
    data.extend_from_slice(&b1);
    data.extend_from_slice(&b2);

    // One-shot Compressor
    let zst = zenzstd::compress(&data, CompressionLevel::Fastest);
    verify_both("oneshot/fastest-raw-fallback", &data, &zst);

    // Streaming Encoder (uses legacy MatchGeneratorDriver / compress_fastest)
    let mut s_out = Vec::new();
    let mut enc = stream::Encoder::new(&mut s_out, CompressionLevel::Fastest);
    enc.write_all(&data).unwrap();
    enc.finish().unwrap();
    let btypes = frame_block_types(&s_out);
    assert_eq!(
        btypes,
        vec![0, 2, 0],
        "expected [Raw, Compressed, Raw] for Fastest, got {btypes:?}"
    );
    verify_both("stream/fastest-raw-fallback", &data, &s_out);
}

/// Verify L13+ post-match sequence splitting handles Raw-block fallback in an
/// earlier partition without corrupting repcodes in later partitions or blocks.
#[test]
fn l13_post_split_mixed_blocks_roundtrip() {
    let mut rng = Lcg::new(0x0bad_c0de_55aa_1122);
    // 256 KiB alternating repetitive and high-entropy slices (triggers both
    // pre-splitting and post-match sequence splitting at L13..=L19).
    let mut data = Vec::with_capacity(262_144);
    for chunk in 0..8 {
        if chunk % 2 == 0 {
            let pat = match chunk % 4 {
                0 => b"alpha-beta-gamma-delta-0123456789 " as &[u8],
                _ => b"000111222333444555666777888999\n",
            };
            let target = data.len() + 32_768;
            while data.len() < target {
                let take = pat.len().min(target - data.len());
                data.extend_from_slice(&pat[..take]);
            }
        } else {
            let start = data.len();
            for _ in 0..32_768 {
                data.push(rng.next_u8());
            }
            // Plant a few matches inside the noisy region
            for k in 0..4 {
                let dst = start + 2000 + k * 4000;
                data.copy_within(dst - 333..dst - 333 + 12, dst);
            }
        }
    }

    for lvl in [13, 15, 16, 18, 19] {
        let zst = zenzstd::compress(&data, CompressionLevel::Level(lvl));
        verify_both(&format!("post-split/L{lvl}"), &data, &zst);
    }
}

/// Verify explicit `Compressor::with_window_log` is honored on multi-block
/// dictionary frames (both raw and formatted RFC 8878 dictionaries) and never
/// emits offsets past the declared window.
#[test]
fn custom_window_log_honored_with_dictionary() {
    let dict_bytes: Vec<u8> = (0..16_384).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let raw_dict = EncoderDictionary::new_raw(77, dict_bytes.clone());
    let dec_raw_dict = DecoderDictionary::new_raw(77, dict_bytes.clone());

    let mut payload = Vec::new();
    payload.extend_from_slice(&dict_bytes[100..600]);
    payload.extend_from_slice(&dict_bytes[15_000..16_384]);
    payload.extend_from_slice(&dict_bytes[100..600]);
    payload.extend_from_slice(&dict_bytes[15_000..16_384]);

    let mut dec = Decompressor::new().with_dictionary(dec_raw_dict);
    for wlog in [10u32, 11, 12] {
        for lvl in [-5, -1, 1, 3, 7, 11, 13, 16] {
            let mut comp = Compressor::new(CompressionLevel::Level(lvl))
                .with_window_log(Some(wlog))
                .with_dictionary(raw_dict.clone());
            let zst = comp.compress_to_vec(&payload, Unstoppable).unwrap();
            let out = dec
                .decompress_to_vec(&zst, Unstoppable)
                .unwrap_or_else(|e| {
                    panic!("raw dict+wlog={wlog} L{lvl} zenzstd decode failed: {e:?}")
                });
            assert_eq!(out, payload, "raw dict+wlog={wlog} L{lvl} mismatch");
        }
    }

    // Also test a trained RFC 8878 formatted dictionary against C libzstd!
    let samples: Vec<Vec<u8>> = (0..32)
        .map(|i| {
            let mut s = format!(
                "{{\"id\":{i},\"kind\":\"telemetry\",\"host\":\"node-{}\",\"tags\":[\"a\",\"b\",\"c\"]}}",
                i % 7
            )
            .into_bytes();
            s.extend_from_slice(&dict_bytes[i * 128..i * 128 + 256]);
            s
        })
        .collect();
    let sample_refs: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    let formatted_dict = train_from_samples(&sample_refs, 8192).unwrap();

    let mut multi_payload = Vec::new();
    for s in &samples[..12] {
        multi_payload.extend_from_slice(s);
    }

    let mut fdec = Decompressor::new()
        .with_dictionary_bytes(&formatted_dict)
        .unwrap();
    for wlog in [10u32, 12] {
        for lvl in [-5, 1, 3, 7, 11, 13] {
            let mut comp = Compressor::new(CompressionLevel::Level(lvl))
                .with_window_log(Some(wlog))
                .with_formatted_dictionary(&formatted_dict)
                .unwrap();
            let zst = comp.compress_to_vec(&multi_payload, Unstoppable).unwrap();
            let out = fdec
                .decompress_to_vec(&zst, Unstoppable)
                .unwrap_or_else(|e| {
                    panic!("formatted dict+wlog={wlog} L{lvl} zenzstd failed: {e:?}")
                });
            assert_eq!(out, multi_payload);

            // Cross-check against C libzstd with the same formatted dictionary!
            let mut c_dec = zstd::bulk::Decompressor::with_dictionary(&formatted_dict).unwrap();
            let c_out = c_dec
                .decompress(&zst, multi_payload.len() + 1024)
                .unwrap_or_else(|e| {
                    panic!("formatted dict+wlog={wlog} L{lvl} C libzstd failed: {e}")
                });
            assert_eq!(c_out, multi_payload);
        }
    }
}

/// Verify LDM with Raw-block fallback and distant duplicates across strategies
/// (including negative fast levels and levels where LDM repcodes exceed the
/// strategy's default `window_size`).
#[test]
fn ldm_raw_block_fallback_and_oversized_repcodes() {
    let mut rng = Lcg::new(0xabcd_ef01_2345_6789);
    let dup: Vec<u8> = (0..4096).map(|_| rng.next_u8()).collect();

    let mut data = Vec::with_capacity(1_200_000);
    // Block 0: starts with `dup`, rest incompressible
    data.extend_from_slice(&dup);
    for _ in 0..(131_072 - dup.len()) {
        data.push(rng.next_u8());
    }
    // Blocks 1..6: incompressible random blocks (> 512 KiB gap, exceeding L-5/L1 512 KiB window!)
    for _ in 0..(6 * 131_072) {
        data.push(rng.next_u8());
    }
    // Block 7: contains `dup` again (LDM match with offset ~ 917 KiB > 512 KiB!)
    // followed by noisy bytes so the block may fall back to RAW or CMP.
    data.extend_from_slice(&dup[..128]);
    for _ in 0..(131_072 - 128) {
        data.push(rng.next_u8());
    }
    // Block 8: compressible block right after LDM block (verifies repcodes + raw fallback).
    for i in 0..131_072 {
        data.push(b'a' + (i % 19) as u8);
    }

    for lvl in [-5, -1, 1, 3, 7, 11, 13] {
        let mut comp = Compressor::new(CompressionLevel::Level(lvl))
            .with_ldm(true)
            .with_checksum(true);
        let zst = comp.compress_to_vec(&data, Unstoppable).unwrap();
        verify_both(&format!("ldm-raw-fallback/L{lvl}"), &data, &zst);
    }
}

/// Regression test for `stream::Encoder::flush()` on 1-byte and tiny irregular
/// chunks across `Fastest` (where 1-byte flushes previously triggered a
/// shift-right overflow in `SuffixStore::key`) as well as negative and positive
/// compression levels.
#[test]
fn streaming_flush_tiny_chunks_all_levels() {
    let payload: Vec<u8> = [
        &[255u8, 43, 9, 9, 0, 0][..],
        b"repeat-me-12345 repeat-me-12345 ",
        &[139u8; 7][..],
        b"x",
        b"repeat-me-12345 tail-bytes!",
    ]
    .concat();

    for lvl in [
        CompressionLevel::Uncompressed,
        CompressionLevel::Fastest,
        CompressionLevel::Level(-100),
        CompressionLevel::Level(-5),
        CompressionLevel::Level(-1),
        CompressionLevel::Level(1),
        CompressionLevel::Default,
        CompressionLevel::Level(7),
        CompressionLevel::Level(13),
    ] {
        // 1-byte writes with flush after every single byte.
        let mut out1 = Vec::new();
        {
            let mut enc = stream::Encoder::new(&mut out1, lvl).with_content_checksum(true);
            for &b in &payload {
                enc.write_all(&[b]).unwrap();
                enc.flush().unwrap();
            }
            enc.finish().unwrap();
        }
        verify_both(&format!("stream-1b-flush/{lvl:?}"), &payload, &out1);

        // 1-byte write + flush, then multi-byte write + flush (exact crash pattern).
        let mut out2 = Vec::new();
        {
            let mut enc = stream::Encoder::new(&mut out2, lvl);
            enc.write_all(&payload[..1]).unwrap();
            enc.flush().unwrap();
            enc.write_all(&payload[1..]).unwrap();
            enc.finish().unwrap();
        }
        verify_both(&format!("stream-1b-then-rest/{lvl:?}"), &payload, &out2);
    }
}
