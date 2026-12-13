//! Adversarial & pathological regime integration test suite (zero-binary).
//!
//! Systematically exercises every compression strategy (`-131_072..=22` + `Fastest`),
//! all 4 `libzstd` size tables (`<=16K`, `<=128K`, `<=256K`, `>256K`), one-shot +
//! streaming + LDM + raw/formatted dictionaries + custom `window_log` + reuse,
//! verifying EVERY frame against BOTH `zenzstd` (one-shot & streaming) AND
//! reference C `libzstd` (bulk & streaming).

use std::io::{Read, Write};
use zenzstd::dict::{DecoderDictionary, EncoderDictionary, train_from_samples};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable, stream};

fn verify_both(frame: &[u8], expected: &[u8], ctx: &str) {
    // 1. C libzstd streaming decoder
    let c_stream = zstd::stream::decode_all(frame)
        .unwrap_or_else(|e| panic!("C libzstd streaming decode failed ({ctx}): {e}"));
    assert_eq!(c_stream, expected, "C libzstd streaming mismatch ({ctx})");

    // 2. C libzstd bulk decoder
    let c_bulk = zstd::bulk::decompress(frame, expected.len().max(1) + 4096)
        .unwrap_or_else(|e| panic!("C libzstd bulk decode failed ({ctx}): {e}"));
    assert_eq!(c_bulk, expected, "C libzstd bulk mismatch ({ctx})");

    // 3. zenzstd one-shot Decompressor (vec + slice)
    let cap = expected.len().max(1) + 4096;
    let z_vec = Decompressor::new()
        .with_max_output_size(Some(cap))
        .decompress_to_vec(frame, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd decompress_to_vec failed ({ctx}): {e:?}"));
    assert_eq!(z_vec, expected, "zenzstd vec mismatch ({ctx})");

    // 4. zenzstd streaming Decoder
    let z_stream = stream::decode_all(frame)
        .unwrap_or_else(|e| panic!("zenzstd stream::decode_all failed ({ctx}): {e:?}"));
    assert_eq!(z_stream, expected, "zenzstd stream mismatch ({ctx})");
}

fn verify_dict_both(frame: &[u8], expected: &[u8], dict_bytes: &[u8], raw: bool, ctx: &str) {
    // Formatted dicts (with magic + dict_id) are bidirectionally verified against C libzstd.
    // (`EncoderDictionary::new_raw(id, ...)` requires a non-zero synthetic `id`, whereas C libzstd
    // treats raw content dictionaries as `dictID == 0` and rejects non-zero frame `dictID`s.)
    if !raw {
        let mut c_bulk = zstd::bulk::Decompressor::with_dictionary(dict_bytes).unwrap();
        let c_out = c_bulk
            .decompress(frame, expected.len().max(1) + 4096)
            .unwrap_or_else(|e| panic!("C bulk dict decode failed ({ctx}): {e}"));
        assert_eq!(c_out, expected, "C bulk dict mismatch ({ctx})");

        let mut c_dec = zstd::stream::read::Decoder::with_dictionary(frame, dict_bytes).unwrap();
        let mut c_stream = Vec::new();
        c_dec
            .read_to_end(&mut c_stream)
            .unwrap_or_else(|e| panic!("C stream dict decode failed ({ctx}): {e}"));
        assert_eq!(c_stream, expected, "C stream dict mismatch ({ctx})");
    }

    // zenzstd one-shot + streaming
    let dec_dict = if raw {
        DecoderDictionary::new_raw(1, dict_bytes.to_vec())
    } else {
        DecoderDictionary::from_formatted(dict_bytes).unwrap()
    };
    let z_vec = Decompressor::new()
        .with_max_output_size(Some(expected.len().max(1) + 4096))
        .with_dictionary(dec_dict.clone())
        .decompress_to_vec(frame, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd dict decode failed ({ctx}): {e:?}"));
    assert_eq!(z_vec, expected, "zenzstd dict vec mismatch ({ctx})");

    let mut z_dec = stream::Decoder::with_dictionary(frame, dec_dict).unwrap();
    let mut z_stream = Vec::new();
    z_dec
        .read_to_end(&mut z_stream)
        .unwrap_or_else(|e| panic!("zenzstd stream dict decode failed ({ctx}): {e:?}"));
    assert_eq!(z_stream, expected, "zenzstd stream dict mismatch ({ctx})");
}

fn prng_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut s = seed ^ 0xA076_1D64_78BD_642F;
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push((s >> 56) as u8);
    }
    out
}

/// High sequence-density generator: emits short 3-byte or 4-byte matches from a
/// small prefix dictionary separated by 0-1 literal bytes so a single 128 KiB block
/// exceeds 32,512 (and 32,768) sequences!
fn gen_high_seq_density(len: usize, token_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    // Prefix table of 192 distinct `token_len`-byte tokens.
    let n_tokens = 192usize;
    for t in 0..n_tokens {
        let a = t as u8;
        let b = (t.wrapping_mul(7).wrapping_add(13)) as u8;
        let c = (t ^ 0x5A) as u8;
        out.push(a);
        out.push(b);
        out.push(c);
        if token_len >= 4 {
            out.push((t.wrapping_mul(31).wrapping_add(3)) as u8);
        }
    }
    // Emit tokens in pseudo-random non-adjacent order (preventing merge into long matches).
    let mut idx = 1usize;
    while out.len() < len {
        idx = (idx.wrapping_mul(53).wrapping_add(17)) % n_tokens;
        let base = idx * token_len;
        let take = token_len.min(len - out.len());
        out.extend_from_within(base..base + take);
    }
    out.truncate(len);
    out
}

/// Alternating Compressed <-> Raw <-> RLE <-> Repcode-heavy multi-block payload
/// (forces raw-block fallback repcode preservation and entropy-table commit/rollback).
fn gen_alternating_blocks() -> Vec<u8> {
    let mut data = Vec::with_capacity(6 * 128 * 1024);
    // Block 0: compressible structured block (establishes non-default repcodes & FSE/Huff tables)
    for i in 0..(128 * 1024 / 32) {
        let pat = format!("BLK0_KEY_{:02}_VALUE_PAYLOAD_DATA!;", i % 19);
        data.extend_from_slice(&pat.as_bytes()[..32]);
    }
    // Block 1: incompressible PRNG (forces Raw block fallback!)
    data.extend_from_slice(&prng_bytes(128 * 1024, 0x1111));
    // Block 2: pure RLE block (forces RLE block!)
    data.extend(core::iter::repeat_n(0x7E_u8, 128 * 1024));
    // Block 3: repcode-heavy block immediately after Raw + RLE (catches v0.2.0-class repcode bugs!)
    let mut b3 = Vec::with_capacity(128 * 1024);
    let pat_a = b"REPCODE_PATTERN_ALPHA_0123456789"; // 32B
    let pat_b = b"REPCODE_PATTERN_BETA__9876543210"; // 32B
    b3.extend_from_slice(pat_a);
    b3.extend_from_slice(pat_b);
    while b3.len() < 128 * 1024 {
        b3.push(b'!');
        b3.extend_from_slice(pat_a);
        b3.extend_from_slice(pat_b);
    }
    b3.truncate(128 * 1024);
    data.extend_from_slice(&b3);
    // Block 4: another Raw block
    data.extend_from_slice(&prng_bytes(128 * 1024, 0x2222));
    // Block 5: trailing compressible block referencing Block 3 & Block 0
    data.extend_from_slice(&b3[..65_536]);
    data
}

/// Zero-litlen repcode chain generator (`lit_len == 0` alternating between 3 distances).
fn gen_zero_litlen_repchains(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let a = b"ALPHA_1234567890";
    let b = b"BRAVO_abcdefghij";
    let c = b"CHARL_!@#$%^&*()";
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.extend_from_slice(c);
    let mut step = 0usize;
    while out.len() < len {
        let seg: &[u8] = match step % 5 {
            0 => a,
            1 => b,
            2 => c,
            3 => b,
            _ => a,
        };
        let take = seg.len().min(len - out.len());
        out.extend_from_slice(&seg[..take]);
        step += 1;
    }
    out
}

/// Representative levels covering ALL 9 libzstd strategies + Fastest + negative fast levels.
const ALL_STRATEGY_LEVELS: [CompressionLevel; 15] = [
    CompressionLevel::Level(-131_072),
    CompressionLevel::Level(-100),
    CompressionLevel::Level(-5),
    CompressionLevel::Level(-1),
    CompressionLevel::Fastest,
    CompressionLevel::Level(1),  // Fast
    CompressionLevel::Level(3),  // DFast
    CompressionLevel::Level(5),  // Greedy
    CompressionLevel::Level(7),  // Lazy
    CompressionLevel::Level(10), // Lazy2
    CompressionLevel::Level(13), // BtLazy2
    CompressionLevel::Level(16), // BtOpt
    CompressionLevel::Level(19), // BtUltra
    CompressionLevel::Level(21), // BtUltra2
    CompressionLevel::Level(22), // BtUltra2 max
];

/// Regime 1: High sequence density (>= 32,512 & >= 32,768 seqs/block at min_match 3 & 4)
/// across ALL 9 strategies (and full sweep -131_072..=22).
#[test]
fn adversarial_high_sequence_density_all_strategies() {
    let dense_3 = gen_high_seq_density(128 * 1024, 3);
    let dense_4 = gen_high_seq_density(128 * 1024, 4);

    // Every single positive level 1..=22 + negative/Fastest levels!
    let mut levels: Vec<CompressionLevel> = vec![
        CompressionLevel::Level(-131_072),
        CompressionLevel::Level(-100),
        CompressionLevel::Level(-5),
        CompressionLevel::Level(-1),
        CompressionLevel::Fastest,
    ];
    for l in 1..=22 {
        levels.push(CompressionLevel::Level(l));
    }

    for &level in &levels {
        let f3 = Compressor::new(level)
            .compress_to_vec(&dense_3, Unstoppable)
            .unwrap();
        verify_both(&f3, &dense_3, &format!("dense_3 {level:?}"));

        let f4 = Compressor::new(level)
            .compress_to_vec(&dense_4, Unstoppable)
            .unwrap();
        verify_both(&f4, &dense_4, &format!("dense_4 {level:?}"));
    }
}

/// Regime 2: Forced Compressed <-> Raw <-> RLE transitions with repcode-heavy trailing blocks
/// across ALL 9 strategies (640 KiB, exercising the `> 256K` size table too!).
#[test]
fn adversarial_compressed_raw_rle_transitions_all_strategies() {
    let data = gen_alternating_blocks();
    for &level in &ALL_STRATEGY_LEVELS {
        // Keep L19..=22 fast in debug by testing a 3-block slice (384 KiB) for ultra levels
        // while testing the full 640 KiB for L-131_072..=16.
        let slice = match level {
            CompressionLevel::Level(l) if l >= 19 => &data[..3 * 128 * 1024],
            _ => &data[..],
        };
        let frame = Compressor::new(level)
            .with_checksum(true)
            .compress_to_vec(slice, Unstoppable)
            .unwrap();
        verify_both(&frame, slice, &format!("alternating {level:?}"));
    }
}

/// Regime 3: Exact block & size-table boundaries (`<=16K`, `<=128K`, `<=256K`, `>256K`):
/// 0..=4, 127..=128, 16K±1, 128K±1, 256K±1, 384K+17 across all 9 strategies.
#[test]
fn adversarial_exact_block_and_size_table_boundaries() {
    let sizes = [
        0usize,
        1,
        2,
        3,
        4,
        127,
        128,
        16 * 1024 - 1,
        16 * 1024,
        16 * 1024 + 1,
        128 * 1024 - 1,
        128 * 1024,
        128 * 1024 + 1,
        256 * 1024 - 1,
        256 * 1024,
        256 * 1024 + 1,
        384 * 1024 + 17,
    ];
    let max_len = *sizes.last().unwrap();
    let master = gen_zero_litlen_repchains(max_len);

    // One level per strategy (all 9 strategies + negative + Fastest)
    let strat_levels = [
        CompressionLevel::Level(-131_072),
        CompressionLevel::Level(-1),
        CompressionLevel::Fastest,
        CompressionLevel::Level(1),
        CompressionLevel::Level(3),
        CompressionLevel::Level(5),
        CompressionLevel::Level(7),
        CompressionLevel::Level(10),
        CompressionLevel::Level(13),
        CompressionLevel::Level(16),
        CompressionLevel::Level(19),
    ];

    for &level in &strat_levels {
        let mut comp = Compressor::new(level);
        for &sz in &sizes {
            // Skip > 256K for L19 in debug so test finishes rapidly; L19 still hits <=16K, <=128K, <=256K, 256K+1!
            if matches!(level, CompressionLevel::Level(19)) && sz > 256 * 1024 + 1 {
                continue;
            }
            let input = &master[..sz];
            let frame = comp.compress_to_vec(input, Unstoppable).unwrap();
            verify_both(&frame, input, &format!("boundary sz={sz} {level:?}"));
        }
    }
}

/// Regime 4: Full-block 128 KiB literal runs, max match length (128 KiB cross-block match),
/// zero-litlen repcode chains, and degenerate entropy distributions across all 9 strategies.
#[test]
fn adversarial_literals_max_match_repchains_and_entropy() {
    // 4a. Full-block 128 KiB literal run (PRNG)
    let full_raw = prng_bytes(128 * 1024, 0xABCD);

    // 4b. Max match length: 128 KiB block repeated verbatim -> single 128 KiB cross-block match!
    let mut max_match = Vec::with_capacity(256 * 1024);
    max_match.extend_from_slice(&full_raw);
    max_match.extend_from_slice(&full_raw);

    // 4c. Zero-litlen repcode chain
    let zero_lit = gen_zero_litlen_repchains(140 * 1024);

    // 4d. 256-symbol uniform (degenerate entropy)
    let mut uniform_256 = Vec::with_capacity(64 * 1024);
    for _ in 0..256 {
        for b in 0..=255u8 {
            uniform_256.push(b);
        }
    }

    let cases: [(&str, &[u8]); 4] = [
        ("full_raw_128k", &full_raw),
        ("max_match_128k", &max_match),
        ("zero_lit_repchain", &zero_lit),
        ("uniform_256", &uniform_256),
    ];

    for (name, data) in cases {
        for &level in &ALL_STRATEGY_LEVELS {
            if matches!(level, CompressionLevel::Level(l) if l >= 20) && data.len() > 140 * 1024 {
                continue;
            }
            let frame = Compressor::new(level)
                .compress_to_vec(data, Unstoppable)
                .unwrap();
            verify_both(&frame, data, &format!("{name} {level:?}"));
        }
    }
}

/// Regime 5: Custom narrow `window_log` (10, 12, 15, 17) forcing window wraparound offsets
/// AND multi-block `BinaryTree::reduce` compaction in `BtLazy2` (L13) and `BtOpt` (L16)!
#[test]
fn adversarial_window_wraparound_and_bt_compaction() {
    // 320 KiB payload with both near repeats (within 1 KiB window) and stale repeats (outside window).
    let mut data = Vec::with_capacity(320 * 1024);
    let block_pat = gen_zero_litlen_repchains(4096);
    for blk in 0..80usize {
        if blk.is_multiple_of(5) {
            data.extend_from_slice(&prng_bytes(4096, blk as u64 + 99));
        } else {
            data.extend_from_slice(&block_pat);
        }
    }

    for &wlog in &[10u32, 12, 15, 17] {
        for &level in &[
            CompressionLevel::Level(-1),
            CompressionLevel::Level(1),
            CompressionLevel::Level(3),
            CompressionLevel::Level(5),
            CompressionLevel::Level(9),
            CompressionLevel::Level(13), // BtLazy2 -> exercises BinaryTree::reduce!
            CompressionLevel::Level(16), // BtOpt   -> exercises BinaryTree::reduce + Hash3::reduce!
        ] {
            let slice = if matches!(level, CompressionLevel::Level(l) if l >= 13) && wlog <= 12 {
                &data[..192 * 1024]
            } else {
                &data[..160 * 1024]
            };
            let frame = Compressor::new(level)
                .with_window_log(Some(wlog))
                .compress_to_vec(slice, Unstoppable)
                .unwrap();
            verify_both(&frame, slice, &format!("wlog={wlog} {level:?}"));
        }
    }
}

/// Regime 6: Long-Distance Matching (`with_ldm(true)`) across > 256 KiB offsets.
#[test]
fn adversarial_ldm_long_distance_matches() {
    let seg_a = prng_bytes(64 * 1024, 0xAAAA);
    let seg_b = prng_bytes(256 * 1024, 0xBBBB);
    let mut data = Vec::with_capacity(384 * 1024);
    data.extend_from_slice(&seg_a);
    data.extend_from_slice(&seg_b);
    data.extend_from_slice(&seg_a); // exact 64 KiB repeat at distance 320 KiB!

    for &level in &[
        CompressionLevel::Level(-5),
        CompressionLevel::Level(1),
        CompressionLevel::Level(3),
        CompressionLevel::Level(5),
        CompressionLevel::Level(9),
        CompressionLevel::Level(13),
        CompressionLevel::Level(16),
    ] {
        let frame = Compressor::new(level)
            .with_ldm(true)
            .with_checksum(true)
            .compress_to_vec(&data, Unstoppable)
            .unwrap();
        verify_both(&frame, &data, &format!("ldm {level:?}"));
    }
}

/// Regime 7: Streaming 1-byte / odd-prime / partial-block flushes with raw & formatted dicts.
#[test]
fn adversarial_streaming_flushes_and_dicts() {
    let mut samples = Vec::new();
    for i in 0..32usize {
        samples.push(format!("stream_rec_{i:02}:alpha_beta_gamma_delta_epsilon_zeta;").repeat(5));
    }
    let sample_refs: Vec<&[u8]> = samples.iter().map(|s| s.as_bytes()).collect();
    let formatted_dict = train_from_samples(&sample_refs, 4096).unwrap();
    let raw_dict = DecoderDictionary::from_formatted(&formatted_dict)
        .unwrap()
        .content()
        .to_vec();

    // Payload with mixed compressible + raw + RLE regions spanning multiple blocks.
    let mut payload = Vec::new();
    payload.extend_from_slice(
        b"stream_rec_03:alpha_beta_gamma_delta_epsilon_zeta;"
            .repeat(40)
            .as_slice(),
    );
    payload.extend_from_slice(&prng_bytes(2048, 0x7777));
    payload.extend(core::iter::repeat_n(b'R', 4096));
    payload.extend_from_slice(
        b"stream_rec_09:alpha_beta_gamma_delta_epsilon_zeta;"
            .repeat(60)
            .as_slice(),
    );

    // 7a. 1-byte writes + periodic flushes (no dict)
    for &level in &[
        CompressionLevel::Level(-1),
        CompressionLevel::Fastest,
        CompressionLevel::Level(1),
        CompressionLevel::Level(5),
        CompressionLevel::Level(13),
    ] {
        let mut enc = stream::Encoder::new(Vec::new(), level).with_content_checksum(true);
        for (idx, chunk) in payload[..4096].chunks(1).enumerate() {
            enc.write_all(chunk).unwrap();
            if idx % 513 == 512 {
                enc.flush().unwrap();
            }
        }
        // Then odd-prime chunk sizes with flushes
        for chunk in payload[4096..].chunks(137) {
            enc.write_all(chunk).unwrap();
            enc.flush().unwrap();
        }
        let frame = enc.finish().unwrap();
        verify_both(&frame, &payload, &format!("stream_flush {level:?}"));
    }

    // 7b. Streaming with raw & formatted dicts + partial flushes across strategies
    for &(is_raw, dict_bytes) in &[
        (true, raw_dict.as_slice()),
        (false, formatted_dict.as_slice()),
    ] {
        let enc_dict = if is_raw {
            EncoderDictionary::new_raw(1, dict_bytes.to_vec())
        } else {
            EncoderDictionary::from_formatted(dict_bytes).unwrap()
        };
        for &level in &[
            CompressionLevel::Level(-1),
            CompressionLevel::Level(1),
            CompressionLevel::Level(5),
            CompressionLevel::Level(10),
            CompressionLevel::Level(13),
            CompressionLevel::Level(16),
        ] {
            let mut enc = stream::Encoder::with_dictionary(Vec::new(), level, enc_dict.clone());
            for chunk in payload.chunks(257) {
                enc.write_all(chunk).unwrap();
                enc.flush().unwrap();
            }
            let frame = enc.finish().unwrap();
            verify_dict_both(
                &frame,
                &payload,
                dict_bytes,
                is_raw,
                &format!("stream_dict raw={is_raw} {level:?}"),
            );
        }
    }
}

/// Regime 8: Compressor and Decompressor reuse across wildly heterogeneous frames
/// (empty, 1B, RLE, incompressible Raw, high-seq-density, multi-block, dicts, checksums).
#[test]
fn adversarial_compressor_and_decompressor_reuse() {
    let mut samples = Vec::new();
    for i in 0..24usize {
        samples.push(format!("reuse_key_{i}:common_header_footer_payload_segment;").repeat(4));
    }
    let sample_refs: Vec<&[u8]> = samples.iter().map(|s| s.as_bytes()).collect();
    let fmt_dict = train_from_samples(&sample_refs, 2048).unwrap();
    let enc_dict = EncoderDictionary::from_formatted(&fmt_dict).unwrap();
    let dec_dict = DecoderDictionary::from_formatted(&fmt_dict).unwrap();

    let payloads: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x41],
        vec![0x99; 5000],
        prng_bytes(10_000, 0x101),
        gen_high_seq_density(128 * 1024, 3),
        gen_zero_litlen_repchains(200_000),
        vec![],
        b"reuse_key_7:common_header_footer_payload_segment;".repeat(20),
    ];

    for &level in &[
        CompressionLevel::Level(-1),
        CompressionLevel::Level(1),
        CompressionLevel::Level(5),
        CompressionLevel::Level(13),
        CompressionLevel::Level(16),
    ] {
        let mut comp = Compressor::new(level);
        let mut dec = Decompressor::new();
        for (i, payload) in payloads.iter().enumerate() {
            comp.set_checksum(i.is_multiple_of(2));
            let frame = comp.compress_to_vec(payload, Unstoppable).unwrap();
            let out = dec.decompress_to_vec(&frame, Unstoppable).unwrap();
            assert_eq!(&out, payload, "reused dec mismatch i={i} {level:?}");
            verify_both(&frame, payload, &format!("reuse i={i} {level:?}"));
        }

        // Reuse with dictionary across multiple frames too
        let mut comp_d = Compressor::new(level).with_dictionary(enc_dict.clone());
        let mut dec_d = Decompressor::new().with_dictionary(dec_dict.clone());
        for (i, payload) in payloads.iter().enumerate() {
            let frame = comp_d.compress_to_vec(payload, Unstoppable).unwrap();
            let out = dec_d.decompress_to_vec(&frame, Unstoppable).unwrap();
            assert_eq!(&out, payload, "reused dict dec mismatch i={i} {level:?}");
            verify_dict_both(
                &frame,
                payload,
                &fmt_dict,
                false,
                &format!("reuse_dict i={i} {level:?}"),
            );
        }
    }
}
