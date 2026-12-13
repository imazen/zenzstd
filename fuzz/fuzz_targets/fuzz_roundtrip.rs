#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};

#[derive(Debug, Arbitrary)]
struct RoundtripInput {
    /// Compression level index across negative fast levels, presets, and 1..=22.
    level: u8,
    /// Bit 0: checksum, bit 1: LDM, bits 2..=5: optional window_log (0 = default, 1..=12 => 10..=21),
    /// bits 6..=7: structured adversarial payload mode (0 = raw `data`, 1 = high-seq-density 3B/4B,
    /// 2 = alternating Compressed/Raw/RLE, 3 = zero-litlen repchain).
    flags: u8,
    /// Optional second level for testing Compressor reuse across two frames.
    level2: u8,
    /// Split point for optional 2-frame Compressor reuse (`0` = single frame).
    split: u16,
    /// The data (or seed bytes in adversarial modes) to compress.
    data: Vec<u8>,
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

fn expand_adversarial(mode: u8, seed_data: &[u8], max_len: usize) -> Vec<u8> {
    match mode {
        1 => {
            // High sequence density (>= 32,512 seqs/block at min_match 3 or 4).
            let tok_len = if seed_data.first().copied().unwrap_or(0) & 1 == 0 {
                3usize
            } else {
                4usize
            };
            let len = (132 * 1024).min(max_len);
            let mut out = Vec::with_capacity(len);
            let n_tokens = 192usize;
            let s0 = seed_data.get(1).copied().unwrap_or(1) as usize;
            for t in 0..n_tokens {
                let v = t.wrapping_add(s0);
                out.push(v as u8);
                out.push((v.wrapping_mul(7).wrapping_add(13)) as u8);
                out.push((v ^ 0x5A) as u8);
                if tok_len == 4 {
                    out.push((v.wrapping_mul(31).wrapping_add(3)) as u8);
                }
            }
            let mut idx = (s0 % n_tokens).max(1);
            while out.len() < len {
                idx = (idx.wrapping_mul(53).wrapping_add(17)) % n_tokens;
                let src = idx * tok_len;
                let take = tok_len.min(len - out.len());
                for k in 0..take {
                    let b = out[src + k];
                    out.push(b);
                }
            }
            out
        }
        2 => {
            // Alternating Compressed -> Raw (PRNG) -> RLE -> Repcode-heavy blocks.
            let blk = (64 * 1024).min(max_len / 4).max(1024);
            let mut out = Vec::with_capacity(blk * 4);
            let seed = seed_data.first().copied().unwrap_or(7) as u64;
            let pat = b"ALT_BLOCK_REPCODE_PATTERN_012345";
            while out.len() < blk {
                out.extend_from_slice(pat);
            }
            out.truncate(blk);
            let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
            for _ in 0..blk {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                out.push((s >> 56) as u8);
            }
            out.resize(out.len() + blk, (seed as u8).wrapping_add(0x41));
            for i in 0..(blk / pat.len()) {
                out.push(b'!' ^ (i as u8 & 1));
                out.extend_from_slice(pat);
            }
            out.truncate(max_len);
            out
        }
        _ => {
            // Zero-litlen repcode chains.
            let len = (140 * 1024).min(max_len);
            let mut out = Vec::with_capacity(len);
            let a = b"ALPHA_1234567890";
            let b = b"BRAVO_abcdefghij";
            let c = b"CHARL_!@#$%^&*()";
            let pats: [&[u8; 16]; 5] = [a, b, c, b, a];
            let mut step = seed_data.first().copied().unwrap_or(0) as usize;
            while out.len() < len {
                let pat = pats[step % pats.len()];
                let take = pat.len().min(len - out.len());
                out.extend_from_slice(&pat[..take]);
                step += 1;
            }
            out
        }
    }
}

fn verify_frame(expected: &[u8], compressed: &[u8], decoder: &mut Decompressor, ctx: &str) {
    let decompressed = decoder
        .decompress_to_vec(compressed, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd decode failed ({ctx}): {e:?}"));
    assert_eq!(
        expected,
        decompressed.as_slice(),
        "zenzstd mismatch ({ctx})"
    );

    let c_decoded = zstd::stream::decode_all(compressed)
        .unwrap_or_else(|e| panic!("C libzstd decode failed ({ctx}): {e}"));
    assert_eq!(expected, c_decoded.as_slice(), "C libzstd mismatch ({ctx})");
}

// Compress with zenzstd across all levels (negative fast, presets, 1..=22),
// checksum/LDM/window_log combinations, structured adversarial regimes, and
// Compressor reuse, then verify byte-exact roundtrip against BOTH
// zenzstd::Decompressor and C libzstd.
fuzz_target!(|input: RoundtripInput| {
    if input.data.len() > 512 * 1024 {
        return;
    }

    let level = level_from_byte(input.level);
    let checksum = (input.flags & 1) != 0;
    let ldm = (input.flags & 2) != 0;
    let wlog_code = (input.flags >> 2) & 0x0F;
    let mode = (input.flags >> 6) & 0x03;
    let window_log = if wlog_code == 0 {
        None
    } else {
        Some(10 + u32::from((wlog_code - 1) % 12))
    };

    let max_adv = match level {
        CompressionLevel::Level(l) if l >= 16 => 160 * 1024,
        _ => 280 * 1024,
    };
    let generated;
    let payload: &[u8] = if mode == 0 {
        &input.data
    } else {
        generated = expand_adversarial(mode, &input.data, max_adv);
        &generated
    };

    let mut comp = Compressor::new(level)
        .with_checksum(checksum)
        .with_ldm(ldm)
        .with_window_log(window_log);
    let mut decoder = Decompressor::new();

    if input.split != 0 && payload.len() >= 2 {
        let mid = (input.split as usize) % payload.len();
        let (a, b) = payload.split_at(mid);
        let c1 = comp
            .compress_to_vec(a, Unstoppable)
            .expect("frame 1 compress must succeed");
        verify_frame(
            a,
            &c1,
            &mut decoder,
            &format!("frame1 mode={mode} level={level:?} wlog={window_log:?} ldm={ldm}"),
        );

        let level2 = level_from_byte(input.level2);
        comp.set_level(level2).set_checksum(!checksum);
        let c2 = comp
            .compress_to_vec(b, Unstoppable)
            .expect("frame 2 compress must succeed");
        verify_frame(
            b,
            &c2,
            &mut decoder,
            &format!("frame2 mode={mode} level={level2:?} wlog={window_log:?} ldm={ldm}"),
        );
    } else {
        let compressed = comp
            .compress_to_vec(payload, Unstoppable)
            .expect("compress must succeed");
        verify_frame(
            payload,
            &compressed,
            &mut decoder,
            &format!("mode={mode} level={level:?} wlog={window_log:?} ldm={ldm}"),
        );
    }
});
