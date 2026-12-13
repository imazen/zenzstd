#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use std::io::{Read, Write};
use zenzstd::dict::{DecoderDictionary, EncoderDictionary};
use zenzstd::{CompressionLevel, Decompressor, Unstoppable, stream};

#[derive(Debug, Arbitrary)]
struct StreamingInput {
    /// Compression level index across negative fast levels, presets, and 1..=22.
    level: u8,
    /// Bit 0: content checksum, bit 1: flush periodically between writes,
    /// bit 2: use raw dictionary, bits 3..=4: structured adversarial payload mode.
    flags: u8,
    /// Chunk sizes for writing (each value mod 8192 + 1, so 1..8192).
    chunk_sizes: Vec<u16>,
    /// Optional raw dictionary content (used when `flags & 4 != 0`).
    dict_content: Vec<u8>,
    /// The data (or seed bytes) to compress.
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

fn expand_stream_payload(mode: u8, seed: &[u8]) -> Vec<u8> {
    match mode {
        1 => {
            // High sequence density (>= 32,512 seqs in a 128 KiB block)
            let len = 132 * 1024;
            let mut out = Vec::with_capacity(len);
            let s0 = seed.first().copied().unwrap_or(1) as usize;
            let n_tokens = 192usize;
            for t in 0..n_tokens {
                let v = t.wrapping_add(s0);
                out.push(v as u8);
                out.push((v.wrapping_mul(7).wrapping_add(13)) as u8);
                out.push((v ^ 0x5A) as u8);
            }
            let mut idx = (s0 % n_tokens).max(1);
            while out.len() < len {
                idx = (idx.wrapping_mul(53).wrapping_add(17)) % n_tokens;
                let src = idx * 3;
                let take = 3.min(len - out.len());
                for k in 0..take {
                    let b = out[src + k];
                    out.push(b);
                }
            }
            out
        }
        2 => {
            // Alternating Compressible -> Raw -> RLE -> Repcode-heavy blocks
            let mut out = Vec::with_capacity(180 * 1024);
            let pat = b"STREAM_ALT_BLOCK_PATTERN_0123456";
            while out.len() < 48 * 1024 {
                out.extend_from_slice(pat);
            }
            let mut s = seed.first().copied().unwrap_or(5) as u64 ^ 0x517C_C1B7_2722_0A95;
            for _ in 0..(48 * 1024) {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                out.push((s >> 56) as u8);
            }
            out.resize(out.len() + 32 * 1024, 0xCC);
            while out.len() < 180 * 1024 {
                out.push(b'!');
                out.extend_from_slice(pat);
            }
            out.truncate(180 * 1024);
            out
        }
        _ => {
            let mut out = seed.to_vec();
            if out.len() > 256 * 1024 {
                out.truncate(256 * 1024);
            }
            out
        }
    }
}

// Stream-compress via stream::Encoder with random write sizes, optional
// flushes/checksums/raw dictionaries, and structured adversarial payloads across
// all levels, then verify against BOTH zenzstd and C libzstd.
fuzz_target!(|input: StreamingInput| {
    if input.data.len() > 512 * 1024 || input.dict_content.len() > 32 * 1024 {
        return;
    }
    if input.chunk_sizes.is_empty() {
        return;
    }

    let level = level_from_byte(input.level);
    let checksum = (input.flags & 1) != 0;
    let periodic_flush = (input.flags & 2) != 0;
    let use_dict = (input.flags & 4) != 0 && !input.dict_content.is_empty();
    let mode = (input.flags >> 3) & 3;
    let payload = if mode == 0 || mode == 3 {
        input.data.clone()
    } else if matches!(level, CompressionLevel::Level(l) if l >= 16) {
        let mut v = expand_stream_payload(mode, &input.data);
        v.truncate(140 * 1024);
        v
    } else {
        expand_stream_payload(mode, &input.data)
    };

    let mut compressed = Vec::new();
    {
        let mut encoder = if use_dict {
            let enc_dict = EncoderDictionary::new_raw(1, input.dict_content.clone());
            stream::Encoder::with_dictionary(&mut compressed, level, enc_dict)
                .with_content_checksum(checksum)
        } else {
            stream::Encoder::new(&mut compressed, level).with_content_checksum(checksum)
        };

        let mut offset = 0;
        let mut chunk_idx = 0;
        while offset < payload.len() {
            let chunk_size =
                (input.chunk_sizes[chunk_idx % input.chunk_sizes.len()] as usize % 8192) + 1;
            let end = (offset + chunk_size).min(payload.len());
            encoder
                .write_all(&payload[offset..end])
                .expect("streaming write must succeed");
            if periodic_flush && chunk_idx % 7 == 0 {
                encoder.flush().expect("streaming flush must succeed");
            }
            offset = end;
            chunk_idx += 1;
        }
        encoder.finish().expect("finish must succeed");
    }

    if use_dict {
        let dec_dict = DecoderDictionary::new_raw(1, input.dict_content.clone());
        let mut decoder = Decompressor::new().with_dictionary(dec_dict.clone());
        let decompressed = decoder
            .decompress_to_vec(&compressed, Unstoppable)
            .expect("zenzstd dict streaming decode must succeed");
        assert_eq!(payload, decompressed, "zenzstd dict mismatch at {level:?}");

        let mut z_stream = stream::Decoder::with_dictionary(compressed.as_slice(), dec_dict)
            .expect("zenzstd stream dict init");
        let mut z_stream_out = Vec::new();
        z_stream
            .read_to_end(&mut z_stream_out)
            .expect("zenzstd stream dict read must succeed");
        assert_eq!(
            payload, z_stream_out,
            "zenzstd stream dict mismatch at {level:?}"
        );
    } else {
        let mut decoder = Decompressor::new();
        let decompressed = decoder
            .decompress_to_vec(&compressed, Unstoppable)
            .expect("decompression of streaming-compressed data must succeed");
        assert_eq!(
            payload, decompressed,
            "streaming roundtrip mismatch (zenzstd) at level {level:?}"
        );

        let c_decoded = zstd::stream::decode_all(compressed.as_slice()).unwrap_or_else(|e| {
            panic!("C libzstd streaming decode failed at level {level:?}: {e}")
        });
        assert_eq!(
            payload, c_decoded,
            "streaming roundtrip mismatch (C libzstd) at level {level:?}"
        );
    }
});
