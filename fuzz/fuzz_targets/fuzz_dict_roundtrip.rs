#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use std::io::Read;
use zenzstd::dict::{DecoderDictionary, EncoderDictionary, train_from_samples};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};

#[derive(Debug, Arbitrary)]
struct DictInput {
    /// Dictionary content (raw dictionary, or training source when `formatted` is selected).
    dict_content: Vec<u8>,
    /// Dictionary ID (including 0 to test RFC 8878 zero dict_id omission!).
    dict_id: u32,
    /// Compression level index across negative fast levels, presets, and 1..=22.
    level: u8,
    /// Second level for testing Compressor/Decompressor reuse.
    level2: u8,
    /// Bit 0: checksum, bits 1..=3: optional window_log (`0` = default, else `10..=16`),
    /// bit 4: formatted dictionary via `train_from_samples`, bit 5: 2-frame reuse,
    /// bit 6: expand payload to multi-block with dictionary references.
    flags: u8,
    /// The data to compress.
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

fn verify_dict_frame(
    expected: &[u8],
    compressed: &[u8],
    dec: &mut Decompressor,
    c_dict_bytes: Option<&[u8]>,
    ctx: &str,
) {
    let decompressed = dec
        .decompress_to_vec(compressed, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd dict decode failed ({ctx}): {e:?}"));
    assert_eq!(
        expected,
        decompressed.as_slice(),
        "zenzstd mismatch ({ctx})"
    );

    // Cross-check formatted dictionaries against C libzstd (both bulk and streaming!).
    if let Some(dict_bytes) = c_dict_bytes {
        let mut c_bulk = zstd::bulk::Decompressor::with_dictionary(dict_bytes)
            .unwrap_or_else(|e| panic!("C bulk dict init failed ({ctx}): {e}"));
        let c_out = c_bulk
            .decompress(compressed, expected.len().max(1) + 4096)
            .unwrap_or_else(|e| panic!("C bulk dict decode failed ({ctx}): {e}"));
        assert_eq!(expected, c_out.as_slice(), "C bulk dict mismatch ({ctx})");

        let mut c_stream = zstd::stream::read::Decoder::with_dictionary(compressed, dict_bytes)
            .unwrap_or_else(|e| panic!("C stream dict init failed ({ctx}): {e}"));
        let mut c_stream_out = Vec::new();
        c_stream
            .read_to_end(&mut c_stream_out)
            .unwrap_or_else(|e| panic!("C stream dict decode failed ({ctx}): {e}"));
        assert_eq!(
            expected,
            c_stream_out.as_slice(),
            "C stream dict mismatch ({ctx})"
        );
    }
}

// Compress with raw OR formatted dictionaries (including dict_id == 0, narrow
// window_log, multi-block payloads, and Compressor/Decompressor reuse) across
// all levels, then cross-check against BOTH zenzstd and C libzstd!
fuzz_target!(|input: DictInput| {
    if input.data.len() > 256 * 1024 {
        return;
    }
    if input.dict_content.len() > 64 * 1024 || input.dict_content.is_empty() {
        return;
    }

    let level = level_from_byte(input.level);
    let checksum = (input.flags & 1) != 0;
    let wlog_sel = (input.flags >> 1) & 7;
    let window_log = if wlog_sel == 0 {
        None
    } else {
        Some(10 + u32::from(wlog_sel - 1))
    };
    let use_formatted = (input.flags & 16) != 0 && input.dict_content.len() >= 128;
    let do_reuse = (input.flags & 32) != 0;
    let expand_multiblock = (input.flags & 64) != 0;

    let raw_dict_id = if input.dict_id == 0 { 1 } else { input.dict_id };
    let (enc_dict, dec_dict, c_dict_bytes) = if use_formatted {
        // Split dict_content into deterministic training samples.
        let chunk_sz = (input.dict_content.len() / 8).max(16);
        let samples: Vec<&[u8]> = input.dict_content.chunks(chunk_sz).collect();
        match train_from_samples(&samples, 2048) {
            Ok(mut fmt_bytes) => {
                // Allow fuzzer to test dict_id == 0, 1B, 2B, and 4B values!
                fmt_bytes[4..8].copy_from_slice(&input.dict_id.to_le_bytes());
                let ed = EncoderDictionary::from_formatted(&fmt_bytes)
                    .expect("trained formatted dict must parse for encoder");
                let dd = DecoderDictionary::from_formatted(&fmt_bytes)
                    .expect("trained formatted dict must parse for decoder");
                (ed, dd, Some(fmt_bytes))
            }
            Err(_) => {
                let ed = EncoderDictionary::new_raw(raw_dict_id, input.dict_content.clone());
                let dd = DecoderDictionary::new_raw(raw_dict_id, input.dict_content.clone());
                (ed, dd, None)
            }
        }
    } else {
        let ed = EncoderDictionary::new_raw(raw_dict_id, input.dict_content.clone());
        let dd = DecoderDictionary::new_raw(raw_dict_id, input.dict_content.clone());
        (ed, dd, None)
    };

    let payload = if expand_multiblock && !input.data.is_empty() {
        // Build a ~160 KiB payload mixing dict snippets, PRNG raw regions, and input.data
        // to stress multi-block dict history compaction & window_log interaction.
        let target = if matches!(level, CompressionLevel::Level(l) if l >= 16) {
            136 * 1024
        } else {
            180 * 1024
        };
        let mut out = Vec::with_capacity(target);
        let dtail = &input.dict_content[input.dict_content.len().saturating_sub(512)..];
        let mut step = 0usize;
        while out.len() < target {
            match step % 3 {
                0 => out.extend_from_slice(&input.data[..input.data.len().min(4096)]),
                1 => out.extend_from_slice(dtail),
                _ => {
                    let mut s = (step as u64) ^ 0xDEAD_BEEF_1234_5678;
                    for _ in 0..2048 {
                        s = s
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        out.push((s >> 56) as u8);
                    }
                }
            }
            step += 1;
        }
        out.truncate(target);
        out
    } else {
        input.data.clone()
    };

    let mut comp = Compressor::new(level)
        .with_dictionary(enc_dict)
        .with_checksum(checksum)
        .with_window_log(window_log);
    let mut decoder = Decompressor::new().with_dictionary(dec_dict);

    let compressed = comp
        .compress_to_vec(&payload, Unstoppable)
        .expect("compression with dictionary must succeed");
    verify_dict_frame(
        &payload,
        &compressed,
        &mut decoder,
        c_dict_bytes.as_deref(),
        &format!(
            "frame1 fmt={use_formatted} level={level:?} wlog={window_log:?} len={}",
            payload.len()
        ),
    );

    if do_reuse {
        let level2 = level_from_byte(input.level2);
        let slice2 = &payload[..payload.len().min(65_536)];
        comp.set_level(level2).set_checksum(!checksum);
        let compressed2 = comp
            .compress_to_vec(slice2, Unstoppable)
            .expect("reuse dict compress must succeed");
        verify_dict_frame(
            slice2,
            &compressed2,
            &mut decoder,
            c_dict_bytes.as_deref(),
            &format!(
                "frame2 fmt={use_formatted} level2={level2:?} wlog={window_log:?} len={}",
                slice2.len()
            ),
        );
    }
});
