#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use zenzstd::dict::{DecoderDictionary, EncoderDictionary};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};

#[derive(Debug, Arbitrary)]
struct DictInput {
    /// Dictionary content (used as raw dictionary).
    dict_content: Vec<u8>,
    /// Dictionary ID (clamped to >= 1 to avoid zero).
    dict_id: u32,
    /// Compression level index across negative fast levels, presets, and 1..=22.
    level: u8,
    /// Bit 0: checksum, bits 1..=3: optional window_log (`0` = default, else `10..=16`).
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

// Compress with a raw dictionary across all levels (including negative fast
// levels) and optional custom window_log (exercising both attached-dict and
// multi-block history paths), then decompress and verify.
fuzz_target!(|input: DictInput| {
    if input.data.len() > 256 * 1024 {
        return;
    }
    if input.dict_content.len() > 64 * 1024 || input.dict_content.is_empty() {
        return;
    }

    let dict_id = if input.dict_id == 0 { 1 } else { input.dict_id };
    let level = level_from_byte(input.level);
    let checksum = (input.flags & 1) != 0;
    let wlog_sel = (input.flags >> 1) & 7;
    let window_log = if wlog_sel == 0 {
        None
    } else {
        Some(10 + u32::from(wlog_sel - 1))
    };

    let enc_dict = EncoderDictionary::new_raw(dict_id, input.dict_content.clone());
    let mut comp = Compressor::new(level)
        .with_dictionary(enc_dict)
        .with_checksum(checksum)
        .with_window_log(window_log);
    let compressed = comp
        .compress_to_vec(&input.data, Unstoppable)
        .expect("compression with dictionary must succeed");

    let dec_dict = DecoderDictionary::new_raw(dict_id, input.dict_content.clone());
    let mut decoder = Decompressor::new().with_dictionary(dec_dict);
    let decompressed = decoder
        .decompress_to_vec(&compressed, Unstoppable)
        .unwrap_or_else(|e| {
            panic!(
                "dictionary decode failed at level {level:?} wlog={window_log:?} dict_id={dict_id}: {e:?}"
            )
        });

    assert_eq!(
        input.data, decompressed,
        "dictionary roundtrip mismatch at level {level:?} wlog={window_log:?} dict_id={dict_id}"
    );
});
