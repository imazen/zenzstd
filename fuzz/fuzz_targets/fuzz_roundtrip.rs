#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};

#[derive(Debug, Arbitrary)]
struct RoundtripInput {
    /// Compression level index across negative fast levels, presets, and 1..=22.
    level: u8,
    /// Bit 0: checksum, bit 1: LDM, bits 2..=5: optional window_log (0 = default, 1..=12 => 10..=21).
    flags: u8,
    /// Optional second level for testing Compressor reuse across two frames.
    level2: u8,
    /// Split point for optional 2-frame Compressor reuse (`0` = single frame).
    split: u16,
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
// checksum/LDM/window_log combinations, and Compressor reuse, then verify
// byte-exact roundtrip against BOTH zenzstd::Decompressor and C libzstd.
fuzz_target!(|input: RoundtripInput| {
    if input.data.len() > 512 * 1024 {
        return;
    }

    let level = level_from_byte(input.level);
    let checksum = (input.flags & 1) != 0;
    let ldm = (input.flags & 2) != 0;
    let wlog_code = (input.flags >> 2) & 0x0F;
    let window_log = if wlog_code == 0 {
        None
    } else {
        Some(10 + u32::from((wlog_code - 1) % 12))
    };

    let mut comp = Compressor::new(level)
        .with_checksum(checksum)
        .with_ldm(ldm)
        .with_window_log(window_log);
    let mut decoder = Decompressor::new();

    if input.split != 0 && input.data.len() >= 2 {
        let mid = (input.split as usize) % input.data.len();
        let (a, b) = input.data.split_at(mid);
        let c1 = comp
            .compress_to_vec(a, Unstoppable)
            .expect("frame 1 compress must succeed");
        verify_frame(
            a,
            &c1,
            &mut decoder,
            &format!("frame1 level={level:?} wlog={window_log:?} ldm={ldm}"),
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
            &format!("frame2 level={level2:?} wlog={window_log:?} ldm={ldm}"),
        );
    } else {
        let compressed = comp
            .compress_to_vec(&input.data, Unstoppable)
            .expect("compress must succeed");
        verify_frame(
            &input.data,
            &compressed,
            &mut decoder,
            &format!("level={level:?} wlog={window_log:?} ldm={ldm}"),
        );
    }
});
