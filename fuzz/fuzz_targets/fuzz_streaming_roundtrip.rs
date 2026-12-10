#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use std::io::Write;
use zenzstd::{CompressionLevel, Decompressor, Unstoppable, stream};

#[derive(Debug, Arbitrary)]
struct StreamingInput {
    /// Compression level index across negative fast levels, presets, and 1..=22.
    level: u8,
    /// Bit 0: content checksum, bit 1: flush periodically between writes.
    flags: u8,
    /// Chunk sizes for writing (each value mod 8192 + 1, so 1..8192).
    chunk_sizes: Vec<u16>,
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

// Stream-compress via stream::Encoder with random write sizes and optional
// flushes/checksums across all levels (including negative fast levels), then
// verify against BOTH zenzstd::Decompressor and C libzstd.
fuzz_target!(|input: StreamingInput| {
    if input.data.len() > 512 * 1024 {
        return;
    }
    if input.chunk_sizes.is_empty() {
        return;
    }

    let level = level_from_byte(input.level);
    let checksum = (input.flags & 1) != 0;
    let periodic_flush = (input.flags & 2) != 0;
    let mut compressed = Vec::new();

    {
        let mut encoder =
            stream::Encoder::new(&mut compressed, level).with_content_checksum(checksum);
        let mut offset = 0;
        let mut chunk_idx = 0;

        while offset < input.data.len() {
            let chunk_size =
                (input.chunk_sizes[chunk_idx % input.chunk_sizes.len()] as usize % 8192) + 1;
            let end = (offset + chunk_size).min(input.data.len());
            encoder
                .write_all(&input.data[offset..end])
                .expect("streaming write must succeed");
            if periodic_flush && chunk_idx % 7 == 0 {
                encoder.flush().expect("streaming flush must succeed");
            }
            offset = end;
            chunk_idx += 1;
        }

        encoder.finish().expect("finish must succeed");
    }

    let mut decoder = Decompressor::new();
    let decompressed = decoder
        .decompress_to_vec(&compressed, Unstoppable)
        .expect("decompression of streaming-compressed data must succeed");
    assert_eq!(
        input.data, decompressed,
        "streaming roundtrip mismatch (zenzstd) at level {level:?}"
    );

    let c_decoded = zstd::stream::decode_all(compressed.as_slice())
        .unwrap_or_else(|e| panic!("C libzstd streaming decode failed at level {level:?}: {e}"));
    assert_eq!(
        input.data, c_decoded,
        "streaming roundtrip mismatch (C libzstd) at level {level:?}"
    );
});
