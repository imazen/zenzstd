//! Fuzz crash regression suite.
//!
//! Runs every file in `fuzz/regression/` through the fuzz-target entry points,
//! on the stable toolchain (no nightly / `cargo fuzz` needed). Each seed is a
//! previously-found crash that has been fixed; this test ensures none of them
//! re-introduce the failure.
//!
//! The roundtrip targets (`fuzz_dict_roundtrip`, `fuzz_roundtrip`) decode their
//! input with `arbitrary`, exactly as the fuzz harnesses do, and then assert the
//! compress -> decompress roundtrip is lossless — so this gate catches *silent
//! corruption*, not just panics. The raw decode path additionally feeds the seed
//! bytes straight to the decoder, which must never panic.
//!
//! To add a new seed: drop the (preferably minimized) crash file into
//! `fuzz/regression/` — no other action required.

use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;

use arbitrary::{Arbitrary, Unstructured};
use zenzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
use zenzstd::encoding::{CompressionLevel, compress_to_vec};
use zenzstd::{Compressor, Decompressor, Unstoppable, stream};

fn regression_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/regression")
}

// --- Mirror of fuzz_targets/fuzz_dict_roundtrip.rs ---------------------------
//
// The decoder-side `Dictionary` and entropy scratch types are only public under
// the `fuzz_exports` feature (the same feature the fuzz crate enables), so the
// dict roundtrip — the gate for issue #5 — is compiled only when that feature is
// on. Run with `cargo test --features fuzz_exports --test fuzz_regression` to
// exercise it; CI does this. Without the feature, the seed still flows through
// the raw decode path below (which must never panic).

#[cfg(feature = "fuzz_exports")]
#[derive(Debug, Arbitrary)]
struct DictInput {
    dict_content: Vec<u8>,
    dict_id: u32,
    level: u8,
    data: Vec<u8>,
}

#[cfg(feature = "fuzz_exports")]
impl DictInput {
    fn compression_level(&self) -> CompressionLevel {
        match self.level % 16 {
            0 => CompressionLevel::Uncompressed,
            1 => CompressionLevel::Fastest,
            3 => CompressionLevel::Default,
            7 => CompressionLevel::Better,
            11 => CompressionLevel::Best,
            n => CompressionLevel::Level(n as i32),
        }
    }
}

#[cfg(feature = "fuzz_exports")]
fn run_dict_roundtrip(seed: &[u8]) {
    use zenzstd::decoding::dictionary::Dictionary;
    use zenzstd::decoding::scratch::{FSEScratch, HuffmanScratch};
    use zenzstd::encoding::{EncoderDictionary, compress_to_vec_with_dict};

    let Ok(input) = DictInput::arbitrary(&mut Unstructured::new(seed)) else {
        return;
    };
    if input.data.len() > 256 * 1024 || input.dict_content.len() > 64 * 1024 {
        return;
    }
    if input.dict_content.is_empty() {
        return;
    }
    let dict_id = if input.dict_id == 0 { 1 } else { input.dict_id };

    let enc_dict = EncoderDictionary::new_raw(dict_id, input.dict_content.clone());
    let level = input.compression_level();
    let compressed = compress_to_vec_with_dict(input.data.as_slice(), level, &enc_dict);

    let dec_dict = Dictionary {
        id: dict_id,
        fse: FSEScratch::new(),
        huf: HuffmanScratch::new(),
        dict_content: input.dict_content.clone(),
        offset_hist: [1, 4, 8],
    };
    let mut decoder = FrameDecoder::new();
    decoder.add_dict(dec_dict).expect("add_dict must succeed");

    let mut decompressed = Vec::with_capacity(input.data.len());
    decoder
        .decode_all_to_vec(&compressed, &mut decompressed)
        .expect("dict decompression must succeed");

    assert_eq!(
        input.data, decompressed,
        "dict roundtrip mismatch at level {level:?} with dict_id {dict_id}"
    );
}

#[cfg(not(feature = "fuzz_exports"))]
fn run_dict_roundtrip(_seed: &[u8]) {}

// --- Mirror of fuzz_targets/fuzz_roundtrip.rs --------------------------------

#[derive(Debug, Arbitrary)]
struct RoundtripInput {
    level: u8,
    data: Vec<u8>,
}

impl RoundtripInput {
    fn compression_level(&self) -> CompressionLevel {
        match self.level % 16 {
            0 => CompressionLevel::Uncompressed,
            1 => CompressionLevel::Fastest,
            3 => CompressionLevel::Default,
            7 => CompressionLevel::Better,
            11 => CompressionLevel::Best,
            n => CompressionLevel::Level(n as i32),
        }
    }
}

fn run_roundtrip(seed: &[u8]) {
    let Ok(input) = RoundtripInput::arbitrary(&mut Unstructured::new(seed)) else {
        return;
    };
    if input.data.len() > 512 * 1024 {
        return;
    }
    let level = input.compression_level();
    let compressed = compress_to_vec(input.data.as_slice(), level);

    let mut decoder = FrameDecoder::new();
    let mut decompressed = Vec::with_capacity(input.data.len());
    decoder
        .decode_all_to_vec(&compressed, &mut decompressed)
        .expect("roundtrip decompression must succeed");

    assert_eq!(
        input.data, decompressed,
        "roundtrip mismatch at level {level:?}"
    );

    let c_decoded = zstd::stream::decode_all(compressed.as_slice())
        .unwrap_or_else(|e| panic!("C libzstd roundtrip decode failed at level {level:?}: {e}"));
    assert_eq!(
        input.data, c_decoded,
        "C libzstd roundtrip mismatch at level {level:?}"
    );
}

// --- Mirror of fuzz_targets/fuzz_multiblock_roundtrip.rs ---------------------

#[derive(Debug, Arbitrary)]
struct MbInput {
    level: u8,
    level2: u8,
    flags: u8,
    window_log_sel: u8,
    segments: Vec<MbSegment>,
}

#[derive(Debug, Arbitrary)]
enum MbSegment {
    Incompressible {
        seed: u64,
        len_units: u16,
        planted: Vec<(u16, u16, u8)>,
    },
    Rle {
        byte: u8,
        len_units: u16,
    },
    Pattern {
        seed_bytes: Vec<u8>,
        len_units: u16,
        mutate_stride: u8,
    },
    BackCopy {
        dist: u32,
        len: u16,
    },
    Literal(Vec<u8>),
}

fn mb_level_from_byte(b: u8) -> CompressionLevel {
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
        n => CompressionLevel::Level((n - 15) as i32),
    }
}

fn run_multiblock_roundtrip(seed: &[u8]) {
    let Ok(input) = MbInput::arbitrary(&mut Unstructured::new(seed)) else {
        return;
    };
    if input.segments.is_empty() {
        return;
    }
    let level = mb_level_from_byte(input.level);
    let max_len = match level {
        CompressionLevel::Level(l) if l >= 16 => 320 * 1024,
        CompressionLevel::Level(l) if l >= 13 => 512 * 1024,
        _ => 1536 * 1024,
    };
    let mut data = Vec::new();
    for seg in input.segments.iter().take(12) {
        if data.len() >= max_len {
            break;
        }
        let rem = max_len - data.len();
        match seg {
            MbSegment::Incompressible {
                seed,
                len_units,
                planted,
            } => {
                let len = ((*len_units as usize) * 3 + 1).min(192 * 1024).min(rem);
                let start = data.len();
                let mut s = *seed | 1;
                for _ in 0..len {
                    s = s
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    data.push((s >> 56) as u8);
                }
                for &(pos_mod, dist_mod, len_mod) in planted.iter().take(8) {
                    if len < 16 {
                        break;
                    }
                    let mlen = (len_mod as usize % 24) + 4;
                    let dist = (dist_mod as usize % len.saturating_sub(mlen).max(1)) + 1;
                    let abs_dst = start + (pos_mod as usize % len.saturating_sub(mlen).max(1));
                    if abs_dst >= dist && abs_dst + mlen <= data.len() {
                        let abs_src = abs_dst - dist;
                        for k in 0..mlen {
                            let b = data[abs_src + k];
                            data[abs_dst + k] = b;
                        }
                    }
                }
            }
            MbSegment::Rle { byte, len_units } => {
                let len = ((*len_units as usize) * 3 + 1).min(160 * 1024).min(rem);
                data.resize(data.len() + len, *byte);
            }
            MbSegment::Pattern {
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
                for i in 0..len {
                    let mut b = pat[i % pat.len()];
                    if i % stride == 0 {
                        b = b.wrapping_add((i / stride) as u8);
                    }
                    data.push(b);
                }
            }
            MbSegment::BackCopy { dist, len } => {
                if data.is_empty() {
                    continue;
                }
                let d = ((*dist as usize) % data.len()) + 1;
                let copy_len = ((*len as usize) % 4096 + 4).min(rem);
                for _ in 0..copy_len {
                    let b = data[data.len() - d];
                    data.push(b);
                }
            }
            MbSegment::Literal(bytes) => {
                let take = bytes.len().min(rem);
                data.extend_from_slice(&bytes[..take]);
            }
        }
    }
    let checksum = (input.flags & 1) != 0;
    let ldm = (input.flags & 2) != 0;
    let window_log = match input.window_log_sel % 9 {
        0..=2 => None,
        3 => Some(10),
        4 => Some(12),
        5 => Some(15),
        6 => Some(17),
        7 => Some(18),
        _ => Some(19),
    };
    let _ = input.level2;
    let mut comp = Compressor::new(level)
        .with_checksum(checksum)
        .with_ldm(ldm)
        .with_window_log(window_log);
    let compressed = comp
        .compress_to_vec(&data, Unstoppable)
        .expect("multiblock compress must succeed");
    let mut dec = Decompressor::new();
    let decoded = dec
        .decompress_to_vec(&compressed, Unstoppable)
        .expect("multiblock zenzstd decode must succeed");
    assert_eq!(data, decoded, "multiblock zenzstd mismatch at {level:?}");
    let c_decoded = zstd::stream::decode_all(compressed.as_slice())
        .expect("multiblock C libzstd decode must succeed");
    assert_eq!(
        data, c_decoded,
        "multiblock C libzstd mismatch at {level:?}"
    );
}

// --- Mirror of fuzz_targets/fuzz_streaming_roundtrip.rs ----------------------

#[derive(Debug, Arbitrary)]
struct StreamingInput {
    level: u8,
    flags: u8,
    chunk_sizes: Vec<u16>,
    data: Vec<u8>,
}

fn run_streaming_roundtrip(seed: &[u8]) {
    let Ok(input) = StreamingInput::arbitrary(&mut Unstructured::new(seed)) else {
        return;
    };
    if input.data.len() > 512 * 1024 || input.chunk_sizes.is_empty() {
        return;
    }
    let level = mb_level_from_byte(input.level);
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
        .expect("streaming roundtrip decode must succeed");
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
}

// --- Mirror of fuzz_targets/fuzz_decode.rs (must never panic) ----------------

fn run_decode(seed: &[u8]) {
    {
        let mut decoder = FrameDecoder::new();
        let mut output = vec![0u8; 1024 * 1024];
        let _ = decoder.decode_all(seed, &mut output);
    }
    {
        let mut decoder = FrameDecoder::new();
        let mut cursor = seed;
        if decoder.reset(&mut cursor).is_ok() {
            let _ = decoder.decode_blocks(&mut cursor, BlockDecodingStrategy::All);
        }
    }
    {
        let mut cursor = seed;
        if let Ok(mut stream) = zenzstd::decoding::StreamingDecoder::new(&mut cursor) {
            let mut output = Vec::new();
            let _ = stream.read_to_end(&mut output);
        }
    }
}

#[test]
fn fuzz_regression_seeds() {
    let dir = regression_dir();
    let entries: Vec<_> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
        // Documentation is not a seed. Without this a corpus emptied down to a
        // README.md would satisfy the count below and replay nothing.
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            let lower = name.to_ascii_lowercase();
            !name.starts_with('.') && !lower.ends_with(".md") && !lower.ends_with(".txt")
        })
        .collect();

    // A count, not just non-empty: raise MIN_SEEDS when seeds are added so a
    // bulk delete that leaves one behind fails instead of quietly replaying a
    // fraction of the corpus.
    const MIN_SEEDS: usize = 2;
    assert!(
        entries.len() >= MIN_SEEDS,
        "fuzz/regression/ holds {} replayable seeds, expected at least {MIN_SEEDS} — \
         the committed fixed-crash seeds are missing or were renamed",
        entries.len()
    );

    for entry in entries {
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("<unnamed>");
        let seed = fs::read(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));

        // Run the seed through every fuzz entry point. A panic (or a roundtrip
        // assertion failure) here means a previously-fixed bug has regressed;
        // the seed name is in the unwind message.
        run_dict_roundtrip(&seed);
        run_roundtrip(&seed);
        run_streaming_roundtrip(&seed);
        run_multiblock_roundtrip(&seed);
        run_decode(&seed);

        eprintln!("ok: {name} ({} bytes)", seed.len());
    }
}
