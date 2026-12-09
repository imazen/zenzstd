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
use std::io::Read;
use std::path::PathBuf;

use arbitrary::{Arbitrary, Unstructured};
use zenzstd::dict::{DecoderDictionary, EncoderDictionary};
use zenzstd::{ChecksumPolicy, CompressionLevel, Compressor, Decompressor, Unstoppable, stream};

fn regression_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/regression")
}

// --- Mirror of fuzz_targets/fuzz_dict_roundtrip.rs ---------------------------

#[derive(Debug, Arbitrary)]
struct DictInput {
    dict_content: Vec<u8>,
    dict_id: u32,
    level: u8,
    data: Vec<u8>,
}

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

fn run_dict_roundtrip(seed: &[u8]) {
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
    let compressed = Compressor::new(level)
        .with_dictionary(enc_dict)
        .compress_to_vec(&input.data, Unstoppable)
        .expect("dict compression must succeed");

    let dec_dict = DecoderDictionary::new_raw(dict_id, input.dict_content.clone());
    let mut decoder = Decompressor::new().with_dictionary(dec_dict);
    let decompressed = decoder
        .decompress_to_vec(&compressed, Unstoppable)
        .expect("dict decompression must succeed");

    assert_eq!(
        input.data, decompressed,
        "dict roundtrip mismatch at level {level:?} with dict_id {dict_id}"
    );
}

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
    let compressed = zenzstd::compress(&input.data, level);

    let mut decoder = Decompressor::new();
    let decompressed = decoder
        .decompress_to_vec(&compressed, Unstoppable)
        .expect("roundtrip decompression must succeed");

    assert_eq!(
        input.data, decompressed,
        "roundtrip mismatch at level {level:?}"
    );
}

// --- Mirror of fuzz_targets/fuzz_decode.rs (must never panic) ----------------

fn run_decode(seed: &[u8]) {
    const CAP: usize = 1024 * 1024;
    {
        let mut decoder = Decompressor::new().with_max_output_size(Some(CAP));
        let mut output = vec![0u8; CAP];
        let _ = decoder.decompress(seed, &mut output, Unstoppable);
    }
    {
        let mut decoder = Decompressor::new()
            .with_max_output_size(Some(CAP))
            .with_checksum_policy(ChecksumPolicy::Ignore);
        let _ = decoder.decompress_to_vec(seed, Unstoppable);
    }
    {
        if let Ok(mut sdec) = stream::Decoder::new(seed) {
            sdec.set_max_output_size(Some(CAP));
            let mut output = Vec::new();
            let _ = sdec.read_to_end(&mut output);
        }
    }
    {
        if let Ok(mut sdec) = stream::Decoder::new(seed) {
            sdec.set_max_output_size(Some(CAP));
            let mut chunk = [0u8; 256];
            while let Ok(n) = sdec.read(&mut chunk) {
                if n == 0 {
                    break;
                }
            }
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
    const MIN_SEEDS: usize = 1;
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
        run_decode(&seed);

        eprintln!("ok: {name} ({} bytes)", seed.len());
    }
}
