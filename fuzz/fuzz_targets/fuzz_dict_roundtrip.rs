#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use zenzstd::dict::{DecoderDictionary, EncoderDictionary};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};

#[derive(Debug, Arbitrary)]
struct DictInput {
    /// Dictionary content (will be used as raw dictionary)
    dict_content: Vec<u8>,
    /// Dictionary ID (will be clamped to 1.. to avoid zero)
    dict_id: u32,
    /// Compression level 0-22
    level: u8,
    /// The data to compress
    data: Vec<u8>,
}

impl DictInput {
    fn compression_level(&self) -> CompressionLevel {
        match self.level % 23 {
            0 => CompressionLevel::Uncompressed,
            1 => CompressionLevel::Fastest,
            3 => CompressionLevel::Default,
            7 => CompressionLevel::Better,
            11 => CompressionLevel::Best,
            n => CompressionLevel::Level(n as i32),
        }
    }
}

// Compress with a raw dictionary, then decompress and verify.
fuzz_target!(|input: DictInput| {
    // Limit sizes to avoid OOM
    if input.data.len() > 256 * 1024 {
        return;
    }
    if input.dict_content.len() > 64 * 1024 {
        return;
    }
    // Dictionary content must be non-empty for meaningful test
    if input.dict_content.is_empty() {
        return;
    }

    // Dictionary ID must be non-zero
    let dict_id = if input.dict_id == 0 { 1 } else { input.dict_id };

    let enc_dict = EncoderDictionary::new_raw(dict_id, input.dict_content.clone());
    let level = input.compression_level();

    let compressed = Compressor::new(level)
        .with_dictionary(enc_dict)
        .compress_to_vec(&input.data, Unstoppable)
        .expect("compression with dictionary must succeed");

    let dec_dict = DecoderDictionary::new_raw(dict_id, input.dict_content.clone());
    let mut decoder = Decompressor::new().with_dictionary(dec_dict);
    let decompressed = decoder
        .decompress_to_vec(&compressed, Unstoppable)
        .expect("decompression with dictionary must succeed");

    assert_eq!(
        input.data, decompressed,
        "dictionary roundtrip mismatch at level {:?} with dict_id {}",
        level, dict_id
    );
});
