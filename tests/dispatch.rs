//! Token permutations change process-wide state, so keep this test in its own binary.
#![cfg(feature = "simd")]

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use zenzstd::dict::{DecoderDictionary, EncoderDictionary};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};

#[test]
fn row_hash_and_sequence_tables_agree_across_tiers() {
    // Vary literal lengths, match lengths and offsets to exercise compressed FSE tables.
    let mut data = Vec::new();
    for i in 0..2048_u32 {
        data.extend_from_slice(
            format!("row {} column {} value {}\n", i % 79, i % 23, i).as_bytes(),
        );
    }
    let (history, input) = data.split_at(8192);
    let level = CompressionLevel::Level(6);
    for dictionary in [false, true] {
        let compress = || {
            let mut encoder = Compressor::new(level);
            if dictionary {
                encoder.set_dictionary(EncoderDictionary::new_raw(17, history.to_vec()));
            }
            encoder.compress_to_vec(input, Unstoppable).unwrap()
        };
        let expected = compress();
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |tier| {
            let frame = compress();
            assert_eq!(frame, expected, "{tier}, dictionary={dictionary}");
            let mut decoder = Decompressor::new();
            if dictionary {
                decoder.add_dictionary(DecoderDictionary::new_raw(17, history.to_vec()));
            }
            let decoded = decoder.decompress_to_vec(&frame, Unstoppable).unwrap();
            assert_eq!(decoded, input, "{tier}, dictionary={dictionary}");
        });
        assert!(report.permutations_run > 0);
    }
}
