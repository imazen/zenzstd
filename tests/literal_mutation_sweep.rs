//! Bounded mutation sweep over valid frames with Huffman-compressed literals
//! (1-stream and 4-stream) plus sequences. Every mutated frame must decode to
//! `Ok` or `Err`, never panic, including under debug `overflow-checks`.

use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};

fn skewed(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let r = (s >> 32) as u8;
            // Mix of skewed literals and periodic repeats to produce sequences.
            if i % 97 < 20 {
                b"repeat-me-"[i % 10]
            } else {
                b"etaoinshrdlu"[(r % 12) as usize]
            }
        })
        .collect()
}

#[test]
fn mutated_huffman_literal_frames_never_panic() {
    let mut dec = Decompressor::new();
    let mut frames = 0usize;
    let mut decoded_err = 0usize;
    // ~100 B -> 1-stream literals; 2-6 KiB -> 4-stream literals.
    for (len, seed) in [(100usize, 1u64), (200, 2), (2000, 3), (6000, 4)] {
        let data = skewed(len, seed);
        for level in [1, 3, 9, 19] {
            let frame = Compressor::new(CompressionLevel::Level(level))
                .compress_to_vec(&data, Unstoppable)
                .expect("compress");
            assert_eq!(
                dec.decompress_to_vec(&frame, Unstoppable).expect("clean"),
                data
            );
            // Byte offsets stride through the whole frame; bounded work.
            let step = (frame.len() / 300).max(1);
            for at in (0..frame.len()).step_by(step) {
                for xor in [0x01u8, 0x10, 0x80, 0xFF] {
                    let mut m = frame.clone();
                    m[at] ^= xor;
                    frames += 1;
                    if dec.decompress_to_vec(&m, Unstoppable).is_err() {
                        decoded_err += 1;
                    }
                }
            }
            // Truncations.
            for cut in (1..frame.len()).step_by(step) {
                frames += 1;
                if dec.decompress_to_vec(&frame[..cut], Unstoppable).is_err() {
                    decoded_err += 1;
                }
            }
        }
    }
    assert!(frames > 1000, "sweep covered {frames} frames");
    assert!(decoded_err > 0);
}
