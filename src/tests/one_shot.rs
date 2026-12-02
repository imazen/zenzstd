//! Tests for the crate-root one-shot [`crate::compress`], [`crate::decompress`],
//! and [`crate::decompress_with_stop`] helpers and [`crate::DecompressError`].
//!
//! Imports are declared inside each `#[test]` fn (rather than at module scope)
//! to match this crate's convention: `#[test]`-attributed bodies are only
//! type-checked under `--cfg test`, so module-level `use`s that are only
//! referenced from test bodies show up as spurious `unused_imports` warnings
//! in a plain (non-test) `cargo build`.

#[test]
fn roundtrip_ok() {
    use crate::CompressionLevel;

    let data: &[u8] = b"the quick brown fox jumps over the lazy dog, again and again";
    let compressed = crate::compress(data, CompressionLevel::Default);
    let restored = crate::decompress(&compressed, 64 * 1024).unwrap();
    assert_eq!(restored, data);
}

#[test]
fn empty_payload_and_zero_cap() {
    use crate::{CompressionLevel, DecompressError};

    let empty_frame = crate::compress(b"", CompressionLevel::Default);
    let restored = crate::decompress(&empty_frame, 0).unwrap();
    assert!(restored.is_empty());

    let one_byte = crate::compress(b"x", CompressionLevel::Default);
    let err = crate::decompress(&one_byte, 0).expect_err("1 byte must exceed 0-byte cap");
    assert!(
        matches!(
            err,
            DecompressError::OutputSizeExceeded { max_output_size: 0 }
        ),
        "expected OutputSizeExceeded(0), got {err:?}"
    );
}

#[test]
fn empty_input_and_garbage_are_invalid_input() {
    use crate::DecompressError;

    let err = crate::decompress(&[], 1024).expect_err("empty input must not decode");
    assert!(
        matches!(err, DecompressError::InvalidInput(_)),
        "expected InvalidInput for empty slice, got {err:?}"
    );

    // Not a zstd frame at all: bad magic number.
    let garbage = [0u8, 1, 2, 3, 4, 5, 6, 7];
    let err = crate::decompress(&garbage, 1024).expect_err("garbage input must not decode");
    assert!(
        matches!(err, DecompressError::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
}

#[test]
fn output_size_exceeded_is_output_size_exceeded_variant() {
    use crate::{CompressionLevel, DecompressError};
    use alloc::vec;

    // 16 MiB of zeros compresses to a tiny RLE-heavy frame -- a real "bomb".
    let bomb_raw = vec![0u8; 16 * 1024 * 1024];
    let compressed = crate::compress(&bomb_raw, CompressionLevel::Fastest);
    assert!(
        compressed.len() < bomb_raw.len() / 100,
        "expected a high compression ratio, got {} -> {}",
        compressed.len(),
        bomb_raw.len()
    );

    let cap = 1024 * 1024;
    let err = crate::decompress(&compressed, cap)
        .expect_err("decompress must reject output past the cap");
    match err {
        DecompressError::OutputSizeExceeded { max_output_size } => {
            assert_eq!(max_output_size, cap);
        }
        other => panic!("expected OutputSizeExceeded, got {other:?}"),
    }
}

#[test]
fn output_size_cap_at_exact_boundary() {
    use crate::{CompressionLevel, DecompressError};
    use alloc::vec;

    // Cap exactly matching the decompressed length must succeed; one byte
    // short must fail with OutputSizeExceeded.
    let raw = vec![0xABu8; 4096];
    let compressed = crate::compress(&raw, CompressionLevel::Fastest);

    let restored = crate::decompress(&compressed, raw.len()).unwrap();
    assert_eq!(restored, raw);

    let err = crate::decompress(&compressed, raw.len() - 1)
        .expect_err("one byte under the true output size must fail");
    assert!(
        matches!(
            err,
            DecompressError::OutputSizeExceeded { max_output_size } if max_output_size == raw.len() - 1
        ),
        "expected OutputSizeExceeded, got {err:?}"
    );
}

#[test]
fn checksum_mismatch_detected_including_at_exact_cap_boundary() {
    use crate::DecompressError;
    use crate::encoding::{CompressionLevel, FrameCompressor};
    use alloc::vec::Vec;

    let raw: Vec<u8> = (0..4096u32)
        .map(|i| (i.wrapping_mul(31) % 251) as u8)
        .collect();
    let mut compressed = Vec::new();
    let mut enc = FrameCompressor::new(CompressionLevel::Default);
    enc.set_content_checksum(true);
    enc.set_source(raw.as_slice());
    enc.set_drain(&mut compressed);
    enc.compress();

    // Baseline succeeds at exact boundary.
    let ok = crate::decompress(&compressed, raw.len()).unwrap();
    assert_eq!(ok, raw);

    // Corrupt the trailing 4-byte XXH64 content checksum.
    let mut bad = compressed.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x01;

    // Must report ChecksumMismatch with generous cap AND at exact output boundary
    // (must never be misclassified as OutputSizeExceeded).
    for cap in [raw.len() * 2, raw.len()] {
        let err = crate::decompress(&bad, cap).expect_err("corrupted checksum must fail");
        match err {
            DecompressError::ChecksumMismatch { expected, got } => {
                assert_ne!(expected, got);
            }
            other => panic!("cap={cap}: expected ChecksumMismatch, got {other:?}"),
        }
    }
}

#[test]
fn multi_frame_and_skippable_frames() {
    use crate::{CompressionLevel, DecompressError};
    use alloc::vec::Vec;

    let push_skip = |buf: &mut Vec<u8>, len: usize| {
        buf.extend_from_slice(&0x184D_2A50u32.to_le_bytes());
        buf.extend_from_slice(&(len as u32).to_le_bytes());
        buf.resize(buf.len() + len, 0xEE);
    };

    let part1 = b"first zstd frame payload -- hello world! ";
    let part2 = b"second zstd frame payload -- concatenated stream.";
    let mut expected = Vec::new();
    expected.extend_from_slice(part1);
    expected.extend_from_slice(part2);

    let mut stream = Vec::new();
    push_skip(&mut stream, 16);
    stream.extend_from_slice(&crate::compress(part1, CompressionLevel::Default));
    push_skip(&mut stream, 32);
    stream.extend_from_slice(&crate::compress(part2, CompressionLevel::Fastest));
    push_skip(&mut stream, 8);

    // Exact combined cap succeeds.
    let restored = crate::decompress(&stream, expected.len()).unwrap();
    assert_eq!(restored, expected);

    // Cap smaller than combined output rejects cleanly.
    let err = crate::decompress(&stream, expected.len() - 1)
        .expect_err("combined output exceeding cap must fail");
    assert!(
        matches!(
            err,
            DecompressError::OutputSizeExceeded { max_output_size }
                if max_output_size == expected.len() - 1
        ),
        "expected OutputSizeExceeded, got {err:?}"
    );

    // Skippable-only stream decodes to empty Vec.
    let mut skip_only = Vec::new();
    push_skip(&mut skip_only, 12);
    assert!(crate::decompress(&skip_only, 0).unwrap().is_empty());

    // Truncated skippable frame fails with InvalidInput.
    let err = crate::decompress(&skip_only[..skip_only.len() - 1], 64)
        .expect_err("truncated skippable frame must fail");
    assert!(
        matches!(err, DecompressError::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );

    // Trailing garbage after a valid frame fails with InvalidInput (not silently dropped).
    let mut trailing = crate::compress(part1, CompressionLevel::Default);
    trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let err = crate::decompress(&trailing, part1.len())
        .expect_err("trailing garbage must fail even at exact cap");
    assert!(
        matches!(err, DecompressError::InvalidInput(_)),
        "expected InvalidInput for trailing garbage, got {err:?}"
    );
}

#[test]
fn unknown_fcs_streaming_fallback_cap_and_checksum() {
    use crate::DecompressError;
    use alloc::vec::Vec;

    // Craft a valid RFC 8878 frame with Single_Segment_flag = 0, FCS_Flag = 0
    // (no declared Frame_Content_Size), Content_Checksum_flag = 1, Window_Descriptor = 0
    // (1 KiB window), and a single Raw last block.
    let payload = b"streaming frame without declared Frame_Content_Size!";
    let checksum = {
        let mut h = crate::xxhash64::XxHash64::with_seed(0);
        h.write(payload);
        h.finish() as u32
    };

    let mut frame = Vec::new();
    frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes()); // magic
    frame.push(0b0000_0100); // FCS_Flag=0, Single_Segment=0, Checksum=1, Dict=0
    frame.push(0x00); // Window_Descriptor: 1 KiB
    // Block header: last=1, type=Raw(0), size=payload.len()
    let bh = 1u32 | ((payload.len() as u32) << 3);
    frame.extend_from_slice(&bh.to_le_bytes()[..3]);
    frame.extend_from_slice(payload);
    frame.extend_from_slice(&checksum.to_le_bytes());

    // Exact cap succeeds.
    let restored = crate::decompress(&frame, payload.len()).unwrap();
    assert_eq!(restored, payload);

    // One byte under cap fails with OutputSizeExceeded.
    let err = crate::decompress(&frame, payload.len() - 1)
        .expect_err("unknown-FCS frame exceeding cap must fail");
    assert!(
        matches!(
            err,
            DecompressError::OutputSizeExceeded { max_output_size }
                if max_output_size == payload.len() - 1
        ),
        "expected OutputSizeExceeded, got {err:?}"
    );

    // Corrupted checksum at exact cap boundary must report ChecksumMismatch,
    // NOT OutputSizeExceeded.
    let mut bad = frame.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x80;
    let err = crate::decompress(&bad, payload.len())
        .expect_err("corrupt checksum on unknown-FCS frame at exact cap must fail");
    assert!(
        matches!(err, DecompressError::ChecksumMismatch { .. }),
        "expected ChecksumMismatch, got {err:?}"
    );
}

#[test]
fn forged_giant_fcs_truncated_does_not_preallocate_giant_buffer() {
    use crate::DecompressError;
    use alloc::vec::Vec;

    // 14-byte header declaring Frame_Content_Size = 512 MiB with 0 block bytes
    // and Window_Descriptor = 0 (1 KiB). Passing usize::MAX must NOT eagerly
    // allocate 512 MiB; it must fall back to streaming and hit EOF immediately.
    let mut frame = Vec::new();
    frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    frame.push(0b1100_0000); // FCS_Flag=3 (8-byte FCS), Single_Segment=0
    frame.push(0x00); // Window_Descriptor = 1 KiB
    frame.extend_from_slice(&(512u64 * 1024 * 1024).to_le_bytes());

    let err =
        crate::decompress(&frame, usize::MAX).expect_err("truncated forged-FCS frame must fail");
    assert!(
        matches!(err, DecompressError::Decompressor(_)),
        "expected Decompressor (EOF), got {err:?}"
    );
}

#[test]
fn lying_fcs_underflow_and_overflow_rejected() {
    use crate::DecompressError;
    use crate::decoding::errors::FrameDecoderError;
    use alloc::vec::Vec;

    // Frame declaring FCS = 10, actual last raw block = 5 bytes.
    let mut under = Vec::new();
    under.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    under.push(0b0010_0000); // Single_Segment=1, 1-byte FCS
    under.push(10); // declared FCS = 10
    let bh5 = 1u32 | (5u32 << 3);
    under.extend_from_slice(&bh5.to_le_bytes()[..3]);
    under.extend_from_slice(b"hello");

    let err = crate::decompress(&under, 1024).expect_err("FCS underflow must fail");
    assert!(
        matches!(
            err,
            DecompressError::Decompressor(FrameDecoderError::ContentSizeMismatch {
                declared: 10,
                actual: Some(5)
            })
        ),
        "expected ContentSizeMismatch(10, Some(5)), got {err:?}"
    );

    // Frame declaring FCS = 5, actual last raw block = 10 bytes (cap generous = 1024).
    let mut over = Vec::new();
    over.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    over.push(0b0010_0000); // Single_Segment=1, 1-byte FCS
    over.push(5); // declared FCS = 5
    let bh10 = 1u32 | (10u32 << 3);
    over.extend_from_slice(&bh10.to_le_bytes()[..3]);
    over.extend_from_slice(b"0123456789");

    let err = crate::decompress(&over, 1024).expect_err("FCS overflow must fail");
    assert!(
        matches!(
            err,
            DecompressError::Decompressor(FrameDecoderError::ContentSizeMismatch {
                declared: 5,
                actual: None
            })
        ),
        "expected ContentSizeMismatch(5, None), got {err:?}"
    );
}

#[test]
fn corrupt_block_content_is_decompressor_variant() {
    use crate::{CompressionLevel, DecompressError};
    use alloc::vec::Vec;

    // A valid frame header followed by truncated block content: the frame
    // parses fine (so this is not InvalidInput), but decoding the body fails
    // partway through.
    let raw: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
    let compressed = crate::compress(&raw, CompressionLevel::Default);
    assert!(
        compressed.len() > 64,
        "need a compressed frame long enough to truncate meaningfully"
    );

    let truncated = &compressed[..compressed.len() / 2];
    let err = crate::decompress(truncated, raw.len() * 2)
        .expect_err("truncated block content must not decode");
    assert!(
        matches!(err, DecompressError::Decompressor(_)),
        "expected Decompressor, got {err:?}"
    );
}

#[test]
fn decompress_with_stop_cancels_pre_stopped_and_mid_stream() {
    use crate::{CompressionLevel, DecompressError};
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use enough::{Stop, StopReason};

    struct FailAfter {
        polls: AtomicUsize,
        limit: usize,
    }

    impl Stop for FailAfter {
        fn check(&self) -> Result<(), StopReason> {
            let n = self.polls.fetch_add(1, Ordering::Relaxed);
            if n >= self.limit {
                Err(StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    // Multi-block payload (> 4 blocks = > 512 KiB).
    let raw: Vec<u8> = (0..600_000u32)
        .map(|i| ((i.wrapping_mul(73) ^ (i >> 5)) & 0xFF) as u8)
        .collect();
    let compressed = crate::compress(&raw, CompressionLevel::Fastest);

    // Pre-stopped token cancels immediately.
    let pre = FailAfter {
        polls: AtomicUsize::new(0),
        limit: 0,
    };
    let err = crate::decompress_with_stop(&compressed, raw.len(), &pre)
        .expect_err("pre-stopped token must cancel");
    assert!(
        matches!(err, DecompressError::Cancelled(StopReason::Cancelled)),
        "expected Cancelled, got {err:?}"
    );

    // Token allowing 3 checks cancels mid-stream before all blocks finish.
    let mid = FailAfter {
        polls: AtomicUsize::new(0),
        limit: 3,
    };
    let err = crate::decompress_with_stop(&compressed, raw.len(), &mid)
        .expect_err("mid-stream stop token must cancel");
    assert!(
        matches!(err, DecompressError::Cancelled(StopReason::Cancelled)),
        "expected Cancelled mid-stream, got {err:?}"
    );

    // Unstoppable completes cleanly.
    let ok = crate::decompress_with_stop(&compressed, raw.len(), &enough::Unstoppable).unwrap();
    assert_eq!(ok, raw);
}

#[test]
fn decompress_error_implements_display_and_core_error() {
    use core::error::Error;

    let garbage = [0u8, 1, 2, 3, 4, 5, 6, 7];
    let err = crate::decompress(&garbage, 1024).unwrap_err();
    let message = alloc::format!("{err}");
    assert!(!message.is_empty());

    // Unconditional `core::error::Error` (works in `#![no_std]` too) with
    // preserved `source()` chain.
    let dyn_err: &dyn Error = &err;
    assert!(dyn_err.source().is_some());
}

#[test]
fn streaming_fallback_extreme_ratio_and_reference_corpus_frames() {
    use crate::CompressionLevel;
    use alloc::vec;

    // 2 MiB of zeros compresses >1000x, exceeding the 64x eager-alloc guard
    // and exercising the bounded streaming fallback with a declared FCS.
    let zeros = vec![0u8; 2 * 1024 * 1024];
    let compressed = crate::compress(&zeros, CompressionLevel::Fastest);
    let restored = crate::decompress(&compressed, zeros.len()).unwrap();
    assert_eq!(restored, zeros);

    // Reference C-zstd corpus frames (including frames with checksums and
    // varied headers).
    let z89 = include_bytes!("../../decodecorpus_files/z000089.zst");
    let exp89 = include_bytes!("../../decodecorpus_files/z000089");
    assert_eq!(crate::decompress(z89, exp89.len()).unwrap(), exp89);

    let z90 = include_bytes!("../../decodecorpus_files/z000090.zst");
    let exp90 = include_bytes!("../../decodecorpus_files/z000090");
    assert_eq!(crate::decompress(z90, exp90.len()).unwrap(), exp90);
}
