//! Tests for crate-root [`crate::compress`], [`crate::decompress`],
//! [`crate::decompress_with_stop`], and [`crate::DecompressError`].

#[test]
fn roundtrip_and_empty_boundaries() {
    use crate::{CompressionLevel, DecompressError};

    let data = b"the quick brown fox jumps over the lazy dog, again and again";
    let compressed = crate::compress(data, CompressionLevel::Default);
    assert_eq!(crate::decompress(&compressed, 64 * 1024).unwrap(), data);

    // Empty payload succeeds with cap = 0; 1-byte payload exceeds cap = 0.
    let empty_frame = crate::compress(b"", CompressionLevel::Default);
    assert!(crate::decompress(&empty_frame, 0).unwrap().is_empty());

    let one_byte = crate::compress(b"x", CompressionLevel::Default);
    assert!(matches!(
        crate::decompress(&one_byte, 0),
        Err(DecompressError::OutputSizeExceeded { max_output_size: 0 })
    ));

    // Empty slice and bad magic return InvalidInput.
    assert!(matches!(
        crate::decompress(&[], 1024),
        Err(DecompressError::InvalidInput(_))
    ));
    assert!(matches!(
        crate::decompress(&[0, 1, 2, 3, 4, 5, 6, 7], 1024),
        Err(DecompressError::InvalidInput(_))
    ));
}

#[test]
fn output_size_cap_bomb_and_exact_boundary() {
    use crate::{CompressionLevel, DecompressError};
    use alloc::vec;

    // 16 MiB all-zeros bomb rejected immediately against a 1 MiB cap.
    let bomb = crate::compress(&vec![0u8; 16 * 1024 * 1024], CompressionLevel::Fastest);
    assert!(matches!(
        crate::decompress(&bomb, 1024 * 1024),
        Err(DecompressError::OutputSizeExceeded {
            max_output_size: 1_048_576
        })
    ));

    // Exact cap succeeds; cap - 1 returns OutputSizeExceeded.
    let raw = vec![0xABu8; 4096];
    let compressed = crate::compress(&raw, CompressionLevel::Fastest);
    assert_eq!(crate::decompress(&compressed, raw.len()).unwrap(), raw);
    assert!(matches!(
        crate::decompress(&compressed, raw.len() - 1),
        Err(DecompressError::OutputSizeExceeded { max_output_size }) if max_output_size == raw.len() - 1
    ));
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

    assert_eq!(crate::decompress(&compressed, raw.len()).unwrap(), raw);

    let mut bad = compressed.clone();
    *bad.last_mut().unwrap() ^= 0x01;
    for cap in [raw.len() * 2, raw.len()] {
        assert!(
            matches!(
                crate::decompress(&bad, cap),
                Err(DecompressError::ChecksumMismatch { expected, got }) if expected != got
            ),
            "cap={cap}: expected ChecksumMismatch"
        );
    }
}

#[test]
fn multi_frame_skippable_and_trailing_garbage() {
    use crate::{CompressionLevel, DecompressError};
    use alloc::vec::Vec;

    let push_skip = |buf: &mut Vec<u8>, len: usize| {
        buf.extend_from_slice(&0x184D_2A50u32.to_le_bytes());
        buf.extend_from_slice(&(len as u32).to_le_bytes());
        buf.resize(buf.len() + len, 0xEE);
    };

    let part1 = b"first zstd frame payload -- hello world! ";
    let part2 = b"second zstd frame payload -- concatenated stream.";
    let expected: Vec<u8> = [part1.as_slice(), part2.as_slice()].concat();

    let mut stream = Vec::new();
    push_skip(&mut stream, 16);
    stream.extend_from_slice(&crate::compress(part1, CompressionLevel::Default));
    push_skip(&mut stream, 32);
    stream.extend_from_slice(&crate::compress(part2, CompressionLevel::Fastest));
    push_skip(&mut stream, 8);

    assert_eq!(
        crate::decompress(&stream, expected.len()).unwrap(),
        expected
    );
    assert!(matches!(
        crate::decompress(&stream, expected.len() - 1),
        Err(DecompressError::OutputSizeExceeded { max_output_size }) if max_output_size == expected.len() - 1
    ));

    // Skippable-only decodes empty; truncated skippable or trailing garbage fails InvalidInput.
    let mut skip_only = Vec::new();
    push_skip(&mut skip_only, 12);
    assert!(crate::decompress(&skip_only, 0).unwrap().is_empty());
    assert!(matches!(
        crate::decompress(&skip_only[..skip_only.len() - 1], 64),
        Err(DecompressError::InvalidInput(_))
    ));

    let mut trailing = crate::compress(part1, CompressionLevel::Default);
    trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    assert!(matches!(
        crate::decompress(&trailing, part1.len()),
        Err(DecompressError::InvalidInput(_))
    ));
}

#[test]
fn unknown_fcs_streaming_fallback_cap_and_checksum() {
    use crate::DecompressError;
    use alloc::vec::Vec;

    let payload = b"streaming frame without declared Frame_Content_Size!";
    let mut h = crate::xxhash64::XxHash64::with_seed(0);
    h.write(payload);
    let checksum = h.finish() as u32;

    let mut frame = Vec::new();
    frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    frame.push(0b0000_0100); // FCS_Flag=0, Single_Segment=0, Checksum=1
    frame.push(0x00); // Window_Descriptor = 1 KiB
    let bh = 1u32 | ((payload.len() as u32) << 3);
    frame.extend_from_slice(&bh.to_le_bytes()[..3]);
    frame.extend_from_slice(payload);
    frame.extend_from_slice(&checksum.to_le_bytes());

    assert_eq!(crate::decompress(&frame, payload.len()).unwrap(), payload);
    assert!(matches!(
        crate::decompress(&frame, payload.len() - 1),
        Err(DecompressError::OutputSizeExceeded { max_output_size }) if max_output_size == payload.len() - 1
    ));

    let mut bad = frame.clone();
    *bad.last_mut().unwrap() ^= 0x80;
    assert!(matches!(
        crate::decompress(&bad, payload.len()),
        Err(DecompressError::ChecksumMismatch { .. })
    ));
}

#[test]
fn forged_and_lying_fcs_and_truncated_blocks() {
    use crate::CompressionLevel;
    use crate::DecompressError;
    use crate::decoding::errors::FrameDecoderError;
    use alloc::vec::Vec;

    // 14-byte header declaring 512 MiB FCS with 0 block bytes: must fall back
    // to streaming without allocating 512 MiB and fail on EOF.
    let mut giant = Vec::new();
    giant.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    giant.push(0b1100_0000); // 8-byte FCS, Single_Segment=0
    giant.push(0x00); // 1 KiB window
    giant.extend_from_slice(&(512u64 * 1024 * 1024).to_le_bytes());
    assert!(matches!(
        crate::decompress(&giant, usize::MAX),
        Err(DecompressError::Decompressor(_))
    ));

    // Lying FCS underflow (declares 10, emits 5) and overflow (declares 5, emits 10).
    let mut under = Vec::new();
    under.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    under.push(0b0010_0000); // Single_Segment=1, 1-byte FCS
    under.push(10);
    under.extend_from_slice(&(1u32 | (5u32 << 3)).to_le_bytes()[..3]);
    under.extend_from_slice(b"hello");
    assert!(matches!(
        crate::decompress(&under, 1024),
        Err(DecompressError::Decompressor(
            FrameDecoderError::ContentSizeMismatch {
                declared: 10,
                actual: Some(5)
            }
        ))
    ));

    let mut over = Vec::new();
    over.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    over.push(0b0010_0000);
    over.push(5);
    over.extend_from_slice(&(1u32 | (10u32 << 3)).to_le_bytes()[..3]);
    over.extend_from_slice(b"0123456789");
    assert!(matches!(
        crate::decompress(&over, 1024),
        Err(DecompressError::Decompressor(
            FrameDecoderError::ContentSizeMismatch {
                declared: 5,
                actual: None
            }
        ))
    ));

    // Truncated multi-block payload returns Decompressor.
    let raw: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
    let compressed = crate::compress(&raw, CompressionLevel::Default);
    assert!(matches!(
        crate::decompress(&compressed[..compressed.len() / 2], raw.len() * 2),
        Err(DecompressError::Decompressor(_))
    ));
}

#[test]
fn decompress_with_stop_and_streaming_fallback_and_corpus() {
    use crate::{CompressionLevel, DecompressError};
    use alloc::{vec, vec::Vec};
    use core::error::Error;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use enough::{Stop, StopReason};

    struct FailAfter {
        polls: AtomicUsize,
        limit: usize,
    }
    impl Stop for FailAfter {
        fn check(&self) -> Result<(), StopReason> {
            if self.polls.fetch_add(1, Ordering::Relaxed) >= self.limit {
                Err(StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    let raw: Vec<u8> = (0..600_000u32)
        .map(|i| ((i.wrapping_mul(73) ^ (i >> 5)) & 0xFF) as u8)
        .collect();
    let compressed = crate::compress(&raw, CompressionLevel::Fastest);

    for limit in [0usize, 3] {
        let stop = FailAfter {
            polls: AtomicUsize::new(0),
            limit,
        };
        assert!(matches!(
            crate::decompress_with_stop(&compressed, raw.len(), &stop),
            Err(DecompressError::Cancelled(StopReason::Cancelled))
        ));
    }
    assert_eq!(
        crate::decompress_with_stop(&compressed, raw.len(), &enough::Unstoppable).unwrap(),
        raw
    );

    // Extreme-ratio (>64x) valid payload through lazy streaming fallback + corpus frames.
    let zeros = vec![0u8; 2 * 1024 * 1024];
    let zeros_zst = crate::compress(&zeros, CompressionLevel::Fastest);
    assert_eq!(crate::decompress(&zeros_zst, zeros.len()).unwrap(), zeros);

    let z89 = include_bytes!("../../decodecorpus_files/z000089.zst");
    let exp89 = include_bytes!("../../decodecorpus_files/z000089");
    assert_eq!(crate::decompress(z89, exp89.len()).unwrap(), exp89);

    let z90 = include_bytes!("../../decodecorpus_files/z000090.zst");
    let exp90 = include_bytes!("../../decodecorpus_files/z000090");
    assert_eq!(crate::decompress(z90, exp90.len()).unwrap(), exp90);

    // Unconditional Display + core::error::Error (including no_std).
    let err = crate::decompress(&[0, 1, 2, 3], 64).unwrap_err();
    assert!(!alloc::format!("{err}").is_empty());
    let dyn_err: &dyn Error = &err;
    #[cfg(feature = "std")]
    assert!(dyn_err.source().is_some());
    #[cfg(not(feature = "std"))]
    let _ = dyn_err;
}
