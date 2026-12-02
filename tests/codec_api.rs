//! Integration tests for the unified root `Compressor`, `Decompressor`,
//! `CompressError`, `DecompressError`, `ChecksumPolicy`, `StreamingDecoder`
//! checksum verification, and C `libzstd 1.6.0` bidirectional interop.

use core::sync::atomic::{AtomicUsize, Ordering};
use zenzstd::{
    ChecksumPolicy, CompressError, CompressionLevel, Compressor, DecompressError, Decompressor,
    Stop, StopReason, Unstoppable,
};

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

fn make_payload(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0u32;
    while out.len() < len {
        let line = format!(
            "record={i:06} host=node-{} path=/api/v1/items/{} status=200 ok=true\n",
            i % 8,
            i % 37
        );
        out.extend_from_slice(line.as_bytes());
        i += 1;
    }
    out.truncate(len);
    out
}

#[test]
fn compressor_and_decompressor_reuse_and_c_interop() {
    let mut comp = Compressor::new(CompressionLevel::Default).with_checksum(true);
    let mut dec = Decompressor::new();

    let payloads: [&[u8]; 5] = [
        b"",
        b"x",
        b"the quick brown fox jumps over the lazy dog, again and again",
        &vec![0xABu8; 4096],
        &(0..200_000u32)
            .map(|i| (i.wrapping_mul(31) % 251) as u8)
            .collect::<Vec<_>>(),
    ];

    let mut scratch_enc = Vec::new();
    let mut scratch_dec = Vec::new();

    for &level in &[
        CompressionLevel::Uncompressed,
        CompressionLevel::Fastest,
        CompressionLevel::Default,
        CompressionLevel::Better,
        CompressionLevel::Best,
        CompressionLevel::Level(19),
    ] {
        comp.set_level(level);
        for &payload in &payloads {
            // compress_into + decompress_into (reusing both Vecs)
            scratch_enc.clear();
            let written = comp
                .compress_into(payload, &mut scratch_enc, Unstoppable)
                .unwrap();
            assert_eq!(written, scratch_enc.len());
            assert!(written <= Compressor::compress_bound(payload.len()));

            // C libzstd 1.6.0 must accept every frame (including checksum + FCS).
            let c_dec = zstd::stream::decode_all(scratch_enc.as_slice()).unwrap_or_else(|e| {
                panic!("C libzstd rejected {level:?} len={}: {e}", payload.len())
            });
            assert_eq!(c_dec.as_slice(), payload);

            // Our Decompressor::decompress_into
            scratch_dec.clear();
            let outcome = dec
                .decompress_into(&scratch_enc, &mut scratch_dec, Unstoppable)
                .unwrap();
            assert_eq!(outcome.input_consumed(), scratch_enc.len());
            assert_eq!(outcome.output_written(), payload.len());
            assert_eq!(scratch_dec.as_slice(), payload);

            // Direct slice-to-slice compress + decompress
            let mut enc_buf = vec![0u8; Compressor::compress_bound(payload.len())];
            let enc_n = comp.compress(payload, &mut enc_buf, Unstoppable).unwrap();
            let mut dec_buf = vec![0u8; payload.len()];
            let slice_out = dec
                .decompress(&enc_buf[..enc_n], &mut dec_buf, Unstoppable)
                .unwrap();
            assert_eq!(slice_out.output_written(), payload.len());
            assert_eq!(dec_buf.as_slice(), payload);
        }
    }
}

#[test]
fn compress_insufficient_space_and_cancellation() {
    let raw: Vec<u8> = (0..600_000u32)
        .map(|i| ((i.wrapping_mul(73) ^ (i >> 5)) & 0xFF) as u8)
        .collect();
    let mut comp = Compressor::new(CompressionLevel::Default);

    // Slice too small returns InsufficientSpace with exact needed size.
    let mut tiny = [0u8; 4];
    let err = comp.compress(&raw, &mut tiny, Unstoppable).unwrap_err();
    assert!(
        matches!(err, CompressError::InsufficientSpace { needed, available: 4 } if needed > 4),
        "expected InsufficientSpace, got {err:?}"
    );

    // Pre-stopped and mid-stream cancellation during multi-block encode.
    for limit in [0usize, 2] {
        let stop = FailAfter {
            polls: AtomicUsize::new(0),
            limit,
        };
        let mut out = vec![0xAAu8; 16];
        let err = comp.compress_into(&raw, &mut out, &stop).unwrap_err();
        assert_eq!(err, CompressError::Cancelled(StopReason::Cancelled));
        // Output Vec must be rolled back to its original length on error.
        assert_eq!(out.len(), 16);
    }
}

#[test]
fn decompressor_checksum_policy_fcs_bomb_multiframe_and_cancellation() {
    let raw: Vec<u8> = (0..600_000u32)
        .map(|i| ((i.wrapping_mul(73) ^ (i >> 5)) & 0xFF) as u8)
        .collect();
    let mut comp = Compressor::new(CompressionLevel::Default).with_checksum(true);
    let compressed = comp.compress_to_vec(&raw, Unstoppable).unwrap();

    // Corrupted checksum fails under Verify (including at exact cap) and passes under Ignore.
    let mut bad_cksum = compressed.clone();
    *bad_cksum.last_mut().unwrap() ^= 0x01;

    let mut dec = Decompressor::new().with_max_output_size(Some(raw.len()));
    assert!(matches!(
        dec.decompress_to_vec(&bad_cksum, Unstoppable),
        Err(DecompressError::ChecksumMismatch { expected, got }) if expected != got
    ));
    let mut slice_out = vec![0u8; raw.len()];
    assert!(matches!(
        dec.decompress(&bad_cksum, &mut slice_out, Unstoppable),
        Err(DecompressError::ChecksumMismatch { expected, got }) if expected != got
    ));

    // StreamingDecoder / stream::decode_all must also reject corrupted checksums now!
    assert!(zenzstd::stream::decode_all(bad_cksum.as_slice()).is_err());

    dec.set_checksum_policy(ChecksumPolicy::Ignore);
    assert_eq!(dec.decompress_to_vec(&bad_cksum, Unstoppable).unwrap(), raw);
    dec.set_checksum_policy(ChecksumPolicy::Verify);

    // 16 MiB RLE bomb rejected in O(1) against 1 MiB cap.
    let bomb = zenzstd::compress(&vec![0u8; 16 * 1024 * 1024], CompressionLevel::Fastest);
    assert_eq!(
        zenzstd::decompress(&bomb, 1024 * 1024),
        Err(DecompressError::OutputSizeExceeded {
            max_output_size: 1024 * 1024
        })
    );

    // Forged 512 MiB FCS truncated header does not preallocate 512 MiB.
    let mut forged = Vec::new();
    forged.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    forged.push(0b1100_0000);
    forged.push(0x00);
    forged.extend_from_slice(&(512u64 * 1024 * 1024).to_le_bytes());
    assert_eq!(
        zenzstd::decompress(&forged, usize::MAX),
        Err(DecompressError::CorruptData)
    );

    // Multi-frame + skippable frames.
    let mut multi = Vec::new();
    multi.extend_from_slice(&0x184D_2A50u32.to_le_bytes());
    multi.extend_from_slice(&8u32.to_le_bytes());
    multi.extend_from_slice(&[0u8; 8]);
    multi.extend_from_slice(&zenzstd::compress(b"part-one-", CompressionLevel::Default));
    multi.extend_from_slice(&zenzstd::compress(b"part-two", CompressionLevel::Default));
    assert_eq!(
        zenzstd::decompress(&multi, 1024).unwrap(),
        b"part-one-part-two"
    );

    // Cooperative cancellation during multi-block decode (both slice and Vec paths).
    for limit in [0usize, 3] {
        let stop = FailAfter {
            polls: AtomicUsize::new(0),
            limit,
        };
        assert_eq!(
            dec.decompress_to_vec(&compressed, &stop),
            Err(DecompressError::Cancelled(StopReason::Cancelled))
        );
        let stop2 = FailAfter {
            polls: AtomicUsize::new(0),
            limit,
        };
        assert_eq!(
            dec.decompress(&compressed, &mut slice_out, &stop2),
            Err(DecompressError::Cancelled(StopReason::Cancelled))
        );
    }
}

#[test]
fn compressor_and_decompressor_with_trained_dictionary() {
    let samples: Vec<Vec<u8>> = (0..64u32)
        .map(|i| {
            format!(
                "{{\"service\":\"zenzstd\",\"host\":\"node-{}\",\"ok\":true,\"seq\":{i}}}",
                i % 4
            )
            .into_bytes()
        })
        .collect();
    let sample_refs: Vec<&[u8]> = samples.iter().map(|s| s.as_slice()).collect();
    let dict_bytes = zenzstd::dict::train_from_samples(&sample_refs, 4096).unwrap();

    let mut comp = Compressor::new(CompressionLevel::Default)
        .with_checksum(true)
        .with_formatted_dictionary(&dict_bytes)
        .unwrap();
    let mut dec = Decompressor::new();
    let dict_id = dec.add_dictionary_bytes(&dict_bytes).unwrap();
    assert_ne!(dict_id, 0);

    let compressed = comp.compress_to_vec(&samples[0], Unstoppable).unwrap();
    // Missing dictionary error when unregistered.
    assert_eq!(
        Decompressor::new().decompress_to_vec(&compressed, Unstoppable),
        Err(DecompressError::DictNotProvided { dict_id })
    );
    // Registered dictionary decodes cleanly (both Vec and slice paths).
    assert_eq!(
        dec.decompress_to_vec(&compressed, Unstoppable).unwrap(),
        samples[0]
    );
    let mut out = vec![0u8; samples[0].len()];
    let outcome = dec.decompress(&compressed, &mut out, Unstoppable).unwrap();
    assert_eq!(outcome.output_written(), samples[0].len());
    assert_eq!(out, samples[0]);

    // Reuse the dictionary-attached Compressor across 40 distinct payloads (verifies
    // generational epoch invalidation with dictionary prefill).
    for sample in &samples[..40] {
        let frame = comp.compress_to_vec(sample, Unstoppable).unwrap();
        assert_eq!(dec.decompress_to_vec(&frame, Unstoppable).unwrap(), *sample);
    }
}

#[test]
fn negative_fast_levels_roundtrip_and_c_interop() {
    assert_eq!(CompressionLevel::fast(0), CompressionLevel::Level(-1));
    assert_eq!(CompressionLevel::fast(5), CompressionLevel::Level(-5));
    assert_eq!(
        CompressionLevel::fast(999_999),
        CompressionLevel::Level(-131_072)
    );
    assert!(CompressionLevel::fast(3).is_fast());
    assert!(!CompressionLevel::Default.is_fast());
    assert_eq!(CompressionLevel::fast(7).to_level(), -7);

    let payloads: [Vec<u8>; 4] = [
        b"short hello world hello world".to_vec(),
        make_payload(4096),
        make_payload(40_000),
        make_payload(300_000),
    ];

    let mut dec = Decompressor::new();
    for level in [
        CompressionLevel::fast(1),
        CompressionLevel::fast(3),
        CompressionLevel::fast(5),
        CompressionLevel::fast(7),
        CompressionLevel::Level(-20),
        CompressionLevel::Level(-200_000),
    ] {
        let mut comp = Compressor::new(level).with_checksum(true);
        for payload in &payloads {
            let compressed = comp.compress_to_vec(payload, Unstoppable).unwrap();
            let decoded_zen = dec.decompress_to_vec(&compressed, Unstoppable).unwrap();
            assert_eq!(decoded_zen, *payload, "zen decode failed at {level:?}");
            let decoded_c = zstd::stream::decode_all(compressed.as_slice())
                .unwrap_or_else(|e| panic!("C libzstd rejected {level:?}: {e}"));
            assert_eq!(decoded_c, *payload, "C decode mismatch at {level:?}");
        }
    }
}

#[test]
fn generational_compressor_reuse_across_sizes_levels_and_rle_blocks() {
    let mut comp = Compressor::new(CompressionLevel::Default).with_checksum(true);
    let mut dec = Decompressor::new();
    let mut buf = Vec::new();

    // 1. Interleave RLE blocks with normal blocks across all strategy families.
    let mut rle_mixed = Vec::with_capacity(420_000);
    rle_mixed.extend(core::iter::repeat_n(0xAAu8, 128 * 1024));
    rle_mixed.extend_from_slice(&make_payload(80_000));
    rle_mixed.extend(core::iter::repeat_n(0xBBu8, 128 * 1024));
    rle_mixed.extend_from_slice(&make_payload(80_000));

    for level in [
        CompressionLevel::fast(5),
        CompressionLevel::Level(1),
        CompressionLevel::Level(3),
        CompressionLevel::Level(5),
        CompressionLevel::Level(7),
        CompressionLevel::Level(11),
        CompressionLevel::Level(14),
        CompressionLevel::Level(17),
    ] {
        comp.set_level(level);
        buf.clear();
        comp.compress_into(&rle_mixed, &mut buf, Unstoppable)
            .unwrap();
        assert_eq!(
            dec.decompress_to_vec(&buf, Unstoppable).unwrap(),
            rle_mixed,
            "zen RLE-mixed decode failed at {level:?}"
        );
        assert_eq!(
            zstd::stream::decode_all(buf.as_slice()).unwrap(),
            rle_mixed,
            "C RLE-mixed decode failed at {level:?}"
        );
    }

    // 2. Rapidly reuse a single Compressor across 200 frames of varying sizes and levels.
    let levels = [
        CompressionLevel::fast(7),
        CompressionLevel::fast(1),
        CompressionLevel::Level(1),
        CompressionLevel::Level(3),
        CompressionLevel::Level(7),
        CompressionLevel::Level(11),
    ];
    let sizes = [0usize, 1, 7, 63, 256, 4096, 17_000, 140_000];
    for iter in 0..200usize {
        let lvl = levels[iter % levels.len()];
        let sz = sizes[iter % sizes.len()];
        // Slightly vary content every iteration so stale hash-table hits from previous
        // frames would corrupt the stream if generational invalidation had any bug.
        let mut payload = make_payload(sz);
        for (idx, b) in payload.iter_mut().enumerate() {
            *b = b.wrapping_add(((iter * 13 + idx / 97) & 0xFF) as u8);
        }
        comp.set_level(lvl);
        buf.clear();
        comp.compress_into(&payload, &mut buf, Unstoppable).unwrap();
        let restored = dec.decompress_to_vec(&buf, Unstoppable).unwrap();
        assert_eq!(restored, payload, "mismatch on iter {iter} {lvl:?} sz={sz}");
        if iter % 10 == 0 {
            let c_restored = zstd::stream::decode_all(buf.as_slice()).unwrap();
            assert_eq!(
                c_restored, payload,
                "C mismatch on iter {iter} {lvl:?} sz={sz}"
            );
        }
    }
}
