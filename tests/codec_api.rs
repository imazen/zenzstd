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
}
