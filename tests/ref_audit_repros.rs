//! Deterministic, zero-binary reproducer tests for confirmed bugs found during
//! the line-by-line audit of `zenzstd` against reference C `libzstd` and RFC 8878.
//!
//! Every test here was written to FAIL against C `libzstd` / RFC 8878 BEFORE its
//! corresponding fix was applied.

use zenzstd::dict::{DecoderDictionary, EncoderDictionary, train_from_samples};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable, stream};

/// Helper: train a small valid formatted dictionary and locate the byte offset
/// of its 12-byte `[rep1, rep2, rep3]` repeat-offset header.
fn train_dict_and_find_rep_offset(dict_size: usize) -> (Vec<u8>, usize) {
    let mut samples = Vec::new();
    for i in 0..40usize {
        let mut s = Vec::new();
        for j in 0..8usize {
            s.extend_from_slice(
                format!("key_{j}:value_{i}_the_quick_brown_fox_jumps_over_lazy_dog;").as_bytes(),
            );
        }
        samples.push(s);
    }
    let refs: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    let dict = train_from_samples(&refs, dict_size).expect("train dict");
    // Parse with DecoderDictionary to learn exact content length; the 12-byte
    // repeat offsets sit immediately before `dict_content` at the end.
    let parsed = DecoderDictionary::from_formatted(&dict).expect("parse trained dict");
    let content_len = parsed.content().len();
    let rep_pos = dict.len() - content_len - 12;
    let r1 = u32::from_le_bytes(dict[rep_pos..rep_pos + 4].try_into().unwrap());
    let r2 = u32::from_le_bytes(dict[rep_pos + 4..rep_pos + 8].try_into().unwrap());
    let r3 = u32::from_le_bytes(dict[rep_pos + 8..rep_pos + 12].try_into().unwrap());
    assert_eq!([r1, r2, r3], parsed.offset_history());
    (dict, rep_pos)
}

/// BUG-2 end-to-end repro: formatted dictionary with `rep1 = 2000` (valid for a
/// 4 KiB dictionary!) compressed with `window_log = Some(10)` (`window_size = 1024`)
/// at `BtLazy2` (L13, which calls `search_binary_tree` -> `try_repcodes`).
///
/// Without a `window_size` guard in `try_repcodes`, once `pos >= 2000` inside
/// `MatchState::history` (which retains `window_size + 64 KiB` slack), `try_repcodes`
/// emits a repcode match with `offset = 2000 > window_size = 1024`, which C `libzstd`
/// rejects as corrupt!
#[test]
fn repro_bug2_dict_large_rep_with_narrow_window_log_accepted_by_c_libzstd() {
    let (mut dict_bytes, rep_pos) = train_dict_and_find_rep_offset(4096);
    let parsed = DecoderDictionary::from_formatted(&dict_bytes).unwrap();
    let content_len = parsed.content().len();
    assert!(content_len >= 2500, "content_len={content_len}");

    // Patch rep1 to 2000 (100% legal RFC 8878 formatted dict: 1 <= 2000 <= content_len).
    dict_bytes[rep_pos..rep_pos + 4].copy_from_slice(&2000u32.to_le_bytes());

    // Confirm C libzstd accepts this formatted dictionary!
    let mut c_dec = zstd::bulk::Decompressor::with_dictionary(&dict_bytes)
        .expect("C libzstd must accept valid formatted dict with rep1=2000");

    // Craft a multi-block payload (> 1024 bytes so non-single-segment with Window_Size = 1024)
    // where bytes at offset 2000 inside history repeat the earlier bytes!
    // Block 0 (bytes 0..1024) + Block 1 (bytes 1024..2048) + Block 2 (bytes 2048..3072).
    // History after seed_from_dict (truncated to window_size=1024):
    //   history[0..1024] = dict tail (1024 bytes)
    //   history[1024..2048] = input[0..1024]
    //   history[2048..3072] = input[1024..2048]
    // Make input[0..1024] unique PRNG (so block 0 emits no matches, preserving rep1=2000!),
    // and make input[1024..1024+64] equal to history[48..112] (distance = 2000 = rep1!).
    let dict_tail = &parsed.content()[content_len - 1024..];
    let mut input = Vec::with_capacity(3072);
    let mut s = 0x1234_5678_9abc_def1u64;
    for _ in 0..1024 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        input.push((s >> 56) as u8);
    }
    // Block 1 (input[1024..2048], history[2048..3072]):
    // Put 5 literal bytes so lit_len > 0 (meaning rep_idx 0 -> rep[0] = 2000),
    // then 64 bytes copied from history[2048 + 5 - 2000] = history[53] = dict_tail[53..117]!
    input.extend_from_slice(&[0xFA, 0xFB, 0xFC, 0xFD, 0xFE]);
    input.extend_from_slice(&dict_tail[53..53 + 64]);
    // Pad rest of input with more copies at distance 2000 + unique bytes.
    while input.len() < 3072 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        input.push((s >> 56) as u8);
    }

    let enc_dict = EncoderDictionary::from_formatted(&dict_bytes).unwrap();
    for level in [9, 10, 11, 13, 16] {
        let mut comp = Compressor::new(CompressionLevel::Level(level))
            .with_window_log(Some(10))
            .with_dictionary(enc_dict.clone());
        let compressed = comp.compress_to_vec(&input, Unstoppable).unwrap();

        let c_out = c_dec
            .decompress(&compressed, input.len() + 1024)
            .unwrap_or_else(|e| {
                panic!(
                    "C libzstd rejected frame at L{level} with wlog=10 + formatted dict rep1=2000: {e}"
                )
            });
        assert_eq!(c_out, input, "C libzstd mismatch at L{level}");

        let mut z_dec = Decompressor::new()
            .with_dictionary_bytes(&dict_bytes)
            .unwrap();
        let z_out = z_dec.decompress_to_vec(&compressed, Unstoppable).unwrap();
        assert_eq!(z_out, input, "zenzstd mismatch at L{level}");
    }
}

/// BUG-3 end-to-end repro: formatted dictionary with `dict_id == 0` (valid per
/// RFC 8878 §5) must encode `Dictionary_ID_Flag = 0` (0 bytes) in the frame
/// header, matching C `libzstd` `zstd_compress.c:4724`.
#[test]
fn repro_bug3_zero_dict_id_omits_dict_id_field_in_frame_header() {
    let (mut dict_bytes, _) = train_dict_and_find_rep_offset(2048);
    // Patch dict_id (bytes 4..8) to 0 (legal per RFC 8878 §5).
    dict_bytes[4..8].copy_from_slice(&0u32.to_le_bytes());

    let enc_dict = EncoderDictionary::from_formatted(&dict_bytes).unwrap();
    assert_eq!(enc_dict.id(), 0);

    let payload = b"key_0:value_1_the_quick_brown_fox_jumps_over_lazy_dog;";
    let mut comp = Compressor::new(CompressionLevel::Default).with_dictionary(enc_dict);
    let compressed = comp.compress_to_vec(payload, Unstoppable).unwrap();

    // Byte 4 is Frame_Header_Descriptor; bits 0..2 are Dictionary_ID_Flag.
    assert_eq!(
        compressed[4] & 0x03,
        0,
        "dict_id == 0 must emit Dictionary_ID_Flag = 0, got FHD=0x{:02X}",
        compressed[4]
    );

    // Must round-trip cleanly through C libzstd with the same dictionary.
    let mut c_dec = zstd::bulk::Decompressor::with_dictionary(&dict_bytes).unwrap();
    let c_out = c_dec.decompress(&compressed, payload.len() + 64).unwrap();
    assert_eq!(c_out.as_slice(), payload);
}

/// BUG-4 repro: RFC 8878 §3.1.1.1.1.4 mandates that bit 3 (`0x08`) of
/// `Frame_Header_Descriptor` is reserved and MUST be zero; decoders MUST reject
/// frames with bit 3 set (verified against C `libzstd`).
#[test]
fn repro_bug4_decoder_rejects_reserved_fhd_bit() {
    let payload = b"hello world hello world hello world";
    let mut frame = zstd::stream::encode_all(payload.as_slice(), 3).unwrap();
    assert_eq!(frame[4] & 0x08, 0);
    // Set reserved bit 3 in Frame_Header_Descriptor.
    frame[4] |= 0x08;

    // C libzstd MUST reject it.
    assert!(
        zstd::stream::decode_all(frame.as_slice()).is_err(),
        "C libzstd must reject reserved FHD bit"
    );

    // zenzstd Decompressor (direct slice & vec paths) MUST reject it.
    assert!(
        Decompressor::new()
            .decompress_to_vec(&frame, Unstoppable)
            .is_err(),
        "zenzstd Decompressor::decompress_to_vec accepted reserved FHD bit 3!"
    );
    let mut out = vec![0u8; payload.len() + 64];
    assert!(
        Decompressor::new()
            .decompress(&frame, &mut out, Unstoppable)
            .is_err(),
        "zenzstd Decompressor::decompress accepted reserved FHD bit 3!"
    );
    // zenzstd streaming Decoder MUST also reject it.
    assert!(
        stream::decode_all(frame.as_slice()).is_err(),
        "zenzstd stream::decode_all accepted reserved FHD bit 3!"
    );
}

/// BUG-5 repro: RFC 8878 §3.1.1.3.2.1.1 mandates that bits 1..0 of the
/// `Symbol_Compression_Modes` byte are reserved and MUST be zero; decoders MUST
/// reject any non-zero reserved bits (verified against C `libzstd`).
#[test]
fn repro_bug5_decoder_rejects_reserved_symbol_compression_mode_bits() {
    // Craft a minimal valid zstd frame with 1 compressed block containing:
    // - Frame header: magic (4B) + FHD (single_segment=1, FCS=1B: 0x20) + FCS=8
    // - Block header: last=1, type=Compressed (2), size=8 => (8<<3)|(2<<1)|1 = 0x45, 0x00, 0x00
    // - Literals section: Raw, 1-byte header, len=4 => (4<<3)|0 = 0x20, then b"ABCD"
    // - Sequences section: num_sequences=1 (0x01), modes=0x54 (LL=RLE(1), OF=RLE(1), ML=RLE(1), reserved=00)
    //   Wait: use RLE for all 3 tables (LL=4, OF=2 (off_base=4 => offset=1? No, OF code 2 => 1<<2 + 2 bits)):
    //   Even simpler: LL=RLE(4) -> ll=4, OF=RLE(0) -> off_base = 1<<0 = 1 (rep1=1), ML=RLE(1) -> ml=4!
    //   With 0 extra bits for LL(4), OF(0), ML(1), and 0 FSE bits for RLE, bitstream is just 1-byte sentinel `0x01`!
    //   Check reconstruction: 4 literals "ABCD" + match(offset=1, len=4) => "ABCDDDDD" (8 bytes)!
    let make_frame = |reserved_bits: u8| -> Vec<u8> {
        let mut block = Vec::new();
        // Raw literals: len=4, 1-byte header -> (4 << 3) | 0 = 0x20
        block.push(0x20);
        block.extend_from_slice(b"ABCD");
        // Sequences: nbSeq = 1
        block.push(0x01);
        // Symbol_Compression_Modes: LL=RLE(1)<<6 | OF=RLE(1)<<4 | ML=RLE(1)<<2 | reserved_bits
        block.push(0x54 | reserved_bits);
        // RLE symbols: LL=4 (lit_len=4), OF=0 (off_base=1 => rep1=1), ML=1 (match_len=4)
        block.push(4);
        block.push(0);
        block.push(1);
        // Bitstream: sentinel 0x01 (0 bits of data)
        block.push(0x01);

        let mut frame = Vec::new();
        frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes()); // magic
        frame.push(0x00); // FHD: single_segment=0, no FCS (Window_Size=1024 >= block.len()=11)
        frame.push(0x00); // Window_Descriptor: Window_Size = 1024
        let bh = ((block.len() as u32) << 3) | (2 << 1) | 1;
        frame.extend_from_slice(&bh.to_le_bytes()[..3]);
        frame.extend_from_slice(&block);
        frame
    };

    // Sanity: reserved_bits == 0 MUST decode cleanly in both C libzstd and zenzstd!
    let valid = make_frame(0);
    assert_eq!(
        zstd::stream::decode_all(valid.as_slice()).unwrap(),
        b"ABCDDDDD"
    );
    assert_eq!(
        Decompressor::new()
            .decompress_to_vec(&valid, Unstoppable)
            .unwrap(),
        b"ABCDDDDD"
    );

    // Non-zero reserved bits (0b01, 0b10, 0b11) MUST be rejected by BOTH C libzstd and zenzstd!
    for reserved in [0x01u8, 0x02, 0x03] {
        let bad = make_frame(reserved);
        assert!(
            zstd::stream::decode_all(bad.as_slice()).is_err(),
            "C libzstd must reject reserved mode bits 0b{reserved:02b}"
        );
        assert!(
            Decompressor::new()
                .decompress_to_vec(&bad, Unstoppable)
                .is_err(),
            "zenzstd Decompressor accepted reserved Symbol_Compression_Modes bits 0b{reserved:02b}!"
        );
        assert!(
            stream::decode_all(bad.as_slice()).is_err(),
            "zenzstd stream::decode_all accepted reserved Symbol_Compression_Modes bits 0b{reserved:02b}!"
        );
    }
}

/// BUG-6 repro: RFC 8878 §3.1.1.2 mandates `Block_Maximum_Size = min(Window_Size, 128 KiB)`.
/// Both `Block_Size` and decompressed block size MUST NOT exceed `Block_Maximum_Size`.
#[test]
fn repro_bug6_decoder_enforces_block_maximum_size() {
    // Case 6a: Window_Size = 1024 (window_descriptor = 0x00, non-single-segment),
    // containing a Raw block of 2048 bytes (> Block_Maximum_Size = 1024).
    let mut frame_raw_too_big = Vec::new();
    frame_raw_too_big.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    frame_raw_too_big.push(0x00); // FHD: single_segment=0, no FCS, no checksum, no dict
    frame_raw_too_big.push(0x00); // Window_Descriptor: exp=0, mant=0 => Window_Size = 1024
    let bh = (2048u32 << 3) | 1; // last=1, Raw (0), size=2048
    frame_raw_too_big.extend_from_slice(&bh.to_le_bytes()[..3]);
    frame_raw_too_big.extend(core::iter::repeat_n(b'A', 2048));

    assert!(
        zstd::stream::decode_all(frame_raw_too_big.as_slice()).is_err(),
        "C libzstd must reject Raw block larger than Window_Size"
    );
    assert!(
        Decompressor::new()
            .decompress_to_vec(&frame_raw_too_big, Unstoppable)
            .is_err(),
        "zenzstd Decompressor::decompress_to_vec accepted 2048-byte Raw block with Window_Size=1024!"
    );
    let mut out_buf = vec![0u8; 4096];
    assert!(
        Decompressor::new()
            .decompress(&frame_raw_too_big, &mut out_buf, Unstoppable)
            .is_err(),
        "zenzstd Decompressor::decompress accepted 2048-byte Raw block with Window_Size=1024!"
    );
    assert!(
        stream::decode_all(frame_raw_too_big.as_slice()).is_err(),
        "zenzstd stream::decode_all accepted 2048-byte Raw block with Window_Size=1024!"
    );

    // Case 6b: 0-sequence Compressed block whose RLE literals section has
    // regenerated_size = 200_000 (> 128 KiB MAX_BLOCK_SIZE!).
    let regen = 200_000u32;
    let mut block = Vec::new();
    // RLE literals (type=1), 3-byte header (size_format=0b11), 20-bit regen_size:
    let lit_hdr = (regen << 4) | (0b11 << 2) | 1;
    block.extend_from_slice(&lit_hdr.to_le_bytes()[..3]);
    block.push(b'X'); // RLE byte
    block.push(0x00); // 0 sequences

    let mut frame_zero_seq_bomb = Vec::new();
    frame_zero_seq_bomb.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    frame_zero_seq_bomb.push(0x00); // non-single-segment, no FCS
    frame_zero_seq_bomb.push(8 << 3); // Window_Size = 1 << 18 = 256 KiB
    let bh2 = ((block.len() as u32) << 3) | (2 << 1) | 1; // last=1, Compressed
    frame_zero_seq_bomb.extend_from_slice(&bh2.to_le_bytes()[..3]);
    frame_zero_seq_bomb.extend_from_slice(&block);

    assert!(
        zstd::stream::decode_all(frame_zero_seq_bomb.as_slice()).is_err(),
        "C libzstd must reject 0-sequence Compressed block expanding to > 128 KiB"
    );
    assert!(
        Decompressor::new()
            .decompress_to_vec(&frame_zero_seq_bomb, Unstoppable)
            .is_err(),
        "zenzstd Decompressor accepted 200 KiB 0-sequence Compressed block!"
    );
    assert!(
        stream::decode_all(frame_zero_seq_bomb.as_slice()).is_err(),
        "zenzstd stream::decode_all accepted 200 KiB 0-sequence Compressed block!"
    );
}

/// BUG-7 repro: RFC 8878 §5 & C `libzstd` `ZSTD_loadDEntropy` require all 3
/// formatted-dictionary repeat offsets to satisfy `1 <= rep <= dict_content.len()`.
#[test]
fn repro_bug7_formatted_dict_rejects_out_of_range_rep_offsets() {
    let (dict_bytes, rep_pos) = train_dict_and_find_rep_offset(2048);
    let content_len = DecoderDictionary::from_formatted(&dict_bytes)
        .unwrap()
        .content()
        .len() as u32;

    // Case 7a: rep1 == 0
    let mut bad_zero = dict_bytes.clone();
    bad_zero[rep_pos..rep_pos + 4].copy_from_slice(&0u32.to_le_bytes());
    assert!(
        zstd::bulk::Decompressor::with_dictionary(&bad_zero).is_err(),
        "C libzstd must reject formatted dict with rep1 == 0"
    );
    assert!(
        DecoderDictionary::from_formatted(&bad_zero).is_err(),
        "zenzstd DecoderDictionary::from_formatted accepted rep1 == 0!"
    );
    assert!(
        EncoderDictionary::from_formatted(&bad_zero).is_err(),
        "zenzstd EncoderDictionary::from_formatted accepted rep1 == 0!"
    );

    // Case 7b: rep2 == content_len + 1
    let mut bad_oob = dict_bytes.clone();
    bad_oob[rep_pos + 4..rep_pos + 8].copy_from_slice(&(content_len + 1).to_le_bytes());
    assert!(
        zstd::bulk::Decompressor::with_dictionary(&bad_oob).is_err(),
        "C libzstd must reject formatted dict with rep2 > dict_content.len()"
    );
    assert!(
        DecoderDictionary::from_formatted(&bad_oob).is_err(),
        "zenzstd DecoderDictionary::from_formatted accepted rep2 > dict_content.len()!"
    );
    assert!(
        EncoderDictionary::from_formatted(&bad_oob).is_err(),
        "zenzstd EncoderDictionary::from_formatted accepted rep2 > dict_content.len()!"
    );
}

/// BUG-10 repro: when a formatted dictionary has `dict_id == 0` (so the frame
/// header legitimately omits `Dictionary_ID` per RFC 8878 §3.1.1.1.1.6 / BUG-3),
/// `FrameDecoder` MUST still initialize from the loaded `dict_id == 0` dictionary
/// instead of silently decoding without the dictionary and producing corrupt bytes!
#[test]
fn repro_bug10_decoder_uses_loaded_zero_id_dict_when_frame_omits_dict_id() {
    use std::io::Read;

    let (mut dict_bytes, _) = train_dict_and_find_rep_offset(2048);
    dict_bytes[4..8].copy_from_slice(&0u32.to_le_bytes());

    let enc_dict = EncoderDictionary::from_formatted(&dict_bytes).unwrap();
    let dec_dict = DecoderDictionary::from_formatted(&dict_bytes).unwrap();
    let payload = b"key_0:value_1_the_quick_brown_fox_jumps_over_lazy_dog;";

    let frame = Compressor::new(CompressionLevel::Default)
        .with_dictionary(enc_dict)
        .compress_to_vec(payload, Unstoppable)
        .unwrap();
    assert_eq!(frame[4] & 0x03, 0, "frame must omit dict_id when id == 0");

    // Verify zenzstd Decompressor (vec + slice) and stream::Decoder all decode exact bytes!
    let vec_out = Decompressor::new()
        .with_dictionary(dec_dict.clone())
        .decompress_to_vec(&frame, Unstoppable)
        .unwrap();
    assert_eq!(vec_out.as_slice(), payload, "BUG-10: vec decode mismatch");

    let mut slice_buf = vec![0u8; payload.len() + 32];
    let outcome = Decompressor::new()
        .with_dictionary(dec_dict.clone())
        .decompress(&frame, &mut slice_buf, Unstoppable)
        .unwrap();
    assert_eq!(
        &slice_buf[..outcome.output_written()],
        payload,
        "BUG-10: slice decode mismatch"
    );

    let mut sdec = stream::Decoder::with_dictionary(frame.as_slice(), dec_dict).unwrap();
    let mut stream_out = Vec::new();
    sdec.read_to_end(&mut stream_out).unwrap();
    assert_eq!(
        stream_out.as_slice(),
        payload,
        "BUG-10: stream decode mismatch"
    );
}
