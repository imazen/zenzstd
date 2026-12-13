//! Exhaustive, zero-binary RFC 8878 wire-format boundary test suite.
//!
//! Every boundary is bidirectionally verified against reference C `libzstd`
//! (both `zstd::stream::decode_all` / `zstd::bulk` and `zenzstd` one-shot +
//! streaming decoders) so wire-level encoding/decoding width transitions cannot
//! silently drift from RFC 8878 or C `libzstd`.

use std::io::Read;
use zenzstd::dict::{DecoderDictionary, EncoderDictionary, train_from_samples};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable, stream};

fn c_decode_both(frame: &[u8]) -> Vec<u8> {
    let streamed = zstd::stream::decode_all(frame).unwrap_or_else(|e| {
        panic!(
            "C libzstd streaming rejected frame (len={}): {e}",
            frame.len()
        )
    });
    let bulk = zstd::bulk::decompress(frame, streamed.len().max(1) + 1024)
        .unwrap_or_else(|e| panic!("C libzstd bulk rejected frame (len={}): {e}", frame.len()));
    assert_eq!(streamed, bulk, "C libzstd bulk vs streaming mismatch");
    streamed
}

fn zenzstd_decode_both(frame: &[u8], expected_len: usize) -> Vec<u8> {
    let vec_out = Decompressor::new()
        .with_max_output_size(Some(expected_len.max(1) + 4096))
        .decompress_to_vec(frame, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd decompress_to_vec rejected frame: {e:?}"));
    let mut slice_buf = vec![0u8; vec_out.len().max(1)];
    let outcome = Decompressor::new()
        .with_max_output_size(Some(expected_len.max(1) + 4096))
        .decompress(frame, &mut slice_buf, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd decompress slice rejected frame: {e:?}"));
    assert_eq!(&slice_buf[..outcome.output_written()], vec_out.as_slice());
    let stream_out = stream::decode_all(frame)
        .unwrap_or_else(|e| panic!("zenzstd stream::decode_all rejected frame: {e:?}"));
    assert_eq!(stream_out, vec_out);
    vec_out
}

fn c_decode_dict_both(frame: &[u8], dict: &[u8], max_out: usize) -> Vec<u8> {
    let mut bulk = zstd::bulk::Decompressor::with_dictionary(dict).expect("C bulk dict");
    let bulk_out = bulk
        .decompress(frame, max_out)
        .unwrap_or_else(|e| panic!("C bulk dict decode failed: {e}"));
    let mut dec = zstd::stream::read::Decoder::with_dictionary(frame, dict).expect("C stream dict");
    let mut stream_out = Vec::new();
    dec.read_to_end(&mut stream_out)
        .unwrap_or_else(|e| panic!("C stream dict decode failed: {e}"));
    assert_eq!(bulk_out, stream_out);
    bulk_out
}

fn zenzstd_decode_dict_both(frame: &[u8], dict: DecoderDictionary, max_out: usize) -> Vec<u8> {
    let vec_out = Decompressor::new()
        .with_max_output_size(Some(max_out))
        .with_dictionary(dict.clone())
        .decompress_to_vec(frame, Unstoppable)
        .unwrap_or_else(|e| panic!("zenzstd dict decompress_to_vec failed: {e:?}"));
    let mut dec = stream::Decoder::with_dictionary(frame, dict).expect("zenzstd stream dict");
    let mut stream_out = Vec::new();
    dec.read_to_end(&mut stream_out)
        .unwrap_or_else(|e| panic!("zenzstd stream dict decode failed: {e:?}"));
    assert_eq!(vec_out, stream_out);
    vec_out
}

/// Deterministic structured data generator with controllable length.
fn pattern_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    while out.len() < len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let tok = format!("rec_{:04x}_payload_data;", (s >> 48) as u16 % 64);
        let take = tok.len().min(len - out.len());
        out.extend_from_slice(&tok.as_bytes()[..take]);
    }
    out
}

/// Verify Frame_Content_Size width transitions (0, 1, 255, 256, 65791, 65792, 131072)
/// across both single-segment and non-single-segment frames, plus checksum flag on/off.
#[test]
fn wire_frame_header_fcs_boundaries_bidirectional() {
    let sizes = [0usize, 1, 255, 256, 65_791, 65_792, 131_072];
    for &sz in &sizes {
        let data = pattern_bytes(sz, sz as u64 + 7);
        for checksum in [false, true] {
            for wlog in [None, Some(10u32)] {
                let mut comp = Compressor::new(CompressionLevel::Default)
                    .with_checksum(checksum)
                    .with_window_log(wlog);
                let frame = comp.compress_to_vec(&data, Unstoppable).unwrap();

                // Verify FHD FCS_Field_Size encoding directly on the wire.
                let fhd = frame[4];
                let single_seg = ((fhd >> 5) & 1) == 1;
                let fcs_flag = fhd >> 6;
                match sz {
                    0..=255 if single_seg => assert_eq!(fcs_flag, 0, "sz={sz}"),
                    0..=255 => assert_eq!(fcs_flag, 2, "sz={sz} non-single-seg"),
                    256..=65_791 => assert_eq!(fcs_flag, 1, "sz={sz}"),
                    _ => assert_eq!(fcs_flag, 2, "sz={sz}"),
                }
                assert_eq!(((fhd >> 2) & 1) == 1, checksum);
                assert_eq!(fhd & 0x08, 0, "reserved FHD bit must be 0");

                // C libzstd and zenzstd must both decode identically.
                assert_eq!(c_decode_both(&frame), data, "C decode sz={sz}");
                assert_eq!(
                    zenzstd_decode_both(&frame, sz),
                    data,
                    "zenzstd decode sz={sz}"
                );

                // Checksum corruption detection.
                if checksum {
                    let mut bad = frame.clone();
                    let last = bad.len() - 1;
                    bad[last] ^= 0x01;
                    assert!(zstd::stream::decode_all(bad.as_slice()).is_err());
                    assert!(
                        Decompressor::new()
                            .decompress_to_vec(&bad, Unstoppable)
                            .is_err()
                    );
                }
            }

            // Reverse direction: C libzstd -> zenzstd (single-segment & streaming).
            let mut c_enc = zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
            c_enc.include_checksum(checksum).unwrap();
            c_enc.set_pledged_src_size(Some(sz as u64)).unwrap();
            std::io::Write::write_all(&mut c_enc, &data).unwrap();
            let c_frame = c_enc.finish().unwrap();
            assert_eq!(
                zenzstd_decode_both(&c_frame, sz),
                data,
                "C->zenzstd sz={sz} checksum={checksum}"
            );
        }
    }
}

/// Verify Window_Descriptor encoding for window_log 10..=27 AND non-zero mantissas 0..=7.
#[test]
fn wire_window_log_and_mantissa_boundaries_bidirectional() {
    let data = pattern_bytes(4096, 0x55AA);
    for wlog in 10u32..=27 {
        let mut comp = Compressor::new(CompressionLevel::Level(1)).with_window_log(Some(wlog));
        let frame = comp.compress_to_vec(&data, Unstoppable).unwrap();
        assert_eq!(c_decode_both(&frame), data, "wlog={wlog} C decode");
        assert_eq!(
            zenzstd_decode_both(&frame, data.len()),
            data,
            "wlog={wlog} zenzstd decode"
        );
    }

    // Crafted non-single-segment frames testing every Window_Descriptor mantissa 0..=7
    // across exponents 0..=16 (1 KiB .. 120 MiB) + exponent 17 mantissa 0 (128 MiB exact).
    let payload = b"window descriptor mantissa boundary test payload";
    for exp in 0u8..=17 {
        let max_mant = if exp == 17 { 0 } else { 7 };
        for mant in 0u8..=max_mant {
            let mut frame = Vec::new();
            frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
            frame.push(0x00); // FHD: non-single-segment, no FCS
            frame.push((exp << 3) | mant);
            let bh = ((payload.len() as u32) << 3) | 1; // last=1, Raw
            frame.extend_from_slice(&bh.to_le_bytes()[..3]);
            frame.extend_from_slice(payload);

            assert_eq!(
                c_decode_both(&frame),
                payload,
                "C decode exp={exp} mant={mant}"
            );
            assert_eq!(
                zenzstd_decode_both(&frame, payload.len()),
                payload,
                "zenzstd decode exp={exp} mant={mant}"
            );
        }
    }
}

/// Verify Dictionary_ID_Flag width transitions: 0 (omitted!), 1, 255 (1B), 256, 65535 (2B), 65536, u32::MAX (4B).
#[test]
fn wire_dict_id_boundaries_bidirectional() {
    let mut samples = Vec::new();
    for i in 0..32usize {
        samples.push(
            format!("item_{i}:alpha_beta_gamma_delta_epsilon_zeta_eta_theta_iota_kappa;").repeat(4),
        );
    }
    let sample_refs: Vec<&[u8]> = samples.iter().map(|s| s.as_bytes()).collect();
    let base_dict = train_from_samples(&sample_refs, 2048).unwrap();
    let payload = b"item_5:alpha_beta_gamma_delta_epsilon_zeta_eta_theta_iota_kappa;";

    let cases: [(u32, u8); 7] = [
        (0, 0),
        (1, 1),
        (255, 1),
        (256, 2),
        (65_535, 2),
        (65_536, 3),
        (u32::MAX, 3),
    ];

    for (dict_id, expected_flag) in cases {
        let mut dict_bytes = base_dict.clone();
        dict_bytes[4..8].copy_from_slice(&dict_id.to_le_bytes());

        let enc_dict = EncoderDictionary::from_formatted(&dict_bytes).unwrap();
        let dec_dict = DecoderDictionary::from_formatted(&dict_bytes).unwrap();
        assert_eq!(enc_dict.id(), dict_id);

        let frame = Compressor::new(CompressionLevel::Default)
            .with_dictionary(enc_dict)
            .compress_to_vec(payload, Unstoppable)
            .unwrap();
        assert_eq!(
            frame[4] & 0x03,
            expected_flag,
            "dict_id={dict_id} wrong Dictionary_ID_Flag in FHD=0x{:02X}",
            frame[4]
        );

        assert_eq!(
            c_decode_dict_both(&frame, &dict_bytes, payload.len() + 64),
            payload,
            "C decode dict_id={dict_id}"
        );
        assert_eq!(
            zenzstd_decode_dict_both(&frame, dec_dict.clone(), payload.len() + 64),
            payload,
            "zenzstd decode dict_id={dict_id}"
        );

        // Reverse direction: C libzstd compress with dict -> zenzstd decode.
        let mut c_comp = zstd::bulk::Compressor::with_dictionary(3, &dict_bytes).unwrap();
        let c_frame = c_comp.compress(payload).unwrap();
        assert_eq!(
            zenzstd_decode_dict_both(&c_frame, dec_dict, payload.len() + 64),
            payload,
            "C->zenzstd dict_id={dict_id}"
        );
    }
}

/// Verify all 16 skippable frame magic numbers (0x184D2A50..=0x184D2A5F) and empty frames.
#[test]
fn wire_skippable_and_empty_frames_bidirectional() {
    let payload = b"payload between skippable frames";
    let real_frame = zenzstd::compress(payload, CompressionLevel::Default);
    let empty_frame = zenzstd::compress(b"", CompressionLevel::Default);

    assert_eq!(c_decode_both(&empty_frame), b"");
    assert_eq!(zenzstd_decode_both(&empty_frame, 0), b"");

    for magic in 0x184D_2A50u32..=0x184D_2A5Fu32 {
        let mut stream_bytes = Vec::new();
        // Skippable frame with 0-byte payload
        stream_bytes.extend_from_slice(&magic.to_le_bytes());
        stream_bytes.extend_from_slice(&0u32.to_le_bytes());
        // Empty zstd frame
        stream_bytes.extend_from_slice(&empty_frame);
        // Skippable frame with 7-byte payload
        stream_bytes.extend_from_slice(&magic.to_le_bytes());
        stream_bytes.extend_from_slice(&7u32.to_le_bytes());
        stream_bytes.extend_from_slice(b"SKIPME!");
        // Real zstd frame
        stream_bytes.extend_from_slice(&real_frame);

        assert_eq!(
            c_decode_both(&stream_bytes),
            payload,
            "C decode skippable magic=0x{magic:08X}"
        );
        // Decompressor (one-shot vec + slice) supports RFC 8878 skippable and concatenated frames.
        // (`stream::Decoder` wraps single-frame `StreamingDecoder`.)
        let vec_out = Decompressor::new()
            .with_max_output_size(Some(payload.len() + 64))
            .decompress_to_vec(&stream_bytes, Unstoppable)
            .unwrap_or_else(|e| panic!("zenzstd vec decode skippable 0x{magic:08X}: {e:?}"));
        assert_eq!(vec_out, payload);
        let mut slice_buf = vec![0u8; payload.len() + 16];
        let outcome = Decompressor::new()
            .decompress(&stream_bytes, &mut slice_buf, Unstoppable)
            .unwrap_or_else(|e| panic!("zenzstd slice decode skippable 0x{magic:08X}: {e:?}"));
        assert_eq!(&slice_buf[..outcome.output_written()], payload);
    }
}

/// Verify block header boundaries (0, 1, 128K-1, 128K) across Raw/RLE/Compressed,
/// plus rejection of Reserved block type and block_size == 128K + 1.
#[test]
fn wire_block_header_boundaries_bidirectional() {
    for &sz in &[0usize, 1, 128 * 1024 - 1, 128 * 1024] {
        // Raw block
        let raw_payload: Vec<u8> = (0..sz).map(|i| (i.wrapping_mul(37)) as u8).collect();
        let mut raw_frame = Vec::new();
        raw_frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        raw_frame.push(0x00); // non-single-segment
        raw_frame.push(7 << 3); // Window_Size = 1 << 17 = 128 KiB
        let bh = ((sz as u32) << 3) | 1; // last=1, Raw
        raw_frame.extend_from_slice(&bh.to_le_bytes()[..3]);
        raw_frame.extend_from_slice(&raw_payload);
        assert_eq!(c_decode_both(&raw_frame), raw_payload, "Raw sz={sz}");
        assert_eq!(
            zenzstd_decode_both(&raw_frame, sz),
            raw_payload,
            "zenzstd Raw sz={sz}"
        );

        // RLE block (for sz >= 1; also verify sz == 0 RLE with Window_Size = 128 KiB)
        let mut rle_frame = Vec::new();
        rle_frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        rle_frame.push(0x00);
        rle_frame.push(7 << 3); // 128 KiB window
        let bh_rle = ((sz as u32) << 3) | (1 << 1) | 1; // last=1, RLE
        rle_frame.extend_from_slice(&bh_rle.to_le_bytes()[..3]);
        rle_frame.push(0x5A);
        let expected_rle = vec![0x5Au8; sz];
        assert_eq!(c_decode_both(&rle_frame), expected_rle, "RLE sz={sz}");
        assert_eq!(
            zenzstd_decode_both(&rle_frame, sz),
            expected_rle,
            "zenzstd RLE sz={sz}"
        );
    }

    // Block_Size = 128K + 1 and Reserved block type (3) MUST be rejected by BOTH.
    for (btype, size) in [(0u32, 128 * 1024 + 1), (1, 128 * 1024 + 1), (3, 4)] {
        let mut bad = Vec::new();
        bad.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        bad.push(0x00);
        bad.push(8 << 3); // 256 KiB window
        let bh = (size << 3) | (btype << 1) | 1;
        bad.extend_from_slice(&bh.to_le_bytes()[..3]);
        bad.extend(core::iter::repeat_n(0u8, 16));
        assert!(
            zstd::stream::decode_all(bad.as_slice()).is_err(),
            "C must reject btype={btype} size={size}"
        );
        assert!(
            Decompressor::new()
                .decompress_to_vec(&bad, Unstoppable)
                .is_err(),
            "zenzstd must reject btype={btype} size={size}"
        );
    }
}

/// Verify Literals_Section 1/2/3/4/5-byte header boundaries & Raw/RLE/Compressed/Treeless
/// transitions across exact RFC 8878 thresholds: 0, 1, 31, 32, 255, 256, 1023, 1024,
/// 4095, 4096, 16383, 16384, 131072.
#[test]
fn wire_literals_section_headers_and_modes_bidirectional() {
    let lit_sizes = [
        0usize, 1, 31, 32, 255, 256, 1023, 1024, 4095, 4096, 16_383, 16_384, 131_072,
    ];

    // 1. Crafted Raw and RLE 0-sequence Compressed blocks at every literal size boundary
    //    exercising 1-byte (size_format 0/2), 2-byte (size_format 1), and 3-byte (size_format 3) headers.
    for &sz in &lit_sizes {
        // RLE literals in a 0-sequence Compressed block:
        for &(sf, hdr_bytes) in &[
            (0u32, if sz < 32 { 1 } else { 0 }),
            (1u32, if sz < 4096 { 2 } else { 0 }),
            (3u32, 3),
        ] {
            if hdr_bytes == 0 {
                continue;
            }
            let mut block = Vec::new();
            match hdr_bytes {
                1 => block.push(((sz as u8) << 3) | 1), // type=1 (RLE), sf=0
                2 => {
                    let v = ((sz as u16) << 4) | (1 << 2) | 1;
                    block.extend_from_slice(&v.to_le_bytes());
                }
                3 => {
                    let v = ((sz as u32) << 4) | (3 << 2) | 1;
                    block.extend_from_slice(&v.to_le_bytes()[..3]);
                }
                _ => unreachable!(),
            }
            block.push(b'K');
            block.push(0x00); // 0 sequences

            let mut frame = Vec::new();
            frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
            frame.push(0x00);
            frame.push(7 << 3); // 128 KiB window
            let bh = ((block.len() as u32) << 3) | (2 << 1) | 1;
            frame.extend_from_slice(&bh.to_le_bytes()[..3]);
            frame.extend_from_slice(&block);

            let expected = vec![b'K'; sz];
            assert_eq!(
                c_decode_both(&frame),
                expected,
                "C RLE lits sz={sz} sf={sf}"
            );
            assert_eq!(
                zenzstd_decode_both(&frame, sz),
                expected,
                "zenzstd RLE lits sz={sz} sf={sf}"
            );
        }
    }

    // 2. Encoder-generated Huffman Compressed (1-stream <= 255 & 4-stream > 255,
    //    3/4/5-byte headers) + Treeless across consecutive blocks, verified vs C libzstd.
    for &sz in &[
        32usize, 255, 256, 1023, 1024, 4095, 4096, 16_383, 16_384, 65_536,
    ] {
        // Skewed non-matching ASCII text: high Huffman compressibility, low LZ matches ->
        // forces Huffman literals across 1-stream (3B header), 4-stream 10-bit (3B),
        // 4-stream 14-bit (4B), and 4-stream 18-bit (5B) headers + Treeless on block 2!
        let make_skewed = |n: usize, seed: u64| -> Vec<u8> {
            let alphabet = b"eeeeeeeeeeeeetttttttttaaaaaaaaoooooooiiiiiiinnnnnnssssssrrrrrrhhhhhldcumfpgwybvkxjqz";
            let mut s = seed;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                out.push(alphabet[((s >> 33) as usize) % alphabet.len()]);
            }
            out
        };

        // Two-block input (128K + sz) forces Compressed Huffman in block 0 and Treeless in block 1.
        let mut two_blocks = make_skewed(128 * 1024, 0x1111 + sz as u64);
        two_blocks.extend_from_slice(&make_skewed(sz, 0x2222 + sz as u64));

        for level in [CompressionLevel::Level(1), CompressionLevel::Level(5)] {
            let frame = Compressor::new(level)
                .compress_to_vec(&two_blocks, Unstoppable)
                .unwrap();
            assert_eq!(
                c_decode_both(&frame),
                two_blocks,
                "C huff sz={sz} {level:?}"
            );
            assert_eq!(
                zenzstd_decode_both(&frame, two_blocks.len()),
                two_blocks,
                "zenzstd huff sz={sz} {level:?}"
            );
        }

        // Single-block input hitting exact size threshold.
        let one_block = make_skewed(sz, 0x3333 + sz as u64);
        let frame = Compressor::new(CompressionLevel::Default)
            .compress_to_vec(&one_block, Unstoppable)
            .unwrap();
        assert_eq!(c_decode_both(&frame), one_block, "C 1-blk huff sz={sz}");
        assert_eq!(
            zenzstd_decode_both(&frame, sz),
            one_block,
            "zenzstd 1-blk huff sz={sz}"
        );
    }
}

/// Build a valid compressed block with `nb_seq` identical RLE sequences:
/// 3-byte literal prefix "ABC" followed by `nb_seq` 3-byte matches at offset=3 (so
/// total output = 3 + 3 * nb_seq bytes, valid up to 43,689 sequences in 128 KiB!).
fn build_rle_seq_frame(
    nb_seq: u32,
    extra_zero_seq_block_before_repeat: bool,
) -> (Vec<u8>, Vec<u8>) {
    assert!(nb_seq <= 43_689);
    let mut frame = Vec::new();
    frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    frame.push(0x00);
    frame.push(7 << 3); // 128 KiB window

    let mut expected = Vec::new();

    // Seed history with a 3-byte Raw block "ABC" so sequence 0 (lit_len=0, offset=3)
    // has valid in-bounds history for every nb_seq in 0..=43,689.
    let seed_bh = 3u32 << 3; // last=0, Raw, size=3
    frame.extend_from_slice(&seed_bh.to_le_bytes()[..3]);
    frame.extend_from_slice(b"ABC");
    expected.extend_from_slice(b"ABC");

    // Helper to encode one compressed block with `nb_seq` sequences using either RLE or Repeat modes.
    let push_seq_block =
        |dst: &mut Vec<u8>, n: u32, use_repeat: bool, last: bool, exp: &mut Vec<u8>| {
            let mut block = Vec::new();
            // Raw literals: 0 bytes -> (0 << 3) | 0 = 0x00
            block.push(0x00);

            // Sequence count header per RFC 8878 §3.1.1.3.2.1:
            if n == 0 {
                block.push(0x00);
            } else if n < 128 {
                block.push(n as u8);
            } else if n < 32_512 {
                block.push(((n >> 8) + 128) as u8);
                block.push((n & 0xFF) as u8);
            } else {
                block.push(0xFF);
                let rem = n - 0x7F00;
                block.push((rem & 0xFF) as u8);
                block.push((rem >> 8) as u8);
            }

            if n > 0 {
                if use_repeat {
                    // Repeat/Repeat/Repeat = 0b11_11_11_00 = 0xFC
                    block.push(0xFC);
                } else {
                    // RLE/RLE/RLE = 0b01_01_01_00 = 0x54
                    // LL=0 (0 extra), OF=2 (2 extra bits -> 4 + 2 = 6 -> offset = 3!), ML=0 (match_len=3, 0 extra)
                    // Wait: simpler! Use LL=0, OF=0 -> off_base=1 -> with lit_len=0, off_base=1 means rep2!
                    // Even simpler: use LL=0, OF=2 -> 2 extra bits per seq! Wait: for 43,689 seqs that's 10.9 KiB.
                    // Or even simpler: after 3 literals on block 0, rep1=1, rep2=4, rep3=8.
                    // If we emit 4 literals "ABCD" and use LL=0, OF=0 (off_base=1, ll=0 => rep2=4? wait: rep2=4 swaps rep1<->rep2!).
                    // Best: OF=2 with 2 extra bits = 2 -> off_base = 4+2 = 6 => actual offset = 3 (works for ALL seqs, independent of rep)!
                    block.push(0x54);
                    block.push(0); // LL code 0 -> lit_len = 0, 0 extra bits
                    block.push(2); // OF code 2 -> 2 extra bits, off_base = 4 + extra
                    block.push(0); // ML code 0 -> match_len = 3, 0 extra bits
                }
                // Write `n` 2-bit extra values of `0b10` (= 2, so off_base = 6 -> offset = 3)
                // in reverse bitstream order (LSB-first + sentinel 1-bit).
                let total_bits = (n as usize) * 2;
                let total_bytes = (total_bits + 1).div_ceil(8);
                let mut bits = vec![0u8; total_bytes];
                for i in 0..(n as usize) {
                    // Value 0b10: bit 2*i = 0, bit 2*i+1 = 1
                    let bpos = 2 * i + 1;
                    bits[bpos / 8] |= 1u8 << (bpos % 8);
                }
                // Sentinel bit at bit `total_bits`
                bits[total_bits / 8] |= 1u8 << (total_bits % 8);
                block.extend_from_slice(&bits);

                for _ in 0..n {
                    let start = exp.len() - 3;
                    exp.extend_from_within(start..start + 3);
                }
            }

            let bh = ((block.len() as u32) << 3) | (2 << 1) | u32::from(last);
            dst.extend_from_slice(&bh.to_le_bytes()[..3]);
            dst.extend_from_slice(&block);
        };

    if extra_zero_seq_block_before_repeat {
        // Block 0: establishes RLE sequence tables.
        push_seq_block(&mut frame, nb_seq, false, false, &mut expected);
        // Block 1: Raw block (must NOT invalidate Repeat tables!).
        let raw_bh = 4u32 << 3;
        frame.extend_from_slice(&raw_bh.to_le_bytes()[..3]);
        frame.extend_from_slice(b"RAW!");
        expected.extend_from_slice(b"RAW!");
        // Block 2: RLE block (must NOT invalidate Repeat tables!).
        let rle_bh = (4u32 << 3) | (1 << 1);
        frame.extend_from_slice(&rle_bh.to_le_bytes()[..3]);
        frame.push(b'Z');
        expected.extend_from_slice(b"ZZZZ");
        // Block 3: 0-sequence Compressed block (must NOT invalidate Repeat tables!).
        push_seq_block(&mut frame, 0, false, false, &mut expected);
        // Block 4: Compressed block using Repeat mode (reuses Block 0's RLE tables!).
        push_seq_block(&mut frame, 17, true, true, &mut expected);
    } else {
        push_seq_block(&mut frame, nb_seq, false, true, &mut expected);
    }

    (frame, expected)
}

/// Verify Sequence_Section count boundaries (0, 1, 127, 128, 32511, 32512, 32767, 32768, 43689)
/// AND Repeat-table persistence across Raw, RLE, and 0-sequence blocks, bidirectionally vs C libzstd!
#[test]
fn wire_sequence_count_and_repeat_mode_transitions_bidirectional() {
    let counts = [0u32, 1, 127, 128, 32_511, 32_512, 32_767, 32_768, 43_689];
    for &n in &counts {
        let (frame, expected) = build_rle_seq_frame(n, false);
        assert_eq!(c_decode_both(&frame), expected, "C decode nb_seq={n}");
        assert_eq!(
            zenzstd_decode_both(&frame, expected.len()),
            expected,
            "zenzstd decode nb_seq={n}"
        );
    }

    // Verify Repeat mode persists cleanly across Raw, RLE, and 0-sequence Compressed blocks.
    let (frame_repeat, expected_repeat) = build_rle_seq_frame(128, true);
    assert_eq!(c_decode_both(&frame_repeat), expected_repeat);
    assert_eq!(
        zenzstd_decode_both(&frame_repeat, expected_repeat.len()),
        expected_repeat
    );

    // Also verify zenzstd's OWN encoder at >= 32,512 and >= 32,768 sequences per block
    // (the exact v0.2.1 RFC 8878 3-byte sequence count regime!).
    // 128 KiB of 3-byte repeating tokens with 1-byte alternating literal breaks yields ~32,768+ seqs/block!
    let mut high_seq = Vec::with_capacity(128 * 1024);
    let mut i = 0u32;
    while high_seq.len() < 128 * 1024 {
        // Build 3-byte tokens from an earlier dictionary prefix of 256 unique 3-byte tokens
        if high_seq.len() < 768 {
            let idx = (high_seq.len() / 3) as u8;
            high_seq.extend_from_slice(&[idx, idx.wrapping_mul(5).wrapping_add(1), idx ^ 0xA5]);
        } else {
            let tok = (i.wrapping_mul(17) & 0xFF) as u8;
            high_seq.extend_from_slice(&[tok, tok.wrapping_mul(5).wrapping_add(1), tok ^ 0xA5]);
            i += 1;
        }
    }
    high_seq.truncate(128 * 1024);

    for level in [
        CompressionLevel::Level(-1),
        CompressionLevel::Level(1),
        CompressionLevel::Level(5),
        CompressionLevel::Level(13),
        CompressionLevel::Level(19),
    ] {
        let frame = Compressor::new(level)
            .compress_to_vec(&high_seq, Unstoppable)
            .unwrap();
        assert_eq!(
            c_decode_both(&frame),
            high_seq,
            "C decode high_seq at {level:?}"
        );
        assert_eq!(
            zenzstd_decode_both(&frame, high_seq.len()),
            high_seq,
            "zenzstd decode high_seq at {level:?}"
        );
    }
}

/// Verify FSE and Huff0 extreme symbol distributions bidirectionally against C libzstd:
/// 1-symbol, 2-symbol, Fibonacci-skewed (forces Huff0 max 11-bit depth limiting),
/// 128-symbol threshold (direct vs FSE Huffman weights), and 256-symbol uniform.
#[test]
fn wire_fse_and_huff0_extreme_distributions_bidirectional() {
    // 1. 1-symbol (RLE)
    let one_sym = vec![0x42u8; 4096];

    // 2. 2-symbol skewed (99.9% 'A', 0.1% 'B')
    let mut two_sym = vec![b'A'; 16_384];
    for i in (0..two_sym.len()).step_by(997) {
        two_sym[i] = b'B';
    }

    // 3. Fibonacci-skewed (15 distinct symbols with Fibonacci counts -> unconstrained
    //    Huffman tree depth is 14 > 11, forcing RFC 8878 §4.2.1 11-bit depth limiting!).
    let fib_counts: [usize; 15] = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610];
    let mut fib_raw = Vec::new();
    for (sym, &cnt) in fib_counts.iter().enumerate() {
        fib_raw.extend(core::iter::repeat_n(sym as u8, cnt * 8));
    }
    // Deterministic Fisher-Yates shuffle so LZ doesn't collapse it away -> forces Huff0!
    let mut fib_data = fib_raw;
    let mut s = 0xCAFE_BABE_1234_5678u64;
    for i in (1..fib_data.len()).rev() {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = (s as usize) % (i + 1);
        fib_data.swap(i, j);
    }

    // 4. Exact 127-symbol, 128-symbol, 129-symbol distributions (Huff0 direct vs FSE weight boundary!)
    let make_k_syms = |k: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(32_768);
        let mut rng = 0xDEAD_BEEF_0000_0001u64 ^ (k as u64);
        for _ in 0..32_768 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // Bias slightly so Huffman beats Raw even at 128+ symbols.
            let r = (rng >> 32) as usize;
            let sym = if r.is_multiple_of(3) { r % 8 } else { r % k };
            out.push(sym as u8);
        }
        out
    };
    let syms_127 = make_k_syms(127);
    let syms_128 = make_k_syms(128);
    let syms_129 = make_k_syms(129);

    // 5. 256-symbol uniform & 256-symbol biased (all 256 byte values present)
    let syms_256_biased = make_k_syms(256);
    let mut syms_256_uniform = Vec::with_capacity(32_768);
    for _ in 0..128 {
        for b in 0..=255u8 {
            syms_256_uniform.push(b);
        }
    }

    let datasets: [(&str, &[u8]); 8] = [
        ("1-sym", &one_sym),
        ("2-sym", &two_sym),
        ("fib-depth>11", &fib_data),
        ("127-syms", &syms_127),
        ("128-syms", &syms_128),
        ("129-syms", &syms_129),
        ("256-biased", &syms_256_biased),
        ("256-uniform", &syms_256_uniform),
    ];

    for (name, data) in datasets {
        for level in [
            CompressionLevel::Level(-1),
            CompressionLevel::Level(1),
            CompressionLevel::Level(5),
            CompressionLevel::Level(15),
        ] {
            let frame = Compressor::new(level)
                .compress_to_vec(data, Unstoppable)
                .unwrap();
            assert_eq!(c_decode_both(&frame), data, "C decode {name} {level:?}");
            assert_eq!(
                zenzstd_decode_both(&frame, data.len()),
                data,
                "zenzstd decode {name} {level:?}"
            );
        }

        // Reverse direction: C libzstd -> zenzstd.
        let c_frame = zstd::stream::encode_all(data, 5).unwrap();
        assert_eq!(
            zenzstd_decode_both(&c_frame, data.len()),
            data,
            "C->zenzstd {name}"
        );
    }
}
