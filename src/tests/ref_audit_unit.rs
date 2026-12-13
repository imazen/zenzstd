#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::blocks::sequence_section::SequencesHeader;
    use crate::encoding::frame_header::FrameHeader;
    use crate::encoding::match_state::{RepCodes, try_repcodes};
    use crate::encoding::zstd_lazy::BinaryTree;

    /// BUG-1a repro: `DUBT_UNSORTED_MARK == 1` collides with real buffer position `1`.
    /// When a sorted BST node's `larger` child is real position `1`, a subsequent
    /// `sort_unsorted_chain` misidentifies that already-sorted node as UNSORTED
    /// (`tree[larger_idx] == DUBT_UNSORTED_MARK`) and re-inserts it via
    /// `insert_dubt1`, wiping out its `larger = 1` child and corrupting the BST!
    #[test]
    fn repro_bug1a_dubt_unsorted_mark_collides_with_pos1() {
        // bt_size = 64 (chain_log = 7 => bt_log = 6, bt_mask = 63).
        let mut bt = BinaryTree::new(10, 7);
        let mut buf = vec![b'.'; 96];
        // Non-overlapping 10-byte patterns sharing 4-byte hash "AAAA":
        // pos 1 : "AAAAAAAAD0" (stored as tree[12].larger = 1!)
        // pos 12: "AAAAAAAAB0" (tree[12].larger = 1)
        // pos 24: "AAAAAAAAA0" (inserted unsorted via update_tree, pointing to 12)
        // pos 36: "AAAAAAAAD0" (exact 10-byte match at pos 1, dist = 35, off_base = 38)
        buf[1..11].copy_from_slice(b"AAAAAAAAD0");
        buf[12..22].copy_from_slice(b"AAAAAAAAB0");
        buf[24..34].copy_from_slice(b"AAAAAAAAA0");
        buf[36..46].copy_from_slice(b"AAAAAAAAD0");
        // Put distinct terminator bytes after each 10-byte string so match lengths are exact.
        buf[11] = b'!';
        buf[22] = b'@';
        buf[34] = b'#';
        buf[46] = b'$';

        let _ = bt.insert_and_find(&buf, 1, 4, 32, 0);
        let _ = bt.insert_and_find(&buf, 12, 4, 32, 0);
        bt.next_to_update = 24;
        bt.update_tree(&buf, 25, 4);

        let m = bt
            .insert_and_find(&buf, 36, 4, 32, 0)
            .expect("must find match");
        assert_eq!(
            (m.match_len, m.off_base),
            (10, 35 + 3),
            "BUG-1a: DUBT_UNSORTED_MARK==1 collision lost the 10-byte match at pos 1 (got len={}, off_base={})",
            m.match_len,
            m.off_base
        );
    }

    /// BUG-1b repro: in `BinaryTree::insert_dubt1`, when `candidate <= bt_low` on
    /// iteration >= 2, `smaller_slot = larger_idx` (or `larger_slot = smaller_idx`)
    /// aliases `curr`'s ALREADY-POPULATED root child slot and then zeroes it at
    /// function exit (`self.tree[smaller_slot] = 0; self.tree[larger_slot] = 0;`),
    /// silently clobbering `curr`'s live subtree!
    #[test]
    fn repro_bug1b_insert_dubt1_dummy_alias_clobbers_live_child() {
        let mut bt = BinaryTree::new(10, 6); // bt_size = 32, bt_mask = 31
        let mut buf = vec![b'.'; 128];
        // curr = 51 => bt_low = 51 - 31 = 20!
        // pos 20 (= bt_low): "AAAAAAAAB0" (smaller than curr=51)
        // pos 35           : "AAAAAAAAD0" (larger than curr=51; 35.smaller = 20)
        // pos 51 (unsorted): "AAAAAAAAC0" (51 - 35 = 16 <= 31, 51 - 20 = 31 == bt_mask!)
        // pos 62 (query)   : "AAAAAAAAD0" (10-byte match ONLY if 51.larger == 35 survived!)
        buf[20..30].copy_from_slice(b"AAAAAAAAB0");
        buf[35..45].copy_from_slice(b"AAAAAAAAD0");
        buf[51..61].copy_from_slice(b"AAAAAAAAC0");
        buf[62..72].copy_from_slice(b"AAAAAAAAD0");
        buf[30] = b'!';
        buf[45] = b'@';
        buf[61] = b'#';
        buf[72] = b'$';

        let _ = bt.insert_and_find(&buf, 20, 4, 32, 0);
        let _ = bt.insert_and_find(&buf, 35, 4, 32, 0);
        bt.next_to_update = 51;
        bt.update_tree(&buf, 52, 4);

        let m = bt
            .insert_and_find(&buf, 62, 4, 32, 0)
            .expect("must find match");
        assert_eq!(
            (m.match_len, m.off_base),
            (10, (62 - 35) as u32 + 3),
            "BUG-1b: insert_dubt1 clobbered tree[51].larger (pos 35), losing 10-byte match (got len={}, off_base={})",
            m.match_len,
            m.off_base
        );
    }

    /// BUG-9 unit repro: `DecodeBuffer::repeat_from_dict` fails to increment
    /// `total_output_counter` when a match is satisfied purely from `dict_content`,
    /// allowing illegal dictionary references after `> window_size` bytes have been decoded!
    #[test]
    fn repro_bug9_decode_buffer_pure_dict_match_updates_total_output_counter() {
        let mut db = crate::decoding::decode_buffer::DecodeBuffer::new(1024);
        db.dict_content = vec![b'D'; 2048];
        // Pure dict match of 1024 bytes: offset=1024, match_length=1024.
        db.repeat(1024, 1024).unwrap();
        assert_eq!(db.len(), 1024);
        assert_eq!(
            db.total_output_counter, 1024,
            "BUG-9: pure-dict match did not advance total_output_counter!"
        );
    }

    /// BUG-2 repro: `try_repcodes` must NOT return a repcode match whose offset
    /// exceeds `window_size`, even when `pos >= offset` in the caller's history buffer.
    #[test]
    fn repro_bug2_try_repcodes_respects_window_size() {
        let mut src = vec![0u8; 3000];
        src[0..16].copy_from_slice(b"MATCH_EXACT_16B!");
        src[2000..2016].copy_from_slice(b"MATCH_EXACT_16B!");
        let rep = RepCodes { rep: [2000, 4, 8] };
        let window_size = 1024usize;
        // With `window_size = 1024`, offset 2000 MUST NOT be emitted.
        let m = try_repcodes(&src, 2000, &rep, 4, 5, window_size);
        if let Some(cand) = m {
            let resolved = rep.get_offset((cand.off_base - 1) as usize, 5) as usize;
            assert!(
                resolved <= window_size,
                "try_repcodes emitted offset {resolved} > window_size {window_size}"
            );
        }
    }

    /// BUG-3 repro: `FrameHeader::serialize` with `dictionary_id: Some(0)` must
    /// NOT emit `Dictionary_ID_Flag = 1` with a 0x00 byte; RFC 8878 §3.1.1.1.1.6
    /// & C libzstd `zstd_compress.c:4724` treat `dictID == 0` as no dictionary ID
    /// (`Dictionary_ID_Flag = 0`, 0 bytes).
    #[test]
    fn repro_bug3_frame_header_zero_dict_id_emits_flag_zero() {
        let header = FrameHeader {
            frame_content_size: Some(10),
            single_segment: true,
            content_checksum: false,
            dictionary_id: Some(0),
            window_size: None,
        };
        let mut out = Vec::new();
        header.serialize(&mut out);
        // Byte 4 is Frame_Header_Descriptor; bits 0..2 are Dictionary_ID_Flag.
        assert_eq!(
            out[4] & 0x03,
            0,
            "dict_id == Some(0) must encode Dictionary_ID_Flag = 0, got header {out:02X?}"
        );
        // 4-byte magic + 1-byte descriptor + 1-byte FCS = 6 bytes (no dict_id byte).
        assert_eq!(out.len(), 6, "unexpected header length {out:02X?}");
    }

    /// BUG-8 repro: `SequencesHeader::parse_from_header` must reset `self.modes`
    /// to `None` when parsing a 0-sequence header (both `[0x00]` and `[0x80, 0x00]`).
    #[test]
    fn repro_bug8_sequences_header_clears_stale_modes_on_zero_sequences() {
        let mut hdr = SequencesHeader::new();
        // First parse a non-zero header so `hdr.modes` becomes `Some(...)`.
        hdr.parse_from_header(&[1, 0x00]).unwrap();
        assert!(hdr.modes.is_some());

        // Now parse a 1-byte zero-sequence header.
        hdr.parse_from_header(&[0x00]).unwrap();
        assert_eq!(hdr.num_sequences, 0);
        assert!(hdr.modes.is_none(), "stale modes left after [0x00]");

        // Now parse a non-zero header again, then a 2-byte zero-sequence header `[0x80, 0x00]`.
        hdr.parse_from_header(&[1, 0x00]).unwrap();
        assert!(hdr.modes.is_some());
        hdr.parse_from_header(&[0x80, 0x00]).unwrap();
        assert_eq!(hdr.num_sequences, 0);
        assert!(hdr.modes.is_none(), "stale modes left after [0x80, 0x00]");
    }

    // -----------------------------------------------------------------------
    // Exhaustive internal wire-format boundary unit tests (zero-binary)
    // -----------------------------------------------------------------------

    #[test]
    fn wire_frame_header_fcs_all_width_boundaries() {
        use crate::decoding::frame::{read_frame_header, read_frame_header_slice};

        let fcs_values: [u64; 9] = [
            0,
            1,
            255,
            256,
            65_791,
            65_792,
            u32::MAX as u64,
            (u32::MAX as u64) + 1,
            u64::MAX,
        ];
        for single_segment in [false, true] {
            for &fcs in &fcs_values {
                let hdr = FrameHeader {
                    frame_content_size: Some(fcs),
                    single_segment,
                    content_checksum: false,
                    dictionary_id: None,
                    window_size: if single_segment { None } else { Some(1 << 17) },
                };
                let mut bytes = Vec::new();
                hdr.serialize(&mut bytes);

                let (parsed_r, len_r) = read_frame_header(bytes.as_slice()).unwrap();
                let mut slice = bytes.as_slice();
                let (parsed_s, len_s) = read_frame_header_slice(&mut slice).unwrap();
                assert!(slice.is_empty());
                assert_eq!(len_r as usize, bytes.len());
                assert_eq!(len_s as usize, bytes.len());
                assert_eq!(parsed_r.frame_content_size(), fcs);
                assert_eq!(parsed_s.frame_content_size(), fcs);
                assert_eq!(parsed_r.descriptor.single_segment_flag(), single_segment);
            }
        }
        // Omitted FCS (non-single-segment)
        let hdr = FrameHeader {
            frame_content_size: None,
            single_segment: false,
            content_checksum: true,
            dictionary_id: None,
            window_size: Some(1 << 15),
        };
        let mut bytes = Vec::new();
        hdr.serialize(&mut bytes);
        let (parsed, len) = read_frame_header(bytes.as_slice()).unwrap();
        assert_eq!(len as usize, bytes.len());
        assert_eq!(parsed.declared_content_size(), None);
        assert_eq!(parsed.window_size().unwrap(), 1 << 15);
    }

    #[test]
    fn wire_frame_header_dict_id_and_window_clamp_boundaries() {
        use crate::decoding::frame::{read_frame_header, read_frame_header_slice};

        let dict_cases: [(Option<u64>, u8, Option<u32>); 8] = [
            (None, 0, None),
            (Some(0), 0, None),
            (Some(1), 1, Some(1)),
            (Some(255), 1, Some(255)),
            (Some(256), 2, Some(256)),
            (Some(65_535), 2, Some(65_535)),
            (Some(65_536), 3, Some(65_536)),
            (Some(u32::MAX as u64), 3, Some(u32::MAX)),
        ];
        for (dict_id, expected_flag, expected_parsed) in dict_cases {
            let hdr = FrameHeader {
                frame_content_size: Some(42),
                single_segment: true,
                content_checksum: false,
                dictionary_id: dict_id,
                window_size: None,
            };
            let mut bytes = Vec::new();
            hdr.serialize(&mut bytes);
            assert_eq!(bytes[4] & 0x03, expected_flag, "dict_id={dict_id:?}");
            let (parsed_r, _) = read_frame_header(bytes.as_slice()).unwrap();
            let mut sl = bytes.as_slice();
            let (parsed_s, _) = read_frame_header_slice(&mut sl).unwrap();
            assert_eq!(parsed_r.dictionary_id(), expected_parsed);
            assert_eq!(parsed_s.dictionary_id(), expected_parsed);
        }

        // Window_Descriptor exponent clamping on extreme window_size (must not wrap u8!)
        let huge = FrameHeader {
            frame_content_size: None,
            single_segment: false,
            content_checksum: false,
            dictionary_id: None,
            window_size: Some(u64::MAX),
        };
        let mut bytes = Vec::new();
        huge.serialize(&mut bytes);
        assert_eq!(bytes[5], 31u8 << 3);
    }

    #[test]
    fn wire_block_header_and_sequence_count_boundaries() {
        use crate::blocks::block::BlockType;
        use crate::encoding::block_header::BlockHeader;

        for &sz in &[0u32, 1, 128 * 1024 - 1, 128 * 1024] {
            for btype in [BlockType::Raw, BlockType::RLE, BlockType::Compressed] {
                for last_block in [false, true] {
                    let bh = BlockHeader {
                        last_block,
                        block_type: btype,
                        block_size: sz,
                    };
                    let mut buf = Vec::new();
                    bh.serialize(&mut buf);
                    assert_eq!(buf.len(), 3);
                    let mut bd = crate::decoding::block_decoder::new();
                    let (parsed, n) = bd.read_block_header(buf.as_slice()).unwrap();
                    assert_eq!(n, 3);
                    assert_eq!(parsed.last_block, last_block);
                    assert_eq!(parsed.block_type, btype);
                    match btype {
                        BlockType::Raw => {
                            assert_eq!(parsed.content_size, sz);
                            assert_eq!(parsed.decompressed_size, sz);
                        }
                        BlockType::RLE => {
                            assert_eq!(parsed.content_size, 1);
                            assert_eq!(parsed.decompressed_size, sz);
                        }
                        BlockType::Compressed => {
                            assert_eq!(parsed.content_size, sz);
                            assert_eq!(parsed.decompressed_size, 0);
                        }
                        BlockType::Reserved => unreachable!(),
                    }
                }
            }
        }

        // Sequence count header boundaries up to max 3-byte representable 0x7F00 + 0xFFFF = 98,047.
        let seq_counts: [(u32, u8); 10] = [
            (0, 1),
            (1, 2),
            (127, 2),
            (128, 3),
            (32_511, 3),
            (32_512, 4),
            (32_767, 4),
            (32_768, 4),
            (43_690, 4),
            (98_047, 4),
        ];
        for (n, expected_hdr_len) in seq_counts {
            let mut raw = Vec::new();
            if n == 0 {
                raw.push(0);
            } else if n < 128 {
                raw.push(n as u8);
                raw.push(0x00);
            } else if n < 0x7F00 {
                raw.push(((n >> 8) + 128) as u8);
                raw.push((n & 0xFF) as u8);
                raw.push(0x00);
            } else {
                raw.push(0xFF);
                let rem = n - 0x7F00;
                raw.push((rem & 0xFF) as u8);
                raw.push((rem >> 8) as u8);
                raw.push(0x00);
            }
            let mut sh = SequencesHeader::new();
            let used = sh.parse_from_header(&raw).unwrap();
            assert_eq!(used, expected_hdr_len, "n={n}");
            assert_eq!(sh.num_sequences, n);
            assert_eq!(sh.modes.is_some(), n > 0);
        }
    }

    #[test]
    fn wire_ll_ml_of_code_exact_boundaries() {
        use crate::encoding::blocks::count_sequence_codes;
        use crate::encoding::zstd_match::SequenceOut;

        // Every RFC 8878 §3.1.1.3.2.1.2 LL_CODE boundary (codes 0..=35):
        let ll_boundaries: [(u32, usize); 21] = [
            (0, 0),
            (15, 15),
            (16, 16),
            (17, 16),
            (18, 17),
            (20, 18),
            (24, 20),
            (28, 21),
            (32, 22),
            (40, 23),
            (48, 24),
            (63, 24),
            (64, 25),
            (127, 25),
            (128, 26),
            (256, 27),
            (1024, 29),
            (4096, 31),
            (16_384, 33),
            (65_536, 35),
            (131_069, 35),
        ];
        for (ll, expected_code) in ll_boundaries {
            let seq = [SequenceOut {
                off_base: 4,
                lit_len: ll,
                match_len: 3,
            }];
            let (ll_counts, ll_max, _, _, _, _) = count_sequence_codes(&seq);
            assert_eq!(ll_max, expected_code, "lit_len={ll}");
            assert_eq!(ll_counts[expected_code], 1);
        }

        // Every RFC 8878 ML_CODE boundary (codes 0..=52):
        let ml_boundaries: [(u32, usize); 18] = [
            (3, 0),
            (34, 31),
            (35, 32),
            (36, 32),
            (37, 33),
            (43, 36),
            (47, 37),
            (51, 38),
            (67, 40),
            (99, 42),
            (130, 42),
            (131, 43),
            (259, 44),
            (515, 45),
            (4099, 48),
            (16_387, 50),
            (65_539, 52),
            (131_072, 52),
        ];
        for (ml, expected_code) in ml_boundaries {
            let seq = [SequenceOut {
                off_base: 4,
                lit_len: 0,
                match_len: ml,
            }];
            let (_, _, ml_counts, ml_max, _, _) = count_sequence_codes(&seq);
            assert_eq!(ml_max, expected_code, "match_len={ml}");
            assert_eq!(ml_counts[expected_code], 1);
        }

        // OF_CODE boundaries (off_base = 1..=(1<<27)+3 -> codes 0..=27):
        for code in 0u32..=27 {
            let lo = 1u32 << code;
            let hi = if code == 27 {
                (1u32 << 27) + 3
            } else {
                (1u32 << (code + 1)) - 1
            };
            for ob in [lo, hi] {
                let seq = [SequenceOut {
                    off_base: ob,
                    lit_len: 0,
                    match_len: 3,
                }];
                let (_, _, _, _, of_counts, of_max) = count_sequence_codes(&seq);
                assert_eq!(of_max, code as usize, "off_base={ob}");
                assert_eq!(of_counts[code as usize], 1);
            }
        }
    }

    #[test]
    fn defensive_bit_writer_64bit_and_huff0_small_4x() {
        use crate::bit_io::BitWriter;
        use crate::fse::fse_encoder::FSETable;
        use crate::huff0::huff0_encoder::{HuffmanEncoder, HuffmanTable};

        // BitWriter: write full 64 bits when partial is empty AND when partial is non-empty.
        for pre_bits in [0usize, 1, 7, 33, 63] {
            let mut bw = BitWriter::new();
            if pre_bits > 0 {
                bw.write_bits_64((1u64 << pre_bits) - 1, pre_bits);
            }
            bw.write_bits_64(0x0123_4567_89AB_CDEF, 64);
            let pad = (8 - ((pre_bits + 64) % 8)) % 8;
            if pad > 0 {
                bw.write_bits_64(0, pad);
            }
            let out = bw.dump();
            assert_eq!(out.len(), (pre_bits + 64 + pad) / 8);
        }

        // HuffmanEncoder::try_encode4x_with_scratch: lengths 0..=9 must return false without panicking!
        let sample = b"aaaaaabbbbccde";
        let table = HuffmanTable::build_from_data(sample);
        let mut scratch = Vec::new();
        let mut fse_scratch = FSETable::empty();
        for len in 0usize..=9 {
            let mut bw = BitWriter::new();
            let mut enc = HuffmanEncoder::new(&table, &mut bw);
            let ok =
                enc.try_encode4x_with_scratch(&sample[..len], true, &mut scratch, &mut fse_scratch);
            assert!(!ok, "4x Huffman must reject len={len} (< 10)");
        }
    }
}
