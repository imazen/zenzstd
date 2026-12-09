//! Integration, bidirectional C `libzstd` interop, and compression ratio tests
//! for the pure-Rust RFC 8878 dictionary trainer (`zenzstd::dict`).

use std::io::{Read, Write};

use zenzstd::dict::{
    DecoderDictionary, DictTrainConfig, DictTrainError, EncoderDictionary, MIN_DICT_SIZE,
    train_from_samples, train_from_samples_with_config,
};
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable, stream};

fn compress_to_vec_with_dict(
    data: &[u8],
    level: CompressionLevel,
    dict: &EncoderDictionary,
) -> Vec<u8> {
    Compressor::new(level)
        .with_dictionary(dict.clone())
        .compress_to_vec(data, Unstoppable)
        .expect("dictionary compression must succeed")
}

fn decode_with_dict(frame: &[u8], dict_bytes: &[u8]) -> Result<Vec<u8>, zenzstd::DecompressError> {
    Decompressor::new()
        .with_dictionary_bytes(dict_bytes)?
        .decompress_to_vec(frame, Unstoppable)
}

fn decode_all_with_dict(
    frame: &[u8],
    dict_bytes: &[u8],
    out: &mut [u8],
) -> Result<usize, zenzstd::DecompressError> {
    let outcome = Decompressor::new()
        .with_dictionary_bytes(dict_bytes)?
        .decompress(frame, out, Unstoppable)?;
    Ok(outcome.output_written())
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, max: usize) -> usize {
        (self.next_u64() as usize) % max
    }
}

/// Multi-group UI/document JSON+HTML+CSS stripes (4 distinct structural groups).
fn make_ui_document_corpus(per_group: usize) -> Vec<Vec<u8>> {
    let mut rng = XorShift64::new(0xA11C_E001_55AA_1234);
    let fonts = ["Inter", "Roboto", "JetBrains Mono", "Source Sans 3"];
    let colors = [
        "#1e293b", "#0f172a", "#334155", "#f8fafc", "#3b82f6", "#10b981",
    ];
    let roles = [
        "navigation",
        "dialog",
        "toolbar",
        "listitem",
        "button",
        "tab",
    ];
    let statuses = ["ready", "syncing", "cached", "pending", "verified"];

    let mut out = Vec::with_capacity(per_group * 4);
    for idx in 0..per_group {
        // Group 0: JSON UI component tree
        let mut g0 = String::with_capacity(1600);
        g0.push_str(
            "{\"schema\":\"ui.node.v4\",\"viewport\":{\"width\":1440,\"height\":900},\"nodes\":[",
        );
        for k in 0..10 {
            if k > 0 {
                g0.push(',');
            }
            g0.push_str(&format!(
                "{{\"id\":\"node-{}-{}\",\"role\":\"{}\",\"font\":\"{}\",\"color\":\"{}\",\"x\":{},\"y\":{},\"w\":{},\"h\":{},\"visible\":true,\"status\":\"{}\"}}",
                idx,
                k,
                roles[rng.range(roles.len())],
                fonts[rng.range(fonts.len())],
                colors[rng.range(colors.len())],
                rng.range(1200),
                rng.range(800),
                80 + rng.range(320),
                24 + rng.range(120),
                statuses[rng.range(statuses.len())],
            ));
        }
        g0.push_str("]}");
        out.push(g0.into_bytes());

        // Group 1: HTML table/card fragment
        let mut g1 = String::with_capacity(1600);
        g1.push_str("<section class=\"panel-grid\" data-version=\"4\">");
        for k in 0..9 {
            g1.push_str(&format!(
                "<article class=\"card card-elevated\" data-id=\"row-{}-{}\"><header class=\"card-title\">Metric {}</header><div class=\"card-value\" style=\"color:{};font-family:{}\">{}.{:02} ms</div><footer class=\"card-meta\">status={}</footer></article>",
                idx,
                k,
                k * 3 + (idx % 5),
                colors[rng.range(colors.len())],
                fonts[rng.range(fonts.len())],
                rng.range(500),
                rng.range(100),
                statuses[rng.range(statuses.len())],
            ));
        }
        g1.push_str("</section>");
        out.push(g1.into_bytes());

        // Group 2: CSS utility + token sheet
        let mut g2 = String::with_capacity(1500);
        for k in 0..14 {
            g2.push_str(&format!(
                ".cmp-{}-{}{{display:flex;align-items:center;padding:{}px {}px;border-radius:{}px;background:{};color:{};font-family:'{}',sans-serif;}}\n",
                idx % 7,
                k,
                4 + rng.range(16),
                8 + rng.range(24),
                2 + rng.range(10),
                colors[rng.range(colors.len())],
                colors[rng.range(colors.len())],
                fonts[rng.range(fonts.len())],
            ));
        }
        out.push(g2.into_bytes());

        // Group 3: SVG vector plot stripe
        let mut g3 = String::with_capacity(1600);
        g3.push_str("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 400\">");
        for k in 0..12 {
            let x = 20 + k * 60 + rng.range(10);
            let y = 40 + rng.range(260);
            g3.push_str(&format!(
                "<g class=\"series-{}\"><rect x=\"{}\" y=\"{}\" width=\"42\" height=\"{}\" rx=\"4\" fill=\"{}\" stroke=\"#0f172a\" stroke-width=\"1.5\"/><text x=\"{}\" y=\"{}\" font-size=\"12\">{}</text></g>",
                k % 3,
                x,
                y,
                320 - y,
                colors[rng.range(colors.len())],
                x + 6,
                y.saturating_sub(6),
                idx * 10 + k,
            ));
        }
        g3.push_str("</svg>");
        out.push(g3.into_bytes());
    }
    out
}

/// Multi-group lossless filter-residual image stripes (mimicking `imij` V4
/// `H_ZSTD_DICT` filter groups: Sub gradients, Paeth UI glyphs/edges, Up solid
/// chrome bands, and Avg textured scanlines).
fn make_filter_stripe_corpus(per_group: usize) -> Vec<Vec<u8>> {
    let mut rng = XorShift64::new(0x1055_1E55_F117_E200);
    let mut out = Vec::with_capacity(per_group * 4);

    // Shared UI glyph/edge residual motifs reused across stripes
    let motif_a: [u8; 32] = [
        0, 0, 0, 0, 1, 255, 0, 0, 24, 24, 24, 0, 232, 232, 232, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 12,
        12, 0, 244, 244, 244, 0,
    ];
    let motif_b: [u8; 32] = [
        0, 0, 0, 0, 48, 96, 144, 0, 208, 160, 112, 0, 0, 0, 0, 0, 2, 2, 2, 0, 254, 254, 254, 0, 0,
        0, 0, 0, 1, 0, 255, 0,
    ];
    let motif_c: [u8; 24] = [
        255, 255, 255, 0, 1, 1, 1, 0, 0, 0, 0, 0, 3, 253, 2, 0, 252, 4, 254, 0, 0, 0, 0, 0,
    ];

    for idx in 0..per_group {
        // Group 0: Sub-filtered smooth gradient + occasional glyph transitions (2 KiB)
        let mut s0 = Vec::with_capacity(2048);
        s0.extend_from_slice(&[0x01, 0x04, (idx & 0xFF) as u8, 0x00]); // stripe header
        while s0.len() < 2048 {
            let pick = rng.range(10);
            if pick < 4 {
                s0.extend_from_slice(&motif_a);
            } else if pick < 7 {
                // small signed gradient step (-2..=2)
                for _ in 0..16 {
                    let delta = (rng.range(5) as i8 - 2) as u8;
                    s0.extend_from_slice(&[delta, delta, delta, 0]);
                }
            } else {
                s0.extend_from_slice(&motif_b);
            }
        }
        s0.truncate(2048);
        out.push(s0);

        // Group 1: Paeth-filtered sharp UI edges / anti-aliased text scanlines (2 KiB)
        let mut s1 = Vec::with_capacity(2048);
        s1.extend_from_slice(&[0x04, 0x04, ((idx * 3) & 0xFF) as u8, 0x01]);
        while s1.len() < 2048 {
            let pick = rng.range(8);
            if pick < 3 {
                s1.extend_from_slice(&motif_b);
            } else if pick < 6 {
                s1.extend_from_slice(&motif_c);
            } else {
                // anti-aliased stroke residual burst
                for _ in 0..8 {
                    let a = (rng.range(9) as i8 - 4) as u8;
                    let b = (rng.range(3) as i8 - 1) as u8;
                    s1.extend_from_slice(&[a, a.wrapping_add(b), a, 0]);
                }
            }
        }
        s1.truncate(2048);
        out.push(s1);

        // Group 2: Up-filtered flat UI chrome / bordered panels (2 KiB)
        let mut s2 = Vec::with_capacity(2048);
        s2.extend_from_slice(&[0x02, 0x04, ((idx * 5) & 0xFF) as u8, 0x02]);
        while s2.len() < 2048 {
            let pick = rng.range(9);
            if pick < 5 {
                s2.extend_from_slice(&motif_a);
            } else if pick < 8 {
                s2.extend_from_slice(&motif_c);
            } else {
                for _ in 0..12 {
                    let e = (rng.range(3) as i8 - 1) as u8;
                    s2.extend_from_slice(&[e, 0, e.wrapping_neg(), 0]);
                }
            }
        }
        s2.truncate(2048);
        out.push(s2);

        // Group 3: Avg-filtered textured scanlines with shared quantization patterns (2 KiB)
        let mut s3 = Vec::with_capacity(2048);
        s3.extend_from_slice(&[0x03, 0x04, ((idx * 7) & 0xFF) as u8, 0x03]);
        while s3.len() < 2048 {
            let pick = rng.range(10);
            if pick < 3 {
                s3.extend_from_slice(&motif_b);
            } else if pick < 6 {
                s3.extend_from_slice(&motif_c);
            } else {
                for _ in 0..8 {
                    let d0 = (rng.range(17) as i8 - 8) as u8;
                    let d1 = (rng.range(17) as i8 - 8) as u8;
                    s3.extend_from_slice(&[d0, d1, d0.wrapping_sub(d1), 0]);
                }
            }
        }
        s3.truncate(2048);
        out.push(s3);
    }
    out
}

/// Small structured RPC/telemetry records (~280 B each).
fn make_small_records_corpus(count: usize) -> Vec<Vec<u8>> {
    let mut rng = XorShift64::new(0x5A11_B000_DEAD_BEEF);
    let services = ["image-proxy", "tile-cache", "edge-cdn", "codec-worker"];
    let regions = ["us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1"];
    let methods = ["GET /v4/tile", "POST /v4/encode", "GET /v4/manifest"];

    (0..count)
        .map(|i| {
            format!(
                "{{\"ts\":176467{:04},\"svc\":\"{}\",\"region\":\"{}\",\"req\":\"{}\",\"id\":{},\"status\":200,\"lat_us\":{},\"bytes_in\":{},\"bytes_out\":{},\"dict\":\"H_ZSTD_DICT\"}}",
                i * 7 + rng.range(5),
                services[rng.range(services.len())],
                regions[rng.range(regions.len())],
                methods[rng.range(methods.len())],
                100_000 + i * 13 + rng.range(7),
                120 + rng.range(4500),
                1024 + rng.range(8192),
                256 + rng.range(2048),
            )
            .into_bytes()
        })
        .collect()
}

fn c_decompress_with_dict(compressed: &[u8], dict: &[u8], max_out: usize) -> Vec<u8> {
    let mut dec =
        zstd::bulk::Decompressor::with_dictionary(dict).expect("C libzstd must accept dictionary");
    dec.decompress(compressed, max_out)
        .expect("C libzstd bulk decompress must succeed")
}

fn c_stream_decompress_with_dict(compressed: &[u8], dict: &[u8]) -> Vec<u8> {
    let mut dec = zstd::stream::Decoder::with_dictionary(compressed, dict)
        .expect("C libzstd stream decoder must accept dictionary");
    let mut out = Vec::new();
    dec.read_to_end(&mut out)
        .expect("C libzstd stream decompress must succeed");
    out
}

fn c_compress_with_dict(input: &[u8], dict: &[u8], level: i32) -> Vec<u8> {
    let mut comp = zstd::bulk::Compressor::with_dictionary(level, dict)
        .expect("C libzstd compressor must accept dictionary");
    comp.compress(input)
        .expect("C libzstd bulk compress must succeed")
}

#[test]
fn bidirectional_c_libzstd_interop_all_levels() {
    let corpus = make_ui_document_corpus(20);
    let train_refs: Vec<&[u8]> = corpus[..60].iter().map(Vec::as_slice).collect();
    let test_samples: Vec<&[u8]> = corpus[60..].iter().map(Vec::as_slice).collect();

    // 1. Train formatted RFC 8878 dict with pure-Rust `zenzstd::dict`.
    let zen_dict = train_from_samples(&train_refs, 16 * 1024).unwrap();
    assert!(zen_dict.len() <= 16 * 1024);
    let zen_enc_dict = EncoderDictionary::from_formatted(&zen_dict).unwrap();

    // 2. Train reference dict with C `zdict_builder`.
    let c_dict = zstd::dict::from_samples(&train_refs, 16 * 1024).unwrap();
    let c_enc_dict = EncoderDictionary::from_formatted(&c_dict).unwrap();

    for level in [
        CompressionLevel::Fastest,
        CompressionLevel::Level(1),
        CompressionLevel::Default,
        CompressionLevel::Level(6),
        CompressionLevel::Level(11),
        CompressionLevel::Level(16),
    ] {
        let c_level = level.to_level();
        for &sample in test_samples.iter().take(8) {
            // Direction A: zenzstd dict + zenzstd compress -> C libzstd bulk & stream decompress + zenzstd decompress
            let zen_frame = compress_to_vec_with_dict(sample, level, &zen_enc_dict);
            assert_eq!(
                c_decompress_with_dict(&zen_frame, &zen_dict, sample.len() + 64),
                sample,
                "C bulk failed on zenzstd dict + zenzstd compress at {level:?}"
            );
            assert_eq!(
                c_stream_decompress_with_dict(&zen_frame, &zen_dict),
                sample,
                "C stream failed on zenzstd dict + zenzstd compress at {level:?}"
            );
            assert_eq!(
                decode_with_dict(&zen_frame, &zen_dict).unwrap(),
                sample,
                "zenzstd decode_with_dict failed at {level:?}"
            );

            // Direction B: zenzstd dict + C libzstd compress -> zenzstd decode_with_dict & decode_all_with_dict & StreamingDecoder
            let c_frame_with_zen_dict = c_compress_with_dict(sample, &zen_dict, c_level);
            assert_eq!(
                decode_with_dict(&c_frame_with_zen_dict, &zen_dict).unwrap(),
                sample,
                "zenzstd failed on zenzstd dict + C compress at {level:?}"
            );
            let mut out_buf = vec![0u8; sample.len()];
            let written =
                decode_all_with_dict(&c_frame_with_zen_dict, &zen_dict, &mut out_buf).unwrap();
            assert_eq!(&out_buf[..written], sample);

            // Direction C: C zdict_builder dict + C libzstd compress -> zenzstd decompress
            let c_frame_with_c_dict = c_compress_with_dict(sample, &c_dict, c_level);
            assert_eq!(
                decode_with_dict(&c_frame_with_c_dict, &c_dict).unwrap(),
                sample,
                "zenzstd failed on C dict + C compress at {level:?}"
            );

            // Direction D: C zdict_builder dict + zenzstd compress -> C libzstd & zenzstd decompress
            let zen_frame_with_c_dict = compress_to_vec_with_dict(sample, level, &c_enc_dict);
            assert_eq!(
                c_decompress_with_dict(&zen_frame_with_c_dict, &c_dict, sample.len() + 64),
                sample,
                "C bulk failed on C dict + zenzstd compress at {level:?}"
            );
            assert_eq!(
                decode_with_dict(&zen_frame_with_c_dict, &c_dict).unwrap(),
                sample,
            );
        }
    }
}

#[test]
fn streaming_and_frame_apis_interop_with_c_libzstd() {
    let corpus = make_small_records_corpus(64);
    let train_refs: Vec<&[u8]> = corpus[..48].iter().map(Vec::as_slice).collect();
    let payload: Vec<u8> = corpus[48..60].concat();

    let dict_bytes = train_from_samples(&train_refs, 8192).unwrap();
    let enc_dict = EncoderDictionary::from_formatted(&dict_bytes).unwrap();

    // stream::Encoder::with_dictionary -> C libzstd & zenzstd stream::Decoder::with_dictionary
    let mut streamed = Vec::new();
    let mut enc = stream::Encoder::with_dictionary(
        &mut streamed,
        CompressionLevel::Default,
        enc_dict.clone(),
    );
    for chunk in payload.chunks(137) {
        enc.write_all(chunk).unwrap();
    }
    enc.finish().unwrap();

    assert_eq!(
        c_stream_decompress_with_dict(&streamed, &dict_bytes),
        payload
    );

    let dec_dict = DecoderDictionary::from_formatted(&dict_bytes).unwrap();
    let mut sdec = stream::Decoder::with_dictionary(streamed.as_slice(), dec_dict).unwrap();
    let mut restored = Vec::new();
    sdec.read_to_end(&mut restored).unwrap();
    assert_eq!(restored, payload);

    // Also verify stream::Decoder::with_dictionary_bytes.
    let mut sdec2 =
        stream::Decoder::with_dictionary_bytes(streamed.as_slice(), &dict_bytes).unwrap();
    let mut restored2 = Vec::new();
    sdec2.read_to_end(&mut restored2).unwrap();
    assert_eq!(restored2, payload);

    // Compressor::with_dictionary + Decompressor::add_dictionary_bytes
    let mut comp = Compressor::new(CompressionLevel::Level(6)).with_dictionary(enc_dict.clone());
    let via_comp = comp.compress_to_vec(&payload, Unstoppable).unwrap();
    let mut via_into = Vec::new();
    comp.compress_into(&payload, &mut via_into, Unstoppable)
        .unwrap();
    assert_eq!(via_comp, via_into);

    let mut fdec = Decompressor::new();
    let added_id = fdec.add_dictionary_bytes(&dict_bytes).unwrap();
    assert_eq!(added_id, enc_dict.id());
    let mut direct_out = vec![0u8; payload.len()];
    let outcome = fdec
        .decompress(&via_comp, &mut direct_out, Unstoppable)
        .unwrap();
    assert_eq!(&direct_out[..outcome.output_written()], payload.as_slice());
    assert_eq!(
        c_decompress_with_dict(&via_comp, &dict_bytes, payload.len() + 64),
        payload
    );
}

#[test]
fn edge_case_dicts_accepted_by_c_libzstd() {
    let corpus = make_small_records_corpus(32);
    let refs: Vec<&[u8]> = corpus.iter().map(Vec::as_slice).collect();

    // 1. Minimum size (256 bytes)
    let d256 = train_from_samples(&refs, MIN_DICT_SIZE).unwrap();
    assert!(d256.len() <= MIN_DICT_SIZE);
    let enc256 = EncoderDictionary::from_formatted(&d256).unwrap();
    let frame256 = compress_to_vec_with_dict(refs[0], CompressionLevel::Default, &enc256);
    assert_eq!(
        c_decompress_with_dict(&frame256, &d256, refs[0].len() + 64),
        refs[0]
    );
    let c_frame256 = c_compress_with_dict(refs[0], &d256, 3);
    assert_eq!(decode_with_dict(&c_frame256, &d256).unwrap(), refs[0]);

    // 2. Single 1-byte sample
    let d1 = train_from_samples(&[b"X"], MIN_DICT_SIZE).unwrap();
    let c_frame1 = c_compress_with_dict(b"XXXX", &d1, 3);
    assert_eq!(decode_with_dict(&c_frame1, &d1).unwrap(), b"XXXX");

    // 3. Explicit custom dict_id + fixed k + custom d
    let cfg = DictTrainConfig::new(4096)
        .with_dict_id(0x0102_0304)
        .with_k(128)
        .with_d(6)
        .with_steps(1);
    let d_custom = train_from_samples_with_config(&refs, &cfg).unwrap();
    assert_eq!(
        DecoderDictionary::from_formatted(&d_custom).unwrap().id(),
        0x0102_0304
    );
    let enc_c = EncoderDictionary::from_formatted(&d_custom).unwrap();
    let frame_c = compress_to_vec_with_dict(refs[5], CompressionLevel::Level(9), &enc_c);
    assert_eq!(
        c_decompress_with_dict(&frame_c, &d_custom, refs[5].len() + 64),
        refs[5]
    );

    // 4. Degenerate error checks on public API
    assert_eq!(
        train_from_samples(&[], 4096),
        Err(DictTrainError::EmptySamples)
    );
    assert_eq!(
        train_from_samples(&refs, 128),
        Err(DictTrainError::MaxDictSizeTooSmall { got: 128, min: 256 })
    );
}

#[test]
fn compression_ratio_parity_vs_c_zdict_builder() {
    struct Workload {
        name: &'static str,
        samples: Vec<Vec<u8>>,
        train_count: usize,
        max_dict_size: usize,
        level: i32,
    }

    // Also load the real systemd unit corpus committed in `./dict_tests/files/`
    // (sorted deterministically by filename, excluding `.zst` archives).
    let dict_files_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("dict_tests/files");
    let mut systemd_paths: Vec<std::path::PathBuf> = std::fs::read_dir(&dict_files_dir)
        .expect("dict_tests/files must exist in repository")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_none_or(|ext| ext != "zst"))
        .collect();
    systemd_paths.sort();
    let systemd_samples: Vec<Vec<u8>> = systemd_paths
        .iter()
        .map(|p| std::fs::read(p).unwrap())
        .filter(|b| !b.is_empty())
        .collect();
    let systemd_train = (systemd_samples.len() * 3) / 4;

    let workloads = [
        Workload {
            name: "ui_docs_4groups",
            samples: make_ui_document_corpus(32), // 128 samples (4 groups)
            train_count: 80,
            max_dict_size: 16 * 1024,
            level: 3,
        },
        Workload {
            name: "filter_stripes_4groups",
            samples: make_filter_stripe_corpus(32), // 128 x 2KiB stripes
            train_count: 80,
            max_dict_size: 16 * 1024,
            level: 3,
        },
        Workload {
            name: "small_rpc_records",
            samples: make_small_records_corpus(160),
            train_count: 112,
            max_dict_size: 8 * 1024,
            level: 3,
        },
        Workload {
            name: "real_systemd_units",
            samples: systemd_samples,
            train_count: systemd_train,
            max_dict_size: 16 * 1024,
            level: 3,
        },
    ];

    for w in &workloads {
        let train: Vec<&[u8]> = w.samples[..w.train_count]
            .iter()
            .map(Vec::as_slice)
            .collect();
        let test: Vec<&[u8]> = w.samples[w.train_count..]
            .iter()
            .map(Vec::as_slice)
            .collect();
        let raw_total: usize = test.iter().map(|s| s.len()).sum();

        let zen_dict = train_from_samples(&train, w.max_dict_size).unwrap();
        let c_dict = zstd::dict::from_samples(&train, w.max_dict_size).unwrap();

        let zen_enc = EncoderDictionary::from_formatted(&zen_dict).unwrap();
        let c_enc = EncoderDictionary::from_formatted(&c_dict).unwrap();
        let lvl = CompressionLevel::Level(w.level);

        let no_dict_zen: usize = test.iter().map(|&s| zenzstd::compress(s, lvl).len()).sum();
        let zen_dict_zen_comp: usize = test
            .iter()
            .map(|&s| {
                let frame = compress_to_vec_with_dict(s, lvl, &zen_enc);
                assert_eq!(c_decompress_with_dict(&frame, &zen_dict, s.len() + 64), s);
                frame.len()
            })
            .sum();
        let c_dict_zen_comp: usize = test
            .iter()
            .map(|&s| compress_to_vec_with_dict(s, lvl, &c_enc).len())
            .sum();

        let no_dict_c: usize = test
            .iter()
            .map(|&s| zstd::bulk::compress(s, w.level).unwrap().len())
            .sum();
        let zen_dict_c_comp: usize = test
            .iter()
            .map(|&s| {
                let frame = c_compress_with_dict(s, &zen_dict, w.level);
                assert_eq!(decode_with_dict(&frame, &zen_dict).unwrap(), s);
                frame.len()
            })
            .sum();
        let c_dict_c_comp: usize = test
            .iter()
            .map(|&s| c_compress_with_dict(s, &c_dict, w.level).len())
            .sum();

        let diff_zen_comp_pct = ((zen_dict_zen_comp as f64 / c_dict_zen_comp as f64) - 1.0) * 100.0;
        let diff_c_comp_pct = ((zen_dict_c_comp as f64 / c_dict_c_comp as f64) - 1.0) * 100.0;

        eprintln!(
            "[{}] raw={}B dict(zen={}B c={}B) | zen_comp: nodict={}B zen_dict={}B c_dict={}B ({:+.2}%) | c_comp: nodict={}B zen_dict={}B c_dict={}B ({:+.2}%)",
            w.name,
            raw_total,
            zen_dict.len(),
            c_dict.len(),
            no_dict_zen,
            zen_dict_zen_comp,
            c_dict_zen_comp,
            diff_zen_comp_pct,
            no_dict_c,
            zen_dict_c_comp,
            c_dict_c_comp,
            diff_c_comp_pct,
        );

        // Dictionary must provide substantial savings over no-dict baseline.
        assert!(
            zen_dict_zen_comp < no_dict_zen * 85 / 100,
            "{}: expected >15% reduction vs no-dict (got {} vs {})",
            w.name,
            zen_dict_zen_comp,
            no_dict_zen
        );
        // Must stay close to C zdict_builder under both compressors.
        assert!(
            diff_zen_comp_pct <= 2.0 && diff_c_comp_pct <= 2.0,
            "{}: zen dict trailed C zdict_builder by too much (zen_comp {:+.2}%, c_comp {:+.2}%)",
            w.name,
            diff_zen_comp_pct,
            diff_c_comp_pct
        );
    }
}

#[test]
fn content_checksum_toggle_and_short_treeless_interop() {
    let corpus = make_small_records_corpus(64);
    let train: Vec<&[u8]> = corpus[..48].iter().map(Vec::as_slice).collect();
    let sample = corpus[50].as_slice();

    let dict_bytes = train_from_samples(&train, 8192).unwrap();
    let enc_dict = EncoderDictionary::from_formatted(&dict_bytes).unwrap();

    // 1. Compressor defaults to no checksum (matching libzstd) and toggles cleanly.
    let mut fc = Compressor::new(CompressionLevel::Default).with_dictionary(enc_dict.clone());
    assert!(!fc.checksum());
    let no_ck = fc.compress_to_vec(sample, Unstoppable).unwrap();

    fc.set_checksum(true);
    assert!(fc.checksum());
    let with_ck = fc.compress_to_vec(sample, Unstoppable).unwrap();

    assert_eq!(
        with_ck.len(),
        no_ck.len() + 4,
        "enabling content_checksum must add exactly the 4-byte XXH64 footer"
    );
    assert_eq!(
        c_decompress_with_dict(&no_ck, &dict_bytes, sample.len() + 64),
        sample
    );
    assert_eq!(
        c_decompress_with_dict(&with_ck, &dict_bytes, sample.len() + 64),
        sample
    );
    assert_eq!(decode_with_dict(&no_ck, &dict_bytes).unwrap(), sample);
    assert_eq!(decode_with_dict(&with_ck, &dict_bytes).unwrap(), sample);

    // Flipping a bit in the 4-byte checksum footer must fail both C libzstd and zenzstd.
    let mut corrupt = with_ck.clone();
    *corrupt.last_mut().unwrap() ^= 0x01;
    assert!(decode_with_dict(&corrupt, &dict_bytes).is_err());
    let mut c_dec = zstd::bulk::Decompressor::with_dictionary(&dict_bytes).unwrap();
    assert!(c_dec.decompress(&corrupt, sample.len() + 64).is_err());

    // 2. stream::Encoder defaults to no checksum and toggles via builder/setter.
    let mut s_no_ck = Vec::new();
    let mut se =
        stream::Encoder::with_dictionary(&mut s_no_ck, CompressionLevel::Default, enc_dict.clone());
    assert!(!se.content_checksum());
    se.write_all(sample).unwrap();
    se.finish().unwrap();

    let mut s_with_ck = Vec::new();
    let mut se2 = stream::Encoder::with_dictionary(
        &mut s_with_ck,
        CompressionLevel::Default,
        enc_dict.clone(),
    )
    .with_content_checksum(true);
    assert!(se2.content_checksum());
    se2.write_all(sample).unwrap();
    se2.finish().unwrap();

    assert_eq!(s_with_ck.len(), s_no_ck.len() + 4);
    assert_eq!(c_stream_decompress_with_dict(&s_no_ck, &dict_bytes), sample);
    assert_eq!(
        c_stream_decompress_with_dict(&s_with_ck, &dict_bytes),
        sample
    );
    assert_eq!(decode_with_dict(&s_with_ck, &dict_bytes).unwrap(), sample);

    // 3. Short 0-sequence literal inputs (4..31 B) exercise the fast short-Treeless path
    //    and roundtrip bit-exact with both C libzstd and zenzstd.
    for short in [
        b"0123".as_slice(),
        b"1764670912".as_slice(),
        b"status200lat12345".as_slice(),
        b"aaaaaaaaaa".as_slice(),
    ] {
        let comp = compress_to_vec_with_dict(short, CompressionLevel::Default, &enc_dict);
        assert_eq!(
            c_decompress_with_dict(&comp, &dict_bytes, short.len() + 64),
            short
        );
        assert_eq!(decode_with_dict(&comp, &dict_bytes).unwrap(), short);
    }
}
