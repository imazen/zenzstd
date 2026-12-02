//! Apples-to-apples steady-state benchmark: `zenzstd` vs C `zstd` (libzstd 1.6.0)
//! vs `mzstd` (pure-Rust safe peer) on real in-repo source/corpus data and small messages.
//!
//! Run: `cargo bench --bench peer_compare --features simd`

use zenbench::prelude::*;

fn load_source_corpus() -> Vec<u8> {
    let mut out = Vec::with_capacity(512 * 1024);
    let paths = [
        "src/decoding/sequence_section_decoder.rs",
        "src/decoding/frame_decoder.rs",
        "src/decoding/literals_section_decoder.rs",
        "src/decoding/errors.rs",
        "src/encoding/zstd_lazy.rs",
        "src/encoding/match_state.rs",
        "src/encoding/zstd_opt.rs",
        "src/encoding/frame_compressor.rs",
        "src/dict.rs",
    ];
    for p in paths {
        let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("failed to read {p}: {e}"));
        out.extend_from_slice(&bytes);
    }
    out
}

fn load_decode_corpus() -> Vec<u8> {
    let mut out = Vec::with_capacity(1024 * 1024);
    for idx in 0..20 {
        let p = format!("decodecorpus_files/z{idx:06}");
        if let Ok(bytes) = std::fs::read(&p) {
            out.extend_from_slice(&bytes);
        }
    }
    assert!(
        out.len() > 256 * 1024,
        "expected >256 KiB of decodecorpus_files, got {}",
        out.len()
    );
    out
}

fn make_small_json(target_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(target_len + 128);
    let mut i = 0u32;
    while out.len() < target_len {
        let rec = format!(
            "{{\"id\":{i},\"service\":\"zenzstd-ingest\",\"region\":\"us-west-{}\",\"status\":200,\"latency_us\":{},\"bytes\":{},\"ok\":true}}\n",
            i % 4,
            120 + (i.wrapping_mul(37) % 900),
            512 + (i.wrapping_mul(113) % 4096),
        );
        out.extend_from_slice(rec.as_bytes());
        i += 1;
    }
    out.truncate(target_len);
    out
}

fn peer_encode_benchmarks(suite: &mut Suite) {
    let source = load_source_corpus();
    let binary = load_decode_corpus();
    let small_4k = make_small_json(4096);

    // Print ratio table once (outside timed loops) unless skipped for focused profiling.
    if std::env::var_os("ZENZSTD_SKIP_RATIOS").is_none() {
        eprintln!(
            "\n=== Ratio table: zenzstd vs C zstd (1.6.0) vs mzstd (0.2.17) ===\n(source={} B, binary={} B, small_4k={} B)",
            source.len(),
            binary.len(),
            small_4k.len()
        );
        for (name, data) in [
            ("source", source.as_slice()),
            ("binary", binary.as_slice()),
            ("small_4k", small_4k.as_slice()),
        ] {
            for level in [-5, 1, 3, 7, 11, 15, 19] {
                let mut z_enc = zenzstd::Compressor::new(zenzstd::CompressionLevel::Level(level));
                let zen = z_enc.compress_to_vec(data, zenzstd::Unstoppable).unwrap();
                let c = zstd::bulk::compress(data, level).unwrap();
                let mut m_enc = mzstd::Compressor::new(
                    mzstd::EncoderConfig::default()
                        .with_level(mzstd::Level::try_from(level).unwrap()),
                )
                .unwrap();
                let m = m_enc.compress(data).unwrap();
                eprintln!(
                    "RATIO {name:<8} L{level:>2}: zen={:>7} ({:.3}x C)  c={:>7}  mzstd={:>7}",
                    zen.len(),
                    zen.len() as f64 / c.len() as f64,
                    c.len(),
                    m.len(),
                );
            }
        }
    }

    // --- Real Rust source (~420 KB) encode at -5, L1, L3, L7, L11 ---
    for level in [-5i32, 1, 3, 7, 11] {
        let data = source.clone();
        let len = data.len();
        let label = if level < 0 {
            format!("encode_source_fast{}", -level)
        } else {
            format!("encode_source_L{level}")
        };
        suite.group(label, |g| {
            g.throughput(Throughput::Bytes(len as u64));

            {
                let data = data.clone();
                g.bench("zenzstd", move |b| {
                    let mut comp =
                        zenzstd::Compressor::new(zenzstd::CompressionLevel::Level(level));
                    let mut out = Vec::with_capacity(zenzstd::Compressor::compress_bound(len));
                    b.iter(|| {
                        out.clear();
                        let n = comp
                            .compress_into(data.as_slice(), &mut out, zenzstd::Unstoppable)
                            .unwrap();
                        black_box(n)
                    })
                });
            }
            {
                let data = data.clone();
                g.bench("c_zstd", move |b| {
                    let mut comp = zstd::bulk::Compressor::new(level).unwrap();
                    let mut dst = vec![0u8; zstd::zstd_safe::compress_bound(len)];
                    b.iter(|| {
                        let n = comp.compress_to_buffer(data.as_slice(), &mut dst).unwrap();
                        black_box(n)
                    })
                });
            }
            {
                let data = data.clone();
                g.bench("mzstd", move |b| {
                    let mut comp = mzstd::Compressor::new(
                        mzstd::EncoderConfig::default()
                            .with_level(mzstd::Level::try_from(level).unwrap()),
                    )
                    .unwrap();
                    let mut dst = vec![0u8; zstd::zstd_safe::compress_bound(len)];
                    b.iter(|| {
                        let n = comp.compress_to_slice(data.as_slice(), &mut dst).unwrap();
                        black_box(n)
                    })
                });
            }
        });
    }

    // --- Small 4 KiB JSON payload encode at L1, L3 (steady-state reuse test) ---
    for level in [1i32, 3] {
        let data = small_4k.clone();
        let len = data.len();
        suite.group(format!("encode_small4k_L{level}"), |g| {
            g.throughput(Throughput::Bytes(len as u64));

            {
                let data = data.clone();
                g.bench("zenzstd", move |b| {
                    let mut comp =
                        zenzstd::Compressor::new(zenzstd::CompressionLevel::Level(level));
                    let mut out = Vec::with_capacity(zenzstd::Compressor::compress_bound(len));
                    b.iter(|| {
                        out.clear();
                        let n = comp
                            .compress_into(data.as_slice(), &mut out, zenzstd::Unstoppable)
                            .unwrap();
                        black_box(n)
                    })
                });
            }
            {
                let data = data.clone();
                g.bench("c_zstd", move |b| {
                    let mut comp = zstd::bulk::Compressor::new(level).unwrap();
                    let mut dst = vec![0u8; zstd::zstd_safe::compress_bound(len)];
                    b.iter(|| {
                        let n = comp.compress_to_buffer(data.as_slice(), &mut dst).unwrap();
                        black_box(n)
                    })
                });
            }
            {
                let data = data.clone();
                g.bench("mzstd", move |b| {
                    let mut comp = mzstd::Compressor::new(
                        mzstd::EncoderConfig::default()
                            .with_level(mzstd::Level::try_from(level).unwrap()),
                    )
                    .unwrap();
                    let mut dst = vec![0u8; zstd::zstd_safe::compress_bound(len)];
                    b.iter(|| {
                        let n = comp.compress_to_slice(data.as_slice(), &mut dst).unwrap();
                        black_box(n)
                    })
                });
            }
        });
    }
}

fn peer_decode_benchmarks(suite: &mut Suite) {
    let source = load_source_corpus();
    let binary = load_decode_corpus();
    let small_4k = make_small_json(4096);

    for (name, data) in [
        ("source", source.as_slice()),
        ("binary", binary.as_slice()),
        ("small4k", small_4k.as_slice()),
    ] {
        let compressed = zstd::bulk::compress(data, 3).unwrap();
        let raw_len = data.len();

        suite.group(format!("decode_{name}_L3"), |g| {
            g.throughput(Throughput::Bytes(raw_len as u64));

            {
                let cc = compressed.clone();
                g.bench("zenzstd", move |b| {
                    let mut dec = zenzstd::Decompressor::new();
                    let mut dst = vec![0u8; raw_len];
                    b.iter(|| {
                        let out = dec.decompress(&cc, &mut dst, zenzstd::Unstoppable).unwrap();
                        black_box(out.output_written())
                    })
                });
            }
            {
                let cc = compressed.clone();
                g.bench("c_zstd", move |b| {
                    let mut dec = zstd::bulk::Decompressor::new().unwrap();
                    let mut dst = vec![0u8; raw_len];
                    b.iter(|| {
                        let n = dec.decompress_to_buffer(&cc, &mut dst).unwrap();
                        black_box(n)
                    })
                });
            }
            {
                let cc = compressed.clone();
                g.bench("mzstd", move |b| {
                    let mut dec = mzstd::Decompressor::default();
                    let mut dst = vec![0u8; raw_len];
                    b.iter(|| {
                        let n = dec.decompress_to_slice(&cc, &mut dst).unwrap();
                        black_box(n)
                    })
                });
            }
        });
    }
}

zenbench::main!(peer_encode_benchmarks, peer_decode_benchmarks);
