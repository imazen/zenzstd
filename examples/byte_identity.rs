//! Byte-identity harness: proves an encoder refactor did not move a single
//! emitted byte.
//!
//! Compression is a place where a "mechanical" rewrite can silently change
//! output — a dropped tail in a chunked loop, a reordered entropy-table write,
//! an off-by-one in a match length. None of that shows up as a compile error,
//! and round-trip tests still pass because the encoder and decoder agree with
//! each other on the *new* bytes. The only thing that catches it is hashing the
//! output before and after.
//!
//! Usage:
//!
//! ```text
//! # Run from separate base and candidate checkouts.
//! cargo run --release --example byte_identity -- /tmp/before
//! cargo run --release --example byte_identity -- /tmp/after
//! shasum -a 256 /tmp/{before,after}/all.bin   # must match
//! diff /tmp/{before,after}/cases.tsv          # localizes any case that moved
//! ```
//!
//! `all.bin` is every compressed output concatenated with a length prefix, so a
//! matching sha256 means every byte of every case is unchanged. `cases.tsv` is
//! one `label / length / fnv1a64` row per case, which is what tells you *which*
//! input and level moved when the sha256 does not match.
//!
//! The grid is built around the boundaries a chunked encoder loop can get wrong:
//! sizes at and around every 2/4/8/32-byte multiple, at the 128 KiB block
//! boundary, and past it; content kinds that reach both huff0 table-writing
//! branches (the FSE-coded one and the `weights.len() <= 16` direct-weight one,
//! which needs *low byte values*, not merely few distinct symbols); every
//! compression level; the streaming encoder at several write chunkings; and the
//! raw-dictionary encoder.
//!
//! Every dictionary-free frame must round-trip through both decoders. The
//! raw-dictionary lane records compressed bytes for identity checks.
//!
//! Append a witness manifest path after the output directory to replay a
//! retained corpus. Each line contains a numeric level, a tab, and a source
//! path relative to the manifest. Every listed source is required and is
//! encoded with the checksum both enabled and disabled.
//!
//! To validate each decoded match against the declared window with libzstd's
//! sequence assertions enabled, run the same command a second time with
//! `CFLAGS="-DDEBUGLEVEL=1 -DFUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION -DFUZZING_ASSERT_VALID_SEQUENCE"`.
//! Use the normal build as well because libzstd's fuzzing mode bypasses checksum
//! verification.
//!
//! When you add a chunked loop to the encoder, add a content kind or size here
//! that reaches its remainder path — and check the harness actually covers it by
//! breaking the loop on purpose and confirming the case count moves.

use std::io::Write;
use std::path::Path;
use zenzstd::dict::EncoderDictionary;
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable, stream};

#[path = "../tests/support/encoder_inputs.rs"]
mod encoder_inputs;

/// FNV-1a. Not cryptographic — it only has to localize which case moved. The
/// authoritative check is sha256 over `all.bin`, taken outside this program.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct Lcg(u32);
impl Lcg {
    fn next_u8(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }
}

/// Deterministic content generators. Every kind must be a pure function of
/// `(kind, n)` — the whole point is reproducing identical bytes across runs.
fn make(kind: &str, n: usize) -> Vec<u8> {
    match kind {
        // Maximally repetitive: long matches and rep-offset reuse.
        "zeros" => vec![0u8; n],
        // Incompressible: raw literals and raw blocks.
        "random" => {
            let mut r = Lcg(0x1234_5678);
            (0..n).map(|_| r.next_u8()).collect()
        }
        // huff0 writes its weight table one of two ways, and which one it picks
        // depends on the *highest literal byte value*, not the number of distinct
        // symbols: `weights` has one entry per symbol index up to the max byte,
        // minus the last. So reaching the `weights.len() <= 16` direct-weight
        // branch needs max byte <= 16, and that length's parity decides whether
        // the branch's odd-byte tail runs at all.
        //   low15 -> 15 weights (odd,  tail runs)
        //   low16 -> 16 weights (even, tail empty)
        //   low11 -> 11 weights (odd), low08 -> 8 weights (even)
        "low15" => {
            let mut r = Lcg(0x0515_0515);
            (0..n).map(|_| r.next_u8() % 16).collect()
        }
        "low16" => {
            let mut r = Lcg(0x0616_0616);
            (0..n).map(|_| r.next_u8() % 17).collect()
        }
        "low11" => {
            let mut r = Lcg(0x0b11_0b11);
            (0..n).map(|_| r.next_u8() % 12).collect()
        }
        "low08" => {
            let mut r = Lcg(0x0808_0808);
            (0..n).map(|_| r.next_u8() % 9).collect()
        }
        // Few distinct symbols but high byte values — the FSE-coded table branch.
        "binary2" => {
            let mut r = Lcg(0xdead_beef);
            (0..n)
                .map(|_| if r.next_u8() & 1 == 0 { b'a' } else { b'b' })
                .collect()
        }
        "alpha8" => {
            let mut r = Lcg(0x0bad_f00d);
            (0..n).map(|_| b'a' + (r.next_u8() % 8)).collect()
        }
        // Realistic match-length distribution: repeated words plus noise.
        "text" => {
            let words: [&[u8]; 7] = [
                b"the quick brown fox ",
                b"jumps over ",
                b"lazy dog ",
                b"pack my box ",
                b"with five dozen ",
                b"liquor jugs ",
                b"sphinx of black quartz ",
            ];
            let mut r = Lcg(0x9e37_79b9);
            let mut v = Vec::with_capacity(n);
            while v.len() < n {
                let s = r.next_u8() as usize;
                v.extend_from_slice(words[s % words.len()]);
                if s & 1 == 0 {
                    v.push(r.next_u8());
                }
            }
            v.truncate(n);
            v
        }
        // Alternating structure and noise — the pattern that first exposed the
        // L19+ optimal-parser corruption.
        "mixed" => {
            let mut r = Lcg(0xfeed_face);
            (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        b'A' + (i % 26) as u8
                    } else {
                        r.next_u8()
                    }
                })
                .collect()
        }
        // Period 37 is coprime with 2/4/8/16/32, so repeats never line up with a
        // chunk boundary.
        "period37" => (0..n).map(|i| (i % 37) as u8).collect(),
        // Dense 256-symbol alphabet, perfectly predictable.
        "counter" => (0..n).map(|i| (i % 256) as u8).collect(),
        _ => panic!("unknown content kind {kind}"),
    }
}

struct Harness {
    tsv: String,
    blob: Vec<u8>,
    dec: Decompressor,
    cases: usize,
    rt_fail: usize,
    c_fail: usize,
}

impl Harness {
    fn record(&mut self, label: String, original: &[u8], out: &[u8]) {
        self.cases += 1;
        self.tsv
            .push_str(&format!("{label}\t{}\t{:016x}\n", out.len(), fnv1a64(out)));
        self.blob
            .extend_from_slice(&(out.len() as u64).to_le_bytes());
        self.blob.extend_from_slice(out);

        let mut back = Vec::with_capacity(original.len() + 64);
        let ours = match self.dec.decompress_into(out, &mut back, Unstoppable) {
            Ok(_) if back == original => None,
            Ok(_) => Some("output differs from input".to_string()),
            Err(e) => Some(format!("{e:?}")),
        };
        if let Some(what) = ours {
            self.rt_fail += 1;
            eprintln!("ROUNDTRIP zenzstd: {label}: {what}");
        }

        let theirs = match zstd::stream::decode_all(out) {
            Ok(v) if v == original => None,
            Ok(_) => Some("output differs from input".to_string()),
            Err(e) => Some(format!("{e}")),
        };
        if let Some(what) = theirs {
            self.c_fail += 1;
            eprintln!("ROUNDTRIP C zstd: {label}: {what}");
        }
    }

    /// Dictionary frames need the dictionary to decode, which neither decoder
    /// here is handed, so these are hashed but not round-tripped.
    fn record_no_roundtrip(&mut self, label: String, out: &[u8]) {
        self.cases += 1;
        self.tsv
            .push_str(&format!("{label}\t{}\t{:016x}\n", out.len(), fnv1a64(out)));
        self.blob
            .extend_from_slice(&(out.len() as u64).to_le_bytes());
        self.blob.extend_from_slice(out);
    }
}

fn main() {
    let out_dir = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: byte_identity <out-dir> [witness-manifest.tsv]");
        std::process::exit(2);
    });
    std::fs::create_dir_all(&out_dir).unwrap();

    // Every 2/4/8/32-byte boundary and its neighbours, the 128 KiB block
    // boundary and its neighbours, and sizes on either side of a multi-block
    // frame.
    let sizes: &[usize] = &[
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
        257, 511, 512, 1000, 1024, 4095, 4096, 4097, 65535, 65536, 131_071, 131_072, 131_073,
        200_000, 1_000_000,
    ];
    let kinds = [
        "zeros", "random", "binary2", "alpha8", "text", "mixed", "period37", "counter", "low15",
        "low16", "low11", "low08",
    ];

    let mut levels: Vec<(String, CompressionLevel)> = vec![
        ("Uncompressed".into(), CompressionLevel::Uncompressed),
        ("Fastest".into(), CompressionLevel::Fastest),
        ("Default".into(), CompressionLevel::Default),
        ("Better".into(), CompressionLevel::Better),
        ("Best".into(), CompressionLevel::Best),
    ];
    for n in 1..=22i32 {
        levels.push((format!("L{n}"), CompressionLevel::Level(n)));
    }

    let mut h = Harness {
        tsv: String::new(),
        blob: Vec::new(),
        dec: Decompressor::new(),
        cases: 0,
        rt_fail: 0,
        c_fail: 0,
    };

    for kind in kinds {
        for &n in sizes {
            let data = make(kind, n);
            for (lname, lvl) in &levels {
                let out = zenzstd::compress(&data, *lvl);
                h.record(format!("oneshot/{kind}/{n}/{lname}"), &data, &out);
            }
        }
    }

    // The streaming encoder buffers differently, so vary the write chunking
    // to move its internal boundaries.
    for kind in ["text", "zeros", "random", "binary2", "low15", "low16"] {
        for &n in &[0usize, 33, 1000, 131_073, 200_000] {
            let data = make(kind, n);
            for &wchunk in &[1usize, 7, 32, 4096, usize::MAX] {
                for (lname, lvl) in [
                    ("Fastest", CompressionLevel::Fastest),
                    ("Default", CompressionLevel::Default),
                    ("L11", CompressionLevel::Level(11)),
                ] {
                    let mut sink = Vec::new();
                    {
                        let mut enc = stream::Encoder::new(&mut sink, lvl);
                        let mut off = 0;
                        while off < data.len() {
                            let take = wchunk.min(data.len() - off);
                            enc.write_all(&data[off..off + take]).unwrap();
                            off += take;
                        }
                        enc.finish().unwrap();
                    }
                    let wl = if wchunk == usize::MAX {
                        "all".to_string()
                    } else {
                        wchunk.to_string()
                    };
                    h.record(format!("stream/{kind}/{n}/w{wl}/{lname}"), &data, &sink);
                }
            }
        }
    }

    // Raw dictionary: exercises dict-prefix match history.
    let dict = EncoderDictionary::new_raw(42, make("text", 8192));
    for kind in ["text", "zeros", "binary2", "low15"] {
        for &n in &[0usize, 33, 1000, 65536, 200_000] {
            let data = make(kind, n);
            for (lname, lvl) in [
                ("Fastest", CompressionLevel::Fastest),
                ("Default", CompressionLevel::Default),
                ("L11", CompressionLevel::Level(11)),
                ("L15", CompressionLevel::Level(15)),
            ] {
                let out = Compressor::new(lvl)
                    .with_dictionary(dict.clone())
                    .compress_to_vec(&data, Unstoppable)
                    .unwrap();
                h.record_no_roundtrip(format!("dict/{kind}/{n}/{lname}"), &out);
            }
        }
    }

    for (kind, data) in encoder_inputs::large_inputs() {
        for level in (-7..=-1).chain(1..=22) {
            record_large(&mut h, kind, level, &data);
        }
        for level in [1, 3, 15, 19] {
            let mut out = Vec::new();
            let mut encoder = stream::Encoder::new(&mut out, CompressionLevel::Level(level));
            encoder.write_all(&data).unwrap();
            encoder.finish().unwrap();
            h.record(format!("large/{kind}/L{level}/stream"), &data, &out);
        }
    }

    if let Some(manifest) = std::env::args_os().nth(2) {
        let manifest = Path::new(&manifest);
        let entries = std::fs::read_to_string(manifest)
            .unwrap_or_else(|error| panic!("read {}: {error}", manifest.display()));
        assert!(!entries.is_empty(), "empty witness manifest");
        for (index, line) in entries.lines().enumerate() {
            let (level, name) = line
                .split_once('\t')
                .unwrap_or_else(|| panic!("invalid witness manifest line {}", index + 1));
            let level = level.parse::<i32>().expect("invalid witness level");
            assert!((-131_072..=22).contains(&level), "invalid witness level");
            let path = manifest.parent().unwrap().join(name);
            let data = std::fs::read(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            record_large(&mut h, name, level, &data);
        }
    }

    std::fs::write(format!("{out_dir}/cases.tsv"), &h.tsv).unwrap();
    std::fs::write(format!("{out_dir}/all.bin"), &h.blob).unwrap();

    println!(
        "cases={} blob_bytes={} blob_fnv={:016x}",
        h.cases,
        h.blob.len(),
        fnv1a64(&h.blob)
    );
    println!(
        "roundtrip failures: zenzstd={} C-zstd={}",
        h.rt_fail, h.c_fail
    );
    println!("wrote {out_dir}/cases.tsv and {out_dir}/all.bin");

    if h.rt_fail != 0 || h.c_fail != 0 {
        std::process::exit(1);
    }
}

fn record_large(h: &mut Harness, kind: &str, level: i32, data: &[u8]) {
    for checksum in [false, true] {
        let mut compressor =
            Compressor::new(CompressionLevel::Level(level)).with_checksum(checksum);
        let frame = compressor.compress_to_vec(data, Unstoppable).unwrap();
        h.record(
            format!("large/{kind}/L{level}/checksum={checksum}"),
            data,
            &frame,
        );
    }
}
