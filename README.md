# <img src="https://raw.githubusercontent.com/imazen/zenzstd/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenzstd

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenzstd/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenzstd/actions/workflows/ci.yml)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zenzstd/blob/main/Cargo.toml)
[![fuzzing](https://img.shields.io/badge/fuzzing-continuous-0f766e?style=flat-square)](#license--support)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenzstd-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenzstd-light.svg">
    <img alt="Imazen-Supported zenzstd spec plate" src="https://www.imazen.io/badges/zenzstd.svg">
  </picture>
</a>

A pure-Rust [Zstandard](https://www.rfc-editor.org/rfc/rfc8878) (RFC 8878, Yann Collet) compressor and decompressor. `#![forbid(unsafe_code)]` by default and `no_std + alloc`, so it runs anywhere from servers to embedded targets to WebAssembly.

The decoder builds on the well-maintained [`ruzstd`](https://crates.io/crates/ruzstd) decoder (39M+ downloads). `zenzstd` adds a full compressor (fast negative levels through optimal-parse level 22), Long-Distance Matching (LDM), `no_std` dictionary training, `std::io` streaming encode/decode, cooperative cancellation, and optional SIMD acceleration via [archmage](https://crates.io/crates/archmage).

## Quick start

```toml
[dependencies]
zenzstd = "0.1.0"
```

Reuse a [`Compressor`](https://docs.rs/zenzstd/latest/zenzstd/struct.Compressor.html) and [`Decompressor`](https://docs.rs/zenzstd/latest/zenzstd/struct.Decompressor.html) across payloads to amortize hash-table and scratch allocations (works in both `std` and `no_std + alloc`):

```rust
use zenzstd::{CompressionLevel, Compressor, Decompressor, Unstoppable};

let data = b"the quick brown fox jumps over the lazy dog, again and again";

let mut compressor = Compressor::new(CompressionLevel::Default);
let compressed = compressor.compress_to_vec(data, Unstoppable).unwrap();

// `Decompressor` enforces a 1 GiB output-size cap and verifies RFC 8878 XXH64
// content checksums by default.
let mut decompressor = Decompressor::new().with_max_output_size(Some(64 * 1024));
let restored = decompressor.decompress_to_vec(&compressed, Unstoppable).unwrap();
assert_eq!(restored.as_slice(), data);
```

For zero-allocation steady-state hot loops, pass caller-owned buffers to `compressor.compress(input, &mut out_slice, stop)` / `compressor.compress_into(input, &mut vec, stop)` and `decompressor.decompress(input, &mut out_slice, stop)` / `decompressor.decompress_into(input, &mut vec, stop)`.

### One-shot & streaming `std::io` helpers (`std`)

The `stream` module mirrors the [`zstd`](https://crates.io/crates/zstd) crate's one-shot helpers (requires the default `std` feature):

```rust
use zenzstd::stream;

let compressed = stream::encode_all(&b"hello hello hello world"[..], 3).unwrap();
let original = stream::decode_all(&compressed[..]).unwrap();
assert_eq!(original.as_slice(), &b"hello hello hello world"[..]);

// Reader-to-writer variants:
// stream::copy_encode(source, &mut dest, 3)?;
// stream::copy_decode(compressed_reader, &mut dest)?;
```

For incremental `std::io::Write` / `std::io::Read` streaming:

```rust
use std::io::Write;
use zenzstd::encoding::{StreamingEncoder, CompressionLevel};

let mut output = Vec::new();
let mut encoder = StreamingEncoder::new(&mut output, CompressionLevel::Level(3));
encoder.write_all(b"streamed payload").unwrap();
encoder.finish().unwrap();
```

For incremental decoding, [`decoding::StreamingDecoder`](https://docs.rs/zenzstd/latest/zenzstd/decoding/struct.StreamingDecoder.html) implements `std::io::Read`.

## Compression levels & Long-Distance Matching (LDM)

`CompressionLevel` supports negative fast levels, named presets, and all standard numeric zstd levels (`-131_072..=22`):

| Preset / Constructor | zstd level | Notes |
|----------------------|-----------:|-------|
| `CompressionLevel::fast(n)` | `-n` | High-throughput fast acceleration (`libzstd --fast=N`, skips on misses) |
| `Uncompressed` | `0` | Raw block wrapped in a Zstandard frame |
| `Fastest` | `1` | Fast strategy |
| `Default` | `3` | DFast strategy (Zstandard default) |
| `Better` | `7` | SIMD 16-way row-hash Lazy strategy |
| `Best` | `11` | SIMD 64-way row-hash Lazy2 strategy |
| `Level(1..=22)` | `1..=22` | All 9 `libzstd` strategies (`Fast` through `BtUltra2`), round-trip fuzzed and verified bidirectionally against C `libzstd` |

For large inputs with distant duplicates (tarballs, logs, VM/database snapshots), enable **Long-Distance Matching** and an expanded window (up to 128 MiB, `window_log = 27`):

```rust
use zenzstd::{CompressionLevel, Compressor, Unstoppable};

let mut compressor = Compressor::new(CompressionLevel::Default)
    .with_ldm(true)
    .with_window_log(Some(27))
    .unwrap();
let _compressed = compressor.compress_to_vec(b"large repetitive payload", Unstoppable).unwrap();
```

## Decompression safety, checksums & cancellation

`Decompressor`, `stream::decode_all`, and `stream::copy_decode` apply a **1 GiB** output-size cap by default — a few KB of crafted RLE blocks can otherwise expand to terabytes — and verify RFC 8878 32-bit XXH64 content checksums whenever present:

- `Decompressor::with_max_output_size(Some(bytes))` / `None` (trusted input only).
- `Decompressor::with_checksum_policy(ChecksumPolicy::Verify | ChecksumPolicy::Ignore)`.
- `stream::decode_all_with_max` / `copy_decode_with_max`, or `*_unbounded` for trusted input; `StreamingDecoder::set_max_output_size`.
- Cooperative cancellation via [`enough::Stop`](https://crates.io/crates/enough): passed directly to every `Compressor` and `Decompressor` call (pass `Unstoppable` when unused), or installed on `FrameDecoder::set_stop` / `with_stop` and `StreamingDecoder::set_stop` (polled once per Zstandard block).

## Dictionaries (`no_std + alloc`)

`zenzstd::dict::train_from_samples` trains standard RFC 8878 formatted Zstandard dictionaries in pure `#![forbid(unsafe_code)]`, `#![no_std] + alloc` Rust (interoperable both directions with C `libzstd`). Register with `Compressor::with_dictionary` / `EncoderDictionary::from_formatted` and `Decompressor::add_dictionary_bytes` (or `decoding::decode_with_dict` / `FrameDecoder::add_dict_bytes`).

## Features

| Feature | Default | Description |
|---------|:-------:|-------------|
| `std` | yes | `std::io` traits, `StreamingEncoder`/`StreamingDecoder`, and the `stream` module |
| `hash` | yes | Compatibility no-op; RFC 8878 XXH64 checksums are always compiled (zero deps) |
| `simd` | yes | Runtime-dispatched AVX2/BMI2, NEON, and WASM128 acceleration via [archmage](https://crates.io/crates/archmage) / [magetypes](https://crates.io/crates/magetypes) |
| `dict_builder` | no | Legacy ruzstd dictionary trainer (`dictionary` module; pulls in `fastrand`; implies `std`). Prefer the zero-dep `no_std` `dict` module. |
| `unsafe-decompress` | no | Unchecked indexing in decode hot paths |
| `unsafe-compress` | no | Unchecked indexing in encode hot paths (reserved) |
| `fuzz_exports` | no | Exposes FSE/Huffman internals for fuzz targets |

For `no_std`, disable default features (optionally re-enabling `simd`):

```toml
[dependencies]
zenzstd = { version = "0.1.0", default-features = false, features = ["simd"] }
```

## Safety

By default the crate is `#![forbid(unsafe_code)]`. Enabling `unsafe-decompress` or `unsafe-compress` switches it to `#![deny(unsafe_code)]`, with `unsafe` permitted only inside small, documented `unsafe_ops` modules in the hot paths. The safe-by-default build is the one fuzzed and tested in CI.

<!-- crates.io:skip-start -->
## Benchmarks

`zenzstd` ships comparison harnesses against the reference C implementation ([`zstd`](https://crates.io/crates/zstd) / `libzstd`), the pure-Rust `#![forbid(unsafe_code)]` peer [`mzstd`](https://crates.io/crates/mzstd), and upstream [`ruzstd`](https://crates.io/crates/ruzstd). Results are machine-specific — reproduce on your own hardware:

```sh
cargo bench --bench peer_compare --features simd      # zenbench: steady-state vs C libzstd & mzstd
cargo bench --bench compress_compare --features simd  # zenbench: synthetic ratio + encode + decode
cargo run --release --example compare --features simd # quick table across levels and datasets
```

Across levels `-5..=19`, `zenzstd` achieves near-parity compression ratios with reference `libzstd` and steady-state `#![forbid(unsafe_code)]` encode/decode throughput competitive with both C `libzstd` and `mzstd`, while keeping Linux x86_64 and `wasm32 +simd128` codegen compact. Methodology, pinned peer versions, and exact repro commands live in **[benchmarks/README.md](https://github.com/imazen/zenzstd/blob/main/benchmarks/README.md)**.
<!-- crates.io:skip-end -->

## Fuzzing

Six `cargo-fuzz` targets cover decode, round-trip (levels 0-22), streaming, dictionary, FSE, and Huffman paths:

```bash
cargo +nightly fuzz run fuzz_decode
cargo +nightly fuzz run fuzz_roundtrip
cargo +nightly fuzz run fuzz_streaming_roundtrip
```

## Minimum supported Rust version

zenzstd builds on Rust **1.89** and newer. Bumping the MSRV is treated as a minor-version change while the crate is pre-1.0.

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

MIT. A fork of [`ruzstd`](https://github.com/KillingSpark/zstd-rs) by Moritz Borcherding, extended with full compression. See [LICENSE](https://github.com/imazen/zenzstd/blob/main/LICENSE).

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · **zenzstd** · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
