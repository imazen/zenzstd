# <img src="https://raw.githubusercontent.com/imazen/zenzstd/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenzstd

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenzstd/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenzstd/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenzstd?style=flat-square)](https://crates.io/crates/zenzstd)
[![docs.rs](https://img.shields.io/docsrs/zenzstd/latest?style=flat-square)](https://docs.rs/zenzstd/latest/zenzstd/)
[![deps.rs](https://deps.rs/crate/zenzstd/latest/status.svg?style=flat-square)](https://deps.rs/repo/github/imazen/zenzstd)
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

A fast, full-featured pure-Rust [Zstandard](https://www.rfc-editor.org/rfc/rfc8878) (RFC 8878, Yann Collet) compressor and decompressor — built as a zero-C alternative to `libzstd` when you want C-class compression ratios and throughput without a C toolchain, FFI, or `unsafe`.

- **C-class speed & ratios:** Full encoder across all 9 `libzstd` strategies (negative fast levels `-131_072..=-1` through optimal-parse level `22`), matching C `libzstd 1.6.0` compression ratios (`0.96×–1.01×` C size) while running within ~3–10% of C `libzstd` on steady-state encode and matching or beating C `libzstd` on small payloads and Apple Silicon ARM64.
- **Complete codec feature set:** Long-Distance Matching (LDM, up to 128 MiB window), deterministic RFC 8878 dictionary training ([`dict::train_from_samples`](https://docs.rs/zenzstd/latest/zenzstd/dict/fn.train_from_samples.html), bidirectionally interoperable with C `libzstd`) with pre-hashed dictionary match caching, reusable zero-allocation steady-state `Compressor`/`Decompressor`, and `zstd::stream`-style `std::io` streaming.
- **Safe defaults for untrusted input:** 1 GiB decompression-bomb cap and RFC 8878 XXH64 content checksum verification enabled by default, plus per-block cooperative cancellation (`enough::Stop`).
- **Compact & portable:** Runtime-dispatched SIMD (AVX2/BMI2, NEON, WASM128) with compact native and WebAssembly codegen; unconditionally `#![forbid(unsafe_code)]`, `#![no_std] + alloc`, MSRV 1.89, running on x86_64, aarch64, i686, and `wasm32`.

Originally forked from Moritz Borcherding's well-maintained [`ruzstd`](https://crates.io/crates/ruzstd) for RFC 8878 frame, block, and bitstream parsing (~25% of `src/` still traces to that foundation; ~75% new/rewritten decode hot paths, full compressor, LDM, and dictionary trainer).

## Status

- **Production-tested codec core, pre-1.0 evolving API:** Bidirectionally verified against reference C `libzstd` across compression levels `-131_072..=22`, dictionaries, LDM, multi-frame streams, and the RFC 8878 decode corpus, backed by 6 continuous `cargo-fuzz` targets.
- **Not yet supported:** Built-in multi-threaded single-frame compression (both `Compressor` and `Decompressor` are `Send + Sync` so callers can parallelize across independent payloads).

## Quick start

```toml
[dependencies]
zenzstd = "0.2.0"
```

For isolated in-memory calls, use the crate-root [`compress`](https://docs.rs/zenzstd/latest/zenzstd/fn.compress.html) and [`decompress`](https://docs.rs/zenzstd/latest/zenzstd/fn.decompress.html) helpers (works in both `std` and `no_std + alloc`):

```rust
use zenzstd::CompressionLevel;

let data = b"the quick brown fox jumps over the lazy dog, again and again";
let compressed = zenzstd::compress(data, CompressionLevel::Default);
let restored = zenzstd::decompress(&compressed, 64 * 1024).unwrap();
assert_eq!(restored.as_slice(), data);
```

Reuse a [`Compressor`](https://docs.rs/zenzstd/latest/zenzstd/struct.Compressor.html) and [`Decompressor`](https://docs.rs/zenzstd/latest/zenzstd/struct.Decompressor.html) across payloads to amortize match-finder and scratch allocations (zero-allocation steady state via `compress`/`compress_into` and `decompress`/`decompress_into`):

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

### Streaming `std::io` helpers (`std` feature)

The [`stream`](https://docs.rs/zenzstd/latest/zenzstd/stream/index.html) module mirrors the [`zstd`](https://crates.io/crates/zstd) crate's `std::io` helpers and provides incremental `Encoder` (`Write`) and `Decoder` (`Read`):

```rust
use std::io::{Read, Write};
use zenzstd::CompressionLevel;
use zenzstd::stream::{self, Decoder, Encoder};

// One-shot Reader/Writer helpers
let compressed = stream::encode_all(&b"hello hello hello world"[..], 3).unwrap();
let original = stream::decode_all(&compressed[..]).unwrap();
assert_eq!(original.as_slice(), &b"hello hello hello world"[..]);

// Incremental Write / Read streaming
let mut output = Vec::new();
let mut encoder = Encoder::new(&mut output, CompressionLevel::Default);
encoder.write_all(b"streamed payload").unwrap();
encoder.finish().unwrap();

let mut decoder = Decoder::new(output.as_slice()).unwrap();
let mut restored = Vec::new();
decoder.read_to_end(&mut restored).unwrap();
assert_eq!(restored, b"streamed payload");
```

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
| `Level(1..=22)` | `1..=22` | All 9 `libzstd` strategies (`Fast` through `BtUltra2`), verified bidirectionally against C `libzstd` |

For large inputs with distant duplicates (tarballs, logs, VM/database snapshots), enable **Long-Distance Matching** and an expanded window (up to 128 MiB, `window_log = 27`):

```rust
use zenzstd::{CompressionLevel, Compressor, Unstoppable};

let mut compressor = Compressor::new(CompressionLevel::Default)
    .with_ldm(true)
    .with_window_log(Some(27));
let _compressed = compressor.compress_to_vec(b"large repetitive payload", Unstoppable).unwrap();
```

## Decompression safety, checksums & cancellation

`Decompressor`, `stream::Decoder`, `stream::decode_all`, and `stream::copy_decode` apply a **1 GiB** output-size cap (`DEFAULT_DECODE_OUTPUT_CAP`) by default — a few KB of crafted RLE blocks can otherwise expand to terabytes — and verify RFC 8878 32-bit XXH64 content checksums whenever present:

- `Decompressor::with_max_output_size(Some(bytes))` / `None` (trusted input only).
- `Decompressor::with_checksum_policy(ChecksumPolicy::Verify | ChecksumPolicy::Ignore)`.
- `stream::decode_all_with_max` / `copy_decode_with_max`, or `*_unbounded` for trusted input; `stream::Decoder::with_max_output_size`.
- Cooperative cancellation via [`enough::Stop`](https://crates.io/crates/enough): passed directly to every `Compressor` and `Decompressor` call (pass `Unstoppable` when unused), or installed on `stream::Decoder::with_stop` / `set_stop` (polled once per Zstandard block).

## Dictionaries

[`zenzstd::dict::train_from_samples`](https://docs.rs/zenzstd/latest/zenzstd/dict/fn.train_from_samples.html) trains deterministic RFC 8878 formatted Zstandard dictionaries in pure Rust (interoperable both directions with C `libzstd`, zero extra dependencies, works in `no_std + alloc`). Attach them via `Compressor::with_formatted_dictionary` / `dict::EncoderDictionary` and `Decompressor::with_dictionary_bytes` / `dict::DecoderDictionary` (or `stream::Encoder::with_dictionary` / `stream::Decoder::with_dictionary_bytes`).

## Features

| Feature | Default | Description |
|---------|:-------:|-------------|
| `std` | yes | `std::io` streaming (`stream` module: `Encoder`, `Decoder`, `encode_all`, `decode_all`, `copy_encode`, `copy_decode`) |
| `simd` | yes | Runtime-dispatched AVX2/BMI2, NEON, and WASM128 acceleration via [archmage](https://crates.io/crates/archmage) / [magetypes](https://crates.io/crates/magetypes) |

RFC 8878 XXH64 content checksums and `#![no_std]` dictionary training ([`dict`](https://docs.rs/zenzstd/latest/zenzstd/dict/index.html)) are always compiled with zero extra dependencies.

For `no_std + alloc`, disable default features (optionally re-enabling `simd`):

```toml
[dependencies]
zenzstd = { version = "0.2.0", default-features = false, features = ["simd"] }
```

## Safety & Supply Chain

The entire `zenzstd` crate is unconditionally `#![forbid(unsafe_code)]` — zero `unsafe` blocks in compression, decompression, dictionary training, or streaming.

### Production Supply Chain

100% Imazen direct `[dependencies]` (3 direct, 8 transitive total; dev/test/bench dependencies excluded):

- **Always (`no_std + alloc`):** [`enough`](https://crates.io/crates/enough) (`0.4`, zero-dep cooperative cancellation trait; `#![forbid(unsafe_code)]`).
- **Optional (`simd`, default on):** [`archmage`](https://crates.io/crates/archmage) and [`magetypes`](https://crates.io/crates/magetypes) (Imazen token-gated runtime SIMD dispatch; never exposed in `zenzstd`'s public API).
- Zero C dependencies, zero build scripts in `zenzstd`, zero third-party direct `[dependencies]`.

<!-- crates.io:skip-start -->
## Benchmarks

`zenzstd` ships comparison harnesses against the reference C implementation ([`zstd`](https://crates.io/crates/zstd) / `libzstd`), the pure-Rust `#![forbid(unsafe_code)]` peer [`mzstd`](https://crates.io/crates/mzstd), and upstream [`ruzstd`](https://crates.io/crates/ruzstd). Results are machine-specific — reproduce on your own hardware:

```sh
cargo bench --bench peer_compare --features simd      # zenbench: steady-state vs C libzstd & mzstd
cargo bench --bench compress_compare --features simd  # zenbench: synthetic ratio + encode + decode
cargo run --release --example compare --features simd # quick table across levels and datasets
```

Across levels `-5..=19`, `zenzstd` matches reference `libzstd 1.6.0` compression ratios (`0.96×–1.01×` C size) and reaches within ~3–10% of C `libzstd` on steady-state encode (matching or beating C on 4 KiB payloads and on Apple Silicon ARM64), staying competitive with both C `libzstd` and pure-Rust peer [`mzstd`](https://crates.io/crates/mzstd) while keeping Linux x86_64 and `wasm32 +simd128` codegen compact. Methodology, pinned peer versions, and exact repro commands live in **[benchmarks/README.md](https://github.com/imazen/zenzstd/blob/main/benchmarks/README.md)**.
<!-- crates.io:skip-end -->

## Fuzzing

Six `cargo-fuzz` targets cover decode, round-trip (levels 0-22), streaming, dictionary, FSE, and Huffman paths:

```bash
cargo +nightly fuzz run fuzz_decode
cargo +nightly fuzz run fuzz_roundtrip
cargo +nightly fuzz run fuzz_streaming_roundtrip
```

## Minimum supported Rust version

`zenzstd` builds on Rust **1.89** and newer. Bumping the MSRV is treated as a minor-version change while the crate is pre-1.0.

## AI-Generated Code Notice

Developed with AI coding assistance. Not all code has been manually line-reviewed; review critical paths before production use.

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

MIT. Originally derived from [`ruzstd`](https://github.com/KillingSpark/zstd-rs) by Moritz Borcherding; see [LICENSE](https://github.com/imazen/zenzstd/blob/main/LICENSE).

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] |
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
