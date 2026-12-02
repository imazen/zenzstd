# zenzstd [![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenzstd/ci.yml?style=flat-square&label=CI)](https://github.com/imazen/zenzstd/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/zenzstd?style=flat-square)](https://crates.io/crates/zenzstd) [![lib.rs](https://img.shields.io/crates/v/zenzstd?style=flat-square&label=lib.rs&color=blue)](https://lib.rs/crates/zenzstd) [![docs.rs](https://img.shields.io/docsrs/zenzstd?style=flat-square)](https://docs.rs/zenzstd) [![MSRV](https://img.shields.io/badge/MSRV-1.89-blue?style=flat-square)](#minimum-supported-rust-version) [![license](https://img.shields.io/crates/l/zenzstd?style=flat-square)](#license)

A pure-Rust [Zstandard](https://www.rfc-editor.org/rfc/rfc8878) (RFC 8878, Yann Collet) compressor and decompressor. `#![forbid(unsafe_code)]` by default and `no_std + alloc`, so it runs anywhere from servers to embedded targets to WebAssembly.

The decoder builds on the well-maintained [`ruzstd`](https://crates.io/crates/ruzstd) decoder (39M+ downloads). `zenzstd` adds a full compressor (levels 1-22), `std::io` streaming encode/decode, dictionary support, and optional SIMD acceleration via [archmage](https://crates.io/crates/archmage).

## Quick start

```toml
[dependencies]
zenzstd = "0.1.0"
```

The one-shot helpers compress or decompress a whole buffer in a single call (available with or without `std`):

```rust
use zenzstd::CompressionLevel;

let data: &[u8] = b"the quick brown fox jumps over the lazy dog, again and again";

// Compress at level 3 (Zstandard's default).
let compressed = zenzstd::compress(data, CompressionLevel::Default);

// Decompress with a mandatory output ceiling. A zstd frame carries an
// attacker-controlled content size, so `decompress` always caps output — here
// at 64 KiB — and returns a `DecompressError` rather than allocating
// unbounded memory. Pass `usize::MAX` only for fully trusted input.
let restored = zenzstd::decompress(&compressed, 64 * 1024).unwrap();
assert_eq!(restored, data);
```

`decompress` handles single frames, concatenated multi-frame streams, and
RFC 8878 skippable frames, verifies 32-bit XXH64 content checksums, and checks
declared `Frame_Content_Size` against actual output. For cooperative
cancellation, use `zenzstd::decompress_with_stop(&compressed, cap, &stop)`.

`DecompressError` distinguishes five failure modes: `InvalidInput` (empty input
or invalid frame header), `OutputSizeExceeded` (declared or decoded output
exceeded `max_output_size`), `ChecksumMismatch` (XXH64 checksum did not match),
`Decompressor` (corrupt or truncated block data), and `Cancelled` (stop token
triggered). It implements `Display` and `core::error::Error` unconditionally
(including in `no_std`).

For `std::io` readers and writers, the `stream` module mirrors the `zstd` crate's helpers (requires the default `std` feature):

```rust
use zenzstd::stream;

// Compress a byte slice at level 3 (Zstandard's default level).
let compressed = stream::encode_all(&b"hello hello hello world"[..], 3).unwrap();

// Decompress. `decode_all` applies a 1 GiB output-size cap to guard against
// decompression bombs; use `decode_all_unbounded` for fully trusted input.
let original = stream::decode_all(&compressed[..]).unwrap();
assert_eq!(original.as_slice(), &b"hello hello hello world"[..]);

// Reader-to-writer variants, also `zstd`-crate compatible:
// stream::copy_encode(source, &mut dest, 3)?;
// stream::copy_decode(compressed_reader, &mut dest)?;
```

### Low-level / `no_std`

Without `std`, use the buffer-oriented API directly:

```rust
use zenzstd::encoding::{compress_to_vec, CompressionLevel};
use zenzstd::decoding::FrameDecoder;

let data = b"the quick brown fox the quick brown fox";
let compressed = compress_to_vec(&data[..], CompressionLevel::Default);

// `decode_all_to_vec` writes into the vector's spare capacity and never
// reallocates, so reserve enough room up front.
let mut decoder = FrameDecoder::new();
let mut out = Vec::with_capacity(data.len() + 4096);
decoder.decode_all_to_vec(&compressed, &mut out).unwrap();
assert_eq!(out.as_slice(), &data[..]);
```

### Streaming encode (`std`)

```rust
use std::io::Write;
use zenzstd::encoding::{StreamingEncoder, CompressionLevel};

let mut output = Vec::new();
let mut encoder = StreamingEncoder::new(&mut output, CompressionLevel::Level(3));
encoder.write_all(b"streamed payload").unwrap();
encoder.finish().unwrap();
```

For incremental decoding, [`decoding::StreamingDecoder`](https://docs.rs/zenzstd/latest/zenzstd/decoding/struct.StreamingDecoder.html) implements `std::io::Read`.

## Compression levels

`CompressionLevel` maps named presets onto numeric zstd levels, or you can pass an explicit `Level(1..=22)`:

| Preset | zstd level | Status |
|--------|-----------:|--------|
| `Uncompressed` | 0 | raw block, wrapped in a Zstandard frame |
| `Fastest` | 1 | stable |
| `Default` | 3 | stable (used when no level is given) |
| `Better` | 7 | stable |
| `Best` | 11 | stable |
| `Level(1..=15)` | 1-15 | stable — round-trip fuzzed; output verified decodable by the reference C `zstd` library |
| `Level(16..=22)` | 16-22 | experimental — see note below |

**Levels 16-22 are experimental.** The optimal-parse match finder (BtOpt/BtUltra) has a known, data-dependent corruption bug at these levels, so they are excluded from round-trip fuzzing and not yet recommended for production. Use levels 1-15 today; level 3 is the default. The **decoder** handles valid Zstandard streams at all levels (verified against C `zstd` output for levels 1-22).

## Decompression safety

`stream::decode_all` and `stream::copy_decode` apply a 1 GiB output-size cap by default — a few KB of crafted RLE blocks can otherwise expand to terabytes. For other policies:

- `decode_all_with_max(reader, Some(bytes))` / `copy_decode_with_max(...)` — custom cap.
- `decode_all_unbounded(reader)` / `copy_decode_unbounded(...)` — no cap (trusted input only).
- On `StreamingDecoder`, `set_max_output_size(Some(bytes))`.

## Features

| Feature | Default | Description |
|---------|:-------:|-------------|
| `std` | yes | `std::io` traits, `StreamingEncoder`/`StreamingDecoder`, and the `stream` module |
| `hash` | yes | XXH64 content checksums in frames |
| `simd` | yes | AVX2/BMI2 acceleration via [archmage](https://crates.io/crates/archmage) / [magetypes](https://crates.io/crates/magetypes) (`#[autoversion]` on hot loops) |
| `dict_builder` | no | Dictionary training from sample data (pulls in `fastrand`; implies `std`) |
| `unsafe-decompress` | no | Unchecked indexing in decode hot paths |
| `unsafe-compress` | no | Unchecked indexing in encode hot paths (reserved) |
| `fuzz_exports` | no | Exposes FSE/Huffman internals for fuzz targets |

For `no_std`, disable default features and re-enable what you need:

```toml
[dependencies]
zenzstd = { version = "0.1.0", default-features = false, features = ["hash"] }
```

## Safety

By default the crate is `#![forbid(unsafe_code)]`. Enabling `unsafe-decompress` or `unsafe-compress` switches it to `#![deny(unsafe_code)]`, with `unsafe` permitted only inside small, documented `unsafe_ops` modules in the hot paths. The safe-by-default build is the one fuzzed and tested in CI.

<!-- crates.io:skip-start -->
## Benchmarks

zenzstd ships two comparison harnesses against the reference C library (`zstd` crate, bundled libzstd) and upstream [`ruzstd`](https://crates.io/crates/ruzstd). Results are machine-specific — reproduce on your own hardware:

```sh
cargo bench --bench compress_compare    # zenbench: ratio + encode + decode vs C zstd
cargo run --release --example compare   # quick table across levels and datasets
```

At levels 1-15 the encoder is competitive with the reference library on compression ratio while trading encode speed for memory safety; the decoder (built on ruzstd) is competitive with C `zstd` on typical inputs. Methodology, environment, pinned competitor versions, and exact repro commands live in **[benchmarks/README.md](https://github.com/imazen/zenzstd/blob/main/benchmarks/README.md)**. No fixed throughput numbers are published here because they vary by CPU; run the harness for figures on your machine.
<!-- crates.io:skip-end -->

## Fuzzing

Six `cargo-fuzz` targets cover decode, round-trip, streaming, dictionary, FSE, and Huffman paths (round-trip fuzzing is restricted to levels 0-15 while 16-22 are experimental):

```bash
cargo +nightly fuzz run fuzz_decode
cargo +nightly fuzz run fuzz_roundtrip
cargo +nightly fuzz run fuzz_streaming_roundtrip
```

## Minimum supported Rust version

zenzstd builds on Rust **1.89** and newer. Bumping the MSRV is treated as a minor-version change while the crate is pre-1.0.

## License

MIT. A fork of [`ruzstd`](https://github.com/KillingSpark/zstd-rs) by Moritz Borcherding, extended with full compression. See [LICENSE](https://github.com/imazen/zenzstd/blob/main/LICENSE).

## Image tech I maintain

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [heic] · [zentiff] · [zenpdf] · [zensvg] · [zenjp2] · [zenraw] · [ultrahdr] |
| Codec internals | [zenrav1e] · [rav1d-safe] · [zenravif] · [zenavif-parse] · [zenavif-serialize] |
| Compression | [zenflate] · [zenzop] · **zenzstd** |
| Processing | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] |
| Pixels & color | [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] |
| Pipeline & framework | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zentract] |
| Metrics | [zensim] · [fast-ssim2] · [butteraugli] · [zenmetrics] · [resamplescope-rs] |
| Pickers & ML | [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] |
| Test corpora | [codec-corpus] · [imazen-26] |
| Products | [Imageflow] image engine ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) |

<sub>¹ pure-Rust, `#![forbid(unsafe_code)]` codecs, as of 2026</sub>

### General Rust awesomeness

[zenbench] · [archmage] · [magetypes] · [enough] · [whereat] · [cargo-copter] · [zenutils]

[Open source](https://www.imazen.io/open-source) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[heic]: https://github.com/imazen/heic
[zentiff]: https://github.com/imazen/zenextras
[zenpdf]: https://github.com/imazen/zenextras
[zensvg]: https://github.com/imazen/zenextras
[zenjp2]: https://github.com/imazen/zenextras
[zenraw]: https://github.com/imazen/zenraw
[ultrahdr]: https://github.com/imazen/ultrahdr
[zenrav1e]: https://github.com/imazen/zenrav1e
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenravif]: https://github.com/imazen/cavif-rs
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenflate]: https://github.com/imazen/zenflate
[zenzop]: https://github.com/imazen/zenzop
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
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zentract]: https://github.com/imazen/zentract
[zensim]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenmetrics]: https://github.com/imazen/zenmetrics
[resamplescope-rs]: https://github.com/imazen/resamplescope-rs
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[codec-corpus]: https://github.com/imazen/codec-corpus
[imazen-26]: https://github.com/imazen/imazen-26
[zenbench]: https://github.com/imazen/zenbench
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[whereat]: https://github.com/lilith/whereat
[cargo-copter]: https://github.com/imazen/cargo-copter
[zenutils]: https://github.com/imazen/zenutils
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
