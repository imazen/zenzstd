# Changelog

All notable changes to zenzstd are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); this crate is pre-1.0, so
breaking changes bump the minor version.

## [Unreleased]

### QUEUED BREAKING CHANGES
- None yet.

## [0.1.0] - 2026-12-03

Initial crates.io release of `zenzstd` — an unconditionally `#![forbid(unsafe_code)]`, `#![no_std] + alloc` pure-Rust Zstandard (RFC 8878) compressor and decompressor (originally derived from [`ruzstd`](https://crates.io/crates/ruzstd) for RFC 8878 frame/block parsing, with rewritten decode hot paths and a full levels `-131_072..=22` compressor).

### Added
- **Focused 3-module default API (`(root)`, `dict`, `stream`):**
  - Crate-root `zenzstd::compress(data, level)` and `zenzstd::decompress(data, max_output_size)` one-shot helpers plus `DEFAULT_DECODE_OUTPUT_CAP` (1 GiB).
  - Reusable `Compressor` (`compress`, `compress_into`, `compress_to_vec`, `compress_bound`, `with_level`, `with_checksum`, `with_dictionary`, `with_formatted_dictionary`, `set_formatted_dictionary`, `with_ldm`, `with_window_log`) and `Decompressor` (`decompress`, `decompress_into`, `decompress_to_vec`, `with_max_output_size`, `with_checksum_policy`, `with_dictionary`, `with_dictionary_bytes`, `add_dictionary`, `add_dictionary_bytes`).
  - Allocation-free, `#[non_exhaustive]` `CompressError`, `DecompressError`, `ChecksumPolicy`, and `DecompressOutcome` implementing `core::error::Error` in `no_std`.
  - Cooperative cancellation via `enough::Stop` (`Stop`, `StopReason`, and `Unstoppable` re-exported at crate root; also supported on `stream::Decoder`).
- **Full Zstandard compression engine (`-131_072..=22`):**
  - All 9 `libzstd` compression strategies (`Fast`, `DFast`, `Greedy`, `Lazy`, `Lazy2`, `BtLazy2`, `BtOpt`, `BtUltra`, `BtUltra2`), named presets (`Uncompressed`, `Fastest`, `Default`, `Better`, `Best`), and negative fast acceleration levels (`CompressionLevel::fast(accel)` / `Level(-131_072..=-1)` matching `libzstd --fast=N`).
  - Pure-Rust `#![no_std] + alloc` Long-Distance Matching (`with_ldm(true)` / `with_window_log(Some(10..=27))`) with 64-byte content-defined rolling hash and up to 128 MiB window.
  - SIMD 16/32/64-way row-hash match finding, generational O(1)-reset `MatchState`, zero-copy slice encoding, RFC 8878 `RLE_Mode` + Repeat-of-RLE sequence tables, `< 256 B` single-stream Huffman literals, and stride-43 fingerprint block splitting.
- **Pure-Rust `#![no_std] + alloc` dictionary training & handles (`zenzstd::dict`):**
  - `train_from_samples` and `train_from_samples_with_config` (`DictTrainConfig`, `DictTrainError`) producing deterministic RFC 8878 Section 5 formatted dictionaries (FastCover content selection + trained Huffman/FSE/repeat-offset tables) interoperable bidirectionally with C `libzstd`.
  - Symmetric `dict::EncoderDictionary` and `dict::DecoderDictionary` (`new_raw`, `from_formatted`, `id`, `content`, `offset_history`, `Clone`, `Debug`, private fields by default).
- **Streaming `std::io` module (`stream`, `std` feature):**
  - `stream::{encode_all, decode_all, decode_all_with_max, decode_all_unbounded, copy_encode, copy_decode, copy_decode_with_max, copy_decode_unbounded}` plus `stream::Encoder<W: Write>` and `stream::Decoder<R: Read>` (returning `std::io::Result`, enforcing the 1 GiB bomb cap and XXH64 checksum verification by default, with dictionary and `Stop` support).
- **Opt-in `ruzstd-compat` feature:**
  - Gates legacy `ruzstd`-compatible `decoding`, `encoding`, and `io` modules (`FrameDecoder`, `StreamingDecoder`, `FrameCompressor`, `decoding::errors`, `Dictionary::decode_dict`, `EncoderDictionary::parse`, and legacy public struct fields) behind `--features ruzstd-compat` (`default = ["std", "simd"]`; `hash` retained as a no-op compatibility feature).
- **Verification & benchmark harnesses:**
  - `tests/codec_api.rs`, `tests/dict_training.rs`, `tests/window_declaration.rs`, `tests/cancellation.rs`, `tests/count_match_parity.rs`, `tests/fuzz_regression.rs` (hard-gated regression seed replay), `examples/byte_identity.rs` (12,842-case C-interop hash verifier), `benches/peer_compare.rs` (`zenbench`), and 6 `cargo-fuzz` targets.

### Performance & Codegen
- **Safe decoder hot-path overhaul (`d1cca114`):**
  - Eliminated bounds checks in the fused sequence decode + execute loop via fixed-size 512/256-entry packed `u64` `PackedSeqTables` (`[u64; 512]`/`[u64; 256]`) and single-pass `FSECompressed` table builds.
  - Added 11-bit double-symbol (X2) 4-stream lockstep Huffman literal decoding (5 X2 lookups = up to 10 symbols per 64-bit refill per stream) with direct-to-slice decode, lazy `XxHash64` state reset, and specialized 1/2/4/8-byte RLE + short-offset overlap loops.
  - Matches C `libzstd 1.6.0` on 4 KiB steady-state decode and cuts the remaining single-threaded binary/source decode gap roughly in half while staying 100% `#![forbid(unsafe_code)]`.
- **Compact Linux x86_64 & WASM128 codegen:**
  - Collapsed the 6× `(MML, CHUNKS)` row-hash match-finder matrix (`compress_row_impl`: `186.8 KiB → 25.1 KiB` on Linux x86_64, `99.9 KiB → 15.8 KiB` on WASM128), collapsed 4× `const MML` Fast/DFast instantiations, factored non-generic `EntropyScratch`, pinned x86_64 autoversion to `v3`, and replaced `BTreeMap`/`slice::sort` monomorphizations with compact alternatives.
  - Reduced ThinLTO release library code by **38.1%–55.5%** on Linux x86_64 and **10.5%–40.2%** on `wasm32 +simd128` with zero throughput regression.

### Changed & Fixed
- **Unconditionally `#![forbid(unsafe_code)]`:** Removed dead `unsafe-decompress` and `unsafe-compress` Cargo features and unused `unsafe_ops.rs` module.
- **Public API & docs hygiene:** Shrunk default public API from 10 modules / 48 types to 3 modules / 13 types with zero private-in-public leaks, `Debug` on every public type, `Default` on `CompressionLevel`, and zero warnings across `rustdoc` (default, `--no-default-features`, `--all-features`, and nightly `--cfg docsrs`).
- **RFC 8878 conformance & interop fixes:**
  - Symmetric 128 MiB (`1 << 27`) decoder window cap across init and reset (#10).
  - Accurate `Window_Descriptor` frame-header declarations across one-shot, streaming, and dictionary encoders matching C `libzstd` (#9).
  - Fixed raw-dictionary BtLazy2 unsorted-chain DUBT traversal at levels 13–15 (#5).
  - Enforced `Block_Maximum_Size = min(Window_Size, 128 KiB)` for narrow windows (`window_log < 17`), fixed `StreamingDecoder` checksum verification, and fixed 32-bit/`wasm32` compilation for optional `dict_builder`.
  - Upgraded `archmage` / `magetypes` to `0.9.33`, `enough` to `0.4.5`, and removed Intel macOS from CI.
