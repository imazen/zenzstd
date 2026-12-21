# Changelog

[![commits since latest](https://img.shields.io/github/commits-since/imazen/zenzstd/latest?style=flat-square)](https://github.com/imazen/zenzstd/releases)

All notable changes to zenzstd are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); this crate is pre-1.0, so
breaking changes bump the minor version.

## [Unreleased]

### QUEUED BREAKING CHANGES
- None yet.

## [0.2.5] - 2026-12-21

### Fixed

- **Debug-mode panic on corrupt Huffman literals:** a corrupted frame could fill the literal output while 64 or more bits of the Huffman stream were still unread. The tail decoders then computed `64 - bits_rem` and panicked with `attempt to subtract with overflow` under `overflow-checks` (debug builds, `cargo test`, `cargo llvm-cov`). Both the 1-stream tail (`drain_stream_tail_inline`) and the 4-stream tail (`load_final_under64`) now return `BitstreamReadMismatch` instead. Release builds were not affected: they wrapped and then returned the same error. Valid streams decode exactly as before.

### Tests

- Added unit regressions for 64, 65, 72, 127 and 128 unread bits on both tail paths, plus `tests/literal_mutation_sweep.rs`, which feeds byte-flipped and truncated frames with 1-stream and 4-stream Huffman literals at levels 1, 3, 9 and 19 to the decoder and requires zero panics.

## [0.2.4] - 2026-12-14

### Added

- **Safe WebAssembly `simd128` small-offset sequence decode acceleration (`#![forbid(unsafe_code)]`, `#[attune]`):**
  - Added `fused_decode_execute_direct_in_window_wasm128` and `copy_match_small_offset_wild_wasm128` using `u8x16_swizzle` + `SMALL_OFF_SHUFFLE`/`SMALL_OFF_STEP` with `v128_load`/`v128_store` for overlapping matches (`offset 1..=15`).
  - Lifts V8 WASM128 decode throughput by **+3% to +11%** across raw, filtered, checksummed, dictionary, and UI frames (`+71 B` standalone `.wasm`, zero regressions; scalar 4-lane `u64` XXH64 retained to avoid emulated `i64x2.mul`).
  - Added exhaustive `test_streaming_matches_oneshot_all_lengths` coverage in `xxhash64`.

## [0.2.3] - 2026-12-13

Comprehensive line-by-line RFC 8878 and reference C `libzstd` audit resolving 10 confirmed encoder and decoder conformance bugs (`0.2.2` has been yanked), adding 5 defensive hardenings plus a debug-mode block sequence/repcode invariant verifier, and adding exhaustive zero-binary wire-format boundary, adversarial-regime, and differential fuzzing suites (#26). Zero public API changes (`196/196` semver checks pass vs `0.2.2`, zero `docs/public-api/` diff).

### Fixed
- **BinaryTree / DUBT sentinel collision and subtree clobber (`8e8b394`, `1b65e22`, #26):** Replaced `DUBT_UNSORTED_MARK = 1` with `u32::MAX` so 0-based live buffer position `1` never collides with the unsorted sentinel (or survives `BinaryTree::reduce`), and replaced `insert_dubt1` dummy-slot aliasing (`smaller_slot = larger_idx` / `larger_slot = smaller_idx`) with explicit termination guards so live BST subtrees are no longer zeroed on `candidate <= bt_low`. Improves total compressed output by `-11,086` bytes across the 55 affected `BinaryTree` cases in `examples/byte_identity` (13,097/13,152 cases bit-identical to `0.2.2`).
- **Out-of-window repcode emission in `try_repcodes` (`8e8b394`, #26):** Enforced `offset <= window_size` in `match_state::try_repcodes` (used by hash-chain and binary-tree match finders) so formatted dictionaries with large `offset_hist` entries paired with narrow `window_log` never emit out-of-window matches.
- **Zero `dict_id` frame header encoding & silent decode corruption (`8e8b394`, #26):** Omitted `Dictionary_ID` (`Dictionary_ID_Flag = 0`, 0 bytes) when `dict_id == 0` per RFC 8878 §3.1.1.1.1.6 and C `libzstd` `ZSTD_writeFrameHeader`, and fell back to a loaded `dict_id == 0` dictionary in `FrameDecoder` when a frame omits `Dictionary_ID` instead of silently decoding without the dictionary.
- **RFC 8878 reserved-bit validation (`8e8b394`, #26):** Rejected non-zero reserved bit 3 (`0x08`) of `Frame_Header_Descriptor` in both reader and slice header parsers (RFC 8878 §3.1.1.1.1.4) and non-zero reserved bits 1..0 of `Symbol_Compression_Modes` (RFC 8878 §3.1.1.3.2.1.1).
- **`Block_Maximum_Size = min(Window_Size, 128 KiB)` enforcement (`8e8b394`, #26):** Enforced `min(Window_Size, 128 KiB)` across block headers, literals `regenerated_size`, 0-sequence compressed blocks (closing a streaming >128 KiB RLE-literal gap), and sequence execution limits in both direct and streaming decode paths (RFC 8878 §3.1.1.2).
- **Formatted-dictionary repeat-offset validation (`8e8b394`, #26):** Rejected formatted dictionaries with repeat offsets `0` or `> dict_content.len()` per RFC 8878 §5 and C `libzstd` `ZSTD_loadDEntropy`.
- **Stale `SequencesHeader::modes` on 0-sequence headers (`8e8b394`, #26):** Cleared `self.modes = None` when parsing `[0x00]` and `[0x80, 0x00]` headers.
- **Streaming `DecodeBuffer::repeat_from_dict` output counter (`8e8b394`, #26):** Advanced `total_output_counter` on pure-dictionary matches so window-bound dictionary checks stay accurate.
- **Defensive hardenings (`8e8b394`, #26):** Guarded `BitWriter::write_bits_64_cold` against `bits >> 64` shift overflow and tightened its `bits.ilog2() < num_bits` debug assert; rejected `< 10`-byte inputs cleanly in `HuffmanEncoder::try_encode4x_with_scratch`; clamped `FrameHeader` window exponent to `<= 31`; reported `ContentSizeMismatch` instead of `InsufficientSpace` when a frame overflows declared `Frame_Content_Size` on an exact-sized slice; and added a `#[cfg(debug_assertions)]` block sequence/repcode invariant verifier in `encoding::levels::zstd_levels`.

### Testing & Fuzzing
- Added zero-binary deterministic reproducers for all 10 bugs plus internal wire-header/table boundary tests (`src/tests/ref_audit_unit.rs`, `tests/ref_audit_repros.rs`, `8e8b394`, #26).
- Added `tests/wire_format_boundaries.rs` (bidirectional C `libzstd` verification of FCS widths, `window_log` 10..=27 + mantissas 0..=7, `dict_id` 0..=`u32::MAX`, all 16 skippable frame magics + empty frames, block headers, 1..5-byte literals headers & modes, sequence counts `0..=43,689` + `Repeat` persistence, and extreme FSE/Huff0 distributions) (`5852f3b`, #26).
- Added `tests/adversarial_regimes.rs` covering all 9 strategies (`-131_072..=22` + `Fastest`) × all 4 size tables across high sequence density (`>= 32,512` / `>= 32,768` at `min_match == 3` & `4`), `Compressed ↔ Raw ↔ RLE` repcode transitions, exact block/size-table boundaries, 128 KiB literal/max-match extremes, zero-litlen repcode chains, narrow `window_log` wraparound & `BinaryTree::reduce`, LDM, 1-byte streaming flushes with dicts, and multi-frame reuse, cross-checked against both `zenzstd` and C `libzstd` (`5852f3b`, #26).
- Upgraded `fuzz_multiblock_roundtrip`, `fuzz_roundtrip`, `fuzz_streaming_roundtrip`, and `fuzz_dict_roundtrip` with structured adversarial payload generators, formatted dictionaries (including `dict_id == 0`), mid-stream flushes, 2-frame reuse, and C `libzstd` differential oracle checks (`34f3048`, #26).

## [0.2.2] - 2026-12-13

Critical correctness patch fixing RFC 8878 `Number_of_Sequences` frame corruption on compressed blocks with `>= 32,512` sequences (`0.2.1` has been yanked), plus a defensive `lit_length_price` block-maximum guard and expanded multi-block round-trip regression coverage. Zero public API changes (`202/202` semver checks pass vs `0.2.1`).

### Fixed
- **RFC 8878 §3.1.1.3.2.1 `Number_of_Sequences` frame corruption for `>= 32,512` sequences (`a230be0`, #25):**
  - Narrowed the 2-byte sequence-count match arm in `encoding::blocks::compressed::encode_seqnum` from `128..=0x7FFF` to `128..=0x7EFF` (`32,511`). Previously, counts in `0x7F00..=0x7FFF` (`32,512..=32,767`) emitted leading byte `0xFF` with only one trailing byte, colliding with RFC 8878's 3-byte sentinel and misaligning the sequence header by 1 byte.
  - Fixed the 3-byte encoding for counts `>= 0x8000` (`32,768..=98,047`) to emit `(seqnum - 0x7F00)` in little-endian byte order (`[0xFF, lower, upper]`) rather than big-endian (`[0xFF, upper, lower]`), matching RFC 8878, C `libzstd`, and `SequencesHeader::parse_from_header`.
  - Affects any 128 KiB compressed block emitting `>= 32,512` sequences (primarily `BtUltra` / `BtUltra2` with `min_match == 3`: L18–L22 on `> 256 KiB` inputs and L14–L22 on `<= 256 KiB` inputs; also reachable with `min_match == 4` at L13–L22). Blocks with `< 32,512` sequences are bit-identical to `0.2.1`.
- **Defensive `lit_length_price` upper-bound guard (`a230be0`, #25):** Guarded `lit_length >= 131_072` (`ZSTD_BLOCKSIZE_MAX`) in `OptState::lit_length_price` to match C `libzstd`'s `ZSTD_litLengthPrice`, preventing an out-of-bounds index into `LL_BITS[..36]` when evaluating a full-block literal run.

### Testing
- Added five deterministic, zero-binary regression tests covering exhaustive `1..=98,047` `encode_seqnum` RFC 8878 round-trip, direct compressed-block C `libzstd` interop across `32,511..=43,690` sequences, the `lit_length_price` `131_072` guard, end-to-end `0x7F00..=0x7FFF` and `>= 0x8000` blocks across L1–L22 (streaming + raw/formatted dictionaries), and an all-size-table property sweep (`<= 16 KiB` through multi-block `> 256 KiB`) verified against both `zenzstd` and C `libzstd` (`a230be0`, #25).
- Added five deterministic 1 MiB regression inputs (Raw-fallback, near repeats at two distances, two noisy 16-bit image planes) across levels `-7..=22` and named presets (checksums on/off), plus strict manifest-replay verification in `examples/byte_identity.rs` (`a1afdf4`, #24).

## [0.2.1] - 2026-12-10

Critical correctness patch fixing silent data corruption on Raw-block fallback across all compression levels (`0.2.0` has been yanked), alongside five additional encoder edge-case fixes and differential C `libzstd` fuzzing hardening. Zero public API changes (`196/196` semver checks pass vs `0.2.0`).

### Fixed
- **Silent data corruption on Raw-block fallback (all levels `-131_072..=22`):** Roll back `MatchState::rep_offsets` whenever a block falls back to `BlockType::Raw` in `compress_level_slice`, `compress_level_slice_ldm`, and `compress_level`. Per RFC 8878, Raw blocks do not modify `Repeated_Offset1/2/3`; previously, a subsequent `Compressed` block could emit repcodes referencing discarded offsets from the Raw block, producing syntactically valid frames with silently corrupted output.
- **L13+ post-match sequence splitting Raw-block fallback repcode desync:** Track simulated vs emitted repeat offsets across split partitions in `encode_block_after_match`; when an earlier partition falls back to `BlockType::Raw`, resolve each subsequent partition sequence's true byte offset and re-encode it against the decoder's actual repeat offsets.
- **`CompressionLevel::Fastest` Raw-block fallback entropy-table desync:** Replace unconditional `blocks::compress_block` with `compress_block_checked` so Huffman and FSE repeat tables commit only when a compressed block is strictly smaller than `uncompressed_data.len().min(MAX_BLOCK_SIZE)`, preventing repeat-table corruption and oversized compressed blocks on partial tails.
- **Shift-right overflow on 1-byte `stream::Encoder::flush()` at `CompressionLevel::Fastest`:** Guard `SuffixStore` against `< MIN_MATCH_LEN` / `< 2` capacities (`1usize.ilog2() == 0` previously overflowed `64 - len_log` in `SuffixStore::key`) and bound `MatchGeneratorDriver` buffer/table pooling.
- **Hoisted repcode restoration in `Fast`, `DFast`, and `RowHash`:** Restore `rep[2]` accurately via `MatchState::restore_hoisted_rep` when 1–2 normal matches shift a hoisted rep slot (avoiding a stale `0` slot on block 0 or after oversized LDM repcodes), plus debug-mode `MatchState` repcode invariant checks.
- **Custom `Compressor::with_window_log` on multi-block dictionary / non-slice paths:** Pass active `CompressionParams` directly into `compress_level` instead of recomputing default level parameters.

### Testing & Fuzzing
- Added `tests/encoder_integrity.rs` (7 multi-block integration tests covering Raw-block fallback transitions across `-131_072..=19`, 1.5 MiB window-rollover borderline entropy, `Fastest` Raw fallback, L13+ sequence splitting, custom `window_log` with raw & trained RFC 8878 dictionaries, LDM oversized repcodes, and 1-byte `stream::Encoder::flush()` — all cross-checked against C `libzstd`) and extended `tests/window_declaration.rs` to negative fast levels.
- Added `fuzz_multiblock_roundtrip` structured multi-block fuzz target (up to 1.5 MiB, LDM, custom `window_log`, compressor reuse, C `libzstd` differential oracle) to `fuzz/` and `.github/workflows/fuzz.yml`; upgraded `fuzz_roundtrip`, `fuzz_streaming_roundtrip`, and `fuzz_dict_roundtrip` to cover all 38 level buckets (`-131_072..=22`), periodic flushes, and C `libzstd` differential verification.
- Saved regression seed `fuzz/regression/streaming_fastest_1byte_flush` and wired `run_streaming_roundtrip`, `run_multiblock_roundtrip`, and C `libzstd` oracle checks into `tests/fuzz_regression.rs` (`MIN_SEEDS = 2`).

## [0.2.0] - 2026-12-09

Major encode speed-size Pareto advances across Fast, DFast, RowHash, and FSE — bringing steady-state compression within ~3–10% of C `libzstd 1.6.0` (matching or beating C on 4 KiB payloads and on Apple Silicon ARM64) at `0.96×–1.01×` C compression ratios — paired with a simplified 2-feature surface (`std`, `simd`) and 100% Imazen direct production dependencies.

### Breaking Changes
- **Dropped `ruzstd-compat` feature:** Removed the opt-in legacy `ruzstd` compatibility surface (`decoding`, `encoding`, and `io` modules are now unconditionally `pub(crate)`, and legacy `Dictionary::decode_dict`, `EncoderDictionary::parse`, and legacy public fields were removed). Use the crate-root API (`compress`, `decompress`, `Compressor`, `Decompressor`, `CompressionLevel`, `DEFAULT_DECODE_OUTPUT_CAP`), `dict` (`EncoderDictionary`, `DecoderDictionary`, `train_from_samples`), and `stream` (`Encoder`, `Decoder`, `encode_all`, `decode_all`, `copy_encode`, `copy_decode`).
- **Dropped `dict_builder` feature and optional `fastrand` dependency:** Removed the legacy upstream `dictionary` module (`src/dictionary/`). Use the zero-dependency, deterministic `#![no_std] + alloc` `zenzstd::dict::train_from_samples` trainer instead. All direct non-dev `[dependencies]` are now 100% Imazen crates (`enough`, plus optional `archmage`/`magetypes`).
- **Dropped no-op `hash` feature:** Built-in pure-Rust RFC 8878 XXH64 checksums are always compiled with zero extra dependencies and controlled at runtime via `Compressor::with_checksum` and `Decompressor::with_checksum_policy`.
- **Replaced `fuzz_exports` Cargo feature with `--cfg fuzzing`:** Removed `fuzz_exports` from `[features]`; internal `fse`/`huff0` fuzz hooks are now gated on `#[cfg(fuzzing)]` (configured automatically in `fuzz/.cargo/config.toml` and registered via `[lints.rust] unexpected_cfgs`).

### Performance
- **Fast, DFast, RowHash, and FSE encode speed-size Pareto advances (`80e05b8`, #21):**
  - **Fast (`L-5..L2`):** 2-way pipelined `(ip0, ip0+1)` probe loop with C-matching step acceleration (`kSearchStrength = 8`), hoisted repcode validity, 2-point post-match updates across all levels, and immediate `rep[1]` chaining.
  - **DFast (`L3..L4`):** 8-byte long-table equality check, pipelined long lookahead (taking `+1` only when strictly longer), hoisted repcode validity, flat loop state, and C-matching post-match updates.
  - **RowHash Greedy/Lazy/Lazy2 (`L5..L12`):** Inline row head in `tags[row][0]` (cutting random cache-line touches per probe from 3 to 2), AVX2 `match32` for 32/64-way rows, full interior match updates up to 384 B (`96+32` cap), exact `offset_1` probes, lossless `min_req_len` pruning, and immediate `rep[1]` chaining.
  - **FSE & Huffman headers:** Compact `Vec`-backed `FSETable` in reusable ping-pong `FseTableSlot` pairs plus Huffman weight FSE scratch (zero per-block heap allocations or 4 KiB memsets); compact 2 KiB border pre-filter and incompressible-block pre-split gating.
- **Const-specialized Fast and DFast hot kernels (`98712bf`, #21):**
  - Out-of-line const-specialized Fast (`(6,13)`, `(7,14)`, `(6,16)`, `(5,15)`) and DFast (`(5,17,16)`, `(5,18,18)`, `(4,15,14)`) loops on native `x86_64` (`X64V3Token` via `archmage::arcane`) and `aarch64`, keeping `wasm32` on the single compact generic kernel (0 B WASM codegen growth; ~21.8 KiB total native `x86_64` `.text`).
  - Window-floor block slicing (`in_prefix`), 9-byte `probe_pair`/`probe_window` in Fast, `try_load64` + `&Cell<u32>` slots and `select_unpredictable` cmov checks in DFast, and 2-word inline `count_match_behind`.

### Maintenance
- Migrated integration tests (`cancellation`, `dict_training`, `fuzz_regression`, `window_declaration`), examples (`byte_identity`, `compare`, `decode_mixed`), benchmarks, and `cargo-fuzz` harnesses to the native `zenzstd` API (running `fuzz_regression` dictionary roundtrip seeds unconditionally without any feature flag) and trimmed redundant micro-bench examples.
- Enabled unconditional checksum assertions in internal decode-corpus and dictionary unit tests (previously skipped when the no-op `hash` feature was off), grouped Dependabot updates into monthly rollups (`ad90881`), streamlined CI for the 2-feature matrix (`std`, `simd`), and refreshed `docs/public-api/`.

## [0.1.1] - 2026-12-04

Performance and ratio release across decoding, dictionary compression/decompression, negative fast levels, and incompressible/image data — with zero public API changes (`196/196` semver checks pass vs `0.1.0`) and unconditionally `#![forbid(unsafe_code)]`.

### Performance
- **Faster multi-MB & single-shot decoding (`0717a02`, `5674fc4`, `0092295`):**
  - Unlocked the fused 32-byte direct-linear sequence decode/execute loop past `window_size` (up to 4 GiB) by validating offsets against `window_size` only on new offsets (`raw_of > 3`), speeding up multi-MB Silesia and large-image decode by **+15%–55%**.
  - Kept the fused 32-byte sequence loop a pure leaf function with out-of-line cold helpers for `> 56`-bit sequences and small-offset overlaps; replaced trailing-zero refills in 4-stream Huffman X1 with hoisted `safe_iters` and bit-count accumulators, and replaced nested FSE table-spread loops with 8-byte wild-store flat splats.
  - Added a lazily built, compact **12-bit X2 Huffman** 4-stream decoder (4096 entries, ~5 KiB WASM footprint, gated on large skewed blocks `>= 40 KiB` fresh / `>= 16 KiB` warm `Treeless`) with a zero-spill sentinel-bit loop and 2-way/1-way lagging-stream drain for unbalanced streams (filtered photos, skewed text).
  - Cut tiny-frame decode overhead via zero-copy slice frame/literals header parsers, single-pass header + dictionary resolution in `decompress_into_vec_inner`, O(1) predefined FSE table reuse across consecutive predefined frames (preserving block-0 `ModeType::Repeat` validation), and direct-linear sequence execution down to 1-byte bitstreams.
- **2.8–2.9× faster dictionary decode & 5–16× faster dictionary encode (`cf61da1`):**
  - Reused pre-loaded dictionary Huffman and FSE tables across repeated direct-decode frames via monotonic `dict_uid` tracking and per-table dirty flags (with lazy FSE restoration on `Repeat` and inline dictionary match copies in the direct-linear loop).
  - Added a pre-hashed read-only `DictMatchCache` (`Fast`, `DFast`, and SIMD `RowHash`) inside `Compressor` with generational O(1) epoch reset and zero-copy `EntropyScratch` reuse, and skipped redundant table builds on short `Treeless`/`Repeat` blocks.
- **Faster negative fast levels & incompressible/image compression (`c6c1204`):**
  - Negative fast levels (`CompressionLevel::fast(n)` / `Level(-131_072..=-1)`) now emit raw literals directly (bypassing Huffman), scale miss-step acceleration with `-level`, and short-circuit to raw blocks when no sequences are found — matching `libzstd --fast=N` semantics and speeding up negative-level image and small-file compression by **+60%–489%**.

### Fixed
- **Dictionary compression ratio parity (`cf61da1`):** Selected compression parameters using `src_size + dict_size` (matching C `ZSTD_getCParams`) and enabled `single_segment` on dictionary frames when `src_size <= window_size`, bringing L1/L3 1 KiB dictionary ratios to parity with or better than C `libzstd` (`0.96×–0.99×` C size, down from `1.19×` at L3).
- **Block-splitter false splits on uniform/high-entropy inputs (`c6c1204`):** Fixed Poisson false divergence in `block_splitter::split_params` on incompressible/noisy data (such as PNGs and noisy photos) via a fast 32 KiB border pre-filter at L1–L4 and higher sampling density at higher levels, speeding up incompressible L1/L3 compression by **+235%–290%** and noisy-image L9 compression by **+722%**.

### Maintenance
- Configured Dependabot version updates for Cargo and GitHub Actions (`664204a`, #18).
- Kept `DecoderScratch` struct-literal constructible for `0.1.x` semver compatibility by storing `loaded_dict_uid` in `FSEScratch` (`77748ca`).
- Added unit tests covering 12-bit X2 skewed/treeless/unbalanced/corrupt streams and consecutive predefined tiny frames + block-0 `ModeType::Repeat` rejection (`0092295`).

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
