# zenzstd

Pure Rust zstd compression/decompression. Fork of ruzstd 0.8.2, extended with full compression.

## Architecture

- `src/compressor.rs` / `src/decompressor.rs` / `src/error.rs` — Unified root `Compressor`, `Decompressor`, `ChecksumPolicy`, `DecompressOutcome`, `CompressError`, `DecompressError` (allocation-amortized, `no_std + alloc`, cooperative cancellation via `enough::Stop`)
- `src/decoding/` — RFC 8878 compliant decompressor (derived from `ruzstd`), with fused single-pass sequence decode + wild-copy execution and 4-stream X2/X1 lockstep Huffman decoding
- `src/encoding/` — Full compressor supporting negative fast levels (`-131_072..=-1`) and standard levels `1..=22`
  - `match_state.rs` — Shared types (`MatchState`, `RepCodes`, `CompressedBlock`) with O(1) generational epoch resets and zero-copy slice encoding
  - `zstd_fast.rs` — Fast (L-N..L2) + DFast (L3-L4) strategies with branchless `(shift, prime)` hashing and `autoversion(v3)`
  - `zstd_lazy.rs` — 16/32/64-way SIMD row-hash Greedy/Lazy/Lazy2 (`search_log <= 6`) + DUBT `BtLazy2` (L13-L15)
  - `zstd_opt.rs` — `BtOpt`/`BtUltra`/`BtUltra2` optimal parsing (L16-L22) with hoisted BT scratch
  - `ldm.rs` — Pure-Rust `no_std + alloc` Long-Distance Matching (64B rolling hash, generational 8-way buckets, up to 128 MiB window)
  - `zstd_match.rs` — Thin dispatch layer + tests + re-exports
  - `compress_params.rs` — All 4 zstd compression parameter tables (default/256K/128K/16K) + `encoder_params_for_level`
  - `hash.rs` — zstd hash functions (`hash3`–`hash8` matching C primes)
  - `simd.rs` — Inline 8/16B `count_match` fast path + out-of-line AVX2/WASM128 `count_match_long`, 4-way histogram
  - `blocks/compressed.rs` — Sequence/literal encoding (FSE, RLE + Repeat-of-RLE, Huffman 1/4-stream, in-place block header patching)
  - `streaming_encoder.rs` — `impl std::io::Write` streaming encoder
  - `levels/zstd_levels.rs` — Non-generic level dispatch bridging match finder to block encoder
- `src/dict.rs` — Pure-Rust `no_std + alloc` RFC 8878 FastCover dictionary trainer (deterministic, C `libzstd` interoperable)
- `src/xxhash64.rs` — Pure Rust XXHash64 (zero deps)
- `src/fse/` — FSE (Finite State Entropy) encoder/decoder
- `src/huff0/` — Huffman encoder/decoder (Shellsort leaf sorting + Package-Merge for dicts, X1/X2 decoder tables)
- `src/encoding/block_splitter.rs` — Pre-split (fingerprint-based, stride-43 8-bit for L1-L4) + post-split (trial-encode sequence splitting)
- `vendor/zstd/` — C zstd submodule for reference. **Run
  `git submodule update --init --depth 1 vendor/zstd` on a fresh checkout**:
  without it the 7 `tests::conformance::golden_*` tests fail with
  `NotFound: No such file or directory` (they read
  `vendor/zstd/tests/golden-decompression/*.zst` directly).

## Key Design Decisions

- `#![forbid(unsafe_code)]` by default (`unsafe-decompress`/`unsafe-compress` opt-in)
- `#![no_std]` with `alloc` (`std` is optional)
- Generational `MatchState` (advancing `buf_base` invalidates stale hash/row/LDM entries in O(1) without clearing multi-MB tables)
- SIMD 16/32/64-way row-hash table for Greedy/Lazy/Lazy2 (L5–L12), single-site const-`CHUNKS` SIMD loop + compact runtime-chunks scalar fallback
- `BT*` strategies use DUBT-style binary tree match finder; `BtOpt`/`BtUltra`/`BtUltra2` (L16–L22) use price-based optimal parsing
- Compact codegen: x86_64 `autoversion(v3)` (no redundant `_v4` duplicates for BMI2 scalar loops), `Vec<(u32, Dictionary)>` instead of `BTreeMap`, Shellsort/heapsort instead of `slice::sort` monomorphizations, `#[inline(never)]` on cold paths (`finish_stream_tail`, `decode_execute_rle_to_slice`, `count_match_long`)

## Benchmarks

Run the steady-state peer comparison (`zenbench`, pinned against C `libzstd 1.6.0` and `mzstd 0.2.17`):

```sh
cargo bench --bench peer_compare --features simd
```

See `benchmarks/README.md` for methodology and repro instructions.

## Known Issues

### ~~Frame header under-declares the window size — C zstd mis-decodes our output~~ FIXED (#9)
The frame header wrote `self.state.matcher.window_size()`, the
`MatchGeneratorDriver`'s fixed **128 KiB**. That is only correct for
`CompressionLevel::Fastest` and `Uncompressed`. Every other level matches
through `MatchState`, whose window is
`params_for_level(level, None).window_size() = 1 << window_log` — **512 KiB at
L1, 1 MiB at L2, 2 MiB at L3-L8, 4 MiB at L9-L16, 8 MiB at L17-L19**, up to
`window_log 27` (128 MiB) at L22. So the encoder emitted back-references further
than the header said the decoder needed to retain.

Our own decoder keeps more than the declared window and resolved those offsets
anyway, which is exactly why every in-repo round-trip test passed. C zstd sizes
its window from the header, mis-resolved the far offsets, and reported
`Restored data doesn't match checksum` (~500-800 KB) or `Data corruption
detected` (~900 KB+). Measured 2026-08-29: 112 of the 12,842 `byte_identity`
cases, all at 1,000,000-byte inputs, at every level **except** `Fastest`.

**Fix:** `compress_params::encoder_params_for_level` is the single source of
truth for how far back a match may reach. `frame_compressor::header_window_size`
(used by both the one-shot and the streaming encoder), `MatchState`'s retained
history, and the match finders' `dist <= params.window_size()` bound all derive
from it; `levels::zstd_levels::compress_level` debug-asserts the `MatchState`'s
window equals the search params'. Post-fix: C-zstd-only failures **112 -> 0**,
our own decoder's 458-case failure set unchanged, and 11,760 of 12,842 outputs
moved by exactly one byte each — offset 5, the `Window_Descriptor`, with no
length change anywhere. Regression: `tests/window_declaration.rs`.

`MAX_ENCODER_WINDOW_LOG = 23` caps the window at 8 MiB. Two reasons, both worth
keeping in mind before raising it:
- The format spec asks encoders not to require more than 8 MiB, since that is
  the floor decoders are asked to support.
- Previously, declaring the uncapped `window_log 27` (128 MiB) at L22 made **our
  own** `FrameDecoder` reject the frame with `WindowSizeTooBig` on reuse
  (`MAXIMUM_ALLOWED_WINDOW_SIZE` was 100 MiB and was checked in
  `FrameDecoderState::reset` but not `FrameDecoderState::new`). Fixed in #10:
  `MAXIMUM_ALLOWED_WINDOW_SIZE` is now 128 MiB (`1 << 27`, matching libzstd's
  `ZSTD_WINDOWLOG_LIMIT_DEFAULT`) and enforced symmetrically in both `new` and
  `reset`. Keeping the encoder at `MAX_ENCODER_WINDOW_LOG = 23` (8 MiB) still
  respects the spec's decoder-floor recommendation.

The cap only changes levels 20-22 (table window_logs 25/26/27) and only for
inputs larger than 8 MiB; nothing in the test corpus reaches that, so no
compressed payload byte moved.

### ~~Raw-dict roundtrip corruption at L13-15 (BtLazy2)~~ FIXED (#5)
The BtLazy2 binary-tree match finder (levels 13-15 in the default param table)
produced a single corrupted byte when compressing with a raw dictionary: a
back-reference resolved into the dict prefix at a wrong offset, so the decoder
copied a dict byte where the original differed. Root cause: `prefill_binary_tree`
seeds dict-prefix positions as an *unsorted* DUBT chain (`tree[larger] =
ZSTD_DUBT_UNSORTED_MARK`), but `insert_and_find` / `insert_only` traversed the
tree as if every node were sorted. That violated the `commonLengthSmaller/Larger`
monotonicity invariant and let `count_match` skip past a real mismatch,
overstating the match length.
Fix: port C zstd's two leading loops of `ZSTD_DUBT_findBestMatch` —
`sort_unsorted_chain` walks the unsorted hash chain and sorts each entry into the
tree (`insert_dubt1`, a port of `ZSTD_insertDUBT1`) before the sorted traversal.
Regression: `src/tests/dict_test.rs::dict_roundtrip_{l15,all_levels}_issue5` +
the `fuzz/regression/dict_roundtrip_l15_issue5` seed exercised by
`tests/fuzz_regression.rs` (run with `--features fuzz_exports`).

### ~~Cross-block L5/L7 regression on 1MB repetitive text~~ FIXED
Fixed in two parts: (1) persistent hash/chain tables across blocks via position shifting
instead of clearing/repopulating each block; (2) block splitter sampling rate fix to avoid
false splits on uniform repetitive data due to phase-offset aliasing at rate=5.
Result: 1MB text at L5/L7 now produces 247 bytes (down from 2662), vs C's 148.

### ~~L19+ decoding corruption with mixed-entropy data~~ FIXED
Fixed and regression-tested across L16–L22 (`btopt_btultra_l16_to_l22_roundtrip_regression`, `fuzz_roundtrip` covering levels 0–22, and bidirectional C `libzstd 1.6.0` interop).

## Features

- `default` = ["hash", "std", "simd"]
- `std` — enables `std::io` traits, `StreamingEncoder`, `StreamingDecoder`, `stream` module
- `hash` — compatibility no-op (built-in pure-Rust XXH64 is always compiled)
- `dict_builder` — legacy ruzstd dictionary trainer (prefer zero-dep `no_std` `dict` module)
- `fuzz_exports` — exposes FSE/Huffman internals for fuzz targets
- `simd` — `archmage`/`magetypes` acceleration:
  - **encoder**: inline 8/16B `count_match` + out-of-line AVX2/WASM128 `count_match_long` (`encoding/simd.rs`), `#[archmage::arcane]` 16/32/64-way SIMD row-hash (`zstd_lazy.rs`), and x86_64 `#[archmage::autoversion(v3)]` on Fast/DFast (`zstd_fast.rs`), sequence encoding (`blocks/compressed.rs`), and Huffman encoding (`huff0_encoder.rs`).
  - **decoder**: x86_64 `#[archmage::autoversion(v3)]` on fused/batched sequence decode (`sequence_section_decoder.rs`), 4-stream X2/X1 Huffman decode (`literals_section_decoder.rs`), and X2 table fill (`huff0_decoder.rs`). Non-x86_64 targets use baseline NEON / WASM128 directly without redundant dispatch wrappers.
- `unsafe-decompress` / `unsafe-compress` — opt-in unchecked indexing in hot paths. Off by default; the crate is `#![forbid(unsafe_code)]` without them.

## Commands

```
cargo test --all-targets --features "simd dict_builder"
cargo test --no-default-features --lib
cargo test --doc
just api-doc-check
cargo bench --bench peer_compare --features simd
```

### Before and after ANY change to the encoder

Round-trip tests cannot catch a change in emitted bytes: the encoder and decoder
just agree with each other on the new output. Hash it instead.

```
cargo run --release --example byte_identity -- ~/tmp/before   # on the base commit
cargo run --release --example byte_identity -- ~/tmp/after    # with your change
shasum -a 256 ~/tmp/{before,after}/all.bin                    # must match
diff ~/tmp/{before,after}/cases.tsv                           # names the case that moved
```

12,842 cases, ~35 s per run. If the sha256 moves and you did not intend it to,
you changed the bitstream — find out why before committing. The current
reference is sha256 `45f69496…` over 256,991,165 blob bytes, with 458
self-round-trip failures (all L16-22, the optimal-parser bug) and **0** cases
that only C zstd rejects. That last number going nonzero means we are emitting
streams a conformant decoder cannot read while ours accepts them, which is
exactly how #9 hid. If you added a chunked loop, add a size or content kind that
reaches its remainder path, then break that loop on purpose and confirm the case
count moves; a harness that covers nothing reports success just as loudly as one
that covers everything.
