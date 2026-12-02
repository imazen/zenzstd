# Changelog

All notable changes to zenzstd are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); this crate is pre-1.0, so
breaking changes bump the minor version.

## [Unreleased]

### Added
- **Unified allocation-amortized root API (`no_std + alloc`):**
  - `Compressor` (`compress`, `compress_into`, `compress_to_vec`, `with_level`, `with_checksum`, `with_dictionary`, `with_ldm`, `with_window_log`) and `Decompressor` (`decompress`, `decompress_into`, `decompress_to_vec`, `with_max_output_size`, `with_checksum_policy`, `add_dictionary`, `add_dictionary_bytes`) at crate root, accepting cooperative cancellation via `enough::Stop` (`Unstoppable` re-exported at root).
  - Structured, `#[non_exhaustive]` `CompressError`, `DecompressError`, `ChecksumPolicy`, and `DecompressOutcome` types implementing `core::error::Error`.
- **Negative fast acceleration levels:** `CompressionLevel::fast(accel)` and `CompressionLevel::Level(-131_072..=-1)` matching `libzstd --fast=N`.
- **Pure-Rust `no_std + alloc` Long-Distance Matching (LDM):** `src/encoding/ldm.rs` (64-byte content-defined rolling hash, generational 8-way bucketed table, configurable `window_log` up to `27` / 128 MiB) via `Compressor::{with_ldm,set_ldm,ldm,with_window_log,set_window_log,window_log}`.
- **Peer comparison benchmark (`benches/peer_compare.rs`):** Steady-state `zenbench` harness comparing `zenzstd`, reference C `libzstd 1.6.0` (`zstd 0.14.5`), and pure-Rust peer `mzstd 0.2.17` across source, binary, and 4 KiB workloads.
- `examples/byte_identity.rs` — a byte-identity harness for encoder refactors.
  Compresses a 12,842-case grid (12 content kinds x 38 sizes x 27 levels, plus
  the streaming encoder at five write chunkings and the raw-dictionary encoder),
  writes a per-case `label/length/fnv1a64` TSV plus one concatenated blob to
  sha256, and round-trips every output through both this decoder and the C zstd
  reference decoder. Run it before and after a change to the encoder; identical
  sha256 means not one emitted byte moved. This is the tool that produced the
  evidence for the `as_chunks` rewrite below, and running it surfaced the
  window-size bug noted under Known Issues.
- `tests/window_declaration.rs` — pins the frame header's `Window_Descriptor`
  against a longhand copy of C zstd's `clevels.h` window logs (so it cannot
  agree with the encoder by calling into it), checks the one-shot, streaming and
  dictionary encoders declare the same window, and round-trips input that
  forces a match past 128 KiB through the C reference decoder. Mutation-verified
  both ways: reverting the header to the old fixed 128 KiB fails the table check
  at level 1 and the reference round-trip at `text/1000000` level 1; dropping
  the 8 MiB cap fails the table check at level 20.

### Changed
- **Codegen size audit (Linux x86_64 & WASM128, zero speed regression):**
  - Collapsed the 6× `(MML, CHUNKS)` × 3-site `compress_row_impl` matrix into a single-site const-`CHUNKS` SIMD loop + compact runtime-`chunks` scalar fallback, and moved `count_match`'s `>= 16`-byte SIMD continuation out-of-line in `src/encoding/simd.rs` (`compress_row_impl` dropped **186.8 KiB → 25.1 KiB** on Linux x86_64 and **99.9 KiB → 15.8 KiB** on WASM128).
  - Collapsed 4× `const MML` instantiations in Fast and DFast (`zstd_fast.rs`) into branchless precomputed `(shift, prime)` hashes, factored non-generic `EntropyScratch` out of `CompressState<M>`, removed redundant `NoopMatcher` and `execute_batch_fast_direct_in_window`, pinned x86_64 `autoversion` to `v3` (removing duplicate AVX-512 clones of BMI2 scalar loops), made cold tails (`finish_stream_tail`, `decode_execute_rle_to_slice`) `#[inline(never)]`, replaced `BTreeMap` in `FrameDecoder` and `dict.rs` with `Vec`, replaced `slice::sort` monomorphizations in Huffman/dict/splitter with compact Shellsort/heapsort, and reused `Compressor` inside `dict::evaluate_dict_size`.
  - Total ThinLTO release `zenzstd` code dropped **-38.1%** (`decode_only`: `136.0 → 84.1 KiB`), **-55.5%** (`encode_decode`: `532.7 → 237.2 KiB`), and **-55.2%** (`encode_decode_dict`: `636.1 → 284.9 KiB`) on Linux x86_64, and WASM128 `code` section dropped **-10.5%** / **-35.6%** / **-40.2%** (gzip9 `-7.2%` / `-15.2%` / `-24.8%`) with zero throughput regression (L7/L11/decode slightly faster).
- **Encoder & decoder performance and ratio parity:**
  - Single-pass fused sequence decode + wild-copy execution (`fused_decode_execute_direct_in_window`), 16/32/64-way SIMD row-hash match finding for Greedy/Lazy/Lazy2, generational O(1)-reset `MatchState`, zero-copy slice encoding, persistent zero-`memset` bitstream + literal scratch, in-place block header patching with raw-fallback-safe repeat-table commits, lazy FSE table builds, and hoisted `zstd_opt` BT scratch.
  - RFC 8878 `RLE_Mode` + Repeat-of-RLE sequence tables, `< 256 B` single-stream Huffman literals, Fast `rep[0]` at `pos+1`, and stride-43 8-bit pre-splitting for L1–L4.
- Implemented `core::error::Error` across all public error types in `no_std`.
- **Safe decoder speedup (4-stream lockstep Huffman + fixed-size FSE sequence loop):**
  - Replaced sequential 1-stream-at-a-time Huffman decoding and 128-byte batch
    copying in `src/decoding/literals_section_decoder.rs` with 4-stream
    interleaved lockstep decoding (4 symbols/refill × 4 streams = 16
    literals/iteration using left-aligned `u64` containers writing directly into
    4 disjoint `&mut [u8]` quarters) plus a left-aligned 4-symbols/refill
    1-stream fast path.
  - Replaced hardware division in `FSETable::build_decoding_table` with a
    `leading_zeros` bitshift formula, padded sequence decode tables to fixed
    512/256-entry arrays in `fused_decode_execute_fast_inner`, pre-validated
    offset bounds, and added safe fixed-width 8/16-byte short literal/match/RLE
    copies.
  - Measured 1.44×–1.74× faster full-image 1-thread decode on dense filtered
    12 MP RGB rasters (`screen-4000` 24.50 → 17.03 ms, `map-4000` 58.64 →
    33.73 ms, `photo-4000` 74.10 → 44.67 ms on `r5900xt`, `lib` 274/274 +
    integration tests + `--no-default-features` + Clippy clean).
- Bumped `archmage` and `magetypes` dependency requirements to `0.9.33` and refreshed `Cargo.lock` and `fuzz/Cargo.lock`.
- Bumped `zenbench` dev-dependency requirement to `0.1.11` and refreshed `Cargo.lock` and `fuzz/Cargo.lock` within compatible bounds (`arbitrary` 1.5.0, `rand` 0.10.4, `ruzstd` 0.9.1, `zstd` 0.13.5, `zerocopy` 0.8.64, `zenbench` 0.1.11, and `fastrand` 2.5.0 in `fuzz/`).
- Removed `macos-26-intel` from the CI matrix (`.github/workflows/ci.yml`) and switched `decoding::sequence_section_decoder::test_ll_default`'s print loop to `iter().enumerate()` to satisfy Rust 1.100 `clippy --all-targets -- -D warnings`.
- Refreshed `Cargo.lock` within the existing requirements, third-party only
  (`ead29e2`). `magetypes` (0.9.26) and `zenbench` (0.1.8) were pinned back to
  the versions the lock already held — they are zen-family crates whose
  requirements are being re-governed elsewhere — and `archmage` was already at
  its ceiling. Third-party movers: `cc` 1.2.64 → 1.4.4, `regex` 1.12.4 →
  1.13.1, `rand` 0.10.1 → 0.10.2, `twox-hash` 2.1.2 → 2.1.4, `serde` 1.0.228 →
  1.0.229, `libc` 0.2.186 → 0.2.189, `zerocopy` 0.8.52 → 0.8.56, `clap` 4.6.1 →
  4.6.6, `chacha20` 0.10.0 → 0.10.2. Byte identity verified before and after:
  12,842 cases, sha256 `45f69496…`, `cases.tsv` diff-clean, and the C-zstd
  interop count that must stay at zero (streams only our own lenient decoder
  accepts) is still zero. `zstd`/`zstd-safe`/`zstd-sys` did not move, so the
  reference side of that gate is the same binary behaviour as before.
- Bumped the `ruzstd` dev-dependency 0.8.2 → 0.9.0 (`73f1d31`). It is used in
  exactly one place, `examples/compare.rs`, for a three-way decode-throughput
  comparison; it is not linked into the library and cannot influence emitted
  bytes. Compiles with no source change, and 0.9.0's `rust-version` of 1.87 is
  below the crate's declared 1.89. Byte identity re-verified on this state as
  well — same sha256, same zero interop count.
- Corrected the `sequence_section_decoder` dispatch gate's comment and the
  matching CLAUDE.md entry. It claimed "NEON autoversion has a known decode
  correctness issue"; both halves are wrong. The `x86_64` `cfg` is only on the
  `incant!` call site — `#[autoversion]` on `fused_decode_execute_fast_inner` is
  not arch-gated, so aarch64 has been running
  `___arcane_fused_decode_execute_fast_inner_neon` all along (confirmed in the
  emitted LLVM IR). And there is no divergence to gate against: arch-gating the
  attribute too, so aarch64 genuinely decodes scalar, gives byte-for-byte
  identical results across the full suite, the 101-file decode corpus and all
  12,842 `byte_identity` frames. The windows-arm symptom that prompted the gate
  in `4602a83` was root-caused two commits later, in `7d16d87`/`be8af63`, to git
  inflating the binary corpus files with CRLF; `b2fdf39` had already recorded
  that ARM still failed with the gate in place. The `cfg` is left in place —
  removing it swaps one runtime dispatcher for another with no measured gain,
  and the verification covered aarch64-apple-darwin only. Comment-only change;
  the remaining decision is tracked in #11 (`6a54b4d`).
- README overhaul: corrected feature defaults (`simd` ships on by default), documented the experimental level 16-22 status and the 1 GiB decode-bomb output cap, added the standard badge row + MSRV badge, and split the crates.io README into `README.crates.md`.

### Fixed
- **RFC 8878 frame & block conformance:** Fixed `FrameHeader::serialize` `Window_Descriptor` encoding, added XXH64 content-checksum verification to `StreamingDecoder`, enforced `Block_Maximum_Size = min(Window_Size, 128 KiB)` when `window_log < 17`, fixed `dict.rs` persistent literal-buffer slice length, and switched `dictionary::frequency::PRIME` from `isize` to `i64` so `--features dict_builder` compiles cleanly on 32-bit / `wasm32` targets.
- **Symmetric 128 MiB decoder window cap across init and reset (#10).** Previously,
  `FrameDecoderState::new` omitted the `MAXIMUM_ALLOWED_WINDOW_SIZE` check while
  `FrameDecoderState::reset` rejected windows above 100 MiB, causing fresh and
  reused decoders to disagree on large-window frames and preventing reuse on C
  zstd level-22 (`window_log = 27`, 128 MiB) streams. Both
  `FrameDecoderState::new` and `FrameDecoderState::reset` now share
  `read_header_within_window_limit` before scratch allocation, and
  `MAXIMUM_ALLOWED_WINDOW_SIZE` is set to 128 MiB (`1 << 27`, matching libzstd's
  `ZSTD_WINDOWLOG_LIMIT_DEFAULT`).
- **Frame header under-declared the window size, so C zstd mis-decoded our
  output above ~500 KB (#9).** The header advertised `MatchGeneratorDriver`'s
  fixed 128 KiB at every level, but only `Fastest` and `Uncompressed` match
  through that driver — every other level matches through `MatchState`, bounded
  by `params_for_level(level, None).window_size()` (512 KiB at L1 up to 128 MiB
  at L22). The encoder therefore emitted back-references past the window it told
  the decoder to keep. This crate's own decoder retains more history than the
  header declares and resolved them anyway, which is why every in-repo
  round-trip passed; the reference decoder keeps exactly what it was told to and
  reported `Restored data doesn't match checksum` or `Data corruption detected`.
  `compress_params::encoder_params_for_level` is now the single source of truth
  for how far back a match may reach — the frame header
  (`frame_compressor::header_window_size`, shared by the one-shot and streaming
  encoders), `MatchState`'s retained history and the match finders' `dist`
  bound all read it, and `compress_level` debug-asserts the two agree. It caps
  `window_log` at 23 (8 MiB): the format spec asks encoders to stay within that,
  and the uncapped 128 MiB at L22 was measured to make this crate's own
  `FrameDecoder` reject the frame with `WindowSizeTooBig` when reused across
  frames (`MAXIMUM_ALLOWED_WINDOW_SIZE` is 100 MiB). The cap only reaches levels
  20-22, and only for inputs over 8 MiB.
  Measured with `examples/byte_identity` before and after: C-zstd-only
  round-trip failures **112 -> 0**, this decoder's own failure set byte-for-byte
  unchanged at 458 (all of them the separate L16-22 optimal-parser bug, which
  both decoders reject). The change is confined to the frame header: of 12,842
  cases, 11,760 moved and every one of them differs at exactly one byte offset —
  index 5, the `Window_Descriptor` — with not one case changing length. The
  1,082 byte-identical cases are precisely `Uncompressed` and `Fastest`, the two
  levels whose declaration was already honest. Output blob sha256
  `4a6e9694…` -> `45f69496…` over an unchanged 256,991,165 bytes.
- CI's `Clippy` and `Format` jobs were red on Rust 1.98 (runs 32900982140 and
  33249577364). Eight clippy errors and four rustfmt diffs, all pre-existing
  lint debt rather than a regression:
  - `chunks_exact(N)` with a constant `N` replaced by `as_chunks::<N>()` at six
    call sites — the huff0 weight-table writer, both xxhash64 frame-checksum
    loops, the histogram kernel, and the LZ match generator (`4c1dcda`). These
    decide emitted bytes, so the rewrite was verified byte-identical rather
    than assumed: 12,842 compressions (12 content kinds x 38 sizes across every
    2/4/8/32-byte and block boundary x 27 levels, plus the streaming encoder at
    five write chunkings and the raw-dictionary encoder) hash to the same
    sha256 (`4a6e9694…`) over 256,991,165 output bytes before and after, with
    an unchanged decode-round-trip pass/fail set against both this decoder and
    C zstd. Harness sensitivity was checked with deliberate tail-handling
    canaries at each site (609 / 1,216 / 9,428 / 381 cases moved).
  - `match`-on-`Option` replaced by `?` in `FrameDecoder::get_checksum_from_data`
    and `get_calculated_checksum` (`06f7b4b`).
  - `cargo fmt` over `benches/compress_e2e.rs`, `benches/kernel_tiers.rs` and
    `tests/count_match_parity.rs` — reflow only (`1d21bed`).
  No `#[allow]` was added for any of them.
- `cargo clippy --all-targets -- -D warnings` failed on aarch64 (invisible to
  CI, which lints on x86_64) with three `dead_code` errors: `count_match_scalar`,
  `count_match_generic` and `count_match_neon` were still compiled on aarch64
  after f700f17 cfg'd the `incant!` dispatcher that calls them out of that
  target. The cfgs now match what is reachable, and the unreachable-everywhere
  `count_match_neon` adapter is removed; the u8x16 algorithm itself remains as
  the wasm128 path (`afc5480`).
- The `Fuzz regression` CI job silently skipped itself when the corpus was
  missing. The step was wrapped in
  `if [ -d fuzz/regression ] && [ "$(ls fuzz/regression/ | wc -l)" -gt 0 ]`, so
  a missing or partial checkout skipped the suite and reported green — a runtime
  self-skip invisible to the caller chain, which the repo rules forbid. (Unlike
  the sibling zen codecs this step never had a `|| echo` swallow, so a failing
  seed did already turn the job red; the hole was the skip.) The guard is gone,
  and the harness's seed count now ignores `README`/dotfiles and is pinned to
  `>= MIN_SEEDS`, so a corpus emptied down to documentation fails instead of
  replaying nothing. Mutation-verified: a README-only corpus and a panic
  injected into the replay loop each exit 101.
- Raw-dictionary compress/decompress roundtrip corruption at compression levels
  13-15 (the BtLazy2 binary-tree match finder). Dict-prefix positions were seeded
  into the tree as an unsorted DUBT chain but traversed as a sorted tree, which
  broke the match-length invariant and let the encoder emit a back-reference whose
  bytes differed from the forward data, decoding to a single wrong byte. Fixed by
  porting C zstd's unsorted-chain sort phase (`ZSTD_insertDUBT1` +
  the leading loops of `ZSTD_DUBT_findBestMatch`) into the binary-tree finder.
  Regression-gated by `dict_roundtrip_{l15,all_levels}_issue5` and the
  `fuzz/regression/dict_roundtrip_l15_issue5` seed. (#5)
