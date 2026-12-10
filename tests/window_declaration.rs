//! The frame header's `Window_Size` must cover every offset the encoder emits.
//!
//! A decoder sizes its history buffer from the `Window_Descriptor` byte (or
//! `Frame_Content_Size` when `Single_Segment_flag` is set) and throws away
//! everything older. Under-declare it and a conformant decoder resolves far
//! back-references against bytes it no longer has — silent corruption, not a
//! decode error. That was issue #9: the header said 128 KiB at every level
//! while the match finder reached up to 4 MiB back.
//!
//! Both checks here are independent of our own decoder:
//! * [`declared_window_matches_the_c_level_table`] reads the descriptor byte
//!   straight out of the emitted frame and compares it against a table written
//!   from C zstd's `clevels.h`, independently of whatever the encoder computed.
//! * [`far_offsets_survive_the_c_reference_decoder`] round-trips input that
//!   forces a match further back than 128 KiB through the C reference decoder,
//!   which honours the declared window exactly.

use std::io::Write;
use zenzstd::dict::EncoderDictionary;
use zenzstd::{CompressionLevel, Compressor, Unstoppable, stream};

/// `Window_Size` as a decoder reads it: out of the frame's own bytes.
///
/// Layout: magic (4) + `Frame_Header_Descriptor` (1) + `Window_Descriptor` (1,
/// present when `Single_Segment_flag == 0`).
/// <https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#window_descriptor>
fn declared_window(frame: &[u8]) -> u64 {
    assert!(
        frame.len() >= 6,
        "frame too short to hold a window descriptor"
    );
    assert_eq!(
        &frame[..4],
        &0xFD2FB528u32.to_le_bytes(),
        "not a zstd frame"
    );
    let descriptor = frame[4];
    assert_eq!(
        (descriptor >> 5) & 1,
        0,
        "Single_Segment_flag set: there is no Window_Descriptor to read"
    );
    let window_descriptor = frame[5];
    let exponent = u64::from(window_descriptor >> 3);
    let mantissa = u64::from(window_descriptor & 0x7);
    let base = 1u64 << (10 + exponent);
    base + (base / 8) * mantissa
}

/// `window_log` per level from C zstd's `clevels.h` default table (the table
/// used when the source size is unknown, i.e. streaming encode), capped at the
/// 8 MiB the format spec asks encoders to stay within.
fn expected_window_log(level: i32) -> u32 {
    let uncapped = match level {
        ..=0 => 19,
        1 => 19,
        2 => 20,
        3..=8 => 21,
        9..=16 => 22,
        17..=19 => 23,
        20 => 25,
        21 => 26,
        22 => 27,
        other => panic!("level {other} out of range"),
    };
    uncapped.min(23)
}

fn stream_compress(data: &[u8], level: CompressionLevel) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = stream::Encoder::new(&mut out, level);
    enc.write_all(data).unwrap();
    enc.finish().unwrap();
    out
}

fn stream_compress_with_dict(
    data: &[u8],
    level: CompressionLevel,
    dict: &EncoderDictionary,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = stream::Encoder::with_dictionary(&mut out, level, dict.clone());
    enc.write_all(data).unwrap();
    enc.finish().unwrap();
    out
}

/// The same LCG `examples/byte_identity.rs` uses, so the two harnesses probe
/// the same byte streams.
struct Lcg(u32);
impl Lcg {
    fn next_u8(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }
}

/// `byte_identity`'s "text" kind: repeated words plus noise.
fn text(n: usize) -> Vec<u8> {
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

/// `byte_identity`'s "low15" kind: a 16-symbol alphabet of low byte values.
fn low15(n: usize) -> Vec<u8> {
    let mut r = Lcg(0x0515_0515);
    (0..n).map(|_| r.next_u8() % 16).collect()
}

/// Inputs that make the encoder reach back past 128 KiB and are long enough
/// that C zstd's streaming decoder genuinely drops older history if the header
/// under-declares `Window_Size`.
fn far_offset_inputs() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("text/1000000", text(1_000_000)),
        ("low15/700000", low15(700_000)),
    ]
}

const HIGHEST_ROUNDTRIPPABLE_LEVEL: i32 = 15;

#[test]
fn declared_window_matches_the_c_level_table() {
    let data = b"the quick brown fox jumps over the lazy dog".repeat(64);

    for level in [-1000, -5, -3, -1].into_iter().chain(1..=22i32) {
        let frame = stream_compress(&data, CompressionLevel::Level(level));
        let expected = 1u64 << expected_window_log(level);
        assert_eq!(
            declared_window(&frame),
            expected,
            "level {level} declares the wrong window"
        );
    }

    // Named variants: `Fastest` in the streaming encoder uses
    // `MatchGeneratorDriver` (128 KiB window).
    for (name, level, expected) in [
        ("Fastest", CompressionLevel::Fastest, 128 * 1024),
        ("Default", CompressionLevel::Default, 1 << 21),
        ("Better", CompressionLevel::Better, 1 << 21),
        ("Best", CompressionLevel::Best, 1 << 22),
        ("Uncompressed", CompressionLevel::Uncompressed, 128 * 1024),
    ] {
        let frame = stream_compress(&data, level);
        assert_eq!(
            declared_window(&frame),
            expected,
            "{name} declares the wrong window"
        );
    }
}

#[test]
fn compressor_declares_explicit_window_log_when_multi_segment() {
    let data = text(256 * 1024);

    for wlog in [10u32, 12, 15, 17] {
        let mut comp = Compressor::new(CompressionLevel::Default).with_window_log(Some(wlog));
        let frame = comp.compress_to_vec(&data, Unstoppable).unwrap();
        assert_eq!(
            declared_window(&frame),
            1u64 << wlog,
            "Compressor with_window_log({wlog}) declared wrong window"
        );
        let back = zstd::stream::decode_all(frame.as_slice()).unwrap();
        assert_eq!(back, data);
    }
}

#[test]
fn dictionary_frames_declare_the_same_window() {
    let dict = EncoderDictionary::new_raw(
        42,
        b"the quick brown fox jumps over the lazy dog ".repeat(128),
    );
    let data = b"pack my box with five dozen liquor jugs ".repeat(256);

    for level in 1..=22i32 {
        let level = CompressionLevel::Level(level);
        let frame = stream_compress_with_dict(&data, level, &dict);
        let plain = stream_compress(&data, level);
        assert_eq!(
            declared_window(&frame),
            declared_window(&plain),
            "{level:?}: dictionary frame declares a different window"
        );
    }
}

#[test]
fn far_offsets_survive_the_c_reference_decoder() {
    let mut levels: Vec<CompressionLevel> = [-1000, -100, -5, -3, -1]
        .into_iter()
        .chain(1..=HIGHEST_ROUNDTRIPPABLE_LEVEL)
        .map(CompressionLevel::Level)
        .collect();
    levels.extend([
        CompressionLevel::Fastest,
        CompressionLevel::Default,
        CompressionLevel::Better,
        CompressionLevel::Best,
        CompressionLevel::Uncompressed,
    ]);

    for (kind, data) in far_offset_inputs() {
        for &level in &levels {
            // Streaming encoder (always emits explicit Window_Descriptor).
            let streamed = stream_compress(&data, level);
            let window = declared_window(&streamed);
            let back = zstd::stream::decode_all(streamed.as_slice()).unwrap_or_else(|e| {
                panic!("stream {kind} {level:?} (declared window {window}): C zstd: {e}")
            });
            assert!(
                back == data,
                "stream {kind} {level:?} (declared window {window}): C zstd decoded different bytes"
            );

            // One-shot Compressor (Single_Segment or Window_Descriptor).
            let oneshot = zenzstd::compress(&data, level);
            let back_os = zstd::stream::decode_all(oneshot.as_slice())
                .unwrap_or_else(|e| panic!("oneshot {kind} {level:?}: C zstd: {e}"));
            assert!(
                back_os == data,
                "oneshot {kind} {level:?}: C zstd decoded different bytes"
            );
        }
    }
}
