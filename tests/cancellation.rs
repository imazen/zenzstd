//! Cooperative cancellation (`enough::Stop`) in `Decompressor`, `Compressor`,
//! and `stream::Decoder`.

use std::io::Read;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use zenzstd::{
    CompressError, CompressionLevel, Compressor, DecompressError, Decompressor, Stop, StopReason,
    Unstoppable, stream,
};

/// A stop source that lets `remaining` polls pass, then reports `Cancelled`.
/// Tracks total polls observed so tests can prove the check fired *inside* the
/// block loop rather than only at frame entry.
struct FailAfter {
    remaining: AtomicUsize,
    polls: AtomicUsize,
}

impl FailAfter {
    fn new(remaining: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(remaining),
            polls: AtomicUsize::new(0),
        }
    }

    fn polls(&self) -> usize {
        self.polls.load(Ordering::Relaxed)
    }
}

impl Stop for FailAfter {
    fn check(&self) -> Result<(), StopReason> {
        self.polls.fetch_add(1, Ordering::Relaxed);
        let n = self.remaining.load(Ordering::Relaxed);
        if n == 0 {
            Err(StopReason::Cancelled)
        } else {
            self.remaining.store(n - 1, Ordering::Relaxed);
            Ok(())
        }
    }

    fn should_stop(&self) -> bool {
        self.remaining.load(Ordering::Relaxed) == 0
    }
}

fn multi_block_frame() -> (Vec<u8>, Vec<u8>) {
    // 512 KiB of compressible data => 4 zstd blocks (128 KiB each).
    let raw = vec![b'a'; 512 * 1024];
    let compressed = zenzstd::compress(&raw, CompressionLevel::Level(1));
    (raw, compressed)
}

#[test]
fn decompressor_polls_stop_per_block() {
    let (raw, compressed) = multi_block_frame();

    // Sanity: without a stop the frame decodes fully.
    let mut dec = Decompressor::new();
    assert_eq!(
        dec.decompress_to_vec(&compressed, Unstoppable).unwrap(),
        raw
    );

    // Allowing 2 polls lets frame entry + block 0 proceed; block 1 cancels.
    let stop = FailAfter::new(2);
    let mut out = vec![0u8; raw.len()];
    let err = dec.decompress(&compressed, &mut out, &stop).unwrap_err();
    assert_eq!(err, DecompressError::Cancelled(StopReason::Cancelled));
    assert!(
        stop.polls() >= 3,
        "expected per-block polling inside decode loop, got {} polls",
        stop.polls()
    );

    // Reusing the same Decompressor with Unstoppable restores full decoding.
    let outcome = dec.decompress(&compressed, &mut out, Unstoppable).unwrap();
    assert_eq!(outcome.output_written(), raw.len());
    assert_eq!(out, raw);

    // Vec path polls per block as well and rolls back partial writes on error.
    let stop_vec = FailAfter::new(2);
    let mut buf = vec![0x5Au8; 16];
    let err = dec
        .decompress_into(&compressed, &mut buf, &stop_vec)
        .unwrap_err();
    assert_eq!(err, DecompressError::Cancelled(StopReason::Cancelled));
    assert_eq!(buf.len(), 16);
    assert!(stop_vec.polls() >= 3);
}

#[test]
fn decompressor_honours_pre_stopped_token() {
    let (raw, compressed) = multi_block_frame();
    let mut dec = Decompressor::new();

    let stop = FailAfter::new(0);
    let err = dec.decompress_to_vec(&compressed, &stop).unwrap_err();
    assert_eq!(err, DecompressError::Cancelled(StopReason::Cancelled));

    let stop_slice = FailAfter::new(0);
    let mut out = vec![0u8; raw.len()];
    let err = dec
        .decompress(&compressed, &mut out, &stop_slice)
        .unwrap_err();
    assert_eq!(err, DecompressError::Cancelled(StopReason::Cancelled));
}

#[test]
fn compressor_polls_stop_per_block() {
    let (raw, _) = multi_block_frame();
    let mut comp = Compressor::new(CompressionLevel::Level(1));

    // Pre-stopped token cancels immediately.
    let stop0 = FailAfter::new(0);
    let err = comp.compress_to_vec(&raw, &stop0).unwrap_err();
    assert_eq!(err, CompressError::Cancelled(StopReason::Cancelled));

    // Mid-frame cancellation during the 4-block encode loop.
    let stop2 = FailAfter::new(2);
    let mut out = vec![0xCCu8; 8];
    let err = comp.compress_into(&raw, &mut out, &stop2).unwrap_err();
    assert_eq!(err, CompressError::Cancelled(StopReason::Cancelled));
    assert_eq!(out.len(), 8);
    assert!(stop2.polls() >= 3);

    // Subsequent Unstoppable call succeeds on the same Compressor.
    let frame = comp.compress_to_vec(&raw, Unstoppable).unwrap();
    assert_eq!(zenzstd::decompress(&frame, raw.len()).unwrap(), raw);
}

#[test]
fn streaming_decoder_forwards_stop() {
    let (raw, compressed) = multi_block_frame();

    let mut sdec = stream::Decoder::new(&compressed[..])
        .unwrap()
        .with_stop(Arc::new(FailAfter::new(0)));
    let mut out = Vec::new();
    let err = sdec.read_to_end(&mut out).unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("Cancelled") || out.len() < raw.len(),
        "expected cancellation error, got {msg}"
    );

    // Mid-stream cancellation via set_stop.
    let mut sdec2 = stream::Decoder::new(&compressed[..]).unwrap();
    sdec2.set_stop(Arc::new(FailAfter::new(1)));
    let mut out2 = Vec::new();
    let err2 = sdec2.read_to_end(&mut out2).unwrap_err();
    let msg2 = format!("{err2:?}");
    assert!(
        msg2.contains("Cancelled") || out2.len() < raw.len(),
        "expected mid-stream cancellation error, got {msg2}"
    );
}
