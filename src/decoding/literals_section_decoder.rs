//! This module contains the decompress_literals function, used to take a
//! parsed literals header and a source and decompress it.

use super::super::blocks::literals_section::{LiteralsSection, LiteralsSectionType};
use super::scratch::HuffmanScratch;
use crate::decoding::errors::DecompressLiteralsError;
use crate::huff0::HuffmanTable;
use alloc::vec::Vec;

/// Decode and decompress the provided literals section into `target`, returning the number of bytes read.
pub fn decode_literals(
    section: &LiteralsSection,
    scratch: &mut HuffmanScratch,
    source: &[u8],
    target: &mut Vec<u8>,
) -> Result<u32, DecompressLiteralsError> {
    match section.ls_type {
        LiteralsSectionType::Raw => {
            target.extend(&source[0..section.regenerated_size as usize]);
            Ok(section.regenerated_size)
        }
        LiteralsSectionType::RLE => {
            target.resize(target.len() + section.regenerated_size as usize, source[0]);
            Ok(1)
        }
        LiteralsSectionType::Compressed | LiteralsSectionType::Treeless => {
            let bytes_read = decompress_literals(section, scratch, source, target)?;

            //return sum of used bytes
            Ok(bytes_read)
        }
    }
}

/// Decode literals without unnecessary copying or zero-initialization:
/// - For `Raw` literals, returns `None` (caller borrows `&source[..regen_size]` directly).
/// - For `RLE`, `Compressed`, and `Treeless`, writes decoded bytes into `literals_buf[..regen_size]`
///   while ensuring at least `regen_size + 32` bytes are allocated (so wild 16/32-byte copies
///   never need a tail check on `literals_buf`), returning `Some(bytes_read)`.
pub(crate) fn decode_literals_into_scratch(
    section: &LiteralsSection,
    scratch: &mut HuffmanScratch,
    source: &[u8],
    literals_buf: &mut Vec<u8>,
) -> Result<(bool, u32), DecompressLiteralsError> {
    let regen_size = section.regenerated_size as usize;
    match section.ls_type {
        LiteralsSectionType::Raw => Ok((false, section.regenerated_size)),
        LiteralsSectionType::RLE => {
            let need = regen_size + 32;
            if literals_buf.len() < need {
                literals_buf.resize(need, 0);
            }
            literals_buf[..regen_size].fill(source[0]);
            Ok((true, 1))
        }
        LiteralsSectionType::Compressed | LiteralsSectionType::Treeless => {
            let need = regen_size + 32;
            if literals_buf.len() < need {
                literals_buf.resize(need, 0);
            }
            let bytes_read = decompress_literals_into_slice(
                section,
                scratch,
                source,
                &mut literals_buf[..regen_size],
            )?;
            Ok((true, bytes_read))
        }
    }
}

/// Decode non-`Raw` literals directly into a caller-provided slice `dest`
/// (whose length must equal `section.regenerated_size`). Used by the direct
/// frame decoder to place literals directly into an unused tail region of the
/// output buffer (`ZSTD_split`) without polluting L2 cache with `literals_buffer`.
pub(crate) fn decode_non_raw_literals_into_slice(
    section: &LiteralsSection,
    scratch: &mut HuffmanScratch,
    source: &[u8],
    dest: &mut [u8],
) -> Result<u32, DecompressLiteralsError> {
    match section.ls_type {
        LiteralsSectionType::RLE => {
            dest.fill(source[0]);
            Ok(1)
        }
        LiteralsSectionType::Compressed | LiteralsSectionType::Treeless => {
            decompress_literals_into_slice(section, scratch, source, dest)
        }
        LiteralsSectionType::Raw => unreachable!(),
    }
}

/// Decompress the provided literals section and source into `out_slice` (whose length
/// must equal `section.regenerated_size`).
#[inline(never)]
fn decompress_literals_into_slice(
    section: &LiteralsSection,
    scratch: &mut HuffmanScratch,
    source: &[u8],
    out_slice: &mut [u8],
) -> Result<u32, DecompressLiteralsError> {
    use DecompressLiteralsError as err;

    let compressed_size = section.compressed_size.ok_or(err::MissingCompressedSize)? as usize;
    let num_streams = section.num_streams.ok_or(err::MissingNumStreams)?;
    let regen_size = section.regenerated_size as usize;

    let source = &source[0..compressed_size];
    let mut bytes_read = 0;

    match section.ls_type {
        LiteralsSectionType::Compressed => {
            scratch.dirty = true;
            bytes_read += scratch.table.build_decoder_with_scratch(
                source,
                &mut scratch.weight_fse,
                &mut scratch.sorted_syms,
            )?;
            vprintln!("Built huffman table using {} bytes", bytes_read);
        }
        LiteralsSectionType::Treeless if scratch.table.max_num_bits == 0 => {
            return Err(err::UninitializedHuffmanTable);
        }
        LiteralsSectionType::Treeless => {}
        _ => {}
    }

    let source = &source[bytes_read as usize..];

    if num_streams == 4 {
        if source.len() < 6 {
            return Err(err::MissingBytesForJumpHeader { got: source.len() });
        }
        let jump1 = source[0] as usize + ((source[1] as usize) << 8);
        let jump2 = jump1 + source[2] as usize + ((source[3] as usize) << 8);
        let jump3 = jump2 + source[4] as usize + ((source[5] as usize) << 8);
        bytes_read += 6;
        let source = &source[6..];

        if source.len() < jump3 {
            return Err(err::MissingBytesForLiterals {
                got: source.len(),
                needed: jump3,
            });
        }

        let seg = regen_size.div_ceil(4);
        if seg * 3 > regen_size {
            return Err(err::DecodedLiteralCountMismatch {
                decoded: 0,
                expected: regen_size,
            });
        }

        decode_huffman_4streams(
            source,
            [jump1, jump2, jump3],
            &mut scratch.table,
            out_slice,
            seg,
        )?;

        bytes_read += source.len() as u32;
    } else {
        assert!(num_streams == 1);
        decode_huffman_1stream(source, &scratch.table, out_slice)?;
        bytes_read += source.len() as u32;
    }

    Ok(bytes_read)
}

/// Decompress the provided literals section and source into the provided `target`.
/// This function is used when the literals section is `Compressed` or `Treeless`
///
/// Returns the number of bytes read.
fn decompress_literals(
    section: &LiteralsSection,
    scratch: &mut HuffmanScratch,
    source: &[u8],
    target: &mut Vec<u8>,
) -> Result<u32, DecompressLiteralsError> {
    let regen_size = section.regenerated_size as usize;
    let base = target.len();
    target.resize(base + regen_size, 0);
    match decompress_literals_into_slice(
        section,
        scratch,
        source,
        &mut target[base..base + regen_size],
    ) {
        Ok(bytes_read) => {
            if target.len() != regen_size {
                return Err(DecompressLiteralsError::DecodedLiteralCountMismatch {
                    decoded: target.len(),
                    expected: regen_size,
                });
            }
            Ok(bytes_read)
        }
        Err(e) => {
            target.truncate(base);
            Err(e)
        }
    }
}

#[inline(always)]
fn init_stream_pad(stream: &[u8]) -> Result<u8, DecompressLiteralsError> {
    let Some(&last) = stream.last() else {
        return Err(DecompressLiteralsError::ExtraPadding { skipped_bits: 9 });
    };
    if last == 0 {
        return Err(DecompressLiteralsError::ExtraPadding { skipped_bits: 9 });
    }
    Ok(last.leading_zeros() as u8 + 1)
}

#[inline(always)]
fn load_u64_le(stream: &[u8], idx: usize) -> u64 {
    let chunk: &[u8; 8] = stream[idx..idx + 8].try_into().unwrap();
    u64::from_le_bytes(*chunk)
}

/// Drain a single Huffman stream down to `< 64` remaining bits, starting from
/// an already-loaded sentinel-bit register `b` inside `stream[..r_len]`.
#[inline(always)]
fn drain_stream_to_under64(
    stream: &[u8],
    table: &[u16; 2048],
    r_len: usize,
    mut b: u64,
    out: &mut [u8],
    mut pos: usize,
) -> (isize, usize) {
    let mut tz = b.trailing_zeros() as usize;
    let mut bits_rem = (r_len * 8) as isize - tz as isize;

    while tz <= 52 && bits_rem >= 64 && pos < out.len() {
        let e = table[(b >> 53) as usize];
        out[pos] = (e >> 8) as u8;
        pos += 1;
        let n = e as u8;
        b <<= n;
        tz += n as usize;
        bits_rem -= n as isize;
    }

    while bits_rem >= 64 && pos < out.len() {
        let total_bytes = (bits_rem as usize).div_ceil(8);
        let idx = total_bytes - 8;
        let bit_off = (total_bytes * 8 - bits_rem as usize) as u8;
        let mut w = load_u64_le(stream, idx) << bit_off;
        let mut avail = 64 - bit_off as isize;
        while avail >= 11 && bits_rem >= 64 && pos < out.len() {
            let e = table[(w >> 53) as usize];
            out[pos] = (e >> 8) as u8;
            pos += 1;
            let n = e as u8;
            w <<= n;
            avail -= n as isize;
            bits_rem -= n as isize;
        }
    }

    (bits_rem, pos)
}

#[inline(always)]
fn load_final_under64(stream: &[u8], bits_rem: isize) -> u64 {
    // `bits_rem >= 64` only when the stream's output segment filled first
    // (corrupt input); `finish_final_reg` then reports the mismatch.
    if bits_rem <= 0 || bits_rem >= 64 {
        return 0;
    }
    let shift = 64 - bits_rem as usize;
    if stream.len() >= 8 {
        u64::from_le_bytes(stream[..8].try_into().unwrap()) << shift
    } else {
        let nbytes = (bits_rem as usize).div_ceil(8);
        let mut raw = 0u64;
        for (i, &byte) in stream[..nbytes].iter().enumerate() {
            raw |= (byte as u64) << (i * 8);
        }
        raw << shift
    }
}

#[inline(always)]
fn finish_final_reg(
    table: &[u16; 2048],
    mut f: u64,
    mut bits_rem: isize,
    out: &mut [u8],
    mut pos: usize,
) -> Result<(), DecompressLiteralsError> {
    while bits_rem > 0 && pos < out.len() {
        let e = table[(f >> 53) as usize];
        out[pos] = (e >> 8) as u8;
        pos += 1;
        let n = e as u8;
        f <<= n;
        bits_rem -= n as isize;
    }
    if bits_rem != 0 {
        return Err(DecompressLiteralsError::BitstreamReadMismatch {
            read_til: bits_rem,
            expected: 0,
        });
    }
    if pos != out.len() {
        return Err(DecompressLiteralsError::DecodedLiteralCountMismatch {
            decoded: pos,
            expected: out.len(),
        });
    }
    Ok(())
}

/// Core 4-stream tail drain: brings any stream with `>= 64` bits down below 64,
/// then decodes all four final `<= 63`-bit registers in 4-way lockstep (4x ILP
/// instead of 4 serial calls).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn drain_4streams_from_regs_body(
    source: &[u8],
    jumps: [usize; 3],
    table: &[u16; 2048],
    lens: [usize; 4],
    bs: [u64; 4],
    out: &mut [u8],
    seg: usize,
    pos: [usize; 4],
) -> Result<(), DecompressLiteralsError> {
    let [j1, j2, j3] = jumps;
    let s0 = &source[..j1];
    let s1 = &source[j1..j2];
    let s2 = &source[j2..j3];
    let s3 = &source[j3..];

    let (out0, rest) = out.split_at_mut(seg);
    let (out1, rest) = rest.split_at_mut(seg);
    let (out2, out3) = rest.split_at_mut(seg);

    let (mut br0, mut p0) = drain_stream_to_under64(s0, table, lens[0], bs[0], out0, pos[0]);
    let (mut br1, mut p1) = drain_stream_to_under64(s1, table, lens[1], bs[1], out1, pos[1]);
    let (mut br2, mut p2) = drain_stream_to_under64(s2, table, lens[2], bs[2], out2, pos[2]);
    let (mut br3, mut p3) = drain_stream_to_under64(s3, table, lens[3], bs[3], out3, pos[3]);

    let mut f0 = load_final_under64(s0, br0);
    let mut f1 = load_final_under64(s1, br1);
    let mut f2 = load_final_under64(s2, br2);
    let mut f3 = load_final_under64(s3, br3);

    // 4-way interleaved drain across all 4 final registers (exploits 4x ILP).
    while br0 > 0
        && br1 > 0
        && br2 > 0
        && br3 > 0
        && p0 < out0.len()
        && p1 < out1.len()
        && p2 < out2.len()
        && p3 < out3.len()
    {
        let e0 = table[(f0 >> 53) as usize];
        out0[p0] = (e0 >> 8) as u8;
        p0 += 1;
        let n0 = e0 as u8;
        f0 <<= n0;
        br0 -= n0 as isize;

        let e1 = table[(f1 >> 53) as usize];
        out1[p1] = (e1 >> 8) as u8;
        p1 += 1;
        let n1 = e1 as u8;
        f1 <<= n1;
        br1 -= n1 as isize;

        let e2 = table[(f2 >> 53) as usize];
        out2[p2] = (e2 >> 8) as u8;
        p2 += 1;
        let n2 = e2 as u8;
        f2 <<= n2;
        br2 -= n2 as isize;

        let e3 = table[(f3 >> 53) as usize];
        out3[p3] = (e3 >> 8) as u8;
        p3 += 1;
        let n3 = e3 as u8;
        f3 <<= n3;
        br3 -= n3 as isize;
    }

    finish_final_reg(table, f0, br0, out0, p0)?;
    finish_final_reg(table, f1, br1, out1, p1)?;
    finish_final_reg(table, f2, br2, out2, p2)?;
    finish_final_reg(table, f3, br3, out3, p3)?;
    Ok(())
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_4streams_from_regs_v3(
    _token: archmage::X64V3Token,
    source: &[u8],
    jumps: [usize; 3],
    table: &[u16; 2048],
    lens: [usize; 4],
    bs: [u64; 4],
    out: &mut [u8],
    seg: usize,
    pos: [usize; 4],
) -> Result<(), DecompressLiteralsError> {
    drain_4streams_from_regs_body(source, jumps, table, lens, bs, out, seg, pos)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_4streams_from_regs_scalar(
    source: &[u8],
    jumps: [usize; 3],
    table: &[u16; 2048],
    lens: [usize; 4],
    bs: [u64; 4],
    out: &mut [u8],
    seg: usize,
    pos: [usize; 4],
) -> Result<(), DecompressLiteralsError> {
    drain_4streams_from_regs_body(source, jumps, table, lens, bs, out, seg, pos)
}

/// Tail decoder for a single Huffman stream (shared by 4-stream X1 and
/// `finish_stream_tail`). Reads final `<= 63` bits via a single `u64` load
/// when `stream.len() >= 8` (eliminating libc `memcpy` PLT calls!).
#[inline(always)]
fn drain_stream_tail_inline(
    stream: &[u8],
    table: &[u16; 2048],
    mut bits_rem: isize,
    out: &mut [u8],
    mut pos: usize,
) -> Result<(), DecompressLiteralsError> {
    while bits_rem >= 64 && pos < out.len() {
        let total_bytes = (bits_rem as usize).div_ceil(8);
        let idx = total_bytes - 8;
        let bit_off = (total_bytes * 8 - bits_rem as usize) as u8;
        let mut b = load_u64_le(stream, idx) << bit_off;
        let mut avail = 64 - bit_off as isize;
        while avail >= 11 && bits_rem >= 64 && pos < out.len() {
            let e = table[(b >> 53) as usize];
            out[pos] = (e >> 8) as u8;
            pos += 1;
            let n = e as u8;
            b <<= n;
            avail -= n as isize;
            bits_rem -= n as isize;
        }
    }

    // Final <= 63 bits: when `stream.len() >= 8`, left-shifting `stream[..8]`
    // by `64 - bits_rem` naturally discards bytes above `bits_rem` and pads
    // trailing zeros in a single register load (zero `memcpy` calls!).
    // `bits_rem >= 64` here means `out` filled with bits still unread
    // (corrupt input): skip straight to the `BitstreamReadMismatch` error.
    if bits_rem > 0 && bits_rem < 64 {
        let shift = 64 - bits_rem as usize;
        let mut b = if stream.len() >= 8 {
            u64::from_le_bytes(stream[..8].try_into().unwrap()) << shift
        } else {
            let nbytes = (bits_rem as usize).div_ceil(8);
            let mut raw = 0u64;
            for (i, &byte) in stream[..nbytes].iter().enumerate() {
                raw |= (byte as u64) << (i * 8);
            }
            raw << shift
        };
        while bits_rem > 0 && pos < out.len() {
            let e = table[(b >> 53) as usize];
            out[pos] = (e >> 8) as u8;
            pos += 1;
            let n = e as u8;
            b = if n < 64 { b << n } else { 0 };
            bits_rem -= n as isize;
        }
    }

    if bits_rem != 0 {
        return Err(DecompressLiteralsError::BitstreamReadMismatch {
            read_til: bits_rem,
            expected: 0,
        });
    }
    if pos != out.len() {
        return Err(DecompressLiteralsError::DecodedLiteralCountMismatch {
            decoded: pos,
            expected: out.len(),
        });
    }
    Ok(())
}

/// Finish decoding the remaining tail of a single Huffman stream into `out`,
/// verifying exact consumption of all remaining bits and exact output length.
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
fn finish_stream_tail(
    stream: &[u8],
    table: &[u16; 2048],
    bits_rem: isize,
    out: &mut [u8],
    pos: usize,
) -> Result<(), DecompressLiteralsError> {
    drain_stream_tail_inline(stream, table, bits_rem, out, pos)
}

/// Hot-loop-only 4-stream X1 kernel body (`#[inline(always)]` into `_v3`/`_scalar`
/// wrappers so `decode_huffman_4streams` dispatches CPUID once for loop + tail).
///
/// Hoists the safe iteration count `safe_iters = min(n5 - k, min_avail / 7)` before
/// entering a branch-free, zero-bounds-check inner loop with bit-count accumulators
/// (zero `tzcnt`, zero `| 1`, fused BMI2 `shlx` load+shift).
#[inline(always)]
fn decode_huffman_4streams_loop_body(
    table: &[u16; 2048],
    source: &[u8],
    jumps: [usize; 3],
    pads: [u8; 4],
    out: &mut [u8],
    seg: usize,
) -> (usize, [usize; 4], [u64; 4]) {
    let [j1, j2, j3] = jumps;
    let [pad0, pad1, pad2, pad3] = pads;

    let end0 = j1 - (pad0 >> 3) as usize;
    let end1 = j2 - (pad1 >> 3) as usize;
    let end2 = j3 - (pad2 >> 3) as usize;
    let end3 = source.len() - (pad3 >> 3) as usize;
    if source.len() < 8 || end0 < 8 || end1 < j1 + 8 || end2 < j2 + 8 || end3 < j3 + 8 {
        unreachable!();
    }

    let max_idx = source.len() - 8;
    let mut pos0 = end0 - 8;
    let mut pos1 = end1 - 8;
    let mut pos2 = end2 - 8;
    let mut pos3 = end3 - 8;

    let mut c0 = (pad0 & 7) as usize;
    let mut c1 = (pad1 & 7) as usize;
    let mut c2 = (pad2 & 7) as usize;
    let mut c3 = (pad3 & 7) as usize;

    let mut b0 = u64::from_le_bytes(source[pos0..pos0 + 8].try_into().unwrap()) << c0;
    let mut b1 = u64::from_le_bytes(source[pos1..pos1 + 8].try_into().unwrap()) << c1;
    let mut b2 = u64::from_le_bytes(source[pos2..pos2 + 8].try_into().unwrap()) << c2;
    let mut b3 = u64::from_le_bytes(source[pos3..pos3 + 8].try_into().unwrap()) << c3;

    let (out0, rest) = out.split_at_mut(seg);
    let (out1, rest) = rest.split_at_mut(seg);
    let (out2, out3) = rest.split_at_mut(seg);

    let n5 = out3.len() / 5;
    let n_bytes = n5 * 5;
    let (o0, _) = out0[..n_bytes].as_chunks_mut::<5>();
    let (o1, _) = out1[..n_bytes].as_chunks_mut::<5>();
    let (o2, _) = out2[..n_bytes].as_chunks_mut::<5>();
    let (o3, _) = out3[..n_bytes].as_chunks_mut::<5>();

    let mut k = 0usize;
    while k < n5 {
        // Each 5-symbol round consumes at most 5 * 11 = 55 bits -> at most 7 bytes per stream.
        let min_avail = pos0.min(pos1 - j1).min(pos2 - j2).min(pos3 - j3);
        let safe_iters = (n5 - k).min(min_avail / 7);
        if safe_iters == 0 {
            break;
        }

        let s0 = &mut o0[k..k + safe_iters];
        let s1 = &mut o1[k..k + safe_iters];
        let s2 = &mut o2[k..k + safe_iters];
        let s3 = &mut o3[k..k + safe_iters];

        macro_rules! step_x1_acc {
            ($d0:ident, $d1:ident, $d2:ident, $d3:ident, $idx:expr) => {{
                let e0 = table[(b0 >> 53) as usize];
                b0 <<= e0 as u8;
                c0 += (e0 as u8) as usize;
                $d0[$idx] = (e0 >> 8) as u8;

                let e1 = table[(b1 >> 53) as usize];
                b1 <<= e1 as u8;
                c1 += (e1 as u8) as usize;
                $d1[$idx] = (e1 >> 8) as u8;

                let e2 = table[(b2 >> 53) as usize];
                b2 <<= e2 as u8;
                c2 += (e2 as u8) as usize;
                $d2[$idx] = (e2 >> 8) as u8;

                let e3 = table[(b3 >> 53) as usize];
                b3 <<= e3 as u8;
                c3 += (e3 as u8) as usize;
                $d3[$idx] = (e3 >> 8) as u8;
            }};
        }

        let mut done = 0usize;
        for i in 0..safe_iters {
            let d0 = &mut s0[i];
            let d1 = &mut s1[i];
            let d2 = &mut s2[i];
            let d3 = &mut s3[i];

            step_x1_acc!(d0, d1, d2, d3, 0);
            step_x1_acc!(d0, d1, d2, d3, 1);
            step_x1_acc!(d0, d1, d2, d3, 2);
            step_x1_acc!(d0, d1, d2, d3, 3);

            // 5th symbol + interleaved refill per stream: starts stream 0's L1d reload
            // while streams 1..3 finish their 5th decode (hiding reload latency).
            // `usize` `c0..c3` avoids 8-bit partial-reg writes and `shr %dil + movzbl`.
            let e0 = table[(b0 >> 53) as usize];
            c0 += (e0 as u8) as usize;
            d0[4] = (e0 >> 8) as u8;
            pos0 = pos0.wrapping_sub(c0 >> 3);
            c0 &= 7;
            if pos0 > max_idx {
                break;
            }
            b0 = u64::from_le_bytes(source[pos0..pos0 + 8].try_into().unwrap()) << c0;

            let e1 = table[(b1 >> 53) as usize];
            c1 += (e1 as u8) as usize;
            d1[4] = (e1 >> 8) as u8;
            pos1 = pos1.wrapping_sub(c1 >> 3);
            c1 &= 7;
            if pos1 > max_idx {
                break;
            }
            b1 = u64::from_le_bytes(source[pos1..pos1 + 8].try_into().unwrap()) << c1;

            let e2 = table[(b2 >> 53) as usize];
            c2 += (e2 as u8) as usize;
            d2[4] = (e2 >> 8) as u8;
            pos2 = pos2.wrapping_sub(c2 >> 3);
            c2 &= 7;
            if pos2 > max_idx {
                break;
            }
            b2 = u64::from_le_bytes(source[pos2..pos2 + 8].try_into().unwrap()) << c2;

            let e3 = table[(b3 >> 53) as usize];
            c3 += (e3 as u8) as usize;
            d3[4] = (e3 >> 8) as u8;
            pos3 = pos3.wrapping_sub(c3 >> 3);
            c3 &= 7;
            if pos3 > max_idx {
                break;
            }
            b3 = u64::from_le_bytes(source[pos3..pos3 + 8].try_into().unwrap()) << c3;

            done = i + 1;
        }

        k += done;
        if done < safe_iters {
            break;
        }
    }

    // Restore sentinel bit (`(raw | 1) << c == (raw << c) | (1 << c)`) for tail drain.
    b0 |= 1u64 << c0;
    b1 |= 1u64 << c1;
    b2 |= 1u64 << c2;
    b3 |= 1u64 << c3;

    // Consume one final 5-symbol round directly from the already-loaded `b0..b3`
    // (`>= 56` valid bits each) before handing off to per-stream tail drain.
    if k < n5 {
        let d0 = &mut o0[k];
        let d1 = &mut o1[k];
        let d2 = &mut o2[k];
        let d3 = &mut o3[k];
        for idx in 0..5 {
            let e0 = table[(b0 >> 53) as usize];
            b0 <<= e0 as u8;
            d0[idx] = (e0 >> 8) as u8;
            let e1 = table[(b1 >> 53) as usize];
            b1 <<= e1 as u8;
            d1[idx] = (e1 >> 8) as u8;
            let e2 = table[(b2 >> 53) as usize];
            b2 <<= e2 as u8;
            d2[idx] = (e2 >> 8) as u8;
            let e3 = table[(b3 >> 53) as usize];
            b3 <<= e3 as u8;
            d3[idx] = (e3 >> 8) as u8;
        }
        k += 1;
    }

    (
        k * 5,
        [pos0 + 8, pos1 + 8 - j1, pos2 + 8 - j2, pos3 + 8 - j3],
        [b0, b1, b2, b3],
    )
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
#[inline(never)]
fn decode_huffman_4streams_loop_v3(
    _token: archmage::X64V3Token,
    table: &[u16; 2048],
    source: &[u8],
    jumps: [usize; 3],
    pads: [u8; 4],
    out: &mut [u8],
    seg: usize,
) -> (usize, [usize; 4], [u64; 4]) {
    decode_huffman_4streams_loop_body(table, source, jumps, pads, out, seg)
}

#[inline(never)]
fn decode_huffman_4streams_loop_scalar(
    table: &[u16; 2048],
    source: &[u8],
    jumps: [usize; 3],
    pads: [u8; 4],
    out: &mut [u8],
    seg: usize,
) -> (usize, [usize; 4], [u64; 4]) {
    decode_huffman_4streams_loop_body(table, source, jumps, pads, out, seg)
}

/// 2-stream interleaved 12-bit X2 drain for lagging stream pairs (2x ILP,
/// BMI2 `shlx`/`tzcnt` via caller's target feature, zero bounds checks).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn drain_2streams_x2_body(
    table_x2: &[u32; 4096],
    source: &[u8],
    min_a: usize,
    min_b: usize,
    max_idx: usize,
    pos_a: &mut usize,
    pos_b: &mut usize,
    ba: &mut u64,
    bb: &mut u64,
    out: &mut [u8],
    op_a: &mut usize,
    op_b: &mut usize,
    end_a: usize,
    end_b: usize,
) {
    let mut pa = *pos_a;
    let mut pb = *pos_b;
    let mut la = *ba;
    let mut lb = *bb;
    let mut da = *op_a;
    let mut db = *op_b;
    let mut buf = [0u8; 258];

    while da + 128 <= end_a && db + 128 <= end_b && pa >= min_a + 90 && pb >= min_b + 90 {
        let mut ia = 0usize;
        let mut ib = 128usize;
        for _ in 0..15 {
            for _ in 0..3 {
                let ea = table_x2[(la >> 52) as usize];
                la <<= ea as u8;
                let ka = ia & 255;
                buf[ka..ka + 2].copy_from_slice(&((ea >> 8) as u16).to_le_bytes());
                ia += (ea >> 24) as usize;

                let eb = table_x2[(lb >> 52) as usize];
                lb <<= eb as u8;
                let kb = ib & 255;
                buf[kb..kb + 2].copy_from_slice(&((eb >> 8) as u16).to_le_bytes());
                ib += (eb >> 24) as usize;
            }
            let ea = table_x2[(la >> 52) as usize];
            la <<= ea as u8;
            let ka = ia & 255;
            buf[ka..ka + 2].copy_from_slice(&((ea >> 8) as u16).to_le_bytes());
            ia += (ea >> 24) as usize;
            let tza = la.trailing_zeros() as usize;
            pa = pa.wrapping_sub(tza >> 3);
            if pa > max_idx {
                break;
            }
            la = (u64::from_le_bytes(source[pa..pa + 8].try_into().unwrap()) | 1) << (tza & 7);

            let eb = table_x2[(lb >> 52) as usize];
            lb <<= eb as u8;
            let kb = ib & 255;
            buf[kb..kb + 2].copy_from_slice(&((eb >> 8) as u16).to_le_bytes());
            ib += (eb >> 24) as usize;
            let tzb = lb.trailing_zeros() as usize;
            pb = pb.wrapping_sub(tzb >> 3);
            if pb > max_idx {
                break;
            }
            lb = (u64::from_le_bytes(source[pb..pb + 8].try_into().unwrap()) | 1) << (tzb & 7);
        }
        out[da..da + 128].copy_from_slice(&buf[0..128]);
        da += ia;
        out[db..db + 128].copy_from_slice(&buf[128..256]);
        db += ib - 128;
    }

    *pos_a = pa;
    *pos_b = pb;
    *ba = la;
    *bb = lb;
    *op_a = da;
    *op_b = db;
}

/// Compact single-stream 12-bit X2 drain for a single remaining lagging stream.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn drain_1stream_x2_body(
    table_x2: &[u32; 4096],
    source: &[u8],
    min_pos: usize,
    max_idx: usize,
    pos: &mut usize,
    b: &mut u64,
    out: &mut [u8],
    op: &mut usize,
    end_p: usize,
) {
    let mut lp = *pos;
    let mut lb = *b;
    let mut dst_p = *op;
    let mut buf = [0u8; 66];

    while dst_p + 64 <= end_p && lp >= min_pos + 42 {
        let mut bp = 0usize;
        for _ in 0..7 {
            let e0 = table_x2[(lb >> 52) as usize];
            lb <<= e0 as u8;
            let idx = bp & 63;
            buf[idx..idx + 2].copy_from_slice(&((e0 >> 8) as u16).to_le_bytes());
            bp += (e0 >> 24) as usize;

            let e1 = table_x2[(lb >> 52) as usize];
            lb <<= e1 as u8;
            let idx = bp & 63;
            buf[idx..idx + 2].copy_from_slice(&((e1 >> 8) as u16).to_le_bytes());
            bp += (e1 >> 24) as usize;

            let e2 = table_x2[(lb >> 52) as usize];
            lb <<= e2 as u8;
            let idx = bp & 63;
            buf[idx..idx + 2].copy_from_slice(&((e2 >> 8) as u16).to_le_bytes());
            bp += (e2 >> 24) as usize;

            let e3 = table_x2[(lb >> 52) as usize];
            lb <<= e3 as u8;
            let idx = bp & 63;
            buf[idx..idx + 2].copy_from_slice(&((e3 >> 8) as u16).to_le_bytes());
            bp += (e3 >> 24) as usize;

            let tz = lb.trailing_zeros() as usize;
            lp = lp.wrapping_sub(tz >> 3);
            if lp > max_idx {
                break;
            }
            lb = (u64::from_le_bytes(source[lp..lp + 8].try_into().unwrap()) | 1) << (tz & 7);
        }
        out[dst_p..dst_p + 64].copy_from_slice(&buf[..64]);
        dst_p += bp;
    }

    *pos = lp;
    *b = lb;
    *op = dst_p;
}

/// Out-of-line lagging-stream X2 drain (pair 2x ILP, then 1x for any lone straggler),
/// dispatched with the caller's target features (`v3` BMI2 on x86_64).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn drain_lagging_x2_body(
    table_x2: &[u32; 4096],
    source: &[u8],
    jumps: [usize; 3],
    max_idx: usize,
    pos: &mut [usize; 4],
    bs: &mut [u64; 4],
    out: &mut [u8],
    ops: &mut [usize; 4],
    ends: [usize; 4],
) {
    let mins = [0usize, jumps[0], jumps[1], jumps[2]];
    // Repeatedly pair any two active lagging streams in 2-way lockstep (2x ILP).
    loop {
        let mut a = 4usize;
        let mut b = 4usize;
        for i in 0..4 {
            if ops[i] + 128 <= ends[i] && pos[i] >= mins[i] + 90 {
                if a == 4 {
                    a = i;
                } else {
                    b = i;
                    break;
                }
            }
        }
        if b == 4 {
            break;
        }
        let (mut pa, mut pb) = (pos[a], pos[b]);
        let (mut ba, mut bb) = (bs[a], bs[b]);
        let (mut oa, mut ob) = (ops[a], ops[b]);
        drain_2streams_x2_body(
            table_x2, source, mins[a], mins[b], max_idx, &mut pa, &mut pb, &mut ba, &mut bb, out,
            &mut oa, &mut ob, ends[a], ends[b],
        );
        pos[a] = pa;
        pos[b] = pb;
        bs[a] = ba;
        bs[b] = bb;
        ops[a] = oa;
        ops[b] = ob;
    }
    // Finish any single remaining lagging stream down to < 64 output / < 42 input bytes.
    for i in 0..4 {
        if ops[i] + 64 <= ends[i] && pos[i] >= mins[i] + 42 {
            drain_1stream_x2_body(
                table_x2,
                source,
                mins[i],
                max_idx,
                &mut pos[i],
                &mut bs[i],
                out,
                &mut ops[i],
                ends[i],
            );
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_lagging_x2_v3(
    _token: archmage::X64V3Token,
    table_x2: &[u32; 4096],
    source: &[u8],
    jumps: [usize; 3],
    max_idx: usize,
    pos: &mut [usize; 4],
    bs: &mut [u64; 4],
    out: &mut [u8],
    ops: &mut [usize; 4],
    ends: [usize; 4],
) {
    drain_lagging_x2_body(table_x2, source, jumps, max_idx, pos, bs, out, ops, ends)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_lagging_x2_scalar(
    table_x2: &[u32; 4096],
    source: &[u8],
    jumps: [usize; 3],
    max_idx: usize,
    pos: &mut [usize; 4],
    bs: &mut [u64; 4],
    out: &mut [u8],
    ops: &mut [usize; 4],
    ends: [usize; 4],
) {
    drain_lagging_x2_body(table_x2, source, jumps, max_idx, pos, bs, out, ops, ends)
}

/// Zero-spill, zero-bounds-check 4-stream 12-bit X2 kernel body.
///
/// Uses sentinel-bit `tzcnt` refill (freeing all 4 `c0..c3` GP registers!) and
/// stages 15 × 4-lookup rounds (60–120 bytes/stream, <= 90 input bytes/stream)
/// into a 514-byte L1 stack buffer (`(%rsp)`, 0 base-pointer regs, 0 bounds
/// checks via `& 511`), flushing each stream with one 128-byte wild copy.
#[inline(always)]
fn decode_huffman_4streams_x2_loop_body(
    table_x2: &[u32; 4096],
    source: &[u8],
    jumps: [usize; 3],
    pads: [u8; 4],
    out: &mut [u8],
    seg: usize,
) -> ([usize; 4], [usize; 4], [u64; 4]) {
    let [j1, j2, j3] = jumps;
    let [pad0, pad1, pad2, pad3] = pads;

    let end0 = j1 - (pad0 >> 3) as usize;
    let end1 = j2 - (pad1 >> 3) as usize;
    let end2 = j3 - (pad2 >> 3) as usize;
    let end3 = source.len() - (pad3 >> 3) as usize;
    if source.len() < 8 || end0 < 8 || end1 < j1 + 8 || end2 < j2 + 8 || end3 < j3 + 8 {
        unreachable!();
    }

    let max_idx = source.len() - 8;
    let mut pos0 = end0 - 8;
    let mut pos1 = end1 - 8;
    let mut pos2 = end2 - 8;
    let mut pos3 = end3 - 8;

    let mut b0 = (u64::from_le_bytes(source[pos0..pos0 + 8].try_into().unwrap()) | 1) << (pad0 & 7);
    let mut b1 = (u64::from_le_bytes(source[pos1..pos1 + 8].try_into().unwrap()) | 1) << (pad1 & 7);
    let mut b2 = (u64::from_le_bytes(source[pos2..pos2 + 8].try_into().unwrap()) | 1) << (pad2 & 7);
    let mut b3 = (u64::from_le_bytes(source[pos3..pos3 + 8].try_into().unwrap()) | 1) << (pad3 & 7);

    let end_p0 = seg;
    let end_p1 = seg * 2;
    let end_p2 = seg * 3;
    let end_p3 = out.len();

    let mut op0 = 0usize;
    let mut op1 = seg;
    let mut op2 = seg * 2;
    let mut op3 = seg * 3;

    let mut buf = [0u8; 514];

    while op0 + 128 <= end_p0
        && op1 + 128 <= end_p1
        && op2 + 128 <= end_p2
        && op3 + 128 <= end_p3
        && pos0 >= 90
        && pos1 >= j1 + 90
        && pos2 >= j2 + 90
        && pos3 >= j3 + 90
    {
        let mut p0 = 0usize;
        let mut p1 = 128usize;
        let mut p2 = 256usize;
        let mut p3 = 384usize;

        macro_rules! step_x2_buf {
            () => {{
                let e0 = table_x2[(b0 >> 52) as usize];
                b0 <<= e0 as u8;
                let idx0 = p0 & 511;
                buf[idx0..idx0 + 2].copy_from_slice(&((e0 >> 8) as u16).to_le_bytes());
                p0 += (e0 >> 24) as usize;

                let e1 = table_x2[(b1 >> 52) as usize];
                b1 <<= e1 as u8;
                let idx1 = p1 & 511;
                buf[idx1..idx1 + 2].copy_from_slice(&((e1 >> 8) as u16).to_le_bytes());
                p1 += (e1 >> 24) as usize;

                let e2 = table_x2[(b2 >> 52) as usize];
                b2 <<= e2 as u8;
                let idx2 = p2 & 511;
                buf[idx2..idx2 + 2].copy_from_slice(&((e2 >> 8) as u16).to_le_bytes());
                p2 += (e2 >> 24) as usize;

                let e3 = table_x2[(b3 >> 52) as usize];
                b3 <<= e3 as u8;
                let idx3 = p3 & 511;
                buf[idx3..idx3 + 2].copy_from_slice(&((e3 >> 8) as u16).to_le_bytes());
                p3 += (e3 >> 24) as usize;
            }};
        }

        for _ in 0..15 {
            step_x2_buf!();
            step_x2_buf!();
            step_x2_buf!();

            // 4th lookup + interleaved sentinel-bit `tzcnt` refill per stream.
            let e0 = table_x2[(b0 >> 52) as usize];
            b0 <<= e0 as u8;
            let idx0 = p0 & 511;
            buf[idx0..idx0 + 2].copy_from_slice(&((e0 >> 8) as u16).to_le_bytes());
            p0 += (e0 >> 24) as usize;
            let tz0 = b0.trailing_zeros() as usize;
            pos0 = pos0.wrapping_sub(tz0 >> 3);
            if pos0 > max_idx {
                break;
            }
            b0 = (u64::from_le_bytes(source[pos0..pos0 + 8].try_into().unwrap()) | 1) << (tz0 & 7);

            let e1 = table_x2[(b1 >> 52) as usize];
            b1 <<= e1 as u8;
            let idx1 = p1 & 511;
            buf[idx1..idx1 + 2].copy_from_slice(&((e1 >> 8) as u16).to_le_bytes());
            p1 += (e1 >> 24) as usize;
            let tz1 = b1.trailing_zeros() as usize;
            pos1 = pos1.wrapping_sub(tz1 >> 3);
            if pos1 > max_idx {
                break;
            }
            b1 = (u64::from_le_bytes(source[pos1..pos1 + 8].try_into().unwrap()) | 1) << (tz1 & 7);

            let e2 = table_x2[(b2 >> 52) as usize];
            b2 <<= e2 as u8;
            let idx2 = p2 & 511;
            buf[idx2..idx2 + 2].copy_from_slice(&((e2 >> 8) as u16).to_le_bytes());
            p2 += (e2 >> 24) as usize;
            let tz2 = b2.trailing_zeros() as usize;
            pos2 = pos2.wrapping_sub(tz2 >> 3);
            if pos2 > max_idx {
                break;
            }
            b2 = (u64::from_le_bytes(source[pos2..pos2 + 8].try_into().unwrap()) | 1) << (tz2 & 7);

            let e3 = table_x2[(b3 >> 52) as usize];
            b3 <<= e3 as u8;
            let idx3 = p3 & 511;
            buf[idx3..idx3 + 2].copy_from_slice(&((e3 >> 8) as u16).to_le_bytes());
            p3 += (e3 >> 24) as usize;
            let tz3 = b3.trailing_zeros() as usize;
            pos3 = pos3.wrapping_sub(tz3 >> 3);
            if pos3 > max_idx {
                break;
            }
            b3 = (u64::from_le_bytes(source[pos3..pos3 + 8].try_into().unwrap()) | 1) << (tz3 & 7);
        }

        out[op0..op0 + 128].copy_from_slice(&buf[0..128]);
        op0 += p0;
        out[op1..op1 + 128].copy_from_slice(&buf[128..256]);
        op1 += p1 - 128;
        out[op2..op2 + 128].copy_from_slice(&buf[256..384]);
        op2 += p2 - 256;
        out[op3..op3 + 128].copy_from_slice(&buf[384..512]);
        op3 += p3 - 384;
    }

    (
        [op0, op1, op2, op3],
        [pos0, pos1, pos2, pos3],
        [b0, b1, b2, b3],
    )
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::arcane]
#[inline(never)]
fn decode_huffman_4streams_x2_loop_v3(
    token: archmage::X64V3Token,
    table_x2: &[u32; 4096],
    source: &[u8],
    jumps: [usize; 3],
    pads: [u8; 4],
    out: &mut [u8],
    seg: usize,
) -> ([usize; 4], [usize; 4], [u64; 4]) {
    let (mut ops, mut pos, mut bs) =
        decode_huffman_4streams_x2_loop_body(table_x2, source, jumps, pads, out, seg);
    let ends = [seg, seg * 2, seg * 3, out.len()];
    let mins = [0usize, jumps[0], jumps[1], jumps[2]];
    if (ops[0] + 64 <= ends[0] && pos[0] >= mins[0] + 42)
        || (ops[1] + 64 <= ends[1] && pos[1] >= mins[1] + 42)
        || (ops[2] + 64 <= ends[2] && pos[2] >= mins[2] + 42)
        || (ops[3] + 64 <= ends[3] && pos[3] >= mins[3] + 42)
    {
        drain_lagging_x2_v3(
            token,
            table_x2,
            source,
            jumps,
            source.len() - 8,
            &mut pos,
            &mut bs,
            out,
            &mut ops,
            ends,
        );
    }
    (
        [ops[0], ops[1] - seg, ops[2] - seg * 2, ops[3] - seg * 3],
        [
            pos[0] + 8,
            pos[1] + 8 - jumps[0],
            pos[2] + 8 - jumps[1],
            pos[3] + 8 - jumps[2],
        ],
        bs,
    )
}

#[inline(never)]
fn decode_huffman_4streams_x2_loop_scalar(
    table_x2: &[u32; 4096],
    source: &[u8],
    jumps: [usize; 3],
    pads: [u8; 4],
    out: &mut [u8],
    seg: usize,
) -> ([usize; 4], [usize; 4], [u64; 4]) {
    let (mut ops, mut pos, mut bs) =
        decode_huffman_4streams_x2_loop_body(table_x2, source, jumps, pads, out, seg);
    let ends = [seg, seg * 2, seg * 3, out.len()];
    let mins = [0usize, jumps[0], jumps[1], jumps[2]];
    if (ops[0] + 64 <= ends[0] && pos[0] >= mins[0] + 42)
        || (ops[1] + 64 <= ends[1] && pos[1] >= mins[1] + 42)
        || (ops[2] + 64 <= ends[2] && pos[2] >= mins[2] + 42)
        || (ops[3] + 64 <= ends[3] && pos[3] >= mins[3] + 42)
    {
        drain_lagging_x2_scalar(
            table_x2,
            source,
            jumps,
            source.len() - 8,
            &mut pos,
            &mut bs,
            out,
            &mut ops,
            ends,
        );
    }
    (
        [ops[0], ops[1] - seg, ops[2] - seg * 2, ops[3] - seg * 3],
        [
            pos[0] + 8,
            pos[1] + 8 - jumps[0],
            pos[2] + 8 - jumps[1],
            pos[3] + 8 - jumps[2],
        ],
        bs,
    )
}

/// Decode 4 independent Huffman streams in lockstep, choosing compact 12-bit X2
/// for large skewed blocks and 11-bit X1 for small or flat-entropy blocks.
fn decode_huffman_4streams(
    source: &[u8],
    jumps: [usize; 3],
    huff_table: &mut HuffmanTable,
    out: &mut [u8],
    seg: usize,
) -> Result<(), DecompressLiteralsError> {
    let [j1, j2, j3] = jumps;

    let s0 = &source[..j1];
    let s1 = &source[j1..j2];
    let s2 = &source[j2..j3];
    let s3 = &source[j3..];

    let pad0 = init_stream_pad(s0)?;
    let pad1 = init_stream_pad(s1)?;
    let pad2 = init_stream_pad(s2)?;
    let pad3 = init_stream_pad(s3)?;

    let min0 = 8 + (pad0 >> 3) as usize;
    let min1 = 8 + (pad1 >> 3) as usize;
    let min2 = 8 + (pad2 >> 3) as usize;
    let min3 = 8 + (pad3 >> 3) as usize;
    let out3_len = out.len() - seg * 3;

    if s0.len() >= min0
        && s1.len() >= min1
        && s2.len() >= min2
        && s3.len() >= min3
        && out3_len >= 64
        && huff_table.should_use_x2(out.len())
    {
        let (table_x1, table_x2) = huff_table.table_entries_x2();
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use archmage::SimdToken as _;
            if let Some(tok) = archmage::X64V3Token::summon() {
                let (pos, lens, bs) = decode_huffman_4streams_x2_loop_v3(
                    tok,
                    table_x2,
                    source,
                    jumps,
                    [pad0, pad1, pad2, pad3],
                    out,
                    seg,
                );
                return drain_4streams_from_regs_v3(
                    tok, source, jumps, table_x1, lens, bs, out, seg, pos,
                );
            }
        }
        let (pos, lens, bs) = decode_huffman_4streams_x2_loop_scalar(
            table_x2,
            source,
            jumps,
            [pad0, pad1, pad2, pad3],
            out,
            seg,
        );
        return drain_4streams_from_regs_scalar(source, jumps, table_x1, lens, bs, out, seg, pos);
    }

    let table = huff_table.table_entries_u16();
    if s0.len() >= min0 && s1.len() >= min1 && s2.len() >= min2 && s3.len() >= min3 && out3_len >= 5
    {
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use archmage::SimdToken as _;
            if let Some(tok) = archmage::X64V3Token::summon() {
                let (p, lens, bs) = decode_huffman_4streams_loop_v3(
                    tok,
                    table,
                    source,
                    jumps,
                    [pad0, pad1, pad2, pad3],
                    out,
                    seg,
                );
                return drain_4streams_from_regs_v3(
                    tok, source, jumps, table, lens, bs, out, seg, [p; 4],
                );
            }
        }
        let (p, lens, bs) = decode_huffman_4streams_loop_scalar(
            table,
            source,
            jumps,
            [pad0, pad1, pad2, pad3],
            out,
            seg,
        );
        return drain_4streams_from_regs_scalar(source, jumps, table, lens, bs, out, seg, [p; 4]);
    }

    let (out0, rest) = out.split_at_mut(seg);
    let (out1, rest) = rest.split_at_mut(seg);
    let (out2, out3) = rest.split_at_mut(seg);
    finish_stream_tail(s0, table, (s0.len() * 8) as isize - pad0 as isize, out0, 0)?;
    finish_stream_tail(s1, table, (s1.len() * 8) as isize - pad1 as isize, out1, 0)?;
    finish_stream_tail(s2, table, (s2.len() * 8) as isize - pad2 as isize, out2, 0)?;
    finish_stream_tail(s3, table, (s3.len() * 8) as isize - pad3 as isize, out3, 0)?;
    Ok(())
}

/// Decode a single Huffman stream directly into `out`.
///
/// Uses a register-based `(pos, c, b)` loop (zero slice re-slicing, runs down
/// to `pos < 7`, consumes one extra 5-symbol round from `b`, then finishes via
/// `drain_stream_tail_inline` inside the same `#[autoversion(v3)]` dispatch).
#[cfg_attr(
    all(feature = "simd", target_arch = "x86_64"),
    archmage::autoversion(v3)
)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(never))]
fn decode_huffman_1stream(
    stream: &[u8],
    huff_table: &HuffmanTable,
    out: &mut [u8],
) -> Result<(), DecompressLiteralsError> {
    let table = huff_table.table_entries_u16();
    let pad = init_stream_pad(stream)?;

    let end = stream.len().saturating_sub((pad >> 3) as usize);
    let n5 = out.len() / 5;
    if stream.len() >= 8 && end >= 8 && n5 > 0 {
        let max_idx = stream.len() - 8;
        let mut pos = end - 8;
        let mut c = (pad & 7) as usize;
        let mut b = u64::from_le_bytes(stream[pos..pos + 8].try_into().unwrap()) << c;

        let (chunks, _) = out.as_chunks_mut::<5>();
        let chunks = &mut chunks[..n5];
        let mut k = 0usize;

        while k < n5 {
            let safe_iters = (n5 - k).min(pos / 7);
            if safe_iters == 0 {
                break;
            }
            let slice = &mut chunks[k..k + safe_iters];
            let mut done = 0usize;
            for d in slice.iter_mut() {
                let e0 = table[(b >> 53) as usize];
                b <<= e0 as u8;
                c += (e0 as u8) as usize;
                d[0] = (e0 >> 8) as u8;

                let e1 = table[(b >> 53) as usize];
                b <<= e1 as u8;
                c += (e1 as u8) as usize;
                d[1] = (e1 >> 8) as u8;

                let e2 = table[(b >> 53) as usize];
                b <<= e2 as u8;
                c += (e2 as u8) as usize;
                d[2] = (e2 >> 8) as u8;

                let e3 = table[(b >> 53) as usize];
                b <<= e3 as u8;
                c += (e3 as u8) as usize;
                d[3] = (e3 >> 8) as u8;

                let e4 = table[(b >> 53) as usize];
                c += (e4 as u8) as usize;
                d[4] = (e4 >> 8) as u8;

                pos = pos.wrapping_sub(c >> 3);
                c &= 7;
                if pos > max_idx {
                    break;
                }
                b = u64::from_le_bytes(stream[pos..pos + 8].try_into().unwrap()) << c;
                done += 1;
            }
            k += done;
            if done < safe_iters {
                break;
            }
        }

        // `b` holds `64 - c >= 57 >= 55` valid bits (`>= 5 * 11`), so we can
        // safely consume one more 5-symbol round straight from `b` before tail.
        let mut bits_rem = ((pos + 8) * 8) as isize - c as isize;
        if k < n5 && bits_rem >= 55 {
            let d = &mut chunks[k];
            let e0 = table[(b >> 53) as usize];
            b <<= e0 as u8;
            d[0] = (e0 >> 8) as u8;
            let e1 = table[(b >> 53) as usize];
            b <<= e1 as u8;
            d[1] = (e1 >> 8) as u8;
            let e2 = table[(b >> 53) as usize];
            b <<= e2 as u8;
            d[2] = (e2 >> 8) as u8;
            let e3 = table[(b >> 53) as usize];
            b <<= e3 as u8;
            d[3] = (e3 >> 8) as u8;
            let e4 = table[(b >> 53) as usize];
            d[4] = (e4 >> 8) as u8;
            bits_rem -= ((e0 as u8) as isize)
                + ((e1 as u8) as isize)
                + ((e2 as u8) as isize)
                + ((e3 as u8) as isize)
                + ((e4 as u8) as isize);
            k += 1;
        }

        return drain_stream_tail_inline(stream, table, bits_rem, out, k * 5);
    }

    let bits_rem = (stream.len() * 8) as isize - pad as isize;
    drain_stream_tail_inline(stream, table, bits_rem, out, 0)
}

#[cfg(test)]
mod x2_tests {
    use alloc::vec::Vec;

    /// Build a skewed payload whose literals have >= 62.5% mass in <= 6-bit codes
    /// while remaining mostly incompressible by LZ77 so the encoder emits a large
    /// 4-stream Huffman block (>= 40 KiB) exercising the 12-bit X2 path.
    fn make_skewed_literals(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let r = (s >> 32) as u8;
            // ~50% byte 0, ~25% byte 1, ~12.5% byte 2, ~12.5% bytes 3..34
            let b = if r < 128 {
                0
            } else if r < 192 {
                1
            } else if r < 224 {
                2
            } else {
                3 + (r & 31)
            };
            out.push(b);
        }
        out
    }

    #[test]
    fn x2_skewed_large_block_and_treeless_reuse_bit_exact() {
        // 3 blocks (~300 KiB): block 1 builds X2 (>= 40 KiB literals), subsequent blocks
        // reuse Treeless (>= 16 KiB) or rebuild tables.
        let mut input = make_skewed_literals(96 * 1024, 0x1234_5678_9abc_def0);
        input.extend(make_skewed_literals(96 * 1024, 0xfedc_ba98_7654_3210));
        // Append a third block with a different symbol distribution to test x2_valid invalidation.
        let shifted: Vec<u8> = make_skewed_literals(96 * 1024, 0x0bad_f00d_cafe_babe)
            .into_iter()
            .map(|b| b.wrapping_add(100))
            .collect();
        input.extend(shifted);

        for level in [1, 3] {
            let compressed = crate::compress(&input, crate::CompressionLevel::Level(level));
            let mut dec = crate::decoding::FrameDecoder::new();
            let mut decoded = Vec::new();
            let (_, written) = dec
                .decompress_into_vec(&compressed, &mut decoded, Some(input.len()), true, None)
                .expect("decompress_into_vec skewed");
            assert_eq!(written, input.len());
            assert_eq!(decoded, input, "mismatch at level {level}");

            let mut dst = alloc::vec![0u8; input.len()];
            let (_, n) = dec
                .decompress_into_slice(&compressed, &mut dst, Some(input.len()), true, None)
                .expect("decompress_into_slice skewed");
            assert_eq!(n, input.len());
            assert_eq!(dst, input, "slice mismatch at level {level}");
        }
    }

    #[test]
    fn x2_unbalanced_4streams_exercises_lagging_drain() {
        // Quarter 0 is ~95% byte 0 (very short 1-bit codes -> stream 0 finishes early);
        // quarters 1..3 use a wider 4..6-bit alphabet -> streams 1..3 drain via lagging X2.
        let mut input = Vec::with_capacity(96 * 1024);
        let mut s = 0x55aa_1234_89ef_0123u64;
        for i in 0..(96 * 1024) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let r = (s >> 32) as u8;
            let b = if i < 24 * 1024 {
                if r < 240 { 0 } else { 1 + (r & 15) }
            } else if r < 96 {
                0
            } else if r < 160 {
                1
            } else {
                2 + (r & 15)
            };
            input.push(b);
        }

        let compressed = crate::compress(&input, crate::CompressionLevel::Level(1));
        let decoded = crate::decompress(&compressed, input.len()).expect("decompress unbalanced");
        assert_eq!(decoded, input);
    }

    #[test]
    fn x2_direct_table_parity_with_x1_and_error_handling() {
        // Encode a 64 KiB skewed literal section directly with Huffman 4-stream and decode
        // via decode_huffman_4streams, verifying should_use_x2() is true and output matches.
        let data = make_skewed_literals(64 * 1024, 0xdead_beef_cafe_1234);
        let mut writer = crate::bit_io::BitWriter::new();
        let enc_table = crate::huff0::huff0_encoder::HuffmanTable::build_from_data(&data);
        let mut encoder = crate::huff0::huff0_encoder::HuffmanEncoder::new(&enc_table, &mut writer);
        encoder.encode4x(&data, true);
        let enc_buf = writer.dump();

        let mut table = crate::huff0::HuffmanTable::new();
        let hdr_len = table.build_decoder(&enc_buf).expect("build huff table") as usize;
        assert!(
            table.should_use_x2(data.len()),
            "skewed 64 KiB payload must trigger X2"
        );

        let body = &enc_buf[hdr_len..];
        let s1 = u16::from_le_bytes([body[0], body[1]]) as usize;
        let s2 = u16::from_le_bytes([body[2], body[3]]) as usize;
        let s3 = u16::from_le_bytes([body[4], body[5]]) as usize;
        let streams = &body[6..];
        let jumps = [s1, s1 + s2, s1 + s2 + s3];
        let seg = data.len().div_ceil(4);

        let mut out = alloc::vec![0u8; data.len()];
        super::decode_huffman_4streams(streams, jumps, &mut table, &mut out, seg)
            .expect("X2 4-stream decode");
        assert_eq!(out, data);

        // Second decode exercises warm x2_valid = true path.
        assert!(table.should_use_x2(20 * 1024));
        out.fill(0);
        super::decode_huffman_4streams(streams, jumps, &mut table, &mut out, seg)
            .expect("warm X2 4-stream decode");
        assert_eq!(out, data);

        // Corrupt last byte of stream 0 to 0x00 (invalid zero sentinel) -> must Err.
        let mut bad = streams.to_vec();
        bad[jumps[0] - 1] = 0;
        assert!(
            super::decode_huffman_4streams(&bad, jumps, &mut table, &mut out, seg).is_err(),
            "zero trailing byte must fail"
        );

        // Truncate stream 3 -> must Err cleanly.
        let truncated = &streams[..jumps[2] + 2];
        assert!(
            super::decode_huffman_4streams(truncated, jumps, &mut table, &mut out, seg).is_err(),
            "truncated stream must fail"
        );
    }
}

/// Regression: corrupted Huffman literals can fill `out` while `>= 64` bits
/// remain unread. The tail decoders must report `BitstreamReadMismatch`
/// instead of computing `64 - bits_rem` (debug-mode subtraction overflow).
#[cfg(test)]
mod tail_underflow_tests {
    use super::DecompressLiteralsError;

    /// Every entry decodes byte `b'A'` with an 8-bit code.
    fn table() -> [u16; 2048] {
        [((b'A' as u16) << 8) | 8; 2048]
    }

    fn assert_read_mismatch(r: Result<(), DecompressLiteralsError>, bits: isize) {
        match r {
            Err(DecompressLiteralsError::BitstreamReadMismatch {
                read_til,
                expected: 0,
            }) => {
                assert_eq!(read_til, bits);
            }
            other => panic!("expected BitstreamReadMismatch({bits}), got {other:?}"),
        }
    }

    #[test]
    fn single_stream_tail_output_full_with_64_or_more_bits_left() {
        let t = table();
        let stream = [0xA5u8; 16];
        for bits in [64isize, 65, 72, 127, 128] {
            let mut out = [0u8; 0];
            assert_read_mismatch(
                super::drain_stream_tail_inline(&stream, &t, bits, &mut out, 0),
                bits,
            );
            let mut out = [0u8; 3];
            assert_read_mismatch(
                super::drain_stream_tail_inline(&stream, &t, bits, &mut out, 3),
                bits,
            );
            assert_read_mismatch(
                super::finish_stream_tail(&stream, &t, bits, &mut out, 3),
                bits,
            );
        }
    }

    #[test]
    fn four_stream_tail_output_full_with_64_or_more_bits_left() {
        let t = table();
        // 4 streams; register with bit 0 set => zero trailing zeros, so each
        // stream starts with `len * 8` bits and nothing fits in empty outputs.
        for len in [9usize, 16, 8] {
            let source = alloc::vec![0x5Au8; len * 4];
            let jumps = [len, 2 * len, 3 * len];
            let mut out = [0u8; 0];
            let r = super::drain_4streams_from_regs_scalar(
                &source, jumps, &t, [len; 4], [1u64; 4], &mut out, 0, [0; 4],
            );
            assert_read_mismatch(r, (len * 8) as isize);
            assert_eq!(
                super::load_final_under64(&source[..len], (len * 8) as isize),
                0
            );
        }
    }
}
