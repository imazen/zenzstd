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
            &scratch.table,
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
    if bits_rem <= 0 {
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

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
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
    if bits_rem > 0 {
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

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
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

/// Decode 4 independent Huffman streams in lockstep using the 11-bit X1 table.
fn decode_huffman_4streams(
    source: &[u8],
    jumps: [usize; 3],
    huff_table: &HuffmanTable,
    out: &mut [u8],
    seg: usize,
) -> Result<(), DecompressLiteralsError> {
    let table = huff_table.table_entries_u16();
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

    if s0.len() >= min0 && s1.len() >= min1 && s2.len() >= min2 && s3.len() >= min3 && out3_len >= 5
    {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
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

/// Decode 5 symbols from a single stream directly into `dst: &mut [u8; 5]`.
#[inline(always)]
fn decode_5syms_into(rem: &mut &[u8], c: &mut u8, table: &[u16; 2048], dst: &mut [u8; 5]) {
    let adv = ((*c >> 3) & 7) as usize;
    let new_len = rem.len() - adv;
    *rem = &rem[..new_len];
    let shift_in = *c & 7;
    let chunk: &[u8; 8] = rem[new_len - 8..new_len].try_into().unwrap();
    let mut b = u64::from_le_bytes(*chunk) << shift_in;

    let e0 = table[(b >> 53) as usize];
    b <<= e0 as u8;
    dst[0] = (e0 >> 8) as u8;

    let e1 = table[(b >> 53) as usize];
    b <<= e1 as u8;
    dst[1] = (e1 >> 8) as u8;

    let e2 = table[(b >> 53) as usize];
    b <<= e2 as u8;
    dst[2] = (e2 >> 8) as u8;

    let e3 = table[(b >> 53) as usize];
    b <<= e3 as u8;
    dst[3] = (e3 >> 8) as u8;

    let e4 = table[(b >> 53) as usize];
    dst[4] = (e4 >> 8) as u8;

    *c = shift_in
        .wrapping_add(e0 as u8)
        .wrapping_add(e1 as u8)
        .wrapping_add(e2 as u8)
        .wrapping_add(e3 as u8)
        .wrapping_add(e4 as u8);
}

/// Decode a single Huffman stream directly into `out`.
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
    let mut c = init_stream_pad(stream)?;
    let mut rem = stream;

    let n5 = out.len() / 5;
    let mut k = 0usize;
    {
        let (chunks, _) = out.as_chunks_mut::<5>();
        let chunks = &mut chunks[..n5];
        while k < n5 && rem.len() >= 15 {
            decode_5syms_into(&mut rem, &mut c, table, &mut chunks[k]);
            k += 1;
        }
    }

    let p = k * 5;
    let bits_rem = (rem.len() * 8) as isize - c as isize;
    finish_stream_tail(stream, table, bits_rem, out, p)
}
