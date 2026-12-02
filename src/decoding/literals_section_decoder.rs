//! This module contains the decompress_literals function, used to take a
//! parsed literals header and a source and decompress it.

use super::super::blocks::literals_section::{LiteralsSection, LiteralsSectionType};
use super::scratch::HuffmanScratch;
use crate::decoding::errors::DecompressLiteralsError;
use crate::huff0::HuffmanTable;
use alloc::vec::Vec;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[allow(unused_imports)]
use archmage::prelude::*;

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
///   while ensuring at least `regen_size + 16` bytes are allocated (so wild 16-byte copies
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
            let need = regen_size + 16;
            if literals_buf.len() < need {
                literals_buf.resize(need, 0);
            }
            literals_buf[..regen_size].fill(source[0]);
            Ok((true, 1))
        }
        LiteralsSectionType::Compressed | LiteralsSectionType::Treeless => {
            let need = regen_size + 16;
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

/// Decompress the provided literals section and source into `out_slice` (whose length
/// must equal `section.regenerated_size`).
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
            bytes_read += scratch.table.build_decoder(source)?;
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

        let use_x2 = scratch.table.is_x2_profitable()
            && (regen_size >= 16_384
                || (matches!(section.ls_type, LiteralsSectionType::Treeless)
                    && regen_size >= 4096));
        if use_x2 {
            let (x1, x2) = scratch.table.ensure_tables_x1_x2();
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                archmage::incant!(decode_huffman_4streams_x2(
                    source,
                    [jump1, jump2, jump3],
                    x1,
                    x2,
                    out_slice,
                    seg
                ))?;
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                decode_huffman_4streams_x2(source, [jump1, jump2, jump3], x1, x2, out_slice, seg)?;
            }
        } else {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                archmage::incant!(decode_huffman_4streams(
                    source,
                    [jump1, jump2, jump3],
                    &scratch.table,
                    out_slice,
                    seg
                ))?;
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                decode_huffman_4streams(
                    source,
                    [jump1, jump2, jump3],
                    &scratch.table,
                    out_slice,
                    seg,
                )?;
            }
        }

        bytes_read += source.len() as u32;
    } else {
        assert!(num_streams == 1);
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            archmage::incant!(decode_huffman_1stream(source, &scratch.table, out_slice))?;
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        {
            decode_huffman_1stream(source, &scratch.table, out_slice)?;
        }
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
    let chunk: &[u8; 8] = stream[idx..][..8].try_into().unwrap();
    u64::from_le_bytes(*chunk)
}

/// Finish decoding the remaining tail of a single Huffman stream into `out`,
/// verifying exact consumption of all remaining bits and exact output length.
#[inline(always)]
fn finish_stream_tail(
    stream: &[u8],
    table: &[u16; 2048],
    mut bits_rem: isize,
    out: &mut [u8],
    mut pos: usize,
) -> Result<(), DecompressLiteralsError> {
    // Handle remaining bits when stream still has >= 8 bytes available.
    while bits_rem >= 64 && pos < out.len() {
        let total_bytes = (bits_rem as usize).div_ceil(8);
        let idx = total_bytes - 8;
        let bit_off = (total_bytes * 8 - bits_rem as usize) as u8;
        let mut b = load_u64_le(stream, idx) << bit_off;
        // Decode up to 4 symbols while bits_rem stays >= 64 and output fits.
        if pos + 4 <= out.len() && bits_rem >= 64 + 44 {
            let e0 = table[(b >> 53) as usize];
            b <<= e0 as u8;
            let e1 = table[(b >> 53) as usize];
            b <<= e1 as u8;
            let e2 = table[(b >> 53) as usize];
            b <<= e2 as u8;
            let e3 = table[(b >> 53) as usize];
            out[pos] = (e0 >> 8) as u8;
            out[pos + 1] = (e1 >> 8) as u8;
            out[pos + 2] = (e2 >> 8) as u8;
            out[pos + 3] = (e3 >> 8) as u8;
            pos += 4;
            bits_rem -= (e0 as u8 + e1 as u8 + e2 as u8 + e3 as u8) as isize;
        } else {
            let e = table[(b >> 53) as usize];
            out[pos] = (e >> 8) as u8;
            pos += 1;
            bits_rem -= (e as u8) as isize;
        }
    }

    // Final <= 63 bits: load remaining prefix bytes left-aligned with zero pad.
    if bits_rem > 0 {
        let nbytes = (bits_rem as usize).div_ceil(8);
        let mut buf = [0u8; 8];
        buf[..nbytes].copy_from_slice(&stream[..nbytes]);
        let mut b = u64::from_le_bytes(buf) << (64 - bits_rem as usize);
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

/// Decode 4 independent Huffman streams in lockstep using the 12-bit double-symbol
/// (X2) table: full 4-way L1d ILP, 4 X2 lookups per refill accumulated into `u64`
/// registers (4 single 8-byte stores per iteration, zero inner bounds checks).
#[cfg_attr(all(feature = "simd", target_arch = "x86_64"), archmage::autoversion)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(always))]
#[allow(dead_code)]
fn decode_huffman_4streams_x2(
    source: &[u8],
    jumps: [usize; 3],
    x1_table: &[u16; 2048],
    x2_table: &[u32; 4096],
    out: &mut [u8],
    seg: usize,
) -> Result<(), DecompressLiteralsError> {
    let [j1, j2, j3] = jumps;
    let s0 = &source[..j1];
    let s1 = &source[j1..j2];
    let s2 = &source[j2..j3];
    let s3 = &source[j3..];

    let mut c0 = init_stream_pad(s0)?;
    let mut c1 = init_stream_pad(s1)?;
    let mut c2 = init_stream_pad(s2)?;
    let mut c3 = init_stream_pad(s3)?;

    let (out0, rest) = out.split_at_mut(seg);
    let (out1, rest) = rest.split_at_mut(seg);
    let (out2, out3) = rest.split_at_mut(seg);

    let mut r0 = s0;
    let mut r1 = s1;
    let mut r2 = s2;
    let mut r3 = s3;

    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let mut p3 = 0usize;

    let lim012 = seg.saturating_sub(8);
    let lim3 = out3.len().saturating_sub(8);

    if out3.len() >= 8 {
        while p0 <= lim012
            && p1 <= lim012
            && p2 <= lim012
            && p3 <= lim3
            && r0.len() >= 15
            && r1.len() >= 15
            && r2.len() >= 15
            && r3.len() >= 15
        {
            let l0 = r0.len() - (((c0 >> 3) & 7) as usize);
            r0 = &r0[..l0];
            let sh0 = c0 & 7;
            let mut b0 = u64::from_le_bytes(r0[l0 - 8..l0].try_into().unwrap()) << sh0;

            let l1 = r1.len() - (((c1 >> 3) & 7) as usize);
            r1 = &r1[..l1];
            let sh1 = c1 & 7;
            let mut b1 = u64::from_le_bytes(r1[l1 - 8..l1].try_into().unwrap()) << sh1;

            let l2 = r2.len() - (((c2 >> 3) & 7) as usize);
            r2 = &r2[..l2];
            let sh2 = c2 & 7;
            let mut b2 = u64::from_le_bytes(r2[l2 - 8..l2].try_into().unwrap()) << sh2;

            let l3 = r3.len() - (((c3 >> 3) & 7) as usize);
            r3 = &r3[..l3];
            let sh3 = c3 & 7;
            let mut b3 = u64::from_le_bytes(r3[l3 - 8..l3].try_into().unwrap()) << sh3;

            let mut nb01: u32 = (sh0 as u32) | ((sh1 as u32) << 16);
            let mut nb23: u32 = (sh2 as u32) | ((sh3 as u32) << 16);

            // Round 0
            let e = x2_table[(b0 >> 52) as usize];
            b0 <<= e as u8;
            nb01 = nb01.wrapping_add(e & 0xFF);
            let mut acc0 = ((e >> 8) as u16) as u64;
            let mut osh0 = e >> 24;

            let e = x2_table[(b1 >> 52) as usize];
            b1 <<= e as u8;
            nb01 = nb01.wrapping_add((e & 0xFF) << 16);
            let mut acc1 = ((e >> 8) as u16) as u64;
            let mut osh1 = e >> 24;

            let e = x2_table[(b2 >> 52) as usize];
            b2 <<= e as u8;
            nb23 = nb23.wrapping_add(e & 0xFF);
            let mut acc2 = ((e >> 8) as u16) as u64;
            let mut osh2 = e >> 24;

            let e = x2_table[(b3 >> 52) as usize];
            b3 <<= e as u8;
            nb23 = nb23.wrapping_add((e & 0xFF) << 16);
            let mut acc3 = ((e >> 8) as u16) as u64;
            let mut osh3 = e >> 24;

            macro_rules! x2_acc {
                ($b:ident, $acc:ident, $osh:ident, $nb:ident, $sh:expr, shift) => {{
                    let e = x2_table[($b >> 52) as usize];
                    $b <<= e as u8;
                    $nb = $nb.wrapping_add((e & 0xFF) << $sh);
                    $acc |= (((e >> 8) as u16) as u64) << $osh;
                    $osh += e >> 24;
                }};
                ($b:ident, $acc:ident, $osh:ident, $nb:ident, $sh:expr, last) => {{
                    let e = x2_table[($b >> 52) as usize];
                    $nb = $nb.wrapping_add((e & 0xFF) << $sh);
                    $acc |= (((e >> 8) as u16) as u64) << $osh;
                    $osh += e >> 24;
                }};
            }

            // Round 1
            x2_acc!(b0, acc0, osh0, nb01, 0, shift);
            x2_acc!(b1, acc1, osh1, nb01, 16, shift);
            x2_acc!(b2, acc2, osh2, nb23, 0, shift);
            x2_acc!(b3, acc3, osh3, nb23, 16, shift);

            // Round 2
            x2_acc!(b0, acc0, osh0, nb01, 0, shift);
            x2_acc!(b1, acc1, osh1, nb01, 16, shift);
            x2_acc!(b2, acc2, osh2, nb23, 0, shift);
            x2_acc!(b3, acc3, osh3, nb23, 16, shift);

            // Round 3
            x2_acc!(b0, acc0, osh0, nb01, 0, last);
            x2_acc!(b1, acc1, osh1, nb01, 16, last);
            x2_acc!(b2, acc2, osh2, nb23, 0, last);
            x2_acc!(b3, acc3, osh3, nb23, 16, last);

            out0[p0..p0 + 8].copy_from_slice(&acc0.to_le_bytes());
            out1[p1..p1 + 8].copy_from_slice(&acc1.to_le_bytes());
            out2[p2..p2 + 8].copy_from_slice(&acc2.to_le_bytes());
            out3[p3..p3 + 8].copy_from_slice(&acc3.to_le_bytes());

            p0 += (osh0 >> 3) as usize;
            p1 += (osh1 >> 3) as usize;
            p2 += (osh2 >> 3) as usize;
            p3 += (osh3 >> 3) as usize;
            c0 = nb01 as u8;
            c1 = (nb01 >> 16) as u8;
            c2 = nb23 as u8;
            c3 = (nb23 >> 16) as u8;
        }
    }

    let rem0 = (r0.len() * 8) as isize - c0 as isize;
    let rem1 = (r1.len() * 8) as isize - c1 as isize;
    let rem2 = (r2.len() * 8) as isize - c2 as isize;
    let rem3 = (r3.len() * 8) as isize - c3 as isize;

    finish_stream_tail(s0, x1_table, rem0, out0, p0)?;
    finish_stream_tail(s1, x1_table, rem1, out1, p1)?;
    finish_stream_tail(s2, x1_table, rem2, out2, p2)?;
    finish_stream_tail(s3, x1_table, rem3, out3, p3)?;
    Ok(())
}

/// Decode 4 independent Huffman streams in lockstep using the 11-bit X1 table
/// (5 symbols per refill packed into 4 single 8-byte stores, full 4-way L1d ILP,
/// split `nb01`/`nb23` bit counters to avoid vectorization overhead).
#[cfg_attr(all(feature = "simd", target_arch = "x86_64"), archmage::autoversion)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(always))]
#[allow(dead_code)]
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

    let mut c0 = init_stream_pad(s0)?;
    let mut c1 = init_stream_pad(s1)?;
    let mut c2 = init_stream_pad(s2)?;
    let mut c3 = init_stream_pad(s3)?;

    let (out0, rest) = out.split_at_mut(seg);
    let (out1, rest) = rest.split_at_mut(seg);
    let (out2, out3) = rest.split_at_mut(seg);

    let mut r0 = s0;
    let mut r1 = s1;
    let mut r2 = s2;
    let mut r3 = s3;

    let mut p = 0usize;
    let lim = out3.len().saturating_sub(8);

    if out3.len() >= 8 {
        while p <= lim && r0.len() >= 15 && r1.len() >= 15 && r2.len() >= 15 && r3.len() >= 15 {
            let l0 = r0.len() - (((c0 >> 3) & 7) as usize);
            r0 = &r0[..l0];
            let sh0 = c0 & 7;
            let mut b0 = u64::from_le_bytes(r0[l0 - 8..l0].try_into().unwrap()) << sh0;

            let l1 = r1.len() - (((c1 >> 3) & 7) as usize);
            r1 = &r1[..l1];
            let sh1 = c1 & 7;
            let mut b1 = u64::from_le_bytes(r1[l1 - 8..l1].try_into().unwrap()) << sh1;

            let l2 = r2.len() - (((c2 >> 3) & 7) as usize);
            r2 = &r2[..l2];
            let sh2 = c2 & 7;
            let mut b2 = u64::from_le_bytes(r2[l2 - 8..l2].try_into().unwrap()) << sh2;

            let l3 = r3.len() - (((c3 >> 3) & 7) as usize);
            r3 = &r3[..l3];
            let sh3 = c3 & 7;
            let mut b3 = u64::from_le_bytes(r3[l3 - 8..l3].try_into().unwrap()) << sh3;

            let mut nb01: u32 = (sh0 as u32) | ((sh1 as u32) << 16);
            let mut nb23: u32 = (sh2 as u32) | ((sh3 as u32) << 16);

            let e = table[(b0 >> 53) as usize];
            b0 <<= e as u8;
            nb01 = nb01.wrapping_add((e as u8) as u32);
            let mut acc0 = (e >> 8) as u64;

            let e = table[(b1 >> 53) as usize];
            b1 <<= e as u8;
            nb01 = nb01.wrapping_add(((e as u8) as u32) << 16);
            let mut acc1 = (e >> 8) as u64;

            let e = table[(b2 >> 53) as usize];
            b2 <<= e as u8;
            nb23 = nb23.wrapping_add((e as u8) as u32);
            let mut acc2 = (e >> 8) as u64;

            let e = table[(b3 >> 53) as usize];
            b3 <<= e as u8;
            nb23 = nb23.wrapping_add(((e as u8) as u32) << 16);
            let mut acc3 = (e >> 8) as u64;

            macro_rules! x1_acc {
                ($b:ident, $acc:ident, $nb:ident, $nsh:expr, $bsh:expr, shift) => {{
                    let e = table[($b >> 53) as usize];
                    $b <<= e as u8;
                    $nb = $nb.wrapping_add(((e as u8) as u32) << $nsh);
                    $acc |= ((e >> 8) as u64) << $bsh;
                }};
                ($b:ident, $acc:ident, $nb:ident, $nsh:expr, $bsh:expr, last) => {{
                    let e = table[($b >> 53) as usize];
                    $nb = $nb.wrapping_add(((e as u8) as u32) << $nsh);
                    $acc |= ((e >> 8) as u64) << $bsh;
                }};
            }

            x1_acc!(b0, acc0, nb01, 0, 8, shift);
            x1_acc!(b1, acc1, nb01, 16, 8, shift);
            x1_acc!(b2, acc2, nb23, 0, 8, shift);
            x1_acc!(b3, acc3, nb23, 16, 8, shift);

            x1_acc!(b0, acc0, nb01, 0, 16, shift);
            x1_acc!(b1, acc1, nb01, 16, 16, shift);
            x1_acc!(b2, acc2, nb23, 0, 16, shift);
            x1_acc!(b3, acc3, nb23, 16, 16, shift);

            x1_acc!(b0, acc0, nb01, 0, 24, shift);
            x1_acc!(b1, acc1, nb01, 16, 24, shift);
            x1_acc!(b2, acc2, nb23, 0, 24, shift);
            x1_acc!(b3, acc3, nb23, 16, 24, shift);

            x1_acc!(b0, acc0, nb01, 0, 32, last);
            x1_acc!(b1, acc1, nb01, 16, 32, last);
            x1_acc!(b2, acc2, nb23, 0, 32, last);
            x1_acc!(b3, acc3, nb23, 16, 32, last);

            out0[p..p + 8].copy_from_slice(&acc0.to_le_bytes());
            out1[p..p + 8].copy_from_slice(&acc1.to_le_bytes());
            out2[p..p + 8].copy_from_slice(&acc2.to_le_bytes());
            out3[p..p + 8].copy_from_slice(&acc3.to_le_bytes());

            c0 = nb01 as u8;
            c1 = (nb01 >> 16) as u8;
            c2 = nb23 as u8;
            c3 = (nb23 >> 16) as u8;
            p += 5;
        }
    }

    let rem0 = (r0.len() * 8) as isize - c0 as isize;
    let rem1 = (r1.len() * 8) as isize - c1 as isize;
    let rem2 = (r2.len() * 8) as isize - c2 as isize;
    let rem3 = (r3.len() * 8) as isize - c3 as isize;

    finish_stream_tail(s0, table, rem0, out0, p)?;
    finish_stream_tail(s1, table, rem1, out1, p)?;
    finish_stream_tail(s2, table, rem2, out2, p)?;
    finish_stream_tail(s3, table, rem3, out3, p)?;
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
#[cfg_attr(all(feature = "simd", target_arch = "x86_64"), archmage::autoversion)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(always))]
#[allow(dead_code)]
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
