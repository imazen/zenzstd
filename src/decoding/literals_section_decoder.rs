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
    use DecompressLiteralsError as err;

    let compressed_size = section.compressed_size.ok_or(err::MissingCompressedSize)? as usize;
    let num_streams = section.num_streams.ok_or(err::MissingNumStreams)?;
    let regen_size = section.regenerated_size as usize;

    let source = &source[0..compressed_size];
    let mut bytes_read = 0;

    match section.ls_type {
        LiteralsSectionType::Compressed => {
            //read Huffman tree description
            bytes_read += scratch.table.build_decoder(source)?;
            vprintln!("Built huffman table using {} bytes", bytes_read);
        }
        LiteralsSectionType::Treeless if scratch.table.max_num_bits == 0 => {
            return Err(err::UninitializedHuffmanTable);
        }
        LiteralsSectionType::Treeless => {}
        _ => { /* nothing to do, huffman tree has been provided by previous block */ }
    }

    let source = &source[bytes_read as usize..];

    if num_streams == 4 {
        //build jumptable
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

        let stream1 = &source[..jump1];
        let stream2 = &source[jump1..jump2];
        let stream3 = &source[jump2..jump3];
        let stream4 = &source[jump3..];

        let seg = regen_size.div_ceil(4);
        if seg * 3 > regen_size {
            return Err(err::DecodedLiteralCountMismatch {
                decoded: 0,
                expected: regen_size,
            });
        }

        let base = target.len();
        target.resize(base + regen_size, 0);
        let out_slice = &mut target[base..base + regen_size];

        let res = {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                archmage::incant!(decode_huffman_4streams(
                    [stream1, stream2, stream3, stream4],
                    &scratch.table,
                    out_slice,
                    seg
                ))
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                decode_huffman_4streams(
                    [stream1, stream2, stream3, stream4],
                    &scratch.table,
                    out_slice,
                    seg,
                )
            }
        };
        if let Err(e) = res {
            target.truncate(base);
            return Err(e);
        }

        bytes_read += source.len() as u32;
    } else {
        assert!(num_streams == 1);
        let base = target.len();
        target.resize(base + regen_size, 0);
        let out_slice = &mut target[base..base + regen_size];
        let res = {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                archmage::incant!(decode_huffman_1stream(source, &scratch.table, out_slice))
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                decode_huffman_1stream(source, &scratch.table, out_slice)
            }
        };
        if let Err(e) = res {
            target.truncate(base);
            return Err(e);
        }
        bytes_read += source.len() as u32;
    }

    if target.len() != regen_size {
        return Err(DecompressLiteralsError::DecodedLiteralCountMismatch {
            decoded: target.len(),
            expected: regen_size,
        });
    }

    Ok(bytes_read)
}

#[inline(always)]
fn init_stream_bits(stream: &[u8]) -> Result<(usize, u8, isize), DecompressLiteralsError> {
    let Some(&last) = stream.last() else {
        return Err(DecompressLiteralsError::ExtraPadding { skipped_bits: 9 });
    };
    if last == 0 {
        return Err(DecompressLiteralsError::ExtraPadding { skipped_bits: 9 });
    }
    let pad = last.leading_zeros() as usize + 1;
    let total_bits = (stream.len() * 8 - pad) as isize;
    if stream.len() >= 8 {
        Ok((stream.len() - 8, pad as u8, total_bits))
    } else {
        Ok((0, pad as u8, total_bits))
    }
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
    table: &[crate::huff0::Entry; 2048],
    shift: u8,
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
            let e0 = table[(b >> shift) as usize & 2047];
            out[pos] = e0.symbol;
            b <<= e0.num_bits;
            let e1 = table[(b >> shift) as usize & 2047];
            out[pos + 1] = e1.symbol;
            b <<= e1.num_bits;
            let e2 = table[(b >> shift) as usize & 2047];
            out[pos + 2] = e2.symbol;
            b <<= e2.num_bits;
            let e3 = table[(b >> shift) as usize & 2047];
            out[pos + 3] = e3.symbol;
            pos += 4;
            bits_rem -= (e0.num_bits + e1.num_bits + e2.num_bits + e3.num_bits) as isize;
        } else {
            let e = table[(b >> shift) as usize & 2047];
            out[pos] = e.symbol;
            pos += 1;
            bits_rem -= e.num_bits as isize;
        }
    }

    // Final <= 63 bits: load remaining prefix bytes left-aligned with zero pad.
    if bits_rem > 0 {
        let nbytes = (bits_rem as usize).div_ceil(8);
        let mut buf = [0u8; 8];
        buf[..nbytes].copy_from_slice(&stream[..nbytes]);
        let mut b = u64::from_le_bytes(buf) << (64 - bits_rem as usize);
        while bits_rem > 0 && pos < out.len() {
            let e = table[(b >> shift) as usize & 2047];
            out[pos] = e.symbol;
            pos += 1;
            let n = e.num_bits;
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

/// Decode 4 independent Huffman streams in lockstep (4-way ILP, 4 symbols per
/// refill per stream = 16 literals/iteration) directly into disjoint output
/// quarters without intermediate batch buffers.
#[cfg_attr(all(feature = "simd", target_arch = "x86_64"), archmage::autoversion)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline(always))]
#[allow(dead_code)]
fn decode_huffman_4streams(
    streams: [&[u8]; 4],
    huff_table: &HuffmanTable,
    out: &mut [u8],
    seg: usize,
) -> Result<(), DecompressLiteralsError> {
    let table = huff_table.table_entries();
    let max_bits = huff_table.max_num_bits;
    let shift = 64 - max_bits;

    let (mut i0, mut c0, t0) = init_stream_bits(streams[0])?;
    let (mut i1, mut c1, t1) = init_stream_bits(streams[1])?;
    let (mut i2, mut c2, t2) = init_stream_bits(streams[2])?;
    let (mut i3, mut c3, t3) = init_stream_bits(streams[3])?;

    let (out0, rest) = out.split_at_mut(seg);
    let (out1, rest) = rest.split_at_mut(seg);
    let (out2, out3) = rest.split_at_mut(seg);

    let s0 = streams[0];
    let s1 = streams[1];
    let s2 = streams[2];
    let s3 = streams[3];

    let mut p = 0usize;
    let fast_limit = out3.len();

    if s0.len() >= 8 && s1.len() >= 8 && s2.len() >= 8 && s3.len() >= 8 {
        while p + 4 <= fast_limit && i0 >= 7 && i1 >= 7 && i2 >= 7 && i3 >= 7 {
            // Refill all 4 streams once: <= 7 consumed bits => >= 57 valid bits,
            // enough for 4 symbols (<= 44 bits) without checking again.
            let a0 = (c0 >> 3) as usize;
            let a1 = (c1 >> 3) as usize;
            let a2 = (c2 >> 3) as usize;
            let a3 = (c3 >> 3) as usize;
            i0 -= a0;
            i1 -= a1;
            i2 -= a2;
            i3 -= a3;
            c0 &= 7;
            c1 &= 7;
            c2 &= 7;
            c3 &= 7;

            let mut b0 = load_u64_le(s0, i0) << c0;
            let mut b1 = load_u64_le(s1, i1) << c1;
            let mut b2 = load_u64_le(s2, i2) << c2;
            let mut b3 = load_u64_le(s3, i3) << c3;

            // Symbol 0 across all 4 streams
            let e0 = table[(b0 >> shift) as usize & 2047];
            let e1 = table[(b1 >> shift) as usize & 2047];
            let e2 = table[(b2 >> shift) as usize & 2047];
            let e3 = table[(b3 >> shift) as usize & 2047];
            out0[p] = e0.symbol;
            out1[p] = e1.symbol;
            out2[p] = e2.symbol;
            out3[p] = e3.symbol;
            b0 <<= e0.num_bits;
            b1 <<= e1.num_bits;
            b2 <<= e2.num_bits;
            b3 <<= e3.num_bits;
            c0 += e0.num_bits;
            c1 += e1.num_bits;
            c2 += e2.num_bits;
            c3 += e3.num_bits;

            // Symbol 1
            let e0 = table[(b0 >> shift) as usize & 2047];
            let e1 = table[(b1 >> shift) as usize & 2047];
            let e2 = table[(b2 >> shift) as usize & 2047];
            let e3 = table[(b3 >> shift) as usize & 2047];
            out0[p + 1] = e0.symbol;
            out1[p + 1] = e1.symbol;
            out2[p + 1] = e2.symbol;
            out3[p + 1] = e3.symbol;
            b0 <<= e0.num_bits;
            b1 <<= e1.num_bits;
            b2 <<= e2.num_bits;
            b3 <<= e3.num_bits;
            c0 += e0.num_bits;
            c1 += e1.num_bits;
            c2 += e2.num_bits;
            c3 += e3.num_bits;

            // Symbol 2
            let e0 = table[(b0 >> shift) as usize & 2047];
            let e1 = table[(b1 >> shift) as usize & 2047];
            let e2 = table[(b2 >> shift) as usize & 2047];
            let e3 = table[(b3 >> shift) as usize & 2047];
            out0[p + 2] = e0.symbol;
            out1[p + 2] = e1.symbol;
            out2[p + 2] = e2.symbol;
            out3[p + 2] = e3.symbol;
            b0 <<= e0.num_bits;
            b1 <<= e1.num_bits;
            b2 <<= e2.num_bits;
            b3 <<= e3.num_bits;
            c0 += e0.num_bits;
            c1 += e1.num_bits;
            c2 += e2.num_bits;
            c3 += e3.num_bits;

            // Symbol 3
            let e0 = table[(b0 >> shift) as usize & 2047];
            let e1 = table[(b1 >> shift) as usize & 2047];
            let e2 = table[(b2 >> shift) as usize & 2047];
            let e3 = table[(b3 >> shift) as usize & 2047];
            out0[p + 3] = e0.symbol;
            out1[p + 3] = e1.symbol;
            out2[p + 3] = e2.symbol;
            out3[p + 3] = e3.symbol;
            c0 += e0.num_bits;
            c1 += e1.num_bits;
            c2 += e2.num_bits;
            c3 += e3.num_bits;

            p += 4;
        }
    }

    let r0 = if s0.len() >= 8 {
        i0 as isize * 8 + (64 - c0 as isize)
    } else {
        t0
    };
    let r1 = if s1.len() >= 8 {
        i1 as isize * 8 + (64 - c1 as isize)
    } else {
        t1
    };
    let r2 = if s2.len() >= 8 {
        i2 as isize * 8 + (64 - c2 as isize)
    } else {
        t2
    };
    let r3 = if s3.len() >= 8 {
        i3 as isize * 8 + (64 - c3 as isize)
    } else {
        t3
    };

    finish_stream_tail(s0, table, shift, r0, out0, p)?;
    finish_stream_tail(s1, table, shift, r1, out1, p)?;
    finish_stream_tail(s2, table, shift, r2, out2, p)?;
    finish_stream_tail(s3, table, shift, r3, out3, p)?;
    Ok(())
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
    let table = huff_table.table_entries();
    let max_bits = huff_table.max_num_bits;
    let shift = 64 - max_bits;
    let (mut idx, mut c, total_bits) = init_stream_bits(stream)?;
    let mut p = 0usize;

    if stream.len() >= 8 {
        while p + 4 <= out.len() && idx >= 7 {
            let adv = (c >> 3) as usize;
            idx -= adv;
            c &= 7;
            let mut b = load_u64_le(stream, idx) << c;

            let e0 = table[(b >> shift) as usize & 2047];
            out[p] = e0.symbol;
            b <<= e0.num_bits;
            let e1 = table[(b >> shift) as usize & 2047];
            out[p + 1] = e1.symbol;
            b <<= e1.num_bits;
            let e2 = table[(b >> shift) as usize & 2047];
            out[p + 2] = e2.symbol;
            b <<= e2.num_bits;
            let e3 = table[(b >> shift) as usize & 2047];
            out[p + 3] = e3.symbol;
            c += e0.num_bits + e1.num_bits + e2.num_bits + e3.num_bits;
            p += 4;
        }
    }

    let rem = if stream.len() >= 8 {
        idx as isize * 8 + (64 - c as isize)
    } else {
        total_bits
    };
    finish_stream_tail(stream, table, shift, rem, out, p)
}
