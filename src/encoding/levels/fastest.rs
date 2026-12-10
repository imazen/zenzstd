use crate::{
    common::MAX_BLOCK_SIZE,
    encoding::{
        Matcher, block_header::BlockHeader, blocks::compress_block_checked,
        frame_compressor::CompressState,
    },
};
use alloc::vec::Vec;

/// Compresses a single block at [`crate::encoding::CompressionLevel::Fastest`].
///
/// # Parameters
/// - `state`: [`CompressState`] so the compressor can refer to data before
///   the start of this block
/// - `last_block`: Whether or not this block is going to be the last block in the frame
///   (needed because this info is written into the block header)
/// - `uncompressed_data`: A block's worth of uncompressed data, taken from the
///   larger input
/// - `output`: As `uncompressed_data` is compressed, it's appended to `output`.
#[inline]
pub fn compress_fastest<M: Matcher>(
    state: &mut CompressState<M>,
    last_block: bool,
    uncompressed_data: Vec<u8>,
    output: &mut Vec<u8>,
) {
    let block_size = uncompressed_data.len() as u32;
    // First check to see if run length encoding can be used for the entire block
    if !uncompressed_data.is_empty() && uncompressed_data.iter().all(|x| uncompressed_data[0].eq(x))
    {
        let rle_byte = uncompressed_data[0];
        state.matcher.commit_space(uncompressed_data);
        state.matcher.skip_matching();
        let header = BlockHeader {
            last_block,
            block_type: crate::blocks::block::BlockType::RLE,
            block_size,
        };
        // Write the header, then the block
        header.serialize(output);
        output.push(rle_byte);
    } else {
        // Compress directly into `output`, patching the 3-byte block header on
        // success or truncating to Raw if compression didn't save space (which
        // also leaves Huffman/FSE repeat tables uncommitted so encoder and
        // decoder stay in sync across Raw fallbacks).
        let raw_limit = uncompressed_data.len().min(MAX_BLOCK_SIZE as usize);
        state.matcher.commit_space(uncompressed_data);
        let hdr_pos = output.len();
        output.extend_from_slice(&[0u8; 3]);
        let payload_start = output.len();
        let committed = compress_block_checked(state, output, raw_limit);
        let comp_len = output.len() - payload_start;
        if !committed || comp_len >= raw_limit {
            output.truncate(hdr_pos);
            let header = BlockHeader {
                last_block,
                block_type: crate::blocks::block::BlockType::Raw,
                block_size,
            };
            header.serialize(output);
            output.extend_from_slice(state.matcher.get_last_space());
        } else {
            let block_header = ((comp_len as u32) << 3) | (2u32 << 1) | u32::from(last_block);
            output[hdr_pos..hdr_pos + 3].copy_from_slice(&block_header.to_le_bytes()[..3]);
        }
    }
}
