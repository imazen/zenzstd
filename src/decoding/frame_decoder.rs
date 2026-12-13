//! Framedecoder is the main low-level struct users interact with to decode zstd frames
//!
//! Zstandard compressed data is made of one or more frames. Each frame is independent and can be
//! decompressed independently of other frames. This module contains structures
//! and utilities that can be used to decode a frame.

use super::frame;
use crate::common::MAX_BLOCK_SIZE;
use crate::decoding;
use crate::decoding::dictionary::Dictionary;
use crate::decoding::errors::{BlockHeaderReadError, BlockSizeError, FrameDecoderError};
use crate::decoding::scratch::DecoderScratch;
use crate::io::{Error, Read, Write};
use alloc::vec::Vec;
use core::convert::TryInto;

/// While the maximum window size allowed by the spec is significantly larger,
/// our implementation limits it to 128 MiB (matching libzstd's
/// `ZSTD_WINDOWLOG_LIMIT_DEFAULT` / `1 << 27`) to protect against malformed frames.
const MAXIMUM_ALLOWED_WINDOW_SIZE: u64 = 1024 * 1024 * 128;

/// Low level Zstandard decoder that can be used to decompress frames with fine control over when and how many bytes are decoded.
///
/// This decoder is able to decode frames only partially and gives control
/// over how many bytes/blocks will be decoded at a time (so you don't have to decode a 10GB file into memory all at once).
/// It reads bytes as needed from a provided source and can be read from to collect partial results.
///
/// Internal crate primitive wrapped by [`crate::Decompressor`] and [`crate::stream::Decoder`].
pub struct FrameDecoder {
    state: Option<FrameDecoderState>,
    dicts: Vec<(u32, Dictionary)>,
    stop: Option<alloc::sync::Arc<dyn enough::Stop>>,
}

#[inline]
fn find_dict(dicts: &[(u32, Dictionary)], id: u32) -> Option<&Dictionary> {
    dicts.iter().find(|(k, _)| *k == id).map(|(_, d)| d)
}

fn insert_dict(dicts: &mut Vec<(u32, Dictionary)>, dict: Dictionary) {
    let id = dict.id;
    if let Some((_, slot)) = dicts.iter_mut().find(|(k, _)| *k == id) {
        *slot = dict;
    } else {
        dicts.push((id, dict));
    }
}

#[inline(always)]
fn check_stop(stop: Option<&dyn enough::Stop>) -> Result<(), FrameDecoderError> {
    if let Some(live) = stop.and_then(|s| s.live()) {
        live.check().map_err(FrameDecoderError::Cancelled)?;
    }
    Ok(())
}

struct FrameDecoderState {
    pub frame_header: frame::FrameHeader,
    decoder_scratch: DecoderScratch,
    frame_finished: bool,
    block_counter: usize,
    bytes_read_counter: u64,
    check_sum: Option<u32>,
    using_dict: Option<u32>,
}

pub enum BlockDecodingStrategy {
    All,
    UptoBlocks(usize),
    UptoBytes(usize),
}

fn read_header_within_window_limit(
    source: impl Read,
) -> Result<(frame::FrameHeader, u8, u64), FrameDecoderError> {
    let (frame_header, header_size) = frame::read_frame_header(source)?;
    let window_size = frame_header.window_size()?;

    if window_size > MAXIMUM_ALLOWED_WINDOW_SIZE {
        return Err(FrameDecoderError::WindowSizeTooBig {
            requested: window_size,
        });
    }

    Ok((frame_header, header_size, window_size))
}

#[inline]
fn read_header_within_window_limit_slice(
    src: &mut &[u8],
) -> Result<(frame::FrameHeader, u8, u64), FrameDecoderError> {
    let (frame_header, header_size) = frame::read_frame_header_slice(src)?;
    let window_size = frame_header.window_size()?;

    if window_size > MAXIMUM_ALLOWED_WINDOW_SIZE {
        return Err(FrameDecoderError::WindowSizeTooBig {
            requested: window_size,
        });
    }

    Ok((frame_header, header_size, window_size))
}

impl FrameDecoderState {
    pub fn new_for_direct(
        frame_header: frame::FrameHeader,
        header_size: u8,
        window_size: usize,
    ) -> FrameDecoderState {
        let mut decoder_scratch = DecoderScratch::new(window_size);
        decoder_scratch.buffer.checksum_enabled = frame_header.descriptor.content_checksum_flag();
        FrameDecoderState {
            frame_header,
            frame_finished: false,
            block_counter: 0,
            decoder_scratch,
            bytes_read_counter: u64::from(header_size),
            check_sum: None,
            using_dict: None,
        }
    }

    pub(crate) fn reset_for_direct_with_dict(
        &mut self,
        frame_header: frame::FrameHeader,
        header_size: u8,
        window_size: usize,
        dict: Option<&Dictionary>,
    ) {
        self.frame_header = frame_header;
        self.frame_finished = false;
        self.block_counter = 0;
        self.decoder_scratch.prepare_for_direct(window_size, dict);
        self.decoder_scratch.buffer.checksum_enabled =
            self.frame_header.descriptor.content_checksum_flag();
        self.bytes_read_counter = u64::from(header_size);
        self.check_sum = None;
        self.using_dict = dict.map(|d| d.id);
    }

    pub fn reset_for_streaming_lazy(
        &mut self,
        frame_header: frame::FrameHeader,
        header_size: u8,
        window_size: usize,
    ) {
        self.frame_header = frame_header;
        self.frame_finished = false;
        self.block_counter = 0;
        self.decoder_scratch.reset_lazy(window_size);
        self.decoder_scratch.buffer.checksum_enabled =
            self.frame_header.descriptor.content_checksum_flag();
        self.bytes_read_counter = u64::from(header_size);
        self.check_sum = None;
        self.using_dict = None;
    }

    pub fn new(source: impl Read) -> Result<FrameDecoderState, FrameDecoderError> {
        let (frame, header_size, window_size) = read_header_within_window_limit(source)?;
        let mut decoder_scratch = DecoderScratch::new(window_size as usize);
        decoder_scratch.buffer.checksum_enabled = frame.descriptor.content_checksum_flag();
        Ok(FrameDecoderState {
            frame_header: frame,
            frame_finished: false,
            block_counter: 0,
            decoder_scratch,
            bytes_read_counter: u64::from(header_size),
            check_sum: None,
            using_dict: None,
        })
    }

    pub fn reset(&mut self, source: impl Read) -> Result<(), FrameDecoderError> {
        let (frame_header, header_size, window_size) = read_header_within_window_limit(source)?;

        self.frame_header = frame_header;
        self.frame_finished = false;
        self.block_counter = 0;
        self.decoder_scratch.reset(window_size as usize);
        self.decoder_scratch.buffer.checksum_enabled =
            self.frame_header.descriptor.content_checksum_flag();
        self.bytes_read_counter = u64::from(header_size);
        self.check_sum = None;
        self.using_dict = None;
        Ok(())
    }
}

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Decompress `input` into the caller-supplied `output` buffer using a
/// formatted RFC 8878 dictionary (`dict_bytes`).
///
/// Returns the number of decompressed bytes written into `output`.
/// For decompressing many frames with the same dictionary, prefer parsing once
/// via [`Dictionary::decode_dict`] + [`FrameDecoder::add_dict`] and reusing
/// [`FrameDecoder::decode_all`].
pub fn decode_all_with_dict(
    input: &[u8],
    dict_bytes: &[u8],
    output: &mut [u8],
) -> Result<usize, FrameDecoderError> {
    let mut decoder = FrameDecoder::new();
    decoder.add_dict_bytes(dict_bytes)?;
    decoder.decode_all(input, output)
}

/// Decompress `input` into a newly allocated `Vec<u8>` using a formatted
/// RFC 8878 dictionary (`dict_bytes`).
///
/// Works in `#![no_std] + alloc` environments and handles frames with or
/// without a declared `Frame_Content_Size`.
pub fn decode_with_dict(input: &[u8], dict_bytes: &[u8]) -> Result<Vec<u8>, FrameDecoderError> {
    let mut decoder = FrameDecoder::new();
    decoder.add_dict_bytes(dict_bytes)?;
    let mut src = input;
    let mut out = Vec::new();
    while !src.is_empty() {
        match decoder.reset(&mut src) {
            Ok(()) => {}
            Err(FrameDecoderError::ReadFrameHeaderError(
                crate::decoding::errors::ReadFrameHeaderError::SkipFrame { length, .. },
            )) => {
                src = src
                    .get(length as usize..)
                    .ok_or(FrameDecoderError::FailedToSkipFrame)?;
                continue;
            }
            Err(e) => return Err(e),
        }
        while !decoder.is_finished() {
            decoder.decode_blocks(&mut src, BlockDecodingStrategy::UptoBytes(128 * 1024))?;
            decoder
                .collect_to_writer(&mut out)
                .map_err(FrameDecoderError::FailedToDrainDecodebuffer)?;
        }
        decoder
            .collect_to_writer(&mut out)
            .map_err(FrameDecoderError::FailedToDrainDecodebuffer)?;
        if let Some(expected) = decoder.get_checksum_from_data() {
            if let Some(actual) = decoder.get_calculated_checksum() {
                if expected != actual {
                    #[cfg(feature = "std")]
                    let err = crate::io::Error::new(
                        crate::io::ErrorKind::InvalidData,
                        "content checksum mismatch",
                    );
                    #[cfg(not(feature = "std"))]
                    let err = crate::io::Error::new(
                        crate::io::ErrorKind::Other,
                        alloc::boxed::Box::new("content checksum mismatch"),
                    );
                    return Err(FrameDecoderError::FailedToReadChecksum(err));
                }
            }
        }
    }
    Ok(out)
}

impl FrameDecoder {
    /// This will create a new decoder without allocating anything yet.
    /// init()/reset() will allocate all needed buffers if it is the first time this decoder is used
    /// else they just reset these buffers with not further allocations
    pub fn new() -> FrameDecoder {
        FrameDecoder {
            state: None,
            dicts: Vec::new(),
            stop: None,
        }
    }

    /// Install a cooperative cancellation token.
    ///
    /// The token is polled once per block inside [`FrameDecoder::decode_blocks`],
    /// [`FrameDecoder::decode_from_to`], and [`FrameDecoder::decode_all`] (and
    /// [`FrameDecoder::decode_all_to_vec`]); a triggered token aborts decoding
    /// with [`FrameDecoderError::Cancelled`]. Callers driving decoding through
    /// [`StreamingDecoder`](crate::decoding::StreamingDecoder) get the same
    /// behaviour via
    /// [`StreamingDecoder::set_stop`](crate::decoding::StreamingDecoder::set_stop).
    pub fn set_stop(&mut self, stop: alloc::sync::Arc<dyn enough::Stop>) {
        self.stop = Some(stop);
    }

    /// Builder-style variant of [`FrameDecoder::set_stop`].
    pub fn with_stop(mut self, stop: alloc::sync::Arc<dyn enough::Stop>) -> Self {
        self.set_stop(stop);
        self
    }

    /// Remove any installed cooperative cancellation token.
    pub fn clear_stop(&mut self) -> Option<alloc::sync::Arc<dyn enough::Stop>> {
        self.stop.take()
    }

    /// init() will allocate all needed buffers if it is the first time this decoder is used
    /// else they just reset these buffers with not further allocations
    ///
    /// Note that all bytes currently in the decodebuffer from any previous frame will be lost. Collect them with collect()/collect_to_writer()
    ///
    /// equivalent to reset()
    pub fn init(&mut self, source: impl Read) -> Result<(), FrameDecoderError> {
        self.reset(source)
    }

    /// reset() will allocate all needed buffers if it is the first time this decoder is used
    /// else they just reset these buffers with not further allocations
    ///
    /// Note that all bytes currently in the decodebuffer from any previous frame will be lost. Collect them with collect()/collect_to_writer()
    ///
    /// equivalent to init()
    pub fn reset(&mut self, source: impl Read) -> Result<(), FrameDecoderError> {
        use FrameDecoderError as err;
        let state = match &mut self.state {
            Some(s) => {
                s.reset(source)?;
                s
            }
            None => {
                self.state = Some(FrameDecoderState::new(source)?);
                self.state.as_mut().unwrap()
            }
        };
        if let Some(dict_id) = state.frame_header.dictionary_id() {
            let dict = find_dict(&self.dicts, dict_id).ok_or(err::DictNotProvided { dict_id })?;
            state.decoder_scratch.init_from_dict(dict);
            state.using_dict = Some(dict_id);
        } else if let Some(dict) = find_dict(&self.dicts, 0) {
            state.decoder_scratch.init_from_dict(dict);
            state.using_dict = Some(0);
        }
        Ok(())
    }

    /// Add a dict to the FrameDecoder that can be used when needed. The FrameDecoder uses the appropriate one dynamically
    pub fn add_dict(&mut self, dict: Dictionary) -> Result<(), FrameDecoderError> {
        insert_dict(&mut self.dicts, dict);
        Ok(())
    }

    /// Parse a formatted RFC 8878 Zstd dictionary from `raw_dict` and register
    /// it with this decoder, returning its dictionary ID.
    pub fn add_dict_bytes(&mut self, raw_dict: &[u8]) -> Result<u32, FrameDecoderError> {
        let dict = Dictionary::decode_dict_inner(raw_dict)?;
        let id = dict.id;
        insert_dict(&mut self.dicts, dict);
        Ok(id)
    }

    /// Remove all registered dictionaries from this decoder.
    pub(crate) fn clear_dicts(&mut self) {
        self.dicts.clear();
    }

    pub fn force_dict(&mut self, dict_id: u32) -> Result<(), FrameDecoderError> {
        use FrameDecoderError as err;
        let Some(state) = self.state.as_mut() else {
            return Err(err::NotYetInitialized);
        };

        let dict = find_dict(&self.dicts, dict_id).ok_or(err::DictNotProvided { dict_id })?;
        state.decoder_scratch.init_from_dict(dict);
        state.using_dict = Some(dict_id);

        Ok(())
    }

    /// Returns how many bytes the frame contains after decompression
    pub fn content_size(&self) -> u64 {
        match &self.state {
            None => 0,
            Some(s) => s.frame_header.frame_content_size(),
        }
    }

    /// Returns the checksum that was read from the data. Only available after all bytes have been read. It is the last 4 bytes of a zstd-frame
    pub fn get_checksum_from_data(&self) -> Option<u32> {
        let state = self.state.as_ref()?;

        state.check_sum
    }

    /// Returns the checksum that was calculated while decoding.
    /// Only a sensible value after all decoded bytes have been collected/read from the FrameDecoder
    pub fn get_calculated_checksum(&self) -> Option<u32> {
        let state = self.state.as_ref()?;
        let cksum_64bit = state.decoder_scratch.buffer.hash.finish();
        //truncate to lower 32bit because reasons...
        Some(cksum_64bit as u32)
    }

    /// Counter for how many bytes have been consumed while decoding the frame
    pub fn bytes_read_from_source(&self) -> u64 {
        let state = match &self.state {
            None => return 0,
            Some(s) => s,
        };
        state.bytes_read_counter
    }

    /// Whether the current frames last block has been decoded yet
    /// If this returns true you can call the drain* functions to get all content
    /// (the read() function will drain automatically if this returns true)
    pub fn is_finished(&self) -> bool {
        let state = match &self.state {
            None => return true,
            Some(s) => s,
        };
        if state.frame_header.descriptor.content_checksum_flag() {
            state.frame_finished && state.check_sum.is_some()
        } else {
            state.frame_finished
        }
    }

    /// Counter for how many blocks have already been decoded
    pub fn blocks_decoded(&self) -> usize {
        let state = match &self.state {
            None => return 0,
            Some(s) => s,
        };
        state.block_counter
    }

    /// Decodes blocks from a reader. It requires that the framedecoder has been initialized first.
    /// The Strategy influences how many blocks will be decoded before the function returns
    /// This is important if you want to manage memory consumption carefully. If you don't care
    /// about that you can just choose the strategy "All" and have all blocks of the frame decoded into the buffer
    pub fn decode_blocks(
        &mut self,
        source: impl Read,
        strat: BlockDecodingStrategy,
    ) -> Result<bool, FrameDecoderError> {
        let state = self
            .state
            .as_mut()
            .ok_or(FrameDecoderError::NotYetInitialized)?;
        Self::decode_blocks_inner(state, source, strat, self.stop.as_deref())
    }

    #[inline(never)]
    fn decode_blocks_inner(
        state: &mut FrameDecoderState,
        mut source: impl Read,
        strat: BlockDecodingStrategy,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<bool, FrameDecoderError> {
        use FrameDecoderError as err;

        let mut block_dec = decoding::block_decoder::new();

        let buffer_size_before = state.decoder_scratch.buffer.len();
        let block_counter_before = state.block_counter;

        loop {
            check_stop(stop)?;
            vprintln!("################");
            vprintln!("Next Block: {}", state.block_counter);
            vprintln!("################");
            let (block_header, block_header_size) = block_dec
                .read_block_header(&mut source)
                .map_err(err::FailedToReadBlockHeader)?;
            let block_max_size = state
                .decoder_scratch
                .buffer
                .window_size
                .min(MAX_BLOCK_SIZE as usize) as u32;
            let raw_block_size = block_header
                .decompressed_size
                .max(block_header.content_size);
            if raw_block_size > block_max_size {
                return Err(err::FailedToReadBlockHeader(
                    BlockHeaderReadError::BlockSizeError(BlockSizeError::BlockSizeTooLarge {
                        size: raw_block_size,
                    }),
                ));
            }
            state.bytes_read_counter += u64::from(block_header_size);

            vprintln!();
            vprintln!(
                "Found {} block with size: {}, which will be of size: {}",
                block_header.block_type,
                block_header.content_size,
                block_header.decompressed_size
            );

            let bytes_read_in_block_body = block_dec
                .decode_block_content(&block_header, &mut state.decoder_scratch, &mut source)
                .map_err(err::FailedToReadBlockBody)?;
            state.bytes_read_counter += bytes_read_in_block_body;

            state.block_counter += 1;

            vprintln!("Output: {}", state.decoder_scratch.buffer.len());

            if block_header.last_block {
                state.frame_finished = true;
                if state.frame_header.descriptor.content_checksum_flag() {
                    let mut chksum = [0u8; 4];
                    source
                        .read_exact(&mut chksum)
                        .map_err(err::FailedToReadChecksum)?;
                    state.bytes_read_counter += 4;
                    let chksum = u32::from_le_bytes(chksum);
                    state.check_sum = Some(chksum);
                }
                break;
            }

            match strat {
                BlockDecodingStrategy::All => { /* keep going */ }
                BlockDecodingStrategy::UptoBlocks(n) => {
                    if state.block_counter - block_counter_before >= n {
                        break;
                    }
                }
                BlockDecodingStrategy::UptoBytes(n) => {
                    if state.decoder_scratch.buffer.len() - buffer_size_before >= n {
                        break;
                    }
                }
            }
        }

        Ok(state.frame_finished)
    }

    /// Collect bytes and retain window_size bytes while decoding is still going on.
    /// After decoding of the frame (is_finished() == true) has finished it will collect all remaining bytes
    pub fn collect(&mut self) -> Option<Vec<u8>> {
        let finished = self.is_finished();
        let state = self.state.as_mut()?;
        if finished {
            Some(state.decoder_scratch.buffer.drain())
        } else {
            state.decoder_scratch.buffer.drain_to_window_size()
        }
    }

    /// Collect bytes and retain window_size bytes while decoding is still going on.
    /// After decoding of the frame (is_finished() == true) has finished it will collect all remaining bytes
    pub fn collect_to_writer(&mut self, w: impl Write) -> Result<usize, Error> {
        let finished = self.is_finished();
        let state = match &mut self.state {
            None => return Ok(0),
            Some(s) => s,
        };
        if finished {
            state.decoder_scratch.buffer.drain_to_writer(w)
        } else {
            state.decoder_scratch.buffer.drain_to_window_size_writer(w)
        }
    }

    /// How many bytes can currently be collected from the decodebuffer, while decoding is going on this will be lower than the actual decodbuffer size
    /// because window_size bytes need to be retained for decoding.
    /// After decoding of the frame (is_finished() == true) has finished it will report all remaining bytes
    pub fn can_collect(&self) -> usize {
        let finished = self.is_finished();
        let state = match &self.state {
            None => return 0,
            Some(s) => s,
        };
        if finished {
            state.decoder_scratch.buffer.can_drain()
        } else {
            state
                .decoder_scratch
                .buffer
                .can_drain_to_window_size()
                .unwrap_or(0)
        }
    }

    /// Decodes as many blocks as possible from the source slice and reads from the decodebuffer into the target slice
    /// The source slice may contain only parts of a frame but must contain at least one full block to make progress
    ///
    /// By all means use decode_blocks if you have a io.Reader available. This is just for compatibility with other decompressors
    /// which try to serve an old-style c api
    ///
    /// Returns (read, written), if read == 0 then the source did not contain a full block and further calls with the same
    /// input will not make any progress!
    ///
    /// Note that no kind of block can be bigger than 128kb.
    /// So to be safe use at least 128*1024 (max block content size) + 3 (block_header size) + 18 (max frame_header size) bytes as your source buffer
    ///
    /// You may call this function with an empty source after all bytes have been decoded. This is equivalent to just call decoder.read(&mut target)
    pub fn decode_from_to(
        &mut self,
        source: &[u8],
        target: &mut [u8],
    ) -> Result<(usize, usize), FrameDecoderError> {
        use FrameDecoderError as err;
        let bytes_read_at_start = match &self.state {
            Some(s) => s.bytes_read_counter,
            None => 0,
        };

        if !self.is_finished() || self.state.is_none() {
            let mut mt_source = source;

            if self.state.is_none() {
                self.init(&mut mt_source)?;
            }

            //pseudo block to scope "state" so we can borrow self again after the block
            {
                let state = match &mut self.state {
                    Some(s) => s,
                    None => panic!("Bug in library"),
                };
                let mut block_dec = decoding::block_decoder::new();

                if state.frame_header.descriptor.content_checksum_flag()
                    && state.frame_finished
                    && state.check_sum.is_none()
                {
                    //this block is needed if the checksum were the only 4 bytes that were not included in the last decode_from_to call for a frame
                    if mt_source.len() >= 4 {
                        let chksum = mt_source[..4].try_into().expect("optimized away");
                        state.bytes_read_counter += 4;
                        let chksum = u32::from_le_bytes(chksum);
                        state.check_sum = Some(chksum);
                    }
                    return Ok((4, 0));
                }

                let stop = self.stop.as_deref();

                loop {
                    check_stop(stop)?;
                    //check if there are enough bytes for the next header
                    if mt_source.len() < 3 {
                        break;
                    }
                    let (block_header, block_header_size) = block_dec
                        .read_block_header(&mut mt_source)
                        .map_err(err::FailedToReadBlockHeader)?;
                    let block_max_size = state
                        .decoder_scratch
                        .buffer
                        .window_size
                        .min(MAX_BLOCK_SIZE as usize)
                        as u32;
                    let raw_block_size = block_header
                        .decompressed_size
                        .max(block_header.content_size);
                    if raw_block_size > block_max_size {
                        return Err(err::FailedToReadBlockHeader(
                            BlockHeaderReadError::BlockSizeError(
                                BlockSizeError::BlockSizeTooLarge {
                                    size: raw_block_size,
                                },
                            ),
                        ));
                    }

                    // check the needed size for the block before updating counters.
                    // If not enough bytes are in the source, the header will have to be read again, so act like we never read it in the first place
                    if mt_source.len() < block_header.content_size as usize {
                        break;
                    }
                    state.bytes_read_counter += u64::from(block_header_size);

                    let bytes_read_in_block_body = block_dec
                        .decode_block_content(
                            &block_header,
                            &mut state.decoder_scratch,
                            &mut mt_source,
                        )
                        .map_err(err::FailedToReadBlockBody)?;
                    state.bytes_read_counter += bytes_read_in_block_body;
                    state.block_counter += 1;

                    if block_header.last_block {
                        state.frame_finished = true;
                        if state.frame_header.descriptor.content_checksum_flag() {
                            //if there are enough bytes handle this here. Else the block at the start of this function will handle it at the next call
                            if mt_source.len() >= 4 {
                                let chksum = mt_source[..4].try_into().expect("optimized away");
                                state.bytes_read_counter += 4;
                                let chksum = u32::from_le_bytes(chksum);
                                state.check_sum = Some(chksum);
                            }
                        }
                        break;
                    }
                }
            }
        }

        let result_len = self.read(target).map_err(err::FailedToDrainDecodebuffer)?;
        let bytes_read_at_end = match &mut self.state {
            Some(s) => s.bytes_read_counter,
            None => panic!("Bug in library"),
        };
        let read_len = bytes_read_at_end - bytes_read_at_start;
        Ok((read_len as usize, result_len))
    }

    /// Decode multiple frames into the output slice.
    ///
    /// `input` must contain an exact number of frames.
    ///
    /// `output` must be large enough to hold the decompressed data. If you don't know
    /// how large the output will be, use [`FrameDecoder::decode_blocks`] instead.
    ///
    /// This calls [`FrameDecoder::init`], and all bytes currently in the decoder will be lost.
    ///
    /// Returns the number of bytes written to `output`.
    pub fn decode_all(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, FrameDecoderError> {
        let res = Self::decode_frames_direct(
            &mut self.state,
            &self.dicts,
            input,
            output,
            self.stop.as_deref(),
            false,
            true,
        )?;
        Ok(res.bytes_written)
    }

    #[inline(never)]
    fn decode_frames_direct<'a>(
        state_slot: &mut Option<FrameDecoderState>,
        dicts: &[(u32, Dictionary)],
        mut input: &'a [u8],
        mut output: &mut [u8],
        stop: Option<&dyn enough::Stop>,
        single_frame: bool,
        compute_checksum: bool,
    ) -> Result<DirectFramesResult<'a>, FrameDecoderError> {
        let mut total_bytes_written = 0usize;
        let mut last_checksum = None;
        while !input.is_empty() {
            check_stop(stop)?;
            let (frame_header, header_size, window_size) =
                match read_header_within_window_limit_slice(&mut input) {
                    Ok(v) => v,
                    Err(FrameDecoderError::ReadFrameHeaderError(
                        crate::decoding::errors::ReadFrameHeaderError::SkipFrame { length, .. },
                    )) => {
                        input = input
                            .get(length as usize..)
                            .ok_or(FrameDecoderError::FailedToSkipFrame)?;
                        continue;
                    }
                    Err(e) => return Err(e),
                };

            let dict_opt = if let Some(dict_id) = frame_header.dictionary_id() {
                Some(
                    find_dict(dicts, dict_id)
                        .ok_or(FrameDecoderError::DictNotProvided { dict_id })?,
                )
            } else {
                find_dict(dicts, 0)
            };

            let res = Self::decode_parsed_frame_direct(
                state_slot,
                dict_opt,
                frame_header,
                header_size,
                window_size,
                input,
                output,
                stop,
                compute_checksum,
            )?;
            input = res.rest;
            last_checksum = res.last_checksum;
            output = &mut output[res.bytes_written..];
            total_bytes_written += res.bytes_written;
            if single_frame {
                break;
            }
        }

        Ok(DirectFramesResult {
            bytes_written: total_bytes_written,
            rest: input,
            last_checksum,
        })
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn decode_parsed_frame_direct<'a>(
        state_slot: &mut Option<FrameDecoderState>,
        dict_opt: Option<&Dictionary>,
        frame_header: frame::FrameHeader,
        header_size: u8,
        window_size: u64,
        mut input: &'a [u8],
        output: &mut [u8],
        stop: Option<&dyn enough::Stop>,
        compute_checksum: bool,
    ) -> Result<DirectFramesResult<'a>, FrameDecoderError> {
        use crate::blocks::block::BlockType;
        use crate::blocks::literals_section::{LiteralsSection, LiteralsSectionType};
        use crate::blocks::sequence_section::SequencesHeader;
        use crate::common::MAX_BLOCK_SIZE;
        use crate::decoding::errors::{
            BlockHeaderReadError, BlockSizeError, DecodeBlockContentError, DecodeSequenceError,
            DecompressBlockError, ExecuteSequencesError,
        };
        use crate::decoding::literals_section_decoder::{
            decode_literals_into_scratch, decode_non_raw_literals_into_slice,
        };
        use crate::decoding::sequence_section_decoder::{
            DirectSeqError, decode_and_execute_sequences_to_slice,
        };
        use FrameDecoderError as err;

        let last_checksum;
        let window_size_usize = window_size as usize;
        let state = match state_slot {
            Some(s) => {
                s.reset_for_direct_with_dict(
                    frame_header,
                    header_size,
                    window_size_usize,
                    dict_opt,
                );
                s
            }
            None => {
                let mut fresh =
                    FrameDecoderState::new_for_direct(frame_header, header_size, window_size_usize);
                if let Some(d) = dict_opt {
                    fresh
                        .decoder_scratch
                        .prepare_for_direct(window_size_usize, Some(d));
                    fresh.using_dict = Some(d.id);
                }
                *state_slot = Some(fresh);
                state_slot.as_mut().unwrap()
            }
        };

        let dict_content: &[u8] = dict_opt.map_or(&[], |d| d.dict_content.as_slice());

        let frame_content_size = state.frame_header.declared_content_size();
        let mut frame_pos = 0usize;
        let mut frame_total_out = 0u64;

        let mut first_seq_block = true;
        let dict_fse: Option<&crate::decoding::scratch::FSEScratch> = dict_opt.map(|d| &d.fse);
        let block_max_size = window_size_usize.min(MAX_BLOCK_SIZE as usize);

        loop {
            check_stop(stop)?;
            if input.len() < 3 {
                return Err(err::FailedToReadBlockHeader(
                    BlockHeaderReadError::ReadError(crate::io::Error::from(
                        crate::io::ErrorKind::UnexpectedEof,
                    )),
                ));
            }
            let h0 = input[0];
            let h1 = input[1];
            let h2 = input[2];
            input = &input[3..];
            state.bytes_read_counter += 3;

            let last_block = (h0 & 1) == 1;
            let block_type = match (h0 >> 1) & 3 {
                0 => BlockType::Raw,
                1 => BlockType::RLE,
                2 => BlockType::Compressed,
                _ => {
                    return Err(err::FailedToReadBlockHeader(
                        BlockHeaderReadError::FoundReservedBlock,
                    ));
                }
            };
            let block_size = u32::from(h0 >> 3) | (u32::from(h1) << 5) | (u32::from(h2) << 13);
            if (block_size as usize) > block_max_size
                || (matches!(block_type, BlockType::RLE) && block_max_size == 0)
            {
                return Err(err::FailedToReadBlockHeader(
                    BlockHeaderReadError::BlockSizeError(BlockSizeError::BlockSizeTooLarge {
                        size: block_size,
                    }),
                ));
            }

            match block_type {
                BlockType::Raw => {
                    let len = block_size as usize;
                    if input.len() < len {
                        return Err(err::FailedToReadBlockBody(
                            DecodeBlockContentError::ReadError {
                                step: BlockType::Raw,
                                source: crate::io::Error::from(crate::io::ErrorKind::UnexpectedEof),
                            },
                        ));
                    }
                    if frame_pos + len > output.len() {
                        return Err(err::TargetTooSmall);
                    }
                    output[frame_pos..frame_pos + len].copy_from_slice(&input[..len]);
                    input = &input[len..];
                    frame_pos += len;
                    frame_total_out += len as u64;
                    state.bytes_read_counter += len as u64;
                }
                BlockType::RLE => {
                    if input.is_empty() {
                        return Err(err::FailedToReadBlockBody(
                            DecodeBlockContentError::ReadError {
                                step: BlockType::RLE,
                                source: crate::io::Error::from(crate::io::ErrorKind::UnexpectedEof),
                            },
                        ));
                    }
                    let byte = input[0];
                    input = &input[1..];
                    let len = block_size as usize;
                    if frame_pos + len > output.len() {
                        return Err(err::TargetTooSmall);
                    }
                    output[frame_pos..frame_pos + len].fill(byte);
                    frame_pos += len;
                    frame_total_out += len as u64;
                    state.bytes_read_counter += 1;
                }
                BlockType::Reserved => unreachable!(),
                BlockType::Compressed => {
                    let content_size = block_size as usize;
                    if input.len() < content_size {
                        return Err(err::FailedToReadBlockBody(
                            DecompressBlockError::BlockContentReadError(crate::io::Error::from(
                                crate::io::ErrorKind::UnexpectedEof,
                            ))
                            .into(),
                        ));
                    }
                    let block_src = &input[..content_size];
                    input = &input[content_size..];
                    state.bytes_read_counter += content_size as u64;

                    let mut section = LiteralsSection::new();
                    let bytes_in_lit_header =
                        section.parse_from_header(block_src).map_err(|e| {
                            err::FailedToReadBlockBody(DecompressBlockError::from(e).into())
                        })?;
                    let mut cursor = bytes_in_lit_header as usize;

                    let upper_limit_for_literals = match section.compressed_size {
                        Some(x) => x as usize,
                        None => match section.ls_type {
                            LiteralsSectionType::RLE => 1,
                            LiteralsSectionType::Raw => section.regenerated_size as usize,
                            _ => unreachable!(),
                        },
                    };

                    let remaining_after_lit_header = content_size - cursor;
                    if remaining_after_lit_header < upper_limit_for_literals {
                        return Err(err::FailedToReadBlockBody(
                            DecompressBlockError::MalformedSectionHeader {
                                expected_len: upper_limit_for_literals,
                                remaining_bytes: remaining_after_lit_header,
                            }
                            .into(),
                        ));
                    }

                    let lit_start = cursor;
                    let lit_src = &block_src[lit_start..lit_start + upper_limit_for_literals];
                    let regen_size = section.regenerated_size as usize;
                    if regen_size > block_max_size {
                        return Err(err::FailedToReadBlockBody(
                            DecompressBlockError::ExecuteSequencesError(
                                ExecuteSequencesError::BlockContentTooLarge,
                            )
                            .into(),
                        ));
                    }
                    let split_at = frame_pos + block_max_size + 32;
                    let can_split_lits = !matches!(section.ls_type, LiteralsSectionType::Raw)
                        && frame_content_size
                            .is_some_and(|fcs| (split_at + regen_size + 32) as u64 <= fcs)
                        && split_at + regen_size + 32 <= output.len();

                    cursor += upper_limit_for_literals;

                    let (out_slice, literals_buf): (&mut [u8], &[u8]) = if can_split_lits {
                        let (out_part, lit_part) = output.split_at_mut(split_at);
                        let bytes_used_lit = decode_non_raw_literals_into_slice(
                            &section,
                            &mut state.decoder_scratch.huf,
                            lit_src,
                            &mut lit_part[..regen_size],
                        )
                        .map_err(|e| {
                            err::FailedToReadBlockBody(DecompressBlockError::from(e).into())
                        })?;
                        debug_assert_eq!(bytes_used_lit as usize, upper_limit_for_literals);
                        (out_part, &lit_part[..regen_size + 32])
                    } else {
                        let (used_scratch, bytes_used_lit) = decode_literals_into_scratch(
                            &section,
                            &mut state.decoder_scratch.huf,
                            lit_src,
                            &mut state.decoder_scratch.literals_buffer,
                        )
                        .map_err(|e| {
                            err::FailedToReadBlockBody(DecompressBlockError::from(e).into())
                        })?;
                        debug_assert_eq!(bytes_used_lit as usize, upper_limit_for_literals);
                        let lits: &[u8] = if used_scratch {
                            &state.decoder_scratch.literals_buffer[..regen_size + 32]
                        } else {
                            &block_src[lit_start..]
                        };
                        (&mut output[..], lits)
                    };

                    let mut seq_section = SequencesHeader::new();
                    let bytes_in_seq_header = seq_section
                        .parse_from_header(&block_src[cursor..])
                        .map_err(|e| {
                        err::FailedToReadBlockBody(DecompressBlockError::from(e).into())
                    })?;
                    cursor += bytes_in_seq_header as usize;
                    let seq_src = &block_src[cursor..];

                    if seq_section.num_sequences != 0 {
                        let block_limit = frame_pos + block_max_size;
                        // Lazily restore only the dictionary FSE tables that the
                        // first sequence block actually consumes via `Repeat`.
                        let lazy_dict_fse = if first_seq_block {
                            first_seq_block = false;
                            dict_fse
                        } else {
                            None
                        };
                        decode_and_execute_sequences_to_slice(
                            &seq_section,
                            seq_src,
                            &mut state.decoder_scratch.fse,
                            lazy_dict_fse,
                            &mut state.decoder_scratch.offset_hist,
                            literals_buf,
                            regen_size,
                            out_slice,
                            &mut frame_pos,
                            &mut frame_total_out,
                            0,
                            window_size_usize,
                            dict_content,
                            block_limit,
                            true,
                        )
                        .map_err(|e| match e {
                            DirectSeqError::TargetTooSmall => err::TargetTooSmall,
                            DirectSeqError::Block(be) => err::FailedToReadBlockBody(be.into()),
                        })?;
                    } else {
                        if !seq_src.is_empty() {
                            return Err(err::FailedToReadBlockBody(
                                DecompressBlockError::DecodeSequenceError(
                                    DecodeSequenceError::ExtraBits {
                                        bits_remaining: seq_src.len() as isize * 8,
                                    },
                                )
                                .into(),
                            ));
                        }
                        if regen_size > block_max_size {
                            return Err(err::FailedToReadBlockBody(
                                DecompressBlockError::ExecuteSequencesError(
                                    ExecuteSequencesError::BlockContentTooLarge,
                                )
                                .into(),
                            ));
                        }
                        if frame_pos + regen_size > out_slice.len() {
                            return Err(err::TargetTooSmall);
                        }
                        out_slice[frame_pos..frame_pos + regen_size]
                            .copy_from_slice(&literals_buf[..regen_size]);
                        frame_pos += regen_size;
                        frame_total_out += regen_size as u64;
                    }
                }
            }

            state.block_counter += 1;

            if last_block {
                state.frame_finished = true;
                if state.frame_header.descriptor.content_checksum_flag() {
                    if input.len() < 4 {
                        return Err(err::FailedToReadChecksum(crate::io::Error::from(
                            crate::io::ErrorKind::UnexpectedEof,
                        )));
                    }
                    let chksum = u32::from_le_bytes(input[..4].try_into().unwrap());
                    input = &input[4..];
                    state.bytes_read_counter += 4;
                    state.check_sum = Some(chksum);
                    if compute_checksum {
                        let mut hasher = crate::xxhash64::XxHash64::with_seed(0);
                        hasher.write(&output[..frame_pos]);
                        let got = hasher.finish() as u32;
                        state.decoder_scratch.buffer.hash = hasher;
                        last_checksum = Some((chksum, got));
                    } else {
                        last_checksum = None;
                    }
                } else {
                    last_checksum = None;
                }
                break;
            }
        }

        Ok(DirectFramesResult {
            bytes_written: frame_pos,
            rest: input,
            last_checksum,
        })
    }

    /// Decode multiple frames into the extra capacity of the output vector.
    ///
    /// `input` must contain an exact number of frames.
    ///
    /// `output` must have enough extra capacity to hold the decompressed data.
    /// This function will not reallocate or grow the vector. If you don't know
    /// how large the output will be, use [`FrameDecoder::decode_blocks`] instead.
    ///
    /// This calls [`FrameDecoder::init`], and all bytes currently in the decoder will be lost.
    ///
    /// The length of the output vector is updated to include the decompressed data.
    /// The length is not changed if an error occurs.
    pub fn decode_all_to_vec(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<(), FrameDecoderError> {
        let len = output.len();
        let cap = output.capacity();
        output.resize(cap, 0);
        match self.decode_all(input, &mut output[len..]) {
            Ok(bytes_written) => {
                let new_len = core::cmp::min(len + bytes_written, cap); // Sanitizes `bytes_written`.
                output.resize(new_len, 0);
                Ok(())
            }
            Err(e) => {
                output.resize(len, 0);
                Err(e)
            }
        }
    }
}

/// Read bytes from the decode_buffer that are no longer needed. While the frame is not yet finished
/// this will retain window_size bytes, else it will drain it completely
impl Read for FrameDecoder {
    fn read(&mut self, target: &mut [u8]) -> Result<usize, Error> {
        let state = match &mut self.state {
            None => return Ok(0),
            Some(s) => s,
        };
        if state.frame_finished {
            state.decoder_scratch.buffer.read_all(target)
        } else {
            state.decoder_scratch.buffer.read(target)
        }
    }
}

struct DirectFramesResult<'a> {
    bytes_written: usize,
    rest: &'a [u8],
    last_checksum: Option<(u32, u32)>,
}

impl FrameDecoder {
    /// Decompress all frames in `data` directly into caller-owned `output`,
    /// enforcing `max_output_size`, `verify_checksum`, `Frame_Content_Size`,
    /// and cooperative cancellation.
    #[inline(never)]
    pub(crate) fn decompress_into_slice(
        &mut self,
        data: &[u8],
        output: &mut [u8],
        max_output_size: Option<usize>,
        verify_checksum: bool,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<(usize, usize), crate::DecompressError> {
        use crate::DecompressError;
        use crate::decoding::errors::ReadFrameHeaderError;

        let live_stop = stop.and_then(|s| s.live());
        if let Some(s) = live_stop {
            s.check()?;
        }
        if data.is_empty() {
            return Err(DecompressError::InvalidHeader);
        }

        let mut input = data;
        let mut total_written = 0usize;

        while !input.is_empty() {
            if let Some(s) = live_stop {
                s.check()?;
            }

            let (frame_header, header_size, window_size) =
                match read_header_within_window_limit_slice(&mut input) {
                    Ok(v) => v,
                    Err(FrameDecoderError::ReadFrameHeaderError(
                        ReadFrameHeaderError::SkipFrame { length, .. },
                    )) => {
                        input = input
                            .get(length as usize..)
                            .ok_or(DecompressError::InvalidHeader)?;
                        continue;
                    }
                    Err(e) => return Err(DecompressError::from_header_error(e)),
                };

            let dict_opt = if let Some(dict_id) = frame_header.dictionary_id() {
                Some(
                    find_dict(&self.dicts, dict_id)
                        .ok_or(DecompressError::DictNotProvided { dict_id })?,
                )
            } else {
                find_dict(&self.dicts, 0)
            };

            let declared_fcs = frame_header.declared_content_size();
            let cap_limit = max_output_size.map(|m| m.saturating_sub(total_written));
            if let (Some(fcs), Some(rem_cap)) = (declared_fcs, cap_limit)
                && fcs > rem_cap as u64
            {
                return Err(DecompressError::OutputSizeExceeded {
                    max_output_size: max_output_size.unwrap(),
                });
            }

            let slice_rem = output.len() - total_written;
            if let Some(fcs) = declared_fcs
                && fcs > slice_rem as u64
            {
                return Err(DecompressError::InsufficientSpace);
            }

            let allowed = match cap_limit {
                Some(rem_cap) => slice_rem.min(rem_cap),
                None => slice_rem,
            };
            let frame_target_len = match declared_fcs {
                Some(fcs) => (fcs as usize).min(allowed),
                None => allowed,
            };

            let res = match Self::decode_parsed_frame_direct(
                &mut self.state,
                dict_opt,
                frame_header,
                header_size,
                window_size,
                input,
                &mut output[total_written..total_written + frame_target_len],
                live_stop,
                verify_checksum,
            ) {
                Ok(res) => res,
                Err(FrameDecoderError::TargetTooSmall) => {
                    if let Some(max) = max_output_size
                        && total_written + frame_target_len >= max
                        && max <= output.len()
                    {
                        return Err(DecompressError::OutputSizeExceeded {
                            max_output_size: max,
                        });
                    }
                    if let Some(fcs) = declared_fcs
                        && (fcs as usize) <= slice_rem
                    {
                        return Err(DecompressError::ContentSizeMismatch {
                            declared: fcs,
                            actual: None,
                        });
                    }
                    return Err(DecompressError::InsufficientSpace);
                }
                Err(e) => return Err(DecompressError::from_body_error(e)),
            };
            input = res.rest;

            if let Some(fcs) = declared_fcs
                && res.bytes_written as u64 != fcs
            {
                return Err(DecompressError::ContentSizeMismatch {
                    declared: fcs,
                    actual: Some(res.bytes_written as u64),
                });
            }
            if verify_checksum
                && let Some((expected, got)) = res.last_checksum
                && expected != got
            {
                return Err(DecompressError::ChecksumMismatch { expected, got });
            }

            total_written += res.bytes_written;
        }

        Ok((data.len() - input.len(), total_written))
    }

    /// Decompress all frames in `data`, appending into `out` while enforcing
    /// `max_output_size`, `verify_checksum`, `Frame_Content_Size`, and
    /// cooperative cancellation. On error, `out` is truncated back to its
    /// original length.
    pub(crate) fn decompress_into_vec(
        &mut self,
        data: &[u8],
        out: &mut Vec<u8>,
        max_output_size: Option<usize>,
        verify_checksum: bool,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<(usize, usize), crate::DecompressError> {
        let initial_len = out.len();
        match self.decompress_into_vec_inner(data, out, max_output_size, verify_checksum, stop) {
            Ok(outcome) => Ok(outcome),
            Err(e) => {
                out.truncate(initial_len);
                Err(e)
            }
        }
    }

    #[inline(never)]
    fn decompress_into_vec_inner(
        &mut self,
        data: &[u8],
        out: &mut Vec<u8>,
        max_output_size: Option<usize>,
        verify_checksum: bool,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<(usize, usize), crate::DecompressError> {
        use crate::DecompressError;
        use crate::common::MAX_BLOCK_SIZE;
        use crate::decoding::errors::ReadFrameHeaderError;

        let live_stop = stop.and_then(|s| s.live());
        if let Some(s) = live_stop {
            s.check()?;
        }
        if data.is_empty() {
            return Err(DecompressError::InvalidHeader);
        }

        let start_out_len = out.len();
        let mut input = data;

        while !input.is_empty() {
            if let Some(s) = live_stop {
                s.check()?;
            }

            let (frame_header, header_size, window_size) =
                match read_header_within_window_limit_slice(&mut input) {
                    Ok(v) => v,
                    Err(FrameDecoderError::ReadFrameHeaderError(
                        ReadFrameHeaderError::SkipFrame { length, .. },
                    )) => {
                        input = input
                            .get(length as usize..)
                            .ok_or(DecompressError::InvalidHeader)?;
                        continue;
                    }
                    Err(e) => return Err(DecompressError::from_header_error(e)),
                };

            let dict_opt = if let Some(dict_id) = frame_header.dictionary_id() {
                Some(
                    find_dict(&self.dicts, dict_id)
                        .ok_or(DecompressError::DictNotProvided { dict_id })?,
                )
            } else {
                find_dict(&self.dicts, 0)
            };

            let emitted_so_far = out.len() - start_out_len;
            let remaining_cap = max_output_size.map(|m| m.saturating_sub(emitted_so_far));
            let declared_fcs = frame_header.declared_content_size();

            if let (Some(fcs), Some(rem_cap)) = (declared_fcs, remaining_cap)
                && fcs > rem_cap as u64
            {
                return Err(DecompressError::OutputSizeExceeded {
                    max_output_size: max_output_size.unwrap(),
                });
            }

            let max_possible_from_input = (input.len() / 4).saturating_mul(MAX_BLOCK_SIZE as usize);
            let direct_alloc_limit = input
                .len()
                .saturating_mul(64)
                .max(64 * 1024)
                .min(max_possible_from_input);

            if let Some(fcs) = declared_fcs
                && fcs <= direct_alloc_limit as u64
            {
                let fcs_usize = fcs as usize;
                let frame_out_start = out.len();
                out.resize(frame_out_start + fcs_usize, 0);

                let res = match Self::decode_parsed_frame_direct(
                    &mut self.state,
                    dict_opt,
                    frame_header,
                    header_size,
                    window_size,
                    input,
                    &mut out[frame_out_start..],
                    live_stop,
                    verify_checksum,
                ) {
                    Ok(res) => res,
                    Err(FrameDecoderError::TargetTooSmall) => {
                        if let Some(rem_cap) = remaining_cap
                            && fcs_usize == rem_cap
                        {
                            return Err(DecompressError::OutputSizeExceeded {
                                max_output_size: max_output_size.unwrap(),
                            });
                        }
                        return Err(DecompressError::ContentSizeMismatch {
                            declared: fcs,
                            actual: None,
                        });
                    }
                    Err(e) => return Err(DecompressError::from_body_error(e)),
                };
                input = res.rest;

                if res.bytes_written != fcs_usize {
                    return Err(DecompressError::ContentSizeMismatch {
                        declared: fcs,
                        actual: Some(res.bytes_written as u64),
                    });
                }
                if verify_checksum
                    && let Some((expected, got)) = res.last_checksum
                    && expected != got
                {
                    return Err(DecompressError::ChecksumMismatch { expected, got });
                }
            } else {
                let window_size_usize = window_size as usize;
                let dict_id = frame_header.dictionary_id();
                let state = match &mut self.state {
                    Some(s) => {
                        s.reset_for_streaming_lazy(frame_header, header_size, window_size_usize);
                        s
                    }
                    None => {
                        self.state = Some(FrameDecoderState::new_for_direct(
                            frame_header,
                            header_size,
                            window_size_usize,
                        ));
                        self.state.as_mut().unwrap()
                    }
                };
                state.decoder_scratch.buffer.checksum_enabled =
                    verify_checksum && state.frame_header.descriptor.content_checksum_flag();
                if let Some(id) = dict_id {
                    let dict = find_dict(&self.dicts, id)
                        .ok_or(DecompressError::DictNotProvided { dict_id: id })?;
                    state.decoder_scratch.init_from_dict(dict);
                    state.using_dict = Some(id);
                } else if let Some(dict) = find_dict(&self.dicts, 0) {
                    state.decoder_scratch.init_from_dict(dict);
                    state.using_dict = Some(0);
                }

                while !self.is_finished() {
                    let state = self.state.as_mut().unwrap();
                    Self::decode_blocks_inner(
                        state,
                        &mut input,
                        BlockDecodingStrategy::UptoBlocks(1),
                        live_stop,
                    )
                    .map_err(DecompressError::from_body_error)?;

                    let frame_decoded = state.decoder_scratch.buffer.total_output_counter;
                    if let Some(rem_cap) = remaining_cap
                        && frame_decoded > rem_cap as u64
                    {
                        return Err(DecompressError::OutputSizeExceeded {
                            max_output_size: max_output_size.unwrap(),
                        });
                    }
                    if let Some(fcs) = declared_fcs
                        && frame_decoded > fcs
                    {
                        return Err(DecompressError::ContentSizeMismatch {
                            declared: fcs,
                            actual: Some(frame_decoded),
                        });
                    }

                    self.collect_to_writer(&mut *out)
                        .map_err(|_| DecompressError::CorruptData)?;
                }

                self.collect_to_writer(&mut *out)
                    .map_err(|_| DecompressError::CorruptData)?;

                let frame_decoded = self
                    .state
                    .as_ref()
                    .unwrap()
                    .decoder_scratch
                    .buffer
                    .total_output_counter;
                if let Some(fcs) = declared_fcs
                    && frame_decoded != fcs
                {
                    return Err(DecompressError::ContentSizeMismatch {
                        declared: fcs,
                        actual: Some(frame_decoded),
                    });
                }
                if verify_checksum && let Some(expected) = self.get_checksum_from_data() {
                    let got = self.get_calculated_checksum().unwrap_or(0);
                    if expected != got {
                        return Err(DecompressError::ChecksumMismatch { expected, got });
                    }
                }
            }
        }

        Ok((data.len() - input.len(), out.len() - start_out_len))
    }
}
