//! Utilities and representations for a frame header.
use crate::common::MAGIC_NUM;
use alloc::vec::Vec;

/// A header for a single Zstandard frame.
///
/// <https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#frame_header>
#[derive(Debug)]
pub struct FrameHeader {
    /// Optionally, the original (uncompressed) size of the data within the frame in bytes.
    /// If not present, `window_size` must be set.
    pub frame_content_size: Option<u64>,
    /// If set to true, data must be regenerated within a single
    /// continuous memory segment.
    pub single_segment: bool,
    /// If set to true, a 32 bit content checksum will be present
    /// at the end of the frame.
    pub content_checksum: bool,
    /// If a dictionary ID is provided, the ID of that dictionary.
    pub dictionary_id: Option<u64>,
    /// The minimum memory buffer required to compress a frame. If not present,
    /// `single_segment` will be set to true. If present, this value must be greater than 1KB
    /// and less than 3.75TB. Encoders should not generate a frame that requires a window size larger than
    /// 8mb.
    pub window_size: Option<u64>,
}

impl FrameHeader {
    /// Compute `(fcs_flag, fcs_byte_len)` per RFC 8878 §3.1.1.1.1.1.
    #[inline]
    fn fcs_encoding(&self) -> (u8, usize) {
        match self.frame_content_size {
            None => (0, 0),
            Some(fcs) if fcs <= 255 && self.single_segment => (0, 1),
            Some(fcs) if (256..=65_791).contains(&fcs) => (1, 2),
            Some(fcs) if fcs <= u32::MAX as u64 => (2, 4),
            Some(_) => (3, 8),
        }
    }

    /// Compute `(dict_id_flag, dict_id_byte_len)` per RFC 8878 §3.1.1.1.1.6.
    ///
    /// A dictionary ID of `0` means "no dictionary ID" (flag 0, 0 bytes),
    /// matching C `libzstd` `ZSTD_writeFrameHeader`.
    #[inline]
    fn dict_id_encoding(&self) -> (u8, usize) {
        match self.dictionary_id {
            None | Some(0) => (0, 0),
            Some(id) if id <= 0xFF => (1, 1),
            Some(id) if id <= 0xFFFF => (2, 2),
            Some(_) => (3, 4),
        }
    }

    /// Writes the serialized frame header into the provided buffer.
    ///
    /// The returned header *does include* a frame header descriptor.
    pub fn serialize(self, output: &mut Vec<u8>) {
        vprintln!("Serializing frame with header: {self:?}");
        // Magic Number:
        output.extend_from_slice(&MAGIC_NUM.to_le_bytes());

        // `Frame_Header_Descriptor`:
        output.push(self.descriptor());

        // `Window_Descriptor` (omitted when `single_segment` is set):
        if !self.single_segment {
            if let Some(window_size) = self.window_size {
                let log = window_size
                    .clamp(1024, 1u64 << 41)
                    .next_power_of_two()
                    .ilog2();
                let exponent = (log - 10) as u8;
                output.push(exponent << 3);
            }
        }

        if let Some(id) = self.dictionary_id
            && id != 0
        {
            let (_, dict_bytes) = self.dict_id_encoding();
            output.extend_from_slice(&id.to_le_bytes()[..dict_bytes]);
        }

        if let Some(fcs) = self.frame_content_size {
            let (_, fcs_bytes) = self.fcs_encoding();
            let encoded = if fcs_bytes == 2 { fcs - 256 } else { fcs };
            output.extend_from_slice(&encoded.to_le_bytes()[..fcs_bytes]);
        }
    }

    /// Generate a serialized frame header descriptor for the frame header.
    ///
    /// https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#frame_header_descriptor
    fn descriptor(&self) -> u8 {
        if self.single_segment {
            assert!(
                self.frame_content_size.is_some(),
                "if the `single_segment` flag is set to true, then a frame content size must be provided"
            );
        } else {
            assert!(
                self.window_size.is_some(),
                "if the `single_segment` flag is set to false, then a window size must be provided"
            );
        }

        let (dict_flag, _) = self.dict_id_encoding();
        let (fcs_flag, _) = self.fcs_encoding();
        let checksum_bit = u8::from(self.content_checksum) << 2;
        let single_seg_bit = u8::from(self.single_segment) << 5;
        dict_flag | checksum_bit | single_seg_bit | (fcs_flag << 6)
    }
}

#[cfg(test)]
mod tests {
    use super::FrameHeader;
    use crate::decoding::frame::{FrameDescriptor, read_frame_header};
    use alloc::vec::Vec;

    #[test]
    fn frame_header_descriptor_decode() {
        let header = FrameHeader {
            frame_content_size: Some(1),
            single_segment: true,
            content_checksum: false,
            dictionary_id: None,
            window_size: None,
        };
        let descriptor = header.descriptor();
        let decoded_descriptor = FrameDescriptor(descriptor);
        assert_eq!(decoded_descriptor.frame_content_size_bytes().unwrap(), 1);
        assert!(!decoded_descriptor.content_checksum_flag());
        assert_eq!(decoded_descriptor.dictionary_id_bytes().unwrap(), 0);
    }

    #[test]
    fn frame_header_decode() {
        let header = FrameHeader {
            frame_content_size: Some(1),
            single_segment: true,
            content_checksum: false,
            dictionary_id: None,
            window_size: None,
        };

        let mut serialized_header = Vec::new();
        header.serialize(&mut serialized_header);
        let parsed_header = read_frame_header(serialized_header.as_slice()).unwrap().0;
        assert!(parsed_header.dictionary_id().is_none());
        assert_eq!(parsed_header.frame_content_size(), 1);
    }

    #[test]
    #[should_panic]
    fn catches_single_segment_no_fcs() {
        let header = FrameHeader {
            frame_content_size: None,
            single_segment: true,
            content_checksum: false,
            dictionary_id: None,
            window_size: Some(1),
        };

        let mut serialized_header = Vec::new();
        header.serialize(&mut serialized_header);
    }

    #[test]
    #[should_panic]
    fn catches_single_segment_no_winsize() {
        let header = FrameHeader {
            frame_content_size: Some(7),
            single_segment: false,
            content_checksum: false,
            dictionary_id: None,
            window_size: None,
        };

        let mut serialized_header = Vec::new();
        header.serialize(&mut serialized_header);
    }
}
