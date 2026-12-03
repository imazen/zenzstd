use alloc::vec::Vec;
use core::convert::TryInto;

use crate::decoding::errors::DictionaryDecodeError;
use crate::decoding::scratch::FSEScratch;
use crate::decoding::scratch::HuffmanScratch;

/// A pre-parsed Zstandard dictionary for decompression (raw content or RFC 8878
/// formatted with pre-trained Huffman/FSE tables and repeat offsets).
///
/// <https://github.com/facebook/zstd/blob/dev/doc/zstd_compression_format.md#dictionary-format>
#[derive(Clone)]
pub struct Dictionary {
    /// A 4-byte value used by decoders to verify the matching dictionary.
    #[cfg(feature = "ruzstd-compat")]
    pub id: u32,
    #[cfg(not(feature = "ruzstd-compat"))]
    pub(crate) id: u32,
    /// A dictionary can contain an entropy table, either FSE or
    /// Huffman.
    #[cfg(feature = "fuzz_exports")]
    pub fse: FSEScratch,
    /// A dictionary can contain an entropy table, either FSE or
    /// Huffman.
    #[cfg(not(feature = "fuzz_exports"))]
    pub(crate) fse: FSEScratch,
    /// A dictionary can contain an entropy table, either FSE or
    /// Huffman.
    #[cfg(feature = "fuzz_exports")]
    pub huf: HuffmanScratch,
    /// A dictionary can contain an entropy table, either FSE or
    /// Huffman.
    #[cfg(not(feature = "fuzz_exports"))]
    pub(crate) huf: HuffmanScratch,
    /// Raw dictionary bytes used as initial match history.
    #[cfg(feature = "ruzstd-compat")]
    pub dict_content: Vec<u8>,
    #[cfg(not(feature = "ruzstd-compat"))]
    pub(crate) dict_content: Vec<u8>,
    /// Initial repeat offset history `[offset1, offset2, offset3]`.
    #[cfg(feature = "ruzstd-compat")]
    pub offset_hist: [u32; 3],
    #[cfg(not(feature = "ruzstd-compat"))]
    pub(crate) offset_hist: [u32; 3],
}

/// This 4 byte (little endian) magic number refers to the start of a dictionary
pub const MAGIC_NUM: [u8; 4] = [0x37, 0xA4, 0x30, 0xEC];

impl core::fmt::Debug for Dictionary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Dictionary")
            .field("id", &self.id)
            .field("content_len", &self.dict_content.len())
            .field("offset_hist", &self.offset_hist)
            .finish()
    }
}

impl Dictionary {
    /// Create a raw-content dictionary (without pre-trained entropy tables)
    /// with the given non-zero dictionary ID and content bytes.
    ///
    /// Uses the standard Zstd default initial repeat offsets `[1, 4, 8]`.
    ///
    /// # Panics
    /// Panics if `id` is zero.
    pub fn new_raw(id: u32, content: Vec<u8>) -> Self {
        assert!(id != 0, "dictionary ID must be non-zero");
        Self {
            id,
            fse: FSEScratch::new(),
            huf: HuffmanScratch::new(),
            dict_content: content,
            offset_hist: [1, 4, 8],
        }
    }

    /// Return the dictionary ID.
    #[inline]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// Return the dictionary content bytes used as initial match history.
    #[inline]
    pub fn content(&self) -> &[u8] {
        &self.dict_content
    }

    /// Return the initial repeat offset history `[offset1, offset2, offset3]`.
    #[inline]
    pub const fn offset_history(&self) -> [u32; 3] {
        self.offset_hist
    }

    /// Parse a formatted RFC 8878 Zstandard dictionary (magic `0xEC30A437`,
    /// dictionary ID, entropy tables, repeat offsets, and content).
    pub fn from_formatted(raw: &[u8]) -> Result<Self, crate::DecompressError> {
        Self::decode_dict_inner(raw).map_err(|_| crate::DecompressError::InvalidDictionary)
    }

    /// Parses the dictionary from `raw` and populates its entropy tables
    /// (legacy `ruzstd-compat` constructor with detailed error enum).
    #[cfg(feature = "ruzstd-compat")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ruzstd-compat")))]
    pub fn decode_dict(raw: &[u8]) -> Result<Dictionary, DictionaryDecodeError> {
        Self::decode_dict_inner(raw)
    }

    #[cfg(all(test, not(feature = "ruzstd-compat")))]
    pub(crate) fn decode_dict(raw: &[u8]) -> Result<Dictionary, DictionaryDecodeError> {
        Self::decode_dict_inner(raw)
    }

    pub(crate) fn decode_dict_inner(raw: &[u8]) -> Result<Dictionary, DictionaryDecodeError> {
        // Header is 4 bytes magic + 4 bytes dict_id. Indexing without this check
        // would panic on inputs <8 bytes (CVE-class denial of service).
        const DICT_HEADER_LEN: usize = 8;
        if raw.len() < DICT_HEADER_LEN {
            return Err(DictionaryDecodeError::DictionaryTooShort {
                got: raw.len(),
                need: DICT_HEADER_LEN,
            });
        }

        let mut new_dict = Dictionary {
            id: 0,
            fse: FSEScratch::new(),
            huf: HuffmanScratch::new(),
            dict_content: Vec::new(),
            offset_hist: [2, 4, 8],
        };

        let magic_num: [u8; 4] = raw[..4].try_into().expect("len checked above");
        if magic_num != MAGIC_NUM {
            return Err(DictionaryDecodeError::BadMagicNum { got: magic_num });
        }

        let dict_id = raw[4..8].try_into().expect("len checked above");
        let dict_id = u32::from_le_bytes(dict_id);
        new_dict.id = dict_id;

        let raw_tables = &raw[8..];

        let huf_size = new_dict.huf.table.build_decoder(raw_tables)?;
        let raw_tables = &raw_tables[huf_size as usize..];

        let of_size = new_dict.fse.offsets.build_decoder(
            raw_tables,
            crate::decoding::sequence_section_decoder::OF_MAX_LOG,
        )?;
        let raw_tables = &raw_tables[of_size..];

        let ml_size = new_dict.fse.match_lengths.build_decoder(
            raw_tables,
            crate::decoding::sequence_section_decoder::ML_MAX_LOG,
        )?;
        let raw_tables = &raw_tables[ml_size..];

        let ll_size = new_dict.fse.literal_lengths.build_decoder(
            raw_tables,
            crate::decoding::sequence_section_decoder::LL_MAX_LOG,
        )?;
        let raw_tables = &raw_tables[ll_size..];

        new_dict.fse.rebuild_seq_tables(
            &crate::decoding::sequence_section_decoder::LL_CODE_TABLE,
            &crate::decoding::sequence_section_decoder::ML_CODE_TABLE,
        );

        // The 12 rep-offset bytes must follow all entropy tables. Verify before indexing
        // to avoid panics on truncated dictionaries (CVE-class DoS).
        const REP_OFFSET_BYTES: usize = 12;
        if raw_tables.len() < REP_OFFSET_BYTES {
            return Err(DictionaryDecodeError::MissingOffsetHistory {
                got: raw_tables.len(),
            });
        }

        let offset1 = raw_tables[0..4].try_into().expect("len checked above");
        let offset1 = u32::from_le_bytes(offset1);

        let offset2 = raw_tables[4..8].try_into().expect("len checked above");
        let offset2 = u32::from_le_bytes(offset2);

        let offset3 = raw_tables[8..12].try_into().expect("len checked above");
        let offset3 = u32::from_le_bytes(offset3);

        new_dict.offset_hist[0] = offset1;
        new_dict.offset_hist[1] = offset2;
        new_dict.offset_hist[2] = offset3;

        let raw_content = &raw_tables[12..];
        new_dict.dict_content.extend(raw_content);

        Ok(new_dict)
    }
}
