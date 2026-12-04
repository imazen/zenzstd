//! Utilities and representations for the first half of a block, the literals section.
//! It contains data that is then copied from by the sequences section.
use crate::decoding::errors::LiteralsSectionParseError;

/// A compressed block consists of two sections, a literals section, and a sequences section.
///
/// This is the first of those two sections. A literal is just any arbitrary data, and it is copied by the sequences section
pub struct LiteralsSection {
    /// - If this block is of type [LiteralsSectionType::Raw], then the data is `regenerated_bytes`
    ///   bytes long, and it contains the raw literals data to be used during the second section,
    ///   the sequences section.
    /// - If this block is of type [LiteralsSectionType::RLE],
    ///   then the literal consists of a single byte repeated `regenerated_size` times.
    /// - For types [LiteralsSectionType::Compressed] or [LiteralsSectionType::Treeless],
    ///   then this is the size of the decompressed data.
    pub regenerated_size: u32,
    /// - For types [LiteralsSectionType::Raw] and [LiteralsSectionType::RLE], this value is not present.
    /// - For types [LiteralsSectionType::Compressed] and [LiteralsSectionType::Treeless], this value will
    ///   be set to the size of the compressed data.
    pub compressed_size: Option<u32>,
    /// This value will be either 1 stream or 4 streams if the literal is of type
    /// [LiteralsSectionType::Compressed] or [LiteralsSectionType::Treeless], and it
    /// is not used for RLE or uncompressed literals.
    pub num_streams: Option<u8>,
    /// The type of the literal section.
    pub ls_type: LiteralsSectionType,
}

/// The way which a literal section is encoded.
pub enum LiteralsSectionType {
    /// Literals are stored uncompressed.
    Raw,
    /// Literals consist of a single byte value repeated [LiteralsSection::regenerated_size] times.
    #[allow(clippy::upper_case_acronyms)]
    RLE,
    /// This is a standard Huffman-compressed block, starting with a Huffman tree description.
    /// In this mode, there are at least *2* different literals represented in the Huffman tree
    /// description.
    Compressed,
    /// This is a Huffman-compressed block,
    /// using the Huffman tree from the previous [LiteralsSectionType::Compressed] block
    /// in the sequence. If this mode is triggered without any previous Huffman-tables in the
    /// frame (or dictionary), it should be treated as data corruption.
    Treeless,
}

impl Default for LiteralsSection {
    fn default() -> Self {
        Self::new()
    }
}

impl LiteralsSection {
    /// Create a new [LiteralsSection].
    pub fn new() -> LiteralsSection {
        LiteralsSection {
            regenerated_size: 0,
            compressed_size: None,
            num_streams: None,
            ls_type: LiteralsSectionType::Raw,
        }
    }

    /// Parse the header into `self`, and returns the number of bytes read.
    #[inline]
    pub fn parse_from_header(&mut self, raw: &[u8]) -> Result<u8, LiteralsSectionParseError> {
        let Some(&b0) = raw.first() else {
            return Err(LiteralsSectionParseError::GetBitsError(
                crate::bit_io::GetBitsError::NotEnoughRemainingBits {
                    requested: 2,
                    remaining: 0,
                },
            ));
        };
        let ls_type = match b0 & 0x3 {
            0 => LiteralsSectionType::Raw,
            1 => LiteralsSectionType::RLE,
            2 => LiteralsSectionType::Compressed,
            _ => LiteralsSectionType::Treeless,
        };
        self.ls_type = ls_type;
        let size_format = (b0 >> 2) & 0x3;

        match self.ls_type {
            LiteralsSectionType::RLE | LiteralsSectionType::Raw => {
                self.compressed_size = None;
                match size_format {
                    0 | 2 => {
                        self.regenerated_size = u32::from(b0) >> 3;
                        Ok(1)
                    }
                    1 => {
                        if raw.len() < 2 {
                            return Err(LiteralsSectionParseError::NotEnoughBytes {
                                have: raw.len(),
                                need: 2,
                            });
                        }
                        self.regenerated_size = (u32::from(b0) >> 4) | (u32::from(raw[1]) << 4);
                        Ok(2)
                    }
                    _ => {
                        if raw.len() < 3 {
                            return Err(LiteralsSectionParseError::NotEnoughBytes {
                                have: raw.len(),
                                need: 3,
                            });
                        }
                        self.regenerated_size = (u32::from(b0) >> 4)
                            | (u32::from(raw[1]) << 4)
                            | (u32::from(raw[2]) << 12);
                        Ok(3)
                    }
                }
            }
            LiteralsSectionType::Compressed | LiteralsSectionType::Treeless => {
                self.num_streams = Some(if size_format == 0 { 1 } else { 4 });

                match size_format {
                    0 | 1 => {
                        if raw.len() < 3 {
                            return Err(LiteralsSectionParseError::NotEnoughBytes {
                                have: raw.len(),
                                need: 3,
                            });
                        }
                        let b1 = raw[1];
                        let b2 = raw[2];
                        self.regenerated_size =
                            (u32::from(b0) >> 4) | ((u32::from(b1) & 0x3f) << 4);
                        self.compressed_size = Some(u32::from(b1 >> 6) | (u32::from(b2) << 2));
                        Ok(3)
                    }
                    2 => {
                        if raw.len() < 4 {
                            return Err(LiteralsSectionParseError::NotEnoughBytes {
                                have: raw.len(),
                                need: 4,
                            });
                        }
                        let b1 = raw[1];
                        let b2 = raw[2];
                        let b3 = raw[3];
                        self.regenerated_size = (u32::from(b0) >> 4)
                            | (u32::from(b1) << 4)
                            | ((u32::from(b2) & 0x3) << 12);
                        self.compressed_size = Some((u32::from(b2) >> 2) | (u32::from(b3) << 6));
                        Ok(4)
                    }
                    _ => {
                        if raw.len() < 5 {
                            return Err(LiteralsSectionParseError::NotEnoughBytes {
                                have: raw.len(),
                                need: 5,
                            });
                        }
                        let b1 = raw[1];
                        let b2 = raw[2];
                        let b3 = raw[3];
                        let b4 = raw[4];
                        self.regenerated_size = (u32::from(b0) >> 4)
                            | (u32::from(b1) << 4)
                            | ((u32::from(b2) & 0x3F) << 12);
                        self.compressed_size = Some(
                            (u32::from(b2) >> 6) | (u32::from(b3) << 2) | (u32::from(b4) << 10),
                        );
                        Ok(5)
                    }
                }
            }
        }
    }
}
