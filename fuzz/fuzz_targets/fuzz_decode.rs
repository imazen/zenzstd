#![no_main]

use libfuzzer_sys::fuzz_target;
use std::io::Read;
use zenzstd::{ChecksumPolicy, Decompressor, Unstoppable, stream};

// Feed arbitrary bytes to the decoder. It MUST NOT panic on any input.
// Errors are fine, panics are bugs.
fuzz_target!(|data: &[u8]| {
    const CAP: usize = 1024 * 1024; // 1 MiB cap

    // Path 1: Decompressor direct slice-to-slice (checksum verified)
    {
        let mut decoder = Decompressor::new().with_max_output_size(Some(CAP));
        let mut output = vec![0u8; CAP];
        let _ = decoder.decompress(data, &mut output, Unstoppable);
    }

    // Path 2: Decompressor to Vec (checksum ignored, explores deeper block paths)
    {
        let mut decoder = Decompressor::new()
            .with_max_output_size(Some(CAP))
            .with_checksum_policy(ChecksumPolicy::Ignore);
        let _ = decoder.decompress_to_vec(data, Unstoppable);
    }

    // Path 3: Streaming std::io::Read decoder (read_to_end)
    {
        if let Ok(mut sdec) = stream::Decoder::new(data) {
            sdec.set_max_output_size(Some(CAP));
            let mut output = Vec::new();
            let _ = sdec.read_to_end(&mut output);
        }
    }

    // Path 4: Streaming std::io::Read decoder (small incremental chunks)
    {
        if let Ok(mut sdec) = stream::Decoder::new(data) {
            sdec.set_max_output_size(Some(CAP));
            let mut chunk = [0u8; 256];
            while let Ok(n) = sdec.read(&mut chunk) {
                if n == 0 {
                    break;
                }
            }
        }
    }
});
