//! Deterministic substitutes for noisy 16-bit image and near-repeat witnesses.

const SAMPLES: usize = 1024 * 1024 / 2;

struct Noise(u32);

impl Noise {
    fn sample(&mut self) -> u16 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 16) as u16
    }
}

pub fn large_inputs() -> [(&'static str, Vec<u8>); 5] {
    [
        ("raw-fallback", raw_fallback()),
        ("near-repeats-far", noisy_strips(4, 46_080, 3, 8192)),
        ("near-repeats-local", noisy_strips(7, 2048, 4, 4096)),
        ("image-paired-rows", image_plane(true)),
        ("image-repeated-samples", image_plane(false)),
    ]
}

fn raw_fallback() -> Vec<u8> {
    const BLOCK: usize = 128 * 1024;
    const DISTANCE: usize = 48;
    const MATCH_LEN: usize = 6;
    let mut noise = Noise(0);
    let mut data: Vec<_> = (0..8 * BLOCK)
        .map(|_| (noise.sample() >> 8) as u8)
        .collect();

    // The fifth block finds a short match but emits as Raw. The sixth can
    // compress and finds the same distance near its start.
    let raw_match = 4 * BLOCK + 256;
    let next_block = 5 * BLOCK;
    for dst in [raw_match, next_block + 1, next_block + 24, next_block + 49] {
        let src = dst - DISTANCE;
        data.copy_within(src..src + MATCH_LEN, dst);
    }
    for (i, byte) in data
        .iter_mut()
        .enumerate()
        .take(6 * BLOCK)
        .skip(next_block + 64)
    {
        *byte = b'a' + (i % 19) as u8;
    }
    data
}

// High-entropy strips force Raw fallback even when the parser finds matches.
// Short runs copied at a fixed distance give the next block a chance to
// reuse a repeat offset from a match that the encoder discarded.
fn noisy_strips(seed: u32, distance: usize, run: usize, strip: usize) -> Vec<u8> {
    let mut noise = Noise(seed);
    let mut data = Vec::with_capacity(SAMPLES * 2);
    let mut copied = 0;
    for i in 0..SAMPLES {
        let sample = noise.sample();
        if copied == 0 && i >= distance && sample & 127 == 0 {
            copied = run;
        }
        let word = if copied > 0 {
            copied -= 1;
            previous_sample(&data, i - distance)
        } else if (i / strip) % 3 == 1 {
            sample
        } else {
            ((i as u16) % 768)
                .wrapping_mul(83)
                .wrapping_add((i / 768) as u16 * 71)
                .wrapping_add(sample >> 2)
        };
        data.extend_from_slice(&word.to_le_bytes());
    }
    data
}

// Gradient and noise give the high-level parsers several plausible matches
// in a row. Use paired rows in one case and sparse exact samples in the other.
fn image_plane(paired_rows: bool) -> Vec<u8> {
    let mut noise = Noise(3);
    let mut data = Vec::with_capacity(SAMPLES * 2);
    for i in 0..SAMPLES {
        let sample = noise.sample();
        let x = (i % 768) as u16;
        let y = (i / 768) as u16;
        let word = if paired_rows {
            (x * 83)
                .wrapping_add((y / 2) * 71)
                .wrapping_add(sample & 1023)
        } else if i > 768 && sample & 31 == 0 {
            previous_sample(&data, i - 768)
        } else {
            (x * 83).wrapping_add(y * 71).wrapping_add(sample >> 3)
        };
        data.extend_from_slice(&word.to_le_bytes());
    }
    data
}

fn previous_sample(data: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([data[i * 2], data[i * 2 + 1]])
}
