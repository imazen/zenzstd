use criterion::{Criterion, criterion_group, criterion_main};
use zenzstd::{Decompressor, Unstoppable};

fn criterion_benchmark(c: &mut Criterion) {
    let mut fr = Decompressor::new();
    let target_slice = &mut vec![0u8; 1024 * 1024 * 200];
    let src = include_bytes!("../decodecorpus_files/z000033.zst");

    c.bench_function("decode_all_slice", |b| {
        b.iter(|| {
            fr.decompress(src, target_slice, Unstoppable).unwrap();
        })
    });
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
