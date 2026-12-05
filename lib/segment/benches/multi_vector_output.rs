//! Multivector output conversion, done for every point returned with `with_vector`.

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use segment::data_types::vectors::MultiDenseVectorInternal;

const DIM: usize = 128;
const SEED: u64 = 42;

fn bench_multi_vector_output(c: &mut Criterion) {
    let mut group = c.benchmark_group("multi-vector-output");
    let mut rng = SmallRng::seed_from_u64(SEED);

    // ColBERT-style documents: one 128-dim vector per token.
    for tokens in [32, 256, 1024] {
        let flattened: Vec<f32> = (0..tokens * DIM).map(|_| rng.random()).collect();
        let vector = MultiDenseVectorInternal::new(flattened, DIM);
        group.bench_function(format!("{tokens}x{DIM}"), |b| {
            b.iter_batched(
                || vector.clone(),
                |vector| black_box(vector.into_multi_vectors()),
                BatchSize::SmallInput,
            )
        });
    }

    group.finish();
}

criterion_group!(benches, bench_multi_vector_output);
criterion_main!(benches);
