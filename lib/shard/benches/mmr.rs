//! MMR reranking of `candidates_limit` candidates.

use std::collections::HashMap;
use std::hint::black_box;

use common::ambient;
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use ordered_float::OrderedFloat;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use segment::data_types::vectors::{VectorInternal, VectorStructInternal};
use segment::types::{Distance, ExtendedPointId, ScoredPoint};
use shard::query::MmrInternal;
use shard::query::mmr::mmr_from_points_with_vector;

const DIM: usize = 384;
const SEED: u64 = 42;

fn random_vector(rng: &mut SmallRng) -> Vec<f32> {
    (0..DIM).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn candidates(rng: &mut SmallRng, count: usize) -> Vec<ScoredPoint> {
    (0..count as u64)
        .map(|id| ScoredPoint {
            id: ExtendedPointId::NumId(id),
            version: 0,
            score: 0.0,
            payload: None,
            vector: Some(VectorStructInternal::Named(HashMap::from([(
                String::new(),
                VectorInternal::Dense(random_vector(rng)),
            )]))),
            shard_key: None,
            order_value: None,
            location: None,
        })
        .collect()
}

fn bench_mmr(c: &mut Criterion) {
    let _scope = ambient::test_guard();
    let mut group = c.benchmark_group("mmr");
    let mut rng = SmallRng::seed_from_u64(SEED);

    for (candidates_limit, limit) in [(100, 10), (100, 100), (1_000, 10), (500, 50), (1_000, 100)] {
        let points = candidates(&mut rng, candidates_limit);
        let query = random_vector(&mut rng);
        let mmr = MmrInternal {
            vector: VectorInternal::Dense(query),
            using: String::new(),
            lambda: OrderedFloat(0.5),
            candidates_limit,
        };
        let name = format!("candidates-{candidates_limit}/limit-{limit}");
        group.bench_function(name, |b| {
            b.iter_batched(
                || points.clone(),
                |points| {
                    let result = mmr_from_points_with_vector(
                        points,
                        mmr.clone(),
                        Distance::Cosine,
                        None,
                        limit,
                    )
                    .unwrap();
                    black_box(result)
                },
                BatchSize::LargeInput,
            )
        });
    }

    group.finish();
}

criterion_group!(benches, bench_mmr);
criterion_main!(benches);
