//! Unfiltered facet counts of a keyword index (`FacetPlan::FullCounts`).

use std::hint::black_box;
use std::path::Path;

use common::ambient;
use common::bitvec::BitVec;
use common::types::PointOffsetType;
use criterion::{Criterion, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use segment::index::field_index::map_index::MapIndex;
use segment::index::field_index::{FacetIndex, FieldIndexBuilderTrait};
use segment::types::Memory;
use serde_json::Value;
use tempfile::Builder;

const NUM_POINTS: usize = 1_000_000;
const SEED: u64 = 42;

/// Every point gets `values_per_point` distinct values out of `cardinality`.
fn build_index(
    path: &Path,
    memory: Memory,
    cardinality: usize,
    values_per_point: usize,
) -> MapIndex<str> {
    let mut rng = SmallRng::seed_from_u64(SEED);
    let deleted = BitVec::repeat(false, NUM_POINTS);
    let mut builder = MapIndex::<str>::builder_immutable(path, memory, &deleted, false);
    builder.init().unwrap();
    for point in 0..NUM_POINTS {
        let first = rng.random_range(0..cardinality);
        let values: Vec<Value> = (0..values_per_point)
            .map(|offset| Value::String(format!("value_{}", (first + offset) % cardinality)))
            .collect();
        let values: Vec<&Value> = values.iter().collect();
        builder
            .add_point(point as PointOffsetType, &values)
            .unwrap();
    }
    builder.finalize().unwrap()
}

fn total_count(index: &MapIndex<str>) -> usize {
    let mut total = 0;
    index
        .for_each_count_per_value(None, |hit| {
            total += hit.count;
            Ok(())
        })
        .unwrap();
    total
}

fn bench_facet_counts(c: &mut Criterion) {
    let _scope = ambient::test_guard();
    let mut group = c.benchmark_group("map-index-facet-counts");

    for (memory_name, memory) in [("on-disk", Memory::Cached), ("in-ram", Memory::Pinned)] {
        for (cardinality, values_per_point) in [(50, 1), (1_000, 3)] {
            let dir = Builder::new().prefix("facet-counts").tempdir().unwrap();
            let index = build_index(dir.path(), memory, cardinality, values_per_point);
            assert_eq!(total_count(&index), NUM_POINTS * values_per_point);

            let name = format!("{memory_name}/{cardinality}-values-x{values_per_point}");
            group.bench_function(name, |b| b.iter(|| black_box(total_count(&index))));
        }
    }

    group.finish();
}

criterion_group!(benches, bench_facet_counts);
criterion_main!(benches);
