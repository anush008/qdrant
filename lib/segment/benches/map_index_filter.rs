//! `Match::Any` and `Match::Except` filters on a keyword index.

use std::path::Path;

use common::ambient;
use common::bitvec::BitVec;
use common::types::PointOffsetType;
use criterion::{Criterion, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use segment::index::field_index::map_index::MapIndex;
use segment::index::field_index::{FieldIndexBuilderTrait, PayloadFieldIndexRead};
use segment::json_path::JsonPath;
use segment::types::{AnyVariants, FieldCondition, Match, Memory};
use serde_json::Value;
use tempfile::Builder;

const NUM_POINTS: usize = 1_000_000;
const SEED: u64 = 42;

/// Every point gets `values_per_point` distinct values out of `cardinality`.
fn add_points(
    builder: &mut impl FieldIndexBuilderTrait,
    cardinality: usize,
    values_per_point: usize,
) {
    let mut rng = SmallRng::seed_from_u64(SEED);
    builder.init().unwrap();
    for point in 0..NUM_POINTS {
        let first = rng.random_range(0..cardinality);
        let values: Vec<Value> = (0..values_per_point)
            .map(|offset| Value::String(value_name((first + offset) % cardinality)))
            .collect();
        let values: Vec<&Value> = values.iter().collect();
        builder
            .add_point(point as PointOffsetType, &values)
            .unwrap();
    }
}

fn value_name(value: usize) -> String {
    format!("value_{value}")
}

fn build_immutable(path: &Path, cardinality: usize, values_per_point: usize) -> MapIndex<str> {
    let deleted = BitVec::repeat(false, NUM_POINTS);
    let mut builder = MapIndex::<str>::builder_immutable(path, Memory::Pinned, &deleted, false);
    add_points(&mut builder, cardinality, values_per_point);
    builder.finalize().unwrap()
}

fn build_mutable(path: &Path, cardinality: usize, values_per_point: usize) -> MapIndex<str> {
    let mut builder = MapIndex::<str>::builder_mutable(path.to_owned(), false);
    add_points(&mut builder, cardinality, values_per_point);
    builder.finalize().unwrap()
}

fn keywords(values: impl Iterator<Item = usize>) -> AnyVariants {
    AnyVariants::Strings(values.map(value_name).collect())
}

fn count_points(index: &MapIndex<str>, condition: &FieldCondition) -> usize {
    index.filter(condition).unwrap().unwrap().count()
}

fn bench_filter(c: &mut Criterion) {
    let _scope = ambient::test_guard();
    let mut group = c.benchmark_group("map-index-filter");
    let key = JsonPath::new("key");

    type Build = fn(&Path, usize, usize) -> MapIndex<str>;
    let builds: [(&str, Build); 2] = [("immutable", build_immutable), ("mutable", build_mutable)];
    for (index_name, build) in builds {
        // 50 values, one per point: `any` of 5 matches 10% of the points, and
        // `except` of 1 matches 98%.
        let dir = Builder::new().prefix("map-index-filter").tempdir().unwrap();
        let index = build(dir.path(), 50, 1);
        let any = FieldCondition::new_match(key.clone(), Match::new_any(keywords(0..5)));
        let except = FieldCondition::new_match(key.clone(), Match::new_except(keywords(0..1)));
        group.bench_function(format!("{index_name}/50-values-x1/any-5"), |b| {
            b.iter(|| count_points(&index, &any))
        });
        group.bench_function(format!("{index_name}/50-values-x1/except-1"), |b| {
            b.iter(|| count_points(&index, &except))
        });
        drop(index);

        // 1,000 values, three per point: `any` of 50 matches about 5% of the
        // points, and finds most of them under more than one value.
        let dir = Builder::new().prefix("map-index-filter").tempdir().unwrap();
        let index = build(dir.path(), 1_000, 3);
        let any = FieldCondition::new_match(key.clone(), Match::new_any(keywords(0..50)));
        group.bench_function(format!("{index_name}/1000-values-x3/any-50"), |b| {
            b.iter(|| count_points(&index, &any))
        });
    }

    group.finish();
}

criterion_group!(benches, bench_filter);
criterion_main!(benches);
