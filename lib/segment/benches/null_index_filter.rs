//! Iterate the points of an `is_empty` or `is_null` condition on a null index,
//! as a filtered query does with its primary condition.

use common::ambient;
use common::types::PointOffsetType;
use criterion::{Criterion, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use segment::index::field_index::null_index::MutableNullIndex;
use segment::index::field_index::{FieldIndexBuilderTrait, PayloadFieldIndexRead};
use segment::json_path::JsonPath;
use segment::types::FieldCondition;
use serde_json::Value;
use tempfile::{Builder, TempDir};

const NUM_POINTS: usize = 1_000_000;
const SEED: u64 = 42;

enum Field {
    Missing,
    Null,
    Value,
}

/// `field` decides, for each point in order, whether it has a value, a null, or no value.
fn build(path: &std::path::Path, mut field: impl FnMut(usize) -> Field) -> MutableNullIndex {
    let mut builder = MutableNullIndex::builder(path, NUM_POINTS).unwrap();
    builder.init().unwrap();
    let value = Value::String("value".to_string());
    for point in 0..NUM_POINTS {
        let payload: Vec<&Value> = match field(point) {
            Field::Missing => vec![],
            Field::Null => vec![&Value::Null],
            Field::Value => vec![&value],
        };
        builder
            .add_point(point as PointOffsetType, &payload)
            .unwrap();
    }
    builder.finalize().unwrap()
}

/// A `missing` share of the points, at random, has no value, and a `null` share has a null.
fn random(missing: f64, null: f64) -> impl FnMut(usize) -> Field {
    let mut rng = SmallRng::seed_from_u64(SEED);
    move |_| {
        let draw: f64 = rng.random();
        if draw < missing {
            Field::Missing
        } else if draw < missing + null {
            Field::Null
        } else {
            Field::Value
        }
    }
}

fn bench_filter(c: &mut Criterion) {
    let _scope = ambient::test_guard();
    let mut group = c.benchmark_group("null-index-filter");
    let key = JsonPath::new("key");
    let is_empty = FieldCondition::new_is_empty(key.clone(), true);
    let is_not_null = FieldCondition::new_is_null(key, false);

    // The temporary directories live as long as their index
    let mut cases: Vec<(String, &FieldCondition, TempDir, MutableNullIndex)> = Vec::new();
    for missing in [0.001, 0.01, 0.1, 0.5] {
        let dir = Builder::new()
            .prefix("null-index-filter")
            .tempdir()
            .unwrap();
        let index = build(dir.path(), random(missing, 0.0));
        cases.push((
            format!("is-empty/missing-{}%", missing * 100.0),
            &is_empty,
            dir,
            index,
        ));
    }
    // A field added later: the older half of the points has no value
    let dir = Builder::new()
        .prefix("null-index-filter")
        .tempdir()
        .unwrap();
    let index = build(dir.path(), |point| {
        if point < NUM_POINTS / 2 {
            Field::Missing
        } else {
            Field::Value
        }
    });
    cases.push((
        "is-empty/missing-first-50%".to_string(),
        &is_empty,
        dir,
        index,
    ));
    for null in [0.0, 0.01, 0.5] {
        let dir = Builder::new()
            .prefix("null-index-filter")
            .tempdir()
            .unwrap();
        let index = build(dir.path(), random(0.0, null));
        cases.push((
            format!("is-not-null/null-{}%", null * 100.0),
            &is_not_null,
            dir,
            index,
        ));
    }

    for (name, condition, _dir, index) in &cases {
        group.bench_function(name, |b| {
            b.iter(|| index.filter(condition).unwrap().unwrap().count())
        });
    }

    group.finish();
}

criterion_group!(benches, bench_filter);
criterion_main!(benches);
