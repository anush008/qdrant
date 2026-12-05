//! Retrieve a page of points with a payload field list, as scroll and retrieve do
//! with `with_payload: ["field", ...]`.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use common::ambient;
use common::types::DeferredBehavior;
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use segment::data_types::vectors::only_default_vector;
use segment::entry::entry_point::{ReadSegmentEntry as _, SegmentEntry as _};
use segment::json_path::JsonPath;
use segment::payload_json;
use segment::segment::Segment;
use segment::segment_constructor::simple_segment_constructor::build_simple_segment;
use segment::types::{
    Distance, Payload, PointIdType, WithPayload, WithPayloadInterface, WithVector,
};
use tempfile::Builder;

const NUM_POINTS: usize = 20_000;
const PAGE_SIZE: usize = 1_000;
const OP_NUM: u64 = 1;

fn words(rng: &mut SmallRng, count: usize) -> String {
    (0..count)
        .map(|_| format!("word{}", rng.random_range(0..5_000)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Product catalog entry of about 1 KB in 20 top-level keys.
fn product(rng: &mut SmallRng, id: usize) -> Payload {
    payload_json! {
        "sku": format!("SKU-{id:08}"),
        "title": words(rng, 8),
        "description": words(rng, 60),
        "brand": format!("brand_{}", rng.random_range(0..200)),
        "category": format!("category_{}", rng.random_range(0..50)),
        "price": rng.random_range(1.0..1000.0),
        "currency": "USD",
        "rating": rng.random_range(1.0..5.0),
        "reviews": rng.random_range(0..10_000),
        "in_stock": rng.random_bool(0.8),
        "tags": (0..5).map(|_| format!("tag_{}", rng.random_range(0..500))).collect::<Vec<_>>(),
        "color": format!("color_{}", rng.random_range(0..20)),
        "size": format!("size_{}", rng.random_range(0..8)),
        "weight_kg": rng.random_range(0.1..30.0),
        "created_at": "2024-03-01T12:00:00Z",
        "updated_at": "2025-06-15T08:30:00Z",
        "url": format!("https://shop.example.com/products/{id}"),
        "image": format!("https://cdn.example.com/images/{id}.jpg"),
        "seller": {
            "id": rng.random_range(0..1_000),
            "name": words(rng, 2),
            "rating": rng.random_range(1.0..5.0),
        },
        "attributes": {
            "material": format!("material_{}", rng.random_range(0..30)),
            "origin": format!("country_{}", rng.random_range(0..60)),
        },
    }
}

/// Text chunk of a document store, about 1.5 KB of text and its metadata.
fn chunk(rng: &mut SmallRng, id: usize) -> Payload {
    payload_json! {
        "text": words(rng, 160),
        "doc_id": format!("doc-{}", id / 20),
        "title": words(rng, 6),
        "url": format!("https://docs.example.com/{}", id / 20),
        "page": rng.random_range(1..200),
        "chunk_index": id % 20,
        "created_at": "2025-01-10T09:00:00Z",
    }
}

fn build_segment(path: &Path, payload: fn(&mut SmallRng, usize) -> Payload) -> Segment {
    let _scope = ambient::test_guard();
    let mut rng = SmallRng::seed_from_u64(42);
    let mut segment = build_simple_segment(path, 1, Distance::Dot).unwrap();
    for id in 0..NUM_POINTS {
        let point_id = PointIdType::from(id as u64);
        segment
            .upsert_point(OP_NUM, point_id, only_default_vector(&[0.0]))
            .unwrap();
        segment
            .set_full_payload(OP_NUM, point_id, &payload(&mut rng, id))
            .unwrap();
    }
    segment
}

/// Bench a page retrieve for each list of fields, where no field means the whole payload.
fn bench_shape(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    payload: fn(&mut SmallRng, usize) -> Payload,
    field_lists: &[&[&str]],
) {
    let dir = Builder::new().prefix("retrieve-payload").tempdir().unwrap();
    let segment = build_segment(dir.path(), payload);
    let page: Vec<_> = (0..PAGE_SIZE as u64).map(PointIdType::from).collect();
    let is_stopped = AtomicBool::new(false);

    for fields in field_lists {
        let (label, with_payload) = if fields.is_empty() {
            ("all".to_string(), WithPayload::from(true))
        } else {
            let paths = fields.iter().map(|field| JsonPath::new(field)).collect();
            (
                fields.join("+"),
                WithPayload::from(WithPayloadInterface::Fields(paths)),
            )
        };
        group.bench_function(format!("{name}/{label}"), |b| {
            b.iter(|| {
                segment
                    .retrieve(
                        &page,
                        &with_payload,
                        &WithVector::Bool(false),
                        &is_stopped,
                        DeferredBehavior::VisibleOnly,
                    )
                    .unwrap()
            })
        });
    }
}

fn bench_retrieve(c: &mut Criterion) {
    let _scope = ambient::test_guard();
    let mut group = c.benchmark_group("retrieve-payload-fields");
    bench_shape(
        &mut group,
        "product",
        product,
        &[&["price"], &["title", "price", "category"], &[]],
    );
    // Selecting the large `text` field parses about as much as the whole payload
    bench_shape(
        &mut group,
        "chunk",
        chunk,
        &[&["doc_id", "page"], &["text"], &[]],
    );
    group.finish();
}

criterion_group!(benches, bench_retrieve);
criterion_main!(benches);
