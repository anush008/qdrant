//! Build a payload field index over stored payloads, as `create_field_index`
//! and segment optimization do.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use atomic_refcell::AtomicRefCell;
use common::ambient;
use common::types::PointOffsetType;
use common::universal_io::MmapFile;
use criterion::{Criterion, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::{Rng, RngExt, SeedableRng};
use segment::fixtures::payload_context_fixture::create_id_tracker_fixture;
use segment::index::struct_payload_index::{IndexLoadMode, StorageType, StructPayloadIndex};
use segment::json_path::JsonPath;
use segment::payload_json;
use segment::payload_storage::PayloadStorage;
use segment::payload_storage::payload_storage_impl::PayloadStorageImpl;
use segment::types::{Payload, PayloadFieldSchema, PayloadSchemaType};
use tempfile::Builder;

const NUM_POINTS: usize = 200_000;
const SEED: u64 = 42;

const WORDS: [&str; 16] = [
    "vector", "search", "engine", "query", "filter", "payload", "index", "segment", "shard",
    "cluster", "storage", "memory", "disk", "fast", "light", "point",
];

fn text(rng: &mut impl Rng, len: usize) -> String {
    let mut text = String::with_capacity(len + 8);
    while text.len() < len {
        text.push_str(WORDS[rng.random_range(0..WORDS.len())]);
        text.push(' ');
    }
    text
}

/// About 700 bytes in 12 top-level keys, with a nested object and an array.
fn product(rng: &mut impl Rng, point: usize) -> Payload {
    let tags: Vec<_> = (0..4)
        .map(|_| format!("tag-{}", rng.random_range(0..100)))
        .collect();
    payload_json! {
        "sku": format!("SKU-{point:08}"),
        "title": text(rng, 40),
        "description": text(rng, 300),
        "brand": format!("brand-{}", rng.random_range(0..200)),
        "category": format!("category-{}", rng.random_range(0..50)),
        "price": rng.random_range(100..100_000),
        "rating": rng.random_range(0.0..5.0),
        "in_stock": rng.random_bool(0.8),
        "tags": tags,
        "attributes": {
            "color": format!("color-{}", rng.random_range(0..20)),
            "size": format!("size-{}", rng.random_range(0..8)),
            "material": format!("material-{}", rng.random_range(0..12)),
            "weight": rng.random_range(1..5_000),
        },
        "created_at": format!("2026-{:02}-{:02}T12:00:00Z", rng.random_range(1..13), rng.random_range(1..29)),
        "seller_id": rng.random_range(0..10_000),
    }
}

/// A 1.5 KB text chunk with a few metadata fields.
fn chunk(rng: &mut impl Rng, point: usize) -> Payload {
    payload_json! {
        "text": text(rng, 1500),
        "doc_id": format!("doc-{}", point / 20),
        "chunk_index": point % 20,
        "source": format!("source-{}", rng.random_range(0..100)),
        "page": rng.random_range(1..300),
        "title": text(rng, 60),
    }
}

fn payload_index(dir: &Path, payload: fn(&mut SmallRng, usize) -> Payload) -> StructPayloadIndex {
    let _scope = ambient::test_guard();
    let mut rng = SmallRng::seed_from_u64(SEED);
    let mut storage =
        PayloadStorageImpl::<MmapFile>::open_or_create(dir.join("payload"), false).unwrap();
    for point in 0..NUM_POINTS {
        storage
            .overwrite(point as PointOffsetType, &payload(&mut rng, point))
            .unwrap();
    }
    storage.flusher()().unwrap();

    StructPayloadIndex::open(
        Arc::new(AtomicRefCell::new(storage.into())),
        Arc::new(AtomicRefCell::new(create_id_tracker_fixture(NUM_POINTS))),
        HashMap::new(),
        &dir.join("index"),
        StorageType::NonAppendable,
        IndexLoadMode::CreateIfMissing,
    )
    .unwrap()
}

fn bench_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("payload-index-build");
    group.sample_size(10);

    let mut bench_shape = |shape: &str,
                           payload: fn(&mut SmallRng, usize) -> Payload,
                           fields: [(&str, PayloadSchemaType); 2]| {
        let dir = Builder::new()
            .prefix("payload-index-build")
            .tempdir()
            .unwrap();
        let index = payload_index(dir.path(), payload);
        let _scope = ambient::test_guard();
        for (field, schema) in fields {
            let key = JsonPath::new(field);
            let schema = PayloadFieldSchema::FieldType(schema);
            group.bench_function(format!("{shape}/{field}"), |b| {
                b.iter(|| index.build_field_indexes(&key, &schema).unwrap())
            });
        }
    };

    bench_shape(
        "product",
        product,
        [
            ("category", PayloadSchemaType::Keyword),
            ("price", PayloadSchemaType::Integer),
        ],
    );
    bench_shape(
        "chunk",
        chunk,
        [
            ("source", PayloadSchemaType::Keyword),
            ("page", PayloadSchemaType::Integer),
        ],
    );

    group.finish();
}

criterion_group!(benches, bench_build);
criterion_main!(benches);
