//! Deleting points with about 1 KB of payload each, stored in Gridstore.

use std::hint::black_box;
use std::path::PathBuf;

use common::ambient;
use common::fs::clear_disk_cache;
use common::types::PointOffsetType;
use common::universal_io::MmapFile;
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::seq::index::sample;
use rand::{RngExt, SeedableRng};
use segment::data_types::vectors::only_default_vector;
use segment::entry::entry_point::{NonAppendableSegmentEntry, SegmentEntry};
use segment::payload_json;
use segment::payload_storage::PayloadStorage;
use segment::payload_storage::payload_storage_impl::PayloadStorageImpl;
use segment::segment_constructor::simple_segment_constructor::build_simple_segment;
use segment::types::{Distance, Payload};
use tempfile::Builder;

const POINT_COUNT: usize = 20_000;
/// Deletes per iteration of the cold case, at random points.
const COLD_DELETES: usize = 2_000;
const SEED: u64 = 42;

fn payload(rng: &mut SmallRng, id: usize) -> Payload {
    let text: String = (0..800)
        .map(|_| char::from(b'a' + rng.random_range(0..26)))
        .collect();
    payload_json! {
        "id": id,
        "text": text,
        "source": format!("source-{}", rng.random_range(0..1000)),
        "page": rng.random_range(0..500),
        "tags": vec!["red", "green", "blue"],
        "meta": payload_json! { "lang": "en", "score": rng.random::<f64>(), "draft": false },
    }
}

fn bench_delete_points(c: &mut Criterion) {
    let _scope = ambient::test_guard();
    let mut rng = SmallRng::seed_from_u64(SEED);
    let payloads: Vec<Payload> = (0..POINT_COUNT).map(|id| payload(&mut rng, id)).collect();
    let mut group = c.benchmark_group("delete-points");
    group.sample_size(10);

    // A new segment for each iteration, so the segment does not grow over the run.
    // Its pages are in the page cache. Deletes go in random order.
    let delete_order = sample(&mut rng, POINT_COUNT, POINT_COUNT).into_vec();
    group.bench_function("segment", |b| {
        b.iter_batched(
            || {
                let dir = Builder::new().prefix("delete-points").tempdir().unwrap();
                let mut segment = build_simple_segment(dir.path(), 4, Distance::Dot).unwrap();
                for (id, payload) in payloads.iter().enumerate() {
                    let point_id = (id as u64).into();
                    let vector = only_default_vector(&[1.0; 4]);
                    segment.upsert_point(1, point_id, vector).unwrap();
                    segment.set_full_payload(2, point_id, payload).unwrap();
                }
                (dir, segment)
            },
            |(dir, mut segment)| {
                for &id in &delete_order {
                    let deleted = segment.delete_point(3, (id as u64).into()).unwrap();
                    assert!(black_box(deleted));
                }
                (dir, segment)
            },
            BatchSize::PerIteration,
        )
    });

    // Payload storage alone, reopened with none of its files in the page cache, as after
    // a restart with payload on disk.
    let dir = Builder::new().prefix("delete-payloads").tempdir().unwrap();
    let open = || PayloadStorageImpl::<MmapFile>::open_or_create(dir.path().to_owned(), false);
    let mut storage = open().unwrap();
    for (id, payload) in payloads.iter().enumerate() {
        storage.overwrite(id as PointOffsetType, payload).unwrap();
    }
    storage.flusher()().unwrap();
    let files: Vec<PathBuf> = storage.files();
    drop(storage);

    let batches: Vec<Vec<usize>> = (0..16)
        .map(|_| sample(&mut rng, POINT_COUNT, COLD_DELETES).into_vec())
        .collect();
    let mut batches = batches.iter().cycle();
    group.bench_function("payload-storage-cold", |b| {
        b.iter_batched(
            || {
                let batch = batches.next().unwrap();
                // Every point of the batch has a payload when the deletes start
                let mut storage = open().unwrap();
                for &id in batch {
                    storage
                        .overwrite(id as PointOffsetType, &payloads[id])
                        .unwrap();
                }
                storage.flusher()().unwrap();
                drop(storage);
                for file in &files {
                    clear_disk_cache(file).unwrap();
                }
                (open().unwrap(), batch)
            },
            |(mut storage, batch)| {
                for &id in batch {
                    storage.clear(id as PointOffsetType).unwrap();
                }
                storage
            },
            BatchSize::PerIteration,
        )
    });

    group.finish();
}

criterion_group!(benches, bench_delete_points);
criterion_main!(benches);
