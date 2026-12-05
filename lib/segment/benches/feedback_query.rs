//! Full scan with a relevance feedback query, for a few sizes of the feedback list.

use std::borrow::Cow;
use std::sync::Arc;

use atomic_refcell::AtomicRefCell;
use common::ambient;
use criterion::{Criterion, criterion_group, criterion_main};
use ordered_float::OrderedFloat;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use segment::data_types::vectors::{DenseVector, QueryVector, VectorInternal};
use segment::fixtures::payload_context_fixture::create_id_tracker_fixture;
use segment::id_tracker::IdTrackerRead;
use segment::index::hnsw_index::point_scorer::BatchFilteredSearcher;
use segment::types::{Distance, Memory};
use segment::vector_storage::dense::dense_vector_storage::open_dense_vector_storage;
use segment::vector_storage::query::{FeedbackItem, NaiveFeedbackCoefficients, NaiveFeedbackQuery};
use segment::vector_storage::{DEFAULT_STOPPED, DenseVectorStorage, VectorStorageEnum};

const DIM: usize = 768;
const NUM_VECTORS: usize = 50_000;

fn random_vector(rng: &mut SmallRng) -> DenseVector {
    (0..DIM).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn feedback_query(rng: &mut SmallRng, feedback_len: usize) -> QueryVector {
    QueryVector::FeedbackNaive(NaiveFeedbackQuery {
        target: VectorInternal::from(random_vector(rng)),
        feedback: (0..feedback_len)
            .map(|_| FeedbackItem {
                vector: VectorInternal::from(random_vector(rng)),
                score: OrderedFloat(rng.random_range(0.0..1.0)),
            })
            .collect(),
        coefficients: NaiveFeedbackCoefficients {
            a: OrderedFloat(1.0),
            b: OrderedFloat(1.0),
            c: OrderedFloat(1.0),
        },
    })
}

fn bench_feedback_query(c: &mut Criterion) {
    let mut rng = SmallRng::seed_from_u64(42);
    let dir = tempfile::Builder::new()
        .prefix("feedback-query-bench")
        .tempdir()
        .unwrap();
    let mut storage =
        open_dense_vector_storage(dir.path(), DIM, Distance::Cosine, Memory::Cached).unwrap();
    let mut vectors = (0..NUM_VECTORS).map(|_| (Cow::Owned(random_vector(&mut rng)), false));
    let VectorStorageEnum::DenseMemmap(dense) = &mut storage else {
        panic!("unexpected dense vector storage variant");
    };
    dense.update_from(&mut vectors, &DEFAULT_STOPPED).unwrap();

    let id_tracker = Arc::new(AtomicRefCell::new(create_id_tracker_fixture(NUM_VECTORS)));
    let id_tracker = id_tracker.borrow();
    let _scope = ambient::test_guard();

    let mut group = c.benchmark_group("feedback-query");
    for feedback_len in [3, 5, 10] {
        let query = feedback_query(&mut rng, feedback_len);
        group.bench_function(format!("feedback-{feedback_len}"), |b| {
            b.iter(|| {
                BatchFilteredSearcher::new_for_test(
                    std::slice::from_ref(&query),
                    &storage,
                    id_tracker.deleted_point_bitslice(),
                    10,
                )
                .peek_top_all(&DEFAULT_STOPPED)
                .unwrap()
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_feedback_query);
criterion_main!(benches);
