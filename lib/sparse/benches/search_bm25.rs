//! Sparse search over a BM25-like corpus: documents of 40 distinct terms, with term
//! frequencies that follow Zipf's law over a vocabulary of 100k terms, and queries of 2 to
//! 6 terms. The 100 most frequent terms stand for stopwords, so neither documents nor
//! queries contain them.

use std::borrow::Cow;
use std::sync::atomic::AtomicBool;

use common::ambient;
use common::types::PointOffsetType;
use common::universal_io::{MmapFile, MmapFs};
use criterion::{Criterion, criterion_group, criterion_main};
use rand::rngs::SmallRng;
use rand::{Rng, RngExt, SeedableRng};
use sparse::SearchScratchPool;
use sparse::common::sparse_vector::RemappedSparseVector;
use sparse::index::inverted_index::InvertedIndex;
use sparse::index::inverted_index::inverted_index_compressed_immutable_ram::InvertedIndexCompressedImmutableRam;
use sparse::index::inverted_index::inverted_index_compressed_mmap::InvertedIndexCompressedMmap;
use sparse::index::inverted_index::inverted_index_ram::InvertedIndexRam;
use sparse::index::inverted_index::inverted_index_ram_builder::InvertedIndexBuilder;
use sparse::index::search_context::SearchContext;

const NUM_DOCS: usize = 1_000_000;
const VOCABULARY: usize = 100_000;
const TERMS_PER_DOC: usize = 40;
const STOPWORDS: usize = 100;
const NUM_QUERIES: usize = 1024;

/// Cumulative Zipf (s = 1) distribution over the vocabulary ranks.
fn zipf_cdf() -> Vec<f64> {
    let mut sum = 0.0;
    let mut cdf: Vec<f64> = (1..=VOCABULARY)
        .map(|rank| {
            sum += 1.0 / rank as f64;
            sum
        })
        .collect();
    cdf.iter_mut().for_each(|p| *p /= sum);
    cdf
}

fn sample_terms(rng: &mut impl Rng, cdf: &[f64], count: usize, min_rank: usize) -> Vec<u32> {
    let mut terms = Vec::with_capacity(count);
    while terms.len() < count {
        let sample = rng.random::<f64>();
        let rank = cdf.partition_point(|&p| p < sample);
        if rank >= min_rank && rank < VOCABULARY && !terms.contains(&(rank as u32)) {
            terms.push(rank as u32);
        }
    }
    terms.sort_unstable();
    terms
}

fn build_index(rng: &mut impl Rng, cdf: &[f64]) -> InvertedIndexRam {
    InvertedIndexBuilder::build_from_iterator((0..NUM_DOCS).map(|doc| {
        let indices = sample_terms(rng, cdf, TERMS_PER_DOC, STOPWORDS);
        // BM25 term frequency part, for a term frequency of 1 to 3
        let values = indices
            .iter()
            .map(|_| {
                let tf = rng.random_range(1..=3) as f32;
                tf * 2.2 / (tf + 1.2)
            })
            .collect();
        (
            doc as PointOffsetType,
            RemappedSparseVector { indices, values },
        )
    }))
}

fn queries(rng: &mut impl Rng, cdf: &[f64]) -> Vec<RemappedSparseVector> {
    (0..NUM_QUERIES)
        .map(|_| {
            let num_terms = rng.random_range(2..=6);
            let indices = sample_terms(rng, cdf, num_terms, STOPWORDS);
            // Rarer terms have a higher IDF
            let values = indices
                .iter()
                .map(|&rank| (rank as f32 + 1.0).ln())
                .collect();
            RemappedSparseVector { indices, values }
        })
        .collect()
}

fn bench_index(
    c: &mut Criterion,
    name: &str,
    index: &impl InvertedIndex,
    queries: &[RemappedSparseVector],
) {
    let pool = SearchScratchPool::new();
    let stopped = AtomicBool::new(false);
    let _scope = ambient::test_guard();

    let mut group = c.benchmark_group(format!("search-bm25/{name}"));
    for top in [10, 100, 1000] {
        let mut queries = queries.iter().cycle();
        group.bench_function(format!("top-{top}"), |b| {
            b.iter_batched(
                || queries.next().unwrap().clone(),
                |query| {
                    let mut scratch = pool.get();
                    SearchContext::new(query, top, index, &mut scratch, &stopped, 1)
                        .unwrap()
                        .search(&|_| true)
                },
                criterion::BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_search(c: &mut Criterion) {
    let mut rng = SmallRng::seed_from_u64(42);
    let cdf = zipf_cdf();
    let index = build_index(&mut rng, &cdf);
    let queries = queries(&mut rng, &cdf);

    bench_index(c, "ram", &index, &queries);

    let dir = tempfile::Builder::new()
        .prefix("search-bm25")
        .tempdir()
        .unwrap();
    InvertedIndexCompressedMmap::<f32, MmapFile>::from_ram_index(
        &MmapFs,
        Cow::Borrowed(&index),
        dir.path(),
    )
    .unwrap();
    drop(index);
    let compressed =
        InvertedIndexCompressedImmutableRam::<f32>::open_ro(&MmapFs, dir.path()).unwrap();
    bench_index(c, "ram_c32", &compressed, &queries);
}

criterion_group!(benches, bench_search);
criterion_main!(benches);
