//! `Match::Text` and `Match::TextAny` filters on an immutable full-text index, in RAM and on disk.

use std::path::Path;

use common::ambient;
use common::bitvec::BitVec;
use common::types::PointOffsetType;
use criterion::{Criterion, criterion_group, criterion_main};
use rand::SeedableRng;
use rand::distr::Distribution;
use rand::rngs::SmallRng;
use rand_distr::Zipf;
use segment::data_types::index::{TextIndexParams, TokenizerType};
use segment::index::field_index::full_text_index::FullTextIndex;
use segment::index::field_index::{FieldIndexBuilderTrait, PayloadFieldIndexRead};
use segment::json_path::JsonPath;
use segment::types::{FieldCondition, Match, MatchTextAny, Memory};
use serde_json::Value;
use tempfile::Builder;

const NUM_POINTS: usize = 1_000_000;
const WORDS_PER_DOCUMENT: usize = 12;
const VOCABULARY: usize = 5_000;
const SEED: u64 = 42;

/// Words follow a Zipf distribution: `w10` is in about 12% of the documents, `w100` in about 1.3%.
fn build_index(path: &Path, memory: Memory, phrase_matching: bool) -> FullTextIndex {
    let mut rng = SmallRng::seed_from_u64(SEED);
    let zipf = Zipf::new(VOCABULARY as f64, 1.0).unwrap();
    let config = TextIndexParams {
        tokenizer: TokenizerType::Whitespace,
        phrase_matching: Some(phrase_matching),
        ..TextIndexParams::default()
    };
    let deleted = BitVec::repeat(false, NUM_POINTS);
    let mut builder = FullTextIndex::builder_mmap(path.to_owned(), config, memory, &deleted, false);
    builder.init().unwrap();
    for point in 0..NUM_POINTS {
        let words: Vec<String> = (0..WORDS_PER_DOCUMENT)
            .map(|_| format!("w{}", zipf.sample(&mut rng) as usize))
            .collect();
        let text = Value::String(words.join(" "));
        builder
            .add_point(point as PointOffsetType, &[&text])
            .unwrap();
    }
    builder.finalize().unwrap()
}

fn count_points(index: &FullTextIndex, condition: &FieldCondition) -> usize {
    index.filter(condition).unwrap().unwrap().count()
}

fn bench_full_text_filter(c: &mut Criterion) {
    let _scope = ambient::test_guard();
    let mut group = c.benchmark_group("full-text-filter");
    let key = JsonPath::new("text");

    let text = FieldCondition::new_match(key.clone(), Match::new_text("w10 w20"));
    let text_any = FieldCondition::new_match(
        key.clone(),
        Match::TextAny(MatchTextAny {
            text_any: "w100 w200 w300".into(),
        }),
    );

    for (memory_name, memory) in [("in-ram", Memory::Pinned), ("on-disk", Memory::Cached)] {
        for (postings_name, phrase_matching) in [("ids", false), ("positions", true)] {
            let dir = Builder::new().prefix("full-text-filter").tempdir().unwrap();
            let index = build_index(dir.path(), memory, phrase_matching);
            let name = format!("{memory_name}/{postings_name}");
            group.bench_function(format!("{name}/text"), |b| {
                b.iter(|| count_points(&index, &text))
            });
            group.bench_function(format!("{name}/text-any"), |b| {
                b.iter(|| count_points(&index, &text_any))
            });
        }
    }

    group.finish();
}

criterion_group!(benches, bench_full_text_filter);
criterion_main!(benches);
