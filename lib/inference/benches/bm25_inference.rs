//! Local BM25 inference of a batch of documents, as an upsert with `qdrant/bm25` vectors runs it.

use std::time::Duration;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use inference::{
    InferenceClient, InferenceClientConfig, InferenceDataType, InferenceInput, InferenceType,
    RequestParams, UnknownLanguage,
};
use rand::rngs::SmallRng;
use rand::seq::IndexedRandom;
use rand::{RngExt, SeedableRng};
use serde_json::Value;

const BATCH_SIZE: usize = 1_000;

/// English words, stopwords included, for the stemmer and the stopword filter to work on.
const WORDS: &str = "the a of and to in is for with on running quickly search engines vectors \
    database storage indexed queries documents products shipping cotton wireless headphones \
    battery lasting comfort kitchen stainless steel organic coffee beans roasted children \
    playing gardens mountains travelling photography cameras lenses";

fn text(rng: &mut SmallRng, words: usize) -> String {
    let vocabulary: Vec<_> = WORDS.split_whitespace().collect();
    let mut text = (0..words)
        .map(|_| *vocabulary.choose(rng).unwrap())
        .collect::<Vec<_>>()
        .join(" ");
    text.push_str(&format!(" {}", rng.random_range(0..10_000)));
    text
}

fn bm25_inputs(rng: &mut SmallRng, words: usize) -> Vec<InferenceInput> {
    (0..BATCH_SIZE)
        .map(|_| InferenceInput {
            data: Value::String(text(rng, words)),
            data_type: InferenceDataType::Text,
            model: "qdrant/bm25".to_string(),
            options: None,
        })
        .collect()
}

fn bench_bm25_inference(c: &mut Criterion) {
    let mut rng = SmallRng::seed_from_u64(42);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let client = InferenceClient::new(InferenceClientConfig {
        address: None,
        timeout: Duration::from_secs(10),
        token: None,
        user_agent: None,
        unknown_bm25_language: UnknownLanguage::Legacy,
    })
    .unwrap();

    let mut group = c.benchmark_group("bm25-inference");
    for (name, words) in [("title", 8), ("description", 40), ("passage", 150)] {
        let inputs = bm25_inputs(&mut rng, words);
        group.bench_function(format!("{name}/batch-{BATCH_SIZE}"), |b| {
            b.iter_batched(
                || inputs.clone(),
                |inputs| {
                    runtime
                        .block_on(client.infer(
                            inputs,
                            InferenceType::Update,
                            RequestParams::default(),
                        ))
                        .unwrap()
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

criterion_group!(benches, bench_bm25_inference);
criterion_main!(benches);
