use std::hash::Hash;

use common::ambient::hw;
use common::types::ScoreType;
use itertools::Itertools;
use ordered_float::OrderedFloat;
use serde::Serialize;
use smallvec::SmallVec;

use super::{Query, TransformInto};
use crate::common::operation_error::OperationResult;

#[derive(Clone, Debug, Serialize, Hash, PartialEq)]
pub struct FeedbackItem<T> {
    pub vector: T,
    pub score: OrderedFloat<ScoreType>,
}

impl<T> FeedbackItem<T> {
    pub fn transform<U>(
        self,
        f: &dyn Fn(T) -> OperationResult<U>,
    ) -> OperationResult<FeedbackItem<U>> {
        Ok(FeedbackItem {
            vector: f(self.vector)?,
            score: self.score,
        })
    }
}

/// Akin to external representation of the query. Unoptimized for scoring.
///
/// Call `into_query` to get the type implementing `Query` trait.
#[derive(Clone, Debug, Serialize, Hash, PartialEq)]
pub struct NaiveFeedbackQuery<T> {
    /// The original query vector.
    pub target: T,

    /// Vectors scored by the feedback model.
    pub feedback: Vec<FeedbackItem<T>>,

    /// How to handle the feedback
    pub coefficients: NaiveFeedbackCoefficients,
}

impl<T> NaiveFeedbackQuery<T> {
    pub fn into_query(self) -> FeedbackQuery<T> {
        FeedbackQuery::new(self.target, self.feedback, self.coefficients)
    }

    pub fn flat_iter(&self) -> impl Iterator<Item = &T> {
        self.feedback
            .iter()
            .map(|item| &item.vector)
            .chain(std::iter::once(&self.target))
    }
}

impl<T, U> TransformInto<NaiveFeedbackQuery<U>, T, U> for NaiveFeedbackQuery<T> {
    fn transform(
        self,
        f: &dyn Fn(T) -> OperationResult<U>,
    ) -> OperationResult<NaiveFeedbackQuery<U>> {
        let Self {
            target,
            feedback,
            coefficients,
        } = self;
        Ok(NaiveFeedbackQuery {
            target: f(target)?,
            feedback: feedback
                .into_iter()
                .map(|item| item.transform(f))
                .try_collect()?,
            coefficients,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Hash)]
struct ContextPair {
    /// Position of the feedback vector with higher feedback score.
    positive: usize,
    /// Position of the feedback vector with lower feedback score.
    negative: usize,
    /// Partial computation related to this pair.
    partial_computation: OrderedFloat<f32>,
}

/// Trained coefficients for the formula. Specific to a triplet of dataset-smallmodel-bigmodel.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize)]
pub struct NaiveFeedbackCoefficients {
    /// Trained coefficient `a`
    pub a: OrderedFloat<f32>,
    /// Trained coefficient `b`
    pub b: OrderedFloat<f32>,
    /// Trained coefficient `c`
    pub c: OrderedFloat<f32>,
}

impl NaiveFeedbackCoefficients {
    /// Extracts pairs of points which have more than `margin` in their difference of scores
    ///
    /// Assumes scoring order is BiggerIsBetter
    fn extract_context_pairs<TVector>(
        &self,
        feedback: &[FeedbackItem<TVector>],
        margin: f32,
    ) -> Vec<ContextPair> {
        if feedback.len() < 2 {
            // return early as pairs cannot be formed
            return Vec::new();
        }

        let mut feedback_pairs = Vec::new();
        for permutation in (0..feedback.len()).permutations(2) {
            let (positive, negative) = (permutation[0], permutation[1]);
            let confidence = feedback[positive].score - feedback[negative].score;

            if confidence.0 <= margin {
                continue;
            }

            let partial_computation = confidence.powf(self.b.0) * self.c.0;
            feedback_pairs.push(ContextPair {
                positive,
                negative,
                partial_computation: partial_computation.into(),
            });
        }
        feedback_pairs
    }
}

/// Query for relevance feedback scoring
#[derive(Debug, Clone, PartialEq, Serialize, Hash)]
pub struct FeedbackQuery<TVector> {
    /// The original query vector.
    target: TVector,

    /// Feedback vectors, each with the number of context pairs it is in.
    feedback: Vec<(TVector, usize)>,

    /// Pairs of results with higher difference in their feedback score.
    context_pairs: Vec<ContextPair>,

    /// How to handle the feedback
    coefficients: NaiveFeedbackCoefficients,
}

impl<TVector> FeedbackQuery<TVector> {
    pub fn new(
        target: TVector,
        feedback: Vec<FeedbackItem<TVector>>,
        coefficients: NaiveFeedbackCoefficients,
    ) -> Self {
        let context_pairs = coefficients.extract_context_pairs(&feedback, 0.0);

        let mut feedback: Vec<_> = feedback.into_iter().map(|item| (item.vector, 0)).collect();
        for pair in &context_pairs {
            feedback[pair.positive].1 += 1;
            feedback[pair.negative].1 += 1;
        }

        Self {
            target,
            feedback,
            context_pairs,
            coefficients,
        }
    }
}

impl<T, U> TransformInto<FeedbackQuery<U>, T, U> for FeedbackQuery<T> {
    fn transform(self, f: &dyn Fn(T) -> OperationResult<U>) -> OperationResult<FeedbackQuery<U>> {
        let Self {
            target,
            feedback,
            context_pairs,
            coefficients,
        } = self;
        Ok(FeedbackQuery {
            target: f(target)?,
            feedback: feedback
                .into_iter()
                .map(|(vector, pairs)| Ok((f(vector)?, pairs)))
                .collect::<OperationResult<_>>()?,
            context_pairs,
            coefficients,
        })
    }
}

impl<T> Query<T> for FeedbackQuery<T> {
    /// This follows the following formula:
    ///
    /// $ a * score + \sum{confidence_pair ^b * c * delta_pair} $
    ///
    /// where
    /// - `confidence_pair` means the difference in feedback score of the pair,
    /// - `delta_pair` is the difference in similarity score between the target
    ///   and positive/negative vectors e.g. `similarity(positive) - similarity(negative)`
    fn score_by(&self, similarity: impl Fn(&T) -> ScoreType) -> ScoreType {
        let Self {
            target,
            feedback,
            context_pairs,
            coefficients,
        } = self;

        let mut score = coefficients.a.0 * similarity(target);
        if context_pairs.is_empty() {
            return score;
        }

        // Score each feedback vector once, but count its CPU usage once per pair it is in.
        let similarities: SmallVec<[ScoreType; 16]> = feedback
            .iter()
            .map(|(vector, pairs)| match pairs {
                0 => 0.0,
                1 => similarity(vector),
                pairs => hw::scale_cpu(*pairs, || similarity(vector)),
            })
            .collect();

        for pair in context_pairs {
            let ContextPair {
                positive,
                negative,
                partial_computation,
            } = pair;

            let delta = similarities[*positive] - similarities[*negative];

            score += partial_computation.0 * delta;
        }

        score
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use common::ambient::AmbientContext;
    use common::ambient::hw::HwMetric;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    /// The formula of [`FeedbackQuery::score_by`], with two similarity calls per context pair.
    fn score_per_pair(
        query: &NaiveFeedbackQuery<f32>,
        similarity: impl Fn(&f32) -> ScoreType,
    ) -> ScoreType {
        let NaiveFeedbackQuery {
            target,
            feedback,
            coefficients,
        } = query;
        let mut score = coefficients.a.0 * similarity(target);
        for pair in feedback.iter().permutations(2) {
            let (positive, negative) = (pair[0], pair[1]);
            let confidence = positive.score - negative.score;
            if confidence.0 <= 0.0 {
                continue;
            }
            let partial_computation = confidence.powf(coefficients.b.0) * coefficients.c.0;
            let delta = similarity(&positive.vector) - similarity(&negative.vector);
            score += partial_computation * delta;
        }
        score
    }

    #[test]
    fn test_score_matches_per_pair_scoring() {
        let mut rng = StdRng::seed_from_u64(42);
        for feedback_len in [0, 1, 2, 3, 5, 10] {
            for _ in 0..20 {
                let query = NaiveFeedbackQuery {
                    target: rng.random_range(-1.0..1.0),
                    feedback: (0..feedback_len)
                        .map(|_| FeedbackItem {
                            vector: rng.random_range(-1.0..1.0),
                            // Ties form no context pair
                            score: OrderedFloat(f32::from(rng.random_range(0..3u8))),
                        })
                        .collect(),
                    coefficients: NaiveFeedbackCoefficients {
                        a: OrderedFloat(rng.random_range(0.0..2.0)),
                        b: OrderedFloat(rng.random_range(0.5..2.0)),
                        c: OrderedFloat(rng.random_range(0.0..2.0)),
                    },
                };
                let point: f32 = rng.random_range(-1.0..1.0);
                let calls = Cell::new(0);
                let similarity = |vector: &f32| {
                    calls.set(calls.get() + 1);
                    HwMetric::Cpu.bump(3);
                    vector * point
                };

                let expected_context = AmbientContext::new();
                let expected = expected_context.measure(|| score_per_pair(&query, similarity));
                // Scorers transform the query before they score with it
                let query: FeedbackQuery<f32> = query.clone().into_query().transform(&Ok).unwrap();
                let context = AmbientContext::new();
                calls.set(0);
                let score = context.measure(|| query.score_by(similarity));

                assert_eq!(score.to_bits(), expected.to_bits());
                // The target, and each feedback vector that is in a context pair
                let scored = query
                    .feedback
                    .iter()
                    .filter(|(_, pairs)| *pairs > 0)
                    .count();
                assert_eq!(calls.get(), 1 + scored);
                assert_eq!(
                    context.hw_data()[HwMetric::Cpu],
                    expected_context.hw_data()[HwMetric::Cpu],
                );
            }
        }
    }
}
