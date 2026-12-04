use common::types::PointOffsetType;
use itertools::{Either, Itertools};
use posting_list::{PostingIterator, PostingLenIterator, PostingListView, PostingValue};

use super::posting_list::PostingList;
use crate::index::field_index::full_text_index::inverted_index::positions::{
    PartialDocument, Positions, TokenPosition,
};
use crate::index::field_index::full_text_index::inverted_index::{Document, TokenId};

pub fn intersect_postings_iterator<'a>(
    mut postings: Vec<&'a PostingList>,
) -> impl Iterator<Item = PointOffsetType> + 'a {
    let smallest_posting_idx = postings
        .iter()
        .enumerate()
        .min_by_key(|(_idx, posting)| posting.len())
        .map(|(idx, _posting)| idx)
        .unwrap();
    let smallest_posting = postings.remove(smallest_posting_idx);

    smallest_posting
        .iter()
        .filter(move |doc_id| postings.iter().all(|posting| posting.contains(*doc_id)))
}

pub fn merge_postings_iterator<'a>(
    postings: Vec<&'a PostingList>,
) -> impl Iterator<Item = PointOffsetType> + 'a {
    postings
        .into_iter()
        .map(PostingList::iter)
        .kmerge_by(|a, b| a < b)
        .dedup()
}

pub fn intersect_compressed_postings_iterator<'a, V: PostingIds + 'a>(
    mut postings: Vec<PostingListView<'a, V>>,
    is_active: impl Fn(PointOffsetType) -> bool + 'a,
) -> impl Iterator<Item = PointOffsetType> + 'a {
    let smallest_posting_idx = postings
        .iter()
        .enumerate()
        .min_by_key(|(_idx, posting)| posting.len())
        .map(|(idx, _posting)| idx)
        .unwrap();
    let mut smallest_posting = V::ids(postings.remove(smallest_posting_idx));

    let mut posting_iterators = postings.into_iter().map(V::ids).collect::<Vec<_>>();

    std::iter::from_fn(move || smallest_posting.next_id()).filter(move |id| {
        is_active(*id)
            && posting_iterators.iter_mut().all(|posting_iterator| {
                // Custom "contains" check, which leverages the fact that smallest posting is sorted,
                // so the next id that must be in all postings is strictly greater than the previous one.
                //
                // This means that the other iterators can remember the last id they returned to avoid extra work
                posting_iterator.seek(*id) == Some(*id)
            })
    })
}

pub fn merge_compressed_postings_iterator<'a, V: PostingIds + 'a>(
    postings: Vec<PostingListView<'a, V>>,
    is_active: impl Fn(PointOffsetType) -> bool + 'a,
) -> impl Iterator<Item = PointOffsetType> + 'a {
    postings
        .into_iter()
        .map(|view| {
            let mut ids = V::ids(view);
            std::iter::from_fn(move || ids.next_id())
        })
        .kmerge_by(|a, b| a < b)
        .dedup()
        .filter(move |id| is_active(*id))
}

/// Posting values whose ids can be read without the values.
pub trait PostingIds: PostingValue {
    fn ids(posting: PostingListView<'_, Self>) -> impl SeekId + '_;
}

impl PostingIds for () {
    /// The values are empty, so reading them costs nothing.
    fn ids(posting: PostingListView<'_, Self>) -> impl SeekId + '_ {
        posting.into_iter()
    }
}

impl PostingIds for Positions {
    /// Skips the positions instead of decoding them.
    fn ids(posting: PostingListView<'_, Self>) -> impl SeekId + '_ {
        posting.len_iter()
    }
}

pub trait SeekId {
    fn next_id(&mut self) -> Option<PointOffsetType>;

    /// The first id at or after `id`, without moving past it.
    fn seek(&mut self, id: PointOffsetType) -> Option<PointOffsetType>;
}

impl<V: PostingValue> SeekId for PostingIterator<'_, V> {
    fn next_id(&mut self) -> Option<PointOffsetType> {
        self.next().map(|elem| elem.id)
    }

    fn seek(&mut self, id: PointOffsetType) -> Option<PointOffsetType> {
        self.advance_until_greater_or_equal(id).map(|elem| elem.id)
    }
}

impl<V: PostingValue> SeekId for PostingLenIterator<'_, V> {
    fn next_id(&mut self) -> Option<PointOffsetType> {
        self.next().map(|elem| elem.id)
    }

    fn seek(&mut self, id: PointOffsetType) -> Option<PointOffsetType> {
        self.advance_until_greater_or_equal(id).map(|elem| elem.id)
    }
}

/// Returns an iterator over the points that match the given phrase query.
pub fn intersect_compressed_postings_phrase_iterator<'a>(
    phrase: Document,
    mut postings: Vec<(TokenId, PostingListView<'a, Positions>)>,
    is_active: impl Fn(PointOffsetType) -> bool + 'a,
) -> impl Iterator<Item = PointOffsetType> + 'a {
    if phrase.is_empty() {
        // Empty request -> no matches
        return Either::Left(std::iter::empty());
    }

    let smallest_posting_idx = postings
        .iter()
        .enumerate()
        .min_by_key(|(_idx, (_token_id, posting))| posting.len())
        .map(|(idx, _posting)| idx)
        .unwrap();
    let (smallest_posting_token, smallest_posting) = postings.remove(smallest_posting_idx);
    let smallest_posting_iterator = smallest_posting.into_iter();

    let mut posting_iterators = postings
        .into_iter()
        .map(|(token_id, posting)| (token_id, posting.into_iter()))
        .collect::<Vec<_>>();

    let has_phrase_iter = smallest_posting_iterator
        .filter(move |elem| {
            if !is_active(elem.id) {
                return false;
            }

            let initial_tokens_positions = elem.value.to_token_positions(smallest_posting_token);

            phrase_in_all_postings(
                elem.id,
                &phrase,
                initial_tokens_positions,
                &mut posting_iterators,
            )
        })
        .map(|elem| elem.id);

    Either::Right(has_phrase_iter)
}

/// Reconstructs a partial document from the posting lists (which contain positions)
///
/// Returns true if the document contains the entire phrase, in the same order.
///
/// # Arguments
///
/// - `initial_tokens_positions` - must be prepopulated if iterating over a posting not included in the `posting_iterators`.
fn phrase_in_all_postings<'a>(
    id: PointOffsetType,
    phrase: &Document,
    initial_tokens_positions: Vec<TokenPosition>,
    posting_iterators: &mut Vec<(TokenId, PostingIterator<'a, Positions>)>,
) -> bool {
    let mut tokens_positions = initial_tokens_positions;
    for (token_id, posting_iterator) in posting_iterators.iter_mut() {
        // Custom "contains" check, which leverages the fact that smallest posting is sorted,
        // so the next id that must be in all postings is strictly greater than the previous one.
        //
        // This means that the other iterators can remember the last id they returned to avoid extra work
        let Some(other) = posting_iterator.advance_until_greater_or_equal(id) else {
            return false;
        };

        if id != other.id {
            return false;
        }

        debug_assert!(!other.value.is_empty());
        tokens_positions.extend(other.value.to_token_positions(*token_id))
    }
    PartialDocument::new(tokens_positions).has_phrase(phrase)
}

pub fn check_compressed_postings_phrase(
    phrase: &Document,
    point_id: PointOffsetType,
    token_to_posting: Vec<(TokenId, PostingListView<'_, Positions>)>,
) -> bool {
    let mut posting_iterators = token_to_posting
        .into_iter()
        .map(|(token_id, posting)| (token_id, posting.into_iter()))
        .collect::<Vec<_>>();

    phrase_in_all_postings(point_id, phrase, Vec::new(), &mut posting_iterators)
}

#[cfg(test)]
mod tests {

    use posting_list::IdsPostingList;

    use super::*;

    #[test]
    fn test_postings_iterator() {
        let mut p1 = PostingList::default();
        p1.insert(1, 1);
        p1.insert(2, 1);
        p1.insert(3, 1);
        p1.insert(4, 1);
        p1.insert(5, 1);
        let mut p2 = PostingList::default();
        p2.insert(2, 1);
        p2.insert(4, 1);
        p2.insert(5, 1);
        p2.insert(5, 1);
        let mut p3 = PostingList::default();
        p3.insert(1, 1);
        p3.insert(2, 1);
        p3.insert(5, 1);
        p3.insert(6, 1);
        p3.insert(7, 1);

        let postings = vec![&p1, &p2, &p3];
        let merged = intersect_postings_iterator(postings);

        let res = merged.collect::<Vec<_>>();

        assert_eq!(res, vec![2, 5]);

        let p1_compressed: IdsPostingList = p1.iter().map(|id| (id, ())).collect();
        let p2_compressed: IdsPostingList = p2.iter().map(|id| (id, ())).collect();
        let p3_compressed: IdsPostingList = p3.iter().map(|id| (id, ())).collect();
        let compressed_posting_reades = vec![
            p1_compressed.view(),
            p2_compressed.view(),
            p3_compressed.view(),
        ];
        let merged = intersect_compressed_postings_iterator(compressed_posting_reades, |_| true);

        let res = merged.collect::<Vec<_>>();

        assert_eq!(res, vec![2, 5]);
    }

    #[test]
    fn test_compressed_postings_iterators_match_reference() {
        // Long enough for full chunks and a remainder, with dense and sparse lists
        let lists: [Vec<PointOffsetType>; 3] = [
            (0..1000)
                .filter(|id: &PointOffsetType| !id.is_multiple_of(3))
                .collect(),
            (0..1000)
                .filter(|id: &PointOffsetType| id.is_multiple_of(7))
                .collect(),
            (0..1000)
                .filter(|id: &PointOffsetType| id.is_multiple_of(2))
                .collect(),
        ];
        let is_active = |id: PointOffsetType| !id.is_multiple_of(5);
        let expected = |matches: fn(&[Vec<PointOffsetType>], PointOffsetType) -> bool| {
            (0..1000)
                .filter(|&id| is_active(id) && matches(&lists, id))
                .collect::<Vec<_>>()
        };
        let intersection = expected(|lists, id| lists.iter().all(|list| list.contains(&id)));
        let union = expected(|lists, id| lists.iter().any(|list| list.contains(&id)));

        let ids: Vec<IdsPostingList> = lists
            .iter()
            .map(|list| list.iter().map(|&id| (id, ())).collect())
            .collect();
        let positions: Vec<posting_list::PostingList<Positions>> = lists
            .iter()
            .map(|list| {
                list.iter()
                    .map(|&id| {
                        let mut positions = Positions::default();
                        positions.push(id);
                        positions.push(id + 1);
                        (id, positions)
                    })
                    .collect()
            })
            .collect();

        let ids_views = || ids.iter().map(|posting| posting.view()).collect();
        let positions_views = || positions.iter().map(|posting| posting.view()).collect();
        let intersect_ids: Vec<_> =
            intersect_compressed_postings_iterator(ids_views(), is_active).collect();
        let intersect_positions: Vec<_> =
            intersect_compressed_postings_iterator(positions_views(), is_active).collect();
        let merge_ids: Vec<_> =
            merge_compressed_postings_iterator(ids_views(), is_active).collect();
        let merge_positions: Vec<_> =
            merge_compressed_postings_iterator(positions_views(), is_active).collect();

        assert_eq!(intersect_ids, intersection);
        assert_eq!(intersect_positions, intersection);
        assert_eq!(merge_ids, union);
        assert_eq!(merge_positions, union);
    }
}
