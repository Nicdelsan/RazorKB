//! Weighted reciprocal-rank fusion of several ranked id lists.
//!
//! score(id) = sum over lists of weight / (k + rank), rank starting at 1. Used to blend keyword (BM25)
//! and embedding rankings. Ties keep the order of first appearance, so results are deterministic.

/// Standard RRF constant.
pub const RRF_K: f64 = 60.0;

/// Fuse `lists` (best first) with one weight per list. Returns `(id, score)` best first.
/// Only the first `depth` entries of each list count.
pub fn rrf(lists: &[&[i64]], weights: &[f64], depth: usize) -> Vec<(i64, f64)> {
    assert_eq!(lists.len(), weights.len(), "rrf needs one weight per list");
    // id -> (score, order of first appearance)
    let mut scores: std::collections::HashMap<i64, (f64, usize)> = std::collections::HashMap::new();
    let mut appeared = 0usize;
    for (list, weight) in lists.iter().zip(weights) {
        let mut seen = std::collections::HashSet::new();
        for (i, id) in list.iter().take(depth).enumerate() {
            if !seen.insert(*id) {
                continue; // duplicate within one list: only its best rank counts
            }
            let rank = (i + 1) as f64;
            let entry = scores.entry(*id).or_insert_with(|| {
                appeared += 1;
                (0.0, appeared)
            });
            entry.0 += weight / (RRF_K + rank);
        }
    }
    let mut out: Vec<(i64, f64, usize)> =
        scores.into_iter().map(|(id, (s, o))| (id, s, o)).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.2.cmp(&b.2)));
    out.into_iter().map(|(id, s, _)| (id, s)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(v: &[(i64, f64)]) -> Vec<i64> {
        v.iter().map(|x| x.0).collect()
    }

    #[test]
    fn single_list_keeps_its_order_with_decreasing_scores() {
        let out = rrf(&[&[5, 3, 9]], &[1.0], 50);
        assert_eq!(ids(&out), vec![5, 3, 9]);
        assert!(out[0].1 > out[1].1 && out[1].1 > out[2].1);
        assert!((out[0].1 - 1.0 / (RRF_K + 1.0)).abs() < 1e-12);
    }

    #[test]
    fn agreement_between_lists_beats_a_single_first_place() {
        // 2 is second in both lists; 1 and 3 are first in only one each
        let out = rrf(&[&[1, 2, 9], &[3, 2, 8]], &[1.0, 1.0], 50);
        assert_eq!(out[0].0, 2);
    }

    #[test]
    fn weights_shift_the_balance() {
        let a: &[i64] = &[1, 2];
        let b: &[i64] = &[2, 1];
        assert_eq!(rrf(&[a, b], &[3.0, 1.0], 50)[0].0, 1, "heavy list wins");
        assert_eq!(rrf(&[a, b], &[1.0, 3.0], 50)[0].0, 2);
    }

    #[test]
    fn ids_missing_from_some_lists_are_still_included() {
        let out = rrf(&[&[1], &[2]], &[1.0, 1.0], 50);
        let mut got = ids(&out);
        got.sort();
        assert_eq!(got, vec![1, 2]);
    }

    #[test]
    fn depth_truncates_each_list() {
        let out = rrf(&[&[1, 2, 3], &[4, 5, 6]], &[1.0, 1.0], 1);
        let mut got = ids(&out);
        got.sort();
        assert_eq!(got, vec![1, 4]);
    }

    #[test]
    fn ties_are_broken_by_first_appearance() {
        // 1 and 2 tie exactly (rank 1 in one list each, equal weights); 1 appears first
        let out = rrf(&[&[1], &[2]], &[1.0, 1.0], 50);
        assert_eq!(ids(&out), vec![1, 2]);
    }

    #[test]
    fn empty_inputs_and_zero_depth() {
        assert!(rrf(&[], &[], 50).is_empty());
        assert!(rrf(&[&[]], &[1.0], 50).is_empty());
        assert!(rrf(&[&[1, 2]], &[1.0], 0).is_empty());
    }

    #[test]
    fn duplicate_ids_within_a_list_count_once_at_their_best_rank() {
        let out = rrf(&[&[7, 7, 8]], &[1.0], 50);
        assert_eq!(ids(&out), vec![7, 8]);
        assert!((out[0].1 - 1.0 / (RRF_K + 1.0)).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "one weight per list")]
    fn mismatched_weights_are_a_programming_error() {
        rrf(&[&[1], &[2]], &[1.0], 50);
    }
}
