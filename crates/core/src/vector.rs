//! In-memory vector index with brute-force cosine search.
//!
//! Vectors are normalized to unit length on insertion, so cosine similarity is a dot product.
//! Brute force is deliberately simple: tens of thousands of chunks search in milliseconds, and an
//! approximate index can replace this behind the same interface if a corpus ever outgrows it.

#[derive(Debug, Clone, PartialEq)]
pub struct VectorIndex {
    dim: usize,
    ids: Vec<i64>,
    data: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VectorError {
    #[error("vector has {got} dimensions, expected {expected}")]
    Dim { expected: usize, got: usize },
    #[error("empty vector")]
    Empty,
    #[error("stored vector blob has {0} bytes, not a multiple of 4")]
    BadBlob(usize),
}

/// Scale to unit length; an all-zero vector is returned unchanged.
pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Little-endian f32 bytes, for SQLite BLOB storage.
pub fn encode(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn decode(bytes: &[u8]) -> Result<Vec<f32>, VectorError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(VectorError::BadBlob(bytes.len()));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

impl VectorIndex {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            ids: Vec::new(),
            data: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Add a vector (normalized on the way in).
    pub fn push(&mut self, id: i64, v: &[f32]) -> Result<(), VectorError> {
        if v.is_empty() {
            return Err(VectorError::Empty);
        }
        if v.len() != self.dim {
            return Err(VectorError::Dim {
                expected: self.dim,
                got: v.len(),
            });
        }
        let mut owned = v.to_vec();
        normalize(&mut owned);
        self.ids.push(id);
        self.data.extend_from_slice(&owned);
        Ok(())
    }

    /// The stored (normalized) vector for `id`.
    pub fn get(&self, id: i64) -> Option<&[f32]> {
        let i = self.ids.iter().position(|x| *x == id)?;
        Some(&self.data[i * self.dim..(i + 1) * self.dim])
    }

    /// The `k` most similar ids to `query`, best first, with cosine similarity.
    pub fn top_k(&self, query: &[f32], k: usize) -> Result<Vec<(i64, f32)>, VectorError> {
        if query.len() != self.dim {
            return Err(VectorError::Dim {
                expected: self.dim,
                got: query.len(),
            });
        }
        if k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }
        let mut q = query.to_vec();
        normalize(&mut q);
        let mut scored: Vec<(i64, f32)> = self
            .ids
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let row = &self.data[i * self.dim..(i + 1) * self.dim];
                (*id, row.iter().zip(&q).map(|(a, b)| a * b).sum())
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable: ties keep insertion order
        scored.truncate(k);
        Ok(scored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idx() -> VectorIndex {
        let mut i = VectorIndex::new(3);
        i.push(10, &[1.0, 0.0, 0.0]).unwrap();
        i.push(20, &[0.0, 1.0, 0.0]).unwrap();
        i.push(30, &[1.0, 1.0, 0.0]).unwrap();
        i
    }

    #[test]
    fn normalize_makes_unit_length_and_leaves_zero_alone() {
        let mut v = [3.0, 4.0];
        normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut z = [0.0, 0.0];
        normalize(&mut z);
        assert_eq!(z, [0.0, 0.0]);
    }

    #[test]
    fn encode_decode_round_trips_exactly() {
        let v = [1.5f32, -2.25, 0.0, 1e-8, f32::MAX];
        assert_eq!(decode(&encode(&v)).unwrap(), v);
        assert_eq!(encode(&[1.0]).len(), 4);
    }

    #[test]
    fn decode_rejects_a_truncated_blob() {
        assert_eq!(decode(&[0, 0, 0]), Err(VectorError::BadBlob(3)));
        assert_eq!(decode(&[]).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn top_k_orders_by_cosine_similarity() {
        let hits = idx().top_k(&[1.0, 0.1, 0.0], 3).unwrap();
        let ids: Vec<_> = hits.iter().map(|h| h.0).collect();
        assert_eq!(ids, vec![10, 30, 20]);
        assert!(hits[0].1 > hits[1].1 && hits[1].1 > hits[2].1);
        assert!(hits.iter().all(|h| h.1 <= 1.0 + 1e-6 && h.1 >= -1.0 - 1e-6));
    }

    #[test]
    fn similarity_ignores_vector_length() {
        let mut i = VectorIndex::new(2);
        i.push(1, &[100.0, 0.0]).unwrap();
        i.push(2, &[0.0, 0.001]).unwrap();
        let hits = i.top_k(&[0.5, 0.0], 2).unwrap();
        assert_eq!(hits[0].0, 1);
        assert!((hits[0].1 - 1.0).abs() < 1e-6);
        assert!(hits[1].1.abs() < 1e-6);
    }

    #[test]
    fn k_larger_than_the_index_and_k_zero() {
        assert_eq!(idx().top_k(&[1.0, 0.0, 0.0], 100).unwrap().len(), 3);
        assert!(idx().top_k(&[1.0, 0.0, 0.0], 0).unwrap().is_empty());
    }

    #[test]
    fn dimension_mismatches_are_errors() {
        let mut i = idx();
        assert_eq!(
            i.push(40, &[1.0]),
            Err(VectorError::Dim {
                expected: 3,
                got: 1
            })
        );
        assert_eq!(
            i.top_k(&[1.0, 2.0], 1),
            Err(VectorError::Dim {
                expected: 3,
                got: 2
            })
        );
        assert_eq!(i.push(40, &[]), Err(VectorError::Empty));
    }

    #[test]
    fn empty_index_returns_nothing() {
        let i = VectorIndex::new(4);
        assert!(i.is_empty());
        assert!(i.top_k(&[1.0, 0.0, 0.0, 0.0], 5).unwrap().is_empty());
    }

    #[test]
    fn get_returns_the_normalized_vector_and_none_for_unknown() {
        let i = idx();
        let v = i.get(30).unwrap();
        assert!((v[0] - 0.70710677).abs() < 1e-6 && (v[1] - 0.70710677).abs() < 1e-6);
        assert!(i.get(999).is_none());
        assert_eq!((i.len(), i.dim()), (3, 3));
    }

    #[test]
    fn equal_scores_keep_insertion_order() {
        let mut i = VectorIndex::new(2);
        i.push(1, &[1.0, 0.0]).unwrap();
        i.push(2, &[1.0, 0.0]).unwrap();
        let ids: Vec<_> = i
            .top_k(&[1.0, 0.0], 2)
            .unwrap()
            .iter()
            .map(|h| h.0)
            .collect();
        assert_eq!(ids, vec![1, 2]);
    }
}
