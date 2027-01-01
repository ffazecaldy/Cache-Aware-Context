//! `_cac_core` — native kernels for `cache-aware-context` (PyO3, abi3-py311: one wheel for Python 3.11 … 3.14+).
//!
//! Every function is a **behaviour-preserving** port of the pure-Python/NumPy implementation: the differential parity
//! suite (`tests/test_native_parity.py`, hypothesis) asserts identical outputs, so the Python adapter in
//! `src/cache_aware_context/_native.py` can dispatch transparently and fall back when the wheel is absent.
//!
//! * `tokenize_code`            — zero-regex camel / Pascal / snake / path splitter (parity with `retrieval/tokenizer.py`)
//! * `RustBM25Index`            — compact inverted index, incremental add/remove, exact BM25 (Lucene or Okapi idf), heap top-k
//! * `RustInt8VectorIndex`      — contiguous `Vec<i8>` codes + f64 scales/norms, i32-accumulated dot products, heap top-k
//! * `knapsack_01`              — exact 0/1 knapsack DP with the same reconstruction tie-break as the Python packer
//! * `rrf_fuse`                 — Reciprocal Rank Fusion (ties by doc id)
//! * `prefix_sha256`            — SHA-256 over (block_id, text) pairs: the Zone A prefix fingerprint

use std::collections::{BinaryHeap, HashMap};
use std::cmp::Ordering;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sha2::{Digest, Sha256};

mod bm25;
mod knapsack;
mod tokenize;
mod vector;

pub use bm25::{IdfMode, RustBM25Index};
pub use vector::RustInt8VectorIndex;

/// Candidate in a bounded max-heap whose top is the *worst* kept element (min-heap semantics by score, ties by id).
#[derive(PartialEq, Clone)]
struct Cand {
    score: f64,
    id: String,
}

impl Eq for Cand {}

impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Ordering::Greater == worse: lower score, or equal score with a greater id
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Keep the k best `(id, score)` pairs; returns them sorted by descending score, ties by ascending id — exactly the
/// deterministic order of `vector_index._top_k` / `bm25.BM25Index.search`.
fn top_k(items: impl Iterator<Item = (String, f64)>, k: usize) -> Vec<(String, f64)> {
    let mut heap: BinaryHeap<Cand> = BinaryHeap::with_capacity(k.min(1024));
    for (id, score) in items {
        let candidate = Cand { score, id };
        if heap.len() < k {
            heap.push(candidate);
            continue;
        }
        let better_than_worst = heap.peek().is_some_and(|worst| candidate < *worst);
        if better_than_worst {
            heap.pop();
            heap.push(candidate);
        }
    }
    let mut out: Vec<(String, f64)> = heap.into_iter().map(|c| (c.id, c.score)).collect();
    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    out
}

/// Reciprocal Rank Fusion of named rankings: `score(doc) = Σ weight / (k + rank)`; ties by doc id.
#[pyfunction]
#[pyo3(signature = (rankings, k = 60, weights = None))]
fn rrf_fuse(
    rankings: Vec<(String, Vec<String>)>,
    k: usize,
    weights: Option<Vec<(String, f64)>>,
) -> Vec<(String, f64)> {
    let weights: HashMap<String, f64> = weights.unwrap_or_default().into_iter().collect();
    let mut scores: HashMap<String, f64> = HashMap::new();
    for (name, ranked) in rankings {
        let weight = *weights.get(&name).unwrap_or(&1.0);
        if weight == 0.0 {
            continue;
        }
        for (rank, doc_id) in ranked.into_iter().enumerate() {
            *scores.entry(doc_id).or_insert(0.0) += weight / (k as f64 + rank as f64 + 1.0);
        }
    }
    let mut out: Vec<(String, f64)> = scores.into_iter().collect();
    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    out
}

/// SHA-256 fingerprint over `(block_id, text)` pairs in order: `id ⇥ 0x1f ⇥ text ⇥ 0x1e ⇥ …` (`packer.fingerprint_of`).
#[pyfunction]
fn prefix_sha256(parts: Vec<(String, String)>) -> String {
    let mut digest = Sha256::new();
    for (block_id, text) in parts {
        digest.update(block_id.as_bytes());
        digest.update([0x1f]);
        digest.update(text.as_bytes());
        digest.update([0x1e]);
    }
    let out = digest.finalize();
    let mut hex = String::with_capacity(64);
    for byte in out {
        hex.push_str(&format!("{:02x}", byte));
    }
    hex
}

/// Exact 0/1 knapsack: indices (ascending) of the items maximising `Σ values` with `Σ weights ≤ capacity`.
/// Same reconstruction tie-break as the Python packer (an item is taken only when it strictly improved the table).
#[pyfunction]
fn knapsack_01(weights: Vec<usize>, values: Vec<f64>, capacity: usize) -> PyResult<Vec<usize>> {
    if weights.len() != values.len() {
        return Err(PyValueError::new_err(format!(
            "weights and values must have the same length ({} vs {})",
            weights.len(),
            values.len()
        )));
    }
    let n = weights.len();
    let mut previous = vec![0.0f64; capacity + 1];
    let mut rows: Vec<Vec<f64>> = vec![previous.clone()];
    for (i, &weight) in weights.iter().enumerate() {
        let utility = values[i];
        let mut current = previous.clone();
        for c in weight..=capacity {
            let candidate = previous[c - weight] + utility;
            if candidate > current[c] {
                current[c] = candidate;
            }
        }
        rows.push(current);
        previous = rows[i + 1].clone();
    }
    let mut chosen = Vec::new();
    let mut c = capacity;
    for i in (1..=n).rev() {
        let weight = weights[i - 1];
        if weight <= c && rows[i][c] != rows[i - 1][c] {
            chosen.push(i - 1);
            c -= weight;
        }
    }
    chosen.sort_unstable();
    Ok(chosen)
}

#[pymodule]
fn _cac_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustBM25Index>()?;
    m.add_class::<RustInt8VectorIndex>()?;
    m.add_function(wrap_pyfunction!(tokenize::tokenize_code, m)?)?;
    m.add_function(wrap_pyfunction!(knapsack_01, m)?)?;
    m.add_function(wrap_pyfunction!(rrf_fuse, m)?)?;
    m.add_function(wrap_pyfunction!(prefix_sha256, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
