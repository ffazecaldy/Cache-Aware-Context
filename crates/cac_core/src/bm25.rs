//! Exact BM25 inverted index — parity with `retrieval/bm25.py` (`k1 = 1.5`, `b = 0.75`).

use std::cell::RefCell;
use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::top_k;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IdfMode {
    Lucene,
    Okapi,
}

impl IdfMode {
    fn parse(name: &str) -> PyResult<Self> {
        match name {
            "lucene" => Ok(IdfMode::Lucene),
            "okapi" => Ok(IdfMode::Okapi),
            other => Err(PyValueError::new_err(format!(
                "idf_mode must be one of ('lucene', 'okapi'), got {:?}",
                other
            ))),
        }
    }
}

#[pyclass(module = "cache_aware_context._cac_core")]
pub struct RustBM25Index {
    k1: f64,
    b: f64,
    idf_mode: IdfMode,
    /// term -> doc_id -> term frequency
    postings: HashMap<String, HashMap<String, u32>>,
    /// doc_id -> term -> term frequency (needed to remove a document without re-tokenising it)
    doc_terms: HashMap<String, HashMap<String, u32>>,
    doc_len: HashMap<String, u32>,
    total_len: u64,
    /// okapi mode: term -> floored idf, rebuilt after any mutation (the epsilon floor depends on the average idf)
    idf_cache: RefCell<Option<HashMap<String, f64>>>,
}

impl RustBM25Index {
    fn mean_len(&self) -> f64 {
        if self.doc_len.is_empty() {
            0.0
        } else {
            self.total_len as f64 / self.doc_len.len() as f64
        }
    }

    fn idf_for(&self, term: &str, df: usize, n: usize) -> f64 {
        if n == 0 {
            return 0.0;
        }
        match self.idf_mode {
            IdfMode::Lucene => (1.0 + (n as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln(),
            IdfMode::Okapi => self
                .idf_cache
                .borrow()
                .as_ref()
                .and_then(|table| table.get(term).copied())
                .unwrap_or(0.0),
        }
    }

    fn rebuild_idf_if_stale(&self) {
        let mut cache = self.idf_cache.borrow_mut();
        if self.idf_mode == IdfMode::Okapi && cache.is_none() {
            let n = self.doc_len.len();
            let mut raw: HashMap<String, f64> = HashMap::with_capacity(self.postings.len());
            for (term, postings) in &self.postings {
                let df = postings.len() as f64;
                raw.insert(term.clone(), (n as f64 - df + 0.5).ln() - (df + 0.5).ln());
            }
            if !raw.is_empty() {
                let floor = 0.25 * raw.values().sum::<f64>() / raw.len() as f64;
                for value in raw.values_mut() {
                    if *value < 0.0 {
                        *value = floor;
                    }
                }
            }
            *cache = Some(raw);
        }
    }
}

#[pymethods]
impl RustBM25Index {
    #[new]
    #[pyo3(signature = (k1 = 1.5, b = 0.75, idf_mode = "lucene"))]
    fn new(k1: f64, b: f64, idf_mode: &str) -> PyResult<Self> {
        Ok(RustBM25Index {
            k1,
            b,
            idf_mode: IdfMode::parse(idf_mode)?,
            postings: HashMap::new(),
            doc_terms: HashMap::new(),
            doc_len: HashMap::new(),
            total_len: 0,
            idf_cache: RefCell::new(None),
        })
    }

    /// Index `tokens` (the full token list of the document; frequencies are derived) under `doc_id`, replacing any previous row.
    fn add(&mut self, doc_id: String, tokens: Vec<String>) -> bool {
        self.remove(&doc_id);
        let mut terms: HashMap<String, u32> = HashMap::with_capacity(tokens.len() / 2 + 1);
        for token in tokens {
            *terms.entry(token).or_insert(0) += 1;
        }
        let length: u32 = terms.values().copied().sum();
        for (term, tf) in &terms {
            self.postings.entry(term.clone()).or_default().insert(doc_id.clone(), *tf);
        }
        self.total_len += length as u64;
        self.doc_len.insert(doc_id.clone(), length);
        self.doc_terms.insert(doc_id, terms);
        *self.idf_cache.borrow_mut() = None;
        true
    }

    fn remove(&mut self, doc_id: &str) -> bool {
        let Some(terms) = self.doc_terms.remove(doc_id) else {
            return false;
        };
        for term in terms.keys() {
            if let Some(postings) = self.postings.get_mut(term) {
                postings.remove(doc_id);
                if postings.is_empty() {
                    self.postings.remove(term);
                }
            }
        }
        if let Some(length) = self.doc_len.remove(doc_id) {
            self.total_len -= length as u64;
        }
        *self.idf_cache.borrow_mut() = None;
        true
    }

    fn clear(&mut self) {
        self.postings.clear();
        self.doc_terms.clear();
        self.doc_len.clear();
        self.total_len = 0;
        *self.idf_cache.borrow_mut() = None;
    }

    /// Top-k `(doc_id, score)` for the expanded query token list; ties by ascending doc id.
    fn search(&self, query: Vec<String>, k: usize) -> Vec<(String, f64)> {
        if k == 0 || self.doc_len.is_empty() || query.is_empty() {
            return Vec::new();
        }
        self.rebuild_idf_if_stale();
        let avgdl = self.mean_len();
        let base = self.k1 * (1.0 - self.b);
        let slope = if avgdl > 0.0 { self.k1 * self.b / avgdl } else { 0.0 };
        let k1p1 = self.k1 + 1.0;
        let mut qtf: HashMap<&str, f64> = HashMap::new();
        for token in &query {
            *qtf.entry(token.as_str()).or_insert(0.0) += 1.0;
        }
        let mut scores: HashMap<&str, f64> = HashMap::new();
        for (term, q) in qtf {
            let Some(postings) = self.postings.get(term) else {
                continue;
            };
            let idf = self.idf_for(term, postings.len(), self.doc_len.len());
            let weight = q * idf * k1p1;
            for (doc_id, tf) in postings {
                let norm = base + slope * self.doc_len.get(doc_id).copied().unwrap_or(0) as f64;
                let contribution = weight * (*tf as f64) / (*tf as f64 + norm);
                let entry = scores.entry(doc_id.as_str()).or_insert(0.0);
                *entry += contribution;
            }
        }
        top_k(scores.into_iter().map(|(id, score)| (id.to_string(), score)), k)
    }

    fn idf(&self, term: &str) -> f64 {
        self.rebuild_idf_if_stale();
        let df = self.postings.get(term).map(|p| p.len()).unwrap_or(0);
        self.idf_for(term, df, self.doc_len.len())
    }

    /// Number of indexed documents.
    fn len(&self) -> usize {
        self.doc_len.len()
    }

    fn avgdl(&self) -> f64 {
        self.mean_len()
    }

    fn total_length(&self) -> u64 {
        self.total_len
    }

    fn doc_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.doc_len.keys().cloned().collect();
        ids.sort();
        ids
    }
}
