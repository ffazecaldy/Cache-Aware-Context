//! int8 vector index — parity with `retrieval/vector_index.py::Int8VectorIndex`.
//!
//! Codes live in ONE contiguous `Vec<i8>` (`n × dim`), scales/norms stay f64 (the Python side quantises with NumPy and
//! hands over the exact float32 values), dot products accumulate in `i32` (no overflow: `dim × 127² ≪ 2³¹`), and the
//! top-k is a bounded binary heap — zero large float32 matrix copies per query.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::top_k;

#[pyclass(module = "cache_aware_context._cac_core")]
pub struct RustInt8VectorIndex {
    dim: usize,
    ids: Vec<String>,
    codes: Vec<i8>,
    scales: Vec<f64>,
    norms: Vec<f64>,
    pos: HashMap<String, usize>,
}

impl RustInt8VectorIndex {
    fn remove_at(&mut self, index: usize) {
        self.codes.drain(index * self.dim..(index + 1) * self.dim);
        self.scales.remove(index);
        self.norms.remove(index);
        let removed = self.ids.remove(index);
        self.pos.remove(&removed);
        for (i, id) in self.ids.iter().enumerate().skip(index) {
            self.pos.insert(id.clone(), i);
        }
    }
}

#[pymethods]
impl RustInt8VectorIndex {
    #[new]
    fn new(dim: usize) -> PyResult<Self> {
        if dim == 0 {
            return Err(PyValueError::new_err("dim must be positive"));
        }
        Ok(RustInt8VectorIndex { dim, ids: Vec::new(), codes: Vec::new(), scales: Vec::new(), norms: Vec::new(), pos: HashMap::new() })
    }

    /// Insert or replace one row: `codes` = `dim` bytes (int8 two's complement, e.g. `numpy.int8.tobytes()`), `scale`/`norm`
    /// = the de-quantisation scale and the L2 norm of the de-quantised vector (exactly what `quantize()` returns).
    fn add(&mut self, doc_id: String, codes: Vec<u8>, scale: f64, norm: f64) -> PyResult<()> {
        if codes.len() != self.dim {
            return Err(PyValueError::new_err(format!("expected {} codes for dim {}, got {}", self.dim, self.dim, codes.len())));
        }
        if let Some(&index) = self.pos.get(&doc_id) {
            self.remove_at(index);
        }
        let index = self.ids.len();
        self.ids.push(doc_id.clone());
        self.pos.insert(doc_id, index);
        self.codes.extend(codes.into_iter().map(|b| b as i8));
        self.scales.push(scale);
        self.norms.push(if norm == 0.0 { 1.0 } else { norm });
        Ok(())
    }

    fn remove(&mut self, doc_id: &str) -> bool {
        match self.pos.get(doc_id) {
            Some(&index) => {
                self.remove_at(index);
                true
            }
            None => false,
        }
    }

    fn clear(&mut self) {
        self.ids.clear();
        self.codes.clear();
        self.scales.clear();
        self.norms.clear();
        self.pos.clear();
    }

    /// Top-k cosine between the de-quantised corpus and the de-quantised query; ties by ascending doc id.
    fn search(&self, q_codes: Vec<u8>, q_scale: f64, q_norm: f64, k: usize) -> PyResult<Vec<(String, f64)>> {
        if q_codes.len() != self.dim {
            return Err(PyValueError::new_err(format!("query must have dim {}, got {}", self.dim, q_codes.len())));
        }
        if k == 0 || self.ids.is_empty() {
            return Ok(Vec::new());
        }
        let q: Vec<i32> = q_codes.iter().map(|&b| b as i8 as i32).collect();
        let q_norm = if q_norm == 0.0 { 1.0 } else { q_norm };
        let n = self.ids.len();
        let items = (0..n).map(|i| {
            let row = &self.codes[i * self.dim..(i + 1) * self.dim];
            let mut dot: i32 = 0;
            for (d, &code) in row.iter().enumerate() {
                dot += code as i32 * q[d];
            }
            let score = dot as f64 * (self.scales[i] * q_scale) / (self.norms[i] * q_norm);
            (self.ids[i].clone(), score)
        });
        Ok(top_k(items, k))
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn dim(&self) -> usize {
        self.dim
    }

    /// Bytes of the contiguous code buffer (the int8 payload only).
    fn codes_bytes(&self) -> usize {
        self.codes.len()
    }

    fn __repr__(&self) -> String {
        format!("RustInt8VectorIndex(dim={}, rows={})", self.dim, self.ids.len())
    }
}

