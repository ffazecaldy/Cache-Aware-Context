"""Native Rust core (``_cac_core``: PyO3 + maturin, abi3) with a transparent pure-Python/NumPy fallback.

Architecture (Polars / Ruff / Tiktoken style): the Python classes stay the single source of truth — persistence, dirty
tracking, the Hermes plugin contract — and mirror their state into the compiled engine; the hot paths (BM25 top-k, int8
vector top-k, 0/1 knapsack, RRF fusion, SHA-256 prefix fingerprint, code tokenisation) dispatch to Rust when the wheel is
installed and behave identically without it. ``tests/test_native_parity.py`` (hypothesis) proves Rust == Python output
parity wherever the wheel is built; ``benchmarks/bench_rust_vs_python.py`` measures the speedup.

Build (one wheel serves Python 3.11 … 3.14+, including the Hermes 3.14.9 runtime)::

    pip install maturin && maturin develop --release          # into the active venv
    maturin build --release -o dist                            # wheel for another interpreter

Set ``CACHE_AWARE_NATIVE=0`` to force the pure-Python backend (diagnostics / A-B benchmarks).
"""

from __future__ import annotations

import os


def _load():
    if os.environ.get("CACHE_AWARE_NATIVE", "1") == "0":
        return None
    # 1) the normal layout: the extension sits inside the package (mixed maturin project / wheel)
    try:
        from . import _cac_core as module  # type: ignore[attr-defined]
        return module
    except ImportError:
        pass
    # 2) editable installs: maturin drops the compiled module either into site-packages (as `cache_aware_context/_cac_core*.pyd`
    #    or, for pure-Rust projects, as the top-level `_cac_core/_cac_core*.pyd`) or next to the sources — load it explicitly.
    import glob
    import importlib.util
    import site
    import sys

    name = "cache_aware_context._cac_core"
    roots = [os.path.dirname(__file__), sys.prefix] + [p for p in site.getsitepackages() if p]
    candidates: list[str] = []
    for root in roots:
        candidates += glob.glob(os.path.join(root, "cache_aware_context", "_cac_core*.pyd"))
        candidates += glob.glob(os.path.join(root, "cache_aware_context", "_cac_core*.so"))
        candidates += glob.glob(os.path.join(root, "_cac_core", "_cac_core*.pyd"))  # pure-Rust maturin layout
    for path in candidates:
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module
        except (ImportError, OSError, AttributeError):
            continue
    return None


rust = _load()


def active_backend() -> str:
    """``"rust"`` when the compiled core is loaded, else ``"python"`` (pure Python + NumPy)."""
    return "rust" if rust is not None else "python"


def native_version() -> str | None:
    return getattr(rust, "__version__", None) if rust is not None else None


def new_bm25(k1: float, b: float, idf_mode: str):
    return rust.RustBM25Index(k1=float(k1), b=float(b), idf_mode=idf_mode) if rust is not None else None


def new_vector(dim: int):
    return rust.RustInt8VectorIndex(int(dim)) if rust is not None else None


def expand(terms: dict[str, int]) -> list[str]:
    """Expand a ``{term: frequency}`` map back into the flat token list the Rust engine counts from."""
    out: list[str] = []
    for term, frequency in terms.items():
        out.extend([term] * int(frequency))
    return out


def knapsack(weights: list[int], values: list[float], capacity: int) -> list[int] | None:
    """Indices of the exact 0/1 knapsack solution (Rust), or ``None`` when the native core is absent."""
    if rust is None:
        return None
    return list(rust.knapsack_01(weights, values, int(capacity)))


def rrf(rankings, k: int, weights) -> list[tuple[str, float]] | None:
    if rust is None:
        return None
    return [(str(d), float(s)) for d, s in rust.rrf_fuse(list(rankings), int(k), list(weights) if weights else None)]


def sha256_pairs(pairs) -> str | None:
    """SHA-256 over ``(id, text)`` pairs via Rust; ``None`` if unavailable or a text holds lone surrogates."""
    if rust is None:
        return None
    try:
        return str(rust.prefix_sha256(list(pairs)))
    except (UnicodeEncodeError, ValueError):
        return None


def tokenize_code(text: str) -> list[str] | None:
    return list(rust.tokenize_code(text)) if rust is not None else None
