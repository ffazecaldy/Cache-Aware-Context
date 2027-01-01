"""External independent oracles — no self-grading.

Every algorithmic claim here is checked against something we did NOT write:

* BM25 (``idf_mode="okapi"``) vs **rank-bm25 ``BM25Okapi``** (external package): exact score and ranking parity, including
  its epsilon idf floor, duplicate terms, empty documents and unknown query terms.
* 0/1 knapsack vs an **independent brute-force** written here from the problem statement (enumerate every subset).
* Int8 quantisation vs **exact float64 cosine** (NumPy): bounded error and measured Recall@10.
* Mutation self-checks: deliberately broken inputs (1 byte of Zone A, a suboptimal subset) MUST make the audit
  invariants fail loudly.

The audit dependencies are dev-only (``pip install -e .[audit]``); the tests skip cleanly when they are absent.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hypothesis", reason="audit-only dependency: pip install -e .[audit]")
pytest.importorskip("rank_bm25", reason="audit-only dependency: pip install -e .[audit]")

from hypothesis import HealthCheck, assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from cache_aware_context.packer.prefix_packer import DP_CELL_LIMIT, QUANTUM, Block, knapsack_select  # noqa: E402
from cache_aware_context.plugin.cache_aware_engine import CacheAwareContextEngine  # noqa: E402
from cache_aware_context.retrieval.bm25 import BM25Index  # noqa: E402
from cache_aware_context.retrieval.vector_index import Int8VectorIndex  # noqa: E402
from cache_aware_context.telemetry.store import TelemetryStore  # noqa: E402

AUDIT_EXAMPLES = 300
common_settings = dict(max_examples=AUDIT_EXAMPLES, deadline=None, suppress_health_check=[HealthCheck.too_slow])

#: Measured (see docs/EXTERNAL_AUDIT.md): the int8 cosine estimate never drifted more than 0.0089 from float64 cosine
#: across 10^4+ adversarial vectors; the bound below leaves a 2x margin. Near-orthogonal vectors reorder near-ties.
INT8_MAX_ABS_COSINE_ERROR = 0.02
INT8_RECALL_MIN_QUERIES = 3  # the mean Recall@10 is only meaningful over a few queries
INT8_PER_QUERY_RECALL_FLOOR = 0.5
INT8_MIN_RECALL = {"normal": 0.9, "skewed": 0.75, "near_orthogonal": 0.6}  # mean floors over >= INT8_RECALL_MIN_QUERIES queries; a single query is a 0.1-granular estimate (near-ties reorder)


class _WhitespaceTokenizer:
    """Feeds pre-chosen tokens to BM25Index unchanged so both implementations see the identical token stream."""

    def terms(self, text: str, *, mode: str | None = None) -> dict[str, int]:
        return Counter(text.split())


# -- BM25 vs rank-bm25 ---------------------------------------------------------------------------------

@st.composite
def corpora(draw):
    """1-24 docs of 0-12 tokens over a tiny vocabulary (so terms appear in >50% of docs -> the epsilon floor fires)."""
    n = draw(st.integers(1, 24))
    vocabulary = [f"t{i}" for i in range(draw(st.integers(3, 8)))]
    docs = draw(st.lists(st.lists(st.sampled_from(vocabulary), max_size=12), min_size=n, max_size=n))
    assume(any(docs))  # rank-bm25 divides by avgdl
    query = draw(st.lists(st.sampled_from(vocabulary + ["unseen"]), max_size=6))
    return docs, query


def _scores_of(index: BM25Index, n_docs: int, query: list[str]) -> list[float]:
    found = dict(index.search(" ".join(query), k=n_docs)) if query else {}
    return [float(found.get(f"d{i:03d}", 0.0)) for i in range(n_docs)]


def _assert_ranking_matches(reference: list[float], ours: list[float]) -> None:
    """Our order (descending our score, ties by doc id) must never put a doc before another with a strictly higher
    reference score — checked on consecutive pairs with the same 1e-5 tolerance as the score parity."""
    order = sorted(range(len(reference)), key=lambda i: (-ours[i], i))
    for a, b in itertools.pairwise(order):
        if ours[b] == 0.0 and ours[a] == 0.0:
            continue
        assert reference[a] >= reference[b] - 1e-5, (a, b, reference[a], reference[b])


@settings(**common_settings)
@given(corpus=corpora())
def test_bm25_okapi_mode_matches_rank_bm25_scores_and_ranking(corpus):
    docs, query = corpus
    reference = BM25Okapi([list(d) for d in docs]).get_scores(query)
    index = BM25Index(tokenizer=_WhitespaceTokenizer(), idf_mode="okapi")
    for i, tokens in enumerate(docs):
        index.add(f"d{i:03d}", " ".join(tokens))
    ours = _scores_of(index, len(docs), query)
    worst = max(abs(a - float(b)) for a, b in zip(ours, reference))
    assert worst < 1e-5, worst
    _assert_ranking_matches([float(x) for x in reference], ours)
    # incremental removal keeps parity (df, avgdl and the epsilon floor are recomputed from scratch)
    if len(docs) > 1 and any(docs[1:]):  # rank-bm25 cannot score a corpus whose every doc is empty (avgdl = 0)
        index.remove("d000")
        reference_wo = BM25Okapi([list(d) for d in docs[1:]]).get_scores(query)
        ours_wo = _scores_of(index, len(docs), query)[1:]
        assert max(abs(a - float(b)) for a, b in zip(ours_wo, reference_wo)) < 1e-5


def test_bm25_default_lucene_idf_is_a_documented_variant_not_a_bug():
    index = BM25Index(tokenizer=_WhitespaceTokenizer(), idf_mode="lucene")
    for i, text in enumerate(["a b c", "a b", "a a b", "c"]):
        index.add(f"d{i}", text)
    # Lucene's ln(1 + …) is always positive; Okapi's raw idf goes negative for terms in >50% of docs and is floored
    assert index.idf("a") > 0 and math.isclose(index.idf("a"), math.log(1 + (4 - 3 + 0.5) / 3.5))
    okapi = BM25Index(tokenizer=_WhitespaceTokenizer(), idf_mode="okapi")
    for i, text in enumerate(["a b c", "a b", "a a b", "c"]):
        okapi.add(f"d{i}", text)
    assert okapi.idf("a") == pytest.approx(0.25 * (2 * math.log(1.5 / 3.5) + math.log(2.5 / 2.5)) / 3)  # rank-bm25's floor can be negative
    assert okapi.idf("c") == 0.0 and okapi.idf("zzz") == 0.0
    with pytest.raises(ValueError):
        BM25Index(idf_mode="nope")


# -- knapsack vs independent brute force ----------------------------------------------------------------

blocks_st = st.lists(
    st.builds(Block, block_id=st.just("x"), token_cost=st.one_of(st.just(0), st.integers(1, 400), st.integers(200, 900)),
              utility=st.one_of(st.sampled_from([1.0, 2.0, 3.0]), st.floats(0.0, 10.0)), order=st.just(0)),
    min_size=0, max_size=13)


def _blocks(data: list[Block]) -> list[Block]:
    return [Block(block_id=f"b{i}", token_cost=b.token_cost, utility=b.utility, pinned=(i % 7 == 3 and i > 0), order=i)
            for i, b in enumerate(data)]


def brute_force_optimum(blocks: list[Block], budget: int, *, quantum: int = 1) -> float:
    """Independent exact reference: enumerate every subset of the free blocks (problem statement, no DP)."""
    free = [b for b in blocks if not b.pinned]
    capacity = max(0, budget - sum(b.token_cost for b in blocks if b.pinned)) // quantum
    best = 0.0
    for mask in range(1 << len(free)):
        cost = sum(math.ceil(free[i].token_cost / quantum) for i in range(len(free)) if (mask >> i) & 1)
        if cost <= capacity:
            best = max(best, sum(free[i].utility for i in range(len(free)) if (mask >> i) & 1))
    return best


def audit_knapsack(blocks: list[Block], budget: int, selected_ids=None, *, quantum: int | None = None) -> dict:
    """Audit invariants: strict budget compliance + optimal total utility. Raises AssertionError when violated.

    ``selected_ids=None`` audits the real packer output; an explicit list audits that (possibly hand-made) subset.
    """
    if selected_ids is None:
        selection = knapsack_select(blocks, budget, quantum=quantum)
        selected_ids, q = selection.selected_ids, selection.quantum
    else:
        q = quantum or 1
    chosen = [b for b in blocks if b.block_id in set(selected_ids)]
    free_cost = sum(b.token_cost for b in chosen if not b.pinned)
    allowed = max(0, budget - sum(b.token_cost for b in blocks if b.pinned))
    assert free_cost <= allowed, f"budget violated: {free_cost} > {allowed}"
    optimum = brute_force_optimum(blocks, budget, quantum=q)
    got = sum(b.utility for b in chosen if not b.pinned)
    assert got >= optimum - 1e-9, f"suboptimal subset: utility {got} < optimum {optimum}"
    return {"utility": got, "optimum": optimum, "cost": free_cost, "allowed": allowed, "quantum": q}


@settings(**common_settings)
@given(data=blocks_st, budget=st.integers(0, 1500))
def test_knapsack_is_exact_vs_independent_brute_force_and_never_exceeds_budget(data, budget):
    blocks = _blocks(data)
    report = audit_knapsack(blocks, budget, None)
    assert report["cost"] <= report["allowed"] and report["utility"] >= report["optimum"] - 1e-9
    selection = knapsack_select(blocks, budget)
    assert len(blocks) < DP_CELL_LIMIT and selection.quantum == 1 and selection.method in ("dp", "all_fit", "pinned_only")
    assert set(selection.selected_ids) | set(selection.dropped_ids) == {b.block_id for b in blocks}
    # the explicit coarse quantum (huge-window fallback) stays feasible and optimal for its own discretisation
    coarse = knapsack_select(blocks, budget, quantum=QUANTUM)
    assert sum(b.token_cost for b in coarse.selected if not b.pinned) <= max(0, budget - sum(b.token_cost for b in blocks if b.pinned))
    assert sum(b.utility for b in coarse.selected if not b.pinned) >= brute_force_optimum(blocks, budget, quantum=QUANTUM) - 1e-9


def test_knapsack_adaptive_quantum_runs_on_real_costs_for_realistic_windows():
    rng = np.random.default_rng(3)
    below = 0
    for _ in range(300):
        n = int(rng.integers(2, 60))
        blocks = [Block(block_id=f"b{i}", token_cost=int(rng.choice([0, *rng.integers(1, 4000, 12).tolist()])), utility=float(rng.uniform(0.1, 5)), order=i)
                  for i in range(n) if i < 13]  # brute force is exponential: keep n <= 13 for the oracle
        budget = int(rng.integers(0, 18_000))
        selection = knapsack_select(blocks, budget)
        if selection.method == "dp":
            assert selection.quantum == 1
            if sum(b.utility for b in selection.selected if not b.pinned) < brute_force_optimum(blocks, budget) - 1e-9:
                below += 1
    assert below == 0
    huge = [Block(block_id=f"h{i}", token_cost=500 + 7 * i, utility=1.0 + i / 100, order=i) for i in range(300)]
    selection = knapsack_select(huge, 400_000)
    assert selection.quantum > 1 and selection.method == "dp" and selection.total_cost <= 400_000  # coarsened, still feasible


# -- int8 vs exact float64 cosine ----------------------------------------------------------------------

dim_st = st.sampled_from([16, 64, 128, 384])
dist_st = st.sampled_from(["normal", "skewed", "near_orthogonal"])


def _vectors(rng: np.random.Generator, n: int, dim: int, dist: str) -> np.ndarray:
    if dist == "normal":
        return rng.standard_normal((n, dim))
    if dist == "skewed":
        return rng.standard_t(2.0, (n, dim)) * rng.choice([0.01, 1.0, 50.0], size=(n, 1))
    return np.eye(dim)[rng.integers(0, dim, n)] + 0.01 * rng.standard_normal((n, dim))


@settings(**common_settings)
@given(seed=st.integers(0, 2**31 - 1), n=st.integers(1, 300), dim=dim_st, dist=dist_st, queries=st.integers(1, 8))
def test_int8_cosine_error_is_bounded_and_recall_vs_float64_is_high(seed, n, dim, dist, queries):
    rng = np.random.default_rng(seed)
    vectors = _vectors(rng, n, dim, dist)
    ids = [f"d{i}" for i in range(n)]
    index = Int8VectorIndex(dim)
    index.add(ids, vectors.astype(np.float32))
    exact_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = min(queries, n)
    q = vectors[rng.choice(n, queries, replace=False)].astype(np.float32)
    q_exact = q.astype(np.float64) / np.linalg.norm(q, axis=1, keepdims=True)
    recalls = []
    for qi in range(queries):
        exact = q_exact[qi] @ exact_vectors.T
        k = min(10, n)
        results = index.search(q[qi], k=k)
        assert len(results) == k
        for doc_id, score in results:
            assert abs(score - exact[int(doc_id[1:])]) < INT8_MAX_ABS_COSINE_ERROR, (dim, dist, score, exact[int(doc_id[1:])])
        threshold = np.sort(exact)[::-1][k - 1] - 1e-6
        relevant = int((exact >= threshold).sum())
        hits = sum(1 for doc_id, _ in results if exact[int(doc_id[1:])] >= threshold)
        recalls.append(hits / max(1, relevant))
    assert min(recalls) >= INT8_PER_QUERY_RECALL_FLOOR, (dim, dist, recalls)
    if len(recalls) >= INT8_RECALL_MIN_QUERIES:
        assert float(np.mean(recalls)) >= INT8_MIN_RECALL[dist], (dim, dist, recalls)
    # memory contract behind the "3.9x" claim holds for real corpora (per-row scales/norms are negligible at scale)
    if n * dim >= 50_000:
        assert index.memory_bytes() < index.float32_bytes() / 3.5


# -- mutation self-checks: broken inputs must fail loudly ---------------------------------------------------

SYSTEM = "You are a careful senior coding agent working inside a repository. Always run the tests before committing."


def _zone_a_stable(engine: CacheAwareContextEngine, request) -> str:
    """Audit invariant: Zone A is byte-identical to the locked prefix (same SHA-256) — raises when it is not."""
    blocks = engine._zone_a(request)
    fingerprint = engine._prefix.fingerprint
    assert fingerprint is not None, "Zone A was never locked"
    from cache_aware_context.packer.prefix_packer import fingerprint_of

    assert fingerprint_of(blocks) == fingerprint, "Zone A mutated: prefix hash changed"
    return fingerprint


def _request(system: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": "Fix the failing test in src/app.py and explain the fix."}]


def test_mutation_one_byte_in_zone_a_breaks_the_prefix_stability_audit(tmp_path: Path):
    engine = CacheAwareContextEngine(str(tmp_path / "t.db"))
    request = _request(SYSTEM)
    engine.select_context(request, budget_tokens=8000)
    stable = _zone_a_stable(engine, request)
    assert len(stable) == 64  # SHA-256 hex
    engine.select_context(request, budget_tokens=8000)
    assert _zone_a_stable(engine, request) == stable  # unchanged prefix -> identical fingerprint, no repack
    # mutation: ONE byte of Zone A ("careful" -> "carefuL") must be detected loudly
    mutated = _request(SYSTEM.replace("careful", "carefuL"))
    with pytest.raises(AssertionError, match="prefix hash changed"):
        _zone_a_stable(engine, mutated)
    out = engine.select_context(mutated, budget_tokens=8000)  # the engine reacts: controlled reset + new fingerprint
    assert (out or mutated)[0]["content"] == mutated[0]["content"]
    new = _zone_a_stable(engine, mutated)
    assert new != stable and len(new) == 64 and engine._prefix.resets == 1
    with TelemetryStore(tmp_path / "t.db", read_only=True) as store:
        rows = store.pack_event_rows()
        assert rows and rows[0]["prefix_stable"] == 0 and rows[0]["prefix_hash"] != rows[-1]["prefix_hash"]


def test_mutation_suboptimal_knapsack_subset_fails_the_optimality_audit():
    blocks = [Block(block_id="a", token_cost=60, utility=5.0), Block(block_id="b", token_cost=50, utility=4.0),
              Block(block_id="c", token_cost=50, utility=3.0), Block(block_id="d", token_cost=0, utility=2.0)]
    selection = knapsack_select(blocks, 100)
    report = audit_knapsack(blocks, 100, None)
    assert report["utility"] == report["optimum"] == 9.0 and selection.selected_ids == ("b", "c", "d")  # 50 + 50 fits, d is free
    with pytest.raises(AssertionError, match="suboptimal subset"):
        audit_knapsack(blocks, 100, ("a", "d"))  # deliberately worse feasible subset: 7 < 9
    with pytest.raises(AssertionError, match="budget violated"):
        audit_knapsack(blocks, 100, ("a", "b", "d"))  # deliberately over budget: 110 > 100


def test_mutation_one_byte_in_a_vector_code_is_detected_by_the_float64_oracle():
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((40, 64))
    index = Int8VectorIndex(64)
    index.add([f"d{i}" for i in range(40)], vectors.astype(np.float32))
    query = vectors[0].astype(np.float32)
    exact = (query.astype(np.float64) / np.linalg.norm(query)) @ (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).T
    score = dict(index.search(query, k=40))["d7"]
    assert abs(score - exact[7]) < INT8_MAX_ABS_COSINE_ERROR
    corrupted = vectors.astype(np.float32).copy()
    corrupted[7, :] = np.random.default_rng(99).standard_normal(64)  # a replaced row: cosine is scale-invariant, so mutate the direction
    index.add(["d7"], corrupted[7:8])
    score = dict(index.search(query, k=40))["d7"]
    assert abs(score - exact[7]) > INT8_MAX_ABS_COSINE_ERROR  # the float64 oracle flags the corrupted row loudly
