# External Independent Audit

**No self-grading.** Every claim below is proven against something this repository did *not* write: the `rank-bm25`
package, brute-force enumeration written from the problem statement, exact `float64` NumPy cosine, the public BEIR
`scifact` collection with human relevance judgments, and `tiktoken`'s real BPE tokenizer. Reproduce with:

```bash
pip install -e .[audit]                                                   # hypothesis, rank-bm25, tiktoken (dev-only)
python -m pytest tests/test_external_oracles.py                           # differential + property-based + mutation checks
python benchmarks/bench_external_ir.py --out docs/audit/external_ir.json  # BEIR scifact (cached outside the repo)
python benchmarks/bench_real_replay.py --out docs/audit/replay.json       # tiktoken cl100k_base replay of the engine
```

Metrics only are stored under `docs/audit/` (no dataset content). The audit found **three real defects**, all fixed in the
same change set and now guarded by the oracle tests.

## 1. What is externally verified

| Component | External oracle | Result |
|---|---|---|
| BM25 scoring (`idf_mode="okapi"`) | `rank_bm25.BM25Okapi`, 300 randomized corpora (hypothesis): tiny vocabularies so terms appear in >50 % of docs (epsilon idf floor), duplicate terms, empty documents, unknown query terms, incremental removal | **exact parity**: max abs score difference `2.8e-17` on the smoke corpus, asserted `< 1e-5` everywhere; ranking order identical within the same tolerance |
| BM25 default (`idf_mode="lucene"`) | documented variant (`ln(1 + …)`, always positive) — **not** a bug, but not score-identical to Okapi; its IR quality is verified on BEIR below instead | nDCG@10 67.9 vs 68.1 (Okapi) — equivalent |
| 0/1 knapsack (`knapsack_select`) | independent brute-force over every subset, 300 hypothesis examples + 3 000 random instances: zero-weight blocks, tight ties, pinned blocks, budgets 0…1 500 | **100 % optimal** utility (`< 1e-9`), **0 budget violations**; huge windows coarsen the quantum (300 blocks × 400 k → quantum 60) and stay feasible |
| Int8 quantisation | exact `float64` cosine, 100 hypothesis examples × up to 300 vectors × dims 16–384 × {normal, skewed, near-orthogonal} | max abs cosine error **0.0089** (bound asserted 0.02); Recall@10 vs exact (aggregate): normal 0.985–0.996, skewed 0.975–0.994, **near-orthogonal 0.82–0.91** (near-ties reorder). Floors asserted by the property: every query ≥ 0.50, and the mean over ≥ 3 queries normal ≥ 0.90 / skewed ≥ 0.75 / near-orthogonal ≥ 0.60 — hypothesis found single-query cases down to 0.70–0.80 on heavy-tailed near-duplicate rows, where a 1-query Recall@10 is a 0.1-granular estimate (near-ties legitimately reorder); memory 3.9× smaller than float32 at scale |
| Zone A prefix lock | independent SHA-256 rebuilt from the raw bytes with the documented recipe; `tiktoken` replay of a 21-message debugging session; one-byte mutation | fingerprint identical on every turn and equal to the oracle; **one byte flipped → fingerprint changes, controlled reset, `prefix_stable = 0`** logged |
| Mutation self-checks | deliberately broken inputs | suboptimal subset → `suboptimal subset` assertion; over-budget subset → `budget violated`; corrupted vector row → float64 oracle error above bound; all **fail loudly** by design |

## 2. Public IR benchmark — BEIR `scifact` (5 183 abstracts, 300 human-judged queries, 339 relevant pairs)

Same token stream for every BM25 run (our tokenizer), so `bm25_okapi` vs `rank_bm25` isolates the scoring formula.

| Run | nDCG@10 | MRR@10 | Recall@10 |
|---|---|---|---|
| our BM25 (`lucene`, default) | **67.9** | 64.7 | 79.9 |
| our BM25 (`okapi` mode) | 68.1 | 64.6 | 80.9 |
| `rank_bm25.BM25Okapi` (external) | 68.1 | 64.6 | 80.9 |
| our int8 vector index | 34.7 | 32.4 | 45.3 |
| our float32 index | 34.9 | 32.4 | 45.6 |
| exact float64 cosine (oracle) | 34.9 | 32.4 | 45.6 |
| hybrid RRF (BM25 + int8, equal weights) | 52.7 | 49.0 | 66.6 |
| hybrid RRF (BM25 + float64, equal weights) | 52.7 | 49.0 | 66.6 |
| hybrid RRF (vector weight 0.5) | 56.9 | 52.8 | 72.3 |
| hybrid RRF (vector weight 0.25) | 60.8 | 56.2 | 77.5 |

* **Top-10 agreement** of our Okapi mode with `rank_bm25`: **100 % of queries**. The published BEIR BM25 reference for scifact is
  nDCG@10 ≈ 0.665 — our 0.679/0.681 is in line with it.
* Embedder for this run: `HashedNgramEmbedder` (zero-dependency default; no embedding server was running). **Its ceiling is
  honest and low**: it is lexical hashing, not neural semantics — nDCG@10 34.7. The int8 index costs only **0.2 nDCG points**
  against exact float64 (34.7 vs 34.9), i.e. quantisation is not the bottleneck.
* **Hybrid RRF underperforms pure BM25 with this embedder** (52.7 vs 67.9) and no weighting fixes it (60.8 at 0.25). This is a
  real finding, so the default search mode is now **embedder-aware**: `bm25` for `HashedNgramEmbedder`, `hybrid` for neural
  embedders (`recommended_mode()` in `retrieval/hybrid.py`; the HUD / CLI report the effective mode). With a neural embedder
  (`--embed-url http://127.0.0.1:11434 --embed-model <model>`) the same benchmark measures the real hybrid gain.
* Latency on this corpus (single thread, laptop): our BM25 search **1.19 ms/query**, `rank_bm25` 10.71 ms, int8 vector 2.64 ms.

## 3. Real BPE tokenisation replay — `tiktoken cl100k_base`

Synthetic but realistic 21-message debugging session (3 330-token system prompt, big code reads, three identical failing
pytest runs, dead-end reads, fix). The engine was driven twice per window: once with the real BPE counter as its planner,
once with the production ~4 chars/token heuristic.

Heuristic drift (`estimate_tokens` vs BPE, 18 messages ≥ 20 tokens): **median −4.8 %, p90 |error| 28.3 %, worst 51.9 %,
underestimates 61 % of messages** (dense code is where len/4 is wrong).

| Window | Dynamic budget (0.75·w − 4 096) | Planner | Zone A SHA-256 stable | in (BPE) | out (BPE) | saved | turns over budget (true BPE) | pass-through turns |
|---|---|---|---|---|---|---|---|---|
| 2 000 | 0 | BPE | ✅ | 10 298 | 10 298 | 0 | 9 (worst +8 298) | 10 / 10 |
| 4 000 | 0 | BPE | ✅ | 10 298 | 10 298 | 0 | 9 (worst +6 298) | 10 / 10 |
| 8 000 | 1 904 | BPE | ✅ | 10 298 | 571 | 9 727 | 0 | 1 / 10 |
| 16 000 | 7 904 | BPE | ✅ | 10 298 | 5 992 | 4 306 | 0 | 7 / 10 |
| 16 000 | 7 904 | heuristic | ✅ | 10 298 | 3 666 | 6 632 | 0 | 8 / 10 |

## 4. Defects the audit found (fixed here)

1. **Knapsack lost up to a whole small budget.** The DP ran on a fixed 32-token quantum with `capacity = remaining // 32`:
   any remaining budget below 32 tokens became *zero* capacity (everything dropped, worst relative loss **100 %**), and
   zero-cost blocks were charged one quantum. Over 3 000 random instances the old packer was below the real-cost optimum in
   **36.4 %** of cases. Fix: adaptive quantum (`items × remaining ≤ 2 M cells → quantum 1`, i.e. the exact real-cost DP;
   coarser only for huge windows) and free zero-cost blocks. Now **0 / 3 000** suboptimal, 0 infeasible.
2. **Hybrid retrieval hurt quality with the zero-dependency embedder** (52.7 vs 67.9 nDCG@10). Fix: embedder-aware default mode
   (see §2); `hybrid` stays available explicitly and is the default for neural embedders.
3. **Small windows are inert by design — now documented and measured.** With the 4 096-token completion reserve, any model
   window ≤ 5 461 tokens yields a dynamic budget of 0 and the engine passes the request through untouched (the 2 k/4 k rows:
   +8 298 tokens over budget). The heuristic planner never produced a *true* BPE overflow in packed scenarios — the 25 %
   margin + reserve absorb the −4.8 % median drift — but it does **under-estimate dense code by up to 52 %** per message.

## 5. Known real-world limitations (not fixed, by design or scope)

* `HashedNgramEmbedder` has no semantics: use an Ollama / OpenAI-compatible embedding server for real hybrid gains.
* int8 reorders **near-ties** (cosine differences below ~0.01): irrelevant for RRF fusion, relevant for raw top-1 parity.
* Beyond `DP_CELL_LIMIT` (2 M cells) the packer falls back to a density greedy — feasible, not provably optimal.
* The HUD and telemetry count tokens in the planner's unit (heuristic in production); the drift table above is the conversion.
* `scifact` is short scientific text; long-code retrieval quality was not benchmarked against a public qrel set.
