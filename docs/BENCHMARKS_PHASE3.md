# Phase 3 benchmarks — prefix-stable packing vs naive rewriting

Generated `2026-12-30 19:54` by `benchmarks/bench_phase3.py` (seed 11), Python 3.14.9, numpy 2.5.5, Windows-11-10.0.22621-SP0. 40 simulated coding/debug sessions (1209 turns, 20-40 turns each, 25 % with a dead-end debug branch, 15 % with an injected tool-call loop), model window 24,000 tokens, compressor threshold 75 %, completion reserve 4,096. Cache model: longest byte-identical leading run of messages vs the previous request; cached input priced at 1/5.4 of uncached (GLM cache-read ratio).

| Variant | Prefix stability | Prompt-cache hit | Uncached tokens | Cost vs naive-rewrite | Pack latency p50 / p95 |
|---|---:|---:|---:|---:|---:|
| naive-rewrite (re-rendered system prompt + head drop) | 0.0 % | 0.0 % | 14,962,463 | 100.0 % | 1.61 / 8.18 ms |
| sliding-window (static prefix + head drop) | 100.0 % | 10.3 % | 13,419,158 | 91.6 % | 1.60 / 8.26 ms |
| cache-aware (Zone A lock + 0/1 knapsack + DAG pruning + guardrail) | 100.0 % | 69.1 % | 3,718,819 | 35.2 % | 1.28 / 2.66 ms |

Cache-aware engine detail:

- Dead-end branches collapsed into lesson nodes: **17** — **46,231 tokens** of failed-tool traceback evicted from dynamic suffixes (Zone A untouched).
- Loop guardrail: **22** steering messages injected; session-level trigger accuracy against injected loops: precision **100.0 %**, recall **100.0 %** (TP 3, FP 0, FN 0, TN 37).
- Cost reduction vs naive-rewrite: **64.8 %**; vs sliding-window: **61.6 %** (uncached input + cached reads / 5.4).
- Pack latency is the wall time of `select_context()` (DAG update + dead-end detection + guardrail + knapsack + telemetry write) for the cache-aware engine and of the drop loop for the baselines; the engine returns `None` (no work beyond the DAG/guardrail pass) whenever nothing needs changing.
- Token counts use the engine's deterministic ~4 chars/token estimator; the cache model is exact-prefix at message granularity, which is what providers do (minus their internal block rounding).
