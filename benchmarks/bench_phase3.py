"""Reproducible Phase 3 benchmark: prefix-stable packing vs naive context rewriting / sliding window.

    .venv/Scripts/python.exe benchmarks/bench_phase3.py --sessions 40 --out docs/BENCHMARKS_PHASE3.md

Simulates multi-turn coding / debugging sessions (20-40 turns each: user + assistant + tool outputs, big
tracebacks, retrieved snippets; some sessions contain a dead-end debug branch or an injected tool-call
loop) and feeds the SAME turn stream to three request builders:

- ``naive-rewrite``  — the system prompt is re-rendered every turn (status line with turn number / time) and
                       the oldest messages are dropped on overflow (what many agent frameworks do).
- ``sliding-window`` — static system prompt; on overflow the oldest dynamic messages are dropped.
- ``cache-aware``    — the real ``CacheAwareContextEngine``: Zone A locked (SHA-256), 0/1-knapsack stubbing of
                       the dynamic suffix, dead-end DAG pruning, loop guardrail steering.

Provider cache model: the longest byte-identical leading run of messages shared with the *previous*
request is a cache hit (block granularity); everything after it is uncached. Costs use the published
GLM cache-read price of ~1/5.4 of the uncached input price. Deterministic (seeded), no network.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import platform
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
try:
    import numpy  # noqa: F401  (runtime parity: the engine's package imports numpy lazily elsewhere)
    from cache_aware_context.packer.prefix_packer import estimate_tokens
    from cache_aware_context.plugin.cache_aware_engine import CacheAwareContextEngine, _message_cost
except ImportError:  # checkout without an editable install
    sys.path.insert(0, str(REPO / "src"))
    from cache_aware_context.packer.prefix_packer import estimate_tokens
    from cache_aware_context.plugin.cache_aware_engine import CacheAwareContextEngine, _message_cost

CACHE_READ_PRICE_RATIO = 5.4      # GLM cache read ~ 1/5.4 of the uncached input price
WINDOW_TOKENS = 24_000            # model context window the engine is given
SYSTEM_PROMPT = "You are Hermes, a coding agent. Follow AGENTS.md. Tools: terminal, read_file, edit. " + "Rules. " * 60
REPO_MAP = "Repository map:\n" + "\n".join(f"- src/pkg/module_{i}.py: handles {w}" for i, w in enumerate(
    ("parsing", "storage", "retrieval", "packing", "guardrail", "telemetry", "cli", "tests", "benchmarks", "docs"), 1))
WORDS = ("cache", "prefix", "suffix", "knapsack", "budget", "token", "tool", "result", "traceback", "error", "test", "fix", "refactor",
         "sqlite", "wal", "int8", "vector", "bm25", "rrf", "dag", "lesson", "guardrail", "loop", "steering", "retrieval", "chunk")
TRACEBACK = 'Traceback (most recent call last):\n  File "src/pkg/module.py", line {n}, in run\n    value = table[key]\nKeyError: \'{key}\''
TOOLS = ("terminal", "read_file", "edit", "terminal", "terminal")


def _text(rng: random.Random, tokens: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(tokens)) + "\n"


def _tool_call(name, args, call_id):
    import json
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def generate_session(rng: random.Random):
    """Returns (turns, has_dead_end, has_loop); each turn is a list of new messages appended that turn.
    Normal calls are unique (serial in the args) so only the injected loop repeats a call."""
    n_turns = rng.randint(20, 40)
    has_dead_end = rng.random() < 0.25
    has_loop = rng.random() < 0.15
    dead_end_turn = rng.randint(4, n_turns - 6) if has_dead_end else -1
    loop_turn = rng.randint(4, n_turns - 6) if has_loop else -1
    turns = []
    serial = 0
    for t in range(n_turns):
        messages = [{"role": "user", "content": _text(rng, rng.randint(80, 200))}]
        for k in range(rng.randint(1, 4)):
            if rng.random() < 0.3:  # retrieved snippet
                messages.append({"role": "assistant", "content": "[snippet] " + _text(rng, rng.randint(150, 400))})
                continue
            serial += 1
            name = rng.choice(TOOLS)
            args = {"command": f"run {serial} " + _text(rng, rng.randint(5, 25)).strip()} if name == "terminal" else {"path": f"src/pkg/module_{k}.py", "serial": serial}
            call_id = f"c{t}_{k}_{serial}"
            messages.append({"role": "assistant", "content": None, "tool_calls": [_tool_call(name, args, call_id)]})
            messages.append({"role": "tool", "tool_call_id": call_id, "content": _text(rng, rng.randint(200, 600))})
        if t == dead_end_turn:  # 3-5 consecutive failing calls with big tracebacks, state unchanged
            for j in range(rng.randint(3, 5)):
                call_id = f"c{t}_dead{j}"
                messages.append({"role": "assistant", "content": None, "tool_calls": [_tool_call("terminal", {"command": f"pytest -q -k case{j}"}, call_id)]})
                messages.append({"role": "tool", "tool_call_id": call_id, "content": '{"error": "' + TRACEBACK.format(n=j, key=f"k{j}") + '", "output": "' + _text(rng, 400) + TRACEBACK.format(n=j, key=f"k{j}") + '"}'})
        if t == loop_turn:  # 4-6 identical calls
            for j in range(rng.randint(4, 6)):
                call_id = f"c{t}_loop{j}"
                messages.append({"role": "assistant", "content": None, "tool_calls": [_tool_call("terminal", {"command": "pytest -q"}, call_id)]})
                messages.append({"role": "tool", "tool_call_id": call_id, "content": _text(rng, 300)})
        messages.append({"role": "assistant", "content": _text(rng, rng.randint(100, 300))})
        turns.append(messages)
    return turns, has_dead_end, has_loop


# -- request builders --------------------------------------------------------------------------------

def zone_a(render_turn: int | None) -> list[dict]:
    system = SYSTEM_PROMPT + (f"\n[status] turn {render_turn} · {dt.datetime(2026, 1, 1, 9, render_turn % 60):%H:%M}" if render_turn is not None else "")
    return [{"role": "system", "content": system}, {"role": "system", "content": REPO_MAP}]


def sliding_window_body(body: list[dict], budget: int) -> list[dict]:
    """Naive sliding window: drop the oldest dynamic messages until the body fits the budget."""
    request = list(body)
    while sum(_message_cost(m) for m in request) > budget and len(request) > 1:
        del request[0]
    return request


def cache_metrics(current: list[dict], previous: list[dict] | None) -> tuple[int, int]:
    """(prompt_tokens, cached_tokens) under the longest-identical-leading-run cache model."""
    prompt = sum(_message_cost(m) for m in current)
    cached = 0
    if previous:
        for a, b in zip(current, previous):
            if a.get("role") != b.get("role") or a.get("content") != b.get("content") or a.get("tool_calls") != b.get("tool_calls") or a.get("tool_call_id") != b.get("tool_call_id"):
                break
            cached += _message_cost(a)
    return prompt, cached


def run_session(turns, variant: str, *, db_path: Path | None, budget_fraction: float = 0.75, reserve: int = 4096):
    """Run one session through a builder; returns per-turn (prompt, cached, prefix_stable, latency_ms, triggered)."""
    budget = int(WINDOW_TOKENS * budget_fraction) - reserve
    engine = CacheAwareContextEngine(db_path, reserve_tokens=reserve) if variant == "cache-aware" else None
    if engine is not None:
        engine.context_length = WINDOW_TOKENS
        engine.threshold_tokens = int(WINDOW_TOKENS * budget_fraction)
        engine.on_session_start(f"bench-{variant}", hermes_home=str(db_path.parent if db_path else "/tmp"), platform="cli", model="glm-5.4")
    previous, previous_prefix = None, None
    history: list[dict] = zone_a(None)  # every variant starts from the same Zone A system messages
    rows = []
    for t, new_messages in enumerate(turns):
        history.extend(new_messages)
        started = time.perf_counter()
        if engine is not None:
            out = engine.select_context(list(history), budget_tokens=WINDOW_TOKENS)
            request = history if out is None else out
        else:
            if variant == "naive-rewrite":  # the framework re-renders the system prompt every turn
                history[0] = zone_a(t)[0]
            prefix = history[:2]
            request = prefix + sliding_window_body(history[2:], budget - sum(_message_cost(m) for m in prefix))
        latency = (time.perf_counter() - started) * 1000.0
        prefix_sha = hashlib.sha256("".join(m.get("content", "") or "" for m in request[:2]).encode()).hexdigest()
        p, c = cache_metrics(request, previous)
        stable = (prefix_sha == previous_prefix) if previous is not None else None
        rows.append((p, c, stable, latency, bool(engine is not None and engine._last_decision and engine._last_decision.triggered)))
        previous, previous_prefix = request, prefix_sha
    status = engine.get_status()["packer"] if engine is not None else {}
    if engine is not None:
        engine.close()
    return rows, status


def aggregate(rows):
    prompt = sum(r[0] for r in rows)
    cached = sum(r[1] for r in rows)
    stabilities = [r[2] for r in rows if r[2] is not None]
    latencies = sorted(r[3] for r in rows)
    return {
        "prompt": prompt, "cached": cached, "uncached": prompt - cached,
        "hit": cached / prompt if prompt else 0.0,
        "stability": (sum(stabilities) / len(stabilities)) if stabilities else 0.0,
        "p50": statistics.median(latencies) if latencies else 0.0,
        "p95": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=int, default=40)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", default=str(REPO / "docs" / "BENCHMARKS_PHASE3.md"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    sessions = [generate_session(rng) for _ in range(args.sessions)]
    variants = ("naive-rewrite", "sliding-window", "cache-aware")
    results: dict[str, list] = {v: [] for v in variants}
    pruned_tokens = lessons = interventions = 0
    tp = fp = fn = tn = 0
    with tempfile.TemporaryDirectory(prefix="cac-bench3-") as tmp:
        for index, (turns, has_dead_end, has_loop) in enumerate(sessions):
            cache_aware_rows, status = run_session(turns, "cache-aware", db_path=Path(tmp) / f"s{index}.db")
            pruned_tokens += status.get("pruned_tokens", 0)
            lessons += len(status.get("lessons", []))
            interventions += sum(1 for r in cache_aware_rows if r[4])
            # guardrail accuracy at session level: triggered at least once iff a loop was injected
            triggered = any(r[4] for r in cache_aware_rows)
            tp += triggered and has_loop
            fp += triggered and not has_loop
            fn += (not triggered) and has_loop
            tn += (not triggered) and not has_loop
            results["cache-aware"].extend(cache_aware_rows)
            for variant in ("naive-rewrite", "sliding-window"):
                rows, _ = run_session(turns, variant, db_path=None)
                results[variant].extend(rows)
    metrics = {v: aggregate(results[v]) for v in variants}
    baseline_cost = {v: m["uncached"] + m["cached"] / CACHE_READ_PRICE_RATIO for v, m in metrics.items()}
    base_naive = baseline_cost["naive-rewrite"]

    meta = {"generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "seed": args.seed, "python": platform.python_version(),
            "numpy": getattr(numpy, "__version__", "?"), "platform": platform.platform()}
    lines = [
        "# Phase 3 benchmarks — prefix-stable packing vs naive rewriting",
        "",
        f"Generated `{meta['generated']}` by `benchmarks/bench_phase3.py` (seed {meta['seed']}), Python {meta['python']}, "
        f"numpy {meta['numpy']}, {meta['platform']}. {args.sessions} simulated coding/debug sessions "
        f"({sum(len(s[0]) for s in sessions)} turns, 20-40 turns each, 25 % with a dead-end debug branch, 15 % with an injected "
        f"tool-call loop), model window {WINDOW_TOKENS:,} tokens, compressor threshold 75 %, completion reserve 4,096. "
        f"Cache model: longest byte-identical leading run of messages vs the previous request; cached input priced at "
        f"1/{CACHE_READ_PRICE_RATIO} of uncached (GLM cache-read ratio).",
        "",
        "| Variant | Prefix stability | Prompt-cache hit | Uncached tokens | Cost vs naive-rewrite | Pack latency p50 / p95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"naive-rewrite": "naive-rewrite (re-rendered system prompt + head drop)", "sliding-window": "sliding-window (static prefix + head drop)",
              "cache-aware": "cache-aware (Zone A lock + 0/1 knapsack + DAG pruning + guardrail)"}
    for v in variants:
        m = metrics[v]
        lines.append(f"| {labels[v]} | {m['stability'] * 100:.1f} % | {m['hit'] * 100:.1f} % | {m['uncached']:,} | "
                     f"{baseline_cost[v] / base_naive * 100:.1f} % | {m['p50']:.2f} / {m['p95']:.2f} ms |")
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    lines += [
        "",
        "Cache-aware engine detail:",
        "",
        f"- Dead-end branches collapsed into lesson nodes: **{lessons}** — **{pruned_tokens:,} tokens** of failed-tool traceback evicted "
        f"from dynamic suffixes (Zone A untouched).",
        f"- Loop guardrail: **{interventions}** steering messages injected; session-level trigger accuracy against injected loops: "
        f"precision **{precision * 100:.1f} %**, recall **{recall * 100:.1f} %** (TP {tp}, FP {fp}, FN {fn}, TN {tn}).",
        f"- Cost reduction vs naive-rewrite: **{(1 - baseline_cost['cache-aware'] / base_naive) * 100:.1f} %**; vs sliding-window: "
        f"**{(1 - baseline_cost['cache-aware'] / baseline_cost['sliding-window']) * 100:.1f} %** (uncached input + cached reads / {CACHE_READ_PRICE_RATIO}).",
        "- Pack latency is the wall time of `select_context()` (DAG update + dead-end detection + guardrail + knapsack + telemetry write) "
        "for the cache-aware engine and of the drop loop for the baselines; the engine returns `None` (no work beyond the DAG/guardrail "
        "pass) whenever nothing needs changing.",
        "- Token counts use the engine's deterministic ~4 chars/token estimator; the cache model is exact-prefix at message granularity, "
        "which is what providers do (minus their internal block rounding).",
        "",
    ]
    markdown = "\n".join(lines)
    if not args.quiet:
        print(markdown)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
