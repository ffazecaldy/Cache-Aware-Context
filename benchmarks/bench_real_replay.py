"""Real BPE tokenization replay audit — ``CacheAwareContextEngine`` under **tiktoken ``cl100k_base``** exact counts.

The production engine prices every message with the deterministic ~4 chars/token heuristic (zero dependencies). This
audit injects the real BPE counter into the engine and replays realistic long coding/debug transcripts (overflow, repeated
tool errors, dead-end tracebacks — synthetic and deterministic, no private data) to measure:

* **Zone A byte-for-byte SHA-256 stability**: the engine's prefix fingerprint must equal an independent SHA-256 over the
  exact system-message bytes, stay identical while the prefix is untouched, and change on a one-byte mutation;
* **exact BPE tokens** in vs. out of every ``select_context`` call (what pruning/stubbing really saves) and strict budget
  compliance when the planner itself uses the BPE counter;
* **heuristic drift**: ``estimate_tokens`` (len/4) vs. tiktoken per message, and the real failure mode — how often a request
  packed under the heuristic **exceeds** the budget when measured with true BPE counts.

    .venv/Scripts/python.exe benchmarks/bench_real_replay.py [--out docs/audit/replay.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
import tempfile

from cache_aware_context.packer.prefix_packer import estimate_tokens
from cache_aware_context.plugin.cache_aware_engine import CacheAwareContextEngine
from cache_aware_context.telemetry.store import TelemetryStore

SYSTEM = (
    "You are a senior software engineer maintaining a Python package. Rules:\n"
    "- Always read the failing test before touching the implementation.\n"
    "- Prefer the smallest diff that makes the test pass; never rewrite working code.\n"
    "- Run the focused test file after every edit, then the whole suite before committing.\n"
    "- When a tool call fails twice in a row, stop and re-read the error instead of retrying blindly.\n"
    "- Cite file paths and line numbers in the final answer.\n"
) * 3  # ~1.1k tokens: a realistic agent system prompt

USER_TASK = (
    "The CI is red: tests/test_packer.py::test_knapsack_never_exceeds_budget fails on main. Reproduce it locally, "
    "find the root cause in src/cache_aware_context/packer/prefix_packer.py, fix it with the smallest diff, and "
    "explain why the fix is correct. Keep the public API stable."
)


def _code_module(seed: int, lines: int = 260) -> str:
    """A realistic Python module (functions, dataclasses, comments) — code is where len/4 drifts the most."""
    rng = random.Random(seed)
    out = ['"""Generated module: prefix-stable packing helpers."""', "from __future__ import annotations", "import math", "from dataclasses import dataclass", ""]
    for i in range(lines // 8):
        name = f"helper_{i}"
        out += [
            f"def {name}(weights: list[int], capacity: int, *, scale: float = 1.0) -> float:",
            f'    """Compute a scaled density estimate for bucket {i}."""',
            "    if capacity <= 0 or not weights:",
            "        return 0.0",
            "    total = sum(weights)",
            f"    ratio = total / capacity",
            f"    return scale * ratio * {rng.randint(1, 97)} / {rng.randint(1, 97)}",
            "",
            "",
            "@dataclass(frozen=True)",
            f"class Plan{ i }:",
            "    index: int",
            "    cost: int",
            "    utility: float",
            "",
            "    @property",
            "    def density(self) -> float:",
            "        return self.utility / self.cost if self.cost else 0.0",
            "",
        ]
    return "\n".join(out)


def _traceback(seed: int) -> str:
    rng = random.Random(seed)
    return "\n".join([
        "============================= test session starts =============================",
        f"collected {rng.randint(120, 260)} items",
        "tests/test_packer.py F                                                  [100%]",
        "________________________________ test_knapsack ______________________________",
        "    def test_knapsack():",
        "        selection = knapsack_select(items, budget)",
        ">       assert selection.total_cost <= budget",
        f"E       AssertionError: assert {rng.randint(100, 900)} <= {rng.randint(50, 400)}",
        "E        +  where 300 = <Selection>.total_cost",
        "src/cache_aware_context/packer/prefix_packer.py:142: AssertionError",
        "======================== 1 failed, {n} passed in {t:.2f}s ========================".format(n=rng.randint(120, 260), t=rng.random() * 20),
    ])


def build_transcript() -> list[dict]:
    """A realistic long debugging session: read files (big code), 3 identical failing runs, dead-end exploration, fix."""
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_TASK}]
    tool_calls = [
        ("read_file", {"path": "src/cache_aware_context/packer/prefix_packer.py"}),
        ("read_file", {"path": "tests/test_packer.py"}),
        ("terminal", {"command": "python -m pytest tests/test_packer.py -q"}),
        ("terminal", {"command": "python -m pytest tests/test_packer.py -q"}),   # identical retry (loop smell)
        ("terminal", {"command": "python -m pytest tests/test_packer.py -q"}),   # identical retry
        ("read_file", {"path": "docs/ARCHITECTURE.md"}),                         # dead end: not needed for the fix
        ("read_file", {"path": "README.md"}),                                    # dead end
        ("read_file", {"path": "src/cache_aware_context/packer/dag_pruner.py"}),  # dead end (related but not the cause)
        ("terminal", {"command": "git log --oneline -5 -- src/cache_aware_context/packer/prefix_packer.py"}),
    ]
    results = [
        _code_module(1),
        _code_module(2, 140) + "\n\ndef test_knapsack_never_exceeds_budget():\n    assert knapsack_select(items, 400).total_cost <= 400\n",
        _traceback(3), _traceback(3), _traceback(3),
        "# Architecture\n\n" + ("The packer keeps an immutable prefix.\n" * 40),
        "# Cache-Aware Context\n\n" + ("A cache-aware context engine.\n" * 60),
        _code_module(4, 120),
        "abc1234 feat: packer\n9f8e7d6 fix: dp\n0a1b2c3 chore",
    ]
    for i, ((name, args), result) in enumerate(zip(tool_calls, results)):
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": result})
    messages.append({"role": "assistant", "content": "Root cause: the DP compared quantised costs but reported the real cost. Fix: run the DP on real costs (quantum 1) whenever the table fits, and never charge zero-cost blocks. Verified with the brute-force oracle."})
    return messages


def tiktoken_counter():
    try:
        import tiktoken
    except ImportError:
        return None
    encoding = tiktoken.get_encoding("cl100k_base")
    return lambda text: len(encoding.encode(text, disallowed_special=())) if text else 0


def message_tokens(message: dict, count) -> int:
    cost = count(message.get("content") or "")
    for call in message.get("tool_calls") or ():
        function = call.get("function", call)
        cost += count(str(function.get("name", ""))) + count(str(function.get("arguments", ""))) + 4
    return cost


def independent_zone_a_fingerprint(messages: list[dict]) -> str:
    """Independent oracle for the documented Zone A recipe, built only from bytes (no engine code):

    block_id = f"zone-a:{i}:{sha1(role + 0x1f + content)[:16]}"  ->  sha256(block_id + 0x1f + content + 0x1e, ...)
    Any single-byte change in a system message therefore changes the fingerprint.
    """
    digest = hashlib.sha256()
    for i, message in enumerate(messages):
        if message.get("role") != "system":
            break
        content = message.get("content") or ""
        key = hashlib.sha1(str(message["role"]).encode() + b"\x1f" + content.encode("utf-8")).hexdigest()[:16]
        digest.update(f"zone-a:{i}:{key}".encode()); digest.update(b"\x1f"); digest.update(content.encode("utf-8")); digest.update(b"\x1e")
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="write the metrics (no transcript text) as JSON to this path")
    args = parser.parse_args(argv)
    count = tiktoken_counter()
    if count is None:
        print("tiktoken is required for the exact BPE replay: pip install -e .[audit]", file=sys.stderr)
        return 1
    transcript = build_transcript()
    budgets = [2_000, 4_000, 8_000, 16_000]

    # (1) heuristic drift per message under the real BPE counter
    drift = []
    for message in transcript:
        exact = message_tokens(message, count)
        if exact >= 20:
            drift.append((message_tokens(message, estimate_tokens) - exact) / exact)   # the engine's own cost recipe, heuristic counter
    drift.sort()
    report: dict = {"transcript_messages": len(transcript), "transcript_tokens_bpe": sum(message_tokens(m, count) for m in transcript),
                    "heuristic_drift": {"messages": len(drift), "median_rel_error": round(100 * drift[len(drift) // 2], 1),
                                        "p90_abs_rel_error": round(100 * sorted(abs(d) for d in drift)[int(len(drift) * 0.9)], 1),
                                        "worst_abs_rel_error": round(100 * max(abs(d) for d in drift), 1),
                                        "underestimates_fraction": round(sum(1 for d in drift if d < 0) / len(drift), 3)}, "scenarios": []}
    zone_a_ref = independent_zone_a_fingerprint(transcript)

    for budget in budgets:
        for label, counter in (("bpe_planner", count), ("heuristic_planner", None)):
            tmp = tempfile.mkdtemp(prefix="cac-replay-")  # the engine keeps its store open: cleanup is best-effort on Windows
            if True:
                engine = CacheAwareContextEngine(str(Path(tmp) / "t.db"), token_counter=counter)
                fingerprints, rows = [], []
                # replay turn by turn like a real session: the request grows after every tool result
                for end in range(2, len(transcript) + 1, 2):
                    request = transcript[:end]
                    out = engine.select_context(request, budget_tokens=budget)
                    packed = request if out is None else out
                    fingerprints.append(engine._prefix.fingerprint or "")
                    rows.append({"turn": end // 2, "tokens_in_bpe": sum(message_tokens(m, count) for m in request),
                                 "tokens_out_bpe": sum(message_tokens(m, count) for m in packed),
                                 "tokens_out_planner": sum(message_tokens(m, counter or estimate_tokens) for m in packed) if counter else sum(engine._message_cost(m) for m in packed),
                                 "pass_through": out is None})
                with TelemetryStore(Path(tmp) / "t.db", read_only=True) as store:
                    events = store.pack_event_rows()
                stable = all(fp == zone_a_ref for fp in fingerprints) and all(e["prefix_stable"] == 1 for e in events)
                dynamic_budget = engine._budget(budget)
                over = [r for r in rows if r["tokens_out_bpe"] > budget]
                report["scenarios"].append({
                    "budget": budget, "dynamic_budget_tokens": dynamic_budget, "planner": label, "turns": len(rows), "zone_a_sha256_matches_independent_oracle": stable,
                    "zone_a_stable_all_turns": stable, "final_tokens_in_bpe": rows[-1]["tokens_in_bpe"], "final_tokens_out_bpe": rows[-1]["tokens_out_bpe"],
                    "tokens_saved_bpe": rows[-1]["tokens_in_bpe"] - rows[-1]["tokens_out_bpe"],
                    "turns_over_budget_measured_in_bpe": len(over), "worst_overflow_tokens": max((r["tokens_out_bpe"] - budget for r in over), default=0),
                    "pass_through_turns": sum(1 for r in rows if r["pass_through"]),
                    "dead_ends_pruned_total": sum(int(e["dead_ends_pruned"] or 0) for e in events),
                    "guardrail_interventions": sum(1 for e in events if int(e["guardrail_triggered"] or 0)),
                })
                for closer in (getattr(engine, "_store", None), getattr(engine, "store", None)):
                    if closer is not None and hasattr(closer, "close"):
                        try:
                            closer.close()
                        except Exception:
                            pass
                shutil.rmtree(tmp, ignore_errors=True)
                if label == "bpe_planner" and budget == budgets[0]:
                    # one-byte mutation of Zone A must change the fingerprint the engine reports
                    mutated = [dict(transcript[0]), *transcript[1:]]
                    mutated[0]["content"] = mutated[0]["content"].replace("senior", "SenioR", 1)
                    engine.select_context(mutated, budget_tokens=budget)
                    report["zone_a_one_byte_mutation_detected"] = (engine._prefix.fingerprint != zone_a_ref) and engine._prefix.resets >= 1

    report["known_failure_modes"] = [
        "budget_tokens=0 (unknown model window) -> pass-through: the engine cannot pack without a window; tokens_out == tokens_in",
        "repeated identical tool outputs are stubbed only when their DAG branch is a dead end; a loop that is still 'live' relies on the guardrail notice, not on pruning",
        "the len/4 heuristic under-estimates dense code (see heuristic_drift.underestimates_fraction); the HUD reports tokens in the planner's own unit",
    ]
    print(f"\n### tiktoken cl100k_base replay — {report['transcript_messages']} messages, {report['transcript_tokens_bpe']:,} BPE tokens\n")
    print(f"Heuristic drift (estimate_tokens vs BPE, {report['heuristic_drift']['messages']} messages): median {report['heuristic_drift']['median_rel_error']:+.1f}%, "
          f"p90 |error| {report['heuristic_drift']['p90_abs_rel_error']:.1f}%, worst {report['heuristic_drift']['worst_abs_rel_error']:.1f}%, "
          f"underestimates {100 * report['heuristic_drift']['underestimates_fraction']:.0f}% of messages\n")
    print("| Window | Dynamic budget | Planner | Zone A SHA-256 stable | in (BPE) | out (BPE) | saved | turns over budget (true BPE) | worst overflow | pass-through | dead-ends pruned |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for s in report["scenarios"]:
        print(f"| {s['budget']:,} | {s['dynamic_budget_tokens']:,} | `{s['planner']}` | {'✅' if s['zone_a_sha256_matches_independent_oracle'] else '❌'} | {s['final_tokens_in_bpe']:,} | {s['final_tokens_out_bpe']:,} | "
              f"{s['tokens_saved_bpe']:,} | {s['turns_over_budget_measured_in_bpe']} | {s['worst_overflow_tokens']:,} | {s['pass_through_turns']} | {s['dead_ends_pruned_total']} |")
    print(f"\nOne-byte Zone A mutation detected by the engine: {'✅' if report['zone_a_one_byte_mutation_detected'] else '❌'}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"metrics written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
