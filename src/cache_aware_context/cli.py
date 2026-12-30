"""Command line: ``cache-aware-context <report|deploy|path>`` (also ``python -m cache_aware_context``).

    report   terminal table of recorded sessions + aggregate summary (``--json`` for machines)
    deploy   install the Phase 1 plugin into $HERMES_HOME/plugins and print how to enable it
    path     print the telemetry DB location
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .paths import default_db_path
from .plugin.deploy import DeployError, deploy, enable_instructions, resolve_hermes_home
from .telemetry.analyzer import SessionMetrics
from .telemetry.store import TelemetryStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cache-aware-context",
        description="Cache-Aware Context — Hermes prompt-cache telemetry (Phase 1).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_report = sub.add_parser("report", help="print a summary table of recorded sessions")
    p_report.add_argument("--db", help=f"telemetry DB path (default: {default_db_path()})")
    p_report.add_argument("--limit", type=int, default=None, help="newest N sessions (default: all)")
    p_report.add_argument("--json", action="store_true", help="machine-readable output")

    p_deploy = sub.add_parser("deploy", help="install the plugin into $HERMES_HOME/plugins")
    p_deploy.add_argument("--hermes-home", help="Hermes home (default: $HERMES_HOME, else ~/.hermes)")
    p_deploy.add_argument("--force", action="store_true", help="replace a non-matching plugin directory")

    p_path = sub.add_parser("path", help="print the telemetry DB path")
    p_path.add_argument("--db", help="telemetry DB path (default: the platform default)")
    return parser


# -- formatting ------------------------------------------------------------------------------

def _fmt_int(value: int | float | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "-"
    return f"{int(value):,}"


def _fmt_pct(value: float) -> str:
    return f"{value * 100:5.1f}%"


def _fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f}"


def _fmt_time(value: float | None) -> str:
    return "-" if value is None else datetime.fromtimestamp(value).strftime("%m-%d %H:%M")


def _render_table(rows: Sequence[SessionMetrics]) -> str:
    headers = ("session", "model", "turns", "calls", "prompt_tok", "cached_tok", "hit%", "waste_tok",
               "p50ms", "p95ms", "tools", "rep%", "warn", "started")

    def cells(m: SessionMetrics) -> tuple[str, ...]:
        short = m.session_id if len(m.session_id) <= 16 else m.session_id[:8] + "…" + m.session_id[-5:]
        model = m.model or "-"
        if len(model) > 18:
            model = model[:15] + "…"
        warn = str(m.warning_turns) if m.warning_turns else "-"
        return (short, model, _fmt_int(m.turns), _fmt_int(m.api_calls), _fmt_int(m.prompt_tokens),
                _fmt_int(m.cached_tokens), _fmt_pct(m.cache_hit_ratio), _fmt_int(m.uncached_waste_tokens),
                _fmt_ms(m.p50_latency_ms), _fmt_ms(m.p95_latency_ms), _fmt_int(m.tool_calls),
                _fmt_pct(m.tool_repetition_rate), warn, _fmt_time(m.started_at))

    table = [headers] + [cells(m) for m in rows]
    widths = [max(len(str(r[i])) for r in table) for i in range(len(headers))]
    lines = []
    for n, row in enumerate(table):
        line = "  ".join(str(c).ljust(w) if i != 0 else str(c).ljust(w) for i, (c, w) in enumerate(zip(row, widths)))
        lines.append(line.rstrip())
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _summary_lines(s: SessionMetrics) -> list[str]:
    return [
        "SUMMARY",
        f"  sessions={s.session_id}  turns={s.turns:,}  api_calls={s.api_calls:,}  compactions={s.compactions:,}",
        f"  prompt_tokens={s.prompt_tokens:,}  cached_tokens={s.cached_tokens:,}  "
        f"cache_hit_ratio={_fmt_pct(s.cache_hit_ratio)}",
        f"  uncached_input_tokens={s.input_tokens:,}  uncached_waste_tokens (beyond first prompt)={s.uncached_waste_tokens:,}",
        f"  completion_tokens={s.completion_tokens:,}  cache_write_tokens={s.cache_write_tokens:,}  "
        f"reasoning_tokens={s.reasoning_tokens:,}  total_tokens={s.total_tokens:,}",
        f"  latency p50={_fmt_ms(s.p50_latency_ms)}ms  p95={_fmt_ms(s.p95_latency_ms)}ms",
        f"  tool_calls={s.tool_calls:,}  repeated_calls={s.repeated_calls:,}  "
        f"tool_repetition_rate={_fmt_pct(s.tool_repetition_rate)}",
        f"  loop warnings: turns={s.warning_turns:,}  repeated-sequences={s.sequence_repeated_turns:,}",
    ]


# -- commands --------------------------------------------------------------------------------

def _open_store(db: str | None) -> TelemetryStore:
    path = Path(db) if db else default_db_path()
    if not path.exists():
        print(f"No telemetry DB yet at {path}", file=sys.stderr)
        print("Enable the plugin first:\n" + enable_instructions(), file=sys.stderr)
        sys.exit(2)
    return TelemetryStore(path, read_only=True)


def cmd_report(args: argparse.Namespace) -> int:
    store = _open_store(args.db)
    with store:
        metrics, summary = store.all_session_metrics(limit=args.limit)
        if not metrics:
            print(f"No sessions recorded yet in {store.db_path}")
            return 0
        if args.json:
            payload: list[dict[str, Any]] = [asdict(m) for m in metrics]
            print(json.dumps({"db": str(store.db_path), "sessions": payload, "summary": asdict(summary)}, indent=2))
            return 0
        print(f"DB: {store.db_path}  ({__version__})")
        print(_render_table(metrics))
        print()
        print("\n".join(_summary_lines(summary)))
        return 0


def cmd_deploy(args: argparse.Namespace) -> int:
    home = resolve_hermes_home(args.hermes_home)
    try:
        target = deploy(home, force=args.force)
    except DeployError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Deployed {target}")
    print()
    print(enable_instructions(home))
    return 0


def cmd_path(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else default_db_path()
    print(path)
    print(f"exists={path.exists()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handlers = {"report": cmd_report, "deploy": cmd_deploy, "path": cmd_path}
    return int(handlers[args.command](args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
