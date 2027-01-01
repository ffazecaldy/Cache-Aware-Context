"""Command line: ``cache-aware-context <report|index|search|dashboard|watch|install-shortcut|deploy|path>`` (also ``python -m cache_aware_context``).

    report     terminal table of recorded sessions + aggregate summary (``--json`` for machines)
    index      chunk + index a file or directory tree into the hybrid memory (BM25 + int8 vectors)
    search     hybrid query (``--mode bm25|vector|hybrid``, ``--json``)
    dashboard  live local web HUD on 127.0.0.1 (read-only DBs, Server-Sent Events; ``--open`` launches the browser)
    watch      compact terminal summary refreshed in place (``--once`` for a single frame)
    install-shortcut  Windows: Desktop shortcut that starts the HUD with no console window (app icon when built)
    build-icon  Windows: multi-size app-icon.ico (256/64/48/32/16) from docs/assets/app-icon.png, stdlib only
    import-hermes  read-only import of past Hermes sessions ($HERMES_HOME/state.db) into the local telemetry DB (``--include-memory``, ``--dry-run``)
    deploy     install the plugins into $HERMES_HOME/plugins and print how to enable them
    path       print the telemetry DB location
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .paths import default_db_path
from .plugin.deploy import DeployError, deploy, enable_instructions, resolve_hermes_home
from .retrieval.embedder import HashedNgramEmbedder, embedder_from_env
from .retrieval.hybrid import HybridEngine, default_memory_db_path, format_hits, hits_to_json
from .telemetry.analyzer import SessionMetrics
from .telemetry.store import TelemetryStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cache-aware-context",
        description="Cache-Aware Context — Hermes prompt-cache telemetry (Phase 1) and hybrid retrieval memory (Phase 2).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_report = sub.add_parser("report", help="print a summary table of recorded sessions")
    p_report.add_argument("--db", help=f"telemetry DB path (default: {default_db_path()})")
    p_report.add_argument("--limit", type=int, default=None, help="newest N sessions (default: all)")
    p_report.add_argument("--json", action="store_true", help="machine-readable output")

    p_index = sub.add_parser("index", help="chunk and index a file or directory tree")
    p_index.add_argument("path", help="file or directory to index")
    p_index.add_argument("--db", help=f"memory DB path (default: {default_memory_db_path()})")
    p_index.add_argument("--include", help="comma-separated extensions (default: code/text/markdown types)")
    p_index.add_argument("--exclude", help="comma-separated glob patterns / dir names to skip")
    p_index.add_argument("--json", action="store_true", help="machine-readable output")

    p_search = sub.add_parser("search", help="hybrid query against the memory index")
    p_search.add_argument("query", help='query text, e.g. "knapsack budget"')
    p_search.add_argument("--db", help=f"memory DB path (default: {default_memory_db_path()})")
    p_search.add_argument("--k", type=int, default=10, help="max results (default 10)")
    p_search.add_argument("--mode", choices=("hybrid", "bm25", "vector"), default=None, help="default: bm25 for the hashed embedder, hybrid for neural embedders")
    p_search.add_argument("--json", action="store_true", help="machine-readable output")

    p_deploy = sub.add_parser("deploy", help="install the plugins into $HERMES_HOME/plugins")
    p_deploy.add_argument("--hermes-home", help="Hermes home (default: $HERMES_HOME, else ~/.hermes)")
    p_deploy.add_argument("--force", action="store_true", help="replace a non-matching plugin directory")

    p_dash = sub.add_parser("dashboard", help="live local web HUD (loopback only, read-only DBs, Server-Sent Events)")
    p_dash.add_argument("--port", type=int, default=8765, help="port (default 8765)")
    p_dash.add_argument("--db", help=f"telemetry DB path (default: {default_db_path()})")
    p_dash.add_argument("--memory-db", help=f"memory DB path (default: {default_memory_db_path()})")
    p_dash.add_argument("--open", action="store_true", help="open the browser automatically")

    p_watch = sub.add_parser("watch", help="compact terminal summary, refreshed in place")
    p_watch.add_argument("--db", help="telemetry DB path")
    p_watch.add_argument("--memory-db", help="memory DB path")
    p_watch.add_argument("--interval", type=float, default=1.5, help="refresh interval in seconds (default 1.5)")
    p_watch.add_argument("--once", action="store_true", help="print one frame and exit")

    p_shortcut = sub.add_parser("install-shortcut", help="Windows: create a Desktop shortcut that opens the HUD with no console window")
    p_shortcut.add_argument("--port", type=int, default=8765, help="HUD port the shortcut opens (default 8765)")
    p_shortcut.add_argument("--desktop", help="shortcut folder (default: the Windows Desktop folder)")

    p_icon = sub.add_parser("build-icon", help="Windows: build the multi-size app-icon.ico (256/64/48/32/16) from docs/assets/app-icon.png")
    p_icon.add_argument("--source", help="source PNG (default: <repo>/docs/assets/app-icon.png)")
    p_icon.add_argument("--out", help="output ICO (default: <repo>/docs/assets/app-icon.ico)")

    p_import = sub.add_parser("import-hermes", help="read-only import of past Hermes sessions ($HERMES_HOME/state.db) into the local telemetry DB")
    p_import.add_argument("--hermes-db", help="path to state.db (default: $HERMES_HOME/state.db)")
    p_import.add_argument("--db", help="telemetry DB to update (default: the platform default)")
    p_import.add_argument("--memory-db", help="memory DB for --include-memory (default: the platform default)")
    p_import.add_argument("--include-memory", action="store_true", help="also index past local conversations into memory.db (deduplicated, 100%% local)")
    p_import.add_argument("--dry-run", action="store_true", help="count what would be imported without writing anything")
    p_import.add_argument("--json", action="store_true", help="print the report as JSON")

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
        targets = deploy(home, force=args.force)
    except DeployError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for target in targets:
        print(f"Deployed {target}")
    print()
    print(enable_instructions(home))
    return 0


def _memory_engine(db: str | None) -> HybridEngine:
    path = Path(db) if db else default_memory_db_path()
    return HybridEngine(path, embedder=embedder_from_env(HashedNgramEmbedder()))


def _split_extensions(value: str | None) -> tuple[str, ...] | None:
    """``"py, .md"`` -> ``('.md', '.py')``; None when nothing is given."""
    if not value:
        return None
    exts = {e.strip() if e.strip().startswith(".") else "." + e.strip() for e in value.split(",") if e.strip()}
    return tuple(sorted(exts)) or None


def cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.path)
    if not root.exists():
        print(f"error: {root} does not exist", file=sys.stderr)
        return 1
    include = _split_extensions(args.include)
    exclude = tuple(e.strip() for e in args.exclude.split(",") if e.strip()) if args.exclude else None
    started = time.perf_counter()
    with _memory_engine(args.db) as engine:
        result = engine.index_path(root, include=include, exclude=exclude)
        stats = engine.stats()
    elapsed = time.perf_counter() - started
    if args.json:
        print(json.dumps({"path": str(root), **result.as_dict(), "elapsed_s": round(elapsed, 3), "stats": stats}, indent=2))
        return 0
    print(f"Indexed {root}  (added {result.added}, duplicates {result.duplicates}, removed {result.removed}) "
          f"in {elapsed:.2f}s  -> {stats['chunks']} chunks in {stats['db']}  [embedder {stats['embedder']}, dim {stats['dim']}]")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else default_memory_db_path()
    if not path.exists():
        print(f"No memory index yet at {path}. Build one with: cache-aware-context index <path>", file=sys.stderr)
        return 2
    with _memory_engine(args.db) as engine:
        mode = args.mode or engine.default_mode   # embedder-aware default: bm25 for lexical hashing, hybrid for neural
        hits = engine.search(args.query, args.k, mode=mode)
        stats = engine.stats()
    if args.json:
        print(json.dumps({"query": args.query, "mode": mode, "default_mode": engine.default_mode, "chunks": stats["chunks"], "results": [h.to_dict() for h in hits]}, indent=2, ensure_ascii=False))
        return 0
    print(f"{len(hits)} hit(s) for {args.query!r}  [{mode} · {stats['chunks']} chunks · {stats['embedder']} · backend {stats['backend']}]")
    print(format_hits(hits) if hits else "(no results)")
    return 0


def cmd_path(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else default_db_path()
    print(path)
    print(f"exists={path.exists()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handlers = {"report": cmd_report, "index": cmd_index, "search": cmd_search, "deploy": cmd_deploy, "path": cmd_path,
                "dashboard": cmd_dashboard, "watch": cmd_watch, "install-shortcut": cmd_install_shortcut, "build-icon": cmd_build_icon,
                "import-hermes": cmd_import_hermes}
    return int(handlers[args.command](args) or 0)


def cmd_import_hermes(args: argparse.Namespace) -> int:
    """Import past Hermes sessions read-only into the local telemetry DB (counts only — never prints content)."""
    from .telemetry.hermes_importer import HermesHistoryError, HermesHistoryImporter

    importer = HermesHistoryImporter(args.hermes_db, args.db, args.memory_db)
    try:
        report = importer.run(include_memory=bool(args.include_memory), dry_run=bool(args.dry_run))
    except HermesHistoryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    data = report.as_dict()
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    verb = "Would import" if report.dry_run else "Imported"
    print(f"{verb} {report.sessions_imported} historical sessions ({report.aggregate_rows} aggregate rows) into {report.telemetry_db}")
    print(f"  found {report.sessions_found} sessions with usage in {report.hermes_db} · by source: " + ", ".join(f"{k} {v}" for k, v in sorted(report.by_source.items())))
    print(f"  skipped: {report.sessions_skipped_live} already recorded live by the plugin · {report.sessions_already_imported} previously imported")
    if report.memory_db:
        print(f"  memory: {report.memory_sessions} sessions · {report.memory_messages} messages · {report.memory_chunks_added} chunks added · {report.memory_duplicates} duplicates skipped")
    print(f"  {report.elapsed_s:.2f}s · source DB opened read-only (mode=ro, query_only)")
    return 0


def cmd_build_icon(args: argparse.Namespace) -> int:
    """Build the multi-size .ico from the app PNG (Windows GDI+ resize + stdlib ICO packing)."""
    from pathlib import Path

    from .icons import IconBuildError, build_ico
    repo_root = Path.cwd()
    source = Path(args.source) if args.source else repo_root / "docs" / "assets" / "app-icon.png"
    target = Path(args.out) if args.out else repo_root / "docs" / "assets" / "app-icon.ico"
    try:
        report = build_ico(source, target)
    except (IconBuildError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    frames = ", ".join(f"{size}px {size_bytes / 1024:.1f} KB" for size, size_bytes in report["frames"].items())
    print(f"Icon ready: {report['target']}  ({report['bytes'] / 1024:.1f} KB)  frames: {frames}")
    return 0


def cmd_install_shortcut(args: argparse.Namespace) -> int:
    """Create the Desktop shortcut (Windows only); prints the .lnk path or a clean error."""
    from .launcher import ShortcutError, install_shortcut
    try:
        lnk = install_shortcut(port=args.port, desktop=args.desktop)
    except ShortcutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Desktop shortcut ready: {lnk}")
    print(f"  double-click it to open the HUD on http://127.0.0.1:{args.port} (no console window; reuses a running instance)")
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Blocking: serve the HUD on 127.0.0.1 until Ctrl+C."""
    from .dashboard import run as dashboard_run
    return dashboard_run(args.port, telemetry_db=args.db, memory_db=args.memory_db, open_browser=args.open)


def render_watch_frame(snapshot: dict, *, width: int = 100) -> str:
    """Compact multi-line summary for the terminal (one frame of ``cache-aware-context watch``)."""
    from .dashboard import build_snapshot  # noqa: F401  (documented import path for callers)
    k = snapshot.get("kpis", {})
    a = k.get("active", {})
    t = snapshot.get("telemetry", {})
    m = snapshot.get("memory", {})
    lines = [
        f"CACHE-AWARE CONTEXT  ·  {snapshot.get('generated_at', '')}  ·  telemetry {'ok' if t.get('exists') else 'MISSING'}  ·  memory {'ok' if m.get('exists') else 'not built'}",
        (f"hit {k.get('cache_hit_pct', 0):5.1f}%   cached {int(k.get('tokens_saved') or 0):>12,} tok   cost -{k.get('cost_saving_pct', 0):4.1f}% vs naive   "
         f"pack p50/p95 {k.get('pack_p50_ms') if k.get('pack_p50_ms') is not None else '—'}/{k.get('pack_p95_ms') if k.get('pack_p95_ms') is not None else '—'} ms"),
        (f"prefix stable {k.get('prefix_stability_pct') if k.get('prefix_stability_pct') is not None else '—'}%   dead-ends {int(k.get('dead_ends_pruned') or 0)} "
         f"({int(k.get('dead_ends_tokens_pruned') or 0):,} tok evicted)   guardrail {int(k.get('guardrail_alerts') or 0)}   loop warnings {int(k.get('loop_warnings') or 0)}"),
        (f"engine {a.get('engine_status', 'PASS-THROUGH')}  prefix {a.get('prefix_hash') or '—'}   zone A {int(a.get('prefix_tokens') or 0):,} + zone B "
         f"{int(a.get('suffix_tokens') or 0):,} / budget {int(a.get('budget_tokens') or 0):,} tok   blocks sel/drop {int(a.get('selected_blocks') or 0)}/{int(a.get('dropped_blocks') or 0)}"),
    ]
    calls, packs, retrievals = t.get("api_calls") or [], t.get("pack_events") or [], t.get("retrieval_events") or []
    if calls:
        c = calls[0]
        lines.append(f"last API call  : prompt {int(c.get('prompt_tokens') or 0):,}  cached {int(c.get('cached_tokens') or 0):,}  "
                     f"hit {100 * (c.get('cached_tokens') or 0) / c['prompt_tokens'] if c.get('prompt_tokens') else 0:.1f}%  {c.get('latency_ms') or 0:.0f} ms  [{str(c.get('session_id') or '')[:14]}]")
    if packs:
        p = packs[0]
        lines.append(f"last pack      : {p.get('repacked') and 'REPACKED' or ('PASS-THROUGH' if p.get('fallback_passthrough') else 'LOCKED PREFIX')}  "
                     f"{p.get('pack_ms') or 0:.2f} ms  pruned {int(p.get('dead_ends_pruned') or 0)}  guardrail {'yes' if p.get('guardrail_triggered') else 'no'}")
    if retrievals:
        r = retrievals[0]
        lines.append(f"last retrieval : '{str(r.get('query_preview') or '')[:40]}'  {r.get('mode')}  hits {int(r.get('hits_count') or 0)}  {r.get('latency_ms') or 0:.1f} ms")
    if k.get("empty_state"):
        lines.append("no live rows yet — activate the engine: hermes config set context.engine cache-aware-context  &&  hermes gateway restart  (new chat)")
    return "\n".join(line[:width] if i == 0 else line for i, line in enumerate(lines)).rstrip()


def cmd_watch(args: argparse.Namespace) -> int:
    """Refresh the compact summary in place until Ctrl+C (``--once`` prints a single frame)."""
    import time
    from .dashboard import build_snapshot
    try:
        while True:
            frame = render_watch_frame(build_snapshot(args.db, args.memory_db))
            if args.once:
                print(frame)
                return 0
            sys.stdout.write("\x1b[2J\x1b[H" + frame + "\n")
            sys.stdout.flush()
            time.sleep(max(0.05, args.interval))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
