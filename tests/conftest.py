"""Shared test doubles that mirror the REAL Hermes contract payloads.

Sources (hermes-agent @ <path-to-hermes-agent>, the read-only local checkout):
- ``agent/turn_usage.py:199-208``  -> the 8-key ``usage_dict`` passed to ``update_from_response()``
- ``agent/context_engine/contract.py`` -> ``_freeze`` / ``TurnSnapshot`` (read-only snapshots)
- OpenAI-format assistant rows with ``tool_calls`` (``{"function": {"name", "arguments": <json str>}}``)
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import pytest

from cache_aware_context.telemetry.store import TelemetryStore


def freeze(value: Any) -> Any:
    """Mirror of ``agent.context_engine.contract._freeze``: nested lists -> tuples, dicts -> read-only."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items() if isinstance(k, str)})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return None


def hermes_usage(
    *, prompt: int = 1000, cached: int = 800, input_: int | None = None, completion: int = 50,
    output: int | None = None, cache_write: int = 0, reasoning: int = 0, total: int | None = None,
) -> dict[str, Any]:
    """The exact ``usage_dict`` shape Hermes hands to ``ContextEngine.update_from_response``.

    Canonical split: ``prompt_tokens == input_tokens + cache_read_tokens + cache_write_tokens``.
    """
    if input_ is None:
        input_ = max(0, prompt - cached - cache_write)
    if output is None:
        output = completion
    if total is None:
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "input_tokens": input_,
        "output_tokens": output,
        "cache_read_tokens": cached,
        "cache_write_tokens": cache_write,
        "reasoning_tokens": reasoning,
    }


def tool_call(name: str, args: Any, call_id: str = "call_1") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def assistant_row(calls: list[dict[str, Any]] | None, uid: str = "m-a") -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": calls or [], "message_uid": uid}


def user_row(text: str, uid: str = "m-u") -> dict[str, Any]:
    return {"role": "user", "content": text, "message_uid": uid}


class TurnSnapshot:
    """Stand-in for ``agent.context_engine.contract.TurnSnapshot`` (frozen, read-only rows)."""

    def __init__(
        self, messages, usage, turn_id: str | None = None, task_id: str | None = None,
        api_call_count: int = 0, interrupted: bool = False, failed: bool = False,
        turn_exit_reason: str | None = None,
    ):
        self.messages = tuple(freeze(m) for m in messages)
        self.usage = None if usage is None else freeze(usage)
        self.turn_id = turn_id
        self.task_id = task_id
        self.api_call_count = api_call_count
        self.interrupted = interrupted
        self.failed = failed
        self.turn_exit_reason = turn_exit_reason


class FakeStock:
    """Test double for the stock ``ContextCompressor``: same surface the host touches, records calls."""

    def __init__(self, *, threshold_tokens: int = 100_000, context_length: int = 200_000):
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.threshold_tokens = threshold_tokens
        self.context_length = context_length
        self.compression_count = 0
        self.threshold_percent = 0.5          # deliberately different from the ABC default 0.75
        self.protect_first_n = 3
        self.protect_last_n = 6
        # ContextCompressor-private state the host reads/writes through the engine
        self._context_probed = False
        self._context_probe_persistable = False
        self.awaiting_real_usage_after_compression = False
        self.calls: list[tuple[str, Any]] = []
        self.model_kwargs: dict[str, Any] | None = None
        self.session_kwargs: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return "stock"

    def update_from_response(self, usage):
        self.calls.append(("update_from_response", dict(usage)))
        self.last_prompt_tokens = int(usage.get("prompt_tokens") or 0)
        self.last_completion_tokens = int(usage.get("completion_tokens") or 0)
        self.last_total_tokens = int(usage.get("total_tokens") or 0)

    def should_compress(self, prompt_tokens=None):
        self.calls.append(("should_compress", prompt_tokens))
        return self.last_prompt_tokens > self.threshold_tokens

    def should_compress_info(self, prompt_tokens=None):
        return self.should_compress(prompt_tokens), "stock-reason"

    def should_compress_preflight(self, messages):
        return False

    def should_defer_preflight_to_real_usage(self, rough_tokens):
        return True

    def has_content_to_compress(self, messages):
        return len(messages) > 2

    def prune_tool_results_only(self, messages, current_tokens=None, *, cold_cache=False, turn_start=None):
        self.calls.append(("prune_tool_results_only", cold_cache, turn_start))
        return messages, 2

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.calls.append(("compress", current_tokens, focus_topic, force, memory_context))
        self.compression_count += 1
        return [{"role": "system", "content": "summary"}]

    def get_automatic_compaction_status_message(self, *, phase, default_message, **context):
        return f"stock:{phase}"

    def bind_session_state(self, session_db=None, session_id="", *, persistence=None):
        self.calls.append(("bind_session_state", session_id))

    def update_model(self, model, context_length, base_url="", api_key="", provider="", api_mode=""):
        self.model_kwargs = {"model": model, "context_length": context_length, "base_url": base_url,
                             "api_key": api_key, "provider": provider, "api_mode": api_mode}
        self.context_length = context_length
        self.threshold_tokens = int(context_length * self.threshold_percent)

    def on_session_start(self, session_id, **kwargs):
        self.session_kwargs = dict(kwargs)

    def on_session_end(self, session_id, messages):
        self.calls.append(("on_session_end", len(messages)))

    def on_session_reset(self):
        self.last_prompt_tokens = self.last_completion_tokens = self.last_total_tokens = 0
        self.compression_count = 0

    def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens=0):
        return None

    def on_turn_snapshot(self, turn):
        self.calls.append(("on_turn_snapshot", turn.turn_id))

    def get_status(self):
        return {"last_prompt_tokens": self.last_prompt_tokens, "threshold_tokens": self.threshold_tokens,
                "context_length": self.context_length, "usage_percent": 0, "compression_count": self.compression_count}


class FakeHost:
    """Stand-in for ``agent.context_engine.contract.EngineHost``."""

    def __init__(self, stock: FakeStock):
        self._stock = stock
        self.stock_requests = 0

    def stock_compressor(self):
        self.stock_requests += 1
        return self._stock


@pytest.fixture(autouse=True)
def _isolate_runtime_dbs(tmp_path, monkeypatch):
    """Never touch the real telemetry / memory DBs from tests: every test gets temp paths for both."""
    monkeypatch.setenv("CACHE_AWARE_CONTEXT_DB", str(tmp_path / "telemetry.db"))
    monkeypatch.setenv("CACHE_AWARE_MEMORY_DB", str(tmp_path / "memory.db"))
    monkeypatch.delenv("CACHE_AWARE_EMBED_URL", raising=False)


@pytest.fixture
def store(tmp_path) -> TelemetryStore:
    s = TelemetryStore(tmp_path / "telemetry.db")
    yield s
    s.close()


@pytest.fixture
def engine(store):
    from cache_aware_context.plugin.engine import CacheAwareTelemetryEngine

    e = CacheAwareTelemetryEngine(store=store)
    yield e
    e.close()


@pytest.fixture
def stock():
    return FakeStock()


@pytest.fixture
def bound(engine, stock):
    """Engine bound to a FakeStock through bind_host, with a started session."""
    engine.bind_host(FakeHost(stock))
    engine.on_session_start("sess-1", hermes_home="C:/fake/home", platform="cli", model="glm-5.4",
                            context_length=200_000, conversation_id=None)
    return engine, stock
