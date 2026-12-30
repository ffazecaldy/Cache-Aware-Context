"""CacheAwareTelemetryEngine — Phase 1 pass-through Hermes ``ContextEngine``.

Contract (verified against the local hermes-agent source; see docs/HERMES_PLUGIN_CONTRACT.md):

* Subclass of ``agent.context_engine.ContextEngine``. Abstract members: ``name``,
  ``update_from_response(usage)``, ``should_compress(prompt_tokens)``, ``compress(...)``.
* Lifecycle as the host drives it: ``update_model`` -> ``bind_host`` -> ``on_session_start`` ->
  per provider request ``select_context`` -> per API response ``update_from_response`` ->
  per turn ``should_compress*`` / ``compress`` / ``on_compaction_*`` -> turn end
  ``on_turn_snapshot`` -> ``on_session_end``.
* Hermes reads ``last_prompt_tokens`` / ``threshold_tokens`` / ``context_length`` /
  ``compression_count`` straight off the engine and may *write* compressor-private attributes
  onto it (``_context_probed``, ``threshold_percent``, ...).

Design — a transparent wrapper around the agent's stock compressor (``host.stock_compressor()``):

* Request bytes never change: ``select_context()`` only timestamps the outgoing request and returns
  ``None`` — the documented no-op that keeps the request byte-identical (prompt cache untouched).
* Every compaction verb delegates to the stock compressor, so behaviour equals the built-in
  ``ContextCompressor``. The wrapper copies the stock's public token/threshold state after each call.
* Unknown attribute reads/writes are forwarded to the stock so host code that touches
  ``ContextCompressor``-private state keeps working (see ``__getattr__`` / ``__setattr__``).
* Telemetry is fail-open: a store error is logged at debug and never reaches the agent loop.

Outside Hermes (unit tests) the ABC is unavailable; a structural stand-in with the same concrete
defaults is used so the engine can be exercised with mocked host payloads.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import __version__
from ..paths import default_db_path
from ..telemetry.loopguard import analyze_sequence, hashes_from_messages
from ..telemetry.store import TelemetryStore, usage_tokens

logger = logging.getLogger("cache_aware_context.engine")

#: ``context.engine`` value and plugin directory name (must match ``^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$``).
ENGINE_NAME = "cache-aware-telemetry"


def _load_abc() -> type | None:
    """The real ABC inside Hermes; ``None`` elsewhere (tests, CLI)."""
    try:
        from agent.context_engine import ContextEngine  # type: ignore[import-not-found]
    except ImportError:
        return None
    return ContextEngine


class _StandInBase:
    """Test-only structural mirror of ``agent/context_engine/contract.py`` concrete defaults.

    Not used inside Hermes, where the real ``ContextEngine`` is imported. Keep in sync with the
    contract documented in docs/HERMES_PLUGIN_CONTRACT.md.
    """

    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_total_tokens: int = 0
    threshold_tokens: int = 0
    context_length: int = 0
    compression_count: int = 0
    threshold_percent: float = 0.75
    protect_first_n: int = 3
    protect_last_n: int = 6
    emit_automatic_compaction_status: bool = True

    @property
    def name(self) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def update_from_response(self, usage: dict[str, Any]) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def should_compress(self, prompt_tokens: int | None = None) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):  # pragma: no cover
        raise NotImplementedError

    def on_session_start(self, session_id: str, **kwargs) -> None:
        return None

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        return None

    def on_turn_snapshot(self, turn: Any) -> None:
        return None

    def on_compaction_started(self, event: Any) -> None:
        return None

    def on_compaction_ended(self, event: Any) -> None:
        return None

    def on_session_reset(self) -> None:
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0

    def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None,
                       budget_tokens: int = 0):
        return None

    def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:
        return self.should_compress(prompt_tokens), None

    def should_compress_preflight(self, messages) -> bool:
        return False

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        return False

    def has_content_to_compress(self, messages) -> bool:
        return True

    def prune_tool_results_only(self, messages, current_tokens=None, *, cold_cache=False, turn_start=None):
        return messages, 0

    def get_automatic_compaction_status_message(self, *, phase: str, default_message: str, **context: Any):
        return default_message if self.emit_automatic_compaction_status else None

    def update_model(self, model: str, context_length: int, base_url: str = "", api_key: str = "",
                     provider: str = "", api_mode: str = "") -> None:
        self.context_length = context_length
        self.threshold_tokens = int(context_length * self.threshold_percent)

    def get_status(self) -> dict[str, Any]:
        last_prompt = max(self.last_prompt_tokens, 0)
        return {
            "last_prompt_tokens": last_prompt,
            "threshold_tokens": self.threshold_tokens,
            "context_length": self.context_length,
            "usage_percent": min(100, last_prompt / self.context_length * 100) if self.context_length else 0,
            "compression_count": self.compression_count,
        }


_ABC = _load_abc()
_Base = _ABC if _ABC is not None else _StandInBase  # type: ignore[misc,assignment]


def _instance_dict(obj: Any) -> dict[str, Any]:
    try:
        return vars(obj)
    except TypeError:
        return {}


class CacheAwareTelemetryEngine(_Base):  # type: ignore[misc,valid-type]
    """Pass-through context engine that records prompt-cache / tool-call / latency telemetry."""

    #: Host writes to these are mirrored onto the stock compressor (compaction policy knobs).
    _POLICY_ATTRS = ("threshold_percent", "protect_first_n", "protect_last_n")
    #: Stock state copied onto the wrapper after every delegated call (what the host reads directly).
    _STOCK_STATE = (
        "last_prompt_tokens", "last_completion_tokens", "last_total_tokens", "compression_count",
        "threshold_tokens", "threshold_percent", "context_length", "protect_first_n", "protect_last_n",
    )

    def __init__(self, db_path: str | Path | None = None, *, store: TelemetryStore | None = None):
        self._lock = threading.RLock()
        self._db_path = Path(db_path) if db_path is not None else None
        self._store = store
        self._host: Any = None
        self._stock: Any = None
        self._model_params: dict[str, Any] = {}
        self._model: str | None = None
        self._provider: str | None = None
        self._platform: str | None = None
        self._hermes_home: str | None = None
        self._session_id: str | None = None
        self._session_row: int | None = None
        self._turn_seq = 0
        self._req_started: float | None = None
        self._req_messages: int | None = None
        self._api_calls_recorded = 0
        self._turns_recorded = 0
        self._warned_no_stock = False

    # -- identity / attribute forwarding ------------------------------------------------------

    @property
    def name(self) -> str:
        return ENGINE_NAME

    def __getattr__(self, item: str) -> Any:
        """Read what the wrapper does not define from the stock compressor (fail-open parity)."""
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        stock = self.__dict__.get("_stock")
        if stock is None:
            raise AttributeError(f"{type(self).__name__!s} has no attribute {item!r} (no stock compressor bound)")
        return getattr(stock, item)

    def __setattr__(self, item: str, value: Any) -> None:
        declared = any(item in klass.__dict__ for klass in type(self).__mro__)
        stock = self.__dict__.get("_stock")
        if (
            not declared and item not in self.__dict__ and stock is not None
            and item in _instance_dict(stock)
        ):
            # Compressor-private state the host writes (e.g. ``_context_probed = False``): keep a
            # single copy on the stock so later stock-internal updates are what the host reads back.
            setattr(stock, item, value)
            return
        object.__setattr__(self, item, value)
        if item in self._POLICY_ATTRS and stock is not None:
            try:
                setattr(stock, item, value)
            except Exception:  # pragma: no cover - defensive
                pass

    def _pull_stock_state(self) -> None:
        stock = self.__dict__.get("_stock")
        if stock is None:
            return
        for item in self._STOCK_STATE:
            try:
                object.__setattr__(self, item, getattr(stock, item))
            except AttributeError:
                pass

    @property
    def store(self) -> TelemetryStore:
        store = self.__dict__.get("_store")
        if store is None:
            store = TelemetryStore(self.__dict__.get("_db_path"))
            object.__setattr__(self, "_store", store)
        return store

    def clone_for_agent(self) -> "CacheAwareTelemetryEngine":
        """A fresh engine per AIAgent sharing the durable DB (connections are not deep-copyable)."""
        store = self.__dict__.get("_store")
        db_path = self.__dict__.get("_db_path") or (store.db_path if store is not None else None)
        clone = type(self)(db_path)
        clone._model_params = dict(self.__dict__.get("_model_params") or {})
        clone._model, clone._provider = self.__dict__.get("_model"), self.__dict__.get("_provider")
        for item in ("threshold_percent", "protect_first_n", "protect_last_n", "context_length",
                     "threshold_tokens", "compression_count", "last_prompt_tokens",
                     "last_completion_tokens", "last_total_tokens"):
            try:
                object.__setattr__(clone, item, getattr(self, item))
            except AttributeError:
                pass
        thresholds = self.__dict__.get("model_thresholds")
        if thresholds is not None:
            clone.model_thresholds = thresholds
        return clone

    # -- host binding -------------------------------------------------------------------------

    def bind_host(self, host: Any) -> None:
        """Receive the owning agent's host; build the stock compressor this wrapper delegates to."""
        self._host = host
        try:
            self._stock = host.stock_compressor()
        except Exception as exc:
            self._stock = None
            logger.warning("cache-aware-telemetry: stock compressor unavailable (%s); "
                           "compaction verbs fall back to the ABC defaults", exc)
        self._pull_stock_state()

    def update_model(self, model: str, context_length: int, base_url: str = "", api_key: str = "",
                     provider: str = "", api_mode: str = "") -> None:
        self._model_params = {"model": model, "context_length": context_length, "base_url": base_url,
                              "api_key": api_key, "provider": provider, "api_mode": api_mode}
        self._model, self._provider = model, provider
        super().update_model(model, context_length, base_url=base_url, api_key=api_key, provider=provider, api_mode=api_mode)
        stock = self.__dict__.get("_stock")
        if stock is not None:
            stock.update_model(model=model, context_length=context_length, base_url=base_url,
                               api_key=api_key, provider=provider, api_mode=api_mode)
            self._pull_stock_state()

    # -- per-request / per-response telemetry ---------------------------------------------------

    def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None,
                       budget_tokens: int = 0):
        """Timestamp the outgoing provider request; return ``None`` so the request stays byte-identical."""
        with self._lock:
            self._req_started = time.perf_counter()
            self._req_messages = len(request_messages) if isinstance(request_messages, (list, tuple)) else None
        return None

    def update_from_response(self, usage: dict[str, Any]) -> None:
        usage = usage if isinstance(usage, Mapping) else {}
        with self._lock:
            started, self._req_started = self._req_started, None
            request_messages, self._req_messages = self._req_messages, None
        latency_ms = None if started is None else max(0.0, (time.perf_counter() - started) * 1000.0)
        try:
            row = self._ensure_session_row()
            self.store.record_api_call(row, usage=usage, usage_available=bool(usage),
                                       latency_ms=latency_ms, request_messages=request_messages)
            self._api_calls_recorded += 1
        except Exception as exc:
            logger.debug("cache-aware-telemetry: api-call telemetry failed: %s", exc)
        stock = self.__dict__.get("_stock")
        if stock is not None:
            stock.update_from_response(usage)
            self._pull_stock_state()
        else:
            tokens = usage_tokens(usage)
            self.last_prompt_tokens = tokens["prompt_tokens"]
            self.last_completion_tokens = tokens["completion_tokens"]
            self.last_total_tokens = tokens["total_tokens"]

    # -- compaction verbs: pure delegation -------------------------------------------------------

    def _warn_no_stock(self) -> None:
        if not self.__dict__.get("_warned_no_stock"):
            self._warned_no_stock = True
            logger.warning("cache-aware-telemetry: no stock compressor bound; compaction verbs are no-ops")

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        stock = self.__dict__.get("_stock")
        if stock is None:
            self._warn_no_stock()
            prompt = self.last_prompt_tokens if prompt_tokens is None else prompt_tokens
            return self.threshold_tokens > 0 and prompt >= self.threshold_tokens
        result = stock.should_compress(prompt_tokens)
        self._pull_stock_state()
        return result

    def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:
        stock = self.__dict__.get("_stock")
        if stock is None:
            return self.should_compress(prompt_tokens), None
        result = stock.should_compress_info(prompt_tokens)
        self._pull_stock_state()
        return result

    def should_compress_preflight(self, messages: list[dict[str, Any]]) -> bool:
        stock = self.__dict__.get("_stock")
        if stock is None:
            return False
        result = stock.should_compress_preflight(messages)
        self._pull_stock_state()
        return result

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        stock = self.__dict__.get("_stock")
        if stock is None:
            return False
        return bool(stock.should_defer_preflight_to_real_usage(rough_tokens))

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        stock = self.__dict__.get("_stock")
        return True if stock is None else bool(stock.has_content_to_compress(messages))

    def prune_tool_results_only(self, messages, current_tokens=None, *, cold_cache=False, turn_start=None):
        stock = self.__dict__.get("_stock")
        if stock is None:
            return messages, 0
        result = stock.prune_tool_results_only(messages, current_tokens, cold_cache=cold_cache, turn_start=turn_start)
        self._pull_stock_state()
        return result

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        stock = self.__dict__.get("_stock")
        if stock is None:
            self._warn_no_stock()
            return messages
        result = stock.compress(messages, current_tokens=current_tokens, focus_topic=focus_topic,
                                force=force, memory_context=memory_context)
        self._pull_stock_state()
        return result

    def get_automatic_compaction_status_message(self, *, phase: str, default_message: str, **context: Any):
        stock = self.__dict__.get("_stock")
        if stock is None:
            return super().get_automatic_compaction_status_message(phase=phase, default_message=default_message, **context)
        return stock.get_automatic_compaction_status_message(phase=phase, default_message=default_message, **context)

    # -- lifecycle / turn observation -------------------------------------------------------------

    def on_session_start(self, session_id: str, **kwargs) -> None:
        with self._lock:
            self._session_id = session_id or ""
            self._session_row = None
            self._turn_seq = 0
            self._req_started = None
            self._hermes_home = kwargs.get("hermes_home") or self._hermes_home
            self._platform = kwargs.get("platform") or self._platform
            if kwargs.get("model"):
                self._model = kwargs["model"]
        try:
            self._session_row = self.store.upsert_session(
                hermes_home=self._hermes_home or "(unknown)",
                session_id=self._session_id or "(unknown)",
                conversation_id=kwargs.get("conversation_id"),
                parent_session_id=kwargs.get("parent_session_id") or kwargs.get("old_session_id"),
                boundary_reason=kwargs.get("boundary_reason"),
                model=self._model, provider=self._provider, platform=self._platform,
                context_length=self.context_length or None, engine_version=__version__,
            )
        except Exception as exc:
            logger.debug("cache-aware-telemetry: session telemetry failed: %s", exc)
        stock = self.__dict__.get("_stock")
        if stock is not None:
            stock.on_session_start(session_id, **kwargs)
            self._pull_stock_state()

    def on_turn_snapshot(self, turn: Any) -> None:
        """Finalized turn: record usage + tool-call hashes + loop analysis; stamp the turn's API calls."""
        try:
            messages = getattr(turn, "messages", None) or ()
            hashes = hashes_from_messages(messages)
            analysis = analyze_sequence(hashes)
            usage = getattr(turn, "usage", None)
            api_call_count = int(getattr(turn, "api_call_count", 0) or 0)
            with self._lock:
                row = self._ensure_session_row()
                self._turn_seq += 1
                seq = self._turn_seq
            turn_row = self.store.record_turn(
                row, seq=seq, analysis=analysis,
                usage=usage if isinstance(usage, Mapping) else None,
                turn_id=getattr(turn, "turn_id", None), task_id=getattr(turn, "task_id", None),
                api_call_count=api_call_count,
                message_count=len(messages) if isinstance(messages, (list, tuple)) else 0,
                interrupted=bool(getattr(turn, "interrupted", False)), failed=bool(getattr(turn, "failed", False)),
                turn_exit_reason=getattr(turn, "turn_exit_reason", None),
            )
            self.store.stamp_turn_on_api_calls(row, turn_row, api_call_count)
            self._turns_recorded += 1
        except Exception as exc:
            logger.debug("cache-aware-telemetry: turn telemetry failed: %s", exc)

    def on_compaction_started(self, event: Any) -> None:
        try:
            row = self._ensure_session_row()
            messages = getattr(event, "messages", None) or ()
            self.store.record_compaction_started(
                row, attempt_id=str(getattr(event, "attempt_id", "") or ""),
                trigger=getattr(event, "trigger", None), approx_tokens=getattr(event, "approx_tokens", None),
                focus_topic=getattr(event, "focus_topic", None),
                message_count=len(messages) if isinstance(messages, (list, tuple)) else None,
            )
        except Exception as exc:
            logger.debug("cache-aware-telemetry: compaction telemetry failed: %s", exc)

    def on_compaction_ended(self, event: Any) -> None:
        try:
            started = getattr(event, "started", None)
            attempt_id = str(getattr(started, "attempt_id", "") or "") if started is not None else ""
            if not self.__dict__.get("_session_id") and getattr(event, "session_id", None):
                self._session_id = event.session_id
            row = self._ensure_session_row()
            self.store.record_compaction_ended(row, attempt_id=attempt_id, committed=bool(getattr(event, "committed", False)))
        except Exception as exc:
            logger.debug("cache-aware-telemetry: compaction telemetry failed: %s", exc)

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        try:
            row = self.__dict__.get("_session_row")
            if row is None and session_id:
                self._session_id = session_id
            row = row if row is not None else self._ensure_session_row()
            count = len(messages) if isinstance(messages, (list, tuple)) else None
            self.store.end_session(row, message_count=count)
        except Exception as exc:
            logger.debug("cache-aware-telemetry: session-end telemetry failed: %s", exc)
        stock = self.__dict__.get("_stock")
        if stock is not None:
            stock.on_session_end(session_id, messages)
            self._pull_stock_state()

    def on_session_reset(self) -> None:
        super().on_session_reset()
        with self._lock:
            self._turn_seq = 0
            self._req_started = None
        stock = self.__dict__.get("_stock")
        if stock is not None:
            stock.on_session_reset()
            self._pull_stock_state()

    # -- status -----------------------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        stock = self.__dict__.get("_stock")
        getter = getattr(stock, "get_status", None)
        status = dict(getter()) if callable(getter) else dict(super().get_status())
        store = self.__dict__.get("_store")
        db_path = store.db_path if store is not None else (self.__dict__.get("_db_path") or default_db_path())
        status["engine"] = ENGINE_NAME
        status["telemetry"] = {
            "db": str(db_path),
            "session_row": self.__dict__.get("_session_row"),
            "api_calls": self.__dict__.get("_api_calls_recorded", 0),
            "turns": self.__dict__.get("_turns_recorded", 0),
        }
        return status

    # -- helpers ----------------------------------------------------------------------------------

    def _ensure_session_row(self) -> int:
        row = self.__dict__.get("_session_row")
        if row is None:
            row = self.store.upsert_session(
                hermes_home=self.__dict__.get("_hermes_home") or "(unknown)",
                session_id=self.__dict__.get("_session_id") or "(unknown)",
                model=self.__dict__.get("_model"), provider=self.__dict__.get("_provider"),
                platform=self.__dict__.get("_platform"), engine_version=__version__,
            )
            object.__setattr__(self, "_session_row", row)
        return row

    def close(self) -> None:
        store = self.__dict__.get("_store")
        if store is not None:
            store.close()
