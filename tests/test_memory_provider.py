"""Hermes MemoryProvider contract compliance for CacheAwareMemoryProvider (mocked host payloads)."""

from __future__ import annotations

import json

import pytest

from cache_aware_context.plugin import memory_provider as mp
from cache_aware_context.plugin.memory_provider import (
    ADD_TOOL, PREFETCH_HITS, PROVIDER_NAME, SEARCH_TOOL, CacheAwareMemoryProvider,
)
from cache_aware_context.retrieval.embedder import HashedNgramEmbedder, OpenAICompatibleEmbedder

TURN = ("How does the knapsack packer choose context blocks under the token budget?",
        "It ranks candidate blocks by relevance per token and solves a 0/1 knapsack under the suffix budget, "
        "keeping the static prefix immutable so the prompt cache stays warm.")


def _provider(tmp_path, **init_kwargs) -> CacheAwareMemoryProvider:
    provider = CacheAwareMemoryProvider(db_path=tmp_path / "memory.db", embedder=HashedNgramEmbedder(64))
    provider.initialize("sess-1", hermes_home=str(tmp_path), platform="cli", agent_context="primary",
                        resumed=False, message_count=0, notice_callback=None, **init_kwargs)
    return provider


@pytest.fixture
def provider(tmp_path):
    yield _provider(tmp_path)


# -- contract surface ---------------------------------------------------------------------------

def test_abstract_surface_and_tool_schemas(provider):
    assert provider.name == PROVIDER_NAME == "cache-aware-memory"
    assert provider.is_available() is True and provider.unavailable_reason() == ""
    schemas = provider.get_tool_schemas()
    names = [s["name"] for s in schemas]
    assert names == [SEARCH_TOOL, ADD_TOOL] and all(n.startswith("cache_") for n in names)  # no core-tool collision
    for schema in schemas:
        assert {"name", "description", "parameters"} <= set(schema) and schema["parameters"]["type"] == "object"
        assert schema["parameters"]["required"] == (["query"] if schema["name"] == SEARCH_TOOL else ["text"])
    assert "cache_memory_search" in provider.system_prompt_block() and provider.system_prompt_block() == provider.system_prompt_block()
    assert provider.identity_signature() == {"cache_aware_memory_db": str(provider._db_path)}
    assert provider.backup_paths() == [str(provider._db_path)]  # initialize() created the DB


def test_writes_are_gated_by_agent_context(tmp_path):
    for context, platform, expected in (("primary", "cli", True), ("subagent", "cli", False), ("cron", "cron", False), ("flush", "cli", False)):
        provider = CacheAwareMemoryProvider(db_path=tmp_path / f"{context}.db", embedder=HashedNgramEmbedder(32))
        provider.initialize("s", hermes_home=str(tmp_path), platform=platform, agent_context=context)
        assert provider.writes_enabled is expected and provider.session_id == "s"
    implicit = CacheAwareMemoryProvider(db_path=tmp_path / "sub.db", embedder=HashedNgramEmbedder(32))
    implicit.initialize("s", hermes_home=str(tmp_path), platform="subagent")  # no agent_context -> platform decides
    assert implicit.writes_enabled is False
    implicit.shutdown()


def test_initialize_uses_embedder_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CACHE_AWARE_EMBED_URL", "http://localhost:11434")
    monkeypatch.setenv("CACHE_AWARE_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("CACHE_AWARE_EMBED_DIM", "64")
    provider = CacheAwareMemoryProvider(db_path=tmp_path / "env.db")
    provider.initialize("s", hermes_home=str(tmp_path), platform="cli", agent_context="primary")
    assert isinstance(provider.engine.embedder, OpenAICompatibleEmbedder) and provider.engine.embedder.dim == 64
    provider.shutdown()


def test_is_available_reflects_numpy(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_numpy(name, *args, **kwargs):
        if name.startswith("numpy"):
            raise ImportError("no numpy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_numpy)
    provider = CacheAwareMemoryProvider()
    assert provider.is_available() is False and "numpy" in provider.unavailable_reason()


@pytest.mark.skipif(mp._MP is None, reason="real agent.memory_provider only inside the Hermes runtime")
def test_is_real_memory_provider_subclass(provider):
    assert isinstance(provider, mp._MP.MemoryProvider)


# -- ingestion -------------------------------------------------------------------------------------

def test_sync_turn_indexes_once_and_skips_tiny_turns(provider):
    provider.sync_turn(*TURN, session_id="sess-1")
    provider.sync_turn(*TURN, session_id="sess-1")  # duplicate -> ignored
    provider.sync_turn("ok", "done")  # too short
    assert provider.counters["turns_indexed"] == 1 and provider.counters["turns_skipped"] == 1
    hits = provider.search("knapsack suffix budget", 3)
    assert hits and hits[0].chunk.path.startswith("turns/sess-1/")
    assert provider.engine.stats()["chunks"] == 1


def test_sync_turn_is_noop_for_non_primary(tmp_path):
    provider = CacheAwareMemoryProvider(db_path=tmp_path / "m.db", embedder=HashedNgramEmbedder(32))
    provider.initialize("s", platform="cli", agent_context="cron")
    provider.sync_turn(*TURN)
    assert provider.search("knapsack", 3) == [] and provider.counters["turns_indexed"] == 0
    provider.shutdown()


def test_on_pre_compress_indexes_user_and_assistant_rows(provider):
    messages = [
        {"role": "system", "content": "x" * 50},
        {"role": "user", "content": "Please summarise the retrieval design for the exam on hybrid search"},
        {"role": "assistant", "content": "Hybrid search fuses BM25 lexical rankings with dense vector rankings using reciprocal rank fusion."},
        {"role": "tool", "tool_call_id": "c1", "content": "z" * 80},
        {"role": "user", "content": "short"},
    ]
    assert provider.on_pre_compress(messages) == ""
    assert provider.counters["compressed_indexed"] == 2
    assert provider.on_pre_compress(messages) == "" and provider.counters["compressed_indexed"] == 2  # dedupe
    assert provider.on_pre_compress("not a list") == ""
    hits = provider.search("reciprocal rank fusion", 2)
    assert hits and hits[0].chunk.path.startswith("compressed/sess-1/")


def test_add_note_and_tools(provider):
    payload = json.loads(provider.handle_tool_call(ADD_TOOL, {"text": "The cache telemetry DB lives under LOCALAPPDATA.", "title": "Telemetry DB!"}))
    assert payload["success"] is True and payload["added"] == 1
    assert json.loads(provider.handle_tool_call(ADD_TOOL, {"text": "   "}))["success"] is False
    found = json.loads(provider.handle_tool_call(SEARCH_TOOL, {"query": "telemetry db localappdata", "k": 2}))
    assert found["success"] and found["count"] == 1 and found["results"][0]["path"] == "notes/telemetry-db.md"
    assert found["results"][0]["lines"] == [1, 1] and "ranks" in found["results"][0]
    assert json.loads(provider.handle_tool_call(SEARCH_TOOL, {"query": "x", "k": "abc"}))["success"] is False  # bad arg -> JSON error
    assert json.loads(provider.handle_tool_call("memory", {"q": 1}))["error"].startswith("Unknown memory tool")
    assert provider.handle_tool_call(SEARCH_TOOL, "not-a-dict")  # never raises


# -- recall ----------------------------------------------------------------------------------------

def test_prefetch_formats_and_skips_trivial_prompts(provider):
    assert provider.prefetch("hi") == "" and provider.prefetch("") == "" and provider.recall_status() is None
    assert provider.prefetch("knapsack") == "" and provider.recall_status() is None  # nothing indexed yet
    provider.add_note("Prompt caching keeps the immutable prefix warm and rewrites only the dynamic suffix.", title="prompt caching")
    block = provider.prefetch("prompt caching immutable prefix")
    assert block.startswith(f'<memory provider="{PROVIDER_NAME}">') and block.rstrip().endswith("</memory>")
    assert "[notes/prompt-caching.md:1-1]" in block and "immutable prefix" in block
    status = provider.recall_status()
    assert (status.provider_label, status.count, status.glyph) == (PROVIDER_NAME, 1, "🧠")
    assert provider.counters["prefetches"] == 2 and provider.counters["prefetch_hits"] == 1
    provider.queue_prefetch("anything")  # no-op by contract


def test_prefetch_respects_hit_limit_and_length(provider):
    for i in range(6):
        provider.add_note(f"Note {i} about the knapsack packer and the suffix budget.", title=f"note {i}")
    block = provider.prefetch("knapsack packer suffix budget")
    assert block.count("]") == PREFETCH_HITS and len(block) <= 1500 + 40


# -- lifecycle -------------------------------------------------------------------------------------

def test_session_switch_shutdown_and_reload(tmp_path):
    provider = _provider(tmp_path)
    provider.add_note("BM25 uses an inverted index with idf and length normalisation.", title="bm25")
    provider.on_session_switch("sess-2", reset=True)
    assert provider.session_id == "sess-2" and provider._seen_turns == set()
    provider.sync_turn(*TURN)
    provider.on_session_end([])
    provider.shutdown()
    assert provider.engine is None
    assert provider.backup_paths() == [str(tmp_path / "memory.db")]
    reloaded = _provider(tmp_path)
    hits = reloaded.search("idf length normalisation", 2)
    assert hits and hits[0].chunk.path == "notes/bm25.md"
    assert reloaded.stats()["engine"]["chunks"] == 2
    reloaded.shutdown()


def test_uninitialised_provider_is_safe():
    provider = CacheAwareMemoryProvider()
    assert provider.search("x") == [] and provider.prefetch("knapsack budget") == ""
    assert json.loads(provider.handle_tool_call(SEARCH_TOOL, {"query": "x"}))["count"] == 0
    assert json.loads(provider.handle_tool_call(ADD_TOOL, {"text": "x"}))["added"] == 0
    provider.sync_turn(*TURN)
    provider.on_session_end([])
    provider.shutdown()
    assert provider.backup_paths() == [] and provider.stats()["provider"] == PROVIDER_NAME


def test_stats_shape(provider):
    provider.sync_turn(*TURN)
    stats = provider.stats()
    assert stats["turns_indexed"] == 1 and stats["writes"] is True and stats["agent_context"] == "primary"
    assert stats["engine"]["embedder"] == "hashed-ngram" and stats["db"].endswith("memory.db")
