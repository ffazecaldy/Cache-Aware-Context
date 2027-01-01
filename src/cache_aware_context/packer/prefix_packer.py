"""Prefix-stable context packer — Zone A (immutable) + Zone B (0/1 knapsack).

Two-zone layout for every LLM request:

- **Zone A — immutable static prefix**: system prompt + pinned repository map / long-term memory block.
  ``PrefixLock`` freezes it and computes a deterministic SHA-256 ``fingerprint`` over the block texts so
  byte-identity across turns can be asserted (the provider's KV / prompt cache stays warm). Zone A is never
  mutated or reordered; it changes only through an explicit ``reset()`` (compaction / session reset), which
  bumps a generation counter.
- **Zone B — dynamic suffix**: recent turns, retrieved memory chunks, tool outputs, lesson nodes and a
  guardrail steering message. ``knapsack_select`` chooses the blocks that maximise utility under the token
  budget with an **exact 0/1 knapsack** over token costs discretised *up* to ``quantum`` multiples
  (so the real cost never exceeds the budget), falling back to a deterministic value-density greedy when
  the DP table would be too large. Pinned blocks are always kept. Selected blocks keep their
  chronological / logical order.

Pure functions, standard library only.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .. import _native

QUANTUM = 32                 # token cost granularity for the DP
DP_CELL_LIMIT = 2_000_000    # items x capacity-quanta above this -> greedy (table of floats stays <= ~16 MB)


def estimate_tokens(text: str) -> int:
    """Deterministic cost model: ~4 characters per token, rounded; 0 for empty text."""
    if not text:
        return 0
    return max(1, (len(text) + 2) // 4)


@dataclass(frozen=True, slots=True)
class Block:
    """One candidate context block (cost in tokens, utility, pin flag, chronological order)."""
    block_id: str
    text: str = ""
    token_cost: int = 0
    utility: float = 1.0
    pinned: bool = False
    order: int = 0
    kind: str = "block"

    def __post_init__(self) -> None:
        if not self.token_cost:
            object.__setattr__(self, "token_cost", estimate_tokens(self.text))


@dataclass(frozen=True, slots=True)
class Selection:
    selected: tuple[Block, ...]
    dropped: tuple[Block, ...]
    budget: int
    total_cost: int
    method: str  # "all_fit" | "pinned_only" | "dp" | "greedy"
    quantum: int = 1  # token granularity the DP used (1 = exact real-cost optimum)

    @property
    def selected_ids(self) -> tuple[str, ...]:
        return tuple(b.block_id for b in self.selected)

    @property
    def dropped_ids(self) -> tuple[str, ...]:
        return tuple(b.block_id for b in self.dropped)


def _ordered(blocks: Iterable[Block]) -> list[Block]:
    return sorted(blocks, key=lambda b: (b.order, b.block_id))


def _dp_pick(free: Sequence[Block], costs_q: Sequence[int], capacity: int) -> list[Block]:
    """Exact 0/1 knapsack on discretised costs with the classic (items x capacity) table.

    ``dp[i][c]`` is the best utility using the first ``i`` items within ``c`` quanta. Reconstruction walks
    backwards and takes item ``i`` only when it strictly improved the table, so ties prefer the earlier
    item — deterministic for identical inputs.
    """
    n = len(free)
    previous = [0.0] * (capacity + 1)
    rows: list[list[float]] = [previous]
    for i, block in enumerate(free):
        weight, utility = costs_q[i], block.utility
        current = previous[:weight] + [max(previous[c], previous[c - weight] + utility) for c in range(weight, capacity + 1)]
        rows.append(current)
        previous = current
    chosen: list[Block] = []
    c = capacity
    for i in range(n, 0, -1):
        weight = costs_q[i - 1]
        if weight <= c and rows[i][c] != rows[i - 1][c]:
            chosen.append(free[i - 1])
            c -= weight
    return chosen


def _greedy_pick(free: Sequence[Block], costs_q: Sequence[int], capacity: int) -> list[Block]:
    """Value-density greedy fallback (utility per quantum), ties by chronological order."""
    ranked = sorted(range(len(free)), key=lambda i: (-(free[i].utility / costs_q[i]), free[i].order, free[i].block_id))
    chosen: list[Block] = []
    used = 0
    for i in ranked:
        if used + costs_q[i] <= capacity:
            chosen.append(free[i])
            used += costs_q[i]
    return chosen


def knapsack_select(blocks: Iterable[Block], budget: int, *, quantum: int | None = None) -> Selection:
    """Pick the highest-utility subset of ``blocks`` whose real token cost is <= ``budget``.

    Pinned blocks are always selected (pins override the budget). Free blocks are solved exactly by DP
    over costs rounded *up* to ``quantum`` multiples, so the selection never exceeds the budget. ``quantum`` is
    adaptive by default: the DP runs on **real token costs** (``quantum = 1``, exact optimum) whenever the table
    stays within ``DP_CELL_LIMIT`` cells and coarsens only for huge windows (the external audit showed a fixed
    32-token quantum dropped up to a whole small budget: ``remaining // 32 == 0`` quanta). When even the coarse
    table would be too large the density greedy is used. Output is in chronological order, deterministic.
    """
    items = _ordered(blocks)
    budget = max(0, int(budget))
    pinned = [b for b in items if b.pinned]
    free = [b for b in items if not b.pinned]
    pinned_cost = sum(b.token_cost for b in pinned)
    if not free:
        return Selection(tuple(pinned), (), budget, pinned_cost, "pinned_only")
    free_cost = sum(b.token_cost for b in free)
    if pinned_cost + free_cost <= budget:
        return Selection(tuple(items), (), budget, pinned_cost + free_cost, "all_fit")
    remaining = max(0, budget - pinned_cost)
    quantum = int(quantum) if quantum else max(1, math.ceil(len(free) * remaining / DP_CELL_LIMIT)) if remaining else 1
    capacity = remaining // quantum
    # DP on exact quanta: a zero-cost block is free (weight 0) — charging it 1 quantum was a real optimality loss on
    # tight budgets found by the brute-force oracle (with capacity 0 only the free blocks can still be taken).
    # The greedy needs a positive weight for its density ratio.
    costs_q = [math.ceil(b.token_cost / quantum) for b in free]
    if len(free) * capacity <= DP_CELL_LIMIT:
        native = _native.knapsack(costs_q, [b.utility for b in free], capacity)  # same DP, same tie-break, compiled
        method, chosen = "dp", ([free[i] for i in native] if native is not None else _dp_pick(free, costs_q, capacity))
    else:
        method, chosen = "greedy", _greedy_pick(free, [max(1, w) for w in costs_q], capacity)
    if capacity == 0:
        method = "pinned_only" if not chosen else method
    chosen_ids = {b.block_id for b in chosen}
    selected = _ordered(pinned + chosen)
    dropped = [b for b in items if not b.pinned and b.block_id not in chosen_ids]
    return Selection(tuple(selected), tuple(dropped), budget, sum(b.token_cost for b in selected), method, quantum)


def brute_force_utility(blocks: Iterable[Block], budget: int, *, quantum: int = QUANTUM) -> float:
    """Reference optimum over free blocks with the SAME quantum discretisation as the DP (tests only).

    Pinned blocks are always taken; their real cost is subtracted from the budget first.
    """
    items = _ordered(blocks)
    pinned_cost = sum(b.token_cost for b in items if b.pinned)
    free = [b for b in items if not b.pinned]
    capacity = max(0, budget - pinned_cost) // quantum
    costs_q = [math.ceil(b.token_cost / quantum) for b in free]   # zero-cost blocks are free, as in the DP
    best = 0.0
    for mask in range(1 << len(free)):
        cost = sum(costs_q[i] for i in range(len(free)) if mask >> i & 1)
        if cost <= capacity:
            best = max(best, sum(free[i].utility for i in range(len(free)) if mask >> i & 1))
    return best


def fingerprint_of(blocks: Iterable[Block]) -> str:
    """SHA-256 over ``block_id`` and ``text`` of every block, in order (native when the Rust core is loaded)."""
    blocks = list(blocks)
    native = _native.sha256_pairs([(b.block_id, b.text) for b in blocks])
    if native is not None:
        return native
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block.block_id.encode("utf-8", "surrogatepass"))
        digest.update(b"\x1f")
        digest.update(block.text.encode("utf-8", "surrogatepass"))
        digest.update(b"\x1e")
    return digest.hexdigest()


class PrefixLock:
    """Zone A holder: locked once per session, fingerprinted, re-locked only by explicit ``reset()``."""

    def __init__(self) -> None:
        self._blocks: tuple[Block, ...] = ()
        self._fingerprint: str | None = None
        self._locked = False
        self._generation = 0
        self._resets = 0

    @property
    def blocks(self) -> tuple[Block, ...]:
        return self._blocks

    @property
    def fingerprint(self) -> str | None:
        return self._fingerprint

    @property
    def locked(self) -> bool:
        return self._locked

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def resets(self) -> int:
        return self._resets

    @property
    def token_cost(self) -> int:
        return sum(b.token_cost for b in self._blocks)

    def lock(self, blocks: Iterable[Block]) -> str:
        """Freeze Zone A. Refuses to relock while locked unless ``reset()`` was called first."""
        if self._locked:
            raise RuntimeError("prefix already locked; call reset() for a controlled change")
        self._blocks = tuple(blocks)
        if not all(b.pinned for b in self._blocks):
            raise ValueError("Zone A blocks must be pinned")
        self._fingerprint = fingerprint_of(self._blocks)
        self._locked = True
        return self._fingerprint

    def matches(self, blocks: Iterable[Block]) -> bool:
        """True when ``blocks`` are byte-identical to the locked prefix."""
        candidate = tuple(blocks)
        return self._locked and fingerprint_of(candidate) == self._fingerprint

    def reset(self, blocks: Iterable[Block] | None = None) -> int:
        """Controlled reset (compaction / session reset / host changed the system prompt)."""
        self._generation += 1
        self._resets += 1
        self._blocks = ()
        self._fingerprint = None
        self._locked = False
        if blocks is not None:
            self.lock(blocks)
        return self._generation


@dataclass(frozen=True, slots=True)
class PackedRequest:
    fingerprint: str
    prefix_blocks: tuple[Block, ...]
    dynamic_blocks: tuple[Block, ...]
    dropped_blocks: tuple[Block, ...]
    budget_tokens: int
    prefix_tokens: int
    dynamic_tokens: int
    method: str

    @property
    def total_tokens(self) -> int:
        return self.prefix_tokens + self.dynamic_tokens

    def as_dict(self) -> dict:
        return {
            "fingerprint": self.fingerprint, "prefix_tokens": self.prefix_tokens, "dynamic_tokens": self.dynamic_tokens,
            "budget_tokens": self.budget_tokens, "method": self.method, "selected": [b.block_id for b in self.dynamic_blocks],
            "dropped": [b.block_id for b in self.dropped_blocks],
        }


def pack_request(lock: PrefixLock, candidates: Iterable[Block], *, budget_tokens: int) -> PackedRequest:
    """Zone A from ``lock`` (unchanged) + Zone B chosen by knapsack under ``budget_tokens``."""
    if not lock.locked:
        raise RuntimeError("prefix is not locked")
    prefix = lock.blocks
    selection = knapsack_select(candidates, budget_tokens - sum(b.token_cost for b in prefix))
    return PackedRequest(
        fingerprint=lock.fingerprint or "", prefix_blocks=prefix, dynamic_blocks=selection.selected,
        dropped_blocks=selection.dropped, budget_tokens=budget_tokens, prefix_tokens=lock.token_cost,
        dynamic_tokens=selection.total_cost, method=selection.method,
    )
