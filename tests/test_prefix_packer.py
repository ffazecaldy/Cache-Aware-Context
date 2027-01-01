"""Prefix-stable packer: 0/1 knapsack optimality, budget boundaries, Zone A byte-stability invariant."""

from __future__ import annotations

import random

import pytest

from cache_aware_context.packer.prefix_packer import (
    DP_CELL_LIMIT, QUANTUM, Block, PrefixLock, brute_force_utility, estimate_tokens, fingerprint_of, knapsack_select, pack_request,
)


def block(i, cost, utility=1.0, **kw):
    return Block(block_id=f"b{i}", text="x" * cost, token_cost=cost, utility=utility, order=i, **kw)


# -- knapsack ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(8))
def test_knapsack_matches_brute_force(seed):
    rng = random.Random(seed)
    items = [block(i, rng.randint(1, 90), round(rng.uniform(0.1, 3.0), 3)) for i in range(rng.randint(4, 11))]
    budget = rng.randint(40, 200)
    selection = knapsack_select(items, budget)
    assert selection.method in ("dp", "all_fit")
    assert sum(b.token_cost for b in selection.selected) <= budget
    if selection.method == "dp":  # small tables run the DP on real costs (quantum 1): the exact real-cost optimum
        assert selection.quantum == 1
        assert sum(b.utility for b in selection.selected) == pytest.approx(brute_force_utility(items, budget, quantum=1))


def test_knapsack_never_exceeds_budget_with_non_quantum_costs():
    items = [block(i, c) for i, c in enumerate((33, 65, 97, 100, 7, 129, 31))]
    for budget in (0, 1, 31, 32, 33, 64, 100, 150, 462, 463):
        selection = knapsack_select(items, budget)
        assert selection.total_cost <= budget, (budget, selection)
        assert set(selection.selected_ids) | set(selection.dropped_ids) == {b.block_id for b in items}


def test_budget_boundary_and_determinism():
    items = [block(0, 100, 2.0), block(1, 100, 1.0), block(2, 100, 3.0)]
    first = knapsack_select(items, 200)
    # small table -> the DP runs on real costs (quantum 1): exactly two items fit and the two most valuable win
    assert first.selected_ids == ("b0", "b2") and first.dropped_ids == ("b1",) and first.total_cost == 200 and first.method == "dp" and first.quantum == 1
    assert knapsack_select(list(reversed(items)), 200).selected_ids == ("b0", "b2")  # input order irrelevant
    assert knapsack_select(items, 223).selected_ids == ("b0", "b2")  # deterministic for the same capacity
    assert knapsack_select(items, 100).selected_ids == ("b2",)        # exactly one item fits: the most valuable
    # an explicit coarse quantum keeps the conservative behaviour: 100 -> 4 quanta (128), a 200 budget is 6 quanta -> one item
    coarse = knapsack_select(items, 200, quantum=32)
    assert coarse.selected_ids == ("b2",) and coarse.total_cost == 100 and coarse.quantum == 32
    two = knapsack_select(items, 256)
    assert two.selected_ids == ("b0", "b2") and two.total_cost == 200
    everything = knapsack_select(items, 300)
    assert everything.method == "all_fit" and everything.total_cost == 300 and everything.dropped == ()
    # conservative by construction: a block slightly over an exact fit is rounded up, never down
    assert knapsack_select([block(0, 33, 1.0)], 32).dropped_ids == ("b0",) and knapsack_select([block(0, 32, 1.0)], 32).method == "all_fit"


def test_pinned_blocks_always_kept_and_order_preserved():
    items = [block(0, 500, 0.1), block(1, 10, 5.0, pinned=True), block(2, 60, 1.0), block(3, 400, 9.0, pinned=True)]
    selection = knapsack_select(items, 100)
    assert "b1" in selection.selected_ids and "b3" in selection.selected_ids  # pins override the budget
    assert [b.order for b in selection.selected] == sorted(b.order for b in selection.selected)
    zero = knapsack_select(items, 0)
    assert zero.method == "pinned_only" and set(zero.selected_ids) == {"b1", "b3"} and set(zero.dropped_ids) == {"b0", "b2"}


def test_greedy_fallback_when_dp_table_too_large(monkeypatch):
    import cache_aware_context.packer.prefix_packer as module
    monkeypatch.setattr(module, "DP_CELL_LIMIT", 10)
    items = [block(i, 40 + i * 7, 1.0 + i * 0.1) for i in range(12)]
    selection = knapsack_select(items, 400, quantum=1)  # 12 x 400 cells > the patched limit -> density greedy
    assert selection.method == "greedy" and selection.total_cost <= 400 and selection.selected
    assert DP_CELL_LIMIT == 2_000_000  # the real constant is untouched (monkeypatch only)


def test_estimate_tokens_is_deterministic():
    assert estimate_tokens("") == 0 and estimate_tokens("abcd") == 1 and estimate_tokens("abc") == 1 and estimate_tokens("x" * 1001) == 250


# -- Zone A ------------------------------------------------------------------------------------------

def test_prefix_lock_byte_stability_invariant_across_turns():
    zone_a = [Block(block_id="sys", text="You are Hermes.\nRules...", pinned=True, order=0, kind="system"),
              Block(block_id="map", text="repo map: a.py, b.py", pinned=True, order=1, kind="system")]
    lock = PrefixLock()
    fingerprint = lock.lock(zone_a)
    assert lock.locked and lock.fingerprint == fingerprint == fingerprint_of(zone_a)
    with pytest.raises(RuntimeError):
        lock.lock(zone_a)  # never relock without a controlled reset
    rng = random.Random(3)
    dynamic_texts = []
    for turn in range(25):  # the dynamic zone grows and changes every turn; Zone A must not move
        words = [rng.choice(["alpha", "beta", "gamma", str(rng.randint(0, 99))]) for _ in range(rng.randint(50, 400))]
        dynamic_texts.append(f"turn {turn}: " + " ".join(words))
        candidates = [Block(block_id=f"d{i}", text=t, utility=1.0 + i / len(dynamic_texts), order=i + 2) for i, t in enumerate(dynamic_texts)]
        packed = pack_request(lock, candidates, budget_tokens=3_000)
        assert packed.fingerprint == fingerprint and packed.fingerprint == lock.fingerprint
        assert packed.prefix_blocks is lock.blocks and [b.text for b in packed.prefix_blocks] == [b.text for b in zone_a]
        assert packed.prefix_tokens == lock.token_cost and packed.total_tokens <= 3_000 + sum(b.token_cost for b in zone_a) - packed.prefix_tokens
        assert packed.prefix_tokens + packed.dynamic_tokens <= 3_000
        assert [b.order for b in packed.dynamic_blocks] == sorted(b.order for b in packed.dynamic_blocks)
    assert lock.generation == 0 and lock.resets == 0


def test_prefix_lock_controlled_reset():
    lock = PrefixLock()
    a = [Block("a", "system A", pinned=True)]
    b = [Block("b", "system B", pinned=True)]
    fp = lock.lock(a)
    assert lock.matches(a) and not lock.matches(b)
    assert lock.reset(b) == 1 and lock.resets == 1 and lock.locked and lock.fingerprint != fp and lock.matches(b)
    lock.reset()
    assert not lock.locked and lock.fingerprint is None and lock.blocks == ()
    with pytest.raises(RuntimeError):
        pack_request(lock, [Block("x", "y")], budget_tokens=10)
    with pytest.raises(ValueError):
        lock.lock([Block("c", "not pinned")])


def test_fingerprint_depends_on_every_byte_and_order():
    x = Block("x", "abc", pinned=True)
    assert fingerprint_of([x]) != fingerprint_of([Block("x", "abd", pinned=True)])
    assert fingerprint_of([x, Block("y", "abc", pinned=True)]) != fingerprint_of([Block("y", "abc", pinned=True), x])
    assert fingerprint_of([x]) == fingerprint_of([Block("x", "abc", pinned=True, order=9)])  # order/metadata do not count


def test_quantum_constant():
    assert QUANTUM == 32
