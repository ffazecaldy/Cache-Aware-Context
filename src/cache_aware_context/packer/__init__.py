"""Phase 3 systems layer: prefix-stable packing, session DAG pruning, loop guardrail (stdlib only)."""

from .dag_pruner import KIND_LESSON, KIND_TOOL_CALL, KIND_TOOL_RESULT, KIND_TURN, DeadEnd, LessonNode, Node, SessionDAG, call_signature, is_error_result
from .guardrail import KIND_CONSECUTIVE, KIND_CYCLE, GuardrailConfig, GuardrailDecision, LoopGuardrail, detect_cycle_tail, record_intervention
from .prefix_packer import QUANTUM, Block, PackedRequest, PrefixLock, Selection, estimate_tokens, fingerprint_of, knapsack_select, pack_request

__all__ = [
    "QUANTUM", "Block", "PackedRequest", "PrefixLock", "Selection", "estimate_tokens", "fingerprint_of", "knapsack_select", "pack_request",
    "KIND_TURN", "KIND_TOOL_CALL", "KIND_TOOL_RESULT", "KIND_LESSON", "Node", "DeadEnd", "LessonNode", "SessionDAG", "call_signature", "is_error_result",
    "KIND_CONSECUTIVE", "KIND_CYCLE", "GuardrailConfig", "GuardrailDecision", "LoopGuardrail", "detect_cycle_tail", "record_intervention",
]
