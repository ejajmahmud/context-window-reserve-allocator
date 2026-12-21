"""Core priority-weighted context window allocator with output/thinking reserves."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class AllocatorError(ValueError):
    """Raised when window reserves, section constraints, or required items are infeasible."""


class ContextSection(str, Enum):
    """Standard sections competing for context window tokens."""

    SYSTEM_INVARIANTS = "system_invariants"
    TOOL_DEFINITIONS = "tool_definitions"
    RETRIEVED_EVIDENCE = "retrieved_evidence"
    CONVERSATION_HISTORY = "conversation_history"


DEFAULT_SECTION_WEIGHTS: Dict[ContextSection, float] = {
    ContextSection.SYSTEM_INVARIANTS: 1.50,
    ContextSection.TOOL_DEFINITIONS: 1.25,
    ContextSection.RETRIEVED_EVIDENCE: 1.10,
    ContextSection.CONVERSATION_HISTORY: 0.90,
}


@dataclass(frozen=True)
class ContextItem:
    """Candidate item requesting token budget inside a context section."""

    item_id: str
    section: ContextSection
    tokens: int
    priority: float = 5.0
    required: bool = False
    min_tokens: Optional[int] = None
    recency_order: int = 0

    def __post_init__(self) -> None:
        if not self.item_id or not self.item_id.strip():
            raise AllocatorError("item_id must be non-empty")
        if self.tokens < 0:
            raise AllocatorError(f"tokens must be >= 0 for {self.item_id}")
        if self.priority < 0:
            raise AllocatorError(f"priority must be >= 0 for {self.item_id}")
        if self.min_tokens is not None:
            if self.min_tokens < 1 or self.min_tokens > self.tokens:
                raise AllocatorError(f"min_tokens must be in [1, tokens] for {self.item_id}")


@dataclass(frozen=True)
class AllocationPolicy:
    """Window limits, reserved headroom, and per-section floor/ceiling rules."""

    max_window_tokens: int
    output_reserve_tokens: int = 1024
    thinking_reserve_tokens: int = 0
    section_ceilings: Dict[ContextSection, int] = field(default_factory=dict)
    section_weights: Dict[ContextSection, float] = field(default_factory=lambda: dict(DEFAULT_SECTION_WEIGHTS))
    allow_partial_truncation: bool = True

    def __post_init__(self) -> None:
        if self.max_window_tokens < 1:
            raise AllocatorError("max_window_tokens must be >= 1")
        if self.output_reserve_tokens < 0 or self.thinking_reserve_tokens < 0:
            raise AllocatorError("reserve token counts must be >= 0")
        if self.output_reserve_tokens + self.thinking_reserve_tokens >= self.max_window_tokens:
            raise AllocatorError("output + thinking reserve must leave > 0 input tokens")
        for sec, cap in self.section_ceilings.items():
            if cap < 0:
                raise AllocatorError(f"ceiling for {sec.value} must be >= 0")


@dataclass(frozen=True)
class AllocatedItem:
    """Per-item budget decision (full, partial, or dropped)."""

    item_id: str
    section: ContextSection
    requested_tokens: int
    allocated_tokens: int
    status: str  # kept | partial | dropped
    utility_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "section": self.section.value,
            "requested_tokens": self.requested_tokens,
            "allocated_tokens": self.allocated_tokens,
            "status": self.status,
            "utility_score": round(self.utility_score, 4),
        }


@dataclass(frozen=True)
class AllocationPlan:
    """Complete token allocation manifest across input sections and reserved headroom."""

    max_window_tokens: int
    reserved_headroom_tokens: int
    output_reserve_tokens: int
    thinking_reserve_tokens: int
    available_input_budget: int
    input_tokens_allocated: int
    remaining_slack_tokens: int
    section_usage: Dict[str, int]
    allocated_items: Tuple[AllocatedItem, ...]
    trimmed_item_ids: Tuple[str, ...]
    partial_item_ids: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_window_tokens": self.max_window_tokens,
            "reserved_headroom_tokens": self.reserved_headroom_tokens,
            "output_reserve_tokens": self.output_reserve_tokens,
            "thinking_reserve_tokens": self.thinking_reserve_tokens,
            "available_input_budget": self.available_input_budget,
            "input_tokens_allocated": self.input_tokens_allocated,
            "remaining_slack_tokens": self.remaining_slack_tokens,
            "section_usage": dict(self.section_usage),
            "allocated_items": [i.to_dict() for i in self.allocated_items],
            "trimmed_item_ids": list(self.trimmed_item_ids),
            "partial_item_ids": list(self.partial_item_ids),
        }


def allocate_context_window(
    items: Sequence[ContextItem],
    policy: AllocationPolicy,
) -> AllocationPlan:
    """Allocates window tokens while guaranteeing output/thinking reserves and invariants."""
    if not items:
        raise AllocatorError("items must not be empty")

    reserved_headroom = policy.output_reserve_tokens + policy.thinking_reserve_tokens
    available_input = policy.max_window_tokens - reserved_headroom

    seen_ids = set()
    for it in items:
        if it.item_id in seen_ids:
            raise AllocatorError(f"duplicate item_id: {it.item_id}")
        seen_ids.add(it.item_id)

    section_used: Dict[ContextSection, int] = {sec: 0 for sec in ContextSection}
    decisions: Dict[str, AllocatedItem] = {}
    remaining = available_input

    def _utility(it: ContextItem) -> float:
        w = policy.section_weights.get(it.section, 1.0)
        return (it.priority * w) + (0.01 * it.recency_order)

    def _section_room(sec: ContextSection) -> int:
        if sec not in policy.section_ceilings:
            return remaining
        return max(0, policy.section_ceilings[sec] - section_used[sec])

    # Pass 1: Allocate required items first
    for it in items:
        if not it.required:
            continue
        if it.tokens > remaining:
            raise AllocatorError(
                f"required item '{it.item_id}' ({it.tokens} tokens) exceeds remaining input budget ({remaining})"
            )
        if it.tokens > _section_room(it.section):
            raise AllocatorError(
                f"required item '{it.item_id}' exceeds section ceiling for {it.section.value}"
            )
        section_used[it.section] += it.tokens
        remaining -= it.tokens
        decisions[it.item_id] = AllocatedItem(
            item_id=it.item_id,
            section=it.section,
            requested_tokens=it.tokens,
            allocated_tokens=it.tokens,
            status="kept",
            utility_score=_utility(it),
        )

    # Pass 2: Rank optional items by utility density (utility / sqrt(tokens))
    optional_items = [it for it in items if not it.required]
    optional_items.sort(
        key=lambda it: (
            -(_utility(it) / max(1.0, (it.tokens ** 0.5))),
            -_utility(it),
            it.item_id,
        )
    )

    trimmed_ids: List[str] = []
    partial_ids: List[str] = []

    for it in optional_items:
        util = _utility(it)
        cap_room = min(remaining, _section_room(it.section))
        if it.tokens <= cap_room:
            section_used[it.section] += it.tokens
            remaining -= it.tokens
            decisions[it.item_id] = AllocatedItem(
                item_id=it.item_id,
                section=it.section,
                requested_tokens=it.tokens,
                allocated_tokens=it.tokens,
                status="kept",
                utility_score=util,
            )
        elif (
            policy.allow_partial_truncation
            and it.min_tokens is not None
            and cap_room >= it.min_tokens
        ):
            alloc = cap_room
            section_used[it.section] += alloc
            remaining -= alloc
            partial_ids.append(it.item_id)
            decisions[it.item_id] = AllocatedItem(
                item_id=it.item_id,
                section=it.section,
                requested_tokens=it.tokens,
                allocated_tokens=alloc,
                status="partial",
                utility_score=util,
            )
        else:
            trimmed_ids.append(it.item_id)
            decisions[it.item_id] = AllocatedItem(
                item_id=it.item_id,
                section=it.section,
                requested_tokens=it.tokens,
                allocated_tokens=0,
                status="dropped",
                utility_score=util,
            )

    ordered_results = tuple(decisions[it.item_id] for it in items)
    input_allocated = available_input - remaining
    usage_str = {sec.value: val for sec, val in section_used.items()}

    return AllocationPlan(
        max_window_tokens=policy.max_window_tokens,
        reserved_headroom_tokens=reserved_headroom,
        output_reserve_tokens=policy.output_reserve_tokens,
        thinking_reserve_tokens=policy.thinking_reserve_tokens,
        available_input_budget=available_input,
        input_tokens_allocated=input_allocated,
        remaining_slack_tokens=remaining,
        section_usage=usage_str,
        allocated_items=ordered_results,
        trimmed_item_ids=tuple(trimmed_ids),
        partial_item_ids=tuple(partial_ids),
    )
