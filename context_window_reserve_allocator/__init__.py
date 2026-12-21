"""Context Window Reserve Allocator for strict LLM token budgeting and headroom reservation."""
from .core import (
    AllocatedItem,
    AllocationPlan,
    AllocationPolicy,
    AllocatorError,
    ContextItem,
    ContextSection,
    allocate_context_window,
)

__version__ = "0.1.0"
__all__ = [
    "AllocatedItem",
    "AllocationPlan",
    "AllocationPolicy",
    "AllocatorError",
    "ContextItem",
    "ContextSection",
    "allocate_context_window",
]
