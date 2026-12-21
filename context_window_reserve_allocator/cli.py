"""CLI entrypoint for Context Window Reserve Allocator."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import (
    AllocationPolicy,
    AllocatorError,
    ContextItem,
    ContextSection,
    allocate_context_window,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Allocate LLM context budgets with strict output/thinking reserves.")
    parser.add_argument("--demo", action="store_true", help="Run built-in budget allocation demo.")
    parser.add_argument("--input", type=str, help="Path to JSON file with policy and items.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.print_help(sys.stderr)
        return 1

    try:
        if args.demo:
            items = [
                ContextItem("sys-rules", ContextSection.SYSTEM_INVARIANTS, tokens=350, priority=10.0, required=True),
                ContextItem("tool-set", ContextSection.TOOL_DEFINITIONS, tokens=500, priority=8.5),
                ContextItem("rag-core", ContextSection.RETRIEVED_EVIDENCE, tokens=900, priority=9.0, min_tokens=400),
                ContextItem("chat-old", ContextSection.CONVERSATION_HISTORY, tokens=700, priority=2.5, recency_order=1),
            ]
            policy = AllocationPolicy(max_window_tokens=2400, output_reserve_tokens=500, thinking_reserve_tokens=200)
        else:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            pol_raw = raw["policy"]
            ceilings = {
                ContextSection(k): int(v)
                for k, v in pol_raw.get("section_ceilings", {}).items()
            }
            policy = AllocationPolicy(
                max_window_tokens=int(pol_raw["max_window_tokens"]),
                output_reserve_tokens=int(pol_raw.get("output_reserve_tokens", 1024)),
                thinking_reserve_tokens=int(pol_raw.get("thinking_reserve_tokens", 0)),
                section_ceilings=ceilings,
                allow_partial_truncation=bool(pol_raw.get("allow_partial_truncation", True)),
            )
            items = [
                ContextItem(
                    item_id=i["item_id"],
                    section=ContextSection(i["section"]),
                    tokens=int(i["tokens"]),
                    priority=float(i.get("priority", 5.0)),
                    required=bool(i.get("required", False)),
                    min_tokens=i.get("min_tokens"),
                    recency_order=int(i.get("recency_order", 0)),
                )
                for i in raw.get("items", [])
            ]
        plan = allocate_context_window(items, policy)
        print(json.dumps(plan.to_dict(), indent=2))
        return 0
    except (OSError, KeyError, TypeError, ValueError, AllocatorError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
