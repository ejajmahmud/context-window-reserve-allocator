"""Unit tests for context_window_reserve_allocator."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from context_window_reserve_allocator import (
    AllocationPolicy,
    AllocatorError,
    ContextItem,
    ContextSection,
    allocate_context_window,
)
from context_window_reserve_allocator.cli import main as cli_main


class TestContextWindowReserveAllocator(unittest.TestCase):
    def test_locks_reserves_and_supports_partial_truncation(self) -> None:
        items = [
            ContextItem("sys", ContextSection.SYSTEM_INVARIANTS, tokens=300, priority=10.0, required=True),
            ContextItem("rag", ContextSection.RETRIEVED_EVIDENCE, tokens=800, priority=9.0, min_tokens=300),
            ContextItem("hist", ContextSection.CONVERSATION_HISTORY, tokens=600, priority=2.0),
        ]
        pol = AllocationPolicy(max_window_tokens=1500, output_reserve_tokens=300, thinking_reserve_tokens=200)
        plan = allocate_context_window(items, pol)
        self.assertEqual(plan.reserved_headroom_tokens, 500)
        self.assertEqual(plan.available_input_budget, 1000)
        self.assertEqual(plan.input_tokens_allocated, 1000)
        self.assertEqual(plan.partial_item_ids, ("rag",))
        self.assertEqual(plan.trimmed_item_ids, ("hist",))

    def test_respects_section_ceilings(self) -> None:
        items = [
            ContextItem("sys", ContextSection.SYSTEM_INVARIANTS, tokens=200, required=True),
            ContextItem("rag1", ContextSection.RETRIEVED_EVIDENCE, tokens=600, priority=9.0),
            ContextItem("hist1", ContextSection.CONVERSATION_HISTORY, tokens=300, priority=5.0),
        ]
        pol = AllocationPolicy(
            max_window_tokens=2000,
            output_reserve_tokens=400,
            section_ceilings={ContextSection.RETRIEVED_EVIDENCE: 500},
        )
        plan = allocate_context_window(items, pol)
        self.assertEqual(plan.trimmed_item_ids, ("rag1",))
        self.assertEqual(plan.section_usage["conversation_history"], 300)

    def test_validation_and_infeasible_required_errors(self) -> None:
        with self.assertRaises(AllocatorError):
            AllocationPolicy(max_window_tokens=1000, output_reserve_tokens=800, thinking_reserve_tokens=300)
        with self.assertRaises(AllocatorError):
            allocate_context_window(
                [ContextItem("req", ContextSection.SYSTEM_INVARIANTS, tokens=900, required=True)],
                AllocationPolicy(max_window_tokens=1000, output_reserve_tokens=300),
            )
        with self.assertRaises(AllocatorError):
            ContextItem("bad", ContextSection.TOOL_DEFINITIONS, tokens=100, min_tokens=150)

    def test_disallows_partial_truncation_when_configured(self) -> None:
        items = [
            ContextItem("sys", ContextSection.SYSTEM_INVARIANTS, tokens=200, required=True),
            ContextItem("rag", ContextSection.RETRIEVED_EVIDENCE, tokens=700, priority=8.0, min_tokens=200),
        ]
        pol = AllocationPolicy(max_window_tokens=1000, output_reserve_tokens=300, allow_partial_truncation=False)
        plan = allocate_context_window(items, pol)
        self.assertEqual(plan.partial_item_ids, ())
        self.assertEqual(plan.trimmed_item_ids, ("rag",))
        self.assertEqual(plan.remaining_slack_tokens, 500)

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["reserved_headroom_tokens"], 700)

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "budget.json"
            p.write_text(
                json.dumps({
                    "policy": {"max_window_tokens": 1200, "output_reserve_tokens": 200, "thinking_reserve_tokens": 100},
                    "items": [
                        {"item_id": "s1", "section": "system_invariants", "tokens": 200, "required": True},
                        {"item_id": "t1", "section": "tool_definitions", "tokens": 400, "priority": 8.0},
                    ],
                }),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            parsed = json.loads(out.getvalue())
            self.assertEqual(parsed["input_tokens_allocated"], 600)

        err = io.StringIO()
        with redirect_stderr(err):
            rc3 = cli_main([])
        self.assertEqual(rc3, 1)


if __name__ == "__main__":
    unittest.main()
