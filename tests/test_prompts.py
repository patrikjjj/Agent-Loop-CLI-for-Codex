import unittest

from agent_loop.instructions import build_cross_agent_context, build_instruction_context
from agent_loop.prompts import (
    CODE_REVIEW_SYSTEM,
    CONNECT_SYSTEM,
    LOOP_SYSTEM,
    PLAN_REVIEW_SYSTEM,
    build_code_system_instruction,
    build_code_user_payload,
    build_connect_system_instruction,
    build_connect_transcript_payload,
    build_connect_user_payload,
    build_loop_system_instruction,
    build_loop_user_payload,
    build_plan_system_instruction,
    build_plan_user_payload,
    build_role_context,
)


class PromptTests(unittest.TestCase):
    def test_plan_prompt_contains_required_sections_and_guardrails(self) -> None:
        self.assertIn("reviewer-optimizer", PLAN_REVIEW_SYSTEM)
        self.assertIn("Codex remains the primary builder", PLAN_REVIEW_SYSTEM)
        self.assertIn("STATUS: <OK | ISSUES_FOUND | BLOCKED>", PLAN_REVIEW_SYSTEM)
        self.assertIn("ISSUES:", PLAN_REVIEW_SYSTEM)
        self.assertIn("OPTIMIZATIONS:", PLAN_REVIEW_SYSTEM)
        self.assertIn("MISSING:", PLAN_REVIEW_SYSTEM)
        self.assertIn("RISKS:", PLAN_REVIEW_SYSTEM)
        self.assertIn("VERDICT:", PLAN_REVIEW_SYSTEM)

    def test_code_prompt_contains_required_sections_and_guardrails(self) -> None:
        self.assertIn("reviewer-optimizer", CODE_REVIEW_SYSTEM)
        self.assertIn("Codex remains the primary builder", CODE_REVIEW_SYSTEM)
        self.assertIn("file paths and line numbers", CODE_REVIEW_SYSTEM)
        self.assertIn("CRITICAL:", CODE_REVIEW_SYSTEM)
        self.assertIn("WARNINGS:", CODE_REVIEW_SYSTEM)
        self.assertIn("OPTIMIZATIONS:", CODE_REVIEW_SYSTEM)
        self.assertIn("SIMPLIFICATIONS:", CODE_REVIEW_SYSTEM)

    def test_connect_prompt_contains_guardrails(self) -> None:
        self.assertIn("Codex remains the primary builder", CONNECT_SYSTEM)
        self.assertIn("You are not a co-builder", CONNECT_SYSTEM)

    def test_loop_prompt_contains_guardrails(self) -> None:
        self.assertIn("inside an iterative loop", LOOP_SYSTEM)
        self.assertIn("AGENT_LOOP_REPORT", LOOP_SYSTEM)
        self.assertIn("primary executor", LOOP_SYSTEM)

    def test_plan_payload_includes_source_and_text(self) -> None:
        payload = build_plan_user_payload("Step 1\nStep 2", "inline prompt")
        self.assertIn("Source: inline prompt", payload)
        self.assertIn("PLAN:\nStep 1\nStep 2", payload)

    def test_code_payload_includes_source_and_text(self) -> None:
        payload = build_code_user_payload("1 | print('hi')", "main.py")
        self.assertIn("Source: main.py", payload)
        self.assertIn("CODE:\n1 | print('hi')", payload)

    def test_connect_payload_includes_context_when_present(self) -> None:
        payload = build_connect_user_payload(
            "Review this.",
            context_text="=== FILE: main.py ===\n1 | pass",
            context_label="files: 1",
        )
        self.assertIn("Codex request:\nReview this.", payload)
        self.assertIn("Source: files: 1", payload)
        self.assertIn("=== FILE: main.py ===", payload)

    def test_continue_payload_includes_session_and_transcript(self) -> None:
        payload = build_connect_transcript_payload(
            session_id="abc",
            messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "second"},
            ],
            prompt_text="third",
        )
        self.assertIn("Session ID: abc", payload)
        self.assertIn("USER:\nfirst", payload)
        self.assertIn("ASSISTANT:\nsecond", payload)
        self.assertIn("NEW USER MESSAGE:\nthird", payload)

    def test_build_instruction_context_reads_project_file(self) -> None:
        context = build_instruction_context("codex")
        self.assertIn("AGENTS.md", context)
        self.assertIn("agent-loop", context)

    def test_build_cross_agent_context_for_claude_includes_claude_file(self) -> None:
        context = build_cross_agent_context("codex", "claude")
        self.assertIn("CLAUDE.md", context)
        self.assertIn("agent-loop", context)

    def test_build_role_context_for_gemini_prefers_gemini_file(self) -> None:
        context = build_role_context("gemini")
        self.assertIn("GEMINI.md", context)
        self.assertNotIn("Project-level Gemini instructions are stored in `AGENTS.md`.", context)

    def test_plan_system_instruction_includes_role_context(self) -> None:
        system_instruction = build_plan_system_instruction("claude")
        self.assertIn("CLAUDE.md", system_instruction)
        self.assertIn("STATUS: <OK | ISSUES_FOUND | BLOCKED>", system_instruction)

    def test_code_system_instruction_includes_role_context(self) -> None:
        system_instruction = build_code_system_instruction("gemini")
        self.assertIn("GEMINI.md", system_instruction)
        self.assertIn("CRITICAL:", system_instruction)

    def test_connect_system_instruction_includes_role_context(self) -> None:
        system_instruction = build_connect_system_instruction("claude")
        self.assertIn("CLAUDE.md", system_instruction)
        self.assertIn("Follow Codex's prompt directly.", system_instruction)

    def test_loop_system_instruction_includes_contract(self) -> None:
        system_instruction = build_loop_system_instruction(finish_token="FINISHED")
        self.assertIn("AGENTS.md", system_instruction)
        self.assertIn("STATUS: CONTINUE|FINISHED|BLOCKED", system_instruction)
        self.assertIn("AGENT_LOOP_REPORT", system_instruction)

    def test_loop_user_payload_includes_goal_iteration_and_memory(self) -> None:
        payload = build_loop_user_payload(
            prompt_text="Optimize performance.",
            memory_text="# Agent Loop Memory\n\n## Iteration 1\nSTATUS: CONTINUE",
            iteration=2,
            max_iterations=5,
            finish_token="FINISHED",
        )
        self.assertIn("Iteration: 2 of 5", payload)
        self.assertIn("ORIGINAL GOAL:\nOptimize performance.", payload)
        self.assertIn("PRIOR MEMORY:\n# Agent Loop Memory", payload)
        self.assertIn("STATUS: FINISHED", payload)

