import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from agent_loop import connect
from agent_loop.errors import PartialResultsError, ReviewError


class ConnectCLITests(unittest.TestCase):
    def test_help_without_subcommand_prints_help(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = connect.main([])

        self.assertEqual(exit_code, 0)
        self.assertIn("agent-connect", stdout.getvalue())
        self.assertIn("models", stdout.getvalue())
        self.assertIn("ask", stdout.getvalue())
        self.assertIn("review", stdout.getvalue())

    def test_models_prints_registry(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("agent_loop.connect.format_model_rows", return_value="MODEL rows"),
            redirect_stdout(stdout),
        ):
            exit_code = connect.main(["models"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "MODEL rows\n")

    def test_ask_accepts_multiple_models_and_files(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("agent_loop.connect.ask_models", return_value=[{"model_id": "gemini-pro"}]) as ask_models,
            mock.patch("agent_loop.connect.format_ask_results", return_value="RESULT"),
            mock.patch(
                "agent_loop.connect.build_code_context",
                return_value=("CTX", "files: 2", "c:\\CLItool"),
            ),
            redirect_stdout(stdout),
        ):
            exit_code = connect.main(
                [
                    "ask",
                    "--model",
                    "claude-sonnet",
                    "gemini-pro",
                    "--prompt",
                    "Review this code",
                    "--file",
                    "a.py",
                    "b.py",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "RESULT\n")
        ask_models.assert_called_once_with(
            ["claude-sonnet", "gemini-pro"],
            "Review this code",
            working_dir="c:\\CLItool",
            context_text="CTX",
            context_label="files: 2",
        )

    def test_ask_accepts_prompt_file(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("agent_loop.connect.ask_models", return_value=[{"model_id": "codex"}]) as ask_models,
            mock.patch("agent_loop.connect.format_ask_results", return_value="RESULT"),
            mock.patch("agent_loop.connect.load_text_file", return_value="Prompt from file"),
            redirect_stdout(stdout),
        ):
            exit_code = connect.main(
                ["ask", "--model", "codex", "--prompt-file", "prompt.txt"]
            )

        self.assertEqual(exit_code, 0)
        ask_models.assert_called_once_with(
            ["codex"],
            "Prompt from file",
            working_dir=mock.ANY,
            context_text=None,
            context_label=None,
        )

    def test_continue_accepts_session_and_prompt(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch(
                "agent_loop.connect.continue_session",
                return_value={"session_id": "abc"},
            ) as continue_session,
            mock.patch("agent_loop.connect.format_ask_results", return_value="RESULT"),
            redirect_stdout(stdout),
        ):
            exit_code = connect.main(
                ["continue", "--session", "abc", "--prompt", "One more question"]
            )

        self.assertEqual(exit_code, 0)
        continue_session.assert_called_once_with(
            "abc",
            "One more question",
            working_dir=mock.ANY,
            context_text=None,
            context_label=None,
        )

    def test_review_plan_accepts_prompt(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("agent_loop.connect.run_plan_review", return_value="STATUS: OK") as run_review,
            redirect_stdout(stdout),
        ):
            exit_code = connect.main(
                ["review", "plan", "--model", "claude", "--prompt", "Ship a small CLI"]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "STATUS: OK\n")
        run_review.assert_called_once_with(
            model_alias="claude",
            prompt="Ship a small CLI",
            file_path=None,
        )

    def test_review_code_accepts_project(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("agent_loop.connect.run_code_review", return_value="STATUS: OK") as run_review,
            redirect_stdout(stdout),
        ):
            exit_code = connect.main(
                ["review", "code", "--model", "gemini", "--project", "."]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "STATUS: OK\n")
        run_review.assert_called_once_with(
            model_alias="gemini",
            file_paths=None,
            project_path=".",
        )

    def test_review_code_requires_file_or_project(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            connect.main(["review", "code", "--model", "claude"])

        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("one of the arguments --file --project is required", stderr.getvalue())

    def test_runtime_errors_go_to_stderr(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch(
                "agent_loop.connect.ask_models",
                side_effect=ReviewError("provider blew up"),
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = connect.main(
                ["ask", "--model", "claude-sonnet", "--prompt", "Review this"]
            )

        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("Error: provider blew up", stderr.getvalue())

    def test_partial_results_print_before_error(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch(
                "agent_loop.connect.ask_models",
                side_effect=PartialResultsError(
                    "gemini-pro failed: boom",
                    results=[{"model_id": "codex"}],
                    failures=["gemini-pro"],
                ),
            ),
            mock.patch("agent_loop.connect.format_ask_results", return_value="PARTIAL"),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = connect.main(
                ["ask", "--model", "codex", "gemini-pro", "--prompt", "Review this"]
            )

        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout.getvalue(), "PARTIAL\n")
        self.assertIn("Error: gemini-pro failed: boom", stderr.getvalue())

    def test_write_line_falls_back_on_encoding_errors(self) -> None:
        class FakeStream:
            encoding = "ascii"

            def __init__(self) -> None:
                self.value = ""

            def write(self, text: str) -> int:
                text.encode(self.encoding)
                self.value += text
                return len(text)

            def flush(self) -> None:
                return None

        stream = FakeStream()
        connect._write_line(stream, "unicode \u2192 review")
        self.assertEqual(stream.value, "unicode ? review\n")

