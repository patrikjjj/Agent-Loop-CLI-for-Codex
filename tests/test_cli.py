import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from agent_loop import cli
from agent_loop.errors import ReviewError


class CLITests(unittest.TestCase):
    def test_plan_accepts_prompt(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch("agent_loop.cli.run_plan_review", return_value="STATUS: OK") as run_review,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = cli.main(
                ["plan", "--model", "claude", "--prompt", "Ship a tiny CLI."]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "STATUS: OK\n")
        self.assertEqual(stderr.getvalue(), "")
        run_review.assert_called_once_with(
            model_alias="claude",
            prompt="Ship a tiny CLI.",
            file_path=None,
        )

    def test_plan_accepts_file(self) -> None:
        plan_path = Path.cwd() / ".tmp_test_plan.md"
        if plan_path.exists():
            plan_path.unlink()
        plan_path.write_text("Do the minimum useful thing.\n", encoding="utf-8")

        try:
            stdout = io.StringIO()
            with (
                mock.patch("agent_loop.cli.run_plan_review", return_value="STATUS: OK") as run_review,
                redirect_stdout(stdout),
            ):
                exit_code = cli.main(
                    ["plan", "--model", "gemini", "--file", str(plan_path)]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(stdout.getvalue(), "STATUS: OK\n")
            run_review.assert_called_once_with(
                model_alias="gemini",
                prompt=None,
                file_path=str(plan_path),
            )
        finally:
            plan_path.unlink(missing_ok=True)

    def test_plan_rejects_both_prompt_and_file(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            cli.main(
                [
                    "plan",
                    "--model",
                    "claude",
                    "--prompt",
                    "x",
                    "--file",
                    "plan.md",
                ]
            )

        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("not allowed with argument", stderr.getvalue())

    def test_plan_rejects_missing_prompt_and_file(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            cli.main(["plan", "--model", "claude"])

        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("one of the arguments --prompt --file is required", stderr.getvalue())

    def test_code_accepts_multiple_files(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("agent_loop.cli.run_code_review", return_value="STATUS: OK") as run_review,
            redirect_stdout(stdout),
        ):
            exit_code = cli.main(
                ["code", "--model", "gemini", "--file", "a.py", "b.py"]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "STATUS: OK\n")
        run_review.assert_called_once_with(
            model_alias="gemini",
            file_paths=["a.py", "b.py"],
            project_path=None,
        )

    def test_code_accepts_project(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("agent_loop.cli.run_code_review", return_value="STATUS: OK") as run_review,
            redirect_stdout(stdout),
        ):
            exit_code = cli.main(["code", "--model", "claude", "--project", "."])

        self.assertEqual(exit_code, 0)
        run_review.assert_called_once_with(
            model_alias="claude",
            file_paths=None,
            project_path=".",
        )

    def test_code_requires_file_or_project(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            cli.main(["code", "--model", "gemini"])

        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("one of the arguments --file --project is required", stderr.getvalue())

    def test_invalid_model_is_rejected(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            cli.main(["plan", "--model", "other", "--prompt", "x"])

        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("invalid choice", stderr.getvalue())

    def test_runtime_errors_go_to_stderr(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch(
                "agent_loop.cli.run_code_review",
                side_effect=ReviewError("provider blew up"),
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = cli.main(["code", "--model", "claude", "--file", "main.py"])

        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("Error: provider blew up", stderr.getvalue())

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
        cli._write_line(stream, "unicode \u2192 review")
        self.assertEqual(stream.value, "unicode ? review\n")

