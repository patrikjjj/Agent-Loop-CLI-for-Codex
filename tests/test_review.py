import shutil
import unittest
from pathlib import Path
from unittest import mock

from agent_loop.errors import FileLoadError, ReviewError
from agent_loop.review import (
    add_line_numbers,
    build_code_context,
    collect_project_files,
    load_text_file,
    run_code_review,
    run_plan_review,
)


class DummyProvider:
    def __init__(self) -> None:
        self.calls = []

    def review(self, system_instruction: str, user_payload: str) -> str:
        self.calls.append((system_instruction, user_payload))
        return "STATUS: OK"


class ReviewTests(unittest.TestCase):
    def test_load_text_file_reads_utf8(self) -> None:
        path = Path.cwd() / ".tmp_review_plan.txt"
        if path.exists():
            path.unlink()
        path.write_text("hello\nworld\n", encoding="utf-8")
        try:
            text = load_text_file(str(path))
            self.assertEqual(text, "hello\nworld\n")
        finally:
            path.unlink(missing_ok=True)

    def test_load_text_file_rejects_missing_file(self) -> None:
        with self.assertRaises(FileLoadError) as ctx:
            load_text_file("does-not-exist.txt")
        self.assertIn("file not found", str(ctx.exception))

    def test_load_text_file_rejects_empty_file(self) -> None:
        path = Path.cwd() / ".tmp_review_empty.txt"
        if path.exists():
            path.unlink()
        path.write_text("   \n", encoding="utf-8")
        try:
            with self.assertRaises(FileLoadError) as ctx:
                load_text_file(str(path))
            self.assertIn("file is empty", str(ctx.exception))
        finally:
            path.unlink(missing_ok=True)

    def test_load_text_file_rejects_non_utf8_content(self) -> None:
        path = Path.cwd() / ".tmp_review_binary.bin"
        if path.exists():
            path.unlink()
        path.write_bytes(b"\xff\xfe\x00\x00")
        try:
            with self.assertRaises(FileLoadError) as ctx:
                load_text_file(str(path))
            self.assertIn("not valid UTF-8 text", str(ctx.exception))
        finally:
            path.unlink(missing_ok=True)

    def test_add_line_numbers(self) -> None:
        numbered = add_line_numbers("alpha\nbeta")
        self.assertEqual(numbered, "1 | alpha\n2 | beta")

    def test_build_code_context_accepts_multiple_files(self) -> None:
        first = Path.cwd() / ".tmp_first.py"
        second = Path.cwd() / ".tmp_second.py"
        first.write_text("print('a')\n", encoding="utf-8")
        second.write_text("print('b')\n", encoding="utf-8")
        try:
            code_text, source_label, working_dir = build_code_context(
                file_paths=[str(first), str(second)],
            )
            self.assertEqual(source_label, "files: 2")
            self.assertIn(f"=== FILE: {first.resolve()} ===", code_text)
            self.assertIn(f"=== FILE: {second.resolve()} ===", code_text)
            self.assertTrue(working_dir)
        finally:
            first.unlink(missing_ok=True)
            second.unlink(missing_ok=True)

    def test_collect_project_files_skips_ignored_dirs(self) -> None:
        project_dir = Path.cwd() / ".tmp_project_review"
        ignored_dir = project_dir / "__pycache__"
        kept_file = project_dir / "app.py"
        ignored_file = ignored_dir / "cached.py"
        project_dir.mkdir(exist_ok=True)
        ignored_dir.mkdir(exist_ok=True)
        kept_file.write_text("print('ok')\n", encoding="utf-8")
        ignored_file.write_text("print('skip')\n", encoding="utf-8")
        try:
            files = collect_project_files(str(project_dir))
            self.assertEqual(files, [kept_file.resolve()])
        finally:
            shutil.rmtree(project_dir, ignore_errors=True)

    def test_run_plan_review_uses_inline_prompt(self) -> None:
        provider = DummyProvider()
        with mock.patch("agent_loop.review.create_provider", return_value=provider):
            result = run_plan_review("claude", "Step 1", None)

        self.assertEqual(result, "STATUS: OK")
        system_instruction, user_payload = provider.calls[0]
        self.assertIn("CLAUDE.md", system_instruction)
        self.assertIn("PLAN:\nStep 1", user_payload)

    def test_run_plan_review_rejects_empty_prompt(self) -> None:
        with self.assertRaises(ReviewError) as ctx:
            run_plan_review("claude", "   ", None)
        self.assertIn("prompt is empty", str(ctx.exception))

    def test_run_code_review_numbers_lines_before_calling_provider(self) -> None:
        provider = DummyProvider()
        path = Path.cwd() / ".tmp_review_sample.py"
        if path.exists():
            path.unlink()
        path.write_text("print('a')\nprint('b')\n", encoding="utf-8")
        try:
            with mock.patch("agent_loop.review.create_provider", return_value=provider):
                result = run_code_review("gemini", file_paths=[str(path)])
            self.assertEqual(result, "STATUS: OK")
            system_instruction, user_payload = provider.calls[0]
            self.assertIn("AGENTS.md", system_instruction)
            self.assertIn("Source: files: 1", user_payload)
            self.assertIn("1 | print('a')", user_payload)
            self.assertIn("2 | print('b')", user_payload)
        finally:
            path.unlink(missing_ok=True)

    def test_run_code_review_accepts_project(self) -> None:
        provider = DummyProvider()
        project_dir = Path.cwd() / ".tmp_project_code_review"
        file_a = project_dir / "a.py"
        file_b = project_dir / "subdir" / "b.py"
        file_b.parent.mkdir(parents=True, exist_ok=True)
        file_a.write_text("print('a')\n", encoding="utf-8")
        file_b.write_text("print('b')\n", encoding="utf-8")
        try:
            with mock.patch("agent_loop.review.create_provider", return_value=provider):
                result = run_code_review("claude", project_path=str(project_dir))
            self.assertEqual(result, "STATUS: OK")
            _, user_payload = provider.calls[0]
            self.assertIn("Source: project:", user_payload)
            self.assertIn("=== FILE: a.py ===", user_payload)
            self.assertIn("=== FILE: subdir\\b.py ===", user_payload)
        finally:
            shutil.rmtree(project_dir, ignore_errors=True)

