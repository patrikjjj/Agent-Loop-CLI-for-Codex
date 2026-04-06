import tempfile
import unittest
from pathlib import Path

from agent_loop.loop_sessions import (
    append_iteration,
    create_run,
    finalize_run,
    load_run,
    memory_file_path,
    run_file_path,
)


class LoopSessionTests(unittest.TestCase):
    def test_create_run_writes_run_file_and_memory(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir:
            run = create_run(
                model_id="codex",
                backend="native_cli",
                working_dir=tmpdir,
                prompt_text="Optimize performance.",
                max_iterations=5,
                finish_token="FINISHED",
                done_file=None,
                metric_config=None,
                no_improvement_limit=2,
            )

            self.assertTrue(run_file_path(tmpdir, run["run_id"]).exists())
            self.assertTrue(memory_file_path(tmpdir, run["run_id"]).exists())
            loaded = load_run(tmpdir, run["run_id"])
            self.assertEqual(loaded["model_id"], "codex")
            self.assertEqual(loaded["status"], "RUNNING")

    def test_append_iteration_updates_run_and_memory(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir:
            run = create_run(
                model_id="codex",
                backend="native_cli",
                working_dir=tmpdir,
                prompt_text="Optimize performance.",
                max_iterations=5,
                finish_token="FINISHED",
                done_file=None,
                metric_config=None,
                no_improvement_limit=2,
            )

            append_iteration(
                run,
                iteration=1,
                prompt_text="Prompt text",
                response_text="Response text",
                record={
                    "iteration": 1,
                    "agent_status": "CONTINUE",
                    "agent_improvement": "BETTER",
                },
                memory_entry="## Iteration 1\nSTATUS: CONTINUE\nSUMMARY:\n- Did something",
            )

            loaded = load_run(tmpdir, run["run_id"])
            self.assertEqual(len(loaded["iterations"]), 1)
            self.assertEqual(loaded["iterations"][0]["prompt_file"], str(Path("iterations") / "001-prompt.txt"))
            memory_text = memory_file_path(tmpdir, run["run_id"]).read_text(encoding="utf-8")
            self.assertIn("## Iteration 1", memory_text)
            self.assertIn("- Did something", memory_text)

    def test_finalize_run_updates_status(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir:
            run = create_run(
                model_id="codex",
                backend="native_cli",
                working_dir=tmpdir,
                prompt_text="Optimize performance.",
                max_iterations=5,
                finish_token="FINISHED",
                done_file=None,
                metric_config=None,
                no_improvement_limit=2,
            )

            finalize_run(run, status="SUCCESS", stop_reason="agent-finished")

            loaded = load_run(tmpdir, run["run_id"])
            self.assertEqual(loaded["status"], "SUCCESS")
            self.assertEqual(loaded["stop_reason"], "agent-finished")
            self.assertIsNotNone(loaded["finished_at"])

