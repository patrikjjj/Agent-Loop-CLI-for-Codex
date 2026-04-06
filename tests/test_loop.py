import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from agent_loop import loop
from agent_loop.errors import ReviewError
from agent_loop.loop_sessions import load_run


def _report(
    *,
    status: str = "CONTINUE",
    improvement: str = "BETTER",
    metric: str = "NA",
) -> str:
    return (
        "Work completed.\n\n"
        "AGENT_LOOP_REPORT\n"
        f"STATUS: {status}\n"
        f"IMPROVEMENT: {improvement}\n"
        f"METRIC: {metric}\n"
        "SUMMARY:\n"
        "- Tried something\n"
        "NEXT:\n"
        "- Try another thing\n"
    )


class LoopCLITests(unittest.TestCase):
    def test_help_without_topic_prints_general_help_and_guide(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = loop.main(["help"])

        self.assertEqual(exit_code, 0)
        self.assertIn("usage: agent-loop", stdout.getvalue())
        self.assertIn("agent-loop guide for Codex", stdout.getvalue())
        self.assertIn("Flags and defaults:", stdout.getvalue())
        self.assertIn("Exit codes:", stdout.getvalue())

    def test_help_run_prints_run_subcommand_help(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = loop.main(["help", "run"])

        self.assertEqual(exit_code, 0)
        self.assertIn("usage: agent-loop run", stdout.getvalue())
        self.assertIn("--max-iterations", stdout.getvalue())

    def test_help_guide_prints_codex_usage_guide(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = loop.main(["help", "guide"])

        self.assertEqual(exit_code, 0)
        self.assertIn("agent-loop guide for Codex", stdout.getvalue())
        self.assertIn("%USERPROFILE%\\.codex\\AGENTS.md", stdout.getvalue())
        self.assertIn(".agent-loop/runs/<run-id>/run.json", stdout.getvalue())
        self.assertIn("What to tell Codex in another project", stdout.getvalue())

    def test_run_requires_prompt_source(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            loop.main(["run", "--model", "codex"])

        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("one of the arguments --prompt --prompt-file is required", stderr.getvalue())

    def test_run_rejects_non_codex_model(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            loop.main(["run", "--model", "gemini-pro", "--prompt", "x"])

        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("invalid choice", stderr.getvalue())

    def test_run_validates_metric_configuration(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = loop.main(
                [
                    "run",
                    "--model",
                    "codex",
                    "--prompt",
                    "x",
                    "--metric-command",
                    "echo score=1",
                ]
            )

        self.assertEqual(exit_code, 1)
        self.assertIn("metric configuration requires", stderr.getvalue())

    def test_run_passes_defaults_to_run_loop(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("agent_loop.loop._load_prompt_text", return_value="Goal text"),
            mock.patch(
                "agent_loop.loop.run_loop",
                return_value={
                    "run_id": "run-1",
                    "status": "SUCCESS",
                    "stop_reason": "agent-finished",
                    "iterations": 1,
                },
            ) as run_loop,
            redirect_stdout(stdout),
        ):
            exit_code = loop.main(["run", "--model", "codex", "--prompt", "Goal text"])

        self.assertEqual(exit_code, 0)
        run_loop.assert_called_once_with(
            model_id="codex",
            prompt_text="Goal text",
            working_dir=mock.ANY,
            max_iterations=10,
            done_file=None,
            finish_token="FINISHED",
            metric_config=None,
            no_improvement_limit=2,
        )
        self.assertIn("RUN_ID: run-1", stdout.getvalue())


class LoopRuntimeTests(unittest.TestCase):
    def test_run_loop_finishes_on_first_iteration(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir, mock.patch(
            "agent_loop.loop.resolve_backend",
            return_value="native_cli",
        ), mock.patch(
            "agent_loop.loop.run_model_request",
            return_value=_report(status="FINISHED"),
        ):
            summary = loop.run_loop(
                model_id="codex",
                prompt_text="Optimize performance.",
                working_dir=tmpdir,
                max_iterations=5,
                done_file=None,
                finish_token="FINISHED",
                metric_config=None,
                no_improvement_limit=2,
            )

        self.assertEqual(summary["status"], "SUCCESS")
        self.assertEqual(summary["stop_reason"], "agent-finished")
        self.assertEqual(summary["iterations"], 1)

    def test_run_loop_stops_on_done_file_before_first_iteration(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir, mock.patch(
            "agent_loop.loop.resolve_backend",
            return_value="native_cli",
        ), mock.patch("agent_loop.loop.run_model_request") as run_model_request:
            done_path = Path(tmpdir) / "done.txt"
            done_path.write_text("DONE\n", encoding="utf-8")
            summary = loop.run_loop(
                model_id="codex",
                prompt_text="Optimize performance.",
                working_dir=tmpdir,
                max_iterations=5,
                done_file=str(done_path),
                finish_token="FINISHED",
                metric_config=None,
                no_improvement_limit=2,
            )

        self.assertEqual(summary["status"], "SUCCESS")
        self.assertEqual(summary["stop_reason"], "done-file")
        self.assertEqual(summary["iterations"], 0)
        run_model_request.assert_not_called()

    def test_run_loop_stops_on_target_metric_reached(self) -> None:
        metric_config = loop.MetricConfig(
            command="ignored",
            pattern=r"score=(\S+)",
            goal="min",
            target_value=10.0,
        )
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir, mock.patch(
            "agent_loop.loop.resolve_backend",
            return_value="native_cli",
        ), mock.patch(
            "agent_loop.loop.run_model_request",
            return_value=_report(status="CONTINUE"),
        ), mock.patch(
            "agent_loop.loop._run_metric_command",
            return_value=9.5,
        ):
            summary = loop.run_loop(
                model_id="codex",
                prompt_text="Optimize performance.",
                working_dir=tmpdir,
                max_iterations=5,
                done_file=None,
                finish_token="FINISHED",
                metric_config=metric_config,
                no_improvement_limit=2,
            )

        self.assertEqual(summary["status"], "SUCCESS")
        self.assertEqual(summary["stop_reason"], "target-metric")
        self.assertEqual(summary["best_metric"], 9.5)

    def test_run_loop_stops_on_no_improvement_limit(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir, mock.patch(
            "agent_loop.loop.resolve_backend",
            return_value="native_cli",
        ), mock.patch(
            "agent_loop.loop.run_model_request",
            side_effect=[
                _report(improvement="SAME"),
                _report(improvement="WORSE"),
            ],
        ):
            summary = loop.run_loop(
                model_id="codex",
                prompt_text="Optimize performance.",
                working_dir=tmpdir,
                max_iterations=5,
                done_file=None,
                finish_token="FINISHED",
                metric_config=None,
                no_improvement_limit=2,
            )

        self.assertEqual(summary["status"], "STOPPED")
        self.assertEqual(summary["stop_reason"], "no-improvement")
        self.assertEqual(summary["iterations"], 2)

    def test_run_loop_stops_on_max_iterations(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir, mock.patch(
            "agent_loop.loop.resolve_backend",
            return_value="native_cli",
        ), mock.patch(
            "agent_loop.loop.run_model_request",
            side_effect=[
                _report(improvement="BETTER"),
                _report(improvement="BETTER"),
            ],
        ):
            summary = loop.run_loop(
                model_id="codex",
                prompt_text="Optimize performance.",
                working_dir=tmpdir,
                max_iterations=2,
                done_file=None,
                finish_token="FINISHED",
                metric_config=None,
                no_improvement_limit=5,
            )

        self.assertEqual(summary["status"], "STOPPED")
        self.assertEqual(summary["stop_reason"], "max-iterations")
        self.assertEqual(summary["iterations"], 2)

    def test_run_loop_treats_missing_report_as_continue_unknown(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmpdir, mock.patch(
            "agent_loop.loop.resolve_backend",
            return_value="native_cli",
        ), mock.patch(
            "agent_loop.loop.run_model_request",
            side_effect=[
                "No structured report here.",
                "Still no structured report.",
            ],
        ):
            summary = loop.run_loop(
                model_id="codex",
                prompt_text="Optimize performance.",
                working_dir=tmpdir,
                max_iterations=5,
                done_file=None,
                finish_token="FINISHED",
                metric_config=None,
                no_improvement_limit=2,
            )

            run = load_run(tmpdir, summary["run_id"])

        self.assertEqual(summary["stop_reason"], "no-improvement")
        self.assertEqual(run["iterations"][0]["agent_status"], "CONTINUE")
        self.assertEqual(run["iterations"][0]["agent_improvement"], "UNKNOWN")


class LoopMetricTests(unittest.TestCase):
    def test_run_metric_command_parses_float(self) -> None:
        metric_config = loop.MetricConfig(
            command="echo score=12.5",
            pattern=r"score=(\S+)",
            goal="max",
            target_value=10.0,
        )
        completed = mock.Mock(returncode=0, stdout="score=12.5\n", stderr="")
        with mock.patch("agent_loop.loop.subprocess.run", return_value=completed):
            value = loop._run_metric_command(metric_config, str(Path.cwd()))

        self.assertEqual(value, 12.5)
        self.assertTrue(loop._metric_reaches_target(value, metric_config))
        self.assertTrue(loop._metric_is_better(value, 11.0, "max"))
        self.assertTrue(loop._metric_is_better(9.0, 10.0, "min"))

    def test_run_metric_command_rejects_invalid_numeric_output(self) -> None:
        metric_config = loop.MetricConfig(
            command="echo score=abc",
            pattern=r"score=(\S+)",
            goal="max",
            target_value=10.0,
        )
        completed = mock.Mock(returncode=0, stdout="score=abc\n", stderr="")
        with mock.patch("agent_loop.loop.subprocess.run", return_value=completed):
            with self.assertRaises(ReviewError) as ctx:
                loop._run_metric_command(metric_config, str(Path.cwd()))

        self.assertIn("metric value is not a valid float", str(ctx.exception))

    def test_parse_loop_report_supports_fallback_finish_token(self) -> None:
        report = loop.parse_loop_report("Prelude\nFINISHED\n", finish_token="FINISHED")
        self.assertEqual(report.status, "FINISHED")
        self.assertEqual(report.improvement, "UNKNOWN")

