import json
import shutil
import unittest
from pathlib import Path
from unittest import mock

from agent_loop.connect_models import get_model_spec, list_model_statuses, resolve_backend
from agent_loop.connect_runtime import (
    LOOP_EXECUTION_PROFILE,
    ask_models,
    continue_session,
    format_model_rows,
    run_model_request,
)
from agent_loop.connect_sessions import SESSION_DIR, load_session
from agent_loop.errors import PartialResultsError, ReviewError


class ConnectRuntimeTests(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(SESSION_DIR.parent, ignore_errors=True)

    def test_get_model_spec_returns_expected_entry(self) -> None:
        spec = get_model_spec("gemini-pro")
        self.assertEqual(spec.agent_name, "gemini")
        self.assertEqual(spec.native_model, "gemini-2.5-pro")

    def test_resolve_backend_uses_native_cli_for_gemini(self) -> None:
        spec = get_model_spec("gemini-pro")
        with mock.patch("agent_loop.connect_models.shutil.which", return_value="C:\\gemini.cmd"):
            backend = resolve_backend(spec)
        self.assertEqual(backend, "native_cli")

    def test_list_model_statuses_returns_rows(self) -> None:
        rows = list_model_statuses()
        self.assertTrue(any(row["model_id"] == "codex" for row in rows))
        self.assertTrue(any(row["model_id"] == "claude-sonnet" for row in rows))

    def test_format_model_rows_contains_headers(self) -> None:
        text = format_model_rows()
        self.assertIn("MODEL", text)
        self.assertIn("PURPOSE", text)

    def test_ask_models_rejects_duplicate_models(self) -> None:
        with self.assertRaises(ReviewError) as ctx:
            ask_models(["codex", "codex"], "hi", working_dir=str(Path.cwd()))
        self.assertIn("duplicate models", str(ctx.exception))

    def test_ask_models_rejects_empty_model_list(self) -> None:
        with self.assertRaises(ReviewError) as ctx:
            ask_models([], "hi", working_dir=str(Path.cwd()))
        self.assertIn("at least one model", str(ctx.exception))

    def test_ask_models_reports_partial_results_with_failing_model(self) -> None:
        def fake_run(model_id: str, *_args, **_kwargs):
            if model_id == "codex":
                return {
                    "model_id": "codex",
                    "agent_name": "codex",
                    "backend": "native_cli",
                    "session_id": "session-1",
                    "response_text": "ok",
                }
            raise ReviewError("boom")

        with mock.patch("agent_loop.connect_runtime._run_single_model", side_effect=fake_run):
            with self.assertRaises(PartialResultsError) as ctx:
                ask_models(["codex", "gemini-pro"], "hi", working_dir=str(Path.cwd()))

        self.assertEqual(ctx.exception.failures, ["gemini-pro"])
        self.assertEqual(len(ctx.exception.results), 1)
        self.assertEqual(ctx.exception.results[0]["model_id"], "codex")

    def test_ask_models_collects_multiple_completed_failures(self) -> None:
        success = mock.Mock()
        success.done.return_value = True
        success.cancelled.return_value = False
        success.exception.return_value = None
        success.result.return_value = {
            "model_id": "codex",
            "agent_name": "codex",
            "backend": "native_cli",
            "session_id": "session-1",
            "response_text": "ok",
        }

        failure_a = mock.Mock()
        failure_a.done.return_value = True
        failure_a.cancelled.return_value = False
        failure_a.exception.return_value = ReviewError("boom-a")
        failure_a.result.side_effect = ReviewError("boom-a")

        failure_b = mock.Mock()
        failure_b.done.return_value = True
        failure_b.cancelled.return_value = False
        failure_b.exception.return_value = ReviewError("boom-b")
        failure_b.result.side_effect = ReviewError("boom-b")

        fake_executor = mock.MagicMock()
        fake_executor.__enter__.return_value = fake_executor
        fake_executor.__exit__.return_value = False
        fake_executor.submit.side_effect = [success, failure_a, failure_b]

        with (
            mock.patch("agent_loop.connect_runtime.ThreadPoolExecutor", return_value=fake_executor),
            mock.patch("agent_loop.connect_runtime.as_completed", return_value=[success, failure_a]),
        ):
            with self.assertRaises(PartialResultsError) as ctx:
                ask_models(["codex", "claude-sonnet", "gemini-pro"], "hi", working_dir=str(Path.cwd()))

        self.assertEqual(ctx.exception.failures, ["claude-sonnet", "gemini-pro"])
        self.assertEqual(ctx.exception.results[0]["model_id"], "codex")

    def test_ask_models_persists_session(self) -> None:
        with mock.patch(
            "agent_loop.connect_runtime._run_codex_cli",
            return_value="response",
        ), mock.patch(
            "agent_loop.connect_models.resolve_backend",
            return_value="native_cli",
        ):
            results = ask_models(["codex"], "hi", working_dir=str(Path.cwd()))

        self.assertEqual(len(results), 1)
        session = load_session(results[0]["session_id"])
        self.assertEqual(session["model_id"], "codex")
        self.assertEqual(session["messages"][0]["role"], "user")

    def test_continue_session_appends_exchange(self) -> None:
        with mock.patch(
            "agent_loop.connect_runtime._run_codex_cli",
            return_value="first",
        ), mock.patch(
            "agent_loop.connect_models.resolve_backend",
            return_value="native_cli",
        ):
            created = ask_models(["codex"], "hello", working_dir=str(Path.cwd()))[0]

        with mock.patch(
            "agent_loop.connect_runtime._run_codex_cli",
            return_value="second",
        ), mock.patch(
            "agent_loop.connect_models.resolve_backend",
            return_value="native_cli",
        ):
            result = continue_session(created["session_id"], "again", working_dir=str(Path.cwd()))

        self.assertEqual(result["session_id"], created["session_id"])
        session = load_session(created["session_id"])
        self.assertEqual(len(session["messages"]), 4)

    def test_run_model_request_uses_loop_profile_for_codex(self) -> None:
        spec = get_model_spec("codex")
        with mock.patch(
            "agent_loop.connect_runtime._run_process",
            return_value="response",
        ) as run_process:
            result = run_model_request(
                spec,
                "native_cli",
                "system",
                "payload",
                str(Path.cwd()),
                execution_profile=LOOP_EXECUTION_PROFILE,
            )

        self.assertEqual(result, "response")
        command = run_process.call_args.args[0]
        self.assertIn("--full-auto", command)
        self.assertNotIn("--sandbox", command)
        self.assertIsNone(run_process.call_args.kwargs["timeout_seconds"])

    def test_run_model_request_keeps_default_codex_timeout_for_connect_flow(self) -> None:
        spec = get_model_spec("codex")
        with mock.patch(
            "agent_loop.connect_runtime._run_process",
            return_value="response",
        ) as run_process:
            result = run_model_request(
                spec,
                "native_cli",
                "system",
                "payload",
                str(Path.cwd()),
            )

        self.assertEqual(result, "response")
        self.assertEqual(run_process.call_args.kwargs["timeout_seconds"], 300)

    def test_run_process_omits_timeout_when_disabled(self) -> None:
        completed = mock.Mock(returncode=0, stdout="ok\n", stderr="")
        with mock.patch("agent_loop.connect_runtime.subprocess.run", return_value=completed) as run:
            result = run_model_request(
                get_model_spec("codex"),
                "native_cli",
                "system",
                "payload",
                str(Path.cwd()),
                execution_profile=LOOP_EXECUTION_PROFILE,
            )

        self.assertEqual(result, "ok")
        self.assertNotIn("timeout", run.call_args.kwargs)

    def test_run_model_request_uses_claude_helper(self) -> None:
        spec = get_model_spec("claude-sonnet")
        with (
            mock.patch(
                "agent_loop.connect_runtime.build_claude_command",
                return_value=["claude", "-p"],
            ) as build_command,
            mock.patch(
                "agent_loop.connect_runtime._run_process",
                return_value="response",
            ),
        ):
            result = run_model_request(
                spec,
                "native_cli",
                "system",
                "payload",
                str(Path.cwd()),
            )

        self.assertEqual(result, "response")
        build_command.assert_called_once_with(str(Path.cwd()), "system", "sonnet")

