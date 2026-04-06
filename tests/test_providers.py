import io
import json
import os
import unittest
from pathlib import Path
from urllib.error import HTTPError
from unittest import mock

from agent_loop.env import reset_env_cache
from agent_loop.errors import ProviderError
from agent_loop.providers.anthropic import ClaudeProvider
from agent_loop.providers.gemini import GeminiProvider


class FakeHTTPResponse:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self.payload = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self.payload

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class ProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_env_cache()

    def tearDown(self) -> None:
        reset_env_cache()

    def test_claude_provider_extracts_text(self) -> None:
        provider = ClaudeProvider(api_key="test-key", model="claude-test")
        response = FakeHTTPResponse(
            {
                "content": [
                    {"type": "text", "text": "STATUS: OK"},
                    {"type": "text", "text": "VERDICT:\n* clean enough"},
                ]
            }
        )

        with mock.patch("agent_loop.providers.base.request.urlopen", return_value=response):
            result = provider.review("system", "payload")

        self.assertEqual(result, "STATUS: OK\nVERDICT:\n* clean enough")

    def test_claude_provider_reads_api_key_from_env_file(self) -> None:
        env_path = Path.cwd() / ".tmp_provider.env"
        env_path.write_text("ANTHROPIC_API_KEY=env-claude-key\n", encoding="utf-8")
        try:
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("agent_loop.env.ENV_FILE", env_path),
            ):
                reset_env_cache()
                provider = ClaudeProvider()
            self.assertEqual(provider.api_key, "env-claude-key")
        finally:
            env_path.unlink(missing_ok=True)

    def test_claude_provider_prefers_shell_env_over_env_file(self) -> None:
        env_path = Path.cwd() / ".tmp_provider.env"
        env_path.write_text("ANTHROPIC_API_KEY=env-claude-key\n", encoding="utf-8")
        try:
            with (
                mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "shell-key"}, clear=True),
                mock.patch("agent_loop.env.ENV_FILE", env_path),
            ):
                reset_env_cache()
                provider = ClaudeProvider()
            self.assertEqual(provider.api_key, "shell-key")
        finally:
            env_path.unlink(missing_ok=True)

    def test_claude_provider_requires_api_key(self) -> None:
        missing_env_path = Path.cwd() / ".tmp_missing_provider.env"
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("agent_loop.env.ENV_FILE", missing_env_path),
        ):
            reset_env_cache()
            with self.assertRaises(ProviderError) as ctx:
                ClaudeProvider()

        self.assertIn("ANTHROPIC_API_KEY is not set", str(ctx.exception))

    def test_claude_provider_surfaces_http_errors(self) -> None:
        provider = ClaudeProvider(api_key="test-key", model="claude-test")
        http_error = HTTPError(
            url="https://api.anthropic.com/v1/messages",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"bad key"}'),
        )

        with mock.patch(
            "agent_loop.providers.base.request.urlopen",
            side_effect=http_error,
        ):
            with self.assertRaises(ProviderError) as ctx:
                provider.review("system", "payload")

        self.assertIn("HTTP 401", str(ctx.exception))

    def test_claude_provider_rejects_malformed_response(self) -> None:
        provider = ClaudeProvider(api_key="test-key", model="claude-test")
        response = FakeHTTPResponse({"content": []})

        with mock.patch("agent_loop.providers.base.request.urlopen", return_value=response):
            with self.assertRaises(ProviderError) as ctx:
                provider.review("system", "payload")

        self.assertIn("did not include text content", str(ctx.exception))

    def test_gemini_provider_extracts_text(self) -> None:
        provider = GeminiProvider(api_key="test-key", model="gemini-test")
        response = FakeHTTPResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "STATUS: ISSUES_FOUND"},
                                {"text": "VERDICT:\n* fix the warning"},
                            ]
                        }
                    }
                ]
            }
        )

        with mock.patch("agent_loop.providers.base.request.urlopen", return_value=response):
            result = provider.review("system", "payload")

        self.assertEqual(result, "STATUS: ISSUES_FOUND\nVERDICT:\n* fix the warning")

    def test_gemini_provider_reads_api_key_from_env_file(self) -> None:
        env_path = Path.cwd() / ".tmp_provider.env"
        env_path.write_text("GEMINI_API_KEY=env-gemini-key\n", encoding="utf-8")
        try:
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("agent_loop.env.ENV_FILE", env_path),
            ):
                reset_env_cache()
                provider = GeminiProvider()
            self.assertEqual(provider.api_key, "env-gemini-key")
        finally:
            env_path.unlink(missing_ok=True)

    def test_gemini_provider_prefers_shell_env_over_env_file(self) -> None:
        env_path = Path.cwd() / ".tmp_provider.env"
        env_path.write_text("GEMINI_API_KEY=env-gemini-key\n", encoding="utf-8")
        try:
            with (
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": "shell-key"}, clear=True),
                mock.patch("agent_loop.env.ENV_FILE", env_path),
            ):
                reset_env_cache()
                provider = GeminiProvider()
            self.assertEqual(provider.api_key, "shell-key")
        finally:
            env_path.unlink(missing_ok=True)

    def test_gemini_provider_requires_api_key(self) -> None:
        missing_env_path = Path.cwd() / ".tmp_missing_provider.env"
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("agent_loop.env.ENV_FILE", missing_env_path),
        ):
            reset_env_cache()
            with self.assertRaises(ProviderError) as ctx:
                GeminiProvider()

        self.assertIn("GEMINI_API_KEY is not set", str(ctx.exception))

    def test_gemini_provider_surfaces_http_errors(self) -> None:
        provider = GeminiProvider(api_key="test-key", model="gemini-test")
        http_error = HTTPError(
            url="https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent",
            code=429,
            msg="Too Many Requests",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"rate limited"}'),
        )

        with mock.patch(
            "agent_loop.providers.base.request.urlopen",
            side_effect=http_error,
        ):
            with self.assertRaises(ProviderError) as ctx:
                provider.review("system", "payload")

        self.assertIn("HTTP 429", str(ctx.exception))

    def test_gemini_provider_rejects_malformed_response(self) -> None:
        provider = GeminiProvider(api_key="test-key", model="gemini-test")
        response = FakeHTTPResponse({"candidates": []})

        with mock.patch("agent_loop.providers.base.request.urlopen", return_value=response):
            with self.assertRaises(ProviderError) as ctx:
                provider.review("system", "payload")

        self.assertIn("did not include candidates", str(ctx.exception))

