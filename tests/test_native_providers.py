import os
import unittest
from pathlib import Path
from unittest import mock

from agent_loop.claude_native import build_claude_command
from agent_loop.env import reset_env_cache
from agent_loop.gemini_native import (
    GEMINI_STDIN_PROMPT,
    build_gemini_command,
    prepare_gemini_launch_dir,
    to_wsl_path,
)
from agent_loop.providers import create_provider
from agent_loop.providers.native import NativeClaudeProvider, NativeGeminiProvider


class NativeProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_env_cache()

    def tearDown(self) -> None:
        reset_env_cache()

    def test_create_provider_returns_native_claude_provider(self) -> None:
        provider = create_provider("claude", working_dir=str(Path.cwd()))
        self.assertIsInstance(provider, NativeClaudeProvider)

    def test_create_provider_returns_native_gemini_provider(self) -> None:
        provider = create_provider("gemini", working_dir=str(Path.cwd()))
        self.assertIsInstance(provider, NativeGeminiProvider)

    def test_build_claude_command_uses_wsl_when_available(self) -> None:
        with mock.patch("agent_loop.claude_native.can_use_wsl_claude", return_value=True):
            command = build_claude_command(r"C:\CLItool\agent_loop", "system prompt", "sonnet")

        self.assertEqual(command[:3], ["wsl.exe", "-e", "bash"])
        self.assertIn('/mnt/c/CLItool/agent_loop', command[4])
        self.assertIn('export NVM_DIR="$HOME/.nvm"', command[4])
        self.assertIn('claude -p', command[4])
        self.assertNotIn("claude.cmd", command[4])
        self.assertIn("--append-system-prompt", command[4])
        self.assertIn("--model sonnet", command[4])

    def test_build_claude_command_uses_native_command_on_windows_without_wsl(self) -> None:
        with (
            mock.patch("agent_loop.claude_native.can_use_wsl_claude", return_value=False),
            mock.patch("agent_loop.claude_native.os.name", "nt"),
        ):
            command = build_claude_command(str(Path.cwd()), "system prompt", "sonnet")

        self.assertEqual(command[0], "claude.cmd")
        self.assertIn("--append-system-prompt", command)
        self.assertIn("system prompt", command)

    def test_native_claude_provider_uses_helper_without_token_env(self) -> None:
        completed = mock.Mock(returncode=0, stdout="STATUS: OK", stderr="")

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch(
                "agent_loop.providers.native.build_claude_command",
                return_value=["claude", "-p"],
            ) as build_command,
            mock.patch("agent_loop.providers.native.subprocess.run", return_value=completed),
        ):
            provider = NativeClaudeProvider(working_dir=str(Path.cwd()))
            result = provider.review("system", "payload")

        self.assertEqual(result, "STATUS: OK")
        build_command.assert_called_once_with(str(Path.cwd()), "system", "sonnet")

    def test_to_wsl_path_converts_windows_path(self) -> None:
        converted = to_wsl_path(r"C:\CLItool\agent_loop")
        self.assertEqual(converted, "/mnt/c/CLItool/agent_loop")

    def test_prepare_gemini_launch_dir_creates_isolated_runtime_dir(self) -> None:
        launch_dir = prepare_gemini_launch_dir(str(Path.cwd()))
        self.assertTrue(launch_dir.endswith(r".agent-loop\runtime\gemini-launch"))
        self.assertTrue(Path(launch_dir).is_dir())

    def test_build_gemini_command_uses_wsl_when_available(self) -> None:
        with mock.patch("agent_loop.gemini_native.can_use_wsl_gemini", return_value=True):
            command = build_gemini_command(r"C:\CLItool\.agent-loop\runtime\gemini-launch", "gemini-2.5-pro")

        self.assertEqual(command[:3], ["wsl.exe", "-e", "bash"])
        self.assertIn("/mnt/c/CLItool/.agent-loop/runtime/gemini-launch", command[4])
        self.assertIn(f"gemini --output-format text -m gemini-2.5-pro -p '{GEMINI_STDIN_PROMPT}'", command[4])

    def test_build_gemini_command_uses_direct_binary_on_posix(self) -> None:
        with (
            mock.patch("agent_loop.gemini_native.can_use_wsl_gemini", return_value=False),
            mock.patch("agent_loop.gemini_native.os.name", "posix"),
        ):
            command = build_gemini_command("/tmp/gemini-launch", "gemini-2.5-flash")

        self.assertEqual(
            command,
            ["gemini", "--output-format", "text", "-m", "gemini-2.5-flash", "-p", GEMINI_STDIN_PROMPT],
        )

