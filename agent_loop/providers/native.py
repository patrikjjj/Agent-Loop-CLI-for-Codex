import os
import subprocess

from ..claude_native import build_claude_command
from ..errors import ProviderError
from ..gemini_native import build_gemini_command, prepare_gemini_launch_dir
from .base import ReviewProvider

def _run_native_review(
    command: list[str],
    *,
    working_dir: str,
    stdin_text: str | None = None,
    timeout_seconds: int = 300,
) -> str:
    completed = subprocess.run(
        command,
        input=stdin_text,
        text=True,
        capture_output=True,
        cwd=working_dir,
        env=os.environ.copy(),
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
        raise ProviderError(f"native command failed: {detail}")

    text = completed.stdout.strip()
    if not text:
        raise ProviderError("native command returned no output")
    return text


class NativeClaudeProvider(ReviewProvider):
    def __init__(self, model: str = "sonnet", working_dir: str | None = None) -> None:
        self.model = model
        self.working_dir = working_dir or os.getcwd()

    def review(self, system_instruction: str, user_payload: str) -> str:
        command = build_claude_command(
            self.working_dir,
            system_instruction,
            self.model,
        )
        return _run_native_review(command, working_dir=self.working_dir, stdin_text=user_payload)


class NativeGeminiProvider(ReviewProvider):
    def __init__(self, model: str | None = "gemini-2.5-pro", working_dir: str | None = None) -> None:
        self.model = model
        self.working_dir = working_dir or os.getcwd()

    def review(self, system_instruction: str, user_payload: str) -> str:
        prompt_text = f"{system_instruction}\n\n{user_payload}"
        launch_dir = prepare_gemini_launch_dir(self.working_dir)
        command = build_gemini_command(launch_dir, self.model)
        return _run_native_review(
            command,
            working_dir=launch_dir,
            stdin_text=prompt_text,
            timeout_seconds=600,
        )
