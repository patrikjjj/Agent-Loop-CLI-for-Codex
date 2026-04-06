import os
import shlex
import shutil

from .gemini_native import to_wsl_path
from .native_cli import native_command


def can_use_wsl_claude() -> bool:
    return os.name == "nt" and shutil.which("wsl.exe") is not None


def _build_claude_args(
    command_name: str,
    system_instruction: str,
    model: str | None = None,
) -> list[str]:
    command = [
        command_name,
        "-p",
        "--no-session-persistence",
        "--output-format",
        "text",
        "--permission-mode",
        "plan",
        "--tools",
        "",
        "--append-system-prompt",
        system_instruction,
    ]
    if model:
        command.extend(["--model", model])
    return command


def build_claude_command(
    working_dir: str,
    system_instruction: str,
    model: str | None = None,
) -> list[str]:
    if can_use_wsl_claude():
        wsl_dir = to_wsl_path(working_dir)
        quoted_command = " ".join(
            shlex.quote(part)
            for part in _build_claude_args("claude", system_instruction, model)
        )
        script = (
            'export NVM_DIR="$HOME/.nvm"; '
            '[ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"; '
            f"cd {shlex.quote(wsl_dir)} && "
            f"{quoted_command}"
        )
        return ["wsl.exe", "-e", "bash", "-lc", script]

    return _build_claude_args(native_command("claude"), system_instruction, model)
