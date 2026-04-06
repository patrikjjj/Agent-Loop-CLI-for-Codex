import os
import shlex
import shutil
from pathlib import Path

GEMINI_STDIN_PROMPT = "Follow the instructions provided on stdin."


def can_use_wsl_gemini() -> bool:
    return os.name == "nt" and shutil.which("wsl.exe") is not None


def prepare_gemini_launch_dir(working_dir: str) -> str:
    launch_dir = Path(working_dir).resolve() / ".agent-loop" / "runtime" / "gemini-launch"
    launch_dir.mkdir(parents=True, exist_ok=True)
    return str(launch_dir)


def to_wsl_path(path: str) -> str:
    resolved = Path(path).resolve()
    drive = resolved.drive.rstrip(":").lower()
    if drive:
        parts = [part for part in resolved.parts[1:] if part not in {"\\", "/"}]
        suffix = "/".join(part.replace("\\", "/") for part in parts)
        return f"/mnt/{drive}/{suffix}" if suffix else f"/mnt/{drive}"
    return str(resolved).replace("\\", "/")


def build_gemini_command(launch_dir: str, model: str | None = None) -> list[str]:
    if can_use_wsl_gemini():
        wsl_dir = to_wsl_path(launch_dir)
        model_segment = f" -m {shlex.quote(model)}" if model else ""
        script = (
            'export NVM_DIR="$HOME/.nvm"; '
            '[ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"; '
            f"cd {shlex.quote(wsl_dir)} && "
            f"gemini --output-format text{model_segment} -p {shlex.quote(GEMINI_STDIN_PROMPT)}"
        )
        return ["wsl.exe", "-e", "bash", "-lc", script]

    command = ["gemini", "--output-format", "text"]
    if model:
        command.extend(["-m", model])
    command.extend(["-p", GEMINI_STDIN_PROMPT])

    if os.name == "nt":
        return ["cmd", "/c", *command]
    return command
