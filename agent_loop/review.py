import os
from pathlib import Path

from .errors import FileLoadError, ReviewError
from .prompts import (
    build_code_system_instruction,
    build_code_user_payload,
    build_plan_system_instruction,
    build_plan_user_payload,
)
from .providers import create_provider

IGNORED_PROJECT_DIRS = {
    ".agent-connect",
    ".agent-loop",
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    ".next",
    ".turbo",
}

REVIEWABLE_EXTENSIONS = {
    ".c",
    ".cfg",
    ".cpp",
    ".cs",
    ".css",
    ".go",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".json",
    ".jsx",
    ".md",
    ".ps1",
    ".py",
    ".rs",
    ".scss",
    ".sh",
    ".sql",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".yaml",
    ".yml",
}

REVIEWABLE_FILENAMES = {
    "AGENTS.md",
    "CLAUDE.md",
    "Dockerfile",
    "Makefile",
}


def load_text_file(file_path: str) -> str:
    path = Path(file_path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileLoadError(f"file not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise FileLoadError(f"file is not valid UTF-8 text: {path}") from exc
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise FileLoadError(f"could not read file: {path}: {detail}") from exc

    if not text.strip():
        raise FileLoadError(f"file is empty: {path}")

    return text


def add_line_numbers(text: str) -> str:
    lines = text.splitlines()
    if not lines:
        return "1 | "

    width = len(str(len(lines)))
    return "\n".join(
        f"{line_number:>{width}} | {line}"
        for line_number, line in enumerate(lines, start=1)
    )


def _is_reviewable_path(path: Path) -> bool:
    return path.name in REVIEWABLE_FILENAMES or path.suffix.lower() in REVIEWABLE_EXTENSIONS


def collect_project_files(project_path: str) -> list[Path]:
    root = Path(project_path).resolve()
    if not root.exists():
        raise ReviewError(f"project path not found: {root}")
    if not root.is_dir():
        raise ReviewError(f"project path is not a directory: {root}")

    collected: list[Path] = []
    for current_root, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name
            for name in dirnames
            if name not in IGNORED_PROJECT_DIRS and not name.endswith(".egg-info")
        ]
        current_root_path = Path(current_root).resolve()
        for filename in filenames:
            path = (current_root_path / filename).resolve()
            if _is_reviewable_path(path):
                collected.append(path)

    collected.sort(key=lambda path: str(path.relative_to(root)).lower())
    if not collected:
        raise ReviewError(f"no reviewable files found under project: {root}")
    return collected


def _format_code_block(display_path: str, text: str) -> str:
    return f"=== FILE: {display_path} ===\n{add_line_numbers(text)}"


def build_code_context(
    file_paths: list[str] | None = None,
    project_path: str | None = None,
) -> tuple[str, str, str]:
    if project_path is not None and file_paths:
        raise ReviewError("use either file paths or a project path, not both")

    if project_path is not None:
        root = Path(project_path).resolve()
        project_files = collect_project_files(project_path)
        blocks = [
            _format_code_block(str(path.relative_to(root)), load_text_file(str(path)))
            for path in project_files
        ]
        source_label = f"project: {root} ({len(project_files)} files)"
        return "\n\n".join(blocks), source_label, str(root)

    if not file_paths:
        raise ReviewError("code review requires one or more files or a project path")

    resolved_files = [Path(file_path).resolve() for file_path in file_paths]
    blocks = [
        _format_code_block(str(path), load_text_file(str(path)))
        for path in resolved_files
    ]
    if len(resolved_files) > 1:
        try:
            common_root = str(Path(os.path.commonpath(resolved_files)))
        except ValueError:
            common_root = str(resolved_files[0].parent)
    else:
        common_root = str(resolved_files[0].parent)
    source_label = f"files: {len(resolved_files)}"
    return "\n\n".join(blocks), source_label, common_root


def run_plan_review(model_alias: str, prompt: str | None, file_path: str | None) -> str:
    if prompt is not None:
        if not prompt.strip():
            raise ReviewError("prompt is empty")
        plan_text = prompt
        source_label = "inline prompt"
        working_dir = str(Path.cwd())
    elif file_path is not None:
        plan_text = load_text_file(file_path)
        path = Path(file_path).resolve()
        source_label = str(path)
        working_dir = str(path.parent)
    else:
        raise ReviewError("plan review requires either a prompt or a file")

    provider = create_provider(model_alias, working_dir=working_dir)
    payload = build_plan_user_payload(plan_text, source_label)
    system_instruction = build_plan_system_instruction(model_alias, working_dir=working_dir)
    return provider.review(system_instruction, payload)


def run_code_review(
    model_alias: str,
    file_paths: list[str] | None = None,
    project_path: str | None = None,
) -> str:
    code_text, source_label, working_dir = build_code_context(
        file_paths=file_paths,
        project_path=project_path,
    )
    provider = create_provider(model_alias, working_dir=working_dir)
    payload = build_code_user_payload(code_text, source_label)
    system_instruction = build_code_system_instruction(model_alias, working_dir=working_dir)
    return provider.review(system_instruction, payload)
