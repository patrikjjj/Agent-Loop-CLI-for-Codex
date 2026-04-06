import os
from dataclasses import dataclass
from pathlib import Path

from .errors import ReviewError


@dataclass(frozen=True)
class InstructionLayer:
    source: str
    path: Path
    label: str


AGENT_INSTRUCTION_CONFIG = {
    "codex": {
        "filenames": ["AGENTS.md"],
        "system_dir_env": "AGENT_CONNECT_CODEX_SYSTEM_DIR",
        "default_system_dir": Path.home() / ".codex",
        "label": "Codex",
    },
    "claude": {
        "filenames": ["CLAUDE.md"],
        "system_dir_env": "AGENT_CONNECT_CLAUDE_SYSTEM_DIR",
        "default_system_dir": Path.home() / ".claude",
        "label": "Claude",
    },
    "gemini": {
        "filenames": ["GEMINI.md", "AGENTS.md"],
        "system_dir_env": "AGENT_CONNECT_GEMINI_SYSTEM_DIR",
        "default_system_dir": Path.home() / ".gemini",
        "label": "Gemini",
    },
}


def _get_agent_config(agent_name: str) -> dict:
    try:
        return AGENT_INSTRUCTION_CONFIG[agent_name]
    except KeyError as exc:
        raise ReviewError(f"unsupported agent for instructions: {agent_name}") from exc


def _read_instruction_file(path: Path, label: str) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ReviewError(f"{label} instruction file is not valid UTF-8 text: {path}") from exc
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise ReviewError(f"could not read {label} instruction file: {path}: {detail}") from exc

    stripped = text.strip()
    if not stripped:
        return ""
    return stripped


def resolve_instruction_layers(
    agent_name: str,
    working_dir: str | Path | None = None,
) -> list[InstructionLayer]:
    config = _get_agent_config(agent_name)
    filenames = config["filenames"]
    root = Path(working_dir or Path.cwd()).resolve()
    layers: list[InstructionLayer] = []

    system_dir_value = os.getenv(config["system_dir_env"])
    system_dir = Path(system_dir_value).expanduser() if system_dir_value else config["default_system_dir"]
    for filename in filenames:
        system_path = system_dir / filename
        if system_path.exists():
            layers.append(
                InstructionLayer(
                    source="system",
                    path=system_path,
                    label=config["label"],
                )
            )
            break

    directories = [root, *root.parents]
    for directory in reversed(directories):
        for filename in filenames:
            candidate = directory / filename
            if candidate.exists():
                source = "project" if directory == root else "folder"
                layers.append(
                    InstructionLayer(
                        source=source,
                        path=candidate,
                        label=config["label"],
                    )
                )
                break

    return layers


def build_instruction_context(
    agent_name: str,
    working_dir: str | Path | None = None,
) -> str:
    layers = resolve_instruction_layers(agent_name, working_dir=working_dir)
    if not layers:
        return ""

    blocks = []
    for layer in layers:
        text = _read_instruction_file(layer.path, layer.label)
        if not text:
            continue
        blocks.append(f"[{layer.label} {layer.source} instructions: {layer.path}]\n{text}")
    return "\n\n".join(blocks)


def build_cross_agent_context(
    source_agent: str,
    target_agent: str,
    working_dir: str | Path | None = None,
) -> str:
    source_context = build_instruction_context(source_agent, working_dir=working_dir)
    target_context = build_instruction_context(target_agent, working_dir=working_dir)

    if source_context and target_context and source_context == target_context:
        return (
            "Shared instruction context for both source and target agents.\n\n"
            f"{source_context}"
        )

    sections = []
    if source_context:
        sections.append(f"[Source agent: {source_agent}]\n{source_context}")
    if target_context:
        sections.append(f"[Target agent: {target_agent}]\n{target_context}")
    return "\n\n".join(sections)
