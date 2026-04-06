import shutil
from dataclasses import dataclass

from .errors import ReviewError


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    agent_name: str
    display_name: str
    purpose: str
    preferred_backend: str
    native_command: str | None = None
    native_model: str | None = None


MODEL_SPECS = {
    "codex": ModelSpec(
        model_id="codex",
        agent_name="codex",
        display_name="Codex",
        purpose="General implementation help and repository-aware analysis.",
        preferred_backend="native_cli",
        native_command="codex",
    ),
    "claude-sonnet": ModelSpec(
        model_id="claude-sonnet",
        agent_name="claude",
        display_name="Claude Sonnet",
        purpose="Strong code review and implementation validation.",
        preferred_backend="native_cli",
        native_command="claude",
        native_model="sonnet",
    ),
    "gemini-pro": ModelSpec(
        model_id="gemini-pro",
        agent_name="gemini",
        display_name="Gemini Pro",
        purpose="Broader reasoning and project-wide review.",
        preferred_backend="native_cli",
        native_command="gemini",
        native_model="gemini-2.5-pro",
    ),
    "gemini-flash": ModelSpec(
        model_id="gemini-flash",
        agent_name="gemini",
        display_name="Gemini Flash",
        purpose="Faster lightweight review and shorter prompts.",
        preferred_backend="native_cli",
        native_command="gemini",
        native_model="gemini-2.5-flash",
    ),
}


def get_model_spec(model_id: str) -> ModelSpec:
    try:
        return MODEL_SPECS[model_id]
    except KeyError as exc:
        raise ReviewError(f"unsupported model: {model_id}") from exc


def _has_command(command_name: str | None) -> bool:
    if command_name is None:
        return False
    return shutil.which(command_name) is not None


def resolve_backend(spec: ModelSpec) -> str:
    if _has_command(spec.native_command):
        return "native_cli"
    raise ReviewError(f"{spec.model_id} is not available: native command not found")


def list_model_statuses() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for model_id in MODEL_SPECS:
        spec = MODEL_SPECS[model_id]
        try:
            backend = resolve_backend(spec)
            availability = "available"
        except ReviewError as exc:
            backend = spec.preferred_backend
            availability = str(exc)
        rows.append(
            {
                "model_id": spec.model_id,
                "agent_name": spec.agent_name,
                "display_name": spec.display_name,
                "purpose": spec.purpose,
                "backend": backend,
                "availability": availability,
            }
        )
    return rows
