from pathlib import Path
import os
import shlex

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
_LOADED_FILES: set[Path] = set()


def _parse_env_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None

    if stripped.startswith("export "):
        stripped = stripped[7:].strip()

    if "=" not in stripped:
        return None

    key, raw_value = stripped.split("=", 1)
    key = key.strip()
    if not key:
        return None

    value = raw_value.strip()
    if value and value[0] in {"'", '"'}:
        try:
            value = shlex.split(value, posix=True)[0]
        except ValueError:
            value = value.strip("\"'")
    return key, value


def load_project_env(path: Path | None = None) -> None:
    env_path = (path or ENV_FILE).resolve()
    if env_path in _LOADED_FILES:
        return
    if not env_path.exists():
        _LOADED_FILES.add(env_path)
        return

    text = env_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        parsed = _parse_env_line(line)
        if parsed is None:
            continue
        key, value = parsed
        os.environ.setdefault(key, value)

    _LOADED_FILES.add(env_path)


def reset_env_cache() -> None:
    _LOADED_FILES.clear()
