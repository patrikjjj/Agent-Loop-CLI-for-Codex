import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .errors import ReviewError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SESSION_DIR = PROJECT_ROOT / ".agent-connect" / "sessions"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def ensure_session_dir() -> None:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)


def create_session(
    model_id: str,
    agent_name: str,
    backend: str,
    working_dir: str,
    user_text: str,
    assistant_text: str,
) -> dict:
    session_id = str(uuid4())
    session = {
        "session_id": session_id,
        "model_id": model_id,
        "agent_name": agent_name,
        "backend": backend,
        "working_dir": working_dir,
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "messages": [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
    }
    save_session(session)
    return session


def session_path(session_id: str) -> Path:
    return SESSION_DIR / f"{session_id}.json"


def save_session(session: dict) -> None:
    ensure_session_dir()
    session["updated_at"] = _utc_now()
    session_path(session["session_id"]).write_text(
        json.dumps(session, indent=2),
        encoding="utf-8",
    )


def load_session(session_id: str) -> dict:
    path = session_path(session_id)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ReviewError(f"session not found: {session_id}") from exc
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise ReviewError(f"could not read session {session_id}: {detail}") from exc

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReviewError(f"session file is invalid JSON: {path}") from exc


def append_exchange(session: dict, user_text: str, assistant_text: str) -> dict:
    session["messages"].append({"role": "user", "content": user_text})
    session["messages"].append({"role": "assistant", "content": assistant_text})
    save_session(session)
    return session
