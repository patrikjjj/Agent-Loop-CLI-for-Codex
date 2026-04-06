import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .errors import ReviewError


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def runs_dir(working_dir: str | Path) -> Path:
    return Path(working_dir).resolve() / ".agent-loop" / "runs"


def run_dir(working_dir: str | Path, run_id: str) -> Path:
    return runs_dir(working_dir) / run_id


def run_file_path(working_dir: str | Path, run_id: str) -> Path:
    return run_dir(working_dir, run_id) / "run.json"


def memory_file_path(working_dir: str | Path, run_id: str) -> Path:
    return run_dir(working_dir, run_id) / "memory.md"


def iterations_dir(working_dir: str | Path, run_id: str) -> Path:
    return run_dir(working_dir, run_id) / "iterations"


def iteration_prompt_path(working_dir: str | Path, run_id: str, iteration: int) -> Path:
    return iterations_dir(working_dir, run_id) / f"{iteration:03d}-prompt.txt"


def iteration_response_path(working_dir: str | Path, run_id: str, iteration: int) -> Path:
    return iterations_dir(working_dir, run_id) / f"{iteration:03d}-response.txt"


def ensure_run_dir(working_dir: str | Path, run_id: str) -> Path:
    directory = run_dir(working_dir, run_id)
    directory.mkdir(parents=True, exist_ok=True)
    iterations_dir(working_dir, run_id).mkdir(parents=True, exist_ok=True)
    return directory


def _initial_memory_text() -> str:
    return (
        "# Agent Loop Memory\n\n"
        "This file records prior attempts and outcomes for the current loop.\n"
    )


def create_run(
    *,
    model_id: str,
    backend: str,
    working_dir: str | Path,
    prompt_text: str,
    max_iterations: int,
    finish_token: str,
    done_file: str | None,
    metric_config: dict | None,
    no_improvement_limit: int,
) -> dict:
    resolved_working_dir = str(Path(working_dir).resolve())
    run_id = str(uuid4())
    run = {
        "run_id": run_id,
        "model_id": model_id,
        "backend": backend,
        "working_dir": resolved_working_dir,
        "prompt_text": prompt_text,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "finished_at": None,
        "max_iterations": max_iterations,
        "finish_token": finish_token,
        "done_file": done_file,
        "metric_config": metric_config,
        "no_improvement_limit": no_improvement_limit,
        "status": "RUNNING",
        "stop_reason": None,
        "best_metric": None,
        "consecutive_non_improvement": 0,
        "iterations": [],
        "error": None,
    }
    ensure_run_dir(resolved_working_dir, run_id)
    memory_file_path(resolved_working_dir, run_id).write_text(
        _initial_memory_text(),
        encoding="utf-8",
    )
    save_run(run)
    return run


def save_run(run: dict) -> None:
    working_dir = run["working_dir"]
    run_id = run["run_id"]
    ensure_run_dir(working_dir, run_id)
    run["updated_at"] = utc_now()
    run_file_path(working_dir, run_id).write_text(
        json.dumps(run, indent=2),
        encoding="utf-8",
    )


def load_run(working_dir: str | Path, run_id: str) -> dict:
    path = run_file_path(working_dir, run_id)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ReviewError(f"run not found: {run_id}") from exc
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise ReviewError(f"could not read run {run_id}: {detail}") from exc

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReviewError(f"run file is invalid JSON: {path}") from exc


def read_memory(run: dict) -> str:
    try:
        return memory_file_path(run["working_dir"], run["run_id"]).read_text(encoding="utf-8")
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise ReviewError(f"could not read loop memory: {detail}") from exc


def append_iteration(
    run: dict,
    *,
    iteration: int,
    prompt_text: str,
    response_text: str,
    record: dict,
    memory_entry: str,
) -> dict:
    working_dir = run["working_dir"]
    run_id = run["run_id"]
    prompt_path = iteration_prompt_path(working_dir, run_id, iteration)
    response_path = iteration_response_path(working_dir, run_id, iteration)
    prompt_path.write_text(prompt_text, encoding="utf-8")
    response_path.write_text(response_text, encoding="utf-8")

    record_with_artifacts = dict(record)
    record_with_artifacts["prompt_file"] = str(prompt_path.relative_to(run_dir(working_dir, run_id)))
    record_with_artifacts["response_file"] = str(response_path.relative_to(run_dir(working_dir, run_id)))
    run["iterations"].append(record_with_artifacts)

    with memory_file_path(working_dir, run_id).open("a", encoding="utf-8") as handle:
        if not memory_entry.startswith("\n"):
            handle.write("\n")
        handle.write(memory_entry.rstrip())
        handle.write("\n")

    save_run(run)
    return run


def finalize_run(
    run: dict,
    *,
    status: str,
    stop_reason: str,
    error: str | None = None,
) -> dict:
    run["status"] = status
    run["stop_reason"] = stop_reason
    run["finished_at"] = utc_now()
    run["error"] = error
    save_run(run)
    return run
