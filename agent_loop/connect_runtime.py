import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .claude_native import build_claude_command
from .connect_models import ModelSpec, get_model_spec, list_model_statuses, resolve_backend
from .connect_sessions import append_exchange, create_session, load_session
from .env import load_project_env
from .errors import PartialResultsError, ReviewError
from .gemini_native import build_gemini_command, prepare_gemini_launch_dir
from .prompts import (
    build_connect_system_instruction,
    build_connect_transcript_payload,
    build_connect_user_payload,
)


@dataclass(frozen=True)
class ExecutionProfile:
    codex_ephemeral: bool = True
    codex_full_auto: bool = False
    codex_sandbox: str | None = "read-only"
    codex_timeout_seconds: int | None = 300


CONNECT_EXECUTION_PROFILE = ExecutionProfile()
LOOP_EXECUTION_PROFILE = ExecutionProfile(
    codex_ephemeral=False,
    codex_full_auto=True,
    codex_sandbox=None,
    codex_timeout_seconds=None,
)


def _runtime_dir(working_dir: str) -> Path:
    runtime_dir = Path(working_dir).resolve() / ".agent-loop" / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    return runtime_dir


def _run_process(
    command: list[str],
    *,
    working_dir: str,
    stdin_text: str | None = None,
    output_file: Path | None = None,
    timeout_seconds: int | None = 300,
) -> str:
    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.unlink(missing_ok=True)

    try:
        run_kwargs = {
            "input": stdin_text,
            "text": True,
            "capture_output": True,
            "cwd": working_dir,
            "env": os.environ.copy(),
            "encoding": "utf-8",
            "errors": "replace",
        }
        if timeout_seconds is not None:
            run_kwargs["timeout"] = timeout_seconds
        completed = subprocess.run(command, **run_kwargs)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
            raise ReviewError(f"native command failed: {detail}")

        if output_file is not None and output_file.exists():
            text = output_file.read_text(encoding="utf-8").strip()
            if text:
                return text
        text = completed.stdout.strip()
        if not text:
            raise ReviewError("native command returned no output")
        return text
    finally:
        if output_file is not None:
            output_file.unlink(missing_ok=True)


def _build_codex_command(
    spec: ModelSpec,
    working_dir: str,
    output_path: Path,
    execution_profile: ExecutionProfile,
) -> list[str]:
    command = [
        "codex",
        "exec",
    ]
    if execution_profile.codex_ephemeral:
        command.append("--ephemeral")
    if execution_profile.codex_full_auto:
        command.append("--full-auto")
    command.extend(
        [
            "--skip-git-repo-check",
            "-C",
            working_dir,
        ]
    )
    if not execution_profile.codex_full_auto and execution_profile.codex_sandbox is not None:
        command.extend(["--sandbox", execution_profile.codex_sandbox])
    command.extend(
        [
            "-o",
            str(output_path),
            "-",
        ]
    )
    if spec.native_model is not None:
        command.extend(["--model", spec.native_model])
    return command


def _run_codex_cli(
    spec: ModelSpec,
    system_instruction: str,
    user_payload: str,
    working_dir: str,
    *,
    execution_profile: ExecutionProfile = CONNECT_EXECUTION_PROFILE,
) -> str:
    output_path = _runtime_dir(working_dir) / f"codex-{uuid4().hex}.txt"
    prompt_text = f"{system_instruction}\n\n{user_payload}"
    command = _build_codex_command(spec, working_dir, output_path, execution_profile)
    return _run_process(
        command,
        working_dir=working_dir,
        stdin_text=prompt_text,
        output_file=output_path,
        timeout_seconds=execution_profile.codex_timeout_seconds,
    )


def _run_claude_cli(spec: ModelSpec, system_instruction: str, user_payload: str, working_dir: str) -> str:
    command = build_claude_command(
        working_dir,
        system_instruction,
        spec.native_model,
    )
    return _run_process(command, working_dir=working_dir, stdin_text=user_payload)


def _run_gemini_cli(spec: ModelSpec, system_instruction: str, user_payload: str, working_dir: str) -> str:
    prompt_text = f"{system_instruction}\n\n{user_payload}"
    launch_dir = prepare_gemini_launch_dir(working_dir)
    command = build_gemini_command(launch_dir, spec.native_model)
    return _run_process(
        command,
        working_dir=launch_dir,
        stdin_text=prompt_text,
        timeout_seconds=600,
    )


def run_model_request(
    spec: ModelSpec,
    backend: str,
    system_instruction: str,
    user_payload: str,
    working_dir: str,
    *,
    execution_profile: ExecutionProfile = CONNECT_EXECUTION_PROFILE,
) -> str:
    if spec.agent_name == "codex" and backend == "native_cli":
        return _run_codex_cli(
            spec,
            system_instruction,
            user_payload,
            working_dir,
            execution_profile=execution_profile,
        )
    if spec.agent_name == "claude" and backend == "native_cli":
        return _run_claude_cli(spec, system_instruction, user_payload, working_dir)
    if spec.agent_name == "gemini" and backend == "native_cli":
        return _run_gemini_cli(spec, system_instruction, user_payload, working_dir)
    raise ReviewError(f"unsupported backend for model: {spec.model_id}")


def _run_single_model(
    model_id: str,
    prompt_text: str,
    working_dir: str,
    context_text: str | None = None,
    context_label: str | None = None,
) -> dict:
    spec = get_model_spec(model_id)
    backend = resolve_backend(spec)
    system_instruction = build_connect_system_instruction(
        target_agent=spec.agent_name,
        working_dir=working_dir,
    )
    user_payload = build_connect_user_payload(
        prompt_text=prompt_text,
        context_text=context_text,
        context_label=context_label,
    )

    response_text = run_model_request(spec, backend, system_instruction, user_payload, working_dir)

    session = create_session(
        model_id=spec.model_id,
        agent_name=spec.agent_name,
        backend=backend,
        working_dir=working_dir,
        user_text=user_payload,
        assistant_text=response_text,
    )
    return {
        "model_id": spec.model_id,
        "agent_name": spec.agent_name,
        "backend": backend,
        "session_id": session["session_id"],
        "response_text": response_text,
    }


def ask_models(
    model_ids: list[str],
    prompt_text: str,
    *,
    working_dir: str,
    context_text: str | None = None,
    context_label: str | None = None,
) -> list[dict]:
    load_project_env()

    if not prompt_text.strip():
        raise ReviewError("prompt is empty")

    if not model_ids:
        raise ReviewError("at least one model is required")

    if len(model_ids) != len(set(model_ids)):
        raise ReviewError("duplicate models are not allowed in one ask command")

    with ThreadPoolExecutor(max_workers=min(32, len(model_ids))) as executor:
        futures = {
            executor.submit(
                _run_single_model,
                model_id,
                prompt_text,
                working_dir,
                context_text,
                context_label,
            ): model_id
            for model_id in model_ids
        }
        results: list[dict] = []
        try:
            for future in as_completed(futures):
                results.append(future.result())
        except Exception as exc:
            executor.shutdown(wait=False, cancel_futures=True)
            failures = [futures[future]]
            detail = str(exc).strip() or exc.__class__.__name__
            result_map = {item["model_id"]: item for item in results}

            for completed_future, model_id in futures.items():
                if completed_future is future or not completed_future.done() or completed_future.cancelled():
                    continue
                completed_exc = completed_future.exception()
                if completed_exc is None:
                    completed_result = completed_future.result()
                    result_map.setdefault(completed_result["model_id"], completed_result)
                else:
                    failures.append(model_id)

            raise PartialResultsError(
                f"{failures[0]} failed: {detail}",
                results=sorted(result_map.values(), key=lambda item: item["model_id"]),
                failures=sorted(set(failures)),
            ) from exc
    return sorted(results, key=lambda item: item["model_id"])


def continue_session(
    session_id: str,
    prompt_text: str,
    *,
    working_dir: str | None = None,
    context_text: str | None = None,
    context_label: str | None = None,
) -> dict:
    load_project_env()

    if not prompt_text.strip():
        raise ReviewError("prompt is empty")

    session = load_session(session_id)
    spec = get_model_spec(session["model_id"])
    backend = resolve_backend(spec)
    resolved_working_dir = working_dir or session["working_dir"]
    system_instruction = build_connect_system_instruction(
        target_agent=spec.agent_name,
        working_dir=resolved_working_dir,
    )
    user_payload = build_connect_transcript_payload(
        session_id=session_id,
        messages=session["messages"],
        prompt_text=prompt_text,
        context_text=context_text,
        context_label=context_label,
    )

    response_text = run_model_request(
        spec,
        backend,
        system_instruction,
        user_payload,
        resolved_working_dir,
    )

    append_exchange(session, user_payload, response_text)
    return {
        "model_id": spec.model_id,
        "agent_name": spec.agent_name,
        "backend": backend,
        "session_id": session_id,
        "response_text": response_text,
    }


def format_model_rows() -> str:
    rows = list_model_statuses()
    headers = ["MODEL", "AGENT", "BACKEND", "STATUS", "PURPOSE"]
    widths = {
        "MODEL": max(len("MODEL"), *(len(row["model_id"]) for row in rows)),
        "AGENT": max(len("AGENT"), *(len(row["agent_name"]) for row in rows)),
        "BACKEND": max(len("BACKEND"), *(len(row["backend"]) for row in rows)),
        "STATUS": max(len("STATUS"), *(len(row["availability"]) for row in rows)),
    }
    lines = [
        f"{headers[0]:<{widths['MODEL']}}  {headers[1]:<{widths['AGENT']}}  "
        f"{headers[2]:<{widths['BACKEND']}}  {headers[3]:<{widths['STATUS']}}  {headers[4]}"
    ]
    for row in rows:
        lines.append(
            f"{row['model_id']:<{widths['MODEL']}}  "
            f"{row['agent_name']:<{widths['AGENT']}}  "
            f"{row['backend']:<{widths['BACKEND']}}  "
            f"{row['availability']:<{widths['STATUS']}}  "
            f"{row['purpose']}"
        )
    return "\n".join(lines)


def format_ask_results(results: list[dict]) -> str:
    blocks = []
    for result in results:
        blocks.append(
            "\n".join(
                [
                    f"MODEL: {result['model_id']}",
                    f"AGENT: {result['agent_name']}",
                    f"BACKEND: {result['backend']}",
                    f"SESSION_ID: {result['session_id']}",
                    "",
                    result["response_text"],
                ]
            )
        )
    return "\n\n---\n\n".join(blocks)
