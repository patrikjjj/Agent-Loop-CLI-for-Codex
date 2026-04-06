import argparse
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .connect import _load_prompt_text
from .connect_models import get_model_spec, resolve_backend
from .connect_runtime import LOOP_EXECUTION_PROFILE, run_model_request
from .env import load_project_env
from .errors import ReviewError
from .loop_sessions import append_iteration, create_run, finalize_run, read_memory, utc_now
from .prompts import build_loop_system_instruction, build_loop_user_payload


@dataclass(frozen=True)
class MetricConfig:
    command: str
    pattern: str
    goal: str
    target_value: float

    def as_dict(self) -> dict:
        return {
            "command": self.command,
            "pattern": self.pattern,
            "goal": self.goal,
            "target_value": self.target_value,
        }


@dataclass(frozen=True)
class LoopReport:
    status: str
    improvement: str
    agent_metric: float | None
    summary_lines: tuple[str, ...]
    next_lines: tuple[str, ...]


def _write_line(stream, text: str) -> None:
    encoding = getattr(stream, "encoding", None)
    safe_text = text
    if encoding:
        try:
            safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        except LookupError:
            safe_text = text
    try:
        print(safe_text, file=stream)
    except UnicodeEncodeError:
        encoding = encoding or "utf-8"
        replacement = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(replacement, file=stream)


def format_loop_guide() -> str:
    return "\n".join(
        [
            "agent-loop guide for Codex",
            "",
            "What agent-loop is for:",
            "- Re-run Codex on the same goal across multiple iterations.",
            "- Preserve memory from prior attempts so later iterations can build on earlier work.",
            "- Stop only when a finish condition or safety limit is reached.",
            "",
            "When to use it:",
            "- Implement a feature in small improving versions.",
            "- Refactor a module repeatedly until the code is cleaner and safer.",
            "- Fix bugs, rerun checks, and keep iterating until the issue is resolved.",
            "- Improve tests, documentation, scripts, prompts, or developer tooling.",
            "- Optimize for a measurable target such as performance, coverage, or lint score.",
            "- Run experiments where each iteration should learn from prior failures.",
            "",
            "Command shapes:",
            "agent-loop run --model codex --prompt \"<goal>\"",
            "agent-loop run --model codex --working-dir <dir> --prompt-file <file>",
            "agent-loop run --model codex --prompt \"<goal>\" --max-iterations 1",
            "",
            "Flags and defaults:",
            "- --model codex: required. V1 supports only codex.",
            "- --prompt TEXT or --prompt-file FILE: required. Exactly one must be provided.",
            "- --working-dir DIR: optional. Defaults to the current directory.",
            "- --max-iterations N: optional. Default 10.",
            "- --done-file PATH: optional. Stops when the file contains DONE.",
            "- --finish-token TOKEN: optional. Default FINISHED.",
            "- --metric-command CMD + --metric-regex REGEX + --metric-goal max|min + --target-value VALUE: optional, but all four are required together.",
            "- --no-improvement-limit N: optional. Default 2.",
            "",
            "What one iteration does:",
            "1. Build the Codex prompt from the original goal, instruction files, and prior memory.",
            "2. Run Codex inside the selected working directory.",
            "3. Save the prompt, response, and iteration record under .agent-loop/.",
            "4. Parse the AGENT_LOOP_REPORT returned by Codex.",
            "5. Decide whether to continue or stop.",
            "",
            "Instruction sources:",
            "- System Codex instructions from %USERPROFILE%\\.codex\\AGENTS.md, or from AGENT_CONNECT_CODEX_SYSTEM_DIR if set.",
            "- Any AGENTS.md files found from parent folders down to the working directory.",
            "- These instruction layers are merged into the Codex system prompt before each iteration.",
            "",
            "Prompting rules that work well:",
            "- State the final goal clearly.",
            "- Tell agent-loop what files or directories it may change.",
            "- Tell it how each iteration should improve on the previous one.",
            "- Tell it what not to touch if the workspace contains unrelated files.",
            "- Use an objective stop condition when possible.",
            "",
            "Stop conditions:",
            "- Finish token reported by the agent, default FINISHED.",
            "- done-file contains DONE.",
            "- Metric target reached.",
            "- No-improvement limit reached.",
            "- Max iterations reached.",
            "- Agent reports BLOCKED.",
            "",
            "Run state and inspection:",
            "- .agent-loop/runs/<run-id>/run.json",
            "- .agent-loop/runs/<run-id>/memory.md",
            "- .agent-loop/runs/<run-id>/iterations/<n>-prompt.txt",
            "- .agent-loop/runs/<run-id>/iterations/<n>-response.txt",
            "- V1 has no built-in resume, reset, or status command. Inspect run.json and memory.md directly.",
            "- If you want only the next step, use --max-iterations 1.",
            "",
            "Exit codes:",
            "- 0: success, or help text printed successfully.",
            "- 1: blocked, stopped, or runtime error.",
            "- 2: argument parsing or usage error from argparse.",
            "",
            "Safety notes:",
            "- agent-loop is action-capable and can modify files in the target workspace.",
            "- Use a scoped working directory when you want the loop to focus on one project or one subfolder.",
            "- Prefer explicit stop conditions when you do not want open-ended changes.",
            "",
            "Example commands:",
            "agent-loop run --model codex --working-dir . --prompt \"Improve the README until it clearly explains setup and usage.\"",
            "agent-loop run --model codex --working-dir . --prompt \"Fix the failing tests and write DONE to done.txt when the suite passes.\" --done-file done.txt",
            "agent-loop run --model codex --working-dir . --prompt \"Optimize this benchmark.\" --metric-command \"python bench.py\" --metric-regex \"score=([0-9.]+)\" --metric-goal max --target-value 95",
            "",
            "What to tell Codex in another project:",
            "- agent-loop is available as a local CLI.",
            "- Use it when a task benefits from repeated improvement with memory.",
            "- Choose a working directory, a concrete goal, and a stop condition.",
            "- Use --max-iterations 1 if you want just the next loop step instead of a full run.",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-loop",
        description="Run Codex in an iterative loop until a stop condition is met.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    help_topics: dict[str, argparse.ArgumentParser] = {}

    help_parser = subparsers.add_parser("help", help="Show general help, run help, or the Codex usage guide.")
    help_parser.add_argument("topic", nargs="?", choices=("run", "guide"))

    run_parser = subparsers.add_parser("run", help="Start a new loop run.")
    help_topics["run"] = run_parser
    run_parser.add_argument(
        "--model",
        required=True,
        choices=("codex",),
        help="Model id. V1 supports only codex.",
    )
    prompt_group = run_parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", help="Inline goal text.")
    prompt_group.add_argument("--prompt-file", help="Path to a UTF-8 goal file.")
    run_parser.add_argument(
        "--working-dir",
        help="Workspace directory where Codex should run. Defaults to the current directory.",
    )
    run_parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Hard safety limit for loop iterations.",
    )
    run_parser.add_argument(
        "--done-file",
        help='Optional sentinel file. If its trimmed contents equal "DONE", the loop stops successfully.',
    )
    run_parser.add_argument(
        "--finish-token",
        default="FINISHED",
        help="Completion token expected in the AGENT_LOOP_REPORT status line.",
    )
    run_parser.add_argument(
        "--metric-command",
        help="Optional shell command that prints the metric output to parse after each iteration.",
    )
    run_parser.add_argument(
        "--metric-regex",
        help="Regex with one capture group for the metric value.",
    )
    run_parser.add_argument(
        "--metric-goal",
        choices=("max", "min"),
        help="Whether bigger or smaller values are better for the measured metric.",
    )
    run_parser.add_argument(
        "--target-value",
        type=float,
        help="Target metric threshold used for successful termination.",
    )
    run_parser.add_argument(
        "--no-improvement-limit",
        type=int,
        default=2,
        help="Stop after this many consecutive non-improving iterations.",
    )
    setattr(parser, "_help_topics", help_topics)
    return parser


def _print_subcommand_help(parser: argparse.ArgumentParser, topic: str) -> None:
    help_topics = getattr(parser, "_help_topics", {})
    try:
        help_topics[topic].print_help()
    except KeyError as exc:
        raise ReviewError(f"unsupported help topic: {topic}") from exc


def _normalize_finish_token(token: str) -> str:
    normalized = token.strip().upper()
    if not normalized:
        raise ReviewError("finish token is empty")
    if re.fullmatch(r"[A-Z0-9_-]+", normalized) is None:
        raise ReviewError("finish token must contain only letters, numbers, hyphens, or underscores")
    return normalized


def _resolve_working_dir(path: str | None) -> str:
    resolved = Path(path or Path.cwd()).resolve()
    if not resolved.exists():
        raise ReviewError(f"working directory not found: {resolved}")
    if not resolved.is_dir():
        raise ReviewError(f"working directory is not a directory: {resolved}")
    return str(resolved)


def _resolve_optional_path(path: str | None, working_dir: str) -> str | None:
    if path is None:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path(working_dir) / candidate
    return str(candidate.resolve())


def _build_metric_config(args: argparse.Namespace) -> MetricConfig | None:
    metric_fields = [
        args.metric_command,
        args.metric_regex,
        args.metric_goal,
        args.target_value,
    ]
    if not any(field is not None for field in metric_fields):
        return None
    if any(field is None for field in metric_fields):
        raise ReviewError(
            "metric configuration requires --metric-command, --metric-regex, --metric-goal, and --target-value"
        )
    try:
        pattern = re.compile(args.metric_regex)
    except re.error as exc:
        raise ReviewError(f"metric regex is invalid: {exc}") from exc
    if pattern.groups != 1:
        raise ReviewError("metric regex must contain exactly one capture group")
    return MetricConfig(
        command=args.metric_command,
        pattern=args.metric_regex,
        goal=args.metric_goal,
        target_value=float(args.target_value),
    )


def _done_file_is_complete(done_file: str | None) -> bool:
    if done_file is None:
        return False
    path = Path(done_file)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise ReviewError(f"could not read done file {path}: {detail}") from exc
    return text.strip() == "DONE"


def _run_metric_command(metric_config: MetricConfig, working_dir: str) -> float:
    completed = subprocess.run(
        metric_config.command,
        text=True,
        capture_output=True,
        cwd=working_dir,
        shell=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
        raise ReviewError(f"metric command failed: {detail}")

    match = re.search(metric_config.pattern, completed.stdout)
    if match is None:
        raise ReviewError("metric regex did not match metric command output")
    try:
        value = float(match.group(1))
    except ValueError as exc:
        raise ReviewError("metric value is not a valid float") from exc
    if not math.isfinite(value):
        raise ReviewError("metric value must be finite")
    return value


def _metric_is_better(value: float, best_value: float | None, goal: str) -> bool:
    if best_value is None:
        return True
    if goal == "max":
        return value > best_value
    return value < best_value


def _metric_reaches_target(value: float, metric_config: MetricConfig) -> bool:
    if metric_config.goal == "max":
        return value >= metric_config.target_value
    return value <= metric_config.target_value


def parse_loop_report(response_text: str, *, finish_token: str = "FINISHED") -> LoopReport:
    normalized = response_text.replace("\r\n", "\n")
    finish_token = _normalize_finish_token(finish_token)

    status_match = re.search(rf"(?m)^{re.escape(finish_token)}$", normalized)
    if status_match is not None:
        return LoopReport(
            status=finish_token,
            improvement="UNKNOWN",
            agent_metric=None,
            summary_lines=(),
            next_lines=(),
        )

    start = normalized.rfind("AGENT_LOOP_REPORT")
    if start == -1:
        return LoopReport(
            status="CONTINUE",
            improvement="UNKNOWN",
            agent_metric=None,
            summary_lines=(),
            next_lines=(),
        )

    lines = normalized[start:].splitlines()
    status = "CONTINUE"
    improvement = "UNKNOWN"
    agent_metric: float | None = None
    summary_lines: list[str] = []
    next_lines: list[str] = []
    section: str | None = None

    for raw_line in lines[1:]:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("STATUS:"):
            candidate = stripped.split(":", 1)[1].strip().upper()
            if candidate in {"CONTINUE", "BLOCKED", finish_token}:
                status = candidate
            section = None
            continue
        if stripped.startswith("IMPROVEMENT:"):
            candidate = stripped.split(":", 1)[1].strip().upper()
            if candidate in {"BETTER", "SAME", "WORSE", "UNKNOWN"}:
                improvement = candidate
            section = None
            continue
        if stripped.startswith("METRIC:"):
            raw_metric = stripped.split(":", 1)[1].strip()
            if raw_metric.upper() != "NA":
                try:
                    parsed_metric = float(raw_metric)
                except ValueError:
                    parsed_metric = None
                if parsed_metric is not None and math.isfinite(parsed_metric):
                    agent_metric = parsed_metric
            section = None
            continue
        if stripped == "SUMMARY:":
            section = "summary"
            continue
        if stripped == "NEXT:":
            section = "next"
            continue
        if stripped.startswith("-"):
            if section == "summary":
                summary_lines.append(stripped)
            elif section == "next":
                next_lines.append(stripped)

    return LoopReport(
        status=status,
        improvement=improvement,
        agent_metric=agent_metric,
        summary_lines=tuple(summary_lines),
        next_lines=tuple(next_lines),
    )


def _fallback_bullets_from_response(response_text: str) -> tuple[str, ...]:
    bullets: list[str] = []
    for line in response_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "AGENT_LOOP_REPORT":
            continue
        if stripped.startswith(("STATUS:", "IMPROVEMENT:", "METRIC:", "SUMMARY:", "NEXT:")):
            continue
        bullets.append(f"- {stripped}")
        if len(bullets) == 5:
            break
    if bullets:
        return tuple(bullets)
    return ("- No concise summary was available from the agent response.",)


def _summary_lines(report: LoopReport, response_text: str) -> tuple[str, ...]:
    if report.summary_lines:
        return report.summary_lines
    return _fallback_bullets_from_response(response_text)


def _next_lines(report: LoopReport) -> tuple[str, ...]:
    if report.next_lines:
        return report.next_lines
    return ("- Continue from the current workspace state.",)


def _format_memory_entry(
    *,
    iteration: int,
    completed_at: str,
    report: LoopReport,
    summary_lines: tuple[str, ...],
    next_lines: tuple[str, ...],
    measured_metric: float | None,
    best_metric: float | None,
) -> str:
    measured_text = "NA" if measured_metric is None else str(measured_metric)
    best_text = "NA" if best_metric is None else str(best_metric)
    sections = [
        f"## Iteration {iteration}",
        f"TIMESTAMP: {completed_at}",
        f"STATUS: {report.status}",
        f"IMPROVEMENT: {report.improvement}",
        f"AGENT_METRIC: {'NA' if report.agent_metric is None else report.agent_metric}",
        f"MEASURED_METRIC: {measured_text}",
        f"BEST_METRIC: {best_text}",
        "",
        "SUMMARY:",
        *summary_lines,
        "",
        "NEXT:",
        *next_lines,
    ]
    return "\n".join(sections)


def _validate_loop_settings(max_iterations: int, no_improvement_limit: int) -> None:
    if max_iterations <= 0:
        raise ReviewError("max iterations must be greater than zero")
    if no_improvement_limit <= 0:
        raise ReviewError("no improvement limit must be greater than zero")


def _build_run_summary(run: dict) -> dict:
    summary = {
        "run_id": run["run_id"],
        "status": run["status"],
        "stop_reason": run["stop_reason"],
        "iterations": len(run["iterations"]),
    }
    if run.get("best_metric") is not None:
        summary["best_metric"] = run["best_metric"]
    return summary


def format_run_summary(summary: dict) -> str:
    lines = [
        f"RUN_ID: {summary['run_id']}",
        f"STATUS: {summary['status']}",
        f"STOP_REASON: {summary['stop_reason']}",
        f"ITERATIONS: {summary['iterations']}",
    ]
    if "best_metric" in summary:
        lines.append(f"BEST_METRIC: {summary['best_metric']}")
    return "\n".join(lines)


def run_loop(
    *,
    model_id: str,
    prompt_text: str,
    working_dir: str,
    max_iterations: int,
    done_file: str | None,
    finish_token: str,
    metric_config: MetricConfig | None,
    no_improvement_limit: int,
) -> dict:
    if not prompt_text.strip():
        raise ReviewError("prompt is empty")

    _validate_loop_settings(max_iterations, no_improvement_limit)
    resolved_working_dir = _resolve_working_dir(working_dir)
    finish_token = _normalize_finish_token(finish_token)
    resolved_done_file = _resolve_optional_path(done_file, resolved_working_dir)

    spec = get_model_spec(model_id)
    if spec.model_id != "codex":
        raise ReviewError("agent-loop v1 only supports --model codex")
    backend = resolve_backend(spec)

    run = create_run(
        model_id=spec.model_id,
        backend=backend,
        working_dir=resolved_working_dir,
        prompt_text=prompt_text,
        max_iterations=max_iterations,
        finish_token=finish_token,
        done_file=resolved_done_file,
        metric_config=metric_config.as_dict() if metric_config is not None else None,
        no_improvement_limit=no_improvement_limit,
    )

    try:
        if _done_file_is_complete(resolved_done_file):
            finalize_run(run, status="SUCCESS", stop_reason="done-file")
            return _build_run_summary(run)

        system_instruction = build_loop_system_instruction(
            working_dir=resolved_working_dir,
            finish_token=finish_token,
        )

        for iteration in range(1, max_iterations + 1):
            started_at = utc_now()
            memory_text = read_memory(run)
            user_payload = build_loop_user_payload(
                prompt_text=prompt_text,
                memory_text=memory_text,
                iteration=iteration,
                max_iterations=max_iterations,
                finish_token=finish_token,
            )
            response_text = run_model_request(
                spec,
                backend,
                system_instruction,
                user_payload,
                resolved_working_dir,
                execution_profile=LOOP_EXECUTION_PROFILE,
            )
            report = parse_loop_report(response_text, finish_token=finish_token)
            measured_metric = _run_metric_command(metric_config, resolved_working_dir) if metric_config else None

            if metric_config is not None:
                metric_improved = _metric_is_better(measured_metric, run["best_metric"], metric_config.goal)
                if metric_improved:
                    run["best_metric"] = measured_metric
            else:
                metric_improved = report.improvement == "BETTER"

            if metric_improved:
                run["consecutive_non_improvement"] = 0
            else:
                run["consecutive_non_improvement"] += 1

            completed_at = utc_now()
            summary_lines = _summary_lines(report, response_text)
            next_lines = _next_lines(report)
            record = {
                "iteration": iteration,
                "started_at": started_at,
                "completed_at": completed_at,
                "agent_status": report.status,
                "agent_improvement": report.improvement,
                "agent_metric": report.agent_metric,
                "measured_metric": measured_metric,
                "best_metric_after_iteration": run["best_metric"],
                "consecutive_non_improvement": run["consecutive_non_improvement"],
                "summary_lines": list(summary_lines),
                "next_lines": list(next_lines),
            }
            memory_entry = _format_memory_entry(
                iteration=iteration,
                completed_at=completed_at,
                report=report,
                summary_lines=summary_lines,
                next_lines=next_lines,
                measured_metric=measured_metric,
                best_metric=run["best_metric"],
            )
            append_iteration(
                run,
                iteration=iteration,
                prompt_text=user_payload,
                response_text=response_text,
                record=record,
                memory_entry=memory_entry,
            )

            if _done_file_is_complete(resolved_done_file):
                finalize_run(run, status="SUCCESS", stop_reason="done-file")
                return _build_run_summary(run)
            if report.status == finish_token:
                finalize_run(run, status="SUCCESS", stop_reason="agent-finished")
                return _build_run_summary(run)
            if metric_config is not None and _metric_reaches_target(measured_metric, metric_config):
                finalize_run(run, status="SUCCESS", stop_reason="target-metric")
                return _build_run_summary(run)
            if report.status == "BLOCKED":
                finalize_run(run, status="BLOCKED", stop_reason="agent-blocked")
                return _build_run_summary(run)
            if run["consecutive_non_improvement"] >= no_improvement_limit:
                finalize_run(run, status="STOPPED", stop_reason="no-improvement")
                return _build_run_summary(run)

        finalize_run(run, status="STOPPED", stop_reason="max-iterations")
        return _build_run_summary(run)
    except ReviewError as exc:
        finalize_run(run, status="ERROR", stop_reason="runtime-error", error=str(exc))
        raise
    except Exception as exc:
        finalize_run(run, status="ERROR", stop_reason="runtime-error", error=str(exc))
        raise ReviewError(f"agent-loop failed unexpectedly: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "help":
            if args.topic is None:
                parser.print_help()
                _write_line(sys.stdout, "")
                _write_line(sys.stdout, format_loop_guide())
            elif args.topic == "guide":
                _write_line(sys.stdout, format_loop_guide())
            else:
                _print_subcommand_help(parser, args.topic)
            return 0

        if args.command != "run":
            raise ReviewError(f"unsupported command: {args.command}")

        prompt_text = _load_prompt_text(args.prompt, args.prompt_file)
        metric_config = _build_metric_config(args)
        summary = run_loop(
            model_id=args.model,
            prompt_text=prompt_text,
            working_dir=args.working_dir or str(Path.cwd()),
            max_iterations=args.max_iterations,
            done_file=args.done_file,
            finish_token=args.finish_token,
            metric_config=metric_config,
            no_improvement_limit=args.no_improvement_limit,
        )
        _write_line(sys.stdout, format_run_summary(summary))
        return 0 if summary["status"] == "SUCCESS" else 1
    except ReviewError as exc:
        _write_line(sys.stderr, f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
