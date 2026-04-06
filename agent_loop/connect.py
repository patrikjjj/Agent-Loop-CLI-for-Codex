import argparse
import sys
from pathlib import Path

from .connect_runtime import ask_models, continue_session, format_ask_results, format_model_rows
from .env import load_project_env
from .errors import PartialResultsError, ReviewError
from .review import build_code_context, load_text_file, run_code_review, run_plan_review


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


def _add_common_context_args(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    context_group = parser.add_mutually_exclusive_group(required=required)
    context_group.add_argument(
        "--file",
        nargs="+",
        metavar="PATH",
        help="One or more UTF-8 files to attach as code context.",
    )
    context_group.add_argument(
        "--project",
        help="Path to a project directory to attach as recursive code context.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-connect",
        description="Wrap Codex, Claude, and Gemini behind one CLI for agent-to-agent interaction.",
    )
    subparsers = parser.add_subparsers(dest="command")
    help_topics: dict[str, argparse.ArgumentParser] = {}

    help_parser = subparsers.add_parser("help", help="Show general help or help for a subcommand.")
    help_parser.add_argument("topic", nargs="?", choices=("models", "ask", "continue", "review"))

    help_topics["models"] = subparsers.add_parser("models", help="List configured models and what they are good for.")

    ask_parser = subparsers.add_parser("ask", help="Send a prompt to one or more models.")
    help_topics["ask"] = ask_parser
    ask_parser.add_argument(
        "--model",
        nargs="+",
        required=True,
        metavar="MODEL",
        help="One or more model ids such as codex, claude-sonnet, gemini-pro, or gemini-flash.",
    )
    prompt_group = ask_parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", help="Inline prompt text.")
    prompt_group.add_argument("--prompt-file", help="Path to a UTF-8 prompt file.")
    _add_common_context_args(ask_parser)

    continue_parser = subparsers.add_parser("continue", help="Continue a previous session by session id.")
    help_topics["continue"] = continue_parser
    continue_parser.add_argument("--session", required=True, help="Session id returned by a previous ask or continue call.")
    continue_prompt_group = continue_parser.add_mutually_exclusive_group(required=True)
    continue_prompt_group.add_argument("--prompt", help="Inline follow-up prompt text.")
    continue_prompt_group.add_argument("--prompt-file", help="Path to a UTF-8 follow-up prompt file.")
    _add_common_context_args(continue_parser)

    review_parser = subparsers.add_parser("review", help="Run structured review modes.")
    help_topics["review"] = review_parser
    review_subparsers = review_parser.add_subparsers(dest="review_command", required=True)

    review_plan_parser = review_subparsers.add_parser("plan", help="Review a plan.")
    review_plan_parser.add_argument(
        "--model",
        required=True,
        choices=("claude", "gemini"),
        help="Reviewer provider alias.",
    )
    review_plan_source = review_plan_parser.add_mutually_exclusive_group(required=True)
    review_plan_source.add_argument("--prompt", help="Inline plan text to review.")
    review_plan_source.add_argument("--file", help="Path to a UTF-8 plan file.")

    review_code_parser = review_subparsers.add_parser(
        "code",
        help="Review one file, many files, or a whole project.",
    )
    review_code_parser.add_argument(
        "--model",
        required=True,
        choices=("claude", "gemini"),
        help="Reviewer provider alias.",
    )
    _add_common_context_args(review_code_parser, required=True)

    setattr(parser, "_help_topics", help_topics)

    return parser


def _load_prompt_text(inline_prompt: str | None, prompt_file: str | None) -> str:
    if inline_prompt is not None:
        if not inline_prompt.strip():
            raise ReviewError("prompt is empty")
        return inline_prompt
    if prompt_file is None:
        raise ReviewError("prompt is required")
    return load_text_file(prompt_file)


def _load_optional_context(
    file_paths: list[str] | None,
    project_path: str | None,
) -> tuple[str | None, str | None, str | None]:
    if file_paths or project_path:
        context_text, context_label, working_dir = build_code_context(
            file_paths=file_paths,
            project_path=project_path,
        )
        return context_text, context_label, working_dir
    return None, None, None


def _print_subcommand_help(parser: argparse.ArgumentParser, topic: str) -> None:
    help_topics = getattr(parser, "_help_topics", {})
    try:
        help_topics[topic].print_help()
    except KeyError as exc:
        raise ReviewError(f"unsupported help topic: {topic}") from exc


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "help":
            if args.topic is None:
                parser.print_help()
            else:
                _print_subcommand_help(parser, args.topic)
            return 0

        if args.command == "models":
            _write_line(sys.stdout, format_model_rows())
            return 0

        if args.command == "ask":
            prompt_text = _load_prompt_text(args.prompt, args.prompt_file)
            context_text, context_label, working_dir = _load_optional_context(args.file, args.project)
            results = ask_models(
                args.model,
                prompt_text,
                working_dir=working_dir or str(Path.cwd()),
                context_text=context_text,
                context_label=context_label,
            )
            _write_line(sys.stdout, format_ask_results(results))
            return 0

        if args.command == "continue":
            prompt_text = _load_prompt_text(args.prompt, args.prompt_file)
            context_text, context_label, working_dir = _load_optional_context(args.file, args.project)
            result = continue_session(
                args.session,
                prompt_text,
                working_dir=working_dir,
                context_text=context_text,
                context_label=context_label,
            )
            _write_line(sys.stdout, format_ask_results([result]))
            return 0

        if args.command == "review" and args.review_command == "plan":
            review_text = run_plan_review(
                model_alias=args.model,
                prompt=args.prompt,
                file_path=args.file,
            )
            _write_line(sys.stdout, review_text)
            return 0

        if args.command == "review" and args.review_command == "code":
            review_text = run_code_review(
                model_alias=args.model,
                file_paths=args.file,
                project_path=args.project,
            )
            _write_line(sys.stdout, review_text)
            return 0

        raise ReviewError(f"unsupported command: {args.command}")
    except PartialResultsError as exc:
        if exc.results:
            _write_line(sys.stdout, format_ask_results(exc.results))
        _write_line(sys.stderr, f"Error: {exc}")
        return 1
    except ReviewError as exc:
        _write_line(sys.stderr, f"Error: {exc}")
        return 1
