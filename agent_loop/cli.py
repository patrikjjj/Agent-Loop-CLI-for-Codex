import argparse
import sys

from .env import load_project_env
from .errors import InvalidTimespanError, ReviewError
from .review import run_code_review, run_plan_review
from .search import run_search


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-review",
        description="Compatibility wrapper for structured agent-connect review commands.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="Review a plan.")
    plan_parser.add_argument(
        "--model",
        required=True,
        choices=("claude", "gemini"),
        help="Reviewer provider alias.",
    )
    plan_source = plan_parser.add_mutually_exclusive_group(required=True)
    plan_source.add_argument("--prompt", help="Inline plan text to review.")
    plan_source.add_argument("--file", help="Path to a UTF-8 plan file.")

    code_parser = subparsers.add_parser(
        "code",
        help="Review one file, many files, or a whole project.",
    )
    code_parser.add_argument(
        "--model",
        required=True,
        choices=("claude", "gemini"),
        help="Reviewer provider alias.",
    )
    code_source = code_parser.add_mutually_exclusive_group(required=True)
    code_source.add_argument(
        "--file",
        nargs="+",
        metavar="PATH",
        help="One or more UTF-8 code files to review.",
    )
    code_source.add_argument(
        "--project",
        help="Path to a project directory to review recursively.",
    )

    search_parser = subparsers.add_parser(
        "search",
        help="Find files modified more recently than a given time window.",
    )
    search_parser.add_argument(
        "--within",
        help='Timespan like "1d" or "2w".',
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "plan":
            review_text = run_plan_review(
                model_alias=args.model,
                prompt=args.prompt,
                file_path=args.file,
            )
        elif args.command == "code":
            review_text = run_code_review(
                model_alias=args.model,
                file_paths=args.file,
                project_path=args.project,
            )
        else:
            review_text = run_search(
                within=args.within,
            )
    except InvalidTimespanError as exc:
        _write_line(sys.stderr, f"Error: {exc}")
        raise SystemExit(1)
    except ReviewError as exc:
        _write_line(sys.stderr, f"Error: {exc}")
        return 1

    _write_line(sys.stdout, review_text)
    return 0
