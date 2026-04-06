# `agent-loop`

`agent-loop` is a Codex-first CLI for repeated workspace improvement.
It runs Codex on the same goal across multiple iterations, keeps memory between
runs, and stops when a finish condition or safety limit is reached.

## When To Use It

Use `agent-loop` when one pass is not enough.

- building a feature in several improving versions
- fixing bugs and rerunning checks until the issue is resolved
- refactoring a file or module step by step
- improving tests or documentation over multiple passes
- optimizing toward a measurable target

## Requirements

- Python `>= 3.13`
- the native `codex` CLI installed and available on `PATH`
- a valid `codex` CLI login
- a target workspace that Codex is allowed to modify

`agent-loop` currently runs only with `--model codex`.

## Setup

Install the project:

```bash
python -m pip install -e .
```

Check the built-in help:

```bash
agent-loop help run
agent-loop help guide
```

## Quick Start

Run the loop in the current directory:

```bash
agent-loop run --model codex --prompt "<goal>"
```

Run the loop in another project:

```bash
agent-loop run --model codex --working-dir ../target-repo --prompt-file prompts/task.txt
```

## Common Options

- `--prompt TEXT`
  Inline goal text.
- `--prompt-file FILE`
  Load the goal from a file.
- `--working-dir DIR`
  Run inside another project or folder.
- `--max-iterations N`
  Hard stop after `N` iterations. Default: `10`.
- `--done-file PATH`
  Stop when that file contains `DONE`.
- `--metric-command CMD`
  Run a command after each iteration to measure progress.
- `--metric-regex REGEX`
  Extract the metric value from the command output.
- `--metric-goal max|min`
  Decide whether bigger or smaller values are better.
- `--target-value NUMBER`
  Stop when the metric reaches this value.
- `--no-improvement-limit N`
  Stop after `N` non-improving iterations. Default: `2`.

## Common Stop Conditions

Stop when the loop writes `DONE`:

```bash
agent-loop run --model codex --working-dir . --prompt "Fix the failing tests and write DONE to done.txt when the suite passes." --done-file done.txt
```

Stop when a metric reaches a target:

```bash
agent-loop run --model codex --working-dir . --prompt "Optimize this benchmark." --metric-command "python bench.py" --metric-regex "score=([0-9.]+)" --metric-goal max --target-value 95
```

## Notes

- Run data is written under `.agent-loop/`.
- `agent-loop` is action-capable and can modify files in the target workspace.
- If you want the loop to stay focused, use a narrow `--working-dir` and an explicit stop condition.
