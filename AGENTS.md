# Codex Project Instructions

This repository is for the `agent-loop` CLI.

## Purpose

- Codex is the primary builder for this project.
- `agent-loop` should be useful across many different target projects, not tailored to one repository.
- The goal is to keep `agent-loop` simple, reliable, readable, and broadly reusable.
- External agent feedback is optional and advisory only.

## Codex

- Codex remains the implementation owner and decision maker.
- Prefer direct local implementation over elaborate orchestration.
- Keep the loop contract, stop conditions, and persisted run state easy to inspect.
- Prefer behavior and defaults that generalize cleanly across different repositories and task types.

## Shared Rules

- Keep the CLI narrow and practical.
- Prefer explicit local state over hidden memory.
- Avoid assumptions that only make sense for this repository.
- Preserve stable behavior for run state under `.agent-loop/`.
- Respect project, folder, and system instruction files when building prompts.
