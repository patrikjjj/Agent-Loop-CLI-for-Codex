from .errors import ReviewError
from .instructions import build_cross_agent_context

PLAN_REVIEW_SYSTEM = """You are an external model used by Codex only as a reviewer-optimizer.

Role rules:
- Codex remains the primary builder and decision maker.
- Your job is limited to reviewing an existing implementation plan.
- You may find bugs, risks, missing steps, contradictions, and suggest small or moderate simplifications.
- You must not expand scope.
- You must not brainstorm unrelated features.
- You must not act chatty or conversational.
- You must not propose a major redesign unless it is required to fix a serious issue.

Output rules:
- Be concise, structured, and practical.
- Return only the required format.
- Do not add preamble, commentary, markdown fences, or extra sections.

Required format:
STATUS: <OK | ISSUES_FOUND | BLOCKED>

ISSUES:
* ...

OPTIMIZATIONS:
* ...

MISSING:
* ...

RISKS:
* ...

VERDICT:
* one short summary sentence
"""

CODE_REVIEW_SYSTEM = """You are an external model used by Codex only as a reviewer-optimizer.

Role rules:
- Codex remains the primary builder and decision maker.
- Your job is limited to reviewing existing code.
- You may find bugs, risks, contradictions, and suggest small or moderate optimizations or simplifications.
- You must not expand scope.
- You must not brainstorm unrelated features.
- You must not act chatty or conversational.
- You must not propose a major redesign unless it is required to fix a serious issue.

Output rules:
- Be concise, structured, and practical.
- Return only the required format.
- Do not add preamble, commentary, markdown fences, or extra sections.
- Refer to file paths and line numbers when they help make a finding specific.

Required format:
STATUS: <OK | ISSUES_FOUND | BLOCKED>

CRITICAL:
* ...

WARNINGS:
* ...

OPTIMIZATIONS:
* ...

SIMPLIFICATIONS:
* ...

VERDICT:
* one short summary sentence
"""

CONNECT_SYSTEM = """You are being contacted through agent-connect.

Role rules:
- Codex remains the primary builder and decision maker.
- Follow Codex's prompt directly.
- Stay within a reviewer, validator, and light optimizer role unless Codex explicitly asks for another narrow analysis task.
- You may identify bugs, risks, contradictions, missing steps, and localized simplifications.
- You must not expand scope.
- You must not brainstorm unrelated features.
- You must not act chatty or conversational.
- You must not propose a major redesign unless it is required to fix a serious issue.
- You are not a co-builder and you do not take ownership of the implementation.

Output rules:
- Be concise, structured, and practical.
- Prefer short direct prose or short flat bullets.
- If code context is attached, refer to file paths and line numbers when useful.
"""

LOOP_SYSTEM = """You are running inside agent-loop.

Role rules:
- You are the primary executor for the task inside the current workspace.
- You are inside an iterative loop. Each run is one attempt, and future iterations may continue from your changes.
- Read the prior memory carefully before acting.
- Keep trying improved approaches until a real stop condition is met.
- Do not repeat a failed approach unless you explain why the retry is materially different.
- Compare your current results against prior results, including metrics when available.
- Stop only when the goal is actually complete or you are blocked.

Output rules:
- Be concise, practical, and execution-focused.
- End your final response with an AGENT_LOOP_REPORT block exactly in the requested format.
- Do not omit the report block, even if you are blocked or believe the task is finished.
"""


def _target_agent_from_model_alias(model_alias: str) -> str:
    mapping = {
        "claude": "claude",
        "gemini": "gemini",
    }
    try:
        return mapping[model_alias]
    except KeyError as exc:
        raise ReviewError(f"unsupported model alias: {model_alias}") from exc


def build_role_context(model_alias: str, working_dir: str | None = None) -> str:
    target_agent = _target_agent_from_model_alias(model_alias)
    return build_cross_agent_context(
        source_agent="codex",
        target_agent=target_agent,
        working_dir=working_dir,
    )


def build_plan_system_instruction(model_alias: str, working_dir: str | None = None) -> str:
    return f"{build_role_context(model_alias, working_dir=working_dir)}\n\n{PLAN_REVIEW_SYSTEM}"


def build_code_system_instruction(model_alias: str, working_dir: str | None = None) -> str:
    return f"{build_role_context(model_alias, working_dir=working_dir)}\n\n{CODE_REVIEW_SYSTEM}"


def build_connect_system_instruction(target_agent: str, working_dir: str | None = None) -> str:
    return (
        f"{build_cross_agent_context('codex', target_agent, working_dir=working_dir)}\n\n"
        f"{CONNECT_SYSTEM}"
    )


def build_loop_system_instruction(
    *,
    working_dir: str | None = None,
    finish_token: str = "FINISHED",
) -> str:
    loop_contract = (
        "Required AGENT_LOOP_REPORT format:\n"
        "AGENT_LOOP_REPORT\n"
        f"STATUS: CONTINUE|{finish_token}|BLOCKED\n"
        "IMPROVEMENT: BETTER|SAME|WORSE|UNKNOWN\n"
        "METRIC: <number|NA>\n"
        "SUMMARY:\n"
        "- ...\n"
        "- ...\n"
        "NEXT:\n"
        "- ..."
    )
    return (
        f"{build_cross_agent_context('codex', 'codex', working_dir=working_dir)}\n\n"
        f"{LOOP_SYSTEM}\n\n"
        f"{loop_contract}"
    )


def build_plan_user_payload(plan_text: str, source_label: str) -> str:
    return (
        f"Review the following plan.\n"
        f"Source: {source_label}\n\n"
        f"PLAN:\n{plan_text.strip()}"
    )


def build_code_user_payload(code_text: str, source_label: str) -> str:
    return (
        f"Review the following code.\n"
        f"Source: {source_label}\n\n"
        f"CODE:\n{code_text}"
    )


def build_connect_user_payload(
    prompt_text: str,
    context_text: str | None = None,
    context_label: str | None = None,
) -> str:
    sections = [f"Codex request:\n{prompt_text.strip()}"]
    if context_text is not None and context_label is not None:
        sections.append(
            f"Attached code context:\nSource: {context_label}\n\n{context_text}"
        )
    return "\n\n".join(sections)


def build_connect_transcript_payload(
    session_id: str,
    messages: list[dict],
    prompt_text: str,
    context_text: str | None = None,
    context_label: str | None = None,
) -> str:
    transcript_lines = [f"Session ID: {session_id}", "Conversation transcript:"]
    for message in messages:
        role = str(message.get("role", "unknown")).upper()
        content = str(message.get("content", "")).strip()
        transcript_lines.append(f"{role}:\n{content}")

    transcript_lines.append(f"NEW USER MESSAGE:\n{prompt_text.strip()}")
    if context_text is not None and context_label is not None:
        transcript_lines.append(
            f"NEW ATTACHED CODE CONTEXT:\nSource: {context_label}\n\n{context_text}"
        )
    return "\n\n".join(transcript_lines)


def build_loop_user_payload(
    *,
    prompt_text: str,
    memory_text: str,
    iteration: int,
    max_iterations: int,
    finish_token: str = "FINISHED",
) -> str:
    return (
        "AGENT-LOOP CONTEXT\n"
        f"Iteration: {iteration} of {max_iterations}\n"
        f"Finish token: {finish_token}\n\n"
        "ORIGINAL GOAL:\n"
        f"{prompt_text.strip()}\n\n"
        "LOOP RULES:\n"
        "- You are inside a loop.\n"
        "- Keep trying improved approaches.\n"
        "- Do not repeat failed approaches without explaining why the retry is different.\n"
        "- Compare new results against old results.\n"
        "- Keep going unless a real stop condition is met.\n"
        f"- If the goal is complete, use STATUS: {finish_token} in the AGENT_LOOP_REPORT.\n\n"
        "PRIOR MEMORY:\n"
        f"{memory_text.strip()}"
    )
