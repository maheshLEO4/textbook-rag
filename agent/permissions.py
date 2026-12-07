from __future__ import annotations

from collections.abc import Mapping
from typing import Any


TOOL_INFO = {
    "textbook_search": (
        "Textbook Search",
        "Search the selected textbooks for passages relevant to a question.",
    ),
    "multi_book_search": (
        "Multi-Book Search",
        "Search and compare evidence across multiple selected textbooks.",
    ),
    "query_rewriter": (
        "Query Rewriter",
        "Rewrite an unclear follow-up as a standalone textbook search query.",
    ),
    "source_verification": (
        "Source Verification",
        "Check whether a claim is supported by passages retrieved now.",
    ),
    "topic_summary": (
        "Topic Summary",
        "Summarize a textbook topic from freshly retrieved passages. For follow-ups, infer the topic from recent chat; do not require an indexed section heading.",
    ),
    "quiz_generator": (
        "Quiz Generator",
        "Create a grounded quiz; set topic, Easy/Medium/Hard difficulty, 1-10 questions, and multiple_choice, short_answer, or mixed type.",
    ),
}

TOOL_NAMES = tuple(TOOL_INFO)


class ToolPermissionError(PermissionError):
    """Raised when a tool is not in the current request's allowlist."""


def require_tool_permission(tool_name: str, enabled_tools: set[str] | frozenset[str]) -> None:
    if tool_name not in TOOL_INFO:
        raise ToolPermissionError(f"Unknown agent tool: {tool_name}")
    if tool_name not in enabled_tools:
        label = TOOL_INFO[tool_name][0]
        raise ToolPermissionError(f"{label} is disabled for this session.")


def execute_enabled_tool(
    tool_name: str,
    arguments: Mapping[str, Any],
    tools: Mapping[str, Any],
    enabled_tools: set[str] | frozenset[str],
) -> Any:
    """Enforce the session allowlist before dispatching a backend tool call."""
    require_tool_permission(tool_name, enabled_tools)
    tool = tools.get(tool_name)
    if tool is None:
        raise ToolPermissionError(f"{TOOL_INFO[tool_name][0]} is not registered.")
    return tool.invoke(dict(arguments))
