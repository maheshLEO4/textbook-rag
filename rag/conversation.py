from __future__ import annotations

import re

MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_MESSAGE_CHARS = 1200
FOLLOW_UP_REFERENCE = re.compile(
    r"\b(?:it|its|they|them|that|those|this|these|former|latter|previous|"
    r"second point|first point)\b",
    re.IGNORECASE,
)


def recent_history(history: list[dict]) -> list[dict[str, str]]:
    messages = []
    for item in history:
        role = item.get("role")
        content = item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            messages.append(
                {
                    "role": role,
                    "content": content[-MAX_HISTORY_MESSAGE_CHARS:],
                }
            )
    return messages[-MAX_HISTORY_MESSAGES:]


def retrieval_query(question: str, history: list[dict[str, str]]) -> str:
    if not history or not FOLLOW_UP_REFERENCE.search(question):
        return question

    previous_turns = "\n".join(
        f"{message['role'].title()}: {message['content']}" for message in history
    )
    return (
        f"Current question: {question}\n"
        f"Recent conversation for context:\n{previous_turns}"
    )
