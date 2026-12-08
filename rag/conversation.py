from __future__ import annotations

import json

from . import config
from .observability import log_error, log_info
from .prompts import QUERY_REWRITE_PROMPT

MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_MESSAGE_CHARS = 1200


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


def rewrite_question(
    question: str,
    history: list[dict[str, str]],
) -> str:
    """Resolve follow-up context into a standalone question with Groq."""
    if not history:
        return question

    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    log_info("Question context rewriting started")

    try:
        from groq import Groq

        client = Groq(api_key=config.GROQ_API_KEY)
        messages = [{"role": "system", "content": QUERY_REWRITE_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": question})

        response = client.chat.completions.create(
            model=config.GROQ_MODEL,
            temperature=0,
            max_tokens=256,
            response_format={"type": "json_object"},
            messages=messages,
        )

        content = response.choices[0].message.content or ""
        result = json.loads(content)
        if not isinstance(result, dict):
            raise ValueError("Groq response must be a JSON object")

        rewritten = result.get("standalone_question")
        if not isinstance(rewritten, str) or not rewritten.strip():
            raise ValueError(
                "Groq response must include a non-empty standalone_question"
            )

        rewritten = rewritten.strip()
        log_info(
            "Question context rewriting completed | "
            f"question_length={len(question)} | rewritten_length={len(rewritten)}"
        )
        return rewritten

    except Exception:
        log_error("Question context rewriting failed")
        raise
