
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from langsmith import traceable

from . import config
from .prompts import (
    TEXTBOOK_ANSWER_SYSTEM_PROMPT,
    build_structured_answer_system_prompt,
)
from .retrieval import Source
from .observability import log_info, log_error


REFUSAL = (
    "I couldn't find enough support for that in the selected textbooks, "
    "so I won't answer from general knowledge."
)

@dataclass
class AnswerResult:
    answer: str
    sources: list[Source] = field(default_factory=list)
    refused: bool = False


def _context(sources: list[Source]) -> str:
    blocks = []
    for s in sources:
        header = f"[{s.id}] {s.book_title} | {s.pages}"
        if s.section:
            header += f" | Section: {s.section}"
        blocks.append(f"{header}\n{s.text}")
    return "\n\n---\n\n".join(blocks)


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            data = json.loads(m.group(0))
        else:
            raise

    if not isinstance(data, dict):
        raise ValueError("Model response must be a JSON object")

    return data


def _trace_answer_inputs(inputs: dict) -> dict:
    """Keep sensitive question and textbook content out of trace inputs."""
    question = inputs.get("question", "")
    sources = inputs.get("sources", [])

    return {
        "question_length": len(question),
        "history_message_count": len(inputs.get("history", [])),
        "source_count": len(sources),
        "source_ids": [s.id for s in sources],
        "model": config.GROQ_MODEL,
    }


def _trace_answer_outputs(output: AnswerResult) -> dict:
    """Record answer metadata without recording the generated answer."""
    return {
        "refused": output.refused,
        "answer_length": len(output.answer),
        "source_count": len(output.sources),
        "source_ids": [s.id for s in output.sources],
    }


def _trace_structured_output(output: dict | None) -> dict:
    return {"valid_json": isinstance(output, dict)}


@traceable(
    name="Groq Answer Generation",
    run_type="llm",
    process_inputs=_trace_answer_inputs,
    process_outputs=_trace_answer_outputs,
)
def generate_answer(
    question: str,
    sources: list[Source],
    history: list[dict[str, str]] | None = None,
) -> AnswerResult:
    log_info("Answer generation started")

    if not sources:
        log_info("Answer generation refused: no sources provided")
        return AnswerResult(REFUSAL, [], True)

    if not config.GROQ_API_KEY:
        error = "GROQ_API_KEY is not set. Add it to your .env file."
        log_info("Answer generation failed: Groq API key is missing")
        raise RuntimeError(error)

    try:
        from groq import Groq

        client = Groq(api_key=config.GROQ_API_KEY)
        messages = [
            {"role": "system", "content": TEXTBOOK_ANSWER_SYSTEM_PROMPT}
        ]
        messages.extend(history or [])
        messages.append(
            {
                "role": "user",
                "content": f"SOURCES:\n{_context(sources)}\n\nQUESTION: {question}",
            }
        )

        resp = client.chat.completions.create(
            model=config.GROQ_MODEL,
            temperature=0.1,
            max_tokens=1024,
            response_format={"type": "json_object"},
            messages=messages,
        )

        # Log token usage without logging prompts or generated content.
        usage = getattr(resp, "usage", None)
        if usage:
            log_info(
                "Groq token usage | "
                f"prompt={getattr(usage, 'prompt_tokens', 0)} | "
                f"completion={getattr(usage, 'completion_tokens', 0)} | "
                f"total={getattr(usage, 'total_tokens', 0)}"
            )

        try:
            data = _parse_json(resp.choices[0].message.content or "")
        except Exception:
            log_info("Answer generation refused: invalid JSON response")
            return AnswerResult(REFUSAL, [], True)

        valid = {s.id for s in sources}
        text = str(data.get("answer", "")).strip()

        if not data.get("answerable") or not text:
            log_info("Answer generation refused: insufficient source support")
            return AnswerResult(REFUSAL, [], True)

        # Verify citations: drop invented IDs, require at least one real one.
        used = [
            i
            for i in dict.fromkeys(re.findall(r"\[(S\d+)\]", text))
            if i in valid
        ]

        text = re.sub(
            r"\[(S\d+)\]",
            lambda m: m.group(0) if m.group(1) in valid else "",
            text,
        )

        if not used:
            log_info("Answer generation refused: no valid citations")
            return AnswerResult(REFUSAL, [], True)

        result = AnswerResult(
            text,
            [s for s in sources if s.id in used],
            False,
        )

        log_info(
            f"Answer generation completed | "
            f"citations={len(result.sources)} | "
            f"answer_length={len(result.answer)}"
        )

        return result

    except Exception:
        log_error("Answer generation failed")
        raise


@traceable(
    name="Groq Structured Grounded Generation",
    run_type="llm",
    process_inputs=_trace_answer_inputs,
    process_outputs=_trace_structured_output,
)
def generate_structured_answer(
    question: str,
    sources: list[Source],
    instructions: str,
    history: list[dict[str, str]] | None = None,
    max_tokens: int = 1536,
) -> dict | None:
    """Generate a task-specific JSON response grounded in current sources."""
    if not sources:
        log_info("Structured answer refused: no sources provided")
        return None

    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    system_prompt = build_structured_answer_system_prompt(instructions)
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history or [])
    messages.append(
        {
            "role": "user",
            "content": f"SOURCES:\n{_context(sources)}\n\nQUESTION: {question}",
        }
    )

    try:
        from groq import Groq

        client = Groq(api_key=config.GROQ_API_KEY)
        response = client.chat.completions.create(
            model=config.GROQ_MODEL,
            temperature=0.1,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=messages,
        )
        usage = getattr(response, "usage", None)
        if usage:
            log_info(
                "Groq token usage | "
                f"prompt={getattr(usage, 'prompt_tokens', 0)} | "
                f"completion={getattr(usage, 'completion_tokens', 0)} | "
                f"total={getattr(usage, 'total_tokens', 0)}"
            )
    except Exception:
        log_error("Structured answer generation failed")
        raise

    try:
        return _parse_json(response.choices[0].message.content or "")
    except (json.JSONDecodeError, ValueError):
        log_info("Structured answer refused: invalid JSON response")
        return None
