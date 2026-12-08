
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from langsmith import traceable

from . import config
from .prompts import SYSTEM_PROMPT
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


def _is_json_validation_error(error: Exception) -> bool:
    body = getattr(error, "body", None)
    if getattr(error, "status_code", None) != 400 or not isinstance(body, dict):
        return False

    details = body.get("error")
    return (
        isinstance(details, dict)
        and details.get("code") == "json_validate_failed"
    )


def _response_format() -> dict:
    """Use strict JSON Schema for GPT-OSS; retain JSON mode for other models."""
    if config.GROQ_MODEL not in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
        return {"type": "json_object"}

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "textbook_answer",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "answerable": {"type": "boolean"},
                    "answer": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["answerable", "answer", "citations"],
                "additionalProperties": False,
            },
        },
    }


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
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history or [])
        llm_payload = f"SOURCES:\n{_context(sources)}\n\nQUESTION: {question}"
        # This is intentionally verbose: deployed Streamlit logs will show the
        # exact grounded passages and question sent to Groq. Treat the log as
        # sensitive because it now contains user questions and book excerpts.
        log_info(f"Groq request payload:\n{llm_payload}")
        messages.append(
            {
                "role": "user",
                "content": llm_payload,
            }
        )

        request = {
            "model": config.GROQ_MODEL,
            "temperature": 0.1,
            "max_tokens": 2048,
            "messages": messages,
        }
        try:
            resp = client.chat.completions.create(
                **request,
                response_format=_response_format(),
            )
        except Exception as error:
            if not _is_json_validation_error(error):
                raise

            log_info(
                "Groq rejected constrained JSON generation; retrying without "
                "response_format"
            )
            resp = client.chat.completions.create(**request)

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

        # Prefer inline citations, but accept the model's structured citations
        # field when it omitted markers from the prose.
        inline_used = [
            i
            for i in dict.fromkeys(re.findall(r"\[(S\d+)\]", text))
            if i in valid
        ]
        declared = data.get("citations", [])
        declared_used = [
            i
            for i in dict.fromkeys(declared)
            if isinstance(i, str) and i in valid
        ] if isinstance(declared, list) else []

        text = re.sub(
            r"\[(S\d+)\]",
            lambda m: m.group(0) if m.group(1) in valid else "",
            text,
        )

        used = list(dict.fromkeys(inline_used + declared_used))

        if not used:
            log_info("Answer generation refused: no valid citations")
            return AnswerResult(REFUSAL, [], True)

        if not inline_used:
            text += "\n\n" + " ".join(f"[{source_id}]" for source_id in used)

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
