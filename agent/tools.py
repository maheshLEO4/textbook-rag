from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Literal

from langchain_core.tools import BaseTool, StructuredTool
from langchain_groq import ChatGroq

from rag import config, retrieval
from rag.answer import (
    REFUSAL,
    AnswerResult,
    generate_answer,
    generate_structured_answer,
)
from rag.observability import log_info
from rag.retrieval import Source

from .permissions import TOOL_INFO, require_tool_permission
from rag.prompts import (
    SOURCE_VERIFICATION_INSTRUCTIONS,
    build_query_rewrite_prompt,
    quiz_instructions,
    quiz_question,
    topic_summary_question,
)


MAX_TOOL_CALLS = 3


@dataclass
class ToolContext:
    enabled_tools: frozenset[str]
    selected_book_ids: list[str]
    catalog: dict
    history: list[dict[str, str]]
    activity_callback: Callable[[dict[str, str]], None] | None = None
    sources: list[Source] = field(default_factory=list)
    candidates: list[Source] = field(default_factory=list)
    final_sources: list[Source] = field(default_factory=list)
    final_text: str = ""
    refused: bool = False
    rewritten_query: str = ""
    last_tool: str = ""
    tool_calls: int = 0
    retrieval_calls: int = 0
    llm_calls: int = 0
    timings: dict[str, float] = field(
        default_factory=lambda: {
            "retrieval_seconds": 0.0,
            "rewrite_seconds": 0.0,
            "llm_seconds": 0.0,
        }
    )
    activity: list[dict[str, str]] = field(default_factory=list)


def _activity(
    context: ToolContext,
    tool_name: str,
    status: str,
    description: str,
    elapsed: float | None = None,
) -> None:
    event = {
        "tool": TOOL_INFO[tool_name][0],
        "status": status,
        "description": description,
    }
    if elapsed is not None:
        event["elapsed"] = f"{elapsed:.2f}s"
    context.activity.append(event)
    if context.activity_callback:
        context.activity_callback(event)


def _run_tool(
    context: ToolContext,
    tool_name: str,
    description: str,
    operation: Callable[[], str],
) -> str:
    require_tool_permission(tool_name, context.enabled_tools)
    if context.tool_calls >= MAX_TOOL_CALLS:
        raise RuntimeError(f"Maximum of {MAX_TOOL_CALLS} tool calls reached.")

    context.tool_calls += 1
    context.last_tool = tool_name
    started = time.perf_counter()
    _activity(context, tool_name, "Running", description)
    try:
        result = operation()
    except Exception:
        _activity(
            context,
            tool_name,
            "Failed",
            description,
            time.perf_counter() - started,
        )
        raise

    elapsed = time.perf_counter() - started
    completion_description = (
        f"Rewritten query: {result}"
        if tool_name == "query_rewriter"
        else description
    )
    _activity(
        context,
        tool_name,
        "Completed",
        completion_description,
        elapsed,
    )
    log_info(
        f"Agent tool completed | tool={tool_name} | "
        f"time={elapsed:.2f}s | retrieval_calls={context.retrieval_calls}"
    )
    return result


def _retrieve(
    context: ToolContext,
    query: str,
    book_ids: list[str] | None = None,
    section_filter: str | None = None,
) -> list[Source]:
    context.retrieval_calls += 1
    started = time.perf_counter()
    retrieval_event = {
        "tool": "Retrieval",
        "status": "Running",
        "description": "Searching the selected ChromaDB records with hybrid retrieval.",
    }
    context.activity.append(retrieval_event)
    if context.activity_callback:
        context.activity_callback(retrieval_event)
    try:
        kept, candidates = retrieval.retrieve(
            query,
            context.selected_book_ids if book_ids is None else book_ids,
            history=context.history,
            section_filter=section_filter,
        )
    except Exception:
        elapsed = time.perf_counter() - started
        context.timings["retrieval_seconds"] += elapsed
        retrieval_event.update(
            status="Failed",
            description="Hybrid retrieval failed.",
            elapsed=f"{elapsed:.2f}s",
        )
        context.activity.append(retrieval_event)
        if context.activity_callback:
            context.activity_callback(retrieval_event)
        raise
    elapsed = time.perf_counter() - started
    context.timings["retrieval_seconds"] += elapsed
    context.candidates = candidates
    retrieval_event = {
        "tool": "Retrieval",
        "status": "Completed",
        "description": (
            f"Found {len(candidates)} candidates; {len(kept)} passed the evidence filter."
        ),
        "elapsed": f"{elapsed:.2f}s",
    }
    context.activity.append(retrieval_event)
    if context.activity_callback:
        context.activity_callback(retrieval_event)
    log_info(
        "Agent retrieval completed | "
        f"candidates={len(candidates)} | kept={len(kept)} | time={elapsed:.2f}s"
    )
    return kept


def _format_sources(sources: list[Source]) -> str:
    if not sources:
        return "No sufficiently relevant textbook passages were found."
    return "\n\n---\n\n".join(
        f"[{source.id}] {source.book_title} | {source.pages}"
        f"{f' | Section: {source.section}' if source.section else ''}\n"
        f"{source.text}"
        for source in sources
    )


def _selected_book_ids(context: ToolContext, titles: list[str] | None) -> list[str]:
    if not titles:
        return list(context.selected_book_ids)

    wanted = {title.casefold().strip() for title in titles}
    matching = [
        book_id
        for book_id in context.selected_book_ids
        if context.catalog.get(book_id, {}).get("title", "").casefold().strip() in wanted
    ]
    if not matching:
        raise ValueError("The requested book title is not among the selected books.")
    return matching


def _source_map(sources: list[Source]) -> dict[str, Source]:
    return {source.id: source for source in sources}


def _validated_ids(value: object, sources: list[Source]) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    valid = _source_map(sources)
    if any(item not in valid for item in value):
        return None
    return list(dict.fromkeys(value))


def _references(source_ids: list[str], sources: list[Source]) -> str:
    by_id = _source_map(sources)
    return "; ".join(
        f"[{source_id}] {by_id[source_id].book_title}, {by_id[source_id].pages}"
        for source_id in source_ids
    )


def _rewrite_query(context: ToolContext, question: str) -> str:
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    history = "\n".join(
        f"{message['role'].title()}: {message['content']}"
        for message in context.history
    )
    prompt = build_query_rewrite_prompt(history, question)
    context.llm_calls += 1
    started = time.perf_counter()
    response = ChatGroq(
        model=config.GROQ_MODEL,
        api_key=config.GROQ_API_KEY,
        temperature=0,
    ).invoke(prompt)
    elapsed = time.perf_counter() - started
    context.timings["rewrite_seconds"] += elapsed
    rewritten = str(response.content).strip().strip('"')
    if not rewritten:
        raise ValueError("The query rewriter returned an empty query.")
    return rewritten


def _verification(context: ToolContext, claim: str) -> str:
    context.sources = _retrieve(context, claim)
    if not context.sources:
        context.final_text = (
            "**Unsupported.** No sufficiently relevant evidence was found "
            "in the selected textbooks."
        )
        context.final_sources = []
        return context.final_text

    started = time.perf_counter()
    context.llm_calls += 1
    result = generate_structured_answer(
        claim,
        context.sources,
        SOURCE_VERIFICATION_INSTRUCTIONS,
        history=context.history,
        max_tokens=700,
    )
    context.timings["llm_seconds"] += time.perf_counter() - started

    allowed_statuses = {"Supported", "Partially supported", "Unsupported"}
    if not result or result.get("status") not in allowed_statuses:
        context.final_text = "I couldn't verify the claim from the retrieved passages."
        context.final_sources = []
        context.refused = True
        return context.final_text

    citations = _validated_ids(result.get("citations"), context.sources)
    if citations is None:
        context.final_text = "I couldn't verify the claim because the response had invalid citations."
        context.final_sources = []
        context.refused = True
        return context.final_text
    if result["status"] != "Unsupported" and not citations:
        context.final_text = "I couldn't verify the claim because no supporting citations were returned."
        context.final_sources = []
        context.refused = True
        return context.final_text

    context.final_sources = [source for source in context.sources if source.id in citations]
    refs = _references(citations, context.sources) if citations else "No supporting passages."
    explanation = str(result.get("explanation", "")).strip()
    context.final_text = (
        f"**{result['status']}**\n\n{explanation}\n\n**Evidence:** {refs}"
    )
    return context.final_text


def _summarize(
    context: ToolContext,
    topic: str,
    book_title: str | None,
) -> str:
    try:
        book_ids = _selected_book_ids(context, [book_title] if book_title else None)
    except ValueError as error:
        context.final_text = str(error)
        context.final_sources = []
        context.refused = True
        return context.final_text

    topic = topic.strip()
    if not topic:
        context.final_text = "Specify a textbook topic to summarize."
        context.final_sources = []
        context.refused = True
        return context.final_text
    context.sources = _retrieve(
        context,
        f"Summarize the textbook topic {topic}",
        book_ids=book_ids,
    )
    if not context.sources:
        context.final_text = REFUSAL
        context.final_sources = []
        context.refused = True
        return context.final_text

    started = time.perf_counter()
    context.llm_calls += 1
    result: AnswerResult = generate_answer(
        topic_summary_question(topic),
        context.sources,
        history=context.history,
    )
    context.timings["llm_seconds"] += time.perf_counter() - started
    context.final_text = result.answer
    context.final_sources = result.sources
    context.refused = result.refused
    return result.answer


def _generate_quiz(
    context: ToolContext,
    topic: str,
    difficulty: Literal["Easy", "Medium", "Hard"],
    question_count: int,
    question_type: Literal["multiple_choice", "short_answer", "mixed"],
) -> str:
    if question_count < 1 or question_count > 10:
        context.final_text = "Choose a quiz question count between 1 and 10."
        context.final_sources = []
        context.refused = True
        return context.final_text

    context.sources = _retrieve(context, topic)
    if not context.sources:
        context.final_text = REFUSAL
        context.final_sources = []
        context.refused = True
        return context.final_text

    started = time.perf_counter()
    context.llm_calls += 1
    result = generate_structured_answer(
        quiz_question(difficulty, question_type, question_count, topic),
        context.sources,
        quiz_instructions(question_count),
        history=context.history,
        max_tokens=1800,
    )
    context.timings["llm_seconds"] += time.perf_counter() - started

    questions = result.get("questions") if result else None
    if not isinstance(questions, list) or len(questions) != question_count:
        context.final_text = "I couldn't create a quiz grounded in the retrieved passages."
        context.final_sources = []
        context.refused = True
        return context.final_text

    used_ids: list[str] = []
    rendered = []
    expected_type = {
        "multiple_choice": {"multiple_choice"},
        "short_answer": {"short_answer"},
        "mixed": {"multiple_choice", "short_answer"},
    }[question_type]
    for index, item in enumerate(questions, 1):
        if not isinstance(item, dict) or item.get("type") not in expected_type:
            context.refused = True
            context.final_text = "I couldn't validate the generated quiz format."
            context.final_sources = []
            return context.final_text
        citations = _validated_ids(item.get("citations"), context.sources)
        if not citations or not item.get("question") or not item.get("answer"):
            context.refused = True
            context.final_text = "I couldn't validate the generated quiz citations."
            context.final_sources = []
            return context.final_text

        used_ids.extend(citations)
        lines = [f"**{index}. {item['question']}**"]
        choices = item.get("choices")
        if item["type"] == "multiple_choice":
            if (
                not isinstance(choices, list)
                or len(choices) < 2
                or str(item["answer"]).strip() not in [str(choice).strip() for choice in choices]
            ):
                context.refused = True
                context.final_text = "I couldn't validate the generated multiple-choice answers."
                context.final_sources = []
                return context.final_text
            lines.extend(f"- {choice}" for choice in choices)
        lines.extend(
            [
                f"**Answer:** {item['answer']}",
                f"**Explanation:** {item.get('explanation', '')}",
                f"**Sources:** {_references(citations, context.sources)}",
            ]
        )
        rendered.append("\n\n".join(lines))

    context.final_sources = [
        source for source in context.sources if source.id in set(used_ids)
    ]
    context.final_text = "\n\n".join(rendered)
    return context.final_text


def build_tools(context: ToolContext) -> dict[str, BaseTool]:
    """Create only tools allowed for this request; each callable checks again."""
    tools: dict[str, BaseTool] = {}

    def register(name: str, func: Callable, args_schema=None) -> None:
        require_tool_permission(name, context.enabled_tools)
        tools[name] = StructuredTool.from_function(
            func=func,
            name=name,
            description=TOOL_INFO[name][1],
            args_schema=args_schema,
        )

    if "textbook_search" in context.enabled_tools:
        def textbook_search(query: str) -> str:
            search_query = query or context.rewritten_query

            def search() -> str:
                context.sources = _retrieve(context, search_query)
                return _format_sources(context.sources)

            return _run_tool(
                context,
                "textbook_search",
                "Searching selected books with hybrid retrieval.",
                search,
            )

        register("textbook_search", textbook_search)

    if "multi_book_search" in context.enabled_tools:
        def multi_book_search(
            query: str,
            book_titles: list[str] | None = None,
        ) -> str:
            def search() -> str:
                try:
                    book_ids = _selected_book_ids(context, book_titles)
                except ValueError as error:
                    context.final_text = str(error)
                    context.refused = True
                    return context.final_text
                if len(book_ids) < 2:
                    context.final_text = (
                        "Multi-Book Search requires at least two selected books."
                    )
                    context.refused = True
                    return context.final_text
                context.sources = _retrieve(context, query, book_ids=book_ids)
                grouped: dict[str, list[Source]] = {}
                for source in context.sources:
                    grouped.setdefault(source.book_title, []).append(source)
                return "\n\n".join(
                    f"## {title}\n{_format_sources(sources)}"
                    for title, sources in grouped.items()
                ) or _format_sources([])

            return _run_tool(
                context,
                "multi_book_search",
                "Searching selected books together for comparable evidence.",
                search,
            )

        register("multi_book_search", multi_book_search)

    if "query_rewriter" in context.enabled_tools:
        def query_rewriter(question: str) -> str:
            def rewrite() -> str:
                context.rewritten_query = _rewrite_query(context, question)
                return context.rewritten_query

            return _run_tool(
                context,
                "query_rewriter",
                "Rewriting a follow-up question using recent chat context.",
                rewrite,
            )

        register("query_rewriter", query_rewriter)

    if "source_verification" in context.enabled_tools:
        def source_verification(claim: str) -> str:
            return _run_tool(
                context,
                "source_verification",
                "Checking a claim against passages retrieved for this request.",
                lambda: _verification(context, claim),
            )

        register("source_verification", source_verification)

    if "topic_summary" in context.enabled_tools:
        def topic_summary(
            topic: str,
            book_title: str | None = None,
        ) -> str:
            return _run_tool(
                context,
                "topic_summary",
                "Retrieving passages and summarizing the requested textbook topic.",
                lambda: _summarize(context, topic, book_title),
            )

        register("topic_summary", topic_summary)

    if "quiz_generator" in context.enabled_tools:
        def quiz_generator(
            topic: str,
            difficulty: Literal["Easy", "Medium", "Hard"] = "Medium",
            question_count: int = 5,
            question_type: Literal[
                "multiple_choice", "short_answer", "mixed"
            ] = "multiple_choice",
        ) -> str:
            return _run_tool(
                context,
                "quiz_generator",
                "Generating and validating a textbook-grounded quiz.",
                lambda: _generate_quiz(
                    context,
                    topic,
                    difficulty,
                    question_count,
                    question_type,
                ),
            )

        register("quiz_generator", quiz_generator)

    return tools
