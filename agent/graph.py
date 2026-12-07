from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq

from rag import config
from rag.answer import REFUSAL, AnswerResult, generate_answer
from rag.observability import log_info, log_error

from .permissions import TOOL_INFO, TOOL_NAMES, execute_enabled_tool
from .state import AgentState
from .tools import (
    MAX_TOOL_CALLS,
    ToolContext,
    build_tools,
)
from rag.retrieval import Source
from rag.prompts import build_agent_system_prompt


@dataclass
class AgentResult:
    answer: str
    sources: list[Source]
    refused: bool
    activity: list[dict[str, str]] = field(default_factory=list)
    candidates: list[Source] = field(default_factory=list)
    llm_calls: int = 0
    retrieval_calls: int = 0
    tool_calls: int = 0
    timings: dict[str, float] = field(default_factory=dict)


def _is_general_chat(question: str) -> bool:
    text = re.sub(r"[,.!?]+", "", question.casefold()).strip()
    text = re.sub(r"^(?:hi|hello|hey)\s+", "", text)
    return bool(
        re.fullmatch(
            r"(?:hi|hello|hey|hiya|howdy)(?:\s+there)?|"
            r"good morning|good afternoon|good evening|"
            r"what can you do|what are your capabilities|"
            r"how can you help(?: me)?|what can you help me with|"
            r"who are you|what is this app|how are you|"
            r"thanks|thank you|bye|goodbye|see you",
            text,
        )
    )


def _intent(question: str, history: list[dict[str, str]]) -> str:
    if _is_general_chat(question):
        return "chat"

    text = question.casefold()
    if re.search(r"\b(quiz|mcq|multiple[- ]choice|short[- ]answer questions?)\b", text):
        return "quiz_generator"
    if re.search(
        r"\b(verify|check whether|check if|does .* support|is .* supported|"
        r"validate the claim)\b",
        text,
    ):
        return "source_verification"
    if re.search(
        r"\b(summarize|summarise|summary(?:\s+(?:of|on|about|for|in)\b)?|"
        r"chapter overview)\b",
        text,
    ):
        return "topic_summary"
    if re.search(r"\b(compare|comparison|contrast|difference between)\b", text):
        return "multi_book_search"
    if history and re.search(
        r"\b(it|its|they|them|that|those|this|these|former|latter|"
        r"previous|second point|first point)\b",
        text,
    ):
        return "follow_up"
    return "textbook_search"


def _blocked_result(tool_name: str | None, all_disabled: bool = False) -> AgentResult:
    if all_disabled:
        message = (
            "All Agent Tools are disabled. Enable Textbook Search or another "
            "task-specific tool in the sidebar to continue."
        )
        activity = [
            {
                "tool": "Agent Tools",
                "status": "Disabled",
                "description": "No enabled tool is permitted for this request.",
            }
        ]
    else:
        label = TOOL_INFO[tool_name][0] if tool_name else "A required tool"
        message = (
            f"{label} is disabled. Enable it in the Agent Tools sidebar to perform "
            "this operation; no substitute tool was run."
        )
        activity = [
            {
                "tool": label,
                "status": "Disabled",
                "description": "The requested operation was not executed.",
            }
        ]
    return AgentResult(message, [], True, activity)


def _emit_agent(
    context: ToolContext,
    status: str,
    description: str,
    elapsed: float | None = None,
) -> None:
    event = {
        "tool": "Agent",
        "status": status,
        "description": description,
    }
    if elapsed is not None:
        event["elapsed"] = f"{elapsed:.2f}s"
    context.activity.append(event)
    if context.activity_callback:
        context.activity_callback(event)


def _result(
    context: ToolContext,
    answer: str,
    sources: list,
    refused: bool,
    total_seconds: float,
) -> AgentResult:
    timings = dict(context.timings)
    timings["total_seconds"] = total_seconds
    log_info(
        "Agent request completed | "
        f"llm_calls={context.llm_calls} | "
        f"retrieval_calls={context.retrieval_calls} | "
        f"total={total_seconds:.2f}s"
    )
    return AgentResult(
        answer=answer,
        sources=sources,
        refused=refused,
        activity=context.activity,
        candidates=context.candidates,
        llm_calls=context.llm_calls,
        retrieval_calls=context.retrieval_calls,
        tool_calls=context.tool_calls,
        timings=timings,
    )


def run_agent(
    question: str,
    selected_book_ids: list[str],
    catalog: dict,
    history: list[dict[str, str]],
    enabled_tools: set[str] | frozenset[str],
    activity_callback: Callable[[dict[str, str]], None] | None = None,
) -> AgentResult:
    """Run one bounded textbook workflow under the current session allowlist."""
    enabled = frozenset(enabled_tools)
    unknown = enabled.difference(TOOL_NAMES)
    if unknown:
        raise ValueError(f"Unknown agent tools requested: {sorted(unknown)}")
    intent = _intent(question, history)
    required = (
        "textbook_search"
        if intent in {"textbook_search", "follow_up"}
        else intent
        if intent in TOOL_NAMES
        else None
    )
    if required and required not in enabled:
        return _blocked_result(required)
    if not enabled and intent != "chat":
        return _blocked_result(None, all_disabled=True)

    context = ToolContext(
        enabled_tools=enabled,
        selected_book_ids=selected_book_ids,
        catalog=catalog,
        history=history,
        activity_callback=activity_callback,
    )
    tools = build_tools(context)
    started = time.perf_counter()
    _emit_agent(context, "Running", "Deciding whether a tool is needed.")

    if intent == "chat":
        selector_names = []
    elif intent in {
        "multi_book_search",
        "source_verification",
        "topic_summary",
        "quiz_generator",
    }:
        selector_names = [intent]
    else:
        selector_names = [
            name
            for name in tools
            if name != "query_rewriter" or intent == "follow_up"
        ]
    selector_tools = [tools[name] for name in selector_names if name in tools]

    def select_tool_node(state: AgentState) -> dict:
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

        enabled_names = [tool.name for tool in selector_tools]
        prompt = build_agent_system_prompt(
            intent,
            enabled_names,
            len(selected_book_ids),
        )

        model = ChatGroq(
            model=config.GROQ_MODEL,
            api_key=config.GROQ_API_KEY,
            temperature=0,
        )
        if selector_tools:
            model = model.bind_tools(selector_tools, tool_choice="auto")

        messages = [SystemMessage(content=prompt)]
        if intent != "chat":
            for item in history[-12:]:
                content = item.get("content", "")
                if not isinstance(content, str) or not content:
                    continue
                if item.get("role") == "user":
                    messages.append(HumanMessage(content=content))
                elif item.get("role") == "assistant":
                    messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=state.get("question", question)))

        context.llm_calls += 1
        call_started = time.perf_counter()
        response: AIMessage = model.invoke(messages)
        context.timings["llm_seconds"] += time.perf_counter() - call_started

        calls = response.tool_calls
        if calls:
            if len(calls) != 1:
                raise RuntimeError("Agent must select at most one tool.")
            selected_tool = calls[0]["name"]
            allowed_names = {tool.name for tool in selector_tools}
            if selected_tool not in allowed_names:
                raise PermissionError("The agent selected a tool outside its allowlist.")
            if not selected_book_ids:
                context.final_text = (
                    "Index and select at least one textbook before I can use a "
                    "study tool."
                )
                context.refused = True
                _emit_agent(context, "Blocked", "No textbook is selected.")
                return {"answer": context.final_text, "route": "answer"}
            return {"messages": [response], "selected_tool": selected_tool}

        content = response.content
        if isinstance(content, str):
            answer = content.strip()
        else:
            answer = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
            ).strip()
        if not answer:
            raise RuntimeError("The assistant returned an empty response.")
        context.final_text = answer
        _emit_agent(
            context,
            "Completed",
            "Responded conversationally without using tools.",
            context.timings["llm_seconds"],
        )
        return {"answer": answer, "route": "answer"}

    def rewritten_search_node(state: AgentState) -> dict:
        if "textbook_search" not in enabled:
            raise PermissionError(
                "Textbook Search must be enabled to search the rewritten query."
            )
        query = context.rewritten_query or state.get("question", question)
        if query:
            execute_enabled_tool(
                "textbook_search",
                {"query": query},
                tools,
                enabled,
            )
        return {}

    def answer_node(state: AgentState) -> dict:
        if context.final_text:
            return {"answer": context.final_text}
        if not context.sources:
            context.final_text = REFUSAL
            context.refused = True
            return {"answer": context.final_text}

        _emit_agent(context, "Running", "Generating an answer from current sources.")
        call_started = time.perf_counter()
        context.llm_calls += 1
        result: AnswerResult = generate_answer(
            state.get("question", question),
            context.sources,
            history=history,
        )
        elapsed = time.perf_counter() - call_started
        context.timings["llm_seconds"] += elapsed
        context.final_text = result.answer
        context.final_sources = result.sources
        context.refused = result.refused
        _emit_agent(context, "Completed", "Answer generation and citation validation completed.", elapsed)
        return {"answer": result.answer}

    def post_tool_node(state: AgentState) -> dict:
        selected_tool = state.get("selected_tool", context.last_tool)
        if (
            selected_tool == "textbook_search"
            and not context.sources
            and history
            and "query_rewriter" in enabled
            and context.tool_calls < MAX_TOOL_CALLS
        ):
            execute_enabled_tool(
                "query_rewriter",
                {"question": question},
                tools,
                enabled,
            )
        return {
            "route": "rewrite_search"
            if selected_tool == "query_rewriter" or context.rewritten_query
            else "answer"
        }

    builder = StateGraph(AgentState)
    builder.add_node("select_tool", select_tool_node)
    builder.add_node("rewrite_search", rewritten_search_node)
    builder.add_node("post_tool", post_tool_node)
    builder.add_node("answer", answer_node)
    builder.add_edge(START, "select_tool")
    if selector_tools:
        builder.add_node("tools", ToolNode(selector_tools, handle_tool_errors=False))
        builder.add_conditional_edges(
            "select_tool",
            lambda state: "tools" if state.get("selected_tool") else "answer",
            {"tools": "tools", "answer": "answer"},
        )
        builder.add_edge("tools", "post_tool")
    else:
        builder.add_edge("select_tool", "answer")
    builder.add_conditional_edges(
        "post_tool",
        lambda state: state["route"],
        {"rewrite_search": "rewrite_search", "answer": "answer"},
    )
    builder.add_edge("rewrite_search", "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()

    try:
        state = graph.invoke(
            {
                "question": question,
                "messages": [HumanMessage(content=question)],
            },
            config={"recursion_limit": 8},
        )
    except Exception:
        _emit_agent(context, "Failed", "The agent workflow failed.")
        log_error("Agent workflow failed")
        raise

    elapsed = time.perf_counter() - started
    _emit_agent(context, "Completed", "Workflow completed.", elapsed)
    return _result(
        context,
        state.get("answer", context.final_text or REFUSAL),
        context.final_sources,
        context.refused,
        elapsed,
    )
