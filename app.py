import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from queue import Empty, Queue
from typing import Callable

import fitz  # PyMuPDF (already installed)
import streamlit as st
from langsmith import traceable

from agent.graph import AgentResult, run_agent
from agent.permissions import TOOL_INFO, TOOL_NAMES
from rag import config, ingest, retrieval
from rag.conversation import recent_history
from rag.observability import log_info, log_error


st.set_page_config(page_title="Textbook Assistant", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def preload_embedding_model():
    return retrieval.get_embedder()


preload_embedding_model()


# ------------------------------------------------------------------ tracing helpers
def _trace_question_inputs(inputs: dict) -> dict:
    """Keep the raw question and book content out of LangSmith trace inputs."""
    question = inputs.get("question", "")
    selected = inputs.get("selected", [])

    return {
        "question_length": len(question),
        "history_message_count": len(inputs.get("history", [])),
        "selected_book_count": len(selected),
        "enabled_tool_names": sorted(inputs.get("enabled_tools", [])),
        # Book IDs are hashes, not titles or document contents.
        "selected_book_ids": selected,
    }


def _trace_question_outputs(output) -> dict:
    """Record workflow metrics without recording answers or textbook passages."""
    return {
        "retrieved_source_count": len(output.candidates),
        "cited_source_count": len(output.sources),
        "refused": output.refused,
        "answer_length": len(output.answer),
        "llm_calls": output.llm_calls,
        "retrieval_calls": output.retrieval_calls,
        "tool_calls": output.tool_calls,
    }


@traceable(
    name="Textbook RAG Question Answering",
    run_type="chain",
    process_inputs=_trace_question_inputs,
    process_outputs=_trace_question_outputs,
)
def process_question(
    question: str,
    selected: list[str],
    history: list[dict[str, str]],
    catalog: dict,
    enabled_tools: set[str],
    activity_callback: Callable[[dict[str, str]], None] | None = None,
) -> AgentResult:
    """Run the user-permitted LangGraph workflow as a sanitized parent trace."""
    return run_agent(
        question,
        selected,
        catalog,
        history,
        enabled_tools,
        activity_callback=activity_callback,
    )


# ------------------------------------------------------------------ viewer helpers
def pages_label(src: dict) -> str:
    a, b = src["page_start"], src["page_end"]
    return f"p. {a}" if a == b else f"pp. {a}–{b}"


def open_in_viewer(src: dict):
    st.session_state.viewer = {
        "book_id": src["book_id"],
        "title": src["book_title"],
        "page": int(src["page_start"]),
        "total": 1,
    }


def change_page(delta: int):
    v = st.session_state.viewer
    v["page"] = max(1, min(v["total"], v["page"] + delta))


def goto_page(key: str):
    st.session_state.viewer["page"] = int(st.session_state[key])


@st.cache_data(show_spinner=False, max_entries=64)
def render_page(path: str, page: int, dpi: int) -> bytes:
    with fitz.open(path) as doc:
        return doc[page - 1].get_pixmap(dpi=dpi).tobytes("png")


@st.cache_data(show_spinner=False)
def page_count(path: str) -> int:
    with fitz.open(path) as doc:
        return doc.page_count


def render_viewer(zoom: int, height: int):
    v = st.session_state.get("viewer")
    if not v:
        st.info("Click “Open page” under a source to see the textbook page here.")
        return
    path = config.BOOKS_DIR / f"{v['book_id']}.pdf"
    if not path.exists():
        st.session_state.viewer = None
        st.info("That book is no longer available.")
        return

    v["total"] = page_count(str(path))
    v["page"] = max(1, min(v["total"], v["page"]))

    st.markdown(f"**{v['title']}**")
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.button("◀ Prev", key="pv_prev", on_click=change_page, args=(-1,),
              disabled=v["page"] <= 1, use_container_width=True)
    c2.button("Next ▶", key="pv_next", on_click=change_page, args=(1,),
              disabled=v["page"] >= v["total"], use_container_width=True)
    goto_key = f"goto_{v['book_id']}_{v['page']}"
    c3.number_input("Go to page", 1, v["total"], value=v["page"], key=goto_key,
                    on_change=goto_page, args=(goto_key,), label_visibility="collapsed")
    st.caption(f"Page {v['page']} of {v['total']} (PDF page)")

    dpi = 150 if zoom <= 100 else 220  # sharper render when zoomed in
    png = render_page(str(path), v["page"], dpi)
    b64 = base64.b64encode(png).decode()
    st.markdown(
        f'<div style="height:{height - 110}px;overflow:auto;border:1px solid #444;'
        f'border-radius:8px;background:#2a2a2a;">'
        f'<img src="data:image/png;base64,{b64}" style="width:{zoom}%;display:block;"></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict], msg_idx: int):
    for s in sources:
        with st.expander(f"{s['id']} · {s['book_title']} · PDF {pages_label(s)}"):
            if s["section"]:
                st.caption(s["section"])
            st.write(s["text"])
            st.button(f"Open page {s['page_start']} →", key=f"open_{msg_idx}_{s['id']}",
                      on_click=open_in_viewer, args=(s,))


def render_agent_activity(container) -> None:
    with container.container():
        st.subheader("Agent Activity")
        metrics = st.session_state.get("agent_metrics", {})
        if metrics:
            st.caption(
                f"LLM calls: {metrics.get('llm_calls', 0)} · "
                f"Retrieval calls: {metrics.get('retrieval_calls', 0)} · "
                f"Tool calls: {metrics.get('tool_calls', 0)} · "
                f"Total: {metrics.get('total_seconds', 0.0):.2f}s"
            )
        events = st.session_state.get("agent_activity", [])
        if not events:
            st.caption("Waiting for a question.")
            return
        for event in events:
            elapsed = f" · {event['elapsed']}" if event.get("elapsed") else ""
            description = event["description"]
            if event["tool"] == "Query Rewriter" and description.startswith(
                "Rewritten query: "
            ):
                st.markdown(f"**{event['status']} — {event['tool']}**{elapsed}")
                st.code(description.removeprefix("Rewritten query: "))
            else:
                st.markdown(
                    f"**{event['status']} — {event['tool']}**{elapsed}  \n"
                    f"{description}"
                )


def render_status_event(status, event: dict[str, str]) -> None:
    elapsed = f" · {event['elapsed']}" if event.get("elapsed") else ""
    description = event["description"]
    if event["tool"] == "Query Rewriter" and description.startswith(
        "Rewritten query: "
    ):
        status.write(f"**{event['status']} — {event['tool']}**{elapsed}")
        status.code(description.removeprefix("Rewritten query: "))
    else:
        status.write(
            f"**{event['status']} — {event['tool']}**{elapsed}  \n"
            f"{description}"
        )


# ------------------------------------------------------------------ sidebar
catalog = ingest.load_catalog()
for tool_name in TOOL_NAMES:
    st.session_state.setdefault(f"agent_tool_{tool_name}", True)
st.session_state.setdefault("agent_activity", [])
st.session_state.setdefault("agent_metrics", {})

with st.sidebar:
    st.header("Books")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Index uploaded PDFs", disabled=not uploads):
        for f in uploads:
            data = f.getvalue()
            book_id = hashlib.sha1(data).hexdigest()[:12]
            if catalog.get(book_id, {}).get("status") == "indexed":
                st.info(f"Already indexed: {f.name}")
                continue
            path = config.BOOKS_DIR / f"{book_id}.pdf"
            path.write_bytes(data)
            title = Path(f.name).stem.replace("_", " ")
            bar = st.progress(0.0, text=f"Indexing {f.name}")
            try:
                info = ingest.index_pdf(path, book_id, title, lambda p, m: bar.progress(min(p, 1.0), text=m))
                catalog[book_id] = {"title": title, "file": path.name, "status": "indexed", **info}
                ingest.save_catalog(catalog)
                st.success(f"Indexed {title}: {info['chunks']} chunks, {info['sections']} sections")
                if info.get("empty_pages"):
                    st.warning(f"{info['empty_pages']} page(s) had no selectable text and were skipped.")
            except Exception as e:
                log_error(f"Streamlit PDF indexing failed: {f.name}")
                st.error(f"{f.name}: {e}")
            bar.empty()

    indexed = {k: v for k, v in catalog.items() if v.get("status") == "indexed"}
    selected = st.multiselect(
        "Search in", list(indexed), default=list(indexed), format_func=lambda k: indexed[k]["title"]
    )
    with st.expander("Manage books"):
        for k, v in indexed.items():
            if st.button(f"Delete: {v['title']}", key=f"del_{k}"):
                ingest.delete_book(k)
                log_info(f"Book deleted | book_id={k}")
                if (st.session_state.get("viewer") or {}).get("book_id") == k:
                    st.session_state.viewer = None
                st.rerun()
    show_debug = st.checkbox("Show retrieval details")

    st.header("Agent Tools")
    enable_col, disable_col = st.columns(2)
    if enable_col.button("Enable All", use_container_width=True):
        for tool_name in TOOL_NAMES:
            st.session_state[f"agent_tool_{tool_name}"] = True
        st.rerun()
    if disable_col.button("Disable All", use_container_width=True):
        for tool_name in TOOL_NAMES:
            st.session_state[f"agent_tool_{tool_name}"] = False
        st.rerun()

    enabled_tools = set()
    for tool_name, (label, description) in TOOL_INFO.items():
        key = f"agent_tool_{tool_name}"
        is_enabled = st.checkbox(label, key=key)
        st.caption(
            f"{description} Status: {'Enabled' if is_enabled else 'Disabled'}"
        )
        if is_enabled:
            enabled_tools.add(tool_name)
    st.caption(f"{len(enabled_tools)} of {len(TOOL_NAMES)} tools enabled")
    activity_placeholder = st.sidebar.empty()
    render_agent_activity(activity_placeholder)

    st.header("PDF viewer")
    viewer_pct = st.slider("Viewer width (%)", 30, 75, 45, 5)
    zoom = st.slider("Zoom (%)", 50, 300, 100, 10)
    height = st.slider("Height (px)", 400, 1100, 750, 50)


# ------------------------------------------------------------------ main layout
st.title("📚 Textbook Assistant")
st.caption(
    "Chat naturally. I’ll search your selected textbooks when a question needs "
    "textbook evidence."
)
if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask a question or chat with your textbook assistant")
left, right = st.columns([100 - viewer_pct, viewer_pct], gap="medium")
with left:
    box = st.container(height=max(300, height - 70), border=False)

with box:
    for i, m in enumerate(st.session_state.history):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"], i)

    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                st.session_state.agent_activity = []
                st.session_state.agent_metrics = {}
                render_agent_activity(activity_placeholder)
                with st.status("Agent is working…", expanded=True) as status:
                    history = recent_history(st.session_state.history[:-1])
                    activity_queue: Queue[dict[str, str]] = Queue()
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        future = executor.submit(
                            process_question,
                            question,
                            selected,
                            history,
                            indexed,
                            enabled_tools,
                            activity_callback=activity_queue.put,
                        )
                        while not future.done():
                            try:
                                event = activity_queue.get(timeout=0.1)
                            except Empty:
                                continue
                            st.session_state.agent_activity.append(event)
                            render_status_event(status, event)
                            render_agent_activity(activity_placeholder)
                        while True:
                            try:
                                event = activity_queue.get_nowait()
                            except Empty:
                                break
                            st.session_state.agent_activity.append(event)
                            render_status_event(status, event)
                            render_agent_activity(activity_placeholder)
                        result = future.result()
                    st.session_state.agent_metrics = {
                        "llm_calls": result.llm_calls,
                        "retrieval_calls": result.retrieval_calls,
                        "tool_calls": result.tool_calls,
                        "total_seconds": result.timings.get(
                            "total_seconds", 0.0
                        ),
                    }
                    st.session_state.agent_activity = list(result.activity)
                    render_agent_activity(activity_placeholder)
                    status.update(
                        label=(
                            "Agent completed"
                            if not result.refused
                            else "Request completed without an answer"
                        ),
                        state="complete",
                    )

                st.markdown(result.answer)
                srcs = [asdict(s) for s in result.sources]
                st.session_state.history.append(
                    {"role": "assistant", "content": result.answer, "sources": srcs}
                )
                render_sources(srcs, len(st.session_state.history) - 1)
                if srcs:
                    open_in_viewer(srcs[0])  # show the top cited page automatically
                if show_debug:
                    with st.expander("Retrieval details"):
                        for c in result.candidates:
                            ok = "kept" if c.id else "rejected"
                            st.write(f"dist {c.distance:.3f} · {c.via} · {ok} · "
                                     f"{c.book_title} {c.pages} · {c.section}")
            except Exception as e:
                if st.session_state.agent_activity:
                    st.session_state.agent_activity.append(
                        {
                            "tool": "Agent",
                            "status": "Failed",
                            "description": "The workflow raised an error.",
                        }
                    )
                    render_agent_activity(activity_placeholder)
                log_error("Streamlit question handling failed")
                st.exception(e)

with right:
    render_viewer(zoom, height)
