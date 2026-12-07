import base64
import hashlib
import time
from dataclasses import asdict
from pathlib import Path

import fitz  # PyMuPDF (already installed)
import streamlit as st
from langsmith import traceable

from rag import config, ingest, retrieval
from rag.conversation import recent_history
from rag.answer import generate_answer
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
        # Book IDs are hashes, not titles or document contents.
        "selected_book_ids": selected,
    }


def _trace_question_outputs(output) -> dict:
    """Record workflow metrics without recording answers or textbook passages."""
    kept, candidates, result = output

    return {
        "retrieved_source_count": len(candidates),
        "kept_source_count": len(kept),
        "cited_source_count": len(result.sources),
        "refused": result.refused,
        "answer_length": len(result.answer),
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
):
    """Run retrieval and answer generation as one parent LangSmith trace."""
    started = time.perf_counter()
    log_info(
        f"Question workflow started | question_length={len(question)} | "
        f"selected_books={len(selected)}"
    )

    try:
        kept, candidates = retrieval.retrieve(question, selected, history=history)
        result = generate_answer(question, kept, history=history)

        elapsed = round(time.perf_counter() - started, 2)
        log_info(
            "Question workflow completed | "
            f"candidates={len(candidates)} | kept={len(kept)} | "
            f"cited={len(result.sources)} | refused={result.refused} | "
            f"time={elapsed}s"
        )

        return kept, candidates, result

    except Exception:
        log_error("Question workflow failed")
        raise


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


# ------------------------------------------------------------------ sidebar
catalog = ingest.load_catalog()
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

    st.header("PDF viewer")
    viewer_pct = st.slider("Viewer width (%)", 30, 75, 45, 5)
    zoom = st.slider("Zoom (%)", 50, 300, 100, 10)
    height = st.slider("Height (px)", 400, 1100, 750, 50)


# ------------------------------------------------------------------ main layout
st.title("📚 Textbook Assistant")
if "history" not in st.session_state:
    st.session_state.history = []

left, right = st.columns([100 - viewer_pct, viewer_pct], gap="medium")
with left:
    box = st.container(height=max(300, height - 70), border=False)
    question = st.chat_input("Ask a question about your textbooks")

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
            if not selected:
                log_info("Question not processed: no books selected")
                st.warning("Index and select at least one book first.")
            else:
                try:
                    with st.spinner("Searching textbooks…"):
                        history = recent_history(st.session_state.history[:-1])
                        kept, candidates, result = process_question(
                            question,
                            selected,
                            history,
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
                            for c in candidates:
                                ok = "kept" if c.id else "rejected"
                                st.write(f"dist {c.distance:.3f} · {c.via} · {ok} · "
                                         f"{c.book_title} {c.pages} · {c.section}")
                except Exception as e:
                    log_error("Streamlit question handling failed")
                    st.exception(e)

with right:
    render_viewer(zoom, height)
