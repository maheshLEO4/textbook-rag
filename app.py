import hashlib
import time
from dataclasses import asdict
from pathlib import Path

import fitz  # PyMuPDF (already installed)
import streamlit as st
from langsmith import traceable

from rag import config, ingest, retrieval
from rag.conversation import recent_history, rewrite_question
from rag.answer import generate_answer
from rag.observability import log_info, log_error


st.set_page_config(page_title="Textbook Assistant", page_icon="📚", layout="wide")

CHAT_HEIGHT = 660      # px, scrollable chat area
VIEWER_HEIGHT = 560    # px, scrollable PDF page area
ZOOM_LEVELS = {"Fit": 110, "Large": 150, "Extra large": 200}


@st.cache_resource(show_spinner="Loading embedding model...")
def preload_embedding_model():
    return retrieval.get_embedder()


preload_embedding_model()


# ------------------------------------------------------------------ styling
st.markdown(
    """
    <style>
    :root {
        /* space used by top bar, app header and the chat input; tweak if clipped */
        --chrome-h: 18rem;
        /* extra space used by the viewer's own controls */
        --viewer-controls-h: 7.5rem;
    }

    /* tighter page, wider content */
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.5rem;
        padding-bottom: 0.5rem;
        max-width: 1600px;
    }

    /* single-line app header */
    .app-head {
        display: flex;
        align-items: baseline;
        gap: 0.9rem;
        margin: 0 0 0.6rem 0;
    }
    .app-title { font-size: 2.2rem; font-weight: 700; line-height: 1.15; }
    .app-sub { font-size: 0.85rem; opacity: 0.65; }

    /* desktop: panes are sized to the window so the page has nothing to scroll;
       chat and viewer scroll inside their own panes */
    @media (min-width: 800px) {
        /* the key class sits either on the scrolling element itself or on its child,
           depending on the Streamlit version, so size both */
        .st-key-chat_box,
        [data-testid="stVerticalBlockBorderWrapper"]:has(> .st-key-chat_box),
        [data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-chat_box) {
            height: calc(100vh - var(--chrome-h)) !important;
            max-height: calc(100vh - var(--chrome-h)) !important;
            overflow-y: auto !important;
        }
        .st-key-viewer_box,
        [data-testid="stVerticalBlockBorderWrapper"]:has(> .st-key-viewer_box),
        [data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-viewer_box) {
            height: calc(100vh - var(--chrome-h) - var(--viewer-controls-h)) !important;
            max-height: calc(100vh - var(--chrome-h) - var(--viewer-controls-h)) !important;
            min-height: 240px;
            overflow-y: auto !important;
        }
    }

    /* source expanders: quieter, smaller */
    [data-testid="stExpander"] {
        border-radius: 8px;
    }
    [data-testid="stExpander"] summary p {
        font-size: 0.88rem;
    }

    /* page viewer image keeps its crisp edges */
    [data-testid="stImage"] img {
        border-radius: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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
        standalone_question = rewrite_question(question, history)
        kept, candidates = retrieval.retrieve(standalone_question, selected)
        result = generate_answer(standalone_question, kept)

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


# ------------------------------------------------------------------ session state
st.session_state.setdefault("history", [])
st.session_state.setdefault("viewer", None)
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("flash", [])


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


def close_viewer():
    st.session_state.viewer = None


def change_page(delta: int):
    v = st.session_state.viewer
    if v:
        v["page"] = max(1, min(v["total"], v["page"] + delta))


def goto_page(key: str):
    v = st.session_state.viewer
    if v:
        v["page"] = max(1, min(v["total"], int(st.session_state[key])))


@st.cache_data(show_spinner=False, max_entries=64)
def render_page(path: str, page: int, dpi: int) -> bytes:
    with fitz.open(path) as doc:
        return doc[page - 1].get_pixmap(dpi=dpi).tobytes("png")


@st.cache_data(show_spinner=False)
def page_count(path: str) -> int:
    with fitz.open(path) as doc:
        return doc.page_count


def render_viewer():
    v = st.session_state.get("viewer")
    if not v:
        st.subheader("Textbook page")
        st.info("Select **Open page** under a source to read the original page here.")
        return

    path = config.BOOKS_DIR / f"{v['book_id']}.pdf"
    if not path.exists():
        st.session_state.viewer = None
        st.info("That book is no longer available.")
        return

    v["total"] = page_count(str(path))
    v["page"] = max(1, min(v["total"], v["page"]))

    head_l, head_r = st.columns([5, 1], vertical_alignment="center")
    head_l.markdown(f"**{v['title']}**")
    head_r.button("✕", key="pv_close", on_click=close_viewer, help="Close viewer")

    c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1.6])
    c1.button("◀ Prev", key="pv_prev", on_click=change_page, args=(-1,),
              disabled=v["page"] <= 1, use_container_width=True)
    c2.button("Next ▶", key="pv_next", on_click=change_page, args=(1,),
              disabled=v["page"] >= v["total"], use_container_width=True)
    goto_key = f"goto_{v['book_id']}_{v['page']}"
    c3.number_input("Go to page", 1, v["total"], value=v["page"], key=goto_key,
                    on_change=goto_page, args=(goto_key,), label_visibility="collapsed")
    zoom = c4.selectbox("Zoom", list(ZOOM_LEVELS), index=1, key="pv_zoom",
                        label_visibility="collapsed")
    st.caption(f"Page {v['page']} of {v['total']} (PDF page number)")

    try:
        png = render_page(str(path), v["page"], ZOOM_LEVELS[zoom])
    except Exception:
        log_error("Page render failed")
        st.error("Couldn't render this page. Try another page or re-upload the book.")
        return

    with st.container(height=VIEWER_HEIGHT, border=True, key="viewer_box"):
        st.image(png, use_container_width=True)


# ------------------------------------------------------------------ chat helpers
def render_sources(sources: list[dict], msg_idx: int):
    st.caption(f"{len(sources)} source{'s' if len(sources) != 1 else ''}")
    for s in sources:
        with st.expander(f"{s['id']} · {s['book_title']} · PDF {pages_label(s)}"):
            if s.get("section"):
                st.caption(s["section"])
            st.write(s["text"])
            st.button(f"Open page {s['page_start']}", key=f"open_{msg_idx}_{s['id']}",
                      on_click=open_in_viewer, args=(s,), icon="📄")


def render_debug(lines: list[str]):
    with st.expander("Retrieval details"):
        for line in lines:
            st.text(line)


def render_message_body(m: dict, idx: int):
    if m.get("error"):
        st.error(m["content"])
        return
    st.markdown(m["content"])
    if m.get("sources"):
        render_sources(m["sources"], idx)
    if m.get("debug"):
        render_debug(m["debug"])


def render_message(m: dict, idx: int):
    with st.chat_message(m["role"]):
        render_message_body(m, idx)


# ------------------------------------------------------------------ sidebar
catalog = ingest.load_catalog()
with st.sidebar:
    st.header("Library")

    uploads = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if st.button("Index uploaded PDFs", disabled=not uploads, type="primary",
                 use_container_width=True):
        indexed_any = False
        for f in uploads:
            data = f.getvalue()
            book_id = hashlib.sha1(data).hexdigest()[:12]
            if catalog.get(book_id, {}).get("status") == "indexed":
                st.session_state.flash.append(("info", f"Already indexed: {f.name}"))
                continue
            path = config.BOOKS_DIR / f"{book_id}.pdf"
            path.write_bytes(data)
            title = Path(f.name).stem.replace("_", " ")
            bar = st.progress(0.0, text=f"Indexing {f.name}")
            try:
                info = ingest.index_pdf(
                    path, book_id, title,
                    lambda p, m: bar.progress(min(p, 1.0), text=m),
                )
                catalog[book_id] = {"title": title, "file": path.name, "status": "indexed", **info}
                ingest.save_catalog(catalog)
                st.session_state.flash.append(
                    ("success", f"Indexed {title}: {info['chunks']} chunks, {info['sections']} sections")
                )
                if info.get("empty_pages"):
                    st.session_state.flash.append(
                        ("warning", f"{title}: {info['empty_pages']} page(s) had no selectable text and were skipped.")
                    )
                indexed_any = True
            except Exception as e:
                log_error(f"Streamlit PDF indexing failed: {f.name}")
                st.session_state.flash.append(("error", f"{f.name}: {e}"))
            bar.empty()
        # reset the uploader so the same files aren't re-submitted, then show results
        st.session_state.uploader_key += 1
        st.rerun()

    # messages from the last indexing run (survive the rerun)
    for kind, msg in st.session_state.flash:
        getattr(st, kind)(msg)
    st.session_state.flash = []

    indexed = {k: v for k, v in catalog.items() if v.get("status") == "indexed"}
    selected = st.multiselect(
        "Search in", list(indexed), default=list(indexed),
        format_func=lambda k: indexed[k]["title"],
        placeholder="Choose books to search",
    )

    if indexed:
        with st.expander("Manage books"):
            for k, v in indexed.items():
                with st.popover(f"🗑️ {v['title']}", use_container_width=True):
                    st.warning(
                        f"Delete **{v['title']}**, its PDF, and its search index? "
                        "This cannot be undone."
                    )
                    if st.button(
                        "Delete permanently",
                        key=f"del_{k}",
                        type="primary",
                        icon="🗑️",
                        use_container_width=True,
                    ):
                        ingest.delete_book(k)
                        log_info(f"Book deleted | book_id={k}")
                        if (st.session_state.get("viewer") or {}).get("book_id") == k:
                            st.session_state.viewer = None
                        st.rerun()

    st.divider()
    if st.button("Clear conversation", disabled=not st.session_state.history,
                 use_container_width=True):
        st.session_state.history = []
        st.rerun()
    show_debug = st.checkbox("Show retrieval details")


# ------------------------------------------------------------------ main layout
if selected:
    sub = f"Searching {len(selected)} of {len(indexed)} book{'s' if len(indexed) != 1 else ''}"
else:
    sub = "No books selected"
st.markdown(
    f'<div class="app-head"><span class="app-title">📚 Textbook Assistant</span>'
    f'<span class="app-sub">{sub}</span></div>',
    unsafe_allow_html=True,
)

# chat input is pinned to the bottom; example/pending input can also come from state
question = st.chat_input("Ask a question about your textbooks", disabled=not selected)

left, right = st.columns([55, 45], gap="large")

with left:
    box = st.container(height=CHAT_HEIGHT, border=False, key="chat_box")

with box:
    for i, m in enumerate(st.session_state.history):
        render_message(m, i)

    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching textbooks…"):
                    # exclude the question just added, and any earlier error messages
                    prior = [m for m in st.session_state.history[:-1] if not m.get("error")]
                    history = recent_history(prior)
                    kept, candidates, result = process_question(question, selected, history)

                srcs = [asdict(s) for s in result.sources]
                debug_lines = [
                    f"dist {c.distance:.3f} · {c.via} · {'kept' if c.id else 'rejected'} · "
                    f"{c.book_title} {c.pages} · {c.section}"
                    for c in candidates
                ]
                if show_debug and not debug_lines:
                    debug_lines = [
                        "No retrieval candidates found for the selected book. "
                        "Check whether its PDF is indexed and contains searchable text."
                    ]
                st.session_state.history.append({
                    "role": "assistant",
                    "content": result.answer,
                    "sources": srcs,
                    "debug": debug_lines if show_debug else [],
                })
                msg_idx = len(st.session_state.history) - 1
                render_message_body(st.session_state.history[msg_idx], msg_idx)

                if srcs:
                    open_in_viewer(srcs[0])  # show the top cited page automatically
            except Exception as e:
                log_error("Streamlit question handling failed")
                st.session_state.history.append({
                    "role": "assistant",
                    "error": True,
                    "content": "Something went wrong while answering. Try again, or rephrase the question.",
                })
                st.error(st.session_state.history[-1]["content"])
                with st.expander("Error details"):
                    st.exception(e)

with right:
    render_viewer()
