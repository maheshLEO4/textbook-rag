"""PDF ingestion: extraction , structure detection, and
page-aware, structure-aware recursive chunking.

Pipeline
  1. Extract page blocks with font size / bold info (text-based PDFs only).
  2. Drop running headers/footers and page numbers.
  3. Detect headings: PDF outline (TOC) if present, otherwise font-size/numbering heuristics.
  4. Group paragraphs into sections (heading path like "Ch 3 > 3.2 Trees").
  5. Per section: recursively split oversize paragraphs (sentence -> clause -> word),
     pack into ~CHUNK_WORDS chunks with overlap. Chunks never cross section
     boundaries; tiny sections merge forward. Every unit keeps its PDF page,
     so each chunk records page_start / page_end.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import fitz  # PyMuPDF

from . import config
from .retrieval import embed, get_collection, invalidate_bm25
from .observability import log_info, log_error
from langsmith import traceable

ProgressFn = Optional[Callable[[float, str], None]]


# ----------------------------------------------------------------- data types
@dataclass
class RawBlock:
    text: str
    page: int  # 0-based
    size: Optional[float]  # None for OCR text
    bold: bool
    y: float
    page_h: float
    method: str


@dataclass
class Block:
    kind: str  # "heading" | "para"
    text: str
    page: int  # 1-based
    level: int
    method: str


@dataclass
class Unit:
    text: str
    page: int  # 1-based PDF page
    method: str
    pid: int  # original paragraph id (split pieces share it)


@dataclass
class Section:
    path: list[str] = field(default_factory=list)
    page: int = 1
    units: list[Unit] = field(default_factory=list)


@dataclass
class Chunk:
    text: str
    section: str
    page_start: int
    page_end: int
    method: str


# ----------------------------------------------------------------- catalog
def load_catalog() -> dict:
    if config.CATALOG_PATH.exists():
        return json.loads(config.CATALOG_PATH.read_text(encoding="utf-8"))
    return {}


def save_catalog(cat: dict) -> None:
    config.CATALOG_PATH.write_text(json.dumps(cat, indent=2), encoding="utf-8")


def delete_book(book_id: str) -> None:
    get_collection().delete(where={"book_id": book_id})
    invalidate_bm25()
    (config.BOOKS_DIR / f"{book_id}.pdf").unlink(missing_ok=True)
    cat = load_catalog()
    cat.pop(book_id, None)
    save_catalog(cat)


# ----------------------------------------------------------------- extraction
def _wc(text: str) -> int:
    return len(text.split())


def _join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        if not out:
            out = ln
        elif out.endswith("-") and ln[:1].islower():
            out = out[:-1] + ln  # de-hyphenate
        else:
            out += " " + ln
    return re.sub(r"\s+", " ", out).strip()


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or "bold" in span.get("font", "").lower()


def _extract_text_blocks(page: "fitz.Page", pno: int) -> list[RawBlock]:
    h = page.rect.height
    result: list[RawBlock] = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        # Group consecutive lines of similar font size so a heading that shares a
        # block with body text is separated from it.
        groups: list[list[tuple[str, float, bool, int]]] = []
        for line in b.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            n = sum(len(s["text"].strip()) for s in spans)
            size = sum(s["size"] * len(s["text"].strip()) for s in spans) / n
            bold = sum(len(s["text"].strip()) for s in spans if _is_bold(s)) / n > 0.6
            text = "".join(s["text"] for s in line["spans"]).strip()
            if groups and abs(size - groups[-1][-1][1]) / groups[-1][-1][1] <= 0.12:
                groups[-1].append((text, size, bold, n))
            else:
                groups.append([(text, size, bold, n)])
        for g in groups:
            total = sum(x[3] for x in g)
            size = sum(x[1] * x[3] for x in g) / total
            bold = sum(x[3] for x in g if x[2]) / total > 0.6
            txt = _join_lines([x[0] for x in g])
            if txt:
                result.append(RawBlock(txt, pno, size, bold, b["bbox"][1], h, "text"))
    return result


def _drop_running_text(pages: list[list[RawBlock]]) -> list[list[RawBlock]]:
    """Remove repeating headers/footers/page numbers near page edges."""
    counter: Counter = Counter()
    for blks in pages:
        seen = set()
        for b in blks:
            if b.page_h and len(b.text) < 100 and (b.y < 0.09 * b.page_h or b.y > 0.90 * b.page_h):
                seen.add(re.sub(r"\d+", "#", b.text.lower()))
        counter.update(seen)
    thr = max(3, int(0.25 * len(pages)))
    repeated = {k for k, c in counter.items() if c >= thr}
    out = []
    for blks in pages:
        out.append(
            [
                b
                for b in blks
                if not (
                    b.page_h
                    and len(b.text) < 100
                    and (b.y < 0.09 * b.page_h or b.y > 0.90 * b.page_h)
                    and re.sub(r"\d+", "#", b.text.lower()) in repeated
                )
            ]
        )
    return out


# ----------------------------------------------------------------- structure
NUM = re.compile(r"^(\d+(?:\.\d+){0,3})[\.\)]?\s+\S")
CHAP = re.compile(r"^(chapter|unit|part|appendix)\s+[\dIVXLCA-Z]+\b", re.I)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _body_size(pages: list[list[RawBlock]]) -> float:
    c: Counter = Counter()
    for blks in pages:
        for b in blks:
            if b.size:
                c[round(b.size)] += len(b.text)
    return float(c.most_common(1)[0][0]) if c else 10.0


def _heading_level(b: RawBlock, body: float) -> int:
    t = b.text.strip()
    words = len(t.split())
    if words == 0 or len(t) > 140 or words > 18:
        return 0
    if re.fullmatch(r"[\d\s\W]+", t) or t[-1] in ".,;":
        return 0
    m = NUM.match(t)
    depth = m.group(1).count(".") + 1 if m else 0

    ratio = b.size / body
    if CHAP.match(t) and ratio >= 1.05:
        return 1
    if ratio >= 1.6:
        return 1
    if ratio >= 1.3:
        return 2
    if ratio >= 1.12:
        return 3
    if b.bold and words <= 14 and (m or ratio >= 1.03):
        return min(depth + 1, 4) if m else 4
    return 0


def _to_blocks(pages: list[list[RawBlock]], body: float, toc: list[list]) -> list[Block]:
    use_toc = len(toc) >= 3
    toc_by_page: dict[int, list[list]] = defaultdict(list)
    if use_toc:
        for lvl, title, pg in toc:
            if pg >= 1:
                toc_by_page[pg - 1].append([lvl, title, False])

    out: list[Block] = []
    for pno, blks in enumerate(pages):
        entries = toc_by_page.get(pno, [])
        page_out = []
        for b in blks:
            level = 0
            if use_toc:
                n = _norm(b.text)
                for e in entries:
                    if e[2]:
                        continue
                    nt = _norm(e[1])
                    if n and nt and (
                        n == nt
                        or (len(n) >= 8 and abs(len(n) - len(nt)) <= 25 and (nt.startswith(n) or n.startswith(nt)))
                    ):
                        e[2], level = True, min(e[0], 6)
                        break
            else:
                level = _heading_level(b, body)
            page_out.append(Block("heading" if level else "para", b.text, pno + 1, level, b.method))
        # TOC entries whose text wasn't found on the page still set the section path
        missing = [Block("heading", e[1], pno + 1, min(e[0], 6), "text") for e in entries if not e[2]]
        out.extend(missing + page_out)
    return out


def _build_sections(blocks: list[Block]) -> list[Section]:
    sections: list[Section] = []
    stack: list[list] = []  # [level, title]
    cur = Section()
    pid = 0
    for b in blocks:
        if b.kind == "heading":
            if cur.units:
                sections.append(cur)
                cur = Section()
                merge = False
            else:
                # heading directly after a same-level heading (e.g. "Chapter 3" / "Arrays")
                merge = bool(stack) and bool(cur.path) and stack[-1][0] == b.level
            if merge:
                stack[-1][1] += " " + b.text
            else:
                while stack and stack[-1][0] >= b.level:
                    stack.pop()
                stack.append([b.level, b.text])
            cur.path = [t for _, t in stack]
            cur.page = b.page
        else:
            pid += 1
            cur.units.append(Unit(b.text, b.page, b.method, pid))
    if cur.units or cur.path:
        sections.append(cur)
    return sections


# ----------------------------------------------------------------- chunking
_SEPS = [
    re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'“])"),  # sentences
    re.compile(r"(?<=[;:,])\s+"),  # clauses
    re.compile(r"\s+"),  # words
]


def _recursive_split(text: str, limit: int, level: int = 0) -> list[str]:
    """Split text to pieces <= limit words: sentence -> clause -> word."""
    if _wc(text) <= limit or level >= len(_SEPS):
        return [text]
    parts = _SEPS[level].split(text)
    if len(parts) == 1:
        return _recursive_split(text, limit, level + 1)
    out, buf, bw = [], [], 0
    for p in parts:
        pw = _wc(p)
        if pw > limit:
            if buf:
                out.append(" ".join(buf))
                buf, bw = [], 0
            out.extend(_recursive_split(p, limit, level + 1))
            continue
        if buf and bw + pw > limit:
            out.append(" ".join(buf))
            buf, bw = [], 0
        buf.append(p)
        bw += pw
    if buf:
        out.append(" ".join(buf))
    return out


def _split_unit(u: Unit) -> list[Unit]:
    if _wc(u.text) <= config.CHUNK_WORDS:
        return [u]
    return [Unit(p, u.page, u.method, u.pid) for p in _recursive_split(u.text, config.CHUNK_WORDS)]


def _pack(units: list[Unit]) -> list[list[Unit]]:
    target, overlap = config.CHUNK_WORDS, config.CHUNK_OVERLAP
    groups: list[list[Unit]] = []
    cur: list[Unit] = []
    cw = fresh = 0
    for u in units:
        w = _wc(u.text)
        if cur and cw + w > target:
            groups.append(cur)
            carry, ow = [], 0
            for x in reversed(cur):
                xw = _wc(x.text)
                if ow + xw > overlap:
                    break
                carry.insert(0, x)
                ow += xw
            cur, cw, fresh = carry, ow, 0
        cur.append(u)
        cw += w
        fresh += 1
    if cur and fresh:
        groups.append(cur)
    return groups


def _merge_small(groups: list[list[Unit]]) -> list[list[Unit]]:
    """Merge groups under MIN_CHUNK_WORDS into the next group (or the previous, for the tail)."""
    def add(base: list[Unit], extra: list[Unit]) -> list[Unit]:
        return base + [u for u in extra if not any(u is x for x in base)]

    res: list[list[Unit]] = []
    pending: list[Unit] = []
    for g in groups:
        g = add(pending, g)
        pending = []
        if sum(_wc(u.text) for u in g) < config.MIN_CHUNK_WORDS:
            pending = g
            continue
        res.append(g)
    if pending:
        if res:
            res[-1] = add(res[-1], pending)
        else:
            res.append(pending)
    return res


def _make_chunk(units: list[Unit], section: str) -> Chunk:
    text = units[0].text
    for prev, u in zip(units, units[1:]):
        text += (" " if u.pid == prev.pid else "\n\n") + u.text
    pages = [u.page for u in units]
    methods = {u.method for u in units}
    method = methods.pop() if len(methods) == 1 else "mixed"
    return Chunk(text, section, min(pages), max(pages), method)


def chunk_sections(sections: list[Section]) -> list[Chunk]:
    chunks: list[Chunk] = []
    carry: list[Unit] = []  # tiny sections merged into the next one
    for i, sec in enumerate(sections):
        is_last = i == len(sections) - 1
        total = sum(_wc(u.text) for u in sec.units) + sum(_wc(u.text) for u in carry)

        if total < config.MIN_CHUNK_WORDS and not is_last:
            if sec.path:
                carry.append(Unit(sec.path[-1], sec.page, "text", -i - 1))
            carry.extend(sec.units)
            continue

        units = carry + sec.units
        carry = []
        if not units:
            continue
        flat = [p for u in units for p in _split_unit(u)]
        groups = _pack(flat)
        groups = _merge_small(groups)
        label = " > ".join(sec.path)
        chunks.extend(_make_chunk(g, label) for g in groups)
    return chunks


# ----------------------------------------------------------------- indexing
def _build_chunks_impl(pdf_path: Path, progress: ProgressFn = None) -> tuple[list[Chunk], dict]:
    doc = fitz.open(pdf_path)
    n = len(doc)
    pages: list[list[RawBlock]] = []
    for i in range(n):
        pages.append(_extract_text_blocks(doc[i], i))
        if progress:
            progress(0.3 * (i + 1) / n, f"Extracting page {i + 1}/{n}")

    empty_pages = sum(1 for blks in pages if sum(len(b.text) for b in blks) < config.MIN_PAGE_CHARS)
    if empty_pages > 0.8 * n:
        doc.close()
        raise ValueError(
            "This PDF has almost no selectable text (it looks like a scanned book). "
            "Scanned PDFs are not supported; please use a text-based PDF."
        )

    toc = [t for t in doc.get_toc(simple=True) if t[2] >= 1]
    pages = _drop_running_text(pages)
    blocks = _to_blocks(pages, _body_size(pages), toc)
    sections = _build_sections(blocks)
    chunks = chunk_sections(sections)
    info = {
        "pages": n,
        "empty_pages": empty_pages,
        "used_toc": len(toc) >= 3,
        "sections": len(sections),
    }
    doc.close()
    return chunks, info


def _index_pdf_impl(pdf_path: Path, book_id: str, title: str, progress: ProgressFn = None) -> dict:
    chunks, info = build_chunks(pdf_path, progress)
    if not chunks:
        raise ValueError("No text could be extracted from this PDF.")

    col = get_collection()
    col.delete(where={"book_id": book_id})

    batch = 16
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        # Embed with context (book + section path); store the clean passage.
        to_embed = [f"{title} | {c.section}\n{c.text}" if c.section else f"{title}\n{c.text}" for c in part]
        col.add(
            ids=[f"{book_id}:{start + j}" for j in range(len(part))],
            embeddings=embed(to_embed),
            documents=[c.text for c in part],
            metadatas=[
                {
                    "book_id": book_id,
                    "book_title": title,
                    "pdf_page": c.page_start,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "section": c.section,
                    "chunk_index": start + j,
                    "extraction_method": c.method,
                    "source_file": f"{book_id}.pdf",
                }
                for j, c in enumerate(part)
            ],
        )
        if progress:
            progress(0.3 + 0.7 * min(1.0, (start + batch) / len(chunks)), f"Embedding {min(start + batch, len(chunks))}/{len(chunks)} chunks")

    invalidate_bm25()
    info["chunks"] = len(chunks)
    return info

# ----------------------------------------------------------------- observability
def _trace_build_inputs(inputs: dict) -> dict:
    pdf_path = inputs.get("pdf_path")
    return {"pdf_name": Path(pdf_path).name if pdf_path else None}


def _trace_build_outputs(output) -> dict:
    chunks, info = output
    return {
        "pages": info.get("pages", 0),
        "sections": info.get("sections", 0),
        "chunks": len(chunks),
        "empty_pages": info.get("empty_pages", 0),
        "used_toc": info.get("used_toc", False),
    }


@traceable(
    name="PDF Extraction and Chunking",
    run_type="chain",
    process_inputs=_trace_build_inputs,
    process_outputs=_trace_build_outputs,
)
def build_chunks(
    pdf_path: Path,
    progress: ProgressFn = None,
) -> tuple[list[Chunk], dict]:
    start_time = time.perf_counter()
    log_info(f"PDF processing started: {pdf_path.name}")

    try:
        chunks, info = _build_chunks_impl(pdf_path, progress)
        elapsed = round(time.perf_counter() - start_time, 2)
        log_info(
            f"PDF processing completed | pages={info['pages']} | "
            f"sections={info['sections']} | chunks={len(chunks)} | time={elapsed}s"
        )
        return chunks, info
    except Exception:
        log_error(f"PDF processing failed: {pdf_path.name}")
        raise


def _trace_index_inputs(inputs: dict) -> dict:
    pdf_path = inputs.get("pdf_path")
    return {
        "book_id": inputs.get("book_id"),
        "title": inputs.get("title"),
        "pdf_name": Path(pdf_path).name if pdf_path else None,
    }


def _trace_index_outputs(output: dict) -> dict:
    return {
        "pages": output.get("pages", 0),
        "sections": output.get("sections", 0),
        "chunks": output.get("chunks", 0),
    }


@traceable(
    name="PDF Vector Indexing",
    run_type="chain",
    process_inputs=_trace_index_inputs,
    process_outputs=_trace_index_outputs,
)
def index_pdf(
    pdf_path: Path,
    book_id: str,
    title: str,
    progress: ProgressFn = None,
) -> dict:
    start_time = time.perf_counter()
    log_info(f"Indexing started | book={title}")

    try:
        info = _index_pdf_impl(pdf_path, book_id, title, progress)
        elapsed = round(time.perf_counter() - start_time, 2)
        log_info(
            f"Indexing completed | book={title} | "
            f"chunks={info.get('chunks', 0)} | time={elapsed}s"
        )
        return info
    except Exception:
        log_error(f"Indexing failed | book={title}")
        raise
