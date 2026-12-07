
"""Hybrid retrieval: MiniLM dense search + BM25 keyword search, fused with
Reciprocal Rank Fusion (RRF), then gated by dense cosine distance so unrelated
questions are still refused."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import chromadb
import numpy as np
from langsmith import traceable

from . import config
from .conversation import retrieval_query
from .observability import log_info, log_error


# -----------------------------------------------------------------
# LangSmith tracing helpers
# -----------------------------------------------------------------

def trace_retrieval_inputs(inputs: dict) -> dict:
    """Capture retrieval settings without recording the question text."""
    return {
        "question_length": len(inputs.get("question", "")),
        "history_message_count": len(inputs.get("history", [])),
        "book_count": len(inputs.get("book_ids", [])),
        "top_k": inputs.get("top_k"),
        "max_distance": inputs.get("max_distance"),
    }


def trace_retrieval_outputs(outputs) -> dict:
    """Capture retrieval metrics without recording document content."""
    kept, candidates = outputs

    return {
        "kept_sources": len(kept),
        "candidate_sources": len(candidates),
        "sources": [
            {
                "source_id": src.id,
                "distance": round(src.distance, 4),
                "method": src.via,
                "rrf_score": round(src.score, 4),
            }
            for src in kept
        ],
    }


# -----------------------------------------------------------------
# Embeddings / store
# -----------------------------------------------------------------

@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    log_info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    model = get_embedder()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vecs.tolist()


@lru_cache(maxsize=1)
def _client():
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_collection():
    return _client().get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _where(book_ids: list[str], section_filter: str | None = None) -> dict:
    book_filter = (
        {"book_id": book_ids[0]}
        if len(book_ids) == 1
        else {"book_id": {"$in": book_ids}}
    )
    if not section_filter:
        return book_filter
    return {
        "$and": [
            book_filter,
            {"section": section_filter},
        ]
    }


# -----------------------------------------------------------------
# BM25
# -----------------------------------------------------------------

_STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the this to was were "
    "what which who whom why how when where with do does did can could should would about into "
    "than then there these those their them they you your i me my we our".split()
)


def _tokenize(text: str) -> list[str]:
    out = []

    for tok in re.findall(r"\w+", text.lower()):
        parts = [tok]

        if "_" in tok:
            parts += [p for p in tok.split("_") if p]

        for p in parts:
            if p in _STOP or (len(p) < 2 and not p.isdigit()):
                continue

            out.append(p)

    return out


class BM25Index:
    def __init__(self, ids, docs, metas, k1: float = 1.5, b: float = 0.75):
        self.ids, self.docs, self.metas = ids, docs, metas
        self.k1, self.b = k1, b
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for i, (doc, meta) in enumerate(zip(docs, metas)):
            toks = _tokenize(f"{meta.get('section', '')}\n{doc}")
            self.doc_len.append(len(toks))

            for t, tf in Counter(toks).items():
                self.postings[t].append((i, tf))

        self.n = len(docs)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)

        for t in set(_tokenize(query)):
            plist = self.postings.get(t)

            if not plist:
                continue

            idf = math.log(
                1 + (self.n - len(plist) + 0.5) / (len(plist) + 0.5)
            )

            for i, tf in plist:
                denom = tf + self.k1 * (
                    1 - self.b + self.b * self.doc_len[i] / self.avgdl
                )

                scores[i] += (
                    idf * tf * (self.k1 + 1) / denom
                )

        return sorted(scores.items(), key=lambda x: -x[1])[:k]


_bm25_cache: dict[tuple, tuple[int, BM25Index]] = {}


def invalidate_bm25() -> None:
    """Call after indexing or deleting a book."""
    _bm25_cache.clear()
    log_info("BM25 cache invalidated")


def _get_bm25(
    book_ids: list[str],
    section_filter: str | None = None,
) -> BM25Index:
    col = get_collection()
    key = (tuple(sorted(book_ids)), section_filter)
    version = col.count()

    cached = _bm25_cache.get(key)

    if cached and cached[0] == version:
        return cached[1]

    data = col.get(
        where=_where(book_ids, section_filter),
        include=["documents", "metadatas"],
    )

    index = BM25Index(
        data["ids"],
        data["documents"],
        data["metadatas"],
    )

    _bm25_cache[key] = (version, index)

    return index


# -----------------------------------------------------------------
# Retrieval
# -----------------------------------------------------------------

@dataclass
class Source:
    id: str
    book_id: str
    book_title: str
    page_start: int
    page_end: int
    section: str
    text: str
    distance: float
    method: str
    chunk_id: str = ""
    via: str = "dense"
    score: float = 0.0

    @property
    def pages(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"

        return f"pp. {self.page_start}–{self.page_end}"


@traceable(
    name="Hybrid Retrieval",
    run_type="retriever",
    process_inputs=trace_retrieval_inputs,
    process_outputs=trace_retrieval_outputs,
)
def retrieve(
    question: str,
    book_ids: list[str],
    top_k: int | None = None,
    max_distance: float | None = None,
    history: list[dict[str, str]] | None = None,
    section_filter: str | None = None,
) -> tuple[list[Source], list[Source]]:
    """Return (kept, candidates). Kept sources passed the evidence check."""

    top_k = top_k or config.TOP_K
    max_distance = (
        config.MAX_DISTANCE if max_distance is None else max_distance
    )

    log_info(
        f"Retrieval started | Books: {len(book_ids)} | Top K: {top_k}"
    )

    try:
        if not book_ids:
            log_info("Retrieval skipped: no books selected")
            return [], []

        col = get_collection()
        where = _where(book_ids, section_filter)
        search_query = retrieval_query(question, history or [])
        qvec = embed([search_query])[0]

        # 1. Dense search
        n_dense = (
            max(top_k, config.DENSE_CANDIDATES)
            if config.HYBRID
            else top_k
        )

        res = col.query(
            query_embeddings=[qvec],
            n_results=n_dense,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        entries: dict[str, dict] = {}

        for rank, (cid, doc, meta, dist) in enumerate(
            zip(
                res["ids"][0],
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
            ),
            1,
        ):
            entries[cid] = {
                "doc": doc,
                "meta": meta,
                "dist": float(dist),
                "dense": rank,
                "bm25": None,
            }

        # 2. BM25 keyword search
        if config.HYBRID:
            index = _get_bm25(book_ids, section_filter)

            for rank, (i, _score) in enumerate(
                index.search(search_query, config.BM25_CANDIDATES),
                1,
            ):
                cid = index.ids[i]

                e = entries.setdefault(
                    cid,
                    {
                        "doc": index.docs[i],
                        "meta": index.metas[i],
                        "dist": None,
                        "dense": None,
                        "bm25": None,
                    },
                )

                e["bm25"] = rank

        if not entries:
            log_info("Retrieval completed: no candidates found")
            return [], []

        # 3. Dense distance for BM25-only hits
        missing = [
            cid
            for cid, e in entries.items()
            if e["dist"] is None
        ]

        if missing:
            embs = np.asarray(
                col.get(
                    ids=missing,
                    include=["embeddings"],
                )["embeddings"],
                dtype=float,
            )

            q = np.asarray(qvec, dtype=float)

            for cid, vec in zip(missing, embs):
                entries[cid]["dist"] = float(
                    1.0 - float(np.dot(q, vec))
                )

        # 4. Reciprocal Rank Fusion
        for e in entries.values():
            e["score"] = sum(
                1.0 / (config.RRF_K + r)
                for r in (e["dense"], e["bm25"])
                if r
            )

        ranked = sorted(
            entries.items(),
            key=lambda kv: (
                -kv[1]["score"],
                kv[1]["dist"],
            ),
        )[:top_k]

        candidates: list[Source] = []
        kept: list[Source] = []

        for cid, e in ranked:
            meta = e["meta"]

            via = (
                "both"
                if e["dense"] and e["bm25"]
                else ("bm25" if e["bm25"] else "dense")
            )

            src = Source(
                id="",
                book_id=meta["book_id"],
                book_title=meta["book_title"],
                page_start=int(meta["page_start"]),
                page_end=int(meta["page_end"]),
                section=meta.get("section", ""),
                text=e["doc"],
                distance=e["dist"],
                method=meta.get("extraction_method", "text"),
                chunk_id=cid,
                via=via,
                score=e["score"],
            )

            # Evidence check
            limit = max_distance + (
                config.BM25_DISTANCE_MARGIN
                if e["bm25"]
                else 0.0
            )

            if src.distance <= limit:
                src.id = f"S{len(kept) + 1}"
                kept.append(src)

            candidates.append(src)

        log_info(
            f"Retrieval completed | Candidates: {len(candidates)} | "
            f"Kept: {len(kept)}"
        )

        return kept, candidates

    except Exception:
        log_error("Retrieval failed")
        raise


def available_sections(book_ids: list[str]) -> list[str]:
    """Return unique section paths for the selected books."""
    if not book_ids:
        return []

    data = get_collection().get(
        where=_where(book_ids),
        include=["metadatas"],
    )
    return sorted(
        {
            section
            for metadata in data["metadatas"]
            if (section := metadata.get("section"))
        },
        key=str.casefold,
    )
