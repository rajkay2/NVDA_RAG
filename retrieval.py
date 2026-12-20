"""Filtered Chroma search, BM25, reciprocal rank fusion and optional MiniLM reranking."""
from collections import Counter
from datetime import date
from functools import lru_cache
from math import log1p
import re
import numpy as np
from langchain_core.documents import Document
import research as r
import reranker

STRATEGIES = ("dense", "bm25", "hybrid", "rerank")


def _where(ticker, kind, as_of, fetch):
    day = date.fromisoformat(as_of)
    if day > date.fromisoformat(r.CUTOFF) or fetch < 1:
        raise ValueError("Use a valid snapshot date and a positive candidate count")
    clauses = [{"published_ymd": {"$lte": int(day.strftime("%Y%m%d"))}}]
    if ticker:
        clauses.append({"ticker": ticker})
    if kind:
        clauses.append({"kind": kind})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def candidates(vector, ticker=None, kind=None, as_of=r.CUTOFF, fetch=12):
    """Apply publication and issuer restrictions before nearest-neighbor search."""
    where = _where(ticker, kind, as_of, fetch)
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Expected a finite query vector")
    if not vector.any():
        return []
    result = r.collection().query(query_embeddings=[vector.tolist()], where=where,
                                  n_results=fetch, include=["documents", "metadatas", "distances", "embeddings"])
    fields = ["ids", "documents", "metadatas", "distances", "embeddings"]
    hits = []
    for key, text, meta, distance, v in zip(*(result[f][0] for f in fields), strict=True):
        if distance >= 1 or not np.any(v):
            continue
        doc = Document(id=key, page_content=text, metadata=meta)
        hits.append((doc, float(np.clip(1-distance, 0, 1)), v / np.linalg.norm(v)))
    return hits


@lru_cache(maxsize=2048)
def _terms(text):
    return Counter(re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.casefold()))


def bm25(question, ticker=None, kind=None, as_of=r.CUTOFF, fetch=12):
    """Okapi BM25 with positive IDF and statistics computed only over eligible chunks."""
    where = _where(ticker, kind, as_of, fetch)
    db = r.collection()
    rows = db.get(where=where, include=["documents", "metadatas"])
    terms = set(_terms(question))
    counts = [_terms(text) for text in rows["documents"]]
    n = len(counts)
    avg = sum(c.total() for c in counts) / n if n else 0
    if not avg or not terms:
        return []
    df = Counter(term for c in counts for term in terms.intersection(c))
    idf = {t: log1p((n - df[t] + .5) / (df[t] + .5)) for t in sorted(df)}
    scored = []
    for key, text, meta, c in zip(rows["ids"], rows["documents"], rows["metadatas"], counts, strict=True):
        norm = 1.5 * (.25 + .75 * c.total() / avg)
        value = sum(idf[t] * c[t] * 2.5 / (c[t] + norm) for t in idf if c[t])
        if value:
            scored.append((Document(id=key, page_content=text, metadata=meta), value))
    top = sorted(scored, key=lambda x: (-x[1], x[0].id))[:fetch]
    if not top:
        return []
    vectors = db.get(ids=[d.id for d, _ in top], include=["embeddings"])
    by_id = dict(zip(vectors["ids"], vectors["embeddings"], strict=True))
    return [(d, score, by_id[d.id] / (np.linalg.norm(by_id[d.id]) or 1)) for d, score in top]


def fuse(dense, lexical, fetch):
    """RRF with constant 60. Scale to 1 for a passage ranked first in both lists."""
    totals = Counter()
    hits = {}
    for pool in (dense, lexical):
        for position, (doc, _, vector) in enumerate(pool, 1):
            totals[doc.id] += 1 / (60 + position)
            hits[doc.id] = (doc, vector)
    keys = sorted(hits, key=lambda key: (-totals[key], key))[:fetch]
    return [(hits[key][0], totals[key] * 30.5, hits[key][1]) for key in keys]


def rerank(question, pool):
    values = reranker.scores(question, [d.page_content for d, _, _ in pool])
    rescored = [(doc, value, vector) for (doc, _, vector), value in zip(pool, values, strict=True)]
    return sorted(rescored, key=lambda hit: -hit[1])


def search(question, *, strategy="dense", vector=None, ticker=None, kind=None,
           as_of=r.CUTOFF, fetch=12, k=3, weight=1.0, minimum=0.0):
    """Return ranked (document, relevance, unit vector) triples for one route."""
    if strategy not in STRATEGIES or not question.strip() or fetch < k:
        raise ValueError("Check strategy, question and fetch >= k")
    _where(ticker, kind, as_of, fetch)
    if strategy != "bm25":
        if vector is None:
            vector = r.query_encoder()(question)
        pool = candidates(vector, ticker, kind, as_of, fetch)
    if strategy != "dense":
        lexical = bm25(question, ticker, kind, as_of, fetch)
        pool = lexical if strategy == "bm25" else fuse(pool, lexical, fetch)
    if strategy == "rerank":
        pool = rerank(question, pool)
    return rank(pool, k, weight, minimum)


def rank(pool, k=3, weight=1.0, minimum=0.0):
    """Pick the strongest match, then trade relevance against similarity to previous picks."""
    if not 0 <= weight <= 1 or not 0 <= minimum <= 1 or k < 1:
        raise ValueError("Weight and threshold must be in [0, 1] and k must be positive")
    remaining = [hit for hit in pool if hit[1] >= minimum]
    chosen = []
    while remaining and len(chosen) < k:
        def score(i):
            _, relevance, vector = remaining[i]
            if not chosen:
                return relevance
            redundancy = max(float(vector @ other[2]) for other in chosen)
            return weight * relevance - (1-weight) * redundancy
        best = max(range(len(remaining)), key=score)
        chosen.append(remaining.pop(best))
    return chosen


def retrieve(question, **options):
    """Encode a new question and return citation-ready LangChain documents."""
    return [doc for doc, _, _ in search(question, **options)]
