"""Retrievers: BM25 (keywords), dense embeddings, and a hybrid using reciprocal rank fusion."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from .corpus import Chunk

_STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "our", "should", "that", "the", "their", "this", "to", "was", "we", "what", "when", "which", "who", "will", "with", "do", "does", "must", "can"}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in toks if t not in _STOP and len(t) > 1]


def _stem(t: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]: ...


class BM25:
    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = list(chunks), k1, b
        self.docs = [Counter(tokenize(c.title + " " + c.text)) for c in self.chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                tf = d.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            scores.append(s)
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], scores[i]) for i in top if scores[i] > 0]


class Dense:
    """Sentence-embedding retriever. Embeddings are cached on disk, keyed by model and corpus hash."""

    name = "dense"

    def __init__(self, chunks: Sequence[Chunk], model: str = "BAAI/bge-small-en-v1.5", cache_dir: str | Path = ".cache"):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.np = np
        self.chunks = list(chunks)
        self.model = SentenceTransformer(model)
        # bge models expect this prefix on queries (not on documents).
        self.query_prefix = "Represent this sentence for searching relevant passages: " if "bge" in model else ""
        h = hashlib.sha256((model + "\x00".join(c.id + c.text for c in self.chunks)).encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"emb-{h}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            self.emb = self.model.encode([c.text for c in self.chunks], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.emb)

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.emb @ q
        top = self.np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in top]


class Hybrid:
    """Reciprocal rank fusion of several retrievers (Cormack et al., 2009; k=60)."""

    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], k_rrf: int = 60, depth: int = 50):
        self.retrievers, self.k_rrf, self.depth = list(retrievers), k_rrf, depth

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for r in self.retrievers:
            for rank, (c, _) in enumerate(r.search(query, self.depth), 1):
                fused[c.id] = fused.get(c.id, 0.0) + 1.0 / (self.k_rrf + rank)
                by_id[c.id] = c
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [(by_id[i], fused[i]) for i in top]
