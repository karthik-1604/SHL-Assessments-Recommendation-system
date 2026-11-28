"""BM25 + dense retrieval over the catalogue, fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import re

import numpy as np

from v2.catalog import doc_text

DENSE_MODEL = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # BGE retrieval instruction

_TOKEN = re.compile(r"[a-z0-9+#]+")
_STOP = set(
    "a an the and or of to for in on with is are be who can that this your our we i my as at by from it "
    "will should must have has looking hire hiring need want candidates candidate role job assessment "
    "assessments test tests".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in _TOKEN.findall(text.lower()) if w not in _STOP]


def rrf(lists: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank)."""
    score: dict[str, float] = {}
    for lst in lists:
        for rank, doc in enumerate(lst, 1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return [d for d, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))]


class Retriever:
    def __init__(self, catalog: list[dict], model_name: str = DENSE_MODEL):
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.ids = [c["id"] for c in catalog]
        self.texts = [doc_text(c) for c in catalog]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self.model = SentenceTransformer(model_name, device="cpu")
        self.doc_emb = self.model.encode(self.texts, normalize_embeddings=True, batch_size=32,
                                         show_progress_bar=False)

    def dense(self, query: str, k: int) -> list[str]:
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.doc_emb @ q
        return [self.ids[i] for i in np.argsort(-scores)[:k]]

    def sparse(self, query: str, k: int) -> list[str]:
        toks = tokenize(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        return [self.ids[i] for i in np.argsort(-scores)[:k] if scores[i] > 0]

    def hybrid(self, query: str, k: int = 50) -> list[str]:
        return rrf([self.dense(query, k), self.sparse(query, k)])
