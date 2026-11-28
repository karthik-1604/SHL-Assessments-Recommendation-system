"""The v2 recommender as a reusable object (used by the API).

Pipeline: LLM query parsing -> multi-query hybrid retrieval (BM25 + BGE, RRF) -> LLM re-ranking of the top 60
-> fused with the retrieval order. Without a Gemini key, or if a call fails, it falls back to hybrid retrieval
on the raw query, so the API always answers.
"""
from __future__ import annotations

import os

from v2 import llm
from v2.catalog import load_catalog, norm_query
from v2.query_parser import parse_query
from v2.rerank import llm_rerank
from v2.retrieval import Retriever, rrf

POOL = 60


class Recommender:
    def __init__(self, use_llm: bool = True):
        self.catalog = load_catalog()
        self.by_id = {c["id"]: c for c in self.catalog}
        self.job_levels = sorted({lv for c in self.catalog for lv in c.get("job_levels") or []})
        self.retr = Retriever(self.catalog)
        self.model = None
        if use_llm and os.environ.get("GEMINI_API_KEY"):
            try:
                self.model = llm.require_model()
            except Exception:
                self.model = None

    def recommend_ids(self, query: str, k: int = 10) -> list[str]:
        q = norm_query(query)
        raw = [self.retr.dense(q, 50), self.retr.sparse(q, 50)]
        parsed = None
        if self.model:
            try:
                parsed = parse_query(self.model, q, self.job_levels)
            except Exception:
                parsed = None
        if parsed is None:
            return rrf(raw)[:k]
        lists = list(raw)
        for sq in parsed["search_queries"]:
            lists += [self.retr.dense(sq, 30), self.retr.sparse(sq, 30)]
        pool_ids = rrf(lists)[:POOL]
        try:
            ranked = llm_rerank(self.model, q, parsed, [self.by_id[i] for i in pool_ids], k)
        except Exception:
            ranked = pool_ids[:k]
        return rrf([ranked, pool_ids])[:k]

    def recommend(self, query: str, k: int = 10) -> list[dict]:
        out = []
        for i in self.recommend_ids(query, k):
            c = self.by_id[i]
            out.append({
                "url": c["url"],
                "name": c.get("name", ""),
                "adaptive_support": c.get("adaptive_support") or "No",
                "description": c.get("description") or "",
                "duration": int(c.get("duration") or 0),
                "remote_support": c.get("remote_support") or "No",
                "test_type": list(c.get("test_type") or []),
            })
        return out
