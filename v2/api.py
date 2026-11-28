"""FastAPI service in the format SHL specified: GET /health, POST /recommend.

Run: uvicorn v2.api:app --port 8000   (set GEMINI_API_KEY for the full pipeline)
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from v2 import llm

llm.MAX_CALLS = int(os.environ.get("API_MAX_LLM_CALLS", "500"))   # per-process cap for a running server

app = FastAPI(title="SHL Assessment Recommender (v2)")
_recommender = None


def get_recommender():
    global _recommender
    if _recommender is None:
        from v2.recommender import Recommender
        _recommender = Recommender()
    return _recommender


class RecommendRequest(BaseModel):
    query: str


@app.get("/health")
def health() -> dict:
    return {"status": "healthy"}


@app.post("/recommend")
def recommend(req: RecommendRequest) -> dict:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query is empty")
    return {"recommended_assessments": get_recommender().recommend(req.query)}
