"""Re-rankers: an LLM that picks and orders the final 10, and a cross-encoder for comparison."""
from __future__ import annotations

from v2 import llm
from v2.catalog import doc_text

RERANK_MODEL = "BAAI/bge-reranker-base"

SYSTEM = """You are an expert in SHL talent assessments. From the candidate assessments, choose the 10 that a
recruiter should use for this hiring request, most relevant first.

Rules:
- Cover every essential need (priority 1) with at least one assessment when a suitable one exists, then
  add more for the most important needs.
- Prefer assessments that match the stated job level.
- If a time limit is given, prefer tests whose own duration fits it; duration 0 means unknown.
- Choose only ids from the candidate list. Return exactly 10 ids if at least 10 candidates are given.

Return JSON only: {"ranked_ids": [id, ...]}"""


def _line(item: dict) -> str:
    desc = (item.get("description") or "").replace("\n", " ")
    if len(desc) > 180:
        desc = desc[:177] + "..."
    levels = ", ".join((item.get("job_levels") or [])[:4])
    return (f"[{item['id']}] {item['name']} | types: {''.join(item['type_codes'])} | "
            f"duration: {item.get('duration') or 0} min | levels: {levels} | {desc}")


def llm_rerank(model: str, query: str, parsed: dict, candidates: list[dict], k: int = 10) -> list[str]:
    needs = "\n".join(f"- ({n['test_type']}, priority {n['priority']}) {n['what']}" for n in parsed["needs"])
    user = (f"Hiring request (may be truncated):\n\"\"\"\n{query[:2000]}\n\"\"\"\n\n"
            f"Role: {parsed['role']}\nJob levels: {', '.join(parsed['job_levels']) or 'not stated'}\n"
            f"Time limit (minutes): {parsed['max_duration_minutes'] or 'not stated'}\n"
            f"Needs:\n{needs}\n\nCandidates:\n" + "\n".join(_line(c) for c in candidates))
    out = llm.chat_json(model, SYSTEM, user, max_tokens=4000)
    valid = {c["id"] for c in candidates}
    ranked: list[str] = []
    for i in out.get("ranked_ids") or []:
        i = str(i).strip().strip("[]")
        if i in valid and i not in ranked:
            ranked.append(i)
    for c in candidates:                       # fill any gap from the retrieval order
        if len(ranked) >= k:
            break
        if c["id"] not in ranked:
            ranked.append(c["id"])
    return ranked[:k]


class CrossEncoderReranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device="cpu", max_length=512)

    def rank(self, query: str, candidates: list[dict], k: int = 10) -> list[str]:
        scores = self.model.predict([(query, doc_text(c)) for c in candidates], show_progress_bar=False)
        order = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))
        return [candidates[i]["id"] for i in order[:k]]
