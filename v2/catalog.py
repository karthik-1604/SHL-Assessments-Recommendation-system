"""Catalogue, labels and queries.

Assessments are identified by the last segment of their catalogue URL (the slug). SHL's labels mix
`shl.com/products/...` and `shl.com/solutions/products/...` URLs for the same assessment, so comparing
full URLs undercounts correct answers. Every comparison in v2 uses the slug.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

CATALOG_PATH = Path("data/raw/shl_assessments_377_complete.json")

TYPE_CODES = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgement": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Personality & Behaviour": "P",
    "Simulations": "S",
}


def slug(url: str) -> str:
    path = url.strip().split("?")[0].split("#")[0].rstrip("/")
    return path.rsplit("/", 1)[-1].lower()


def norm_query(q: str) -> str:
    """Whitespace-insensitive key, so the same query read by different CSV tools matches."""
    return " ".join(q.split())


def load_catalog(path: Path | str = CATALOG_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    out, seen = [], set()
    for it in items:
        s = slug(it["url"])
        if s in seen:
            continue
        seen.add(s)
        item = dict(it)
        item["id"] = s
        item["type_codes"] = sorted({TYPE_CODES.get(t, "?") for t in it.get("test_type") or []})
        out.append(item)
    return out


def doc_text(item: dict) -> str:
    """Text used for BM25, embeddings and the cross-encoder."""
    parts = [item.get("name", "")]
    if item.get("test_type"):
        parts.append("Test type: " + ", ".join(item["test_type"]))
    if item.get("job_levels"):
        parts.append("Job levels: " + ", ".join(item["job_levels"]))
    if item.get("duration"):
        parts.append(f"Duration: {item['duration']} minutes")
    if item.get("description"):
        parts.append(item["description"])
    return ". ".join(p for p in parts if p)


def load_labels(path: Path | str) -> dict[str, list[str]]:
    """{query: [relevant slugs, in file order, unique]} keyed by norm_query."""
    out: dict[str, list[str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            q = norm_query(row["Query"])
            s = slug(row["Assessment_url"])
            lst = out.setdefault(q, [])
            if s not in lst:
                lst.append(s)
    return out


def load_queries(path: Path | str) -> list[str]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [norm_query(r["Query"]) for r in csv.DictReader(f) if r.get("Query", "").strip()]


def load_predictions(path: Path | str) -> dict[str, list[str]]:
    """Predictions in the submission format (Query, Assessment_url), order preserved."""
    return load_labels(path)
