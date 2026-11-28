"""Ranking metrics over slugs."""
from __future__ import annotations


def recall_at_k(pred: list[str], gold: list[str], k: int = 10) -> float:
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    return len(set(pred[:k]) & gold_set) / len(gold_set)


def ap_at_k(pred: list[str], gold: list[str], k: int = 10) -> float:
    """Average precision at k, normalised by min(|gold|, k)."""
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    hits, total, seen = 0, 0.0, set()
    for i, p in enumerate(pred[:k], 1):
        if p in gold_set and p not in seen:
            hits += 1
            total += hits / i
        seen.add(p)
    return total / min(len(gold_set), k)


def ceiling_recall(gold: list[str], catalog_ids: set[str], k: int = 10) -> float:
    """Best Recall@k any system can reach when some relevant items are missing from the catalogue."""
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    return min(len(gold_set & catalog_ids), k) / len(gold_set)
