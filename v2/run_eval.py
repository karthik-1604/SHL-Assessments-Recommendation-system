"""Run every configuration on the labelled queries, report metrics, and write test-set predictions.

Configurations (fixed before the first run, all reported):
  v1_original        v1 predictions from Nov 2025, re-scored with slug matching
  dense_raw          BGE embeddings on the raw query
  hybrid_raw         BM25 + BGE on the raw query, RRF
  multiquery_hybrid  LLM-parsed search queries, each through BM25 + BGE, all fused with RRF
  multiquery_xenc    multiquery_hybrid top 60, re-ranked by a cross-encoder
  multiquery_llm     multiquery_hybrid top 60, re-ranked by the LLM (the v2 system)

Usage: python -m v2.run_eval [--skip-llm]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from v2 import llm
from v2.catalog import load_catalog, load_labels, load_predictions, load_queries
from v2.metrics import ap_at_k, ceiling_recall, recall_at_k

PROMPT_VERSION = "p2"      # p1 = prompts as first written (before traces); p2 = revised after p1 traces
POOL = 60
K = 10
CONFIGS = ["v1_original", "dense_raw", "hybrid_raw", "multiquery_hybrid", "multiquery_xenc", "multiquery_llm",
           "multiquery_llm_fused"]
FINAL = "multiquery_llm"


def _key(stage: str, text: str) -> str:
    return f"{stage}:{PROMPT_VERSION}:" + hashlib.sha256(text.encode()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/assignment/train_labelled.csv")
    ap.add_argument("--test", default="data/assignment/test_queries.csv")
    ap.add_argument("--v1", default="data/assignment/v1_predictions_train.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    cache_path = out / "llm_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    catalog = load_catalog()
    by_id = {c["id"]: c for c in catalog}
    ids = set(by_id)
    job_levels = sorted({lv for c in catalog for lv in c.get("job_levels") or []})
    labels = load_labels(args.train)
    test_queries = load_queries(args.test)
    v1 = load_predictions(args.v1) if Path(args.v1).exists() else {}
    queries = list(labels) + [q for q in test_queries if q not in labels]

    from v2.retrieval import Retriever, rrf
    from v2.rerank import CrossEncoderReranker, llm_rerank
    from v2.query_parser import condensed, parse_query

    retr = Retriever(catalog)
    xenc = CrossEncoderReranker()
    model = None if args.skip_llm else llm.require_model()

    preds: dict[str, dict[str, list[str]]] = {c: {} for c in CONFIGS}
    parsed_all: dict[str, dict] = {}
    failures: list[str] = []
    consecutive_errors = 0

    for q in queries:
        if q in v1:
            preds["v1_original"][q] = v1[q][:K]
        preds["dense_raw"][q] = retr.dense(q, K)
        raw_lists = [retr.dense(q, 50), retr.sparse(q, 50)]
        preds["hybrid_raw"][q] = rrf(raw_lists)[:K]

        parsed = None
        if model:
            ck = _key("parse", q)
            if ck in cache:
                parsed = cache[ck]
            elif consecutive_errors < 3:
                try:
                    parsed = parse_query(model, q, job_levels)
                    cache[ck] = parsed
                    consecutive_errors = 0
                except llm.CallCapReached as e:              # stop calling, keep everything else
                    failures.append(str(e))
                    consecutive_errors = 3
                except Exception as e:                       # recorded and reported, never hidden
                    consecutive_errors += 1
                    failures.append(f"parse failed: {q[:60]!r}: {e}")
        if parsed is None:
            for c in ("multiquery_hybrid", "multiquery_xenc", "multiquery_llm", "multiquery_llm_fused"):
                preds[c][q] = preds["hybrid_raw"][q]
            continue
        parsed_all[q] = parsed

        lists = list(raw_lists)
        for sq in parsed["search_queries"]:
            lists += [retr.dense(sq, 30), retr.sparse(sq, 30)]
        pool_ids = rrf(lists)[:POOL]
        pool = [by_id[i] for i in pool_ids]
        preds["multiquery_hybrid"][q] = pool_ids[:K]
        preds["multiquery_xenc"][q] = xenc.rank(condensed(parsed), pool, K)

        rk = _key("rerank", q)
        if rk in cache:
            preds["multiquery_llm"][q] = cache[rk]
        elif consecutive_errors < 3:
            try:
                preds["multiquery_llm"][q] = llm_rerank(model, q, parsed, pool, K)
                cache[rk] = preds["multiquery_llm"][q]
                consecutive_errors = 0
            except llm.CallCapReached as e:
                failures.append(str(e))
                consecutive_errors = 3
                preds["multiquery_llm"][q] = pool_ids[:K]
            except Exception as e:
                consecutive_errors += 1
                failures.append(f"rerank failed: {q[:60]!r}: {e}")
                preds["multiquery_llm"][q] = pool_ids[:K]
        else:
            preds["multiquery_llm"][q] = pool_ids[:K]
        # LLM order fused with the retrieval order: items both agree on rise, LLM-only outliers are damped
        preds["multiquery_llm_fused"][q] = rrf([preds["multiquery_llm"][q], pool_ids])[:K]
        cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")

    # ---- metrics on the labelled queries ----
    metrics = {"ceiling_recall@10": sum(ceiling_recall(g, ids) for g in labels.values()) / len(labels)}
    for c in CONFIGS:
        rows = []
        for q, gold in labels.items():
            if q not in preds[c]:
                continue
            p = preds[c][q]
            rows.append({"query": q[:70], "recall@10": recall_at_k(p, gold), "ap@10": ap_at_k(p, gold)})
        if rows:
            metrics[c] = {
                "n": len(rows),
                "mean_recall@10": sum(r["recall@10"] for r in rows) / len(rows),
                "map@10": sum(r["ap@10"] for r in rows) / len(rows),
                "per_query": rows,
            }

    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    (out / "predictions.json").write_text(json.dumps(preds, indent=1), encoding="utf-8")
    (out / "parsed_queries.json").write_text(json.dumps(parsed_all, indent=1, ensure_ascii=False),
                                             encoding="utf-8")

    with open(out / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Query", "Assessment_url"])
        for q in test_queries:
            for i in preds[FINAL].get(q, []):
                w.writerow([q, by_id[i]["url"]])

    lines = ["# v2 evaluation", "",
             f"Labelled queries: {len(labels)} · test queries: {len(test_queries)} · catalogue: {len(catalog)}",
             f"Ceiling Mean Recall@10 (relevant items present in the catalogue): "
             f"**{metrics['ceiling_recall@10']:.3f}**", "",
             "| configuration | n | Mean Recall@10 | MAP@10 |", "|---|---|---|---|"]
    for c in CONFIGS:
        if c in metrics:
            m = metrics[c]
            lines.append(f"| {c} | {m['n']} | {m['mean_recall@10']:.3f} | {m['map@10']:.3f} |")
    lines += ["", "## Per query (Recall@10)", "",
              "| query | relevant | in catalogue | " + " | ".join(c for c in CONFIGS if c in metrics) + " |",
              "|---|---|---|" + "---|" * sum(1 for c in CONFIGS if c in metrics)]
    for q, gold in labels.items():
        cells = []
        for c in CONFIGS:
            if c in metrics:
                cells.append(f"{recall_at_k(preds[c][q], gold):.2f}" if q in preds[c] else "–")
        lines.append(f"| {q[:60].replace('|', '/')} | {len(gold)} | {len(set(gold) & ids)} | "
                     + " | ".join(cells) + " |")
    # ---- per-query traces: what was asked, what was parsed, what each system returned ----
    tr = ["# Per-query traces (labelled queries)", "",
          "Legend: ✓ relevant and returned by the final system · ✗ relevant but missed · "
          "∅ relevant but not in the catalogue (unreachable)", ""]
    for q, gold in labels.items():
        final = preds[FINAL].get(q, [])
        tr += [f"## {q[:90]}", "", f"Query length: {len(q)} characters", ""]
        if q in parsed_all:
            p = parsed_all[q]
            tr += [f"Parsed: role = {p['role']!r}; levels = {p['job_levels']}; "
                   f"time limit = {p['max_duration_minutes']}",
                   "Needs: " + "; ".join(f"{n['what']} ({n['test_type']}, p{n['priority']})" for n in p["needs"]),
                   "Search queries: " + " | ".join(p["search_queries"]), ""]
        tr.append("Relevant:")
        for g in gold:
            mark = "∅" if g not in ids else ("✓" if g in final else "✗")
            name = by_id[g]["name"] if g in by_id else g
            types = "".join(by_id[g]["type_codes"]) if g in by_id else "?"
            tr.append(f"- {mark} {name} [{types}]")
        for c in ("hybrid_raw", FINAL):
            got = preds[c].get(q, [])
            tr.append("")
            tr.append(f"{c}: " + "; ".join(
                f"{'**' if i in gold else ''}{by_id[i]['name']}{'**' if i in gold else ''}" for i in got))
        tr.append("")
    (out / "traces.md").write_text("\n".join(tr) + "\n", encoding="utf-8")

    lines += ["", f"LLM spend: {llm.spend_line()}"]
    if failures:
        lines += ["", "## Failures", *[f"- {x}" for x in failures]]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
