# SHL Assessment Recommender

Given a job description or a plain-English hiring need, recommend up to 10 assessments from SHL's catalogue of
individual tests, covering every skill the role needs.

This started as SHL's Generative AI take-home (November 2025). **v1** is the original submission. **v2** (November
2026) is a rebuild after a post-mortem of why v1 scored low: **Mean Recall@10 0.15 → 0.38**, MAP@10 0.07 → 0.27,
on SHL's 10 labelled queries.

## Results

Mean Recall@10 and MAP@10 on the 10 labelled queries, matching assessments by catalogue slug:

| System | Recall@10 | MAP@10 |
|---|---|---|
| v1: embeddings + hand-weighted keyword re-ranking (Nov 2025) | 0.151 | 0.072 |
| Dense retrieval only (BGE-base) | 0.246 | 0.143 |
| Hybrid: BM25 + BGE, Reciprocal Rank Fusion | 0.296 | 0.173 |
| + LLM query parsing → one search per need (multi-query) | 0.371 | 0.154 |
| + cross-encoder re-ranking (bge-reranker-base) | 0.314 | 0.189 |
| + LLM re-ranking | 0.377 | 0.246 |
| **+ LLM re-ranking fused with retrieval order (v2)** | **0.377** | **0.268** |
| *Ceiling: relevant items that exist in the catalogue* | *0.798* | |

Rows from "multi-query" down are run **p2**. Read the numbers with these caveats:
- **Only 10 labelled queries.** One query moving changes the mean by up to 0.1, so treat differences under about
  0.05 as noise.
- **p1 vs p2.** Run [p1](runs/p1/summary.md) used the prompts exactly as first written: LLM re-ranking scored
  0.329 / 0.248. I then read p1's traces, saw two failure patterns (the parser invented generic needs; the
  re-ranker took one test per need instead of several for an explicitly named skill), and revised the prompts
  ([p2](runs/p2/summary.md)). p2 is tuned on the same 10 queries, so its gain over p1 is optimistic.
- **The ceiling is 0.80, not 1.0.** 11 of the 51 distinct labelled assessments are pre-packaged job solutions,
  which the brief said to exclude, so no brief-compliant system can return them.
- The cross-encoder hurt recall: it scores each test against a one-line summary of the request, which favours
  generic tests over the specific skills named.

Test-set predictions (9 unlabelled queries) are in [runs/p2/test_predictions.csv](runs/p2/test_predictions.csv).
Total LLM cost for both evaluation runs: about $0.08 (Gemini 3.1 Flash-Lite, 38 calls per run).

## How v2 works

```
Query or job description
  │
  ├─ LLM query parsing (Gemini 3.1 Flash-Lite, JSON):
  │    role, job levels, time limit, needs [{skill/trait, SHL test type, priority}],
  │    3–8 short search queries written like catalogue entries (boilerplate ignored)
  │
  ├─ Multi-query hybrid retrieval over 377 assessments:
  │    for the raw query and each search query: BM25 + BGE-base embeddings,
  │    all lists fused with Reciprocal Rank Fusion → 60 candidates
  │
  ├─ LLM re-ranking: picks and orders 10, explicitly named skills first
  │    (several tests per named skill when they exist), then remaining essential needs
  │
  └─ Final order = RRF(LLM order, retrieval order): agreement rises, LLM outliers are damped
```

Why each step exists (from the v1 post-mortem and the traces):
- **Parsing** fixes long job descriptions: plain dense and hybrid retrieval scored 0 on SHL's own 3,100-character
  QA engineer JD because company boilerplate ("assessment", "people science") pulled in assessment-centre
  products; with parsing, the needs become JavaScript, Selenium, SQL and manual testing.
- **One search per need** fixes multi-domain requests: "Java developer who collaborates with business teams"
  returned ten Java tests and no communication test until each need got its own search.
- **Hybrid retrieval** catches exact tool names (BM25) and paraphrases (embeddings).
- **Slug matching** fixes an evaluation bug in v1: SHL's labels mix `shl.com/products/...` and
  `shl.com/solutions/products/...` URLs for the same assessment, so comparing full URLs undercounted hits.

Every run writes per-query **traces** ([example](runs/p2/traces.md)): the parsed needs and search queries, each
relevant assessment marked found / missed / not in the catalogue, and what each configuration returned.

## v1 post-mortem (Nov 2025 submission)

v1 embedded assessments with Gemini, searched FAISS, then re-ranked with hand-set weights: embedding similarity ×
0.2 but +0.5 per keyword found in a test's name, plus skill, domain, test-type and duration terms, then filled
technical/behavioural quotas. Why it scored 0.15:
1. Keyword boosts dominated, so relevant tests with different names (e.g. the Automata coding simulations) sank.
2. Whole job descriptions were embedded as one query, so boilerplate blurred them.
3. Weights were tuned and evaluated on the same 10 queries, with no traces to show why a change helped.
4. The quota step filled slots with weak matches.
5. The evaluator compared full URLs (see slug matching above).

The v1 code is kept in `src/` for reference.

## Repository layout

| Path | What it is |
|---|---|
| `v2/catalog.py` | Catalogue, labels and queries; slug-based ids |
| `v2/retrieval.py` | BM25, BGE embeddings, Reciprocal Rank Fusion |
| `v2/query_parser.py` | LLM query parsing prompt and output validation |
| `v2/rerank.py` | LLM re-ranker and cross-encoder |
| `v2/recommender.py`, `v2/api.py` | The v2 pipeline as a FastAPI service |
| `v2/run_eval.py` | All configurations, metrics, traces, test predictions, spend report |
| `runs/p1`, `runs/p2` | Recorded evaluation runs |
| `data/assignment/` | SHL's labelled and test queries, v1 predictions |
| `data/raw/` | Crawled catalogue (377 individual tests) |
| `src/`, `evaluate.py`, `frontend/` | v1 (original submission) |
| `.github/workflows/eval-v2.yml` | Unit tests + evaluation on GitHub Actions (manual trigger, capped LLM calls) |

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-v2.txt
export GEMINI_API_KEY=...                 # optional: without it the API falls back to hybrid retrieval
uvicorn v2.api:app --port 8000            # GET /health, POST /recommend {"query": "..."}
python -m v2.run_eval                     # full evaluation (about 38 LLM calls, hard cap 60)
python -m pytest -q tests_v2
```

## What I'd do next

- Report results with and without pre-packaged solutions in the catalogue, since SHL's labels include them.
- More labelled queries (even 30–50) before any further prompt changes, with a held-out split.
- Use the parsed time limit as a filter where the request clearly means per-test duration.
