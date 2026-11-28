# v2 evaluation

Labelled queries: 10 · test queries: 9 · catalogue: 377
Ceiling Mean Recall@10 (relevant items present in the catalogue): **0.798**

| configuration | n | Mean Recall@10 | MAP@10 |
|---|---|---|---|
| v1_original | 10 | 0.151 | 0.072 |
| dense_raw | 10 | 0.246 | 0.143 |
| hybrid_raw | 10 | 0.296 | 0.173 |
| multiquery_hybrid | 10 | 0.371 | 0.154 |
| multiquery_xenc | 10 | 0.314 | 0.189 |
| multiquery_llm | 10 | 0.377 | 0.246 |
| multiquery_llm_fused | 10 | 0.377 | 0.268 |

## Per query (Recall@10)

| query | relevant | in catalogue | v1_original | dense_raw | hybrid_raw | multiquery_hybrid | multiquery_xenc | multiquery_llm | multiquery_llm_fused |
|---|---|---|---|---|---|---|---|---|---|
| I am hiring for Java developers who can also collaborate eff | 5 | 5 | 0.40 | 0.60 | 0.60 | 0.60 | 0.80 | 1.00 | 1.00 |
| I want to hire new graduates for a sales role in my company, | 9 | 5 | 0.11 | 0.22 | 0.22 | 0.11 | 0.11 | 0.33 | 0.33 |
| I am looking for a COO for my company in China and I want to | 6 | 6 | 0.17 | 0.33 | 0.17 | 0.50 | 0.50 | 0.50 | 0.50 |
| KEY RESPONSIBITILES: Manage the sound-scape of the station t | 5 | 5 | 0.20 | 0.40 | 0.40 | 0.20 | 0.40 | 0.40 | 0.40 |
| Content Writer required, expert in English and SEO. | 5 | 5 | 0.00 | 0.60 | 0.80 | 0.80 | 0.40 | 0.60 | 0.60 |
| Find me 1 hour long assesment for the below job at SHL Job D | 9 | 8 | 0.33 | 0.00 | 0.00 | 0.33 | 0.33 | 0.33 | 0.33 |
| ICICI Bank Assistant Admin, Experience required 0-2 years, t | 6 | 2 | 0.00 | 0.00 | 0.17 | 0.17 | 0.00 | 0.00 | 0.00 |
| We're looking for a Marketing Manager who can drive Recro’s  | 5 | 4 | 0.00 | 0.00 | 0.20 | 0.20 | 0.20 | 0.00 | 0.00 |
| Based on the JD below recommend me assessment for the Consul | 5 | 3 | 0.00 | 0.00 | 0.00 | 0.20 | 0.00 | 0.20 | 0.20 |
| I want to hire a Senior Data Analyst with 5 years of experie | 10 | 8 | 0.30 | 0.30 | 0.40 | 0.60 | 0.40 | 0.40 | 0.40 |

LLM spend: 38 calls, 110,125 input + 7,652 output tokens, about $0.0390 at list price (gemini-3.1-flash-lite)
