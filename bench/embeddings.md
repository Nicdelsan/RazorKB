# Embedding evaluation (local models, llama.cpp Metal)

Date: 2026-12-17 · Machine: Apple M5 Pro 48 GB · Script: `bench/scripts/embed_eval.py`
Corpus: 5 CFD papers (225 chunks) · Queries: the 21 reviewed "where did I read X?" questions.
Correct = right paper and the chunk's page span contains the expected page.

## Models (all GGUF Q8_0, served by llama.cpp b13385 `--embedding`)
| Model | Size | License | Dim | Context | Embed 225 chunks | Query |
|---|---|---|---|---|---|---|
| bge-small-en-v1.5 | 37 MB | MIT | 384 | 512 | 1.3 s | 3 ms |
| nomic-embed-text-v1.5 | 146 MB | Apache-2.0 | 768 | 2048+ | 2.1 s | 5 ms |
| Qwen3-Embedding-0.6B | 639 MB | Apache-2.0 | 1024 | 32k | 5.5 s | 12 ms |
| bge-m3 | 635 MB | MIT | 1024 | 8k | 5.3 s | 11 ms |

bge-small had to truncate 38 of 225 chunks (LaTeX-heavy chunks reach 527-636 tokens against a 512 limit);
the others truncated none. Query/document prefixes follow each model's convention.

## Results (R@k = right paper+page within top k; MRR over 21 queries)
| Method | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| **BM25 (keyword, current default)** | 0.76 | 0.86 | 0.90 | 1.00 | 0.84 |
| dense only: bge-small / nomic / qwen3 / bge-m3 | 0.52 / 0.57 / 0.62 / 0.52 | 0.71 / 0.67 / 0.62 / 0.71 | 0.81 / 0.76 / 0.76 / 0.81 | 0.81 / 0.90 / 0.86 / 0.90 | 0.63 / 0.67 / 0.67 / 0.64 |
| hybrid, equal-weight RRF (nomic) | 0.76 | 0.81 | 0.90 | 1.00 | 0.81 |
| hybrid, BM25 weighted 3x (nomic) | 0.76 | 0.86 | 0.95 | 1.00 | 0.84 |
| hybrid, BM25 weighted 3x (bge-m3) | 0.76 | 0.90 | 0.95 | 1.00 | 0.85 |

## Findings
1. **Dense retrieval alone is clearly worse than keyword search** on this set, for every model.
2. **Hybrid does not meaningfully beat BM25**: the best variants gain one query out of 21 (inside the noise).
   Equal-weight fusion slightly hurts. Hybrid fixes some BM25 misses (queries whose wording differs from the
   paper's) but breaks others BM25 already had right.
3. **Embedding is cheap** (6-24 ms/chunk): a day's ~15 papers is under 20 s, negligible next to OCR.
4. Small-context models lose text on LaTeX-heavy chunks; prefer >= 2k context.
5. Among the small models, nomic-embed-text-v1.5 is the best size/speed/quality trade-off (4x smaller and 2.5x
   faster than bge-m3, within one query of it). Among all models tested, Qwen3-Embedding-8B is the most accurate.

## Qwen3-Embedding by size (same index, queries and prompt)
| Model (Q8_0) | Dim | Embed 225 chunks | Query | Dense R@1 / R@3 / R@10 / MRR | Hybrid BM25x3 R@1 / R@3 / R@5 / MRR |
|---|---|---|---|---|---|
| 0.6B | 1024 | 5.4 s (24 ms/chunk) | 12 ms | 0.62 / 0.62 / 0.86 / 0.67 | 0.67 / 0.86 / 0.90 / 0.77 |
| 4B | 2560 | 30 s (134 ms/chunk) | 54 ms | 0.57 / 0.76 / 0.86 / 0.70 | 0.76 / 0.86 / 0.95 / 0.83 |
| **8B** | 4096 | 55 s (245 ms/chunk) | 86 ms | **0.67 / 0.81 / 0.95 / 0.75** | **0.81 / 0.90 / 0.95 / 0.87** |
| BM25 alone (reference) | | | | | 0.76 / 0.86 / 0.90 / 0.84 |

Quality rises with size: dense MRR 0.67 -> 0.70 -> 0.75, and only the 8B hybrid beats BM25 at rank 1 (+1 query:
16 -> 17 of 21) and rank 3. Cost: ~10x slower than 0.6B; a day's ~700 chunks would take ~3 min with the 8B
(vs ~12 s for nomic), ~12% on top of OCR time; ~8 GB of memory while embedding. The gains are still within
noise at n=21 and the fusion weight was explored on the same queries.

## 50-query evaluation: embeddings, rerankers and blends (`bench/scripts/retrieval_eval.py`)
Queries: the original 21 + 29 new (11 exact-name, 14 paraphrase, 4 concept; written to include hard
paraphrases, unreviewed by the user). Rerankers read the top 30 candidates per query.
EmbeddingGemma-2 (ggml-org, Apache-2.0, 310 MB) and the two rerankers were added; Arctic-embed-l-v2 could not be
run (the only GGUF is a community conversion with architecture `xlmr`, unsupported by llama.cpp b13385).

| Method | R@1 | R@3 | R@5 | R@10 | MRR | Cost |
|---|---|---|---|---|---|---|
| BM25 | 0.68 | 0.82 | 0.86 | 0.92 | 0.77 | ~3 ms |
| dense: nomic / gemma-2 / qwen3-0.6b / bge-m3 / qwen3-8b | 0.52 / 0.48 / 0.58 / 0.52 / 0.64 | | | | 0.62 / 0.63 / 0.66 / 0.62 / 0.74 | |
| hybrid (BM25 x3): nomic / gemma-2 / qwen3-0.6b / bge-m3 / qwen3-8b | 0.72 / 0.70 / 0.64 / 0.66 / 0.74 | | | | 0.80 / 0.79 / 0.74 / 0.77 / 0.82 | embed 2-55 s per 225 chunks |
| BM25 > bge-reranker-v2-m3 | 0.76 | 0.90 | 0.92 | 0.96 | 0.83 | 0.8 s/query |
| BM25 > Qwen3-Reranker-0.6B | 0.74 | 0.92 | 0.96 | 0.96 | 0.83 | 1.0 s/query |
| hybrid (small embedding) > bge-reranker | 0.78 | 0.92 | 0.92 | 0.98 | 0.84 | + embeddings |
| hybrid (small embedding) > Qwen3-Reranker | 0.76 | 0.94 | 0.98 | 0.98 | 0.85 | + embeddings |

By query type, R@1 (BM25 -> hybrid+Qwen3-reranker): paraphrase 0.36 -> 0.86, concept 0.75 -> 1.00, exact 0.91 -> 0.91,
original (keyword-friendly) 0.76 -> 0.57. By measured word overlap with the evidence: low overlap 0.38 -> 0.75,
high overlap 0.94 -> 0.76.

Findings:
1. **A small reranker gives a bigger gain than a bigger embedding model.** BM25 + reranker (no embeddings at all)
   reaches MRR 0.83, above the best embedding-only hybrid (Qwen3-8B, 0.82).
2. **Once a reranker is present the embedding model barely matters**: every embedding model (nomic, EmbeddingGemma-2,
   Qwen3-0.6B, bge-m3, Qwen3-8B) gives the same reranked MRR (0.84 with bge, 0.83-0.85 with Qwen3). The 8B buys nothing there.
3. **Rerankers rescue paraphrase and low-overlap queries but can override a correct keyword hit**
   (keyword-friendly queries fall from R@1 0.76 to 0.57-0.71). Blending the reranker order with the first-stage
   order restores those queries (0.57 -> 0.81) and gives the paraphrase gain back (0.79 -> 0.50): no net improvement
   (MRR 0.79-0.83 vs 0.84-0.85 unblended). The trade-off is real, so keyword search stays the fast default and
   reranked search is an explicit deeper mode.
4. Dense-only is worse than BM25 for every model; EmbeddingGemma-2 was the best small hybrid partner on
   paraphrases (R@1 0.57) and perfect on exact-name queries (1.00).
5. Qwen3-Reranker-0.6B has the best top-5 (0.98) and paraphrase R@1 (0.86); bge-reranker is more conservative on
   keyword-friendly queries (0.71 vs 0.57).

## Rust implementation check (the shipped `razorkb` binary on the real index)
The decision was implemented in Rust (`search --deep`, `embed`, `related`; EmbeddingGemma-2 + Qwen3-Reranker-0.6B,
BM25 weight 3, 30 candidates) and scored with `bench/scripts/score_retrieval.py --all-queries` on the same 50 queries.
It reproduces the Python experiment exactly:

| Mode (chunks, 50 queries) | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| keyword search (BM25) | 0.68 | 0.82 | 0.86 | 0.92 |
| `--deep` hybrid, no reranker | 0.70 | 0.84 | 0.92 | 0.94 |
| `--deep` + Qwen3-Reranker-0.6B (MRR 0.85) | 0.76 | 0.94 | 0.98 | 0.98 |

Timings (Apple M5 Pro): embed 225 chunks 3.4 s; deep query 0.98 s (query embedding + hybrid + rerank of 30);
`related` lookup 4 ms. Default model: EmbeddingGemma-2 (English-only corpus confirmed by the user).

## Caveats
21+29 queries, one corpus of 5 papers (225 chunks), all queries written by the assistant and unreviewed by the user (they reuse
the papers' technical vocabulary, which favours keyword search). Dense retrieval typically gains more on larger
corpora and on true semantic questions; this set cannot show that. Fusion weights were explored on the same 21
queries, so the hybrid numbers are optimistic.

## Implication
Keep BM25 as the default search. Embeddings are still needed for a different job: **similarity between stored
passages** (related-passage navigation and graph edges), which needs no query-time model because stored vectors
are compared with each other. That job has no gold set yet.

## Figures (caption + citation linking), 5 CFD papers

66 figures stored. Per paper: 15 / 12 / 14 / 23 / 2. Numbering is complete and unique in the
three well-parsed papers; every captioned figure is linked to at least one citing passage (see
`figure_refs`), panels cited as `Fig. 2.a`, `2(b)`, `Figs. 3 and 4` resolve. Weak spots: the 1970 scan (Mikic) yields one
figure with an empty caption ("FIG. 2.") because the OCR dropped the text; 3 uncaptioned images (page 1, 1 and 3 of three papers; not inspected) are kept without a number.
