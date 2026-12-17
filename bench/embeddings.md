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

## Caveats
21 queries, one corpus of 5 papers, queries written by the assistant and unedited by the reviewer (they reuse
the papers' technical vocabulary, which favours keyword search). Dense retrieval typically gains more on larger
corpora and on true semantic questions; this set cannot show that. Fusion weights were explored on the same 21
queries, so the hybrid numbers are optimistic.

## Implication
Keep BM25 as the default search. Embeddings are still needed for a different job: **similarity between stored
passages** (related-passage navigation and graph edges), which needs no query-time model because stored vectors
are compared with each other. That job has no gold set yet.
