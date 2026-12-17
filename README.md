# RazorKB

A fast, local knowledge base for scientific PDFs and notes. Drop papers in a folder, digest them once,
then search text **and equations** with exact citations (paper, page, section), find related passages
across papers, and let an AI agent do the same over MCP. Everything runs on your machine.

Status: ingest, keyword search, embeddings, related passages and deep (reranked) search work.
Figures/plot meaning and the knowledge graph are next. See `.claude/prds/razorkb.prd.md`.

## Use

```bash
cargo build --release                       # needs Rust (rustup)

# 1. digest a folder (PDFs + .md/.txt notes); unchanged files are skipped on re-runs
razorkb ingest ~/papers --parsed-dir ~/parsed      # PDFs from precomputed MiniCPM-OCR JSON
razorkb ingest ~/papers --ocr-minicpm              # or run the OCR now (server: scripts/serve-ocr.sh)

# 2. search (LaTeX-aware: alpha_L finds \alpha_{\mathrm{L}} and α_L) -- instant, no model needed
cd ~/papers
razorkb search "heat diffusion" -k 5
razorkb search "alpha_L" --equations --json
razorkb show e55                             # full item by reference (c = chunk, e = equation)
razorkb stats
```

The database lives in `<folder>/.razorkb/kb.sqlite` (override with `--db` or `RAZORKB_DB`).

### Embeddings, related passages, deep search (optional)

```bash
scripts/serve-embed.sh &                     # EmbeddingGemma-2 on 127.0.0.1:18521
scripts/serve-rerank.sh &                    # Qwen3-Reranker-0.6B on 127.0.0.1:18522 (only for --rerank-url)

razorkb embed --embed-url http://127.0.0.1:18521            # embed every chunk (or add --embed-url to `ingest`)
razorkb related c44 -k 5                                    # similar passages across papers; no server needed
razorkb search "why does the sensor still read right with gas pockets present" --deep \
  --embed-url http://127.0.0.1:18521 --rerank-url http://127.0.0.1:18522
```

- **Keyword search stays the default** (~3 ms). `--deep` is for paraphrased questions: embedding-hybrid
  candidates, then a reranker (~1 s per query). If a model server is down it falls back to keyword search.
- Models, prompts and the model that made each vector are stored, so switching models is safe
  (`--embed-model nomic-v1.5`, `qwen3-embedding-8b`, ...). See `bench/embeddings.md` for the comparison.
- Model files go in `.tools/models/embed/` (GGUF; sizes and sources in `bench/embeddings.md`).

### Figures

Every figure is linked to its caption and to the sentences that cite it ("Fig. 3a shows ..."), with page and
bounding box. This is text-only, so it is instant and needs no model; what a figure *means* is whatever the
authors wrote about it.

```sh
razorkb search "radial void fraction profile" --figures   # matches caption and discussion
razorkb show f3                                           # caption, panels cited, every passage that discusses it
```

MCP: `search` with `scope: "figures"`, and `get` with a `f<N>` reference.
Local vision models (reading the plot itself) come later and stay opt-in; cloud is never used unless you say so per figure.

### For AI agents (MCP)

```bash
claude mcp add razorkb -- razorkb-mcp --db ~/papers/.razorkb/kb.sqlite \
  --embed-url http://127.0.0.1:18521 --rerank-url http://127.0.0.1:18522   # model flags optional
```

Tools: `search` (`deep: true` when model servers are configured), `get` (`c12` / `e5`), `related`,
`get_source`, `list_documents`. Every result is cited.

## How it works

`scan` (BLAKE3 hash cache) → `parse` (MiniCPM-OCR layout JSON or Markdown) → `chunk` (section-aware;
equations are atomic and keep their surrounding text) → `store` (SQLite + FTS5/BM25 over LaTeX-aware
tokens, plus per-model chunk embeddings for cosine search). One file; model servers are optional.
Layout: `crates/core` (library), `crates/cli` (`razorkb`), `crates/mcp` (`razorkb-mcp`),
`bench/` (measurement scripts), `scripts/` (local model servers).

## Measured so far (5 CFD papers, Apple M5 Pro)

| | |
|---|---|
| Ingest 5 papers from parsed JSON | 0.43 s (re-run, all cached: 12 ms) |
| Embed 225 chunks (EmbeddingGemma-2) | 3.4 s |
| Keyword search latency (process start included) | ~3 ms |
| `related` lookup | ~4 ms |
| "Where did I read X?" on 50 queries (21 keyword-friendly + 29 deliberately hard paraphrases) | R@1 / R@3 / R@5 |
| ... keyword search (BM25) | 68% / 82% / 86% |
| ... `--deep` hybrid (BM25 + EmbeddingGemma-2) | 70% / 84% / 92% |
| ... `--deep` + Qwen3-Reranker-0.6B (~1 s/query) | 76% / **94%** / **98%** |
| OCR of full PDFs (MiniCPM-OCR 1.0, Metal) | ~7 s/page |
| Equation accuracy: SDK reading / 300-DPI re-read (50 reviewed equations) | 92% / 96% |

The 50 queries were written by the assistant and not yet reviewed by the user, and several are deliberately
hard for keyword search, so treat the deep-search gain as indicative. Methods and caveats:
`bench/spike-minicpm-ocr.md` (OCR, Jev) and `bench/embeddings.md` (embeddings, rerankers).

## Develop

```bash
cargo test --workspace      # 245 tests; end-to-end tests drive the real binaries against a mock model server
cargo clippy --workspace --all-targets
```

Your papers, parsed output and review labels (`bench/papers`, `bench/parsed`, `bench/gold`) are
gitignored by design: they reveal the reading list and quote copyrighted material.
