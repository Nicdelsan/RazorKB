# RazorKB

A fast, local knowledge base for scientific PDFs and notes. Drop papers in a folder, digest them once,
then search text **and equations** with exact citations (paper, page, section) — from the command line
or from an AI agent over MCP.

Status: **Milestone 1 (ingest + search) works.** Figures/plot meaning, the knowledge graph and
embeddings are next. See `.claude/prds/razorkb.prd.md` for the product requirements.

## Use

```bash
cargo build --release                       # needs Rust (rustup)

# 1. digest a folder (PDFs + .md/.txt notes); unchanged files are skipped on re-runs
razorkb ingest ~/papers --parsed-dir ~/parsed      # PDFs from precomputed MiniCPM-OCR JSON
razorkb ingest ~/papers --ocr-minicpm              # or run the OCR now (server: scripts/serve-ocr.sh)

# 2. search (LaTeX-aware: alpha_L finds \alpha_{\mathrm{L}} and α_L)
cd ~/papers
razorkb search "heat diffusion" -k 5
razorkb search "alpha_L" --equations --json
razorkb show e55                             # full item by reference (c = chunk, e = equation)
razorkb stats
```

The database lives in `<folder>/.razorkb/kb.sqlite` (override with `--db` or `RAZORKB_DB`).

### For AI agents (MCP)

```bash
claude mcp add razorkb -- razorkb-mcp --db ~/papers/.razorkb/kb.sqlite
```

Tools: `search`, `get` (by `c12` / `e5`), `get_source`, `list_documents`. Every result is cited.

## How it works

`scan` (BLAKE3 hash cache) → `parse` (MiniCPM-OCR layout JSON or Markdown) → `chunk` (section-aware;
equations are atomic and keep their surrounding text) → `store` (SQLite + FTS5/BM25 over LaTeX-aware
tokens). One file, no server. Layout: `crates/core` (library), `crates/cli` (`razorkb`),
`crates/mcp` (`razorkb-mcp`), `bench/` (measurement scripts), `scripts/` (local OCR server).

## Measured so far (5 CFD papers, Apple M5 Pro)

| | |
|---|---|
| Ingest 5 papers from parsed JSON | 0.43 s (re-run, all cached: 12 ms) |
| Search latency (process start included) | ~3 ms |
| "Where did I read X?" — right paper+page on top / top 3 / top 10 (21 queries, keyword search only) | 76% / 86% / 100% |
| OCR of full PDFs (MiniCPM-OCR 1.0, Metal) | ~7 s/page |
| Equation accuracy: SDK reading / 300-DPI re-read (50 reviewed equations) | 92% / 96% |

Method, caveats and the OCR/Jev experiments are in `bench/spike-minicpm-ocr.md`.

## Develop

```bash
cargo test --workspace      # 137 tests; the real-papers test skips itself when bench/parsed is absent
cargo clippy --workspace --all-targets
```

Your papers, parsed output and review labels (`bench/papers`, `bench/parsed`, `bench/gold`) are
gitignored by design: they reveal the reading list and quote copyrighted material.
