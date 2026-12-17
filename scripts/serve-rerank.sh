#!/usr/bin/env bash
# Start the local reranking server (Qwen3-Reranker-0.6B, llama.cpp b13385, Metal).
# Endpoint: http://127.0.0.1:18522/v1/rerank
#   razorkb search "..." --deep --embed-url http://127.0.0.1:18521 --rerank-url http://127.0.0.1:18522
# Alternative: bge-reranker-v2-m3-Q8_0.gguf via RAZORKB_RERANK_GGUF (see bench/embeddings.md).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/.tools/llama.cpp-b13385/llama-b13385/llama-server"
MODEL="${RAZORKB_RERANK_GGUF:-$ROOT/.tools/models/embed/qwen3-reranker-0.6b-q8_0.gguf}"
PORT="${RAZORKB_RERANK_PORT:-18522}"

for f in "$BIN" "$MODEL"; do
  [[ -e "$f" ]] || { echo "missing: $f (see bench/embeddings.md)" >&2; exit 1; }
done

exec "$BIN" --model "$MODEL" --reranking --pooling rank -ngl 99 -c 8192 -b 2048 -ub 2048 \
  --host 127.0.0.1 --port "$PORT"
