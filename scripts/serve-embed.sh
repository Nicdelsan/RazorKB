#!/usr/bin/env bash
# Start the local embedding server (EmbeddingGemma-2, llama.cpp b13385, Metal).
# Endpoint: http://127.0.0.1:18521/v1/embeddings
#   razorkb ingest ~/papers --embed-url http://127.0.0.1:18521 ...
# Model files live in .tools/models/embed/ (see bench/embeddings.md for sizes, licenses and alternatives).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/.tools/llama.cpp-b13385/llama-b13385/llama-server"
MODEL="${RAZORKB_EMBED_GGUF:-$ROOT/.tools/models/embed/embeddinggemma-2-Q8_0.gguf}"
PORT="${RAZORKB_EMBED_PORT:-18521}"

for f in "$BIN" "$MODEL"; do
  [[ -e "$f" ]] || { echo "missing: $f (see bench/embeddings.md)" >&2; exit 1; }
done

exec "$BIN" --model "$MODEL" --embedding -ngl 99 -c 8192 -b 2048 -ub 2048 \
  --host 127.0.0.1 --port "$PORT"
