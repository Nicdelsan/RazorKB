#!/usr/bin/env bash
# Start the local MiniCPM-OCR 1.0 recognition server (llama.cpp b11901, Metal, DSpark).
# Assets live in .tools/ (gitignored); see bench/spike-minicpm-ocr.md for how they were installed.
# Endpoint: http://127.0.0.1:18499/v1/chat/completions  (model name: minicpm-ocr)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/.tools/llama.cpp-b11901/llama-b11901/llama-server"
M="$ROOT/.tools/models/MiniCPM-OCR-1.0-gguf"
PORT="${RAZORKB_OCR_PORT:-18499}"
# Request slots; llama.cpp splits --ctx-size across slots, so scale it to keep 8192 per slot.
PARALLEL="${RAZORKB_OCR_PARALLEL:-1}"
CTX=$((8192 * PARALLEL))

for f in "$BIN" "$M/MiniCPM-OCR-1_0-Q8_0.gguf" "$M/mmproj-model-f16-4x.gguf" "$M/dspark-MiniCPM-OCR-1_0-Q8_0.gguf"; do
  [[ -e "$f" ]] || { echo "missing: $f (see bench/spike-minicpm-ocr.md)" >&2; exit 1; }
done

exec "$BIN" \
  --model "$M/MiniCPM-OCR-1_0-Q8_0.gguf" \
  --mmproj "$M/mmproj-model-f16-4x.gguf" \
  --model-draft "$M/dspark-MiniCPM-OCR-1_0-Q8_0.gguf" \
  --spec-type draft-dspark --spec-draft-n-max 15 \
  --n-gpu-layers 99 --gpu-layers-draft 99 \
  --flash-attn on --ctx-size "$CTX" --parallel "$PARALLEL" \
  --host 127.0.0.1 --port "$PORT" --alias minicpm-ocr \
  --jinja --reasoning off
