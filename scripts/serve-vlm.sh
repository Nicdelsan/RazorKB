#!/usr/bin/env bash
# Start the local vision-language server for figure understanding (Qwen3-VL, llama.cpp b13385, Metal).
# Endpoint: http://127.0.0.1:18531/v1/chat/completions   (OpenAI-style, images as data: URLs)
#   RAZORKB_VLM_SIZE=4b|8b   (default 4b)         RAZORKB_VLM_PORT   (default 18531)
#   RAZORKB_VLM_GGUF / RAZORKB_VLM_MMPROJ override the files (any llama.cpp-supported VLM + its mmproj).
# Binds to 127.0.0.1 only: figures from your papers never leave the machine.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/.tools/llama.cpp-b13385/llama-b13385/llama-server"
SIZE="${RAZORKB_VLM_SIZE:-4b}"
DIR="$ROOT/.tools/models/qwen3-vl"
UP="$(echo "$SIZE" | tr '[:lower:]' '[:upper:]')"
MODEL="${RAZORKB_VLM_GGUF:-$DIR/Qwen3VL-$UP-Instruct-Q8_0.gguf}"
MMPROJ="${RAZORKB_VLM_MMPROJ:-$DIR/mmproj-Qwen3VL-$UP-Instruct-F16.gguf}"
PORT="${RAZORKB_VLM_PORT:-18531}"

for f in "$BIN" "$MODEL" "$MMPROJ"; do
  [[ -e "$f" ]] || { echo "missing: $f (see bench/figures.md)" >&2; exit 1; }
done

# one slot: fastest on this machine for the OCR model, and figure extraction is a background job anyway
exec "$BIN" --model "$MODEL" --mmproj "$MMPROJ" -ngl 99 -c 8192 -np 1 --jinja \
  --host 127.0.0.1 --port "$PORT"
