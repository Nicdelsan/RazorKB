# Spike: MiniCPM-OCR 1.0 on Apple Silicon (llama.cpp)

Date: 2026-12-16 · Machine: Apple M5 Pro, 48 GB · Scope: single-region recognition only
(no layout model / SDK yet, no Jev yet). Source: <https://github.com/OpenBMB/MiniCPM-OCR>

## Setup (reproducible)
- llama.cpp **b11901** official `llama-b11901-bin-macos-arm64.tar.gz`, SHA-256 verified
  (`dde35fc0…ce79c`), extracted to `.tools/llama.cpp-b11901/` (gitignored). No build, no cmake needed.
- Three GGUF files from Hugging Face into `.tools/models/MiniCPM-OCR-1.0-gguf/`, SHA-256 checked
  against the `lfs.sha256` values from the HF API: main Q8_0 (812 MB), mmproj F16 (901 MB),
  DSpark draft Q8_0 (327 MB).
- Start: `scripts/serve-ocr.sh` → OpenAI-compatible endpoint on `127.0.0.1:18499`.
- Request: image as base64 `image_url` + prompt (`Formula Recognition:`, `Text Recognition:`,
  `Table Recognition:`, `Chart to Table:`), `temperature=0.01, top_p=0.001, top_k=1`.

## Results (Mikić 1970, p.3, regions cropped by hand)
| Region | Result | Latency |
|---|---|---|
| Eq. (1) continuity | correct, incl. `\tag{1}` | 0.86 s (first call, warm-up) |
| `u_{r=R} = dR/dt` | correct | 0.28 s |
| Eq. (2) at **150 DPI**, tight crop | **exponent dropped** (`R/r` instead of printed `R²/r`) | 0.34 s |
| Eq. (2) at **300 DPI**, tight or wide crop | correct (`\frac{R^{2}}{r}`) | — |
| K.E. integral (limits, nested brackets) | correct at 150 and 300 DPI | 0.47 s |
| Text paragraph (two-column crop) | correct, inline math as `\( R_{c} \)` | 0.38 s |
| Schematic with `Chart to Table:` (probe) | garbled/mislabelled (`(g)` for `(a)`), not meaningful | 0.93 s |

DSpark draft acceptance: 0.25–0.96 depending on content (high on LaTeX, low on the garbled table).

## Findings
1. **Speed is not a problem**: 0.3–0.9 s per region, ~1,650 prompt tok/s, 170–540 gen tok/s on Metal.
2. **Silent errors depend on render resolution/crop.** The same equation was wrong at 150 DPI and
   right at 300 DPI. Pipeline must render ≥300 DPI; consider reading each equation at two
   resolutions and flagging disagreement. This is exactly the failure the PRD lists as the top risk.
3. **Eq. (2) as printed in the paper reads `R²/r` while the K.E. integral uses `(R/r)²`.** Continuity
   gives `(R/r)²`, so the 1970 paper itself may contain a typo — worth a manual check; the model
   transcribed what is printed at 300 DPI.
4. **"Chart to Table" is not a plot-meaning solution** and misbehaves on schematics. Milestone 2 needs
   a vision-language model (local or cloud) for interpretation. Not yet tested on real data plots.
5. Not yet tested: layout detection (PP-DocLayoutV4 via PaddleX), full-page flow, Jev scoring on
   Metal, the other four papers, throughput over a whole paper.

## Next experiments
- Run the SDK/layout pipeline on all five papers; measure s/page and equation accuracy against a gold set.
- Does a low Jev score predict the 150-DPI-style errors? (gate for cloud escalation)
- Real data plots (contours, residuals, log axes) with `Chart to Table:` vs a general VLM.
