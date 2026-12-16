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
5. Not yet tested: Jev scoring on Metal; accuracy against a labelled gold set (all checks so far
   were by eye on a few regions).

## Full pipeline run (SDK 1.0.6, CPU layout, 5 papers)
Setup: `.tools/venv-sdk` (Python 3.12; `minicpm-ocr[all]==1.0.6`, `paddlepaddle==3.2.1`,
`paddlex==3.8.0`, `pypdfium2`), `minicpmvocr parse --device cpu --backend llamacpp --json`.
Layout model PP-DocLayoutV4 downloads once from the official Paddle URL.

| Measure | Result |
|---|---|
| Pages / papers | 67 pages, 5 papers (10–17 pages each), 0 failed pages, 0 failed blocks |
| Wall time | 483 s total = **7.2 s/page** (≈16–24 min for 10–15 papers of this size) |
| Layout detection | ~0.7 s/page on CPU; **recognition is the bottleneck** |
| Server slots | 1 slot: 64–66 s for the 10-page paper (1 or 2 workers, no difference); 4 slots: 103 s (**slower**) |
| Determinism | byte-identical Markdown across runs and worker counts (good for caching) |
| Blocks found | 135 display equations (+113 equation numbers), 22 tables, 31 charts, 172 figure titles, 158 references, 66+11 images |

Automatic layout fixed the cropping problem: on Mikić p.3, Eq. (2) came out right (`R^{2}`) with no
hand-picked crop, and each block has a label and bounding box (good for provenance).

Problems seen:
- **Reading-order/column merge** on Mikić p.3: a left-column line and a right-column line were
  joined into one text block ("Consider a growth of a spherical bubble obtains liquid velocity…").
- **77 image blocks have status `skipped_no_vlm`**: figures/schematics get no description at all.
  The status name suggests the SDK has an optional VLM hook that is unconfigured (not yet read).
- **`chart` blocks are unreliable on CFD plots.** Checked one by eye (paper 1, p.7: two panels of
  pressure vs X/D, three curves each). Output table kept axis labels and the 500 kPa start, then
  filled zeros: no recovery to ~170 kPa, curves conflated. Simple 2-column time series looked
  plausible; a diagram came back as a one-cell natural-language description; a phase-diagram-like
  figure was garbled. No physical meaning is produced in any case.

## Gold-set baseline: equations (50, human-reviewed, full pipeline at 300 DPI)
Sampled evenly short→long over the 5 papers; reviewed against page crops. Scored with
`bench/scripts/score_equations.py`.

| Measure | Result |
|---|---|
| Exact match | **42/50 = 84%** |
| Match ignoring spacing macros and trailing punctuation | 43/50 = 86% |
| Mean character error rate | 0.018 |
| Differences that change meaning (manual classification) | **4/50 = 8%** (95% Wilson CI ≈ 3–19%) |
| Style-only differences (upright vs italic, `\text{}` spacing) | 3/50 = 6% |

The 4 meaning errors are all small notation details, not garbled math: a stray superscript marker,
a missing bold-vector marker (vector read as scalar), a missing over-dot (rate read as quantity),
and a subscript attached to the wrong group. They are easy for a human to miss and matter in CFD.
By length (not-normalized-equal): short 3/26, medium 1/16, long 3/8 — long equations are worse but
the sample is small. No "bad crop" cases: automatic layout cropping was clean on all 50.

Caveats: 50 equations from 5 papers in one subfield; one reviewer; gold started from the OCR draft,
so anchoring may hide some errors (review was by comparing to the crop). The 8% meaning-error figure
rests on my classification of 7 differences, not an automated test.

Queries: 21 drafted, all kept unchanged by the reviewer. They are paraphrased but written by me,
so phrasing may differ from how you search. Retrieval scoring waits for the search pipeline.

## Implications for the plan
- Ingestion (Milestone 1) can use this stack: speed is acceptable for the stated volume, output is
  deterministic and structured. Keep 1 server slot, render ≥300 DPI, store per-block bbox.
- Equation accuracy still needs a labelled gold set and a Jev (or two-resolution) check.
- Figure meaning (Milestone 2) needs a separate vision-language step; do not rely on `Chart to Table`
  for numbers. Treat its output as unverified.

## Next experiments
- Gold set from these 5 papers: ~50 equations, ~20 figures with meaning, ~20 "where did I read X" queries.
- Does a low Jev score predict 150-DPI-style equation errors? (gate for cloud escalation)
- VLM candidates for figure meaning on the 31 chart + 66 image blocks (local vs cloud).
- Fix/measure column-merge errors on two-column papers.
