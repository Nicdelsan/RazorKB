#!/usr/bin/env python3
"""Score equation OCR against the reviewed gold set (stdlib only).

  python3 bench/scripts/score_equations.py                    # score the baseline OCR in the gold file
  python3 bench/scripts/score_equations.py --pred preds.json  # score another pipeline: {"<id>": "<latex>"}

Metrics, per equation (gold = human-reviewed LaTeX; 'bad crop' items are excluded):
  exact       identical strings
  normalized  identical after dropping whitespace, spacing macros (\\, \\; \\: \\! \\ \\quad) and
              trailing . , ;  -- differences that never change meaning
  cer         character edit distance / len(gold), on the normalized strings
Items that are not 'normalized'-equal are listed so a human can classify them (style vs meaning).
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

GOLD = Path(__file__).resolve().parents[2] / "bench/gold/gold_reviewed.json"
SPACING = re.compile(r"\\(?:quad|qquad)\b|\\[,;:! ]|\s+")


def normalize(s: str) -> str:
    s = SPACING.sub("", s)
    return s.rstrip(".,;")


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def bucket(n: int) -> str:
    return "short (<100)" if n < 100 else "medium (100-250)" if n <= 250 else "long (>250)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, default=GOLD)
    ap.add_argument("--pred", type=Path, help="JSON {id: latex}; default: the OCR stored in the gold file")
    a = ap.parse_args()

    eqs = [e for e in json.loads(a.gold.read_text())["equations"] if e["gold_latex"]]
    preds = json.loads(a.pred.read_text()) if a.pred else {e["id"]: e["ocr_latex"] for e in eqs}
    missing = [e["id"] for e in eqs if e["id"] not in preds]
    if missing:
        sys.exit(f"{len(missing)} gold ids have no prediction, e.g. {missing[:3]}")

    rows, by_bucket = [], defaultdict(lambda: [0, 0])
    for e in eqs:
        g, p = e["gold_latex"], preds[e["id"]]
        ng, np_ = normalize(g), normalize(p)
        rows.append({"id": e["id"], "exact": g == p, "norm": ng == np_,
                     "cer": edit_distance(ng, np_) / max(1, len(ng)), "len": len(g)})
        b = by_bucket[bucket(len(g))]
        b[0] += 1
        b[1] += ng != np_
    n = len(rows)
    ex, nm = sum(r["exact"] for r in rows), sum(r["norm"] for r in rows)
    print(f"equations scored: {n}")
    print(f"exact match:      {ex}/{n} = {ex / n:.1%}")
    print(f"normalized match: {nm}/{n} = {nm / n:.1%}   (ignores spacing macros and trailing punctuation)")
    print(f"mean CER:         {sum(r['cer'] for r in rows) / n:.4f}")
    print("\nnot normalized-equal, by length (differences still need a human style-vs-meaning call):")
    for k in ("short (<100)", "medium (100-250)", "long (>250)"):
        t, bad = by_bucket[k]
        print(f"  {k:18s} {bad}/{t}")
    print("\ndifferent items:")
    for r in rows:
        if not r["norm"]:
            print(f"  {r['id']:42s} cer={r['cer']:.3f} len={r['len']}")


if __name__ == "__main__":
    main()
