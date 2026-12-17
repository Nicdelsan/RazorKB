#!/usr/bin/env python3
"""Score `razorkb search` against the reviewed "where did I read X?" queries (stdlib only).

  python3 bench/scripts/score_retrieval.py [--bin target/release/razorkb] [--db bench/papers/.razorkb/kb.sqlite]

A hit is correct when its document is the expected paper and its page span contains the expected page.
Reports recall@1/3/5/10 and mean reciprocal rank, and lists the misses with what was returned instead.
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "bench/gold/gold_reviewed.json"


def search(binary, db, query, k, scope, extra=()):
    cmd = [binary, "search", query, "-k", str(k), "--json", "--db", db, *extra]
    if scope == "chunks":
        cmd.append("--chunks")
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"search failed: {out.stderr.strip()}")
    return json.loads(out.stdout)


def is_correct(hit, paper, page):
    return Path(hit["doc_path"]).stem == paper and hit["page_start"] <= page <= hit["page_end"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=str(ROOT / "target/release/razorkb"))
    ap.add_argument("--db", default=str(ROOT / "bench/papers/.razorkb/kb.sqlite"))
    ap.add_argument("--gold", default=str(GOLD))
    ap.add_argument("--scope", choices=["all", "chunks"], default="all")
    ap.add_argument("--all-queries", action="store_true", help="also score bench/gold/queries2.draft.json (29 more)")
    ap.add_argument("--extra", default="", help='extra `razorkb search` flags as one string, e.g. "--deep --embed-url URL"')
    a = ap.parse_args()

    qs = [q for q in json.loads(Path(a.gold).read_text())["queries"] if q["verdict"] in ("keep", "edited")]
    if a.all_queries:
        qs += json.loads((ROOT / "bench/gold/queries2.draft.json").read_text())
        for q in qs:
            q.setdefault("type", "original")
    ranks, misses = [], []
    for q in qs:
        hits = search(a.bin, a.db, q["query"], 10, a.scope, shlex.split(a.extra))
        rank = next((i + 1 for i, h in enumerate(hits) if is_correct(h, q["paper"], q["page"])), None)
        ranks.append(rank)
        if rank is None or rank > 3:
            misses.append((q, rank, hits[:3]))

    n = len(ranks)
    print(f"queries scored: {n}  (scope: {a.scope})")
    for k in (1, 3, 5, 10):
        r = sum(1 for x in ranks if x is not None and x <= k)
        print(f"  recall@{k:<2d} {r}/{n} = {r / n:.0%}")
    print(f"  MRR      {sum(1 / x for x in ranks if x) / n:.3f}")
    if misses:
        print("\noutside top 3:")
        for q, rank, top in misses:
            print(f"  {q['id']} rank={rank}  expected {Path(q['paper']).stem[:24]} p.{q['page']}  :: {q['query']}")
            for h in top:
                print(f"       got {Path(h['doc_path']).stem[:24]} p.{h['page_start']}  [{h['ref']}]")


if __name__ == "__main__":
    main()
