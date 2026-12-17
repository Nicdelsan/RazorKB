#!/usr/bin/env python3
"""Expanded retrieval evaluation on the real index (stdlib only).

Compares, on the original 21 + the new 29 queries:
  BM25 | dense per embedding model | hybrid (BM25-weighted RRF) | BM25 + reranker | hybrid + reranker
and breaks results down by query type and by measured word overlap with the evidence passage.
Each llama-server (embedding or reranking) is started and stopped by this script.

  python3 bench/scripts/retrieval_eval.py --embed nomic-v1.5 qwen3-0.6b embgemma-2 --rerank bge-reranker qwen3-reranker
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import embed_eval as ee  # noqa: E402

ROOT = ee.ROOT
PORT_EMBED, PORT_RERANK = 18521, 18522
BM25_W = 3.0
RERANK_DEPTH = 30

MODELS = dict(ee.MODELS)
MODELS["embgemma-2"] = dict(file="embeddinggemma-2-Q8_0.gguf", q="task: search result | query: ", d="title: none | text: ")
MODELS["arctic-l-v2"] = dict(file="arctic-embed-l-v2-q8_0.gguf", q="query: ", d="")
RERANKERS = {
    "bge-reranker": "bge-reranker-v2-m3-Q8_0.gguf",
    "qwen3-reranker": "qwen3-reranker-0.6b-q8_0.gguf",
}
STOP = set("the a an of in on at to for and or is are was were be by with as that this it its from what which how why does do did when where who into than then their there not can could would should".split())


class Server:
    def __init__(self, gguf, port, extra, name):
        self.args = [str(ee.LLAMA), "-m", str(ee.MODELS_DIR / gguf), "-ngl", "99", "-c", "8192", "-b", "2048", "-ub", "2048",
                     "--host", "127.0.0.1", "--port", str(port)] + extra
        self.port, self.name = port, name

    def __enter__(self):
        self.failed = False
        self.log = open(ee.LOG_DIR / f"retr-{self.name}.log", "w")
        self.proc = subprocess.Popen(self.args, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
                return self
            except Exception:
                if self.proc.poll() is not None:
                    break
                time.sleep(1)
        self.failed = True
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


def load_queries():
    gold = json.loads((ee.ROOT / "bench/gold/gold_reviewed.json").read_text())["queries"]
    keep = {q["id"]: q for q in gold if q["verdict"] in ("keep", "edited")}
    ev = {q["id"]: q["snippet"] for q in json.loads((ee.ROOT / "bench/gold/queries.draft.json").read_text())}
    out = [dict(q, type="original", evidence=ev.get(q["id"], "")) for q in keep.values()]
    for q in json.loads((ee.ROOT / "bench/gold/queries2.draft.json").read_text()):
        out.append(dict(id=q["id"], query=q["query"], paper=q["paper"], page=q["page"], type=q["type"], evidence=q["snippet"]))
    for q in out:
        qw = words(q["query"])
        q["overlap"] = len(qw & words(q["evidence"])) / max(1, len(qw))
    return out


def rerank(port, query, docs):
    body = json.dumps({"model": "m", "query": query, "documents": docs, "top_n": len(docs)}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.load(r)["results"]
    return [r["index"] for r in sorted(res, key=lambda x: -x["relevance_score"])]


def report(title, ranks_by_method, queries, group_fn=None):
    print(f"\n{title}")
    groups = {"all": list(range(len(queries)))}
    if group_fn:
        groups = {}
        for i, q in enumerate(queries):
            groups.setdefault(group_fn(q), []).append(i)
    names = sorted(groups)
    print(f"  {'method':56s} " + "  ".join(f"{g}(n={len(groups[g])})".rjust(16) for g in names))
    for method, ranks in ranks_by_method.items():
        cells = []
        for g in names:
            m = ee.metrics([ranks[i] for i in groups[g]])
            cells.append(f"R1 {m['R@1']:.2f} MRR {m['MRR']:.2f}".rjust(16))
        print(f"  {method:56s} " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed", nargs="*", default=[], choices=sorted(MODELS))
    ap.add_argument("--rerank", nargs="*", default=[], choices=sorted(RERANKERS))
    ap.add_argument("--db", default=str(ROOT / "bench/papers/.razorkb/kb.sqlite"))
    ap.add_argument("--bin", default=str(ROOT / "target/release/razorkb"))
    a = ap.parse_args()

    chunks = ee.load_chunks(a.db)
    by_id = {c["id"]: c for c in chunks}
    queries = load_queries()
    bm25 = [ee.bm25_ranks(a.bin, a.db, q["query"]) for q in queries]
    fc = lambda order, q: ee.first_correct(order, by_id, q["paper"], q["page"])

    ranks = {"BM25": [fc(b, q) for b, q in zip(bm25, queries)]}
    cands = {"BM25": bm25}
    timing = {}
    for name in a.embed:
        cfg = MODELS[name]
        with Server(cfg["file"], PORT_EMBED, ["--embedding"], name) as srv:
            if srv.failed:
                print(f"SKIPPED {name}: server failed to start (see {srv.log.name})", file=sys.stderr)
                continue
            ee.PORT = PORT_EMBED
            docs = [cfg["d"] + (c["section"] + "\n" if c["section"] else "") + c["text"] for c in chunks]
            t = time.time()
            stats = {}
            dvec = ee.embed(docs, stats=stats)
            t_docs = time.time() - t
            qvec = ee.embed([cfg["q"] + q["query"] for q in queries], batch=1)
        timing[name] = (t_docs, stats.get("truncated", 0), len(dvec[0]))
        dense_orders, hyb_orders = [], []
        for q, qv, bm in zip(queries, qvec, bm25):
            sc = sorted(((sum(x * y for x, y in zip(qv, dv)), c["id"]) for dv, c in zip(dvec, chunks)), reverse=True)
            dense = [cid for _, cid in sc[:50]]
            dense_orders.append(dense)
            hyb_orders.append(ee.rrf(bm, dense, weights=[BM25_W, 1.0]))
        ranks[f"dense:{name}"] = [fc(o, q) for o, q in zip(dense_orders, queries)]
        ranks[f"hybrid(bm25x3):{name}"] = [fc(o, q) for o, q in zip(hyb_orders, queries)]
        cands[f"hybrid:{name}"] = hyb_orders

    for rname in a.rerank:
        with Server(RERANKERS[rname], PORT_RERANK, ["--reranking", "--pooling", "rank"], rname) as srv:
            if srv.failed:
                print(f"SKIPPED {rname}: server failed to start (see {srv.log.name})", file=sys.stderr)
                continue
            for cname, orders in cands.items():
                t = time.time()
                outs = {"": [], "+fuse(w=1)": [], "+fuse(w=2)": [], "+fuse(w=4)": []}
                for q, order in zip(queries, orders):
                    top = order[:RERANK_DEPTH]
                    if not top:
                        for v in outs.values():
                            v.append(None)
                        continue
                    texts = [(by_id[c]["section"] + "\n" if by_id[c]["section"] else "") + by_id[c]["text"] for c in top]
                    new = [top[i] for i in rerank(PORT_RERANK, q["query"], texts)]
                    outs[""].append(fc(new, q))
                    for w in (1, 2, 4):  # blend: first-stage order weighted w, reranker order weighted 1
                        outs[f"+fuse(w={w})"].append(fc(ee.rrf(top, new, weights=[float(w), 1.0]), q))
                for suffix, v in outs.items():
                    ranks[f"{cname}>rerank:{rname}{suffix}"] = v
                timing[f"{cname}>{rname}"] = (time.time() - t, 0, 0)

    n = len(queries)
    print(f"{len(chunks)} chunks, {n} queries ({sum(q['type'] == 'original' for q in queries)} original + {sum(q['type'] != 'original' for q in queries)} new)")
    print("embedding time (s, truncated chunks, dim):", {k: (round(v[0], 1), v[1], v[2]) for k, v in timing.items() if v[2]})
    print("rerank time per candidate set (s, 50 queries x 30 docs):", {k: round(v[0], 1) for k, v in timing.items() if not v[2]})

    print("\nOVERALL (n=%d)" % n)
    print(f"  {'method':56s} {'R@1':>5s} {'R@3':>5s} {'R@5':>5s} {'R@10':>5s} {'MRR':>5s}")
    for method, r in ranks.items():
        m = ee.metrics(r)
        print(f"  {method:56s} {m['R@1']:5.2f} {m['R@3']:5.2f} {m['R@5']:5.2f} {m['R@10']:5.2f} {m['MRR']:5.2f}")

    report("BY QUERY TYPE (R@1 / MRR)", ranks, queries, lambda q: q["type"])
    lo, hi = sorted(q["overlap"] for q in queries)[n // 3], sorted(q["overlap"] for q in queries)[2 * n // 3]
    report(f"BY MEASURED WORD OVERLAP with the evidence passage (low < {lo:.2f} <= mid < {hi:.2f} <= high)", ranks, queries,
           lambda q: "low" if q["overlap"] < lo else ("mid" if q["overlap"] < hi else "high"))


if __name__ == "__main__":
    main()
