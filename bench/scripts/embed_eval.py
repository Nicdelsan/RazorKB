#!/usr/bin/env python3
"""Compare local embedding models on the reviewed "where did I read X?" queries (stdlib only).

For each model: start llama-server (embedding mode, Metal) ourselves, embed every stored chunk and every
query, then report recall@k / MRR for dense search, BM25 (from the razorkb CLI) and their reciprocal-rank
fusion, plus embedding speed. The server is terminated when done.

  python3 bench/scripts/embed_eval.py bge-small nomic-v1.5 qwen3-0.6b bge-m3
"""
import argparse
import json
import math
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LLAMA = ROOT / ".tools/llama.cpp-b13385/llama-b13385/llama-server"
MODELS_DIR = ROOT / ".tools/models/embed"
LOG_DIR = Path("/private/tmp/claude-501/-Users-nicolo-Developer-Personal-RazorKB/549c3576-11a9-4903-aa80-90cc7ff15b29/scratchpad")
PORT = 18521
RRF_K = 60

MODELS = {
    "bge-small": dict(file="bge-small-en-v1.5-q8_0.gguf",
                      q="Represent this sentence for searching relevant passages: ", d=""),
    "nomic-v1.5": dict(file="nomic-embed-text-v1.5.Q8_0.gguf", q="search_query: ", d="search_document: "),
    "qwen3-0.6b": dict(file="Qwen3-Embedding-0.6B-Q8_0.gguf",
                       q="Instruct: Given a question about scientific papers, retrieve the passage that answers it\nQuery: ",
                       d=""),
    "bge-m3": dict(file="bge-m3-Q8_0.gguf", q="", d=""),
    "qwen3-4b": dict(file="Qwen3-Embedding-4B-Q8_0.gguf",
                     q="Instruct: Given a question about scientific papers, retrieve the passage that answers it\nQuery: ", d=""),
    "qwen3-8b": dict(file="Qwen3-Embedding-8B-Q8_0.gguf",
                     q="Instruct: Given a question about scientific papers, retrieve the passage that answers it\nQuery: ", d=""),
}


def load_chunks(db):
    # Plain open (we only SELECT): a read-only URI cannot open a WAL database whose -shm file is absent.
    con = sqlite3.connect(db)
    rows = con.execute("SELECT c.id, c.text, c.section_path, c.page_start, c.page_end, d.path "
                       "FROM chunks c JOIN documents d ON d.id = c.doc_id ORDER BY c.id").fetchall()
    con.close()
    return [{"id": r[0], "text": r[1], "section": " > ".join(json.loads(r[2])),
             "p0": r[3], "p1": r[4], "stem": Path(r[5]).stem} for r in rows]


def bm25_ranks(binary, db, query, k=50):
    out = subprocess.run([binary, "search", query, "--chunks", "-k", str(k), "--json", "--db", db],
                         capture_output=True, text=True, check=True)
    return [int(h["ref"][1:]) for h in json.loads(out.stdout)]


def _post(texts):
    body = json.dumps({"input": texts, "model": "m"}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/embeddings", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return sorted(json.load(r)["data"], key=lambda d: d["index"])


def _unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def embed(texts, batch=8, stats=None):
    """Embed texts. A model whose context window is smaller than a chunk answers HTTP 400; that chunk is
    retried with 25% less text until accepted, and counted in stats['truncated'] so the cost is reported."""
    vecs = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        try:
            vecs += [_unit(d["embedding"]) for d in _post(part)]
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            for t in part:
                cut = t
                while True:
                    try:
                        vecs.append(_unit(_post([cut])[0]["embedding"]))
                        break
                    except urllib.error.HTTPError as e2:
                        if e2.code != 400 or len(cut) < 50:
                            raise
                        cut = cut[: int(len(cut) * 0.75)]
                if cut != t and stats is not None:
                    stats["truncated"] = stats.get("truncated", 0) + 1
    return vecs


def metrics(ranks):
    n = len(ranks)
    out = {f"R@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in (1, 3, 5, 10)}
    out["MRR"] = sum(1 / r for r in ranks if r) / n
    return out


def first_correct(order, chunks_by_id, paper, page):
    for i, cid in enumerate(order, 1):
        c = chunks_by_id[cid]
        if c["stem"] == paper and c["p0"] <= page <= c["p1"]:
            return i
    return None


def rrf(*orders, weights=None):
    weights = weights or [1.0] * len(orders)
    score = {}
    for order, w in zip(orders, weights):
        for rank, cid in enumerate(order[:50], 1):
            score[cid] = score.get(cid, 0.0) + w / (RRF_K + rank)
    return [c for c, _ in sorted(score.items(), key=lambda kv: -kv[1])]


BM25_WEIGHTS = (1.0, 2.0, 3.0)


def run_model(name, chunks, queries, bm25, chunks_by_id):
    cfg = MODELS[name]
    log = open(LOG_DIR / f"embed-{name}.log", "w")
    proc = subprocess.Popen([str(LLAMA), "-m", str(MODELS_DIR / cfg["file"]), "--embedding", "-ngl", "99",
                             "-c", "8192", "-b", "2048", "-ub", "2048", "--host", "127.0.0.1", "--port", str(PORT)],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except Exception:
                if proc.poll() is not None:
                    sys.exit(f"{name}: server exited early, see {LOG_DIR / f'embed-{name}.log'}")
                time.sleep(1)
        docs = [cfg["d"] + (c["section"] + "\n" if c["section"] else "") + c["text"] for c in chunks]
        t = time.time()
        stats = {}
        dvec = embed(docs, stats=stats)
        t_docs = time.time() - t
        t = time.time()
        qvec = embed([cfg["q"] + q["query"] for q in queries], batch=1)
        t_q = (time.time() - t) / len(queries)

        dense_ranks, hybrid_ranks, per_query = [], {w: [] for w in BM25_WEIGHTS}, []
        for q, qv, bm in zip(queries, qvec, bm25):
            scores = sorted(((sum(a * b for a, b in zip(qv, dv)), c["id"]) for dv, c in zip(dvec, chunks)), reverse=True)
            dense = [cid for _, cid in scores[:50]]
            d_rank = first_correct(dense, chunks_by_id, q["paper"], q["page"])
            for w in BM25_WEIGHTS:
                hybrid_ranks[w].append(first_correct(rrf(bm, dense, weights=[w, 1.0]), chunks_by_id, q["paper"], q["page"]))
            dense_ranks.append(d_rank)
            per_query.append((q["id"], first_correct(bm, chunks_by_id, q["paper"], q["page"]), d_rank, hybrid_ranks[1.0][-1]))
        return dict(truncated=stats.get("truncated", 0), dim=len(dvec[0]), t_docs=t_docs, ms_chunk=1000 * t_docs / len(chunks), ms_query=1000 * t_q,
                    dense=metrics(dense_ranks), hybrid={w: metrics(r) for w, r in hybrid_ranks.items()}, per_query=per_query)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", choices=sorted(MODELS))
    ap.add_argument("--db", default=str(ROOT / "bench/papers/.razorkb/kb.sqlite"))
    ap.add_argument("--bin", default=str(ROOT / "target/release/razorkb"))
    ap.add_argument("--gold", default=str(ROOT / "bench/gold/gold_reviewed.json"))
    a = ap.parse_args()

    chunks = load_chunks(a.db)
    by_id = {c["id"]: c for c in chunks}
    queries = [q for q in json.loads(Path(a.gold).read_text())["queries"] if q["verdict"] in ("keep", "edited")]
    bm25 = [bm25_ranks(a.bin, a.db, q["query"]) for q in queries]
    bm_ranks = [first_correct(b, by_id, q["paper"], q["page"]) for b, q in zip(bm25, queries)]
    base = metrics(bm_ranks)
    print(f"{len(chunks)} chunks, {len(queries)} queries")
    print(f"{'BM25 baseline':16s} " + "  ".join(f"{k} {v:.2f}" for k, v in base.items()))
    results = {}
    for name in a.models:
        r = run_model(name, chunks, queries, bm25, by_id)
        results[name] = r
        print(f"\n{name}: dim {r['dim']}  embed {r['t_docs']:.1f}s for {len(chunks)} chunks "
              f"({r['ms_chunk']:.0f} ms/chunk), query {r['ms_query']:.0f} ms, chunks truncated: {r['truncated']}")
        print(f"  {'dense':8s} " + "  ".join(f"{k} {v:.2f}" for k, v in r["dense"].items()))
        for w, m in r["hybrid"].items():
            print(f"  {'hybrid w=' + str(int(w)):10s} " + "  ".join(f"{k} {v:.2f}" for k, v in m.items()))
    print("\nper-query first-correct rank (bm25 / dense / hybrid), only where any is outside the top 3:")
    for i, q in enumerate(queries):
        row = {n: results[n]["per_query"][i][1:] for n in results}
        if any(x is None or x > 3 for v in row.values() for x in v):
            print(f"  {q['id']}  " + "   ".join(f"{n}: {v}" for n, v in row.items()))


if __name__ == "__main__":
    main()
