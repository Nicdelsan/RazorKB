#!/usr/bin/env python3
"""Does reading an equation at several resolutions expose OCR errors?

  run      re-read every gold equation at each DPI through the local MiniCPM-OCR server
  analyze  accuracy per DPI, and how well disagreement between readings flags wrong ones

uv run --python 3.12 --with pypdfium2 --with pillow python -I bench/scripts/two_res_test.py run
python3 bench/scripts/two_res_test.py analyze --meaning-ids ID1 ID2 ...
"""
import argparse
import base64
import io
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = ROOT / "bench/gold/gold_reviewed.json"
PARSED = ROOT / "bench/parsed/minicpm-ocr-1.0"
PAPERS = ROOT / "bench/papers"
OUT = ROOT / "bench/gold/two_res_results.json"
URL = "http://127.0.0.1:18499/v1/chat/completions"
DPIS = [150, 200, 300, 400]
sys.path.insert(0, str(HERE))


def clean(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"^\\\[|\\\]$", "", s).strip()
    s = re.sub(r"\\tag\{[^}]*\}", "", s)
    return s.strip()


def ask(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    body = {"model": "minicpm-ocr", "temperature": 0.01, "top_p": 0.001, "top_k": 1, "max_tokens": 2048,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "Formula Recognition:"}]}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    c = d["choices"][0]
    return c["message"]["content"], c["finish_reason"]


def cmd_run(args):
    import pypdfium2 as pdfium

    eqs = [e for e in json.loads(GOLD.read_text())["equations"] if e["gold_latex"]]
    sizes = {}
    for f in PARSED.glob("*.json"):
        d = json.loads(f.read_text())
        if "pages" in d:
            for p in d["pages"]:
                sizes[(f.stem, p["metadata"]["page_index"] + 1)] = (p["ocr"]["image_width"], p["ocr"]["image_height"])
    by_page = {}
    for e in eqs:
        by_page.setdefault((e["paper"], e["page"]), []).append(e)

    results, t0, n = {}, time.time(), 0
    pdfs = {}
    for (paper, page), items in sorted(by_page.items()):
        pdf = pdfs.setdefault(paper, pdfium.PdfDocument(str(PAPERS / f"{paper}.pdf")))
        W, H = sizes[(paper, page)]
        for dpi in args.dpis:
            im = pdf[page - 1].render(scale=dpi / 72).to_pil()
            sx, sy, pad = im.width / W, im.height / H, round(14 * dpi / 300)
            for e in items:
                x0, y0, x1, y1 = e["bbox"]
                box = (max(0, int(x0 * sx) - pad), max(0, int(y0 * sy) - pad),
                       min(im.width, int(x1 * sx) + pad), min(im.height, int(y1 * sy) + pad))
                t = time.time()
                raw, fin = ask(im.crop(box))
                results.setdefault(e["id"], {})[str(dpi)] = {"raw": raw, "latex": clean(raw), "finish": fin,
                                                           "sec": round(time.time() - t, 2)}
                n += 1
            del im
        print(f"{paper[:22]} p{page}: {len(items)} eq x {len(args.dpis)} dpi  ({n} calls, {time.time() - t0:.0f}s)", flush=True)
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


def cmd_analyze(args):
    from score_equations import load_equivalence

    same = load_equivalence()
    gold = {e["id"]: e for e in json.loads(GOLD.read_text())["equations"] if e["gold_latex"]}
    res = json.loads(OUT.read_text())
    dpis = sorted({int(d) for r in res.values() for d in r})
    ids = [i for i in gold if i in res]
    txt = {i: {d: res[i][str(d)]["latex"] for d in dpis} for i in ids}
    ok = {i: {d: same(i, txt[i][d], gold[i]["gold_latex"]) for d in dpis} for i in ids}
    n = len(ids)
    print("correct = semantically equal to gold OR pixel-identical render (see score_equations.load_equivalence)")
    print(f"equations: {n}   resolutions: {dpis}\n")
    print("accuracy vs gold:")
    for d in dpis:
        k = sum(ok[i][d] for i in ids)
        sec = sum(res[i][str(d)]["sec"] for i in ids) / n
        trunc = sum(res[i][str(d)]["finish"] != "stop" for i in ids)
        print(f"  {d:4d} dpi  {k}/{n} = {k / n:.1%}   mean {sec:.2f}s/eq   non-stop finishes: {trunc}")
    print(f"  SDK baseline (its own crop)  {sum(same(i, gold[i]['ocr_latex'], gold[i]['gold_latex']) for i in ids)}/{n}")

    def detect(primary, others, label):
        wrong = {i for i in ids if not ok[i][primary]}
        flag = {i for i in ids if any(not same(i, txt[i][o], txt[i][primary]) for o in others)}
        tp, fp, fn = len(wrong & flag), len(flag - wrong), len(wrong - flag)
        rec = tp / len(wrong) if wrong else float("nan")
        prec = tp / len(flag) if flag else float("nan")
        print(f"  {label:34s} wrong={len(wrong):2d} flagged={len(flag):2d} caught={tp:2d} missed={fn:2d} "
              f"false-alarms={fp:2d}  recall={rec:.0%} precision={prec:.0%}")
        return wrong, flag

    print("\ndisagreement as an error detector (primary reading wrong = not equivalent to gold):")
    primary = args.primary
    for o in dpis:
        if o != primary:
            detect(primary, [o], f"{primary} vs {o}")
    wrong, flag = detect(primary, [d for d in dpis if d != primary], f"{primary} vs all others")

    print("\nmajority vote across all resolutions (ties -> primary):")
    good = 0
    for i in ids:
        groups = []
        for d in dpis:
            for g in groups:
                if same(i, txt[i][d], txt[i][g[0]]):
                    g.append(d)
                    break
            else:
                groups.append([d])
        groups.sort(key=len, reverse=True)
        best = groups[0][0] if len(groups) == 1 or len(groups[0]) > len(groups[1]) else primary
        good += ok[i][best]
    print(f"  {good}/{n} = {good / n:.1%}   (primary alone: {sum(ok[i][primary] for i in ids)}/{n})")

    if args.meaning_ids:
        print("\nthe known meaning-changing errors:")
        for i in args.meaning_ids:
            row = " ".join(f"{d}:{'ok ' if ok[i][d] else 'ERR'}" for d in dpis)
            print(f"  {i[-24:]:24s} {row}   flagged by '{primary} vs all'={i in flag}")
    print("\nwrong at primary and NOT flagged (silent errors):")
    for i in sorted(wrong - flag):
        print(f"  {i}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dpis", type=int, nargs="+", default=DPIS)
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser("analyze")
    a.add_argument("--primary", type=int, default=300)
    a.add_argument("--meaning-ids", nargs="*", default=[])
    a.set_defaults(fn=cmd_analyze)
    x = ap.parse_args()
    x.fn(x)


if __name__ == "__main__":
    main()
