#!/usr/bin/env python3
"""Draft a gold set for figure *meaning*: pick captioned figures at random, crop them from the PDFs, and
write a self-contained review page where the researcher types 1-2 sentences per figure.

Reads  bench/papers/.razorkb/kb.sqlite (figures table), bench/parsed/minicpm-ocr-1.0/<stem>.json (page size),
       bench/papers/<stem>.pdf
Writes bench/gold/figures/<id>.png, bench/gold/figures.draft.json, bench/gold/review_figures.html
(all gitignored: they reveal the reading list).

  .tools/venv-sdk/bin/python -I bench/scripts/make_figure_gold.py --total 20 --seed 7

Output of the page: figures_reviewed.json (download button), keys id, paper, page, label, caption,
description, skipped.
"""
import argparse
import json
import random
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPERS = ROOT / "bench/papers"
PARSED = ROOT / "bench/parsed/minicpm-ocr-1.0"
GOLD = ROOT / "bench/gold"
DPI = 170
PAD = 12


def quotas(counts, total):
    """Spread `total` over papers: at least 1 for every paper that has candidates, rest proportional."""
    live = [i for i, c in enumerate(counts) if c]
    q = [0] * len(counts)
    for i in live:
        q[i] = 1
    left = total - sum(q)
    weight = sum(counts[i] for i in live)
    for i in live:
        q[i] += int(left * counts[i] / weight)
    i = 0
    while sum(q) < total and any(q[j] < counts[j] for j in live):
        j = live[i % len(live)]
        if q[j] < counts[j]:
            q[j] += 1
        i += 1
    return [min(a, c) for a, c in zip(q, counts)]


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>RazorKB figure review</title>
<style>
body{font:15px/1.4 system-ui,sans-serif;margin:0;background:#f4f4f2;color:#1c1c1a}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 20px;display:flex;gap:16px;align-items:center;z-index:5}
main{max-width:1000px;margin:0 auto;padding:10px 20px 80px}
.card{background:#fff;border:1px solid #d8d8d4;border-radius:8px;padding:12px;margin:14px 0}
.card.done{border-left:5px solid #2d7a46}.card.skip{border-left:5px solid #999;opacity:.7}
.meta{font-size:12px;color:#666;margin-bottom:6px}
.crop{max-width:100%;border:1px solid #ddd;background:#fff;display:block;margin:6px 0}
.cap{font-size:13px;color:#444;background:#f3f3ef;padding:6px 8px;border-radius:6px;margin:6px 0}
textarea{width:100%;box-sizing:border-box;font:14px/1.4 system-ui,sans-serif;min-height:64px}
label{margin-right:14px;cursor:pointer;font-size:13px}
button{font:inherit;padding:6px 14px;cursor:pointer}
.hint{font-size:13px;color:#555;margin:10px 0}
</style></head><body>
<header><b>Figure review</b><span id="prog"></span><button id="dl">Download figures_reviewed.json</button>
<span style="font-size:12px;color:#666">answers autosave in this browser</span></header>
<main>
<p class="hint">For each figure write <b>1-2 sentences</b>: what it shows and what the reader should conclude
(trend, comparison, regime, which curve wins). Do not just copy the caption. Tick <i>skip</i> if you cannot
judge it. The caption is shown for context only.</p>
<div id="list"></div></main>
<script>
const DATA=__DATA__;
const KEY="razorkb-figure-review-v1";
const saved=JSON.parse(localStorage.getItem(KEY)||"{}");
const list=document.getElementById("list");
function persist(){localStorage.setItem(KEY,JSON.stringify(saved));progress();}
function progress(){
  const n=DATA.length,done=DATA.filter(f=>((saved[f.id]||{}).description||"").trim()).length,
        sk=DATA.filter(f=>(saved[f.id]||{}).skipped).length;
  document.getElementById("prog").textContent=done+" described, "+sk+" skipped, of "+n;
  DATA.forEach(f=>{const s=saved[f.id]||{},c=document.getElementById("c-"+f.id);
    c.className="card"+(s.skipped?" skip":(s.description||"").trim()?" done":"");});
}
DATA.forEach((f,i)=>{
  const s=saved[f.id]||{};
  const c=document.createElement("div");c.id="c-"+f.id;
  const meta=document.createElement("div");meta.className="meta";
  meta.textContent=(i+1)+"/"+DATA.length+"  ·  "+f.paper+"  ·  p."+f.page+"  ·  "+f.label;
  const img=document.createElement("img");img.className="crop";img.src=f.image;img.alt=f.label;
  const cap=document.createElement("div");cap.className="cap";cap.textContent=f.caption;
  const ta=document.createElement("textarea");ta.placeholder="1-2 sentences: what it shows and means";
  ta.value=s.description||"";
  ta.addEventListener("input",()=>{saved[f.id]={...saved[f.id],description:ta.value};persist();});
  const lab=document.createElement("label");const cb=document.createElement("input");cb.type="checkbox";
  cb.checked=!!s.skipped;cb.addEventListener("change",()=>{saved[f.id]={...saved[f.id],skipped:cb.checked};persist();});
  lab.append(cb," skip (cannot judge)");
  c.append(meta,img,cap,ta,lab);list.append(c);
});
progress();
document.getElementById("dl").onclick=()=>{
  const out=DATA.map(f=>({id:f.id,paper:f.paper,page:f.page,label:f.label,caption:f.caption,
    description:((saved[f.id]||{}).description||"").trim(),skipped:!!(saved[f.id]||{}).skipped}));
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
  a.download="figures_reviewed.json";a.click();
};
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--total", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import pypdfium2 as pdfium

    db = sqlite3.connect(PAPERS / ".razorkb/kb.sqlite")
    rows = db.execute(
        "SELECT f.id, d.path, f.label, f.caption, f.page, f.bbox FROM figures f JOIN documents d ON d.id=f.doc_id "
        "WHERE f.number IS NOT NULL AND length(f.caption) >= 15 AND f.bbox IS NOT NULL ORDER BY d.path, f.idx"
    ).fetchall()
    by_paper = {}
    for r in rows:
        by_paper.setdefault(r[1], []).append(r)
    papers = sorted(by_paper)
    rng = random.Random(args.seed)
    q = quotas([len(by_paper[p]) for p in papers], args.total)

    (GOLD / "figures").mkdir(parents=True, exist_ok=True)
    out = []
    for paper, k in zip(papers, q):
        stem = Path(paper).stem
        parsed = json.loads((PARSED / f"{stem}.json").read_text())
        sizes = {p["metadata"]["page_index"] + 1: (p["ocr"]["image_width"], p["ocr"]["image_height"])
                 for p in parsed["pages"]}
        pdf = pdfium.PdfDocument(str(PAPERS / paper))
        for fid, _, label, caption, page, bbox in sorted(rng.sample(by_paper[paper], k), key=lambda r: r[0]):
            im = pdf[page - 1].render(scale=DPI / 72).to_pil()
            w, h = sizes[page]
            sx, sy = im.width / w, im.height / h
            x0, y0, x1, y1 = json.loads(bbox)
            box = (max(0, int(x0 * sx) - PAD), max(0, int(y0 * sy) - PAD),
                   min(im.width, int(x1 * sx) + PAD), min(im.height, int(y1 * sy) + PAD))
            im.crop(box).save(GOLD / "figures" / f"f{fid}.png")
            out.append({"id": f"f{fid}", "paper": stem, "page": page, "label": label, "caption": caption,
                        "image": f"figures/f{fid}.png"})
    rng.shuffle(out)  # arbitrary order, not grouped by paper
    (GOLD / "figures.draft.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    data = json.dumps(out, ensure_ascii=False).replace("</", "<\\/")
    (GOLD / "review_figures.html").write_text(PAGE.replace("__DATA__", data))
    for p, k in zip(papers, q):
        print(f"{k:3d} of {len(by_paper[p]):3d}  {p}")
    print(f"wrote {len(out)} figures -> {GOLD / 'review_figures.html'}")


if __name__ == "__main__":
    main()
