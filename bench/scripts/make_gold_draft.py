#!/usr/bin/env python3
"""Draft a gold set from MiniCPM-OCR parse output and build a local review page.

  equations  sample display equations (short -> long, spread over papers), crop each from the
             PDF at 300 DPI, write bench/gold/equations.draft.json + bench/gold/eq/*.png
  queries    resolve bench/gold/queries.seed.json (query + evidence phrase) to expected paper/page
  review     build bench/gold/review.html from equations.draft.json (+ queries.draft.json)

Everything under bench/gold/ is gitignored: it reveals the reading list and quotes papers.
Run:  uv run --python 3.12 --with pypdfium2 --with pillow python -I bench/scripts/make_gold_draft.py equations
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARSED = ROOT / "bench/parsed/minicpm-ocr-1.0"
PAPERS = ROOT / "bench/papers"
GOLD = ROOT / "bench/gold"
DPI = 300
PAD = 14


def load_papers():
    papers = []
    for f in sorted(PARSED.glob("*.json")):
        d = json.loads(f.read_text())
        if "pages" in d:
            papers.append((f.stem, d))
    return papers


def targets(counts, total, floor=4):
    """Proportional quota per paper, at least `floor` (or all it has), summing to `total`."""
    s = sum(counts)
    q = [min(c, max(floor, round(total * c / s))) for c in counts]
    while sum(q) > total:
        i = max(range(len(q)), key=lambda j: q[j])
        q[i] -= 1
    while sum(q) < total:
        room = [j for j in range(len(q)) if q[j] < counts[j]]
        if not room:
            break
        i = max(room, key=lambda j: counts[j] - q[j])
        q[i] += 1
    return q


def spread(items, k):
    """k items evenly spaced over a list sorted short -> long."""
    if k >= len(items):
        return list(items)
    idx = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)}) if k > 1 else [len(items) // 2]
    return [items[i] for i in idx]


def cmd_equations(args):
    import pypdfium2 as pdfium

    papers = load_papers()
    cands = []
    for stem, d in papers:
        rows = []
        for p in d["pages"]:
            for b in p["ocr"]["blocks"]:
                if b["label"] == "display_formula" and (b.get("content") or "").strip():
                    rows.append((stem, p["metadata"]["page_index"] + 1, b, p["ocr"]))
        rows.sort(key=lambda r: (len(r[2]["content"]), r[1], r[2]["order"]))
        cands.append(rows)
    quota = targets([len(c) for c in cands], args.total)

    (GOLD / "eq").mkdir(parents=True, exist_ok=True)
    out = []
    for (stem, _), rows, k in zip(papers, cands, quota):
        pdf = pdfium.PdfDocument(str(PAPERS / f"{stem}.pdf"))
        cache = {}
        for _, page, b, ocr in spread(rows, k):
            if page not in cache:
                cache[page] = pdf[page - 1].render(scale=DPI / 72).to_pil()
            im = cache[page]
            sx, sy = im.width / ocr["image_width"], im.height / ocr["image_height"]
            x0, y0, x1, y1 = b["bbox"]
            box = (max(0, int(x0 * sx) - PAD), max(0, int(y0 * sy) - PAD),
                   min(im.width, int(x1 * sx) + PAD), min(im.height, int(y1 * sy) + PAD))
            eid = f"{stem[:24]}-p{page:02d}-b{b['order']:03d}".replace(" ", "_").replace(".", "")
            im.crop(box).save(GOLD / "eq" / f"{eid}.png")
            out.append({"id": eid, "paper": stem, "page": page, "order": b["order"], "bbox": b["bbox"],
                        "ocr_latex": b["content"].strip(), "image": f"eq/{eid}.png"})
    (GOLD / "equations.draft.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for (stem, _), k, c in zip(papers, quota, cands):
        print(f"{k:3d} of {len(c):3d}  {stem}")
    print(f"wrote {len(out)} equations -> {GOLD / 'equations.draft.json'}")


def norm(s):
    return " ".join(s.split()).lower()


def cmd_queries(args):
    """Resolve bench/gold/queries.seed.json into queries.draft.json.

    Seed item: {id, query, paper (stem prefix), key (phrase from the evidence), page? (to disambiguate)}.
    The page and the evidence snippet are found by searching the parsed text, never typed by hand.
    """
    seeds = json.loads((GOLD / args.seed).read_text())
    papers = load_papers()
    out, errors = [], []
    for s in seeds:
        stems = [(st, d) for st, d in papers if st.startswith(s["paper"])]
        if len(stems) != 1:
            errors.append(f"{s['id']}: paper prefix {s['paper']!r} matches {len(stems)} papers")
            continue
        stem, d = stems[0]
        key, hits = norm(s["key"]), []
        for p in d["pages"]:
            page = p["metadata"]["page_index"] + 1
            for b in p["ocr"]["blocks"]:
                text = norm(b.get("content") or "")
                if key in text and (not s.get("page") or s["page"] == page):
                    hits.append((page, b, text))
        if len(hits) > 1 and len({h[0] for h in hits}) == 1:
            hits = hits[:1]  # several blocks, same page: the page-level answer is unambiguous
        if len(hits) != 1:
            errors.append(f"{s['id']}: key {s['key']!r} matched {len(hits)} blocks "
                          f"on pages {[h[0] for h in hits]} (add a 'page' or a more specific key)")
            continue
        page, b, text = hits[0]
        i = text.index(key)
        snippet = text[max(0, i - 150): i + len(key) + 250]
        out.append({"id": s["id"], "query": s["query"], "paper": stem, "page": page,
                    "snippet": snippet, "block_order": b["order"], "type": s.get("type", "original")})
    if errors:
        raise SystemExit("\n".join(errors))
    (GOLD / args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for q in out:
        print(f"{q['id']:4s} p{q['page']:<3d} {q['paper'][:28]}")
    print(f"wrote {len(out)} queries -> {GOLD / args.out}")


KATEX = "0.16.47"
KATEX_CSS_SRI = "sha384-nH0MfJ44wi1dd7w6jinlyBgljjS8EJAh2JBoRad8a3VDw2K69vfaaqm4WnR+gXtA"
KATEX_JS_SRI = "sha384-CwjPRVHTvLiMBFjEoij+QZViMV5rhTOIp7CJzl24JEqpRDA1sJFHVXXLURktbYYp"

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>RazorKB gold-set review</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@__V__/dist/katex.min.css" integrity="__CSS__" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@__V__/dist/katex.min.js" integrity="__JS__" crossorigin="anonymous"></script>
<style>
body{font:15px/1.4 system-ui,sans-serif;margin:0;background:#f4f4f2;color:#1c1c1a}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 20px;display:flex;gap:16px;align-items:center;z-index:5}
main{max-width:1100px;margin:0 auto;padding:10px 20px 80px}
h2{margin:28px 0 8px}
.card{background:#fff;border:1px solid #d8d8d4;border-radius:8px;padding:12px;margin:12px 0}
.card.done{border-left:5px solid #2d7a46}.card.skip{border-left:5px solid #999;opacity:.7}
.meta{font-size:12px;color:#666;margin-bottom:6px}
.crop{max-width:100%;border:1px solid #ddd;background:#fff}
textarea{width:100%;box-sizing:border-box;font:13px/1.35 ui-monospace,monospace}
.preview{min-height:40px;overflow-x:auto;padding:6px;background:#fafaf7;border:1px dashed #ccc;margin:6px 0}
label{margin-right:14px;cursor:pointer}
button{font:inherit;padding:6px 14px;cursor:pointer}
pre{white-space:pre-wrap;background:#f3f3ef;padding:8px;border-radius:6px;font-size:13px}
.hint{font-size:13px;color:#444;background:#fffbe6;border:1px solid #e6dc9a;padding:8px 12px;border-radius:6px}
</style></head><body>
<header><strong>RazorKB gold-set review</strong><span id="prog"></span><button id="export">Export gold_reviewed.json</button>
<span style="font-size:12px;color:#666">progress is saved in this browser</span></header>
<main>
<p class="hint"><b>Equations:</b> compare the page crop (top) with the rendered LaTeX (below the box). Ignore the
equation number. Pick <i>OCR correct</i> only if every symbol, sub/superscript, and operator matches; otherwise edit
the LaTeX until the preview matches the crop and pick <i>I fixed it</i>. <i>Bad crop</i> skips the item.
Don't rubber-stamp: the OCR text is a draft, not the truth.</p>
<h2>Equations</h2><div id="eqs"></div>
<h2>"Where did I read…?" queries</h2>
<p class="hint">Each query should be something you would really ask. Edit wording freely. The expected paper and page
must be where the answer is. The snippet shows the evidence I drafted it from.</p>
<div id="qs"></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
const KEY = 'razorkb-gold-v1';
let state = JSON.parse(localStorage.getItem(KEY) || '{}');
const save = () => { localStorage.setItem(KEY, JSON.stringify(state)); progress(); };
function el(tag, attrs, ...kids){ const e=document.createElement(tag);
  for(const [k,v] of Object.entries(attrs||{})){ if(k==='class') e.className=v; else if(k==='text') e.textContent=v; else e.setAttribute(k,v); }
  kids.forEach(k=>e.append(k)); return e; }
function tex(latex, target){ if(typeof katex==='undefined'){ target.textContent=latex; return; }
  try{ katex.render(latex, target, {displayMode:true, throwOnError:false}); }catch(e){ target.textContent=latex; } }
function radios(name, opts, cur, onchange){ const w=el('div');
  opts.forEach(([val,lab])=>{ const i=el('input',{type:'radio',name,value:val}); if(cur===val) i.checked=true;
    i.addEventListener('change',()=>onchange(val)); w.append(el('label',{},i,' '+lab)); }); return w; }
function paintCard(card, verdict){ card.className='card'+(verdict==='bad'||verdict==='drop'?' skip':(verdict?' done':'')); }

const eqs = document.getElementById('eqs');
DATA.equations.forEach(e=>{
  const s = state[e.id] = state[e.id] || {latex:e.ocr_latex, verdict:null};
  const card = el('div',{class:'card'});
  const ta = el('textarea',{rows:Math.min(8,Math.max(2,Math.ceil(s.latex.length/90)))}); ta.value = s.latex;
  const prev = el('div',{class:'preview'});
  const rad = radios('v-'+e.id,[['correct','OCR correct'],['fixed','I fixed it'],['bad','Bad crop / not an equation']],s.verdict,v=>{
    s.verdict=v; if(v==='correct'){ s.latex=e.ocr_latex; ta.value=s.latex; tex(s.latex,prev);} paintCard(card,v); save(); });
  ta.addEventListener('input',()=>{ s.latex=ta.value; tex(s.latex,prev);
    if(s.verdict==='correct' && s.latex!==e.ocr_latex){ s.verdict='fixed'; rad.querySelector('input[value=fixed]').checked=true; paintCard(card,'fixed'); } save(); });
  card.append(el('div',{class:'meta',text:`${e.paper} · page ${e.page} · block ${e.order}`}),
    el('img',{class:'crop',src:e.image,alt:'equation crop'}), ta, prev, rad);
  eqs.append(card); paintCard(card,s.verdict); window.addEventListener('load',()=>tex(s.latex,prev));
});

const qs = document.getElementById('qs');
const papers = [...new Set(DATA.equations.map(e=>e.paper).concat(DATA.queries.map(q=>q.paper)))];
DATA.queries.forEach(q=>{
  const s = state[q.id] = state[q.id] || {query:q.query, paper:q.paper, page:q.page, verdict:null};
  const card = el('div',{class:'card'});
  const ta = el('textarea',{rows:2}); ta.value=s.query;
  const sel = el('select'); papers.forEach(p=>{ const o=el('option',{value:p,text:p}); if(p===s.paper) o.selected=true; sel.append(o); });
  sel.addEventListener('change',()=>{ s.paper=sel.value; save(); });
  const pg = el('input',{type:'number',min:1,style:'width:70px'}); pg.value=s.page; pg.addEventListener('input',()=>{ s.page=Number(pg.value); save(); });
  const rad = radios('v-'+q.id,[['keep','Keep'],['edited','I edited it'],['drop','Drop']],s.verdict,v=>{ s.verdict=v; paintCard(card,v); save(); });
  ta.addEventListener('input',()=>{ s.query=ta.value; if(s.verdict==='keep'){s.verdict='edited'; rad.querySelector('input[value=edited]').checked=true; paintCard(card,'edited');} save(); });
  card.append(el('div',{class:'meta',text:q.id}), ta, el('div',{},'Expected paper: ',sel,'  page: ',pg),
    el('pre',{text:'Evidence: '+q.snippet}), rad);
  qs.append(card); paintCard(card,s.verdict);
});

function progress(){ const done=Object.values(state).filter(v=>v.verdict).length, tot=DATA.equations.length+DATA.queries.length;
  document.getElementById('prog').textContent=`${done} / ${tot} reviewed`; }
document.getElementById('export').addEventListener('click',()=>{
  const out={ equations: DATA.equations.map(e=>{ const s=state[e.id];
      return {id:e.id,paper:e.paper,page:e.page,order:e.order,bbox:e.bbox,ocr_latex:e.ocr_latex,verdict:s.verdict,
              gold_latex:(s.verdict==='bad'||!s.verdict)?null:s.latex}; }),
    queries: DATA.queries.map(q=>{ const s=state[q.id]; return {id:q.id,query:s.query,paper:s.paper,page:s.page,verdict:s.verdict}; }) };
  const a=el('a',{href:URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'})),download:'gold_reviewed.json'});
  document.body.append(a); a.click(); a.remove(); });
progress();
</script></body></html>"""


def cmd_review(_args):
    eq = json.loads((GOLD / "equations.draft.json").read_text())
    qf = GOLD / "queries.draft.json"
    qs = json.loads(qf.read_text()) if qf.exists() else []
    data = json.dumps({"equations": eq, "queries": qs}, ensure_ascii=False).replace("</", "<\\/")
    html = (PAGE.replace("__V__", KATEX).replace("__CSS__", KATEX_CSS_SRI)
            .replace("__JS__", KATEX_JS_SRI).replace("__DATA__", data))
    (GOLD / "review.html").write_text(html)
    print(f"wrote {GOLD / 'review.html'}  ({len(eq)} equations, {len(qs)} queries)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("equations")
    e.add_argument("--total", type=int, default=50)
    e.set_defaults(fn=cmd_equations)
    q = sub.add_parser("queries")
    q.add_argument("--seed", default="queries.seed.json")
    q.add_argument("--out", default="queries.draft.json")
    q.set_defaults(fn=cmd_queries)
    sub.add_parser("review").set_defaults(fn=cmd_review)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
