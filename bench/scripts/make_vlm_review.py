#!/usr/bin/env python3
"""Build a blind review page for the VLM figure outputs.

  python3 -I bench/scripts/make_vlm_review.py --tags qwen3vl-4b,qwen3vl-8b [--seed 11]

Per figure the researcher sees the image, the caption, the Gemini reference description, then
  1. for each model (shown as M1/M2, random order per figure): the routed output's key findings (max 4) and one
     "grounding" line per panel (axis labels, units, scale, legend; max 3 panels), each marked
     correct / wrong / not verifiable
  2. three summaries labelled A/B/C (text-only, image+plain prompt, image+routed prompt of the first tag, random
     order per figure): pick the best one, or tie
The labels are blind; bench/gold/vlm_review_key.json maps them back (used by score_vlm_review.py).

Reads  bench/gold/figures.draft.json, bench/gold/figures_reviewed.json, bench/gold/vlm/<tag>-<cond>.json
Writes bench/gold/review_vlm.html, bench/gold/vlm_review_key.json (gitignored with the rest of bench/gold)
Page output (download button): vlm_review.json  {figure_id: {"M1": {"claims": [...], "grounding": [...]},
  "M2": {...}, "best": "A"|"B"|"C"|"tie"}} with marks "ok" | "wrong" | "unverifiable" | null
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "bench/gold"
CONDS = ["text", "plain", "routed"]
MAX_CLAIMS, MAX_PANELS = 4, 3


def grounding_line(p):
    leg = "; ".join(p.get("legend") or []) or "none"
    return (f"Panel {p.get('id')}: shows {p.get('shows')} | x = {p.get('x_axis')} ({p.get('x_scale')}) | "
            f"y = {p.get('y_axis')} ({p.get('y_scale')}) | legend: {leg}")


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>RazorKB VLM review</title>
<style>
body{font:15px/1.4 system-ui,sans-serif;margin:0;background:#f4f4f2;color:#1c1c1a}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 20px;display:flex;gap:16px;align-items:center;z-index:5}
main{max-width:1100px;margin:0 auto;padding:10px 20px 80px}
.card{background:#fff;border:1px solid #d8d8d4;border-radius:8px;padding:12px;margin:18px 0}
.card.done{border-left:5px solid #2d7a46}
.meta{font-size:12px;color:#666;margin-bottom:6px}
.crop{max-width:100%;border:1px solid #ddd;display:block;margin:6px 0}
.box{font-size:13px;background:#f3f3ef;padding:6px 8px;border-radius:6px;margin:6px 0}
details summary{cursor:pointer;font-size:13px;color:#555}
h4{margin:14px 0 4px}
.item{display:flex;gap:10px;align-items:flex-start;padding:4px 0;border-top:1px dashed #e3e3de;font-size:14px}
.item .t{flex:1}.item .m{white-space:nowrap;font-size:13px}
.item .m label{margin-left:8px;cursor:pointer}
.sum{border:1px solid #ddd;border-radius:6px;padding:6px 8px;margin:6px 0;font-size:14px}
button{font:inherit;padding:6px 14px;cursor:pointer}
.hint{font-size:13px;color:#555}
</style></head><body>
<header><b>VLM output review (blind)</b><span id="prog"></span><button id="dl">Download vlm_review.json</button>
<span class="hint">autosaves in this browser</span></header>
<main>
<p class="hint">Judge against the <b>figure</b>, not against the reference (the reference is another model's reading and can
be wrong too). <b>correct</b> = true of the figure; <b>wrong</b> = contradicted by the figure; <b>not verifiable</b> =
cannot be seen in the figure (invented numbers, claims only from the text). Axis/legend lines are correct only if
all of it is right.</p>
<div id="list"></div></main>
<script>
const DATA=__DATA__;
const KEY="razorkb-vlm-review-v1";
const S=JSON.parse(localStorage.getItem(KEY)||"{}");
const list=document.getElementById("list");
const persist=()=>{localStorage.setItem(KEY,JSON.stringify(S));prog();};
function get(fid){return S[fid]=S[fid]||{};}
function complete(f){const s=S[f.id]||{};
  if(!s.best)return false;
  for(const m of f.models){const r=(s[m.key]||{});
    for(let i=0;i<m.claims.length;i++)if(!(r.claims||[])[i])return false;
    for(let i=0;i<m.grounding.length;i++)if(!(r.grounding||[])[i])return false;}
  return true;}
function prog(){const d=DATA.filter(complete).length;
  document.getElementById("prog").textContent=d+" of "+DATA.length+" figures complete";
  DATA.forEach(f=>document.getElementById("c-"+f.id).className="card"+(complete(f)?" done":""));}
const MARKS=[["ok","correct"],["wrong","wrong"],["unverifiable","not verifiable"]];
function items(f,m,kind){
  const wrap=document.createElement("div");
  (kind==="claims"?m.claims:m.grounding).forEach((txt,i)=>{
    const row=document.createElement("div");row.className="item";
    const t=document.createElement("div");t.className="t";t.textContent=txt;
    const mk=document.createElement("div");mk.className="m";
    const name=f.id+m.key+kind+i;
    MARKS.forEach(([v,l])=>{const lab=document.createElement("label");const r=document.createElement("input");
      r.type="radio";r.name=name;r.value=v;
      const cur=(((get(f.id)[m.key]||{})[kind])||[])[i];r.checked=cur===v;
      r.onchange=()=>{const s=get(f.id);s[m.key]=s[m.key]||{claims:[],grounding:[]};s[m.key][kind]=s[m.key][kind]||[];
        s[m.key][kind][i]=v;persist();};
      lab.append(r," "+l);mk.append(lab);});
    row.append(t,mk);wrap.append(row);});
  return wrap;}
DATA.forEach((f,n)=>{
  const c=document.createElement("div");c.id="c-"+f.id;
  const meta=document.createElement("div");meta.className="meta";meta.textContent=(n+1)+"/"+DATA.length+" · "+f.label+" · "+f.paper;
  const img=document.createElement("img");img.className="crop";img.src=f.image;
  const cap=document.createElement("div");cap.className="box";cap.textContent="Caption: "+f.caption;
  const det=document.createElement("details");const sm=document.createElement("summary");sm.textContent="Reference description (Gemini)";
  const ref=document.createElement("div");ref.className="box";ref.textContent=f.reference;det.append(sm,ref);
  c.append(meta,img,cap,det);
  f.models.forEach(m=>{
    const h=document.createElement("h4");h.textContent="Model "+m.key+" — grounding (axes, units, scale, legend)";c.append(h);
    c.append(items(f,m,"grounding"));
    const h2=document.createElement("h4");h2.textContent="Model "+m.key+" — key findings";c.append(h2);
    c.append(items(f,m,"claims"));});
  const hb=document.createElement("h4");hb.textContent="Which summary is best?";c.append(hb);
  f.blind.forEach(b=>{const d=document.createElement("div");d.className="sum";
    const r=document.createElement("input");r.type="radio";r.name=f.id+"best";r.value=b.key;
    r.checked=(get(f.id).best===b.key);r.onchange=()=>{get(f.id).best=b.key;persist();};
    d.append(r," ",Object.assign(document.createElement("b"),{textContent:b.key+": "}),b.summary);c.append(d);});
  const tie=document.createElement("label");const tr=document.createElement("input");tr.type="radio";tr.name=f.id+"best";tr.value="tie";
  tr.checked=(get(f.id).best==="tie");tr.onchange=()=>{get(f.id).best="tie";persist();};tie.append(tr," tie / none is better");c.append(tie);
  list.append(c);});
prog();
document.getElementById("dl").onclick=()=>{
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(S,null,1)],{type:"application/json"}));
  a.download="vlm_review.json";a.click();};
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", required=True, help="comma-separated run tags, e.g. qwen3vl-4b,qwen3vl-8b")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    tags = a.tags.split(",")
    rng = random.Random(a.seed)

    figs = json.loads((GOLD / "figures.draft.json").read_text())
    ref = {r["id"]: r["description"] for r in json.loads((GOLD / "figures_reviewed.json").read_text())}
    runs = {(t, c): {r["id"]: r for r in json.loads((GOLD / "vlm" / f"{t}-{c}.json").read_text())}
            for t in tags for c in CONDS}

    data, key = [], {"tags": tags, "figures": {}}
    for f in figs:
        order = list(tags)
        rng.shuffle(order)
        models, mkey = [], {}
        for i, tag in enumerate(order, 1):
            out = runs[(tag, "routed")][f["id"]]["output"] or {}
            claims = [str(x) for x in (out.get("key_findings") or [])][:MAX_CLAIMS]
            grounding = [grounding_line(p) for p in (out.get("panels") or [])][:MAX_PANELS]
            models.append({"key": f"M{i}", "claims": claims, "grounding": grounding})
            mkey[f"M{i}"] = tag
        conds = list(CONDS)
        rng.shuffle(conds)
        blind, bkey = [], {}
        for letter, cond in zip("ABC", conds):
            o = runs[(tags[0], cond)][f["id"]]["output"] or {}
            blind.append({"key": letter, "summary": o.get("summary") or "(invalid output)"})
            bkey[letter] = cond
        data.append({"id": f["id"], "label": f["label"], "paper": f["paper"], "image": f["image"],
                     "caption": f["caption"], "reference": ref.get(f["id"], ""), "models": models,
                     "blind": blind})
        key["figures"][f["id"]] = {"models": mkey, "summaries": bkey, "summary_tag": tags[0]}
    (GOLD / "vlm_review_key.json").write_text(json.dumps(key, indent=1))
    html = PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    (GOLD / "review_vlm.html").write_text(html)
    n = sum(len(m["claims"]) + len(m["grounding"]) for d in data for m in d["models"])
    print(f"wrote {GOLD / 'review_vlm.html'}: {len(data)} figures, {n} marks + {len(data)} picks")


if __name__ == "__main__":
    main()
