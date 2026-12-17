#!/usr/bin/env python3
"""Run a local VLM over the sampled figures under three conditions and save the outputs for review.

  scripts/serve-vlm.sh &                                   # RAZORKB_VLM_SIZE=4b|8b, port 18531
  python3 -I bench/scripts/vlm_figures.py run --tag qwen3vl-4b [--only f30,f2] [--url http://127.0.0.1:18531]

Conditions (same strict JSON schema in all three, temperature 0):
  text    caption + citing sentences only, NO image   -> what the text we already index gives for free
  plain   image + caption + citing sentences, one generic prompt
  routed  the image is first classified (plot | field_comparison | experimental_image | schematic), then a
          type-specific prompt is used

Reads  bench/gold/figures.draft.json, bench/gold/figures/*.png, bench/papers/.razorkb/kb.sqlite
       (figures, figure_refs, chunks)
Writes bench/gold/vlm/<tag>-<condition>.json: [{id, figure_type, output, raw, seconds,
       prompt_tokens, completion_tokens, error}]
Everything stays on 127.0.0.1 and in the gitignored bench/gold/.
"""
import argparse
import base64
import json
import re
import sqlite3
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "bench/gold"
DB = ROOT / "bench/papers/.razorkb/kb.sqlite"

TYPES = ["plot", "field_comparison", "experimental_image", "schematic"]

SCHEMA = {
    "type": "object",
    "properties": {
        "figure_type": {"type": "string", "enum": TYPES},
        "panels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "shows": {"type": "string"},
                    "x_axis": {"type": "string"},
                    "y_axis": {"type": "string"},
                    "x_scale": {"type": "string", "enum": ["linear", "log", "not_applicable", "unclear"]},
                    "y_scale": {"type": "string", "enum": ["linear", "log", "not_applicable", "unclear"]},
                    "legend": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "shows", "x_axis", "y_axis", "x_scale", "y_scale", "legend"],
            },
        },
        "error_bars_or_significance": {"type": "string", "enum": ["present", "absent", "unclear"]},
        "key_findings": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
        "data_confidence": {
            "type": "string",
            "enum": ["exact_labeled", "qualitative_high_numeric_approx", "qualitative_only"],
        },
    },
    "required": ["figure_type", "panels", "error_bars_or_significance", "key_findings", "summary",
                 "data_confidence"],
}

RULES = (
    "Rules: use only what is visible in the figure or stated in the caption/text. Read axis labels, units and "
    "legend entries exactly as written. Decide linear vs log from the tick labels. Never invent numbers: give a "
    "value only if it is printed on the figure or in the text; otherwise describe trends qualitatively and set "
    "data_confidence accordingly. Use \"unclear\" or \"not_applicable\" instead of guessing. `summary` is 1-2 "
    "sentences saying what the figure shows and what the reader should conclude. `key_findings` are short, "
    "individually checkable statements. Answer with JSON only."
)

TYPE_PROMPTS = {
    "plot": "This is a quantitative plot (lines, points, bars). Focus on axes, units, scale type, legend series, "
            "trends, thresholds and comparisons between series.",
    "field_comparison": "This is a field/contour figure, typically simulation vs experiment. State which panels "
                        "are simulation and which are experiment, the quantity and range of each colour bar, "
                        "and where the caption/text says they agree or differ. Axes of a field panel are "
                        "spatial coordinates; use x_scale/y_scale linear unless labelled otherwise.",
    "experimental_image": "This is an experimental image (photograph, radiograph, high-speed frame). Report only "
                          "observations explicitly supported by the caption or the text, plus scale bars and "
                          "labelled parameters. Do not make speculative visual claims.",
    "schematic": "This is a schematic (set-up, geometry, phase diagram or model sketch). List its labelled "
                 "components or regions, flow/process directions and labelled quantities in `shows` and "
                 "`key_findings`. Axes are only relevant for diagrams that have them.",
}


def figure_context(db, fid):
    """caption + sentences of citing chunks that mention the figure number"""
    num, label, caption = db.execute("SELECT number, label, caption FROM figures WHERE id=?", (fid,)).fetchone()
    texts = [r[0] for r in db.execute(
        "SELECT c.text FROM figure_refs r JOIN chunks c ON c.id=r.chunk_id WHERE r.figure_id=? ORDER BY c.id", (fid,))]
    pat = re.compile(rf"\bFigs?\.?\s*{re.escape(num)}\b", re.I) if num else None
    sents = []
    for t in texts:
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t):
            if pat and pat.search(s) and s.strip() != caption.strip() and not s.lstrip().lower().startswith(label.lower() + "."):
                sents.append(s.strip())
    ctx = " ".join(dict.fromkeys(sents))[:1800]
    return label, caption, ctx


def user_text(label, caption, ctx, instruction):
    return (f"{instruction}\n\n{RULES}\n\nCaption ({label}): {caption}\n\nSentences of the paper that cite this "
            f"figure: {ctx or '(none)'}")


def chat(url, text, image, schema, max_tokens=1600):
    content = [{"type": "text", "text": text}]
    if image is not None:
        b64 = base64.b64encode(Path(image).read_bytes()).decode()
        content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "figure", "schema": schema}}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"], time.time() - t0, d.get("usage", {})


CLASSIFY_SCHEMA = {"type": "object", "properties": {"figure_type": {"type": "string", "enum": TYPES}},
                   "required": ["figure_type"]}
CLASSIFY_PROMPT = (
    "Classify this figure from a scientific paper into exactly one type: plot (curves, points or bars on axes), "
    "field_comparison (colour/contour maps, e.g. simulation vs experiment), experimental_image (photographs, "
    "radiographs, high-speed frames), schematic (diagram of a set-up, geometry or model). "
    "Answer with JSON only.")


def run_one(url, cond, fig, db):
    label, caption, ctx = figure_context(db, int(fig["id"][1:]))
    img = GOLD / fig["image"]
    secs = 0.0
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def add(u, s):
        nonlocal secs
        secs += s
        for k in usage:
            usage[k] += u.get(k, 0)

    ftype = None
    if cond == "text":
        instruction = "Describe a figure of a scientific paper from its caption and the citing text only."
        out = chat(url, user_text(label, caption, ctx, instruction), None, SCHEMA)
    elif cond == "plain":
        instruction = "Describe this figure from a scientific paper."
        out = chat(url, user_text(label, caption, ctx, instruction), img, SCHEMA)
    else:
        raw, s, u = chat(url, CLASSIFY_PROMPT, img, CLASSIFY_SCHEMA, max_tokens=40)
        add(u, s)
        ftype = json.loads(raw)["figure_type"]
        instruction = f"Describe this figure from a scientific paper. {TYPE_PROMPTS[ftype]}"
        out = chat(url, user_text(label, caption, ctx, instruction), img, SCHEMA)
    raw, s, u = out
    add(u, s)
    rec = {"id": fig["id"], "figure_type": ftype, "raw": raw, "seconds": round(secs, 1),
           "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
           "output": None, "error": None}
    try:
        rec["output"] = json.loads(raw)
    except json.JSONDecodeError as e:
        rec["error"] = f"invalid JSON: {e}"
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--url", default="http://127.0.0.1:18531")
    r.add_argument("--only", default="", help="comma-separated figure ids (default: all 20)")
    r.add_argument("--conds", default="text,plain,routed")
    a = ap.parse_args()

    figs = json.loads((GOLD / "figures.draft.json").read_text())
    if a.only:
        keep = set(a.only.split(","))
        figs = [f for f in figs if f["id"] in keep]
    db = sqlite3.connect(DB)
    (GOLD / "vlm").mkdir(exist_ok=True)
    for cond in a.conds.split(","):
        recs = []
        for i, f in enumerate(figs, 1):
            rec = run_one(a.url, cond, f, db)
            recs.append(rec)
            print(f"[{cond}] {i}/{len(figs)} {f['id']} {rec['seconds']}s "
                  f"{rec['figure_type'] or ''} {rec['error'] or ''}", flush=True)
        path = GOLD / "vlm" / f"{a.tag}-{cond}.json"
        path.write_text(json.dumps(recs, indent=1, ensure_ascii=False))
        ok = [x for x in recs if not x["error"]]
        mean = sum(x["seconds"] for x in recs) / max(1, len(recs))
        print(f"wrote {path}: {len(ok)}/{len(recs)} valid JSON, {mean:.1f}s/figure")


if __name__ == "__main__":
    main()
