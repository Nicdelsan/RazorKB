#!/usr/bin/env python3
"""Does MiniCPM-OCR Jev score wrong equation readings lower than right ones?

  run      build candidates (real readings + synthetic corruptions of the gold), render them with the
           Jev renderer, score them through the local score service
  analyze  AUROC, threshold table, per-corruption recall

Needs: Jev engine + score service running (see bench/spike-minicpm-ocr.md), and run with the renderer's
interpreter so Playwright is importable:
  PLAYWRIGHT_BROWSERS_PATH=.tools/playwright-browsers .tools/venv-render/bin/python bench/scripts/jev_eval.py run
  python3 bench/scripts/jev_eval.py analyze
"""
import argparse
import json
import random
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = ROOT / "bench/gold/gold_reviewed.json"
TWORES = ROOT / "bench/gold/two_res_results.json"
CROPS = ROOT / "bench/gold"
OUT = ROOT / "bench/gold/jev_scores.json"
RENDER_DIR = ROOT / "bench/gold/jev_render"
JEV = ROOT / ".tools/MiniCPM-OCR/scripts/minicpm-ocr-jev"
RENDER_PY = ROOT / ".tools/venv-render/bin/python"
SCORE_URL = "http://127.0.0.1:18501/v1/score"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(JEV))
from score_equations import semantic_normalize  # noqa: E402


# ---------------------------------------------------------------- synthetic corruptions
def _sub_nth(pattern, s, repl, rng):
    ms = list(re.finditer(pattern, s))
    if not ms:
        return None
    m = rng.choice(ms)
    return s[: m.start()] + (repl(m) if callable(repl) else repl) + s[m.end():]


def drop_dot(s, rng):
    return _sub_nth(r"\\dot\{([^{}]+)\}", s, lambda m: m.group(1), rng)


def drop_bold(s, rng):
    return _sub_nth(r"\\boldsymbol\{([^{}]+)\}", s, lambda m: m.group(1), rng)


def drop_accent(s, rng):
    return _sub_nth(r"\\(?:widetilde|overline|tilde|bar|hat)\{((?:[^{}]|\{[^{}]*\})*)\}", s, lambda m: m.group(1), rng)


def drop_exponent(s, rng):
    return _sub_nth(r"\^\{(?![^{}]*prime)[^{}]+\}|\^[0-9A-Za-z]", s, "", rng)


def swap_subscript(s, rng):
    def repl(m):
        other = rng.choice([c for c in "LGlgvB" if c != m.group(2)])
        return m.group(1) + other + m.group(3)
    return _sub_nth(r"(_\{?(?:\\mathrm\{)?)([A-Za-z])(\}?\}?)", s, repl, rng)


def flip_sign(s, rng):
    return _sub_nth(r"(?<![{^_(])\s([+-])\s", s, lambda m: " " + ("-" if m.group(1) == "+" else "+") + " ", rng)


def change_digit(s, rng):
    return _sub_nth(r"(?<![\w\\.])\d(?![\w.])", s, lambda m: str(rng.choice([d for d in "0123456789" if d != m.group(0)])), rng)


CORRUPTIONS = {"drop_dot": drop_dot, "drop_bold": drop_bold, "drop_accent": drop_accent,
               "drop_exponent": drop_exponent, "swap_subscript": swap_subscript,
               "flip_sign": flip_sign, "change_digit": change_digit}


def wrap(latex):
    return f"\\[ {latex} \\]"


def build_candidates():
    gold = {e["id"]: e for e in json.loads(GOLD.read_text())["equations"] if e["gold_latex"]}
    tworeads = json.loads(TWORES.read_text())
    cands = {}

    def add(eid, text, kind):
        key = (eid, text)
        c = cands.setdefault(key, {"eq": eid, "text": text, "kinds": [],
                                   "label": semantic_normalize(text) == semantic_normalize(gold[eid]["gold_latex"])})
        c["kinds"].append(kind)

    for eid, e in gold.items():
        add(eid, e["gold_latex"], "gold")
        add(eid, e["ocr_latex"], "sdk")
        for dpi, r in tworeads[eid].items():
            add(eid, r["latex"], f"dpi{dpi}")
        for name, fn in CORRUPTIONS.items():
            rng = random.Random(f"{eid}:{name}")
            bad = fn(e["gold_latex"], rng)
            if bad and semantic_normalize(bad) != semantic_normalize(e["gold_latex"]):
                add(eid, bad, f"synthetic:{name}")
    out = list(cands.values())
    for i, c in enumerate(out):
        c["cid"] = f"c{i:04d}"
    return out


# ---------------------------------------------------------------- run
def post(items):
    req = urllib.request.Request(SCORE_URL, json.dumps({"items": items}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["results"]


def cmd_run(args):
    import base64
    import rm_render

    cands = build_candidates()
    print(f"{len(cands)} candidates "
          f"({sum(c['label'] for c in cands)} correct, {sum(not c['label'] for c in cands)} wrong)", flush=True)
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    b64 = lambda p: base64.b64encode(Path(p).read_bytes()).decode()
    done = 0
    for i in range(0, len(cands), args.batch):
        chunk = cands[i: i + args.batch]
        rs = rm_render.render_candidates(
            [rm_render.Candidate(c["cid"], str(CROPS / f"eq/{c['eq']}.png"), wrap(c["text"]), "formula") for c in chunk],
            work_dir=RENDER_DIR / f"b{i // args.batch:03d}", python_bin=str(RENDER_PY))
        todo = []
        for c, r in zip(chunk, rs):
            c["render_ok"], c["reason"], c["katex_errors"] = r.ok, r.reason, r.katex_errors
            if r.ok:
                todo.append((c, r.render_image_path))
            else:
                c["score"] = None
        for j in range(0, len(todo), 16):
            part = todo[j: j + 16]
            res = post([{"original_image": b64(CROPS / f"eq/{c['eq']}.png"), "render_image": b64(p),
                         "ocr_text": wrap(c["text"])} for c, p in part])
            for (c, _), r in zip(part, res):
                c["score"], c["error"] = r["prob_1"], r["error"]
        done += len(chunk)
        print(f"  {done}/{len(cands)} scored", flush=True)
    OUT.write_text(json.dumps(cands, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


# ---------------------------------------------------------------- analyze
def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def eff(c):
    """Score used for decisions: unrenderable / errored candidates count as 0 (definitely wrong)."""
    return 0.0 if c.get("score") is None else c["score"]


def relabel(cands):
    """Recompute labels with the shared equivalence rule (semantic match OR pixel-identical render).
    Returns the number of labels that changed."""
    from score_equations import load_equivalence

    same = load_equivalence()
    gold = {e["id"]: e["gold_latex"] for e in json.loads(GOLD.read_text())["equations"] if e["gold_latex"]}
    changed = 0
    for c in cands:
        new = same(c["eq"], c["text"], gold[c["eq"]])
        changed += new != c["label"]
        c["label"] = new
    return changed


def pipeline_view(cands):
    """The production question: given the SDK's own reading, would a check have caught its errors?"""
    from score_equations import load_equivalence

    same = load_equivalence()
    by_eq = defaultdict(dict)
    for c in cands:
        for k in c["kinds"]:
            if not k.startswith("synthetic"):
                by_eq[c["eq"]][k] = c
    ids = [e for e in by_eq if "sdk" in by_eq[e]]
    sdk = {e: by_eq[e]["sdk"] for e in ids}
    wrong = {e for e in ids if not sdk[e]["label"]}
    dis = {e for e in ids if any(not same(e, sdk[e]["text"], c["text"]) for k, c in by_eq[e].items() if k.startswith("dpi"))}
    print(f"\nPIPELINE VIEW: the SDK reading of each of {len(ids)} equations; {len(wrong)} are wrong")
    print(f"  extra OCR passes (150/200/300/400 dpi) disagree with the SDK reading on {len(dis)} equations; "
          f"catches {len(wrong & dis)}/{len(wrong)} errors, {len(dis - wrong)} false alarms")
    print(f"  {'Jev t':>6s} | flagged by Jev | errors caught | false alarms | union with passes: flagged / caught")
    for t in (0.8, 0.9, 0.95, 0.98):
        fj = {e for e in ids if eff(sdk[e]) < t}
        u = fj | dis
        print(f"  {t:6.2f} | {len(fj):3d} ({len(fj) / len(ids):4.0%})    | {len(fj & wrong)}/{len(wrong)}"
              f"           | {len(fj - wrong):3d}          | {len(u)} ({len(u) / len(ids):.0%}) / {len(u & wrong)}/{len(wrong)}")
    print("  the wrong SDK readings:")
    for e in sorted(wrong, key=lambda e: eff(sdk[e])):
        print(f"    Jev {eff(sdk[e]):.3f}   disagreeing pass: {'yes' if e in dis else 'no '}   {e[-26:]}")


def cmd_analyze(_args):
    cands = json.loads(OUT.read_text())
    print(f"labels changed by fixed normalizer + render-identity rule: {relabel(cands)}")
    real = [c for c in cands if any(not k.startswith("synthetic") for k in c["kinds"])]
    synth = [c for c in cands if all(k.startswith("synthetic") for k in c["kinds"])]
    fail = [c for c in cands if c.get("score") is None]
    print(f"candidates: {len(cands)}  real: {len(real)}  synthetic: {len(synth)}  unrenderable/errored: {len(fail)}")
    for c in fail[:5]:
        print(f"   unrenderable ({c.get('reason') or c.get('error')}): label={'correct' if c['label'] else 'WRONG'} kinds={c['kinds'][:2]}")
    pos_real = [eff(c) for c in real if c["label"]]
    neg_real = [eff(c) for c in real if not c["label"]]
    pos_gold = [eff(c) for c in cands if c["label"]]
    print(f"\nREAL readings: {len(pos_real)} correct, {len(neg_real)} wrong -> AUROC {auroc(pos_real, neg_real):.3f}")
    if neg_real:
        q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
        print(f"  correct scores: median {q(pos_real, .5):.3f}  p10 {q(pos_real, .1):.3f}  min {min(pos_real):.3f}")
        print(f"  wrong   scores: median {q(neg_real, .5):.3f}  max {max(neg_real):.3f}")
    print("\nSYNTHETIC corruptions vs every correct reading:")
    by = defaultdict(list)
    for c in synth:
        by[c["kinds"][0].split(":")[1]].append(eff(c))
    allneg = [s for v in by.values() for s in v]
    print(f"  all types: n={len(allneg)}  AUROC {auroc(pos_gold, allneg):.3f}")
    for k, v in sorted(by.items()):
        print(f"  {k:16s} n={len(v):3d}  AUROC {auroc(pos_gold, v):.3f}  median score {sorted(v)[len(v) // 2]:.3f}")
    print("\nTHRESHOLD TABLE  (flag a reading for review when score < t)")
    print(f"  {'t':>5s} | real: correct flagged | real: wrong caught | synthetic caught | per-type recall")
    for t in (0.5, 0.8, 0.9, 0.95, 0.98, 0.99):
        fc = sum(s < t for s in pos_real) / len(pos_real)
        wc = f"{sum(s < t for s in neg_real)}/{len(neg_real)}" if neg_real else "n/a"
        sc = sum(s < t for s in allneg) / len(allneg)
        pt = " ".join(f"{k[:8]}={sum(s < t for s in v) / len(v):.0%}" for k, v in sorted(by.items()))
        print(f"  {t:5.2f} | {fc:20.1%} | {wc:>17s} | {sc:15.1%} | {pt}")
    pipeline_view(cands)
    print("\nREAL wrong readings (label from gold) and their scores:")
    for c in sorted((c for c in real if not c["label"]), key=eff):
        print(f"  score {eff(c):.3f}  {c['eq'][-24:]}  kinds={[k for k in c['kinds']]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--batch", type=int, default=40)
    r.set_defaults(fn=cmd_run)
    sub.add_parser("analyze").set_defaults(fn=cmd_analyze)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
