"""Answer agreement (T 0 label vs T 0.7 re-solve, LLaDA) by calculation-line bucket, real GSM8K vs CFG probe arms (2026-12-21)."""
import json, re
D = "/workspace/domain/domain_speficific/data/synth/probe_methods/"
def num(s):
    m = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", "")) if s is not None else []
    return float(m[-1]) if m else None
def same(a, b):
    a, b = num(a), num(b); return a is not None and b is not None and abs(a - b) < 1e-6
steps = lambda l: sum(1 for x in (l or "").splitlines() if re.search(r"\d[^=\n]*=\s*[\\$]?\s*\d", x))
B = lambda s: "<=2" if s <= 2 else ("3" if s == 3 else ">=4")
def show(name, rows):
    out = {}
    for st, ag in rows: out.setdefault(B(st), []).append(ag)
    print(f"{name:18s}", "  ".join(f"{k}: {sum(v)/len(v):.2f} (n {len(v):3d})" for k, v in sorted(out.items())))
real = [json.loads(l) for l in open(D + "problem_diag/solves.jsonl")]
show("real", [(steps(r["label_t0"]), same(r["answer_t0"], r["answer_t2"])) for r in real if r["set"] == "real"])
import os
for n in ["llada_B2", "llada_B2cfgC1", "llada_B2cfgCm05", "llada_B2wp", "llada_B2wpcfgI1", "llada_B2cfgP1", "llada_B2hd",
          "llada_B2hdcfgI1", "llada_B2cfgC1wpI1", "llada_B2hdwpcfgI1"]:
    f = D + f"label_check/material_{n}.jsonl"
    if not os.path.exists(f):
        continue
    rs = [json.loads(l) for l in open(f)]
    show(n, [(steps(r["label_t0"]), same(r["answer_t0"], r["answer_t0.7"])) for r in rs])
