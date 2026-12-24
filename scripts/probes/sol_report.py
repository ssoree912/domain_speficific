"""Solution-first canvas probe report (docs/LLADA_ONLY_PLAN.md "풀이 먼저 캔버스", 2026-12-24).

Every arm is made on the same prompts: the 332 of uids 0-3199 whose canvas seed is one of 10 seeds
(llada_diversity_methods.py --only-seeds 10), about 33 siblings per seed, so sibling duplicates show (the 128-prompt
probes had 1-2 per seed and missed them: 3% there, 30% at 3k). The first name is the reference (llada_B2sub: the B
problems of the B 2k for those uids, already made).
  all rows     broken text (a repeated word "donuts donuts", letters glued to digits "each3"), well-formed, seed copy
               (nearest seed > 0.8), cos to the own canvas seed, sibling pairs (same canvas seed): mean cos, > 0.8
  label check  the first 128 rows (material_label_check.py: LLaDA T 0 + T 0.7): chain match (the T-0 answer equals
               the answer of the chain on the canvas, sol=1 / 3 only: a well-posed problem for that solution), answer
               agreement (paired with the reference by uid), integer answer, calculation lines <= 2
  post-filter  well-formed and nearest seed <= 0.8, as a 1k run keeps: real AUC, Vendi, twins on 20 subsamples
  /root/.venvs/embed/bin/python scripts/probes/sol_report.py llada_B2sub llada_sol1p ..."""
import json, random, re, statistics as st, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data/synth/probe_methods"
read = lambda p: [json.loads(l) for l in open(p)] if Path(p).exists() else []


def num(s):
    if s is None:
        return None
    m = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m[-1]) if m else None


def same(a, b):
    a, b = num(a), num(b)
    return a is not None and b is not None and abs(a - b) < 1e-6


def steps(label):
    return sum(1 for l in (label or "").splitlines() if re.search(r"\d[^=\n]*=\s*[\\$]?\s*\d", l))


def well_formed(q):  # the same check as filter_questions.py
    w = q.split()
    return ("?" in q and len(re.findall(r"\d", q)) >= 2 and 12 <= len(w) <= 150
            and sum(c.isascii() for c in q) / max(1, len(q)) > 0.97 and not re.search(r"<[^>]{0,20}>|Example \d", q))


def broken(q):
    return bool(re.search(r"\b(\w{3,})\s+\1\b", q, re.I) or re.search(r"\b[a-z]+\d+\b|\b\d+[a-z]{3,}\b", q))


def boot(x, n=4000):
    x = np.asarray(x, float)
    bs = np.sort(x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1))
    return x.mean(), bs[int(0.025 * n)], bs[int(0.975 * n)]


names = sys.argv[1:]
m = SentenceTransformer(str(ROOT / "model/all-mpnet-base-v2"), device="cpu")
enc = lambda xs: m.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
seeds = read(ROOT / "data/seeds/gsm8k.jsonl")
Es = enc([s["question"] for s in seeds])
sidx = {s["id"]: i for i, s in enumerate(seeds)}
seedq = {s["question"].strip() for s in seeds}
held = [q for q in pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet").question if q.strip() not in seedq]
random.Random(0).shuffle(held)
real, pool = held[2000:2332], held[4000:4400]
Ep = enc(pool)
lab = {n: {r["uid"]: r for r in read(P / f"label_check/material_{n}.jsonl")} for n in names}
ref = lab[names[0]]

t1 = ["| set | n | broken text | well-formed | seed copy | cos to own seed | sibling pairs | sibling cos | pairs > 0.8 | "
      "has a sibling > 0.8 |", "|---|---|---|---|---|---|---|---|---|---|"]
t2 = ["| set | labeled | chain match | answer agree | agree − ref, paired | integer | calc lines <= 2 | lines median |",
      "|---|---|---|---|---|---|---|---|"]
kept = {}
for name in names + ["real GSM8K"]:
    if name == "real GSM8K":
        rows = [{"uid": f"real-{i}", "question": q} for i, q in enumerate(real)]
    else:
        rows = [r for r in read(P / f"gsm8k/{name}.jsonl") if r.get("question")]
    if not rows:
        t1.append(f"| {name} | (not ready) |")
        continue
    qs = [r["question"] for r in rows]
    E = enc(qs)
    ns = (E @ Es.T).max(1)
    sib = [float(E[i] @ E[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))
           if rows[i].get("source_seed") and rows[i]["source_seed"] == rows[j].get("source_seed")]
    own = [float(E[i] @ Es[sidx[r["source_seed"]]]) for i, r in enumerate(rows) if r.get("source_seed") in sidx]
    ss = np.array([r.get("source_seed") or f"x{i}" for i, r in enumerate(rows)])
    S = E @ E.T
    S[ss[:, None] != ss[None, :]] = -1
    np.fill_diagonal(S, -1)
    has = (S.max(1) > 0.8).mean() if sib else float("nan")  # share with a sibling above 0.8 (3k: B 0.34, real 0.03)
    t1.append(f"| {name} | {len(rows)} | {np.mean([broken(q) for q in qs]):.3f} | {np.mean([well_formed(q) for q in qs]):.2f} | "
              f"{np.mean(ns > 0.8):.2f} | {np.mean(own) if own else float('nan'):.3f} | {len(sib)} | "
              f"{np.mean(sib) if sib else float('nan'):.3f} | {np.mean(np.array(sib) > 0.8) if sib else float('nan'):.3f} | "
              f"{has:.2f} |")
    keep = [i for i, q in enumerate(qs) if well_formed(q) and (name == "real GSM8K" or ns[i] <= 0.8)]
    kept[name] = E[keep]
    L = lab.get(name, {})
    if len(L) >= 100:
        us = [r["uid"] for r in rows if r["uid"] in L]
        ag = [same(L[u]["answer_t0"], L[u]["answer_t0.7"]) for u in us]
        gen = {r["uid"]: r for r in rows}
        ch = [same(L[u]["answer_t0"], gen[u]["chain"]["answer"]) for u in us if (gen[u].get("chain") or {}).get("answer")]
        common = [u for u in us if u in ref]
        d = boot([same(L[u]["answer_t0"], L[u]["answer_t0.7"]) - same(ref[u]["answer_t0"], ref[u]["answer_t0.7"])
                  for u in common]) if name != names[0] else None
        a0 = [num(L[u]["answer_t0"]) for u in us]
        sp = [steps(L[u]["label_t0"]) for u in us]
        mc = boot(ch) if ch else None
        ma = boot(ag)
        t2.append(f"| {name} | {len(us)} | " + (f"{mc[0]:.2f} [{mc[1]:.2f}, {mc[2]:.2f}]" if mc else "–") +
                  f" | {ma[0]:.2f} [{ma[1]:.2f}, {ma[2]:.2f}] | " + (f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]" if d else "–") +
                  f" | {np.mean([a is not None and a == int(a) for a in a0]):.2f} | {np.mean([s <= 2 for s in sp]):.2f} | "
                  f"{st.median(sp)} |")
    elif name != "real GSM8K":
        t2.append(f"| {name} | (label check not ready: {len(L)}) |")

print("## All rows\n")
print("\n".join(t1))
print("\n## LLaDA label check (first 128 rows, T 0 + T 0.7)\n")
print("\n".join(t2))
mm = min(60, min(len(v) for v in kept.values()))
print(f"\n## After the 1k filter (well-formed, nearest seed <= 0.8), 20 subsamples of {mm}\n")
print("| set | kept | real AUC | Vendi | twin > 0.8 |")
print("|---|---|---|---|---|")
for name, E in kept.items():
    auc, ven, tw = [], [], []
    for r in range(20):
        X = E[random.Random(r).sample(range(len(E)), mm)]
        R = Ep[random.Random(100 + r).sample(range(len(Ep)), mm)]
        auc.append(cross_val_score(LogisticRegression(C=1.0, max_iter=2000), np.vstack([X, R]),
                                   np.r_[np.ones(mm), np.zeros(mm)], cv=5, scoring="roc_auc").mean())
        ev = np.linalg.eigvalsh(X @ X.T / mm)
        ev = ev[ev > 1e-12]
        ven.append(float(np.exp(-(ev * np.log(ev)).sum())))
        S = X @ X.T
        np.fill_diagonal(S, -1)
        tw.append((S.max(1) > 0.8).mean())
    print(f"| {name} | {len(E)} | {np.mean(auc):.2f} | {np.mean(ven):.1f} | {np.mean(tw):.2f} |")
