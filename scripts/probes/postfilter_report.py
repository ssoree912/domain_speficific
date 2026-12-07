"""Probe set metrics after the 1k filter (docs/LLADA_ONLY_PLAN.md 3, 2026-12-04).

A 1k run drops ill-formed problems and seed copies (nearest seed cosine > 0.8, filter_questions.py), so a lower copy
rate only changes the yield. What the student sees is the filtered set. For each probe set (the first 128 uids of
data/synth/probe_methods/gsm8k/<name>.jsonl): the problems that pass, then real AUC, Vendi, coverage and twins on
--m of them (20 random subsamples, averaged; every set at the same size, since Vendi and coverage grow with n).

  /root/.venvs/embed/bin/python scripts/probes/postfilter_report.py llada_default llada_B2 llada_M2 ..."""
import argparse, json, random, re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/synth/probe_methods/gsm8k"
read = lambda p: [json.loads(l) for l in open(p)]


def well_formed(q):  # the same check as dllm_diversity_methods.py / filter_questions.py
    w = q.split()
    return ("?" in q and len(re.findall(r"\d", q)) >= 2 and 12 <= len(w) <= 150
            and sum(c.isascii() for c in q) / max(1, len(q)) > 0.97 and not re.search(r"<[^>]{0,20}>|Example \d", q))


ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--m", type=int, default=60, help="subsample size (lowered to the smallest filtered set)")
args = ap.parse_args()
uids = [r["uid"] for r in read(OUT / "llada_B2.jsonl")][: args.n]
seeds = read(ROOT / "data/seeds/gsm8k.jsonl")
seedq = {s["question"].strip() for s in seeds}
held = [q for q in pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet").question if q.strip() not in seedq]
random.Random(0).shuffle(held)
real, pool, held = held[2000:2000 + args.n], held[4000:4400], held[:1319]
model = SentenceTransformer(str(ROOT / "model" / "all-mpnet-base-v2"), device="cpu")
enc = lambda xs: model.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
Eh, Es, Ep = enc(held), enc([s["question"] for s in seeds]), enc(pool)

kept = {}
for name in args.names + ["real GSM8K"]:
    if name == "real GSM8K":
        qs = real
    else:
        d = {r["uid"]: r for r in read(OUT / f"{name}.jsonl")}
        qs = [d[u]["question"] for u in uids if u in d and d[u].get("question")]
    E = enc(qs)
    ns = (E @ Es.T).max(1)
    keep = [i for i, q in enumerate(qs) if well_formed(q) and (name == "real GSM8K" or ns[i] <= 0.8)]
    kept[name] = (E[keep], [qs[i] for i in keep])
m = min(args.m, min(len(v[1]) for v in kept.values()))
print(f"after the 1k filter (well-formed, nearest seed <= 0.8); metrics averaged over 20 subsamples of {m}\n")
print("| set | kept / %d | real AUC | Vendi | coverage | twin >0.8 | nearest seed | words |" % args.n)
print("|---|---|---|---|---|---|---|---|")
for name, (E, qs) in kept.items():
    auc, ven, cov, tw = [], [], [], []
    for r in range(20):
        X = E[random.Random(r).sample(range(len(qs)), m)]
        R = Ep[random.Random(100 + r).sample(range(len(Ep)), m)]
        auc.append(cross_val_score(LogisticRegression(C=1.0, max_iter=2000), np.vstack([X, R]),
                                   np.r_[np.ones(m), np.zeros(m)], cv=5, scoring="roc_auc").mean())
        ev = np.linalg.eigvalsh(X @ X.T / m)
        ev = ev[ev > 1e-12]
        ven.append(float(np.exp(-(ev * np.log(ev)).sum())))
        cov.append(((Eh @ X.T).max(1) > 0.6).mean())
        S = X @ X.T
        np.fill_diagonal(S, -1)
        tw.append((S.max(1) > 0.8).mean())
    print(f"| {name} | {len(qs)} | {np.mean(auc):.2f} | {np.mean(ven):.1f} | {np.mean(cov):.3f} | {np.mean(tw):.2f} | "
          f"{(E @ Es.T).max(1).mean():.3f} | {int(np.median([len(q.split()) for q in qs]))} |")
