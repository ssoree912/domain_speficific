"""Paired bootstrap (over the 128 probe prompts) of block-32 vs no-block differences, and the ill-formed no-block problems
(2026-12-15, docs/LLADA_ONLY_PLAN.md "블록 없이 생성하기").  /root/.venvs/embed/bin/python scripts/probes/noblock_bootstrap.py"""
import json, random
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
from sentence_transformers import SentenceTransformer

def well_formed(q):
    import re
    w = q.split()
    return ("?" in q and len(re.findall(r"\d", q)) >= 2 and 12 <= len(w) <= 150
            and sum(c.isascii() for c in q) / max(1, len(q)) > 0.97 and not re.search(r"<[^>]{0,20}>|Example \d", q))

read = lambda p: [json.loads(l) for l in open(p)]
D = ROOT / "data/synth/probe_methods/gsm8k"
seeds = read(ROOT / "data/seeds/gsm8k.jsonl")
seedq = {s["question"].strip() for s in seeds}
held = [q for q in pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet").question if q.strip() not in seedq]
random.Random(0).shuffle(held)
held = held[:1319]
m = SentenceTransformer(str(ROOT / "model/all-mpnet-base-v2"), device="cpu")
enc = lambda xs: m.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
Eh, Es = enc(held), enc([s["question"] for s in seeds])
sidx = {s["id"]: i for i, s in enumerate(seeds)}

def vendi(E):
    ev = np.linalg.eigvalsh(E @ E.T / len(E)); ev = ev[ev > 1e-12]
    return float(np.exp(-(ev * np.log(ev)).sum()))

def stats(E, rows, idx):
    E = E[idx]
    S = E @ E.T; iu = np.triu_indices(len(E), 1)
    return {"Vendi": vendi(E), "pairwise": 1 - S[iu].mean(), "coverage": float(((Eh @ E.T).max(1) > 0.6).mean()),
            "sim_src": float(np.mean([E[k] @ Es[sidx[rows[i]["source_seed"]]] for k, i in enumerate(idx)])),
            "nearest_seed": float((E @ Es.T).max(1).mean())}

for a, b in [("llada_B2", "llada_B2nb"), ("llada_M2p95h", "llada_M2p95hnb")]:
    A = {r["uid"]: r for r in read(D / f"{a}.jsonl")}; B = {r["uid"]: r for r in read(D / f"{b}.jsonl")}
    uids = [u for u in A if u in B][:128]
    ra, rb = [A[u] for u in uids], [B[u] for u in uids]
    Ea, Eb = enc([r["question"] for r in ra]), enc([r["question"] for r in rb])
    n = len(uids); full = list(range(n))
    obs = {k: stats(Eb, rb, full)[k] - stats(Ea, ra, full)[k] for k in stats(Ea, ra, full)}
    rng = np.random.default_rng(0); bs = {k: [] for k in obs}
    for _ in range(300):
        idx = list(rng.integers(0, n, n))
        sa, sb = stats(Ea, ra, idx), stats(Eb, rb, idx)
        for k in bs: bs[k].append(sb[k] - sa[k])
    print(f"\n{b} - {a} (n {n}, paired bootstrap 300):")
    for k in obs:
        lo, hi = np.percentile(bs[k], [2.5, 97.5])
        print(f"  {k:13s} {obs[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    wa = np.array([well_formed(r["question"]) for r in ra]); wb = np.array([well_formed(r["question"]) for r in rb])
    print(f"  well-formed {wa.mean():.3f} -> {wb.mean():.3f}; broken only with no blocks: {int((wa & ~wb).sum())}, only with blocks: {int((~wa & wb).sum())}")
    same = np.array([float(x @ y) for x, y in zip(Ea, Eb)])
    print(f"  same-prompt cos (block vs no-block problem): mean {same.mean():.3f}, > 0.8: {(same > 0.8).mean():.2f}")
    for r in rb:
        if not well_formed(r["question"]):
            print("   NB ill-formed:", repr(r["question"][:220]))
