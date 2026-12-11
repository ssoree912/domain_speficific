"""3k diagnostics: does a third B chunk add new problem types, compared with an M2p95h chunk?
Held-out reference = 1,140 GSM8K train problems (seeds and gold_n1000 excluded), never the test set."""
import json, random, re
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
ROOT = "/workspace/domain/domain_speficific"
read = lambda p: [json.loads(l) for l in open(p)]
t = lambda tag: read(f"{ROOT}/data/synth/aug_naive_{tag}/gsm8k/n1000/train.jsonl")
ch = {"B1": t("lladab2"), "B2": t("lladab2x"), "B3": t("lladab2x3"), "H1": t("lladam2p95h")}
seeds = read(f"{ROOT}/data/seeds/gsm8k.jsonl")
seedq = {x["question"].strip() for x in seeds}
held = [q for q in pd.read_parquet(f"{ROOT}/data/train/gsm8k/train.parquet").question if q.strip() not in seedq]
random.Random(0).shuffle(held)
goldq = {r["instruction"].strip() for r in read(f"{ROOT}/data/train/gsm8k/gold_n1000.jsonl")}
ref = [q for q in held[:1319] if q.strip() not in goldq]
m = SentenceTransformer(f"{ROOT}/model/all-mpnet-base-v2", device="cpu")
enc = lambda xs: m.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
Er, Es = enc(ref), enc([s["question"] for s in seeds])
E = {k: enc([r["instruction"] for r in v]) for k, v in ch.items()}
CALC = re.compile(r"\d[^=\n]*=\s*[\\$]?\s*\d")
print(f"held-out reference {len(ref)}")
print("\n| chunk | nearest seed | nearest B1+B2 (mean) | > 0.8 to B1+B2 | > 0.9 to B1+B2 | calc lines mean | <=2 lines | words |")
print("|---|---|---|---|---|---|---|---|")
B12 = np.vstack([E["B1"], E["B2"]])
for k in ch:
    if k in ("B1", "B2"):
        other = E["B2"] if k == "B1" else E["B1"]
    else:
        other = B12
    nn = (E[k] @ other.T).max(1)
    steps = np.array([sum(bool(CALC.search(l)) for l in r["output"].splitlines()) for r in ch[k]])
    words = np.median([len(r["instruction"].split()) for r in ch[k]])
    lab = "nearest other B chunk" if k in ("B1", "B2") else ""
    print(f"| {k}{' (vs other of B1/B2)' if lab else ''} | {(E[k] @ Es.T).max(1).mean():.3f} | {nn.mean():.3f} | {(nn > 0.8).mean():.3f} | "
          f"{(nn > 0.9).mean():.3f} | {steps.mean():.2f} | {(steps <= 2).mean():.2f} | {int(words)} |")
print("\n| set | held-out coverage > 0.6 | > 0.7 | nearest held-out (mean over ref) | student |")
print("|---|---|---|---|---|")
for name, ks, s in [("B1", ["B1"], "14.71"), ("B 2k", ["B1", "B2"], "16.68"), ("B 3k", ["B1", "B2", "B3"], "15.85"),
                    ("B 2k + H1", ["B1", "B2", "H1"], "17.51"), ("B1 + H1", ["B1", "H1"], "15.77")]:
    X = np.vstack([E[k] for k in ks])
    nn = (Er @ X.T).max(1)
    print(f"| {name} | {(nn > 0.6).mean():.3f} | {(nn > 0.7).mean():.3f} | {nn.mean():.3f} | {s} |")
# which held-out problems does each added chunk newly cover?
base = (Er @ B12.T).max(1)
for k in ("B3", "H1"):
    add = (Er @ E[k].T).max(1)
    new = (base <= 0.6) & (add > 0.6)
    print(f"{k}: newly covers {new.sum()} held-out problems (B 2k left {(base <= 0.6).sum()} uncovered); "
          f"improves nearest sim for {(add > base).mean():.3f} of ref, mean gain {np.maximum(add - base, 0).mean():.4f}")
