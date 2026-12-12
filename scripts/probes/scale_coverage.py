"""Scaling diagnostics (docs/LLADA_ONLY_PLAN.md 3, 5k scaling): does each added 1k chunk bring new problem types?
For every size, the chunk added on top of the previous set is compared with that set (nearest cosine, share of
near-duplicates > 0.8), and each training set's coverage of held-out GSM8K train problems is measured.
Held-out reference = 1,140 GSM8K train problems (seeds and gold_n1000 excluded), never the test set.
  /root/.venvs/embed/bin/python scripts/probes/scale_coverage.py      (CPU; chunks not made yet are skipped)"""
import glob, json, random, re
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
ROOT = "/workspace/domain/domain_speficific"
read = lambda p: [json.loads(l) for l in open(p)]
TAGS = {"B1": "lladab2", "B2": "lladab2x", "B3": "lladab2x3", "B4": "lladab2x4", "B5": "lladab2x5",
        "H1": "lladam2p95h", "H2": "lladam2p95hx2", "H3": "lladam2p95hx3"}
path = lambda tag: f"{ROOT}/data/synth/aug_naive_{tag}/gsm8k/n1000/train.jsonl"
ch = {k: read(path(t)) for k, t in TAGS.items() if glob.glob(path(t)) and len(read(path(t))) >= 1000}
# (set name, chunks, added chunk, student)
SETS = [("B 1k", ["B1"], None, "aug1k_naivelladab2_gsm8k_n1000_s43"),
        ("B 2k", ["B1", "B2"], "B2", "aug2k_lladab2_gsm8k_n2000_s43"),
        ("B 3k", ["B1", "B2", "B3"], "B3", "aug3k_b3k_gsm8k_n3000_s43"),
        ("B 4k", ["B1", "B2", "B3", "B4"], "B4", "aug4k_b4k_gsm8k_n4000_s43"),
        ("B 5k", ["B1", "B2", "B3", "B4", "B5"], "B5", "aug5k_b5k_gsm8k_n5000_s43"),
        ("B 2k + H 1k", ["B1", "B2", "H1"], "H1", "aug3k_b2kh1k_gsm8k_n3000_s43"),
        ("B 2k + H 2k", ["B1", "B2", "H1", "H2"], "H2", "aug4k_b2kh2k_gsm8k_n4000_s43"),
        ("B 2k + H 3k", ["B1", "B2", "H1", "H2", "H3"], "H3", "aug5k_b2kh3k_gsm8k_n5000_s43")]


def score(name):
    fs = sorted(glob.glob(f"{ROOT}/results/student/{name}/gsm8k/len1024/out/*/results_*.json"))
    return f"{100 * json.load(open(fs[-1]))['results']['pangea_gsm8k']['regex_acc,none']:.2f}" if fs else "-"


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
print(f"held-out reference {len(ref)}; chunks {', '.join(ch)}")
print("\n| set | added chunk: nearest seed | added: nearest in the set before (mean) | added: > 0.8 to the set before | "
      "added: calc lines | coverage > 0.6 | > 0.7 | student |")
print("|---|---|---|---|---|---|---|---|")
for name, ks, add, student in SETS:
    if any(k not in E for k in ks):
        continue
    X = np.vstack([E[k] for k in ks])
    cov = (Er @ X.T).max(1)
    if add:
        before = np.vstack([E[k] for k in ks if k != add])
        nn = (E[add] @ before.T).max(1)
        steps = np.mean([sum(bool(CALC.search(l)) for l in r["output"].splitlines()) for r in ch[add]])
        a = f"{add}: {(E[add] @ Es.T).max(1).mean():.3f} | {nn.mean():.3f} | {(nn > 0.8).mean():.3f} | {steps:.2f}"
    else:
        a = "- | - | - | -"
    print(f"| {name} | {a} | {(cov > 0.6).mean():.3f} | {(cov > 0.7).mean():.3f} | {score(student)} |")
