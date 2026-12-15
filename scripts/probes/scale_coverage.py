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
# B chunks 1-10 (lladab2, lladab2x, lladab2x3 ... x10), M2p95h chunks 1-8 (lladam2p95h, lladam2p95hx2 ... x8)
TAGS = {**{f"B{k}": "lladab2" + ("" if k == 1 else "x" if k == 2 else f"x{k}") for k in range(1, 11)},
        **{f"H{k}": "lladam2p95h" + ("" if k == 1 else f"x{k}") for k in range(1, 9)}}
path = lambda tag: f"{ROOT}/data/synth/aug_naive_{tag}/gsm8k/n1000/train.jsonl"
ch = {k: read(path(t)) for k, t in TAGS.items() if glob.glob(path(t)) and len(read(path(t))) >= 1000}
# (set name, chunks, added chunk, student); students as named by run_scale_5k.sh / run_scale_10k.sh
SETS = ([("B 1k", ["B1"], None, "aug1k_naivelladab2_gsm8k_n1000_s43"),
         ("B 2k", ["B1", "B2"], "B2", "aug2k_lladab2_gsm8k_n2000_s43")]
        + [(f"B {k}k", [f"B{i}" for i in range(1, k + 1)], f"B{k}", f"aug{k}k_b{k}k_gsm8k_n{k}000_s43") for k in range(3, 11)]
        + [(f"B 2k + H {h}k", ["B1", "B2"] + [f"H{i}" for i in range(1, h + 1)], f"H{h}",
            f"aug{h + 2}k_b2kh{h}k_gsm8k_n{h + 2}000_s43") for h in range(1, 9)])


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
