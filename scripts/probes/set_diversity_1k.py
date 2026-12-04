"""Diversity of 1k question sets, same metrics as dllm_diversity_methods.py report, plus real GSM8K (seeds excluded).
Coverage: share of 1,319 held-out GSM8K train problems with a generated neighbor at cosine > 0.6.
An argument is a tag (naive, bc1: all 1,250 questions of data/synth/aug_naive[_tag]/gsm8k/n1000) or a training file
NAME=path.jsonl (its "instruction" field: the questions a student saw), e.g.
  /root/.venvs/embed/bin/python scripts/probes/set_diversity_1k.py naive bc1 \
      evol=data/synth/aug_evol/gsm8k/n1000/train.jsonl skel=data/synth/skel_aug_skel/gsm8k/n500/train_dgemma_n1000.jsonl"""
import collections, json, random, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path("/workspace/domain/domain_speficific")
read = lambda p: [json.loads(l) for l in open(p)] if Path(p).exists() else []
TOPIC = re.compile(r"\b(bak\w*|cupcake\w*|cookie\w*|muffin\w*|bakery|pies?|cake\w*|bread)\b", re.I)
sets = {}
for tag in sys.argv[1:]:
    if "=" in tag:
        name, path = tag.split("=", 1)
        sets[name] = [r.get("instruction") or r["question"] for r in read(ROOT / path)]
        continue
    d = ROOT / f"data/synth/aug_naive{('_' + tag) if tag != 'naive' else ''}/gsm8k/n1000/questions.jsonl"
    sets[tag] = [r["question"] for r in read(d)]
seedq = {s["question"].strip() for s in read(ROOT / "data/seeds/gsm8k.jsonl")}
held = [q for q in pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet").question if q.strip() not in seedq]
random.Random(0).shuffle(held)
sets["real GSM8K"] = held[2000:2000 + 1000]
held = held[:1319]
m = SentenceTransformer(str(ROOT / "model/all-mpnet-base-v2"), device="cpu")
enc = lambda xs: m.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
Eh = enc(held)
print("| set | n | Vendi | pairwise dist | coverage | realism | far (<0.4) | top opening | baking | distinct-3 | words |\n|---|---|---|---|---|---|---|---|---|---|---|")
for name, qs in sets.items():
    E = enc(qs)
    S = E @ E.T
    iu = np.triu_indices(len(E), 1)
    ev = np.linalg.eigvalsh(S / len(E)); ev = ev[ev > 1e-12]
    vendi = float(np.exp(-(ev * np.log(ev)).sum()))
    grams = [g for q in qs for g in (lambda w: list(zip(w, w[1:], w[2:])))(re.findall(r"\w+", q.lower()))]
    top = collections.Counter(" ".join(q.lower().split()[:3]) for q in qs).most_common(1)[0]
    cov = ((Eh @ E.T).max(1) > 0.6).mean()
    near = (E @ Eh.T).max(1)  # realism: how close each problem is to some real one (rewards prototypical problems)
    print(f"| {name} | {len(qs)} | {vendi:.1f} | {1 - S[iu].mean():.3f} | {cov:.3f} | {near.mean():.3f} | {np.mean(near < 0.4):.2f} | {top[1] / len(qs):.2f} ({top[0]}) | "
          f"{np.mean([bool(TOPIC.search(q)) for q in qs]):.2f} | {len(set(grams)) / len(grams):.3f} | "
          f"{int(np.median([len(q.split()) for q in qs]))} |", flush=True)
