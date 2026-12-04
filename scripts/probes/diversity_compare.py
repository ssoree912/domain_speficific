"""Diversity of synthetic GSM8K training sets, measured the same way for every method (docs/DLLM_SKELETON.md 9.1).
Methods need not have skeletons: everything comes from the question text and the label solution. CPU only.

  /root/.venvs/embed/bin/python scripts/probes/diversity_compare.py \
      naive=data/synth/aug_naive/gsm8k/n500/train.jsonl evol=data/synth/aug_evol/gsm8k/n500/train.jsonl \
      skel=data/synth/skel_aug_skel/gsm8k/n500/train_dgemma.jsonl [--n 500] [--tsne results/figs/aug_tsne.png]

  semantic diversity   mean pairwise cosine distance of question embeddings (all-mpnet-base-v2, as in PANGEA)
  seed similarity      mean cosine similarity of each question to its nearest of the 100 seeds; share above 0.8
  solution structure   from the label's calculations (structure_metrics.calcs): steps, operator-sequence
                       templates (distinct ratio, entropy), operation types
  surface              distinct 3-grams, most common first three words
Every method is cut to the same n (the smallest, or --n) before measuring."""
import argparse, collections, json, math, re, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sm = {"__file__": str(ROOT / "scripts/probes/structure_metrics.py"), "__name__": "sm"}
_argv, sys.argv = sys.argv, ["x", "a=b"]
exec((ROOT / "scripts/probes/structure_metrics.py").read_text().split("ap = argparse")[0], sm)
sys.argv = _argv


def read(p):
    return [json.loads(l) for l in open(ROOT / p)]


def distinct3(texts):
    grams = [g for t in texts for g in (lambda w: list(zip(w, w[1:], w[2:])))(re.findall(r"\w+", t.lower()))]
    return len(set(grams)) / max(1, len(grams))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="name=path.jsonl (instruction, output)")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--tsne", default="")
    ap.add_argument("--model", default=str(ROOT / "model" / "all-mpnet-base-v2"))
    args = ap.parse_args()
    sets = {s.split("=", 1)[0]: read(s.split("=", 1)[1]) for s in args.sets}
    n = args.n or min(len(v) for v in sets.values())
    sets = {k: v[:n] for k, v in sets.items()}
    seeds = [json.loads(l)["question"] for l in open(ROOT / "data/seeds/gsm8k.jsonl")]

    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device="cpu")
    enc = lambda xs: model.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    E_seed = enc(seeds)
    res, embs = {}, {}
    for name, rows in sets.items():
        qs = [r["instruction"] for r in rows]
        E = enc(qs)
        embs[name] = E
        S = E @ E.T
        iu = np.triu_indices(len(E), 1)
        near = (E @ E_seed.T).max(1)
        st = sm["structure"]([sm["calcs"](r["output"]) for r in rows])
        starts = collections.Counter(" ".join(q.lower().split()[:3]) for q in qs)
        res[name] = {
            "n": len(rows),
            "semantic diversity (mean pairwise cosine distance)": float(1 - S[iu].mean()),
            "nearest-seed cosine similarity (mean)": float(near.mean()),
            "share with nearest seed > 0.8": float((near > 0.8).mean()),
            "solution steps (median)": st["steps_med"],
            "solution steps >= 4 (share)": st["steps>=4"],
            "solution templates distinct / n": st["tmpl_distinct"],
            "solution template entropy (bits)": st["tmpl_entropy"],
            "uses + / - / * / / (share of rows)": " / ".join(f"{st[f'op_{o}']:.2f}" for o in ("add", "sub", "mul", "div")),
            "question 3-gram distinct": distinct3(qs),
            "most common first 3 words (count)": starts.most_common(1)[0][1],
            "question words (median)": statistics.median(len(q.split()) for q in qs),
        }
    names = list(res)
    print(f"each method cut to n = {n}\n")
    print("| metric | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for k in res[names[0]]:
        cell = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
        print(f"| {k} | " + " | ".join(cell(res[m][k]) for m in names) + " |")
    if args.tsne:
        from sklearn.manifold import TSNE
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        allE = np.concatenate([embs[m] for m in names] + [E_seed])
        lab = sum(([m] * len(embs[m]) for m in names), []) + ["seed"] * len(E_seed)
        Y = TSNE(n_components=2, random_state=0, init="pca", perplexity=30).fit_transform(allE)
        fig, ax = plt.subplots(figsize=(7, 6))
        for m in names + ["seed"]:
            idx = [i for i, l in enumerate(lab) if l == m]
            ax.scatter(Y[idx, 0], Y[idx, 1], s=6 if m != "seed" else 18, label=m, alpha=0.6 if m != "seed" else 1,
                       c="white" if m == "seed" else None, edgecolors="black" if m == "seed" else "none")
        ax.legend(); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"t-SNE of question embeddings (n = {n} each)")
        Path(ROOT / args.tsne).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / args.tsne, dpi=150, bbox_inches="tight")
        print(f"\nt-SNE -> {args.tsne}")


main()
