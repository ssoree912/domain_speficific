"""Does the gold-vs-B classifier still point somewhere on a half-masked canvas? (docs/LLADA_ONLY_PLAN.md 10.2)

Step-level guidance would score the partially denoised canvas with a gold-vs-synthetic classifier on LLaDA hidden states.
This checks the prerequisite: 2,000 real GSM8K train questions vs the two B 1k sets, each placed in the assistant slot of a
fixed prompt, with a random fraction r of the question tokens replaced by [MASK] (r in RATIOS, one random mask per text and
ratio). Features = token-mean over the response positions of the 44 discriminative dims (z-scored) and of layer 26 (4096-d).
  future-dllm python scripts/probes/masked_view_clf.py extract   -> data/synth/probe_methods/masked_clf/feats.pt
  embed-venv  python scripts/probes/masked_view_clf.py report    -> data/synth/probe_methods/masked_clf/report.md
Report: within-ratio 5-fold AUC, transfer (fit at r = 0 / fit on all ratios -> test at each r, text-level split), and
whether the classifier's score for a text at r = 0.5 / 0.85 agrees with its score at r = 0 (Spearman), i.e. whether the
direction it gives mid-trajectory is the direction the finished text will be judged by.
"""
from __future__ import annotations

import argparse, json, random, sys, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/synth/probe_methods/masked_clf"
RATIOS = (0.0, 0.25, 0.5, 0.75, 0.85, 0.95)
MASK_ID = 126336
N_PER_CLASS = 2000
INSTRUCTION = "Write one new grade-school math word problem."


def load_module(rel, split_at):
    src = (ROOT / rel).read_text().split(split_at)[0]
    m = types.ModuleType(Path(rel).stem); m.__file__ = str(ROOT / rel)
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def texts():
    import pandas as pd
    rng = random.Random(0)
    gold = pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet")["question"].tolist()
    rng.shuffle(gold); gold = gold[:N_PER_CLASS]
    b = []
    for p in ("data/synth/aug_naive_lladab2/gsm8k/n1000/train.jsonl", "data/synth/aug_naive_lladab2x/gsm8k/n1000/train.jsonl"):
        b += [json.loads(l)["instruction"] for l in open(ROOT / p)]
    b = [t for t in b if t.strip()][:N_PER_CLASS]
    return gold + b, [1] * len(gold) + [0] * len(b)


def cmd_extract(args):
    import torch
    D = load_module("scripts/probes/domain_dims_score.py", "\nap = argparse.ArgumentParser")
    md, od, mu, sd, _ = D.select_dims()
    sc = D.Scorer(md, od, mu, sd)
    tok = sc.tok
    T, y = texts()
    print(f"[masked] {sum(y)} gold + {len(y) - sum(y)} B texts, ratios {RATIOS}", flush=True)
    tmpl = tok.apply_chat_template([{"role": "user", "content": INSTRUCTION}, {"role": "assistant", "content": "XRESPONSEX"}], tokenize=False)
    tmpl = tmpl.split("XRESPONSEX")[0] + "XRESPONSEX" + tmpl.split("XRESPONSEX")[1].split("<|start_header_id|>")[0]  # drop the trailing empty assistant turn
    order = sorted(range(len(T)), key=lambda i: len(T[i]))
    Z = {r: [None] * len(T) for r in RATIOS}; FULL = {r: [None] * len(T) for r in RATIOS}
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for s in range(0, len(order), args.batch_size):
            idx = order[s: s + args.batch_size]
            prompts = [tmpl.replace("XRESPONSEX", T[i]) for i in idx]
            enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left", return_offsets_mapping=True, add_special_tokens=False)
            ids0, att, off = enc.input_ids, enc.attention_mask, enc.offset_mapping
            is_r = torch.zeros_like(att, dtype=torch.bool)
            for k, i in enumerate(idx):
                q0 = prompts[k].index(T[i]); q1 = q0 + len(T[i])
                is_r[k] = torch.tensor([(a < q1 and b > q0) for a, b in off[k].tolist()]) & att[k].bool()
            u = torch.rand(ids0.shape, generator=g)  # one draw per position; thresholds nest the masks across ratios
            for r in RATIOS:
                ids = ids0.clone()
                m = is_r & (u < r)
                ids[m] = MASK_ID
                sc.cap = {}
                sc.model(input_ids=ids.cuda(), attention_mask=att.cuda())
                w = (is_r.float() / is_r.float().sum(1, keepdim=True).clamp_min(1)).cuda()
                cols = torch.stack([sc.cap[l][:, :, d].float() for l, d in sc.dims], -1)
                z = ((cols * w[:, :, None]).sum(1) - sc.mu) / sc.sd
                full = (sc.cap[sc.full_layer].float() * w[:, :, None]).sum(1)
                for k, i in enumerate(idx):
                    Z[r][i] = z[k].cpu(); FULL[r][i] = full[k].half().cpu()
            if (s // args.batch_size) % 20 == 0:
                print(f"[masked] {s + len(idx)}/{len(T)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"ratios": RATIOS, "y": torch.tensor(y), "Z": {r: torch.stack(Z[r]) for r in RATIOS}, "full": {r: torch.stack(FULL[r]) for r in RATIOS},
                "n_text": len(T)}, OUT / "feats.pt")
    print("[masked] saved", flush=True)


def cmd_report(args):
    import numpy as np, torch
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F = torch.load(OUT / "feats.pt")
    y = F["y"].numpy(); R = list(F["ratios"]); n = len(y)
    spaces = {"disc 44": ("Z", 1.0), "layer-26 4096": ("full", 0.05)}
    rng = np.random.RandomState(0); perm = rng.permutation(n); te = np.zeros(n, bool); te[perm[: n // 5]] = True; tr = ~te
    clf = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    L = ["# Gold-vs-B classifier on masked views of the question", "",
         f"{int(y.sum())} GSM8K train questions vs {int((1 - y).sum())} B problems (B 1k x 2), same fixed prompt, the question in the assistant slot "
         f"with a fraction r of its tokens replaced by [MASK]; features = token-mean over the response positions. Text-level 80/20 split for the transfer rows.", ""]
    for name, (key, C) in spaces.items():
        X = {r: F[key][r].float().numpy() for r in R}
        L += [f"## {name}", "", "| r (masked fraction) | " + " | ".join(f"{r:.2f}" for r in R) + " |", "|---|" + "---|" * len(R)]
        # 1. within ratio, 5-fold
        row = []
        for r in R:
            aucs = []
            for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X[r], y):
                aucs.append(roc_auc_score(y[b], clf(C).fit(X[r][a], y[a]).decision_function(X[r][b])))
            row.append(f"{np.mean(aucs):.3f}")
        L.append("| 5-fold AUC, trained at the same r | " + " | ".join(row) + " |")
        # 2. transfer from r = 0
        c0 = clf(C).fit(X[0.0][tr], y[tr])
        L.append("| AUC, trained at r = 0 | " + " | ".join(f"{roc_auc_score(y[te], c0.decision_function(X[r][te])):.3f}" for r in R) + " |")
        # 3. mixed training
        Xm = np.concatenate([X[r][tr] for r in R]); ym = np.concatenate([y[tr] for _ in R])
        cm = clf(C).fit(Xm, ym)
        sc = {r: cm.decision_function(X[r][te]) for r in R}
        L.append("| AUC, trained on all r (mixed) | " + " | ".join(f"{roc_auc_score(y[te], sc[r]):.3f}" for r in R) + " |")
        # 4. does the mid-trajectory score agree with the final score (mixed classifier)?
        L.append("| Spearman(score at r, score at r = 0), mixed clf | " + " | ".join(f"{spearmanr(sc[r], sc[0.0]).correlation:.2f}" for r in R) + " |")
        L.append("| same, gold texts only | " + " | ".join(f"{spearmanr(sc[r][y[te] == 1], sc[0.0][y[te] == 1]).correlation:.2f}" for r in R) + " |")
        L.append("| same, B texts only | " + " | ".join(f"{spearmanr(sc[r][y[te] == 0], sc[0.0][y[te] == 0]).correlation:.2f}" for r in R) + " |")
        L.append("| mean log-odds gold − B, mixed clf | " + " | ".join(f"{sc[r][y[te] == 1].mean() - sc[r][y[te] == 0].mean():.2f}" for r in R) + " |")
        L.append("")
    L += ["Reading: the first row says whether gold and B are separable at all at that mask level; the r = 0 row whether a classifier of finished texts",
          "can be reused mid-trajectory; the mixed rows whether one classifier serves every step; the Spearman rows whether the direction it gives at",
          "r = 0.5 / 0.85 is the direction the finished text is judged by (within-class rows remove the trivial gold-vs-B separation)."]
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["extract", "report"])
ap.add_argument("--batch-size", type=int, default=32)
args = ap.parse_args()
{"extract": cmd_extract, "report": cmd_report}[args.cmd](args)
