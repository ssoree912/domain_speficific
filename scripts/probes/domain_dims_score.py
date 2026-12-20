"""Domain-discriminative dimensions as a sensor (docs/LLADA_ONLY_PLAN.md 10절). The dims that separate GSM8K from other
domains in LLaDA's residual stream are not functionally critical (8절), so instead of editing them we read them:
a training-free "GSM8K-ness" score and a diversity measure for problem sets, to be used as a guidance target later.

Dims: from the stage-1 statistics (critical_dims/stats_*.pt, clean prompt tokens, 3-sigma outlier frequency per layer/dim)
  math-leaning  = (layer, dim) with the largest freq(gsm8k) - max(freq(general), freq(medqa), freq(finqa))
  other-leaning = the reverse.  K of each, one layer per dim (the layer where it is most discriminative).
Representation of a problem = token-mean activation over the question tokens of each selected (layer, dim), z-scored with
the general-domain mean/std of that (layer, dim).  axis score = mean z(math dims) - mean z(other dims).

  python scripts/probes/domain_dims_score.py embed          # forward every set, save z vectors + token-level activations
  python scripts/probes/domain_dims_score.py report         # AUROC / ordering / diversity / coverage / per-dim diagnostics
Results: data/synth/probe_methods/domain_dims/{sets.pt, report.md}.
"""
from __future__ import annotations

import argparse, json, math, random, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
STATS = ROOT / "data/synth/probe_methods/critical_dims"
OUT = ROOT / "data/synth/probe_methods/domain_dims"
MODEL = ROOT / "model/LLaDA-8B-Instruct"
K = 48
MIN_FREQ = 0.25

# name -> (path, field/kind, student s43 lm-eval score if known, note)
SETS = {
    "gold1k": ("data/train/gsm8k/gold_n1000.jsonl", "instruction", 15.24, "real GSM8K train 1k"),
    "B1k": ("data/synth/aug_naive_lladab2/gsm8k/n1000/train.jsonl", "instruction", 14.71, "seed canvas rho 0.85"),
    "B1k_2nd": ("data/synth/aug_naive_lladab2x/gsm8k/n1000/train.jsonl", "instruction", None, "B second 1k"),
    "naiveLLaDA1k": ("data/synth/aug_naive_lladanaive/gsm8k/n1000/train.jsonl", "instruction", 11.90, "all-[MASK] canvas"),
    "DGemmaNaive1k": ("data/synth/aug_naive/gsm8k/n1000/train.jsonl", "instruction", 12.43, "AR DGemma naive"),
    "M2_1k": ("data/synth/aug_naive_lladam2/gsm8k/n1000/train.jsonl", "instruction", 13.65, "material + seed canvas"),
    "M2p95h_1k": ("data/synth/aug_naive_lladam2p95h/gsm8k/n1000/train.jsonl", "instruction", None, "material, rho 0.95, hard instruction"),
    "gsm8k_test": ("data/eval/gsm8k/test.parquet", "question", None, "real GSM8K test (held out)"),
    "gsm8k_seeds": ("data/seeds/gsm8k.jsonl", "question", None, "the 100 seeds"),
    "medqa": ("data/seeds/medqa.jsonl", "question", None, "control"),
    "general": ("data/general/cot_collection/filtered.parquet", "source", None, "control (CoT-Collection sources, 80-2000 chars)"),
}
N_MAX = 1000


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def load_set(name, n=N_MAX, seed=0):
    path, field, _, _ = SETS[name]
    path = ROOT / path
    if path.suffix == ".parquet":
        import pandas as pd
        df = pd.read_parquet(path, columns=[field])
        texts = df[field].tolist()
        if name == "general":
            rng = random.Random(seed)
            idx = rng.sample(range(len(texts)), n * 3)
            texts = [texts[i] for i in idx]
            texts = [t for t in texts if 80 <= len(t) <= 2000]
    else:
        texts = [r[field] for r in read_jsonl(path)]
    texts = [str(t)[:2000].strip() for t in texts]
    if name == "gsm8k_test":
        texts = texts[:n]
    return texts[:n]


def select_dims():
    st = {d: torch.load(STATS / f"stats_{d}.pt") for d in ("gsm8k", "general", "medqa", "finqa")}
    freq = {d: st[d]["clean"]["freq"] for d in st}  # L, D fraction of prompts (already normalized by the prompt count)
    other = torch.stack([freq["general"], freq["medqa"], freq["finqa"]], 0).max(0).values
    diff = freq["gsm8k"] - other  # L, D
    # universal massive / delimiter dims (top s_j) are excluded: they are domain-general and would dominate the score
    s_j = torch.stack([st[d]["clean"]["M"].abs().mean(0) for d in st]).mean(0)
    massive = set(s_j.topk(12).indices.tolist())

    def pick(score, pos_freq):
        chosen, used = [], set()
        for v, flat in zip(*score.flatten().sort(descending=True)):
            l, d = divmod(int(flat), score.shape[1])
            if d in used or d in massive or pos_freq[l, d] < MIN_FREQ:
                continue
            chosen.append((l, d)); used.add(d)
            if len(chosen) == K:
                break
        return chosen
    math_dims = pick(diff, freq["gsm8k"])
    other_dims = pick(-diff, other)
    g = st["general"]["clean"]
    mu = g["M"]; sd = (g["sq"] - mu ** 2).clamp_min(1e-6).sqrt()  # M, sq are per-prompt means
    return math_dims, other_dims, mu, sd, {"gsm8k": freq["gsm8k"], "other": other}


class Scorer:
    """LLaDA + the selected dims. embed(texts) -> z [N, 2K] (math dims then other dims), plus token-level activations."""

    def __init__(self, math_dims, other_dims, mu, sd, full_layer=26):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True)
        self.model = AutoModel.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
        self.blocks = list(self.model.model.transformer.blocks)
        self.dims = math_dims + other_dims
        self.k_math = len(math_dims)
        self.layers = sorted({l for l, _ in self.dims} | {full_layer})
        self.full_layer = full_layer
        self.mu = torch.stack([mu[l, d] for l, d in self.dims]).cuda(); self.sd = torch.stack([sd[l, d] for l, d in self.dims]).cuda()
        self.cap = {}
        for l in self.layers:
            self.blocks[l].register_forward_hook(self._hook(l))

    def _hook(self, l):
        def f(module, inputs, output):
            self.cap[l] = output[0].detach()
        return f

    def prompt(self, text):
        return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def embed(self, texts, batch_size=32, want_tokens=True):
        Z, FULL, TOK = [], [], []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        res = [None] * len(texts)
        for s in range(0, len(order), batch_size):
            idx = order[s: s + batch_size]
            prompts = [self.prompt(texts[i]) for i in idx]
            enc = self.tok(prompts, return_tensors="pt", padding=True, padding_side="left", return_offsets_mapping=True, add_special_tokens=False)
            ids, att, off = enc.input_ids.cuda(), enc.attention_mask.cuda(), enc.offset_mapping
            is_q = torch.zeros_like(att, dtype=torch.bool)
            for r, i in enumerate(idx):
                q0 = prompts[r].index(texts[i]); q1 = q0 + len(texts[i])
                is_q[r] = torch.tensor([(a < q1 and b > q0) for a, b in off[r].tolist()]).cuda() & att[r].bool()
            self.cap = {}
            self.model(input_ids=ids, attention_mask=att)
            w = is_q.float() / is_q.float().sum(1, keepdim=True).clamp_min(1)
            cols = torch.stack([self.cap[l][:, :, d].float() for l, d in self.dims], -1)  # B, T, 2K
            tm = (cols * w[:, :, None]).sum(1)  # B, 2K
            z = (tm - self.mu) / self.sd
            full = (self.cap[self.full_layer].float() * w[:, :, None]).sum(1)  # B, D
            for r, i in enumerate(idx):
                toks = None
                if want_tokens:
                    pos = is_q[r].nonzero().flatten()
                    toks = (self.tok.convert_ids_to_tokens(ids[r, pos].tolist()), cols[r, pos].half().cpu())
                res[i] = (z[r].cpu(), full[r].half().cpu(), toks)
        Z = torch.stack([r[0] for r in res]); FULL = torch.stack([r[1] for r in res]); TOK = [r[2] for r in res]
        return Z, FULL, TOK

    def axis(self, Z):
        k = self.k_math
        return Z[:, :k].mean(1) - Z[:, k:].mean(1)


def cmd_embed(args):
    OUT.mkdir(parents=True, exist_ok=True)
    math_dims, other_dims, mu, sd, freq = select_dims()
    print(f"math dims (layer, dim): {math_dims}", flush=True)
    print(f"other dims (layer, dim): {other_dims}", flush=True)
    sc = Scorer(math_dims, other_dims, mu, sd)
    out = {"math_dims": math_dims, "other_dims": other_dims, "freq_gsm8k": [freq["gsm8k"][l, d].item() for l, d in math_dims + other_dims],
           "freq_other": [freq["other"][l, d].item() for l, d in math_dims + other_dims], "sets": {}}
    for name in SETS:
        texts = load_set(name)
        Z, FULL, TOK = sc.embed(texts)
        a = sc.axis(Z)
        out["sets"][name] = {"texts": texts, "Z": Z, "full": FULL, "tokens": TOK, "axis": a}
        print(f"[{name:14s}] n {len(texts):5d}  axis score {a.mean():+.3f} ± {a.std():.3f}", flush=True)
        torch.save(out, OUT / "sets.pt")


# ----------------------------------------------------------------------------- analysis
def auroc(pos, neg):
    pos, neg = pos.flatten(), neg.flatten()
    return (pos[:, None] > neg[None, :]).float().mean().item() + 0.5 * (pos[:, None] == neg[None, :]).float().mean().item()


def logreg_auc(Xa, Xb, folds=5, seed=0):
    """cross-validated AUROC of a logistic regression separating set a from set b (equal n)."""
    n = min(len(Xa), len(Xb))
    g = torch.Generator().manual_seed(seed)
    Xa = Xa[torch.randperm(len(Xa), generator=g)[:n]]; Xb = Xb[torch.randperm(len(Xb), generator=g)[:n]]
    X = torch.cat([Xa, Xb]).float(); y = torch.cat([torch.ones(n), torch.zeros(n)])
    perm = torch.randperm(2 * n, generator=g); X, y = X[perm], y[perm]
    m, s = X.mean(0), X.std(0).clamp_min(1e-6); X = (X - m) / s
    aucs = []
    for f in range(folds):
        te = torch.arange(2 * n) % folds == f
        w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200)

        def closure():
            opt.zero_grad()
            logit = X[~te] @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y[~te]) + 1e-2 * (w ** 2).sum()
            loss.backward(); return loss
        opt.step(closure)
        with torch.no_grad():
            p = X[te] @ w + b
        aucs.append(auroc(p[y[te] == 1], p[y[te] == 0]))
    return sum(aucs) / len(aucs)


def diversity(X, n=500, reps=5, seed=0):
    """mean pairwise cosine distance and effective rank (exp of the entropy of the normalized covariance spectrum)."""
    g = torch.Generator().manual_seed(seed)
    md, er = [], []
    for _ in range(reps):
        S = X[torch.randperm(len(X), generator=g)[:n]].float()
        S = S - S.mean(0)
        Sn = torch.nn.functional.normalize(S, dim=1)
        cos = Sn @ Sn.T
        md.append((1 - cos).sum().item() / (n * (n - 1)))
        ev = torch.linalg.eigvalsh(S.T @ S / n).clamp_min(0); p = ev / ev.sum()
        er.append(math.exp(-(p[p > 0] * p[p > 0].log()).sum().item()))
    return sum(md) / reps, sum(er) / reps


def coverage(test, train, n=1000):
    """mean nearest-neighbour cosine distance from held-out real problems to the training set."""
    A = torch.nn.functional.normalize(test[:n].float(), dim=1); B = torch.nn.functional.normalize(train[:n].float(), dim=1)
    return (1 - (A @ B.T).max(1).values).mean().item()


def cmd_report(args):
    D = torch.load(OUT / "sets.pt")
    sets = D["sets"]; md, od = D["math_dims"], D["other_dims"]; k = len(md)
    L = ["# Domain-discriminative dimensions as a sensor", "",
         f"{k} math-leaning and {k} other-leaning (layer, dim) pairs from the stage-1 3-sigma statistics (seeds / CoT-Collection / MedQA / FinQA, "
         f"min frequency {MIN_FREQ}); representation = question-token-mean activation, z-scored by the general-domain statistics.", "",
         f"math-leaning: {md}", "", f"other-leaning: {od}", ""]
    names = list(sets)
    gold, test, gen = sets["gold1k"], sets["gsm8k_test"], sets["general"]
    L += ["## 1. Axis score and separability", "",
          "| set | n | axis score mean ± sd | AUROC vs general (axis) | AUROC vs gold1k (axis) | logreg AUROC vs gold1k, 2K disc dims | same, full 4096-d layer 26 | student s43 |",
          "|---|---|---|---|---|---|---|---|"]
    rows = []
    for n in names:
        s = sets[n]
        a = s["axis"]
        au_gen = auroc(a, gen["axis"]); au_gold = auroc(a, gold["axis"])
        lr = logreg_auc(s["Z"], gold["Z"]) if n != "gold1k" else float("nan")
        lr_full = logreg_auc(s["full"], gold["full"]) if n != "gold1k" else float("nan")
        st = SETS[n][2]
        rows.append((n, a.mean().item(), lr, lr_full, st))
        L.append(f"| {n} | {len(a)} | {a.mean():+.3f} ± {a.std():.3f} | {au_gen:.3f} | {au_gold:.3f} | {lr:.3f} | {lr_full:.3f} | {st if st is not None else '-'} |")
    L.append("")
    # ordering vs student
    known = [(n, a, lr, lrf, st) for n, a, lr, lrf, st in rows if st is not None]
    if len(known) >= 3:
        def spearman(x, y):
            rx = torch.tensor(x).argsort().argsort().float(); ry = torch.tensor(y).argsort().argsort().float()
            return torch.corrcoef(torch.stack([rx, ry]))[0, 1].item()
        L += [f"Spearman with the student score over {len(known)} sets: axis score {spearman([a for _, a, _, _, _ in known], [st for *_, st in known]):+.2f}, "
              f"logreg-vs-gold AUROC (disc dims) {spearman([-lr if lr == lr else 0 for _, _, lr, _, _ in known], [st for *_, st in known]):+.2f} (sign flipped: lower AUROC = closer to real), "
              f"full-space AUROC {spearman([-lrf if lrf == lrf else 0 for _, _, _, lrf, _ in known], [st for *_, st in known]):+.2f}", ""]
    # diversity
    L += ["## 2. Diversity (n 500 subsamples x5)", "", "| set | disc-dims: mean pairwise cos dist | effective rank (of 2K) | full layer-26: mean pairwise cos dist | effective rank |", "|---|---|---|---|---|"]
    for n in names:
        s = sets[n]
        if len(s["axis"]) < 500:
            continue
        d1, e1 = diversity(s["Z"]); d2, e2 = diversity(s["full"])
        L.append(f"| {n} | {d1:.3f} | {e1:.1f} | {d2:.4f} | {e2:.1f} |")
    L.append("")
    # coverage of the real test set
    L += ["## 3. Coverage of real held-out problems (GSM8K test, mean nearest-neighbour cosine distance; lower = closer)", "",
          "| training set | disc dims | full layer 26 |", "|---|---|---|"]
    for n in names:
        if n in ("gsm8k_test", "medqa", "general", "gsm8k_seeds"):
            continue
        L.append(f"| {n} | {coverage(test['Z'], sets[n]['Z']):.3f} | {coverage(test['full'], sets[n]['full']):.4f} |")
    L.append("")
    # per-dim diagnostics: which dims differ most between gold and each synthetic set
    dims = md + od
    L += ["## 4. Which dims separate gold from a synthetic set (standardized mean difference, synthetic - gold; top tokens in each set)", ""]
    for n in ("B1k", "naiveLLaDA1k", "M2_1k", "DGemmaNaive1k"):
        s = sets[n]
        diff = (s["Z"].mean(0) - gold["Z"].mean(0)) / (0.5 * (s["Z"].std(0) + gold["Z"].std(0)) + 1e-6)
        top = diff.abs().topk(5).indices.tolist()
        L.append(f"### {n}")
        for j in top:
            l, d = dims[j]; side = "math" if j < k else "other"
            def toptok(S, j, sign):
                vals = []
                for toks, acts in S["tokens"][:600]:
                    a = acts[:, j].float() * sign
                    for t, v in zip(toks, a.tolist()):
                        vals.append((v, t))
                vals.sort(reverse=True)
                seen, outl = set(), []
                for v, t in vals:
                    if t in seen: continue
                    seen.add(t); outl.append(t)
                    if len(outl) == 8: break
                return outl
            sign = 1.0 if (gold["Z"][:, j].mean() + s["Z"][:, j].mean()) >= 0 else -1.0
            L.append(f"- dim {d} (layer {l}, {side}-leaning): d = {diff[j]:+.2f}; gold tokens {toptok(gold, j, sign)}; {n} tokens {toptok(s, j, sign)}")
        L.append("")
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
sub.add_parser("embed"); sub.add_parser("report")
args = ap.parse_args()
{"embed": cmd_embed, "report": cmd_report}[args.cmd](args)
