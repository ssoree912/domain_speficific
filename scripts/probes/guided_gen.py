"""Step-level guidance on the whole-canvas B decoding (docs/LLADA_ONLY_PLAN.md 10.4).

Base = llada_B2bi (B canvas rho 0.85, one block of 128 tokens, 64 steps, same canvases and seeds). At every step the
canvas is scored from the hidden states of the forward pass that is needed anyway (token-mean over the problem positions:
the 44 discriminative dims z-scored + layer 26), and among M candidate unmasking moves (M Gumbel draws of x0, top-confidence
positions each) the best one is kept:
  lr     highest log-odds of the gold-vs-B classifier trained on masked views (10.3, mixed ratios)   = density ratio p_gold/p_B
  div    farthest (cosine, disc dims) from the problems already finished in this run                  = repulsion
  lrdiv  rank sum of both
Guidance is off while more than RATIO_ON of the problem span is still masked (the classifier is noise there, 10.3), so the
first steps are plain sampling. Ranks are taken within a problem's M candidates, so a constant shift of the classifier
between its training prompt and the generation prompt does not matter.

  embed-venv  python scripts/probes/guided_gen.py train                       -> data/synth/probe_methods/masked_clf/clf_mixed.pt
  future-dllm python scripts/probes/guided_gen.py gen --arms lrdiv,div [--m 4] -> data/synth/probe_methods/gsm8k/llada_B2g{arm}{m}.jsonl
  future-dllm python scripts/probes/guided_gen.py measure                     -> data/synth/probe_methods/guided/measure.md
"""
from __future__ import annotations

import argparse, json, random, re, sys, time, types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/synth/probe_methods/gsm8k"
CLF = ROOT / "data/synth/probe_methods/masked_clf"
GD = ROOT / "data/synth/probe_methods/guided"
RATIO_ON = 0.75
FULL_LAYER = 26


def load_module(rel, split_at):
    src = (ROOT / rel).read_text().split(split_at)[0]
    m = types.ModuleType(Path(rel).stem); m.__file__ = str(ROOT / rel)
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


# ----------------------------------------------------------------------------- train (embed venv)
def cmd_train(args):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    F = torch.load(CLF / "feats.pt")
    R = list(F["ratios"]); y = F["y"].numpy()
    X = {r: np.concatenate([F["Z"][r].float().numpy(), F["full"][r].float().numpy()], 1) for r in R}
    Xm = np.concatenate([X[r] for r in R]); ym = np.concatenate([y for _ in R])
    sc = StandardScaler().fit(Xm)
    clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(Xm), ym)
    aucs = {r: float(roc_auc_score(y, clf.decision_function(sc.transform(X[r])))) for r in R}
    torch.save({"mean": torch.tensor(sc.mean_, dtype=torch.float32), "scale": torch.tensor(sc.scale_, dtype=torch.float32),
                "w": torch.tensor(clf.coef_[0], dtype=torch.float32), "b": float(clf.intercept_[0]), "train_auc": aucs}, CLF / "clf_mixed.pt")
    print("[guided] mixed classifier (44 + 4096 dims, all ratios) train AUC per ratio:", {f"{r:.2f}": round(a, 3) for r, a in aucs.items()}, flush=True)


# ----------------------------------------------------------------------------- gen (future-dllm)
class Sensor:
    """Hooks on the generation model: the 44 disc dims (z-scored) and layer 26, token-mean over given positions; the classifier."""

    def __init__(self, model, dims, mu, sd):
        self.dims = dims
        self.layers = sorted({l for l, _ in dims} | {FULL_LAYER})
        self.mu = torch.stack([mu[l, d] for l, d in dims]).cuda(); self.sd = torch.stack([sd[l, d] for l, d in dims]).cuda()
        self.cap = {}
        for l in self.layers:
            model.model.transformer.blocks[l].register_forward_hook(self._hook(l))
        c = torch.load(CLF / "clf_mixed.pt")
        self.c_mean, self.c_scale, self.c_w, self.c_b = c["mean"].cuda(), c["scale"].cuda(), c["w"].cuda(), c["b"]

    def _hook(self, l):
        def f(module, inputs, output):
            self.cap[l] = output[0].detach()
        return f

    def features(self, plen, valid):
        """valid: [N, G] bool over canvas positions. Returns z [N, 44], log-odds [N]."""
        w = valid.float() / valid.float().sum(1, keepdim=True).clamp_min(1)
        cols = torch.stack([self.cap[l][:, plen:, d].float() for l, d in self.dims], -1)
        z = ((cols * w[..., None]).sum(1) - self.mu) / self.sd
        full = (self.cap[FULL_LAYER][:, plen:].float() * w[..., None]).sum(1)
        feat = torch.cat([z, full], 1)
        lo = ((feat - self.c_mean) / self.c_scale) @ self.c_w + self.c_b
        return z, lo


@torch.no_grad()
def guided_generate(llm, sensor, convs, rows, seeds, rule, m, name, gen_length=128, steps=64, b_rho=0.85, batch_size=16, temp=1.0):
    import torch.nn.functional as Fn
    tok, model, mask_id = llm.tok, llm.model, llm.mask_id
    eos = tok.eos_token_id; eot = tok.convert_tokens_to_ids("<|eot_id|>")
    stop_ids = torch.tensor([eos, eot], device="cuda")
    rng = random.Random(0)  # the same B canvases as llada_B2bi / llada_B2
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    prompts_ = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
    memory = []  # normalized disc features of the problems finished in this run (repulsion)
    outs, src_ids, n_guided, t0 = [], [], 0, time.time()
    for s in range(0, len(convs), batch_size):
        enc = tok(prompts_[s:s + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        b, plen = enc.input_ids.shape
        T = plen + gen_length
        x = torch.full((b, T), mask_id, dtype=torch.long, device="cuda"); x[:, :plen] = enc.input_ids
        span = torch.zeros(b, gen_length, dtype=torch.bool, device="cuda")
        for r_, r in enumerate(rows[s:s + batch_size]):
            src = random.Random(r["uid"]).choice([q for q in seeds if q["id"] not in r["seed_ids"]])
            ids = tok(src["question"], add_special_tokens=False)["input_ids"][: gen_length - 8]
            ids = [mask_id if rng.random() < b_rho else t for t in ids]
            x[r_, plen:plen + len(ids)] = torch.tensor(ids, device="cuda"); span[r_, : len(ids)] = True
            src_ids.append(src["id"])
        attn = torch.cat([enc.attention_mask, torch.ones(b, gen_length, dtype=enc.attention_mask.dtype, device="cuda")], 1)
        n_mask0 = (x[:, plen:] == mask_id).sum(1)
        sched = (n_mask0[:, None] // steps).repeat(1, steps)
        for r in range(b):
            sched[r, : n_mask0[r] % steps] += 1
        X = x[:, None, :]
        ar = torch.arange(b, device="cuda")
        for t in range(steps + 1):
            mc = X.shape[1]
            flat = X.reshape(b * mc, T)
            sensor.cap.clear()
            logits = model(flat, attention_mask=attn.repeat_interleave(mc, 0)).logits[:, plen:].float()  # [b*mc, G, V]
            cur = flat[:, plen:]
            x0g = logits.argmax(-1)
            valid = ~torch.isin(cur, stop_ids) & ~torch.isin(x0g, stop_ids)
            z, lo = sensor.features(plen, valid)
            zn = Fn.normalize(z, dim=1)
            rep = (zn @ torch.stack(memory).T).max(1).values if memory else torch.zeros(b * mc, device="cuda")
            lo, rep, zn = lo.view(b, mc), rep.view(b, mc), zn.view(b, mc, -1)
            frac = ((cur == mask_id) & span.repeat_interleave(mc, 0)).sum(1).float().view(b, mc)[:, 0] / span.sum(1).clamp_min(1)
            active = (frac <= RATIO_ON) & (mc > 1)
            r_lr = lo.argsort(1).argsort(1).float(); r_rep = (-rep).argsort(1).argsort(1).float()
            score = {"lr": r_lr, "div": r_rep, "lrdiv": r_lr + r_rep}[rule] + 1e-3 * torch.rand(b, mc, device="cuda")
            pick = torch.where(active, score.argmax(1), torch.zeros_like(ar))
            n_guided += int(active.sum())
            x = X[ar, pick]
            if t == steps or not (x[:, plen:] == mask_id).any():
                for r in range(b):
                    memory.append(zn[r, pick[r]])
                break
            lp = logits.view(b, mc, gen_length, -1)[ar, pick]  # [b, G, V]
            gen = x[:, plen:]; masked = gen == mask_id
            probs = Fn.softmax(lp, dim=-1)
            cands = []
            for _ in range(m):
                g = lp.double()
                x0 = torch.argmax(g.exp() / (-torch.log(torch.rand_like(g))) ** temp if temp else g, dim=-1)
                conf = torch.gather(probs, -1, x0[..., None]).squeeze(-1)
                conf = torch.where(masked, conf, torch.full_like(conf, -float("inf")))
                c = x.clone()
                for r in range(b):
                    n_ = int(min(sched[r, t], masked[r].sum()))
                    if n_:
                        idx = torch.topk(conf[r], n_).indices
                        c[r, plen + idx] = x0[r, idx]
                cands.append(c)
            X = torch.stack(cands, 1)
        for r in range(b):
            outs.append(llm.decode(x[r, plen:].tolist()))
        print(f"[guided] {name}: {len(outs)}/{len(convs)} {time.time() - t0:.0f}s  guided steps so far {n_guided}", flush=True)
    return outs, src_ids, (time.time() - t0) / len(convs)


def cmd_gen(args):
    M = load_module("scripts/probes/llada_diversity_methods.py", "\ndef main()")
    D = load_module("scripts/probes/domain_dims_score.py", "\nap = argparse.ArgumentParser")
    rows, convs, clean, seeds = M.prompts(args.n)
    base = "B2"
    if args.mat:  # M2: the uid's general passage as material in the prompt, the same B canvas (general data mixed in)
        convs, _ = M.material_convs(rows, seeds, 0, M.MATERIAL_PLANS[0], 0); base = "M2"
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    md, od, mu, sd, _ = D.select_dims()
    sensor = Sensor(llm.model, md + od, mu, sd)
    for rule in args.arms.split(","):
        name = f"llada_{base}g{rule}{args.m}" if args.m > 1 else f"llada_{base}bi"  # m = 1: no guidance = whole-canvas base
        path = OUT / f"{name}.jsonl"
        if path.exists() and len(read(path)) >= len(rows):
            print(f"{name}: already there"); continue
        outs, src, sec = guided_generate(llm, sensor, convs, rows, seeds, rule, args.m, name, batch_size=args.batch_size)
        with open(path, "w") as fh:
            for i, (r, o) in enumerate(zip(rows, outs)):
                fh.write(json.dumps({"uid": r["uid"], "seed_ids": r["seed_ids"], "question": M.unecho(clean(o)), "method": name,
                                     "params": {"temp": 1.0, "b_rho": 0.85, "block": 128, "steps": 64, "m": args.m, "rule": rule, "ratio_on": RATIO_ON, "mat": args.mat},
                                     "source_seed": src[i], "seconds": round(sec, 2), "generator": "llada"}, ensure_ascii=False) + "\n")
        print(f"[guided] {name} done: {sec:.1f}s per problem -> {path}", flush=True)


# ----------------------------------------------------------------------------- measure (future-dllm): LLaDA-space + lexical skews
def cmd_measure(args):
    D = load_module("scripts/probes/domain_dims_score.py", "\nap = argparse.ArgumentParser")
    md, od, mu, sd, _ = D.select_dims()
    sc = D.Scorer(md, od, mu, sd)
    sets = torch.load(D.OUT / "sets.pt")["sets"]
    names = [n for n in args.sets.split(",") if (OUT / f"{n}.jsonl").exists()]
    g = torch.randperm(1000, generator=torch.Generator().manual_seed(0))[:128]
    gold = [json.loads(l)["instruction"] for l in open(ROOT / "data/train/gsm8k/gold_n1000.jsonl")]
    texts = {n: [r["question"] for r in read(OUT / f"{n}.jsonl")[:128]] for n in names}
    texts["gold (128)"] = [gold[i] for i in g.tolist()]
    stop = set("The A An In If He She They It On At For After When How Each Every There This What".split())
    L = ["| set | n | disc: eff. rank | full: eff. rank | d(test -> set) disc | d(test -> set) full | digit share | distinct names | money problems | sharing problems | words |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, qs in texts.items():
        Z, FULL, _ = sc.embed([q if q.strip() else "empty" for q in qs], want_tokens=False)
        _, e1 = D.diversity(Z, n=len(Z), reps=1); _, e2 = D.diversity(FULL, n=len(FULL), reps=1)
        toks = [t for q in qs for t in re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", q)]
        dig = sum(t[0].isdigit() for t in toks) / max(1, len(toks))
        nm = {w for q in qs for w in re.findall(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]+)\b", q) if w not in stop}
        money = sum(bool(re.search(r"\$|dollar|price|cost|pay|paid|buy|bought|sell|sold|discount|spend|spent|earn", q)) for q in qs) / len(qs)
        share = sum(bool(re.search(r"\bshare|split|give|gave|divid|equally", q)) for q in qs) / len(qs)
        words = sum(len(q.split()) for q in qs) / len(qs)
        L.append(f"| {n} | {len(qs)} | {e1:.1f} | {e2:.1f} | {D.coverage(sets['gsm8k_test']['Z'], Z):.4f} | {D.coverage(sets['gsm8k_test']['full'], FULL):.4f} | "
                 f"{dig:.3f} | {len(nm)} | {money:.2f} | {share:.2f} | {words:.0f} |")
    GD.mkdir(parents=True, exist_ok=True)
    (GD / "measure.md").write_text("\n".join(L))
    print("\n".join(L))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["train", "gen", "measure"])
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--m", type=int, default=4)
ap.add_argument("--arms", default="lrdiv,div")
ap.add_argument("--mat", type=int, default=0, help="1: M2 prompts (general passage as material) instead of the B prompts")
ap.add_argument("--sets", default="llada_B2,llada_B2bi,llada_B2lrdiv,llada_B2div,llada_B2glrdiv4,llada_B2gdiv4")
ap.add_argument("--model", default=str(ROOT / "model/LLaDA-8B-Instruct"))
args = ap.parse_args()
{"train": cmd_train, "gen": cmd_gen, "measure": cmd_measure}[args.cmd](args)
