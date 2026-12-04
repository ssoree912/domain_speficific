"""Steer DiffusionGemma's problems toward real GSM8K problems with activation steering (docs/DLLM_SKELETON.md 10.7).

At 1k, the student tracked how close the training problems are to real ones, not their diversity (10.5). Here the
steering vector points from our synthetic problems to the real seed problems. It is added to the diffusion decoder's
hidden states while the canvas is denoised. There are two variants:
  whole   all dimensions (mean-difference steering, as in CAA)
  CDS     only the top-k "domain-critical" dimensions, the dimensions with the largest mean |activation| on the
          real problems (Critical Dimension Steering, Roh, Cho, Kim, ACL 2026, arXiv 2603.00029)

vectors  For each of 100 Naive prompts (rows 128..227 of data/synth/aug_naive: not the 128 probe prompts) the decoder
         sees two clean canvases. Each canvas is the thinking prefix + a problem + the tail the sampler writes after a
         problem. The two problems are:
           D+  a real seed problem (each of the 100 seeds once, never one of the prompt's three examples)
           D-  the Naive dLLM problem generated for that prompt (--neg naive), or the BC1 1k problem (--neg bc1)
         Hidden states at every decoder layer are averaged over the problem tokens, then over the 100 rows:
           v_l = mean(D+)_l - mean(D-)_l.
         Importance of dimension j (the paper's s_j): mean over layers and D+ rows of |token-mean h_{l,j}|.
gen      h_l <- h_l + alpha * (m * v_l) at the decoder layers in `layers`, at every canvas position, during the first
         `s_steps` denoising steps of the first canvas (0 = every step). m is all ones (whole) or the top-k dims (CDS).
         A spec can also turn on B / C of dllm_diversity_methods.py (b_rho, c_lam, c_steps).
         The decoder runs uncompiled here (forward hooks), so a steered run is slower than the stock sampler.

  ~/.conda/envs/diffgemma/bin/python scripts/probes/dllm_steering.py vectors --neg naive
  ~/.conda/envs/diffgemma/bin/python scripts/probes/dllm_steering.py gen --n 32 --outdir pilot \
      --spec "S_w_a05:alpha=0.5,layers=all" --spec "S_k300_a05:alpha=0.5,k=300,layers=all"
  /root/.venvs/embed/bin/python scripts/probes/dllm_diversity_methods.py report     (reads data/synth/probe_methods)
Output: data/synth/probe_methods/gsm8k/<name>.jsonl (or <outdir>/<name>.jsonl), vectors in steer_vectors_<neg>.pt"""
import argparse, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
_M = {"__file__": str(ROOT / "scripts/probes/dllm_diversity_methods.py")}
exec((ROOT / "scripts/probes/dllm_diversity_methods.py").read_text().split("\nap = argparse.ArgumentParser()")[0], _M)
OUT, CTRL, read, prompts, PREFIX_IDS = _M["OUT"], _M["CTRL"], _M["read"], _M["prompts"], _M["PREFIX_IDS"]
EOS = (1, 106, 50)
NEG = {"naive": ROOT / "data/synth/aug_naive/gsm8k/n1000/questions.jsonl",
       "bc1": ROOT / "data/synth/aug_naive_bc1/gsm8k/n1000/questions.jsonl"}


class Steer:
    on = False
    add = {}          # layer index -> tensor added to that layer's output (alpha * m * v_l), bf16
    steps = 0         # steer during the first `steps` denoising steps of the first canvas (0 = all)
    capture = None    # vectors stage: dict to fill with per-layer token-means, then stop the forward
    pos = None        # (B, L) float mask of the problem tokens in the canvas


class _Captured(Exception):
    pass


def decoder_layers(model):
    for name, mod in model.named_modules():
        if name.endswith("decoder.layers"):
            return mod
    raise SystemExit("no decoder.layers in the model")


def install(llm):
    """Forward hooks on every decoder layer + a step wrapper that turns steering on and off."""
    import torch
    layers = decoder_layers(llm.model)
    n_layers = len(layers)

    def hook(mod, inp, out):
        i = mod.layer_idx
        if Steer.capture is not None:
            w = Steer.pos.to(out.dtype)
            Steer.capture[i] = ((out.float() * w[..., None].float()).sum(1) / w.sum(1, keepdim=True).float()).cpu()
            if i == n_layers - 1:
                raise _Captured()
            return out
        if Steer.on and i in Steer.add:
            return out + Steer.add[i]
        return out

    for l in layers:
        l.register_forward_hook(hook)
    step = llm.model._denoising_step  # dllm_diversity_methods.patched_step, bound

    def steer_step(**kw):
        k = llm.model.generation_config.max_denoising_steps - int(kw["cur_step"])
        first = kw["input_ids"].shape[1] == CTRL.prompt_len
        Steer.on = bool(Steer.add) and first and (Steer.steps == 0 or k < Steer.steps)
        return step(**kw)

    llm.model._denoising_step = steer_step
    llm.model.generation_config.disable_compile = True  # hooks need the eager decoder
    return n_layers


def forced_canvases(tok, texts, L, prefix, tail):
    import torch
    canv, pos = [], []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"][: L - len(prefix) - len(tail)]
        c = list(prefix) + ids + list(tail)
        c += [tail[-1]] * (L - len(c))
        canv.append(c)
        p = [0.0] * L
        for j in range(len(prefix), len(prefix) + len(ids)):
            p[j] = 1.0
        pos.append(p)
    return torch.tensor(canv, device="cuda"), torch.tensor(pos, device="cuda")


def stage_vectors(args):
    import torch
    rows_all, convs_all, clean, seeds = prompts(228)
    rows, convs = rows_all[128:228], convs_all[128:228]
    neg = {r["uid"]: r["question"] for r in read(NEG[args.neg])}
    rows_convs = [(r, c) for r, c in zip(rows, convs) if r["uid"] in neg]
    used, pos_txt, neg_txt, keep = set(), [], [], []
    for r, c in rows_convs:  # each seed once, never one of the prompt's own examples
        s = next((s for s in seeds if s["id"] not in used and s["id"] not in r["seed_ids"]), None)
        if s is None:
            continue
        used.add(s["id"])
        pos_txt.append(s["question"]); neg_txt.append(neg[r["uid"]]); keep.append(c)
    print(f"[steer] vectors: {len(keep)} prompts, D+ = real seeds, D- = {args.neg}", flush=True)
    llm = _M["load"](args.batch_size)
    install(llm)
    tok, model = llm.tok, llm.model
    L = model.config.canvas_length
    prefix = PREFIX_IDS(tok)
    # the tail the stock sampler writes after a problem: generate a few and look
    enc = tok([llm.render(c) for c in keep[:8]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    CTRL.prompt_len = enc.input_ids.shape[1]
    with torch.inference_mode():
        g = model.generate(**enc, max_new_tokens=256)
    seqs = (g.sequences if hasattr(g, "sequences") else g)[:, enc.input_ids.shape[1]:].tolist()
    tails = []
    for s in seqs:
        p = next((j for j, t in enumerate(s) if t in EOS), None)
        tails.append(s[p:p + 8] if p is not None else [])
        print(f"[steer] canvas len {len(s)}, first EOS at {p}, tail {s[p:p + 8] if p is not None else None}", flush=True)
    tail = max(tails, key=tails.count) or [106]
    tail = tail[:2] if len(set(tail[1:])) <= 1 else tail  # an end token, then the filler it repeats
    print(f"[steer] tail used: {tail}", flush=True)
    H = {}
    for name, texts in (("pos", pos_txt), ("neg", neg_txt)):
        hs = []
        for s in range(0, len(keep), args.batch_size):
            enc = tok([llm.render(c) for c in keep[s:s + args.batch_size]], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            CTRL.prompt_len = enc.input_ids.shape[1]
            canv, Steer.pos = forced_canvases(tok, texts[s:s + args.batch_size], L, prefix, tail)
            Steer.capture = {}
            try:
                with torch.inference_mode():
                    model.generate(**enc, max_new_tokens=256, decoder_input_ids=canv)
            except _Captured:
                pass
            hs.append(torch.stack([Steer.capture[i] for i in sorted(Steer.capture)], 1))  # (B, layers, D)
            Steer.capture = None
        H[name] = torch.cat(hs).float()
        print(f"[steer] {name}: {tuple(H[name].shape)}", flush=True)
    mu_p, mu_n = H["pos"].mean(0), H["neg"].mean(0)
    v = mu_p - mu_n                                   # (layers, D)
    score = H["pos"].abs().mean(0).mean(0)            # s_j: mean over D+ rows of |token-mean|, then over layers
    path = OUT / f"steer_vectors_{args.neg}.pt"
    torch.save({"v": v, "mu_pos": mu_p, "mu_neg": mu_n, "score": score, "tail": tail, "neg": args.neg,
                "h_pos": H["pos"].half(), "h_neg": H["neg"].half()}, path)
    # diagnostics
    top = score.argsort(descending=True)
    print(f"[steer] top-10 dims by s_j: {top[:10].tolist()}  s_j {[round(float(score[j]), 1) for j in top[:10]]}  "
          f"median s_j {float(score.median()):.2f}", flush=True)
    for l in range(v.shape[0]):
        d = H["pos"][:, l] - H["neg"][:, l]
        proj_p, proj_n = H["pos"][:, l] @ v[l], H["neg"][:, l] @ v[l]
        thr = (proj_p.mean() + proj_n.mean()) / 2
        acc = ((proj_p > thr).float().mean() + (proj_n <= thr).float().mean()) / 2
        print(f"[steer] layer {l:2d}: |v| {float(v[l].norm()):8.2f}  |mu-| {float(mu_n[l].norm()):9.2f}  "
              f"ratio {float(v[l].norm() / mu_n[l].norm()):.3f}  split acc along v {float(acc):.2f}", flush=True)
    print(f"[steer] saved {path}", flush=True)


def stage_gen(args):
    import torch
    rows, convs, clean, seeds = prompts(args.n)
    out_dir = Path(args.outdir) if args.outdir else OUT
    if not out_dir.is_absolute():
        out_dir = OUT.parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for sp in args.spec:
        name, _, kv = sp.partition(":")
        a = argparse.Namespace(name=name, batch_size=args.batch_size, a_steps=0, a_eb=0.1, a_temp=1.0, a_content=1,
                               b_rho=None, c_lam=0.0, c_steps=12, alpha=0.0, k=0, layers="all", s_steps=0, neg=args.neg)
        for item in filter(None, kv.split(",")):
            k_, v_ = item.split("=")
            setattr(a, k_, v_ if k_ in ("layers", "neg") else (int(v_) if k_ in ("k", "s_steps", "c_steps", "a_steps") else float(v_)))
        a.path = out_dir / f"{name}.jsonl"
        if len(read(a.path)) >= len(rows):
            print(f"{name}: already there ({a.path})")
            continue
        specs.append(a)
    if not specs:
        return
    llm = _M["load"](args.batch_size)
    n_layers = install(llm)
    vecs = {}
    for a in specs:
        if a.alpha:
            if a.neg not in vecs:
                vecs[a.neg] = torch.load(OUT / f"steer_vectors_{a.neg}.pt")
            V = vecs[a.neg]
            v, score = V["v"], V["score"]
            m = torch.ones_like(score)
            if a.k:
                m = torch.zeros_like(score)
                m[score.argsort(descending=True)[: a.k]] = 1.0
            if a.layers == "all":
                ls = list(range(n_layers))
            elif "-" in a.layers:
                lo, hi = map(int, a.layers.split("-"))
                ls = list(range(lo, hi + 1))
            else:
                ls = [int(x) for x in a.layers.split("+")]
            Steer.add = {l: (a.alpha * m * v[l]).to("cuda", torch.bfloat16) for l in ls}
        else:
            Steer.add = {}
        Steer.steps = a.s_steps
        outs, src, sec = _M["run"](llm, convs, a, rows, seeds, clean)
        Steer.add = {}
        params = {k: getattr(a, k) for k in ("alpha", "k", "layers", "s_steps", "neg", "b_rho", "c_lam", "c_steps")}
        with open(a.path, "w") as fh:
            for i, (r, o) in enumerate(zip(rows, outs)):
                fh.write(json.dumps({"uid": r["uid"], "seed_ids": r["seed_ids"], "question": o, "method": a.name,
                                     "params": params, "source_seed": src[i] if src else None,
                                     "seconds": round(sec, 2), "generator": "dgemma"}, ensure_ascii=False) + "\n")
        print(f"[steer] {a.name} done: {sec:.1f}s per problem {params} -> {a.path}", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["vectors", "gen"])
ap.add_argument("--neg", default="naive", choices=list(NEG))
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--outdir", default="", help="gen: output dir (relative: under data/synth/probe_methods)")
ap.add_argument("--spec", action="append", default=[],
                help="gen: NAME:alpha=..,k=..,layers=all|a-b|i+j,s_steps=..,neg=..,b_rho=..,c_lam=..,c_steps=..")
args = ap.parse_args()
{"vectors": stage_vectors, "gen": stage_gen}[args.stage](args)
