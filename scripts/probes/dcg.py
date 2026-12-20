"""Domain Context Guidance (DCG): the GCG mechanism (arXiv 2611.10577, guidance inside the attention, no extra forward)
re-aimed at the domain context (docs/LLADA_ONLY_PLAN.md 10.6).

Context spans of a generation input: DOM = the three seed example questions in the prompt + the kept seed tokens on the
canvas; RESP = the canvas (what is being written); MAT = the general passage (M2 prompts only).
  heads     per block, the share of a response query's attention that lands on DOM, averaged over queries, steps and prompts;
            top 25% = domain heads, bottom 25% = local heads (they attend to the response / the passage)
  blocks    zero a block's domain heads -> drop of infilling accuracy on real GSM8K questions placed on the canvas of the
            generation prompt (masked 0.5); top 25% blocks = targets
  detect    while denoising (no guidance), per step: the domain-attention share at the target blocks and the gold-vs-B
            classifier log-odds of the canvas (10.3) -> are drops in domain attention where the text goes off-domain?
  guidance  in the target blocks, domain heads only:
     fixed   o_d <- o_d + s (o_d - Proj_local(o_d))                         s = 0.3 (GCG form, domain heads as "global")
     adapt   the same with s_t = s_max * clip(1 - share_t / share_ref, 0, 1) per sample and block (only when domain attention sags)
     pasta   +beta on the attention logits from response queries to DOM keys (look at the examples more), beta = 1.0

  future-dllm python scripts/probes/dcg.py calibrate [--mat 0|1]   -> data/synth/probe_methods/dcg/calib_{B2,M2}.pt, calib_*.md
  future-dllm python scripts/probes/dcg.py detect    [--mat 0|1]   -> dcg/detect_*.md
  future-dllm python scripts/probes/dcg.py gen --arm fixed|adapt|pasta [--mat 0|1] -> data/synth/probe_methods/gsm8k/llada_{B2,M2}bi_dcg{arm}.jsonl
"""
from __future__ import annotations

import argparse, json, math, random, sys, time, types, zlib
from pathlib import Path

import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/synth/probe_methods/gsm8k"
DC = ROOT / "data/synth/probe_methods/dcg"
P_HEADS, Q_BLOCKS = 0.25, 0.25
GEN, STEPS, RHO = 128, 64, 0.85


def load_module(rel, split_at):
    src = (ROOT / rel).read_text().split(split_at)[0]
    m = types.ModuleType(Path(rel).stem); m.__file__ = str(ROOT / rel)
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


# ----------------------------------------------------------------------------- the attention patch
class DCG:
    """mode: off | share (accumulate per-head domain share; also per-sample share at target blocks) | prune | fixed | adapt | pasta.
    spans: dict with bool [B, T] tensors dom, resp (and mat), set before each forward."""

    def __init__(self, model, lam=1e-4):
        self.blocks = list(model.model.transformer.blocks)
        self.n_blocks, self.n_heads = len(self.blocks), model.config.n_heads
        self.mode, self.lam = "off", lam
        self.s, self.s_max, self.beta = 0.3, 0.6, 1.0
        self.spans = None
        self.share_sum = torch.zeros(self.n_blocks, self.n_heads, dtype=torch.float64, device="cuda"); self.share_n = 0.0
        self.heads, self.targets, self.share_ref = None, set(), None
        self.prune_block = -1
        self.step_share = {}  # block -> [B] domain share of the domain heads at response queries (last forward)
        for i, blk in enumerate(self.blocks):
            self._patch(blk, i)

    def _alpha(self, q, k, attn_mask, heads=None):
        qh = q if heads is None else q[:, heads]; kh = k if heads is None else k[:, heads]
        scores = (qh.float() @ kh.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        if attn_mask is not None:
            scores = scores + attn_mask.float()
        return scores, scores.softmax(-1)

    def _dom_share(self, alpha):
        """alpha [B, h, T, T] -> share [B, h]: attention from response queries that lands on DOM keys."""
        resp, dom = self.spans["resp"].float(), self.spans["dom"].float()
        mass = (alpha * dom[:, None, None, :]).sum(-1)              # B, h, T  (per query)
        return (mass * resp[:, None, :]).sum(-1) / resp.sum(-1).clamp_min(1)[:, None]

    def _patch(self, blk, idx):
        orig = blk._scaled_dot_product_attention

        def wrapped(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
            att = orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal)  # B, nh, T, hs
            if self.mode == "off" or self.spans is None:
                return att
            if self.mode == "share":
                _, alpha = self._alpha(q, k, attn_mask)
                sh = self._dom_share(alpha)                                   # B, nh
                self.share_sum[idx] += sh.sum(0).double()
                if idx == 0:
                    self.share_n += float(sh.shape[0])
                if self.heads is not None and idx in self.targets:
                    self.step_share[idx] = sh[:, self.heads["dom"][idx]].mean(1).detach()
                return att
            if self.mode == "prune":
                if idx == self.prune_block:
                    att = att.clone(); att[:, self.heads["dom"][idx]] = 0
                return att
            if idx not in self.targets:
                return att
            G, Lh = self.heads["dom"][idx], self.heads["local"][idx]
            if self.mode == "pasta":
                scores, _ = self._alpha(q, k, attn_mask, heads=G)             # B, g, T, T
                bias = self.beta * (self.spans["resp"].float()[:, None, :, None] * self.spans["dom"].float()[:, None, None, :])
                alpha = (scores + bias).softmax(-1)
                new = alpha @ v[:, G].float()                                  # B, g, T, hs
                att = att.clone(); att[:, G] = new.to(att.dtype)
                self.step_share[idx] = self._dom_share(alpha).mean(1).detach()
                return att
            # fixed / adapt: residual of the domain heads w.r.t. the local heads' row space
            A = att[:, Lh].permute(0, 2, 1, 3).float()                        # B, T, k, hs
            O = att[:, G].permute(0, 2, 3, 1).float()                         # B, T, hs, g
            k_ = A.shape[2]
            coef = torch.linalg.solve(A @ A.transpose(-1, -2) + self.lam * torch.eye(k_, device=A.device), A @ O)
            P = A.transpose(-1, -2) @ coef                                    # B, T, hs, g
            if self.mode == "adapt":
                _, alpha = self._alpha(q, k, attn_mask, heads=G)
                sh = self._dom_share(alpha).mean(1)                           # B
                self.step_share[idx] = sh.detach()
                s = (self.s_max * (1 - sh / self.share_ref[idx]).clamp(0, 1))[:, None, None, None]
            else:
                s = self.s
            att = att.clone(); att[:, G] = (O + s * (O - P)).permute(0, 3, 1, 2).to(att.dtype)
            return att
        blk._scaled_dot_product_attention = wrapped

    def pick_heads(self, share):
        n = max(1, int(round(P_HEADS * self.n_heads)))
        order = share.argsort(dim=1, descending=True)
        self.heads = {"dom": [order[i, :n].tolist() for i in range(self.n_blocks)], "local": [order[i, -n:].tolist() for i in range(self.n_blocks)]}
        return self.heads

    def install(self, calib, mode, s=0.3, s_max=0.6, beta=1.0):
        self.heads, self.targets, self.share_ref = calib["heads"], set(calib["targets"]), calib["share_ref"].cuda()
        self.mode, self.s, self.s_max, self.beta = mode, s, s_max, beta


# ----------------------------------------------------------------------------- inputs: prompts, canvases, spans
class Inputs:
    def __init__(self, llm, n, mat):
        self.M = load_module("scripts/probes/llada_diversity_methods.py", "\ndef main()")
        self.rows, self.convs, self.clean, self.seeds = self.M.prompts(n)
        self.mat_text = {}
        if mat:
            self.convs, _ = self.M.material_convs(self.rows, self.seeds, 0, self.M.MATERIAL_PLANS[0], 0)
            plan = {p["uid"]: p for p in self.M.read(self.M.MATERIAL_PLANS[0])}
            self.mat_text = {r["uid"]: plan[r["uid"]]["material"] for r in self.rows}
        self.by_id = {s["id"]: s for s in self.seeds}
        self.tok, self.mask_id = llm.tok, llm.mask_id
        self.prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in self.convs]

    def batch(self, s, bs, canvas_text=None, ratio=None, rng=None):
        """x [B, T], attn, spans, plen, src ids. canvas_text: dict uid -> text to put on the canvas (gold infilling) instead of the
        B seed canvas; ratio: its mask ratio. rng: the B canvas stream (random.Random(0) for the llada_B2bi canvases)."""
        idx = list(range(s, min(s + bs, len(self.rows))))
        texts = [self.prompts[i] for i in idx]
        enc = self.tok(texts, return_tensors="pt", padding=True, padding_side="left", return_offsets_mapping=True, add_special_tokens=False)
        ids, att, off = enc.input_ids, enc.attention_mask, enc.offset_mapping
        b, plen = ids.shape; T = plen + GEN
        x = torch.full((b, T), self.mask_id, dtype=torch.long); x[:, :plen] = ids
        dom = torch.zeros(b, T, dtype=torch.bool); mat = torch.zeros(b, T, dtype=torch.bool); resp = torch.zeros(b, T, dtype=torch.bool)
        resp[:, plen:] = True
        masked_true = torch.full((b, T), -1, dtype=torch.long)  # for infilling accuracy: the true token at masked canvas positions
        src_ids = []
        for r_, i in enumerate(idx):
            r = self.rows[i]
            spans = [self.by_id[sid]["question"] for sid in r["seed_ids"]]
            for sp in spans:
                q0 = texts[r_].find(sp)
                if q0 >= 0:
                    q1 = q0 + len(sp)
                    dom[r_, :plen] |= torch.tensor([(a < q1 and b_ > q0) for a, b_ in off[r_].tolist()]) & att[r_].bool()
            if r["uid"] in self.mat_text:
                mt = self.mat_text[r["uid"]]; q0 = texts[r_].find(mt)
                if q0 >= 0:
                    q1 = q0 + len(mt)
                    mat[r_, :plen] |= torch.tensor([(a < q1 and b_ > q0) for a, b_ in off[r_].tolist()]) & att[r_].bool()
            if canvas_text is not None:
                tid = self.tok(canvas_text[r["uid"]], add_special_tokens=False)["input_ids"][: GEN - 8]
                g = torch.Generator().manual_seed(zlib.crc32(r["uid"].encode()))
                m = torch.rand(len(tid), generator=g) < ratio
                for p_, (t, mm) in enumerate(zip(tid, m.tolist())):
                    x[r_, plen + p_] = self.mask_id if mm else t
                    if mm:
                        masked_true[r_, plen + p_] = t
                    else:
                        dom[r_, plen + p_] = True
                src_ids.append("gold")
            else:
                src = random.Random(r["uid"]).choice([q for q in self.seeds if q["id"] not in r["seed_ids"]])
                tid = self.tok(src["question"], add_special_tokens=False)["input_ids"][: GEN - 8]
                tid = [self.mask_id if rng.random() < RHO else t for t in tid]
                x[r_, plen:plen + len(tid)] = torch.tensor(tid)
                dom[r_, plen:plen + len(tid)] = torch.tensor([t != self.mask_id for t in tid])
                src_ids.append(src["id"])
        attn = torch.cat([att, torch.ones(b, GEN, dtype=att.dtype)], 1)
        spans = {"dom": dom.cuda(), "resp": resp.cuda(), "mat": mat.cuda()}
        return x.cuda(), attn.cuda(), spans, plen, src_ids, masked_true.cuda()


@torch.no_grad()
def denoise(llm, dcg, x, attn, plen, sensor=None, trace=None, temp=1.0):
    """Whole-canvas confidence unmasking, 64 steps (the llada_B2bi decoding). trace: list to append per-step (share, log-odds)."""
    model, mask_id = llm.model, llm.mask_id
    tok = llm.tok; eos = tok.eos_token_id; eot = tok.convert_tokens_to_ids("<|eot_id|>")
    stop_ids = torch.tensor([eos, eot], device="cuda")
    b = x.shape[0]
    n_mask0 = (x[:, plen:] == mask_id).sum(1)
    sched = (n_mask0[:, None] // STEPS).repeat(1, STEPS)
    for r in range(b):
        sched[r, : n_mask0[r] % STEPS] += 1
    for t in range(STEPS):
        gen = x[:, plen:]; masked = gen == mask_id
        if not masked.any():
            break
        dcg.step_share = {}
        if sensor is not None:
            sensor.cap.clear()
        logits = model(x, attention_mask=attn).logits[:, plen:].float()
        if trace is not None:
            x0g = logits.argmax(-1)
            valid = ~torch.isin(gen, stop_ids) & ~torch.isin(x0g, stop_ids)
            _, lo = sensor.features(plen, valid)
            sh = torch.stack(list(dcg.step_share.values())).mean(0) if dcg.step_share else torch.zeros(b, device="cuda")
            trace.append((t, masked.float().mean(1).cpu(), sh.cpu(), lo.cpu()))
        g = logits.double()
        x0 = torch.argmax(g.exp() / (-torch.log(torch.rand_like(g))) ** temp if temp else g, dim=-1)
        conf = torch.gather(Fn.softmax(logits, dim=-1), -1, x0[..., None]).squeeze(-1)
        conf = torch.where(masked, conf, torch.full_like(conf, -float("inf")))
        for r in range(b):
            n_ = int(min(sched[r, t], masked[r].sum()))
            if n_:
                pick = torch.topk(conf[r], n_).indices
                gen[r, pick] = x0[r, pick]
    return [llm.decode(x[r, plen:].tolist()) for r in range(b)]


@torch.no_grad()
def infill_acc(llm, dcg, inp, gold, bs, ratio=0.5, collect_share=False):
    hit = tot = 0; shares = {}
    for s in range(0, len(inp.rows), bs):
        x, attn, spans, plen, _, true = inp.batch(s, bs, canvas_text=gold, ratio=ratio)
        dcg.spans = spans; dcg.step_share = {}
        pred = llm.model(input_ids=x, attention_mask=attn).logits.argmax(-1)
        m = true >= 0
        hit += int((pred[m] == true[m]).sum()); tot += int(m.sum())
        if collect_share:
            for i_, v in dcg.step_share.items():
                shares.setdefault(i_, []).append(v)
    return hit / max(1, tot), {i_: torch.cat(v).mean().item() for i_, v in shares.items()}


def gold_canvas(inp):
    import pandas as pd
    qs = pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet")["question"].tolist()
    rng = random.Random(7); rng.shuffle(qs)
    return {r["uid"]: qs[i] for i, r in enumerate(inp.rows)}


def tag(mat):
    return "M2" if mat else "B2"


# ----------------------------------------------------------------------------- calibrate
def cmd_calibrate(args):
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    dcg = DCG(llm.model)
    inp = Inputs(llm, args.n, args.mat)
    # 1. head shares over unguided denoising of the first n_com prompts
    dcg.mode = "share"; rng = random.Random(0); torch.manual_seed(0)
    for s in range(0, args.n_com, args.batch_size):
        x, attn, spans, plen, _, _ = inp.batch(s, min(args.batch_size, args.n_com - s), rng=rng)
        dcg.spans = spans
        denoise(llm, dcg, x, attn, plen)
    share = (dcg.share_sum / max(dcg.share_n, 1)).float().cpu()
    heads = dcg.pick_heads(share)
    print(f"[dcg] domain share per block (mean over heads): {[round(float(v), 3) for v in share.mean(1)]}", flush=True)
    # 2. block sensitivity: infilling real GSM8K questions on the canvas of the generation prompt
    gold = gold_canvas(inp)
    dcg.mode = "off"
    base, _ = infill_acc(llm, dcg, inp, gold, args.batch_size)
    dcg.mode = "prune"; drops = []
    for i in range(dcg.n_blocks):
        dcg.prune_block = i
        acc, _ = infill_acc(llm, dcg, inp, gold, args.batch_size); drops.append(base - acc)
    saved = dcg.heads; dcg.heads = {"dom": saved["local"], "local": saved["dom"]}; ldrops = []
    for i in range(dcg.n_blocks):
        dcg.prune_block = i
        acc, _ = infill_acc(llm, dcg, inp, gold, args.batch_size); ldrops.append(base - acc)
    dcg.heads = saved
    nq = max(1, int(round(Q_BLOCKS * dcg.n_blocks)))
    targets = sorted(torch.tensor(drops).argsort(descending=True)[:nq].tolist())
    dcg.targets = set(targets)
    # 3. reference domain share at the target blocks (gold on the canvas)
    dcg.mode = "share"; dcg.share_sum.zero_(); dcg.share_n = 0.0
    _, ref = infill_acc(llm, dcg, inp, gold, args.batch_size, collect_share=True)
    share_ref = torch.zeros(dcg.n_blocks)
    for i_, v in ref.items():
        share_ref[i_] = v
    calib = {"share": share, "heads": heads, "drops": drops, "local_drops": ldrops, "targets": targets, "share_ref": share_ref, "base_acc": base}
    DC.mkdir(parents=True, exist_ok=True)
    torch.save(calib, DC / f"calib_{tag(args.mat)}.pt")
    # 4. effect on infilling
    res = {}
    for mode, kw in (("fixed", {"s": 0.3}), ("adapt", {"s_max": 0.6}), ("pasta", {"beta": 1.0})):
        dcg.install(calib, mode, **kw)
        res[mode], _ = infill_acc(llm, dcg, inp, gold, args.batch_size)
    dcg.mode = "off"
    L = [f"# DCG calibration ({tag(args.mat)} prompts)", "",
         f"Domain share = attention from canvas queries to DOM (seed examples in the prompt + kept seed tokens), averaged over {args.n_com} problems x 64 steps. "
         f"Domain heads = top {int(P_HEADS*100)}% per block, local = bottom {int(P_HEADS*100)}%. Block drop = infilling accuracy on {args.n} real GSM8K questions "
         f"placed on the canvas (masked 0.5) when the block's domain heads are zeroed (base {base:.4f}).", "",
         "| block | mean domain share | domain heads | local heads | drop (domain zeroed) | drop (local zeroed) | share_ref | target |", "|---|---|---|---|---|---|---|---|"]
    for i in range(dcg.n_blocks):
        L.append(f"| {i} | {float(share[i].mean()):.3f} | {float(share[i, heads['dom'][i]].mean()):.3f} | {float(share[i, heads['local'][i]].mean()):.3f} | "
                 f"{drops[i]:+.4f} | {ldrops[i]:+.4f} | {float(share_ref[i]):.3f} | {'*' if i in targets else ''} |")
    L += ["", f"targets: {targets}", "", "| infilling accuracy (r = 0.5) | |", "|---|---|", f"| no intervention | {base:.4f} |"]
    for mode in res:
        L.append(f"| DCG {mode} | {res[mode]:.4f} |")
    (DC / f"calib_{tag(args.mat)}.md").write_text("\n".join(L))
    print("\n".join(L), flush=True)


# ----------------------------------------------------------------------------- detect
def cmd_detect(args):
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    dcg = DCG(llm.model)
    calib = torch.load(DC / f"calib_{tag(args.mat)}.pt")
    dcg.heads, dcg.targets, dcg.share_ref = calib["heads"], set(calib["targets"]), calib["share_ref"].cuda()
    inp = Inputs(llm, args.n, args.mat)
    GG = load_module("scripts/probes/guided_gen.py", "\nap = argparse.ArgumentParser")
    D = load_module("scripts/probes/domain_dims_score.py", "\nap = argparse.ArgumentParser")
    md, od, mu, sd, _ = D.select_dims()
    sensor = GG.Sensor(llm.model, md + od, mu, sd)
    dcg.mode = "share"; rng = random.Random(0); torch.manual_seed(0)
    trace, finals = [], []
    for s in range(0, args.n_com, args.batch_size):
        x, attn, spans, plen, _, _ = inp.batch(s, min(args.batch_size, args.n_com - s), rng=rng)
        dcg.spans = spans
        tr = []
        outs = denoise(llm, dcg, x, attn, plen, sensor=sensor, trace=tr)
        trace.append(tr); finals += outs
    # per (problem, step) arrays
    import numpy as np
    from scipy.stats import spearmanr
    rows = []
    for bi, tr in enumerate(trace):
        for (t, mf, sh, lo) in tr:
            for r in range(len(mf)):
                rows.append((bi, r, t, float(mf[r]), float(sh[r]), float(lo[r])))
    A = np.array(rows)
    prob = A[:, 0] * 1000 + A[:, 1]
    # within-problem: does a step-to-step drop in domain share go with a drop in log-odds?
    d_sh, d_lo = [], []
    per_prob_corr = []
    for p in np.unique(prob):
        m = prob == p; sh, lo = A[m, 4], A[m, 5]
        if len(sh) > 8:
            d_sh += list(np.diff(sh)); d_lo += list(np.diff(lo))
            c = spearmanr(sh, lo).correlation
            if not np.isnan(c):
                per_prob_corr.append(c)
    final_lo = {p: A[prob == p, 5][-1] for p in np.unique(prob)}
    mean_sh = {p: A[prob == p, 4].mean() for p in np.unique(prob)}
    late_sh = {p: A[(prob == p) & (A[:, 3] <= 0.5), 4].mean() for p in np.unique(prob)}
    ps = list(final_lo)
    L = [f"# DCG detection analysis ({tag(args.mat)}, {args.n_com} problems x 64 steps, no guidance)", "",
         f"domain share = attention of canvas queries on DOM at the target blocks' domain heads {sorted(dcg.targets)}; log-odds = gold-vs-B classifier (10.3) on the canvas.", "",
         f"- Spearman(step-to-step change in domain share, change in log-odds) over all steps: {spearmanr(d_sh, d_lo).correlation:.3f} (n = {len(d_sh)})",
         f"- within-problem Spearman(domain share, log-odds) across steps, mean over problems: {np.mean(per_prob_corr):.3f} (sd {np.std(per_prob_corr):.3f})",
         f"- across problems: Spearman(mean domain share, final log-odds) {spearmanr([mean_sh[p] for p in ps], [final_lo[p] for p in ps]).correlation:.3f}; "
         f"Spearman(domain share in the second half of denoising, final log-odds) {spearmanr([late_sh[p] for p in ps], [final_lo[p] for p in ps]).correlation:.3f}",
         f"- domain share by masked fraction: " + ", ".join(f"{hi:.2f}-{lo_:.2f}: {A[(A[:,3] <= hi) & (A[:,3] > lo_), 4].mean():.3f}" for hi, lo_ in ((1.0, 0.75), (0.75, 0.5), (0.5, 0.25), (0.25, 0.0))),
         f"- share_ref (gold on the canvas) at the target blocks: {[round(float(calib['share_ref'][i]), 3) for i in sorted(dcg.targets)]}", ""]
    order = sorted(ps, key=lambda p: final_lo[p])
    L.append("lowest final log-odds (most off-domain) problems and their mean domain share:")
    for p in order[:3]:
        bi, r = int(p // 1000), int(p % 1000)
        L.append(f"- share {mean_sh[p]:.3f}, log-odds {final_lo[p]:+.2f}: {finals[bi * args.batch_size + r][:200]}")
    L.append("highest:")
    for p in order[-3:]:
        bi, r = int(p // 1000), int(p % 1000)
        L.append(f"- share {mean_sh[p]:.3f}, log-odds {final_lo[p]:+.2f}: {finals[bi * args.batch_size + r][:200]}")
    (DC / f"detect_{tag(args.mat)}.md").write_text("\n".join(L))
    print("\n".join(L), flush=True)


# ----------------------------------------------------------------------------- gen
def cmd_gen(args):
    from llada_chat import LLaDAChat
    name = f"llada_{tag(args.mat)}bi_dcg{args.arm}"
    path = OUT / f"{name}.jsonl"
    if path.exists() and len(read(path)) >= args.n:
        print(f"{name}: already there"); return
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    dcg = DCG(llm.model)
    calib = torch.load(DC / f"calib_{tag(args.mat)}.pt")
    dcg.install(calib, args.arm, s=args.s, s_max=args.s_max, beta=args.beta)
    inp = Inputs(llm, args.n, args.mat)
    rng = random.Random(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    outs, srcs, t0 = [], [], time.time()
    for s in range(0, args.n, args.batch_size):
        x, attn, spans, plen, src, _ = inp.batch(s, args.batch_size, rng=rng)
        dcg.spans = spans
        outs += denoise(llm, dcg, x, attn, plen); srcs += src
        print(f"[dcg] {name}: {len(outs)}/{args.n} {time.time() - t0:.0f}s", flush=True)
    sec = (time.time() - t0) / args.n
    with open(path, "w") as fh:
        for i, (r, o) in enumerate(zip(inp.rows, outs)):
            fh.write(json.dumps({"uid": r["uid"], "seed_ids": r["seed_ids"], "question": inp.M.unecho(inp.clean(o)), "method": name,
                                 "params": {"temp": 1.0, "b_rho": RHO, "block": GEN, "steps": STEPS, "dcg": args.arm, "s": args.s, "s_max": args.s_max, "beta": args.beta, "mat": args.mat},
                                 "source_seed": srcs[i], "seconds": round(sec, 2), "generator": "llada"}, ensure_ascii=False) + "\n")
    print(f"[dcg] {name} done: {sec:.1f}s per problem -> {path}", flush=True)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["calibrate", "detect", "gen"])
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--n-com", type=int, default=16)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--mat", type=int, default=0)
ap.add_argument("--arm", default="fixed", choices=["fixed", "adapt", "pasta"])
ap.add_argument("--s", type=float, default=0.3)
ap.add_argument("--s-max", type=float, default=0.6)
ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--model", default=str(ROOT / "model/LLaDA-8B-Instruct"))
args = ap.parse_args()
{"calibrate": cmd_calibrate, "detect": cmd_detect, "gen": cmd_gen}[args.cmd](args)
