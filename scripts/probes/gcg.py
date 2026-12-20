"""Global Context Guidance (Jeon & Ham, arXiv 2611.10577) on LLaDA for the B / M2 canvases (docs/LLADA_ONLY_PLAN.md 10.5).

GCG is guidance inside the model, no extra forward pass: in the blocks whose far-attending heads matter most, each
"global" head's output o_g is pushed away from what the block's "local" heads already explain,
    o_g <- o_g + s * (o_g - Proj_local(o_g)),   Proj_local(o) = A^T (A A^T + lam I)^-1 A o,  A = the k local heads' outputs,
with s = 0.3, lam = 1e-4. Heads: per block the top 25% by attention centre of mass (COM = sum_j alpha_ij |i - j|, averaged over
queries and denoising steps) are global, the bottom 25% local; blocks: the 25% whose infilling accuracy drops most when their
global heads are zeroed. Here the calibration is our own use: COM over B-canvas denoising (16 probe prompts, 64 steps) and
the block drop on infilling real GSM8K questions masked at 0.5 (the masked-view setting of 10.3).

  future-dllm python scripts/probes/gcg.py calibrate            -> data/synth/probe_methods/gcg/calib.pt, calib.md
  future-dllm python scripts/probes/gcg.py gen [--mat 1] [--s 0.3] -> data/synth/probe_methods/gsm8k/llada_B2bi_gcg.jsonl (M2bi_gcg)
"""
from __future__ import annotations

import argparse, json, math, random, sys, time, types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/synth/probe_methods/gsm8k"
GC = ROOT / "data/synth/probe_methods/gcg"
MASK_ID = 126336
P_HEADS, Q_BLOCKS = 0.25, 0.25
INSTRUCTION = "Write one new grade-school math word problem."


def load_module(rel, split_at):
    src = (ROOT / rel).read_text().split(split_at)[0]
    m = types.ModuleType(Path(rel).stem); m.__file__ = str(ROOT / rel)
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


class GCG:
    """Patches every block's scaled-dot-product attention. mode: off | com (accumulate COM) | prune (zero one block's
    global heads) | gcg (the guidance)."""

    def __init__(self, model, lam=1e-4):
        self.model = model
        self.blocks = list(model.model.transformer.blocks)
        self.n_blocks, self.n_heads = len(self.blocks), model.config.n_heads
        self.mode, self.lam, self.s = "off", lam, 0.3
        self.com_sum = torch.zeros(self.n_blocks, self.n_heads, dtype=torch.float64, device="cuda"); self.com_n = 0.0
        self.valid = None  # [B, T] query validity (attention mask), set by a pre-hook
        self.heads = None  # {"global": [[...] per block], "local": [[...] per block]}
        self.prune_block, self.targets = -1, set()
        for i, blk in enumerate(self.blocks):
            self._patch(blk, i)
        model.register_forward_pre_hook(self._pre, with_kwargs=True)

    def _pre(self, module, args, kwargs):
        am = kwargs.get("attention_mask")
        self.valid = am.bool() if am is not None else None

    def _patch(self, blk, idx):
        orig = blk._scaled_dot_product_attention

        def wrapped(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
            att = orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal)  # B, nh, T, hs
            if self.mode == "com":
                B, nh, T, hs = q.shape
                scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(hs)
                if attn_mask is not None:
                    scores = scores + attn_mask.float()
                alpha = scores.softmax(-1)
                pos = torch.arange(T, device=q.device)
                dist = (pos[:, None] - pos[None, :]).abs().float()
                com = (alpha * dist).sum(-1)  # B, nh, T
                valid = self.valid.float() if self.valid is not None else torch.ones(B, T, device=q.device)
                self.com_sum[idx] += (com * valid[:, None, :]).sum((0, 2)).double()
                if idx == 0:
                    self.com_n += float(valid.sum())
            elif self.mode == "prune" and idx == self.prune_block:
                att = att.clone(); att[:, self.heads["global"][idx]] = 0
            elif self.mode == "gcg" and idx in self.targets:
                G, Lh = self.heads["global"][idx], self.heads["local"][idx]
                A = att[:, Lh].permute(0, 2, 1, 3).float()          # B, T, k, hs
                O = att[:, G].permute(0, 2, 3, 1).float()           # B, T, hs, g
                k_ = A.shape[2]
                AAt = A @ A.transpose(-1, -2) + self.lam * torch.eye(k_, device=A.device)
                coef = torch.linalg.solve(AAt, A @ O)               # B, T, k, g
                P = A.transpose(-1, -2) @ coef                      # B, T, hs, g
                att = att.clone(); att[:, G] = (O + self.s * (O - P)).permute(0, 3, 1, 2).to(att.dtype)
            return att
        blk._scaled_dot_product_attention = wrapped

    def com(self):
        return (self.com_sum / max(self.com_n, 1.0)).float().cpu()

    def pick_heads(self, com):
        n = max(1, int(round(P_HEADS * self.n_heads)))
        order = com.argsort(dim=1, descending=True)
        self.heads = {"global": [order[i, :n].tolist() for i in range(self.n_blocks)], "local": [order[i, -n:].tolist() for i in range(self.n_blocks)]}
        return self.heads

    def install(self, calib, s):
        self.heads = calib["heads"]; self.targets = set(calib["targets"]); self.s = s; self.mode = "gcg"


# ----------------------------------------------------------------------------- infilling accuracy on real GSM8K questions
def infill_batches(tok, n, ratio, batch_size, seed=1):
    import pandas as pd
    rng = random.Random(seed)
    qs = pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet")["question"].tolist(); rng.shuffle(qs); qs = qs[:n]
    tmpl = tok.apply_chat_template([{"role": "user", "content": INSTRUCTION}, {"role": "assistant", "content": "XRESPONSEX"}], tokenize=False)
    tmpl = tmpl.split("XRESPONSEX")[0] + "XRESPONSEX" + tmpl.split("XRESPONSEX")[1].split("<|start_header_id|>")[0]
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in range(0, len(qs), batch_size):
        texts = qs[s: s + batch_size]
        prompts = [tmpl.replace("XRESPONSEX", t) for t in texts]
        enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left", return_offsets_mapping=True, add_special_tokens=False)
        ids, att, off = enc.input_ids, enc.attention_mask, enc.offset_mapping
        is_r = torch.zeros_like(att, dtype=torch.bool)
        for k, t in enumerate(texts):
            q0 = prompts[k].index(t); q1 = q0 + len(t)
            is_r[k] = torch.tensor([(a < q1 and b > q0) for a, b in off[k].tolist()]) & att[k].bool()
        m = is_r & (torch.rand(ids.shape, generator=g) < ratio)
        x = ids.clone(); x[m] = MASK_ID
        out.append((x.cuda(), att.cuda(), m.cuda(), ids.cuda()))
    return out


@torch.no_grad()
def infill_acc(model, batches):
    hit = tot = 0
    for x, att, m, ids in batches:
        pred = model(input_ids=x, attention_mask=att).logits.argmax(-1)
        hit += int((pred[m] == ids[m]).sum()); tot += int(m.sum())
    return hit / max(1, tot)


# ----------------------------------------------------------------------------- calibrate
def cmd_calibrate(args):
    M = load_module("scripts/probes/llada_diversity_methods.py", "\ndef main()")
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    g = GCG(llm.model)
    rows, convs, clean, seeds = M.prompts(args.n_com)
    a = argparse.Namespace(name="gcg_com", temp=1.0, b_rho=0.85, c_lam=0.0, batch_size=args.batch_size, bridge=0, edge_rho=0.5,
                           open_tokens=8, release=0.0, mat=0, seed_prompt=0, skel=0, skel_keep=1.0, mplan=0, hard=0)
    g.mode = "com"
    torch.manual_seed(0)
    M.generate(llm, convs, rows, seeds, a, gen_length=128, block=128, steps=64)
    g.mode = "off"
    com = g.com(); heads = g.pick_heads(com)
    print(f"[gcg] COM over {args.n_com} B-canvas problems x 64 steps; per-block mean COM {[round(float(c), 1) for c in com.mean(1)]}", flush=True)
    batches = {r: infill_batches(llm.tok, args.n_infill, r, args.batch_size) for r in (0.5, 0.85)}
    base = {r: infill_acc(llm.model, batches[r]) for r in batches}
    print(f"[gcg] infilling accuracy, no intervention: {base}", flush=True)
    drops = []
    g.mode = "prune"
    for i in range(g.n_blocks):
        g.prune_block = i
        acc = infill_acc(llm.model, batches[0.5])
        drops.append(base[0.5] - acc)
    g.mode = "off"
    # local-head control: zero the local heads of each block instead (is the global/local split meaningful?)
    local_drops = []
    saved = g.heads["global"]; g.heads = {"global": g.heads["local"], "local": saved}
    g.mode = "prune"
    for i in range(g.n_blocks):
        g.prune_block = i
        local_drops.append(base[0.5] - infill_acc(llm.model, batches[0.5]))
    g.mode = "off"; g.heads = {"global": saved, "local": g.heads["global"]}
    nq = max(1, int(round(Q_BLOCKS * g.n_blocks)))
    targets = torch.tensor(drops).argsort(descending=True)[:nq].tolist()
    calib = {"com": com, "heads": heads, "drops": drops, "local_drops": local_drops, "targets": sorted(targets), "base_acc": base}
    GC.mkdir(parents=True, exist_ok=True)
    torch.save(calib, GC / "calib.pt")
    # effect of GCG itself on infilling
    res = {}
    for s in (0.1, 0.3, 0.5):
        g.install(calib, s)
        res[s] = {r: infill_acc(llm.model, batches[r]) for r in batches}
    g.mode = "off"
    L = ["# GCG calibration on LLaDA-8B-Instruct (our canvases)", "",
         f"COM averaged over {args.n_com} B-canvas problems x 64 denoising steps (whole canvas). Global heads = top {int(P_HEADS*100)}% COM per block, local = bottom {int(P_HEADS*100)}%.",
         f"Block sensitivity = drop of infilling accuracy on {args.n_infill} real GSM8K questions masked at 0.5 when the block's global heads are zeroed; targets = top {nq} blocks.", "",
         "| block | mean COM | global heads COM | local heads COM | drop (global zeroed) | drop (local zeroed) | target |", "|---|---|---|---|---|---|---|"]
    for i in range(g.n_blocks):
        L.append(f"| {i} | {float(com[i].mean()):.1f} | {float(com[i, heads['global'][i]].mean()):.1f} | {float(com[i, heads['local'][i]].mean()):.1f} | "
                 f"{drops[i]:+.4f} | {local_drops[i]:+.4f} | {'*' if i in targets else ''} |")
    L += ["", f"targets: {sorted(targets)}", "", "| infilling accuracy | r = 0.5 | r = 0.85 |", "|---|---|---|",
          f"| no intervention | {base[0.5]:.4f} | {base[0.85]:.4f} |"]
    for s in res:
        L.append(f"| GCG s = {s} | {res[s][0.5]:.4f} | {res[s][0.85]:.4f} |")
    (GC / "calib.md").write_text("\n".join(L))
    print("\n".join(L), flush=True)


# ----------------------------------------------------------------------------- gen
def cmd_gen(args):
    M = load_module("scripts/probes/llada_diversity_methods.py", "\ndef main()")
    rows, convs, clean, seeds = M.prompts(args.n)
    base = "B2"
    if args.mat:
        convs, _ = M.material_convs(rows, seeds, 0, M.MATERIAL_PLANS[0], 0); base = "M2"
    name = f"llada_{base}bi_gcg" + ("" if args.s == 0.3 else f"{args.s}")
    path = OUT / f"{name}.jsonl"
    if path.exists() and len(read(path)) >= len(rows):
        print(f"{name}: already there"); return
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    g = GCG(llm.model); g.install(torch.load(GC / "calib.pt"), args.s)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    a = argparse.Namespace(name=name, temp=1.0, b_rho=0.85, c_lam=0.0, batch_size=args.batch_size, bridge=0, edge_rho=0.5,
                           open_tokens=8, release=0.0, mat=args.mat, seed_prompt=0, skel=0, skel_keep=1.0, mplan=0, hard=0)
    outs, src, sec = M.generate(llm, convs, rows, seeds, a, gen_length=128, block=128, steps=64)
    with open(path, "w") as fh:
        for i, (r, o) in enumerate(zip(rows, outs)):
            fh.write(json.dumps({"uid": r["uid"], "seed_ids": r["seed_ids"], "question": M.unecho(clean(o)), "method": name,
                                 "params": {"temp": 1.0, "b_rho": 0.85, "block": 128, "steps": 64, "gcg_s": args.s, "mat": args.mat},
                                 "source_seed": src[i], "seconds": round(sec, 2), "generator": "llada"}, ensure_ascii=False) + "\n")
    print(f"[gcg] {name} done: {sec:.1f}s per problem -> {path}", flush=True)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["calibrate", "gen"])
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--n-com", type=int, default=16)
ap.add_argument("--n-infill", type=int, default=256)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--s", type=float, default=0.3)
ap.add_argument("--mat", type=int, default=0)
ap.add_argument("--model", default=str(ROOT / "model/LLaDA-8B-Instruct"))
args = ap.parse_args()
{"calibrate": cmd_calibrate, "gen": cmd_gen}[args.cmd](args)
