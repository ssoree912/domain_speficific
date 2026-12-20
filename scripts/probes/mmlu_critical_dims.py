"""The paper's exact protocol (arXiv 2603.00029 §2.1, Table 1) on LLaDA and on an AR model, to decide whether the absence of
domain-critical dimensions in LLaDA (docs/LLADA_ONLY_PLAN.md §8) is a model difference or a measurement difference.

Protocol: MMLU subject, 100 test prompts split 50 identification / 50 evaluation (seed 0). Zero-shot prompt
  "The following are multiple choice questions (with answers) about {subject}.\\nYou must respond with a single alphabet
   character.\\n{question}\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\nAnswer:"
fed raw (no chat template; the paper's top-token tables start with <bos> "The"). Answer = argmax over the letter tokens
(A/B/C/D with and without a leading space) read at the next position: LLaDA gets one [MASK] token appended, the AR model
uses the last prompt position. Masking = zero hidden dimension j at the output of every transformer block (embedding not
masked), evaluate on the 50 evaluation prompts, for all d_model dimensions ("sweep") or for a candidate set ("cands":
top-100 statistical dims of the subject, top-30 masking dims of every swept subject of the same model, 100 random).
Statistics on the identification set: s_j = mean over layers/prompts of |token-mean activation| (clean prompt tokens) and,
for LLaDA, the same at the [MASK] position; 3-sigma activation frequency per dim for the discriminative analysis.

  python scripts/probes/mmlu_critical_dims.py sweep --model llada --subject high_school_mathematics [--dims all|cands]
  python scripts/probes/mmlu_critical_dims.py report
Results: data/synth/probe_methods/mmlu_dims/<model>/<subject>.json (resumable), report.md.
"""
from __future__ import annotations

import argparse, json, random, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/synth/probe_methods/mmlu_dims"
MODELS = {"llada": ROOT / "model/LLaDA-8B-Instruct", "llama": ROOT / "model/Llama-3.1-8B-Instruct"}
MASK_ID = 126336
N_ID, N_EVAL = 50, 50


def subject_name(s):
    return s.replace("_", " ")


def load_subject(subject, seed=0):
    from datasets import load_dataset
    d = load_dataset("cais/mmlu", subject, split="test")
    idx = list(range(len(d)))
    random.Random(seed).shuffle(idx)
    idx = idx[: N_ID + N_EVAL]
    rows = [d[i] for i in idx]
    return rows[:N_ID], rows[N_ID:]


def build_prompt(ex, subject):
    q = (f"The following are multiple choice questions (with answers) about {subject_name(subject)}.\n"
         f"You must respond with a single alphabet character.\n{ex['question'].strip()}\n")
    q += "".join(f"{l}. {str(c).strip()}\n" for l, c in zip("ABCD", ex["choices"])) + "Answer:"
    return q


class Net:
    def __init__(self, name):
        from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
        path = str(MODELS[name])
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if name == "llada":
            self.model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
            self.blocks = list(self.model.model.transformer.blocks)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
            self.blocks = list(self.model.model.layers)
        self.d = self.model.config.d_model if name == "llada" else self.model.config.hidden_size
        self.zero_dim: int | None = None
        self.capture: list | None = None
        for b in self.blocks:
            b.register_forward_hook(self._hook)
        letters = {}
        for l in "ABCD":
            ids = [self.tok.encode(l, add_special_tokens=False)[-1], self.tok.encode(" " + l, add_special_tokens=False)[-1]]
            letters[l] = sorted(set(ids))
        self.letters = letters  # letter -> token ids (with/without leading space)

    def _hook(self, module, inputs, output):
        x = output[0] if isinstance(output, tuple) else output
        if self.zero_dim is not None:
            x[..., self.zero_dim] = 0
        if self.capture is not None:
            self.capture.append(x.detach())
        return None  # in-place

    def encode(self, prompts):
        enc = self.tok(prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=True)
        ids, att = enc.input_ids, enc.attention_mask
        if self.name == "llada":
            ids = torch.cat([ids, torch.full((len(prompts), 1), MASK_ID)], 1)
            att = torch.cat([att, torch.ones(len(prompts), 1, dtype=att.dtype)], 1)
        return ids.cuda(), att.cuda()

    @torch.no_grad()
    def answer_logits(self, ids, att):
        out = self.model(input_ids=ids, attention_mask=att)
        return out.logits[:, -1].float()

    def score(self, logits, golds):
        """restricted accuracy (argmax over letter tokens) and unrestricted exact match (top-1 token is the letter)."""
        letter_scores = torch.stack([logits[:, self.letters[l]].max(-1).values for l in "ABCD"], 1)
        pred = letter_scores.argmax(-1).cpu()
        gold = torch.tensor(golds)
        acc = (pred == gold).float().mean().item()
        top = logits.argmax(-1).cpu().tolist()
        em = sum(self.tok.decode([t]).strip() == "ABCD"[g] for t, g in zip(top, golds)) / len(golds)
        return acc, em

    @torch.no_grad()
    def stats(self, ids, att):
        """per-dim statistics on a prompt batch: s_j over clean tokens, s_j at the answer position, and 3-sigma frequency."""
        self.capture = []
        self.model(input_ids=ids, attention_mask=att)
        hs = torch.stack(self.capture, 0).float()  # L, B, T, D
        self.capture = None
        m = att.bool()
        if self.name == "llada":  # exclude the [MASK] slot from the clean view
            m = m.clone(); m[:, -1] = False
        tok_mean = (hs * m[None, :, :, None]).sum(2) / m.sum(1)[None, :, None]  # L, B, D
        s_clean = tok_mean.abs().mean((0, 1))  # D
        s_ans = hs[:, :, -1].abs().mean((0, 1))  # D (LLaDA: mask slot; AR: last prompt token)
        # 3-sigma outlier frequency: per prompt, is |dim mean activation - mean over dims| > 3 sigma (per layer), frequency over prompts
        mu = tok_mean.mean(-1, keepdim=True); sd = tok_mean.std(-1, keepdim=True)
        active = ((tok_mean - mu).abs() > 3 * sd).float().mean(0)  # B, D (fraction of layers)
        freq = (active > 0).float().mean(0)  # D: fraction of prompts where the dim is a 3-sigma outlier in some layer
        return s_clean.cpu(), s_ans.cpu(), freq.cpu()


def cmd_sweep(args):
    out_dir = OUT / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{args.subject}.json"
    res = json.load(open(f)) if f.exists() else {}
    id_rows, ev_rows = load_subject(args.subject)
    net = Net(args.model)
    ev_prompts = [build_prompt(r, args.subject) for r in ev_rows]
    golds = [int(r["answer"]) for r in ev_rows]
    ids, att = net.encode(ev_prompts)
    if "baseline" not in res:
        acc, em = net.score(net.answer_logits(ids, att), golds)
        id_ids, id_att = net.encode([build_prompt(r, args.subject) for r in id_rows])
        s_clean, s_ans, freq = net.stats(id_ids, id_att)
        res.update({"model": args.model, "subject": args.subject, "d": net.d, "n_id": len(id_rows), "n_eval": len(ev_rows),
                    "baseline": {"acc": acc, "em": em}, "s_clean": s_clean.tolist(), "s_ans": s_ans.tolist(), "freq3s": freq.tolist(),
                    "mask": {}})
        json.dump(res, open(f, "w"))
        print(f"[{args.model} {args.subject}] baseline acc {acc:.2f} em {em:.2f}  d {net.d}  seq {ids.shape[1]}  "
              f"top s_clean {torch.tensor(res['s_clean']).topk(5).indices.tolist()}  top s_ans {torch.tensor(res['s_ans']).topk(5).indices.tolist()}", flush=True)
    else:
        print(f"[{args.model} {args.subject}] resuming: {len(res['mask'])} dims done, baseline acc {res['baseline']['acc']:.2f}", flush=True)
    if args.dims == "all":
        dims = list(range(net.d))
    else:
        dims = set(torch.tensor(res["s_clean"]).topk(100).indices.tolist()) | set(torch.tensor(res["s_ans"]).topk(100).indices.tolist())
        for g in out_dir.glob("*.json"):
            if g == f:
                continue
            other = json.load(open(g))
            if len(other.get("mask", {})) >= other["d"]:  # a full sweep
                ranked = sorted(other["mask"].items(), key=lambda kv: kv[1]["em"])
                dims |= {int(k) for k, _ in ranked[:30]}
        dims |= set(random.Random(0).sample(range(net.d), 100))
        dims = sorted(dims)
    todo = [d for d in dims if str(d) not in res["mask"]]
    print(f"[{args.model} {args.subject}] masking {len(todo)} dims ({args.dims})", flush=True)
    t0 = time.time()
    for k, d in enumerate(todo):
        net.zero_dim = d
        acc, em = net.score(net.answer_logits(ids, att), golds)
        net.zero_dim = None
        res["mask"][str(d)] = {"acc": acc, "em": em}
        if (k + 1) % 64 == 0 or k + 1 == len(todo):
            json.dump(res, open(f, "w"))
            worst = sorted(res["mask"].items(), key=lambda kv: kv[1]["em"])[:5]
            print(f"[{args.model} {args.subject}] {k + 1}/{len(todo)}  {(time.time() - t0) / (k + 1):.2f}s/dim  worst so far "
                  f"{[(int(a), round(b['em'], 2)) for a, b in worst]}", flush=True)
    json.dump(res, open(f, "w"))


def cmd_report(args):
    L = ["# Paper protocol (MMLU single-dimension masking) on LLaDA vs an AR model", "",
         "Metric: exact match of the greedy next token (the paper's metric; `em`). The letter-restricted accuracy (`acc`, argmax over A-D) is shown in parentheses where it differs: it stays high even when the model no longer emits a letter.", ""]
    all_res = {}
    for model_dir in sorted(OUT.glob("*")):
        if not model_dir.is_dir():
            continue
        for f in sorted(model_dir.glob("*.json")):
            r = json.load(open(f))
            all_res[(r["model"], r["subject"])] = r
    for model in sorted({m for m, _ in all_res}):
        L += [f"## {model}", ""]
        L += ["| subject | baseline EM (acc) | swept dims | rank-1 | rank-2 | rank-5 | rank-10 | rank-100 | top-10 masking dims | recall@10 by s_clean top-100 | by s_ans top-100 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        tops = {}
        for (m, s), r in sorted(all_res.items()):
            if m != model:
                continue
            base = r["baseline"]["em"]
            ranked = sorted(((int(k), v["em"]) for k, v in r["mask"].items()), key=lambda t: t[1])
            if not ranked:
                continue
            def rk(i):
                return f"{ranked[i][1]:.2f} ({ranked[i][1] - base:+.2f})" if len(ranked) > i else "-"
            top10 = [d for d, _ in ranked[:10]]
            tops[s] = top10
            sc = set(torch.tensor(r["s_clean"]).topk(100).indices.tolist()); sa = set(torch.tensor(r["s_ans"]).topk(100).indices.tolist())
            L.append(f"| {s} | {base:.2f} ({r['baseline']['acc']:.2f}) | {len(ranked)}/{r['d']} | {rk(0)} | {rk(1)} | {rk(4)} | {rk(9)} | {rk(99)} | "
                     f"{top10} | {len(set(top10) & sc) / 10:.2f} | {len(set(top10) & sa) / 10:.2f} |")
        L.append("")
        subs = list(tops)
        if len(subs) > 1:
            L += ["Overlap of the top-10 masking dims across subjects (the paper does not report this):", ""]
            for i in range(len(subs)):
                for j in range(i + 1, len(subs)):
                    inter = sorted(set(tops[subs[i]]) & set(tops[subs[j]]))
                    L.append(f"- {subs[i]} ∩ {subs[j]}: {len(inter)}/10 {inter}")
            common = set.intersection(*[set(v) for v in tops.values()])
            L += [f"- common to all {len(subs)} subjects: {sorted(common)}", ""]
        # drop distribution for full sweeps (paper Fig. 2 / A.1 bands)
        for (m, s), r in sorted(all_res.items()):
            if m != model or len(r["mask"]) < r["d"]:
                continue
            base = r["baseline"]["em"]
            drops = [v["em"] - base for v in r["mask"].values()]
            bands = {"<= -0.20": sum(d <= -0.2 for d in drops), "(-0.20,-0.10]": sum(-0.2 < d <= -0.1 for d in drops),
                     "(-0.10,-0.04]": sum(-0.1 < d <= -0.04 for d in drops), "(-0.04,-0.02]": sum(-0.04 < d <= -0.02 for d in drops),
                     "(-0.02,0.02)": sum(-0.02 < d < 0.02 for d in drops), ">= 0.02": sum(d >= 0.02 for d in drops)}
            L.append(f"- {s} full sweep, accuracy-change bands over {len(drops)} dims: " + ", ".join(f"{k}: {v}" for k, v in bands.items()))
            s_rank = {d: i for i, d in enumerate(torch.tensor(r["s_clean"]).argsort(descending=True).tolist())}
            ranked = sorted(((int(k), v["em"]) for k, v in r["mask"].items()), key=lambda t: t[1])[:10]
            L.append(f"  top-10 masking dims (EM, letter-restricted acc, s_clean rank): {[(d, round(e, 2), round(r['mask'][str(d)]['acc'], 2), s_rank[d]) for d, e in ranked]}")
        L.append("")
        # discriminative dims between the two high-school subjects (paper Fig. 3)
        a, b = all_res.get((model, "high_school_mathematics")), all_res.get((model, "high_school_biology"))
        if a and b:
            fa, fb = torch.tensor(a["freq3s"]), torch.tensor(b["freq3s"])
            diff = fa - fb
            math_only = [(d, round(fa[d].item(), 2), round(fb[d].item(), 2)) for d in diff.topk(8).indices.tolist()]
            bio_only = [(d, round(fa[d].item(), 2), round(fb[d].item(), 2)) for d in (-diff).topk(8).indices.tolist()]
            L += ["3-sigma activation frequency (identification set), math vs biology (dim, freq math, freq bio):",
                  f"- math-leaning: {math_only}", f"- biology-leaning: {bio_only}"]
            for name, dims, r in (("math-leaning in math", [d for d, _, _ in math_only], a), ("math-leaning in biology", [d for d, _, _ in math_only], b),
                                  ("bio-leaning in biology", [d for d, _, _ in bio_only], b), ("bio-leaning in math", [d for d, _, _ in bio_only], a)):
                got = [(d, round(r["mask"][str(d)]["em"] - r["baseline"]["em"], 2)) for d in dims if str(d) in r["mask"]]
                L.append(f"- masking effect of {name}: {got}")
            L.append("")
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("sweep"); p.add_argument("--model", choices=list(MODELS), required=True); p.add_argument("--subject", required=True)
p.add_argument("--dims", choices=["all", "cands"], default="all")
sub.add_parser("report")
args = ap.parse_args()
{"sweep": cmd_sweep, "report": cmd_report}[args.cmd](args)
