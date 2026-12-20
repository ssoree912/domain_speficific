"""Does LLaDA-8B-Instruct have domain-critical units? (Roh, Cho, Kim, "Embracing Anisotropy", arXiv 2603.00029,
moved from AR models to a masked diffusion LM; docs/LLADA_ONLY_PLAN.md 8.)

The paper, on Gemma-2 / Qwen-3 / Llama-3.1: (1) a few residual-stream dimensions carry extreme activations, (2) they
are domain-discriminative, (3) ranking dimensions by s_j = mean over layers and prompts of |token-mean activation|
finds the dimensions whose zeroing collapses accuracy, (4) the top dimensions fire on interpretable tokens. Here the
same checks run on LLaDA for three kinds of unit: residual-stream dimensions (the paper's), attention heads and MLP
neurons. Two additions only a dLLM allows / needs: the representation is read both at clean prompt tokens and at the
[MASK] canvas positions, and every ablation is checked in the real iterative decoding, not only in one forward pass.

Domains (100 prompts each): gsm8k = GSM8K train problems that are not seeds, medqa / finqa = the seed files,
general = CoT-Collection (data/general, math / medical / finance / code removed). Evaluation sets with gold answers:
the 100 GSM8K seeds (free-form solution) and the 100 MedQA seeds (multiple choice).

  stats     block outputs for the 4 domains -> stats_<domain>.pt: M[l, j] = mean_n |mean_t h_{l,t,j}| (clean: question
            tokens; mask: 128 canvas positions), freq[l, j] = share of prompts where dim j is a 3-sigma outlier of its
            layer vector; clean view also keeps every prompt token's layer-mean activation (token analysis)
  attr      head / neuron importance by gradient x activation of the teacher-forced loss -> heads_<d>.pt, neurons_<d>.pt
  ablate    zero a unit set and run the teacher-forced proxy (gsm8k: gold solution with 50% + final answer masked;
            medqa: the answer "C. Indomethacin" fully masked; general: CoT rationale 50% masked) -> ablate_<domain>.jsonl
  gen       zero a unit set and run the real decoding: gsm8k = labeling run (annotation prompt, canvas 256 / 128, T 0,
            first --n seeds, baseline 42/48); medqa = letter answer (canvas 32 / 16, T 0, 100 seeds) -> gen_<domain>.jsonl
  report    everything -> report.md

Unit sets (--cond), any command that ablates:
  none | topK | bottomK | dims:a,b | rand:K:seed | mask:topK             residual dims, ranked by gsm8k s_j (clean view)
  spec[:<dom>]              <dom>'s top-100 dims that are in no other domain's top-100 (default gsm8k)
  disc[:<a>:<b>]            dims whose 3-sigma frequency is > 0.3 higher on a than on b at some layer (default gsm8k general)
  discN:K[:<a>:<b>]         the K dims with the largest max-over-layers frequency gap a - b
  heads:l.h,l.h | headtop:K:<dom> | headspec:K[:<a>:<b>] (z(a) - z(b)) | headrand:K:seed
  neurons:l.n,... | neurontop:K:<dom> | neuronspec:K[:<a>:<b>] | neuronrand:K:seed

  SPY=~/.conda/envs/future-dllm/bin/python; P="$SPY scripts/probes/llada_critical_dims.py"
  $P stats; $P attr --unit heads; $P attr --unit neurons --domains gsm8k general medqa
  $P ablate --domain gsm8k --cond none --cond spec --cond neuronspec:200 --cond neuronrand:200:0
  $P gen --domain medqa --cond none --cond spec:medqa --cond disc:medqa:gsm8k
  $P report"""
from __future__ import annotations

import argparse, json, random, re, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/synth/probe_methods/critical_dims"
MODEL = ROOT / "model/LLaDA-8B-Instruct"
DOMAINS = ["gsm8k", "medqa", "finqa", "general"]
N_PROMPTS, CANVAS, MASK_RATIO = 100, 128, 0.5
ANSWER_PREFIX = "- **Answer**: "  # pangea_gen.PREFIX["annotation"]["gsm8k"]
MC_SUFFIX = "\n\nAnswer with the letter of the correct option."
NUM = r"-?\d[\d,]*(?:\.\d+)?"
N_LAYERS, D_MODEL, N_HEADS, D_MLP = 32, 4096, 32, 12288


# ----------------------------------------------------------------------------- data
def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def load_domain(name, n=N_PROMPTS, seed=0):
    rng = random.Random(seed)
    if name == "gsm8k":
        import pandas as pd
        seeds = {int(s["id"].split("-")[1]) for s in read_jsonl(ROOT / "data/seeds/gsm8k.jsonl")}
        df = pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet")
        idx = [i for i in range(len(df)) if i not in seeds]
        rng.shuffle(idx)
        return [df.iloc[i]["question"] for i in idx[:n]]
    if name in ("medqa", "finqa"):
        rows = read_jsonl(ROOT / f"data/seeds/{name}.jsonl")
        return [r["question"][:2000].strip() for r in rows[:n]]  # the chat template trims the content
    if name == "general":
        import pandas as pd
        df = pd.read_parquet(ROOT / "data/general/cot_collection/filtered.parquet", columns=["source"])
        idx = rng.sample(range(len(df)), n * 3)
        texts = [df.iloc[i]["source"] for i in idx]
        texts = [t for t in texts if 80 <= len(t) <= 2000]  # same length range as the question sets
        return texts[:n]
    raise ValueError(name)


def gsm8k_train_rows(n=N_PROMPTS, seed=0):
    """GSM8K train problems that are not seeds, with their gold solutions (same draw as load_domain('gsm8k'))."""
    import pandas as pd
    seeds = {int(s["id"].split("-")[1]) for s in read_jsonl(ROOT / "data/seeds/gsm8k.jsonl")}
    df = pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet")
    idx = [i for i in range(len(df)) if i not in seeds]
    random.Random(seed).shuffle(idx)
    return [{"id": f"gsm8k-{i}", "question": df.iloc[i]["question"], "answer": df.iloc[i]["answer"]} for i in idx[:n]]


def gold_of(seed):
    return seed["answer"].split("####")[-1].strip().replace(",", "")


def gold_solution(seed):
    """GSM8K solution as the labeler writes it: no <<calc>> tags, '#### N' -> 'The final answer is: N'."""
    body, final = seed["answer"].rsplit("####", 1)
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe final answer is: {final.strip()}"


# ----------------------------------------------------------------------------- model + hooks
class Zeroer:
    """Forward hooks on a LLaDA model: zero residual dims at every block output, head outputs before attn_out, MLP
    neurons before ff_out; optionally capture block outputs / retain grads of the head and neuron activations."""

    def __init__(self, model):
        self.model = model
        self.blocks = list(model.model.transformer.blocks)
        self.head_dim = model.config.d_model // model.config.n_heads
        self.dims: list[int] = []
        self.heads: dict[int, list[int]] = {}
        self.neurons: dict[int, list[int]] = {}
        self.skip: set[int] = set()                      # whole blocks skipped (layer pruning, TALE)
        self.captured: list[torch.Tensor] | None = None
        self.head_in: list[torch.Tensor] | None = None
        self.mlp_in: list[torch.Tensor] | None = None
        for i, b in enumerate(self.blocks):
            b.register_forward_hook(self._block(i))
            b.attn_out.register_forward_pre_hook(self._pre(i, "heads"))
            b.ff_out.register_forward_pre_hook(self._pre(i, "neurons"))
        model.model.transformer.wte.register_forward_hook(self._wte_hook)

    def clear(self):
        self.dims, self.heads, self.neurons, self.skip = [], {}, {}, set()

    def set(self, kind, units):
        self.clear()
        if kind == "dims":
            self.dims = list(units)
        elif kind == "layers":
            self.skip = set(units)
        else:
            d = {}
            for l, u in units:
                d.setdefault(l, []).append(u)
            setattr(self, kind, d)

    def _block(self, layer):
        def f(module, inputs, output):
            x, cache = output
            if layer in self.skip:
                x = inputs[0]  # the block's input passes through: the block is pruned
            if self.dims:
                x[..., self.dims] = 0
            if self.captured is not None:
                self.captured.append(x.detach())
            return x, cache
        return f

    def _pre(self, layer, kind):
        def f(module, inputs):
            (x,) = inputs
            units = getattr(self, kind).get(layer)
            store = self.head_in if kind == "heads" else self.mlp_in
            if not units and store is None:
                return None
            if units:
                x = x.clone()
                if kind == "heads":
                    for h in units:
                        x[..., h * self.head_dim:(h + 1) * self.head_dim] = 0
                else:
                    x[..., units] = 0
            if store is not None:
                x.retain_grad()
                store.append(x)
            return (x,)
        return f

    def _wte_hook(self, module, inputs, output):
        if self.head_in is not None or self.mlp_in is not None:  # differentiable forward without parameter grads
            output.requires_grad_(True)
        return output


class Hooked:
    def __init__(self, path=MODEL):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
        self.model = AutoModel.from_pretrained(str(path), torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
        self.mask_id = self.model.config.mask_token_id
        self.z = Zeroer(self.model)

    def prompt(self, text):
        return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True)

    @torch.no_grad()
    def hidden(self, ids):
        """[L, T, D] block outputs for one sequence."""
        self.z.captured = []
        self.model(ids[None].cuda())
        h = torch.stack(self.z.captured, 0)[:, 0]
        self.z.captured = None
        return h


# ----------------------------------------------------------------------------- unit sets
def ranking_from_stats(domain="gsm8k", view="clean"):
    st = torch.load(OUT / f"stats_{domain}.pt")
    s = st[view]["M"].float().mean(0)
    return s.argsort(descending=True).tolist(), s


def _freq(domain):
    return torch.load(OUT / f"stats_{domain}.pt")["clean"]["freq"]


def _z(t):
    return (t - t.mean()) / t.std()


def _top_units(t, k):
    """t: [layers, units] -> top-k (layer, unit)."""
    n = t.shape[1]
    idx = t.flatten().argsort(descending=True)[:k].tolist()
    return [(i // n, i % n) for i in idx]


def _imp(kind, domain):
    return torch.load(OUT / f"{kind}_{domain}.pt")


def parse_set(cond):
    """-> (kind, units). kind = dims (list of ints) | heads | neurons (list of (layer, unit))."""
    if cond == "none":
        return "dims", []
    if m := re.fullmatch(r"layers:([\d,]+)", cond):
        return "layers", [int(l) for l in m[1].split(",")]
    if m := re.fullmatch(r"tale:(\w+)", cond):
        return "layers", json.load(open(OUT / f"tale_{m[1]}.json"))["order"]
    ranking = ranking_from_stats()[0]
    if m := re.fullmatch(r"top:?(\d+)", cond):
        return "dims", ranking[: int(m[1])]
    if m := re.fullmatch(r"bottom:?(\d+)", cond):
        return "dims", ranking[-int(m[1]):]
    if m := re.fullmatch(r"dims:([\d,]+)", cond):
        return "dims", [int(d) for d in m[1].split(",")]
    if m := re.fullmatch(r"rand:(\d+):(\d+)", cond):
        return "dims", random.Random(int(m[2])).sample(ranking[100:], int(m[1]))
    if m := re.fullmatch(r"mask:top:?(\d+)", cond):
        return "dims", ranking_from_stats("gsm8k", "mask")[0][: int(m[1])]
    if m := re.fullmatch(r"spec(?::(\w+))?", cond):
        dom = m[1] or "gsm8k"
        tops = {d: set(ranking_from_stats(d)[0][:100]) for d in DOMAINS}
        return "dims", sorted(tops[dom] - set.union(*(tops[d] for d in DOMAINS if d != dom)))
    if m := re.fullmatch(r"disc(?::(\w+):(\w+))?", cond):
        a, b = (m[1], m[2]) if m[1] else ("gsm8k", "general")
        return "dims", ((_freq(a) - _freq(b)).max(0).values > 0.3).nonzero().flatten().tolist()
    if m := re.fullmatch(r"discN:(\d+)(?::(\w+):(\w+))?", cond):
        a, b = (m[2], m[3]) if m[2] else ("gsm8k", "general")
        return "dims", (_freq(a) - _freq(b)).max(0).values.argsort(descending=True)[: int(m[1])].tolist()
    for kind, pat in (("heads", "head"), ("neurons", "neuron")):
        if m := re.fullmatch(pat + r"s:([\d.,]+)", cond):
            return kind, [tuple(int(v) for v in p.split(".")) for p in m[1].split(",")]
        if m := re.fullmatch(pat + r"top:(\d+):(\w+)", cond):
            return kind, _top_units(_imp(kind, m[2]), int(m[1]))
        if m := re.fullmatch(pat + r"spec:(\d+)(?::(\w+):(\w+))?", cond):
            a, b = (m[2], m[3]) if m[2] else ("gsm8k", "general")
            return kind, _top_units(_z(_imp(kind, a)) - _z(_imp(kind, b)), int(m[1]))
        if m := re.fullmatch(pat + r"rand:(\d+):(\d+)", cond):
            rng = random.Random(int(m[2]))
            n = N_HEADS if kind == "heads" else D_MLP
            return kind, [(rng.randrange(N_LAYERS), rng.randrange(n)) for _ in range(int(m[1]))]
    raise ValueError(cond)


def fmt_units(kind, units):
    return list(units) if kind in ("dims", "layers") else ["%d.%d" % u for u in units]


# ----------------------------------------------------------------------------- stats
def cmd_stats(args):
    net = Hooked()
    tok = net.tok
    for domain in args.domains:
        texts = load_domain(domain)
        out = {"domain": domain, "n": len(texts), "clean": {}, "mask": {}, "tokens": [], "is_q": [], "acts": []}
        for view in ("clean", "mask"):
            out[view] = {"M": torch.zeros(N_LAYERS, D_MODEL), "freq": torch.zeros(N_LAYERS, D_MODEL), "sq": torch.zeros(N_LAYERS, D_MODEL)}
        t0 = time.time()
        for text in texts:
            p = net.prompt(text)
            enc = tok(p, return_offsets_mapping=True, add_special_tokens=False)
            ids = torch.tensor(enc["input_ids"])
            q0 = p.index(text)
            is_q = torch.tensor([a < q0 + len(text) and b > q0 for a, b in enc["offset_mapping"]])
            h = net.hidden(ids)  # [L, T, D] bf16
            _accumulate(out["clean"], h[:, is_q].float().mean(1))
            out["acts"].append(h.float().mean(0).half().cpu())  # layer-mean activation per token [T, D]
            out["tokens"].extend(tok.convert_ids_to_tokens(ids.tolist()))
            out["is_q"].append(is_q)
            ids_m = torch.cat([ids, torch.full((CANVAS,), net.mask_id)])
            _accumulate(out["mask"], net.hidden(ids_m)[:, len(ids):].float().mean(1))
        for view in ("clean", "mask"):
            for k in ("M", "freq", "sq"):
                out[view][k] /= len(texts)
        out["acts"] = torch.cat(out["acts"], 0)
        out["is_q"] = torch.cat(out["is_q"], 0)
        OUT.mkdir(parents=True, exist_ok=True)
        torch.save(out, OUT / f"stats_{domain}.pt")
        s = out["clean"]["M"].mean(0)
        top = s.argsort(descending=True)[:5].tolist()
        print(f"[stats] {domain}: {len(texts)} prompts, {out['acts'].shape[0]} tokens, {time.time() - t0:.0f}s; "
              f"clean top-5 dims {top}, s_j {[round(s[d].item(), 2) for d in top]}, median {s.median():.3f}", flush=True)


def _accumulate(acc, tm):
    """tm: [L, D] token-mean activation of one prompt."""
    acc["M"] += tm.abs().cpu()
    acc["sq"] += (tm ** 2).cpu()
    mu, sd = tm.mean(1, keepdim=True), tm.std(1, keepdim=True)
    acc["freq"] += ((tm - mu).abs() > 3 * sd).float().cpu()


# ----------------------------------------------------------------------------- teacher-forced proxy
def tok_class(t):
    s = t.replace("Ġ", "").replace("▁", "").strip()
    if not s or t.startswith("<|") or t in ("<s>", "</s>"):
        return "special"
    if re.fullmatch(r"[\d,.]+", s):
        return "numeric"
    if re.fullmatch(r"[\$+\-*/=%×÷^()<>\\]+", s):
        return "symbol"
    return "general"


def proxy_items(net, domain, n=100, start=0):
    """(ids, masked positions, final-answer positions, numeric positions) per item; items [start, start + n).
    gsm8k: annotation prompt + gold solution (50% of the body + the final answer masked); gsm8ktrain: the same on
    GSM8K train problems that are not seeds (selection / validation set, disjoint from the seeds). medqa: question +
    MC suffix, the answer 'C. Indomethacin' fully masked. general: CoT-Collection question + rationale (50% masked)."""
    tok = net.tok
    rng = random.Random(0)
    prefix = ""
    if domain in ("gsm8k", "gsm8ktrain"):
        template = (ROOT / "pipeline/prompts/gsm8k_annotation.txt").read_text()
        src = read_jsonl(ROOT / "data/seeds/gsm8k.jsonl") if domain == "gsm8k" else gsm8k_train_rows(start + n)
        rows = [(template.format(question=sd["question"]), gold_solution(sd), gold_of(sd)) for sd in src[start: start + n]]
        prefix, ratio = ANSWER_PREFIX, MASK_RATIO
    elif domain == "medqa":
        rows = [(sd["question"].strip() + MC_SUFFIX, sd["answer"].strip(), sd["answer"].strip()) for sd in read_jsonl(ROOT / "data/seeds/medqa.jsonl")[start: start + n]]
        ratio = 0.0
    else:
        import pandas as pd
        df = pd.read_parquet(ROOT / "data/general/cot_collection/filtered.parquet", columns=["source", "rationale"])
        idx = random.Random(1).sample(range(len(df)), n * 3)  # a different draw from the stats prompts
        rows = [(df.iloc[i]["source"].strip(), df.iloc[i]["rationale"].strip(), None) for i in idx
                if 80 <= len(df.iloc[i]["source"]) <= 2000 and 100 <= len(df.iloc[i]["rationale"]) <= 1500][:n]
        ratio = MASK_RATIO
    items = []
    for q, sol, final in rows:
        pid = tok(net.prompt(q) + prefix, add_special_tokens=False)["input_ids"]
        aid = tok(sol, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        n_body = len(aid) - 1
        fin_pos = set()
        if final is not None:
            head = tok(sol[: sol.rindex(final)], add_special_tokens=False)["input_ids"]
            k = 0  # tokens shared with the solution-without-answer; the rest of the body is the answer
            while k < min(len(head), n_body) and head[k] == aid[k]:
                k += 1
            fin_pos = set(range(k, n_body))
        body = [j for j in range(n_body) if j not in fin_pos]
        masked = set(rng.sample(body, int(ratio * len(body)))) | fin_pos
        ids = torch.tensor(pid + aid)
        m = torch.zeros(len(ids), dtype=torch.bool)
        fin = torch.zeros(len(ids), dtype=torch.bool)
        num = torch.zeros(len(ids), dtype=torch.bool)
        toks = tok.convert_ids_to_tokens(aid)
        for j in masked:
            m[len(pid) + j] = True
            num[len(pid) + j] = tok_class(toks[j]) == "numeric"
        for j in fin_pos:
            fin[len(pid) + j] = True
        items.append((ids, m, fin, num))
    return items


@torch.no_grad()
def run_proxy(net, items):
    hit = tot = nhit = ntot = fhit = ftot = lhit = 0
    nll = 0.0
    for ids, m, fin, num in items:
        x = ids.clone()
        x[m] = net.mask_id
        logits = net.model(x[None].cuda()).logits[0].float()
        pred = logits.argmax(-1).cpu()
        lp = torch.log_softmax(logits, -1).cpu()
        hit += (pred[m] == ids[m]).sum().item()
        tot += m.sum().item()
        nhit += (pred[num] == ids[num]).sum().item()
        ntot += num.sum().item()
        if fin.any():
            fhit += (pred[fin] == ids[fin]).all().item()
            lhit += (pred[fin][0] == ids[fin][0]).item()  # first answer token (the letter, for medqa)
            ftot += 1
        nll -= lp[m, ids[m]].sum().item()
    return {"masked_tok_acc": hit / tot, "numeric_tok_acc": nhit / max(ntot, 1), "masked_nll": nll / tot,
            "final_answer_acc": fhit / ftot if ftot else None, "first_answer_tok_acc": lhit / ftot if ftot else None}


def _suffix(args):
    return f"_s{args.start}" if getattr(args, "start", 0) else ""


def cmd_ablate(args):
    net = Hooked()
    path = OUT / f"ablate_{args.domain}{_suffix(args)}.jsonl"
    done = {r["cond"] for r in read_jsonl(path)} if path.exists() and not args.fresh else set()
    items = proxy_items(net, args.domain, n=args.n, start=args.start)
    for cond in args.cond:
        if cond in done:
            continue
        kind, units = parse_set(cond)
        net.z.set(kind, units)
        t0 = time.time()
        res = run_proxy(net, items)
        net.z.clear()
        row = {"cond": cond, "kind": kind, "n_units": len(units), **res, "units": fmt_units(kind, units)}
        with open(path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[ablate {args.domain}] {cond:>22} ({len(units)} {kind})  tok acc {res['masked_tok_acc']:.3f}  "
              f"numeric {res['numeric_tok_acc']:.3f}  final {res['final_answer_acc']}  first {res['first_answer_tok_acc']}  "
              f"nll {res['masked_nll']:.3f}  ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- TALE (task-aware layer elimination)
def cmd_tale(args):
    """Greedy layer pruning on the teacher-forced proxy (Naim et al. 2026b as described in TAPIOCA, arXiv 2603 /
    NeurIPS 2026): at each step drop the block whose removal most improves the validation metric; stop when none does.
    Validation = proxy items of --domain (gsm8ktrain: GSM8K train problems, disjoint from the seeds the gen runs use;
    medqa: seeds [start, start + n), the rest are the gen eval). Metric: gsm8k* = masked NLL (lower is better),
    medqa = first-answer-token (letter) accuracy, NLL as tie-break. -> tale_<name>.json {order, steps, candidates}."""
    net = Hooked()
    items = proxy_items(net, args.domain, n=args.n, start=args.start)
    use_acc = args.domain == "medqa"

    def score(res):  # higher is better
        return (res["first_answer_tok_acc"], -res["masked_nll"]) if use_acc else (-res["masked_nll"],)

    def run(skip):
        net.z.set("layers", skip)
        res = run_proxy(net, items)
        net.z.clear()
        return res

    base = run([])
    order, steps, cands = [], [{"order": [], **base}], []
    print(f"[tale {args.name}] baseline  nll {base['masked_nll']:.4f}  first {base['first_answer_tok_acc']}  tok {base['masked_tok_acc']:.3f}", flush=True)
    best = base
    for step in range(args.max_steps):
        t0 = time.time()
        trial = []
        for l in range(N_LAYERS):
            if l in order:
                continue
            res = run(order + [l])
            trial.append((l, res))
            print(f"[tale {args.name}] step {step + 1} try layer {l:>2}: nll {res['masked_nll']:.4f}  first {res['first_answer_tok_acc']}  tok {res['masked_tok_acc']:.3f}", flush=True)
        cands.append([{"layer": l, **{k: v for k, v in r.items()}} for l, r in trial])
        l, res = max(trial, key=lambda t: score(t[1]))
        if score(res) <= score(best):
            print(f"[tale {args.name}] step {step + 1}: no layer improves (best candidate {l}); stop  ({time.time() - t0:.0f}s)", flush=True)
            break
        order.append(l)
        best = res
        steps.append({"order": list(order), **res})
        print(f"[tale {args.name}] step {step + 1}: drop layer {l} -> nll {res['masked_nll']:.4f}  first {res['first_answer_tok_acc']}  "
              f"tok {res['masked_tok_acc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        json.dump({"name": args.name, "domain": args.domain, "n": len(items), "start": args.start, "metric": "first_acc" if use_acc else "nll",
                   "order": order, "steps": steps, "candidates": cands}, open(OUT / f"tale_{args.name}.json", "w"), indent=1)
    json.dump({"name": args.name, "domain": args.domain, "n": len(items), "start": args.start, "metric": "first_acc" if use_acc else "nll",
               "order": order, "steps": steps, "candidates": cands}, open(OUT / f"tale_{args.name}.json", "w"), indent=1)
    print(f"[tale {args.name}] done: drop {order}", flush=True)


# ----------------------------------------------------------------------------- attribution
def cmd_attr(args):
    """Importance of head h / neuron u of layer l by gradient x activation (Michel et al. 2019) of the teacher-forced
    loss: imp[l, u] = mean over prompts of |sum_t grad(loss, a_{l,t,u}) . a_{l,t,u}|, a = the unit's output before the
    output projection (attn_out / ff_out)."""
    net = Hooked()
    for p in net.model.parameters():
        p.requires_grad_(False)
    width = N_HEADS if args.unit == "heads" else D_MLP
    for domain in args.domains:
        items = proxy_items(net, domain)
        imp = torch.zeros(N_LAYERS, width)
        t0 = time.time()
        for ids, m, fin, num in items:
            x = ids.clone()
            x[m] = net.mask_id
            store = []
            if args.unit == "heads":
                net.z.head_in = store
            else:
                net.z.mlp_in = store
            logits = net.model(x[None].cuda()).logits[0].float()
            loss = torch.nn.functional.cross_entropy(logits[m.cuda()], ids[m].cuda())
            loss.backward()
            for l, o in enumerate(store):
                g = (o.grad * o).float()[0]  # [T, width * head_dim] or [T, D_MLP]
                if args.unit == "heads":
                    g = g.view(-1, N_HEADS, net.z.head_dim).sum((0, 2))
                else:
                    g = g.sum(0)
                imp[l] += g.abs().cpu()
            net.z.head_in = net.z.mlp_in = None
        imp /= len(items)
        torch.save(imp, OUT / f"{args.unit}_{domain}.pt")
        top = _top_units(imp, 10)
        print(f"[attr {args.unit}] {domain}: {len(items)} prompts, {time.time() - t0:.0f}s; top-10 (layer.unit) "
              f"{['%d.%d' % h for h in top]}; per-layer share {[round(v, 3) for v in (imp.sum(1) / imp.sum()).tolist()]}", flush=True)


# ----------------------------------------------------------------------------- real decoding
def cmd_gen(args):
    bg = {"__file__": str(ROOT / "scripts/baselines_gen.py")}
    exec((ROOT / "scripts/baselines_gen.py").read_text().split("\ndef main()")[0], bg)
    from llada_chat import LLaDAChat
    llm = LLaDAChat(str(MODEL), batch_size=args.batch_size)
    z = Zeroer(llm.model)
    if args.domain == "gsm8k":
        seeds = read_jsonl(ROOT / "data/seeds/gsm8k.jsonl")[args.start: args.start + args.n]
        gold = [gold_of(sd) for sd in seeds]
        template = (ROOT / "pipeline/prompts/gsm8k_annotation.txt").read_text()
        convs = [[{"role": "user", "content": template.format(question=sd["question"])}] for sd in seeds]
        prefix, length, steps = ANSWER_PREFIX, args.len or 256, args.steps or 128
        parse = bg["final_answer_loose"]

        def same(a, b):
            try:
                return a is not None and abs(float(a) - float(b)) < 1e-6
            except ValueError:
                return False
    else:
        seeds = read_jsonl(ROOT / "data/seeds/medqa.jsonl")[args.start: args.start + args.n]
        gold = [sd["gold"] for sd in seeds]
        convs = [[{"role": "user", "content": sd["question"].strip() + MC_SUFFIX}] for sd in seeds]
        prefix, length, steps = "", args.len or 32, args.steps or 16

        def parse(o):
            m = re.search(r"\b([A-D])\b", o or "")
            return m[1] if m else None

        def same(a, b):
            return a == b

    path = OUT / f"gen_{args.domain}{_suffix(args)}.jsonl"
    done = {r["cond"] for r in read_jsonl(path)} if path.exists() else set()
    for cond in args.cond:
        if cond in done:
            print(f"[gen {args.domain}] {cond}: done before, skip", flush=True)
            continue
        kind, units = parse_set(cond)
        z.set(kind, units)
        t0 = time.time()
        outs = llm.chat(convs, gen_length=length, steps=steps, assistant_prefix=prefix, temperature=0.0)
        z.clear()
        ans = [parse(o) for o in outs]
        acc = sum(same(a, g) for a, g in zip(ans, gold)) / len(seeds)
        has = sum(a is not None for a in ans) / len(seeds)
        words = sorted(len(o.split()) for o in outs)
        row = {"cond": cond, "kind": kind, "n_units": len(units), "n": len(seeds), "acc": acc, "final_answer": has,
               "median_words": words[len(words) // 2], "s_per_problem": (time.time() - t0) / len(seeds),
               "units": fmt_units(kind, units),
               "outputs": [{"id": sd["id"], "output": o, "label_answer": a, "gold": g} for sd, o, a, g in zip(seeds, outs, ans, gold)]}
        with open(path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[gen {args.domain}] {cond:>22} ({len(units)} {kind}): acc {acc:.3f}  final answer {has:.3f}  "
              f"median words {row['median_words']}  {row['s_per_problem']:.1f}s/problem", flush=True)


# ----------------------------------------------------------------------------- report
def top_tokens(st, dim, k=12, only_q=True, n_class=100):
    a = st["acts"][:, dim].float()
    mag = a.abs()  # massive-activation dims are negative in LLaDA: rank by magnitude
    if only_q:
        mag = torch.where(st["is_q"], mag, torch.full_like(mag, -1e9))
    order = mag.argsort(descending=True)
    toks = [st["tokens"][i] for i in order[:n_class].tolist()]
    cls = {c: sum(tok_class(t) == c for t in toks) / len(toks) for c in ("numeric", "symbol", "general", "special")}
    seen, uniq = set(), []
    for i in order.tolist():
        t = st["tokens"][i]
        if t not in seen:
            seen.add(t)
            uniq.append((t.replace("Ġ", "_"), round(a[i].item(), 1)))
        if len(uniq) == k:
            break
    return uniq, cls


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, list):
        return ",".join(map(str, v[:12])) + ("…" if len(v) > 12 else "")
    return str(v)


def _spearman(a, b):
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


def _table(pr, rows, drop=("outputs", "units")):
    keys = [k for k in rows[0] if k not in drop]
    pr("| " + " | ".join(keys) + " |")
    pr("|---|" * len(keys))
    for r in rows:
        pr("| " + " | ".join(_fmt(r.get(k)) for k in keys) + " |")
    pr("")


def cmd_report(args):
    stats = {d: torch.load(OUT / f"stats_{d}.pt") for d in DOMAINS if (OUT / f"stats_{d}.pt").exists()}
    L = []
    pr = L.append
    pr("# LLaDA-8B-Instruct domain-critical units (arXiv 2603.00029 checks)\n")
    doms = ", ".join(f"{d} ({st['n']})" for d, st in stats.items())
    pr(f"Domains: {doms}. Hidden states = output of each of the 32 blocks (the residual stream); "
       "s_j = mean over layers and prompts of |token-mean activation|.\n")
    S = {d: {v: st[v]["M"].mean(0) for v in ("clean", "mask")} for d, st in stats.items()}
    top100 = {d: {v: set(S[d][v].argsort(descending=True)[:100].tolist()) for v in S[d]} for d in S}
    ds = list(stats)

    pr("## 1. Extremity: top dimensions by s_j (clean view = question tokens)\n")
    pr("| domain | top-10 dims | s_j of top-1 / top-10 | median s_j | top-1 / median | layer of top-1's peak |")
    pr("|---|---|---|---|---|---|")
    for d, st in stats.items():
        s = S[d]["clean"]
        o = s.argsort(descending=True)
        peak = st["clean"]["M"][:, o[0]].argmax().item()
        pr(f"| {d} | {o[:10].tolist()} | {s[o[0]]:.1f} / {s[o[9]]:.1f} | {s.median():.3f} | {s[o[0]] / s.median():.0f}x | {peak} |")
    pr("")
    pr("Layer profile of the gsm8k top-5 dims (|token-mean| by layer, clean view):\n")
    o = S["gsm8k"]["clean"].argsort(descending=True)[:5].tolist()
    pr("| layer | " + " | ".join(f"dim {d}" for d in o) + " |")
    pr("|---|" + "---|" * len(o))
    for l in range(N_LAYERS):
        pr(f"| {l} | " + " | ".join(f"{stats['gsm8k']['clean']['M'][l, d]:.1f}" for d in o) + " |")
    pr("")

    pr("## 2. Are the top-100 the same across domains? (overlap of top-100 sets, clean view)\n")
    pr("| | " + " | ".join(ds) + " |")
    pr("|---|" + "---|" * len(ds))
    for a in ds:
        pr(f"| {a} | " + " | ".join(str(len(top100[a]["clean"] & top100[b]["clean"])) for b in ds) + " |")
    shared = set.intersection(*(top100[d]["clean"] for d in ds))
    pr(f"\nIn every domain's top-100: {len(shared)} dims.\n")
    for d in ds:
        only = sorted(top100[d]["clean"] - set.union(*(top100[e]["clean"] for e in ds if e != d)))
        pr(f"- {d} top-100 not in any other domain's top-100 ({len(only)}): {only}")
    pr("\nRank of each gsm8k top-10 dim in the other domains (clean view):\n")
    pr("| dim | " + " | ".join(ds) + " |")
    pr("|---|" + "---|" * len(ds))
    ranks = {d: {dim: r for r, dim in enumerate(S[d]["clean"].argsort(descending=True).tolist())} for d in ds}
    for dim in S["gsm8k"]["clean"].argsort(descending=True)[:10].tolist():
        pr(f"| {dim} | " + " | ".join(f"{ranks[d][dim]} ({S[d]['clean'][dim]:.1f})" for d in ds) + " |")
    pr("")

    pr("## 3. Discriminative dimensions (3-sigma activation frequency, clean view)\n")
    pr("A dim is active for a prompt at layer l if its token-mean activation is more than 3 sigma from the mean of "
       "that layer's vector. freq = share of prompts. Listed: dims with max-over-layers |freq(a) - freq(b)| > 0.3.\n")
    for a, b in (("gsm8k", "medqa"), ("gsm8k", "finqa"), ("gsm8k", "general"), ("medqa", "general"), ("medqa", "finqa")):
        fa, fb = stats[a]["clean"]["freq"], stats[b]["clean"]["freq"]
        diff = fa - fb
        m, l = diff.abs().max(0)
        dims = (m > 0.3).nonzero().flatten().tolist()
        dims.sort(key=lambda j: -m[j].item())
        rows = [f"{j} (L{l[j].item()}, {a} {fa[l[j], j]:.2f} vs {b} {fb[l[j], j]:.2f})" for j in dims[:15]]
        pr(f"- {a} vs {b}: {len(dims)} dims. " + "; ".join(rows))
    pr("")

    pr("## 4. Semantic roles: top activating tokens (layer-mean activation, question tokens only)\n")
    pr("Class shares are over the 100 highest-|activation| question tokens of the domain.\n")
    fg = stats["gsm8k"]["clean"]["freq"]
    tops = S["gsm8k"]["clean"].argsort(descending=True)[:8].tolist()
    disc = []
    for d in ds:
        if d != "gsm8k":
            disc += (fg - stats[d]["clean"]["freq"]).max(0).values.argsort(descending=True)[:3].tolist()
    if "medqa" in stats:
        disc += (stats["medqa"]["clean"]["freq"] - fg).max(0).values.argsort(descending=True)[:3].tolist()
    for dim in dict.fromkeys(tops + disc):
        pr(f"### dim {dim}  (gsm8k rank {ranks['gsm8k'][dim]}, s_j {S['gsm8k']['clean'][dim]:.2f})\n")
        pr("| domain | numeric | symbol | general | top tokens (activation) |")
        pr("|---|---|---|---|---|")
        for d, st in stats.items():
            uniq, cls = top_tokens(st, dim)
            pr(f"| {d} | {cls['numeric']:.2f} | {cls['symbol']:.2f} | {cls['general']:.2f} | " + ", ".join(f"`{t}` {a}" for t, a in uniq) + " |")
        pr("")

    pr("## 5. dLLM-specific: clean prompt tokens vs [MASK] canvas positions\n")
    pr("| domain | top-100 overlap clean/mask | Spearman(s_j) | mask top-10 | mask top-1 / median |")
    pr("|---|---|---|---|---|")
    for d in ds:
        sc, sm = S[d]["clean"], S[d]["mask"]
        o = sm.argsort(descending=True)
        pr(f"| {d} | {len(top100[d]['clean'] & top100[d]['mask'])} | {_spearman(sc, sm):.3f} | {o[:10].tolist()} | {sm[o[0]] / sm.median():.0f}x |")
    pr("\nMask-view top-100 overlap between domains:\n")
    pr("| | " + " | ".join(ds) + " |")
    pr("|---|" + "---|" * len(ds))
    for a in ds:
        pr(f"| {a} | " + " | ".join(str(len(top100[a]["mask"] & top100[b]["mask"])) for b in ds) + " |")
    pr("")

    for unit in ("heads", "neurons"):
        have = {d: torch.load(OUT / f"{unit}_{d}.pt") for d in DOMAINS if (OUT / f"{unit}_{d}.pt").exists()}
        if len(have) < 2:
            continue
        pr(f"## 6. {unit}: importance by gradient x activation of the teacher-forced loss\n")
        for d, t in have.items():
            pr(f"- {d} top-10 (layer.unit): {['%d.%d' % h for h in _top_units(t, 10)]}")
        dd = list(have)
        for i, a in enumerate(dd):
            for b in dd[i + 1:]:
                pr(f"- Spearman({a}, {b}) over all {unit}: {_spearman(have[a].flatten(), have[b].flatten()):.3f}")
        for a, b in (("gsm8k", "general"), ("medqa", "general"), ("gsm8k", "medqa")):
            if a in have and b in have:
                pr(f"- {a}-specific (z({a}) - z({b})) top-10: {['%d.%d' % h for h in _top_units(_z(have[a]) - _z(have[b]), 10)]}")
        for d, t in have.items():
            pr(f"- per-layer share of importance, {d}: {[round(v, 3) for v in (t.sum(1) / t.sum()).tolist()]}")
        pr("")

    for name, title in (("ablate_gsm8k.jsonl", "## 7. Ablations, teacher-forced proxy: GSM8K seeds (gold solution, 50% + final answer masked)"),
                        ("ablate_medqa.jsonl", "## 7b. Ablations, teacher-forced proxy: MedQA seeds (answer fully masked)"),
                        ("ablate_general.jsonl", "## 7c. Ablations, teacher-forced proxy: general control (CoT-Collection rationales)"),
                        ("gen_gsm8k.jsonl", "## 8. Ablations, real decoding: GSM8K labeling run (canvas 256 / 128, T 0, seeds 0-47)"),
                        ("gen_medqa.jsonl", "## 8b. Ablations, real decoding: MedQA letter answer (canvas 32 / 16, T 0, seeds 0-99)"),
                        ("gen_medqa_s50.jsonl", "## 8c. Ablations, real decoding: MedQA letter answer, held-out seeds 50-99 (TALE eval)")):
        if (OUT / name).exists():
            pr(title + "\n")
            _table(pr, read_jsonl(OUT / name))
    tales = sorted(OUT.glob("tale_*.json"))
    if tales:
        pr("## 9. TALE: greedy layer pruning on the teacher-forced proxy\n")
        for p in tales:
            t = json.load(open(p))
            pr(f"### {t['name']} (validation: {t['domain']} n={t['n']} start={t['start']}, metric {t['metric']})\n")
            pr("| step | dropped layers | masked NLL | first-token acc | final-answer acc | masked tok acc |")
            pr("|---|---|---|---|---|---|")
            for i, s in enumerate(t["steps"]):
                pr(f"| {i} | {s['order']} | {s['masked_nll']:.4f} | {_fmt(s['first_answer_tok_acc'])} | {_fmt(s['final_answer_acc'])} | {s['masked_tok_acc']:.3f} |")
            if t["candidates"]:
                c = sorted(t["candidates"][0], key=lambda r: r["masked_nll"])
                pr("\nStep-1 candidates, best and worst 5 by NLL: " + "; ".join(f"L{r['layer']} {r['masked_nll']:.3f}" for r in c[:5] + c[-5:]))
            pr("")
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))


# ----------------------------------------------------------------------------- main
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("stats"); p.add_argument("--domains", nargs="+", default=DOMAINS)
PROXY_DOMAINS = ["gsm8k", "gsm8ktrain", "medqa", "general"]
p = sub.add_parser("attr"); p.add_argument("--unit", choices=["heads", "neurons"], required=True)
p.add_argument("--domains", nargs="+", default=["gsm8k", "general", "medqa"])
p = sub.add_parser("ablate"); p.add_argument("--cond", action="append", required=True)
p.add_argument("--domain", default="gsm8k", choices=PROXY_DOMAINS); p.add_argument("--fresh", action="store_true")
p.add_argument("--n", type=int, default=100); p.add_argument("--start", type=int, default=0)
p = sub.add_parser("tale"); p.add_argument("--domain", default="gsm8ktrain", choices=PROXY_DOMAINS); p.add_argument("--name", required=True)
p.add_argument("--n", type=int, default=48); p.add_argument("--start", type=int, default=0); p.add_argument("--max-steps", type=int, default=4)
p = sub.add_parser("gen"); p.add_argument("--cond", action="append", required=True)
p.add_argument("--domain", default="gsm8k", choices=["gsm8k", "medqa"]); p.add_argument("--n", type=int, default=None)
p.add_argument("--start", type=int, default=0)
p.add_argument("--len", type=int, default=None); p.add_argument("--steps", type=int, default=None)
p.add_argument("--batch-size", type=int, default=16)
sub.add_parser("report")
args = ap.parse_args()
if args.cmd == "gen" and args.n is None:
    args.n = 48 if args.domain == "gsm8k" else 100
{"stats": cmd_stats, "attr": cmd_attr, "ablate": cmd_ablate, "tale": cmd_tale, "gen": cmd_gen, "report": cmd_report}[args.cmd](args)
