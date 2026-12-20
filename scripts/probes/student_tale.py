"""Task-aware layer pruning (TALE, as analysed in TAPIOCA) on the AR student. (docs/LLADA_ONLY_PLAN.md 9)

TAPIOCA (Sharma, Naim et al., NeurIPS 2026): greedily deleting layers that improve a validation metric never helps on
the distribution a model is adapted to, but helps out of distribution, because some layers amplify the geometric
mismatch of OOD representations. Our students are adapted to synthetic GSM8K-style data and scored on real GSM8K
test, so real problems are their OOD. Here TALE runs on each student with a validation set of real GSM8K train
problems; the pruned model is then scored on GSM8K test by lm-eval (scripts/run_student_eval.sh), and the layer-wise
distance profile of the paper (last prompt token vs the other tokens) is measured on synthetic (ID) and real (OOD)
questions, full and pruned.

  val-set                  200 GSM8K train problems that are neither seeds nor gold_n1000 rows -> val.jsonl
  tale --ckpt C --name N   greedy layer deletion on val accuracy (Alpaca prompt, greedy, PANGEA regex scoring);
                           -> tale_<N>.json and the physically pruned model ckpt/<N>_tale (for run_student_eval.sh)
  geometry --ckpt C --name N [--train T]   layer-wise median L2 distance, ID (the student's own training questions)
                           vs OOD (GSM8K test questions), full and with the TALE layers skipped -> geom_<N>.json
  report                   -> report.md

  SPY=~/.conda/envs/future-dllm/bin/python
  $SPY scripts/probes/student_tale.py tale --ckpt ckpt/aug1k_naivelladab2_gsm8k_n1000_s43 --name b1k_s43
Outputs in data/synth/probe_methods/student_tale/."""
from __future__ import annotations

import argparse, importlib.util, json, random, re, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/synth/probe_methods/student_tale"
ALPACA = ("Below is an instruction that describes a task. "
          "Write a response that appropriately completes the request.\n\n"
          "### Instruction:\n{instruction}\n\n### Response:\n")
UNTIL = ["Question:", "Question", "USER:", "USER", "ASSISTANT:", "ASSISTANT", "Instruction:", "Instruction", "Response:", "Response"]
_spec = importlib.util.spec_from_file_location("pangea_utils", ROOT / "eval/pangea/pangea_utils.py")
pangea_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pangea_utils)


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


# ----------------------------------------------------------------------------- data
def cmd_val_set(args):
    import pandas as pd
    df = pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet")
    used = {int(s["id"].split("-")[1]) for s in read_jsonl(ROOT / "data/seeds/gsm8k.jsonl")}
    used |= {int(r["uid"].split("-")[1]) for r in read_jsonl(ROOT / "data/train/gsm8k/gold_n1000.jsonl")}
    idx = [i for i in range(len(df)) if i not in used]
    random.Random(0).shuffle(idx)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "val.jsonl", "w") as fh:
        for i in idx[: args.n]:
            fh.write(json.dumps({"id": f"gsm8k-{i}", "question": df.iloc[i]["question"],
                                 "gold": int(df.iloc[i]["answer"].split("####")[-1].strip().replace(",", ""))}) + "\n")
    print(f"[val-set] {args.n} problems -> {OUT / 'val.jsonl'}")


# ----------------------------------------------------------------------------- model
def _extract(text):
    """pangea's extract_gsm8k rounds the first number; a degenerate completion such as 300 repeated digits overflows
    float -> round(inf) raises OverflowError. Treat anything it cannot parse as no answer."""
    try:
        return pangea_utils.extract_gsm8k(text)
    except (OverflowError, ValueError):
        return None


class Student:
    def __init__(self, ckpt):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
        self.layers = self.model.model.layers
        self.skip: set[int] = set()
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def f(module, inputs, output):
            if i in self.skip:  # the layer's input passes through (its KV cache is still written, harmlessly)
                return (inputs[0],) + tuple(output[1:])
            return output
        return f

    @torch.no_grad()
    def generate(self, questions, max_new_tokens=320, batch_size=32):
        outs = [None] * len(questions)
        order = sorted(range(len(questions)), key=lambda i: len(questions[i]))
        for s in range(0, len(order), batch_size):
            idx = order[s: s + batch_size]
            enc = self.tok([ALPACA.format(instruction=questions[i].strip()) for i in idx], return_tensors="pt", padding=True).to("cuda")
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id)
            for r, i in enumerate(idx):
                text = self.tok.decode(gen[r, enc.input_ids.shape[1]:], skip_special_tokens=True)
                cut = min([text.find(u) for u in UNTIL if u in text] + [len(text)])
                outs[i] = text[:cut]
        return outs

    def accuracy(self, items, **kw):
        outs = self.generate([it["question"] for it in items], **kw)
        preds = [_extract(o) for o in outs]
        acc = sum(pangea_utils.is_correct("gsm8k", p, it["gold"]) for p, it in zip(preds, items)) / len(items)
        return acc, outs

    def prune_and_save(self, order, out):
        """Physically delete the layers so that run_student_eval.sh (plain lm-eval hf) sees the pruned model."""
        keep = [i for i in range(len(self.layers)) if i not in order]
        self.model.model.layers = torch.nn.ModuleList([self.layers[i] for i in keep])
        for i, layer in enumerate(self.model.model.layers):
            layer.self_attn.layer_idx = i
        self.model.config.num_hidden_layers = len(keep)
        self.model.config.pruned_layers = sorted(order)
        self.model.save_pretrained(out)
        self.tok.save_pretrained(out)


# ----------------------------------------------------------------------------- TALE
def cmd_tale(args):
    items = read_jsonl(OUT / "val.jsonl")[: args.n]
    st = Student(args.ckpt)
    n_layers = len(st.layers)
    t0 = time.time()
    base, _ = st.accuracy(items)
    print(f"[tale {args.name}] baseline val acc {base:.3f} ({len(items)} problems, {time.time() - t0:.0f}s)", flush=True)
    order, steps, cands = [], [{"order": [], "acc": base}], []
    best = base
    for step in range(args.max_steps):
        t0 = time.time()
        trial = []
        for l in range(n_layers):
            if l in order:
                continue
            st.skip = set(order) | {l}
            acc, _ = st.accuracy(items)
            st.skip = set()
            trial.append((l, acc))
            print(f"[tale {args.name}] step {step + 1} try layer {l:>2}: {acc:.3f}", flush=True)
        cands.append([{"layer": l, "acc": a} for l, a in trial])
        l, acc = max(trial, key=lambda t: t[1])
        if acc <= best:
            print(f"[tale {args.name}] step {step + 1}: no layer improves (best candidate L{l} {acc:.3f} vs {best:.3f}); stop", flush=True)
            break
        order.append(l)
        best = acc
        steps.append({"order": list(order), "acc": acc})
        print(f"[tale {args.name}] step {step + 1}: drop layer {l} -> {acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    res = {"name": args.name, "ckpt": args.ckpt, "n_val": len(items), "n_layers": n_layers, "base_acc": base, "order": order,
           "steps": steps, "candidates": cands}
    out_dir = ROOT / "ckpt" / f"{args.name}_tale"
    if order:
        st.skip = set(order)
        acc_hook, _ = st.accuracy(items[: 64])
        st.skip = set()
        st.prune_and_save(order, out_dir)
        check = Student(str(out_dir))
        acc_saved, _ = check.accuracy(items[: 64])
        res.update({"pruned_ckpt": str(out_dir), "check_hooked_acc64": acc_hook, "check_saved_acc64": acc_saved})
        print(f"[tale {args.name}] saved {out_dir}: {n_layers - len(order)} layers; sanity on 64 val: hooked {acc_hook:.3f} vs saved {acc_saved:.3f}", flush=True)
    else:
        print(f"[tale {args.name}] no layer removed: nothing saved", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"tale_{args.name}.json", "w"), indent=1)


# ----------------------------------------------------------------------------- geometry
@torch.no_grad()
def profile(st, questions):
    """Per layer: median L2 distance of the last prompt token to the other prompt tokens, and the last token's norm
    (mean over prompts). hidden_states[0] is the embedding; layers 1..L follow."""
    L = len(st.layers)
    dist, norm = torch.zeros(L + 1), torch.zeros(L + 1)
    for q in questions:
        enc = st.tok(ALPACA.format(instruction=q.strip()), return_tensors="pt").to("cuda")
        hs = st.model(**enc, output_hidden_states=True).hidden_states
        for l, h in enumerate(hs):
            h = h[0].float()
            dist[l] += (h[:-1] - h[-1]).norm(dim=-1).median().item()
            norm[l] += h[-1].norm().item()
    return (dist / len(questions)).tolist(), (norm / len(questions)).tolist()


def cmd_geometry(args):
    import pandas as pd
    st = Student(args.ckpt)
    tale = json.load(open(OUT / f"tale_{args.name}.json")) if (OUT / f"tale_{args.name}.json").exists() else {"order": []}
    train = [r["instruction"] for r in read_jsonl(args.train)][: args.n]
    test = pd.read_parquet(ROOT / "data/eval/gsm8k/test.parquet")["question"].tolist()[: args.n]
    res = {"name": args.name, "ckpt": args.ckpt, "train": args.train, "order": tale["order"], "n": args.n}
    for tag, qs in (("id_train", train), ("ood_test", test)):
        st.skip = set()
        res[f"{tag}_full_dist"], res[f"{tag}_full_norm"] = profile(st, qs)
        if tale["order"]:
            st.skip = set(tale["order"])
            res[f"{tag}_pruned_dist"], res[f"{tag}_pruned_norm"] = profile(st, qs)
            st.skip = set()
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"geom_{args.name}.json", "w"), indent=1)
    gap = [abs(a - b) for a, b in zip(res["id_train_full_dist"], res["ood_test_full_dist"])]
    print(f"[geometry {args.name}] |ID - OOD| distance gap by layer (full): {[round(g, 1) for g in gap]}", flush=True)
    if tale["order"]:
        gap_p = [abs(a - b) for a, b in zip(res["id_train_full_dist"], res["ood_test_pruned_dist"])]
        print(f"[geometry {args.name}] |ID(full) - OOD(pruned)| gap by layer: {[round(g, 1) for g in gap_p]}", flush=True)


# ----------------------------------------------------------------------------- report
def cmd_report(args):
    L = []
    pr = L.append
    pr("# TALE on the AR students (TAPIOCA check)\n")
    for p in sorted(OUT.glob("tale_*.json")):
        t = json.load(open(p))
        pr(f"## {t['name']}  ({t['ckpt']}, {t['n_layers']} layers, validation {t['n_val']} GSM8K train problems)\n")
        pr(f"- baseline val acc {t['base_acc']:.3f}; dropped {t['order']}; " +
           "; ".join(f"step {i} {s['order']} -> {s['acc']:.3f}" for i, s in enumerate(t["steps"]) if i))
        if t["candidates"]:
            c = sorted(t["candidates"][0], key=lambda r: -r["acc"])
            pr("- step-1 candidates (layer: val acc): " + ", ".join(f"L{r['layer']} {r['acc']:.3f}" for r in c))
        if "check_saved_acc64" in t:
            pr(f"- pruned model saved at {t['pruned_ckpt']}; sanity (64 val): hooked {t['check_hooked_acc64']:.3f}, saved {t['check_saved_acc64']:.3f}")
        g = OUT / f"geom_{t['name']}.json"
        if g.exists():
            r = json.load(open(g))
            pr(f"\nLayer-wise median L2 distance, last prompt token vs the others ({r['n']} prompts):\n")
            cols = ["id_train_full", "ood_test_full"] + (["ood_test_pruned", "id_train_pruned"] if r["order"] else [])
            pr("| layer | " + " | ".join(cols) + " |")
            pr("|---|" + "---|" * len(cols))
            for l in range(len(r["id_train_full_dist"])):
                pr(f"| {l} | " + " | ".join(f"{r[c + '_dist'][l]:.1f}" for c in cols) + " |")
        pr("")
    for p in sorted((ROOT / "results/student").glob("*/gsm8k/len*/out/results*.json")):
        try:
            res = json.load(open(p))["results"]["pangea_gsm8k"]
            pr(f"- lm-eval GSM8K test, {p.parts[-5]}: regex_acc {100 * res['regex_acc,none']:.2f}")
        except Exception:
            pass
    (OUT / "report.md").write_text("\n".join(L))
    print("\n".join(L))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("val-set"); p.add_argument("--n", type=int, default=200)
p = sub.add_parser("tale"); p.add_argument("--ckpt", required=True); p.add_argument("--name", required=True)
p.add_argument("--n", type=int, default=200); p.add_argument("--max-steps", type=int, default=4)
p = sub.add_parser("geometry"); p.add_argument("--ckpt", required=True); p.add_argument("--name", required=True)
p.add_argument("--train", required=True, help="the student's training jsonl (instruction field) = its ID questions")
p.add_argument("--n", type=int, default=200)
sub.add_parser("report")
args = ap.parse_args()
{"val-set": cmd_val_set, "tale": cmd_tale, "geometry": cmd_geometry, "report": cmd_report}[args.cmd](args)
