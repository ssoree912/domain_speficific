"""Solvability / consistency of generated problems with an AR solver (Llama-3.1-8B-Instruct), docs/LLADA_ONLY_PLAN.md 10.5 / 10.8.

For each problem: one greedy solution and K sampled ones (T 0.7), final answer as '#### <number>'.
  answered   greedy and the first sample both end with a number
  agree      greedy = first sample                       (10.5's measure; one sample is noisy)
  majority   more than K/2 of the samples give the same number
  wellposed  greedy = majority answer, and the greedy solution is not flagged ill-posed   (the filter used by bestofk.py s* rules)
  ill-posed  the greedy solution says the problem is missing information / cannot be determined / is inconsistent
Reference row: 128 real GSM8K train problems (gold_n1000, fixed sample).

  --sets  a,b,c  [--k 5]           -> <out>.md / <out>.json (set table) + <out>_labels/<set>.jsonl (per-problem labels)
  --cands PATH --labels OUT.json   -> every row of a candidates file (bestofk.py gen), labels keyed "uid|cand",
                                      plus OUT.disagree.md: the not-well-posed candidate-0 problems with the solver's answers (for reading)
"""
from __future__ import annotations

import argparse, json, re, sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/synth/probe_methods/gsm8k"
GD = ROOT / "data/synth/probe_methods/guided"
SYS = ("Solve the math word problem. Reason step by step briefly, then write the final numeric answer on its own last line "
       "in the form '#### <number>'. If the problem is missing information, contradicts itself or cannot be solved, say so "
       "explicitly instead of guessing.")
ILL = re.compile(r"missing information|cannot be (?:determined|solved|answered)|can't be (?:determined|solved)|not enough information|"
                 r"insufficient information|contradict|inconsistent|does not make sense|doesn't make sense|unclear what|no (?:valid )?solution|ambiguous", re.I)


def read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def answer(text):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not m:
        return None
    try:
        return round(float(m[-1].replace(",", "")), 2)
    except ValueError:
        return None


@torch.no_grad()
def solve(model, tok, questions, batch_size, sample, seed=0):
    order = sorted(range(len(questions)), key=lambda i: len(questions[i]))
    res = [None] * len(questions)
    for s in range(0, len(order), batch_size):
        idx = order[s: s + batch_size]
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": questions[i]}], tokenize=False, add_generation_prompt=True) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(seed)
        gen = model.generate(**enc, max_new_tokens=320, do_sample=sample, temperature=0.7 if sample else None, top_p=0.95 if sample else None,
                             pad_token_id=tok.eos_token_id)
        for k, i in enumerate(idx):
            res[i] = tok.decode(gen[k, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return res


def label(questions, model, tok, batch_size, k):
    """Per-problem labels: greedy answer, K sampled answers, majority, flags."""
    qs = [q if q.strip() else "(empty)" for q in questions]
    g = solve(model, tok, qs, batch_size, sample=False)
    S = [solve(model, tok, qs, batch_size, sample=True, seed=j) for j in range(k)]
    out = []
    for i in range(len(qs)):
        a_g = answer(g[i]); a_s = [answer(S[j][i]) for j in range(k)]
        cnt = Counter(a for a in a_s if a is not None)
        maj, maj_n = (cnt.most_common(1)[0] if cnt else (None, 0))
        has_maj = maj_n > k / 2
        ill = bool(ILL.search(g[i]))
        out.append({"greedy": a_g, "samples": a_s, "maj": maj if has_maj else None, "maj_n": maj_n, "ill": ill,
                    "answered": a_g is not None and a_s[0] is not None, "agree": a_g is not None and a_g == a_s[0],
                    "wellposed": a_g is not None and has_maj and a_g == maj and not ill,
                    "greedy_tail": g[i][-160:].replace("\n", " ")})
    return out


def summarize(L):
    n = len(L)
    return {"n": n, **{k: sum(bool(r[k]) for r in L) / n for k in ("answered", "agree", "wellposed", "ill")},
            "has_majority": sum(r["maj"] is not None for r in L) / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="")
    ap.add_argument("--cands", default="", help="candidates jsonl (bestofk.py gen); labels keyed uid|cand")
    ap.add_argument("--labels", default="", help="output json for --cands")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--k", type=int, default=5, help="sampled solutions per problem (majority vote)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--model", default=str(ROOT / "model/Llama-3.1-8B-Instruct"))
    ap.add_argument("--out", default=str(GD / "solve5"))
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()

    if args.cands:
        cands = read(args.cands)
        prev = json.load(open(args.labels)) if Path(args.labels).exists() else {}
        todo = [c for c in cands if f"{c['uid']}|{c['cand']}" not in prev]
        print(f"[solve] {args.cands}: {len(cands)} candidates, {len(todo)} to label with k={args.k}", flush=True)
        for s in range(0, len(todo), 256):  # checkpoint every 256 rows
            chunk = todo[s: s + 256]
            labs = label([c["question"] for c in chunk], model, tok, args.batch_size, args.k)
            for c, l in zip(chunk, labs):
                prev[f"{c['uid']}|{c['cand']}"] = l
            json.dump(prev, open(args.labels, "w"), indent=0)
            print(f"[solve] {min(s + 256, len(todo))}/{len(todo)} labelled", flush=True)
        L = [prev[f"{c['uid']}|{c['cand']}"] for c in cands]
        by_cand = {}
        for c, l in zip(cands, L):
            by_cand.setdefault(c["cand"], []).append(l)
        lines = ["| candidate | n | answered | agree (1 sample) | has majority | well-posed | ill-posed |", "|---|---|---|---|---|---|---|"]
        for k_, ls in sorted(by_cand.items()):
            r = summarize(ls)
            lines.append(f"| {k_} | {r['n']} | {r['answered']:.2f} | {r['agree']:.2f} | {r['has_majority']:.2f} | {r['wellposed']:.2f} | {r['ill']:.2f} |")
        r = summarize(L); lines.append(f"| all | {r['n']} | {r['answered']:.2f} | {r['agree']:.2f} | {r['has_majority']:.2f} | {r['wellposed']:.2f} | {r['ill']:.2f} |")
        # per prompt: how many of the candidates are well-posed
        per = Counter(sum(prev[f"{c['uid']}|{c['cand']}"]["wellposed"] for c in cands if c["uid"] == u) for u in dict.fromkeys(c["uid"] for c in cands))
        lines.append(""); lines.append("well-posed candidates per prompt: " + ", ".join(f"{k}: {per[k]}" for k in sorted(per)))
        Path(args.labels).with_suffix(".md").write_text("\n".join(lines)); print("\n".join(lines), flush=True)
        D = ["# Not-well-posed candidate-0 problems (for reading: solver error or real defect?)", ""]
        for c, l in zip(cands, L):
            if c["cand"] == 0 and not l["wellposed"]:
                D.append(f"- **{c['uid']}** greedy {l['greedy']} | samples {l['samples']} | ill {l['ill']}\n  {c['question'].strip()}\n  > …{l['greedy_tail']}")
        Path(str(Path(args.labels).with_suffix("")) + ".disagree.md").write_text("\n".join(D))
        return

    prev = json.load(open(args.out + ".json")) if Path(args.out + ".json").exists() else {}
    ldir = Path(args.out + "_labels"); ldir.mkdir(parents=True, exist_ok=True)
    sets = {}
    for n in args.sets.split(","):
        if n == "gold":
            gold = [r["instruction"] for r in read(ROOT / "data/train/gsm8k/gold_n1000.jsonl")]
            g = torch.randperm(1000, generator=torch.Generator().manual_seed(0))[: args.n]
            sets["gold (128)"] = [gold[i] for i in g.tolist()]
        elif (OUT / f"{n}.jsonl").exists():
            sets[n] = [r["question"] for r in read(OUT / f"{n}.jsonl")[: args.n]]
    for n, qs in sets.items():
        if n in prev and prev[n].get("n") == len(qs):
            continue
        L = label(qs, model, tok, args.batch_size, args.k)
        with open(ldir / f"{n.replace(' ', '_').replace('(', '').replace(')', '')}.jsonl", "w") as fh:
            for q, l in zip(qs, L):
                fh.write(json.dumps({"question": q, **l}, ensure_ascii=False) + "\n")
        prev[n] = {**summarize(L), "samples_ill": [qs[i][:200] for i in range(len(qs)) if L[i]["ill"]][:5]}
        print(f"[solve] {n}: answered {prev[n]['answered']:.2f} agree {prev[n]['agree']:.2f} well-posed {prev[n]['wellposed']:.2f} ill-posed {prev[n]['ill']:.2f}", flush=True)
        json.dump(prev, open(args.out + ".json", "w"), indent=1, ensure_ascii=False)
    Ls = ["| set | n | answered | agree (1 sample) | has majority | well-posed | ill-posed |", "|---|---|---|---|---|---|---|"]
    for n in sets:
        r = prev[n]
        Ls.append(f"| {n} | {r['n']} | {r['answered']:.2f} | {r['agree']:.2f} | {r['has_majority']:.2f} | {r['wellposed']:.2f} | {r['ill']:.2f} |")
    Path(args.out + ".md").write_text("\n".join(Ls))
    print("\n".join(Ls))


main()
