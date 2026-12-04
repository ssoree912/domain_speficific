"""Can a stronger text-based check rescue written questions whose math differs from the skeleton?

For every written question of a skeleton run (write_<gen>.jsonl), three independent checks:
  (a) text -> program: the checker writes a program for the question as written; it is executed
  (b) majority: K sampled solves; the most common answer and its share
  (c) well-posedness: does the question have exactly one numeric answer (YES / NO)?
A row is "rescued" when it misses the skeleton answer but (a) == majority answer (share >= 3/4)
== the label's answer and (c) says YES. Rows that match the skeleton are reported as a control
(the checks should keep them).

  python scripts/probes/rescue_probe.py --dir data/synth/skel_v5dgemma/gsm8k/n32 --gen dgemma [--lm dgemma]
Output: <dir>/rescue_<gen>.jsonl"""
import argparse, collections, json, math, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

NUM = r"-?\d[\d,]*(?:\.\d+)?"
SOLVE = ("Solve the following math word problem step by step. "
         "End with a final line of the form \"The answer is: <number>\".\n\nProblem: {q}")
PROGRAM = ("Translate the following math word problem into a short program that computes its answer.\n"
           "Rules: one assignment per line, <name> = <expression>, using only numbers stated in the problem, "
           "earlier names, + - * / and parentheses. The last line is answer = <expression>. "
           "Output only the program lines, no explanation.\n\nProblem: {q}")
POSED = ("Is the following math word problem well posed: does it state everything needed, without ambiguity, "
         "so that it has exactly one numeric answer? Reply with YES or NO on the first line, then one sentence why.\n\n"
         "Problem: {q}")


def answer_of(text):
    m = re.findall(r"answer is[:\s]*\**\s*\$?\s*(" + NUM + ")", text or "", re.I)
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def run_program(text):
    env, last = {}, None
    for line in (text or "").replace("```python", "").replace("```", "").splitlines():
        m = re.fullmatch(r"\s*([A-Za-z_]\w*)\s*=\s*([\w\s.+\-*/()]+?)\s*", line)
        if not m:
            continue
        try:
            env[m.group(1)] = last = float(eval(m.group(2).replace(",", ""), {"__builtins__": {}}, dict(env)))
        except Exception:
            return None
    v = env.get("answer", last)
    return v if v is not None and math.isfinite(v) else None


same = lambda a, b: a is not None and b is not None and abs(a - b) <= 1e-4 * max(1, abs(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gen", default="dgemma")
    ap.add_argument("--lm", choices=["dgemma", "qwen"], default="dgemma")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    d = ROOT / args.dir
    rd = lambda f: {json.loads(l)["uid"]: json.loads(l) for l in open(d / f)}
    sk, wr = rd("skeleton.jsonl"), rd(f"write_{args.gen}.jsonl")
    an = rd(f"annotate_{args.gen}.jsonl") if (d / f"annotate_{args.gen}.jsonl").exists() else {}
    uids = list(wr)
    qs = [wr[u]["question"] for u in uids]
    if args.lm == "dgemma":
        from dgemma_chat import DGemmaChat
        llm = DGemmaChat(str(ROOT / "model" / "diffusiongemma-26B-A4B-it"), batch_size=args.batch_size)
        kw = {}
    else:
        from llm import HFChat
        llm = HFChat(str(ROOT / "model" / "Qwen2.5-7B-Instruct"), batch_size=args.batch_size)
        kw = dict(do_sample=True, temperature=0.7, top_p=0.95)
    conv = lambda t, q: [{"role": "user", "content": t.format(q=q)}]
    progs = llm.chat([conv(PROGRAM, q) for q in qs], max_new_tokens=384)
    posed = llm.chat([conv(POSED, q) for q in qs], max_new_tokens=128)
    solves = [llm.chat([conv(SOLVE, q) for q in qs], max_new_tokens=768, **kw) for _ in range(args.k)]
    with open(d / f"rescue_{args.gen}.jsonl", "w") as fh:
        for i, u in enumerate(uids):
            A = sk[u]["answer"]
            sa = [answer_of(s[i]) for s in solves]
            cnt = collections.Counter(round(a, 4) for a in sa if a is not None)
            maj, n_maj = cnt.most_common(1)[0] if cnt else (None, 0)
            pa = run_program(progs[i])
            label = answer_of(an[u]["output"]) if u in an else None
            yes = posed[i].strip().upper().startswith("YES")
            row = {"uid": u, "program_answer": A, "skeleton_match": same(label, A),
                   "text_program": progs[i], "text_program_answer": pa, "solve_answers": sa,
                   "majority": maj, "majority_share": n_maj / args.k, "label_answer": label,
                   "well_posed": yes, "well_posed_raw": posed[i][:300]}
            row["rescued"] = (not row["skeleton_match"] and same(pa, maj) and n_maj / args.k >= 0.75
                              and same(label, maj) and yes)
            row["text_checks_pass"] = same(pa, maj) and n_maj / args.k >= 0.75 and same(label, maj) and yes
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{u} skel={row['skeleton_match']!s:5} prog={pa} maj={maj}({n_maj}/{args.k}) label={label} "
                  f"posed={yes!s:5} -> checks={row['text_checks_pass']}", flush=True)


main()
