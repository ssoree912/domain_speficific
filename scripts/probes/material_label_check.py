"""Are the new problems answerable? Self-consistency of LLaDA's labels on the material probe sets (docs 10.13).

The new problems have no gold answer, so each of the first --n problems of a set is solved twice by the LLaDA labeler
(the labeling path of baselines_gen.py: PANGEA GSM8K annotation prompt, canvas 256 / 128 steps, loose final-answer
parser): once at temperature 0 (the label a student would train on) and once sampled at --temp2. Reported:
  answer      share with a parsable final answer (T 0)
  integer     share whose T-0 answer is an integer
  agree       share where both solves give the same final answer (a proxy for a well-posed problem)
  steps       calculation lines of the T-0 label (a line with "number ... = number"): median and the share with <= 2,
              a difficulty proxy (2026-12-07: the passage + seed canvas 1k set had fewer steps than B, and its student
              lost on the 4+ step test problems)

  ~/.conda/envs/future-dllm/bin/python scripts/probes/material_label_check.py --n 64 llada_B2 llada_M1 llada_M2 llada_M3
Rows: data/synth/probe_methods/label_check/material_<name>.jsonl (reused when complete)."""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
bg = {"__file__": str(ROOT / "scripts/baselines_gen.py")}
exec((ROOT / "scripts/baselines_gen.py").read_text().split("\ndef main()")[0], bg)
from pangea_gen import PREFIX

OUT = ROOT / "data" / "synth" / "probe_methods"
ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--temp2", type=float, default=0.7)
ap.add_argument("--batch-size", type=int, default=16)
args = ap.parse_args()
template = (ROOT / "pipeline/prompts/gsm8k_annotation.txt").read_text()
fa = bg["final_answer_loose"]
lab = None


def same(a, b):
    try:
        return a is not None and b is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def steps(label):
    """Calculation lines: a line with a number, then '=', then a number (LaTeX or plain)."""
    return sum(1 for l in (label or "").splitlines() if re.search(r"\d[^=\n]*=\s*[\\$]?\s*\d", l))


def is_int(a):
    try:
        return a is not None and float(a) == int(float(a))
    except (ValueError, OverflowError):
        return False


table = []
for name in args.names:
    path = OUT / "label_check" / f"material_{name}.jsonl"
    rows = bg["read"](path)
    if len(rows) < args.n:
        qs = [r for r in bg["read"](OUT / "gsm8k" / f"{name}.jsonl") if r.get("question")][: args.n]
        if lab is None:
            lab = bg["LLaDALabeler"](args.batch_size, temperature=0.0)
        convs = [[{"role": "user", "content": template.format(question=q["question"])}] for q in qs]
        outs = []
        for t in (0.0, args.temp2):
            lab.temperature = t
            outs.append(lab.chat(convs, assistant_prefix=PREFIX["annotation"]["gsm8k"]))
        rows = [{"uid": q["uid"], "question": q["question"], "label_t0": o0, "answer_t0": fa(o0),
                 f"label_t{args.temp2}": o1, f"answer_t{args.temp2}": fa(o1)} for q, o0, o1 in zip(qs, *outs)]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    k = len(rows)
    a0 = [r["answer_t0"] for r in rows]
    a1 = [r[f"answer_t{args.temp2}"] for r in rows]
    st = sorted(steps(r["label_t0"]) for r in rows)
    table.append((name, k, sum(a is not None for a in a0) / k, sum(map(is_int, a0)) / k,
                  sum(same(x, y) for x, y in zip(a0, a1)) / k, st[k // 2], sum(s <= 2 for s in st) / k, sum(st) / k))
    print(f"[material-label] {name}: done", flush=True)

print(f"\n| set | n | answer (T 0) | integer | agree (T 0 vs T {args.temp2}) | steps median | steps <= 2 | steps mean |")
print("|---|---|---|---|---|---|---|---|")
for name, k, has, integer, agree, smed, s2, smean in table:
    print(f"| {name} | {k} | {has:.2f} | {integer:.2f} | {agree:.2f} | {smed} | {s2:.2f} | {smean:.2f} |")
