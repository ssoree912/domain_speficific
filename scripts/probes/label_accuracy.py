"""How often is a LLaDA label right? (2026-12-17, docs/LLADA_ONLY_PLAN.md "실제 GSM8K와 비교")

The synthetic problems have no reference answer, so the labeler is run on real GSM8K train problems instead, with the
labeling setup of every LLaDA chunk (scripts/baselines_gen.py --lm llada: the PANGEA annotation prompt, an empty
canvas of 256 tokens, 128 steps, temperature 0, final_answer_loose), and its answer is compared with GSM8K's.
  prep:  ~/.conda/envs/future-dllm/bin/python scripts/probes/label_accuracy.py prep --n 500
         -> data/synth/aug_naive_goldlabel/gsm8k/n500/questions.jsonl (the first 500 gold problems, gold_n500)
  label: ~/.conda/envs/future-dllm/bin/python scripts/baselines_gen.py naive --n 500 --tag goldlabel --lm llada \\
           --label-len 256 --label-steps 128 --over 0
  score: ~/.conda/envs/future-dllm/bin/python scripts/probes/label_accuracy.py score --n 500
Labels vs problems (2026-12-17, user approved): the first 3,200 gold problems labeled the same way, the first 3,000
with an answer as a training set (as each synthetic 1k: 1,100 labeled, the first 1,000 with an answer):
  prep --n 3000 --count 3200 --reuse 500   (questions; the 500 labels above are copied, not redone)
  baselines_gen.py naive --n 3000 --tag goldlabel --lm llada --label-len 256 --label-steps 128 --over 0
  -> data/synth/aug_naive_goldlabel/gsm8k/n3000/train.jsonl: real questions, LLaDA labels
Caveat: GSM8K train may be in LLaDA's training data, so this is an upper bound for the synthetic problems, which can
also be ill-posed (no single right answer) in ways real problems are not."""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
read = lambda p: [json.loads(l) for l in open(p)]


def num(s):
    if s is None:
        return None
    m = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "score"])
    ap.add_argument("--n", type=int, default=500, help="the run directory n<N> (training rows wanted)")
    ap.add_argument("--count", type=int, default=0, help="prep: gold problems to label (default --n)")
    ap.add_argument("--reuse", type=int, default=0, help="prep: copy the labels of run n<reuse> (same first uids)")
    args = ap.parse_args()
    d = ROOT / f"data/synth/aug_naive_goldlabel/gsm8k/n{args.n}"
    allgold = read(ROOT / "data/train/gsm8k/gold_n7000.jsonl")
    gold = allgold[: args.count or args.n]
    ans = {g["uid"]: num(g["output"].rsplit("The answer is:", 1)[1]) for g in gold}
    if args.stage == "prep":
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "questions.jsonl", "w") as fh:
            for g in gold:
                fh.write(json.dumps({"uid": g["uid"], "question": g["instruction"], "generator": "gsm8k-train"}) + "\n")
        print(f"{len(gold)} gold problems -> {d / 'questions.jsonl'}")
        if args.reuse:
            src = read(ROOT / f"data/synth/aug_naive_goldlabel/gsm8k/n{args.reuse}/annotate.jsonl")
            assert [r["uid"] for r in src] == [g["uid"] for g in gold[: len(src)]], "reused labels are not the first uids"
            with open(d / "annotate.jsonl", "w") as fh:
                for r in src:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{len(src)} labels copied from n{args.reuse}")
        return
    rows = read(d / "annotate.jsonl")
    gold = allgold
    ans = {g["uid"]: num(g["output"].rsplit("The answer is:", 1)[1]) for g in gold}
    got = [num(r["label_answer"]) for r in rows]
    has = [g is not None for g in got]
    right = [g is not None and abs(g - ans[r["uid"]]) < 1e-6 for r, g in zip(rows, got)]
    gsteps = {g["uid"]: len(g["output"].splitlines()) - 1 for g in gold}
    n = len(rows)
    print(f"{n} real GSM8K train problems labeled by LLaDA (256 / 128, T 0)")
    print(f"  label states an answer: {sum(has) / n:.3f}")
    print(f"  answer right (of all): {sum(right) / n:.3f}")
    print(f"  answer right (of those with an answer = what enters train.jsonl): {sum(right) / max(1, sum(has)):.3f}")
    print("  by GSM8K solution lines: " + ", ".join(
        f"{lab} {sum(r for r, row in zip(right, rows) if f(gsteps[row['uid']])) / max(1, sum(1 for row in rows if f(gsteps[row['uid']]))):.2f}"
        f" (n {sum(1 for row in rows if f(gsteps[row['uid']]))})"
        for lab, f in [("<=2", lambda s: s <= 2), ("3", lambda s: s == 3), ("4", lambda s: s == 4), (">=5", lambda s: s >= 5)]))


main()
