"""How good is LLaDA-8B-Instruct as the labeler of its own problems? (docs/DLLM_SKELETON.md 10.11)

Labels the first --n seed problems (GSM8K train, gold answer known) through the exact labeling path of
baselines_gen.py (PANGEA GSM8K annotation prompt, LLaDALabeler, temperature 0) for each canvas setting LEN/STEPS,
and reports accuracy against the gold answer, the share with a parsable final answer, words and seconds per problem.
The setting picks the labeling run for the LLaDA-only pipeline (LLaDA writes and labels).

  ~/.conda/envs/future-dllm/bin/python scripts/probes/llada_label_check.py --n 48 --cfg 256/128 --cfg 384/192 --cfg 256/64"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
bg = {"__file__": str(ROOT / "scripts/baselines_gen.py")}
exec((ROOT / "scripts/baselines_gen.py").read_text().split("\ndef main()")[0], bg)
from pangea_gen import PREFIX

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--cfg", action="append", required=True, help="LEN/STEPS, e.g. 256/128")
ap.add_argument("--temp", type=float, default=0.0)
ap.add_argument("--batch-size", type=int, default=16)
args = ap.parse_args()
out = ROOT / "data/synth/probe_methods/label_check"
out.mkdir(parents=True, exist_ok=True)
seeds = bg["read"](ROOT / "data/seeds/gsm8k.jsonl")[: args.n]
gold = [s["answer"].split("####")[-1].strip().replace(",", "") for s in seeds]
template = (ROOT / "pipeline/prompts/gsm8k_annotation.txt").read_text()
convs = [[{"role": "user", "content": template.format(question=s["question"])}] for s in seeds]
lab = bg["LLaDALabeler"](args.batch_size, temperature=args.temp)


def same(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


rows = []
for cfg in args.cfg:
    lab.gen_length, lab.steps = map(int, cfg.split("/"))
    t0 = time.time()
    outs = lab.chat(convs, assistant_prefix=PREFIX["annotation"]["gsm8k"])
    sec = (time.time() - t0) / len(seeds)
    ans = [bg["final_answer_loose"](o) for o in outs]
    with open(out / f"llada_{lab.gen_length}_{lab.steps}.jsonl", "w") as fh:
        for s, o, a, g in zip(seeds, outs, ans, gold):
            fh.write(json.dumps({"id": s["id"], "output": o, "label_answer": a, "gold": g, "correct": same(a, g)}) + "\n")
    acc = sum(same(a, g) for a, g in zip(ans, gold)) / len(seeds)
    has = sum(a is not None for a in ans) / len(seeds)
    words = sorted(len(o.split()) for o in outs)
    rows.append((cfg, acc, has, words[len(words) // 2], sec))
    print(f"[label-check] {cfg}: acc {acc:.3f}  final answer {has:.3f}  median words {words[len(words) // 2]}  "
          f"{sec:.1f}s/problem", flush=True)

print(f"\n| LEN/STEPS | accuracy (n={len(seeds)}) | final answer | median words | s/problem | est. h per 1,100 |")
print("|---|---|---|---|---|---|")
for cfg, acc, has, w, sec in rows:
    print(f"| {cfg} | {acc:.3f} | {has:.3f} | {w} | {sec:.1f} | {sec * 1100 / 3600:.1f} |")
