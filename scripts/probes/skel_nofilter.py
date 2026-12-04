"""Skeleton method WITHOUT answer filtering, to compare with the baselines on equal terms (PANGEA does not filter
labels for correctness; neither do our Naive / Evol-Instruct runs). docs/DLLM_SKELETON.md 9.4.

Kept: the skeleton stage (check() + consistency check) -- it is the generation procedure, before any question text.
Removed: verify (solve == program answer), label == program answer, label resampling.
Same as the baselines: one label sample per question, rows without a final answer dropped, the first n rows.

Reuses the run's written questions; a question keeps its first-sample label when annotate_dgemma.jsonl still holds it
(label_tries == 1); questions never labeled (failed verify) or relabeled (tries > 1) get one fresh sample.

  python scripts/probes/skel_nofilter.py --dir data/synth/skel_aug_skel/gsm8k/n500 --n 500
Output: <dir>/train_dgemma_nofilter.jsonl (+ program_match / verified flags in nofilter_meta.jsonl)"""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
NUM = r"-?\d[\d,]*(?:\.\d+)?"
same = lambda a, b: a is not None and b is not None and abs(a - b) <= 1e-4 * max(1, abs(b))


def final_answer(text):
    m = re.findall(r"answer is[:\s]*\**\s*\$?\s*(" + NUM + ")", text or "", re.I)
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--suffix", default="", help="output train_dgemma_nofilter<suffix>.jsonl (e.g. _n1000)")
    args = ap.parse_args()
    d = ROOT / args.dir
    rd = lambda f: [json.loads(l) for l in open(d / f)]
    sk = rd("skeleton.jsonl")
    wr = {r["uid"]: r for r in rd("write_dgemma.jsonl")}
    ann = {r["uid"]: r for r in rd("annotate_dgemma.jsonl")}
    ver = {r["uid"]: r["solve_answer"] for r in rd("verify_dgemma.jsonl")}
    fresh_p = d / "annotate_dgemma_nofilter_fresh.jsonl"
    need = [r["uid"] for r in sk if r["uid"] not in ann or ann[r["uid"]].get("label_tries", 1) > 1]
    fresh = {json.loads(l)["uid"]: json.loads(l) for l in open(fresh_p)} if fresh_p.exists() else {}
    todo = [u for u in need if u not in fresh]
    print(f"{len(sk)} questions; first-sample labels reused {len(sk) - len(need)}; fresh single samples needed {len(need)} "
          f"({len([u for u in need if u not in ann])} never labeled, {len([u for u in need if u in ann])} relabeled); to do {len(todo)}",
          flush=True)
    if todo:
        from dgemma_chat import DGemmaChat
        from pangea_gen import PREFIX
        llm = DGemmaChat(str(ROOT / "model" / "diffusiongemma-26B-A4B-it"), batch_size=args.batch_size)
        template = (ROOT / "pipeline" / "prompts" / "gsm8k_annotation.txt").read_text()
        outs = llm.chat([[{"role": "user", "content": template.format(question=wr[u]["question"])}] for u in todo],
                        max_new_tokens=1536, assistant_prefix=PREFIX["annotation"]["gsm8k"], do_sample=True)
        with open(fresh_p, "a") as fh:
            for u, o in zip(todo, outs):
                fresh[u] = {"uid": u, "output": o}
                fh.write(json.dumps(fresh[u], ensure_ascii=False) + "\n")
    rows = []
    for r in sk:
        u = r["uid"]
        out = fresh[u]["output"] if u in fresh else ann[u]["output"]
        la = final_answer(out)
        if la is None:
            continue
        rows.append({"uid": u, "instruction": wr[u]["question"], "output": out,
                     "program_match": same(la, r["answer"]), "verified": same(ver.get(u), r["answer"])})
    train = rows[: args.n]
    with open(d / f"train_dgemma_nofilter{args.suffix}.jsonl", "w") as fh, open(d / f"nofilter_meta{args.suffix}.jsonl", "w") as fm:
        for t in train:
            fh.write(json.dumps({k: t[k] for k in ("uid", "instruction", "output")}, ensure_ascii=False) + "\n")
            fm.write(json.dumps({k: t[k] for k in ("uid", "program_match", "verified")}) + "\n")
    n = len(train)
    print(f"with a final answer {len(rows)} of {len(sk)}; train {n}; of these, label == program answer "
          f"{sum(t['program_match'] for t in train) / max(1, n):.2f}, question verified {sum(t['verified'] for t in train) / max(1, n):.2f}",
          flush=True)


main()
