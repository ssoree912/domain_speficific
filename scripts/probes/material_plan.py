"""General-text material for the material + seed-canvas experiment (docs/DLLM_SKELETON.md 10.13).

Each Naive prompt uid (naive-00000 ...) gets one passage from the general data D_g (CoT-Collection, math / medical /
finance / code removed: data/general/cot_collection/filtered.parquet), used as the story material of the new
problem. Every arm (seed in the prompt, seed canvas, skeleton canvas) reads the same uid -> passage, so the arms
differ only in where the seed goes.

Most CoT-Collection inputs are task instructions or multiple choice ("Classify the sentence ...", "Options: - A"),
which carry no scene to write about. Kept: inputs of 30-140 words, ASCII, with a sentence end, and none of the
instruction words in INSTR (task, answer, options, passage, ...). That leaves ~18.8k passages from 24 tasks (ropes,
squad, boolq, quartz, task_master, cosmos_qa, race, ...). The pool is shuffled once (seed 0) and uid i gets passage
i, so no passage is used twice. Passages are cut to --max-words at a sentence end.

  /root/.venvs/embed/bin/python scripts/probes/material_plan.py --n 1600
Output: data/synth/probe_methods/material_plan.jsonl  {uid, dg_id, task, material}"""
import argparse, json, random, re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INSTR = re.compile(r"(?i)\b(?:task|classif\w*|options?|choices?|answer|questions?|generate|output|input|label\w*|"
                   r"sentences?|instructions?|premise|hypothesis|true or false|yes or no|correct|incorrect|summar\w*|"
                   r"translat\w*|paraphras\w*|context|passage|article|following|below|above|given|select|choose|"
                   r"determine|identify|response|review|tweet|dialog\w*|conversation|text)\b")
_SENT = re.compile(r"(?<=[.!?])\s+")


def cut(text, max_words):
    """The passage up to max_words, ending at a sentence end when one is in range; a leading question line dropped."""
    sents = [s for s in _SENT.split(" ".join(text.split())) if s]
    if len(sents) > 1 and sents[0].endswith("?"):
        sents = sents[1:]
    out, n = [], 0
    for s in sents:
        w = len(s.split())
        if out and n + w > max_words:
            break
        out.append(s)
        n += w
    return " ".join(out) if n <= max_words * 1.5 else " ".join(" ".join(out).split()[:max_words])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1600, help="uids naive-00000 ... (the 1k runs use 1,600 prompts)")
    ap.add_argument("--max-words", type=int, default=90)
    ap.add_argument("--out", default=str(ROOT / "data/synth/probe_methods/material_plan.jsonl"))
    args = ap.parse_args()
    df = pd.read_parquet(ROOT / "data/general/cot_collection/filtered.parquet", columns=["id", "source", "task"])
    w = df.source.str.split().str.len()
    keep = (w.between(30, 140) & ~df.source.str.contains(INSTR) & df.source.str.contains(r"[.!]", regex=True)
            & df.source.map(str.isascii))
    pool = df[keep].sort_values("id").reset_index(drop=True)
    order = list(range(len(pool)))
    random.Random(0).shuffle(order)
    print(f"general pool: {len(pool)} of {len(df)} passages, {pool.task.nunique()} tasks")
    with open(args.out, "w") as fh:
        for i in range(args.n):
            r = pool.iloc[order[i]]
            fh.write(json.dumps({"uid": f"naive-{i:05d}", "dg_id": r.id, "task": r.task,
                                 "material": cut(r.source, args.max_words)}, ensure_ascii=False) + "\n")
    print(f"material plan: {args.n} uids -> {args.out}")


main()
