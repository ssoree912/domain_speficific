"""Real GSM8K train sets of growing size, for the gold-vs-general-data comparison (2026-12-17, user: compare the
general-data mix with training on GSM8K train data).

Same selection and format as data/train/gsm8k/gold_n1000.jsonl (the 1k ceiling):
  - the 100 seeds (data/seeds/gsm8k.jsonl) excluded, then pandas .sample(random_state=0) over the rest; numpy's
    sampling without replacement is a prefix of one permutation, so every size starts with the same rows and
    gold_n1000 is the first 1,000 of each (checked below);
  - output = the GSM8K solution with the <<calc>> annotations removed and "#### N" written as "The answer is: N".
  ~/.conda/envs/future-dllm/bin/python scripts/make_gold_sets.py --sizes 2000 3000 4000 5000 6000 7000
Output: data/train/gsm8k/gold_n{size}.jsonl  {uid: gold-<train row>, instruction, output}"""
import argparse, json, re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def fmt(answer):
    body, final = answer.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).rstrip()
    return f"{body}\nThe answer is: {final.strip()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    args = ap.parse_args()
    df = pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet")
    seeds = {int(json.loads(l)["id"].split("-")[1]) for l in open(ROOT / "data/seeds/gsm8k.jsonl")}
    rest = df[~df.index.isin(seeds)]
    assert max(args.sizes) <= len(rest), f"only {len(rest)} non-seed train problems"
    order = rest.sample(n=len(rest), random_state=0)
    rows = [{"uid": f"gold-{i}", "instruction": q, "output": fmt(a)} for i, q, a in zip(order.index, order.question, order.answer)]
    ref = [json.loads(l) for l in open(ROOT / "data/train/gsm8k/gold_n1000.jsonl")]
    assert rows[:1000] == ref, "the first 1,000 rows differ from gold_n1000.jsonl"
    print(f"{len(rest)} non-seed train problems; first 1,000 identical to gold_n1000.jsonl")
    for n in args.sizes:
        out = ROOT / f"data/train/gsm8k/gold_n{n}.jsonl"
        with open(out, "w") as fh:
            for r in rows[:n]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"gold_n{n}: {n} rows -> {out}")


main()
