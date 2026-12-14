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
Output: data/synth/probe_methods/material_plan.jsonl  {uid, dg_id, task, material}

--select profile (2026-12-07): random passages were mostly science / history (an endotherm, Islamic architecture), and
the seed-canvas arm used the passage in only 26% of its problems. PANGEA picks general data by a domain profile; here
the profile is the 100 GSM8K seeds. Each passage is scored by its mean cosine to its 5 nearest seeds (all-mpnet-base-v2,
the passage cut as used); passages within cosine --max-test-sim of a GSM8K test question are dropped (no test
leakage). The top 2 x --n passages are kept and shuffled (seed 0) so the pool is not only the most seed-like ones;
uid i gets passage i.
Output: data/synth/probe_methods/material_plan_profile.jsonl  {uid, dg_id, task, material, score}"""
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
    ap.add_argument("--select", choices=["random", "profile"], default="random")
    ap.add_argument("--max-test-sim", type=float, default=0.7, help="profile: drop passages this close to a GSM8K test question")
    ap.add_argument("--pool-n", type=int, default=0,
                    help="profile: the top 2 x pool-n passages are shuffled (seed 0) for the first uids and the next ones "
                         "(seed 1) for the rest, so --n 4200 --pool-n 1600 extends the 1,600-uid plan and keeps its uids")
    ap.add_argument("--extend", default="",
                    help="profile: keep this plan's uids as they are and add uids up to --n: the next (new uids) unused "
                         "passages by profile rank, shuffled (seed 2) so every new chunk gets the same mix (10k "
                         "scaling, 2026-12-14). No 2x margin here: 2 x 6,500 would reach nearly the whole remaining "
                         "pool, mean profile score 0.177, below the pool's 0.206")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert not args.extend or args.select == "profile", "--extend works on a profile plan"
    out = args.out or str(ROOT / "data/synth/probe_methods" / ("material_plan.jsonl" if args.select == "random"
                                                                 else "material_plan_profile.jsonl"))
    df = pd.read_parquet(ROOT / "data/general/cot_collection/filtered.parquet", columns=["id", "source", "task"])
    w = df.source.str.split().str.len()
    keep = (w.between(30, 140) & ~df.source.str.contains(INSTR) & df.source.str.contains(r"[.!]", regex=True)
            & df.source.map(str.isascii))
    pool = df[keep].sort_values("id").reset_index(drop=True)
    print(f"general pool: {len(pool)} of {len(df)} passages, {pool.task.nunique()} tasks")
    mats = [cut(s, args.max_words) for s in pool.source]
    score = [None] * len(pool)
    if args.select == "random":
        order = list(range(len(pool)))
        random.Random(0).shuffle(order)
    else:
        import numpy as np
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(ROOT / "model" / "all-mpnet-base-v2"))
        enc = lambda xs: model.encode(xs, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        seeds = [json.loads(l)["question"] for l in open(ROOT / "data/seeds/gsm8k.jsonl")]
        test = pd.read_parquet(ROOT / "data/eval/gsm8k/test.parquet").question.tolist()
        E, Es, Et = enc(mats), enc(seeds), enc(test)
        top5 = np.sort(E @ Es.T, axis=1)[:, -5:].mean(1)
        leak = (E @ Et.T).max(1) > args.max_test_sim
        print(f"profile: {leak.sum()} passages within cosine {args.max_test_sim} of a GSM8K test question dropped")
        ranked = [i for i in np.argsort(-top5) if not leak[i]]
        P = args.pool_n or args.n
        head, tail = list(ranked[: 2 * P]), list(ranked[2 * P: 2 * P + 2 * max(0, args.n - 2 * P)])
        random.Random(0).shuffle(head)
        random.Random(1).shuffle(tail)
        order = head + tail
        if args.extend:
            old = [json.loads(l) for l in open(args.extend)]
            row = {d: i for i, d in enumerate(pool.id)}
            order = [row[p["dg_id"]] for p in old]
            taken = set(order)
            more = [i for i in ranked if i not in taken][: args.n - len(old)]
            random.Random(2).shuffle(more)
            order += more
            print(f"extend: {len(old)} uids kept, {len(more)} added: the next unused by rank")
            for a, b in [(0, len(old)), (len(old), args.n)]:
                print(f"  uids {a}-{b - 1}: mean profile score {top5[order[a:b]].mean():.3f}")
        used = order[: args.n]
        assert len(set(used)) == args.n, "a passage is used twice"
        print(f"profile score: all {top5.mean():.3f}, used {top5[used].mean():.3f} (min {top5[used].min():.3f})")
        score = top5.tolist()
    with open(out, "w") as fh:
        for i in range(args.n):
            j = order[i]
            r = pool.iloc[j]
            fh.write(json.dumps({"uid": f"naive-{i:05d}", "dg_id": r.id, "task": r.task, "material": mats[j],
                                 **({"score": round(score[j], 4)} if score[j] is not None else {})},
                                ensure_ascii=False) + "\n")
    tasks = pd.Series([pool.task.iloc[order[i]] for i in range(args.n)]).value_counts()
    print("tasks:", ", ".join(f"{t} {c}" for t, c in tasks.head(8).items()))
    print(f"material plan ({args.select}): {args.n} uids -> {out}")


main()
