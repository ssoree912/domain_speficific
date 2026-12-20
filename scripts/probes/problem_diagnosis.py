"""How do the synthetic problems differ from real ones under the same LLaDA labels? (2026-12-20, docs/LLADA_ONLY_PLAN.md
"라벨과 문제 나누기": real questions + LLaDA labels 22.21 vs the synthetic mix 3k 17.51, both with LLaDA labels of the same
length; user: diagnose first, the synthetic data need not match the real data.)

solve (GPU, LLaDA): 192 real problems (from the goldq_lladalabel 3k training set) and 192 synthetic problems of the mix 3k
  (64 each from B chunk 1, B chunk 2 and M2p95h chunk 1) are solved once more by the LLaDA labeler at temperature 0.7
  (256 / 128, the labeling path of baselines_gen.py). The temperature-0 label each student trained on is reused.
  "agree" = both solves give the same final answer, a proxy for a problem with one well-defined answer. On the real
  problems the GSM8K answer is known, so agreement can be checked against label correctness.
  ~/.conda/envs/future-dllm/bin/python scripts/probes/problem_diagnosis.py solve        (resumable, ~3 h)
report (CPU): agreement per set, plus whole-set statistics of the two 3k training sets (answer form, question size,
  label size, redundancy within the set: nearest-neighbour cosine with all-mpnet-base-v2, share > 0.8).
  /root/.venvs/embed/bin/python scripts/probes/problem_diagnosis.py report
Output: data/synth/probe_methods/problem_diag/solves.jsonl"""
import json, random, re, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/synth/probe_methods/problem_diag/solves.jsonl"
read = lambda p: [json.loads(l) for l in open(p)]
ann = lambda tag, n: ROOT / f"data/synth/aug_naive_{tag}/gsm8k/n{n}/annotate.jsonl"
CHUNKS = [("real", "goldlabel", 3000, 192), ("B1", "lladab2", 1000, 64), ("B2", "lladab2x", 1000, 64),
          ("H1", "lladam2p95h", 1000, 64)]
TEMP2 = 0.7


def num(s):
    if s is None:
        return None
    m = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m[-1]) if m else None


def same(a, b):
    a, b = num(a), num(b)
    return a is not None and b is not None and abs(a - b) < 1e-6


def train_rows(tag, n, k=None):
    """The annotate rows that entered the training set (the first n with an answer), in order."""
    rows = [r for r in read(ann(tag, n)) if r["label_answer"] is not None][: k or n]
    return rows


def picks():
    out = []
    for name, tag, n, k in CHUNKS:
        rows = train_rows(tag, n)
        for r in random.Random(0).sample(rows, k):
            out.append({"set": name, "uid": r["uid"], "question": r["instruction"], "label_t0": r["output"],
                        "answer_t0": r["label_answer"]})
    return out


def solve():
    sys.path.insert(0, str(ROOT / "scripts"))
    bg = {"__file__": str(ROOT / "scripts/baselines_gen.py")}
    exec((ROOT / "scripts/baselines_gen.py").read_text().split("\ndef main()")[0], bg)
    from pangea_gen import PREFIX
    template = (ROOT / "pipeline/prompts/gsm8k_annotation.txt").read_text()
    todo = picks()
    done = {(r["set"], r["uid"]) for r in read(OUT)} if OUT.exists() else set()
    todo = [p for p in todo if (p["set"], p["uid"]) not in done]
    print(f"[diag] {len(done)} solved, {len(todo)} to solve at T {TEMP2}", flush=True)
    if not todo:
        return
    lab = bg["LLaDALabeler"](16, gen_length=256, steps=128, temperature=TEMP2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(todo), 64):
        part = todo[s:s + 64]
        convs = [[{"role": "user", "content": template.format(question=p["question"])}] for p in part]
        outs = lab.chat(convs, assistant_prefix=PREFIX["annotation"]["gsm8k"])
        with open(OUT, "a") as fh:
            for p, o in zip(part, outs):
                fh.write(json.dumps({**p, "label_t2": o, "answer_t2": bg["final_answer_loose"](o)}, ensure_ascii=False) + "\n")
        print(f"[diag] {len(done) + s + len(part)}/{len(done) + len(todo)}", flush=True)


def ci(x):
    """Share and a 95% bootstrap interval."""
    rng = random.Random(0)
    bs = sorted(sum(rng.choices(x, k=len(x))) / len(x) for _ in range(2000))
    return f"{sum(x) / len(x):.2f} [{bs[50]:.2f}, {bs[1949]:.2f}]"


def report():
    gold = {g["uid"]: g["output"].rsplit("The answer is:", 1)[1] for g in read(ROOT / "data/train/gsm8k/gold_n7000.jsonl")}
    rows = read(OUT)
    sets = {}
    for r in rows:
        sets.setdefault(r["set"], []).append(r)
    syn = [r for r in rows if r["set"] != "real"]
    print(f"## Second solve at T {TEMP2} vs the training label (T 0)\n")
    print("| set | n | answer at T 0.7 | agree with the training label [95% CI] |")
    print("|---|---|---|---|")
    for name, rs in list(sets.items()) + [("synthetic (B1 + B2 + H1)", syn)]:
        print(f"| {name} | {len(rs)} | {sum(r['answer_t2'] is not None for r in rs) / len(rs):.2f} | "
              f"{ci([same(r['answer_t0'], r['answer_t2']) for r in rs])} |")
    real = sets.get("real", [])
    if real:
        ok = [same(r["answer_t0"], gold[r["uid"]]) for r in real]
        ag = [same(r["answer_t0"], r["answer_t2"]) for r in real]
        print(f"\nreal problems: training label right {sum(ok) / len(ok):.2f}; "
              f"right when the two solves agree {sum(o for o, a in zip(ok, ag) if a) / max(1, sum(ag)):.2f} (n {sum(ag)}), "
              f"when they disagree {sum(o for o, a in zip(ok, ag) if not a) / max(1, len(ag) - sum(ag)):.2f} (n {len(ag) - sum(ag)})")

    print("\n## The two 3k training sets (all rows)\n")
    realrows = train_rows("goldlabel", 3000)
    lab = {}
    for _, tag, n, _ in CHUNKS[1:]:
        for r in train_rows(tag, n):
            lab.setdefault(r["instruction"].strip().lower(), r["label_answer"])
    mix = read(ROOT / "data/synth/scale/aug3k_b2kh1k_gsm8k_n3000_s43.jsonl")
    mixrows = [{"instruction": r["instruction"], "output": r["output"], "label_answer": lab[r["instruction"].strip().lower()]}
               for r in mix]
    from sentence_transformers import SentenceTransformer
    import numpy as np
    m = SentenceTransformer(str(ROOT / "model/all-mpnet-base-v2"), device="cpu")
    print("| set | answer integer | answer <= 0 | question words (median) | numbers in question (median) | "
          "label words (median) | nearest other problem: cos mean | share with a near-duplicate > 0.8 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, rs in [("real questions + LLaDA labels (22.21)", realrows), ("mix 3k, synthetic (17.51)", mixrows)]:
        a = [num(r["label_answer"]) for r in rs]
        E = m.encode([r["instruction"] for r in rs], batch_size=64, normalize_embeddings=True)
        S = E @ E.T
        np.fill_diagonal(S, -1)
        nn = S.max(1)
        nums = st.median(len(re.findall(r"\d+(?:\.\d+)?", r["instruction"].replace(",", ""))) for r in rs)
        print(f"| {name} | {sum(x is not None and x == int(x) for x in a) / len(a):.3f} | "
              f"{sum(x is not None and x <= 0 for x in a) / len(a):.3f} | "
              f"{st.median(len(r['instruction'].split()) for r in rs)} | "
              f"{nums} | "
              f"{st.median(len(r['output'].split()) for r in rs)} | {nn.mean():.3f} | {(nn > 0.8).mean():.3f} |")


{"solve": solve, "report": report}[sys.argv[1]]()
