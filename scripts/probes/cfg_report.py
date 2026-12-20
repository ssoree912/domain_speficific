"""CFG probe report (docs/LLADA_ONLY_PLAN.md "CFG로 간격 메우기", 2026-12-20): is a problem made with CFG better posed?

For each probe set (128 prompts, data/synth/probe_methods/gsm8k/<name>.jsonl) and its LLaDA label check
(label_check/material_<name>.jsonl: the training label at T 0 and one more solve at T 0.7, material_label_check.py):
  pass        well-formed and nearest seed cosine <= 0.8 (the 1k filter, postfilter_report.py); copy = nearest seed > 0.8
  agree       the two LLaDA answers are the same (a proxy for one well-defined answer); on all 128 (paired with
              llada_B2 by uid, item bootstrap) and on the problems that pass
  integer     the T-0 answer is a whole number (every GSM8K answer is)
  steps       calculation lines of the T-0 label ("number ... = number"), median and share <= 2 (difficulty)
  own seed    cosine to the problem's own canvas seed (source_seed), mean
  siblings    problems from the same canvas seed (86 pairs among the 128 prompts): pair cosine mean and share > 0.8.
              The diagnosis found 30% of the synthetic 3k with a near-duplicate (real 3%), 79% of them siblings of
              one seed (3,000 problems from 100 seeds)
Reference: real GSM8K train problems under the same check (problem_diagnosis.py, set "real").
  /root/.venvs/embed/bin/python scripts/probes/cfg_report.py llada_B2 llada_B2cfgP1 ..."""
import json, random, re, statistics as st, sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data/synth/probe_methods"
read = lambda p: [json.loads(l) for l in open(p)] if Path(p).exists() else []


def num(s):
    if s is None:
        return None
    m = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m[-1]) if m else None


def same(a, b):
    a, b = num(a), num(b)
    return a is not None and b is not None and abs(a - b) < 1e-6


def steps(label):
    return sum(1 for l in (label or "").splitlines() if re.search(r"\d[^=\n]*=\s*[\\$]?\s*\d", l))


def well_formed(q):
    w = q.split()
    return ("?" in q and len(re.findall(r"\d", q)) >= 2 and 12 <= len(w) <= 150
            and sum(c.isascii() for c in q) / max(1, len(q)) > 0.97 and not re.search(r"<[^>]{0,20}>|Example \d", q))


def boot(x, paired=None, n=4000):
    rng = np.random.default_rng(0)
    x = np.asarray(x, float) - (0 if paired is None else np.asarray(paired, float))
    bs = np.sort(x[rng.integers(0, len(x), (n, len(x)))].mean(1))
    return f"{x.mean():+.2f} [{bs[int(0.025 * n)]:+.2f}, {bs[int(0.975 * n)]:+.2f}]" if paired is not None else \
        f"{x.mean():.2f} [{bs[int(0.025 * n)]:.2f}, {bs[int(0.975 * n)]:.2f}]"


names = sys.argv[1:]
uids = [r["uid"] for r in read(P / "gsm8k/llada_B2.jsonl")][:128]
m = SentenceTransformer(str(ROOT / "model/all-mpnet-base-v2"), device="cpu")
seeds = read(ROOT / "data/seeds/gsm8k.jsonl")
Es = m.encode([s["question"] for s in seeds], normalize_embeddings=True)
sidx = {s["id"]: i for i, s in enumerate(seeds)}
base = {r["uid"]: same(r["answer_t0"], r["answer_t0.7"]) for r in read(P / "label_check/material_llada_B2.jsonl")}
sib_rows = []
print("| set | well-formed | seed copy (> 0.8) | pass / 128 | agree, all | agree − B2, paired | agree, pass | "
      "answer (T 0) | integer | steps median | steps <= 2 | label words |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for name in names:
    gen = {r["uid"]: r for r in read(P / f"gsm8k/{name}.jsonl")}
    lab = {r["uid"]: r for r in read(P / f"label_check/material_{name}.jsonl")}
    if not gen or len(lab) < 100:
        print(f"| {name} | (not ready: {len(gen)} problems, {len(lab)} labels) |")
        continue
    us = [u for u in uids if u in gen and gen[u].get("question")]
    qs = [gen[u]["question"] for u in us]
    E = m.encode(qs, normalize_embeddings=True)
    ns = (E @ Es.T).max(1)
    own = [float(E[i] @ Es[sidx[gen[u]["source_seed"]]]) for i, u in enumerate(us) if gen[u].get("source_seed") in sidx]
    pr = [float(E[i] @ E[j]) for i in range(len(us)) for j in range(i + 1, len(us))
          if gen[us[i]].get("source_seed") and gen[us[i]].get("source_seed") == gen[us[j]].get("source_seed")]
    sib_rows.append(f"| {name} | {np.mean(own):.3f} | {len(pr)} | {np.mean(pr):.3f} | {np.mean(np.array(pr) > 0.8):.2f} |")
    wf = [well_formed(q) for q in qs]
    ok = {u for u, w, s in zip(us, wf, ns) if w and s <= 0.8}
    ag = {u: same(r["answer_t0"], r["answer_t0.7"]) for u, r in lab.items()}
    common = [u for u in uids if u in ag and u in base]
    pas = [u for u in us if u in ok and u in lab]
    a0 = [num(lab[u]["answer_t0"]) for u in pas]
    stp = [steps(lab[u]["label_t0"]) for u in pas]
    print(f"| {name} | {np.mean(wf):.2f} | {np.mean(ns > 0.8):.2f} | {len(ok)} | {boot([ag[u] for u in uids if u in ag])} | "
          f"{boot([ag[u] for u in common], [base[u] for u in common]) if name != 'llada_B2' else '–'} | "
          f"{np.mean([ag[u] for u in pas]):.2f} | {np.mean([a is not None for a in a0]):.2f} | "
          f"{np.mean([a is not None and a == int(a) for a in a0]):.2f} | {st.median(stp)} | {np.mean([s <= 2 for s in stp]):.2f} | "
          f"{st.median(len((lab[u]['label_t0'] or '').split()) for u in pas)} |")
real = [r for r in read(P / "problem_diag/solves.jsonl") if r["set"] == "real"]
if real:
    stp = [steps(r["label_t0"]) for r in real]
    print(f"| real GSM8K train (problem_diag, {len(real)}) | | | | {boot([same(r['answer_t0'], r['answer_t2']) for r in real])} | | | "
          f"1.00 | | {st.median(stp)} | {np.mean([s <= 2 for s in stp]):.2f} | {st.median(len(r['label_t0'].split()) for r in real)} |")
print("\n| set | cos to own canvas seed, mean | sibling pairs | sibling cos, mean | sibling pairs > 0.8 |")
print("|---|---|---|---|---|")
print("\n".join(sib_rows))
