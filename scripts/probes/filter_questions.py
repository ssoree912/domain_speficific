"""Filter generated training questions before labeling (docs/DLLM_SKELETON.md 10.8).

Drops, in order:
  ill-formed   well_formed() of dllm_diversity_methods.py fails: no "?", fewer than two digits, outside 12..150 words,
               non-ASCII, a leftover tag or "Example N" (LLaDA sometimes echoes the prompt)
  seed copy    the nearest of the 100 seed problems has cosine > --max-seed-sim (all-mpnet-base-v2): the problem is a
               reworded seed, not a new one (the start canvas of method B is a partly hidden seed, so this happens)
Then keeps the first --keep in the original order.

  /root/.venvs/embed/bin/python scripts/probes/filter_questions.py --inp questions_raw.jsonl --out questions.jsonl --keep 1100"""
import argparse, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_M = {"__file__": str(ROOT / "scripts/probes/dllm_diversity_methods.py")}
exec((ROOT / "scripts/probes/dllm_diversity_methods.py").read_text().split("\nap = argparse.ArgumentParser()")[0], _M)
read, well_formed = _M["read"], _M["well_formed"]
_ECHO = re.compile(r"^\s*(?:(?:here is|here's)[^:\n]{0,80}:\s*|example\s*\d*\s*:\s*|problem\s*:\s*)+", re.I)

ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--keep", type=int, default=0, help="keep the first this many (0 = all that pass)")
ap.add_argument("--max-seed-sim", type=float, default=0.8)
ap.add_argument("--copies-out", default="", help="also write the well-formed seed copies here (for llada_copy_repair.py)")
args = ap.parse_args()
rows = read(args.inp)
for r in rows:
    r["question"] = _ECHO.sub("", r["question"]).strip()
from sentence_transformers import SentenceTransformer
m = SentenceTransformer(str(ROOT / "model" / "all-mpnet-base-v2"), device="cpu")
enc = lambda xs: m.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
seeds = read(ROOT / "data/seeds/gsm8k.jsonl")
S = enc([r["question"] for r in rows]) @ enc([s["question"] for s in seeds]).T
sim, near = S.max(1), S.argmax(1)
wf = [well_formed(r["question"]) for r in rows]
kept = [dict(r, nearest_seed_sim=round(float(s), 3)) for r, s, w in zip(rows, sim, wf) if w and s <= args.max_seed_sim]
n_bad, n_copy = sum(not w for w in wf), sum(w and s > args.max_seed_sim for s, w in zip(sim, wf))
print(f"[filter] {len(rows)} questions: {n_bad} ill-formed, {n_copy} seed copies (> {args.max_seed_sim}), "
      f"{len(kept)} pass", flush=True)
if args.copies_out:
    copies = [dict(r, nearest_seed_sim=round(float(s), 3), nearest_seed=seeds[j]["id"])
              for r, s, j, w in zip(rows, sim, near, wf) if w and s > args.max_seed_sim]
    with open(args.copies_out, "w") as fh:
        for r in copies:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[filter] {len(copies)} seed copies -> {args.copies_out}", flush=True)
if args.keep:
    if len(kept) < args.keep:
        print(f"[filter] WARNING: only {len(kept)} pass, fewer than --keep {args.keep}", flush=True)
    kept = kept[: args.keep]
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as fh:
    for r in kept:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[filter] wrote {len(kept)} -> {args.out}", flush=True)
