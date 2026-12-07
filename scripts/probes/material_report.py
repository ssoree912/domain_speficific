"""Does the new problem use the general passage, and how much of the seed's story is left? (docs/DLLM_SKELETON.md 10.13)

For each probe set (data/synth/probe_methods/gsm8k/<name>.jsonl), with the uid's passage from material_plan.py and
the uid's seed D (the other seed: B's canvas seed, Example 4 of arm 1):
  material share   content words of the problem that appear in the passage / content words of the problem
  uses material    problems sharing >= 2 content words with the passage
  seed-D share     content words of the problem that appear in seed D (the seed's story carried over)
Content words: lower case, >= 3 letters, not in STOP (dllm_diversity_methods.py) or STRUCT (llada_diversity_methods.py),
plural / possessive endings cut. A set made without the passage (llada_B2) is the chance level: the same uid's
passage, which that model never saw.

  /root/.venvs/embed/bin/python scripts/probes/material_report.py llada_B2 llada_M1 llada_M2 llada_M3"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "synth" / "probe_methods" / "gsm8k"
read = lambda p: [json.loads(l) for l in open(p)] if Path(p).exists() else []
src = (ROOT / "scripts/probes/dllm_diversity_methods.py").read_text()
STOP = set(src.split('STOP = set("""')[1].split('""".split())')[0].split())
lsrc = (ROOT / "scripts/probes/llada_diversity_methods.py").read_text()
STRUCT = set(lsrc.split('STRUCT = set("""')[1].split('""".split())')[0].split())


def stem(w):
    w = w.lower().removesuffix("'s")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def words(text):
    return {stem(w) for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text or "")
            if len(w) >= 3 and w.lower() not in STOP and w.lower() not in STRUCT}


def grams(text, n=4):
    w = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    names = sys.argv[1:] or ["llada_B2", "llada_M1", "llada_M2", "llada_M3"]
    # each set's own passages: params.mplan 0 = random plan, 1 = profile plan (material_plan.py --select profile)
    plans = {k: {p["uid"]: p["material"] for p in read(OUT.parent / f)}
             for k, f in ((0, "material_plan.jsonl"), (1, "material_plan_profile.jsonl"))}
    seeds = {s["id"]: s["question"] for s in read(ROOT / "data/seeds/gsm8k.jsonl")}
    print("Echo: >= half of the problem's word 4-grams are in the passage (the passage copied, not a new problem).\n"
          "Material share, uses material and seed-D share are over the problems that are not echoes.\n")
    print("| set | n | passage echo | material share | uses material (>= 2 words) | seed-D share | content words / problem |")
    print("|---|---|---|---|---|---|---|")
    for name in names:
        rows = [r for r in read(OUT / f"{name}.jsonl") if r.get("question")]
        if not rows:
            print(f"| {name} | missing | | | | | |")
            continue
        plan = plans[(rows[0].get("params") or {}).get("mplan", 0)]
        ms, use, ss, nw, echo = [], [], [], [], 0
        for r in rows:
            q = words(r["question"])
            g = grams(r["question"])
            if g and len(g & grams(plan.get(r["uid"], ""))) / len(g) >= 0.5:
                echo += 1
                continue
            if not q:
                continue
            m = q & words(plan.get(r["uid"], ""))
            d = q & words(seeds.get(r.get("source_seed"), "")) if r.get("source_seed") else set()
            ms.append(len(m) / len(q))
            use.append(len(m) >= 2)
            ss.append(len(d) / len(q))
            nw.append(len(q))
        k = max(1, len(ms))
        print(f"| {name} | {len(rows)} | {echo / len(rows):.2f} | {sum(ms) / k:.3f} | {sum(use) / k:.2f} | {sum(ss) / k:.3f} | "
              f"{sorted(nw)[len(nw) // 2] if nw else '-'} |")
    # three examples per set, with the passage
    for name in names:
        rows = [r for r in read(OUT / f"{name}.jsonl") if r.get("question")][:3]
        plan = plans[(rows[0].get("params") or {}).get("mplan", 0)] if rows else {}
        print(f"\n### {name}")
        for r in rows:
            print(f"- passage: {plan.get(r['uid'], '')[:160]}...\n  problem: {r['question'][:300]}")


main()
