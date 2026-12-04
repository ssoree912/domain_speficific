"""Compare the skeleton diversity and yield of two arms of the AR-vs-dLLM pilot (docs/DLLM_SKELETON.md 6).

  python scripts/probes/compare_arms.py --arm ar=data/synth/skel_pilot_ar/gsm8k/n32:gemma4 \
                                        --arm dllm=data/synth/skel_pilot_dllm/gsm8k/n32:dgemma

For each arm: all kept skeletons ("kept") and the usable rows (verified & label correct, "usable").
Structure = the program with variable names abstracted (operation tree shape); op sequence = the
operators line by line. Prints one markdown table (rows = metrics, columns = arm/subset)."""
import argparse, collections, itertools, json, math, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
same = lambda a, b: a is not None and b is not None and abs(a - b) <= 1e-4 * max(1, abs(b))
NUM = r"-?\d[\d,]*(?:\.\d+)?"


def final_answer(text):
    m = re.findall(r"answer is[:\s]*\**\s*\$?\s*(" + NUM + ")", text or "", re.I)
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def structure(prog):
    """Variable names abstracted by role: given -> g, earlier results -> r (order kept)."""
    return tuple(re.sub(r"\b[A-Za-z_]\w*\b", "x", l.split("=", 1)[1]).replace(" ", "") for l in prog if "=" in l)


def ops(prog):
    return tuple("".join(re.findall(r"[+\-*/]", l.split("=", 1)[1])) for l in prog if "=" in l)


def steps(prog):
    return sum(bool(re.search(r"[+\-*/]", l.split("=", 1)[1])) for l in prog if "=" in l)


def entropy(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values()) if n else 0.0


def words(t):
    return set(re.findall(r"[a-z]{4,}", t.lower()))


def mean_pair_jaccard(texts):
    ws = [words(t) for t in texts]
    pairs = [(a, b) for a, b in itertools.combinations(ws, 2) if a or b]
    return sum(len(a & b) / len(a | b) for a, b in pairs) / max(1, len(pairs))


def distinct3(texts):
    grams = [g for t in texts for g in (lambda w: list(zip(w, w[1:], w[2:])))(re.findall(r"\w+", t.lower()))]
    return len(set(grams)) / max(1, len(grams))


def metrics(rows, questions=None):
    progs = [r["skeleton"]["program"] for r in rows]
    n = len(rows)
    st = collections.Counter(min(6, max(2, steps(p))) for p in progs)
    s_struct = collections.Counter(structure(p) for p in progs)
    s_ops = collections.Counter(ops(p) for p in progs)
    opmix = collections.Counter(o for p in progs for l in ops(p) for o in l)
    tot = sum(opmix.values()) or 1
    m = {"n": n,
         "steps <=2 / 3 / 4 / 5 / >=6": " / ".join(str(st.get(b, 0)) for b in range(2, 7)),
         "steps >= 4 (share)": sum(v for b, v in st.items() if b >= 4) / max(1, n),
         "distinct structures / n": len(s_struct) / max(1, n),
         "structure entropy (bits)": entropy(s_struct),
         "distinct op sequences / n": len(s_ops) / max(1, n),
         "op mix + - * /": " / ".join(f"{opmix.get(o, 0) / tot:.2f}" for o in "+-*/"),
         "given quantities (mean)": sum(len(r["skeleton"]["given"]) for r in rows) / max(1, n),
         "setting 3-gram distinct": distinct3([r["skeleton"]["setting"] for r in rows]),
         "setting pairwise word Jaccard (lower = more varied)": mean_pair_jaccard([r["skeleton"]["setting"] for r in rows]),
         "question first-2-words distinct / n": len({" ".join(r["skeleton"]["question"].lower().split()[:2]) for r in rows}) / max(1, n),
         "integer answers (share)": sum(float(r["answer"]).is_integer() for r in rows) / max(1, n)}
    if questions is not None:
        m["written question 3-gram distinct"] = distinct3(questions)
        m["written question words (median)"] = sorted(len(q.split()) for q in questions)[len(questions) // 2] if questions else 0
    return m


def load(spec):
    name, rest = spec.split("=", 1)
    d, gen = rest.rsplit(":", 1)
    d = ROOT / d
    rd = lambda f: [json.loads(l) for l in open(d / f)] if (d / f).exists() else []
    sk = rd("skeleton.jsonl")
    stats = json.load(open(d / "skeleton_stats.json")) if (d / "skeleton_stats.json").exists() else {}
    ann = {r["uid"]: r for r in rd(f"annotate_{gen}.jsonl")}
    ver = {r["uid"]: r["solve_answer"] for r in rd(f"verify_{gen}.jsonl")}
    usable = [r for r in sk if r["uid"] in ann and same(ver.get(r["uid"]), r["answer"])
              and same(final_answer(ann[r["uid"]]["output"]), r["answer"])]
    return name, d, sk, usable, ann, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=dir:gen")
    args = ap.parse_args()
    arms = [load(s) for s in args.arm]
    cols, res = [], {}
    for name, d, sk, usable, ann, stats in arms:
        for sub, rows in (("kept", sk), ("usable", usable)):
            col = f"{name} {sub}"
            cols.append(col)
            qs = [ann[r["uid"]]["instruction"] for r in rows if r["uid"] in ann]
            res[col] = metrics(rows, qs if qs else None)
        cand = stats.get("candidates")
        print(f"{name}: candidates {cand}, kept {len(sk)}, usable {len(usable)}"
              + (f" ({len(usable) / cand:.0%} of candidates)" if cand else ""))
    keys = list(dict.fromkeys(k for c in cols for k in res[c]))
    print("\n| metric | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for k in keys:
        cell = lambda v: "–" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
        print(f"| {k} | " + " | ".join(cell(res[c].get(k)) for c in cols) + " |")
    if len(arms) == 2:  # paired: the same plan rows kept by both arms
        a, b = ({r["uid"]: r for r in x[2]} for x in arms)
        both = sorted(set(a) & set(b))
        if both:
            ss = sum(structure(a[u]["skeleton"]["program"]) == structure(b[u]["skeleton"]["program"]) for u in both)
            print(f"\nsame plan row kept by both arms: {len(both)}; same structure in both: {ss}")
        sa = collections.Counter(structure(r["skeleton"]["program"]) for r in arms[0][2])
        sb = collections.Counter(structure(r["skeleton"]["program"]) for r in arms[1][2])
        print(f"structures only in {arms[0][0]}: {len(set(sa) - set(sb))}, only in {arms[1][0]}: {len(set(sb) - set(sa))}, "
              f"shared: {len(set(sa) & set(sb))}")
        # equal-n: distinct / entropy grow with n, so subsample each arm to the smaller n (200 draws, mean)
        import random
        rng = random.Random(0)
        for sub_i, sub in ((2, "kept"), (3, "usable")):
            A, B = arms[0][sub_i], arms[1][sub_i]
            m = min(len(A), len(B))
            if m < 5:
                continue
            def avg(rows):
                out = collections.defaultdict(float)
                for _ in range(200):
                    s = rng.sample(rows, m)
                    st = collections.Counter(structure(r["skeleton"]["program"]) for r in s)
                    out["distinct structures"] += len(st) / 200
                    out["structure entropy"] += entropy(st) / 200
                    out["steps>=4"] += sum(steps(r["skeleton"]["program"]) >= 4 for r in s) / m / 200
                    out["question first-2 distinct"] += len({" ".join(r["skeleton"]["question"].lower().split()[:2]) for r in s}) / 200
                return out
            ra, rb = avg(A), avg(B)
            print(f"\nequal n = {m} ({sub}), mean of 200 subsamples:")
            for k in ra:
                print(f"  {k}: {arms[0][0]} {ra[k]:.2f} | {arms[1][0]} {rb[k]:.2f}")


main()
