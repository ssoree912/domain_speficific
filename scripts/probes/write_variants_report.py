"""Compare write-stage variants on the same skeletons (run_write_variants_dgemma.sh).

  python scripts/probes/write_variants_report.py --dir data/synth/skel_v5dgemma/gsm8k/n32 \
      --names dgemma dgemma_V1 dgemma_V2 dgemma_V3 dgemma_V4 dgemma_V5
Reads write_<name>.jsonl / verify_<name>.jsonl; prints one markdown table, rows = metrics."""
import argparse, collections, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fmt(v):
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


same = lambda a, b: a is not None and abs(a - b) <= 1e-4 * max(1, abs(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    args = ap.parse_args()
    d = ROOT / args.dir
    sk = {json.loads(l)["uid"]: json.loads(l) for l in open(d / "skeleton.jsonl")}
    res = {}
    for name in args.names:
        wr = [json.loads(l) for l in open(d / f"write_{name}.jsonl")]
        vp = d / f"verify_{name}.jsonl"
        ver = {json.loads(l)["uid"]: json.loads(l)["solve_answer"] for l in open(vp)} if vp.exists() else {}
        n = len(wr)
        frac = lambda f: sum(bool(f(r)) for r in wr) / n
        S = lambda r: sk[r["uid"]]["skeleton"]
        q = lambda r: r["question"]
        m = {}
        m["verified (solve = program)"] = frac(lambda r: same(ver.get(r["uid"]), sk[r["uid"]]["answer"])) if ver else None
        m["all given phrases verbatim"] = frac(lambda r: all(g["phrase"].lower() in q(r).lower() for g in S(r)["given"]))
        m["all given numbers present"] = frac(lambda r: all(re.search(rf"(?<![\d.]){re.escape(fmt(float(g['value'])))}(?![\d.])",
                                                                    q(r).replace(",", "")) for g in S(r)["given"]))
        m["ends with skeleton question"] = frac(lambda r: q(r).strip().lower().endswith(S(r)["question"].strip().lower()))
        m["answer leaked"] = frac(lambda r: re.search(rf"(?<![\d.]){re.escape(fmt(sk[r['uid']]['answer']))}(?![\d.])",
                                                       q(r).replace(",", "")))
        m["symbol/equation leak"] = frac(lambda r: re.search(r"=|\b[a-e]\s*[×÷*/+-]\s*[a-e]\b", q(r)))
        m["2-4 sentences"] = frac(lambda r: 2 <= len(re.findall(r"[.?!](?:\s|$)", q(r))) <= 4)
        grams = [t for r in wr for t in (lambda w: [tuple(w[i:i + 3]) for i in range(len(w) - 2)])(re.findall(r"\w+", q(r).lower()))]
        m["distinct 3-gram"] = len(set(grams)) / max(1, len(grams))
        starts = collections.Counter(" ".join(q(r).lower().split()[:3]) for r in wr)
        m["most common first 3 words (count)"] = starts.most_common(1)[0][1]
        m["words (median)"] = sorted(len(q(r).split()) for r in wr)[n // 2]
        res[name] = m
    print("| metric | " + " | ".join(args.names) + " |\n|---|" + "---|" * len(args.names))
    for k in res[args.names[0]]:
        cell = lambda v: "–" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
        print(f"| {k} | " + " | ".join(cell(res[nm][k]) for nm in args.names) + " |")


main()
