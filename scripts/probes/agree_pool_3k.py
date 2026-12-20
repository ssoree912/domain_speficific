"""Is ill-posedness of the synthetic problems the cause of the 3k gap? (2026-12-20, docs/LLADA_ONLY_PLAN.md "라벨과 문제
나누기": with the same LLaDA labels, synthetic problems are -4.70 below real ones at 3k. User: checker = LLaDA; a filter is
not wanted as a generation method, so this is a diagnosis at student level, not a new arm.)

Pool = every synthetic problem already generated and labeled (LLaDA, 256 / 128, T 0), with a label answer:
  B: lladab2, lladab2x, lladab2x3 .. lladab2x6 (6 x 1,100)       H (M2p95h): lladam2p95h, lladam2p95hx2 .. x5 (5 x 1,100)
  exact duplicate questions dropped; each group shuffled once (random.Random(0)).
solve: in that order, each problem is solved once more by the LLaDA labeler at T 0.7 (as problem_diagnosis.py; its
  solves are reused), in batches of 64, until 2,000 B and 1,000 H problems agree with their T-0 label.
build: two 3k training sets of the mix's make-up (B 2k + H 1k), rows = the T-0 label each chunk already trains on:
  agree3k: the first 2,000 B and 1,000 H problems in the order whose two answers agree
  rand3k:  the first 2,000 B and 1,000 H problems in the order, agreement not looked at (the control: drawing from six B
           chunks instead of two is more diverse by itself)
  ~/.conda/envs/future-dllm/bin/python scripts/probes/agree_pool_3k.py solve      (resumable)
  ~/.conda/envs/future-dllm/bin/python scripts/probes/agree_pool_3k.py build
Output: data/synth/agree_pool/{solves.jsonl, agree3k.jsonl, rand3k.jsonl}"""
import json, random, re, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/synth/agree_pool"
SOLVES = D / "solves.jsonl"
DIAG = ROOT / "data/synth/probe_methods/problem_diag/solves.jsonl"
DIAG_TAG = {"B1": "lladab2", "B2": "lladab2x", "H1": "lladam2p95h"}
GROUPS = {"B": (["lladab2", "lladab2x"] + [f"lladab2x{k}" for k in range(3, 7)], 2000),
          "H": (["lladam2p95h"] + [f"lladam2p95hx{k}" for k in range(2, 6)], 1000)}
TEMP2 = 0.7
read = lambda p: [json.loads(l) for l in open(p)]


def num(s):
    if s is None:
        return None
    m = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m[-1]) if m else None


def same(a, b):
    a, b = num(a), num(b)
    return a is not None and b is not None and abs(a - b) < 1e-6


def pool():
    """{group: [row]} in the fixed shuffled order; row key = '<tag>:<uid>'."""
    seen, out = set(), {}
    for g, (tags, _) in GROUPS.items():
        rows = []
        for tag in tags:
            for r in read(ROOT / f"data/synth/aug_naive_{tag}/gsm8k/n1000/annotate.jsonl"):
                q = r["instruction"].strip().lower()
                if r["label_answer"] is None or q in seen:
                    continue
                seen.add(q)
                rows.append({"key": f"{tag}:{r['uid']}", "group": g, "instruction": r["instruction"],
                             "output": r["output"], "answer_t0": r["label_answer"]})
        random.Random(0).shuffle(rows)
        out[g] = rows
    return out


def solved():
    s = {}
    if DIAG.exists():
        for r in read(DIAG):
            if r["set"] in DIAG_TAG:
                s[f"{DIAG_TAG[r['set']]}:{r['uid']}"] = r["answer_t2"]
    if SOLVES.exists():
        for r in read(SOLVES):
            s[r["key"]] = r["answer_t2"]
    return s


def solve():
    P, S = pool(), solved()
    lab = template = prefix = fa = None
    D.mkdir(parents=True, exist_ok=True)
    for g, (_, want) in GROUPS.items():
        rows, i = P[g], 0
        while sum(same(r["answer_t0"], S[r["key"]]) for r in rows[:i] if r["key"] in S) < want:
            if i >= len(rows):
                print(f"[agree] {g}: pool exhausted", flush=True)
                break
            part = rows[i:i + 64]
            todo = [r for r in part if r["key"] not in S]
            if todo:
                if lab is None:
                    sys.path.insert(0, str(ROOT / "scripts"))
                    bg = {"__file__": str(ROOT / "scripts/baselines_gen.py")}
                    exec((ROOT / "scripts/baselines_gen.py").read_text().split("\ndef main()")[0], bg)
                    from pangea_gen import PREFIX
                    template = (ROOT / "pipeline/prompts/gsm8k_annotation.txt").read_text()
                    prefix, fa = PREFIX["annotation"]["gsm8k"], bg["final_answer_loose"]
                    lab = bg["LLaDALabeler"](16, gen_length=256, steps=128, temperature=TEMP2)
                outs = lab.chat([[{"role": "user", "content": template.format(question=r["instruction"])}] for r in todo],
                                assistant_prefix=prefix)
                with open(SOLVES, "a") as fh:
                    for r, o in zip(todo, outs):
                        S[r["key"]] = fa(o)
                        fh.write(json.dumps({"key": r["key"], "group": g, "answer_t0": r["answer_t0"], "answer_t2": S[r["key"]],
                                             "label_t2": o}, ensure_ascii=False) + "\n")
            i += len(part)
            n = sum(1 for r in rows[:i] if r["key"] in S)
            a = sum(same(r["answer_t0"], S[r["key"]]) for r in rows[:i] if r["key"] in S)
            print(f"[agree] {g}: {i} in order, {a} agree ({a / max(1, n):.3f}), want {want}", flush=True)


def build():
    P, S = pool(), solved()
    sets = {"agree3k": [], "rand3k": []}
    for g, (_, want) in GROUPS.items():
        rows = P[g]
        sets["rand3k"] += rows[:want]
        ok = [r for r in rows if r["key"] in S and same(r["answer_t0"], S[r["key"]])]
        assert len(ok) >= want, f"{g}: {len(ok)} agreeing problems, {want} needed (run solve)"
        sets["agree3k"] += ok[:want]
        end = rows.index(ok[want - 1]) + 1
        n = sum(1 for r in rows[:end] if r["key"] in S)
        print(f"{g}: the first {end} in order hold {want} agreeing problems; agreement {want / n:.3f} of {n} solved")
    for name, rows in sets.items():
        with open(D / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps({"uid": r["key"], "instruction": r["instruction"], "output": r["output"]}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows, label words median {st.median(len(r['output'].split()) for r in rows)}, "
              f"label lines median {st.median(len(r['output'].splitlines()) for r in rows)}, "
              f"question words median {st.median(len(r['instruction'].split()) for r in rows)} -> {D / (name + '.jsonl')}")
    a, b = {r["key"] for r in sets["agree3k"]}, {r["key"] for r in sets["rand3k"]}
    print(f"overlap agree3k / rand3k: {len(a & b)} rows")


{"solve": solve, "build": build}[sys.argv[1]]()
