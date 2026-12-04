"""What actually carries over from the general example d_g into PANGEA's Synth-Guide Block τ and the final problem?
(docs/DLLM_SKELETON.md 10.9)

PANGEA's GSM8K profile η (pipeline/prompts/gsm8k_writer.txt) names the useful elements: a scenario, 3-5 numbers
("prefer numbers in General Question, invent realistic values if needed"), symbols, 4-5 equations, a target, a plan.
For each row of a pangea_gen.py run (writer.jsonl + projection.jsonl) this measures:
  d_g has numbers       the general example contains any number at all (what there is to take)
  τ numbers from d_g    share of τ's Symbols values that appear in d_g (taken vs invented)
  τ all invented        τ uses no number of d_g
  scenario overlap      share of τ Scenario content words found in d_g (is the setting taken from d_g?)
  problem from d_g      share of the final problem's numbers that appear in d_g
  d_g kind              crude type of the general example (multiple choice / translation / instruction / other)

  python3 scripts/probes/transfer_audit.py data/synth/g1/gsm8k/n1000 [more dirs]"""
import collections, json, re, sys
from pathlib import Path

NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:/\d+)?")
STOP = set("""the a an of to in on for and or with at by from is are was were be this that it its as into per each one
some any all every about over after before more less than then they their there them he she his her you your we our""".split())


def nums(t):
    return {n.replace(",", "") for n in NUM.findall(t or "")}


def words(t):
    return {w for w in re.findall(r"[a-z]{3,}", (t or "").lower()) if w not in STOP}


def field(tau, name):
    m = re.search(rf"-\s*{name}\s*-\s*(.*?)(?:\n\s*-\s*[A-Z][a-z]+\s*-|\Z)", tau or "", re.S)
    return m.group(1) if m else ""


def kind(g):
    gl = g.lower()
    if re.search(r"options?:|\(a\)|choose|choices", gl):
        return "multiple choice"
    if re.search(r"translat|in (french|german|spanish|hindi|arabic|japanese|chinese)", gl):
        return "translation"
    if re.search(r"^\s*(q:|question:)?\s*(given|write|generate|classify|rewrite|in this task|you are given|identify)", gl) or "in this task" in gl:
        return "task instruction"
    return "other"


for d in map(Path, sys.argv[1:]):
    W = {json.loads(l)["uid"]: json.loads(l) for l in open(d / "writer.jsonl")} if (d / "writer.jsonl").exists() else {}
    P = {json.loads(l)["uid"]: json.loads(l) for l in open(d / "projection.jsonl")}
    rows = [P[u] | {"writer": W.get(u, P[u]).get("writer", P[u].get("writer"))} for u in P]
    st = collections.defaultdict(list)
    kinds = collections.Counter()
    for r in rows:
        g, tau, q = r["general"], r.get("writer") or "", r.get("projection") or ""
        ng = nums(g)
        sym = nums(field(tau, "Symbols")) or nums(tau)
        st["d_g has numbers"].append(bool(ng))
        if sym:
            st["τ numbers from d_g"].append(len(sym & ng) / len(sym))
            st["τ all invented"].append(not (sym & ng))
        sw = words(field(tau, "Scenario"))
        if sw:
            st["scenario overlap"].append(len(sw & words(g)) / len(sw))
        nq = nums(q)
        if nq:
            st["problem from d_g"].append(len(nq & ng) / len(nq))
        kinds[kind(g)] += 1
    print(f"\n== {d} ({len(rows)} rows)")
    for k, v in st.items():
        print(f"  {k:22s} {sum(v) / len(v):.3f}  (n={len(v)})")
    print("  d_g kind:", ", ".join(f"{k} {v / len(rows):.0%}" for k, v in kinds.most_common()))
