"""The solution-first canvas (sol=1, llada_diversity_methods.py) with the chain defects of the probe fixed (2026-12-25,
docs/LLADA_ONLY_PLAN.md "풀이 먼저 캔버스", for the "(2) + passage 2k + H 1k" 3k the user approved). Same CLI as
llada_diversity_methods.py; it runs that file with these functions replaced, so the probe arms that still import it
are unchanged:
  seed_chains   a calculation the GSM8K solution writes without the calculator annotation is read from the text
                ("$14 + $42 = $56", "32 peanut clusters / 50 chocolates *100% = 64%", "30(.20)=6"; it must evaluate to
                the number after "="); an annotation that only restates a number ("<<24=24>>", "Zrinka = <<6=6>>6") is
                not a calculation (979: "24 = 24" was the whole last step, so every sibling answered 24); the text
                before it is read instead ("40-16 = <<24=24>>"). A chain that does not end at the seed's answer gets
                its last step from the results nothing uses yet (4362: 30 and 49 -> "30 + 49 = 79"; the solution only
                says "79 in total"), or keeps only the steps the last result needs (no dangling result for the problem
                to add up).
  chain_prog    numbers the question writes as words are inputs too ("two pails", "eight random letters": 10 seeds
                had no input, so all their siblings shared one chain); a chain number p/100 for "p%" or "p percent" in
                the question is a percent input ("40 * .75").
  _new_value    finer steps (20 -> any whole number 10..32 rather than 10 or 30; 300 -> multiples of 10, so
                300 / 3 * 2 / 2 / 2 stays whole): two of the probe's 10 seeds had 2 distinct chains among ~31 siblings.
  perturb_chain percent inputs get a new percent (multiples of 5 below 100).
The chain's answer is still only measured (chain match), never used to filter. Seed audit:
  /root/.venvs/embed/bin/python scripts/probes/sol_chain_fix.py --audit"""
import random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "scripts" / "probes" / "llada_diversity_methods.py"
_ANN = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
_CTOK = re.compile(r"\d+(?:\.\d+)?|\.\d+|[-+*/()]")
_UNITS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
          "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_WNUM = re.compile(r"\b(?:(" + "|".join(_TENS) + r")(?:[- ](" + "|".join(_UNITS[:9]) + r"))?|(" + "|".join(_UNITS)
                   + r")|(hundred|dozen))\b")
# a line's tokens for reading a calculation without an annotation
_TT = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?|\$?\.\d+%?|[-+*/×÷()=]|[A-Za-z]+|\S")


def _f(s):
    return float(s.replace(",", "").replace("$", "").rstrip("%"))


def _num_tok(t):
    return bool(re.fullmatch(r"\$?\d[\d,]*(?:\.\d+)?%?|\$?\.\d+%?", t))


def _close(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def _ev(toks):
    try:
        return float(eval("".join(toks), {"__builtins__": {}}))
    except Exception:
        return None


def _calc_before(toks):
    """The calculation that ends just before "=" in a line's tokens (read right to left): numbers, operators,
    parentheses, "x" between numbers, a number directly before "(" (multiplied), up to three unit words between a
    number and an operator. Tokens in _CTOK form ("$42" -> "42", "10%" -> "10", "×" -> "*"), or None."""
    out, i, words = [], len(toks) - 1, 0
    while i >= 0:
        t = toks[i]
        if _num_tok(t):
            if out and out[0] == "(":
                out.insert(0, "*")
            out.insert(0, fmt_num(_f(t)) if "," in t else t.replace("$", "").rstrip("%"))
            words = 0
        elif t in "+-*/×÷" and len(t) == 1:
            if not out or out[0] in "+-*/":
                break
            out.insert(0, {"×": "*", "÷": "/"}.get(t, t))
        elif t == "x" and out and (_num_tok(out[0]) or out[0] == "(") and i > 0 and (_num_tok(toks[i - 1]) or toks[i - 1] == ")"):
            out.insert(0, "*")
        elif t in "()":
            out.insert(0, t)
        elif t.isalpha() and out and out[0] in "+-*/" and words < 3 and i > 0 and (toks[i - 1].isalpha() or _num_tok(toks[i - 1])):
            words += 1  # a unit word between a number and the operator after it ("32 peanut clusters / 50")
        else:
            break
        i -= 1
    while out and not (_num_tok(out[0]) or out[0] == "("):  # it starts with a number
        out.pop(0)
    while out and out.count("(") != out.count(")"):  # an opening parenthesis of the sentence, not of the calculation
        if out[0] == "(":
            out.pop(0)
        else:
            return None
    s = re.sub(r"\((\d+(?:\.\d+)?|\.\d+)\)", r"\1", "".join(out))  # "30*(.20)" -> "30*.20"
    toks2 = _CTOK.findall(s)
    if "".join(toks2) != s or sum(t[0].isdigit() or t[0] == "." for t in toks2) < 2:
        return None
    return toks2


def _text_calcs(line):
    """Calculations a line writes without annotations: "<expression> = <number>", the expression evaluating to it."""
    line = re.sub(r"(?<=[\w%$])\s*/\s*[A-Za-z]+\b", "", line)  # "10%/inch", "nougats/caramel": per-unit, not division
    toks = _TT.findall(line)
    out = []
    for i, t in enumerate(toks):
        if t != "=" or i + 1 >= len(toks) or not _num_tok(toks[i + 1]):
            continue
        e = _calc_before(toks[:i])
        if e is None:
            continue
        r, v = _f(toks[i + 1]), _ev(e)
        if v is not None and _close(v, r):
            out.append((e, r))
    return out


def _refs(steps):
    """For each step, the earlier steps it uses (a number equal to an earlier result: the latest such, as chain_prog)."""
    res, used = [], []
    for toks, r in steps:
        u = set()
        for t in toks:
            if t[0].isdigit() or t[0] == ".":
                j = next((j for j in range(len(res) - 1, -1, -1) if abs(res[j] - float(t)) < 1e-9), None)
                if j is not None:
                    u.add(j)
        used.append(u)
        res.append(r)
    return used


def _finish(steps, gold):
    """End the chain at the seed's answer: as it is, or with a last step from the results no later step uses (their
    sum, or for two of them a difference, product or quotient), or else keep only the steps the last result needs."""
    if not steps:
        return steps
    if _close(steps[-1][1], gold):
        return steps
    used = _refs(steps)
    free = [j for j in range(len(steps)) if not any(j in u for u in used[j + 1:])]
    vals = [steps[j][1] for j in free]
    if len(free) >= 2 and _close(sum(vals), gold):
        e = []
        for v in vals:
            e += ([] if not e else ["+"]) + [fmt_num(v)]
        return steps + [(e, gold)]
    if len(free) == 2:
        a, b = vals
        for x, op, y in ((a, "-", b), (b, "-", a), (a, "*", b), (a, "/", b), (b, "/", a)):
            v = _ev([fmt_num(x), op, fmt_num(y)])
            if v is not None and _close(v, gold):
                return steps + [([fmt_num(x), op, fmt_num(y)], gold)]
    keep, todo = set(), [len(steps) - 1]
    while todo:
        j = todo.pop()
        if j not in keep:
            keep.add(j)
            todo += list(used[j])
    return [s for j, s in enumerate(steps) if j in keep]


def seed_chains(seeds):
    """{seed id: [(expression tokens, result), ...]}: each seed's GSM8K solution read line by line. A line with a
    calculator annotation (<<expr=result>>, expr not a bare number) gives its annotations; a line without one gives
    the calculations it writes in the text. Then _finish. A seed with no calculation is left out (the answer line
    only, as before)."""
    import pandas as pd
    df = pd.read_parquet(GSM8K_TRAIN)
    out = {}
    for s in seeds:
        row = df.iloc[int(s["id"].split("-")[1])]
        assert row["question"] == s["question"], s["id"]
        steps = []
        for line in row["answer"].split("\n"):
            if line.startswith("####"):
                break
            real = []
            for expr, res in _ANN.findall(line):
                toks = _CTOK.findall(expr)
                try:
                    r, v = float(res.replace(",", "")), eval("".join(toks), {"__builtins__": {}})
                except Exception:
                    continue
                if "".join(toks) != expr.replace(" ", "") or not _close(v, r):
                    continue
                if sum(t[0].isdigit() or t[0] == "." for t in toks) >= 2:
                    real.append((toks, r))
            steps += real or _text_calcs(_ANN.sub("", line))
        steps = _finish(steps, _f(str(s["gold"])))
        if steps:
            out[s["id"]] = steps
    return out


def question_numbers(question):
    """The numbers a question states (digits or words) and its percents as fractions ("75%" -> 0.75)."""
    nums = {float(m.replace(",", "")) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", question)}
    for m in _WNUM.finditer(question.lower()):
        tens, unit, alone, big = m.groups()
        nums.add(float((_TENS.index(tens) + 2) * 10 + (_UNITS.index(unit) + 1 if unit else 0) if tens else
                       _UNITS.index(alone) + 1 if alone else {"hundred": 100, "dozen": 12}[big]))
    pcts = {round(float(p) / 100, 9) for p in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", question)}
    return nums, pcts


def chain_prog(steps, question):
    """Each number of the chain classified: ("ref", j) the result of step j; ("in", v) the question states it (digits
    or words); ("pct", v) it is p/100 for a percent p the question states; ("const", v) any other; ("op", t)."""
    qnums, pcts = question_numbers(question)
    prog, res0 = [], []
    for toks, r in steps:
        p = []
        for t in toks:
            if not (t[0].isdigit() or t[0] == "."):
                p.append(("op", t))
                continue
            v = float(t)
            j = next((j for j in range(len(res0) - 1, -1, -1) if abs(res0[j] - v) < 1e-9), None)
            p.append(("ref", j) if j is not None else ("in", v) if v in qnums else
                     ("pct", v) if round(v, 9) in pcts else ("const", v))
        prog.append(p)
        res0.append(r)
    return prog, res0


def _new_value(v, rng):
    """A new input of similar size (0.5 to 1.6 times): 2..12 -> 2..12; 13..99 -> any whole number; from 100 on a
    grid of at most a tenth of it (200 -> a multiple of 10, 1000 -> of 100); decimals as before."""
    if abs(v - round(v)) > 1e-9:
        q = 0.05 if abs(v * 100 - round(v * 100)) < 1e-9 and round(v * 100) % 5 == 0 else 0.01
        return max(q, round(round(v * rng.uniform(0.5, 1.6) / q) * q, 2))
    v = int(round(v))
    if v <= 1:
        return v
    if v <= 12:
        return rng.randint(2, 12)
    if v < 100:
        return max(2, int(round(v * rng.uniform(0.5, 1.6))))
    g = max([c for c in (10, 100, 1000, 10000, 100000) if v % c == 0 and 10 * c <= v] or [5 if v % 5 == 0 else 1])
    return max(g, int(round(v * rng.uniform(0.5, 1.6) / g)) * g)


def _coarse_value(v, rng):
    """llada_diversity_methods._new_value (the probe's): a grid of the largest power of ten below the number (200 -> a
    multiple of 100), whole divisions more often."""
    if abs(v - round(v)) > 1e-9 or v <= 12:
        return _new_value(v, rng)
    v = int(round(v))
    g = max([c for c in (10, 100, 1000, 10000, 100000) if v % c == 0 and c < v] or [5 if v % 5 == 0 else 1])
    return max(g, int(round(v * rng.uniform(0.5, 1.6) / g)) * g)


def _new_pct(v, rng):
    """A new percent for 0.75: a multiple of 5 (1 if it was not one) of similar size, below 100 if it was."""
    p = v * 100
    q = 5 if abs(p / 5 - round(p / 5)) < 1e-9 else 1
    p2 = max(q, int(round(p * rng.uniform(0.5, 1.6) / q)) * q)
    return min(p2, 95 if p < 100 else p2) / 100


def perturb_chain(steps, question, rng, tries=1000):
    """As llada_diversity_methods.perturb_chain, with percent inputs (_new_pct): tries with _new_value, then (a chain
    of many divisions that must stay whole, 3921: 200 / 50, 180 / 60, 16 / 4) tries with the probe's coarser grid."""
    prog, res0 = chain_prog(steps, question)
    kind = {v: k for p in prog for k, v in p if k in ("in", "pct")}
    inputs = sorted(kind)
    if not inputs:
        return None
    for t_ in range(2 * tries):
        nv = _new_value if t_ < tries else _coarse_value
        new = {v: _new_pct(v, rng) if kind[v] == "pct" else nv(v, rng) for v in inputs}
        if all(abs(new[v] - v) < 1e-9 for v in inputs):
            continue
        res, lines = [], []
        for p, r0 in zip(prog, res0):
            nums = [t if k == "op" else (new[t] if k in ("in", "pct") else res[t] if k == "ref" else t) for k, t in p]
            try:
                val = eval("".join(t if k == "op" else repr(float(n)) for (k, t), n in zip(p, nums)), {"__builtins__": {}})
            except ZeroDivisionError:
                break
            whole0 = abs(r0 - round(r0)) < 1e-9
            if not (0 < val < 1e7) or (whole0 and abs(val - round(val)) > 1e-6):
                break
            val = round(val) if whole0 else val
            res.append(val)
            lines.append((nums, [k for k, _ in p], val))
        else:
            return lines
    return None


FIXED = ("seed_chains", "question_numbers", "chain_prog", "_new_value", "_coarse_value", "_new_pct", "perturb_chain")


def load():
    """llada_diversity_methods.py without its main() call, these functions in place of its own."""
    src = BASE.read_text()
    assert src.endswith("\nmain()\n"), "llada_diversity_methods.py must end with main()"
    ns = {"__file__": str(BASE), "__name__": "llada_diversity_methods"}
    exec(src[: -len("main()\n")], ns)
    globals()["fmt_num"] = ns["fmt_num"]  # one number format for the chain text and the steps read here
    for k in FIXED:
        ns[k] = globals()[k]
    ns["__doc__"] = (ns.get("__doc__") or "") + "\n[sol_chain_fix.py: " + ", ".join(FIXED) + " replaced]"
    return ns


def audit(n=3200):
    """Per seed, over prompts 0..n-1 (sol=1 solp=1): does the chain end at the seed's answer, how many siblings got
    new numbers, how many distinct chains."""
    import collections
    ns = load()
    rows, convs, clean, seeds = ns["prompts"](n)
    if n > len(rows):
        rows, convs = ns["more_prompts"](rows, convs, seeds, n)
    chains = ns["seed_chains"](seeds)
    by = collections.defaultdict(list)
    for r in rows[:n]:
        by[ns["source_seed"](r, seeds)["id"]].append(r["uid"])
    tot = collections.Counter()
    for s in seeds:
        uids, steps = by.get(s["id"], []), chains.get(s["id"])
        tot["uids"] += len(uids)
        if not steps:
            tot["uids without a chain"] += len(uids)
            print(s["id"], len(uids), "no chain")
            continue
        infos = [ns["sol_chain"](u, s, chains, 1, 1) for u in uids]
        pert, dist = sum(i["perturbed"] for i in infos), len({i["text"] for i in infos})
        ends = _close(steps[-1][1], _f(str(s["gold"])))
        tot["perturbed"] += pert
        tot["distinct"] += dist
        tot["seeds ending at the answer"] += ends
        flags = ([] if ends else [f"ends at {fmt_num(steps[-1][1])}, answer {s['gold']}"]) + \
                ([f"perturbed {pert}/{len(uids)}"] if pert < len(uids) else []) + \
                ([f"distinct {dist}/{len(uids)}"] if dist < len(uids) // 2 else [])
        if flags:
            print(s["id"], len(uids), "; ".join(flags))
    print(dict(tot))


fmt_num = None  # the base file's (load)
GSM8K_TRAIN = ROOT / "data" / "train" / "gsm8k" / "train.parquet"

if __name__ == "__main__":
    if sys.argv[1:] == ["--audit"]:
        audit()
    else:
        load()["main"]()
