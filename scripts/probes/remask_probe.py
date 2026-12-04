"""Field-level remask on skeletons with DiffusionGemma (docs/DLLM_SKELETON.md 4.2).

A skeleton is laid out as compact JSON on one 256-token canvas. Every field is fixed (forced via
dgemma_chat.AnchorProcessor) except the ones being rewritten, whose span keeps the original field's
token length times a factor (the canvas has fixed positions). Each candidate then goes through
the skeleton pipeline's own checks: check() and the consistency solve (plain rendering solved,
answer == program answer).

  repair    round-0 rejects of a skeleton run: rewrite only the failing field(s)
            check() reasons -> the field they name (phrase of a var, the program, the question,
            the setting); inconsistent_skeleton -> (ga) question + all phrases, or (na) the field the
            checker picks after reading the consistency solve's CoT. Baseline: the run's own round-1
            full rewrite. Control: the unchanged rejected skeleton solved again (solver noise).
  variants  kept skeletons: setting and given quantities fixed, program + question rewritten
            (structure variants), --n-var per skeleton

  python scripts/probes/remask_probe.py repair   --dir data/synth/skel_v5dgemma/gsm8k/n32
  python scripts/probes/remask_probe.py variants --dir data/synth/skel_v5dgemma/gsm8k/n32
Output: <dir>/remask_repair.jsonl, <dir>/remask_variants.jsonl (one line per candidate)."""
import argparse, collections, json, random, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

# the skeleton pipeline's checks and prompts, without running its CLI
_src = (ROOT / "scripts" / "skeleton_gen.py").read_text().split("\nap = argparse.ArgumentParser()")[0]
SG = {"__file__": str(ROOT / "scripts" / "skeleton_gen.py"), "__name__": "skeleton_gen_lib"}
exec(compile(_src, "skeleton_gen.py", "exec"), SG)
SG.update(V2=True, V3=True, V4=True, V5=True, LM="dgemma", LENIENT_JSON=True)

FACTORS = (1.0, 0.8, 1.25)
LOCATE = """A math word problem was built from this skeleton (JSON):
{skeleton}

Rendered as text: {plain}

The program's answer is {answer}. A solver read the text and got {got} instead:
---
{cot}
---
Compare the solver's steps with the program. Which ONE part of the skeleton made the text mean something
other than the program? Reply with exactly one of: setting / question / phrase:<var> / program
on the first line, then one short sentence why."""


def esc(s):
    return json.dumps(str(s), ensure_ascii=False)[1:-1]


def layout(sk, free):
    """Compact-JSON segments [(text, field or None)]: None = fixed text, field = rewritable span.
    ``free``: set of field names among setting, question, program, phrase:<var>."""
    seg = [('{"setting": "', None), (esc(sk["setting"]), "setting"), ('", "given": [', None)]
    for i, g in enumerate(sk["given"]):
        seg.append(((", " if i else "") + f'{{"var": "{g["var"]}", "value": {SG["fmt"](float(g["value"]))}, "phrase": "', None))
        seg.append((esc(g["phrase"]), f"phrase:{g['var']}"))
        seg.append(('"}', None))
    seg.append(('], "program": [', None))
    seg.append((", ".join(json.dumps(l, ensure_ascii=False) for l in sk["program"]), "program"))
    seg.append(('], "question": "', None))
    seg.append((esc(sk["question"]), "question"))
    seg.append(('"}', None))
    # merge: fixed fields become fixed text
    out = []
    for text, f in seg:
        kind = f if f in free else None
        if out and out[-1][1] is None and kind is None:
            out[-1] = (out[-1][0] + text, None)
        else:
            out.append((text, kind))
    return out


def canvas_for(llm, sk, free, factor):
    """-> (anchors {offset: text}, total length, [(field, start, end)] free spans) or None if it does not fit."""
    plan, span, field = [], 0, None
    for text, f in layout(sk, free):
        if f is None:
            plan.append((text, span, field))
            span, field = 0, None
        else:
            span, field = max(2, round(len(llm.tok(text, add_special_tokens=False)["input_ids"]) * factor)), f
    anchors_, off, spans = {}, 0, []
    for text, sp, f in plan:
        if sp:
            spans.append((f, off, off + sp))
        off += sp
        anchors_[off] = text
        off += len(llm.anchor_ids(text))
    return (anchors_, off, spans) if off < llm.canvas_len else None


def rebuild(llm, base, ids, spans):
    """Read each rewritten field back from its canvas positions and assemble the JSON in code, so the
    model never has to land the quotes / commas around a span exactly (it often doubled or dropped them)."""
    sk = json.loads(json.dumps(base))
    for f, a, b in spans:
        t = llm.tok.decode([i for i in ids[a:b] if i not in llm.eos_ids], skip_special_tokens=True).strip()
        if f == "program":
            # program expressions never contain quotes or commas: drop the quotes, split on commas
            lines = [l.strip() for l in t.replace('"', "").strip("[] ").split(",")]
            sk["program"] = [l for l in lines if "=" in l]
        else:
            t = t.strip().strip('",').strip()
            try:
                t = json.loads(f'"{t}"')
            except json.JSONDecodeError:
                pass
            if f.startswith("phrase:"):
                for g in sk["given"]:
                    if g["var"] == f.split(":", 1)[1]:
                        g["phrase"] = t
            else:
                sk[f] = t
    return sk


def plain(sk):
    return f"{sk['setting'].strip()} Given: " + "; ".join(g["phrase"] for g in sk["given"]) + ". " + sk["question"].strip()


def conv_for(plan_row, k):
    lit = " only (no number literals except 1, and 100 for a percent)"
    rule = ("Each program line assigns one new variable by exactly one arithmetic operation (+, -, * or /) on given variables "
            "and earlier variables{lit}, so the program has exactly {k} lines; the last line is answer = <expression>.")
    return [{"role": "user", "content": SG["SKELETON_PROMPT"].format(general=plan_row["general"], seed=plan_row["seed"], k=k,
                                                                    program_rule=rule.format(lit=lit, k=k))}]


def solve(llm, sks):
    outs = llm.chat([[{"role": "user", "content": SG["SOLVE_PROMPT"].format(q=plain(s))}] for s in sks], max_new_tokens=768)
    return outs, [SG["solved_answer"](o) for o in outs]


same = lambda a, b: a is not None and b is not None and abs(a - b) <= 1e-4 * max(1, abs(b))


def evaluate(llm, cands):
    """cands: dicts with conv, k, general, free, base (skeleton). Fills raw, ok, why, answer, consistent."""
    for c in cands:
        c["canvas"] = canvas_for(llm, c["base"], c["free"], c["factor"])
    run = [c for c in cands if c["canvas"]]
    for c in cands:
        if not c["canvas"]:
            c.update(raw=None, ok=False, why="no_fit", answer=None, consistent=False)
    if run:
        outs = llm.chat([c["conv"] for c in run], max_new_tokens=256, anchors=[c["canvas"][0] for c in run])
        ids_all = llm.last_canvas_ids
        passed = []
        for c, o, ids in zip(run, outs, ids_all):
            sk = rebuild(llm, c["base"], ids, c["canvas"][2])
            ok, why, ans = SG["check"](sk, c["k"], c["general"]) if sk else (False, "json", None)
            c.update(raw=o, skeleton=sk, ok=ok, why=why, answer=ans, consistent=False)
            if ok:
                passed.append(c)
        if passed:
            sol, got = solve(llm, [c["skeleton"] for c in passed])
            for c, s, g in zip(passed, sol, got):
                c.update(consistent=same(g, c["answer"]), solve_answer=g)
                if not c["consistent"]:
                    c["why"] = f"inconsistent_skeleton:{g}"
    for c in cands:
        c["kept"] = bool(c["ok"] and c["consistent"])
    return cands


def free_for(reason, sk):
    head, _, det = reason.partition(":")
    if head == "given_phrase":
        return {f"phrase:{det}"}
    if head in ("numeric_literal", "hidden_constant", "given_unused", "too_few_steps", "program_syntax",
                "answer_value", "answer_not_round", "answer_is_given", "error"):
        return {"program"}
    if head in ("question_short", "answer_in_question"):
        return {"question"}
    if head == "ungrounded_setting":
        return {"setting"}
    return None


def well_formed(sk):
    try:
        return (isinstance(sk.get("setting"), str) and isinstance(sk.get("question"), str) and isinstance(sk.get("program"), list)
                and all(isinstance(l, str) for l in sk["program"]) and 2 <= len(sk["given"]) <= 5
                and all(isinstance(g, dict) and {"var", "value", "phrase"} <= set(g) and float(g["value"]) == float(g["value"])
                        for g in sk["given"]))
    except Exception:
        return False


def write(path, rows):
    with open(path, "w") as fh:
        for r in rows:
            r = {k: v for k, v in r.items() if k not in ("conv", "canvas", "base")}
            r["free"] = sorted(r.get("free", []))
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def run_repair(llm, d, plan, with_feedback=False):
    """with_feedback: the prompt is the round-1 repair conversation of the skeleton run (the original prompt,
    the rejected output, and feedback() naming the failure), as in the full rewrite; only the canvas differs."""
    rej = [json.loads(l) for l in open(d / "skeleton_rejects.jsonl")]
    r0 = [r for r in rej if r["round"] == 0]
    fixed_by_full = {r["uid"] for r in r0} - {r["uid"] for r in rej if r["round"] == 1}  # round-1 full rewrite kept
    rows, excluded = [], []
    for r in r0:
        sk = SG["parse_json"](r["raw"])
        if not sk or not well_formed(sk):
            excluded.append(r["uid"])
            continue
        conv = conv_for(plan[r["uid"]], r["k"])
        if with_feedback:
            conv = conv + [{"role": "assistant", "content": r["raw"]},
                           {"role": "user", "content": SG["feedback"](r["reason"], sk, r["k"])}]
        rows.append({**r, "base": sk, "general": plan[r["uid"]]["general"], "conv": conv})
    print(f"repair: {len(r0)} round-0 rejects, {len(rows)} remaskable, excluded (no usable JSON) {len(excluded)}; "
          f"baseline full rewrite kept {len(fixed_by_full)}/{len(r0)}", flush=True)
    inc = [r for r in rows if r["reason"].startswith("inconsistent")]
    # control + CoT: the unchanged skeletons solved again
    cot, got = solve(llm, [r["base"] for r in inc])
    progs = {r["uid"]: SG["check"](r["base"], r["k"], r["general"])[2] for r in inc}
    for r, c, g in zip(inc, cot, got):
        r["cot"], r["resolve_answer"], r["resolve_agrees"] = c, g, same(g, progs[r["uid"]])
    loc = llm.chat([[{"role": "user", "content": LOCATE.format(
        skeleton=json.dumps(r["base"], ensure_ascii=False), plain=plain(r["base"]), answer=SG["fmt"](progs[r["uid"]]),
        got=r["resolve_answer"], cot=r["cot"][:2500])}] for r in inc], max_new_tokens=128)
    for r, o in zip(inc, loc):
        first = o.strip().splitlines()[0].strip().lower() if o.strip() else ""
        m = re.match(r"(setting|question|program|phrase\s*:\s*\w+)", first)
        pick = re.sub(r"\s", "", m.group(1)) if m else "question"
        if pick.startswith("phrase:") and pick.split(":")[1] not in {g["var"] for g in r["base"]["given"]}:
            pick = "question"
        r["locate_raw"], r["locate_pick"] = o[:300], pick
    # candidates: one method per row (check() rows) or two (inconsistent rows); length factors tried in order
    jobs = []
    for r in rows:
        if r["reason"].startswith("inconsistent"):
            methods = {"ga_question+phrases": {"question"} | {f"phrase:{g['var']}" for g in r["base"]["given"]},
                       "na_cot_located": {r["locate_pick"]}}
        else:
            f = free_for(r["reason"], r["base"])
            if f is None:
                continue
            methods = {"located_by_check": f}
        for mname, free in methods.items():
            jobs.append({"uid": r["uid"], "reason": r["reason"], "method": mname, "free": free, "k": r["k"],
                         "general": r["general"], "conv": r["conv"], "base": r["base"], "tries": []})
    pending = jobs
    for factor in FACTORS:
        if not pending:
            break
        cands = [{**{k: j[k] for k in ("uid", "conv", "k", "general", "free", "base")}, "factor": factor} for j in pending]
        evaluate(llm, cands)
        for j, c in zip(pending, cands):
            j["tries"].append({"factor": factor, "kept": c["kept"], "why": c["why"], "raw": c["raw"], "answer": c["answer"]})
            if c["kept"]:
                j["kept_factor"], j["skeleton"], j["answer"] = factor, c["skeleton"], c["answer"]
        pending = [j for j in pending if "kept_factor" not in j]
        print(f"repair factor {factor}: {sum('kept_factor' in j for j in jobs)} kept of {len(jobs)} jobs", flush=True)
    for j in jobs:
        j["kept_first_try"] = bool(j["tries"] and j["tries"][0]["kept"])
        j["kept_any"] = "kept_factor" in j
        j["full_rewrite_kept"] = j["uid"] in fixed_by_full
    info = {r["uid"]: r for r in inc}
    for j in jobs:
        if j["uid"] in info:
            j.update({k: info[j["uid"]][k] for k in ("resolve_answer", "resolve_agrees", "locate_pick", "locate_raw")})
    write(d / ("remask_repair_feedback.jsonl" if with_feedback else "remask_repair.jsonl"), jobs)
    summarize_repair(jobs, r0, fixed_by_full, excluded)


def summarize_repair(jobs, r0, fixed_by_full, excluded):
    by = collections.defaultdict(list)
    for j in jobs:
        by[j["method"]].append(j)
    print("\n| method | rows | kept (1st try, factor 1.0) | kept (any factor) | full rewrite kept, same rows |")
    print("|---|---|---|---|---|")
    for m, js in by.items():
        print(f"| {m} | {len(js)} | {sum(j['kept_first_try'] for j in js)} | {sum(j['kept_any'] for j in js)} | "
              f"{sum(j['full_rewrite_kept'] for j in js)} |")
    inc = [j for j in jobs if j["method"] == "na_cot_located"]
    if inc:
        print(f"control (unchanged inconsistent skeleton re-solved agrees): {sum(j['resolve_agrees'] for j in inc)}/{len(inc)}")
        print("CoT picks:", collections.Counter(j["locate_pick"].split(':')[0] for j in inc))
    # per row: best of the partial methods, over all remaskable rows, vs full rewrite over all 76
    rows = {j["uid"] for j in jobs}
    best1 = {u for u in rows if any(j["kept_first_try"] for j in jobs if j["uid"] == u)}
    best = {u for u in rows if any(j["kept_any"] for j in jobs if j["uid"] == u)}
    print(f"\nall {len(r0)} round-0 rejects: full rewrite kept {len(fixed_by_full)}; partial (any method) kept "
          f"{len(best1)} first try / {len(best)} any factor; excluded {len(excluded)}")


def signature(program):
    """Operation structure with variable names abstracted: ['v2 = g0 * g1', 'answer = v2 / g2'] style."""
    return tuple(re.sub(r"\b[A-Za-z_]\w*\b", "x", l.split("=", 1)[1]).replace(" ", "") for l in program if "=" in l)


def run_variants(llm, d, plan, n_var):
    kept = [json.loads(l) for l in open(d / "skeleton.jsonl")]
    jobs = []
    for r in kept:
        for v in range(n_var):
            jobs.append({"uid": r["uid"], "variant": v, "free": {"program", "question"}, "k": r["k"], "general": r["general"],
                         "conv": conv_for(plan[r["uid"]], r["k"]), "base": r["skeleton"], "orig_answer": r["answer"],
                         "orig_program": r["skeleton"]["program"], "factor": 1.0})
    evaluate(llm, jobs)
    for j in jobs:
        if j["kept"]:
            j["same_program"] = [l.replace(" ", "") for l in j["skeleton"]["program"]] == [l.replace(" ", "") for l in j["orig_program"]]
            j["same_signature"] = signature(j["skeleton"]["program"]) == signature(j["orig_program"])
            j["same_answer"] = same(j["answer"], j["orig_answer"])
            j["steps"] = SG["arith_steps"](j["skeleton"])
    write(d / "remask_variants.jsonl", jobs)
    ok = [j for j in jobs if j["kept"]]
    print(f"\nvariants: {len(jobs)} candidates ({len(kept)} skeletons x {n_var}); kept {len(ok)} ({len(ok) / max(1, len(jobs)):.0%})")
    print("fail reasons:", collections.Counter(j["why"].split(":")[0] for j in jobs if not j["kept"]))
    if ok:
        print(f"kept variants: same program {sum(j['same_program'] for j in ok)}, same operation structure "
              f"{sum(j['same_signature'] for j in ok)}, same answer {sum(j['same_answer'] for j in ok)} of {len(ok)}")
        sigs = collections.Counter(signature(j["skeleton"]["program"]) for j in ok)
        orig = collections.Counter(signature(r["skeleton"]["program"]) for r in kept)
        print(f"distinct operation structures: originals {len(orig)}/{len(kept)}, kept variants {len(sigs)}/{len(ok)}, "
              f"originals + variants {len(orig | sigs)}/{len(kept) + len(ok)}")
        print("steps (kept variants):", dict(sorted(collections.Counter(min(6, max(2, j['steps'])) for j in ok).items())),
              "| originals:", dict(sorted(collections.Counter(min(6, max(2, SG['arith_steps'](r['skeleton']))) for r in kept).items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["repair", "variants"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--plan", default="gsm8k_n1000.jsonl")
    ap.add_argument("--n-var", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--feedback", action="store_true", help="repair: give the failure reason in the prompt, as the full rewrite does")
    args = ap.parse_args()
    d = ROOT / args.dir
    plan = {json.loads(l)["uid"]: json.loads(l) for l in open(ROOT / "data/synth/plan" / args.plan)}
    from dgemma_chat import DGemmaChat
    llm = DGemmaChat(str(ROOT / "model" / "diffusiongemma-26B-A4B-it"), batch_size=args.batch_size)
    t0 = time.time()
    (run_repair(llm, d, plan, args.feedback) if args.mode == "repair" else run_variants(llm, d, plan, args.n_var))
    print(f"[{args.mode}] {time.time() - t0:.0f}s", flush=True)


main()
