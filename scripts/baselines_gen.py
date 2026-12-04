"""Augmentation baselines for GSM8K from the 100 seed problems (docs/DLLM_SKELETON.md), generated and labeled by
the same model as the skeleton method (default DiffusionGemma), as in the PANGEA paper, where every method uses
one generator and that generator also annotates.

  naive  each problem from 3 random seed examples shown in the prompt ("write one new problem like these")
  evol   Evol-Instruct (WizardLM): a random seed evolved 1-3 times in a row; each step is one of the four
         in-depth operations (add a constraint, deepen, concretize, more reasoning steps) or the in-breadth
         operation (a new, rarer problem in the same domain), with WizardLM's elimination rules (a failed step
         keeps the previous version)

The PANGEA paper does not publish its Naive / Evol-Instruct prompts; these follow the original methods.
Labels: the PANGEA GSM8K annotation prompt (pipeline/prompts/gsm8k_annotation.txt), one sample, no answer
check (the baselines have no reference answer); rows whose label states no final answer and duplicate
questions are dropped.

  python scripts/baselines_gen.py naive --n 500     # -> data/synth/aug_naive/gsm8k/n500/train.jsonl
  python scripts/baselines_gen.py evol  --n 500
Resumable: questions.jsonl, then annotate.jsonl; a finished stage is skipped."""
import argparse, json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

NAIVE = """Here are examples of grade-school math word problems:

{examples}

Write one new grade-school math word problem in the same style and of similar difficulty. It must be different
from the examples, state every number it needs, and have a single numeric answer.
Output only the problem."""

# WizardLM Evol-Instruct prompts (depth.py / breadth.py of the WizardLM repository)
DEPTH = ("I want you act as a Prompt Rewriter.\n"
         "Your objective is to rewrite a given prompt into a more complex version to make those famous AI systems "
         "(e.g., chatgpt and GPT4) a bit harder to handle.\n"
         "But the rewritten prompt must be reasonable and must be understood and responded by humans.\n"
         "Your rewriting cannot omit the non-text parts such as the table and code in #The Given Prompt#:. Also, "
         "please do not omit the input in #The Given Prompt#. \n"
         "You SHOULD complicate the given prompt using the following method: \n{method}\n"
         "You should try your best not to make the #Rewritten Prompt# become verbose, #Rewritten Prompt# can only add "
         "10 to 20 words into #The Given Prompt#. \n"
         "'#The Given Prompt#', '#Rewritten Prompt#', 'given prompt' and 'rewritten prompt' are not allowed to appear "
         "in #Rewritten Prompt#\n"
         "#The Given Prompt#: \n{prompt}\n#Rewritten Prompt#:\n")
DEPTH_METHODS = {
    "constraints": "Please add one more constraints/requirements into #The Given Prompt#'",
    "deepen": "If #The Given Prompt# contains inquiries about certain issues, the depth and breadth of the inquiry can be increased.",
    "concretizing": "Please replace general concepts with more specific concepts.",
    "reasoning": "If #The Given Prompt# can be solved with just a few simple thinking processes, you can rewrite it to "
                 "explicitly request multiple-step reasoning.",
}
BREADTH = ("I want you act as a Prompt Creator.\n"
           "Your goal is to draw inspiration from the #Given Prompt# to create a brand new prompt.\n"
           "This new prompt should belong to the same domain as the #Given Prompt# but be even more rare.\n"
           "The LENGTH and complexity of the #Created Prompt# should be similar to that of the #Given Prompt#.\n"
           "The #Created Prompt# must be reasonable and must be understood and responded by humans.\n"
           "'#Given Prompt#', '#Created Prompt#', 'given prompt' and 'created prompt' are not allowed to appear in "
           "#Created Prompt#\n"
           "#Given Prompt#: \n{prompt}\n#Created Prompt#:\n")
OPS = list(DEPTH_METHODS) + ["breadth"]
NUM = r"-?\d[\d,]*(?:\.\d+)?"


def evol_prompt(op, prompt):
    return BREADTH.format(prompt=prompt) if op == "breadth" else DEPTH.format(method=DEPTH_METHODS[op], prompt=prompt)


def clean(text):
    text = re.sub(r"^\s*(#?\s*(Rewritten|Created) Prompt#?\s*:?|Problem\s*:)\s*", "", text.strip(), flags=re.I)
    return text.strip().strip('"').strip()


def eliminated(new, old):
    """WizardLM's elimination rules, adapted: no change, a refusal, too little text, or prompt-template words copied."""
    low = new.lower()
    return (not new or new.strip() == old.strip() or ("sorry" in low and len(new.split()) < 80)
            or len(re.findall(r"[a-z]", low)) < 20
            or any(s in low for s in ("given prompt", "rewritten prompt", "created prompt", "#")))


def final_answer(text):
    m = re.findall(r"answer is[:\s]*\**\s*\$?\s*(" + NUM + ")", text or "", re.I)
    return m[-1].replace(",", "") if m else None


def _unlatex(t):
    t = re.sub(r"\\text\{[^}]*\}", " ", t)
    t = re.sub(r"\\boxed\{([^}]*)\}", r" \1 ", t)
    return re.sub(r"\\[()\[\]$]|[*$]|\\,|\\ ", " ", t)


def final_answer_loose(text):
    """final_answer(), then the forms LLaDA uses instead of "The answer is: N" (docs 10.11): a sentence after
    "answer is" ("The final answer is: Kyle threw the ball \\( 24 \\text{yards} \\) farther"), \\boxed{N}, or a last
    line starting with Therefore / So / Thus / Hence. Same result as final_answer() wherever that finds one."""
    a = final_answer(text)
    if a is not None:
        return a
    t = text or ""
    clause = re.findall(r"answer is[:\s]*([^\n]*)", t, re.I)
    if clause and re.findall(NUM, _unlatex(clause[-1])):
        return re.findall(NUM, _unlatex(clause[-1]))[0].replace(",", "").rstrip(".")
    boxed = re.findall(r"\\boxed\{\s*\\?\$?\s*(" + NUM + ")", t)
    if boxed:
        return boxed[-1].replace(",", "")
    lines = [l for l in t.strip().split("\n") if l.strip()]
    if lines and re.match(r"\s*\**\s*(therefore|so|thus|hence)\b", lines[-1], re.I) and re.findall(NUM, _unlatex(lines[-1])):
        return re.findall(NUM, _unlatex(lines[-1]))[-1].replace(",", "").rstrip(".")
    return None


def read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def write(p, rows):
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


class LLaDALabeler:
    """LLaDA-8B-Instruct behind the chat() of the labeling stage, for LLaDA runs (labeler = generator; their
    questions come from probes/llada_diversity_methods.py, so it never generates here). LLaDA decodes a fixed
    canvas: max_new_tokens is replaced by gen_length tokens decoded in `steps` steps (semi-AR blocks of 32);
    temperature 0 = greedy, LLaDA's own evaluation setting."""

    def __init__(self, batch_size, gen_length=256, steps=128, temperature=0.0):
        from llada_chat import LLaDAChat
        self.llm = LLaDAChat(str(ROOT / "model" / "LLaDA-8B-Instruct"), batch_size=batch_size)
        self.gen_length, self.steps, self.temperature = gen_length, steps, temperature

    def chat(self, convs, max_new_tokens=None, assistant_prefix="", do_sample=True):
        return self.llm.chat(convs, gen_length=self.gen_length, steps=self.steps,
                             assistant_prefix=assistant_prefix, temperature=self.temperature)


def make_lm(name, batch_size, **label_kw):
    if name == "llada":
        return LLaDALabeler(batch_size, **label_kw)
    if name == "dgemma":
        from dgemma_chat import DGemmaChat
        return DGemmaChat(str(ROOT / "model" / "diffusiongemma-26B-A4B-it"), batch_size=batch_size)
    from gemma_chat import GemmaChat
    return GemmaChat(str(ROOT / "model" / "gemma-4-26B-A4B-it"), batch_size=batch_size)


def gen_naive(llm, seeds, n, rng, start=0):
    convs, meta = [], []
    for i in range(start, start + n):
        ex = rng.sample(seeds, 3)
        convs.append([{"role": "user", "content": NAIVE.format(
            examples="\n\n".join(f"Example {k + 1}: {s['question']}" for k, s in enumerate(ex)))}])
        meta.append({"uid": f"naive-{i:05d}", "seed_ids": [s["id"] for s in ex]})
    outs = llm.chat(convs, max_new_tokens=256, do_sample=True)
    return [{**m, "question": clean(o)} for m, o in zip(meta, outs)]


def gen_evol(llm, seeds, n, rng, start=0):
    rows = [{"uid": f"evol-{i:05d}", "seed_id": s["id"], "question": s["question"], "ops": [], "failed_ops": [],
             "depth": rng.choice([1, 2, 3])} for i, s in enumerate((rng.choice(seeds) for _ in range(n)), start)]
    for step in range(3):
        todo = [r for r in rows if len(r["ops"]) + len(r["failed_ops"]) < r["depth"]]
        if not todo:
            break
        ops = [rng.choice(OPS) for _ in todo]
        outs = llm.chat([[{"role": "user", "content": evol_prompt(op, r["question"])}] for op, r in zip(ops, todo)],
                        max_new_tokens=512, do_sample=True)
        n_elim = 0
        for r, op, o in zip(todo, ops, outs):
            new = clean(o)
            if eliminated(new, r["question"]):
                r["failed_ops"].append(op)
                n_elim += 1
            else:
                r["question"], r["ops"] = new, r["ops"] + [op]
        print(f"evol step {step + 1}: {len(todo)} evolved, {n_elim} eliminated", flush=True)
    return [r for r in rows if r["ops"]]  # a seed that never evolved is not a synthetic problem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["naive", "evol"])
    ap.add_argument("--n", type=int, default=500, help="training rows wanted")
    ap.add_argument("--over", type=float, default=1.25, help="generate n * over questions (dedup / label losses)")
    ap.add_argument("--lm", choices=["dgemma", "gemma4", "llada"], default="dgemma",
                    help="llada: labels only (questions already made by probes/llada_diversity_methods.py)")
    ap.add_argument("--label-len", type=int, default=256, help="llada: label canvas tokens")
    ap.add_argument("--label-steps", type=int, default=128, help="llada: label denoising steps")
    ap.add_argument("--label-temp", type=float, default=0.0, help="llada: label temperature")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", default="", help="start from another run's questions.jsonl / annotate.jsonl (e.g. the n500 dir)")
    ap.add_argument("--tag", default="", help="output dir suffix: data/synth/aug_<method>_<tag>/ (e.g. ar for --lm gemma4)")
    args = ap.parse_args()
    out = ROOT / "data" / "synth" / f"aug_{args.method}{('_' + args.tag) if args.tag else ''}" / "gsm8k" / f"n{args.n}"
    out.mkdir(parents=True, exist_ok=True)
    seeds = read(ROOT / "data" / "seeds" / "gsm8k.jsonl")
    llm = None
    qp, ap_, tp = out / "questions.jsonl", out / "annotate.jsonl", out / "train.jsonl"
    if args.reuse and not qp.exists():  # grow a smaller run: its questions and labels are kept as they are
        src = ROOT / args.reuse
        write(qp, read(src / "questions.jsonl"))
        if (src / "annotate.jsonl").exists():
            write(ap_, read(src / "annotate.jsonl"))
        print(f"reuse {src}: {len(read(qp))} questions, {len(read(ap_))} labels", flush=True)
    qs = read(qp)
    n_gen = int(args.n * args.over)
    label_kw = (dict(gen_length=args.label_len, steps=args.label_steps, temperature=args.label_temp)
                if args.lm == "llada" else {})
    if len(qs) < n_gen:  # top up: new questions only (a fresh random stream, uids continue)
        if args.lm == "llada":
            sys.exit(f"{qp}: {len(qs)} questions < {n_gen}; LLaDA questions come from llada_diversity_methods.py (--over 0)")
        llm = make_lm(args.lm, args.batch_size)
        rng = random.Random(args.seed + len(qs))
        m = n_gen - len(qs)
        # uids continue after the largest existing one (dedup may have left gaps, so len(qs) can collide)
        start = max((int(q["uid"].rsplit("-", 1)[1]) for q in qs), default=-1) + 1
        rows = (gen_naive if args.method == "naive" else gen_evol)(llm, seeds, m, rng, start=start)
        seen = {q["question"].strip().lower() for q in qs} | {s["question"].strip().lower() for s in seeds}
        new = []
        for r in rows:
            key = r["question"].strip().lower()
            if r["question"] and key not in seen:
                seen.add(key)
                new.append({**r, "generator": args.lm})
        qs += new
        write(qp, qs)
        print(f"{args.method}: {len(rows)} generated, {len(new)} unique and new; {len(qs)} questions -> {qp}", flush=True)
    ann = read(ap_)
    done = {a["uid"] for a in ann}
    todo = [q for q in qs if q["uid"] not in done]
    if todo:  # label only questions without a label
        from pangea_gen import PREFIX
        llm = llm or make_lm(args.lm, args.batch_size, **label_kw)
        template = (ROOT / "pipeline" / "prompts" / "gsm8k_annotation.txt").read_text()
        # LLaDA often ends with "The final answer is: <a sentence>" or \boxed{N}: its labels use the loose parser
        fa = final_answer_loose if args.lm == "llada" else final_answer
        chunk = 128  # labels are saved after every chunk, so a long LLaDA labeling run can resume
        for c in range(0, len(todo), chunk):
            part = todo[c:c + chunk]
            outs = llm.chat([[{"role": "user", "content": template.format(question=q["question"])}] for q in part],
                            max_new_tokens=1536, assistant_prefix=PREFIX["annotation"]["gsm8k"], do_sample=True)
            ann += [{"uid": q["uid"], "instruction": q["question"], "output": o, "label_answer": fa(o),
                     "labeler": args.lm, **({"label_cfg": label_kw} if label_kw else {})} for q, o in zip(part, outs)]
            write(ap_, ann)
            print(f"label {len(ann)}/{len(qs)} ({args.lm})", flush=True)
    ann = read(ap_)
    ok = [a for a in ann if a["label_answer"] is not None]
    train = ok[: args.n]
    write(tp, [{"uid": a["uid"], "instruction": a["instruction"], "output": a["output"]} for a in train])
    print(f"{args.method}: {len(ann)} labeled, {len(ok)} with a final answer, train {len(train)} -> {tp}", flush=True)
    if len(train) < args.n:
        print(f"WARNING: {args.n - len(train)} short of --n; rerun with a larger --over (delete questions.jsonl)", flush=True)


main()
