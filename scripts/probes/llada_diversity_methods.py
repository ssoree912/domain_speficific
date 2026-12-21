"""The diversity methods of dllm_diversity_methods.py on LLaDA-8B-Instruct, a masked dLLM trained from scratch
(not converted from an AR model), on the same 128 Naive prompts (docs/DLLM_SKELETON.md 10).

LLaDA's sampler (scripts/llada_chat.py, the reference generate.py): the answer canvas starts all [MASK]; blocks of
32 tokens are decoded left to right; in each step the masked positions whose sampled token (Gumbel-max at
--temp) has the highest probability are unmasked. An unmasked token is never changed again, so A (explore early,
repair late) has no counterpart here without a remasking sampler, and only these run:

  default   --temp 1.0, no top-k / top-p
  B'        bridge=1: the seed's opening (open_tokens) and its question sentence stay, each with edge_rho masked;
            the middle (the conditions, i.e. the reasoning path) is all [MASK] and 0.8-1.6x as long (bridge_canvas)
  B         the canvas starts from another seed problem (not in the prompt) with a fraction rho of its tokens
            masked; its other tokens stay fixed (LLaDA cannot revise them) and the masks are filled
  B+release staged release (release=f): B, and when a block after the first is reached, a fraction f of its kept
            seed tokens is masked again and rewritten: the seed anchors the opening, then lets go (SDEdit-like)
  repair    copy repair (--repair copies.jsonl): a seed copy (filter_questions.py --copies-out) gets the content
            words and numbers it shares with its nearest seed (runs of >= 2 tokens) masked again, each banned from
            its old token, and rewritten with the same prompt (repair_canvas)
  C         while the first block is decoded, content tokens lose lam x their frequency among the problems
            already made (earlier rows: their current guess; earlier batches: their output), as logits

Material + seed (docs 10.13): general text gives the story, a seed the problem form. mat=1 puts the uid's passage
from material_plan.py in the prompt (MATERIAL) and asks for a problem set in its situation; the seed D (the same
other seed as B) then goes either
  seed_prompt=1   into the prompt as a fourth example, canvas all [MASK]                       (arm 1, llada_M1)
  b_rho=0.85      onto the canvas as in B, 15% of its tokens kept                              (arm 2, llada_M2)
  skel=1          onto the canvas as a skeleton: only structure words (STRUCT: function words, quantity words,
                  units) and punctuation kept, every name, noun, verb and number masked, so the story slots are
                  open for the passage (skeleton_canvas; skel_keep < 1 also masks some structure words)  (arm 3)
blk=N decodes in blocks of N tokens instead of 32 (blk=128: one block, pure diffusion as in the LLaDA paper's main
results; 2026-12-15 probe: does dropping the semi-AR blocks make the problems more diverse?).
mplan=1 takes the passages chosen by closeness to the seeds (material_plan.py --select profile); hard=1 asks for a
problem that needs at least three calculation steps (MATERIAL_HARD), since passage problems came out easier than B's.
CFG (2026-12-20, docs/LLADA_ONLY_PLAN.md "CFG로 간격 메우기"): cfg=N, cfg_w=w. Every step runs a second, unconditional
branch: the same sequence with one span replaced by [MASK] (same length, so positions line up; LLaDA's own CFG masks the
whole prompt), and decodes from lu + (1 + w)(lc - lu), batched with the conditional branch (one forward of 2b rows).
  cfg=1  the whole prompt (LLaDA paper)          cfg=2  the canvas's kept seed tokens (B): a condition placed in the
  cfg=3  the WP sentence (needs wp=1)                   output, which an AR model cannot have; w < 0 weakens the seed
  cfg=4  the HD sentence (needs hd=1)
cfgb=N, cfgb_w=w adds a second term (stacked CFG, 2026-12-21): three branches per step, decoded from
lc + cfg_w (lc - lu_cfg) + cfgb_w (lc - lu_cfgb); e.g. cfg=2 (seed canvas) with cfgb=3 (WP sentence).
wp=1 adds the WP sentence (well-posedness) to the Naive prompt before "Output only the problem."
hd=1 adds the HD sentence (difficulty: at least four calculation steps) there. The 2026-12-20 diagnosis found synthetic
problems easier than real ones (<= 2 calculation lines: mix 3k 0.46, real 0.27). MATERIAL_HARD's "at least three
steps" brought passage problems only to B's level (M2p95 0.61 -> 0.48, 2026-12-08), so CFG amplifies the sentence.

  ~/.conda/envs/future-dllm/bin/python scripts/probes/llada_diversity_methods.py --spec llada_default: \
      --spec llada_B1:b_rho=0.6 --spec llada_C2:c_lam=10
  ... --spec "llada_M1:mat=1,seed_prompt=1" --spec "llada_M2:mat=1,b_rho=0.85" --spec "llada_M3:mat=1,skel=1"
Output: data/synth/probe_methods/gsm8k/<name>.jsonl (the report of dllm_diversity_methods.py reads it)."""
import argparse, difflib, json, random, re, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data" / "synth" / "probe_methods" / "gsm8k"
_M = {"__file__": str(ROOT / "scripts/probes/dllm_diversity_methods.py")}
exec((ROOT / "scripts/probes/dllm_diversity_methods.py").read_text().split("\nap = argparse.ArgumentParser()")[0], _M)
prompts, read, STOP = _M["prompts"], _M["read"], _M["STOP"]


WP = ("Make sure the numbers are consistent with each other, nothing the question needs is missing, and the answer is "
      "a whole number that follows from the information given.")
HD = "Solving the problem must take at least four calculation steps, each using the result of an earlier step."


def add_wp(convs, sentence=WP):
    out = []
    for c in convs:
        assert "\nOutput only the problem." in c[-1]["content"], "wp=1 / hd=1 needs the Naive prompt"
        out.append(c[:-1] + [{**c[-1], "content": c[-1]["content"].replace(
            "\nOutput only the problem.", "\n" + sentence + "\nOutput only the problem.")}])
    return out


_ECHO = re.compile(r"^\s*(?:(?:here is|here's)[^:\n]{0,80}:\s*|example\s*\d*\s*:\s*|problem\s*:\s*)+", re.I)


def unecho(q):
    """LLaDA sometimes starts with the prompt's wording ("Here is a new ... problem:", "Example 4:"): cut that prefix."""
    return _ECHO.sub("", q).strip()


_SOLUTION = re.compile(r"\?(?=[ \t]*\n|\s*(?:\**\s*)?(?:solve|solution|answer|steps?|to solve|calculation|first)\b)", re.I)


def cut_solution(q):
    """With the multi-step instruction (hard=1) LLaDA often writes a plan or the answer after the question
    ("...left?\\n\\nSteps to solve:\\n1. Calculate ...", 21 of 128 on 2026-12-08, 4 without it): keep the text up to
    the first question mark that a line break or a solution word follows."""
    m = _SOLUTION.search(q)
    return q[: m.start() + 1] if m else q


def content_mask(tok, n):
    m = torch.zeros(n)
    for i in range(min(n, len(tok))):
        try:
            t = tok.decode([i])
        except Exception:
            continue
        w = t.strip()
        if (t.startswith(" ") or w[:1].isupper()) and w.isascii() and w.isalpha() and len(w) >= 3 and w.lower() not in STOP:
            m[i] = 1.0
    return m.cuda()


_QSPLIT = re.compile(r"(?<=[.!?])\s+")


def bridge_canvas(tok, question, mask_id, gen_length, edge_rho, open_tokens, rng):
    """B' (both ends fixed, new middle): keep the seed's opening (its first `open_tokens` tokens: who / what setting)
    and its final question sentence, each with a fraction edge_rho masked; everything between is [MASK], with a
    length of 0.8-1.6x the original middle, so the model writes new conditions (a new reasoning path) that must lead
    to that question. LLaDA never revises an unmasked token, so the kept ends stay and the middle is conditioned on
    both (bidirectional attention: the question is visible while block 0 is decoded). Digits in the kept ends
    are always masked, so every number is the model's."""
    sents = _QSPLIT.split(question.strip())
    q_sent = sents[-1] if len(sents) > 1 and "?" in sents[-1] else ""
    body = question.strip()[: len(question.strip()) - len(q_sent)].strip() if q_sent else question.strip()
    body_ids = tok(body, add_special_tokens=False)["input_ids"]
    q_ids = tok(" " + q_sent, add_special_tokens=False)["input_ids"] if q_sent else []
    head = body_ids[:open_tokens]
    mid_len = max(8, int(round(max(1, len(body_ids) - len(head)) * rng.uniform(0.8, 1.6))))
    digit = lambda t: any(c.isdigit() for c in tok.decode([t]))  # numbers are always new
    mask = lambda ids: [mask_id if (digit(t) or rng.random() < edge_rho) else t for t in ids]
    ids = mask(head) + [mask_id] * mid_len + mask(q_ids)
    return ids[: gen_length - 8]


MATERIAL = """Here are examples of grade-school math word problems:

{examples}

Here is a passage on another topic:
\"\"\"
{material}
\"\"\"

Write one new grade-school math word problem in the same style and of similar difficulty, set in the situation of
the passage: use its people, places, objects or events. Do not copy the passage. It must be different from the
examples, state every number it needs, and have a single numeric answer.
Output only the problem."""
# spec key hard=1: problems made from a passage are easier than B's (more solutions with <= 2 calculation lines,
# docs/LLADA_ONLY_PLAN.md 3, 2026-12-07), so ask for a multi-step problem
MATERIAL_HARD = MATERIAL.replace("have a single numeric answer.", "have a single numeric answer. Solving it must take "
                                 "at least three calculation steps, each using the result of an earlier step.")
assert MATERIAL_HARD != MATERIAL
MATERIAL_PLAN =ROOT / "data" / "synth" / "probe_methods" / "material_plan.jsonl"
# spec key mplan: 0 = random passages (material_plan.py), 1 = passages chosen by closeness to the GSM8K seeds
# (material_plan.py --select profile, PANGEA-style profile selection)
MATERIAL_PLANS = {0: MATERIAL_PLAN, 1: MATERIAL_PLAN.with_name("material_plan_profile.jsonl")}


def source_seed(r, seeds):
    """The other seed D of a prompt (not among its three examples): B's canvas seed, the same for every arm."""
    return random.Random(r["uid"]).choice([q for q in seeds if q["id"] not in r["seed_ids"]])


def material_convs(rows, seeds, seed_prompt, plan_path=MATERIAL_PLAN, hard=0):
    """The prompts with the uid's general passage (material_plan.py); seed_prompt: seed D as Example 4;
    hard: ask for at least three calculation steps (MATERIAL_HARD)."""
    template = MATERIAL_HARD if hard else MATERIAL
    plan = {p["uid"]: p for p in read(plan_path)}
    missing = [r["uid"] for r in rows if r["uid"] not in plan]
    assert not missing, f"no material for {len(missing)} uids (run material_plan.py --n {len(rows)})"
    by_id = {s["id"]: s for s in seeds}
    convs = []
    for r in rows:
        ex = [by_id[i]["question"] for i in r["seed_ids"]] + ([source_seed(r, seeds)["question"]] if seed_prompt else [])
        convs.append([{"role": "user", "content": template.format(
            examples="\n\n".join(f"Example {k + 1}: {q}" for k, q in enumerate(ex)), material=plan[r["uid"]]["material"])}])
    return convs, {r["uid"]: plan[r["uid"]]["dg_id"] for r in rows}


# structure words kept on a skeleton canvas: function words, question / quantity words, common units
STRUCT = set("""a an the and or but if then so of to in on at for from with by as into onto per each every all some any no
not is are was were be been being am has have had do does did will would can could should may might must there here
he she it they we you i his her its their our your my him them us me this that these those which who whom whose what
when where how many much more less fewer than times twice half total left remaining rest other another same both
either altogether together equally among between after before during while until again also only just about over
under than up down out off away back still yet already now then first second third last next
dollar dollars cent cents percent hour hours minute minutes second seconds day days week weeks month months year years
""".split())
_WORDS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d[\d,.]*")


def skeleton_canvas(tok, question, mask_id, gen_length, keep_p, rng):
    """Arm 3: the seed's form without its story. A token stays only when all its characters belong to kept
    structure words (STRUCT, each kept with probability keep_p) or punctuation; names, nouns, verbs, adjectives and
    every number are masked. Needs a fast tokenizer (offsets)."""
    keep = [not (c.isalnum() or c.isspace()) for c in question]
    for m in _WORDS.finditer(question):
        ok = m.group().lower() in STRUCT and rng.random() < keep_p
        for i in range(m.start(), m.end()):
            keep[i] = ok
    enc = tok(question, add_special_tokens=False, return_offsets_mapping=True)
    ids = []
    for t, (s, e) in zip(enc["input_ids"], enc["offset_mapping"]):
        core = [i for i in range(s, e) if not question[i].isspace()]
        ids.append(t if core and all(keep[i] for i in core) else mask_id)
    return ids[: gen_length - 8]


def repair_canvas(tok, question, seed_q, content, mask_id, min_run=2, max_len=120):
    """Copy repair: mask the content words and numbers that the copy shares with its seed (difflib token runs of
    >= min_run), each banned from taking back its old token; function words and everything else stay."""
    q = tok(question, add_special_tokens=False)["input_ids"][:max_len]
    sd = tok(seed_q, add_special_tokens=False)["input_ids"]
    bans = {}
    for m in difflib.SequenceMatcher(None, q, sd, autojunk=False).get_matching_blocks():
        if m.size >= min_run:
            for i in range(m.a, m.a + m.size):
                if content[q[i]] > 0 or any(c.isdigit() for c in tok.decode([q[i]])):
                    bans[i] = q[i]
    return [mask_id if i in bans else t for i, t in enumerate(q)], bans


@torch.no_grad()
def generate(llm, convs, rows, seeds, a, gen_length=128, block=32, steps=64, init=None):
    """init: optional {uid: (canvas token ids, {canvas position: banned token id})} (copy repair)."""
    tok, model, mask_id = llm.tok, llm.model, llm.mask_id
    rel_rng = random.Random(1)  # staged release draws (kept apart from rng so the B canvases stay the same)
    V = model.config.vocab_size if hasattr(model.config, "vocab_size") else len(tok)
    n_blocks, per_block = gen_length // block, max(1, steps // (gen_length // block))
    content = content_mask(tok, V) if a.c_lam else None
    hist, hist_n = (torch.zeros(V, device="cuda"), 0) if a.c_lam else (None, 0)
    rng = random.Random(0)
    outs, src_ids, t0 = [], [], time.time()
    prompts_ = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
    for s in range(0, len(convs), a.batch_size):
        enc = tok(prompts_[s:s + a.batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        b, plen = enc.input_ids.shape
        x = torch.full((b, plen + gen_length), mask_id, dtype=torch.long, device="cuda")
        x[:, :plen] = enc.input_ids
        seed_pos = torch.zeros_like(x, dtype=torch.bool)  # canvas positions holding a kept seed token (B)
        ban = torch.full_like(x, -1)                       # per position: a token id it may not take (repair)
        if init is not None:  # copy repair: the problem itself with its copied words masked, then EOS
            for r_, r in enumerate(rows[s:s + a.batch_size]):
                ids, bans = init[r["uid"]]
                ids = (ids + [tok.eos_token_id] * gen_length)[:gen_length]
                x[r_, plen:] = torch.tensor(ids, device="cuda")
                for p_, t_ in bans.items():
                    ban[r_, plen + p_] = t_
        elif a.bridge:  # B': the seed's opening and its question stay (partly masked); the middle is all new
            for r_, r in enumerate(rows[s:s + a.batch_size]):
                src = random.Random(r["uid"]).choice([q for q in seeds if q["id"] not in r["seed_ids"]])
                ids = bridge_canvas(tok, src["question"], mask_id, gen_length, a.edge_rho, a.open_tokens, rng)
                x[r_, plen:plen + len(ids)] = torch.tensor(ids, device="cuda")
                src_ids.append(src["id"])
        elif getattr(a, "skel", 0):  # arm 3: the seed's skeleton (structure words), its story and numbers masked
            for r_, r in enumerate(rows[s:s + a.batch_size]):
                src = source_seed(r, seeds)
                ids = skeleton_canvas(tok, src["question"], mask_id, gen_length, a.skel_keep, rng)
                x[r_, plen:plen + len(ids)] = torch.tensor(ids, device="cuda")
                seed_pos[r_, plen:plen + len(ids)] = torch.tensor([t != mask_id for t in ids], device="cuda")
                src_ids.append(src["id"])
        elif a.b_rho is not None:  # B: another seed problem, a fraction rho masked
            for r_, r in enumerate(rows[s:s + a.batch_size]):
                src = random.Random(r["uid"]).choice([q for q in seeds if q["id"] not in r["seed_ids"]])
                ids = tok(src["question"], add_special_tokens=False)["input_ids"][: gen_length - 8]
                ids = [mask_id if rng.random() < a.b_rho else t for t in ids]
                x[r_, plen:plen + len(ids)] = torch.tensor(ids, device="cuda")
                seed_pos[r_, plen:plen + len(ids)] = torch.tensor([t != mask_id for t in ids], device="cuda")
                src_ids.append(src["id"])
        attn = torch.cat([enc.attention_mask, torch.ones(b, gen_length, dtype=enc.attention_mask.dtype, device="cuda")], 1)
        cfg, cfgb = getattr(a, "cfg", 0), getattr(a, "cfgb", 0)

        def span_mask(kind):  # positions an unconditional branch masks
            umask = torch.zeros_like(x, dtype=torch.bool)
            if kind == 1:
                umask[:, :plen] = enc.attention_mask.bool()
            elif kind == 2:
                umask = seed_pos.clone()
            elif kind in (3, 4):
                span = WP if kind == 3 else HD
                ps = prompts_[s:s + a.batch_size]
                off = tok(ps, padding=True, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                for r_, p in enumerate(ps):
                    c0 = p.find(span)
                    assert c0 >= 0, "cfg=3 needs wp=1, cfg=4 needs hd=1"
                    for i_, (u, v) in enumerate(off[r_]):
                        if v > u and u < c0 + len(span) and v > c0:
                            umask[r_, i_] = True
            return umask

        if cfg:  # one unconditional branch per CFG term (cfgb: a second term, its own span and weight)
            umasks = [span_mask(cfg)] + ([span_mask(cfgb)] if cfgb else [])
            ws = [a.cfg_w] + ([a.cfgb_w] if cfgb else [])
            attnk = torch.cat([attn] * (1 + len(umasks)))
            if s == 0:
                print(f"[llada] {a.name}: cfg={cfg} w={a.cfg_w}" + (f", cfgb={cfgb} w={a.cfgb_w}" if cfgb else "")
                      + f", masked per row {[m.sum(1).tolist()[:8] for m in umasks]}", flush=True)
        for k in range(n_blocks):
            lo, hi = plen + k * block, plen + (k + 1) * block
            if a.release and k >= 1:  # staged release: this block's kept seed tokens, fixed while the earlier
                for r in range(b):    # blocks were written, are now masked (a fraction `release`) and rewritten
                    for p_ in seed_pos[r, lo:hi].nonzero().flatten().tolist():
                        if rel_rng.random() < a.release:
                            x[r, lo + p_] = mask_id
            n_mask = (x[:, lo:hi] == mask_id).sum(1)
            if n_mask.sum() == 0:
                continue
            sched = (n_mask[:, None] // per_block).repeat(1, per_block)
            for r in range(b):
                sched[r, : n_mask[r] % per_block] += 1
            for t in range(per_block):
                blk = x[:, lo:hi]
                masked = blk == mask_id
                if not masked.any():
                    break
                if cfg:
                    xus = [torch.where(m, torch.full_like(x, mask_id), x) for m in umasks]
                    out = model(torch.cat([x] + xus), attention_mask=attnk).logits[:, lo:hi].float()
                    lc = out[:b]
                    if len(ws) == 1:  # the one-term form used by every arm before cfgb (same numbers)
                        lu = out[b:]
                        logits = lu + (1 + ws[0]) * (lc - lu)
                    else:  # composed: lc + sum_i w_i (lc - lu_i)
                        logits = lc + sum(w * (lc - out[(i + 1) * b:(i + 2) * b]) for i, w in enumerate(ws))
                    del out, lc
                else:
                    logits = model(x, attention_mask=attn).logits[:, lo:hi].float()
                if a.c_lam and k == 0:  # C: repulsion while the opening (name, setting) is decided
                    guess = torch.where(masked, logits.argmax(-1), blk)
                    present = torch.zeros(b, V, device="cuda")
                    present.scatter_(1, guess, 1.0)
                    present *= content
                    before = present.cumsum(0) - present
                    n = (torch.arange(b, device="cuda", dtype=torch.float32) + hist_n).clamp(min=1)
                    logits = logits - (a.c_lam * (before + hist[None]) / n[:, None] * content)[:, None, :]
                bb = ban[:, lo:hi]
                if (bb >= 0).any():  # copy repair: a re-masked position may not take back its old token
                    logits.scatter_(-1, bb.clamp(min=0)[..., None], torch.where(
                        (bb >= 0)[..., None], torch.full_like(logits[..., :1], -float("inf")),
                        logits.gather(-1, bb.clamp(min=0)[..., None])))
                g = logits.double()
                x0 = torch.argmax(g.exp() / (-torch.log(torch.rand_like(g))) ** a.temp if a.temp else g, dim=-1)
                conf = torch.gather(F.softmax(logits, dim=-1), -1, x0[..., None]).squeeze(-1)
                conf = torch.where(masked, conf, torch.full_like(conf, -float("inf")))
                for r in range(b):
                    n_ = int(min(sched[r, t], masked[r].sum()))
                    if n_:
                        pick = torch.topk(conf[r], n_).indices
                        blk[r, pick] = x0[r, pick]
        for r in range(b):
            outs.append(llm.decode(x[r, plen:].tolist()))
            if a.c_lam:
                row = torch.zeros(V, device="cuda")
                row[x[r, plen:plen + block]] = 1.0
                hist += row * content
        hist_n += b
        print(f"[llada] {a.name}: {len(outs)}/{len(convs)} {time.time() - t0:.0f}s", flush=True)
    return outs, src_ids, (time.time() - t0) / len(convs)


def more_prompts(rows, convs, seeds, n):
    """Past the 1,250 Naive prompts of data/synth/aug_naive: new ones made the same way (three random seeds as
    examples, baselines_gen.gen_naive), uids naive-01250..., from a fixed random stream."""
    bg = {"__file__": str(ROOT / "scripts/baselines_gen.py")}
    exec((ROOT / "scripts/baselines_gen.py").read_text().split("\ndef main()")[0], bg)
    rng = random.Random(1250)
    start = len(rows)
    for i in range(start, n):
        ex = rng.sample(seeds, 3)
        rows.append({"uid": f"naive-{i:05d}", "seed_ids": [s["id"] for s in ex]})
        convs.append([{"role": "user", "content": bg["NAIVE"].format(
            examples="\n\n".join(f"Example {k + 1}: {s['question']}" for k, s in enumerate(ex)))}])
    return rows, convs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", required=True, help="NAME:key=val,... keys: temp, b_rho, c_lam")
    ap.add_argument("--n", type=int, default=128, help="prompts; past 1,250 new Naive prompts are added (more_prompts)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--model", default=str(ROOT / "model" / "LLaDA-8B-Instruct"))
    ap.add_argument("--out", default="", help="one spec: write training questions here, deduplicated (aug_* questions.jsonl format)")
    ap.add_argument("--start", type=int, default=0, help="generate only prompts start..n-1 (e.g. more B data past the "
                    "1,600 prompts a 1k run used: --start 1600 --n 3200)")
    ap.add_argument("--repair", default="", help="copy repair of these seed copies (filter_questions.py --copies-out); "
                    "one spec (its temp), output --out or <name>.jsonl")
    args = ap.parse_args()
    if args.repair:
        return repair_main(args)
    rows, convs, clean, seeds = prompts(args.n)
    if args.n > len(rows):
        rows, convs = more_prompts(rows, convs, seeds, args.n)
    rows, convs = rows[args.start:], convs[args.start:]
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    for sp in args.spec:
        name, _, kv = sp.partition(":")
        a = argparse.Namespace(name=name, temp=1.0, b_rho=None, c_lam=0.0, batch_size=args.batch_size,
                               bridge=0, edge_rho=0.5, open_tokens=8, release=0.0,
                               mat=0, seed_prompt=0, skel=0, skel_keep=1.0, mplan=0, hard=0, blk=0,
                               cfg=0, cfg_w=0.0, cfgb=0, cfgb_w=0.0, wp=0, hd=0)
        for item in filter(None, kv.split(",")):
            k_, v_ = item.split("=")
            setattr(a, k_, int(v_) if k_ in ("bridge", "open_tokens", "mat", "seed_prompt", "skel", "mplan", "hard", "blk",
                                             "cfg", "cfgb", "wp", "hd")
                    else float(v_))
        path = Path(args.out) if args.out else OUT / f"{name}.jsonl"
        if len(read(path)) >= (1 if args.out else len(rows)):
            print(f"{name}: already there ({path})")
            continue
        convs_, dg = (material_convs(rows, seeds, a.seed_prompt, MATERIAL_PLANS[a.mplan], a.hard) if a.mat
                      else (convs, {}))
        if a.wp:
            convs_ = add_wp(convs_)
        if a.hd:
            convs_ = add_wp(convs_, HD)
        outs, src, sec = generate(llm, convs_, rows, seeds, a, block=a.blk or 32)
        if a.seed_prompt:  # arm 1: seed D was in the prompt, not on the canvas
            src = [source_seed(r, seeds)["id"] for r in rows]
        # cut_solution with hard=1 / hd=1 only: B was made without it (8 of 128 tails), and more B must stay the same
        # method; a multi-step instruction makes LLaDA write a plan after the question (21 of 128 with hard=1)
        tidy = (lambda q: cut_solution(unecho(clean(q)))) if a.hard or a.hd else (lambda q: unecho(clean(q)))
        recs = [{"uid": r["uid"], "seed_ids": r["seed_ids"], "question": tidy(o), "method": name,
                 "params": {"temp": a.temp, "b_rho": a.b_rho, "c_lam": a.c_lam, "bridge": a.bridge,
                            "edge_rho": a.edge_rho, "open_tokens": a.open_tokens, "release": a.release,
                            "mat": a.mat, "seed_prompt": a.seed_prompt, "skel": a.skel, "skel_keep": a.skel_keep,
                            "mplan": a.mplan, "hard": a.hard, **({"blk": a.blk} if a.blk else {}),
                            **({"cfg": a.cfg, "cfg_w": a.cfg_w} if a.cfg else {}),
                            **({"cfgb": a.cfgb, "cfgb_w": a.cfgb_w} if a.cfgb else {}), **({"wp": 1} if a.wp else {}),
                            **({"hd": 1} if a.hd else {})},
                 "source_seed": src[i] if src else None, **({"dg_id": dg[r["uid"]]} if dg else {}),
                 "seconds": round(sec, 2), "generator": "llada"}
                for i, (r, o) in enumerate(zip(rows, outs))]
        if args.out:  # training data: drop empty, duplicate and seed-copy questions
            seen = {s["question"].strip().lower() for s in seeds}
            kept = []
            for r in recs:
                key = r["question"].strip().lower()
                if r["question"] and key not in seen:
                    seen.add(key)
                    kept.append(r)
            print(f"[llada] {name}: {len(kept)} of {len(recs)} unique and new", flush=True)
            recs = kept
            path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[llada] {name} done: {sec:.1f}s per problem -> {path}", flush=True)


def repair_main(args):
    copies = read(args.repair)
    name, _, kv = args.spec[0].partition(":")
    a = argparse.Namespace(name=name, temp=1.0, b_rho=None, c_lam=0.0, batch_size=args.batch_size, bridge=0,
                           edge_rho=0.5, open_tokens=8, release=0.0)
    for item in filter(None, kv.split(",")):
        k_, v_ = item.split("=")
        setattr(a, k_, float(v_))
    n = max(int(c["uid"].rsplit("-", 1)[1]) for c in copies) + 1
    rows, convs, clean, seeds = prompts(min(n, 1250))
    if n > len(rows):
        rows, convs = more_prompts(rows, convs, seeds, n)
    by_uid = {r["uid"]: (r, c) for r, c in zip(rows, convs)}
    by_id = {s_["id"]: s_ for s_ in seeds}
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    tok = llm.tok
    V = llm.model.config.vocab_size if hasattr(llm.model.config, "vocab_size") else len(tok)
    content = content_mask(tok, V).cpu()
    init = {c["uid"]: repair_canvas(tok, c["question"], by_id[c.get("nearest_seed") or c["source_seed"]]["question"],
                                    content, llm.mask_id) for c in copies}
    sel = [by_uid[c["uid"]] for c in copies]
    outs, _, sec = generate(llm, [cv for _, cv in sel], [r for r, _ in sel], seeds, a, init=init)
    path = Path(args.out) if args.out else OUT / f"{name}.jsonl"
    with open(path, "w") as fh:
        for c, o in zip(copies, outs):
            fh.write(json.dumps({**{k: v for k, v in c.items() if k != "nearest_seed_sim"}, "question": unecho(clean(o)),
                                 "method": name, "repair_of": c["question"], "n_remasked": len(init[c["uid"]][1]),
                                 "copy_sim_before": c.get("nearest_seed_sim")}, ensure_ascii=False) + "\n")
    print(f"[llada] {name}: repaired {len(copies)} copies, {sec:.1f}s per problem -> {path}", flush=True)


main()
