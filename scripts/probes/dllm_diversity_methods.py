"""Three diffusion-native ways to make DiffusionGemma's Naive problems more diverse (docs/DLLM_SKELETON.md 10).

Same 128 Naive prompts as data/synth/aug_naive (uid -> the same three seed examples), so every method is paired
with the default-sampler outputs (dLLM) and Gemma 4's (AR).

  A  explore early, repair late   For the first --a-steps denoising steps the sampler accepts positions up to a
                                   larger entropy budget (--a-eb, entropy at the normal temperature), and the
                                   tokens it writes there are sampled hot (--a-temp, among the top 40). Afterwards it
                                   is the stock sampler, which re-noises every position it is no longer confident
                                   about, so a hot choice that does not fit is dropped and refilled.
  B  start-canvas injection        The first canvas starts from another seed problem (not one of the three in the
                                   prompt) with a fraction --b-rho of its tokens replaced by uniform random tokens
                                   (the sampler's own noise), instead of all-random tokens. rho sets how far the
                                   result may move from that problem.
  C  dataset repulsion             For the first --c-steps steps, content tokens (words of >= 3 letters, not stop
                                   words) lose --c-lam x their frequency among the problems already made (earlier
                                   rows of the batch: their current argmax canvas; earlier batches: their output),
                                   as logits. Popular choices ("Maya", "baking") get pushed down in proportion to
                                   how often they were already used.

The stock sampler (transformers generation_diffusion_gemma.py): random start canvas; each step samples every
position, accepts the lowest-entropy ones (sum of accepted entropies minus the largest <= entropy_bound 0.1),
re-noises the rest, and the output is the argmax of the last step. Temperature 0.8 -> 0.4, 48 steps at most.
Here the step function is replaced by an equivalent one with the A hook; adaptive stopping is held off while a
method is active.

  gen     ~/.conda/envs/diffgemma/bin/python scripts/probes/dllm_diversity_methods.py gen --name A1 --a-steps 6 --a-eb 1 --a-temp 1.5
  trace   ~/.conda/envs/diffgemma/bin/python scripts/probes/dllm_diversity_methods.py trace          (default sampler, 16 rows)
  report  /root/.venvs/embed/bin/python scripts/probes/dllm_diversity_methods.py report               (CPU)

Output: data/synth/probe_methods/gsm8k/<name>.jsonl"""
import argparse, collections, json, random, re, sys, time, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data" / "synth" / "probe_methods" / "gsm8k"
REF_DLLM = ROOT / "data/synth/aug_naive/gsm8k/n1000/questions.jsonl"
REF_AR = ROOT / "data/synth/aug_naive_ar/gsm8k/n500/questions.jsonl"
STOP = set("""the and for are was were has have had his her she him they them their there this that these those with
from into onto than then what when where which while who whom how many much each every per total more less left
does did will would could should can may might must not but all any some its it's one two three four five six seven
eight nine ten half twice times number amount cost costs dollars dollar cents money price prices pay pays paid
spend spends spent buy buys bought sell sells sold get gets got make makes made take takes took give gives gave
also only just about after before during over under again other another same such own both very most""".split())


def read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def prompts(n):
    bg = {"__file__": str(ROOT / "scripts/baselines_gen.py")}
    exec((ROOT / "scripts/baselines_gen.py").read_text().split("\ndef main()")[0], bg)  # NAIVE, clean
    seeds = read(ROOT / "data/seeds/gsm8k.jsonl")
    by_id = {s["id"]: s for s in seeds}
    rows = read(REF_DLLM)[:n]
    convs = [[{"role": "user", "content": bg["NAIVE"].format(examples="\n\n".join(
        f"Example {k + 1}: {by_id[i]['question']}" for k, i in enumerate(r["seed_ids"])))}] for r in rows]
    return rows, convs, bg["clean"], seeds


class Ctrl:
    """Per-run settings read by the patched step (one model, one run at a time)."""
    a_steps = 0; a_eb = 0.1; a_temp = 1.0; a_topk = 40
    a_content = None       # content-token mask: hot sampling only at content-word positions (None = everywhere)
    hold_stop = 0          # no adaptive stop before this step index
    prompt_len = None
    trace = None           # list to append per-step records to, or None


CTRL = Ctrl()


def patched_step(self, decoder_forward, current_canvas, argmax_canvas, input_ids, decoder_position_ids,
                 self_conditioning_logits, mask_mapping, past_key_values, finished_denoising, cur_step, sampler,
                 logits_processor, diffusion_stopping_criteria, **model_kwargs):
    """generation_diffusion_gemma._denoising_step with the A hook (same result when A is off)."""
    import torch
    gc = self.generation_config
    k = gc.max_denoising_steps - int(cur_step)          # 0-based step index within this canvas
    first = input_ids.shape[1] == CTRL.prompt_len
    cur = torch.tensor(cur_step, device=current_canvas.device, dtype=torch.int32)
    torch.compiler.cudagraph_mark_step_begin()
    out = decoder_forward(decoder_input_ids=current_canvas, self_conditioning_logits=self_conditioning_logits,
                          decoder_attention_mask=mask_mapping, past_key_values=past_key_values,
                          decoder_position_ids=decoder_position_ids, **model_kwargs)
    processed = logits_processor(input_ids, out.logits, cur_step=cur)
    B, L, V = processed.shape
    explore = first and k < CTRL.a_steps
    if explore:  # hot sample among the top-k at the normal temperature
        t_now = gc.t_min + (gc.t_max - gc.t_min) * int(cur_step) / gc.max_denoising_steps
        vals, idx = processed.topk(CTRL.a_topk, dim=-1)
        pick = torch.multinomial(torch.softmax(vals.float() * (t_now / CTRL.a_temp), -1).view(-1, CTRL.a_topk), 1)
        denoiser = idx.view(-1, CTRL.a_topk).gather(1, pick).view(B, L)
        if CTRL.a_content is not None:  # hot only where the current guess is a content word (name, object, place)
            probs = torch.softmax(processed, dim=-1, dtype=torch.float32)
            cold = torch.multinomial(probs.view(-1, V), num_samples=1).view(B, L)
            del probs
            denoiser = torch.where(CTRL.a_content[idx[..., 0]] > 0, denoiser, cold)
        eb = CTRL.a_eb
        del vals, idx, pick
    else:
        probs = torch.softmax(processed, dim=-1, dtype=torch.float32)
        denoiser = torch.multinomial(probs.view(-1, V), num_samples=1).view(B, L)
        del probs
        eb = sampler.entropy_bound
    new_argmax = processed.argmax(-1)
    ent = torch.distributions.Categorical(logits=processed).entropy()
    s_ent, s_idx = torch.sort(ent, dim=-1)
    sel = torch.cumsum(s_ent, dim=-1) - s_ent <= eb
    mask = torch.scatter(torch.zeros_like(sel), -1, s_idx, sel)
    accepted = torch.where(mask, denoiser, current_canvas)
    noise = torch.randint(0, sampler.vocab_size, (B, L), device=current_canvas.device)
    new_current = torch.where(mask, accepted, noise)
    if CTRL.trace is not None and first:
        CTRL.trace.append({"k": k, "n_acc": mask.sum(-1).tolist(), "ent_mean": ent.mean(-1).tolist(),
                           "argmax": new_argmax[:, :40].tolist(), "ent": ent[:, :40].tolist(),
                           "next": new_current[:, :40].tolist(), "acc": mask[:, :40].tolist(),
                           "done": finished_denoising.tolist()})
    if diffusion_stopping_criteria is not None:
        if finished_denoising.any():
            new_argmax = torch.where(finished_denoising[:, None], argmax_canvas, new_argmax)
            new_current = torch.where(finished_denoising[:, None], current_canvas, new_current)
            processed = torch.where(finished_denoising[:, None, None], self_conditioning_logits, processed)
        stop = diffusion_stopping_criteria(new_argmax, processed)
        if first and k < CTRL.hold_stop:
            stop = torch.zeros_like(stop)
        finished_denoising |= stop
    return new_current, new_argmax, processed.to(self.model.decoder.embed_tokens.weight.dtype), finished_denoising


class Repulsion:
    """C: content tokens lose lam x their frequency among problems already made (first canvas, first steps)."""

    def __init__(self, lam, steps, content, hist, hist_n, prompt_len, max_steps):
        self.lam, self.steps, self.content, self.hist, self.hist_n = lam, steps, content, hist, hist_n
        self.prompt_len, self.max_steps = prompt_len, max_steps

    def __call__(self, input_ids, scores, cur_step):
        import torch
        if input_ids.shape[1] != self.prompt_len or self.max_steps - int(cur_step) >= self.steps:
            return scores
        B, L, V = scores.shape
        present = torch.zeros(B, V, dtype=torch.float32, device=scores.device)
        present.scatter_(1, scores.argmax(-1), 1.0)
        present *= self.content
        before = present.cumsum(0) - present                         # earlier rows of this batch
        n = torch.arange(B, device=scores.device, dtype=torch.float32) + self.hist_n
        freq = (before + self.hist[None]) / n.clamp(min=1)[:, None]
        return scores - (self.lam * freq * self.content).to(scores.dtype)[:, None, :]


def content_mask(tok, device):
    import torch
    m = torch.zeros(len(tok), dtype=torch.float32)
    for i in range(len(tok)):
        t = tok.convert_ids_to_tokens(i)
        if not isinstance(t, str):
            continue
        w = t[1:] if t.startswith("▁") else t
        if (t.startswith("▁") or t[:1].isupper()) and w.isascii() and w.isalpha() and len(w) >= 3 and w.lower() not in STOP:
            m[i] = 1.0
    return m.to(device)


def start_canvases(tok, rows, seeds, rho, L, V, prefix_ids, rng):
    """B: per row, prefix + another seed problem (not in its prompt) with a fraction rho of tokens randomized + noise tail."""
    canv, src = [], []
    for r in rows:
        pool = [s for s in seeds if s["id"] not in r["seed_ids"]]
        s = random.Random(r["uid"]).choice(pool)
        ids = tok(s["question"], add_special_tokens=False)["input_ids"][: L - len(prefix_ids) - 8]
        ids = [rng.randrange(V) if rng.random() < rho else t for t in ids]
        c = list(prefix_ids) + ids
        canv.append(c + [rng.randrange(V) for _ in range(L - len(c))])
        src.append(s["id"])
    return canv, src


def load(batch_size):
    import torch
    from dgemma_chat import DGemmaChat
    llm = DGemmaChat(str(ROOT / "model" / "diffusiongemma-26B-A4B-it"), batch_size=batch_size)
    llm.model._denoising_step = types.MethodType(patched_step, llm.model)
    return llm


def run(llm, convs, args, rows, seeds, clean):
    import torch
    from transformers import LogitsProcessorList
    tok, model = llm.tok, llm.model
    gc = model.generation_config
    L, V = model.config.canvas_length, model.config.text_config.vocab_size
    CTRL.a_steps, CTRL.a_eb, CTRL.a_temp = args.a_steps, args.a_eb, args.a_temp
    CTRL.hold_stop = max(args.a_steps, args.c_steps if args.c_lam else 0)
    rng = random.Random(0)
    start, src = (start_canvases(tok, rows, seeds, args.b_rho, L, V, PREFIX_IDS(tok), rng) if args.b_rho is not None
                  else (None, None))
    content = content_mask(tok, "cuda") if (args.c_lam or args.a_steps) else None
    CTRL.a_content = content if (args.a_steps and args.a_content) else None
    hist = torch.zeros(len(tok), device="cuda") if args.c_lam else None
    hist_n = 0
    outs, t0 = [], time.time()
    for s in range(0, len(convs), args.batch_size):
        prompts = [llm.render(c) for c in convs[s:s + args.batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        CTRL.prompt_len = enc.input_ids.shape[1]
        kw = {}
        if start is not None:
            kw["decoder_input_ids"] = torch.tensor(start[s:s + args.batch_size], device="cuda")
        if args.c_lam:
            kw["logits_processor"] = LogitsProcessorList([Repulsion(args.c_lam, args.c_steps, content, hist, hist_n,
                                                                    CTRL.prompt_len, gc.max_denoising_steps)])
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=256, **kw)
        seqs = (gen.sequences if hasattr(gen, "sequences") else gen)[:, enc.input_ids.shape[1]:]
        for g in seqs:
            outs.append(clean(llm.clean(tok.decode(g, skip_special_tokens=False))))
        if args.c_lam:  # the batch's outputs join the history
            for g in seqs[:, :L]:
                row = torch.zeros(len(tok), device="cuda")
                row[g] = 1.0
                hist += row * content
            hist_n += len(seqs)
        print(f"[methods] {args.name}: {len(outs)}/{len(convs)} {time.time() - t0:.0f}s", flush=True)
    return outs, src, (time.time() - t0) / len(convs)


_PREFIX = None


def PREFIX_IDS(tok):
    """Tokens the stock sampler writes before the problem (the empty thinking block), measured by `trace`."""
    p = OUT / "trace_prefix.json"
    return json.load(open(p))["prefix_ids"] if p.exists() else []


KEYS = ("a_steps", "a_eb", "a_temp", "a_content", "b_rho", "c_lam", "c_steps")


def stage_gen(args):
    """--spec NAME:key=val,... (repeatable): every spec in one process, the model loaded once."""
    rows, convs, clean, seeds = prompts(args.n)
    OUT.mkdir(parents=True, exist_ok=True)
    specs = []
    for sp in args.spec or [f"{args.name}:"]:
        name, _, kv = sp.partition(":")
        a = argparse.Namespace(**vars(args))
        a.name = name
        for item in filter(None, kv.split(",")):
            k_, v_ = item.split("=")
            setattr(a, k_, int(v_) if k_ in ("a_steps", "c_steps", "a_content") else float(v_))
        a.path = Path(args.out) if args.out else OUT / f"{name}.jsonl"
        if len(read(a.path)) >= (1 if args.out else len(rows)):
            print(f"{name}: already there ({a.path})")
            continue
        if a.b_rho is not None and not (OUT / "trace_prefix.json").exists():
            raise SystemExit("run `trace` first: B needs the prefix the stock sampler writes")
        specs.append(a)
    if not specs:
        return
    llm = load(args.batch_size)
    for a in specs:
        outs, src, sec = run(llm, convs, a, rows, seeds, clean)
        params = {k: getattr(a, k) for k in KEYS}
        recs = [{"uid": r["uid"], "seed_ids": r["seed_ids"], "question": o, "method": a.name, "params": params,
                 "source_seed": src[i] if src else None, "seconds": round(sec, 2), "generator": "dgemma"}
                for i, (r, o) in enumerate(zip(rows, outs))]
        if args.out:  # training data (baselines_gen.py labels it): drop empty, duplicate and seed-copy questions
            seen = {s["question"].strip().lower() for s in seeds}
            kept = []
            for r in recs:
                key = r["question"].strip().lower()
                if r["question"] and key not in seen:
                    seen.add(key)
                    kept.append(r)
            print(f"[methods] {a.name}: {len(kept)} of {len(recs)} unique and new", flush=True)
            recs = kept
            a.path.parent.mkdir(parents=True, exist_ok=True)
        with open(a.path, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[methods] {a.name} done: {sec:.1f}s per problem {params} -> {a.path}", flush=True)


def stage_trace(args):
    """Default sampler on 16 prompts through the patched step: when does each output token get committed?"""
    rows, convs, clean, seeds = prompts(16)
    llm = load(16)
    tok = llm.tok
    CTRL.trace = []
    args.batch_size, args.name = 16, args.name or "trace"   # A / B / C flags as given (default: stock sampler)
    outs, _, sec = run(llm, convs, args, rows, seeds, clean)
    tr = CTRL.trace
    json.dump({"outs": outs, "trace": tr}, open(OUT / f"trace_{args.name}.json", "w"))
    if args.a_steps:  # A: did hot exploration change committed tokens, and did those changes survive the repair?
        last_ = [next((i - 1 for i, t in enumerate(tr) if t["done"][b]), len(tr) - 1) for b in range(16)]
        flips = survived = 0
        for b in range(16):
            fin = tr[last_[b]]["argmax"][b]
            for pos in range(4, 40):
                for i in range(min(args.a_steps, last_[b] + 1)):
                    t = tr[i]
                    if t["acc"][b][pos] and t["next"][b][pos] != t["argmax"][b][pos]:  # a hot pick, not the mode
                        flips += 1
                        survived += fin[pos] == t["next"][b][pos]
                        break
        print(f"A: positions 4-39 where exploration committed a non-argmax token: {flips} "
              f"({flips / 16:.1f} per problem); kept in the final text: {survived} ({survived / max(1, flips):.0%})")
        for b in range(4):
            print(f"  row {b}: canvas 4-12 after step 0: {tok.decode(tr[0]['next'][b][4:12])!r} -> final: {outs[b][:70]!r}")
        return
    # a row's own last step: the step before the one where it is first marked done
    last = [next((i - 1 for i, t in enumerate(tr) if t["done"][b]), len(tr) - 1) for b in range(16)]
    final = [tr[last[b]]["argmax"][b] for b in range(16)]
    print(f"steps used per row: {[l + 1 for l in last]}  ({sec:.1f}s per problem)")
    print("accepted per step (row 0):", [t["n_acc"][0] for t in tr[:last[0] + 1]])
    print("canvas starts:", collections.Counter(tok.decode(f[:6]) for f in final).most_common(3))
    for b in range(4):
        print(f"\n--- row {b}: {outs[b][:160]}")
        f = final[b]
        for pos in range(min(24, len(f))):
            # committed at step i: from the canvas after step i on, this position holds its final token
            commit = next((i for i in range(last[b] + 1)
                           if all(tr[j]["next"][b][pos] == f[pos] for j in range(i, last[b] + 1))), None)
            e = None if commit is None else round(tr[commit]["ent"][b][pos], 3)
            print(f"  pos {pos:2d} {tok.decode([f[pos]])!r:14s} committed at step {commit}, entropy then {e}"
                  f" | argmax at steps 0/2/5: {[tok.decode([tr[i]['argmax'][b][pos]]) for i in (0, 2, 5) if i <= last[b]]}")
    # store the common prefix (thinking block) for B
    pre = final[0]
    n = 0
    for n in range(40):
        if any(f[n] != pre[n] for f in final):
            break
    prefix = pre[:n]
    print("\ncommon prefix:", repr(tok.decode(prefix)), prefix)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"prefix_ids": prefix, "prefix": tok.decode(prefix)}, open(OUT / "trace_prefix.json", "w"))


TOPIC = re.compile(r"\b(bak\w*|cupcake\w*|cookie\w*|muffin\w*|bakery|pies?|cake\w*|bread)\b", re.I)


def well_formed(q):
    w = q.split()
    return ("?" in q and len(re.findall(r"\d", q)) >= 2 and 12 <= len(w) <= 150
            and sum(c.isascii() for c in q) / max(1, len(q)) > 0.97 and not re.search(r"<[^>]{0,20}>|Example \d", q))


def stage_report(args):
    import numpy as np, pandas as pd
    from sentence_transformers import SentenceTransformer
    n = args.n
    uids = [r["uid"] for r in read(REF_DLLM)[:n]]
    ar = {r["uid"]: r for r in read(REF_AR)}
    cols = {"dLLM default": {r["uid"]: r for r in read(REF_DLLM)[:n]}, "AR (Gemma 4) T1.0": ar}
    for p in sorted((ROOT / "data/synth/probe_sampler/gsm8k").glob("*.jsonl")):
        cols[("AR " if p.stem.startswith("ar_") else "dLLM ") + p.stem.replace("ar_", "")] = {r["uid"]: r for r in read(p)}
    for p in sorted((Path(args.dir) if args.dir else OUT).glob("*.jsonl")):
        cols[p.stem] = {r["uid"]: r for r in read(p)}
    cols = {k: v for k, v in cols.items() if all(u in v for u in uids)}
    if args.only:
        keep = set(args.only.split(","))
        cols = {k: v for k, v in cols.items() if k in keep or k == "dLLM default"}
    seeds = read(ROOT / "data/seeds/gsm8k.jsonl")
    seedq = {s["question"].strip() for s in seeds}
    held = [q for q in pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet").question if q.strip() not in seedq]
    random.Random(0).shuffle(held)
    real = held[2000:2000 + len(uids)]
    held_pool = held[4000:]  # a third real sample, for the real-vs-generated classifier
    held = held[:1319]
    model = SentenceTransformer(str(ROOT / "model" / "all-mpnet-base-v2"), device="cpu")
    enc = lambda xs: model.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    Eh, Es = enc(held), enc([s["question"] for s in seeds])
    sidx = {s["id"]: i for i, s in enumerate(seeds)}
    print(f"n = {len(uids)} paired prompts; realism = mean similarity to the nearest of {len(held)} held-out GSM8K train problems\n")
    print("realism is NOT a quality score: prototypical problems score high (real GSM8K < collapsed sets). "
          "coverage = share of the held-out problems with a generated problem within cosine 0.6 (same n for every row)\n")
    print("real AUC = how well a logistic regression on the embeddings tells the set from real GSM8K problems "
          "(5-fold CV against another held-out real sample of the same size; 0.5 = indistinguishable)\n")
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    Er = enc(held_auc := held_pool[:len(uids)])

    def real_auc(E):
        X = np.vstack([E, Er]); y = np.r_[np.ones(len(E)), np.zeros(len(Er))]
        return cross_val_score(LogisticRegression(C=1.0, max_iter=2000), X, y, cv=5, scoring="roc_auc").mean()
    print("| method | well-formed | Vendi | pairwise dist | top opening | baking | distinct-3 | coverage | realism "
          "| real AUC | twin >0.9 | twin >0.8 | nearest seed | near-dup seed (>0.8) | sim to B source | words | s/problem |\n" + "|---" * 17 + "|")
    rows_out = {}
    for name, d in list(cols.items()) + [("real GSM8K", None)]:
        qs = [d[u]["question"] for u in uids] if d else real
        E = enc(qs)
        S = E @ E.T
        iu = np.triu_indices(len(E), 1)
        ev = np.linalg.eigvalsh(S / len(E))
        ev = ev[ev > 1e-12]
        vendi = float(np.exp(-(ev * np.log(ev)).sum()))
        grams = [g for q in qs for g in (lambda w: list(zip(w, w[1:], w[2:])))(re.findall(r"\w+", q.lower()))]
        top = collections.Counter(" ".join(q.lower().split()[:3]) for q in qs).most_common(1)[0][1]
        near = (E @ Eh.T).max(1)
        ns = (E @ Es.T).max(1)
        S2 = S.copy(); np.fill_diagonal(S2, -1); twin = S2.max(1)  # a near-twin inside the same set
        srcsim = "-"
        if d and d[uids[0]].get("source_seed"):
            srcsim = f"{np.mean([float(E[i] @ Es[sidx[d[u]['source_seed']]]) for i, u in enumerate(uids)]):.3f}"
        sec = d[uids[0]].get("seconds", "-") if d else "-"
        print(f"| {name} | {np.mean([well_formed(q) for q in qs]):.2f} | {vendi:.1f} | {1 - S[iu].mean():.3f} | {top / len(qs):.2f} | "
              f"{np.mean([bool(TOPIC.search(q)) for q in qs]):.2f} | {len(set(grams)) / max(1, len(grams)):.3f} | "
              f"{((Eh @ E.T).max(1) > 0.6).mean():.3f} | {near.mean():.3f} | {real_auc(E):.2f} | {np.mean(twin > 0.9):.2f} | {np.mean(twin > 0.8):.2f} | {ns.mean():.3f} | {np.mean(ns > 0.8):.2f} | {srcsim} | "
              f"{int(np.median([len(q.split()) for q in qs]))} | {sec} |")
    if args.show:
        rng = random.Random(1)
        pick = rng.sample(uids, args.show)
        for name, d in cols.items():
            print(f"\n--- {name} ---")
            for u in pick:
                print("  *", d[u]["question"].replace("\n", " ")[:330])


ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["gen", "trace", "report"])
ap.add_argument("--name", default="")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--a-steps", type=int, default=0, help="A: exploration steps (0 = off)")
ap.add_argument("--a-eb", type=float, default=0.1, help="A: entropy budget per step while exploring")
ap.add_argument("--a-temp", type=float, default=1.0, help="A: sampling temperature while exploring (top 40)")
ap.add_argument("--a-content", type=int, default=1, help="A: 1 = hot only where the current guess is a content word")
ap.add_argument("--b-rho", type=float, default=None, help="B: fraction of the source problem's tokens randomized")
ap.add_argument("--c-lam", type=float, default=0.0, help="C: repulsion strength in logits (0 = off)")
ap.add_argument("--c-steps", type=int, default=12, help="C: steps with repulsion")
ap.add_argument("--show", type=int, default=0)
ap.add_argument("--dir", default="", help="report: read methods from this dir instead of data/synth/probe_methods/gsm8k")
ap.add_argument("--only", default="", help="report: comma-separated method names to show (plus the references)")
ap.add_argument("--spec", action="append", help="gen: NAME:key=val,... e.g. A1:a_steps=6,a_eb=1,a_temp=1.5 (repeatable)")
ap.add_argument("--out", default="", help="gen (one spec): write training questions here, deduplicated (aug_* questions.jsonl format)")
args = ap.parse_args()
{"gen": stage_gen, "trace": stage_trace, "report": stage_report}[args.stage](args)
