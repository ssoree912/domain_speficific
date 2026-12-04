"""Is there a diversity knob in DiffusionGemma's sampler, and where is AR's frontier?

Same Naive prompts as data/synth/aug_naive (uid -> the same three seed examples), so every setting is paired with
the existing default-sampler outputs (dLLM: aug_naive, AR: aug_naive_ar). Only the sampler changes.

  gen     ~/.conda/envs/diffgemma/bin/python scripts/probes/sampler_diversity_probe.py gen --lm dgemma --settings t1.2 t1.6
          ~/.conda/envs/diffgemma/bin/python scripts/probes/sampler_diversity_probe.py gen --lm gemma4 --settings ar_T1.3
  report  /root/.venvs/embed/bin/python scripts/probes/sampler_diversity_probe.py report        (CPU)

DiffusionGemma's sampler (transformers generation_diffusion_gemma.py): the canvas starts as uniform random tokens;
each step samples every position at temperature t_min + (t_max - t_min) * steps_left / max_steps, accepts the
lowest-entropy positions (all whose entropies sum to <= entropy_bound, plus one more), renoises the rest, and the
output is the ARGMAX canvas of the last step (stop: argmax unchanged and mean entropy < 0.005). Defaults
0.8 -> 0.4, entropy_bound 0.1, 48 steps. The knobs here are those three; accepted positions are recomputed every
step, so an early high-temperature choice can still be dropped later.

Output: data/synth/probe_sampler/gsm8k/<setting>.jsonl (uid, seed_ids, question, setting, params, seconds)."""
import argparse, collections, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data" / "synth" / "probe_sampler" / "gsm8k"
REF_DLLM = ROOT / "data/synth/aug_naive/gsm8k/n1000/questions.jsonl"      # default sampler, same prompts
REF_AR = ROOT / "data/synth/aug_naive_ar/gsm8k/n500/questions.jsonl"      # Gemma 4 defaults (T 1.0 / 0.95 / 64)

# DiffusionGemma: t_max, t_min, entropy_bound, max_denoising_steps
DG = {"t1.2": (1.2, 0.4, 0.1, 48), "t1.6": (1.6, 0.4, 0.1, 48), "t2.4": (2.4, 0.4, 0.1, 48),
      "t1.6_eb0.5": (1.6, 0.4, 0.5, 48), "eb0.5": (0.8, 0.4, 0.5, 48), "t1.2_min0.8": (1.2, 0.8, 0.1, 48)}
# Gemma 4 (AR): temperature (top-p 0.95 / top-k 64 as published)
AR = {"ar_T1.3": 1.3, "ar_T1.6": 1.6, "ar_T2.0": 2.0}


def read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def prompts(n):
    bg = {"__file__": str(ROOT / "scripts/baselines_gen.py")}
    exec((ROOT / "scripts/baselines_gen.py").read_text().split("\ndef main()")[0], bg)  # NAIVE, clean
    seeds = {s["id"]: s for s in read(ROOT / "data/seeds/gsm8k.jsonl")}
    rows = read(REF_DLLM)[:n]
    convs = [[{"role": "user", "content": bg["NAIVE"].format(examples="\n\n".join(
        f"Example {k + 1}: {seeds[i]['question']}" for k, i in enumerate(r["seed_ids"])))}] for r in rows]
    return rows, convs, bg["clean"]


def stage_gen(args):
    rows, convs, clean = prompts(args.n)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [s for s in args.settings if len(read(OUT / f"{s}.jsonl")) < len(rows)]
    if not todo:
        return print("gen: every setting is already there")
    if args.lm == "dgemma":
        from dgemma_chat import DGemmaChat
        from transformers.models.diffusion_gemma.generation_diffusion_gemma import EntropyBoundSamplerConfig
        llm = DGemmaChat(str(ROOT / "model" / "diffusiongemma-26B-A4B-it"), batch_size=args.batch_size)
        gc, prep, said = llm.model.generation_config, llm.model._prepare_logits_processor, set()

        def spy(generation_config, logits_processor=None):  # what generate() really runs with
            key = (generation_config.t_max, generation_config.t_min, generation_config.sampler_config.entropy_bound,
                   generation_config.max_denoising_steps)
            if key not in said:
                said.add(key)
                print(f"[probe] in generate: t_max={key[0]} t_min={key[1]} entropy_bound={key[2]} steps={key[3]}", flush=True)
            return prep(generation_config, logits_processor)
        llm.model._prepare_logits_processor = spy
    else:
        from gemma_chat import GemmaChat
        llm = GemmaChat(str(ROOT / "model" / "gemma-4-26B-A4B-it"), batch_size=args.batch_size)
    for s in todo:
        if args.lm == "dgemma":
            t_max, t_min, eb, steps = DG[s]
            gc.t_max, gc.t_min, gc.max_denoising_steps = t_max, t_min, steps
            gc.sampler_config = EntropyBoundSamplerConfig(entropy_bound=eb)
            for a in ("_compiled_accept_canvas", "_compiled_renoise_canvas"):  # compiled once, bound to the first
                if hasattr(llm.model, a):                                      # sampler object: its entropy_bound
                    delattr(llm.model, a)                                      # would stay
            params = {"t_max": t_max, "t_min": t_min, "entropy_bound": eb, "max_denoising_steps": steps}
        else:
            llm.gen_cfg.temperature = AR[s]
            params = {"temperature": AR[s], "top_p": llm.gen_cfg.top_p, "top_k": llm.gen_cfg.top_k}
        t0 = time.time()
        outs = llm.chat(convs, max_new_tokens=256, do_sample=True)
        dt = time.time() - t0
        with open(OUT / f"{s}.jsonl", "w") as fh:
            for r, o in zip(rows, outs):
                fh.write(json.dumps({"uid": r["uid"], "seed_ids": r["seed_ids"], "question": clean(o), "setting": s,
                                     "params": params, "seconds": round(dt / len(rows), 2)}, ensure_ascii=False) + "\n")
        print(f"[probe] {s}: {len(rows)} problems, {dt:.0f}s ({dt / len(rows):.1f}s each) {params}", flush=True)


TOPIC = re.compile(r"\b(bak\w*|cupcake\w*|cookie\w*|muffin\w*|bakery|pies?|cake\w*|bread)\b", re.I)


def well_formed(q):
    w = q.split()
    return ("?" in q and len(re.findall(r"\d", q)) >= 2 and 12 <= len(w) <= 150
            and sum(c.isascii() for c in q) / max(1, len(q)) > 0.97 and not re.search(r"<[^>]{0,20}>|Example \d", q))


def stage_report(args):
    import numpy as np, pandas as pd
    from sentence_transformers import SentenceTransformer
    sets = {}
    for p in sorted(OUT.glob("*.jsonl")):
        rows = read(p)
        sets[p.stem] = {r["uid"]: r for r in rows}
    n = min([len(v) for v in sets.values()] + [args.n])
    uids = [r["uid"] for r in read(REF_DLLM)[:n]]
    ref_ar = {r["uid"]: r for r in read(REF_AR)}
    uids = [u for u in uids if u in ref_ar and all(u in v for v in sets.values())]
    cols = {"dLLM default": [r["question"] for r in read(REF_DLLM)[:n] if r["uid"] in set(uids)],
            "AR T1.0": [ref_ar[u]["question"] for u in uids]}
    for name, v in sets.items():
        cols[("AR " if name.startswith("ar_") else "dLLM ") + name.replace("ar_", "")] = [v[u]["question"] for u in uids]
    secs = {("AR " if k.startswith("ar_") else "dLLM ") + k.replace("ar_", ""): next(iter(v.values()))["seconds"] for k, v in sets.items()}
    seedq = {s["question"].strip() for s in read(ROOT / "data/seeds/gsm8k.jsonl")}
    held = [q for q in pd.read_parquet(ROOT / "data/train/gsm8k/train.parquet").question if q.strip() not in seedq]
    import random
    random.Random(0).shuffle(held)
    cols["real GSM8K"] = held[2000:2000 + len(uids)]
    held = held[:1319]  # reference sample of the target distribution (train, not test: no test leakage in tuning)
    model = SentenceTransformer(str(ROOT / "model" / "all-mpnet-base-v2"), device="cpu")
    enc = lambda xs: model.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    Eh = enc(held)
    print(f"n = {len(uids)} paired prompts; realism / coverage against {len(held)} held-out GSM8K train problems\n")
    print("| setting | well-formed | pairwise dist | Vendi | top opening | baking topic | distinct-3 | realism | "
          "far (<0.4) | coverage | words | s/problem |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, qs in cols.items():
        E = enc(qs)
        S = E @ E.T
        iu = np.triu_indices(len(E), 1)
        ev = np.linalg.eigvalsh(S / len(E))
        ev = ev[ev > 1e-12]
        vendi = float(np.exp(-(ev * np.log(ev)).sum()))  # effective number of distinct problems
        grams = [g for q in qs for g in (lambda w: list(zip(w, w[1:], w[2:])))(re.findall(r"\w+", q.lower()))]
        top = collections.Counter(" ".join(q.lower().split()[:3]) for q in qs).most_common(1)[0][1]
        near = (E @ Eh.T).max(1)
        cov = ((Eh @ E.T).max(1) > 0.6).mean()
        print(f"| {name} | {np.mean([well_formed(q) for q in qs]):.2f} | {1 - S[iu].mean():.3f} | {vendi:.1f} | "
              f"{top / len(qs):.2f} | {np.mean([bool(TOPIC.search(q)) for q in qs]):.2f} | {len(set(grams)) / max(1, len(grams)):.3f} | "
              f"{near.mean():.3f} | {np.mean(near < 0.4):.2f} | {cov:.3f} | {int(np.median([len(q.split()) for q in qs]))} | "
              f"{secs.get(name, '-')} |")
    if args.show:
        rng = random.Random(1)
        for name, qs in cols.items():
            print(f"\n--- {name} ---")
            for q in rng.sample(qs, min(args.show, len(qs))):
                print("  *", q.replace("\n", " ")[:400])


ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["gen", "report"])
ap.add_argument("--lm", choices=["dgemma", "gemma4"], default="dgemma")
ap.add_argument("--settings", nargs="+", default=[])
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--show", type=int, default=0, help="report: print this many random problems per setting")
args = ap.parse_args()
{"gen": stage_gen, "report": stage_report}[args.stage](args)
