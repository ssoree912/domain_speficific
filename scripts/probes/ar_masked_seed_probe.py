"""AR control for method B of dllm_diversity_methods.py (docs/DLLM_SKELETON.md 10).

B gives DiffusionGemma's canvas another seed problem with a fraction rho of its tokens noised. The AR model
(Gemma 4, its default sampling T 1.0 / top-p 0.95 / top-k 64) gets the same information as text: the same Naive
prompt, plus the same source seed with the same fraction of its words replaced by ___, as a starting point.
If AR matches B's diversity this way, B's gain is the extra seed, not the diffusion canvas.

  ~/.conda/envs/diffgemma/bin/python scripts/probes/ar_masked_seed_probe.py --name AR_B1 --rho 0.6
Output: data/synth/probe_methods/gsm8k/<name>.jsonl (read by dllm_diversity_methods.py report)."""
import argparse, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data" / "synth" / "probe_methods" / "gsm8k"
_M = {"__file__": str(ROOT / "scripts/probes/dllm_diversity_methods.py")}
exec((ROOT / "scripts/probes/dllm_diversity_methods.py").read_text().split("\nap = argparse.ArgumentParser()")[0], _M)

TAIL = ("Starting point (a problem with some words hidden as ___):\n{masked}\n\n"
        "Write one new grade-school math word problem in the same style and of similar difficulty, built from the "
        "starting point: keep what fits and fill in the hidden parts with your own content. It must state every "
        "number it needs and have a single numeric answer.\nOutput only the problem.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="AR_B1")
    ap.add_argument("--rho", type=float, default=0.6)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--lm", choices=["gemma4", "qwen"], default="gemma4",
                    help="qwen: Qwen2.5-7B-Instruct, the AR model of LLaDA's size (its generation_config sampling)")
    args = ap.parse_args()
    rows, convs, clean, seeds = _M["prompts"](args.n)
    rng = random.Random(0)
    new, src = [], []
    for r, c in zip(rows, convs):
        s = random.Random(r["uid"]).choice([q for q in seeds if q["id"] not in r["seed_ids"]])  # same source as B
        masked = " ".join("___" if rng.random() < args.rho else w for w in s["question"].split())
        head = c[0]["content"].split("\n\nWrite one new")[0]
        new.append([{"role": "user", "content": head + "\n\n" + TAIL.format(masked=masked)}])
        src.append(s["id"])
    print(new[0][0]["content"][-700:], flush=True)
    if args.lm == "qwen":
        from llm import HFChat
        llm = HFChat(str(ROOT / "model" / "Qwen2.5-7B-Instruct"), batch_size=16)
    else:
        from gemma_chat import GemmaChat
        llm = GemmaChat(str(ROOT / "model" / "gemma-4-26B-A4B-it"), batch_size=16)
    t0 = time.time()
    outs = llm.chat(new, max_new_tokens=256, do_sample=True)
    sec = (time.time() - t0) / len(new)
    with open(OUT / f"{args.name}.jsonl", "w") as fh:
        for r, o, s in zip(rows, outs, src):
            fh.write(json.dumps({"uid": r["uid"], "seed_ids": r["seed_ids"], "question": clean(o), "method": args.name,
                                 "params": {"rho": args.rho, "lm": args.lm}, "source_seed": s,
                                 "seconds": round(sec, 2)}, ensure_ascii=False) + "\n")
    print(f"[ar_b] {args.name} done: {sec:.1f}s per problem", flush=True)


main()
