"""B canvas without semi-AR blocks (docs/LLADA_ONLY_PLAN.md 10절): the whole 128-token canvas denoised at once
(block = 128, 64 steps) and a 2-block middle ground (block = 64), no guidance, on the 128 probe prompts. Checks whether
LLaDA-Instruct keeps its quality without the left-to-right blocks when the B canvas anchors it (the EOS-padding issue
the LLaDA authors cite for recommending semi-AR decoding), before any whole-canvas guidance is built on it.

  future-dllm python scripts/probes/bidir_probe.py [--batch-size 16]
Output: data/synth/probe_methods/gsm8k/llada_B2bi.jsonl (1 block), llada_B2b64.jsonl (2 blocks); same record format as llada_B2.
"""
from __future__ import annotations

import argparse, json, sys, types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/synth/probe_methods/gsm8k"


def load_module(rel, split_at):
    src = (ROOT / rel).read_text().split(split_at)[0]
    m = types.ModuleType(Path(rel).stem); m.__file__ = str(ROOT / rel)
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--model", default=str(ROOT / "model/LLaDA-8B-Instruct"))
    args = ap.parse_args()
    M = load_module("scripts/probes/llada_diversity_methods.py", "\ndef main()")
    rows, convs, clean, seeds = M.prompts(args.n)
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    for name, block in (("llada_B2bi", 128), ("llada_B2b64", 64)):
        path = OUT / f"{name}.jsonl"
        if path.exists() and len(M.read(path)) >= len(rows):
            print(f"{name}: already there"); continue
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        a = argparse.Namespace(name=name, temp=1.0, b_rho=0.85, c_lam=0.0, batch_size=args.batch_size, bridge=0, edge_rho=0.5,
                               open_tokens=8, release=0.0, mat=0, seed_prompt=0, skel=0, skel_keep=1.0, mplan=0, hard=0)
        outs, src, sec = M.generate(llm, convs, rows, seeds, a, gen_length=128, block=block, steps=64)
        with open(path, "w") as fh:
            for i, (r, o) in enumerate(zip(rows, outs)):
                fh.write(json.dumps({"uid": r["uid"], "seed_ids": r["seed_ids"], "question": M.unecho(clean(o)), "method": name,
                                     "params": {"temp": 1.0, "b_rho": 0.85, "c_lam": 0.0, "block": block, "steps": 64},
                                     "source_seed": src[i], "seconds": round(sec, 2), "generator": "llada"}, ensure_ascii=False) + "\n")
        print(f"[bidir] {name} done: {sec:.1f}s per problem -> {path}", flush=True)


main()
