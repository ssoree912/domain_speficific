"""Gemma 4 26B-A4B-it (AR) behind HFChat's interface: the AR generator and the common checker / labeler.

Runs in the diffgemma env (transformers >= 5.8). Greedy unless ``do_sample``; sampled calls use the
model's own generation_config (its published defaults), not the caller's kwargs, just as DGemmaChat
always uses DiffusionGemma's card sampler: each generator runs on its own official settings.
Thinking stays off; the empty thinking block the template may emit is cut.

    llm = GemmaChat("model/gemma-4-26B-A4B-it")
    outs = llm.chat([[{"role": "user", "content": "..."}]], max_new_tokens=512)                 # greedy
    outs = llm.chat(convs, max_new_tokens=512, do_sample=True)                                  # sampled
"""

from __future__ import annotations

import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

_THOUGHT = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)


class GemmaChat:
    def __init__(self, path: str, batch_size: int = 16):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
        self.gen_cfg = GenerationConfig.from_pretrained(path)
        self.batch_size = batch_size
        self.name = f"gemma4:{path}"
        eos = self.gen_cfg.eos_token_id
        self.stop_ids = sorted(set(eos if isinstance(eos, list) else [eos]) | {self.tok.convert_tokens_to_ids("<turn|>")})

    def render(self, conversation, assistant_prefix=""):
        return self.tok.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True) + assistant_prefix

    def clean(self, text: str) -> str:
        text = _THOUGHT.sub("", text, count=1)
        for t in self.tok.all_special_tokens + ["<|channel>", "<channel|>", "<turn|>"]:
            text = text.replace(t, "")
        return text.strip()

    def sampling(self, do_sample):
        if not do_sample:
            return dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        c = self.gen_cfg
        return dict(do_sample=True, temperature=c.temperature, top_p=c.top_p, top_k=c.top_k)

    def chat(self, conversations, max_new_tokens=512, assistant_prefix="", do_sample=False, **unused_sampling):
        if isinstance(assistant_prefix, str):
            assistant_prefix = [assistant_prefix] * len(conversations)
        prompts = [self.render(c, p) for c, p in zip(conversations, assistant_prefix)]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        t0, n_tok = time.time(), 0
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, eos_token_id=self.stop_ids,
                                          pad_token_id=self.tok.pad_token_id, **self.sampling(do_sample))
            for i, g in zip(idx, gen[:, enc.input_ids.shape[1]:]):
                n_tok += int((g != self.tok.pad_token_id).sum())
                out[i] = self.clean(self.tok.decode(g, skip_special_tokens=False))
        dt = time.time() - t0
        print(f"[gemma4] rows={len(prompts)} cap={max_new_tokens} sample={do_sample} {dt:.0f}s "
              f"{n_tok / max(dt, 1e-9):.0f} tok/s", flush=True)
        return out
