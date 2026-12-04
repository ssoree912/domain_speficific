"""DiffusionGemma (block-autoregressive text diffusion) behind HFChat's interface.

The prompt is encoded once into a KV cache; the decoder denoises 256-token canvases one after
another (each at most 48 steps, stopping early when confident), so ``max_new_tokens`` is a cap,
as for an AR model, not a fixed canvas length as for Dream. Needs transformers >= 5.8, so it
runs in its own env (~/.conda/envs/diffgemma), not future-dllm (Dream pins 4.46.2).

There is no greedy mode: every call uses the model card's sampler (entropy-bounded denoising,
temperature 0.8 -> 0.4). ``do_sample`` / temperature kwargs from AR call sites are ignored.
The empty thinking block the template emits (<|channel>thought ... <channel|>) is cut.

    llm = DGemmaChat("model/diffusiongemma-26B-A4B-it")
    outs = llm.chat([[{"role": "user", "content": "..."}]], max_new_tokens=512)

Anchors (``anchors``: one {canvas offset: text} per row, all inside the first 256-token canvas):
this sampler starts from random tokens and renoises every non-accepted position at each step,
and the canvas it keeps is the argmax of the last step, so writing anchors into the canvas once
(as for Dream) does not hold them. Instead AnchorProcessor rewrites the first canvas's logits at
every step: an anchor position allows only its token (so argmax, sample and entropy acceptance
all give it), EOS / pad are banned before the end of the last anchor (EOS there would pad away
the anchors after it), EOS is forced right after the last anchor (the reply ends with it, as on
Dream's canvas), and ``ban`` substrings plus the thinking-channel tokens are banned everywhere.
"""

from __future__ import annotations

import re
import time

import torch
from transformers import AutoTokenizer, DiffusionGemmaForBlockDiffusion

_THOUGHT = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)
_NEG = -1e4
# Tokenizing an anchor alone treats its leading whitespace as sequence-initial; a throwaway prefix
# is prepended and its tokens dropped (as in dream_chat).
_ANCHOR_PREFIXES = (".", "\n", " ", "a")


class AnchorProcessor:
    """Logits processor for the first canvas of one batch (see the module docstring)."""

    def __init__(self, spans, prompt_len, canvas_len, vocab, eos_ids, ban_ids, device):
        B = len(spans)
        self.prompt_len = prompt_len
        self.force = torch.full((B, canvas_len), -1, dtype=torch.long, device=device)
        self.no_eos = torch.zeros((B, canvas_len), dtype=torch.bool, device=device)
        for r, sp in enumerate(spans):
            end = 0
            for off, ids in sp:
                self.force[r, off:off + len(ids)] = torch.tensor(ids, device=device)
                end = off + len(ids)
            if sp:
                self.no_eos[r, :end] = True
                if end < canvas_len:
                    self.force[r, end] = eos_ids[0]
        self.eos = torch.tensor(eos_ids, device=device)
        self.ban = torch.tensor(ban_ids, device=device, dtype=torch.long)

    def __call__(self, input_ids, scores, cur_step):
        if input_ids.shape[1] != self.prompt_len:  # a later canvas: anchors live in the first one
            return scores
        scores = scores.clone()
        if len(self.ban):
            scores[:, :, self.ban] = _NEG
        eos_cols = scores[:, :, self.eos]
        scores[:, :, self.eos] = torch.where(self.no_eos[:, :, None], torch.full_like(eos_cols, _NEG), eos_cols)
        pos = self.force >= 0
        if pos.any():
            forced = torch.full_like(scores[pos], _NEG)
            forced.scatter_(-1, self.force[pos][:, None], 0.0)
            scores[pos] = forced
        return scores


class DGemmaChat:
    def __init__(self, path: str, batch_size: int = 16):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        self.model = DiffusionGemmaForBlockDiffusion.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cuda").eval()
        self.batch_size = batch_size
        self.name = f"dgemma:{path}"
        self.canvas_len = self.model.config.canvas_length
        self.eos_ids = [self.tok.eos_token_id] + [i for i in (106, 50) if i != self.tok.eos_token_id] + [self.tok.pad_token_id]
        self._ban_cache = {}

    def anchor_ids(self, text: str) -> list[int]:
        for prefix in _ANCHOR_PREFIXES:
            n = len(self.tok(prefix, add_special_tokens=False)["input_ids"])
            ids = self.tok(prefix + text, add_special_tokens=False)["input_ids"][n:]
            if self.tok.decode(ids) == text:
                return ids
        raise ValueError(f"cannot tokenize anchor {text!r} losslessly")

    def banned_ids(self, substrings) -> list[int]:
        """Ids whose text contains any of ``substrings``, plus the thinking-channel tokens."""
        key = tuple(substrings or ())
        if key not in self._ban_cache:
            ids = {self.tok.convert_tokens_to_ids(t) for t in ("<|channel>", "<channel|>")}
            if key:
                ids |= {i for i in range(len(self.tok)) if any(s in self.tok.decode([i]) for s in key)}
            self._ban_cache[key] = sorted(ids)
        return self._ban_cache[key]

    def _spans(self, anchors):
        spans, end = [], 0
        for off, text in sorted(anchors.items()):
            ids = self.anchor_ids(text)
            if off < end or off + len(ids) >= self.canvas_len:
                raise ValueError(f"anchor {text!r} at {off} overlaps or leaves no room for EOS in {self.canvas_len}")
            spans.append((off, ids))
            end = off + len(ids)
        return spans

    def render(self, conversation, assistant_prefix=""):
        return self.tok.apply_chat_template(conversation, tokenize=False,
                                            add_generation_prompt=True) + assistant_prefix

    def clean(self, text: str) -> str:
        """``text`` is decoded with special tokens: cut the thinking block, then drop the rest."""
        text = _THOUGHT.sub("", text, count=1)
        for t in self.tok.all_special_tokens + ["<|channel>", "<channel|>", "<turn|>"]:
            text = text.replace(t, "")
        return text.strip()

    def chat(self, conversations, max_new_tokens=512, assistant_prefix="", anchors=None, ban=None, **unused_sampling):
        if isinstance(assistant_prefix, str):
            assistant_prefix = [assistant_prefix] * len(conversations)
        prompts = [self.render(c, p) for c, p in zip(conversations, assistant_prefix)]
        if isinstance(anchors, dict):
            anchors = [anchors] * len(conversations)
        spans = [self._spans(a) for a in anchors] if anchors else None
        ban_ids = self.banned_ids(ban) if (anchors or ban) else []
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        self.last_canvas_ids = [None] * len(prompts)  # first-canvas token ids per row (to read anchored spans back)
        t0, n_tok, blocks = time.time(), 0, []
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
            extra = {}
            if spans is not None or ban_ids:
                from transformers import LogitsProcessorList
                proc = AnchorProcessor([spans[i] for i in idx] if spans else [[] for _ in idx], enc.input_ids.shape[1],
                                       self.canvas_len, len(self.tok), self.eos_ids, ban_ids, enc.input_ids.device)
                extra["logits_processor"] = LogitsProcessorList([proc])
            with torch.inference_mode():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, **extra)
            seqs = gen.sequences if hasattr(gen, "sequences") else gen
            blocks.append((seqs.shape[1] - enc.input_ids.shape[1]) // self.model.config.canvas_length)
            for i, g in zip(idx, seqs[:, enc.input_ids.shape[1]:]):
                self.last_canvas_ids[i] = g[:self.canvas_len].tolist()
                n_tok += int((g != self.tok.pad_token_id).sum())
                out[i] = self.clean(self.tok.decode(g, skip_special_tokens=False))
        dt = time.time() - t0
        # blocks: canvases each batch ran (a batch runs until its longest row ends; finished rows are pad)
        print(f"[dgemma] rows={len(prompts)} cap={max_new_tokens} {dt:.0f}s {n_tok / max(dt, 1e-9):.0f} tok/s "
              f"blocks/batch={blocks}", flush=True)
        return out
