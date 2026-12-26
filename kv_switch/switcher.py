"""Chat with a small model, then switch to a bigger one mid-conversation without re-reading the history."""
from __future__ import annotations

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .maps import check_compatible, load_maps, translate_cache


def _sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


class Switcher:
    """Keeps one conversation (as tokens) and the active model's KV cache.

    s = Switcher("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", maps="maps/qwen3-0.6b_to_1.7b.pt")
    s.chat("...")            # answered by the small model
    s.switch()               # translate the cache; the big model continues without re-reading
    s.chat("...")            # answered by the big model
    """

    def __init__(self, small: str, big: str, maps, device: str | None = None, dtype=torch.bfloat16, system: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(big)
        self.small = AutoModelForCausalLM.from_pretrained(small, dtype=dtype).to(self.device).eval()
        self.big = AutoModelForCausalLM.from_pretrained(big, dtype=dtype).to(self.device).eval()
        check_compatible(self.small, self.big)
        self.maps = load_maps(maps, self.device)      # (W, layer_map)
        self.model, self.active = self.small, "small"
        self.ids: list[int] = []          # every token of the conversation so far
        self.cache = None                 # KV cache of self.model covering self.ids
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if system:
            self.ids += self.tok.encode(f"<|im_start|>system\n{system}<|im_end|>\n", add_special_tokens=False)
        self.last_switch = None

    # --- conversation -------------------------------------------------------------------------------
    def _feed(self, new_ids):
        """Run the active model on new tokens, extending its cache; returns the logits of the last token."""
        x = torch.tensor([new_ids], device=self.device)
        start = len(self.ids)
        pos = torch.arange(start, start + len(new_ids), device=self.device)[None]
        out = self.model(input_ids=x, past_key_values=self.cache, position_ids=pos, use_cache=True)
        self.cache = out.past_key_values
        self.ids += new_ids
        return out.logits[0, -1]

    @torch.no_grad()
    def chat(self, message: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        prompt = f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        logits = self._feed(self.tok.encode(prompt, add_special_tokens=False))
        out = []
        for _ in range(max_new_tokens):
            if temperature > 0:
                nxt = int(torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1))
            else:
                nxt = int(logits.argmax())
            if nxt == self.end:
                break
            out.append(nxt)
            logits = self._feed([nxt])
        self._feed([self.end] + self.tok.encode("\n", add_special_tokens=False))
        return self.tok.decode(out, skip_special_tokens=True)

    # --- switching ----------------------------------------------------------------------------------
    @torch.no_grad()
    def switch(self, mode: str = "translate") -> dict:
        """Hand the conversation to the big model.

        mode="translate": translate the small model's cache with the learned maps (fast).
        mode="reprefill": the big model re-reads the whole history (slow, exact; the baseline).
        Returns timing info.
        """
        if self.active == "big":
            raise RuntimeError("already on the big model")
        _sync(self.device); t = time.perf_counter()
        if mode == "translate":
            cache = translate_cache(self.cache, self.maps, self.big, sender=self.small)
        elif mode == "reprefill":
            # the last token stays out of the cache so the next _feed sees consistent positions
            cache = self.big(input_ids=torch.tensor([self.ids], device=self.device), use_cache=True).past_key_values
        else:
            raise ValueError(mode)
        _sync(self.device)
        self.last_switch = {"mode": mode, "tokens": len(self.ids), "seconds": round(time.perf_counter() - t, 4)}
        self.model, self.cache, self.active = self.big, cache, "big"
        return self.last_switch
