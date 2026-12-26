"""A cross-model KV connector, modeled on how LMCache plugs into vLLM.

vLLM asks a KV connector, before prefill, how many prompt tokens it already has KV for
(`get_num_new_matched_tokens`), then loads them (`start_load_kv`) and, after the forward pass, offers new KV
for storage (`save_kv`). LMCache answers only for the SAME model. This connector adds one rule: if the stored
prefix was computed by a DIFFERENT but compatible model and maps exist for that pair, translate it and serve it.

This is a standalone prototype on Hugging Face transformers (it runs on a Mac). Mapping it into vLLM's real
KVConnectorBase_V1 means implementing the same three steps against vLLM's paged KV blocks.
"""
from __future__ import annotations

import hashlib
import time

import torch
from transformers import DynamicCache

from .maps import translate_cache


def _key(ids) -> str:
    return hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()


def _slice(cache, n):
    out = DynamicCache()
    for i, layer in enumerate(cache.layers):
        out.update(layer.keys[:, :, :n].clone(), layer.values[:, :, :n].clone(), i)
    return out


class KVStore:
    """In-memory store: (model name, exact token prefix) -> KV cache (like LMCache's L1 tier)."""

    def __init__(self):
        self.entries: dict[tuple[str, str], tuple[list[int], DynamicCache]] = {}

    def put(self, model: str, ids: list[int], cache):
        self.entries[(model, _key(ids))] = (list(ids), cache)

    def longest_prefix(self, ids: list[int], models: list[str]):
        """Best (model, n_tokens, cache) whose stored token list is a prefix of `ids`, searching `models` in order."""
        best = None
        for (m, _), (stored, cache) in self.entries.items():
            if m in models and len(stored) <= len(ids) and ids[: len(stored)] == stored:
                if best is None or len(stored) > best[1] or (len(stored) == best[1] and models.index(m) < models.index(best[0])):
                    best = (m, len(stored), cache)
        return best


class CrossModelConnector:
    def __init__(self, store: KVStore, models: dict, maps: dict):
        """models: name -> HF model; maps: (src name, dst name) -> W tensor from kv_switch.fit_maps."""
        self.store, self.models, self.maps = store, models, maps
        self.stats = []

    def get_num_new_matched_tokens(self, model: str, ids: list[int]):
        """How many prompt tokens `model` can skip, and where they come from ('same', 'translated' or None)."""
        sources = [model] + [src for (src, dst) in self.maps if dst == model]
        hit = self.store.longest_prefix(ids, sources)
        if hit is None:
            return 0, None, None
        src, n, cache = hit
        return n, ("same" if src == model else "translated"), (src, cache)

    def start_load_kv(self, model: str, kind: str, payload, n: int):
        src, cache = payload
        cache = _slice(cache, n)
        if kind == "translated":
            cache = translate_cache(cache, self.maps[(src, model)], self.models[model], sender=self.models[src])
        return cache

    def save_kv(self, model: str, ids: list[int], cache):
        self.store.put(model, ids, cache)


class MiniServer:
    """Serves prompts for several models through the connector, like a tiny vLLM with a KV connector."""

    def __init__(self, models: dict, connector: CrossModelConnector | None):
        self.models, self.conn = models, connector
        self.device = next(next(iter(models.values())).parameters()).device

    def _sync(self):
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def prefill(self, model: str, ids: list[int]):
        """Prefill `ids` on `model` (reusing KV via the connector when possible). Returns (cache, info)."""
        m = self.models[model]
        self._sync(); t = time.perf_counter()
        n, kind, payload = (0, None, None) if self.conn is None else self.conn.get_num_new_matched_tokens(model, ids)
        cache = self.conn.start_load_kv(model, kind, payload, n) if n else None
        rest = ids[n:]
        if rest:
            pos = torch.arange(n, len(ids), device=self.device)[None]
            cache = m(input_ids=torch.tensor([rest], device=self.device), past_key_values=cache, position_ids=pos, use_cache=True).past_key_values
        self._sync()
        info = {"model": model, "prompt_tokens": len(ids), "reused": n, "source": kind, "seconds": round(time.perf_counter() - t, 4)}
        if self.conn is not None:
            self.conn.save_kv(model, ids, cache)
            self.conn.stats.append(info)
        return cache, info
