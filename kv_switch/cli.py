"""kv-switch command line.

  kv-switch fit  --small Qwen/Qwen3-1.7B --big Qwen/Qwen3-4B --out maps/qwen3-1.7b_to_4b.pt
  kv-switch eval --small Qwen/Qwen3-1.7B --big Qwen/Qwen3-4B --maps maps/qwen3-1.7b_to_4b.pt

`fit` pairs the two models' caches on UltraChat conversations (train split) and solves the maps in closed form.
`eval` measures, on held-out conversations (test split), the big model's loss on a continuation when it starts from
its own cache (re-reading), from no history, and from the translated small-model cache; plus switch timing.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .maps import fit_maps, translate_cache


def _device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _chats(tok, split, n, length):
    out = []
    for r in load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True):
        ids = tok.apply_chat_template(r["messages"], tokenize=True)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        if len(ids) >= length:
            out.append(torch.tensor(ids[:length]))
        if len(out) == n:
            break
    return out


def _load(name, dev):
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(dev).eval()


def cmd_fit(a):
    dev = _device()
    tok = AutoTokenizer.from_pretrained(a.big)
    small, big = _load(a.small, dev), _load(a.big, dev)
    t = time.time()
    maps = fit_maps(small, big, _chats(tok, "train_sft", a.n, a.ctx), lam=a.lam, small_name=a.small, big_name=a.big, window=a.window)
    maps["W"] = maps["W"].half()            # half the file size; translation is identical in practice
    torch.save(maps, a.out)
    print(f"fitted {a.small} -> {a.big} on {a.n} chats in {time.time() - t:.0f}s; layer map {maps['layer_map']}; saved {a.out}")


def _sync(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def cmd_eval(a):
    dev = _device()
    tok = AutoTokenizer.from_pretrained(a.big)
    small, big = _load(a.small, dev), _load(a.big, dev)
    maps = torch.load(a.maps, weights_only=False)

    def cont_loss(cache, cont, offset):
        pos = torch.arange(offset, offset + cont.shape[1], device=dev)[None]
        lg = big(input_ids=cont, past_key_values=cache, position_ids=pos, use_cache=True).logits[0, :-1].float()
        return torch.nn.functional.cross_entropy(lg, cont[0, 1:]).item(), lg.argmax(-1)

    res = {k: [] for k in ("own", "none", "translated")}
    agree, t_re, t_tr = [], [], []
    for ids in _chats(tok, "test_sft", a.n, a.ctx + a.cont):
        ids = ids.to(dev)[None]
        ctx, cont = ids[:, : a.ctx], ids[:, a.ctx:]
        _sync(dev); t = time.perf_counter()
        own_c = big(input_ids=ctx, use_cache=True).past_key_values
        _sync(dev); t_re.append(time.perf_counter() - t)
        sc = small(input_ids=ctx, use_cache=True).past_key_values
        _sync(dev); t = time.perf_counter()
        tr_c = translate_cache(sc, maps, big, sender=small)
        _sync(dev); t_tr.append(time.perf_counter() - t)
        l_own, ref = cont_loss(own_c, cont, a.ctx)
        l_tr, pred = cont_loss(tr_c, cont, a.ctx)
        l_none, _ = cont_loss(DynamicCache(), cont, 0)
        res["own"].append(l_own); res["translated"].append(l_tr); res["none"].append(l_none)
        agree.append((pred == ref).float().mean().item())
    m = {k: sum(v) / len(v) for k, v in res.items()}
    out = {"small": a.small, "big": a.big, "n": a.n, "ctx": a.ctx, "cont": a.cont,
           "loss_reread": round(m["own"], 4), "loss_translated": round(m["translated"], 4), "loss_no_history": round(m["none"], 4),
           "gap_closed": round((m["none"] - m["translated"]) / (m["none"] - m["own"]), 3),
           "top1_agreement_with_reread": round(sum(agree) / len(agree), 4),
           "reread_s": round(sorted(t_re)[len(t_re) // 2], 4), "translate_s": round(sorted(t_tr)[len(t_tr) // 2], 4)}
    out["speedup"] = round(out["reread_s"] / out["translate_s"], 2)
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


def main():
    p = argparse.ArgumentParser(prog="kv-switch")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); e = sub.add_parser("eval")
    for s in (f, e):
        s.add_argument("--small", required=True); s.add_argument("--big", required=True)
        s.add_argument("--n", type=int, default=100 if s is f else 64)
        s.add_argument("--ctx", type=int, default=256)
    f.add_argument("--out", required=True); f.add_argument("--lam", type=float, default=1e-2)
    f.add_argument("--window", type=int, default=None, help="sender layers per receiver layer (default: 1 if same depth, else 2)")
    e.add_argument("--maps", required=True); e.add_argument("--cont", type=int, default=64); e.add_argument("--json")
    a = p.parse_args()
    (cmd_fit if a.cmd == "fit" else cmd_eval)(a)


if __name__ == "__main__":
    main()
