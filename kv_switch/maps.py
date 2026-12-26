"""Per-layer linear maps that translate one model's KV cache into another's.

Keys are cached after RoPE, so a key is un-rotated, mapped, and re-rotated (both models must share the RoPE
settings, head dim and KV head count). Values are mapped directly. Maps are fitted in closed form (ridge
regression) on paired caches of the same texts.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half


def _rope(model, T, device):
    pos = torch.arange(T, device=device)[None]
    hd = model.config.head_dim
    cos, sin = model.model.rotary_emb(torch.zeros(1, T, hd, device=device), pos)
    return cos[:, None].float(), sin[:, None].float()          # [1, 1, T, head_dim]


def _flat(x):                                                   # [1, H, T, D] -> [T, H*D]
    return x[0].permute(1, 0, 2).reshape(x.shape[2], -1)


def _unflat(x, H, D):                                           # [T, H*D] -> [1, H, T, D]
    return x.reshape(x.shape[0], H, D).permute(1, 0, 2)[None]


def check_compatible(sender, receiver):
    a, b = sender.config, receiver.config
    for k in ("num_hidden_layers", "num_key_value_heads", "head_dim", "rope_theta", "vocab_size"):
        if getattr(a, k, None) != getattr(b, k, None):
            raise ValueError(f"models differ in {k}: {getattr(a, k, None)} vs {getattr(b, k, None)}")


@torch.no_grad()
def fit_maps(sender, receiver, texts_ids, lam: float = 1e-2):
    """Ridge maps W[layer, 0=keys/1=values] of shape [H*D+1, H*D] from paired caches of `texts_ids` (1-D id tensors)."""
    check_compatible(sender, receiver)
    dev = next(receiver.parameters()).device
    L, H, D = receiver.config.num_hidden_layers, receiver.config.num_key_value_heads, receiver.config.head_dim
    F = H * D
    XtX = torch.zeros(L, 2, F + 1, F + 1, device=dev)
    XtY = torch.zeros(L, 2, F + 1, F, device=dev)
    for ids in texts_ids:
        x = ids.to(dev)[None]
        T = x.shape[1]
        cos, sin = _rope(receiver, T, dev)
        cs = sender(input_ids=x, use_cache=True).past_key_values
        cr = receiver(input_ids=x, use_cache=True).past_key_values
        for i in range(L):
            ks, vs = cs.layers[i].keys.float(), cs.layers[i].values.float()
            kr, vr = cr.layers[i].keys.float(), cr.layers[i].values.float()
            ks, kr = ks * cos - rotate_half(ks) * sin, kr * cos - rotate_half(kr) * sin
            for j, (a, b) in enumerate(((ks, kr), (vs, vr))):
                A = torch.cat([_flat(a), torch.ones(T, 1, device=dev)], 1)
                XtX[i, j] += A.T @ A
                XtY[i, j] += A.T @ _flat(b)
    XtX, XtY = XtX.cpu().double(), XtY.cpu().double()
    eye = torch.eye(F + 1, dtype=torch.float64)
    reg = lam * XtX.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * eye
    return torch.linalg.solve(XtX + reg, XtY).float()


@torch.no_grad()
def translate_cache(cache, W, receiver):
    """Return a new DynamicCache for `receiver` built from `cache` (made by the sender) with maps W."""
    dev = next(receiver.parameters()).device
    W = W.to(dev).float()
    L, H, D = receiver.config.num_hidden_layers, receiver.config.num_key_value_heads, receiver.config.head_dim
    T = cache.layers[0].keys.shape[2]
    cos, sin = _rope(receiver, T, dev)
    out = DynamicCache()
    ones = torch.ones(T, 1, device=dev)
    dtype = next(receiver.parameters()).dtype
    for i in range(L):
        ks, vs = cache.layers[i].keys.float(), cache.layers[i].values.float()
        ks = ks * cos - rotate_half(ks) * sin
        mk = _unflat(torch.cat([_flat(ks), ones], 1) @ W[i, 0], H, D)
        mv = _unflat(torch.cat([_flat(vs), ones], 1) @ W[i, 1], H, D)
        mk = mk * cos + rotate_half(mk) * sin
        out.update(mk.to(dtype), mv.to(dtype), i)
    return out
