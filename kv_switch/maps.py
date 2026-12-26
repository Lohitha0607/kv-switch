"""Per-layer linear maps that translate one model's KV cache into another's.

Works for any two models that share a tokenizer (e.g. sizes of one family). They may differ in
- number of layers: each receiver layer j reads sender layer round(j * (Ls - 1) / (Lr - 1)) ("layer alignment");
- KV heads and head size: each map goes from the sender's H*D numbers to the receiver's;
- RoPE settings: keys are un-rotated with the sender's RoPE and re-rotated with the receiver's.
Values are mapped directly. Maps are fitted in closed form (ridge regression) on paired caches of the same texts.

A maps file is a dict {"W": [Lr, 2, Fs+1, Fr] tensor, "layer_map": [Lr ints], "small": name, "big": name}.
(A bare tensor, as saved by earlier versions, is read as identity layer alignment.)
"""
from __future__ import annotations

import torch
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half


def _dims(model):
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return c.num_hidden_layers, c.num_key_value_heads, hd


def _rope(model, T, device):
    _, _, hd = _dims(model)
    pos = torch.arange(T, device=device)[None]
    cos, sin = model.model.rotary_emb(torch.zeros(1, T, hd, device=device), pos)
    return cos[:, None].float(), sin[:, None].float()          # [1, 1, T, head_dim]


def _flat(x):                                                   # [1, H, T, D] -> [T, H*D]
    return x[0].permute(1, 0, 2).reshape(x.shape[2], -1)


def _unflat(x, H, D):                                           # [T, H*D] -> [1, H, T, D]
    return x.reshape(x.shape[0], H, D).permute(1, 0, 2)[None]


def layer_alignment(n_small: int, n_big: int, window: int = 1) -> list[list[int]]:
    """For each receiver layer, the sender layers it reads (at the same relative depth).

    window=1: the nearest sender layer. window=2: the two sender layers around that depth, concatenated
    (on Qwen3-1.7B -> 4B this raised the gap closed from 39% to 57%).
    """
    out = []
    for j in range(n_big):
        x = j * (n_small - 1) / max(n_big - 1, 1)
        if window == 1:
            out.append([round(x)])
        else:
            i = min(int(x), n_small - window)
            out.append(list(range(i, i + window)))
    return out


def check_compatible(sender, receiver):
    """The only hard requirement: the same tokenizer vocabulary (so token positions line up)."""
    if sender.config.vocab_size != receiver.config.vocab_size:
        raise ValueError(f"different vocabularies ({sender.config.vocab_size} vs {receiver.config.vocab_size}): "
                         "the models must share a tokenizer")


def load_maps(maps, device="cpu"):
    """Read a maps file or object; returns (W float32 on device, layer_map)."""
    m = torch.load(maps, weights_only=False) if isinstance(maps, str) else maps
    if isinstance(m, tuple):
        W, lmap = m
    elif isinstance(m, dict):
        W, lmap = m["W"], m["layer_map"]
    else:
        W, lmap = m, list(range(m.shape[0]))
    lmap = [list(x) if isinstance(x, (list, tuple)) else [int(x)] for x in lmap]
    return W.float().to(device), lmap


@torch.no_grad()
def fit_maps(sender, receiver, texts_ids, lam: float = 1e-2, small_name: str = "", big_name: str = "", window: int | None = None):
    """Fit ridge maps from paired caches of `texts_ids` (a list of 1-D token id tensors). Returns a maps dict.

    window: sender layers per receiver layer (default 1 for equal depth, 2 when the receiver is deeper).
    """
    check_compatible(sender, receiver)
    dev = next(receiver.parameters()).device
    Ls, Hs, Ds = _dims(sender)
    Lr, Hr, Dr = _dims(receiver)
    window = window or (1 if Ls == Lr else 2)
    Fs, Fr = Hs * Ds, Hr * Dr
    lmap = layer_alignment(Ls, Lr, window)
    groups = sorted({tuple(g) for g in lmap})
    Fin = window * Fs + 1
    XtX = {g: torch.zeros(2, Fin, Fin, device=dev) for g in groups}
    XtY = torch.zeros(Lr, 2, Fin, Fr, device=dev)
    for ids in texts_ids:
        x = ids.to(dev)[None]
        T = x.shape[1]
        cs_, ss_ = _rope(sender, T, dev)
        cr_, sr_ = _rope(receiver, T, dev)
        cs = sender(input_ids=x, use_cache=True).past_key_values
        cr = receiver(input_ids=x, use_cache=True).past_key_values
        A = _features(cs, groups, cs_, ss_, T, dev)
        for g in groups:
            XtX[g][0] += A[g][0].T @ A[g][0]
            XtX[g][1] += A[g][1].T @ A[g][1]
        for j in range(Lr):
            kr, vr = cr.layers[j].keys.float(), cr.layers[j].values.float()
            kr = kr * cr_ - rotate_half(kr) * sr_
            a = A[tuple(lmap[j])]
            XtY[j, 0] += a[0].T @ _flat(kr)
            XtY[j, 1] += a[1].T @ _flat(vr)
    XtY = XtY.cpu().double()
    eye = torch.eye(Fin, dtype=torch.float64)
    W = torch.empty(Lr, 2, Fin, Fr)
    for j in range(Lr):
        G2 = XtX[tuple(lmap[j])].cpu().double()
        for k in range(2):
            G = G2[k]
            W[j, k] = torch.linalg.solve(G + lam * G.diagonal().mean() * eye, XtY[j, k]).float()
    return {"W": W, "layer_map": lmap, "small": small_name, "big": big_name, "lam": lam, "window": window}


def _features(cache, groups, cos, sin, T, dev):
    """For each group of sender layers: (keys, values) features [T, window*H*D + 1], keys un-rotated."""
    ones = torch.ones(T, 1, device=dev)
    per = {}
    for g in groups:
        for i in g:
            if i not in per:
                ks, vs = cache.layers[i].keys.float(), cache.layers[i].values.float()
                per[i] = (_flat(ks * cos - rotate_half(ks) * sin), _flat(vs))
    return {g: (torch.cat([per[i][0] for i in g] + [ones], 1), torch.cat([per[i][1] for i in g] + [ones], 1)) for g in groups}


@torch.no_grad()
def translate_cache(cache, maps, receiver, sender=None):
    """A new DynamicCache for `receiver` built from `cache` (made by `sender`).

    `sender` is needed for its RoPE when the two models' RoPE settings or head sizes differ; if omitted, the
    receiver's RoPE is used for both (fine for same-shape pairs such as Qwen3-0.6B / 1.7B).
    """
    dev = next(receiver.parameters()).device
    W, lmap = load_maps(maps, dev)
    Lr, Hr, Dr = _dims(receiver)
    T = cache.layers[0].keys.shape[2]
    cr_, sr_ = _rope(receiver, T, dev)
    cs_, ss_ = _rope(sender, T, dev) if sender is not None else (cr_, sr_)
    dtype = next(receiver.parameters()).dtype
    A = _features(cache, sorted({tuple(g) for g in lmap}), cs_, ss_, T, dev)
    out = DynamicCache()
    for j in range(Lr):
        a = A[tuple(lmap[j])]
        mk = _unflat(a[0] @ W[j, 0], Hr, Dr)
        mv = _unflat(a[1] @ W[j, 1], Hr, Dr)
        mk = mk * cr_ + rotate_half(mk) * sr_
        out.update(mk.to(dtype), mv.to(dtype), j)
    return out
