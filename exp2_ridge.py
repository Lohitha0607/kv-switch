# Day 2: translate the sender's KV cache into the receiver's with one linear map per layer (keys and values separately),
# fitted in closed form (ridge regression) on paired caches of the same contexts. Keys are stored after RoPE, so we undo
# the rotation, map, and rotate back (both models use the same RoPE). Then the same evaluation as exp1 on held-out chats.
import json, os, time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
NTRAIN, NTEST = int(os.environ.get("NTRAIN", 200)), int(os.environ.get("NTEST", 64))
CTX, CONT = int(os.environ.get("CTX", 256)), int(os.environ.get("CONT", 64))
LAM = float(os.environ.get("LAM", 1e-2))
SEND, RECV = "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"
tok = AutoTokenizer.from_pretrained(RECV)
send = AutoModelForCausalLM.from_pretrained(SEND, dtype=torch.bfloat16).to(DEV).eval()
recv = AutoModelForCausalLM.from_pretrained(RECV, dtype=torch.bfloat16).to(DEV).eval()
L = recv.config.num_hidden_layers


def chats(split, n, need):
    out = []
    for r in load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True):
        ids = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=False)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        if len(ids) >= need:
            out.append(torch.tensor(ids[:need]))
        if len(out) == n:
            return out
    return out


def rope(T):
    pos = torch.arange(T, device=DEV)[None]
    cos, sin = recv.model.rotary_emb(torch.zeros(1, T, 128, device=DEV, dtype=torch.float32), pos)
    return cos[:, None].float(), sin[:, None].float()          # [1,1,T,128]


def kv(cache, i):
    layer = cache.layers[i]
    return layer.keys.float(), layer.values.float()             # [1, 8, T, 128]


def flat(x):                                                    # [1,8,T,128] -> [T, 1024]
    return x[0].permute(1, 0, 2).reshape(x.shape[2], -1)


def unflat(x):                                                  # [T,1024] -> [1,8,T,128]
    return x.reshape(x.shape[0], 8, 128).permute(1, 0, 2)[None]


# ---- fit: accumulate X^T X and X^T Y per layer (with a bias column), then solve
cos, sin = rope(CTX)
XtX = torch.zeros(L, 2, 1025, 1025, device=DEV)   # summed on the GPU in fp32, solved on the CPU in fp64
XtY = torch.zeros(L, 2, 1025, 1024, device=DEV)
t0 = time.time()
with torch.no_grad():
    for n_, ids in enumerate(chats("train_sft", NTRAIN, CTX)):
        if n_ % 20 == 0:
            print(f"  fit context {n_}/{NTRAIN} ({time.time() - t0:.0f}s)", flush=True)
        x = ids.to(DEV)[None]
        cs, cr = send(input_ids=x, use_cache=True).past_key_values, recv(input_ids=x, use_cache=True).past_key_values
        for i in range(L):
            (ks, vs), (kr, vr) = kv(cs, i), kv(cr, i)
            ks, kr = ks * cos - rotate_half(ks) * sin, kr * cos - rotate_half(kr) * sin   # undo RoPE
            for j, (a, b) in enumerate(((ks, kr), (vs, vr))):
                A = torch.cat([flat(a), torch.ones(CTX, 1, device=DEV)], 1)
                XtX[i, j] += A.T @ A
                XtY[i, j] += A.T @ flat(b)
print(f"accumulated {NTRAIN} contexts in {time.time() - t0:.0f}s", flush=True)
eye = torch.eye(1025, dtype=torch.float64)
XtX, XtY = XtX.cpu().double(), XtY.cpu().double()
W = torch.linalg.solve(XtX + LAM * XtX.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * eye, XtY).float().to(DEV)


def translate(cs, T):
    c, s = rope(T)
    out = DynamicCache()
    for i in range(L):
        ks, vs = kv(cs, i)
        ks = ks * c - rotate_half(ks) * s
        mk = unflat(torch.cat([flat(ks), torch.ones(T, 1, device=DEV)], 1) @ W[i, 0])
        mv = unflat(torch.cat([flat(vs), torch.ones(T, 1, device=DEV)], 1) @ W[i, 1])
        mk = mk * c + rotate_half(mk) * s                                           # redo RoPE
        out.update(mk.to(torch.bfloat16), mv.to(torch.bfloat16), i)
    return out


def cont_logits(model, cont, cache, offset):
    pos = torch.arange(offset, offset + cont.shape[1], device=DEV)[None]
    return model(input_ids=cont, past_key_values=cache, position_ids=pos, use_cache=True).logits[0, :-1].float()


res = {k: {"loss": [], "agree": []} for k in ("own", "none", "naive", "mapped")}
with torch.no_grad():
    for ids in chats("test_sft", NTEST, CTX + CONT):
        ids = ids.to(DEV)[None]
        ctx, cont = ids[:, :CTX], ids[:, CTX:]
        target = cont[0, 1:]
        own = cont_logits(recv, cont, recv(input_ids=ctx, use_cache=True).past_key_values, CTX)
        cs = send(input_ids=ctx, use_cache=True).past_key_values
        mapped = cont_logits(recv, cont, translate(cs, CTX), CTX)
        naive = cont_logits(recv, cont, send(input_ids=ctx, use_cache=True).past_key_values, CTX)
        none = cont_logits(recv, cont, DynamicCache(), 0)
        ref = own.argmax(-1)
        for k, lg in (("own", own), ("none", none), ("naive", naive), ("mapped", mapped)):
            res[k]["loss"].append(torch.nn.functional.cross_entropy(lg, target).item())
            res[k]["agree"].append((lg.argmax(-1) == ref).float().mean().item())
summary = {k: {m: round(sum(v) / len(v), 4) for m, v in d.items()} for k, d in res.items()}
gap = summary["none"]["loss"] - summary["own"]["loss"]
for k in ("naive", "mapped"):
    summary[f"{k}_gap_closed"] = round((summary["none"]["loss"] - summary[k]["loss"]) / gap, 3)
summary.update(ntrain=NTRAIN, ntest=NTEST, ctx=CTX, cont=CONT, lam=LAM, seconds=round(time.time() - t0))
print(json.dumps(summary, indent=1))
os.makedirs("results", exist_ok=True)
json.dump(summary, open(f"results/exp2_ridge_n{NTRAIN}_lam{LAM}.json", "w"), indent=1)
torch.save(W.cpu(), f"results/ridge_W_n{NTRAIN}.pt")
