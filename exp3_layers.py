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



W = torch.load(os.environ.get("W", "results/ridge_W_n400.pt")).to(DEV)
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




def mix(own_c, map_c, own_layers):
    out = DynamicCache()
    for i in range(L):
        src_ = own_c if i in own_layers else map_c
        k, v = kv(src_, i)
        out.update(k.to(torch.bfloat16), v.to(torch.bfloat16), i)
    return out


# Per layer: (a) translated ONLY at layer i (own elsewhere) -> loss increase = how critical layer i is
tests = chats("test_sft", NTEST, CTX + CONT)
cached = []
with torch.no_grad():
    for ids in tests:
        ids = ids.to(DEV)[None]
        ctx, cont = ids[:, :CTX], ids[:, CTX:]
        own_c = recv(input_ids=ctx, use_cache=True).past_key_values
        map_c = translate(send(input_ids=ctx, use_cache=True).past_key_values, CTX)
        cached.append((own_c, map_c, cont))

    def loss_with(own_layers):
        ls = []
        for own_c, map_c, cont in cached:
            lg = cont_logits(recv, cont, mix(own_c, map_c, own_layers), CTX)
            ls.append(torch.nn.functional.cross_entropy(lg, cont[0, 1:]).item())
        return sum(ls) / len(ls)

    base_own, base_map = loss_with(set(range(L))), loss_with(set())
    print(f"all own {base_own:.4f} | all translated {base_map:.4f}", flush=True)
    crit = []
    for i in range(L):
        d = loss_with(set(range(L)) - {i}) - base_own
        crit.append((d, i)); print(f"layer {i:2d} translated alone: +{d:.4f}", flush=True)
    order = [i for _, i in sorted(crit, reverse=True)]
    rows = []
    for k in (1, 2, 3, 4, 6, 8):
        l_ = loss_with(set(order[:k]))
        rows.append({"own_layers": order[:k], "k": k, "loss": round(l_, 4), "gap_closed_vs_none": None})
        print(f"own cache in top-{k} critical layers {order[:k]}: loss {l_:.4f}", flush=True)
json.dump({"all_own": base_own, "all_translated": base_map, "criticality": sorted([(i, round(d, 4)) for d, i in crit]), "topk": rows},
          open("results/exp3_layers.json", "w"), indent=1)
