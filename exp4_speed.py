# Day 3: is translating the sender's cache faster than the receiver re-reading the context?
# Times, at several context lengths (Mac GPU, bf16, batch 1, median of REPS):
#   reprefill  = receiver (Qwen3-1.7B) prefills the context itself
#   sender     = sender (Qwen3-0.6B) prefill alone (in a real switch this cache ALREADY EXISTS: the chat ran on the sender)
#   translate  = applying the ridge maps to the sender's cache
# The relevant comparison for a mid-chat switch: reprefill vs translate (sender cache is free), plus sender+translate
# for the case where the sender's cache is not kept.
import json, os, statistics, time
import torch
from transformers import AutoModelForCausalLM, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
LENS = [int(x) for x in os.environ.get("LENS", "256,1024,4096").split(",")]
REPS = int(os.environ.get("REPS", 5))
send = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to(DEV).eval()
recv = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16).to(DEV).eval()
W = torch.load(os.environ.get("W", "results/ridge_W_n400.pt")).to(DEV)
L = recv.config.num_hidden_layers


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def timed(fn):
    ts = []
    for _ in range(REPS):
        sync(); t = time.perf_counter(); out = fn(); sync(); ts.append(time.perf_counter() - t)
    return statistics.median(ts), out


def translate(cs, T):
    pos = torch.arange(T, device=DEV)[None]
    c, s = recv.model.rotary_emb(torch.zeros(1, T, 128, device=DEV), pos)
    c, s = c[:, None].float(), s[:, None].float()
    out = DynamicCache()
    for i in range(L):
        ks, vs = cs.layers[i].keys.float(), cs.layers[i].values.float()
        ks = ks * c - rotate_half(ks) * s
        fk = torch.cat([ks[0].permute(1, 0, 2).reshape(T, -1), torch.ones(T, 1, device=DEV)], 1) @ W[i, 0]
        fv = torch.cat([vs[0].permute(1, 0, 2).reshape(T, -1), torch.ones(T, 1, device=DEV)], 1) @ W[i, 1]
        mk = fk.reshape(T, 8, 128).permute(1, 0, 2)[None]
        mv = fv.reshape(T, 8, 128).permute(1, 0, 2)[None]
        mk = mk * c + rotate_half(mk) * s
        out.update(mk.to(torch.bfloat16), mv.to(torch.bfloat16), i)
    return out


rows = []
with torch.no_grad():
    for T in LENS:
        ids = torch.randint(1000, 100000, (1, T), device=DEV)
        recv(input_ids=ids[:, :32]); send(input_ids=ids[:, :32])           # warm-up
        t_re, _ = timed(lambda: recv(input_ids=ids, use_cache=True).past_key_values)
        t_se, cs = timed(lambda: send(input_ids=ids, use_cache=True).past_key_values)
        t_tr, _ = timed(lambda: translate(cs, T))
        r = {"ctx": T, "reprefill_s": round(t_re, 4), "sender_prefill_s": round(t_se, 4), "translate_s": round(t_tr, 4),
             "speedup_translate_only": round(t_re / t_tr, 2), "speedup_sender_plus_translate": round(t_re / (t_se + t_tr), 2)}
        rows.append(r); print(r, flush=True)
os.makedirs("results", exist_ok=True)
json.dump({"device": DEV, "reps": REPS, "rows": rows}, open("results/exp4_speed.json", "w"), indent=1)
