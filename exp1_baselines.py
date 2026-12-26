# Day 1: how well does the receiver (Qwen3-1.7B) continue a conversation when it starts from
#   (1) its own KV cache of the context (re-prefill, upper bound)
#   (2) no context at all (lower bound)
#   (3) the sender's (Qwen3-0.6B) KV cache, plugged in as-is (the two models have identical KV shapes)
# Metric: mean next-token loss and top-1 agreement with (1) on the continuation tokens.
import json, os, time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
N = int(os.environ.get("N", 64))
CTX, CONT = int(os.environ.get("CTX", 256)), int(os.environ.get("CONT", 64))
SEND, RECV = "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"

tok = AutoTokenizer.from_pretrained(RECV)
send = AutoModelForCausalLM.from_pretrained(SEND, dtype=torch.bfloat16).to(DEV).eval()
recv = AutoModelForCausalLM.from_pretrained(RECV, dtype=torch.bfloat16).to(DEV).eval()

rows = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True)
samples = []
for r in rows:
    ids = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if len(ids) >= CTX + CONT:
        samples.append(torch.tensor(ids[: CTX + CONT]))
    if len(samples) == N:
        break


def cont_logits(model, cont, cache, offset):
    pos = torch.arange(offset, offset + cont.shape[1], device=DEV)[None]
    out = model(input_ids=cont, past_key_values=cache, position_ids=pos, use_cache=True)
    return out.logits[0, :-1].float()          # predicts cont[1:]


res = {k: {"loss": [], "agree": []} for k in ("own", "none", "naive")}
t0 = time.time()
with torch.no_grad():
    for ids in samples:
        ids = ids.to(DEV)[None]
        ctx, cont = ids[:, :CTX], ids[:, CTX:]
        target = cont[0, 1:]
        own_cache = recv(input_ids=ctx, use_cache=True).past_key_values
        own = cont_logits(recv, cont, own_cache, CTX)
        snd_cache = send(input_ids=ctx, use_cache=True).past_key_values
        naive = cont_logits(recv, cont, snd_cache, CTX)
        none = cont_logits(recv, cont, DynamicCache(), 0)
        ref = own.argmax(-1)
        for k, lg in (("own", own), ("none", none), ("naive", naive)):
            res[k]["loss"].append(torch.nn.functional.cross_entropy(lg, target).item())
            res[k]["agree"].append((lg.argmax(-1) == ref).float().mean().item())
summary = {k: {m: round(sum(v) / len(v), 4) for m, v in d.items()} for k, d in res.items()}
gap = summary["none"]["loss"] - summary["own"]["loss"]
summary["naive_gap_closed"] = round((summary["none"]["loss"] - summary["naive"]["loss"]) / gap, 3) if gap else None
summary.update(n=len(samples), ctx=CTX, cont=CONT, seconds=round(time.time() - t0))
print(json.dumps(summary, indent=1))
os.makedirs("results", exist_ok=True)
json.dump(summary, open("results/exp1_baselines.json", "w"), indent=1)
