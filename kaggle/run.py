# Kaggle (free T4) runner for exp9_train.py: Qwen3-1.7B -> 4B maps trained on the big model's loss.
import subprocess, sys, os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "datasets"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/Lohitha0607/kv-switch"], check=True)
import os
from huggingface_hub import hf_hub_download
os.environ.setdefault("INIT", hf_hub_download("loh0607/kv-switch-maps", "qwen3-1.7b_to_4b.pt"))
os.environ.setdefault("SMALL", "Qwen/Qwen3-1.7B"); os.environ.setdefault("BIG", "Qwen/Qwen3-4B")
os.environ.setdefault("OUT", "/kaggle/working/qwen3-1.7b_to_4b.w2.trained.pt"); os.environ.setdefault("STEPS", "600"); os.environ.setdefault("LR", "1e-4")
# exp9: train the maps end-to-end on the big model's own loss (the C2C-style objective), starting from the ridge maps.
# Ridge maps copy the big model's cache on average; here the maps are tuned so the big model, reading the translated
# cache, predicts the right continuation. Half the training items are UltraChat continuations, half are fact-recall
# chats (a fact in turn 1, unrelated turns, then a question; loss on the answer only). The recall facts use different
# templates and values from exp8_recall.py, so the recall test stays held out.
# Usage: SMALL=Qwen/Qwen3-0.6B BIG=Qwen/Qwen3-1.7B INIT=maps/qwen3-0.6b_to_1.7b.w2.pt STEPS=300 python exp9_train.py
import json, os, random, sys, time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from kv_switch.maps import _dims, _features, _rope, _unflat, load_maps, rotate_half

SMALL, BIG = os.environ.get("SMALL", "Qwen/Qwen3-0.6B"), os.environ.get("BIG", "Qwen/Qwen3-1.7B")
INIT = os.environ.get("INIT", "maps/qwen3-0.6b_to_1.7b.w2.pt")
OUT = os.environ.get("OUT", "maps/qwen3-0.6b_to_1.7b.w2.trained.pt")
STEPS, LR, CTX, CONT = int(os.environ.get("STEPS", 300)), float(os.environ.get("LR", 1e-5)), 256, 64
MDT = torch.float16 if torch.cuda.is_available() else torch.bfloat16
DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
random.seed(1); torch.manual_seed(1)

TRAIN_FACTS = [   # none of these templates or values appear in exp8_recall.py
    ("My dog's name is {}.", "What is my dog's name? Answer in a few words.",
     ["Rufus", "Saffron", "Tofu", "Captain", "Basil", "Olive", "Mochi", "Ziggy", "Pepper", "Bramble"]),
    ("My flight number is {}.", "What is my flight number? Answer with the code only.",
     ["QR 512", "LH 760", "AI 302", "EK 219", "BA 117", "TK 88", "SQ 421", "NH 905"]),
    ("My sister lives in {}.", "Where does my sister live? Answer in a few words.",
     ["Valparaíso", "Gdańsk", "Kumasi", "Cebu", "Tromsø", "Asunción", "Ljubljana", "Mysuru"]),
    ("The PIN for my bike lock is {}.", "What is the PIN for my bike lock? Answer with the number only.",
     ["9031", "2468", "5517", "7720", "3389", "6042", "1195", "8854"]),
    ("My favourite dish is {}.", "What is my favourite dish? Answer in a few words.",
     ["shakshuka", "pierogi", "bibimbap", "ceviche", "khachapuri", "laksa", "moussaka", "jollof rice"]),
    ("My dentist is Dr. {}.", "What is my dentist's name? Answer in a few words.",
     ["Okonkwo", "Haraldsen", "Vasquez", "Nakamura", "Petrescu", "Abernathy", "Lindqvist", "Mbeki"]),
]


def turn(role, text):
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


tok = AutoTokenizer.from_pretrained(BIG)
chats, fill = [], []
for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
    m = r["messages"]
    ids = tok.apply_chat_template(m, tokenize=True); ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    if len(ids) >= CTX + CONT and len(chats) < STEPS:
        chats.append(ids[:CTX + CONT])
    if len(m) >= 2 and len(m[0]["content"]) < 400 and len(m[1]["content"]) < 700 and len(fill) < 2 * STEPS:
        fill.append((m[0]["content"], m[1]["content"]))
    if len(chats) >= STEPS and len(fill) >= 2 * STEPS:
        break


def recall_item():
    stmt, q, vals = random.choice(TRAIN_FACTS); v = random.choice(vals)
    hist = turn("user", stmt.format(v) + " Please remember that.") + turn("assistant", "Got it, I'll remember that.")
    for u, a in random.sample(fill, random.randint(1, 3)):
        hist += turn("user", u) + turn("assistant", a)
    prompt = turn("user", q) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    h, p, a = (tok.encode(x, add_special_tokens=False) for x in (hist, prompt, v + "<|im_end|>"))
    return h, p + a, len(p)          # history, continuation, number of continuation tokens without loss


small = AutoModelForCausalLM.from_pretrained(SMALL, dtype=MDT).to(DEV).eval()
big = AutoModelForCausalLM.from_pretrained(BIG, dtype=MDT).to(DEV).eval()
for p in list(small.parameters()) + list(big.parameters()):
    p.requires_grad_(False)
W0, lmap = load_maps(INIT, DEV)
# Low-rank update on top of the ridge maps (fits a 16 GB T4: full-size Adam states for W do not).
RANK = int(os.environ.get("RANK", 64))
W0 = W0.half()
U = torch.nn.Parameter(torch.zeros(*W0.shape[:3], RANK, device=DEV))
V = torch.nn.Parameter(torch.randn(*W0.shape[:2], RANK, W0.shape[3], device=DEV) * 0.01)
opt = torch.optim.Adam([U, V], lr=LR)
def Wjk(j, k):
    return W0[j, k].float() + U[j, k] @ V[j, k]
Lr, Hr, Dr = _dims(big)
groups = sorted({tuple(g) for g in lmap})


def translated(hist):
    T = len(hist)
    x = torch.tensor([hist], device=DEV)
    with torch.no_grad():
        cs = small(input_ids=x, use_cache=True).past_key_values
        A = _features(cs, groups, *_rope(small, T, DEV), T, DEV)
    cr, sr = _rope(big, T, DEV)
    out = DynamicCache()
    for j in range(Lr):
        a = A[tuple(lmap[j])]
        mk = _unflat(a[0] @ Wjk(j, 0), Hr, Dr); mv = _unflat(a[1] @ Wjk(j, 1), Hr, Dr)
        out.update((mk * cr + rotate_half(mk) * sr).to(MDT), mv.to(MDT), j)
    return out


def loss_on(hist, cont, skip):
    cache = translated(hist)
    T = len(hist); y = torch.tensor([cont], device=DEV)
    pos = torch.arange(T, T + len(cont), device=DEV)[None]
    lg = big(input_ids=y, past_key_values=cache, position_ids=pos, use_cache=True).logits[0, :-1].float()
    tgt = y[0, 1:].clone()
    tgt[: max(skip - 1, 0)] = -100                     # recall items: loss on the answer tokens only
    return torch.nn.functional.cross_entropy(lg, tgt, ignore_index=-100)


t0, log = time.time(), []
for step in range(STEPS):
    if step % 2 == 0:
        ids = chats[step]; l = loss_on(ids[:CTX], ids[CTX:], 0)
    else:
        h, c, skip = recall_item(); l = loss_on(h, c, skip)
    opt.zero_grad(); l.backward(); opt.step()
    log.append(l.item())
    if (step + 1) % 25 == 0:
        print(f"step {step + 1}: loss {sum(log[-25:]) / 25:.3f} ({(time.time() - t0) / (step + 1):.2f} s/step)", flush=True)

m = torch.load(INIT, weights_only=False)
Wf = torch.stack([torch.stack([Wjk(j, k).detach() for k in range(2)]) for j in range(W0.shape[0])])
m.update({"W": Wf.cpu().half(), "trained": {"steps": STEPS, "lr": LR, "objective": "big-model loss, 50% recall"}})
torch.save(m, OUT)
print(f"saved {OUT} ({time.time() - t0:.0f}s)")
