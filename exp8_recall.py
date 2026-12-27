# exp8: a task-level test. Does the big model still remember a fact from earlier in the chat after the switch?
# Each test chat: the user states a fact ("My cat is called Pickle."), then a few unrelated real chat turns (UltraChat
# test split), then asks about the fact. The history (everything before the question) is read by the small model;
# the big model then answers the question from:
#   reread      its own cache (it re-reads the history: the normal, slow way)
#   translated  the small model's cache, translated by kv-switch maps (one row per maps file)
#   none        no history at all (it cannot know the fact: the floor)
# plus the small model answering from its own cache. Score = share of answers that contain the fact (greedy decoding).
# Models run one at a time (small first, caches kept on the CPU) so the pair fits a 17 GB Mac.
import gc, json, os, random, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from kv_switch.maps import _dims, _flat, _rope, _unflat, rotate_half

SMALL, BIG = os.environ.get("SMALL", "Qwen/Qwen3-1.7B"), os.environ.get("BIG", "Qwen/Qwen3-4B")
MAPS = os.environ.get("MAPS", "maps/qwen3-1.7b_to_4b.pt,maps/qwen3-1.7b_to_4b.w3.pt").split(",")
N, FILLER, MAXNEW = int(os.environ.get("N", 40)), int(os.environ.get("FILLER", 2)), 16
THINK = os.environ.get("THINK", "1") == "1"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
random.seed(0)

FACTS = [
    ("My cat is called {}.", "What is my cat called? Answer in a few words.",
     ["Pickle", "Juniper", "Biscuit", "Marmalade", "Pistachio", "Waffles", "Clementine", "Noodle"]),
    ("The code for my locker is {}.", "What is the code for my locker? Answer with the number only.",
     ["4817", "2953", "7362", "1048", "6629", "3175", "8401", "5296"]),
    ("Next week I am flying to {} for work.", "Which city am I flying to next week? Answer in a few words.",
     ["Lisbon", "Nairobi", "Hanoi", "Montreal", "Tbilisi", "Oslo", "Lima", "Kraków"]),
    ("My manager's name is {}.", "What is my manager's name? Answer in a few words.",
     ["Farida", "Osvaldo", "Ingrid", "Tatsuya", "Leocadia", "Bartholomew", "Anouk", "Ravindra"]),
    ("I parked my car on level {} of the garage.", "Which level of the garage did I park on? Answer with the number only.",
     ["7", "3", "11", "5", "9", "14", "2", "6"]),
]


# FORMAT=v2: a harder, differently worded held-out test. The fact sits inside a longer first message with no
# "please remember", the filler comes from a different dataset (Dolly), and the question is phrased differently.
FACTS_V2 = [
    ("Quick background before my question: I drive a {} car, and I want advice on keeping it clean.",
     "Remind me, what colour did I say my car was?", ["teal", "maroon", "mustard yellow", "lilac", "charcoal", "copper", "olive green", "ivory"]),
    ("I'm staying in room {} at the hotel and the wifi keeps dropping. Any tips?",
     "Sorry, what room number did I mention earlier?", ["1417", "309", "2208", "651", "1123", "874", "1536", "402"]),
    ("My brother {} keeps borrowing my laptop and leaving it messy. How do I set up a guest account?",
     "What was my brother's name again?", ["Thaddeus", "Emeka", "Lorcan", "Yusuf", "Matteo", "Arjun", "Kasimir", "Desmond"]),
    ("I'm learning songs by {} on the guitar. What should I practise first?",
     "Which band did I say I was learning songs by?", ["Khruangbin", "Fleetwood Mac", "Tame Impala", "Radiohead", "Mumford & Sons", "Bon Iver", "Coldplay", "Arctic Monkeys"]),
    ("My exam is on the {} and I'm nervous. How should I plan my revision?",
     "On which date did I say my exam is?", ["14th of March", "3rd of June", "22nd of April", "9th of May", "17th of February", "28th of July", "5th of August", "11th of October"]),
]
FORMAT = os.environ.get("FORMAT", "v1")


def turn(role, text):
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def build_items(tok):
    fill = []
    for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True):
        m = r["messages"]
        if len(m) >= 2 and len(m[0]["content"]) < 400 and len(m[1]["content"]) < 700:
            fill.append((m[0]["content"], m[1]["content"]))
        if len(fill) >= N * FILLER:
            break
    if FORMAT == "v2":
        fill = []
        for r in load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True):
            if 20 < len(r["instruction"]) < 300 and 40 < len(r["response"]) < 600 and not r["context"]:
                fill.append((r["instruction"], r["response"]))
            if len(fill) >= N * FILLER:
                break
        items = []
        for k in range(N):
            stmt, q, vals = FACTS_V2[k % len(FACTS_V2)]
            v = vals[(k // len(FACTS_V2)) % len(vals)]
            hist = turn("user", stmt.format(v)) + turn("assistant", "Sure, happy to help with that. Here are a few ideas to start with.")
            for u, a in fill[k * FILLER:(k + 1) * FILLER]:
                hist += turn("user", u) + turn("assistant", a)
            prompt = turn("user", q) + "<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if THINK else "")
            items.append({"answer": v, "hist": tok.encode(hist, add_special_tokens=False), "q": tok.encode(prompt, add_special_tokens=False)})
        return items
    items = []
    for k in range(N):
        stmt, q, vals = FACTS[k % len(FACTS)]
        v = vals[(k // len(FACTS)) % len(vals)]
        hist = turn("user", stmt.format(v) + " Please remember that.") + turn("assistant", "Got it, I'll remember that.")
        for u, a in fill[k * FILLER:(k + 1) * FILLER]:
            hist += turn("user", u) + turn("assistant", a)
        prompt = turn("user", q) + "<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if THINK else "")
        items.append({"answer": v, "hist": tok.encode(hist, add_special_tokens=False), "q": tok.encode(prompt, add_special_tokens=False)})
    return items


def free(m):
    del m; gc.collect()
    if DEV == "mps": torch.mps.empty_cache()


@torch.no_grad()
def answer(model, cache, q, offset, tok):
    """Greedy answer to the question tokens `q`, continuing `cache` whose history has `offset` tokens."""
    x = torch.tensor([q], device=DEV)
    out = []
    for _ in range(MAXNEW):
        pos = torch.arange(offset, offset + x.shape[1], device=DEV)[None]
        lg = model(input_ids=x, past_key_values=cache, position_ids=pos, use_cache=True).logits[0, -1]
        offset += x.shape[1]
        t = int(lg.argmax())
        if t in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id):
            break
        out.append(t); x = torch.tensor([[t]], device=DEV)
    return tok.decode(out).strip()


def norm_lmap(m):
    lm, win = m["layer_map"], m.get("window", 1)
    if isinstance(lm[0], (list, tuple)):
        return [list(g) for g in lm]
    if "twolayer" in m.get("_path", ""):
        win = 2
    return [list(range(i, i + win)) for i in lm]


tok = AutoTokenizer.from_pretrained(BIG)
items = build_items(tok)
print(f"{N} chats, history {min(len(i['hist']) for i in items)}-{max(len(i['hist']) for i in items)} tokens", flush=True)
t0 = time.time()

# ---- phase A: small model reads each history; keep un-rotated K and V per layer (CPU, fp16); small answers too
small = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.bfloat16).to(DEV).eval()
Ls = _dims(small)[0]
feats, res = [], {"small_own": []}
with torch.no_grad():
    for it in items:
        T = len(it["hist"]); c, s = _rope(small, T, DEV)
        cache = small(input_ids=torch.tensor([it["hist"]], device=DEV), use_cache=True).past_key_values
        feats.append([(_flat(cache.layers[i].keys.float() * c - rotate_half(cache.layers[i].keys.float()) * s).half().cpu(),
                       _flat(cache.layers[i].values.float()).half().cpu()) for i in range(Ls)])
        res["small_own"].append(answer(small, cache, it["q"], T, tok))
free(small)
print(f"phase A done ({time.time() - t0:.0f}s)", flush=True)

# ---- phase B: big model: re-read, no history, translated (one per maps file)
big = AutoModelForCausalLM.from_pretrained(BIG, dtype=torch.bfloat16).to(DEV).eval()
Lr, Hr, Dr = _dims(big)
maps = []
for p in MAPS:
    m = torch.load(p, weights_only=False)
    if torch.is_tensor(m):                       # earlier bare-tensor maps: one sender layer per receiver layer
        m = {"W": m, "layer_map": list(range(m.shape[0]))}
    m["_path"] = p
    maps.append((os.path.basename(p), m["W"].float().to(DEV), norm_lmap(m)))
res.update({"big_reread": [], "big_none": []}); res.update({f"translated:{n}": [] for n, _, _ in maps})
with torch.no_grad():
    for it, f in zip(items, feats):
        T = len(it["hist"]); h = torch.tensor([it["hist"]], device=DEV)
        res["big_reread"].append(answer(big, big(input_ids=h, use_cache=True).past_key_values, it["q"], T, tok))
        res["big_none"].append(answer(big, DynamicCache(), it["q"], 0, tok))
        c, s = _rope(big, T, DEV); ones = torch.ones(T, 1, device=DEV)
        for name, W, lmap in maps:
            tr = DynamicCache()
            for j in range(Lr):
                g = [f[i] for i in lmap[j]]
                mk = _unflat(torch.cat([a[0].to(DEV).float() for a in g] + [ones], 1) @ W[j, 0], Hr, Dr)
                mv = _unflat(torch.cat([a[1].to(DEV).float() for a in g] + [ones], 1) @ W[j, 1], Hr, Dr)
                tr.update((mk * c + rotate_half(mk) * s).to(torch.bfloat16), mv.to(torch.bfloat16), j)
            res[f"translated:{name}"].append(answer(big, tr, it["q"], T, tok))

hit = lambda a, v: v.lower() in a.lower()
summary = {k: round(sum(hit(a, it["answer"]) for a, it in zip(v, items)) / N, 3) for k, v in res.items()}
print(json.dumps(summary, indent=1), flush=True)
os.makedirs("results", exist_ok=True)
json.dump({"small": SMALL, "big": BIG, "n": N, "filler_turns": FILLER, "recall": summary,
           "examples": [{"answer": it["answer"], **{k: v[i] for k, v in res.items()}} for i, it in enumerate(items[:10])]},
          open(f"results/exp8_recall{'_v2' if FORMAT == 'v2' else ''}.json", "w"), indent=1, ensure_ascii=False)
print(f"done ({time.time() - t0:.0f}s)")
