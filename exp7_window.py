# Variant of exp5: each receiver layer reads TWO neighbouring sender layers (concatenated).
# exp7: like exp6 but each receiver layer reads WIN sender layers (env WIN, default 3).
# Fit + evaluate maps for a pair that doesn't fit in memory together (e.g. Qwen3-1.7B -> 4B on a 17 GB Mac):
# the small model runs first and its caches are kept on the CPU, then it is freed and the big model is loaded.
import gc, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from kv_switch.maps import _dims, _flat, _rope, _unflat, layer_alignment, rotate_half
from kv_switch.cli import _chats

SMALL, BIG = os.environ.get("SMALL", "Qwen/Qwen3-1.7B"), os.environ.get("BIG", "Qwen/Qwen3-4B")
NFIT, NTEST, CTX, CONT = int(os.environ.get("NFIT", 60)), int(os.environ.get("NTEST", 32)), 256, 64
OUT = os.environ.get("OUT", "maps/qwen3-1.7b_to_4b.w3.pt")
WIN = int(os.environ.get("WIN", 3))
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(BIG)
fit_ids, test_ids = _chats(tok, "train_sft", NFIT, CTX), _chats(tok, "test_sft", NTEST, CTX + CONT)


def free(m):
    del m; gc.collect()
    if DEV == "mps": torch.mps.empty_cache()


# ---- phase A: small model -> un-rotated K and V per layer, on the CPU (fp16)
t0 = time.time()
small = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.bfloat16).to(DEV).eval()
Ls, Hs, Ds = _dims(small)
feats, test_caches = [], []
with torch.no_grad():
    for ids in fit_ids:
        x = ids.to(DEV)[None]; c, s = _rope(small, CTX, DEV)
        cache = small(input_ids=x, use_cache=True).past_key_values
        feats.append([(_flat(cache.layers[i].keys.float() * c - rotate_half(cache.layers[i].keys.float()) * s).half().cpu(),
                       _flat(cache.layers[i].values.float()).half().cpu()) for i in range(Ls)])
    for ids in test_ids:
        x = ids.to(DEV)[None, :CTX]; c, s = _rope(small, CTX, DEV)
        cache = small(input_ids=x, use_cache=True).past_key_values
        test_caches.append([(_flat(cache.layers[i].keys.float() * c - rotate_half(cache.layers[i].keys.float()) * s).half().cpu(),
                             _flat(cache.layers[i].values.float()).half().cpu()) for i in range(Ls)])
free(small)
print(f"phase A (small model) done in {time.time() - t0:.0f}s", flush=True)

# ---- phase B: big model -> accumulate ridge sums, solve, evaluate
big = AutoModelForCausalLM.from_pretrained(BIG, dtype=torch.bfloat16).to(DEV).eval()
Lr, Hr, Dr = _dims(big)
Fs, Fr = Hs * Ds, Hr * Dr
ALIGN = os.environ.get("ALIGN", "depth")   # depth: same relative depth; terminal: align from the last layer down (C2C)
if ALIGN == "terminal":
    lmap = [min(max(j - (Lr - Ls), 0), Ls - WIN) for j in range(Lr)]
else:
    lmap = [min(int(j * (Ls - 1) / (Lr - 1)), Ls - WIN) for j in range(Lr)]   # WIN-layer variant: i .. i+WIN-1
F2 = WIN * Fs
XtX = {i: torch.zeros(2, F2 + 1, F2 + 1, device=DEV) for i in set(lmap)}
XtY = torch.zeros(Lr, 2, F2 + 1, Fr, device=DEV)
ones = torch.ones(CTX, 1, device=DEV)
with torch.no_grad():
    for ids, f in zip(fit_ids, feats):
        x = ids.to(DEV)[None]; c, s = _rope(big, CTX, DEV)
        cr = big(input_ids=x, use_cache=True).past_key_values
        A = {i: (torch.cat([f[i+d][0].to(DEV).float() for d in range(WIN)] + [ones], 1), torch.cat([f[i+d][1].to(DEV).float() for d in range(WIN)] + [ones], 1)) for i in set(lmap)}
        for i, (ak, av) in A.items():
            XtX[i][0] += ak.T @ ak; XtX[i][1] += av.T @ av
        for j in range(Lr):
            kr = cr.layers[j].keys.float(); kr = kr * c - rotate_half(kr) * s
            XtY[j, 0] += A[lmap[j]][0].T @ _flat(kr); XtY[j, 1] += A[lmap[j]][1].T @ _flat(cr.layers[j].values.float())
XtX, XtY = {i: v.cpu().double() for i, v in XtX.items()}, XtY.cpu().double()
eye = torch.eye(F2 + 1, dtype=torch.float64)
W = torch.empty(Lr, 2, F2 + 1, Fr)
for j in range(Lr):
    for k in range(2):
        G = XtX[lmap[j]][k]
        W[j, k] = torch.linalg.solve(G + 1e-2 * G.diagonal().mean() * eye, XtY[j, k]).float()
torch.save({"W": W.half(), "layer_map": lmap, "small": SMALL, "big": BIG, "lam": 1e-2, "window": WIN}, OUT)
print(f"fitted on {NFIT} chats; layer map {lmap}; saved {OUT} ({time.time() - t0:.0f}s)", flush=True)

Wd = W.to(DEV)
def cont_loss(cache, cont, offset):
    pos = torch.arange(offset, offset + cont.shape[1], device=DEV)[None]
    lg = big(input_ids=cont, past_key_values=cache, position_ids=pos, use_cache=True).logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(lg, cont[0, 1:]).item(), lg.argmax(-1)

L = {"own": [], "translated": [], "none": []}; agree = []
with torch.no_grad():
    for ids, f in zip(test_ids, test_caches):
        ids = ids.to(DEV)[None]; ctx, cont = ids[:, :CTX], ids[:, CTX:]
        c, s = _rope(big, CTX, DEV)
        tr = DynamicCache()
        for j in range(Lr):
            g = [f[lmap[j] + d] for d in range(WIN)]
            mk = _unflat(torch.cat([a[0].to(DEV).float() for a in g] + [ones], 1) @ Wd[j, 0], Hr, Dr)
            mv = _unflat(torch.cat([a[1].to(DEV).float() for a in g] + [ones], 1) @ Wd[j, 1], Hr, Dr)
            mk = mk * c + rotate_half(mk) * s
            tr.update(mk.to(torch.bfloat16), mv.to(torch.bfloat16), j)
        lo, ref = cont_loss(big(input_ids=ctx, use_cache=True).past_key_values, cont, CTX)
        lt, pred = cont_loss(tr, cont, CTX)
        ln, _ = cont_loss(DynamicCache(), cont, 0)
        L["own"].append(lo); L["translated"].append(lt); L["none"].append(ln); agree.append((pred == ref).float().mean().item())
m = {k: sum(v) / len(v) for k, v in L.items()}
out = {"small": SMALL, "big": BIG, "nfit": NFIT, "ntest": NTEST, "loss_reread": round(m["own"], 4), "loss_translated": round(m["translated"], 4),
       "loss_no_history": round(m["none"], 4), "gap_closed": round((m["none"] - m["translated"]) / (m["none"] - m["own"]), 3),
       "top1_agreement_with_reread": round(sum(agree) / len(agree), 4)}
print(json.dumps(out, indent=1), flush=True)
json.dump(out, open(f"results/eval_1.7b_4b_w{WIN}" + ("_terminal" if ALIGN == "terminal" else "") + ".json", "w"), indent=1)
