# kv-switch

**Switch to a bigger model mid-conversation without re-reading the conversation.**

🔀 **Try it:** [Hugging Face Space](https://huggingface.co/spaces/loh0607/kv-switch) (free CPU, slow) · 📦 **Maps:** [loh0607/kv-switch-maps](https://huggingface.co/loh0607/kv-switch-maps)

You start a chat on a small, fast model. Halfway through you want a bigger one. Normally the big model has to
re-read (prefill) the whole history. kv-switch instead **translates the small model's KV cache** (its memory of the
conversation) into the big model's format with small learned per-layer maps, and the big model carries on from there.

Today's tools reuse KV caches only for the *same* model (prefix caching in llama.cpp / Ollama, LMCache for vLLM).
kv-switch reuses them **across models**.

![Fact recall after a switch](assets/recall.png)

**The short story.** Plain linear maps looked good on average loss (78.5% of the gap closed) but a task test showed
the big model forgot exact facts from earlier in the chat (42% recall: "Pickle" the cat became "Whiskers"). Training
the same maps on the big model's own loss fixed it: **92% recall on 100 held-out chats, the same as re-reading (91%)**,
while still skipping the re-read. (Qwen3-0.6B -> 1.7B; the held-out test uses different wording, facts and filler
data from training. Details in [RESULTS.md](RESULTS.md).)

The same holds for a deeper receiver: **Qwen3-1.7B -> 4B (28 -> 36 layers), trained maps 90% recall vs 85% for
re-reading** (plain maps: 2%). Trained on a free Kaggle T4 in a few minutes.

Trained maps: `qwen3-0.6b_to_1.7b.w2.trained.pt` and `qwen3-1.7b_to_4b.w2.trained.pt` in [loh0607/kv-switch-maps](https://huggingface.co/loh0607/kv-switch-maps)
(training script: `exp9_train.py`; a free-Kaggle runner for Qwen3-1.7B -> 4B is in `kaggle/`).

## Results at a glance

| pair | maps | share of the gap closed (no history -> re-read) |
|---|---|---|
| Qwen3-0.6B -> 1.7B (same depth) | 1 sender layer per layer | 69% |
| Qwen3-0.6B -> 1.7B | **2 neighbouring sender layers** | **78.5%** |
| Qwen3-1.7B -> 4B (28 -> 36 layers) | 1 sender layer per layer | 39% |
| Qwen3-1.7B -> 4B | **2 neighbouring sender layers** | **57%** |
| Qwen3-1.7B -> 4B | 3 neighbouring sender layers | 61% |

**But exact facts are mostly lost.** A task-level test (`exp8_recall.py`): the user states a fact early ("My cat is
called Pickle"), two unrelated chat turns follow, then the user asks about it. Share of 40 chats where the big model's
answer contains the fact:

| pair | big model re-reads | small model (own cache) | **translated cache** | no history |
|---|---|---|---|---|
| Qwen3-0.6B -> 1.7B | 85% | 100% | **32.5% (1 layer) / 37.5% (2 layers)** | 0% |
| Qwen3-1.7B -> 4B | 100% | 85% | **22.5% (2 or 3 layers)** | 2.5% |

The translated cache keeps the gist (topic, some salient words such as a city) but usually loses exact names and
numbers: the big model falls back to a generic answer ("Whiskers", "12345") or says it does not know. The average
next-token loss ("gap closed") hides this, because a few fact tokens barely move an average over all tokens.
Translated caches are not yet safe for chats where exact details matter.

Two layers per map is better but does twice the translation work (0.6B -> 1.7B at 256 tokens: 3.9x -> 2.4x faster
than re-reading). Choose with `kv-switch fit --window 1|2` (default: 1 for equal depth, 2 for a deeper receiver).

## Results in detail (Qwen3-0.6B -> Qwen3-1.7B, one layer per map)

The two models share a tokenizer, RoPE, layer count (28), KV heads (8) and head size (128), so their caches have
identical shapes. Quality is the big model's next-token loss on 64 held-out UltraChat conversations
(256-token history, 64-token continuation). Lower is better.

| big model continues from | loss | share of the gap closed |
|---|---|---|
| its own cache (re-reading the history) | 2.145 | 100% |
| **small model's cache, translated by kv-switch** | **2.429** | **69%** |
| no history at all | 3.062 | 0% |
| small model's cache plugged in as-is | 4.255 | worse than no history |

- **Naive reuse fails.** Even with identical shapes, plugging the small model's cache in is worse than no history.
- **A linear map per layer fixes most of it.** Fitted in closed form (ridge regression) on 100 conversations in about
  35 s on a MacBook; more data does not help (400 conversations: same 69%).
- **Six layers matter most.** Translating only one layer at a time, layers 16-21 hurt most. Using the big model's own
  cache for the six most critical layers (and translated caches elsewhere) reaches loss 2.140, as good as re-reading.
  (That hybrid still needs the big model's earlier layers, so it is a quality bound, not yet a speed-up.)

### Speed

Switching costs only the translation, because in a real switch the small model's cache already exists.

| history | big model re-reads | translate the cache | speed-up |
|---|---|---|---|
| 256 tokens | 0.118 s | 0.021 s | 5.6x |
| 1,024 tokens | 0.457 s | 0.082 s | 5.6x |
| 4,096 tokens | 2.032 s | 0.340 s | 6.0x |

(MacBook GPU, bf16, batch 1, median of 5 runs.) In a real two-turn chat (308 tokens of history), the switch took
0.085 s instead of 0.388 s, and the big model still knew the trip details from earlier in the chat.

## Use it

```python
from kv_switch import Switcher

from huggingface_hub import hf_hub_download
maps = hf_hub_download("loh0607/kv-switch-maps", "qwen3-0.6b_to_1.7b.w2.pt")
s = Switcher("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", maps=maps)
s.chat("I'm planning a 5-day trip to Japan in April with my sister...")   # small model answers
s.switch()                                                              # translate the cache (~6x faster than re-reading)
s.chat("Now give me a day-by-day plan")                                 # big model answers
s.switch(mode="reprefill")  # (on a fresh Switcher) the exact but slower baseline, for comparison
```

Fit and evaluate maps for another pair that shares a tokenizer (any sizes of one family):

```bash
kv-switch fit  --small Qwen/Qwen3-1.7B --big Qwen/Qwen3-4B --window 2 --out maps/qwen3-1.7b_to_4b.pt
kv-switch eval --small Qwen/Qwen3-1.7B --big Qwen/Qwen3-4B --maps maps/qwen3-1.7b_to_4b.pt
```

On a 17 GB laptop, a pair that doesn't fit in memory together can be fitted with `exp5_lowmem_pair.py`
(the small model runs first, then is freed before the big one loads).

Web demo: `pip install -e ".[demo]" && python app.py`

## Server prototype: a cross-model KV connector

`kv_switch/connector.py` follows the way LMCache plugs into vLLM: before prefill, the server asks the connector how
many prompt tokens it already has KV for, loads them, and stores new KV afterwards. LMCache only answers for the same
model. This connector also answers when the stored prefix came from a *different* compatible model, by translating
it. `examples/server_demo.py` serves a conversation on 0.6B and the next request on 1.7B:

| 1.7B request (1,042 tokens: 1,024 of history + a follow-up question) | KV reused | prefill time |
|---|---|---|
| no connector (re-read everything, today's default) | 0 | 0.576 s |
| **cross-model connector** | **1,024 (translated from 0.6B)** | **0.210 s (2.7x faster)** |

It is a standalone
prototype on Hugging Face transformers; inside vLLM it would implement the same three steps against paged KV blocks.

## Limits (honest)

- Four model pairs so far, three families: Qwen3 0.6B -> 1.7B and 1.7B -> 4B, Qwen2.5 0.5B -> 1.5B, SmolLM2 360M ->
  1.7B. The models must share a tokenizer; layer counts, KV heads, head sizes and RoPE may differ (layers are aligned
  by relative depth). A deeper receiver recovers less (57%).
- When the small model's cache is narrower than the big one's (Qwen2.5: 2x, SmolLM2: 6.4x per layer), plain maps fail
  (0% recall) and the trained maps need more training: 3000 steps at LR 3e-5 (15-40 min on a MacBook) reach 66.7% on
  Qwen2.5 (re-read 70%) and 80% on SmolLM2 (re-read 86.7%); 300 steps reach only 17% and 48%.
- Longer chats (12 unrelated turns, ~0.8-1.4k tokens) need training on longer chats too (`FILLMAX=12`, 1000 more
  steps). Then recall is 68.3% on Qwen2.5 (re-read 73.3%) and 80% on SmolLM2 (re-read 51.7%); Qwen3 0.6B -> 1.7B keeps
  96.7% without it (re-read 71.7%). Not yet tested beyond ~1.5k tokens or on 1.7B -> 4B.
- Exact facts (names, numbers) from earlier in the chat are recalled only 22-38% of the time after a switch (see the
  recall test above), even though the average loss closes 57-78% of the gap.
- Translated quality closes 69% of the gap, not 100%. In the demo chat the big model kept most details but repeated
  one detail the small model had got wrong, and produced one garbled word.
- It needs access to the caches, so it works for self-hosted open models, not closed APIs.
- Timings are on a MacBook GPU; server GPUs will differ.

## Related work

- DroidSpeak (arXiv 2411.02820): reuses KV caches across fine-tunes of the **same** architecture by recomputing ~11%
  of "critical" layers.
- Cache-to-Cache / C2C (Fu et al., ICLR 2026, arXiv 2510.03215): projects one model's cache into another's with a
  trained neural fuser and adds it to the receiver's own cache, so the receiver still prefills; the goal is better
  collaboration than text, not skipping the re-read. Its ablation (Table 8) matches the recall result above: replacing
  the receiver's cache with the projected cache alone ("Project") scored 20.7% average accuracy on four-option
  benchmarks, below chance, versus 44.9% when the receiver's own cache is kept. Replacing a cache loses most of the
  specific information, whether the map is linear (here) or a trained network (C2C).
- LMCache (vLLM) and prefix caching (llama.cpp, Ollama): reuse caches for the same model only.

## Reproduce

`exp1_baselines.py` (no history / naive reuse), `exp2_ridge.py` (fit + evaluate maps), `exp3_layers.py` (which layers
matter), `exp4_speed.py` (timing). Full numbers: [RESULTS.md](RESULTS.md).

MIT license.
