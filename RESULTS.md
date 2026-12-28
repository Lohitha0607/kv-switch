# kv-switch results

Receiver Qwen3-1.7B continues 64 held-out UltraChat conversations (256-token context, 64-token continuation).
Sender Qwen3-0.6B (identical KV shapes, same tokenizer and RoPE). Loss = receiver's next-token loss on the continuation.

| receiver starts from | loss | top-1 agreement with re-prefill | share of the (no context -> re-prefill) gap closed |
|---|---|---|---|
| its own cache (re-prefill) | 2.145 | 100% | 100% |
| **sender cache, ridge-translated (per-layer linear K/V maps, RoPE undone/redone)** | **2.429** | **74.5%** | **69%** |
| no context | 3.062 | 62.3% | 0% |
| sender cache as-is (naive reuse) | 4.255 | 39.4% | -130% (worse than no context) |

- Day 1 (26 Dec): naive reuse is worse than no context, even with identical shapes (matches DroidSpeak's warning).
- Day 2 (26 Dec): closed-form ridge maps (100 training chats, fit in 35 s on the Mac GPU) close 69% of the gap.
  400 chats: 68.9% -> the linear map is saturated; better maps or partial recompute are needed.

## Next
1. Per-layer ablation: which layers' translated caches hurt most? (DroidSpeak found ~11% "critical" layers.)
2. Recompute only the critical layers on the receiver, reuse translated caches elsewhere (quality vs prefill saved).
3. Train the maps end-to-end on the receiver's loss (gradients through the frozen receiver), maybe low-rank non-linear.
4. Time to first token: translated cache vs full re-prefill, at 256 / 1k / 4k tokens.
5. Harder pair: Qwen3-0.6B -> Qwen3-4B (36 layers: needs a layer alignment).

## Day 2b (26 Dec): which layers matter? (exp3_layers.py, ridge maps from 400 chats, 64 test chats)
Translated cache in ONE layer, receiver's own cache elsewhere (loss change vs all-own 2.145):
critical = layers 21 (+0.028), 19 (+0.022), 17 (+0.021), 20 (+0.021), 16 (+0.011); most others ~0 (+-0.005 = noise);
layers 26/27 translated alone LOWER the loss (-0.043 / -0.036).
Receiver's own cache only in the top-k critical layers, translated elsewhere:
| k | own layers | loss |
|---|---|---|
| 0 | none (all translated) | 2.430 |
| 1 | 21 | 2.363 |
| 3 | 21,19,17 | 2.271 |
| 4 | 21,19,17,20 | 2.236 |
| 6 | 21,19,17,20,16,11 | **2.140** (below full re-prefill 2.145) |
| 8 | + 18, 8 | **2.118** |
Reading: 6 of 28 layers carry most of the gap; with them restored, the sender's translated cache ADDS information
(like C2C's fused caches beating either model). Caveat: the receiver's own KV for layers 16-21 still needs its earlier
layers, so this hybrid is an upper bound, not yet a speedup. Next: recompute critical layers from a translated hidden
state (DroidSpeak's E-cache idea, plus a hidden-size map 1024 -> 2048).

## Day 3 (26 Dec): speed (exp4_speed.py; Mac GPU, bf16, batch 1, median of 5)
| context | receiver re-prefill | translate sender's cache | speed-up (cache already exists) | sender prefill + translate | speed-up |
|---|---|---|---|---|---|
| 256 | 0.118 s | 0.021 s | 5.6x | 0.080 s | 1.48x |
| 1,024 | 0.457 s | 0.082 s | 5.6x | 0.307 s | 1.49x |
| 4,096 | 2.032 s | 0.340 s | 6.0x | 1.434 s | 1.42x |
In a mid-chat switch the sender's cache already exists, so the switch costs only the translation: ~6x faster than
re-prefill at 4k tokens, at 69% of the quality gap closed (ridge maps). Translation is per-token linear, so the
speed-up should hold at longer contexts while re-prefill attention grows quadratically. (Timing on random tokens.)
Next: the 6-critical-layer hybrid as a real speedup (recompute only those layers from translated states).

## Day 3b (26 Dec): library + server prototype
- `kv_switch/` library: `Switcher` (chat on small, `switch()` to big by translating or re-reading), `fit_maps`, `translate_cache`.
- examples/demo.py (real 2-turn chat, 308 tokens): translate switch 0.085 s vs re-read 0.388 s (4.6x). Big model kept
  "5-day trip, with your sister" but repeated the small model's "Tokyo" (re-read version said Osaka) and one garbled word.
- kv_switch/connector.py (LMCache-style cross-model KV connector) + examples/server_demo.py: 1.7B request of 1,042 tokens
  reused 1,024 translated tokens from 0.6B: prefill 0.576 s -> 0.210 s (2.7x, includes the 18 new tokens).
- app.py: Gradio web demo (switch by translate or by re-read, shows timing).

## Day 3c (26 Dec): a deeper receiver, Qwen3-1.7B -> Qwen3-4B (28 -> 36 layers; exp5/exp6, low-memory: models loaded one at a time)
32 held-out chats (256 history, 64 continuation). Re-read 2.003, no history 3.070.
| maps | fit chats | translated loss | gap closed |
|---|---|---|---|
| one sender layer per receiver layer (relative depth) | 60 | 2.674 | 37.1% |
| same | 180 | 2.658 | 38.6% (data is not the limit) |
| **two neighbouring sender layers per receiver layer (concatenated)** | 180 | **2.458** | **57.4%** |
Same-shape pair 0.6B -> 1.7B for comparison: 69% (re-verified with the generalized code: 69.1%, top-1 agreement 74%).
Loading both models at once thrashed the 17 GB Mac (90 min, unfinished); loading them one at a time finished in ~3 min.
- Library `window=2` (2 sender layers per receiver layer) on the same-depth pair 0.6B -> 1.7B: gap closed 69% -> 78.5%,
  top-1 agreement 74% -> 78.6%; switch at 256 tokens 3.9x -> 2.35x faster than re-read (more translation work).

## Day 4 (27 Dec): wider windows and a task-level recall test

- exp7_window.py: Qwen3-1.7B -> 4B with 3 sender layers per map: gap closed 61.2% (top-1 agreement 77.4%), up from
  57% with 2. 4 layers ran out of memory on the 17 GB Mac (ridge sums 4097x4097 per group) and was stopped.
- exp8_recall.py: plant a fact in turn 1, 2 unrelated UltraChat turns, then ask for it; 40 chats, 5 fact types,
  greedy answers, hit = the fact appears in the answer.
  - 0.6B -> 1.7B: re-read 85%, small own 100%, translated 32.5% (w1) / 37.5% (w2), no history 0%.
  - 1.7B -> 4B: re-read 100%, small own 85%, translated 22.5% (w2 and w3), no history 2.5%.
  - Failure mode: generic prior answers ("Whiskers", "12345", "3") or "I don't have that information"; cities
    (salient, common words) survive best.
- Lesson: average loss / gap closed overstates usefulness. Ridge maps minimise average error, so rare, specific
  tokens (names, numbers) are what gets lost. Next: train maps on a recall-style objective (loss on answers that
  depend on early facts), or keep the receiver's own cache for the few critical layers.
- C2C-style terminal layer alignment (receiver layer j reads sender layers from j-8, aligned from the output side;
  the first 9 receiver layers all read sender layers 0-1), 2 sender layers per map: gap closed 40.8% (top-1 agreement
  70.9%) vs 57% for depth alignment. For a cache that must REPLACE the receiver's, depth alignment is clearly better;
  C2C can use terminal alignment because it keeps the receiver's own cache for unmatched layers.

## Day 4b (27 Dec): maps trained on the big model's loss (exp9_train.py)
- 0.6B -> 1.7B, init from ridge w2 maps, 300 Adam steps (lr 1e-5), half UltraChat continuations, half fact-recall chats
  with templates and values disjoint from the test. 40 min on the Mac.
- Recall v1 (exp8 format): old maps 37.5% -> trained 100% (re-read 85%).
- Recall v2 (FORMAT=v2: different wording, fact inside a longer first message, no "please remember", Dolly filler,
  new fact types): re-read 92.5%, small model own cache 52.5%, old maps 47.5%, trained maps 92.5%.
- Caveat: on UltraChat continuations the trained maps reach loss 1.64, LOWER than re-reading (2.15). Training on the
  big model's loss lets the maps act like a learned prompt tuned to that data, so "gap closed" is no longer a fair
  measure for trained maps; use task tests on other data (recall v2) instead.
- Recall v2 on 100 chats: re-read 91%, small model own cache 55%, old maps 42%, trained maps 92%.

## Day 4c (27 Dec): a second family, SmolLM2-360M-Instruct -> 1.7B-Instruct (Llama architecture, shared tokenizer)
- The sender's cache is 6.4x smaller per layer (5 KV heads x 64 = 320) than the receiver's (32 x 64 = 2048); for the
  Qwen3 pair both are 1024. Receiver is shallower (24 vs 32 layers).
- Ridge maps: fail (loss 4.65 vs 2.18 with no history; recall v2 0%).
- Maps trained on the big model's loss (300 steps, 3 min): recall v2 48.3% (re-read 86.7%, small own 85%).
- Lesson: translation works best when the two caches are similar in size; a much smaller sender cache limits it.
- SmolLM2, 1000 training steps: recall v2 51.7% (300 steps: 48.3%). Training loss kept falling (1.87 -> 0.75) but recall barely moved: the smaller sender cache limits it.

## Day 4d (27 Dec): Qwen3-1.7B -> 4B trained maps (free Kaggle T4, kaggle/run.py)
- Low-rank (rank 64) update on the ridge w2 maps, 600 steps, lr 1e-4, fp16; 4 min of training once the GPU started.
- Recall v2 (60 held-out chats): re-read 85%, small model own cache 91.7%, ridge maps 1.7%, trained maps 90%.

## Day 5 (28 Dec): narrower sender caches just need longer training
Recall v2 (60 chats, held-out wording), maps trained with exp9_train.py from the ridge init, THINK=0.

| Pair | sender / receiver KV width per layer | ridge maps | 300 steps | 1000 steps | 3000 steps (LR 3e-5) | re-read | small own |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B -> 1.5B | 128 / 256 (2x) | 0% | 16.7% | 45% | **66.7%** | 70% | 66.7% |
| SmolLM2-360M -> 1.7B | 320 / 2048 (6.4x) | 0% | 48.3% | 51.7% (LR 1e-5) | **80%** | 86.7% | 85% |

Earlier I wrote that SmolLM2 was limited by its small cache. That was wrong: 1000 steps at LR 1e-5 was simply too
little training. Logs: results/q25_*.log, results/smol_*3k*.log; JSON: results/q25_recall_v2*.json, results/smol_recall_v2_3k.json.

## Day 6 (29 Dec): longer chats (Qwen3-0.6B -> 1.7B, recall v2, 60 chats each)
The maps were trained on chats with 2 unrelated turns between the fact and the question. Here the gap is 6 and 12 turns.

| filler turns | history tokens | small own | big re-reads | ridge w2 maps | trained w2 maps |
|---|---|---|---|---|---|
| 2 (100 chats, earlier) | short | 55% | 91% | 42% | 92% |
| 6 | 375-741 | 60% | 73.3% | 38.3% | **93.3%** |
| 12 | 795-1358 | 61.7% | 71.7% | 36.7% | **96.7%** |

Trained maps hold on chats up to ~1.4k tokens, longer than anything they were trained on, and here they beat the big model
re-reading the chat. Checked the answers by hand (first 10 of the 12-turn run): they state only the right fact (e.g. "Your
brother's name was **Emeka**."), no listing of every name; re-read misses are real confusions ("...a previous conversation
where I mentioned a brother name..."). Caveat: the maps were trained on recall-style chats (state a fact, ask about it later),
so they may favour stated facts more than a general-purpose switch would. This is likely the same effect as the Day 5 caveat
(trained maps reach loss 1.64, below re-reading's 2.15): training on the big model's loss lets the maps act like a
learned prompt, so beating re-read is partly that tuning, not only a faithful copy of the history. Files: results/recall_v2_0.6b_1.7b_filler{6,12}.json.

Same 12-turn test on the narrower-cache pairs (3000-step trained maps, which got 66.7% and 80% at 2 turns):

| pair | history tokens | small own | big re-reads | trained maps |
|---|---|---|---|---|
| Qwen3-0.6B -> 1.7B (same cache width) | 795-1358 | 61.7% | 71.7% | **96.7%** |
| Qwen2.5-0.5B -> 1.5B (sender cache 2x narrower) | 795-1358 | 35% | 73.3% | **30%** (was 66.7% at 2 turns) |
| SmolLM2-360M -> 1.7B (sender cache 6.4x narrower) | 806-1457 | 71.7% | 51.7% | 63.3% (was 80%) |

So the long-chat result does NOT hold for every pair. Qwen2.5 falls apart (30%, wrong facts like "red" for "teal"), about
where the small 0.5B model itself is (35%): when the sender forgets, the translated cache forgets too. SmolLM2 drops to
63%, still above its big model re-reading (51.7%, which often refuses: "as an AI, I don't have access...") but below the
small model's own 71.7%. Honest summary: long chats work for the same-width Qwen3 pair; narrower senders need training on
longer chats. Files: results/recall_v2_{q25,smol}_filler12.json.

Fix: train on longer chats. `exp9_train.py` got a `FILLMAX` option (recall items get 1..FILLMAX unrelated turns; default 3
as before). Qwen2.5, warm start from the 3000-step maps, FILLMAX=12, 1000 steps, LR 3e-5 (6 min on a MacBook):

| Qwen2.5-0.5B -> 1.5B | small own | big re-reads | trained 3000 steps (short chats) | + 1000 steps on long chats |
|---|---|---|---|---|
| 12 turns (795-1358 tokens) | 35% | 73.3% | 30% | **68.3%** |
| 2 turns (118-357 tokens) | 66.7% | 70% | 66.7% | **70%** |

So the long-chat drop was a training-data gap, not a hard limit: the translated cache now remembers far more than the
small model itself (68.3% vs 35%) and is close to re-reading, with no loss on short chats. The earlier guess ("when the
sender forgets, the translated cache forgets too") was wrong. Files: maps/qwen2.5-0.5b_to_1.5b.long.pt,
results/recall_v2_q25_long_filler{12,2}.json.

Same fix on SmolLM2 (warm start from 3000-step maps, FILLMAX=12, 1000 steps, 21 min):

| SmolLM2-360M -> 1.7B | small own | big re-reads | trained 3000 steps (short chats) | + 1000 steps on long chats |
|---|---|---|---|---|
| 12 turns (806-1457 tokens) | 71.7% | 51.7% | 63.3% | **80%** |
| 2 turns (121-365 tokens) | 85% | 86.7% | 80% | **85%** |

Both narrower-cache pairs now hold on long chats, with short chats unchanged or better.

Even longer (Qwen3-0.6B -> 1.7B, 24 unrelated turns, 1432-2342 tokens, maps trained on 1-3 turns): trained maps 78.3%,
big re-reads 65%, small own 66.7%, ridge 36.7%. Recall drops (96.7% at 12 turns) but stays above re-reading.
File: results/recall_v2_0.6b_1.7b_filler24.json.
