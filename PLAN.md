# kv-switch: switch models mid-conversation without re-reading the context

**Question.** A chat started on a small model. Halfway through, you want a bigger model. Today the bigger model must re-read
(prefill) the whole conversation. Can it instead start from the small model's KV cache, translated by a small learned map,
and how close does that get to re-reading?

## Closest work (read 26 Dec)
- **DroidSpeak** (arXiv 2411.02820, 2024): reuses KV caches across fine-tunes of the SAME architecture; recomputes ~11% "critical"
  layers, reuses the rest; 1.7-3.1x faster prefill, negligible quality loss. Naive full reuse drops quality >50%.
- **Cache-to-Cache / C2C** (ICLR 2026): different models; a learned fuser projects the sharer's KV into the receiver's space and
  fuses it INTO THE RECEIVER'S OWN CACHE (receiver still prefills). Goal: better collaboration than text; 2.5x faster than text relay.
- **Gap we test:** different SIZES of one family, receiver does NOT prefill; translated cache vs re-prefill. Quality and speed.

## Models (same family, free, run on the Mac GPU)
| model | layers | hidden | KV heads | head dim |
|---|---|---|---|---|
| Qwen3-0.6B (sender) | 28 | 1024 | 8 | 128 |
| Qwen3-1.7B (receiver) | 28 | 2048 | 8 | 128 |
| Qwen3-4B (harder receiver, later) | 36 | 2560 | 8 | 128 |
0.6B and 1.7B have IDENTICAL KV shapes and tokenizer -> naive reuse is directly testable; a map only fixes differences.

## Measurements (receiver = 1.7B, on the same contexts)
Next-token loss / agreement of the receiver on the continuation after a context, using:
1. its OWN cache (re-prefill)  = upper bound
2. NO context                 = lower bound
3. the sender's cache as-is   = naive reuse
4. translated cache (per-layer low-rank map on K and V, trained with the receiver frozen)  = ours
5. translated + recompute a few critical layers (DroidSpeak-style)
Report: how much of the gap (2 -> 1) each method closes, and prefill time saved.

## Day plan
- Day 1: setup, data (chat contexts), measurements 1-3.
- Day 2-3: train the map (method 4), then 5.
- Day 4: speed (time to first token) vs re-prefill, longer contexts; 4B receiver.
- Day 5-6: write-up (blog + repo + X thread).
