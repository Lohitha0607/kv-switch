# kv-switch improvement loop

Goal: make kv-switch a repo people share. That needs (1) a result that fixes the recall problem, (2) a README that
shows the hook in 10 seconds, (3) posts (the user posts them). Each loop tick: check running jobs, act on the next
item in the queue, update State and Log below.

## Rules
- Free only (Mac MPS, free Kaggle T4). No paid APIs or GPUs.
- NO git push, NO PyPI/HF uploads, NO posting anywhere without the user's explicit OK. Commit locally with the
  noreply email (141408086+Lohitha0607@users.noreply.github.com); ask the user to say "push".
- Only one heavy model job at a time on the Mac (17 GB; swap fills fast). 4-layer windows on 1.7B->4B do not fit.
- Report numbers honestly, including failures. Keep the recall test (exp8) held out: never train on its templates.

## Queue (top = next)
1. exp9_train.py (0.6B->1.7B maps trained on the big model's loss, 50% recall items) -> then run exp8_recall.py with
   MAPS including maps/qwen3-0.6b_to_1.7b.w2.trained.pt, and a loss/gap eval (kv-switch eval --maps ...).
   If recall goes up clearly (e.g. 37.5% -> 60%+), that is the headline: "trained maps fix recall".
2. If (1) works: longer run (STEPS 1000+), then the same for 1.7B->4B on Kaggle T4 (both models fit in 16 GB).
3. README for sharing: one-sentence hook + one result image at the top (recall before/after, speed), 30-second
   quickstart, honest limits. Make a results chart (matplotlib PNG) and a short terminal GIF/asciinema of a switch.
4. Another model family with a shared tokenizer (Llama-3.2-1B -> 3B, or Gemma-3 1B -> 4B) to show it is general.
5. Drafts for the user to post: X thread (update with trained-map results), Show HN, r/LocalLLaMA post, blog post.
6. Optional: a pip-installable release (needs user OK for PyPI).

## State
- 27 Dec 15:00: published (GitHub + HF Space + maps). Recall test: translated 22-38% vs re-read 85-100%. 3-layer
  window 61% gap (1.7B->4B); terminal alignment worse (41%). exp9 training started 14:56 (log results/exp9_train.log).

## Log
- 27 Dec 18:35 Kaggle v1 ran then OOM in backward (T4 14.5 GB). v2 pushed: low-rank (rank 64) update U@V on top of frozen fp16 ridge maps, LR 1e-4, expandable_segments.
- 27 Dec 16:50 README: recall chart (assets/recall.png) + short story at top, committed locally (not pushed). Trained maps file not yet on HF (needs OK).
- 27 Dec 16:40 Recall v2 on 100 chats CONFIRMS: re-read 91%, small own 55%, old maps 42%, trained maps 92%. Kaggle 1.7B->4B still QUEUED. Next: README update (hook + chart) prepared locally.
- 27 Dec 16:08 Kaggle kernel lohithabalam/kv-switch-train v1 pushed (private, T4, fp16): 1.7B->4B maps, 600 steps, init from HF w2 maps. Recall v2 with N=100 running on the Mac (results/exp8_recall_v2_n100.log).
- 27 Dec 15:55 exp9 DONE (300 steps, 40 min). Recall v1 (same format as training, held-out values): 37.5% -> 100%.
  BUT loss eval: translated loss 1.64 < re-read 2.15 (gap 155%): the trained maps also act like an adapter tuned to
  UltraChat style, so the loss/gap metric is no longer a fair comparison. Fair check = recall v2 (different wording,
  fact inside a longer message, Dolly filler, new fact types): re-read 92.5%, small own 52.5%, old maps 47.5%,
  TRAINED MAPS 92.5% (= re-read). Next: confirm on more items / a third format, then 1.7B->4B on Kaggle, then README.
- 27 Dec 15:28 exp9 at step 225/300; slowed from 1.3 to 8 s/step (memory pressure). Training loss 2.0 -> ~0.9. Chained: exp8 recall with trained maps runs when exp9 ends (task byr8nocb5).
- 27 Dec 15:00 loop created.
