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
- 27 Dec 21:55 Chart updated with both Qwen pairs (committed locally). Waiting on user: push + upload 4B trained maps.
- 27 Dec 21:45 Kaggle v2 DONE (600 steps, 0.41 s/step on T4, low-rank 64). Recall v2 (60 chats) 1.7B->4B: re-read 85%, small own 91.7%, ridge w2 maps 1.7%, TRAINED 90%. Trained maps work across depths (28->36 layers).
- 27 Dec 20:58 Kaggle v2 (1.7B->4B low-rank trained maps) RUNNING.
- 27 Dec 20:30 Post drafts written: ~/Desktop/notes/ai/x-posts/kv-switch-posts.md (Show HN, r/LocalLLaMA, LinkedIn). Kaggle still QUEUED. Local commits not pushed: SmolLM2 results + README limit.
- 27 Dec 20:16 SmolLM2 1000 steps: train loss 1.87 -> 0.75 but recall v2 only 48.3% -> 51.7% (re-read 86.7%). More steps barely help: the small sender cache is the limit. Stop SmolLM2 here.
- 27 Dec 20:00 Kaggle still QUEUED (~4h). SmolLM2 1000-step training + recall v2 started.
- 27 Dec 19:35 SmolLM2 recall v2 (60 chats): re-read 86.7%, small own 85%, ridge maps 0%, trained maps (300 steps, 3 min) 48.3%. Training helps a lot but a 6.4x smaller sender cache limits it. Next idea: longer training / more steps for SmolLM2; README limit note.
- 27 Dec 19:30 SmolLM2-360M -> 1.7B ridge: FAILS (gap -269%, loss 4.65 vs no-history 2.18). Cause: sender KV is 320 numbers/layer (5 heads x 64) vs receiver 2048 (32 heads x 64), 6.4x less; Qwen pair is 1024 -> 1024. Training maps on SmolLM2 (THINK=0), then recall v2 (N=60). Kaggle 4B still queued.
- 27 Dec 19:00 Kaggle v2 still QUEUED. Started queue item 4: SmolLM2-360M-Instruct -> 1.7B-Instruct (Llama arch, shared tokenizer, not gated) ridge fit + eval (results/smol_*.log).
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
- 28 Dec 03:53 Idle. Post drafts updated with the 4B line (90% vs 85%). Still waiting on user: push + upload 4B trained maps.
- 28 Dec 10:05 PUSHED (user OK): 4 commits to GitHub; uploaded maps/qwen3-1.7b_to_4b.w2.trained.pt to loh0607/kv-switch-maps.
- 28 Dec 18:56 Queue item 4 (another pair): Qwen2.5-0.5B -> 1.5B-Instruct (not gated; KV width 128 -> 256, 2x, between Qwen3 1x and SmolLM2 6.4x). Chain results/q25_chain.sh: ridge fit -> 300-step training (THINK=0) -> recall v2 N=60 (results/q25_*.log, q25_recall_v2.json).
- 28 Dec 19:26 Qwen2.5 ridge fit done (43 s, 28 receiver layers <- 24 sender). Training (300 steps) running.
- 28 Dec 19:48 Qwen2.5-0.5B -> 1.5B RESULT (recall v2, 60 chats): re-read 70%, small own 66.7%, ridge maps 0%, trained maps (300 steps) 16.7%. Fails like SmolLM2. Pattern: equal KV width (Qwen3, 1024 -> 1024) works; 2x (Qwen2.5, 128 -> 256) and 6.4x (SmolLM2) fail. Trying 1000 steps at LR 3e-5 (results/q25_*1k*).
- 28 Dec 20:06 Qwen2.5 1000 steps (LR 3e-5, 4 min): train loss 1.0, recall v2 45% (300 steps 16.7%, re-read 70%, small own 66.7%). More training helps a lot here but still well below re-read. Next idea: 3000 steps / low-rank update like the 4B run.
- 28 Dec 20:28 Qwen2.5 3000 steps (LR 3e-5, 15 min): recall v2 66.7% = re-read 70% / small own 66.7% (300 steps 16.7%, 1000 steps 45%). So a 2x wider receiver cache is NOT a hard limit: it just needs ~10x more training. Started SmolLM2 3000 steps LR 3e-5 (results/smol_*3k*) to test the 6.4x case.
- 28 Dec 20:53 SmolLM2 3k training at step 1700/3000 (0.8 s/step, loss ~0.8). Recall follows.
- 28 Dec 21:19 SmolLM2 3000 steps (LR 3e-5, 39 min): recall v2 80% (re-read 86.7%, small own 85%; 300 steps 48.3%, 1000 steps 51.7% at LR 1e-5). So even the 6.4x narrower sender cache works with longer training + higher LR. All 3 pairs now close to re-read. Next: update README/RESULTS (the 'needs equal KV width' limit is wrong), chart.
- 28 Dec 21:58 Chart redrawn with all 4 pairs (assets/make_recall_chart.py), committed locally. Queue: nothing running; waiting on user 'push'.
- 28 Dec 22:54 Check: nothing running, no new results. Queue empty; waiting on user 'push' (bb05265, 6af7a06).
- 28 Dec 23:55 Check: nothing running, no new results. Queue empty; waiting on user 'push' (bb05265, 6af7a06).
- 29 Dec 00:53 Check: nothing running, no new results. Queue empty; waiting on user 'push' (bb05265, 6af7a06).
- 29 Dec 01:54 Check: nothing running, no new results. Queue empty; waiting on user 'push' (bb05265, 6af7a06).
- 29 Dec 03:53 New test (queue done): longer chats. Qwen3 0.6B->1.7B recall v2, N=60, FILLER=6 (maps trained with 2 filler turns). Chain results/long_chain.sh -> results/recall_v2_0.6b_1.7b_filler6.json.
- 29 Dec 03:57 FILLER=6 (history 375-741 tokens, N=60): trained maps 93.3% vs re-read 73.3% (small own 60%, ridge 38.3%, none 0%). Trained maps hold on longer chats than they were trained on, and beat re-reading here (caveat: maps were trained on recall-style chats, so they may favour stated facts). Started FILLER=12 (results/long_chain12.sh).
- 29 Dec 04:03 FILLER=12 (795-1358 tokens): trained 96.7% vs re-read 71.7% (small own 61.7%, ridge 36.7%). Answers checked by hand: clean, single fact. RESULTS.md Day 6 written, committed locally. Next idea: same longer-chat test on 1.7B->4B and Qwen2.5/SmolLM2, or a non-recall task (summary / follow-up quality) to test the 'favours facts' caveat.
- 29 Dec 04:04 Started 1.7B->4B FILLER=12 recall (results/long_chain_4b.sh).
- 29 Dec 04:06 1.7B->4B FILLER=12 STOPPED in phase B: Mac swap 18.4/19.5 GB used (Claude Code also reaped the watcher for low memory). Rerun later when memory is free (close other apps), or run it on Kaggle T4.
- 29 Dec 04:24 Swap 5.7 GB. Not rerunning 4B locally. Started FILLER=12 recall for Qwen2.5 (trained3k) and SmolLM2 (trained3k), N=60 each (results/long_chain_small.sh).
- 29 Dec 04:30 FILLER=12 small pairs: Qwen2.5 trained3k 30% (re-read 73.3%, small own 35%; was 66.7% at 2 turns) = FAILS on long chats; SmolLM2 trained3k 63.3% (re-read 51.7%, small own 71.7%; was 80%). Long-chat win holds only for same-width Qwen3. Next idea: train narrower pairs on longer chats (exp9 with more filler), 4B long test on Kaggle.
- 29 Dec 04:30 exp9_train.py: new FILLMAX env (default 3 = old behaviour). Started Qwen2.5 long-chat training: warm start trained3k, FILLMAX=12, 1000 steps, LR 3e-5 -> maps/qwen2.5-0.5b_to_1.5b.long.pt, then recall FILLER=12 and FILLER=2 (results/q25_long_train.sh).
- 29 Dec 04:42 Qwen2.5 long training (FILLMAX=12, 1000 steps, 6 min): recall 12 turns 30% -> 68.3% (re-read 73.3%, small own 35%), 2 turns 66.7% -> 70% (= re-read). Fixed. Starting the same for SmolLM2.
- 29 Dec 04:43 Started SmolLM2 long training (results/smol_long_train.sh, warm start trained3k, FILLMAX=12, 1000 steps).
- 29 Dec 04:45 SmolLM2 long training at step 100/1000 (0.77 s/step, ~12 min left), swap 6.3 GB ok.
- 29 Dec 05:11 SmolLM2 long training (21 min): 12 turns 63.3% -> 80% (re-read 51.7%, small own 71.7%), 2 turns 80% -> 85% (re-read 86.7%). README limits + RESULTS updated, committed. Queue next: 1.7B->4B long-chat test needs Kaggle T4 (Mac ran out of memory) = needs user OK to upload a Kaggle notebook; longer chats (2-4k tokens).
- 29 Dec 05:11 Started Qwen3 0.6B->1.7B FILLER=24 recall (results/long_chain24.sh).
- 29 Dec 05:20 Qwen3 FILLER=24 (1432-2342 tokens): trained 78.3% (was 96.7% at 12), re-read 65%, small own 66.7%. Next: Qwen3 long training FILLMAX=24 (results/q3_long_train.sh).
- 29 Dec 09:18 STOPPED Qwen3 long training (FILLMAX=24): 56 s/step at step 50 (should be <1), swap 12 GB. 2.3k-token histories + backward through 1.7B is too much for the 17 GB Mac with other apps open. Rerun on Kaggle T4 (needs OK) or with FILLMAX=12.
- 29 Dec 09:18 Check: nothing running. Swap still high, so no new local job. Waiting on user: push (7 commits), ok kaggle (4B long test, Qwen3 FILLMAX=24 training).
