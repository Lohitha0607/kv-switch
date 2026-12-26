"""A conversation is served by Qwen3-0.6B, then the next request for the same conversation goes to Qwen3-1.7B.
With the cross-model connector, 1.7B reuses 0.6B's stored KV (translated) instead of prefilling the history."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from kv_switch.connector import CrossModelConnector, KVStore, MiniServer

DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
models = {n: AutoModelForCausalLM.from_pretrained(f"Qwen/Qwen3-{n}", dtype=torch.bfloat16).to(DEV).eval() for n in ("0.6B", "1.7B")}
W = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "maps", "qwen3-0.6b_to_1.7b.pt"))

history = []
for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True):   # join chats until 1024 tokens
    ids = tok.apply_chat_template(r["messages"], tokenize=True)
    history += list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    if len(history) >= 1024:
        history = history[:1024]
        break
followup = tok.encode("<|im_start|>user\nSummarise what we discussed in one line.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

for label, conn in (("no connector (vLLM default: re-read)", None), ("cross-model connector", CrossModelConnector(KVStore(), models, {("0.6B", "1.7B"): W}))):
    srv = MiniServer(models, conn)
    srv.prefill("0.6B", history)                  # the conversation so far was served by the small model
    srv.prefill("0.6B", history)                  # warm-up / cached
    _, info = srv.prefill("1.7B", history + followup)
    print(f"{label:38s} -> 1.7B prompt {info['prompt_tokens']} tokens, reused {info['reused']} ({info['source']}), prefill {info['seconds']} s")
