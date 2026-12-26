"""Web demo: chat with Qwen3-0.6B, then switch to Qwen3-1.7B by translating its KV cache (or by re-reading, to compare)."""
import gradio as gr
from kv_switch import Switcher

import os
from huggingface_hub import hf_hub_download

# model pairs with trained maps: label -> (small, big, maps file in the maps repo)
PAIRS = {"Qwen3-0.6B -> Qwen3-1.7B": ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "qwen3-0.6b_to_1.7b.w2.pt"),
         "Qwen3-1.7B -> Qwen3-4B (slow on CPU)": ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "qwen3-1.7b_to_4b.pt")}
MAPS_REPO = os.environ.get("KV_SWITCH_MAPS_REPO", "")      # e.g. "loh0607/kv-switch-maps"; empty = local ./maps
state = {"s": None, "pair": next(iter(PAIRS))}


def maps_path(fname):
    local = os.path.join("maps", fname)
    return local if os.path.exists(local) or not MAPS_REPO else hf_hub_download(MAPS_REPO, fname)


def new_chat(pair=None):
    state["pair"] = pair or state["pair"]
    small, big, fname = PAIRS[state["pair"]]
    state["s"] = Switcher(small, big, maps=maps_path(fname))
    return [], f"Active model: **{small.split('/')[-1]} (small)**"


def send(msg, history):
    if state["s"] is None:
        new_chat()
    s = state["s"]
    reply = s.chat(msg, max_new_tokens=200)
    history = history + [{"role": "user", "content": msg}, {"role": "assistant", "content": f"[{s.active}] {reply}"}]
    small, big, _ = PAIRS[state["pair"]]
    name = (big if s.active == "big" else small).split("/")[-1]
    return history, "", f"Active model: **{name} ({s.active})**"


def do_switch(mode):
    s = state["s"]
    if s is None or s.active == "big":
        return "Start a chat on the small model first."
    info = s.switch(mode)
    big = PAIRS[state["pair"]][1].split("/")[-1]
    return f"Switched by **{mode}**: {info['tokens']} tokens of history handed to {big} in **{info['seconds']} s**. Active model: **{big} (big)**"


with gr.Blocks(title="kv-switch") as demo:
    gr.Markdown("# kv-switch\nStart on a small model, then hand the conversation to a bigger one **without re-reading it**: "
                "the small model's KV cache is translated with learned per-layer maps. Compare with re-reading.")
    pair = gr.Dropdown(list(PAIRS), value=state["pair"], label="Model pair")
    status = gr.Markdown("Active model: **Qwen3-0.6B (small)**")
    chat = gr.Chatbot(height=420)
    box = gr.Textbox(placeholder="Type a message and press Enter")
    with gr.Row():
        b1 = gr.Button("Switch to 1.7B (translate cache)", variant="primary")
        b2 = gr.Button("Switch to 1.7B (re-read history)")
        b3 = gr.Button("New chat")
    box.submit(send, [box, chat], [chat, box, status])
    b1.click(lambda: do_switch("translate"), None, status)
    b2.click(lambda: do_switch("reprefill"), None, status)
    b3.click(new_chat, pair, [chat, status])
    pair.change(new_chat, pair, [chat, status])

if __name__ == "__main__":
    demo.launch()
