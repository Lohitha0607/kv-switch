"""Web demo: chat with Qwen3-0.6B, then switch to Qwen3-1.7B by translating its KV cache (or by re-reading, to compare)."""
import gradio as gr
from kv_switch import Switcher

MAPS = "maps/qwen3-0.6b_to_1.7b.pt"
state = {"s": None}


def new_chat():
    state["s"] = Switcher("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", maps=MAPS)
    return [], "Active model: **Qwen3-0.6B (small)**"


def send(msg, history):
    if state["s"] is None:
        new_chat()
    s = state["s"]
    reply = s.chat(msg, max_new_tokens=200)
    history = history + [{"role": "user", "content": msg}, {"role": "assistant", "content": f"[{s.active}] {reply}"}]
    return history, "", f"Active model: **{'Qwen3-1.7B (big)' if s.active == 'big' else 'Qwen3-0.6B (small)'}**"


def do_switch(mode):
    s = state["s"]
    if s is None or s.active == "big":
        return "Start a chat on the small model first."
    info = s.switch(mode)
    return f"Switched by **{mode}**: {info['tokens']} tokens of history handed to Qwen3-1.7B in **{info['seconds']} s**. Active model: **Qwen3-1.7B (big)**"


with gr.Blocks(title="kv-switch") as demo:
    gr.Markdown("# kv-switch\nStart on a small model, then hand the conversation to a bigger one **without re-reading it**: "
                "the small model's KV cache is translated with learned per-layer maps. Compare with re-reading.")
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
    b3.click(new_chat, None, [chat, status])

if __name__ == "__main__":
    demo.launch()
