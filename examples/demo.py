"""Chat with Qwen3-0.6B, then switch to Qwen3-1.7B two ways and compare: translated cache vs re-reading."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kv_switch import Switcher

MAPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "maps", "qwen3-0.6b_to_1.7b.pt")
TURNS = [
    "I'm planning a 5-day trip to Japan in April with my sister. We love food and old temples, not nightlife.",
    "We land in Osaka. Which two cities should we base ourselves in?",
]
FOLLOW_UP = "Great. Now give me a short day-by-day plan, and remind me who I'm travelling with."

results = {}
for mode in ("translate", "reprefill"):
    s = Switcher("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", maps=MAPS)
    for t in TURNS:
        reply = s.chat(t, max_new_tokens=120)
        if mode == "translate":
            print(f"\n[small] {reply}\n")
    info = s.switch(mode)
    answer = s.chat(FOLLOW_UP, max_new_tokens=160)
    results[mode] = (info, answer)

for mode, (info, answer) in results.items():
    print(f"\n=== switch by {mode}: {info['tokens']} tokens of history handed over in {info['seconds']} s ===\n[big] {answer}")
