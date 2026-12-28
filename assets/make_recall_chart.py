# Recall chart for the README: fact recalled after the switch, per model pair (recall v2, held-out test).
import matplotlib.pyplot as plt

LABELS = ["No\nhistory", "Plain\nmaps", "Small model\n(own memory)", "Big model\nre-reads", "kv-switch\ntrained maps"]
COLOURS = ["#cccccc", "#e8a87c", "#bbbbbb", "#7f9ec9", "#2a9d8f"]
PAIRS = [("Qwen3-0.6B → 1.7B (100 chats)", [0, 42, 55, 91, 92]),
         ("Qwen3-1.7B → 4B (60 chats)", [0, 1.7, 91.7, 85, 90]),
         ("Qwen2.5-0.5B → 1.5B (60 chats)", [0, 0, 66.7, 70, 66.7]),
         ("SmolLM2-360M → 1.7B (60 chats)", [0, 0, 85, 86.7, 80])]

fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey=True)
for ax, (title, vals) in zip(axes.flat, PAIRS):
    bars = ax.bar(LABELS, vals, color=COLOURS)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontweight="bold", fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel("Fact recalled after the switch (%)", fontsize=12)
fig.suptitle("Does the big model remember a fact from earlier in the chat after the switch?", fontsize=16)
fig.text(0.01, 0.01, "Held-out test: different wording, facts and filler data from training. kv-switch skips the big "
         "model's re-read. Qwen2.5 and SmolLM2 maps: 3000 training steps.", fontsize=10, color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 0.96))
fig.savefig("assets/recall.png", dpi=100)
