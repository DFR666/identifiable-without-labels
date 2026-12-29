"""Figure 7: AGME vs mean-score and anchor baselines across 16 cells."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
e = json.load(open(os.path.join(OUT, "e29_agme.json")))
rows = e["cells"]
cells = list(rows.keys())
x = np.arange(len(cells)); w = 0.2
fig, ax = plt.subplots(figsize=(11.0, 4.0))
ax.bar(x - 1.5 * w, [rows[c]["agme"]["r"] for c in cells], w, color="#009E73", label="AGME")
ax.bar(x - 0.5 * w, [rows[c]["mean_sig"] for c in cells], w, color="#E69F00", label="mean sigmoid")
ax.bar(x + 0.5 * w, [rows[c]["mean_cs"] for c in cells], w, color="#0072B2", label="mean clip-softmax")
ax.bar(x + 1.5 * w, [rows[c]["anchor"] for c in cells], w, color="#999999", label="anchor")
for i, c in enumerate(cells):
    if rows[c]["gated"]:
        ax.text(i, 1.005, "G", ha="center", va="bottom", fontsize=6, color="#009E73")
ax.set_xticks(x); ax.set_xticklabels([c.replace("/", "\n") for c in cells], fontsize=6.5)
ax.set_ylim(0, 1.08); ax.set_ylabel("Pearson r across species")
ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
ax.set_title("AGME versus mean-score and anchor baselines (G = sigmoid gate open)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figs", "ms_fig7_agme.png"), dpi=220, bbox_inches="tight")
print("saved ms_fig7_agme.png")
