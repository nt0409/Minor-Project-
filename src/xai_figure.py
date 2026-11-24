"""Figure for the XAI comparison: plausibility and faithfulness of four explainers on two models."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = json.load(open(os.path.join(ROOT, "results", "xai", "xai_summary.json")))
methods, names = ["attention", "ig", "lime", "shap"], ["Attention", "Integrated\nGradients", "LIME", "SHAP"]
models = [("bert_plain", "Plain BERT", "#9aa5b1"), ("bert_rationale_lam1", "BERT + rationale", "#2e6f9e")]

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax, key, title in [(axes[0], "auprc", "Plausibility: AUPRC vs. human words"),
                       (axes[1], "comprehensiveness", "Faithfulness: comprehensiveness")]:
    x = np.arange(len(methods))
    for k, (m, label, col) in enumerate(models):
        v = [100 * s[m][e][key] for e in methods]
        bars = ax.bar(x + (k - 0.5) * 0.38, v, 0.38, label=label, color=col)
        ax.bar_label(bars, fmt="%.1f", fontsize=6.5, padding=1)
    ax.set_xticks(x, names, fontsize=7.5)
    ax.set_title(title, fontsize=8.5)
    ax.set_ylim(40 if key == "comprehensiveness" else 60, 100 if key == "auprc" else 65)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout()
out = os.path.join(ROOT, "docs", "paper", "figs")
fig.savefig(os.path.join(out, "xai_compare.pdf"))
fig.savefig(os.path.join(ROOT, "results", "xai", "xai_compare.png"), dpi=200)
print("ok")
