"""Figures for the hybrid quantum-classical model: circuit, architecture, results.

python src/quantum_figures.py            -> results/quantum/figs/*.png and docs/paper/figs/*.pdf
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, "results", "quantum")
FIG = os.path.join(Q, "figs")
PAPER = os.path.join(ROOT, "docs", "paper", "figs")
INK, BLUE, TEAL, GREY, ORANGE = "#1F2937", "#2563EB", "#0F766E", "#9CA3AF", "#D97706"


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(PAPER, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(PAPER, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def circuit_figure(n_q=8, n_layers=3):
    dev = qml.device("default.qubit", wires=n_q)

    @qml.qnode(dev)
    def circuit(x, w):
        qml.AngleEmbedding(x, wires=range(n_q), rotation="Y")
        qml.StronglyEntanglingLayers(w, wires=range(n_q))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_q)]

    x, w = np.zeros(n_q), np.zeros((n_layers, n_q, 3))
    fig, _ = qml.draw_mpl(circuit, decimals=None, style="pennylane", level="device")(x, w)
    fig.set_size_inches(16, 5)
    save(fig, "q_circuit")


def box(ax, x, y, w, h, text, color, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=INK, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.4))


def architecture_figure():
    fig, ax = plt.subplots(figsize=(15, 2.9))
    ax.set_xlim(0, 15)
    ax.set_ylim(1.2, 3.7)
    ax.axis("off")
    y, h = 1.6, 1.3
    items = [(0.1, 1.9, "Post\n(word tokens)", GREY),
             (2.4, 2.3, "BERT encoder\n(rationale-guided\nattention, λ = 1)", BLUE),
             (5.1, 1.7, "[CLS] pooled\nvector (768)", BLUE),
             (7.2, 1.9, "Projection 768 → 8\nBN, (π/2)·tanh", TEAL),
             (9.5, 2.4, "Variational quantum\ncircuit: 8 qubits,\n3 entangling layers", ORANGE),
             (12.3, 2.5, "⟨Z⟩ of 8 qubits →\nLinear 8 → 3\nnormal / offensive / hate", TEAL)]
    for i, (x, w, t, c) in enumerate(items):
        box(ax, x, y, w, h, t, c)
        if i:
            px, pw = items[i - 1][0], items[i - 1][1]
            arrow(ax, px + pw + 0.03, x - 0.03, y + h / 2)
    ax.text(3.45, 3.3, "Stage 1: classical encoder (fine-tuned with human rationales)", ha="center", fontsize=10, color=INK)
    ax.text(10.7, 3.3, "Stage 2: hybrid quantum-classical head (trained on frozen features)", ha="center", fontsize=10, color=INK)
    ax.plot([7.0, 7.0], [1.3, 3.6], color=GREY, lw=1, ls="--")
    save(fig, "q_architecture")


def results_figure():
    heads = json.load(open(os.path.join(Q, "heads.json")))
    kinds = [("linear", "Linear head\n(2,307 params)", "#D9D9D9"), ("classical", "Classical head\n(6,251 params)", "#8C8C8C"),
             ("quantum", "Quantum head\n(6,251 params)", "#262626")]
    encs = [("bert_plain", "Plain BERT encoder"), ("bert_rationale_lam1", "Rationale-guided encoder")]
    metrics = [("test", "macro_f1", "HateXplain macro-F1 (%)"), ("hatecheck", "acc", "HateCheck accuracy (%)"),
               ("hatecheck", "ident_false_alarm", "HateCheck identity false alarms (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (split, key, title) in zip(axes, metrics):
        for j, (kind, label, color) in enumerate(kinds):
            vals = []
            for enc, _ in encs:
                v = [heads[k][split][key] * 100 for k in heads if k.startswith(f"{enc}|{kind}|")]
                vals.append((np.mean(v), np.std(v)))
            xs = np.arange(len(encs)) + (j - 1) * 0.26
            ax.bar(xs, [m for m, _ in vals], 0.24, yerr=[s for _, s in vals], color=color, edgecolor="black", lw=0.6,
                   label=label.replace("\n", " "), capsize=3)
            for x, (m, sd) in zip(xs, vals):
                ax.text(x, m + sd + 0.25, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(encs)))
        ax.set_xticklabels([e[1] for e in encs], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        lo = min(p.get_height() for p in ax.patches)
        hi = max(p.get_height() for p in ax.patches)
        ax.set_ylim(max(0, lo - 8) if key != "ident_false_alarm" else 0, hi + (2.5 if key != "ident_false_alarm" else 4.5))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "q_results")


def ablation_figure():
    path = os.path.join(Q, "ablation.json")
    if not os.path.exists(path):
        return
    ab = json.load(open(path))
    qs = sorted({v["n_q"] for v in ab.values()})
    ls = sorted({v["n_layers"] for v in ab.values()})
    grid = np.full((len(ls), len(qs)), np.nan)
    for v in ab.values():
        grid[ls.index(v["n_layers"]), qs.index(v["n_q"])] = v["test_macro_f1"] * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    im = ax.imshow(grid, cmap="Greys", aspect="auto")
    for i in range(len(ls)):
        for j in range(len(qs)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=9,
                        color="white" if grid[i, j] > np.nanmean(grid) else "black")
    ax.set_xticks(range(len(qs)), [f"{q}" for q in qs])
    ax.set_yticks(range(len(ls)), [f"{l}" for l in ls])
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Entangling layers")
    ax.set_title("Test macro-F1 (%) of the quantum head", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.04)
    save(fig, "q_ablation")


def noise_figure():
    path = os.path.join(Q, "noise.json")
    if not os.path.exists(path):
        return
    nz = json.load(open(path))
    names = list(nz)
    labels = {"ideal": "Exact\nsimulation", "shots_1000": "1000\nshots", "shots_100": "100\nshots",
              "depol_0.001": "Noise\np=0.001", "depol_0.01": "Noise\np=0.01", "depol_0.05": "Noise\np=0.05"}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    v = [nz[n]["test_macro_f1"] * 100 for n in names]
    ax.bar(range(len(names)), v, color="#8C8C8C", edgecolor="black", lw=0.6)
    for i, x in enumerate(v):
        ax.text(i, x + 0.4, f"{x:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(names)), [labels.get(n, n) for n in names], fontsize=9)
    ax.set_ylim(min(v) - 10, max(v) + 3)
    ax.set_ylabel("HateXplain macro-F1 (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Quantum head under finite shots and depolarizing noise", fontsize=11)
    save(fig, "q_noise")


if __name__ == "__main__":
    circuit_figure()
    architecture_figure()
    for f in (results_figure, ablation_figure, noise_figure):
        try:
            f()
        except FileNotFoundError:
            pass
    print("figures in", FIG)
