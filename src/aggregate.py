"""Turn the per-run JSON files into the report's tables, significance tests and charts."""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

from data import has_identity, load_hatecheck, load_hatexplain
from metrics import IDENT_NH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = [  # (column title, path into the run JSON, scale)
    ("Test acc", ("test", "acc"), 100), ("Test macro-F1", ("test", "macro_f1"), 100),
    ("Identity false alarms, HateXplain %", ("test", "ident_fpr"), 100),
    ("Identity false alarms, HateCheck %", ("hatecheck", "ident_false_alarm"), 100),
    ("HateCheck acc", ("hatecheck", "acc"), 100), ("HateCheck hateful recall", ("hatecheck", "hateful_recall"), 100),
    ("Rationale AUPRC", ("explain", "auprc"), 100), ("Rationale token-F1", ("explain", "token_f1"), 100),
]


def get(run, path):
    for p in path:
        run = run.get(p) if isinstance(run, dict) else None
    return run


def bootstrap(metric, a_preds, b_preds, n, reps=1000, seed=0):
    """Paired bootstrap of metric(a) - metric(b); each metric is averaged over the seeds."""
    rng = np.random.default_rng(seed)
    full = np.arange(n)
    diff = lambda idx: np.mean([metric(p, idx) for p in a_preds]) - np.mean([metric(p, idx) for p in b_preds])
    samples = np.array([diff(rng.integers(0, n, n)) for _ in range(reps)])
    p = 2 * min((samples <= 0).mean(), (samples >= 0).mean())
    return {"delta": float(diff(full)), "ci95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))],
            "p": float(min(1.0, max(p, 1 / reps)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(a.out, "runs", "*.json"))):
        r = json.load(open(path))
        runs[r["name"]].append(r)

    # Pick lambda on VALIDATION only, by a rule fixed before looking at test numbers:
    # among settings within 1 macro-F1 point of the best, take the fewest identity false alarms.
    lam_runs = {k: v for k, v in runs.items() if k.startswith("bert_rationale_lam")}
    chosen = None
    if lam_runs:
        val = {k: (np.mean([r["val"]["macro_f1"] for r in v]), np.mean([r["val"]["ident_fpr"] for r in v])) for k, v in lam_runs.items()}
        best_f1 = max(f for f, _ in val.values())
        chosen = min((k for k in val if val[k][0] >= best_f1 - 0.01), key=lambda k: val[k][1])

    summary = {}
    for name, rs in runs.items():
        summary[name] = {"n_seeds": len(rs), "train_seconds": float(np.mean([r["train_seconds"] for r in rs]))}
        for title, path, scale in COLS:
            vals = [get(r, path) for r in rs]
            if vals[0] is not None:
                summary[name][title] = [float(np.mean(vals) * scale), float(np.std(vals) * scale)]
    order = sorted(summary, key=lambda k: (not k.startswith(("tfidf", "bilstm")), k))
    lines = ["| Method | seeds | " + " | ".join(t for t, _, _ in COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for name in order:
        cells = [f"{summary[name][t][0]:.1f} ± {summary[name][t][1]:.1f}" if t in summary[name] else "n/a" for t, _, _ in COLS]
        lines.append(f"| {name}{' (selected λ)' if name == chosen else ''} | {summary[name]['n_seeds']} | " + " | ".join(cells) + " |")

    # Significance: every BERT variant against plain BERT.
    sig = {}
    if "bert_plain" in runs:
        test, hc = load_hatexplain(os.path.join(ROOT, "data"))["test"], load_hatecheck(os.path.join(ROOT, "data"))
        y = np.array([r["label"] for r in test])
        ident_normal = np.array([r["label"] == 0 and has_identity(r["tokens"]) for r in test])
        hc_ident = np.array([r["functionality"] in IDENT_NH for r in hc])
        load = lambda name, key: [np.load(os.path.join(a.out, "preds", f"{name}_s{r['seed']}.npz"))[key].argmax(1) for r in runs[name]]
        f1 = lambda p, idx: f1_score(y[idx], p[idx], average="macro") * 100
        fpr_in = lambda p, idx: (p[ident_normal][idx] != 0).mean() * 100
        fpr_hc = lambda p, idx: (p[hc_ident][idx] != 0).mean() * 100
        for name in runs:
            if name.startswith("bert_") and name != "bert_plain":
                sig[name] = {
                    "test_macro_f1": bootstrap(f1, load(name, "test"), load("bert_plain", "test"), len(y)),
                    "ident_false_alarm_hatexplain": bootstrap(fpr_in, load(name, "test"), load("bert_plain", "test"), int(ident_normal.sum())),
                    "ident_false_alarm_hatecheck": bootstrap(fpr_hc, load(name, "hatecheck"), load("bert_plain", "hatecheck"), int(hc_ident.sum())),
                }
        lines += ["", "Paired bootstrap vs bert_plain (1000 resamples; delta, 95% CI, p):", "",
                  "| Method | Δ macro-F1 | Δ identity false alarms (HateXplain) | Δ identity false alarms (HateCheck) |", "|---|---|---|---|"]
        fmt = lambda s: f"{s['delta']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] p={s['p']:.3f}"
        for name in sorted(sig):
            lines.append(f"| {name} | " + " | ".join(fmt(sig[name][k]) for k in sig[name]) + " |")

    # Per-category HateCheck accuracy (mean over seeds) for the appendix.
    funcs = sorted(next(iter(runs.values()))[0]["hatecheck"]["per_functionality"])
    per_func = {n: {f: float(np.mean([r["hatecheck"]["per_functionality"][f] for r in rs]) * 100) for f in funcs} for n, rs in runs.items()}

    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"selected_lambda_run": chosen, "summary": summary, "significance": sig, "hatecheck_per_functionality": per_func}, f, indent=1)
    print("\n".join(lines).encode("ascii", "replace").decode())  # Windows consoles choke on Greek letters

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
        for title, fname in [("Test macro-F1", "macro_f1.png"), ("Identity false alarms, HateCheck %", "false_alarms_hatecheck.png"),
                             ("Identity false alarms, HateXplain %", "false_alarms_hatexplain.png")]:
            names = [n for n in order if title in summary[n]]
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.bar(names, [summary[n][title][0] for n in names], yerr=[summary[n][title][1] for n in names], color="#20808D", capsize=3)
            ax.set_title(title + " (mean ± sd over seeds)")
            plt.xticks(rotation=30, ha="right"); plt.tight_layout()
            fig.savefig(os.path.join(a.out, "figures", fname), dpi=150); plt.close(fig)
    except ImportError:
        print("matplotlib not installed; skipped charts")


if __name__ == "__main__":
    main()
