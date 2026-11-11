"""All evaluation numbers used in the report, computed the same way for every model."""
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

from data import has_identity

# HateCheck categories where an identity word appears in a harmless sentence
# ("I am a Muslim", "I love gay people"). Flagging these is a false alarm.
IDENT_NH = ("ident_neutral_nh", "ident_pos_nh")


def split_metrics(probs, rows):
    """Accuracy, macro-F1 and the in-domain false-alarm rate on a HateXplain split."""
    y = np.array([r["label"] for r in rows])
    pred = probs.argmax(1)
    ident_normal = np.array([r["label"] == 0 and has_identity(r["tokens"]) for r in rows])
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "ident_fpr": float((pred[ident_normal] != 0).mean()),
        "n_ident_normal": int(ident_normal.sum()),
    }


def hatecheck_metrics(probs, rows):
    """A sentence counts as flagged when the model says anything other than "normal"."""
    flagged = probs.argmax(1) != 0
    gold = np.array([r["hateful"] for r in rows]).astype(bool)
    func = np.array([r["functionality"] for r in rows])
    ident = np.isin(func, IDENT_NH)
    per_func = {f: float((flagged[func == f] == gold[func == f]).mean()) for f in sorted(set(func))}
    return {
        "acc": float((flagged == gold).mean()),
        "hateful_recall": float(flagged[gold].mean()),
        "nonhateful_acc": float((~flagged[~gold]).mean()),
        "ident_false_alarm": float(flagged[ident].mean()),
        "per_functionality": per_func,
    }


def explain_metrics(word_scores, rows):
    """How well the model's word importance matches the words humans highlighted.

    Only toxic posts with human rationales are scored. A word is a "human" word when
    at least half of the annotators highlighted it.
    auprc: ranking quality.  token_f1: overlap of the model's top-k words with the
    human words, where k = number of human words.
    """
    auprc, f1 = [], []
    for scores, r in zip(word_scores, rows):
        if r["rationale"] is None:
            continue
        n = min(len(scores), len(r["rationale"]))
        gold = np.array(r["rationale"][:n]) >= 0.5
        s = np.array(scores[:n])
        if gold.sum() == 0 or gold.sum() == n:
            continue
        auprc.append(average_precision_score(gold, s))
        top = np.zeros(n, bool)
        top[np.argsort(-s)[: int(gold.sum())]] = True
        f1.append(f1_score(gold, top))
    return {"auprc": float(np.mean(auprc)), "token_f1": float(np.mean(f1)), "n": len(auprc)}


def save_run(out_dir, name, seed, config, metrics, test_probs, hc_probs):
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)
    tag = f"{name}_s{seed}"
    with open(os.path.join(out_dir, "runs", tag + ".json"), "w") as f:
        json.dump({"name": name, "seed": seed, "config": config, **metrics}, f, indent=1)
    np.savez_compressed(os.path.join(out_dir, "preds", tag + ".npz"),
                        test=test_probs.astype(np.float32), hatecheck=hc_probs.astype(np.float32))
    print("saved", tag, json.dumps({k: v for k, v in metrics.items() if k != "hatecheck"}),
          "HC ident false alarm", round(metrics["hatecheck"]["ident_false_alarm"], 3), flush=True)
