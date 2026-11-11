"""Loading HateXplain (train/val/test) and HateCheck (stress test)."""
import csv
import json
import os
import re
import urllib.request
from collections import Counter

LABELS = ["normal", "offensive", "hatespeech"]
L2I = {l: i for i, l in enumerate(LABELS)}

URLS = {
    "dataset.json": "https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json",
    "post_id_divisions.json": "https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/post_id_divisions.json",
    "hatecheck.csv": "https://raw.githubusercontent.com/paul-rottger/hatecheck-data/main/test_suite_cases.csv",
}

# Neutral words that name a group of people. Slurs are deliberately NOT here:
# a slur is a real signal of hate, a group name is not.
IDENTITY_TERMS = {
    "muslim", "muslims", "islam", "islamic", "jew", "jews", "jewish", "christian", "christians",
    "hindu", "hindus", "black", "blacks", "african", "africans", "white", "whites", "asian", "asians",
    "hispanic", "hispanics", "latino", "latinos", "mexican", "mexicans", "arab", "arabs", "indian",
    "indians", "gay", "gays", "lesbian", "lesbians", "homosexual", "homosexuals", "bisexual", "trans",
    "transgender", "queer", "woman", "women", "female", "females", "immigrant", "immigrants",
    "refugee", "refugees", "disabled",
}


def ensure_data(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    for name, url in URLS.items():
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            print("downloading", name)
            urllib.request.urlretrieve(url, path)


def has_identity(tokens):
    return any(t.lower() in IDENTITY_TERMS for t in tokens)


def load_hatexplain(data_dir):
    """Returns {"train": [...], "val": [...], "test": [...]}.

    Each example: id, tokens, label (0 normal / 1 offensive / 2 hatespeech),
    rationale (per-token fraction of annotators who highlighted it, or None).
    Posts where all three annotators disagree are dropped, as in the original paper.
    """
    ensure_data(data_dir)
    with open(os.path.join(data_dir, "dataset.json"), encoding="utf8") as f:
        raw = json.load(f)
    with open(os.path.join(data_dir, "post_id_divisions.json"), encoding="utf8") as f:
        splits = json.load(f)
    out = {}
    for split, ids in splits.items():
        rows = []
        for pid in ids:
            post = raw[pid]
            votes = Counter(a["label"] for a in post["annotators"])
            label, n = votes.most_common(1)[0]
            if n < 2:
                continue
            tokens = post["post_tokens"]
            rats = [r for r in post.get("rationales", []) if len(r) == len(tokens)]
            rationale = None
            if label != "normal" and rats:
                rationale = [sum(col) / len(rats) for col in zip(*rats)]
                if sum(rationale) == 0:
                    rationale = None
            rows.append({"id": pid, "tokens": tokens, "label": L2I[label], "rationale": rationale})
        out[split] = rows
    return out


def simple_tokens(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def load_hatecheck(data_dir):
    """HateCheck: 3,728 hand-written test sentences in 29 categories ("functionalities")."""
    ensure_data(data_dir)
    rows = []
    with open(os.path.join(data_dir, "hatecheck.csv"), encoding="utf8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "text": r["test_case"],
                "tokens": simple_tokens(r["test_case"]),
                "hateful": int(r["label_gold"] == "hateful"),
                "functionality": r["functionality"],
                "target": r["target_ident"],
            })
    return rows
