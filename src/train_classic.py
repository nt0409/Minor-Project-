"""Baselines: TF-IDF + Logistic Regression (classic ML) and a BiLSTM (classic DL)."""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import load_hatecheck, load_hatexplain
from metrics import hatecheck_metrics, save_run, split_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_tfidf(data, hc, seed):
    text = lambda rows: [" ".join(r["tokens"]) for r in rows]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    xtr = vec.fit_transform(text(data["train"]))
    clf = LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(xtr, [r["label"] for r in data["train"]])
    return [clf.predict_proba(vec.transform(text(rows))) for rows in (data["val"], data["test"], hc)]


class BiLSTM(nn.Module):
    def __init__(self, vocab, emb=200, hid=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(2 * hid, 3)

    def forward(self, x):
        h, _ = self.lstm(self.drop(self.emb(x)))
        h = h.masked_fill((x == 0).unsqueeze(-1), -1e4).max(1).values  # max-pool over words
        return self.out(self.drop(h))


def run_bilstm(data, hc, seed, epochs, limit):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train = data["train"][:limit] if limit else data["train"]
    counts = Counter(t for r in train for t in r["tokens"])
    vocab = {w: i + 2 for i, (w, c) in enumerate(counts.most_common()) if c >= 2}  # 0 pad, 1 unknown

    def encode(rows, max_len=70):
        x = torch.zeros(len(rows), max_len, dtype=torch.long)
        for i, r in enumerate(rows):
            ids = [vocab.get(t, 1) for t in r["tokens"][:max_len]] or [1]
            x[i, : len(ids)] = torch.tensor(ids)
        return x

    def predict(model, x):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(x[i:i + 512].to(dev)).softmax(-1).cpu() for i in range(0, len(x), 512)]).numpy()

    xtr, ytr = encode(train), torch.tensor([r["label"] for r in train])
    sets = [encode(rows) for rows in (data["val"], data["test"], hc)]
    model = BiLSTM(len(vocab) + 2).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_f1 = None, -1
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = nn.functional.cross_entropy(model(xtr[idx].to(dev)), ytr[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        f1 = split_metrics(predict(model, sets[0]), data["val"])["macro_f1"]
        print(f"epoch {ep + 1} val macro-F1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return [predict(model, x) for x in sets]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tfidf_lr", "bilstm"], required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="use only N training posts (smoke test)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    data, hc = load_hatexplain(os.path.join(ROOT, "data")), load_hatecheck(os.path.join(ROOT, "data"))
    t0 = time.time()
    if a.model == "tfidf_lr":
        pv, pt, ph = run_tfidf(data, hc, a.seed)
    else:
        pv, pt, ph = run_bilstm(data, hc, a.seed, a.epochs, a.limit)
    metrics = {"val": split_metrics(pv, data["val"]), "test": split_metrics(pt, data["test"]),
               "hatecheck": hatecheck_metrics(ph, hc), "train_seconds": round(time.time() - t0, 1)}
    save_run(a.out, a.model, a.seed, vars(a), metrics, pt, ph)
