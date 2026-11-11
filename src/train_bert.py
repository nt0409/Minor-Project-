"""Fine-tune BERT for hate / offensive / normal, with two optional fixes for identity-term bias.

--lam > 0     rationale-guided training: an extra loss pulls the model's attention
              (last layer, [CLS] row) towards the words human annotators highlighted.
--mask_p > 0  identity masking: during training, group names ("muslim", "gay", ...) are
              hidden with [MASK] with this probability, so the model cannot lean on them.
"""
import argparse
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data import IDENTITY_TERMS, load_hatecheck, load_hatexplain
from metrics import explain_metrics, hatecheck_metrics, save_run, split_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_batch(rows, tok, max_len, mask_p=0.0):
    words = [r["tokens"] for r in rows]
    if mask_p > 0:
        words = [[tok.mask_token if (w.lower() in IDENTITY_TERMS and random.random() < mask_p) else w for w in ws]
                 for ws in words]
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    # Human rationale spread over word-pieces and normalised to sum to 1 (a target attention distribution).
    target = torch.zeros(enc["input_ids"].shape)
    word_ids = []
    for i, r in enumerate(rows):
        wid = enc.word_ids(i)
        word_ids.append(wid)
        if r.get("rationale"):
            for j, w in enumerate(wid):
                if w is not None and w < len(r["rationale"]):
                    target[i, j] = r["rationale"][w]
            if target[i].sum() > 0:
                target[i] /= target[i].sum()
    labels = torch.tensor([r.get("label", 0) for r in rows])
    return enc, target, labels, word_ids


def cls_attention(out):
    """Last layer, averaged over heads, attention from [CLS] to every token: shape (batch, seq)."""
    return out.attentions[-1].mean(1)[:, 0, :]


@torch.no_grad()
def predict(model, tok, rows, max_len, dev, bs=256):
    """Class probabilities, plus a per-word importance score (summed word-piece attention)."""
    model.eval()
    probs, word_scores = [], []
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        enc, _, _, word_ids = make_batch(chunk, tok, max_len)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            out = model(**enc.to(dev), output_attentions=True)
        probs.append(out.logits.float().softmax(-1).cpu())
        att = cls_attention(out).float().cpu().numpy()
        for k, r in enumerate(chunk):
            s = np.zeros(len(r["tokens"]))
            for j, w in enumerate(word_ids[k]):
                if w is not None:
                    s[w] += att[k, j]
            word_scores.append(s)
    return torch.cat(probs).numpy(), word_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--lam", type=float, default=0.0, help="weight of the rationale (attention) loss")
    ap.add_argument("--mask_p", type=float, default=0.0, help="probability of masking an identity term")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="use only N training posts (smoke test)")
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data, hc = load_hatexplain(os.path.join(ROOT, "data")), load_hatecheck(os.path.join(ROOT, "data"))
    train = data["train"][:a.limit] if a.limit else data["train"]
    val = data["val"][:a.limit] if a.limit else data["val"]

    tok = AutoTokenizer.from_pretrained(a.model)
    # "eager" attention is needed so the model returns its attention weights.
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3, attn_implementation="eager").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    t0, best, best_f1, history = time.time(), None, -1, []
    for ep in range(a.epochs):
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        for i in range(0, len(order), a.bs):
            enc, target, labels, _ = make_batch([train[j] for j in order[i:i + a.bs]], tok, a.max_len, a.mask_p)
            enc, target, labels = enc.to(dev), target.to(dev), labels.to(dev)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                out = model(**enc, output_attentions=a.lam > 0)
            loss = torch.nn.functional.cross_entropy(out.logits.float(), labels)
            if a.lam > 0:
                has = target.sum(1) > 0  # only toxic posts carry human rationales
                if has.any():
                    att = cls_attention(out).float()[has]
                    loss = loss + a.lam * -(target[has] * torch.log(att + 1e-8)).sum(1).mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
        m = split_metrics(predict(model, tok, val, a.max_len, dev)[0], val)
        history.append(m["macro_f1"])
        print(f"[{a.name} s{a.seed}] epoch {ep + 1} val macro-F1 {m['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if m["macro_f1"] > best_f1:
            best_f1, best = m["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.time() - t0
    model.load_state_dict(best)

    test = data["test"][:a.limit] if a.limit else data["test"]
    pv, _ = predict(model, tok, val, a.max_len, dev)
    pt, test_scores = predict(model, tok, test, a.max_len, dev)
    ph, _ = predict(model, tok, hc, a.max_len, dev)
    metrics = {"val": split_metrics(pv, val), "test": split_metrics(pt, test), "hatecheck": hatecheck_metrics(ph, hc),
               "explain": explain_metrics(test_scores, test), "val_f1_per_epoch": history,
               "train_seconds": round(train_seconds, 1)}
    save_run(a.out, a.name, a.seed, vars(a), metrics, pt, ph)
    if a.save_model:
        path = os.path.join(a.out, "models", a.name)
        model.save_pretrained(path); tok.save_pretrained(path)


if __name__ == "__main__":
    main()
