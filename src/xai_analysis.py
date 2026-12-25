"""Post-hoc explainability (XAI) analysis of the trained BERT models. Runs on CPU.

For every post, four explainers give each word an importance score for the "flagged"
score f(x) = 1 - P(normal):
  attention  last-layer [CLS] attention, averaged over heads (the model's own explanation)
  ig         Integrated Gradients on the word embeddings (Captum), [PAD] baseline, 50 steps
  lime       LIME: random word deletions + weighted linear model (lime.lime_base)
  shap       Kernel SHAP over word presence (shap.KernelExplainer)

Evaluation (ERASER, DeYoung et al. 2020):
  plausibility  AUPRC and token-F1 against the HateXplain human rationales
  faithfulness  comprehensiveness = f(x) - f(x without top-k words)        (higher is better)
                sufficiency       = f(x) - f(only the top-k words)          (lower is better)
                averaged over k = 1, 5, 10, 20, 50 % of the words (AOPC)
Identity audit on HateCheck's harmless identity sentences:
  share of the positive attribution that falls on group names, and how often a
  group name is the single most important word.

Usage:  python src/xai_analysis.py --models bert_plain bert_rationale_lam1 --n_posts 150
        python src/xai_analysis.py --models bert_rationale_lam1+quantum_s1 --out results/xai_quantum
"""
import argparse
import json
import os
import random
import time

import numpy as np
import shap
import torch
from captum.attr import LayerIntegratedGradients
from lime.lime_base import LimeBase
from sklearn.metrics import pairwise_distances
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import IDENTITY_TERMS, load_hatecheck, load_hatexplain
from metrics import IDENT_NH, explain_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ["attention", "ig", "lime", "shap"]
BINS = [0.01, 0.05, 0.10, 0.20, 0.50]


class Explainer:
    def __init__(self, path, max_len=96, n_samples=300, ig_steps=50):
        # "encoder+head" names a hybrid model: the BERT encoder with a trained head from results/quantum/heads
        path, _, head = path.partition("+")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, attn_implementation="eager", dtype=torch.float32).eval()
        if head:
            from quantum import PooledHead, load_head
            hp = os.path.join(ROOT, "results", "quantum", "heads", f"{os.path.basename(path)}_{head}.pt")
            self.model.classifier = PooledHead(load_head(hp))
        self.max_len, self.n_samples, self.ig_steps = max_len, n_samples, ig_steps
        self.lig = LayerIntegratedGradients(self._forward_ids, self.model.bert.embeddings.word_embeddings)

    def _forward_ids(self, input_ids, attention_mask):
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return 1 - logits.softmax(-1)[:, 0]

    @torch.no_grad()
    def flag_score(self, word_lists, bs=64):
        """f(x) = 1 - P(normal) for a list of word lists (an empty list is a valid input)."""
        out = []
        for i in range(0, len(word_lists), bs):
            chunk = [w if w else [self.tok.pad_token] for w in word_lists[i:i + bs]]
            enc = self.tok(chunk, is_split_into_words=True, truncation=True, max_length=self.max_len,
                           padding=True, return_tensors="pt")
            out.append(1 - self.model(**enc).logits.softmax(-1)[:, 0])
        return torch.cat(out).numpy()

    def _encode(self, words):
        enc = self.tok([words], is_split_into_words=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        return enc, enc.word_ids(0)

    @staticmethod
    def _to_words(token_scores, word_ids, n):
        s = np.zeros(n)
        for j, w in enumerate(word_ids):
            if w is not None:
                s[w] += token_scores[j]
        return s

    @torch.no_grad()
    def attention(self, words):
        enc, wid = self._encode(words)
        att = self.model(**enc, output_attentions=True).attentions[-1].mean(1)[0, 0].numpy()
        return self._to_words(att, wid, len(words))

    def ig(self, words):
        enc, wid = self._encode(words)
        ids = enc["input_ids"]
        special = torch.tensor([w is None for w in wid])
        base = torch.where(special, ids, torch.full_like(ids, self.tok.pad_token_id))
        attr = self.lig.attribute(ids, baselines=base, additional_forward_args=(enc["attention_mask"],),
                                  n_steps=self.ig_steps, internal_batch_size=self.ig_steps)
        return self._to_words(attr.sum(-1)[0].detach().numpy(), wid, len(words))

    def _kept(self, words, masks):
        return [[w for w, m in zip(words, row) if m] for row in masks]

    def lime(self, words, rng):
        d = len(words)
        # LIME's text sampling: for each sample, delete a uniformly chosen number of words.
        masks = np.ones((self.n_samples, d), dtype=int)
        for i in range(1, self.n_samples):
            masks[i, rng.choice(d, rng.integers(1, d + 1), replace=False)] = 0
        y = self.flag_score(self._kept(words, masks))[:, None]
        dist = pairwise_distances(masks, masks[:1], metric="cosine").ravel() * 100
        base = LimeBase(kernel_fn=lambda x: np.sqrt(np.exp(-(x ** 2) / 25 ** 2)), random_state=0)
        _, exp, _, _ = base.explain_instance_with_data(masks, y, dist, 0, num_features=d)
        s = np.zeros(d)
        for j, v in exp:
            s[j] = v
        return s

    def shap(self, words):
        d = len(words)
        f = lambda m: self.flag_score(self._kept(words, m.astype(int)))
        ex = shap.KernelExplainer(f, np.zeros((1, d)))
        ns = min(self.n_samples, 2 ** d + 2)
        return np.array(ex.shap_values(np.ones((1, d)), nsamples=ns, silent=True)).reshape(-1)[:d]

    def explain(self, words, rng):
        return {"attention": self.attention(words), "ig": self.ig(words),
                "lime": self.lime(words, rng), "shap": self.shap(words)}

    def faithfulness(self, words, scores):
        """ERASER comprehensiveness and sufficiency, averaged over the k bins (AOPC)."""
        d, full = len(words), None
        order = np.argsort(-scores)
        variants = [words]
        for b in BINS:
            top = set(order[:max(1, int(np.ceil(b * d)))])
            variants.append([w for j, w in enumerate(words) if j not in top])
            variants.append([w for j, w in enumerate(words) if j in top])
        f = self.flag_score(variants)
        full = f[0]
        comp = np.mean([full - f[1 + 2 * i] for i in range(len(BINS))])
        suff = np.mean([full - f[2 + 2 * i] for i in range(len(BINS))])
        return float(comp), float(suff)


def identity_audit(scores, words):
    pos = np.clip(scores, 0, None)
    ident = np.array([w.lower() in IDENTITY_TERMS for w in words])
    share = float(pos[ident].sum() / pos.sum()) if pos.sum() > 0 else 0.0
    return share, bool(ident[int(np.argmax(scores))])


def identity_occlusion(ex, rows):
    """Necessity of group names (Balkir et al. 2022 style): how many points of the flagged score
    disappear when every group name is deleted from a harmless identity sentence."""
    full = ex.flag_score([r["tokens"] for r in rows])
    without = ex.flag_score([[w for w in r["tokens"] if w.lower() not in IDENTITY_TERMS] for r in rows])
    has = np.array([any(w.lower() in IDENTITY_TERMS for w in r["tokens"]) for r in rows])
    d = (full - without)[has]
    return {"n": int(has.sum()), "mean_flag_score": float(full[has].mean()),
            "mean_drop": float(d.mean()), "share_drop_gt_10pts": float((d > 0.10).mean())}


def occlusion_only(a, ident):
    path = os.path.join(a.out, "xai_summary.json")
    summary = json.load(open(path)) if os.path.exists(path) else {}
    for name in a.models:
        ex = Explainer(os.path.join(a.model_dir, name))
        summary.setdefault(name, {})["identity_occlusion"] = identity_occlusion(ex, ident)
        print(name, summary[name]["identity_occlusion"], flush=True)
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    if all("_meta" in r for r in summary.values()):
        write_markdown(summary, os.path.join(a.out, "xai_summary.md"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["bert_plain", "bert_rationale_lam1"])
    ap.add_argument("--model_dir", default=os.path.join(ROOT, "results", "models"))
    ap.add_argument("--n_posts", type=int, default=150, help="HateXplain test posts with human rationales")
    ap.add_argument("--n_hatecheck", type=int, default=0, help="limit HateCheck identity sentences (0 = all)")
    ap.add_argument("--n_samples", type=int, default=300, help="LIME / SHAP samples per post")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "xai"))
    ap.add_argument("--occlusion_only", action="store_true", help="only add the group-name deletion audit")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(a.out, exist_ok=True)

    data, hc = load_hatexplain(os.path.join(ROOT, "data")), load_hatecheck(os.path.join(ROOT, "data"))
    posts = [r for r in data["test"] if r["rationale"] is not None
             and 0 < sum(x >= 0.5 for x in r["rationale"]) < len(r["tokens"]) and 3 <= len(r["tokens"]) <= 60]
    posts = random.Random(0).sample(posts, min(a.n_posts, len(posts)))
    ident = [r for r in hc if r["functionality"] in IDENT_NH and r["tokens"]]
    if a.n_hatecheck:
        ident = ident[:a.n_hatecheck]
    print(f"{len(posts)} HateXplain posts, {len(ident)} HateCheck identity sentences", flush=True)
    if a.occlusion_only:
        return occlusion_only(a, ident)

    summary = {}
    for name in a.models:
        ex, rng, t0 = Explainer(os.path.join(a.model_dir, name), n_samples=a.n_samples), np.random.default_rng(0), time.time()
        word_scores = {m: [] for m in METHODS}
        faith = {m: [] for m in METHODS}
        examples = []
        for i, r in enumerate(posts):
            e = ex.explain(r["tokens"], rng)
            for m in METHODS:
                word_scores[m].append(e[m])
                faith[m].append(ex.faithfulness(r["tokens"], e[m]))
            if i < 20:
                examples.append({"tokens": r["tokens"], "rationale": r["rationale"],
                                 **{m: np.round(e[m], 5).tolist() for m in METHODS}})
            if (i + 1) % 25 == 0:
                print(f"[{name}] HateXplain {i + 1}/{len(posts)} ({time.time() - t0:.0f}s)", flush=True)
        res = {}
        for m in METHODS:
            pl = explain_metrics(word_scores[m], posts)
            comp, suff = np.array(faith[m]).T
            res[m] = {"auprc": pl["auprc"], "token_f1": pl["token_f1"],
                      "comprehensiveness": float(comp.mean()), "sufficiency": float(suff.mean())}

        audit = {m: [] for m in METHODS}
        flagged = ex.flag_score([r["tokens"] for r in ident]) >= 0.5
        for i, r in enumerate(ident):
            e = ex.explain(r["tokens"], rng)
            for m in METHODS:
                audit[m].append(identity_audit(e[m], r["tokens"]))
            if (i + 1) % 50 == 0:
                print(f"[{name}] HateCheck {i + 1}/{len(ident)} ({time.time() - t0:.0f}s)", flush=True)
        for m in METHODS:
            share, top1 = np.array(audit[m], dtype=float).T
            res[m].update({"identity_share": float(share.mean()), "identity_top1": float(top1.mean()),
                           "identity_share_flagged": float(share[flagged].mean()) if flagged.any() else None})
        res["_meta"] = {"n_posts": len(posts), "n_hatecheck": len(ident), "n_flagged": int(flagged.sum()),
                        "seconds": round(time.time() - t0, 1)}
        summary[name] = res
        with open(os.path.join(a.out, f"examples_{name}.json"), "w") as f:
            json.dump(examples, f)
        print(name, json.dumps(res, indent=1), flush=True)

    with open(os.path.join(a.out, "xai_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    write_markdown(summary, os.path.join(a.out, "xai_summary.md"))


def write_markdown(summary, path):
    lines = ["| Model | Explainer | AUPRC | Token-F1 | Comprehensiveness (higher better) | Sufficiency (lower better) "
             "| Identity share on HateCheck | Identity word ranked first |", "|---|---|---|---|---|---|---|---|"]
    for name, res in summary.items():
        for m in METHODS:
            r = res[m]
            lines.append(f"| {name} | {m} | {100 * r['auprc']:.1f} | {100 * r['token_f1']:.1f} | "
                         f"{100 * r['comprehensiveness']:.1f} | {100 * r['sufficiency']:.1f} | "
                         f"{100 * r['identity_share']:.1f} | {100 * r['identity_top1']:.1f} |")
    meta = next(iter(summary.values()))["_meta"]
    lines.append(f"\n{meta['n_posts']} HateXplain test posts with human rationales; "
                 f"{meta['n_hatecheck']} harmless HateCheck identity sentences. All numbers in %.")
    occ = {n: r["identity_occlusion"] for n, r in summary.items() if "identity_occlusion" in r}
    if occ:
        lines += ["", "Group-name deletion audit on the harmless HateCheck identity sentences:", "",
                  "| Model | Mean flagged score | Mean drop when group names are deleted | Sentences with drop > 10 points |",
                  "|---|---|---|---|"]
        for n, o in occ.items():
            lines.append(f"| {n} | {100 * o['mean_flag_score']:.1f} | {100 * o['mean_drop']:.1f} | "
                         f"{100 * o['share_drop_gt_10pts']:.1f} |")
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
