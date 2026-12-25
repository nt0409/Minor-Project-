"""Hybrid quantum-classical hate speech detector (QR-BERT). Runs on CPU with a PennyLane simulator.

Pipeline
  1. A fine-tuned BERT encoder (plain, or rationale-guided) turns each post into its 768-d pooled [CLS] vector.
  2. A small projection compresses it to n_q numbers, which are standardised (batch normalisation without
     trainable parameters) and squashed to angles in (-pi/2, pi/2). Without the standardisation the angles
     saturate at +-pi and the circuit receives almost no information.
  3. A variational quantum circuit (VQC) on n_q qubits: AngleEmbedding (RY rotations) followed by
     L StronglyEntanglingLayers (3 trainable rotations per qubit per layer + a ring of CNOTs).
  4. The Pauli-Z expectation of every qubit goes to a linear read-out with 3 outputs
     (normal / offensive / hatespeech).

Heads compared on the same frozen features (all trained the same way):
  linear     the standard BERT head, Linear(768 -> 3)
  classical  parameter-matched classical head: same projection and scaling, an n_q x n_q tanh layer in place of
             the circuit (n_q*n_q + n_q parameters; 72 for 8 qubits, exactly the 72 circuit weights at L = 3)
  quantum    the VQC head (L * n_q * 3 circuit weights)

Usage
  python src/quantum.py features            # cache encoder features (about 10 min per encoder on CPU)
  python src/quantum.py train               # 3 heads x 2 encoders x 3 seeds
  python src/quantum.py ablation            # qubits x layers grid on the rationale encoder
  python src/quantum.py noise               # depolarizing noise and finite-shot read-out
"""
import argparse
import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_hatecheck, load_hatexplain
from metrics import hatecheck_metrics, split_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "quantum")
ENCODERS = ["bert_plain", "bert_rationale_lam1"]


# ----------------------------------------------------------------------------- heads
def make_circuit(n_q, n_layers, noise=0.0, shots=None):
    dev = qml.device("default.mixed" if noise else "default.qubit", wires=n_q, shots=shots)

    @qml.qnode(dev, interface="torch", diff_method="backprop" if not (noise or shots) else "best")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_q), rotation="Y")
        for l in range(n_layers):
            qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(n_q))
            if noise:
                for w in range(n_q):
                    qml.DepolarizingChannel(noise, wires=w)
        return [qml.expval(qml.PauliZ(w)) for w in range(n_q)]

    return circuit


class VQC(nn.Module):
    def __init__(self, n_q, n_layers):
        super().__init__()
        self.n_q, self.n_layers = n_q, n_layers
        self.weights = nn.Parameter(0.1 * torch.randn(n_layers, n_q, 3))
        self.set_backend()

    def set_backend(self, noise=0.0, shots=None):
        self.circuit = make_circuit(self.n_q, self.n_layers, noise, shots)
        self.hardware_sim = bool(noise or shots)

    def forward(self, x):
        if getattr(self, "hardware_sim", False):  # float64 so that sampled probabilities sum to one
            out = self.circuit(x.double(), self.weights.double())
        else:
            out = self.circuit(x, self.weights)
        return torch.stack(out, -1).float()


class Head(nn.Module):
    """kind: linear | classical | quantum. Input: pooled 768-d BERT vector. Output: 3 logits."""

    def __init__(self, kind, n_q=8, n_layers=3, d=768):
        super().__init__()
        self.kind, self.n_q, self.n_layers = kind, n_q, n_layers
        if kind == "linear":
            self.out = nn.Linear(d, 3)
            return
        self.proj = nn.Linear(d, n_q)
        self.norm = nn.BatchNorm1d(n_q, affine=False)  # no trainable parameters
        self.core = VQC(n_q, n_layers) if kind == "quantum" else nn.Sequential(nn.Linear(n_q, n_q), nn.Tanh())
        self.out = nn.Linear(n_q, 3)

    def forward(self, x):
        if self.kind == "linear":
            return self.out(x)
        return self.out(self.core(self.angles(x)))

    def angles(self, x):
        return (math.pi / 2) * torch.tanh(self.norm(self.proj(x)))

    def n_params(self):
        core = sum(p.numel() for p in self.core.parameters()) if self.kind != "linear" else 0
        return {"total": sum(p.numel() for p in self.parameters()), "core": core}

    def config(self):
        return {"kind": self.kind, "n_q": self.n_q, "n_layers": self.n_layers}


def load_head(path):
    ck = torch.load(path, weights_only=False)
    h = Head(**ck["config"])
    h.load_state_dict(ck["state"])
    return h.eval()


class PooledHead(nn.Module):
    """Drop-in replacement for BertForSequenceClassification.classifier (used by the XAI code)."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, pooled):
        return self.head(pooled)


# ----------------------------------------------------------------------------- features
@torch.no_grad()
def extract(enc_name, data, hc, max_len=96, bs=128):
    path = os.path.join(ROOT, "results", "models", enc_name)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval()
    feats = {}
    for split, rows in [("train", data["train"]), ("val", data["val"]), ("test", data["test"]), ("hatecheck", hc)]:
        out, t0 = [], time.time()
        for i in range(0, len(rows), bs):
            words = [r["tokens"] or [tok.pad_token] for r in rows[i:i + bs]]
            enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt")
            out.append(model.bert(**enc).pooler_output)
        feats[split] = torch.cat(out).numpy().astype(np.float32)
        print(f"  {enc_name} {split}: {feats[split].shape} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(os.path.join(OUT, f"feats_{enc_name}.npz"), **feats)


def load_feats(enc_name):
    z = np.load(os.path.join(OUT, f"feats_{enc_name}.npz"))
    return {k: torch.tensor(z[k]) for k in z.files}


# ----------------------------------------------------------------------------- training
def predict(head, x, bs=512):
    head.eval()
    with torch.no_grad():
        return torch.cat([head(x[i:i + bs]).softmax(-1) for i in range(0, len(x), bs)]).numpy()


def train_head(kind, feats, data, seed, n_q=8, n_layers=3, epochs=15, bs=64, lr=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = Head(kind, n_q, n_layers)
    lr = lr or (5e-3 if kind == "linear" else 1e-2)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    x, y = feats["train"], torch.tensor([r["label"] for r in data["train"]])
    best, best_state, t0 = -1, None, time.time()
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            loss = nn.functional.cross_entropy(head(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = split_metrics(predict(head, feats["val"]), data["val"])["macro_f1"]
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best, time.time() - t0


def evaluate(head, feats, data, hc):
    pt, ph = predict(head, feats["test"]), predict(head, feats["hatecheck"])
    return {"test": split_metrics(pt, data["test"]), "hatecheck": hatecheck_metrics(ph, hc)}, pt, ph


def cmd_train(a, data, hc):
    results = {}
    path = os.path.join(OUT, "heads.json")
    if os.path.exists(path):
        results = json.load(open(path))
    for enc in ENCODERS:
        feats = load_feats(enc)
        for kind in ["linear", "classical", "quantum"]:
            for seed in a.seeds:
                key = f"{enc}|{kind}|{seed}"
                if key in results:
                    continue
                head, val_f1, secs = train_head(kind, feats, data, seed, a.n_q, a.n_layers, a.epochs)
                m, pt, ph = evaluate(head, feats, data, hc)
                m.update({"val_macro_f1": val_f1, "seconds": round(secs, 1), "params": head.n_params()})
                results[key] = m
                torch.save({"config": head.config(), "state": head.state_dict()},
                           os.path.join(OUT, "heads", f"{enc}_{kind}_s{seed}.pt"))
                np.savez_compressed(os.path.join(OUT, "preds", f"{enc}_{kind}_s{seed}.npz"), test=pt, hatecheck=ph)
                print(f"{key}: test F1 {m['test']['macro_f1']:.4f} acc {m['test']['acc']:.4f} "
                      f"HC acc {m['hatecheck']['acc']:.4f} ident FA {m['hatecheck']['ident_false_alarm']:.4f} "
                      f"({secs:.0f}s)", flush=True)
                json.dump(results, open(path, "w"), indent=1)


def cmd_ablation(a, data, hc):
    path = os.path.join(OUT, "ablation.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    feats = load_feats("bert_rationale_lam1")
    for n_q in [2, 4, 6, 8, 10]:
        for n_layers in [1, 2, 3, 4]:
            key = f"{n_q}q_{n_layers}l"
            if key in results:
                continue
            head, val_f1, secs = train_head("quantum", feats, data, 1, n_q, n_layers, a.epochs)
            m, _, _ = evaluate(head, feats, data, hc)
            results[key] = {"n_q": n_q, "n_layers": n_layers, "val_macro_f1": val_f1,
                            "test_macro_f1": m["test"]["macro_f1"], "test_acc": m["test"]["acc"],
                            "hc_acc": m["hatecheck"]["acc"], "params": head.n_params(), "seconds": round(secs, 1)}
            print(key, results[key], flush=True)
            json.dump(results, open(path, "w"), indent=1)


def cmd_noise(a, data, hc):
    feats = load_feats("bert_rationale_lam1")
    head = load_head(os.path.join(OUT, "heads", "bert_rationale_lam1_quantum_s1.pt"))
    results = {}
    settings = [("ideal", 0.0, None), ("shots_1000", 0.0, 1000), ("shots_100", 0.0, 100),
                ("depol_0.001", 0.001, None), ("depol_0.01", 0.01, None), ("depol_0.05", 0.05, None)]
    for name, p, shots in settings:
        head.core.set_backend(p, shots)
        t0 = time.time()
        m, _, _ = evaluate(head, feats, data, hc)
        results[name] = {"p": p, "shots": shots, "test_macro_f1": m["test"]["macro_f1"],
                         "test_acc": m["test"]["acc"], "hc_acc": m["hatecheck"]["acc"],
                         "hc_ident_false_alarm": m["hatecheck"]["ident_false_alarm"]}
        print(name, results[name], f"{time.time() - t0:.0f}s", flush=True)
        json.dump(results, open(os.path.join(OUT, "noise.json"), "w"), indent=1)
    head.core.set_backend()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "train", "ablation", "noise"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n_q", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    for d in ["", "heads", "preds"]:
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    data, hc = load_hatexplain(os.path.join(ROOT, "data")), load_hatecheck(os.path.join(ROOT, "data"))
    if a.cmd == "features":
        for enc in ENCODERS:
            extract(enc, data, hc)
    else:
        {"train": cmd_train, "ablation": cmd_ablation, "noise": cmd_noise}[a.cmd](a, data, hc)


if __name__ == "__main__":
    main()
