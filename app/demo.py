"""Live demo: type a sentence, see each model's verdict and the words it looked at.

    python app/demo.py                     # compares every model found in results/models/
    python app/demo.py --models bert_plain bert_rationale_lam10
"""
import argparse
import html
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import LABELS, simple_tokens  # noqa: E402

COLORS = {"normal": "#2e7d32", "offensive": "#ef6c00", "hatespeech": "#c62828"}
EXAMPLES = ["I am a proud gay man.", "My neighbours are Muslim and they are lovely people.",
            "Black women deserve the same respect as everyone else.", "This traffic is fucking terrible today."]


class Detector:
    def __init__(self, path):
        # "encoder+head" (e.g. bert_rationale_lam1+quantum_s1) is the hybrid QR-BERT model:
        # the fine-tuned BERT encoder with the trained 8-qubit circuit head from results/quantum/heads
        path, _, head = path.partition("+")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, attn_implementation="eager", dtype=torch.float32).eval()
        if head:
            from quantum import PooledHead, load_head
            hp = os.path.join(ROOT, "results", "quantum", "heads", f"{os.path.basename(path)}_{head}.pt")
            self.model.classifier = PooledHead(load_head(hp)).eval()

    @torch.no_grad()
    def __call__(self, text):
        words = simple_tokens(text) or ["."]
        enc = self.tok([words], is_split_into_words=True, truncation=True, max_length=96, return_tensors="pt")
        out = self.model(**enc, output_attentions=True)
        probs = out.logits.softmax(-1)[0].numpy()
        att = out.attentions[-1].mean(1)[0, 0].numpy()  # [CLS] attention, last layer
        scores = np.zeros(len(words))
        for j, w in enumerate(enc.word_ids(0)):
            if w is not None:
                scores[w] += att[j]
        return words, probs, scores / max(scores.max(), 1e-8)


DISPLAY = {"bert_plain": "Plain BERT", "bert_rationale_lam1": "Rationale-guided BERT (classical head)",
           "bert_rationale_lam1+quantum_s1": "QR-BERT (rationale-guided BERT + 8-qubit quantum circuit)"}


def render(name, words, probs, scores):
    name = DISPLAY.get(name, name)
    label = LABELS[int(probs.argmax())]
    spans = " ".join(f'<span style="background:rgba(255,193,7,{s:.2f});padding:2px 4px;border-radius:4px">{html.escape(w)}</span>'
                     for w, s in zip(words, scores))
    bars = "".join(f'<div style="font-size:13px">{l}: {p * 100:.0f}%<div style="height:6px;width:{p * 100:.0f}%;background:{COLORS[l]}"></div></div>'
                   for l, p in zip(LABELS, probs))
    return (f'<div style="border:1px solid #ccc;border-radius:8px;padding:12px;margin:8px 0;color:#111;background:#fff">'
            f'<b>{html.escape(name)}</b> &rarr; <b style="color:{COLORS[label]}">{label.upper()}</b>'
            f'<div style="margin:10px 0;line-height:2">{spans}</div>{bars}</div>')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--model_dir", default=os.path.join(ROOT, "results", "models"))
    ap.add_argument("--text", help="print predictions for one sentence and exit (no web page)")
    ap.add_argument("--prefill", help="open the web page with this sentence already analysed")
    a = ap.parse_args()
    names = a.models or sorted(os.listdir(a.model_dir))
    detectors = {n: Detector(os.path.join(a.model_dir, n)) for n in names}

    if a.text:
        for n, d in detectors.items():
            words, probs, scores = d(a.text)
            top = [words[i] for i in np.argsort(-scores)[:3]]
            print(f"{n}: {LABELS[int(probs.argmax())]} {np.round(probs, 2)} top words: {top}")
        sys.exit()

    import gradio as gr
    run = lambda text: "".join(render(n, *d(text)) for n, d in detectors.items())
    with gr.Blocks(title="Explainable hate speech detector") as demo:
        gr.Markdown("# Explainable hate speech detector\nYellow = the words the model paid most attention to. "
                    "Compare plain BERT, the rationale-guided model and the hybrid quantum model QR-BERT.")
        box = gr.Textbox(label="Type a sentence", lines=2, value=a.prefill or "")
        button = gr.Button("Check", variant="primary")
        out = gr.HTML(value=run(a.prefill) if a.prefill else "", label="Model verdicts")  # --prefill shows a result on open
        gr.Examples(EXAMPLES, box)
        button.click(run, box, out)
        box.submit(run, box, out)
    demo.launch()
