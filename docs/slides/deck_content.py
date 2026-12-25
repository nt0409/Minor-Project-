# -*- coding: utf-8 -*-
"""Slide content. Each slide: {"title", "build": fn(slide, b), "notes"} where b is the build_deck module."""
import json
import os

import numpy as np
from pptx.util import Emu, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TITLE = "Rationale-Guided Hybrid Quantum-Classical Transformer for Explainable and Fair Hate Speech Detection"
STUDENT, ROLL, SUPERVISOR = "Thakur Narayan Dilip", "2023UG3011", "Dr. Kirti Kumari"
DEPT = "Department of Computer Science & Engineering"

R = lambda *p: json.load(open(os.path.join(ROOT, "results", *p)))
from slides_results import RESULT_SLIDES  # noqa: E402  (written after the experiments)

E = Emu


def s_problem(s, b):
    b.text_box(s, b.L, b.T, E(6300000), b.H, [
        "Online hate speech targets people for their **religion, race, gender or sexuality**; manual moderation "
        "cannot keep up.",
        "Given a post x = (w₁ … wₙ), predict y ∈ {normal, offensive, hate} **and** the words that justify y.",
        "Today's detectors have three problems:",
        ("**Opaque**: no faithful word-level reasons", {"level": 1}),
        ("**Biased**: flag \"I am a proud Muslim\" because of the group name", {"level": 1}),
        ("**Untested**: scored only on their own data", {"level": 1}),
        "New paradigms (LLMs, federated, continual, **quantum ML**) report accuracy only.",
        "**Goal**: a hybrid quantum-classical model that is explainable, fair and NISQ-ready.",
    ], size=18)
    b.table(s, E(7000000), E(1550000), E(4700000), [
        ["Requirement", "Measured by"],
        ["Accuracy", "HateXplain macro-F1"],
        ["Plausible explanations", "AUPRC / token-F1 vs humans"],
        ["Faithful explanations", "Comprehensiveness, sufficiency"],
        ["Fairness", "HateCheck identity false alarms"],
        ["Hardware readiness", "Shots + depolarizing noise"],
    ], [2.2, 2.8], size=13, row_h=520000)


def s_intro(s, b):
    b.text_box(s, b.L, b.T, E(5600000), b.H, [
        "**HateXplain** (AAAI 2021): 20,148 posts, 3 classes, target group and **human rationales** (words "
        "highlighted by 3 annotators).",
        "**Rationale-guided attention**: train BERT so its [CLS] attention matches the human words:",
        ("L = L_CE + λ · L_att,   L_att = −Σⱼ r̂ⱼ log aⱼ", {"bullet": False, "italic": True, "size": 18}),
        "**HateCheck** (ACL 2021): 3,728 functional tests, incl. 315 harmless identity sentences.",
        "**XAI**: attention, Integrated Gradients, LIME and SHAP explain which words drive a decision.",
    ], size=17)
    b.text_box(s, E(6250000), b.T, E(5400000), b.H, [
        "**Quantum machine learning**",
        "A **qubit** holds a superposition α|0⟩ + β|1⟩; n qubits span a 2ⁿ-dimensional space (8 qubits → 256).",
        "**Variational quantum circuit (VQC)**: encode data as rotation angles, apply trainable rotations and "
        "entangling CNOTs, measure ⟨Z⟩.",
        "**Hybrid model**: classical network extracts features, VQC classifies; trained end-to-end by gradients "
        "(parameter-shift rule on hardware).",
        "Runs today on **simulators** and **NISQ** devices with tens of qubits.",
    ], size=17)


def lit_table_slide(rows, widths, note=None, size=11):
    def build(s, b):
        b.table(s, b.L, E(1330000), b.W, rows, widths, size=size, row_h=330000)
        if note:
            b.text_box(s, b.L, E(6150000), b.W, E(400000), [(note, {"bullet": False, "italic": True, "size": 13})])
    return build


def s_lit_method(s, b):
    b.text_box(s, b.L, b.T, E(5300000), b.H, [
        "**Sources**: IEEE Xplore, ScienceDirect, SpringerLink, ACM DL, ACL Anthology, AAAI/IJCAI, Google Scholar.",
        "**Quality bar** (supervisor's guideline): SCI/SCIE journals; CORE **A\\*, A, B** conferences; "
        "Findings of ACL/EMNLP marked separately; workshops/arXiv only for datasets.",
        "**Period**: 2016–2026, emphasis on the last five years.",
        "**87 works** in 7 research lines; each recorded with venue, rank, data, method, result, limitation.",
    ], size=17)
    b.table(s, E(6000000), E(1450000), E(5700000), [
        ["Research line", "Works"],
        ["Base task, rationales, bias, datasets", "20"],
        ["Explainable AI methods", "9"],
        ["LLM prompting", "15"],
        ["Federated & continual learning", "8"],
        ["Quantum & quantum-inspired ML", "21"],
        ["Cyberbullying & cyber-aggression", "7"],
        ["Surveys", "7"],
        ["Total", "87"],
    ], [4, 1], size=14, row_h=470000)


def s_survey_matrix(s, b):
    b.table(s, b.L, E(1350000), b.W, [
        ["Survey", "Venue", "DL", "LLM", "XAI", "Federated", "Continual", "Quantum", "Cyberbullying"],
        ["Mullah & Zainon", "IEEE Access 2021", "✓", "✗", "✗", "✗", "✗", "✗", "✗"],
        ["Jahan & Oussalah", "Neurocomputing 2023", "✓", "~", "~", "✗", "✗", "✗", "~"],
        ["Garg et al.", "ACM Comput. Surv. 2023", "✓", "~", "~", "✗", "✗", "✗", "✗"],
        ["Hasan et al.", "Future Internet 2023", "✓", "✗", "✗", "✗", "✗", "✗", "✓"],
        ["Gongane et al.", "J. Comput. Soc. Sci. 2024", "✓", "~", "✓", "✗", "✗", "✗", "✗"],
        ["Hee et al.", "Findings EMNLP 2024", "✓", "✓", "✓", "✗", "✗", "✗", "~"],
        ["Albladi et al.", "IEEE Access 2025", "✓", "✓", "~", "✗", "✗", "✗", "✗"],
        ["This work", "—", "✓", "✓", "✓", "✓", "✓", "✓", "✓"],
    ], [2.2, 2.6, 0.7, 0.7, 0.7, 1.1, 1.1, 1.1, 1.4], size=13, row_h=480000)
    b.text_box(s, b.L, E(5800000), b.W, E(500000), [(
        "None of the surveys above covers federated, continual or quantum methods; this work compares all seven "
        "research lines.", {"bullet": False, "size": 15})])


def s_gaps(s, b):
    b.text_box(s, b.L, b.T, b.W, b.H, [
        "**Gap 1**: no quantum / hybrid model has been trained on **HateXplain** or with **human rationale "
        "supervision**.",
        "**Gap 2**: no quantum hate speech model has been tested on **HateCheck** or audited for **identity false "
        "alarms**.",
        "**Gap 3**: no **token-level XAI** comparison (attention, IG, LIME, SHAP) with plausibility + faithfulness "
        "on a hybrid quantum text model; quantum XAI explains gates or images only.",
        "**Gap 4**: quantum hate speech results never examined under **finite shots or hardware noise**.",
        "**Gap 5**: no **survey** compares quantum, LLM, federated, continual, XAI and cyberbullying research.",
        ("Closest prior work: Orts et al., ESWA 2026 (Spanish, 5-qubit VQC, no XAI, no bias test); QBERTox 2025 "
         "(Hinglish, qualitative LIME/SHAP only).", {"bullet": False, "italic": True, "size": 15}),
    ], size=18)


def s_method(s, b):
    b.picture(s, "results/quantum/figs/q_architecture.png", b.L, E(1350000), w=b.W)
    b.text_box(s, b.L, E(4600000), b.W, E(1800000), [
        "**Stage 1**: BERT fine-tuned with rationale-guided attention (λ = 1); 768-d pooled [CLS] vector.",
        "**Stage 2**: projection to 8 angles θ = (π/2)·tanh(BN(Wh + b)) → 8-qubit VQC (3 strongly entangling layers, "
        "72 angles) → ⟨Z⟩ of each qubit → linear 8 → 3.",
        "**Fair control**: classical head with the same projection and read-out and an 8×8 tanh layer "
        "(72 params), so both heads have **6,251** parameters.",
    ], size=16)


def s_vqc(s, b):
    b.picture(s, "results/quantum/figs/q_circuit.png", b.L, E(1320000), w=E(7000000))
    b.text_box(s, E(7600000), b.T, E(4150000), b.H, [
        ("Angle embedding", {"bold": True}),
        ("|ψ(θ)⟩ = ⊗ₖ R_Y(θₖ)|0⟩", {"bullet": False, "italic": True}),
        ("Entangling layer ℓ", {"bold": True}),
        ("U_ℓ = Πₖ CNOT(k, k+r_ℓ) · ⊗ₖ R(φ_ℓk)", {"bullet": False, "italic": True}),
        ("Measurement", {"bold": True}),
        ("zₖ = ⟨ψ|U†ZₖU|ψ⟩ ∈ [−1, 1]", {"bullet": False, "italic": True}),
        ("p(y|x) = softmax(Vz + c)", {"bullet": False, "italic": True}),
        ("Gradient on hardware", {"bold": True}),
        ("∂⟨Z⟩/∂φ = ½[⟨Z⟩(φ+π/2) − ⟨Z⟩(φ−π/2)]", {"bullet": False, "italic": True}),
    ], size=16)
    b.text_box(s, b.L, E(4250000), E(7000000), E(2000000), [
        "8 qubits → 2⁸ = 256-dimensional state from just 8 numbers.",
        "Simulated exactly with PennyLane on a laptop CPU; same circuit runs on IBM / IonQ hardware.",
        "Noise model: ε(ρ) = (1−p)ρ + (p/3)(XρX + YρY + ZρZ) after every layer.",
    ], size=15)


def s_experiments(s, b):
    b.text_box(s, b.L, b.T, E(5500000), b.H, [
        "**Data**: HateXplain official split 15,383 / 1,922 / 1,924; HateCheck 3,728 (test only).",
        "**Encoders**: BERT-base, 4 epochs, AdamW 2×10⁻⁵, batch 32, max length 96, NVIDIA L40S.",
        "**Heads**: linear, classical-matched, quantum; Adam 0.01, batch 64, 15 epochs, best validation "
        "macro-F1; **2 encoders × 3 heads × 3 seeds = 18 runs** on CPU.",
        "**XAI**: 150 toxic test posts + 315 HateCheck identity sentences; LIME/SHAP 300 samples, IG 50 steps.",
        "**NISQ**: 100 / 1000 shots; depolarizing p = 0.001, 0.01, 0.05. **Ablation**: 2–10 qubits × 1–4 layers.",
    ], size=16)
    b.table(s, E(6250000), E(1450000), E(5450000), [
        ["Metric", "Definition"],
        ["Macro-F1", "mean of per-class F1"],
        ["Identity false alarm", "flagged / 315 harmless identity sentences"],
        ["AUPRC, token-F1", "explanation vs human rationale (≥ 50% annotators)"],
        ["Comprehensiveness", "f(x) − f(x \\ R_k), higher better"],
        ["Sufficiency", "f(x) − f(R_k), lower better"],
        ["k", "1, 5, 10, 20, 50 % of words (AOPC)"],
    ], [2, 3.2], size=13, row_h=560000)


def s_refs(lines):
    def build(s, b):
        b.text_box(s, b.L, E(1300000), b.W, E(5200000), [(l, {"bullet": False, "size": 11, "after": 2}) for l in lines],
                   size=11)
    return build


SLIDES = [
    {"title": "PROBLEM STATEMENT", "build": s_problem},
    {"title": "INTRODUCTION", "build": s_intro},
    {"title": "LITERATURE SURVEY: METHOD", "build": s_lit_method},
    {"title": "LITERATURE SURVEY: RATIONALES, BIAS AND XAI", "build": lit_table_slide([
        ["Study", "Venue (rank)", "Method", "Data", "Finding / limitation"],
        ["Mathew et al. [1]", "AAAI 2021 (A*)", "BERT + attention supervision", "HateXplain", "Acc 69.8, F1 68.7; no HateCheck"],
        ["Kim et al. [2]", "COLING 2022 (B)", "Masked rationale prediction", "HateXplain", "Acc 70.4, F1 69.9; two-stage"],
        ["Eilertsen et al. [3]", "AAAI 2026 (A*)", "Supervised rational attention", "HateXplain", "Acc 69.6, F1 68.2"],
        ["Röttger et al. [4]", "ACL 2021 (A*)", "Functional test suite", "HateCheck", "Exposes hidden failures"],
        ["Kennedy et al. [5]", "ACL 2020 (A*)", "Explanation regularisation", "Gab, Stormfront", "Fewer group-name false positives"],
        ["Balkir et al. [6]", "NAACL 2022 (A)", "Necessity / sufficiency", "Hate speech", "Audits identity reliance"],
        ["DeYoung et al. [7]", "ACL 2020 (A*)", "ERASER metrics", "7 tasks", "Plausibility + faithfulness"],
        ["Lundberg & Lee [8]", "NeurIPS 2017 (A*)", "SHAP", "—", "Shapley attributions"],
    ], [1.6, 1.4, 2.0, 1.2, 2.4])},
    {"title": "LITERATURE SURVEY: LLM PROMPTING", "build": lit_table_slide([
        ["Study", "Venue (rank)", "Models", "Data", "Finding / limitation"],
        ["Roy et al. [9]", "Findings EMNLP 2023", "GPT-3.5 zero-shot", "HateXplain", "Target info +20–30%; no token XAI"],
        ["Yang et al. (HARE) [10]", "Findings EMNLP 2023", "Flan-T5 + LLM CoT", "SBIC, Implicit Hate", "Free-text rationales only"],
        ["Wang et al. [11]", "IJCAI 2023 (A*)", "GPT-3", "HateXplain", "Persuasive explanations mislead users"],
        ["Shaikh et al. [12]", "ACL 2023 (A*)", "GPT-3 family", "Bias sets", "CoT increases bias"],
        ["Zhang et al. [13]", "AAAI 2024 (A*)", "DToT + distillation", "Toxicity", "Up to +4.6%; rationales unchecked"],
        ["Zampieri et al. [14]", "Nat. Lang. Eng. (SCIE)", "6 LLMs vs BERT", "OLID", "LLMs lag fine-tuned models"],
        ["Cirillo et al. [15]", "IP&M 2025 (SCIE Q1)", "20 LLMs", "Cyberbullying", "No XAI"],
        ["Das et al. [16]", "LREC-COLING 2024", "ChatGPT", "HateCheck", "Functional failures; no rationales"],
    ], [1.7, 1.6, 1.4, 1.3, 2.4])},
    {"title": "LITERATURE SURVEY: FEDERATED, CONTINUAL, CYBERBULLYING", "build": lit_table_slide([
        ["Study", "Venue (rank)", "Paradigm", "Data", "Finding / limitation"],
        ["Gala et al. [17]", "EACL 2023 (A)", "Federated", "English hate sets", "Up to +6.81% F1; no XAI"],
        ["Singh & Thakur [18]", "NAACL 2024 (A)", "Federated, fair selection", "13 Indian languages", "No explanations"],
        ["Samee et al. [19]", "IEEE Access 2023 (SCIE)", "Federated + emotion", "Cyberbullying", "No bias test"],
        ["Qian et al. [20]", "NAACL 2021 (A)", "Lifelong learning", "Hate streams", "Accuracy only"],
        ["ContiGuard [21]", "WWW 2026 (A*)", "Continual", "DynEscape", "86.47% vs 58.48%; no XAI"],
        ["Kumari et al. [22]", "Soft Computing 2021 (SCIE)", "LSTM autoencoder", "Hindi-English aggression", "Not explainable"],
        ["Kumari et al. [23]", "Soft Computing 2020 (SCIE)", "Multimodal CNN", "Image + text bullying", "Not explainable"],
        ["Maity et al. [24]", "ICDAR 2023 (LNCS)", "mExCB, rationales", "BullyExplain (Hinglish)", "Attention only; no faithfulness"],
    ], [1.7, 1.8, 1.6, 1.6, 2.2])},
    {"title": "LITERATURE SURVEY: QUANTUM NLP", "build": lit_table_slide([
        ["Study", "Venue (index)", "Method", "Task", "Finding / limitation"],
        ["Orts et al. [25]", "ESWA 2026 (SCIE Q1)", "BiGRU + 5-qubit VQC", "Spanish hate", "HaterNet F1 77.90 > BETO; no XAI/bias"],
        ["QBERTox [26]", "J. Data Anal. AI Appl. 2025", "BERT ‖ VQC", "Hinglish bullying", "F1 0.85; qualitative XAI"],
        ["Phukan et al. [27]", "IEEE TCSS 2024 (SCIE)", "Hybrid VQC multitask", "Sarcasm, emotion", "No XAI"],
        ["Ruskanda et al. [28]", "IEEE Access 2023 (SCIE)", "lambeq + QSVM", "Sentiment", "93.3% vs 80%; toy scale"],
        ["Li et al. [29]", "Sci. China Inf. Sci. 2024", "Quantum self-attention", "Yelp/IMDb", "≈ classical, 49 params"],
        ["Lorenz et al. [30]", "JAIR 2023 (SCIE)", "DisCoCat on IBM", "MC / RP", "Runs on real hardware"],
        ["Mari et al. [31]", "Quantum 2020 (SCIE)", "Dressed quantum circuit", "Transfer learning", "Design used by QR-BERT"],
        ["Heese et al. [32]", "Quantum Mach. Intell. 2025", "Shapley over gates", "Toy QML", "Explains gates, not words"],
    ], [1.6, 1.9, 1.7, 1.3, 2.4])},
    {"title": "LITERATURE SURVEY: COMPARISON OF SURVEYS", "build": s_survey_matrix},
    {"title": "CHALLENGES & LIMITATIONS (RESEARCH GAPS)", "build": s_gaps},
    {"title": "PROPOSED METHODOLOGY: QR-BERT", "build": s_method},
    {"title": "PROPOSED METHODOLOGY: VARIATIONAL QUANTUM CIRCUIT", "build": s_vqc},
    {"title": "EXPERIMENTS", "build": s_experiments},
] + RESULT_SLIDES
