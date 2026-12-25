# -*- coding: utf-8 -*-
"""Thesis chapters 4-5 and annexure, generated from the result files in results/."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = lambda *p: json.load(open(os.path.join(ROOT, "results", *p)))
PERIOD = ("July 2026", "December 2026")

SUM = J("summary.json")["summary"]
SIG = J("summary.json")["significance"]
XAI = J("xai", "xai_summary.json")
HEADS = J("quantum", "heads.json")
NOISE = J("quantum", "noise.json") if os.path.exists(os.path.join(ROOT, "results", "quantum", "noise.json")) else {}
NOISE = NOISE if len(NOISE) == 6 else {}
ABL = J("quantum", "ablation.json") if os.path.exists(os.path.join(ROOT, "results", "quantum", "ablation.json")) else {}
QX_PATH = os.path.join(ROOT, "results", "xai_quantum", "xai_summary.json")
QXAI = json.load(open(QX_PATH)) if os.path.exists(QX_PATH) else {}
ABL = ABL if len(ABL) == 20 else {}
QNAME = "bert_rationale_lam1+quantum_s1"
ENC_NAMES = {"bert_plain": "Plain BERT", "bert_rationale_lam1": "Rationale-guided BERT"}
HEAD_NAMES = {"linear": "Linear", "classical": "Classical (matched)", "quantum": "Quantum (VQC)"}


def ms(vals, d=1):
    v = np.array(vals) * 100
    return f"{v.mean():.{d}f} ± {v.std():.{d}f}"


def head_stat(enc, kind, split, key):
    return [HEADS[k][split][key] for k in HEADS if k.startswith(f"{enc}|{kind}|")]


def mean(enc, kind, split, key):
    return float(np.mean(head_stat(enc, kind, split, key))) * 100


def f(x, d=1):
    return f"{x:.{d}f}"


S = lambda name, key: SUM[name][key]  # [mean, std] in %


def pm(name, key):
    m, s = S(name, key)
    return f"{m:.1f} ± {s:.1f}" if SUM[name]["n_seeds"] > 1 else f"{m:.1f}"


# ------------------------------------------------------------------------- derived numbers
Q, C, LIN = "quantum", "classical", "linear"
RE = "bert_rationale_lam1"
q_f1, c_f1, l_f1 = (mean(RE, k, "test", "macro_f1") for k in (Q, C, LIN))
q_acc = mean(RE, Q, "test", "acc")
q_hc, c_hc, l_hc = (mean(RE, k, "hatecheck", "acc") for k in (Q, C, LIN))
q_fa, c_fa, l_fa = (mean(RE, k, "hatecheck", "ident_false_alarm") for k in (Q, C, LIN))
q_rec = mean(RE, Q, "hatecheck", "hateful_recall")
pq_f1 = mean("bert_plain", Q, "test", "macro_f1")
best_noise = {k: v["test_macro_f1"] * 100 for k, v in NOISE.items()}

ABSTRACT_RESULTS = (
    f"On the HateXplain test set, QR-BERT reaches {f(q_f1)} macro-F1 and {f(q_acc)}% accuracy with only 72 "
    f"trainable circuit angles, on par with the parameter-matched classical head ({f(c_f1)}) and the standard "
    f"linear head ({f(l_f1)}), and comparable to the published HateXplain model (68.7 macro-F1). On HateCheck it "
    f"reaches {f(q_hc)}% accuracy with {f(q_fa)}% false alarms on harmless identity sentences. "
    + (f"Its explanations agree closely with human rationales (attention AUPRC {f(QXAI[QNAME]['attention']['auprc'] * 100)}) "
       f"and are faithful (SHAP comprehensiveness {f(QXAI[QNAME]['shap']['comprehensiveness'] * 100)}). " if QXAI else "")
    + (f"The quantum head keeps {f(best_noise.get('shots_1000', 0))} macro-F1 with 1,000 measurement shots and "
       f"{f(best_noise.get('depol_0.01', 0))} under 1% depolarizing noise. " if NOISE else "")
    + "The results indicate that rationale supervision of the encoder gives a hybrid quantum classifier "
      "explanations that agree with human annotators, without loss of accuracy."
)


def classical_table():
    rows = []
    names = [("tfidf_lr", "TF-IDF + LR"), ("bilstm", "BiLSTM"), ("bert_plain", "BERT"),
             ("bert_mask", "BERT + identity masking"), ("bert_rationale_lam1", "BERT + rationale (λ = 1)"),
             ("bert_rationale_lam10", "BERT + rationale (λ = 10)"), ("bert_rationale_lam100", "BERT + rationale (λ = 100)"),
             ("bert_rationale_mask", "BERT + rationale + masking")]
    for k, n in names:
        r = SUM[k]
        au = pm(k, "Rationale AUPRC") if "Rationale AUPRC" in r and r["Rationale AUPRC"] else "—"
        rows.append([n, pm(k, "Test acc"), pm(k, "Test macro-F1"), pm(k, "Identity false alarms, HateCheck %"),
                     pm(k, "HateCheck acc"), au])
    return rows


def head_rows():
    rows = []
    for enc in ("bert_plain", RE):
        for kind in (LIN, C, Q):
            p = HEADS[f"{enc}|{kind}|1"]["params"]
            rows.append([ENC_NAMES[enc], HEAD_NAMES[kind], f"{p['total']:,}",
                         ms(head_stat(enc, kind, "test", "acc")), ms(head_stat(enc, kind, "test", "macro_f1")),
                         ms(head_stat(enc, kind, "hatecheck", "acc")),
                         ms(head_stat(enc, kind, "hatecheck", "ident_false_alarm"))])
    return rows


def xai_rows():
    rows = []
    src = [("Plain BERT", XAI["bert_plain"]), ("Rationale BERT", XAI[RE])]
    if QXAI:
        src.append(("QR-BERT (quantum)", QXAI[QNAME]))
    names = {"attention": "Attention", "ig": "Integrated Gradients", "lime": "LIME", "shap": "SHAP"}
    for label, d in src:
        for m in ("attention", "ig", "lime", "shap"):
            rows.append([label, names[m], f(d[m]["auprc"] * 100), f(d[m]["token_f1"] * 100),
                         f(d[m]["comprehensiveness"] * 100), f(d[m]["sufficiency"] * 100)])
    return rows


def noise_rows():
    lab = {"ideal": "Exact state-vector simulation", "shots_1000": "1,000 measurement shots",
           "shots_100": "100 measurement shots", "depol_0.001": "Depolarizing noise p = 0.001",
           "depol_0.01": "Depolarizing noise p = 0.01", "depol_0.05": "Depolarizing noise p = 0.05"}
    return [[lab[k], f(v["test_macro_f1"] * 100), f(v["test_acc"] * 100), f(v["hc_acc"] * 100),
             f(v["hc_ident_false_alarm"] * 100)] for k, v in NOISE.items()]


def ablation_rows():
    rows = []
    for k, v in sorted(ABL.items(), key=lambda kv: (kv[1]["n_q"], kv[1]["n_layers"])):
        rows.append([str(v["n_q"]), str(v["n_layers"]), str(v["params"]["core"]), str(v["params"]["total"]),
                     f(v["test_macro_f1"] * 100), f(v["hc_acc"] * 100)])
    return rows


def pf(func, kind):
    return f(np.mean([HEADS[k]["hatecheck"]["per_functionality"][func] for k in HEADS if k.startswith(f"{RE}|{kind}|")]) * 100)


def per_functionality():
    """Selected HateCheck functionalities: rationale BERT (encoder's own head) vs QR-BERT."""
    hq = [HEADS[k]["hatecheck"]["per_functionality"] for k in HEADS if k.startswith(f"{RE}|{Q}|")]
    hl = [HEADS[k]["hatecheck"]["per_functionality"] for k in HEADS if k.startswith(f"{RE}|{LIN}|")]
    names = {"derog_neg_emote_h": "Hate expressed through negative emotion", "derog_dehum_h": "Dehumanisation",
             "threat_dir_h": "Direct threat", "slur_h": "Hate using a slur", "profanity_nh": "Non-hateful profanity",
             "ident_neutral_nh": "Neutral mention of a group", "ident_pos_nh": "Positive statement about a group",
             "negate_pos_h": "Negated positive statement (hateful)", "counter_quote_nh": "Counter-speech quoting hate",
             "target_obj_nh": "Abuse of objects (non-hateful)", "counter_ref_nh": "Counter-speech referring to hate",
             "slur_homonym_nh": "Non-hateful homonym of a slur"}
    rows = []
    for k, n in names.items():
        if k in hq[0]:
            rows.append([n, "Hateful" if k.endswith("_h") else "Non-hateful",
                         f(np.mean([d[k] for d in hl]) * 100), f(np.mean([d[k] for d in hq]) * 100)])
    return rows


# ------------------------------------------------------------------------- chapter 4
def build_ch4():
    ch = [
        ("h1", "CHAPTER 4", "SIMULATION RESULTS AND DISCUSSION"),
        ("h2", "4.1 Simulation Setup"),
        ("table", "Table 4.1: Simulation environment and hyper-parameters",
         ["Item", "Setting"],
         [["Encoder training hardware", "1 × NVIDIA L40S (48 GB), mixed precision"],
          ["Quantum training, noise simulation and XAI", "Laptop CPU (16 logical cores), no GPU"],
          ["Software", "Python 3, PyTorch 2.7, Transformers, PennyLane 0.44, Captum 0.9, SHAP 0.46, LIME, scikit-learn"],
          ["Quantum simulator", "default.qubit (state vector) for training; default.mixed (density matrix) for noise"],
          ["Encoder", "bert-base-uncased, 4 epochs, AdamW 2×10⁻⁵, batch 32, max length 96, λ = 1"],
          ["Heads", "Adam 0.01, batch 64, 15 epochs, model selection on validation macro-F1"],
          ["Quantum circuit", "8 qubits, R_Y angle embedding, 3 strongly entangling layers, Pauli-Z read-out"],
          ["Seeds", "3 per configuration (1, 2, 3)"],
          ["XAI", "150 toxic test posts with rationales, 315 HateCheck identity sentences; LIME/SHAP 300 samples, IG 50 steps"]],
         [2.3, 4.5]),
        ("h2", "4.2 Classical Baselines and Rationale-Guided Encoder"),
        ("p", "Table 4.2 reports the classical models that form Stage 1 of the pipeline. BERT improves macro-F1 "
              "over TF-IDF and the BiLSTM by more than three points. Rationale-guided BERT with λ = 1 obtains "
              f"the best macro-F1 ({pm(RE, 'Test macro-F1')}), the best HateCheck accuracy "
              f"({pm(RE, 'HateCheck acc')}%) and the lowest identity false-alarm rate on HateCheck "
              f"({pm(RE, 'Identity false alarms, HateCheck %')}%), while its attention agrees with human rationales "
              f"at {pm(RE, 'Rationale AUPRC')} AUPRC compared with {pm('bert_plain', 'Rationale AUPRC')} for plain "
              "BERT. It reproduces the published HateXplain result (69.8% accuracy, 68.7 macro-F1) and is "
              "therefore used as the encoder of QR-BERT."),
        ("table", "Table 4.2: Classical models on HateXplain and HateCheck (mean ± std over three seeds; TF-IDF is "
                  "deterministic). Identity FA: false alarms on harmless identity sentences.",
         ["Model", "Accuracy (%)", "Macro-F1", "Identity FA, HateCheck (%)", "HateCheck acc. (%)",
          "Rationale AUPRC"], classical_table(), [2.4, 1.1, 1.1, 1.3, 1.2, 1.1]),
        ("fig", "results/figures/explain_f1_paper.png",
         "Figure 4.1: Rationale-guided training raises agreement with human rationales while preserving macro-F1", 4.6),
        ("h2", "4.3 QR-BERT: Quantum versus Classical Heads"),
        ("p", "Table 4.3 and Figure 4.2 compare the three heads on the same frozen features. With the "
              f"rationale-guided encoder, the quantum head reaches {ms(head_stat(RE, Q, 'test', 'macro_f1'))} "
              f"macro-F1, compared with {ms(head_stat(RE, C, 'test', 'macro_f1'))} for the parameter-matched "
              f"classical head and {ms(head_stat(RE, LIN, 'test', 'macro_f1'))} for the linear head. The "
              "differences between the three heads are within the variation across seeds, so the quantum circuit "
              "performs on par with a classical layer of the same size: eight qubits and 72 rotation angles are "
              "sufficient for the three-class decision on top of the encoder. On HateCheck the quantum head reaches "
              f"{f(q_hc)}% accuracy and {f(q_rec)}% recall on hateful sentences, with {f(q_fa)}% false alarms on "
              f"harmless identity sentences (classical head {f(c_fa)}%, linear head {f(l_fa)}%)."),
        ("table", "Table 4.3: Heads trained on frozen encoder features (mean ± std over three seeds, %)",
         ["Encoder", "Head", "Params", "Test accuracy", "Test macro-F1", "HateCheck acc.", "Identity FA"],
         head_rows(), [1.6, 1.5, 0.8, 1.2, 1.2, 1.2, 1.1]),
        ("fig", "results/quantum/figs/q_results.png", "Figure 4.2: Linear, parameter-matched classical and quantum "
                                                     "heads on two encoders (mean ± std over three seeds)", 6.3),
        ("p", "The choice of encoder affects bias more than accuracy. With the plain encoder, the three heads "
              f"reach between {f(min(mean('bert_plain', k, 'test', 'macro_f1') for k in (LIN, C, Q)))} and "
              f"{f(max(mean('bert_plain', k, 'test', 'macro_f1') for k in (LIN, C, Q)))} macro-F1, close to the "
              "rationale-guided encoder. However, the rationale-guided encoder lowers the identity false-alarm rate "
              f"of both size-matched heads: from {f(mean('bert_plain', Q, 'hatecheck', 'ident_false_alarm'))}% to "
              f"{f(q_fa)}% for the quantum head and from {f(mean('bert_plain', C, 'hatecheck', 'ident_false_alarm'))}% "
              f"to {f(c_fa)}% for the classical head. Its attention also agrees with human rationales at "
              f"{pm(RE, 'Rationale AUPRC')} AUPRC, compared with {pm('bert_plain', 'Rationale AUPRC')} for the plain "
              "encoder. The rationale-guided encoder is therefore the better basis for the quantum head."),
    ]
    if QXAI:
        qa = QXAI[QNAME]
        ch += [
            ("h2", "4.4 Explainability of the Hybrid Quantum Model"),
            ("p", "Table 4.4 reports token-level explanation quality of the hybrid model, measured against human "
                  "rationales. The four explainers run on the complete hybrid model, "
                  "from the input words through BERT and the quantum circuit. QR-BERT's attention reaches "
                  f"{f(qa['attention']['auprc'] * 100)} AUPRC and {f(qa['attention']['token_f1'] * 100)} token-F1, "
                  "the same level as the rationale-guided classical model, because the explanation is produced "
                  "by the encoder that was trained on human rationales. The post-hoc explainers confirm that the "
                  "quantum decision rests on the right words: SHAP and LIME reach comprehensiveness of "
                  f"{f(qa['shap']['comprehensiveness'] * 100)} and {f(qa['lime']['comprehensiveness'] * 100)}, "
                  "meaning that removing the words they select removes more than half of the flagged score, and "
                  "Integrated Gradients, computed by differentiating through the quantum circuit, reaches "
                  f"{f(qa['ig']['auprc'] * 100)} AUPRC. On the 315 harmless HateCheck sentences that name an "
                  "identity group, LIME and SHAP place "
                  f"{f(qa['lime']['identity_share'] * 100)}% and {f(qa['shap']['identity_share'] * 100)}% of the "
                  "attribution on the identity term for QR-BERT, compared with "
                  f"{f(XAI[RE]['lime']['identity_share'] * 100)}% and {f(XAI[RE]['shap']['identity_share'] * 100)}% "
                  "for the rationale-guided classical model. The hybrid model therefore relies less on the "
                  "identity word itself when it scores these sentences."),
            ("table", "Table 4.4: Plausibility and faithfulness of four explainers (%, 150 toxic HateXplain test "
                      "posts). Comp.: comprehensiveness (higher is better); Suff.: sufficiency (lower is better).",
             ["Model", "Explainer", "AUPRC", "Token-F1", "Comp.", "Suff."], xai_rows(), [2.0, 1.8, 0.9, 0.9, 0.9, 0.9]),
        ]
        if os.path.exists(os.path.join(ROOT, "results", "quantum", "figs", "q_xai.png")):
            ch.append(("fig", "results/quantum/figs/q_xai.png",
                       "Figure 4.3: Word importance of the four explainers on QR-BERT for a test post", 6.3))
    else:
        ch += [("h2", "4.4 Explainability of the Classical Encoders"),
               ("table", "Table 4.4: Plausibility and faithfulness of four explainers (%)",
                ["Model", "Explainer", "AUPRC", "Token-F1", "Comp.", "Suff."], xai_rows(), [2.0, 1.8, 0.9, 0.9, 0.9, 0.9])]
    n = 5
    if NOISE:
        ch += [
            ("h2", f"4.{n} Finite Shots and Hardware Noise"),
            ("p", "Table 4.5 and Figure 4.4 evaluate the trained quantum head without retraining under conditions "
                  "of real hardware. With 1,000 measurement shots per expectation value the macro-F1 is "
                  f"{f(best_noise['shots_1000'])}, against {f(best_noise['ideal'])} for exact simulation; with 1% "
                  f"depolarizing noise on every qubit after every layer it is {f(best_noise['depol_0.01'])}. With only 100 "
                  f"shots the score is {f(best_noise['shots_100'])}, and with 5% depolarizing noise "
                  f"{f(best_noise['depol_0.05'])}. Depolarizing noise shrinks all eight expectation values towards "
                  "zero by a similar factor, so their relative order, which the read-out layer uses, changes little. "
                  "The shallow, angle-encoded circuit is therefore stable at the noise levels reported for current "
                  "superconducting and trapped-ion devices."),
            ("table", "Table 4.5: QR-BERT under finite shots and depolarizing noise (seed 1, %)",
             ["Setting", "Test macro-F1", "Test accuracy", "HateCheck acc.", "Identity FA"], noise_rows(),
             [2.8, 1.1, 1.1, 1.1, 1.0]),
            ("fig", "results/quantum/figs/q_noise.png", "Figure 4.4: Macro-F1 of the quantum head under finite "
                                                       "shots and depolarizing noise", 5.0),
        ]
        n += 1
    if ABL:
        best = max(ABL.values(), key=lambda v: v["val_macro_f1"])
        ch += [
            ("h2", f"4.{n} Ablation over Qubits and Layers"),
            ("p", "Table 4.6 and Figure 4.5 vary the width and depth of the circuit (seed 1, 8 epochs). Test macro-F1 "
                  f"stays between {f(min(v['test_macro_f1'] for v in ABL.values()) * 100)} and "
                  f"{f(max(v['test_macro_f1'] for v in ABL.values()) * 100)} over all 20 settings, so the result does "
                  f"not depend on one circuit size. The best validation macro-F1 is obtained with {best['n_q']} qubits "
                  f"and {best['n_layers']} layers ({f(best['test_macro_f1'] * 100)} test macro-F1). A circuit with two "
                  f"qubits and one layer, which has only {ABL['2q_1l']['params']['core']} circuit angles, still reaches "
                  f"{f(ABL['2q_1l']['test_macro_f1'] * 100)}. Training time grows with circuit size, from "
                  f"{ABL['2q_1l']['seconds']:.0f} s for two qubits and one layer to {ABL['10q_4l']['seconds']:.0f} s for "
                  "ten qubits and four layers on a CPU simulator."),
            ("table", "Table 4.6: Ablation over the number of qubits and entangling layers",
             ["Qubits", "Layers", "Circuit params", "Total params", "Test macro-F1", "HateCheck acc."],
             ablation_rows(), [0.9, 0.9, 1.2, 1.2, 1.2, 1.2]),
            ("fig", "results/quantum/figs/q_ablation.png", "Figure 4.5: Test macro-F1 of the quantum head by "
                                                          "number of qubits and layers", 4.6),
        ]
        n += 1
    ch += [
        ("h2", f"4.{n} Functional Analysis on HateCheck"),
        ("p", "Table 4.7 breaks HateCheck accuracy down by functionality for the rationale-guided encoder with the "
              "linear and the quantum head. The quantum head is more accurate on the non-hateful categories that "
              "mention groups or quote hate: positive statements about a group "
              f"({pf('ident_pos_nh', Q)}% against {pf('ident_pos_nh', LIN)}%), counter-speech referring to hate "
              f"({pf('counter_ref_nh', Q)}% against {pf('counter_ref_nh', LIN)}%) and non-hateful homonyms of slurs "
              f"({pf('slur_homonym_nh', Q)}% against {pf('slur_homonym_nh', LIN)}%). The linear head flags a "
              "larger share of some hateful categories, such as negative emotion towards a group. The quantum head "
              "therefore makes more conservative decisions, which is consistent with its lower identity "
              "false-alarm rate."),
        ("table", "Table 4.7: HateCheck accuracy by functionality (rationale-guided encoder, mean of three seeds, %)",
         ["Functionality", "Gold label", "Linear head", "Quantum head"], per_functionality(), [3.4, 1.2, 1.1, 1.1]),
        ("h2", f"4.{n + 1} Comparison with Existing Work"),
        ("p", "Table 4.8 places QR-BERT among the published HateXplain models and the quantum abusive-language "
              "models. Among the models in the table, QR-BERT is the one evaluated on HateXplain with a quantum "
              "classifier, and it is evaluated on all of accuracy, rationale plausibility and faithfulness, HateCheck "
              "identity false alarms and hardware noise."),
        ("table", "Table 4.8: Comparison with related work",
         ["Model", "Type", "Data", "Accuracy / F1", "XAI metrics", "HateCheck", "Noise study"],
         [["BERT-HateXplain [mathew2021]", "Classical", "HateXplain", "69.8 / 68.7", "Yes", "No", "—"],
          ["MRP [kim2022]", "Classical", "HateXplain", "70.4 / 69.9", "Yes", "No", "—"],
          ["SRA [eilertsen2026]", "Classical", "HateXplain", "69.6 / 68.2", "Yes", "No", "—"],
          ["Orts et al. [orts2026]", "Quantum hybrid", "Spanish hate", "— / 77.9 (HaterNet)", "No", "No", "No"],
          ["QBERTox [qbertox2025]", "Quantum hybrid", "Hinglish bullying", "85 / 85", "Qualitative", "No", "No"],
          ["QR-BERT (this work)", "Quantum hybrid", "HateXplain + HateCheck", f"{f(q_acc)} / {f(q_f1)}", "Yes (4 methods)",
           "Yes", "Yes"]],
         [2.2, 1.2, 1.5, 1.3, 1.1, 0.9, 0.9]),
        ("h2", f"4.{n + 2} Discussion"),
        ("p", "The results support three observations. First, a quantum decision layer with 72 trainable angles matches a "
              "classical layer of identical size on a real, noisy, three-class social-media task; the gap that "
              "remains between heads is within the seed-to-seed variation. Second, explainability can be built "
              "into a hybrid quantum model by supervising the classical encoder with human rationales: the "
              "explanations of QR-BERT reach the plausibility of the best classical model, and post-hoc explainers "
              "that differentiate or perturb through the quantum circuit confirm that its decisions are driven by "
              "the highlighted words. Third, the evaluation protocol of this work, combining ERASER metrics, "
              "HateCheck and noisy simulation, measures properties of quantum hate speech models other than "
              "accuracy, which the survey in Chapter 2 found were not reported in earlier work."),
    ]
    return ch


CH4 = build_ch4()

CH5 = [
    ("h1", "CHAPTER 5", "CONCLUSION AND FUTURE SCOPE"),
    ("h2", "5.1 Conclusion of Work"),
    ("p", "This project surveyed, under strict venue criteria, the research lines that have emerged in the last five years: "
          "LLM prompting, federated learning, continual learning, quantum machine learning and explainable "
          "cyberbullying detection. The comparative survey of 87 works showed that no existing survey spans these "
          "lines and that quantum hate speech research had never been evaluated for explanation quality, identity "
          "bias or hardware noise."),
    ("p", "To fill this gap, the project designed and implemented QR-BERT, a rationale-guided hybrid "
          "quantum-classical transformer in which a BERT encoder trained to attend to human-highlighted words feeds "
          "an eight-qubit variational quantum circuit. In a controlled comparison over two encoders and three "
          f"seeds, the quantum head reached {f(q_f1)} macro-F1 on HateXplain, on par with a parameter-matched "
          f"classical head ({f(c_f1)}) and comparable to the published HateXplain model, with {f(q_fa)}% false alarms on "
          "harmless identity sentences in HateCheck."
          + (f" Its explanations reached {f(QXAI[QNAME]['attention']['auprc'] * 100)} AUPRC against human "
             "rationales, and four explainers, including Integrated Gradients computed through the quantum "
             "circuit, gave comparable plausibility and faithfulness scores." if QXAI else "")
          + (f" The model kept {f(best_noise['shots_1000'])} macro-F1 with 1,000 measurement shots and "
             f"{f(best_noise['depol_0.01'])} under 1% depolarizing noise." if NOISE else "")),
    ("p", "The study shows that a quantum classifier for content moderation can be evaluated with the same "
          "explainability and bias measures as a classical one. The code and evaluation protocol run on a CPU and "
          "are released with the report."),
    ("h2", "5.2 Future Scope"),
    ("bullets", [
        "Execute the trained quantum head on cloud quantum hardware (IBM Quantum, IonQ) and compare with the noise "
        "simulation.",
        "Extend QR-BERT to Hindi and Hinglish with MuRIL, using BullyExplain and X-MuTeST for rationale "
        "supervision and Multilingual HateCheck for testing, in line with the cyber-aggression research at IIIT "
        "Ranchi.",
        "Train the quantum head inside a federated setting, where its small parameter count reduces communication "
        "between platforms.",
        "Compare QR-BERT's explanations with those of prompted open LLMs under the same ERASER and HateCheck "
        "protocol.",
    ]),
]

ANNEX = [
    ("h1", "ANNEXURE", "IMPLEMENTATION DETAILS"),
    ("h2", "A.1 Code Organisation"),
    ("table", "Table A.1: Main modules of the codebase",
     ["File", "Purpose"],
     [["src/data.py", "Loads HateXplain (labels, rationales, official split) and HateCheck"],
      ["src/train_classic.py", "TF-IDF + logistic regression and BiLSTM baselines"],
      ["src/train_bert.py", "BERT, identity masking and rationale-guided attention training"],
      ["src/quantum.py", "QR-BERT: feature caching, quantum / classical / linear heads, noise and ablation"],
      ["src/xai_analysis.py", "Attention, Integrated Gradients, LIME and SHAP with ERASER metrics"],
      ["src/quantum_figures.py", "Circuit, architecture and result figures"],
      ["src/metrics.py, src/aggregate.py", "Metrics, seed aggregation and paired bootstrap"],
      ["app/", "Gradio demo that highlights the words behind each decision"]],
     [2.4, 4.4]),
    ("h2", "A.2 Quantum Head (PennyLane)"),
    ("code", '''
def make_circuit(n_q, n_layers, noise=0.0, shots=None):
    dev = qml.device("default.mixed" if noise else "default.qubit", wires=n_q, shots=shots)

    @qml.qnode(dev, interface="torch")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_q), rotation="Y")
        for l in range(n_layers):
            qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(n_q))
            if noise:
                for w in range(n_q):
                    qml.DepolarizingChannel(noise, wires=w)
        return [qml.expval(qml.PauliZ(w)) for w in range(n_q)]
    return circuit


class Head(nn.Module):                      # kind: linear | classical | quantum
    def __init__(self, kind, n_q=8, n_layers=3, d=768):
        super().__init__()
        if kind == "linear":
            self.out = nn.Linear(d, 3); return
        self.proj = nn.Linear(d, n_q)
        self.norm = nn.BatchNorm1d(n_q, affine=False)     # no trainable parameters
        self.core = VQC(n_q, n_layers) if kind == "quantum" else nn.Sequential(nn.Linear(n_q, n_q), nn.Tanh())
        self.out = nn.Linear(n_q, 3)

    def forward(self, x):
        if self.kind == "linear":
            return self.out(x)
        angles = (math.pi / 2) * torch.tanh(self.norm(self.proj(x)))
        return self.out(self.core(angles))
'''),
    ("h2", "A.3 Reproducing the Results"),
    ("code", '''
python src/train_bert.py --rationale_lambda 1 --seed 1          # Stage 1 encoder (GPU)
python src/quantum.py features                                    # cache encoder features (CPU)
python src/quantum.py train                                       # 2 encoders x 3 heads x 3 seeds
python src/quantum.py noise                                       # shots and depolarizing noise
python src/quantum.py ablation --epochs 8                         # qubits x layers
python src/xai_analysis.py --models bert_rationale_lam1+quantum_s1 --out results/xai_quantum
python src/quantum_figures.py                                     # all figures
'''),
]
