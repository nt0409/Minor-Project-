"""Result, conclusion and reference slides. Numbers come from the same helpers the thesis uses."""
import os
import sys

from pptx.util import Emu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "thesis"))
import content_results as R  # noqa: E402
from content_front import REFS  # noqa: E402

E = Emu
ROOT = R.ROOT
FIG = lambda *p: os.path.join(ROOT, *p)


def s_classical(s, b):
    rows = [["Model", "Acc", "Macro-F1", "HC identity FA", "HC acc", "AUPRC"]] + R.classical_table()
    b.table(s, b.L, E(1350000), E(7300000), rows, [2.6, 1.1, 1.1, 1.2, 1.1, 1.1], size=12, row_h=430000)
    b.text_box(s, E(7950000), E(1350000), E(3800000), E(4800000), [
        "Values are mean ± std over three seeds (%).",
        "Rationale supervision (λ = 1) keeps accuracy and raises agreement of attention with human "
        f"rationales to {R.pm(R.RE, 'Rationale AUPRC')} AUPRC.",
        f"Published HateXplain model [1]: 69.8 acc, 68.7 macro-F1.",
        "HC = HateCheck; FA = false alarms on harmless identity sentences.",
    ], size=15)


def s_heads(s, b):
    rows = [["Encoder", "Head", "Params", "Acc", "Macro-F1", "HC acc", "HC identity FA"]] + R.head_rows()
    b.table(s, b.L, E(1350000), b.W, rows, [1.9, 1.7, 0.9, 1.2, 1.2, 1.2, 1.3], size=13, row_h=400000)
    b.picture(s, FIG("results", "quantum", "figs", "q_results.png"), E(2300000), E(4420000), w=E(7600000))


def s_heads_text(s, b):
    q, c, l = (R.head_stat(R.RE, k, "test", "macro_f1") for k in (R.Q, R.C, R.LIN))
    b.text_box(s, b.L, b.T, b.W, b.H, [
        f"With the rationale-guided encoder the quantum head reaches **{R.ms(q)}** macro-F1, the "
        f"parameter-matched classical head {R.ms(c)} and the linear head {R.ms(l)}.",
        "The differences are within the variation across seeds: an 8-qubit circuit with 72 angles carries the "
        "three-class decision as well as a classical layer of the same size.",
        f"Identity false alarms on HateCheck: {R.f(R.mean(R.RE, R.Q, 'hatecheck', 'ident_false_alarm'))}% "
        f"(quantum), {R.f(R.mean(R.RE, R.C, 'hatecheck', 'ident_false_alarm'))}% (classical), "
        f"{R.f(R.mean(R.RE, R.LIN, 'hatecheck', 'ident_false_alarm'))}% (linear).",
        "The rationale-guided encoder lowers identity false alarms for both size-matched heads compared with "
        f"plain BERT ({R.f(R.mean('bert_plain', R.Q, 'hatecheck', 'ident_false_alarm'))}% → "
        f"{R.f(R.mean(R.RE, R.Q, 'hatecheck', 'ident_false_alarm'))}% for the quantum head).",
        "On HateCheck the quantum head is more accurate on positive statements about groups "
        f"({R.pf('ident_pos_nh', R.Q)}% vs {R.pf('ident_pos_nh', R.LIN)}%) and counter-speech "
        f"({R.pf('counter_ref_nh', R.Q)}% vs {R.pf('counter_ref_nh', R.LIN)}%).",
    ], size=18)


def s_xai(s, b):
    rows = [["Model", "Explainer", "AUPRC", "Token-F1", "Comp. ↑", "Suff. ↓"]] + R.xai_rows()
    b.table(s, b.L, E(1300000), E(7000000), rows, [2.2, 2.0, 1, 1, 1, 1], size=11, row_h=300000)
    pts = ["Plausibility: agreement with human rationales. Faithfulness: change in the prediction when the "
           "top-ranked words are removed (comprehensiveness) or kept alone (sufficiency).",
           f"Attention of the rationale-guided encoder: {R.f(R.XAI[R.RE]['attention']['auprc'] * 100)} AUPRC."]
    if R.QXAI:
        qa = R.QXAI[R.QNAME]
        pts.append("Explanations computed through the quantum circuit stay close to those of the classical model: "
                   f"IG {R.f(qa['ig']['auprc'] * 100)}, LIME {R.f(qa['lime']['auprc'] * 100)}, "
                   f"SHAP {R.f(qa['shap']['auprc'] * 100)} AUPRC.")
        pts.append("On harmless identity sentences, SHAP puts "
                   f"{R.f(qa['shap']['identity_share'] * 100)}% of the attribution on the identity word for QR-BERT, "
                   f"against {R.f(R.XAI[R.RE]['shap']['identity_share'] * 100)}% for the classical model.")
    b.text_box(s, E(7650000), E(1300000), E(4100000), E(5000000), pts, size=14)


def s_nisq(s, b):
    if R.NOISE:
        rows = [["Setting", "Macro-F1", "Acc", "HC acc", "HC identity FA"]] + R.noise_rows()
        b.table(s, b.L, E(1350000), E(6400000), rows, [2.8, 1, 1, 1, 1.2], size=12, row_h=430000)
        b.picture(s, FIG("results", "quantum", "figs", "q_noise.png"), E(7000000), E(1350000), w=E(4700000))
    if R.ABL:
        b.picture(s, FIG("results", "quantum", "figs", "q_ablation.png"), E(7500000), E(4050000), w=E(4050000))
    if not R.NOISE:
        return
    ideal, s100 = R.NOISE["ideal"]["test_macro_f1"] * 100, R.NOISE["shots_100"]["test_macro_f1"] * 100
    b.text_box(s, b.L, E(4600000), E(6400000), E(1900000), [
        f"With 1,000 measurement shots the macro-F1 is {R.f(R.NOISE['shots_1000']['test_macro_f1'] * 100)}, the same "
        f"as exact simulation ({R.f(ideal)}); with 100 shots it is {R.f(s100)}.",
        f"Under depolarizing noise up to p = 0.05 the macro-F1 stays between {R.f(min(v['test_macro_f1'] for v in R.NOISE.values()) * 100)} and {R.f(max(v['test_macro_f1'] for v in R.NOISE.values()) * 100)}.",
    ] + ([f"Over 20 circuit sizes (2–10 qubits, 1–4 layers) the macro-F1 stays between "
          f"{R.f(min(v['test_macro_f1'] for v in R.ABL.values()) * 100)} and "
          f"{R.f(max(v['test_macro_f1'] for v in R.ABL.values()) * 100)}."] if R.ABL else []), size=15)


def s_comparison(s, b):
    rows = [["Work", "Quantum", "Rationales", "Token XAI", "HateCheck / bias", "Noise study"],
            ["Mathew et al. [1]", "No", "Yes", "Attention, LIME", "No", "—"],
            ["Kim et al. [2]", "No", "Yes", "Attention", "No", "—"],
            ["Roy et al. [9] (LLM)", "No", "No", "Free text", "No", "—"],
            ["Orts et al. [25]", "Yes (5 qubits)", "No", "No", "No", "No"],
            ["QBERTox [26]", "Yes", "No", "No", "No", "No"],
            ["Phukan et al. [27]", "Yes", "No", "No", "No", "No"],
            ["This work (QR-BERT)", "Yes (8 qubits)", "Yes", "Attention, IG, LIME, SHAP", "Yes", "Yes"]]
    b.table(s, b.L, E(1450000), b.W, rows, [2.4, 1.6, 1.3, 2.4, 1.7, 1.3], size=14, row_h=520000)
    b.caption(s, "Comparison with the closest prior work (details in Chapter 2 of the report).",
              b.L, E(5800000), b.W)


def s_conclusion(s, b):
    b.text_box(s, b.L, b.T, b.W, b.H, [
        "A comparative survey of hate speech detection with explainability, LLM prompting, federated and "
        "continual learning, cyberbullying and quantum NLP, restricted to SCIE journals and A*/A/B conferences.",
        "QR-BERT combines a rationale-guided BERT encoder with an 8-qubit variational circuit and is evaluated "
        "on HateXplain and HateCheck.",
        "The quantum head matches a classical head of the same size and a linear head in accuracy, keeps identity "
        "false alarms low, and can be explained with attention, IG, LIME and SHAP through the circuit.",
        "Results hold under finite measurement shots and depolarizing noise.",
        "**Future work**: run the circuit on IBM quantum hardware; extend to Hindi and Hinglish with multilingual "
        "HateCheck; train the encoder in a federated setting across platforms.",
    ], size=18)


ORDER = ["mathew2021", "kim2022", "eilertsen2026", "rottger2021", "kennedy2020", "balkir2022", "deyoung2020",
         "lundberg2017", "roy2023", "yang2023", "wang2023", "shaikh2023", "zhang2024", "zampieri2023", "cirillo2025",
         "das2024", "gala2023", "singh2024", "qian2021", "contiguard2026", "kumari2021", "kumari2020", "maity2024",
         "orts2026", "qbertox2025", "phukan2024", "ruskanda2023", "li2024qsann", "lorenz2023", "mari2020",
         "heese2025"]
REF_LINES = [f"[{i}] {REFS[k]}." for i, k in enumerate(ORDER, 1)]


def s_refs(lines, size=10):
    def build(s, b):
        b.text_box(s, b.L, E(1300000), b.W, E(5300000), [(l, {"bullet": False, "size": size, "after": 2})
                                                         for l in lines], size=size)
    return build


RESULT_SLIDES = [
    {"title": "RESULTS: CLASSICAL MODELS", "build": s_classical},
    {"title": "RESULTS: QUANTUM VS CLASSICAL HEADS", "build": s_heads},
    {"title": "RESULTS: OBSERVATIONS", "build": s_heads_text},
    {"title": "RESULTS: EXPLAINABILITY", "build": s_xai},
    {"title": "RESULTS: SHOTS, NOISE AND CIRCUIT SIZE", "build": s_nisq},
    {"title": "DISCUSSION: COMPARISON WITH PRIOR WORK", "build": s_comparison},
    {"title": "CONCLUSION AND FUTURE WORK", "build": s_conclusion},
    {"title": "REFERENCES (1/3)", "build": s_refs(REF_LINES[:11])},
    {"title": "REFERENCES (2/3)", "build": s_refs(REF_LINES[11:22])},
    {"title": "REFERENCES (3/3)", "build": s_refs(REF_LINES[22:])},
]
