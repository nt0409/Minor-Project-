"""Write paper.tex (IEEE conference format) for QR-BERT from the result files.

Run after src/quantum.py (train, noise, ablation) and the XAI run on the hybrid model:
    python docs/paper/make_paper.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "thesis"))
import content_results as R  # noqa: E402
from content_front import REFS  # noqa: E402

f, ms, RE, Q, C, LIN = R.f, R.ms, R.RE, R.Q, R.C, R.LIN
CITED = []


def cite(*keys):
    for k in keys:
        assert k in REFS, k
        if k not in CITED:
            CITED.append(k)
    return r"\cite{" + ",".join(keys) + "}"


def tex(s):
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    s = s.replace("“", "``").replace("”", "''").replace("‘", "`").replace("’", "'")
    s = s.replace("–", "--").replace("—", "---")
    return s


def pc(x):
    return f(x * 100)


def hs(enc, kind, split, key):
    return ms(R.head_stat(enc, kind, split, key))


# ------------------------------------------------------------------ numbers
qf1, cf1, lf1 = (R.mean(RE, k, "test", "macro_f1") for k in (Q, C, LIN))
qfa, cfa, lfa = (R.mean(RE, k, "hatecheck", "ident_false_alarm") for k in (Q, C, LIN))
pqfa = R.mean("bert_plain", Q, "hatecheck", "ident_false_alarm")
N = R.NOISE
QX = R.QXAI.get(R.QNAME) if R.QXAI else None


def abstract():
    s = (
        "Hate speech detectors are usually reported with a single accuracy figure, which does not show whether a "
        "model can explain its decisions or whether it wrongly flags harmless sentences that mention an identity "
        "group. At the same time, hybrid quantum-classical models are being proposed for text classification, but "
        "they have not been studied for explainability or bias. We propose QR-BERT, a rationale-guided hybrid "
        "quantum-classical transformer. A BERT encoder is fine-tuned on HateXplain with an auxiliary loss that "
        "aligns its attention with the words human annotators marked as the reason for their label. Its sentence "
        "representation is then compressed to eight rotation angles and classified by an eight-qubit variational "
        "quantum circuit with 72 trainable parameters. We compare the quantum head with a classical head of exactly "
        "the same size and with a linear head, on two encoders and three seeds, and evaluate on the HateXplain test "
        f"set and the HateCheck functional test suite. QR-BERT reaches {f(qf1)} macro-F1, on par with the "
        f"parameter-matched classical head ({f(cf1)}) and the linear head ({f(lf1)}). Its false-alarm rate on "
        f"harmless identity sentences is {f(qfa)}\\%, compared with "
        f"{f(pqfa)}\\% for the same head on a plain BERT encoder. ")
    if N:
        s += (f"The trained circuit keeps {pc(N['shots_100']['test_macro_f1'])} macro-F1 with 100 measurement shots "
              f"and {pc(N['depol_0.01']['test_macro_f1'])} under depolarizing noise with $p = 0.01$. ")
    if QX:
        s += ("Attention, Integrated Gradients, LIME and SHAP explanations computed through the circuit agree with "
              f"human rationales at up to {f(max(QX[m]['auprc'] for m in QX if m in ('attention','ig','lime','shap')) * 100)} AUPRC. ")
    s += ("We also report a comparative survey of explainability, large language model prompting, federated and "
          "continual learning, cyberbullying and quantum methods for abusive language.")
    return s


def head_table():
    rows = []
    for enc in ("bert_plain", RE):
        for kind in (LIN, C, Q):
            p = R.HEADS[f"{enc}|{kind}|1"]["params"]["total"]
            rows.append(f"{'Plain' if enc == 'bert_plain' else 'Rationale'} & {R.HEAD_NAMES[kind]} & {p:,} & "
                        f"{hs(enc, kind, 'test', 'acc')} & {hs(enc, kind, 'test', 'macro_f1')} & "
                        f"{hs(enc, kind, 'hatecheck', 'acc')} & {hs(enc, kind, 'hatecheck', 'ident_false_alarm')} \\\\")
        if enc == "bert_plain":
            rows.append(r"\midrule")
    return "\n".join(rows).replace("±", r"$\pm$")


def classical_table():
    out = []
    for r in R.classical_table():
        out.append(" & ".join(tex(c) for c in r) + r" \\")
    return "\n".join(out).replace("±", r"$\pm$").replace("λ", r"$\lambda$").replace("—", "--")


def noise_table():
    return "\n".join(" & ".join(tex(c) for c in r) + r" \\" for r in R.noise_rows())


def xai_table():
    rows = []
    src = [("BERT", R.XAI["bert_plain"]), ("Rationale BERT", R.XAI[RE])]
    if QX:
        src.append(("QR-BERT", QX))
    names = {"attention": "Attention", "ig": "IG", "lime": "LIME", "shap": "SHAP"}
    for i, (lab, d) in enumerate(src):
        for m in ("attention", "ig", "lime", "shap"):
            rows.append(f"{lab if m == 'attention' else ''} & {names[m]} & {pc(d[m]['auprc'])} & "
                        f"{pc(d[m]['token_f1'])} & {pc(d[m]['comprehensiveness'])} & {pc(d[m]['sufficiency'])} \\\\")
        if i < len(src) - 1:
            rows.append(r"\midrule")
    return "\n".join(rows)


def ablation_table():
    if not R.ABL:
        return ""
    grid = {}
    for v in R.ABL.values():
        grid[(v["n_q"], v["n_layers"])] = v["test_macro_f1"] * 100
    qs = sorted({k[0] for k in grid})
    ls = sorted({k[1] for k in grid})
    head = "Qubits & " + " & ".join(f"$L={l}$" for l in ls) + r" \\"
    body = "\n".join(f"{q} & " + " & ".join(f(grid[(q, l)]) for l in ls) + r" \\" for q in qs)
    return head, body, len(ls)


# ------------------------------------------------------------------ text
def body():
    out = []
    A = out.append
    A(r"\section{Introduction}")
    A("Automatic hate speech detection is part of content moderation on every large platform. Most systems are "
      "reported with accuracy or F1 on a held-out split of their own corpus. Two properties that matter in "
      "practice are not captured by that number. The first is unintended identity bias: group names such as "
      "``Muslim'' or ``gay'' occur often in hateful posts, so a classifier can learn to treat the group name "
      f"itself as evidence of hate {cite('dixon2018', 'kennedy2020')}. The second is explainability: a moderator "
      f"who sees only a label cannot check why a post was flagged {cite('mathew2021')}.")
    A("Recent work has moved in several directions. Large language models (LLMs) are prompted to detect and "
      f"explain hate {cite('roy2023', 'yang2023')}, federated and continual learning address privacy and changing "
      f"language {cite('gala2023', 'qian2021')}, and hybrid quantum-classical networks have been applied to text "
      f"classification {cite('mari2020', 'lorenz2023', 'li2024qsann')}. Two recent studies apply variational "
      f"quantum circuits (VQCs) to hate speech and cyberbullying {cite('orts2026', 'qbertox2025')}. Neither uses "
      "human rationales, tests identity bias, measures the quality of word-level explanations, or examines the "
      "effect of measurement shots and hardware noise.")
    A("This paper studies these questions together. Our contributions are:")
    A(r"\begin{itemize}")
    for it in [
        "A comparative survey of 87 works on hate speech detection across seven research lines (base task and "
        "bias, explainability, LLM prompting, federated and continual learning, quantum NLP, cyberbullying and "
        "earlier surveys), restricted to SCIE journals and CORE A*, A and B conferences.",
        "QR-BERT, which combines a BERT encoder trained with rationale-guided attention and an eight-qubit VQC "
        "classifier, compared with a parameter-matched classical head and a linear head on two encoders and three "
        "seeds.",
        "An evaluation on HateXplain and on the HateCheck functional tests, including the false-alarm rate on "
        "harmless identity sentences.",
        "Word-level explanations computed through the quantum circuit with attention, Integrated Gradients, LIME "
        "and SHAP, scored for plausibility and faithfulness.",
        "A study of finite measurement shots, depolarizing noise, and circuit width and depth.",
    ]:
        A(r"\item " + it)
    A(r"\end{itemize}")

    A(r"\section{Related Work}")
    A(r"\textbf{Rationales and bias.} HateXplain " + cite("mathew2021") + " released token-level human rationales "
      "and trained BERT with attention supervision, reaching 68.7 macro-F1. Kim et al. " + cite("kim2022") +
      " pre-trained BERT to predict masked rationales, and Eilertsen et al. " + cite("eilertsen2026") +
      " supervised attention towards rationales with a rational-attention loss. Dixon et al. " + cite("dixon2018") +
      " and Kennedy et al. " + cite("kennedy2020") + " showed that toxicity classifiers over-predict hate for posts "
      "that mention identity groups. HateCheck " + cite("rottger2021") + " provides 3,728 hand-written functional "
      "tests that measure this behaviour outside the training distribution.")
    A(r"\textbf{Explainability.} LIME " + cite("ribeiro2016") + ", SHAP " + cite("lundberg2017") + " and "
      "Integrated Gradients " + cite("sundararajan2017") + " assign an importance score to each input word. "
      "ERASER " + cite("deyoung2020") + " scores such explanations for plausibility (agreement with humans) and "
      "faithfulness (whether the highlighted words drive the prediction). LLM explanations are fluent but can "
      "mislead moderators " + cite("wang2023") + ".")
    A(r"\textbf{Federated, continual and LLM-based detection.} Gala et al. " + cite("gala2023") + " and Singh and "
      "Thakur " + cite("singh2024") + " trained hate speech models with federated learning; Qian et al. " +
      cite("qian2021") + " proposed lifelong hate speech classification. Zero-shot LLMs still trail fine-tuned "
      "encoders on offensive-language benchmarks " + cite("zampieri2023") + " and show functional failures on "
      "HateCheck " + cite("das2024") + ". None of these studies measures word-level explanation quality.")
    A(r"\textbf{Quantum NLP.} Mari et al. " + cite("mari2020") + " placed a ``dressed'' quantum circuit on top of a "
      "pre-trained classical network. Quantum text models have been run on IBM hardware " + cite("lorenz2023") +
      " and combined with self-attention " + cite("li2024qsann") + ". Orts et al. " + cite("orts2026") + " used a "
      "five-qubit VQC on a BiGRU encoder for Spanish hate speech, and QBERTox " + cite("qbertox2025") + " added a "
      "VQC to BERT for Hinglish cyberbullying. Explainability for quantum models has so far explained gates "
      + cite("heese2025") + " rather than words. Table~\\ref{tab:prior} summarises the closest work.")
    A(r"""\begin{table}[t]
\caption{Closest prior work and this study}
\label{tab:prior}
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lccccc}
\toprule
Work & Quantum & Rationales & Word XAI & HateCheck & Noise \\
\midrule
Mathew et al. """ + cite("mathew2021") + r""" & -- & \checkmark & \checkmark & -- & -- \\
Kim et al. """ + cite("kim2022") + r""" & -- & \checkmark & \checkmark & -- & -- \\
Das et al. """ + cite("das2024") + r""" & -- & -- & -- & \checkmark & -- \\
Orts et al. """ + cite("orts2026") + r""" & \checkmark & -- & -- & -- & -- \\
QBERTox """ + cite("qbertox2025") + r""" & \checkmark & -- & partial & -- & -- \\
This work & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark \\
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}""")

    A(r"\section{Method}")
    A(r"""\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{q_architecture.pdf}
\caption{QR-BERT. Stage 1 fine-tunes BERT with rationale-guided attention; stage 2 trains a hybrid quantum-classical head on the frozen pooled representation.}
\label{fig:arch}
\end{figure*}""")
    A(r"\subsection{Task and Data}")
    A("Each post $x = (w_1, \\dots, w_n)$ is labelled normal, offensive or hate. HateXplain " + cite("mathew2021") +
      " contains 20,148 posts from Twitter and Gab with the official split of 15,383 / 1,922 / 1,924; each toxic "
      "post carries the words marked by three annotators, and a word is treated as a rationale when at least half "
      "of them marked it. HateCheck " + cite("rottger2021") + " is used only for testing; it contains 3,728 "
      "sentences in 29 functional categories, of which 315 are harmless sentences that mention an identity group.")
    A(r"\subsection{Stage 1: Rationale-Guided Encoder}")
    A("BERT-base " + cite("devlin2019") + " is fine-tuned with the loss")
    A(r"""\begin{equation}
\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \lambda\,\mathcal{L}_{\mathrm{att}},\qquad
\mathcal{L}_{\mathrm{att}} = -\sum_{j} \tilde r_j \log a_j ,
\end{equation}""")
    A("where $a_j$ is the attention of the [CLS] token on word $j$ in the last layer, averaged over heads, and "
      "$\\tilde r$ is the human rationale normalised to sum to one. We use $\\lambda = 1$, selected on the "
      "validation set among $\\{1, 10, 100\\}$. A plain BERT ($\\lambda = 0$) serves as the second encoder.")
    A(r"\subsection{Stage 2: Hybrid Quantum-Classical Head}")
    A("The pooled representation $h \\in \\mathbb{R}^{768}$ of the frozen encoder is projected to $n_q = 8$ values "
      "and mapped to rotation angles")
    A(r"""\begin{equation}
\theta = \tfrac{\pi}{2}\tanh\big(\mathrm{BN}(W h + b)\big), \qquad W \in \mathbb{R}^{8 \times 768},
\end{equation}""")
    A("where BN standardises each value with batch statistics and has no trainable parameters. Without it, most "
      "angles saturate and the circuit receives little information. The angles are loaded with $R_Y$ rotations, "
      "followed by $L = 3$ strongly entangling layers, each applying a general rotation $R(\\phi)$ to every qubit "
      "and a ring of CNOT gates:")
    A(r"""\begin{equation}
|\psi(\theta,\phi)\rangle = \prod_{\ell=1}^{L} U_\ell(\phi_\ell) \bigotimes_{k=1}^{8} R_Y(\theta_k)\,|0\rangle^{\otimes 8}.
\end{equation}""")
    A("The circuit outputs $z_k = \\langle \\psi | Z_k | \\psi \\rangle \\in [-1, 1]$ for every qubit, and a linear "
      "layer maps $z$ to the three classes. The circuit has $3 \\times 8 \\times 3 = 72$ trainable angles. It is "
      "simulated with PennyLane " + cite("bergholm2018") + " and trained end to end with back-propagation; on "
      "hardware the same gradients are obtained with the parameter-shift rule " + cite("schuld2019") + ".")
    A(r"""\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{q_circuit.pdf}
\caption{Eight-qubit circuit: angle embedding, three strongly entangling layers, and $\langle Z\rangle$ read-out.}
\label{fig:circuit}
\end{figure}""")
    A("To separate the effect of the circuit from the effect of head size, we train a classical head with the "
      "same projection and read-out, in which the circuit is replaced by $z = \\tanh(A\\theta + d)$ with "
      "$A \\in \\mathbb{R}^{8 \\times 8}$. It also has 72 core parameters and 6,251 in total. A linear head "
      "(768 $\\to$ 3, 2,307 parameters) is the third option.")
    A(r"\subsection{Explanations and Metrics}")
    A("For QR-BERT the circuit is inserted as the classifier of the encoder, so every explainer sees the whole "
      "hybrid model. We compute last-layer [CLS] attention, Integrated Gradients through the circuit "
      "(50 steps), LIME and SHAP (300 samples each) on 150 toxic HateXplain test posts. Plausibility is the area "
      "under the precision-recall curve (AUPRC) and token-F1 against human rationales; faithfulness is "
      "comprehensiveness (drop in the predicted probability when the top-$k$ words are removed, higher is better) "
      "and sufficiency (drop when only those words are kept, lower is better), averaged over "
      "$k \\in \\{1, 5, 10, 20, 50\\}\\%$ " + cite("deyoung2020") + ".")

    A(r"\section{Experimental Setup}")
    A("Encoders are trained for four epochs with AdamW (learning rate $2 \\times 10^{-5}$, batch size 32, maximum "
      "length 96) on an NVIDIA L40S. Heads are trained on cached encoder features for 15 epochs with Adam "
      "(learning rate $10^{-2}$, batch size 64), keeping the epoch with the best validation macro-F1. Each of the "
      "18 head configurations (2 encoders $\\times$ 3 heads $\\times$ 3 seeds) is trained on a CPU; a quantum "
      "head takes about 3.5 minutes. Shot noise is simulated with 100 and 1,000 shots, and hardware noise with a "
      "depolarizing channel of probability $p \\in \\{0.001, 0.01, 0.05\\}$ on every qubit after every layer. "
      "The ablation varies the number of qubits (2 to 10) and layers (1 to 4) with 8 training epochs.")

    A(r"\section{Results}")
    A(r"\subsection{Encoders}")
    A("Table~\\ref{tab:classical} lists the encoders with their own linear classifiers. Rationale supervision "
      f"keeps macro-F1 ({R.pm(RE, 'Test macro-F1')} against {R.pm('bert_plain', 'Test macro-F1')} for plain "
      "BERT) and raises the agreement of attention with human rationales from "
      f"{R.pm('bert_plain', 'Rationale AUPRC')} to {R.pm(RE, 'Rationale AUPRC')} AUPRC. Transformer models "
      "reduce identity false alarms on HateCheck by about a factor of three compared with TF-IDF.".replace("±", r"$\pm$"))
    A(r"""\begin{table}[t]
\caption{Encoders with a linear classifier (mean $\pm$ std over three seeds, \%). FA: false alarms on 315 harmless HateCheck identity sentences.}
\label{tab:classical}
\centering\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lccccc}
\toprule
Model & Acc & Macro-F1 & FA & HC acc & AUPRC \\
\midrule
""" + classical_table() + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}""")
    A(r"\subsection{Quantum and Classical Heads}")
    A("Table~\\ref{tab:heads} and Fig.~\\ref{fig:results} compare the three heads on the same frozen features. "
      f"With the rationale-guided encoder, the quantum head reaches {hs(RE, Q, 'test', 'macro_f1')} macro-F1, the "
      f"classical head {hs(RE, C, 'test', 'macro_f1')} and the linear head {hs(RE, LIN, 'test', 'macro_f1')}. "
      "The differences lie within the variation across seeds, so a circuit with 72 rotation angles performs on "
      "par with a classical layer of the same size. The choice of encoder has a larger effect on identity bias "
      f"than the choice of head: moving from plain BERT to the rationale-guided encoder lowers the identity "
      f"false-alarm rate of the quantum head from {f(pqfa)}\\% to {f(qfa)}\\% and that of the classical head from "
      f"{f(R.mean('bert_plain', C, 'hatecheck', 'ident_false_alarm'))}\\% to {f(cfa)}\\%. Per HateCheck "
      "functionality, the quantum head is more accurate than the linear head on positive statements about groups "
      f"({R.pf('ident_pos_nh', Q)}\\% against {R.pf('ident_pos_nh', LIN)}\\%), counter-speech that refers to hate "
      f"({R.pf('counter_ref_nh', Q)}\\% against {R.pf('counter_ref_nh', LIN)}\\%) and non-hateful homonyms of "
      f"slurs ({R.pf('slur_homonym_nh', Q)}\\% against {R.pf('slur_homonym_nh', LIN)}\\%).".replace("±", r"$\pm$"))
    A(r"""\begin{table}[t]
\caption{Heads on frozen encoder features (mean $\pm$ std over three seeds, \%).}
\label{tab:heads}
\centering\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{llccccc}
\toprule
Enc. & Head & Params & Acc & Macro-F1 & HC acc & FA \\
\midrule
""" + head_table() + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}""")
    A(r"""\begin{figure*}[t]
\centering
\includegraphics[width=0.9\textwidth]{q_results.pdf}
\caption{Linear, parameter-matched classical and quantum heads on two encoders (mean $\pm$ std over three seeds).}
\label{fig:results}
\end{figure*}""")

    A(r"\subsection{Explanations}")
    xs = ("Table~\\ref{tab:xai} reports plausibility and faithfulness. Rationale supervision raises the AUPRC of "
          f"attention from {pc(R.XAI['bert_plain']['attention']['auprc'])} to {pc(R.XAI[RE]['attention']['auprc'])} "
          "and makes it the most plausible of the four explanations for the classical model. ")
    if QX:
        xs += ("For QR-BERT, the explanations computed through the circuit remain close to those of the classical "
               f"rationale model: attention {pc(QX['attention']['auprc'])}, IG {pc(QX['ig']['auprc'])}, LIME "
               f"{pc(QX['lime']['auprc'])} and SHAP {pc(QX['shap']['auprc'])} AUPRC, with comprehensiveness "
               f"between {f(min(QX[m]['comprehensiveness'] for m in ('attention','ig','lime','shap')) * 100)} and "
               f"{f(max(QX[m]['comprehensiveness'] for m in ('attention','ig','lime','shap')) * 100)}. Replacing "
               "the classifier with a quantum circuit therefore keeps the model explainable at the word level. "
               "On the 315 harmless HateCheck sentences that name an identity group, LIME and SHAP place "
               f"{pc(QX['lime']['identity_share'])}\\% and {pc(QX['shap']['identity_share'])}\\% of the attribution on the "
               f"identity term for QR-BERT, against {pc(R.XAI[RE]['lime']['identity_share'])}\\% and "
               f"{pc(R.XAI[RE]['shap']['identity_share'])}\\% for the classical rationale model.")
    A(xs)
    A(r"""\begin{table}[t]
\caption{Plausibility (AUPRC, token-F1) and faithfulness (comprehensiveness $\uparrow$, sufficiency $\downarrow$) of four explainers on 150 toxic test posts (\%).}
\label{tab:xai}
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{llcccc}
\toprule
Model & Explainer & AUPRC & Tok-F1 & Comp. & Suff. \\
\midrule
""" + xai_table() + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}""")

    if N:
        A(r"\subsection{Shots and Noise}")
        A("Table~\\ref{tab:noise} evaluates the trained QR-BERT circuit (seed 1) with finite measurement shots and "
          f"depolarizing noise. Exact simulation gives {pc(N['ideal']['test_macro_f1'])} macro-F1; with 1,000 shots "
          f"the score is {pc(N['shots_1000']['test_macro_f1'])} and with 100 shots "
          f"{pc(N['shots_100']['test_macro_f1'])}. Under depolarizing noise the macro-F1 is "
          f"{pc(N['depol_0.001']['test_macro_f1'])}, {pc(N['depol_0.01']['test_macro_f1'])} and "
          f"{pc(N['depol_0.05']['test_macro_f1'])} for $p = 0.001$, $0.01$ and $0.05$. Because the decision depends "
          "on the relative size of the eight expectation values, which noise shrinks towards zero together, the "
          "classification is stable at noise levels typical of current hardware.")
        A(r"""\begin{table}[t]
\caption{Trained QR-BERT circuit under finite shots and depolarizing noise (\%).}
\label{tab:noise}
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lcccc}
\toprule
Setting & Macro-F1 & Acc & HC acc & FA \\
\midrule
""" + noise_table() + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}""")
    if R.ABL:
        head, body_, nl = ablation_table()
        vals = [v["test_macro_f1"] for v in R.ABL.values()]
        A(r"\subsection{Circuit Size}")
        A("Table~\\ref{tab:abl} varies the width and depth of the circuit on the rationale-guided encoder. "
          f"Macro-F1 stays between {pc(min(vals))} and {pc(max(vals))} over all 20 settings. A circuit with two "
          f"qubits and one layer ({R.ABL['2q_1l']['params']['core']} angles) reaches {pc(R.ABL['2q_1l']['test_macro_f1'])}, "
          "which suggests that the rationale-guided encoder places the class information in a few directions "
          "that a shallow circuit can separate.")
        A(r"""\begin{table}[t]
\caption{Test macro-F1 (\%) by number of qubits and entangling layers $L$ (8 epochs).}
\label{tab:abl}
\centering\scriptsize
\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{l""" + "c" * nl + r"""}
\toprule
""" + head + "\n\\midrule\n" + body_ + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}""")

    A(r"\section{Conclusion and Future Work}")
    A("We presented QR-BERT, a hybrid quantum-classical transformer for explainable hate speech detection, together "
      "with a comparative survey of recent research lines in the field. An eight-qubit circuit with 72 trainable "
      "angles classifies posts as accurately as a classical layer of the same size, its decisions can be explained "
      "at the word level with attention, Integrated Gradients, LIME and SHAP, and the rationale-guided encoder "
      "lowers its false-alarm rate on harmless identity sentences. The trained circuit keeps its accuracy under "
      "finite shots and moderate depolarizing noise. In future work we plan to run the circuit on IBM quantum "
      "hardware, extend the study to Hindi and Hindi-English posts with multilingual HateCheck "
      + cite("rottger2022") + ", and train the encoder with federated learning across platforms.")
    return "\n\n".join(out)


def bib():
    lines = [r"\begin{thebibliography}{00}"]
    for k in CITED:
        lines.append(rf"\bibitem{{{k}}} " + tex(REFS[k]) + ".")
    lines.append(r"\end{thebibliography}")
    return "\n".join(lines)


def main():
    b = body()
    paper = r"""\documentclass[conference]{IEEEtran}
\usepackage{iftex}
\ifPDFTeX\else\usepackage{fontspec}\setmainfont{texgyretermes}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]\fi
\usepackage{cite}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{adjustbox}
\usepackage{url}
\graphicspath{{figs/}}

\begin{document}

\title{QR-BERT: A Rationale-Guided Hybrid Quantum-Classical Transformer for Explainable and Fair Hate Speech Detection}

\author{\IEEEauthorblockN{Thakur Narayan Dilip}
\IEEEauthorblockA{B.Tech CSE (DSAI), Roll No. 2023UG3011\\{}
Indian Institute of Information Technology Ranchi\\{}
Ranchi, India}
\and
\IEEEauthorblockN{Dr. Kirti Kumari}
\IEEEauthorblockA{Department of Computer Science and Engineering\\{}
Indian Institute of Information Technology Ranchi\\{}
Ranchi, India}}

\maketitle

\begin{abstract}
""" + abstract() + r"""
\end{abstract}

\begin{IEEEkeywords}
hate speech detection, quantum machine learning, variational quantum circuit, explainable AI, rationale supervision, unintended bias, HateXplain, HateCheck
\end{IEEEkeywords}

""" + b + "\n\n" + bib() + "\n\n\\end{document}\n"
    open(os.path.join(HERE, "paper.tex"), "w", encoding="utf8").write(paper)
    print("paper.tex written,", len(CITED), "references")


if __name__ == "__main__":
    main()
