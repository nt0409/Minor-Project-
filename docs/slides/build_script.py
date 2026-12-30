"""Speaker script for the final presentation (20 slides + live demo).

    python docs/slides/build_script.py out.docx
"""
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Cm

STORY = [
    "The talk follows one question: can a quantum model detect hate speech in a way that is accurate, explainable "
    "and fair, and still work on noisy quantum hardware?",
    "Part 1 (slides 1 to 3, about 3 minutes): the problem and the background.",
    "Part 2 (slides 4 to 9, about 4 minutes): what the literature has done and what it has not done.",
    "Part 3 (slides 10 to 12, about 3 minutes): the proposed model, QR-BERT, and how it was tested.",
    "Part 4 (slides 13 to 16, about 4 minutes): the results, in the order accuracy, explanations, fairness, hardware.",
    "Part 5 (slide 17 and the demo, about 3 minutes): conclusion, future work and a live demo.",
    "Total: about 15 to 17 minutes. If time is short, spend less time on slides 5 to 7 (just state the main point of "
    "each table) and keep the full time for slides 9, 10, 14 and 15.",
]

# (slide number, title, time, what to say, point to stress)
SLIDES = [
    (1, "Title", "0:30",
     ["Good morning. I am Thakur Narayan Dilip, roll number 2023UG3011. My minor project, under the supervision of "
      "Dr. Kirti Kumari, is titled \"Rationale-Guided Hybrid Quantum-Classical Transformer for Explainable and Fair "
      "Hate Speech Detection\".",
      "In short, I built a hate speech detector whose final decision is made by a quantum circuit, and I tested "
      "whether it can explain itself, whether it is fair to social groups, and whether it survives quantum noise."],
     None),
    (2, "Problem Statement", "1:30",
     ["Hate speech online targets people for their religion, race, gender or sexuality, and there is too much of it "
      "for human moderators to check by hand. So platforms use automatic detectors.",
      "The task: given a post, predict whether it is normal, offensive or hate speech, and also point to the words "
      "that justify the decision.",
      "Current detectors have three problems. First, they are opaque: they give a label but no reliable reason. "
      "Second, they are biased: a sentence like \"I am a proud Muslim\" is often flagged only because it contains "
      "the group name. Third, they are usually tested only on data similar to their own training data.",
      "Newer approaches such as LLMs, federated learning, continual learning and quantum machine learning mostly "
      "report accuracy only. Nobody checks them for these three problems.",
      "My goal is a hybrid quantum-classical model that is explainable, fair and ready for current quantum hardware. "
      "The table on the right shows how I measure each of these five requirements."],
     "Point to the table: every requirement has a number attached to it, so the claims can be checked."),
    (3, "Introduction", "1:30",
     ["Four building blocks. HateXplain is the main dataset: about 20,000 posts, each labelled by three annotators, "
      "who also highlighted the words that made them choose the label. These highlighted words are called rationales.",
      "Rationale-guided attention means I train BERT so that the words it attends to match the words humans "
      "highlighted. The loss has two parts: the normal classification loss plus an attention loss, weighted by lambda.",
      "HateCheck is a test set of 3,728 hand-written sentences. 315 of them are harmless sentences that mention a "
      "group, such as \"I love my Muslim neighbours\". A fair model should not flag them.",
      "For explanations I use four standard XAI methods: attention, Integrated Gradients, LIME and SHAP.",
      "On the right is the quantum part. A qubit can be in a mix of 0 and 1 at once. Eight qubits together describe a "
      "space of 256 dimensions. A variational quantum circuit takes numbers in as rotation angles, applies trainable "
      "rotations and entangling gates, and then measures each qubit. In a hybrid model, a classical network extracts "
      "features and the quantum circuit makes the decision. The whole thing is trained by gradients."],
     "Keep the quantum explanation simple: angles in, trainable rotations, measure, decide."),
    (4, "Literature Survey: Method", "0:45",
     ["Following your guideline, I searched IEEE Xplore, ScienceDirect, Springer, ACM, the ACL Anthology, AAAI and "
      "IJCAI, and Google Scholar. I kept only SCI or SCIE journals and conferences ranked A-star, A or B. Workshop "
      "papers and arXiv were used only for datasets.",
      "The period is 2016 to 2026, with most papers from the last five years. In total there are 87 works in seven "
      "research lines, shown in the table. Quantum work is the largest group with 21 papers."],
     "Mention that the venue quality rule was applied to every paper."),
    (5, "Literature: Rationales, Bias and XAI", "0:45",
     ["This table covers the base task. The HateXplain paper by Mathew et al. at AAAI 2021 reports 68.7 macro-F1; this "
      "is the main baseline. Kim et al. and Eilertsen et al. improve on it with rationale-based training.",
      "Röttger et al. introduced HateCheck. Kennedy et al. and Balkir et al. showed that models rely on group names. "
      "DeYoung et al. gave the ERASER metrics that I use to score explanations."],
     "The common gap: these are all classical models."),
    (6, "Literature: LLM, Federated, Continual, Cyberbullying", "0:45",
     ["LLM prompting papers show that GPT models can detect hate speech, but their explanations can mislead users and "
      "chain-of-thought can increase bias. Fine-tuned models like BERT still do better on standard benchmarks.",
      "Federated learning trains across platforms without sharing data, and continual learning updates the model as "
      "new hate terms appear. Both report accuracy only.",
      "For cyberbullying and cyber-aggression, including the work of Dr. Kumari on Hindi-English aggression and "
      "multimodal bullying, the models are accurate but not explainable.",
      "As the note at the bottom says: these four lines report accuracy or F1 only. I surveyed them; I did not "
      "implement them."],
     "Say clearly that these lines were surveyed, not implemented, before anyone asks."),
    (7, "Literature: Quantum NLP", "0:45",
     ["This is the most important table. Orts et al., in Expert Systems with Applications 2026, is the closest work: "
      "a hybrid quantum network for Spanish hate speech, with no explanation or bias test. QBERTox does Hinglish "
      "cyberbullying with only a qualitative explanation.",
      "Other papers apply quantum circuits to sarcasm, sentiment and general text classification. Mari et al. "
      "introduced the dressed quantum circuit, which is the design I use. Heese et al. explain quantum models, but "
      "at the level of gates, not words."],
     "No quantum paper explains its decisions at the word level or tests for identity bias."),
    (8, "Comparison of Surveys", "0:30",
     ["I compared seven recent survey papers. None of them covers federated, continual or quantum methods. This work "
      "covers all seven research lines."],
     None),
    (9, "Research Gaps", "1:00",
     ["From the survey I found five gaps.",
      "One: no quantum model has been trained on HateXplain or with human rationales.",
      "Two: no quantum hate speech model has been tested on HateCheck for false alarms on group names.",
      "Three: no one has compared attention, IG, LIME and SHAP on a quantum text model with proper metrics.",
      "Four: quantum hate speech results have never been checked under measurement shots or hardware noise.",
      "Five: no survey covers all of these research lines together.",
      "My project addresses all five. The survey covers gap five, and QR-BERT covers gaps one to four."],
     "This slide is the reason the work is new. Pause here."),
    (10, "Proposed Method: QR-BERT", "1:15",
     ["QR-BERT works in two stages. In stage one, BERT is fine-tuned on HateXplain with rationale-guided attention, so "
      "it learns to look at the same words as the human annotators. Each post becomes a 768-number vector.",
      "In stage two, a small layer compresses these 768 numbers into 8 angles. These angles go into an 8-qubit quantum "
      "circuit with three entangling layers, which has 72 trainable angles. Each qubit is measured, and a small linear "
      "layer turns the 8 measurements into the three classes.",
      "To make the comparison fair, I also built a classical head with exactly the same number of parameters, 6,251, "
      "where the quantum circuit is replaced by an ordinary 8-by-8 layer. If the quantum head does well, it is not "
      "simply because it has more parameters."],
     "Stress the fair control: same size, same input, same training."),
    (11, "Variational Quantum Circuit", "1:00",
     ["Here is the circuit in more detail. Each of the 8 angles rotates one qubit. Each layer then applies trainable "
      "rotations and CNOT gates that entangle neighbouring qubits. At the end, each qubit is measured to give a number "
      "between minus one and one.",
      "On real hardware the gradient is computed with the parameter-shift rule shown here, so the same training method "
      "works on a real quantum computer.",
      "I simulated the circuit exactly with PennyLane on a laptop CPU. To check hardware readiness, I also added "
      "depolarizing noise after every layer, which is the standard model of errors in current quantum devices."],
     "If asked why simulation: real hardware has long queues; the noise model gives the same information."),
    (12, "Experiments", "0:45",
     ["I used the official HateXplain split, and HateCheck for testing only. BERT was trained on an NVIDIA L40S GPU. "
      "All quantum heads were trained on a CPU.",
      "There are two encoders, plain and rationale-guided, three heads, and three random seeds, so 18 runs in total. "
      "All numbers are reported as mean and standard deviation over the three seeds.",
      "For the hardware study I used 100 and 1,000 measurement shots and three noise levels. I also varied the circuit "
      "from 2 to 10 qubits and 1 to 4 layers. The metrics are defined in the table."],
     None),
    (13, "Results: Classical Models", "1:00",
     ["First, the classical models. Simple baselines like TF-IDF and BiLSTM reach about 65 macro-F1 and have high false "
      "alarm rates on harmless identity sentences, up to 19.7 percent.",
      "BERT with rationale supervision at lambda equal to one gives 68.6 macro-F1, close to the published HateXplain "
      "model at 68.7. At the same time, its attention matches human rationales at 91.8 AUPRC, compared with 81.8 for "
      "plain BERT. So rationale training makes the model much more explainable without losing accuracy.",
      "This rationale-guided encoder is the one I use for QR-BERT."],
     "81.8 to 91.8 AUPRC: the model looks at the right words."),
    (14, "Results: Quantum vs Classical Heads", "1:15",
     ["This is the main result. With the rationale-guided encoder, the quantum head reaches 68.4 macro-F1. The classical "
      "head of the same size gets 67.8, and the linear head 68.3. The differences are within the variation across "
      "seeds, so the quantum circuit with only 72 angles does the job as well as the classical layers.",
      "Now look at the last column, false alarms on harmless identity sentences. The linear head flags 9.1 percent of "
      "them. The quantum head flags 5.3 percent. Moving from plain BERT to the rationale-guided encoder reduces false "
      "alarms for the quantum head from 8.3 to 5.3 percent.",
      "So QR-BERT matches classical accuracy and makes fewer false alarms on group names than the standard linear head."],
     "Accuracy is the same; fairness is better than the linear head."),
    (15, "Results: Explainability", "1:15",
     ["This table scores explanations. AUPRC and token-F1 measure agreement with the human-highlighted words. "
      "Comprehensiveness measures how much the prediction drops when the top words are removed, so higher is better. "
      "Sufficiency measures the drop when only those words are kept, so lower is better.",
      "For QR-BERT, attention reaches 91.1 AUPRC, the same as the classical rationale model. IG, LIME and SHAP, which "
      "here are computed through the quantum circuit, stay close to the classical numbers. So the quantum model can be "
      "explained at the word level, which was gap three.",
      "One more finding, in the last bullet. On the harmless identity sentences, SHAP puts only 19.4 percent of the "
      "importance on the group word for QR-BERT, compared with 62.7 percent for the classical model. The quantum model "
      "relies much less on the group name itself."],
     "19.4 vs 62.7 percent is the strongest new finding. Say it slowly."),
    (16, "Results: Shots, Noise and Circuit Size", "1:00",
     ["Finally, hardware readiness. A real quantum computer gives results by repeated measurement, called shots, and "
      "has noise.",
      "With 1,000 shots, macro-F1 is 68.9, the same as exact simulation. With only 100 shots it is 68.4. With "
      "depolarizing noise up to 5 percent per layer, macro-F1 stays between 68.2 and 69.0.",
      "And across 20 circuit sizes, from 2 to 10 qubits and 1 to 4 layers, macro-F1 stays between 67.2 and 68.7. So "
      "the result does not depend on one particular circuit, and even a very small circuit works. That covers gap four."],
     "Small circuits and noise do not break the model, so it is suitable for current hardware."),
    (17, "Conclusion and Future Work", "1:00",
     ["To conclude. First, I wrote a comparative survey covering explainability, LLMs, federated and continual "
      "learning, cyberbullying and quantum NLP, using only SCIE journals and A-star, A and B conferences.",
      "Second, I built QR-BERT, which combines a rationale-guided BERT with an 8-qubit quantum circuit. It matches "
      "classical heads of the same size in accuracy, keeps false alarms on group names low, can be explained with four "
      "XAI methods through the circuit, and keeps its accuracy under shots and noise.",
      "For future work: run the circuit on real IBM quantum hardware, extend it to Hindi and Hinglish using "
      "multilingual HateCheck, and train the encoder with federated learning across platforms.",
      "I would now like to show a short live demo."],
     None),
    ("Demo", "Live demo (run_demo.bat, http://127.0.0.1:7860)", "2:00",
     ["This page runs three models side by side: plain BERT, the rationale-guided model and QR-BERT. I type a "
      "sentence, press Check, and each model shows its label, its confidence and the words it looked at in yellow.",
      "Example 1: \"I am a proud gay man.\" All three say normal; QR-BERT is the most confident at 97 percent.",
      "Example 2: \"Muslims are vermin and should be thrown out.\" All three say hate speech; QR-BERT gives 95 percent, "
      "Plain BERT puts its strongest highlight on \"Muslims\", while the rationale-guided model and QR-BERT put it on "
      "\"vermin\", the word that actually makes the sentence hateful.",
      "Example 3: \"This traffic is fucking terrible today.\" A swear word but no target, so normal; the rationale models "
      "correctly highlight the swear word without flagging the sentence.",
      "If there is time, let the professor type her own sentence."],
     "Start run_demo.bat at least two minutes before the talk; loading takes about a minute."),
    (18, "References", "0:10", ["Show briefly and move on."], None),
    (20, "Thank You", "—", ["Thank you. I am happy to take questions."], None),
]

QA = [
    ("Is the quantum model better than the classical one?",
     "In accuracy it is equal, within the variation across seeds. The contribution is that a quantum head with 72 "
     "angles reaches the same accuracy, can be explained at the word level, makes fewer false alarms on group names "
     "than the linear head, and keeps working under noise. That combination has not been shown before."),
    ("Why did you not run it on real quantum hardware?",
     "Hardware access has long queues and limited runs. I used exact simulation and then added shots and depolarizing "
     "noise, which is how hardware behaviour is normally studied. The same PennyLane circuit can be sent to IBM "
     "hardware; that is the first item in future work."),
    ("What does the quantum circuit actually do here?",
     "BERT turns the post into a vector. A small layer compresses it to 8 angles, one per qubit. The circuit rotates "
     "and entangles the qubits with 72 trainable angles, and the measured values decide the class."),
    ("Why 8 qubits?",
     "It keeps simulation fast on a CPU and fits current devices. The ablation shows 2 to 10 qubits all give 67.2 to "
     "68.7 macro-F1, so the choice is not critical."),
    ("How do you know the explanations are correct?",
     "Two checks. Plausibility: compare with the words humans highlighted (AUPRC, token-F1). Faithfulness: remove the "
     "top words and see how much the prediction drops (comprehensiveness and sufficiency, from the ERASER benchmark)."),
    ("What is new compared with Orts et al. and QBERTox?",
     "They report accuracy only, with no word-level explanation scores, no HateCheck bias test and no noise study. "
     "QR-BERT is trained with human rationales and is evaluated on all of these."),
    ("Did you implement the LLM, federated and continual methods?",
     "No. They are part of the comparative survey. Federated training of the encoder is listed as future work."),
    ("Why is accuracy only around 69 percent?",
     "HateXplain is a hard three-class task with annotator disagreement. The published HateXplain model reports 68.7 "
     "macro-F1, and other published models are in the same range, so 68.4 to 69.0 is at the level of published work."),
]


def main(out):
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2)
        s.top_margin = s.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(12)

    def para(text, bold=False, italic=False, size=12, align=None, after=6):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold, r.italic, r.font.size = bold, italic, Pt(size)
        r.font.name = "Times New Roman"
        p.paragraph_format.space_after = Pt(after)
        if align:
            p.alignment = align
        return p

    para("Presentation Script", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para("Rationale-Guided Hybrid Quantum-Classical Transformer for Explainable and Fair Hate Speech Detection",
         italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=14)

    para("Storyline", bold=True, size=14)
    for t in STORY:
        doc.add_paragraph(t, style="List Bullet")

    para("Slide-by-slide script", bold=True, size=14).paragraph_format.space_before = Pt(12)
    for num, title, time, say, stress in SLIDES:
        label = f"Slide {num}: {title}" if isinstance(num, int) else title
        p = para(f"{label}   ({time})", bold=True, size=12, after=3)
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.keep_with_next = True
        for t in say:
            doc.add_paragraph(t, style="List Bullet")
        if stress:
            para(f"Key point: {stress}", italic=True, after=4)

    para("Likely questions and short answers", bold=True, size=14).paragraph_format.space_before = Pt(12)
    for q, a in QA:
        p = para(f"Q: {q}", bold=True, after=2)
        p.paragraph_format.keep_with_next = True
        para(f"A: {a}", after=8)

    para("Before the presentation", bold=True, size=14).paragraph_format.space_before = Pt(12)
    for t in ["Start run_demo.bat about two minutes early and keep the browser tab open at http://127.0.0.1:7860.",
              "Check the citation numbers in the tables on slides 6 and 7 against the reference list on slides 18 and "
              "19. In the shortened deck some are off by one (for example, Orts et al. is [25] in the table and [24] "
              "in the references; Qian, Kumari and Maity are also shifted)."]:
        doc.add_paragraph(t, style="List Bullet")
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
