# -*- coding: utf-8 -*-
"""Thesis text: front matter, chapters 1-3 and the reference list.

Block types used by build_thesis.py
  ("h1", "CHAPTER n", "TITLE")      chapter heading (new page)
  ("h2", "n.m Title")  ("h3", "n.m.k Title")
  ("p", "text with {cite:key} markers")
  ("bullets", [..])   ("numbered", [..])
  ("eq", "equation text", "(n.m)")
  ("table", "Table caption", [header], [[row], ...], [relative column widths])
  ("fig", "path relative to repo", "Figure caption", width_in_inches)
"""

TITLE = "Rationale-Guided Hybrid Quantum-Classical Transformer for Explainable and Fair Hate Speech Detection"
STUDENT, ROLL = "Thakur Narayan Dilip", "2023UG3011"
SUPERVISOR = "Dr. Kirti Kumari"
SUPERVISOR_DEPT = "(Department of Computer Science & Engineering, IIIT Ranchi)"

ABSTRACT = [
    "Automatic hate speech detectors are widely used for content moderation, but most of them do not explain "
    "their decisions, they often flag harmless sentences that mention a social group, and they are usually tested "
    "only on data drawn from their own training set. In the last five years, four further lines of work have been "
    "applied to this task: large language model (LLM) prompting, federated learning, continual learning and "
    "quantum machine learning. These lines have not been compared in a single survey, and quantum models for hate "
    "speech have not been evaluated for explanation quality or identity bias.",
    "This report addresses both points. First, it presents a comparative survey of NREFS published works drawn mainly from "
    "SCI/SCIE-indexed journals and CORE A*/A/B conferences, covering transformer and rationale-based models, "
    "explainable AI (XAI), LLM prompting, federated and continual learning, quantum and quantum-inspired NLP, and "
    "cyberbullying and cyber-aggression detection. A coverage analysis shows that none of eight recent surveys spans "
    "these areas, and that quantum hate speech work has never been evaluated for explanation quality or identity bias.",
    "Second, it proposes QR-BERT, a rationale-guided hybrid quantum-classical transformer. A BERT encoder is "
    "fine-tuned on the HateXplain benchmark with an auxiliary loss that aligns its [CLS] attention with "
    "human-highlighted words. Its sentence representation is compressed to eight angles and classified by an "
    "eight-qubit variational quantum circuit with three strongly entangling layers, simulated with PennyLane. "
    "The quantum head is compared with a parameter-matched classical head (identical parameter count) "
    "and the standard linear head, over two encoders and three seeds. The full hybrid model is explained with "
    "attention, Integrated Gradients, LIME and SHAP and scored with the ERASER plausibility and faithfulness "
    "metrics. It is also tested on the 3,728 functional tests of HateCheck and under finite measurement shots and "
    "depolarizing noise.",
    "RESULTS_PARAGRAPH",
    "Keywords: hate speech detection, explainable AI, quantum machine learning, variational quantum circuit, "
    "rationale supervision, HateXplain, HateCheck, identity bias.",
]

ACK = [
    "I express my sincere gratitude to my supervisor, Dr. Kirti Kumari, Department of Computer Science & "
    "Engineering, Indian Institute of Information Technology Ranchi, for her guidance throughout this project. Her "
    "suggestion to survey the wider research landscape of quantum, prompting, federated and continual learning, and "
    "to hold every source to the standard of indexed journals and ranked conferences, shaped both the direction and "
    "the quality of this work.",
    "I thank the Department of Computer Science & Engineering and the Institute for providing the academic "
    "environment and resources for this minor project. I also acknowledge the authors of the HateXplain and "
    "HateCheck benchmarks and the developers of the open-source libraries PyTorch, Hugging Face Transformers, "
    "PennyLane, Captum, SHAP and LIME, on which this work is built.",
    "Finally, I thank my family and friends for their constant support and encouragement.",
]

# ------------------------------------------------------------------------------------------- chapter 1
CH1 = [
    ("h1", "CHAPTER 1", "INTRODUCTION"),
    ("h2", "1.1 Background"),
    ("p", "Social media platforms host billions of posts every day, and a measurable share of them attacks people "
          "for who they are: their religion, race, gender, sexual orientation or nationality. Such hate speech is "
          "associated with harassment, radicalisation and offline violence, and platforms are now legally required "
          "in many countries to remove it quickly. Manual moderation cannot keep up with this volume, so automatic "
          "detection has become a central task in natural language processing (NLP) {cite:schmidt2017} "
          "{cite:fortuna2018}."),
    ("p", "Early detectors used bag-of-words features and linear classifiers {cite:davidson2017} "
          "{cite:waseem2016}. Pre-trained transformers such as BERT {cite:devlin2019} raised accuracy substantially, "
          "and the HateXplain benchmark {cite:mathew2021} added a second requirement: a model should not only label "
          "a post as hate speech, offensive or normal, but also point to the words that justify the label, so that "
          "moderators and affected users can understand and contest the decision. HateXplain therefore provides, for "
          "every toxic post, word-level rationales highlighted by three human annotators."),
    ("p", "Two weaknesses of current models motivate this project. The first is unintended identity bias: models "
          "learn that group names such as \"muslim\", \"gay\" or \"women\" co-occur with hate in training data, and "
          "then flag harmless sentences such as \"I am proud to be a Muslim\" {cite:dixon2018} {cite:kennedy2020} "
          "{cite:sap2019}. The second is the lack of independent testing: models are usually scored only on a "
          "held-out split of their own dataset. HateCheck {cite:rottger2021} addresses this with 3,728 hand-crafted "
          "functional tests, and it exposes failures that in-domain accuracy hides."),
    ("p", "In parallel, the research frontier has moved in four directions: prompting of large language models "
          "(LLMs) {cite:roy2023} {cite:yang2023}, federated learning for privacy-preserving moderation "
          "{cite:gala2023}, continual learning for evolving hate {cite:qian2021}, and quantum machine learning "
          "(QML) {cite:orts2026}. Quantum models represent data in a Hilbert space whose dimension grows "
          "exponentially with the number of qubits, while using few trainable parameters {cite:schuld2020} "
          "{cite:cerezo2021}. Hybrid "
          "quantum-classical networks, in which a classical encoder feeds a small variational quantum circuit, can "
          "already be trained on simulators and run on today's noisy intermediate-scale quantum (NISQ) devices "
          "{cite:preskill2018} {cite:mari2020}. Whether such models can meet the explainability and fairness "
          "standards that hate speech detection requires has never been studied."),
    ("h2", "1.2 Motivation"),
    ("p", "The project is motivated by three observations made during the literature survey (Chapter 2)."),
    ("numbered", [
        "Quantum NLP has reached hate speech only very recently. The single quantum hate speech paper in an "
        "SCI-indexed journal {cite:orts2026} studies Spanish tweets with a non-pretrained encoder and reports "
        "neither explanations nor bias tests. A code-mixed cyberbullying model with a quantum layer {cite:qbertox2025} "
        "shows LIME and SHAP examples but measures neither plausibility nor faithfulness.",
        "Explainability and fairness are evaluated separately in each research line. Rationale-based models are "
        "tested for plausibility but not on HateCheck; LLM, federated, continual and quantum studies report "
        "accuracy or F1 only.",
        "No survey compares these new directions side by side. Eight recent surveys published between 2021 and "
        "2025 were examined; none covers federated, continual or quantum methods, and only one covers both LLMs "
        "and XAI (Section 2.9).",
    ]),
    ("p", "This project therefore studies a hybrid quantum model that is explainable by design and tested for "
          "identity bias, and places it within a survey of the research lines listed above."),
    ("h2", "1.3 Problem Statement"),
    ("p", "Let a post be a sequence of words x = (w₁, …, wₙ) with label y ∈ {normal, offensive, hate speech} and, "
          "for toxic posts, a human rationale r = (r₁, …, rₙ), where rᵢ ∈ [0, 1] is the fraction of annotators "
          "who highlighted wᵢ. The goal is to learn a classifier f_θ that combines a classical transformer "
          "encoder with a variational quantum circuit such that:"),
    ("numbered", [
        "f_θ classifies posts at least as well as a classical head with the same number of trainable parameters;",
        "the words that f_θ relies on, as measured by attention, Integrated Gradients, LIME and SHAP, agree with r "
        "(plausibility) and truly drive the decision (faithfulness);",
        "f_θ rarely flags harmless sentences that mention an identity group, measured on HateCheck; and",
        "the quantum part of f_θ stays reliable when its expectation values are estimated from a finite number of "
        "measurement shots or corrupted by hardware noise.",
    ]),
    ("h2", "1.4 Objectives of the Project"),
    ("numbered", [
        "To conduct a comparative survey of hate speech, cyberbullying and cyber-aggression detection across "
        "transformer, rationale, XAI, LLM-prompting, federated, continual and quantum approaches, restricted mainly "
        "to SCI/SCIE journals and CORE A*/A/B conferences, and to identify the open research gap.",
        "To reproduce the HateXplain benchmark and build strong classical baselines: TF-IDF with logistic "
        "regression, a BiLSTM and fine-tuned BERT.",
        "To train a rationale-guided BERT encoder whose attention is aligned with human rationales, and an "
        "identity-masking variant that reduces reliance on group names.",
        "To design QR-BERT, a hybrid model in which the rationale-guided encoder feeds an eight-qubit variational "
        "quantum circuit, and to compare it fairly with a parameter-matched classical head and the standard linear "
        "head.",
        "To explain the hybrid model with four XAI methods and score them with ERASER plausibility and "
        "faithfulness metrics.",
        "To stress-test all models on HateCheck and examine the quantum head under finite shots and depolarizing "
        "noise.",
    ]),
    ("h2", "1.5 Contributions"),
    ("bullets", [
        "A comparative survey of NREFS works across seven research lines, with a topic coverage analysis of eight "
        "existing surveys showing that no survey spans quantum, LLM, federated, continual, XAI and cyberbullying "
        "research together.",
        "QR-BERT, a hybrid quantum-classical hate speech detector whose encoder is trained with human rationales "
        "on HateXplain.",
        "A token-level XAI evaluation of a hybrid quantum-classical text classifier, comparing attention, "
        "Integrated Gradients, LIME and SHAP with ERASER plausibility and faithfulness metrics.",
        "A HateCheck functional and identity-bias evaluation of a quantum hate speech model.",
        "A NISQ-readiness study of the quantum head under finite measurement shots and depolarizing noise, and an "
        "ablation over the number of qubits and entangling layers.",
        "An open-source, CPU-runnable codebase, an interactive demo and all trained models.",
    ]),
    ("h2", "1.6 Organisation of the Report"),
    ("p", "Chapter 2 presents the comparative literature survey, the research gaps and the datasets. Chapter 3 "
          "describes the design and methodology of QR-BERT, its baselines, the explainability methods and the "
          "evaluation protocol. Chapter 4 reports and discusses the simulation results. Chapter 5 concludes the "
          "report and outlines future work."),
]

# ------------------------------------------------------------------------------------------- chapter 2
CH2 = [
    ("h1", "CHAPTER 2", "LITERATURE SURVEY"),
    ("h2", "2.1 Survey Methodology"),
    ("p", "The survey followed a structured search. Sources were IEEE Xplore, ScienceDirect, SpringerLink, the ACM "
          "Digital Library, the ACL Anthology, AAAI and IJCAI proceedings, and Google Scholar for forward and "
          "backward citation tracking. Search strings combined the task terms \"hate speech\", \"offensive "
          "language\", \"toxicity\", \"cyberbullying\" and \"cyber-aggression\" with the method terms "
          "\"rationale\", \"explainable\", \"attention\", \"SHAP\", \"LIME\", \"large language model\", "
          "\"prompting\", \"federated\", \"continual\", \"lifelong\", \"quantum\", \"variational quantum circuit\" "
          "and \"QNLP\"."),
    ("p", "Following the supervisor's guidelines, the inclusion criteria were:"),
    ("numbered", [
        "Venue quality: journals indexed in SCI/SCIE (e.g. IEEE Transactions, IEEE Access, Expert Systems with "
        "Applications, Information Processing & Management, Neurocomputing, Soft Computing, ACM Computing Surveys) "
        "or conferences ranked A*, A or B in the CORE ranking (e.g. ACL, EMNLP, NAACL, AAAI, IJCAI, SIGIR, WWW, "
        "EACL, COLING, ICASSP). Findings volumes of ACL and EMNLP, which are peer-reviewed and published in the "
        "ACL Anthology, were included and are marked separately. Workshop and arXiv-only papers were kept only "
        "where they are the sole source of a dataset or a direct predecessor of this work.",
        "Period: 2016 to 2026, with the last five years (2021–2026) emphasised for the emerging directions.",
        "Relevance: the work addresses hate, offensive, toxic or bullying content, or it is a method paper "
        "(XAI, quantum ML) that this project directly builds on.",
    ]),
    ("p", "After screening titles, abstracts and venues, NREFS works are cited in this report. Each primary study was recorded with its venue, ranking, dataset, method, main "
          "result and limitation, and the tables in this chapter are drawn from those records."),
    ("counts_table",),

    ("h2", "2.2 Base Paper: HateXplain and Rationale-Based Models"),
    ("p", "Mathew et al. {cite:mathew2021} introduced HateXplain at AAAI 2021 (CORE A*), the first hate speech "
          "benchmark that annotates each post along three axes: the class (hate speech, offensive, normal), the "
          "targeted community and word-level rationales. It contains 20,148 posts from Twitter and Gab. The authors "
          "trained BERT with attention supervision, an auxiliary loss that pushes the [CLS] attention of the last "
          "layer toward the human rationales, and reported 69.8% accuracy and 68.7 macro-F1 together with ERASER "
          "explainability metrics {cite:deyoung2020}. They also showed that models trained with rationales make "
          "fewer biased decisions toward target communities."),
    ("p", "Later work built on this idea. Kim et al. {cite:kim2022} (COLING 2022) pre-trained BERT to predict "
          "masked rationales before fine-tuning (MRP) and reached 70.4% accuracy and 69.9 macro-F1. Eilertsen et al. "
          "{cite:eilertsen2026} (AAAI 2026) aligned attention with rationales through supervised rational attention "
          "(SRA) and reported 69.6% accuracy and 68.2 macro-F1 with improved explanation quality. Caselli et al. "
          "{cite:caselli2021} re-trained BERT on banned Reddit communities (HateBERT). None of these studies "
          "evaluates on HateCheck or examines a non-classical model."),
    ("table", "Table 2.2: Rationale-based and bias-aware hate speech models",
     ["Ref.", "Venue (rank)", "Method", "Dataset", "Main result", "Limitation"],
     [["Mathew et al. [mathew2021]", "AAAI 2021 (A*)", "BERT + attention supervision", "HateXplain",
       "Acc 69.8, F1 68.7", "No functional tests"],
      ["Kim et al. [kim2022]", "COLING 2022 (B)", "Masked rationale pre-training", "HateXplain",
       "Acc 70.4, F1 69.9", "Two-stage training; no HateCheck"],
      ["Eilertsen et al. [eilertsen2026]", "AAAI 2026 (A*)", "Supervised rational attention", "HateXplain",
       "Acc 69.6, F1 68.2", "Classical only; no HateCheck"],
      ["Dixon et al. [dixon2018]", "AIES 2018", "Data balancing for identity terms", "Wikipedia Talk",
       "Lower identity bias (pinned AUC)", "Needs extra data"],
      ["Kennedy et al. [kennedy2020]", "ACL 2020 (A*)", "SOC explanation regularisation", "Gab, Stormfront",
       "Fewer group-name false positives", "Needs a curated list"],
      ["Attanasio et al. [attanasio2022]", "Findings ACL 2022", "Entropy attention regularisation", "Misogyny, MLMA",
       "Bias reduced without a list", "Small drop in F1"],
      ["Ramponi & Tonelli [ramponi2022]", "NAACL 2022 (A)", "Data-centric spurious-artifact study", "Several",
       "Shows lexical shortcuts", "Analysis only"],
      ["Röttger et al. [rottger2021]", "ACL 2021 (A*)", "HateCheck functional tests", "3,728 cases",
       "Reveals hidden failures", "Test suite only"]],
     [2.0, 1.4, 1.9, 1.2, 1.5, 1.6]),

    ("h2", "2.3 Bias and Identity Terms"),
    ("p", "Identity bias is the most documented failure of hate speech models. Dixon et al. {cite:dixon2018} "
          "measured unintended bias with synthetic identity templates; Sap et al. {cite:sap2019} showed that "
          "tweets in African-American English are up to twice as likely to be flagged; Kennedy et al. "
          "{cite:kennedy2020} regularised post-hoc explanations so that group names receive little importance; and "
          "Attanasio et al. {cite:attanasio2022} replaced word lists with entropy-based attention regularisation. "
          "Garg et al. {cite:garg2023} survey these methods in ACM Computing Surveys. Two simple mitigation "
          "strategies are used in this project as classical baselines: masking neutral group names during training, "
          "and rationale supervision, which teaches the model to attend to the words humans consider hateful rather "
          "than to the group names around them."),

    ("h2", "2.4 Explainable AI for Hate Speech"),
    ("p", "Explanations are produced either by design or after training. Attention weights are a by-design "
          "explanation, although whether they explain decisions has been debated {cite:jain2019} "
          "{cite:wiegreffe2019}. Post-hoc explainers treat the model as a function: LIME {cite:ribeiro2016} fits a "
          "local linear surrogate on perturbed inputs; SHAP {cite:lundberg2017} distributes the prediction among "
          "the words with Shapley values; and Integrated Gradients {cite:sundararajan2017} integrates gradients "
          "along a path from a neutral baseline. ERASER {cite:deyoung2020} standardised the evaluation of "
          "explanations by plausibility (agreement with human rationales) and faithfulness (whether removing the "
          "selected words changes the prediction). Attanasio et al. {cite:ferret2023} released ferret, a framework "
          "for benchmarking explainers on transformers, and Balkir et al. {cite:balkir2022} used necessity and "
          "sufficiency to audit hate speech classifiers for reliance on identity terms."),
    ("table", "Table 2.3: Families of XAI methods used in hate speech research",
     ["Family", "Representative method", "How it explains", "Cost per post", "Used in this project"],
     [["Attention-based", "Last-layer [CLS] attention", "Model's own weights", "1 forward pass", "Yes"],
      ["Gradient-based", "Integrated Gradients [sundararajan2017]", "Path integral of gradients", "50 passes",
       "Yes"],
      ["Perturbation, surrogate", "LIME [ribeiro2016]", "Local linear model", "300 passes", "Yes"],
      ["Perturbation, game theory", "Kernel SHAP [lundberg2017]", "Shapley values", "300 passes", "Yes"],
      ["Counterfactual", "Necessity / sufficiency [balkir2022]", "Minimal edits", "Many passes",
       "Identity audit"],
      ["Generative", "LLM free-text rationales [yang2023]", "Natural-language reasons", "1 LLM call",
       "Surveyed"]],
     [1.7, 2.3, 1.7, 1.2, 1.4]),

    ("h2", "2.5 Large Language Models and Prompting"),
    ("p", "Since 2023, LLMs have been studied as zero-shot detectors, annotators and explainers. Roy et al. "
          "{cite:roy2023} probed GPT-3.5 on HateXplain and Implicit Hate and found that adding the target group "
          "to the prompt improves detection by about 20–30%. HARE {cite:yang2023} fine-tuned Flan-T5 on "
          "chain-of-thought rationales written by an LLM, and HateCOT {cite:nghiem2024} assembled 52,000 posts "
          "with GPT-generated explanations. Wang et al. {cite:wang2023} (IJCAI 2023) showed in a study with about "
          "2,400 participants that persuasive GPT-3 explanations can mislead human moderators. Shaikh et al. "
          "{cite:shaikh2023} (ACL 2023) found that zero-shot chain-of-thought increases biased and toxic outputs. "
          "Zhang et al. {cite:zhang2024} (AAAI 2024) distilled decision-tree-of-thought prompting into small "
          "students, and HateGuard {cite:vishwamitra2024} (IEEE S&P 2024) updated chain-of-thought prompts for "
          "new waves of hate."),
    ("p", "Journal studies compare LLMs with fine-tuned encoders. Zampieri et al. {cite:zampieri2023} "
          "(Natural Language Engineering) found that zero-shot LLMs still lag the best fine-tuned systems on "
          "OffensEval; Li et al. {cite:li2024hot} (ACM Transactions on the Web) measured about 80% agreement between "
          "ChatGPT and crowd labels; Cirillo et al. {cite:cirillo2025} (Information Processing & Management) "
          "compared 20 LLMs for cyberbullying; and Pan et al. {cite:pan2024} compared fine-tuning, zero-shot and "
          "few-shot strategies. Das et al. {cite:das2024} evaluated ChatGPT on HateCheck. Huang et al. "
          "{cite:huang2023} and Kumar et al. {cite:kumar2024} studied ChatGPT for implicit hate and rule-based "
          "moderation, and Di Bonaventura et al. {cite:dibonaventura2025} instruction-tuned Llama-2 to explain "
          "abusive language."),
    ("table", "Table 2.4: LLM and prompting studies (selected)",
     ["Ref.", "Venue (rank)", "Models", "Data", "Main finding", "Gap w.r.t. this project"],
     [["Roy et al. [roy2023]", "Findings EMNLP 2023", "GPT-3.5, zero-shot", "HateXplain, Implicit Hate",
       "Target info +20–30%", "No token-level plausibility"],
      ["Yang et al. [yang2023]", "Findings EMNLP 2023", "Flan-T5 + LLM CoT", "SBIC, Implicit Hate",
       "Better generalisation", "Free-text explanations only"],
      ["Nghiem & Daumé [nghiem2024]", "Findings EMNLP 2024", "Llama + LoRA", "HateCOT (52k)",
       "Better zero/few-shot", "No identity-bias test"],
      ["Wang et al. [wang2023]", "IJCAI 2023 (A*)", "GPT-3", "HateXplain", "Explanations persuade users",
       "Human study only"],
      ["Shaikh et al. [shaikh2023]", "ACL 2023 (A*)", "GPT-3 family", "Bias benchmarks",
       "CoT increases bias", "Not a detector"],
      ["Zhang et al. [zhang2024]", "AAAI 2024 (A*)", "DToT + distillation", "Toxicity sets", "Up to +4.6%",
       "Rationales not checked"],
      ["Zampieri et al. [zampieri2023]", "Nat. Lang. Eng. (SCIE)", "6 LLMs vs BERT", "OLID",
       "LLMs lag fine-tuned", "No explanations"],
      ["Cirillo et al. [cirillo2025]", "IP&M 2025 (SCIE Q1)", "20 LLMs", "4 cyberbullying sets",
       "Llama-3-8B strong", "No XAI"],
      ["Das et al. [das2024]", "LREC-COLING 2024", "ChatGPT", "HateCheck", "Functional failures exposed",
       "No rationales"]],
     [1.9, 1.5, 1.4, 1.4, 1.6, 1.8]),

    ("h2", "2.6 Federated and Continual Learning"),
    ("p", "Federated learning trains a shared model across clients without moving their data, which suits "
          "platforms that cannot share user posts. Gala et al. {cite:gala2023} (EACL 2023) showed improvements of "
          "up to 6.81% F1 with federated training over several English datasets; Singh and Thakur "
          "{cite:singh2024} (NAACL 2024) proposed fair client selection for 13 low-resource Indian languages; "
          "Samee et al. {cite:samee2023} (IEEE Access) fused federated learning with emotion features for "
          "cyberbullying; and Leonidou et al. {cite:leonidou2023} added differential privacy for content "
          "moderation."),
    ("p", "Continual learning addresses the fact that hate evolves: new slurs, targets and events appear "
          "continuously. Qian et al. {cite:qian2021} (NAACL 2021) proposed lifelong hate speech classification "
          "with variational representations and a memory module; Omrani et al. {cite:omrani2024} built a benchmark "
          "of 84 problematic-content tasks; Di Bonaventura et al. {cite:hatevolution2025} showed that static "
          "benchmarks misjudge models over time; and ContiGuard {cite:contiguard2026} (WWW 2026) defends against "
          "evolving evasive perturbations. All of these studies report accuracy, F1 or AUC; none measures "
          "explanation quality or HateCheck behaviour."),

    ("h2", "2.7 Quantum and Quantum-Inspired NLP"),
    ("p", "Variational quantum circuits (VQCs) encode classical data into qubit rotations and apply trainable "
          "entangling layers whose measured expectation values act as features {cite:schuld2020} "
          "{cite:benedetti2019} {cite:cerezo2021}. Havlíček et al. {cite:havlicek2019} (Nature) introduced "
          "quantum-enhanced feature spaces, and Mari et al. {cite:mari2020} (Quantum) proposed transfer learning "
          "with a \"dressed\" quantum circuit placed on top of a pre-trained classical network, the design that "
          "QR-BERT follows. Gradients of circuit parameters can be computed exactly on hardware with the "
          "parameter-shift rule {cite:schuld2019}, and frameworks such as PennyLane {cite:bergholm2018} simulate "
          "these circuits on a CPU."),
    ("p", "Text applications began with compositional DisCoCat models executed on IBM hardware {cite:lorenz2023} "
          "(JAIR), quantum-enhanced SVMs for sentiment {cite:ruskanda2023} (IEEE Access), quantum self-attention "
          "networks {cite:li2024qsann} (Science China Information Sciences) and quantum LSTMs {cite:chen2022} "
          "{cite:disipio2022} (ICASSP). Quantum-inspired complex-valued networks were applied to sarcasm and "
          "multimodal sentiment {cite:zhang2021cfn} {cite:li2021fusion} {cite:liu2021smile}, and a hybrid "
          "quantum-classical network handled multimodal sarcasm, emotion and sentiment {cite:phukan2024} "
          "(IEEE TCSS)."),
    ("p", "Within the surveyed venues, two works apply QML to abusive language. Orts et al. {cite:orts2026} (Expert Systems with "
          "Applications, 2026, SCIE Q1) placed a five-qubit VQC on a BiGRU-attention encoder for Spanish hate "
          "speech and reached 77.90 macro-F1 on HaterNet, above the Spanish BERT model BETO (77.23). The QBERTox "
          "model {cite:qbertox2025} concatenated BERT features with a VQC over toxicity scores for Hinglish "
          "cyberbullying and showed LIME and SHAP examples. Explainability research for quantum models has so far "
          "explained circuit gates {cite:heese2025} or image features {cite:qrlaxai2025}, not words."),
    ("table", "Table 2.5: Quantum and quantum-inspired models for text",
     ["Ref.", "Venue (index)", "Method", "Task / data", "Main result", "Limitation"],
     [["Orts et al. [orts2026]", "ESWA 2026 (SCIE Q1)", "BiGRU + 5-qubit VQC", "Spanish hate speech",
       "HaterNet F1 77.90 vs BETO 77.23", "No XAI, no bias test"],
      ["QBERTox [qbertox2025]", "J. Data Anal. & AI Appl. 2025", "BERT ‖ VQC over toxicity scores",
       "Hinglish cyberbullying", "F1 0.85 vs BERT 0.827", "Qualitative XAI only"],
      ["Phukan et al. [phukan2024]", "IEEE TCSS 2024 (SCIE)", "Hybrid VQC, multitask", "Sarcasm, emotion",
       "Gains on sarcasm", "No XAI"],
      ["Ruskanda et al. [ruskanda2023]", "IEEE Access 2023 (SCIE)", "lambeq + QSVM", "Sentiment (280 sent.)",
       "93.3% vs SVM 80%", "Toy scale"],
      ["Li et al. [li2024qsann]", "Sci. China Inf. Sci. 2024 (SCIE)", "Quantum self-attention", "Yelp, IMDb, Amazon",
       "≈ classical with 49 params", "Small data"],
      ["Lorenz et al. [lorenz2023]", "JAIR 2023 (SCIE)", "DisCoCat on IBM hardware", "MC, RP",
       "F1 0.85 / 0.75", "Small sentences"],
      ["Chen et al. [chen2022]", "ICASSP 2022 (B)", "Quantum LSTM", "Sequences", "Faster convergence",
       "No text task"],
      ["Di Sipio et al. [disipio2022]", "ICASSP 2022 (B)", "QLSTM, quantum transformer", "POS, IMDB",
       "Matches LSTM, 199 vs 477 params", "Toy experiments"],
      ["Zhang et al. [zhang2021cfn]", "IEEE T-FS 2021 (SCIE)", "Complex-valued fuzzy network",
       "Sarcasm (MUStARD)", "Beats baselines", "Quantum-inspired"],
      ["Heese et al. [heese2025]", "Quantum Mach. Intell. 2025", "Shapley values over gates", "Toy QML",
       "Gate attributions", "Not NLP"]],
     [1.8, 1.7, 1.7, 1.4, 1.6, 1.4]),

    ("h2", "2.8 Cyberbullying and Cyber-Aggression"),
    ("p", "Cyberbullying and cyber-aggression detection share the methods of hate speech detection but target "
          "repeated or aggressive attacks on individuals. The TRAC shared tasks {cite:kumar2020trac} released "
          "aggression data in Hindi, Bengali and English. Kumari et al. proposed a bilingual cyber-aggression "
          "detector based on an LSTM autoencoder {cite:kumari2021} and a unified multimodal approach for "
          "cyberbullying in smart cities {cite:kumari2020} (both in Soft Computing, SCIE). Maity et al. built "
          "multitask models for code-mixed memes {cite:maity2022} (SIGIR 2022), emoji- and sentiment-aware "
          "Hinglish detection {cite:maity2023} (IEEE TCSS), and the explainable BullyExplain dataset and mExCB "
          "model {cite:maity2024} (ICDAR 2023), followed by the generative GenEx framework {cite:maity2023genex} "
          "(EMNLP 2023). BullyExplain is the only cyberbullying dataset with word-level rationales."),
    ("table", "Table 2.6: Cyberbullying and cyber-aggression studies",
     ["Ref.", "Venue (index)", "Language / modality", "Method", "Explainable?"],
     [["Kumar et al. [kumar2020trac]", "TRAC-2 @ LREC 2020", "Hindi, Bengali, English", "Shared task", "No"],
      ["Kumari et al. [kumari2021]", "Soft Computing 2021 (SCIE)", "Hindi-English", "LSTM autoencoder", "No"],
      ["Kumari et al. [kumari2020]", "Soft Computing 2020 (SCIE)", "Image + text", "Unified CNN", "No"],
      ["Maity et al. [maity2022]", "SIGIR 2022 (A*)", "Code-mixed memes", "Multitask multimodal", "No"],
      ["Maity et al. [maity2023]", "IEEE TCSS 2023 (SCIE)", "Hinglish", "Emoji/sentiment multitask", "No"],
      ["Maity et al. [maity2024]", "ICDAR 2023 (Springer LNCS)", "Hinglish", "mExCB, rationale attention", "Yes"],
      ["Maity et al. [maity2023genex]", "EMNLP 2023 (A*)", "Hinglish", "Generative rationales", "Yes"],
      ["Samee et al. [samee2023]", "IEEE Access 2023 (SCIE)", "English", "Federated + emotion", "No"]],
     [2.0, 1.9, 1.5, 1.9, 1.0]),

    ("h2", "2.9 Comparative Analysis of Existing Surveys"),
    ("p", "To establish whether a comparative study across all these directions already exists, eight surveys "
          "published between 2021 and 2025 were examined against seven topics (Table 2.7). Surveys cover deep "
          "learning well, and the newest ones add LLMs and XAI, but none covers federated, continual or quantum "
          "methods, and none spans all seven topics. This chapter therefore compares these research lines "
          "side by side for hate speech and cyberbullying detection."),
    ("table", "Table 2.7: Topic coverage of existing surveys (✓ covered, ~ partly, ✗ not covered)",
     ["Survey", "Venue", "DL", "LLM", "XAI", "FL", "CL", "Quantum", "Cyber-bullying"],
     [["Mullah & Zainon [mullah2021]", "IEEE Access 2021", "✓", "✗", "✗", "✗", "✗", "✗", "✗"],
      ["Jahan & Oussalah [jahan2023]", "Neurocomputing 2023", "✓", "~", "~", "✗", "✗", "✗", "~"],
      ["Garg et al. [garg2023]", "ACM Comput. Surv. 2023", "✓", "~", "~", "✗", "✗", "✗", "✗"],
      ["Hasan et al. [hasan2023]", "Future Internet 2023", "✓", "✗", "✗", "✗", "✗", "✗", "✓"],
      ["Gongane et al. [gongane2024]", "J. Comput. Soc. Sci. 2024", "✓", "~", "✓", "✗", "✗", "✗", "✗"],
      ["Hee et al. [hee2024]", "Findings EMNLP 2024", "✓", "✓", "✓", "✗", "✗", "✗", "~"],
      ["Albladi et al. [albladi2025]", "IEEE Access 2025", "✓", "✓", "~", "✗", "✗", "✗", "✗"],
      ["This report", "—", "✓", "✓", "✓", "✓", "✓", "✓", "✓"]],
     [2.2, 1.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.8, 0.9]),

    ("h2", "2.10 Comparative Summary of Approaches"),
    ("p", "Table 2.8 compares the research lines on the criteria that matter for deployment. The comparison "
          "explains the design choice of QR-BERT: rationale supervision provides plausible explanations at no "
          "extra inference cost; a quantum head provides an extremely compact, hardware-ready classifier; and "
          "the evaluation protocol borrows HateCheck and ERASER so that explainability and fairness are measured "
          "rather than assumed."),
    ("table", "Table 2.8: Comparison of research lines",
     ["Approach", "Typical accuracy level", "Explainability", "Identity-bias tested", "Compute need",
      "Taken up here"],
     [["Fine-tuned BERT", "High", "Post-hoc only", "Rarely", "1 GPU", "Baseline"],
      ["Rationale supervision", "High", "By design", "Rarely", "1 GPU", "Stage 1 encoder"],
      ["LLM prompting", "Medium–high", "Free text", "Partly (HateCheck)", "Large GPU / API", "Surveyed"],
      ["Federated learning", "High", "Not studied", "No", "Many clients", "Surveyed"],
      ["Continual learning", "High", "Not studied", "No", "Sequential runs", "Surveyed"],
      ["Quantum / hybrid", "Competitive", "Not measured", "No", "CPU simulator", "Stage 2 head"],
      ["Cyberbullying models", "High", "Attention / generative", "No", "1 GPU", "Surveyed"]],
     [1.8, 1.4, 1.4, 1.4, 1.3, 1.3]),

    ("h2", "2.11 Research Gaps"),
    ("numbered", [
        "No quantum or hybrid quantum-classical model has been trained or evaluated on HateXplain, and none uses "
        "human rationale supervision.",
        "No quantum hate speech model has been tested on HateCheck or audited for identity-term false alarms.",
        "No study compares attention, Integrated Gradients, LIME and SHAP on a hybrid quantum-classical text "
        "classifier with plausibility and faithfulness metrics; quantum XAI so far explains gates or images.",
        "Quantum hate speech results have not been examined under finite measurement shots or hardware noise, "
        "which decides whether they can run on near-term devices.",
        "No survey compares quantum, LLM-prompting, federated, continual, XAI and cyberbullying research "
        "together.",
    ]),
    ("p", "This project addresses gaps 1–5 directly: gap 5 through this chapter, and gaps 1–4 through QR-BERT "
          "and its evaluation protocol (Chapters 3 and 4)."),

    ("h2", "2.12 Datasets"),
    ("p", "Table 2.9 lists the datasets considered. HateXplain is used for training because it is the largest "
          "English dataset with word-level human rationales, which the rationale loss requires. HateCheck is used "
          "only for testing. The Indian-language datasets are planned for the multilingual extension."),
    ("table", "Table 2.9: Datasets surveyed",
     ["Dataset", "Language", "Size", "Labels", "Rationales", "Role here"],
     [["HateXplain [mathew2021]", "English", "20,148", "Hate / offensive / normal", "Yes", "Train, validate, test"],
      ["HateCheck [rottger2021]", "English", "3,728", "Hateful / not", "No", "Stress test"],
      ["Multilingual HateCheck [rottger2022]", "10 incl. Hindi", "≈3,570 per language", "Hateful / not", "No",
       "Future"],
      ["BullyExplain [maity2024]", "Hinglish", "6,084", "Bully / non-bully + target", "Yes", "Future"],
      ["DynaHate [vidgen2021]", "English", "≈41,000", "Hate / not", "No", "Surveyed"],
      ["Implicit Hate [elsherief2021]", "English", "22,056", "Implicit categories", "No", "Surveyed"],
      ["ToxiGen [hartvigsen2022]", "English", "≈274,000", "Toxicity 1–5", "No", "Surveyed"],
      ["Social Bias Frames [sap2020]", "English", "≈150,000 annot.", "Offensive score", "No", "Surveyed"],
      ["TRAC-2 [kumar2020trac]", "Hindi, Bengali, English", "≈5,000 per language", "Aggression", "No",
       "Future"]],
     [2.2, 1.3, 1.3, 1.7, 0.9, 1.3]),
]

# ------------------------------------------------------------------------------------------- chapter 3
CH3 = [
    ("h1", "CHAPTER 3", "DESIGN AND METHODOLOGY"),
    ("h2", "3.1 Objective"),
    ("p", "The objective of the design is a hate speech detector that (i) is explainable by design through "
          "rationale-guided attention, (ii) uses a variational quantum circuit as its decision layer, and (iii) is "
          "evaluated under one protocol for accuracy, explanation quality, identity bias and robustness to quantum "
          "noise. Figure 3.1 shows the overall architecture of the proposed QR-BERT model."),
    ("fig", "results/quantum/figs/q_architecture.png", "Figure 3.1: Architecture of QR-BERT, the proposed "
                                                       "rationale-guided hybrid quantum-classical transformer", 6.3),
    ("h2", "3.2 Overall Methodology"),
    ("p", "The work proceeds in five stages:"),
    ("numbered", [
        "Data preparation: HateXplain posts, labels and rationales are loaded with the official split; HateCheck "
        "is loaded for testing.",
        "Classical baselines: TF-IDF with logistic regression, a BiLSTM and fine-tuned BERT are trained.",
        "Stage 1, encoder: BERT is fine-tuned with rationale-guided attention (and, in a variant, identity "
        "masking).",
        "Stage 2, hybrid head: the encoder is frozen; a projection and an eight-qubit variational quantum circuit "
        "are trained on its sentence representations, alongside a parameter-matched classical head and a linear "
        "head.",
        "Evaluation: classification metrics, four XAI methods with ERASER metrics, HateCheck functional tests, "
        "and finite-shot and noisy simulation of the quantum head.",
    ]),
    ("h2", "3.3 Dataset and Pre-processing"),
    ("p", "HateXplain {cite:mathew2021} contains 20,148 posts. Each was labelled by three annotators; the final "
          "label is the majority vote and posts without a majority are discarded, as in the original work. The "
          "official split gives 15,383 training, 1,922 validation and 1,924 test posts. For a toxic post with "
          "words w₁, …, wₙ, the rationale value rᵢ is the fraction of annotators who highlighted wᵢ. Posts are "
          "used in their provided tokenised form and passed to the BERT WordPiece tokenizer with a maximum length "
          "of 96 tokens. HateCheck {cite:rottger2021} provides 3,728 short test sentences in 29 functional "
          "categories; the 315 sentences of the \"neutral identity\" and \"positive identity\" categories are "
          "harmless sentences that mention a group and are used to measure identity false alarms."),
    ("h2", "3.4 Classical Baselines"),
    ("bullets", [
        "TF-IDF + logistic regression: word unigrams and bigrams with sublinear term frequency, balanced class "
        "weights.",
        "BiLSTM: 200-dimensional embeddings trained from scratch, one bidirectional LSTM layer with 128 units per "
        "direction, max-pooling and a linear output layer.",
        "BERT: bert-base-uncased {cite:devlin2019} with a three-way linear head, fine-tuned with cross-entropy.",
    ]),
    ("h2", "3.5 Stage 1: Rationale-Guided BERT Encoder"),
    ("p", "Let aⱼ be the attention from the [CLS] token to word-piece j in the last encoder layer, averaged over "
          "the 12 heads, so that Σⱼ aⱼ = 1. The word-level rationale is copied to each word-piece of the word and "
          "normalised into a target distribution:"),
    ("eq", "r̂ⱼ = r_ω(j) / Σₖ r_ω(k)", "(3.1)"),
    ("p", "where ω(j) is the word that word-piece j belongs to. The attention loss is the cross-entropy between "
          "the human target and the model's attention, and the training objective adds it to the classification "
          "loss with weight λ:"),
    ("eq", "L_att = − Σⱼ r̂ⱼ · log aⱼ", "(3.2)"),
    ("eq", "L = L_CE + λ · L_att", "(3.3)"),
    ("p", "L_att is applied to toxic posts, which carry rationales. Three values λ ∈ {1, 10, 100} were studied, and "
          "λ = 1 was selected on validation data by a rule fixed in advance: among settings within one macro-F1 "
          "point of the best, choose the one with the fewest validation identity false alarms. In the "
          "identity-masking variant, each occurrence of one of 48 neutral group names is replaced by [MASK] with "
          "probability 0.5 during training; slurs are not masked."),
    ("p", "The encoder is trained for 4 epochs with AdamW, learning rate 2×10⁻⁵, batch size 32, linear warm-up "
          "over 10% of the steps and mixed precision; the checkpoint with the best validation macro-F1 is kept. "
          "The encoder's 768-dimensional pooled [CLS] vector h = tanh(W_p · h_[CLS] + b_p) is the input to "
          "Stage 2."),
    ("h2", "3.6 Stage 2: Variational Quantum Circuit Head"),
    ("h3", "3.6.1 Classical-to-quantum projection"),
    ("p", "The 768-dimensional vector h is compressed to n_q = 8 values, standardised with batch "
          "normalisation (BN, mean and variance only, no trainable parameters) and squashed into rotation angles:"),
    ("eq", "θ = (π/2) · tanh(BN(W h + b)),   W ∈ ℝ^(8×768)", "(3.4)"),
    ("p", "The standardisation keeps the angles in the range where the qubit state still depends on them. "
          "Without it, most projected values are large, tanh saturates, and almost every angle is pushed to the "
          "same extreme value, so the circuit receives little information about the post."),
    ("h3", "3.6.2 Angle embedding"),
    ("p", "Each angle is loaded into one qubit by a Y-rotation applied to the |0⟩ state, giving the product state"),
    ("eq", "|ψ(θ)⟩ = ⊗ₖ R_Y(θₖ)|0⟩ = ⊗ₖ ( cos(θₖ/2)|0⟩ + sin(θₖ/2)|1⟩ )", "(3.5)"),
    ("p", "which lives in a 2⁸ = 256-dimensional Hilbert space although only eight numbers describe it."),
    ("h3", "3.6.3 Strongly entangling layers"),
    ("p", "The variational part consists of L = 3 strongly entangling layers {cite:schuld2020}. Layer ℓ applies "
          "a general single-qubit rotation to every qubit, followed by a ring of CNOT gates whose range r_ℓ "
          "changes from layer to layer so that every qubit becomes correlated with every other (Figure 3.2):"),
    ("eq", "U_ℓ(φ) = Π_k CNOT(k, (k + r_ℓ) mod 8) · ⊗ₖ R(φ_ℓk¹, φ_ℓk², φ_ℓk³)", "(3.6)"),
    ("eq", "R(α, β, γ) = R_Z(γ) R_Y(β) R_Z(α)", "(3.7)"),
    ("p", "The circuit therefore has L × n_q × 3 = 3 × 8 × 3 = 72 trainable angles."),
    ("fig", "results/quantum/figs/q_circuit.png", "Figure 3.2: The eight-qubit variational circuit: angle "
                                                  "embedding (R_Y) followed by three strongly entangling layers "
                                                  "and Pauli-Z measurement", 6.3),
    ("h3", "3.6.4 Measurement and read-out"),
    ("p", "Every qubit is measured in the Pauli-Z basis. The expectation values form an eight-dimensional "
          "quantum feature vector, which a linear layer maps to the three class logits:"),
    ("eq", "zₖ = ⟨ψ(θ)| U(φ)† Zₖ U(φ) |ψ(θ)⟩ ∈ [−1, 1],   k = 1, …, 8", "(3.8)"),
    ("eq", "p(y | x) = softmax(V z + c),   V ∈ ℝ^(3×8)", "(3.9)"),
    ("h3", "3.6.5 Training"),
    ("p", "The head is trained with cross-entropy for 15 epochs with Adam (learning rate 0.01, batch size 64) on "
          "the frozen Stage 1 features, keeping the epoch with the best validation macro-F1. On the simulator, "
          "gradients of the circuit parameters are obtained by automatic differentiation through the state "
          "vector. On quantum hardware the same gradients are obtained exactly with the parameter-shift rule "
          "{cite:schuld2019}:"),
    ("eq", "∂⟨Z⟩/∂φ = ½ [ ⟨Z⟩(φ + π/2) − ⟨Z⟩(φ − π/2) ]", "(3.10)"),
    ("h2", "3.7 Parameter-Matched Classical Head"),
    ("p", "A quantum model must be compared fairly. Following the ablation design of Orts et al. "
          "{cite:orts2026}, the classical control keeps the same projection and read-out and replaces the circuit "
          "with a classical layer z = tanh(A θ + d), A ∈ ℝ^(8×8), which has 8 × 8 + 8 = 72 parameters, exactly "
          "the 72 circuit angles. Both heads therefore have 6,251 trainable parameters. The standard BERT linear "
          "head (768 → 3, 2,307 parameters) is the third head. Each head is trained on the features of two "
          "encoders (plain BERT and rationale-guided BERT) with three seeds, giving 18 runs."),
    ("table", "Table 3.1: Heads compared on the same frozen features",
     ["Head", "Structure", "Core parameters", "Total trainable parameters"],
     [["Linear (standard BERT head)", "768 → 3", "—", "2,307"],
      ["Classical, parameter-matched", "768 → 8, BN, (π/2)·tanh, 8 → 8 tanh, 8 → 3", "72", "6,251"],
      ["Quantum (QR-BERT)", "768 → 8, BN, (π/2)·tanh, 8-qubit VQC (3 layers), 8 → 3", "72", "6,251"]],
     [2.2, 3.0, 1.2, 1.6]),
    ("h2", "3.8 Explainability Methods"),
    ("p", "Every explainer assigns each word an importance score for the flagged score f(x) = 1 − P(normal | x) of "
          "the complete hybrid model, from the input words through BERT and the quantum circuit to the output."),
    ("bullets", [
        "Attention: last-layer [CLS] attention averaged over heads, summed over the word-pieces of a word.",
        "Integrated Gradients {cite:sundararajan2017}: IGᵢ(x) = (xᵢ − x′ᵢ) · ∫₀¹ ∂f(x′ + α(x − x′))/∂xᵢ dα, "
        "computed on the word embeddings with a [PAD] baseline and 50 steps with Captum {cite:kokhlikyan2020}; "
        "the gradient flows through the quantum circuit by automatic differentiation.",
        "LIME {cite:ribeiro2016}: 300 copies of the post with random words deleted; a weighted linear model on "
        "word presence gives the scores.",
        "Kernel SHAP {cite:lundberg2017}: Shapley values over word presence, φᵢ = Σ_S |S|!(n−|S|−1)!/n! · "
        "[f(S ∪ {i}) − f(S)], estimated with up to 300 samples.",
    ]),
    ("p", "Following ERASER {cite:deyoung2020}, plausibility is measured by AUPRC and token-F1 against the words "
          "highlighted by at least half of the annotators, and faithfulness by comprehensiveness and sufficiency, "
          "averaged over the top k ∈ {1, 5, 10, 20, 50}% of words R_k:"),
    ("eq", "Comprehensiveness = f(x) − f(x \\ R_k)   (higher is better)", "(3.11)"),
    ("eq", "Sufficiency = f(x) − f(R_k)   (lower is better)", "(3.12)"),
    ("h2", "3.9 HateCheck Functional Evaluation"),
    ("p", "A HateCheck sentence counts as flagged when the model predicts offensive or hate speech. Reported are "
          "the overall accuracy, the recall on hateful sentences, and the identity false-alarm rate: the share of "
          "the 315 harmless identity sentences that are flagged."),
    ("h2", "3.10 NISQ Robustness of the Quantum Head"),
    ("p", "On real hardware, an expectation value is estimated from a finite number of measurement shots S, and "
          "every gate is affected by noise. Both effects are simulated at test time without retraining. Shot "
          "noise replaces zₖ by the average of S samples of ±1. Gate noise is modelled by a depolarizing channel "
          "applied to every qubit after each entangling layer:"),
    ("eq", "ε(ρ) = (1 − p) ρ + (p/3) (XρX + YρY + ZρZ)", "(3.13)"),
    ("p", "with p ∈ {0.001, 0.01, 0.05}, using the density-matrix simulator of PennyLane. An ablation over "
          "n_q ∈ {2, 4, 6, 8, 10} qubits and L ∈ {1, 2, 3, 4} layers completes the study."),
    ("h2", "3.11 Implementation"),
    ("p", "The system is implemented in Python with PyTorch, Hugging Face Transformers, PennyLane "
          "{cite:bergholm2018}, Captum, SHAP, LIME and scikit-learn. The BERT encoders were trained on one NVIDIA "
          "L40S GPU; all quantum training, noise simulation and XAI analysis run on a laptop CPU. Algorithm 3.1 "
          "summarises the training of QR-BERT."),
    ("algo", "Algorithm 3.1: Training QR-BERT", [
        "Input: HateXplain train/validation sets with labels y and rationales r; λ = 1; n_q = 8; L = 3",
        "1. Fine-tune BERT for 4 epochs with L = L_CE + λ·L_att (Eq. 3.3); keep the best validation checkpoint.",
        "2. Freeze BERT; compute the pooled vector h for every post.",
        "3. Initialise W, b (Eq. 3.4), circuit angles φ ~ N(0, 0.1²) and read-out V, c (Eq. 3.9).",
        "4. For epoch = 1 … 15: for each mini-batch of 64 posts:",
        "      θ ← (π/2)·tanh(BN(W h + b));  z ← ⟨Z⟩ of U(φ)|ψ(θ)⟩;  p ← softmax(V z + c)",
        "      update W, b, φ, V, c with Adam on the cross-entropy loss",
        "   evaluate validation macro-F1; keep the best parameters.",
        "Output: QR-BERT = BERT encoder + quantum head",
    ]),
]

# ------------------------------------------------------------------------------------------- references
REFS = {
    "mathew2021": "B. Mathew, P. Saha, S. M. Yimam, C. Biemann, P. Goyal and A. Mukherjee, “HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection”, Proceedings of the AAAI Conference on Artificial Intelligence, vol. 35, no. 17, pp. 14867–14875, 2021",
    "devlin2019": "J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding”, Proceedings of NAACL-HLT, Minneapolis, USA, pp. 4171–4186, 2019",
    "rottger2021": "P. Röttger, B. Vidgen, D. Nguyen, Z. Waseem, H. Margetts and J. Pierrehumbert, “HateCheck: Functional Tests for Hate Speech Detection Models”, Proceedings of ACL-IJCNLP, pp. 41–58, 2021",
    "schmidt2017": "A. Schmidt and M. Wiegand, “A Survey on Hate Speech Detection using Natural Language Processing”, Proceedings of the Fifth International Workshop on Natural Language Processing for Social Media, Valencia, Spain, pp. 1–10, 2017",
    "fortuna2018": "P. Fortuna and S. Nunes, “A Survey on Automatic Detection of Hate Speech in Text”, ACM Computing Surveys, vol. 51, no. 4, article 85, 2018",
    "davidson2017": "T. Davidson, D. Warmsley, M. Macy and I. Weber, “Automated Hate Speech Detection and the Problem of Offensive Language”, Proceedings of the International AAAI Conference on Web and Social Media (ICWSM), pp. 512–515, 2017",
    "waseem2016": "Z. Waseem and D. Hovy, “Hateful Symbols or Hateful People? Predictive Features for Hate Speech Detection on Twitter”, Proceedings of the NAACL Student Research Workshop, San Diego, USA, pp. 88–93, 2016",
    "dixon2018": "L. Dixon, J. Li, J. Sorensen, N. Thain and L. Vasserman, “Measuring and Mitigating Unintended Bias in Text Classification”, Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society, pp. 67–73, 2018",
    "kennedy2020": "B. Kennedy, X. Jin, A. M. Davani, M. Dehghani and X. Ren, “Contextualizing Hate Speech Classifiers with Post-hoc Explanation”, Proceedings of ACL, pp. 5435–5442, 2020",
    "sap2019": "M. Sap, D. Card, S. Gabriel, Y. Choi and N. A. Smith, “The Risk of Racial Bias in Hate Speech Detection”, Proceedings of ACL, Florence, Italy, pp. 1668–1678, 2019",
    "roy2023": "S. Roy, A. Harshavardhan, A. Mukherjee and P. Saha, “Probing LLMs for Hate Speech Detection: Strengths and Vulnerabilities”, Findings of the Association for Computational Linguistics: EMNLP 2023, pp. 6116–6128, 2023",
    "yang2023": "Y. Yang, J. Kim, Y. Kim, N. Ho, J. Thorne and S.-Y. Yun, “HARE: Explainable Hate Speech Detection with Step-by-Step Reasoning”, Findings of the Association for Computational Linguistics: EMNLP 2023, pp. 5490–5505, 2023",
    "gala2023": "J. Gala, D. Gandhi, J. Mehta and Z. Talat, “A Federated Approach for Hate Speech Detection”, Proceedings of EACL, Dubrovnik, Croatia, pp. 3248–3259, 2023",
    "qian2021": "J. Qian, H. Wang, M. ElSherief and X. Yan, “Lifelong Learning of Hate Speech Classification on Social Media”, Proceedings of NAACL-HLT, pp. 2304–2314, 2021",
    "orts2026": "F. Orts, L. M. Donaire, G. Ortega and E. M. Garzón, “A Quantum-Classical Hybrid Neural Network for Hate Speech Detection in Spanish”, Expert Systems with Applications, vol. 305, article 130859, 2026",
    "schuld2020": "M. Schuld, A. Bocharov, K. M. Svore and N. Wiebe, “Circuit-centric Quantum Classifiers”, Physical Review A, vol. 101, no. 3, article 032308, 2020",
    "cerezo2021": "M. Cerezo et al., “Variational Quantum Algorithms”, Nature Reviews Physics, vol. 3, pp. 625–644, 2021",
    "preskill2018": "J. Preskill, “Quantum Computing in the NISQ Era and Beyond”, Quantum, vol. 2, article 79, 2018",
    "mari2020": "A. Mari, T. R. Bromley, J. Izaac, M. Schuld and N. Killoran, “Transfer Learning in Hybrid Classical-Quantum Neural Networks”, Quantum, vol. 4, article 340, 2020",
    "qbertox2025": "A. Singh, A. Yadav and V. Singh, “QBERTox: A Quantum-Enhanced Explainable Model for Cyberbullying Detection in a Code-Mixed Language”, Journal of Data Analytics and Artificial Intelligence Applications, vol. 1, no. 2, pp. 220–238, 2025",
    "kim2022": "J. Kim, B. Lee and K.-A. Sohn, “Why Is It Hate Speech? Masked Rationale Prediction for Explainable Hate Speech Detection”, Proceedings of COLING, Gyeongju, Korea, pp. 6644–6655, 2022",
    "eilertsen2026": "B. Eilertsen et al., “Aligning Attention with Human Rationales for Self-Explaining Hate Speech Detection”, Proceedings of the AAAI Conference on Artificial Intelligence, vol. 40, no. 44, pp. 37369–37378, 2026",
    "caselli2021": "T. Caselli, V. Basile, J. Mitrović and M. Granitzer, “HateBERT: Retraining BERT for Abusive Language Detection in English”, Proceedings of the 5th Workshop on Online Abuse and Harms (WOAH), pp. 17–25, 2021",
    "deyoung2020": "J. DeYoung, S. Jain, N. F. Rajani, E. Lehman, C. Xiong, R. Socher and B. C. Wallace, “ERASER: A Benchmark to Evaluate Rationalized NLP Models”, Proceedings of ACL, pp. 4443–4458, 2020",
    "attanasio2022": "G. Attanasio, D. Nozza, D. Hovy and E. Baralis, “Entropy-based Attention Regularization Frees Unintended Bias Mitigation from Lists”, Findings of the Association for Computational Linguistics: ACL 2022, pp. 1105–1119, 2022",
    "ramponi2022": "A. Ramponi and S. Tonelli, “Features or Spurious Artifacts? Data-centric Baselines for Fair and Robust Hate Speech Detection”, Proceedings of NAACL-HLT, Seattle, USA, pp. 3027–3040, 2022",
    "garg2023": "T. Garg, S. Masud, T. Suresh and T. Chakraborty, “Handling Bias in Toxic Speech Detection: A Survey”, ACM Computing Surveys, vol. 55, no. 13s, pp. 1–32, 2023",
    "jain2019": "S. Jain and B. C. Wallace, “Attention is not Explanation”, Proceedings of NAACL-HLT, Minneapolis, USA, pp. 3543–3556, 2019",
    "wiegreffe2019": "S. Wiegreffe and Y. Pinter, “Attention is not not Explanation”, Proceedings of EMNLP-IJCNLP, Hong Kong, pp. 11–20, 2019",
    "ribeiro2016": "M. T. Ribeiro, S. Singh and C. Guestrin, “‘Why Should I Trust You?’: Explaining the Predictions of Any Classifier”, Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, San Francisco, USA, pp. 1135–1144, 2016",
    "lundberg2017": "S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions”, Advances in Neural Information Processing Systems (NeurIPS), vol. 30, pp. 4765–4774, 2017",
    "sundararajan2017": "M. Sundararajan, A. Taly and Q. Yan, “Axiomatic Attribution for Deep Networks”, Proceedings of the International Conference on Machine Learning (ICML), Sydney, Australia, pp. 3319–3328, 2017",
    "ferret2023": "G. Attanasio, E. Pastor, C. Di Bonaventura and D. Nozza, “ferret: a Framework for Benchmarking Explainers on Transformers”, Proceedings of EACL: System Demonstrations, Dubrovnik, Croatia, pp. 256–266, 2023",
    "balkir2022": "E. Balkir, I. Nejadgholi, K. Fraser and S. Kiritchenko, “Necessity and Sufficiency for Explaining Text Classifiers: A Case Study in Hate Speech Detection”, Proceedings of NAACL-HLT, Seattle, USA, pp. 2672–2686, 2022",
    "nghiem2024": "H. Nghiem and H. Daumé III, “HateCOT: An Explanation-Enhanced Dataset for Generalizable Offensive Speech Detection via Large Language Models”, Findings of the Association for Computational Linguistics: EMNLP 2024, pp. 5938–5956, 2024",
    "wang2023": "H. Wang, M. S. Hee, M. R. Awal, K. T. W. Choo and R. K.-W. Lee, “Evaluating GPT-3 Generated Explanations for Hateful Content Moderation”, Proceedings of the International Joint Conference on Artificial Intelligence (IJCAI), Macao, pp. 6255–6263, 2023",
    "shaikh2023": "O. Shaikh, H. Zhang, W. Held, M. Bernstein and D. Yang, “On Second Thought, Let’s Not Think Step by Step! Bias and Toxicity in Zero-Shot Reasoning”, Proceedings of ACL, Toronto, Canada, pp. 4454–4470, 2023",
    "zhang2024": "J. Zhang, Q. Wu, Y. Xu, C. Cao, Z. Du and K. Psounis, “Efficient Toxic Content Detection by Bootstrapping and Distilling Large Language Models”, Proceedings of the AAAI Conference on Artificial Intelligence, vol. 38, no. 19, pp. 21779–21787, 2024",
    "vishwamitra2024": "N. Vishwamitra, K. Guo, F. T. Romit, I. Ondracek, L. Cheng, Z. Zhao and H. Hu, “Moderating New Waves of Online Hate with Chain-of-Thought Reasoning in Large Language Models”, Proceedings of the IEEE Symposium on Security and Privacy (S&P), San Francisco, USA, pp. 788–806, 2024",
    "zampieri2023": "M. Zampieri, S. Rosenthal, P. Nakov, A. Dmonte and T. Ranasinghe, “OffensEval 2023: Offensive Language Identification in the Age of Large Language Models”, Natural Language Engineering, vol. 29, no. 6, pp. 1416–1435, 2023",
    "li2024hot": "L. Li, L. Fan, S. Atreja and L. Hemphill, “‘HOT’ ChatGPT: The Promise of ChatGPT in Detecting and Discriminating Hateful, Offensive, and Toxic Comments on Social Media”, ACM Transactions on the Web, vol. 18, no. 2, pp. 1–36, 2024",
    "cirillo2025": "S. Cirillo, D. Desiato, G. Polese et al., “Exploring the Ability of Emerging Large Language Models to Detect Cyberbullying in Social Posts through New Prompt-based Classification Approaches”, Information Processing & Management, vol. 62, no. 3, article 104043, 2025",
    "pan2024": "R. Pan, J. A. García-Díaz and R. Valencia-García, “Comparing Fine-Tuning, Zero and Few-Shot Strategies with Large Language Models in Hate Speech Detection in English”, Computer Modeling in Engineering & Sciences, vol. 140, no. 3, pp. 2849–2868, 2024",
    "das2024": "M. Das, S. K. Pandey and A. Mukherjee, “Evaluating ChatGPT against Functionality Tests for Hate Speech Detection”, Proceedings of LREC-COLING, Torino, Italy, pp. 6370–6380, 2024",
    "huang2023": "F. Huang, H. Kwak and J. An, “Is ChatGPT Better than Human Annotators? Potential and Limitations of ChatGPT in Explaining Implicit Hate Speech”, Companion Proceedings of the ACM Web Conference (WWW), Austin, USA, pp. 294–297, 2023",
    "kumar2024": "D. Kumar, Y. A. AbuHashem and Z. Durumeric, “Watch Your Language: Investigating Content Moderation with Large Language Models”, Proceedings of the International AAAI Conference on Web and Social Media (ICWSM), vol. 18, pp. 865–878, 2024",
    "dibonaventura2025": "C. Di Bonaventura, L. Siciliani, P. Basile, A. Meroño-Peñuela and B. McGillivray, “From Detection to Explanation: Effective Learning Strategies for LLMs in Online Abusive Language Research”, Proceedings of COLING, Abu Dhabi, UAE, pp. 2067–2084, 2025",
    "singh2024": "A. Singh and R. Thakur, “Generalizable Multilingual Hate Speech Detection on Low Resource Indian Languages using Fair Selection in Federated Learning”, Proceedings of NAACL-HLT, Mexico City, Mexico, pp. 7211–7221, 2024",
    "samee2023": "N. A. Samee, U. Khan, S. Khan et al., “Safeguarding Online Spaces: A Powerful Fusion of Federated Learning, Word Embeddings, and Emotional Features for Cyberbullying Detection”, IEEE Access, vol. 11, pp. 124524–124541, 2023",
    "leonidou2023": "P. Leonidou, N. Kourtellis, N. Salamanos and M. Sirivianos, “Privacy-Preserving Online Content Moderation: A Federated Learning Use Case”, Companion Proceedings of the ACM Web Conference (WWW), Austin, USA, pp. 280–289, 2023",
    "omrani2024": "A. Omrani, A. Salkhordeh Ziabari, P. Golazizian, J. Sorensen and M. Dehghani, “Towards a Unified Framework for Adaptable Problematic Content Detection via Continual Learning”, Proceedings of the 8th Workshop on Online Abuse and Harms (WOAH), Mexico City, Mexico, pp. 68–109, 2024",
    "hatevolution2025": "C. Di Bonaventura, B. McGillivray, Y. He and A. Meroño-Peñuela, “Hatevolution: What Static Benchmarks Don’t Tell Us”, Findings of the Association for Computational Linguistics: ACL 2025, pp. 17695–17707, 2025",
    "contiguard2026": "H. Kang, X. Miao, J. Chen et al., “ContiGuard: A Framework for Continual Toxicity Detection Against Evolving Evasive Perturbations”, Proceedings of the ACM Web Conference (WWW), pp. 4769–4780, 2026",
    "benedetti2019": "M. Benedetti, E. Lloyd, S. Sack and M. Fiorentini, “Parameterized Quantum Circuits as Machine Learning Models”, Quantum Science and Technology, vol. 4, no. 4, article 043001, 2019",
    "havlicek2019": "V. Havlíček, A. D. Córcoles, K. Temme, A. W. Harrow, A. Kandala, J. M. Chow and J. M. Gambetta, “Supervised Learning with Quantum-Enhanced Feature Spaces”, Nature, vol. 567, pp. 209–212, 2019",
    "schuld2019": "M. Schuld, V. Bergholm, C. Gogolin, J. Izaac and N. Killoran, “Evaluating Analytic Gradients on Quantum Hardware”, Physical Review A, vol. 99, no. 3, article 032331, 2019",
    "bergholm2018": "V. Bergholm et al., “PennyLane: Automatic Differentiation of Hybrid Quantum-Classical Computations”, arXiv:1811.04968, 2018",
    "lorenz2023": "R. Lorenz, A. Pearson, K. Meichanetzidis, D. Kartsaklis and B. Coecke, “QNLP in Practice: Running Compositional Models of Meaning on a Quantum Computer”, Journal of Artificial Intelligence Research, vol. 76, pp. 1305–1342, 2023",
    "ruskanda2023": "F. Z. Ruskanda, M. R. Abiwardani, R. Mulyawan, I. Syafalni and H. T. Larasati, “Quantum-Enhanced Support Vector Machine for Sentiment Classification”, IEEE Access, vol. 11, pp. 87520–87532, 2023",
    "li2024qsann": "G. Li, X. Zhao and X. Wang, “Quantum Self-Attention Neural Networks for Text Classification”, Science China Information Sciences, vol. 67, no. 4, article 142501, 2024",
    "chen2022": "S. Y.-C. Chen, S. Yoo and Y.-L. L. Fang, “Quantum Long Short-Term Memory”, Proceedings of IEEE ICASSP, Singapore, pp. 8622–8626, 2022",
    "disipio2022": "R. Di Sipio, J.-H. Huang, S. Y.-C. Chen, S. Mangini and M. Worring, “The Dawn of Quantum Natural Language Processing”, Proceedings of IEEE ICASSP, Singapore, pp. 8612–8616, 2022",
    "zhang2021cfn": "Y. Zhang, Y. Liu, Q. Li et al., “CFN: A Complex-Valued Fuzzy Network for Sarcasm Detection in Conversations”, IEEE Transactions on Fuzzy Systems, vol. 29, no. 12, pp. 3696–3710, 2021",
    "li2021fusion": "Q. Li, D. Gkoumas, C. Lioma and M. Melucci, “Quantum-Inspired Multimodal Fusion for Video Sentiment Analysis”, Information Fusion, vol. 65, pp. 58–71, 2021",
    "liu2021smile": "Y. Liu, Y. Zhang, Q. Li, B. Wang and D. Song, “What Does Your Smile Mean? Jointly Detecting Multi-Modal Sarcasm and Sentiment Using Quantum Probability”, Findings of the Association for Computational Linguistics: EMNLP 2021, pp. 871–880, 2021",
    "phukan2024": "A. Phukan, S. Pal and A. Ekbal, “Hybrid Quantum-Classical Neural Network for Multimodal Multitask Sarcasm, Emotion, and Sentiment Analysis”, IEEE Transactions on Computational Social Systems, vol. 11, no. 5, pp. 5740–5750, 2024",
    "heese2025": "R. Heese, T. Gerlach, S. Mücke, S. Müller, M. Jakobs and N. Piatkowski, “Explaining Quantum Circuits with Shapley Values: Towards Explainable Quantum Machine Learning”, Quantum Machine Intelligence, vol. 7, no. 1, article 27, 2025",
    "qrlaxai2025": "A. Kottahachchi Kankanamge Don and I. Khalil, “QRLaXAI: Quantum Representation Learning and Explainable AI”, Quantum Machine Intelligence, vol. 7, no. 1, article 24, 2025",
    "kumar2020trac": "R. Kumar, A. Kr. Ojha, S. Malmasi and M. Zampieri, “Evaluating Aggression Identification in Social Media”, Proceedings of the Second Workshop on Trolling, Aggression and Cyberbullying (TRAC-2), LREC, Marseille, France, pp. 1–5, 2020",
    "kumari2021": "K. Kumari, J. P. Singh, Y. K. Dwivedi and N. P. Rana, “Bilingual Cyber-aggression Detection on Social Media using LSTM Autoencoder”, Soft Computing, vol. 25, no. 14, pp. 8999–9012, 2021",
    "kumari2020": "K. Kumari, J. P. Singh, Y. K. Dwivedi and N. P. Rana, “Towards Cyberbullying-free Social Media in Smart Cities: A Unified Multi-modal Approach”, Soft Computing, vol. 24, no. 15, pp. 11059–11070, 2020",
    "maity2022": "K. Maity, P. Jha, S. Saha and P. Bhattacharyya, “A Multitask Framework for Sentiment, Emotion and Sarcasm aware Cyberbullying Detection from Multi-modal Code-Mixed Memes”, Proceedings of ACM SIGIR, Madrid, Spain, pp. 1739–1749, 2022",
    "maity2023": "K. Maity, S. Saha and P. Bhattacharyya, “Emoji, Sentiment and Emotion Aided Cyberbullying Detection in Hinglish”, IEEE Transactions on Computational Social Systems, vol. 10, no. 5, pp. 2411–2420, 2023",
    "maity2024": "K. Maity, P. Jha, R. Jain, S. Saha and P. Bhattacharyya, “‘Explain Thyself Bully’: Sentiment Aided Cyberbullying Detection with Explanation”, Proceedings of the International Conference on Document Analysis and Recognition (ICDAR), San José, USA, Springer LNCS, pp. 132–148, 2023",
    "maity2023genex": "K. Maity, R. Jain, P. Jha, S. Saha and P. Bhattacharyya, “GenEx: A Commonsense-aware Unified Generative Framework for Explainable Cyberbullying Detection”, Proceedings of EMNLP, Singapore, pp. 16632–16645, 2023",
    "mullah2021": "N. S. Mullah and W. M. N. W. Zainon, “Advances in Machine Learning Algorithms for Hate Speech Detection in Social Media: A Review”, IEEE Access, vol. 9, pp. 88364–88376, 2021",
    "jahan2023": "M. S. Jahan and M. Oussalah, “A Systematic Review of Hate Speech Automatic Detection using Natural Language Processing”, Neurocomputing, vol. 546, article 126232, 2023",
    "hasan2023": "M. T. Hasan, M. A. E. Hossain, M. S. H. Mukta, A. Akter, M. Ahmed and S. Islam, “A Review on Deep-Learning-Based Cyberbullying Detection”, Future Internet, vol. 15, no. 5, article 179, 2023",
    "gongane2024": "V. U. Gongane, M. V. Munot and A. D. Anuse, “A Survey of Explainable AI Techniques for Detection of Fake News and Hate Speech on Social Media Platforms”, Journal of Computational Social Science, vol. 7, no. 1, pp. 587–623, 2024",
    "hee2024": "M. S. Hee, S. Sharma, R. Cao, P. Nandi, P. Nakov, T. Chakraborty and R. K.-W. Lee, “Recent Advances in Online Hate Speech Moderation: Multimodality and the Role of Large Models”, Findings of the Association for Computational Linguistics: EMNLP 2024, pp. 4407–4419, 2024",
    "albladi2025": "A. Albladi, M. Islam, A. Das et al., “Hate Speech Detection Using Large Language Models: A Comprehensive Review”, IEEE Access, vol. 13, pp. 20871–20892, 2025",
    "rottger2022": "P. Röttger, H. Seelawi, D. Nozza, Z. Talat and B. Vidgen, “Multilingual HateCheck: Functional Tests for Multilingual Hate Speech Detection Models”, Proceedings of the Sixth Workshop on Online Abuse and Harms (WOAH), Seattle, USA, pp. 154–169, 2022",
    "vidgen2021": "B. Vidgen, T. Thrush, Z. Waseem and D. Kiela, “Learning from the Worst: Dynamically Generated Datasets to Improve Online Hate Detection”, Proceedings of ACL-IJCNLP, pp. 1667–1682, 2021",
    "elsherief2021": "M. ElSherief et al., “Latent Hatred: A Benchmark for Understanding Implicit Hate Speech”, Proceedings of EMNLP, Punta Cana, Dominican Republic, pp. 345–363, 2021",
    "hartvigsen2022": "T. Hartvigsen, S. Gabriel, H. Palangi, M. Sap, D. Ray and E. Kamar, “ToxiGen: A Large-Scale Machine-Generated Dataset for Adversarial and Implicit Hate Speech Detection”, Proceedings of ACL, Dublin, Ireland, pp. 3309–3326, 2022",
    "sap2020": "M. Sap, S. Gabriel, L. Qin, D. Jurafsky, N. A. Smith and Y. Choi, “Social Bias Frames: Reasoning about Social and Power Implications of Language”, Proceedings of ACL, pp. 5477–5490, 2020",
    "kokhlikyan2020": "N. Kokhlikyan et al., “Captum: A Unified and Generic Model Interpretability Library for PyTorch”, arXiv:2009.07896, 2020",
}
