# Rationale-Guided Attention for Explainable Hate Speech Detection

Explainable hate speech detection on HateXplain, stress-tested with HateCheck.

A three-class detector (hate / offensive / normal) compared across classic ML, classic DL and BERT, with two fixes for identity-term bias: **rationale-guided attention** (train the model to look at the words humans highlighted) and **identity masking** (hide group names during training).

## Headline results (test, mean ± sd over 3 seeds)

| Method | Macro-F1 | Identity false alarms, HateCheck % | Rationale AUPRC |
|---|---|---|---|
| TF-IDF + LR | 64.5 | 19.7 | n/a |
| BiLSTM | 65.1 ± 0.3 | 11.7 ± 1.6 | n/a |
| Plain BERT | 68.2 ± 0.8 | 6.3 ± 1.3 | 81.8 ± 0.8 |
| BERT + rationale (λ=1) | 68.6 ± 0.3 | 5.2 ± 2.3 | 91.8 ± 0.1 |
| BERT + identity masking | 68.3 ± 0.5 | 5.3 ± 3.4 | 80.1 ± 3.9 |

- Rationale training gives much better explanations at no accuracy cost.
- It has the best HateCheck accuracy (62.0%) and hateful recall (58.4%) of all models.
- BERT cuts identity false alarms from 20% to 6%; identity masking adds a significant in-domain reduction (p = 0.002).

## Explainable AI: four explainers compared

Attention, Integrated Gradients (Captum), LIME and SHAP explanations for plain and rationale-guided BERT, scored with the ERASER metrics on 150 toxic HateXplain test posts: plausibility (match with human-highlighted words) and faithfulness (comprehensiveness: how much the prediction drops when the highlighted words are removed).

| Explainer | AUPRC, plain → rationale | Comprehensiveness, plain → rationale |
|---|---|---|
| Attention | 80.5 → **91.1** | 49.3 → 53.5 |
| Integrated Gradients | 73.3 → 79.0 | 47.9 → 52.2 |
| LIME | 81.2 → 81.6 | 55.1 → 57.7 |
| SHAP | 82.4 → 81.3 | 55.4 → **58.0** |

Rationale training makes the model's decisions depend more on the words its explanations highlight under all four explainers, and its own attention becomes the most human-like explanation at the cost of one forward pass. Full table: [results/xai/xai_summary.md](results/xai/xai_summary.md).

![Plausibility and faithfulness of four explainers](results/xai/xai_compare.png)

```bash
python src/xai_analysis.py --models bert_plain bert_rationale_lam1 --n_posts 150   # CPU
python src/xai_figure.py
```

Full tables: [results/summary.md](results/summary.md). Paper (IEEE format): [docs/Thakur_Narayan_Dilip_MidTerm_Report.pdf](docs/Thakur_Narayan_Dilip_MidTerm_Report.pdf), LaTeX source in [docs/paper/](docs/paper/). Slides: [docs/Thakur_Narayan_Dilip_MidTerm_Presentation.pptx](docs/Thakur_Narayan_Dilip_MidTerm_Presentation.pptx). 

## Demo

![Demo page showing both models' verdicts with highlighted words](docs/paper/figs/demo_screenshot.png)

## Run it

Use a fresh virtual environment: Gradio needs a newer `huggingface-hub` than older `transformers` versions accept, so installing into an existing environment can break imports.

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
bash scripts/run_all.sh          # all 22 runs; datasets download automatically
python src/aggregate.py          # tables, significance tests, charts
python app/demo.py               # live demo (needs models in results/models/)
```

One run at a time:

```bash
python src/train_classic.py --model tfidf_lr
python src/train_bert.py --name bert_plain --seed 1 --save_model
python src/train_bert.py --name bert_rationale_lam1 --lam 1 --seed 1 --save_model
python src/train_bert.py --name bert_mask --mask_p 0.5 --seed 1
```

Each BERT run takes about 4 minutes on an NVIDIA L40S with three runs sharing the GPU. `notebooks/kaggle_reproduce.ipynb` reproduces the main comparison on a Kaggle GPU.

## Layout

| Path | Contents |
|---|---|
| `src/data.py` | HateXplain and HateCheck loading, identity word list |
| `src/metrics.py` | accuracy, macro-F1, identity false alarms, rationale agreement |
| `src/train_classic.py` | TF-IDF + Logistic Regression, BiLSTM |
| `src/train_bert.py` | BERT with optional rationale loss and identity masking |
| `src/aggregate.py` | summary tables, paired bootstrap, charts |
| `src/xai_analysis.py` | attention, Integrated Gradients, LIME and SHAP; ERASER plausibility and faithfulness |
| `app/demo.py` | Gradio demo with highlighted words |
| `results/` | per-run metrics, predictions, summary, figures |

Trained model weights are not committed (too large); `--save_model` recreates them.

## Data and credits

- HateXplain: Mathew et al., AAAI 2021 (https://github.com/hate-alert/HateXplain)
- HateCheck: Röttger et al., ACL 2021 (https://github.com/paul-rottger/hatecheck-data)

The datasets contain offensive language by nature.
