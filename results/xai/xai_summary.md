| Model | Explainer | AUPRC | Token-F1 | Comprehensiveness (higher better) | Sufficiency (lower better) | Identity share on HateCheck | Identity word ranked first |
|---|---|---|---|---|---|---|---|
| bert_plain | attention | 80.5 | 72.7 | 49.3 | 3.6 | 28.3 | 67.6 |
| bert_plain | ig | 73.3 | 65.3 | 47.9 | 4.3 | 41.9 | 59.0 |
| bert_plain | lime | 81.2 | 74.0 | 55.1 | -4.8 | 43.4 | 61.3 |
| bert_plain | shap | 82.4 | 76.9 | 55.4 | -5.8 | 34.1 | 44.8 |
| bert_rationale_lam1 | attention | 91.1 | 85.7 | 53.5 | 3.7 | 31.7 | 81.9 |
| bert_rationale_lam1 | ig | 79.0 | 71.5 | 52.2 | 4.0 | 64.0 | 81.0 |
| bert_rationale_lam1 | lime | 81.6 | 74.4 | 57.7 | -1.9 | 54.8 | 88.3 |
| bert_rationale_lam1 | shap | 81.3 | 74.7 | 58.0 | -2.5 | 62.7 | 83.8 |

150 HateXplain test posts with human rationales; 315 harmless HateCheck identity sentences. All numbers in %.

Group-name deletion audit on the harmless HateCheck identity sentences:

| Model | Mean flagged score | Mean drop when group names are deleted | Sentences with drop > 10 points |
|---|---|---|---|
| bert_plain | 19.0 | 10.6 | 29.5 |
| bert_rationale_lam1 | 18.3 | 13.1 | 41.3 |
