| Model | Explainer | AUPRC | Token-F1 | Comprehensiveness (higher better) | Sufficiency (lower better) | Identity share on HateCheck | Identity word ranked first |
|---|---|---|---|---|---|---|---|
| bert_rationale_lam1+quantum_s1 | attention | 91.1 | 85.7 | 55.6 | 2.3 | 31.7 | 81.9 |
| bert_rationale_lam1+quantum_s1 | ig | 74.4 | 67.5 | 52.8 | 5.3 | 36.2 | 47.6 |
| bert_rationale_lam1+quantum_s1 | lime | 80.0 | 71.4 | 59.8 | -3.3 | 21.6 | 30.2 |
| bert_rationale_lam1+quantum_s1 | shap | 77.3 | 71.1 | 57.8 | -1.2 | 19.4 | 26.0 |

150 HateXplain test posts with human rationales; 315 harmless HateCheck identity sentences. All numbers in %.
