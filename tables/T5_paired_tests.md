**Paired comparisons on the independent test chain (15 seeds); p-values are exact where possible.**

| Metric | RingLens (label-free posterior) minus | Mean difference | 95% interval | Cohen d_z | Rank-biserial | Wilcoxon p | Sign-flip p | Holm-adjusted p | Wins/ties/losses |
|---|---|---|---|---|---|---|---|---|---|
| PR-AUC | Rule-based red flags | +0.1768 | [+0.1540, +0.2006] | +3.70 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| PR-AUC | Logistic regression | +0.1450 | [+0.1268, +0.1639] | +3.84 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| PR-AUC | GBDT, no ring features | +0.1064 | [+0.0887, +0.1242] | +2.92 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| PR-AUC | GBDT, all tx features | +0.0339 | [+0.0206, +0.0466] | +1.26 | +0.93 | 0.00043 | 0.00061 | 0.0085 | 13/0/2 |
| PR-AUC | ART-style features + RF | +0.0810 | [+0.0571, +0.1035] | +1.70 | +0.98 | 0.00012 | 0.00012 | 0.002 | 14/0/1 |
| PR-AUC | MLP | +0.0529 | [+0.0391, +0.0669] | +1.84 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| PR-AUC | Temporal Transformer only | +0.0621 | [+0.0457, +0.0781] | +1.85 | +0.98 | 0.00012 | 0.00012 | 0.002 | 14/0/1 |
| PR-AUC | GNN on superposed graph | +0.0367 | [+0.0267, +0.0462] | +1.83 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| PR-AUC | RingLens, graph branch only | -0.0150 | [-0.0201, -0.0107] | -1.55 | -1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 0/0/15 |
| PR-AUC | Late fusion (graph + temporal) | -0.0181 | [-0.0228, -0.0140] | -2.01 | -1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 0/0/15 |
| PR-AUC | RingLens (true spends known) | -0.0112 | [-0.0205, -0.0014] | -0.57 | -0.55 | 0.064 | 0.048 | 0.34 | 4/0/11 |
| PR-AUC | RingLens, no spend objective | -0.0054 | [-0.0145, +0.0049] | -0.27 | -0.37 | 0.23 | 0.31 | 1 | 5/0/10 |
| PR-AUC | RingLens, no consistency step | +0.0007 | [-0.0039, +0.0050] | +0.07 | +0.13 | 0.68 | 0.79 | 1 | 9/0/6 |
| PR-AUC | RingLens, age-only posterior | +0.0085 | [+0.0028, +0.0153] | +0.67 | +0.70 | 0.015 | 0.011 | 0.11 | 11/0/4 |
| PR-AUC | RingLens, retrospective mode | -0.0688 | [-0.0811, -0.0578] | -2.87 | -1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 0/0/15 |
| ROC-AUC vs lookalikes | Rule-based red flags | +0.0834 | [+0.0649, +0.1013] | +2.25 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| ROC-AUC vs lookalikes | Logistic regression | +0.0842 | [+0.0741, +0.0947] | +3.99 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| ROC-AUC vs lookalikes | GBDT, no ring features | +0.0990 | [+0.0913, +0.1065] | +6.41 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| ROC-AUC vs lookalikes | GBDT, all tx features | +0.0079 | [+0.0012, +0.0140] | +0.62 | +0.63 | 0.03 | 0.032 | 0.26 | 11/0/4 |
| ROC-AUC vs lookalikes | ART-style features + RF | +0.0334 | [+0.0171, +0.0501] | +1.00 | +0.88 | 0.0012 | 0.0013 | 0.017 | 12/0/3 |
| ROC-AUC vs lookalikes | MLP | +0.0259 | [+0.0204, +0.0310] | +2.41 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| ROC-AUC vs lookalikes | Temporal Transformer only | +0.0268 | [+0.0206, +0.0333] | +2.11 | +1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 15/0/0 |
| ROC-AUC vs lookalikes | GNN on superposed graph | +0.0141 | [+0.0054, +0.0213] | +0.86 | +0.77 | 0.0067 | 0.0066 | 0.079 | 14/0/1 |
| ROC-AUC vs lookalikes | RingLens, graph branch only | -0.0042 | [-0.0078, -0.0002] | -0.54 | -0.62 | 0.035 | 0.057 | 0.34 | 2/0/13 |
| ROC-AUC vs lookalikes | Late fusion (graph + temporal) | -0.0053 | [-0.0086, -0.0017] | -0.74 | -0.67 | 0.022 | 0.015 | 0.13 | 3/0/12 |
| ROC-AUC vs lookalikes | RingLens (true spends known) | -0.0102 | [-0.0160, -0.0041] | -0.83 | -0.77 | 0.0067 | 0.0068 | 0.079 | 2/0/13 |
| ROC-AUC vs lookalikes | RingLens, no spend objective | -0.0042 | [-0.0108, +0.0021] | -0.32 | -0.37 | 0.23 | 0.24 | 1 | 5/0/10 |
| ROC-AUC vs lookalikes | RingLens, no consistency step | +0.0004 | [-0.0017, +0.0028] | +0.10 | +0.02 | 0.98 | 0.73 | 1 | 8/0/7 |
| ROC-AUC vs lookalikes | RingLens, age-only posterior | -0.0003 | [-0.0071, +0.0067] | -0.02 | -0.13 | 0.68 | 0.93 | 1 | 6/0/9 |
| ROC-AUC vs lookalikes | RingLens, retrospective mode | -0.0472 | [-0.0539, -0.0402] | -3.37 | -1.00 | 6.1e-05 | 6.1e-05 | 0.0018 | 0/0/15 |
