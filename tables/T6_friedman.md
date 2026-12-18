**Omnibus comparison of all methods on PR-AUC (independent test chain).**

| Method | Mean rank (1 = best) |
|---|---|
| RingLens, retrospective mode | 1.00 |
| Late fusion (graph + temporal) | 3.10 |
| RingLens, graph branch only | 3.90 |
| RingLens (true spends known) | 4.80 |
| RingLens, no spend objective | 5.20 |
| RingLens, no consistency step | 6.20 |
| RingLens (label-free posterior) | 6.33 |
| RingLens, age-only posterior | 7.73 |
| GBDT, all tx features | 8.67 |
| GNN on superposed graph | 9.67 |
| MLP | 11.00 |
| Temporal Transformer only | 11.60 |
| ART-style features + RF | 12.07 |
| GBDT, no ring features | 13.80 |
| Logistic regression | 15.00 |
| Rule-based red flags | 15.93 |
| Friedman chi2 / p | 196.75 / 9.7e-34 |
| Nemenyi critical difference | 5.74 |
