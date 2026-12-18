**A typology absent from training: detection as confirmed cases are added to the memory (no retraining). Confirmations are capped at half of the novel transactions of a replicate.**

| Confirmed cases in memory | Method | Recall @ 1% FPR, model | Recall @ 1% FPR, with memory |
|---|---|---|---|
| 0 | GBDT, all tx features | 0.031 [0.018, 0.049] | 0.028 [0.015, 0.046] |
| 0 | GNN on superposed graph | 0.037 [0.017, 0.061] | 0.036 [0.018, 0.058] |
| 0 | RingLens (label-free posterior) | 0.108 [0.040, 0.188] | 0.108 [0.040, 0.188] |
| 10 | GBDT, all tx features | 0.031 [0.018, 0.047] | 0.028 [0.015, 0.045] |
| 10 | GNN on superposed graph | 0.037 [0.018, 0.061] | 0.037 [0.018, 0.058] |
| 10 | RingLens (label-free posterior) | 0.111 [0.042, 0.192] | 0.111 [0.042, 0.192] |
| 30 | GBDT, all tx features | 0.029 [0.017, 0.044] | 0.027 [0.015, 0.042] |
| 30 | GNN on superposed graph | 0.037 [0.017, 0.061] | 0.034 [0.016, 0.056] |
| 30 | RingLens (label-free posterior) | 0.109 [0.039, 0.192] | 0.110 [0.040, 0.194] |
| 100 | GBDT, all tx features | 0.026 [0.013, 0.044] | 0.027 [0.012, 0.046] |
| 100 | GNN on superposed graph | 0.036 [0.014, 0.064] | 0.035 [0.015, 0.060] |
| 100 | RingLens (label-free posterior) | 0.107 [0.039, 0.189] | 0.110 [0.040, 0.192] |
