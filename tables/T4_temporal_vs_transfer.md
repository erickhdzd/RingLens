**How much a chronological split of one chain overstates detection of unseen actors.**

| Method | Temporal ROC vs lookalikes | Transfer ROC vs lookalikes | Gap |
|---|---|---|---|
| Rule-based red flags | 0.628 [0.623, 0.634] | 0.633 [0.628, 0.639] | -0.005 [-0.014, 0.004] |
| Logistic regression | 0.670 [0.656, 0.684] | 0.632 [0.611, 0.653] | 0.038 [0.016, 0.059] |
| GBDT, no ring features | 0.677 [0.663, 0.693] | 0.618 [0.600, 0.634] | 0.059 [0.039, 0.081] |
| GBDT, all tx features | 0.757 [0.746, 0.769] | 0.709 [0.692, 0.725] | 0.049 [0.030, 0.067] |
| ART-style features + RF | 0.728 [0.719, 0.737] | 0.683 [0.668, 0.698] | 0.045 [0.030, 0.061] |
| MLP | 0.754 [0.743, 0.766] | 0.691 [0.673, 0.708] | 0.063 [0.043, 0.084] |
| Temporal Transformer only | 0.751 [0.739, 0.763] | 0.690 [0.670, 0.708] | 0.061 [0.041, 0.081] |
| GNN on superposed graph | 0.772 [0.762, 0.783] | 0.703 [0.684, 0.721] | 0.070 [0.048, 0.091] |
| RingLens, graph branch only | 0.792 [0.783, 0.801] | 0.721 [0.703, 0.738] | 0.071 [0.052, 0.089] |
| Late fusion (graph + temporal) | 0.791 [0.782, 0.801] | 0.722 [0.704, 0.739] | 0.070 [0.051, 0.088] |
| RingLens (label-free posterior) | 0.785 [0.776, 0.795] | 0.717 [0.699, 0.734] | 0.069 [0.050, 0.088] |
| RingLens (true spends known) | 0.805 [0.795, 0.814] | 0.727 [0.710, 0.743] | 0.078 [0.060, 0.096] |
| RingLens, no spend objective | 0.802 [0.790, 0.814] | 0.721 [0.702, 0.739] | 0.081 [0.061, 0.102] |
| RingLens, no consistency step | 0.785 [0.775, 0.795] | 0.716 [0.698, 0.733] | 0.069 [0.049, 0.089] |
| RingLens, age-only posterior | 0.793 [0.782, 0.803] | 0.717 [0.699, 0.734] | 0.076 [0.057, 0.096] |
| RingLens, retrospective mode | 0.846 [0.838, 0.854] | 0.764 [0.745, 0.781] | 0.082 [0.063, 0.104] |
