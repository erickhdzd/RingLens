**Training labels poisoned by flipping (independent test chain).**

| Flipped share | Method | PR-AUC | ROC-AUC vs lookalikes |
|---|---|---|---|
| 0.1 | GBDT, all tx features | 0.224 [0.210, 0.239] | 0.711 [0.694, 0.727] |
| 0.1 | GNN on superposed graph | 0.217 [0.198, 0.236] | 0.702 [0.683, 0.721] |
| 0.1 | RingLens (label-free posterior) | 0.250 [0.226, 0.273] | 0.713 [0.696, 0.729] |
| 0.3 | GBDT, all tx features | 0.220 [0.206, 0.235] | 0.706 [0.687, 0.722] |
| 0.3 | GNN on superposed graph | 0.204 [0.183, 0.224] | 0.690 [0.671, 0.709] |
| 0.3 | RingLens (label-free posterior) | 0.237 [0.215, 0.258] | 0.705 [0.687, 0.722] |
