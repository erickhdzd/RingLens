**The same economies published under different protocol eras.**

| Ring size | Method | PR-AUC | ROC-AUC vs lookalikes | Recall @ 1% FPR | Spend top-1 |
|---|---|---|---|---|---|
| none (FCMP-like) | GBDT, all tx features | 0.153 [0.141, 0.164] | 0.618 [0.600, 0.634] | 0.086 [0.077, 0.096] | - |
| none (FCMP-like) | GNN on superposed graph | 0.147 [0.134, 0.161] | 0.608 [0.592, 0.624] | 0.089 [0.077, 0.101] | - |
| none (FCMP-like) | RingLens (label-free posterior) | 0.143 [0.130, 0.156] | 0.607 [0.591, 0.622] | 0.088 [0.079, 0.098] | - |
| 11 | GBDT, all tx features | 0.245 [0.231, 0.260] | 0.719 [0.704, 0.734] | 0.132 [0.122, 0.142] | - |
| 11 | GNN on superposed graph | 0.249 [0.228, 0.270] | 0.718 [0.700, 0.736] | 0.136 [0.122, 0.151] | 0.091 [0.091, 0.091] |
| 11 | RingLens (label-free posterior) | 0.283 [0.257, 0.310] | 0.726 [0.707, 0.743] | 0.183 [0.158, 0.209] | 0.283 [0.275, 0.290] |
| 16 | GBDT, all tx features | 0.225 [0.212, 0.240] | 0.709 [0.692, 0.725] | 0.119 [0.107, 0.129] | - |
| 16 | GNN on superposed graph | 0.222 [0.204, 0.242] | 0.703 [0.684, 0.721] | 0.118 [0.105, 0.132] | 0.062 [0.062, 0.062] |
| 16 | RingLens (label-free posterior) | 0.259 [0.236, 0.283] | 0.717 [0.699, 0.734] | 0.161 [0.140, 0.183] | 0.220 [0.212, 0.226] |
