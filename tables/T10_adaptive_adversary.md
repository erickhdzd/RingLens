**Adaptive evasion (0 none, 1 decoy-like delays, 2 + reference wallet, 3 + no tell-tale structure) and its cost.**

| Level | Method | Training | PR-AUC | Recall @ 1% FPR | Spend top-1 on illicit rings | Median illicit spend age (h) |
|---|---|---|---|---|---|---|
| 0 | GBDT, all tx features | clean | 0.225 [0.212, 0.240] | 0.119 [0.107, 0.129] | - | 3.5 [3.4, 3.6] |
| 0 | GBDT, all tx features | aware | 0.122 [0.111, 0.133] | 0.084 [0.076, 0.092] | - | 3.5 [3.4, 3.6] |
| 0 | GNN on superposed graph | clean | 0.222 [0.204, 0.242] | 0.118 [0.105, 0.132] | 0.062 [0.062, 0.062] | 3.5 [3.4, 3.6] |
| 0 | GNN on superposed graph | aware | 0.121 [0.111, 0.131] | 0.081 [0.073, 0.089] | 0.062 [0.062, 0.062] | 3.5 [3.4, 3.6] |
| 0 | RingLens (label-free posterior) | clean | 0.259 [0.236, 0.283] | 0.161 [0.140, 0.183] | 0.277 [0.261, 0.291] | 3.5 [3.4, 3.6] |
| 0 | RingLens (label-free posterior) | aware | 0.111 [0.103, 0.121] | 0.076 [0.069, 0.085] | 0.258 [0.250, 0.265] | 3.5 [3.4, 3.6] |
| 1 | GBDT, all tx features | clean | 0.153 [0.139, 0.166] | 0.155 [0.143, 0.168] | - | 10.9 [10.6, 11.1] |
| 1 | GBDT, all tx features | aware | 0.131 [0.114, 0.149] | 0.156 [0.142, 0.171] | - | 10.9 [10.6, 11.1] |
| 1 | GNN on superposed graph | clean | 0.144 [0.124, 0.163] | 0.147 [0.127, 0.165] | 0.062 [0.062, 0.062] | 10.9 [10.6, 11.1] |
| 1 | GNN on superposed graph | aware | 0.126 [0.111, 0.142] | 0.147 [0.134, 0.163] | 0.062 [0.062, 0.062] | 10.9 [10.6, 11.1] |
| 1 | RingLens (label-free posterior) | clean | 0.107 [0.084, 0.131] | 0.107 [0.083, 0.134] | 0.173 [0.152, 0.195] | 10.9 [10.6, 11.1] |
| 1 | RingLens (label-free posterior) | aware | 0.115 [0.102, 0.129] | 0.138 [0.125, 0.152] | 0.161 [0.148, 0.175] | 10.9 [10.6, 11.1] |
| 2 | GBDT, all tx features | clean | 0.135 [0.119, 0.150] | 0.140 [0.126, 0.154] | - | 10.9 [10.6, 11.1] |
| 2 | GBDT, all tx features | aware | 0.274 [0.259, 0.289] | 0.279 [0.271, 0.287] | - | 10.9 [10.6, 11.1] |
| 2 | GNN on superposed graph | clean | 0.122 [0.100, 0.144] | 0.122 [0.100, 0.144] | 0.062 [0.062, 0.062] | 10.9 [10.6, 11.1] |
| 2 | GNN on superposed graph | aware | 0.272 [0.260, 0.284] | 0.272 [0.263, 0.281] | 0.062 [0.062, 0.062] | 10.9 [10.6, 11.1] |
| 2 | RingLens (label-free posterior) | clean | 0.086 [0.068, 0.108] | 0.082 [0.059, 0.107] | 0.184 [0.166, 0.203] | 10.9 [10.6, 11.1] |
| 2 | RingLens (label-free posterior) | aware | 0.283 [0.269, 0.296] | 0.272 [0.261, 0.282] | 0.217 [0.205, 0.231] | 10.9 [10.6, 11.1] |
| 3 | GBDT, all tx features | clean | 0.073 [0.069, 0.077] | 0.006 [0.004, 0.009] | - | 41.2 [40.6, 41.9] |
| 3 | GBDT, all tx features | aware | 0.067 [0.063, 0.071] | 0.004 [0.003, 0.005] | - | 41.2 [40.6, 41.9] |
| 3 | GNN on superposed graph | clean | 0.075 [0.071, 0.079] | 0.008 [0.005, 0.011] | 0.062 [0.062, 0.062] | 41.2 [40.6, 41.9] |
| 3 | GNN on superposed graph | aware | 0.072 [0.068, 0.077] | 0.004 [0.004, 0.005] | 0.062 [0.062, 0.062] | 41.2 [40.6, 41.9] |
| 3 | RingLens (label-free posterior) | clean | 0.070 [0.066, 0.074] | 0.004 [0.003, 0.005] | 0.031 [0.030, 0.033] | 41.2 [40.6, 41.9] |
| 3 | RingLens (label-free posterior) | aware | 0.073 [0.070, 0.077] | 0.005 [0.003, 0.007] | 0.031 [0.029, 0.032] | 41.2 [40.6, 41.9] |
