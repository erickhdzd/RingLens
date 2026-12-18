**An attacker replaces four decoys per ring with outputs of its choice: effect on its own score (negative = evasion).**

| Method | Mean change of the attacker's own logit | Largest change |
|---|---|---|
| GBDT, all tx features | -0.153 [-0.191, -0.117] | 3.459 [3.205, 3.740] |
| GNN on superposed graph | -0.442 [-0.502, -0.384] | 5.340 [4.793, 5.918] |
| RingLens (label-free posterior) | -0.338 [-0.377, -0.299] | 5.197 [4.576, 5.880] |
| RingLens, retrospective mode | -0.357 [-0.410, -0.304] | 6.452 [5.787, 7.112] |
