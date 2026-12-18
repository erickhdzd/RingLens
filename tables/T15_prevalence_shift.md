**Calibration under a prevalence shift, before and after label-free correction.**

| Illicit scale | Method | True prevalence | Estimated by EM | ECE before | ECE after EM |
|---|---|---|---|---|---|
| 0.5 | GBDT, all tx features | 0.031 [0.030, 0.032] | 0.081 [0.053, 0.111] | 0.030 [0.026, 0.035] | 0.059 [0.036, 0.086] |
| 0.5 | GNN on superposed graph | 0.031 [0.030, 0.032] | 0.164 [0.082, 0.258] | 0.040 [0.029, 0.050] | 0.147 [0.071, 0.237] |
| 0.5 | RingLens (label-free posterior) | 0.031 [0.030, 0.032] | 0.107 [0.061, 0.160] | 0.035 [0.028, 0.043] | 0.084 [0.042, 0.134] |
| 2.0 | GBDT, all tx features | 0.109 [0.107, 0.110] | 0.141 [0.107, 0.176] | 0.043 [0.039, 0.048] | 0.067 [0.044, 0.092] |
| 2.0 | GNN on superposed graph | 0.109 [0.107, 0.110] | 0.278 [0.191, 0.374] | 0.043 [0.038, 0.048] | 0.200 [0.121, 0.288] |
| 2.0 | RingLens (label-free posterior) | 0.109 [0.107, 0.110] | 0.179 [0.129, 0.234] | 0.044 [0.039, 0.048] | 0.106 [0.066, 0.151] |
