**Differential and metamorphic tests on the test chain; a change above 1e-3 counts as changed. The retrospective mode is expected to change in the first and last test.**

| Test | Method | Share of runs unchanged | Largest score change (logit) | Runs |
|---|---|---|---|---|
| Future removed (online causality) | GBDT, all tx features | 1.00 | 0.00e+00 | 15 |
| Future removed (online causality) | GNN on superposed graph | 1.00 | 3.81e-06 | 15 |
| Future removed (online causality) | RingLens (label-free posterior) | 1.00 | 2.86e-06 | 15 |
| Future removed (online causality) | RingLens, retrospective mode | 0.00 | 7.49e+00 | 15 |
| Ring members reordered | GBDT, all tx features | 1.00 | 0.00e+00 | 15 |
| Ring members reordered | GNN on superposed graph | 1.00 | 3.81e-06 | 15 |
| Ring members reordered | RingLens (label-free posterior) | 1.00 | 4.77e-06 | 15 |
| Ring members reordered | RingLens, retrospective mode | 1.00 | 5.25e-06 | 15 |
| Clock shifted by one week | GBDT, all tx features | 1.00 | 0.00e+00 | 15 |
| Clock shifted by one week | GNN on superposed graph | 1.00 | 1.43e-06 | 15 |
| Clock shifted by one week | RingLens (label-free posterior) | 1.00 | 2.38e-06 | 15 |
| Clock shifted by one week | RingLens, retrospective mode | 1.00 | 1.91e-06 | 15 |
| Victim cited as decoy (framing) | GBDT, all tx features | 1.00 | 0.00e+00 | 15 |
| Victim cited as decoy (framing) | GNN on superposed graph | 1.00 | 0.00e+00 | 15 |
| Victim cited as decoy (framing) | RingLens (label-free posterior) | 1.00 | 1.91e-06 | 15 |
| Victim cited as decoy (framing) | RingLens, retrospective mode | 0.00 | 8.86e+00 | 15 |
