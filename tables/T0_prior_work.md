**Positioning against prior work on Monero.**

| Work | Goal | Method | Data | Main limitation |
|---|---|---|---|---|
| Kumar et al. 2017; Moser et al. 2018 | Trace true spends | Heuristics (zero-mixin, newest, merging) | Main chain to 2017 | Deterministic leaks closed by RingCT and mandatory rings |
| Yu et al. 2019; Vijayakumaran 2023 | Trace true spends | Closed sets / DM decomposition | Main chain | Exact but finds almost nothing on RingCT outputs |
| Borggren et al. 2020; ACK-J 2022 | Predict true spend with ML | RF / NN on own transactions | Simulated or stagenet | Per-ring features only; large stagenet-to-mainnet gap |
| Rucknium 2023-2025 (OSPEAD) | Estimate real-spend age law | Mixture deconvolution + MAP decoder | Main chain, no labels | Age only; no risk scoring |
| Hammad and Victor 2024 | Measure effective ring size | Wallet-bug and pool heuristics | Main chain to 2023 | Heuristic coverage shrinks after fixes |
| Venturi et al. 2025 (ART) | Detect illicit behavior | Hop statistics + random forest | 19 positives, 150 negatives | One campaign, one split, no adversary |
| RingLens (this project) | Risk score with a latent spend graph | Label-free ring posterior, GNN, Transformer, calibration, retrieval | Simulated chains with ground truth + main-chain adapter | Relies on simulated labels for the risk head |
