# RingLens

Calibrated risk scoring of Monero transactions over a transaction graph that nobody can see.

In Monero every input names a ring of 16 candidate outputs, and exactly one of them is really spent,
so the transaction graph is a latent variable. RingLens learns a posterior over the members of every
ring without any known true spend, propagates evidence over the expected graph, and returns a
calibrated risk score for a human analyst. It is decision support, not a finding of wrongdoing.

The study has two inseparable parts, and reproducing it means running both:

| Part | Data | What it establishes |
|---|---|---|
| Controlled study | 15 pairs of independent simulated chains, simulator profile `real` | detection on economies the model never saw, ablations, placebo control, protocol eras, adaptive adversary, calibration, security tests |
| Real-chain evaluation | Five fixed segments of the Monero main chain: heights 3,400,000 to 3,402,159, 3,500,000 to 3,502,159, 3,600,000 to 3,602,159, 3,700,000 to 3,702,159, 3,824,520 to 3,826,679 (2,160 blocks, 85,253 transactions), published at [https://doi.org/10.5281/zenodo.25367250](https://doi.org/10.5281/zenodo.25367250) | the simulator matches the main chain on every feature the models use; the models are scored on real rings |

The simulator profile `real` was fitted to that segment: five years of older outputs as decoy
candidates, the main chain's share of 1-, 2- and 3+-input transactions, and the exclusion of the three
activity features that a scaled-down economy cannot reproduce. The real segment is therefore a required
input of the study, not an optional extra.

What the real chain is used for, precisely: it calibrates the simulator, the ring posterior is adapted
to its rings without labels, and every model scores it. The risk models themselves are trained on
simulated chains, because no labeled set of illicit Monero transactions exists.

## Reproduce

Step-by-step instructions, expected runtimes and the claim that every table supports are in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md). In short, on Linux with an NVIDIA GPU:

```bash
python -m pip install -r requirements.txt     # exact versions of the study
python run.py test                            # 39 tests
# download the real segment from https://doi.org/10.5281/zenodo.25211820 into cache/
python run.py all                             # about 13 h: every table and figure
```

`python run.py all` refuses to start unless the real segment is in `cache/` and matches its published
SHA-256. It then runs the controlled study, evaluates on the real segment and writes every table and
figure.

## Method

1. **Ring posterior without labels.** A scorer learns the log likelihood ratio between the real-spend
   law and the public decoy-selection law (the gamma picker of the reference wallet), from observed
   rings and synthetic decoys drawn with that algorithm. No true spend is used.
2. **Consistency.** Posteriors are projected onto "an output is spent once". In the online mode a ring
   only yields to earlier rings, so a score never depends on later blocks; the retrospective mode lifts
   that restriction and is reported separately.
3. **Graph network** over the expected, posterior-weighted graph. A small Transformer over the
   chain-ordered stream is part of the code and is evaluated as an ablation; it does not improve
   detection.
4. **Calibrated risk score**: temperature scaling and a conformal 1 % false-positive budget, with a
   likelihood ratio next to every probability so that no base rate is hidden.
5. **Case memory** of confirmed cases, with reports checked mechanically against their evidence and
   hardened against prompt injection and memory poisoning.

## Layout

```
RingLens/
  run.py                   command line (also the file to run from PyCharm)
  config.toml              the single configuration: the reference segment ([real]) and the profiles real (the study,
                           the default), paper (base simulator) and smoke
  requirements.txt         exact package versions of the study, PyTorch included
  requirements-lock.txt    the complete environment of the study, every package pinned
  requirements-dev.txt     type stubs for the IDE (not needed to run anything)
  pyproject.toml           package metadata and minimum versions
  ringlens/
    sim.py                 Monero-like economy and the wallet2 decoy-selection algorithm
    data.py                features, candidate graph, classical spend inference, monerod adapter
    model.py               RingLens and every neural baseline (one class, switches)
    engine.py              training, calibration, evaluation protocol, experiments, real-chain run
    stats.py               metrics, calibration, conformal thresholds, paired tests, power
    rag.py                 case memory, typology cards, grounded reports and their verifier
    security.py            perturbations for differential, metamorphic and adversarial tests
    report.py              tables (md, tex, csv) and figures (png, pdf)
  tests/test_ringlens.py   the test suite
  data/                    templates for ground-truth files of real-chain runs
  ringlens.dic             technical terms for the spell checker
```

Everything the project writes goes to `results/`, `tables/`, `figures/` and `cache/` in the project
root. Paths are resolved from the location of the source files, so the working directory does not
matter and the commands are the same on Linux, Windows and macOS.

## Responsible use

RingLens reads only public chain data, never interprets or stores the content of `tx_extra`, and does
not link transactions to people. Per-transaction scores of real transactions
(`results/chain_scores.csv`) are for the analyst only and must not be published; report aggregate
statistics.

### Scientific audit revision
Historical results and figures are retained unchanged. New graph ablations are available in the `confirmatory` profile (replicates 100–119). Run `python run.py all --profile confirmatory --only main` only after freezing the protocol. It writes a separate JSONL; automatic legacy reporting is disabled for this profile. Do not interpret adapted target-segment scores as online or calibrated real-world probabilities. The independent encoder variant separates risk gradients from the spend encoder, but is jointly optimized, not a pretrained frozen estimator. The oracle uses supervised spend labels in training, not true test edges. The historical known-spend experiment is retrospective side information, not a causal deployment test.

Audit revision: online weights are not guaranteed calibrated probabilities or hard spend-capacity assignments. Known-spend side information is retrospective only. The confirmatory profile is a draft, not approved for execution; see REPRODUCIBILITY.md.

### Graph controls and structural audit (revision 6–11)

The confirmatory profile now includes `graph_frozen` (independent spend encoder and scorer pretrained on training rings only, then frozen including dropout), `graph_map` (soft classical age-density MAP weights estimated from known training spends only), and `graph_truth` (privileged one-hot true graph at both training and inference; rejects missing ground truth). `graph_oracle` remains supervised scorer training, not the true graph. Frozen pretraining uses the configured epoch budget in addition to risk training; elapsed training time includes both. Frozen models cannot be adapted by `adapt_posterior`. The context rarity counts used by the spend objective now use training rings only. Causality is block-close, conditional on fixed fitted parameters, not transaction-arrival causality or an online retraining claim. The graph controls have prefix tests. Capacity residuals are recorded for the estimated posterior, not necessarily the permuted message weights. These are diagnostics, not a hard projection.

Structural fidelity compares observable candidate reuse, distinct internal in/out degree, external candidate fraction, two-hop path counts (not unique ancestors), and internal edge multiplicity. It is descriptive and sensitive to window duration and volume. A three-day pilot (seed 1200, reference segment 3824520+2160) yielded PSI 0.0021, 0.0684, 0.1899, 0.3242, 0.0485, 0.2056 respectively. The reference is not independent; the simulator remains structurally imperfect. Historical results are unchanged and were produced with earlier code. Do not mix them with confirmatory results. No confirmatory training was executed. The complete causal audit and independent validation remain open.

### External structural validation

With the five verified Monero segments in `cache/`, run `python run.py external`.
This CPU-only distribution audit does not train models or overwrite legacy
results. See REPRODUCIBILITY.md for the protocol and limitations.

G1 exploratory structural validation: `python run.py external --generator g1 --seeds 1`. See REPRODUCIBILITY.md for limitations and the 40-replicate protocol. G0 remains the default.

### External validation pilot
Install the dependencies from `requirements.txt` (which includes `ijson`). Keep the original Stagenet JSON at
`cache/external/stagenet/extracted/dataset.json`. `python run.py stagenet` checks its hash,
joins wallet output keys to input key images for evaluation only, excludes unverifiable labels,
and evaluates age-only baselines with block-disjoint chronological partitions. This is not a
full RingLens neural evaluation. `python run.py documentary --url http://127.0.0.1:18081`
checks existence of historical documentary candidates; it does not establish criminal attribution.

### Extended external evaluation

`python run.py stagenet-extended --seeds 5` runs the exploratory partial-feature
stage 12B (supervised MLP/HGB, label-free simulated G0/G1 transfer, temporal
coverage and clustered NLL intervals), preserving historical outputs.
`python run.py documentary-summary` generates an aggregate stage 12C
documentary audit from the existing on-chain inventory. Neither experiment
constitutes full external RingLens or AML validation. See REPRODUCIBILITY.md.

### Exploratory Stagenet relational controls

`python -W error run.py stagenet-relational` writes `results/external/stagenet_relational.json` without overwriting earlier results. Uses all public rings for unlabeled training and consistency, verified labels only for supervised age-position baseline and evaluation. Target EM and age-only RingScorer use a fixed synthetic G1 decoy reference (new seed 1700), not a verified Stagenet decoy law. Online consistency excludes same-block and future rings; retrospective consistency is transductive. Neither is a hard single-spend guarantee. This is not the full graph AML classifier. The inspected test split remains exploratory.

### Reduced AML confirmation

Use the new `confirmatory_pilot_g0` and `confirmatory_pilot_g1` profiles for
technical feasibility only. The frozen statistical protocol, full campaign commands
and interpretation limits are in REPRODUCIBILITY.md. The old profiles remain for
historical reproduction. No further Stagenet tuning is planned.
