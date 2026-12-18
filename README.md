# RingLens

**Uncertainty-weighted graph learning for simulated illicit-transaction ranking under Monero-like ring signatures.**

Monero ring signatures hide which candidate output is actually spent. RingLens represents candidate relations as weighted edges and learns a transaction risk ranking. Its spend-likelihood objective does not use true-member labels; its risk head is supervised using **simulated** transaction labels. The method is a research prototype, not an operational AML classifier, an attribution tool or a demonstrated privacy break.

## Study design

| Component | Data and protocol | Evidence and scope |
|---|---|---|
| Confirmatory simulation (primary) | G0 and G1; 20 paired train/test economies per generator, replicate IDs 1000–1019; nine methods | Tests whether learned candidate-edge weighting improves transfer average precision (AP) on independent simulated economies. G0 and G1 share seed identifiers and are not 40 independent draws from one population. |
| Mainnet structural audit | Five 2,160-block Monero windows (10,800 blocks, 398,414 transactions, 883,797 rings) | Quantifies marginal and structural discrepancies between real and simulated data; does not establish real AML accuracy, spend recovery or calibrated risk. |
| External Stagenet spend analysis | Published wallet dataset, 248,723 11-member rings; 170,986 internally corroborated labels, 41,475 in the chronological test partition | Exploratory partial-feature tests under domain shift; not the full RingLens graph classifier. Label-free source transfer and target-adapted estimators do not beat uniform prediction in mean NLL. |
| Documentary audit | 19 on-chain candidates from one historical incident | Establishes existence of the documented transactions only, not illicit attribution or performance. |
| Historical experiments | 15-replicate `real` and `paper` profiles, plus smoke and developmental controls | Exploratory method selection and engineering history; retained separately from the primary confirmation. |

G0 is the reference generator. G1 adds a seven-day pre-observation economy, retains referenced pre-window outputs and rejects invalid fallback decoys. It is a sensitivity variant, not independent external validation. Both still have structural discrepancies relative to mainnet.

## Main findings

| Generator | RingLens (`graph_only`) mean transfer AP | HGB mean transfer AP | Paired mean AP gain |
|---|---:|---:|---:|
| G0 | 0.2778 | 0.2377 | +0.0401 |
| G1 | 0.2563 | 0.2121 | +0.0442 |

All eight prespecified contrasts against HGB, uniform GNN, uniform-with-consistency and rotated weights were positive (Holm-adjusted p ≤ 0.000615; 151/160 pairwise wins). All 360 recorded block-prefix checks passed; the maximum absolute logit difference was 3.815 × 10⁻⁶. The candidate weights nevertheless have worse spend NLL than uniform in both generators. They are useful relational weights in this simulation, **not verified or calibrated true-spend probabilities**.

The confirmatory architecture is graph-only. The historical Transformer, RAG/case-memory, retrospective and other stress-test implementations remain available for engineering and exploratory reproduction; they are not evidence that the full hybrid architecture delivers the confirmatory improvement.

## Mainnet data

The five fixed windows are deposited separately at [10.5281/zenodo.25367250](https://doi.org/10.5281/zenodo.25367250).

| First height | Last height (inclusive) | Transactions |
|---:|---:|---:|
| 3,400,000 | 3,402,159 | 81,813 |
| 3,500,000 | 3,502,159 | 81,148 |
| 3,600,000 | 3,602,159 | 75,912 |
| 3,700,000 | 3,702,159 | 74,288 |
| 3,824,520 | 3,826,679 | 85,253 |
| **Total** | | **398,414** |

The last window is the historical calibration/reference segment (`[real]` in `config.toml`); the other four contribute to structural reevaluation. They are not an untouched confirmatory mainnet test set. The NPZ files do not include AML ground truth or verified actual-spend labels. The separate software release DOI, when available, should be cited in addition to the data DOI.

## Reproduce

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for setup, interpretation, complete commands and data provenance. The primary analysis can be reproduced from saved results without downloading raw data or training models.

From the repository root on Linux, after installing PyTorch appropriate to your hardware and then `requirements.txt`:

```bash
python -m pip check
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -W error -m pytest -q
sha256sum -c SOURCE_RESULTS_SHA256SUMS.txt
python -W error run.py confirmatory-summary
```

The last command regenerates the eight primary comparisons from the stored JSONL; it does not train. It rewrites the summary file, so use a working copy if preserving the release hashes is important.

For a **new** simulation reproduction, in a separate working copy with empty confirmatory result stores:

```bash
python -W error run.py all --profile confirmatory_pilot_g0
python -W error run.py all --profile confirmatory_pilot_g1
python -W error run.py all --profile confirmatory_g0
python -W error run.py all --profile confirmatory_g1
python -W error run.py confirmatory-summary
```

The existing result stores are complete; rerunning the same profile in the release directory is not an independent repetition. Pilot and confirmatory profiles do not need the mainnet NPZ files. Full training is optional for verification of the archived statistics, and requires substantially more compute than the summary command.

To reproduce the structural audit, download all five NPZ files and accompanying JSON manifests into `cache/`:

```bash
sha256sum -c MAINNET_NPZ_SHA256SUMS.txt
python -W error run.py external --generator g0 --seeds 40
python -W error run.py external --generator g1 --seeds 40
```

Do not use the default `python run.py all` as the primary paper reproduction: it runs the historical `real` profile, not the frozen confirmation. It can overwrite legacy tables and figures and generate individual mainnet scores.

## Repository layout

- `run.py`, `config.toml`: CLI and experiment configurations.
- `ringlens/`: simulator, data/graph construction, models, experiment engine, statistics, historical case memory, security checks and reporting.
- `tests/`: software, numerical, statistical and security tests; warnings treated as errors.
- `requirements.txt`, `pyproject.toml`, `ENVIRONMENT_pip_freeze.txt`: dependency constraints and recorded environment. PyTorch must be installed separately when using the requirements file.
- `results/`: historical and confirmatory JSONL, run manifests, primary comparison results and aggregate external audits.
- `tables/`, `figures/`: preserved historical outputs (not the reduced confirmatory manuscript figures).
- `cache/chain_*_2160.json`: snapshot metadata; large NPZ files are separate.
- `SOURCE_RESULTS_SHA256SUMS.txt`, `MAINNET_NPZ_SHA256SUMS.txt`: integrity manifests.

## Responsible use

No real AML risk probabilities, verified illicit identities, individual mainnet scores, operational detection rates or deanonymization guarantees are established. Real-chain score files and raw wallet exports should not be distributed with the software artifact. External dataset use is subject to original provider terms. Historical results and manifests are preserved as generated, including their original data DOI when recorded before the five-window deposit.
