# Reproducing RingLens

This guide takes a clean machine to every table and figure of the paper. It is written for a reviewer
and follows one path, in order. Every step is required unless it is marked optional.

| Step | Command | Time (measured on the authors' machine) |
|---|---|---|
| 1. Install | `pip install -r requirements.txt` | 5 to 15 minutes, mostly the PyTorch download |
| 2. Check | `python run.py info`, `python run.py test` | a few minutes |
| 3. Real segment | download from [doi.org/10.5281/zenodo.25211820](https://doi.org/10.5281/zenodo.25211820), verify, copy into `cache/` | minutes |
| 4. The study | `python run.py all` | 13.3 hours for the controlled study, plus about 30 minutes (estimate) for the real-chain evaluation |
| 5. Compare | the tables against the paper (section 8) | |

`python run.py all` uses the profile `real`, the study of the paper. It refuses to start unless the
real segment of step 3 is in `cache/` and matches its published SHA-256, then runs the controlled
study (section 5), the real-chain evaluation (section 6) and writes every table and figure
(section 7).

Measured times come from `results/manifest_real.json`: Debian, Python 3.15.2, PyTorch 2.15.0 with
CUDA 13.2, one NVIDIA GPU with 8 GB.

Contents

1. Requirements
2. Install (Linux, Windows, macOS)
3. Check the installation
4. The real segment (required)
5. The study, part 1: controlled experiments
6. The study, part 2: real-chain evaluation
7. Tables and figures
8. Which table supports which claim
9. Determinism and expected variation
10. Optional runs
11. Troubleshooting
12. Rebuilding the real segment from the chain
13. For the authors: preparing the artifact

---

## 1. Requirements

| | Minimum | Tested |
|---|---|---|
| OS | Linux, Windows 10/11 or macOS | Debian (Linux 7.3, glibc 2.43) |
| Python | 3.11 (`tomllib` is required) | 3.15.2 |
| GPU | 8 GB NVIDIA GPU for steps 4 and 5; a CPU works but takes days | one 8 GB NVIDIA GPU |
| NVIDIA driver | recent enough for CUDA 13.2 (`nvidia-smi` must work) | |
| RAM | 8 GB | 32 GB |
| Disk | about 6 GB, PyTorch and its CUDA libraries included | |
| Network | only for the installation and the download of step 3 | |

No Monero node is needed. The study reads the real chain from the published segment.

---

## 2. Install

### Linux (tested)

```bash
unzip RingLens.zip && cd RingLens
python3.15 -m venv .venv          # any Python from 3.11 works; 3.15.2 is the tested one
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins the exact versions of the study, PyTorch included, and points pip to the
PyTorch CUDA 13.2 wheels. The wheels bring their own CUDA runtime; only the NVIDIA driver must be on
the system. If Python 3.15 is not available, `uv` installs it without touching the system Python:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"
uv python install 3.15.2 && uv venv --seed --python 3.15.2 .venv && source .venv/bin/activate
```

**Without an NVIDIA GPU** (CPU only, or macOS), install PyTorch for your platform first, then the
same file. pip then keeps the PyTorch already installed:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # Linux / Windows, CPU
python -m pip install torch==2.15.0                                                   # macOS, Apple Silicon
python -m pip install -r requirements.txt
```

### Windows 10 / 11 (PowerShell)

```powershell
Expand-Archive RingLens.zip -DestinationPath . ; cd RingLens
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### What gets installed

The code imports six third-party packages: PyTorch, NumPy, SciPy, scikit-learn, Matplotlib and
pytest. Everything else that pip installs is a dependency of those six (for example the `nvidia-*`
CUDA libraries and `triton` for PyTorch, `joblib` for scikit-learn, `pillow` for Matplotlib).
`requirements-dev.txt` adds `scipy-stubs`, which only removes type warnings in an IDE such as PyCharm;
nothing runs differently without it.
`requirements-lock.txt` records the complete environment of the study, every package at its exact
version (Linux with CUDA 13.2). Install it instead of `requirements.txt` to reproduce that
environment exactly.

---

## 3. Check the installation

```bash
python run.py info
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python run.py test
```

* `info` prints the project root, whether PyTorch was found, the device that will be used, and
  whether the real segment is already in `cache/`.
* The second line must print `2.15.0+cu132 13.2 True` on a GPU machine.
* `test` runs 39 tests and all of them must pass. Eight need PyTorch; on a machine without it they are
  reported as skipped. The test groups are listed at the top of `tests/test_ringlens.py`.

---

## 4. The real segment (required)

The real data of the study is one segment of the Monero main chain:

| | |
|---|---|
| First height | 3,824,520 |
| Blocks | 2,160 (about three days) |
| Transactions | 85,253, all with ring size 16, none unreadable |
| Rings | 179,513 |
| File | `chain_3824520_2160.npz` and its manifest `chain_3824520_2160.json` |
| Identifier | [10.5281/zenodo.25211820](https://doi.org/10.5281/zenodo.25211820) |
| SHA-256 | `3c30c7db61c53b3edaa18ca63fae6ad5d65b015d66046803d256c651a5369b96`, also in `config.toml` (`[real] sha256`) |

The file holds only public chain data: rings, fees, `tx_extra` classes, heights and transaction
hashes. It holds no score and no label.

1. Download the file (and its manifest, if present) from the identifier above.
2. Check the SHA-256 against the table and against the manifest:

   ```bash
   sha256sum chain_3824520_2160.npz                                    # Linux
   shasum -a 256 chain_3824520_2160.npz                                # macOS
   certutil -hashfile chain_3824520_2160.npz SHA256                    # Windows
   ```

3. Copy both files, with their names unchanged, into `cache/` in the project root (create the folder
   if it does not exist).
4. Optional: check that the file holds real chain data. After the study (step 4), take a few transaction hashes
   at random from `results/chain_scores.csv` and look them up in any public Monero block explorer;
   their block height must be 3,824,520 plus the value in the `block` column.

`python run.py all` and `python run.py chain` check the file themselves before they start: if it is
missing, or its SHA-256 differs from the one in `config.toml`, they stop with a message that gives the
download address, and nothing is run.

---

## 5. The study, part 1: controlled experiments

```bash
python run.py all
```

The command checks the real segment (section 4) and then runs the controlled experiments. The default
profile `real` is the simulator fitted to the segment of section 4 (`[profiles.real]` in
`config.toml`):

| Setting | Value | Why |
|---|---|---|
| `history_days` | 1825 | five years of older outputs as decoy candidates, as on the main chain |
| `merge_pair` | 0.7 | the main chain's shares of 1-, 2- and 3+-input transactions |
| `volume_norm` | true | activity measured against the chain's own recent volume |
| `drop_activity` | true | the models do not see `log_block_txs`, `burst_30`, `burst_720`: a scaled-down economy cannot reproduce them (their distance to the real chain is still reported in table C1) |

The command runs 15 replicates. Each replicate owns two independent 36-day chains (training and
test), and all eight experiments use the same replicates, so every comparison is paired.

* **Interrupting is safe.** Results are appended to `results/runs_real.jsonl`, and a finished
  (experiment, replicate) pair is never recomputed. Run the same command again to continue.
* A failure inside one model or experiment does not stop the study: it is written with its traceback
  to `results/errors.log`, and the failed part is retried on the next run. **After the run,
  `results/errors.log` must not exist.**
* `results/manifest_real.json` records the configuration, the versions, the device and the duration.

---

## 6. The study, part 2: real-chain evaluation

`python run.py all` ends with this part. To run it again on its own (for example after an
interruption that happened after the controlled experiments finished):

```bash
python run.py chain
```

Without `--start` and `--blocks` it evaluates the reference segment of `config.toml`; no node is
contacted. This part:

1. compares the segment with a simulated chain of the same profile: marginal statistics, and PSI and
   Kolmogorov–Smirnov distances of eight features (table C1, figure C1);
2. trains gradient boosting, the graph model, RingLens and its retrospective mode on five independent
   simulated chains, and scores every transaction of the segment with each;
3. adapts the ring posterior of RingLens to the real rings without any label and scores again;
4. writes `results/chain_summary.json`, `results/chain_scores.csv`, and tables C1 and C2.

Tables C3 (detection) to C5 (paired spend inference) are written only when ground-truth files are
given (section 10); the reported study has none. Tables and figures C1 to C5 of an earlier real-chain
run are deleted before new ones are written, so no stale table can be mistaken for a result.

---

## 7. Tables and figures

`python run.py all` writes them at the end. To rebuild tables T0 to T18 and figures F1 to F10 from the
stored results:

```bash
python run.py report
```

It reads `results/runs_real.jsonl`, recomputes nothing, and writes every table as `.md`, `.tex` and
`.csv` and every figure as `.png` and `.pdf`; `results/summary_real.md` lists them. Tables C1 and C2
and figure C1 come from the real-chain part: `python run.py chain` writes them again.

---

## 8. Which table supports which claim

| Claim | Command | Tables | Figures |
|---|---|---|---|
| The simulator matches the main chain on every feature the models use (PSI ≤ 0.06) | `all` (real-chain part) | C1, C2 | C1 |
| Detection on economies the model never saw; ablations | `all` (`main`) | T2, T5, T6 | F1 |
| A chronological split overstates performance | `all` (`main`) | T3, T4 | F2 |
| Spend inference without known true spends | `all` (`main`) | T7 | F3 |
| What remains with ring size 11 and without rings | `all` (`era`) | T8 | F4 |
| No method beats chance against lookalikes when behavior is identical (placebo) | `all` (`delta`) | T9 | F5 |
| Adaptive adversaries and their cost | `all` (`adversary`) | T10 | F6 |
| Online scores are causal and invariant; framing and ring crafting | `all` (`security`) | T11, T11b | |
| Label poisoning, side information, retrieval security | `all` (`security`) | T12, T13, T14 | |
| Calibration under prevalence shift | `all` (`shift`) | T15 | F7 |
| New typologies through the case memory | `all` (`novel`) | T16 | F10 |
| Stability over time | `all` (`dynamic`) | T17 | F8 |
| Statistical power of 15 paired replicates | none (analytic) | T1 | F9 |
| Parameters, training time, throughput | `all` (`main`) | T18 | |
| Position against prior work | none | T0 | |

Cells give the mean over the 15 replicates with a 95 % bootstrap interval. T5 adds paired effect
sizes, exact Wilcoxon and sign-flip p-values with Holm correction.

---

## 9. Determinism and expected variation

* Replicate `r` uses seed `1000 + 2r` for its training chain, `1001 + 2r` for its test chain and `r`
  for every model, so all methods see identical data.
* `results/runs_real.jsonl` holds one row per replicate with `exp = "data"`: SHA-256 fingerprints of
  both chains. The same fingerprints on two machines mean identical data, independent of the GPU.
* Some GPU kernels are not deterministic; `deterministic = true` asks PyTorch for deterministic
  kernels where they exist. Expect your numbers to agree with the paper within the confidence
  intervals, not digit by digit.
* The real segment is fixed by its SHA-256, so its own statistics in C1 and C2 (transactions, rings,
  shares, quantiles of the real column) must match exactly.

---

## 10. Optional runs

| Command | Purpose |
|---|---|
| `python run.py smoke` | every experiment in miniature (2 replicates, 6-day chains), minutes; a quick end-to-end check |
| `python run.py all --profile paper` | the same experiments with the base simulator (no chain history, no activity exclusion), 7.6 hours, without the real-chain part; it gives the "base vs real profile" comparison |
| `python run.py all --only main chain` | a subset of the experiments; `chain` adds the real-chain part |
| `python run.py chain --mock` | the real-data code path against a local stand-in node built from a simulated chain; an installation check, never a result. It runs with the profile `paper`: the stand-in node cannot serve the older outputs of the profile `real` |
| `python run.py explain --seed 0` | three grounded analyst reports |
| `python run.py chain ... --labels data/labels.csv --spends data/spends.csv` | evaluation against ground truth: labeled transactions (`txid,label[,typology,campaign]`) give C3; known true spends (`txid,input_index,real_global_index` or `key_image,real_global_index`) give C4 and C5. Templates are in `data/` |

---

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `torch.cuda.is_available()` is `False` on a GPU machine | the NVIDIA driver is missing or too old for CUDA 13.2 (`nvidia-smi`), or a CPU wheel was installed: `pip uninstall torch` and install `requirements.txt` again |
| pip compiles a package from source | no wheel for your Python version; use Python 3.15.2 or 3.14 |
| `ModuleNotFoundError: tomllib` | Python older than 3.11 |
| `CUDA out of memory` in `results/errors.log` | close other programs that use the GPU; if it persists, lower `spend_rings` in `config.toml`, delete `results/runs_real.jsonl` and run again, and report the change |
| `the real segment chain_3824520_2160.npz is not in cache/` | section 4: download the file and copy it into `cache/` with its name unchanged |
| `does not match the published segment` | the file is damaged or a different one; download it again |
| `results/errors.log` exists | read the traceback, fix the cause and run the same command again; only the failed parts are recomputed |
| Tables look stale | `python run.py report` |
| An operation is not implemented for MPS (macOS) | `device = "cpu"` in `config.toml`, or set `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| `Activate.ps1 cannot be loaded` (Windows) | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same window |

---

## 12. Rebuilding the real segment from the chain

This is how the published file was made; a reviewer does not need it. The chain is public and
immutable, so any honest node returns the same blocks.

```bash
python run.py fetch --start 3824520 --blocks 2160                                 # public nodes, chosen automatically
python run.py fetch --start 3824520 --blocks 2160 --url http://127.0.0.1:18081     # an own monerod node
```

The reading resumes where it stopped after an interruption. It uses three RPC calls
(`get_output_distribution`, `get_block`, `get_transactions`) and stores
`cache/chain_3824520_2160.npz` with its manifest. The synthetic decoys inside it are drawn with a
fixed seed, so a rebuilt file should hold the same arrays; its SHA-256 can still differ, because the
compressed container records file times. Compare the arrays, not the checksum, in that case.

An own node: download the Monero command-line tools from <https://www.getmonero.org/downloads/>,
verify them as described in
<https://www.getmonero.org/resources/user-guides/verification-allos-advanced.html>, and start
`monerod --rpc-bind-ip 127.0.0.1 --rpc-bind-port 18081`. A full node needs over 200 GB of disk; a
pruned one (`--prune-blockchain`) about a third of that.

---

## 13. For the authors: preparing the artifact

Delete this section before submission.

1. Cite the real segment in the paper by its identifier, 10.5281/zenodo.25211820. The identifier and
   the SHA-256 are already in section 4 and in `config.toml`, where `run.py` enforces the SHA-256.
2. On the final code, run steps 2 to 4 from empty `results/`, `tables/` and `figures/` folders and
   confirm that `results/errors.log` does not exist. Measure the real-chain part and replace its
   estimate in the table at the top.
3. Remove `cache/`, `.venv/`, every `__pycache__` folder and `results/chain_scores.csv` from the code
   package. The real segment travels separately, through its identifier.
4. Add a license file.
5. For double-blind review, check that no file, path or commit carries a name or an institution.

### Audit revision (historical vs. prospective)
The original 3,000 real-profile records are preserved. The confirmatory profile uses replicate IDs 100–119 (world seeds 1200–1239), with a separate result store. Primary endpoint: transfer average precision. Candidate planned contrasts: graph_only vs hgb, gnn_uniform, graph_uniform_consistency, graph_age, graph_nosink, graph_attention, graph_independent; use paired sign-flip tests and Holm over this family. Freeze before execution; report effect sizes and paired bootstrap intervals. Retrospective and oracle variants are secondary. A failed confirmatory replicate must not be treated as completed; archive partial records before restart. Do not regenerate legacy figures from the confirmatory profile. The PSI implementation now handles constant/discrete reference distributions; historical C1 values are not recomputed. Target-segment adaptation is transductive. Real labels require independently documented provenance and incident-level uncertainty; mock data are not real evidence. Real probabilities remain unvalidated.

### Audit revision: confirmatory gate remains closed

Causal consistency is a soft discount, not a feasible matching projection. Known-spend clamps are rejected in causal consistency because availability timestamps are absent; the historical security experiment is now explicitly retrospective and uses NumPy projection of the original weights. Historical results are unchanged. `graph_permuted` rotates candidate weights within each ring for message passing only; the spend objective and reported raw posterior are unchanged. This is a deterministic negative control, not a randomized permutation test. The shared encoder receives risk gradients; the independent encoder is not frozen. Strict pytest warning policy is enabled. Do not launch the confirmatory profile until the remaining controls and external validation protocol are frozen.

### Revision 6–11 verification

Run `python -m ruff check .` and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -W error -m pytest -q`. New targeted tests cover capacity, structural counts, graph controls, prefix invariance and frozen parameter flags. The confirmatory profile now includes three additional controls; freeze the final statistical plan before running it. The frozen estimator has an additional pretraining budget, so report runtime and do not claim equal total optimization cost. Strict deterministic algorithms are required for the confirmatory profile; unsupported GPU kernels must fail rather than silently relax determinism.

To reproduce the descriptive structural pilot without training or writing results:

```python
from ringlens import data, engine, sim
import numpy as np
import json
kw = engine.sim_kwargs(engine.load_config("confirmatory"))
kw.update(seed=1200, days=3)
with np.load("cache/chain_3824520_2160.npz", allow_pickle=False) as z:
    w = {k: z[k] for k in z.files}
w["config"] = {"volume_norm": True}
w["ring_size"] = int(w["ring_size"])
s = sim.simulate(sim.SimConfig(**kw))
print(json.dumps(engine._fidelity(s, data.build(s), w, data.build(w)), indent=2))
```

## External structural fidelity (12A)

Run `python run.py external` with the five verified NPZ files in `cache/`.
The command compares 40 three-day simulations (1200–1239) with all five
segments, using common S0 quantile boundaries, explicit atoms and tails,
KS distance and Wasserstein distance. It writes `results/external_fidelity_40.json`
atomically after each completed replicate. A smaller `--seeds` run is a pilot.
No fitting, adaptation or neural training is performed. The ten real-real
pairs are descriptive references, not independent observations. Three-day
simulations are a window-length-matched diagnostic, not the 36-day training
worlds. Activity features remain excluded from the detector. Seeds 1200–1239
also occur in the planned confirmatory campaign; fidelity is therefore a
pre-training diagnostic, not independent confirmation of predictive results.

## Proposed confirmatory analysis (freeze before training)

Primary endpoint: transfer average precision (`pr_auc`), paired by replicate
100–119. Primary family: graph_only versus hgb, gnn_uniform,
graph_uniform_consistency, graph_age, graph_nosink, graph_attention,
graph_independent, graph_frozen, graph_map and graph_permuted. Two-sided exact
paired sign-flip tests with Holm adjustment over the entire family; report
mean paired difference, wins/ties/losses and paired bootstrap intervals.
Graph_truth, graph_oracle, graph_retro and late_fusion are secondary controls.
No dropping failed seeds or replacing them after inspecting scores. Real
unlabeled segments do not establish detection accuracy or spend recovery.
This protocol remains proposed until the external fidelity and generator
sensitivity decisions are finalized.

### G1 exploratory structural correction (not confirmatory)
G0 remains the default. G1 adds seven days of unobserved economy, crops the observation window while retaining referenced pre-window outputs, and rejects invalid fallback decoys. It does not change actor parameters. The historical Poisson background and wallet profiles remain unchanged. The four external segments have already been inspected and are development/reevaluation data, not an untouched final test. Seven days is a provisional design choice, not fitted to the external segments. No neural training is required for this gate.

Run `python run.py external --generator g1 --seeds 1` for a pilot, then `python run.py external --generator g1 --seeds 40` for descriptive reevaluation. Results use a separate `external_fidelity_g1_N.json` path and seeds 1400–1439. Compare each metric against G0 and real-real variation; do not treat the 200 comparisons as independent. Do not launch neural confirmation until structural discrepancies have been investigated and an unseen segment reserved. G1 does not yet support typology holdout; that combination fails explicitly. The external spend and illicit-label validation remain outstanding.

External pilot: run `python -W error run.py stagenet` and `python -W error run.py documentary`.
The Stagenet raw JSON is not bundled. Its SHA256 is checked before parsing. The private mapping
is used only for label verification, never as a predictor. Age MAP uses block ages and training-only
histograms; this is not the output-clock MAP from the main experiment. Ranking ties are averaged.
The documentary audit requires a synchronized local mainnet node. Neither command retrains the
historical models. No external neural result is claimed.

## External partial-feature evaluation (12B extension) and documentary audit (12C)

The original Stagenet baseline JSON and all historical scores are retained. The
extended experiment is **exploratory**: the target split was already inspected in
the pilot, so it is not an untouched confirmatory test. The source dataset is
the original 1,450,702,315-byte JSON, SHA-256
`d690aae3ea0934d47f918ff090dc21e8d5d7d8ac7b2fa3e826d1aa44851b8faa`.
Keep it at `cache/external/stagenet/extracted/dataset.json`. No redistribution of
raw wallet metadata is required. The two-pass mapping corroborates reported
real positions internally; this is not independently verified cryptographic
proof. It uses the entire dataset for retrospective evaluation labels only.
The experiment fails if the inventory or chronological partitions differ from
the pilot (248,723 total rings; 170,986 internally corroborated; 96,121 train,
33,390 validation, 41,475 test). All partitions are block-disjoint, with
boundaries 1,107,497 and 1,116,926.

Run from the project root:

```bash
python -m pip install -r requirements.txt
python -m ruff check .
LOKY_MAX_CPU_COUNT=4 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -W error -m pytest -q
LOKY_MAX_CPU_COUNT=4 python -W error run.py stagenet-extended --seeds 1
LOKY_MAX_CPU_COUNT=4 python -W error run.py stagenet-extended --seeds 5
python -W error run.py documentary-summary
```

The one-source-seed run is an execution check; the specified five-source-seed
run uses the fixed paired seeds 1600–1604 in G0 and G1. Do not select the number
of seeds, generator, or reported methods after seeing the target metrics.
The extended file is `results/external/stagenet_extended_5.json`; it does not
overwrite the baseline or legacy experiments. It reproduces and checks the four
historical baselines (uniform, newest, position and age MAP).

- B4: a shared candidate MLP (one 16-unit tanh hidden layer; fixed 20 epochs,
  seed 42, Adam, ring cross-entropy), developed on target training rings.
- B5/B6: source-only, label-free likelihood estimators trained on G0/G1.
  Synthetic rings and reference decoys in block-age units fit a maximum
  32-bin pooled histogram model through 100 EM updates with pseudocounts.
  No source real-position labels are used. The transfer scores are averaged
  across the prespecified source seeds, with no target fitting or calibration.
  This is an age-only analogue of the full likelihood, not the original
  context-conditioned neural scorer.
- B7: fixed supervised HGB with 100 boosting iterations, 15 leaves and the
  same public feature set as the MLP. Both supervised models use a fixed
  temperature grid on validation only. HGB candidate logits are normalized
  within rings; they are not independently calibrated binary probabilities.
- B8: coverage by chronological partition and paired per-ring NLL differences
  against uniform and age MAP, with percentile bootstrap intervals over
  contiguous 720-block clusters. Intervals are exploratory, conditional on this
  sample and fitted model, do not account for wallet sampling or between-source
  uncertainty, and are suppressed below five clusters. No significance claims
  or multiple-comparison-adjusted hypothesis tests are made.

This dataset has ring size 11. Input ages are measured in blocks, not output
clock units. It lacks the complete historical output distribution and matched
reference decoy draws needed by the original neural posterior. The dataset
is a selected wallet export, not a census of Stagenet: incomplete labels and
selection may bias both coverage and performance. Do not interpret posterior
calibration as real mainnet calibration, spend recovery in modern 16-member
rings, or illicit-transaction detection. B4–B8 do not evaluate the full GNN,
Transformer or RAG architecture.

For 12C, `documentary-summary` audits the saved `wannacry_onchain.json`
inventory and writes `wannacry_documentary_summary.json`. If both source
exchange JSONs are present in `cache/external/monerovis/`, the audit also
checks their disjoint transaction sets against the existing evidence and
records their hashes and direction counts. Otherwise direction is explicitly
unavailable. The 19 located candidates comprise 16 exchange records and three
inferred consolidations, all associated with one documentary incident. This
does not verify illicit attribution and provides no negative AML labels,
calibration, ROC-AUC, PR-AUC, F1, sensitivity or specificity. Do not use the
modern fixed-size loader as if it described historical variable-ring eras.
The full external AML validation gate and independent mainnet spend validation
remain open; do not initiate expensive neural confirmation based on this
extension alone.

The requirements and project dependencies now explicitly list threadpoolctl
(already a scikit-learn dependency) and ijson. The historical uv.lock predates
these changes; if using uv rather than the pip procedure above, regenerate and
verify the lock separately under the target environment.

Stagenet relational follow-up: fixed historical boundaries 1107497/1116926; joint age-position histogram with up to 16 bins and unit pseudocount; target unlabeled EM with G1 reference seed 1700 (reference rows cycled to match target training count); age-only RingScorer with pooled decoy likelihood, 10 epochs, seed 42, Adam 0.003, batches 1024, 16384 sampled reference candidates per step; three consistency iterations. Bootstrap widths 360/720/1440 blocks, paired NLL versus uniform. Selection diagnostics compare median-age quantiles by verification status and split. No test-driven tuning or confirmatory claim. Synthetic reference mismatch remains a confounder; full relational neural encoder and AML classifier are not evaluated by this command.

## Frozen AML protocol (new profiles, stages 10/13/14)

The Stagenet experiments are exploratory negative evidence, not AML validation.
The historical mainnet segments and WannaCry existence checks do not provide AML labels.
Do not tune the new profiles after inspecting pilot or confirmatory AP. Pilot is a
technical gate only: both full-duration profiles must complete all nine models,
causal prefix checks, finite transfer AP and spend diagnostics; assess time and memory
before authorizing the full campaign. If a technical failure requires a change,
record the change and freeze a new protocol before running the confirmatory seeds.

- Pilot: replicate 900 (world seeds 2800/2801), both generators.
- Confirmation: replicates 1000–1019 (world seeds 3000–3039), both generators;
  paired within generator, common seed numbers across generators do not imply independent evidence.
- Primary endpoint: transfer average precision, on independent simulated test economy,
  all scored post-warmup split rows (split > 0). Training and validation are on the other economy.
- Four primary contrasts per generator: graph_only minus hgb, gnn_uniform,
  graph_uniform_consistency, graph_permuted. Eight tests total, two-sided exact
  paired sign-flip (assumes sign exchangeability), Holm familywise alpha .05.
  Report mean paired differences, wins and descriptive 95% paired bootstrap intervals.
- Secondary descriptive controls: graph_map, graph_frozen, graph_attention, graph_truth;
  recall at 1% FPR, ROC AUC, calibration and spend metrics. Truth is privileged,
  not a deployable method. No real AML claims. No claim of equivalence from non-rejection.
- Scientific gate: positive AP differences with Holm p < .05 against all four controls
  in both generators supports the specified graph-weighting hypothesis in simulation.
  Otherwise report the actual mixed/negative evidence; do not add seeds or select a
  new primary model post hoc. This gate is not a guarantee of journal acceptance.
- Causal means available after block publication; ring order within a block is used
  by the historical graph consistency algorithm, not a claim of mempool-time causality.
  The prefix gate checks block truncation, not arbitrary within-block permutation.
- No Transformer/RAG training in these profiles. Historical implementations retained
  for reproducibility; no historical results overwritten. Partial JSONL runs fail closed;
  archive incomplete files before rerunning. Do not combine results across code versions.

Commands (run pilot first, not the confirmation):

```sh
python -W error run.py all --profile confirmatory_pilot_g0
python -W error run.py all --profile confirmatory_pilot_g1
# Only after technical gate and explicit decision:
python -W error run.py all --profile confirmatory_g0
python -W error run.py all --profile confirmatory_g1
python -W error run.py confirmatory-summary
```
