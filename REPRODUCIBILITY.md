# Reproducing RingLens

This guide distinguishes the completed **reduced confirmatory study** from the earlier developmental and exploratory experiments retained in the repository. The primary findings concern simulated illicit-transaction ranking, not validated real-world AML or true-spend identification.

Commands assume the repository root and a Linux Bash shell. The review path begins with the supplied results; expensive reruns are optional and should use a separate working copy.

## 1. Requirements and installation

The recorded confirmation used Python 3.15.2, NumPy 2.5.5 and PyTorch 2.15.0+cu132 on Linux with CUDA. See the four confirmatory manifests for the recorded versions, device and duration and `ENVIRONMENT_pip_freeze.txt` for the author's package inventory. It is an environment record, not a portable lock file (its first line records Python). The package metadata declares Python ≥3.11, but not every combination of Python, dependency versions, operating system and GPU has been validated. CPU execution is possible for several audits; the full neural campaigns were performed on CUDA. Use a supported PyTorch wheel for the selected Python and platform.

```bash
git clone https://github.com/erickhdzd/RingLens.git
cd RingLens
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Reproduce the recorded CUDA environment if compatible with your GPU/driver:
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
python -m pip check
```

For a CPU-only Linux installation, replace the PyTorch installation line with:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

The CPU environment should not be assumed to reproduce GPU results bit for bit. Use platform-appropriate wheels if the recorded combination is unavailable. `requirements.txt` contains dependency constraints (including `ijson==3.6.0` and `threadpoolctl`), **not** an exact environment lock; PyTorch is deliberately installed first. `pyproject.toml` declares runtime dependencies including PyTorch. The historical lock and development requirements are not required for the canonical artifact.

```bash
python run.py info --profile confirmatory_g0
python -c "import torch, numpy; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), numpy.__version__)"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -W error -m pytest -q
# Optional lint check (ruff is a development tool):
python -m pip install ruff
python -m ruff check .
```

On CUDA the recorded PyTorch output is `2.15.0+cu132`, CUDA `13.2`, availability `True`. The test suite covers simulation, parsing, model/control execution, statistical routines, causal invariance and external audit utilities. Successful software tests are not evidence of real-world AML performance.

## 2. Integrity before execution

```bash
sha256sum -c SOURCE_RESULTS_SHA256SUMS.txt
```

Run this against the unmodified artifact. The manifest covers the source, configuration, documentation, recorded environment, historical outputs, aggregate results and five small snapshot JSON manifests; it is not a cryptographic signature or a list of every optional local file. The five separate NPZ files are covered by `MAINNET_NPZ_SHA256SUMS.txt` (section 5). A command that rewrites an output may change its checksum even if the scientific result is unchanged. Keep the release unchanged and run reproducibility experiments in a copy.

The previous data DOI `10.5281/zenodo.25211820` remains in original run manifests where it was recorded at execution time. The current data citation is `10.5281/zenodo.25367250`; the configuration and active CLI documentation use it. Historical result bytes must not be edited merely to update a DOI.

## 3. Verify the completed confirmation (no training or raw downloads)

The canonical archives contain:

| File in `results/` | Scope |
|---|---|
| `runs_confirmatory_g0.jsonl`, `runs_confirmatory_g1.jsonl` | 800 records each; all 20 replicate pairs and nine methods |
| `manifest_confirmatory_g0.json`, `manifest_confirmatory_g1.json` | configuration, environment, duration and row counts |
| `runs_confirmatory_pilot_g0.jsonl`, `runs_confirmatory_pilot_g1.jsonl` | 40 records each; one technical pilot per generator |
| `manifest_confirmatory_pilot_g0.json`, `manifest_confirmatory_pilot_g1.json` | pilot metadata |
| `confirmatory_summary.json` | eight planned paired AP contrasts, bootstrap intervals, wins, raw and Holm-adjusted p-values |

Regenerate the primary summary in a working copy:

```bash
python -W error run.py confirmatory-summary
```

The implementation rejects missing completion markers, duplicate/nonfinite transfer observations and unexpected model–replicate combinations. It enumerates the two-sided exact sign-flip statistic for each paired contrast and applies one Holm correction across all eight tests. No model is fitted. The following read-only check independently summarizes the archived records (the summary must be present):

```bash
python - <<'PY'
import json
from collections import Counter
from pathlib import Path
from statistics import mean

root = Path("results")
gates = []
for g in ("g0", "g1"):
    rows = [json.loads(line) for line in
            (root / f"runs_confirmatory_{g}.jsonl").read_text().splitlines()]
    counts = Counter(r["exp"] for r in rows)
    assert counts == {"data": 20, "causal_gate": 180, "main": 380, "spend": 220}
    transfer = [r for r in rows if r.get("exp") == "main"
                and r.get("setting") == "transfer"]
    assert len(transfer) == 180
    assert len({(r["seed"], r["variant"]) for r in transfer}) == 180
    for name in ("graph_only", "hgb"):
        ap = [r["pr_auc"] for r in transfer if r["variant"] == name]
        assert len(ap) == 20
        print(g, name, f"mean AP={mean(ap):.8f}")
    gates.extend(r for r in rows if r["exp"] == "causal_gate")
assert len(gates) == 360 and all(r["passed"] for r in gates)
print("Prefix checks:", len(gates),
      "model-transaction comparisons:", sum(r["n"] for r in gates),
      "max absolute logit difference:", max(r["max_abs_diff"] for r in gates))
summary = json.loads((root / "confirmatory_summary.json").read_text())
assert len(summary) == 8
assert all(r["mean_diff"] > 0 and r["holm_p"] < 0.05 for r in summary)
print("Wins:", sum(r["wins"] for r in summary), "/ 160")
for r in summary:
    print(r["generator"], r["baseline"], r["mean_diff"], r["ci95"], r["holm_p"])
PY
```

Expected rounded means (exact records are authoritative):

| Generator | graph_only | HGB | Mean difference | 95% paired bootstrap interval | Holm p (HGB contrast) |
|---|---:|---:|---:|---|---:|
| G0 | 0.27783230 | 0.23770100 | 0.04013130 | [0.02270918, 0.05680252] | 0.0006141663 |
| G1 | 0.25629521 | 0.21210683 | 0.04418838 | [0.03105095, 0.05755355] | 0.0000228882 |

All eight effects are positive; 151 of 160 paired comparisons favor graph_only. Across 360 prefix checks there are 19,957,968 model–transaction comparisons (not independent observations) and a maximum absolute logit difference of 3.814697265625e-6. Each 800-record store contains 20 data rows, 180 causal gates, 360 model-setting evaluations, 220 spend rows and 20 completion markers. The last two categories of `main` records (360 evaluations and 20 markers) explain the observed count of 380.

## 4. Re-run the frozen reduced protocol (optional computational reproduction)

Use a separate checkout/worktree and archive any existing confirmatory JSONL, manifest and summary files **outside** that working copy before starting from empty stores. Never delete the released evidence. Completed studies already exist in the archive, so rerunning commands on those stores skips completed replicates, rather than conducting new fits.

| Profile | Replicate IDs | World seed pairs | Recorded time |
|---|---|---|---:|
| `confirmatory_pilot_g0` | 900 | 2800/2801 | 11.7 min |
| `confirmatory_pilot_g1` | 900 | 2800/2801 | 13.2 min |
| `confirmatory_g0` | 1000–1019 | 3000–3039 | 261.6 min |
| `confirmatory_g1` | 1000–1019 | 3000–3039 | 290.5 min |

Times are taken from the saved run manifests, not promised runtimes. The two full campaigns sum to about 9.2 hours on the recorded hardware (excluding pilots and other experiments).

```bash
python -W error run.py all --profile confirmatory_pilot_g0
python -W error run.py all --profile confirmatory_pilot_g1
# Check that both pilots finished, their nine model results and block-prefix gates are valid,
# and that compute resources are sufficient before launching full campaigns.
python -W error run.py all --profile confirmatory_g0
python -W error run.py all --profile confirmatory_g1
python -W error run.py confirmatory-summary
```

The full experiments require no node or raw mainnet/Stagenet files. Do not override seed counts, change methods or tune configurations after inspecting the primary endpoint. The CLI rejects overrides for the new frozen profiles. The old `confirmatory` profile without a generator suffix is a developmental configuration, **not** the completed confirmatory campaign.

### Frozen analysis protocol

- G0 and G1 are related generators; both use independent training/test economies within each replicate, with common replicate identifiers across generators. Do not pool them as 40 independent samples from one population.
- Both use 36-day observation worlds, ring size 16 and common actor parameters. G1 uses seven additional warmup days and strict sampling. Simulated training/validation are chronological in the source economy (10%–60%, 60%–75%); the source temporal test is 75%–100%. The independent transfer economy uses scored post-warmup rows (split > 0).
- The nine methods are `hgb`, `gnn_uniform`, `graph_uniform_consistency`, `graph_only`, `graph_frozen`, `graph_map`, `graph_truth`, `graph_attention`, `graph_permuted`. Graph-only is the primary method. Truth is privileged; MAP uses known training spends; frozen pretraining has an extra optimization budget; attention is secondary.
- Primary endpoint: transfer AP (`pr_auc`). Four contrasts per generator: graph_only minus HGB, uniform GNN, uniform-with-consistency and rotated weights. The unit of analysis is the paired replicate. Exact two-sided sign-flip assumes sign exchangeability; Holm familywise alpha 0.05 across eight tests. Descriptive percentile paired bootstrap intervals use seed 42 and 10,000 resamples.
- Secondary outcomes: ROC AUC, temporal AP, empirical test-set recall at 1% FPR, calibration and spend diagnostics. The latter do not establish a deployable FPR threshold, mainnet calibration or capacity-feasible matching.
- The causal gate compares logits at a 60% block prefix with the identical prefix of the full test graph (max absolute tolerance 1e-3), with posterior closeness checks (atol/rtol 1e-5 for models that produce a posterior). Block-close causality is conditional on fixed fitted parameters, not mempool-time causality or proof under arbitrary within-block permutations.
- No Transformer or RAG training is part of these profiles. The historical implementation remains available for separate exploratory reproduction.

The primary decision rule was positive paired mean differences and Holm p < 0.05 for all eight specified contrasts. The archived campaigns meet that rule. This is new-seed confirmation within simulation, not externally preregistered or independent mainnet confirmation.

### Interruptions and determinism

The engine skips fully completed (experiment, replicate) pairs. It does **not** resume from the middle of a training epoch or individual model. For a frozen confirmatory profile, if rows exist for an unfinished replicate, the next invocation fails closed rather than silently mixing partial rows. Archive the partial result store and associated metadata before rerunning; preserve complete released runs separately. Do not delete rows or mark incomplete seeds complete. Inspect `results/errors.log` if present. Requesting deterministic PyTorch kernels and using fixed seeds does not guarantee identical results on other hardware or library versions. Differences must be evaluated and reported, not concealed by selecting seeds.

## 5. Mainnet snapshots and integrity

Data DOI: [10.5281/zenodo.25367250](https://doi.org/10.5281/zenodo.25367250). This is the five-window dataset, not the software DOI.

| First height | Last height (inclusive) | Blocks | Transactions | Cache basename |
|---:|---:|---:|---:|---|
| 3,400,000 | 3,402,159 | 2,160 | 81,813 | `chain_3400000_2160` |
| 3,500,000 | 3,502,159 | 2,160 | 81,148 | `chain_3500000_2160` |
| 3,600,000 | 3,602,159 | 2,160 | 75,912 | `chain_3600000_2160` |
| 3,700,000 | 3,702,159 | 2,160 | 74,288 | `chain_3700000_2160` |
| 3,824,520 | 3,826,679 | 2,160 | 85,253 | `chain_3824520_2160` |
| **Total** | | **10,800** | **398,414** | |

All five are modern 16-member-ring windows (883,797 rings in total). The last window contains 179,513 rings and is the historical reference segment in `[real]`. Its hash is recorded in `config.toml`; hashes for all five are recorded in `MAINNET_NPZ_SHA256SUMS.txt` and in the structural-audit code. The snapshots contain public chain features and reproducibly sampled reference decoys, not AML labels or known real spends.

Download the five NPZ and their accompanying JSON manifests from the cited version, retaining their names. Place them in `cache/` in the project root. The small JSON manifests are included in the source/result integrity manifest; do not replace them with metadata from a different extraction. Verify:

```bash
mkdir -p cache
# Copy the five downloaded NPZ files and matching JSON manifests into cache/ first.
sha256sum -c MAINNET_NPZ_SHA256SUMS.txt
```

Expected NPZ digests:

| File | SHA-256 |
|---|---|
| chain_3400000_2160.npz | `7dd64d86960ab645bb0fcf612fd8e6d71de877cf2652688bffde1642764e469b` |
| chain_3500000_2160.npz | `44eb55b845e88e791d60a354d54598a6b68850b352644806e0f24f921a37c0f3` |
| chain_3600000_2160.npz | `7f559ff6788203048f14398356d982e1b1e83fb1eef8f7dce9560c12bde47e34` |
| chain_3700000_2160.npz | `f88d318278ed860e0095f900c3c51a1e5ca765a87ed28d8a5c7c13e3579e1d6a` |
| chain_3824520_2160.npz | `3c30c7db61c53b3edaa18ca63fae6ad5d65b015d66046803d256c651a5369b96` |

No node is needed when using the deposited files. To reconstruct the windows instead, use a separate cache with a synchronized node:

```bash
for start in 3400000 3500000 3600000 3700000 3824520; do
  python run.py fetch --start "$start" --blocks 2160 --url http://127.0.0.1:18081
done
```

This generates new cache files and metadata. Compare arrays and data provenance if binary container bytes differ; only the deposited NPZ bytes are guaranteed to meet the listed hashes. Avoid overwriting the published snapshots during reconstruction.

## 6. External structural audit (12A)

```bash
python -W error run.py external --generator g0 --seeds 40
python -W error run.py external --generator g1 --seeds 40
```

These CPU-oriented audits use all five hash-verified snapshots, 40 three-day simulated windows per generator (G0 seeds 1200–1239, G1 seeds 1400–1439) and common bins derived from the reference window. No neural fitting, AML-label fitting or posterior adaptation is performed. Outputs are `results/external_fidelity_40.json` and `results/external_fidelity_g1_40.json`. `--seeds 1` is a smaller execution check (G1 pilot archived separately).

The ten real–real pairs and 200 simulated–real comparisons per generator are descriptive and dependent. Structural quantities include candidate reuse, unique internal in/out-degree, external candidate fraction, two-hop path counts (not unique ancestors), candidate edge multiplicity and marginal features; distances are PSI, KS and Wasserstein. G1 mitigates some discrepancies but does not establish equality of distributions or a faithful reconstruction of the hidden graph. Activity features excluded from the risk model remain in the fidelity audit. Three-day windows are not identical to 36-day training worlds. All five windows were used in development or reevaluation, not an untouched mainnet test.

The precomputed aggregate comparison is `results/RingLens_G0_G1_auditoria.json`; `results/RingLens_validacion_12A.json` retains the earlier diagnostic. For a read-only structural check:

```bash
python - <<'PY'
import json
from pathlib import Path
a = json.loads(Path("results/RingLens_G0_G1_auditoria.json").read_text())
for name, v in a["summary"].items():
    print(name, *(round(x, 6) for x in
          (v["G0"]["psi"]["median"], v["G1"]["psi"]["median"], v["real_max"]["psi"])))
PY
```

## 7. External Stagenet analysis (12B)

Source: ACK-J, [Monero-Dataset-Pipeline](https://github.com/ACK-J/Monero-Dataset-Pipeline), and the accompanying [research report](https://magicgrants.org/Monero-Tracing-Research). Obtain the original Stagenet wallet-export JSON from the provider, not the balanced/shuffled processed dataset or the misleading CSV export. Raw data are not redistributed in this artifact. Verify the following exact extracted file before running:

- Path: `cache/external/stagenet/extracted/dataset.json`
- Size: 1,450,702,315 bytes
- SHA-256: `d690aae3ea0934d47f918ff090dc21e8d5d7d8ac7b2fa3e826d1aa44851b8faa`

```bash
sha256sum cache/external/stagenet/extracted/dataset.json
LOKY_MAX_CPU_COUNT=4 python -W error run.py stagenet
LOKY_MAX_CPU_COUNT=4 python -W error run.py stagenet-extended --seeds 5
LOKY_MAX_CPU_COUNT=4 python -W error run.py stagenet-relational
```

The streaming parser internally corroborates reported true positions by matching output-key/key-image mappings. Private wallet metadata is used only for label construction/evaluation, never as model features. This is not independent cryptographic ownership verification. The dataset contains 248,723 11-member rings; 170,986 have internally corroborated positions. Chronological boundaries are heights 1,107,497 and 1,116,926; verified train/validation/test counts are 96,121 / 33,390 / 41,475. Two unlabelled and 77,735 unverified rings are excluded from scoring as labelled examples (unlabelled/public rings can be used in the relational controls).

The baseline, extended and relational output files are archived as `results/external/stagenet_baselines.json`, `stagenet_extended_5.json` and `stagenet_relational.json`. A one-source-seed extended run is available as an execution check (`--seeds 1`); the specified five-seed comparison uses matched G0/G1 seeds 1600–1604. Target-supervised MLP/HGB use public block age and within-ring position features, and temperature tuning on validation only. Source-only transfer uses age-only pooled histograms and EM (no source true positions or target fitting). Target relational controls use a synthetic G1 decoy reference, seed 1700, not a verified Stagenet decoy distribution; block-causal consistency excludes same-block and future rings. Retrospective consistency is transductive. Clustered NLL intervals are exploratory and conditional on the sampled wallets and fitted estimators.

On the previously inspected 41,475-ring test partition, uniform NLL = 2.397895; supervised shared MLP = 2.373719 and HGB = 2.384944. Source-only G0/G1 transfer NLL = 3.293376 / 2.775372. The target-adapted EM, neural and consistency variants also have worse NLL than uniform. These are partial-feature exploratory spend results, not an evaluation of the full neural AML classifier, mainnet 16-member-ring recovery or calibrated actual-spend probabilities. Report the adverse transfer findings as well as the modest supervised advantage.

## 8. Documentary audit (12C)

The public artifact retains the aggregate `results/external/wannacry_documentary_summary.json`, not a transaction-level attribution dataset. It lists 19/19 located candidates (16 documentary exchange records and three inferred consolidations) from one incident. Attribution is explicitly unverified; no negative AML labels or classification metrics exist. Inspecting the saved aggregate does not require a node.

Re-running the original audit requires separately obtaining the historical documentary source files, respecting their terms, and placing them in `cache/external/monerovis/` with these exact names:

- `wannashift.json`
- `xmr_to_bch_transactions_normalized.json`
- `wannacry_monero_tracing-main.zip` (containing `consolidation_txs.csv`)

With a synchronized local mainnet node, in a private working copy:

```bash
python -W error run.py documentary --url http://127.0.0.1:18081
python -W error run.py documentary-summary
```

The first writes `results/external/wannacry_onchain.json`, which is intentionally not part of the aggregate release. The second requires that file and checks direction counts against both exchange sources when present; otherwise direction is unavailable. Source hashes are recorded in the archived aggregate. The supplied aggregate can be inspected directly; complete raw-source reacquisition cannot be guaranteed by the software archive alone. Do not publish transaction-level predictions, treat existence as criminal attribution, or derive an AML test set from this one incident.

## 9. Historical experiments and figures (exploratory only)

The original `real`, `paper` and `smoke` runs, historical tables T0–T18 and figures F1–F10, and the legacy C1 tables/figure are preserved as historical output. These were not the frozen reduced campaigns and should not be pooled with them. The actual `runs_real.jsonl` and `runs_paper.jsonl` each contain 3,000 records. Some historical summaries predate later rows and code revisions; the archived raw stores and run manifests are the primary record.

| Command (in a separate working copy) | Purpose |
|---|---|
| `python run.py report --profile real` | Rebuild historical simulation tables/figures from stored historical JSONL using current reporting code; not a guarantee of byte-identical historical graphics. |
| `python run.py smoke` | Small engineering run; not a scientific result. |
| `python run.py all --profile paper` | Historical base generator experiments. |
| `python run.py all --profile real` | Historical 15-replicate protocol plus reference-window scoring. Not the primary study; requires the reference NPZ unless using a node. |
| `python run.py chain --profile real` | Historical reference-window distribution comparison and scoring, including transductive unlabeled adaptation. No real AML accuracy without independently verified labels. |
| `python run.py chain --mock` | Local stand-in node software test; not real evidence. |
| `python run.py explain --seed 0` | Historical analyst-report demonstration, not confirmatory evidence. |

Historical score files such as `results/chain_scores.csv` are private working outputs; do not add them to a public release. Historical real-chain C1/C2 outputs may be overwritten by `chain`. The historical known-spend side-information experiment is retrospective. Historical claims that all model features match mainnet or that the real-chain classifier is calibrated are not supported by the expanded evidence.

## 10. Reconstruct the principal manuscript figures from saved aggregates

The reduced manuscript's main quantitative plots are distinct from the historical F1–F10/C1 figures. The following read-only-input example reconstructs the two analytical plots from the archived primary comparison and structural summary. It writes new figure files to a separate folder; it reproduces the plotted values, not necessarily the manuscript's typesetting.

```bash
python - <<'PY'
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("paper_figures_rebuilt")
out.mkdir(exist_ok=True)
rows = json.loads(Path("results/confirmatory_summary.json").read_text())
fig, ax = plt.subplots(figsize=(8, 5))
for i, r in enumerate(rows):
    x = r["mean_diff"]
    lo, hi = r["ci95"]
    ax.errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt="o",
                color="tab:blue" if r["generator"] == "g0" else "tab:orange")
ax.set_yticks(range(len(rows)), [f'{r["generator"].upper()} | {r["baseline"]}' for r in rows])
ax.invert_yaxis()
ax.axvline(0, color="black", linestyle="--")
ax.set_xlabel("Mean paired transfer AP difference (95% bootstrap CI)")
fig.tight_layout()
fig.savefig(out / "paired_ap.png", dpi=300)
fig.savefig(out / "paired_ap.pdf")
plt.close(fig)

d = json.loads(Path("results/RingLens_G0_G1_auditoria.json").read_text())["summary"]
keys = ("candidate_reuse", "unique_indegree", "unique_outdegree",
        "external_fraction", "two_hop_paths", "candidate_multiplicity")
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, k in enumerate(keys):
    v = d[k]
    ax.scatter(v["G0"]["psi"]["median"], i-0.13, color="tab:blue", label="G0" if i == 0 else None)
    ax.scatter(v["G1"]["psi"]["median"], i+0.13, color="tab:orange", label="G1" if i == 0 else None)
    ax.scatter(v["real_max"]["psi"], i, color="black", marker="|", s=100,
               label="Max real–real" if i == 0 else None)
ax.set_yticks(range(len(keys)), [k.replace("_", " ") for k in keys])
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Population stability index (PSI)")
ax.legend()
fig.tight_layout()
fig.savefig(out / "structural_psi.png", dpi=300)
fig.savefig(out / "structural_psi.pdf")
plt.close(fig)
PY
```

## 11. Scope and interpretation

The graph weights are learned with a spend-label-free objective but the risk head is supervised on synthetic labels. They are not guaranteed calibrated posteriors or hard single-spend assignments. The expanded structural comparison and adverse external transfer results limit external validity. The manuscript's primary finding is the positive, aligned graph-weight contribution to independent-economy simulated AP in two related generators. No performance claim is made for identifying illicit real Monero transactions, inferring their true spends, attaching scores to people, or operational deployment.

Cite the software's version-specific DOI once the software release is deposited; cite the five-window data DOI independently. Do not substitute the data DOI for the software DOI. Keep historical manifests, checksums and original results unchanged except for an explicitly documented release-level integrity manifest refresh necessitated by intentional source/documentation edits.
