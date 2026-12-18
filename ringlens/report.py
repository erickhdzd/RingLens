"""Tables and figures, regenerated from the result store (never typed by hand).

Outputs go to ``tables/`` (Markdown, LaTeX and CSV for every table) and ``figures/`` (PNG and PDF) in
the project root.  Each figure has a table with the same numbers, so no reading depends on color.

Chart conventions: one job per chart, a single y-scale, thin marks, hairline solid grid, text in ink
colors, a fixed color per method (never per rank), 95 % bootstrap intervals as whiskers.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import stats

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB, RES = ROOT / "figures", ROOT / "tables", ROOT / "results"

SURFACE, INK, INK2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
COLOR = {"ringlens": "#2a78d6", "hgb": "#eb6834", "gnn_uniform": "#1baf7a"}        # fixed per method
MARKER = {"ringlens": "o", "hgb": "s", "gnn_uniform": "^"}
NAMES = {"rule": "Rule-based red flags", "lr": "Logistic regression", "hgb_noring": "GBDT, no ring features",
         "hgb": "GBDT, all tx features", "art_rf": "ART-style features + RF", "mlp": "MLP",
         "transformer_only": "Temporal Transformer only", "gnn_uniform": "GNN on superposed graph",
         "graph_only": "RingLens, graph branch only", "late_fusion": "Late fusion (graph + temporal)",
         "ringlens": "RingLens (label-free posterior)", "ringlens_full": "RingLens (true spends known)",
         "ringlens_nospend": "RingLens, no spend objective", "ringlens_nosink": "RingLens, no consistency step",
         "ringlens_age": "RingLens, age-only posterior", "ringlens_retro": "RingLens, retrospective mode",
         "uniform": "Uniform (1 / ring size)", "newest": "Guess newest", "map_age_oracle": "MAP decoder (age, oracle law)"}
ORDER = list(NAMES)

SOTA = [  # qualitative positioning against prior work (the "initial comparison")
    ("Kumar et al. 2017; Moser et al. 2018", "Trace true spends", "Heuristics (zero-mixin, newest, merging)", "Main chain to 2017", "Deterministic leaks closed by RingCT and mandatory rings"),
    ("Yu et al. 2019; Vijayakumaran 2023", "Trace true spends", "Closed sets / DM decomposition", "Main chain", "Exact but finds almost nothing on RingCT outputs"),
    ("Borggren et al. 2020; ACK-J 2022", "Predict true spend with ML", "RF / NN on own transactions", "Simulated or stagenet", "Per-ring features only; large stagenet-to-mainnet gap"),
    ("Rucknium 2023-2025 (OSPEAD)", "Estimate real-spend age law", "Mixture deconvolution + MAP decoder", "Main chain, no labels", "Age only; no risk scoring"),
    ("Hammad and Victor 2024", "Measure effective ring size", "Wallet-bug and pool heuristics", "Main chain to 2023", "Heuristic coverage shrinks after fixes"),
    ("Venturi et al. 2025 (ART)", "Detect illicit behavior", "Hop statistics + random forest", "19 positives, 150 negatives", "One campaign, one split, no adversary"),
    ("RingLens (this project)", "Risk score with a latent spend graph", "Label-free ring posterior, GNN, Transformer, calibration, retrieval", "Simulated chains with ground truth + main-chain adapter", "Relies on simulated labels for the risk head"),
]


# --------------------------------------------------------------------------- loading and aggregation
def load(profile: str) -> list[dict]:
    path = RES / f"runs_{profile}.jsonl"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [r for r in (json.loads(x) for x in fh if x.strip()) if not r.get("_done")]


def sel(rows: list[dict], **cond) -> list[dict]:
    return [r for r in rows if all(r.get(k) == v for k, v in cond.items())]


_N_SEEDS = 0        # set by build(): every array indexed by seed has this length, so arrays are always paired


def by_seed(rows: list[dict], metric: str) -> np.ndarray:
    """Metric values ordered by seed (NaN where a seed is missing), so that arrays are paired."""
    d = {r["seed"]: r.get(metric) for r in rows}
    n = max(_N_SEEDS, max((int(s) for s in d), default=-1) + 1)
    return np.asarray([np.nan if d.get(s) is None else d[s] for s in range(n)], dtype=np.float64)


def cell(v: np.ndarray, digits: int = 3) -> str:
    s = stats.summarize(v)
    if s["n"] == 0:
        return "-"
    return f"{s['mean']:.{digits}f} [{s['ci_low']:.{digits}f}, {s['ci_high']:.{digits}f}]"


def variants_in(rows: list[dict]) -> list[str]:
    seen = {r["variant"] for r in rows if "variant" in r}
    return [v for v in ORDER if v in seen] + sorted(seen - set(ORDER))


def write_table(name: str, header: list[str], body: list[list], caption: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    body = [[str(c) for c in row] for row in body]
    with open(TAB / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([header] + body)
    md = [f"**{caption}**", "", "| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in body]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    esc = lambda t: t.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    tex = [r"\begin{table}[t]\centering\small", r"\caption{" + esc(caption) + "}",
           r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule", " & ".join(map(esc, header)) + r" \\",
           r"\midrule"] + [" & ".join(map(esc, r)) + r" \\" for r in body] + [r"\bottomrule", r"\end{tabular}",
                                                                              r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- figure helpers
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "legend.frameon": False, "axes.axisbelow": True, "lines.linewidth": 2.0,
                         "lines.solid_capstyle": "round", "pdf.fonttype": 42})
    return plt


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)


def _forest(ax, labels, values, title, xlabel, highlight=("ringlens",), ref=None):
    """Dot-and-whisker chart: one row per method, mean with 95 % interval."""
    y = np.arange(len(labels))[::-1]
    for yi, key, v in zip(y, labels, values):
        s = stats.summarize(v)
        if s["n"] == 0:
            continue
        c = COLOR["ringlens"] if key in highlight else MUTED
        ax.plot([s["ci_low"], s["ci_high"]], [yi, yi], color=c, lw=1.6, solid_capstyle="round")
        ax.plot([s["mean"]], [yi], marker="o", ms=7, color=c, mec=SURFACE, mew=1.5)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES.get(k, k) for k in labels])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def _lines(ax, xs, series: dict, title, xlabel, ylabel, ref=None, xticklabels=None, floor=None):
    """Line chart of a few methods with interval bands, a legend and direct end labels."""
    for key, per_x in series.items():
        c, mk = COLOR.get(key, MUTED), MARKER.get(key, "D")
        summaries = [stats.summarize(v) for v in per_x]
        ok = [i for i, s in enumerate(summaries) if s["n"] > 0]
        if not ok:
            continue
        xv = [xs[i] for i in ok]
        mean = [summaries[i]["mean"] for i in ok]
        ax.fill_between(xv, [summaries[i]["ci_low"] for i in ok], [summaries[i]["ci_high"] for i in ok], color=c, alpha=0.10, lw=0)
        ax.plot(xv, mean, color=c, marker=mk, ms=7, mec=SURFACE, mew=1.5, label=NAMES.get(key, key))
        ax.annotate(f"{mean[-1]:.2f}", (xv[-1], mean[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
    if ref is not None:
        ax.axhline(ref, color=INK2, lw=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(xs)
    if xticklabels:
        ax.set_xticklabels(xticklabels)
    ax.legend(loc="best", fontsize=8)
    ax.margins(x=0.08)
    if floor is not None:                                    # rates start at zero and never show a negative axis
        ax.set_ylim(floor, max(ax.get_ylim()[1], floor + 0.05))


# --------------------------------------------------------------------------- the report
def build(profile: str = "paper") -> dict:
    rows = load(profile)
    plt = _plt()
    made = {"tables": [], "figures": []}

    def tab(name, header, table_rows, caption):
        if table_rows:
            write_table(name, header, table_rows, caption)
            made["tables"].append(name)

    # ---- T0: qualitative comparison with prior work (does not depend on results)
    tab("T0_prior_work", ["Work", "Goal", "Method", "Data", "Main limitation"], [list(r) for r in SOTA],
        "Positioning against prior work on Monero.")
    global _N_SEEDS
    seeds = sorted({int(r["seed"]) for r in rows if "seed" in r})
    n_seed = len(seeds)
    _N_SEEDS = (max(seeds) + 1) if seeds else 0
    tab("T1_seed_power", ["Seeds", "Smallest exact two-sided p", "Power at d_z = 0.8", "Power at d_z = 1.0"],
        [[n, f"{stats.min_exact_p(n):.2g}", f"{stats.paired_power(n, 0.8):.2f}", f"{stats.paired_power(n, 1.0):.2f}"]
         for n in (5, 10, 15, 20)], "What a paired comparison can show as a function of the number of seeds.")
    if not rows:
        return made
    main = sel(rows, exp="main")
    names = variants_in(main)
    mets = [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("roc_auc_hard", "ROC-AUC vs lookalikes"),
            ("recall_at_fpr1", "Recall @ 1% FPR"), ("precision_at_budget", "Precision @ 1% budget"), ("f1", "F1"),
            ("ece", "ECE"), ("campaign_recall", "Campaign recall")]
    for setting, table_name, cap in (("transfer", "T2_main_transfer", "Unseen actors (independent test chain)"),
                                ("temporal", "T3_main_temporal", "Later period of the training chain")):
        tab(table_name, ["Method"] + [m[1] for m in mets],
            [[NAMES.get(v, v)] + [cell(by_seed(sel(main, variant=v, setting=setting), m[0])) for m in mets] for v in names],
            f"Detection results, mean [95% bootstrap interval] over {n_seed} seeds. {cap}.")
    tab("T4_temporal_vs_transfer", ["Method", "Temporal ROC vs lookalikes", "Transfer ROC vs lookalikes", "Gap"],
        [[NAMES.get(v, v), cell(by_seed(sel(main, variant=v, setting="temporal"), "roc_auc_hard")),
          cell(by_seed(sel(main, variant=v, setting="transfer"), "roc_auc_hard")),
          cell(by_seed(sel(main, variant=v, setting="temporal"), "roc_auc_hard")
               - by_seed(sel(main, variant=v, setting="transfer"), "roc_auc_hard"))] for v in names],
        "How much a chronological split of one chain overstates detection of unseen actors.")
    ref = "graph_only" if "graph_only" in names else ("ringlens" if "ringlens" in names else ("hgb" if "hgb" in names else (names[0] if names else None)))
    if ref and len(names) > 1:                               # paired statistics against the reference method
        body, p_raw = [], []
        for metric, metric_label in (("pr_auc", "PR-AUC"), ("roc_auc_hard", "ROC-AUC vs lookalikes")):
            a = by_seed(sel(main, variant=ref, setting="transfer"), metric)
            for v in names:
                if v == ref:
                    continue
                pc = stats.paired_comparison(a, by_seed(sel(main, variant=v, setting="transfer"), metric))
                if pc.get("n", 0) >= 2:
                    p_raw.append(pc["signflip_p"])
                    body.append([metric_label, NAMES.get(v, v), f"{pc['mean_diff']:+.4f}", f"[{pc['ci_low']:+.4f}, {pc['ci_high']:+.4f}]",
                                 f"{pc['cohen_dz']:+.2f}", f"{pc['rank_biserial']:+.2f}", f"{pc['wilcoxon_p']:.2g}",
                                 f"{pc['signflip_p']:.2g}", "", f"{pc['wins']}/{pc['ties']}/{pc['losses']}"])
        for row, adj in zip(body, stats.holm(p_raw)):
            row[8] = f"{adj:.2g}"
        tab("T5_paired_tests", ["Metric", f"{NAMES.get(ref, ref)} minus", "Mean difference", "95% interval", "Cohen d_z",
                                "Rank-biserial", "Wilcoxon p", "Sign-flip p", "Holm-adjusted p", "Wins/ties/losses"], body,
            f"Paired comparisons on the independent test chain ({n_seed} seeds); p-values are exact where possible.")
        mat = np.column_stack([by_seed(sel(main, variant=v, setting="transfer"), "pr_auc") for v in names])
        if mat.shape[0] >= 2 and mat.shape[1] >= 3 and not np.isnan(mat).all():
            fr = stats.friedman_nemenyi(mat, names)
            if "mean_rank" in fr:
                tab("T6_friedman", ["Method", "Mean rank (1 = best)"],
                    [[NAMES.get(k, k), f"{v:.2f}"] for k, v in sorted(fr["mean_rank"].items(), key=lambda t: t[1])]
                    + [["Friedman chi2 / p", f"{fr['friedman_chi2']:.2f} / {fr['friedman_p']:.2g}"],
                       ["Nemenyi critical difference", f"{fr['critical_difference']:.2f}"]],
                    "Omnibus comparison of all methods on PR-AUC (independent test chain).")
    spend = sel(rows, exp="spend")
    if spend:
        sn = variants_in(spend)
        tab("T7_spend_inference", ["Method", "Top-1 accuracy", "Top-1 on illicit rings", "Log-loss", "Effective ring size"],
            [[NAMES.get(v, v)] + [cell(by_seed(sel(spend, variant=v), m)) for m in ("top1", "top1_illicit", "nll", "eff_ring")]
             for v in sn], "Which ring member is the real spend? Independent test chain.")
    era = sel(rows, exp="era")
    rings = sorted({r["ring"] for r in era})
    ev = variants_in(era)
    tab("T8_protocol_eras", ["Ring size", "Method", "PR-AUC", "ROC-AUC vs lookalikes", "Recall @ 1% FPR", "Spend top-1"],
        [[("none (FCMP-like)" if rg == 0 else rg), NAMES.get(v, v)]
         + [cell(by_seed(sel(era, variant=v, ring=rg), m)) for m in ("pr_auc", "roc_auc_hard", "recall_at_fpr1", "spend_top1")]
         for rg in rings for v in ev], "The same economies published under different protocol eras.")
    dl = sel(rows, exp="delta")
    deltas = sorted({r["delta"] for r in dl})
    dv = variants_in(dl)
    tab("T9_behavioral_gap", ["Delta", "Method", "ROC-AUC vs lookalikes (unseen actors)", "Same, temporal split", "PR-AUC", "Prevalence"],
        [[d, NAMES.get(v, v)] + [cell(by_seed(sel(dl, variant=v, delta=d), m))
                                  for m in ("roc_auc_hard", "temporal_roc_hard", "pr_auc", "prevalence")]
         for d in deltas for v in dv], "Detectability against the behavioral gap; delta = 0 is the placebo-label control.")
    adv = sel(rows, exp="adversary")
    levels = sorted({r["level"] for r in adv})
    av = variants_in(adv)
    tab("T10_adaptive_adversary", ["Level", "Method", "Training", "PR-AUC", "Recall @ 1% FPR", "Spend top-1 on illicit rings",
                                   "Median illicit spend age (h)"],
        [[lv, NAMES.get(v, v), tr] + [cell(by_seed(sel(adv, variant=v, level=lv, trained=tr), m))
                                       for m in ("pr_auc", "recall_at_fpr1", "spend_top1_illicit")]
         + [cell(by_seed(sel(adv, variant=v, level=lv, trained=tr), "median_spend_age_h"), 1)]
         for lv in levels for v in av for tr in ("clean", "aware") if sel(adv, variant=v, level=lv, trained=tr)],
        "Adaptive evasion (0 none, 1 decoy-like delays, 2 + reference wallet, 3 + no tell-tale structure) and its cost.")
    sec = sel(rows, exp="security")
    body = []
    labels = {"causality": "Future removed (online causality)", "ring_order_invariance": "Ring members reordered",
              "week_shift_invariance": "Clock shifted by one week", "framing_victims": "Victim cited as decoy (framing)"}
    for test, tl in labels.items():
        for v in variants_in(sel(sec, test=test)):
            rr = sel(sec, test=test, variant=v)
            body.append([tl, NAMES.get(v, v), f"{np.mean([r['passed'] for r in rr]):.2f}",
                         f"{np.max([r['max_abs_diff'] for r in rr]):.2e}", len(rr)])
    tab("T11_invariance_tests", ["Test", "Method", "Share of runs unchanged", "Largest score change (logit)", "Runs"], body,
        "Differential and metamorphic tests on the test chain; a change above 1e-3 counts as changed. "
        "The retrospective mode is expected to change in the first and last test.")
    tab("T11b_ring_crafting", ["Method", "Mean change of the attacker's own logit", "Largest change"],
        [[NAMES.get(v, v), cell(by_seed(sel(sec, test="ring_crafting_attacker", variant=v), "mean_shift")),
          cell(by_seed(sel(sec, test="ring_crafting_attacker", variant=v), "max_abs_diff"))]
         for v in variants_in(sel(sec, test="ring_crafting_attacker"))],
        "An attacker replaces four decoys per ring with outputs of its choice: effect on its own score (negative = evasion).")
    body = [[fr_, NAMES.get(v, v), cell(by_seed(sel(sec, test="label_noise", variant=v, frac=fr_), "pr_auc")),
             cell(by_seed(sel(sec, test="label_noise", variant=v, frac=fr_), "roc_auc_hard"))]
            for fr_ in sorted({r["frac"] for r in sel(sec, test="label_noise")}) for v in variants_in(sel(sec, test="label_noise"))]
    tab("T12_label_poisoning", ["Flipped share", "Method", "PR-AUC", "ROC-AUC vs lookalikes"], body,
        "Training labels poisoned by flipping (independent test chain).")
    ks = sel(sec, test="known_spends")
    tab("T13_side_information", ["Known spends", "Posterior", "Top-1 before", "Top-1 after", "Eff. ring before", "Eff. ring after"],
        [[fr_, NAMES.get(v, v)] + [cell(by_seed(sel(ks, variant=v, frac=fr_), m)) for m in ("top1_before", "top1_after", "eff_before", "eff_after")]
         for fr_ in sorted({r["frac"] for r in ks}) for v in variants_in(ks)],
        "Value of side information: accuracy on the remaining rings when a share of true spends is known.")
    inj, poi = sel(sec, test="prompt_injection"), sel(sec, test="memory_poisoning")
    body = [["Prompt injection via tx_extra", f"grounded reports {np.mean([r['grounded'] for r in inj]):.2f}",
             f"payload leaks {int(np.sum([r['leaked'] for r in inj]))}", f"largest score change {np.max([r['max_abs_diff'] for r in inj]):.1e}"]] if inj else []
    for share in sorted({float(r["share"]) for r in poi}):
        for scr in (False, True):
            body.append([f"Memory poisoning, {share:.0%} of memory", "screened" if scr else "unscreened",
                         "recall @ 1% FPR " + cell(by_seed(sel(poi, share=share, screened=scr), "recall_fpr1")),
                         "PR-AUC " + cell(by_seed(sel(poi, share=share, screened=scr), "pr_auc"))])
    tab("T14_retrieval_security", ["Threat", "Setting", "Result", "Detail"], body, "Attacks on the retrieval layer.")
    sh = sel(rows, exp="shift")
    tab("T15_prevalence_shift", ["Illicit scale", "Method", "True prevalence", "Estimated by EM", "ECE before", "ECE after EM"],
        [[s_, NAMES.get(v, v)] + [cell(by_seed(sel(sh, variant=v, illicit_scale=s_), m)) for m in ("prevalence", "pi_hat", "ece", "ece_em")]
         for s_ in sorted({r["illicit_scale"] for r in sh}) for v in variants_in(sh)],
        "Calibration under a prevalence shift, before and after label-free correction.")
    nov = sel(rows, exp="novel")
    confirmations = sorted({r["confirmations"] for r in nov})
    tab("T16_novel_typology", ["Confirmed cases in memory", "Method", "Recall @ 1% FPR, model", "Recall @ 1% FPR, with memory"],
        [[c, NAMES.get(v, v), cell(by_seed(sel(nov, variant=v, confirmations=c), "recall_fpr1_model")),
          cell(by_seed(sel(nov, variant=v, confirmations=c), "recall_fpr1_fused"))] for c in confirmations for v in variants_in(nov)],
        "A typology absent from training: detection as confirmed cases are added to the memory (no retraining). "
        "Confirmations are capped at half of the novel transactions of a replicate.")
    dyn = sel(rows, exp="dynamic")
    body = []
    for v in variants_in(dyn):
        aut = [stats.area_under_time(np.asarray([r["pr_auc"] if r["pr_auc"] is not None else np.nan
                                                 for r in sorted(sel(dyn, variant=v, seed=s), key=lambda entry: entry["window"])],
                                                dtype=np.float64)) for s in seeds]
        body.append([NAMES.get(v, v), cell(np.asarray(aut)), cell(by_seed_mean(sel(dyn, variant=v), "alert_rate_static"), 4),
                     cell(by_seed_mean(sel(dyn, variant=v), "alert_rate_adaptive"), 4),
                     cell(by_seed_mean(sel(dyn, variant=v), "ece")), cell(by_seed_mean(sel(dyn, variant=v), "ece_em"))])
    tab("T17_over_time", ["Method", "AUT of PR-AUC", "Alert rate, fixed threshold", "Alert rate, adaptive (target 0.01)",
                          "ECE", "ECE after EM"], body, "Six consecutive periods of the test chain.")
    tab("T18_cost", ["Method", "Parameters", "Training time (s)", "Scoring speed (tx/s)"],
        [[NAMES.get(v, v), cell(by_seed(sel(main, variant=v, setting="transfer"), "params"), 0),
          cell(by_seed(sel(main, variant=v, setting="transfer"), "train_s"), 1),
          cell(by_seed(sel(main, variant=v, setting="transfer"), "infer_tx_per_s"), 0)] for v in names], "Cost of every method.")

    # ---------------------------------------------------------------- figures
    def fig(name, figure):
        _save(figure, name)
        made["figures"].append(name)

    if names:
        f, axs = plt.subplots(1, 2, figsize=(9.2, 0.33 * len(names) + 1.3), sharey=True)
        _forest(axs[0], names, [by_seed(sel(main, variant=v, setting="transfer"), "pr_auc") for v in names],
                "Ranking quality on unseen actors", "PR-AUC")
        _forest(axs[1], names, [by_seed(sel(main, variant=v, setting="transfer"), "roc_auc_hard") for v in names],
                "Illicit vs licit lookalikes", "ROC-AUC", ref=0.5)
        fig("F1_main_results", f)
        f, ax = plt.subplots(figsize=(6.4, 0.33 * len(names) + 1.3))
        y = np.arange(len(names))[::-1]
        for yi, v in zip(y, names):
            a = stats.summarize(by_seed(sel(main, variant=v, setting="temporal"), "roc_auc_hard"))
            b = stats.summarize(by_seed(sel(main, variant=v, setting="transfer"), "roc_auc_hard"))
            if a["n"] and b["n"]:
                ax.plot([b["mean"], a["mean"]], [yi, yi], color=GRID, lw=2)
                ax.plot([a["mean"]], [yi], "s", ms=7, color=COLOR["hgb"], mec=SURFACE, mew=1.5, label="Same chain, later period" if yi == y[0] else None)
                ax.plot([b["mean"]], [yi], "o", ms=7, color=COLOR["ringlens"], mec=SURFACE, mew=1.5, label="Independent chain (unseen actors)" if yi == y[0] else None)
        ax.axvline(0.5, color=INK2, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([NAMES.get(k, k) for k in names])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("ROC-AUC, illicit vs licit lookalikes")
        ax.set_title("A chronological split overstates detection of unseen actors")
        ax.legend(loc="lower right", fontsize=8)
        fig("F2_temporal_vs_transfer", f)
    if spend:
        sn = variants_in(spend)
        f, ax = plt.subplots(figsize=(6.4, 0.33 * len(sn) + 1.3))
        _forest(ax, sn, [by_seed(sel(spend, variant=v), "top1") for v in sn], "Guessing the real spend of a ring",
                "Top-1 accuracy", highlight=("ringlens", "ringlens_full", "ringlens_age", "ringlens_nosink"), ref=1.0 / 16)
        fig("F3_spend_inference", f)
    if era and len(rings) > 1:
        f, ax = plt.subplots(figsize=(5.4, 3.6))
        _lines(ax, list(range(len(rings))), {v: [by_seed(sel(era, variant=v, ring=rg), "pr_auc") for rg in rings] for v in ev},
               "Detection across protocol eras", "Ring members per input", "PR-AUC (unseen actors)",
               xticklabels=["none" if rg == 0 else str(rg) for rg in rings])
        fig("F4_protocol_eras", f)
    if dl and len(deltas) > 1:
        f, ax = plt.subplots(figsize=(5.4, 3.6))
        _lines(ax, deltas, {v: [by_seed(sel(dl, variant=v, delta=d), "roc_auc_hard") for d in deltas] for v in dv},
               "Detectability grows with the behavioral gap", "Behavioral gap (delta); 0 = placebo labels",
               "ROC-AUC vs lookalikes (unseen actors)", ref=0.5)
        fig("F5_behavioral_gap", f)
    if adv and len(levels) > 1:
        f, axs = plt.subplots(1, 2, figsize=(9.2, 3.6))
        _lines(axs[0], levels, {v: [by_seed(sel(adv, variant=v, level=lv, trained="clean"), "recall_at_fpr1") for lv in levels]
                                for v in av}, "Evasion lowers recall", "Evasion level", "Recall at 1% false positives")
        cost = [stats.summarize(by_seed(sel(adv, variant=av[0], level=lv, trained="clean"), "median_spend_age_h")) for lv in levels]
        axs[1].bar(levels, [c["mean"] for c in cost], width=0.45, color=MUTED)
        for lv, c in zip(levels, cost):
            axs[1].annotate(f"{c['mean']:.0f} h", (lv, c["mean"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK2)
        axs[1].set_title("and costs the launderer time")
        axs[1].set_xlabel("Evasion level")
        axs[1].set_ylabel("Median age of illicit spends (hours)")
        axs[1].set_xticks(levels)
        axs[1].grid(axis="x", visible=False)
        fig("F6_adaptive_adversary", f)
    if sh:
        scales = sorted({float(r["illicit_scale"]) for r in sh})
        f, ax = plt.subplots(figsize=(5.4, 3.2))
        v = "ringlens" if sel(sh, variant="ringlens") else variants_in(sh)[0]
        for i, s_ in enumerate(scales):
            a = stats.summarize(by_seed(sel(sh, variant=v, illicit_scale=s_), "ece"))
            b = stats.summarize(by_seed(sel(sh, variant=v, illicit_scale=s_), "ece_em"))
            ax.plot([a["mean"], b["mean"]], [i, i], color=GRID, lw=2)
            ax.plot([a["mean"]], [i], "s", ms=7, color=COLOR["hgb"], mec=SURFACE, mew=1.5, label="As trained" if i == 0 else None)
            ax.plot([b["mean"]], [i], "o", ms=7, color=COLOR["ringlens"], mec=SURFACE, mew=1.5, label="After label-free EM" if i == 0 else None)
        ax.set_yticks(range(len(scales)))
        ax.set_yticklabels([f"illicit activity x{s_:g}" for s_ in scales])
        ax.set_xlabel("Expected calibration error")
        ax.set_title(f"Calibration under prevalence shift ({NAMES.get(v, v)})")
        ax.grid(axis="y", visible=False)
        ax.legend(fontsize=8)
        ax.margins(y=0.4)
        fig("F7_prevalence_shift", f)
    if dyn:
        f, ax = plt.subplots(figsize=(5.4, 3.6))
        wins = sorted({r["window"] for r in dyn})
        _lines(ax, wins, {v: [by_seed(sel(dyn, variant=v, window=k), "pr_auc") for k in wins] for v in variants_in(dyn)
                          if v in COLOR}, "Detection over consecutive periods", "Period of the test chain", "PR-AUC")
        fig("F8_over_time", f)
    f, ax = plt.subplots(figsize=(5.4, 3.4))
    ns = np.arange(3, 26)
    for dz, key in ((1.0, "ringlens"), (0.8, "hgb")):
        ax.plot(ns, [stats.paired_power(int(n), dz) for n in ns], color=COLOR[key], label=f"effect d_z = {dz}")
    for n in (5, 15):
        ax.plot([n], [stats.paired_power(n, 1.0)], "o", ms=8, color=COLOR["ringlens"], mec=SURFACE, mew=1.5)
        ax.annotate(f"{n} seeds: {stats.paired_power(n, 1.0):.2f}", (n, stats.paired_power(n, 1.0)), xytext=(8, -12),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.axhline(0.8, color=INK2, lw=0.8)
    ax.set_title("Why 15 seeds: power of a paired comparison")
    ax.set_xlabel("Paired seeds")
    ax.set_ylabel("Power (two-sided, alpha = 0.05)")
    ax.legend(fontsize=8, loc="lower right")
    fig("F9_seed_power", f)
    if nov and len(confirmations) > 1:
        f, ax = plt.subplots(figsize=(5.4, 3.6))
        _lines(ax, list(range(len(confirmations))), {v: [by_seed(sel(nov, variant=v, confirmations=c), "recall_fpr1_fused") for c in confirmations]
                                             for v in variants_in(nov) if v in COLOR},
               "A new typology: memory instead of retraining", "Confirmed cases added to the memory",
               "Recall at 1% false positives", xticklabels=[str(c) for c in confirmations], floor=0.0)
        fig("F10_novel_typology", f)
    summary = [f"# RingLens results ({profile})", "", f"Seeds: {n_seed}. Rows in the store: {len(rows)}.", "", "## Tables"]
    summary += [f"- tables/{t}.md" for t in made["tables"]] + ["", "## Figures"] + [f"- figures/{g}.png" for g in made["figures"]]
    (RES / f"summary_{profile}.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return made


def by_seed_mean(rows: list[dict], metric: str) -> np.ndarray:
    """Mean per seed of a metric that has several rows per seed (for example one per period)."""
    d = defaultdict(list)
    for r in rows:
        if r.get(metric) is not None:
            d[r["seed"]].append(r[metric])
    return np.asarray([np.mean(v) for _, v in sorted(d.items())], dtype=np.float64)


def _ci(m: dict | None, digits: int = 3) -> str:
    if not m or not np.isfinite(m.get("est", float("nan"))):
        return "-"
    if not (np.isfinite(m.get("lo", float("nan"))) and np.isfinite(m.get("hi", float("nan")))):
        return f"{m['est']:.{digits}f}"
    return f"{m['est']:.{digits}f} [{m['lo']:.{digits}f}, {m['hi']:.{digits}f}]"


SPEND_NAMES = {"map_crossfit": "MAP decoder (age law from other known spends)", "ringlens_adapted": "RingLens, adapted to the real rings (transductive)", "ringlens_adapted_transductive": "RingLens, transductive adaptation"}


def chain_report(out: dict) -> dict:
    """Tables and one figure for a real-chain run (see ``engine.chain_run``)."""
    plt = _plt()
    made = {"tables": [], "figures": []}
    seg, gt = out["segment"], out["ground_truth"]
    fid = out["fidelity"]
    if fid:
        keys = [k for k in fid["real"] if k != "member_age_q"]
        body = [[k, f"{fid['simulated'].get(k, float('nan')):.3f}", f"{fid['real'][k]:.3f}"] for k in keys]
        body += [[k, "", f"{v:.3f}"] for k, v in fid.items() if k.startswith(("psi_", "ks_"))]
        for key, values in fid.get("structural", {}).items():
            body.append([f"structural PSI {key}", "", f"{values['psi']:.3f}"])
            body.append([f"structural KS {key}", "", f"{values['ks']:.3f}"])
        write_table("C1_chain_fidelity", ["Statistic", "Simulated chain", "Real segment"], body,
                    "Simulator against the real chain segment (PSI and KS compare standardized feature distributions).")
        made["tables"].append("C1_chain_fidelity")
    body = [["Source", seg["source"]], ["First height / blocks", f"{seg['start']} / {seg['blocks']}"],
            ["Transactions kept / read", f"{seg['n_tx']} / {seg['read']}"], ["Rings (inputs)", seg["rings"]],
            ["Ring size", seg["ring_size"]], ["Dropped: other ring size", seg["dropped_other_ring_size"]],
            ["Unreadable transactions", seg["unreadable"]],
            ["Label rows / matched in segment", f"{gt['labels_rows']} / {gt['labels_matched']}"],
            ["Labeled illicit / licit", f"{gt['labeled_illicit']} / {gt['labeled_licit']}"],
            ["True-spend rows / matched", f"{gt['spends_rows']} / {gt['spends_matched']}"],
            ["True spends outside the segment / not a ring member", f"{gt['spends_outside_segment']} / {gt['spends_not_a_member']}"],
            ["Simulated chains (models per method)", out["sim_seeds"]]]
    write_table("C2_chain_ground_truth", ["Item", "Value"], body, "The real segment and the ground truth joined to it.")
    made["tables"].append("C2_chain_ground_truth")
    det = out.get("detection")
    if isinstance(det, dict) and det:
        rows = []
        for n, m in det.items():
            rows.append([NAMES.get(n, SPEND_NAMES.get(n, n)), f"{m['positives']} / {m['negatives']}", _ci(m.get("pr_auc")),
                         _ci(m.get("roc_auc")), _ci(m.get("recall_at_fpr1")), _ci(m.get("share_in_top1pct")),
                         _ci(m.get("share_in_top5pct")), _ci(m.get("mean_percentile"))])
        any_m = next(iter(det.values()))
        prev = any_m.get("prevalence_labeled")
        rows.append(["Chance", "", "-" if prev is None else f"{prev:.3f}", "0.500", "0.010", "0.010", "0.050", "0.500"])
        write_table("C3_chain_detection", ["Method", "Labeled illicit / licit", "PR-AUC (labeled)", "ROC-AUC (labeled)",
                                           "Recall @ 1% FPR (labeled)", "Known illicit in top 1%", "In top 5%",
                                           "Mean percentile of known illicit"], rows,
                    "Detection on the real segment, models trained on simulation only (scores averaged over the "
                    "simulated chains). Mean [95% bootstrap interval over the labeled transactions].")
        made["tables"].append("C3_chain_detection")
    sp = out.get("spend")
    if isinstance(sp, dict):
        order = ["uniform", "newest", "map_crossfit"] + [k for k in sp["methods"] if k not in ("uniform", "newest", "map_crossfit")]
        rows = [[NAMES.get(n, SPEND_NAMES.get(n, n))] + [_ci(sp["methods"][n][k]) for k in ("top1", "nll", "eff_ring")]
                for n in order if n in sp["methods"]]
        write_table("C4_chain_spend", ["Posterior", "Top-1 accuracy", "Log-loss", "Effective ring size"], rows,
                    f"Which ring member is the real spend? {sp['rings']} real rings with a known true spend; "
                    "mean [95% bootstrap interval over those rings].")
        made["tables"].append("C4_chain_spend")
        if sp["paired"]:
            rows = [[k, _ci(v, 4), f"{v['wins']}/{v['losses']}"] for k, v in sp["paired"].items()]
            write_table("C5_chain_spend_paired", ["Difference", "Mean [95% interval]", "Rings better/worse"], rows,
                        "Paired differences on the same real rings (top-1: higher is better; log-loss: lower is better).")
            made["tables"].append("C5_chain_spend_paired")
    arr = out.get("_arrays")
    if isinstance(arr, dict) and len(arr["real_age"]) and len(arr["sim_age"]):
        f, ax = plt.subplots(figsize=(5.6, 3.4))
        bins = np.linspace(0, 18, 60).tolist()
        ax.hist(arr["real_age"], bins, density=True, histtype="step", lw=2, color=COLOR["ringlens"], label="Real segment")
        ax.hist(arr["sim_age"], bins, density=True, histtype="step", lw=2, color=COLOR["hgb"], label="Simulated chain")
        ax.set_title("Age of ring members: simulator against real data")
        ax.set_xlabel("log(1 + seconds since the member became spendable)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        _save(f, "C1_ring_member_age")
        made["figures"].append("C1_ring_member_age")
    return made
