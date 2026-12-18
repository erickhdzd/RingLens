"""Metrics, calibration, alert-budget control and multi-seed statistics (NumPy / SciPy only).

Nothing in this module knows about models or tensors: every function takes plain arrays, so each one
is unit-tested and differential-tested against reference implementations in ``tests/``.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import optimize, special
from scipy import stats as sps

EPS = 1e-12


# =========================================================================== ranking and threshold metrics
def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = sps.rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (step-wise area under the precision-recall curve, ties handled jointly)."""
    y = np.asarray(y).astype(np.float64)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(s), kind="stable")
    ys, ss = y[order], np.asarray(s)[order]
    last = np.r_[ss[1:] != ss[:-1], True]                 # last element of every tie group
    tp = np.cumsum(ys)[last]
    k = (np.arange(ys.size) + 1)[last]
    precision, rec = tp / k, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * precision))


def recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float = 0.01) -> float:
    y = np.asarray(y).astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    thr = np.quantile(np.asarray(s)[~y], 1.0 - fpr, method="higher")
    return float((np.asarray(s)[y] > thr).mean())


def precision_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    k = int(min(max(k, 1), len(y)))
    top = np.argsort(-np.asarray(s), kind="stable")[:k]
    return float(np.asarray(y)[top].mean())


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp = float((y & pred).sum()), float((~y & pred).sum())
    fn, tn = float((y & ~pred).sum()), float((~y & ~pred).sum())
    precision = tp / max(tp + fp, EPS)
    rec = tp / max(tp + fn, EPS)
    den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), EPS))
    return {"precision": precision, "recall": rec, "f1": 2 * precision * rec / max(precision + rec, EPS), "mcc": (tp * tn - fp * fn) / den,
                "fpr": fp / max(fp + tn, EPS), "alerts": tp + fp}


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold maximizing F1 on *validation* data (never on test data)."""
    y = np.asarray(y).astype(np.float64)
    if y.sum() == 0:
        return 0.5
    order = np.argsort(-np.asarray(s), kind="stable")
    ys, ss = y[order], np.asarray(s)[order]
    tp = np.cumsum(ys)
    f1 = 2 * tp / (np.arange(ys.size) + 1 + y.sum())
    j = int(np.argmax(f1))
    return float(ss[j])


def detection_metrics(y, p, hardneg=None, thr: float = 0.5, budget_frac: float = 0.01) -> dict:
    """The metric set reported for every run; ``thr`` must come from validation data."""
    y, p = np.asarray(y), np.asarray(p)
    out = {"pr_auc": pr_auc(y, p), "roc_auc": roc_auc(y, p), "recall_at_fpr1": recall_at_fpr(y, p, 0.01),
               "recall_at_fpr01": recall_at_fpr(y, p, 0.001),
               "precision_at_budget": precision_at_k(y, p, max(1, round(budget_frac * len(y)))),
               "prevalence": float(np.mean(y))}
    c = confusion(y, p >= thr)
    out.update(f1=c["f1"], mcc=c["mcc"], precision=c["precision"], recall=c["recall"])
    if hardneg is not None:
        m = (y == 1) | (np.asarray(hardneg) == 1)
        out.update(roc_auc_hard=roc_auc(y[m], p[m]), pr_auc_hard=pr_auc(y[m], p[m]))
    return out


def campaign_metrics(y, p, campaign, time_s, thr: float) -> dict:
    """Entity-level view: is each illicit campaign caught at all, and how long after its first transaction?"""
    y, p = np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.float64)
    campaign, time_s = np.asarray(campaign, dtype=np.int64), np.asarray(time_s, dtype=np.float64)
    ids = np.unique(campaign[(y == 1) & (campaign >= 0)])
    if ids.size == 0:
        return {"campaign_recall": float("nan"), "median_hours_to_detect": float("nan"), "campaigns": 0}
    hit, delay = [], []
    for c in ids:
        m = (campaign == c) & (y == 1)
        al = m & (p >= thr)
        hit.append(bool(al.any()))
        if al.any():
            delay.append((float(np.min(time_s[al])) - float(np.min(time_s[m]))) / 3600.0)
    return {"campaign_recall": float(np.mean(hit)),
                "median_hours_to_detect": float(np.median(delay)) if delay else float("nan"), "campaigns": int(ids.size)}


def area_under_time(values: np.ndarray) -> float:
    """Normalized area under a metric evaluated on consecutive periods (AUT, Pendlebury et al. 2019)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan")
    if v.size == 1:
        return float(v[0])
    return float(np.sum((v[1:] + v[:-1]) / 2.0) / (v.size - 1))


# =========================================================================== calibration
def _nll(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(logit: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Bias-corrected temperature scaling: p = sigmoid(logit / T + b), fitted by NLL on validation data."""
    logit, y = np.asarray(logit, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if y.sum() == 0 or y.sum() == y.size:
        return 1.0, 0.0

    def f(par: np.ndarray) -> float:
        return _nll(y, special.expit(logit * math.exp(par[0]) + par[1]))
    res = optimize.minimize(f, np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400})
    return float(math.exp(-res.x[0])), float(res.x[1])


def apply_temperature(logit, t: float, b: float) -> np.ndarray:
    """sigmoid(logit / t + b), in the overflow-free form that ``scipy.special.expit`` uses."""
    z = np.asarray(logit, dtype=np.float64) / t + b
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with equal-mass bins (robust under heavy class imbalance)."""
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    tot = 0.0
    for idx in np.array_split(order, bins):
        if idx.size:
            tot += idx.size * abs(y[idx].mean() - p[idx].mean())
    return float(tot / max(len(y), 1))


def reliability_curve(y, p, bins: int = 12):
    order = np.argsort(p, kind="stable")
    xs, ys = [], []
    for idx in np.array_split(order, bins):
        if idx.size:
            xs.append(float(np.mean(np.asarray(p)[idx])))
            ys.append(float(np.mean(np.asarray(y)[idx])))
    return np.asarray(xs), np.asarray(ys)


def calibration_metrics(y, p) -> dict:
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    var = np.sum(p * (1 - p) * (1 - 2 * p) ** 2)
    z = float(np.sum((y - p) * (1 - 2 * p)) / math.sqrt(max(var, EPS)))          # Spiegelhalter (1986)
    return {"ece": ece(y, p), "brier": float(np.mean((p - y) ** 2)), "nll": _nll(y, p), "spiegelhalter_z": z,
                "spiegelhalter_p": float(2 * sps.norm.sf(abs(z)))}


def prior_shift_em(p: np.ndarray, pi_train: float, iters: int = 200, tol: float = 1e-8) -> tuple[np.ndarray, float]:
    """Label-free prior-shift correction (Saerens et al., 2002).

    ``p`` are calibrated posteriors under the training prevalence ``pi_train``.  EM re-estimates the
    prevalence of the unlabeled deployment data and returns the adjusted posteriors and that estimate.
    """
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    pi0 = float(np.clip(pi_train, 1e-6, 1 - 1e-6))
    pi = pi0
    for _ in range(iters):
        num = p * pi / pi0
        q = num / (num + (1 - p) * (1 - pi) / (1 - pi0))
        new = float(np.clip(q.mean(), 1e-6, 1 - 1e-6))
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    num = p * pi / pi0
    return num / (num + (1 - p) * (1 - pi) / (1 - pi0)), pi


def likelihood_ratio(p: np.ndarray, pi_train: float) -> np.ndarray:
    """Base-rate-free evidence: how much more likely the observation is under 'illicit' than under 'licit'."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return (p / (1 - p)) * ((1 - pi_train) / max(pi_train, 1e-9))


# =========================================================================== alert budgets with guarantees
def conformal_fpr_threshold(neg_scores: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold: an exchangeable licit transaction exceeds it with probability <= alpha."""
    s = np.sort(np.asarray(neg_scores, dtype=np.float64))
    n = s.size
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(s[k - 1])


def adaptive_budget_threshold(scores: np.ndarray, rate: float, gamma: float = 0.02, theta0: float | None = None):
    """Online quantile tracking (the update of adaptive conformal inference, Gibbs & Candes 2021).

    Keeps the long-run alert rate at ``rate`` for *any* score sequence, including drift, without labels:
    theta <- theta + gamma * (1[s > theta] - rate).  Returns the alert decisions and the threshold path.
    """
    s = np.asarray(scores, dtype=np.float64)
    theta = float(np.quantile(s[: max(10, s.size // 50)], 1 - rate)) if theta0 is None else float(theta0)
    alerts = np.zeros(s.size, dtype=bool)
    path = np.empty(s.size)
    for i in range(s.size):
        a = s[i] > theta
        alerts[i] = a
        theta += gamma * ((1.0 if a else 0.0) - rate)
        path[i] = theta
    return alerts, path


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z = sps.norm.ppf(0.5 + conf / 2)
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, float(mid - half)), min(1.0, float(mid + half))


# =========================================================================== statistics over seeds
def bootstrap_ci(x: np.ndarray, conf: float = 0.95, n_boot: int = 10000, seed: int = 0, stat=np.mean):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if x.size < 2:
        v = float(x[0]) if x.size else float("nan")
        return v, v
    rng = np.random.default_rng(seed)
    bs = stat(x[rng.integers(0, x.size, size=(n_boot, x.size))], axis=1)
    return float(np.quantile(bs, (1 - conf) / 2)), float(np.quantile(bs, 0.5 + conf / 2))


def bootstrap_metric(fn, *arrays: np.ndarray, strata: np.ndarray | None = None, n_boot: int = 2000, seed: int = 0,
                     conf: float = 0.95) -> tuple[float, float, float]:
    """Estimate and percentile interval of ``fn(*arrays)`` when the rows are resampled with replacement
    (inside every stratum, so that a resample keeps the number of positives and negatives)."""
    est = float(fn(*arrays))
    n = len(arrays[0])
    if n < 2:
        return est, float("nan"), float("nan")
    groups = [np.arange(n)] if strata is None else [np.flatnonzero(strata == v) for v in np.unique(strata)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in groups])
        v = float(fn(*(np.asarray(a)[idx] for a in arrays)))
        if math.isfinite(v):
            vals.append(v)
    if len(vals) < 10:
        return est, float("nan"), float("nan")
    lo, hi = np.quantile(vals, [(1 - conf) / 2, 0.5 + conf / 2])
    return est, float(lo), float(hi)


def iqm(x: np.ndarray) -> float:
    """Interquartile mean (Agarwal et al., 2021): robust to outlier seeds."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    return float(x[n // 4: n - n // 4].mean()) if n >= 4 else float(x.mean())


def sign_flip_pvalue(d: np.ndarray, max_exact: int = 20, n_mc: int = 200000, seed: int = 0) -> float:
    """Exact two-sided paired permutation test on the mean difference (sign-flipping)."""
    d = np.asarray(d, dtype=np.float64)
    d = d[~np.isnan(d)]
    n = d.size
    if n == 0 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    if n <= max_exact:
        cnt, tot = 0, 0
        for chunk in np.array_split(np.arange(1 << n), max(1, (1 << n) // (1 << 14))):
            signs = 1.0 - 2.0 * ((chunk[:, None] >> np.arange(n)) & 1)
            cnt += int((np.abs((signs * d).mean(1)) >= obs - 1e-15).sum())
            tot += chunk.size
        return cnt / tot
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    return float(((np.abs((signs * d).mean(1)) >= obs - 1e-15).sum() + 1) / (n_mc + 1))


def paired_comparison(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    """Effect-size-first comparison of two methods run on the same seeds (a minus b)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    n = d.size
    out = {"n": int(n), "mean_a": float(a[ok].mean()) if n else float("nan"),
               "mean_b": float(b[ok].mean()) if n else float("nan"), "mean_diff": float(d.mean()) if n else float("nan")}
    if n < 2:
        return out
    lo, hi = bootstrap_ci(d, seed=seed)
    sd = d.std(ddof=1)
    nz = d[d != 0]
    if nz.size:
        r = sps.rankdata(np.abs(nz))
        rb = (float(np.sum(r[nz > 0])) - float(np.sum(r[nz < 0]))) / float(np.sum(r))
        ties = np.unique(np.abs(nz)).size < nz.size
        try:
            wp = float(sps.wilcoxon(nz, method="exact" if nz.size <= 25 and not ties else "auto").pvalue)
        except ValueError:
            wp = float("nan")
    else:
        rb, wp = 0.0, 1.0
    out.update(ci_low=lo, ci_high=hi, cohen_dz=float(d.mean() / sd) if sd > 0 else float("inf") * np.sign(d.mean()),
               rank_biserial=rb, wilcoxon_p=wp, signflip_p=sign_flip_pvalue(d, seed=seed),
               ttest_p=float(sps.ttest_1samp(d, 0.0).pvalue) if sd > 0 else 0.0,
               wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
               prob_superiority=float(((d > 0).sum() + 0.5 * (d == 0).sum()) / n))
    return out


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control without independence assumptions)."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = p.size
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
        12: 3.268}


def friedman_nemenyi(scores: np.ndarray, names: list[str]) -> dict:
    """Omnibus Friedman test over seeds x methods and the Nemenyi critical difference (Demsar, 2006)."""
    x = np.asarray(scores, dtype=np.float64)
    x = x[~np.isnan(x).any(axis=1)]
    n, k = x.shape
    if n < 2 or k < 2:
        return {"n": int(n), "k": int(k)}
    ranks = np.vstack([sps.rankdata(-row) for row in x])
    stat, p = (sps.friedmanchisquare(*[x[:, j] for j in range(k)]) if k >= 3 else (float("nan"), float("nan")))
    cd = _Q05.get(k, 3.3) * math.sqrt(k * (k + 1) / (6.0 * n))
    return {"n": int(n), "k": int(k), "friedman_chi2": float(stat), "friedman_p": float(p), "critical_difference": float(cd),
                "mean_rank": dict(zip(names, ranks.mean(0).round(3).tolist()))}


def paired_power(n: int, dz: float, alpha: float = 0.05) -> float:
    """Power of the two-sided paired t-test for a standardized effect ``dz`` with ``n`` paired seeds."""
    df = n - 1
    tc = sps.t.ppf(1 - alpha / 2, df)
    nc = dz * math.sqrt(n)
    return float(sps.nct.sf(tc, df, nc) + sps.nct.cdf(-tc, df, nc))


def min_exact_p(n: int) -> float:
    """Smallest two-sided p-value an exact paired sign-flip or Wilcoxon test can reach with n seeds."""
    return 2.0 / (2 ** n)


def summarize(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "iqm": float("nan"), "ci_low": float("nan"),
                    "ci_high": float("nan"), "n": 0}
    lo, hi = bootstrap_ci(v)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0, "iqm": iqm(v), "ci_low": lo,
                "ci_high": hi, "n": int(v.size)}


# =========================================================================== distribution tests (fidelity, drift)
def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index between two samples of one variable (drift monitoring)."""
    e, a = np.asarray(expected, dtype=np.float64), np.asarray(actual, dtype=np.float64)
    if not e.size or not a.size or not np.isfinite(e).all() or not np.isfinite(a).all():
        raise ValueError("PSI requires finite nonempty samples")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if edges.size <= 2:
        v = edges[0]
        edges = np.array([-np.inf, v, np.nextafter(v, np.inf), np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / max(e.size, 1) + 1e-6
    pa = np.histogram(np.clip(a, edges[0], edges[-1]), edges)[0] / max(a.size, 1) + 1e-6
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def ks_two_sample(a: np.ndarray, b: np.ndarray) -> dict:
    r = sps.ks_2samp(a, b)
    return {"statistic": float(r.statistic), "pvalue": float(r.pvalue)}


def chi2_gof(observed: np.ndarray, expected_prob: np.ndarray) -> dict:
    obs = np.asarray(observed, dtype=np.float64)
    exp = np.asarray(expected_prob, dtype=np.float64) * obs.sum()
    keep = exp > 5
    stat = float(np.sum((obs[keep] - exp[keep]) ** 2 / exp[keep]))
    return {"statistic": stat, "dof": int(keep.sum() - 1), "pvalue": float(sps.chi2.sf(stat, max(int(keep.sum()) - 1, 1)))}


def all_pairs(names: list[str]):
    return list(itertools.combinations(names, 2))


def fixed_distribution_distances(reference: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Common reference bins; descriptive distances, not IID significance tests."""
    ref, x, y = (np.asarray(v, dtype=np.float64) for v in (reference, a, b))
    if any(v.size == 0 or not np.isfinite(v).all() for v in (ref, x, y)):
        raise ValueError("Expected finite nonempty distributions")
    cuts = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    edges = np.unique(np.r_[-np.inf, cuts, np.nextafter(cuts, np.inf), np.inf])
    p, q = (np.histogram(v, edges)[0] / v.size + 1e-6 for v in (x, y))
    p, q = p / p.sum(), q / q.sum()
    return {"psi": float(np.sum((q - p) * np.log(q / p))),
            "ks": float(sps.ks_2samp(x, y, method="asymp").statistic),
            "wasserstein": float(sps.wasserstein_distance(x, y))}


def external_ring_metrics(prob: np.ndarray, target: np.ndarray) -> dict:
    """Tie-aware ranking metrics and top-label calibration."""
    if prob.ndim != 2 or len(prob) != len(target) or not len(target):
        raise ValueError('Invalid evaluation arrays')
    if not np.isfinite(prob).all() or (prob < 0).any() or not np.allclose(prob.sum(1), 1):
        raise ValueError('Invalid probabilities')
    if (target.ndim != 1 or not np.issubdtype(target.dtype, np.integer)
            or (target < 0).any() or (target >= prob.shape[1]).any()):
        raise ValueError("Invalid ring targets")
    truth = prob[np.arange(len(target)), target]
    greater = (prob > truth[:, None]).sum(1)
    tied = (prob == truth[:, None]).sum(1)
    top1 = np.clip(1 - greater, 0, tied) / tied
    top3 = np.clip(3 - greater, 0, tied) / tied
    ranks = np.arange(1, prob.shape[1] + 1)
    rr = ((ranks > greater[:, None]) & (ranks <= (greater + tied)[:, None])) / ranks
    conf = prob.max(1)
    top_label_ece = 0.0
    for i in range(10):
        mask = (conf >= i / 10) & ((conf < (i + 1) / 10) if i < 9 else (conf <= 1))
        if mask.any():
            top_label_ece += float(mask.mean() * abs(conf[mask].mean() - top1[mask].mean()))
    return {"top1": float(top1.mean()), "top3": float(top3.mean()), "mrr": float((rr.sum(1) / tied).mean()),
                "nll": float(-np.log(np.maximum(truth, 1e-15)).mean()),
                "brier": float((np.square(prob).sum(1) - 2 * truth + 1).mean()), "ece": top_label_ece}


def external_paired_nll(prob: np.ndarray, target: np.ndarray, heights: np.ndarray,
                        *, reference: np.ndarray | None = None, width: int = 720,
                        n_boot: int = 2000, seed: int = 42) -> dict:
    """Contiguous-block cluster bootstrap of paired NLL difference, not an IID ring test."""
    if width < 1 or n_boot < 1 or len(heights) != len(target):
        raise ValueError("Invalid cluster bootstrap inputs")
    external_ring_metrics(prob, target)
    truth = prob[np.arange(len(target)), target]
    base = np.full(len(target), 1 / prob.shape[1])
    if reference is not None:
        if reference.shape != prob.shape:
            raise ValueError("Reference shape mismatch")
        external_ring_metrics(reference, target)
        base = reference[np.arange(len(target)), target]
    diff = -np.log(np.maximum(truth, 1e-15)) + np.log(np.maximum(base, 1e-15))
    _, groups = np.unique((heights - heights.min()) // width, return_inverse=True)
    sums = np.bincount(groups, weights=diff)
    sizes = np.bincount(groups)
    result: dict[str, object] = {"difference": float(diff.mean()), "cluster_width_blocks": width,
                                 "clusters": int(sizes.size), "bootstrap_replicates": n_boot,
                                 "seed": seed, "ci95": None}
    if sizes.size >= 5:
        draw = np.random.default_rng(seed).integers(0, sizes.size, size=(n_boot, sizes.size))
        boot = sums[draw].sum(1) / sizes[draw].sum(1)
        result["ci95"] = np.quantile(boot, [0.025, 0.975]).tolist()
    return result
