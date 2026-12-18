"""Training, calibration, evaluation and the experiment suite.

Evaluation protocol (the part reviewers look at first)
------------------------------------------------------
* A *replicate* owns two independent chains: one for training/validation and one for testing.
  The primary result is measured on the test chain, whose actors the model has never seen
  ("transfer").  The usual chronological split of a single chain is reported too ("temporal"), and the
  gap between both quantifies how much a temporal split flatters a detector that memorizes actors.
* Model selection, temperature scaling, thresholds and fusion weights use validation data only.
* Every replicate uses the same seed for every method, so comparisons are paired.
* Results are appended to ``results/runs_<profile>.jsonl``; a finished (experiment, seed) pair is
  never recomputed, so an interrupted study resumes where it stopped.

PyTorch is imported lazily: without it the classical baselines and all data, statistics, security and
retrieval code still run (useful for a first check of an installation).
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import math
import os
import platform
import time
import tomllib
import traceback
from collections.abc import Callable
from dataclasses import fields
from functools import partial
from itertools import combinations
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from . import data, rag, security, sim, stats

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # lets cuBLAS run deterministically (set before CUDA starts)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation of GPU memory

HAS_TORCH = importlib.util.find_spec("torch") is not None   # the neural part is optional
if HAS_TORCH:                                    # without PyTorch only the classical part runs
    import torch
    from torch.nn import functional

    from . import model as nets

T = TypeVar("T")

ROOT = Path(__file__).resolve().parents[1]
DIRS = {k: ROOT / k for k in ("results", "figures", "tables", "cache", "data")}
TRAIN, VAL, TEST = data.SPLIT_TRAIN, data.SPLIT_VAL, data.SPLIT_TEST
NEURAL = ("mlp", "transformer_only", "gnn_uniform", "graph_only", "ringlens", "ringlens_full", "ringlens_nospend",
          "ringlens_nosink", "ringlens_age", "ringlens_retro")


# --------------------------------------------------------------------------- configuration and storage
def load_config(profile: str = "paper", path: Path | None = None) -> dict:
    with open(path or ROOT / "config.toml", "rb") as fh:
        raw = tomllib.load(fh)
    cfg: dict[str, Any] = {k: dict(raw.get(k, {})) for k in ("sim", "train", "model", "experiments", "real")}
    for sec, over in raw.get("profiles", {}).get(profile, {}).items():
        cfg[sec].update(over)
    cfg["profile"] = profile
    return cfg


def sim_kwargs(cfg: dict) -> dict:
    """The settings of the [sim] section that ``sim.SimConfig`` accepts."""
    names = {fld.name for fld in fields(sim.SimConfig)}
    return {k: v for k, v in cfg["sim"].items() if k in names}


def ensure_dirs() -> None:
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)


class Store:
    """Append-only JSON-lines result store with resume support."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows: list[dict] = []
        if self.path.exists():
            with open(self.path, encoding="utf-8") as fh:
                self.rows = [json.loads(line) for line in fh if line.strip()]
        self.done = {(r["exp"], r["seed"]) for r in self.rows if r.get("_done")}

    def add(self, **row) -> None:
        clean = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}
        self.rows.append(clean)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(clean, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")

    def finish(self, exp: str, seed: int) -> None:
        self.add(exp=exp, seed=seed, _done=True)
        self.done.add((exp, seed))


def pick_device(name: str = "auto") -> torch.device:
    """The PyTorch device for ``name`` ("auto" prefers CUDA, then Apple MPS, then the CPU)."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is not installed")
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# --------------------------------------------------------------------------- fitted scorers
class Fitted:
    """A trained scorer plus everything needed to score a raw batch from ``data.build``."""

    def __init__(self, name: str, scaler: dict | None, fn, meta: dict | None = None):
        self.name, self.scaler, self.fn, self.meta = name, scaler, fn, dict(meta or {})
        self.cal = {"t": 1.0, "b": 0.0, "thr": 0.5, "pi": 0.05, "thr_fpr1": 0.5}
        self.net: Any = None            # neural models only: the trained network,
        self.model_config: Any = None   # its configuration
        self.device: Any = None         # and the device it lives on

    def raw(self, b: dict, **kw) -> dict:
        """logit [N], ring posterior q [R*S] or None, embedding z [N, k]."""
        return self.fn(b if self.scaler is None else data.apply_scaler(b, self.scaler), b, **kw)

    def prob(self, logit: np.ndarray) -> np.ndarray:
        return stats.apply_temperature(logit, self.cal["t"], self.cal["b"])


def calibrate(f: Fitted, b: dict, raw: dict) -> Fitted:
    """Temperature, decision threshold and budget threshold from validation data only."""
    va = b["split"] == VAL
    y, lg = b["y"][va], raw["logit"][va]
    t, bias = stats.fit_temperature(lg, y)
    p = stats.apply_temperature(lg, t, bias)
    thr1 = stats.conformal_fpr_threshold(p[y == 0], 0.01) if (y == 0).sum() > 200 else 0.5
    f.cal = {"t": t, "b": bias, "thr": stats.best_f1_threshold(y, p), "pi": float(max(y.mean(), 1e-4)),
                 "thr_fpr1": float(min(thr1, 1.0))}
    return f


def fit_tabular(name: str, b: dict, seed: int, y: np.ndarray | None = None) -> Fitted:
    """Classical baselines.  ``art_rf`` re-implements the feature idea of the ART study with a random
    forest; ``hgb`` is a strong gradient-boosting baseline on all transaction features."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    sc = data.fit_scaler(b)
    bs = data.apply_scaler(b, sc)
    tr = b["split"] == TRAIN
    yy = b["y"] if y is None else y
    t0 = time.time()
    key, cols = "x", np.arange(bs["x"].shape[1])
    if name == "rule":                                   # handwritten red flags, no learning
        ix = {n: i for i, n in enumerate(data.TX_FEATS)}
        nonstd = [ix[f"fee_cluster_{k}"] for k in range(4, 8)]

        def rule_score(x):
            return x[:, ix["log_n_in"]] + x[:, ix["burst_30"]] - x[:, ix["ring_min_age"]] + x[:, nonstd].sum(1)
        score = rule_score
    else:
        if name == "lr":
            clf = LogisticRegression(C=1.0, max_iter=400, class_weight="balanced")
        elif name in ("hgb", "hgb_noring"):
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                                 l2_regularization=1.0, random_state=seed)
            if name == "hgb_noring":
                cols = np.asarray([i for i in cols if i not in data.RING_DEPENDENT])
        elif name == "art_rf":
            key, cols = "art", np.arange(bs["art"].shape[1])
            clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample",
                                         n_jobs=-1, random_state=seed)
        else:
            raise ValueError(f"unknown baseline {name}")
        clf.fit(bs[key][tr][:, cols], yy[tr])

        def model_score(x):
            if isinstance(clf, RandomForestClassifier):  # the forest has probabilities only
                p = np.clip(np.asarray(clf.predict_proba(x))[:, 1], 1e-6, 1 - 1e-6)
                return np.log(p / (1 - p))
            return clf.decision_function(x)
        score = model_score
    f = Fitted(name, sc, lambda s, r, **kw: {"logit": np.asarray(score(s[key][:, cols]), dtype=np.float64), "q": None,
                                                 "z": s["x"]}, {"params": 0, "train_s": time.time() - t0})
    return calibrate(f, b, f.raw(b))


def ring_groups(b: dict, train_only: bool = False) -> tuple[np.ndarray, int]:
    """Discrete context of every ring (input-count bucket, fee cluster, tx_extra class).  The label-free
    objective pools its normalizer inside these groups; rare groups fall back to the bucket alone."""
    bucket = np.minimum(b["n_in"], 3) - 1
    code = (bucket + 3 * b["fc"] + 27 * np.minimum(b["extra"], 4))[b["ring_tx"]]
    u, inv = np.unique(code, return_inverse=True)
    eligible = b["split"][b["ring_tx"]] == TRAIN if train_only else np.ones(code.size, dtype=bool)
    cnt = np.bincount(inv[eligible], minlength=u.size)
    grp = np.where(cnt[inv] < 200, u.size + np.maximum(bucket[b["ring_tx"]], 0), inv)
    _, grp = np.unique(grp, return_inverse=True)
    return grp.astype(np.int64), int(grp.max()) + 1 if grp.size else 1


def to_graph(bs: dict, b: dict, dev, known: np.ndarray | None = None, with_neg: bool = False) -> dict:
    """NumPy batch -> tensors on the device (ring-shaped: [R, S] candidates per ring)."""
    n, r, s = int(bs["n_tx"]), int(bs["ring_tx"].shape[0]), int(bs["ring_size"])
    nf = int(bs["e_feat"].shape[1])

    def t(a, dt):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    g = {"x": t(bs["x"], torch.float32), "seq": t(bs["seq"], torch.long), "block": t(bs["block"], torch.long),
             "ring_tx": t(bs["ring_tx"], torch.long), "e_dst": t(bs["e_dst"], torch.long), "n_out": int(bs["n_out"]),
             "e_src": t(np.where(bs["e_src"] < 0, n, bs["e_src"]).reshape(r, s), torch.long),
             "e_out": t(bs["e_out"].reshape(r, s), torch.long), "e_feat": t(bs["e_feat"].reshape(r, s, nf), torch.float32),
             "inv_in": t(1.0 / np.maximum(np.bincount(bs["ring_tx"], minlength=n), 1)[:, None], torch.float32),
             "inv_out": t(1.0 / np.maximum(bs["n_out_tx"], 1)[:, None], torch.float32)}
    if s > 0:
        order, first = data.out_order(bs["e_out"])
        g.update(out_order=t(order, torch.long), out_first=t(first, torch.long))
    if known is not None and s > 0:
        g["known"] = t(known.reshape(r, s), torch.bool)
    if with_neg and s > 0 and bs.get("n_ring") is not None:
        k = int(bs["n_src"].size // max(r, 1))
        grp, n_g = ring_groups(b, train_only=True)
        g.update(n_src=t(np.where(bs["n_src"] < 0, n, bs["n_src"]).reshape(r, k), torch.long),
                 n_feat=t(bs["n_feat"].reshape(r, k, nf), torch.float32),
                 ring_real=t(bs["e_real"].reshape(r, s).argmax(1), torch.long),
                 ring_group=t(grp, torch.long), n_groups=n_g)
    return g


def fit_neural(name: str, b: dict, seed: int, cfg: dict, y: np.ndarray | None = None,
               overrides: dict | None = None) -> Fitted:
    """Full-batch training of one model variant; early stopping on validation PR-AUC."""
    tc = cfg["train"]
    dev = pick_device(tc.get("device", "auto"))
    mc = nets.ModelConfig(**{**cfg.get("model", {}), **nets.VARIANTS[name], **(overrides or {})})
    sc = data.fit_scaler(b)
    bs = data.apply_scaler(b, sc)
    torch.manual_seed(int(seed))
    if tc.get("deterministic", True):                     # reproducible kernels where PyTorch offers them
        torch.use_deterministic_algorithms(True, warn_only=not str(cfg.get("profile", "")).startswith("confirmatory"))
    spend = (mc.use_graph and mc.posterior != "uniform" and mc.spend_loss != "none" and b["ring_size"] > 0
             and (mc.spend_loss == "full" or b.get("n_ring") is not None))
    g = to_graph(bs, b, dev, with_neg=spend)
    net = nets.RingLens(bs["x"].shape[1], bs["e_feat"].shape[1], mc).to(dev)
    ratio = None
    if mc.posterior == "map" and b["ring_size"]:
        mask = (b["split"][b["e_dst"]] == TRAIN) & (b["ring_valid"][b["e_ring"]] == 1)
        if not np.any(b["e_real"][mask]):
            raise ValueError("MAP requires training true spends")
        ratio = data.fit_age_ratio(b["e_age"][mask], b["e_real"][mask])

    def fixed_weights(graph, batch):
        if not batch["ring_size"] or mc.posterior not in ("map", "truth"):
            return
        if mc.posterior == "truth":
            if not np.all(batch["ring_valid"] == 1):
                raise ValueError("Privileged graph requires all true spends")
            q = batch["e_real"]
        else:
            if ratio is None:
                raise ValueError("Missing training age ratio")
            q = data.spend_baselines(batch, ratio)["map"]
        graph["fixed_q"] = torch.as_tensor(q.reshape(-1, batch["ring_size"]), dtype=torch.float32, device=dev)

    fixed_weights(g, b)
    labels = (b["y"] if y is None else y)
    yy = torch.as_tensor(labels.astype(np.float32), device=dev)
    tr = torch.as_tensor(np.flatnonzero(b["split"] == TRAIN), dtype=torch.long, device=dev)
    va = b["split"] == VAL
    n_pos = float(labels[b["split"] == TRAIN].sum())
    pw = torch.tensor(min(20.0, math.sqrt(max(float(tr.numel()) - n_pos, 1.0) / max(n_pos, 1.0))), device=dev)
    ring_ok = np.flatnonzero((b["split"][b["ring_tx"]] == TRAIN) & (b["ring_valid"] == 1)) if spend else np.zeros(0, int)
    t0 = time.time()
    pretrain_epochs = 0
    if mc.frozen_spend and b["ring_size"]:
        if net.spend_enc is None or net.scorer is None or not ring_ok.size:
            raise ValueError("Frozen estimator requires training rings and independent encoder")
        params = list(net.spend_enc.parameters()) + list(net.scorer.parameters())
        preopt = torch.optim.AdamW(params, lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
        pregen = torch.Generator().manual_seed(int(seed))
        pretrain_epochs = int(tc["epochs"])
        for _ in range(pretrain_epochs):
            preopt.zero_grad(set_to_none=True)
            tables = net.scorer.tables(net.spend_enc(g["x"]))
            k = min(int(tc["spend_rings"]), ring_ok.size)
            pick = ring_ok[torch.randperm(ring_ok.size, generator=pregen)[:k].numpy()]
            idx = torch.as_tensor(pick, dtype=torch.long, device=dev)
            logits = net.scorer(tables, g["e_src"][idx], g["ring_tx"][idx], g["e_feat"][idx])
            # The loss indexes a compact batch of selected training rings.
            sub = {**g, "n_src": g["n_src"][idx], "n_feat": g["n_feat"][idx],
                   "ring_tx": g["ring_tx"][idx], "ring_group": g["ring_group"][idx]}
            loss_pre = nets.spend_loss(net, {"tables": tables, "ring_logit": logits}, sub,
                                       torch.arange(k, device=dev))
            loss_pre.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            preopt.step()
        for param in params:
            param.requires_grad_(False)
        spend = False
    opt = torch.optim.AdamW(net.parameters(), lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    epochs = int(tc["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(int(seed))
    best, best_state, bad, ran = -math.inf, None, 0, 0
    out = loss = None
    for ep in range(epochs):
        net.train()
        if mc.frozen_spend and net.spend_enc is not None and net.scorer is not None:
            net.spend_enc.eval()
            net.scorer.eval()
        opt.zero_grad(set_to_none=True)
        out = net(g)
        loss = functional.binary_cross_entropy_with_logits(out["logit"][tr], yy[tr], pos_weight=pw)
        if spend and ring_ok.size:
            k = min(int(tc["spend_rings"]), ring_ok.size)
            pick = ring_ok[torch.randperm(ring_ok.size, generator=gen)[:k].numpy()]
            loss = loss + mc.spend_weight * nets.spend_loss(net, out, g, torch.as_tensor(pick, dtype=torch.long, device=dev))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        ran = ep + 1
        if ran % int(tc["eval_every"]) == 0 or ran == epochs:
            net.eval()
            with torch.no_grad():
                lv = net(g)["logit"].detach().float().cpu().numpy()
            v = stats.pr_auc(labels[va], lv[va])
            v = -float(loss.detach().cpu()) if not np.isfinite(v) else v
            if v > best + 1e-5:
                best, bad = v, 0
                best_state = {k2: t2.detach().cpu().clone() for k2, t2 in net.state_dict().items()}
            else:
                bad += 1
                if bad >= int(tc["patience"]):
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    train_s = time.time() - t0
    del g, out, loss
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def fn(s2: dict, b2: dict, known: np.ndarray | None = None) -> dict:
        g2 = to_graph(s2, b2, dev, known=known)
        fixed_weights(g2, b2)
        with torch.no_grad():
            o = net(g2)
        res = {"logit": o["logit"].float().cpu().numpy().astype(np.float64),
                   "q": o["q"].float().cpu().numpy().reshape(-1).astype(np.float64) if "q" in o else None,
                   "z": o["z"].float().cpu().numpy()}
        del g2, o
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return res
    f = Fitted(name, sc, fn, {"params": nets.count_parameters(net), "train_s": train_s, "epochs": ran, "pretrain_epochs": pretrain_epochs, "device": str(dev)})
    f.net, f.model_config, f.device = net, mc, dev
    return calibrate(f, b, f.raw(b))


def adapt_posterior(f: Fitted, b: dict, cfg: dict, seed: int = 0) -> dict:
    """Label-free adaptation of the ring posterior to another chain (for example a real segment).

    Only the ring scorer is updated, with the objective used in training: the rings of the target chain
    and synthetic decoys drawn with the public reference algorithm are all it needs.  No risk label and
    no true spend is read, and the encoder, the risk head and their calibration stay as trained."""
    tc = cfg["train"]
    net, mc, scaler = f.net, f.model_config, f.scaler
    epochs = int(tc.get("adapt_epochs", 0))
    if (not HAS_TORCH or net is None or scaler is None or net.scorer is None or mc.spend_loss != "self"
            or mc.frozen_spend or epochs <= 0 or b.get("n_ring") is None or b["ring_size"] <= 0):
        return {"adapted": False}
    dev = f.device
    torch.manual_seed(int(seed))
    g = to_graph(data.apply_scaler(b, scaler), b, dev, with_neg=True)
    ring_ok = np.flatnonzero(b["ring_valid"] == 1)
    if ring_ok.size == 0:
        return {"adapted": False}
    params = list(net.scorer.parameters())
    opt = torch.optim.AdamW(params, lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    gen = torch.Generator().manual_seed(int(seed))
    first = last = float("nan")
    out = loss = None
    for ep in range(epochs):
        net.train()
        opt.zero_grad(set_to_none=True)
        out = net(g)
        k = min(int(tc["spend_rings"]), ring_ok.size)
        pick = ring_ok[torch.randperm(ring_ok.size, generator=gen)[:k].numpy()]
        loss = nets.spend_loss(net, out, g, torch.as_tensor(pick, dtype=torch.long, device=dev))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last = float(loss.detach().cpu())
        first = last if ep == 0 else first
    net.eval()
    del g, out, loss
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"adapted": True, "adapt_epochs": epochs, "adapt_loss_first": first, "adapt_loss_last": last}


def late_fusion(fa: Fitted, fb: Fitted, b: dict) -> Fitted:
    """Score-level fusion of two independently trained models; the weight is chosen on validation data."""
    ra, rb = fa.raw(b), fb.raw(b)
    va = b["split"] == VAL
    alphas = np.linspace(0.0, 1.0, 11)
    vals = [stats.pr_auc(b["y"][va], a * ra["logit"][va] + (1 - a) * rb["logit"][va]) for a in alphas]
    alpha = float(alphas[int(np.nanargmax(vals))])

    def fn(_s, b2, **kw):
        a2, b3 = fa.raw(b2, **kw), fb.raw(b2)
        return {"logit": alpha * a2["logit"] + (1 - alpha) * b3["logit"], "q": a2["q"], "z": np.hstack([a2["z"], b3["z"]])}
    f = Fitted("late_fusion", None, fn, {"params": fa.meta.get("params", 0) + fb.meta.get("params", 0),
                                             "train_s": fa.meta.get("train_s", 0) + fb.meta.get("train_s", 0), "alpha": alpha})
    return calibrate(f, b, f.raw(b))


def fit_any(name: str, b: dict, seed: int, cfg: dict, y: np.ndarray | None = None) -> Fitted | None:
    if name in NEURAL or (HAS_TORCH and name in nets.VARIANTS):
        return fit_neural(name, b, seed, cfg, y) if HAS_TORCH else None
    return fit_tabular(name, b, seed, y)


# --------------------------------------------------------------------------- evaluation
def evaluate(f: Fitted, b: dict, raw: dict, mask: np.ndarray) -> dict:
    y, p = b["y"][mask], f.prob(raw["logit"][mask])
    m = stats.detection_metrics(y, p, b["hardneg"][mask], thr=f.cal["thr"])
    c = stats.calibration_metrics(y, p)
    p_em, pi_hat = stats.prior_shift_em(p, f.cal["pi"])
    m.update(ece=c["ece"], brier=c["brier"], nll=c["nll"], ece_em=stats.ece(y, p_em), pi_hat=pi_hat,
             alerts_fpr1=float((p >= f.cal["thr_fpr1"]).mean()),
             fpr_at_conformal=float((p[y == 0] >= f.cal["thr_fpr1"]).mean()) if (y == 0).any() else float("nan"))
    m.update(stats.campaign_metrics(y, p, b["campaign"][mask], b["time"][mask], f.cal["thr_fpr1"]))
    return m


def spend_eval(q: np.ndarray, b: dict, tx_mask: np.ndarray) -> dict:
    rm = tx_mask[b["ring_tx"]]
    ill = b["y"][b["ring_tx"]] == 1
    m = data.spend_metrics(q, b, rm)
    return {"top1": m["top1"], "nll": m["nll"], "eff_ring": m["eff_ring"], "top1_illicit": data.spend_metrics(q, b, rm & ill)["top1"]}


def make_pair(cfg: dict, rep: int, ring: int | None = None, **over):
    """Training chain and test chain of a replicate (independent economies, same configuration)."""
    kw = sim_kwargs(cfg)
    kw.update(over)
    ring = kw.get("ring_size", 16) if ring is None else ring
    out = []
    for s in (1000 + 2 * rep, 1001 + 2 * rep):
        sc = sim.SimConfig(seed=s, **{**kw, "ring_size": ring})
        if sc.warmup_days:
            # Main-only G1 profiles must retain warmup true spends.
            world = sim.simulate(sc)
            out.append((world, world))
        else:
            fl = sim.simulate_flows(sc)
            out.append((fl, sim.attach_rings(fl, ring, sc.n_neg, s, craft=sc.adversary >= 3)))
    return out


def test_world(cfg: dict, rep: int, **over) -> tuple[dict, dict]:
    kw = sim_kwargs(cfg)
    kw.update(over)
    sc = sim.SimConfig(seed=1001 + 2 * rep, **kw)
    fl = sim.simulate_flows(sc)
    return fl, data.build(sim.attach_rings(fl, sc.ring_size, sc.n_neg, sc.seed, craft=sc.adversary >= 3))


def _safe(label: str, fn: Callable[[], T]) -> T | None:
    """Run one unit of work and return its result; a failure is logged, the study continues and the
    result is None."""
    try:
        return fn()
    except Exception as e:
        logging.getLogger(__name__).exception(
            "Experimental unit failed: %s",
            label,
        )
        ensure_dirs()
        with open(DIRS["results"] / "errors.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.ctime()} | {label}\n{traceback.format_exc()}\n")
        log(f"FAILED {label}: {e!r} (details in results/errors.log)")
        return None


def _attempt(label: str, fn: Callable[[], None]) -> bool:
    """Run one unit of work that only has side effects; True when it finished without an error."""
    return _safe(label, partial(_completed, fn)) is not None


def _completed(fn: Callable[[], None]) -> bool:
    fn()
    return True


# --------------------------------------------------------------------------- experiments
def _eval_main(fitted: Fitted, variant: str, rep: int, store: Store, btr: dict, bte: dict, te_mask: np.ndarray) -> None:
    rtr = fitted.raw(btr)
    t0 = time.time()
    rte = fitted.raw(bte)
    infer = time.time() - t0
    store.add(exp="main", seed=rep, variant=variant, setting="temporal", **evaluate(fitted, btr, rtr, btr["split"] == TEST))
    store.add(exp="main", seed=rep, variant=variant, setting="transfer", **evaluate(fitted, bte, rte, te_mask),
              infer_tx_per_s=float(bte["n_tx"] / max(infer, 1e-9)), **fitted.meta)
    if rte["q"] is not None:
        store.add(exp="spend", seed=rep, variant=variant, **spend_eval(rte["q"], bte, te_mask),
                  **data.capacity_diagnostics(rte["q"], bte))


def exp_main(rep: int, cfg: dict, store: Store, ctx: dict) -> None:
    ex = cfg["experiments"]
    (ftr, wtr), (fte, wte) = make_pair(cfg, rep)
    btr, bte = data.build(wtr), data.build(wte)
    ctx.update(btr=btr, bte=bte, wte=wte, ftr=ftr, fte=fte, fitted={})
    store.add(exp="data", seed=rep, variant="chains", train_hash=str(btr["world_hash"]), test_hash=str(bte["world_hash"]),
              scored_train=int(btr["scored"].sum()), scored_test=int(bte["scored"].sum()),
              prevalence_test=float(bte["y"][bte["scored"]].mean()))      # fingerprints for cross-machine checks
    fd = ctx["fitted"]
    for name in list(ex["baselines"]) + list(ex["variants"]):
        f = _safe(f"main/{name}/seed{rep}", partial(fit_any, name, btr, rep, cfg))
        if f is not None:
            fd[name] = f
    if str(cfg.get("profile", "")).startswith("confirmatory") and len(fd) != len(ex["baselines"]) + len(ex["variants"]):
        raise RuntimeError("Incomplete confirmatory model set")
    if "graph_only" in fd and "transformer_only" in fd:
        lf = _safe(f"main/late_fusion/seed{rep}", partial(late_fusion, fd["graph_only"], fd["transformer_only"], btr))
        if lf is not None:
            fd["late_fusion"] = lf
        elif str(cfg.get("profile", "")).startswith("confirmatory"):
            raise RuntimeError("Late fusion failed")
    te_mask = bte["split"] > 0
    if str(cfg.get("profile", "")).startswith("confirmatory_"):
        cut = int(0.6 * len(wte["block_t"]))
        prefix = data.build(security.truncate(wte, cut))
        for name, fitted in fd.items():
            full = fitted.raw(bte)
            short = fitted.raw(prefix)
            check = security.compare(short["logit"], full["logit"][:prefix["n_tx"]], prefix["scored"], 1e-3)
            if not check["passed"]:
                raise RuntimeError(f"Causal prefix gate failed: {name}: {check}")
            if short["q"] is not None and not np.allclose(short["q"], full["q"][:len(short["q"])], atol=1e-5, rtol=1e-5):
                raise RuntimeError(f"Posterior prefix gate failed: {name}")
            store.add(exp="causal_gate", seed=rep, variant=name, **check)
    for name, f in fd.items():
        ok = _attempt(f"main-eval/{name}/seed{rep}", partial(_eval_main, f, name, rep, store, btr, bte, te_mask))
        if not ok and str(cfg.get("profile", "")).startswith("confirmatory"):
            raise RuntimeError(f"Incomplete evaluation: {name}")
    if bte["ring_size"] > 0:                              # classical spend heuristics on the test chain
        # The oracle decoder gets the true spend-age law of the training chain over the same relative
        # period as the rings it is scored on.  This favors the baseline: the learned posterior only
        # sees rings of the training period and never a true spend.
        m = (btr["split"][btr["e_dst"]] == TRAIN) & (btr["ring_valid"][btr["e_ring"]] == 1)
        ratio = data.fit_age_ratio(btr["e_age"][m], btr["e_real"][m])
        heuristics = data.spend_baselines(bte, ratio)
        for method, q in heuristics.items():
            store.add(exp="spend", seed=rep, variant={"map": "map_age_oracle"}.get(method, method),
                      **spend_eval(q, bte, te_mask))
        ctx["map_q"] = heuristics["map"]
    log(f"main done (seed {rep}): {len(fd)} models")


def _eval_era(variant: str, ring: int, rep: int, cfg: dict, store: Store, btr: dict, bte: dict) -> None:
    fitted = fit_any(variant, btr, rep, cfg)
    if fitted is None:
        return
    raw = fitted.raw(bte)
    row = evaluate(fitted, bte, raw, bte["split"] > 0)
    if raw["q"] is not None:
        row.update({"spend_" + k: v for k, v in spend_eval(raw["q"], bte, bte["split"] > 0).items()})
    store.add(exp="era", seed=rep, variant=variant, ring=int(ring), **row)


def exp_era(rep: int, cfg: dict, store: Store, ctx: dict) -> None:
    """The same two economies published under different protocol eras (exactly paired)."""
    for ring in cfg["experiments"]["eras"]:
        wtr = sim.attach_rings(ctx["ftr"], ring, cfg["sim"]["n_neg"], 1000 + 2 * rep)
        wte = sim.attach_rings(ctx["fte"], ring, cfg["sim"]["n_neg"], 1001 + 2 * rep)
        btr, bte = data.build(wtr), data.build(wte)
        for name in cfg["experiments"]["stress"]:
            _attempt(f"era{ring}/{name}/seed{rep}", partial(_eval_era, name, ring, rep, cfg, store, btr, bte))


def _eval_delta(variant: str, delta: float, rep: int, cfg: dict, store: Store, btr: dict, bte: dict) -> None:
    fitted = fit_any(variant, btr, rep, cfg)
    if fitted is not None:
        store.add(exp="delta", seed=rep, variant=variant, delta=delta,
                  temporal_roc_hard=evaluate(fitted, btr, fitted.raw(btr), btr["split"] == TEST)["roc_auc_hard"],
                  **evaluate(fitted, bte, fitted.raw(bte), bte["split"] > 0))


def exp_delta(rep: int, cfg: dict, store: Store, ctx: dict) -> None:
    """Detectability as a function of the behavioral gap; delta = 0 is the placebo-label control."""
    base = float(cfg["sim"]["delta"])
    for name in cfg["experiments"]["stress"]:
        if name in ctx["fitted"]:
            f = ctx["fitted"][name]
            store.add(exp="delta", seed=rep, variant=name, delta=base,
                      **evaluate(f, ctx["bte"], f.raw(ctx["bte"]), ctx["bte"]["split"] > 0))
    for dl in cfg["experiments"]["deltas"]:
        (_, wtr), (_, wte) = make_pair(cfg, rep, delta=float(dl))
        btr, bte = data.build(wtr), data.build(wte)
        for name in cfg["experiments"]["stress"]:
            _attempt(f"delta{dl}/{name}/seed{rep}", partial(_eval_delta, name, float(dl), rep, cfg, store, btr, bte))


def _eval_adversary(fitted: Fitted, variant: str, level: int, trained: str, rep: int, store: Store, b: dict,
                    cost: dict) -> None:
    raw = fitted.raw(b)
    row = evaluate(fitted, b, raw, b["split"] > 0)
    if raw["q"] is not None:
        row["spend_top1_illicit"] = spend_eval(raw["q"], b, b["split"] > 0)["top1_illicit"]
    store.add(exp="adversary", seed=rep, variant=variant, level=level, trained=trained, **row, **cost)


def exp_adversary(rep: int, cfg: dict, store: Store, ctx: dict) -> None:
    """Adaptive, problem-space evasion: the illicit actors change their real behavior, at a cost."""
    ex = cfg["experiments"]
    levels = [0, *ex["adversary"]]
    worlds = {0: (ctx["fte"], ctx["bte"])}
    for lvl in ex["adversary"]:
        worlds[lvl] = test_world(cfg, rep, adversary=int(lvl))
    aware = {}
    b_adversarial = data.build(sim.simulate(sim.SimConfig(seed=1000 + 2 * rep, **{**sim_kwargs(cfg), "adversary": 2})))
    for name in ex["stress"]:
        f = _safe(f"adv-aware/{name}/seed{rep}", partial(fit_any, name, b_adversarial, rep, cfg))
        if f is not None:
            aware[name] = f
    for lvl in levels:
        fl, b = worlds[lvl]
        cost = sim.adversary_cost(fl)
        for trained, pool in (("clean", ctx["fitted"]), ("aware", aware)):
            for name in ex["stress"]:
                if name in pool:
                    _attempt(f"adv{lvl}/{trained}/{name}/seed{rep}",
                             partial(_eval_adversary, pool[name], name, int(lvl), trained, rep, store, b, cost))


def _eval_shift(fitted: Fitted, variant: str, scale: float, rep: int, store: Store, b: dict) -> None:
    store.add(exp="shift", seed=rep, variant=variant, illicit_scale=scale,
              **evaluate(fitted, b, fitted.raw(b), b["split"] > 0))


def exp_shift(rep: int, cfg: dict, store: Store, ctx: dict) -> None:
    """Prevalence shift between training and deployment: calibration before and after label-free EM."""
    for scale in cfg["experiments"]["prevalence"]:
        _, b = test_world(cfg, rep, illicit_scale=float(scale))
        for name in cfg["experiments"]["stress"]:
            if name in ctx["fitted"]:
                _attempt(f"shift{scale}/{name}/seed{rep}",
                         partial(_eval_shift, ctx["fitted"][name], name, float(scale), rep, store, b))


def _eval_novel(variant: str, typ: int, rep: int, cfg: dict, store: Store, b: dict, novel: np.ndarray) -> None:
    fitted = fit_any(variant, b, rep, cfg)
    if fitted is None:
        return
    raw = fitted.raw(b)
    p = fitted.prob(raw["logit"])
    z = raw["z"]
    te = b["split"] == TEST
    tr = b["split"] == TRAIN
    order = np.flatnonzero(novel)                       # chronological
    neg = te & (b["y"] == 0)
    for asked in cfg["experiments"]["confirmations"]:
        n_conf = int(min(asked, order.size // 2))        # never more than half of the novel cases
        mem = rag.CaseMemory(z.shape[1]).add(z[tr], b["y"][tr], b["typology"][tr], np.flatnonzero(tr))
        if n_conf:
            mem.add(z[order[:n_conf]], np.ones(n_conf), np.full(n_conf, typ), order[:n_conf])
        later = np.zeros(b["n_tx"], dtype=bool)
        later[order[n_conf]:] = True                    # only what happens after the confirmations
        ev = later & (novel | neg)
        pk, _ = mem.knn_prob(z[ev], prior=fitted.cal["pi"])
        fused = rag.fuse(raw["logit"][ev], pk, 0.3)
        store.add(exp="novel", seed=rep, variant=variant, typology=int(typ), confirmations=int(asked),
                  confirmed=int(n_conf),
                  recall_fpr1_model=stats.recall_at_fpr(b["y"][ev], p[ev], 0.01),
                  recall_fpr1_fused=stats.recall_at_fpr(b["y"][ev], fused, 0.01),
                  roc_model=stats.roc_auc(b["y"][ev], p[ev]), roc_fused=stats.roc_auc(b["y"][ev], fused),
                  n_novel=int((ev & novel).sum()))


def exp_novel(rep: int, cfg: dict, store: Store, _ctx: dict) -> None:
    """A modus operandi that first appears in the test period, and adaptation through the case memory
    alone (no retraining) as the analyst confirms cases.  It trains its own models, so the shared
    context of the replicate is not needed."""
    typ = rep % len(sim.TYPOLOGIES)
    b = data.build(sim.simulate(sim.SimConfig(seed=5000 + rep, holdout_typology=typ, **sim_kwargs(cfg))))
    novel = (b["split"] == TEST) & (b["typology"] == typ)
    if novel.sum() < 12:
        log(f"novel typology: only {int(novel.sum())} test transactions for seed {rep}, replicate skipped")
        return
    for name in cfg["experiments"]["stress"]:
        _attempt(f"novel/{name}/seed{rep}", partial(_eval_novel, name, typ, rep, cfg, store, b, novel))


def _security_invariance(fitted: Fitted, variant: str, rep: int, store: Store, worlds: dict, att: np.ndarray,
                         vic: np.ndarray) -> None:
    bte, b_cut, b_perm, b_shift, b_stuff = (worlds[k] for k in ("bte", "cut", "perm", "shift", "stuff"))
    base = fitted.raw(bte)["logit"]
    n_cut = b_cut["n_tx"]
    for test, res in (
            ("causality", security.compare(fitted.raw(b_cut)["logit"], base[:n_cut], b_cut["scored"], 1e-3)),
            ("ring_order_invariance", security.compare(fitted.raw(b_perm)["logit"], base, bte["scored"], 1e-3)),
            ("week_shift_invariance", security.compare(fitted.raw(b_shift)["logit"], base, bte["scored"], 1e-3))):
        store.add(exp="security", seed=rep, variant=variant, test=test, **res)
    st = fitted.raw(b_stuff)["logit"]
    store.add(exp="security", seed=rep, variant=variant, test="framing_victims",
              **security.compare(st[vic], base[vic], None, 1e-3))
    store.add(exp="security", seed=rep, variant=variant, test="ring_crafting_attacker",
              **security.compare(st[att], base[att]), mean_shift=float((st[att] - base[att]).mean()))


def _security_label_noise(variant: str, frac: float, y2: np.ndarray, rep: int, cfg: dict, store: Store, btr: dict,
                          bte: dict) -> None:
    fitted = fit_any(variant, btr, rep, cfg, y=y2)
    if fitted is not None:
        store.add(exp="security", seed=rep, variant=variant, test="label_noise", frac=frac,
                  **{k: v for k, v in evaluate(fitted, bte, fitted.raw(bte), bte["split"] > 0).items()
                     if k in ("pr_auc", "roc_auc", "roc_auc_hard", "recall_at_fpr1")})


def _security_known_spends(fitted: Fitted, frac: float, clamp: np.ndarray, keep: np.ndarray, rep: int, store: Store,
                           bte: dict) -> None:
    qa = fitted.raw(bte)["q"]
    qb = data.sinkhorn_np(qa, bte["e_ring"], bte["e_out"], bte["ring_tx"].size,
                          bte["n_out"], 5, clamp.astype(float))
    store.add(exp="security", seed=rep, variant="ringlens", test="known_spends_retrospective", frac=frac,
              top1_before=data.spend_metrics(qa, bte, keep)["top1"], top1_after=data.spend_metrics(qb, bte, keep)["top1"],
              eff_before=data.spend_metrics(qa, bte, keep)["eff_ring"], eff_after=data.spend_metrics(qb, bte, keep)["eff_ring"])


def exp_security(rep: int, cfg: dict, store: Store, ctx: dict) -> None:
    ex = cfg["experiments"]
    wte, bte, btr = ctx["wte"], ctx["bte"], ctx["btr"]
    n_blocks = wte["block_t"].shape[0]
    names = [n for n in [*ex["stress"], "ringlens_retro"] if n in ctx["fitted"]]
    cut = int(0.7 * n_blocks)
    att = np.flatnonzero((bte["y"] == 1) & (bte["block"] >= cut))
    vic = np.flatnonzero((bte["y"] == 0) & bte["scored"] & (bte["block"] >= int(0.4 * n_blocks)) & (bte["block"] < cut))
    vic = vic[np.random.default_rng(rep).permutation(vic.size)[:300]]
    worlds = {"bte": bte, "cut": data.build(security.truncate(wte, cut)), "perm": data.build(security.permute_members(wte, rep)),
                  "shift": data.build(security.shift_time(wte, 1)), "stuff": data.build(security.stuff_decoys(wte, att, vic, 4, rep))}
    for name in names:
        _attempt(f"security/{name}/seed{rep}",
                 partial(_security_invariance, ctx["fitted"][name], name, rep, store, worlds, att, vic))
    tr_mask = btr["split"] == TRAIN                              # label poisoning
    for frac in ex["label_noise"]:
        y2 = security.flip_labels(btr["y"], tr_mask | (btr["split"] == VAL), float(frac), rep)
        for name in ex["stress"]:
            _attempt(f"noise{frac}/{name}/seed{rep}",
                     partial(_security_label_noise, name, float(frac), y2, rep, cfg, store, btr, bte))
    if bte["ring_size"] > 0 and "map_q" in ctx:                  # side information: known true spends
        r, n_r = bte["e_ring"], bte["ring_tx"].shape[0]
        rng = np.random.default_rng(rep)
        for frac in ex["known_spends"]:
            known = rng.random(n_r) < float(frac)
            clamp = ((bte["e_real"] == 1) & known[r])
            keep = (bte["split"] > 0)[bte["ring_tx"]] & ~known
            q0 = ctx["map_q"]
            q1 = data.sinkhorn_np(q0, r, bte["e_out"], n_r, bte["n_out"], 5, clamp.astype(float))
            store.add(exp="security", seed=rep, variant="map_age_oracle", test="known_spends", frac=float(frac),
                      top1_before=data.spend_metrics(q0, bte, keep)["top1"], top1_after=data.spend_metrics(q1, bte, keep)["top1"],
                      eff_before=data.spend_metrics(q0, bte, keep)["eff_ring"], eff_after=data.spend_metrics(q1, bte, keep)["eff_ring"])
            if "ringlens" in ctx["fitted"]:
                _attempt(f"known{frac}/ringlens/seed{rep}",
                         partial(_security_known_spends, ctx["fitted"]["ringlens"], float(frac), clamp, keep, rep, store, bte))
    # retrieval layer: prompt injection through tx_extra and poisoning of the case memory
    best = next((n for n in ("ringlens", "hgb") if n in ctx["fitted"]), None)
    if best is None:
        return
    top = ctx["fitted"][best]
    b_inj = data.build(security.inject_extra(wte, 0.02, rep))
    raw, raw_inj = top.raw(bte), top.raw(b_inj)
    z, p = raw["z"], top.prob(raw["logit"])
    tr = bte["split"] == TRAIN
    mem = rag.CaseMemory(z.shape[1]).add(z[tr], bte["y"][tr], bte["typology"][tr], np.flatnonzero(tr))
    targets = np.flatnonzero((bte["y"] == 1) & (bte["split"] == TEST))[:25]
    reps = [rag.explain(b_inj, int(i), float(p[i]), top.cal["pi"], 0.01, mem, z, raw["q"]) for i in targets]
    store.add(exp="security", seed=rep, variant=best, test="prompt_injection", reports=len(reps),
              grounded=float(np.mean([r["check"]["ok"] for r in reps])) if reps else float("nan"),
              leaked=int(sum(any(pl in r["report"] for pl in security.PAYLOADS) for r in reps)),
              **security.compare(raw_inj["logit"], raw["logit"], bte["scored"]))
    te = bte["split"] == TEST
    ill_z = z[tr & (bte["y"] == 1)]
    for share in (0.0, 0.01, 0.05, 0.2):                         # poisoned entries: illicit behavior, licit label
        pm = rag.poison(mem, ill_z, int(share * len(mem)), rep)
        for screened in (False, True):
            m2 = pm.screened(len(mem)) if screened else pm
            pk, _ = m2.knn_prob(z[te], prior=top.cal["pi"])
            fused = rag.fuse(raw["logit"][te], pk, 0.3)
            store.add(exp="security", seed=rep, variant=best, test="memory_poisoning", share=float(share),
                      screened=bool(screened), kept=int(len(m2) - len(mem)),
                      recall_fpr1=stats.recall_at_fpr(bte["y"][te], fused, 0.01), pr_auc=stats.pr_auc(bte["y"][te], fused))


def _eval_dynamic(fitted: Fitted, variant: str, rep: int, store: Store, bte: dict, edges: np.ndarray, n_blocks: int) -> None:
    p = fitted.prob(fitted.raw(bte)["logit"])
    sc = bte["scored"] & (bte["split"] > 0)
    order = np.flatnonzero(sc)
    alerts, _ = stats.adaptive_budget_threshold(p[order], 0.01)
    a = np.zeros(bte["n_tx"], dtype=bool)
    a[order] = alerts
    for k in range(6):
        m = sc & (bte["block"] >= edges[k]) & (bte["block"] < edges[k + 1])
        if m.sum() < 50 or bte["y"][m].sum() < 3:
            continue
        pe, pi_hat = stats.prior_shift_em(p[m], fitted.cal["pi"])
        store.add(exp="dynamic", seed=rep, variant=variant, window=k, pr_auc=stats.pr_auc(bte["y"][m], p[m]),
                  recall_at_fpr1=stats.recall_at_fpr(bte["y"][m], p[m], 0.01), ece=stats.ece(bte["y"][m], p[m]),
                  ece_em=stats.ece(bte["y"][m], pe), prevalence=float(bte["y"][m].mean()), pi_hat=pi_hat,
                  alert_rate_static=float((p[m] >= fitted.cal["thr_fpr1"]).mean()), alert_rate_adaptive=float(a[m].mean()),
                  precision_adaptive=float(bte["y"][m & a].mean()) if (m & a).any() else float("nan"))
    horizon = (n_blocks - bte["block"]) / 720.0                 # days of future visible to the model
    for lo, hi in ((0, 0.5), (0.5, 2), (2, 7), (7, 1e9)):
        m = sc & (horizon >= lo) & (horizon < hi)
        if m.sum() > 50 and bte["y"][m].sum() >= 3:
            store.add(exp="delay", seed=rep, variant=variant, horizon_lo=float(lo),
                      pr_auc=stats.pr_auc(bte["y"][m], p[m]), roc_auc=stats.roc_auc(bte["y"][m], p[m]))


def exp_dynamic(rep: int, cfg: dict, store: Store, ctx: dict) -> None:
    """Prequential view of the test chain: six consecutive periods, label-free re-calibration, an
    online alert budget, and the value of waiting (forward context) in retrospective mode."""
    bte = ctx["bte"]
    n_blocks = int(bte["block"].max()) + 1
    edges = np.linspace(0.1 * n_blocks, n_blocks, 7).astype(int)
    for name in [n for n in [*cfg["experiments"]["stress"], "ringlens_retro"] if n in ctx["fitted"]]:
        _attempt(f"dynamic/{name}/seed{rep}", partial(_eval_dynamic, ctx["fitted"][name], name, rep, store, bte, edges, n_blocks))


EXPERIMENTS = {"main": exp_main, "era": exp_era, "delta": exp_delta, "adversary": exp_adversary, "shift": exp_shift,
                   "novel": exp_novel, "security": exp_security, "dynamic": exp_dynamic}


def run(profile: str = "paper", only: list[str] | None = None, seeds: int | None = None) -> Path:
    """Run the study.  Returns the path of the result store."""
    ensure_dirs()
    cfg = load_config(profile)
    if profile.startswith("confirmatory_") and (seeds is not None or (only is not None and only != ["main"])):
        raise ValueError("Frozen profile: do not override seeds or experiments")
    if seeds is not None:
        cfg["experiments"]["seeds"] = int(seeds)
    store = Store(DIRS["results"] / f"runs_{profile}.jsonl")
    if profile.startswith("confirmatory") and store.rows:
        incomplete = {r["seed"] for r in store.rows} - {seed for exp, seed in store.done if exp == "main"}
        if incomplete:
            raise RuntimeError("Partial confirmatory rows exist; archive before restarting")
    todo = [e for e in cfg["experiments"]["run"] if only is None or e in only]
    if not HAS_TORCH:
        log("PyTorch is not installed: neural variants are skipped, classical baselines and tests still run.")
    t0 = time.time()
    worked = False
    offset = int(cfg["experiments"].get("seed_offset", 0))
    for rep in range(offset, offset + int(cfg["experiments"]["seeds"])):
        pending = [e for e in todo if (e, rep) not in store.done]
        if not pending:
            continue
        worked = True
        ctx: dict = {}
        log(f"=== replicate {rep - offset + 1}/{cfg['experiments']['seeds']} ({', '.join(pending)}) ===")
        if ("main", rep) in store.done:                          # rebuild models without logging rows twice
            shadow = Store(DIRS["cache"] / "_shadow.jsonl")
            _attempt(f"main-context/seed{rep}", partial(exp_main, rep, cfg, shadow, ctx))
            shadow.path.unlink(missing_ok=True)
        else:
            ok = _attempt(f"main/seed{rep}", partial(exp_main, rep, cfg, store, ctx))
            if not ok and profile.startswith("confirmatory"):
                raise RuntimeError("Confirmatory run incomplete; inspect errors.log")
            if ok and "bte" in ctx:
                store.finish("main", rep)
        for e in pending:
            if e == "main" or "bte" not in ctx:
                continue
            ok = _attempt(f"{e}/seed{rep}", partial(EXPERIMENTS[e], rep, cfg, store, ctx))
            if ok:                                               # a failed experiment is retried on the next run
                store.finish(e, rep)
            log(f"{e} {'done' if ok else 'FAILED'} (seed {rep}), elapsed {(time.time() - t0) / 60:.1f} min")
    # The manifest records the compute of the whole study: a resumed run adds its minutes to those of the
    # earlier runs, and a run that found everything finished leaves the manifest as it is.
    path = DIRS["results"] / f"manifest_{profile}.json"
    earlier = 0.0
    if path.exists():
        if not worked:
            return store.path
        with open(path, encoding="utf-8") as fh:
            earlier = float(json.load(fh).get("minutes", 0.0) or 0.0)
    device = str(pick_device(cfg["train"].get("device", "auto"))) if HAS_TORCH else "cpu (PyTorch not installed)"
    manifest = {"profile": profile, "config": cfg, "python": platform.python_version(), "platform": platform.platform(),
                    "numpy": np.__version__, "torch": torch.__version__ if HAS_TORCH else None,
                    "device": device, "rows": len(store.rows),
                    "minutes": earlier + (time.time() - t0) / 60.0, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    return store.path


# --------------------------------------------------------------------------- real chain
def _progress_logger(every_s: float = 30.0) -> Callable[[int, int], None]:
    """A progress callback that prints at most every ``every_s`` seconds, with an estimate of the time left."""
    t0, last = time.time(), 0.0
    first: int | None = None

    def report_progress(done: int, total: int) -> None:
        nonlocal t0, last, first
        now = time.time()
        if first is None:                                # a resumed reading starts counting where it resumes
            first, t0 = done - 1, now
        if done < total and now - last < every_s:
            return
        last = now
        assert first is not None
        rate = (done - first) / max(now - t0, 1e-9)
        left = (total - done) / rate / 60.0 if rate > 0 else float("nan")
        log(f"reading blocks {done}/{total} ({rate * 60:.0f} per minute, about {left:.0f} min left)")
    return report_progress


def fetch_segment(blocks: int = 720, url: str | None = None, start: int | None = None, profile: str = "paper",
                  max_nodes: int = 15, margin: int = 100) -> dict:
    """Read one real segment and store it in ``cache/`` with a manifest, choosing a node by itself.

    * Without ``url`` the public node list is read and the nodes are probed in order of reliability; a
      node that stops answering is replaced by the next one, and the reading continues where it stopped
      (blocks already read are kept in a partial file, so Ctrl+C is safe too).
    * Without ``start`` an interrupted reading of the same length is resumed; otherwise the segment ends
      ``margin`` blocks below the current height (blocks that will not change any more).
    The stored segment is what ``chain_run`` reads (no node is contacted then) and what is published as
    a snapshot for reviewers.
    """
    import hashlib
    ensure_dirs()
    cfg = load_config(profile)
    n_neg = int(sim_kwargs(cfg).get("n_neg", 16))
    if start is None:
        resumed = data.find_partial(str(DIRS["cache"]), blocks)
        if resumed:
            start = resumed[0]
            log(f"resuming the interrupted reading of blocks {start} to {start + blocks - 1}")
    if url:
        candidates = [url]
    else:
        log("reading the public node list")
        try:
            candidates = data.public_nodes()[:max_nodes]
        except (OSError, ValueError) as e:              # the list is a convenience; --url always works
            raise RuntimeError(f"the public node list could not be read ({e!r}); give a node with --url") from e
        if not candidates:
            raise RuntimeError("the public node list holds no usable node; give a node with --url")
    used: list[str] = []
    w: dict | None = None
    cache = ""
    for node in candidates:
        height = data.node_height(node)
        if height is None:
            log(f"node {node}: no answer, trying the next one")
            continue
        if start is None:
            start = height - margin - blocks
            log(f"current height {height}: reading blocks {start} to {start + blocks - 1}")
        if height < start + blocks:
            log(f"node {node}: not synchronized to height {start + blocks}, trying the next one")
            continue
        cache = str(DIRS["cache"] / f"chain_{start}_{blocks}.npz")
        log(f"using node {node}")
        used.append(node)
        try:
            w = data.load_chain(node, start, start + blocks, n_neg=n_neg, cache=cache,
                                progress=_progress_logger(), note=log)
            break
        except (RuntimeError, KeyError, TypeError, ValueError) as e:   # the node stopped answering or refused a call
            log(f"node {node} stopped answering ({e}); continuing with the next one")
    if w is None or start is None:
        raise RuntimeError("no node could complete the reading; run the same command again later "
                           "(blocks already read are kept)")
    digest = hashlib.sha256(Path(cache).read_bytes()).hexdigest()
    counts = [int(v) for v in w.get("read_counts", np.zeros(3, np.int64))]
    manifest = {"file": Path(cache).name, "sha256": digest, "start": int(start), "blocks": int(blocks),
                    "end": int(start + blocks - 1), "ring_size": int(w["ring_size"]), "transactions": int(w["tx_block"].shape[0]),
                    "read": counts[0] if counts else None, "unreadable": counts[2] if counts else None,
                    "nodes": used, "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    with open(Path(cache).with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


def _fidelity(w_sim: dict, b_sim: dict, w_real: dict, b_real: dict) -> dict[str, Any]:
    fid: dict[str, Any] = {"simulated": data.fidelity_stats(w_sim), "real": data.fidelity_stats(w_real)}
    for col in ("log_n_in", "log_n_out", "ring_min_age", "ring_med_age", "ring_mean_logd",
                "log_block_txs", "burst_30", "burst_720"):
        j = data.TX_FEATS.index(col)
        fid[f"psi_{col}"] = stats.psi(b_sim["x"][b_sim["scored"], j], b_real["x"][b_real["scored"], j])
        fid[f"ks_{col}"] = stats.ks_two_sample(b_sim["x"][b_sim["scored"], j], b_real["x"][b_real["scored"], j])["statistic"]
    a, b = data.structural_features(b_sim), data.structural_features(b_real)
    fid["structural"] = {key: {"sim_quantiles": np.quantile(a[key], [0.5, 0.9, 0.99]).tolist(),
                               "real_quantiles": np.quantile(b[key], [0.5, 0.9, 0.99]).tolist(),
                               "psi": stats.psi(a[key], b[key]),
                               "ks": stats.ks_two_sample(a[key], b[key])["statistic"]}
                         for key in a if a[key].size and b[key].size}
    return fid


def _interval(est_lo_hi: tuple[float, float, float]) -> dict[str, float]:
    est, lo, hi = est_lo_hi
    return {"est": est, "lo": lo, "hi": hi}


def real_detection(per_seed: list[np.ndarray], b: dict, labeled: np.ndarray, n_boot: int, seed: int = 0) -> dict:
    """Detection on a real segment, from the scores of models trained on several simulated chains.

    The scores are averaged over the models.  With labeled illicit *and* licit transactions the usual
    metrics are computed on the labeled ones; with labeled illicit transactions the rank of each of them
    among all transactions of the segment is reported (a positive-unlabeled view: the unlabeled
    transactions have unknown status; ranks do not establish precision or FPR).  Intervals
    resample the labeled transactions; ``seed_spread`` is the range of the metric over the models.
    """
    p = np.mean(per_seed, axis=0)
    y = b["y"]
    pos, neg = labeled & (y == 1), labeled & (y == 0)
    out: dict[str, Any] = {"models": len(per_seed), "positives": int(pos.sum()), "negatives": int(neg.sum())}
    if pos.any() and neg.any():
        yl, pl = y[labeled], p[labeled]
        for key, fn in (("pr_auc", stats.pr_auc), ("roc_auc", stats.roc_auc),
                        ("recall_at_fpr1", partial(stats.recall_at_fpr, fpr=0.01))):
            out[key] = _interval(stats.bootstrap_metric(fn, yl, pl, strata=yl, n_boot=n_boot, seed=seed))
            vals = [fn(yl, ps[labeled]) for ps in per_seed]
            out[key]["seed_min"], out[key]["seed_max"] = float(np.nanmin(vals)), float(np.nanmax(vals))
        out["prevalence_labeled"] = float(yl.mean())
    if pos.any():
        order = np.sort(p)
        pct = np.searchsorted(order, p[pos], side="left") / max(p.size, 1)     # share of the segment scored lower
        for key, agg in (("mean_percentile", np.mean), ("share_in_top1pct", lambda v: np.mean(v >= 0.99)),
                         ("share_in_top5pct", lambda v: np.mean(v >= 0.95))):
            out[key] = _interval(stats.bootstrap_metric(agg, pct, n_boot=n_boot, seed=seed))
    return out


def real_spends(posteriors: dict[str, np.ndarray], b: dict, known: np.ndarray, n_boot: int, seed: int = 0) -> dict:
    """Ring-posterior quality on rings whose true spend is known, with intervals over those rings and
    paired differences against the strongest classical decoder."""
    out: dict[str, Any] = {"rings": int(known.sum()), "methods": {}, "paired": {}}
    per_ring = {}
    for name, q in posteriors.items():
        per = data.spend_per_ring(q, b)
        per_ring[name] = per
        out["methods"][name] = {k: _interval(stats.bootstrap_metric(np.mean, per[k][known], n_boot=n_boot, seed=seed))
                                for k in ("top1", "nll", "eff_ring")}
    # reference per metric: the best classical decoder for accuracy, the best calibrated one for log-loss
    refs = {"top1": max((m for m in ("map_crossfit", "newest") if m in per_ring),
                        key=lambda m: out["methods"][m]["top1"]["est"], default=None),
            "nll": min((m for m in ("map_crossfit", "uniform") if m in per_ring),
                       key=lambda m: out["methods"][m]["nll"]["est"], default=None)}
    for name in per_ring:
        if name in ("uniform", "newest", "map_crossfit"):
            continue
        for k, ref in refs.items():
            if ref is not None:
                d = per_ring[name][k][known] - per_ring[ref][k][known]
                out["paired"][f"{name} - {ref} ({k})"] = dict(
                    **_interval(stats.bootstrap_metric(np.mean, d, n_boot=n_boot, seed=seed)),
                    wins=int((d > 0).sum()) if k == "top1" else int((d < 0).sum()),
                    losses=int((d < 0).sum()) if k == "top1" else int((d > 0).sum()))
    return out


def chain_run(url: str | None, start: int, blocks: int, labels_csv: str | None = None, spends_csv: str | None = None,
              profile: str = "paper", mock: bool = False, sim_seeds: int | None = None) -> dict:
    """Sim-to-real on a segment of the Monero main chain.

    1. read the segment from a monerod node (or a cached copy) and join the analyst's ground truth;
    2. compare it with the simulator (fidelity);
    3. train every model of ``[real] models`` on ``sim_seeds`` independent simulated chains of the same
       ring size, score the real segment with each, and adapt the ring posterior of RingLens to the
       real rings without labels;
    4. evaluate against the ground truth: detection on labeled transactions, rank of known illicit
       transactions, and ring-posterior quality on rings with a known true spend, with bootstrap
       intervals and paired differences against the classical decoders.
    """
    ensure_dirs()
    cfg = load_config(profile)
    rc = cfg["real"]
    n_seeds = int(sim_seeds if sim_seeds is not None else rc.get("sim_seeds", 5))
    n_boot = int(rc.get("bootstrap", 2000))
    models = [m for m in rc.get("models", ["hgb", "ringlens"]) if HAS_TORCH or m not in NEURAL]
    kw = sim_kwargs(cfg)
    n_neg = int(kw.get("n_neg", 16))
    cache = str(DIRS["cache"] / f"chain_{'mock' if mock else start}_{blocks}.npz")
    if mock:                                             # the whole real-data path, served from a local stand-in
        src = sim.simulate(sim.SimConfig(seed=4242, **{**kw, "days": min(float(kw.get("days", 6.0)), 6.0)}))
        n0 = int(0.3 * src["block_t"].shape[0])
        if labels_csv is None and spends_csv is None:
            labels_csv, spends_csv = data.write_mock_ground_truth(src, n0, str(DIRS["cache"]))
        with data.MockNode(src, 0) as node:
            w_real = data.load_chain(node.url, n0, src["block_t"].shape[0], n_neg=n_neg,
                                     labels_csv=labels_csv, spends_csv=spends_csv)
    else:
        if url is None:
            raise ValueError("a monerod URL is required unless mock=True")
        w_real = data.load_chain(url, start, start + blocks, n_neg=n_neg, labels_csv=labels_csv,
                                 spends_csv=spends_csv, cache=cache,
                                 progress=_progress_logger(), note=log)
    ring = int(w_real["ring_size"])
    b_real = data.build(w_real, splits=(0.0, 0.7, 0.85),    # same activity scale as the simulated chains
                        volume_norm=bool(kw.get("volume_norm", False)))
    gt = w_real["ground_truth"]
    counts = [int(v) for v in w_real.get("read_counts", np.zeros(3, np.int64))]
    log(f"segment: {b_real['n_tx']} transactions, ring size {ring}; ground truth: {gt['labels_matched']} labeled "
        f"transactions, {gt['spends_matched']} known spends")
    source = "mock" if mock else (Path(cache).name if w_real.get("config", {}).get("source") == "cache" else url)
    out: dict[str, Any] = {"segment": {"source": source, "start": int(start), "blocks": int(blocks),
                                            "n_tx": int(b_real["n_tx"]), "rings": int(b_real["ring_tx"].shape[0]),
                                            "ring_size": ring, "read": counts[0] if counts else 0,
                                            "dropped_other_ring_size": (counts[0] - counts[1]) if counts else 0,
                                            "unreadable": counts[2] if counts else 0},
                               "ground_truth": gt, "sim_seeds": n_seeds, "models_requested": models, "trained": {}}
    scores: dict[str, list[np.ndarray]] = {}
    posts: dict[str, list[np.ndarray]] = {}
    adapt: list[dict] = []
    fid: dict[str, Any] = {}
    sim_age = np.zeros(0)
    for s in range(n_seeds):
        w_sim = sim.simulate(sim.SimConfig(seed=1000 + 2 * s, **{**kw, "ring_size": ring}))
        b_sim = data.build(w_sim)
        if s == 0:
            fid, sim_age = _fidelity(w_sim, b_sim, w_real, b_real), b_sim["e_feat"][:, 0]
        for name in models:
            fitted = _safe(f"chain/{name}/sim{s}", partial(fit_any, name, b_sim, s, cfg))
            if fitted is None:
                continue
            raw = fitted.raw(b_real)
            scores.setdefault(name, []).append(fitted.prob(raw["logit"]))
            if raw["q"] is not None:
                posts.setdefault(name, []).append(raw["q"])
            if name == "ringlens":                       # the ring posterior can be fitted on the real rings
                ad = _safe(f"chain/adapt/sim{s}", partial(adapt_posterior, fitted, b_real, cfg, s))
                if ad is not None and ad.get("adapted"):
                    raw2 = fitted.raw(b_real)
                    scores.setdefault("ringlens_adapted_transductive", []).append(fitted.prob(raw2["logit"]))
                    if raw2["q"] is not None:
                        posts.setdefault("ringlens_adapted_transductive", []).append(raw2["q"])
                    adapt.append(ad)
        log(f"real segment scored with the models of simulated chain {s + 1}/{n_seeds}")
    out["fidelity"] = fid
    out["trained"] = {k: len(v) for k, v in scores.items()}
    out["adaptation"] = adapt
    labeled = w_real["tx_labeled"] == 1
    if labeled.any():
        out["detection"] = {name: real_detection(v, b_real, labeled, n_boot) for name, v in scores.items()}
    known = w_real["ring_real_pos"] >= 0
    if known.sum() >= 2 and b_real["ring_size"] > 0:
        q_all = dict(data.spend_baselines(b_real))
        if known.sum() >= 20:                            # enough true spends to learn an age law on other rings
            q_all["map_crossfit"] = data.map_crossfit(b_real, known)
        q_all.update({name: np.mean(v, axis=0) for name, v in posts.items()})
        out["spend"] = real_spends(q_all, b_real, known, n_boot)
    import csv
    with open(DIRS["results"] / "chain_scores.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["tx_hash", "block", "n_in", "n_out", "labeled", "label"] + [f"p_{n}" for n in scores])
        hashes = b_real["tx_hash"] if b_real.get("tx_hash") is not None else np.arange(b_real["n_tx"]).astype(str)
        mean_scores = {n: np.mean(v, axis=0) for n, v in scores.items()}
        for row in range(b_real["n_tx"]):
            wr.writerow([hashes[row], int(b_real["block"][row]), int(b_real["n_in"][row]), int(b_real["n_out_tx"][row]),
                         int(labeled[row]), int(b_real["y"][row]) if labeled[row] else ""]
                        + [f"{mean_scores[n][row]:.6f}" for n in mean_scores])
    with open(DIRS["results"] / "chain_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    out["_arrays"] = {"real_age": b_real["e_feat"][:, 0], "real_logd": b_real["e_logd"], "sim_age": sim_age}
    return out


def external_fidelity(seeds: int = 40, generator: str = "g0") -> Path:
    """Frozen simulator, common S0 bins, no fitting or neural training."""
    if not 1 <= seeds <= 40:
        raise ValueError("Expected 1 to 40 replicates")
    cfg = load_config("real")
    kw = sim_kwargs(cfg)
    kw.update(days=3.0)
    if generator == "g1":
        kw.update(warmup_days=7.0, strict_sampling=True)
    elif generator != "g0":
        raise ValueError("Unknown generator")
    starts = (3824520, 3400000, 3500000, 3600000, 3700000)
    expected = (
        "3c30c7db61c53b3edaa18ca63fae6ad5d65b015d66046803d256c651a5369b96",
        "7dd64d86960ab645bb0fcf612fd8e6d71de877cf2652688bffde1642764e469b",
        "44eb55b845e88e791d60a354d54598a6b68850b352644806e0f24f921a37c0f3",
        "7f559ff6788203048f14398356d982e1b1e83fb1eef8f7dce9560c12bde47e34",
        "f88d318278ed860e0095f900c3c51a1e5ca765a87ed28d8a5c7c13e3579e1d6a",
    )

    def features(world: dict) -> dict:
        b = data.build(world, volume_norm=True)
        out = data.structural_features(b)
        out.update({name: b["x"][b["scored"], data.TX_FEATS.index(name)] for name in (
            "log_n_in", "log_n_out", "ring_min_age", "ring_med_age", "ring_mean_logd",
            "log_block_txs", "burst_30", "burst_720")})
        return out

    real = {}
    for start, digest in zip(starts, expected, strict=True):
        path = DIRS["cache"] / f"chain_{start}_2160.npz"
        with path.open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != digest:
                raise ValueError(f"Hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as z:
            w = {k: z[k] for k in z.files}
        real[start] = features(w)
        log(f"External fidelity: loaded {start}")
    ref = real[starts[0]]

    def compare(a: dict, b: dict) -> dict:
        return {k: stats.fixed_distribution_distances(ref[k], a[k], b[k]) for k in ref}

    replicates: dict[str, dict[str, dict]] = {}
    result = {"config": kw, "reference": starts[0], "hashes": dict(zip(starts, expected, strict=True)),
              "real_pairs": {f"{a}_{b}": compare(real[a], real[b]) for a, b in combinations(starts, 2)},
              "replicates": replicates}
    suffix = "" if generator == "g0" else "_g1"
    path = DIRS["results"] / f"external_fidelity{suffix}_{seeds}.json"
    # Save real-real results even if the first simulation is interrupted.
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    offset = 1200 if generator == "g0" else 1400
    for seed in range(offset, offset + seeds):
        w = sim.simulate(sim.SimConfig(seed=seed, **kw))
        f = features(w)
        replicates[str(seed)] = {str(s): compare(real[s], f) for s in starts}
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(path)
        log(f"External fidelity: seed {seed} complete")
    return path


def stagenet_evaluation() -> Path:
    """Verified-label chronological age-only baselines; not the full RingLens model."""
    path = DIRS['cache'] / 'external/stagenet/extracted/dataset.json'
    with path.open('rb') as fh:
        digest = hashlib.file_digest(fh, 'sha256').hexdigest()
    if digest != 'd690aae3ea0934d47f918ff090dc21e8d5d7d8ac7b2fa3e826d1aa44851b8faa':
        raise ValueError('Stagenet hash mismatch')
    rows, counts = data.stagenet_rings(path)
    if counts.get('label_mismatch', 0) or counts.get('conflicting_mapping', 0):
        raise ValueError(f'Ground truth conflict: {counts}')
    heights = np.asarray([r[0] for r in rows])
    ages = np.asarray([r[2] for r in rows])
    y = np.asarray([r[3] for r in rows], dtype=np.int64)
    blocks = np.unique(heights)
    if len(blocks) < 10:
        raise ValueError('Insufficient verified blocks')
    a, b = blocks[int(.6 * len(blocks))], blocks[int(.8 * len(blocks))]
    train, test = heights < a, heights >= b
    x = ages[test]
    target = y[test]
    uniform = np.full(x.shape, 1 / 11)
    newest = (x == x.min(1, keepdims=True)).astype(float)
    newest /= newest.sum(1, keepdims=True)
    freq = np.bincount(y[train], minlength=11) + 1
    position = np.broadcast_to(freq / freq.sum(), x.shape)
    edges = np.unique(np.quantile(np.log1p(ages[train]), np.linspace(0, 1, 33)))
    edges = np.r_[-np.inf, edges[1:-1], np.inf]
    tr_bins = np.searchsorted(edges, np.log1p(ages[train]), side='right') - 1
    real = np.bincount(tr_bins[np.arange(train.sum()), y[train]], minlength=len(edges)-1) + 1
    all_counts = np.bincount(tr_bins.ravel(), minlength=len(edges)-1)
    decoy = all_counts - real + 2
    ratio = (real / real.sum()) / (decoy / decoy.sum())
    p = ratio[np.searchsorted(edges, np.log1p(x), side='right') - 1]
    p /= p.sum(1, keepdims=True)
    result = {"sha256": digest, "counts": counts, "split": {"train": int(train.sum()),
                  "validation": int((~train & ~test).sum()), "test": int(test.sum()), "boundaries": [int(a), int(b)]},
                  "metrics": {name: stats.external_ring_metrics(q, target) for name, q in
                           [('uniform', uniform), ('newest', newest), ('position', position), ('age_map', p)]}}
    out = DIRS['results'] / 'external/stagenet_baselines.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    return out


def documentary_audit(url: str) -> Path:
    """Check existence of documented candidates, not their criminal attribution."""
    import csv
    from zipfile import ZipFile

    root = DIRS['cache'] / 'external/monerovis'
    incoming = json.loads((root / 'wannashift.json').read_text(encoding='utf-8'))['shapeshift_transactions']
    outgoing = json.loads((root / 'xmr_to_bch_transactions_normalized.json').read_text(encoding='utf-8'))
    cases = {r['transaction']: 'documented_exchange' for r in incoming}
    cases.update({r['deposit_txid']: 'documented_exchange' for r in outgoing})
    with ZipFile(root / 'wannacry_monero_tracing-main.zip') as archive:
        name = next(n for n in archive.namelist() if n.endswith('/consolidation_txs.csv'))
        for row in list(csv.reader(archive.read(name).decode().splitlines()))[1:]:
            cases.setdefault(row[0], 'inferred_consolidation')
    heights = data.locate_txs(url, sorted(cases))
    result = {"cases": [{"txid": k, "evidence": v, "height": heights.get(k, -1)} for k, v in sorted(cases.items())],
                  "found": sum(heights.get(k, -1) >= 0 for k in cases), "total": len(cases),
                  "attribution_verified": False}
    out = DIRS['results'] / 'external/wannacry_onchain.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return out


def _external_age_features(ages: np.ndarray) -> np.ndarray:
    """Candidate-local and within-ring public block-age features; no wallet fields."""
    if ages.ndim != 2 or ages.shape[1] != 11 or (ages <= 0).any():
        raise ValueError("Expected positive block ages for 11-member rings")
    x = np.log1p(ages.astype(np.float64))
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
    pos = np.broadcast_to(np.linspace(0, 1, 11), x.shape)
    return np.stack((x, x - x.mean(1, keepdims=True), x - lo, hi - x,
                     (x - lo) / np.maximum(hi - lo, 1e-12), pos), axis=2)


def _external_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def _external_calibrate(logits_val: np.ndarray, y_val: np.ndarray,
                        logits_test: np.ndarray) -> tuple[np.ndarray, float]:
    """A fixed validation-only temperature grid, tie resolved by grid order."""
    choices = (1.0, 0.5, 0.75, 1.5, 2.0, 3.0, 4.0)
    def loss(temp: float) -> float:
        prob = _external_softmax(logits_val / temp)
        return float(-np.log(np.maximum(prob[np.arange(len(y_val)), y_val], 1e-15)).mean())

    temperature = min(choices, key=loss)
    return _external_softmax(logits_test / temperature), temperature


def _external_shared_mlp(x: np.ndarray, y: np.ndarray, x_val: np.ndarray,
                         x_test: np.ndarray, *, seed: int = 42, epochs: int = 20,
                         batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Supervised shared 16-unit tanh scorer, trained by ring cross-entropy with Adam."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Invalid neural baseline budget")
    rng = np.random.default_rng(seed)
    mean = x.mean(axis=(0, 1))
    std = np.maximum(x.std(axis=(0, 1)), 1e-8)
    x = (x - mean) / std
    params = [rng.normal(0, 1 / math.sqrt(x.shape[2]), (x.shape[2], 16)),
              np.zeros(16), rng.normal(0, 0.25, 16)]
    m = [np.zeros_like(q) for q in params]
    v = [np.zeros_like(q) for q in params]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            ix = order[start:start + batch_size]
            xb = x[ix]
            hidden = np.tanh(xb @ params[0] + params[1])
            delta = _external_softmax(hidden @ params[2])
            delta[np.arange(len(ix)), y[ix]] -= 1
            delta /= len(ix)
            grad_hidden = delta[..., None] * params[2] * (1 - hidden ** 2)
            grads = [(xb.reshape(-1, xb.shape[2]).T @ grad_hidden.reshape(-1, 16)) + 1e-4 * params[0],
                     grad_hidden.sum(axis=(0, 1)),
                     (hidden * delta[..., None]).sum(axis=(0, 1)) + 1e-4 * params[2]]
            step += 1
            for j, grad in enumerate(grads):
                m[j] = 0.9 * m[j] + 0.1 * grad
                v[j] = 0.999 * v[j] + 0.001 * grad ** 2
                params[j] -= 0.003 * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
    def predict(features: np.ndarray) -> np.ndarray:
        return np.tanh(((features - mean) / std) @ params[0] + params[1]) @ params[2]

    return predict(x_val), predict(x_test)


def _external_label_free_age(ages: np.ndarray, negatives: np.ndarray, target_ages: np.ndarray,
                              *, iterations: int = 100) -> np.ndarray:
    """Pooled histogram form of the label-free ring likelihood; no true-spend labels.

    A source-only decoy distribution d and real-spend distribution r give a
    ring likelihood proportional to mean(r(age)/d(age)). EM estimates r on
    source rings with a fixed pseudocount; evaluate without target adaptation.
    """
    if (ages.ndim != 2 or negatives.ndim != 2 or target_ages.ndim != 2
            or len(ages) != len(negatives) or not len(ages) or not len(target_ages)
            or min(ages.min(), negatives.min(), target_ages.min()) <= 0 or iterations < 1):
        raise ValueError("Invalid label-free age arrays")
    cuts = np.unique(np.quantile(np.log1p(negatives), np.linspace(0, 1, 33)))
    edges = np.r_[-np.inf, cuts[1:-1], np.inf]
    def bins(a: np.ndarray) -> np.ndarray:
        return np.searchsorted(edges, np.log1p(a), side="right") - 1

    src = bins(ages)
    d = np.bincount(bins(negatives).ravel(), minlength=len(edges) - 1).astype(float) + 1
    d /= d.sum()
    r = d.copy()
    for _ in range(iterations):
        resp = (r / d)[src]
        resp /= resp.sum(1, keepdims=True)
        r = np.bincount(src.ravel(), weights=resp.ravel(), minlength=len(d)) + 1
        r /= r.sum()
    q = (r / d)[bins(target_ages)]
    return q / q.sum(1, keepdims=True)


def _external_source_ages(generator: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Source-only 11-member rings and sampled decoys in block units."""
    if generator not in ("g0", "g1"):
        raise ValueError("Unknown generator")
    kw = sim_kwargs(load_config("real"))
    kw.update(days=3.0, ring_size=11, seed=seed, warmup_days=0.0, strict_sampling=False)
    if generator == "g1":
        kw.update(warmup_days=7.0, strict_sampling=True)
    world = sim.simulate(sim.SimConfig(**kw))
    keep = world["ring_valid"] == 1
    height = world["tx_block"][world["ring_tx"][keep]][:, None]
    ages = height - world["out_block"][world["ring_members"][keep]]
    negatives = height - world["out_block"][world["ring_neg"][keep]]
    return ages, negatives


def _external_extended_metrics(heights: np.ndarray, ages: np.ndarray, y: np.ndarray,
                               boundaries: tuple[int, int], seeds: int) -> dict:
    """Shared split; supervised target baselines and source-only label-free projections."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    if not 1 <= seeds <= 20:
        raise ValueError("Expected 1 to 20 source seeds")
    a, b = boundaries
    tr, va, te = heights < a, (heights >= a) & (heights < b), heights >= b
    if not (tr.any() and va.any() and te.any()):
        raise ValueError("Empty temporal partition")
    xtr, xva, xte = (_external_age_features(ages[mask]) for mask in (tr, va, te))
    yt = y[te]
    x = ages[te]
    newest = (x == x.min(1, keepdims=True)).astype(float)
    newest /= newest.sum(1, keepdims=True)
    freq = np.bincount(y[tr], minlength=11) + 1
    position = np.broadcast_to(freq / freq.sum(), x.shape)
    cuts = np.unique(np.quantile(np.log1p(ages[tr]), np.linspace(0, 1, 33)))
    edges = np.r_[-np.inf, cuts[1:-1], np.inf]
    bins = np.searchsorted(edges, np.log1p(ages[tr]), side="right") - 1
    real = np.bincount(bins[np.arange(tr.sum()), y[tr]], minlength=len(edges) - 1) + 1
    decoy = np.bincount(bins.ravel(), minlength=len(edges) - 1) - real + 2
    age_map = ((real / real.sum()) / (decoy / decoy.sum()))[
        np.searchsorted(edges, np.log1p(x), side="right") - 1]
    age_map /= age_map.sum(1, keepdims=True)
    probabilities = {"uniform": np.full(x.shape, 1 / 11), "newest": newest,
                     "position": position, "age_map": age_map}
    parameters: dict[str, Any] = {}
    with threadpool_limits(limits=4):
        lva, lte = _external_shared_mlp(xtr, y[tr], xva, xte)
        q, temp = _external_calibrate(lva, y[va], lte)
        probabilities["supervised_shared_mlp"] = q
        parameters["supervised_shared_mlp"] = {"seed": 42, "epochs": 20, "hidden": 16, "temperature": temp}
        labels = (np.arange(11)[None, :] == y[tr, None]).ravel().astype(np.int64)
        hgb = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=0.1,
                                             early_stopping=False, random_state=42)
        hgb.fit(xtr.reshape(-1, xtr.shape[2]), labels)
        lva = hgb.decision_function(xva.reshape(-1, xva.shape[2])).reshape(-1, 11)
        lte = hgb.decision_function(xte.reshape(-1, xte.shape[2])).reshape(-1, 11)
        q, temp = _external_calibrate(lva, y[va], lte)
        probabilities["supervised_hgb"] = q
        parameters["supervised_hgb"] = {"seed": 42, "iterations": 100, "max_leaf_nodes": 15, "temperature": temp}
        del xtr, xva, xte
        for generator in ("g0", "g1"):
            name = f"label_free_age_{generator}"
            per_seed = []
            aggregate = np.zeros((len(yt), 11))
            for seed in range(1600, 1600 + seeds):
                src, neg = _external_source_ages(generator, seed)
                q = _external_label_free_age(src, neg, ages[te])
                aggregate += q
                per_seed.append({"seed": seed, "source_rings": len(src),
                                 "metrics": stats.external_ring_metrics(q, yt)})
                log(f"Stagenet source {generator}, seed {seed} complete")
            probabilities[name] = aggregate / seeds
            parameters[name] = {"replicates": per_seed, "source_only": True, "temperature": 1.0,
                                "histogram_bins_max": 32, "em_iterations": 100}
    return {"parameters": parameters, "metrics": {name: stats.external_ring_metrics(q, yt)
            for name, q in probabilities.items()}, "paired_nll_vs_uniform": {
                name: stats.external_paired_nll(q, yt, heights[te]) for name, q in probabilities.items()},
            "paired_nll_vs_age_map": {name: stats.external_paired_nll(q, yt, heights[te], reference=age_map)
                                     for name, q in probabilities.items()}}


def stagenet_extended(seeds: int = 5) -> Path:
    """Exploratory external partial-feature evaluation, separate from historic outputs."""
    if not 1 <= seeds <= 20:
        raise ValueError("Expected 1 to 20 source seeds")
    path = DIRS["cache"] / "external/stagenet/extracted/dataset.json"
    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if digest != "d690aae3ea0934d47f918ff090dc21e8d5d7d8ac7b2fa3e826d1aa44851b8faa":
        raise ValueError("Stagenet hash mismatch")
    coverage: dict[int, dict[str, int]] = {}
    rows, counts = data.stagenet_rings(path, coverage=coverage)
    expected = {"rings": 248723, "verified_label": 170986, "unverified_label": 77735, "missing_label": 2}
    if counts != expected:
        raise ValueError(f"Ground-truth inventory differs from frozen pilot: {counts}")
    heights = np.asarray([row[0] for row in rows], dtype=np.int64)
    ages = np.asarray([row[2] for row in rows], dtype=np.int64)
    y = np.asarray([row[3] for row in rows], dtype=np.int64)
    del rows
    a, b = 1107497, 1116926
    train, validation, test = heights < a, (heights >= a) & (heights < b), heights >= b
    if tuple(int(m.sum()) for m in (train, validation, test)) != (96121, 33390, 41475):
        raise ValueError("Unexpected frozen split")
    coverage_split: dict[str, dict[str, Any]] = {}
    for name, lo, hi in (("train", -1, a), ("validation", a, b), ("test", b, math.inf)):
        entries = [v for h, v in coverage.items() if lo <= h < hi]
        total = sum(v["rings"] for v in entries)
        verified = sum(v["verified"] for v in entries)
        coverage_split[name] = {"all_rings": total, "verified": verified,
                                "verification_fraction": verified / total}
    if (sum(v["all_rings"] for v in coverage_split.values()) != counts["rings"]
            or sum(v["verified"] for v in coverage_split.values()) != counts["verified_label"]):
        raise ValueError("Coverage accounting mismatch")
    evaluation = _external_extended_metrics(heights, ages, y, (a, b), seeds)
    prior_path = DIRS["results"] / "external" / "stagenet_baselines.json"
    baseline_reproduced = None
    if prior_path.exists():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        if prior["sha256"] != digest:
            raise ValueError("Historical baseline dataset mismatch")
        for name in ("uniform", "newest", "position", "age_map"):
            for metric, value in prior["metrics"][name].items():
                if not math.isclose(evaluation["metrics"][name][metric], value, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"Historical baseline mismatch: {name}/{metric}")
        baseline_reproduced = True
    result = {"sha256": digest, "counts": counts, "boundaries": [a, b], "coverage": coverage_split,
              "historical_baselines_reproduced": baseline_reproduced,
              "exploratory": True, "full_ringlens": False, "aml_validation": False,
              "features": "public block ages and within-ring position; source transfer uses age only",
              "target_test_previously_inspected": True,
              "environment": {"python": platform.python_version(),
                              **{name: importlib.metadata.version(name) for name in
                                 ("numpy", "scipy", "scikit-learn", "ijson", "threadpoolctl")}},
              "source_configuration": {**sim_kwargs(load_config("real")), "days": 3.0, "ring_size": 11,
                                       "g0": {"warmup_days": 0.0, "strict_sampling": False},
                                       "g1": {"warmup_days": 7.0, "strict_sampling": True}},
              **evaluation}
    out = DIRS["results"] / "external" / f"stagenet_extended_{seeds}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out)
    return out


def documentary_summary() -> Path:
    """Aggregate the existing documentary audit; one incident, not an AML performance test."""
    source = DIRS["results"] / "external" / "wannacry_onchain.json"
    raw = source.read_bytes()
    audit = json.loads(raw)
    cases = audit["cases"]
    if (audit["attribution_verified"] is not False or len(cases) != audit["total"]
            or len({c["txid"] for c in cases}) != len(cases)
            or sum(c["height"] >= 0 for c in cases) != audit["found"]
            or any(c["evidence"] not in ("documented_exchange", "inferred_consolidation") for c in cases)):
        raise ValueError("Invalid documentary inventory")
    by_evidence = {}
    for name in ("documented_exchange", "inferred_consolidation"):
        subset = [c for c in cases if c["evidence"] == name]
        by_evidence[name] = {"listed": len(subset), "located": sum(c["height"] >= 0 for c in subset)}
    # Group by source evidence only. Exchange direction was not retained in the prior audit.
    root = DIRS["cache"] / "external" / "monerovis"
    incoming_path = root / "wannashift.json"
    outgoing_path = root / "xmr_to_bch_transactions_normalized.json"
    directions = None
    if incoming_path.exists() and outgoing_path.exists():
        incoming_raw, outgoing_raw = incoming_path.read_bytes(), outgoing_path.read_bytes()
        incoming = {r["transaction"] for r in json.loads(incoming_raw)["shapeshift_transactions"]}
        outgoing = {r["deposit_txid"] for r in json.loads(outgoing_raw)}
        expected = {c["txid"] for c in cases if c["evidence"] == "documented_exchange"}
        if (incoming | outgoing) != expected or incoming & outgoing:
            raise ValueError("Documentary direction provenance mismatch")
        directions = {"exchange_payout_records": len(incoming), "exchange_deposit_records": len(outgoing),
                      "source_sha256": {"wannashift.json": hashlib.sha256(incoming_raw).hexdigest(),
                                        "xmr_to_bch_transactions_normalized.json":
                                            hashlib.sha256(outgoing_raw).hexdigest()}}
    result = {"source_sha256": hashlib.sha256(raw).hexdigest(), "listed": len(cases),
              "located": audit["found"], "by_evidence": by_evidence, "source_directions": directions,
              "independent_incidents": 1, "attribution_verified": False,
              "negative_labels_available": False, "aml_metrics_estimable": False,
              "interpretation": "Documentary corroboration of existence only; no model scores or AML ground truth."}
    out = source.with_name("wannacry_documentary_summary.json")
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out)
    return out


def _external_block_consistency(q: np.ndarray, outputs: np.ndarray, heights: np.ndarray,
                                *, causal: bool, iterations: int = 3) -> np.ndarray:
    """Soft single-spend control; same-block rings never inform one another online."""
    flat = outputs.ravel()
    n = int(flat.max()) + 1
    work = q.copy()
    if causal:
        h = np.repeat(heights, q.shape[1])
        order = np.lexsort((h, flat))
        o, t = flat[order], h[order]
        starts = np.flatnonzero(np.r_[True, (o[1:] != o[:-1]) | (t[1:] != t[:-1])])
        first = np.repeat(starts, np.diff(np.r_[starts, len(order)]))
        out_starts = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
        origin = np.repeat(out_starts, np.diff(np.r_[out_starts, len(order)]))
        for _ in range(iterations):
            prefix = np.r_[0., np.cumsum(work.ravel()[order])]
            adjusted = np.empty(flat.size)
            adjusted[order] = q.ravel()[order] / (1 + np.maximum(prefix[first] - prefix[origin], 0))
            work = adjusted.reshape(q.shape)
            work /= work.sum(1, keepdims=True)
    else:
        for _ in range(iterations):
            mass = np.bincount(flat, weights=work.ravel(), minlength=n)
            work /= np.maximum(mass[outputs], 1)
            work /= work.sum(1, keepdims=True)
    return work


def _external_target_neural(train: np.ndarray, negatives: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Age-only RingScorer, target unlabeled rings, fixed synthetic decoy reference."""
    if not HAS_TORCH:
        raise RuntimeError('PyTorch required')
    torch.manual_seed(42)
    cuts = np.unique(np.quantile(np.log1p(negatives), np.linspace(0, 1, 33)))
    edges = np.r_[-np.inf, cuts[1:-1], np.inf]
    counts = np.bincount(np.searchsorted(edges, np.log1p(negatives), side='right').ravel() - 1,
                         minlength=len(edges) - 1) + 1
    density = counts / counts.sum()
    def features(candidate_ages: np.ndarray) -> torch.Tensor:
        age = np.log1p(candidate_ages)
        log_density = np.log(density[np.searchsorted(edges, age, side='right') - 1])
        return torch.tensor(np.stack((age / 10, log_density / 10), axis=-1), dtype=torch.float32)

    scorer = nets.RingScorer(16, 8, 2, 'age', 6., 0.)
    opt = torch.optim.Adam(scorer.net.parameters(), lr=0.003)
    x, neg = features(train), features(negatives.reshape(-1))
    rng = np.random.default_rng(42)
    for _ in range(10):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 1024):
            batch = x[order[start:start + 1024]]
            ref = neg[rng.integers(len(neg), size=16384)]
            r = 6 * torch.tanh(scorer.net(batch).squeeze(-1) / 6)
            d = 6 * torch.tanh(scorer.net(ref).squeeze(-1) / 6)
            loss = -(torch.logsumexp(r, dim=1).mean() - math.log(11) -
                     torch.logsumexp(d, dim=0) + math.log(len(ref)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    scorer.eval()
    with torch.no_grad():
        return np.concatenate([torch.softmax(6 * torch.tanh(scorer.net(features(chunk)).squeeze(-1) / 6),
                                              dim=1).numpy().astype(float)
                               for chunk in np.array_split(target, max(1, math.ceil(len(target) / 4096)))])


def stagenet_relational() -> Path:
    """Exploratory public-ring controls; no AML or full graph classifier evaluation."""
    from threadpoolctl import threadpool_limits

    path = DIRS['cache'] / 'external/stagenet/extracted/dataset.json'
    with path.open('rb') as fh:
        digest = hashlib.file_digest(fh, 'sha256').hexdigest()
    if digest != 'd690aae3ea0934d47f918ff090dc21e8d5d7d8ac7b2fa3e826d1aa44851b8faa':
        raise ValueError('Stagenet hash mismatch')
    verified_images: list[str] = []
    rows, counts = data.stagenet_rings(path, verified_images=verified_images)
    heights, ages, outputs, identities = data.stagenet_public_rings(path)
    lookup = {image: i for i, image in enumerate(identities)}
    ix = np.asarray([lookup[image] for image in verified_images])
    if not np.array_equal(ages[ix], np.asarray([row[2] for row in rows])):
        raise ValueError('Public ring alignment mismatch')
    if len(heights) != 248723 or len(ix) != 170986:
        raise ValueError('Unexpected public or verified ring count')
    y = np.asarray([row[3] for row in rows])
    verified = np.zeros(len(heights), dtype=bool)
    verified[ix] = True
    a, b = 1107497, 1116926
    tr = heights[ix] < a
    te = heights[ix] >= b
    test_ix, yt = ix[te], y[te]
    x = ages[ix[tr]]
    cuts = np.unique(np.quantile(np.log1p(x), np.linspace(0, 1, 17)))
    edges = np.r_[-np.inf, cuts[1:-1], np.inf]
    bins = np.searchsorted(edges, np.log1p(x), side='right') - 1
    k = len(edges) - 1
    pos = np.broadcast_to(np.arange(11), bins.shape)
    true = np.bincount((bins[np.arange(len(x)), y[tr]] * 11 + y[tr]), minlength=k * 11) + 1
    total = np.bincount((bins * 11 + pos).ravel(), minlength=k * 11)
    decoy = total - true + 2
    ratio = (true / true.sum()) / (decoy / decoy.sum())
    joint = ratio[(np.searchsorted(edges, np.log1p(ages[test_ix]), side='right') - 1) * 11 + np.arange(11)]
    joint /= joint.sum(1, keepdims=True)
    with threadpool_limits(limits=4):
        _, neg = _external_source_ages('g1', 1700)
        em = _external_label_free_age(ages[heights < a], neg[np.arange(int((heights < a).sum())) % len(neg)], ages)
        neural = _external_target_neural(ages[heights < a], neg, ages)
    probabilities = {'age_position': joint, 'target_em': em[test_ix], 'target_neural': neural[test_ix],
                     'neural_causal': _external_block_consistency(neural, outputs, heights, causal=True)[test_ix],
                     'neural_retrospective': _external_block_consistency(neural, outputs, heights, causal=False)[test_ix]}
    selection = {}
    for name, mask in [('train', heights < a), ('validation', (heights >= a) & (heights < b)), ('test', heights >= b)]:
        selection[name] = {str(flag): {'rings': int((mask & (verified == flag)).sum()),
                                      'median_age_quantiles': np.quantile(np.median(ages[mask & (verified == flag)], axis=1),
                                                                         [0.1, 0.5, 0.9]).tolist()}
                           for flag in (True, False)}
    result = {'sha256': digest, 'counts': counts, 'exploratory': True, 'full_ringlens': False,
              'aml_validation': False, 'decoy_reference': 'G1 seed 1700, not a Stagenet decoy oracle',
              'selection': selection, 'metrics': {name: stats.external_ring_metrics(q, yt) for name, q in probabilities.items()},
              'bootstrap_sensitivity': {name: {str(width): stats.external_paired_nll(q, yt, heights[test_ix], width=width)
                                                for width in (360, 720, 1440)} for name, q in probabilities.items()}}
    out = DIRS['results'] / 'external/stagenet_relational.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(out)
    return out


def confirmatory_summary() -> Path:
    """Frozen paired AP analysis; reject missing, duplicate or nonfinite observations."""
    contrasts = ("hgb", "gnn_uniform", "graph_uniform_consistency", "graph_permuted")
    rows = []
    for generator in ("g0", "g1"):
        profile = f"confirmatory_{generator}"
        cfg = load_config(profile)
        expected = set(range(1000, 1020))
        store = Store(DIRS["results"] / f"runs_{profile}.jsonl")
        if store.done != {("main", seed) for seed in expected}:
            raise ValueError(f"Incomplete campaign: {profile}")
        values = {}
        models = set(cfg["experiments"]["baselines"] + cfg["experiments"]["variants"])
        for row in store.rows:
            if row.get("exp") != "main" or row.get("setting") != "transfer":
                continue
            key = (row["seed"], row["variant"])
            if key in values or not math.isfinite(float(row["pr_auc"])):
                raise ValueError(f"Invalid AP observation: {key}")
            values[key] = float(row["pr_auc"])
        if set(values) != {(seed, model) for seed in expected for model in models}:
            raise ValueError(f"Unexpected observation set: {profile}")
        for baseline in contrasts:
            diff = np.array([values[seed, "graph_only"] - values[seed, baseline] for seed in sorted(expected)])
            lo, hi = stats.bootstrap_ci(diff, seed=42)
            rows.append({"generator": generator, "baseline": baseline, "mean_diff": float(diff.mean()),
                             "ci95": [float(lo), float(hi)], "wins": int((diff > 0).sum()),
                             "p": stats.sign_flip_pvalue(diff)})
    for row, adjusted in zip(rows, stats.holm([row["p"] for row in rows]), strict=True):
        row["holm_p"] = adjusted
    path = DIRS["results"] / "confirmatory_summary.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    return path
