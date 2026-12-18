"""Observable features, graph tensors, splits and the real-chain adapter (NumPy only).

Everything here is computed from fields that a passive observer of the Monero
chain can read.  Hidden simulator state (actors, true spends, typologies) is
copied into separate arrays that are only used as labels or for evaluation.

Design notes
------------
* Every ring member becomes one candidate edge ``source tx -> spending tx``.
  The model later puts a posterior over the candidates of each ring; this
  module only prepares the evidence.
* The age of a candidate is measured on the same clock the reference wallet
  uses: output counts converted to seconds with the average output time and
  counted back from the newest spendable output.  On that clock the decoy law
  has a closed form, so its log-density is a feature (and the denominator of
  the likelihood ratio that drives the MAP baseline).
* Edge features never depend on the other members of the same ring.  That
  keeps the label-free objective exact: synthetic decoys drawn from the public
  algorithm are described with the same features as real ring members.
"""
from __future__ import annotations

import csv
import http.client
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from . import sim

TX_FEATS = (["log_n_in", "log_n_out"] + [f"fee_cluster_{i}" for i in range(9)] + [f"extra_{i}" for i in range(5)]
            + ["add_keys", "log_fee", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "log_block_txs", "log_block_gap",
               "burst_30", "burst_720", "has_rings", "ring_min_age", "ring_med_age", "ring_mean_logd", "ring_max_merge",
               "ring_fp_match", "ring_cb_frac", "ring_src_div"])
RING_DEPENDENT = [TX_FEATS.index(n) for n in TX_FEATS if n.startswith("ring_")]
EDGE_FEATS = ["log_age", "logd", "log_age_blocks", "is_coinbase", "merge", "fp_match", "fp_match_nonstd",
              "log_refs_before", "src_special"]
SPLIT_UNUSED, SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = 0, 1, 2, 3
ACTIVITY_FEATS = ("log_block_txs", "burst_30", "burst_720")   # what ``drop_activity`` hides from the models


# --------------------------------------------------------------------------- helpers
def _group_count_before(keys: np.ndarray) -> np.ndarray:
    """For each element (in array order) the number of earlier elements with the same key."""
    order = np.argsort(keys, kind="stable")
    k = keys[order]
    start = np.r_[True, k[1:] != k[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(k.size), 0))
    out = np.empty(k.size, dtype=np.int64)
    out[order] = np.arange(k.size) - first
    return out


def _lookup(sorted_keys: np.ndarray, values: np.ndarray, query: np.ndarray, default=0) -> np.ndarray:
    if sorted_keys.size == 0:
        return np.full(query.shape, default, dtype=values.dtype if values.size else np.int64)
    pos = np.minimum(np.searchsorted(sorted_keys, query), sorted_keys.size - 1)
    return np.where(sorted_keys[pos] == query, values[pos], default)


def _edge_block(w: dict, members: np.ndarray, pair_keys, pair_cnt, own_pairs, refs_before=None) -> dict:
    """Describe a [R, K] matrix of candidate outputs (actual ring members or synthetic decoys)."""
    n_r, k = members.shape
    ring = np.repeat(np.arange(n_r), k)
    out = members.reshape(-1)
    dst = w["ring_tx"][ring]
    src = w["out_tx"][out]
    n_tx = w["tx_block"].shape[0]
    usable, avg_dt = w["ring_usable"][ring], w["ring_avg_dt"][ring]
    gidx = w["out_gidx"][out] if "out_gidx" in w else out
    age = np.maximum(usable - 1 - gidx, 0.0) * avg_dt                # wallet clock, seconds past unlock
    logd = sim.wallet2_age_logpdf(age)
    age_blk = np.maximum(w["tx_block"][dst] - w["out_block"][out] - sim.LOCK, 0)
    ext = src < 0
    s = np.where(ext, 0, src)
    key = dst * np.int64(n_tx + 1) + s
    c = _lookup(pair_keys, pair_cnt, key)
    own = np.isin(ring * np.int64(n_tx + 1) + s, own_pairs)
    merge = np.where(ext, 0, np.maximum(c - own.astype(np.int64), 0))
    fc, ex = w["tx_fc"], w["tx_extra"]
    match = (~ext) & (fc[s] == fc[dst]) & (ex[s] == ex[dst])
    nonstd = (fc[dst] >= 4) | (ex[dst] != 0)
    special = (~ext) & (w["tx_scored"][s] == 0)
    rb = refs_before if refs_before is not None else np.zeros(out.size)
    feat = np.stack([np.log1p(age), logd, np.log1p(age_blk), w["out_cb"][out].astype(np.float64),
                     np.minimum(merge, 3) / 3.0, match.astype(np.float64), (match & nonstd).astype(np.float64),
                     np.log1p(rb), special.astype(np.float64)], axis=1).astype(np.float32)
    return {"ring": ring, "dst": dst, "src": src, "out": out, "feat": feat, "age": age, "logd": logd}


def _art_features(w: dict, e: dict, n_tx: int) -> np.ndarray:
    """Hop statistics in the spirit of the ART graph features (Venturi et al., 2025)."""
    def stats(v, idx):
        cnt = np.maximum(np.bincount(idx, minlength=n_tx), 1)
        mean = np.bincount(idx, weights=v, minlength=n_tx) / cnt
        var = np.maximum(np.bincount(idx, weights=v * v, minlength=n_tx) / cnt - mean ** 2, 0)
        mn = np.full(n_tx, np.inf); np.minimum.at(mn, idx, v)
        mx = np.full(n_tx, -np.inf); np.maximum.at(mx, idx, v)
        has = np.bincount(idx, minlength=n_tx) > 0
        return [np.where(has, x, 0.0) for x in (mean, np.sqrt(var), mn, mx)]

    base = [w["tx_n_in"].astype(float), w["tx_n_out"].astype(float), np.log(np.maximum(w["tx_fee"], 1)).astype(float)]
    if e["dst"].size == 0:
        return np.stack(base + [np.zeros(n_tx)] * 13, axis=1).astype(np.float32)
    dst, src = e["dst"], np.where(e["src"] < 0, 0, e["src"])
    gap = np.log1p(np.maximum(w["tx_block"][dst] - w["out_block"][e["out"]], 0).astype(float))
    n_o = int(e["out"].max()) + 1
    pairs = np.asarray(dst, dtype=np.int64) * n_o + np.asarray(e["out"], dtype=np.int64)   # (tx, output) keys
    uniq = np.bincount(np.floor_divide(np.unique(pairs), n_o), minlength=n_tx).astype(float)
    cols = base + [uniq] + stats(gap, dst) + stats(w["tx_n_in"][src].astype(float), dst) + stats(
        w["tx_n_out"][src].astype(float), dst)
    return np.stack(cols, axis=1).astype(np.float32)


# --------------------------------------------------------------------------- main builder
VOLUME_WINDOW = 720           # blocks (about a day) over which the recent volume of a chain is measured


def recent_activity(blk: np.ndarray, scored: np.ndarray, n_blocks: int, window: int,
                    include_own: bool) -> tuple[np.ndarray, np.ndarray]:
    """For every transaction: the number of scored transactions in the last ``window`` blocks before its
    own block (and in that block too with ``include_own``), and the number of blocks counted.  Only the
    past is used, so the value of a transaction never depends on later blocks."""
    per_block = np.bincount(blk[scored], minlength=n_blocks).astype(np.float64)
    cum = np.r_[0.0, np.cumsum(per_block)]
    b = np.minimum(blk, n_blocks - 1)
    hi = b + 1 if include_own else b
    lo = np.maximum(b - window, 0)
    return cum[hi] - cum[lo], (hi - lo).astype(np.float64)


def build(w: dict, splits=(0.10, 0.60, 0.75), volume_norm: bool | None = None) -> dict:
    """Turn a world into model-ready arrays.  ``splits`` = (warm-up end, train end, validation end) as
    fractions of the chain length; the rest is the temporal test period.

    With ``volume_norm`` (default: the ``volume_norm`` entry of the world's configuration) the three
    activity features are measured against the chain's own recent activity: ``log_block_txs`` against the
    average block of the last day, ``burst_30`` and ``burst_720`` as the share of all transactions of the
    same windows.  A scaled-down simulated economy and the full main chain are then described on the
    same scale.  The feature names do not change."""
    w = dict(w)
    if volume_norm is None:
        volume_norm = bool(w.get("config", {}).get("volume_norm", False))
    n_tx = w["tx_block"].shape[0]
    n_blocks = w["block_t"].shape[0]
    blk = w["tx_block"]
    w["tx_fc"] = sim.fee_cluster(w["tx_fee"])
    scored = w["tx_scored"] == 1
    mem = w["ring_members"]
    n_r, s = mem.shape
    has_rings = s > 0 and n_r > 0

    # ---- candidate edges (actual ring members) and synthetic decoys
    if has_rings:
        ring0 = np.repeat(np.arange(n_r), s)
        src0 = w["out_tx"][mem.reshape(-1)]
        ok = src0 >= 0
        pr = np.unique(ring0[ok] * np.int64(n_tx + 1) + src0[ok])              # unique (ring, source tx)
        pv = w["ring_tx"][pr // (n_tx + 1)] * np.int64(n_tx + 1) + pr % (n_tx + 1)
        pair_keys, pair_cnt = np.unique(pv, return_counts=True)                  # rings of v touching u
        refs = _group_count_before(mem.reshape(-1))
        e = _edge_block(w, mem, pair_keys, pair_cnt, pr, refs)
        e["real"] = (np.arange(s)[None, :] == w["ring_real_pos"][:, None]).reshape(-1).astype(np.int64)
        neg = w.get("ring_neg", np.zeros((n_r, 0), dtype=np.int64))
        if neg.shape[1] > 0:
            # prior references of a synthetic candidate: rings before this one that contain it
            flat = mem.reshape(-1)
            order = np.argsort(flat, kind="stable")
            so, sr = flat[order], ring0[order]
            comp = so * np.int64(n_r + 1) + sr
            q = neg.reshape(-1) * np.int64(n_r + 1) + np.repeat(np.arange(n_r), neg.shape[1])
            neg_refs = np.searchsorted(comp, q, side="left") - np.searchsorted(so, neg.reshape(-1), side="left")
            n = _edge_block(w, neg, pair_keys, pair_cnt, pr, neg_refs)
        else:
            n = None
    else:
        z = np.zeros(0, dtype=np.int64)
        e = {"ring": z, "dst": z, "src": z, "out": z, "feat": np.zeros((0, len(EDGE_FEATS)), np.float32), "age": np.zeros(0),
                 "logd": np.zeros(0), "real": z}
        n = None

    # ---- transaction features
    t = w["block_t"][np.minimum(blk, n_blocks - 1)]
    n_in, n_out = w["tx_n_in"], w["tx_n_out"]
    fc_oh = np.eye(9)[w["tx_fc"]]
    ex_oh = np.eye(5)[np.minimum(w["tx_extra"], 4)]
    blk_txs = np.bincount(blk[scored], minlength=n_blocks)[blk]
    gap = np.diff(w["block_t"], prepend=w["block_t"][0] - sim.BLOCK_S)[np.minimum(blk, n_blocks - 1)]
    sig = w["tx_fc"] * 1000 + w["tx_extra"] * 100 + np.minimum(n_in, 3) * 10 + np.minimum(n_out, 4)
    b30, b720 = np.zeros(n_tx), np.zeros(n_tx)
    for g in np.unique(sig[scored]):                                   # same-signature activity before the tx
        idx = np.flatnonzero((sig == g) & scored)
        bb = blk[idx]
        hi = np.searchsorted(bb, bb, side="left")
        b30[idx] = hi - np.searchsorted(bb, bb - 30, side="left")
        b720[idx] = hi - np.searchsorted(bb, bb - 720, side="left")
    ring_cols = np.zeros((n_tx, 7))
    if has_rings:
        dst = np.asarray(e["dst"], dtype=np.int64)
        la = e["feat"][:, 2].astype(np.float64)
        cnt = np.maximum(np.bincount(dst, minlength=n_tx), 1)
        mn = np.full(n_tx, np.inf); np.minimum.at(mn, dst, la)
        order = np.lexsort((la, dst))                                   # median log-age per transaction
        starts = np.searchsorted(dst[order], np.arange(n_tx), side="left")
        n_members = np.bincount(dst, minlength=n_tx)
        med = np.where(n_members > 0, la[order][np.minimum(starts + n_members // 2, la.size - 1)], 0.0)
        mxm = np.zeros(n_tx); np.maximum.at(mxm, dst, e["feat"][:, 4].astype(np.float64))
        src_pairs = np.unique(dst * np.int64(n_tx + 1) + np.asarray(e["src"], dtype=np.int64) + 1) // (n_tx + 1)
        ring_cols = np.stack([np.where(n_members > 0, mn, 0.0), med,
                              np.bincount(dst, weights=np.clip(e["logd"], -40, 0), minlength=n_tx) / cnt,
                              mxm, np.bincount(dst, weights=e["feat"][:, 5], minlength=n_tx) / cnt,
                              np.bincount(dst, weights=e["feat"][:, 3], minlength=n_tx) / cnt,
                              np.bincount(src_pairs, minlength=n_tx) / cnt], axis=1)
    if volume_norm:                                                 # counts in units of the chain's recent volume
        day_txs, day_blocks = recent_activity(blk, scored, n_blocks, VOLUME_WINDOW, include_own=True)
        tot30, _ = recent_activity(blk, scored, n_blocks, 30, include_own=False)
        tot720, _ = recent_activity(blk, scored, n_blocks, 720, include_own=False)
        act = (blk_txs * day_blocks / np.maximum(day_txs, 1.0),    # this block against the average block
               b30 / np.maximum(tot30, 1.0), b720 / np.maximum(tot720, 1.0))   # share of recent activity
    else:
        act = (blk_txs, b30, b720)
    x = np.column_stack([np.log1p(np.minimum(n_in, 64)), np.log1p(np.minimum(n_out, 32)), fc_oh, ex_oh,
                         w["tx_addk"], np.log(np.maximum(w["tx_fee"], 1)),
                         np.sin(2 * np.pi * t / 86400), np.cos(2 * np.pi * t / 86400),
                         np.sin(2 * np.pi * t / 604800), np.cos(2 * np.pi * t / 604800),
                         np.log1p(act[0]), np.log(np.maximum(gap, 1.0)), np.log1p(act[1]), np.log1p(act[2]),
                         np.full(n_tx, float(has_rings)), ring_cols]).astype(np.float32)
    assert x.shape[1] == len(TX_FEATS)

    frac = blk / float(n_blocks)
    split = np.full(n_tx, SPLIT_UNUSED, dtype=np.int64)
    split[(frac >= splits[0]) & (frac < splits[1])] = SPLIT_TRAIN
    split[(frac >= splits[1]) & (frac < splits[2])] = SPLIT_VAL
    split[frac >= splits[2]] = SPLIT_TEST
    split[~scored] = SPLIT_UNUSED

    return {
        "x": x, "art": _art_features(w, e, n_tx), "y": w.get("tx_label", np.zeros(n_tx, np.int64)).astype(np.int64),
        "scored": scored, "split": split, "block": blk.astype(np.int64), "time": t,
        "typology": w.get("tx_typology", np.full(n_tx, -1)), "campaign": w.get("tx_campaign", np.full(n_tx, -1)),
        "hardneg": w.get("tx_hardneg", np.zeros(n_tx, np.int64)), "role": w.get("tx_role", np.zeros(n_tx, np.int64)),
        "ring_tx": w["ring_tx"], "ring_size": int(s), "n_tx": n_tx, "n_out": int(w["out_tx"].shape[0]),
        "ring_real_out": w.get("ring_real_out"), "ring_valid": w.get("ring_valid", np.ones(n_r, np.int64)),
        "e_ring": e["ring"], "e_dst": e["dst"], "e_src": e["src"], "e_out": e["out"], "e_feat": e["feat"], "e_real": e["real"],
        "e_age": e["age"], "e_logd": e["logd"],
        "n_ring": None if n is None else n["ring"], "n_dst": None if n is None else n["dst"],
        "n_src": None if n is None else n["src"], "n_feat": None if n is None else n["feat"],
        "n_age": None if n is None else n["age"], "n_logd": None if n is None else n["logd"],
        "seq": np.flatnonzero(scored), "tx_extra_raw": w.get("tx_extra_raw"), "world_hash": w.get("world_hash", ""),
        "n_in": n_in.astype(np.int64), "n_out_tx": n_out.astype(np.int64), "fc": w["tx_fc"], "extra": w["tx_extra"],
        "fee": w["tx_fee"], "tx_hash": w.get("tx_hash"), "burst30": b30, "burst720": b720,
        "config": w.get("config", {}),
    }


def fit_scaler(b: dict, mask: np.ndarray | None = None) -> dict:
    """Standardization statistics from training transactions only (never from validation or test).

    With ``drop_activity`` in the configuration of the training world, the scaler also records the
    activity features; ``apply_scaler`` then sets them to zero, so no model sees them.  They stay in
    ``b["x"]``, where the fidelity audit still measures them.  The scaler travels with every fitted model,
    so a real segment scored by that model is treated the same way."""
    m = (b["split"] == SPLIT_TRAIN) if mask is None else mask
    xs = b["x"][m]
    mu, sd = xs.mean(0), xs.std(0)
    oh = [i for i, nme in enumerate(TX_FEATS) if nme.startswith(("fee_cluster_", "extra_")) or nme in (
        "add_keys", "has_rings", "hour_sin", "hour_cos", "dow_sin", "dow_cos")]
    mu[oh], sd[oh] = 0.0, 1.0
    off = [TX_FEATS.index(nme) for nme in ACTIVITY_FEATS] if b.get("config", {}).get("drop_activity") else []
    out = {"x_mu": mu, "x_sd": np.where(sd < 1e-6, 1.0, sd), "x_off": np.asarray(off, dtype=np.int64)}
    for key in ("e_feat", "art"):
        v = b[key]
        sel = m if key == "art" else m[b["e_dst"]]
        if v.shape[0] == 0 or not sel.any():
            out[key + "_mu"], out[key + "_sd"] = np.zeros(v.shape[1]), np.ones(v.shape[1])
            continue
        vv = v[sel]
        mu2, sd2 = vv.mean(0), vv.std(0)
        if key == "e_feat":
            keep = [EDGE_FEATS.index(k) for k in ("is_coinbase", "merge", "fp_match", "fp_match_nonstd", "src_special")]
            mu2[keep], sd2[keep] = 0.0, 1.0
        out[key + "_mu"], out[key + "_sd"] = mu2, np.where(sd2 < 1e-6, 1.0, sd2)
    return out


def apply_scaler(b: dict, sc: dict) -> dict:
    b = dict(b)
    x = ((b["x"] - sc["x_mu"]) / sc["x_sd"]).astype(np.float32)
    off = sc.get("x_off", np.zeros(0, dtype=np.int64))
    if off.size:
        x[:, off] = 0.0                                  # features the models must not see
    b["x"] = x
    b["art"] = ((b["art"] - sc["art_mu"]) / sc["art_sd"]).astype(np.float32)
    b["e_feat"] = ((b["e_feat"] - sc["e_feat_mu"]) / sc["e_feat_sd"]).astype(np.float32)
    if b.get("n_feat") is not None:
        b["n_feat"] = ((b["n_feat"] - sc["e_feat_mu"]) / sc["e_feat_sd"]).astype(np.float32)
    return b


# --------------------------------------------------------------------------- spend inference without learning
def segment_softmax(logit: np.ndarray, seg: np.ndarray, n_seg: int) -> np.ndarray:
    mx = np.full(n_seg, -np.inf)
    np.maximum.at(mx, seg, logit)
    ex = np.exp(logit - mx[seg])
    return ex / np.bincount(seg, weights=ex, minlength=n_seg)[seg]


def sinkhorn_np(q: np.ndarray, ring: np.ndarray, out: np.ndarray, n_ring: int, n_out: int, iters: int = 5,
                clamp: np.ndarray | None = None) -> np.ndarray:
    """Project ring posteriors onto { each ring sums to 1, each output is spent at most once }.

    Alternating KL projections (row normalization, then capping of over-subscribed columns).  ``clamp``
    marks candidates known to be the true spend (side information); they are pinned to 1 and the
    known spend is thereby ruled out as a decoy elsewhere - the classical chain reaction, made soft.
    Reference implementation; the model uses the differentiable twin in ``model.py``.
    """
    q = q.astype(np.float64).copy()
    if clamp is not None:
        known_ring = np.bincount(ring, weights=clamp, minlength=n_ring) > 0
        known_out = np.bincount(out, weights=clamp, minlength=n_out) > 0
        q = np.where(known_ring[ring], clamp.astype(np.float64), q)
        q = np.where(known_out[out] & (clamp == 0), 0.0, q)
    for _ in range(iters):
        col = np.bincount(out, weights=q, minlength=n_out)
        q = q / np.maximum(col, 1.0)[out]
        row = np.bincount(ring, weights=q, minlength=n_ring)
        q = q / np.maximum(row, 1e-12)[ring]
    return q


def out_order(out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort flattened candidates by (output, ring) and locate the start of every output's group."""
    order = np.argsort(out, kind="stable")
    so = out[order]
    start = np.r_[True, so[1:] != so[:-1]] if so.size else np.zeros(0, dtype=bool)
    first = np.maximum.accumulate(np.where(start, np.arange(so.size), 0)) if so.size else np.zeros(0, dtype=np.int64)
    return order.astype(np.int64), first.astype(np.int64)


def causal_consistency_np(q: np.ndarray, ring: np.ndarray, out: np.ndarray, n_ring: int, iters: int = 3) -> np.ndarray:
    """Reference implementation of the online consistency step (see ``model.causal_consistency``)."""
    base = q.astype(np.float64)
    work = base.copy()
    order, first = out_order(out)
    for _ in range(iters):
        qs = work[order]
        before = np.cumsum(qs) - qs
        free = 1.0 / (1.0 + np.maximum(before - before[first], 0.0))
        adj = np.zeros_like(work)
        adj[order] = base[order] * free
        work = adj / np.maximum(np.bincount(ring, weights=adj, minlength=n_ring), 1e-12)[ring]
    return work


def spend_baselines(b: dict, log_ratio_fn=None) -> dict:
    """Posteriors over ring members from classical heuristics.

    * ``uniform``  - 1 / ring size (what ring signatures promise).
    * ``newest``   - all mass on the youngest member (Kumar et al., Moser et al.).
    * ``map``      - Bayes rule with a real-spend age density supplied by ``log_ratio_fn`` (log r - log d),
                     i.e. the MAP decoder attack of Aeeneh et al. used in the OSPEAD study.
    """
    r = b["e_ring"]
    n_r = b["ring_tx"].shape[0]
    s = b["ring_size"]
    out = {"uniform": np.full(r.shape, 1.0 / max(s, 1))}
    age = b["e_age"]
    mn = np.full(n_r, np.inf)
    np.minimum.at(mn, r, age)
    newest = (age == mn[r]).astype(np.float64)
    out["newest"] = newest / np.bincount(r, weights=newest, minlength=n_r)[r]
    if log_ratio_fn is not None:
        out["map"] = segment_softmax(log_ratio_fn(age, b["e_logd"]), r, n_r)
    return out


def fit_age_ratio(age: np.ndarray, real: np.ndarray, bins: int = 48):
    """Histogram estimate of log r(age) from known true spends; returns a function age -> log r - log d."""
    la = np.log1p(age)
    edges = np.linspace(0.0, max(la.max(), 1.0) + 1e-6, bins + 1)
    hr, _ = np.histogram(la[real == 1], edges)
    width = np.expm1(edges[1:]) - np.expm1(edges[:-1])
    log_r = np.log((hr + 1.0) / (hr.sum() + bins) / np.maximum(width, 1e-9))

    def fn(a, ld):
        k = np.clip(np.searchsorted(edges, np.log1p(a), side="right") - 1, 0, bins - 1)
        return log_r[k] - ld
    return fn


def spend_per_ring(q: np.ndarray, b: dict) -> dict[str, np.ndarray]:
    """Per ring: top-1 hit (shared among tied members), log-loss of the true spend and effective ring size."""
    r, real = b["e_ring"], b["e_real"]
    n_r = b["ring_tx"].shape[0]
    mx = np.zeros(n_r)
    np.maximum.at(mx, r, q)
    p_true = np.bincount(r, weights=q * real, minlength=n_r)
    hit = (p_true >= mx - 1e-12) & (p_true > 0)
    ties = np.bincount(r, weights=(q >= mx[r] - 1e-12).astype(float), minlength=n_r)
    ent = -np.bincount(r, weights=np.where(q > 0, q * np.log(np.maximum(q, 1e-300)), 0.0), minlength=n_r)
    return {"top1": np.where(hit, 1.0 / np.maximum(ties, 1.0), 0.0), "nll": -np.log(np.maximum(p_true, 1e-12)),
                "eff_ring": np.exp(ent)}


def spend_metrics(q: np.ndarray, b: dict, mask_ring: np.ndarray | None = None) -> dict:
    """Top-1 accuracy, log-loss and effective anonymity-set size of a ring posterior."""
    if b["e_ring"].size == 0:
        return {"top1": float("nan"), "nll": float("nan"), "eff_ring": float("nan"), "n": 0}
    keep = (b["ring_valid"] == 1) if mask_ring is None else (mask_ring & (b["ring_valid"] == 1))
    per = spend_per_ring(q, b)
    return {"top1": float(per["top1"][keep].mean()), "nll": float(per["nll"][keep].mean()),
                "eff_ring": float(per["eff_ring"][keep].mean()), "n": int(keep.sum())}


def map_crossfit(b: dict, known: np.ndarray, folds: int = 2, seed: int = 0) -> np.ndarray:
    """MAP decoder whose real-spend age law is learned from known true spends of *other* rings.

    The known rings are split into ``folds`` groups; the age law used for one group is estimated from
    the others, so no ring is decoded with a law that has seen its own true spend.  Rings without a
    known spend get the law estimated from all known spends.  Returns a posterior over all candidates.
    """
    r = b["e_ring"]
    n_r = b["ring_tx"].shape[0]
    ids = np.flatnonzero(known)
    fold = np.full(n_r, -1, dtype=np.int64)
    fold[ids] = np.random.default_rng([seed, 1618]).permutation(ids.size) % folds
    q = np.zeros(r.size)
    for k in range(-1, folds):
        fit_on = (fold[r] >= 0) & (fold[r] != k)
        ratio = fit_age_ratio(b["e_age"][fit_on], b["e_real"][fit_on])
        qk = segment_softmax(ratio(b["e_age"], b["e_logd"]), r, n_r)
        q = np.where(fold[r] == k, qk, q)
    return q


# --------------------------------------------------------------------------- real chain adapter (monerod RPC)
# The real dataset of this project is the Monero main chain itself, read from a monerod node.  It is
# public, complete and reproducible by anyone, and it is the only source that reflects real Monero use.
# Fixed-ring-size eras are supported: ring size 11 (from the October 2018 fork) and 16 (from the
# August 2022 fork, height 2,688,888).  Three kinds of ground truth can be attached:
#   * none            -> fidelity audit, label-free training of the ring posterior, scoring;
#   * labels CSV      -> ``txid,label[,typology,campaign]`` for transactions known to be illicit/licit
#                        (for example the WannaCry 2.0 transactions documented by Bax, 2021);
#   * true-spend CSV  -> ``txid,input_index,real_global_index`` or ``key_image,real_global_index``,
#                        from the analyst's own wallets or from a published ground-truth set.
LABEL_LAYOUTS = (("txid", "label"),)
SPEND_LAYOUTS = (("txid", "input_index", "real_global_index"), ("key_image", "real_global_index"))


def read_table(path: str, layouts: tuple[tuple[str, ...], ...]) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    """Rows of a ground-truth CSV (header names are case-insensitive, rows starting with # are comments)
    and the first accepted column layout that the header contains."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = [c.strip().lower() for c in (reader.fieldnames or [])]
        rows = []
        for raw in reader:
            row = {str(k).strip().lower(): (v or "").strip() for k, v in raw.items() if k is not None}
            first = next(iter(row.values()), "")
            if first and not first.startswith("#"):
                rows.append(row)
    for layout in layouts:
        if set(layout) <= set(cols):
            return rows, layout
    wanted = " or ".join(",".join(lay) for lay in layouts)
    raise ValueError(f"{path}: the header must contain the columns {wanted}; it has {','.join(cols)}")


def locate_txs(url: str, txids: list[str], batch: int = 100) -> dict[str, int]:
    """Block height of every transaction hash the node knows (to choose a segment that contains them)."""
    heights: dict[str, int] = {}
    for i in range(0, len(txids), batch):
        res = _rpc(url, "/get_transactions", {"txs_hashes": txids[i:i + batch]})
        for tx in res.get("txs", []) or []:
            heights[str(tx.get("tx_hash", "")).lower()] = int(tx.get("block_height", -1))
    return heights


def _rpc(url: str, path: str, payload: dict, timeout: float = 120.0, retries: int = 5) -> dict:
    """One RPC call; failures are retried after 2, 4, 8 and 16 seconds (public nodes limit their rate)."""
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except (
            OSError,
            urllib.error.URLError,
            http.client.HTTPException,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as e:
            err = e
            if attempt + 1 < retries:
                time.sleep(2.0 ** (attempt + 1))
    raise RuntimeError(f"monerod RPC {path} failed after {retries} attempts: {err}") from err


NODE_LIST_URL = "https://xmr.ditatompel.com/api/v1/nodes"   # public list of monitored Monero nodes


def public_nodes(list_url: str = NODE_LIST_URL, timeout: float = 30.0) -> list[str]:
    """Addresses of public mainnet nodes on the clear web, most reliable first.

    The list is read from a public node monitor.  Its format is not part of any standard, so every
    object that carries a host name and a port is taken, and the fields that the monitor documents
    (network, availability, uptime) are used when present.  Nothing is trusted beyond that: every node
    is still probed before use, and the data are checked by their own consistency.
    """
    req = urllib.request.Request(list_url, headers={"Accept": "application/json", "User-Agent": "RingLens"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        doc = json.loads(r.read().decode())
    found: list[tuple[float, str]] = []

    def visit(obj: Any) -> None:
        if isinstance(obj, dict):
            host, port = obj.get("hostname") or obj.get("host"), obj.get("port")
            if host and port:
                host = str(host)
                ok = (str(obj.get("nettype", "mainnet")).lower() == "mainnet"
                      and not host.endswith((".onion", ".i2p")) and not obj.get("is_tor", False)
                      and obj.get("is_available", obj.get("available", True)) not in (False, 0)
                      and not obj.get("is_spy_node", False))
                if ok:
                    scheme = "https" if str(obj.get("protocol", "http")).lower() == "https" else "http"
                    found.append((float(obj.get("uptime", 0) or 0), f"{scheme}://{host}:{int(str(port))}"))
            for v in obj.values():
                visit(v)
        elif isinstance(obj, list):
            for v in obj:
                visit(v)
    visit(doc)
    seen: set[str] = set()
    out = []
    for _, url in sorted(found, key=lambda t: -t[0]):
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def node_height(url: str, timeout: float = 20.0) -> int | None:
    """Current chain height reported by a node, or None if it does not answer properly."""
    try:
        res = _rpc(url, "/get_height", {}, timeout=timeout, retries=1)
    except RuntimeError:
        return None
    h = res.get("height")
    return int(h) if res.get("status") == "OK" and isinstance(h, int) and h > 0 else None


def find_partial(folder: str, blocks: int) -> tuple[int, int] | None:
    """An interrupted reading of ``blocks`` blocks in ``folder``: (start, end) of the newest one."""
    best: tuple[float, int, int] | None = None
    if not os.path.isdir(folder):
        return None
    for name in os.listdir(folder):
        if name.startswith("chain_") and name.endswith(f"_{blocks}.npz.partial.jsonl"):
            path = os.path.join(folder, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    head = json.loads(fh.readline() or "{}")
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(head.get("start"), int) and head.get("end") == head["start"] + blocks:
                mtime = os.path.getmtime(path)
                if best is None or mtime > best[0]:
                    best = (mtime, head["start"], head["end"])
    return None if best is None else (best[1], best[2])


def _read_partial(path: str, start: int, end: int) -> list[dict[str, Any]]:
    """Blocks already read into an interrupted segment file: consecutive heights from ``start`` only.
    A file written for another segment, or a damaged last line, is ignored from that point on."""
    records: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as fh:
            header = json.loads(fh.readline() or "{}")
            if header.get("start") != start or header.get("end") != end:
                return []
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    break
                if rec.get("h") != start + len(records):
                    break
                records.append(rec)
    except (OSError, json.JSONDecodeError):
        return []
    return records


def _extra_class(extra: list[int]) -> tuple[int, int]:
    """Classify tx_extra into the observable classes used by the simulator; returns (class, add_keys).

    0 = tx public key + short (encrypted payment id) nonce, 1 = public key only, 2 = additional public
    keys, 3 = unknown tags, 4 = long nonce (legacy payment id or arbitrary data).  Bytes are only
    inspected structurally; their content is never interpreted, stored or shown to anyone.
    """
    i, tags, addk, long_nonce = 0, [], 0, False
    n = len(extra)
    while i < n:
        tag = extra[i]
        tags.append(tag)
        if tag == 0x01:
            i += 33
        elif tag == 0x02:
            ln = extra[i + 1] if i + 1 < n else 0
            long_nonce |= ln > 9
            i += 2 + ln
        elif tag == 0x04:
            cnt = extra[i + 1] if i + 1 < n else 0
            addk = 1
            i += 2 + 32 * cnt
        elif tag == 0x00:
            i += 1
        else:
            return 3, addk
    if long_nonce:
        return 4, addk
    if 0x04 in tags:
        return 2, addk
    return (0 if 0x02 in tags else 1), addk


def tx_weight_estimate(n_in: int, n_out: int, ring: int) -> int:
    """Approximate size in bytes of a CLSAG + Bulletproofs+ transaction (used when a node returns
    pruned transactions and the exact size is unknown).  1-in/2-out with ring 16 gives ~1.5 kB."""
    padded = 1 << max(1, math.ceil(math.log2(max(n_out, 2))))
    proof = 32 * (2 * math.ceil(math.log2(64 * padded)) + 6)
    return int(60 + n_in * (32 * (ring + 2) + 32 + 3 * ring) + 73 * n_out + proof)


def load_chain(url: str, start: int, end: int, n_neg: int = 16, seed: int = 0, batch: int = 100,
               labels_csv: str | None = None, spends_csv: str | None = None, cache: str | None = None,
               progress: Callable[[int, int], None] | None = None, note: Callable[[str], None] | None = None) -> dict:
    """Read blocks [start, end) from a monerod node and return a world in the simulator's schema.

    Only public data is read and nobody is identified.  Outputs created before ``start`` are kept as
    external candidates: their age is known from the cumulative output distribution, their source
    transaction is not read.  Transactions whose rings do not have the era's ring size are dropped.

    With ``cache``, every block is appended to ``<cache>.partial.jsonl`` as soon as it is read, so an
    interrupted reading (a dropped connection, Ctrl+C) continues where it stopped when the same call is
    made again; the finished segment is stored in ``cache`` and the partial file is removed.
    """
    if cache and os.path.exists(cache):
        with np.load(cache, allow_pickle=False) as z:
            w = {k: z[k] for k in z.files}
        w["ring_size"] = int(w["ring_size"])
        w["config"] = {"source": "cache", "start": int(start), "end": int(end)}
        return _attach_labels(w, labels_csv, spends_csv)
    dist = _rpc(url, "/json_rpc", {"jsonrpc": "2.0", "id": "0", "method": "get_output_distribution",
                                   "params": {"amounts": [0], "cumulative": True, "from_height": 0,
                                              "to_height": end - 1}})["result"]["distributions"][0]
    base = int(dist.get("start_height", 0))
    cum_all = np.zeros(end, dtype=np.int64)
    dd = np.asarray(dist["distribution"], dtype=np.int64)[: end - base]
    cum_all[base:base + dd.size] = dd
    block_t: list[float] = []
    txs: list[dict[str, Any]] = []
    unreadable = 0
    partial = f"{cache}.partial.jsonl" if cache else None
    done = _read_partial(partial, start, end) if partial and os.path.exists(partial) else []
    for rec in done:
        block_t.append(float(rec["t"]))
        txs.extend(rec["txs"])
        unreadable += int(rec["unreadable"])
    with (
        open(partial, "w", encoding="utf-8")
        if partial
        else nullcontext(None)
    ) as fh:
        if fh is not None:
            fh.write(
                json.dumps(
                    {"start": start, "end": end, "format": 1}
                ) + "\n"
            )
            for rec in done:
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if done and note:
                note(
                    f"resuming an interrupted reading: "
                    f"{len(done)} of {end - start} blocks already read"
                )
        for h in range(start + len(done), end):
            blk = _rpc(url, "/json_rpc", {"jsonrpc": "2.0", "id": "0", "method": "get_block", "params": {"height": h}})[
                "result"]
            t_block = float(blk["block_header"]["timestamp"])
            hashes = blk.get("tx_hashes", []) or []
            block_txs: list[dict[str, Any]] = []
            lost = 0
            for i in range(0, len(hashes), batch):
                res = _rpc(url, "/get_transactions", {"txs_hashes": hashes[i:i + batch], "decode_as_json": True})
                for tx in res.get("txs", []) or []:
                    if not tx.get("as_json"):             # a node that cannot decode the transaction
                        lost += 1
                        continue
                    j = json.loads(tx["as_json"])
                    keys = [v["key"] for v in j["vin"] if "key" in v]
                    block_txs.append({
                        "h": h, "hash": str(tx.get("tx_hash", "")).lower(),
                        "rings": [np.cumsum(np.asarray(k["key_offsets"], dtype=np.int64)).tolist() for k in keys],
                        "images": [str(k.get("k_image", "")).lower() for k in keys],
                        "outs": [int(o) for o in tx.get("output_indices", [])], "n_out": len(j["vout"]),
                        "fee": int(j.get("rct_signatures", {}).get("txnFee", 0)),
                        "size": len(tx.get("as_hex", "")) // 2, "extra": [int(x) for x in j.get("extra", [])]})
            block_t.append(t_block)
            txs.extend(block_txs)
            unreadable += lost
            if fh is not None:                       # the block is on disk before the next one is asked for
                fh.write(json.dumps({"h": h, "t": t_block, "unreadable": lost, "txs": block_txs}) + "\n")
                fh.flush()
            if progress:
                progress(h - start + 1, end - start)
    sizes = [len(r) for t in txs for r in t["rings"]]
    s = int(np.bincount(sizes).argmax()) if sizes else 0
    n_read = len(txs)
    txs = [t for t in txs if t["rings"] and all(len(r) == s for r in t["rings"])]
    n_tx = len(txs)
    rel = np.asarray([t["h"] - start for t in txs], dtype=np.int64)
    ring_tx = np.asarray([i for i, t in enumerate(txs) for _ in t["rings"]], dtype=np.int64)
    mem_g = np.asarray([r for t in txs for r in t["rings"]], dtype=np.int64).reshape(-1, max(s, 1))[:, :s]
    hh = np.asarray([t["h"] for t in txs], dtype=np.int64)[ring_tx] if n_tx else np.zeros(0, np.int64)
    usable = np.maximum(cum_all[np.maximum(hh - sim.LOCK, 0)], 1).astype(np.float64)
    year = int(365 * 86400 / sim.BLOCK_S)
    avg_dt = sim.BLOCK_S * np.minimum(hh, year) / np.maximum(
        cum_all[np.maximum(hh - 1, 0)] - np.where(hh > year, cum_all[np.maximum(hh - year - 1, 0)], 0), 1)
    rng = np.random.default_rng([seed, 31337])
    neg_g = np.zeros((mem_g.shape[0], n_neg), dtype=np.int64)
    for k in range(n_neg):                           # synthetic decoys from the public reference algorithm
        todo = np.arange(mem_g.shape[0])
        for _ in range(60):
            if todo.size == 0:
                break
            c = sim.pick_outputs(rng, np.zeros(todo.size, np.int64), usable[todo], avg_dt[todo], cum_all,
                          np.zeros(todo.size, bool))
            good = c >= 0
            neg_g[todo[good], k] = c[good]
            todo = todo[~good]
    own_g = np.asarray([g for t in txs for g in t["outs"]], dtype=np.int64)
    own_t = np.asarray([i for i, t in enumerate(txs) for _ in t["outs"]], dtype=np.int64)
    glob = np.unique(np.concatenate([mem_g.reshape(-1), neg_g.reshape(-1), own_g]))
    out_tx = np.full(glob.size, -1, dtype=np.int64)
    out_tx[np.searchsorted(glob, own_g)] = own_t
    out_h = np.searchsorted(cum_all, glob, side="right")
    cls = [_extra_class(t["extra"]) for t in txs]
    n_in = np.asarray([len(t["rings"]) for t in txs], dtype=np.int64)
    n_out = np.asarray([t["n_out"] for t in txs], dtype=np.int64)
    size = np.asarray([t["size"] if t["size"] > 0 else tx_weight_estimate(int(a), int(o), s)
                       for t, a, o in zip(txs, n_in, n_out)], dtype=np.float64)
    w: dict[str, Any] = {
        "block_t": np.asarray(block_t), "tx_block": rel, "tx_time": np.asarray(block_t)[rel] if n_tx else np.zeros(0),
        "tx_fee": np.rint(np.asarray([t["fee"] for t in txs], dtype=np.float64) / 1000.0 / size).astype(np.int64),
        "tx_extra": np.asarray([c[0] for c in cls], dtype=np.int64), "tx_addk": np.asarray([c[1] for c in cls], dtype=np.int64),
        "tx_n_in": n_in, "tx_n_out": n_out, "tx_scored": np.ones(n_tx, dtype=np.int64), "tx_label": np.zeros(n_tx, dtype=np.int64),
        "tx_hash": np.asarray([t["hash"] for t in txs], dtype="U64"),
        "ring_key_image": np.asarray([k for t in txs for k in t["images"]], dtype="U64"),
        "read_counts": np.asarray([n_read, n_tx, unreadable], dtype=np.int64),
        "out_tx": out_tx, "out_block": (out_h - start).astype(np.int64), "out_gidx": glob.astype(np.float64),
        "out_cb": np.zeros(glob.size, dtype=np.int64), "ring_tx": ring_tx, "ring_size": np.int64(s),
        "ring_members": np.searchsorted(glob, mem_g), "ring_neg": np.searchsorted(glob, neg_g),
        "ring_real_pos": np.full(mem_g.shape[0], -1, dtype=np.int64), "ring_usable": usable, "ring_avg_dt": avg_dt,
        "ring_valid": np.ones(mem_g.shape[0], dtype=np.int64), "ring_in_index": _group_count_before(ring_tx),
    }
    if cache:
        np.savez_compressed(cache, **w)
        if partial and os.path.exists(partial):
            os.remove(partial)
    w["ring_size"] = int(s)
    w["config"] = {"source": url, "start": int(start), "end": int(end)}
    return _attach_labels(w, labels_csv, spends_csv)


def _attach_labels(w: dict, labels_csv: str | None, spends_csv: str | None) -> dict:
    """Join optional ground truth supplied by the analyst and record how much of it the segment covers.

    Labels are matched on the transaction hash.  True spends are matched on the transaction hash and
    the input position, or on the key image of the input; the global index of the real output must be
    one of the members of that ring.  ``w["ground_truth"]`` counts every row that matched or not.
    """
    n_tx, n_r = w["tx_block"].shape[0], w["ring_tx"].shape[0]
    w["tx_label"] = np.zeros(n_tx, dtype=np.int64)
    w["tx_typology"] = np.full(n_tx, -1, dtype=np.int64)
    w["tx_campaign"] = np.full(n_tx, -1, dtype=np.int64)
    w["tx_hardneg"] = np.zeros(n_tx, dtype=np.int64)
    w["tx_labeled"] = np.zeros(n_tx, dtype=np.int64)
    w["ring_real_pos"] = np.full(n_r, -1, dtype=np.int64)
    if "ring_key_image" not in w:                        # segments cached by an earlier version
        w["ring_key_image"] = np.full(n_r, "", dtype="U64")
    report: dict[str, Any] = {"labels_file": labels_csv or "", "labels_rows": 0, "labels_matched": 0, "labeled_illicit": 0,
                                  "labeled_licit": 0, "spends_file": spends_csv or "", "spends_rows": 0, "spends_matched": 0,
                                  "spends_outside_segment": 0, "spends_not_a_member": 0}
    pos = {str(h).lower(): i for i, h in enumerate(w["tx_hash"].tolist())} if "tx_hash" in w else {}
    if labels_csv:
        rows, _ = read_table(labels_csv, LABEL_LAYOUTS)
        for row in rows:
            report["labels_rows"] += 1
            lab = int(row["label"])
            if lab not in (0, 1):
                raise ValueError(f"{labels_csv}: label must be 0 (licit) or 1 (illicit), got {row['label']!r}")
            i = pos.get(row["txid"].lower())
            if i is None:
                continue
            if w["tx_labeled"][i]:
                raise ValueError(f"Duplicate ground-truth transaction: {row['txid']}")
            w["tx_label"][i], w["tx_labeled"][i] = lab, 1
            w["tx_typology"][i] = int(row.get("typology") or -1)
            w["tx_campaign"][i] = int(row.get("campaign") or -1)
            report["labels_matched"] += 1
        labeled = w["tx_labeled"] == 1
        report["labeled_illicit"] = int((labeled & (w["tx_label"] == 1)).sum())
        report["labeled_licit"] = int((labeled & (w["tx_label"] == 0)).sum())
    if spends_csv:
        rows, layout = read_table(spends_csv, SPEND_LAYOUTS)
        first = np.searchsorted(w["ring_tx"], np.arange(n_tx), side="left")
        gid = (w["out_gidx"][w["ring_members"]] if "out_gidx" in w else w["ring_members"]).astype(np.int64)
        by_image = {str(k): r for r, k in enumerate(w["ring_key_image"].tolist()) if k}
        for row in rows:
            report["spends_rows"] += 1
            r: int | None = None
            if layout[0] == "key_image":
                r = by_image.get(row["key_image"].lower())
            else:
                i = pos.get(row["txid"].lower())
                if i is not None:
                    input_index = int(row["input_index"])
                    if input_index < 0:
                        raise ValueError("Negative input_index")
                    ring_idx = int(first[i]) + input_index
                    if 0 <= ring_idx < n_r and w["ring_tx"][ring_idx] == i:   # else: input outside this tx
                        r = ring_idx
            if r is None:
                report["spends_outside_segment"] += 1
                continue
            hit = np.flatnonzero(gid[r] == int(row["real_global_index"]))
            if hit.size:
                if w["ring_real_pos"][r] >= 0:
                    raise ValueError(f"Duplicate ground-truth ring: {r}")
                w["ring_real_pos"][r] = int(hit[0])
                report["spends_matched"] += 1
            else:
                report["spends_not_a_member"] += 1
    w["ground_truth"] = report
    return w


def write_mock_ground_truth(src: dict, start_block: int, folder: str, seed: int = 0, n_pos: int = 40,
                            n_neg: int = 400, n_spends: int = 300) -> tuple[str, str]:
    """Ground-truth files for a simulated chain served by ``MockNode``, in the layouts an analyst uses
    for the real chain (labels by hash, true spends by key image).  Only for checking the real-data
    path end to end: the numbers it produces are not results."""
    rng = np.random.default_rng([seed, 2718])
    os.makedirs(folder, exist_ok=True)
    inside = (src["tx_block"] >= start_block) & (src["tx_scored"] == 1)
    pos = np.flatnonzero(inside & (src["tx_label"] == 1))
    neg = np.flatnonzero(inside & (src["tx_label"] == 0))
    pos = rng.permutation(pos)[:n_pos]
    neg = rng.permutation(neg)[:n_neg]
    labels = os.path.join(folder, "mock_labels.csv")
    with open(labels, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["txid", "label", "typology", "campaign"])
        for i in np.sort(np.r_[pos, neg]):
            ill = int(src["tx_label"][i]) == 1
            wr.writerow([f"{int(i):064x}", int(ill), int(src["tx_typology"][i]) if ill else "",
                         int(src["tx_campaign"][i]) if ill else ""])
    rings = np.flatnonzero(inside[src["ring_tx"]] & (src.get("ring_valid", np.ones(src["ring_tx"].shape[0])) == 1))
    rings = np.sort(rng.permutation(rings)[:n_spends])
    spends = os.path.join(folder, "mock_spends.csv")
    with open(spends, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["key_image", "real_global_index"])
        for r in rings:
            wr.writerow([f"{int(r):064x}", int(src["ring_real_out"][r])])
    return labels, spends


class MockNode:
    """A tiny local HTTP server that answers the three monerod calls used by ``load_chain`` with the
    content of a simulated world, in the daemon's JSON layout.  It lets anyone exercise the complete
    real-data path (and the test-suite verify it) without running a Monero node."""

    def __init__(self, w: dict, start_height: int = 1000):
        self.w, self.start = w, int(start_height)

    def __enter__(self):
        import http.server
        import threading
        w, h0 = self.w, self.start
        n_blocks = w["block_t"].shape[0]
        cum = np.cumsum(np.bincount(w["out_block"], minlength=n_blocks)).astype(np.int64)
        tx_of_block = [np.flatnonzero((w["tx_block"] == b) & (w["tx_scored"] == 1)) for b in range(n_blocks)]
        ring_first = np.searchsorted(w["ring_tx"], np.arange(w["tx_block"].shape[0]), side="left")
        out_first = np.searchsorted(w["out_tx"], np.arange(w["tx_block"].shape[0]), side="left")

        def tx_json(i: int) -> dict:
            n_in, n_out = int(w["tx_n_in"][i]), int(w["tx_n_out"][i])
            vin = []
            for r in range(int(ring_first[i]), int(ring_first[i]) + n_in):
                g = w["ring_members"][r]
                vin.append({"key": {"amount": 0, "key_offsets": np.diff(np.r_[0, g]).tolist(), "k_image": f"{r:064x}"}})
            extra = [1] + [0] * 32 + ([2, 9, 1] + [0] * 8 if int(w["tx_extra"][i]) == 0 else [])
            if int(w["tx_extra"][i]) == 2:
                extra += [4, 1] + [0] * 32
            elif int(w["tx_extra"][i]) == 3:
                extra += [222, 1, 0]
            elif int(w["tx_extra"][i]) == 4:
                extra += [2, 33] + [0] * 33
            size = tx_weight_estimate(n_in, n_out, int(w["ring_size"]))
            body = {"version": 2, "unlock_time": 0, "vin": vin, "vout": [{"amount": 0}] * n_out, "extra": extra,
                    "rct_signatures": {"type": 6, "txnFee": int(w["tx_fee"][i]) * 1000 * size}}
            return {"tx_hash": f"{i:064x}", "as_json": json.dumps(body), "as_hex": "00" * size,
                    "block_height": h0 + int(w["tx_block"][i]),
                    "output_indices": list(range(int(out_first[i]), int(out_first[i]) + n_out))}

        class Handler(http.server.BaseHTTPRequestHandler):
            def answer_post(self) -> None:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/get_transactions":
                    res = {"status": "OK", "txs": [tx_json(int(h, 16)) for h in req["txs_hashes"]]}
                elif self.path == "/get_height":
                    res = {"status": "OK", "height": h0 + n_blocks}
                elif req.get("method") == "get_output_distribution":
                    to = req["params"]["to_height"] - h0
                    res = {"result": {"status": "OK", "distributions": [
                        {"amount": 0, "base": 0, "start_height": h0, "distribution": cum[: to + 1].tolist()}]}}
                else:
                    b = req["params"]["height"] - h0
                    res = {"result": {"status": "OK", "block_header": {"height": h0 + b, "timestamp": float(w["block_t"][b])},
                                      "tx_hashes": [f"{int(i):064x}" for i in tx_of_block[b]]}}
                out = json.dumps(res).encode()
                self.send_response_only(200)              # unlike send_response, writes no access-log line
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_POST = answer_post                         # the name http.server dispatches POST requests to

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        return self

    def __exit__(self, *exc):
        self.srv.shutdown()
        self.srv.server_close()


def fidelity_stats(w: dict) -> dict:
    """Marginal statistics used to compare a simulated world with a real chain segment."""
    scored = w["tx_scored"] == 1
    n_in, n_out = w["tx_n_in"][scored], w["tx_n_out"][scored]
    days = (w["block_t"][-1] - w["block_t"][0]) / 86400.0
    out = {"tx_per_day": float(scored.sum() / max(days, 1e-9)),
               "share_1in": float((n_in == 1).mean()), "share_2in": float((n_in == 2).mean()),
               "share_2out": float((n_out == 2).mean()), "mean_in": float(n_in.mean()), "mean_out": float(n_out.mean()),
               "share_std_fee": float((sim.fee_cluster(w["tx_fee"][scored]) < 4).mean())}
    if w["ring_members"].shape[1] == 0:
        return out
    age = (w["tx_block"][w["ring_tx"]][:, None] - w["out_block"][w["ring_members"]]).reshape(-1)
    return {**out, "member_age_q": [float(v) for v in np.quantile(age, [0.1, 0.25, 0.5, 0.75, 0.9])]}


def capacity_diagnostics(q: np.ndarray, b: dict) -> dict:
    """Full-segment soft assignment residuals, not a feasibility certificate."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if q.size != b["e_out"].size or not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("Invalid candidate weights")
    col = np.bincount(b["e_out"], weights=q, minlength=b["n_out"])
    row = np.bincount(b["e_ring"], weights=q, minlength=b["ring_tx"].size)
    excess = np.maximum(col - 1.0, 0.0)
    return {"capacity_max_excess": float(excess.max(initial=0)),
            "capacity_excess_mass": float(excess.sum()),
            "capacity_violating_outputs": int(np.count_nonzero(excess > 1e-6)),
            "capacity_referenced_outputs": int(np.count_nonzero(col)),
            "capacity_row_error": float(np.abs(row - 1).max(initial=0))}


def structural_features(b: dict) -> dict[str, np.ndarray]:
    """Observable candidate graph statistics; no hidden labels or true edges."""
    src = np.asarray(b["e_src"], dtype=np.int64)
    dst, out = b["e_dst"], b["e_out"]
    n = b["n_tx"]
    keep = src >= 0
    pairs = np.unique(src[keep] * np.int64(n) + dst[keep])
    indeg = np.bincount(pairs % n, minlength=n)
    outdeg = np.bincount(pairs // n, minlength=n)
    reuse = np.unique(out, return_counts=True)[1]
    ext = np.bincount(dst, weights=(~keep).astype(float), minlength=n)
    total = np.bincount(dst, minlength=n)
    two = np.bincount(pairs % n, weights=indeg[pairs // n], minlength=n)
    mask = b["scored"]
    return {"candidate_reuse": reuse, "unique_indegree": indeg[mask],
            "unique_outdegree": outdeg[mask], "external_fraction": (ext / np.maximum(total, 1))[mask],
            "two_hop_paths": two[mask], "candidate_multiplicity": ((total - ext) / np.maximum(indeg, 1))[mask]}


def stagenet_rings(
    path: Path, *, coverage: dict[int, dict[str, int]] | None = None,
    verified_images: list[str] | None = None,
) -> tuple[list[tuple[int, str, list[int], int]], dict[str, int]]:
    """Two-pass streaming audit; private output mappings are evaluation-only."""
    from collections import Counter

    import ijson

    mapping = {}
    conflicts = set()
    with path.open('rb') as fh:
        for _, tx in ijson.kvitems(fh, ''):
            key, image = tx.get('Output_Pub_Key'), tx.get('Output_Key_Img')
            if isinstance(key, str) and isinstance(image, str) and len(key) == len(image) == 64:
                if image in mapping and mapping[image] != key:
                    conflicts.add(image)
                mapping[image] = key
    counts = Counter()
    rows = []
    seen = set()
    with path.open('rb') as fh:
        for txid, tx in ijson.kvitems(fh, ''):
            if tx.get('Network') != 'stagenet':
                raise ValueError('Unexpected network')
            height = int(tx['Block_Number'])
            for ring in tx.get('Inputs', []):
                counts['rings'] += 1
                by_block = coverage.setdefault(height, {"rings": 0, "verified": 0}) if coverage is not None else None
                if by_block is not None:
                    by_block["rings"] += 1
                image = ring['Key_Image']
                if image in seen:
                    counts['duplicate_key_image'] += 1
                    continue
                seen.add(image)
                members = ring['Ring_Members']
                label = ring.get('Ring_no/Ring_size')
                if not label:
                    counts['missing_label'] += 1
                    continue
                pos, size = map(int, label.split('/'))
                if size != 11 or len(members) != size or not 1 <= pos <= size:
                    raise ValueError('Invalid ring label')
                keys = [m['public_key'] for m in members]
                ages = [height - int(m['block_no']) for m in members]
                if len(set(keys)) != size or min(ages) <= 0:
                    raise ValueError('Invalid candidate set')
                if image in conflicts:
                    counts['conflicting_mapping'] += 1
                    continue
                if image not in mapping:
                    counts['unverified_label'] += 1
                    continue
                if mapping[image] != keys[pos - 1]:
                    counts['label_mismatch'] += 1
                    continue
                counts['verified_label'] += 1
                if by_block is not None:
                    by_block["verified"] += 1
                rows.append((height, txid, ages, pos - 1))
                if verified_images is not None:
                    verified_images.append(image)
    return rows, dict(counts)


def stagenet_public_rings(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Read public candidates only, including rings without verifiable labels."""
    import ijson

    ids: dict[str, int] = {}
    heights, ages, outputs, identities = [], [], [], []
    seen = set()
    with path.open('rb') as fh:
        for _, tx in ijson.kvitems(fh, ''):
            if tx.get('Network') != 'stagenet':
                raise ValueError('Unexpected network')
            height = int(tx['Block_Number'])
            for ring in tx.get('Inputs', []):
                image = ring['Key_Image']
                members = ring['Ring_Members']
                keys = [m['public_key'] for m in members]
                age = tuple(height - int(m['block_no']) for m in members)
                if image in seen or len(keys) != 11 or len(set(keys)) != 11 or min(age) <= 0:
                    raise ValueError('Invalid public ring')
                seen.add(image)
                heights.append(height)
                ages.append(age)
                outputs.append([ids.setdefault(k, len(ids)) for k in keys])
                identities.append(image)
    return np.asarray(heights), np.asarray(ages), np.asarray(outputs), identities
