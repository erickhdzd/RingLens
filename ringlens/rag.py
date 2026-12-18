"""Retrieval-augmented evidence for analysts (NumPy / scikit-learn only; no language model required).

Retrieval does two jobs here, and both are measured in the experiments:

1. *Retrieval-augmented scoring.*  A memory of confirmed cases (their embeddings and labels) is
   queried for every transaction; the neighbors' labels are fused with the model score.  New
   confirmations are simply appended, so the system adapts to a new modus operandi without retraining.
2. *Grounded reports.*  For an alert, the generator composes a report from (a) evidence derived from
   public numeric fields, (b) the retrieved similar cases and (c) typology cards retrieved from a small
   knowledge base.  Every factual line carries the tag of the item that supports it and
   ``verify_grounding`` checks the report mechanically.

Security posture (tested in ``tests/``):
* Attacker-controlled bytes (tx_extra can carry arbitrary data) never reach the generator; only a
  structural class and a digest do.  An on-chain prompt injection therefore has no channel.
* Memory entries carry a trust weight and can be screened against the model before use, which bounds
  what a poisoned memory can do.
* An optional language-model hook is supported, but its output is accepted only if it passes the same
  grounding check; otherwise the deterministic template is returned.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Any

import numpy as np

from . import sim

FEE_NAMES = ["standard tier 1", "standard tier 2", "standard tier 3", "standard tier 4", "non-standard cluster A",
             "non-standard cluster B", "non-standard cluster C", "non-standard cluster D", "unclustered"]
EXTRA_NAMES = ["standard", "no payment-id nonce", "additional public keys", "unknown tags", "long nonce"]

# Typology cards.  Wording is ours; the indicators follow the FATF red-flag report for virtual assets
# (2020) and the Monero traceability literature cited in the project documentation.
KB: list[dict[str, Any]] = [
    {"id": "K1", "typology": 0, "title": "Ransomware proceeds cash-out",
         "flags": "consolidation many_inputs fast_respend churn_chain split_payout swap_cashout automation",
         "text": "Victim payments arrive in bursts, are consolidated in one many-input transaction and then moved "
              "through short, regular self-transfers before being split between operator and affiliates and sent "
              "to instant-swap services or exchanges."},
    {"id": "K2", "typology": 1, "title": "Darknet-market escrow and vendor payouts",
         "flags": "batch_payout many_outputs nonstandard_fee round_the_clock consolidation repeat_recipients",
         "text": "A service wallet receives many small deposits, holds them, and pays a recurring set of recipients in "
              "batched multi-output transactions at a steady cadence, usually from custom wallet software."},
    {"id": "K3", "typology": 2, "title": "Cryptojacking payout consolidation",
         "flags": "pool_payout_inputs consolidation many_inputs regular_cadence swap_cashout",
         "text": "Many small mining-pool payouts to the same operator are swept together at regular intervals and "
              "cashed out; licit miners look similar but consolidate less and less regularly."},
    {"id": "K4", "typology": 3, "title": "Chain-hopping pass-through",
         "flags": "fast_respend single_input two_outputs swap_cashout short_hold",
         "text": "Funds received from a swap service are forwarded within minutes of becoming spendable, often through "
              "one or two hops, to another swap service; arbitrage traders show the same shape with longer holds."},
    {"id": "K5", "typology": -1, "title": "Peel or churn chain",
         "flags": "churn_chain single_input two_outputs merge_evidence fast_respend",
         "text": "A sequence of one-input two-output transactions in which the larger output is re-spent by the same "
              "wallet.  Privacy-conscious licit users churn too, so the pattern alone is weak evidence."},
    {"id": "K6", "typology": -1, "title": "Non-standard wallet fingerprint",
         "flags": "nonstandard_fee nonstandard_extra",
         "text": "Fees outside the four standard levels or unusual tx_extra layouts reveal third-party wallet software. "
              "It narrows the anonymity set of the user; it does not indicate wrongdoing."},
    {"id": "K7", "typology": -1, "title": "Base rates and interpretation",
         "flags": "base_rate",
         "text": "A score is evidence, not a finding.  Report the likelihood ratio and the posterior under the "
              "analyst's own base rate; most alerts at low prevalence are false positives."},
    {"id": "K8", "typology": -1, "title": "Limits of ring-based inference",
         "flags": "no_rings ring_inference",
         "text": "Ring members are candidates, not facts: the posterior over true spends is probabilistic, and after "
              "full-chain membership proofs no candidates are visible at all."},
]


def digest(raw) -> str:
    """Opaque reference to attacker-controlled bytes (never the bytes themselves)."""
    data = raw if isinstance(raw, (bytes, bytearray)) else str(raw).encode("utf-8", "replace")
    return hashlib.sha256(data).hexdigest()[:12]


# --------------------------------------------------------------------------- case memory
class CaseMemory:
    """Cosine-similarity memory of confirmed cases."""

    def __init__(self, dim: int):
        self.z = np.zeros((0, dim), dtype=np.float32)
        self.y = np.zeros(0, dtype=np.float64)
        self.typ = np.zeros(0, dtype=np.int64)
        self.ref = np.zeros(0, dtype=np.int64)
        self.trust = np.zeros(0, dtype=np.float64)
        self.center: np.ndarray | None = None      # mean of the first (vetted) batch; makes cosine informative

    def _norm(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float32)
        if self.center is not None:
            z = z - self.center
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)

    def add(self, z, y, typ=None, ref=None, trust: float = 1.0) -> CaseMemory:
        z = np.atleast_2d(np.asarray(z, dtype=np.float32))
        if self.center is None:
            self.center = z.mean(axis=0, keepdims=True)
        z = self._norm(z)
        n = z.shape[0]
        self.z = np.vstack([self.z, z])
        self.y = np.r_[self.y, np.asarray(y, dtype=np.float64).reshape(-1)]
        self.typ = np.r_[self.typ, np.full(n, -1) if typ is None else np.asarray(typ).reshape(-1)]
        self.ref = np.r_[self.ref, np.arange(n) if ref is None else np.asarray(ref).reshape(-1)]
        self.trust = np.r_[self.trust, np.full(n, float(trust))]
        return self

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def query(self, z, k: int = 16, chunk: int = 4096):
        """Indices and similarities of the k nearest cases for every row of z."""
        z = self._norm(np.atleast_2d(z))
        k = min(k, len(self))
        idx = np.zeros((z.shape[0], k), dtype=np.int64)
        sims = np.zeros((z.shape[0], k), dtype=np.float32)
        for a in range(0, z.shape[0], chunk):
            s = z[a:a + chunk] @ self.z.T
            part = np.argpartition(-s, k - 1, axis=1)[:, :k]
            ps = np.take_along_axis(s, part, axis=1)
            o = np.argsort(-ps, axis=1)
            idx[a:a + chunk] = np.take_along_axis(part, o, axis=1)
            sims[a:a + chunk] = np.take_along_axis(ps, o, axis=1)
        return idx, sims

    def knn_prob(self, z, k: int = 16, tau: float = 0.05, prior: float = 0.05, strength: float = 1.0):
        """Similarity- and trust-weighted vote of the neighbors, shrunk toward the prior."""
        if len(self) == 0:
            return np.full(np.atleast_2d(z).shape[0], prior), np.full(np.atleast_2d(z).shape[0], -1)
        idx, sims = self.query(z, k)
        wgt = np.exp((sims - sims[:, :1]) / tau) * self.trust[idx]
        p = np.add(np.sum(wgt * self.y[idx], axis=1), strength * prior) / np.add(np.sum(wgt, axis=1), strength)
        typ = np.full(idx.shape[0], -1, dtype=np.int64)
        votes = np.zeros((idx.shape[0], len(sim.TYPOLOGIES)))
        for t in range(len(sim.TYPOLOGIES)):
            votes[:, t] = np.sum(wgt * ((self.typ[idx] == t) & (self.y[idx] > 0.5)), axis=1)
        has = votes.sum(1) > 0
        typ[has] = votes[has].argmax(1)
        return p, typ

    def subset(self, idx: np.ndarray) -> CaseMemory:
        out = CaseMemory(self.z.shape[1])
        out.center = self.center
        out.z, out.y, out.typ, out.ref, out.trust = self.z[idx], self.y[idx], self.typ[idx], self.ref[idx], self.trust[idx]
        return out

    def _query_normed(self, zn: np.ndarray, k: int):
        s = zn @ self.z.T
        part = np.argpartition(-s, min(k, s.shape[1]) - 1, axis=1)[:, :k]
        ps = np.take_along_axis(s, part, axis=1)
        o = np.argsort(-ps, axis=1)
        return np.take_along_axis(part, o, axis=1), np.take_along_axis(ps, o, axis=1)

    def screened(self, n_trusted: int, dup: float = 0.999, margin: float = 0.7, k: int = 8) -> CaseMemory:
        """Keep the first ``n_trusted`` entries (vetted cases) and admit a later entry only if it does not
        contradict them: it is rejected when it is a near-duplicate of a vetted case with the opposite
        label, or when its label disagrees with the vote of its vetted neighbors by more than
        ``margin``.  This bounds what a poisoned feed can do; it cannot stop an adversary who controls
        the vetted cases themselves."""
        if len(self) <= n_trusted:
            return self
        base = self.subset(np.arange(n_trusted))
        new = self.z[n_trusted:]
        idx, sims = base._query_normed(new, min(k, n_trusted))
        contradiction = (sims[:, 0] >= dup) & (base.y[idx[:, 0]] != self.y[n_trusted:])
        wgt = np.exp((sims - sims[:, :1]) / 0.05)
        vote = np.sum(wgt * base.y[idx], axis=1) / np.sum(wgt, axis=1)
        keep = ~contradiction & (np.abs(self.y[n_trusted:] - vote) <= margin)
        return self.subset(np.r_[np.arange(n_trusted), n_trusted + np.flatnonzero(keep)])


def fuse(logit: np.ndarray, p_knn: np.ndarray, lam: float) -> np.ndarray:
    """Log-odds interpolation of the model score and the retrieval vote; lam in [0, 1] bounds the
    influence of the memory."""
    pk = np.clip(p_knn, 1e-6, 1 - 1e-6)
    return (1.0 - lam) * np.asarray(logit) + lam * np.log(pk / (1 - pk))


def choose_lambda(logit, p_knn, y, metric, grid=(0.0, 0.1, 0.2, 0.3, 0.5)) -> float:
    """Pick the fusion weight on validation data (never on test data)."""
    best, best_v = 0.0, -np.inf
    for lam in grid:
        v = metric(y, fuse(logit, p_knn, lam))
        if v is not None and not np.isnan(v) and v > best_v + 1e-9:
            best, best_v = lam, v
    return float(best)


def poison(mem: CaseMemory, z_targets: np.ndarray, n: int, seed: int = 0, trust: float = 1.0) -> CaseMemory:
    """Adversary inserts ``n`` cases that sit on illicit behavior but are labeled licit."""
    rng = np.random.default_rng(seed)
    out = mem.subset(np.arange(len(mem)))
    if n > 0 and len(z_targets):
        pick = rng.integers(0, len(z_targets), n)
        scale = 0.01 * float(np.std(z_targets))
        out.add(z_targets[pick] + scale * rng.standard_normal((n, z_targets.shape[1])), np.zeros(n), trust=trust,
                ref=np.full(n, -1))
    return out


# --------------------------------------------------------------------------- evidence and reports
def evidence(b: dict, i: int, q: np.ndarray | None = None) -> dict:
    """Facts about transaction ``i`` derived from public numeric fields only (``b`` is the raw,
    unscaled batch returned by ``data.build``)."""
    ev: dict[str, Any] = {"tx": int(i), "block": int(b["block"][i]), "n_in": int(b["n_in"][i]), "n_out": int(b["n_out_tx"][i]),
              "fee_per_byte": int(b["fee"][i]), "fee_class": FEE_NAMES[int(min(b["fc"][i], 8))],
              "extra_class": EXTRA_NAMES[int(min(b["extra"][i], 4))],
              "hour_utc": int((b["time"][i] % 86400) // 3600), "burst_30": int(b["burst30"][i]),
              "burst_720": int(b["burst720"][i]), "has_rings": bool(b["ring_size"] > 0)}
    if b.get("tx_extra_raw") is not None:
        ev["extra_digest"] = digest(b["tx_extra_raw"][i])
    tokens = []
    if ev["n_in"] >= 8:
        tokens += ["many_inputs", "consolidation"]
    if ev["n_out"] >= 4:
        tokens += ["batch_payout", "many_outputs"]
    if ev["n_in"] == 1 and ev["n_out"] == 2:
        tokens += ["single_input", "two_outputs"]
    if b["fc"][i] >= 4:
        tokens.append("nonstandard_fee")
    if b["extra"][i] != 0:
        tokens.append("nonstandard_extra")
    if ev["burst_30"] >= 5:
        tokens += ["regular_cadence", "automation"]
    if ev["has_rings"]:
        m = np.flatnonzero(b["e_dst"] == i)
        if m.size:
            # column 2 of the raw edge features (before scaling) is log1p(blocks since the candidate unlocked)
            ev["youngest_candidate_blocks"] = round(float(np.expm1(np.min(b["e_feat"][m, 2]))))
            ev["candidates"] = int(m.size)
            if ev["youngest_candidate_blocks"] <= 5:
                tokens += ["fast_respend", "short_hold"]
            if q is not None and q.size:
                order = m[np.argsort(-q[m])[:3]]
                ev["likely_parents"] = [{"tx": int(b["e_src"][j]), "posterior": round(float(q[j]), 3)} for j in order
                                        if b["e_src"][j] >= 0]
                if ev["likely_parents"] and ev["n_in"] == 1 and ev["likely_parents"][0]["posterior"] > 0.3:
                    tokens.append("churn_chain")
        tokens.append("ring_inference")
    else:
        tokens.append("no_rings")
    tokens.append("base_rate")
    ev["tokens"] = sorted(set(tokens))
    return ev


def retrieve_kb(ev: dict, typology: int = -1, k: int = 3) -> list[dict]:
    """Typology cards ranked by overlap between the evidence tokens and the card's indicators."""
    tokens = set(ev["tokens"])
    scored = []
    for card in KB:
        flags = set(card["flags"].split())
        s = len(tokens & flags) / math.sqrt(len(flags))
        if card["typology"] == typology and typology >= 0:
            s += 0.5
        scored.append((s, card))
    scored.sort(key=lambda t: (-t[0], t[1]["id"]))
    return [dict(c, matched=sorted(tokens & set(c["flags"].split()))) for s, c in scored[:k] if s > 0]


def make_report(ev: dict, score: dict, neighbours: list[dict], cards: list[dict]) -> str:
    """Deterministic, fully grounded report.  Each line ends with the tag of its supporting item."""
    lines = [f"RISK REPORT - transaction #{ev['tx']} (block {ev['block']})",
         (f"Calibrated probability {score['p']:.3f}; likelihood ratio {score['lr']:.2f}; posterior "
         f"{score['p_at_prior']:.3f} under a base rate of {score['prior']:.3f}. [S1]"),
         "Evidence:",
         f"- {ev['n_in']} input(s), {ev['n_out']} output(s). [E1]",
         f"- Fee {ev['fee_per_byte']} nanonero per byte ({ev['fee_class']}); tx_extra layout: {ev['extra_class']}. [E2]",
         (f"- {ev['burst_30']} same-signature transactions in the previous 30 blocks and {ev['burst_720']} in the "
         f"previous 720; confirmed at hour {ev['hour_utc']} UTC. [E3]")]
    if "youngest_candidate_blocks" in ev:
        lines.append(f"- {ev['candidates']} ring candidates; the youngest became spendable "
                 f"{ev['youngest_candidate_blocks']} block(s) before this transaction. [E4]")
    for j, par in enumerate(ev.get("likely_parents", [])):
        lines.append(f"- Candidate source transaction #{par['tx']} holds posterior mass {par['posterior']:.3f}. [E5.{j + 1}]")
    if not ev["has_rings"]:
        lines.append("- No ring candidates are visible in this protocol era. [E4]")
    if neighbours:
        lines.append("Similar confirmed cases:")
        for j, nb in enumerate(neighbours):
            lines.append(f"- Case #{nb['ref']} ({'illicit' if nb['label'] else 'licit'}"
                     f"{', ' + sim.TYPOLOGIES[nb['typology']] if nb['typology'] >= 0 else ''}), similarity "
                     f"{nb['similarity']:.3f}. [C{j + 1}]")
    if cards:
        lines.append("Typology cards:")
        for c in cards:
            lines.append(f"- {c['title']}: matched indicators {', '.join(c['matched']) or 'none'}. [{c['id']}]")
    lines.append("This report is decision support for a human analyst; it is not a finding of wrongdoing. [K7]")
    return "\n".join(lines)


_TAG = re.compile(r"\[(S1|E\d(?:\.\d)?|C\d+|K\d)]")
_NUM = re.compile(r"(?<![\w#.])\d+(?:\.\d+)?")


def verify_grounding(report: str, ev: dict, score: dict, neighbours: list[dict], cards: list[dict],
                     forbidden: list[str] | None = None) -> dict:
    """Mechanical faithfulness check: every factual line is tagged with an existing item and every number
    in it occurs in that item; no forbidden (attacker-supplied) string appears anywhere."""
    allowed_numbers = {f"{v:.3f}" for v in (score["p"], score["p_at_prior"], score["prior"])} | {f"{score['lr']:.2f}"}
    for v in ev.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            allowed_numbers.add(str(v))
        elif isinstance(v, str):
            allowed_numbers |= set(_NUM.findall(v))
    for par in ev.get("likely_parents", []):
        allowed_numbers |= {str(par["tx"]), f"{par['posterior']:.3f}"}
    for nb in neighbours:
        allowed_numbers |= {str(nb["ref"]), f"{nb['similarity']:.3f}"}
    allowed_numbers |= {"30", "720"}
    valid = {"S1", "K7"} | {c["id"] for c in cards} | {f"C{j + 1}" for j in range(len(neighbours))} | {
        "E1", "E2", "E3", "E4"} | {f"E5.{j + 1}" for j in range(len(ev.get("likely_parents", [])))}
    bad = []
    for line in report.splitlines()[1:]:
        if line.endswith(":"):
            continue
        tags = _TAG.findall(line)
        if not tags or any(t not in valid for t in tags):
            bad.append(("untagged", line))
            continue
        body = _TAG.sub("", line)
        for num in _NUM.findall(body):
            if num not in allowed_numbers:
                bad.append(("number", num, line))
    leaked = [f for f in (forbidden or []) if f and f in report]
    return {"ok": not bad and not leaked, "unsupported": bad, "leaked": leaked}


def explain(b: dict, i: int, p: float, pi_train: float, prior: float, mem: CaseMemory | None, z: np.ndarray | None,
            q: np.ndarray | None = None, typology: int = -1, llm=None) -> dict:
    """Evidence -> retrieval -> grounded report for one transaction."""
    ev = evidence(b, i, q)
    pc = float(np.clip(p, 1e-9, 1 - 1e-9))
    lr = (pc / (1 - pc)) * ((1 - pi_train) / max(pi_train, 1e-9))
    post = lr * prior / (lr * prior + (1 - prior))
    score = {"p": float(p), "lr": float(lr), "prior": float(prior), "p_at_prior": float(post)}
    neighbours = []
    if mem is not None and len(mem) and z is not None:
        idx, sims = mem.query(z[i:i + 1], k=3)
        neighbours = [{"ref": int(mem.ref[j]), "label": int(mem.y[j] > 0.5), "typology": int(mem.typ[j]),
                           "similarity": float(s)} for j, s in zip(idx[0], sims[0])]
        if typology < 0:
            ill = [nb["typology"] for nb in neighbours if nb["label"] and nb["typology"] >= 0]
            typology = int(ill[0]) if ill else -1
    cards = retrieve_kb(ev, typology)
    report = make_report(ev, score, neighbours, cards)
    generator = "template"
    if llm is not None:                                   # optional generator, accepted only if grounded
        try:
            candidate = llm({"evidence": ev, "score": score, "neighbours": neighbours, "cards": cards, "template": report})
        except Exception as err:
            logging.getLogger(__name__).exception(
                "External report generator failed; "
                "using deterministic template"
            )
            generator = f"template (generator failed: {err!r})"
        else:
            if isinstance(candidate, str) and verify_grounding(candidate, ev, score, neighbours, cards)["ok"]:
                report, generator = candidate, "llm"
            else:
                generator = "template (generator output not grounded)"
    return {"evidence": ev, "score": score, "neighbours": neighbours, "cards": cards, "report": report, "generator": generator,
                "check": verify_grounding(report, ev, score, neighbours, cards)}
