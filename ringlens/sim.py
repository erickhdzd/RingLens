"""Monero-like ledger simulator with full ground truth (NumPy only).

Why a simulator
---------------
Monero hides senders, receivers and amounts, so no public, labeled benchmark
of illicit Monero transactions exists (the closest prior study uses 19
positives).  We therefore generate ledgers whose *observable* surface matches
what an on-chain observer of Monero sees (rings, fees, arity, tx_extra class,
timing) and whose *hidden* state (true spends, actors, typologies) is known.

The simulator has two phases, deliberately decoupled:

1. ``simulate_flows``  - an agent-based economy.  Wallets receive outputs and
   spend them after behavior-specific delays.  This fixes the true spend
   graph, all timings and all labels.
2. ``attach_rings``    - decoy selection.  A vectorized re-implementation of
   the reference ``wallet2`` gamma picker draws the decoys of every input
   from the chain state visible when the transaction was built.

Because phase 2 never changes phase 1, the *same* economy can be re-published
under different protocol eras (ring size 11/16/32, or no rings at all as with
full-chain membership proofs), which gives exactly paired comparisons.

A simulated economy lasts weeks, while the real chain has years of outputs that
wallets pick as decoys.  ``history_days`` adds that past to phase 2 only: a
stretch of older blocks whose outputs exist as decoy candidates but belong to no
simulated actor (exactly how the real-chain adapter treats outputs created
before the segment it reads).  The economy itself is unchanged.

Illicit actors are parameter-shifted clones of licit "lookalike" kinds.  The
shift is scaled by ``delta``; ``delta = 0`` yields placebo labels (a negative
control in which no detector may beat chance against the lookalikes).
"""
from __future__ import annotations

import hashlib
import heapq
import math
from bisect import bisect_right
from collections import deque
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- protocol constants
BLOCK_S = 120.0            # target block time (s)
LOCK = 10                  # blocks before a normal output is spendable
COINBASE_LOCK = 60         # blocks before a coinbase output is spendable
GAMMA_SHAPE = 19.28        # wallet2 decoy picker: Gamma over ln(age in seconds)
GAMMA_RATE = 1.61
UNLOCK_S = LOCK * BLOCK_S  # 1200 s
RECENT_S = 15 * BLOCK_S    # 1800 s "recent spend window"
YEAR_BLOCKS = 262800       # blocks in a year (365 days of 120 s): the window wallet2 averages output times over

# --------------------------------------------------------------------------- actor kinds
RETAIL, MERCHANT, EXCHANGE, SWAP, POOL, MINER, CHURNER, TRADER, SERVICE = range(9)
KIND_NAMES = ["retail", "merchant", "exchange", "swap", "pool", "miner", "churner", "trader", "service"]
P_PLAIN, P_CHAIN, P_POOLED = 0, 1, 2
TYPOLOGIES = ["ransomware", "darknet_market", "cryptojacking", "chain_hopping"]
HARD_NEGATIVE_KINDS = (CHURNER, SERVICE, MINER, TRADER, MERCHANT)
# transaction roles (hidden; used only for analysis)
R_NORMAL, R_SWEEP, R_BATCH, R_HOP, R_COINBASE, R_WITHDRAW, R_VICTIM, R_BOOT = range(8)
HODL_STAGE = 99
REFERENCE_GAP = 1.5         # internal multiplier so that delta = 1 gives a moderate, non-trivial task

H = 3600.0
D = 86400.0
E_OUT, E_AGENT, E_BLOCK, E_WITHDRAW, E_VICTIM, E_BOOT = range(6)   # event codes of the economy's event queue
_ln = math.log

# Behavior of the licit kinds.  Times are ln(seconds).
BASE: dict[int, dict[str, Any]] = {
    RETAIL: {"prog": P_PLAIN, "human": 1, "mu": (_ln(3 * H), _ln(5 * D)), "sig": (1.1, 1.2), "pfast": 0.50, "hodl": 0.25,
                 "pmerge": 0.45, "maxmerge": 4, "sweep": 0, "sweepmax": 0, "nonstd": 0.08, "chg": 0.50,
                 "route": {RETAIL: .20, MERCHANT: .36, EXCHANGE: .24, SWAP: .06, SERVICE: .12, -1: .02}},
    MERCHANT: {"prog": P_PLAIN, "human": 1, "mu": (_ln(8 * H), _ln(2 * D)), "sig": (0.9, 0.9), "pfast": 0.30, "hodl": 0.05,
                   "pmerge": 0.50, "maxmerge": 4, "sweep": 10, "sweepmax": 40, "nonstd": 0.25, "chg": 0.30,
                   "route": {RETAIL: .15, MERCHANT: .10, EXCHANGE: .70, SWAP: .05}},
    MINER: {"prog": P_PLAIN, "human": 1, "mu": (_ln(12 * H), _ln(4 * D)), "sig": (1.0, 1.0), "pfast": 0.30, "hodl": 0.10,
                "pmerge": 0.60, "maxmerge": 5, "sweep": 6, "sweepmax": 20, "nonstd": 0.10, "chg": 0.30,
                "route": {RETAIL: .15, MERCHANT: .15, EXCHANGE: .65, SWAP: .05}},
    CHURNER: {"prog": P_CHAIN, "human": 1, "hops": 3.0, "hopmu": _ln(18 * H), "hopsig": 1.1, "mu0": _ln(1 * D), "sig0": 1.0,
                  "split": 0.05, "sweepmax": 6, "nonstd": 0.05,
                  "route": {RETAIL: .30, MERCHANT: .30, EXCHANGE: .30, SWAP: .10}},
    TRADER: {"prog": P_CHAIN, "human": 0, "hops": 1.0, "hopmu": _ln(50 * 60), "hopsig": 0.6, "mu0": _ln(40 * 60), "sig0": 0.6,
                 "split": 0.0, "sweepmax": 3, "nonstd": 0.30,
                 "route": {EXCHANGE: .75, SWAP: .25}},
    SERVICE: {"prog": P_POOLED, "human": 0, "period": 6 * H, "jitter": 0.35, "batch": (3, 8), "nin": (1, 3), "sweep": 24,
                  "sweepmax": 50, "nonstd": 0.50, "fifo": 1, "ppartner": 0.0},
    EXCHANGE: {"prog": P_POOLED, "human": 0, "period": 5 * H, "jitter": 0.30, "batch": (1, 4), "nin": (1, 2), "sweep": 30,
                   "sweepmax": 60, "nonstd": 0.60, "fifo": 0, "ppartner": 0.0},
    SWAP: {"prog": P_POOLED, "human": 0, "period": 4 * H, "jitter": 0.30, "batch": (1, 1), "nin": (1, 1), "sweep": 20,
               "sweepmax": 40, "nonstd": 0.50, "fifo": 0, "ppartner": 0.0},
    POOL: {"prog": P_POOLED, "human": 0, "period": 4 * H, "jitter": 0.25, "batch": (4, 14), "nin": (1, 3), "sweep": 0,
               "sweepmax": 0, "nonstd": 0.50, "fifo": 1, "ppartner": 0.0},
}

# Illicit kinds: (typology id, lookalike kind, target parameters at delta = 1).
ILLICIT: dict[str, tuple[int, int, dict[str, Any]]] = {
    "ransom_op": (0, CHURNER, {"hops": 4.0, "hopmu": _ln(35 * 60), "hopsig": 0.35, "mu0": _ln(6 * H), "sig0": 0.6, "split": 0.55,
                                   "sweepmax": 32, "nonstd": 0.20, "human": 0,
                                   "route": {EXCHANGE: .45, SWAP: .55}}),
    "affiliate": (0, RETAIL, {"mu": (_ln(1.5 * H), _ln(2 * D)), "pfast": 0.85, "hodl": 0.05, "pmerge": 0.45, "chg": 0.15,
                                  "route": {EXCHANGE: .50, SWAP: .40, -1: .10}}),
    "dnm": (1, SERVICE, {"period": 10 * H, "jitter": 0.12, "batch": (5, 12), "nin": (1, 4), "sweep": 30, "sweepmax": 60,
                             "nonstd": 0.80, "ppartner": 0.9}),
    "vendor": (1, MERCHANT, {"mu": (_ln(4 * H), _ln(1 * D)), "pfast": 0.55, "sweep": 6, "sweepmax": 24, "chg": 0.15,
                                 "route": {RETAIL: .05, EXCHANGE: .45, SWAP: .35, -1: .15}}),
    "cj_op": (2, MINER, {"mu": (_ln(5 * H), _ln(1.5 * D)), "sig": (0.4, 0.5), "pfast": 0.6, "hodl": 0.03, "sweep": 12, "chg": 0.10,
                             "sweepmax": 30, "human": 0, "route": {EXCHANGE: .50, SWAP: .50}}),
    "hopper": (3, TRADER, {"hops": 2.5, "hopmu": _ln(22 * 60), "hopsig": 0.25, "mu0": _ln(25 * 60), "sig0": 0.3,
                               "nonstd": 0.15, "route": {EXCHANGE: .30, SWAP: .70}}),
}

# Wallet software profiles: (fee values in nanonero/byte, probabilities, tx_extra class, decoy algorithm).
# Decoy algorithms: 0 = wallet2 gamma picker, 1 = uniform over usable outputs, 2 = recent-heavy log-normal.
PROFILES = [
    ((20, 80, 320, 4000), (0.93, 0.05, 0.018, 0.002), 0, 0),   # reference wallet2
    ((160,), (1.0,), 1, 0),                                    # fee cluster A
    ((29, 30, 31, 32), (.25, .25, .25, .25), 0, 1),            # fee cluster B, uniform decoys
    ((98, 101, 104, 107, 109), (.2, .2, .2, .2, .2), 2, 0),    # fee cluster C
    ((500, 505, 510, 515, 520), (.2, .2, .2, .2, .2), 3, 2),   # fee cluster D, recent-heavy decoys
    ((20,), (1.0,), 4, 0),                                     # standard fee, non-standard tx_extra
]
NONSTD_WEIGHTS = {  # which non-standard profile a kind tends to run (profiles 1..5)
    P_PLAIN: (.35, .25, .05, .05, .30), P_CHAIN: (.30, .20, .15, .10, .25), P_POOLED: (.10, .05, .40, .35, .10)}


def fee_cluster(fee: np.ndarray) -> np.ndarray:
    """Observable clustering of fee-per-byte values (what any chain observer can compute)."""
    fee = np.asarray(fee)
    out = np.full(fee.shape, 8, dtype=np.int64)
    for k, (lo, hi) in enumerate([(19, 22), (76, 88), (300, 340), (3800, 4200), (150, 170), (28, 33), (96, 110),
                                  (495, 525)]):          # tolerant bands: real fees are quantized
        out[(fee >= lo) & (fee <= hi)] = k
    return out


@dataclass
class SimConfig:
    seed: int = 0
    days: float = 36.0
    scale: float = 1.0            # multiplies populations and exogenous rates
    delta: float = 1.0            # behavioral gap illicit vs lookalike (0 = placebo labels)
    adversary: int = 0            # 0..3 adaptive evasion level of the illicit actors
    ring_size: int = 16           # 0 = no rings on chain (FCMP++-like era)
    n_neg: int = 16               # synthetic decoys per ring (label-free contrastive objective)
    holdout_typology: int = -1    # typology that only becomes active in the test period
    test_start_frac: float = 0.75
    illicit_scale: float = 1.0    # multiplies the number of illicit actors (prevalence shift)
    history_days: float = 0.0     # days of older chain before the economy: decoy candidates only (0 = none)
    merge_pair: float = 0.0       # share of ordinary merges that add exactly one more input (0 = kind defaults)
    volume_norm: bool = False     # activity features relative to the chain's recent volume (read by data.build)
    drop_activity: bool = False   # models do not see the activity features (read by data.fit_scaler)

    warmup_days: float = 0.0  # G1: unobserved economy before the observation window
    strict_sampling: bool = False  # G1: reject invalid fallback candidates

    def as_dict(self) -> dict:
        return asdict(self)


class _Agent:
    __slots__ = (
        "active_from",
        "camp",
        "human",
        "id",
        "illicit",
        "kind",
        "name",
        "p",
        "partners",
        "profile",
        "prog",
        "subaddr",
        "typ",
        "tz",
        "wallet",
        "weight",
    )


def _interp(base: dict[str, Any], target: dict[str, Any], d: float) -> dict[str, Any]:
    """Move the lookalike parameters toward the illicit targets by a factor ``d`` (capped at 2)."""
    d = float(min(max(d, 0.0), 2.0))
    out: dict[str, Any] = dict(base)
    for k, tv in target.items():
        bv = base[k]                                   # every illicit target overrides an existing parameter
        if k == "route":
            keys = set(bv) | set(tv)
            r = {q: max(0.0, bv.get(q, 0.0) + d * (tv.get(q, 0.0) - bv.get(q, 0.0))) for q in keys}
            s = sum(r.values())
            out[k] = {q: v / s for q, v in r.items() if v > 0}
        elif isinstance(tv, tuple):
            out[k] = tuple(b + d * (t - b) for b, t in zip(bv, tv))
        elif k == "human":
            out[k] = tv if d >= 0.5 else bv
        else:
            out[k] = bv + d * (tv - bv)
    for k in ("pfast", "hodl", "pmerge", "split", "nonstd", "ppartner", "chg"):
        if k in out:
            out[k] = float(min(max(out[k], 0.0), 0.98))
    return out


# =========================================================================== phase 1: the economy
def simulate_flows(cfg: SimConfig) -> dict:
    rng = np.random.default_rng([int(cfg.seed), 7919])
    n_blocks = int(cfg.days * D / BLOCK_S)
    block_t = np.cumsum(rng.exponential(BLOCK_S, n_blocks))
    bt = block_t.tolist()
    t_end = bt[-1]
    t_test = cfg.test_start_frac * t_end
    sc = cfg.scale
    adv = int(cfg.adversary)
    pair = float(cfg.merge_pair)

    # ---- small buffered random helpers (much faster than scalar Generator calls)
    class _Buf:
        def __init__(self, fn, n=1 << 16):
            self.fn, self.n, self.i, self.a = fn, n, 0, fn(n)

        def __call__(self):
            if self.i >= self.n:
                self.a, self.i = self.fn(self.n), 0
            v = self.a[self.i]
            self.i += 1
            return float(v)

    unif = _Buf(rng.random)
    gauss = _Buf(rng.standard_normal)
    gam = _Buf(lambda n: rng.gamma(GAMMA_SHAPE, 1.0 / GAMMA_RATE, n))

    def rint(lo, hi):  # inclusive integer
        return lo + int(unif() * (hi - lo + 1))

    # ---- agents
    agents: list[_Agent] = []
    members: dict[int, list[int]] = {k: [] for k in range(9)}

    def add_agent(kind: int, params: dict[str, Any], illicit=0, typ=-1, campaign=-1, name=""):
        a = _Agent()
        a.id, a.kind, a.illicit, a.typ, a.camp, a.name = len(agents), kind, illicit, typ, campaign, name
        p: dict[str, Any] = dict(params)
        a.prog = p["prog"]
        # per-agent heterogeneity: every actor has its own habits around the kind mean
        if a.prog == P_PLAIN:
            p["mu"] = (p["mu"][0] + 0.35 * gauss(), p["mu"][1] + 0.35 * gauss())
            p["sig"] = (p["sig"][0] * math.exp(0.15 * gauss()), p["sig"][1] * math.exp(0.15 * gauss()))
        elif a.prog == P_CHAIN:
            p["hopmu"] += 0.30 * gauss()
            p["mu0"] += 0.30 * gauss()
            p["hopsig"] *= math.exp(0.15 * gauss())
            p["hops"] = max(1, round(p["hops"] + 0.6 * gauss()))
            p["restart"] = 0.25 / (p["hops"] + 2.0)      # change re-enters the chain rarely (sub-critical)
        else:
            p["period"] *= math.exp(0.25 * gauss())
        a.human = int(p.get("human", 0))
        a.tz = rint(0, 23)
        nonstd = p["nonstd"]
        if illicit and adv >= 2:          # adversary: run the reference wallet, keep human hours
            nonstd, a.human = 0.0, 1
        if unif() < nonstd:
            w = np.cumsum(NONSTD_WEIGHTS[a.prog])
            a.profile = 1 + int(np.searchsorted(w, unif() * w[-1]))
        else:
            a.profile = 0
        if illicit and adv >= 3:          # adversary: no tell-tale consolidations or batches
            if "sweepmax" in p:
                p["sweepmax"] = min(p["sweepmax"], 2) if a.prog != P_POOLED else p["sweepmax"]
            if a.prog == P_PLAIN:
                p["sweep"], p["maxmerge"] = 0, 2
            if a.prog == P_CHAIN:
                p["hops"] += 1
                p["restart"] = 0.25 / (p["hops"] + 2.0)
                p["hopsig"] = max(p["hopsig"], 1.0)
            if a.prog == P_POOLED:
                p["batch"], p["jitter"] = (1, 2), 0.6
        a.p = p
        a.wallet = deque() if a.prog == P_POOLED else []
        a.partners = []
        a.active_from = 0.0
        a.subaddr = int(unif() < (0.8 if a.prog == P_POOLED else 0.25))
        a.weight = 1.0
        agents.append(a)
        members[kind].append(a.id)
        return a

    n_of = {RETAIL: 4000, MERCHANT: 60, EXCHANGE: 3, SWAP: 2, POOL: 2, MINER: 150, CHURNER: 80, TRADER: 40,
            SERVICE: 16}
    for agent_kind, n_base in n_of.items():
        count = max(2, round(n_base * sc)) if agent_kind not in (EXCHANGE, SWAP, POOL) else n_base
        for _ in range(count):
            add_agent(agent_kind, BASE[agent_kind])
    for agent_kind in (MERCHANT, EXCHANGE, SERVICE):      # Zipf-like popularity
        for rank, i in enumerate(members[agent_kind]):
            agents[i].weight = 1.0 / (1.0 + rank) ** 0.8

    d = REFERENCE_GAP * cfg.delta          # delta = 1 is the reference behavioral gap
    il = cfg.illicit_scale
    camp = 0
    d1 = min(max(d, 0.0), 1.0)

    def clone_weight(kind, target):
        """Popularity of an illicit clone: identical in law to its lookalike at delta = 0."""
        base = 1.0 / (1.0 + rint(0, max(1, len(members[kind])) - 1)) ** 0.8 if kind in (MERCHANT, SERVICE) else 1.0
        return base + d1 * (target - base)

    def make_illicit(name, n):
        typ, look, target = ILLICIT[name]
        out = []
        for _ in range(n):
            a = add_agent(look, _interp(BASE[look], target, d), illicit=1, typ=typ, campaign=camp, name=name)
            if cfg.holdout_typology == typ:
                a.active_from = t_test
            out.append(a)
        return out

    n_ops = max(1, round(6 * sc * il))
    ransom_ops = []
    for _ in range(n_ops):
        op = make_illicit("ransom_op", 1)[0]
        op.weight = clone_weight(CHURNER, 0.25)
        op.partners = [x.id for x in make_illicit("affiliate", 3)]
        ransom_ops.append(op)
        camp += 1
    for _ in range(max(1, round(3 * sc * il))):
        m = make_illicit("dnm", 1)[0]
        m.weight = clone_weight(SERVICE, 0.10 * (1.0 + min(d, 2.0)))
        m.partners = [x.id for x in make_illicit("vendor", 8)]
        for vendor_id in m.partners:
            agents[vendor_id].weight = clone_weight(MERCHANT, 0.05)
        camp += 1
    for _ in range(max(1, round(6 * sc * il))):
        c = make_illicit("cj_op", 1)[0]
        c.weight = 1.0 + 2.0 * min(d, 2.0)
        camp += 1
    hop = make_illicit("hopper", max(2, round(10 * sc * il)))
    for i, h in enumerate(hop):
        h.camp = camp + i // 3            # small crews share a campaign id
        h.weight = clone_weight(TRADER, 0.15)
    camp += len(hop) // 3 + 1
    n_agents = len(agents)

    cum_w = {k: np.cumsum([agents[i].weight for i in v]).tolist() for k, v in members.items()}

    def pick_member(kind, t, exclude=-1):
        ids, cw = members[kind], cum_w[kind]
        for _ in range(6):
            j = ids[min(bisect_right(cw, unif() * cw[-1]), len(ids) - 1)]
            if j != exclude and agents[j].active_from <= t:
                return j
        return ids[0]

    def pick_route(a: _Agent, t):
        r, x, acc = a.p["route"], unif(), 0.0
        k_sel = None
        for k, pr in r.items():
            acc += pr
            k_sel = k
            if x <= acc:
                break
        if k_sel == -1:
            return a.id                       # self-send (churn)
        return pick_member(k_sel, t, exclude=a.id)

    # ---- ledger state (python lists; converted to arrays at the end)
    tx_block, tx_time, tx_actor, tx_role, tx_fee, tx_extra, tx_dsa, tx_addk = [], [], [], [], [], [], [], []
    out_tx, out_block, out_owner, out_cb, out_stage = [], [], [], [], []
    spent: list[int] = []
    in_tx, in_out = [], []
    forced: dict[int, int] = {}
    heap: list = []
    seq = 0

    def push(t, code, payload):
        nonlocal seq
        if t < t_end:
            seq += 1
            heapq.heappush(heap, (t, seq, code, payload))

    def lognorm(mu, sig):
        return math.exp(mu + sig * gauss())

    def delay_plain(a: _Agent):
        if a.illicit and adv >= 1:            # adversary: wait like a decoy would
            return min(math.exp(gam()), 14 * D)
        p = a.p
        k = 0 if unif() < p["pfast"] else 1
        return lognorm(p["mu"][k], p["sig"][k])

    def humanize(t, a: _Agent):
        if a.human:
            hour = (t / H + a.tz) % 24.0
            if 1.0 <= hour < 7.0 and unif() < 0.85:
                t += (7.0 - hour) * H * (0.2 + unif())
        return t

    def receive(o, a: _Agent, stage, t, blk, cb=False):
        a.wallet.append(o)
        if a.prog == P_POOLED or stage == HODL_STAGE:
            return
        ub = blk + (COINBASE_LOCK if cb else LOCK) - 1
        if ub >= n_blocks:
            return
        unlock = bt[ub] + 1.0
        if o in forced:
            dly = lognorm(_ln(2 * H), 0.8)
        elif a.prog == P_PLAIN:
            if unif() < a.p["hodl"]:
                return
            dly = delay_plain(a)
        else:
            if a.illicit and adv >= 1:
                dly = min(math.exp(gam()), 14 * D)
            elif stage == 0:
                dly = lognorm(a.p["mu0"], a.p["sig0"])
            else:
                dly = lognorm(a.p["hopmu"], a.p["hopsig"])
        ts = humanize(max(t + dly, unlock - 60.0 * math.log(max(unif(), 1e-12))), a)
        push(max(ts, unlock), E_OUT, o)

    def make_tx(t, a: _Agent, ins, dests, role):
        blk = bisect_right(bt, t)
        if blk >= n_blocks:
            return -1
        tid = len(tx_block)
        fees, probs, extra, dsa = PROFILES[a.profile]
        if a.illicit and adv >= 2:
            fee = 20
        else:
            x, acc, fee = unif(), 0.0, fees[-1]
            for f, pr in zip(fees, probs):
                acc += pr
                if x <= acc:
                    fee = f
                    break
        tx_block.append(blk); tx_time.append(t); tx_actor.append(a.id); tx_role.append(role)
        tx_fee.append(fee); tx_extra.append(extra); tx_dsa.append(dsa)
        addk = 0
        for o in ins:
            spent[o] = tid
            in_tx.append(tid); in_out.append(o)
        for b, stage in dests:
            oid = len(out_tx)
            out_tx.append(tid); out_block.append(blk); out_owner.append(b); out_cb.append(1 if role == R_COINBASE else 0)
            out_stage.append(stage); spent.append(-1)
            rb = agents[b]
            if rb.subaddr and len(dests) >= 3:
                addk = 1
            receive(oid, rb, stage, t, blk, cb=(role == R_COINBASE))
        tx_addk.append(addk)
        return tid

    def spendable(o, blk):
        return spent[o] < 0 and out_block[o] + (COINBASE_LOCK if out_cb[o] else LOCK) <= blk

    def others(a: _Agent, o, blk, kmax, stage=None):
        """Other spendable outputs of a list-wallet (also compacts the wallet)."""
        w = [x for x in a.wallet if spent[x] < 0]
        a.wallet = w
        res = []
        for x in w:
            if x != o and out_block[x] + (COINBASE_LOCK if out_cb[x] else LOCK) <= blk and (
                    stage is None or out_stage[x] == stage) and x not in forced:
                res.append(x)
                if len(res) >= kmax:
                    break
        return res

    def take_pooled(a: _Agent, blk, k):
        """Take up to k spendable outputs from a pooled wallet (FIFO or newest-first)."""
        w, res = a.wallet, []
        if a.p["fifo"]:
            while w and len(res) < k:
                x = w[0]
                if spent[x] >= 0:
                    w.popleft()
                elif spendable(x, blk):
                    res.append(w.popleft())
                else:
                    break
        else:
            skipped = []
            while w and len(res) < k:
                x = w.pop()
                if spent[x] >= 0:
                    continue
                if spendable(x, blk):
                    res.append(x)
                else:
                    skipped.append(x)
                    if len(skipped) > 64:
                        break
            for x in reversed(skipped):
                w.append(x)
        return res

    # ---- handlers
    def on_output(o, t):
        if spent[o] >= 0:
            return
        a = agents[out_owner[o]]
        blk = bisect_right(bt, t)
        if blk >= n_blocks or not spendable(o, blk):
            return
        if o in forced:                                   # ransom payment by a victim
            make_tx(t, a, [o], [(forced.pop(o), 0), (a.id, HODL_STAGE)], R_VICTIM)
            return
        p = a.p
        if a.prog == P_PLAIN:
            ins, role = [o], R_NORMAL
            if p["sweep"] and len(a.wallet) >= p["sweep"]:
                ext = others(a, o, blk, int(p["sweepmax"]) - 1)
                if len(ext) + 1 >= p["sweep"]:
                    ins, role = [o] + ext, R_SWEEP
            if role == R_NORMAL and unif() < p["pmerge"]:
                extra = 1 if pair > 0 and unif() < pair else rint(1, max(1, int(p["maxmerge"]) - 1))
                ins += others(a, o, blk, extra)
            dest = pick_route(a, t)
            keep = role == R_NORMAL and unif() < p["chg"]     # a sweep leaves only a dummy second output
            make_tx(t, a, ins, [(dest, 0), (a.id, 0 if keep else HODL_STAGE)], role)
        else:                                             # P_CHAIN: consolidate, hop, pay out
            stage = out_stage[o]
            hops = p["hops"]
            if stage == 0:
                ins = [o] + others(a, o, blk, int(p["sweepmax"]) - 1, stage=0)
                second = (a.id, 0) if unif() < p["restart"] else (a.id, HODL_STAGE)
                make_tx(t, a, ins, [(a.id, 1), second], R_SWEEP if len(ins) > 2 else R_HOP)
            else:
                first = (a.id, stage + 1) if stage < hops else (pick_route(a, t), 0)
                if unif() < p["split"]:
                    tgt = (a.partners[rint(0, len(a.partners) - 1)] if a.partners and unif() < d1
                           else pick_member(RETAIL, t))
                    second = (tgt, 0)
                    if a.illicit and adv >= 3 and stage < hops:   # pay partners in separate, ordinary txs
                        make_tx(t, a, [o], [(a.id, stage), second], R_HOP)
                        return
                else:
                    second = (a.id, 0) if unif() < p["restart"] else (a.id, HODL_STAGE)
                make_tx(t, a, [o], [first, second], R_HOP)

    def on_agent(a: _Agent, t, what):
        p = a.p
        blk = bisect_right(bt, t)
        if blk >= n_blocks:
            return
        if what == 0:                                     # batch payout
            if a.active_from <= t and a.kind not in (EXCHANGE, SWAP):
                ins = take_pooled(a, blk, rint(int(p["nin"][0]), round(p["nin"][1])))
                if ins:
                    n = rint(round(p["batch"][0]), round(p["batch"][1]))
                    dests = []
                    for _ in range(n):
                        if a.partners and unif() < p["ppartner"]:
                            dests.append((a.partners[rint(0, len(a.partners) - 1)], 0))
                        elif a.kind == POOL:
                            dests.append((pick_member(MINER, t), 0))
                        else:
                            dests.append((pick_member(RETAIL if unif() < 0.8 else MERCHANT, t), 0))
                    make_tx(t, a, ins, dests + [(a.id, 0)], R_BATCH)
            push(t + p["period"] * math.exp(p["jitter"] * gauss()), E_AGENT, (a.id, 0))
        else:                                             # consolidation of deposits
            if p["sweep"] and len(a.wallet) >= p["sweep"]:
                keep_fifo = p["fifo"]
                p["fifo"] = 1
                ins = take_pooled(a, blk, int(p["sweepmax"]))
                p["fifo"] = keep_fifo
                if len(ins) >= 2:
                    make_tx(t, a, ins, [(a.id, 0), (a.id, 0)], R_SWEEP)
                else:
                    for x in ins:
                        a.wallet.appendleft(x)
            push(t + 1.7 * p["period"] * math.exp(p["jitter"] * gauss()), E_AGENT, (a.id, 1))

    w_classes = [RETAIL, MERCHANT, TRADER, CHURNER, MINER]
    w_probs = [0.76, 0.80, 0.88, 0.97, 1.0001]

    def on_withdraw(a: _Agent, t, forced_to=None):
        blk = bisect_right(bt, t)
        if blk >= n_blocks:
            return
        ins = take_pooled(a, blk, rint(int(a.p["nin"][0]), int(a.p["nin"][1])))
        if not ins:
            return
        if forced_to is not None:
            victim, collector = forced_to
            tid = make_tx(t, a, ins, [(victim, 0), (a.id, 0)], R_WITHDRAW)
            if tid >= 0:
                # the victim output is the first output of that tx; re-schedule it as a forced payment
                o = len(out_tx) - 2
                forced[o] = collector
                ub = blk + LOCK - 1
                if ub < n_blocks:
                    push(max(t + lognorm(_ln(2 * H), 0.8), bt[ub] + 1.0), E_OUT, o)
            return
        n = rint(int(a.p["batch"][0]), int(a.p["batch"][1]))
        dests = []
        for _ in range(n):
            k = w_classes[min(bisect_right(w_probs, unif()), 4)]
            if a.kind == SWAP and unif() < 0.3:
                k = TRADER
            dests.append((pick_member(k, t), 0))
        make_tx(t, a, ins, dests + [(a.id, 0)], R_WITHDRAW)

    # ---- exogenous schedules
    boot = agents[members[EXCHANGE][0]]
    for i in members[EXCHANGE] + members[SWAP] + members[SERVICE] + members[POOL]:
        ag = agents[i]
        n0 = {EXCHANGE: 500, SWAP: 250, SERVICE: 40, POOL: 0}[ag.kind]
        n0 = int(n0 * (sc if ag.kind != SERVICE else 1.0))
        for _ in range(n0 // 10):
            push(unif() * 0.6 * D, E_BOOT, (ag.id, 10))
        push(unif() * ag.p["period"], E_AGENT, (ag.id, 0))
        push(unif() * ag.p["period"] * 1.7, E_AGENT, (ag.id, 1))
    for i in members[RETAIL]:
        if unif() < 0.5:
            push(unif() * 1.0 * D, E_BOOT, (i, 1))
    cb_prob = min(1.0, 0.23 * sc)      # keeps coinbase outputs near 1.5 % of all outputs, as on the main chain
    for b_idx in range(n_blocks):
        if unif() < cb_prob:
            push(bt[b_idx], E_BLOCK, b_idx)
    for i in members[EXCHANGE] + members[SWAP]:
        ag = agents[i]
        rate = (260.0 if ag.kind == EXCHANGE else 140.0) * sc * ag.weight / D * (1.6 if ag.kind == SWAP else 1.0)
        n_events = rng.poisson(rate * 1.6 * t_end)
        tt = rng.uniform(0, t_end, n_events)
        diurnal = rng.random(n_events) < (0.625 * (1.0 + 0.6 * np.sin(2 * np.pi * tt / D)))   # diurnal thinning
        for t_event in tt[diurnal]:
            push(float(t_event), E_WITHDRAW, ag.id)
    for op in ransom_ops:                                 # victim payment bursts (intensity grows with delta)
        if d <= 0:
            break
        t0 = max(op.active_from, 2 * D)
        for _ in range(max(1, round((t_end - t0) / (6 * D)))):
            tb = t0 + unif() * max(t_end - t0 - D, 1.0)
            for _ in range(rng.poisson(4.0 * min(d, 2.0))):
                victim_id = pick_member(RETAIL, tb)
                e = pick_member(EXCHANGE, tb)
                push(tb - 1.0 * D * math.log(max(unif(), 1e-12)), E_VICTIM, (e, victim_id, op.id))

    pool_ids = members[POOL]
    # ---- main loop
    while heap:
        t_now, _, ev_code, ev = heapq.heappop(heap)
        if ev_code == E_OUT:
            on_output(ev, t_now)
        elif ev_code == E_BLOCK:
            rcpt = pool_ids[rint(0, len(pool_ids) - 1)] if unif() < 0.9 else pick_member(MINER, t_now)
            make_tx(t_now - 1e-3, agents[rcpt], [], [(rcpt, 0)], R_COINBASE)
        elif ev_code == E_WITHDRAW:
            on_withdraw(agents[ev], t_now)
        elif ev_code == E_AGENT:
            on_agent(agents[ev[0]], t_now, ev[1])
        elif ev_code == E_VICTIM:
            on_withdraw(agents[ev[0]], t_now, forced_to=(ev[1], ev[2]))
        else:                                             # E_BOOT: genesis allocation
            make_tx(t_now, boot, [], [(ev[0], 0)] * ev[1], R_BOOT)

    # ---- arrays
    n_tx = len(tx_block)
    actor = np.asarray(tx_actor, dtype=np.int64)
    a_ill = np.array([ag.illicit for ag in agents], dtype=np.int64)
    a_typ = np.array([ag.typ for ag in agents], dtype=np.int64)
    a_camp = np.array([ag.camp for ag in agents], dtype=np.int64)
    a_kind = np.array([ag.kind for ag in agents], dtype=np.int64)
    in_tx_a = np.asarray(in_tx, dtype=np.int64)
    out_tx_a = np.asarray(out_tx, dtype=np.int64)
    roles = np.asarray(tx_role, dtype=np.int64)
    scored = ~np.isin(roles, (R_COINBASE, R_BOOT))
    flows = {
        "block_t": block_t, "n_agents": n_agents,
        "tx_block": np.asarray(tx_block, dtype=np.int64), "tx_time": np.asarray(tx_time, dtype=np.float64),
        "tx_actor": actor, "tx_role": roles, "tx_fee": np.asarray(tx_fee, dtype=np.int64),
        "tx_extra": np.asarray(tx_extra, dtype=np.int64), "tx_dsa": np.asarray(tx_dsa, dtype=np.int64),
        "tx_addk": np.asarray(tx_addk, dtype=np.int64),
        "tx_n_in": np.bincount(in_tx_a, minlength=n_tx), "tx_n_out": np.bincount(out_tx_a, minlength=n_tx),
        "tx_label": a_ill[actor] * scored, "tx_typology": np.where(a_ill[actor] == 1, a_typ[actor], -1),
        "tx_campaign": np.where(a_ill[actor] == 1, a_camp[actor], -1),
        "tx_hardneg": (np.isin(a_kind[actor], HARD_NEGATIVE_KINDS) & (a_ill[actor] == 0) & scored).astype(np.int64),
        "tx_scored": scored.astype(np.int64), "tx_kind": a_kind[actor],
        "out_tx": out_tx_a, "out_block": np.asarray(out_block, dtype=np.int64),
        "out_cb": np.asarray(out_cb, dtype=np.int64), "out_owner": np.asarray(out_owner, dtype=np.int64),
        "in_tx": in_tx_a, "in_out": np.asarray(in_out, dtype=np.int64), "config": cfg.as_dict(),
    }
    assert np.all(np.diff(flows["out_block"]) >= 0), "outputs must be created in chain order"
    assert np.all(np.diff(flows["tx_block"]) >= 0), "transactions must be created in chain order"
    return flows


# =========================================================================== phase 2: decoy selection
def pick_outputs(rng, dsa: np.ndarray, usable: np.ndarray, avg_dt: np.ndarray, cum: np.ndarray, young: np.ndarray):
    """One candidate decoy per ring.  Returns a global output index or -1 for a rejected pick.

    dsa 0 follows wallet2: x ~ Gamma(19.28, 1/1.61); age = exp(x) seconds; ages below the 10-block
    lock are redrawn uniformly inside the recent-spend window; the age is converted to an output
    count with the average output time, a block is located in the cumulative output distribution,
    and one output is drawn uniformly inside that block.
    """
    n = dsa.shape[0]
    x = rng.gamma(GAMMA_SHAPE, 1.0 / GAMMA_RATE, n)
    age = np.exp(x)
    age = np.where(age > UNLOCK_S, age - UNLOCK_S, np.floor(rng.uniform(0.0, RECENT_S, n)))
    alt = np.exp(rng.normal(8.8, 1.3, n))                       # dsa 2: recent-heavy
    age = np.where(dsa == 2, alt, age)
    age = np.where(young, rng.uniform(0.0, 2 * RECENT_S, n), age)   # crafted rings (adversary)
    back = np.floor(age / avg_dt)
    back = np.where(dsa == 1, np.floor(rng.random(n) * usable), back)   # dsa 1: uniform
    ok = back < usable
    pseudo = (usable - 1 - np.minimum(back, usable - 1)).astype(np.int64)
    blk = np.searchsorted(cum, pseudo, side="right")
    first = np.where(blk > 0, cum[np.maximum(blk - 1, 0)], 0)
    cnt = cum[blk] - first
    out = first + np.minimum((rng.random(n) * cnt).astype(np.int64), np.maximum(cnt - 1, 0))
    out[~ok | (cnt <= 0)] = -1
    return out


def _past_outputs(flows: dict, history_days: float, seed: int, ring_size: int) -> np.ndarray:
    """Outputs per block for ``history_days`` of chain before the economy, at the economy's mean rate."""
    n_blocks = flows["block_t"].shape[0]
    n_hist = round(history_days * D / BLOCK_S)
    rate = flows["out_block"].shape[0] / max(n_blocks, 1)
    return np.random.default_rng([int(seed), 271828, int(ring_size)]).poisson(rate, n_hist).astype(np.int64)


def attach_rings(flows: dict, ring_size: int = 16, n_neg: int = 16, seed: int = 0, craft: bool = False,
                 history_days: float | None = None) -> dict:
    """Publish the economy under a given protocol era and return the observable world plus ground truth.

    ``history_days`` (default: the value stored in the economy's configuration) prepends older blocks
    whose outputs are decoy candidates only.  Global output indices then count those outputs first,
    as on the real chain; the outputs that some ring actually uses are added to the world as external
    outputs (no source transaction, negative block numbers), and ``out_gidx`` keeps their global index.
    """
    w = {k: v for k, v in flows.items()}
    rng = np.random.default_rng([int(seed), 104729, int(ring_size)])
    n_blocks = flows["block_t"].shape[0]
    out_block, out_cb = flows["out_block"], flows["out_cb"]
    cum = np.cumsum(np.bincount(out_block, minlength=n_blocks)).astype(np.int64)
    ring_tx, real = flows["in_tx"], flows["in_out"]
    n_r = ring_tx.shape[0]
    w["ring_tx"], w["ring_real_out"] = ring_tx, real
    w["ring_size"] = int(ring_size)
    if ring_size <= 0 or n_r == 0:                            # FCMP++-like era: inputs reveal no candidates
        w["ring_members"] = np.zeros((n_r, 0), dtype=np.int64)
        w["ring_real_pos"] = np.full(n_r, -1, dtype=np.int64)
        w["ring_neg"] = np.zeros((n_r, 0), dtype=np.int64)
        w["world_hash"] = world_hash(w)
        return w
    strict = bool(flows.get("config", {}).get("strict_sampling", False))
    if history_days is None:
        history_days = float(flows.get("config", {}).get("history_days", 0.0))
    past = _past_outputs(flows, history_days, seed, ring_size) if history_days > 0 else np.zeros(0, np.int64)
    n_hist, n_past = past.shape[0], int(past.sum())
    blk = flows["tx_block"][ring_tx]
    if n_hist:                                               # chain coordinates that include the past
        cum = np.r_[np.cumsum(past), n_past + cum].astype(np.int64)
        hb = blk + n_hist
        usable = np.maximum(cum[np.maximum(hb - LOCK, 0)], 1).astype(np.float64)
        span = np.minimum(hb, YEAR_BLOCKS)                    # wallet2 averages output times over the last year
        older = np.where(hb > YEAR_BLOCKS, cum[np.maximum(hb - YEAR_BLOCKS - 1, 0)], 0)
        avg_dt = BLOCK_S * span / np.maximum(cum[np.maximum(hb - 1, 0)] - older, 1).astype(np.float64)
        real = real + n_past
        out_cb_g = np.r_[np.zeros(n_past, np.int64), out_cb]
        out_block_g = np.r_[np.repeat(np.arange(-n_hist, 0), past), out_block]
    else:
        usable = cum[np.maximum(blk - LOCK, 0)].astype(np.float64)
        usable = np.maximum(usable, 1.0)
        tot = cum[np.maximum(blk - 1, 0)].astype(np.float64)
        avg_dt = BLOCK_S * np.maximum(blk, 1) / np.maximum(tot, 1.0)
        out_cb_g, out_block_g = out_cb, out_block
    dsa = flows["tx_dsa"][ring_tx]
    illicit = flows["tx_label"][ring_tx] == 1

    w["ring_usable"], w["ring_avg_dt"] = usable, avg_dt
    mem = np.full((n_r, ring_size), -1, dtype=np.int64)
    mem[:, 0] = real
    cnt = np.ones(n_r, dtype=np.int64)
    # a ring cannot be larger than the set of usable outputs (early warm-up blocks)
    target = np.minimum(ring_size, usable.astype(np.int64))
    for _ in range(400):
        idx = np.flatnonzero(cnt < target)
        if idx.size == 0:
            break
        young = craft & illicit[idx] & (cnt[idx] <= 3)
        candidates = pick_outputs(rng, dsa[idx], usable[idx], avg_dt[idx], cum, young)
        ok = candidates >= 0
        c = np.where(ok, candidates, 0)
        ok &= ~((out_cb_g[c] == 1) & (out_block_g[c] + COINBASE_LOCK > blk[idx]))  # locked coinbase
        ok &= ~(mem[idx] == c[:, None]).any(axis=1)                               # duplicate or the real spend
        a = idx[ok]
        mem[a, cnt[a]] = c[ok]
        cnt[a] += 1
    short = cnt < ring_size                                   # (rare) pad from any usable output
    for r in np.flatnonzero(short):
        pool = np.setdiff1d(np.arange(int(usable[r])), mem[r, :cnt[r]])
        if strict:
            pool = pool[out_block_g[pool] + np.where(out_cb_g[pool] == 1, COINBASE_LOCK, LOCK) <= blk[r]]
        need = ring_size - cnt[r]
        if pool.size >= need:
            mem[r, cnt[r]:] = rng.choice(pool, need, replace=False)
            cnt[r] = ring_size
    keep = cnt == ring_size
    # rings that cannot be filled (first minutes of the chain) keep duplicates of the real spend removed later
    mem[~keep, 1:] = mem[~keep, :1]
    order = np.argsort(mem, axis=1, kind="stable")
    mem = np.take_along_axis(mem, order, axis=1)
    w["ring_members"] = mem
    w["ring_real_pos"] = np.argmax(mem == real[:, None], axis=1).astype(np.int64)
    w["ring_valid"] = keep.astype(np.int64)

    # Synthetic decoys drawn from the public reference algorithm at the same chain state.  They are
    # exact samples of the decoy law and act as negatives for the label-free deconvolution objective.
    neg = np.full((n_r, n_neg), -1, dtype=np.int64)
    z0 = np.zeros(n_r, dtype=np.int64)
    zf = np.zeros(n_r, dtype=bool)
    for j in range(n_neg):
        todo = np.arange(n_r)
        for _ in range(60):
            if todo.size == 0:
                break
            candidates = pick_outputs(rng, z0[todo], usable[todo], avg_dt[todo], cum, zf[todo])
            ok = candidates >= 0
            c = np.where(ok, candidates, 0)
            ok &= ~((out_cb_g[c] == 1) & (out_block_g[c] + COINBASE_LOCK > blk[todo]))
            neg[todo[ok], j] = c[ok]
            todo = todo[~ok]
        if strict and todo.size:
            raise RuntimeError("Reference decoy sampling exhausted; no synthetic negatives fabricated")
        neg[todo, j] = real[todo]
    w["ring_neg"] = neg
    if n_hist:
        _keep_used_past(w, flows, n_past, out_block_g)
    w["world_hash"] = world_hash(w)
    return w


def _keep_used_past(w: dict, flows: dict, n_past: int, out_block_g: np.ndarray) -> None:
    """Turn global output indices back into world indices: past outputs used by some ring come first
    (as external outputs without a source transaction), then the outputs of the economy."""
    used = np.unique(np.r_[w["ring_members"].reshape(-1), w["ring_neg"].reshape(-1)])
    ext = used[used < n_past]
    n_ext = ext.size

    def local(g: np.ndarray) -> np.ndarray:
        return np.where(g < n_past, np.searchsorted(ext, g), g - n_past + n_ext)
    w["ring_members"] = local(w["ring_members"])
    w["ring_neg"] = local(w["ring_neg"])
    w["ring_real_out"] = flows["in_out"] + n_ext
    w["in_out"] = flows["in_out"] + n_ext
    n_out = flows["out_tx"].shape[0]
    w["out_tx"] = np.r_[np.full(n_ext, -1, np.int64), flows["out_tx"]]
    w["out_block"] = np.r_[out_block_g[ext], flows["out_block"]]
    w["out_cb"] = np.r_[np.zeros(n_ext, np.int64), flows["out_cb"]]
    w["out_owner"] = np.r_[np.full(n_ext, -1, np.int64), flows["out_owner"]]
    w["out_gidx"] = np.r_[ext, np.arange(n_out) + n_past].astype(np.float64)


def simulate(cfg: SimConfig) -> dict:
    """Convenience wrapper: economy + rings for the era given in the configuration."""
    if cfg.warmup_days < 0:
        raise ValueError("warmup_days must be nonnegative")
    if cfg.warmup_days == 0:
        flows = simulate_flows(cfg)
        return attach_rings(flows, cfg.ring_size, cfg.n_neg, cfg.seed, craft=cfg.adversary >= 3,
                            history_days=cfg.history_days)
    if cfg.holdout_typology != -1:
        raise ValueError("Warmup with typology holdout requires a separate activation protocol")
    cut = round(cfg.warmup_days * D / BLOCK_S)
    if cut < 1:
        raise ValueError("Warmup must cover at least one block")
    full = replace(cfg, days=cfg.days + cut * BLOCK_S / D, warmup_days=0.0)
    w = simulate(full)
    return _observation_window(w, cut, cfg)


def _observation_window(w: dict, cut: int, cfg: SimConfig) -> dict:
    """Hide pre-window transactions while retaining their referenced outputs, including true spends."""
    first = int(np.searchsorted(w["tx_block"], cut))
    rings = w["ring_tx"] >= first
    inputs = w["in_tx"] >= first
    keep = w["out_tx"] >= first
    for key in ("ring_members", "ring_neg", "ring_real_out"):
        keep[w[key][rings].reshape(-1)] = True
    keep[w["in_out"][inputs]] = True
    remap = np.full(keep.size, -1, dtype=np.int64)
    remap[keep] = np.arange(np.count_nonzero(keep))
    result = dict(w)
    for key, value in w.items():
        if not isinstance(value, np.ndarray):
            continue
        if key.startswith("tx_"):
            result[key] = value[first:].copy()
        elif key.startswith("out_"):
            result[key] = value[keep].copy()
        elif key.startswith("ring_"):
            result[key] = value[rings].copy()
    result["out_gidx"] = w.get("out_gidx", np.arange(keep.size))[keep]
    result["out_tx"] = np.maximum(result["out_tx"] - first, -1)
    result["out_block"] -= cut
    result["tx_block"] -= cut
    origin = w["block_t"][cut - 1]
    result["block_t"] = w["block_t"][cut:] - origin
    result["tx_time"] -= origin
    result["ring_tx"] -= first
    result["in_tx"] = w["in_tx"][inputs] - first
    result["in_out"] = remap[w["in_out"][inputs]]
    for key in ("ring_members", "ring_neg", "ring_real_out"):
        result[key] = remap[result[key]]
    result["config"] = cfg.as_dict()
    result["world_hash"] = world_hash(result)
    return result


def world_hash(w: dict[str, Any]) -> str:
    """SHA-256 over every array of a world (determinism and artifact integrity checks)."""
    h = hashlib.sha256()
    for k in sorted(w):
        v = w[k]
        if isinstance(v, np.ndarray):
            h.update(str(k).encode())
            h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def wallet2_age_logpdf(age_s: np.ndarray) -> np.ndarray:
    """Log-density (in seconds) of the age targeted by the wallet2 picker.

    Closed form of the modified log-gamma law: the mass that the log-gamma puts below the lock
    time is spread uniformly over the recent-spend window; the rest is the log-gamma shifted by
    the lock time.  ``age_s`` is the age measured from the moment the output became spendable.
    """
    from scipy.stats import gamma as _g
    a = np.maximum(np.asarray(age_s, dtype=np.float64), 0.0)
    p_recent = _g.cdf(math.log(UNLOCK_S), GAMMA_SHAPE, scale=1.0 / GAMMA_RATE)
    y = a + UNLOCK_S
    dens = _g.pdf(np.log(y), GAMMA_SHAPE, scale=1.0 / GAMMA_RATE) / y
    dens = dens + np.where(a < RECENT_S, p_recent / RECENT_S, 0.0)
    return np.log(np.maximum(dens, 1e-300))


def adversary_cost(flows: dict) -> dict:
    """What evasion costs the illicit actors: latency of their spends and number of transactions."""
    ill = flows["tx_label"][flows["in_tx"]] == 1
    age_h = (flows["tx_block"][flows["in_tx"]] - flows["out_block"][flows["in_out"]]) * BLOCK_S / H
    n_ill = int(flows["tx_label"].sum())
    return {"median_spend_age_h": float(np.median(age_h[ill])) if ill.any() else float("nan"),
                "mean_spend_age_h": float(age_h[ill].mean()) if ill.any() else float("nan"),
                "illicit_txs": n_ill, "illicit_share": float(n_ill / max(1, int(flows["tx_scored"].sum())))}
