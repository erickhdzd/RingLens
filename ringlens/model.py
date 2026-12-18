"""RingLens and its neural baselines (PyTorch, no third-party graph library).

The model answers one question per transaction - "how risky is this?" - on a ledger whose
transaction graph is hidden.  Every input of a Monero transaction names a ring of candidate
outputs and exactly one of them is really spent, so the graph is a latent variable.  The
architecture mirrors that structure:

1. ``RingScorer``      scores each candidate with a log likelihood ratio g = log r - log d
                       (real-spend law over decoy law); a softmax over the ring approximates a posterior.
2. ``sinkhorn``        approximately projects the posteriors toward "every output is spent at most once"
                       and is the entry point for side information (known spends).  Online scoring uses
                       ``causal_consistency``, which only lets a ring yield to earlier rings.
3. ``RingConv``        lightweight message passing over the *expected* graph (posterior-weighted edges).
4. ``TemporalEncoder`` a small Transformer over the chain-ordered transaction stream (overlapping
                       windows, block-causal masking, relative time encoding).
5. a risk head         whose logit is calibrated outside the network (see ``engine``/``stats``).

All baselines are switches of the same class (``ModelConfig``), which keeps comparisons fair: same
optimizer, same data path, same number of training steps.

Only long-stable PyTorch APIs are used (``index_add``, ``scaled_dot_product_attention``, ``LayerNorm``);
no in-place writes happen on tensors that require gradients.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    d: int = 64                     # hidden width
    d_edge: int = 16                # width of node embeddings seen by the ring scorer
    d_msg: int = 32                 # message width
    gnn_layers: int = 2
    tf_layers: int = 2
    tf_heads: int = 4
    window: int = 128               # transactions per attention window (half of it is history only)
    dropout: float = 0.1
    use_graph: bool = True
    use_temporal: bool = True
    posterior: str = "learned"      # learned | age | uniform | map | truth
    sinkhorn_iters: int = 3
    causal: bool = True             # True: a score only depends on the past (online); False: retrospective
    spend_loss: str = "self"        # self (label-free) | full (true spends) | none
    spend_weight: float = 0.5
    detach_posterior: bool = True   # blocks direct risk gradients through weights, not through a shared encoder
    ratio_clip: float = 8.0         # |g| <= clip keeps likelihood ratios finite
    independent_spend_encoder: bool = False
    frozen_spend: bool = False
    permute_weights: bool = False
    checkpoint: bool = True         # recompute large activations in the backward pass (less GPU memory, same result)

    def as_dict(self) -> dict:
        return asdict(self)


def _mlp(n_in: int, n_hidden: int, n_out: int, drop: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(n_hidden, n_out))


# --------------------------------------------------------------------------- latent spend graph
class RingScorer(nn.Module):
    """g(candidate, spender): bounded log likelihood ratio that the candidate is the real spend."""

    def __init__(self, d: int, d_edge: int, n_edge: int, mode: str, clip: float, drop: float):
        super().__init__()
        self.mode, self.clip = mode, clip
        self.proj_src = nn.Linear(d, d_edge)
        self.proj_dst = nn.Linear(d, d_edge)
        self.external = nn.Parameter(torch.zeros(1, d_edge))       # candidates created outside the loaded window
        self.net = _mlp(2 if mode == "age" else n_edge + 3 * d_edge, 48, 1, drop)

    def tables(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project every node once; candidates then only gather rows (keeps memory linear in edges x d_edge)."""
        return torch.cat([self.proj_src(h), self.external], dim=0), self.proj_dst(h)

    def forward(self, tables, src: torch.Tensor, dst: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        # src [R, K] (index N = external), dst [R], feat [R, K, F]  ->  [R, K]
        if self.mode == "age":
            z = feat[..., :2]                                       # age and decoy log-density only
        else:
            a = tables[0][src]
            b = tables[1][dst].unsqueeze(1).expand(-1, src.shape[1], -1)
            z = torch.cat([feat, a, b, a * b], dim=-1)
        raw = self.net(z).squeeze(-1)
        return self.clip * torch.tanh(raw / self.clip)


def sinkhorn(q: torch.Tensor, out: torch.Tensor, n_out: int, iters: int, known: torch.Tensor | None = None):
    """Alternating KL projections of ring posteriors q [R, S] onto

        rows sum to 1 (one real spend per ring)  and  columns sum to at most 1 (an output is spent once).

    ``known`` [R, S] (bool) marks true spends that the analyst knows from side information; they are
    pinned and thereby removed as candidates everywhere else (a soft chain reaction).  Differentiable.
    """
    flat = out.reshape(-1)
    if known is not None and bool(known.any()):
        kf = known.to(q.dtype)
        ring_known = known.any(dim=1, keepdim=True)
        out_known = q.new_zeros(n_out).index_add(0, flat, kf.reshape(-1)) > 0
        q = torch.where(ring_known, kf, q)
        q = torch.where(out_known[out] & ~known, torch.zeros_like(q), q)
    for _ in range(iters):
        col = q.new_zeros(n_out).index_add(0, flat, q.reshape(-1))
        q = q / col.clamp_min(1.0)[out]
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return q


def causal_consistency(q: torch.Tensor, order: torch.Tensor, first: torch.Tensor, iters: int,
                       known: torch.Tensor | None = None):
    """Online counterpart of ``sinkhorn``: a ring only yields to mass claimed by *earlier* rings.

    The bidirectional projection lets later rings change the posterior of earlier ones, which would
    leak the future into an online score.  Here candidate (ring r, output o) is discounted by the mass
    that earlier rings already claim on o, with the factor 1 / (1 + sum_{r' < r} q[r', o]), and rows are
    renormalized (a soft, never-zero discount; the hard form 1 - sum is over-confident in practice).  ``order`` sorts the flattened candidates by (output, ring) and ``first`` gives,
    for every sorted position, the position where its output's group starts.  The correction factor is
    computed without gradient (in float64, on the CPU for backends without float64) and applied to q,
    so gradients still reach q itself.
    """
    if known is not None and bool(known.any()):
        raise ValueError("Known spends require retrospective inference; availability times are not modeled")
    r, s = q.shape
    with torch.no_grad():
        dev = q.device
        work = q.detach().to("cpu" if dev.type == "mps" else dev, torch.float64)
        o_, f_ = order.to(work.device), first.to(work.device)
        base = work
        for _ in range(iters):
            qs = work.reshape(-1)[o_]
            before = torch.cumsum(qs, dim=0) - qs
            free = 1.0 / (1.0 + (before - before[f_]).clamp_min(0.0))
            adj = torch.zeros_like(qs).index_add(0, o_, base.reshape(-1)[o_] * free).reshape(r, s)
            work = adj / adj.sum(dim=1, keepdim=True).clamp_min(1e-12)
        ratio = (work / base.clamp_min(1e-12)).to(dev, q.dtype)
    q2 = q * ratio
    return q2 / q2.sum(dim=1, keepdim=True).clamp_min(1e-12)


class RingConv(nn.Module):
    """One round of message passing over the expected spend graph (sum of posterior-weighted messages)."""

    def __init__(self, d: int, d_msg: int, drop: float):
        super().__init__()
        self.w_in = nn.Linear(d, d_msg)
        self.w_out = nn.Linear(d, d_msg)
        self.upd = _mlp(d + 2 * d_msg, d, d, drop)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, src, dst, q, inv_in, inv_out, causal: bool):
        # src, dst, q are flat [E]; src == N marks an external candidate that sends and receives nothing
        n = h.shape[0]
        mi = self.w_in(h)
        mi = torch.cat([mi, mi.new_zeros(1, mi.shape[1])], dim=0)
        m_in = mi.new_zeros(n, mi.shape[1]).index_add(0, dst, mi[src] * q.unsqueeze(1)) * inv_in
        if causal or src.numel() == 0:
            m_out = torch.zeros_like(m_in)          # online mode: nothing flows from the future to the past
        else:
            mo = self.w_out(h)[dst] * q.unsqueeze(1)
            m_out = mo.new_zeros(n + 1, mo.shape[1]).index_add(0, src, mo)[:n] * inv_out
        return self.norm(h + self.upd(torch.cat([h, m_in, m_out], dim=1)))


def _call(module: nn.Module, recompute: bool, *args) -> torch.Tensor:
    """Run ``module``; while training with ``recompute`` its activations are not kept but recomputed
    in the backward pass.  The random state is restored for the recomputation, so dropout masks and
    results are the same as without it; only the peak memory changes."""
    if recompute and module.training and torch.is_grad_enabled():
        return checkpoint(module, *args, use_reentrant=False)
    return module(*args)


# --------------------------------------------------------------------------- temporal encoder
class _Block(nn.Module):
    """Pre-norm Transformer block with an explicit boolean 'may attend' mask."""

    def __init__(self, d: int, heads: int, drop: float):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = _mlp(d, 2 * d, d, drop)

    def forward(self, x: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        drop = self.drop if self.training else 0.0
        if torch.are_deterministic_algorithms_enabled():      # the fused kernels have no deterministic backward
            with sdpa_kernel(SDPBackend.MATH):
                a = functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=allow, dropout_p=drop)
        else:
            a = functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=allow, dropout_p=drop)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


class TemporalEncoder(nn.Module):
    """Small Transformer over the transaction stream in chain order.

    The stream is cut into overlapping windows (stride = half a window).  Each transaction is read
    from the window in which it sits in the second half, so it always has at least half a window of
    history.  Time enters as sine and cosine features of the block offset inside the window, which makes the encoder
    invariant to a global shift of block heights.  In causal mode a transaction may only attend to
    transactions of the same or earlier blocks.
    """
    PERIODS = (4.0, 16.0, 64.0, 256.0, 720.0, 5040.0)       # blocks: 8 minutes ... one week
    freq: torch.Tensor                                       # angular frequencies, a buffer set in __init__

    def __init__(self, d: int, heads: int, layers: int, window: int, drop: float, recompute: bool = False):
        super().__init__()
        self.window, self.half, self.recompute = window, window // 2, recompute
        self.time = nn.Linear(2 * len(self.PERIODS), d)
        self.pad = nn.Parameter(torch.zeros(1, d))
        self.blocks = nn.ModuleList([_Block(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.register_buffer("freq", torch.tensor([2.0 * math.pi / period for period in self.PERIODS]),
                             persistent=False)

    def forward(self, h: torch.Tensor, seq: torch.Tensor, block: torch.Tensor, causal: bool) -> torch.Tensor:
        ns, half, win = int(seq.shape[0]), self.half, self.window
        if ns == 0:
            return torch.zeros_like(h)
        chunks = max(1, math.ceil(ns / half))
        tail = chunks * half - ns
        tok = torch.cat([self.pad.expand(half, -1), h[seq], self.pad.repeat(tail, 1)], dim=0)
        blk = torch.cat([block.new_full((half,), -1), block[seq], block.new_full((tail,), -1)], dim=0)
        pad = torch.cat([torch.ones(half, dtype=torch.bool, device=h.device),
                         torch.zeros(ns, dtype=torch.bool, device=h.device),
                         torch.ones(tail, dtype=torch.bool, device=h.device)], dim=0)
        idx = (torch.arange(chunks, device=h.device).unsqueeze(1) * half
               + torch.arange(win, device=h.device).unsqueeze(0))                       # [C, W]
        x, b, p = tok[idx], blk[idx], pad[idx]
        anchor = b.masked_fill(p, 1 << 40).min(dim=1, keepdim=True).values
        rel = (b - anchor).clamp_min(0).to(h.dtype).masked_fill(p, 0.0)
        ang = rel.unsqueeze(-1) * self.freq
        x = x + self.time(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))
        allow = (~p).unsqueeze(1).expand(-1, win, -1)                                    # keys must be real
        if causal:
            allow = allow & (b.unsqueeze(1) <= b.unsqueeze(2))                          # key block <= query block
        allow = allow | torch.eye(win, dtype=torch.bool, device=h.device).unsqueeze(0)  # never an empty row
        allow = allow.unsqueeze(1)                                                       # broadcast over heads
        for layer in self.blocks:
            x = _call(layer, self.recompute, x, allow)
        x = self.norm(x)[:, half:, :].reshape(chunks * half, -1)[:ns]
        return torch.zeros_like(h).index_add(0, seq, x)


# --------------------------------------------------------------------------- the model
class RingLens(nn.Module):
    def __init__(self, n_feat: int, n_edge: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.enc = nn.Sequential(nn.Linear(n_feat, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d),
                                 nn.LayerNorm(d))
        self.spend_enc = (nn.Sequential(nn.Linear(n_feat, d), nn.GELU(), nn.Dropout(cfg.dropout),
                                        nn.Linear(d, d), nn.LayerNorm(d))
                          if cfg.independent_spend_encoder else None)
        self.scorer = (RingScorer(d, cfg.d_edge, n_edge, cfg.posterior, cfg.ratio_clip, cfg.dropout)
                       if cfg.use_graph and cfg.posterior in ("learned", "age") else None)
        self.conv_layers = nn.ModuleList([RingConv(d, cfg.d_msg, cfg.dropout) for _ in range(cfg.gnn_layers)]
                                   if cfg.use_graph else [])
        self.temporal = (TemporalEncoder(d, cfg.tf_heads, cfg.tf_layers, cfg.window, cfg.dropout, cfg.checkpoint)
                         if cfg.use_temporal else None)
        self.head = _mlp(d * (1 + int(cfg.use_graph) + int(cfg.use_temporal)), d, 1, cfg.dropout)

    def forward(self, g: dict) -> dict:
        cfg = self.cfg
        h0 = self.enc(g["x"])
        out: dict = {}
        parts = [h0]
        h = h0
        if cfg.use_graph:
            r, s = g["e_src"].shape
            if r > 0 and s > 0:
                if self.scorer is not None:
                    tables = self.scorer.tables(self.spend_enc(g["x"]) if self.spend_enc is not None else h0)
                    logit_r = _call(self.scorer, cfg.checkpoint, tables, g["e_src"], g["ring_tx"], g["e_feat"])
                    q = torch.softmax(logit_r, dim=1)
                    out["ring_logit"], out["tables"] = logit_r, tables
                elif cfg.posterior in ("map", "truth"):
                    q = g["fixed_q"]
                else:
                    q = h0.new_full((r, s), 1.0 / s)
                if cfg.sinkhorn_iters > 0 and cfg.causal:
                    q = causal_consistency(q, g['out_order'], g['out_first'], cfg.sinkhorn_iters, g.get('known'))
                elif cfg.sinkhorn_iters > 0:
                    q = sinkhorn(q, g["e_out"], g["n_out"], cfg.sinkhorn_iters, g.get("known"))
                out["q"] = q
                weights = torch.roll(q, shifts=1, dims=1) if cfg.permute_weights else q
                qm = (weights.detach() if cfg.detach_posterior else weights).reshape(-1)
            else:                                   # no candidates on chain (FCMP++-like era): no edges at all
                qm = h0.new_zeros(0)
            src = g["e_src"].reshape(-1)
            for conv in self.conv_layers:
                h = _call(conv, cfg.checkpoint, h, src, g["e_dst"], qm, g["inv_in"], g["inv_out"], cfg.causal)
            parts.append(h)
        if self.temporal is not None:
            parts.append(self.temporal(h, g["seq"], g["block"], cfg.causal))
        z = torch.cat(parts, dim=1)
        out["z"] = z
        out["logit"] = self.head(z).squeeze(-1)
        return out


def spend_loss(model: RingLens, out: dict, g: dict, rings: torch.Tensor) -> torch.Tensor:
    """Objective that trains the ring posterior on the rings indexed by ``rings``.

    ``full``  cross-entropy against the true spend (only possible where ground truth exists).
    ``self``  label-free ring likelihood.  With g = log r - log d, the likelihood of a ring relative to
              an all-decoy ring is  mean_i exp g(x_i) / Z,  Z = E_decoy[exp g].  Z is estimated from
              synthetic decoys drawn with the public reference algorithm and pooled over rings that share
              a discrete context group; pooling many decoys reduces normalizer variance
              (a per-ring normalizer is biased and yields over-confident posteriors).
    """
    mode = model.cfg.spend_loss
    logit_r = out["ring_logit"][rings]
    if mode == "full":
        return functional.cross_entropy(logit_r, g["ring_real"][rings])
    scorer = model.scorer
    if scorer is None:
        raise ValueError("the label-free objective needs a learned ring scorer (posterior='learned')")
    neg = scorer(out["tables"], g["n_src"][rings], g["ring_tx"][rings], g["n_feat"][rings])
    grp = g["ring_group"][rings]
    n_g = int(g["n_groups"])
    m = neg.detach().max()
    z_sum = neg.new_zeros(n_g).index_add(0, grp, torch.exp(neg - m).sum(dim=1))
    cnt = neg.new_zeros(n_g).index_add(0, grp, neg.new_full((int(rings.shape[0]),), float(neg.shape[1])))
    log_z = torch.log(z_sum.clamp_min(1e-30) / cnt.clamp_min(1.0)) + m
    ll = torch.logsumexp(logit_r, dim=1) - math.log(logit_r.shape[1]) - log_z[grp]
    return -ll.mean()


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# Named variants used by the experiments (every one is the same class with different switches).
VARIANTS: dict[str, dict] = {
    "ringlens": {},                                                       # label-free posterior, online
    "ringlens_full": {"spend_loss": "full"},                                 # upper bound: true spends known
    "ringlens_nospend": {"spend_loss": "none", "detach_posterior": False},      # attention trained by risk only
    "ringlens_retro": {"causal": False},                                     # retrospective (forensic) mode
    "ringlens_nosink": {"sinkhorn_iters": 0},
    "ringlens_age": {"posterior": "age"},                                    # neural MAP decoder (age only)
    "gnn_uniform": {"posterior": "uniform", "spend_loss": "none", "sinkhorn_iters": 0, "use_temporal": False},
    "graph_only": {"use_temporal": False},
    "graph_uniform_consistency": {"use_temporal": False, "posterior": "uniform", "spend_loss": "none"},
    "graph_age": {"use_temporal": False, "posterior": "age"},
    "graph_nosink": {"use_temporal": False, "sinkhorn_iters": 0},
    "graph_attention": {"use_temporal": False, "spend_loss": "none", "detach_posterior": False},
    "graph_independent": {"use_temporal": False, "independent_spend_encoder": True},
    "graph_frozen": {"use_temporal": False, "independent_spend_encoder": True, "frozen_spend": True},
    "graph_map": {"use_temporal": False, "posterior": "map", "spend_loss": "none", "sinkhorn_iters": 0},
    "graph_truth": {"use_temporal": False, "posterior": "truth", "spend_loss": "none", "sinkhorn_iters": 0},
    "graph_permuted": {"use_temporal": False, "permute_weights": True},
    "graph_retro": {"use_temporal": False, "causal": False},
    "graph_oracle": {"use_temporal": False, "spend_loss": "full"},
    "transformer_only": {"use_graph": False, "spend_loss": "none"},
    "mlp": {"use_graph": False, "use_temporal": False, "spend_loss": "none"},
}
