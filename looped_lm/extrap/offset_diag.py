"""No-training analysis of the per-sample offset of the one-step map (README.md, "Graded handoff
training": what fails is the spread per sample).

    python -m looped_lm.extrap.offset_diag --runs RUN_DIR [RUN_DIR ...] --out PATH [--ckpt latest]
        [--cell NAME D ELL_MIN ELL_MAX] [--samples 2000] [--bs 256] [--device cuda] [--interventions]
        [--lookup] [--report]

On single-fork S-TF runs (graded or not; alpha_sweep's requirements), one cell (default: the
control, d = 4, ell = 3; alpha_sweep.cell_set's samples, the same as the sweep's): per sample, r_3
at each of the 16 alphas of the sweep's path side (ALPHAS), exactly as alpha_sweep computes it:
condition U, iteration 2 handed the run's own soft handoff, iteration 3 handed
alpha E[a_1] + (1 - alpha) E[b_1], r_3 = sigmoid(logit a_2 - logit b_2). Stored per sample.

1. Monotonicity: per sample, the Spearman correlation of r_3 with alpha over the 16 alphas (ties
   averaged; NaN where r_3 is constant); the fraction of samples whose r_3 never decreases with
   alpha (by more than MONO_TOL, and by more than MONO_TOL_LOOSE).
2. Offset stability: b_s = r_3(0.5) - 0.5; the residuals e_s(alpha) = r_3(alpha) - alpha; across
   samples, the correlation of e(alpha) with b_s at each alpha, and the mean correlation between
   the residuals at two different alphas in STABLE_RANGE; the share of the residuals' variance over
   STABLE_RANGE that is between samples (each sample's mean residual), the rest within.
3. What explains b_s: R^2 of a linear fit (with intercept), in sample and by CV_FOLDS-fold
   cross-validation, per feature and per group:
   - embedding: cos(E[a_1], E[b_1]); the norms of E[a_1], E[b_1], E[a_2], E[b_2] (E: the tied
     embedding, the rows the handoff and the head use);
   - position: the list index of the edges a_1 > a_2 and b_1 > b_2 (the two edges read at k = 3),
     their signed and absolute distance, and whether the path's edge is listed first;
   - injection: the query's handoff scale (the RMS of its s_1, every handoff rescaled to it), the
     norm of its injected input (the prelude's output at "?"), and that input's cosine with E[a_1]
     and with E[b_1];
   - all of them; and, for all of them together, a small nonlinear fit (gradient-boosted
     regression trees: TREE_ROUNDS trees of depth TREE_DEPTH, learning rate TREE_LR, at least
     TREE_MIN_LEAF samples per leaf; the same folds), so that "neither group" isn't an artifact of
     linearity.

--interventions (README, "Interventions on the offset"): the same samples, condition U, all 16
alphas, each changing one thing (walk3), r_3 and b_s again:
- swap: at iteration 3 the injected input is another sample's (the donor: the previous sample of
  the batch, cyclically), the handoff unchanged; the correlation of the new b_s with the sample's
  own b_s and with the donor's;
- scale: every handoff (iterations 2 and 3) rescaled to one global RMS, the mean of the per-sample
  scale over the cell, instead of the query's own;
- restrict: at iteration 3, in every core and coda layer, the query attends only to BOS, the six
  tokens of the edges a_1 > a_2 and b_1 > b_2, and itself.
Per intervention: the sd of b_s (and its ratio to the unchanged sd), the mean pair correlation (as
in 2), the correlation of b_s with the unchanged b_s, and the median r_3 per alpha. Their reading
(intervention_reading): b_s follows the donor if its correlation with the donor's b_s is >=
DONOR_LINE and higher than with the sample's own; an intervention shrinks the sd if its ratio is <=
SHRINKS, partly up to PARTLY_SHRINKS, else unchanged; the swap: the injection carries the bias; the
scale: the scale; the restriction: context leakage; if b_s doesn't follow the donor and no
intervention shrinks the sd to PARTLY_SHRINKS or below, the source remains unknown.

--lookup (README, "The offset at the lookup"): the same samples, condition U:
- lookup asymmetry: at alpha = LOOKUP_ALPHA, iteration 3, in the lookup layer (core LOOKUP_LAYER),
  per head, the edge a_1 > a_2's attention logit minus b_1 > b_2's (an edge's logit: the logsumexp
  of its three tokens' logits) and its attention share minus b's (an edge's share: its three
  tokens' probabilities summed); per head and summed over heads, the correlation with b_s;
- position swap: the two edges' three tokens exchanged in the prompt (content unchanged, each
  edge at the other's positions), the context recomputed, r_3 at all 16 alphas and b_s again; the
  correlation of the new b_s with the original. Recorded alongside: the largest change of any
  other edge's kept keys and values (0 when the iteration-1 mask isolates the edges).
The reading (lookup_reading): the largest |correlation| over the asymmetry measures (the logits
and the shares, summed and per head) >= LOOKUP_LINE: the offset is created at the lookup; the
position swap's correlation <= POSITION_LINE: position (RoPE) drives it, >= CONTENT_LINE: the
edges' content drives it, in between: mixed.

The reading (README, "The per-sample offset"), per run, computed when printing (so --report gives
it too): monotone if at least MONO_LINE of the samples are monotone with the MONO_TOL_LOOSE
tolerance; a stable offset if the mean pair correlation is >= STABLE_LINE; a group explains b_s if
its cross-validated R^2 is >= EXPLAINED, partly from PARTLY, not below. The five cases: not
monotone; monotone, not stable; monotone, stable, and the embeddings, the positions (both if both),
or neither (which also needs the trees' R^2 below EXPLAINED; else "explained nonlinearly"). The
cases read READING_GROUPS; the injection group (added later) is reported with its class, and is in
"all" and in the trees.

Writes the JSON (per run: the alphas, r_3 [N, 16], the features, the summaries) and prints the
tables; --report prints them again from the JSON.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

from . import alpha_sweep as asw
from .data import attention_mask, isolation
from .frozen import _qkv, query_block, rms
from .grid import frozen_handoff, load_run

ALPHAS = tuple(a for side, a in asw.settings() if side == "path")  # 16 alphas, increasing
CELL = ("control", 4, 3, 3)
MONO_TOL, MONO_TOL_LOOSE = 1e-6, 0.01
STABLE_RANGE = (0.2, 0.8)
CV_FOLDS = 5
TREE_ROUNDS, TREE_DEPTH, TREE_LR, TREE_MIN_LEAF = 100, 3, 0.1, 20
MONO_LINE = 0.9                  # monotone: at least this fraction of samples, with MONO_TOL_LOOSE
STABLE_LINE = 0.7                # a stable offset: the mean pair correlation at least this
EXPLAINED, PARTLY = 0.5, 0.2     # cross-validated R^2: explained >= 0.5, partly 0.2-0.5, not below
GROUPS = {
    "embedding": ("cos_a1_b1", "norm_a1", "norm_b1", "norm_a2", "norm_b2"),
    "position": ("edge_a", "edge_b", "distance", "abs_distance", "path_first"),
    "injection": ("scale", "e_norm", "cos_e_a1", "cos_e_b1"),
}
READING_GROUPS = ("embedding", "position")   # the five cases' groups
INTERVENTIONS = ("swap", "scale", "restrict")
DONOR_LINE = 0.5                 # follows the donor: corr with the donor's b_s >= this and > with its own
SHRINKS, PARTLY_SHRINKS = 0.5, 0.8   # the sd ratio: <= 0.5 shrinks, <= 0.8 partly, else unchanged
LOOKUP_LAYER = 1                 # core 1: the lookup layer
LOOKUP_ALPHA = 0.5
LOOKUP_LINE = 0.5                # |corr(asymmetry, b_s)| >= this: the offset is created at the lookup
POSITION_LINE, CONTENT_LINE = -0.5, 0.5   # the position swap's corr: <= -0.5 position, >= 0.5 content


@torch.no_grad()
def walk3(model, c: dict, front0: torch.Tensor, alpha: float, scale=None, e3=None, ctx3=None,
          probe: dict = None) -> torch.Tensor:
    """h_3 [B, W] of query 0 on the shared context c (alpha_sweep.context), as alpha_sweep.walk with the
    U handoff and the blend at iteration 3: iteration 2 handed the run's own soft handoff, iteration 3
    alpha E[a_1] + (1 - alpha) E[b_1]; each rescaled to scale ([B, 1, 1]; default c["scale"], the
    query's own). e3: the injected input at iteration 3 (default c["e"]); ctx3: the context mask at
    iteration 3 (default c["ctx"]). probe: a dict that receives "scores", the attention logits of the
    lookup layer (core LOOKUP_LAYER) at iteration 3 (attention_scores)."""
    fn = asw.handoff_fn(model, "U", front0, "path", alpha)
    sc = c["scale"] if scale is None else scale
    h = c["h1"]
    for k in (2, 3):
        e = e3 if k == 3 and e3 is not None else c["e"]
        ctx = ctx3 if k == 3 and ctx3 is not None else c["ctx"]
        v = fn(k, h)
        x = model.inject_input((v.float() * (sc / rms(v))).to(e.dtype), e)
        for blocks, kvs in ((model.core, c["kv_core"]), (model.coda, c["kv_coda"])):
            for li, (block, kv) in enumerate(zip(blocks, kvs)):
                if probe is not None and k == 3 and blocks is model.core and li == LOOKUP_LAYER:
                    probe["scores"] = attention_scores(block, x, c["cos"], c["sin"], kv, ctx)
                x = query_block(block, x, c["cos"], c["sin"], kv, ctx)
        h = model.final_norm(x)
    return h[:, 0]


def attention_scores(block, xq, cos_q, sin_q, kv, ctx_mask) -> torch.Tensor:
    """query_block's attention logits [B, H, Q, S + Q] (float32, SDPA's scale; -inf where masked)."""
    q, k, _ = _qkv(block, xq, cos_q, sin_q)
    keys = torch.cat([kv[0], k], dim=2)
    B, Q = xq.shape[:2]
    own = torch.eye(Q, dtype=torch.bool, device=xq.device).expand(B, 1, Q, Q)
    mask = torch.cat([ctx_mask, own], dim=-1)
    s = (q.float() @ keys.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return s.masked_fill(~mask, float("-inf"))


def edge_asymmetry(scores: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor) -> tuple:
    """scores [B, H, 1, S + 1] (one query), sa / sb [B, 3] the positions of the edges a_1 > a_2 and
    b_1 > b_2. Returns (dlogit [B, H]: a's edge logit, the logsumexp of its tokens' logits, minus
    b's; dshare [B, H]: a's attention share, its tokens' probabilities summed, minus b's)."""
    s = scores[:, :, 0].float()
    H = s.shape[1]
    ia, ib = sa[:, None].expand(-1, H, -1), sb[:, None].expand(-1, H, -1)
    la, lb = s.gather(2, ia), s.gather(2, ib)
    if not bool(torch.isfinite(la).all() and torch.isfinite(lb).all()):
        raise ValueError("a relevant edge masked from the query")
    p = s.softmax(-1)
    return la.logsumexp(-1) - lb.logsumexp(-1), p.gather(2, ia).sum(-1) - p.gather(2, ib).sum(-1)


def swap_edges(tok: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
    """tok [B, S] with the tokens at positions sa and sb [B, 3] exchanged (two edges' slots)."""
    rows = torch.arange(len(tok), device=tok.device)[:, None]
    out = tok.clone()
    out[rows, sa], out[rows, sb] = tok[rows, sb], tok[rows, sa]
    return out


def other_edges_kv_change(c: dict, c2: dict, tok: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor) -> float:
    """The largest |change| between contexts c and c2 of the kept keys and values (every core and
    coda layer) at the edge-list positions other than sa and sb."""
    S = tok.shape[1]
    pos = torch.arange(S, device=tok.device)[None]
    t0 = (tok == asw.TARGETS).int().argmax(1)[:, None]
    m = (pos >= 1) & (pos < t0)
    rows = torch.arange(len(tok), device=tok.device)[:, None]
    m[rows, sa] = False
    m[rows, sb] = False
    out = 0.0
    for kvs, kvs2 in ((c["kv_core"], c2["kv_core"]), (c["kv_coda"], c2["kv_coda"])):
        for kv, kv2 in zip(kvs, kvs2):
            for t, t2 in zip(kv, kv2):  # [B, H, S, D]
                d = (t.float() - t2.float()).abs().amax((1, 3))  # [B, S]
                out = max(out, float(d[m].max()) if bool(m.any()) else 0.0)
    return out


def restricted_mask(c: dict, tok: torch.Tensor, a1: torch.Tensor, b1: torch.Tensor) -> torch.Tensor:
    """c["ctx"]'s shape [B, 1, 1, S]: BOS and the edges leaving a_1 and b_1 only (the query's own
    column is query_block's, always kept)."""
    m = torch.zeros_like(c["ctx"])
    m[..., 0] = True
    rows = torch.arange(len(tok), device=tok.device)[:, None]
    for src in (a1, b1):
        m[rows, 0, 0, asw.edge_spans(tok, src)] = True
    return m & c["ctx"]


@torch.no_grad()
def r3_and_features(model, batch: dict, iso, device, bs: int = 256, interventions: bool = False,
                    lookup: bool = False) -> tuple:
    """(r [N, len(ALPHAS)], features {name: [N]}, extra) of one cell's samples (alpha_sweep.cell_set).
    extra (None without interventions and lookup): interventions: "r3": {intervention: [N,
    len(ALPHAS)]}, "donor": [N] (the swap's donor of each sample), "global_scale"; lookup: "lookup":
    {"dlogit", "dshare": [N, H] (edge_asymmetry at LOOKUP_ALPHA), "r3_posswap": [N, len(ALPHAS)],
    "other_edges_kv_change": float}."""
    if lookup and len(model.core) <= LOOKUP_LAYER:
        raise ValueError(f"the lookup layer is core {LOOKUP_LAYER}; the model has {len(model.core)} core layers")
    E = model.embed.weight.float()
    N = len(batch["tokens"])
    starts = list(range(0, N, bs))
    rs, feats = [], {k: [] for g in GROUPS.values() for k in g}
    conds = INTERVENTIONS if interventions else ()
    rx, donors, gscale = {k: [] for k in conds}, [], None
    lk, kv_change = {"dlogit": [], "dshare": [], "r3_posswap": []}, 0.0

    def inputs(i):
        tok, pos = batch["tokens"][i:i + bs].to(device), batch["pos"][i:i + bs].to(device)
        return tok, pos, asw.context(model, tok, pos, attention_mask(tok, iso))
    if interventions:
        if any(min(bs, N - i) < 2 for i in starts):
            raise ValueError("the swap needs at least 2 samples in every batch")
        gscale = float(sum(inputs(i)[2]["scale"].float().sum() for i in starts) / N)
    for i in starts:
        tok, pos, c = inputs(i)
        front0 = batch["frontier"][i:i + bs, 0].to(device)
        a1, b1, a2, b2 = front0[:, 1, 0], front0[:, 1, 1], front0[:, 2, 0], front0[:, 2, 1]
        if bool((b2 < 0).any()):
            raise ValueError("a sample whose dead end is shorter than 2 (no b_2)")

        def r3(cc=c, **kw):
            out = []
            for alpha in ALPHAS:
                lg = model.head(walk3(model, cc, front0, alpha, **kw)).float()
                out.append(torch.sigmoid(lg.gather(1, a2[:, None])[:, 0] - lg.gather(1, b2[:, None])[:, 0]))
            return torch.stack(out, 1).cpu()
        rs.append(r3())
        if interventions:
            perm = torch.roll(torch.arange(len(tok), device=tok.device), 1)
            donors.append((i + perm).cpu())
            kws = {"swap": {"e3": c["e"][perm]}, "scale": {"scale": torch.full_like(c["scale"], gscale)},
                   "restrict": {"ctx3": restricted_mask(c, tok, a1, b1)}}
            for k in conds:
                rx[k].append(r3(**kws[k]))
        if lookup:
            sa, sb = asw.edge_spans(tok, a1), asw.edge_spans(tok, b1)
            probe = {}
            walk3(model, c, front0, LOOKUP_ALPHA, probe=probe)
            dl, ds = edge_asymmetry(probe["scores"], sa, sb)
            lk["dlogit"].append(dl.cpu())
            lk["dshare"].append(ds.cpu())
            tok2 = swap_edges(tok, sa, sb)
            c2 = asw.context(model, tok2, pos, attention_mask(tok2, iso))
            lk["r3_posswap"].append(r3(c2))
            kv_change = max(kv_change, other_edges_kv_change(c, c2, tok, sa, sb))
        ea, eb = asw.edge_spans(tok, a1)[:, 0], asw.edge_spans(tok, b1)[:, 0]
        ia, ib = (ea - 1).div(3, rounding_mode="floor"), (eb - 1).div(3, rounding_mode="floor")
        f = {"cos_a1_b1": torch.cosine_similarity(E[a1], E[b1], dim=-1), "norm_a1": E[a1].norm(dim=-1),
             "norm_b1": E[b1].norm(dim=-1), "norm_a2": E[a2].norm(dim=-1), "norm_b2": E[b2].norm(dim=-1),
             "edge_a": ia.float(), "edge_b": ib.float(), "distance": (ia - ib).float(),
             "abs_distance": (ia - ib).abs().float(), "path_first": (ia < ib).float()}
        eq = c["e"][:, 0].float()
        f.update(scale=c["scale"].flatten().float(), e_norm=eq.norm(dim=-1),
                 cos_e_a1=torch.cosine_similarity(eq, E[a1], dim=-1), cos_e_b1=torch.cosine_similarity(eq, E[b1], dim=-1))
        for k, v in f.items():
            feats[k].append(v.cpu())
    extra = {}
    if interventions:
        extra.update({"r3": {k: torch.cat(v).numpy().astype(float) for k, v in rx.items()},
                      "donor": torch.cat(donors).numpy(), "global_scale": gscale})
    if lookup:
        extra["lookup"] = {k: torch.cat(v).numpy().astype(float) for k, v in lk.items()}
        extra["lookup"]["other_edges_kv_change"] = kv_change
    extra = extra or None
    return (torch.cat(rs).numpy().astype(float), {k: torch.cat(v).numpy().astype(float) for k, v in feats.items()},
            extra)


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks along the last axis, ties averaged (1-based)."""
    out = np.empty_like(x, dtype=float)
    for idx in np.ndindex(x.shape[:-1]):
        v = x[idx]
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        for u in np.unique(v):
            m = v == u
            if m.sum() > 1:
                r[m] = r[m].mean()
        out[idx] = r
    return out


def spearman(r: np.ndarray, alphas=ALPHAS) -> np.ndarray:
    """[N]: per sample, the Spearman correlation of r [N, A] with the alphas; NaN where r is constant."""
    rr = ranks(r)
    ra = ranks(np.asarray(alphas, dtype=float)[None])[0]
    rr = rr - rr.mean(1, keepdims=True)
    ra = ra - ra.mean()
    den = np.sqrt((rr ** 2).sum(1) * (ra ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rr * ra).sum(1) / np.where(den > 0, den, 1), np.nan)


def monotone(r: np.ndarray, tol: float) -> np.ndarray:
    """[N]: r [N, A] never decreases with alpha by more than tol."""
    return (np.diff(r, axis=1) >= -tol).all(1)


def corr(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def r2(X: np.ndarray, y: np.ndarray) -> float:
    """In-sample R^2 of the least-squares fit of y on X [N, F] with an intercept."""
    A = np.column_stack([np.ones(len(y)), X])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - A @ coef) ** 2).sum() / ss) if ss > 0 else float("nan")


def r2_cv(X: np.ndarray, y: np.ndarray, folds: int = CV_FOLDS) -> float:
    """Cross-validated R^2: folds by sample index (i mod folds); fit on the rest, predict the fold;
    1 - the pooled squared error over the squared deviation from the training folds' means."""
    idx = np.arange(len(y)) % folds
    err = dev = 0.0
    for k in range(folds):
        tr, te = idx != k, idx == k
        A = np.column_stack([np.ones(tr.sum()), X[tr]])
        coef = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        pred = np.column_stack([np.ones(te.sum()), X[te]]) @ coef
        err += ((y[te] - pred) ** 2).sum()
        dev += ((y[te] - y[tr].mean()) ** 2).sum()
    return float(1 - err / dev) if dev > 0 else float("nan")


def fit_tree(X: np.ndarray, y: np.ndarray, depth: int, min_leaf: int):
    """A least-squares regression tree: ("leaf", value) or ("split", feature, threshold, left, right)
    (left: x[feature] <= threshold); every leaf holds at least min_leaf samples."""
    def build(idx, d):
        ys = y[idx]
        n, tot = len(idx), ys.sum()
        if d == 0 or n < 2 * min_leaf:
            return ("leaf", float(ys.mean()))
        best, split = 1e-12, None
        k = np.arange(1, n)
        for j in range(X.shape[1]):
            order = np.argsort(X[idx, j], kind="stable")
            xs, cs = X[idx, j][order], np.cumsum(ys[order])[:-1]
            ok = (xs[1:] > xs[:-1]) & (k >= min_leaf) & (n - k >= min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, cs ** 2 / k + (tot - cs) ** 2 / (n - k) - tot ** 2 / n, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best:
                best, split = gain[i], (j, (xs[i] + xs[i + 1]) / 2)
        if split is None:
            return ("leaf", float(ys.mean()))
        j, t = split
        m = X[idx, j] <= t
        return ("split", j, float(t), build(idx[m], d - 1), build(idx[~m], d - 1))
    return build(np.arange(len(y)), depth)


def predict_tree(tree, X: np.ndarray) -> np.ndarray:
    if tree[0] == "leaf":
        return np.full(len(X), tree[1])
    _, j, t, left, right = tree
    out = np.empty(len(X))
    m = X[:, j] <= t
    out[m], out[~m] = predict_tree(left, X[m]), predict_tree(right, X[~m])
    return out


def fit_boosted(X: np.ndarray, y: np.ndarray, rounds: int = TREE_ROUNDS, depth: int = TREE_DEPTH,
                lr: float = TREE_LR, min_leaf: int = TREE_MIN_LEAF):
    """Gradient boosting of regression trees on the squared error: (the mean, [trees])."""
    base, trees = float(y.mean()), []
    pred = np.full(len(y), base)
    for _ in range(rounds):
        t = fit_tree(X, y - pred, depth, min_leaf)
        trees.append(t)
        pred = pred + lr * predict_tree(t, X)
    return base, trees


def predict_boosted(model, X: np.ndarray, lr: float = TREE_LR) -> np.ndarray:
    base, trees = model
    return base + lr * sum((predict_tree(t, X) for t in trees), np.zeros(len(X)))


def r2_cv_trees(X: np.ndarray, y: np.ndarray, folds: int = CV_FOLDS, **kw) -> float:
    """r2_cv's folds and score, with the boosted trees in place of the linear fit."""
    idx = np.arange(len(y)) % folds
    err = dev = 0.0
    for k in range(folds):
        tr, te = idx != k, idx == k
        pred = predict_boosted(fit_boosted(X[tr], y[tr], **kw), X[te], kw.get("lr", TREE_LR))
        err += ((y[te] - pred) ** 2).sum()
        dev += ((y[te] - y[tr].mean()) ** 2).sum()
    return float(1 - err / dev) if dev > 0 else float("nan")


def pair_corr(r: np.ndarray) -> tuple:
    """(mean, min) over pairs of distinct alphas in STABLE_RANGE of the correlation across samples of
    the residuals r_3(alpha) - alpha."""
    lo, hi = STABLE_RANGE
    sel = [i for i, a in enumerate(ALPHAS) if lo - 1e-9 <= a <= hi + 1e-9]
    e = r[:, sel] - np.asarray(ALPHAS)[sel][None]
    off = np.corrcoef(e.T)[~np.eye(len(sel), dtype=bool)]
    return float(off.mean()), float(off.min())


def intervention_summary(r: np.ndarray, extra: dict) -> dict:
    """Per intervention: the sd of b_s and its ratio to the unchanged one, the mean pair correlation,
    the correlation of b_s with the unchanged b_s (and, swap, with the donor's), the median r_3 per
    alpha."""
    i5 = ALPHAS.index(0.5)
    b0 = r[:, i5] - 0.5
    out = {"global_scale": extra["global_scale"],
           "unchanged": {"b_sd": float(b0.std()), "pair_corr": pair_corr(r)[0],
                         "median_r": [float(v) for v in np.median(r, 0)]}}
    for k, x in extra["r3"].items():
        b = x[:, i5] - 0.5
        out[k] = {"b_sd": float(b.std()), "sd_ratio": float(b.std() / b0.std()) if b0.std() > 0 else float("nan"),
                  "pair_corr": pair_corr(x)[0], "corr_own": corr(b, b0),
                  "median_r": [float(v) for v in np.median(x, 0)]}
        if k == "swap":
            out[k]["corr_donor"] = corr(b, b0[extra["donor"]])
    return out


def lookup_summary(r: np.ndarray, lk: dict) -> dict:
    """The lookup asymmetry's correlations with b_s (per head and summed; logits and shares), its
    distribution, and the position swap's b_s against the original (as an intervention's)."""
    i5 = ALPHAS.index(0.5)
    b0 = r[:, i5] - 0.5
    out = {"layer": f"core {LOOKUP_LAYER}", "alpha": LOOKUP_ALPHA, "corr": {}, "dist": {},
           "other_edges_kv_change": lk["other_edges_kv_change"]}
    for k in ("dlogit", "dshare"):
        x = lk[k]
        out["corr"][k] = {"sum": corr(x.sum(1), b0), "heads": [corr(x[:, h], b0) for h in range(x.shape[1])]}
        out["dist"][k] = {"mean": float(x.sum(1).mean()), "sd": float(x.sum(1).std()),
                          "q": [float(v) for v in np.quantile(x.sum(1), asw.QUANTILES)]}
    x = lk["r3_posswap"]
    b = x[:, i5] - 0.5
    out["posswap"] = {"b_sd": float(b.std()), "sd_ratio": float(b.std() / b0.std()) if b0.std() > 0 else float("nan"),
                      "pair_corr": pair_corr(x)[0], "corr_own": corr(b, b0), "median_r": [float(v) for v in np.median(x, 0)]}
    out["unchanged"] = {"b_sd": float(b0.std()), "median_r": [float(v) for v in np.median(r, 0)]}
    return out


def lookup_reading(lk: dict) -> dict:
    """The reading of one run's lookup summary (module docstring)."""
    measures = []
    for k in ("dlogit", "dshare"):
        measures.append((f"{k} summed", lk["corr"][k]["sum"]))
        measures += [(f"{k} head {h}", v) for h, v in enumerate(lk["corr"][k]["heads"])]
    measures = [(n, v) for n, v in measures if not np.isnan(v)]
    best = max(measures, key=lambda m: abs(m[1])) if measures else ("-", float("nan"))
    at = bool(abs(best[1]) >= LOOKUP_LINE)
    sw = lk["posswap"]["corr_own"]
    swap = "position" if sw <= POSITION_LINE else ("content" if sw >= CONTENT_LINE else "mixed")
    found = ["the offset is created at the lookup" if at else
             f"the lookup asymmetry doesn't reach {LOOKUP_LINE:g}: not attributed to the lookup",
             {"position": "position (RoPE) drives it", "content": "the edges' content drives it",
              "mixed": "position and content mixed"}[swap]]
    return {"best": list(best), "at_lookup": at, "swap": swap, "reading": found}


def sd_class(ratio: float) -> str:
    if ratio is None or np.isnan(ratio):
        return "unchanged"
    return "shrinks" if ratio <= SHRINKS else ("partly" if ratio <= PARTLY_SHRINKS else "unchanged")


def intervention_reading(iv: dict) -> dict:
    """The interventions' reading for one run (module docstring)."""
    sw = iv["swap"]
    donor = sw["corr_donor"] >= DONOR_LINE and sw["corr_donor"] > sw["corr_own"]
    cls = {k: sd_class(iv[k]["sd_ratio"]) for k in INTERVENTIONS}
    found = []
    if donor:
        found.append("b_s follows the donor: the injection carries the bias")
    for k, what in (("scale", "the scale"), ("restrict", "context leakage")):
        if cls[k] != "unchanged":
            found.append(f"the sd {'shrinks' if cls[k] == 'shrinks' else 'partly shrinks'} under the "
                         f"{'fixed scale' if k == 'scale' else 'restricted context'}: {what}")
    if not donor and all(c == "unchanged" for c in cls.values()):
        found.append("none: the source remains unknown")
    elif not found:  # only the swap's sd shrinks
        found.append("only the swap shrinks the sd (without following the donor): not in the reading")
    return {"follows_donor": donor, "sd": cls, "reading": found}


def summarize(r: np.ndarray, feats: dict) -> dict:
    al = np.asarray(ALPHAS)
    rho = spearman(r)
    ok = rho[~np.isnan(rho)]
    mono = {"spearman": {"n": int(len(ok)), "constant": int(np.isnan(rho).sum()), "mean": float(ok.mean()),
                         "q": [float(v) for v in np.quantile(ok, asw.QUANTILES)],
                         "ge_0.9": float((ok >= 0.9).mean()), "ge_0.5": float((ok >= 0.5).mean()),
                         "le_0": float((ok <= 0).mean())},
            "monotone": float(monotone(r, MONO_TOL).mean()),
            "monotone_loose": float(monotone(r, MONO_TOL_LOOSE).mean())}
    b = r[:, ALPHAS.index(0.5)] - 0.5
    e = r - al[None]
    lo, hi = STABLE_RANGE
    sel = [i for i, a in enumerate(ALPHAS) if lo - 1e-9 <= a <= hi + 1e-9]
    cm = np.corrcoef(e[:, sel].T)
    off = cm[~np.eye(len(sel), dtype=bool)]
    es = e[:, sel]
    between, total = es.mean(1).var(), es.var()
    stab = {"b": {"mean": float(b.mean()), "sd": float(b.std()), "q": [float(v) for v in np.quantile(b, asw.QUANTILES)]},
            "corr_with_b": {f"{a:g}": corr(e[:, i], b) for i, a in enumerate(ALPHAS)},
            "range": list(STABLE_RANGE), "mean_pair_corr": float(off.mean()), "min_pair_corr": float(off.min()),
            "between_share": float(between / total) if total > 0 else float("nan"),
            "within_sd": float(es.std(1).mean())}
    names = [k for g in GROUPS.values() for k in g]
    X = np.column_stack([feats[k] for k in names])
    expl = {"features": {}, "groups": {}}
    for i, k in enumerate(names):
        expl["features"][k] = {"r2": r2(X[:, [i]], b), "r2_cv": r2_cv(X[:, [i]], b), "corr": corr(X[:, i], b)}
    for g, ks in list(GROUPS.items()) + [("all", tuple(names))]:
        cols = [names.index(k) for k in ks]
        expl["groups"][g] = {"r2": r2(X[:, cols], b), "r2_cv": r2_cv(X[:, cols], b)}
    expl["trees_all"] = {"r2_cv": r2_cv_trees(X, b), "rounds": TREE_ROUNDS, "depth": TREE_DEPTH, "lr": TREE_LR,
                         "min_leaf": TREE_MIN_LEAF}
    return {"monotonicity": mono, "offset": stab, "explained": expl}


def explained_class(x: float) -> str:
    if x is None or np.isnan(x):
        return "not explained"
    return "explained" if x >= EXPLAINED else ("partly explained" if x >= PARTLY else "not explained")


def reading(sm: dict) -> dict:
    """The reading of one run's summary (module docstring)."""
    mono = sm["monotonicity"]["monotone_loose"] >= MONO_LINE
    stable = sm["offset"]["mean_pair_corr"] >= STABLE_LINE
    g = sm["explained"]["groups"]
    cls = {k: explained_class(g[k]["r2_cv"]) for k in GROUPS if k in g}
    trees = sm["explained"].get("trees_all", {}).get("r2_cv")
    cls["trees_all"] = explained_class(trees)
    if not mono:
        case = "not monotone: alpha isn't carried per sample"
    elif not stable:
        case = "monotone, not stable: the order is carried, noisily (precision)"
    else:
        by = [k for k in READING_GROUPS if cls.get(k) == "explained"]
        names = {"embedding": "embeddings: identity and confidence interfere (a separate confidence channel is "
                              "the targeted fix)",
                 "position": "positions: a context artifact"}
        if by:
            case = "monotone, stable, " + "; and ".join(names[k] for k in by)
        elif cls["trees_all"] == "explained":
            case = ("monotone, stable, neither group linearly, but explained nonlinearly by the features together "
                    "(not attributed to a group)")
        else:
            case = "monotone, stable, neither: a stable bias from elsewhere, source unknown"
    return {"monotone": mono, "stable": stable, "classes": cls, "case": case}


def offset_run(run_dir: str, device, cell=CELL, samples: int = 2000, ckpt: str = "latest", bs: int = 256,
               interventions: bool = False, lookup: bool = False) -> dict:
    model, t, data, ck = load_run(run_dir, ckpt, device)
    if frozen_handoff(t) != "soft" or t.get("walk_target") != "frontier" or t.get("branching") != 2 \
            or t.get("fork_tree"):
        raise ValueError(f"{run_dir}: offset_diag reads single-fork S-TF runs (frozen context, soft handoff, "
                         "frontier teacher, branching 2, no fork trees)")
    name, d, lo, hi = cell
    if lo < 2:
        raise ValueError("the cell's dead ends must be at least 2 long (b_2)")
    model.eval()
    batch = asw.cell_set(data, d, lo, hi, samples)
    r, feats, extra = r3_and_features(model, batch, isolation(t), device, bs, interventions, lookup)
    print(f"{run_dir} ({ckpt}): done", flush=True)
    out = {"run": run_dir, "step": ck.get("step"), "checkpoint": ckpt, "graded_alpha": t.get("graded_alpha", ""),
           "cell": list(cell), "samples": samples, "alphas": list(ALPHAS), "summary": summarize(r, feats),
           "r3": np.round(r, 6).tolist(), "features": {k: np.round(v, 6).tolist() for k, v in feats.items()}}
    if interventions:
        out["interventions"] = intervention_summary(r, extra)
        out["r3_interventions"] = {k: np.round(v, 6).tolist() for k, v in extra["r3"].items()}
        out["donor"] = extra["donor"].tolist()
    if lookup:
        out["lookup"] = lookup_summary(r, extra["lookup"])
        out["lookup_samples"] = {k: np.round(extra["lookup"][k], 6).tolist() for k in ("dlogit", "dshare", "r3_posswap")}
    return out


def _f(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def print_runs(runs: list) -> None:
    names = [os.path.basename(r["run"].rstrip("/")) for r in runs]
    q = asw.QUANTILES
    i10, i50, i90 = (q.index(v) for v in (0.1, 0.5, 0.9))
    c = runs[0]["cell"]
    print(f"\n## offset_diag: cell {c[0]} (d = {c[1]}, ell {c[2]}-{c[3]}), {runs[0]['samples']} samples; condition U, "
          f"alpha on the path side, {len(runs[0]['alphas'])} alphas\n")
    print("(1) monotonicity: per sample, the Spearman correlation of r_3 with alpha; the fraction monotone "
          f"(never decreasing by more than {MONO_TOL:g} / {MONO_TOL_LOOSE:g})\n")
    print("| run | step | Spearman median [q10, q90], mean | >= 0.9 | >= 0.5 | <= 0 | constant | monotone | monotone (loose) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n, r in zip(names, runs):
        m = r["summary"]["monotonicity"]
        s = m["spearman"]
        print(f"| {n} | {r['step']} | {_f(s['q'][i50])} [{_f(s['q'][i10])}, {_f(s['q'][i90])}], {_f(s['mean'])} | "
              f"{_f(s['ge_0.9'])} | {_f(s['ge_0.5'])} | {_f(s['le_0'])} | {s['constant']} | {_f(m['monotone'])} | "
              f"{_f(m['monotone_loose'])} |")
    lo, hi = STABLE_RANGE
    print(f"\n(2) offset stability: b_s = r_3(0.5) - 0.5; residuals e(alpha) = r_3(alpha) - alpha. Across samples: the "
          f"mean (min) correlation of e between two alphas in [{lo:g}, {hi:g}]; the share of e's variance there "
          "between samples; the mean within-sample sd of e\n")
    print("| run | b_s median [q10, q90], sd | pair correlation mean (min) | between share | within sd |")
    print("|---|---|---|---|---|")
    for n, r in zip(names, runs):
        o = r["summary"]["offset"]
        print(f"| {n} | {_f(o['b']['q'][i50])} [{_f(o['b']['q'][i10])}, {_f(o['b']['q'][i90])}], {_f(o['b']['sd'])} | "
              f"{_f(o['mean_pair_corr'])} ({_f(o['min_pair_corr'])}) | {_f(o['between_share'])} | {_f(o['within_sd'])} |")
    al = runs[0]["alphas"]
    print("\nthe correlation of e(alpha) with b_s, per alpha:\n")
    print("| run | " + " | ".join(f"{a:g}" for a in al) + " |")
    print("|---|" + "---|" * len(al))
    for n, r in zip(names, runs):
        cw = r["summary"]["offset"]["corr_with_b"]
        print(f"| {n} | " + " | ".join(_f(cw[f'{a:g}']) for a in al) + " |")
    print(f"\n(3) what explains b_s: R^2 of a linear fit, in sample / {CV_FOLDS}-fold cross-validated (per feature: "
          "and the correlation)\n")
    feats = list(runs[0]["summary"]["explained"]["features"])
    groups = list(runs[0]["summary"]["explained"]["groups"])
    print("| feature | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for k in feats:
        print(f"| {k} | " + " | ".join(
            f"{_f(x['r2'], 3)} / {_f(x['r2_cv'], 3)} ({_f(x['corr'])})"
            for x in (r["summary"]["explained"]["features"][k] for r in runs)) + " |")
    for g in groups:
        print(f"| **{g}** | " + " | ".join(
            f"**{_f(x['r2'], 3)} / {_f(x['r2_cv'], 3)}**" for x in (r["summary"]["explained"]["groups"][g] for r in runs))
              + " |")
    print(f"| **all, boosted trees** (cross-validated) | " + " | ".join(
        f"**{_f(r['summary']['explained'].get('trees_all', {}).get('r2_cv'), 3)}**" for r in runs) + " |")
    print(f"\n(4) the reading: monotone if >= {MONO_LINE:g} of the samples are monotone (tolerance "
          f"{MONO_TOL_LOOSE:g}); a stable offset if the mean pair correlation is >= {STABLE_LINE:g}; cross-validated "
          f"R^2 >= {EXPLAINED:g} explained, {PARTLY:g}-{EXPLAINED:g} partly, below not\n")
    for n, r in zip(names, runs):
        v = reading(r["summary"])
        sm = r["summary"]
        print(f"- {n}: monotone {_f(sm['monotonicity']['monotone_loose'])} -> {'yes' if v['monotone'] else 'no'}; "
              f"pair correlation {_f(sm['offset']['mean_pair_corr'])} -> {'stable' if v['stable'] else 'not stable'}; "
              + ", ".join(f"{k} {c}" for k, c in v["classes"].items())
              + f" -> **{v['case']}**")
    if all("interventions" in r for r in runs):
        print_interventions(names, runs)
    if all("lookup" in r for r in runs):
        print_lookup(names, runs)


def print_interventions(names: list, runs: list) -> None:
    show = [a for a in (0.3, 0.5, 0.7)]
    print("\n(5) interventions (condition U, the same samples): b_s's sd (ratio to unchanged), the mean pair "
          "correlation, the correlation of b_s with the unchanged b_s (swap: and with the donor's), the median r_3 at "
          + " / ".join(f"{a:g}" for a in show) + "\n")
    print("| run | intervention | b_s sd (ratio) | pair correlation | corr with own b_s | corr with donor's b_s | "
          "median r_3 |")
    print("|---|---|---|---|---|---|---|")
    for n, r in zip(names, runs):
        iv = r["interventions"]
        for k in ("unchanged",) + INTERVENTIONS:
            x = iv[k]
            ratio = "" if k == "unchanged" else f" ({_f(x['sd_ratio'])})"
            med = " / ".join(_f(x["median_r"][ALPHAS.index(a)]) for a in show)
            label = k if k != "scale" else f"scale (global {iv['global_scale']:.3g})"
            print(f"| {n} | {label} | {_f(x['b_sd'], 3)}{ratio} | {_f(x['pair_corr'])} | "
                  f"{'-' if k == 'unchanged' else _f(x['corr_own'])} | {_f(x['corr_donor']) if 'corr_donor' in x else '-'} | "
                  f"{med} |")
    print(f"\nthe reading: follows the donor if the correlation with the donor's b_s is >= {DONOR_LINE:g} and higher "
          f"than with its own; the sd ratio <= {SHRINKS:g} shrinks, <= {PARTLY_SHRINKS:g} partly, else unchanged\n")
    for n, r in zip(names, runs):
        v = intervention_reading(r["interventions"])
        print(f"- {n}: donor {'yes' if v['follows_donor'] else 'no'}; sd " + ", ".join(f"{k} {c}" for k, c in v["sd"].items())
              + " -> **" + "; ".join(v["reading"]) + "**")


def print_lookup(names: list, runs: list) -> None:
    q = asw.QUANTILES
    i10, i50, i90 = (q.index(v) for v in (0.1, 0.5, 0.9))
    show = (0.3, 0.5, 0.7)
    lk0 = runs[0]["lookup"]
    print(f"\n(6) the offset at the lookup ({lk0['layer']}, iteration 3, alpha = {lk0['alpha']:g}): the path edge's "
          "logit (logsumexp of its tokens' logits) and attention share minus the dead end's; the correlation with b_s, "
          "summed over heads and per head; the summed asymmetry's median [q10, q90]\n")
    print("| run | measure | corr summed | corr per head | summed: median [q10, q90] |")
    print("|---|---|---|---|---|")
    for n, r in zip(names, runs):
        lk = r["lookup"]
        for k, label in (("dlogit", "logit"), ("dshare", "share")):
            dq = lk["dist"][k]["q"]
            print(f"| {n} | {label} | {_f(lk['corr'][k]['sum'])} | "
                  + " / ".join(_f(v) for v in lk["corr"][k]["heads"])
                  + f" | {_f(dq[i50], 3)} [{_f(dq[i10], 3)}, {_f(dq[i90], 3)}] |")
    print("\nthe position swap (the two edges' tokens exchanged, content unchanged): b_s's sd (ratio to unchanged), "
          "its correlation with the original b_s, the median r_3 at " + " / ".join(f"{a:g}" for a in show)
          + " (unchanged -> swapped); the largest change of any other edge's kept keys and values\n")
    print("| run | b_s sd (ratio) | corr with original b_s | median r_3 | other edges' K/V change |")
    print("|---|---|---|---|---|")
    for n, r in zip(names, runs):
        lk = r["lookup"]
        ps, un = lk["posswap"], lk["unchanged"]
        med = lambda x: " / ".join(_f(x["median_r"][ALPHAS.index(a)]) for a in show)
        print(f"| {n} | {_f(ps['b_sd'], 3)} ({_f(ps['sd_ratio'])}) | {_f(ps['corr_own'])} | {med(un)} -> {med(ps)} | "
              f"{lk['other_edges_kv_change']:.2g} |")
    print(f"\nthe reading: the largest |correlation| of the asymmetry with b_s >= {LOOKUP_LINE:g}: created at the "
          f"lookup; the position swap's correlation <= {POSITION_LINE:g}: position (RoPE), >= {CONTENT_LINE:g}: the "
          "edges' content, in between: mixed\n")
    for n, r in zip(names, runs):
        v = lookup_reading(r["lookup"])
        print(f"- {n}: largest |corr| {v['best'][0]} {_f(v['best'][1])}; position swap "
              f"{_f(r['lookup']['posswap']['corr_own'])} -> **" + "; ".join(v["reading"]) + "**")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.offset_diag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default="latest")
    p.add_argument("--cell", nargs=4, metavar=("NAME", "D", "ELL_MIN", "ELL_MAX"), default=None,
                   help="default: " + " ".join(map(str, CELL)))
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--interventions", action="store_true", help="also the swap, scale and restrict interventions")
    p.add_argument("--lookup", action="store_true", help="also the lookup asymmetry and the position swap")
    p.add_argument("--report", action="store_true", help="print the tables of an existing JSON (--out) only")
    a = p.parse_args(argv)
    if a.report:
        print_runs(json.load(open(a.out))["runs"])
        return 0
    cell = (a.cell[0], int(a.cell[1]), int(a.cell[2]), int(a.cell[3])) if a.cell else CELL
    for rd in a.runs:
        if not os.path.exists(os.path.join(rd, f"ckpt_{a.ckpt}.pt")):
            p.error(f"{rd}: no ckpt_{a.ckpt}.pt")
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    res = {"complete": False, "cell": list(cell), "checkpoint": a.ckpt, "runs": []}

    def save():
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, a.out)
    for rd in a.runs:
        res["runs"].append(offset_run(rd, device, cell, a.samples, a.ckpt, a.bs, a.interventions, a.lookup))
        save()
    res["complete"] = True
    save()
    print_runs(res["runs"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
