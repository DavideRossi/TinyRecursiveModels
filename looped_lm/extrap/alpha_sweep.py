"""No-training sweep of the blend handed over at the hop after the fork (README.md, "The blend at the
fork: a no-training sweep").

    python -m looped_lm.extrap.alpha_sweep --runs RUN_DIR [RUN_DIR ...] --out PATH [--samples 2000]
        [--cell NAME D ELL_MIN ELL_MAX ...] [--ckpt latest [stepS ...]] [--conditions U R B] [--bs 256]
        [--device cuda] [--report]

On single-fork S-TF runs (frozen context, soft handoff, frontier teacher; branching 2, no fork
trees): query 0 of held-out samples (split eval, EVAL_SEED, stream = d: the held-out set's samples,
read further) whose dead end's length ell is in [ELL_MIN, ELL_MAX]. Cells (CELLS, the default): main
d = 8, ell 6-7 (both branches continue through k = 3 ... 7); control d = 4, ell = 3 (in
distribution, k = 3 ... 4).

Indices (frozen.py): iteration k reads out F_{k-1} and is handed a vector built from h_{k-1}, whose
true frontier is F_{k-2}. At iteration 3 (the hop after the fork at x) the handoff is
alpha E[a_1] + (1 - alpha) E[b_1] (side path) or alpha E[b_1] + (1 - alpha) E[a_1] (side dead),
rescaled as in training (to the RMS of s_1). Alphas: ALPHAS on both sides, and 0.22, 0.49, 0.51 on
the path side (PAIRS). Every other iteration is handed, per condition:
- U (unrestricted soft): softmax(head(h_{k-1}) over the node tokens) @ the node embeddings (the
  run's own handoff);
- R (restricted soft): F_{k-2}'s nodes only, weighted by their probabilities in that softmax,
  renormalized (one node: that node);
- B (balanced): the even mix of F_{k-2} (the training teacher).
R and B read the truth: diagnostic interventions only. n = d + 1 iterations; iteration 1 is the
full forward, shared by every setting of a batch. Float32 throughout.

Per sample and hop k = 3 ... d + 1, of type two (F_{k-1} = {a_{k-1}, b_{k-1}}), bot (b_{k-2} was
the dead end's last node: its successor is ⊥) or one (F_{k-1} = {a_{k-1}}):
- r_k = p(a_{k-1}) / (p(a_{k-1}) + p(succ_b)), succ_b = b_{k-1} (two) or ⊥ (bot): a ratio, the same
  under any softmax that holds both;
- the mass outside F_{k-1} (softmax over the node tokens, as U hands over);
- path kept: p(a_{k-1}) >= TAU (softmax over the node tokens);
- the lookup, in each core and coda layer at iteration k, on the two edges leaving F_{k-2}
  (a_{k-2} > a_{k-1} and b_{k-2} > succ_b, three tokens each): the attention weight (summed over
  the edge's tokens, mean over heads); attention x value norm (sum over heads and tokens of
  p ||W_O^h v||); the direct logit contribution to the edge's own successor through the tied head,
  c . (g * E[succ]) / rms(y): c the sum over heads and tokens of p W_O^h v, g the final norm's gain,
  y the residual stream at the final norm (the later layers' effect on c left out).
Per setting: accuracy at n = d + 1 (the argmax over the vocabulary is the target), path kept at
every hop 3 ... d + 1, and the accuracy of those.

Reported as per-sample distributions (QUANTILES and the mean; histograms in BINS over [0, 1] of r,
the shares and the mass outside), per cell, condition, setting, hop and hop type; the lookup in full
for the PRIMARY layer, as n / mean / median for the others. The one-step map: at k = 3 (the same in
every condition), the alpha node's share of r and of the lookup (attention, attention x value norm)
against alpha, with f(a) = a and g(a) = a^2 / (a^2 + (1 - a)^2) for reference. Perturbations: per
sample D_k = (r_k(high) - r_k(low)) / (high - low) for the PAIRS (path side), per condition and
hop; D_3 at 0.49/0.51 is the map's slope at 0.5 (local only). Saturation-aware: per hop the fraction of
samples still uncommitted (r in COMMIT), and uncommitted at every hop K0 ... k (among the samples
whose hops K0 ... k all have two nodes); per pair and hop the fraction of pairs on opposite branches
(one r below COMMIT[0], the other above COMMIT[1]). The reading's verdicts (README; computed
when printing, so --report gives them too): U and R against B's accuracy at the same alpha
(ACC_SUCCEEDS, ACC_FAILS), per setting, at alpha = 0.5 and over SUMMARY_RANGE; the medians of D_k
at the two-node hops through DYN_K against [D_LO, D_HI]; B's absolute line, per run: its accuracy at
alpha = 0.5 >= B_LINE in every cell, else the reading is "all three fail", whatever U and R show.

--conditions: a subset of U, R, B (default all three); without B the verdicts against B and B's line
are left out. --ckpt: one or more checkpoints of every run (ckpt_<name>.pt: latest, stepS, ...), each
swept in full. Graded runs (README "Graded handoff training"): the prediction's checks per run and
checkpoint, condition U, path side, in every cell: (a) the median of r_K0 within GRADED_MED of alpha at
every alpha in GRADED_RANGE; (b) its q10 and q90 within GRADED_SPREAD of alpha at GRADED_SPREAD_AT;
(c) at least GRADED_UNC of the samples uncommitted at every two-node hop from K0 through the last hop
k <= DYN_K at which every sample's frontier has two nodes (uncommitted_through), at GRADED_UNC_AT.
Preservation: all three in the control cell (GRADED_PRIMARY) in every run; the main cell's are the
secondary reading (extrapolation in duration). With several checkpoints, the trend table per run.

Writes the JSON (rewritten after each run and checkpoint; "complete": false until the last) and
prints the tables; --report prints them again from the JSON.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from ..dataset_generation.generate import make_sample
from ..dataset_generation.vocab import DEAD_END, TARGETS
from .data import EVAL_SEED, attention_mask, encode, isolation
from .frozen import context_mask, full_block, node_ids, query_block, query_positions, rms
from .grid import frozen_handoff, load_run

ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
PAIRS = ((0.49, 0.51), (0.2, 0.22))
CONDITIONS = ("U", "R", "B")
CELLS = (("main", 8, 6, 7), ("control", 4, 3, 3))
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
BINS = 20
TAU = 0.1
K0 = 3                       # the hop after the fork at x: handed the blend of a_1 and b_1
TYPES = ("two", "bot", "one")
PRIMARY = "core 1"           # the layer that does the lookup (README, "Diagnostic on the S-TF checkpoints")
SHOW = (0.2, 0.5, 0.8)       # the alphas of the per-hop tables (the JSON has every one)
EDGE = ("a", "b")
# the reading's thresholds (README): U and R against B's accuracy at the same alpha; D_k's medians
ACC_SUCCEEDS, ACC_FAILS = 0.05, 0.10   # within 0.05 below B (or above): succeeds; > 0.10 below: fails
D_LO, D_HI = 0.8, 1.25                  # [0.8, 1.25] preservation, above amplification, below equalization
DYN_K = 7                               # D_k read at k = 3 ... 7
SUMMARY_RANGE = (0.2, 0.8)
B_LINE = 0.90                           # B succeeds: accuracy at alpha = 0.5 >= 0.90 in every cell
COMMIT = (0.1, 0.9)                     # r in [0.1, 0.9]: uncommitted; below / above: committed to a branch
SAT_SHOW = (0.3, 0.5, 0.7)              # the alphas of the saturation table
# the graded runs' prediction (README, "Graded handoff training"): condition U, path side
GRADED_PRIMARY = "control"              # preservation: (a), (b), (c) in this cell, in every run
GRADED_RANGE = (0.1, 0.9)               # (a) the median of r_K0 within GRADED_MED of alpha over this range
GRADED_MED = 0.1
GRADED_SPREAD_AT = (0.3, 0.5, 0.7)      # (b) q10 and q90 of r_K0 within GRADED_SPREAD of alpha
GRADED_SPREAD = 0.15
GRADED_UNC_AT = (0.3, 0.7)              # (c) >= GRADED_UNC uncommitted at every two-node hop through DYN_K
GRADED_UNC = 0.8


def settings() -> list:
    """(side, alpha) of every setting: the path side with the pairs' alphas, then the dead side."""
    path = sorted(set(ALPHAS) | {a for p in PAIRS for a in p})
    return [("path", a) for a in path] + [("dead", a) for a in ALPHAS]


def skey(side: str, alpha: float) -> str:
    return f"{side} {alpha:g}"


def layer_names(model) -> list:
    return [f"core {i}" for i in range(len(model.core))] + [f"coda {i}" for i in range(len(model.coda))]


def cell_set(data, d: int, ell_lo: int, ell_hi: int, size: int, chunk: int = 256) -> dict:
    """size held-out samples of depth d (split eval, EVAL_SEED, stream = d, indices 0, 1, ... in order:
    the held-out set read further) whose query 0's dead end has length ell_lo ... ell_hi."""
    task = data.task(d)
    parts, n, i = [], 0, 0
    while n < size:
        if i >= 200 * max(size, chunk):
            raise ValueError(f"d = {d}: too few samples with ell in {ell_lo} ... {ell_hi}")
        b = encode([make_sample(task, EVAL_SEED, j, "eval", stream=d) for j in range(i, i + chunk)])
        i += chunk
        m = (b["ell"][:, 0] >= ell_lo) & (b["ell"][:, 0] <= ell_hi)
        if bool(m.any()):
            parts.append({k: v[m] for k, v in b.items()})
            n += int(m.sum())
    return {k: torch.cat([p[k] for p in parts])[:size] for k in parts[0]}


def edge_spans(tok: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """[B, 3]: the positions of the edge leaving src [B] (its three tokens; the edges are 3 tokens each
    from position 1, before the target list); -1 where src is -1. Exactly one edge per source."""
    pos = torch.arange(tok.shape[1], device=tok.device)[None]
    t0 = (tok == TARGETS).int().argmax(1)[:, None]
    ok = src >= 0
    hit = (pos >= 1) & ((pos - 1) % 3 == 0) & (pos < t0) & (tok == src[:, None]) & ok[:, None]
    if bool(((hit.sum(1) != 1) & ok).any()):
        raise ValueError("a source with no edge, or with several")
    sp = hit.int().argmax(1)[:, None] + torch.arange(3, device=tok.device)[None]
    return torch.where(ok[:, None], sp, torch.full_like(sp, -1))


def edge_terms(block, probs: torch.Tensor, values: torch.Tensor, spans: torch.Tensor) -> tuple:
    """One layer's lookup on edges. probs [B, H, 1, S + 1] (query_block's, one query), values
    [B, H, S, D] (the context's, this layer), spans [B, E, T] (positions; -1: none). Returns (att
    [B, E]: summed over the positions, mean over heads; wv [B, E]: the sum over heads and positions of
    p ||W_O^h v||; c [B, E, W]: the sum of p W_O^h v). An edge with no position: NaN."""
    B, H, S, D = values.shape
    E, T = spans.shape[1:]
    idx = spans.clamp(min=0).reshape(B, 1, E * T)
    ok = (spans >= 0).reshape(B, 1, E * T).float()
    p = probs[:, :, 0, :S].float().gather(2, idx.expand(-1, H, -1)) * ok  # [B, H, ET]
    v = values.float().gather(2, idx[..., None].expand(-1, H, -1, D))      # [B, H, ET, D]
    W = block.attn.o_proj.weight.float()                                    # [width, H * D]
    ov = torch.einsum("bhtd,whd->bhtw", v, W.view(W.shape[0], H, D))       # [B, H, ET, width]
    att = p.view(B, H, E, T).sum(-1).mean(1)
    wv = (p * ov.norm(dim=-1)).view(B, H, E, T).sum((1, 3))
    c = (p[..., None] * ov).view(B, H, E, T, -1).sum((1, 3))
    none = ~(spans >= 0).any(-1)
    nan = float("nan")
    return att.masked_fill(none, nan), wv.masked_fill(none, nan), c.masked_fill(none[..., None], nan)


@torch.no_grad()
def context(model, tok: torch.Tensor, pos: torch.Tensor, mask=None) -> dict:
    """Iteration 1 over every position (frozen_readout's), for query 0: what every setting shares."""
    B, S = tok.shape
    qpos = query_positions(pos[:, :1])
    e, cos, sin = model.inputs(tok)
    for block in model.prelude:
        e = block(e, cos, sin, mask)
    x, kv_core, kv_coda = e, [], []
    for block in model.core:
        x, kv = full_block(block, x, cos, sin, mask)
        kv_core.append(kv)
    y = x
    for block in model.coda:
        y, kv = full_block(block, y, cos, sin, mask)
        kv_coda.append(kv)
    return dict(ctx=context_mask(B, S, qpos, mask), cos=cos[qpos], sin=sin[qpos], e=e[:, qpos], kv_core=kv_core,
                kv_coda=kv_coda, scale=rms(x[:, qpos]), h1=model.final_norm(y)[:, qpos])


@torch.no_grad()
def walk(model, c: dict, n: int, handoff, spans: dict = None) -> tuple:
    """Iterations 2 ... n of query 0 on the shared context c: iteration k is handed handoff(k, h_{k-1})
    ([B, 1, W], h [B, 1, W]), rescaled to c["scale"]. spans: {k: [B, E, 3]}, the edges whose lookup
    terms are taken at iteration k. Returns (hs: h_1 ... h_n, each [B, W]; ry: 1 / rms of y at the
    final norm per iteration [B] (index k - 1; None at 1); terms: {k: {layer: (att, wv, c)}})."""
    names = layer_names(model)
    eps = model.final_norm.eps
    h, hs, ry, terms = c["h1"], [c["h1"][:, 0]], [None], {}
    for k in range(2, n + 1):
        v = handoff(k, h)
        x = model.inject_input((v.float() * (c["scale"] / rms(v))).to(c["e"].dtype), c["e"])
        sp = None if spans is None else spans.get(k)
        tk, li = {}, 0
        for blocks, kvs in ((model.core, c["kv_core"]), (model.coda, c["kv_coda"])):
            for block, kv in zip(blocks, kvs):
                probs = [] if sp is not None else None
                x = query_block(block, x, c["cos"], c["sin"], kv, c["ctx"], probs)
                if sp is not None:
                    tk[names[li]] = edge_terms(block, probs[0], kv[1], sp)
                li += 1
        h = model.final_norm(x)
        hs.append(h[:, 0])
        ry.append(torch.rsqrt(x[:, 0].float().square().mean(-1) + eps))
        if sp is not None:
            terms[k] = tk
    return hs, ry, terms


def handoff_fn(model, cond: str, front: torch.Tensor, side: str = None, alpha: float = None):
    """The handoff of iteration k from h_{k-1} [B, 1, W] under condition cond (module docstring), front
    [B, P, F] query 0's frontier; with alpha, the blend at iteration K0 (side path | dead)."""
    if cond not in CONDITIONS or (alpha is not None and side not in ("path", "dead")):
        raise ValueError(f"condition {cond!r}, side {side!r}")
    ids = node_ids(model.config.vocab_size, front.device)
    E = model.embed.weight.float()
    col = torch.full((model.config.vocab_size,), -1, dtype=torch.long, device=front.device)
    col[ids] = torch.arange(len(ids), device=front.device)

    def fn(k, h):
        if alpha is not None and k == K0:
            a1, b1 = front[:, 1, 0], front[:, 1, 1]
            if bool((b1 < 0).any()):
                raise ValueError("a sample without a dead end at depth 1")
            hi, lo = (a1, b1) if side == "path" else (b1, a1)
            return (alpha * E[hi] + (1 - alpha) * E[lo])[:, None]
        if cond == "U":
            return torch.softmax(model.head(h)[..., ids].float(), -1) @ E[ids]
        f = front[:, min(k - 2, front.shape[1] - 1)]  # F_{k-2}, [B, F]
        w = (f >= 0).float()
        if cond == "R":
            p = torch.softmax(model.head(h[:, 0])[..., ids].float(), -1)
            w = p.gather(1, col[f.clamp(min=0)].clamp(min=0)) * w
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-30)
        return (w[..., None] * E[f.clamp(min=0)]).sum(1)[:, None]
    return fn


def hop_spans(tok: torch.Tensor, walk0: torch.Tensor, front0: torch.Tensor, d: int) -> dict:
    """{k: [B, 2, 3]} for k = K0 ... d + 1: the edges leaving a_{k-2} and b_{k-2} (none: -1)."""
    return {k: torch.stack([edge_spans(tok, walk0[:, k - 2]), edge_spans(tok, front0[:, k - 2, 1])], 1)
            for k in range(K0, d + 2)}


@torch.no_grad()
def setting_arrays(model, c: dict, b0: dict, d: int, cond: str, side: str = None, alpha: float = None,
                   spans: dict = None) -> dict:
    """One setting on one batch. b0: query 0's walk [B, P], front [B, P, F], ell [B], target [B] (and
    tok for the spans when spans is None). Returns numpy arrays over the hops k = K0 ... d + 1: typ, r,
    pa, outside [B, K]; look [B, K, L, 2 edges, 3 measures: att, wv, dla]; acc [B]."""
    walk0, front0, ell0 = b0["walk"], b0["front"], b0["ell"]
    if spans is None:
        spans = hop_spans(b0["tok"], walk0, front0, d)
    hs, ry, terms = walk(model, c, d + 1, handoff_fn(model, cond, front0, side, alpha), spans)
    ids = node_ids(model.config.vocab_size, walk0.device)
    col = torch.full((model.config.vocab_size,), -1, dtype=torch.long, device=walk0.device)
    col[ids] = torch.arange(len(ids), device=walk0.device)
    gE = model.embed.weight.float() * model.final_norm.weight.float()  # the head's rows times the gain
    names = layer_names(model)
    out = {x: [] for x in ("typ", "r", "pa", "outside", "look")}
    B = len(walk0)
    nan = torch.full((B,), float("nan"), device=walk0.device)
    for k in range(K0, d + 2):
        j = k - 1
        logits = model.head(hs[j]).float()
        a, bn = walk0[:, j], front0[:, min(j, front0.shape[1] - 1), 1]
        typ = torch.where(j <= ell0, 0, torch.where(j == ell0 + 1, 1, 2))
        succ_b = torch.where(typ == 0, bn, torch.where(typ == 1, torch.full_like(bn, DEAD_END), torch.full_like(bn, -1)))
        la = logits.gather(1, a[:, None])[:, 0]
        lb = logits.gather(1, succ_b.clamp(min=0)[:, None])[:, 0]
        r = torch.where(typ < 2, torch.sigmoid(la - lb), nan)
        p = torch.softmax(logits[:, ids], -1)
        pa = p.gather(1, col[a][:, None])[:, 0]
        pb = torch.where(bn >= 0, p.gather(1, col[bn.clamp(min=0)].clamp(min=0)[:, None])[:, 0], torch.zeros_like(pa))
        succ = torch.stack([a, succ_b], 1)  # [B, 2]
        look = []
        for name in names:
            att, wv, cv = terms[k][name]
            dla = (cv * gE[succ.clamp(min=0)]).sum(-1) * ry[j][:, None]
            look.append(torch.stack([att, wv, dla], -1))  # [B, 2, 3]
        out["typ"].append(typ)
        out["r"].append(r)
        out["pa"].append(pa)
        out["outside"].append(1 - pa - pb)
        out["look"].append(torch.stack(look, 1))  # [B, L, 2, 3]
    res = {x: torch.stack(v, 1).cpu().numpy() for x, v in out.items()}
    res["acc"] = (model.head(hs[d]).float().argmax(-1) == b0["target"]).cpu().numpy()
    return res


def dist(x: np.ndarray, hist: bool = False, full: bool = True) -> dict:
    """A per-sample distribution (NaN left out): n, mean, QUANTILES (full) or the median, and the
    histogram over [0, 1] in BINS (hist)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if not len(x):
        return {"n": 0}
    out = {"n": int(len(x)), "mean": float(x.mean())}
    if full:
        out["q"] = [float(v) for v in np.quantile(x, QUANTILES)]
    else:
        out["median"] = float(np.median(x))
    if hist:
        out["hist"] = np.histogram(np.clip(x, 0, 1), bins=BINS, range=(0, 1))[0].tolist()
    return out


def share(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return x / (x + y)


def lookup_summary(look: np.ndarray, names: list) -> dict:
    """look [N, L, 2, 3] of the samples of one hop and type: per layer, each edge's attention, attention x
    value norm and direct logit contribution, and the path edge's share of the first two."""
    out = {}
    for li, name in enumerate(names):
        full = name == PRIMARY
        x = {f"{m}_{e}": dist(look[:, li, ei, mi], full=full)
             for mi, m in enumerate(("att", "wv", "dla")) for ei, e in enumerate(EDGE)}
        for mi, m in enumerate(("att", "wv")):
            x[f"{m}_share"] = dist(share(look[:, li, 0, mi], look[:, li, 1, mi]), hist=full, full=full)
        out[name] = x
    return out


def uncommitted(r: np.ndarray) -> np.ndarray:
    lo, hi = COMMIT
    return (r >= lo) & (r <= hi)


def setting_summary(a: dict, ks: list, names: list) -> dict:
    kept = a["pa"] >= TAU
    kept_all = kept.all(1)
    unc = uncommitted(a["r"])
    two_so_far = np.cumprod(a["typ"] == 0, axis=1).astype(bool)  # hops K0 ... k all with two nodes
    unc_so_far = np.cumprod(unc, axis=1).astype(bool)
    hops = {}
    for ki, k in enumerate(ks):
        g = {"all": {"n": int(len(kept)), "kept": float(kept[:, ki].mean()), "outside": dist(a["outside"][:, ki], True)}}
        for ti, name in enumerate(TYPES):
            m = a["typ"][:, ki] == ti
            if not m.any():
                continue
            x = {"n": int(m.sum()), "kept": float(kept[m, ki].mean()), "outside": dist(a["outside"][m, ki], True),
                 "lookup": lookup_summary(a["look"][m, ki], names)}
            if name != "one":
                x["r"] = dist(a["r"][m, ki], True)
                x["uncommitted"] = float(unc[m, ki].mean())
            if name == "two" and two_so_far[:, ki].any():
                sel = two_so_far[:, ki]
                x["uncommitted_through"] = {"n": int(sel.sum()), "rate": float(unc_so_far[sel, ki].mean())}
            g[name] = x
        hops[str(k)] = g
    return {"acc": float(a["acc"].mean()), "kept_all": float(kept_all.mean()),
            "acc_kept_all": float(a["acc"][kept_all].mean()) if kept_all.any() else None, "hops": hops}


def map_summary(arrs: dict, names: list) -> dict:
    """The one-step map at k = K0 (from condition U: the same in every condition there), over the
    samples whose F_2 has two nodes: per setting the alpha node's share of r and of the lookup; the
    slopes at 0.5 (the pair 0.49 / 0.51) per sample."""
    out, slope = {}, {}
    for (side, alpha), a in arrs.items():
        m = a["typ"][:, 0] == 0
        flip = (lambda x: x) if side == "path" else (lambda x: 1 - x)  # noqa: E731
        x = {"r_alpha": dist(flip(a["r"][m, 0]), True)}
        for li, name in enumerate(names):
            for mi, meas in enumerate(("att", "wv")):
                s = flip(share(a["look"][m, 0, li, 0, mi], a["look"][m, 0, li, 1, mi]))
                x[f"{meas}_share_alpha {name}"] = dist(s, hist=name == PRIMARY, full=name == PRIMARY)
        out[skey(side, alpha)] = x
    lo, hi = arrs[("path", 0.49)], arrs[("path", 0.51)]
    m = lo["typ"][:, 0] == 0
    slope["r"] = dist((hi["r"][m, 0] - lo["r"][m, 0]) / 0.02)
    for li, name in enumerate(names):
        for mi, meas in enumerate(("att", "wv")):
            s = [share(x["look"][m, 0, li, 0, mi], x["look"][m, 0, li, 1, mi]) for x in (lo, hi)]
            slope[f"{meas}_share {name}"] = dist((s[1] - s[0]) / 0.02, full=name == PRIMARY)
    return {"settings": out, "slope_at_half": slope}


def pair_summary(arrs: dict, ks: list) -> dict:
    """Per pair (lo, hi) on the path side: D_k = (r_k(hi) - r_k(lo)) / (hi - lo) per sample, per hop and
    type (two, bot)."""
    out = {}
    for lo, hi in PAIRS:
        a, b = arrs[("path", lo)], arrs[("path", hi)]
        dk = (b["r"] - a["r"]) / (hi - lo)
        lo_c, hi_c = COMMIT
        opp = ((a["r"] < lo_c) & (b["r"] > hi_c)) | ((a["r"] > hi_c) & (b["r"] < lo_c))
        per = {}
        for ki, k in enumerate(ks):
            per[str(k)] = {}
            for ti, name in enumerate(TYPES[:2]):
                m = a["typ"][:, ki] == ti
                if m.any():
                    per[str(k)][name] = dict(dist(dk[m, ki]), opposite=float(opp[m, ki].mean()))
        out[f"{lo:g}/{hi:g}"] = per
    return out


def sweep_cell(model, data, iso, d: int, ell_lo: int, ell_hi: int, samples: int, device, bs: int = 256,
               conditions=CONDITIONS) -> dict:
    batch = cell_set(data, d, ell_lo, ell_hi, samples)
    names, ks = layer_names(model), list(range(K0, d + 2))
    raw = {(cond, s): [] for cond in conditions for s in settings()}
    for i in range(0, samples, bs):
        tok, pos = batch["tokens"][i:i + bs].to(device), batch["pos"][i:i + bs].to(device)
        b0 = {"tok": tok, "walk": batch["walk"][i:i + bs, 0].to(device), "front": batch["frontier"][i:i + bs, 0].to(device),
              "ell": batch["ell"][i:i + bs, 0].to(device), "target": batch["target"][i:i + bs, 0].to(device)}
        c = context(model, tok, pos, attention_mask(tok, iso))
        spans = hop_spans(tok, b0["walk"], b0["front"], d)
        for cond in conditions:
            for side, alpha in settings():
                raw[(cond, (side, alpha))].append(setting_arrays(model, c, b0, d, cond, side, alpha, spans))
    arrs = {key: {x: np.concatenate([p[x] for p in parts]) for x in parts[0]} for key, parts in raw.items()}
    typ = arrs[(conditions[0], ("path", 0.5))]["typ"]
    ell = batch["ell"][:, 0].numpy()
    out = {"d": d, "ell": [ell_lo, ell_hi], "samples": samples,
           "ell_counts": {str(v): int((ell == v).sum()) for v in sorted(set(ell.tolist()))},
           "hop_types": {str(k): {name: int((typ[:, ki] == ti).sum()) for ti, name in enumerate(TYPES)}
                         for ki, k in enumerate(ks)},
           "map": map_summary({s: arrs[(conditions[0], s)] for s in settings()}, names), "conditions": {}}
    for cond in conditions:
        out["conditions"][cond] = {
            "settings": {skey(*s): setting_summary(arrs[(cond, s)], ks, names) for s in settings()},
            "pairs": pair_summary({s: arrs[(cond, s)] for s in settings()}, ks)}
    return out


def sweep_run(run_dir: str, device, cells=CELLS, samples: int = 2000, ckpt: str = "latest", bs: int = 256,
              conditions=CONDITIONS) -> dict:
    if not conditions or any(c not in CONDITIONS for c in conditions) or len(set(conditions)) < len(conditions):
        raise ValueError(f"conditions: a subset of {CONDITIONS}, got {conditions}")
    conditions = [c for c in CONDITIONS if c in conditions]
    model, t, data, ck = load_run(run_dir, ckpt, device)
    if frozen_handoff(t) != "soft" or t.get("walk_target") != "frontier" or t.get("branching") != 2 \
            or t.get("fork_tree"):
        raise ValueError(f"{run_dir}: alpha_sweep reads single-fork S-TF runs (frozen context, soft handoff, "
                         "frontier teacher, branching 2, no fork trees)")
    model.eval()
    out = {"run": run_dir, "step": ck.get("step"), "checkpoint": ckpt, "samples": samples, "tau": TAU,
           "conditions": conditions, "graded_alpha": t.get("graded_alpha", ""),
           "layers": layer_names(model), "primary": PRIMARY, "alphas": list(ALPHAS), "pairs": [list(p) for p in PAIRS],
           "cells": {}}
    for name, d, lo, hi in cells:
        if d > data.max_depth():
            raise ValueError(f"{run_dir}: d = {d} beyond the edge budget ({data.max_depth()})")
        out["cells"][name] = sweep_cell(model, data, isolation(t), d, lo, hi, samples, device, bs, conditions)
        print(f"{run_dir} cell {name} (d = {d}): done", flush=True)
    return out


# ---------------------------------------------------------------- report

def _f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def _q(x: dict, i: int):
    return x["q"][i] if x.get("n") and "q" in x else None


def _med(x: dict):
    if not x.get("n"):
        return None
    return x["median"] if "median" in x else x["q"][QUANTILES.index(0.5)]


Q10, Q25, Q50, Q75, Q90 = (QUANTILES.index(q) for q in (0.1, 0.25, 0.5, 0.75, 0.9))


def _span(x: dict, lo: int = Q10, hi: int = Q90) -> str:
    if not x.get("n"):
        return "-"
    return f"{_f(_q(x, Q50))} [{_f(_q(x, lo))}, {_f(_q(x, hi))}]"


def _cols(cell: dict) -> list:
    """(k, type) of every hop and type present in the cell."""
    return [(k, t) for k, c in cell["hop_types"].items() for t in TYPES if c[t]]


def print_cell(name: str, x: dict) -> None:
    cols = _cols(x)
    print(f"\n### cell {name}: d = {x['d']}, ell {x['ell'][0]}-{x['ell'][1]}, {x['samples']} samples "
          f"(ell: {', '.join(f'{k}: {v}' for k, v in x['ell_counts'].items())})\n")
    print("hop types per k: " + "; ".join(f"k = {k}: " + ", ".join(f"{t} {c[t]}" for t in TYPES if c[t])
                                         for k, c in x["hop_types"].items()) + "\n")
    m = x["map"]["settings"]
    print(f"(1) the one-step map at k = {K0} (every condition): the alpha node's share, median [q10, q90]; "
          f"f(a) = a, g(a) = a^2 / (a^2 + (1 - a)^2); {PRIMARY}: the alpha edge's share of the attention and of "
          "attention x value norm (median)\n")
    print("| alpha | f | g | r, alpha on the path | r, alpha on the dead end | attention share, path / dead | "
          "att x value share, path / dead |")
    print("|---|---|---|---|---|---|---|")
    for a in ALPHAS:
        p, dd = m[skey("path", a)], m[skey("dead", a)]
        g = a * a / (a * a + (1 - a) ** 2)
        att = f"{_f(_med(p[f'att_share_alpha {PRIMARY}']))} / {_f(_med(dd[f'att_share_alpha {PRIMARY}']))}"
        wv = f"{_f(_med(p[f'wv_share_alpha {PRIMARY}']))} / {_f(_med(dd[f'wv_share_alpha {PRIMARY}']))}"
        print(f"| {a:g} | {a:.2f} | {g:.2f} | {_span(p['r_alpha'])} | {_span(dd['r_alpha'])} | {att} | {wv} |")
    s = x["map"]["slope_at_half"]
    print(f"\nthe slope at 0.5 (local only; per sample, (value at 0.51 - at 0.49) / 0.02), median [q10, q90], "
          f"mean: r {_span(s['r'])}, {_f(s['r'].get('mean'))}; {PRIMARY} attention share "
          f"{_span(s[f'att_share {PRIMARY}'])}; att x value share {_span(s[f'wv_share {PRIMARY}'])}; other layers' "
          "attention share (mean): " + ", ".join(f"{n} {_f(v.get('mean'))}" for n, v in s.items()
                                                  if n.startswith("att_share") and PRIMARY not in n) + "\n")
    cs = x["conditions"]
    conds = list(cs)
    print("(2) per setting: accuracy at n = d + 1, path kept at every hop, accuracy of those\n")
    print("| side | alpha | " + " | ".join(f"{c}: acc / kept all / acc of kept" for c in conds) + " |")
    print("|---|---|" + "---|" * len(conds))
    for side, a in settings():
        cells = []
        for c in conds:
            v = cs[c]["settings"][skey(side, a)]
            cells.append(f"{_f(v['acc'], 3)} / {_f(v['kept_all'], 3)} / {_f(v['acc_kept_all'], 3)}")
        print(f"| {side} | {a:g} | " + " | ".join(cells) + " |")
    head = " | ".join(f"k = {k} {t}" for k, t in cols)
    print(f"\n(3) per hop (path side): r median [q25, q75]; the mass outside F_(k-1), median; path kept "
          "(r: - at hops of type one)\n")
    print(f"| cond | alpha | {head} |")
    print("|---|---|" + "---|" * len(cols))
    for c in conds:
        for a in SHOW:
            hops = cs[c]["settings"][skey("path", a)]["hops"]
            cells = []
            for k, t in cols:
                g = hops[k][t]
                r = _span(g["r"], Q25, Q75) if "r" in g else "-"
                cells.append(f"{r}; out {_f(_med(g['outside']))}; kept {_f(g['kept'])}")
            print(f"| {c} | {a:g} | " + " | ".join(cells) + " |")
    print(f"\n(4) the lookup in {PRIMARY} per hop (path side), medians: attention on the path / dead edge, the path "
          "edge's share; att x value, path / dead; direct logit contribution to the successor, path / dead\n")
    print("| cond | alpha | hop | attention | share | att x value | logit contribution |")
    print("|---|---|---|---|---|---|---|")
    for c in conds:
        for a in SHOW:
            hops = cs[c]["settings"][skey("path", a)]["hops"]
            for k, t in cols:
                lk = hops[k][t]["lookup"][PRIMARY]
                print(f"| {c} | {a:g} | {k} {t} | {_f(_med(lk['att_a']))} / {_f(_med(lk['att_b']))} | "
                      f"{_f(_med(lk['att_share']))} | {_f(_med(lk['wv_a']))} / {_f(_med(lk['wv_b']))} | "
                      f"{_f(_med(lk['dla_a']))} / {_f(_med(lk['dla_b']))} |")
    dcols = [(k, t) for k, t in cols if t != "one"]
    print("\n(5) perturbations: D_k = (r_k(high) - r_k(low)) / (high - low) per sample, median [q10, q90]; "
          "preserved near 1, amplified growing with k, equalized shrinking\n")
    print("| pair | cond | " + " | ".join(f"k = {k} {t}" for k, t in dcols) + " |")
    print("|---|---|" + "---|" * len(dcols))
    for pair in (f"{lo:g}/{hi:g}" for lo, hi in PAIRS):
        for c in conds:
            per = cs[c]["pairs"][pair]
            print(f"| {pair} | {c} | " + " | ".join(_span(per[k].get(t, {})) for k, t in dcols) + " |")
    print_saturation(x)
    print_verdicts(x)


def print_saturation(x: dict) -> None:
    """Saturation-aware statistics (module docstring); "-" where the JSON predates them."""
    cs = x["conditions"]
    cols = [k for k, c in x["hop_types"].items() if c["two"]]
    lo, hi = COMMIT
    print(f"\n(5b) saturation: the fraction of samples uncommitted (r in [{lo:g}, {hi:g}]) at the hop, and at every "
          f"hop from k = {K0} on (path side; hops with two nodes)\n")
    print("| cond | alpha | " + " | ".join(f"k = {k}: at / through" for k in cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for c in cs:
        for a in SAT_SHOW:
            hops = cs[c]["settings"][skey("path", a)]["hops"]
            cells = []
            for k in cols:
                g = hops[k]["two"]
                th = g.get("uncommitted_through")
                cells.append(f"{_f(g.get('uncommitted'))} / {_f(th['rate']) if th else '-'}")
            print(f"| {c} | {a:g} | " + " | ".join(cells) + " |")
    print("\nthe paired runs: the fraction of pairs on opposite branches (one r below "
          f"{lo:g}, the other above {hi:g}), per hop with two nodes\n")
    print("| pair | cond | " + " | ".join(f"k = {k}" for k in cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for pair in (f"{p:g}/{q:g}" for p, q in PAIRS):
        for c in cs:
            per = cs[c]["pairs"][pair]
            print(f"| {pair} | {c} | " + " | ".join(_f(per[k]["two"].get("opposite")) for k in cols) + " |")


def acc_verdict(diff: float) -> str:
    """U's or R's accuracy at n = d + 1 minus B's at the same alpha: succeeds | partial | fails."""
    if diff >= -ACC_SUCCEEDS:
        return "succeeds"
    return "fails" if diff < -ACC_FAILS else "partial"


def d_class(x: float) -> str:
    return "preservation" if D_LO <= x <= D_HI else ("amplification" if x > D_HI else "equalization")


def dyn_verdict(medians: list) -> str:
    """The same class at every hop, or mixed."""
    c = {d_class(x) for x in medians}
    return c.pop() if len(c) == 1 else "mixed"


def two_hops(x: dict) -> list:
    """The hops k = K0 ... DYN_K at which every sample of the cell has two nodes."""
    return [k for k in range(K0, DYN_K + 1) if str(k) in x["hop_types"]
            and x["hop_types"][str(k)]["two"] == x["samples"]]


def verdicts(x: dict) -> dict:
    """The reading's verdicts for one cell: per setting, U and R against B (difference, verdict); the
    summary at alpha = 0.5 and over SUMMARY_RANGE (those of the swept conditions; none without B); per
    pair and condition (U, R), the medians of D_k at the two-node hops k = K0 ... DYN_K (where every
    sample has two nodes) and their verdict."""
    cs = x["conditions"]
    vs = [c for c in ("U", "R") if c in cs]
    per, summary = {}, None
    if "B" in cs:
        for side, a in settings():
            key = skey(side, a)
            b = cs["B"]["settings"][key]["acc"]
            per[key] = {c: (cs[c]["settings"][key]["acc"] - b, acc_verdict(cs[c]["settings"][key]["acc"] - b))
                        for c in vs}
        lo, hi = SUMMARY_RANGE
        rng = [skey(s, a) for s in ("path", "dead") for a in ALPHAS if lo <= a <= hi]
        summary = {"half": {c: per[skey("path", 0.5)][c] for c in vs}, "range": {}}
        for c in vs:
            v = [per[k][c] for k in rng]
            summary["range"][c] = {"settings": len(v), "mean_diff": float(np.mean([d for d, _ in v])),
                                   "counts": {w: sum(1 for _, x in v if x == w) for w in ("succeeds", "partial", "fails")}}
    ks = two_hops(x)
    dyn = {}
    for pair in (f"{lo:g}/{hi:g}" for lo, hi in PAIRS):
        for c in vs:
            med = [_med(cs[c]["pairs"][pair][str(k)]["two"]) for k in ks]
            dyn[f"{pair} {c}"] = {"k": ks, "medians": med, "verdict": dyn_verdict(med) if ks else None}
    return {"per_setting": per, "summary": summary, "dynamics": dyn}


def print_verdicts(x: dict) -> None:
    v = verdicts(x)
    if v["summary"] is None:
        print("\n(6) the reading's verdicts against B: B not swept")
    else:
        print_against_b(x, v)
    print(f"\ndynamics: the median of D_k at k = {K0} ... {DYN_K} (two-node hops only) against [{D_LO:g}, {D_HI:g}]\n")
    for key, dd in v["dynamics"].items():
        if not dd["k"]:
            print(f"- {key}: no hop with two nodes in every sample")
            continue
        print(f"- {key}: " + ", ".join(f"k = {k} {m:.2f}" for k, m in zip(dd["k"], dd["medians"]))
              + f" -> {dd['verdict']}")


def print_against_b(x: dict, v: dict) -> None:
    vs = list(v["summary"]["half"])
    print(f"\n(6) the reading's verdicts: U and R against B's accuracy at n = d + 1 at the same alpha "
          f"(within {ACC_SUCCEEDS:g} below or above: succeeds; more than {ACC_FAILS:g} below: fails; between: partial)\n")
    print("| side | alpha | B | " + " | ".join(f"{c} - B | {c}" for c in vs) + " |")
    print("|---|---|---|" + "---|---|" * len(vs))
    for side, a in settings():
        key = skey(side, a)
        p = v["per_setting"][key]
        b = x["conditions"]["B"]["settings"][key]["acc"]
        print(f"| {side} | {a:g} | {b:.3f} | " + " | ".join(f"{p[c][0]:+.3f} | {p[c][1]}" for c in vs) + " |")
    sm = v["summary"]
    print("\nat alpha = 0.5: " + ", ".join(f"{c} {sm['half'][c][1]} ({sm['half'][c][0]:+.3f})" for c in vs))
    lo, hi = SUMMARY_RANGE
    for c in vs:
        r = sm["range"][c]
        print(f"over alpha in [{lo:g}, {hi:g}] ({r['settings']} settings, both sides): {c} "
              + ", ".join(f"{w} {n}" for w, n in r["counts"].items()) + f"; mean difference {r['mean_diff']:+.3f}")


def b_line(r: dict) -> dict:
    """B's absolute line for one run: its accuracy at n = d + 1 with alpha = 0.5 per cell, and whether
    it is >= B_LINE in every cell; None if B wasn't swept."""
    if any("B" not in x["conditions"] for x in r["cells"].values()):
        return None
    acc = {name: x["conditions"]["B"]["settings"][skey("path", 0.5)]["acc"] for name, x in r["cells"].items()}
    return {"acc": acc, "succeeds": all(a >= B_LINE for a in acc.values())}


def graded_checks(x: dict, cond: str = "U") -> dict:
    """The graded prediction's checks (module docstring) for one cell, condition cond, path side: (a)
    the median of r_K0 per alpha in GRADED_RANGE and its largest distance from alpha; (b) q10 and q90
    per alpha in GRADED_SPREAD_AT; (c) per alpha in GRADED_UNC_AT the fraction uncommitted at each
    two-node hop (two_hops) and at all of them (uncommitted_through at the last); U's accuracy at 0.5."""
    m = x["map"]["settings"]
    lo, hi = GRADED_RANGE
    a = [(al, _med(m[skey("path", al)]["r_alpha"])) for al in ALPHAS if lo - 1e-9 <= al <= hi + 1e-9]
    dev = max(abs(v - al) if v is not None else float("inf") for al, v in a)
    b = [(al, _q(m[skey("path", al)]["r_alpha"], Q10), _q(m[skey("path", al)]["r_alpha"], Q90))
         for al in GRADED_SPREAD_AT]
    b_ok = all(q1 is not None and q9 is not None and q1 >= al - GRADED_SPREAD - 1e-9 and q9 <= al + GRADED_SPREAD + 1e-9
               for al, q1, q9 in b)
    ks = two_hops(x)
    c = []
    for al in GRADED_UNC_AT:
        hops = x["conditions"][cond]["settings"][skey("path", al)]["hops"]
        th = hops[str(ks[-1])]["two"].get("uncommitted_through") if ks else None
        c.append((al, [hops[str(k)]["two"].get("uncommitted") for k in ks], th["rate"] if th else None))
    c_ok = bool(ks) and all(t is not None and t >= GRADED_UNC for _, _, t in c)
    a_ok = dev <= GRADED_MED + 1e-9
    return {"k": ks, "a": a, "max_dev": dev, "a_ok": a_ok, "b": b, "b_ok": b_ok, "c": c, "c_ok": c_ok,
            "ok": a_ok and b_ok and c_ok, "acc_half": x["conditions"][cond]["settings"][skey("path", 0.5)]["acc"]}


def graded_verdict(runs: list) -> dict:
    """The prediction over the runs (each run's last checkpoint): preservation if (a), (b) and (c) hold
    in the GRADED_PRIMARY cell of every run, else the switch persists; per run, the checks."""
    last = {}
    for r in runs:
        if r["run"] not in last or (r["step"] or 0) > (last[r["run"]]["step"] or 0):
            last[r["run"]] = r
    per = {run: graded_checks(r["cells"][GRADED_PRIMARY]) for run, r in last.items() if GRADED_PRIMARY in r["cells"]}
    ok = bool(per) and len(per) == len(last) and all(g["ok"] for g in per.values())
    return {"checkpoints": {run: r["checkpoint"] for run, r in last.items()}, "per_run": per,
            "verdict": "preservation" if ok else "the switch persists"}


def _ok(b: bool) -> str:
    return "yes" if b else "no"


def print_graded(runs: list) -> None:
    """The graded prediction per run, checkpoint and cell (condition U), the trend across checkpoints,
    and the verdict on each run's last checkpoint."""
    runs = [r for r in runs if "U" in r.get("conditions", CONDITIONS)]
    if not runs:
        return
    order = list(dict.fromkeys(r["run"] for r in runs))
    print(f"\n## the graded prediction (condition U, path side): (a) median r_{K0} within {GRADED_MED:g} of alpha "
          f"at alpha = {GRADED_RANGE[0]:g} ... {GRADED_RANGE[1]:g}; (b) q10 and q90 within {GRADED_SPREAD:g} at alpha = "
          + ", ".join(f"{a:g}" for a in GRADED_SPREAD_AT) + f"; (c) >= {GRADED_UNC:g} uncommitted at every two-node "
          f"hop from k = {K0} on (through the last at which every sample has two nodes, <= {DYN_K}) at alpha = "
          + ", ".join(f"{a:g}" for a in GRADED_UNC_AT) + f". Primary: {GRADED_PRIMARY} (all three = preservation); "
          "the others: extrapolation in duration\n")
    cells = list(dict.fromkeys(c for r in runs for c in r["cells"]))
    print("| run | step | cell | max abs(median r - alpha) | r: " + " / ".join(f"{a:g}" for a in GRADED_SPREAD_AT)
          + " median [q10, q90] | uncommitted through k: " + " / ".join(f"{a:g}" for a in GRADED_UNC_AT)
          + " | U acc at 0.5 | (a) (b) (c) |")
    print("|---|---|---|---|---|---|---|---|")
    for run in order:
        for r in sorted((r for r in runs if r["run"] == run), key=lambda r: r["step"] or 0):
            for cell in cells:
                if cell not in r["cells"]:
                    continue
                g = graded_checks(r["cells"][cell])
                m = r["cells"][cell]["map"]["settings"]
                rs = " / ".join(_span(m[skey("path", a)]["r_alpha"]) for a in GRADED_SPREAD_AT)
                k = g["k"][-1] if g["k"] else "-"
                unc = " / ".join(_f(t) for _, _, t in g["c"])
                print(f"| {os.path.basename(run.rstrip('/'))} | {r['step']} | {cell} | {_f(g['max_dev'])} | {rs} | "
                      f"k = {k}: {unc} | {_f(g['acc_half'], 3)} | {_ok(g['a_ok'])} {_ok(g['b_ok'])} {_ok(g['c_ok'])} |")
    print("\nper hop (uncommitted at the hop, path side): " + "; ".join(
        f"{os.path.basename(r['run'].rstrip('/'))} {r['step']} {cell} " + ", ".join(
            f"alpha {a:g}: " + " ".join(_f(u) for u in at) for a, at, _ in graded_checks(r['cells'][cell])['c'])
        for run in order for r in sorted((r for r in runs if r["run"] == run), key=lambda r: r["step"] or 0)
        for cell in cells if cell in r["cells"]))
    v = graded_verdict(runs)
    print(f"\nthe prediction on each run's last checkpoint ({GRADED_PRIMARY} cell): " + ", ".join(
        f"{os.path.basename(run.rstrip('/'))} ({v['checkpoints'][run]}) {_ok(g['ok'])}" for run, g in v["per_run"].items())
          + f" -> {v['verdict']}")


def print_run(r: dict) -> None:
    print(f"\n## {r['run']} (step {r['step']}, checkpoint {r['checkpoint']}; conditions "
          f"{', '.join(r.get('conditions', CONDITIONS))}; tau {r['tau']:g}; layers "
          f"{', '.join(r['layers'])}, primary {r['primary']})")
    for name, x in r["cells"].items():
        print_cell(name, x)
    b = b_line(r)
    if b is None:
        return
    print(f"\nB's absolute line (accuracy at n = d + 1 with alpha = 0.5, >= {B_LINE:g} in every cell): "
          + ", ".join(f"{n} {a:.3f}" for n, a in b["acc"].items()) + " -> B " + ("succeeds" if b["succeeds"] else "fails"))
    if not b["succeeds"]:
        print("the reading: all three fail, a basic lookup or traversal problem (whatever U and R show)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.alpha_sweep", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--cell", nargs=4, action="append", metavar=("NAME", "D", "ELL_MIN", "ELL_MAX"),
                   help="a cell (repeatable); default: " + "; ".join(" ".join(map(str, c)) for c in CELLS))
    p.add_argument("--ckpt", nargs="+", default=["latest"], help="checkpoints (ckpt_<name>.pt), each swept")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", action="store_true", help="print the tables of an existing JSON (--out) only")
    a = p.parse_args(argv)
    if a.report:
        runs = json.load(open(a.out))["runs"]
        for r in runs:
            print_run(r)
        if any(r.get("graded_alpha") for r in runs):
            print_graded(runs)
        return 0
    cells = [(c[0], int(c[1]), int(c[2]), int(c[3])) for c in a.cell] if a.cell else list(CELLS)
    for rd in a.runs:
        for ck in a.ckpt:
            if not os.path.exists(os.path.join(rd, f"ckpt_{ck}.pt")):
                p.error(f"{rd}: no ckpt_{ck}.pt")
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    res = {"complete": False, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
           "cells": [list(c) for c in cells], "checkpoints": a.ckpt, "conditions": a.conditions, "runs": []}

    def save():
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, a.out)
    for rd in a.runs:
        for ck in a.ckpt:
            res["runs"].append(sweep_run(rd, device, cells, a.samples, ck, a.bs, a.conditions))
            save()
            print_run(res["runs"][-1])
    if any(r.get("graded_alpha") for r in res["runs"]):
        print_graded(res["runs"])
    res["complete"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
