"""The hintable walker, step 1: the pilot with procedural walkers (docs/Hintable_walker_proposal.md, the
reference; looped_lm/extrap/README.md, "Hintable walker, step 1", the decisions and predictions). The stage A
walker and C1's merge stay frozen; only the second merge and its two projections train.

    python -m looped_lm.extrap.hint_pilot --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \
        --policy deterministic --seed 0 --run_name blrH_deterministic_s0 [--steps 10000]
    python -m looped_lm.extrap.hint_pilot ... --bench_steps 200   (the step time; nothing written)
    python -m looped_lm.extrap.hint_pilot --report RUN_DIR [RUN_DIR ...]

One job trains the 8 head sets of one (walker policy, seed), {main, req_off, obs_off, both_off} x {oracle, c1},
on the same batches (hint_data.py: the episodes):
- The requirement (C1's sample): the walker's walk 1, o at O from C1's frozen e_O. c1: the required type's
  embedding added to entry j + 1 if visited (C1's attach_key), C1's frozen feedback head and merge give o';
  oracle: o' = o + rms(o) unit(E(type)). Withheld (req_off, both_off): c1 the record without the key, oracle
  o' = o.
- The record: the walker teacher-forced along X > A > A1 (3 iterations: h1 decodes A, h2 has E(A) as input,
  h3 E(A1)); A's type added to entry 1 at its RMS (withheld in obs_off, both_off); the outcome entry the
  second merge's learned failure embedding.
- The second merge (HintHeads): two heads, each with a null entry (a learned key, value 0), queries from
  [unit(o'); u]; g = sigmoid(W_g [unit(o'); f1; f2] + b_g); o'' = o' + g W_f [f1; f2]; W_f scaled on the
  step-0 batch so the update starts at o''s RMS (E's o_rms).
- Two projections (favorite, disfavorite): scores over the 2,048 node names (the walker's frozen embeddings)
  and a learned empty, collapsed to the seven classes (hint_data.CLASSES).
- The objective: J = log sum over the 49 class pairs of P_f P_d mean_{t in T} P_W(t | pair), T by the arm
  (main: {A2} on a match, {B1, B2} on a mismatch; the controls {A2, B1, B2}); requirement walks that miss the
  marked edge are out of the loss.

Scored on held-out trees (score_trees, split eval seed score_seed; and as many with held-out types), all 16
combinations per tree, the first path fixed: overall, retries, the four conditions, the matched groups (the
causal check), slot ablation, the hints and the learned policy against the enumerations, the expected success
under the softmax, probes on o'' (the match; A and A1), the identity check, C1's readout on o'. Pass (per walker
and variant, main): overall >= 0.70 and the matched groups >= 0.90 in >= 2 of 3 seeds.
"""
import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import ASK, NODE_POOL
from ..model.layers import RMSNorm
from .cot import listed_targets
from .data import EVAL_SEED, attention_mask, isolation
from .exclusion import _f, _unit, load_walker, outcome_of, outer_state, record_mask, walk
from .frozen import frozen_readout, node_ids, rms, walk_ids
from .retention import Heads as C1Heads
from .retention import attach_key, visited_of
from .retention_data import FIRST_NODE
from . import hint_data as hd

ARMS = ("main", "req_off", "obs_off", "both_off")
VARIANTS = ("oracle", "c1")
HEADSETS = [(v, a) for v in VARIANTS for a in ARMS]
SCORE_SEED = 89012
C1_STEPS = 10000
LINE, MATCHED_LINE, SEEDS_NEEDED = 0.70, 0.90, 2
NEAR = 0.02
EPS = 1e-9
CONDS = [(r, a) for r in range(2) for a in range(2)]   # condition c = 2 r + a; a match iff r == a
REACH = {"all": tuple(range(7)), "empty, A, A1, A2": (hd.EMPTY, hd.A, hd.A1, hd.A2), "empty, A, A1": (hd.EMPTY, hd.A, hd.A1)}
PREDICTED_ABLATION = {"deterministic": ((0.75,), (0.25,)), "uniform": ((0.625,), (0.5, 0.375))}


def keyed_req(arm: str) -> bool:
    return arm in ("main", "obs_off")


def keyed_obs(arm: str) -> bool:
    return arm in ("main", "req_off")


def hs_name(v: str, a: str) -> str:
    return f"{v}_{a}"


@dataclasses.dataclass
class HintConfig:
    walker: str = ""
    c1: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    policy: str = "deterministic"
    seed: int = 0
    walker_step: int = 0
    c1_step: int = C1_STEPS
    steps: int = 10000
    batch_size: int = 128
    lr: float = 1e-3
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    check_interval: int = 500
    check_trees: int = 1000
    score_trees: int = 2000
    score_seed: int = SCORE_SEED
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0
    eval_bs: int = 256

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def validate(self) -> None:
        if self.policy not in hd.POLICIES:
            raise ValueError(f"policy must be one of {hd.POLICIES}, got {self.policy!r}")
        if not self.walker or not self.c1:
            raise ValueError("--walker and --c1 are required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.score_seed == EVAL_SEED:
            raise ValueError(f"score_seed and the checks' seed {EVAL_SEED} must differ")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval ({self.check_interval})")


# ---------------------------------------------------------------- the frozen parts

def load_c1(path: str, model, walker: str, device, expected_step: int = C1_STEPS) -> C1Heads:
    """C1's main run (variant c1, arm main) at its last step, for the same walker; frozen."""
    ck = torch.load(os.path.join(path, "ckpt_latest.pt"), map_location=device, weights_only=False)
    c = ck["config"]
    if c.get("variant") != "c1" or c.get("arm") != "main":
        raise ValueError(f"{path}: C1's merge is a retention run with variant c1, arm main")
    if expected_step and ck.get("step") != expected_step:
        raise ValueError(f"{path}: at step {ck.get('step')}, expected {expected_step}")
    if os.path.basename(c["walker"].rstrip("/")) != os.path.basename(walker.rstrip("/")):
        raise ValueError(f"{path}: trained with walker {c['walker']}, not {walker}")
    h = C1Heads("c1", "main", model.config.width, model.embed.weight[ASK]).to(device)
    h.load_state_dict(ck["heads"])
    for p in h.parameters():
        p.requires_grad_(False)
    h.eval()
    return h


def name_embeddings(model) -> torch.Tensor:
    """[NODE_POOL, W]: the walker's frozen embeddings of the node names, row i the token FIRST_NODE + i."""
    ids = node_ids(model.config.vocab_size, model.embed.weight.device)
    if len(ids) != NODE_POOL or not torch.equal(ids, torch.arange(FIRST_NODE, FIRST_NODE + NODE_POOL, device=ids.device)):
        raise ValueError("the node names must be the tokens FIRST_NODE ... FIRST_NODE + NODE_POOL - 1")
    return model.embed.weight[ids].detach().float()


@torch.no_grad()
def forced_record(model, tok: torch.Tensor, path: torch.Tensor, isolate, amp: bool) -> dict:
    """The walker at the "?" teacher-forced along path [B, 2] (A, A1): iteration 2's input E(A), iteration 3's
    E(A1). {hs [B, 3, W], dec [B, 3] (each iteration's own argmax), p2 [B, NODE_POOL + 1] (iteration 2's
    distribution over the walk's tokens: the node names in order, then ⊥)}."""
    p0 = tok.shape[1] - 1
    hs, lg = [], []
    wids = walk_ids(model.config.vocab_size, tok.device, True)

    def readout(k, h):
        hs.append(h[:, 0].float())
        lg.append(model.head(h[:, 0])[..., wids].float())
    pos = torch.full((len(tok), 1), p0, dtype=torch.long, device=tok.device)
    with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
        frozen_readout(model, tok, pos, 3, readout, attention_mask(tok, isolate), "hard", teacher=path[:, None, :],
                       dead_end=True)
    lg = torch.stack(lg, 1)
    return {"hs": torch.stack(hs, 1), "dec": wids[lg.argmax(-1)], "p2": lg[:, 1].softmax(-1)}


@torch.no_grad()
def requirement(model, c1: C1Heads, bt: dict, n: int, isolate, num_targets: int, amp: bool) -> dict:
    """Walk 1 on the requirement prompt and o at O (C1's frozen e_O): {o, hs, out3, stop, rmask, visited, j}."""
    tok = bt["req_tok"]
    p0 = tok.shape[1] - 1
    keep = {}
    with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
        dec, hs = walk(model, tok, p0, n, isolate, keep)
        o = outer_state(model, c1.e_o, keep, p0, len(tok))
    out3, _, stop = outcome_of(dec, listed_targets(tok, num_targets))
    vis = visited_of(dec, {"j": bt["req_j"], "mark_src": bt["req_mark_src"], "mark_dst": bt["req_mark_dst"]}, stop)
    return {"o": o.float(), "hs": hs.float(), "out3": out3, "stop": stop, "rmask": record_mask(stop, n),
            "visited": vis, "j": bt["req_j"]}


@torch.no_grad()
def first_merge(c1: C1Heads, req: dict, k, variant: str) -> torch.Tensor:
    """o' [B, W]: the required type's embedding k [B, W] (None: withheld) through C1's merge (c1) or injected
    (oracle)."""
    o = req["o"]
    if variant == "oracle":
        return o if k is None else o + rms(o) * _unit(k)
    if k is None:
        rec, k = req["hs"], torch.zeros_like(o)
    else:
        rec = attach_key(req["hs"], req["j"], req["visited"], k)
    f = c1.feedback(o, c1.u(req["out3"]), rec, req["rmask"])
    return c1.merge(o, f)


def key_entry1(hs: torch.Tensor, k: torch.Tensor, ref: torch.Tensor = None) -> torch.Tensor:
    """The record's hop entries with A's type added to entry 1 (h1 + rms(h1) unit(k)). ref [B, 1, W]: the entry whose
    RMS scales the type (entry 1 itself by default; step 10's permutation passes the recipient's own)."""
    r = hs[:, :1] if ref is None else ref
    return torch.cat([hs[:, :1] + rms(r) * _unit(k)[:, None], hs[:, 1:]], 1)


@torch.no_grad()
def frozen_features(model, c1: C1Heads, bt: dict, n: int, isolate, num_targets: int, amp: bool, E: torch.Tensor,
                    conds: bool) -> dict:
    """Everything frozen for a batch. conds: o' for both types and the record keyed with each (scoring: the four
    conditions); else the batch's own r and a (training). {o1: {(variant, r or None): o'}, rec: {a or None:
    entries}, visited, req (the requirement), tree (forced_record)}."""
    req = requirement(model, c1, bt, n, isolate, num_targets, amp)
    tree = forced_record(model, bt["tok"], bt["path"], isolate, amp)
    kt = E[bt["types"] - FIRST_NODE]                                         # [B, 2, W]
    ar = torch.arange(len(kt), device=kt.device)
    rs = (0, 1) if conds else ("r",)
    pick = lambda which: kt[:, which] if which in (0, 1) else kt[ar, bt[which]]  # noqa: E731
    o1, rec = {}, {None: tree["hs"]}
    for v in VARIANTS:
        o1[(v, None)] = first_merge(c1, req, None, v)
        for r in rs:
            o1[(v, r)] = first_merge(c1, req, pick(r), v)
    for a in ((0, 1) if conds else ("a",)):
        rec[a] = key_entry1(tree["hs"], pick(a))
    return {"o1": o1, "rec": rec, "visited": req["visited"], "req": req, "tree": tree}


# ---------------------------------------------------------------- the second merge

class KV(NamedTuple):
    """A record whose values differ from its keys (step 7, hint_value.py): keys [B, 3, W] feed fb_k, values [B, 3, W]
    feed fb_v; both through fb_norm, the outcome entry u appended to each."""
    keys: torch.Tensor
    values: torch.Tensor


class HintHeads(nn.Module):
    """The second merge and the two projections of one head set, width W (module docstring)."""

    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        W = width
        self.u_fail = nn.Parameter(torch.randn(W))           # as C1's u (nn.Embedding's N(0, 1))
        self.fb_norm = RMSNorm(W, eps)
        self.fb_q = nn.ModuleList([nn.Linear(2 * W, W, bias=False) for _ in range(2)])
        self.fb_k = nn.ModuleList([nn.Linear(W, W, bias=False) for _ in range(2)])
        self.fb_v = nn.ModuleList([nn.Linear(W, W, bias=False) for _ in range(2)])
        self.null_k = nn.Parameter(torch.zeros(2, W))
        self.gate = nn.Linear(3 * W, W)
        self.w_f = nn.Linear(2 * W, W, bias=False)
        self.p_norm = nn.ModuleList([RMSNorm(W, eps) for _ in range(2)])
        self.p_q = nn.ModuleList([nn.Linear(W, W, bias=False) for _ in range(2)])
        self.p_k = nn.ModuleList([nn.Linear(W, W, bias=False) for _ in range(2)])
        self.empty = nn.Parameter(torch.zeros(2, W))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def heads(self, o1: torch.Tensor, hs) -> tuple:
        """(f [B, 2W], the attention [B, 2, 5]: null, h1, h2, h3, outcome). hs: the record's entries [B, 3, W], keys and
        values alike (the original head, its computation unchanged), or a KV (keys and values apart)."""
        B, W = o1.shape
        u = self.u_fail.expand(B, W)
        if isinstance(hs, KV):
            rec = torch.cat([self.fb_norm(hs.keys.float()), u[:, None]], 1)         # [B, 4, W]
            val = torch.cat([self.fb_norm(hs.values.float()), u[:, None]], 1)
        else:
            rec = torch.cat([self.fb_norm(hs.float()), u[:, None]], 1)              # [B, 4, W]
            val = rec
        qin = torch.cat([_unit(o1), u], -1)
        fs, att = [], []
        for i in range(2):
            q = self.fb_q[i](qin)
            s = torch.cat([(q * self.null_k[i]).sum(-1, keepdim=True), (self.fb_k[i](rec) @ q[..., None])[..., 0]], 1)
            a = (s / math.sqrt(W)).softmax(-1)
            fs.append((a[:, 1:, None] * self.fb_v[i](val)).sum(1))
            att.append(a)
        return torch.cat(fs, -1), torch.stack(att, 1)

    def gate_of(self, o1: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate(torch.cat([_unit(o1), f], -1)))

    def merge(self, o1: torch.Tensor, hs: torch.Tensor, return_attn: bool = False):
        """o'' = o' + g W_f [f1; f2]."""
        f, att = self.heads(o1, hs)
        o2 = o1.float() + self.gate_of(o1, f) * self.w_f(f)
        return (o2, att) if return_attn else o2

    def logits(self, o2: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        """[B, 2, NODE_POOL + 1]: each slot's scores over the node names and empty (last)."""
        out = []
        for s in range(2):
            q = self.p_q[s](self.p_norm[s](o2))
            k = self.p_k[s](torch.cat([E, self.empty[s:s + 1]], 0))
            out.append(q @ k.T / math.sqrt(q.shape[-1]))
        return torch.stack(out, 1)


def collapse(logits: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """[B, 2, 7] log-probabilities of the classes (empty, A, B, A1, A2, B1, B2) from the scores [B, 2, P + 1]
    over the names and empty; nodes [B, 6] the tree's A, B, A1, A2, B1, B2 (tokens). Empty takes every name
    that is no child, and the empty entry."""
    lz = logits.logsumexp(-1, keepdim=True)
    idx = (nodes - FIRST_NODE)[:, None].expand(-1, 2, -1)
    kids = logits.gather(-1, idx) - lz
    rest = logits.scatter(-1, idx, float("-inf")).logsumexp(-1, keepdim=True) - lz
    return torch.cat([rest, kids], -1)


def hint_classes(logits: torch.Tensor, nodes: torch.Tensor) -> tuple:
    """(the argmax hint's class [B, 2], whether the argmax is the empty entry [B, 2])."""
    am = logits.argmax(-1)                                                         # [B, 2]
    hit = (am[..., None] == (nodes - FIRST_NODE)[:, None]).float()                 # [B, 2, 6]
    cls = torch.where(hit.sum(-1) > 0, hit.argmax(-1) + 1, torch.zeros_like(am))
    return cls, am == logits.shape[-1] - 1


def target_mask(arm: str, match: torch.Tensor) -> torch.Tensor:
    """[B, 4] over the leaves (A1, A2, B1, B2): T, the targets consistent with what the arm was given."""
    B = len(match)
    if arm != "main":
        return torch.tensor([0.0, 1, 1, 1], device=match.device).expand(B, 4)
    m = torch.tensor([0.0, 1, 0, 0], device=match.device)
    mm = torch.tensor([0.0, 0, 1, 1], device=match.device)
    return torch.where(match[:, None], m, mm)


def objective(lp: torch.Tensor, table: torch.Tensor, tmask: torch.Tensor) -> torch.Tensor:
    """J [B] = log sum over the 49 pairs of P_f P_d (1/|T|) sum_{t in T} P_W(t | pair); lp [B, 2, 7]."""
    m = (table[None] * tmask[:, None, None]).sum(-1) / tmask.sum(-1)[:, None, None]      # [B, 7, 7]
    return (lp[:, 0, :, None] + lp[:, 1, None, :] + m.log()).flatten(1).logsumexp(-1)


def headset_input(feats: dict, v: str, arm: str, r, a) -> tuple:
    """(o', the record's hop entries) of head set (v, arm) for requirement r and observed type a."""
    return feats["o1"][(v, r if keyed_req(arm) else None)], feats["rec"][a if keyed_obs(arm) else None]


def param_groups(heads: HintHeads, weight_decay: float) -> list:
    no_decay = lambda name, p: p.ndim < 2 or name.startswith(("u_fail", "null_k", "empty"))  # noqa: E731
    named = list(heads.named_parameters())
    return [{"params": [p for nm, p in named if not no_decay(nm, p)], "weight_decay": weight_decay},
            {"params": [p for nm, p in named if no_decay(nm, p)], "weight_decay": 0.0}]


@torch.no_grad()
def wf_scale(heads: HintHeads, o1: torch.Tensor, hs: torch.Tensor) -> dict:
    """W_f multiplied by mean rms(o') / mean rms(g W_f f) over the batch (g doesn't depend on W_f)."""
    def update():
        f, _ = heads.heads(o1, hs)
        return float(rms(o1).mean()), float(rms(heads.gate_of(o1, f) * heads.w_f(f)).mean())
    ro, before = update()
    factor = ro / before
    heads.w_f.weight.mul_(factor)
    return {"factor": factor, "rms_o": ro, "rms_update_before": before, "rms_update_after": update()[1]}


# ---------------------------------------------------------------- scoring

@torch.no_grad()
def features_of_set(model, c1, batch: dict, n: int, isolate, num_targets: int, amp: bool, E, bs: int, dev) -> list:
    """The frozen features of a set of trees, in chunks (kept on the device; reused at every check)."""
    out = []
    for i in range(0, len(batch["tok"]), bs):
        bt = {k: v[i:i + bs].to(dev) for k, v in batch.items()}
        out.append((bt, frozen_features(model, c1, bt, n, isolate, num_targets, amp, E, conds=True)))
    return out


def ridge_probe(x: torch.Tensor, y: torch.Tensor, cand: torch.Tensor, true: torch.Tensor, groups: torch.Tensor,
                lam: float = 1.0) -> float:
    """A ridge map from x [N, D] to the target embeddings y [N, W], fit on even groups and scored on odd: the
    fraction whose map is nearest (cosine) to the true candidate among cand [N, C, W] (true [N] its index)."""
    fit = groups % 2 == 0
    if int(fit.sum()) < 2 or int((~fit).sum()) < 1:
        return None
    x, y, cand = x.double(), y.double(), cand.double()
    mu = x[fit].mean(0)
    xf = x[fit] - mu
    Wm = torch.linalg.solve(xf.T @ xf + lam * torch.eye(x.shape[1], dtype=x.dtype, device=x.device), xf.T @ y[fit])
    pred = F.normalize((x[~fit] - mu) @ Wm, dim=-1)
    c = F.normalize(cand[~fit] if cand.dim() == 3 else cand, dim=-1)
    sc = (c @ pred[..., None])[..., 0] if cand.dim() == 3 else pred @ c.T
    return float((sc.argmax(-1) == true[~fit]).double().mean())


def logistic_probe(x: torch.Tensor, y: torch.Tensor, groups: torch.Tensor, k: int = 2, steps: int = 100,
                   l2: float = 1e-3) -> float:
    """A k-way logistic regression for y from x (standardized on the fit half, LBFGS from zero), fit on even
    groups and scored on odd."""
    fit = groups % 2 == 0
    if int(fit.sum()) < 2 or int((~fit).sum()) < 1:
        return None
    with torch.enable_grad():
        x = x.double()
        mu, sd = x[fit].mean(0), x[fit].std(0).clamp_min(1e-6)
        x = (x - mu) / sd
        Wm = torch.zeros(x.shape[1], k, dtype=torch.float64, device=x.device, requires_grad=True)
        b = torch.zeros(k, dtype=torch.float64, device=x.device, requires_grad=True)
        opt = torch.optim.LBFGS([Wm, b], max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(x[fit] @ Wm + b, y[fit]) + l2 * Wm.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
    with torch.no_grad():
        return float(((x[~fit] @ Wm + b).argmax(-1) == y[~fit]).double().mean())


def per_tree(leafp: torch.Tensor) -> dict:
    """From the retry's leaf probabilities [N, 4 conditions, 4 leaves]: per tree, overall (over the 16
    combinations), retries (over the 12 failures), and the conditions' retry success."""
    pa2 = leafp[..., hd.A2 - hd.A1]
    pb = (leafp[..., hd.B1 - hd.A1] + leafp[..., hd.B2 - hd.A1]) / 2
    match = torch.tensor([r == a for r, a in CONDS], device=leafp.device)
    first = match.float() * 2                                                 # wa = 0: the first attempt, 2 wb
    retry = torch.where(match, 2 * pa2, 4 * pb)                                # summed over the failing combinations
    return {"overall": (first + retry).sum(1) / 16, "retries": retry.sum(1) / 12,
            "match": pa2[:, match].mean(1), "mismatch": pb[:, ~match].mean(1)}


def _ms(x: torch.Tensor) -> dict:
    x = x.double()
    return {"mean": float(x.mean()), "se": float(x.std() / math.sqrt(len(x))) if len(x) > 1 else 0.0} if len(x) else None


def policy_reading(counts: dict, table: np.ndarray) -> dict:
    """The modal pair per condition type (match, mismatch) and its membership in the enumerations, with its
    ablation from the table; counts: {"match"/"mismatch": [7, 7]}."""
    pm = np.unravel_index(int(np.argmax(counts["match"])), (7, 7))
    pmm = np.unravel_index(int(np.argmax(counts["mismatch"])), (7, 7))
    pol = ((int(pm[0]), int(pm[1])), (int(pmm[0]), int(pmm[1])))
    names = lambda p: f"favor {hd.CLASSES[p[0]]}, avoid {hd.CLASSES[p[1]]}"  # noqa: E731
    return {"match": names(pol[0]), "mismatch": names(pol[1]), "pairs": pol,
            "share": [float(np.max(counts["match"]) / max(1, np.sum(counts["match"]))),
                      float(np.max(counts["mismatch"]) / max(1, np.sum(counts["mismatch"])))],
            "optimal": {k: pol in hd.optimal_policies(table, v) for k, v in REACH.items()},
            "table_ablation": [float(x) for x in hd.ablation(table, pol)], "overall": float(hd.overall_of(table, *pol))}


@torch.no_grad()
def score_headset(heads: HintHeads, feats: list, v: str, arm: str, table: torch.Tensor, E: torch.Tensor,
                  probes: bool) -> dict:
    """One head set over a set's features (features_of_set): the scores of the README's scoring list."""
    was = heads.training
    heads.eval()
    rows = {k: [] for k in ("leaf", "exp", "fav_off", "dis_off", "cls", "empty_tok", "vis", "loss", "o2", "att")}
    for bt, fe in feats:
        L, X, C, EX, FO, DO, ET, LS, O2, AT = ([] for _ in range(10))
        for r, a in CONDS:
            o1, hs = headset_input(fe, v, arm, r, a)
            o2, att = heads.merge(o1, hs, return_attn=True)
            lg = heads.logits(o2, E)
            lp = collapse(lg, bt["nodes"])
            cls, et = hint_classes(lg, bt["nodes"])
            match = torch.full((len(o2),), r == a, device=o2.device)
            LS.append(-objective(lp, table, target_mask(arm, match)))
            L.append(table[cls[:, 0], cls[:, 1]])
            EX.append(torch.einsum("bf,bd,fdt->bt", lp[:, 0].exp(), lp[:, 1].exp(), table))
            FO.append(table[torch.zeros_like(cls[:, 0]), cls[:, 1]])
            DO.append(table[cls[:, 0], torch.zeros_like(cls[:, 1])])
            C.append(cls)
            ET.append(et)
            O2.append(o2)
            AT.append(att)
        for k, x in (("leaf", L), ("exp", EX), ("fav_off", FO), ("dis_off", DO), ("cls", C), ("empty_tok", ET),
                     ("loss", LS), ("o2", O2), ("att", AT)):
            rows[k].append(torch.stack(x, 1))
        rows["vis"].append(fe["visited"])
    heads.train(was)
    R = {k: torch.cat(x) for k, x in rows.items() if x}
    vis = R["vis"]
    out = {"n": len(vis), "n_unvisited": int((~vis).sum())}
    pt = {k: per_tree(R[k]) for k in ("leaf", "exp", "fav_off", "dis_off")}
    for k in ("overall", "retries", "match", "mismatch"):
        out[k] = _ms(pt["leaf"][k][vis])
    out["overall_unvisited"] = _ms(pt["leaf"]["overall"][~vis])
    out["expected"] = _ms(pt["exp"]["overall"][vis])
    out["fav_off"], out["dis_off"] = _ms(pt["fav_off"]["overall"][vis]), _ms(pt["dis_off"]["overall"][vis])
    out["loss"] = float(R["loss"][vis].mean()) if bool(vis.any()) else None
    tnp = table.cpu().double().numpy()
    cls = R["cls"][vis].cpu().numpy()                                                    # [N, 4, 2]
    is_match = [r == a for r, a in CONDS]
    acc = np.array([[hd.acceptable(tnp, tuple(cls[i, c]), is_match[c]) for c in range(4)] for i in range(len(cls))])
    out["matched_groups"] = float(acc.all(1).mean()) if len(acc) else None
    out["acceptable_by_condition"] = acc.mean(0).tolist() if len(acc) else None
    counts = {"match": np.zeros((7, 7), dtype=int), "mismatch": np.zeros((7, 7), dtype=int)}
    for c in range(4):
        np.add.at(counts["match" if is_match[c] else "mismatch"], (cls[:, c, 0], cls[:, c, 1]), 1)
    out["hint_counts"] = {k: c.tolist() for k, c in counts.items()}
    opt = {k: (set(hd.optimal_pairs(tnp, True, s)), set(hd.optimal_pairs(tnp, False, s))) for k, s in REACH.items()}
    out["trees_optimal"] = {k: float(np.mean([all(tuple(cls[i, c]) in o[0 if is_match[c] else 1] for c in range(4))
                                             for i in range(len(cls))])) if len(cls) else None for k, o in opt.items()}
    out["policy"] = policy_reading(counts, tnp) if len(cls) else None
    flat = cls.reshape(-1)
    out["names"] = {nm: float((flat == hd.CLASSES.index(nm)).mean()) if len(flat) else None for nm in ("A2", "B", "B1", "B2")}
    out["empty_entry"] = float(R["empty_tok"][vis].float().mean()) if bool(vis.any()) else None
    att = R["att"][vis]                                                                  # [N, 4, 2, 5]
    out["attention"] = att.mean((0, 1)).tolist() if len(att) else None
    if probes:
        out["probes"] = probe_scores(R["o2"], feats, E)
    return out


def probe_scores(o2: torch.Tensor, feats: list, E: torch.Tensor) -> dict:
    """Probes on o'' [N, 4, W] (all four conditions; fit on even trees, scored on odd): the match (2-way logistic);
    A and A1 (ridge into the embeddings; the nearest among the tree's seven nodes, and among all names); the
    floor on o' is computed in score_run."""
    nodes = torch.cat([bt["nodes"] for bt, _ in feats])
    x = torch.cat([bt["x"] for bt, _ in feats])
    N = len(nodes)
    g = torch.arange(N, device=o2.device)[:, None].expand(N, 4).reshape(-1)
    X = o2.reshape(N * 4, -1)
    match = torch.tensor([int(r == a) for r, a in CONDS], device=o2.device).repeat(N)
    seven = torch.cat([x[:, None], nodes], 1)                                            # X, A, B, A1, A2, B1, B2
    cand7 = E[seven - FIRST_NODE].repeat_interleave(4, 0)
    out = {"match": logistic_probe(X, match, g)}
    for nm, col in (("A", 0), ("A1", 2)):
        tgt = nodes[:, col].repeat_interleave(4)
        out[nm] = ridge_probe(X, E[tgt - FIRST_NODE], cand7, torch.full_like(tgt, 1 + col), g)
        out[nm + "_all"] = ridge_probe(X, E[tgt - FIRST_NODE], E, tgt - FIRST_NODE, g)
    return out


@torch.no_grad()
def set_checks(model, c1, feats: list, E: torch.Tensor) -> dict:
    """The identity check (h1 decodes A, h3 decodes A1; iteration 2's mass on A1, A2 and elsewhere), the
    requirement's visit rate, C1's readout on o' (the required type among the two), and the probes' floor
    (o') and ceiling (h1 for A, h3 for A1)."""
    rows = {k: [] for k in ("h1", "h3", "p_a1", "p_a2", "vis", "c1_c1", "c1_oracle")}
    o1s, h1, h3, nodes, xs = [], [], [], [], []
    for bt, fe in feats:
        tr, nd = fe["tree"], bt["nodes"]
        rows["h1"].append(tr["dec"][:, 0] == nd[:, 0])
        rows["h3"].append(tr["dec"][:, 2] == nd[:, 2])
        rows["p_a1"].append(tr["p2"].gather(1, (nd[:, 2:3] - FIRST_NODE))[:, 0])
        rows["p_a2"].append(tr["p2"].gather(1, (nd[:, 3:4] - FIRST_NODE))[:, 0])
        rows["vis"].append(fe["visited"])
        cand = E[bt["types"] - FIRST_NODE]
        for v in VARIANTS:
            ok = [c1.readout(fe["o1"][(v, r)], cand).argmax(-1) == r for r in (0, 1)]
            rows[f"c1_{v}"].append(torch.stack(ok, 1).float().mean(1))
        o1s.append(torch.stack([fe["o1"][("c1", r)] for r, _ in CONDS], 1))
        h1.append(tr["hs"][:, 0])
        h3.append(tr["hs"][:, 2])
        nodes.append(nd)
        xs.append(bt["x"])
    R = {k: torch.cat(v).float() for k, v in rows.items()}
    vis = R["vis"].bool()
    out = {"h1_decodes_A": float(R["h1"].mean()), "h3_decodes_A1": float(R["h3"].mean()),
           "h2_on_A1": float(R["p_a1"].mean()), "h2_on_A2": float(R["p_a2"].mean()),
           "h2_elsewhere": float(1 - R["p_a1"].mean() - R["p_a2"].mean()), "visit_rate": float(vis.float().mean()),
           "c1_readout": {v: float(R[f"c1_{v}"][vis].mean()) if bool(vis.any()) else None for v in VARIANTS}}
    nodes, x = torch.cat(nodes), torch.cat(xs)
    N = len(nodes)
    g = torch.arange(N, device=nodes.device)
    seven = E[torch.cat([x[:, None], nodes], 1) - FIRST_NODE]
    o1 = torch.cat(o1s)
    out["probe_floor_A_on_o1"] = ridge_probe(o1.reshape(N * 4, -1), E[nodes[:, 0] - FIRST_NODE].repeat_interleave(4, 0),
                                             seven.repeat_interleave(4, 0), torch.ones(N * 4, dtype=torch.long,
                                                                                      device=nodes.device),
                                             g.repeat_interleave(4))
    out["probe_ceiling_A_on_h1"] = ridge_probe(torch.cat(h1), E[nodes[:, 0] - FIRST_NODE], seven,
                                               torch.ones(N, dtype=torch.long, device=nodes.device), g)
    out["probe_ceiling_A1_on_h3"] = ridge_probe(torch.cat(h3), E[nodes[:, 2] - FIRST_NODE], seven,
                                                torch.full((N,), 3, dtype=torch.long, device=nodes.device), g)
    return out


def run_case(s: dict) -> dict:
    ov, mg = (s["overall"] or {}).get("mean"), s["matched_groups"]
    ok = ov is not None and mg is not None and ov >= LINE - EPS and mg >= MATCHED_LINE - EPS
    return {"case": "pass" if ok else "fail", "criterion": f"overall >= {LINE} and matched groups >= {MATCHED_LINE}"}


# ---------------------------------------------------------------- training

def lr_at(step: int, cfg: HintConfig) -> float:
    return cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)


def train(cfg: HintConfig, stop_after: int = None) -> dict:
    """Train (or resume) the 8 head sets of one (policy, seed); returns result.json's content. stop_after: save
    and return at this step (an interruption, in tests)."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    c1 = load_c1(cfg.c1, model, cfg.walker, device, cfg.c1_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E = name_embeddings(model)
    W = model.config.width
    table = torch.tensor(hd.retry_table(cfg.policy), dtype=torch.float32, device=device)
    heads, opts = {}, {}
    for v, a in HEADSETS:
        torch.manual_seed(cfg.seed)
        heads[(v, a)] = HintHeads(W).to(device)
        opts[(v, a)] = torch.optim.AdamW(param_groups(heads[(v, a)], cfg.weight_decay), lr=cfg.lr,
                                         betas=(cfg.beta1, cfg.beta2))
    num_params = sum(p.numel() for p in heads[HEADSETS[0]].parameters())
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    check_set = None

    def batch0():
        return {k: x.to(device) for k, x in hd.episode_batch("train", cfg.seed, 0, cfg.batch_size, edges, nt,
                                                             policy=cfg.policy, failure_only=True).items()}
    if not bench and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        for k in HEADSETS:
            heads[k].load_state_dict(ck["heads"][hs_name(*k)])
            opts[k].load_state_dict(ck["optimizer"][hs_name(*k)])
        step = ck["step"]
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    else:
        b0 = batch0()
        f0 = frozen_features(model, c1, b0, n, isolate, nt, amp, E, conds=False)
        wf = {hs_name(v, a): wf_scale(heads[(v, a)], *headset_input(f0, v, a, "r", "a")) for v, a in HEADSETS}
        print("W_f at o''s scale (the step-0 batch): " + ", ".join(f"{k} {x['factor']:.2f}" for k, x in wf.items()),
              flush=True)
        if not bench:
            os.makedirs(cfg.run_dir, exist_ok=True)
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"hint_pilot": dataclasses.asdict(cfg), "walker_step": wstep, "n_max": n,
                           "num_params": num_params, "wf_scale": wf}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: policy {cfg.policy}, {len(HEADSETS)} head sets of {num_params:,} parameters; "
          f"walker {cfg.walker} (step {wstep}), C1 {cfg.c1} (frozen), n_max {n}", flush=True)

    def save():
        if bench:
            return
        ck = {"heads": {hs_name(*k): heads[k].state_dict() for k in HEADSETS},
              "optimizer": {hs_name(*k): opts[k].state_dict() for k in HEADSETS}, "step": step,
              "config": dataclasses.asdict(cfg), "walker_step": wstep}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    def check(at: int):
        nonlocal check_set
        if check_set is None:
            b = hd.episode_set(EVAL_SEED, cfg.check_trees, edges, nt, cfg.policy)
            check_set = features_of_set(model, c1, b, n, isolate, nt, amp, E, cfg.eval_bs, device)
        row = {"step": at, "check": {hs_name(v, a): _check_summary(score_headset(heads[(v, a)], check_set, v, a, table,
                                                                                  E, False)) for v, a in HEADSETS}}
        if at == 0:
            row["identity"] = set_checks(model, c1, check_set, E)
            i = row["identity"]
            print(f"step 0: identity h1 -> A {_f(i['h1_decodes_A'])}, h3 -> A1 {_f(i['h3_decodes_A1'])} (h2 on A1 "
                  f"{_f(i['h2_on_A1'])}, A2 {_f(i['h2_on_A2'])}); visit rate {_f(i['visit_rate'])}; C1's readout "
                  f"{_f(i['c1_readout']['c1'])}", flush=True)
        log(row)
        print(f"step {at}: " + " ".join(f"{k} {_f(x['overall'])}/{_f(x['matched_groups'], 2)}"
                                        for k, x in row["check"].items()), flush=True)

    if not bench and step == 0:
        check(0)
    loader = DataLoader(hd.EpisodeStream(cfg.seed, cfg.batch_size, step, edges, nt, cfg.policy), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses = {k: [] for k in HEADSETS}
    times = []
    for h in heads.values():
        h.train()
    total = cfg.bench_steps if bench else cfg.steps
    while step < total:
        t0 = time.time()
        bt = {k: x.to(device, non_blocking=True) for k, x in next(it).items()}
        fe = frozen_features(model, c1, bt, n, isolate, nt, amp, E, conds=False)
        lab = fe["visited"].float()
        match = bt["r"] == bt["a"]
        for (v, a) in HEADSETS:
            for g in opts[(v, a)].param_groups:
                g["lr"] = lr_at(step, cfg)
            h = heads[(v, a)]
            o1, hs = headset_input(fe, v, a, "r", "a")
            lp = collapse(h.logits(h.merge(o1, hs), E), bt["nodes"])
            J = objective(lp, table, target_mask(a, match))
            loss = -(J * lab).sum() / lab.sum().clamp(min=1)
            opts[(v, a)].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), cfg.grad_clip)
            opts[(v, a)].step()
            losses[(v, a)].append(loss.item())
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": {hs_name(*k): statistics.mean(x) for k, x in losses.items()},
                 "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses = {k: [] for k in HEADSETS}
            times = []
        if step % cfg.check_interval == 0:
            check(step)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {step} steps, policy {cfg.policy}, 8 head sets, median step {ms:.1f} ms over the last "
              f"{len(half)}; batch {cfg.batch_size}", flush=True)
        return {"step_ms": ms}
    save()
    res = {"run": cfg.run_name, "kind": "train", "policy": cfg.policy, "seed": cfg.seed, "walker": cfg.walker,
           "c1": cfg.c1, "walker_step": wstep, "status": "completed", "end_step": step, "num_params": num_params,
           "n_max": n, **score_run(model, c1, heads, cfg, n, isolate, nt, amp, E, table, edges, device)}
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    res["checks"] = [{"step": r["step"], **r["check"]} for r in rows if "check" in r]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


def _check_summary(s: dict) -> dict:
    return {"overall": (s["overall"] or {}).get("mean"), "matched_groups": s["matched_groups"], "loss": s["loss"],
            "expected": (s["expected"] or {}).get("mean")}


def score_run(model, c1, heads: dict, cfg: HintConfig, n, isolate, nt, amp, E, table, edges, device) -> dict:
    """The final weights on score_trees held-out trees (trained types) and as many with held-out types."""
    out = {"score": {}, "held_out": {}}
    for key, held in (("score", False), ("held_out", True)):
        b = hd.episode_set(cfg.score_seed, cfg.score_trees, edges, nt, cfg.policy, held_out=held)
        feats = features_of_set(model, c1, b, n, isolate, nt, amp, E, cfg.eval_bs, device)
        for v, a in HEADSETS:
            s = score_headset(heads[(v, a)], feats, v, a, table, E, probes=not held)
            out[key][hs_name(v, a)] = {**s, **run_case(s)} if not held else s
        if not held:
            out["identity"] = set_checks(model, c1, feats, E)
    return out


# ---------------------------------------------------------------- the report

def print_run(r: dict) -> None:
    i = r["identity"]
    print(f"\n{r['run']}: policy {r['policy']}, seed {r['seed']}, {r['end_step']} steps. Identity: h1 -> A "
          f"{_f(i['h1_decodes_A'])}, h3 -> A1 {_f(i['h3_decodes_A1'])} (h2 on A1 {_f(i['h2_on_A1'])}, on A2 "
          f"{_f(i['h2_on_A2'])}, elsewhere {_f(i['h2_elsewhere'])}); the requirement's visit rate {_f(i['visit_rate'])}; "
          f"C1's readout on o' (the required type of two): C1's merge {_f(i['c1_readout']['c1'])}, the oracle "
          f"{_f(i['c1_readout']['oracle'])}; probes: A on o' {_f(i['probe_floor_A_on_o1'])}, A on h1 "
          f"{_f(i['probe_ceiling_A_on_h1'])}, A1 on h3 {_f(i['probe_ceiling_A1_on_h3'])}")
    print("| head set | overall (≥ 0.70) | matched groups (≥ 0.90) | retries | match / mismatch | expected | favorite "
          "off / disfavorite off | held-out types | policy (match; mismatch) | optimal: all / A2 / A, A1 | probes: match, "
          "A, A1 (A, A1 of all) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, s in r["score"].items():
        p, pr, ho = s["policy"], s.get("probes", {}), r["held_out"][k]
        m = lambda d: _f((d or {}).get("mean"))  # noqa: E731
        opt = "/".join("yes" if p["optimal"][x] else "no" for x in REACH) if p else "–"
        print(f"| {k} | {m(s['overall'])} ± {_f((s['overall'] or {}).get('se'))} | {_f(s['matched_groups'])} | "
              f"{m(s['retries'])} | {m(s['match'])} / {m(s['mismatch'])} | {m(s['expected'])} | {m(s['fav_off'])} / "
              f"{m(s['dis_off'])} | {m(ho['overall'])} | {p['match'] if p else '–'}; {p['mismatch'] if p else '–'} | "
              f"{opt} | {_f(pr.get('match'))}, {_f(pr.get('A'))}, {_f(pr.get('A1'))} ({_f(pr.get('A_all'))}, "
              f"{_f(pr.get('A1_all'))}) |")


def _diff(x, y):
    return None if x is None or y is None else x - y


def _seeds(runs, policy, key, fn):
    return [fn(r["score"][key], r["held_out"][key], r) for r in sorted(runs, key=lambda r: r["seed"]) if r["policy"] == policy]


def compare(runs: list) -> dict:
    """Per walker: the criterion per variant, the controls against 0.50, C1's merge against the oracle, held-out
    types, the identity check, the ablation of a record-reachable learned policy against the prediction."""
    out = {}
    for pol in hd.POLICIES:
        rs = [r for r in runs if r["policy"] == pol]
        if not rs:
            continue
        o = {"seeds": [r["seed"] for r in sorted(rs, key=lambda r: r["seed"])]}
        mean = lambda s: (s["overall"] or {}).get("mean")  # noqa: E731
        for v in VARIANTS:
            k = hs_name(v, "main")
            passes = sum(r["score"][k]["case"] == "pass" for r in rs)
            o[f"{v}_main_passes"] = passes
            o[f"{v}_criterion"] = "holds" if passes >= SEEDS_NEEDED else "doesn't hold"
        o["controls"] = {hs_name(v, a): _seeds(rs, pol, hs_name(v, a), lambda s, h, r: mean(s))
                         for v in VARIANTS for a in ARMS if a != "main"}
        o["controls_near_half"] = all(x is not None and abs(x - 0.5) <= NEAR + EPS
                                      for xs in o["controls"].values() for x in xs)
        o["controls_above_half"] = [k for k, xs in o["controls"].items() if sum(x is not None and x > 0.5 + NEAR for x in xs) >= SEEDS_NEEDED]
        o["c1_minus_oracle"] = [_diff(mean(r["score"]["c1_main"]), mean(r["score"]["oracle_main"])) for r in rs]
        o["c1_near_oracle"] = all(x is not None and abs(x) <= NEAR + EPS for x in o["c1_minus_oracle"])
        o["held_out_minus_trained"] = {v: _seeds(rs, pol, hs_name(v, "main"), lambda s, h, r: _diff(mean(h), mean(s)))
                                       for v in VARIANTS}
        o["held_out_near"] = all(x is not None and abs(x) <= NEAR + EPS
                                 for xs in o["held_out_minus_trained"].values() for x in xs)
        o["identity"] = [(r["identity"]["h1_decodes_A"], r["identity"]["h3_decodes_A1"]) for r in rs]
        o["identity_passes"] = all(a >= 0.98 - EPS and b >= 0.98 - EPS for a, b in o["identity"])
        fav, dis = PREDICTED_ABLATION[pol]
        abl = []
        for r in rs:
            for v in VARIANTS:
                s = r["score"][hs_name(v, "main")]
                p = s["policy"]
                if p and p["optimal"]["empty, A, A1"] and s["fav_off"] and s["dis_off"]:
                    f_, d_ = s["fav_off"]["mean"], s["dis_off"]["mean"]
                    abl.append({"run": r["run"], "variant": v, "fav_off": f_, "dis_off": d_,
                                "met": any(abs(f_ - x) <= NEAR for x in fav) and any(abs(d_ - x) <= NEAR for x in dis)})
        o["ablation_record_reachable"] = abl
        out[pol] = o
    return out


def _sf(x):
    return "–" if x is None else f"{x:+.3f}"


def report(run_dirs: list) -> dict:
    runs = []
    for d in run_dirs:
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            print(f"{d}: no result.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    for r in sorted(runs, key=lambda r: (r["policy"], r["seed"])):
        print_run(r)
    c = compare(runs)
    for pol, o in c.items():
        print(f"\n**{pol} walker** (seeds {o['seeds']}):")
        for v in VARIANTS:
            print(f"- {v}: main passes in {o[f'{v}_main_passes']} of {len(o['seeds'])}: the criterion {o[f'{v}_criterion']}")
        print("- controls' overall (prediction: within 0.02 of 0.50): " + "; ".join(
            f"{k} {' / '.join(_f(x) for x in xs)}" for k, xs in o["controls"].items())
              + f" — {'met' if o['controls_near_half'] else 'missed'}"
              + (f"; reliably above 0.50 (check for leakage): {', '.join(o['controls_above_half'])}"
                 if o["controls_above_half"] else ""))
        print("- C1's merge minus the oracle, main's overall (prediction: within 0.02): "
              + " / ".join(_sf(x) for x in o["c1_minus_oracle"]) + f" — {'met' if o['c1_near_oracle'] else 'missed'}")
        print("- held-out minus trained types, main's overall (prediction: within 0.02): " + "; ".join(
            f"{v} " + " / ".join(_sf(x) for x in xs) for v, xs in o["held_out_minus_trained"].items())
              + f" — {'met' if o['held_out_near'] else 'missed'}")
        print("- the identity check, h1 -> A and h3 -> A1 (prediction: ≥ 0.98): " + "; ".join(
            f"{_f(a)}, {_f(b)}" for a, b in o["identity"]) + f" — {'met' if o['identity_passes'] else 'missed'}")
        fav, dis = PREDICTED_ABLATION[pol]
        ab = o["ablation_record_reachable"]
        print(f"- slot ablation of main's record-reachable policies (prediction: favorite off "
              f"{' or '.join(_f(x) for x in fav)}, disfavorite off {' or '.join(_f(x) for x in dis)}): "
              + ("; ".join(f"{x['run']} {x['variant']} {_f(x['fav_off'])} / {_f(x['dis_off'])}"
                           f" ({'met' if x['met'] else 'missed'})" for x in ab) if ab else "no main head set learned one"))
    return c


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    for f in dataclasses.fields(HintConfig):
        if f.type in ("int", int):
            p.add_argument(f"--{f.name}", type=int, default=f.default)
        elif f.type in ("float", float):
            p.add_argument(f"--{f.name}", type=float, default=f.default)
        else:
            p.add_argument(f"--{f.name}", type=str, default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    cfg = HintConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(HintConfig)})
    train(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
