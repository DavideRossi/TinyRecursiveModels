"""The hintable walker, step 4: learned named hints with the learned walker (docs/Hintable_walker_proposal.md, step 4,
the reference; looped_lm/extrap/README.md, "Hintable walker, step 4", the decisions, the rule's revision, the
criterion and the predictions).

    python -m looped_lm.extrap.hint_learned --mode pool --hint_walker checkpoints/extrap/blrW_long_s0 --seed 0 \
        --run_name blrLpool_s0                                    (the pool, once per walker; shared by its replicates)
    python -m looped_lm.extrap.hint_learned --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \
        --hint_walker checkpoints/extrap/blrW_long_s0 --pool checkpoints/extrap/blrLpool_s0 --seed 0 --replicate 0 \
        --run_name blrL_s0_r0
    python -m looped_lm.extrap.hint_learned --walker ... --c1 ... --hint_walker ... --seed 0 --bench_steps 50
                                                                   (the retry tables and the step time; nothing written)
    python -m looped_lm.extrap.hint_learned --ceilings checkpoints/extrap/blrW_long_s0 [...]   (CPU; pairs_outcomes.json)
    python -m looped_lm.extrap.hint_learned --report RUN_DIR [RUN_DIR ...]
    python -m looped_lm.extrap.hint_learned --diagnose RUN_DIR [RUN_DIR ...]
                       (the diagnostic on the final weights, diag.json per run; printed from diag.json when present)
    python -m looped_lm.extrap.hint_learned --precheck RUN_DIR [RUN_DIR ...]
                       (the favorite replaced, the learned disfavorite kept: expected scores, precheck.json per run)

The pilot's head (hint_pilot: the stage A walker and C1's merge frozen, the second merge and the two projections
trained; the pilot's 8 head sets, {oracle, c1} x {main, req_off, obs_off, both_off}; its schedule, AdamW, clipping), with
the learned walker (a hint_walker run, frozen) doing the retry:
- The learned walker's first attempt (its greedy walk from X with empty hints, hint_walker.first_attempt) defines A and
  A1 (B the other child of X, A2 the other child of A, B1 and B2 B's children in edge order); the record is the stage A
  walker teacher-forced along X > A > A1 with the query naming that A. A tree whose first walk is invalid has no record:
  out of the loss; in the scores, a failure of all 16 combinations.
- P_W from the greedy retry under the harness mapping (a name that is no child of the tree's six, X among them, is
  empty): for each of the 49 class pairs, 1 for the leaf the retry reaches when its whole path is keep (X > A > A2) or
  revise (X > B > B1 or B2), else 0 (hint_walker.classify; revise put on B1: the objective and the scores average B1
  and B2). J = log sum_pairs P_f P_d mean_{t in T} P_W(t | pair), T by the arm as the pilot's; a failure where no pair
  reaches T has no finite J for any head: out of the loss, counted.
- Without the mapping (two more head sets, oracle main and C1 main, reported, not read): 8 classes, the outside class O
  (all names but the tree's six, X and the empty entry) standing on one outside name per tree (hint_pairs.outside_name,
  fixed per pool tree); the empty class the empty entry and X; the 64 pairs' greedy retries.
- The pool: the first pool_size episodes of the pilot's training stream for the seed (hint_data, failures), the walker's
  first attempt and its retries under the 49 + 15 pairs computed once (exact: the greedy retry depends only on the tree
  and the pair); training draws batches from it, a permutation per epoch seeded by the replicate's head seed.
- Replicates: head seed seed + 100 replicate (replicate 0 the pilot's initialization: torch.manual_seed(seed), then W_f
  scaled on the run's step-0 batch with each head set's input, as the pilot did on its own).

Checks on check_trees trees (at the start, after first_check steps and every check_interval): per head set the scores
under the mapping (overall, retries, match and mismatch, matched groups, favorite and disfavorite off, the class each
slot names per condition), whether it has left the no-match plateau (the fraction of matched failures whose retry keeps plus the
fraction of mismatched ones whose retry revises >= 1.5: a head whose hints don't depend on the match reaches at most
max over pairs of keep + revise, <= 0.997 on step 4's walkers),
the fraction of steps clipped, check 1's quantities (p_A per kind) on per-tree tables; every probe_interval (and at the
start) the staged probes (hint_merge.merge_report: A, A1 and A2 per kind, the RMS, the attention split) of the main head
sets. The final weights on score_trees trees (and as many with held-out types): the same, the criterion (overall >=
0.70 and matched groups >= 0.90, an invalid first walk counted as a failure), and every head set's argmax hints run
through the walker without the mapping.
"""
import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..dataset_generation.vocab import NODE_POOL
from .data import EVAL_SEED, isolation
from .exclusion import _f, load_walker
from .retention_data import FIRST_NODE, collate
from . import hint_data as hd
from . import hint_favorite as hfv
from . import hint_forest as hf
from . import hint_merge as hm
from . import hint_pairs as hpr
from . import hint_pilot as hp
from . import hint_walker as hw

MODES = ("train", "pool")
UNASSISTED = (("oracle", "main"), ("c1", "main"))
HEADSETS = [(v, a, False) for v, a in hp.HEADSETS] + [(v, a, True) for v, a in UNASSISTED]
READ = ("oracle_main", "c1_main")
PROBED = ("oracle_main", "c1_main", "oracle_main_unassisted", "c1_main_unassisted")
CONTROLS = tuple(hp.hs_name(v, a) for v, a in hp.HEADSETS if a != "main")
REPLICATE_OFFSET, REPLICATES, REPLICATES_NEEDED, SEEDS_NEEDED = 100, 3, 2, 2
POOL_SIZE = 262144
PERM_NS = 7611
NODE_KEYS = ("A", "B", "A1", "A2", "B1", "B2")
KEEP, REVISE = 1, 2                                         # the path codes; 0 other
PROBE_TARGETS = {"A": 0, "A1": 2, "A2": 3}                  # columns of the tree's nodes (A, B, A1, A2, B1, B2)
LINE, MATCHED_LINE = hp.LINE, hp.MATCHED_LINE
LEARNED_SUM = 1.5
LEARN_BY, NO_MATCH_BY = 2000, 3000
NAMES_A_BELOW, A_CHANCE, RMS_RATIO_BELOW, FAV_DROP_MAX, NEAR = 0.10, 0.2, 0.25, 0.01, 0.02
RISE_BY = 1000
CEILING_MATCHED = 0.92
EPS = 1e-9
P64 = [(f, d) for f in hpr.CLASSES8 for d in hpr.CLASSES8]
_I49 = [hpr.PAIRS.index(p) if p in hpr.PAIRS else -1 for p in P64]
_I15 = [hpr.EXTRA_PAIRS.index(p) if p in hpr.EXTRA_PAIRS else -1 for p in P64]


def hs_name(v: str, a: str, unassisted: bool = False) -> str:
    return hp.hs_name(v, a) + ("_unassisted" if unassisted else "")


NAMES = [hs_name(*k) for k in HEADSETS]


@dataclasses.dataclass
class LearnedConfig:
    mode: str = "train"
    walker: str = ""
    c1: str = ""
    hint_walker: str = ""
    pool: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    seed: int = 0
    replicate: int = 0
    walker_step: int = 0
    c1_step: int = hp.C1_STEPS
    pool_size: int = POOL_SIZE
    pool_bs: int = 1024
    steps: int = 10000
    batch_size: int = 128
    lr: float = 1e-3
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    first_check: int = 100
    check_interval: int = 500
    probe_interval: int = 1000
    check_trees: int = 1000
    score_trees: int = 2000
    score_seed: int = hp.SCORE_SEED
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0
    eval_bs: int = 256
    walker_bs: int = 64
    require_gpu: str = "L40S"

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    @property
    def head_seed(self) -> int:
        return self.seed + REPLICATE_OFFSET * self.replicate

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not self.hint_walker:
            raise ValueError("--hint_walker is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.mode == "pool":
            if self.pool_size < 1 or self.pool_bs < 1 or self.pool_size % self.pool_bs:
                raise ValueError(f"pool_size ({self.pool_size}) must be a positive multiple of pool_bs ({self.pool_bs})")
            return
        if not self.walker or not self.c1:
            raise ValueError("--walker and --c1 are required")
        if not self.pool and not self.bench_steps:
            raise ValueError("--pool is required (a pool run's directory)")
        if not 0 <= self.replicate < REPLICATES:
            raise ValueError(f"replicate must be in 0 ... {REPLICATES - 1}, got {self.replicate}")
        if self.score_seed == EVAL_SEED:
            raise ValueError(f"score_seed and the checks' seed {EVAL_SEED} must differ")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval ({self.check_interval})")
        if self.probe_interval < 1 or self.probe_interval % self.check_interval:
            raise ValueError(f"probe_interval ({self.probe_interval}) must be a multiple of check_interval")
        if not 0 < self.first_check < self.check_interval:
            raise ValueError(f"first_check ({self.first_check}) must lie between 0 and check_interval")


def device_of(cfg: LearnedConfig) -> tuple:
    """(device, its name); refused unless the name contains require_gpu (empty: any device)."""
    dev = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    if cfg.require_gpu and cfg.require_gpu not in name:
        raise RuntimeError(f"this job needs a {cfg.require_gpu} GPU (README, step 4); it has {name}")
    return dev, name


# ---------------------------------------------------------------- the learned walker's retries

def load_hint_walker(run_dir: str, device) -> tuple:
    """(model, n_max, isolate_targets, train config, data, the run's config) of a completed hint_walker run, frozen."""
    ckpt_path = os.path.join(run_dir, "ckpt_latest.pt")
    for p in (os.path.join(run_dir, "config.json"), os.path.join(run_dir, "result.json"), ckpt_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: missing (a completed hint_walker run is needed)")
    with open(os.path.join(run_dir, "config.json")) as f:
        conf = json.load(f)
    with open(os.path.join(run_dir, "result.json")) as f:
        res = json.load(f)
    cfg = conf["hint_walker"]
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if ck["step"] != cfg["steps"] or ck["step"] != res["end_step"]:
        raise ValueError(f"{ckpt_path}: step {ck['step']}, the run's final step is {res['end_step']}")
    model, t, data, n, _ = hw.build_model(cfg["init"], device, cfg["seed"], conf["walker_step"])
    model.load_state_dict(ck["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, n, isolation(t) == "targets", t, data, conf


def walks(wm, prompt: torch.Tensor, queries: torch.Tensor, n: int, iso: bool, amp: bool, bs: int, dev) -> np.ndarray:
    """[N, Q, n] greedy decodes, hint_pairs.CHUNK queries to a prompt (as hint_pairs.pair_walks)."""
    return np.concatenate([hw.greedy_walks(wm, prompt, queries[:, i:i + hpr.CHUNK], n, iso, amp, bs, dev)
                           for i in range(0, queries.shape[1], hpr.CHUNK)], 1)


def classify_codes(dec, x: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """[N, Q] int8 path codes of decodes dec [N, Q, n] (tokens) from X x [N] on trees with nodes [N, 6] (A, B, A1, A2, B1,
    B2): KEEP (X > A > A2, halted), REVISE (X > B > B1 or B2, halted), 0 other; hint_walker.classify on these trees."""
    d = torch.as_tensor(np.asarray(dec)).long()
    x = x.long().cpu()[:, None]
    A, B, _, A2, B1, B2 = (nodes.long().cpu()[:, i, None] for i in range(6))
    at = lambda k: d[..., k]  # noqa: E731
    start = at(0) == x
    keep = start & (at(1) == A) & (at(2) == A2) & (at(3) == A2)
    rev = start & (at(1) == B) & (((at(2) == B1) & (at(3) == B1)) | ((at(2) == B2) & (at(3) == B2)))
    return (keep.to(torch.int8) * KEEP + rev.to(torch.int8) * REVISE)


def walker_tables(wm, trees: dict, n: int, iso: bool, amp: bool, bs: int, dev, offset: int = 0) -> dict:
    """The learned walker on trees (hint_data episodes, index offset + i): {valid [N] bool, nodes [N, 6] (the walker's
    A, B, A1, A2, B1, B2; the episode's own for an invalid first walk), codes [N, 49] int8, extra [N, 15] int8 (the
    outside class's pairs), outside [N] (the outside name)}."""
    prompt, sts, labels, _ = hw.first_attempt(wm, trees, n, iso, amp, bs, dev)
    N = len(labels)
    valid = torch.tensor([lab is not None for lab in labels], dtype=torch.bool)
    nodes = trees["nodes"].clone().long()
    for i, lab in enumerate(labels):
        if lab is not None:
            nodes[i] = torch.tensor([lab[k] for k in NODE_KEYS])
    xs = trees["x"].long()
    q = torch.tensor([hpr.pair_queries(lab, int(xs[i])) for i, lab in enumerate(labels)])
    outside = torch.tensor([hpr.outside_name(sts[i], offset + i) for i in range(N)])
    qx = torch.tensor([hpr.extra_queries(lab, int(xs[i]), int(outside[i])) for i, lab in enumerate(labels)])
    dec = walks(wm, prompt, torch.cat([q, qx], 1), n, iso, amp, bs, dev)
    codes = classify_codes(dec, xs, nodes)
    codes[~valid] = 0
    return {"valid": valid, "nodes": nodes, "codes": codes[:, :49].contiguous(), "extra": codes[:, 49:].contiguous(),
            "outside": outside}


def _onehot(c: torch.Tensor) -> torch.Tensor:
    """[..., 4] the leaf reached (A1, A2, B1, B2) from path codes: keep on A2, revise on B1, other nowhere."""
    t = torch.zeros(*c.shape, 4)
    t[..., hd.A2 - hd.A1] = (c == KEEP).float()
    t[..., hd.B1 - hd.A1] = (c == REVISE).float()
    return t


def tables7(codes: torch.Tensor) -> torch.Tensor:
    """[N, 7, 7, 4] P_W over the leaves (A1, A2, B1, B2) per class pair from the 49 codes."""
    return _onehot(codes).reshape(len(codes), 7, 7, 4)


def tables8(codes: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
    """[N, 8, 8, 4] with the outside class (hint_pairs.CLASSES8), from the 49 and the 15 codes."""
    c = torch.stack([codes[:, i] if i >= 0 else extra[:, j] for i, j in zip(_I49, _I15)], 1)
    return _onehot(c).reshape(len(c), 8, 8, 4)


def relabel(bt: dict, nodes: torch.Tensor, valid: torch.Tensor) -> dict:
    """The batch with the walker's labels (nodes, path, the query's A); an invalid first walk keeps the episode's."""
    if not bool((bt["tok"][:, -2] == bt["nodes"][:, 0]).all()):
        raise ValueError("the query's A must be the token before the last")
    nodes = torch.where(valid[:, None], nodes.to(bt["nodes"]), bt["nodes"])
    tok = bt["tok"].clone()
    tok[:, -2] = nodes[:, 0]
    return {**bt, "tok": tok, "nodes": nodes, "path": nodes[:, [0, 2]].contiguous(), "walker_valid": valid}


def labeled_set(wm, trees: dict, n: int, iso: bool, amp: bool, bs: int, dev) -> tuple:
    """(the trees with a valid first walk, relabeled, with table7 and table8; the number of invalid ones; the walker's
    tables)."""
    wt = walker_tables(wm, trees, n, iso, amp, bs, dev)
    b = relabel(trees, wt["nodes"], wt["valid"])
    b["table7"], b["table8"] = tables7(wt["codes"]), tables8(wt["codes"], wt["extra"])
    keep = wt["valid"]
    return {k: v[keep] for k, v in b.items()}, int((~keep).sum()), wt


# ---------------------------------------------------------------- the head's side

def collapse8(logits: torch.Tensor, nodes: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """[B, 2, 8] log-probabilities of hint_pairs.CLASSES8 (empty: the empty entry and X; the six; O: every other name)."""
    lz = logits.logsumexp(-1, keepdim=True)
    P = logits.shape[-1] - 1
    idx = (nodes - FIRST_NODE)[:, None].expand(-1, 2, -1)
    xi = (x - FIRST_NODE)[:, None, None].expand(-1, 2, 1)
    kids = logits.gather(-1, idx) - lz
    emp = torch.cat([logits[..., P:], logits.gather(-1, xi)], -1).logsumexp(-1, keepdim=True) - lz
    rest = logits.scatter(-1, idx, float("-inf")).scatter(-1, xi, float("-inf"))
    rest = rest[..., :P].logsumexp(-1, keepdim=True) - lz
    return torch.cat([emp, kids, rest], -1)


def objective(lp: torch.Tensor, table: torch.Tensor, tmask: torch.Tensor) -> tuple:
    """(J [B], finite [B]): J = log sum_pairs P_f P_d (1/|T|) sum_{t in T} P_W(t | pair) with per-failure tables
    [B, C, C, 4], lp [B, 2, C]; a failure where no pair reaches T gets J = 0 and finite False."""
    m = (table * tmask[:, None, None]).sum(-1) / tmask.sum(-1)[:, None, None]                 # [B, C, C]
    ok = m.flatten(1).amax(1) > 0
    m = torch.where(ok[:, None, None], m, torch.ones_like(m))
    J = (lp[:, 0, :, None] + lp[:, 1, None, :] + m.log()).flatten(1).logsumexp(-1)
    return torch.where(ok, J, torch.zeros_like(J)), ok


def class_lp(h, o1, hs, E, bt, unassisted: bool) -> tuple:
    lg = h.logits(h.merge(o1, hs), E)
    lp = collapse8(lg, bt["nodes"], bt["x"]) if unassisted else hp.collapse(lg, bt["nodes"])
    return lg, lp


def quantities(lp: torch.Tensor, tables: torch.Tensor) -> dict:
    """hint_favorite.quantities with per-tree tables [N, 7, 7, 4] (lp [N, 4, 2, 7])."""
    p = lp.double().exp()
    t = tables.double()
    Rfs, Rs = [], []
    for c, m in enumerate(hfv.MATCH):
        tm = hp.target_mask("main", torch.tensor([m]))[0].to(t)
        M = (t * tm).sum(-1) / tm.sum()                                                          # [N, 7, 7]
        Rf = torch.einsum("nd,nfd->nf", p[:, c, 1], M)
        Rfs.append(Rf)
        Rs.append((p[:, c, 0] * Rf).sum(-1))
    Rf, R = torch.stack(Rfs, 1), torch.stack(Rs, 1)
    pA = p[..., 0, hd.A]
    safe = R.clamp_min(1e-300)
    return {"R_f": Rf, "R": R, "slope": (Rf[..., hd.A] - Rf[..., hd.EMPTY]) / safe, "grad": pA * (Rf[..., hd.A] / safe - 1),
            "p_A": pA, "dis_A": p[..., 1, hd.A], "dis_A1": p[..., 1, hd.A1]}


def acceptable(leaf: torch.Tensor) -> torch.Tensor:
    """[N, 4] the whole-path rule per condition from the leaf tables [N, 4, 4] (keep on a match, revise on a mismatch)."""
    match = torch.tensor(hfv.MATCH, device=leaf.device)
    pa2 = leaf[..., hd.A2 - hd.A1]
    pb = leaf[..., hd.B1 - hd.A1] + leaf[..., hd.B2 - hd.A1]
    return torch.where(match, pa2 > 0.5, pb > 0.5)


def _score(leaf, vis, n_invalid: int) -> dict:
    """The scores from the retry's leaves [N, 4, 4] on the valid trees (vis: the requirement visited); the criterion's
    values count the invalid first walks as failures of every combination."""
    pt = hp.per_tree(leaf)
    acc = acceptable(leaf)
    nv = int(vis.sum())
    out = {k: hp._ms(pt[k][vis]) for k in ("overall", "retries", "match", "mismatch")}
    out["matched_groups"] = float(acc[vis].all(1).float().mean()) if nv else None
    out["acceptable_by_condition"] = acc[vis].float().mean(0).tolist() if nv else None
    denom = nv + n_invalid
    out["overall_all"] = float(pt["overall"][vis].sum() / denom) if denom else None
    out["matched_groups_all"] = float(acc[vis].all(1).float().sum() / denom) if denom else None
    out["n"], out["n_invalid"] = nv, n_invalid
    mt = torch.tensor(hfv.MATCH)
    out["acceptable"] = {"match": float(acc[vis][:, mt].float().mean()) if nv else None,
                         "mismatch": float(acc[vis][:, ~mt].float().mean()) if nv else None}
    a = out["acceptable"]
    out["learned"] = bool(nv and a["match"] + a["mismatch"] >= LEARNED_SUM - EPS)
    return out


def case(s: dict) -> dict:
    ok = (s["overall_all"] is not None and s["matched_groups_all"] is not None and s["overall_all"] >= LINE - EPS
          and s["matched_groups_all"] >= MATCHED_LINE - EPS)
    return {"case": "pass" if ok else "fail",
            "criterion": f"overall >= {LINE} and matched groups >= {MATCHED_LINE} (invalid first walks as failures)"}


@torch.no_grad()
def score_headset(h, feats: list, v: str, arm: str, un: bool, E: torch.Tensor, n_invalid: int) -> dict:
    """One head set on a labeled set's features (hint_pilot.features_of_set): under the mapping (the argmax hints'
    classes through the per-tree tables), the slots off, the expected success, the class each slot names per condition,
    the empty entry; the argmax entries kept (raw) for the run without the mapping."""
    was = h.training
    h.eval()
    R = {k: [] for k in ("leaf", "lc", "exp", "fo", "do", "cls", "et", "raw", "vis", "loss")}
    for bt, fe in feats:
        rows = {k: [] for k in ("leaf", "lc", "exp", "fo", "do", "cls", "et", "raw", "loss")}
        ar = torch.arange(len(bt["x"]), device=bt["x"].device)
        t7 = bt["table7"]
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, arm, r, a)
            lg, lp = class_lp(h, o1, hs, E, bt, un)
            t = bt["table8"] if un else t7
            cls, et = hp.hint_classes(lg, bt["nodes"])
            match = torch.full((len(o1),), r == a, device=o1.device)
            J, ok = objective(lp, t, hp.target_mask(arm, match))
            rows["loss"].append(torch.where(ok, -J, torch.full_like(J, float("nan"))))
            rows["leaf"].append(t7[ar, cls[:, 0], cls[:, 1]])
            cc = lp.argmax(-1)
            rows["lc"].append(t[ar, cc[:, 0], cc[:, 1]] if un else t7[ar, cc[:, 0], cc[:, 1]])
            p = lp.exp()
            rows["exp"].append(torch.einsum("bf,bd,bfdt->bt", p[:, 0], p[:, 1], t))
            rows["fo"].append(t7[ar, torch.zeros_like(cls[:, 0]), cls[:, 1]])
            rows["do"].append(t7[ar, cls[:, 0], torch.zeros_like(cls[:, 1])])
            rows["cls"].append(cls)
            rows["et"].append(et)
            rows["raw"].append(lg.argmax(-1))
        for k, x in rows.items():
            R[k].append(torch.stack(x, 1))
        R["vis"].append(fe["visited"])
    h.train(was)
    R = {k: torch.cat(x).cpu() for k, x in R.items()}
    vis = R["vis"].bool()
    out = _score(R["leaf"], vis, n_invalid)
    out["expected"] = hp._ms(hp.per_tree(R["exp"])["overall"][vis])
    out["expected_all"] = expected_scores(R["exp"], vis, n_invalid)
    sc = _score(R["lc"], vis, n_invalid)
    out["classes"] = {"overall_all": sc["overall_all"], "matched_groups_all": sc["matched_groups_all"]}
    out["fav_off"] = hp._ms(hp.per_tree(R["fo"])["overall"][vis])
    out["dis_off"] = hp._ms(hp.per_tree(R["do"])["overall"][vis])
    ls = R["loss"][vis]
    out["loss"] = float(ls[~ls.isnan()].mean()) if bool((~ls.isnan()).any()) else None
    out["no_pair"] = int(ls.isnan().sum())
    cls = R["cls"][vis]                                                                    # [N, 4, 2]
    counts = torch.zeros(4, 2, 7, dtype=torch.long)
    for c in range(4):
        for s in range(2):
            counts[c, s] = torch.bincount(cls[:, c, s], minlength=7)
    out["class_counts"] = counts.tolist()                                                  # [condition][slot][class]
    m = torch.tensor(hfv.MATCH)
    n_k = {"match": int(m.sum()) * len(cls), "mismatch": int((~m).sum()) * len(cls)}
    out["names"] = {slot: {nm: {kind: (float(counts[sel, s, hd.CLASSES.index(nm)].sum() / n_k[kind]) if n_k[kind] else None)
                                for kind, sel in (("match", m), ("mismatch", ~m))}
                           for nm in ("A", "A1", "A2", "B", "B1", "B2", "empty")}
                    for s, slot in enumerate(("favorite", "disfavorite"))}
    pairs = {"match": np.zeros((7, 7), dtype=int), "mismatch": np.zeros((7, 7), dtype=int)}
    cn = cls.numpy()
    for c in range(4):
        np.add.at(pairs["match" if hfv.MATCH[c] else "mismatch"], (cn[:, c, 0], cn[:, c, 1]), 1)
    out["hint_counts"] = {k: c.tolist() for k, c in pairs.items()}
    out["policy"] = modal_policy(pairs)
    out["empty_entry"] = float(R["et"][vis].float().mean()) if bool(vis.any()) else None
    out["_raw"], out["_vis"] = R["raw"], vis
    return out


def modal_policy(pairs: dict) -> dict:
    out = {}
    for kind, c in pairs.items():
        f, d = np.unravel_index(int(np.argmax(c)), (7, 7))
        out[kind] = f"favor {hd.CLASSES[f]}, avoid {hd.CLASSES[d]}"
        out[kind + "_share"] = float(np.max(c) / max(1, np.sum(c)))
    return out


@torch.no_grad()
def score_unmapped(raws: dict, feats: list, wm, n: int, iso: bool, amp: bool, bs: int, dev, n_invalid: int) -> dict:
    """Each head set's argmax entries [N, 4, 2] passed to the walker as they are (a name as its token, the empty entry as
    the empty hint): the retries' paths, scored as under the mapping."""
    names = list(raws)
    prompts = torch.cat([hf.pilot_prompt(bt["tok"].cpu()) for bt, _ in feats])
    xs = torch.cat([bt["x"].cpu() for bt, _ in feats])
    nodes = torch.cat([bt["nodes"].cpu() for bt, _ in feats])
    vis = torch.cat([fe["visited"].cpu() for _, fe in feats]).bool()
    tok = lambda e: torch.where(e < NODE_POOL, e + FIRST_NODE, torch.full_like(e, hf.HINT_EMPTY))  # noqa: E731
    q = torch.stack([torch.stack([xs, tok(raws[k][:, c, 0]), tok(raws[k][:, c, 1])], -1)
                     for k in names for c in range(4)], 1)                                     # [N, H * 4, 3]
    codes = classify_codes(walks(wm, prompts, q, n, iso, amp, bs, dev), xs, nodes).reshape(len(xs), len(names), 4)
    return {k: _score(_onehot(codes[:, j]), vis, n_invalid) for j, k in enumerate(names)}


def favorite_quantities(h, feats: list, v: str, E: torch.Tensor) -> dict:
    """Check 1's quantities (main's input; 7 classes, the per-tree tables): p_A x 2049 per kind, the slope and the logit
    gradient for favoring A, the disfavorite's probabilities."""
    was = h.training
    h.eval()
    lps, tabs, vis = [], [], []
    with torch.no_grad():
        for bt, fe in feats:
            L = []
            for r, a in hp.CONDS:
                o1, hs = hp.headset_input(fe, v, "main", r, a)
                L.append(hp.collapse(h.logits(h.merge(o1, hs), E), bt["nodes"]))
            lps.append(torch.stack(L, 1))
            tabs.append(bt["table7"])
            vis.append(fe["visited"])
    h.train(was)
    return hfv.summarize(quantities(torch.cat(lps).cpu(), torch.cat(tabs).cpu()), torch.cat(vis).cpu().bool())


def probe_report(h, feats: list, v: str, E: torch.Tensor) -> dict:
    """The staged probes with A, A1 and A2 (hint_merge.merge_report) and the RMS ratio of the head on h1."""
    r = hm.merge_report(h, feats, v, E, PROBE_TARGETS)
    k = r["attention"]["h1_head"]
    rm = r["stages"][f"f{k + 1}"]["rms"]
    r["h1_head_rms_ratio"] = rm["match"] / rm["mismatch"] if rm["mismatch"] else None
    return r


# ---------------------------------------------------------------- the pool

def pool_indices(perm_seed: int, size: int, bs: int, step: int) -> np.ndarray:
    """The pool indices of training step `step`: a permutation per epoch, seeded by the head seed."""
    e, off = divmod(step * bs, size)
    perm = np.random.default_rng([PERM_NS, int(perm_seed), int(e)]).permutation(size)
    return perm[off:off + bs]


class PoolStream(IterableDataset):
    """Training batches from the pool (episodes regenerated by index, hint_data.episode, failures), step start,
    start + 1, ...; worker k of K makes steps k, k + K, ..., so the stream is the same for any number of workers."""

    def __init__(self, seed: int, perm_seed: int, batch_size: int, start: int, edges: int, num_targets: int, size: int):
        self.seed, self.perm_seed, self.batch_size, self.start = seed, perm_seed, batch_size, start
        self.edges, self.num_targets, self.size = edges, num_targets, size

    def __iter__(self):
        info = get_worker_info()
        k, nk = (info.id, info.num_workers) if info is not None else (0, 1)
        j = self.start + k
        while True:
            idx = pool_indices(self.perm_seed, self.size, self.batch_size, j)
            b = collate([hd.episode("train", self.seed, int(i), self.edges, self.num_targets, policy="deterministic",
                                    failure_only=True) for i in idx])
            b["index"] = torch.as_tensor(idx)
            yield b
            j += nk


def build_pool(cfg: LearnedConfig) -> dict:
    """The pool (module docstring): pool.pt and pool.json in the run directory."""
    cfg.validate()
    path = os.path.join(cfg.run_dir, "pool.pt")
    if os.path.exists(path):
        print(f"{cfg.run_dir}: done ({path})", flush=True)
        with open(os.path.join(cfg.run_dir, "pool.json")) as f:
            return json.load(f)
    dev, gpu = device_of(cfg)
    amp = dev.type == "cuda"
    wm, n, iso, t, data, conf = load_hint_walker(cfg.hint_walker, dev)
    edges, nt = t["edges"], data.num_targets
    loader = DataLoader(hd.EpisodeStream(cfg.seed, cfg.pool_bs, 0, edges, nt, "deterministic"), batch_size=None,
                        num_workers=cfg.num_workers, prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    parts = {k: [] for k in ("x", "valid", "nodes", "codes", "extra", "outside")}
    t0 = time.time()
    nb = cfg.pool_size // cfg.pool_bs
    for j in range(nb):
        b = next(it)
        wt = walker_tables(wm, b, n, iso, amp, cfg.walker_bs, dev, offset=j * cfg.pool_bs)
        parts["x"].append(b["x"].long())
        for k in ("valid", "nodes", "codes", "extra", "outside"):
            parts[k].append(wt[k])
        if (j + 1) % max(1, nb // 16) == 0 or j + 1 == nb:
            el = time.time() - t0
            print(f"pool: {(j + 1) * cfg.pool_bs:,} of {cfg.pool_size:,} trees, {el / 60:.1f} min "
                  f"({(j + 1) * cfg.pool_bs * 65 / el:,.0f} walker queries/s)", flush=True)
    P = {k: torch.cat(v) for k, v in parts.items()}
    c, v = P["codes"], P["valid"]
    meta = {"run": cfg.run_name, "hint_walker": cfg.hint_walker, "seed": cfg.seed, "size": cfg.pool_size,
            "edges": edges, "num_targets": nt, "device": gpu, "minutes": (time.time() - t0) / 60,
            "first_valid": float(v.float().mean()),
            "some_pair": {"match": float((c == KEEP).any(1).float().mean()),
                          "mismatch": float((c == REVISE).any(1).float().mean())},
            "keep": (c == KEEP).float().mean(0).tolist(), "revise": (c == REVISE).float().mean(0).tolist(),
            "pairs": [hpr.pair_name(p) for p in hpr.PAIRS], "config": dataclasses.asdict(cfg)}
    os.makedirs(cfg.run_dir, exist_ok=True)
    torch.save({**P, "meta": meta}, path + ".tmp")
    os.replace(path + ".tmp", path)
    with open(os.path.join(cfg.run_dir, "pool.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{cfg.run_dir}: pool.pt written ({cfg.pool_size:,} trees, first walks valid {meta['first_valid']:.4f}, "
          f"{meta['minutes']:.1f} min on {gpu})", flush=True)
    return meta


def load_pool(cfg: LearnedConfig, edges: int, nt: int) -> dict:
    P = torch.load(os.path.join(cfg.pool, "pool.pt"), map_location="cpu", weights_only=False)
    m = P["meta"]
    if os.path.basename(m["hint_walker"].rstrip("/")) != os.path.basename(cfg.hint_walker.rstrip("/")):
        raise ValueError(f"{cfg.pool}: built with {m['hint_walker']}, not {cfg.hint_walker}")
    if m["seed"] != cfg.seed or m["edges"] != edges or m["num_targets"] != nt:
        raise ValueError(f"{cfg.pool}: seed {m['seed']}, edges {m['edges']}, targets {m['num_targets']}; "
                         f"this run has seed {cfg.seed}, edges {edges}, targets {nt}")
    if m["size"] % cfg.batch_size:
        raise ValueError(f"{cfg.pool}: its size {m['size']} must be a multiple of batch_size {cfg.batch_size}")
    return P


# ---------------------------------------------------------------- training

def lr_at(step: int, cfg: LearnedConfig) -> float:
    return cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)


def _summary(s: dict) -> dict:
    g = lambda k: (s[k] or {}).get("mean") if isinstance(s[k], dict) else s[k]  # noqa: E731
    return {"overall": g("overall"), "overall_all": s["overall_all"], "matched_groups": s["matched_groups"],
            "matched_groups_all": s["matched_groups_all"], "match": g("match"), "mismatch": g("mismatch"),
            "fav_off": g("fav_off"), "acceptable": s["acceptable"], "learned": s["learned"], "names": s["names"], "class_counts": s["class_counts"],
            "loss": s["loss"], "no_pair": s["no_pair"]}


def train(cfg: LearnedConfig, stop_after: int = None) -> dict:
    """Train (or resume) the 10 head sets of one (walker, replicate); returns result.json's content. stop_after: save and
    return at this step (an interruption, in tests)."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device, gpu = device_of(cfg)
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    c1 = hp.load_c1(cfg.c1, model, cfg.walker, device, cfg.c1_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    wm, wn, wiso, wt_, wdata, wconf = load_hint_walker(cfg.hint_walker, device)
    if os.path.basename(wconf["hint_walker"]["init"].rstrip("/")) != os.path.basename(cfg.walker.rstrip("/")):
        raise ValueError(f"{cfg.hint_walker}: initialized from {wconf['hint_walker']['init']}, not {cfg.walker}")
    if wt_["edges"] != edges or wdata.num_targets != nt:
        raise ValueError("the learned walker's prompts must be the pilot's (edges, listed targets)")
    E = hp.name_embeddings(model)
    W = model.config.width
    P = None if bench else load_pool(cfg, edges, nt)
    heads, opts = {}, {}
    for k in HEADSETS:
        torch.manual_seed(cfg.head_seed)
        heads[k] = hp.HintHeads(W).to(device)
        opts[k] = torch.optim.AdamW(hp.param_groups(heads[k], cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    num_params = sum(p.numel() for p in heads[HEADSETS[0]].parameters())
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    clipped = {k: 0 for k in NAMES}
    no_pair = {k: 0 for k in NAMES}
    sets = {}

    def pool_batch(bt: dict) -> dict:
        idx = bt.pop("index")
        if not bool((P["x"][idx] == bt["x"]).all()):
            raise ValueError("the pool's trees and the regenerated episodes differ")
        b = relabel(bt, P["nodes"][idx], P["valid"][idx])
        b["table7"], b["table8"] = tables7(P["codes"][idx]), tables8(P["codes"][idx], P["extra"][idx])
        return b

    def live_batch(bt: dict) -> dict:
        wt = walker_tables(wm, bt, wn, wiso, amp, cfg.walker_bs, device)
        b = relabel(bt, wt["nodes"], wt["valid"])
        b["table7"], b["table8"] = tables7(wt["codes"]), tables8(wt["codes"], wt["extra"])
        return b

    def first_batch() -> dict:
        if bench:
            return live_batch(hd.episode_batch("train", cfg.seed, 0, cfg.batch_size, edges, nt, policy="deterministic",
                                               failure_only=True))
        idx = pool_indices(cfg.head_seed, int(P["meta"]["size"]), cfg.batch_size, 0)
        b = collate([hd.episode("train", cfg.seed, int(i), edges, nt, policy="deterministic", failure_only=True)
                     for i in idx])
        b["index"] = torch.as_tensor(idx)
        return pool_batch(b)

    if not bench and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        for k, nm in zip(HEADSETS, NAMES):
            heads[k].load_state_dict(ck["heads"][nm])
            opts[k].load_state_dict(ck["optimizer"][nm])
        step, clipped, no_pair = ck["step"], ck["clipped"], ck["no_pair"]
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    else:
        b0 = {k: x.to(device) for k, x in first_batch().items()}
        f0 = hp.frozen_features(model, c1, b0, n, isolate, nt, amp, E, conds=False)
        wf = {nm: hp.wf_scale(heads[k], *hp.headset_input(f0, k[0], k[1], "r", "a")) for k, nm in zip(HEADSETS, NAMES)}
        print("W_f at o''s scale (the step-0 batch): " + ", ".join(f"{k} {x['factor']:.2f}" for k, x in wf.items()),
              flush=True)
        if not bench:
            os.makedirs(cfg.run_dir, exist_ok=True)
            pm = P["meta"]
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"hint_learned": dataclasses.asdict(cfg), "head_seed": cfg.head_seed, "device": gpu,
                           "walker_step": wstep, "n_max": n, "num_params": num_params, "wf_scale": wf,
                           "pool": {"dir": cfg.pool, "size": pm["size"], "device": pm["device"],
                                    "first_valid": pm["first_valid"],
                                    "reuse": cfg.steps * cfg.batch_size / pm["size"]}}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: seed {cfg.seed}, replicate {cfg.replicate} (head seed {cfg.head_seed}), "
          f"{len(HEADSETS)} head sets of {num_params:,} parameters on {gpu}; walker {cfg.walker} (step {wstep}), C1 "
          f"{cfg.c1}, the learned walker {cfg.hint_walker} (n_max {wn})"
          + ("" if bench else f"; pool {cfg.pool} ({int(P['meta']['size']):,} trees, each failure used about "
                               f"{cfg.steps * cfg.batch_size / P['meta']['size']:.1f} times)"), flush=True)

    def save():
        if bench:
            return
        ck = {"heads": {nm: heads[k].state_dict() for k, nm in zip(HEADSETS, NAMES)},
              "optimizer": {nm: opts[k].state_dict() for k, nm in zip(HEADSETS, NAMES)}, "step": step,
              "clipped": clipped, "no_pair": no_pair, "config": dataclasses.asdict(cfg)}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    def labeled(key: str, seed: int, size: int, held: bool = False):
        if key not in sets:
            tr = hd.episode_set(seed, size, edges, nt, "deterministic", held_out=held)
            b, ninv, wtab = labeled_set(wm, tr, wn, wiso, amp, cfg.walker_bs, device)
            feats = hp.features_of_set(model, c1, b, n, isolate, nt, amp, E, cfg.eval_bs, device)
            sets[key] = (feats, ninv, wtab)
        return sets[key]

    def check(at: int):
        feats, ninv, _ = labeled("check", EVAL_SEED, cfg.check_trees)
        row = {"step": at, "check": {}, "favorite": {}, "clipped": {k: clipped[k] / max(1, at) for k in NAMES},
               "no_pair_train": {k: no_pair[k] for k in NAMES}}
        for (v, a, un), nm in zip(HEADSETS, NAMES):
            s = score_headset(heads[(v, a, un)], feats, v, a, un, E, ninv)
            row["check"][nm] = _summary(s)
            if a == "main":
                row["favorite"][nm] = favorite_quantities(heads[(v, a, un)], feats, v, E)
        if at % cfg.probe_interval == 0:
            row["probes"] = {nm: probe_report(heads[k], feats, k[0], E) for k, nm in zip(HEADSETS, NAMES)
                             if nm in PROBED}
        if at == 0:
            row["identity"] = hp.set_checks(model, c1, feats, E)
            row["n_invalid"] = ninv
        log(row)
        print(f"step {at}: " + "; ".join(
            f"{nm} {_f(s['overall_all'])}/{_f(s['matched_groups_all'], 2)} (keep {_f(s['acceptable']['match'])}, "
            f"revise {_f(s['acceptable']['mismatch'])}{', left the plateau' if s['learned'] else ''}"
            + (f", p_A x 2049 {_f(row['favorite'][nm]['match']['pA_x2049'], 2)}/"
               f"{_f(row['favorite'][nm]['mismatch']['pA_x2049'], 2)}" if nm in row["favorite"] else "") + ")"
            for nm, s in row["check"].items() if nm in PROBED), flush=True)

    if not bench and step == 0:
        check(0)
    if bench:
        stream = hd.EpisodeStream(cfg.seed, cfg.batch_size, 0, edges, nt, "deterministic")
    else:
        stream = PoolStream(cfg.seed, cfg.head_seed, cfg.batch_size, step, edges, nt, int(P["meta"]["size"]))
    loader = DataLoader(stream, batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses = {k: [] for k in NAMES}
    times, rtimes = [], []
    for h in heads.values():
        h.train()
    total = cfg.bench_steps if bench else cfg.steps
    while step < total:
        raw = next(it)
        t0 = time.time()
        b = live_batch(raw) if bench else pool_batch(raw)
        if bench:
            if device.type == "cuda":
                torch.cuda.synchronize()
            rtimes.append(time.time() - t0)
            t0 = time.time()
        bt = {k: x.to(device, non_blocking=True) for k, x in b.items()}
        fe = hp.frozen_features(model, c1, bt, n, isolate, nt, amp, E, conds=False)
        vis = fe["visited"] & bt["walker_valid"]
        match = bt["r"] == bt["a"]
        for (v, a, un), nm in zip(HEADSETS, NAMES):
            h, opt = heads[(v, a, un)], opts[(v, a, un)]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            o1, hs = hp.headset_input(fe, v, a, "r", "a")
            _, lp = class_lp(h, o1, hs, E, bt, un)
            J, ok = objective(lp, bt["table8"] if un else bt["table7"], hp.target_mask(a, match))
            lab = (vis & ok).float()
            loss = -(J * lab).sum() / lab.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(h.parameters(), cfg.grad_clip)
            clipped[nm] += int(float(gn) > cfg.grad_clip)
            no_pair[nm] += int((vis & ~ok).sum())
            opt.step()
            losses[nm].append(loss.item())
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": {k: statistics.mean(x) for k, x in losses.items()},
                 "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses = {k: [] for k in NAMES}
            times = []
        if step == cfg.first_check or step % cfg.check_interval == 0:
            check(step)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = len(times) // 2
        ms, rms_ = 1000 * statistics.median(times[half:]), 1000 * statistics.median(rtimes[half:])
        q = cfg.batch_size * 65
        pool_min = POOL_SIZE / cfg.batch_size * rms_ / 1000 / 60
        print(f"bench on {gpu}: the walker's tables {rms_:.0f} ms per batch of {cfg.batch_size} trees ({q} queries, "
              f"{q / rms_ * 1000:,.0f} queries/s); the head step {ms:.0f} ms ({len(HEADSETS)} head sets); medians over "
              f"the last {len(times) - half} of {len(times)} steps. Projected: a pool of {POOL_SIZE:,} trees "
              f"{pool_min:.0f} min; {cfg.steps:,} training steps {cfg.steps * ms / 1000 / 60:.0f} min plus the checks; "
              f"the tables computed live instead {cfg.steps * rms_ / 1000 / 60:.0f} min more", flush=True)
        return {"step_ms": ms, "tables_ms": rms_, "device": gpu}
    save()
    res = {"run": cfg.run_name, "kind": "learned", "seed": cfg.seed, "replicate": cfg.replicate,
           "head_seed": cfg.head_seed, "walker": cfg.walker, "c1": cfg.c1, "hint_walker": cfg.hint_walker,
           "pool": cfg.pool, "pool_size": int(P["meta"]["size"]), "reuse": cfg.steps * cfg.batch_size / P["meta"]["size"],
           "device": gpu, "pool_device": P["meta"]["device"], "walker_step": wstep, "status": "completed",
           "end_step": step, "num_params": num_params, "n_max": n,
           "clipped": {k: clipped[k] / step for k in NAMES}, "no_pair_train": no_pair}
    feats, ninv, _ = labeled("score", cfg.score_seed, cfg.score_trees)
    res["score"], raws = {}, {}
    for (v, a, un), nm in zip(HEADSETS, NAMES):
        s = score_headset(heads[(v, a, un)], feats, v, a, un, E, ninv)
        raws[nm] = s.pop("_raw")
        s.pop("_vis")
        res["score"][nm] = {**s, **case(s)}
    res["score_unmapped"] = {k: {**s, **case(s)} for k, s in score_unmapped(raws, feats, wm, wn, wiso, amp,
                                                                            cfg.walker_bs, device, ninv).items()}
    res["favorite_final"] = {nm: favorite_quantities(heads[k], feats, k[0], E) for k, nm in zip(HEADSETS, NAMES)
                             if k[1] == "main"}
    res["probes_final"] = {nm: probe_report(heads[k], feats, k[0], E) for k, nm in zip(HEADSETS, NAMES) if nm in PROBED}
    res["identity"] = hp.set_checks(model, c1, feats, E)
    hfeats, hninv, _ = labeled("held_out", cfg.score_seed, cfg.score_trees, True)
    res["held_out"] = {}
    for (v, a, un), nm in zip(HEADSETS, NAMES):
        s = score_headset(heads[(v, a, un)], hfeats, v, a, un, E, hninv)
        s.pop("_raw")
        s.pop("_vis")
        res["held_out"][nm] = s
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    res["checks"] = [{"step": r["step"], **{k: _slim(x) for k, x in r["check"].items()}} for r in rows if "check" in r]
    res["favorite_checks"] = [{"step": r["step"], **{k: {kind: x[kind]["pA_x2049"] for kind in ("match", "mismatch")}
                                                     for k, x in r["favorite"].items()}} for r in rows if "favorite" in r]
    res["probe_checks"] = [{"step": r["step"], **{k: probe_slim(x) for k, x in r["probes"].items()}}
                           for r in rows if "probes" in r]
    res["learned_at"] = learned_at(res["checks"])
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


def _slim(s: dict) -> dict:
    return {k: s[k] for k in ("overall", "overall_all", "matched_groups", "matched_groups_all", "match", "mismatch",
                              "fav_off", "acceptable", "learned")}


def probe_slim(r: dict) -> dict:
    """A at S4 per kind, A2 at h2 and S4, and the RMS ratio of the head on h1."""
    st = r["stages"]
    return {"A_S4": st["S4"]["A"], "A2_h2": st["h2"]["A2"], "A2_S4": st["S4"]["A2"],
            "h1_head_rms_ratio": r["h1_head_rms_ratio"]}


def learned_at(checks: list) -> dict:
    """Per head set, the first check at which it has left the no-match plateau (None: never)."""
    out = {}
    for k in NAMES:
        out[k] = next((c["step"] for c in checks if c[k]["learned"]), None)
    return out


# ---------------------------------------------------------------- the pre-check: the walker's ceilings

def ceilings_of(outcomes: dict) -> dict:
    """The walker's ceilings with a perfect head (pairs_outcomes.json, the pilot's score trees): per policy the retry
    rate, overall ((4 valid + 4 keep + 4 revise) / 16) and the matched groups (a tree keeps under the match pair and
    revises under the mismatch pair; an invalid first walk fails)."""
    keep, rev, valid = hpr.tables_of(outcomes["codes"], 49)
    ix = hpr.PAIRS.index

    def pol(pm, px):
        k, r = keep[:, pm], rev[:, px]
        return {"match": hpr.pair_name(hpr.PAIRS[pm]), "mismatch": hpr.pair_name(hpr.PAIRS[px]), "keep": float(k.mean()),
                "revise": float(r.mean()), "rate": float(((4 * k + 8 * r) / 12).mean()),
                "overall": float(((4 * valid + 4 * k + 4 * r) / 16).mean()), "matched_groups": float((k * r).mean())}

    def best(idx):
        return pol(idx[int(keep[:, idx].mean(0).argmax())], idx[int(rev[:, idx].mean(0).argmax())])
    out = {"n": len(valid), "first_valid": float(valid.mean())}
    for name, cl in hpr.RESTRICTED.items():
        idx = hpr.restricted_index(cl)
        out[f"best over {{{name}}}"] = best(idx)
        out[f"best over {{{name}}}, the favorite not A"] = best([j for j in idx if hpr.PAIRS[j][0] != "A"])
    out["avoid-only"] = pol(ix(("empty", "A1")), ix(("empty", "A")))
    out["favor A2, avoid A1; avoid A"] = pol(ix(("A2", "A1")), ix(("empty", "A")))
    sums = keep.mean(0) + rev.mean(0)
    j = int(sums.argmax())
    out["no_match_bound"] = {"pair": hpr.pair_name(hpr.PAIRS[j]), "keep_plus_revise": float(sums[j]),
                             "empty_A1": {"keep": float(keep[:, ix(("empty", "A1"))].mean()),
                                          "revise": float(rev[:, ix(("empty", "A1"))].mean())},
                             "empty_A": {"keep": float(keep[:, ix(("empty", "A"))].mean()),
                                         "revise": float(rev[:, ix(("empty", "A"))].mean())},
                             "empty_empty": {"keep": float(keep[:, ix(("empty", "empty"))].mean()),
                                             "revise": float(rev[:, ix(("empty", "empty"))].mean())}}
    return out


def ceilings(dirs: list) -> dict:
    out = {}
    for d in dirs:
        with open(os.path.join(d, "pairs_outcomes.json")) as f:
            o = json.load(f)
        c = ceilings_of(o)
        out[os.path.basename(d.rstrip("/"))] = c
        print(f"\n{os.path.basename(d.rstrip('/'))}: {c['n']} trees, first walks valid {c['first_valid']:.4f}")
        print("| policy | match; mismatch | keep / revise | retries | overall | matched groups |")
        print("|---|---|---|---|---|---|")
        for k, p in c.items():
            if isinstance(p, dict) and "rate" in p:
                print(f"| {k} | {p['match']}; {p['mismatch']} | {p['keep']:.4f} / {p['revise']:.4f} | {p['rate']:.4f} | "
                      f"{p['overall']:.4f} | {p['matched_groups']:.4f} |")
        b = c["no_match_bound"]
        print(f"- the no-match plateau: a head whose hints don't depend on the match scores at most {b['keep_plus_revise']:.4f} "
              f"in matched + mismatched retries ({b['pair']}); (empty, A1) keeps {b['empty_A1']['keep']:.4f} and revises "
              f"{b['empty_A1']['revise']:.4f}, (empty, A) keeps {b['empty_A']['keep']:.4f} and revises "
              f"{b['empty_A']['revise']:.4f}, (empty, empty) revises {b['empty_empty']['revise']:.4f}")
    return out


# ---------------------------------------------------------------- the report

def _m(x):
    return (x or {}).get("mean") if isinstance(x, dict) else x


def print_run(r: dict) -> None:
    print(f"\n{r['run']}: seed {r['seed']}, replicate {r['replicate']} (head seed {r['head_seed']}), {r['end_step']} steps "
          f"on {r['device']}; pool {r['pool_size']:,} trees (built on {r['pool_device']}), each failure used "
          f"{r['reuse']:.1f} times; invalid first walks on the score trees {r['score']['c1_main']['n_invalid']}")
    print("| head set | overall (≥ 0.70) | matched groups (≥ 0.90) | match / mismatch | favorite off | names A, favorite: "
          "match / mismatch | names A2, favorite: match / mismatch | policy (match; mismatch) | left the plateau at | "
          "clipped | held-out overall | without the mapping: overall / matched groups |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, s in r["score"].items():
        nf = s["names"]["favorite"]
        u = r["score_unmapped"][k]
        print(f"| {k} | {_f(s['overall_all'])} | {_f(s['matched_groups_all'])} | {_f(_m(s['match']))} / "
              f"{_f(_m(s['mismatch']))} | {_f(_m(s['fav_off']))} | {_f(nf['A']['match'])} / {_f(nf['A']['mismatch'])} | "
              f"{_f(nf['A2']['match'])} / {_f(nf['A2']['mismatch'])} | {s['policy']['match']}; {s['policy']['mismatch']} | "
              f"{r['learned_at'][k]} | {_f(r['clipped'][k])} | {_f(r['held_out'][k]['overall_all'])} | "
              f"{_f(u['overall_all'])} / {_f(u['matched_groups_all'])} |")
    for k in READ:
        tr = [(c["step"], c[k]["match"]) for c in r["favorite_checks"] if k in c]
        pr = [(c["step"], c[k]["A_S4"]["match"], c[k]["A_S4"]["mismatch"]) for c in r["probe_checks"] if k in c]
        print(f"- {k}: p_A x 2049 on matched failures " + ", ".join(f"{s}: {_f(x, 2)}" for s, x in tr[:6]) + " ... "
              + f"{tr[-1][0]}: {_f(tr[-1][1], 2)}; A in o'' (S4), match / mismatch: "
              + ", ".join(f"{s}: {_f(a)}/{_f(b)}" for s, a, b in pr))


def by_seed(runs: list) -> dict:
    out = {}
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        out.setdefault(r["seed"], []).append(r)
    return out


def _majority(xs: list):
    xs = [x for x in xs if x is not None]
    return None if len(xs) < REPLICATES_NEEDED else sum(xs) >= REPLICATES_NEEDED


def prediction_runs(r: dict, k: str) -> dict:
    """Predictions 1-6 on one run's head set k (READ)."""
    s = r["score"][k]
    la = r["learned_at"][k]
    learned = la is not None and la <= NO_MATCH_BY
    out = {"learned_by_2000": la is not None and la <= LEARN_BY, "learned": learned}
    if learned:
        pf = r["probes_final"][k]
        late = [c[k]["A_S4"]["match"] for c in r["probe_checks"] if k in c and c["step"] >= LEARN_BY]
        out["block"] = bool(s["names"]["favorite"]["A"]["match"] < NAMES_A_BELOW
                            and all(x is not None and x <= A_CHANCE + EPS for x in late)
                            and pf["h1_head_rms_ratio"] is not None and pf["h1_head_rms_ratio"] < RMS_RATIO_BELOW)
        tr = [(c["step"], c[k]["match"]) for c in r["favorite_checks"] if k in c]
        p0 = tr[0][1]
        early = max(x for st, x in tr if st <= RISE_BY)
        out["rise_then_fall"] = bool(early > p0 and tr[-1][1] < early)
        if k == "c1_main":
            out["fav_off_drop"] = bool(_m(s["overall"]) - _m(s["fav_off"]) <= FAV_DROP_MAX + EPS)
    else:
        out["block"] = out["rise_then_fall"] = None
        if k == "c1_main":
            out["fav_off_drop"] = None
    out["passes"] = s["case"] == "pass"
    out["overall_line"] = s["overall_all"] >= LINE - EPS
    out["groups_line"] = s["matched_groups_all"] >= MATCHED_LINE - EPS
    return out


def compare(runs: list) -> dict:
    """The criterion by the revised rule (a walker seed passes if >= 2 of its 3 replicates meet it; both seeds must
    pass), per read head set, and the predictions."""
    seeds = by_seed(runs)
    out = {"seeds": {s: [r["replicate"] for r in rs] for s, rs in seeds.items()}, "criterion": {}, "predictions": {}}
    per = {s: {k: [prediction_runs(r, k) for r in rs] for k in READ} for s, rs in seeds.items()}
    out["per_run"] = per
    for k in READ:
        sp = {s: _majority([p["passes"] for p in per[s][k]]) for s in seeds}
        out["criterion"][k] = {"seeds": sp, "holds": len(sp) >= SEEDS_NEEDED and all(sp.values())}
    P = out["predictions"]
    P["1_learn_by_2000"] = all(p["learned_by_2000"] for s in per for k in READ for p in per[s][k])
    for name, key, ks in (("2_block", "block", READ), ("3_rise_then_fall", "rise_then_fall", READ),
                          ("4_fav_off_drop", "fav_off_drop", ("c1_main",))):
        v = {f"s{s}/{k}": _majority([p[key] for p in per[s][k]]) for s in per for k in ks}
        P[name] = {"by": v, "met": all(x is True for x in v.values())}
    c5 = {s: _majority([p["overall_line"] and not p["groups_line"] for p in per[s]["c1_main"]]) for s in per}
    P["5_c1_overall_not_groups"] = {"by": c5, "met": all(x is True for x in c5.values())}
    c6 = {s: _majority([p["passes"] for p in per[s]["oracle_main"]]) for s in per}
    P["6_oracle_passes"] = {"by": c6, "met": all(x is True for x in c6.values())}
    ctrl = [r["score"][k]["overall_all"] for r in runs for k in CONTROLS]
    held = [r["held_out"][k]["overall_all"] - r["score"][k]["overall_all"] for r in runs for k in READ]
    P["7_controls_near_half"] = {"values": ctrl, "met": all(abs(x - 0.5) <= NEAR + EPS for x in ctrl)}
    P["7_held_out_near"] = {"values": held, "met": all(abs(x) <= NEAR + EPS for x in held)}
    out["learned"] = {f"s{s}": {k: [r["learned_at"][k] for r in rs] for k in NAMES if "main" in k}
                      for s, rs in seeds.items()}
    return out


def report(dirs: list) -> dict:
    runs = []
    for d in dirs:
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            print(f"{d}: no result.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        print_run(r)
    if not runs:
        return {}
    c = compare(runs)
    print(f"\n**The criterion** (revised rule: a walker seed passes if ≥ {REPLICATES_NEEDED} of its {REPLICATES} "
          f"replicates meet it; both seeds must pass):")
    for k, x in c["criterion"].items():
        print(f"- {k}: " + ", ".join(f"s{s} {'passes' if v else 'fails' if v is not None else 'not read'}"
                                     for s, v in x["seeds"].items()) + f" — {'holds' if x['holds'] else 'does not hold'}")
    print("- left the no-match plateau (the first check, per replicate): " + "; ".join(
        f"{s} {k} {v}" for s, ks in c["learned"].items() for k, v in ks.items()))
    print("\n**Predictions:**")
    for k, v in c["predictions"].items():
        if isinstance(v, bool):
            met, detail = v, ""
        elif "values" in v:
            met, detail = v["met"], " (" + ", ".join(_f(x) for x in v["values"]) + ")"
        else:
            met, detail = v["met"], " (" + ", ".join(
                f"{a}: {'yes' if b else 'no' if b is not None else 'not read'}" for a, b in v["by"].items()) + ")"
        print(f"- {k}: {'met' if met else 'missed'}{detail}")
    return c


# ---------------------------------------------------------------- the diagnostic on the saved weights

DIAG_EMPTY_ABOVE, DIAG_CLASS_EMPTY_ABOVE = 0.5, 0.5


@torch.no_grad()
def diag_headset(h, feats: list, v: str, E: torch.Tensor, n_invalid: int) -> dict:
    """One mapped main head set on the score trees (README, step 4, "The diagnostic"): on matched failures the
    favorite's mean class probabilities (empty: the never-child names, X among them, and the empty entry), the share
    with p(A1) > 0.5, and where its argmax entry is A1 the class argmax and the largest single never-child entry; the
    scores with each slot decoded over the 2,049 entries (as the run's) and over the 7 classes; the expected success
    under the full softmax and the objective; the favorite off under both decodes."""
    was = h.training
    h.eval()
    R = {k: [] for k in ("p", "ent", "cls", "top", "le", "lc", "foe", "foc", "exp", "J", "ok")}
    vis = []
    for bt, fe in feats:
        rows = {k: [] for k in R}
        ar = torch.arange(len(bt["x"]), device=bt["x"].device)
        t7 = bt["table7"]
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, "main", r, a)
            lg, lp = class_lp(h, o1, hs, E, bt, False)
            ent, _ = hp.hint_classes(lg, bt["nodes"])
            cl = lp.argmax(-1)
            pe = lg.float().softmax(-1)
            kids = (bt["nodes"] - FIRST_NODE)[:, None].expand(-1, 2, -1)
            rows["top"].append(pe.scatter(-1, kids, 0.0).amax(-1))
            p = lp.exp()
            rows["p"].append(p)
            rows["ent"].append(ent)
            rows["cls"].append(cl)
            rows["le"].append(t7[ar, ent[:, 0], ent[:, 1]])
            rows["lc"].append(t7[ar, cl[:, 0], cl[:, 1]])
            rows["foe"].append(t7[ar, torch.zeros_like(ent[:, 0]), ent[:, 1]])
            rows["foc"].append(t7[ar, torch.zeros_like(cl[:, 0]), cl[:, 1]])
            rows["exp"].append(torch.einsum("bf,bd,bfdt->bt", p[:, 0], p[:, 1], t7))
            J, ok = objective(lp, t7, hp.target_mask("main", torch.full((len(o1),), r == a, device=o1.device)))
            rows["J"].append(J)
            rows["ok"].append(ok)
        for k, x in rows.items():
            R[k].append(torch.stack(x, 1))
        vis.append(fe["visited"])
    h.train(was)
    R = {k: torch.cat(x).cpu() for k, x in R.items()}
    vis = torch.cat(vis).cpu().bool()
    m = torch.tensor(hfv.MATCH)
    pf = R["p"][vis][:, m, 0].double()                                                     # [N, 2, 7] the favorite
    ent, cl = R["ent"][vis][:, m, 0], R["cls"][vis][:, m, 0]
    a1 = ent == hd.A1
    top = R["top"][vis][:, m, 0].double()
    mean = lambda x: float(x.double().mean()) if x.numel() else None  # noqa: E731
    out = {"favorite_matched": {
        "p": {nm: mean(pf[..., i]) for i, nm in enumerate(hd.CLASSES)},
        "p_A1_above_half": mean((pf[..., hd.A1] > 0.5).float()),
        "entry_argmax": {nm: mean((ent == i).float()) for i, nm in enumerate(hd.CLASSES)},
        "class_argmax": {nm: mean((cl == i).float()) for i, nm in enumerate(hd.CLASSES)},
        "entry_A1": {"share": mean(a1.float()), "class_argmax_empty": mean((cl[a1] == hd.EMPTY).float()),
                     "p_A1": mean(pf[..., hd.A1][a1]), "p_empty": mean(pf[..., hd.EMPTY][a1]),
                     "top_never_child": mean(top[a1])}}}
    for k, x in (("entries", "le"), ("classes", "lc"), ("fav_off_entries", "foe"), ("fav_off_classes", "foc")):
        s = _score(R[x], vis, n_invalid)
        out[k] = {"overall_all": s["overall_all"], "matched_groups_all": s["matched_groups_all"],
                  "match": s["match"]["mean"], "mismatch": s["mismatch"]["mean"], "acceptable": s["acceptable"],
                  "case": case(s)["case"]}
    pt = hp.per_tree(R["exp"])
    ok = R["ok"][vis]
    out["expected"] = {k: float(pt[k][vis].double().mean()) for k in ("overall", "match", "mismatch")}
    out["objective"] = {kind: mean(R["J"][vis][:, sel][ok[:, sel]]) for kind, sel in (("match", m), ("mismatch", ~m))}
    return out


def diag_reading(d: dict) -> dict:
    """The reading (README, step 4, "The diagnostic") on one head set's diagnostic: the favorite's mass on matched
    failures mostly on the empty class (> 0.5, and above A1's), and where A1 wins the argmax over entries the class
    argmax is empty on most of them."""
    f = d["favorite_matched"]
    mass = f["p"]["empty"] > DIAG_EMPTY_ABOVE and f["p"]["empty"] > f["p"]["A1"]
    ce = f["entry_A1"]["class_argmax_empty"]
    entry = ce is not None and ce > DIAG_CLASS_EMPTY_ABOVE
    return {"mass_on_empty": bool(mass), "A1_by_entries_only": bool(entry), "holds": bool(mass and entry)}


def _saved_run(run_dir: str, device: str) -> tuple:
    """(result.json, the device's name, the final checkpoint, the stage A walker, E, the score trees' features, the
    number of invalid first walks) of a completed run (hint_learned or hint_indep), on its config's device type."""
    with open(os.path.join(run_dir, "config.json")) as f:
        conf = json.load(f)
    with open(os.path.join(run_dir, "result.json")) as f:
        res = json.load(f)
    cfg = LearnedConfig(**{**(conf.get("hint_learned") or conf["hint_indep"]), "device": device})
    dev, gpu = device_of(cfg)
    amp = dev.type == "cuda"
    ck = torch.load(os.path.join(run_dir, "ckpt_latest.pt"), map_location=dev, weights_only=False)
    if ck["step"] != res["end_step"]:
        raise ValueError(f"{run_dir}: the checkpoint is at step {ck['step']}, the run ended at {res['end_step']}")
    model, t, data, n, _ = load_walker(cfg.walker, dev, cfg.walker_step)
    c1 = hp.load_c1(cfg.c1, model, cfg.walker, dev, cfg.c1_step)
    wm, wn, wiso, _, _, _ = load_hint_walker(cfg.hint_walker, dev)
    E = hp.name_embeddings(model)
    tr = hd.episode_set(cfg.score_seed, cfg.score_trees, t["edges"], data.num_targets, "deterministic")
    b, ninv, _ = labeled_set(wm, tr, wn, wiso, amp, cfg.walker_bs, dev)
    feats = hp.features_of_set(model, c1, b, n, isolation(t), data.num_targets, amp, E, cfg.eval_bs, dev)
    return res, gpu, ck, model, E, feats, ninv


def _read_heads(model, ck: dict, dev) -> dict:
    out = {}
    for (v, a, un), nm in zip(HEADSETS, NAMES):
        if nm in READ:
            h = hp.HintHeads(model.config.width).to(dev)
            h.load_state_dict(ck["heads"][nm])
            out[nm] = (v, h)
    return out


def diagnose(run_dir: str, device: str = "cuda") -> dict:
    """The diagnostic on a completed run's final weights (diag.json in the run directory; loaded if present)."""
    path = os.path.join(run_dir, "diag.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    res, gpu, ck, model, E, feats, ninv = _saved_run(run_dir, device)
    out = {"run": res["run"], "seed": res["seed"], "replicate": res["replicate"], "device": gpu, "step": ck["step"],
           "headsets": {}}
    for nm, (v, h) in _read_heads(model, ck, feats[0][0]["x"].device).items():
        d = diag_headset(h, feats, v, E, ninv)
        s = res["score"][nm]
        d["vs_result"] = {k: d["entries"][k] - s[k] for k in ("overall_all", "matched_groups_all")}
        d["reading"] = diag_reading(d)
        out["headsets"][nm] = d
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


# ---------------------------------------------------------------- the pre-check for independent merges

PRECHECK_ROWS = ("learned", "empty", "A", "A_by_true_match", "A_by_disfavorite", "best_per_failure")


def expected_scores(leaf: torch.Tensor, vis: torch.Tensor, n_invalid: int) -> dict:
    """Expected scores from the retry's leaf probabilities [N, 4, 4] under hints drawn independently per failure:
    overall (hint_pilot.per_tree's, over the 16 combinations), and matched groups, the probability that all four
    conditions' retries are acceptable (keep X > A > A2 on a match, revise X > B > B1 or B2 on a mismatch), the product
    of the conditions' acceptance probabilities; both over the valid trees whose requirement is visited plus the
    invalid first walks (counted as 0), as step 4's criterion values. Also the per-kind retry success and acceptance."""
    leaf = leaf.double()
    pt = hp.per_tree(leaf)
    match = torch.tensor(hfv.MATCH)
    acc = torch.where(match, leaf[..., hd.A2 - hd.A1], leaf[..., hd.B1 - hd.A1] + leaf[..., hd.B2 - hd.A1])  # [N, 4]
    v = vis.bool()
    denom = int(v.sum()) + n_invalid
    return {"overall": float(pt["overall"][v].sum() / denom), "matched_groups": float(acc[v].prod(1).sum() / denom),
            "overall_valid": float(pt["overall"][v].mean()), "match": float(pt["match"][v].mean()),
            "mismatch": float(pt["mismatch"][v].mean()),
            "acceptable": {"match": float(acc[v][:, match].mean()), "mismatch": float(acc[v][:, ~match].mean())}}


def favorite_rows(pf: torch.Tensor, qd: torch.Tensor, t7: torch.Tensor, match: torch.Tensor) -> dict:
    """The favorite's class distributions [B, 7] of the pre-check's rows on failures with the learned favorite pf and
    disfavorite qd [B, 7], tables t7 [B, 7, 7, 4], match [B]: the learned one; always empty; always A; A on a true match
    and empty otherwise; A where the disfavorite puts more mass on A1 than on A and empty otherwise; per failure the
    class maximizing the expected retry success given qd (A2 on a match, the mean of B1 and B2 on a mismatch; with
    0/1 tables the same class maximizes the acceptance probability)."""
    B = len(pf)
    one = lambda c: torch.nn.functional.one_hot(c, 7).to(pf)  # noqa: E731
    full = lambda c: one(torch.full((B,), c, dtype=torch.long, device=pf.device))  # noqa: E731
    pick = lambda m: torch.where(m[:, None], full(hd.A), full(hd.EMPTY))  # noqa: E731
    w = torch.where(match[:, None], torch.tensor([0.0, 1, 0, 0], device=pf.device),
                    torch.tensor([0.0, 0, 0.5, 0.5], device=pf.device)).to(pf)
    S = torch.einsum("bd,bfdt,bt->bf", qd, t7.to(pf), w)                                     # [B, 7] per favorite
    return {"learned": pf, "empty": full(hd.EMPTY), "A": full(hd.A), "A_by_true_match": pick(match),
            "A_by_disfavorite": pick(qd[:, hd.A1] > qd[:, hd.A]), "best_per_failure": one(S.argmax(-1))}


@torch.no_grad()
def precheck_headset(h, feats: list, v: str, E: torch.Tensor, n_invalid: int) -> dict:
    """The pre-check's rows on one mapped main head set: the learned disfavorite kept with its full class distribution,
    the favorite replaced; expected scores exactly from the per-failure tables."""
    was = h.training
    h.eval()
    L = {k: [] for k in PRECHECK_ROWS}
    vis = []
    for bt, fe in feats:
        rows = {k: [] for k in PRECHECK_ROWS}
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, "main", r, a)
            _, lp = class_lp(h, o1, hs, E, bt, False)
            p = lp.double().exp()
            match = torch.full((len(o1),), r == a, device=o1.device)
            t7 = bt["table7"].to(p)
            for k, F in favorite_rows(p[:, 0], p[:, 1], t7, match).items():
                rows[k].append(torch.einsum("bf,bd,bfdt->bt", F, p[:, 1], t7))
        for k, x in rows.items():
            L[k].append(torch.stack(x, 1))
        vis.append(fe["visited"])
    h.train(was)
    vis = torch.cat(vis).cpu().bool()
    return {k: expected_scores(torch.cat(x).cpu(), vis, n_invalid) for k, x in L.items()}


def precheck(run_dir: str, device: str = "cuda") -> dict:
    """The pre-check on a completed run's final weights (precheck.json in the run directory; loaded if present)."""
    path = os.path.join(run_dir, "precheck.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    res, gpu, ck, model, E, feats, ninv = _saved_run(run_dir, device)
    out = {"run": res["run"], "seed": res["seed"], "replicate": res["replicate"], "device": gpu, "step": ck["step"],
           "headsets": {}}
    for nm, (v, h) in _read_heads(model, ck, feats[0][0]["x"].device).items():
        d = precheck_headset(h, feats, v, E, ninv)
        d["vs_result"] = {"expected_valid": d["learned"]["overall_valid"] - res["score"][nm]["expected"]["mean"]}
        out["headsets"][nm] = d
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def print_precheck(D: list) -> dict:
    """Per run, and the range per seed: expected overall / matched groups per row."""
    D = sorted(D, key=lambda x: (x["seed"], x["replicate"]))
    names = [nm for nm in READ if all(nm in x["headsets"] for x in D)]
    print("| row | " + " | ".join(f"{nm} s{x['seed']} r{x['replicate']}" for nm in names for x in D) + " |")
    print("|" + "---|" * (1 + len(names) * len(D)))
    for k in PRECHECK_ROWS:
        print(f"| {k} | " + " | ".join(f"{_f(x['headsets'][nm][k]['overall'])} / "
                                       f"{_f(x['headsets'][nm][k]['matched_groups'])}" for nm in names for x in D) + " |")
    seeds = sorted({x["seed"] for x in D})
    out = {}
    print("\nRanges per seed (expected overall / matched groups):")
    print("| row | " + " | ".join(f"{nm} s{s}" for nm in names for s in seeds) + " |")
    print("|" + "---|" * (1 + len(names) * len(seeds)))
    for k in PRECHECK_ROWS:
        cells = []
        for nm in names:
            for s in seeds:
                xs = [x["headsets"][nm][k] for x in D if x["seed"] == s]
                o, g = [y["overall"] for y in xs], [y["matched_groups"] for y in xs]
                out[(k, nm, s)] = {"overall": (min(o), max(o)), "matched_groups": (min(g), max(g))}
                cells.append(f"{_f(min(o))}–{_f(max(o))} / {_f(min(g))}–{_f(max(g))}")
        print(f"| {k} | " + " | ".join(cells) + " |")
    dev = max(abs(x["headsets"][nm]["vs_result"]["expected_valid"]) for x in D for nm in names)
    print(f"\nThe learned row against result.json's expected success: largest difference {dev:.1e}")
    return out


def print_diag(D: list) -> dict:
    print("| run | head set | favorite on matched failures: p(empty) / p(A1) / p(A) | p(A1) > 0.5 | argmax entry A1: "
          "share, class argmax empty, p(A1) / p(empty) / top never-child entry | entries: overall / matched groups | "
          "classes: overall / matched groups | expected (softmax): overall / match / mismatch | objective J: match / "
          "mismatch | favorite off, matched groups: entries / classes | vs result.json | reading |")
    print("|" + "---|" * 12)
    for x in sorted(D, key=lambda x: (x["seed"], x["replicate"])):
        for nm, d in x["headsets"].items():
            f, ea = d["favorite_matched"], d["favorite_matched"]["entry_A1"]
            print(f"| s{x['seed']} r{x['replicate']} | {nm} | {_f(f['p']['empty'])} / {_f(f['p']['A1'])} / "
                  f"{_f(f['p']['A'])} | {_f(f['p_A1_above_half'])} | {_f(ea['share'])}, {_f(ea['class_argmax_empty'])}, "
                  f"{_f(ea['p_A1'])} / {_f(ea['p_empty'])} / {_f(ea['top_never_child'])} | "
                  f"{_f(d['entries']['overall_all'])} / {_f(d['entries']['matched_groups_all'])} | "
                  f"{_f(d['classes']['overall_all'])} / {_f(d['classes']['matched_groups_all'])} | "
                  f"{_f(d['expected']['overall'])} / {_f(d['expected']['match'])} / {_f(d['expected']['mismatch'])} | "
                  f"{_f(d['objective']['match'])} / {_f(d['objective']['mismatch'])} | "
                  f"{_f(d['fav_off_entries']['matched_groups_all'])} / {_f(d['fav_off_classes']['matched_groups_all'])} | "
                  f"{d['vs_result']['overall_all']:+.1e} / {d['vs_result']['matched_groups_all']:+.1e} | "
                  f"{'holds' if d['reading']['holds'] else 'does not hold'} |")
    hold = [d["reading"]["holds"] for x in D for d in x["headsets"].values()]
    verdict = bool(hold) and all(hold)
    print(f"\nThe reading (every run, oracle main and C1 main): {'confirmed' if verdict else 'not confirmed'} "
          f"({sum(hold)} of {len(hold)} hold)")
    return {"confirmed": verdict, "holds": sum(hold), "of": len(hold)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--diagnose", nargs="+", default=None)
    p.add_argument("--precheck", nargs="+", default=None)
    p.add_argument("--ceilings", nargs="+", default=None)
    for f in dataclasses.fields(LearnedConfig):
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
    if a.ceilings:
        ceilings(a.ceilings)
        return
    if a.diagnose:
        print_diag([diagnose(d, a.device) for d in a.diagnose])
        return
    if a.precheck:
        print_precheck([precheck(d, a.device) for d in a.precheck])
        return
    cfg = LearnedConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(LearnedConfig)})
    if cfg.mode == "pool":
        build_pool(cfg)
    else:
        train(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
