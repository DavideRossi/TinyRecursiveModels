"""The hintable walker, steps 2 and 3 (docs/Hintable_walker_proposal.md, the reference; looped_lm/extrap/README.md,
"Hintable walker, steps 2 and 3", the decisions and predictions): the learned walker, its gate, and the retry with
hand-supplied hints.

    python -m looped_lm.extrap.hint_walker --init checkpoints/extrap/blrA_s0 --seed 0 --run_name blrW_s0 [--steps 10000]
    python -m looped_lm.extrap.hint_walker --init checkpoints/extrap/blrA_s0 --bench_steps 200   (the step time)
    python -m looped_lm.extrap.hint_walker --report RUN_DIR [RUN_DIR ...]

The model: a copy of the stage A walker (--init, at its gated step) with one new token, the empty hint
(hint_forest.HINT_EMPTY, its row a random draw at the node rows' RMS), all of it trained; the query "Q: s f d ?";
iteration k decodes the current node a_{k-1} (iteration 1 copies s); the hard handoff; the query mask
(hint_forest.query_mask: each query sees the prompt and its own tokens).

Training (hint_forest.py, the forests and targets): the eligible-set loss at every iteration of the original
queries, -log sum_{v in A} p(v) over the walk's outputs (the node names and ⊥), teacher-forced on a uniformly drawn
eligible child; plus the consistency term, KL(stop-grad(p_ref) || p_orig) at every iteration k >= 2 where a slot
names a non-child of the current node, the reference the variant with those slots emptied (teacher-forced along the
original's path), weight cons_weight. A fixed number of steps; checks every check_interval steps (the gate on
check_forests forests, logged only).

The gate (the final checkpoint; score_forests held-out forests and the pilot's score trees, hint_data, in the
walker's format), each part >= 0.98 on both: (1) valid walks with empty hints (the greedy walk copies s, follows
edges, halts by fixed point at a leaf within n); (2) eligible choices at the forks of the greedy walk with hints:
all forks, three-way forks, a favorite at its own node, each a cell; (3) stability: at forks where a slot names a
non-child, the greedy choice equals the reference variant's, teacher-forced along the same walk. Also: how the
walker splits probability among eligible children.

Step 3 (the walker frozen; the pilot's score trees, all 16 combinations): the first attempt is the walker's greedy
walk from X with empty hints (its choices define A and A1; an invalid one fails every combination of its tree); the
retry's greedy walk with the deterministic column (avoid A1 on a match, avoid A on a mismatch) and the uniform
column (favor A and avoid A1; avoid A), classified by whole path (keep X > A > A2, revise X > B > B1 or B2, halted).
Passes: the deterministic column >= 0.98 of the 12 failures per tree.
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
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import DEAD_END, NODE_POOL
from ..model import LoopedLM, ModelConfig
from ..train import param_groups
from .data import EVAL_SEED, isolation
from .exclusion import _f, load_walker
from .frozen import frozen_readout, rms, walk_ids
from .retention_data import FIRST_NODE
from . import hint_data as hd
from . import hint_forest as hf

SCORE_SEED = 91234                  # the held-out forests
PILOT_SEED = 89012                  # the pilot's score trees (hint_pilot.SCORE_SEED)
LINE, SEEDS_NEEDED = 0.98, 3
V = NODE_POOL + 1                   # the walk's outputs: the names, then ⊥
SPLIT_BINS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 1.0 + 1e-9)


@dataclasses.dataclass
class WalkerConfig:
    init: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    seed: int = 0
    walker_step: int = 0
    steps: int = 10000
    batch_size: int = 128
    lr: float = 3e-4
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    cons_weight: float = 1.0
    commit_weight: float = 0.0
    check_interval: int = 500
    check_forests: int = 500
    score_forests: int = 2000
    score_seed: int = SCORE_SEED
    pilot_trees: int = 2000
    pilot_seed: int = PILOT_SEED
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0
    eval_bs: int = 64
    margins: int = 1
    resume_from: str = ""

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def validate(self) -> None:
        if not self.init:
            raise ValueError("--init is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.resume_from and os.path.abspath(self.resume_from) == os.path.abspath(self.run_dir):
            raise ValueError("resume_from must be another run's directory")
        if self.cons_weight < 0 or self.commit_weight < 0:
            raise ValueError("cons_weight and commit_weight must be >= 0")
        if self.score_seed == EVAL_SEED:
            raise ValueError(f"score_seed and the checks' seed {EVAL_SEED} must differ")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval ({self.check_interval})")


# ---------------------------------------------------------------- the model

def build_model(init: str, device, seed: int, walker_step: int = 0) -> tuple:
    """(model with the empty token, train config, data, n_max, the stage A step): a copy of the stage A walker,
    trainable, its vocabulary extended by HINT_EMPTY (a random row at the node rows' RMS)."""
    base, t, data, n, wstep = load_walker(init, device, walker_step)
    if base.config.vocab_size != hf.HINT_EMPTY:
        raise ValueError(f"the walker's vocabulary has {base.config.vocab_size} tokens, expected {hf.HINT_EMPTY}")
    cfg = base.config.to_dict()
    cfg["vocab_size"] = hf.VOCAB_SIZE
    model = LoopedLM(ModelConfig.from_dict(cfg)).to(device)
    sd = base.state_dict()
    W = sd["embed.weight"]
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    names = W[FIRST_NODE:FIRST_NODE + NODE_POOL].float()
    row = torch.randn(1, W.shape[1], generator=g).to(W.device)
    row = row / rms(row) * names.square().mean().sqrt()
    sd["embed.weight"] = torch.cat([W, row.to(W.dtype)], 0)
    model.load_state_dict(sd)
    model.train()
    return model, t, data, n, wstep


def widx(tok: torch.Tensor) -> torch.Tensor:
    """The walk-output index of node tokens (⊥: NODE_POOL); -1 stays -1."""
    return torch.where(tok < 0, tok, torch.where(tok == DEAD_END, NODE_POOL, tok - FIRST_NODE))


def run_queries(model, tok: torch.Tensor, qpos: torch.Tensor, n: int, isolate_targets: bool, amp: bool,
                teacher: torch.Tensor = None) -> torch.Tensor:
    """[B, Q, n, V] log-probabilities over the walk's outputs at every iteration (teacher: the hard handoff's
    nodes [B, Q, n - 1]; else its own argmax)."""
    wids = walk_ids(model.config.vocab_size, tok.device, True)
    out = []

    def readout(k, h):
        out.append(model.head(h)[..., wids].float().log_softmax(-1))
    pos = qpos.to(tok.device)[None].expand(len(tok), -1)
    with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
        frozen_readout(model, tok, pos, n, readout, hf.query_mask(tok, isolate_targets), "hard", teacher,
                       dead_end=True)
    return torch.stack(out, 2)


def losses(model, bt: dict, n: int, isolate_targets: bool, amp: bool) -> tuple:
    """(eligible-set loss, consistency term, {the number of consistency terms, the commitment term, the number of
    its forks}) for a training batch. The commitment term: the entropy of the walker's distribution renormalized
    over the eligible set, averaged over the eligible loss's positions with two or more eligible children."""
    lp = run_queries(model, bt["tok"], bt["qpos"][0], n, isolate_targets, amp, bt["teacher"])
    el = bt["elig"]
    ge = lp.gather(-1, widx(el).clamp(min=0)).masked_fill(el < 0, float("-inf"))                 # [B, Q, n, 3]
    g = ge.logsumexp(-1)                                                                           # [B, Q, n]
    m = bt["orig"][:, :, None] & (el[..., 0] >= 0)
    l_el = -g[m].mean()
    multi = m & ((el >= 0).sum(-1) >= 2)
    if bool(multi.any()):
        ok = el[multi] >= 0
        lq = ge[multi].log_softmax(-1).masked_fill(~ok, 0.0)
        ent = -(lq.exp().masked_fill(~ok, 0.0) * lq).sum(-1).mean()
    else:
        ent = lp.sum() * 0.0
    rm = bt["ref"] >= 0
    if bool(rm.any()):
        b, q, k = rm.nonzero(as_tuple=True)
        lo, lr = lp[b, q, k], lp[b, bt["ref"][rm], k].detach()
        cons = (lr.exp() * (lr - lo)).sum(-1).mean()
    else:
        cons = lp.sum() * 0.0
    return l_el, cons, {"n_cons": int(rm.sum()), "entropy": ent, "n_commit": int(multi.sum())}


# ---------------------------------------------------------------- the gate

def walk_check(dec: list, s: int, st: dict) -> dict:
    """The greedy walk dec (tokens, iterations 1 ... n) from s: {valid (copies s, follows edges, halts by fixed
    point at a leaf), halted_at, forks [(k, x, y)]: iteration k + 1 (0-based k) handed internal x chose y (the last
    one may be off the edges)}."""
    out = {"valid": False, "halted_at": None, "forks": [], "path": [dec[0]]}
    if dec[0] != s:
        return out
    for k in range(1, len(dec)):
        x, y = dec[k - 1], dec[k]
        if x in st["leaves"]:
            if y == x:
                out["valid"], out["halted_at"] = True, x
            return out
        cs = st["kids"].get(x)
        if cs is None:
            return out
        out["forks"].append((k, x, y))
        if y not in cs:
            return out
        out["path"].append(y)
    return out


def _rate(xs):
    return float(np.mean(xs)) if len(xs) else None


def _split_row(p: np.ndarray, el: list) -> tuple:
    """(the top eligible child's share of the eligible mass, the entropy within the eligible set, the mass
    outside it) from probabilities p over the walk's outputs."""
    pe = p[[e - FIRST_NODE for e in el]]
    tot = float(pe.sum())
    q = pe / max(tot, 1e-12)
    return float(q.max()), float(-(q * np.log(np.clip(q, 1e-12, None))).sum()), 1.0 - tot


def split_summary(rows: list) -> dict:
    """rows: (share, entropy, outside, ways)."""
    out = {}
    for name, sel in (("all", lambda r: True), ("two-way", lambda r: r[3] == 2), ("three-way", lambda r: r[3] == 3)):
        rs = [r for r in rows if sel(r)]
        if not rs:
            continue
        sh = np.array([r[0] for r in rs])
        out[name] = {"n": len(rs), "share_mean": float(sh.mean()), "entropy_mean": float(np.mean([r[1] for r in rs])),
                     "outside_mean": float(np.mean([r[2] for r in rs])),
                     "hist": np.histogram(sh, bins=SPLIT_BINS)[0].tolist()}
    return out


def new_acc() -> dict:
    return {"valid": [], "valid_by_height": {}, "elig": [], "three": [], "own": [], "by_tag": {}, "stable": [],
            "stable_in": [], "stable_off": [], "split_empty": [], "split_hint": [], "first": {"X": [], "A": []}}


def analyze(acc: dict, tok: list, starts, hints, dec: np.ndarray, tdec: np.ndarray, P: np.ndarray) -> None:
    """One prompt's queries into acc: dec [Q, n] the greedy decodes, tdec [Q, n] the argmax teacher-forced along
    each group's original greedy walk, P [Q, n, V] the greedy pass's probabilities; starts [J], hints [J, 2]."""
    st = hf.structure(tok)
    J = len(starts)
    for j in range(J):
        s, f, d = int(starts[j]), int(hints[j][0]), int(hints[j][1])
        qo, qe = hf.VARIANTS * j, hf.VARIANTS * j + 3
        we = walk_check([int(v) for v in dec[qe]], s, st)
        acc["valid"].append(we["valid"])
        acc["valid_by_height"].setdefault(str(hf.height(st, s)), []).append(we["valid"])
        for k, x, y in we["forks"]:
            if y in st["kids"].get(x, []):
                acc["split_empty"].append((*_split_row(P[qe, k], st["kids"][x]), len(st["kids"][x])))
                if J == 1 and k <= 2:
                    acc["first"]["X" if k == 1 else "A"].append(acc["split_empty"][-1])
        wo = walk_check([int(v) for v in dec[qo]], s, st)
        tree = hf.component(st, s)
        for k, x, y in wo["forks"]:
            el = hf.eligible(st, x, f, d)
            ok = y in el
            acc["elig"].append(ok)
            if len(st["kids"][x]) == 3:
                acc["three"].append(ok)
            if f == x:
                acc["own"].append(ok)
            acc["by_tag"].setdefault(hf.fork_tag(st, x, f, d), []).append(ok)
            if ok and len(el) >= 2:
                acc["split_hint"].append((*_split_row(P[qo, k], el), len(st["kids"][x])))
            rv = hf.ref_variant(st, x, f, d)
            if rv:
                same = int(tdec[qo + rv, k]) == y
                acc["stable"].append(same)
                nf, nd = hf.nonchild_slots(st, x, f, d)
                named = [h_ for h_, on in ((f, nf), (d, nd)) if on]
                acc["stable_in" if any(h_ in tree for h_ in named) else "stable_off"].append(same)


def finish(acc: dict, pilot: bool = False) -> dict:
    out = {"valid": _rate(acc["valid"]),
           "valid_by_height": {k: _rate(v) for k, v in sorted(acc["valid_by_height"].items())},
           "eligible": _rate(acc["elig"]), "eligible_three_way": _rate(acc["three"]),
           "eligible_favorite_at_own_node": _rate(acc["own"]),
           "eligible_by_tag": {k: {"n": len(v), "rate": _rate(v)} for k, v in acc["by_tag"].items()},
           "stable": _rate(acc["stable"]), "stable_in_tree": _rate(acc["stable_in"]),
           "stable_off_tree": _rate(acc["stable_off"]),
           "n": {"walks": len(acc["valid"]), "forks": len(acc["elig"]), "three_way": len(acc["three"]),
                 "favorite_at_own_node": len(acc["own"]), "stable": len(acc["stable"])},
           "split_empty": split_summary(acc["split_empty"]), "split_hints": split_summary(acc["split_hint"])}
    if pilot:
        out["split_pilot"] = {k: split_summary(v) for k, v in acc["first"].items()}
    out["cells"] = {"valid walks": out["valid"], "eligible, all forks": out["eligible"],
                    "eligible, three-way forks": out["eligible_three_way"],
                    "eligible, a favorite at its own node": out["eligible_favorite_at_own_node"], "stability": out["stable"]}
    out["passes"] = all(v is not None and v >= LINE - 1e-9 for v in out["cells"].values())
    return out


@torch.no_grad()
def gate_set(model, tok: torch.Tensor, qpos: torch.Tensor, starts: torch.Tensor, hints: torch.Tensor, n: int,
             isolate_targets: bool, amp: bool, bs: int, dev) -> dict:
    """The gate's three parts on prompts tok [N, S] whose queries come in groups of VARIANTS (the original, then
    the variants), one per start: starts [N, J], hints [N, J, 2]."""
    acc = new_acc()
    for i0, t, dec, tdec, P, _ in gate_passes(model, tok, qpos, n, isolate_targets, amp, bs, dev):
        for b in range(len(t)):
            analyze(acc, t[b].tolist(), starts[i0 + b].tolist(), hints[i0 + b].tolist(), dec[b], tdec[b], P[b])
    return finish(acc, pilot=starts.shape[1] == 1)


@torch.no_grad()
def gate_passes(model, tok: torch.Tensor, qpos: torch.Tensor, n: int, isolate_targets: bool, amp: bool, bs: int, dev,
                teacher_probs: bool = False):
    """Per batch of bs prompts: (i0, tokens, dec [b, Q, n] the greedy decodes, tdec [b, Q, n] the argmax
    teacher-forced along each group's original greedy walk, P the greedy pass's probabilities [b, Q, n, V], and the
    teacher-forced pass's if teacher_probs, else None)."""
    wids = walk_ids(model.config.vocab_size, dev, True)
    base = (torch.arange(len(qpos), device=dev) // hf.VARIANTS) * hf.VARIANTS
    for i0 in range(0, len(tok), bs):
        t = tok[i0:i0 + bs].to(dev)
        lp = run_queries(model, t, qpos, n, isolate_targets, amp)
        dec = wids[lp.argmax(-1)]                                                          # [b, Q, n]
        tf = run_queries(model, t, qpos, n, isolate_targets, amp, teacher=dec[:, base, :n - 1])
        ptf = tf.exp().cpu().numpy() if teacher_probs else None
        yield i0, t.cpu(), dec.cpu().numpy(), wids[tf.argmax(-1)].cpu().numpy(), lp.exp().cpu().numpy(), ptf


def forest_gate(model, seed: int, size: int, edges: int, nt: int, n: int, iso: bool, amp: bool, bs: int, dev) -> dict:
    b = hf.forest_batch("eval", seed, 0, size, edges, nt, n)
    return gate_set(model, b["tok"], b["qpos"][0], b["starts"], b["hints"], n, iso, amp, bs, dev)


def pilot_gate(model, trees: dict, seed: int, n: int, iso: bool, amp: bool, bs: int, dev) -> dict:
    g = hf.pilot_gate_set(trees, seed)
    return gate_set(model, g["tok"], g["qpos"], g["starts"], g["hints"], n, iso, amp, bs, dev)


# ---------------------------------------------------------------- step 3

@torch.no_grad()
def greedy_walks(model, prompt: torch.Tensor, queries: torch.Tensor, n: int, iso: bool, amp: bool, bs: int, dev,
                 p_at: int = None, top2_at: int = None, teacher: torch.Tensor = None):
    """[N, Q, n] greedy decodes (tokens) of queries [N, Q, 3] on prompts [N, P]; with p_at, also the probabilities
    over the walk's outputs at iteration p_at (0-based) [N, Q, V]; with top2_at (and no p_at), also the two most
    probable outputs at that iteration, (tokens [N, Q, 2], probabilities [N, Q, 2]). teacher [N, Q, n - 1]: the hard
    handoffs (-1: the iteration's own argmax); the decodes stay each iteration's own argmax."""
    out, ps = [], []
    wids = walk_ids(model.config.vocab_size, dev, True)
    for i0 in range(0, len(prompt), bs):
        tok, qpos = hf.with_queries(prompt[i0:i0 + bs], queries[i0:i0 + bs])
        lp = run_queries(model, tok.to(dev), qpos, n, iso, amp,
                         None if teacher is None else teacher[i0:i0 + bs].to(dev).long())
        out.append(wids[lp.argmax(-1)].cpu())
        if p_at is not None:
            ps.append(lp[:, :, p_at].exp().cpu())
        elif top2_at is not None:
            v, ix = lp[:, :, top2_at].topk(2, -1)
            ps.append((wids[ix].cpu(), v.exp().cpu()))
    dec = torch.cat(out).numpy()
    if p_at is not None:
        return dec, torch.cat(ps).numpy()
    if top2_at is not None:
        return dec, (torch.cat([t for t, _ in ps]).numpy(), torch.cat([p for _, p in ps]).numpy())
    return dec


def first_attempt(model, trees: dict, n: int, iso: bool, amp: bool, bs: int, dev, p_at: int = None) -> tuple:
    """Step 3's first attempt on the pilot's trees: (prompts, structures, labels, the first walk's probabilities at
    iteration p_at or None). The walker's greedy walk from X with empty hints; its own choices define A and A1, B
    the other child of X, A2 the other child of A, B1 and B2 the children of B in edge order; labels[i] is None
    when the first walk is invalid (a failure of every combination of its tree)."""
    prompt = hf.pilot_prompt(trees["tok"])
    N, E = len(prompt), hf.HINT_EMPTY
    X = trees["x"]
    q0 = torch.stack([X, torch.full_like(X, E), torch.full_like(X, E)], -1)[:, None]
    p1 = None
    if p_at is not None:
        first, p1 = greedy_walks(model, prompt, q0, n, iso, amp, bs, dev, p_at=p_at)
        first, p1 = first[:, 0], p1[:, 0]
    else:
        first = greedy_walks(model, prompt, q0, n, iso, amp, bs, dev)[:, 0]
    sts, labels = first_labels(prompt, X, first)
    return prompt, sts, labels, p1


def first_labels(prompt: torch.Tensor, X: torch.Tensor, first) -> tuple:
    """(structures, labels) of first walks first [N, n] (tokens) from X on prompts (first_attempt's labels)."""
    N = len(prompt)
    sts = [hf.structure(prompt[i].tolist()) for i in range(N)]
    labels = []
    for i in range(N):
        x, st = int(X[i]), sts[i]
        w = walk_check(first[i].tolist(), x, st)
        if w["valid"] and len(w["path"]) == 3:
            a, a1 = w["path"][1], w["path"][2]
            b = [c for c in st["kids"][x] if c != a][0]
            a2 = [c for c in st["kids"][a] if c != a1][0]
            labels.append({"X": x, "A": a, "A1": a1, "A2": a2, "B": b, "B1": st["kids"][b][0], "B2": st["kids"][b][1],
                           "Bs": set(st["kids"][b])})
        else:
            labels.append(None)
    return sts, labels


def classify(dec: list, lab: dict, st: dict) -> str:
    """A retry's whole path: keep (X > A > A2, halted), revise (X > B > B1 or B2, halted), or other."""
    w = walk_check(dec, lab["X"], st)
    if not w["valid"] or len(w["path"]) != 3:
        return "other"
    if w["path"] == [lab["X"], lab["A"], lab["A2"]]:
        return "keep"
    if w["path"][1] == lab["B"] and w["path"][2] in lab["Bs"]:
        return "revise"
    return "other"


def retry(model, trees: dict, n: int, iso: bool, amp: bool, bs: int, dev, rows: bool = False) -> dict:
    """Step 3 on the pilot's trees (module docstring); rows: also, per tree with a valid first walk, the first
    walk's top share at X and where the deterministic keep walk left X > A > A2."""
    prompt, sts, labels, p1 = first_attempt(model, trees, n, iso, amp, bs, dev, p_at=1 if rows else None)
    N, E = len(prompt), hf.HINT_EMPTY
    qs = [[[lab["X"], E, lab["A1"]], [lab["X"], E, lab["A"]], [lab["X"], lab["A"], lab["A1"]]] if lab
          else [[int(trees["x"][i]), E, E]] * 3 for i, lab in enumerate(labels)]
    dec = greedy_walks(model, prompt, torch.tensor(qs), n, iso, amp, bs, dev)
    keep_det, keep_uni, rev, valid = [], [], [], []
    for i in range(N):
        lab = labels[i]
        valid.append(lab is not None)
        if lab is None:
            keep_det.append(False)
            keep_uni.append(False)
            rev.append(False)
            continue
        cl = [classify(dec[i, q].tolist(), lab, sts[i]) for q in range(3)]
        keep_det.append(cl[0] == "keep")
        keep_uni.append(cl[2] == "keep")
        rev.append(cl[1] == "revise")
    kd, ku, rv, va = (np.array(v, dtype=float) for v in (keep_det, keep_uni, rev, valid))
    det, uni = (4 * kd + 8 * rv) / 12, (4 * ku + 8 * rv) / 12
    extra = {}
    if rows:
        extra["rows"] = []
        for i in range(N):
            lab = labels[i]
            if lab is None:
                continue
            x = lab["X"]
            path = walk_check(dec[i, 0].tolist(), x, sts[i])["path"]
            at = ("kept" if keep_det[i] else "other" if path[0] != x else "at X" if len(path) < 2 or path[1] != lab["A"]
                  else "at A" if len(path) < 3 or path[2] != lab["A2"] else "other")
            extra["rows"].append({"share_x": _split_row(p1[i], sts[i]["kids"][x])[0], "keep_deterministic": keep_det[i],
                                  "keep_uniform": keep_uni[i], "failed": at})
    return {**extra, "n": N, "first_valid": float(va.mean()), "keep_deterministic": float(kd.mean()),
            "keep_uniform": float(ku.mean()), "revise": float(rv.mean()),
            "deterministic": float(det.mean()), "deterministic_se": float(det.std() / math.sqrt(N)),
            "uniform": float(uni.mean()), "overall_deterministic": float(((4 * va + 4 * kd + 4 * rv) / 16).mean()),
            "overall_uniform": float(((4 * va + 4 * ku + 4 * rv) / 16).mean()),
            "passes": bool(det.mean() >= LINE - 1e-9)}


# ---------------------------------------------------------------- training

RECIPE = ("init", "seed", "walker_step", "batch_size", "lr", "warmup_steps", "weight_decay", "beta1", "beta2", "grad_clip",
          "cons_weight", "commit_weight")


def load_source(cfg: WalkerConfig, device) -> dict:
    """The checkpoint cfg.resume_from ends at (ckpt_latest.pt), refused unless its run completed, its recipe equals
    cfg's (RECIPE) and it ends before cfg.steps."""
    p = os.path.join(cfg.resume_from, "ckpt_latest.pt")
    if not os.path.exists(p) or not os.path.exists(os.path.join(cfg.resume_from, "result.json")):
        raise FileNotFoundError(f"{cfg.resume_from}: a completed run with ckpt_latest.pt is needed")
    ck = torch.load(p, map_location=device, weights_only=False)
    src = ck["config"]
    diff = [k for k in RECIPE if src.get(k, getattr(WalkerConfig, k)) != getattr(cfg, k)]
    if diff:
        raise ValueError(f"{cfg.resume_from}: the recipe differs in {diff}")
    if ck["step"] != src["steps"] or ck["step"] >= cfg.steps:
        raise ValueError(f"{p}: step {ck['step']} (its run's steps {src['steps']}), the new run's steps {cfg.steps}")
    return ck


def lr_at(step: int, cfg: WalkerConfig) -> float:
    return cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)


def train(cfg: WalkerConfig, stop_after: int = None) -> dict:
    """Train (or resume), then the gate and step 3; returns result.json's content."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        if cfg.margins:
            _margins(cfg)
            _pairs(cfg)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.manual_seed(cfg.seed)
    model, t, data, n, wstep = build_model(cfg.init, device, cfg.seed, cfg.walker_step)
    iso = isolation(t) == "targets"
    edges, nt = t["edges"], data.num_targets
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    if not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            step = ck["step"]
            print(f"resumed {cfg.run_dir} at step {step}", flush=True)
        else:
            start = None
            if cfg.resume_from:
                ck = load_source(cfg, device)
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["optimizer"])
                step = start = ck["step"]
                print(f"{cfg.run_dir}: from {cfg.resume_from} at step {step}", flush=True)
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"hint_walker": dataclasses.asdict(cfg), "walker_step": wstep, "n_max": n,
                           "num_params": model.num_params(), "isolate_targets": iso, "start_step": start}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: {model.num_params():,} parameters, from {cfg.init} (step {wstep}), n {n}, "
          f"{hf.STARTS} starts x {hf.VARIANTS} queries per prompt", flush=True)

    def save():
        if bench:
            return
        ck = {"model": model.state_dict(), "model_config": model.config.to_dict(), "optimizer": opt.state_dict(),
              "step": step, "config": dataclasses.asdict(cfg), "walker_step": wstep}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    loader = DataLoader(hf.ForestStream(cfg.seed, cfg.batch_size, step, edges, nt, n), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    acc = {"el": [], "cons": [], "ent": []}
    times = []
    model.train()
    total = cfg.bench_steps if bench else cfg.steps
    while step < total:
        t0 = time.time()
        bt = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        l_el, cons, info = losses(model, bt, n, iso, amp)
        loss = l_el + cfg.cons_weight * cons + cfg.commit_weight * info["entropy"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        acc["el"].append(l_el.item())
        acc["cons"].append(cons.item())
        acc["ent"].append(info["entropy"].item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/eligible": statistics.mean(acc["el"]), "train/consistency": statistics.mean(acc["cons"]),
                 "train/entropy": statistics.mean(acc["ent"]),
                 "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            acc, times = {"el": [], "cons": [], "ent": []}, []
        if step % cfg.check_interval == 0:
            model.eval()
            c = forest_gate(model, EVAL_SEED, cfg.check_forests, edges, nt, n, iso, amp, cfg.eval_bs, device)
            model.train()
            log({"step": step, "check": {k: c[k] for k in ("cells", "passes", "valid_by_height", "stable_in_tree",
                                                         "stable_off_tree")}})
            print(f"step {step}: " + ", ".join(f"{k} {_f(v)}" for k, v in c["cells"].items()), flush=True)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {step} steps, median step {ms:.1f} ms over the last {len(half)}; batch {cfg.batch_size} "
              f"prompts x {hf.STARTS * hf.VARIANTS} queries", flush=True)
        return {"step_ms": ms}
    save()
    model.eval()
    trees = hd.episode_set(cfg.pilot_seed, cfg.pilot_trees, edges, nt, "deterministic")
    res = {"run": cfg.run_name, "seed": cfg.seed, "init": cfg.init, "walker_step": wstep, "status": "completed",
           "cons_weight": cfg.cons_weight, "commit_weight": cfg.commit_weight, "resume_from": cfg.resume_from,
           "end_step": step, "num_params": model.num_params(), "n_max": n,
           "gate_forests": forest_gate(model, cfg.score_seed, cfg.score_forests, edges, nt, n, iso, amp, cfg.eval_bs, device),
           "gate_pilot": pilot_gate(model, trees, cfg.pilot_seed, n, iso, amp, cfg.eval_bs, device),
           "retry": retry(model, trees, n, iso, amp, cfg.eval_bs, device)}
    res["gate_passes"] = res["gate_forests"]["passes"] and res["gate_pilot"]["passes"]
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        res["checks"] = [r for r in (json.loads(line) for line in f) if "check" in r]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    if cfg.margins:
        _margins(cfg)
        _pairs(cfg)
    return res


def _pairs(cfg: WalkerConfig) -> None:
    """The 49 hint pairs (hint_pairs.py) on the final checkpoint: pairs.json."""
    from .hint_pairs import evaluate
    evaluate(cfg.run_dir, cfg.device, cfg.eval_bs)


def _margins(cfg: WalkerConfig) -> None:
    """The margin check (hint_margin.py) on the final checkpoint: margins.json."""
    from .hint_margin import evaluate
    evaluate(cfg.run_dir, cfg.device, cfg.eval_bs)


# ---------------------------------------------------------------- the report

def _split_line(s: dict) -> str:
    return "; ".join(f"{k} (n {v['n']}): top share {_f(v['share_mean'])}, entropy {_f(v['entropy_mean'])}, outside "
                     f"{_f(v['outside_mean'])}, hist {v['hist']}" for k, v in s.items()) or "–"


def arm(r: dict) -> str:
    """The arm by its weights (runs before the arms carry neither: consistency 1, no commitment); a run started from
    another's checkpoint (resume_from) also by its steps."""
    cw, mw = r.get("cons_weight", 1.0), r.get("commit_weight", 0.0)
    a = {(1.0, 0.0): "main", (1.0, 0.1): "commit", (5.0, 0.0): "consist", (5.0, 0.1): "both"}.get(
        (cw, mw), f"consistency {cw:g}, commitment {mw:g}")
    return f"{a}, {r['end_step']:,} steps" if r.get("resume_from") else a


def print_run(r: dict) -> None:
    print(f"\n{r['run']} ({arm(r)}: consistency weight {r.get('cons_weight', 1.0):g}, commitment weight "
          f"{r.get('commit_weight', 0.0):g}): seed {r['seed']}, {r['end_step']} steps, from {r['init']} (step {r['walker_step']}). "
          f"The gate {'passes' if r['gate_passes'] else 'fails'}; step 3 "
          f"{'passes' if r['retry']['passes'] else 'fails'}.")
    print("| set | valid walks | eligible: all / three-way / favorite at its own node | stability: all / in-tree / "
          "off-tree | forks (three-way, own node, stability) | passes |")
    print("|---|---|---|---|---|---|")
    for name, key in (("held-out forests", "gate_forests"), ("the pilot's trees", "gate_pilot")):
        g = r[key]
        print(f"| {name} | {_f(g['valid'])} | {_f(g['eligible'])} / {_f(g['eligible_three_way'])} / "
              f"{_f(g['eligible_favorite_at_own_node'])} | {_f(g['stable'])} / {_f(g['stable_in_tree'])} / "
              f"{_f(g['stable_off_tree'])} | {g['n']['forks']} ({g['n']['three_way']}, {g['n']['favorite_at_own_node']}, "
              f"{g['n']['stable']}) | {'yes' if g['passes'] else 'no'} |")
    g = r["gate_forests"]
    print("- valid walks by the start's height: " + ", ".join(f"{k}: {_f(v)}" for k, v in g["valid_by_height"].items()))
    print("- eligible by fork tag: " + "; ".join(f"{k} {_f(v['rate'])} (n {v['n']})" for k, v in g["eligible_by_tag"].items()))
    print("- the split, empty hints: " + _split_line(g["split_empty"]))
    print("- the split, with hints: " + _split_line(g["split_hints"]))
    sp = r["gate_pilot"].get("split_pilot", {})
    print("- the split on the pilot's trees: " + "; ".join(f"at {k}: {_split_line(v)}" for k, v in sp.items()))
    ch = [c for c in r.get("checks", []) if c["step"] % 2000 == 0]
    if ch:
        print("- checks every 2,000 steps (stability / eligible, all forks): " + ", ".join(
            f"{c['step']}: {_f(c['check']['cells']['stability'])} / {_f(c['check']['cells']['eligible, all forks'])}"
            for c in ch))
    t = r["retry"]
    print(f"- step 3: the deterministic column {_f(t['deterministic'])} ± {_f(t['deterministic_se'])} (≥ 0.98), the "
          f"uniform column {_f(t['uniform'])}; keep {_f(t['keep_deterministic'])} / {_f(t['keep_uniform'])}, revise "
          f"{_f(t['revise'])}; first walks valid {_f(t['first_valid'])}; overall {_f(t['overall_deterministic'])} / "
          f"{_f(t['overall_uniform'])}")


ARMS = ("main", "commit", "consist", "both")


def report(run_dirs: list) -> dict:
    runs = []
    for d in run_dirs:
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            print(f"{d}: no result.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    order = lambda r: (ARMS.index(arm(r).split(",")[0]) if arm(r).split(",")[0] in ARMS else len(ARMS), arm(r),  # noqa: E731
                       r["seed"])
    runs.sort(key=order)
    for r in runs:
        print_run(r)
    out = {}
    print("\n| arm | seed | valid walks | eligible: all / three-way / own node | stability: forests / pilot's trees | "
          "step 3, deterministic / uniform | gate |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        g, gp, t = r["gate_forests"], r["gate_pilot"], r["retry"]
        print(f"| {arm(r)} | s{r['seed']} | {_f(min(g['valid'], gp['valid']))} | {_f(g['eligible'])} / "
              f"{_f(g['eligible_three_way'])} / {_f(g['eligible_favorite_at_own_node'])} | {_f(g['stable'])} / "
              f"{_f(gp['stable'])} | {_f(t['deterministic'])} / {_f(t['uniform'])} | {'passes' if r['gate_passes'] else 'fails'} |")
    for a in dict.fromkeys(arm(r) for r in runs):
        rs = [r for r in runs if arm(r) == a]
        weakest = {}
        for r in rs:
            for key in ("gate_forests", "gate_pilot"):
                for k, v in r[key]["cells"].items():
                    weakest.setdefault(k, []).append(v)
        stab = sum(all(r[k]["cells"]["stability"] is not None and r[k]["cells"]["stability"] >= LINE - 1e-9
                       for k in ("gate_forests", "gate_pilot")) for r in rs)
        o = {"runs": len(rs), "gate": sum(r["gate_passes"] for r in rs), "step3": sum(r["retry"]["passes"] for r in rs),
             "stability_passes": stab,
             "cells_min": {k: min((x for x in v if x is not None), default=None) for k, v in weakest.items()}}
        out[a] = o
        print(f"\n**{a}, the gate** passes in {o['gate']} of {len(rs)}; the stability cell (both sets) in {stab} of "
              f"{len(rs)}; " + ", ".join(f"{k} lowest {_f(v)}" for k, v in o["cells_min"].items()))
        print(f"**{a}, step 3, the deterministic column** ≥ 0.98 in {o['step3']} of {len(rs)}: "
              + " / ".join(_f(r["retry"]["deterministic"]) for r in rs)
              + "; the uniform column " + " / ".join(_f(r["retry"]["uniform"]) for r in rs))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    for f in dataclasses.fields(WalkerConfig):
        typ = {int: int, float: float}.get(f.type, str)
        p.add_argument(f"--{f.name}", type=typ, default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    train(WalkerConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(WalkerConfig)}))


if __name__ == "__main__":
    main(sys.argv[1:])
