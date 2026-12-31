"""Does the shared merge keep A from the favorite? (docs/Shared_merge_discussion.md, draft 3, the reference;
looped_lm/extrap/README.md, "the shared merge", the design, the criteria, the readings and the predictions).
Sections 1-3 of the doc; section 4 is hint_pairs.py (--outcomes, --signal).

    python -m looped_lm.extrap.hint_merge --stages checkpoints/extrap/blrF_s0 [...]       (section 1; no training)
    python -m looped_lm.extrap.hint_merge --mode clone --source checkpoints/extrap/blrH_uniform_s0 --run_name blrMc_s0
    python -m looped_lm.extrap.hint_merge --mode fresh --source checkpoints/extrap/blrH_uniform_s0 --run_name blrMf_s0
    python -m looped_lm.extrap.hint_merge --mode ... --source ... --bench_steps 200   (the step time; nothing written)
    python -m looped_lm.extrap.hint_merge --report RUN_DIR [RUN_DIR ...]

Section 1, the staged probes (--stages, on a completed hint_favorite run and its source pilot; the pilot's main head
sets at its final step and the run's four at its own; the pilot's score trees): along the second merge, the record's
entries h1, h2, h3 (S0), o' (the floor), each head's output f1, f2 and both [f1; f2] (S1), W_f [f1; f2] (S2),
g * W_f [f1; f2] (S3), o'' raw (S4) and RMS-normalized (S4n); at each, the pilot's ridge probe for A and for A1 on
matched and on mismatched failures (fit on even trees, scored on odd) and the mean RMS per kind; at S4 the match probe;
each head's attention split by kind (hint_favorite.attention_split). Written to stages.json in the run's directory.

Sections 2 and 3 (one job per seed; the pilot's batches, objective, schedule and clipping per head set):
- clone: from the pilot's final step (10,000), C1 main; "clone": every parameter of the second merge copied into two
  merges, the favorite reading o'' from one and the disfavorite from the other (TwinHintHeads), each copy with the
  saved AdamW state, the projections and their state as saved, `empty` split by row; "continue": the pre-check's
  continue arm (hint_favorite.convert), a replica in the same job;
- fresh: from the pilot's step 0 (torch.manual_seed(seed), a HintHeads on the CPU, W_f scaled on the step-0 batch with
  C1 main's input, as the pilot): {shared, independent} x {original, balanced}; independent: that merge copied into
  both; balanced: loss weights 3/2 per matched failure and 3/4 per mismatched one (the pilot's normalizer, the number
  of visited failures); shared_original is the pilot replica.
Checks at the start, after first_check steps and every check_interval: the scores, check 1's quantities, the fraction
of steps clipped; every probe_interval (and at the start), the staged probes and the attention of each merge (the
copies: favorite, disfavorite; a shared head: shared). The final weights on the score trees: the scores with the
criterion (hint_favorite.meets), held-out types, check 1, the staged probes and the attention of each merge.
"""
import argparse
import copy
import dataclasses
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .exclusion import _f
from .retention_data import FIRST_NODE
from . import hint_data as hd
from . import hint_favorite as hfv
from . import hint_pilot as hp

MERGE_PARAMS = ("u_fail", "fb_norm", "fb_q", "fb_k", "fb_v", "null_k", "gate", "w_f")
NO_DECAY = ("u_fail", "null_k", "empty")                   # the pilot's rule (hp.param_groups), by the stripped name
MODES = ("clone", "fresh")
CELLS = {"clone": (("clone", "twin", False), ("continue", "shared", False)),
         "fresh": (("shared_original", "shared", False), ("shared_balanced", "shared", True),
                   ("independent_original", "twin", False), ("independent_balanced", "twin", True))}
W_MATCH, W_MISMATCH = 1.5, 0.75                            # the balanced mix: equal total weight, mean 1
STAGES = ("h1", "h2", "h3", "o1", "f1", "f2", "f", "S2", "S3", "S4", "S4n")
TARGETS = {"A": 0, "A1": 2}                               # columns of the tree's nodes (A, B, A1, A2, B1, B2)
READS, READS_S0, CHANCE = 0.8, 0.9, 0.2
SIGN_FAV_BELOW, SIGN_DIS_ABOVE, SHARING_FAV_ABOVE = 0.5, 0.8, 0.2
SIGNATURE_STEP = 5000
INDEP_BAL_KEEPS, NAMES_A_MISMATCH = 0.5, 0.5
SEEDS_NEEDED = 2
READINGS = {(True, False, True): "sharing alone", (False, True, True): "the early push of the mix alone",
            (False, False, True): "sign: sharing and the mix together", (False, False, False): "something else"}
MATCH = torch.tensor(hfv.MATCH)


# ---------------------------------------------------------------- the twin merges

def base_name(nm: str) -> str:
    """A twin head's parameter name without its copy prefix (merges.k.)."""
    return nm.split(".", 2)[2] if nm.startswith("merges.") else nm


class Merge(nn.Module):
    """The second merge alone (HintHeads' parameters under the same names, its methods unchanged)."""
    heads = hp.HintHeads.heads
    gate_of = hp.HintHeads.gate_of
    merge = hp.HintHeads.merge

    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        h = hp.HintHeads(width, eps)
        for nm in MERGE_PARAMS:
            setattr(self, nm, getattr(h, nm))


class TwinHintHeads(nn.Module):
    """A merge per slot (merges[0] the favorite's, merges[1] the disfavorite's) and SplitHintHeads' projections.
    merge gives o'' per slot [B, 2, W] (and the attention [B, 2 copies, 2 heads, 5]); logits takes it."""

    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.merges = nn.ModuleList([Merge(width, eps) for _ in range(2)])
        h = hp.HintHeads(width, eps)
        self.p_norm, self.p_q, self.p_k = h.p_norm, h.p_q, h.p_k
        self.empty_fav = nn.Parameter(torch.zeros(1, width))
        self.empty_dis = nn.Parameter(torch.zeros(1, width))

    def merge(self, o1: torch.Tensor, hs: torch.Tensor, return_attn: bool = False):
        outs = [m.merge(o1, hs, return_attn=True) for m in self.merges]
        o2 = torch.stack([o for o, _ in outs], 1)
        return (o2, torch.stack([a for _, a in outs], 1)) if return_attn else o2

    def logits(self, o2: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        out = []
        for s, e in enumerate((self.empty_fav, self.empty_dis)):
            x = o2 if o2.dim() == 2 else o2[:, s]
            q = self.p_q[s](self.p_norm[s](x))
            k = self.p_k[s](torch.cat([E, e], 0))
            out.append(q @ k.T / math.sqrt(q.shape[-1]))
        return torch.stack(out, 1)


def copies(h: nn.Module) -> dict:
    """The merges of a head set: a twin's two copies, or a shared head itself."""
    return {"favorite": h.merges[0], "disfavorite": h.merges[1]} if isinstance(h, TwinHintHeads) else {"shared": h}


def twin_state(sd: dict) -> dict:
    """A HintHeads (or SplitHintHeads) state as a TwinHintHeads state: each merge tensor cloned into both copies."""
    sd = hfv.split_state(sd) if "empty" in sd else dict(sd)
    out = {}
    for k, v in sd.items():
        if k.split(".")[0] in MERGE_PARAMS:
            for i in range(2):
                out[f"merges.{i}.{k}"] = v.clone()
        else:
            out[k] = v.clone()
    return out


def groups(h: nn.Module, weight_decay: float) -> list:
    """The pilot's two groups (no decay: 1-D tensors, u_fail, null_k, empty*), the rule read on the stripped name."""
    named = list(h.named_parameters())
    nd = lambda nm, p: p.ndim < 2 or base_name(nm).startswith(NO_DECAY)  # noqa: E731
    return [{"params": [p for nm, p in named if not nd(nm, p)], "weight_decay": weight_decay, "warmup": False},
            {"params": [p for nm, p in named if nd(nm, p)], "weight_decay": 0.0, "warmup": False}]


def new_opt(h: nn.Module, pcfg: dict):
    return torch.optim.AdamW(groups(h, pcfg["weight_decay"]), lr=pcfg["lr"], betas=(pcfg["beta1"], pcfg["beta2"]))


def clone_from(saved_heads: dict, saved_opt: dict, width: int, pcfg: dict, device) -> tuple:
    """(TwinHintHeads, AdamW) from a pilot head set's saved state: each copy with the saved weights and its own clone
    of the saved AdamW state (moments and step); the projections as saved; `empty` split by row."""
    by = hfv.state_by_name(saved_opt, width, pcfg)
    h = TwinHintHeads(width)
    h.load_state_dict(twin_state(saved_heads))
    h.to(device)
    opt = new_opt(h, pcfg)
    osd = opt.state_dict()
    names = hfv.group_names(h, opt.param_groups)
    osd["state"] = {i: {k: v.clone() if torch.is_tensor(v) else v for k, v in by[base_name(nm)].items()}
                    for i, nm in enumerate(names)}
    opt.load_state_dict(osd)
    return h, opt


@torch.no_grad()
def step0_head(P: dict, device, amp: bool) -> tuple:
    """The pilot's head set at step 0 (C1 main): torch.manual_seed(seed), HintHeads on the CPU, W_f scaled on the
    step-0 batch (hp.wf_scale)."""
    pcfg = P["pcfg"]
    torch.manual_seed(pcfg["seed"])
    h = hp.HintHeads(P["W"]).to(device)
    b0 = {k: x.to(device) for k, x in hd.episode_batch("train", pcfg["seed"], 0, pcfg["batch_size"], P["edges"], P["nt"],
                                                       policy=pcfg["policy"], failure_only=True).items()}
    f0 = hp.frozen_features(P["model"], P["c1"], b0, P["n"], P["iso"], P["nt"], amp, P["E"], conds=False)
    wf = hp.wf_scale(h, *hp.headset_input(f0, "c1", "main", "r", "a"))
    return h, wf


def loss_weights(match: torch.Tensor, balanced: bool):
    return torch.where(match, W_MATCH, W_MISMATCH).to(torch.float32) if balanced else None


def headset_loss(h: nn.Module, o1, hs, E, nodes, table, match, lab, balanced: bool) -> torch.Tensor:
    lp = hp.collapse(h.logits(h.merge(o1, hs), E), nodes)
    J = hp.objective(lp, table, hp.target_mask("main", match))
    w = loss_weights(match, balanced)
    return -((J if w is None else w * J) * lab).sum() / lab.sum().clamp(min=1)


# ---------------------------------------------------------------- the staged probes

@torch.no_grad()
def stage_tensors(m: nn.Module, feats: list, v: str) -> dict:
    """Every stage of one merge m (any module with heads, gate_of, w_f) on a set's features: {stage: [N, 4, D]}, with
    the trees' nodes and X."""
    was = m.training
    m.eval()
    rows = {k: [] for k in STAGES}
    nodes, xs = [], []
    for bt, fe in feats:
        per = {k: [] for k in STAGES}
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, "main", r, a)
            f, _ = m.heads(o1, hs)
            if isinstance(hs, hp.KV):                        # a value-split record: its stages h1-h3 are the keys
                hs = hs.keys
            W = o1.shape[-1]
            S2 = m.w_f(f)
            S3 = m.gate_of(o1, f) * S2
            S4 = o1.float() + S3
            vals = {"h1": hs[:, 0], "h2": hs[:, 1], "h3": hs[:, 2], "o1": o1, "f1": f[:, :W], "f2": f[:, W:], "f": f,
                    "S2": S2, "S3": S3, "S4": S4, "S4n": S4 / S4.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)}
            for k in STAGES:
                per[k].append(vals[k].float())
        for k in STAGES:
            rows[k].append(torch.stack(per[k], 1))
        nodes.append(bt["nodes"])
        xs.append(bt["x"])
    m.train(was)
    out = {k: torch.cat(x) for k, x in rows.items()}
    out["nodes"], out["x"] = torch.cat(nodes), torch.cat(xs)
    return out


def probe_kinds(X: torch.Tensor, nodes: torch.Tensor, x: torch.Tensor, E: torch.Tensor, col: int) -> dict:
    """The pilot's ridge probe (the nearest of the tree's seven names: X, A, B, A1, A2, B1, B2) for nodes[:, col] on
    X [N, 4, D], within each kind (fit on even trees, scored on odd)."""
    N = len(nodes)
    seven = torch.cat([x[:, None], nodes], 1)
    tgt = E[nodes[:, col] - FIRST_NODE]
    out = {}
    for kind, sel in (("match", MATCH), ("mismatch", ~MATCH)):
        k = int(sel.sum())
        Xk = X[:, sel.to(X.device)].reshape(N * k, -1)
        g = torch.arange(N, device=X.device).repeat_interleave(k)
        out[kind] = hp.ridge_probe(Xk, tgt.repeat_interleave(k, 0), E[seven - FIRST_NODE].repeat_interleave(k, 0),
                                   torch.full((N * k,), 1 + col, dtype=torch.long, device=X.device), g)
    return out


def rms_kinds(X: torch.Tensor) -> dict:
    r = X.double().pow(2).mean(-1).sqrt()                                              # [N, 4]
    return {"match": float(r[:, MATCH.to(X.device)].mean()), "mismatch": float(r[:, ~MATCH.to(X.device)].mean())}


def merge_report(m: nn.Module, feats: list, v: str, E: torch.Tensor, targets: dict = None) -> dict:
    """One merge's staged probes (A and A1 per kind, or the given targets: {name: column of the tree's nodes}; the RMS
    per kind; the match probe at S4) and its attention."""
    T = stage_tensors(m, feats, v)
    N = len(T["nodes"])
    st = {k: {**{t: probe_kinds(T[k], T["nodes"], T["x"], E, c) for t, c in (targets or TARGETS).items()},
              "rms": rms_kinds(T[k])}
          for k in STAGES}
    g = torch.arange(N, device=T["S4"].device)[:, None].expand(N, 4).reshape(-1)
    y = MATCH.to(T["S4"].device).long().repeat(N)
    return {"n": N, "stages": st, "match_S4": hp.logistic_probe(T["S4"].reshape(N * 4, -1), y, g),
            "attention": hfv.attention_split(m, feats, v)}


def headset_report(h: nn.Module, feats: list, v: str, E: torch.Tensor) -> dict:
    return {c: merge_report(m, feats, v, E) for c, m in copies(h).items()}


def stage_predictions(r: dict) -> dict:
    """Section 1's predictions on one merge's report (the README): A on h1 >= 0.9 on both kinds; A on matched failures
    at chance (<= 0.2) in the output of the head that reads h2 (the one not on h1) and at S2, S3, S4, S4n; A on
    mismatched failures reads (>= 0.8) at [f1; f2], S2, S3, S4, S4n; A1 on matched failures >= 0.9 on h3 and >= 0.8 at
    [f1; f2], S2, S3, S4, S4n."""
    s = r["stages"]
    other = "f" + str(2 - r["attention"]["h1_head"])                                   # heads 0, 1 -> f1, f2
    later = ("S2", "S3", "S4", "S4n")
    ge = lambda x, t: x is not None and x >= t - hp.EPS  # noqa: E731
    le = lambda x, t: x is not None and x <= t + hp.EPS  # noqa: E731
    return {"S0_A_both": all(ge(s["h1"]["A"][k], READS_S0) for k in ("match", "mismatch")),
            "A_match_chance_from_S1": all(le(s[k]["A"]["match"], CHANCE) for k in (other,) + later),
            "A_mismatch_reads": all(ge(s[k]["A"]["mismatch"], READS) for k in ("f",) + later),
            "A1_match_reads": ge(s["h3"]["A1"]["match"], READS_S0) and all(ge(s[k]["A1"]["match"], READS)
                                                                          for k in ("f",) + later),
            "the_head_reading_h2": other}


# ---------------------------------------------------------------- section 1 on existing weights

def stages(run_dir: str, device: str = "cuda", eval_bs: int = 256) -> dict:
    """Section 1 on a completed hint_favorite run and its source pilot: stages.json."""
    out_path = os.path.join(run_dir, "stages.json")
    if os.path.exists(out_path):
        print(f"{run_dir}: done ({out_path})", flush=True)
        with open(out_path) as f:
            return json.load(f)
    ckpt_path, rp = os.path.join(run_dir, "ckpt_latest.pt"), os.path.join(run_dir, "result.json")
    for p in (os.path.join(run_dir, "config.json"), rp, ckpt_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: missing (a completed hint_favorite run is needed)")
    with open(os.path.join(run_dir, "config.json")) as f:
        conf = json.load(f)
    with open(rp) as f:
        res = json.load(f)
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    if ck["step"] != res["end_step"]:
        raise ValueError(f"{ckpt_path}: at step {ck['step']}, the run's last step is {res['end_step']}")
    P = hfv.load_pilot(conf["hint_favorite"]["source"], dev)
    pcfg = P["pcfg"]
    b = hd.episode_set(pcfg["score_seed"], pcfg["score_trees"], P["edges"], P["nt"], pcfg["policy"])
    feats = hp.features_of_set(P["model"], P["c1"], b, P["n"], P["iso"], P["nt"], amp, P["E"], eval_bs, dev)
    out = {"run": res["run"], "seed": res["seed"], "source": res["source"], "pilot_step": P["ck"]["step"],
           "step": ck["step"], "headsets": {}}
    for v in ("c1", "oracle"):
        h = hp.HintHeads(P["W"]).to(dev)
        h.load_state_dict(P["ck"]["heads"][hp.hs_name(v, "main")])
        out["headsets"][f"pilot_{v}"] = {"variant": v, **headset_report(h, feats, v, P["E"])}
    for v, a in hfv.HEADSETS:
        h = hfv.SplitHintHeads(P["W"]).to(dev)
        h.load_state_dict(ck["heads"][hfv.hs_name(v, a)])
        out["headsets"][hfv.hs_name(v, a)] = {"variant": v, **headset_report(h, feats, v, P["E"])}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{run_dir}: stages.json written", flush=True)
    return out


def stages_read(r: dict) -> list:
    """The head sets section 1 reads: C1 (the pilot's and both arms), the oracle on s2 (both arms)."""
    keys = ["pilot_c1", "c1_continue", "c1_reset"] + (["oracle_continue", "oracle_reset"] if r["seed"] == 2 else [])
    return [k for k in keys if k in r["headsets"]]


# ---------------------------------------------------------------- sections 2 and 3

@dataclasses.dataclass
class MergeConfig:
    mode: str = ""
    source: str = ""                 # the pilot run (hint_pilot, uniform)
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    steps: int = 10000
    first_check: int = 100
    check_interval: int = 500
    probe_interval: int = 1000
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
        if self.mode not in MODES:
            raise ValueError(f"--mode must be one of {MODES}, got {self.mode!r}")
        if not self.source:
            raise ValueError("--source is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval ({self.check_interval})")
        if self.probe_interval < 1 or self.probe_interval % self.check_interval or self.steps % self.probe_interval:
            raise ValueError("probe_interval must be a multiple of check_interval dividing steps")
        if not 0 < self.first_check < self.check_interval:
            raise ValueError(f"first_check ({self.first_check}) must be in (0, check_interval)")
        if self.run_name and os.path.abspath(self.run_dir) == os.path.abspath(self.source.rstrip("/")):
            raise ValueError("the run's directory can't be its source")


def build(cfg: MergeConfig, P: dict, device, amp: bool) -> tuple:
    """({cell: head set}, {cell: AdamW}, start step, notes) for the mode."""
    pcfg, W = P["pcfg"], P["W"]
    heads, opts, notes = {}, {}, {}
    if cfg.mode == "clone":
        k = hp.hs_name("c1", "main")
        sh, so = P["ck"]["heads"][k], P["ck"]["optimizer"][k]
        heads["clone"], opts["clone"] = clone_from(sh, so, W, pcfg, device)
        heads["continue"], opts["continue"] = hfv.convert(sh, so, W, pcfg["seed"], pcfg, False, device)
        return heads, opts, P["ck"]["step"], notes
    h0, notes["wf_scale"] = step0_head(P, device, amp)
    for name, kind, _ in CELLS["fresh"]:
        if kind == "shared":
            heads[name] = copy.deepcopy(h0)
        else:
            heads[name] = TwinHintHeads(W)
            heads[name].load_state_dict(twin_state(h0.state_dict()))
            heads[name].to(device)
        opts[name] = new_opt(heads[name], pcfg)
    return heads, opts, 0, notes


def names_A_on_mismatch(s: dict) -> float:
    """The fraction of mismatched failures whose favorite (argmax class) is A (score_headset's hint counts)."""
    c = np.array(s["hint_counts"]["mismatch"])
    return float(c[hd.A].sum() / max(1, c.sum()))


def train(cfg: MergeConfig, stop_after: int = None) -> dict:
    """Section 2 (clone) or 3 (fresh) for one seed (resumes from its own checkpoint)."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    P = hfv.load_pilot(cfg.source, device)
    pcfg = P["pcfg"]
    if pcfg["policy"] != "uniform":
        raise ValueError(f"{cfg.source}: policy {pcfg['policy']}, the uniform pilot is needed")
    model, c1, n, iso, nt, E, table = P["model"], P["c1"], P["n"], P["iso"], P["nt"], P["E"], P["table"]
    heads, opts, start, notes = build(cfg, P, device, amp)
    cells = CELLS[cfg.mode]
    end = start + cfg.steps
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = start
    clipped = {c: [0, 0] for c, _, _ in cells}                   # since the last check: steps clipped, steps
    clipped_all = {c: [0, 0] for c, _, _ in cells}
    if not bench and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        for c in heads:
            heads[c].load_state_dict(ck["heads"][c])
            opts[c].load_state_dict(ck["optimizer"][c])
        step, clipped_all = ck["step"], ck["clipped"]
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    elif not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
            json.dump({"hint_merge": dataclasses.asdict(cfg), "hint_pilot": pcfg, "start_step": start, "end_step": end,
                       "walker_step": P["wstep"], "cells": [list(x) for x in cells], **notes}, f, indent=1)
        open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: {cfg.mode} from {cfg.source}, steps {start} to {end}, head sets "
          f"{', '.join(heads)}; seed {pcfg['seed']}", flush=True)
    check_set, score_feats = None, None

    def save():
        if bench:
            return
        ck = {"heads": {c: h.state_dict() for c, h in heads.items()},
              "optimizer": {c: o.state_dict() for c, o in opts.items()}, "step": step, "clipped": clipped_all,
              "config": dataclasses.asdict(cfg), "start_step": start}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    def check(at: int):
        nonlocal check_set
        if check_set is None:
            b = hd.episode_set(hp.EVAL_SEED, pcfg["check_trees"], P["edges"], nt, pcfg["policy"])
            check_set = hp.features_of_set(model, c1, b, n, iso, nt, amp, E, cfg.eval_bs, device)
        row = {"step": at, "check": {}}
        for c, h in heads.items():
            s = hp.score_headset(h, check_set, "c1", "main", table, E, False)
            k, t = clipped[c]
            row["check"][c] = {**hfv.check_summary(s), **hfv.favorite_check(h, check_set, "c1", table, E),
                               "clipped": k / t if t else None}
            clipped[c] = [0, 0]
        if (at - start) % cfg.probe_interval == 0:
            row["probes"] = {c: headset_report(h, check_set, "c1", E) for c, h in heads.items()}
        log(row)
        print(f"step {at}: " + "; ".join(
            f"{c} {_f(x['overall'])} (match {_f(x['match_retry'])}, p_A x 2049 on matches {_f(x['match']['pA_x2049'])})"
            for c, x in row["check"].items()), flush=True)

    def score_set(held: bool = False):
        nonlocal score_feats
        if held:
            b = hd.episode_set(pcfg["score_seed"], pcfg["score_trees"], P["edges"], nt, pcfg["policy"], held_out=True)
            return hp.features_of_set(model, c1, b, n, iso, nt, amp, E, cfg.eval_bs, device)
        if score_feats is None:
            b = hd.episode_set(pcfg["score_seed"], pcfg["score_trees"], P["edges"], nt, pcfg["policy"])
            score_feats = hp.features_of_set(model, c1, b, n, iso, nt, amp, E, cfg.eval_bs, device)
        return score_feats

    if not bench and step == start:
        check(start)
    loader = DataLoader(hd.EpisodeStream(pcfg["seed"], pcfg["batch_size"], step, P["edges"], nt, pcfg["policy"]),
                        batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses = {c: [] for c in heads}
    times = []
    for h in heads.values():
        h.train()
    total = start + cfg.bench_steps if bench else end
    while step < total:
        t0 = time.time()
        bt = {k: x.to(device, non_blocking=True) for k, x in next(it).items()}
        fe = hp.frozen_features(model, c1, bt, n, iso, nt, amp, E, conds=False)
        lab = fe["visited"].float()
        match = bt["r"] == bt["a"]
        o1, hs = hp.headset_input(fe, "c1", "main", "r", "a")
        for c, _, balanced in cells:
            hfv.set_lr(opts[c], step, start, pcfg)
            h = heads[c]
            loss = headset_loss(h, o1, hs, E, bt["nodes"], table, match, lab, balanced)
            opts[c].zero_grad(set_to_none=True)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(h.parameters(), pcfg["grad_clip"]))
            opts[c].step()
            losses[c].append(loss.item())
            hit = int(norm > pcfg["grad_clip"])
            clipped[c] = [clipped[c][0] + hit, clipped[c][1] + 1]
            clipped_all[c] = [clipped_all[c][0] + hit, clipped_all[c][1] + 1]
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        k = step - start
        if k % cfg.log_interval == 0:
            log({"step": step, "train/loss": {c: statistics.mean(y) for c, y in losses.items()},
                 "time/step_ms": 1000 * statistics.median(times)})
            losses = {c: [] for c in heads}
            times = []
        if k == cfg.first_check or k % cfg.check_interval == 0:
            check(step)
        if k % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {cfg.bench_steps} steps, {len(heads)} head sets ({cfg.mode}), median step {ms:.1f} ms over the "
              f"last {len(half)}; batch {pcfg['batch_size']}", flush=True)
        return {"step_ms": ms}
    save()
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    pil = P["res"]["score"][hp.hs_name("c1", "main")]
    res = {"run": cfg.run_name, "kind": "merge", "mode": cfg.mode, "source": cfg.source, "seed": pcfg["seed"],
           "start_step": start, "end_step": step, "status": "completed",
           "pilot": {"overall": pil["overall"]["mean"], "match_retry": pil["match"]["mean"],
                     "mismatch_retry": pil["mismatch"]["mean"]},
           "clipped": {c: (k / t if t else None) for c, (k, t) in clipped_all.items()},
           "score": {}, "held_out": {}, "check1_final": {}, "probes_final": {}}
    held = score_set(True)
    for c, h in heads.items():
        s = hp.score_headset(h, score_set(), "c1", "main", table, E, probes=False)
        res["score"][c] = {**s, **hfv.meets(s, res["pilot"]["mismatch_retry"]), "names_A_mismatch": names_A_on_mismatch(s)}
        res["held_out"][c] = hp.score_headset(h, held, "c1", "main", table, E, probes=False)
        res["check1_final"][c] = hfv.favorite_check(h, score_set(), "c1", table, E)
        res["probes_final"][c] = headset_report(h, score_set(), "c1", E)
    res["checks"] = [{"step": r["step"], **r["check"]} for r in rows if "check" in r]
    res["probes"] = [{"step": r["step"], **r["probes"]} for r in rows if "probes" in r]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- readings and the report

def _probe(rep: dict, copy_: str, kind: str, stage: str = "S4", target: str = "A"):
    return rep[copy_]["stages"][stage][target][kind]


def clone_signatures(r: dict) -> dict:
    """The clone's trajectories, read on the final weights (score trees): sign: the favorite's copy below 0.5 on A
    (mismatched) with the disfavorite's >= 0.8; sharing: the favorite's copy above 0.2 on A (matched)."""
    p = r["probes_final"]["clone"]
    fm, dm, fmatch = _probe(p, "favorite", "mismatch"), _probe(p, "disfavorite", "mismatch"), _probe(p, "favorite", "match")
    return {"fav_A_mismatch": fm, "dis_A_mismatch": dm, "fav_A_match": fmatch,
            "sign": fm is not None and dm is not None and fm < SIGN_FAV_BELOW and dm >= SIGN_DIS_ABOVE - hp.EPS,
            "sharing": fmatch is not None and fmatch > SHARING_FAV_ABOVE}


def fresh_signatures(r: dict) -> dict:
    """The 2 x 2's signatures: at step 5,000 (check trees) A in the favorite's o'' <= 0.2 on both kinds under
    independent + original and >= 0.5 on both under independent + balanced; at the end, independent + balanced's
    favorite names A on >= 0.5 of mismatched failures."""
    at = next((p for p in r["probes"] if p["step"] - r["start_step"] == SIGNATURE_STEP), None)
    out = {"step": None if at is None else at["step"]}
    if at is not None:
        io = [_probe(at["independent_original"], "favorite", k) for k in ("match", "mismatch")]
        ib = [_probe(at["independent_balanced"], "favorite", k) for k in ("match", "mismatch")]
        out.update({"indep_original_fav_A": io, "indep_balanced_fav_A": ib,
                    "indep_original_chance": all(x is not None and x <= CHANCE + hp.EPS for x in io),
                    "indep_balanced_keeps": all(x is not None and x >= INDEP_BAL_KEEPS - hp.EPS for x in ib)})
    na = r["score"]["independent_balanced"]["names_A_mismatch"]
    out.update({"indep_balanced_names_A_mismatch": na, "indep_balanced_names_A": na >= NAMES_A_MISMATCH - hp.EPS})
    return out


def compare(runs: list, controls: dict = None) -> dict:
    """Per mode: the cells passing (>= 2 of 3 seeds meeting the criterion), the reading and the signatures; the
    replicas against their controls (fresh: the pilot's result.json; clone: the pre-check's continue arm, when given)."""
    out = {}
    for mode in MODES:
        rs = sorted([r for r in runs if r["mode"] == mode], key=lambda r: r["seed"])
        if not rs:
            continue
        cells = [c for c, _, _ in CELLS[mode]]
        meets = {c: [r["seed"] for r in rs if r["score"][c]["meets"]] for c in cells}
        passes = {c: len(v) >= SEEDS_NEEDED for c, v in meets.items()}
        o = {"seeds": [r["seed"] for r in rs], "meets": meets, "passes": passes, "replica": {}}
        if mode == "clone":
            sig = {r["seed"]: clone_signatures(r) for r in rs}
            o["signatures"] = sig
            o["sign_seeds"] = sum(s["sign"] for s in sig.values())
            o["sharing_seeds"] = sum(s["sharing"] for s in sig.values())
            for r in rs:
                ctl = (controls or {}).get(r["seed"])
                if ctl is not None:
                    o["replica"][r["seed"]] = {k: r["score"]["continue"][k]["mean"] - ctl["score"]["c1_continue"][k]["mean"]
                                               for k in ("overall", "match", "mismatch")}
        else:
            pattern = (passes["independent_original"], passes["shared_balanced"], passes["independent_balanced"])
            o["pattern"] = pattern
            o["reading"] = READINGS.get(pattern, "another pattern: record it and look before reading anything")
            sig = {r["seed"]: fresh_signatures(r) for r in rs}
            o["signatures"] = sig
            o["sign_signature_seeds"] = sum(bool(s.get("indep_original_chance")) and bool(s.get("indep_balanced_keeps"))
                                            and s["indep_balanced_names_A"] for s in sig.values())
            for r in rs:
                o["replica"][r["seed"]] = {k: r["score"]["shared_original"][k]["mean"] - r["pilot"][kp]
                                           for k, kp in (("overall", "overall"), ("match", "match_retry"),
                                                         ("mismatch", "mismatch_retry"))}
        out[mode] = o
    if "clone" in out:
        out["predictions"] = {"clone_fails": not out["clone"]["passes"]["clone"]}
    if "fresh" in out:
        out.setdefault("predictions", {})
        out["predictions"]["fresh_sign_row"] = out["fresh"]["pattern"] == (False, False, True)
        out["predictions"]["fresh_sign_signatures"] = out["fresh"]["sign_signature_seeds"] >= SEEDS_NEEDED
    return out


def print_stages(r: dict) -> None:
    print(f"\n{r['run']} (staged probes): seed {r['seed']}, pilot step {r['pilot_step']}, run step {r['step']}; "
          f"read: {', '.join(stages_read(r))}")
    print("| head set, merge | stage | A: match / mismatch | A1: match / mismatch | RMS: match / mismatch |")
    print("|---|---|---|---|---|")
    for k, x in r["headsets"].items():
        for c, m in x.items():
            if c == "variant":
                continue
            for s in STAGES:
                st = m["stages"][s]
                print(f"| {k}, {c} | {s} | {_f(st['A']['match'])} / {_f(st['A']['mismatch'])} | {_f(st['A1']['match'])} / "
                      f"{_f(st['A1']['mismatch'])} | {_f(st['rms']['match'])} / {_f(st['rms']['mismatch'])} |")
    print("\n**Section 1's predictions** (each read head set; the head reading h2 is the one not on h1):")
    keys = ("S0_A_both", "A_match_chance_from_S1", "A_mismatch_reads", "A1_match_reads")
    for k in stages_read(r):
        m = r["headsets"][k]["shared"]
        p = stage_predictions(m)
        print(f"- {k} (head on h1: {m['attention']['h1_head']}; reading h2: {p['the_head_reading_h2']}): "
              + ", ".join(f"{q} {'holds' if p[q] else 'fails'}" for q in keys))


def print_run(r: dict) -> None:
    print(f"\n{r['run']} ({r['mode']}): seed {r['seed']}, from {r['source']}, steps {r['start_step']} to {r['end_step']}")
    print("| head set | overall | match (≥ 0.75) | mismatch (≥ threshold) | favorite off: drop | meets | favorite names A "
          "on mismatches | clipped | A in o'' (S4) per merge: match / mismatch |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c, s in r["score"].items():
        pr = r["probes_final"][c]
        cells = "; ".join(f"{m} {_f(pr[m]['stages']['S4']['A']['match'])} / {_f(pr[m]['stages']['S4']['A']['mismatch'])}"
                          for m in pr)
        print(f"| {c} | {_f(s['overall']['mean'])} | {_f(s['match']['mean'])} | {_f(s['mismatch']['mean'])} "
              f"(≥ {_f(s['mismatch_threshold'])}) | {_f(s['fav_drop'])} | {'yes' if s['meets'] else 'no'} | "
              f"{_f(s['names_A_mismatch'])} | {_f(r['clipped'][c])} | {cells} |")
    for p in r["probes"]:
        print(f"- step {p['step']}: " + "; ".join(
            f"{c}/{m} A {_f(x['stages']['S4']['A']['match'])}/{_f(x['stages']['S4']['A']['mismatch'])}"
            for c, ms in p.items() if c != "step" for m, x in ms.items()))


def report(dirs: list) -> dict:
    runs, stage_runs, controls = [], [], {}
    for d in dirs:
        sp, rp = os.path.join(d, "stages.json"), os.path.join(d, "result.json")
        if os.path.exists(sp):
            with open(sp) as f:
                stage_runs.append(json.load(f))
        if os.path.exists(rp):
            with open(rp) as f:
                r = json.load(f)
            if r.get("kind") == "merge":
                runs.append(r)
            elif r.get("kind") == "favorite":
                controls[r["seed"]] = r
    for r in sorted(stage_runs, key=lambda r: r["seed"]):
        print_stages(r)
    for r in sorted(runs, key=lambda r: (r["mode"], r["seed"])):
        print_run(r)
    c = compare(runs, controls)
    for mode in MODES:
        if mode not in c:
            continue
        o = c[mode]
        print(f"\n**{mode}** (seeds {o['seeds']}; a cell passes if ≥ {SEEDS_NEEDED} seeds meet all three conditions):")
        for k, v in o["passes"].items():
            print(f"- {k}: seeds meeting {o['meets'][k]}, {'passes' if v else 'fails'}")
        if mode == "clone":
            print(f"- signatures: sign in {o['sign_seeds']} seed(s), sharing in {o['sharing_seeds']}: "
                  + "; ".join(f"s{s}: favorite A mismatch {_f(x['fav_A_mismatch'])}, disfavorite {_f(x['dis_A_mismatch'])}, "
                              f"favorite A match {_f(x['fav_A_match'])}" for s, x in o["signatures"].items()))
        else:
            print(f"- **the reading:** {o['reading']} (independent + original, shared + balanced, independent + "
                  f"balanced: {o['pattern']})")
            print(f"- sign signatures in {o['sign_signature_seeds']} seed(s): " + "; ".join(
                f"s{s}: step {x['step']}, indep + original {x.get('indep_original_fav_A')}, indep + balanced "
                f"{x.get('indep_balanced_fav_A')}, names A on mismatches {_f(x['indep_balanced_names_A_mismatch'])}"
                for s, x in o["signatures"].items()))
        for s, x in o["replica"].items():
            print(f"- replica s{s} minus its control: " + ", ".join(f"{k} {x[k]:+.4f}" for k in x))
    if c.get("predictions"):
        print("\n**Predictions:**")
        for k, v in c["predictions"].items():
            print(f"- {k}: {'met' if v else 'missed'}")
    return c


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--stages", nargs="+", default=None)
    for f in dataclasses.fields(MergeConfig):
        p.add_argument(f"--{f.name}", type=int if f.type in ("int", int) else str, default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    if a.stages:
        for d in a.stages:
            print_stages(stages(d, a.device, a.eval_bs))
        return
    train(MergeConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(MergeConfig)}))


if __name__ == "__main__":
    main(sys.argv[1:])
