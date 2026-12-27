"""Why the uniform pilot's head never used the favorite (docs/Unused_favorite_discussion.md, draft 4, the reference;
looped_lm/extrap/README.md, "Why the uniform head never used the favorite", the design, the criterion, the readings
and the predictions). The doc's B, C, D, E, F, G are the code's A, B, A1, A2, B1, B2: "favor B" is class A.

    python -m looped_lm.extrap.hint_favorite --check1 checkpoints/extrap/blrH_uniform_s0 [...]
    python -m looped_lm.extrap.hint_favorite --source checkpoints/extrap/blrH_uniform_s0 --run_name blrF_s0
    python -m looped_lm.extrap.hint_favorite --source ... --bench_steps 200      (the step time; nothing written)
    python -m looped_lm.extrap.hint_favorite --report RUN_DIR [RUN_DIR ...]      (blrF runs and/or pilot runs)
    python -m looped_lm.extrap.hint_favorite --attention checkpoints/extrap/blrF_s0 [...]

Check 1 (no training): the pilot's main head sets (C1 and oracle) at their final step, on the pilot's score trees,
per (tree, condition) (the head's input depends only on these; weights 2 per match and 4 per mismatch; trees whose
requirement walk missed left out, as in the pilot), from the 49-pair table:
- R_f, the retry's success with the favorite's class fixed at f, over the disfavorite's distribution and the targets
  (A2 on a match; B1, B2 on a mismatch); R = sum_f p_f R_f;
- the slope (R_A - R_empty) / R and the logit gradient p_A (R_A / R - 1) (R < 1e-6: left out of both, counted);
- their means per kind, "everywhere" (1/3 the matched mean + 2/3 the mismatched) and "matches only" (1/3 the matched);
- p_A x 2049 per kind (arithmetic and geometric means) and the ratio of the arithmetic means;
- the disfavorite's probability on A on mismatches and on A1 on matches;
- the pilot's ridge probe for A on o'' within each kind (fit on even trees, scored on odd; all trees, as the pilot).
Written to favorite_check.json in the pilot's directory.

Check 2: per seed, four head sets on the same batches (the stream from the source's final step on), for 10,000 more
steps: {c1, oracle} x {continue, reset}. Both arms split the shared `empty` [2, W] into empty_fav and empty_dis,
each row keeping its AdamW moments and step. Continue: weights and optimizer state as saved. Reset: the favorite's
p_norm, p_q, p_k and empty_fav restart as at the pilot's step 0 (torch.manual_seed(seed), a fresh HintHeads on the
CPU: the pilot's own initial values), with no optimizer state and the pilot's warmup in their own param groups;
nothing else warms up. Checks (check 1's quantities, the retries, overall) on the pilot's check trees at the
restart, after 100 steps and every 500; the final weights scored as the pilot scores them (slot ablation, probes,
held-out types) and check 1 again on the score trees.

The attention check (no training; README, "A mechanism check"): for a check 2 run, on the pilot's score trees, each
feedback head's attention (null, h1, h2, h3, the outcome) averaged over the visited trees' matched conditions, over
their mismatched ones and over all four, for the pilot's main head sets (its final step) and the run's four head sets
(its final step). The head that attends to h1 is the one with the larger attention to h1 over all four conditions;
the prediction: there, below 0.1 on matched failures and above 0.8 on mismatched ones. Written to
attention_split.json in the run's directory.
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
from torch import nn
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import NODE_POOL
from .data import isolation
from .exclusion import _f, load_walker
from .retention_data import FIRST_NODE
from . import hint_data as hd
from . import hint_pilot as hp

ARMS = ("continue", "reset")
HEADSETS = [(v, a) for v in ("c1", "oracle") for a in ARMS]
ENTRIES = NODE_POOL + 1                                   # the 2,048 names and empty: uniform is 1 / 2049
R_MIN = 1e-6
STUCK = 0.1                                               # p_A below a tenth of 1/2049
MATCH_LINE, MISMATCH_MARGIN, FAV_DROP = 0.75, 0.03, 0.05
RESET_LINE = 0.70
SEEDS_NEEDED = 2
RESET_PARAMS = ("p_norm.0.weight", "p_q.0.weight", "p_k.0.weight", "empty_fav")
MATCH = [r == a for r, a in hp.CONDS]
ATT_ENTRIES = ("null", "h1", "h2", "h3", "outcome")
ATT_MATCH_BELOW, ATT_MISMATCH_ABOVE = 0.1, 0.8


def hs_name(v: str, a: str) -> str:
    return f"{v}_{a}"


@dataclasses.dataclass
class FavConfig:
    source: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    steps: int = 10000                                    # more steps after the source's last
    first_check: int = 100
    check_interval: int = 500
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
        if not self.source:
            raise ValueError("--source is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval ({self.check_interval})")
        if not 0 < self.first_check < self.check_interval:
            raise ValueError(f"first_check ({self.first_check}) must be in (0, check_interval)")
        if self.run_name and os.path.abspath(self.run_dir) == os.path.abspath(self.source.rstrip("/")):
            raise ValueError("the run's directory can't be its source")


# ---------------------------------------------------------------- the split and the reset

class SplitHintHeads(hp.HintHeads):
    """HintHeads with the two slots' empty vectors as two parameters (empty_fav, empty_dis), the same function."""

    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__(width, eps)
        del self.empty
        self.empty_fav = nn.Parameter(torch.zeros(1, width))
        self.empty_dis = nn.Parameter(torch.zeros(1, width))

    def logits(self, o2: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        out = []
        for s, e in enumerate((self.empty_fav, self.empty_dis)):
            q = self.p_q[s](self.p_norm[s](o2))
            k = self.p_k[s](torch.cat([E, e], 0))
            out.append(q @ k.T / math.sqrt(q.shape[-1]))
        return torch.stack(out, 1)


def split_state(sd: dict) -> dict:
    """HintHeads' state dict with `empty` [2, W] as empty_fav, empty_dis [1, W]."""
    sd = dict(sd)
    e = sd.pop("empty")
    sd["empty_fav"], sd["empty_dis"] = e[0:1].clone(), e[1:2].clone()
    return sd


def group_names(heads: nn.Module, groups: list) -> list:
    """The parameter names in the order an optimizer over these groups indexes them."""
    name = {id(p): nm for nm, p in heads.named_parameters()}
    return [name[id(p)] for g in groups for p in g["params"]]


def make_groups(heads: SplitHintHeads, weight_decay: float, reset: bool) -> list:
    """The pilot's two groups (hp.param_groups); in the reset arm the reset parameters move to their own two groups
    (with and without weight decay, as the pilot's rule), marked warmup."""
    base = hp.param_groups(heads, weight_decay)
    if not reset:
        return [{**g, "warmup": False} for g in base]
    ids = {id(p) for nm, p in heads.named_parameters() if nm in RESET_PARAMS}
    out = []
    for g in base:
        out.append({**g, "params": [p for p in g["params"] if id(p) not in ids], "warmup": False})
    for g in base:
        out.append({**g, "params": [p for p in g["params"] if id(p) in ids], "warmup": True})
    return [g for g in out if g["params"]]


def fresh_favorite(width: int, seed: int) -> dict:
    """The favorite's reset tensors as at the pilot's step 0: torch.manual_seed(seed), a fresh HintHeads on the CPU
    (the pilot builds every head set this way, before .to(device))."""
    torch.manual_seed(seed)
    h = hp.HintHeads(width)
    sd = split_state(h.state_dict())
    return {k: sd[k] for k in RESET_PARAMS}


def state_by_name(saved_opt: dict, width: int, cfg: dict) -> dict:
    """A pilot head set's saved AdamW state by parameter name, every tensor cloned, `empty` split by row into
    empty_fav and empty_dis (each with the step)."""
    old = hp.HintHeads(width)
    old_names = group_names(old, hp.param_groups(old, cfg["weight_decay"]))
    st = saved_opt["state"]
    if len(old_names) != len(saved_opt["param_groups"][0]["params"]) + len(saved_opt["param_groups"][1]["params"]):
        raise ValueError("the saved optimizer doesn't match the pilot's parameter groups")
    # cloned: load_state_dict keeps tensors already on the right device and dtype, so two arms converted from the
    # same saved state would otherwise share (and both update) the same moments
    by_name = {nm: {k: v.clone() if torch.is_tensor(v) else v for k, v in st[i].items()}
               for i, nm in enumerate(old_names) if i in st}
    if len(by_name) != len(old_names):
        raise ValueError(f"the saved optimizer holds state for {len(by_name)} of {len(old_names)} parameters")
    if "empty" in by_name:
        e = by_name.pop("empty")
        for j, nm in enumerate(("empty_fav", "empty_dis")):
            by_name[nm] = {k: (v[j:j + 1].clone() if k in ("exp_avg", "exp_avg_sq") else v.clone()) for k, v in e.items()}
    return by_name


def convert(saved_heads: dict, saved_opt: dict, width: int, seed: int, cfg: dict, reset: bool, device) -> tuple:
    """(SplitHintHeads, AdamW) from a pilot head set's saved heads and optimizer state: `empty` split by row with its
    moments and step; reset: the favorite's tensors fresh (fresh_favorite), their state dropped, their own groups."""
    by_name = state_by_name(saved_opt, width, cfg)
    h = SplitHintHeads(width)
    sd = split_state(saved_heads)
    if reset:
        sd.update(fresh_favorite(width, seed))
    h.load_state_dict(sd)
    h.to(device)
    opt = torch.optim.AdamW(make_groups(h, cfg["weight_decay"], reset), lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]))
    osd = opt.state_dict()
    names = group_names(h, opt.param_groups)
    osd["state"] = {i: by_name[nm] for i, nm in enumerate(names) if not (reset and nm in RESET_PARAMS)}
    opt.load_state_dict(osd)
    return h, opt


def set_lr(opt, step: int, start: int, pcfg: dict) -> None:
    """The pilot's schedule (lr_at) for every group; the warmup groups warm up again from the restart."""
    for g in opt.param_groups:
        if g["warmup"]:
            g["lr"] = pcfg["lr"] * min(1.0, (step - start + 1) / pcfg["warmup_steps"])
        else:
            g["lr"] = pcfg["lr"] * min(1.0, (step + 1) / pcfg["warmup_steps"])


# ---------------------------------------------------------------- check 1

def quantities(lp: torch.Tensor, table: torch.Tensor) -> dict:
    """Per (tree, condition) from the class log-probabilities lp [N, 4, 2, 7] (conditions as hp.CONDS): {R_f [N, 4, 7],
    R, slope, grad, p_A (the favorite on A), dis_A, dis_A1 [N, 4]}."""
    p = lp.double().exp()
    t = table.double()
    out = {k: [] for k in ("R_f", "R")}
    for c, m in enumerate(MATCH):
        tm = hp.target_mask("main", torch.tensor([m]))[0].to(t)
        M = (t * tm).sum(-1) / tm.sum()                                                 # [7, 7]
        Rf = p[:, c, 1] @ M.T                                                            # [N, 7]: sum_d p_d M[f, d]
        out["R_f"].append(Rf)
        out["R"].append((p[:, c, 0] * Rf).sum(-1))
    Rf, R = torch.stack(out["R_f"], 1), torch.stack(out["R"], 1)
    pA = p[..., 0, hd.A]
    safe = R.clamp_min(1e-300)
    return {"R_f": Rf, "R": R, "slope": (Rf[..., hd.A] - Rf[..., hd.EMPTY]) / safe, "grad": pA * (Rf[..., hd.A] / safe - 1),
            "p_A": pA, "dis_A": p[..., 1, hd.A], "dis_A1": p[..., 1, hd.A1]}


def summarize(q: dict, vis: torch.Tensor) -> dict:
    """The means per kind over the visited trees, the two summaries, p_A x 2049 and the disfavorite's probabilities."""
    out = {"n_trees": int(vis.sum())}
    m = torch.tensor(MATCH)
    for kind, sel in (("match", m), ("mismatch", ~m)):
        Rk = q["R"][vis][:, sel].reshape(-1)
        ok = Rk >= R_MIN
        pA = q["p_A"][vis][:, sel].reshape(-1)
        mean = lambda x: float(x.mean()) if len(x) else None  # noqa: E731
        out[kind] = {"n": len(Rk), "n_R_small": int((~ok).sum()),
                     "slope": mean(q["slope"][vis][:, sel].reshape(-1)[ok]),
                     "grad": mean(q["grad"][vis][:, sel].reshape(-1)[ok]),
                     "pA_x2049": mean(pA) * ENTRIES if len(pA) else None,
                     "pA_x2049_geo": float(pA.clamp_min(1e-300).log().mean().exp()) * ENTRIES if len(pA) else None,
                     "R": mean(Rk)}
        out[kind]["dis_A" if kind == "mismatch" else "dis_A1"] = mean(
            q["dis_A" if kind == "mismatch" else "dis_A1"][vis][:, sel].reshape(-1))
    sm, smm = out["match"]["slope"], out["mismatch"]["slope"]
    out["everywhere"] = None if sm is None or smm is None else sm / 3 + 2 * smm / 3
    out["matches_only"] = None if sm is None else sm / 3
    a, b = out["match"]["pA_x2049"], out["mismatch"]["pA_x2049"]
    out["pA_ratio"] = None if a is None or not b else a / b
    return out


def probe_split(o2: torch.Tensor, nodes: torch.Tensor, x: torch.Tensor, E: torch.Tensor) -> dict:
    """The pilot's ridge probe for A on o'' [N, 4, W] (the nearest of the tree's seven nodes), fit on even trees and
    scored on odd: pooled (as the pilot's probes["A"]) and within each kind."""
    N = len(nodes)
    seven = torch.cat([x[:, None], nodes], 1)
    tgt = E[nodes[:, 0] - FIRST_NODE]
    out = {}
    m = torch.tensor(MATCH)
    for kind, sel in (("pooled", torch.ones(4, dtype=torch.bool)), ("match", m), ("mismatch", ~m)):
        k = int(sel.sum())
        X = o2[:, sel].reshape(N * k, -1)
        g = torch.arange(N, device=o2.device).repeat_interleave(k)
        out[kind] = hp.ridge_probe(X, tgt.repeat_interleave(k, 0), E[seven - FIRST_NODE].repeat_interleave(k, 0),
                                   torch.ones(N * k, dtype=torch.long, device=o2.device), g)
    return out


@torch.no_grad()
def favorite_check(heads: hp.HintHeads, feats: list, v: str, table: torch.Tensor, E: torch.Tensor) -> dict:
    """Check 1's quantities of one head set (its main arm's input) on a set's features (hp.features_of_set)."""
    was = heads.training
    heads.eval()
    lps, o2s, vis, nodes, xs = [], [], [], [], []
    for bt, fe in feats:
        L, O = [], []
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, "main", r, a)
            o2 = heads.merge(o1, hs)
            L.append(hp.collapse(heads.logits(o2, E), bt["nodes"]))
            O.append(o2 if o2.dim() == 2 else o2[:, 0])                   # a head with a merge per slot: the favorite's
        lps.append(torch.stack(L, 1))
        o2s.append(torch.stack(O, 1))
        vis.append(fe["visited"])
        nodes.append(bt["nodes"])
        xs.append(bt["x"])
    heads.train(was)
    lp, vis = torch.cat(lps).cpu(), torch.cat(vis).cpu()
    out = summarize(quantities(lp, table.cpu()), vis)
    out["probe_A"] = probe_split(torch.cat(o2s), torch.cat(nodes), torch.cat(xs), E)
    return out


def load_pilot(run_dir: str, device) -> dict:
    """A completed pilot run (hint_pilot): its config, result, final checkpoint (refused unless at the run's last
    step with optimizer state for every head set), the frozen walker and C1, E and the table."""
    ckpt_path = os.path.join(run_dir, "ckpt_latest.pt")
    for p in (os.path.join(run_dir, "config.json"), os.path.join(run_dir, "result.json"), ckpt_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: missing (a completed hint_pilot run is needed)")
    with open(os.path.join(run_dir, "config.json")) as f:
        conf = json.load(f)
    with open(os.path.join(run_dir, "result.json")) as f:
        res = json.load(f)
    pcfg = conf["hint_pilot"]
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if ck["step"] != pcfg["steps"] or ck["step"] != res["end_step"]:
        raise ValueError(f"{ckpt_path}: at step {ck['step']}, the run's last step is {res['end_step']}")
    for v in ("c1", "oracle"):
        k = hp.hs_name(v, "main")
        if k not in ck.get("optimizer", {}) or not ck["optimizer"][k].get("state"):
            raise ValueError(f"{ckpt_path}: no optimizer state for {k}")
    model, t, data, n, wstep = load_walker(pcfg["walker"], device, conf["walker_step"])
    c1 = hp.load_c1(pcfg["c1"], model, pcfg["walker"], device, pcfg["c1_step"])
    return {"conf": conf, "pcfg": pcfg, "res": res, "ck": ck, "model": model, "t": t, "n": n, "wstep": wstep, "c1": c1,
            "iso": isolation(t), "edges": t["edges"], "nt": data.num_targets, "E": hp.name_embeddings(model),
            "W": model.config.width,
            "table": torch.tensor(hd.retry_table(pcfg["policy"]), dtype=torch.float32, device=device)}


def check1(run_dir: str, device: str = "cuda", eval_bs: int = 256) -> dict:
    """Check 1 on a pilot run's main head sets: favorite_check.json in its directory."""
    out_path = os.path.join(run_dir, "favorite_check.json")
    if os.path.exists(out_path):
        print(f"{run_dir}: done ({out_path})", flush=True)
        with open(out_path) as f:
            return json.load(f)
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    P = load_pilot(run_dir, dev)
    pcfg, res, ck = P["pcfg"], P["res"], P["ck"]
    b = hd.episode_set(pcfg["score_seed"], pcfg["score_trees"], P["edges"], P["nt"], pcfg["policy"])
    feats = hp.features_of_set(P["model"], P["c1"], b, P["n"], P["iso"], P["nt"], amp, P["E"], eval_bs, dev)
    out = {"run": res["run"], "seed": res["seed"], "policy": res["policy"], "step": ck["step"],
           "optimizer_step": {}, "heads": {}, "result_json": {}}
    for v in ("c1", "oracle"):
        k = hp.hs_name(v, "main")
        h = hp.HintHeads(P["W"]).to(dev)
        h.load_state_dict(ck["heads"][k])
        s = hp.score_headset(h, feats, v, "main", P["table"], P["E"], probes=False)
        q = favorite_check(h, feats, v, P["table"], P["E"])
        out["heads"][v] = {**q, "overall": s["overall"]["mean"], "match_retry": s["match"]["mean"],
                           "mismatch_retry": s["mismatch"]["mean"], "fav_off": s["fav_off"]["mean"]}
        r = res["score"][k]
        out["result_json"][v] = {"overall": r["overall"]["mean"], "match_retry": r["match"]["mean"],
                                 "mismatch_retry": r["mismatch"]["mean"], "fav_off": r["fav_off"]["mean"],
                                 "probe_A": r["probes"]["A"]}
        out["optimizer_step"][v] = sorted({float(x["step"]) for x in ck["optimizer"][k]["state"].values()})
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{run_dir}: favorite_check.json written", flush=True)
    print_check1(out)
    return out


# ---------------------------------------------------------------- the attention check

@torch.no_grad()
def attention_split(heads: hp.HintHeads, feats: list, v: str) -> dict:
    """Each feedback head's attention over (null, h1, h2, h3, outcome), on the visited trees: all four conditions,
    the matched ones, the mismatched ones; the head that attends to h1 and the prediction there."""
    was = heads.training
    heads.eval()
    A, vis = [], []
    for bt, fe in feats:
        at = []
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, "main", r, a)
            at.append(heads.merge(o1, hs, return_attn=True)[1])
        A.append(torch.stack(at, 1))
        vis.append(fe["visited"])
    heads.train(was)
    att = torch.cat(A)[torch.cat(vis)].float().cpu()                                     # [N, 4, 2, 5]
    m = torch.tensor(MATCH)
    out = {"n": len(att), "heads": [{"all": att[:, :, i].mean((0, 1)).tolist(),
                                     "match": att[:, m, i].mean((0, 1)).tolist(),
                                     "mismatch": att[:, ~m, i].mean((0, 1)).tolist()} for i in range(2)]}
    h = int(np.argmax([x["all"][1] for x in out["heads"]]))
    x = out["heads"][h]
    out["h1_head"] = h
    out["prediction"] = bool(x["match"][1] < ATT_MATCH_BELOW and x["mismatch"][1] > ATT_MISMATCH_ABOVE)
    return out


def attention(run_dir: str, device: str = "cuda", eval_bs: int = 256) -> dict:
    """The attention check on a completed check 2 run and its source pilot: attention_split.json."""
    out_path = os.path.join(run_dir, "attention_split.json")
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
    P = load_pilot(conf["hint_favorite"]["source"], dev)
    pcfg = P["pcfg"]
    b = hd.episode_set(pcfg["score_seed"], pcfg["score_trees"], P["edges"], P["nt"], pcfg["policy"])
    feats = hp.features_of_set(P["model"], P["c1"], b, P["n"], P["iso"], P["nt"], amp, P["E"], eval_bs, dev)
    out = {"run": res["run"], "seed": res["seed"], "source": res["source"], "pilot_step": P["ck"]["step"],
           "step": ck["step"], "entries": list(ATT_ENTRIES), "headsets": {}, "result_json": {}}
    for v in ("c1", "oracle"):
        k = hp.hs_name(v, "main")
        h = hp.HintHeads(P["W"]).to(dev)
        h.load_state_dict(P["ck"]["heads"][k])
        out["headsets"][f"pilot_{v}"] = attention_split(h, feats, v)
        out["result_json"][f"pilot_{v}"] = P["res"]["score"][k]["attention"]
    for v, a in HEADSETS:
        h = SplitHintHeads(P["W"]).to(dev)
        h.load_state_dict(ck["heads"][hs_name(v, a)])
        out["headsets"][hs_name(v, a)] = attention_split(h, feats, v)
        out["result_json"][hs_name(v, a)] = res["score"][hs_name(v, a)]["attention"]
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{run_dir}: attention_split.json written", flush=True)
    return out


def print_attention(r: dict) -> None:
    print(f"\n{r['run']} (attention to h1): seed {r['seed']}, pilot step {r['pilot_step']}, run step {r['step']}")
    print("| head set | head 0, h1: all / match / mismatch | head 1, h1: all / match / mismatch | the head on h1 | "
          f"prediction (< {ATT_MATCH_BELOW} / > {ATT_MISMATCH_ABOVE}) | all, max diff from result.json |")
    print("|---|---|---|---|---|---|")
    for k, x in r["headsets"].items():
        rj = r["result_json"][k]
        diff = max(abs(x["heads"][i]["all"][j] - rj[i][j]) for i in range(2) for j in range(5)) if rj else None
        cells = " | ".join(f"{_f(hh['all'][1])} / {_f(hh['match'][1])} / {_f(hh['mismatch'][1])}" for hh in x["heads"])
        print(f"| {k} | {cells} | {x['h1_head']} | {'holds' if x['prediction'] else 'fails'} | {_g(diff)} |")
    for k, x in r["headsets"].items():
        for i, hh in enumerate(x["heads"]):
            print(f"- {k}, head {i}: " + "; ".join(
                f"{kind} " + ", ".join(f"{e} {_f(val)}" for e, val in zip(r["entries"], hh[kind]))
                for kind in ("match", "mismatch")))


# ---------------------------------------------------------------- check 2

def check_summary(s: dict) -> dict:
    g = lambda k: (s[k] or {}).get("mean")  # noqa: E731
    return {"overall": g("overall"), "match_retry": g("match"), "mismatch_retry": g("mismatch"), "retries": g("retries"),
            "fav_off": g("fav_off"), "matched_groups": s["matched_groups"], "loss": s["loss"]}


def train(cfg: FavConfig, stop_after: int = None) -> dict:
    """Check 2 for one seed: the four head sets from the source's final checkpoint (resumes from its own)."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    P = load_pilot(cfg.source, device)
    pcfg, src = P["pcfg"], P["ck"]
    model, c1, n, iso, nt, E, table, W = P["model"], P["c1"], P["n"], P["iso"], P["nt"], P["E"], P["table"], P["W"]
    start = src["step"]
    end = start + cfg.steps
    heads, opts = {}, {}
    for v, a in HEADSETS:
        k = hp.hs_name(v, "main")
        heads[(v, a)], opts[(v, a)] = convert(src["heads"][k], src["optimizer"][k], W, pcfg["seed"], pcfg,
                                              a == "reset", device)
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = start
    if not bench and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        for k in HEADSETS:
            heads[k].load_state_dict(ck["heads"][hs_name(*k)])
            opts[k].load_state_dict(ck["optimizer"][hs_name(*k)])
        step = ck["step"]
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    elif not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
            json.dump({"hint_favorite": dataclasses.asdict(cfg), "hint_pilot": pcfg, "start_step": start,
                       "end_step": end, "walker_step": P["wstep"], "reset_params": list(RESET_PARAMS)}, f, indent=1)
        open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: from {cfg.source} at step {start} to {end}, {len(HEADSETS)} head sets; policy "
          f"{pcfg['policy']}, seed {pcfg['seed']}", flush=True)
    check_set, score_feats = None, None

    def save():
        if bench:
            return
        ck = {"heads": {hs_name(*k): heads[k].state_dict() for k in HEADSETS},
              "optimizer": {hs_name(*k): opts[k].state_dict() for k in HEADSETS}, "step": step,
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
        for v, a in HEADSETS:
            s = hp.score_headset(heads[(v, a)], check_set, v, "main", table, E, False)
            row["check"][hs_name(v, a)] = {**check_summary(s), **favorite_check(heads[(v, a)], check_set, v, table, E)}
        log(row)
        print(f"step {at}: " + "; ".join(
            f"{k} {_f(x['overall'])} (match {_f(x['match_retry'])}, p_A x 2049 on matches {_g(x['match']['pA_x2049'])})"
            for k, x in row["check"].items()), flush=True)

    def score_set():
        nonlocal score_feats
        if score_feats is None:
            b = hd.episode_set(pcfg["score_seed"], pcfg["score_trees"], P["edges"], nt, pcfg["policy"])
            score_feats = hp.features_of_set(model, c1, b, n, iso, nt, amp, E, cfg.eval_bs, device)
        return score_feats

    restart = None
    if not bench and step == start:
        restart = {hs_name(v, a): favorite_check(heads[(v, a)], score_set(), v, table, E) for v, a in HEADSETS}
        log({"step": start, "check1_restart": restart})
        check(start)
    loader = DataLoader(hd.EpisodeStream(pcfg["seed"], pcfg["batch_size"], step, P["edges"], nt, pcfg["policy"]),
                        batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses = {k: [] for k in HEADSETS}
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
        for (v, a) in HEADSETS:
            set_lr(opts[(v, a)], step, start, pcfg)
            h = heads[(v, a)]
            o1, hs = hp.headset_input(fe, v, "main", "r", "a")
            lp = hp.collapse(h.logits(h.merge(o1, hs), E), bt["nodes"])
            J = hp.objective(lp, table, hp.target_mask("main", match))
            loss = -(J * lab).sum() / lab.sum().clamp(min=1)
            opts[(v, a)].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), pcfg["grad_clip"])
            opts[(v, a)].step()
            losses[(v, a)].append(loss.item())
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        k = step - start
        if k % cfg.log_interval == 0:
            log({"step": step, "train/loss": {hs_name(*x): statistics.mean(y) for x, y in losses.items()},
                 "time/step_ms": 1000 * statistics.median(times)})
            losses = {x: [] for x in HEADSETS}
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
        print(f"bench: {cfg.bench_steps} steps, {len(HEADSETS)} head sets, median step {ms:.1f} ms over the last "
              f"{len(half)}; batch {pcfg['batch_size']}", flush=True)
        return {"step_ms": ms}
    save()
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    restart = next(r["check1_restart"] for r in rows if "check1_restart" in r)
    res = {"run": cfg.run_name, "kind": "favorite", "source": cfg.source, "seed": pcfg["seed"], "policy": pcfg["policy"],
           "start_step": start, "end_step": step, "status": "completed",
           "pilot": {v: {"overall": P["res"]["score"][hp.hs_name(v, "main")]["overall"]["mean"],
                         "match_retry": P["res"]["score"][hp.hs_name(v, "main")]["match"]["mean"],
                         "mismatch_retry": P["res"]["score"][hp.hs_name(v, "main")]["mismatch"]["mean"]}
                     for v in ("c1", "oracle")},
           "check1_restart": restart, "score": {}, "held_out": {}, "check1_final": {}}
    for key, held in (("score", False), ("held_out", True)):
        feats = score_set() if not held else hp.features_of_set(
            model, c1, hd.episode_set(pcfg["score_seed"], pcfg["score_trees"], P["edges"], nt, pcfg["policy"], held_out=True),
            n, iso, nt, amp, E, cfg.eval_bs, device)
        for v, a in HEADSETS:
            s = hp.score_headset(heads[(v, a)], feats, v, "main", table, E, probes=not held)
            res[key][hs_name(v, a)] = {**s, **meets(s, res["pilot"][v]["mismatch_retry"])} if not held else s
            if not held:
                res["check1_final"][hs_name(v, a)] = favorite_check(heads[(v, a)], feats, v, table, E)
    res["checks"] = [{"step": r["step"], **r["check"]} for r in rows if "check" in r]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


def meets(s: dict, pilot_mismatch: float) -> dict:
    """The criterion's three conditions for one head set and seed."""
    m, mm, ov, fo = (s[k]["mean"] if s[k] else None for k in ("match", "mismatch", "overall", "fav_off"))
    thr = pilot_mismatch - MISMATCH_MARGIN
    c = {"match": m is not None and m >= MATCH_LINE - hp.EPS,
         "mismatch": mm is not None and mm >= thr - hp.EPS,
         "fav_drop": ov is not None and fo is not None and ov - fo >= FAV_DROP - hp.EPS}
    return {"conditions": c, "mismatch_threshold": thr, "fav_drop": None if ov is None or fo is None else ov - fo,
            "meets": all(c.values())}


# ---------------------------------------------------------------- the report

def _g(x) -> str:
    return "–" if x is None else (f"{x:.3g}" if abs(x) < 0.01 and x != 0 else f"{x:.3f}")


def _s(x) -> str:
    return "–" if x is None else f"{x:+.3f}"


def print_check1(r: dict) -> None:
    print(f"\n{r['run']} (check 1): seed {r['seed']}, step {r['step']}; optimizer step {r['optimizer_step']}")
    print("| head set | slope, match / mismatch | everywhere / matches only | logit gradient, match / mismatch | "
          "p_A x 2049, match (geo) / mismatch (geo); ratio | disfavorite: A on mismatches, A1 on matches | "
          "probe A: pooled / match / mismatch | R < 1e-6 | overall (result.json) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for v, q in r["heads"].items():
        rj = r["result_json"][v]
        print(f"| {v} | {_s(q['match']['slope'])} / {_s(q['mismatch']['slope'])} | {_s(q['everywhere'])} / "
              f"{_s(q['matches_only'])} | {_g(q['match']['grad'])} / {_g(q['mismatch']['grad'])} | "
              f"{_g(q['match']['pA_x2049'])} ({_g(q['match']['pA_x2049_geo'])}) / {_g(q['mismatch']['pA_x2049'])} "
              f"({_g(q['mismatch']['pA_x2049_geo'])}); {_g(q['pA_ratio'])} | {_f(q['mismatch']['dis_A'])}, "
              f"{_f(q['match']['dis_A1'])} | {_f(q['probe_A']['pooled'])} / {_f(q['probe_A']['match'])} / "
              f"{_f(q['probe_A']['mismatch'])} | {q['match']['n_R_small']} + {q['mismatch']['n_R_small']} | "
              f"{_f(q['overall'])} ({_f(rj['overall'])}) |")


def print_run(r: dict) -> None:
    print(f"\n{r['run']} (check 2): seed {r['seed']}, from {r['source']}, steps {r['start_step']} to {r['end_step']}")
    print("| head set | overall | match (≥ 0.75) | mismatch (≥ threshold) | favorite off: drop (≥ 0.05) | meets | "
          "p_A x 2049 on matches: restart / end | everywhere slope: restart / end | probe A, match / mismatch (end) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, s in r["score"].items():
        a, b = r["check1_restart"][k], r["check1_final"][k]
        m = lambda x: _f((x or {}).get("mean"))  # noqa: E731
        print(f"| {k} | {m(s['overall'])} | {m(s['match'])} | {m(s['mismatch'])} (≥ {_f(s['mismatch_threshold'])}) | "
              f"{_f(s['fav_drop'])} | {'yes' if s['meets'] else 'no'} | {_g(a['match']['pA_x2049'])} / "
              f"{_g(b['match']['pA_x2049'])} | {_s(a['everywhere'])} / {_s(b['everywhere'])} | "
              f"{_f(b['probe_A']['match'])} / {_f(b['probe_A']['mismatch'])} |")
    for k in r["score"]:
        print(f"- {k}, checks (match retry; p_A x 2049 on matches): " + ", ".join(
            f"{c['step']}: {_f(c[k]['match_retry'])}; {_g(c[k]['match']['pA_x2049'])}" for c in r["checks"]))


def reading(cont: bool, reset: bool, stuck_seeds: int) -> str:
    """The readings table (README; doc draft 4) for the C1 head sets."""
    if not cont and reset:
        return "the saved favorite was stuck, in its weights"
    if cont and reset:
        return ("stuck, then freed within the extra steps (by the gradient or by weight decay)" if stuck_seeds >= SEEDS_NEEDED
                else "too little training")
    if not cont and not reset:
        return "blocked, most likely because the favorite can't use the match"
    return "none of the three: the saved state helped"


def compare(runs: list, checks: list) -> dict:
    """The criterion per arm and variant, the reading, and the predictions against check 1 and check 2."""
    runs = sorted(runs, key=lambda r: r["seed"])
    checks = sorted(checks, key=lambda r: r["seed"])
    out = {"seeds": [r["seed"] for r in runs], "passes": {}}
    for v, a in HEADSETS:
        k = hs_name(v, a)
        n = sum(r["score"][k]["meets"] for r in runs)
        out["passes"][k] = {"seeds_meeting": n, "passes": n >= SEEDS_NEEDED}
    # p_A at the restart: check 1 (favorite_check.json) if given for the seed, else the run's own restart (same weights)
    c1p = {c["seed"]: c["heads"]["c1"]["match"]["pA_x2049"] for c in checks}
    pa = [c1p.get(r["seed"], r["check1_restart"]["c1_continue"]["match"]["pA_x2049"]) for r in runs]
    out["restart_pA_match_c1"] = pa
    stuck = sum(x is not None and x < STUCK for x in pa)
    if runs:
        out["reading"] = reading(out["passes"]["c1_continue"]["passes"], out["passes"]["c1_reset"]["passes"], stuck)
    pred = {}
    if checks:
        hc = [c["heads"]["c1"] for c in checks]
        ho = [c["heads"]["oracle"] for c in checks]
        pred["check1_c1_everywhere_positive"] = all(h["everywhere"] is not None and h["everywhere"] > 0 for h in hc)
        pred["check1_c1_dis_A_mismatch_ge_0.8"] = all(h["mismatch"]["dis_A"] >= 0.8 for h in hc)
        pred["check1_c1_pA_match_below_tenth"] = all(h["match"]["pA_x2049"] < STUCK for h in hc)
        pred["sanity_c1_match_slope_ge_0.9"] = all(h["match"]["slope"] is not None and h["match"]["slope"] >= 0.9 for h in hc)
        pred["check1_oracle_everywhere_negative"] = all(h["everywhere"] is not None and h["everywhere"] < 0 for h in ho)
    if runs:
        pred["check2_c1_continue_fails_reset_passes"] = (not out["passes"]["c1_continue"]["passes"]
                                                         and out["passes"]["c1_reset"]["passes"])
        ov = [r["score"]["c1_reset"]["overall"]["mean"] for r in runs]
        pred["check2_c1_reset_overall_ge_0.70"] = sum(x >= RESET_LINE - hp.EPS for x in ov) >= SEEDS_NEEDED
        pred["check2_oracle_neither_passes"] = not (out["passes"]["oracle_continue"]["passes"]
                                                    or out["passes"]["oracle_reset"]["passes"])
        out["c1_reset_overall"] = ov
    out["predictions"] = pred
    return out


def report(dirs: list) -> dict:
    runs, checks = [], []
    for d in dirs:
        fc, rp = os.path.join(d, "favorite_check.json"), os.path.join(d, "result.json")
        if os.path.exists(fc):
            with open(fc) as f:
                checks.append(json.load(f))
        elif os.path.exists(rp):
            with open(rp) as f:
                r = json.load(f)
            if r.get("kind") == "favorite":
                runs.append(r)
            else:
                print(f"{d}: no favorite_check.json")
        else:
            print(f"{d}: nothing to report")
    for c in sorted(checks, key=lambda r: r["seed"]):
        print_check1(c)
    for r in sorted(runs, key=lambda r: r["seed"]):
        print_run(r)
    for d in dirs:
        ap = os.path.join(d, "attention_split.json")
        if os.path.exists(ap):
            with open(ap) as f:
                print_attention(json.load(f))
    c = compare(runs, checks)
    if runs:
        print(f"\n**Check 2** (seeds {c['seeds']}; an arm passes if ≥ {SEEDS_NEEDED} seeds meet all three conditions):")
        for k, x in c["passes"].items():
            print(f"- {k}: {x['seeds_meeting']} of {len(runs)} seeds, {'passes' if x['passes'] else 'fails'}")
        print(f"- C1's p_A x 2049 on matched failures at the restart: {' / '.join(_g(x) for x in c['restart_pA_match_c1'])} "
              f"(below {STUCK}: stuck)")
        print(f"- **the reading:** {c['reading']}")
    if c["predictions"]:
        print("\n**Predictions:**")
        for k, v in c["predictions"].items():
            print(f"- {k}: {'met' if v else 'missed'}")
    return c


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--check1", nargs="+", default=None)
    p.add_argument("--attention", nargs="+", default=None)
    for f in dataclasses.fields(FavConfig):
        p.add_argument(f"--{f.name}", type=int if f.type in ("int", int) else str, default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    if a.check1:
        for d in a.check1:
            check1(d, a.device, a.eval_bs)
        return
    if a.attention:
        for d in a.attention:
            print_attention(attention(d, a.device, a.eval_bs))
        return
    train(FavConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(FavConfig)}))


if __name__ == "__main__":
    main(sys.argv[1:])
