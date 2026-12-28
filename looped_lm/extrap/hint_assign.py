"""The uniform walker's objective over its defaults (docs/Uniform_walker_objective_proposal.md, draft 3, the reference;
looped_lm/extrap/README.md, "Hintable walker, step 1 revisited, 3": the design, the decisions, the criterion and the
predictions).

    python -m looped_lm.extrap.hint_assign --source checkpoints/extrap/blrH_uniform_s0 --run_name blrU_s0
    python -m looped_lm.extrap.hint_assign --source ... --bench_steps 200   (the step time, a check's and a probe
        round's time, the job's estimate; nothing written)
    python -m looped_lm.extrap.hint_assign --report RUN_DIR [RUN_DIR ...]
    python -m looped_lm.extrap.hint_assign --heads RUN_DIR [RUN_DIR ...]   (the feedback heads of the shared
        new-objective cells, from result.json; no computation)

The uniform pilot (hint_pilot, policy uniform) repeated from step 0 with the source run's walker, C1, seed, batches,
schedule and clipping, 14 head sets per job on the same batches:
- the eight main cells {shared, independent} x {oracle, C1} x {old, new}: shared a HintHeads, independent a
  hint_merge.TwinHintHeads; each the pilot's own step-0 head for its source (torch.manual_seed(seed), a HintHeads,
  W_f scaled on the step-0 batch with the source's input), the independent ones its twin copied after the scaling;
- the controls (requirement off, observation off, both off, per source), independent, under the new objective.
The objectives (per failure, the pilot's normalizer: the mean over the visited failures):
- old: the pilot's J = log sum over the 49 pairs of P_f P_d R(pair), R from retry_table("uniform") (hint_pilot.objective,
  unchanged: the shared old cells are the pilot's replicas);
- new: J = mean over the eight default assignments (hint_data.ASSIGNMENTS) of log sum_pairs P_f P_d R_i(pair), R_i
  from the assignment's deterministic table; the eight tables average to the pilot's.
Read on the expected success under the uniform walker and the full hint distributions (2,000 score trees): the
criterion per head set and seed (expected overall >= 0.70 and the favorite set to empty, the disfavorite's full
distribution kept, lowering it by >= 0.05); also the retries per kind, both argmax decodes (over the 2,049 entries,
the pilot's; over the seven classes), the slot ablations, each slot's class probabilities per condition (the
favorite's mass on A and A2, the disfavorite's on B, A and A1, per kind), whether the head set learned the match
(matched and mismatched expected retries both >= 0.40; the 2 x 2's form beside it), both objectives' values, the
clip fraction; on the main head sets the staged probes (A and A1 per kind) and the attention split of each merge.
The device's name is recorded; no device is refused.
"""
import argparse
import copy
import dataclasses
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import EVAL_SEED
from .exclusion import _f
from . import hint_data as hd
from . import hint_favorite as hfv
from . import hint_merge as hm
from . import hint_pilot as hp

SOURCES = hp.VARIANTS                                        # ("oracle", "c1")
KINDS = ("shared", "indep")
OBJECTIVES = ("old", "new")
CONTROL_ARMS = tuple(a for a in hp.ARMS if a != "main")
MAIN = [(v, "main", k, o) for v in SOURCES for k in KINDS for o in OBJECTIVES]
CONTROLS = [(v, a, "indep", "new") for v in SOURCES for a in CONTROL_ARMS]
HEADSETS = MAIN + CONTROLS
LINE, DROP, SEEDS_NEEDED = 0.70, 0.05, 2
MATCH_LINE = 0.40                    # learned the match: both kinds' expected retries (a match-blind policy: <= 1/3)
TWO_BY_TWO_LINE = 0.9                # the 2 x 2's form: A in the disfavorite's (shared) o'' (S4) on mismatched failures
UNCONDITIONAL = 0.1                  # prediction 4
REPRO = 0.005                        # prediction 1
NEAR = 0.02                          # the controls' check
EPS = 1e-9
MATCH = torch.tensor(hfv.MATCH)


def hs_name(k: tuple) -> str:
    return "_".join(k)


def cell_name(v: str, kind: str, obj: str) -> str:
    return f"{v}_{kind}_{obj}"


NAMES = [hs_name(k) for k in HEADSETS]
MAIN_NAMES = [hs_name(k) for k in MAIN]
CONTROL_NAMES = [hs_name(k) for k in CONTROLS]


# ---------------------------------------------------------------- the objective

def objective_assign(lp: torch.Tensor, tables: torch.Tensor, tmask: torch.Tensor) -> torch.Tensor:
    """J [B] = mean over the assignments of log sum over the 49 pairs of P_f P_d (1/|T|) sum_{t in T} R_i(t | pair);
    lp [B, 2, 7], tables [K, 7, 7, 4], tmask [B, 4]."""
    m = (tables[None] * tmask[:, None, None, None]).sum(-1) / tmask.sum(-1)[:, None, None, None]     # [B, K, 7, 7]
    s = lp[:, None, 0, :, None] + lp[:, None, 1, None, :] + m.log()
    return s.flatten(2).logsumexp(-1).mean(-1)


def objective_of(obj: str, lp: torch.Tensor, table: torch.Tensor, tables: torch.Tensor, tmask: torch.Tensor):
    return hp.objective(lp, table, tmask) if obj == "old" else objective_assign(lp, tables, tmask)


# ---------------------------------------------------------------- the head sets

def build(P: dict, device, amp: bool) -> tuple:
    """({head set: module}, the W_f factors per arm): per (source, arm), the pilot's step-0 head (torch.manual_seed(seed),
    a HintHeads, W_f scaled on the step-0 batch with the arm's input); shared cells a copy, independent ones its twin."""
    pcfg, W = P["pcfg"], P["W"]
    b0 = {k: x.to(device) for k, x in hd.episode_batch("train", pcfg["seed"], 0, pcfg["batch_size"], P["edges"], P["nt"],
                                                       policy=pcfg["policy"], failure_only=True).items()}
    f0 = hp.frozen_features(P["model"], P["c1"], b0, P["n"], P["iso"], P["nt"], amp, P["E"], conds=False)
    heads, wf = {}, {}
    for v, a in hp.HEADSETS:
        ks = [k for k in HEADSETS if k[:2] == (v, a)]
        if not ks:
            continue
        torch.manual_seed(pcfg["seed"])
        h0 = hp.HintHeads(W).to(device)
        wf[hp.hs_name(v, a)] = hp.wf_scale(h0, *hp.headset_input(f0, v, a, "r", "a"))
        for k in ks:
            if k[2] == "shared":
                heads[k] = copy.deepcopy(h0)
            else:
                t = hm.TwinHintHeads(W)
                t.load_state_dict(hm.twin_state(h0.state_dict()))
                heads[k] = t.to(device)
    return heads, wf


def optimizers(heads: dict, pcfg: dict) -> dict:
    """The pilot's AdamW per head set: its groups (shared), the same rule on the stripped name (independent)."""
    return {k: torch.optim.AdamW(hp.param_groups(h, pcfg["weight_decay"]) if k[2] == "shared"
                                 else hm.groups(h, pcfg["weight_decay"]), lr=pcfg["lr"],
                                 betas=(pcfg["beta1"], pcfg["beta2"]))
            for k, h in heads.items()}


def lr_at(step: int, pcfg: dict) -> float:
    """The pilot's schedule (hint_pilot.lr_at)."""
    return pcfg["lr"] * min(1.0, (step + 1) / pcfg["warmup_steps"])


# ---------------------------------------------------------------- the measurements

def acceptable_table(tnp: np.ndarray) -> np.ndarray:
    """[7, 7, 2]: whether each pair makes the acceptable revision (hint_data.acceptable) on a mismatch (0) and a match (1)."""
    return np.array([[[hd.acceptable(tnp, (f, d), m) for m in (False, True)] for d in range(7)] for f in range(7)])


def matched_groups(cls: torch.Tensor, acc: np.ndarray) -> float:
    """The fraction of trees whose four conditions all make the acceptable revision; cls [N, 4, 2] classes."""
    if not len(cls):
        return None
    c = cls.numpy()
    ok = np.stack([acc[c[:, i, 0], c[:, i, 1], int(hfv.MATCH[i])] for i in range(4)], 1)
    return float(ok.all(1).mean())


def _mean(x: torch.Tensor):
    return float(x.double().mean()) if len(x) else None


@torch.no_grad()
def assess(h, feats: list, v: str, arm: str, table: torch.Tensor, tables: torch.Tensor, E: torch.Tensor,
           acc: np.ndarray) -> dict:
    """One head set on a set's features (hint_pilot.features_of_set), the visited trees: the expected success (overall,
    retries, per kind), the slot ablations on it, both argmax decodes (overall, matched groups), each slot's class
    probabilities per condition and the masses per kind, whether the match is learned, both objectives' values."""
    was = h.training
    h.eval()
    keys = ("exp", "fo", "do", "le", "lc", "ce", "cc", "p", "jold", "jnew")
    R = {k: [] for k in keys + ("vis",)}
    for bt, fe in feats:
        rows = {k: [] for k in keys}
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, arm, r, a)
            lg = h.logits(h.merge(o1, hs), E)
            lp = hp.collapse(lg, bt["nodes"])
            p = lp.exp()
            tm = hp.target_mask(arm, torch.full((len(o1),), r == a, device=o1.device))
            rows["exp"].append(torch.einsum("bf,bd,fdt->bt", p[:, 0], p[:, 1], table))
            rows["fo"].append(p[:, 1] @ table[hd.EMPTY])
            rows["do"].append(p[:, 0] @ table[:, hd.EMPTY])
            ce, _ = hp.hint_classes(lg, bt["nodes"])
            cc = lp.argmax(-1)
            rows["le"].append(table[ce[:, 0], ce[:, 1]])
            rows["lc"].append(table[cc[:, 0], cc[:, 1]])
            rows["ce"].append(ce)
            rows["cc"].append(cc)
            rows["p"].append(p)
            rows["jold"].append(hp.objective(lp, table, tm))
            rows["jnew"].append(objective_assign(lp, tables, tm))
        for k, x in rows.items():
            R[k].append(torch.stack(x, 1))
        R["vis"].append(fe["visited"])
    h.train(was)
    R = {k: torch.cat(x).cpu() for k, x in R.items()}
    vis = R["vis"].bool()
    pt = {k: hp.per_tree(R[k][vis].double()) for k in ("exp", "fo", "do", "le", "lc")}
    ex = {k: hp._ms(pt["exp"][k]) for k in ("overall", "retries", "match", "mismatch")}
    g = lambda d: (d or {}).get("mean")  # noqa: E731
    out = {"n": int(vis.sum()), "n_unvisited": int((~vis).sum()), "expected": ex,
           "fav_off": hp._ms(pt["fo"]["overall"]), "dis_off": hp._ms(pt["do"]["overall"])}
    out["fav_drop"] = None if g(ex["overall"]) is None else g(ex["overall"]) - g(out["fav_off"])
    out["dis_drop"] = None if g(ex["overall"]) is None else g(ex["overall"]) - g(out["dis_off"])
    for nm, lk, ck in (("entries", "le", "ce"), ("classes", "lc", "cc")):
        out[nm] = {"overall": _mean(pt[lk]["overall"]), "retries": _mean(pt[lk]["retries"]),
                   "match": _mean(pt[lk]["match"]), "mismatch": _mean(pt[lk]["mismatch"]),
                   "matched_groups": matched_groups(R[ck][vis], acc)}
    em, emm = g(ex["match"]), g(ex["mismatch"])
    out["learned_match"] = em is not None and em >= MATCH_LINE - EPS and emm >= MATCH_LINE - EPS
    p = R["p"][vis].double()                                                               # [N, 4, 2, 7]
    out["probs"] = {slot: [{nm: _mean(p[:, c, s, i]) for i, nm in enumerate(hd.CLASSES)} for c in range(4)]
                    for s, slot in enumerate(("favorite", "disfavorite"))}
    mass = lambda s, cls: {kind: _mean(p[:, sel, s, cls].reshape(-1))  # noqa: E731
                           for kind, sel in (("match", MATCH), ("mismatch", ~MATCH))}
    out["mass"] = {"fav_A": mass(0, hd.A), "fav_A2": mass(0, hd.A2), "fav_empty": mass(0, hd.EMPTY),
                   "dis_B": mass(1, hd.B), "dis_A": mass(1, hd.A), "dis_A1": mass(1, hd.A1)}
    out["J_old"], out["J_new"] = _mean(R["jold"][vis].reshape(-1)), _mean(R["jnew"][vis].reshape(-1))
    return out


def probe_slim(rep: dict) -> dict:
    """Per merge copy: A and A1 at S4n per kind, A at S4 per kind, the match probe at S4, the head on h1's attention to
    h1 per kind."""
    out = {}
    for c, x in rep.items():
        a = x["attention"]
        hh = a["heads"][a["h1_head"]]
        out[c] = {"A_S4n": x["stages"]["S4n"]["A"], "A1_S4n": x["stages"]["S4n"]["A1"], "A_S4": x["stages"]["S4"]["A"],
                  "match_S4": x["match_S4"], "h1_head": a["h1_head"],
                  "att_h1": {"match": hh["match"][1], "mismatch": hh["mismatch"][1]}}
    return out


def two_by_two_form(slim: dict) -> dict:
    """The 2 x 2's form of learning the match: A in the disfavorite's (or the shared) o'' (S4) on mismatched failures."""
    c = slim.get("disfavorite") or slim.get("shared")
    x = c["A_S4"]["mismatch"]
    return {"A_S4_mismatch": x, "holds": x is not None and x >= TWO_BY_TWO_LINE - EPS}


def check_slim(a: dict, clip) -> dict:
    g = lambda d: (d or {}).get("mean")  # noqa: E731
    return {"expected": g(a["expected"]["overall"]), "match": g(a["expected"]["match"]),
            "mismatch": g(a["expected"]["mismatch"]), "fav_drop": a["fav_drop"], "learned_match": a["learned_match"],
            "fav_A": a["mass"]["fav_A"], "dis_A_mismatch": a["mass"]["dis_A"]["mismatch"],
            "entries_overall": a["entries"]["overall"], "J_old": a["J_old"], "J_new": a["J_new"], "clipped": clip}


# ---------------------------------------------------------------- training

@dataclasses.dataclass
class AssignConfig:
    source: str = ""                 # the uniform pilot's run (hint_pilot, policy uniform)
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    first_check: int = 100
    check_interval: int = 500
    probe_interval: int = 2000
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0
    eval_bs: int = 256

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def validate(self, steps: int = None) -> None:
        if not self.source:
            raise ValueError("--source is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.run_name and os.path.abspath(self.run_dir) == os.path.abspath(self.source.rstrip("/")):
            raise ValueError("the run's directory can't be its source")
        if self.check_interval < 1 or self.probe_interval < 1 or self.probe_interval % self.check_interval:
            raise ValueError("probe_interval must be a positive multiple of check_interval")
        if not 0 < self.first_check < self.check_interval:
            raise ValueError(f"first_check ({self.first_check}) must be in (0, check_interval)")
        if steps is not None and (steps % self.check_interval or steps % self.probe_interval):
            raise ValueError(f"the source's steps ({steps}) must be a multiple of check_interval and probe_interval")


def device_name(device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


def train(cfg: AssignConfig, stop_after: int = None) -> dict:
    """Train (or resume) the 14 head sets of one seed; returns result.json's content (bench: the times)."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    gpu = device_name(device)
    P = hfv.load_pilot(cfg.source, device)
    pcfg = P["pcfg"]
    if pcfg["policy"] != "uniform":
        raise ValueError(f"{cfg.source}: policy {pcfg['policy']}, the uniform pilot is needed")
    steps = pcfg["steps"]
    cfg.validate(steps)
    model, c1, n, iso, nt, E, table = P["model"], P["c1"], P["n"], P["iso"], P["nt"], P["E"], P["table"]
    tables = torch.tensor(hd.assignment_tables(), dtype=torch.float32, device=device)
    acc = acceptable_table(table.cpu().double().numpy())
    heads, wf = build(P, device, amp)
    opts = optimizers(heads, pcfg)
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    clipped = {nm: 0 for nm in NAMES}
    if not bench and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        for k, nm in zip(HEADSETS, NAMES):
            heads[k].load_state_dict(ck["heads"][nm])
            opts[k].load_state_dict(ck["optimizer"][nm])
        step, clipped = ck["step"], ck["clipped"]
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    elif not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
            json.dump({"hint_assign": dataclasses.asdict(cfg), "hint_pilot": pcfg, "device": gpu,
                       "walker_step": P["wstep"], "n_max": n, "wf_scale": wf, "headsets": NAMES,
                       "assignments": [[hd.CLASSES[c] for c in a] for a in hd.ASSIGNMENTS],
                       "num_params": {nm: sum(p.numel() for p in heads[k].parameters()) for k, nm in zip(HEADSETS, NAMES)}},
                      f, indent=1)
        open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: from {cfg.source} (seed {pcfg['seed']}), {len(HEADSETS)} head sets on {gpu}; "
          f"W_f factors " + ", ".join(f"{k} {x['factor']:.2f}" for k, x in wf.items()), flush=True)
    sets = {}

    def feats_of(key: str):
        if key not in sets:
            seed, size = (EVAL_SEED, pcfg["check_trees"]) if key == "check" else (pcfg["score_seed"], pcfg["score_trees"])
            b = hd.episode_set(seed, size, P["edges"], nt, pcfg["policy"])
            sets[key] = hp.features_of_set(model, c1, b, n, iso, nt, amp, E, cfg.eval_bs, device)
        return sets[key]

    def save():
        if bench:
            return
        ck = {"heads": {nm: heads[k].state_dict() for k, nm in zip(HEADSETS, NAMES)},
              "optimizer": {nm: opts[k].state_dict() for k, nm in zip(HEADSETS, NAMES)}, "step": step,
              "clipped": clipped, "config": dataclasses.asdict(cfg)}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    def check(at: int, probes: bool):
        feats = feats_of("check")
        row = {"step": at, "check": {nm: check_slim(assess(heads[k], feats, k[0], k[1], table, tables, E, acc),
                                                    clipped[nm] / at if at else None)
                                     for k, nm in zip(HEADSETS, NAMES)}}
        if probes:
            row["probes"] = {nm: probe_slim(hm.headset_report(heads[k], feats, k[0], E))
                             for k, nm in zip(HEADSETS, NAMES) if nm in MAIN_NAMES}
        if at == 0:
            row["identity"] = hp.set_checks(model, c1, feats, E)
        log(row)
        print(f"step {at}: " + "; ".join(
            f"{nm} {_f(x['expected'])} (drop {_f(x['fav_drop'])}, retries {_f(x['match'], 2)}/{_f(x['mismatch'], 2)}, "
            f"fav A {_f(x['fav_A']['match'], 2)}/{_f(x['fav_A']['mismatch'], 2)})"
            for nm, x in row["check"].items() if nm in MAIN_NAMES), flush=True)

    if not bench and step == 0:
        check(0, True)
    loader = DataLoader(hd.EpisodeStream(pcfg["seed"], pcfg["batch_size"], step, P["edges"], nt, pcfg["policy"]),
                        batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses = {nm: [] for nm in NAMES}
    times = []
    for h in heads.values():
        h.train()
    total = cfg.bench_steps if bench else steps
    while step < total:
        t0 = time.time()
        bt = {k: x.to(device, non_blocking=True) for k, x in next(it).items()}
        fe = hp.frozen_features(model, c1, bt, n, iso, nt, amp, E, conds=False)
        lab = fe["visited"].float()
        match = bt["r"] == bt["a"]
        for k, nm in zip(HEADSETS, NAMES):
            v, a, _, obj = k
            h, opt = heads[k], opts[k]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, pcfg)
            o1, hs = hp.headset_input(fe, v, a, "r", "a")
            lp = hp.collapse(h.logits(h.merge(o1, hs), E), bt["nodes"])
            J = objective_of(obj, lp, table, tables, hp.target_mask(a, match))
            loss = -(J * lab).sum() / lab.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(h.parameters(), pcfg["grad_clip"])
            clipped[nm] += int(float(gn) > pcfg["grad_clip"])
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
                 "lr": lr_at(step - 1, pcfg), "time/step_ms": 1000 * statistics.median(times)})
            losses = {nm: [] for nm in NAMES}
            times = []
        if step == cfg.first_check or step % cfg.check_interval == 0:
            check(step, step % cfg.probe_interval == 0)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        feats_of("check")
        t0 = time.time()
        for k in HEADSETS:
            assess(heads[k], feats_of("check"), k[0], k[1], table, tables, E, acc)
        t_check = time.time() - t0
        t0 = time.time()
        for k in MAIN:
            hm.headset_report(heads[k], feats_of("check"), k[0], E)
        t_probe = time.time() - t0
        n_checks = steps // cfg.check_interval + 2
        n_probes = steps // cfg.probe_interval + 1
        scale = pcfg["score_trees"] / pcfg["check_trees"]
        est = (steps * ms / 1000 + n_checks * t_check + n_probes * t_probe + scale * (2 * t_check + t_probe)) / 60
        print(f"bench: {cfg.bench_steps} steps, {len(HEADSETS)} head sets on {gpu}, median step {ms:.1f} ms over the "
              f"last {len(half)}; a check {t_check:.1f} s, a probe round {t_probe:.1f} s (1,000 trees); the job "
              f"({steps} steps, {n_checks} checks, {n_probes} probe rounds, the score) about {est:.0f} minutes "
              f"(the frozen features of the sets not counted)", flush=True)
        return {"step_ms": ms, "check_s": t_check, "probe_s": t_probe, "estimate_min": est, "device": gpu}
    save()
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    feats = feats_of("score")
    pil = P["res"]["score"]
    res = {"run": cfg.run_name, "kind": "assign", "source": cfg.source, "seed": pcfg["seed"], "device": gpu,
           "walker": pcfg["walker"], "c1": pcfg["c1"], "walker_step": P["wstep"], "status": "completed",
           "end_step": step, "pilot": {v: {"overall": pil[hp.hs_name(v, "main")]["overall"]["mean"],
                                           "expected": pil[hp.hs_name(v, "main")]["expected"]["mean"]} for v in SOURCES},
           "clipped": {nm: clipped[nm] / step for nm in NAMES}, "score": {}, "assess": {}, "probes_final": {},
           "two_by_two_form": {}}
    for k, nm in zip(HEADSETS, NAMES):
        res["score"][nm] = hp.score_headset(heads[k], feats, k[0], k[1], table, E, probes=False)
        res["assess"][nm] = assess(heads[k], feats, k[0], k[1], table, tables, E, acc)
        if nm in MAIN_NAMES:
            rep = hm.headset_report(heads[k], feats, k[0], E)
            res["probes_final"][nm] = rep
            res["two_by_two_form"][nm] = two_by_two_form(probe_slim(rep))
    res["identity"] = hp.set_checks(model, c1, feats, E)
    res["checks"] = [{"step": r["step"], **r["check"]} for r in rows if "check" in r]
    res["probe_checks"] = [{"step": r["step"], **r["probes"]} for r in rows if "probes" in r]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the criterion, the predictions, the report

def meets(a: dict) -> bool:
    """The criterion's per-seed condition: expected overall >= 0.70 and the favorite off lowering it by >= 0.05."""
    ov = (a["expected"]["overall"] or {}).get("mean")
    return ov is not None and a["fav_drop"] is not None and ov >= LINE - EPS and a["fav_drop"] >= DROP - EPS


def _met(x) -> str:
    return "not read" if x is None else ("met" if x else "missed")


READINGS = {(True, True): "the favorite is learned with both merges: the missing incentive along the way was the "
                          "block, and sharing blocked only weak signals",
            (False, True): "learned only with independent merges: sharing still matters with a strong signal",
            (False, False): "learned with neither: a stronger gradient at the output wasn't enough; the merge can't "
                            "use it",
            (True, False): "a pattern not listed (learned with the shared merge only): recorded and examined before it "
                           "is read"}


def compare(runs: list) -> dict:
    """The criterion per cell, predictions 1-5, the controls' check, the readings per source, the match per head set,
    the favorites on A2, the devices."""
    runs = sorted(runs, key=lambda r: r["seed"])
    out = {"seeds": [r["seed"] for r in runs], "devices": {r["run"]: r["device"] for r in runs}}
    out["not_l40s"] = [r["run"] for r in runs if "L40S" not in r["device"]]
    crit = {}
    for v in SOURCES:
        for kind in KINDS:
            for obj in OBJECTIVES:
                nm = hs_name((v, "main", kind, obj))
                m = [meets(r["assess"][nm]) for r in runs]
                crit[cell_name(v, kind, obj)] = {"meets": m, "count": sum(m), "learned": sum(m) >= SEEDS_NEEDED}
    out["criterion"] = crit
    P = {}
    rep = []
    for r in runs:
        for v in SOURCES:
            nm = hs_name((v, "main", "shared", "old"))
            d_o = r["score"][nm]["overall"]["mean"] - r["pilot"][v]["overall"]
            d_e = r["score"][nm]["expected"]["mean"] - r["pilot"][v]["expected"]
            rep.append({"seed": r["seed"], "source": v, "overall": d_o, "expected": d_e,
                        "within": abs(d_o) <= REPRO + EPS and abs(d_e) <= REPRO + EPS})
    P["1_shared_old_reproduces_pilot"] = {"rows": rep, "met": all(x["within"] for x in rep)}
    P["2_favorite_learned_new"] = {"cells": {cell_name(v, k, "new"): crit[cell_name(v, k, "new")]["learned"]
                                             for v in SOURCES for k in KINDS}}
    P["2_favorite_learned_new"]["met"] = all(P["2_favorite_learned_new"]["cells"].values())
    lm = {(r["seed"], hs_name((v, "main", k, "new"))): r["assess"][hs_name((v, "main", k, "new"))]["learned_match"]
          for r in runs for v in SOURCES for k in KINDS}
    P["3_match_learned_new"] = {"head_sets": sum(lm.values()), "of": len(lm), "met": all(lm.values())}
    rows4 = []
    for r in runs:
        for v in SOURCES:
            for k in KINDS:
                nm = hs_name((v, "main", k, "new"))
                a = r["assess"][nm]
                if meets(a):
                    fa = a["mass"]["fav_A"]
                    rows4.append({"seed": r["seed"], "head_set": nm, "match": fa["match"], "mismatch": fa["mismatch"],
                                  "within": abs(fa["mismatch"] - fa["match"]) <= UNCONDITIONAL + EPS})
    P["4_favorite_unconditional"] = {"rows": rows4, "met": all(x["within"] for x in rows4) if rows4 else None}
    P["5_old_at_most_one"] = {"cells": {cell_name(v, k, "old"): crit[cell_name(v, k, "old")]["count"]
                                        for v in SOURCES for k in KINDS}}
    P["5_old_at_most_one"]["met"] = all(c <= 1 for c in P["5_old_at_most_one"]["cells"].values())
    out["predictions"] = P
    ctrl = {nm: [r["assess"][nm]["expected"]["overall"]["mean"] for r in runs] for nm in CONTROL_NAMES}
    out["controls"] = {"values": ctrl, "holds": all(abs(x - 0.5) <= NEAR + EPS for xs in ctrl.values() for x in xs)}
    out["readings"] = {v: READINGS[(crit[cell_name(v, "shared", "new")]["learned"],
                                    crit[cell_name(v, "indep", "new")]["learned"])] for v in SOURCES}
    out["match"] = {r["run"]: {nm: {"learned": r["assess"][nm]["learned_match"],
                                    "two_by_two": r["two_by_two_form"][nm]["holds"]} for nm in MAIN_NAMES} for r in runs}
    out["favorite_on_A2"] = [{"run": r["run"], "head_set": nm, "A2": r["assess"][nm]["mass"]["fav_A2"]["match"],
                              "A": r["assess"][nm]["mass"]["fav_A"]["match"]}
                             for r in runs for nm in MAIN_NAMES
                             if meets(r["assess"][nm])
                             and r["assess"][nm]["mass"]["fav_A2"]["match"] > r["assess"][nm]["mass"]["fav_A"]["match"]]
    return out


def print_run(r: dict) -> None:
    i = r["identity"]
    print(f"\n{r['run']}: seed {r['seed']}, {r['end_step']} steps on {r['device']}; from {r['source']}. Identity: h1 -> A "
          f"{_f(i['h1_decodes_A'])}, h3 -> A1 {_f(i['h3_decodes_A1'])}; visit rate {_f(i['visit_rate'])}")
    print("| head set | expected overall | favorite off (drop) / disfavorite off | meets | expected retries match / "
          "mismatch | learned the match (2 x 2's form) | entries: overall / matched groups | classes: overall / matched "
          "groups | favorite A match / mismatch; A2 match | disfavorite B, A, A1 (match / mismatch) | J old / new | "
          "clipped |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    g = lambda d: (d or {}).get("mean")  # noqa: E731
    for nm in NAMES:
        a = r["assess"][nm]
        m = a["mass"]
        tb = r["two_by_two_form"].get(nm)
        mm = lambda x: f"{_f(x['match'], 2)}/{_f(x['mismatch'], 2)}"  # noqa: E731
        tbs = "" if tb is None else f" ({'yes' if tb['holds'] else 'no'}, {_f(tb['A_S4_mismatch'], 2)})"
        print(f"| {nm} | {_f(g(a['expected']['overall']))} | {_f(g(a['fav_off']))} ({_f(a['fav_drop'])}) / "
              f"{_f(g(a['dis_off']))} | {'yes' if meets(a) else 'no'} | {_f(g(a['expected']['match']))} / "
              f"{_f(g(a['expected']['mismatch']))} | {'yes' if a['learned_match'] else 'no'}{tbs} | "
              f"{_f(a['entries']['overall'])} / {_f(a['entries']['matched_groups'])} | {_f(a['classes']['overall'])} / "
              f"{_f(a['classes']['matched_groups'])} | {mm(m['fav_A'])}; {_f(m['fav_A2']['match'], 2)} | "
              f"{mm(m['dis_B'])}, {mm(m['dis_A'])}, {mm(m['dis_A1'])} | {_f(a['J_old'], 2)} / {_f(a['J_new'], 2)} | "
              f"{_f(r['clipped'][nm], 2)} |")
    print("\nProbes on the main head sets (the score trees; per merge copy, matched / mismatched): A at S4n, A1 at S4n, "
          "the match at S4, the head on h1's attention to h1")
    for nm, rep in r["probes_final"].items():
        s = probe_slim(rep)
        print(f"- {nm}: " + "; ".join(
            f"{c} A {_f(x['A_S4n']['match'], 2)}/{_f(x['A_S4n']['mismatch'], 2)}, A1 {_f(x['A1_S4n']['match'], 2)}/"
            f"{_f(x['A1_S4n']['mismatch'], 2)}, match {_f(x['match_S4'], 2)}, att h1 {_f(x['att_h1']['match'], 3)}/"
            f"{_f(x['att_h1']['mismatch'], 3)}" for c, x in s.items()))


def _sf(x):
    return "–" if x is None else f"{x:+.4f}"


def report(dirs: list) -> dict:
    runs = []
    for d in dirs:
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            print(f"{d}: no result.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    for r in sorted(runs, key=lambda r: r["seed"]):
        print_run(r)
    if not runs:
        return {}
    c = compare(runs)
    P = c["predictions"]
    print(f"\n**Devices:** " + "; ".join(f"{k} {v}" for k, v in c["devices"].items())
          + (f" — not on L40S: {', '.join(c['not_l40s'])}" if c["not_l40s"] else ""))
    print(f"\n**The criterion** (expected overall >= {LINE} and the favorite-off drop >= {DROP} in the same seed, in at "
          f"least {SEEDS_NEEDED} of {len(c['seeds'])} seeds):")
    for k, x in c["criterion"].items():
        print(f"- {k}: " + " / ".join("yes" if m else "no" for m in x["meets"])
              + f" ({x['count']} of {len(x['meets'])}): {'learned' if x['learned'] else 'not learned'}")
    p1 = P["1_shared_old_reproduces_pilot"]
    print(f"\n1. The shared old cells against the pilot (within {REPRO}, argmax overall and expected): "
          + "; ".join(f"s{x['seed']} {x['source']} {_sf(x['overall'])} / {_sf(x['expected'])}" for x in p1["rows"])
          + f" — {_met(p1['met'])}")
    p2 = P["2_favorite_learned_new"]
    print("2. The favorite learned under the new objective in all four cells: "
          + ", ".join(f"{k} {'yes' if x else 'no'}" for k, x in p2["cells"].items()) + f" — {_met(p2['met'])}")
    p3 = P["3_match_learned_new"]
    print(f"3. Every new main head set learns the match: {p3['head_sets']} of {p3['of']} — {_met(p3['met'])}")
    p4 = P["4_favorite_unconditional"]
    print(f"4. The favorite unconditional (A's mass per kind within {UNCONDITIONAL}; head sets meeting the per-seed "
          "condition): " + ("; ".join(f"s{x['seed']} {x['head_set']} {_f(x['match'])} / {_f(x['mismatch'])}"
                                      for x in p4["rows"]) or "none") + f" — {_met(p4['met'])}")
    p5 = P["5_old_at_most_one"]
    print("5. The old objective's cells learned in at most 1 seed: "
          + ", ".join(f"{k} {x}" for k, x in p5["cells"].items()) + f" — {_met(p5['met'])}")
    print(f"\n**The controls' check** (expected overall within {NEAR} of 0.50): " + "; ".join(
        f"{k} " + " / ".join(_f(x) for x in xs) for k, xs in c["controls"]["values"].items())
          + f" — {'holds' if c['controls']['holds'] else 'fails'}")
    print("\n**The readings, per source:**")
    for v, x in c["readings"].items():
        print(f"- {v}: {x}")
    if c["favorite_on_A2"]:
        print("\n**Favorites on A2** (more mass on A2 than on A on matched failures, the per-seed condition met; recorded "
              "and examined): " + "; ".join(f"{x['run']} {x['head_set']} A2 {_f(x['A2'])}, A {_f(x['A'])}"
                                            for x in c["favorite_on_A2"]))
    print("\n**Learned the match** (matched and mismatched expected retries >= 0.40; the 2 x 2's form in parentheses):")
    for run, x in c["match"].items():
        print(f"- {run}: " + ", ".join(f"{nm} {'yes' if y['learned'] else 'no'} ({'yes' if y['two_by_two'] else 'no'})"
                                       for nm, y in x.items()))
    return c


# ---------------------------------------------------------------- the feedback heads of the shared new cells

ENTRIES = ("null", "h1", "h2", "h3", "outcome")             # hp.HintHeads.heads' attention order
HEADS_CELLS = ("oracle_main_shared_new", "c1_main_shared_new")


def feedback_heads(r: dict, nm: str) -> list:
    """One shared head set's two feedback heads, from result.json (hint_merge.merge_report on the final weights, the
    score trees): the head on h1 first, then the other; each with its attention per entry per kind (the visited trees)
    and the probes for A and A1 per kind in its own output at S1 (f1 for head 0, f2 for head 1)."""
    x = r["probes_final"][nm]["shared"]
    a = x["attention"]
    out = []
    for i in (a["h1_head"], 1 - a["h1_head"]):
        hh, st = a["heads"][i], x["stages"][f"f{i + 1}"]
        out.append({"head": i, "role": "on h1" if i == a["h1_head"] else "other",
                    "attention": {kind: dict(zip(ENTRIES, hh[kind])) for kind in ("match", "mismatch")},
                    "A": st["A"], "A1": st["A1"]})
    return out


def heads_report(dirs: list) -> dict:
    """The feedback heads of the shared new-objective cells, per run (feedback_heads)."""
    out = {}
    print("| run | head set | head | attention, matched: " + " / ".join(ENTRIES) + " | mismatched | A at S1: match / "
          "mismatch | A1 at S1: match / mismatch |")
    print("|---|---|---|---|---|---|---|")
    for d in dirs:
        with open(os.path.join(d, "result.json")) as f:
            r = json.load(f)
        run = os.path.basename(d.rstrip("/"))
        out[run] = {}
        for nm in HEADS_CELLS:
            out[run][nm] = hs = feedback_heads(r, nm)
            for h in hs:
                at = lambda k: " / ".join(f"{h['attention'][k][e]:.3f}" for e in ENTRIES)  # noqa: E731
                print(f"| {run} | {nm} | {h['head']} ({h['role']}) | {at('match')} | {at('mismatch')} | "
                      f"{_f(h['A']['match'])} / {_f(h['A']['mismatch'])} | {_f(h['A1']['match'])} / "
                      f"{_f(h['A1']['mismatch'])} |")
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--heads", nargs="+", default=None)
    for f in dataclasses.fields(AssignConfig):
        typ = int if f.type in ("int", int) else str
        p.add_argument(f"--{f.name}", type=typ, default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    if a.heads:
        heads_report(a.heads)
        return
    train(AssignConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(AssignConfig)}))


if __name__ == "__main__":
    main(sys.argv[1:])
