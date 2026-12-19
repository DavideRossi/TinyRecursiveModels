"""The (depth, iteration count) grid of a trained run (README.md, "Evaluation").

    python -m looped_lm.extrap.grid eval RUN_DIR [--ckpt latest|stage0|...] [--depth_max D] [--n_max N]
        [--samples 1000] [--device cuda]       writes RUN_DIR/grid.json (grid_<ckpt>.json for a stage checkpoint)
    python -m looped_lm.extrap.grid report RUN_DIR [RUN_DIR ...] [--threshold 0.9] [--cells]

One held-out set per depth d (data.eval_set), run once to the largest count with the coda and
head applied after every iteration (with the edge-isolation mask if the run was trained with it): first-query accuracy (and over all queries) at every
n = 1 ... n_max. The summary, per d: where the solved region starts (n_start, the smallest n at
accuracy >= threshold), whether it stays solved (every larger n at >= threshold; else the first n
where it drops and the lowest accuracy after the start), and the slope of n_start against d in
three ranges: d <= D_train, D_train < d <= 2 D_train, d > 2 D_train. A slope near 1 is one hop
per iteration; near 1/2, two; n_start growing like log2 d would be pointer jumping. The grid also
holds the current-node accuracy (walk): after iteration k, is the first query's decoded node a_{k-1}
of its path (x at k = 1, the target from k = d + 1 on); walk_through is the last k up to which it
stays at >= threshold, so a walk past the trained depth shows the hop where it breaks. The training
counts of the last stage are D_train ... 2 D_train (each + n_offset): the readout at n below a
stage's lowest count was never trained.

Runs with frozen context (frozen.py) are read through the frozen forward with their handoff. For
the hard handoff the grid also holds walk_tf, the current-node accuracy with the true node handed
over at every iteration: the per-step accuracy. The summary then sets, per depth, the accuracy at
n = d + 1 next to the product of the per-step accuracies of iterations 1 ... d + 1 (reading x,
then the d hops), and, apart, the hold step: the per-step accuracy at k = d + 2 ... n_max, the
target handed over and read back (its mean and its lowest). The hold step is the same computation at
every such k, so a product over it would count one failure many times.

Branching 2 (README "Branching 2: plural states"; the batch has frontier and ell): the grid also
holds, per depth, "branch": the first hop's accuracy (iteration 2 decodes a_1, not the dead end's
first node) overall and by the dead end's length l; the accuracy at n = d + 1 given the first hop
right and given it wrong, and the guessing baseline 1/2 (right) + 1/2 (wrong); and the mass of the
softmax over the node tokens (the soft handoff's distribution) on the true frontier F_{k-1} after
every iteration k, with its split between the path node and the dead end's node where the frontier
has both. With eval_snap (a soft-handoff run whose checks and grid hand over the snapped support,
frozen.snap_support) the grid is read with it, also records per k how often the snapped support
equals F_{k-1} (overall and where F_{k-1} has two nodes), and keeps the own soft handoff's accuracy,
walk and branch table under "own". Chain of thought with backtracking (dfs_dead) has a decoding grid instead
(write_trace_grid): per depth the answer accuracy, the trace's exact match, and the tokens written
(one pass each) against the data's trace length, 2d + l + 1 in expectation.

Fork trees (fork_tree; README "More forks"): the single-fork parts are left out, as l (the longest
dead end) and the guessing baseline describe one fork: the first hop by l, the accuracy given the
first hop and the baseline (branch), and the trace grid's 2d + l + 1 and accuracy by l. The
frontier masses stay ("dead": every frontier node but the path's). Survival per hop by width and
halting: halt_diag.py.

Proposals (proposal; docs/Bounded_Latent_Reasoning_plan.md, stage A): the depth is the walk depth h
from the named child c, iteration 1 reads c and iteration h + 1 the terminal (t or ⊥), so the grid
and its hop products read as above with d = h; a run with absorbing_dead_end hands over its argmax
with ⊥ among the tokens (frozen.walk_ids). Halting and the gate: walker.py.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from ..model import LoopedLM, ModelConfig
from .data import ExtrapData, attention_mask, eval_set, n_range, isolation
from .cot import trace_accuracy, trace_budget
from .frozen import frozen_readout, node_ids, snap_support


def frozen_handoff(train: dict):
    """The handoff of a run trained with frozen context, else None."""
    return train.get("handoff", "latent") if train.get("frozen_context", False) else None


def dead_end_decoding(train: dict) -> bool:
    """Whether a run's hard handoff decodes to ⊥ too (absorbing_dead_end with the hard handoff)."""
    return bool(train.get("absorbing_dead_end", False)) and frozen_handoff(train) == "hard"


def refuse_frozen(train: dict, what: str) -> None:
    """Diagnostics that read the iterations of the plain loop refuse frozen-context runs."""
    if train.get("frozen_context", False):
        raise ValueError(f"{what} does not support runs with frozen context (frozen.py)")


@torch.no_grad()
def accuracy_by_n(model, batch: dict, n_max: int, device, amp: bool, bs: int = 256, isolate: bool = False,
                  frozen: str = None, teacher: bool = False, snap: float = None, dead_end: bool = False) -> dict:
    """{"first": [accuracy of query 0 at n = 1 ... n_max], "all": [over every query], "walk": [query 0's
    current-node accuracy after iteration k = 1 ... n_max: the decoded node is a_{k-1} of its path,
    the target from k = d + 1 on (data.walk_nodes)], "samples": N}. isolate: with the edge-isolation
    mask (data.attention_mask), as the run was trained. frozen: the handoff of a frozen-context run
    (frozen.py), None for the plain loop; teacher (hard handoff only): the true node handed over at
    every iteration; snap (soft handoff only): the snapped handoff at tau = snap (frozen.snap_support),
    and with branching 2 the agreement of the snapped support with F_{k-1} per k. dead_end (hard
    handoff): ⊥ among the tokens handed over (frozen.walk_ids)."""
    if teacher and frozen != "hard":
        raise ValueError("teacher forcing needs the hard handoff")
    if snap and frozen != "soft":
        raise ValueError("snap needs the soft handoff")
    was = model.training
    model.eval()
    ok_first = torch.zeros(n_max, dtype=torch.long, device=device)
    ok_all, ok_walk = torch.zeros_like(ok_first), torch.zeros_like(ok_first)
    N, Q = batch["pos"].shape
    branch = not teacher and "frontier" in batch and batch["frontier"].shape[-1] >= 2
    if branch:
        ids = node_ids(model.config.vocab_size, device)
        col = torch.full((model.config.vocab_size,), -1, dtype=torch.long, device=device)
        col[ids] = torch.arange(len(ids), device=device)
        mass = {k: torch.zeros(n_max, dtype=torch.float64, device=device) for k in ("frontier", "path", "dead")}
        n_open = torch.zeros(n_max, dtype=torch.long, device=device)
        sup_eq, sup_eq_open = (torch.zeros(n_max, dtype=torch.long, device=device) for _ in range(2))
        hop_ok = torch.zeros(N, dtype=torch.bool, device=device)
        ans_ok = torch.zeros(N, dtype=torch.bool, device=device)
    for i in range(0, N, bs):
        tok, pos, tgt, walk = (batch[k][i:i + bs].to(device) for k in ("tokens", "pos", "target", "walk"))
        rows = torch.arange(len(tok), device=device)[:, None]
        if branch:
            front, depth = batch["frontier"][i:i + bs, 0].to(device), batch["depth"][i:i + bs].to(device)

        def readout(k, h):
            logits = model.head(h if frozen else h[rows, pos])  # [b, Q, V]
            pred = logits.argmax(-1)
            ok = pred == tgt
            ok_first[k - 1] += ok[:, 0].sum()
            ok_all[k - 1] += ok.sum()
            ok_walk[k - 1] += (pred[:, 0] == walk[:, 0, min(k - 1, walk.shape[-1] - 1)]).sum()
            if branch:
                sl = slice(i, i + len(tok))
                if k == 2:
                    hop_ok[sl] = pred[:, 0] == walk[:, 0, 1]
                at = depth + 1 == k
                ans_ok[sl] = torch.where(at, ok[:, 0], ans_ok[sl])
                p = torch.softmax(logits[:, 0][..., ids].float(), -1)  # [b, nodes]
                f = front[:, min(k - 1, front.shape[1] - 1)]  # [b, F]
                pf = torch.where(f >= 0, p.gather(1, col[f.clamp(min=0)].clamp(min=0)), torch.zeros_like(f, dtype=p.dtype))
                mass["frontier"][k - 1] += pf.sum().double()
                both = (f[:, 1:] >= 0).any(-1)
                n_open[k - 1] += both.sum()
                mass["path"][k - 1] += pf[both, 0].sum().double()
                mass["dead"][k - 1] += pf[both, 1:].sum().double()
                if snap:
                    sup = snap_support(model, h[:, :1], snap)[:, 0]  # [b, nodes]
                    truth = torch.zeros(len(f), len(ids) + 1, dtype=torch.bool, device=device)
                    truth.scatter_(1, torch.where(f >= 0, col[f.clamp(min=0)], torch.full_like(f, len(ids))), True)
                    same = (sup == truth[:, :len(ids)]).all(-1)
                    sup_eq[k - 1] += same.sum()
                    sup_eq_open[k - 1] += (same & both).sum()
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            if frozen:
                frozen_readout(model, tok, pos, n_max, readout, attention_mask(tok, isolate), frozen,
                               walk if teacher else None, snap=snap or None, dead_end=dead_end)
            else:
                model.readout_states(tok, n_max, readout, attention_mask(tok, isolate))
    model.train(was)
    out = {"first": (ok_first.float() / N).tolist(), "all": (ok_all.float() / (N * Q)).tolist(),
           "walk": (ok_walk.float() / N).tolist(), "samples": N}
    if branch:
        ell, depth = batch["ell"][:, 0].to(device), batch["depth"].to(device)
        two = depth >= 2
        by = {str(e): [int((hop_ok & (ell == e) & two).sum()), int(((ell == e) & two).sum())]
              for e in sorted(set(ell[two].tolist()))}
        given = {"right": [int((ans_ok & hop_ok & two).sum()), int((hop_ok & two).sum())],
                 "wrong": [int((ans_ok & ~hop_ok & two).sum()), int((~hop_ok & two).sum())]}
        out["branch"] = {"first_hop": [int((hop_ok & two).sum()), int(two.sum())], "first_hop_by_ell": by,
                         "acc_given_first_hop": given, "frontier_mass": (mass["frontier"] / N).tolist(),
                         "open": n_open.tolist(),
                         "path_mass_open": (mass["path"] / n_open.clamp(min=1)).tolist(),
                         "dead_mass_open": (mass["dead"] / n_open.clamp(min=1)).tolist()}
        if snap:
            out["branch"].update(snap=snap, support_eq=(sup_eq.double() / N).tolist(),
                                 support_eq_open=(sup_eq_open.double() / n_open.clamp(min=1)).tolist())
    return out


def run_grid(model, data: ExtrapData, depths, n_max: int, samples: int, device, amp: bool, bs: int = 256,
             isolate: bool = False, frozen: str = None, snap: float = None, dead_end: bool = False) -> dict:
    out = {"depths": list(depths), "n_max": n_max, "samples": samples, "first": {}, "all": {}, "walk": {}}
    if frozen:
        out["frozen_handoff"] = frozen
    if frozen == "hard":
        out["walk_tf"] = {}
    for d in depths:
        s = eval_set(data, d, samples)
        r = accuracy_by_n(model, s, n_max, device, amp, bs, isolate, frozen, snap=snap, dead_end=dead_end)
        out["first"][str(d)], out["all"][str(d)], out["walk"][str(d)] = r["first"], r["all"], r["walk"]
        if "branch" in r:
            out.setdefault("branch", {})[str(d)] = r["branch"]
        print(f"grid{f' (snap {snap:g})' if snap else ''} d = {d}: " + " ".join(f"{a:.2f}" for a in r["first"]),
              flush=True)
        print(f"grid walk d = {d}: " + " ".join(f"{a:.2f}" for a in r["walk"]), flush=True)
        if frozen == "hard":
            tf = accuracy_by_n(model, s, n_max, device, amp, bs, isolate, frozen, teacher=True, dead_end=dead_end)["walk"]
            out["walk_tf"][str(d)] = tf
            print(f"grid walk, true node handed over, d = {d}: " + " ".join(f"{a:.2f}" for a in tf), flush=True)
    return out


def hop_products(first: dict, walk_tf: dict) -> dict:
    """Per depth d: the accuracy at n = d + 1 and the product of the per-step accuracies (walk_tf) of
    iterations 1 ... d + 1; the hold step's accuracy (walk_tf at k = d + 2 ... n_max: the target handed
    over, the target read), its mean and lowest (None if n_max < d + 2)."""
    out = {}
    for key, accs in first.items():
        d, tf = int(key), walk_tf[key]
        hold = tf[d + 1:]
        out[key] = {"acc_at_d_plus_1": accs[d] if d < len(accs) else None,
                    "product_to_d_plus_1": float(np.prod(tf[:d + 1])) if d < len(tf) else None,
                    "hold_mean": float(np.mean(hold)) if hold else None,
                    "hold_min": float(min(hold)) if hold else None}
    return out


def walk_through(walk: list, threshold: float) -> int:
    """The last iteration k such that the current node is decoded at >= threshold at every k' <= k
    (0: not even x at iteration 1)."""
    return next((k for k, a in enumerate(walk) if a < threshold), len(walk))


def _slope(points):
    if len(points) < 2 or len({d for d, _ in points}) < 2:
        return None
    d, n = np.asarray(points, dtype=float).T
    return float(np.polyfit(d, n, 1)[0])


def summarize_grid(first: dict, threshold: float, d_train: int, walk: dict = None) -> dict:
    """Per depth: n_start, stays, first_drop, min_after_start, acc_at_n_max; with walk (the
    per-iteration current-node accuracy), walk_through (walk_through()); and the slope of n_start
    against d in each range (None with fewer than 2 depths solved there)."""
    per_d = {}
    for key, accs in first.items():
        d = int(key)
        start = next((n for n, a in enumerate(accs, 1) if a >= threshold), None)
        row = {"n_start": start, "acc_at_n_max": accs[-1], "best": max(accs)}
        if walk is not None:
            row["walk_through"] = walk_through(walk[key], threshold)
        if start is not None:
            after = accs[start - 1:]
            drop = next((n for n, a in enumerate(after, start) if a < threshold), None)
            row.update(stays=drop is None, first_drop=drop, min_after_start=min(after))
        per_d[d] = row
    ranges = {"d<=D": (1, d_train), "D<d<=2D": (d_train + 1, 2 * d_train), "d>2D": (2 * d_train + 1, 10 ** 9)}
    slopes = {}
    for name, (lo, hi) in ranges.items():
        pts = [(d, r["n_start"]) for d, r in per_d.items() if lo <= d <= hi and r["n_start"] is not None]
        slopes[name] = {"slope": _slope(pts), "depths_solved": len(pts),
                        "depths": sum(lo <= d <= hi for d in per_d)}
    return {"threshold": threshold, "d_train": d_train, "per_depth": {str(d): per_d[d] for d in sorted(per_d)},
            "slopes": slopes}


def load_run(run_dir: str, ckpt: str = "latest", device="cpu"):
    """(model, train config dict, ExtrapData) of a run's checkpoint: ckpt_latest.pt or ckpt_<stageK>.pt."""
    path = os.path.join(run_dir, f"ckpt_{ckpt}.pt")
    ck = torch.load(path, map_location=device, weights_only=False)
    model = LoopedLM(ModelConfig.from_dict(ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    t = ck["train_config"]
    data = ExtrapData(edges=t["edges"], num_targets=t["num_targets"], num_queries=t["num_queries"],
                      branching=t["branching"], edge_order=t.get("edge_order", "random"),
                      self_loops=t.get("self_loops", False), answer_format=t.get("answer_format", "direct"),
                      dead_end_shorter=t.get("dead_end_shorter", False),
                      dead_end_terminals=t.get("dead_end_terminals", False),
                      fork_tree=t.get("fork_tree", False), proposal=t.get("proposal", False),
                      absorbing_dead_end=t.get("absorbing_dead_end", False))
    return model, t, data, ck


def grid_defaults(train: dict, data: ExtrapData) -> tuple:
    """(depth_max, n_max, D_train): 3 D_train (at most what the edge budget holds) and 4x the largest
    training count."""
    d_train = max(int(x) for x in train["stages"].split(","))
    d_max = train.get("grid_depth_max") or min(3 * d_train, data.max_depth())
    n_max = train.get("grid_n_max") or 4 * n_range(d_train, train["n_ratio"], train.get("n_offset", 0))[1]
    return d_max, n_max, d_train


def write_grid(run_dir: str, model, train: dict, data: ExtrapData, device, amp: bool, ckpt: str = "latest",
               depth_max: int = 0, n_max: int = 0, samples: int = 0, step: int = None) -> dict:
    d_max, n_def, d_train = grid_defaults(train, data)
    depth_max, n_max = depth_max or d_max, n_max or n_def
    samples = samples or train.get("grid_samples", 1000)
    snap = train.get("eval_snap") or None
    g = run_grid(model, data, range(1, depth_max + 1), n_max, samples, device, amp,
                 isolate=isolation(train), frozen=frozen_handoff(train), snap=snap,
                 dead_end=dead_end_decoding(train))
    if snap:  # the own soft handoff alongside
        own = run_grid(model, data, range(1, depth_max + 1), n_max, samples, device, amp,
                       isolate=isolation(train), frozen=frozen_handoff(train))
        g.update(eval_snap=snap, own={k: own[k] for k in ("first", "walk", "branch") if k in own})
    g.update(checkpoint=ckpt, step=step, d_train=d_train,
             summary=summarize_grid(g["first"], train.get("threshold", 0.9), d_train, g["walk"]))
    if "walk_tf" in g:
        g["summary"]["hop_products"] = hop_products(g["first"], g["walk_tf"])
    if train.get("fork_tree"):
        g["fork_tree"] = True
        for b in list(g.get("branch", {}).values()) + list(g.get("own", {}).get("branch", {}).values()):
            for key in FORK_TREE_DROPPED:
                b.pop(key, None)
    if "branch" in g:
        g["summary"]["branch"] = branch_summary(g)
    name = "grid.json" if ckpt == "latest" else f"grid_{ckpt}.json"
    with open(os.path.join(run_dir, name), "w") as f:
        json.dump(g, f, indent=1)
    return g


FORK_TREE_DROPPED = ("first_hop_by_ell", "acc_given_first_hop")  # single-fork entries (module docstring)


def branch_summary(g: dict) -> dict:
    """Per depth >= 2 of a grid with "branch": the accuracy at n = d + 1, the first hop (overall and
    by l), the accuracy given the first hop right / wrong, the guessing baseline 1/2 (right) + 1/2
    (wrong), the lowest frontier mass over k = 1 ... d + 1, and the path and dead-end mass averaged
    over the iterations where the frontier has both."""
    out = {}
    for key, b in g["branch"].items():
        d = int(key)
        if d < 2 or not b["first_hop"][1]:
            continue
        frac = lambda x: x[0] / x[1] if x[1] else None  # noqa: E731
        given = b.get("acc_given_first_hop")
        right, wrong = (frac(given["right"]), frac(given["wrong"])) if given else (None, None)
        opn = [k for k in range(d + 1) if b["open"][k]]
        w = np.asarray([b["open"][k] for k in opn], dtype=float)
        out[key] = {"acc_at_d_plus_1": g["first"][key][d], "first_hop": frac(b["first_hop"]),
                    "first_hop_by_ell": {e: frac(x) for e, x in b.get("first_hop_by_ell", {}).items()},
                    "acc_first_hop_right": right, "acc_first_hop_wrong": wrong,
                    "guessing_baseline": None if right is None or wrong is None else (right + wrong) / 2,
                    "frontier_mass_min": min(b["frontier_mass"][:d + 1]),
                    "path_mass_open": float(np.average([b["path_mass_open"][k] for k in opn], weights=w)) if opn else None,
                    "dead_mass_open": float(np.average([b["dead_mass_open"][k] for k in opn], weights=w)) if opn else None}
    return out


def write_trace_grid(run_dir: str, model, train: dict, data: ExtrapData, device, amp: bool, ckpt: str = "latest",
                     depth_max: int = 0, samples: int = 0, step: int = None) -> dict:
    """The decoding grid of a dfs_dead chain-of-thought run (grid.json): per depth 1 ... depth_max
    (default as the loops' grid), cot.trace_accuracy of the first query with the run's mask, and
    expected_tokens, the mean of 2d + l + 1 over the set (the trace length expected over the order
    of the two branches)."""
    d_max, _, d_train = grid_defaults(train, data)
    depth_max = depth_max or d_max
    samples = samples or train.get("grid_samples", 1000)
    g = {"kind": "trace", "depths": list(range(1, depth_max + 1)), "samples": samples, "checkpoint": ckpt,
         "step": step, "d_train": d_train, "per_depth": {}}
    if train.get("fork_tree"):
        g["fork_tree"] = True
    for d in g["depths"]:
        s = eval_set(data, d, samples)
        r = trace_accuracy(model, s, device, amp, trace_budget(d), isolate=isolation(train))
        if train.get("fork_tree"):
            r.pop("by_ell", None)
            r["expected_tokens"] = None
        else:
            ell = s["ell"][:, 0].double() if "ell" in s else torch.zeros(len(s["tokens"]), dtype=torch.float64)
            r["expected_tokens"] = float(torch.where(ell > 0, 2 * d + ell + 1, torch.full_like(ell, 2 * d)).mean())
        g["per_depth"][str(d)] = r
        ex = "" if r["expected_tokens"] is None else f", 2d + l + 1: {r['expected_tokens']:.2f}"
        print(f"trace grid d = {d}: answer {r['acc']:.3f}, exact {r['exact']:.3f}, mean tokens "
              f"{r['mean_tokens'] if r['mean_tokens'] is None else round(r['mean_tokens'], 2)} "
              f"(data {r['ref_tokens']:.2f}{ex})", flush=True)
    th = train.get("threshold", 0.9)
    g["summary"] = {"threshold": th, "solved": [d for d in g["depths"] if g["per_depth"][str(d)]["acc"] >= th],
                    "acc": {str(d): g["per_depth"][str(d)]["acc"] for d in g["depths"]}}
    name = "grid.json" if ckpt == "latest" else f"grid_{ckpt}.json"
    with open(os.path.join(run_dir, name), "w") as f:
        json.dump(g, f, indent=1)
    return g


def print_trace_report(run_dir: str, g: dict, threshold: float) -> None:
    print(f"\n## {run_dir} (chain of thought, dfs_dead; step {g.get('step')}, D_train {g['d_train']}, "
          f"{g['samples']} samples per depth)\n")
    print("| d | answer | exact trace | ended | mean tokens (= passes) | data's trace | 2d + l + 1 | S's iterations d + 1 |")
    print("|---|---|---|---|---|---|---|---|")
    for d in g["depths"]:
        r = g["per_depth"][str(d)]
        mt = "-" if r["mean_tokens"] is None else f"{r['mean_tokens']:.2f}"
        et = "-" if r.get("expected_tokens") is None else f"{r['expected_tokens']:.2f}"
        print(f"| {d} | {r['acc']:.3f}{' *' if r['acc'] >= threshold else ''} | {r['exact']:.3f} | {r['ended']:.3f} | "
              f"{mt} | {r['ref_tokens']:.2f} | {et} | {d + 1} |")
    print(f"\n(* at >= {threshold})")
    by = {d: g["per_depth"][str(d)].get("by_ell") for d in g["depths"]}
    ells = sorted({int(e) for x in by.values() if x for e in x})
    if ells:
        print("\nanswer accuracy by the dead end's length l:\n")
        print("| d | " + " | ".join(f"l = {e}" for e in ells) + " |")
        print("|---|" + "---|" * len(ells))
        for d in g["depths"]:
            x = by[d] or {}
            print(f"| {d} | " + " | ".join(f"{x[str(e)]['acc']:.3f}" if str(e) in x else "-" for e in ells) + " |")


def print_snap(g: dict) -> None:
    """The snapped handoff's table of a grid with eval_snap: per depth the accuracy at n = d + 1,
    snapped and own; per k = 1 ... d + 1 the snapped support's agreement with F_{k-1}; pooled over
    those k where F_{k-1} has two nodes (open) and one (closed)."""
    snap, br = g["eval_snap"], g.get("branch", {})
    K = max(int(d) for d in br) + 1 if br else 0
    print(f"\nsnapped handoff (tau = {snap:g}) in the checks and the grid, the own soft handoff alongside; "
          "the snapped support equals F_(k-1), per k\n")
    print("| d | snapped: acc at n = d + 1 | own: acc at n = d + 1 | " + " | ".join(f"k = {k}" for k in range(1, K + 1))
          + " | open | closed |")
    print("|---|---|---|" + "---|" * (K + 2))
    for key in g["first"]:
        d = int(key)
        cells = [f"{g['first'][key][d]:.3f}", f"{g['own']['first'][key][d]:.3f}"]
        b = br.get(key)
        if b and "support_eq" in b:
            N = g["samples"]
            eq, o = b["support_eq"][:d + 1], b["open"][:d + 1]
            eo = sum(b["support_eq_open"][k] * o[k] for k in range(d + 1))
            ec = sum(x * N for x in eq) - eo
            no, nc = sum(o), N * (d + 1) - sum(o)
            cells += [f"{eq[k]:.3f}" if k <= d else "" for k in range(K)]
            cells += [f"{eo / no:.3f}" if no else "-", f"{ec / nc:.3f}" if nc else "-"]
        else:
            cells += [""] * K + ["-", "-"]
        print(f"| {d} | " + " | ".join(cells) + " |")


def print_report(run_dir: str, threshold: float, cells: bool, name: str = "grid.json") -> None:
    with open(os.path.join(run_dir, name)) as f:
        g = json.load(f)
    if g.get("kind") == "trace":
        return print_trace_report(run_dir, g, threshold)
    walk = g.get("walk")  # grids written before the walk readout have none
    s = summarize_grid(g["first"], threshold, g["d_train"], walk)
    print(f"\n## {run_dir} ({name}, step {g.get('step')}, D_train {g['d_train']}, {g['samples']} samples per depth)\n")
    wh = " walk through k (of d + 1) |" if walk else ""
    print("| d | n_start | n_start / d | stays | first drop | min after start | acc at n_max | best |" + wh)
    print("|---|---|---|---|---|---|---|---|" + ("---|" if walk else ""))
    for d, r in s["per_depth"].items():
        st = r["n_start"]
        cols = (["-"] * 5 if st is None else
                [str(st), f"{st / int(d):.2f}", "yes" if r["stays"] else "no", str(r["first_drop"] or "-"),
                 f"{r['min_after_start']:.3f}"])
        cols += [f"{r['acc_at_n_max']:.3f}", f"{r['best']:.3f}"]
        if walk:
            cols.append(f"{r['walk_through']} ({int(d) + 1})")
        print("| " + " | ".join([d] + cols) + " |")
    print()
    for k, v in s["slopes"].items():
        sl = "-" if v["slope"] is None else f"{v['slope']:.2f}"
        print(f"slope of n_start against d, {k}: {sl} ({v['depths_solved']} of {v['depths']} depths solved)")
    if "walk_tf" in g:
        hp = hop_products(g["first"], g["walk_tf"])
        print("\nhard handoff: accuracy against the product of the per-step accuracies (true node handed over)\n")
        print("| d | acc at n = d + 1 | product, k = 1 ... d + 1 | hold step, mean over k = d + 2 ... n_max "
              "| hold step, lowest |")
        print("|---|---|---|---|---|")
        for d, r in hp.items():
            f = [("-" if x is None else f"{x:.3f}") for x in
                 (r["acc_at_d_plus_1"], r["product_to_d_plus_1"], r["hold_mean"], r["hold_min"])]
            print(f"| {d} | " + " | ".join(f) + " |")
    if "branch" in g:
        bs = branch_summary(g)
        f3 = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
        fwd = (f"the snapped handoff, tau = {g['eval_snap']:g}; the own handoff's accuracy is in the table below"
               if "eval_snap" in g else "the model's own forward")
        if g.get("fork_tree"):
            print(f"\nfork trees: the frontier ({fwd}; survival per hop by width and halting: halt_diag.py)\n")
            print("| d | acc at n = d + 1 | frontier mass, lowest k <= d + 1 | path mass, open | dead-end mass, open |")
            print("|---|---|---|---|---|")
            for d, r in bs.items():
                print(f"| {d} | " + " | ".join(f3(r[x]) for x in ("acc_at_d_plus_1", "frontier_mass_min",
                                                                   "path_mass_open", "dead_mass_open")) + " |")
            print("\n(open: the iterations whose true frontier has two or more nodes; dead-end mass: every node "
                  "but the path's)")
        else:
            ells = sorted({int(e) for r in bs.values() for e in r["first_hop_by_ell"]})
            print(f"\nbranching 2: the branch point and the frontier ({fwd})\n")
            print("| d | acc at n = d + 1 | first hop | " + " | ".join(f"first hop, l = {e}" for e in ells)
                  + " | acc, first hop right | acc, first hop wrong | guessing baseline | frontier mass, lowest k <= d + 1 "
                  "| path mass, open | dead-end mass, open |")
            print("|---|---|---|" + "---|" * len(ells) + "---|---|---|---|---|---|")
            for d, r in bs.items():
                cols = [f3(r["acc_at_d_plus_1"]), f3(r["first_hop"])]
                cols += [f3(r["first_hop_by_ell"].get(str(e))) for e in ells]
                cols += [f3(r["acc_first_hop_right"]), f3(r["acc_first_hop_wrong"]), f3(r["guessing_baseline"]),
                         f3(r["frontier_mass_min"]), f3(r["path_mass_open"]), f3(r["dead_mass_open"])]
                print(f"| {d} | " + " | ".join(cols) + " |")
            print("\n(guessing baseline: 1/2 (acc given the first hop right) + 1/2 (acc given it wrong); open: the "
                  "iterations whose true frontier has the path node and the dead end's node)")
    if "eval_snap" in g:
        print_snap(g)
    if cells:
        n_max = g["n_max"]
        tables = [("first-query accuracy", g["first"])]
        if walk:
            tables.append(("current-node accuracy (first query: a_{k-1}, the target from k = d + 1)", walk))
        if "walk_tf" in g:
            tables.append(("per-step accuracy, the true node handed over at every iteration", g["walk_tf"]))
        for title, t in tables:
            print(f"\n{title} x 100, rows d, columns n:\n")
            print("| d | " + " | ".join(str(n) for n in range(1, n_max + 1)) + " |")
            print("|---|" + "---|" * n_max)
            for d in g["depths"]:
                print(f"| {d} | " + " | ".join(f"{100 * a:.0f}" for a in t[str(d)]) + " |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.grid", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("run_dir")
    e.add_argument("--ckpt", default="latest")
    e.add_argument("--depth_max", type=int, default=0)
    e.add_argument("--n_max", type=int, default=0)
    e.add_argument("--samples", type=int, default=0)
    e.add_argument("--device", default="cuda")
    r = sub.add_parser("report")
    r.add_argument("run_dirs", nargs="+")
    r.add_argument("--threshold", type=float, default=0.9)
    r.add_argument("--cells", action="store_true", help="also the whole grid")
    r.add_argument("--name", default="grid.json")
    a = p.parse_args(argv)
    if a.cmd == "eval":
        device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
        model, train, data, ck = load_run(a.run_dir, a.ckpt, device)
        if train.get("answer_format") == "dfs_dead":
            write_trace_grid(a.run_dir, model, train, data, device, device.type == "cuda", a.ckpt, a.depth_max,
                             a.samples, ck.get("step"))
        else:
            write_grid(a.run_dir, model, train, data, device, device.type == "cuda", a.ckpt, a.depth_max, a.n_max,
                       a.samples, ck.get("step"))
        print_report(a.run_dir, train.get("threshold", 0.9), True,
                     "grid.json" if a.ckpt == "latest" else f"grid_{a.ckpt}.json")
    else:
        for d in a.run_dirs:
            print_report(d, a.threshold, a.cells, a.name)


if __name__ == "__main__":
    sys.exit(main())
