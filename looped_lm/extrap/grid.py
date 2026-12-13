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
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from ..model import LoopedLM, ModelConfig
from .data import ExtrapData, attention_mask, eval_set, n_range
from .frozen import frozen_readout


def frozen_handoff(train: dict):
    """The handoff of a run trained with frozen context, else None."""
    return train.get("handoff", "latent") if train.get("frozen_context", False) else None


def refuse_frozen(train: dict, what: str) -> None:
    """Diagnostics that read the iterations of the plain loop refuse frozen-context runs."""
    if train.get("frozen_context", False):
        raise ValueError(f"{what} does not support runs with frozen context (frozen.py)")


@torch.no_grad()
def accuracy_by_n(model, batch: dict, n_max: int, device, amp: bool, bs: int = 256, isolate: bool = False,
                  frozen: str = None, teacher: bool = False) -> dict:
    """{"first": [accuracy of query 0 at n = 1 ... n_max], "all": [over every query], "walk": [query 0's
    current-node accuracy after iteration k = 1 ... n_max: the decoded node is a_{k-1} of its path,
    the target from k = d + 1 on (data.walk_nodes)], "samples": N}. isolate: with the edge-isolation
    mask (data.attention_mask), as the run was trained. frozen: the handoff of a frozen-context run
    (frozen.py), None for the plain loop; teacher (hard handoff only): the true node handed over at
    every iteration."""
    if teacher and frozen != "hard":
        raise ValueError("teacher forcing needs the hard handoff")
    was = model.training
    model.eval()
    ok_first = torch.zeros(n_max, dtype=torch.long, device=device)
    ok_all, ok_walk = torch.zeros_like(ok_first), torch.zeros_like(ok_first)
    N, Q = batch["pos"].shape
    for i in range(0, N, bs):
        tok, pos, tgt, walk = (batch[k][i:i + bs].to(device) for k in ("tokens", "pos", "target", "walk"))
        rows = torch.arange(len(tok), device=device)[:, None]

        def readout(k, h):
            pred = model.head(h if frozen else h[rows, pos]).argmax(-1)  # [b, Q]
            ok = pred == tgt
            ok_first[k - 1] += ok[:, 0].sum()
            ok_all[k - 1] += ok.sum()
            ok_walk[k - 1] += (pred[:, 0] == walk[:, 0, min(k - 1, walk.shape[-1] - 1)]).sum()
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            if frozen:
                frozen_readout(model, tok, pos, n_max, readout, attention_mask(tok, isolate), frozen,
                               walk if teacher else None)
            else:
                model.readout_states(tok, n_max, readout, attention_mask(tok, isolate))
    model.train(was)
    return {"first": (ok_first.float() / N).tolist(), "all": (ok_all.float() / (N * Q)).tolist(),
            "walk": (ok_walk.float() / N).tolist(), "samples": N}


def run_grid(model, data: ExtrapData, depths, n_max: int, samples: int, device, amp: bool, bs: int = 256,
             isolate: bool = False, frozen: str = None) -> dict:
    out = {"depths": list(depths), "n_max": n_max, "samples": samples, "first": {}, "all": {}, "walk": {}}
    if frozen:
        out["frozen_handoff"] = frozen
    if frozen == "hard":
        out["walk_tf"] = {}
    for d in depths:
        s = eval_set(data, d, samples)
        r = accuracy_by_n(model, s, n_max, device, amp, bs, isolate, frozen)
        out["first"][str(d)], out["all"][str(d)], out["walk"][str(d)] = r["first"], r["all"], r["walk"]
        print(f"grid d = {d}: " + " ".join(f"{a:.2f}" for a in r["first"]), flush=True)
        print(f"grid walk d = {d}: " + " ".join(f"{a:.2f}" for a in r["walk"]), flush=True)
        if frozen == "hard":
            tf = accuracy_by_n(model, s, n_max, device, amp, bs, isolate, frozen, teacher=True)["walk"]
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
                      self_loops=t.get("self_loops", False), answer_format=t.get("answer_format", "direct"))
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
    g = run_grid(model, data, range(1, depth_max + 1), n_max, samples, device, amp,
                 isolate=train.get("edge_isolation", False), frozen=frozen_handoff(train))
    g.update(checkpoint=ckpt, step=step, d_train=d_train,
             summary=summarize_grid(g["first"], train.get("threshold", 0.9), d_train, g["walk"]))
    if "walk_tf" in g:
        g["summary"]["hop_products"] = hop_products(g["first"], g["walk_tf"])
    name = "grid.json" if ckpt == "latest" else f"grid_{ckpt}.json"
    with open(os.path.join(run_dir, name), "w") as f:
        json.dump(g, f, indent=1)
    return g


def print_report(run_dir: str, threshold: float, cells: bool, name: str = "grid.json") -> None:
    with open(os.path.join(run_dir, name)) as f:
        g = json.load(f)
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
        write_grid(a.run_dir, model, train, data, device, device.type == "cuda", a.ckpt, a.depth_max, a.n_max,
                   a.samples, ck.get("step"))
        print_report(a.run_dir, train.get("threshold", 0.9), True,
                     "grid.json" if a.ckpt == "latest" else f"grid_{a.ckpt}.json")
    else:
        for d in a.run_dirs:
            print_report(d, a.threshold, a.cells, a.name)


if __name__ == "__main__":
    sys.exit(main())
