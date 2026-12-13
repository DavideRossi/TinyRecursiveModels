"""No-training diagnostic of soft-handoff runs (README.md, "Frozen context and a handoff format").

    python -m looped_lm.extrap.soft_diag RUN_DIR [RUN_DIR ...] [--depth_max 12] [--n_max 36]
        [--samples 1000] [--device cuda] [--out PATH]

For each run trained with frozen context and the soft handoff, on the grid's held-out sets (the
first query, as the grid reads it):

(a) The same weights read with the hard handoff at inference: the argmax node's embedding is handed
    over at every iteration (rescaled as in training). Per depth: the accuracy at every n, the
    current-node accuracy (walk), and the per-step accuracy with the true node handed over (walk_tf).
    The report sets these next to the run's own soft grid (grid.json).

(b) The soft distribution at the query, softmax(head(h_k) over the node tokens), the vector the
    soft handoff mixes, after every iteration k of the soft forward. With j = min(k - 1, d) the
    index of the current node on the path a_0 = x, ..., a_d = the target, its mass is split, each
    node counted once in this order: the current node a_j; the previous path node a_{j-1}; the next
    path node a_{j+1}; another path node; another listed target (the prompt's target list without
    a_d); off the path (every other node). The means are over every sample, and over the samples
    whose argmax at k is not the current node (the errors; their count is kept).

Writes the JSON (default RUN_DIR/soft_diag.json for one run, else --out) and prints the tables.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from .cot import listed_targets
from .data import attention_mask, eval_set
from .frozen import frozen_readout, node_ids
from .grid import accuracy_by_n, frozen_handoff, grid_defaults, hop_products, load_run, walk_through

CATEGORIES = ("current", "previous", "next", "other_path", "other_target", "off_path")


def categories(walk0: torch.Tensor, targets: torch.Tensor, d: int, k: int, col: torch.Tensor, N: int) -> torch.Tensor:
    """[B, N] category index (CATEGORIES) of every node column at iteration k. walk0 [B, P]: the first
    query's path (a_0 ... a_d, then a_d repeated); targets [B, T]: the listed targets; col: node id ->
    column (-1 elsewhere)."""
    B = len(walk0)
    cat = torch.full((B, N), CATEGORIES.index("off_path"), dtype=torch.long, device=walk0.device)
    path = walk0[:, :d + 1]
    j = min(k - 1, d)

    def put(ids, c):  # nodes already assigned keep their category: assign in reverse precedence
        cat.scatter_(1, col[ids], c)
    put(targets, CATEGORIES.index("other_target"))
    put(path, CATEGORIES.index("other_path"))
    if j < d:
        put(path[:, j + 1:j + 2], CATEGORIES.index("next"))
    if j >= 1:
        put(path[:, j - 1:j], CATEGORIES.index("previous"))
    put(path[:, j:j + 1], CATEGORIES.index("current"))
    return cat


@torch.no_grad()
def soft_distribution(model, batch: dict, d: int, n_max: int, num_targets: int, device, amp: bool,
                      bs: int = 256, isolate: bool = False) -> dict:
    """(b) of the module docstring at one depth (num_targets: the listed targets per prompt): {"all": [n_max][categories], "errors": [n_max][categories],
    "error_count": [n_max], "samples": N}."""
    was = model.training
    model.eval()
    ids = node_ids(model.config.vocab_size, device)
    N_nodes = len(ids)
    col = torch.full((model.config.vocab_size,), -1, dtype=torch.long, device=device)
    col[ids] = torch.arange(N_nodes, device=device)
    C = len(CATEGORIES)
    tot = torch.zeros(n_max, C, dtype=torch.float64, device=device)
    err = torch.zeros_like(tot)
    n_err = torch.zeros(n_max, dtype=torch.long, device=device)
    N = len(batch["tokens"])
    T = batch["walk"].shape[-1]
    for i in range(0, N, bs):
        tok, pos, walk = (batch[k][i:i + bs].to(device) for k in ("tokens", "pos", "walk"))
        walk0 = walk[:, 0]
        targets = listed_targets(tok, num_targets)

        def readout(k, h):
            p = torch.softmax(model.head(h[:, 0])[..., ids].float(), dim=-1)  # [b, N_nodes]
            cat = categories(walk0, targets, d, k, col, N_nodes)
            mass = torch.zeros(len(p), C, dtype=torch.float64, device=device)
            mass.scatter_add_(1, cat, p.double())
            tot[k - 1] += mass.sum(0)
            wrong = ids[p.argmax(-1)] != walk0[:, min(k - 1, T - 1)]
            err[k - 1] += mass[wrong].sum(0)
            n_err[k - 1] += wrong.sum()
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            frozen_readout(model, tok, pos, n_max, readout, attention_mask(tok, isolate), "soft")
    model.train(was)
    errors = (err / n_err.clamp(min=1)[:, None].double())
    return {"all": (tot / N).tolist(), "errors": errors.tolist(), "error_count": n_err.tolist(), "samples": N}


def diagnose(run_dir: str, device, depth_max: int = 0, n_max: int = 0, samples: int = 0, bs: int = 256) -> dict:
    model, train, data, ck = load_run(run_dir, "latest", device)
    if frozen_handoff(train) != "soft":
        raise ValueError(f"{run_dir}: soft_diag reads runs trained with frozen context and the soft handoff")
    d_max, n_def, d_train = grid_defaults(train, data)
    depth_max, n_max = depth_max or d_max, n_max or n_def
    samples = samples or train.get("grid_samples", 1000)
    amp, isolate = torch.device(device).type == "cuda", train.get("edge_isolation", False)
    out = {"run": run_dir, "step": ck.get("step"), "depths": list(range(1, depth_max + 1)), "n_max": n_max,
           "samples": samples, "categories": list(CATEGORIES), "argmax": {"first": {}, "walk": {}, "walk_tf": {}},
           "soft_distribution": {}}
    for d in out["depths"]:
        s = eval_set(data, d, samples)
        r = accuracy_by_n(model, s, n_max, device, amp, bs, isolate, "hard")
        tf = accuracy_by_n(model, s, n_max, device, amp, bs, isolate, "hard", teacher=True)["walk"]
        out["argmax"]["first"][str(d)], out["argmax"]["walk"][str(d)] = r["first"], r["walk"]
        out["argmax"]["walk_tf"][str(d)] = tf
        out["soft_distribution"][str(d)] = soft_distribution(model, s, d, n_max, data.num_targets, device, amp, bs, isolate)
        print(f"{run_dir} d = {d}: argmax handoff, accuracy at n = d + 1 {r['first'][d]:.3f}", flush=True)
    out["argmax"]["hop_products"] = hop_products(out["argmax"]["first"], out["argmax"]["walk_tf"])
    return out


def _grid(run_dir: str):
    path = os.path.join(run_dir, "grid.json")
    return json.load(open(path)) if os.path.exists(path) else None


def print_diag(r: dict, threshold: float = 0.9) -> None:
    g = _grid(r["run"])
    print(f"\n## {r['run']} (step {r['step']}, {r['samples']} samples per depth)\n")
    print("(a) the same weights, soft handoff (the run's grid) against the argmax handoff\n")
    print("| d | soft: acc at n = d + 1 | soft: walk through | argmax: acc at n = d + 1 | argmax: walk through "
          "| argmax, true node handed over: mean per-hop accuracy, k = 2 ... d + 1 | product, k = 1 ... d + 1 "
          "| hold step |")
    print("|---|---|---|---|---|---|---|---|")
    a, hp = r["argmax"], r["argmax"]["hop_products"]
    for d in r["depths"]:
        key = str(d)
        soft = ([f"{g['first'][key][d]:.3f}", str(walk_through(g["walk"][key], threshold))]
                if g and key in g["first"] else ["-", "-"])
        tf = a["walk_tf"][key]
        print(f"| {d} | " + " | ".join(soft + [f"{a['first'][key][d]:.3f}", str(walk_through(a["walk"][key], threshold)),
                                               f"{np.mean(tf[1:d + 1]):.3f}", f"{hp[key]['product_to_d_plus_1']:.3f}",
                                               "-" if hp[key]["hold_mean"] is None else f"{hp[key]['hold_mean']:.3f}"])
              + " |")
    print("\n(b) the soft distribution at the query, mass by node category, per depth and iteration k "
          "(k = d + 2 ... n_max: their mean, holding); errors: the samples whose argmax is not the current node\n")
    names = r["categories"]
    print("| d | k | " + " | ".join(names) + " | errors | " + " | ".join(f"{c} (errors)" for c in names) + " |")
    print("|---|---|" + "---|" * (2 * len(names) + 1))
    for d in r["depths"]:
        sd = r["soft_distribution"][str(d)]
        rows = [(str(k), sd["all"][k - 1], sd["errors"][k - 1], sd["error_count"][k - 1]) for k in range(1, d + 2)]
        hold = range(d + 1, r["n_max"])  # 0-based k - 1 for k = d + 2 ... n_max
        if len(hold):
            cnt = sum(sd["error_count"][i] for i in hold)
            e = (np.sum([np.asarray(sd["errors"][i]) * sd["error_count"][i] for i in hold], 0) / cnt if cnt
                 else np.zeros(len(names)))
            rows.append((f"{d + 2}-{r['n_max']}", np.mean([sd["all"][i] for i in hold], 0), e, cnt / len(hold)))
        for k, m, e, c in rows:
            ce = [f"{x:.3f}" for x in e] if c else ["-"] * len(names)
            cs = f"{c:.0f}" if isinstance(c, (int, np.integer)) or float(c).is_integer() else f"{c:.1f}"
            print(f"| {d} | {k} | " + " | ".join(f"{x:.3f}" for x in m) + f" | {cs} | " + " | ".join(ce) + " |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.soft_diag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--depth_max", type=int, default=0)
    p.add_argument("--n_max", type=int, default=0)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None, help="the JSON (default: RUN_DIR/soft_diag.json with one run)")
    p.add_argument("--report", action="store_true", help="print the tables of an existing JSON (--out) only")
    a = p.parse_args(argv)
    out = a.out or (os.path.join(a.run_dirs[0], "soft_diag.json") if len(a.run_dirs) == 1 else None)
    if out is None:
        p.error("--out is needed with more than one run")
    if a.report:
        for r in json.load(open(out))["runs"]:
            print_diag(r)
        return 0
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    res = {"runs": []}
    for d in a.run_dirs:
        res["runs"].append(diagnose(d, device, a.depth_max, a.n_max, a.samples))
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, out)
        print_diag(res["runs"][-1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
