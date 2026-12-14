"""No-training diagnostic: halting by fixed point, and whether the snapped support keeps the path node
(README.md, "Branching 2: plural states", "Halting by fixed point, and the path node kept").

    python -m looped_lm.extrap.halt_diag --h RUN_DIR [RUN_DIR ...] --snap RUN_DIR [RUN_DIR ...] --out PATH
        [--depth_max 0] [--n_max 0] [--samples 0] [--device cuda] [--report]

Both kinds run on the grid's held-out sets (d = 1 ... depth_max, the first query, n = 1 ... n_max;
the grid's defaults: 3 D_train or the edge budget, 4x the largest training count), in one pass to
n_max per depth.

--h: the b = 1 H runs (frozen context, hard handoff), at inference on their own argmax over the node
tokens. --snap: the branching-2 S runs with eval_snap (soft handoff, frontier teacher), read with the
snapped handoff at their own tau (frozen.snap_support).

Decoded node at iteration k: the argmax of head(h_k) over the node tokens (the node H hands over).

Halting by fixed point:
- H: stop at the first k >= 2 whose decoded node equals iteration k - 1's; the answer is that node.
- snap: stop at the first k >= 2 whose snapped support is a single listed target, equal to iteration
  k - 1's support; the answer is that target.
- Not stopped by n_max: the answer is the decoded node at n_max (counted as "never").
Per depth: the accuracy, the fraction stopped and the mean stopping iteration over those; the errors
split into stopped on a wrong fixed point and never stopped (wrong at n_max). Next to it, the decoded
node's accuracy at the fixed count n_fixed (the largest training count) and at n = d + 1 (the oracle
count), and the grid's readout (argmax over the vocabulary) at n = d + 1.

The path node kept (snap only), per iteration k = 1 ... d + 1: the rate at which the path node
a_{k-1} (x at k = 1, t from k = d + 1) is in the snapped support, next to the rate at which the
support equals F_{k-1}. Both pooled over the iterations whose F_{k-1} has two nodes and those with
one. The product of the per-k kept rates over k = 1 ... d + 1, the rate at which it is kept at every
one of those k in the same sample, against the accuracy at n = d + 1.

Writes the JSON (rewritten after each run; "complete": false until the last) and prints the tables;
--report prints them again from the JSON.
"""
import argparse
import json
import os
import sys

import torch

from .cot import listed_targets
from .data import attention_mask, eval_set, isolation, n_range
from .frozen import frozen_readout, node_ids, snap_support
from .grid import frozen_handoff, grid_defaults, load_run


@torch.no_grad()
def halt_set(model, batch: dict, d: int, n_max: int, n_fixed: int, device, amp: bool, num_targets: int,
             isolate, tau: float = None, bs: int = 256) -> dict:
    """One depth's set (module docstring). tau None: the hard handoff on its own argmax (H); else the
    soft handoff snapped at tau, with the path-node and support-match counts."""
    if not 1 <= d < n_max or not 1 <= n_fixed <= n_max:
        raise ValueError(f"d = {d}, n_fixed = {n_fixed}, n_max = {n_max}")
    was = model.training
    model.eval()
    ids = node_ids(model.config.vocab_size, device)
    col = torch.full((model.config.vocab_size,), -1, dtype=torch.long, device=device)
    col[ids] = torch.arange(len(ids), device=device)
    snap = tau is not None
    K = d + 1
    c = {x: 0 for x in ("acc", "stopped", "stop_sum", "wrong_fixed", "never", "never_right",
                        "acc_fixed", "acc_oracle", "grid_oracle", "kept_all")}
    kept, eq, n_open, kept_open, eq_open = (torch.zeros(K, dtype=torch.float64, device=device) for _ in range(5))
    S = len(batch["tokens"])
    for i in range(0, S, bs):
        tok, pos, tgt, walk = (batch[x][i:i + bs].to(device) for x in ("tokens", "pos", "target", "walk"))
        b, t0, walk0 = len(tok), tgt[:, 0], walk[:, 0]
        front = batch["frontier"][i:i + bs, 0].to(device) if snap else None  # [b, P, F]
        targets = listed_targets(tok, num_targets)
        st = {"prev": None, "stop": torch.zeros(b, dtype=torch.long, device=device),
              "ans": torch.full((b,), -1, dtype=torch.long, device=device),
              "kept_all": torch.ones(b, dtype=torch.bool, device=device)}

        def readout(k, h):
            logits = model.head(h[:, 0]).float()  # [b, V]
            node = ids[logits[:, ids].argmax(-1)]  # [b]
            if k == K:
                c["acc_oracle"] += int((node == t0).sum())
                c["grid_oracle"] += int((logits.argmax(-1) == t0).sum())
            if k == n_fixed:
                c["acc_fixed"] += int((node == t0).sum())
            free = st["stop"] == 0
            if snap:
                sup = snap_support(model, h[:, :1], tau)[:, 0]  # [b, nodes]
                single = sup.sum(-1) == 1
                one = ids[sup.int().argmax(-1)]  # the node of a single-node support
                cur = torch.where(single & (one[:, None] == targets).any(-1), one, torch.full_like(one, -1))
                if k <= K:
                    a = walk0[:, min(k - 1, walk0.shape[1] - 1)]
                    has = sup.gather(1, col[a][:, None])[:, 0]
                    fk = front[:, min(k - 1, front.shape[1] - 1)]  # [b, F]
                    truth = torch.zeros(b, len(ids) + 1, dtype=torch.bool, device=device)
                    truth.scatter_(1, torch.where(fk >= 0, col[fk.clamp(min=0)], torch.full_like(fk, len(ids))), True)
                    same = (sup == truth[:, :len(ids)]).all(-1)
                    opn = (fk[:, 1:] >= 0).any(-1) if fk.shape[-1] > 1 else torch.zeros_like(same)
                    kept[k - 1] += has.sum()
                    eq[k - 1] += same.sum()
                    n_open[k - 1] += opn.sum()
                    kept_open[k - 1] += (has & opn).sum()
                    eq_open[k - 1] += (same & opn).sum()
                    st["kept_all"] &= has
            else:
                cur = node
            if st["prev"] is not None:
                hit = free & (cur >= 0) & (cur == st["prev"])
                st["stop"][hit] = k
                st["ans"][hit] = cur[hit]
            st["prev"] = cur
            if k == n_max:
                rest = st["stop"] == 0
                st["ans"][rest] = node[rest]
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            frozen_readout(model, tok, pos, n_max, readout, attention_mask(tok, isolate),
                           "soft" if snap else "hard", None, snap=tau)
        right, stopped = st["ans"] == t0, st["stop"] > 0
        c["acc"] += int(right.sum())
        c["stopped"] += int(stopped.sum())
        c["stop_sum"] += int(st["stop"][stopped].sum())
        c["wrong_fixed"] += int((stopped & ~right).sum())
        c["never"] += int((~stopped).sum())
        c["never_right"] += int((~stopped & right).sum())
        c["kept_all"] += int(st["kept_all"].sum())
    model.train(was)
    out = {"samples": S, "n_fixed": n_fixed, "acc": c["acc"] / S, "stopped": c["stopped"] / S,
           "mean_stop": c["stop_sum"] / c["stopped"] if c["stopped"] else None,
           "wrong_fixed_point": c["wrong_fixed"] / S, "never": c["never"] / S,
           "never_wrong": (c["never"] - c["never_right"]) / S, "never_right": c["never_right"] / S,
           "acc_fixed": c["acc_fixed"] / S, "acc_oracle": c["acc_oracle"] / S, "grid_oracle": c["grid_oracle"] / S}
    if snap:
        n_cl = S - n_open
        prod = float(torch.prod(kept / S))
        out.update(path_kept=(kept / S).tolist(), support_eq=(eq / S).tolist(), open=n_open.long().tolist(),
                   path_kept_open=float(kept_open.sum() / n_open.sum()) if n_open.sum() else None,
                   path_kept_closed=float((kept - kept_open).sum() / n_cl.sum()),
                   support_eq_open=float(eq_open.sum() / n_open.sum()) if n_open.sum() else None,
                   support_eq_closed=float((eq - eq_open).sum() / n_cl.sum()),
                   path_kept_product=prod, path_kept_all=c["kept_all"] / S)
    return out


def diagnose(run_dir: str, kind: str, device, depth_max: int = 0, n_max: int = 0, samples: int = 0) -> dict:
    model, train, data, ck = load_run(run_dir, "latest", device)
    h = frozen_handoff(train)
    if kind == "h" and (h != "hard" or train.get("branching", 1) != 1):
        raise ValueError(f"{run_dir}: --h reads the b = 1 H runs (frozen context, hard handoff)")
    if kind == "snap" and (h != "soft" or train.get("walk_target") != "frontier" or not train.get("eval_snap")):
        raise ValueError(f"{run_dir}: --snap reads S runs with eval_snap (soft handoff, frontier teacher)")
    d_max, n_def, d_train = grid_defaults(train, data)
    depth_max, n_max = depth_max or d_max, n_max or n_def
    samples = samples or train.get("grid_samples", 1000)
    n_fixed = n_range(d_train, train["n_ratio"], train.get("n_offset", 0))[1]
    tau = train["eval_snap"] if kind == "snap" else None
    amp, iso = torch.device(device).type == "cuda", isolation(train)
    out = {"run": run_dir, "kind": kind, "step": ck.get("step"), "tau": tau, "n_max": n_max, "n_fixed": n_fixed,
           "d_train": d_train, "samples": samples, "per_depth": {}}
    for d in range(1, depth_max + 1):
        r = halt_set(model, eval_set(data, d, samples), d, n_max, n_fixed, device, amp, data.num_targets, iso, tau)
        out["per_depth"][str(d)] = r
        print(f"{run_dir} d = {d}: halting {r['acc']:.3f}, oracle {r['acc_oracle']:.3f}, "
              f"fixed n = {n_fixed} {r['acc_fixed']:.3f}", flush=True)
    return out


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def print_run(r: dict) -> None:
    what = "H, b = 1, its own argmax" if r["kind"] == "h" else f"S, b = 2, snapped handoff (tau = {r['tau']:g})"
    print(f"\n## {r['run']} ({what}; step {r['step']}, {r['samples']} samples per depth, n to {r['n_max']})\n")
    print(f"halting by fixed point (the errors: stopped on a wrong fixed point, never stopped and wrong at "
          f"n = {r['n_max']}; fixed: the decoded node at n = {r['n_fixed']}, the largest training count)\n")
    print("| d | halting: acc | stopped | mean stop k | wrong fixed point | never, wrong | never, right "
          f"| fixed n = {r['n_fixed']} | oracle n = d + 1 | grid's readout, n = d + 1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for d, x in r["per_depth"].items():
        print(f"| {d} | " + " | ".join([_f(x["acc"]), _f(x["stopped"]), _f(x["mean_stop"], 2),
                                         _f(x["wrong_fixed_point"]), _f(x["never_wrong"]), _f(x["never_right"]),
                                         _f(x["acc_fixed"]), _f(x["acc_oracle"]), _f(x["grid_oracle"])]) + " |")
    if r["kind"] != "snap":
        return
    K = max(len(x["path_kept"]) for x in r["per_depth"].values())
    print("\nthe path node a_(k-1) in the snapped support (kept), and the support equal to F_(k-1) (eq), "
          "per k = 1 ... d + 1; pooled over the k whose F_(k-1) has two nodes and those with one\n")
    print("| d | " + " | ".join(f"k = {k}: kept / eq" for k in range(1, K + 1))
          + " | two nodes: kept / eq | one node: kept / eq |")
    print("|---|" + "---|" * K + "---|---|")
    for d, x in r["per_depth"].items():
        cells = [f"{a:.3f} / {e:.3f}" for a, e in zip(x["path_kept"], x["support_eq"])] + [""] * (K - len(x["path_kept"]))
        cells += [f"{_f(x['path_kept_open'])} / {_f(x['support_eq_open'])}",
                  f"{_f(x['path_kept_closed'])} / {_f(x['support_eq_closed'])}"]
        print(f"| {d} | " + " | ".join(cells) + " |")
    print("\n| d | product of kept, k = 1 ... d + 1 | kept at every k (same sample) | acc at n = d + 1 (decoded node) |")
    print("|---|---|---|---|")
    for d, x in r["per_depth"].items():
        print(f"| {d} | {_f(x['path_kept_product'])} | {_f(x['path_kept_all'])} | {_f(x['acc_oracle'])} |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.halt_diag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h", nargs="*", default=[], help="b = 1 H runs (frozen context, hard handoff)")
    p.add_argument("--snap", nargs="*", default=[], help="branching-2 S runs with eval_snap")
    p.add_argument("--out", required=True)
    p.add_argument("--depth_max", type=int, default=0)
    p.add_argument("--n_max", type=int, default=0)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", action="store_true", help="print the tables of an existing JSON (--out) only")
    a = p.parse_args(argv)
    if a.report:
        for r in json.load(open(a.out))["runs"]:
            print_run(r)
        return 0
    for rd in a.h + a.snap:
        if not os.path.exists(os.path.join(rd, "ckpt_latest.pt")):
            p.error(f"{rd}: no ckpt_latest.pt")
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    res = {"complete": False, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
           "runs": []}

    def save():
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, a.out)
    for kind, rds in (("h", a.h), ("snap", a.snap)):
        for rd in rds:
            res["runs"].append(diagnose(rd, kind, device, a.depth_max, a.n_max, a.samples))
            save()
            print_run(res["runs"][-1])
    res["complete"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
