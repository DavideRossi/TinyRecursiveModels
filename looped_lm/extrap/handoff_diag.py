"""No-training check: does a hard-handoff run's step read the handoff, or the injection? (README.md,
"Frozen context and a handoff format", the control.)

    python -m looped_lm.extrap.handoff_diag RUN_DIR [RUN_DIR ...] [--depth_max 12] [--n_max 36]
        [--samples 1000] [--device cuda] [--out PATH] [--report]

For each run trained with frozen context and the hard handoff, on the grid's held-out sets (the
first query), with the true path node handed over at every iteration (teacher forcing, as the
grid's walk_tf): after iteration k >= 2 the handed node is a_{k-2} and its successor a_{k-1} (the
target from k = d + 1 on, held by its self-loop). The decode (the argmax over the vocabulary, as
the grid's) is counted in the first category it matches:

(1) own: the handed node's successor; a_1 (= succ(x)); x; a listed target; anything else.
(2) swapped: the query's injected input e (the prelude's output at its "?") taken from another
    sample of the same depth (the next one in the batch), from iteration 2 on; the context and the
    handoff stay the sample's own. Categories: the handed node's successor (follows the handoff);
    a_1; the other sample's a_1 and x (follows the injection); x; a listed target; anything else.

Writes the JSON (default RUN_DIR/handoff_diag.json for one run, else --out) and prints the tables:
per depth, the rows k = 2 ... d + 1 (the hops), then the mean over k = d + 2 ... n_max (holding).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from .cot import listed_targets
from .data import attention_mask, eval_set
from .frozen import frozen_readout
from .grid import frozen_handoff, grid_defaults, load_run

CATEGORIES = {"own": ("succ_handed", "a1", "x", "listed_target", "other"),
              "swapped": ("succ_handed", "a1", "other_a1", "other_x", "x", "listed_target", "other")}


def categorize(pred: torch.Tensor, cands: list, targets: torch.Tensor) -> torch.Tensor:
    """[B] category index: the first of cands ([B] node ids each) that pred [B] equals; then
    len(cands) if pred is one of the listed targets [B, T]; else len(cands) + 1."""
    cat = torch.full_like(pred, len(cands) + 1)
    cat[(pred[:, None] == targets).any(1)] = len(cands)
    for i in reversed(range(len(cands))):
        cat[pred == cands[i]] = i
    return cat


@torch.no_grad()
def decode_fractions(model, batch: dict, n_max: int, num_targets: int, device, amp: bool, swap: bool,
                     bs: int = 256, isolate: bool = False) -> list:
    """[n_max][categories]: the fraction of first-query decodes in each category after iteration k
    (row k - 1; row 0, iteration 1, is left at zero: nothing is handed over yet)."""
    was = model.training
    model.eval()
    names = CATEGORIES["swapped" if swap else "own"]
    counts = torch.zeros(n_max, len(names), dtype=torch.long, device=device)
    N = len(batch["tokens"])
    for i in range(0, N, bs):
        tok, pos, walk = (batch[k][i:i + bs].to(device) for k in ("tokens", "pos", "walk"))
        b, P = len(tok), walk.shape[-1]
        w0 = walk[:, 0]
        targets = listed_targets(tok, num_targets)
        perm = torch.roll(torch.arange(b, device=device), -1) if swap else None

        def readout(k, h):
            if k < 2:
                return
            pred = model.head(h[:, 0]).argmax(-1)
            cands = [w0[:, min(k - 1, P - 1)], w0[:, 1]]
            if swap:
                cands += [w0[perm, 1], w0[perm, 0]]
            cands.append(w0[:, 0])
            counts[k - 1] += torch.bincount(categorize(pred, cands, targets), minlength=len(names))
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            frozen_readout(model, tok, pos, n_max, readout, attention_mask(tok, isolate), "hard", walk,
                           inject_perm=perm)
    model.train(was)
    return (counts.double() / N).tolist()


def diagnose(run_dir: str, device, depth_max: int = 0, n_max: int = 0, samples: int = 0, bs: int = 256) -> dict:
    model, train, data, ck = load_run(run_dir, "latest", device)
    if frozen_handoff(train) != "hard":
        raise ValueError(f"{run_dir}: handoff_diag reads runs trained with frozen context and the hard handoff")
    d_max, n_def, _ = grid_defaults(train, data)
    depth_max, n_max = depth_max or d_max, n_max or n_def
    samples = samples or train.get("grid_samples", 1000)
    amp, isolate = torch.device(device).type == "cuda", train.get("edge_isolation", False)
    out = {"run": run_dir, "step": ck.get("step"), "teacher_forcing": train.get("teacher_forcing", True),
           "depths": list(range(1, depth_max + 1)), "n_max": n_max, "samples": samples,
           "categories": {k: list(v) for k, v in CATEGORIES.items()}, "own": {}, "swapped": {}}
    for d in out["depths"]:
        s = eval_set(data, d, samples)
        for cond in ("own", "swapped"):
            out[cond][str(d)] = decode_fractions(model, s, n_max, data.num_targets, device, amp, cond == "swapped",
                                                 bs, isolate)
        print(f"{run_dir} d = {d}: successor of the handed node at k = 2 ... d + 1, own "
              f"{np.mean([r[0] for r in out['own'][str(d)][1:d + 1]]):.3f}, swapped "
              f"{np.mean([r[0] for r in out['swapped'][str(d)][1:d + 1]]):.3f}", flush=True)
    return out


def print_diag(r: dict) -> None:
    print(f"\n## {r['run']} (step {r['step']}, teacher forcing {r['teacher_forcing']}, "
          f"{r['samples']} samples per depth; the true node handed over)\n")
    for cond, title in (("own", "(1) the sample's own injection"),
                        ("swapped", "(2) the injection of another sample, the handoff unchanged")):
        names = r["categories"][cond]
        print(f"{title}: fraction of decodes per category (k = d + 2 ... n_max: their mean, holding)\n")
        print("| d | k | " + " | ".join(names) + " |")
        print("|---|---|" + "---|" * len(names))
        for d in r["depths"]:
            t = r[cond][str(d)]
            rows = [(str(k), t[k - 1]) for k in range(2, d + 2)]
            if d + 1 < r["n_max"]:
                rows.append((f"{d + 2}-{r['n_max']}", np.mean(t[d + 1:], 0)))
            for k, m in rows:
                print(f"| {d} | {k} | " + " | ".join(f"{x:.3f}" for x in m) + " |")
        print()


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.handoff_diag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--depth_max", type=int, default=0)
    p.add_argument("--n_max", type=int, default=0)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None, help="the JSON (default: RUN_DIR/handoff_diag.json with one run)")
    p.add_argument("--report", action="store_true", help="print the tables of an existing JSON (--out) only")
    a = p.parse_args(argv)
    out = a.out or (os.path.join(a.run_dirs[0], "handoff_diag.json") if len(a.run_dirs) == 1 else None)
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
