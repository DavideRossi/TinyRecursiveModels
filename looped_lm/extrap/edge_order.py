"""Edge-order diagnostic of a trained run (README.md, "Pilot 2"): no training.

    python -m looped_lm.extrap.edge_order RUN_DIR [RUN_DIR ...] [--ckpt latest] [--depth 0]
        [--samples 4000] [--device cuda]          writes RUN_DIR/edge_order.json

At depth d (default: the maximum depth of the run's last stage), the first query's chain is the
d edges e_1 = (x, v_1), e_2 = (v_1, v_2), ..., e_d = (v_{d-1}, v_d) from its source x to its
target v_d. Pair k (1 ... d - 1) is "in order" when e_k is listed before e_{k+1}: then e_{k+1}'s
position can see e_k, and could join the two hops before the query is read. For each sample the
pattern is the string of pairs, "+" in order and "-" not (pair 1 first). Reported: first-query
accuracy at n = d and n = d + 1, split by each pair, by the number of in-order pairs and by the
whole pattern; and the samples unsolved at every n = 1 ... n_max (default 2 D_s, the stage's
largest training count), with the same splits. Held-out samples: the check's set (split eval,
EVAL_SEED, stream d), indices 0 ... samples - 1.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

from ..dataset_generation.generate import make_sample
from ..dataset_generation.vocab import ARROW, BOS, TARGETS
from .data import EVAL_SEED, attention_mask, encode, n_range
from .grid import load_run, refuse_frozen


def edge_positions(tokens) -> dict:
    """{(u, v): listing index} of a sample's edges (BOS, then "u > v" triples up to the target list)."""
    toks = [int(t) for t in tokens]
    assert toks[0] == BOS
    pos, i = {}, 1
    while toks[i] != TARGETS:
        u, a, v = toks[i:i + 3]
        assert a == ARROW, f"not an edge at {i}"
        pos[(u, v)] = len(pos)
        i += 3
    return pos


def chain_pattern(sample) -> str:
    """"+" / "-" per adjacent pair of the first query's chain: e_k listed before e_{k+1} or not."""
    q = sample.queries[0]
    nodes = [q["source"]] + list(q["path"])
    pos = edge_positions(sample.tokens)
    p = [pos[(nodes[k], nodes[k + 1])] for k in range(len(nodes) - 1)]
    return "".join("+" if p[k] < p[k + 1] else "-" for k in range(len(p) - 1))


@torch.no_grad()
def correct_by_n(model, batch: dict, n_max: int, device, amp: bool, bs: int = 256,
                 isolate: bool = False) -> np.ndarray:
    """[N, n_max] bool: first query answered correctly after n = 1 ... n_max iterations (isolate:
    with the edge-isolation mask, as the run was trained)."""
    model.eval()
    N = len(batch["tokens"])
    out = np.zeros((N, n_max), dtype=bool)
    for i in range(0, N, bs):
        tok, pos, tgt = (batch[k][i:i + bs].to(device) for k in ("tokens", "pos", "target"))
        rows = torch.arange(len(tok), device=device)

        def readout(k, h):
            out[i:i + len(tok), k - 1] = (model.head(h[rows, pos[:, 0]]).argmax(-1) == tgt[:, 0]).cpu().numpy()
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            model.readout_states(tok, n_max, readout, attention_mask(tok, isolate))
    return out


def split_table(patterns, ok: np.ndarray, d: int) -> dict:
    """Accuracy (and count) by pair, by number of in-order pairs, and by pattern; ok [N, columns]."""
    pats = np.asarray(patterns)
    out = {"all": {"n": len(pats), "acc": ok.mean(0).tolist()}, "pair": {}, "count": {}, "pattern": {}}
    for k in range(d - 1):
        for s in "+-":
            m = np.asarray([p[k] == s for p in pats], dtype=bool)
            out["pair"][f"{k + 1}{s}"] = {"n": int(m.sum()), "acc": ok[m].mean(0).tolist() if m.any() else None}
    counts = np.asarray([p.count("+") for p in pats])
    for c in range(d):
        m = counts == c
        out["count"][str(c)] = {"n": int(m.sum()), "acc": ok[m].mean(0).tolist() if m.any() else None}
    for p in sorted(set(patterns), reverse=True):
        m = pats == p
        out["pattern"][p] = {"n": int(m.sum()), "acc": ok[m].mean(0).tolist()}
    return out


def analyze(run_dir: str, ckpt: str, depth: int, samples: int, n_max: int, device) -> dict:
    model, train, data, ck = load_run(run_dir, ckpt, device)
    refuse_frozen(train, "edge_order.py")
    state = ck.get("state") or {}
    d = depth or (state["log"][-1]["max_depth"] if state.get("log") else
                  max(int(x) for x in train["stages"].split(",")))
    stage_hi = n_range(d, train.get("n_ratio", 2.0), train.get("n_offset", 0))[1]
    n_max = n_max or max(stage_hi, d + 1)
    task = data.task(d)
    ss = [make_sample(task, EVAL_SEED, i, "eval", stream=d) for i in range(samples)]
    patterns = [chain_pattern(s) for s in ss]
    ok = correct_by_n(model, encode(ss), n_max, device, device.type == "cuda",
                      isolate=train.get("edge_isolation", False))
    cols = ok[:, [d - 1, d]]  # n = d, n = d + 1
    unsolved = ~ok.any(1)
    res = {"run": run_dir, "ckpt": ckpt, "step": ck.get("step"), "depth": d, "samples": samples, "n_max": n_max,
           "columns": [f"n={d}", f"n={d + 1}"], "split": split_table(patterns, cols, d),
           "acc_by_n": ok.mean(0).tolist(),
           "unsolved": {"n": int(unsolved.sum()),
                        "pattern_counts": dict(Counter(np.asarray(patterns)[unsolved].tolist())),
                        "pattern_counts_all": dict(Counter(patterns))}}
    with open(os.path.join(run_dir, "edge_order.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def _cell(e, j):
    return "-" if e["acc"] is None else f"{100 * e['acc'][j]:.0f}"


def print_result(r: dict) -> None:
    d, s = r["depth"], r["split"]
    print(f"\n## {r['run']} (ckpt {r['ckpt']}, step {r['step']}), depth {d}, {r['samples']} samples\n")
    print("first-query accuracy x 100 by n = 1 ... {}: ".format(r["n_max"])
          + " ".join(f"{100 * a:.0f}" for a in r["acc_by_n"]))
    print(f"\n| split | samples | n = {d} | n = {d + 1} |\n|---|---|---|---|")
    print(f"| all | {s['all']['n']} | {_cell(s['all'], 0)} | {_cell(s['all'], 1)} |")
    for key, e in s["pair"].items():
        print(f"| pair {key[:-1]} {'in order' if key[-1] == '+' else 'reversed'} | {e['n']} | {_cell(e, 0)} | {_cell(e, 1)} |")
    for key, e in s["count"].items():
        print(f"| {key} of {d - 1} pairs in order | {e['n']} | {_cell(e, 0)} | {_cell(e, 1)} |")
    for key, e in s["pattern"].items():
        print(f"| pattern {key} | {e['n']} | {_cell(e, 0)} | {_cell(e, 1)} |")
    u = r["unsolved"]
    print(f"\nunsolved at every n = 1 ... {r['n_max']}: {u['n']} of {r['samples']}")
    if u["n"]:
        print(f"\n| pattern | unsolved | all | share unsolved |\n|---|---|---|---|")
        for p in sorted(u["pattern_counts_all"], reverse=True):
            a, k = u["pattern_counts_all"][p], u["pattern_counts"].get(p, 0)
            print(f"| {p} | {k} | {a} | {100 * k / a:.0f}% |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.edge_order", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--ckpt", default="latest")
    p.add_argument("--depth", type=int, default=0, help="0: the maximum depth of the run's last stage")
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--n_max", type=int, default=0, help="0: the stage's largest training count (at least d + 1)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    for run in a.run_dirs:
        print_result(analyze(run, a.ckpt, a.depth, a.samples, a.n_max, device))


if __name__ == "__main__":
    sys.exit(main())
