"""Window or pointers? Accuracy of a mixed-k checkpoint per k and per landing distance (README.md,
Step 3), on the run's own distribution and on a long-hop OOD one. CPU, no training.

    python -m looped_lm.phop.probe CKPT [CKPT ...] [--samples 8192] [--bin 10] [--freqs 0.45 0.45 0.05 0.05]
    python -m looped_lm.phop.probe --report RUN_DIR [--models L2 L3 ...] [--min_n 100] [--threshold 0.9]
    python -m looped_lm.phop.probe --rows RUN_DIR [--min_n 50] [--threshold 0.9]
    python -m looped_lm.phop.probe --loops n n+1 n+2 2n CKPT [CKPT ...] [--bin 30]
    python -m looped_lm.phop.probe --loops_report RUN_DIR

The landing distance of a target at symbol position i is i - find^k(i): how far back its k-th hop
lands. A model that reads a bounded window of recent symbols loses accuracy beyond the window,
whatever its depth; a model that follows pointers does not. Two sets per checkpoint, the same N and
k range as its training: "in" (the run's held-out set) and "skewed" (no repeated neighbours,
symbols drawn with weights --freqs, so chains through the rare symbols jump far back). Per set:
accuracy per k, per (k, distance bin) and per distance bin pooled over k >= 1, with counts, and the
distribution of distances. Writes probe_<checkpoint>.json next to the checkpoint. The skewed set
needs one weight per symbol: it is skipped (null) when the alphabet is not len(--freqs).

--report: from the probe_ckpt_latest.json files under RUN_DIR (runs MODEL_s<seed>), per model, the
mean over seeds of the accuracy per (k, distance bin) at fixed k, and the reach: the last bin of
the pooled profile (k >= 1) at >= threshold in every seed, every earlier bin too. Cells with fewer
than min_n targets (in any seed) are not read.

--rows: per run under RUN_DIR, the rows to read (README Step 3b, decision rule): k = its largest
k solved (and the bound 2^(d-1) - 1 when it solves beyond it), the first unsolved k, its top
solved k when it has a hole, and bound + 1 = 2^(d-1);
cells accuracy (n) per distance bin, † below min_n (default 50, not read). Per row, over the
bulk (the bins of the 10th, 50th and 90th percentiles of that k's landing distances): drop =
accuracy at the 10th's bin - at the 90th's, the reach at >= threshold, and the shape: flat (drop
<= 0.05), falling, or chance (no bulk cell >= 0.2). Verdict per run, from its largest k
solved within the bound: flat -> pointer composition (k = 1: no window, but a single lookup),
falling -> falling (a window only if the run has stopped improving: a k still being learned
falls too, README Step 3d); a k solved beyond the bound is read separately.

--loops: a looped checkpoint run with other iteration counts than it was trained with (the same
weights; counts relative to the trained n: n, n+1, 2n, ...), on the in-distribution set: per
count the accuracy per k and per (k, distance bin); writes probe_<checkpoint>_loops.json.
--loops_report: per run, the k solved at each count, the accuracy per k, and the ks lost and
gained against n.
"""
import argparse
import dataclasses
import json
import os
import re
import sys

import numpy as np
import torch

from ..model import LoopedLM, ModelConfig
from .data import batch, find_mixed
from .grid import bound, effective_depth
from .train_phop import EVAL_SEED, PhopTrainConfig, k_ranges, largest_k_solved, solved_ks

FLAT_DROP = 0.05  # --rows: a profile is flat when its accuracy falls by at most this over the bulk
CHANCE_MAX = 0.2  # --rows: a profile is at chance when no bulk cell reaches this
FALLING = "falling (a window only if the run has stopped improving)"

SKEWED_SEED = 54321  # the OOD set: split "eval", this seed


def load(path: str, n_loops: int = None):
    """(model, train config, step); n_loops: run the core that many times instead of the trained
    count (the same weights: the core is shared across iterations)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mc = ModelConfig.from_dict(ck["model_config"])
    if n_loops is not None:
        mc = dataclasses.replace(mc, n_loops=n_loops)
    model = LoopedLM(mc)
    model.load_state_dict(ck["model"])
    names = {f.name for f in dataclasses.fields(PhopTrainConfig)}
    cfg = PhopTrainConfig(**{k: v for k, v in ck["train_config"].items() if k in names})
    if cfg.k_max < 0:
        raise ValueError(f"{path}: not a mixed-k run (k_max < 0)")
    return model.eval(), cfg, int(ck["step"])


@torch.no_grad()
def probe_set(model, data, seed: int, samples: int, width: int, bs: int = 256, xy=None) -> dict:
    """Accuracy per k, per (k, distance bin) and per distance bin (k >= 1), with counts. xy: the
    batch (data, "eval", seed, samples) when already made."""
    x, y = xy if xy is not None else batch(data, "eval", seed, range(samples))
    ks = x[:, 0] - data.alphabet
    ptr, _ = find_mixed(x[:, 1:], ks)
    dist = np.arange(data.length)[None, :] - ptr  # symbol coordinates; valid where ptr >= 0
    preds = []
    for i in range(0, samples, bs):
        logits = model.head(model(torch.from_numpy(x[i:i + bs])))[..., :data.alphabet]
        preds.append(logits.argmax(-1).numpy())
    pred = np.concatenate(preds)[:, 1:]
    tgt = y[:, 1:]
    m = tgt >= 0
    ok = (pred == tgt) & m
    nb = data.length // width + 1
    kk = np.broadcast_to(ks[:, None], m.shape)
    bins = np.where(m, dist // width, 0)
    n_kb = np.zeros((data.k_max + 1, nb), dtype=np.int64)
    c_kb = np.zeros_like(n_kb)
    np.add.at(n_kb, (kk[m], bins[m]), 1)
    np.add.at(c_kb, (kk[m], bins[m]), ok[m].astype(np.int64))
    acc = lambda c, n: [float(a / b) if b else None for a, b in zip(c, n)]  # noqa: E731
    n_b, c_b = n_kb[1:].sum(0), c_kb[1:].sum(0)
    return {"samples": samples, "bin_width": width,
            "bins": [f"{b * width}-{b * width + width - 1}" for b in range(nb)],
            "acc_per_k": acc(c_kb.sum(1), n_kb.sum(1)), "n_per_k": n_kb.sum(1).tolist(),
            "acc_per_bin": acc(c_b, n_b), "n_per_bin": n_b.tolist(),
            "acc_per_k_bin": [acc(c, n) for c, n in zip(c_kb, n_kb)], "n_per_k_bin": n_kb.tolist(),
            "defined": float(m.mean())}


def table(name: str, r: dict) -> str:
    lines = [f"  {name}: accuracy per k (k = 0 ...): " + " ".join(f"{a:.3f}" if a is not None else "  -  "
                                                                for a in r["acc_per_k"]),
             f"  {name}: per landing distance (k >= 1): " + ", ".join(
                 f"{b} {a:.3f} (n {n})" for b, a, n in zip(r["bins"], r["acc_per_bin"], r["n_per_bin"]) if n)]
    return "\n".join(lines)


def reach(accs: list, ns: list, threshold: float, min_n: int):
    """The last bin index with every bin up to it at >= threshold (and >= min_n targets); None if the
    first fails."""
    out = None
    for i, (a, n) in enumerate(zip(accs, ns)):
        if n < min_n or a is None or a < threshold:
            break
        out = i
    return out


def summary(run_dir: str, models=None, min_n: int = 100, threshold: float = 0.9, name: str = "in") -> dict:
    """Per model (runs MODEL_s<seed> with probe_ckpt_latest.json): seeds, bins, the reach per seed
    and over all seeds (bin labels), and per k the readable cells (bin, mean accuracy over seeds,
    smallest count)."""
    found = {}
    for d in sorted(os.listdir(run_dir)):
        m = re.fullmatch(r"(.+)_s(\d+)", d)
        path = os.path.join(run_dir, d, "probe_ckpt_latest.json")
        if m and os.path.exists(path) and (not models or m.group(1) in models):
            with open(path) as f:
                found.setdefault(m.group(1), []).append(json.load(f)[name])
    out = {}
    for model in (models or sorted(found)):
        P = found.get(model)
        if not P:
            continue
        bins = P[0]["bins"]
        per_seed = [reach(p["acc_per_bin"], p["n_per_bin"], threshold, min_n) for p in P]
        both = None if None in per_seed else min(per_seed)
        cells = {}
        for k in range(1, len(P[0]["acc_per_k"])):
            row = []
            for b in range(len(bins)):
                n = min(p["n_per_k_bin"][k][b] for p in P)
                if n >= min_n:
                    row.append((bins[b], float(np.mean([p["acc_per_k_bin"][k][b] for p in P])), n))
            cells[k] = row
        out[model] = {"seeds": len(P), "bins": bins, "reach_per_seed": [bins[r] if r is not None else None
                                                                       for r in per_seed],
                      "reach": bins[both] if both is not None else None, "cells": cells}
    return out


def print_summary(s: dict, threshold: float, min_n: int) -> None:
    print(f"Reach: the last distance bin with the pooled accuracy (k >= 1) >= {threshold} in every seed, every "
          f"earlier bin too; cells per k: mean over seeds, n = the smallest count over seeds (>= {min_n})")
    for model, r in s.items():
        print(f"{model} ({r['seeds']} seeds): reach {r['reach']} (per seed {r['reach_per_seed']})")
        for k, row in r["cells"].items():
            print(f"  k {k:2d}: " + "  ".join(f"{b} {a:.3f} (n {n})" for b, a, n in row))


def profile(accs: list, ns: list, min_n: int = 50, threshold: float = 0.9) -> dict:
    """One k's accuracy over distance bins: the bulk (the bins holding the 10th, 50th and 90th
    percentiles of its landing distances) and the accuracy there, drop = accuracy at the 10th
    percentile's bin - at the 90th's (None if either has < min_n targets), reach (the last bin of
    the run of bins at >= threshold starting at the first readable one; None if that one fails),
    and the shape: "chance" (no bulk cell at >= CHANCE_MAX), "flat" (drop <= FLAT_DROP),
    "falling", or None (the bulk is not readable)."""
    n = np.asarray(ns, dtype=float)
    if n.sum() == 0:
        return {"bulk": None, "acc_bulk": None, "drop": None, "reach": None, "shape": None}
    cum = np.cumsum(n) / n.sum()
    bulk = [int(np.searchsorted(cum, q)) for q in (0.1, 0.5, 0.9)]
    read = [i for i in range(len(n)) if n[i] >= min_n and accs[i] is not None]
    acc_bulk = [accs[i] if i in read else None for i in bulk]
    drop = acc_bulk[0] - acc_bulk[2] if None not in (acc_bulk[0], acc_bulk[2]) else None
    reach = None
    for i in range(read[0], len(n)) if read else []:
        if i not in read or accs[i] < threshold:
            break
        reach = i
    shape = (None if drop is None else "chance" if max(a for a in acc_bulk if a is not None) < CHANCE_MAX
             else "flat" if drop <= FLAT_DROP else "falling")
    return {"bulk": bulk, "acc_bulk": acc_bulk, "drop": drop, "reach": reach, "shape": shape}


def run_rows(probe: dict, depth: int, threshold: float = 0.9) -> dict:
    """The rows to read for one run: k -> labels: its largest k solved (and the largest within the
    bound 2^(d-1) - 1, when it solves beyond it), the first unsolved k, the top solved k when there
    is a hole, and bound + 1 = 2^(d-1) (when <= k_max)."""
    accs = probe["acc_per_k"]
    L, S = largest_k_solved(accs, threshold), solved_ks(accs, threshold)
    rows = {}
    add = lambda k, label: rows.setdefault(k, []).append(label)  # noqa: E731
    if L > bound(depth):
        add(bound(depth), "largest solved within the bound")
    add(L, "largest solved")
    if L + 1 < len(accs):
        add(L + 1, "first unsolved")
    if S and S[-1] > L:
        add(S[-1], "top solved")
    if 2 ** (depth - 1) < len(accs):
        add(2 ** (depth - 1), "bound + 1")
    return dict(sorted(rows.items()))


def rows_report(run_dir: str, min_n: int = 50, threshold: float = 0.9, name: str = "in") -> dict:
    """Per run (MODEL_s<seed> with probe_ckpt_latest.json): its rows (run_rows), each with the cells
    per distance bin (bin, accuracy, n) and its profile; the run's verdict by the rule: its largest
    k solved within the bound: flat -> "pointer composition" (k = 1: no window, one lookup),
    falling -> FALLING (k = 0: no profile, every target
    at distance 0)."""
    out = {}
    for d in sorted(os.listdir(run_dir)):
        m = re.fullmatch(r"(.+)_s(\d+)", d)
        path = os.path.join(run_dir, d, "probe_ckpt_latest.json")
        if not (m and os.path.exists(path)):
            continue
        with open(path) as f:
            pr = json.load(f)
        p = pr[name]
        rows = []
        for k, labels in run_rows(p, effective_depth(m.group(1)), threshold).items():
            cells = list(zip(p["bins"], p["acc_per_k_bin"][k], p["n_per_k_bin"][k]))
            prof = profile(p["acc_per_k_bin"][k], p["n_per_k_bin"][k], min_n, threshold) if k else None
            rows.append({"k": k, "labels": labels, "acc": p["acc_per_k"][k], "cells": cells, "profile": prof})
        depth = effective_depth(m.group(1))
        L = largest_k_solved(p["acc_per_k"], threshold)
        by_k = {r["k"]: r for r in rows}
        word = lambda r: ("no profile (k = 0)" if r["k"] == 0 else  # noqa: E731
                          {"flat": "pointer composition" if r["k"] > 1 else "flat: no window (k = 1, one lookup)",
                           "falling": FALLING}.get(r["profile"]["shape"], f"unread ({r['profile']['shape']})"))
        top = by_k[min(L, bound(depth))]
        verdict = word(top)
        if L > bound(depth):
            verdict += f" (at k = {top['k']}); beyond the bound, k = {L}: {word(by_k[L])}"
        out[d] = {"step": pr["step"], "depth": depth, "rows": rows, "verdict": verdict}
    return out


def print_rows(r: dict, min_n: int) -> None:
    print(f"Per run: rows k = largest solved, first unsolved, top solved (holes), bound + 1; cells accuracy (n), "
          f"† n < {min_n} (not read); bulk = the bins of the 10th / 50th / 90th percentile of the k's landing "
          f"distances; flat: drop over the bulk <= {FLAT_DROP}; chance: no bulk cell >= {CHANCE_MAX}; "
          f"verdict from the largest solved k within the bound: flat -> pointer composition (k = 1: one lookup), "
          f"falling -> a window only if the run has stopped improving")
    for run, v in r.items():
        last = max((i for row in v["rows"] for i, (_, _, n) in enumerate(row["cells"]) if n), default=0)
        bins = [b for b, _, _ in v["rows"][0]["cells"]][:last + 1]
        print(f"\n{run} (step {v['step']}, depth {v['depth']}): {v['verdict']}")
        print("| k | rows | acc | " + " | ".join(bins) + " | bulk p10/p50/p90 | drop | reach ≥ 0.9 | shape |")
        print("|---" * (len(bins) + 7) + "|")
        for row in v["rows"]:
            cells = [("" if not n else f"{a:.2f} ({n}){'†' if n < min_n else ''}") for _, a, n in row["cells"][:last + 1]]
            pf = row["profile"]
            f2 = lambda x: f"{x:.2f}" if x is not None else "–"  # noqa: E731
            extra = (["–", "–", "–", "distance 0"] if pf is None else
                     [" / ".join(f2(a) for a in pf["acc_bulk"]) if pf["bulk"] else "–", f2(pf["drop"]),
                      bins[pf["reach"]].split("-")[1] if pf["reach"] is not None and pf["reach"] < len(bins) else "–",
                      pf["shape"] or "unread"])
            print(f"| {row['k']} | {', '.join(row['labels'])} | {row['acc']:.2f} | " + " | ".join(cells + extra) + " |")


def loops_value(spec: str, n: int) -> int:
    """An iteration count relative to the trained n: "n", "n+2", "2n", "2n-1", or a number."""
    m = re.fullmatch(r"(\d*)n([+-]\d+)?", spec.replace(" ", ""))
    if m:
        return (int(m.group(1)) if m.group(1) else 1) * n + (int(m.group(2)) if m.group(2) else 0)
    return int(spec)


def probe_loops(path: str, specs: list, samples: int, width: int) -> dict:
    """The in-distribution set at each iteration count (specs, relative to the trained n, in
    order, repeats dropped); written to probe_<checkpoint>_loops.json."""
    trained, cfg, step = load(path)
    n = trained.config.n_loops
    if n == 1:
        print(f"{path}: not looped (n_loops 1), skipped", flush=True)
        return None
    data = dataclasses.replace(cfg.data(), target="all")
    xy = batch(data, "eval", EVAL_SEED, range(samples))
    counts = list(dict.fromkeys(loops_value(s, n) for s in specs))
    out = {"checkpoint": path, "step": step, "n_loops": n, "by_loops": {}}
    print(f"{path} (step {step}, trained with n = {n} iterations)")
    for N in counts:
        model, _, _ = load(path, N)
        r = probe_set(model, data, EVAL_SEED, samples, width, xy=xy)
        out["by_loops"][str(N)] = r
        print(f"  {N:2d} iterations: solved {k_ranges(solved_ks(r['acc_per_k'], 0.9)):10s} accuracy per k: "
              + " ".join(f"{a:.3f}" for a in r["acc_per_k"]), flush=True)
    dest = os.path.join(os.path.dirname(path), "probe_" + os.path.splitext(os.path.basename(path))[0] + "_loops.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {dest}", flush=True)
    return out


def loops_report(run_dir: str, threshold: float = 0.9) -> dict:
    """Per run with probe_ckpt_latest_loops.json: per iteration count the k solved and the accuracy
    per k, and against the trained n the ks lost (solved at n, not at N) and gained."""
    out = {}
    for d in sorted(os.listdir(run_dir)):
        path = os.path.join(run_dir, d, "probe_ckpt_latest_loops.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            p = json.load(f)
        base = set(solved_ks(p["by_loops"][str(p["n_loops"])]["acc_per_k"], threshold)) \
            if str(p["n_loops"]) in p["by_loops"] else None
        rows = {}
        for N, r in sorted(p["by_loops"].items(), key=lambda kv: int(kv[0])):
            S = solved_ks(r["acc_per_k"], threshold)
            rows[int(N)] = {"solved": S, "acc_per_k": r["acc_per_k"],
                            "lost": sorted(base - set(S)) if base is not None else None,
                            "gained": sorted(set(S) - base) if base is not None else None}
        out[d] = {"step": p["step"], "n_loops": p["n_loops"], "by_loops": rows}
    return out


def print_loops(r: dict) -> None:
    print("Per run: the k solved (accuracy >= 0.9) and the accuracy per k at each iteration count; lost / "
          "gained: against the trained n")
    for run, v in r.items():
        print(f"\n{run} (step {v['step']}, trained n = {v['n_loops']})")
        for N, x in v["by_loops"].items():
            tag = "n" if N == v["n_loops"] else f"n{N - v['n_loops']:+d}"
            ch = ("" if x["lost"] is None or N == v["n_loops"] else
                  f"  lost {k_ranges(x['lost'])}, gained {k_ranges(x['gained'])}")
            print(f"  {N:2d} ({tag:4s}) solved {k_ranges(x['solved']):10s}{ch}")
            print("       " + " ".join(f"{a:.2f}" for a in x["acc_per_k"]))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.phop.probe", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--samples", type=int, default=8192)
    p.add_argument("--bin", type=int, default=10)
    p.add_argument("--freqs", type=float, nargs="+", default=[0.45, 0.45, 0.05, 0.05])
    p.add_argument("--report", default=None, metavar="RUN_DIR", help="summarize the probes under RUN_DIR")
    p.add_argument("--rows", default=None, metavar="RUN_DIR",
                   help="per run, the rows to read and the verdict")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--min_n", type=int, default=None, help="cells with fewer targets are not read "
                   "(default: 100 for --report, 50 for --rows)")
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--loops", nargs="+", default=None, metavar="SPEC",
                   help="evaluate looped checkpoints at these iteration counts, relative to the trained n "
                        "(e.g. n n+1 n+2 2n); in-distribution set only")
    p.add_argument("--loops_report", default=None, metavar="RUN_DIR",
                   help="summarize the --loops probes under RUN_DIR")
    a = p.parse_args(argv)
    if a.loops_report:
        print_loops(loops_report(a.loops_report, a.threshold))
        return
    if a.report:
        min_n = 100 if a.min_n is None else a.min_n
        print_summary(summary(a.report, a.models, min_n, a.threshold), a.threshold, min_n)
        return
    if a.rows:
        min_n = 50 if a.min_n is None else a.min_n
        print_rows(rows_report(a.rows, min_n, a.threshold), min_n)
        return
    if not a.checkpoints:
        p.error("give checkpoints, or --report RUN_DIR")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    if a.loops:
        for path in a.checkpoints:
            probe_loops(path, a.loops, a.samples, a.bin)
        return
    for path in a.checkpoints:
        model, cfg, step = load(path)
        data = dataclasses.replace(cfg.data(), target="all")
        out = {"checkpoint": path, "step": step, "freqs": a.freqs,
               "in": probe_set(model, data, EVAL_SEED, a.samples, a.bin), "skewed": None}
        if len(a.freqs) == data.alphabet:
            skewed = dataclasses.replace(data, sampler="skewed", freqs=tuple(a.freqs))
            out["skewed"] = probe_set(model, skewed, SKEWED_SEED, a.samples, a.bin)
        print(f"{path} (step {step}, N {data.length}, alphabet {data.alphabet}, k <= {data.k_max})")
        print(table("in    ", out["in"]))
        print(table("skewed", out["skewed"]) if out["skewed"] else
              f"  skewed: skipped ({len(a.freqs)} weights, alphabet {data.alphabet})", flush=True)
        dest = os.path.join(os.path.dirname(path), "probe_" + os.path.splitext(os.path.basename(path))[0] + ".json")
        with open(dest, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
