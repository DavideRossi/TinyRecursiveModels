"""Window or pointers? Accuracy of a mixed-k checkpoint per k and per landing distance (README.md,
Step 3), on the run's own distribution and on a long-hop OOD one. CPU, no training.

    python -m looped_lm.phop.probe CKPT [CKPT ...] [--samples 8192] [--bin 10] [--freqs 0.45 0.45 0.05 0.05]
    python -m looped_lm.phop.probe --report RUN_DIR [--models L2 L3 ...] [--min_n 100] [--threshold 0.9]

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
from .train_phop import EVAL_SEED, PhopTrainConfig

SKEWED_SEED = 54321  # the OOD set: split "eval", this seed


def load(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = LoopedLM(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    names = {f.name for f in dataclasses.fields(PhopTrainConfig)}
    cfg = PhopTrainConfig(**{k: v for k, v in ck["train_config"].items() if k in names})
    if cfg.k_max < 0:
        raise ValueError(f"{path}: not a mixed-k run (k_max < 0)")
    return model.eval(), cfg, int(ck["step"])


@torch.no_grad()
def probe_set(model, data, seed: int, samples: int, width: int, bs: int = 256) -> dict:
    """Accuracy per k, per (k, distance bin) and per distance bin (k >= 1), with counts."""
    x, y = batch(data, "eval", seed, range(samples))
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.phop.probe", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--samples", type=int, default=8192)
    p.add_argument("--bin", type=int, default=10)
    p.add_argument("--freqs", type=float, nargs="+", default=[0.45, 0.45, 0.05, 0.05])
    p.add_argument("--report", default=None, metavar="RUN_DIR", help="summarize the probes under RUN_DIR")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--min_n", type=int, default=100)
    p.add_argument("--threshold", type=float, default=0.9)
    a = p.parse_args(argv)
    if a.report:
        print_summary(summary(a.report, a.models, a.min_n, a.threshold), a.threshold, a.min_n)
        return
    if not a.checkpoints:
        p.error("give checkpoints, or --report RUN_DIR")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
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
