"""The p-hop grid (README.md): two ladders of effective depth, one p per run, 5 seeds.

    python -m looped_lm.phop.grid run MODEL P [--seeds 0 1 2 3 4] [--out_dir checkpoints/phop]
    python -m looped_lm.phop.grid report [--out_dir checkpoints/phop] [--json FILE]

Models: L1 ... L8 (fixed depth) and loop1x2 ... loop1x8 (P = K = 0, a 1-layer core looped n times,
with input injection), so every effective depth 2 ... 8 has a fixed and a looped model; loop2x2 and
loop2x4 (a 2-layer core) are optional, last. Every run: width 128, 8 heads of 16, SwiGLU 512,
n = 256, alphabet 4, per-position targets on sequences without repeated neighbours, Adafactor at
lr 1e-3 (warm-up 2,000, cosine over the 20,000-step cap), batch 256, early stop 2,000 steps after
3 evaluations at >= 0.99.

`run` trains the seeds of (MODEL, P) one after the other, unless the rule skips them: if every
seed of MODEL at the previous p (P_VALUES order) failed (final per-position accuracy < 0.9) or was
skipped, the runs at P are skipped too (skip.json in each run directory). A run with result.json
is done. `report` prints success rates per (effective depth, p), fixed and looped side by side,
with the predicted threshold floor(log2 p) + 2 marked, the largest p solved per model against
Sanford et al.'s thresholds, and the failing runs whose loss was still decreasing at the cap.
"""
import argparse
import json
import math
import os
import statistics
import sys

from ..model import ModelConfig
from .train_phop import PhopTrainConfig, parse_args, train_phop

P_VALUES = (1, 2, 4, 8, 16, 32)
SEEDS = (0, 1, 2, 3, 4)
MODELS = {**{f"L{L}": ["--core_layers", str(L)] for L in range(1, 9)},
          **{f"loop1x{n}": ["--core_layers", "1", "--n_loops", str(n)] for n in range(2, 9)},
          "loop2x2": ["--core_layers", "2", "--n_loops", "2"], "loop2x4": ["--core_layers", "2", "--n_loops", "4"]}
COMMON = ["--width", "128", "--num_heads", "8", "--head_dim", "16", "--mlp_hidden", "512", "--length", "256",
          "--alphabet", "4", "--sampler", "norepeat", "--target", "all", "--input_injection", "true",
          "--optimizer", "adafactor", "--lr", "1e-3", "--warmup_steps", "2000", "--min_lr_ratio", "0.0",
          "--steps", "20000", "--batch_size", "256", "--eval_interval", "500", "--eval_samples", "4096",
          "--stop_threshold", "0.99", "--stop_logs", "3", "--stop_extra", "2000", "--compile", "true"]
SANFORD = {4: 4, 5: 8, 6: 16}  # Sanford et al. (2024), Figure 2: the largest k solved by L layers


def run_name(model: str, p: int, seed: int) -> str:
    return f"{model}_p{p}_s{seed}"


def effective_depth(model: str) -> int:
    opts = MODELS[model]
    n = int(opts[opts.index("--n_loops") + 1]) if "--n_loops" in opts else 1
    return ModelConfig(core_layers=int(opts[opts.index("--core_layers") + 1]), n_loops=n).effective_depth


def threshold(p: int) -> int:
    """Theorem 4.2 (Sanford et al.): floor(log2 p) + 2 layers suffice for p >= 1."""
    return int(math.floor(math.log2(p))) + 2


def options(model: str, p: int, seed: int, out_dir: str) -> list:
    return COMMON + MODELS[model] + ["--p", str(p), "--seed", str(seed), "--run_name", run_name(model, p, seed),
                                     "--out_dir", out_dir]


def status(out_dir: str, model: str, p: int, seed: int) -> str:
    """done_success | done_failed | skipped | not_done."""
    d = os.path.join(out_dir, run_name(model, p, seed))
    if os.path.exists(os.path.join(d, "result.json")):
        with open(os.path.join(d, "result.json")) as f:
            return "done_success" if json.load(f)["success"] else "done_failed"
    return "skipped" if os.path.exists(os.path.join(d, "skip.json")) else "not_done"


def should_skip(out_dir: str, model: str, p: int, seeds=SEEDS) -> bool:
    """The skip-larger-p rule: every seed at the previous p failed or was skipped."""
    k = P_VALUES.index(p)
    if k == 0:
        return False
    prev = P_VALUES[k - 1]
    return all(status(out_dir, model, prev, s) in ("done_failed", "skipped") for s in seeds)


def run(model: str, p: int, seeds, out_dir: str, extra=()) -> None:
    if should_skip(out_dir, model, p, seeds):
        for s in seeds:
            d = os.path.join(out_dir, run_name(model, p, s))
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "skip.json"), "w") as f:
                json.dump({"reason": f"every seed failed or was skipped at p = {P_VALUES[P_VALUES.index(p) - 1]}"}, f)
        print(f"{model} p {p}: skipped (every seed failed at the previous p)", flush=True)
        return
    for s in seeds:
        cfg, model_cfg = parse_args(options(model, p, s, out_dir) + list(extra))
        train_phop(cfg, model_cfg)


def collect(out_dir: str) -> dict:
    """(model, p) -> list of per-seed records (result.json, or {"skipped": True})."""
    out = {}
    for model in MODELS:
        for p in P_VALUES:
            recs = []
            for s in SEEDS:
                d = os.path.join(out_dir, run_name(model, p, s))
                if os.path.exists(os.path.join(d, "result.json")):
                    with open(os.path.join(d, "result.json")) as f:
                        recs.append(json.load(f))
                elif os.path.exists(os.path.join(d, "skip.json")):
                    recs.append({"skipped": True, "success": False})
            if recs:
                out[(model, p)] = recs
    return out


def cell(recs) -> str:
    if not recs:
        return "  ·  "
    if all(r.get("skipped") for r in recs):
        return " skip"
    return f"{sum(r['success'] for r in recs)}/{len(recs)}"


def report(out_dir: str, json_out: str = None) -> dict:
    res = collect(out_dir)
    print("Seeds reaching per-position accuracy >= 0.9 (final), fixed | looped (1-layer core x n); "
          "* = at or above the predicted threshold floor(log2 p) + 2")
    print("depth | " + " | ".join(f"p={p:<2d} fixed  looped" for p in P_VALUES))
    for d in range(1, 9):
        row = []
        for p in P_VALUES:
            mark = "*" if d >= threshold(p) else " "
            fx = cell(res.get((f"L{d}", p), []))
            lp = cell(res.get((f"loop1x{d}", p), [])) if d >= 2 else "  -  "
            row.append(f"{mark} {fx:>5s} {lp:>5s}")
        print(f"  {d}   | " + " | ".join(row))
    print("\nper model: largest p solved (majority of seeds >= 0.9), largest p with any seed, median steps to 0.9")
    summary = {}
    for model in MODELS:
        solved = [p for p in P_VALUES if sum(r["success"] for r in res.get((model, p), [])) >= 3]
        anyp = [p for p in P_VALUES if any(r["success"] for r in res.get((model, p), []))]
        steps = {p: statistics.median([r["steps_to_success"] for r in res.get((model, p), []) if r.get("success")])
                 for p in anyp}
        if (model, P_VALUES[0]) not in res:
            continue
        summary[model] = {"effective_depth": effective_depth(model), "largest_p_solved": max(solved, default=0),
                          "largest_p_any_seed": max(anyp, default=0), "median_steps_to_0.9": steps}
        sanford = SANFORD.get(effective_depth(model)) if model.startswith("L") else None
        print(f"  {model:8s} depth {effective_depth(model)}: solved p <= {max(solved, default=0)}, any seed p <= "
              f"{max(anyp, default=0)}" + (f" (Sanford et al.: k <= {sanford})" if sanford else "")
              + f"; steps {steps}")
    print("\nfailing runs whose training loss was still decreasing at the cap (relative drop over the last 2,000 steps > 1%):")
    for (model, p), recs in res.items():
        for s, r in zip(SEEDS, recs):
            if not r.get("skipped") and not r["success"] and r.get("loss_decreasing"):
                print(f"  {run_name(model, p, s)}: final {r['final']:.3f}, loss drop {r['loss_rel_drop']:.3f}")
    if json_out:
        with open(json_out, "w") as f:
            json.dump({"summary": summary, "cells": {f"{m}_p{p}": v for (m, p), v in res.items()}}, f, indent=1)
    return summary


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m looped_lm.phop.grid", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model", choices=sorted(MODELS))
    r.add_argument("p", type=int, choices=P_VALUES)
    r.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    r.add_argument("--out_dir", default=PhopTrainConfig.out_dir)
    rep = sub.add_parser("report")
    rep.add_argument("--out_dir", default=PhopTrainConfig.out_dir)
    rep.add_argument("--json", default=None)
    args, extra = a.parse_known_args(argv)
    if args.cmd == "run":
        run(args.model, args.p, args.seeds, args.out_dir, extra)
    else:
        report(args.out_dir, args.json)


if __name__ == "__main__":
    sys.exit(main())
