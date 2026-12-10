"""Shortcut audit of the experiment's data (README.md, "Unpredictability"), before any training:

    python -m looped_lm.extrap.audit --preset pilot [--samples 2000] [--out FILE]

Runs the generator's audit (dataset_generation/audit.py: recent, first_listed, in_degree,
depth_match, branching_root, proximity, random, elimination, not_nearest, not_recent) on every
training stage's data (depths 1 ... D_s) and on the test set of every depth 1 ... 3 D_train. Every
heuristic is a guess without following the graph from the queried source, so every one must be at
chance; the backward ones (depth_match, branching_root) too, since uniform_shape puts every target
at the same depth. elimination is chance 1 / (T - q) at query q, not 1 / T. A heuristic is flagged
when its z exceeds the Bonferroni threshold over all the tests made (family error 0.05, at least
3). Exit status 1 if any is flagged.
"""
import argparse
import json
import math
import sys

from ..dataset_generation.audit import HEURISTICS, audit, z_threshold
from .train_extrap import PRESETS, ExtrapTrainConfig


def run_audit(cfg: ExtrapTrainConfig, samples: int, test_depth_max: int = 0) -> dict:
    data, depths = cfg.data(), cfg.stage_depths()
    test_max = test_depth_max or min(3 * depths[-1], data.max_depth())
    sets = [(f"train stage {k} (d 1-{D})", data.task((1, D))) for k, D in enumerate(depths)]
    sets += [(f"test d {d}", data.task(d)) for d in range(1, test_max + 1)]
    z_flag = z_threshold(len(sets) * len(HEURISTICS))
    out = {"samples": samples, "z_flag": z_flag, "sets": {}, "flagged": []}
    for name, task in sets:
        r = audit(task, num_samples=samples, z_flag=z_flag)
        out["sets"][name] = {h: {k: r[h][k] for k in ("accuracy", "chance", "z", "queries", "flag")} for h in HEURISTICS}
        out["flagged"] += [(name, h, r[h]["accuracy"], r[h]["z"]) for h in HEURISTICS if r[h]["flag"] == "ABOVE CHANCE"]
    return out


def print_audit(out: dict) -> None:
    print(f"| set | " + " | ".join(HEURISTICS) + " |")
    print("|---|" + "---|" * len(HEURISTICS))
    for name, r in out["sets"].items():
        cells = []
        for h in HEURISTICS:
            a, z = r[h]["accuracy"], r[h]["z"]
            cells.append("-" if math.isnan(a) else f"{a:.3f} ({z:+.1f})" + (" **!**" if r[h]["flag"] == "ABOVE CHANCE" else ""))
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"\naccuracy (z) per heuristic; chance 1/T = 0.125 at T = 8 (elimination: 1/(T - q)); "
          f"flag above z = {out['z_flag']:.2f}, {out['samples']} samples per set")
    print("flagged: " + ("; ".join(f"{s}: {h} {a:.3f} (z {z:+.1f})" for s, h, a, z in out["flagged"]) or "none"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.audit", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="pilot", choices=sorted(PRESETS))
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--test_depth_max", type=int, default=0)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    cfg = ExtrapTrainConfig(**PRESETS[a.preset])
    out = run_audit(cfg, a.samples, a.test_depth_max)
    print_audit(out)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    return 1 if out["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
