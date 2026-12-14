"""Shortcut audit of the experiment's data (README.md, "Unpredictability"), before any training:

    python -m looped_lm.extrap.audit --preset pilot [--samples 2000] [--out FILE]
        [--self_loops true] [--edge_order reverse]

Runs the generator's audit (dataset_generation/audit.py: recent, first_listed, in_degree,
depth_match, branching_root, proximity, random, elimination, not_nearest, not_recent; with
--self_loops also self_loop and loop_proximity) on every training stage's data (depths 1 ... D_s)
and on the test set of every depth 1 ... 3 D_train. Every heuristic is a guess without following
the graph from the queried source, so every one must be at chance; the backward ones
(depth_match, branching_root) too, since uniform_shape puts every target at the same depth.
elimination is chance 1 / (T - q) at query q, not 1 / T. A heuristic is flagged when its z
exceeds the Bonferroni threshold over all the tests made (family error 0.05, at least 3). Exit
status 1 if any is flagged.

With branching 2 (README "Branching 2: plural states"; --branching 2 --dead_end_shorter true
--dead_end_terminals true), also the branch point: which child of the queried source x is on the
path to the target, guessed without following the graph to the target (every query of depth >= 2,
chance 1/2):
- lookahead_j (j = 1, 2, 3): the child from which no "> ⊥" is reached within j edges (at random if
  both or neither). Right by construction when the dead end's length l <= j, at chance otherwise:
  reported by l, never flagged (it is what a step with j hops of lookahead resolves).
- edge_order: the child whose edge "x > c" comes first in the edge list.
- first_mention: the child mentioned first anywhere in the edge list.
- loop_proximity: the child whose edge "x > c" is nearest to a target's self-loop.
- dead_proximity: the child whose edge "x > c" is nearest to a "> ⊥" edge.
These four are flagged at |z| above the threshold (with two choices a heuristic below chance is
one above chance reversed). The threshold counts every test made.
"""
import argparse
import dataclasses
import json
import math
import sys

import numpy as np

from ..dataset_generation.audit import audit, heuristics, z_threshold
from ..dataset_generation.checker import _terminal, parse
from ..dataset_generation.generate import make_sample
from ..dataset_generation.vocab import DEAD_END
from .train_extrap import PRESETS, ExtrapTrainConfig

LOOKAHEAD = ("lookahead_1", "lookahead_2", "lookahead_3")
BRANCH_HEURISTICS = ("edge_order", "first_mention", "loop_proximity", "dead_proximity")


def branch_guesses(tokens, queries, rng) -> list:
    """Per query with two branches: (ell, {heuristic: 1 if its pick is the path's child, else 0})."""
    p = parse(tokens)
    succ = {u: v for u, v in p.edges if u != v}
    pos = {e: k for k, e in enumerate(p.edges)}
    loops = [k for k, (u, v) in enumerate(p.edges) if u == v and not _terminal(u)]
    deads = [k for k, (u, v) in enumerate(p.edges) if v == DEAD_END]
    mention = {}
    for k, (u, v) in enumerate(p.edges):
        for x in (u, v):
            mention.setdefault(x, k)
    out = []
    for q in queries:
        if len(q["branches"]) != 2 or q["depth"] < 2:
            continue
        x, kids = q["source"], [b[0] for b in q["branches"]]
        right = kids[q["target_branch"]]
        ell = len(q["branches"][1 - q["target_branch"]])

        def pick(score):  # the child of the highest score, ties at random
            a, b = score(kids[0]), score(kids[1])
            return kids[0] if a > b else kids[1] if b > a else kids[int(rng.integers(2))]

        def dead_within(c, j):
            u = c
            for _ in range(j):
                u = succ.get(u)
                if u is None or u == DEAD_END:
                    return u == DEAD_END
            return False
        h = {}
        for j in (1, 2, 3):
            h[f"lookahead_{j}"] = pick(lambda c: -int(dead_within(c, j)))
        h["edge_order"] = pick(lambda c: -pos[(x, c)])
        h["first_mention"] = pick(lambda c: -mention[c])
        h["loop_proximity"] = pick(lambda c: -min((abs(pos[(x, c)] - k) for k in loops), default=0))
        h["dead_proximity"] = pick(lambda c: -min((abs(pos[(x, c)] - k) for k in deads), default=0))
        out.append((ell, {k: int(v == right) for k, v in h.items()}))
    return out


def branch_audit(task, samples: int, z_flag: float, seed: int = 0) -> dict:
    """The branch-point heuristics on `samples` debug samples of a generator config: per heuristic,
    accuracy, z against chance 1/2 and flag; the lookahead ones also by ell."""
    rng = np.random.default_rng([seed, 4242])
    hits = {h: [] for h in LOOKAHEAD + BRANCH_HEURISTICS}
    ells = []
    for i in range(samples):
        s = make_sample(task, seed, i, split="debug")
        for ell, h in branch_guesses(s.tokens, s.queries, rng):
            ells.append(ell)
            for k, v in h.items():
                hits[k].append(v)
    ells = np.asarray(ells)
    out = {}
    for k, v in hits.items():
        v = np.asarray(v, dtype=float)
        n = len(v)
        z = float((v.sum() - n / 2) / math.sqrt(n / 4)) if n else 0.0
        r = {"accuracy": float(v.mean()) if n else float("nan"), "chance": 0.5, "z": z, "queries": n,
             "flag": "" if k in LOOKAHEAD or abs(z) <= z_flag else ("ABOVE CHANCE" if z > 0 else "BELOW CHANCE")}
        if k in LOOKAHEAD and n:
            r["by_ell"] = {str(e): float(v[ells == e].mean()) for e in sorted(set(ells.tolist()))}
        out[k] = r
    return out


def run_audit(cfg: ExtrapTrainConfig, samples: int, test_depth_max: int = 0) -> dict:
    data, depths = cfg.data(), cfg.stage_depths()
    test_max = test_depth_max or min(3 * depths[-1], data.max_depth())
    sets = [(f"train stage {k} (d 1-{D})", data.task((1, D))) for k, D in enumerate(depths)]
    sets += [(f"test d {d}", data.task(d)) for d in range(1, test_max + 1)]
    names = heuristics(sets[0][1])
    branch = cfg.branching == 2 and cfg.dead_end_shorter
    tests = len(sets) * (len(names) + (len(BRANCH_HEURISTICS) if branch else 0))
    z_flag = z_threshold(tests)
    out = {"samples": samples, "z_flag": z_flag, "heuristics": list(names), "edge_order": cfg.edge_order,
           "self_loops": cfg.self_loops, "branching": cfg.branching, "dead_end_shorter": cfg.dead_end_shorter,
           "dead_end_terminals": cfg.dead_end_terminals, "edges": cfg.edges, "sets": {}, "flagged": []}
    if branch:
        out["branch_heuristics"] = list(LOOKAHEAD + BRANCH_HEURISTICS)
        out["branch"] = {}
    for name, task in sets:
        r = audit(task, num_samples=samples, z_flag=z_flag)
        out["sets"][name] = {h: {k: r[h][k] for k in ("accuracy", "chance", "z", "queries", "flag")} for h in names}
        out["flagged"] += [(name, h, r[h]["accuracy"], r[h]["z"]) for h in names if r[h]["flag"] == "ABOVE CHANCE"]
        if branch:
            b = branch_audit(task, samples, z_flag)
            out["branch"][name] = b
            out["flagged"] += [(name, h, b[h]["accuracy"], b[h]["z"]) for h in BRANCH_HEURISTICS if b[h]["flag"]]
    return out


def print_audit(out: dict) -> None:
    names = out["heuristics"]
    print(f"edge order {out['edge_order']}, target self-loops {'on' if out['self_loops'] else 'off'}\n")
    print(f"| set | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for name, r in out["sets"].items():
        cells = []
        for h in names:
            a, z = r[h]["accuracy"], r[h]["z"]
            cells.append("-" if math.isnan(a) else f"{a:.3f} ({z:+.1f})" + (" **!**" if r[h]["flag"] == "ABOVE CHANCE" else ""))
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"\naccuracy (z) per heuristic; chance 1/T = 0.125 at T = 8 (elimination: 1/(T - q)); "
          f"flag above z = {out['z_flag']:.2f}, {out['samples']} samples per set")
    zs = [r[h]["z"] for r in out["sets"].values() for h in names]
    print(f"largest z: {max(zs):+.1f}")
    if "branch" in out:
        bn = out["branch_heuristics"]
        print("\nbranch point (which child of x is on the path; chance 0.5, queries of depth >= 2): accuracy (z)\n")
        print("| set | " + " | ".join(bn) + " |")
        print("|---|" + "---|" * len(bn))
        for name, r in out["branch"].items():
            cells = ["-" if not r[h]["queries"] else f"{r[h]['accuracy']:.3f} ({r[h]['z']:+.1f})"
                     + (" **!**" if r[h]["flag"] else "") for h in bn]
            print(f"| {name} | " + " | ".join(cells) + " |")
        print("\nlookahead by the dead end's length l (pooled over the sets with branch points):\n")
        pooled = {}
        for r in out["branch"].values():
            for h in LOOKAHEAD:
                for e, a in r[h].get("by_ell", {}).items():
                    pooled.setdefault(h, {}).setdefault(int(e), []).append(a)
        ls = sorted({e for h in pooled.values() for e in h})
        print("| heuristic | " + " | ".join(f"l = {e}" for e in ls) + " |")
        print("|---|" + "---|" * len(ls))
        for h in LOOKAHEAD:
            print(f"| {h} | " + " | ".join(f"{np.mean(pooled[h][e]):.3f}" if e in pooled.get(h, {}) else "-"
                                         for e in ls) + " |")
        print("\n(lookahead: means over the sets of the per-set accuracies at each l; not flagged)")
    print("flagged: " + ("; ".join(f"{s}: {h} {a:.3f} (z {z:+.1f})" for s, h, a, z in out["flagged"]) or "none"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.audit", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="pilot", choices=sorted(PRESETS))
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--test_depth_max", type=int, default=0)
    p.add_argument("--self_loops", default="false", choices=["true", "false"])
    p.add_argument("--edge_order", default="random", choices=["random", "reverse", "forward"])
    p.add_argument("--branching", type=int, default=1)
    p.add_argument("--dead_end_shorter", default="false", choices=["true", "false"])
    p.add_argument("--dead_end_terminals", default="false", choices=["true", "false"])
    p.add_argument("--edges", type=int, default=0, help="0: the preset's")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    cfg = dataclasses.replace(ExtrapTrainConfig(**PRESETS[a.preset]), self_loops=a.self_loops == "true",
                              edge_order=a.edge_order, branching=a.branching,
                              dead_end_shorter=a.dead_end_shorter == "true",
                              dead_end_terminals=a.dead_end_terminals == "true")
    if a.edges:
        cfg = dataclasses.replace(cfg, edges=a.edges)
    out = run_audit(cfg, a.samples, a.test_depth_max)
    print_audit(out)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    return 1 if out["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
