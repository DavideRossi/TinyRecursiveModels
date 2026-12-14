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
ONE_HOP = ("out_edges", "succ_target", "self_loop")
BRANCH_HEURISTICS = ("edge_order", "first_mention", "loop_proximity", "dead_proximity") + ONE_HOP


def branch_guesses(tokens, queries, rng) -> list:
    """Per fork on a query's path (a path node with two children; depth >= 2), guessed without
    following the graph to the target: (ell, fork depth, query index, {heuristic: 1 if its pick is
    the path's child, else 0}). ell: the length of the other child's chain to ⊥, 0 when the other
    child is a (decoy) fork. With branching only at x (the single-fork shapes) the one fork is x."""
    p = parse(tokens)
    kids, outdeg, loopers = {}, {}, set()
    for u, v in p.edges:
        outdeg[u] = outdeg.get(u, 0) + 1
        if u == v:
            loopers.add(u)
        elif v != DEAD_END:
            kids.setdefault(u, []).append(v)
    targets = set(p.targets)
    pos = {e: k for k, e in enumerate(p.edges)}
    loops = [k for k, (u, v) in enumerate(p.edges) if u == v and not _terminal(u)]
    deads = [k for k, (u, v) in enumerate(p.edges) if v == DEAD_END]
    mention = {}
    for k, (u, v) in enumerate(p.edges):
        for x in (u, v):
            mention.setdefault(x, k)

    def dead_within(c, j):  # a "> ⊥" reached from c within j edges, by any route
        front = {c}
        for _ in range(j):
            nxt = set()
            for u in front:
                if (u, DEAD_END) in pos:
                    return True
                nxt.update(kids.get(u, []))
            front = nxt
        return False

    def chain_to_bot(c):
        n, u = 1, c
        while (u, DEAD_END) not in pos:
            if len(kids.get(u, [])) != 1:
                return 0
            u, n = kids[u][0], n + 1
        return n
    out = []
    for qi, q in enumerate(queries):
        if q["depth"] < 2:
            continue
        path = [q["source"]] + list(q["path"])
        for j, u in enumerate(path[:-1]):
            ch = kids.get(u, [])
            if len(ch) != 2:
                continue
            right = path[j + 1]
            other = ch[1] if ch[0] == right else ch[0]

            def pick(score, u=u, ch=ch):  # the child of the highest score, ties at random
                a, b = score(ch[0]), score(ch[1])
                return ch[0] if a > b else ch[1] if b > a else ch[int(rng.integers(2))]
            h = {}
            for jj in (1, 2, 3):
                h[f"lookahead_{jj}"] = pick(lambda c, jj=jj: -int(dead_within(c, jj)))
            h["edge_order"] = pick(lambda c, u=u: -pos[(u, c)])
            h["first_mention"] = pick(lambda c: -mention[c])
            h["loop_proximity"] = pick(lambda c, u=u: -min((abs(pos[(u, c)] - k) for k in loops), default=0))
            h["dead_proximity"] = pick(lambda c, u=u: -min((abs(pos[(u, c)] - k) for k in deads), default=0))
            h["out_edges"] = pick(lambda c: outdeg.get(c, 0))
            h["succ_target"] = pick(lambda c: int(any(v in targets for v in kids.get(c, []))))
            h["self_loop"] = pick(lambda c: int(c in loopers))
            out.append((chain_to_bot(other), j, qi, {k: int(v == right) for k, v in h.items()}))
    return out


def branch_audit(task, samples: int, z_flag: float, seed: int = 0) -> dict:
    """The fork heuristics on `samples` debug samples of a generator config: per heuristic, accuracy
    over the forks of the paths, z against chance 1/2 and flag; the lookahead ones also by ell (0: the
    other child a decoy fork); per heuristic also the rate at which it is right at every fork of a
    query's path, against chance (the mean of 1/2^forks)."""
    rng = np.random.default_rng([seed, 4242])
    hits = {h: [] for h in LOOKAHEAD + BRANCH_HEURISTICS}
    ells, depths, per_query = [], [], {}
    for i in range(samples):
        s = make_sample(task, seed, i, split="debug")
        for ell, j, qi, h in branch_guesses(s.tokens, s.queries, rng):
            ells.append(ell)
            depths.append(j)
            for k, v in h.items():
                hits[k].append(v)
            per_query.setdefault((i, qi), []).append(h)
    ells, depths = np.asarray(ells), np.asarray(depths)
    out = {}
    forks = [len(v) for v in per_query.values()]
    chance_all = float(np.mean([0.5 ** f for f in forks])) if forks else float("nan")
    for k, v in hits.items():
        v = np.asarray(v, dtype=float)
        n = len(v)
        z = float((v.sum() - n / 2) / math.sqrt(n / 4)) if n else 0.0
        r = {"accuracy": float(v.mean()) if n else float("nan"), "chance": 0.5, "z": z, "queries": n,
             "flag": "" if k in LOOKAHEAD or abs(z) <= z_flag else ("ABOVE CHANCE" if z > 0 else "BELOW CHANCE"),
             "all_forks": (float(np.mean([all(h[k] for h in hs) for hs in per_query.values()]))
                           if per_query else float("nan")),
             "all_forks_chance": chance_all}
        if k in LOOKAHEAD and n:
            r["by_ell"] = {str(e): float(v[ells == e].mean()) for e in sorted(set(ells.tolist()))}
            r["by_fork_depth"] = {str(e): float(v[depths == e].mean()) for e in sorted(set(depths.tolist()))}
        out[k] = r
    out["_forks"] = {"queries": len(per_query), "forks": int(sum(forks)),
                     "per_query": {str(f): forks.count(f) for f in sorted(set(forks))}}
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
           "dead_end_terminals": cfg.dead_end_terminals, "fork_tree": cfg.fork_tree, "edges": cfg.edges, "sets": {},
           "flagged": []}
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
        print("\nforks of the path (which child is on the path; chance 0.5, queries of depth >= 2): accuracy (z)\n")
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
        print("| heuristic | " + " | ".join("decoy fork" if e == 0 else f"l = {e}" for e in ls) + " |")
        print("|---|" + "---|" * len(ls))
        for h in LOOKAHEAD:
            print(f"| {h} | " + " | ".join(f"{np.mean(pooled[h][e]):.3f}" if e in pooled.get(h, {}) else "-"
                                         for e in ls) + " |")
        print("\n(lookahead: means over the sets of the per-set accuracies at each l; not flagged; decoy fork: "
              "the other child forks)")
        print("\nright at every fork of a query's path (accuracy, chance), and the forks per query\n")
        print("| set | forks per query | " + " | ".join(bn) + " |")
        print("|---|---|" + "---|" * len(bn))
        for name, r in out["branch"].items():
            if not r["_forks"]["queries"]:
                continue
            fq = ", ".join(f"{f}: {n}" for f, n in r["_forks"]["per_query"].items())
            print(f"| {name} | {fq} | " + " | ".join(f"{r[h]['all_forks']:.3f} ({r[h]['all_forks_chance']:.3f})"
                                                     for h in bn) + " |")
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
    p.add_argument("--fork_tree", default="false", choices=["true", "false"])
    p.add_argument("--edges", type=int, default=0, help="0: the preset's")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    cfg = dataclasses.replace(ExtrapTrainConfig(**PRESETS[a.preset]), self_loops=a.self_loops == "true",
                              edge_order=a.edge_order, branching=a.branching,
                              dead_end_shorter=a.dead_end_shorter == "true",
                              dead_end_terminals=a.dead_end_terminals == "true",
                              fork_tree=a.fork_tree == "true")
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
