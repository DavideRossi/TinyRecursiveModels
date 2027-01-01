"""Does the feedback head need the committed action? (docs/Deliberation_and_commitment_V4.md, draft 2, the reference;
looped_lm/extrap/README.md, "Hintable walker, step 8": the decisions, the criteria, the predictions and the readings).

    python -m looped_lm.extrap.hint_raw --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \\
        --pool checkpoints/extrap/blrSpool_s0 --seed 0 --replicate 0 --run_name blrR_s0_r0
    python -m looped_lm.extrap.hint_raw --report RUN_DIR [RUN_DIR ...]

Training: step 7's job (hint_value.train: the own record, step 7's stored handoff, the batches, the initialization,
the schedule) with three head sets, all with the own keys (h1 + e1, h2, h3):
    own_v1_h1e1  values = keys (step 7's variant 1, the tensor path)
    own_v3_c1    values (c1, h2, h3) (step 7's variant 3, a hint_pilot.KV)
    own_v4_h1    values (h1, h2, h3), the raw h1 (a hint_pilot.KV)
Scored as step 7 on the score trees; added: the value permutations on V3 and V4. Entry 1 (c1 or h1), then entry 2
(h2), is permuted across the visited score trees, the keys and the outcome flag fixed; a derangement drawn with a CPU
generator seeded PERM_SEED + 100 entry + draw, DRAWS draws, the same for both cells and every replicate of a walker;
the drop in the favorite's mass on A (normal - permuted) per kind and, on matched failures, where the coin fires under
(empty, A1) and where it doesn't. Check: the identity permutation, through the same gather and scatter, gives the normal
output bit for bit (else no result is written).
"""
import argparse
import dataclasses
import json
import os

import torch

from .exclusion import _f
from . import hint_data as hd
from . import hint_learned as hl
from . import hint_own as ho
from . import hint_pilot as hp
from . import hint_stoch as hs
from . import hint_value as hv

V1, V3, V4 = "own_v1_h1e1", "own_v3_c1", "own_v4_h1"
CELLS = (V1, V3, V4)
PERMUTED = (V3, V4)
ENTRIES = {"first": 1, "h2": 2}                                 # the entry permuted: 1-based, entry 1 the first decision
PERM_SEED = 8000
DRAWS = 5
SOURCE = hv.SOURCE
MATCH = hv.MATCH
EPS = hv.EPS
P2_GAIN, P2_GAP = 0.03, 0.02                                    # prediction 2: V4 - V1 >= 3 points, V3 - V4 >= 2 points
P4_COIN = 0.05                                                  # prediction 4: in mass on A
APPROACH, NEAR = 0.01, 0.03                                     # the readings: V3 - V4 below 1 point; V4 - V1 below 3
SECONDARY_WALKER = hv.SECONDARY_WALKER
STEP7_V2 = "own_v2_c1e1"


@dataclasses.dataclass
class RawConfig(hv.ValueConfig):
    step7_fmt: str = "checkpoints/extrap/blrV_s{s}_r{r}"


# ---------------------------------------------------------------- the value permutations

def derangement(n: int, seed: int) -> torch.Tensor:
    """[n] donors: position i takes position pi[i]'s value; no fixed point (n >= 2). A random order sigma, each position
    in it taking the next one's value, cyclically."""
    if n < 2:
        raise ValueError("a derangement needs at least two positions")
    g = torch.Generator().manual_seed(seed)
    sigma = torch.randperm(n, generator=g)
    pi = torch.empty(n, dtype=torch.long)
    pi[sigma] = sigma.roll(-1)
    return pi


@torch.no_grad()
def permutations(h, feats: list, E: torch.Tensor, entry: int, draws: int = DRAWS, seed: int = PERM_SEED) -> dict:
    """One value entry permuted across the visited trees (feats: [(batch, features)] of a value-split cell whose
    values carry no type), the keys and the outcome flag fixed, on the four conditions: per draw, the drop in the
    favorite's mass on A (normal - permuted) on matched and mismatched failures, on matched failures where the coin fires
    and where it doesn't, the permuted mass, the share of trees whose donor has the same A; the mean, min and max over
    the draws. The identity permutation through the same gather and scatter must give the normal output bit for bit."""
    was = h.training
    h.eval()
    for _, fe in feats:
        if not isinstance(fe["rec"][0], hp.KV) or not torch.equal(fe["vals"][0], fe["vals"][1]):
            raise ValueError("the permutations need a value-split cell whose values carry no type")
    sizes = [len(fe["vals"][0]) for _, fe in feats]
    V = torch.cat([fe["vals"][0] for _, fe in feats])
    vis = torch.cat([fe["visited"].cpu() for _, fe in feats]).bool()
    coin = torch.cat([bt["coin"].cpu() for bt, _ in feats]).bool()[vis]
    node_A = torch.cat([bt["nodes"][:, 0].cpu() for bt, _ in feats])
    idx = vis.nonzero().squeeze(1)
    n = len(idx)

    def moved(pi: torch.Tensor) -> list:
        Vp = V.clone()
        src = idx[pi].to(V.device)
        Vp[idx.to(V.device), entry - 1] = V[src, entry - 1]
        return list(torch.split(Vp, sizes))

    def run(parts: list = None) -> tuple:
        mass, lps = [], []
        for i, (bt, fe) in enumerate(feats):
            per = []
            for r, a in hp.CONDS:
                rec = fe["rec"][a] if parts is None else hp.KV(fe["keys"][a], parts[i])
                lp = hl.class_lp(h, fe["o1"][(SOURCE, r)], rec, E, bt, False)[1]
                lps.append(lp)
                per.append(lp.exp()[:, 0, hd.A].double())
            mass.append(torch.stack(per, 1).cpu())
        return torch.cat(mass)[vis], lps

    normal, lp_n = run()
    _, lp_i = run(moved(torch.arange(n)))
    identity = all(torch.equal(x, y) for x, y in zip(lp_n, lp_i))
    rows = []
    for d in range(draws):
        s = seed + 100 * entry + d
        pi = derangement(n, s)
        perm, _ = run(moved(pi))
        drop = normal - perm
        dm = drop[:, MATCH].mean(1)
        rows.append({"seed": s, "match": float(dm.mean()), "mismatch": float(drop[:, ~MATCH].mean()),
                     "match_fires": float(dm[coin].mean()) if bool(coin.any()) else None,
                     "match_calm": float(dm[~coin].mean()) if bool((~coin).any()) else None,
                     "permuted_match": float(perm[:, MATCH].mean()), "permuted_mismatch": float(perm[:, ~MATCH].mean()),
                     "same_A": float((node_A[idx] == node_A[idx[pi]]).double().mean())})
    h.train(was)
    keys = [k for k in rows[0] if k != "seed"]
    agg = {k: {"mean": sum(r[k] for r in rows) / len(rows), "min": min(r[k] for r in rows),
               "max": max(r[k] for r in rows)} if all(r[k] is not None for r in rows) else None for k in keys}
    return {"entry": entry, "n": n, "identity_equal": identity, "n_fires": int(coin.sum()),
            "n_calm": int((~coin).sum()), "normal": {"match": float(normal[:, MATCH].mean()),
                                                     "mismatch": float(normal[:, ~MATCH].mean())},
            "draws": rows, "summary": agg}


def make_extra(cfg: RawConfig):
    """train's extra: the permutations on V3 and V4 (refusing to write a result if an identity check fails), the
    step 7 run, no step 6 or step 5 run."""
    def extra(heads: dict, cell_feats, E: torch.Tensor, res: dict, ctx: dict = None) -> dict:
        out = {"kind": "raw", "step7_run": cfg.step7_fmt.format(s=cfg.seed, r=cfg.replicate), "step6_run": None,
               "step5_run": None, "permutations": {}}
        for c in PERMUTED:
            out["permutations"][c] = {k: permutations(heads[c], cell_feats(c), E, e) for k, e in ENTRIES.items()}
        bad = [(c, k) for c, x in out["permutations"].items() for k, y in x.items() if not y["identity_equal"]]
        if bad:
            raise RuntimeError(f"the identity permutation does not reproduce the normal output: {bad}")
        return out
    return extra


def train(cfg: RawConfig, stop_after: int = None) -> dict:
    return hv.train(cfg, stop_after, cells=CELLS, extra=make_extra(cfg))


# ---------------------------------------------------------------- the criteria, the predictions, the readings

def overall(r: dict, c: str) -> float:
    return r["eval"][c]["H"]["expected"]["overall"]


READ = {"approach": "For greedy walks, the type in the value was the whole problem. The deliberative state names the "
                    "chosen branch well enough, and the explicit handoff is redundant here. The value permutations say "
                    "whether the head reads A from h1 or from h2.",
        "near": "Removing the type is not enough, and the committed action is needed. The key-only flip says whether the "
                "key route was learned.",
        "partial": "Both the type in the value and the deliberation cost something. The committed action supplies the "
                   "rest.",
        "other": "Any other pattern is recorded and examined before it is read."}


def compare(runs: list, step7: dict = None) -> dict:
    """The criteria per walker and cell, the paired differences, the reproduction against step 7, predictions 1-5 and
    the readings per walker, from the runs' result.json and step 7's ({run name: result.json})."""
    by = {}
    for r in runs:
        by.setdefault(r["seed"], []).append(r)
    walkers = sorted(by)
    rs_ = {w: sorted(by[w], key=lambda r: r["replicate"]) for w in walkers}
    step7 = step7 or {}
    s7 = lambda r: step7.get(os.path.basename(r["step7_run"].rstrip("/")))  # noqa: E731
    crit, sec, diffs = {}, {}, {}
    for w in walkers:
        for c in CELLS:
            ms = [hv.meets(r, c) for r in rs_[w]]
            crit[(w, c)] = {"meets": ms, "count": sum(ms), "met": sum(ms) >= hs.SEEDS_NEEDED,
                            "margins": [ho.margins(r, c) for r in rs_[w]]}
            sm = [hv.swap_meets(r, c) for r in rs_[w]]
            sec[(w, c)] = {"meets": sm, "count": sum(sm), "met": sum(sm) >= hs.SEEDS_NEEDED,
                           "loss": [r["eval"][c]["H"]["swap"]["loss"]["mismatch"] for r in rs_[w]],
                           "C": [r["eval"][c]["H"]["swap"]["reference"]["mismatch"] for r in rs_[w]],
                           "read": w == SECONDARY_WALKER}
        diffs[w] = [{"replicate": r["replicate"], "v4_v1": overall(r, V4) - overall(r, V1),
                     "v3_v4": overall(r, V3) - overall(r, V4),
                     "v2_step7": overall(s7(r), STEP7_V2) if s7(r) else None} for r in rs_[w]]
    repro = []
    for r in runs:
        ref = s7(r)
        repro.append({"run": r["run"], **{c: hv.reproduces(r, ref, c, c, False) if ref else None for c in (V1, V3)}})
    P = {}
    xs = [x[c] for x in repro for c in (V1, V3)]
    P["1_reproduces"] = {"met": None if any(x is None for x in xs) else all(x["holds"] for x in xs)}
    p2 = {w: sum(d["v4_v1"] >= P2_GAIN - EPS and d["v3_v4"] >= P2_GAP - EPS for d in diffs[w]) for w in walkers}
    P["2_partial"] = {"counts": p2, "walkers": {w: k >= hs.SEEDS_NEEDED for w, k in p2.items()},
                      "met": all(k >= hs.SEEDS_NEEDED for k in p2.values())}
    if SECONDARY_WALKER in walkers:
        P["3_v4_misses_s1"] = {"count": crit[(SECONDARY_WALKER, V4)]["count"],
                               "met": not crit[(SECONDARY_WALKER, V4)]["met"]}
        P["5_secondary_v4"] = {"count": sec[(SECONDARY_WALKER, V4)]["count"], "met": sec[(SECONDARY_WALKER, V4)]["met"]}
    else:
        P["3_v4_misses_s1"] = {"count": None, "met": None}
        P["5_secondary_v4"] = {"count": None, "met": None}
    p4 = {}
    for w in walkers:
        k3, k4 = [r["coin"][V3] for r in rs_[w]], [r["coin"][V4] for r in rs_[w]]
        per = [None if None in (a["fires"], a["calm"], b["fires"], b["calm"])
               else (a["fires"] - b["fires"]) - (a["calm"] - b["calm"]) for a, b in zip(k3, k4)]
        mean = None if None in per else sum(per) / len(per)                  # a group without trees: not scored
        p4[w] = {"per_seed": per, "mean": mean, "holds": None if mean is None else mean >= P4_COIN - EPS}
    hold = [x["holds"] for x in p4.values()]
    P["4_close_calls"] = {"walkers": p4, "met": None if None in hold else all(hold)}
    readings = {}
    for w in walkers:
        approach = sum(d["v3_v4"] < APPROACH - EPS for d in diffs[w]) >= hs.SEEDS_NEEDED
        near = sum(d["v4_v1"] < NEAR - EPS for d in diffs[w]) >= hs.SEEDS_NEEDED
        key = "other" if approach and near else ("approach" if approach else ("near" if near else "partial"))
        readings[w] = {"approach": approach, "near": near, "row": key, "reading": READ[key]}
    return {"criterion": {f"s{w} {c}": x for (w, c), x in crit.items()},
            "secondary": {f"s{w} {c}": x for (w, c), x in sec.items()}, "differences": diffs, "reproduction": repro,
            "predictions": P, "readings": readings, "devices": {r["run"]: r["device"] for r in runs}}


def print_permutations(r: dict) -> None:
    print("The value permutations (the drop in the favorite's mass on A, normal - permuted, mean over "
          f"{DRAWS} draws [min, max]; matched / mismatched; on matched failures where the coin fires / where it doesn't; "
          "the share of donors with the same A):")
    print("| head set | entry | normal mass on A | drop: matched / mismatched | drop on matched: fires / not | same A | "
          "identity = normal |")
    print("|---|---|---|---|---|---|---|")
    g = lambda s, k: "–" if s[k] is None else f"{s[k]['mean']:+.4f} [{s[k]['min']:+.4f}, {s[k]['max']:+.4f}]"  # noqa
    for c, x in r["permutations"].items():
        for k, y in x.items():
            s = y["summary"]
            print(f"| {c} | {k} | {y['normal']['match']:.4f} / {y['normal']['mismatch']:.4f} | {g(s, 'match')} / "
                  f"{g(s, 'mismatch')} | {g(s, 'match_fires')} / {g(s, 'match_calm')} | {s['same_A']['mean']:.4f} | "
                  f"{'yes' if y['identity_equal'] else 'no'} |")


def _load(path: str):
    return hv._load(path) if path else None


def report(dirs: list) -> dict:
    runs = [r for r in (_load(d) for d in dirs) if r is not None]
    for d in dirs:
        if _load(d) is None:
            print(f"{d}: no result.json")
    if not runs:
        return {}
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        hv.print_run(r)
        print_permutations(r)
    step7 = {}
    for r in runs:
        x = _load(r["step7_run"])
        if x is not None:
            step7[os.path.basename(r["step7_run"].rstrip("/"))] = x
    c = compare(runs, step7)
    P = c["predictions"]
    met = lambda x: "–" if x is None else ("met" if x else "missed")  # noqa: E731

    def rp(x):
        if x is None:
            return "not found"
        return (f"{'same' if x['same_device'] else 'different'} device ({x['device']}), "
                + ("equal" if x["equal"] else format(x["difference"], "+.5f")) + f": {'holds' if x['holds'] else 'fails'}")
    print("\n**Devices:** " + "; ".join(f"{k} {v}" for k, v in c["devices"].items()))
    print(f"\n**The primary criterion** (at H: expected overall >= {hs.LINE} and the favorite-off drop on matched retries "
          f">= G / 2 in the same seed, in at least {hs.SEEDS_NEEDED} of 3 seeds per walker; within {ho.NEAR_LINE} of a "
          "line: marked *):")
    for k, x in c["criterion"].items():
        print(f"- {k}: " + " / ".join(("yes" if m else "no") + ("*" if g["near"] else "")
                                      for m, g in zip(x["meets"], x["margins"]))
              + f" ({x['count']}): {'meets' if x['met'] else 'does not meet'}")
    print(f"\n**The secondary criterion** (the swap lowers mismatched acceptance by >= C / 2 in at least "
          f"{hs.SEEDS_NEEDED} of 3 seeds; read on long s1 only):")
    for k, x in c["secondary"].items():
        print(f"- {k}: loss " + ", ".join(f"{a:+.4f}" for a in x["loss"]) + " against C / 2 "
              + ", ".join(f"{b / 2:.4f}" for b in x["C"]) + f" ({x['count']}): {'meets' if x['met'] else 'does not meet'}"
              + ("" if x["read"] else " (reported, not read)"))
    print("\n**The paired differences** (expected overall at H, per seed; step 7's variant 2 for context):")
    for w, ds in c["differences"].items():
        for d in ds:
            print(f"- long s{w} r{d['replicate']}: V4 - V1 {d['v4_v1']:+.4f}; V3 - V4 {d['v3_v4']:+.4f}; step 7's V2 "
                  + ("–" if d["v2_step7"] is None else f"{d['v2_step7']:.4f}"))
    print(f"\n**The reproduction** (V1 and V3 against step 7's cells: equal where the device names match exactly, else "
          f"within {hv.REPRO} in expected overall at H):")
    for x in c["reproduction"]:
        print(f"- {x['run']}: V1 {rp(x[V1])}; V3 {rp(x[V3])}")
    print(f"\n1. V1 and V3 reproduce step 7: {met(P['1_reproduces']['met'])}")
    p2 = P["2_partial"]
    print(f"2. On each walker, >= {hs.SEEDS_NEEDED} of 3 seeds with V4 - V1 >= {P2_GAIN} and V3 - V4 >= {P2_GAP} in the "
          "same seed: " + "; ".join(f"long s{w} {k} of 3" for w, k in p2["counts"].items()) + f" — {met(p2['met'])}")
    p3 = P["3_v4_misses_s1"]
    print(f"3. V4 misses the primary criterion on long s1: " + ("–" if p3["count"] is None else
                                                               f"{p3['count']} of 3 seeds meet") + f" — {met(p3['met'])}")
    p4 = P["4_close_calls"]
    print(f"4. On both walkers, averaged over seeds, (V3 - V4) in the mass on A on matched failures where the coin fires "
          f"minus where it doesn't >= {P4_COIN}: " + "; ".join(
              f"long s{w} " + ", ".join(_f(v, 4) for v in x["per_seed"]) + f" (mean {_f(x['mean'], 4)})"
              for w, x in p4["walkers"].items()) + f" — {met(p4['met'])}")
    p5 = P["5_secondary_v4"]
    print(f"5. V4 meets the secondary criterion on long s1: " + ("–" if p5["count"] is None else f"{p5['count']} of 3")
          + f" — {met(p5['met'])}")
    print("\n**The readings** (per walker; V3 - V4 below " f"{APPROACH} in >= 2 of 3 seeds: approaches V3; V4 - V1 below "
          f"{NEAR} in >= 2 of 3: stays near V1; both: another pattern):")
    for w, x in c["readings"].items():
        print(f"- long s{w} ({x['row']}): {x['reading']}")
    return c


# ---------------------------------------------------------------- the command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    for f in dataclasses.fields(RawConfig):
        typ = {"int": int, "float": float}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
        p.add_argument(f"--{f.name}", type=typ, default=None)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    train(RawConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(RawConfig)
                       if getattr(a, f.name) is not None}))


if __name__ == "__main__":
    main()
