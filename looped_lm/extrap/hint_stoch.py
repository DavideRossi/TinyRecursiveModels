"""Can a learned walker revisit a close choice? (docs/Stochastic_walker_proposal.md, draft 3, the reference;
looped_lm/extrap/README.md, "Hintable walker, step 5: the stochastic walker": the design, the pre-check, the
decisions, the criterion and the predictions).

    python -m looped_lm.extrap.hint_stoch --mode pool --walker_seeds 0,1
        (one job: per walker, step 4's pool trees with the tie outcomes, the check, score and calibration trees'
         tables, the reproduction check against step 4's pool, the pre-check)
    python -m looped_lm.extrap.hint_stoch --precheck checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
        (the pre-check's table and the choice of L and H, from the pool runs' result.json)
    python -m looped_lm.extrap.hint_stoch --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \
        --pool checkpoints/extrap/blrSpool_s0 --seed 0 --replicate 0 --cutoffs 0.90,0.95 --run_name blrS_s0_r0
    python -m looped_lm.extrap.hint_stoch --report RUN_DIR [RUN_DIR ...]

The tie rule: step 4's greedy retry (hint_learned) with one decision randomized, the retry's choice at X (its second
output; the first copies X). Over the walker's outputs (the node names and the dead end), the two most probable; if the
leader's share of their combined probability is below the cutoff, either with probability 1/2, else the greedy choice.
The chosen node is handed to the next iteration (a partial teacher: frozen.handoff_vector) and the walk finishes
greedily; a walk that is not a complete, correctly halted path is a failure. The pool stores, per tree and per hint
pair, the greedy walk, the walk with the runner-up forced at X, the leader's share and which of the two has the lower
token ID; the two tables at a cutoff (ties broken toward the lower ID, and toward the higher) follow without the
walker, so the training jobs never load it.

Training (one job per walker and head seed; step 4's pool permutation, initialization, schedule and clipping; all head
sets on the same batches): {shared, independent} x {oracle, C1} x {J_old, J_new} x {L, H}; the controls (requirement
off, observation off, both off; independent; J_new) at each cutoff; the greedy baselines {shared, independent} x
{oracle, C1}. With R_i the success under table i, J_old = log((R_0 + R_1) / 2), J_new = (log R_0 + log R_1) / 2; the
greedy baselines step 4's J. A failure where either table has no successful pair is out of the loss and counted.
Every head set is scored on the 2,000 score trees under greedy, L and H execution (expected scores, the hint
distributions averaged), with the favorite off, rescues and reversals, both argmax decodes, the match, the swap test;
the main and greedy head sets' probes and attention per merge copy.
"""
import argparse
import copy
import dataclasses
import itertools
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import EVAL_SEED, isolation
from .exclusion import _f, load_walker
from .retention_data import FIRST_NODE, collate
from . import hint_data as hd
from . import hint_favorite as hfv
from . import hint_indep as hi
from . import hint_learned as hl
from . import hint_merge as hm
from . import hint_pairs as hpr
from . import hint_pilot as hp
from . import hint_walker as hw

INVALID, KEEP, REVISE, WRONG = 0, 1, 2, 3        # a walk: not a complete halted path; X > A > A2; X > B > B1 or B2; X > A > A1
AT_OTHER, AT_A, AT_B = 0, 1, 2                   # the walk's choice at X
CUTOFFS = (0.60, 0.70, 0.75, 0.80, 0.90, 0.95, 0.99)
G_MIN, ROW_MIN, RISE_MAX, INCREASE_MIN = 0.10, 0.95, 0.01, 0.02
CALIB_SEED = 67891
CALIB_TREES = 2000
MIX_MATCHED = 1 / 3                              # failures: a third matched (hint_indep.MIX)
ROWS = {"empty_A1": (hd.EMPTY, hd.A1, KEEP), "A_A1": (hd.A, hd.A1, KEEP),
        "empty_A": (hd.EMPTY, hd.A, REVISE), "A_A": (hd.A, hd.A, REVISE)}
SOURCES = hp.VARIANTS
KINDS = ("shared", "indep")
OBJECTIVES = ("old", "new")
CONTROL_ARMS = tuple(a for a in hp.ARMS if a != "main")
LINE = 0.70
DROP_OVERALL = 0.05
MATCH_LINE = 0.40
SEEDS_NEEDED = 2
TRANSFER_GAIN, TRANSFER_OFF, TRANSFER_OVERALL = 0.01, 0.005, 0.01
SWAP_SHARE = 0.5
EPS = 1e-9
PARTNER = (2, 3, 0, 1)                           # hp.CONDS: the condition with the other required type, A's type kept


def pid(f: int, d: int) -> int:
    return 7 * f + d


# ---------------------------------------------------------------- the walker's two outcomes

def ext_codes(dec, x: torch.Tensor, nodes: torch.Tensor) -> tuple:
    """(codes, the choice at X) [N, Q] int8 of decodes dec [N, Q, n] (tokens) from X x [N] on trees with nodes [N, 6]:
    KEEP, REVISE, WRONG (X > A > A1, halted) or INVALID; AT_A, AT_B or AT_OTHER (the walk didn't start at X, or chose
    neither child)."""
    d = torch.as_tensor(np.asarray(dec)).long()
    x = x.long().cpu()[:, None]
    A, B, A1, A2, B1, B2 = (nodes.long().cpu()[:, i, None] for i in range(6))
    at = lambda k: d[..., k]  # noqa: E731
    start = at(0) == x
    halt = lambda leaf: (at(2) == leaf) & (at(3) == leaf)  # noqa: E731
    keep = start & (at(1) == A) & halt(A2)
    wrong = start & (at(1) == A) & halt(A1)
    rev = start & (at(1) == B) & (halt(B1) | halt(B2))
    code = keep.to(torch.int8) * KEEP + rev.to(torch.int8) * REVISE + wrong.to(torch.int8) * WRONG
    atx = (start & (at(1) == A)).to(torch.int8) * AT_A + (start & (at(1) == B)).to(torch.int8) * AT_B
    return code, atx


def chunked(wm, prompt, queries: torch.Tensor, n: int, iso: bool, amp: bool, bs: int, dev, top2: bool = False,
            teacher: torch.Tensor = None):
    """hint_learned.walks with hint_walker.greedy_walks' options: the decodes [N, Q, n], with top2 also the two most
    probable outputs at X (tokens, probabilities [N, Q, 2]); teacher [N, Q, n - 1] the partial teacher."""
    decs, toks, probs = [], [], []
    for i in range(0, queries.shape[1], hpr.CHUNK):
        r = hw.greedy_walks(wm, prompt, queries[:, i:i + hpr.CHUNK], n, iso, amp, bs, dev, top2_at=1 if top2 else None,
                            teacher=None if teacher is None else teacher[:, i:i + hpr.CHUNK])
        if top2:
            decs.append(r[0])
            toks.append(r[1][0])
            probs.append(r[1][1])
        else:
            decs.append(r)
    dec = np.concatenate(decs, 1)
    return (dec, np.concatenate(toks, 1), np.concatenate(probs, 1)) if top2 else dec


def stoch_tables(wm, trees: dict, n: int, iso: bool, amp: bool, bs: int, dev, offset: int = 0) -> dict:
    """hint_learned.walker_tables (the same calls: the step-4 fields valid, nodes, codes, extra, outside) and, per tree
    and of the 49 pairs: the greedy walk's and the forced walk's codes and choices at X (ext_codes), the leader (the
    greedy choice at X), the runner-up, the leader's share of the two, whether the leader has the lower token ID."""
    prompt, sts, labels, _ = hw.first_attempt(wm, trees, n, iso, amp, bs, dev)
    N = len(labels)
    valid = torch.tensor([lab is not None for lab in labels], dtype=torch.bool)
    nodes = trees["nodes"].clone().long()
    for i, lab in enumerate(labels):
        if lab is not None:
            nodes[i] = torch.tensor([lab[k] for k in hl.NODE_KEYS])
    xs = trees["x"].long()
    q = torch.tensor([hpr.pair_queries(lab, int(xs[i])) for i, lab in enumerate(labels)])
    outside = torch.tensor([hpr.outside_name(sts[i], offset + i) for i in range(N)])
    qx = torch.tensor([hpr.extra_queries(lab, int(xs[i]), int(outside[i])) for i, lab in enumerate(labels)])
    dec, t2, p2 = chunked(wm, prompt, torch.cat([q, qx], 1), n, iso, amp, bs, dev, top2=True)
    codes = hl.classify_codes(dec, xs, nodes)
    codes[~valid] = 0
    d49 = torch.as_tensor(dec[:, :49]).long()
    t2, p2 = torch.as_tensor(t2[:, :49]).long(), torch.as_tensor(p2[:, :49]).double()
    lead = d49[..., 1]
    first = t2[..., 0] == lead                                   # topk agrees with the argmax (else an exact tie)
    runner = torch.where(first, t2[..., 1], t2[..., 0])
    p_lead = torch.where(first, p2[..., 0], p2[..., 1])
    p_run = torch.where(first, p2[..., 1], p2[..., 0])
    share = (p_lead / (p_lead + p_run).clamp_min(1e-300)).float()
    teacher = torch.full((N, 49, dec.shape[-1] - 1), -1, dtype=torch.long)
    teacher[..., 1] = runner
    fdec = torch.as_tensor(chunked(wm, prompt, q, n, iso, amp, bs, dev, teacher=teacher)).long()
    fdec[..., 1] = runner                                        # the forced walk: X, the runner-up, then greedy
    g_ext, g_atx = ext_codes(d49, xs, nodes)
    f_ext, f_atx = ext_codes(fdec, xs, nodes)
    for t in (g_ext, g_atx, f_ext, f_atx):
        t[~valid] = 0
    share[~valid] = 1.0
    return {"valid": valid, "nodes": nodes, "codes": codes[:, :49].contiguous(), "extra": codes[:, 49:].contiguous(),
            "outside": outside, "g_ext": g_ext, "g_atx": g_atx, "f_ext": f_ext, "f_atx": f_atx, "share": share,
            "lead": lead.to(torch.int16), "runner": runner.to(torch.int16), "lead_low": lead < runner}


def rule_codes(S: dict, cutoff: float) -> tuple:
    """The two tables' walks at a cutoff: ((codes, choices at X) toward the lower token ID, the same toward the
    higher), each [N, 49]; cutoff 0: both greedy."""
    fires = S["share"] < cutoff
    out = []
    for forced in (fires & ~S["lead_low"], fires & S["lead_low"]):
        out.append((torch.where(forced, S["f_ext"], S["g_ext"]), torch.where(forced, S["f_atx"], S["g_atx"])))
    return tuple(out)


def tables_of(codes: torch.Tensor) -> torch.Tensor:
    """[N, 7, 7, 4] over the leaves from the 49 codes (keep on A2, revise on B1; WRONG and INVALID nowhere)."""
    return hl._onehot(codes).reshape(len(codes), 7, 7, 4)


def rule_tables(S: dict, cutoff: float) -> list:
    return [tables_of(c) for c, _ in rule_codes(S, cutoff)]


# ---------------------------------------------------------------- the pre-check

def gradients(nodes: torch.Tensor, T: list) -> dict:
    """The starting gradient on the favorite's logit for A (both slots uniform over the 2,049 entries) under J_old and
    J_new with the two tables T, per kind (the trees where both tables have a successful pair) and the natural mix."""
    N = len(nodes)
    out = {"old": {}, "new": {}, "n": {}}
    for kind, m in (("match", True), ("mismatch", False)):
        logits = torch.zeros(N, 2, hpr.ENTRIES, dtype=torch.float64, requires_grad=True)
        lp = hp.collapse(logits, nodes)
        tm = hp.target_mask("main", torch.full((N,), m))
        (J0, ok0), (J1, ok1) = (hl.objective(lp, t.double(), tm.double()) for t in T)
        ok = ok0 & ok1
        out["n"][kind] = int(ok.sum())
        Js = {"old": torch.logaddexp(J0, J1) - math.log(2), "new": (J0 + J1) / 2}
        ia = (nodes[:, 0] - FIRST_NODE).long()
        for o, J in Js.items():
            g, = torch.autograd.grad((J * ok).sum(), logits, retain_graph=True)
            ga = g[torch.arange(N), 0, ia]
            out[o][kind] = float(ga[ok].mean()) if bool(ok.any()) else None
    for o in ("old", "new"):
        a, b = out[o]["match"], out[o]["mismatch"]
        out[o]["mix"] = None if a is None or b is None else MIX_MATCHED * a + (1 - MIX_MATCHED) * b
    return out


def precheck_at(S: dict, cutoff: float, greedy_invalid: dict = None) -> dict:
    """At one cutoff, on a set's valid trees: the four rows (both tie outcomes averaged), the invalid walks per row and
    their rise over greedy, G with rescues and reversals (and those decided at X: the two walks' choices at X differ),
    S, the collision cost, the share of trees where the coin fires per row, the starting gradients."""
    v = S["valid"]
    C = [(c[v], a[v]) for c, a in rule_codes(S, cutoff)]
    fires = (S["share"] < cutoff)[v]
    col = lambda f, d: pid(f, d)  # noqa: E731
    out = {"cutoff": cutoff, "n": int(v.sum()), "n_invalid_first": int((~v).sum()), "rows": {}, "invalid": {},
           "fires": {}}
    for nm, (f, d, want) in ROWS.items():
        j = col(f, d)
        out["rows"][nm] = float(np.mean([float((c[:, j] == want).float().mean()) for c, _ in C]))
        out["invalid"][nm] = float(np.mean([float((c[:, j] == INVALID).float().mean()) for c, _ in C]))
        out["fires"][nm] = float(fires[:, j].float().mean())
    out["rise"] = {k: x - greedy_invalid[k] for k, x in out["invalid"].items()} if greedy_invalid else None
    j1, j2 = col(hd.EMPTY, hd.A1), col(hd.A, hd.A1)
    k1 = [c[:, j1] == KEEP for c, _ in C]
    k2 = [c[:, j2] == KEEP for c, _ in C]
    atd = [a[:, j1] != a[:, j2] for _, a in C]
    resc = [(b & ~a).float() for a, b in zip(k1, k2)]
    rev = [(a & ~b).float() for a, b in zip(k1, k2)]
    out["G"] = out["rows"]["A_A1"] - out["rows"]["empty_A1"]
    out["rescues"] = float(np.mean([float(r.mean()) for r in resc]))
    out["reversals"] = float(np.mean([float(r.mean()) for r in rev]))
    out["rescues_at_X"] = float(np.mean([float((r * d).mean()) for r, d in zip(resc, atd)]))
    out["reversals_at_X"] = float(np.mean([float((r * d).mean()) for r, d in zip(rev, atd)]))
    out["S"] = float(((k1[0].int() + k1[1].int() == 1) & k2[0] & k2[1]).float().mean())
    out["collision"] = out["rows"]["empty_A"] - out["rows"]["A_A"]
    out["gradient"] = gradients(S["nodes"][v], [tables_of(c) for c, _ in C])
    return out


def eligible(p: dict) -> bool:
    r = p["rows"]
    return bool(p["G"] >= G_MIN - EPS and r["A_A1"] >= ROW_MIN - EPS and r["empty_A"] >= ROW_MIN - EPS
                and p["rise"] is not None and all(x <= RISE_MAX + EPS for x in p["rise"].values()))


def precheck(S: dict) -> dict:
    """The pre-check on a set's tables: greedy (cutoff 0) and every cutoff in CUTOFFS, each with its eligibility."""
    g = precheck_at(S, 0.0)
    g["rise"] = {k: 0.0 for k in g["invalid"]}
    rows = [g] + [precheck_at(S, c, g["invalid"]) for c in CUTOFFS]
    for r in rows[1:]:
        r["eligible"] = eligible(r)
    rows[0]["eligible"] = None
    return {"rows": rows}


def choose(pre: dict) -> dict:
    """The choice of L and H from the pre-checks of the walkers ({walker: precheck}): the cutoffs eligible on every
    walker; among their pairs L < H, the one whose smallest increase (G and S on each walker) is largest, ties to the
    larger sum of the increases, then the lower L; one eligible cutoff: the single-cutoff case; none: stop."""
    by = {w: {r["cutoff"]: r for r in p["rows"][1:]} for w, p in pre.items()}
    common = [c for c in CUTOFFS if all(by[w][c]["eligible"] for w in by)]
    out = {"eligible": common, "pairs": []}
    if not common:
        return {**out, "case": "stop", "L": None, "H": None}
    if len(common) == 1:
        return {**out, "case": "single", "L": common[0], "H": None}
    for L, H in itertools.combinations(common, 2):
        inc = {f"{q}_{w}": by[w][H][q] - by[w][L][q] for w in by for q in ("G", "S")}
        out["pairs"].append({"L": L, "H": H, "increases": inc, "smallest": min(inc.values()), "sum": sum(inc.values())})
    best = sorted(out["pairs"], key=lambda x: (-x["smallest"], -x["sum"], x["L"]))[0]
    return {**out, "case": "pair", "L": best["L"], "H": best["H"], "smallest": best["smallest"],
            "limitation": best["smallest"] < INCREASE_MIN - EPS}


# ---------------------------------------------------------------- the pool job

@dataclasses.dataclass
class PoolConfig:
    walker_seeds: str = "0,1"
    hint_walker_fmt: str = "checkpoints/extrap/blrW_long_s{s}"
    step4_pool_fmt: str = "checkpoints/extrap/blrLpool_s{s}"
    run_fmt: str = "blrSpool_s{s}"
    out_dir: str = "checkpoints/extrap"
    pool_size: int = hl.POOL_SIZE
    pool_bs: int = 1024
    check_trees: int = 1000
    score_trees: int = 2000
    calib_trees: int = CALIB_TREES
    calib_seed: int = CALIB_SEED
    score_seed: int = hp.SCORE_SEED
    num_workers: int = 4
    device: str = "cuda"
    walker_bs: int = 64

    def seeds(self) -> list:
        return [int(s) for s in self.walker_seeds.split(",") if s.strip()]

    def validate(self) -> None:
        if not self.seeds():
            raise ValueError("--walker_seeds is required")
        if len({self.calib_seed, self.score_seed, EVAL_SEED}) < 3:
            raise ValueError(f"the calibration seed ({self.calib_seed}), the score seed ({self.score_seed}) and the "
                             f"checks' seed ({EVAL_SEED}) must differ")
        if self.pool_size < 1 or self.pool_bs < 1 or self.pool_size % self.pool_bs:
            raise ValueError(f"pool_size ({self.pool_size}) must be a positive multiple of pool_bs ({self.pool_bs})")


SET_KEYS = ("valid", "nodes", "g_ext", "g_atx", "f_ext", "f_atx", "share", "lead", "runner", "lead_low")
STEP4_KEYS = ("x", "valid", "nodes", "codes", "extra", "outside")


def reproduction(P: dict, step4_dir: str) -> dict:
    """The pool's step-4 fields against step 4's pool.pt: trees differing per field, and in all."""
    path = os.path.join(step4_dir, "pool.pt")
    if not os.path.exists(path):
        return {"available": False, "path": path}
    Q = torch.load(path, map_location="cpu", weights_only=False)
    if len(Q["x"]) != len(P["x"]):
        return {"available": True, "path": path, "size_differs": [len(Q["x"]), len(P["x"])], "differences": None,
                "exact": False}
    per, anyd = {}, torch.zeros(len(P["x"]), dtype=torch.bool)
    for k in STEP4_KEYS:
        a, b = P[k], Q[k].to(P[k].dtype)
        d = (a != b) if a.dim() == 1 else (a != b).flatten(1).any(1)
        per[k] = int(d.sum())
        anyd |= d
    codes = int((P["codes"] != Q["codes"].to(P["codes"].dtype)).sum())
    return {"available": True, "path": path, "trees_differing": per, "codes_differing": codes,
            "differences": int(anyd.sum()), "exact": bool(int(anyd.sum()) == 0), "step4_device": Q["meta"].get("device")}


def build_pools(cfg: PoolConfig) -> dict:
    """Per walker seed: pool.pt (step 4's trees with the two outcomes), sets.pt (the check, score and calibration
    trees' tables), result.json (the reproduction check, the pre-check); then the choice of L and H, printed."""
    cfg.validate()
    dev = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    amp = dev.type == "cuda"
    results = {}
    for s in cfg.seeds():
        rd = os.path.join(cfg.out_dir, cfg.run_fmt.format(s=s))
        rp = os.path.join(rd, "result.json")
        if os.path.exists(rp):
            print(f"{rd}: done ({rp})", flush=True)
            with open(rp) as f:
                results[s] = json.load(f)
            continue
        hwd = cfg.hint_walker_fmt.format(s=s)
        wm, n, iso, t, data, conf = hl.load_hint_walker(hwd, dev)
        edges, nt = t["edges"], data.num_targets
        t0 = time.time()
        loader = DataLoader(hd.EpisodeStream(s, cfg.pool_bs, 0, edges, nt, "deterministic"), batch_size=None,
                            num_workers=cfg.num_workers, prefetch_factor=4 if cfg.num_workers > 0 else None)
        it = iter(loader)
        parts = {}
        nb = cfg.pool_size // cfg.pool_bs
        for j in range(nb):
            b = next(it)
            wt = stoch_tables(wm, b, n, iso, amp, cfg.walker_bs, dev, offset=j * cfg.pool_bs)
            wt["x"] = b["x"].long()
            for k, x in wt.items():
                parts.setdefault(k, []).append(x)
            if (j + 1) % max(1, nb // 16) == 0 or j + 1 == nb:
                el = time.time() - t0
                print(f"pool s{s}: {(j + 1) * cfg.pool_bs:,} of {cfg.pool_size:,} trees, {el / 60:.1f} min", flush=True)
        P = {k: torch.cat(v) for k, v in parts.items()}
        minutes = (time.time() - t0) / 60
        sets = {}
        for key, seed, size in (("check", EVAL_SEED, cfg.check_trees), ("score", cfg.score_seed, cfg.score_trees),
                                ("calib", cfg.calib_seed, cfg.calib_trees)):
            tr = hd.episode_set(seed, size, edges, nt, "deterministic")
            st = stoch_tables(wm, tr, n, iso, amp, cfg.walker_bs, dev)
            sets[key] = {"seed": seed, "size": size, "x": tr["x"].long(), **{k: st[k] for k in SET_KEYS}}
        meta = {"run": cfg.run_fmt.format(s=s), "hint_walker": hwd, "init": conf["hint_walker"]["init"], "seed": s,
                "size": cfg.pool_size, "edges": edges, "num_targets": nt, "device": gpu, "minutes": minutes,
                "first_valid": float(P["valid"].float().mean()),
                "sets": {k: {"seed": x["seed"], "size": x["size"]} for k, x in sets.items()},
                "config": dataclasses.asdict(cfg)}
        os.makedirs(rd, exist_ok=True)
        torch.save({**P, "meta": meta}, os.path.join(rd, "pool.pt.tmp"))
        os.replace(os.path.join(rd, "pool.pt.tmp"), os.path.join(rd, "pool.pt"))
        torch.save(sets, os.path.join(rd, "sets.pt.tmp"))
        os.replace(os.path.join(rd, "sets.pt.tmp"), os.path.join(rd, "sets.pt"))
        res = {**{k: v for k, v in meta.items() if k != "config"},
               "reproduction": reproduction(P, cfg.step4_pool_fmt.format(s=s)),
               "precheck": precheck(sets["calib"]),
               "score_rows": precheck(sets["score"])}
        with open(os.path.join(rd, "config.json"), "w") as f:
            json.dump({"hint_stoch_pool": dataclasses.asdict(cfg), "device": gpu}, f, indent=1)
        with open(rp, "w") as f:
            json.dump(res, f, indent=1)
        results[s] = res
        print(f"{rd}: written ({cfg.pool_size:,} trees in {minutes:.1f} min on {gpu}; first walks valid "
              f"{meta['first_valid']:.4f}); reproduction: {res['reproduction'].get('differences')} trees differ", flush=True)
    print_precheck(results)
    return results


def print_precheck(results: dict) -> dict:
    """The pre-check's table per walker and the choice of L and H ({walker seed: a pool run's result.json})."""
    for s, r in sorted(results.items()):
        rep = r["reproduction"]
        print(f"\n**long s{s}** ({r['hint_walker']}; pool on {r['device']}; first walks valid {r['first_valid']:.4f}; "
              f"the calibration trees: {r['precheck']['rows'][0]['n']} valid, "
              f"{r['precheck']['rows'][0]['n_invalid_first']} invalid first walks). Reproduction against step 4's pool: "
              + (f"{rep['differences']} trees differ ({rep.get('trees_differing')}; codes differing "
                 f"{rep.get('codes_differing')}; step 4's pool on {rep.get('step4_device')})" if rep["available"]
                 else f"not available ({rep['path']})"))
        print("| cutoff | (empty, A1) / (A, A1) / (empty, A) / (A, A) | invalid per row (rise) | G | rescues (at X) | "
              "reversals (at X) | S | collision | coin fires per row | gradient favor A, J_old: match / mismatch / mix "
              "| J_new | eligible |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for p in r["precheck"]["rows"]:
            g = p["gradient"]
            gr = lambda o: " / ".join(  # noqa: E731
                "–" if g[o][k] is None else f"{g[o][k]:+.5f}" for k in ("match", "mismatch", "mix"))
            cl = "greedy" if p["cutoff"] == 0 else f"{p['cutoff']:.2f}"
            print(f"| {cl} | "
                  + " / ".join(_f(p["rows"][k], 4) for k in ROWS) + " | "
                  + " / ".join(f"{_f(p['invalid'][k], 4)} ({p['rise'][k]:+.4f})" for k in ROWS)
                  + f" | {p['G']:+.4f} | {_f(p['rescues'], 4)} ({_f(p['rescues_at_X'], 4)}) | "
                  f"{_f(p['reversals'], 4)} ({_f(p['reversals_at_X'], 4)}) | {_f(p['S'], 4)} | {p['collision']:+.4f} | "
                  + " / ".join(_f(p["fires"][k], 3) for k in ROWS) + f" | {gr('old')} | {gr('new')} | "
                  + ("–" if p["eligible"] is None else ("yes" if p["eligible"] else "no")) + " |")
    if len(results) < 2:
        return {}
    c = choose({s: r["precheck"] for s, r in results.items()})
    print(f"\n**Eligible on every walker:** {', '.join(f'{x:.2f}' for x in c['eligible']) or 'none'}")
    for x in c["pairs"]:
        print(f"- L {x['L']:.2f}, H {x['H']:.2f}: increases " + ", ".join(f"{k} {v:+.4f}" for k, v in x["increases"].items())
              + f"; smallest {x['smallest']:+.4f}, sum {x['sum']:+.4f}")
    if c["case"] == "pair":
        print(f"**The choice:** L = {c['L']:.2f}, H = {c['H']:.2f} (smallest increase {c['smallest']:+.4f}"
              + (f", below {INCREASE_MIN}: the limitation reported" if c["limitation"] else "") + ")")
    elif c["case"] == "single":
        print(f"**The choice:** one eligible cutoff, {c['L']:.2f}: the single-cutoff experiment")
    else:
        print("**The choice:** no eligible cutoff: the trade-off reported, no training")
    return c


def precheck_report(dirs: list) -> dict:
    results = {}
    for d in dirs:
        with open(os.path.join(d, "result.json")) as f:
            r = json.load(f)
        results[r["seed"]] = r
    return print_precheck(results)


# ---------------------------------------------------------------- a post-hoc check: a common best pair per failure

def no_common_optimum(S: dict, cutoff: float) -> dict:
    """Under one rule's two tables, on a set's valid trees, per kind of failure (R_i of a pair: its success under
    table i, keep on matched failures, revise on mismatched ones): the share of failures where no single pair of the
    49 reaches both max R_0 and max R_1 (a table with no successful pair has every pair at its max). Where it is 0,
    J_old and J_new share their optimum per failure. Also the share of failures in the loss (both tables with a
    successful pair) and the first share among those. And the share of failures where the rule policy reaches the
    per-failure maximum in both tables (rule, with the failures where it doesn't: rule_misses): (A, A1) on a match,
    (empty, A) on a mismatch, from names in the record and conditioned only on the match."""
    v = S["valid"]
    C = [c[v] for c, _ in rule_codes(S, cutoff)]
    out = {"cutoff": cutoff, "n": int(v.sum())}
    for kind, want, j in (("match", KEEP, pid(hd.A, hd.A1)), ("mismatch", REVISE, pid(hd.EMPTY, hd.A))):
        R = [c == want for c in C]
        mx = [r.any(1, keepdim=True) for r in R]
        common = ((R[0] == mx[0]) & (R[1] == mx[1])).any(1)
        both = mx[0][:, 0] & mx[1][:, 0]
        rule = (R[0][:, j] == mx[0][:, 0]) & (R[1][:, j] == mx[1][:, 0])
        out[kind] = {"share": float((~common).double().mean()), "in_loss": float(both.double().mean()),
                     "share_in_loss": float((~common & both).double().sum() / both.double().sum().clamp_min(1)),
                     "rule": float(rule.double().mean()), "rule_misses": int((~rule).sum())}
    return out


def optimum_check(dirs: list, cutoffs: str) -> dict:
    """The check per pool run, from pool.pt and sets.pt: greedy, then each cutoff, on the score trees and on the pool;
    written to optimum.json in the run (read back when present and complete) and printed. No training, no walker."""
    cuts = [0.0] + [float(x) for x in cutoffs.split(",")]
    res = {}
    for d in dirs:
        op = os.path.join(d, "optimum.json")
        if os.path.exists(op):
            with open(op) as f:
                r = json.load(f)
            if all("rule" in x[k] for xs in r["sets"].values() for x in xs for k in ("match", "mismatch")):
                res[d] = r
                continue                                 # else written before the rule policy's count: recomputed
        P = torch.load(os.path.join(d, "pool.pt"), map_location="cpu", weights_only=False)
        S = torch.load(os.path.join(d, "sets.pt"), map_location="cpu", weights_only=False)
        r = {"run": os.path.basename(d.rstrip("/")), "seed": P["meta"]["seed"], "cutoffs": cuts,
             "sets": {"score": [no_common_optimum(S["score"], c) for c in cuts],
                      "pool": [no_common_optimum(P, c) for c in cuts]}}
        with open(op + ".tmp", "w") as f:
            json.dump(r, f, indent=1)
        os.replace(op + ".tmp", op)
        res[d] = r
    print("| walker | trees | rule | valid | matched: no common best pair / in the loss / of those | mismatched: the same "
          "| the rule policy at the maximum of both tables: matched (misses) | mismatched (misses) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in res.values():
        for key, name in (("score", "score"), ("pool", "pool")):
            for x in r["sets"][key]:
                rule = "greedy" if x["cutoff"] == 0 else f"{x['cutoff']:.2f}"
                print(f"| long s{r['seed']} | {name} | {rule} | {x['n']:,} | "
                      + " | ".join(f"{x[k]['share']:.4f} / {x[k]['in_loss']:.4f} / {x[k]['share_in_loss']:.4f}"
                                   for k in ("match", "mismatch")) + " | "
                      + " | ".join(f"{x[k]['rule']:.4f} ({x[k]['rule_misses']:,})" for k in ("match", "mismatch"))
                      + " |")
    return res


# ---------------------------------------------------------------- the head sets

def labels_of(cutoffs: list) -> tuple:
    return ("L", "H") if len(cutoffs) == 2 else ("C",)


def headsets(labels: tuple) -> list:
    """(source, arm, merge, objective, label): the main cells per label, the controls per label, the greedy baselines."""
    main = [(v, "main", k, o, lab) for lab in labels for v in SOURCES for k in KINDS for o in OBJECTIVES]
    controls = [(v, a, "indep", "new", lab) for lab in labels for v in SOURCES for a in CONTROL_ARMS]
    greedy = [(v, "main", k, "greedy", None) for v in SOURCES for k in KINDS]
    return main + controls + greedy


def hs_name(k: tuple) -> str:
    v, a, kind, o, lab = k
    return f"{v}_{a}_{kind}_{o}" + (f"_{lab}" if lab else "")


def rule_of(k: tuple) -> str:
    return "greedy" if k[3] == "greedy" else k[4]


def initialize(heads: dict, head_seed: int, W: int, f0: dict, device) -> dict:
    """Step 4's initialization per arm (hint_indep.initialize): torch.manual_seed(head_seed), a HintHeads, W_f scaled
    on the step-0 batch with the arm's input; the shared head sets that head, the independent ones its twin."""
    wf = {}
    for v, a in hp.HEADSETS:
        torch.manual_seed(head_seed)
        h = hp.HintHeads(W).to(device)
        wf[hp.hs_name(v, a)] = hp.wf_scale(h, *hp.headset_input(f0, v, a, "r", "a"))
        for k, m in heads.items():
            if k[0] == v and k[1] == a:
                m.load_state_dict(h.state_dict() if k[2] == "shared" else hm.twin_state(h.state_dict()))
    return wf


def objective_two(lp: torch.Tensor, T0: torch.Tensor, T1: torch.Tensor, tmask: torch.Tensor, obj: str) -> tuple:
    """(J [B], ok [B]): J_old = log((R_0 + R_1) / 2) or J_new = (log R_0 + log R_1) / 2; ok where both tables have a
    successful pair (else J = 0)."""
    J0, ok0 = hl.objective(lp, T0, tmask)
    J1, ok1 = hl.objective(lp, T1, tmask)
    ok = ok0 & ok1
    J = torch.logaddexp(J0, J1) - math.log(2) if obj == "old" else (J0 + J1) / 2
    return torch.where(ok, J, torch.zeros_like(J)), ok


# ---------------------------------------------------------------- the scores under an execution rule

def leaves(pf: torch.Tensor, pd: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """[N, 4, 4] the retry's leaf probabilities per condition (pf, pd [N, 4, 7]) under one table [N, 7, 7, 4]."""
    return torch.einsum("ncf,ncd,nfdt->nct", pf, pd, T)


def accept(leaf: torch.Tensor) -> torch.Tensor:
    """[N, 4] keep (A2) on matched conditions, revise (B1 + B2) on mismatched ones."""
    m = torch.tensor(hfv.MATCH)
    return torch.where(m, leaf[..., hd.A2 - hd.A1], leaf[..., hd.B1 - hd.A1] + leaf[..., hd.B2 - hd.A1])


def onehot(c: int, like: torch.Tensor) -> torch.Tensor:
    x = torch.zeros_like(like)
    x[..., c] = 1
    return x


def rows_of(Ts: list, vis: torch.Tensor) -> dict:
    """The four rows, G, the collision cost and S on the trees vis, under a rule's tables Ts."""
    keep = lambda T, f, d: T[vis, f, d, hd.A2 - hd.A1]  # noqa: E731
    rev = lambda T, f, d: T[vis, f, d, hd.B1 - hd.A1] + T[vis, f, d, hd.B2 - hd.A1]  # noqa: E731
    r = {nm: float(torch.stack([(keep if w == KEEP else rev)(T, f, d) for T in Ts]).mean())
         for nm, (f, d, w) in ROWS.items()}
    k1 = [keep(T, hd.EMPTY, hd.A1) > 0.5 for T in Ts]
    k2 = [keep(T, hd.A, hd.A1) > 0.5 for T in Ts]
    S = float(((k1[0].int() + k1[-1].int() == 1) & k2[0] & k2[-1]).float().mean()) if len(Ts) == 2 else 0.0
    return {"rows": r, "G": r["A_A1"] - r["empty_A1"], "collision": r["empty_A"] - r["A_A"], "S": S}


def swap_test(P: torch.Tensor, Ts: list, vis: torch.Tensor) -> dict:
    """On each failed walk, the matched and the mismatched case (the same tree and A's type, the other required type)
    exchange their favorite distributions, each keeping its own avoid distribution: the loss of acceptance on each
    kind, and its fraction of the ideal conditional head's loss (the reference: favor A with avoid A1 on matches,
    empty with avoid A on mismatches; G and the collision cost under the rule)."""
    pf, pd = P[vis, :, 0], P[vis, :, 1]
    sw = pf[:, list(PARTNER)]
    m = torch.tensor(hfv.MATCH)
    lo = {"match": [], "mismatch": []}
    for T in Ts:
        a0, a1 = accept(leaves(pf, pd, T[vis])), accept(leaves(sw, pd, T[vis]))
        lo["match"].append(float((a0 - a1)[:, m].mean()))
        lo["mismatch"].append(float((a0 - a1)[:, ~m].mean()))
    rw = rows_of(Ts, vis)
    ref = {"match": rw["G"], "mismatch": rw["collision"]}
    loss = {k: float(np.mean(x)) for k, x in lo.items()}
    return {"loss": loss, "reference": ref,
            "fraction": {k: (loss[k] / ref[k] if abs(ref[k]) > EPS else None) for k in loss}}


def rule_scores(P: torch.Tensor, cls_e: torch.Tensor, cls_c: torch.Tensor, Ts: list, vis: torch.Tensor,
                n_invalid: int) -> dict:
    """One head set under one execution rule (its tables Ts, the tie outcomes averaged): the expected scores (invalid
    first walks as failures), the favorite off (set to empty, the disfavorite's distribution kept), the drops, rescues
    and reversals on matched failures, both argmax decodes, the match, the swap test."""
    pf, pd = P[:, :, 0], P[:, :, 1]
    off = onehot(hd.EMPTY, pf)
    L = [leaves(pf, pd, T) for T in Ts]
    Lo = [leaves(off, pd, T) for T in Ts]
    mean = lambda xs: torch.stack(xs).mean(0)  # noqa: E731
    ex, exo = hl.expected_scores(mean(L), vis, n_invalid), hl.expected_scores(mean(Lo), vis, n_invalid)
    ex["retries"] = float(hp.per_tree(mean(L))["retries"][vis].mean())
    m = torch.tensor(hfv.MATCH)
    R = torch.stack([x[vis][:, m, hd.A2 - hd.A1] for x in L])
    Ro = torch.stack([x[vis][:, m, hd.A2 - hd.A1] for x in Lo])
    ar = torch.arange(len(P))[:, None].expand(-1, 4)
    dec = lambda c: hl.expected_scores(  # noqa: E731
        mean([T[ar, c[..., 0], c[..., 1]] for T in Ts]), vis, n_invalid)
    out = {"expected": ex, "fav_off": exo, "drop_match": ex["match"] - exo["match"],
           "drop_overall": ex["overall"] - exo["overall"],
           "rescues": float((R - Ro).clamp_min(0).mean()), "reversals": float((Ro - R).clamp_min(0).mean()),
           "entries": dec(cls_e), "classes": dec(cls_c),
           "learned_match": bool(ex["match"] >= MATCH_LINE - EPS and ex["mismatch"] >= MATCH_LINE - EPS),
           "swap": swap_test(P, Ts, vis)}
    return out


@torch.no_grad()
def head_outputs(h, feats: list, v: str, arm: str, E: torch.Tensor) -> tuple:
    """(class probabilities [N, 4, 2, 7], the entries' argmax classes [N, 4, 2], the classes' argmax [N, 4, 2],
    visited [N]) on a set's features."""
    was = h.training
    h.eval()
    P, ce, cc, vis = [], [], [], []
    for bt, fe in feats:
        p, e, c = [], [], []
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, arm, r, a)
            lg, lp = hl.class_lp(h, o1, hs, E, bt, False)
            p.append(lp.double().exp())
            e.append(hp.hint_classes(lg, bt["nodes"])[0])
            c.append(lp.argmax(-1))
        P.append(torch.stack(p, 1).cpu())
        ce.append(torch.stack(e, 1).cpu())
        cc.append(torch.stack(c, 1).cpu())
        vis.append(fe["visited"].cpu())
    h.train(was)
    return torch.cat(P), torch.cat(ce), torch.cat(cc), torch.cat(vis).bool()


def set_tables(feats: list, keys: list) -> list:
    return [torch.cat([bt[k].cpu() for bt, _ in feats]).double() for k in keys]


def class_mass(P: torch.Tensor, vis: torch.Tensor) -> dict:
    """Each slot's mean class probabilities per condition (the visited trees)."""
    p = P[vis]
    return {slot: [{nm: float(p[:, c, s, i].mean()) for i, nm in enumerate(hd.CLASSES)} for c in range(4)]
            for s, slot in enumerate(("favorite", "disfavorite"))}


def fav_A(P: torch.Tensor, vis: torch.Tensor) -> dict:
    m = torch.tensor(hfv.MATCH)
    p = P[vis][:, :, 0, hd.A]
    return {"match": float(p[:, m].mean()), "mismatch": float(p[:, ~m].mean())}


# ---------------------------------------------------------------- training

@dataclasses.dataclass
class StochConfig:
    mode: str = "train"
    walker: str = ""
    c1: str = ""
    pool: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    seed: int = 0
    replicate: int = 0
    cutoffs: str = ""
    walker_step: int = 0
    c1_step: int = hp.C1_STEPS
    steps: int = 10000
    batch_size: int = 128
    lr: float = 1e-3
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    first_check: int = 100
    check_interval: int = 500
    probe_interval: int = 2000
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    eval_bs: int = 256

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    @property
    def head_seed(self) -> int:
        return self.seed + hl.REPLICATE_OFFSET * self.replicate

    def cutoff_values(self) -> list:
        return [float(x) for x in self.cutoffs.split(",") if x.strip()]

    def validate(self) -> None:
        if not self.walker or not self.c1 or not self.pool or not self.run_name:
            raise ValueError("--walker, --c1, --pool and --run_name are required")
        c = self.cutoff_values()
        if len(c) not in (1, 2) or any(not 0.5 < x <= 1 for x in c) or (len(c) == 2 and not c[0] < c[1]):
            raise ValueError(f"--cutoffs: one or two values in (0.5, 1], L < H; got {self.cutoffs!r}")
        if not 0 <= self.replicate < hl.REPLICATES:
            raise ValueError(f"replicate must be in 0 ... {hl.REPLICATES - 1}, got {self.replicate}")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval ({self.check_interval})")
        if self.probe_interval < 1 or self.probe_interval % self.check_interval:
            raise ValueError(f"probe_interval ({self.probe_interval}) must be a multiple of check_interval")
        if not 0 < self.first_check < self.check_interval:
            raise ValueError(f"first_check ({self.first_check}) must lie between 0 and check_interval")


def load_pool(cfg: StochConfig, edges: int, nt: int) -> tuple:
    P = torch.load(os.path.join(cfg.pool, "pool.pt"), map_location="cpu", weights_only=False)
    S = torch.load(os.path.join(cfg.pool, "sets.pt"), map_location="cpu", weights_only=False)
    m = P["meta"]
    if os.path.basename(m["init"].rstrip("/")) != os.path.basename(cfg.walker.rstrip("/")):
        raise ValueError(f"{cfg.pool}: its walker was initialized from {m['init']}, not {cfg.walker}")
    if m["seed"] != cfg.seed or m["edges"] != edges or m["num_targets"] != nt:
        raise ValueError(f"{cfg.pool}: seed {m['seed']}, edges {m['edges']}, targets {m['num_targets']}; "
                         f"this run has seed {cfg.seed}, edges {edges}, targets {nt}")
    if m["size"] % cfg.batch_size:
        raise ValueError(f"{cfg.pool}: its size {m['size']} must be a multiple of batch_size {cfg.batch_size}")
    return P, S


def train(cfg: StochConfig, stop_after: int = None) -> dict:
    """Train (or resume) one walker and head seed's head sets at L and H, with the greedy baselines; returns
    result.json's content. stop_after: save and return at this step (an interruption, in tests)."""
    cfg.validate()
    result_path = os.path.join(cfg.run_dir, "result.json")
    if os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    c1 = hp.load_c1(cfg.c1, model, cfg.walker, device, cfg.c1_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E = hp.name_embeddings(model)
    W = model.config.width
    P, SETS = load_pool(cfg, edges, nt)
    size = int(P["meta"]["size"])
    cuts = cfg.cutoff_values()
    labels = labels_of(cuts)
    cut = dict(zip(labels, cuts))
    HS = headsets(labels)
    NAMES = [hs_name(k) for k in HS]
    heads = {k: (hp.HintHeads(W) if k[2] == "shared" else hm.TwinHintHeads(W)).to(device) for k in HS}

    def optimizers():
        return {k: torch.optim.AdamW(hp.param_groups(h, cfg.weight_decay) if k[2] == "shared"
                                     else hm.groups(h, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
                for k, h in heads.items()}

    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    clipped = {k: 0 for k in NAMES}
    no_pair = {k: 0 for k in NAMES}
    sets = {}

    def pool_batch(bt: dict) -> dict:
        idx = bt.pop("index")
        if not bool((P["x"][idx] == bt["x"]).all()):
            raise ValueError("the pool's trees and the regenerated episodes differ")
        b = hl.relabel(bt, P["nodes"][idx], P["valid"][idx])
        b["table7"] = hl.tables7(P["codes"][idx])
        sub = {k: P[k][idx] for k in ("share", "lead_low", "g_ext", "f_ext", "g_atx", "f_atx")}
        for lab, c in cut.items():
            b[f"t_{lab}0"], b[f"t_{lab}1"] = rule_tables(sub, c)
        return b

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        opts = optimizers()
        for k, nm in zip(HS, NAMES):
            heads[k].load_state_dict(ck["heads"][nm])
            opts[k].load_state_dict(ck["optimizer"][nm])
        step, clipped, no_pair = ck["step"], ck["clipped"], ck["no_pair"]
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    else:
        idx = hl.pool_indices(cfg.head_seed, size, cfg.batch_size, 0)
        b0 = collate([hd.episode("train", cfg.seed, int(i), edges, nt, policy="deterministic", failure_only=True)
                      for i in idx])
        b0["index"] = torch.as_tensor(idx)
        b0 = {k: x.to(device) for k, x in pool_batch(b0).items()}
        f0 = hp.frozen_features(model, c1, b0, n, isolate, nt, amp, E, conds=False)
        wf = initialize(heads, cfg.head_seed, W, f0, device)
        opts = optimizers()
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
            json.dump({"hint_stoch": dataclasses.asdict(cfg), "head_seed": cfg.head_seed, "device": gpu,
                       "cutoffs": cut, "walker_step": wstep, "n_max": n, "wf_scale": wf, "headsets": NAMES,
                       "num_params": {nm: sum(p.numel() for p in heads[k].parameters()) for k, nm in zip(HS, NAMES)},
                       "pool": {"dir": cfg.pool, "size": size, "device": P["meta"]["device"],
                                "first_valid": P["meta"]["first_valid"], "hint_walker": P["meta"]["hint_walker"]}},
                      f, indent=1)
        open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name}: seed {cfg.seed}, replicate {cfg.replicate} (head seed {cfg.head_seed}), {len(HS)} head "
          f"sets on {gpu}; cutoffs " + ", ".join(f"{k} {v:.2f}" for k, v in cut.items())
          + f"; pool {cfg.pool} ({size:,} trees, built on {P['meta']['device']})", flush=True)

    def save():
        ck = {"heads": {nm: heads[k].state_dict() for k, nm in zip(HS, NAMES)},
              "optimizer": {nm: opts[k].state_dict() for k, nm in zip(HS, NAMES)}, "step": step,
              "clipped": clipped, "no_pair": no_pair, "config": dataclasses.asdict(cfg)}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def labeled(key: str):
        if key not in sets:
            st = SETS[key]
            tr = hd.episode_set(st["seed"], st["size"], edges, nt, "deterministic")
            if not torch.equal(tr["x"].long(), st["x"]):
                raise ValueError(f"the pool's {key} trees and the regenerated set differ")
            b = hl.relabel(tr, st["nodes"], st["valid"])
            b["table7"] = tables_of(st["g_ext"])
            for lab, c in cut.items():
                b[f"t_{lab}0"], b[f"t_{lab}1"] = rule_tables(st, c)
            keep = st["valid"]
            b = {k: v[keep] for k, v in b.items()}
            sets[key] = (hp.features_of_set(model, c1, b, n, isolate, nt, amp, E, cfg.eval_bs, device),
                         int((~keep).sum()))
        return sets[key]

    rule_keys = {"greedy": ["table7"], **{lab: [f"t_{lab}0", f"t_{lab}1"] for lab in labels}}

    def check(at: int):
        feats, ninv = labeled("check")
        Ts = {r: set_tables(feats, ks) for r, ks in rule_keys.items()}
        row = {"step": at, "check": {}, "clipped": {k: clipped[k] / max(1, at) for k in NAMES},
               "no_pair_train": dict(no_pair)}
        for k, nm in zip(HS, NAMES):
            Pk, ce, cc, vis = head_outputs(heads[k], feats, k[0], k[1], E)
            s = rule_scores(Pk, ce, cc, Ts[rule_of(k)], vis, ninv)
            row["check"][nm] = {"overall": s["expected"]["overall"], "match": s["expected"]["match"],
                                "mismatch": s["expected"]["mismatch"], "drop_match": s["drop_match"],
                                "fav_A": fav_A(Pk, vis)}
        if at % cfg.probe_interval == 0:
            row["probes"] = {nm: hi.probe_slim(hi.probes(heads[k], feats, k[0], E)) for k, nm in zip(HS, NAMES)
                             if k[1] == "main"}
        log(row)
        print(f"step {at}: " + "; ".join(f"{nm} {_f(s['overall'])} (match {_f(s['match'])}, drop {_f(s['drop_match'])})"
                                         for nm, s in row["check"].items() if "_main_" in nm), flush=True)

    if step == 0:
        check(0)
    stream = hl.PoolStream(cfg.seed, cfg.head_seed, cfg.batch_size, step, edges, nt, size)
    loader = DataLoader(stream, batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses = {k: [] for k in NAMES}
    times = []
    for h in heads.values():
        h.train()
    while step < cfg.steps:
        raw = next(it)
        t0 = time.time()
        bt = {k: x.to(device, non_blocking=True) for k, x in pool_batch(raw).items()}
        fe = hp.frozen_features(model, c1, bt, n, isolate, nt, amp, E, conds=False)
        vis = fe["visited"] & bt["walker_valid"]
        match = bt["r"] == bt["a"]
        for k, nm in zip(HS, NAMES):
            v, a, kind, o, lab = k
            h, opt = heads[k], opts[k]
            for g in opt.param_groups:
                g["lr"] = hl.lr_at(step, cfg)
            o1, hs = hp.headset_input(fe, v, a, "r", "a")
            _, lp = hl.class_lp(h, o1, hs, E, bt, False)
            tm = hp.target_mask(a, match)
            if o == "greedy":
                J, ok = hl.objective(lp, bt["table7"], tm)
            else:
                J, ok = objective_two(lp, bt[f"t_{lab}0"], bt[f"t_{lab}1"], tm, o)
            lab_ = (vis & ok).float()
            loss = -(J * lab_).sum() / lab_.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(h.parameters(), cfg.grad_clip)
            clipped[nm] += int(float(gn) > cfg.grad_clip)
            no_pair[nm] += int((vis & ~ok).sum())
            opt.step()
            losses[nm].append(loss.item())
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": {k: statistics.mean(x) for k, x in losses.items()},
                 "lr": hl.lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses = {k: [] for k in NAMES}
            times = []
        if step == cfg.first_check or step % cfg.check_interval == 0:
            check(step)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < cfg.steps:
            save()
            return {"interrupted_at": step}
    save()
    res = {"run": cfg.run_name, "kind": "stoch", "seed": cfg.seed, "replicate": cfg.replicate,
           "head_seed": cfg.head_seed, "walker": cfg.walker, "c1": cfg.c1, "pool": cfg.pool,
           "hint_walker": P["meta"]["hint_walker"], "pool_device": P["meta"]["device"], "device": gpu, "cutoffs": cut,
           "walker_step": wstep, "status": "completed", "end_step": step,
           "clipped": {k: clipped[k] / step for k in NAMES}, "no_pair_train": no_pair}
    feats, ninv = labeled("score")
    Ts = {r: set_tables(feats, ks) for r, ks in rule_keys.items()}
    vis_all = torch.cat([fe["visited"].cpu() for _, fe in feats]).bool()
    res["n_score"], res["n_invalid"] = int(vis_all.sum()), ninv
    res["rows"] = {r: rows_of(T, vis_all) for r, T in Ts.items()}
    res["eval"], res["classes"], res["probes_final"] = {}, {}, {}
    for k, nm in zip(HS, NAMES):
        Pk, ce, cc, vis = head_outputs(heads[k], feats, k[0], k[1], E)
        res["eval"][nm] = {r: rule_scores(Pk, ce, cc, T, vis, ninv) for r, T in Ts.items()}
        res["classes"][nm] = class_mass(Pk, vis)
        if k[1] == "main":
            res["probes_final"][nm] = hi.probes(heads[k], feats, k[0], E)
    res["identity"] = hp.set_checks(model, c1, feats, E)
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    res["checks"] = [{"step": r["step"], **r["check"]} for r in rows if "check" in r]
    res["probe_checks"] = [{"step": r["step"], **r["probes"]} for r in rows if "probes" in r]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the criterion, the predictions, the report

def meets(r: dict, nm: str, rule: str) -> bool:
    """The criterion's per-seed condition: expected overall >= LINE and the favorite-off drop on matched retries >= G / 2,
    G on the score trees under the rule."""
    e = r["eval"][nm][rule]
    return bool(e["expected"]["overall"] >= LINE - EPS and e["drop_match"] >= r["rows"][rule]["G"] / 2 - EPS)


def cells(labels: tuple) -> list:
    return [(v, k, o, lab) for lab in labels for v in SOURCES for k in KINDS for o in OBJECTIVES]


def cell_name(c: tuple) -> str:
    v, k, o, lab = c
    return hs_name((v, "main", k, o, lab))


READINGS = {(True, True): "both objectives pass: the added uncertainty alone suffices",
            (False, True): "only J_new passes: rewarding success on each tie outcome separately is what makes the "
                           "favorite learnable with a learned walker",
            (False, False): "neither passes: a favorite that decides about G of the matched retries is not enough, even "
                            "with the log moved",
            (True, False): "a pattern not listed: recorded and examined before it is read"}
L_AGAINST_H = {(False, True): "learnability depends on the size of the signal between L and H (not a threshold)",
               (True, True): "passes at both", (False, False): "passes at neither",
               (True, False): "a pattern not listed: recorded and examined before it is read"}


def compare(runs: list, pre: dict = None) -> dict:
    """The criterion per walker and cell, predictions 1-5, the readings, from the runs' result.json (and the pool runs'
    pre-checks, {walker seed: precheck}, for prediction 1)."""
    by = {}
    for r in runs:
        by.setdefault(r["seed"], []).append(r)
    labels = tuple(runs[0]["cutoffs"])
    top = labels[-1]
    crit = {}
    for w, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["replicate"])
        for c in cells(labels):
            ms = [meets(r, cell_name(c), c[3]) for r in rs]
            crit[(w, c)] = {"meets": ms, "count": sum(ms), "learned": sum(ms) >= SEEDS_NEEDED}
    walkers = sorted(by)
    L = lambda w, v, k, o, lab: crit[(w, (v, k, o, lab))]["learned"]  # noqa: E731
    P = {}
    if pre:
        ch = choose(pre)
        P["1_precheck"] = {"eligible": ch["eligible"],
                           "met": bool(len(ch["eligible"]) >= 2 and min(ch["eligible"]) > 0.75 + EPS)}
    else:
        P["1_precheck"] = {"eligible": None, "met": None}
    need = [("indep", "oracle"), ("indep", "c1"), ("shared", "oracle")]
    P["2_learnable_new_H"] = {"cells": {f"s{w} {v} {k}": L(w, v, k, "new", top) for w in walkers for k, v in need},
                              "shared_c1": {f"s{w}": L(w, "c1", "shared", "new", top) for w in walkers}}
    P["2_learnable_new_H"]["met"] = all(P["2_learnable_new_H"]["cells"].values())
    P["3_old_never"] = {"cells": {f"s{w} {v} {k} {lab}": L(w, v, k, "old", lab) for w in walkers for lab in labels
                                  for v in SOURCES for k in KINDS}}
    P["3_old_never"]["met"] = not any(P["3_old_never"]["cells"].values())
    t4 = {}
    for w in walkers:
        for v in SOURCES:
            rows_ = []
            for r in sorted(by[w], key=lambda r: r["replicate"]):
                a = r["eval"][hs_name((v, "main", "indep", "new", top))]["greedy"]
                b = r["eval"][hs_name((v, "main", "indep", "greedy", None))]["greedy"]
                gain = a["expected"]["match"] - b["expected"]["match"]
                off = a["fav_off"]["match"] - b["fav_off"]["match"]
                ov = a["expected"]["overall"] - b["expected"]["overall"]
                rows_.append({"replicate": r["replicate"], "gain_match": gain, "off_difference": off,
                              "gain_overall": ov, "holds": bool(gain >= TRANSFER_GAIN - EPS
                                                                and abs(off) <= TRANSFER_OFF + EPS
                                                                and ov <= TRANSFER_OVERALL + EPS)})
            t4[f"s{w} {v}"] = {"rows": rows_, "met": sum(x["holds"] for x in rows_) >= SEEDS_NEEDED}
    P["4_transfer"] = {"cells": t4, "met": all(x["met"] for x in t4.values())}
    p5 = []
    if 1 in by:
        for r in sorted(by[1], key=lambda r: r["replicate"]):
            sw = r["eval"][hs_name(("oracle", "main", "shared", "new", top))][top]["swap"]
            p5.append({"replicate": r["replicate"], "loss": sw["loss"]["mismatch"], "reference": sw["reference"]["mismatch"],
                       "holds": bool(sw["loss"]["mismatch"] >= SWAP_SHARE * sw["reference"]["mismatch"] - EPS)})
    P["5_conditioning"] = {"rows": p5, "met": (sum(x["holds"] for x in p5) >= SEEDS_NEEDED) if p5 else None}
    readings, lh = {}, {}
    for w in walkers:
        for v in SOURCES:
            for k in KINDS:
                for lab in labels:
                    readings[f"s{w} {v} {k} {lab}"] = READINGS[(L(w, v, k, "old", lab), L(w, v, k, "new", lab))]
                if len(labels) == 2:
                    for o in OBJECTIVES:
                        lh[f"s{w} {v} {k} {o}"] = L_AGAINST_H[(L(w, v, k, o, "L"), L(w, v, k, o, "H"))]
    devices = {r["run"]: r["device"] for r in runs}
    return {"criterion": {f"s{w} {cell_name(c)}": x for (w, c), x in crit.items()}, "predictions": P,
            "readings": readings, "L_against_H": lh, "devices": devices, "labels": labels}


def print_run(r: dict) -> None:
    labels = tuple(r["cutoffs"])
    rules = ("greedy",) + labels
    print(f"\n{r['run']}: walker s{r['seed']}, replicate {r['replicate']}, {r['end_step']} steps on {r['device']} (pool on "
          f"{r['pool_device']}); cutoffs " + ", ".join(f"{k} {v:.2f}" for k, v in r["cutoffs"].items())
          + "; the score trees: " + "; ".join(
              f"{q}: G {x['G']:+.4f}, S {x['S']:.4f}, collision {x['collision']:+.4f}" for q, x in r["rows"].items()))
    print("| head set | rule | expected overall | retries match / mismatch | drop: matched / overall | rescues / reversals "
          "| entries / classes overall | learned the match | swap loss match / mismatch (fraction) | meets | clipped |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, ev in r["eval"].items():
        for q in rules:
            e = ev[q]
            own = nm.endswith(f"_{q}") or (q == "greedy" and nm.endswith("_greedy"))
            read = own and "_main_" in nm and q != "greedy"
            sw = e["swap"]
            fr = lambda k: "–" if sw["fraction"][k] is None else f"{sw['fraction'][k]:.2f}"  # noqa: E731
            print(f"| {nm} | {q}{' (own)' if own else ''} | {_f(e['expected']['overall'])} | {_f(e['expected']['match'])} / "
                  f"{_f(e['expected']['mismatch'])} | {_f(e['drop_match'])} / {_f(e['drop_overall'])} | "
                  f"{_f(e['rescues'], 4)} / {_f(e['reversals'], 4)} | {_f(e['entries']['overall'])} / "
                  f"{_f(e['classes']['overall'])} | {'yes' if e['learned_match'] else 'no'} | "
                  f"{_f(sw['loss']['match'], 4)} ({fr('match')}) / {_f(sw['loss']['mismatch'], 4)} ({fr('mismatch')}) | "
                  + (("yes" if meets(r, nm, q) else "no") if read else "–")
                  + f" | {_f(r['clipped'][nm], 2)} |")


def report(dirs: list) -> dict:
    runs = []
    for d in dirs:
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            print(f"{d}: no result.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        return {}
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        print_run(r)
    pre = {}
    for r in runs:
        pr = os.path.join(r["pool"], "result.json")
        if os.path.exists(pr) and r["seed"] not in pre:
            with open(pr) as f:
                pre[r["seed"]] = json.load(f)["precheck"]
    c = compare(runs, pre if len(pre) >= 2 else None)
    P = c["predictions"]
    met = lambda x: "–" if x is None else ("met" if x else "missed")  # noqa: E731
    print("\n**Devices:** " + "; ".join(f"{k} {v}" for k, v in c["devices"].items()))
    print(f"\n**The criterion** (expected overall >= {LINE} and the favorite-off drop on matched retries >= G / 2 in the "
          f"same seed, in at least {SEEDS_NEEDED} of 3 seeds per walker; the cell's own cutoff):")
    for k, x in c["criterion"].items():
        print(f"- {k}: " + " / ".join("yes" if m else "no" for m in x["meets"])
              + f" ({x['count']}): {'learned' if x['learned'] else 'not learned'}")
    print(f"\n1. Pre-check: eligible {P['1_precheck']['eligible']} — {met(P['1_precheck']['met'])}")
    print("2. Under J_new at the higher cutoff, learned: " + ", ".join(
        f"{k} {'yes' if x else 'no'}" for k, x in P["2_learnable_new_H"]["cells"].items())
          + f" — {met(P['2_learnable_new_H']['met'])} (shared C1, not predicted: "
          + ", ".join(f"{k} {'yes' if x else 'no'}" for k, x in P["2_learnable_new_H"]["shared_c1"].items()) + ")")
    print("3. J_old learned in: " + (", ".join(k for k, x in P["3_old_never"]["cells"].items() if x) or "no cell")
          + f" — {met(P['3_old_never']['met'])}")
    print("4. Transfer to greedy execution (independent J_new at the higher cutoff against the greedy baseline; "
          "matched gain >= 0.01, favorite-off difference within 0.005, overall gain <= 0.01): " + "; ".join(
              f"{k}: " + ", ".join(f"r{x['replicate']} {x['gain_match']:+.4f} / {x['off_difference']:+.4f} / "
                                   f"{x['gain_overall']:+.4f}" for x in y["rows"]) + f" ({'met' if y['met'] else 'missed'})"
              for k, y in P["4_transfer"]["cells"].items()) + f" — {met(P['4_transfer']['met'])}")
    print("5. Swap loss on mismatched retries, shared J_new oracle, long s1, at the higher cutoff (>= half the "
          "reference): " + ", ".join(f"r{x['replicate']} {x['loss']:+.4f} of {x['reference']:+.4f}"
                                     for x in P["5_conditioning"]["rows"]) + f" — {met(P['5_conditioning']['met'])}")
    print("\n**The readings** (per walker, source, merge and cutoff):")
    for k, x in c["readings"].items():
        print(f"- {k}: {x}")
    if c["L_against_H"]:
        print("\n**L against H:**")
        for k, x in c["L_against_H"].items():
            print(f"- {k}: {x}")
    return c


# ---------------------------------------------------------------- the command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--precheck", nargs="+", default=None)
    p.add_argument("--optimum", nargs="+", default=None)
    seen = set()
    for C in (StochConfig, PoolConfig):
        for f in dataclasses.fields(C):
            if f.name in seen:
                continue
            seen.add(f.name)
            typ = {"int": int, "float": float}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            p.add_argument(f"--{f.name}", type=typ, default=None)
    return p.parse_args(argv)


def _cfg(C, a):
    return C(**{f.name: getattr(a, f.name) for f in dataclasses.fields(C) if getattr(a, f.name) is not None})


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    if a.precheck:
        precheck_report(a.precheck)
        return
    if a.optimum:
        optimum_check(a.optimum, a.cutoffs or "0.90,0.99")
        return
    if a.mode == "pool":
        build_pools(_cfg(PoolConfig, a))
        return
    train(_cfg(StochConfig, a))


if __name__ == "__main__":
    main(sys.argv[1:])
