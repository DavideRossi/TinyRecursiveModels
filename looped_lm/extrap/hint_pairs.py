"""The hintable walker, the 49 hint pairs (no training; looped_lm/extrap/README.md, "Hintable walker, steps 2 and
3", the long runs and the 49 hint pairs): does some hint pair revise the walker's first attempt?

    python -m looped_lm.extrap.hint_pairs RUN_DIR [RUN_DIR ...]          (each run's ckpt_latest.pt, its final step)
    python -m looped_lm.extrap.hint_pairs --report RUN_DIR [RUN_DIR ...]

For each run, its final checkpoint on the pilot's score trees (the run's pilot_seed and pilot_trees, as step 3): the
first attempt is the walker's greedy walk from X with empty hints (hint_walker.first_attempt: its choices define A,
A1; B, A2, B1, B2 follow). Then the greedy retry from X for each of the 49 pairs (favorite, disfavorite) over the
classes empty, A, B, A1, A2, B1, B2 (a name that is never a child, X or one outside the tree, maps to empty), each
classified by whole path (keep X > A > A2, revise X > B > B1 or B2, halted; hint_walker.classify). Of a tree's 12
failures, the 4 on a match accept keep and the 8 on a mismatch accept revise; an invalid first walk fails all 12.
- (a) the fraction of failures for which some pair gives an acceptable retry (on a match, some pair keeps; on a
  mismatch, some pair revises);
- (b) the best fixed policy: the pair for match cases that keeps most often and the pair for mismatch cases that
  revises most often, with their rate ((4 keep + 8 revise) / 12, over trees) and overall success ((4 first walk
  valid + 4 keep + 4 revise) / 16, as step 3's); also chosen on the even trees and scored on the odd ones; the
  intended pairs (empty, A1) and (empty, A), step 3's deterministic column, as a check.
The queries go 16 to a prompt (each sees the prompt and itself; the last query ends at slot 570, as in training).
Writes pairs.json in each run directory.

    python -m looped_lm.extrap.hint_pairs --restricted RUN_DIR [RUN_DIR ...]   (pairs_restricted.json)

The restricted best policies (README, "Choosing step 4's walkers"): the same decodes, the best fixed policy over
pairs whose favorite and disfavorite are both in {empty, A, A1} (the names of the failed walk; 9 pairs per kind) and
in {empty, A, A1, A2} (16), chosen exactly over all trees and on the even trees (scored on the odd); the 49 pairs'
mean keep and revise rates are written too. The report applies the rule per seed: the long walker (a run resumed
with --resume_from) if its {empty, A, A1} best rate is >= 0.98, else main's, else the seed is left out; step 4 needs
at least two qualifying seeds.

    python -m looped_lm.extrap.hint_pairs --outcomes RUN_DIR [RUN_DIR ...]   (pairs_outcomes.json; GPU)
    python -m looped_lm.extrap.hint_pairs --signal RUN_DIR [RUN_DIR ...]     (signal.json; CPU, from pairs_outcomes)

Step 4's signal (docs/Shared_merge_discussion.md, section 4): --outcomes saves each tree's path class (k keep, r revise,
o other; None for an invalid first walk) under the 49 pairs (the same decodes as pairs.json) and, as a variant, under
the 15 more pairs with an outside class O (one fixed name absent from the prompt per tree; 64 pairs over 8 classes).
--signal: at two head states, per failure, R = sum_f,d P_f P_d T[f, d] (T: the retry acceptable, keep on a match and
revise on a mismatch), the slope (R_A - R_empty) / R (R >= 1e-6) and the logit gradient p_A (R_A / R - 1) (float64,
R > 0; R = 0 counted): step 0, both slots uniform over the 2,049 entries; the avoid-only state, the disfavorite on A1
(0.84) on matches and on A (0.87) on mismatches, the favorite on A at 1/2049, the rest on empty. Under the harness
mapping (a name never a child is empty); in the variant the empty class's mass goes to O but for the empty entry and X
(2 of 2,043). Matched failures by class (stable, rescue, neither, other: (empty, A1) and (A, A1) keep or not), mismatched
ones (blocked: (empty, A) revises and (A, A) doesn't; unblocked; neither), the uniform walker's table at the same
states for scale.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from ..dataset_generation.vocab import NODE_POOL
from .data import isolation
from .retention_data import FIRST_NODE
from . import hint_data as hd
from . import hint_forest as hf
from .hint_walker import LINE, build_model, classify, first_attempt, greedy_walks

CLASSES = ("empty", "A", "B", "A1", "A2", "B1", "B2")
PAIRS = [(f, d) for f in CLASSES for d in CLASSES]
INTENDED = {"match": ("empty", "A1"), "mismatch": ("empty", "A")}
RESTRICTED = {"empty, A, A1": ("empty", "A", "A1"), "empty, A, A1, A2": ("empty", "A", "A1", "A2")}
RULE_SET = "empty, A, A1"
CLASSES8 = CLASSES + ("O",)
EXTRA_PAIRS = [(f, d) for f in CLASSES8 for d in CLASSES8 if "O" in (f, d)]
OUTSIDE_SEED = 31337
ENTRIES = 2049                                            # the 2,048 names and the learned empty
EMPTY_CLASS = ENTRIES - 6                                 # the entries the harness maps to empty (X among them)
EMPTY_IN_VARIANT = 2                                      # the empty entry and X; the other 2,041 names go to O
DIS_SHARP = {"match": ("A1", 0.84), "mismatch": ("A", 0.87)}
R_MIN = 1e-6
STATES = ("step0", "avoid_only")
MAPPINGS = ("harness", "outside")
SIGNAL_RATIO, CHECK_RATIO = 10.0, 47.0
SEEDS_NEEDED = 2
CHUNK = hf.STARTS * hf.VARIANTS


def pair_name(p) -> str:
    return f"favor {p[0]}, avoid {p[1]}"


def pair_queries(lab: dict, x: int) -> list:
    """The 49 queries [s, f, d] of one tree (an invalid first walk: 49 empty queries, unscored)."""
    tok = lambda c: hf.HINT_EMPTY if lab is None or c == "empty" else lab[c]  # noqa: E731
    return [[x, tok(f), tok(d)] for f, d in PAIRS]


def pair_walks(model, prompt, queries: torch.Tensor, n, iso, amp, bs, dev) -> np.ndarray:
    """[N, 49, n] greedy decodes, CHUNK queries to a prompt."""
    return np.concatenate([greedy_walks(model, prompt, queries[:, i:i + CHUNK], n, iso, amp, bs, dev)
                           for i in range(0, queries.shape[1], CHUNK)], 1)


def tables(labels: list, sts: list, dec: np.ndarray) -> tuple:
    """(keep [N, 49], revise [N, 49], valid [N]) as floats."""
    N = len(labels)
    keep, rev = np.zeros((N, len(PAIRS))), np.zeros((N, len(PAIRS)))
    for i, lab in enumerate(labels):
        if lab is None:
            continue
        for j in range(len(PAIRS)):
            c = classify(dec[i, j].tolist(), lab, sts[i])
            keep[i, j], rev[i, j] = c == "keep", c == "revise"
    return keep, rev, np.array([lab is not None for lab in labels], dtype=float)


def policy(keep: np.ndarray, rev: np.ndarray, valid: np.ndarray, pm: int, px: int) -> dict:
    k, r = keep[:, pm], rev[:, px]
    return {"match": pair_name(PAIRS[pm]), "mismatch": pair_name(PAIRS[px]), "keep": float(k.mean()),
            "revise": float(r.mean()), "rate": float(((4 * k + 8 * r) / 12).mean()),
            "overall": float(((4 * valid + 4 * k + 4 * r) / 16).mean())}


def best_policies(keep: np.ndarray, rev: np.ndarray, valid: np.ndarray, idx: list = None) -> tuple:
    """(the best fixed policy over all trees, the one chosen on the even trees scored on the odd), over the pairs
    idx (default all 49; ties to the first in PAIRS order)."""
    idx = list(range(len(PAIRS))) if idx is None else idx
    pick = lambda t: idx[int(t[:, idx].mean(0).argmax())]  # noqa: E731
    ev, od = slice(0, None, 2), slice(1, None, 2)
    return (policy(keep, rev, valid, pick(keep), pick(rev)),
            policy(keep[od], rev[od], valid[od], pick(keep[ev]), pick(rev[ev])))


def restricted_index(classes: tuple) -> list:
    return [j for j, (f, d) in enumerate(PAIRS) if f in classes and d in classes]


def summarize(keep: np.ndarray, rev: np.ndarray, valid: np.ndarray) -> dict:
    any_k, any_r = keep.max(1), rev.max(1)
    best, held = best_policies(keep, rev, valid)
    top = lambda t: [{"pair": pair_name(PAIRS[j]), "rate": float(t.mean(0)[j])}  # noqa: E731
                     for j in np.argsort(-t.mean(0), kind="stable")[:5]]
    return {"n": len(valid), "first_valid": float(valid.mean()),
            "some_pair": {"match": float(any_k.mean()), "mismatch": float(any_r.mean()),
                          "rate": float(((4 * any_k + 8 * any_r) / 12).mean())},
            "best": best, "best_held_out": held,
            "intended": policy(keep, rev, valid, PAIRS.index(INTENDED["match"]), PAIRS.index(INTENDED["mismatch"])),
            "top_match": top(keep), "top_mismatch": top(rev)}


def restricted(keep: np.ndarray, rev: np.ndarray, valid: np.ndarray) -> dict:
    """The restricted best policies and the 49 pairs' mean rates."""
    out = {"pairs": [pair_name(p) for p in PAIRS], "keep": keep.mean(0).tolist(), "revise": rev.mean(0).tolist(),
           "unrestricted": best_policies(keep, rev, valid)[0], "restricted": {}}
    for name, classes in RESTRICTED.items():
        best, held = best_policies(keep, rev, valid, restricted_index(classes))
        out["restricted"][name] = {"best": best, "best_held_out": held}
    return out


def outside_name(st: dict, i: int) -> int:
    """Tree i's outside name: a node name absent from its prompt, fixed by i."""
    pool = [t for t in range(FIRST_NODE, FIRST_NODE + NODE_POOL) if t not in st["nodes"]]
    return int(pool[int(np.random.default_rng(OUTSIDE_SEED + i).integers(len(pool)))])


def extra_queries(lab: dict, x: int, o: int) -> list:
    """The 15 queries with the outside class (an invalid first walk: empty queries, unscored)."""
    tok = lambda c: o if c == "O" else (hf.HINT_EMPTY if lab is None or c == "empty" else lab[c])  # noqa: E731
    return [[x, tok(f), tok(d)] if lab is not None else [x, hf.HINT_EMPTY, hf.HINT_EMPTY] for f, d in EXTRA_PAIRS]


def decode_raw(run_dir: str, device: str, eval_bs: int, outside: bool = False) -> dict:
    """The first attempt and the greedy retries of a run's final checkpoint on the pilot's trees: {labels, sts, dec
    [N, 49, n], dec_extra [N, 15, n] or None, outside names, conf, res, step}."""
    ckpt_path = os.path.join(run_dir, "ckpt_latest.pt")
    for p in (os.path.join(run_dir, "config.json"), os.path.join(run_dir, "result.json"), ckpt_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: missing (a completed hint_walker run is needed)")
    with open(os.path.join(run_dir, "config.json")) as f:
        conf = json.load(f)
    with open(os.path.join(run_dir, "result.json")) as f:
        res = json.load(f)
    cfg = conf["hint_walker"]
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    if ck["step"] != cfg["steps"] or ck["step"] != res["end_step"]:
        raise ValueError(f"{ckpt_path}: step {ck['step']}, the run's final step is {res['end_step']}")
    model, t, data, n, _ = build_model(cfg["init"], dev, cfg["seed"], conf["walker_step"])
    model.load_state_dict(ck["model"])
    model.eval()
    iso = isolation(t) == "targets"
    trees = hd.episode_set(cfg["pilot_seed"], cfg["pilot_trees"], t["edges"], data.num_targets, "deterministic")
    prompt, sts, labels, _ = first_attempt(model, trees, n, iso, amp, eval_bs, dev)
    q = torch.tensor([pair_queries(lab, int(trees["x"][i])) for i, lab in enumerate(labels)])
    dec = pair_walks(model, prompt, q, n, iso, amp, eval_bs, dev)
    out = {"labels": labels, "sts": sts, "dec": dec, "dec_extra": None, "outside": None, "conf": conf, "res": res,
           "step": ck["step"]}
    if outside:
        out["outside"] = [outside_name(sts[i], i) for i in range(len(labels))]
        qx = torch.tensor([extra_queries(lab, int(trees["x"][i]), out["outside"][i]) for i, lab in enumerate(labels)])
        out["dec_extra"] = pair_walks(model, prompt, qx, n, iso, amp, eval_bs, dev)
    return out


def decode(run_dir: str, device: str, eval_bs: int) -> tuple:
    """(the tables (keep, revise, valid), the run's config, result and checkpoint step) from its final checkpoint."""
    d = decode_raw(run_dir, device, eval_bs)
    return tables(d["labels"], d["sts"], d["dec"]), d["conf"], d["res"], d["step"]


def evaluate(run_dir: str, device: str = "cuda", eval_bs: int = 64) -> dict:
    out_path = os.path.join(run_dir, "pairs.json")
    if os.path.exists(out_path):
        print(f"{run_dir}: done ({out_path})", flush=True)
        with open(out_path) as f:
            return json.load(f)
    tabs, conf, res, step = decode(run_dir, device, eval_bs)
    out = {"run": res["run"], "seed": res["seed"], "step": step, "gate_passes": res["gate_passes"],
           **summarize(*tabs),
           "result_json": {"deterministic": res["retry"]["deterministic"], "first_valid": res["retry"]["first_valid"]}}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{run_dir}: pairs.json written", flush=True)
    return out


def is_long(run_dir: str) -> bool:
    """A long walker: a hint_walker run resumed from another's final checkpoint (its config's resume_from)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        return bool(json.load(f)["hint_walker"].get("resume_from"))


def evaluate_restricted(run_dir: str, device: str = "cuda", eval_bs: int = 64) -> dict:
    """pairs_restricted.json: the restricted best policies, with pairs.json's best beside the recomputed one."""
    out_path = os.path.join(run_dir, "pairs_restricted.json")
    if os.path.exists(out_path):
        print(f"{run_dir}: done ({out_path})", flush=True)
        with open(out_path) as f:
            return json.load(f)
    tabs, conf, res, step = decode(run_dir, device, eval_bs)
    pj = os.path.join(run_dir, "pairs.json")
    prev = None
    if os.path.exists(pj):
        with open(pj) as f:
            prev = json.load(f)["best"]
    out = {"run": res["run"], "seed": res["seed"], "step": step, "long": bool(conf["hint_walker"].get("resume_from")),
           "n": len(tabs[2]), **restricted(*tabs), "pairs_json_best": prev}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{run_dir}: pairs_restricted.json written", flush=True)
    return out


def codes(labels: list, sts: list, dec: np.ndarray) -> list:
    """Per tree, the path class of each decode as a string (k keep, r revise, o other); None for an invalid first walk."""
    ch = {"keep": "k", "revise": "r", "other": "o"}
    return [None if lab is None else "".join(ch[classify(dec[i, j].tolist(), lab, sts[i])] for j in range(dec.shape[1]))
            for i, lab in enumerate(labels)]


def tables_of(cs: list, n_pairs: int) -> tuple:
    """(keep, revise, valid) as in tables(), from the codes."""
    keep, rev = np.zeros((len(cs), n_pairs)), np.zeros((len(cs), n_pairs))
    for i, c in enumerate(cs):
        if c is not None:
            keep[i] = [x == "k" for x in c]
            rev[i] = [x == "r" for x in c]
    return keep, rev, np.array([c is not None for c in cs], dtype=float)


def evaluate_outcomes(run_dir: str, device: str = "cuda", eval_bs: int = 64) -> dict:
    """pairs_outcomes.json: the 49 pairs' path classes per tree, the 64-pair variant, and a check against pairs.json and
    pairs_restricted.json."""
    out_path = os.path.join(run_dir, "pairs_outcomes.json")
    if os.path.exists(out_path):
        print(f"{run_dir}: done ({out_path})", flush=True)
        with open(out_path) as f:
            return json.load(f)
    d = decode_raw(run_dir, device, eval_bs, outside=True)
    c49 = codes(d["labels"], d["sts"], d["dec"])
    cx = codes(d["labels"], d["sts"], d["dec_extra"])
    order = {p: j for j, p in enumerate(PAIRS)}
    xo = {p: j for j, p in enumerate(EXTRA_PAIRS)}
    p64 = [(f, d_) for f in CLASSES8 for d_ in CLASSES8]
    c64 = [None if a is None else "".join(a[order[p]] if p in order else b[xo[p]] for p in p64) for a, b in zip(c49, cx)]
    keep, rev, valid = tables_of(c49, len(PAIRS))
    check = {"best_rate": best_policies(keep, rev, valid)[0]["rate"]}
    for name, key in (("pairs.json", "best"), ("pairs_restricted.json", None)):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            with open(p) as f:
                prev = json.load(f)
            if key:
                check["pairs_json_best_rate"] = prev[key]["rate"]
            else:
                check["max_diff_vs_restricted"] = float(max(np.abs(keep.mean(0) - prev["keep"]).max(),
                                                            np.abs(rev.mean(0) - prev["revise"]).max()))
    out = {"run": d["res"]["run"], "seed": d["res"]["seed"], "step": d["step"],
           "long": bool(d["conf"]["hint_walker"].get("resume_from")), "n": len(c49), "classes": list(CLASSES),
           "pairs": [pair_name(p) for p in PAIRS], "codes": c49,
           "outside": {"classes": list(CLASSES8), "pairs": [pair_name(p) for p in p64], "codes": c64,
                       "tokens": d["outside"]}, "check": check}
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"{run_dir}: pairs_outcomes.json written", flush=True)
    return out


def head_state(state: str, kind: str, slot: int, n_classes: int = 7) -> np.ndarray:
    """A slot's class probabilities at a head state (STATES), under the harness mapping (7 classes) or with the
    outside class (8: the empty class's mass but 2 of 2,043 parts on O)."""
    p = np.zeros(7)
    if state == "step0":
        p[1:] = 1 / ENTRIES
        p[0] = EMPTY_CLASS / ENTRIES
    elif slot == 0:
        p[hd.A] = 1 / ENTRIES
        p[0] = 1 - p[hd.A]
    else:
        c, v = DIS_SHARP[kind]
        p[CLASSES.index(c)] = v
        p[0] = 1 - v
    if n_classes == 7:
        return p
    e = p[0]
    return np.concatenate([[e * EMPTY_IN_VARIANT / EMPTY_CLASS], p[1:], [e * (EMPTY_CLASS - EMPTY_IN_VARIANT) / EMPTY_CLASS]])


def favor_A(T: np.ndarray, pf: np.ndarray, pd: np.ndarray) -> dict:
    """R, R_A, R_empty, the slope (R >= 1e-6) and the logit gradient for favoring A (R > 0) on one failure; T [C, C]
    the retry's success per (favorite, disfavorite) class."""
    T, pf, pd = (np.asarray(x, dtype=np.float64) for x in (T, pf, pd))
    Rf = T @ pd
    R = float(pf @ Rf)
    return {"R": R, "R_A": float(Rf[hd.A]), "R_empty": float(Rf[0]),
            "slope": float((Rf[hd.A] - Rf[0]) / R) if R >= R_MIN else None,
            "grad": float(pf[hd.A] * (Rf[hd.A] / R - 1)) if R > 0 else None}


def uniform_tables(n_classes: int = 7) -> dict:
    """The uniform walker's retry success per kind [C, C] (the outside class acts as empty)."""
    t = hd.retry_table("uniform")
    out = {"match": t[:, :, hd.A2 - hd.A1], "mismatch": (t[:, :, hd.B1 - hd.A1] + t[:, :, hd.B2 - hd.A1]) / 2}
    if n_classes == 8:
        for k, m in out.items():
            m = np.concatenate([m, m[:, :1]], 1)
            out[k] = np.concatenate([m, m[:1]], 0)
    return out


def failure_classes(T: np.ndarray, kind: str) -> str:
    ix = CLASSES.index
    if kind == "match":
        a, b = T[0, ix("A1")] > 0, T[ix("A"), ix("A1")] > 0
        return {(True, True): "stable", (False, True): "rescue", (False, False): "neither", (True, False): "other"}[(a, b)]
    a, b = T[0, ix("A")] > 0, T[ix("A"), ix("A")] > 0
    return "neither" if not a else ("unblocked" if b else "blocked")


def signal(o: dict) -> dict:
    """Step 4's signal from a run's pairs_outcomes.json, per head state and mapping."""
    out = {"run": o["run"], "seed": o["seed"], "step": o["step"], "long": o["long"], "n": o["n"], "states": {}}
    for mapping in MAPPINGS:
        cs = o["codes"] if mapping == "harness" else o["outside"]["codes"]
        C = 7 if mapping == "harness" else 8
        uni = uniform_tables(C)
        for state in STATES:
            res = {}
            for kind, acc in (("match", "k"), ("mismatch", "r")):
                pf, pd = head_state(state, kind, 0, C), head_state(state, kind, 1, C)
                rows, cls, flips = [], [], []
                for c in cs:
                    T = np.zeros((C, C)) if c is None else np.array([x == acc for x in c], dtype=float).reshape(C, C)
                    rows.append(favor_A(T, pf, pd))
                    cls.append("invalid" if c is None else failure_classes(T, kind))
                    flips.append(c is not None and T[0, 0] > 0)
                mean = lambda xs: float(np.mean(xs)) if xs else None  # noqa: E731
                g = [r["grad"] for r in rows if r["grad"] is not None]
                sl = [r["slope"] for r in rows if r["slope"] is not None]
                u = favor_A(uni[kind], pf, pd)
                k = {"n": len(rows), "n_R_zero": sum(r["R"] <= 0 for r in rows),
                     "n_R_small": sum(r["R"] < R_MIN for r in rows), "grad": mean(g), "slope": mean(sl),
                     "uniform": u, "ratio": (mean(g) / u["grad"]) if g and u["grad"] else None,
                     "empty_retry_succeeds": mean(flips), "classes": {}}
                for name in sorted(set(cls)):
                    sel = [r for r, x in zip(rows, cls) if x == name]
                    k["classes"][name] = {"fraction": len(sel) / len(rows),
                                          "grad": mean([r["grad"] for r in sel if r["grad"] is not None]),
                                          "slope": mean([r["slope"] for r in sel if r["slope"] is not None])}
                res[kind] = k
            out["states"][f"{state}/{mapping}"] = res
    return out


def evaluate_signal(run_dir: str) -> dict:
    p = os.path.join(run_dir, "pairs_outcomes.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p}: missing (hint_pairs --outcomes first)")
    with open(p) as f:
        out = signal(json.load(f))
    with open(os.path.join(run_dir, "signal.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def signal_read(r: dict) -> bool:
    """The walkers step 4 uses (README, the rule): the long walkers on s0 and s1."""
    return r["long"] and r["seed"] in (0, 1)


def report_signal(sigs: list) -> dict:
    sigs = sorted(sigs, key=lambda r: (r["seed"], r["long"]))
    print("\n| walker | state / mapping | matched: logit gradient (× the uniform walker's) | slope | rescue / stable / "
          "neither / other | R = 0 | mismatched: logit gradient | blocked / unblocked / neither | empty retry revises |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sigs:
        for key, x in r["states"].items():
            m, mm = x["match"], x["mismatch"]
            fr = lambda k, names: " / ".join(_f(k["classes"].get(n, {}).get("fraction", 0.0)) for n in names)  # noqa: E731
            print(f"| {r['run']}{' (read)' if signal_read(r) else ''} | {key} | {_g(m['grad'])} ({_g(m['ratio'])}×) | "
                  f"{_g(m['slope'])} | {fr(m, ('rescue', 'stable', 'neither', 'other'))} | {m['n_R_zero']} | "
                  f"{_g(mm['grad'])} | {fr(mm, ('blocked', 'unblocked', 'neither'))} | {_f(mm['empty_retry_succeeds'])} |")
    read = [r for r in sigs if signal_read(r)]
    pred = {"step0_matched_ge_10x": all((r["states"]["step0/harness"]["match"]["ratio"] or 0) >= SIGNAL_RATIO for r in read),
            "check_avoid_only_ge_47x": all((r["states"]["avoid_only/harness"]["match"]["ratio"] or 0) >= CHECK_RATIO
                                           for r in read)}
    if read:
        print(f"\n**Step 4's signal** (read: {', '.join(r['run'] for r in read)}; the harness mapping):")
        for r in read:
            print(f"- {r['run']}: matched logit gradient at step 0 {_g(r['states']['step0/harness']['match']['ratio'])}× "
                  f"the uniform walker's (≥ {SIGNAL_RATIO:g}); at the avoid-only state "
                  f"{_g(r['states']['avoid_only/harness']['match']['ratio'])}× (the check, ≥ {CHECK_RATIO:g})")
        print(f"- the prediction (step 0, ≥ {SIGNAL_RATIO:g}×): {'met' if pred['step0_matched_ge_10x'] else 'missed'}; "
              f"the check (avoid-only, ≥ {CHECK_RATIO:g}×): {'holds' if pred['check_avoid_only_ge_47x'] else 'fails'}")
    return pred


def _g(x) -> str:
    return "–" if x is None else (f"{x:.3g}" if x != 0 and (abs(x) < 0.01 or abs(x) >= 1000) else f"{x:.3f}")


def choose(runs: list) -> dict:
    """The rule per seed: the long walker if its restricted best rate is >= LINE, else main's, else none."""
    by_seed = {}
    for r in runs:
        by_seed.setdefault(r["seed"], {})["long" if r["long"] else "main"] = r
    ok = lambda r: r is not None and r["restricted"][RULE_SET]["best"]["rate"] >= LINE - 1e-9  # noqa: E731
    pick = {}
    for s, rs in sorted(by_seed.items()):
        pick[s] = next((rs[k]["run"] for k in ("long", "main") if ok(rs.get(k))), None)
    n = sum(v is not None for v in pick.values())
    return {"walkers": pick, "qualifying": n, "step4": n >= SEEDS_NEEDED,
            "complete": all(set(rs) == {"long", "main"} for rs in by_seed.values())}


def report_restricted(run_dirs: list) -> list:
    runs = []
    for d in run_dirs:
        p = os.path.join(d, "pairs_restricted.json")
        if os.path.exists(p):
            with open(p) as f:
                runs.append({**json.load(f), "long": is_long(d)})                  # from the config, the source of truth
    if not runs:
        return runs
    runs.sort(key=lambda r: (r["seed"], r["long"]))
    for r in runs:
        print(f"\n{r['run']} (restricted): seed {r['seed']}, step {r['step']}{', long' if r['long'] else ''}, {r['n']} trees")
        for name, x in r["restricted"].items():
            print(f"- {{{name}}}: {_pol(x['best'])}; held out {_f(x['best_held_out']['rate'])}")
        u, pj = r["unrestricted"], r["pairs_json_best"]
        print(f"- all 49, recomputed: {_pol(u)}" + (f" (pairs.json: rate {_f(pj['rate'])})" if pj else ""))
    print(f"\n| run | step | {{{RULE_SET}}}: keep / revise; rate (≥ {LINE}) | held out | {{empty, A, A1, A2}}: rate | held out | all 49 recomputed (pairs.json) |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        a, b = r["restricted"][RULE_SET], r["restricted"]["empty, A, A1, A2"]
        pj = r["pairs_json_best"]
        print(f"| {r['run']} | {r['step']:,} | {_f(a['best']['keep'])} / {_f(a['best']['revise'])}; {_f(a['best']['rate'])} "
              f"| {_f(a['best_held_out']['rate'])} | {_f(b['best']['rate'])} | {_f(b['best_held_out']['rate'])} "
              f"| {_f(r['unrestricted']['rate'])} ({_f(pj['rate']) if pj else '–'}) |")
    c = choose(runs)
    print(f"\n**The rule** ({{{RULE_SET}}}, ≥ {LINE}; long walker first):"
          + ("" if c["complete"] else " (some seed lacks its main or long run)"))
    for s, w in c["walkers"].items():
        print(f"- seed {s}: {w or 'left out'}")
    print(f"- {c['qualifying']} qualifying seed(s): " + ("step 4 goes ahead (at least two must pass)" if c["step4"]
                                                         else "fewer than two, the learned-walker line stops"))
    return runs


def _f(v) -> str:
    return "–" if v is None else f"{v:.3f}"


def _pol(p: dict) -> str:
    return (f"match: {p['match']} (keep {_f(p['keep'])}); mismatch: {p['mismatch']} (revise {_f(p['revise'])}); "
            f"rate {_f(p['rate'])}, overall {_f(p['overall'])}")


def print_run(r: dict) -> None:
    sp = r["some_pair"]
    print(f"\n{r['run']}: seed {r['seed']}, step {r['step']}, the gate {'passes' if r['gate_passes'] else 'fails'}; "
          f"{r['n']} trees, first walks valid {_f(r['first_valid'])}.")
    print(f"- (a) some pair acceptable: {_f(sp['rate'])} of failures (match {_f(sp['match'])}, mismatch "
          f"{_f(sp['mismatch'])})")
    print(f"- (b) the best fixed policy: {_pol(r['best'])}")
    print(f"- chosen on even trees, scored on odd: {_pol(r['best_held_out'])}")
    print(f"- the intended pairs: {_pol(r['intended'])} (step 3's deterministic column in result.json "
          f"{_f(r['result_json']['deterministic'])})")
    for k in ("top_match", "top_mismatch"):
        print(f"- top 5, {'keep on a match' if k == 'top_match' else 'revise on a mismatch'}: "
              + "; ".join(f"{x['pair']} {_f(x['rate'])}" for x in r[k]))


def report(run_dirs: list) -> list:
    runs = []
    for d in run_dirs:
        p = os.path.join(d, "pairs.json")
        if not os.path.exists(p):
            print(f"{d}: no pairs.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: r["run"])
    for r in runs:
        print_run(r)
    if runs:
        print(f"\n| run | step | gate | (a) some pair | (b) best fixed policy: rate (≥ {LINE}) / overall | held out | intended |")
        print("|---|---|---|---|---|---|---|")
        for r in runs:
            b = r["best"]
            print(f"| {r['run']} | {r['step']:,} | {'passes' if r['gate_passes'] else 'fails'} | {_f(r['some_pair']['rate'])} "
                  f"| {_f(b['rate'])} / {_f(b['overall'])} | {_f(r['best_held_out']['rate'])} | {_f(r['intended']['rate'])} |")
    report_restricted(run_dirs)
    sigs = []
    for d in run_dirs:
        p = os.path.join(d, "signal.json")
        if os.path.exists(p):
            with open(p) as f:
                sigs.append(json.load(f))
    if sigs:
        report_signal(sigs)
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*")
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--restricted", nargs="+", default=None)
    p.add_argument("--outcomes", nargs="+", default=None)
    p.add_argument("--signal", nargs="+", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval_bs", type=int, default=64)
    a = p.parse_args(argv)
    if a.report:
        report(a.report)
        return
    if a.outcomes:
        for d in a.outcomes:
            evaluate_outcomes(d, a.device, a.eval_bs)
        return
    if a.signal:
        report_signal([evaluate_signal(d) for d in a.signal])
        return
    if a.restricted:
        for d in a.restricted:
            evaluate_restricted(d, a.device, a.eval_bs)
        report_restricted(a.restricted)
        return
    if not a.runs:
        p.error("give one or more run directories, or --report")
    for d in a.runs:
        evaluate(d, a.device, a.eval_bs)
    report(a.runs)


if __name__ == "__main__":
    main(sys.argv[1:])
