"""The hintable walker, steps 2 and 3, the margin check (no training; looped_lm/extrap/README.md, "Hintable walker,
steps 2 and 3", the margin check, the readings set before results): is the stability failure a margin problem?

    python -m looped_lm.extrap.hint_margin RUN_DIR [RUN_DIR ...]          (the trained walkers' ckpt_latest.pt)
    python -m looped_lm.extrap.hint_margin --report RUN_DIR [RUN_DIR ...]

For each run, its final checkpoint on the gate's own sets (score_forests held-out forests, the pilot's score trees):
- at every fork in the stability measurement (hint_walker.analyze: a fork on the original query's greedy walk where a
  slot names a non-child), the reference variant's top share among the eligible children (its probabilities
  teacher-forced along the original's walk, renormalized over the eligible set), and whether the greedy choice
  flipped; stability binned by that share, with counts, and the fraction of all flips at forks below 0.7. Forks with
  one eligible child (share 1 by definition) are a separate row;
- step 3's keep cases (trees with a valid first walk): the deterministic keep (hints empty, A1) binned by the first
  walk's top share at X (the empty-hint walk: the reference of the match hints at X), where the failures left
  X > A > A2, and the fraction of failures below 0.7; the uniform keep beside it.
The stability and keep rates recomputed here are printed beside result.json's, as a check of the checkpoint.
Writes margins.json in each run directory.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from .data import isolation
from . import hint_data as hd
from . import hint_forest as hf
from .hint_walker import _split_row, build_model, gate_passes, retry, walk_check

BINS = ((0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.99), (0.99, 1.0 + 1e-9))
LOW, READ_LINE = 0.7, 0.8
ONE = "one eligible child"


def bin_name(lo: float, hi: float) -> str:
    return f"< {hi:g}" if lo == 0 else f"≥ {lo:g}" if hi > 1 else f"{lo:g}–{hi:g}"


def stability_rows(tok: list, starts, hints, dec: np.ndarray, tdec: np.ndarray, Ptf: np.ndarray) -> list:
    """(the reference's top share among eligible children, stable, the number of eligible children) at each fork of
    the stability measurement on one prompt (the same forks as hint_walker.analyze's)."""
    st = hf.structure(tok)
    rows = []
    for j in range(len(starts)):
        s, f, d = int(starts[j]), int(hints[j][0]), int(hints[j][1])
        qo = hf.VARIANTS * j
        for k, x, y in walk_check([int(v) for v in dec[qo]], s, st)["forks"]:
            rv = hf.ref_variant(st, x, f, d)
            if rv:
                el = hf.eligible(st, x, f, d)
                rows.append((_split_row(Ptf[qo + rv, k], el)[0], int(tdec[qo + rv, k]) == y, len(el)))
    return rows


def binned(rows: list, ok_key=1) -> dict:
    """rows: (share, ok, n eligible); the bins over forks with two or more eligible children, the one-child row, the
    fraction of failures below LOW (over all failures, the one-child row's included)."""
    out = {"bins": [], "n": len(rows), "rate": float(np.mean([r[ok_key] for r in rows])) if rows else None}
    multi = [r for r in rows if r[2] >= 2]
    for lo, hi in BINS:
        rs = [r for r in multi if lo <= r[0] < hi]
        out["bins"].append({"bin": bin_name(lo, hi), "n": len(rs), "fails": sum(not r[ok_key] for r in rs),
                            "rate": float(np.mean([r[ok_key] for r in rs])) if rs else None})
    one = [r for r in rows if r[2] < 2]
    out["one"] = {"n": len(one), "fails": sum(not r[ok_key] for r in one),
                  "rate": float(np.mean([r[ok_key] for r in one])) if one else None}
    fails = sum(not r[ok_key] for r in rows)
    low = sum(not r[ok_key] for r in multi if r[0] < LOW)
    out["fails"], out["fails_low"] = fails, low
    out["fails_low_frac"] = low / fails if fails else None
    return out


def stability_set(model, tok, qpos, starts, hints, n, iso, amp, bs, dev) -> dict:
    rows = []
    for i0, t, dec, tdec, _, ptf in gate_passes(model, tok, qpos, n, iso, amp, bs, dev, teacher_probs=True):
        for b in range(len(t)):
            rows += stability_rows(t[b].tolist(), starts[i0 + b].tolist(), hints[i0 + b].tolist(), dec[b], tdec[b], ptf[b])
    return binned(rows)


def keep_set(rows: list) -> dict:
    """Step 3's per-tree rows (hint_walker.retry with rows): the deterministic keep binned by the share at X."""
    out = binned([(r["share_x"], r["keep_deterministic"], 2) for r in rows])
    out["failed"] = {k: sum(r["failed"] == k for r in rows) for k in ("at X", "at A", "other")}
    out["keep_uniform"] = float(np.mean([r["keep_uniform"] for r in rows])) if rows else None
    out["keep_uniform_bins"] = binned([(r["share_x"], r["keep_uniform"], 2) for r in rows])["bins"]
    return out


def evaluate(run_dir: str, device: str = "cuda", eval_bs: int = 64) -> dict:
    out_path = os.path.join(run_dir, "margins.json")
    if os.path.exists(out_path):
        print(f"{run_dir}: done ({out_path})", flush=True)
        with open(out_path) as f:
            return json.load(f)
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
    edges, nt = t["edges"], data.num_targets
    fb = hf.forest_batch("eval", cfg["score_seed"], 0, cfg["score_forests"], edges, nt, n)
    trees = hd.episode_set(cfg["pilot_seed"], cfg["pilot_trees"], edges, nt, "deterministic")
    pg = hf.pilot_gate_set(trees, cfg["pilot_seed"])
    r3 = retry(model, trees, n, iso, amp, eval_bs, dev, rows=True)
    out = {"run": res["run"], "seed": res["seed"], "step": ck["step"],
           "forests": stability_set(model, fb["tok"], fb["qpos"][0], fb["starts"], fb["hints"], n, iso, amp, eval_bs, dev),
           "pilot": stability_set(model, pg["tok"], pg["qpos"], pg["starts"], pg["hints"], n, iso, amp, eval_bs, dev),
           "keep": keep_set(r3["rows"]),
           "result_json": {"stable_forests": res["gate_forests"]["stable"], "stable_pilot": res["gate_pilot"]["stable"],
                           "keep_deterministic": res["retry"]["keep_deterministic"],
                           "keep_uniform": res["retry"]["keep_uniform"]},
           "recomputed": {"keep_deterministic": r3["keep_deterministic"], "keep_uniform": r3["keep_uniform"]}}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{run_dir}: margins.json written", flush=True)
    return out


def _f(v) -> str:
    return "–" if v is None else f"{v:.3f}"


def _table(cols: list) -> None:
    """cols: [(name, binned)]: rows the bins, columns forks / rate / failures per set."""
    print("| top share | " + " | ".join(f"{name}: n / rate / failures" for name, _ in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for i, (lo, hi) in enumerate(BINS):
        print(f"| {bin_name(lo, hi)} | " + " | ".join(f"{b['bins'][i]['n']} / {_f(b['bins'][i]['rate'])} / "
                                                      f"{b['bins'][i]['fails']}" for _, b in cols) + " |")
    print(f"| {ONE} | " + " | ".join(f"{b['one']['n']} / {_f(b['one']['rate'])} / {b['one']['fails']}"
                                       for _, b in cols) + " |")
    print("| all | " + " | ".join(f"{b['n']} / {_f(b['rate'])} / {b['fails']}" for _, b in cols) + " |")


def _low(b: dict) -> str:
    fr = b["fails_low_frac"]
    return (f"{b['fails_low']} of {b['fails']} = {_f(fr)} "
            f"({'≥' if fr is not None and fr >= READ_LINE else '<'} {READ_LINE})")


def print_run(r: dict) -> None:
    c, rj = r["recomputed"], r["result_json"]
    print(f"\n{r['run']}: seed {r['seed']}, step {r['step']}. Stability recomputed {_f(r['forests']['rate'])} / "
          f"{_f(r['pilot']['rate'])} (result.json {_f(rj['stable_forests'])} / {_f(rj['stable_pilot'])}); keep "
          f"recomputed {_f(c['keep_deterministic'])} / {_f(c['keep_uniform'])} (result.json "
          f"{_f(rj['keep_deterministic'])} / {_f(rj['keep_uniform'])}).")
    print("\nStability by the reference's top share among eligible children:\n")
    _table([("held-out forests", r["forests"]), ("the pilot's trees", r["pilot"])])
    print(f"\n- flips at forks with top share < {LOW}: forests {_low(r['forests'])}; the pilot's trees {_low(r['pilot'])}")
    k = r["keep"]
    print("\nStep 3, the deterministic keep by the empty-hint walk's top share at X:\n")
    _table([("deterministic keep", k)])
    print(f"\n- keep failures at top share < {LOW}: {_low(k)}; where they left X > A > A₂: "
          + ", ".join(f"{a} {v}" for a, v in k["failed"].items()))
    print(f"- the uniform keep {_f(k['keep_uniform'])}; by bin " + ", ".join(
        f"{b['bin']} {_f(b['rate'])}" for b in k["keep_uniform_bins"]))


def report(run_dirs: list) -> list:
    runs = []
    for d in run_dirs:
        p = os.path.join(d, "margins.json")
        if not os.path.exists(p):
            print(f"{d}: no margins.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: r["run"])
    for r in runs:
        print_run(r)
    if runs:
        print(f"\n**The readings' line** (≥ {READ_LINE} of flips at top share < {LOW}: a margin problem), the "
              "fraction (forests / the pilot's trees / step 3's keep failures) and stability (forests / the pilot's "
              "trees):")
        for r in runs:
            print(f"- {r['run']}: {_f(r['forests']['fails_low_frac'])} / {_f(r['pilot']['fails_low_frac'])} / "
                  f"{_f(r['keep']['fails_low_frac'])}; stability {_f(r['forests']['rate'])} / {_f(r['pilot']['rate'])}")
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*")
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval_bs", type=int, default=64)
    a = p.parse_args(argv)
    if a.report:
        report(a.report)
        return
    if not a.runs:
        p.error("give one or more run directories, or --report")
    for d in a.runs:
        evaluate(d, a.device, a.eval_bs)
    report(a.runs)


if __name__ == "__main__":
    main(sys.argv[1:])
