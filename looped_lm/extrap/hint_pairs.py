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
from .hint_walker import LINE, build_model, classify, first_attempt, greedy_walks

CLASSES = ("empty", "A", "B", "A1", "A2", "B1", "B2")
PAIRS = [(f, d) for f in CLASSES for d in CLASSES]
INTENDED = {"match": ("empty", "A1"), "mismatch": ("empty", "A")}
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


def summarize(keep: np.ndarray, rev: np.ndarray, valid: np.ndarray) -> dict:
    any_k, any_r = keep.max(1), rev.max(1)
    pm, px = int(keep.mean(0).argmax()), int(rev.mean(0).argmax())
    ev, od = slice(0, None, 2), slice(1, None, 2)
    pm_e, px_e = int(keep[ev].mean(0).argmax()), int(rev[ev].mean(0).argmax())
    top = lambda t: [{"pair": pair_name(PAIRS[j]), "rate": float(t.mean(0)[j])}  # noqa: E731
                     for j in np.argsort(-t.mean(0), kind="stable")[:5]]
    return {"n": len(valid), "first_valid": float(valid.mean()),
            "some_pair": {"match": float(any_k.mean()), "mismatch": float(any_r.mean()),
                          "rate": float(((4 * any_k + 8 * any_r) / 12).mean())},
            "best": policy(keep, rev, valid, pm, px),
            "best_held_out": policy(keep[od], rev[od], valid[od], pm_e, px_e),
            "intended": policy(keep, rev, valid, PAIRS.index(INTENDED["match"]), PAIRS.index(INTENDED["mismatch"])),
            "top_match": top(keep), "top_mismatch": top(rev)}


def evaluate(run_dir: str, device: str = "cuda", eval_bs: int = 64) -> dict:
    out_path = os.path.join(run_dir, "pairs.json")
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
    trees = hd.episode_set(cfg["pilot_seed"], cfg["pilot_trees"], t["edges"], data.num_targets, "deterministic")
    prompt, sts, labels, _ = first_attempt(model, trees, n, iso, amp, eval_bs, dev)
    q = torch.tensor([pair_queries(lab, int(trees["x"][i])) for i, lab in enumerate(labels)])
    dec = pair_walks(model, prompt, q, n, iso, amp, eval_bs, dev)
    out = {"run": res["run"], "seed": res["seed"], "step": ck["step"], "gate_passes": res["gate_passes"],
           **summarize(*tables(labels, sts, dec)),
           "result_json": {"deterministic": res["retry"]["deterministic"], "first_valid": res["retry"]["first_valid"]}}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{run_dir}: pairs.json written", flush=True)
    return out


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
