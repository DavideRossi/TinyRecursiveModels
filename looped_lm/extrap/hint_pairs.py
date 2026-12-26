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
RESTRICTED = {"empty, A, A1": ("empty", "A", "A1"), "empty, A, A1, A2": ("empty", "A", "A1", "A2")}
RULE_SET = "empty, A, A1"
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


def decode(run_dir: str, device: str, eval_bs: int) -> tuple:
    """(the tables (keep, revise, valid), the run's config, result and checkpoint step) from its final checkpoint."""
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
    return tables(labels, sts, dec), conf, res, ck["step"]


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
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*")
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--restricted", nargs="+", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval_bs", type=int, default=64)
    a = p.parse_args(argv)
    if a.report:
        report(a.report)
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
