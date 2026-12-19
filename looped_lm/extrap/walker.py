"""Stage A's gate: the walker's per-hop accuracy and halting outcome (docs/Bounded_Latent_Reasoning_plan.md,
stage A; README.md, "Bounded latent reasoning, stage A: the walker"). No training.

    python -m looped_lm.extrap.walker --runs RUN_DIR [RUN_DIR ...] --out PATH [--depths 1,2,3,4]
        [--samples 2000] [--n_max 0] [--ckpt latest] [--eval_seed 12345] [--device cuda] [--bs 256]
    python -m looped_lm.extrap.walker --out PATH --report

The runs: proposal runs (train_extrap --proposal: "Q: x try c ?", the walk from the named child c to
the target t or to ⊥, which "⊥ > ⊥" holds) with the hard handoff. The held-out sets: data.eval_set
per walk depth h (split eval, stream h; --eval_seed, by default EVAL_SEED, the stage checks' seed,
whose first check_samples samples they read; another seed gives a set they never saw), each side
drawn with probability 1/2 per query.
Query 0 makes the gate; all queries are reported alongside. The decoded node at iteration k: the
argmax of head(h_k) over the node tokens and ⊥ (frozen.walk_ids), the token the hard handoff hands on.

Per-hop accuracy: the true node handed over at every iteration (teacher forcing); iteration k should
decode walk[k - 1]: k = 1 reads c from the prompt, k = 2 ... h + 1 are the h hops (the last one into
t or ⊥), k = h + 2 the confirmation, t > t on the success side and ⊥ > ⊥ on the failure side. With
the hard handoff an iteration's input is the handed node alone (the context and the injection are
fixed), so this is also the accuracy of each hop of the model's own walk where the hop before was
right. The cells: (h, k) for k = 1 ... h + 1, pooled over the sides; k = h + 2 split into its two
hops (t > t, ⊥ > ⊥). Later iterations are reported, not gated.

Halting, on the model's own walk to n_max (the run's largest training count; also at 4 n_max): stop
at the first k >= 2 whose decoded node equals iteration k - 1's; the outcome is success if that node
is a listed target, failure if it is ⊥, unresolved otherwise ("other": another fixed point) or with
no fixed point by n_max ("none"). Correct: stopped on the walk's terminal, the true target on the
success side and ⊥ on the failure side (a repeated wrong target is a success outcome, but wrong).
With ⊥ terminal by rule (the fallback): decoding ⊥ ends the walk at once, as failure.

The gate, set before results, per run: every hop cell >= 0.98, and halting correct >= 0.98 on each
side at each h. Fallback, also set before results: if every cell passes but some ⊥ > ⊥ cells, the run
passes with ⊥ terminal by rule, provided halting under that rule is >= 0.98 on each side at each h
(no retraining). The gate holds if every run passes (with the fallback, it says so).

Writes the JSON (rewritten after each run; "complete": false until the last) and prints the tables
with each run's curriculum (result.json's stages); --report prints them again from the JSON.
"""
import argparse
import json
import os
import sys

import torch

from ..dataset_generation.vocab import DEAD_END
from .cot import listed_targets
from .data import EVAL_SEED, attention_mask, eval_set, isolation, n_range
from .frozen import frozen_readout, walk_ids
from .grid import frozen_handoff, load_run

GATE = 0.98
EPS = 1e-9
DEPTHS = (1, 2, 3, 4)
SUCCESS, FAILURE, OTHER, NONE = range(4)
OUTCOMES = ("success", "failure", "other", "none")
SIDES = ("success", "failure")


@torch.no_grad()
def walk_decode(model, batch: dict, n: int, device, amp: bool, isolate, teacher: bool = False,
                bs: int = 256) -> torch.Tensor:
    """[N, Q, n]: the decoded token (walk_ids, ⊥ included) after every iteration k = 1 ... n, on the
    model's own walk, or with teacher the true node handed over at every iteration."""
    was = model.training
    model.eval()
    wids = walk_ids(model.config.vocab_size, device, True)
    out = []
    for i in range(0, len(batch["tokens"]), bs):
        tok, pos, walk = (batch[x][i:i + bs].to(device) for x in ("tokens", "pos", "walk"))
        dec = []

        def readout(k, h):
            dec.append(wids[model.head(h)[..., wids].float().argmax(-1)])  # as frozen.handoff_vector
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            frozen_readout(model, tok, pos, n, readout, attention_mask(tok, isolate), "hard",
                           walk if teacher else None, dead_end=True)
        out.append(torch.stack(dec, -1).cpu())
    model.train(was)
    return torch.cat(out)


def halt_outcome(dec: torch.Tensor, targets: torch.Tensor, dead_terminal: bool = False) -> tuple:
    """(outcome [N] (SUCCESS, FAILURE, OTHER, NONE), node [N], stop [N]) of decoded walks dec [N, n]
    with the listed targets [N, T] (module docstring). stop: the iteration it stopped at, 0 if none
    (node is then the last decoded). dead_terminal: ⊥ decoded at any k ends the walk at once."""
    N, n = dec.shape
    stop_at = torch.zeros(N, n, dtype=torch.bool, device=dec.device)
    stop_at[:, 1:] = dec[:, 1:] == dec[:, :-1]
    if dead_terminal:
        stop_at |= dec == DEAD_END
    any_ = stop_at.any(1)
    first = stop_at.int().argmax(1)
    stop = torch.where(any_, first + 1, torch.zeros_like(first))
    node = torch.where(any_, dec.gather(1, first[:, None])[:, 0], dec[:, -1])
    listed = (node[:, None] == targets).any(1)
    outcome = torch.where(~any_, NONE, torch.where(node == DEAD_END, FAILURE, torch.where(listed, SUCCESS, OTHER)))
    return outcome, node, stop


def _rate(x: torch.Tensor):
    return float(x.float().mean()) if len(x) else None


def halting_summary(dec: torch.Tensor, targets: torch.Tensor, terminal: torch.Tensor, success: torch.Tensor,
                    dead_terminal: bool = False) -> dict:
    """Per side: n, correct (stopped on the terminal), the outcomes' fractions, wrong target (a success
    outcome on another node), the mean stopping iteration over the stopped."""
    outcome, node, stop = halt_outcome(dec, targets, dead_terminal)
    correct = (stop > 0) & (node == terminal)
    out = {}
    for side, m in (("success", success), ("failure", ~success)):
        out[side] = {"n": int(m.sum()), "correct": _rate(correct[m]),
                     "outcomes": {name: _rate(outcome[m] == j) for j, name in enumerate(OUTCOMES)},
                     "wrong_target": _rate((outcome[m] == SUCCESS) & (node[m] != terminal[m])),
                     "mean_stop": float(stop[m][stop[m] > 0].float().mean()) if bool((stop[m] > 0).any()) else None}
    return out


def depth_summary(tf: torch.Tensor, own: torch.Tensor, walk: torch.Tensor, success: torch.Tensor,
                  terminal: torch.Tensor, targets: torch.Tensor, h: int, n_max: int) -> dict:
    """One depth, the rows of one selection of queries: tf [N, n_tf] and own [N, n_long] decoded
    (teacher-forced, own walk), walk [N, P], success [N] bool, terminal [N], targets [N, T]."""
    P = walk.shape[1]
    want = walk[:, [min(k, P - 1) for k in range(tf.shape[1])]]  # iteration k + 1 decodes walk[k]
    ok = tf == want
    hop = {"pooled": [_rate(ok[:, k]) for k in range(tf.shape[1])],
           "success": [_rate(ok[success, k]) for k in range(tf.shape[1])],
           "failure": [_rate(ok[~success, k]) for k in range(tf.shape[1])]}
    cells = {f"k{k}": hop["pooled"][k - 1] for k in range(1, h + 2)}
    cells.update({"t > t": hop["success"][h + 1], "⊥ > ⊥": hop["failure"][h + 1]})
    return {"n": len(tf), "hop": hop, "cells": cells,
            "halt": halting_summary(own[:, :n_max], targets, terminal, success),
            "halt_long": halting_summary(own, targets, terminal, success),
            "halt_rule": halting_summary(own[:, :n_max], targets, terminal, success, dead_terminal=True)}


def walker_set(model, batch: dict, h: int, n_max: int, n_long: int, device, amp: bool, isolate, num_targets: int,
               bs: int = 256) -> dict:
    """One depth's held-out set: {"q0": the first query, "all": every query} (depth_summary)."""
    if h + 2 > n_max or n_long < n_max:
        raise ValueError(f"h = {h}: n_max = {n_max} must be >= h + 2 (the confirmation), n_long >= n_max")
    tf = walk_decode(model, batch, n_max, device, amp, isolate, teacher=True, bs=bs)    # [N, Q, n_max]
    own = walk_decode(model, batch, n_long, device, amp, isolate, bs=bs)                # [N, Q, n_long]
    walk, success, terminal = batch["walk"], batch["outcome"].bool(), batch["target"]
    targets = listed_targets(batch["tokens"], num_targets)                              # [N, T]
    N, Q = success.shape
    out = {"q0": depth_summary(tf[:, 0], own[:, 0], walk[:, 0], success[:, 0], terminal[:, 0], targets, h, n_max)}
    flat = lambda x: x.reshape(N * Q, *x.shape[2:])  # noqa: E731
    out["all"] = depth_summary(flat(tf), flat(own), flat(walk), flat(success), flat(terminal),
                               targets.repeat_interleave(Q, 0), h, n_max)
    return out


def run_gate(r: dict) -> dict:
    """The gate of one run (module docstring), on query 0: the failing cells and halting entries, the
    lowest values, and the case: pass | fallback (passes with ⊥ terminal by rule) | fail."""
    cells, halt, rule = {}, {}, {}
    for h, x in r["depths"].items():
        q = x["q0"]
        cells.update({f"h{h} {c}": v for c, v in q["cells"].items()})
        for side in SIDES:
            halt[f"h{h} {side}"] = q["halt"][side]["correct"]
            rule[f"h{h} {side}"] = q["halt_rule"][side]["correct"]
    low = lambda d: {k: v for k, v in d.items() if v is None or v < GATE - EPS}  # noqa: E731
    bad_cells, bad_halt, bad_rule = low(cells), low(halt), low(rule)
    if not bad_cells and not bad_halt:
        case = "pass"
    elif bad_cells and all(k.endswith("⊥ > ⊥") for k in bad_cells) and not bad_rule:
        case = "fallback"
    else:
        case = "fail"
    return {"case": case, "failing_cells": bad_cells, "failing_halt": bad_halt, "failing_halt_rule": bad_rule,
            "min_cell": min(v for v in cells.values() if v is not None),
            "min_halt": min(v for v in halt.values() if v is not None),
            "min_halt_rule": min(v for v in rule.values() if v is not None)}


def overall(runs: list) -> dict:
    """The gate over the runs: holds if every run passes (with the fallback in some: says so)."""
    cases = [r["gate"]["case"] for r in runs]
    passed = sum(c != "fail" for c in cases)
    if passed == len(cases) and "fallback" in cases:
        verdict = "holds with the fallback (⊥ terminal by rule)"
    elif passed == len(cases):
        verdict = "holds"
    else:
        verdict = "doesn't hold"
    return {"verdict": verdict, "passed": passed, "runs": len(cases), "cases": cases}


def curriculum(run_dir: str):
    """result.json's status, end step and stages (stage, max depth, start, end, reason), or None."""
    path = os.path.join(run_dir, "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        res = json.load(f)
    return {"status": res["status"], "end_step": res["end_step"], "stages_passed": res["stages_passed"],
            "stages": [{k: e.get(k) for k in ("stage", "max_depth", "start_step", "end_step", "reason", "check",
                                              "extended_from", "check_passed")}
                       for e in res["stages"]]}


def walker_run(run_dir: str, device, depths=DEPTHS, samples: int = 2000, n_max: int = 0, ckpt: str = "latest",
               bs: int = 256, eval_seed: int = EVAL_SEED) -> dict:
    model, t, data, ck = load_run(run_dir, ckpt, device)
    if not t.get("proposal") or frozen_handoff(t) != "hard" or not t.get("absorbing_dead_end"):
        raise ValueError(f"{run_dir}: walker reads proposal runs with the hard handoff and absorbing_dead_end")
    d_train = max(int(x) for x in t["stages"].split(","))
    n_max = n_max or n_range(d_train, t["n_ratio"], t.get("n_offset", 0))[1]
    amp = torch.device(device).type == "cuda"
    out = {"run": run_dir, "step": ck.get("step"), "ckpt": ckpt, "samples": samples, "eval_seed": eval_seed,
           "n_max": n_max,
           "n_long": 4 * n_max, "curriculum": curriculum(run_dir), "depths": {}}
    for h in depths:
        batch = eval_set(data, h, samples, eval_seed)
        out["depths"][str(h)] = walker_set(model, batch, h, n_max, 4 * n_max, device, amp, isolation(t),
                                           data.num_targets, bs)
    out["gate"] = run_gate(out)
    return out


def _f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def print_run(r: dict) -> None:
    name = os.path.basename(r["run"].rstrip("/"))
    seed = r.get("eval_seed", EVAL_SEED)
    print(f"## {name} (step {r['step']}, {r['ckpt']}; {r['samples']} samples per depth, split eval seed {seed}"
          f"{' (the stage checks read its first samples)' if seed == EVAL_SEED else ' (never read by the stage checks)'}"
          f"; n_max {r['n_max']}, long {r['n_long']})\n")
    c = r.get("curriculum")
    if c is None:
        print("curriculum: no result.json\n")
    else:
        print(f"curriculum: {c['status']} at step {c['end_step']}, {c['stages_passed']} of {len(c['stages'])} "
              f"stages passed")
        for e in c["stages"]:
            ext = (f" (passed at step {e['extended_from']}, then a fixed extension; last check {_f(e.get('check'))})"
                   if e.get("extended_from") is not None else "")
            print(f"- stage {e['stage']} (h <= {e['max_depth']}): steps {e['start_step']} – {e['end_step']}, "
                  f"{e['reason']}{ext}")
        print()
    print("per-hop accuracy, query 0 (the true node handed over): k = 1 ... h + 1 pooled over the sides, "
          "then the confirmation hops\n")
    print("| h | k = 1 ... h + 1 | t > t | ⊥ > ⊥ | later k, lowest |")
    print("|---|---|---|---|---|")
    for h, x in r["depths"].items():
        q, hh = x["q0"], int(h)
        later = [v for v in q["hop"]["pooled"][hh + 2:] if v is not None]
        print(f"| {h} | " + " / ".join(_f(q["cells"][f'k{k}']) for k in range(1, hh + 2))
              + f" | {_f(q['cells']['t > t'])} | {_f(q['cells']['⊥ > ⊥'])} | {_f(min(later) if later else None)} |")
    print("\nhalting, query 0 (own walk): correct at n_max, the outcomes (success / failure / other / none), "
          "a wrong target, the mean stop; correct at 4 n_max, and with ⊥ terminal by rule\n")
    print("| h | side | n | correct | outcomes | wrong target | mean stop | correct, 4 n_max | correct, ⊥ terminal |")
    print("|---|---|---|---|---|---|---|---|---|")
    for h, x in r["depths"].items():
        q = x["q0"]
        for side in SIDES:
            a, lg, ru = q["halt"][side], q["halt_long"][side], q["halt_rule"][side]
            print(f"| {h} | {side} | {a['n']} | {_f(a['correct'])} | "
                  + " / ".join(_f(a["outcomes"][o]) for o in OUTCOMES)
                  + f" | {_f(a['wrong_target'])} | {_f(a['mean_stop'], 2)} | {_f(lg['correct'])} | {_f(ru['correct'])} |")
    print("\nall queries (reported, not gated): lowest hop cell, halting correct per side\n")
    print("| h | n | lowest cell | success | failure |")
    print("|---|---|---|---|---|")
    for h, x in r["depths"].items():
        a = x["all"]
        vals = [v for v in a["cells"].values() if v is not None]
        print(f"| {h} | {a['n']} | {_f(min(vals))} | {_f(a['halt']['success']['correct'])} | "
              f"{_f(a['halt']['failure']['correct'])} |")
    g = r["gate"]
    print(f"\n- the gate (>= {GATE}): **{g['case']}**; lowest cell {_f(g['min_cell'])}, lowest halting "
          f"{_f(g['min_halt'])} (with ⊥ terminal by rule {_f(g['min_halt_rule'])})")
    for key, label in (("failing_cells", "cells below"), ("failing_halt", "halting below"),
                       ("failing_halt_rule", "halting below, ⊥ terminal by rule")):
        if g[key]:
            print(f"  - {label}: " + ", ".join(f"{k} {_f(v)}" for k, v in g[key].items()))
    print()


def print_overall(runs: list) -> None:
    o = overall(runs)
    print(f"**The gate: {o['verdict']}** ({o['passed']} of {o['runs']} runs pass: {', '.join(o['cases'])})")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.walker", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--n_max", type=int, default=0)
    p.add_argument("--ckpt", default="latest")
    p.add_argument("--eval_seed", type=int, default=EVAL_SEED)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--report", action="store_true")
    a = p.parse_args(argv)
    if a.report:
        with open(a.out) as f:
            res = json.load(f)
        for r in res["runs"]:
            print_run(r)
        print_overall(res["runs"])
        return 0
    if not a.runs:
        p.error("--runs is required unless --report")
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    depths = tuple(int(x) for x in a.depths.split(","))
    res = {"complete": False, "runs": []}
    for run in a.runs:
        r = walker_run(run, device, depths, a.samples, a.n_max, a.ckpt, a.bs, a.eval_seed)
        res["runs"].append(r)
        res["complete"] = len(res["runs"]) == len(a.runs)
        if res["complete"]:
            res["gate"] = overall(res["runs"])
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print_run(r)
    print_overall(res["runs"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
