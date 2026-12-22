"""Stage E4's diagnosis, 2: the gradient split. Does the "any exit" part of the loss push layer 1 away from O in E4
but not in E3? docs/Bounded_Latent_Reasoning_plan.md (stage E4, the diagnosis) has the reading, set before results.

    python -m looped_lm.extrap.lock_split --runs RUN_DIR [RUN_DIR ...] --out OUT_DIR
    python -m looped_lm.extrap.lock_split --report OUT_DIR

Each run (an E3 or E4 oracle) is rerun from its own config.json (lock_open.train: the same seed, initialization, data
stream and schedule) for the first max(STEPS) steps, in OUT_DIR/runs/<name>, with the regular checks off (they don't
touch training). After each step in STEPS, on the checks' set (split eval seed EVAL_SEED, samples per w), the loss
-log P(correct exit) over all node names is split into
  A = -log P(any exit) = -log sum over the four exits of P(e), and
  B = -log P(correct exit | any exit),
with A + B the loss. Per sample, each term's gradient on layer 1's attention logit for O (z1[:, 0], before the
softmax), d(term)/dz_O: a positive value means gradient descent lowers O's score. Reported per step: the terms' means;
each gradient's batch mean, std and share above 0; layer 1's mass on O, on the lock and on the prompt; and, as a
reproduction check, layer 1's mass on O that the original run logged at the same check. The gradients come from
torch.autograd.grad on the logits, so the parameters' gradients and training are untouched.

The reading, set before results: the competition hypothesis is supported if, in every E4 run, at each of steps 10,
25, 50 and 100, A's mean gradient is positive (it lowers O's score) and larger in size than B's, while in every E3 run
B's mean gradient is the larger in size at each of those steps.
"""
import argparse
import dataclasses
import json
import os
import sys

import torch
import torch.nn.functional as F

from . import lock_mech as lm
from . import lock_open as lo
from .data import EVAL_SEED, isolation
from .exclusion import load_walker
from .lock_use import LOCK, forward
from .retention_data import DEPTHS, FIRST_NODE, lock_set

STEPS = (10, 25, 50, 100, 200)
READ_STEPS = (10, 25, 50, 100)
SUPPORTED, NOT_SUPPORTED = "supported", "not supported"


def split_terms(logits: torch.Tensor, bt: dict) -> tuple:
    """(A [B] = -log P(any exit), B [B] = -log P(correct exit | any exit)) from the open-vocabulary logits [B, 2048]."""
    logp = F.log_softmax(logits.float(), -1)
    lse = torch.logsumexp(logp.gather(1, bt["exits"] - FIRST_NODE), -1)
    return -lse, -(logp.gather(1, lo.gold_of(bt)[:, None])[:, 0] - lse)


def measure(model, heads, sets: list, n: int, isolate, num_targets: int, amp: bool, edges: int, E_nodes, bs: int,
            device) -> dict:
    """Per sample over the sets (labelled only): A, B, dA/dz_O, dB/dz_O, layer 1's mass on O, the lock, the prompt."""
    was = heads.training
    heads.eval()
    rows = []
    with torch.enable_grad():
        for batch in sets:
            for i in range(0, len(batch["tok"]), bs):
                bt = {k: v[i:i + bs].to(device) for k, v in batch.items()}
                r = forward(model, heads, bt, n, isolate, num_targets, amp, edges)
                a, b = split_terms(lo.open_logits(heads, r["x2"], E_nodes), bt)
                lab = r["labelled"]
                ga = torch.autograd.grad(a[lab].sum(), r["z1"], retain_graph=True)[0][:, 0]
                gb = torch.autograd.grad(b[lab].sum(), r["z1"])[0][:, 0]
                a1 = r["a1"].detach()
                row = {"A": a, "B": b, "gA": ga, "gB": gb, "l1_o": a1[:, 0], "l1_lock": a1[:, 1:1 + LOCK].sum(-1),
                       "l1_prompt": a1[:, 1 + LOCK:].sum(-1)}
                rows.append({k: v.detach().float()[lab].cpu() for k, v in row.items()})
    heads.train(was)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def summarize(s: dict) -> dict:
    out = {"n": len(s["A"])}
    for k in ("A", "B", "l1_o", "l1_lock", "l1_prompt"):
        out[k] = float(s[k].mean()) if len(s[k]) else None
    for k in ("gA", "gB"):
        x = s[k].double()
        out[k] = {"mean": float(x.mean()) if len(x) else None, "std": float(x.std()) if len(x) > 1 else None,
                  "above0": float((x > 0).double().mean()) if len(x) else None}
    return out


def run_condition(context: str, by_step: dict) -> dict:
    """Per READ_STEPS step whether the run's condition holds (E4: A's mean gradient > 0 and larger in size than B's;
    E3: B's larger in size), and whether it holds at all of them."""
    per = {}
    for s in READ_STEPS:
        b = by_step.get(str(s))
        if b is None or b["gA"]["mean"] is None:
            per[str(s)] = None
            continue
        ga, gb = b["gA"]["mean"], b["gB"]["mean"]
        per[str(s)] = (ga > 0 and abs(ga) > abs(gb)) if context == "full" else abs(gb) > abs(ga)
    return {"per_step": per, "all": all(v is True for v in per.values())}


def original_l1_o(run_dir: str) -> dict:
    """{step: layer 1's mass on O} from the original run's checks (metrics.jsonl), where logged."""
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if "check" in row and row["check"]["pooled"].get("l1_o") is not None:
                out[str(row["step"])] = row["check"]["pooled"]["l1_o"]
    return out


def run_one(src: str, out_dir: str, device: str, samples: int, bs: int, steps=STEPS) -> dict:
    with open(os.path.join(src, "config.json")) as f:
        c = dict(json.load(f)["lock_open"])
    name = os.path.basename(src.rstrip("/"))
    c.update(run_name=name, out_dir=os.path.join(out_dir, "runs"), early_checks="", dense_interval=c["dense_until"],
             device=device)
    cfg = lo.LockOpenConfig(**{f.name: c[f.name] for f in dataclasses.fields(lo.LockOpenConfig) if f.name in c})
    if os.path.exists(os.path.join(cfg.run_dir, "ckpt_latest.pt")):
        raise SystemExit(f"{cfg.run_dir} already has a checkpoint: remove the directory to rerun from step 0")
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    model0, t, data, n, _ = load_walker(cfg.walker, dev, cfg.walker_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    sets = [lock_set(EVAL_SEED, w, samples, edges, nt, listing=True) for w in DEPTHS]
    E_nodes = lm.node_embeddings(model0)
    amp = dev.type == "cuda"
    by_step = {}

    def hook(step, model, heads):
        if step in steps:
            by_step[str(step)] = summarize(measure(model, heads, sets, n, isolate, nt, amp, edges, E_nodes, bs, dev))
            b = by_step[str(step)]
            print(f"{name} step {step}: A {b['A']:.3f}, B {b['B']:.3f}; dA/dz_O {b['gA']['mean']:.3e}, dB/dz_O "
                  f"{b['gB']['mean']:.3e}; layer 1 on O {b['l1_o']:.4f}, on the lock {b['l1_lock']:.3f}", flush=True)

    lo.train(cfg, stop_after=max(steps), after_step=hook)
    return {"run": name, "source": src, "arm": cfg.arm, "seed": cfg.seed, "context": cfg.context, "samples": samples,
            "steps": list(steps), "by_step": by_step, "original_l1_o": original_l1_o(src),
            "condition": run_condition(cfg.context, by_step)}


def verdict(runs: list) -> str:
    e4 = [r for r in runs if r["context"] == "full"]
    e3 = [r for r in runs if r["context"] != "full"]
    ok = bool(e4) and bool(e3) and all(r["condition"]["all"] for r in e4 + e3)
    return SUPPORTED if ok else NOT_SUPPORTED


def _f(x, k=3) -> str:
    return "–" if x is None else f"{x:.{k}f}"


def _e(x) -> str:
    return "–" if x is None else f"{x:+.2e}"


def print_report(res: dict) -> None:
    print(f"## Stage E4's diagnosis, 2: the gradient split (the oracles rerun to step {max(STEPS)}; split eval seed "
          f"{EVAL_SEED}, {res['samples']} per w; A = -log P(any exit), B = -log P(correct | any exit); d/dz_O > 0: "
          f"descent lowers O's score in layer 1)\n")
    print("| run | step | A | B | dA/dz_O: mean (std; share > 0) | dB/dz_O: mean (std; share > 0) | layer 1 on O / lock / "
          "prompt | on O, the original run | condition |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in res["runs"]:
        for s in r["steps"]:
            b = r["by_step"].get(str(s))
            if b is None:
                continue
            cond = r["condition"]["per_step"].get(str(s))
            print(f"| {r['run']} | {s} | {_f(b['A'])} | {_f(b['B'])} | {_e(b['gA']['mean'])} ({_e(b['gA']['std'])}; "
                  f"{_f(b['gA']['above0'])}) | {_e(b['gB']['mean'])} ({_e(b['gB']['std'])}; {_f(b['gB']['above0'])}) | "
                  f"{_f(b['l1_o'], 4)} / {_f(b['l1_lock'])} / {_f(b['l1_prompt'])} | {_f(r['original_l1_o'].get(str(s)), 4)} | "
                  f"{'–' if cond is None else ('met' if cond else 'not met')} |")
    print()
    for r in res["runs"]:
        want = ("A's mean gradient > 0 and larger than B's" if r["context"] == "full" else "B's mean gradient the larger")
        print(f"- {r['run']} ({'E4' if r['context'] == 'full' else 'E3'}): {want} at steps "
              f"{', '.join(map(str, READ_STEPS))}: **{'met' if r['condition']['all'] else 'not met'}**")
    print(f"\n**The competition hypothesis: {res['verdict']}**\n")


def evaluate(run_dirs: list, out_dir: str, device: str = "cuda", samples: int = 1000, bs: int = 256,
             steps=STEPS) -> dict:
    runs = []
    for d in run_dirs:
        print(f"{d} ...", flush=True)
        runs.append(run_one(d, out_dir, device, samples, bs, steps))
    res = {"kind": "lock_split", "samples": samples, "runs": runs, "verdict": verdict(runs)}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print_report(res)
    return res


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--out", default="")
    p.add_argument("--report", default="")
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--eval_bs", type=int, default=256)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        with open(os.path.join(a.report, "result.json")) as f:
            print_report(json.load(f))
        return
    if not a.runs or not a.out:
        raise SystemExit("--runs and --out are required (or --report OUT_DIR)")
    evaluate(a.runs, a.out, a.device, a.samples, a.eval_bs)


if __name__ == "__main__":
    sys.exit(main())
