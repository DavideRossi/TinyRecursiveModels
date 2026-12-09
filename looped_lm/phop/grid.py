"""The p-hop study (README.md), Sanford et al.'s protocol: one model per (architecture, seed), trained
on a uniform mixture of k with k as a prefix token, evaluated per k. Validation and grid are the
same runs with different options.

    python -m looped_lm.phop.grid run MODEL [--seeds 0 1 2 3 4] [--out_dir checkpoints/phop]
        [--preset validation|a16 | --validation] [train_phop options, which override COMMON and the preset]
    python -m looped_lm.phop.grid report [--out_dir checkpoints/phop] [--looped SUFFIX] [--validation] [--json FILE]
    python -m looped_lm.phop.grid compare DIR_A4 DIR_A16 [--looped SUFFIX] [--json FILE]

Models: L1 ... L8 (fixed depth; L1_abs ... L8_abs with learned absolute positions instead of RoPE,
as Sanford et al.), and loop1x2 ... loop1x8 (P = K = 0, a 1-layer core looped n times)
in three injection variants: loop1xN (additive, s + e), loop1xN_noinj (none), loop1xN_lin (W [s ; e],
W = [I, I] / 2 at init). Every run (COMMON): width 128, 4 heads of 32, SwiGLU 512, N = 256 symbols,
alphabet 4, k in 0 ... 32, AdamW lr 3e-4 (betas 0.9, 0.999, weight decay 0.01), warm-up 1,000,
cosine to 10%, batch 256, evaluation every 1,000 steps on 8,192 held-out sequences, no early stop.
Presets (PRESETS, after COMMON): "validation" (`--validation`), Sanford et al.'s setting: N = 98,
k <= 16, 50,000 steps; "a16", the redesign (README Step 3b): alphabet 16, N = 512, k <= 16, at most
50,000 steps, early stop once every k is at >= 0.99 for 3 evaluations (then 2,000 more steps),
7 loader workers; "a16_long", the longer runs (README Step 3c): a16 with a constant lr after
warm-up (min_lr_ratio 1), a cap of 200,000 steps, and the plateau stop (no progress for 40,000
steps, progress = largest k solved changing or some k's accuracy moving by > 0.05); a run that
ended at its cap is extended by running it again with a larger --steps, one that ended on the
plateau stop by running it again with a larger --steps and --plateau_window 0 (off). The grid's step budget
(50,000 here) is to be set from where the validation curves flatten.

`compare`: the largest k solved per (effective depth, alphabet), from a run directory at each
alphabet, fixed and looped, with the bound 2^(d-1) - 1.

`report`: the largest k solved (every k' <= k at accuracy >= 0.9) per (effective depth, seed), fixed
and looped side by side (the looped ladder: loop1xN + SUFFIX), with the theoretical bound: depth d
suffices for k <= 2^(d-1) - 1 (d >= floor(log2 k) + 2, Sanford et al. Theorem 4.2); the mean
accuracy per k per model; runs solving some k beyond their bound (to investigate); runs with holes
(some k solved above an unsolved one, so the largest k understates them); runs whose loss was
still decreasing at the end; per run, how it ended (all_solved, plateau, cap, aborted; the earlier
ends of an extended run), the set of k solved (accuracy >= 0.9), its last progress step and the
steps flat since (recomputed from metrics.jsonl, so also for runs from before the plateau stop);
the looped models' state statistics (loop_stats). --validation adds
the acceptance test against Sanford et al.: for every k <= 16, the mean over seeds >= their
accuracy - 0.05 (L4, L5, L6); the three loop1x6 variants next to L6; their loop stats per
iteration at the end, the largest RMS ratio seen and the loss spikes; and the injection rule,
fixed before the runs: the variant with the largest mean largest_k_solved, a tie -> no injection.
The grid then runs L1 ... L8 and only the chosen variant of loop1x2 ... loop1x8.
"""
import argparse
import dataclasses
import json
import os
import re
import statistics
import sys

from ..model import ModelConfig
from .train_phop import PhopTrainConfig, k_ranges, parse_args, solved_ks, stop_reason, summarize, train_phop

SEEDS = (0, 1, 2, 3, 4)
INJECTIONS = {"": [], "_noinj": ["--input_injection", "false"], "_lin": ["--injection", "linear"]}
MODELS = {**{f"L{L}": ["--core_layers", str(L)] for L in range(1, 9)},
          **{f"L{L}_abs": ["--core_layers", str(L), "--positions", "learned"] for L in range(1, 9)},
          **{f"loop1x{n}{suffix}": ["--core_layers", "1", "--n_loops", str(n)] + opts
             for n in range(2, 9) for suffix, opts in INJECTIONS.items()}}
COMMON = ["--width", "128", "--num_heads", "4", "--head_dim", "32", "--mlp_hidden", "512",
          "--length", "256", "--alphabet", "4", "--k_max", "32", "--sampler", "norepeat", "--target", "all",
          "--optimizer", "adamw", "--lr", "3e-4", "--beta1", "0.9", "--beta2", "0.999", "--weight_decay", "0.01",
          "--warmup_steps", "1000", "--min_lr_ratio", "0.1", "--steps", "50000", "--batch_size", "256",
          "--eval_interval", "1000", "--eval_samples", "8192", "--stop_logs", "0", "--compile", "true"]
VALIDATION = ["--length", "98", "--k_max", "16", "--steps", "50000"]
A16 = ["--alphabet", "16", "--length", "512", "--k_max", "16", "--steps", "50000", "--stop_logs", "3",
       "--stop_threshold", "0.99", "--stop_extra", "2000", "--num_workers", "7"]
PLATEAU_WINDOW = 40000  # a16_long's plateau stop, and the report's "still improving" (flat for less)
A16_LONG = A16 + ["--min_lr_ratio", "1.0", "--steps", "200000", "--plateau_window", str(PLATEAU_WINDOW),
                  "--plateau_delta", "0.05"]
PRESETS = {"validation": VALIDATION, "a16": A16, "a16_long": A16_LONG}
SUCCESS = 0.9
TOLERANCE = 0.05  # validation: our mean accuracy >= Sanford et al.'s - TOLERANCE, at every k <= 16
# Sanford et al.'s token error per k = 0 ... 16 (their repo, local/errors.json: width 128, 4 heads,
# fresh samples, 98 symbols); accuracy = 1 - error
SANFORD_ERROR = {
    2: [.000, .010, .140, .346, .423, .543, .588, .616, .658, .691, .692, .710, .720, .726, .730, .738, .737],
    3: [.000, .003, .008, .048, .150, .277, .359, .422, .456, .523, .574, .596, .644, .673, .672, .690, .706],
    4: [.000, .001, .003, .005, .015, .034, .062, .109, .216, .278, .359, .395, .467, .530, .533, .579, .612],
    5: [.000, .001, .001, .001, .003, .012, .015, .017, .037, .058, .103, .148, .218, .280, .339, .376, .414],
    6: [.000, .000, .000, .001, .002, .003, .003, .007, .006, .007, .010, .011, .012, .021, .027, .035, .062]}
SANFORD = {L: [round(1 - e, 3) for e in errs] for L, errs in SANFORD_ERROR.items()}


def run_name(model: str, seed: int) -> str:
    return f"{model}_s{seed}"


def effective_depth(model: str) -> int:
    opts = MODELS[model]
    n = int(opts[opts.index("--n_loops") + 1]) if "--n_loops" in opts else 1
    return ModelConfig(core_layers=int(opts[opts.index("--core_layers") + 1]), n_loops=n).effective_depth


def bound(depth: int) -> int:
    """The largest k that depth d provably suffices for: 2^(d-1) - 1 (d >= floor(log2 k) + 2)."""
    return 2 ** (depth - 1) - 1


def options(model: str, seed: int, out_dir: str) -> list:
    return COMMON + MODELS[model] + ["--seed", str(seed), "--run_name", run_name(model, seed), "--out_dir", out_dir]


def run(model: str, seeds, out_dir: str, extra=()) -> None:
    for s in seeds:
        cfg, model_cfg = parse_args(options(model, s, out_dir) + list(extra))
        train_phop(cfg, model_cfg)


def collect(out_dir: str) -> dict:
    """model -> {seed: result.json}, for every finished run in out_dir."""
    out = {}
    if not os.path.isdir(out_dir):
        return out
    for name in sorted(os.listdir(out_dir)):
        m = re.fullmatch(r"(.+)_s(\d+)", name)
        path = os.path.join(out_dir, name, "result.json")
        if m and m.group(1) in MODELS and os.path.exists(path):
            with open(path) as f:
                out.setdefault(m.group(1), {})[int(m.group(2))] = redetect(json.load(f), os.path.join(out_dir, name))
    return out


def redetect(res: dict, run_dir: str) -> dict:
    """res with the loss trend and spikes recomputed from metrics.jsonl by the current detectors
    (so a change of detector applies to finished runs)."""
    mpath, cpath = os.path.join(run_dir, "metrics.jsonl"), os.path.join(run_dir, "config.json")
    if not (os.path.exists(mpath) and os.path.exists(cpath)):
        return res
    with open(mpath) as f:
        rows = [json.loads(line) for line in f]
    with open(cpath) as f:
        train = json.load(f)["train"]
    names = {f.name for f in dataclasses.fields(PhopTrainConfig)}
    cfg = PhopTrainConfig(**{k: v for k, v in train.items() if k in names})
    s = summarize(rows, cfg, res.get("end_step", cfg.steps), res.get("stopped_early", False))
    keys = ("loss_rel_drop", "loss_abs_drop", "loss_decreasing") + tuple(
        k for k in ("loss_spikes", "last_progress_step", "flat_steps") if k in s)
    return {**res, **{k: s[k] for k in keys}}


def mean_per_k(recs: dict) -> list:
    accs = [r["acc_per_k"] for r in recs.values()]
    return [statistics.mean(a[k] for a in accs) for k in range(min(len(a) for a in accs))]


def validation(res: dict) -> dict:
    """Per fixed model L2 ... L6 (RoPE, and with learned positions: L<d>_abs): whether the mean over
    seeds is >= Sanford et al.'s accuracy - TOLERANCE at every k <= 16, and the k where it is not."""
    out = {}
    for L in sorted(SANFORD):
        for m in (f"L{L}", f"L{L}_abs"):
            recs = res.get(m)
            if not recs:
                continue
            ours = mean_per_k(recs)
            below = [k for k in range(min(len(ours), len(SANFORD[L]))) if ours[k] < SANFORD[L][k] - TOLERANCE]
            out[m] = {"pass": not below, "below": below, "ours": ours, "sanford": SANFORD[L], "seeds": len(recs)}
    return out


def choose_injection(res: dict, n: int = 6) -> dict:
    """The injection rule (fixed before the validation): the loop1x<n> variant with the largest mean
    largest_k_solved over its seeds; on a tie, no injection ("_noinj")."""
    means = {s: statistics.mean(r["largest_k_solved"] for r in res[f"loop1x{n}{s}"].values())
             for s in INJECTIONS if res.get(f"loop1x{n}{s}")}
    if not means:
        return {"means": {}, "chosen": None, "tie": False}
    best = max(means.values())
    top = [s for s, m in means.items() if m == best]
    return {"means": means, "chosen": top[0] if len(top) == 1 else "_noinj", "tie": len(top) > 1}


def looped_detail(res: dict, n: int = 6) -> None:
    """The loop1x<n> variants next to L<n>: largest k per seed and mean accuracy per k; then, per
    looped run, RMS(s_i)/RMS(e) and cos(s_i, e) per iteration at the end, the largest RMS ratio seen
    at any evaluation, and the loss spikes."""
    print(f"\nLooped variants next to L{n} (effective depth {n}): largest k per seed (mean); mean accuracy per k")
    for m in [f"L{n}"] + [f"loop1x{n}{s}" for s in INJECTIONS]:
        if res.get(m):
            ks = [r["largest_k_solved"] for _, r in sorted(res[m].items())]
            print(f"  {m:14s} k {' '.join(f'{k:2d}' for k in ks)} ({statistics.mean(ks):.1f})   "
                  + " ".join(f"{a:.2f}" for a in mean_per_k(res[m])))
    print("\nLoop stats at the end (per iteration), the largest RMS ratio seen, loss spikes (window mean > 20% "
          "and > 0.05 nats above the previous):")
    for s in INJECTIONS:
        for seed, r in sorted(res.get(f"loop1x{n}{s}", {}).items()):
            ls, sp = r.get("loop_stats", {}), r.get("loss_spikes", [])
            if "final" not in ls:
                continue
            print(f"  {run_name(f'loop1x{n}{s}', seed):20s} ratio " + " ".join(f"{q:.2f}" for q in ls["final"]["rms_ratio"])
                  + "  cos " + " ".join(f"{c:.2f}" for c in ls["final"]["cos_e"])
                  + (f"  max ratio {ls['max_rms_ratio']:.2f} (step {ls['max_rms_ratio_step']})" if "max_rms_ratio" in ls else "")
                  + f"  spikes {len(sp)}" + (f" (first at step {sp[0][0]})" if sp else ""))


def report(out_dir: str, looped: str = "", json_out: str = None, check_validation: bool = False) -> dict:
    res = collect(out_dir)
    if not res:
        print(f"no finished runs in {out_dir}")
        return {}
    print(f"Largest k solved (every k' <= k at accuracy >= {SUCCESS}) per seed; fixed L<d> | looped loop1x<d>{looped}; "
          f"bound: depth d suffices for k <= 2^(d-1) - 1")
    for d in range(1, 9):
        fx, lp = res.get(f"L{d}", {}), res.get(f"loop1x{d}{looped}", {}) if d >= 2 else {}
        if not fx and not lp:
            continue
        cells = [" ".join(f"{r['largest_k_solved']:2d}" for _, r in sorted(x.items())) or "-" for x in (fx, lp)]
        print(f"  depth {d} (bound {bound(d):3d}):  fixed {cells[0]:16s} | looped {cells[1]}")
    print("\nMean accuracy per k over seeds (k = 0, 1, ...):")
    summary = {}
    for model, recs in res.items():
        mk = mean_per_k(recs)
        ks = [r["largest_k_solved"] for r in recs.values()]
        summary[model] = {"effective_depth": effective_depth(model), "seeds": sorted(recs), "largest_k_solved": ks,
                          "solved_k": [solved_ks(r["acc_per_k"], SUCCESS) for _, r in sorted(recs.items())],
                          "median_largest_k": statistics.median(ks), "mean_acc_per_k": mk}
        print(f"  {model:14s} " + " ".join(f"{a:.2f}" for a in mk))
    solved = {(m, s): solved_ks(r["acc_per_k"], SUCCESS) for m, recs in res.items() for s, r in recs.items()}
    flagged = [(m, s, [k for k in ks if k > bound(effective_depth(m))]) for (m, s), ks in solved.items()
               if ks and ks[-1] > bound(effective_depth(m))]
    print("\nRuns solving some k beyond their theoretical bound (investigate before the grid):"
          + ("".join(f"\n  {run_name(m, s)}: k = {k_ranges(ks)}, bound {bound(effective_depth(m))}"
                     for m, s, ks in flagged) or " none"))
    holes = [(m, s, ks) for (m, s), ks in solved.items() if ks and ks[-1] > res[m][s]["largest_k_solved"]]
    print("Runs with holes (some k solved above an unsolved one; largest k understates them):"
          + ("".join(f"\n  {run_name(m, s)}: solved {k_ranges(ks)}, largest k {res[m][s]['largest_k_solved']}"
                     for m, s, ks in holes) or " none"))
    still = [(m, s, r) for m, recs in res.items() for s, r in recs.items() if r.get("loss_decreasing")]
    print("Runs whose training loss was still decreasing at the end (drop over the last 2,000 steps > 1% and "
          "> 0.01 nats):"
          + ("".join(f"\n  {run_name(m, s)}: drop {r['loss_rel_drop']:.3f}, largest k {r['largest_k_solved']}"
                     for m, s, r in still) or " none"))
    print(f"\nPer run: how it ended (earlier ends of an extended run in brackets), the k solved (accuracy >= "
          f"{SUCCESS}), the last progress (largest k solved, or some k's accuracy by > 0.05, against the previous "
          f"progress), steps flat since; still improving: flat < {PLATEAU_WINDOW}; * some k beyond its bound")
    for m, recs in res.items():
        for s, r in sorted(recs.items()):
            lp, flat = r.get("last_progress_step"), r.get("flat_steps")
            ks = solved[(m, s)]
            earlier = "".join(f" [{e['stop_reason']} {e['end_step']}]" for e in r.get("extended_from", []))
            print(f"  {run_name(m, s):20s} {stop_reason(r):10s} end {r.get('end_step', '-')!s:>6s}{earlier}  "
                  f"solved {k_ranges(ks):9s}{'*' if ks and ks[-1] > bound(effective_depth(m)) else ' '}"
                  f"  last progress {lp if lp is not None else '-'!s:>6s}  flat {flat if flat is not None else '-'!s:>6s}"
                  + ("  still improving" if flat is not None and flat < PLATEAU_WINDOW else ""))
    stats = {m: recs for m, recs in res.items() if any("loop_stats" in r for r in recs.values())}
    if stats:
        print("\nLooped models, state after the last iteration: RMS(s)/RMS(e) and cos(s, e), at init -> at the end")
        for m, recs in stats.items():
            for s, r in sorted(recs.items()):
                ls = r.get("loop_stats", {})
                if "init" in ls and "final" in ls:
                    print(f"  {run_name(m, s):18s} ratio {ls['init']['rms_ratio'][-1]:6.2f} -> {ls['final']['rms_ratio'][-1]:6.2f}"
                          f"   cos {ls['init']['cos_e'][-1]:.3f} -> {ls['final']['cos_e'][-1]:.3f}")
    val = None
    if check_validation:
        val = validation(res)
        print(f"\nValidation against Sanford et al. (mean over seeds >= theirs - {TOLERANCE} at every k <= 16):")
        for m, v in val.items():
            print(f"  {m}: {'PASS' if v['pass'] else 'FAIL'} ({v['seeds']} seeds)"
                  + (f"; below at k = {v['below']}" if v["below"] else ""))
            print("     ours    " + " ".join(f"{a:.3f}" for a in v["ours"]))
            print("     Sanford " + " ".join(f"{a:.3f}" for a in v["sanford"]))
        looped_detail(res)
        choice = choose_injection(res)
        val["injection"] = choice
        print("\nInjection rule (largest mean largest_k_solved over seeds; a tie -> no injection): "
              + ", ".join(f"loop1x6{s or ''} {m:.2f}" for s, m in choice["means"].items())
              + f" -> {('loop1x6' + choice['chosen']) if choice['chosen'] is not None else 'no looped runs'}"
              + (" (tie)" if choice["tie"] else ""))
    if json_out:
        with open(json_out, "w") as f:
            json.dump({"summary": summary, "validation": val, "beyond_bound": flagged, "holes": holes,
                       "runs": {run_name(m, s): r for m, recs in res.items() for s, r in recs.items()}}, f, indent=1)
    return summary


def ladder(res: dict, looped: str = "") -> dict:
    """depth -> {"fixed": [largest k per seed], "looped": [...]} (looped: loop1x<d> + suffix)."""
    out = {}
    for d in range(1, 9):
        cells = {kind: [r["largest_k_solved"] for _, r in sorted(res.get(m, {}).items())]
                 for kind, m in (("fixed", f"L{d}"), ("looped", f"loop1x{d}{looped}"))}
        if any(cells.values()):
            out[d] = cells
    return out


def compare(dir_a4: str, dir_a16: str, looped: str = "_noinj", json_out: str = None) -> dict:
    """The largest k solved per (effective depth, alphabet), fixed and looped, next to the bound."""
    by = {"A4": ladder(collect(dir_a4), looped), "A16": ladder(collect(dir_a16), looped)}
    fmt = lambda ks: " ".join(f"{k:2d}" for k in ks) if ks else "-"  # noqa: E731
    print(f"Largest k solved (every k' <= k at accuracy >= {SUCCESS}) per seed; bound: depth d suffices for "
          f"k <= 2^(d-1) - 1; looped: loop1x<d>{looped}")
    print(f"  {'depth':5s} {'bound':>5s} | {'fixed A4':12s} {'fixed A16':12s} | {'looped A4':12s} {'looped A16':12s}")
    for d in sorted(set(by["A4"]) | set(by["A16"])):
        c = {a: by[a].get(d, {"fixed": [], "looped": []}) for a in by}
        print(f"  {d:5d} {bound(d):5d} | {fmt(c['A4']['fixed']):12s} {fmt(c['A16']['fixed']):12s} | "
              f"{fmt(c['A4']['looped']):12s} {fmt(c['A16']['looped']):12s}")
    if json_out:
        with open(json_out, "w") as f:
            json.dump({"looped": looped, **by}, f, indent=1)
    return by


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m looped_lm.phop.grid", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model", choices=sorted(MODELS))
    r.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    r.add_argument("--out_dir", default=PhopTrainConfig.out_dir)
    r.add_argument("--preset", default=None, choices=sorted(PRESETS),
                   help="; ".join(f"{k}: {' '.join(v)}" for k, v in PRESETS.items()))
    r.add_argument("--validation", action="store_true", help="the same as --preset validation")
    rep = sub.add_parser("report")
    rep.add_argument("--out_dir", default=PhopTrainConfig.out_dir)
    rep.add_argument("--looped", default="", choices=sorted(INJECTIONS), help="the looped ladder's injection variant")
    rep.add_argument("--validation", action="store_true")
    rep.add_argument("--json", default=None)
    cmp = sub.add_parser("compare")
    cmp.add_argument("dir_a4")
    cmp.add_argument("dir_a16")
    cmp.add_argument("--looped", default="_noinj", choices=sorted(INJECTIONS))
    cmp.add_argument("--json", default=None)
    args, extra = a.parse_known_args(argv)
    if args.cmd == "run":
        if args.validation and args.preset not in (None, "validation"):
            a.error(f"--validation and --preset {args.preset} exclude each other")
        preset = "validation" if args.validation else args.preset
        run(args.model, args.seeds, args.out_dir, (PRESETS[preset] if preset else []) + extra)
        return
    if extra:
        a.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.cmd == "report":
        report(args.out_dir, args.looped, args.json, args.validation)
    else:
        compare(args.dir_a4, args.dir_a16, args.looped, args.json)


if __name__ == "__main__":
    sys.exit(main())
