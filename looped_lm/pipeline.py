"""The full training recipe as a pipeline of runs (looped_lm/README.md section 6, "Pipeline").

    python -m looped_lm.pipeline plan NAME SEED [--out_dir DIR]     # the stages still to run
    python -m looped_lm.pipeline status NAME SEED [--out_dir DIR]   # each stage's state; writes the record
    python -m looped_lm.pipeline plan NAME SEED --recipe term --init_from PHASE2_CHECKPOINT

Recipe "main" (the default): for one model config and seed, four runs of looped_lm.train, each
from the previous one's weights:

    p1      phase 1, induction_long.json, constant lr; ends 2,000 steps after supervised-token
            accuracy has been above 0.95 for 3 consecutive logs, fails if that hasn't happened by
            step 15,000 (train.py --end_logs); the next stage starts from ckpt_latest.pt, the final
            weights. (Earlier p1 runs had 10,000 steps, cosine, and a gate at step 6,000:
            supervised-token accuracy > 0.9; they count as done with model_step_10000.pt, whose
            weights are those of their ckpt_latest.pt.)
    p2      phase 2, diag_lookup_long.json, 10,000 steps; gate at step 500: first-query accuracy
            > 0.5; next from model_step_10000.pt
    st1     curriculum stage 1 (depth 1) in the direct format; next from ckpt_latest.pt, the
            weights that passed the stage (a one-stage curriculum completes when it advances)
    dfssep  the dfs_sep depth curriculum (d1, d1-2, d1-4, d1-8)

Recipe "term" (README section 6, "Terminal edges"): three runs from a given phase 2 checkpoint
(--init_from), on data with terminal edges and a 2061-token vocabulary (--vocab_size 2061):

    st1term     curriculum stage 1 in the direct format, train_term.json, the suite eval_suite_term
    dfsterm     the depth curriculum in dfs_term, from st1term's ckpt_latest.pt, the suite
                eval_suite_term_dfs_term, evaluated on cfg/train_d1 ... d8 and the grid
    termconsol  consolidation: the full d1-8 mixture (train_term.json, dfs_term) for a fixed
                10,000 steps, no advancement check (warm-up, then cosine to 0.1 x lr, as phase 2),
                from dfsterm's ckpt_latest.pt; evaluated as dfsterm

Recipe "fullterm": phases 1 and 2 of the main recipe, then the term stages (st1term from phase
2's model_step_10000.pt), for a new seed. Records: NAME_s<SEED>_<recipe>_pipeline.json.

Recipe "stride" (README section 6, "Strides"): one run from a given checkpoint (--init_from, a
termconsol model_step_10000.pt), with absorbing terminal edges and the 2069-token vocabulary:

    stride2     train_stride2_b1.json (b1, steps ">" 0.25, ">1" 0.25, ">2" 0.5), dfs_term, a fixed
                10,000 steps, lr 3e-4 constant after the warm-up, evaluated every 500 steps on
                stride2/d2, d3, d4, d8, stride1tok/d4 and stride1/d4 of eval_suite_stride

The settings are those of the L8 baseline runs; phase 2 evaluates every 500 steps. Run names are
NAME_<stage>_s<SEED> in out_dir. The model options are not part of the pipeline: the caller
passes the same ones to every stage (slurm/pipeline_looped_lm.sh), and train.py refuses to
resume a run or start from a checkpoint with another model config.

plan prints one line per stage still to run, from the first one not done (an interrupted stage
resumes from its own checkpoint): "<stage> <run name> <train options...>". It prints nothing
when every stage is done, and exits with status 3 if a stage failed (a gate, phase 1's end
criterion at the step cap, a curriculum stage at its step limit, or a curriculum still running at
the step cap). status prints each stage's
state and writes the record NAME_s<SEED>_pipeline.json in out_dir: the overall status
(not_started | in_progress | completed | failed), the failed stage if any, each stage's state
with its gate, end criterion and curriculum details, and the model config of the first run.

Standard library only (Python 3.6+), so that it runs on a login node without the container.
"""
import argparse
import json
import os
import sys

FAILED = 3  # exit status of plan when a stage failed

LOOKUP_EVAL_SETS = "cfg/lookup_long,grid/d1_b1"
DFS_SEP_EVAL_SETS = ",".join(["cfg/train_d1", "cfg/train_d2", "cfg/train_d3", "cfg/train_d4", "cfg/train_d6",
                              "cfg/train_d8"] + ["grid/d%d_b%d" % (d, b) for b in (1, 2, 4) for d in (1, 2, 4, 8)])

# name, train options, steps (the cap), curriculum stage (True: the run is a curriculum), checkpoint
# for the next stage
STAGES = [
    ("p1", ["--data_config", "looped_lm/diagnostics/configs/induction_long.json", "--steps", "15000",
            "--lr", "3e-4", "--min_lr_ratio", "1.0", "--compile", "true",
            "--end_logs", "3", "--end_threshold", "0.95", "--end_extra", "2000"],
     15000, False, "ckpt_latest.pt"),
    ("p2", ["--data_config", "looped_lm/dataset_generation/configs/diag_lookup_long.json", "--steps", "10000",
            "--lr", "3e-4", "--compile", "true", "--gate_step", "500", "--gate_threshold", "0.5",
            "--eval_interval", "500", "--eval_sets", LOOKUP_EVAL_SETS, "--eval_samples", "1000"],
     10000, False, "model_step_10000.pt"),
    ("st1", ["--curriculum", "looped_lm/configs/curriculum_depth_stage1.json", "--steps", "10000",
             "--lr", "3e-4", "--min_lr_ratio", "1.0", "--compile", "true", "--eval_interval", "0"],
     10000, True, "ckpt_latest.pt"),
    ("dfssep", ["--curriculum", "looped_lm/configs/curriculum_depth.json", "--answer_format", "dfs_sep",
                "--eval_suite", "looped_lm/data/eval_suite_dfs_sep", "--steps", "40000", "--lr", "3e-4",
                "--min_lr_ratio", "1.0", "--compile", "true", "--eval_interval", "1000", "--eval_samples", "1000",
                "--eval_sets", DFS_SEP_EVAL_SETS],
     40000, True, "ckpt_latest.pt"),
]
STAGE_NAMES = [s[0] for s in STAGES]

TERM_DATA = "looped_lm/dataset_generation/configs/train_term.json"
TERM_EVAL_SETS = ",".join(["cfg/train_d%d" % d for d in range(1, 9)]
                          + ["grid/d%d_b%d" % (d, b) for b in (1, 2, 4) for d in (1, 2, 4, 8)])
TERM_STAGES = [
    ("st1term", ["--curriculum", "looped_lm/configs/curriculum_depth_stage1.json", "--data_config", TERM_DATA,
                 "--eval_suite", "looped_lm/data/eval_suite_term", "--vocab_size", "2061", "--steps", "10000",
                 "--lr", "3e-4", "--min_lr_ratio", "1.0", "--compile", "true", "--eval_interval", "0"],
     10000, True, "ckpt_latest.pt"),
    ("dfsterm", ["--curriculum", "looped_lm/configs/curriculum_depth.json", "--data_config", TERM_DATA,
                 "--answer_format", "dfs_term", "--eval_suite", "looped_lm/data/eval_suite_term_dfs_term",
                 "--vocab_size", "2061", "--steps", "40000", "--lr", "3e-4", "--min_lr_ratio", "1.0",
                 "--compile", "true", "--eval_interval", "1000", "--eval_samples", "1000",
                 "--eval_sets", TERM_EVAL_SETS],
     40000, True, "ckpt_latest.pt"),
    ("termconsol", ["--data_config", TERM_DATA, "--answer_format", "dfs_term",
                    "--eval_suite", "looped_lm/data/eval_suite_term_dfs_term", "--vocab_size", "2061",
                    "--steps", "10000", "--lr", "3e-4", "--compile", "true", "--eval_interval", "1000",
                    "--eval_samples", "1000", "--eval_sets", TERM_EVAL_SETS],
     10000, False, "model_step_10000.pt"),
]
STRIDE_DATA = "looped_lm/dataset_generation/configs/train_stride2_b1.json"
STRIDE_EVAL_SETS = "stride2/d2,stride2/d3,stride2/d4,stride2/d8,stride1tok/d4,stride1/d4"
STRIDE_STAGES = [
    ("stride2", ["--data_config", STRIDE_DATA, "--answer_format", "dfs_term",
                 "--eval_suite", "looped_lm/data/eval_suite_stride", "--vocab_size", "2069",
                 "--steps", "10000", "--lr", "3e-4", "--min_lr_ratio", "1.0", "--compile", "true",
                 "--eval_interval", "500", "--eval_samples", "1000", "--eval_sets", STRIDE_EVAL_SETS],
     10000, False, "model_step_10000.pt"),
]
RECIPES = {"main": STAGES, "term": TERM_STAGES,
           "fullterm": STAGES[:2] + TERM_STAGES,  # phases 1 and 2, then the term stages from phase 2
           "stride": STRIDE_STAGES}
NEEDS_INIT_FROM = {"term", "stride"}  # recipes whose first stage starts from a given checkpoint


def run_name(name, stage, seed):
    return "%s_%s_s%d" % (name, stage, seed)


def record_path(name, seed, out_dir, recipe="main"):
    return os.path.join(out_dir, "%s_s%d%s_pipeline.json" % (name, seed, "" if recipe == "main" else "_" + recipe))


def stage_options(name, seed, out_dir, k, recipe="main", init_from=None):
    """The train options of stage k (0-based) of the recipe: its own, the run name, out_dir, seed,
    and as init_from the previous stage's checkpoint (the first stage: init_from, if given)."""
    stages = RECIPES[recipe]
    stage, opts = stages[k][0], list(stages[k][1])
    opts += ["--run_name", run_name(name, stage, seed), "--out_dir", out_dir, "--seed", str(seed)]
    if k:
        prev = stages[k - 1]
        opts += ["--init_from", os.path.join(out_dir, run_name(name, prev[0], seed), prev[4])]
    elif init_from:
        opts += ["--init_from", init_from]
    return opts


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _last_step(run_dir):
    """The step of the last line of metrics.jsonl, or None."""
    path = os.path.join(run_dir, "metrics.jsonl")
    last = None
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    last = line
    return json.loads(last).get("step") if last else None


def stage_status(run_dir, k, recipe="main"):
    """State of stage k's run (of the recipe): not_started, incomplete (started, not ended: running or
    interrupted), done, gate_failed, criterion_failed (the end criterion not met by the step
    cap), curriculum_failed (a stage reached its step limit) or steps_cap (the curriculum still
    running at the run's last step); with the gate's, the end criterion's and the curriculum's
    details when present."""
    stage, _, steps, is_curriculum, _ = RECIPES[recipe][k]
    out = {"stage": stage, "run": os.path.basename(run_dir)}
    if not os.path.exists(os.path.join(run_dir, "config.json")):
        out["state"] = "not_started"
        return out
    gate = _read_json(os.path.join(run_dir, "gate.json"))
    if gate is not None:
        metric = gate.get("metric", "first_query_accuracy")
        out["gate"] = {"step": gate["step"], "metric": metric, "value": gate[metric],
                       "threshold": gate["threshold"], "passed": gate["passed"]}
        if not gate["passed"] and gate.get("enforced", True):
            out["state"] = "gate_failed"
            return out
    if is_curriculum:
        cur = _read_json(os.path.join(run_dir, "curriculum.json"))
        if cur is not None:
            out["curriculum"] = [{"name": s["name"], "steps": s["end_step"] - s["start_step"]
                                  if s.get("end_step") is not None else None, "reason": s["reason"],
                                  "check": s.get("check")} for s in cur["stages"]]
            out["end_step"] = cur["stages"][-1].get("end_step")
        status = cur["status"] if cur is not None else "running"
        if status == "completed" and os.path.exists(os.path.join(run_dir, "ckpt_latest.pt")):
            out["state"] = "done"
        elif status == "failed":
            out["state"] = "curriculum_failed"
        elif status == "running" and _last_step(run_dir) == steps:
            out["state"] = "steps_cap"
        else:
            out["state"] = "incomplete"
        return out
    end = _read_json(os.path.join(run_dir, "end.json"))
    if end is not None:  # a run with an end criterion (train.py --end_logs)
        out["end"] = {k: end[k] for k in ("status", "metric", "threshold", "logs", "extra", "cap", "crossing_step",
                                          "met_step", "end_step")}
        if end["status"] == "failed":
            out["state"] = "criterion_failed"
        elif end["status"] == "completed" and os.path.exists(os.path.join(run_dir, "ckpt_latest.pt")):
            out["state"] = "done"
        else:
            out["state"] = "incomplete"
        return out
    # A fixed-length run: done at its last step (from its own config, so that runs of an earlier
    # version of the stage are recognized)
    length = _read_json(os.path.join(run_dir, "config.json")).get("train", {}).get("steps", steps)
    out["state"] = "done" if os.path.exists(os.path.join(run_dir, "model_step_%d.pt" % length)) else "incomplete"
    return out


def pipeline_status(name, seed, out_dir, recipe="main"):
    """The record: overall status, failed stage, each stage's state, the first run's model config."""
    names = [s[0] for s in RECIPES[recipe]]
    stages = [stage_status(os.path.join(out_dir, run_name(name, s, seed)), k, recipe) for k, s in enumerate(names)]
    failed = [s for s in stages if s["state"] in ("gate_failed", "criterion_failed", "curriculum_failed", "steps_cap")]
    if failed:
        status = "failed"
    elif all(s["state"] == "done" for s in stages):
        status = "completed"
    elif all(s["state"] == "not_started" for s in stages):
        status = "not_started"
    else:
        status = "in_progress"
    first = _read_json(os.path.join(out_dir, run_name(name, names[0], seed), "config.json"))
    return {"name": name, "seed": seed, "recipe": recipe, "status": status,
            "failed_stage": failed[0]["stage"] if failed else None, "stages": stages,
            "model": first["model"] if first else None}


def plan(name, seed, out_dir, recipe="main", init_from=None):
    """(failed stage or None, [(stage, run name, options)] for the stages still to run). The term
    recipe needs init_from (the phase 2 checkpoint its first stage starts from)."""
    if recipe in NEEDS_INIT_FROM and not init_from:
        raise ValueError("recipe %r starts from a given checkpoint: pass init_from" % recipe)
    stages = RECIPES[recipe]
    rec = pipeline_status(name, seed, out_dir, recipe)
    if rec["failed_stage"] is not None:
        return rec["failed_stage"], []
    todo = [k for k, s in enumerate(rec["stages"]) if s["state"] != "done"]
    if not todo:
        return None, []
    return None, [(stages[k][0], run_name(name, stages[k][0], seed),
                   stage_options(name, seed, out_dir, k, recipe, init_from)) for k in range(todo[0], len(stages))]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.pipeline", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("plan", "status"))
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--out_dir", default="checkpoints/looped_lm")
    p.add_argument("--recipe", choices=sorted(RECIPES), default="main")
    p.add_argument("--init_from", default=None,
                   help="term recipe: the phase 2 checkpoint to start from; stride: the termconsol checkpoint")
    a = p.parse_args(argv)
    if a.command == "plan":
        if a.recipe in NEEDS_INIT_FROM and not a.init_from:
            p.error("--recipe %s needs --init_from" % a.recipe)
        failed, todo = plan(a.name, a.seed, a.out_dir, a.recipe, a.init_from)
        if failed is not None:
            sys.stderr.write("%s seed %d: stage %s failed; nothing to run (see `status`)\n" % (a.name, a.seed, failed))
            return FAILED
        for stage, run, opts in todo:
            print(" ".join([stage, run] + opts))
        return 0
    rec = pipeline_status(a.name, a.seed, a.out_dir, a.recipe)
    os.makedirs(a.out_dir, exist_ok=True)
    path = record_path(a.name, a.seed, a.out_dir, a.recipe)
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    print("%s seed %d%s: %s%s" % (a.name, a.seed, "" if a.recipe == "main" else " (%s)" % a.recipe, rec["status"],
                                  " at stage %s" % rec["failed_stage"] if rec["failed_stage"] else ""))
    for s in rec["stages"]:
        extra = []
        if "gate" in s:
            g = s["gate"]
            extra.append("gate %s %.3f at step %d (%s %.2f)" % (g["metric"], g["value"], g["step"],
                                                                "passed," if g["passed"] else "failed,", g["threshold"]))
        if "end" in s:
            e = s["end"]
            crit = "%s > %.2f for %d logs" % (e["metric"], e["threshold"], e["logs"])
            if e["met_step"] is None:
                extra.append("end: %s %s (cap %d)" % (crit, "not met" if e["status"] == "failed" else "not met yet",
                                                      e["cap"]))
            else:
                extra.append("end: %s from step %d, met at %d, end step %d" % (crit, e["crossing_step"], e["met_step"],
                                                                              e["end_step"]))
        if "curriculum" in s:
            extra.append("stages " + ", ".join("%s %s (%s)" % (c["name"], c["steps"], c["reason"])
                                               for c in s["curriculum"]))
        print("  %-7s %-18s %s" % (s["stage"], s["state"], "; ".join(extra)))
    print("wrote %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
