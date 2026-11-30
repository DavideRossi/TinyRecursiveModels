"""The full training recipe as a pipeline of runs (looped_lm/README.md section 6, "Pipeline").

    python -m looped_lm.pipeline plan NAME SEED [--out_dir DIR]     # the stages still to run
    python -m looped_lm.pipeline status NAME SEED [--out_dir DIR]   # each stage's state; writes the record

For one model config and seed, four runs of looped_lm.train, each from the previous one's weights:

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


def run_name(name, stage, seed):
    return "%s_%s_s%d" % (name, stage, seed)


def stage_options(name, seed, out_dir, k):
    """The train options of stage k (0-based): its own, the run name, out_dir, seed, and the
    previous stage's checkpoint as init_from."""
    stage, opts = STAGES[k][0], list(STAGES[k][1])
    opts += ["--run_name", run_name(name, stage, seed), "--out_dir", out_dir, "--seed", str(seed)]
    if k:
        prev = STAGES[k - 1]
        opts += ["--init_from", os.path.join(out_dir, run_name(name, prev[0], seed), prev[4])]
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


def stage_status(run_dir, k):
    """State of stage k's run: not_started, incomplete (started, not ended: running or
    interrupted), done, gate_failed, criterion_failed (the end criterion not met by the step
    cap), curriculum_failed (a stage reached its step limit) or steps_cap (the curriculum still
    running at the run's last step); with the gate's, the end criterion's and the curriculum's
    details when present."""
    stage, _, steps, is_curriculum, _ = STAGES[k]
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


def pipeline_status(name, seed, out_dir):
    """The record: overall status, failed stage, each stage's state, the first run's model config."""
    stages = [stage_status(os.path.join(out_dir, run_name(name, s, seed)), k) for k, s in enumerate(STAGE_NAMES)]
    failed = [s for s in stages if s["state"] in ("gate_failed", "criterion_failed", "curriculum_failed", "steps_cap")]
    if failed:
        status = "failed"
    elif all(s["state"] == "done" for s in stages):
        status = "completed"
    elif all(s["state"] == "not_started" for s in stages):
        status = "not_started"
    else:
        status = "in_progress"
    first = _read_json(os.path.join(out_dir, run_name(name, STAGE_NAMES[0], seed), "config.json"))
    return {"name": name, "seed": seed, "status": status, "failed_stage": failed[0]["stage"] if failed else None,
            "stages": stages, "model": first["model"] if first else None}


def plan(name, seed, out_dir):
    """(failed stage or None, [(stage, run name, options)] for the stages still to run)."""
    rec = pipeline_status(name, seed, out_dir)
    if rec["failed_stage"] is not None:
        return rec["failed_stage"], []
    todo = [k for k, s in enumerate(rec["stages"]) if s["state"] != "done"]
    if not todo:
        return None, []
    return None, [(STAGE_NAMES[k], run_name(name, STAGE_NAMES[k], seed), stage_options(name, seed, out_dir, k))
                  for k in range(todo[0], len(STAGES))]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.pipeline", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("plan", "status"))
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--out_dir", default="checkpoints/looped_lm")
    a = p.parse_args(argv)
    if a.command == "plan":
        failed, todo = plan(a.name, a.seed, a.out_dir)
        if failed is not None:
            sys.stderr.write("%s seed %d: stage %s failed; nothing to run (see `status`)\n" % (a.name, a.seed, failed))
            return FAILED
        for stage, run, opts in todo:
            print(" ".join([stage, run] + opts))
        return 0
    rec = pipeline_status(a.name, a.seed, a.out_dir)
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "%s_s%d_pipeline.json" % (a.name, a.seed))
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    print("%s seed %d: %s%s" % (a.name, a.seed, rec["status"],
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
