"""Tests of the training pipeline (looped_lm/pipeline.py) and of the exit status of an interrupted
run, which keeps a Slurm chain from starting a stage on an unfinished one. CPU, no Slurm.

    python tests/looped_lm/test_pipeline.py
"""
import json
import os
import signal
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch  # noqa: E402

import looped_lm.train as train_module  # noqa: E402
from looped_lm import pipeline  # noqa: E402
from looped_lm.train import INTERRUPTED, parse_args  # noqa: E402

MODEL = ["--prelude_layers", "2", "--core_layers", "4", "--coda_layers", "2", "--n_loops", "4"]


def opt(opts, name):
    return opts[opts.index("--" + name) + 1]


def test_plan_from_scratch():
    """Four stages in order, with the baseline's settings, each starting from the previous
    stage's checkpoint; every stage's options parse with train.py's and name existing files."""
    with tempfile.TemporaryDirectory() as out:
        failed, todo = pipeline.plan("loop", 2, out)
        assert failed is None and [t[0] for t in todo] == ["p1", "p2", "st1", "dfssep"]
        assert [t[1] for t in todo] == ["loop_p1_s2", "loop_p2_s2", "loop_st1_s2", "loop_dfssep_s2"]
        runs = {}
        for stage, run, opts in todo:
            cfg, model_cfg = parse_args(opts + MODEL)
            runs[stage] = cfg
            assert cfg.run_name == run and cfg.out_dir == out and cfg.seed == 2 and cfg.lr == 3e-4 and cfg.compile
            assert model_cfg.n_loops == 4 and model_cfg.prelude_layers == 2
            for path in (cfg.data_config, cfg.curriculum):
                assert not path or os.path.exists(path), path
        p1, p2, st1, dfs = runs["p1"], runs["p2"], runs["st1"], runs["dfssep"]
        assert p1.init_from == "" and p1.data_config.endswith("induction_long.json") and p1.steps == 10000
        assert (p1.gate_step, p1.gate_threshold) == (6000, 0.9)
        assert p2.init_from == os.path.join(out, "loop_p1_s2", "model_step_10000.pt")
        assert p2.data_config.endswith("diag_lookup_long.json") and (p2.gate_step, p2.gate_threshold) == (500, 0.5)
        assert p2.eval_interval == 500 and p2.eval_sets == "cfg/lookup_long,grid/d1_b1"
        assert st1.init_from == os.path.join(out, "loop_p2_s2", "model_step_10000.pt")
        assert st1.curriculum.endswith("curriculum_depth_stage1.json") and st1.min_lr_ratio == 1.0
        assert st1.answer_format == "" and st1.gate_step == 0
        assert dfs.init_from == os.path.join(out, "loop_st1_s2", "ckpt_latest.pt")
        assert dfs.curriculum.endswith("curriculum_depth.json") and dfs.answer_format == "dfs_sep"
        assert dfs.eval_suite == "looped_lm/data/eval_suite_dfs_sep" and dfs.steps == 40000
        assert dfs.eval_samples == 1000 and len(dfs.eval_sets.split(",")) == 18
        rec = pipeline.pipeline_status("loop", 2, out)
        assert rec["status"] == "not_started" and rec["failed_stage"] is None and rec["model"] is None


def _write(path, obj=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        if obj is not None:
            json.dump(obj, f)


def _start(out, stage, model=None):
    d = os.path.join(out, "x_%s_s0" % stage)
    _write(os.path.join(d, "config.json"), {"model": model or {"n_loops": 4}})
    return d


def _gate(d, passed, metric="first_query_accuracy", value=0.7, step=500):
    _write(os.path.join(d, "gate.json"), {"step": step, "metric": metric, metric: value, "threshold": 0.5,
                                          "passed": passed, "enforced": True})


def _curriculum(d, status, stages):
    log = [{"stage": i, "name": n, "start_step": s, "end_step": e, "reason": r, "check": c}
           for i, (n, s, e, r, c) in enumerate(stages)]
    _write(os.path.join(d, "curriculum.json"), {"status": status, "stage": len(log) - 1, "stage_start": 0,
                                                "stages": log, "curriculum": {}})


def test_status_and_resume():
    """Each stage's state from its run directory: the plan starts at the first stage not done (an
    interrupted one included), stops at a failed gate or curriculum, and is empty when every stage
    is done; the status record has the failed stage, the gates and the curriculum steps."""
    with tempfile.TemporaryDirectory() as out:
        p1 = _start(out, "p1")
        _write(os.path.join(p1, "ckpt_latest.pt"))  # started, interrupted
        failed, todo = pipeline.plan("x", 0, out)
        assert failed is None and todo[0][0] == "p1" and len(todo) == 4
        assert pipeline.pipeline_status("x", 0, out)["status"] == "in_progress"
        _gate(p1, True, metric="final_accuracy", value=0.97, step=6000)
        _write(os.path.join(p1, "model_step_10000.pt"))
        failed, todo = pipeline.plan("x", 0, out)
        assert [t[0] for t in todo] == ["p2", "st1", "dfssep"]
        assert opt(todo[0][2], "init_from") == os.path.join(out, "x_p1_s0", "model_step_10000.pt")
        # A failed gate: nothing to run, the record names the stage
        p2 = _start(out, "p2")
        _gate(p2, False, value=0.05)
        assert pipeline.plan("x", 0, out) == ("p2", [])
        rec = pipeline.pipeline_status("x", 0, out)
        assert rec["status"] == "failed" and rec["failed_stage"] == "p2" and rec["model"] == {"n_loops": 4}
        assert rec["stages"][0]["state"] == "done" and rec["stages"][0]["gate"]["value"] == 0.97
        assert rec["stages"][1]["state"] == "gate_failed" and rec["stages"][1]["gate"]["value"] == 0.05
        # The gate passed and phase 2 ended; stage 1's curriculum at its step limit fails the pipeline
        _gate(p2, True, value=0.98)
        _write(os.path.join(p2, "model_step_10000.pt"))
        st1 = _start(out, "st1")
        _curriculum(st1, "failed", [("d1", 0, 10000, "max_steps", 0.85)])
        assert pipeline.plan("x", 0, out) == ("st1", [])
        st = pipeline.pipeline_status("x", 0, out)["stages"][2]
        assert st["state"] == "curriculum_failed" and st["curriculum"][0]["steps"] == 10000
        # Completed, but no checkpoint yet: not done
        _curriculum(st1, "completed", [("d1", 0, 2750, "completed", 0.91)])
        assert pipeline.plan("x", 0, out)[1][0][0] == "st1"
        _write(os.path.join(st1, "ckpt_latest.pt"))
        failed, todo = pipeline.plan("x", 0, out)
        assert [t[0] for t in todo] == ["dfssep"]
        assert opt(todo[0][2], "init_from") == os.path.join(out, "x_st1_s0", "ckpt_latest.pt")
        # The dfs_sep curriculum still running at the run's last step: failed (steps_cap)
        dfs = _start(out, "dfssep")
        _curriculum(dfs, "running", [("d1", 0, 9000, "advanced", 0.9), ("d1-2", 9000, None, "running", None)])
        _write(os.path.join(dfs, "metrics.jsonl"))
        with open(os.path.join(dfs, "metrics.jsonl"), "w") as f:
            f.write(json.dumps({"step": 39950}) + "\n" + json.dumps({"step": 40000}) + "\n")
        assert pipeline.plan("x", 0, out) == ("dfssep", [])
        assert pipeline.pipeline_status("x", 0, out)["stages"][3]["state"] == "steps_cap"
        with open(os.path.join(dfs, "metrics.jsonl"), "w") as f:
            f.write(json.dumps({"step": 20000}) + "\n")
        assert pipeline.plan("x", 0, out)[1][0][0] == "dfssep"  # interrupted: resume
        # Every stage done: nothing to run; the record lists the curriculum steps
        _curriculum(dfs, "completed", [("d1", 0, 4000, "advanced", 0.9), ("d1-2", 4000, 5750, "advanced", 0.91),
                                       ("d1-4", 5750, 6750, "advanced", 0.92), ("d1-8", 6750, 7000, "completed", 0.9)])
        _write(os.path.join(dfs, "ckpt_latest.pt"))
        assert pipeline.plan("x", 0, out) == (None, [])
        assert pipeline.main(["status", "x", "0", "--out_dir", out]) == 0
        with open(os.path.join(out, "x_s0_pipeline.json")) as f:
            rec = json.load(f)
        assert rec["status"] == "completed" and rec["failed_stage"] is None
        assert [c["steps"] for c in rec["stages"][3]["curriculum"]] == [4000, 1750, 1000, 250]
        assert pipeline.main(["plan", "x", "0", "--out_dir", out]) == 0
        _gate(p2, False, value=0.05)
        assert pipeline.main(["plan", "x", "0", "--out_dir", out]) == pipeline.FAILED


def test_interrupted_run_exit_status():
    """A run stopped by SIGUSR1 before its end saves a checkpoint and exits with status 5 (so a
    Slurm job chained with afterok doesn't start); started again, it resumes and ends with 0."""
    real = train_module.loss_and_stats
    calls = {"n": 0}

    def signalling(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            os.kill(os.getpid(), signal.SIGUSR1)  # handled by the run: stop after this step
        return real(*args, **kwargs)
    with tempfile.TemporaryDirectory() as out:
        argv = ["--run_name", "r", "--out_dir", out, "--steps", "8", "--warmup_steps", "2", "--batch_size", "2",
                "--width", "32", "--num_heads", "2", "--head_dim", "16", "--mlp_hidden", "64", "--core_layers", "1",
                "--prelude_layers", "1", "--coda_layers", "1", "--n_loops", "2", "--eval_interval", "0",
                "--wandb", "off", "--num_workers", "0", "--device", "cpu", "--log_interval", "2"]
        train_module.loss_and_stats = signalling
        try:
            assert train_module.main(argv) == INTERRUPTED == 5
        finally:
            train_module.loss_and_stats = real
        saved = torch.load(os.path.join(out, "r", "ckpt_latest.pt"), weights_only=False)
        assert saved["step"] == 3
        assert not train_module.main(argv)
        assert torch.load(os.path.join(out, "r", "ckpt_latest.pt"), weights_only=False)["step"] == 8


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
