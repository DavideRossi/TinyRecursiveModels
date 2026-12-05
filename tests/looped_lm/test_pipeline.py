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
        assert p1.init_from == "" and p1.data_config.endswith("induction_long.json") and p1.steps == 15000
        assert (p1.end_logs, p1.end_threshold, p1.end_extra) == (3, 0.95, 2000)
        assert p1.gate_step == 0 and p1.min_lr_ratio == 1.0
        assert p2.init_from == os.path.join(out, "loop_p1_s2", "ckpt_latest.pt")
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


def _start(out, stage, model=None, steps=10000, name="x"):
    d = os.path.join(out, "%s_%s_s0" % (name, stage))
    _write(os.path.join(d, "config.json"), {"model": model or {"n_loops": 4}, "train": {"steps": steps}})
    return d


def _end(d, status, crossing=None, met=None):
    _write(os.path.join(d, "end.json"), {"status": status, "metric": "final_accuracy", "threshold": 0.95,
                                         "logs": 3, "extra": 2000, "cap": 15000, "run": 3 if met else 0,
                                         "crossing_step": crossing, "met_step": met,
                                         "end_step": met + 2000 if met else None})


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
        p1 = _start(out, "p1", steps=15000)
        _end(p1, "running")
        _write(os.path.join(p1, "ckpt_latest.pt"))  # started, interrupted
        failed, todo = pipeline.plan("x", 0, out)
        assert failed is None and todo[0][0] == "p1" and len(todo) == 4
        assert pipeline.pipeline_status("x", 0, out)["status"] == "in_progress"
        _end(p1, "met", crossing=5000, met=5100)  # in the 2,000 steps after the criterion: not done
        assert pipeline.plan("x", 0, out)[1][0][0] == "p1"
        _end(p1, "completed", crossing=5000, met=5100)
        failed, todo = pipeline.plan("x", 0, out)
        assert [t[0] for t in todo] == ["p2", "st1", "dfssep"]
        assert opt(todo[0][2], "init_from") == os.path.join(out, "x_p1_s0", "ckpt_latest.pt")
        # A failed gate: nothing to run, the record names the stage
        p2 = _start(out, "p2")
        _gate(p2, False, value=0.05)
        assert pipeline.plan("x", 0, out) == ("p2", [])
        rec = pipeline.pipeline_status("x", 0, out)
        assert rec["status"] == "failed" and rec["failed_stage"] == "p2" and rec["model"] == {"n_loops": 4}
        assert rec["stages"][0]["state"] == "done" and rec["stages"][0]["end"]["end_step"] == 7100
        assert rec["stages"][0]["end"]["crossing_step"] == 5000 and "gate" not in rec["stages"][0]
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


def test_phase1_criterion_failed_and_earlier_phase1_runs():
    """Phase 1 at its step cap without meeting the end criterion fails the pipeline. A phase 1 run
    of the earlier recipe (10,000 steps, gate at step 6,000) is done at model_step_10000.pt and the
    next stage starts from it; one that failed its gate fails the pipeline."""
    with tempfile.TemporaryDirectory() as out:
        p1 = _start(out, "p1", steps=15000)
        _end(p1, "failed")
        _write(os.path.join(p1, "ckpt_latest.pt"))
        assert pipeline.plan("x", 0, out) == ("p1", [])
        rec = pipeline.pipeline_status("x", 0, out)
        assert rec["status"] == "failed" and rec["stages"][0]["state"] == "criterion_failed"
        assert rec["stages"][0]["end"]["met_step"] is None
        assert pipeline.main(["plan", "x", "0", "--out_dir", out]) == pipeline.FAILED
        assert pipeline.main(["status", "x", "0", "--out_dir", out]) == 0

        old = _start(out, "p1", name="old")  # config.json: 10,000 steps, no end.json
        _gate(old, True, metric="final_accuracy", value=0.97, step=6000)
        _write(os.path.join(old, "ckpt_latest.pt"))
        assert pipeline.plan("old", 0, out)[1][0][0] == "p1"  # not at step 10,000 yet
        _write(os.path.join(old, "model_step_10000.pt"))
        failed, todo = pipeline.plan("old", 0, out)
        assert failed is None and [t[0] for t in todo] == ["p2", "st1", "dfssep"]
        assert opt(todo[0][2], "init_from") == os.path.join(out, "old_p1_s0", "ckpt_latest.pt")
        st = pipeline.pipeline_status("old", 0, out)["stages"][0]
        assert st["state"] == "done" and st["gate"]["value"] == 0.97 and "end" not in st

        gated = _start(out, "p1", name="gated")
        _gate(gated, False, metric="final_accuracy", value=0.631, step=6000)
        _write(os.path.join(gated, "ckpt_latest.pt"))
        assert pipeline.plan("gated", 0, out) == ("p1", [])
        assert pipeline.pipeline_status("gated", 0, out)["stages"][0]["state"] == "gate_failed"


def test_term_recipe():
    """The terminal-edge recipe: stage 1 (direct) from the given phase 2 checkpoint, then the
    dfs_term depth curriculum from its ckpt_latest.pt, both on train_term.json with the
    2061-token vocabulary and the terminal-edge suites; options parse with train.py's and name
    existing files; init_from is required; status and resume as in the main recipe, with its own
    record file."""
    p2 = "checkpoints/looped_lm/x_p2_s1/model_step_10000.pt"
    with tempfile.TemporaryDirectory() as out:
        try:
            pipeline.plan("x", 1, out, recipe="term")
        except ValueError:
            pass
        else:
            raise AssertionError("the term recipe needs init_from")
        failed, todo = pipeline.plan("x", 1, out, recipe="term", init_from=p2)
        assert failed is None and [t[:2] for t in todo] == [("st1term", "x_st1term_s1"), ("dfsterm", "x_dfsterm_s1"),
                                                            ("termconsol", "x_termconsol_s1")]
        (_, _, o1), (_, _, o2), (_, _, o3) = todo
        st1, m1 = parse_args(o1 + MODEL)
        dfs, m2 = parse_args(o2 + MODEL)
        con, m3 = parse_args(o3 + MODEL)
        assert m1.vocab_size == m2.vocab_size == m3.vocab_size == 2061 and m1.n_loops == 4
        # Consolidation: the full mixture in dfs_term for a fixed 10,000 steps, no curriculum, cosine
        assert con.init_from == os.path.join(out, "x_dfsterm_s1", "ckpt_latest.pt") and con.curriculum == ""
        assert con.data_config.endswith("train_term.json") and con.answer_format == "dfs_term"
        assert con.steps == 10000 and con.min_lr_ratio == 0.1 and con.lr == 3e-4 and con.gate_step == 0
        assert con.end_logs == 0 and con.eval_sets == dfs.eval_sets and con.eval_suite == dfs.eval_suite
        assert st1.init_from == p2 and dfs.init_from == os.path.join(out, "x_st1term_s1", "ckpt_latest.pt")
        for cfg in (st1, dfs):
            assert cfg.data_config.endswith("train_term.json") and os.path.exists(cfg.data_config)
            assert os.path.exists(cfg.curriculum) and cfg.lr == 3e-4 and cfg.min_lr_ratio == 1.0 and cfg.seed == 1
        assert st1.curriculum.endswith("curriculum_depth_stage1.json") and st1.answer_format == ""
        assert st1.eval_suite == "looped_lm/data/eval_suite_term" and st1.eval_interval == 0
        assert dfs.curriculum.endswith("curriculum_depth.json") and dfs.answer_format == "dfs_term"
        assert dfs.eval_suite == "looped_lm/data/eval_suite_term_dfs_term" and dfs.steps == 40000
        assert dfs.eval_sets.split(",")[:8] == ["cfg/train_d%d" % d for d in range(1, 9)]
        assert len(dfs.eval_sets.split(",")) == 20
        # Resume and status: stage 1 done -> only dfsterm; its record has its own name
        d = _start(out, "st1term")
        _curriculum(d, "completed", [("d1", 0, 2500, "completed", 0.93)])
        _write(os.path.join(d, "ckpt_latest.pt"))
        failed, todo = pipeline.plan("x", 0, out, recipe="term", init_from=p2)
        assert [t[0] for t in todo] == ["dfsterm", "termconsol"]
        assert pipeline.main(["status", "x", "0", "--out_dir", out, "--recipe", "term"]) == 0
        rec = json.load(open(os.path.join(out, "x_s0_term_pipeline.json")))
        assert rec["recipe"] == "term" and rec["status"] == "in_progress" and rec["stages"][0]["state"] == "done"
        assert not os.path.exists(os.path.join(out, "x_s0_pipeline.json"))
        assert pipeline.plan("x", 0, out)[1][0][0] == "p1"  # the main recipe is unaffected
        # dfsterm done: only the consolidation; done at its model_step_10000.pt
        d = _start(out, "dfsterm")
        _curriculum(d, "completed", [("d1", 0, 2000, "advanced", 0.92), ("d1-8", 2000, 2500, "completed", 0.91)])
        _write(os.path.join(d, "ckpt_latest.pt"))
        assert [t[0] for t in pipeline.plan("x", 0, out, recipe="term", init_from=p2)[1]] == ["termconsol"]
        c = _start(out, "termconsol")
        _write(os.path.join(c, "ckpt_latest.pt"))
        assert pipeline.plan("x", 0, out, recipe="term", init_from=p2)[1][0][0] == "termconsol"  # interrupted
        _write(os.path.join(c, "model_step_10000.pt"))
        assert pipeline.plan("x", 0, out, recipe="term", init_from=p2) == (None, [])
        assert pipeline.pipeline_status("x", 0, out, "term")["status"] == "completed"
        # A failed dfsterm curriculum: nothing to run, no consolidation
        _curriculum(d, "failed", [("d1", 0, 2000, "advanced", 0.92), ("d1-2", 2000, 12000, "max_steps", 0.82)])
        assert pipeline.plan("x", 0, out, recipe="term", init_from=p2) == ("dfsterm", [])


def test_fullterm_recipe():
    """fullterm: phases 1 and 2 of the main recipe (the same runs), then the term stages, st1term
    from phase 2's model_step_10000.pt; no init_from needed."""
    with tempfile.TemporaryDirectory() as out:
        failed, todo = pipeline.plan("x", 3, out, recipe="fullterm")
        assert failed is None and [t[0] for t in todo] == ["p1", "p2", "st1term", "dfsterm", "termconsol"]
        main = pipeline.plan("x", 3, out)[1]
        assert todo[0] == main[0] and todo[1] == main[1]  # the same phases 1 and 2
        st1, model_cfg = parse_args(todo[2][2] + MODEL)
        assert st1.init_from == os.path.join(out, "x_p2_s3", "model_step_10000.pt") and model_cfg.vocab_size == 2061
        assert pipeline.main(["status", "x", "3", "--out_dir", out, "--recipe", "fullterm"]) == 0
        assert os.path.exists(os.path.join(out, "x_s3_fullterm_pipeline.json"))


def test_stride_recipe():
    """stride: one run from the given checkpoint (required), train_stride2_b1.json in dfs_term with
    the 2069-token vocabulary, a fixed 10,000 steps at a constant lr after the warm-up, evaluated
    every 500 steps on stride2 d2, d3, d4, d8, stride1tok d4 and stride1 d4 of eval_suite_stride;
    done at model_step_10000.pt; its own record file."""
    ck = "checkpoints/looped_lm/x_termconsol_s0/model_step_10000.pt"
    with tempfile.TemporaryDirectory() as out:
        try:
            pipeline.plan("x", 0, out, recipe="stride")
        except ValueError:
            pass
        else:
            raise AssertionError("the stride recipe needs init_from")
        failed, todo = pipeline.plan("x", 0, out, recipe="stride", init_from=ck)
        assert failed is None and [t[:2] for t in todo] == [("stride2", "x_stride2_s0")]
        cfg, model_cfg = parse_args(todo[0][2] + MODEL)
        assert model_cfg.vocab_size == 2069 and cfg.init_from == ck and cfg.curriculum == ""
        assert cfg.data_config.endswith("train_stride2_b1.json") and os.path.exists(cfg.data_config)
        assert cfg.answer_format == "dfs_term" and cfg.eval_suite == "looped_lm/data/eval_suite_stride"
        assert cfg.steps == 10000 and cfg.lr == 3e-4 and cfg.min_lr_ratio == 1.0 and cfg.warmup_steps > 0
        assert cfg.eval_interval == 500 and cfg.eval_samples == 1000 and cfg.gate_step == 0 and cfg.end_logs == 0
        assert cfg.eval_sets.split(",") == ["stride2/d2", "stride2/d3", "stride2/d4", "stride2/d8", "stride1tok/d4",
                                            "stride1/d4"]
        d = _start(out, "stride2")
        _write(os.path.join(d, "ckpt_latest.pt"))
        assert pipeline.plan("x", 0, out, recipe="stride", init_from=ck)[1][0][0] == "stride2"  # interrupted
        _write(os.path.join(d, "model_step_10000.pt"))
        assert pipeline.plan("x", 0, out, recipe="stride", init_from=ck) == (None, [])
        assert pipeline.main(["status", "x", "0", "--out_dir", out, "--recipe", "stride"]) == 0
        rec = json.load(open(os.path.join(out, "x_s0_stride_pipeline.json")))
        assert rec["recipe"] == "stride" and rec["status"] == "completed"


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
