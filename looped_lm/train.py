"""Training of the looped LM on the graph-reachability stream (looped_lm/README.md).

    python -m looped_lm.train --run_name NAME [--core_layers 8 --width 256 ...] [--steps 50000]

Every field of TrainConfig and ModelConfig is a command-line option (--name value). The run
directory (out_dir/run_name) holds config.json, metrics.jsonl, ckpt_latest.pt (full state, for
resuming) and model_step_N.pt (weights only, every keep_interval steps). Starting a run whose
directory has ckpt_latest.pt resumes it: the model, the optimizer, the schedule step and the data
position (batch j of the stream is a pure function of (data_seed, j), so the stream restarts at
the step); a run started with --init_from takes only the model weights of that checkpoint, with a
fresh optimizer, schedule and data stream (ignored when resuming). With --gate_step N, the run stops
at step N (exit status 3, no checkpoint, gate.json in the run directory) unless the gate metric
over the last log interval is above --gate_threshold: first-query accuracy, or on the induction
task the accuracy on supervised tokens (--gate_enforce false: only record it). With --end_logs K,
the run ends --end_extra steps after the gate metric has been above --end_threshold for K
consecutive logs; --steps is then a cap, and a run that hasn't ended by it fails (exit status 6;
end.json in the run directory). With --curriculum
FILE (looped_lm/curriculum.py), the data go through the file's stages, each a set of overrides of
--data_config, advancing when a held-out check passes; the run ends when the last stage passes,
or with exit status 4 when a stage reaches its step limit (curriculum.json in the run directory). SIGUSR1 or SIGTERM (Slurm's time limit, see slurm/train_looped_lm.sbatch) saves a
checkpoint and stops, with exit status 5 if the run hadn't ended, so that a Slurm job chained
with --dependency=afterok doesn't start from an unfinished run. With --n_loops_min a > 0, each
step runs the core a random number of times, uniform over a ... --n_loops_max (step_loops; the
logged training metrics then mix the counts); the evaluation uses the model's n_loops.
"""
import argparse
import dataclasses
import json
import math
import os
import signal
import statistics
import sys
import time
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .curriculum import Curriculum, after_check, initial_state, stream_of, write_log
from .dataset_generation.config import TaskConfig
from .dataset_generation.dataset import TrainStream
from .dataset_generation.vocab import vocab_for
from .diagnostics.induction import InductionConfig, InductionStream, is_induction
from .diagnostics.mqar import MqarConfig, MqarStream, is_mqar
from .evaluation import evaluate_set, load_set
from .model import LoopedLM, ModelConfig
from .objective import loss_and_stats, pad_to_multiple, to_device

GATE_FAILED = 3  # exit status of a run stopped by its gate
CURRICULUM_FAILED = 4  # exit status of a run whose curriculum stage reached its step limit
INTERRUPTED = 5  # exit status of a run stopped by a signal before its end (resume by starting it again)
END_FAILED = 6  # exit status of a run with --end_logs that reached --steps without meeting its end criterion
DEFAULT_EVAL_SETS = ("grid/d1_b1,grid/d2_b2,grid/d4_b2,grid/d8_b1,grid/d8_b4,grid/d16_b4,"
                     "mixed/q4_in_distribution")


@dataclasses.dataclass
class TrainConfig:
    run_name: str = "looped_lm"
    out_dir: str = "checkpoints/looped_lm"           # the run directory is out_dir/run_name
    data_config: str = "looped_lm/dataset_generation/configs/train.json"
    answer_format: str = ""                          # "": the data config's; otherwise overrides it
    allow_small_pool: bool = False                   # diagnostics only: train on a config with pool_size < 2048
    init_from: str = ""                              # checkpoint (ckpt_latest.pt or model_step_N.pt): its model weights only
    gate_step: int = 0                               # 0: off; else stop at this step unless the gate metric passes
    gate_threshold: float = 0.9                      # the gate: gate_metric(task) above this at gate_step
    gate_enforce: bool = True                        # false: record the gate (gate.json, gate/passed) but never stop
    end_logs: int = 0                                # 0: off; else end end_extra steps after gate_metric(task) has
    end_threshold: float = 0.95                      # been above end_threshold for end_logs consecutive logs
    end_extra: int = 2000                            # (steps: the cap; reaching it first fails the run)
    curriculum: str = ""                             # curriculum file (looped_lm/curriculum.py); "": data_config throughout
    batch_size: int = 64
    steps: int = 50000
    lr: float = 1e-3
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.1                        # cosine decay to min_lr_ratio * lr at the last step
    weight_decay: float = 0.1                        # on the 2-D weights of the layers (not norms, embedding)
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 0                                    # model initialization
    data_seed: int = -1                              # training stream; -1: same as seed
    num_workers: int = 7
    log_interval: int = 50
    eval_interval: int = 1000                        # 0: no periodic evaluation
    eval_suite: str = "looped_lm/data/eval_suite"
    eval_sets: str = DEFAULT_EVAL_SETS               # comma-separated set names of the suite
    eval_samples: int = 200                          # the first N samples of each set
    eval_max_tokens: int = 131072                    # padded tokens per evaluation batch
    ckpt_interval: int = 2000                        # ckpt_latest.pt (0: only at the end and on signals)
    keep_interval: int = 10000                       # model_step_N.pt (0: never)
    compile: bool = False
    pad_multiple: int = 0                            # pad batches to a multiple of this length; 0: 128 with compile
    device: str = "auto"
    wandb: str = "auto"                              # auto (if installed) | off
    wandb_project: str = "looped_lm"
    benchmark: bool = False                          # time the steps only: no evaluation, checkpoints or logs
    n_loops_min: int = 0                             # > 0: each step's iteration count uniform over
    n_loops_max: int = 0                             # n_loops_min ... n_loops_max (a pure function of (seed, step))

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    @property
    def stream_seed(self) -> int:
        return self.seed if self.data_seed < 0 else self.data_seed


LOOPS_NAMESPACE = 7001  # first word of the seed of each step's iteration count (as looped_lm/extrap)


def step_loops(step: int, cfg: TrainConfig) -> Optional[int]:
    """The iteration count of update number `step` (0-based): None (the model's n_loops) unless
    n_loops_min > 0, then uniform over n_loops_min ... n_loops_max, a pure function of (seed,
    step), so a resumed run draws the same counts."""
    if cfg.n_loops_min <= 0:
        return None
    rng = np.random.default_rng([LOOPS_NAMESPACE, int(cfg.seed), int(step)])
    return int(rng.integers(cfg.n_loops_min, cfg.n_loops_max + 1))


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Learning rate of update number `step` (0-based): linear warm-up to cfg.lr over warmup_steps,
    then cosine decay to min_lr_ratio * lr at the last step."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps))
    lo = cfg.lr * cfg.min_lr_ratio
    return lo + (cfg.lr - lo) * 0.5 * (1 + math.cos(math.pi * progress))


def param_groups(model: LoopedLM, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        # no decay: the embedding, norm gains and the injection map W (initialized to [I, I] / 2,
        # which decay would pull towards 0)
        (decay if p.ndim >= 2 and not name.startswith(("embed.", "inject.")) else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def load_task(cfg: TrainConfig):
    """The data config: a TaskConfig, or a diagnostic config (its JSON has "kind": "mqar" or "induction")."""
    with open(cfg.data_config) as f:
        d = json.load(f)
    if is_mqar(d) or is_induction(d):
        if cfg.answer_format:
            raise ValueError(f"--answer_format does not apply to a {d['kind']} config")
        return MqarConfig.from_dict(d) if is_mqar(d) else InductionConfig.from_dict(d)
    task = TaskConfig.from_dict(d)
    return task.replace(answer_format=cfg.answer_format) if cfg.answer_format else task


class _Stop:
    """Set by SIGUSR1 / SIGTERM: save a checkpoint at the end of the current step and stop."""

    def __init__(self):
        self.requested = None

    def __call__(self, signum, frame):
        self.requested = signal.Signals(signum).name


def _save(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


class _Logger:
    def __init__(self, cfg: TrainConfig, configs: dict, resume_step: int):
        self.path = os.path.join(cfg.run_dir, "metrics.jsonl")
        self.wandb = None
        if cfg.wandb != "off":
            try:
                import wandb
            except ImportError:
                if cfg.wandb != "auto":
                    raise
            else:
                os.environ.setdefault("WANDB_MODE", "offline")
                self.wandb = wandb.init(project=cfg.wandb_project, name=cfg.run_name, config=configs,
                                        dir=cfg.run_dir, resume="allow", id=_wandb_id(cfg))

    def log(self, metrics: dict, step: int) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(dict(metrics, step=step)) + "\n")
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def finish(self):
        if self.wandb is not None:
            self.wandb.finish()


def _wandb_id(cfg: TrainConfig) -> str:
    """A stable wandb run id per run directory, so a resumed run continues the same wandb run."""
    path = os.path.join(cfg.run_dir, "wandb_id.txt")
    if not os.path.exists(path):
        import uuid
        with open(path, "w") as f:
            f.write(uuid.uuid4().hex[:12])
    with open(path) as f:
        return f.read().strip()


def _check_resume(saved: dict, model_cfg: ModelConfig, cfg: TrainConfig, task: TaskConfig,
                  cur: Optional[Curriculum] = None) -> None:
    """A resumed run must have the same model and the same data stream (and curriculum)."""
    problems = []
    if saved.get("curriculum") != (cur.to_dict() if cur is not None else None):
        problems.append("curriculum")
    if saved["model_config"] != model_cfg.to_dict():
        problems.append("model config")
    if saved["task_config"] != task.to_dict():
        problems.append("task config")
    for k in ("batch_size", "seed", "data_seed"):  # the answer format is part of the task config
        if saved["train_config"][k] != getattr(cfg, k):
            problems.append(k)
    if problems:
        raise ValueError(f"{cfg.run_dir} has a checkpoint with a different {', '.join(problems)}; "
                         f"use another run_name or out_dir")


def init_weights(model: LoopedLM, path: str, model_cfg: ModelConfig, device, seed: int = 0) -> None:
    """Load the model weights of a checkpoint (ckpt_latest.pt or model_step_N.pt) into model; the
    model configs must agree, except that the model may have a larger vocabulary (e.g. 2061 for
    terminal edges, from a 2059 checkpoint): then the checkpoint's embedding rows are copied and
    the new rows drawn from Normal(0, embed_init_std), as at initialization, with a generator
    seeded by `seed` (the head is tied to the embedding, so this covers it too)."""
    saved = torch.load(path, map_location=device, weights_only=False)
    theirs, ours = saved["model_config"], model_cfg.to_dict()
    diff = sorted(k for k in set(theirs) | set(ours) if theirs.get(k) != ours.get(k))
    grow = diff == ["vocab_size"] and theirs["vocab_size"] < ours["vocab_size"]
    if diff and not grow:
        raise ValueError(f"--init_from {path}: model config differs in " +
                         ", ".join(f"{k} ({theirs.get(k)} there, {ours.get(k)} here)" for k in diff))
    state = dict(saved["model"])
    if grow:
        old = state["embed.weight"]
        g = torch.Generator().manual_seed(seed)
        new = torch.randn(ours["vocab_size"] - old.shape[0], old.shape[1], generator=g) * model_cfg.embed_init_std
        state["embed.weight"] = torch.cat([old, new.to(old.dtype).to(old.device)])
        print(f"--init_from {path}: vocabulary {theirs['vocab_size']} -> {ours['vocab_size']}, "
              f"{new.shape[0]} new embedding rows (std {model_cfg.embed_init_std:.4f})", flush=True)
    model.load_state_dict(state)


def _check_vocab(model_cfg: ModelConfig, task, what: str) -> None:
    """The model's vocabulary must hold the data's: with terminal edges the tokens ⊥ and ★ (ids
    2059, 2060; --vocab_size 2061, TERM_VOCAB), with absorbing terminal edges also the stride
    tokens >1 ... >8 (ids 2061 ... 2068; --vocab_size 2069, STRIDE_VOCAB). task: the data's
    TaskConfig (another task, e.g. induction, uses VOCAB)."""
    need = vocab_for(getattr(task, "terminal_edges", False), getattr(task, "absorbing_terminals", False))
    if model_cfg.vocab_size < need.size:
        what_tokens = "absorbing terminal edges and strides" if need.strides else "terminal edges"
        raise ValueError(f"{what} has {what_tokens} (tokens up to {need.size - 1}), but the model's "
                         f"vocab_size is {model_cfg.vocab_size}: pass --vocab_size {need.size}")


def gate_metric(task) -> str:
    """What the gate measures: train/first_query_accuracy, or on the induction task (no queries)
    train/final_accuracy, the accuracy on supervised tokens."""
    return "final_accuracy" if isinstance(task, InductionConfig) else "first_query_accuracy"


def end_initial_state(cfg: TrainConfig, metric: str) -> dict:
    """The end criterion's state (--end_logs), as saved in end.json and the checkpoint. status:
    running (not met), met (in the end_extra steps), completed (ended at end_step), failed
    (reached --steps first). run: consecutive logs above the threshold so far; crossing_step: the
    first of them; met_step: the log that met the criterion; end_step: met_step + end_extra."""
    return {"status": "running", "metric": metric, "threshold": cfg.end_threshold, "logs": cfg.end_logs,
            "extra": cfg.end_extra, "cap": cfg.steps, "run": 0, "crossing_step": None, "met_step": None,
            "end_step": None}


def end_after_log(state: dict, step: int, value: float) -> bool:
    """Apply a log of the gate metric at `step` to the end criterion's state (in place): a value
    above the threshold extends the run of consecutive logs, any other resets it. Returns True
    when this log meets the criterion."""
    if state["status"] != "running":
        return False
    if value > state["threshold"]:
        state["run"] += 1
        if state["run"] == 1:
            state["crossing_step"] = step
        if state["run"] >= state["logs"]:
            state.update(status="met", met_step=step, end_step=step + state["extra"], value=value)
            return True
    else:
        state.update(run=0, crossing_step=None)
    return False


def _write_end(run_dir: str, state: dict) -> None:
    with open(os.path.join(run_dir, "end.json"), "w") as f:
        json.dump(state, f, indent=1)


def level_metrics(r: dict, prefix: str) -> dict:
    """Bracket-level results of evaluate_set (frontier answers), as flat metrics: prefix + level<k>,
    level<k>_set and final; with several depths, prefix + d<d>_level<k> and so on."""
    levels = r.get("first_query_levels", {})
    out = {}
    for dk, v in levels.items():
        pre = prefix if len(levels) == 1 else f"{prefix}{dk}_"
        for k, (a, st) in enumerate(zip(v["level"], v["level_set"]), start=1):
            out[f"{pre}level{k}"], out[f"{pre}level{k}_set"] = a, st
        out[f"{pre}final"] = v["final"]
    return out


def hop_metrics(r: dict, prefix: str) -> dict:
    """Hop results of evaluate_set (strided dfs_term sets), as flat metrics: prefix + <step>_<kind>
    (accuracy after the step token by the kind of landing: node, terminal_exact, terminal_absorbed),
    <step>_node_wrong_is_hop1, <step>_node_edge_after and _before, where <step> is "step" for ">"
    and "stride<k>" for ">k"; with several depths, prefix + d<d>_<step>_...."""
    out = {}
    for step, by_depth in r.get("first_query_hops", {}).items():
        label = "step" if step == ">" else f"stride{step[1:]}"
        for dk, e in by_depth.items():
            pre = f"{prefix}{label}_" if len(by_depth) == 1 else f"{prefix}{dk}_{label}_"
            for kind in ("node", "terminal_exact", "terminal_absorbed", "node_edge_after", "node_edge_before"):
                if kind in e:
                    out[f"{pre}{kind}"] = e[kind]["accuracy"]
            if "node_wrong_is_hop1" in e:
                out[f"{pre}node_wrong_is_hop1"] = e["node_wrong_is_hop1"]
    return out


def train(cfg: TrainConfig, model_cfg: ModelConfig, task: Optional[TaskConfig] = None,
          stop_after: Optional[int] = None, record_losses: bool = False) -> dict:
    """Train (or resume) a run. stop_after: stop with a checkpoint once this step is reached, as if
    interrupted (tests). Returns {"step", "losses" (per step, with record_losses), "benchmark",
    "gate_failed", "curriculum" (its status, with a curriculum), "end" (the end criterion's status,
    with --end_logs), "interrupted"}."""
    if cfg.n_loops_min > 0 and not (cfg.n_loops_max >= cfg.n_loops_min and model_cfg.core_layers > 0):
        raise ValueError(f"--n_loops_min {cfg.n_loops_min} needs --n_loops_max >= it and core layers")
    task = task if task is not None else load_task(cfg)
    cur = Curriculum.load(cfg.curriculum) if cfg.curriculum else None
    stage_tasks = None
    if cur is not None:
        if not isinstance(task, TaskConfig):
            raise ValueError("a curriculum needs a graph-task data config")
        stage_tasks = cur.stage_tasks(task)
        log_path = os.path.join(cfg.run_dir, "curriculum.json")
        if not cfg.benchmark and os.path.exists(log_path):
            with open(log_path) as f:
                done = json.load(f)
            if done["status"] != "running" and done["curriculum"] == cur.to_dict():
                print(f"{cfg.run_dir}: curriculum already {done['status']} at stage {done['stage'] + 1}; "
                      f"not restarting it", flush=True)
                return {"step": done["stages"][-1]["end_step"], "losses": [], "curriculum": done["status"]}
    end_path = os.path.join(cfg.run_dir, "end.json")
    if cfg.end_logs:
        if cur is not None:
            raise ValueError("--end_logs and --curriculum are exclusive: a curriculum ends the run itself")
        if not cfg.benchmark and os.path.exists(end_path):
            with open(end_path) as f:
                ended = json.load(f)
            if ended["status"] in ("completed", "failed"):
                at = ended["end_step"] if ended["status"] == "completed" else ended["cap"]
                print(f"{cfg.run_dir}: end criterion {ended['status']} at step {at}; not restarting it", flush=True)
                return {"step": at, "losses": [], "end": ended["status"]}
    if cfg.gate_step:
        if cfg.gate_step % cfg.log_interval or cfg.gate_step > cfg.steps:
            raise ValueError(f"gate_step {cfg.gate_step} must be a multiple of log_interval {cfg.log_interval} "
                             f"and at most steps {cfg.steps}")
    gate_path = os.path.join(cfg.run_dir, "gate.json")
    if cfg.gate_step and not cfg.benchmark and os.path.exists(gate_path):
        with open(gate_path) as f:
            gate = json.load(f)
        if not gate["passed"] and gate.get("enforced", True):
            metric = gate.get("metric", "first_query_accuracy")
            print(f"{cfg.run_dir}: failed its gate at step {gate['step']} ({metric} "
                  f"{gate[metric]:.3f}); not restarting it", flush=True)
            return {"step": gate["step"], "losses": [], "gate_failed": True}
    _check_vocab(model_cfg, task, "the training data")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    amp = device.type == "cuda"
    bench = cfg.benchmark
    os.makedirs(cfg.run_dir, exist_ok=True)
    configs = {"model": model_cfg.to_dict(), "train": dataclasses.asdict(cfg), "task": task.to_dict()}
    if cur is not None:
        configs["curriculum"] = cur.to_dict()

    torch.manual_seed(cfg.seed)
    model = LoopedLM(model_cfg).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                                  fused=device.type == "cuda")
    step = 0
    cstate = initial_state(cur) if cur is not None else None
    estate = end_initial_state(cfg, gate_metric(task)) if cfg.end_logs else None
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    if os.path.exists(ckpt_path) and not bench:
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        _check_resume(saved, model_cfg, cfg, task, cur)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        if cur is not None:
            cstate = saved["curriculum_state"]
        if estate is not None:
            if saved.get("end_state") is None:
                raise ValueError(f"{cfg.run_dir} has a checkpoint of a run without --end_logs; "
                                 f"use another run_name or out_dir")
            estate = dict(saved["end_state"], cap=cfg.steps)
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    elif cfg.init_from:
        init_weights(model, cfg.init_from, model_cfg, device, seed=cfg.seed)
        print(f"{cfg.run_dir}: model weights from {cfg.init_from}", flush=True)
    if step == 0 and not bench:
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
            json.dump(configs, f, indent=1)
        if cur is not None:
            write_log(cfg.run_dir, cur, cstate)
        if estate is not None:
            _write_end(cfg.run_dir, estate)
    if step >= cfg.steps:
        print(f"{cfg.run_dir}: already at step {step} of {cfg.steps}", flush=True)
        return {"step": step, "losses": []}

    def checkpoint(milestone: bool = False):
        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                   "model_config": model_cfg.to_dict(), "train_config": dataclasses.asdict(cfg),
                   "task_config": task.to_dict(), "curriculum": cur.to_dict() if cur is not None else None,
                   "curriculum_state": cstate, "end_state": estate}
        _save(ckpt_path, payload)
        if milestone:
            _save(os.path.join(cfg.run_dir, f"model_step_{step}.pt"),
                  {k: payload[k] for k in ("model", "step", "model_config", "train_config", "task_config")})

    diagnostic = isinstance(task, (MqarConfig, InductionConfig))

    def make_loader():
        """The data from the current step on; with a curriculum, the current stage's stream from the
        step within the stage."""
        if diagnostic:
            cls = MqarStream if isinstance(task, MqarConfig) else InductionStream
            stream = cls(task, seed=cfg.stream_seed, batch_size=cfg.batch_size, start=step)
        elif cur is not None:
            k = cstate["stage"]
            stream = TrainStream(stage_tasks[k], seed=cfg.stream_seed, batch_size=cfg.batch_size,
                                 start=step - cstate["stage_start"], allow_small_pool=cfg.allow_small_pool,
                                 stream=stream_of(k))
        else:
            stream = TrainStream(task, seed=cfg.stream_seed, batch_size=cfg.batch_size, start=step,
                                 allow_small_pool=cfg.allow_small_pool)
        return DataLoader(stream, batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                          prefetch_factor=4 if cfg.num_workers > 0 else None, persistent_workers=False)

    loader = make_loader()
    fwd = torch.compile(model) if cfg.compile else model
    pad_multiple = cfg.pad_multiple or (128 if cfg.compile else 1)

    eval_data = {}
    if cfg.eval_interval > 0 and not bench and not diagnostic:  # diagnostics: the stream is held out (no repeats)
        for name in [s for s in cfg.eval_sets.split(",") if s]:
            path = os.path.join(cfg.eval_suite, name)
            if not os.path.exists(os.path.join(path, "meta.json")):
                raise FileNotFoundError(f"evaluation set {path} not found: write the suite first "
                                        f"(python -m looped_lm.dataset_generation.cli write --suite ...)")
            eval_data[name] = load_set(path, cfg.eval_samples, cfg.eval_max_tokens)
            _check_vocab(model_cfg, eval_data[name]["config"], f"evaluation set {path}")
    check_data = {}
    if cur is not None and not bench:  # every stage's check sets, so a missing one fails at the start
        for name in dict.fromkeys(s for st in cur.stages for s in st.check_sets):
            path = os.path.join(cfg.eval_suite, name)
            if not os.path.exists(os.path.join(path, "meta.json")):
                raise FileNotFoundError(f"curriculum check set {path} not found: write the suite first")
            check_data[name] = load_set(path, cur.check_samples, cfg.eval_max_tokens)
            _check_vocab(model_cfg, check_data[name]["config"], f"curriculum check set {path}")

    stop = _Stop()
    old_handlers = {s: signal.signal(s, stop) for s in (signal.SIGUSR1, signal.SIGTERM)}
    logger = None if bench else _Logger(cfg, configs, step)
    if logger is not None and step == 0:
        logger.log({"num_params": model.num_params(), **{f"model/{k}": v for k, v in model.embed_norms().items()}},
                   step=0)

    def run_eval():
        out = {}
        for name, data in eval_data.items():
            r = evaluate_set(model, data, device)
            out.update({f"eval/{name}/accuracy": r["accuracy"], f"eval/{name}/loss": r["loss"],
                        f"eval/{name}/chance": r["chance"], f"eval/{name}/n": r["n"],
                        f"eval/{name}/first_query_accuracy": r["first_query_accuracy"],
                        f"eval/{name}/first_query_chance": r["first_query_chance"]})
            for key in ("first_query_by_depth", "first_query_by_branching"):  # sets mixing d (b) only
                out.update({f"eval/{name}/first_query_accuracy_{k}": s["accuracy"] for k, s in r.get(key, {}).items()})
            out.update({f"eval/{name}/exact_match": r["exact_match"],
                        f"eval/{name}/first_query_exact_match": r["first_query_exact_match"]})
            for key in ("exact_match_by_depth", "first_query_exact_match_by_depth",  # sets mixing depths
                        "exact_match_by_branching", "first_query_exact_match_by_branching"):  # (branchings) only
                metric = key.rsplit("_by_", 1)[0]
                out.update({f"eval/{name}/{metric}_{k}": s["accuracy"] for k, s in r.get(key, {}).items()})
            out.update(level_metrics(r, f"eval/{name}/first_query_"))  # bracketed answers (frontier) only
            kinds = r.get("first_query_token_kinds", {})  # dfs, dfs_sep and path answers only
            for dk, v in kinds.items():
                pre = f"eval/{name}/first_query_" + ("" if len(kinds) == 1 else f"{dk}_")
                out.update({f"{pre}{kind}": x["accuracy"] for kind, x in v.items()})
            out.update(hop_metrics(r, f"eval/{name}/first_query_"))  # strided dfs_term sets only
        out.update({f"model/{k}": v for k, v in model.embed_norms().items()})
        return out

    losses: List[float] = []
    acc, gate_failed = None, False
    t_last, data_wait, step_times, waits = time.time(), 0.0, [], []
    it = iter(loader)
    model.train()
    try:
        while step < cfg.steps:
            t0 = time.time()
            batch = next(it)
            t1 = time.time()
            batch = to_device(pad_to_multiple(batch, pad_multiple), device)
            for g in optimizer.param_groups:
                g["lr"] = lr_at(step, cfg)
            n_step = step_loops(step, cfg)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss, stats = (loss_and_stats(fwd, batch) if n_step is None
                               else loss_and_stats(fwd, batch, n_loops=n_step))
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            data_wait += t1 - t0
            if record_losses:
                losses.append(float(loss.detach()))
            if bench:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                step_times.append(time.time() - t0)
                waits.append(t1 - t0)
                continue
            stats = dict(stats, grad_norm=grad_norm.detach().float(), steps=torch.tensor(1, device=device),
                         clipped=(grad_norm.detach() > cfg.grad_clip).float(),
                         real_tokens=batch["length"].sum().to(device) if "length" in batch else torch.tensor(0),
                         padded_tokens=torch.tensor(batch["tokens"].numel(), device=device))
            acc = stats if acc is None else {k: acc[k] + stats[k] for k in acc}
            if step % cfg.log_interval == 0 or step == cfg.steps:
                a = {k: (v.tolist() if v.dim() else float(v)) for k, v in acc.items()}
                by_db = {}  # first-query accuracy by the query's d and b (graph tasks; bin 0: no d, b)
                for key, prefix in (("depth", "d"), ("branching", "b")):
                    n, k = a[f"first_n_by_{key}"], a[f"first_correct_by_{key}"]
                    by_db.update({f"train/first_query_accuracy_{prefix}{i}": k[i] / n[i]
                                  for i in range(1, len(n)) if n[i] > 0})
                # exact match (every answer token right), all queries and first queries, also by depth
                exact = {}  # (none on tasks without queries: induction)
                if a["exact_n"] > 0:
                    exact = {"train/exact_match": a["exact_correct"] / a["exact_n"],
                             "train/first_query_exact_match": a["first_exact_correct"] / max(1, a["first_n"])}
                n, nf = a["exact_n_by_depth"], a["first_n_by_depth"]
                for i in range(1, len(n)):
                    if n[i] > 0:
                        exact[f"train/exact_match_d{i}"] = a["exact_correct_by_depth"][i] / n[i]
                    if nf[i] > 0:
                        exact[f"train/first_query_exact_match_d{i}"] = a["first_exact_correct_by_depth"][i] / nf[i]
                if cur is not None:
                    exact.update({"curriculum/stage": cstate["stage"] + 1,
                                  "curriculum/stage_step": step - cstate["stage_start"]})
                dt = time.time() - t_last
                metric = gate_metric(task)  # the gate's and the end criterion's
                value = (a["final_correct"] / max(1, a["final_n"]) if metric == "final_accuracy"
                         else a["first_correct"] / max(1, a["first_n"]))
                if estate is not None and end_after_log(estate, step, value):
                    _write_end(cfg.run_dir, estate)
                    print(f"step {step}: {metric} above {estate['threshold']} for {estate['logs']} logs "
                          f"(from step {estate['crossing_step']}); ending at step {estate['end_step']}", flush=True)
                if cfg.gate_step and step == cfg.gate_step:
                    gate = {"step": step, "metric": metric, metric: value, "threshold": cfg.gate_threshold,
                            "passed": value > cfg.gate_threshold, "enforced": cfg.gate_enforce,
                            "init_from": cfg.init_from}
                    with open(gate_path, "w") as f:
                        json.dump(gate, f, indent=1)
                    logger.log({f"gate/{metric}": value, "gate/passed": int(gate["passed"])}, step=step)
                    gate_failed = cfg.gate_enforce and not gate["passed"]
                logger.log({"train/loss": a["loss_sum"] / max(1, a["loss_tokens"]),
                            "train/final_loss": a["final_loss_sum"] / max(1, a["final_n"]),
                            "train/final_accuracy": a["final_correct"] / max(1, a["final_n"]),
                            "train/first_query_accuracy": a["first_correct"] / max(1, a["first_n"]),
                            "train/end_accuracy": a["end_correct"] / max(1, a["end_n"]),
                            **({"train/after_special_accuracy": a["after_special_correct"] / max(1, a["after_special_n"]),
                                "train/other_accuracy": a["other_correct"] / max(1, a["other_n"]),
                                "train/after_special_share": a["after_special_n"] / max(1, a["final_n"]),
                                "train/supervised_fraction": a["loss_tokens"] / max(1, a["real_tokens"])}
                               if "after_special_n" in a else {}), **by_db, **exact,
                            "train/grad_norm": a["grad_norm"] / a["steps"], "train/clip_fraction": a["clipped"] / a["steps"],
                            "train/lr": lr_at(step - 1, cfg),
                            "train/tokens_per_s": a["real_tokens"] / dt, "train/padded_tokens_per_s": a["padded_tokens"] / dt,
                            "train/step_time": dt / a["steps"], "train/data_wait": data_wait / a["steps"]}, step=step)
                acc, t_last, data_wait = None, time.time(), 0.0
            if gate_failed:
                print(f"gate failed at step {step}: {gate['metric']} {gate[gate['metric']]:.3f}, "
                      f"not above {cfg.gate_threshold}; stopping without a checkpoint", flush=True)
                break
            stage_event = None
            if cur is not None and (step - cstate["stage_start"]) % cur.check_interval == 0 \
                    and step > cstate["stage_start"]:
                k = cstate["stage"]
                sets = cur.stages[k].check_sets
                values, logged = {}, {}
                for name in sets:  # in order, up to the first below the threshold
                    r = evaluate_set(model, check_data[name], device)
                    values[name] = r[cur.check_metric]
                    if len(sets) == 1:
                        logged.update(level_metrics(r, "curriculum/check_"))
                    else:
                        logged.update({f"curriculum/check/{name}": values[name],
                                       **level_metrics(r, f"curriculum/check/{name}_")})
                    if values[name] < cur.threshold:
                        break
                value = min(values.values())
                stage_event = after_check(cur, cstate, step, values)
                logger.log({"curriculum/check": value, "curriculum/check_stage": k + 1, **logged}, step=step)
                t_last = time.time()
                if stage_event is not None:
                    write_log(cfg.run_dir, cur, cstate)
                    print(f"step {step}: stage {k + 1} ({cur.stages[k].name}) {stage_event}, "
                          f"{cur.check_metric} {value:.3f}", flush=True)
                if stage_event == "advanced":  # the next stage's stream, from its step 0
                    checkpoint(milestone=True)  # the weights that passed the stage (model_step_N.pt)
                    del it
                    loader = make_loader()
                    it = iter(loader)
            cur_done = cstate is not None and cstate["status"] != "running"
            end_done = estate is not None and estate["status"] == "met" and step >= estate["end_step"]
            if end_done:
                estate["status"] = "completed"
                _write_end(cfg.run_dir, estate)
            elif estate is not None and step == cfg.steps and estate["status"] != "completed":
                estate["status"] = "failed"
                _write_end(cfg.run_dir, estate)
            if cfg.eval_interval > 0 and (step % cfg.eval_interval == 0 or step == cfg.steps or stage_event
                                          or end_done):
                logger.log(run_eval(), step=step)  # also at every stage change; norms even without sets
                t_last = time.time()
            done = (step == cfg.steps or stop.requested or (stop_after is not None and step >= stop_after) or cur_done
                    or end_done)
            if done or (cfg.ckpt_interval and step % cfg.ckpt_interval == 0) or \
                    (cfg.keep_interval and step % cfg.keep_interval == 0):
                checkpoint(milestone=bool(cfg.keep_interval and step % cfg.keep_interval == 0) or step == cfg.steps
                           or cur_done or end_done)
            if cur_done:
                print(f"curriculum {cstate['status']} at step {step}", flush=True)
                break
            if end_done:
                print(f"end criterion completed at step {step}", flush=True)
                break
            if estate is not None and estate["status"] == "failed":
                print(f"end criterion failed: {estate['metric']} not above {estate['threshold']} for "
                      f"{estate['logs']} logs followed by {estate['extra']} steps within {cfg.steps} steps", flush=True)
            if stop.requested:
                print(f"{stop.requested}: checkpoint saved at step {step}, stopping", flush=True)
                break
            if stop_after is not None and step >= stop_after:
                break
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)
        if logger is not None:
            logger.finish()
    finished = (step >= cfg.steps or (cstate is not None and cstate["status"] != "running")
                or (estate is not None and estate["status"] == "completed"))
    result = {"step": step, "losses": losses, "gate_failed": gate_failed,
              "curriculum": cstate["status"] if cstate is not None else None,
              "end": estate["status"] if estate is not None else None,
              "interrupted": bool(stop.requested) and not finished and not gate_failed}
    if bench:
        skip = min(30, len(step_times) // 3)
        st, wt = step_times[skip:], waits[skip:]
        result["benchmark"] = {
            "num_params": model.num_params(), "steps_timed": len(st),
            "step_time_median": statistics.median(st), "step_time_mean": statistics.mean(st),
            "data_wait_median": statistics.median(wt),
            "max_memory_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0}
        print(json.dumps(result["benchmark"]), flush=True)
    return result


# ---------------------------------------------------------------------------- command line
def _add_fields(parser: argparse.ArgumentParser, cls, seen: set):
    for f in dataclasses.fields(cls):
        if f.name in seen:
            raise ValueError(f"option {f.name} defined twice")
        seen.add(f.name)
        if f.type in (bool, "bool"):
            parser.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            parser.add_argument(f"--{f.name}", type=typ, default=f.default)


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    seen = set()
    _add_fields(p, TrainConfig, seen)
    _add_fields(p, ModelConfig, seen)
    a = vars(p.parse_args(argv))
    cfg = TrainConfig(**{f.name: a[f.name] for f in dataclasses.fields(TrainConfig)})
    model_cfg = ModelConfig(**{f.name: a[f.name] for f in dataclasses.fields(ModelConfig)})
    return cfg, model_cfg


def main(argv=None):
    cfg, model_cfg = parse_args(argv)
    if cfg.benchmark:
        cfg = dataclasses.replace(cfg, eval_interval=0)
    result = train(cfg, model_cfg)
    if result.get("gate_failed"):
        return GATE_FAILED
    if result.get("curriculum") == "failed":
        return CURRICULUM_FAILED
    if result.get("end") == "failed":
        return END_FAILED
    if result.get("interrupted"):
        return INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
