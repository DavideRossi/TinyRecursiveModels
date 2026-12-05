"""Train a looped LM on p-hop induction from scratch (README.md): per-position targets, one p per run.

    python -m looped_lm.phop.train_phop --run_name NAME --p 16 [--target all|last] [--sampler norepeat|saunshi]
        [--train_size N] [--steps 20000] [--core_layers L --n_loops n --input_injection true|false] ...

Every position whose hop is defined has a target (target "all"; "last": the last position only);
the model reads the symbols and predicts hop_p at each position with its (tied) head over the
alphabet. This is classification per position, not next-token prediction. Evaluation on a fixed
held-out set (the same for every run): accuracy over the positions with a defined hop (acc_all)
and at the last position (acc_last); the run's metric is acc_last for target "last", acc_all
otherwise. Early stop (stop_logs > 0): stop_extra steps after the metric has been >= stop_threshold
for stop_logs consecutive evaluations. Writes metrics.jsonl, ckpt_latest.pt (resumed when the run
is started again) and, at the end, result.json; a run with result.json is done and not restarted.
"""
import argparse
import dataclasses
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..model import LoopedLM, ModelConfig
from ..train import _add_fields, lr_at, param_groups
from .data import PhopConfig, batch, train_indices

EVAL_SEED = 12345  # the held-out set: split "eval", this seed, indices 0 ... eval_samples - 1
OPTIMIZERS = ("adafactor", "adamw")


@dataclasses.dataclass
class PhopTrainConfig:
    run_name: str = "phop"
    out_dir: str = "checkpoints/phop"
    p: int = 16
    alphabet: int = 4
    length: int = 256
    sampler: str = "norepeat"
    target: str = "all"
    train_size: int = 0                  # 0: every sample new; else a finite training set, cycled
    seed: int = 0                        # model initialization and training stream
    batch_size: int = 256
    steps: int = 20000                   # the cap (and the length of the cosine schedule)
    lr: float = 1e-3
    warmup_steps: int = 2000
    min_lr_ratio: float = 0.0
    optimizer: str = "adafactor"
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_samples: int = 4096
    log_interval: int = 100
    ckpt_interval: int = 2000
    stop_threshold: float = 0.99
    stop_logs: int = 3                   # 0: no early stop
    stop_extra: int = 2000
    success_threshold: float = 0.9
    compile: bool = True
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0                 # > 0: time this many steps, print the step time, write nothing

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def data(self) -> PhopConfig:
        return PhopConfig(p=self.p, alphabet=self.alphabet, length=self.length, sampler=self.sampler,
                          target=self.target, train_size=self.train_size)


class PhopStream(IterableDataset):
    """Training batches start, start + 1, ...: batch j holds training indices j*B ... (train_indices),
    the same for any number of workers (worker w makes batches w, w + W, ...)."""

    def __init__(self, data: PhopConfig, seed: int, batch_size: int, start: int):
        self.data, self.seed, self.batch_size, self.start = data, seed, batch_size, start

    def __iter__(self):
        info = get_worker_info()
        w, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        j = self.start + w
        while True:
            x, y = batch(self.data, "train", self.seed, train_indices(self.data, j, self.batch_size))
            yield torch.from_numpy(x), torch.from_numpy(y)
            j += nw


def loss_on(model, x: torch.Tensor, y: torch.Tensor):
    """Cross-entropy over the positions with a target (y >= 0), and the logits [B, n, alphabet]."""
    logits = model.head(model(x)).float()
    m = y >= 0
    return F.cross_entropy(logits[m], y[m]), logits


@torch.no_grad()
def evaluate(model, eval_x: torch.Tensor, eval_y: torch.Tensor, device, amp: bool, bs: int = 512) -> dict:
    """acc_all / loss_all over every position with a defined hop, acc_last / loss_last at the last
    position (where defined)."""
    was = model.training
    model.eval()
    ok_all = n_all = ok_last = n_last = 0
    loss_all = loss_last = 0.0
    for i in range(0, len(eval_x), bs):
        x, y = eval_x[i:i + bs].to(device), eval_y[i:i + bs].to(device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            logits = model.head(model(x)).float()
        m = y >= 0
        pred = logits.argmax(-1)
        ok_all += int((pred[m] == y[m]).sum())
        n_all += int(m.sum())
        loss_all += float(F.cross_entropy(logits[m], y[m], reduction="sum"))
        ml = m[:, -1]
        ok_last += int((pred[ml, -1] == y[ml, -1]).sum())
        n_last += int(ml.sum())
        if ml.any():
            loss_last += float(F.cross_entropy(logits[ml, -1], y[ml, -1], reduction="sum"))
    model.train(was)
    return {"eval/acc_all": ok_all / max(n_all, 1), "eval/acc_last": ok_last / max(n_last, 1),
            "eval/loss_all": loss_all / max(n_all, 1), "eval/loss_last": loss_last / max(n_last, 1),
            "eval/n_all": n_all, "eval/n_last": n_last}


def make_optimizer(model, cfg: PhopTrainConfig):
    if cfg.optimizer == "adafactor":
        return torch.optim.Adafactor(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.95))
    raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {cfg.optimizer!r}")


def summarize(rows: list, cfg: PhopTrainConfig, end_step: int, stopped: bool) -> dict:
    """result.json from the logged rows: the final evaluation, the first steps at which the run's
    metric reached success_threshold and stop_threshold, its maximum, and whether the training loss
    was still decreasing at the end (mean of the logged train/loss over the last 2,000 steps against
    the 2,000 before: loss_rel_drop, decreasing if > 1%)."""
    metric = "eval/acc_last" if cfg.target == "last" else "eval/acc_all"
    evals = [r for r in rows if metric in r]
    first = lambda thr: next((r["step"] for r in evals if r[metric] >= thr), None)  # noqa: E731
    train = [(r["step"], r["train/loss"]) for r in rows if "train/loss" in r]
    last = [l for s, l in train if s > end_step - 2000]
    prev = [l for s, l in train if end_step - 4000 < s <= end_step - 2000]
    drop = (statistics.mean(prev) - statistics.mean(last)) / statistics.mean(prev) if last and prev else None
    final = evals[-1] if evals else {}
    return {"run": cfg.run_name, "p": cfg.p, "metric": metric, "final": final.get(metric),
            "final_eval": final, "max": max((r[metric] for r in evals), default=None),
            "success": bool(final and final[metric] >= cfg.success_threshold),
            "steps_to_success": first(cfg.success_threshold), "steps_to_stop_threshold": first(cfg.stop_threshold),
            "end_step": end_step, "stopped_early": stopped, "loss_rel_drop": drop,
            "loss_decreasing": bool(drop is not None and drop > 0.01)}


def train_phop(cfg: PhopTrainConfig, model_cfg: ModelConfig, stop_after: int = None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after: stop with a checkpoint
    and no result once this step is reached, as if interrupted (tests)."""
    model_cfg = dataclasses.replace(model_cfg, vocab_size=cfg.alphabet, max_positions=cfg.length)
    data = cfg.data()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.manual_seed(cfg.seed)
    model = LoopedLM(model_cfg).to(device)
    opt = make_optimizer(model, cfg)
    step, stop = 0, {"run": 0, "met_step": None}
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    if not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            step, stop = ck["step"], ck["stop"]
            print(f"resumed {cfg.run_dir} at step {step}", flush=True)
        else:
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"train": dataclasses.asdict(cfg), "model": model_cfg.to_dict()}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    eval_x = eval_y = None
    if not bench:
        ex, ey = batch(dataclasses.replace(data, target="all"), "eval", EVAL_SEED, range(cfg.eval_samples))
        eval_x, eval_y = torch.from_numpy(ex), torch.from_numpy(ey)
    fwd = torch.compile(model) if cfg.compile and device.type == "cuda" else model
    loader = DataLoader(PhopStream(data, cfg.seed, cfg.batch_size, step), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    def save():
        if not bench:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "stop": stop,
                        "model_config": model_cfg.to_dict(), "train_config": dataclasses.asdict(cfg)}, ckpt_path)

    metric = "eval/acc_last" if cfg.target == "last" else "eval/acc_all"
    cap = cfg.bench_steps if bench else cfg.steps
    losses, times, stopped = [], [], False
    model.train()
    while step < cap:
        t0 = time.time()
        x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss, _ = loss_on(fwd, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        losses.append(loss.item())
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": sum(losses) / len(losses), "lr": lr_at(step - 1, cfg),
                 "time/step_ms": 1000 * statistics.median(times)})
            losses, times = [], []
        if step % cfg.eval_interval == 0 or step == cap:
            r = evaluate(model, eval_x, eval_y, device, amp)
            log({"step": step, **r})
            print(f"step {step}: acc_all {r['eval/acc_all']:.4f} acc_last {r['eval/acc_last']:.4f}", flush=True)
            if cfg.stop_logs > 0 and stop["met_step"] is None:
                stop["run"] = stop["run"] + 1 if r[metric] >= cfg.stop_threshold else 0
                if stop["run"] >= cfg.stop_logs:
                    stop["met_step"] = step
            if stop["met_step"] is not None and step >= stop["met_step"] + cfg.stop_extra and step < cap:
                stopped = True  # at an evaluation step: the last evaluation is this step's
                break
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {cfg.bench_steps} steps, median step time {ms:.1f} ms over the last {len(half)} "
              f"(effective depth {model_cfg.effective_depth}, width {model_cfg.width}, batch {cfg.batch_size})", flush=True)
        return {"step_ms": ms}
    save()
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    res = summarize(rows, cfg, step, stopped)
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{cfg.run_name}: final {res['final']:.4f}, success {res['success']}, end step {step}"
          f"{' (early stop)' if stopped else ''}", flush=True)
    return res


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.phop.train_phop", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    seen = set()
    _add_fields(p, PhopTrainConfig, seen)
    _add_fields(p, ModelConfig, seen)
    a = vars(p.parse_args(argv))
    cfg = PhopTrainConfig(**{f.name: a[f.name] for f in dataclasses.fields(PhopTrainConfig)})
    model_cfg = ModelConfig(**{f.name: a[f.name] for f in dataclasses.fields(ModelConfig)})
    return cfg, model_cfg


def main(argv=None):
    cfg, model_cfg = parse_args(argv)
    train_phop(cfg, model_cfg)


if __name__ == "__main__":
    sys.exit(main())
