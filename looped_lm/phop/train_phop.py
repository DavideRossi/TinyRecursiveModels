"""Train a looped LM on p-hop induction from scratch (README.md): per-position targets, one p per
run, or a uniform mixture of k in 0 ... k_max with k given as a prefix token (--k_max, Sanford et
al.'s protocol).

    python -m looped_lm.phop.train_phop --run_name NAME --p 16 [--target all|last] [--sampler norepeat|saunshi]
        [--train_size N] [--steps 20000] [--core_layers L --n_loops n --input_injection true|false] ...
    python -m looped_lm.phop.train_phop --run_name NAME --k_max 16 --length 98 ...

Mixed k: the loss and the predictions use the alphabet's logits only; the evaluation adds the
accuracy per k (acc_k{k}), and result.json the final accuracy per k, the largest k solved (every
k' <= k at >= success_threshold) and when each k was first solved. Looped models (n_loops > 1)
write loop_stats.json: RMS of the core's state after each iteration and its cosine with the
injected e, at initialization and at the end.

Every position whose hop is defined has a target (target "all"; "last": the last position only);
the model reads the symbols and predicts hop_p at each position with its (tied) head over the
alphabet. This is classification per position, not next-token prediction. Evaluation on a fixed
held-out set (the same for every run): accuracy over the positions with a defined hop (acc_all)
and at the last position (acc_last); the run's metric is acc_last for target "last", acc_all
otherwise. Early stop (stop_logs > 0): stop_extra steps after the stop value has been >=
stop_threshold for stop_logs consecutive evaluations; the stop value is the run's metric, or with
mixed k the lowest accuracy over k (every k at >= stop_threshold). Plateau stop (mixed k,
plateau_window > 0): the run ends once plateau_window steps have passed since its last progress,
an evaluation whose largest k solved differs from the anchor's or where some k's accuracy differs
from the anchor's by more than plateau_delta (the anchor: the first evaluation, then each progress
evaluation). result.json records stop_reason (all_solved, plateau, cap, aborted), the last progress
step and the steps flat since, and solved_k, every k at >= success_threshold (holes included).
A run with a constant lr after warm-up (min_lr_ratio 1) is extended when started again with a
larger --steps, if it ended at its cap, or on the plateau stop and the new window would not stop it
at once (--plateau_window 0: off; or longer than the steps it had been flat); result.json then
lists the earlier ends (extended_from). Writes metrics.jsonl, ckpt_latest.pt (resumed when the run
is started again) and, at the end, result.json; a run with result.json is done and not restarted.
"""
import argparse
import collections
import dataclasses
import json
import math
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
LOOP_STATS_SAMPLES = 64  # held-out sequences for loop_stats (looped models: at init and at the end)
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
    k_max: int = -1                      # >= 0: mixed k in 0 ... k_max with a k token (Sanford et al.); p unused
    seed: int = 0                        # model initialization and training stream
    batch_size: int = 256
    steps: int = 20000                   # the cap (and the length of the cosine schedule)
    lr: float = 1e-3
    warmup_steps: int = 2000
    min_lr_ratio: float = 0.0
    optimizer: str = "adafactor"
    adafactor_scale: bool = False        # false: each step is lr (per element, after normalization);
    #                                      true: torch's default, lr x max(1e-3, RMS(parameter))
    weight_decay: float = 0.0
    beta1: float = 0.9                   # AdamW
    beta2: float = 0.999
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_samples: int = 4096
    log_interval: int = 100
    ckpt_interval: int = 2000
    stop_threshold: float = 0.99
    stop_logs: int = 3                   # 0: no early stop
    stop_extra: int = 2000
    plateau_window: int = 0              # mixed k, > 0: stop after this many steps without progress
    plateau_delta: float = 0.05          # progress: largest k solved changes, or some k's accuracy by > this
    success_threshold: float = 0.9
    abort_step: int = 20000              # long runs: abort here if the training loss is still at chance
    abort_tolerance: float = 0.02        # ... within this fraction of ln(alphabet) (mean over the last 1,000 steps)
    stop_after: int = 0                  # > 0: a smoke test; stop here (the real schedule), write smoke.json
    #                                      (passed: the run's metric >= success_threshold)
    compile: bool = True
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0                 # > 0: time this many steps, print the step time, write nothing

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def data(self) -> PhopConfig:
        return PhopConfig(p=self.p, alphabet=self.alphabet, length=self.length, sampler=self.sampler,
                          target=self.target, train_size=self.train_size, k_max=self.k_max)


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


def loss_on(model, x: torch.Tensor, y: torch.Tensor, classes: int = None):
    """Cross-entropy over the positions with a target (y >= 0), and the logits [B, n, classes]: the
    first `classes` logits (the alphabet; the k tokens of mixed k are never predicted)."""
    logits = model.head(model(x)).float()[..., :classes]
    m = y >= 0
    return F.cross_entropy(logits[m], y[m]), logits


@torch.no_grad()
def evaluate(model, eval_x: torch.Tensor, eval_y: torch.Tensor, device, amp: bool, bs: int = 512,
             classes: int = None, k_max: int = -1) -> dict:
    """acc_all / loss_all over every position with a defined hop, acc_last / loss_last at the last
    position (where defined); mixed k (k_max >= 0, k = first token - classes): also acc_k{k} and
    n_k{k} over the defined positions of the sequences with that k (Sanford et al.'s per-k metric)."""
    was = model.training
    model.eval()
    ok_all = n_all = ok_last = n_last = 0
    loss_all = loss_last = 0.0
    ok_k = torch.zeros(max(k_max + 1, 0), dtype=torch.long)
    n_k = torch.zeros_like(ok_k)
    for i in range(0, len(eval_x), bs):
        x, y = eval_x[i:i + bs].to(device), eval_y[i:i + bs].to(device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            logits = model.head(model(x)).float()[..., :classes]
        m = y >= 0
        pred = logits.argmax(-1)
        ok_all += int((pred[m] == y[m]).sum())
        n_all += int(m.sum())
        if k_max >= 0:
            k = (x[:, 0] - classes).cpu()
            ok_k.index_add_(0, k, ((pred == y) & m).sum(1).cpu())
            n_k.index_add_(0, k, m.sum(1).cpu())
        loss_all += float(F.cross_entropy(logits[m], y[m], reduction="sum"))
        ml = m[:, -1]
        ok_last += int((pred[ml, -1] == y[ml, -1]).sum())
        n_last += int(ml.sum())
        if ml.any():
            loss_last += float(F.cross_entropy(logits[ml, -1], y[ml, -1], reduction="sum"))
    model.train(was)
    out = {"eval/acc_all": ok_all / max(n_all, 1), "eval/acc_last": ok_last / max(n_last, 1),
           "eval/loss_all": loss_all / max(n_all, 1), "eval/loss_last": loss_last / max(n_last, 1),
           "eval/n_all": n_all, "eval/n_last": n_last}
    for k in range(k_max + 1):
        out[f"eval/acc_k{k}"] = int(ok_k[k]) / max(int(n_k[k]), 1)
        out[f"eval/n_k{k}"] = int(n_k[k])
    return out


def per_k(ev: dict, k_max: int) -> list:
    """[acc_k0, acc_k1, ...] from an evaluation row."""
    return [ev[f"eval/acc_k{k}"] for k in range(k_max + 1)]


def largest_k_solved(accs: list, threshold: float) -> int:
    """The largest k such that every k' <= k has accuracy >= threshold (-1 if k = 0 fails)."""
    k = -1
    while k + 1 < len(accs) and accs[k + 1] >= threshold:
        k += 1
    return k


@torch.no_grad()
def loop_stats(model, tokens: torch.Tensor) -> dict:
    """The core's states: for each iteration i, RMS(s_i), RMS(s_i) / RMS(e) and the mean cosine
    (per token) between s_i and e (e: the prelude's output, the injected input). With additive
    injection s_i holds i copies of e; with none or a linear map it does not."""
    was = model.training
    model.eval()
    e, states = model.loop_states(tokens)
    rms = lambda t: float(t.float().pow(2).mean().sqrt())  # noqa: E731
    out = {"rms_e": rms(e), "rms": [], "rms_ratio": [], "cos_e": []}
    for s in states:
        out["rms"].append(rms(s))
        out["rms_ratio"].append(rms(s) / rms(e))
        out["cos_e"].append(float(F.cosine_similarity(s.float(), e.float(), dim=-1).mean()))
    model.train(was)
    return out


def make_optimizer(model, cfg: PhopTrainConfig):
    if cfg.optimizer == "adafactor":
        # torch's step is max(eps2, RMS(parameter)) x min(lr, 1/sqrt(t)): with eps2 = 1 (and RMS < 1)
        # the step is lr itself; with its default eps2 = 1e-3 it is lr x RMS(parameter), about 50x
        # smaller than lr at our initialization (std 0.02), which left the first validation at chance
        eps = (None, 1e-3) if cfg.adafactor_scale else (None, 1.0)
        return torch.optim.Adafactor(model.parameters(), lr=cfg.lr, eps=eps, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {cfg.optimizer!r}")


SPIKE_RISE = 0.2  # a loss spike: a logged window whose mean loss is > 20% above the previous window's


SPIKE_FLOOR = 0.05  # ... and by more than 0.05 nats (relative rises on losses near 0 are noise)
DECREASE_FLOOR = 0.01  # "still decreasing": relative drop > 1% and absolute drop > 0.01 nats


def loss_spikes(rows: list, after: int = 1000) -> list:
    """[(step, window mean, previous window mean, largest single-step loss)] of the logged windows
    after step `after` whose mean training loss rose by more than SPIKE_RISE and by more than
    SPIKE_FLOOR nats over the previous one."""
    train = [r for r in rows if "train/loss" in r]
    return [(b["step"], b["train/loss"], a["train/loss"], b.get("train/loss_max"))
            for a, b in zip(train, train[1:])
            if b["step"] > after and b["train/loss"] > (1 + SPIKE_RISE) * a["train/loss"]
            and b["train/loss"] - a["train/loss"] > SPIKE_FLOOR]


def stop_value(ev: dict, cfg: PhopTrainConfig) -> float:
    """What the early stop compares with stop_threshold: the run's metric, or with mixed k the lowest
    accuracy over k = 0 ... k_max."""
    if cfg.k_max >= 0:
        return min(per_k(ev, cfg.k_max))
    return ev["eval/acc_last" if cfg.target == "last" else "eval/acc_all"]


def stop_reason(res: dict) -> str:
    """How a finished run ended: its stop_reason, or for results written before it existed,
    aborted / all_solved (the early stop) / cap."""
    if res.get("stop_reason"):
        return res["stop_reason"]
    return "aborted" if res.get("abort_reason") else "all_solved" if res.get("stopped_early") else "cap"


def extendable(res: dict, cfg: PhopTrainConfig) -> bool:
    """Whether a finished run continues under cfg: a larger --steps than its end, and it ended at its
    cap, or on the plateau stop and cfg's window would not stop it at once (window off, or longer
    than the steps it had been flat). The lr condition is checked by the caller."""
    if cfg.steps <= res.get("end_step", cfg.steps):
        return False
    reason = stop_reason(res)
    if reason == "plateau":
        lp = res.get("last_progress_step")
        return cfg.plateau_window == 0 or (lp is not None and res["end_step"] - lp < cfg.plateau_window)
    return reason == "cap"


def solved_ks(accs: list, threshold: float) -> list:
    """Every k with accuracy >= threshold (holes included, unlike largest_k_solved)."""
    return [k for k, a in enumerate(accs) if a >= threshold]


def k_ranges(ks: list) -> str:
    """[0, 1, 2, 3, 5, 6, 9] -> "0-3,5-6,9"; "-" for none."""
    out, start = [], None
    for i, k in enumerate(ks):
        if start is None:
            start = k
        if i + 1 == len(ks) or ks[i + 1] != k + 1:
            out.append(f"{start}" if start == k else f"{start}-{k}")
            start = None
    return ",".join(out) or "-"


def eval_history(rows: list, k_max: int, upto: int = None) -> list:
    """[(step, accuracy per k)] of the logged evaluations in step order, one per step (the last
    logged: a resumed run logs again the steps after its checkpoint), up to step `upto`."""
    by = {r["step"]: per_k(r, k_max) for r in rows if "eval/acc_k0" in r and (upto is None or r["step"] <= upto)}
    return sorted(by.items())


def last_progress(history: list, threshold: float, delta: float):
    """The step of the last progress evaluation (None without evaluations): one whose largest k
    solved (at threshold) differs from the anchor's, or where some k's accuracy differs from the
    anchor's by more than delta. The anchor is the first evaluation, then each progress one."""
    if not history:
        return None
    anchor = history[0]
    for step, accs in history[1:]:
        if (largest_k_solved(accs, threshold) != largest_k_solved(anchor[1], threshold)
                or max(abs(a - b) for a, b in zip(accs, anchor[1])) > delta):
            anchor = (step, accs)
    return anchor[0]


def summarize(rows: list, cfg: PhopTrainConfig, end_step: int, stopped: bool) -> dict:
    """result.json from the logged rows: the final evaluation, the first steps at which the run's
    metric reached success_threshold and stop_threshold, its maximum, and whether the training loss
    was still decreasing at the end (mean of the logged train/loss over the last 2,000 steps against
    the 2,000 before: loss_rel_drop and loss_abs_drop, decreasing if > 1% and > DECREASE_FLOOR
    nats)."""
    metric = "eval/acc_last" if cfg.target == "last" else "eval/acc_all"
    evals = [r for r in rows if metric in r]
    first = lambda thr: next((r["step"] for r in evals if r[metric] >= thr), None)  # noqa: E731
    train = [(r["step"], r["train/loss"]) for r in rows if "train/loss" in r]
    last = [l for s, l in train if s > end_step - 2000]
    prev = [l for s, l in train if end_step - 4000 < s <= end_step - 2000]
    absdrop = statistics.mean(prev) - statistics.mean(last) if last and prev else None
    drop = absdrop / statistics.mean(prev) if absdrop is not None else None
    final = evals[-1] if evals else {}
    res = {"run": cfg.run_name, "p": cfg.p, "metric": metric, "final": final.get(metric),
           "final_eval": final, "max": max((r[metric] for r in evals), default=None),
           "success": bool(final and final[metric] >= cfg.success_threshold),
           "steps_to_success": first(cfg.success_threshold), "steps_to_stop_threshold": first(cfg.stop_threshold),
           "end_step": end_step, "stopped_early": stopped, "loss_rel_drop": drop, "loss_abs_drop": absdrop,
           "loss_decreasing": bool(drop is not None and drop > 0.01 and absdrop > DECREASE_FLOOR)}
    if cfg.k_max >= 0 and final:
        # mixed k: per-k accuracy, the largest k solved (every k' <= k at >= success_threshold), and
        # for each k the first evaluation step at which the largest k solved was >= k
        accs = per_k(final, cfg.k_max)
        lp = last_progress(eval_history(rows, cfg.k_max, end_step), cfg.success_threshold, cfg.plateau_delta)
        res.update({"p": None, "k_max": cfg.k_max, "acc_per_k": accs, "loss_spikes": loss_spikes(rows),
                    "last_progress_step": lp, "flat_steps": end_step - lp if lp is not None else None,
                    "largest_k_solved": largest_k_solved(accs, cfg.success_threshold),
                    "solved_k": solved_ks(accs, cfg.success_threshold),
                    "success": largest_k_solved(accs, cfg.success_threshold) == cfg.k_max,
                    "steps_to_stop_threshold": next((r["step"] for r in evals
                                                     if stop_value(r, cfg) >= cfg.stop_threshold), None),
                    "first_step_solved_k": [next((r["step"] for r in evals
                                                  if largest_k_solved(per_k(r, cfg.k_max), cfg.success_threshold) >= k),
                                                 None) for k in range(cfg.k_max + 1)]})
    return res


def train_phop(cfg: PhopTrainConfig, model_cfg: ModelConfig, stop_after: int = None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after (or cfg.stop_after): stop
    with a checkpoint and no result once this step is reached, and write smoke.json (the training
    loss over the last 200 steps against chance, and an evaluation): a smoke test, or an
    interruption in tests. Abort rule: at abort_step (if before the cap), a training loss (mean of
    the last 1,000 steps) within abort_tolerance of ln(alphabet) ends the run, with abort_reason in
    result.json."""
    data = cfg.data()
    model_cfg = dataclasses.replace(model_cfg, vocab_size=data.vocab_size, max_positions=data.seq_len)
    classes = cfg.alphabet
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    extending, done = False, None
    if not bench and os.path.exists(result_path):
        with open(result_path) as f:
            done = json.load(f)
        if not (extendable(done, cfg) and os.path.exists(ckpt_path)):
            print(f"{cfg.run_dir}: done ({result_path})", flush=True)
            return done
        if cfg.min_lr_ratio != 1.0:
            print(f"{cfg.run_dir}: ended at step {done['end_step']} ({stop_reason(done)}); not extended to "
                  f"{cfg.steps}: the lr schedule depends on --steps (extension needs a constant lr, "
                  f"--min_lr_ratio 1)", flush=True)
            return done
        extending = True
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.manual_seed(cfg.seed)
    model = LoopedLM(model_cfg).to(device)
    opt = make_optimizer(model, cfg)
    step, stop = 0, {"run": 0, "met_step": None}
    history = []  # [(step, accuracy per k)]: the plateau stop
    if not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            step, stop = ck["step"], ck["stop"]
            print(f"{'extending' if extending else 'resumed'} {cfg.run_dir} at step {step}"
                  + (f" to {cfg.steps} (it ended: {stop_reason(done)}"
                     + (f", plateau window now {cfg.plateau_window or 'off'}" if stop_reason(done) == "plateau"
                        else "") + ")" if extending else ""), flush=True)
            if extending:  # the training config now holds the new cap
                with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                    json.dump({"train": dataclasses.asdict(cfg), "model": model_cfg.to_dict()}, f, indent=1)
            if cfg.k_max >= 0:
                with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
                    history = eval_history([json.loads(line) for line in f], cfg.k_max, step)
        else:
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"train": dataclasses.asdict(cfg), "model": model_cfg.to_dict()}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    eval_x = eval_y = None
    if not bench:
        ex, ey = batch(dataclasses.replace(data, target="all"), "eval", EVAL_SEED, range(cfg.eval_samples))
        eval_x, eval_y = torch.from_numpy(ex), torch.from_numpy(ey)
    stats_path = os.path.join(cfg.run_dir, "loop_stats.json")
    looped = model_cfg.n_loops > 1 and not bench
    if looped and step == 0:  # the core's states at initialization (README: injection)
        with open(stats_path, "w") as f:
            json.dump({"init": loop_stats(model, eval_x[:LOOP_STATS_SAMPLES].to(device))}, f, indent=1)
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
    stop_after = stop_after or cfg.stop_after or None
    chance = math.log(cfg.alphabet)
    losses, times, stopped, abort, plateau = [], [], False, None, False
    recent = collections.deque(maxlen=1000)  # the last 1,000 training losses (abort rule, smoke test)
    model.train()
    while step < cap:
        t0 = time.time()
        x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss, _ = loss_on(fwd, x, y, classes)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        losses.append(loss.item())
        recent.append(losses[-1])
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": sum(losses) / len(losses), "train/loss_max": max(losses),
                 "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses, times = [], []
        if step % cfg.eval_interval == 0 or step == cap:
            r = evaluate(model, eval_x, eval_y, device, amp, classes=classes, k_max=cfg.k_max)
            if looped:  # the core's states during training (README: injection)
                ls = loop_stats(model, eval_x[:LOOP_STATS_SAMPLES].to(device))
                r = {**r, "loop/rms_ratio": ls["rms_ratio"], "loop/cos_e": ls["cos_e"]}
            log({"step": step, **r})
            print(f"step {step}: acc_all {r['eval/acc_all']:.4f} acc_last {r['eval/acc_last']:.4f}"
                  + (f" largest k solved {largest_k_solved(per_k(r, cfg.k_max), cfg.success_threshold)}"
                     if cfg.k_max >= 0 else ""), flush=True)
            if cfg.stop_logs > 0 and stop["met_step"] is None:
                stop["run"] = stop["run"] + 1 if stop_value(r, cfg) >= cfg.stop_threshold else 0
                if stop["run"] >= cfg.stop_logs:
                    stop["met_step"] = step
            if stop["met_step"] is not None and step >= stop["met_step"] + cfg.stop_extra and step < cap:
                stopped = True  # at an evaluation step: the last evaluation is this step's
                break
            if cfg.k_max >= 0:
                history.append((step, per_k(r, cfg.k_max)))
                lp = last_progress(history, cfg.success_threshold, cfg.plateau_delta)
                if cfg.plateau_window > 0 and step - lp >= cfg.plateau_window and step < cap:
                    plateau = True
                    print(f"plateau: no progress since step {lp} ({step - lp} steps)", flush=True)
                    break
        if cfg.abort_step and step == cfg.abort_step and step < cap:  # long runs only
            m = statistics.mean(recent)
            if abs(m - chance) / chance < cfg.abort_tolerance:
                abort = (f"training loss {m:.4f} (mean of the last {len(recent)} steps) within "
                         f"{cfg.abort_tolerance:.0%} of chance, ln {cfg.alphabet} = {chance:.4f}, at step {step}")
                if step % cfg.eval_interval:
                    log({"step": step, **evaluate(model, eval_x, eval_y, device, amp, classes=classes, k_max=cfg.k_max)})
                log({"step": step, "abort": abort})
                print(f"aborted: {abort}", flush=True)
                break
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after:  # a smoke test (or an interruption, in tests)
            save()
            m = statistics.mean(list(recent)[-200:])
            ev = evaluate(model, eval_x, eval_y, device, amp, classes=classes, k_max=cfg.k_max)
            smoke = {"step": step, "train_loss_last_200": m, "chance": chance,
                     "left_chance": (chance - m) / chance > cfg.abort_tolerance, "eval": ev,
                     "metric": metric, "passed": ev[metric] >= cfg.success_threshold}
            with open(os.path.join(cfg.run_dir, "smoke.json"), "w") as f:
                json.dump(smoke, f, indent=1)
            print(f"smoke test at step {step}: {metric} {ev[metric]:.4f} -> {'PASS' if smoke['passed'] else 'FAIL'} "
                  f"(>= {cfg.success_threshold}); training loss {m:.4f} (chance {chance:.4f}), left chance: "
                  f"{smoke['left_chance']}", flush=True)
            return {"interrupted_at": step, **smoke}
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
    res["abort_reason"] = abort
    res["stop_reason"] = ("aborted" if abort else "all_solved" if stopped else "plateau" if plateau else "cap")
    if extending:  # the earlier ends, oldest first
        res["extended_from"] = done.get("extended_from", []) + [{"end_step": done["end_step"],
                                                                 "stop_reason": stop_reason(done)}]
    res["status"] = ("aborted: inconclusive, investigate (the loss never left chance; not a failed run)" if abort
                     else "completed")
    if looped:  # and at the end, with the largest RMS ratio seen at any evaluation
        stats = {}
        if os.path.exists(stats_path):
            with open(stats_path) as f:
                stats = json.load(f)
        stats["final"] = loop_stats(model, eval_x[:LOOP_STATS_SAMPLES].to(device))
        seen = [(max(r["loop/rms_ratio"]), r["step"]) for r in rows if "loop/rms_ratio" in r]
        if seen:
            stats["max_rms_ratio"], stats["max_rms_ratio_step"] = max(seen)
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=1)
        res["loop_stats"] = stats
    if cfg.k_max >= 0:
        print("accuracy per k: " + " ".join(f"{a:.3f}" for a in res["acc_per_k"])
              + f"; largest k solved {res['largest_k_solved']}", flush=True)
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{cfg.run_name}: final {res['final']:.4f}, success {res['success']}, end step {step}"
          f"{' (early stop)' if stopped else ''}{' (plateau)' if plateau else ''}{' (aborted)' if abort else ''}",
          flush=True)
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
