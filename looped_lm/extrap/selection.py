"""Stage D, selection: test 3 of docs/Bounded_Latent_Reasoning_plan.md (the reference: the graph, the
pieces, the scoring, the criteria and the reading rule). The stage A walker stays frozen; only C2's pieces
(retention.Heads, variant c2) train.

    python -m looped_lm.extrap.selection --arm main --walker checkpoints/extrap/blrA_s0 --seed 0 --run_name blrD_main_s0
    python -m looped_lm.extrap.selection ... --bench_steps 200   (the step time; nothing written)
    python -m looped_lm.extrap.selection --report RUN_DIR [RUN_DIR ...] [--checks RUN_DIR]

The graphs: retention_data.py with select=True (stage C's lock, w uniform over 2 ... 4, every dead-end step
keyed, the cued step m). One sample:
- Walk 1, O and the step record as in stage C (retention.py).
- The keys: step b_i is the iteration that decodes b_i (iteration i, record entry i). Its entry is
  h_i + rms(h_i) unit(K_{kappa_i}), only if the walk reached it (iterations 1 ... i decoded b_1 ... b_i, at
  or before the stop). No key on the ⊥ step or later. Visited: every keyed step reached.
- The cue: u' = u(outcome) + rms(u) unit(E(b_m)), E the walker's frozen embedding. u' is the record's
  outcome entry and the outcome part of the feedback head's query (unchanged: [unit(o); u']).
- The merge and the decision as C2's: score_i = (W_q norm(o')) . (W_k K_{sigma_i}) / sqrt(W); the label is
  the candidate with sigma_i = kappa_m. Cross-entropy over the visited samples.
Arms: main (the feedback head) and pooling (W_v of the mean of the record's normed entries, u' included).
Without the cue the label is uniform over the w keys present (at most 1/w): a unit test, no run.

Training: a fixed 10,000 steps; checks every check_interval steps on split eval seed EVAL_SEED (check_samples
per w), logged only; the final weights scored on split eval seed score_seed (89012), score_samples per w =
2, 3, 4: the visit rate, the conditional accuracy (over the visited samples: the criterion), the overall
accuracy, end to end and its ceiling, per w and per (w, m); the loss split by visited and unvisited
samples; the feedback head's attention (the mass on the cued entry, how often it is the record's argmax,
the mass on the other keyed entries, the unkeyed hop entries and the outcome entry); the errors (the chosen
key's step, as an offset from m, or a key absent from the walk); the walker's own match (the record entry
with the highest E(b_m) . h_i: how often entry m, how often m + 1). A run passes with conditional accuracy
>= 0.90. --report: test 3 holds if main passes in >= 2 of 3 seeds; main's pass counts as evidence that the
head selects only if every pooling seed stays below 0.90. The pooling prediction: within 0.05 of 1/w at
each w.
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
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import ASK
from .cot import listed_targets
from .data import EVAL_SEED, isolation
from .exclusion import O_FAILURE, _f, _unit, load_walker, outcome_of, outer_state, record_mask, walk
from .frozen import rms
from .retention import Heads, _rate, _verdict, decision_loss, lr_at, param_groups, walk2_ok
from .retention_data import EXITS, LockStream, lock_set

ARMS = ("main", "pooling")
WS = (2, 3, 4)
SCORE_SEED = 89012
LINE, SEEDS_NEEDED, NEAR = 0.90, 2, 0.05
ABSENT = 9            # the error offset of a chosen key absent from the walk
EPS = 1e-9


@dataclasses.dataclass
class SelectionConfig:
    walker: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    arm: str = "main"
    seed: int = 0
    walker_step: int = 0      # 0: exclusion.WALKER_STEPS by the walker's directory name
    steps: int = 10000
    batch_size: int = 128
    lr: float = 1e-3
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    check_interval: int = 500
    check_samples: int = 1000
    score_samples: int = 2000
    score_seed: int = SCORE_SEED
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0
    eval_bs: int = 256

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def validate(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if not self.walker:
            raise ValueError("--walker is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.score_seed == EVAL_SEED:
            raise ValueError(f"score_seed must differ from the checks' seed {EVAL_SEED}")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval "
                             f"({self.check_interval})")


# ---------------------------------------------------------------- the pieces

def reached_of(dec: torch.Tensor, bt: dict, stop: torch.Tensor) -> torch.Tensor:
    """[B, 4] bool: step b_i (i = 1 ... 4) reached: i <= w, iterations 1 ... i decoded b_1 ... b_i, and i at
    or before the stop (no stop: every iteration)."""
    i = torch.arange(1, EXITS + 1, device=dec.device)[None]
    prefix = (dec[:, :EXITS] == bt["b"]).long().cumprod(1).bool()
    within = (stop[:, None] == 0) | (i <= stop[:, None])
    return prefix & within & (i <= bt["w"][:, None])


def attach_keys(hs: torch.Tensor, reached: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """The record's hop entries [B, n, W] with key i [B, 4, W] added to entry i (step b_{i+1}) where reached:
    h + rms(h) unit(k)."""
    hs = hs.float()
    head = hs[:, :EXITS]
    head = torch.where(reached[..., None], head + rms(head) * _unit(keys), head)
    return torch.cat([head, hs[:, EXITS:]], 1)


def add_cue(u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """u' = u + rms(u) unit(c)."""
    return u + rms(u) * _unit(c)


def own_match(hs: torch.Tensor, c: torch.Tensor, rmask: torch.Tensor) -> torch.Tensor:
    """[B]: the record's hop entry (0-based) with the highest c . h_i over the valid entries (with the tied head:
    the walker's own logit for the cued node at each step)."""
    s = (hs.float() * c[:, None].float()).sum(-1)
    return s.masked_fill(~rmask, float("-inf")).argmax(-1)


def forward(model, heads: Heads, bt: dict, n: int, isolate, num_targets: int, amp: bool, cue: bool = True,
            force_visit: bool = False, f_override=None) -> dict:
    """Walk 1 (no gradient), the keyed record, the cue and the arm's pieces: {scores [B, 4], choice, visited,
    labelled, reached [B, 4], outcome, stop, dec, o, f, o2, u2 (u'), attn [B, n + 1], rmask, own}. Tests: cue
    False (u' = u), force_visit (every keyed step treated as reached, its entry kept), f_override."""
    tok = bt["tok"]
    p0 = tok.shape[1] - 1
    keep = {}
    with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
        dec, hs = walk(model, tok, p0, n, isolate, keep)
        o = outer_state(model, heads.e_o, keep, p0, len(tok))
    o = o.float()
    out3, node, stop = outcome_of(dec, listed_targets(tok, num_targets))
    i = torch.arange(1, EXITS + 1, device=tok.device)[None]
    reached = (i <= bt["w"][:, None]) if force_visit else reached_of(dec, bt, stop)
    visited = reached.sum(1) == bt["w"]
    rec = attach_keys(hs, reached, heads.keys(bt["kappa"].clamp(min=0)))
    rmask = record_mask(stop, n)
    if force_visit:
        rmask = rmask.clone()
        rmask[:, :EXITS] |= reached
    c = model.embed.weight.detach().float()[bt["cue"]]
    u2 = heads.u(out3)
    if cue:
        u2 = add_cue(u2, c)
    f, a = heads.feedback(o, u2, rec, rmask, return_attn=True)
    if f_override is not None:
        f = f_override
    o2 = heads.merge(o, f)
    scores = heads.readout(o2, heads.keys(bt["sigma"]))
    return {"scores": scores, "choice": scores.argmax(-1), "visited": visited, "labelled": visited,
            "reached": reached, "outcome": out3, "node": node, "stop": stop, "dec": dec, "o": o, "f": f, "o2": o2,
            "u2": u2, "attn": a, "rmask": rmask, "own": own_match(hs, c, rmask)}


def attention_stats(a: torch.Tensor, m: torch.Tensor, reached: torch.Tensor, rmask: torch.Tensor) -> dict:
    """Per sample, from the weights a [B, n + 1] (outcome entry last): the mass on the cued entry (m - 1),
    whether it is the argmax of the record, the mass on the other keyed entries, on the other valid hop
    entries, and on the outcome entry."""
    B, n = a.shape[0], a.shape[1] - 1
    cued = torch.zeros(B, n, dtype=torch.bool, device=a.device)
    cued[torch.arange(B, device=a.device), m - 1] = True
    keyed = torch.zeros_like(cued)
    keyed[:, :EXITS] = reached
    hop = a[:, :n]
    return {"attn_cued": (hop * cued).sum(-1), "attn_argmax": a.argmax(-1) == m - 1,
            "attn_other_keyed": (hop * (keyed & ~cued)).sum(-1),
            "attn_unkeyed": (hop * (rmask & ~keyed & ~cued)).sum(-1), "attn_outcome": a[:, n]}


def error_offset(choice: torch.Tensor, bt: dict) -> torch.Tensor:
    """[B]: the step of the chosen key minus m (0: correct), or ABSENT for a key absent from the walk."""
    key = bt["sigma"].gather(1, choice[:, None])
    hit = bt["kappa"] == key
    step = hit.float().argmax(1) + 1
    return torch.where(hit.any(1), step - bt["m"], torch.full_like(step, ABSENT))


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate_set(model, heads: Heads, batch: dict, n: int, isolate, num_targets: int, amp: bool, bs: int,
                 second: bool) -> dict:
    """Per sample: w, m, visited, correct, the loss, the attention, the error offset, the walker's own match;
    with second, end to end and the ceiling."""
    was = heads.training
    heads.eval()
    dev = heads.r_q.weight.device
    rows = []
    for i in range(0, len(batch["tok"]), bs):
        bt = {k: v[i:i + bs].to(dev) for k, v in batch.items()}
        r = forward(model, heads, bt, n, isolate, num_targets, amp)
        row = {"w": bt["w"], "m": bt["m"], "visited": r["visited"], "correct": r["choice"] == bt["istar"],
               "stop": r["stop"], "outcome": r["outcome"],
               "loss": F.cross_entropy(r["scores"].float(), bt["istar"], reduction="none"),
               "offset": error_offset(r["choice"], bt), "own_ok": r["own"] == bt["m"] - 1,
               "own_next": r["own"] == bt["m"], **attention_stats(r["attn"], bt["m"], r["reached"], r["rmask"])}
        if second:
            row["end_to_end"] = walk2_ok(model, bt, r["choice"], n, isolate, num_targets, amp)
            row["ceiling"] = walk2_ok(model, bt, bt["istar"], n, isolate, num_targets, amp)
        rows.append({k: v.cpu() for k, v in row.items()})
    heads.train(was)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


ATTN = ("attn_cued", "attn_argmax", "attn_other_keyed", "attn_unkeyed", "attn_outcome")


def summarize(s: dict) -> dict:
    """The scores of a set of samples (evaluate_set's arrays, any selection); the attention, the own match and
    the errors over the visited samples."""
    vis, ok = s["visited"], s["correct"]
    wrong = vis & ~ok
    r = {"n": len(vis), "visit_rate": _rate(vis), "conditional": _rate(ok[vis]), "overall": _rate(ok),
         "failure_rate": _rate(s["outcome"] == O_FAILURE), "loss": _rate(s["loss"]),
         "loss_visited": _rate(s["loss"][vis]), "loss_unvisited": _rate(s["loss"][~vis]), "n_unvisited": int((~vis).sum()),
         "own_match": _rate(s["own_ok"][vis]), "own_next": _rate(s["own_next"][vis]),
         "errors": {str(k): int((wrong & (s["offset"] == k)).sum()) for k in sorted(set(s["offset"][wrong].tolist()))},
         **{k: _rate(s[k][vis]) for k in ATTN}}
    if "end_to_end" in s:
        r["end_to_end"], r["ceiling"] = _rate(s["end_to_end"]), _rate(s["ceiling"])
    return r


def score(model, heads: Heads, seed: int, samples: int, edges: int, num_targets: int, n: int, isolate, amp: bool,
          bs: int, second: bool) -> dict:
    """{"by_w": {w: summarize}, "by_wm": {"w,m": the cell's scores}, "pooled": summarize over the w}."""
    per = {w: evaluate_set(model, heads, lock_set(seed, w, samples, edges, num_targets, select=True), n, isolate,
                           num_targets, amp, bs, second) for w in WS}
    pooled = {k: torch.cat([p[k] for p in per.values()]) for k in next(iter(per.values()))}
    by_wm = {}
    for w, p in per.items():
        for m in range(1, w + 1):
            sel = p["visited"] & (p["m"] == m)
            by_wm[f"{w},{m}"] = {"n": int(sel.sum()), "conditional": _rate(p["correct"][sel]),
                                 "attn_cued": _rate(p["attn_cued"][sel]), "attn_argmax": _rate(p["attn_argmax"][sel]),
                                 "own_match": _rate(p["own_ok"][sel]), "own_next": _rate(p["own_next"][sel])}
    return {"seed": seed, "samples": samples, "by_w": {str(w): summarize(p) for w, p in per.items()},
            "by_wm": by_wm, "pooled": summarize(pooled)}


def run_case(s: dict) -> dict:
    """The criterion (conditional accuracy >= LINE) and the pooling prediction's measure (within NEAR of 1/w at
    every w)."""
    v = s["pooled"]["conditional"]
    near = all(d["conditional"] is not None and abs(d["conditional"] - 1 / int(w)) <= NEAR + EPS
               for w, d in s["by_w"].items())
    return {"case": "pass" if v is not None and v >= LINE - EPS else "fail", "criterion": f"conditional >= {LINE}",
            "near_chance": near}


# ---------------------------------------------------------------- training

def train(cfg: SelectionConfig, stop_after: int = None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after: save and return at this step
    (an interruption, in tests)."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    if n < EXITS:
        raise ValueError(f"the walker's n_max ({n}) must be >= {EXITS}")
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    torch.manual_seed(cfg.seed)
    heads = Heads("c2", cfg.arm, model.config.width, model.embed.weight[ASK]).to(device)
    opt = torch.optim.AdamW(param_groups(heads, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    num_params = sum(p.numel() for p in heads.parameters())
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    if not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            heads.load_state_dict(ck["heads"])
            opt.load_state_dict(ck["optimizer"])
            step = ck["step"]
            print(f"resumed {cfg.run_dir} at step {step}", flush=True)
        else:
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"selection": dataclasses.asdict(cfg), "walker_step": wstep, "n_max": n,
                           "num_params": num_params}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: selection, arm {cfg.arm}, {num_params:,} trainable parameters; walker "
          f"{cfg.walker} (step {wstep}, frozen), n_max {n}", flush=True)

    def save():
        if bench:
            return
        ck = {"heads": heads.state_dict(), "optimizer": opt.state_dict(), "step": step,
              "config": dataclasses.asdict(cfg), "walker_step": wstep}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    loader = DataLoader(LockStream(cfg.seed, cfg.batch_size, step, edges, nt, select=True), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses, accs, times = [], [], []
    heads.train()
    total = cfg.bench_steps if bench else cfg.steps
    while step < total:
        t0 = time.time()
        bt = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        r = forward(model, heads, bt, n, isolate, nt, amp)
        loss = decision_loss(r, bt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        losses.append(loss.item())
        accs.append(_rate((r["choice"] == bt["istar"])[r["labelled"]]) or 0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": statistics.mean(losses), "train/acc": statistics.mean(accs),
                 "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses, accs, times = [], [], []
        if step % cfg.check_interval == 0:
            c = score(model, heads, EVAL_SEED, cfg.check_samples, edges, nt, n, isolate, amp, cfg.eval_bs, False)
            p = c["pooled"]
            log({"step": step, "check": c})
            print(f"step {step}: check conditional {_f(p['conditional'])} overall {_f(p['overall'])} (visit rate "
                  f"{_f(p['visit_rate'])}, loss {_f(p['loss'])}: visited {_f(p['loss_visited'])}, unvisited "
                  f"{_f(p['loss_unvisited'])} over {p['n_unvisited']}; mass on the cued entry {_f(p['attn_cued'])}, "
                  f"its argmax {_f(p['attn_argmax'])}) ["
                  + " ".join(f"w{w} {_f(d['conditional'], 2)}" for w, d in c["by_w"].items()) + "]", flush=True)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {step} steps, arm {cfg.arm}, median step {ms:.1f} ms over the last {len(half)}; batch "
              f"{cfg.batch_size}", flush=True)
        return {"step_ms": ms}
    save()
    s = score(model, heads, cfg.score_seed, cfg.score_samples, edges, nt, n, isolate, amp, cfg.eval_bs, True)
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        checks = [json.loads(line) for line in f if '"check"' in line]
    res = {"run": cfg.run_name, "kind": "selection", "arm": cfg.arm, "seed": cfg.seed, "walker": cfg.walker,
           "walker_step": wstep, "status": "completed", "end_step": step, "num_params": num_params, "n_max": n,
           "last_check": checks[-1]["check"]["pooled"] if checks else None, "score": s, **run_case(s)}
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the report

def _cells(s: dict, key: str) -> None:
    print("| w | m = 1 | 2 | 3 | 4 |")
    print("|---|---|---|---|---|")
    for w in WS:
        print(f"| {w} | " + " | ".join(_f(s["by_wm"].get(f"{w},{m}", {}).get(key)) for m in range(1, 5)) + " |")
    print()


def _errors(e: dict) -> str:
    if not e:
        return "none"
    name = lambda k: "absent key" if int(k) == ABSENT else f"m {int(k):+d}"  # noqa: E731
    return ", ".join(f"{name(k)}: {v}" for k, v in e.items())


def print_run(r: dict) -> None:
    s = r["score"]
    p = s["pooled"]
    print(f"## {r['run']} (selection, arm {r['arm']}, seed {r['seed']}; walker {r['walker']} at step "
          f"{r['walker_step']}; step {r['end_step']}; {r['num_params']:,} trainable parameters; split eval seed "
          f"{s['seed']}, {s['samples']} per w)\n")
    print("| w | n | visit rate | conditional | 1/w | overall | end to end | ceiling | loss, visited | "
          "loss, unvisited (n) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for w, d in list(s["by_w"].items()) + [("all", p)]:
        chance = _f(1 / int(w)) if w != "all" else "–"
        print(f"| {w} | {d['n']} | {_f(d['visit_rate'])} | {_f(d['conditional'])} | {chance} | {_f(d['overall'])} | "
              f"{_f(d.get('end_to_end'))} | {_f(d.get('ceiling'))} | {_f(d['loss_visited'])} | "
              f"{_f(d['loss_unvisited'])} ({d['n_unvisited']}) |")
    print("\nconditional accuracy by w (rows) and the cued step m (columns):\n")
    _cells(s, "conditional")
    if r["arm"] == "main":
        print("the feedback head's mass on the cued entry, by w and m:\n")
        _cells(s, "attn_cued")
        print("how often the cued entry is the argmax of the record, by w and m:\n")
        _cells(s, "attn_argmax")
    print("the walker's own match (the entry with the highest E(b_m) . h_i is entry m), by w and m:\n")
    _cells(s, "own_match")
    if r["arm"] == "main":
        print(f"- the attention, pooled: the cued entry {_f(p['attn_cued'])} (the argmax {_f(p['attn_argmax'])}), the "
              f"other keyed entries {_f(p['attn_other_keyed'])}, the unkeyed hop entries {_f(p['attn_unkeyed'])}, the "
              f"outcome entry {_f(p['attn_outcome'])}")
    print(f"- the walker's own match, pooled: entry m {_f(p['own_match'])}, entry m + 1 {_f(p['own_next'])}")
    print(f"- the errors (visited), by the chosen key's step: {_errors(p['errors'])}")
    print(f"- within {NEAR} of 1/w at every w: {'yes' if r['near_chance'] else 'no'}")
    print(f"- the run ({r['criterion']}): **{r['case']}**\n")


def print_checks(run_dir: str) -> None:
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f if '"check"' in line]
    with open(os.path.join(run_dir, "config.json")) as f:
        main_arm = json.load(f)["selection"]["arm"] == "main"   # pooling's head has no attention to report
    print(f"### {os.path.basename(run_dir.rstrip('/'))}: each check (split eval seed {EVAL_SEED})\n")
    print("| step | visit rate | conditional | overall | loss | loss, visited | loss, unvisited (n) | mass on the cued "
          "entry | its argmax |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        p = row["check"]["pooled"]
        print(f"| {row['step']} | {_f(p['visit_rate'])} | {_f(p['conditional'])} | {_f(p['overall'])} | {_f(p['loss'])} | "
              f"{_f(p['loss_visited'])} | {_f(p['loss_unvisited'])} ({p['n_unvisited']}) | "
              + (f"{_f(p['attn_cued'])} | {_f(p['attn_argmax'])} |" if main_arm else "– | – |"))
    print()


def compare(runs: list) -> dict:
    """Test 3 (main passes in >= SEEDS_NEEDED seeds), pooling against 0.90 and against the prediction, and the
    reading rule: main's pass counts as evidence of selection only if every pooling seed (3 of 3 run) stays
    below 0.90."""
    arms = {a: {r["seed"]: r for r in runs if r["arm"] == a} for a in ARMS}
    passed, verdict = _verdict({s: r["case"] for s, r in arms["main"].items()})
    pool = arms["pooling"]
    reaches = sum(r["case"] == "pass" for r in pool.values())
    near = sum(bool(r.get("near_chance")) for r in pool.values())
    if verdict != "holds":
        reading = None
    elif reaches:
        reading = "not shown"
    elif len(pool) < 3:
        reading = "pending"
    else:
        reading = "shown"
    return {"main_passed": passed, "main_runs": len(arms["main"]), "verdict": verdict, "pooling_runs": len(pool),
            "pooling_reaches": reaches, "pooling_near": near, "reading": reading}


READINGS = {"shown": "main's pass counts as evidence that the head selects (every pooling seed below 0.90)",
            "not shown": "main's pass doesn't show selection (pooling reaches 0.90)",
            "pending": "pending (fewer than 3 pooling runs, none at 0.90)"}


def report(run_dirs: list) -> dict:
    runs = []
    for d in run_dirs:
        path = os.path.join(d, "result.json")
        if not os.path.exists(path):
            print(f"{d}: no result.json\n")
            continue
        with open(path) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: (ARMS.index(r["arm"]), r["seed"]))
    for r in runs:
        print_run(r)
    c = compare(runs)
    if c["main_runs"]:
        print(f"**Test 3: {c['verdict']}** (main passes in {c['main_passed']} of {c['main_runs']} seeds)")
    if c["pooling_runs"]:
        print(f"**Uniform pooling:** reaches 0.90 in {c['pooling_reaches']} of {c['pooling_runs']} seeds; within "
              f"{NEAR} of 1/w at every w (the prediction) in {c['pooling_near']} of {c['pooling_runs']}")
    if c["reading"]:
        print(f"**The reading rule:** {READINGS[c['reading']]}")
    return c


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--checks", nargs="+", default=None)
    for f in dataclasses.fields(SelectionConfig):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report or a.checks:
        if a.report:
            report(a.report)
        for d in a.checks or []:
            print_checks(d)
        return
    train(SelectionConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(SelectionConfig)}))


if __name__ == "__main__":
    sys.exit(main())
