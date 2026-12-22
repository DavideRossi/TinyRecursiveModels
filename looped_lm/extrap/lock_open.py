"""Stage E2, an open-vocabulary objective (docs/Bounded_Latent_Reasoning_plan.md, stage E2): stage E (lock_use.py)
with one change. The decision vector W_o norm(x_1) is scored against all NODE_POOL node embeddings with stage E's
formula, (W_o norm(x_1)) . E(n) / sqrt(W); cross-entropy on the correct exit's vocabulary index; decoded over all
node names, a prediction outside the four exits a failure. Everything else as stage E's fourth attempt: the lock,
the frozen walkers, W_f scaled to o's RMS (main), the one-layer block (its query from o'), the schedule, the scoring
set (split eval seed 90123), the 24-mapping sweep. Fresh heads. --attn qknorm: QK-norm in the block (both arms) and
the feedback head (main).

    python -m looped_lm.extrap.lock_open --arm main --attn qknorm --walker checkpoints/extrap/blrA_s0 --seed 0 \\
        --run_name blrE2_main_qk_s0
    python -m looped_lm.extrap.lock_open --report RUN_DIR [RUN_DIR ...] [--checks RUN_DIR]

Measured (over the labelled samples: main visited, the oracle all): the loss (against ln NODE_POOL and ln 4), the
exits' total probability mass, accuracy within the four exits (the argmax over their logits) and over the full
vocabulary, the off-list rate (the argmax over all node names not an exit). The sweep at the score: per mapping the
argmax over all node names; an exit implies its key under the mapping, an off-list prediction is invalid. The
accuracy over the sweep (the share of the 24 implying k*, an invalid one a failure: the criterion), the same within
the four exits, the invalid share, consistency over the valid predictions (the share of the valid mappings implying
the modal key). The retrieval/elimination z-scores and decomposition (lock_mech.py): at the score over the sweep, at
every check on the drawn mapping. Checks every dense_interval (100) steps up to dense_until (2,000), every
check_interval (500) after, on split eval seed EVAL_SEED: attention entropy and logit scale, the gradient norms on
W_q and W_k (the training rows), the probes for K on o' and f.

The criteria, per attention type: the oracle's precondition, the open-vocabulary accuracy over the sweep >= 0.98 in
3 of 3; main passes with it >= 0.90 in >= 2 of 3, read only if that type's oracle holds 3 of 3. The predictions and
the reading: the plan.
"""
import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import NODE_POOL
from . import lock_mech as lm
from .data import EVAL_SEED, isolation
from .exclusion import _f, load_walker
from .lock_use import (ARMS, ATTNS, LINE, ORACLE_LINE, LockUseConfig, _e, attention_stats, collapse_measures,
                       forward, linear_probe, lock_of, new_heads, wf_scale)
from .retention import MAPPINGS, _rate, _verdict, lr_at, param_groups, walk2_ok
from .retention_data import DEPTHS, EXITS, FIRST_NODE, LockStream, lock_batch, lock_set

LN_V, LN_4 = math.log(NODE_POOL), math.log(EXITS)
MASS_LINE, ACC4_LINE = 0.9, 0.5            # prediction 2
STALL_MASS, STALL_TOL = 0.95, 0.1          # the reading: exit mass near 1, the loss near ln 4
NM = len(MAPPINGS)
EPS = 1e-9
SUMMED = ("loss", "exit_mass", "acc4", "acc_open", "offlist", "l2_k", "l2_arrow", "l2_e", "l2_other", "l2_header",
          "l2_other_k", "l2_other_arrow", "l2_other_e", "ent_2", "scale_2")


@dataclasses.dataclass
class LockOpenConfig(LockUseConfig):
    layers: int = 1
    dense_until: int = 2000    # checks every dense_interval steps up to here, every check_interval after
    dense_interval: int = 100

    def __post_init__(self):
        self.wf_init = "o_rms" if self.arm == "main" else "default"    # W_f at o's RMS: main (the oracle has none)

    def validate(self) -> None:
        if self.arm not in ARMS or self.attn not in ATTNS:
            raise ValueError(f"arm must be one of {ARMS} and attn one of {ATTNS}, got {self.arm!r}, {self.attn!r}")
        if not self.walker:
            raise ValueError("--walker is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.layers != 1:
            raise ValueError(f"stage E2 is the one-layer block, got layers {self.layers}")
        if self.score_seed == EVAL_SEED:
            raise ValueError(f"score_seed must differ from the checks' seed {EVAL_SEED}")
        if (self.steps < 1 or self.check_interval < 1 or self.dense_interval < 1 or self.steps % self.check_interval
                or self.dense_until % self.dense_interval or self.dense_until % self.check_interval):
            raise ValueError("steps and dense_until must be multiples of check_interval, dense_until of dense_interval")


def is_check(cfg: LockOpenConfig, step: int) -> bool:
    return step % (cfg.dense_interval if step <= cfg.dense_until else cfg.check_interval) == 0


def open_logits(heads, x2: torch.Tensor, E_nodes: torch.Tensor) -> torch.Tensor:
    """[B, NODE_POOL]: (W_o norm(x)) . E(n) / sqrt(W) for every node name (heads.decide's formula)."""
    q = heads.w_o(heads.o_norm(x2)).float()
    return q @ E_nodes.T / math.sqrt(q.shape[-1])


def gold_of(bt: dict) -> torch.Tensor:
    """[B]: the correct exit's index among the node names."""
    return bt["exits"].gather(1, bt["istar"][:, None])[:, 0] - FIRST_NODE


def open_loss(logits: torch.Tensor, bt: dict, labelled: torch.Tensor) -> torch.Tensor:
    nll = F.cross_entropy(logits.float(), gold_of(bt), reduction="none")
    m = labelled.float()
    return (nll * m).sum() / m.sum().clamp(min=1)


def implied_keys(node: torch.Tensor, exits: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """[B]: the key the prediction (node [B], an index among the node names) implies under sigma [B, 4]: the key of
    the exit it names, -1 (invalid) if it names none."""
    hit = (exits - FIRST_NODE) == node[:, None]
    c = hit.float().argmax(1)
    return torch.where(hit.any(1), sigma.gather(1, c[:, None])[:, 0], torch.full_like(node, -1))


def open_sweep(heads, r: dict, bt: dict, E_nodes: torch.Tensor) -> tuple:
    """([B, 24] the key each mapping's open-vocabulary prediction implies, -1 invalid; [B, 24] the same within the
    four exits): o' and the entry table saved, the lock rebuilt under each mapping (the sample's own listing)."""
    ex = bt["exits"] - FIRST_NODE
    out, four = [], []
    for m in MAPPINGS:
        s = torch.tensor(m, device=r["o2"].device).expand(len(r["o2"]), -1)
        x2, _, _ = heads.block(r["o2"], lock_of(r["table"], r["header"], s, bt["listing"]))
        lo = open_logits(heads, x2, E_nodes)
        out.append(implied_keys(lo.argmax(-1), bt["exits"], s))
        four.append(s.gather(1, lo.gather(1, ex).argmax(-1)[:, None])[:, 0])
    return torch.stack(out, 1), torch.stack(four, 1)


def sweep_stats(imp: torch.Tensor, kstar: torch.Tensor) -> dict:
    """Per sample, from the implied keys [B, 24] (-1 invalid): hits (of the 24, implying k*), the invalid share,
    consistency over the valid ones (nan if none), modal_ok (k* the strict mode among the valid)."""
    counts = torch.stack([(imp == k).sum(1) for k in range(EXITS)], 1)            # [B, 4]
    valid = counts.sum(1)
    hits = counts.gather(1, kstar[:, None])[:, 0]
    others = counts.masked_fill(F.one_hot(kstar, EXITS).bool(), -1).max(1).values
    cons = torch.where(valid > 0, counts.max(1).values.float() / valid.clamp(min=1).float(),
                       torch.full_like(hits, float("nan"), dtype=torch.float))
    return {"hits": hits, "invalid": (NM - valid).float() / NM, "cons_valid": cons, "modal_ok": (hits > others) & (hits > 0)}


@torch.no_grad()
def evaluate_set(model, heads, batch: dict, n: int, isolate, num_targets: int, amp: bool, edges: int, bs: int,
                 full: bool, E_nodes: torch.Tensor, states: bool = False) -> tuple:
    """(per sample: w, j, kstar, visited, labelled, the loss, the exit mass, acc4, acc_open, offlist, the attention;
    with full, the sweep's stats, end to end and the ceiling; with states, o' and (main) f), (per unit, lock_mech's
    measures: with full over the 24 mappings, else on the drawn mapping)."""
    was = heads.training
    heads.eval()
    dev = heads.e_d.device
    rows, mech = [], []
    for i in range(0, len(batch["tok"]), bs):
        bt = {k: v[i:i + bs].to(dev) for k, v in batch.items()}
        r = forward(model, heads, bt, n, isolate, num_targets, amp, edges)
        lo = open_logits(heads, r["x2"], E_nodes)
        ex = bt["exits"] - FIRST_NODE
        gold = gold_of(bt)
        top = lo.argmax(-1)
        on = (ex == top[:, None]).any(1)
        row = {"w": bt["w"], "j": bt["j"], "kstar": bt["kstar"], "visited": r["visited"], "labelled": r["labelled"],
               "loss": F.cross_entropy(lo, gold, reduction="none"), "exit_mass": lo.softmax(-1).gather(1, ex).sum(1),
               "acc4": (r["choice"] == bt["istar"]).float(), "acc_open": (top == gold).float(), "offlist": (~on).float(),
               **attention_stats(r["a1"], r["a2"], bt["sstar"], r["z1"], r["z2"])}
        if states:
            row["o2"] = r["o2"].float()
            if r["f"] is not None:
                row["f"] = r["f"].float()
        if full:
            imp, four = open_sweep(heads, r, bt, E_nodes)
            st = sweep_stats(imp, bt["kstar"])
            pick = (ex == top[:, None]).float().argmax(1)
            row.update(st, hits4=(four == bt["kstar"][:, None]).sum(1),
                       end_to_end=walk2_ok(model, bt, pick, n, isolate, num_targets, amp) & on,
                       ceiling=walk2_ok(model, bt, bt["istar"], n, isolate, num_targets, amp))
        mech.append(lm.mech_batch(model, heads, bt, n, isolate, num_targets, amp, edges, E_nodes, r=r,
                                  sigmas=None if full else [bt["sigma"]]))
        rows.append({k: v.cpu() for k, v in row.items()})
    heads.train(was)
    return ({k: torch.cat([r[k] for r in rows]) for k in rows[0]}, {k: torch.cat([m[k] for m in mech]) for k in mech[0]})


def summarize(s: dict) -> dict:
    """Over the labelled samples (main: visited; the oracle: all)."""
    lab = s["labelled"]
    out = {"n": len(lab), "n_labelled": int(lab.sum()), "visit_rate": _rate(s["visited"])}
    for k in SUMMED:
        out[k] = _rate(s[k][lab]) if k in s else None
    if "hits" in s:
        cv = s["cons_valid"][lab]
        cv = cv[~torch.isnan(cv)]
        out.update(sweep=_rate(s["hits"][lab].float() / NM), sweep4=_rate(s["hits4"][lab].float() / NM),
                   invalid=_rate(s["invalid"][lab]), consistency_valid_median=float(cv.median()) if len(cv) else None,
                   consistency_valid_full=_rate((cv >= 1 - EPS).float()) if len(cv) else None,
                   no_valid=_rate(torch.isnan(s["cons_valid"][lab]).float()), modal_ok=_rate(s["modal_ok"][lab].float()),
                   end_to_end=_rate(s["end_to_end"][lab].float()), ceiling=_rate(s["ceiling"][lab].float()))
    return out


def mech_summary(u: dict) -> dict:
    """lock_mech's summary of the units (the readings), or None without units."""
    if not len(u.get("rank", [])):
        return None
    return lm.summarize(u)


def score(model, heads, seed: int, samples: int, edges: int, num_targets: int, n: int, isolate, amp: bool, bs: int,
          full: bool, E_nodes: torch.Tensor, probes: bool = False) -> dict:
    """{"by_w": {w: summarize}, "pooled": summarize, "mech": lock_mech's summary over the pooled units; with probes,
    "probes": K on o' and f}."""
    per, units = {}, []
    for w in DEPTHS:
        per[w], u = evaluate_set(model, heads, lock_set(seed, w, samples, edges, num_targets, listing=True), n, isolate,
                                 num_targets, amp, edges, bs, full, E_nodes, probes)
        units.append(u)
    pooled = {k: torch.cat([p[k] for p in per.values()]) for k in next(iter(per.values()))}
    extra = {}
    if probes:
        lab = pooled["labelled"]
        extra["probes"] = {k: linear_probe(pooled[k][lab], pooled["kstar"][lab]) if k in pooled else None
                           for k in ("o2", "f")}
        for p in list(per.values()) + [pooled]:
            p.pop("o2", None)
            p.pop("f", None)
    u = {k: torch.cat([x[k] for x in units]) for k in units[0]}
    return {"seed": seed, "samples": samples, "by_w": {str(w): summarize(p) for w, p in per.items()},
            "pooled": summarize(pooled), "mech": mech_summary(u), **extra}


def first_at(checks: list, key: str, line: float):
    return next((c["step"] for c in checks if (c["check"]["pooled"].get(key) or 0) >= line - EPS), None)


def run_case(arm: str, s: dict) -> dict:
    v = s["pooled"].get("sweep")
    line = ORACLE_LINE if arm == "oracle" else LINE
    return {"case": "pass" if v is not None and v >= line - EPS else "fail",
            "criterion": f"open-vocabulary accuracy over the sweep >= {line}"}


def stalled(p: dict) -> bool:
    """The reading set before results: exit mass near 1 and the loss near ln 4 (found the candidates, never used
    the key)."""
    return (p.get("exit_mass") is not None and p["exit_mass"] >= STALL_MASS - EPS and p.get("loss") is not None
            and abs(p["loss"] - LN_4) <= STALL_TOL + EPS)


# ---------------------------------------------------------------- training

def train(cfg: LockOpenConfig, stop_after: int = None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after: save and return at this step (tests)."""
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
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E_nodes = lm.node_embeddings(model)
    torch.manual_seed(cfg.seed)
    heads = new_heads(model, cfg.arm, cfg.layers, cfg.attn).to(device)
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
            wf = None
            if cfg.wf_init == "o_rms":
                b0 = {k: v.to(device) for k, v in lock_batch("train", cfg.seed, 0, cfg.batch_size, edges, nt,
                                                            listing=True).items()}
                wf = wf_scale(model, heads, b0, n, isolate, nt, amp, edges)
                print(f"W_f at o's scale (the step-0 batch): factor {wf['factor']:.3f}, rms(o) {wf['rms_o']:.4f}, the "
                      f"update's rms {wf['rms_update_before']:.4f} before, {wf['rms_update_after']:.4f} after", flush=True)
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"lock_open": dataclasses.asdict(cfg), "walker_step": wstep, "n_max": n,
                           "num_params": num_params, "wf_scale": wf}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: stage E2 (open vocabulary), arm {cfg.arm}, attention {cfg.attn}, "
          f"{num_params:,} trainable parameters; walker {cfg.walker} (step {wstep}, frozen), n_max {n}", flush=True)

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

    loader = DataLoader(LockStream(cfg.seed, cfg.batch_size, step, edges, nt, listing=True), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses, accs, opens, times, grads = [], [], [], [], []
    heads.train()
    total = cfg.bench_steps if bench else cfg.steps
    while step < total:
        t0 = time.time()
        bt = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        r = forward(model, heads, bt, n, isolate, nt, amp, edges)
        lo = open_logits(heads, r["x2"], E_nodes)
        loss = open_loss(lo, bt, r["labelled"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads.append([float(m[0].weight.grad.norm()) if m[0].weight.grad is not None else 0.0
                      for m in (heads.b_q, heads.b_k)])
        torch.nn.utils.clip_grad_norm_(heads.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        lab = r["labelled"]
        losses.append(loss.item())
        accs.append(_rate((r["choice"] == bt["istar"])[lab]) or 0.0)
        opens.append(_rate((lo.argmax(-1) == gold_of(bt))[lab]) or 0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": statistics.mean(losses), "train/acc4": statistics.mean(accs),
                 "train/acc_open": statistics.mean(opens), "lr": lr_at(step - 1, cfg),
                 "time/step_ms": 1000 * statistics.median(times),
                 "grad/q1": statistics.mean(x[0] for x in grads), "grad/k1": statistics.mean(x[1] for x in grads)})
            losses, accs, opens, times, grads = [], [], [], [], []
        if is_check(cfg, step):
            c = score(model, heads, EVAL_SEED, cfg.check_samples, edges, nt, n, isolate, amp, cfg.eval_bs, False,
                      E_nodes, True)
            p, m = c["pooled"], c["mech"] or {}
            log({"step": step, "check": c})
            print(f"step {step}: check loss {_f(p['loss'])} (ln 2048 {LN_V:.3f}, ln 4 {LN_4:.3f}), exit mass "
                  f"{_f(p['exit_mass'])}, within four {_f(p['acc4'])}, open {_f(p['acc_open'])}, off-list "
                  f"{_f(p['offlist'])}; entropy {_f(p['ent_2'])}, logit scale {_f(p['scale_2'])}; z correct "
                  f"{_f((m.get('z_correct') or [None] * 3)[1], 2)}, z wrong {_f((m.get('z_wrong') or [None] * 3)[1], 2)}; "
                  f"the probes for K on o' {_f(c['probes']['o2'])}, on f {_f(c['probes']['f'])}", flush=True)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {step} steps, arm {cfg.arm}, median step {ms:.1f} ms over the last {len(half)}", flush=True)
        return {"step_ms": ms}
    save()
    s = score(model, heads, cfg.score_seed, cfg.score_samples, edges, nt, n, isolate, amp, cfg.eval_bs, True, E_nodes)
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    with open(os.path.join(cfg.run_dir, "config.json")) as f:
        wf = json.load(f).get("wf_scale")
    checks = [r for r in rows if "check" in r]
    fm, fa = first_at(checks, "exit_mass", MASS_LINE), first_at(checks, "acc4", ACC4_LINE)
    pred2 = None if fa is None else (fm is not None and fm <= fa)
    res = {"run": cfg.run_name, "kind": "lock_open", "arm": cfg.arm, "attn": cfg.attn, "layers": cfg.layers,
           "seed": cfg.seed, "walker": cfg.walker, "walker_step": wstep, "status": "completed", "end_step": step,
           "num_params": num_params, "n_max": n, "wf_init": cfg.wf_init, "wf_scale": wf,
           "first_mass_at": fm, "first_acc4_at": fa, "prediction2": pred2,
           "collapse": collapse_measures(rows, 1),
           "stalled": stalled(s["pooled"]), "last_check_probes": checks[-1]["check"].get("probes") if checks else None,
           "score": s, **run_case(cfg.arm, s)}
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the report

def print_run(r: dict) -> None:
    s = r["score"]
    p = s["pooled"]
    over = "visited" if r["arm"] == "main" else "all"
    print(f"## {r['run']} (stage E2, open vocabulary; arm {r['arm']}, attention {r['attn']}, seed {r['seed']}; walker "
          f"{r['walker']} at step {r['walker_step']}; step {r['end_step']}; {r['num_params']:,} trainable parameters; "
          f"split eval seed {s['seed']}, {s['samples']} per w; over the {over} samples)\n")
    print(f"| w | n | visit rate | over the sweep (open) | within four | invalid | consistency over valid, median | "
          f"all valid agree | drawn: open | within four | off-list | exit mass | loss (ln 2048 {LN_V:.2f}, ln 4 "
          f"{LN_4:.2f}) | end to end | ceiling |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for w, d in list(s["by_w"].items()) + [("all", p)]:
        print(f"| {w} | {d['n']} | {_f(d['visit_rate'])} | {_f(d.get('sweep'))} | {_f(d.get('sweep4'))} | "
              f"{_f(d.get('invalid'))} | {_f(d.get('consistency_valid_median'))} | {_f(d.get('consistency_valid_full'))} | "
              f"{_f(d['acc_open'])} | {_f(d['acc4'])} | {_f(d['offlist'])} | {_f(d['exit_mass'])} | {_f(d['loss'])} | "
              f"{_f(d.get('end_to_end'))} | {_f(d.get('ceiling'))} |")
    print()
    m = s.get("mech")
    if m:
        d = m["decomposition"]
        print(f"- the mechanism (over the sweep): rank of the correct exit {lm._qs(m['rank'], 0)}, full-vocabulary "
              f"top-1 {_f(m['top1'])}; z correct {lm._qs(m['z_correct'])}, z wrong exits {lm._qs(m['z_wrong'])}, z walk "
              f"and query {lm._qs(m['z_walk'])}, z other graph nodes {lm._qs(m['z_other'])}; the correct exit from its "
              f"own e {_f(d['c_correct_e'], 2)}, a wrong exit from its own e {_f(d['w_own_e'], 2)} (below 0 in "
              f"{_f(d['w_own_e_negative'])}); **{m['reading']}**")
    print(f"- the attention, on the correct entry: K {_f(p['l2_k'])}, > {_f(p['l2_arrow'])}, e {_f(p['l2_e'])}; the "
          f"other entries {_f(p['l2_other'])} (K {_f(p['l2_other_k'])}, > {_f(p['l2_other_arrow'])}, e "
          f"{_f(p['l2_other_e'])}); \"lock:\" {_f(p['l2_header'])}; entropy {_f(p['ent_2'])} (uniform "
          f"{_f(math.log(13))}), logit scale {_f(p['scale_2'])}")
    if r.get("wf_scale"):
        w = r["wf_scale"]
        print(f"- W_f at o's scale (the step-0 batch): factor {w['factor']:.3f}; rms(o) {w['rms_o']:.4f}, the update's "
              f"rms {w['rms_update_before']:.4f} before and {w['rms_update_after']:.4f} after")
    c = r.get("collapse") or {}
    print(f"- through step 1000: the lowest entropy {_f(c.get('min_entropy'))}, the lowest gradient norm on W_q "
          f"{_e(c.get('min_grad_q'))}; the probe for K on o' first above 0.9 at {c.get('first_probe_above') or 'none'}")
    lc = r.get("last_check_probes") or {}
    print(f"- the probes at the last check: K on o' {_f(lc.get('o2'))}, on f {_f(lc.get('f'))}")
    pred2 = {None: "within four never reached 0.5", True: "met", False: "not met"}[r["prediction2"]]
    print(f"- the first check with exit mass >= {MASS_LINE}: {r['first_mass_at'] or 'none'}; with within-four "
          f"accuracy >= {ACC4_LINE}: {r['first_acc4_at'] or 'none'} (prediction 2: {pred2})")
    print(f"- found the candidates but never used the key (exit mass >= {STALL_MASS}, the loss within {STALL_TOL} of "
          f"ln 4): {'yes' if r['stalled'] else 'no'}")
    print(f"- the run ({r['criterion']}): **{r['case']}**\n")


def print_checks(run_dir: str) -> None:
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    train_rows = {row["step"]: row for row in rows if "train/loss" in row}
    print(f"### {os.path.basename(run_dir.rstrip('/'))}: each check (split eval seed {EVAL_SEED}, the drawn mapping; "
          f"the loss against ln 2048 {LN_V:.3f} and ln 4 {LN_4:.3f})\n")
    print("| step | loss | exit mass | within four | open | off-list | z correct | z wrong | top-1 (all) | correct from "
          "its e | wrong from its e | on the correct e | entropy | logit scale | grad W_q | grad W_k | probe o' | probe f |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        if "check" not in row:
            continue
        p, m = row["check"]["pooled"], row["check"].get("mech") or {}
        d = m.get("decomposition") or {}
        g = train_rows.get(row["step"], {})
        pr = row["check"].get("probes") or {}
        print(f"| {row['step']} | {_f(p['loss'])} | {_f(p['exit_mass'])} | {_f(p['acc4'])} | {_f(p['acc_open'])} | "
              f"{_f(p['offlist'])} | {_f((m.get('z_correct') or [None] * 3)[1], 2)} | "
              f"{_f((m.get('z_wrong') or [None] * 3)[1], 2)} | {_f(m.get('top1'))} | {_f(d.get('c_correct_e'), 2)} | "
              f"{_f(d.get('w_own_e'), 2)} | {_f(p['l2_e'])} | {_f(p['ent_2'])} | {_f(p['scale_2'])} | "
              f"{_e(g.get('grad/q1'))} | {_e(g.get('grad/k1'))} | {_f(pr.get('o2'))} | {_f(pr.get('f'))} |")
    print()


def compare(runs: list) -> dict:
    """Per attention type: the oracle's precondition (3 of 3) and main's verdict (>= SEEDS_NEEDED of 3), read only if
    the precondition holds; prediction 1 over the passing runs (positive retrieval or hybrid), prediction 2 over the
    runs."""
    out = {}
    for attn in ATTNS:
        rs = [r for r in runs if r.get("attn", "dot") == attn]
        if not rs:
            continue
        arms = {a: {r["seed"]: r for r in rs if r["arm"] == a} for a in ARMS}
        orc = arms["oracle"]
        o_passed = sum(r["case"] == "pass" for r in orc.values())
        oracle = "fails" if o_passed < len(orc) else ("holds" if len(orc) >= 3 else "incomplete")
        passed, verdict = _verdict({s: r["case"] for s, r in arms["main"].items()})
        passing = [r for r in rs if r["case"] == "pass"]
        retr = sum((r["score"].get("mech") or {}).get("reading") in ("positive retrieval", "hybrid") for r in passing)
        out[attn] = {"oracle_passed": o_passed, "oracle_runs": len(orc), "oracle": oracle, "main_passed": passed,
                     "main_runs": len(arms["main"]), "verdict": verdict,
                     "reading": {"holds": verdict, "fails": "not read", "incomplete": "pending"}[oracle],
                     "passing": len(passing), "passing_retrieval": retr,
                     "pred2_met": sum(r["prediction2"] is True for r in rs),
                     "pred2_not_met": sum(r["prediction2"] is False for r in rs),
                     "pred2_na": sum(r["prediction2"] is None for r in rs),
                     "stalled": sorted(r["run"] for r in rs if r["stalled"])}
    return out


def report(run_dirs: list) -> dict:
    runs = []
    for d in run_dirs:
        path = os.path.join(d, "result.json")
        if not os.path.exists(path):
            print(f"{d}: no result.json\n")
            continue
        with open(path) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: (ATTNS.index(r.get("attn", "dot")), ARMS.index(r["arm"]), r["seed"]))
    for r in runs:
        print_run(r)
    c = compare(runs)
    for attn, v in c.items():
        print(f"**{attn}: the oracle (>= {ORACLE_LINE} in 3 of 3): {v['oracle']}** ({v['oracle_passed']} of "
              f"{v['oracle_runs']}); **main: passes in {v['main_passed']} of {v['main_runs']} ({v['verdict']}); read: "
              f"{v['reading']}**. Prediction 1: positive retrieval or hybrid in {v['passing_retrieval']} of "
              f"{v['passing']} passing runs. Prediction 2: met in {v['pred2_met']}, not met in {v['pred2_not_met']}, "
              f"within four never at 0.5 in {v['pred2_na']}. Found the candidates, never used the key: "
              f"{', '.join(v['stalled']) or 'none'}")
    return c


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--checks", nargs="+", default=None)
    for f in dataclasses.fields(LockOpenConfig):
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
    train(LockOpenConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(LockOpenConfig)}))


if __name__ == "__main__":
    sys.exit(main())
