"""The hintable walker, step 4 with independent merges (looped_lm/extrap/README.md, "Hintable walker, step 4 with
independent merges": the design, the decisions, the criterion read on the expected success, the predictions).

    python -m looped_lm.extrap.hint_indep --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \
        --hint_walker checkpoints/extrap/blrW_long_s0 --pool checkpoints/extrap/blrLpool_s0 --seed 0 --replicate 0 \
        --run_name blrI_s0_r0
    python -m looped_lm.extrap.hint_indep --report RUN_DIR [RUN_DIR ...] [--step4_dir checkpoints/extrap]
    python -m looped_lm.extrap.hint_indep --fixed_mass RUN_DIR [RUN_DIR ...]   (fixed_mass.json; the runs' GPU type)

Step 4 (hint_learned: its pools, walkers, replicates, objective, schedule, checks) with 10 head sets per job:
- oracle main and C1 main with the shared merge (step 4's HintHeads, the same initialization; they reproduce step 4's
  head sets of the same seed and replicate);
- the same two with independent merges (hint_merge.TwinHintHeads), and the controls (requirement off, observation
  off, both off, per source), all independent: each the shared HintHeads of its arm after W_f's scaling on the step-0
  batch, its merge copied into both slots (hint_merge.twin_state).
The criterion is read on the expected success under the full softmax (hint_learned.expected_scores: overall, and
matched groups as the probability that all four conditions' retries are acceptable with hints drawn independently per
failure); the argmax decodes over the entries and over the classes are reported. On each main head set: the
favorite's class probabilities per condition and p_A per kind at every check; the staged probes and the attention
split per merge copy every probe_interval; at the end the pre-check's six favorite rows (hint_learned.favorite_rows).
"""
import argparse
import copy
import dataclasses
import json
import os
import statistics
import sys
import time

import torch
from torch.utils.data import DataLoader

from .data import EVAL_SEED, isolation
from .exclusion import _f, load_walker
from .retention_data import collate
from . import hint_data as hd
from . import hint_favorite as hfv
from . import hint_learned as hl
from . import hint_merge as hm
from . import hint_pilot as hp

SHARED = (("oracle", "main"), ("c1", "main"))
HEADSETS = [(v, a, "shared") for v, a in SHARED] + [(v, a, "indep") for v, a in hp.HEADSETS]


def hs_name(v: str, a: str, kind: str) -> str:
    return f"{hp.hs_name(v, a)}_{kind}"


NAMES = [hs_name(*k) for k in HEADSETS]
READ = ("oracle_main_indep", "c1_main_indep")
SHARED_NAMES = ("oracle_main_shared", "c1_main_shared")
MAIN = SHARED_NAMES + READ
CONTROLS = tuple(hs_name(v, a, "indep") for v, a in hp.HEADSETS if a != "main")
STEP4 = {"oracle_main_shared": "oracle_main", "c1_main_shared": "c1_main"}
FAV_A_ABOVE, FAV_A_SHARE, S4N_READS = 0.5, 0.5, 0.8
REPRO = 0.005
EPS = hl.EPS


def head_kind(name: str) -> str:
    return name.rsplit("_", 1)[1]


# ---------------------------------------------------------------- the head sets

def skeletons(W: int, device) -> dict:
    """The 10 head sets, uninitialized (a shared HintHeads or a TwinHintHeads)."""
    return {k: (hp.HintHeads(W) if k[2] == "shared" else hm.TwinHintHeads(W)).to(device) for k in HEADSETS}


def initialize(heads: dict, head_seed: int, W: int, f0: dict, device) -> dict:
    """Step 4's initialization per arm (torch.manual_seed(head_seed), a HintHeads, W_f scaled on the step-0 batch with
    the arm's input); the shared head set that head, the independent one its twin. Returns the W_f factors."""
    wf = {}
    for v, a in hp.HEADSETS:
        torch.manual_seed(head_seed)
        h = hp.HintHeads(W).to(device)
        wf[hp.hs_name(v, a)] = hp.wf_scale(h, *hp.headset_input(f0, v, a, "r", "a"))
        if (v, a) in SHARED:
            heads[(v, a, "shared")].load_state_dict(h.state_dict())
        heads[(v, a, "indep")].load_state_dict(hm.twin_state(h.state_dict()))
    return wf


def optimizers(heads: dict, cfg) -> dict:
    """Step 4's AdamW per head set: the pilot's groups (shared), the same rule on the stripped name (independent)."""
    return {k: torch.optim.AdamW(hp.param_groups(h, cfg.weight_decay) if k[2] == "shared"
                                 else hm.groups(h, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
            for k, h in heads.items()}


@torch.no_grad()
def favorite_classes(h, feats: list, v: str, E: torch.Tensor) -> dict:
    """The favorite's mean class probabilities per condition (main's input, 7 classes, the visited trees), and the share
    of matched failures where its probability on A exceeds 0.5."""
    was = h.training
    h.eval()
    P, vis = [], []
    for bt, fe in feats:
        L = []
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, "main", r, a)
            L.append(hl.class_lp(h, o1, hs, E, bt, False)[1][:, 0].exp())
        P.append(torch.stack(L, 1))
        vis.append(fe["visited"])
    h.train(was)
    P, vis = torch.cat(P).double().cpu(), torch.cat(vis).cpu().bool()
    p = P[vis]                                                                             # [N, 4, 7]
    m = torch.tensor(hfv.MATCH)
    return {"by_condition": [{nm: float(p[:, c, i].mean()) for i, nm in enumerate(hd.CLASSES)} for c in range(4)],
            "A_above_half_matched": float((p[:, m, hd.A] > FAV_A_ABOVE).double().mean())}


def probes(h, feats: list, v: str, E: torch.Tensor) -> dict:
    """The staged probes (A, A1, A2 per kind, the RMS, the match probe) and the attention split per merge copy."""
    out = {}
    for c, m in hm.copies(h).items():
        r = hm.merge_report(m, feats, v, E, hl.PROBE_TARGETS)
        k = r["attention"]["h1_head"]
        rm = r["stages"][f"f{k + 1}"]["rms"]
        r["h1_head_rms_ratio"] = rm["match"] / rm["mismatch"] if rm["mismatch"] else None
        out[c] = r
    return out


def probe_slim(r: dict) -> dict:
    return {c: {"A_S4n": x["stages"]["S4n"]["A"], "A1_S4n": x["stages"]["S4n"]["A1"], "A_S4": x["stages"]["S4"]["A"],
                "h1_head_rms_ratio": x["h1_head_rms_ratio"]} for c, x in r.items()}


def _summary(s: dict) -> dict:
    return {**hl._summary(s), "expected_all": s["expected_all"], "classes": s["classes"]}


def _slim(s: dict) -> dict:
    return {**hl._slim(s), "expected_all": s["expected_all"], "classes": s["classes"]}


# ---------------------------------------------------------------- training

def train(cfg: hl.LearnedConfig, stop_after: int = None) -> dict:
    """Train (or resume) the 10 head sets of one (walker, replicate); returns result.json's content."""
    cfg.validate()
    if cfg.mode != "train" or cfg.bench_steps:
        raise ValueError("hint_indep trains only (the pools are step 4's; no bench)")
    result_path = os.path.join(cfg.run_dir, "result.json")
    if os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device, gpu = hl.device_of(cfg)
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    c1 = hp.load_c1(cfg.c1, model, cfg.walker, device, cfg.c1_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    wm, wn, wiso, wt_, wdata, wconf = hl.load_hint_walker(cfg.hint_walker, device)
    if os.path.basename(wconf["hint_walker"]["init"].rstrip("/")) != os.path.basename(cfg.walker.rstrip("/")):
        raise ValueError(f"{cfg.hint_walker}: initialized from {wconf['hint_walker']['init']}, not {cfg.walker}")
    if wt_["edges"] != edges or wdata.num_targets != nt:
        raise ValueError("the learned walker's prompts must be the pilot's (edges, listed targets)")
    E = hp.name_embeddings(model)
    W = model.config.width
    P = hl.load_pool(cfg, edges, nt)
    size = int(P["meta"]["size"])
    heads = skeletons(W, device)
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    clipped = {k: 0 for k in NAMES}
    no_pair = {k: 0 for k in NAMES}
    sets = {}

    def pool_batch(bt: dict) -> dict:
        idx = bt.pop("index")
        if not bool((P["x"][idx] == bt["x"]).all()):
            raise ValueError("the pool's trees and the regenerated episodes differ")
        b = hl.relabel(bt, P["nodes"][idx], P["valid"][idx])
        b["table7"] = hl.tables7(P["codes"][idx])
        return b

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        opts = optimizers(heads, cfg)
        for k, nm in zip(HEADSETS, NAMES):
            heads[k].load_state_dict(ck["heads"][nm])
            opts[k].load_state_dict(ck["optimizer"][nm])
        step, clipped, no_pair = ck["step"], ck["clipped"], ck["no_pair"]
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    else:
        idx = hl.pool_indices(cfg.head_seed, size, cfg.batch_size, 0)
        b0 = collate([hd.episode("train", cfg.seed, int(i), edges, nt, policy="deterministic", failure_only=True)
                      for i in idx])
        b0["index"] = torch.as_tensor(idx)
        b0 = {k: x.to(device) for k, x in pool_batch(b0).items()}
        f0 = hp.frozen_features(model, c1, b0, n, isolate, nt, amp, E, conds=False)
        wf = initialize(heads, cfg.head_seed, W, f0, device)
        opts = optimizers(heads, cfg)
        print("W_f at o''s scale (the step-0 batch): " + ", ".join(f"{k} {x['factor']:.2f}" for k, x in wf.items()),
              flush=True)
        os.makedirs(cfg.run_dir, exist_ok=True)
        pm = P["meta"]
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
            json.dump({"hint_indep": dataclasses.asdict(cfg), "head_seed": cfg.head_seed, "device": gpu,
                       "walker_step": wstep, "n_max": n, "wf_scale": wf,
                       "num_params": {nm: sum(p.numel() for p in heads[k].parameters()) for k, nm in zip(HEADSETS, NAMES)},
                       "pool": {"dir": cfg.pool, "size": pm["size"], "device": pm["device"],
                                "first_valid": pm["first_valid"], "reuse": cfg.steps * cfg.batch_size / pm["size"]}},
                      f, indent=1)
        open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name}: seed {cfg.seed}, replicate {cfg.replicate} (head seed {cfg.head_seed}), {len(HEADSETS)} head "
          f"sets ({len(SHARED)} shared, {len(HEADSETS) - len(SHARED)} independent) on {gpu}; walker {cfg.walker} (step "
          f"{wstep}), C1 {cfg.c1}, the learned walker {cfg.hint_walker} (n_max {wn}); pool {cfg.pool} ({size:,} trees, "
          f"each failure used about {cfg.steps * cfg.batch_size / size:.1f} times)", flush=True)

    def save():
        ck = {"heads": {nm: heads[k].state_dict() for k, nm in zip(HEADSETS, NAMES)},
              "optimizer": {nm: opts[k].state_dict() for k, nm in zip(HEADSETS, NAMES)}, "step": step,
              "clipped": clipped, "no_pair": no_pair, "config": dataclasses.asdict(cfg)}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def labeled(key: str, seed: int, size_: int, held: bool = False):
        if key not in sets:
            tr = hd.episode_set(seed, size_, edges, nt, "deterministic", held_out=held)
            b, ninv, _ = hl.labeled_set(wm, tr, wn, wiso, amp, cfg.walker_bs, device)
            sets[key] = (hp.features_of_set(model, c1, b, n, isolate, nt, amp, E, cfg.eval_bs, device), ninv)
        return sets[key]

    def check(at: int):
        feats, ninv = labeled("check", EVAL_SEED, cfg.check_trees)
        row = {"step": at, "check": {}, "favorite": {}, "favorite_classes": {},
               "clipped": {k: clipped[k] / max(1, at) for k in NAMES}, "no_pair_train": dict(no_pair)}
        for (v, a, kind), nm in zip(HEADSETS, NAMES):
            h = heads[(v, a, kind)]
            row["check"][nm] = _summary(hl.score_headset(h, feats, v, a, False, E, ninv))
            if a == "main":
                row["favorite"][nm] = hl.favorite_quantities(h, feats, v, E)
                row["favorite_classes"][nm] = favorite_classes(h, feats, v, E)
        if at % cfg.probe_interval == 0:
            row["probes"] = {nm: probes(heads[k], feats, k[0], E) for k, nm in zip(HEADSETS, NAMES) if nm in MAIN}
        if at == 0:
            row["identity"] = hp.set_checks(model, c1, feats, E)
            row["n_invalid"] = ninv
        log(row)
        print(f"step {at}: " + "; ".join(
            f"{nm} {_f(s['expected_all']['overall'])}/{_f(s['expected_all']['matched_groups'], 2)} (decoded "
            f"{_f(s['overall_all'])}/{_f(s['matched_groups_all'], 2)}{', left the plateau' if s['learned'] else ''}, "
            f"p(A) > 0.5 on {_f(row['favorite_classes'][nm]['A_above_half_matched'], 2)} of matched)"
            for nm, s in row["check"].items() if nm in MAIN), flush=True)

    if step == 0:
        check(0)
    stream = hl.PoolStream(cfg.seed, cfg.head_seed, cfg.batch_size, step, edges, nt, size)
    loader = DataLoader(stream, batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses = {k: [] for k in NAMES}
    times = []
    for h in heads.values():
        h.train()
    while step < cfg.steps:
        raw = next(it)
        t0 = time.time()
        bt = {k: x.to(device, non_blocking=True) for k, x in pool_batch(raw).items()}
        fe = hp.frozen_features(model, c1, bt, n, isolate, nt, amp, E, conds=False)
        vis = fe["visited"] & bt["walker_valid"]
        match = bt["r"] == bt["a"]
        for (v, a, kind), nm in zip(HEADSETS, NAMES):
            h, opt = heads[(v, a, kind)], opts[(v, a, kind)]
            for g in opt.param_groups:
                g["lr"] = hl.lr_at(step, cfg)
            o1, hs = hp.headset_input(fe, v, a, "r", "a")
            _, lp = hl.class_lp(h, o1, hs, E, bt, False)
            J, ok = hl.objective(lp, bt["table7"], hp.target_mask(a, match))
            lab = (vis & ok).float()
            loss = -(J * lab).sum() / lab.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(h.parameters(), cfg.grad_clip)
            clipped[nm] += int(float(gn) > cfg.grad_clip)
            no_pair[nm] += int((vis & ~ok).sum())
            opt.step()
            losses[nm].append(loss.item())
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": {k: statistics.mean(x) for k, x in losses.items()},
                 "lr": hl.lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses = {k: [] for k in NAMES}
            times = []
        if step == cfg.first_check or step % cfg.check_interval == 0:
            check(step)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < cfg.steps:
            save()
            return {"interrupted_at": step}
    save()
    res = {"run": cfg.run_name, "kind": "indep", "seed": cfg.seed, "replicate": cfg.replicate,
           "head_seed": cfg.head_seed, "walker": cfg.walker, "c1": cfg.c1, "hint_walker": cfg.hint_walker,
           "pool": cfg.pool, "pool_size": size, "reuse": cfg.steps * cfg.batch_size / size, "device": gpu,
           "pool_device": P["meta"]["device"], "walker_step": wstep, "status": "completed", "end_step": step, "n_max": n,
           "clipped": {k: clipped[k] / step for k in NAMES}, "no_pair_train": no_pair}
    feats, ninv = labeled("score", cfg.score_seed, cfg.score_trees)
    res["score"] = {}
    for (v, a, kind), nm in zip(HEADSETS, NAMES):
        s = hl.score_headset(heads[(v, a, kind)], feats, v, a, False, E, ninv)
        s.pop("_raw")
        s.pop("_vis")
        res["score"][nm] = s
    res["favorite_final"] = {nm: hl.favorite_quantities(heads[k], feats, k[0], E) for k, nm in zip(HEADSETS, NAMES)
                             if nm in MAIN}
    res["favorite_classes_final"] = {nm: favorite_classes(heads[k], feats, k[0], E) for k, nm in zip(HEADSETS, NAMES)
                                     if nm in MAIN}
    res["probes_final"] = {nm: probes(heads[k], feats, k[0], E) for k, nm in zip(HEADSETS, NAMES) if nm in MAIN}
    res["precheck_rows"] = {nm: hl.precheck_headset(heads[k], feats, k[0], E, ninv) for k, nm in zip(HEADSETS, NAMES)
                            if nm in MAIN}
    res["identity"] = hp.set_checks(model, c1, feats, E)
    hfeats, hninv = labeled("held_out", cfg.score_seed, cfg.score_trees, True)
    res["held_out"] = {}
    for (v, a, kind), nm in zip(HEADSETS, NAMES):
        s = hl.score_headset(heads[(v, a, kind)], hfeats, v, a, False, E, hninv)
        s.pop("_raw")
        s.pop("_vis")
        res["held_out"][nm] = s
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    res["checks"] = [{"step": r["step"], **{k: _slim(x) for k, x in r["check"].items()}} for r in rows if "check" in r]
    res["favorite_checks"] = [{"step": r["step"], **{k: {kind: x[kind]["pA_x2049"] for kind in ("match", "mismatch")}
                                                     for k, x in r["favorite"].items()},
                               "classes": r["favorite_classes"]} for r in rows if "favorite" in r]
    res["probe_checks"] = [{"step": r["step"], **{k: probe_slim(x) for k, x in r["probes"].items()}}
                           for r in rows if "probes" in r]
    res["learned_at"] = {k: next((c["step"] for c in res["checks"] if c[k]["learned"]), None) for k in NAMES}
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the report

def passes(s: dict) -> bool:
    """The criterion on the expected success: overall >= 0.70 and matched groups >= 0.90 (invalid first walks as 0)."""
    e = s["expected_all"]
    return e["overall"] >= hl.LINE - EPS and e["matched_groups"] >= hl.MATCHED_LINE - EPS


def fav_A(r: dict, k: str) -> dict:
    """Prediction 2's quantities on one run's head set: p(A) > 0.5 on >= 50% of matched failures; A in the favorite's
    o'' (S4, RMS-normalized, its own copy) on matched failures >= 0.8 at the end."""
    share = r["favorite_classes_final"][k]["A_above_half_matched"]
    pr = r["probes_final"][k]
    s4n = pr["favorite"]["stages"]["S4n"]["A"]["match"] if "favorite" in pr else None
    return {"share": share, "A_S4n_match": s4n,
            "holds": share >= FAV_A_SHARE - EPS and s4n is not None and s4n >= S4N_READS - EPS}


def print_run(r: dict) -> None:
    print(f"\n{r['run']}: seed {r['seed']}, replicate {r['replicate']} (head seed {r['head_seed']}), {r['end_step']} steps "
          f"on {r['device']}; pool {r['pool_size']:,} trees (built on {r['pool_device']}), each failure used "
          f"{r['reuse']:.1f} times; invalid first walks on the score trees {r['score'][READ[0]]['n_invalid']}")
    print("| head set | expected: overall (≥ 0.70) / matched groups (≥ 0.90) | entries: overall / matched groups | "
          "classes: overall / matched groups | p(A) > 0.5, matched | A in the favorite's o'' (S4n): match / mismatch | "
          "left the plateau at | clipped | held-out expected overall |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, s in r["score"].items():
        e = s["expected_all"]
        fc = r["favorite_classes_final"].get(k)
        pr = r["probes_final"].get(k, {})
        c = pr.get("favorite") or pr.get("shared")
        a4 = c["stages"]["S4n"]["A"] if c else None
        print(f"| {k} | {_f(e['overall'])} / {_f(e['matched_groups'])} | {_f(s['overall_all'])} / "
              f"{_f(s['matched_groups_all'])} | {_f(s['classes']['overall_all'])} / {_f(s['classes']['matched_groups_all'])} "
              f"| {_f(fc['A_above_half_matched']) if fc else '–'} | "
              f"{(_f(a4['match']) + ' / ' + _f(a4['mismatch'])) if a4 else '–'} | {r['learned_at'][k]} | "
              f"{_f(r['clipped'][k])} | {_f(r['held_out'][k]['expected_all']['overall'])} |")
    print("Rows on the final weights (the favorite replaced, the head's own disfavorite kept), expected overall / "
          "matched groups:")
    for k, rows in r["precheck_rows"].items():
        print(f"- {k}: " + "; ".join(f"{row} {_f(x['overall'])} / {_f(x['matched_groups'])}" for row, x in rows.items()))


def step4_of(step4_dir: str, seed: int, replicate: int) -> dict:
    """Step 4's run of the same seed and replicate: its result.json and precheck.json (None where missing)."""
    d = os.path.join(step4_dir, f"blrL_s{seed}_r{replicate}")
    out = {}
    for k, fn in (("result", "result.json"), ("precheck", "precheck.json")):
        p = os.path.join(d, fn)
        out[k] = json.load(open(p)) if os.path.exists(p) else None
    return out


def _count(xs: list):
    """>= 2 of the replicates (None: fewer than 2 read)."""
    xs = [x for x in xs if x is not None]
    return None if len(xs) < hl.REPLICATES_NEEDED else sum(xs) >= hl.REPLICATES_NEEDED


def forms(step4: dict) -> dict:
    """Prediction 3's form per seed, fixed by the pre-check (step 4's final weights): oracle main "fails" on a seed if
    its row 4 is below 0.90 expected matched groups in >= 2 of the seed's replicates, else "passes"; C1 main's part
    follows from arithmetic on a seed if its row 6 is below 0.90 in >= 2 of the seed's replicates."""
    out = {}
    for s in sorted({k[0] for k in step4}):
        pcs = [step4[k]["precheck"] for k in step4 if k[0] == s and step4[k]["precheck"]]
        if not pcs:
            out[s] = None
            continue
        low = lambda nm, row: [pc["headsets"][nm][row]["matched_groups"] < hl.MATCHED_LINE - EPS for pc in pcs]  # noqa
        out[s] = {"oracle": "fails" if _count(low("oracle_main", "A_by_true_match")) else "passes",
                  "c1_arithmetic": bool(_count(low("c1_main", "best_per_failure")))}
    return out


def compare(runs: list, step4: dict) -> dict:
    """The criterion (expected success; a walker seed passes with >= 2 of 3 replicates, both seeds), and predictions
    1-4; step4: {(seed, replicate): step4_of(...)}."""
    seeds = hl.by_seed(runs)
    out = {"criterion": {}, "predictions": {}, "forms": forms(step4)}
    for k in READ + SHARED_NAMES:
        by = {s: _count([passes(r["score"][k]) for r in rs]) for s, rs in seeds.items()}
        out["criterion"][k] = {"seeds": by, "holds": len(by) >= hl.SEEDS_NEEDED and all(by.values())}
    P = out["predictions"]
    d1 = []
    for r in runs:
        s4 = step4.get((r["seed"], r["replicate"]), {})
        for k, k4 in STEP4.items():
            res4, pc4 = s4.get("result"), s4.get("precheck")
            d1.append({"run": r["run"], "head set": k,
                       "entries": r["score"][k]["overall_all"] - res4["score"][k4]["overall_all"] if res4 else None,
                       "expected": (r["score"][k]["expected_all"]["overall"]
                                    - pc4["headsets"][k4]["learned"]["overall"]) if pc4 else None})
    P["1_shared_reproduces_step4"] = {"values": d1, "met": all(x["entries"] is not None and x["expected"] is not None
                                                               and abs(x["entries"]) <= REPRO + EPS
                                                               and abs(x["expected"]) <= REPRO + EPS for x in d1)}
    v2 = {}
    for s, rs in seeds.items():
        for k in READ:
            ok = [fav_A(r, k)["holds"] if r["learned_at"][k] is not None and r["learned_at"][k] <= hl.NO_MATCH_BY
                  else None for r in rs]
            v2[f"s{s}/{k}"] = _count(ok)
    P["2_favorite_learns_A"] = {"by": v2, "met": all(x is True for x in v2.values())}
    v3 = {}
    for s, rs in seeds.items():
        f = out["forms"].get(s)
        want = f["oracle"] if f else "passes"
        got = out["criterion"]["oracle_main_indep"]["seeds"][s]
        v3[f"s{s}/oracle ({want})"] = got is not None and got == (want == "passes")
        c1 = out["criterion"]["c1_main_indep"]["seeds"][s]
        row6 = _count([r["precheck_rows"]["c1_main_indep"]["best_per_failure"]["matched_groups"]
                       < hl.MATCHED_LINE - EPS for r in rs])
        tag = " (arithmetic)" if f and f["c1_arithmetic"] else ""
        v3[f"s{s}/c1{tag}"] = c1 is False and bool(row6)
    P["3_oracle_and_c1"] = {"by": v3, "met": all(v3.values())}
    ctrl = [r["score"][k]["expected_all"]["overall"] for r in runs for k in CONTROLS]
    P["4_controls_near_half"] = {"values": ctrl, "met": all(abs(x - 0.5) <= hl.NEAR + EPS for x in ctrl)}
    out["learned"] = {f"s{s}": {k: [r["learned_at"][k] for r in rs] for k in MAIN} for s, rs in seeds.items()}
    out["c1_rows"] = {f"s{s} r{r['replicate']}": {row: r["precheck_rows"]["c1_main_indep"][row]["matched_groups"]
                                                  for row in ("A_by_true_match", "A_by_disfavorite", "best_per_failure")}
                      for s, rs in seeds.items() for r in rs}
    return out


def report(dirs: list, step4_dir: str = "checkpoints/extrap") -> dict:
    runs = []
    for d in dirs:
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            print(f"{d}: no result.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        print_run(r)
    if not runs:
        return {}
    step4 = {(r["seed"], r["replicate"]): step4_of(step4_dir, r["seed"], r["replicate"]) for r in runs}
    c = compare(runs, step4)
    print(f"\n**The criterion** (the expected success; a walker seed passes if ≥ {hl.REPLICATES_NEEDED} of its "
          f"{hl.REPLICATES} replicates meet it; both seeds must pass):")
    for k, x in c["criterion"].items():
        print(f"- {k}{' (reported)' if k in SHARED_NAMES else ''}: " + ", ".join(
            f"s{s} {'passes' if v else 'fails' if v is not None else 'not read'}" for s, v in x["seeds"].items())
            + f" — {'holds' if x['holds'] else 'does not hold'}")
    print("- prediction 3's form per seed (the pre-check): " + "; ".join(
        f"s{s}: {f}" for s, f in c["forms"].items()))
    print("- left the no-match plateau (per replicate): " + "; ".join(
        f"{s} {k} {v}" for s, ks in c["learned"].items() for k, v in ks.items()))
    print("- C1 main independent, rows 4 / 5 / 6 (expected matched groups): " + "; ".join(
        f"{k} {_f(v['A_by_true_match'])} / {_f(v['A_by_disfavorite'])} / {_f(v['best_per_failure'])}"
        for k, v in c["c1_rows"].items()))
    print("\n**Predictions:**")
    for k, v in c["predictions"].items():
        if k.startswith("1_"):
            detail = " (" + ", ".join(f"{x['run']} {x['head set']}: {_f(x['entries'], 4)} / {_f(x['expected'], 4)}"
                                      for x in v["values"]) + ")"
        elif "values" in v:
            detail = " (" + ", ".join(_f(x) for x in v["values"]) + ")"
        else:
            detail = " (" + ", ".join(f"{a}: {'yes' if b else 'no' if b is not None else 'not read'}"
                                      for a, b in v["by"].items()) + ")"
        print(f"- {k}: {'met' if v['met'] else 'missed'}{detail}")
    return c


# ---------------------------------------------------------------- the best fixed mass on A (a check on the final weights)

FIXED_NEAR, FIXED_RUNS = 0.05, 4
MIX = (1 / 6, 1 / 3, 1 / 3, 1 / 6)          # per condition (hp.CONDS): failures 1/3 matched, 2/3 mismatched
PAIR_EMPTY_A, PAIR_A_A = 0 * 7 + hd.A, hd.A * 7 + hd.A


@torch.no_grad()
def fixed_mass_terms(h, feats: list, v: str, E: torch.Tensor) -> dict:
    """Per failure (the score trees' visited trees x the four conditions, [N, 4]): S_E and S_A, the target reach
    sum_d P_d m(f, d) with the favorite on empty and on A (the head's own disfavorite P_d; m the retry's probability of
    the targets, A2 on a match, the mean of B1 and B2 on a mismatch); R of the learned favorite; its p(A); whether some
    pair reaches the targets; the retry's leaves with the favorite on empty and on A ([N, 4, 4])."""
    was = h.training
    h.eval()
    out = {k: [] for k in ("SE", "SA", "R", "pA", "ok", "leafE", "leafA", "vis")}
    for bt, fe in feats:
        rows = {k: [] for k in ("SE", "SA", "R", "pA", "ok", "leafE", "leafA")}
        t7 = bt["table7"].double()
        for r, a in hp.CONDS:
            o1, hs = hp.headset_input(fe, v, "main", r, a)
            _, lp = hl.class_lp(h, o1, hs, E, bt, False)
            p = lp.double().exp()
            tm = hp.target_mask("main", torch.full((len(o1),), r == a, device=o1.device)).double()
            M = (t7 * tm[:, None, None]).sum(-1) / tm.sum(-1)[:, None, None]                    # [B, 7, 7]
            S = torch.einsum("bd,bfd->bf", p[:, 1], M)
            rows["SE"].append(S[:, hd.EMPTY])
            rows["SA"].append(S[:, hd.A])
            rows["R"].append((p[:, 0] * S).sum(-1))
            rows["pA"].append(p[:, 0, hd.A])
            rows["ok"].append(M.flatten(1).amax(1) > 0)
            rows["leafE"].append(torch.einsum("bd,bdt->bt", p[:, 1], t7[:, hd.EMPTY]))
            rows["leafA"].append(torch.einsum("bd,bdt->bt", p[:, 1], t7[:, hd.A]))
        for k, x in rows.items():
            out[k].append(torch.stack(x, 1).cpu())
        out["vis"].append(fe["visited"].cpu().bool())
    h.train(was)
    return {k: torch.cat(x) for k, x in out.items()}


def best_fixed_mass(SE: torch.Tensor, SA: torch.Tensor, w: torch.Tensor, iters: int = 100) -> float:
    """argmax over q in [0, 1] of sum w log((1 - q) SE + q SA) (concave; bisection on the derivative). The terms must
    have SE + SA > 0."""
    def slope(q):
        return float((w * (SA - SE) / ((1 - q) * SE + q * SA)).sum())
    if slope(0.0) <= 0:
        return 0.0
    if slope(1.0) >= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if slope(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def fixed_mass_headset(T: dict, n_invalid: int) -> dict:
    """The best fixed mass on A for one head set from fixed_mass_terms: q*, the objective at q* and at the learned
    favorite, the learned favorite's mean mass on A (the same failures and weights; per kind unweighted), the expected
    scores at q*, 0 and 1."""
    w = torch.tensor(MIX, dtype=torch.float64).expand_as(T["SE"])
    vis = T["vis"][:, None].expand_as(T["SE"])
    reach = (T["SE"] + T["SA"]) > 0
    use = vis & T["ok"] & reach
    SE, SA, W = T["SE"][use], T["SA"][use], w[use]
    q = best_fixed_mass(SE, SA, W)
    J = lambda R: float((W * R.log()).sum() / W.sum())  # noqa: E731
    match = torch.tensor(hfv.MATCH)
    pA = T["pA"]
    at = lambda x: hl.expected_scores((1 - x) * T["leafE"] + x * T["leafA"], T["vis"], n_invalid)  # noqa: E731
    return {"q_star": q, "J_q_star": J((1 - q) * SE + q * SA), "J_learned": J(T["R"][use]),
            "J_0": J(SE) if bool((SE > 0).all()) else None, "J_1": J(SA) if bool((SA > 0).all()) else None,
            "mass_A_learned": float((W * pA[use]).sum() / W.sum()),
            "mass_A_by_kind": {"match": float(pA[use & match].mean()), "mismatch": float(pA[use & ~match].mean())},
            "n_failures": int(vis.sum()), "n_used": int(use.sum()), "n_no_pair": int((vis & ~T["ok"]).sum()),
            "n_no_reach": int((vis & T["ok"] & ~reach).sum()),
            "at_q_star": at(q), "at_0": at(0.0), "at_1": at(1.0)}


def pair_revise_rates(hint_walker: str) -> dict:
    """From the walker's pairs_outcomes.json (the score trees, valid first walks): the fraction whose retry revises
    under (empty, A) and under (A, A) (favor, avoid); None if the file is missing."""
    p = os.path.join(hint_walker, "pairs_outcomes.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        d = json.load(f)
    if d["pairs"][PAIR_EMPTY_A] != "favor empty, avoid A" or d["pairs"][PAIR_A_A] != "favor A, avoid A":
        raise ValueError(f"{p}: unexpected pair order")
    codes = [c for c in d["codes"] if c is not None]
    rate = lambda i: sum(c[i] == "r" for c in codes) / len(codes)  # noqa: E731
    return {"walker": d.get("run"), "n": len(codes), "empty_A": rate(PAIR_EMPTY_A), "A_A": rate(PAIR_A_A)}


def fixed_mass(run_dir: str, device: str = "cuda") -> dict:
    """The check on a completed run's final weights (fixed_mass.json in the run directory; loaded if present)."""
    path = os.path.join(run_dir, "fixed_mass.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    res, gpu, ck, model, E, feats, ninv = hl._saved_run(run_dir, device)
    with open(os.path.join(run_dir, "config.json")) as f:
        conf = json.load(f)["hint_indep"]
    dev = feats[0][0]["x"].device
    out = {"run": res["run"], "seed": res["seed"], "replicate": res["replicate"], "device": gpu, "step": ck["step"],
           "headsets": {}, "pairs": pair_revise_rates(conf["hint_walker"])}
    for nm in READ:
        h = hm.TwinHintHeads(model.config.width).to(dev)
        h.load_state_dict(ck["heads"][nm])
        d = fixed_mass_headset(fixed_mass_terms(h, feats, "oracle" if nm.startswith("oracle") else "c1", E), ninv)
        rows = res["precheck_rows"][nm]
        d["check"] = {"q0_vs_empty": max(abs(d["at_0"][k] - rows["empty"][k]) for k in ("overall", "matched_groups")),
                      "q1_vs_A": max(abs(d["at_1"][k] - rows["A"][k]) for k in ("overall", "matched_groups"))}
        d["rows"] = {k: {"overall": rows[k]["overall"], "matched_groups": rows[k]["matched_groups"]}
                     for k in hl.PRECHECK_ROWS}
        out["headsets"][nm] = d
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def fixed_mass_prediction(D: list) -> dict:
    """q* within 0.05 of the learned mean mass on A for independent oracle main in >= 4 of the 6 runs."""
    near = [abs(x["headsets"]["oracle_main_indep"]["q_star"] - x["headsets"]["oracle_main_indep"]["mass_A_learned"])
            <= FIXED_NEAR + EPS for x in D]
    return {"near": near, "count": sum(near), "met": len(D) == 2 * hl.REPLICATES and sum(near) >= FIXED_RUNS}


def print_fixed_mass(D: list) -> dict:
    print("| run | head set | q* | learned mass on A (match / mismatch) | |q* − mass| | objective: q* / learned | "
          "expected at q*: overall / matched groups | row 1 | rows 2 / 3 (empty, A) | rows 4 / 5 | failures used "
          "(no pair; no reach) | check q=0 / q=1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in sorted(D, key=lambda x: (x["seed"], x["replicate"])):
        for nm, d in x["headsets"].items():
            r, k = d["rows"], d["mass_A_by_kind"]
            print(f"| s{x['seed']} r{x['replicate']} | {nm} | {d['q_star']:.3f} | {d['mass_A_learned']:.3f} "
                  f"({k['match']:.3f} / {k['mismatch']:.3f}) | {abs(d['q_star'] - d['mass_A_learned']):.3f} | "
                  f"{d['J_q_star']:.5f} / {d['J_learned']:.5f} | {d['at_q_star']['overall']:.3f} / "
                  f"{d['at_q_star']['matched_groups']:.3f} | {r['learned']['matched_groups']:.3f} | "
                  f"{r['empty']['matched_groups']:.3f} / {r['A']['matched_groups']:.3f} | "
                  f"{r['A_by_true_match']['matched_groups']:.3f} / {r['A_by_disfavorite']['matched_groups']:.3f} | "
                  f"{d['n_used']} of {d['n_failures']} ({d['n_no_pair']}; {d['n_no_reach']}) | "
                  f"{d['check']['q0_vs_empty']:.1e} / {d['check']['q1_vs_A']:.1e} |")
    seen = {}
    for x in D:
        if x["pairs"]:
            seen[x["pairs"]["walker"]] = x["pairs"]
    for w, p in seen.items():
        print(f"- {w} ({p['n']} valid score trees): revise under (empty, A) {p['empty_A']:.4f}, under (A, A) "
              f"{p['A_A']:.4f}")
    P = fixed_mass_prediction(D)
    print(f"Prediction (independent oracle main, |q* − learned mass on A| ≤ {FIXED_NEAR} in ≥ {FIXED_RUNS} of 6 runs): "
          f"{P['count']} of {len(D)}, {'met' if P['met'] else 'missed'}")
    return P


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--step4_dir", type=str, default="checkpoints/extrap")
    p.add_argument("--fixed_mass", nargs="+", default=None)
    for f in dataclasses.fields(hl.LearnedConfig):
        if f.type in ("int", int):
            p.add_argument(f"--{f.name}", type=int, default=f.default)
        elif f.type in ("float", float):
            p.add_argument(f"--{f.name}", type=float, default=f.default)
        else:
            p.add_argument(f"--{f.name}", type=str, default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report, a.step4_dir)
        return
    if a.fixed_mass:
        print_fixed_mass([fixed_mass(d, a.device) for d in a.fixed_mass])
        return
    train(hl.LearnedConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(hl.LearnedConfig)}))


if __name__ == "__main__":
    main(sys.argv[1:])
