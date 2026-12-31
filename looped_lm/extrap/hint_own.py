"""Can the feedback head read the walker's own states? (docs/Own_states_proposal.md, the reference;
looped_lm/extrap/README.md, "Hintable walker, step 6: the walker's own states": the decisions, the pre-check, the
criterion and the predictions).

    python -m looped_lm.extrap.hint_own --mode record --walker_seeds 0,1
        (one job: per walker, the hintable walker's own greedy first walk with empty hints on step 5's pool, score
         and check trees, its states stored in own.pt beside step 5's pool.pt and sets.pt; the check against step
         5's first walks and paths; the pre-check on the score trees for both records; own_record.json)
    python -m looped_lm.extrap.hint_own --precheck checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
        (the reproduction counts, the pre-check's table, the gate, from own_record.json)
    python -m looped_lm.extrap.hint_own --mode revise --walker_seeds 0,1
        (the revision, README: on the score trees, the revised gate and the revised condition for the secondary read,
         the ridge probe's errors split by the coin; own_revised.json in each pool run)
    python -m looped_lm.extrap.hint_own --revised checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
    python -m looped_lm.extrap.hint_own --mode diagnose --walker_seeds 0,1
        (the diagnostic and the decision rule, README: the walkers' own readouts, the head-form probe in four settings
         fit on the score trees and on 100,000 pool trees, the errors split by the coin; own_diag.json)
    python -m looped_lm.extrap.hint_own --diagnosed checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
    python -m looped_lm.extrap.hint_own --mode diagnose_h2 --walker_seeds 0,1
        (A at h2, README: the head-form probe at the own and the stage A h2, pool fit, against the stage A and the own
         embeddings; the errors split by the coin; own_diag_h2.json)
    python -m looped_lm.extrap.hint_own --diagnosed_h2 checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
    python -m looped_lm.extrap.hint_own --mode inspect --walker_seeds 0,1
        (the diagnostic on the training runs' final weights, README: for the main cells, the match and the retries, the
         class masses split by the coin, the attention per entry, the staged probes at S1 and S4, the mass on A2 by the
         own walker's margin at A, the amendment's decision rule (own_inspect.json in each run); the head-form probe for
         B at the own and the stage A h1 (own_diag_b_h1.json))
    python -m looped_lm.extrap.hint_own --inspected checkpoints/extrap/blrO_s?_r?
    python -m looped_lm.extrap.hint_own --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \
        --pool checkpoints/extrap/blrSpool_s0 --seed 0 --replicate 0 --run_name blrO_s0_r0
    python -m looped_lm.extrap.hint_own --report RUN_DIR [RUN_DIR ...]

The own record: the hintable walker's first walk (query X, empty, empty) is the walk that defined A and A1 in step
5. Its iteration 1 decodes X, so by role its entries are iteration 2 (input E(X), decodes A: h1), iteration 3 (input
E(A), decodes A1: h2) and iteration 4 (input E(A1): h3), the final-norm states at the "?" (as hint_pilot.
forced_record's, which are the stage A walker's iterations 1-3). A's observed type is added to h1 by
hint_pilot.key_entry1 with the stage A walker's name embeddings, as for the stage A record; the outcome entry, o'
(the oracle or C1's frozen merge on stage A states) and everything else are step 5's.

Training (one job per walker and head seed; step 5's pool permutation, initialization, schedule and clipping; all
head sets on the same batches, J_new at H): {stage A record, own record} x {shared, independent} x {oracle, C1}, and
the controls (requirement off, observation off, both off) for the own record with independent merges: 14 head sets.
Every head set is scored on the 2,000 score trees under H execution (step 5's scores), with the favorite's mass on A
on matched failures where the coin fires under (empty, A1) at H and where it doesn't; and, reported only, under
greedy execution (with that mass against the first walk's leader share at X).
"""
import argparse
import dataclasses
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import EVAL_SEED, isolation
from .exclusion import _f, load_walker
from .frozen import frozen_readout, walk_ids
from .retention_data import FIRST_NODE, collate
from . import hint_data as hd
from . import hint_favorite as hfv
from . import hint_forest as hf
from . import hint_indep as hi
from . import hint_learned as hl
from . import hint_merge as hm
from . import hint_pilot as hp
from . import hint_stoch as hs
from . import hint_walker as hw

OWN_ITERS = (2, 3, 4)                         # the hintable walker's iterations that are h1, h2, h3
H_CUT = 0.99
COIN_PID = hs.pid(hd.EMPTY, hd.A1)
RECORDS = ("stageA", "own")
SET_NAMES = ("pool", "score", "check")
GATE_A, A1_LINE, AUC_LINE, AUC_STAGEA_MAX = 0.9, 0.9, 0.7, 0.6
REPRO_OVERALL = 0.005
COIN_DIFF, COIN_STAGEA = 0.1, 0.05
NEAR_LINE = 0.004
EXPECTED = {("oracle", "indep"): True, ("oracle", "shared"): True, ("c1", "indep"): True, ("c1", "shared"): False}
EPS = 1e-9
MATCH = torch.tensor(hfv.MATCH)


# ---------------------------------------------------------------- the own record

@torch.no_grad()
def own_walks(wm, prompt: torch.Tensor, X: torch.Tensor, n: int, iso: bool, amp: bool, bs: int, dev,
              top_at: int = 1) -> tuple:
    """The first walk (query X, empty, empty) computed as hint_walker.greedy_walks computes it (the same calls, in
    chunks of bs), with the states kept: (decodes [N, n] tokens, the two most probable outputs at iteration top_at (1:
    X, 2: A; tokens [N, 2], probabilities [N, 2]), the states at OWN_ITERS [N, 3, W] fp32)."""
    if n < max(OWN_ITERS):
        raise ValueError(f"n_max = {n}: the own record needs {max(OWN_ITERS)} iterations")
    q0 = torch.stack([X, torch.full_like(X, hf.HINT_EMPTY), torch.full_like(X, hf.HINT_EMPTY)], -1)[:, None]
    wids = walk_ids(wm.config.vocab_size, dev, True)
    decs, toks, probs, states = [], [], [], []
    for i0 in range(0, len(prompt), bs):
        tok, qpos = hf.with_queries(prompt[i0:i0 + bs], q0[i0:i0 + bs])
        tok = tok.to(dev)
        lps, hk = [], []

        def readout(k, h):
            lps.append(wm.head(h)[..., wids].float().log_softmax(-1))
            if k in OWN_ITERS:
                hk.append(h[:, 0].float())
        pos = qpos.to(tok.device)[None].expand(len(tok), -1)
        with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
            frozen_readout(wm, tok, pos, n, readout, hf.query_mask(tok, iso), "hard", None, dead_end=True)
        lp = torch.stack(lps, 2)                                                    # [B, 1, n, V]
        decs.append(wids[lp.argmax(-1)].cpu()[:, 0])
        v, ix = lp[:, :, top_at].topk(2, -1)
        toks.append(wids[ix].cpu()[:, 0])
        probs.append(v.exp().cpu()[:, 0])
        states.append(torch.stack(hk, 1).cpu())
    return torch.cat(decs), torch.cat(toks), torch.cat(probs), torch.cat(states)


def own_record(wm, trees: dict, n: int, iso: bool, amp: bool, bs: int, dev) -> dict:
    """The own record of a set of trees: {x, valid, nodes (the walker's labels, as hint_stoch.stoch_tables'), hs
    [N, 3, W] fp32, dec [N, n], share (the leader's share of the two most probable outputs at X, as stoch_tables'),
    lead, runner}."""
    prompt = hf.pilot_prompt(trees["tok"])
    X = trees["x"].long()
    dec, t2, p2, states = own_walks(wm, prompt, X, n, iso, amp, bs, dev)
    _, labels = hw.first_labels(prompt, X, dec.numpy())
    valid = torch.tensor([lab is not None for lab in labels], dtype=torch.bool)
    nodes = trees["nodes"].clone().long()
    for i, lab in enumerate(labels):
        if lab is not None:
            nodes[i] = torch.tensor([lab[k] for k in hl.NODE_KEYS])
    lead = dec[:, 1].long()
    t2, p2 = t2.long(), p2.double()
    first = t2[:, 0] == lead
    runner = torch.where(first, t2[:, 1], t2[:, 0])
    p_lead = torch.where(first, p2[:, 0], p2[:, 1])
    p_run = torch.where(first, p2[:, 1], p2[:, 0])
    share = (p_lead / (p_lead + p_run).clamp_min(1e-300)).float()
    return {"x": X, "valid": valid, "nodes": nodes, "hs": states, "dec": dec.to(torch.int16), "share": share,
            "lead": lead.to(torch.int16), "runner": runner.to(torch.int16)}


def margin_at_A(wm, trees: dict, n: int, iso: bool, amp: bool, bs: int, dev) -> tuple:
    """The own walker's first-walk margin at A: (the decodes [N, n], the leader's share of the two most probable outputs
    at iteration 2, the step that decodes A [N])."""
    dec, _, p2, _ = own_walks(wm, hf.pilot_prompt(trees["tok"]), trees["x"].long(), n, iso, amp, bs, dev, top_at=2)
    p2 = p2.double()
    return dec, (p2[:, 0] / (p2[:, 0] + p2[:, 1]).clamp_min(1e-300)).float()


def reproduction(R: dict, ref: dict) -> dict:
    """The own record's first walks against step 5's (ref: pool.pt or a set of sets.pt): trees whose X, validity or
    labels (A, B, A1, A2, B1, B2) differ (exact: none); informational, on the trees valid in both, the choice at X
    and the leader's share against pair (empty, empty)'s in step 5 (the same query, computed among 64)."""
    dx = R["x"] != ref["x"].long()
    dv = R["valid"] != ref["valid"]
    dn = (R["nodes"] != ref["nodes"].long()).any(1)
    both = R["valid"] & ref["valid"]
    lead = (R["lead"].long() != ref["lead"][:, 0].long()) & both
    sd = (R["share"].double() - ref["share"][:, 0].double()).abs()[both]
    d = dx | dv | dn
    return {"n": len(dx), "valid": int(R["valid"].sum()), "x_differ": int(dx.sum()), "valid_differ": int(dv.sum()),
            "nodes_differ": int(dn.sum()), "differences": int(d.sum()), "exact": bool(int(d.sum()) == 0),
            "lead_differ": int(lead.sum()), "share_max_diff": float(sd.max()) if len(sd) else 0.0,
            "share_mean_diff": float(sd.mean()) if len(sd) else 0.0}


# ---------------------------------------------------------------- the pre-check's probes

def logistic_auc(x: torch.Tensor, y: torch.Tensor, groups: torch.Tensor, steps: int = 100, l2: float = 1e-3):
    """hint_pilot.logistic_probe's binary fit (standardized on the fit half, LBFGS from zero, l2), fit on even groups
    and scored on odd by the AUC of the logit difference (ties count a half); None if a half lacks a class."""
    fit = groups % 2 == 0
    y = y.long()
    if len(set(y[fit].tolist())) < 2 or len(set(y[~fit].tolist())) < 2:
        return None
    with torch.enable_grad():
        x = x.double()
        mu, sd = x[fit].mean(0), x[fit].std(0).clamp_min(1e-6)
        x = (x - mu) / sd
        Wm = torch.zeros(x.shape[1], 2, dtype=torch.float64, device=x.device, requires_grad=True)
        b = torch.zeros(2, dtype=torch.float64, device=x.device, requires_grad=True)
        opt = torch.optim.LBFGS([Wm, b], max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(x[fit] @ Wm + b, y[fit]) + l2 * Wm.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
    with torch.no_grad():
        lg = x[~fit] @ Wm + b
        return auc(lg[:, 1] - lg[:, 0], y[~fit])


def auc(s: torch.Tensor, y: torch.Tensor):
    """P(score of a positive > score of a negative), ties a half."""
    y = y.bool()
    sp, sn = s[y].double(), s[~y].double()
    if not len(sp) or not len(sn):
        return None
    gt = sum(float((sp[i:i + 512, None] > sn[None]).double().sum()) for i in range(0, len(sp), 512))
    eq = sum(float((sp[i:i + 512, None] == sn[None]).double().sum()) for i in range(0, len(sp), 512))
    return (gt + 0.5 * eq) / (len(sp) * len(sn))


def ridge_r2(x: torch.Tensor, y: torch.Tensor, groups: torch.Tensor, lam: float = 1.0):
    """A ridge regression of y [N] on x [N, D] (centered on the fit half, as hint_pilot.ridge_probe), fit on even
    groups; R^2 on odd (about the odd half's mean)."""
    fit = groups % 2 == 0
    if int(fit.sum()) < 2 or int((~fit).sum()) < 2:
        return None
    x, y = x.double(), y.double()
    mu, my = x[fit].mean(0), y[fit].mean()
    xf = x[fit] - mu
    w = torch.linalg.solve(xf.T @ xf + lam * torch.eye(x.shape[1], dtype=x.dtype, device=x.device), xf.T @ (y[fit] - my))
    pred = (x[~fit] - mu) @ w + my
    yo = y[~fit]
    sst = float((yo - yo.mean()).square().sum())
    return None if sst <= 0 else 1 - float((yo - pred).square().sum()) / sst


def record_probes(hs_: torch.Tensor, types: torch.Tensor, nodes: torch.Tensor, x: torch.Tensor, E: torch.Tensor,
                  coin: torch.Tensor, share: torch.Tensor) -> dict:
    """One record's pre-check on a set's valid trees (hs_ [N, 3, W]): the staged probe (hint_merge.probe_kinds) for A
    at h1 and A1 at h2 and h3 per kind, the entries keyed as the head sees them (h1 with the condition's observed type;
    the matched and the mismatched conditions hold the same entries); from h1 (keyed, the four conditions' rows,
    grouped by tree), the logistic probe's AUC for whether the coin fires (coin [N]) and the ridge probe's R^2 for the
    first walk's leader share at X (share [N])."""
    N = len(hs_)
    if N < 4:
        none = {"match": None, "mismatch": None}
        return {"A_h1": none, "A1_h2": none, "A1_h3": none, "coin_auc": None, "share_r2": None}
    kt = E[types - FIRST_NODE]
    keyed = torch.stack([hp.key_entry1(hs_.float(), kt[:, a]) for _, a in hp.CONDS], 1)       # [N, 4, 3, W]
    out = {"A_h1": hm.probe_kinds(keyed[:, :, 0], nodes, x, E, 0),
           "A1_h2": hm.probe_kinds(keyed[:, :, 1], nodes, x, E, 2),
           "A1_h3": hm.probe_kinds(keyed[:, :, 2], nodes, x, E, 2)}
    g = torch.arange(N, device=hs_.device).repeat_interleave(4)
    X1 = keyed[:, :, 0].reshape(N * 4, -1)
    out["coin_auc"] = logistic_auc(X1, coin.to(X1.device).repeat_interleave(4), g)
    out["share_r2"] = ridge_r2(X1, share.to(X1.device).repeat_interleave(4), g)
    return out


def gate_of(pc: dict) -> dict:
    """One walker's gate (A >= GATE_A from the own h1 on both kinds) and the secondary read's condition (the own
    h1's AUC >= AUC_LINE); prediction 1's parts."""
    own, sa = pc["sources"]["own"], pc["sources"]["stageA"]
    a1 = lambda k: all(own[k][q] is not None and own[k][q] >= A1_LINE - EPS for q in ("match", "mismatch"))  # noqa: E731
    return {"passes": all(own["A_h1"][q] is not None and own["A_h1"][q] >= GATE_A - EPS for q in ("match", "mismatch")),
            "secondary": own["coin_auc"] is not None and own["coin_auc"] >= AUC_LINE - EPS,
            "p1_A1": a1("A1_h2") or a1("A1_h3"),
            "p1_auc_stageA": sa["coin_auc"] is not None and sa["coin_auc"] <= AUC_STAGEA_MAX + EPS}


# ---------------------------------------------------------------- the record job

@dataclasses.dataclass
class RecordConfig:
    walker_seeds: str = "0,1"
    hint_walker_fmt: str = "checkpoints/extrap/blrW_long_s{s}"
    walker_fmt: str = "checkpoints/extrap/blrA_s{s}"
    pool_fmt: str = "checkpoints/extrap/blrSpool_s{s}"
    walker_step: int = 0
    cutoff: float = H_CUT
    num_workers: int = 4
    device: str = "cuda"
    eval_bs: int = 256

    def seeds(self) -> list:
        return [int(s) for s in self.walker_seeds.split(",") if s.strip()]


def stage_a_record(model, b: dict, isolate, amp: bool, bs: int, dev) -> torch.Tensor:
    return torch.cat([hp.forced_record(model, b["tok"][i:i + bs].to(dev), b["path"][i:i + bs].to(dev), isolate,
                                       amp)["hs"] for i in range(0, len(b["tok"]), bs)])


def precheck(model, isolate, S: dict, R: dict, tr: dict, cutoff: float, amp: bool, bs: int, dev) -> dict:
    """The pre-check on the score trees' valid first walks (S: sets.pt's score set, R: its own record, tr: the
    regenerated trees), for both records; the type and the probes use the stage A walker's names."""
    E = hp.name_embeddings(model)
    v = S["valid"]
    b = hl.relabel(tr, S["nodes"], v)
    b = {k: x[v] for k, x in b.items()}
    coin = S["share"][v, COIN_PID] < cutoff
    share = R["share"][v]
    W = model.config.width
    recs = {"stageA": stage_a_record(model, b, isolate, amp, bs, dev) if bool(v.any()) else torch.zeros(0, 3, W),
            "own": R["hs"][v].to(dev)}
    types, nodes, x = b["types"].to(dev), b["nodes"].to(dev), b["x"].to(dev)
    q = (torch.quantile(share.double(), torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64))
         if bool(v.any()) else [])
    out = {"n": int(v.sum()), "cutoff": cutoff,
           "coin": {"rate": float(coin.float().mean()) if bool(v.any()) else None, "n_fires": int(coin.sum()), "n_calm": int((~coin).sum())},
           "share_quantiles": [float(z) for z in q],
           "sources": {k: record_probes(h, types, nodes, x, E, coin, share) for k, h in recs.items()}}
    out["gate"] = gate_of(out)
    return out


def build_records(cfg: RecordConfig) -> dict:
    """Per walker seed: own.pt (the pool's, score and check trees' own records) and own_record.json (the reproduction
    check, the pre-check, the gate) in step 5's pool run; then the table, printed."""
    dev = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    amp = dev.type == "cuda"
    out = {}
    for s in cfg.seeds():
        pd = cfg.pool_fmt.format(s=s)
        rp = os.path.join(pd, "own_record.json")
        if os.path.exists(rp):
            print(f"{pd}: own record done ({rp})", flush=True)
            with open(rp) as f:
                out[s] = json.load(f)
            continue
        P = torch.load(os.path.join(pd, "pool.pt"), map_location="cpu", weights_only=False)
        SETS = torch.load(os.path.join(pd, "sets.pt"), map_location="cpu", weights_only=False)
        m = P["meta"]
        hwd = cfg.hint_walker_fmt.format(s=s)
        if os.path.basename(m["hint_walker"].rstrip("/")) != os.path.basename(hwd.rstrip("/")) or m["seed"] != s:
            raise ValueError(f"{pd}: built with {m['hint_walker']} (seed {m['seed']}), not {hwd} (seed {s})")
        wm, n, iso, t, data, _ = hl.load_hint_walker(hwd, dev)
        edges, nt = t["edges"], data.num_targets
        pool_bs, walker_bs, size = m["config"]["pool_bs"], m["config"]["walker_bs"], m["size"]
        t0 = time.time()
        loader = DataLoader(hd.EpisodeStream(s, pool_bs, 0, edges, nt, "deterministic"), batch_size=None,
                            num_workers=cfg.num_workers, prefetch_factor=4 if cfg.num_workers > 0 else None)
        it = iter(loader)
        parts = {}
        nb = size // pool_bs
        for j in range(nb):
            b = next(it)
            if not torch.equal(b["x"].long(), P["x"][j * pool_bs:(j + 1) * pool_bs]):
                raise ValueError(f"{pd}: the pool's trees and the regenerated batch {j} differ")
            for k, x in own_record(wm, b, n, iso, amp, walker_bs, dev).items():
                parts.setdefault(k, []).append(x)
            if (j + 1) % max(1, nb // 16) == 0 or j + 1 == nb:
                print(f"own record s{s}: {(j + 1) * pool_bs:,} of {size:,} trees, {(time.time() - t0) / 60:.1f} min",
                      flush=True)
        recs = {"pool": {k: torch.cat(v) for k, v in parts.items()}}
        trees = {}
        for key in ("score", "check"):
            st = SETS[key]
            trees[key] = hd.episode_set(st["seed"], st["size"], edges, nt, "deterministic")
            recs[key] = own_record(wm, trees[key], n, iso, amp, walker_bs, dev)
        minutes = (time.time() - t0) / 60
        rep = {"pool": reproduction(recs["pool"], P), **{k: reproduction(recs[k], SETS[k]) for k in ("score", "check")}}
        del wm
        model, ta, _, na, wstep = load_walker(cfg.walker_fmt.format(s=s), dev, cfg.walker_step)
        pc = precheck(model, isolation(ta), SETS["score"], recs["score"], trees["score"], cfg.cutoff, amp,
                      cfg.eval_bs, dev)
        meta = {"run": os.path.basename(pd.rstrip("/")), "seed": s, "hint_walker": hwd,
                "stage_a_walker": cfg.walker_fmt.format(s=s), "walker_step": wstep, "n_max": n, "iterations": list(OWN_ITERS),
                "device": gpu, "pool_device": m["device"], "minutes": minutes, "pool_size": size, "pool_bs": pool_bs,
                "walker_bs": walker_bs, "config": dataclasses.asdict(cfg)}
        torch.save({**recs, "meta": meta}, os.path.join(pd, "own.pt.tmp"))
        os.replace(os.path.join(pd, "own.pt.tmp"), os.path.join(pd, "own.pt"))
        res = {**{k: v for k, v in meta.items() if k != "config"}, "reproduction": rep, "precheck": pc}
        with open(rp + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(rp + ".tmp", rp)
        out[s] = res
        print(f"{pd}: own record written ({size:,} pool trees in {minutes:.1f} min on {gpu}); reproduction: "
              + ", ".join(f"{k} {x['differences']} trees differ" for k, x in rep.items()), flush=True)
    print_records(out)
    return out


def print_records(results: dict) -> dict:
    """The reproduction counts, the pre-check's table and the gate ({walker seed: own_record.json})."""
    print("\n**Reproduction** (the own first walks against step 5's: trees whose X, validity or labels differ; on the "
          "trees valid in both, the choice at X and the leader's share against pair (empty, empty)):")
    print("| walker | trees | n | valid | differ (X / valid / labels) | choice at X differs | share: max / mean "
          "difference | devices (record / pool) |")
    print("|---|---|---|---|---|---|---|---|")
    for s, r in sorted(results.items()):
        for k, x in r["reproduction"].items():
            print(f"| long s{s} | {k} | {x['n']:,} | {x['valid']:,} | {x['differences']} ({x['x_differ']} / "
                  f"{x['valid_differ']} / {x['nodes_differ']}) | {x['lead_differ']} | {x['share_max_diff']:.2e} / "
                  f"{x['share_mean_diff']:.2e} | {r['device']} / {r['pool_device']} |")
    print("\n**The pre-check** (the score trees' valid first walks; the staged probe, fit on even trees and scored on "
          "odd, per kind: matched / mismatched; the record's entries don't depend on the requirement, so the two kinds "
          "hold the same data; from h1, the coin under (empty, A1) at H: the AUC; the first walk's leader share at X: "
          "R^2):")
    print("| walker | record | A at h1 | A1 at h2 | A1 at h3 | coin AUC | share R^2 |")
    print("|---|---|---|---|---|---|---|")
    pk = lambda d: f"{_f(d['match'], 3)} / {_f(d['mismatch'], 3)}"  # noqa: E731
    for s, r in sorted(results.items()):
        pc = r["precheck"]
        for k in RECORDS:
            x = pc["sources"][k]
            print(f"| long s{s} | {k} | {pk(x['A_h1'])} | {pk(x['A1_h2'])} | {pk(x['A1_h3'])} | {_f(x['coin_auc'], 3)} | "
                  f"{_f(x['share_r2'], 3)} |")
    for s, r in sorted(results.items()):
        pc = r["precheck"]
        c = pc["coin"]
        print(f"- long s{s}: {pc['n']:,} valid score trees; the coin fires on {c['n_fires']:,} ({_f(c['rate'], 3)}), not on "
              f"{c['n_calm']:,}; the leader share's quantiles (0, 1/4, 1/2, 3/4, 1): "
              + ", ".join(f"{z:.4f}" for z in pc["share_quantiles"]))
    g = {s: r["precheck"]["gate"] for s, r in results.items()}
    passes = bool(g) and all(x["passes"] for x in g.values())
    print(f"\n**The gate** (A >= {GATE_A} from the own h1 on both kinds, on every walker): "
          + "; ".join(f"long s{s} {'passes' if x['passes'] else 'fails'}" for s, x in sorted(g.items()))
          + f" — {'training goes ahead' if passes else 'no training'}")
    print(f"**The secondary read's condition** (the own h1's AUC >= {AUC_LINE}): "
          + "; ".join(f"long s{s} {'met' if x['secondary'] else 'not met'}" for s, x in sorted(g.items())))
    p1 = passes and all(x["p1_A1"] and x["secondary"] and x["p1_auc_stageA"] for x in g.values())
    print(f"**Prediction 1** (A >= {GATE_A} own h1, both kinds and walkers; A1 >= {A1_LINE} own h2 or h3; AUC >= "
          f"{AUC_LINE} own, <= {AUC_STAGEA_MAX} stage A): "
          + "; ".join(f"long s{s}: A1 {'yes' if x['p1_A1'] else 'no'}, own AUC {'yes' if x['secondary'] else 'no'}, "
                      f"stage A AUC {'yes' if x['p1_auc_stageA'] else 'no'}" for s, x in sorted(g.items()))
          + f" — {'met' if p1 else 'missed'}")
    return {"gate": passes, "prediction_1": p1}


def records_report(dirs: list) -> dict:
    res = {}
    for d in dirs:
        with open(os.path.join(d, "own_record.json")) as f:
            r = json.load(f)
        res[r["seed"]] = r
    return print_records(res)


# ---------------------------------------------------------------- the revision: the gate and the condition

def bilinear_rows(X: torch.Tensor, cand: torch.Tensor, true: torch.Tensor, groups: torch.Tensor, l2: float = 1e-3,
                  steps: int = 100):
    """bilinear_probe's fit with the odd rows' correctness: (correct [odd rows], the odd mask), or None."""
    fit = groups % 2 == 0
    if int(fit.sum()) < 2 or int((~fit).sum()) < 1:
        return None
    with torch.enable_grad():
        x = X.double()
        x = x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
        c = cand.double()
        P = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=x.device, requires_grad=True)
        opt = torch.optim.LBFGS([P], max_iter=steps, line_search_fn="strong_wolfe")
        score = lambda m: torch.einsum("rw,rcw->rc", x[m] @ P.T, c[m])  # noqa: E731

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(score(fit), true[fit]) + l2 * P.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
    with torch.no_grad():
        return score(~fit).argmax(-1) == true[~fit], ~fit


def bilinear_probe(X: torch.Tensor, cand: torch.Tensor, true: torch.Tensor, groups: torch.Tensor, l2: float = 1e-3,
                   steps: int = 100):
    """A probe in the head's form: candidate c of row i scored (P RMSNorm(X_i)) . cand_ic, P [W, W] from zero (RMSNorm
    without a gain), fit by cross-entropy on even groups (L2 l2 on the sum of squares, LBFGS, hint_pilot.
    logistic_probe's settings) and scored on odd: the fraction whose argmax is true. X [R, W], cand [R, C, W]."""
    r = bilinear_rows(X, cand, true, groups, l2, steps)
    return None if r is None else float(r[0].double().mean())


def ridge_correct(x: torch.Tensor, y: torch.Tensor, cand: torch.Tensor, true: torch.Tensor, groups: torch.Tensor,
                  lam: float = 1.0) -> tuple:
    """hint_pilot.ridge_probe (cand [R, C, W]) with the odd rows' correctness: (correct [odd rows], the odd mask)."""
    fit = groups % 2 == 0
    x, y, cand = x.double(), y.double(), cand.double()
    mu = x[fit].mean(0)
    xf = x[fit] - mu
    Wm = torch.linalg.solve(xf.T @ xf + lam * torch.eye(x.shape[1], dtype=x.dtype, device=x.device), xf.T @ y[fit])
    pred = torch.nn.functional.normalize((x[~fit] - mu) @ Wm, dim=-1)
    sc = (torch.nn.functional.normalize(cand[~fit], dim=-1) @ pred[..., None])[..., 0]
    return sc.argmax(-1) == true[~fit], ~fit


def top2_share(lg: torch.Tensor) -> torch.Tensor:
    """The leader's share of the two most probable outputs, from logits [N, V] over the walk's outputs."""
    p = lg.double().softmax(-1).topk(2, -1).values
    return (p[:, 0] / (p[:, 0] + p[:, 1]).clamp_min(1e-300)).float()


def revised_probes(keyed1: torch.Tensor, nodes: torch.Tensor, x: torch.Tensor, E: torch.Tensor) -> dict:
    """The revised gate's probe per kind on h1 as the head sees it (keyed1 [N, 4, W]): the tree's seven names, A the
    true one."""
    N = len(keyed1)
    seven = E[torch.cat([x[:, None], nodes], 1) - FIRST_NODE]                                 # [N, 7, W]
    out = {}
    for kind, sel in (("match", MATCH), ("mismatch", ~MATCH)):
        k = int(sel.sum())
        Xk = keyed1[:, sel.to(keyed1.device)].reshape(N * k, -1)
        g = torch.arange(N, device=keyed1.device).repeat_interleave(k)
        out[kind] = bilinear_probe(Xk, seven.repeat_interleave(k, 0), torch.ones(N * k, dtype=torch.long,
                                                                                 device=keyed1.device), g)
    return out


def ridge_errors(keyed1: torch.Tensor, nodes: torch.Tensor, x: torch.Tensor, E: torch.Tensor, coin: torch.Tensor) -> dict:
    """Post hoc: the staged ridge probe for A on h1 (as recorded) per kind, its accuracy and its error rate on the odd
    trees split by whether the coin fires."""
    N = len(keyed1)
    seven = E[torch.cat([x[:, None], nodes], 1) - FIRST_NODE]
    tgt = E[nodes[:, 0] - FIRST_NODE]
    out = {}
    for kind, sel in (("match", MATCH), ("mismatch", ~MATCH)):
        k = int(sel.sum())
        Xk = keyed1[:, sel.to(keyed1.device)].reshape(N * k, -1)
        g = torch.arange(N, device=keyed1.device).repeat_interleave(k)
        ok, odd = ridge_correct(Xk, tgt.repeat_interleave(k, 0), seven.repeat_interleave(k, 0),
                                torch.ones(N * k, dtype=torch.long, device=keyed1.device), g)
        c = coin.to(keyed1.device).repeat_interleave(k)[odd]
        err = ~ok
        out[kind] = {"accuracy": float(ok.double().mean()),
                     "error_fires": float(err[c].double().mean()) if bool(c.any()) else None,
                     "error_calm": float(err[~c].double().mean()) if bool((~c).any()) else None,
                     "rows_fires": int(c.sum()), "rows_calm": int((~c).sum())}
    return out


def revise(cfg: RecordConfig) -> dict:
    """The revision's job per walker (README, step 6): on the score trees' valid first walks, the revised gate (the
    bilinear probe on the own and the stage A h1, the walker's own readout), the revised condition (the AUC of
    1 - the first walk's own leader share for the coin; the stage A walker's share at its h1 beside it), the ridge
    probe's errors split by the coin; own_revised.json in the pool run."""
    dev = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    amp = dev.type == "cuda"
    out = {}
    for s in cfg.seeds():
        pd = cfg.pool_fmt.format(s=s)
        rp = os.path.join(pd, "own_revised.json")
        if os.path.exists(rp):
            with open(rp) as f:
                out[s] = json.load(f)
            continue
        SETS = torch.load(os.path.join(pd, "sets.pt"), map_location="cpu", weights_only=False)
        OWN = torch.load(os.path.join(pd, "own.pt"), map_location="cpu", weights_only=False)
        S, R = SETS["score"], OWN["score"]
        if not torch.equal(R["x"], S["x"]) or not torch.equal(R["valid"], S["valid"]):
            raise ValueError(f"{pd}: the own record's score trees differ from step 5's")
        hwd = cfg.hint_walker_fmt.format(s=s)
        wm, _, _, t, data, _ = hl.load_hint_walker(hwd, dev)
        model, ta, _, _, wstep = load_walker(cfg.walker_fmt.format(s=s), dev, cfg.walker_step)
        E = hp.name_embeddings(model)
        v = S["valid"]
        tr = hd.episode_set(S["seed"], S["size"], t["edges"], data.num_targets, "deterministic")
        b = hl.relabel(tr, S["nodes"], v)
        b = {k: x[v] for k, x in b.items()}
        coin = S["share"][v, COIN_PID] < cfg.cutoff
        types, nodes, x = b["types"].to(dev), b["nodes"].to(dev), b["x"].to(dev)
        hsA = stage_a_record(model, b, isolation(ta), amp, cfg.eval_bs, dev)
        hsO = R["hs"][v].to(dev)
        kt = E[types - FIRST_NODE]
        key1 = lambda h: torch.stack([hp.key_entry1(h.float(), kt[:, a])[:, 0] for _, a in hp.CONDS], 1)  # noqa: E731
        wids = walk_ids(model.config.vocab_size, dev, True)
        with torch.no_grad():
            seven = torch.cat([x[:, None], nodes], 1)
            own_read = float((wm.head(hsO[:, 0])[torch.arange(len(seven), device=dev)[:, None], seven].argmax(-1)
                              == 1).double().mean())
            shareA = top2_share(model.head(hsA[:, 0])[..., wids].float()).cpu()
        shareO = R["share"][v]
        res = {"run": os.path.basename(pd.rstrip("/")), "seed": s, "device": gpu, "n": int(v.sum()),
               "cutoff": cfg.cutoff, "hint_walker": hwd, "stage_a_walker": cfg.walker_fmt.format(s=s),
               "walker_step": wstep,
               "gate": {"own": revised_probes(key1(hsO), nodes, x, E), "stageA": revised_probes(key1(hsA), nodes, x, E),
                        "own_readout": own_read},
               "condition": {"own": auc(1 - shareO, coin), "stageA": auc(1 - shareA, coin),
                             "n_fires": int(coin.sum()), "n_calm": int((~coin).sum())},
               "ridge_errors": ridge_errors(key1(hsO), nodes, x, E, coin)}
        res["passes"] = all(res["gate"]["own"][q] is not None and res["gate"]["own"][q] >= GATE_A - EPS
                            for q in ("match", "mismatch"))
        res["secondary"] = res["condition"]["own"] is not None and res["condition"]["own"] >= AUC_LINE - EPS
        with open(rp + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(rp + ".tmp", rp)
        out[s] = res
        del wm, model
    print_revised(out)
    return out


def print_revised(results: dict) -> dict:
    """The revised gate, the revised condition and the ridge probe's errors ({walker seed: own_revised.json})."""
    pk = lambda d: f"{_f(d['match'], 3)} / {_f(d['mismatch'], 3)}"  # noqa: E731
    print("\n**The revised gate** (the score trees' valid first walks; the bilinear probe in the head's form, fit on even "
          "trees and scored on odd, per kind: matched / mismatched, the two kinds on the same data):")
    print("| walker | trees | own h1 | stage A h1 | the walker's own readout on its h1 |")
    print("|---|---|---|---|---|")
    for s, r in sorted(results.items()):
        g = r["gate"]
        print(f"| long s{s} | {r['n']:,} | {pk(g['own'])} | {pk(g['stageA'])} | {_f(g['own_readout'], 4)} |")
    print("\n**The revised condition** (the AUC of 1 - the leader share at X, one row per tree, for whether the coin fires "
          "under (empty, A1) at H):")
    print("| walker | coin fires / not | own first walk's share | stage A walker's share at its h1 |")
    print("|---|---|---|---|")
    for s, r in sorted(results.items()):
        c = r["condition"]
        print(f"| long s{s} | {c['n_fires']:,} / {c['n_calm']:,} | {_f(c['own'], 3)} | {_f(c['stageA'], 3)} |")
    print("\n**Post hoc: the staged ridge probe on the own h1** (accuracy; error rate on the odd trees' rows where the "
          "coin fires / where it doesn't):")
    print("| walker | kind | accuracy | error: fires (rows) | error: not (rows) |")
    print("|---|---|---|---|---|")
    for s, r in sorted(results.items()):
        for k, x in r["ridge_errors"].items():
            print(f"| long s{s} | {k} | {_f(x['accuracy'], 3)} | {_f(x['error_fires'], 3)} ({x['rows_fires']:,}) | "
                  f"{_f(x['error_calm'], 3)} ({x['rows_calm']:,}) |")
    passes = bool(results) and all(r["passes"] for r in results.values())
    print(f"\n**The revised gate** (>= {GATE_A} from the own h1 on both kinds, on every walker): "
          + "; ".join(f"long s{s} {'passes' if r['passes'] else 'fails'}" for s, r in sorted(results.items()))
          + f" — {'training goes ahead' if passes else 'no training'}")
    print(f"**The revised condition** (>= {AUC_LINE}): "
          + "; ".join(f"long s{s} {'met' if r['secondary'] else 'not met'}" for s, r in sorted(results.items())))
    return {"gate": passes, "secondary": {s: r["secondary"] for s, r in results.items()}}


def revised_report(dirs: list) -> dict:
    res = {}
    for d in dirs:
        with open(os.path.join(d, "own_revised.json")) as f:
            r = json.load(f)
        res[r["seed"]] = r
    return print_revised(res)


# ---------------------------------------------------------------- the diagnostic and the decision rule

SETTINGS = ("typed_stageA", "typed_own", "raw_stageA", "raw_own")     # {type-added, raw h1} x {name embeddings}
RULE_SETTING = "typed_stageA"


@dataclasses.dataclass
class DiagConfig:
    walker_seeds: str = "0,1"
    hint_walker_fmt: str = "checkpoints/extrap/blrW_long_s{s}"
    walker_fmt: str = "checkpoints/extrap/blrA_s{s}"
    pool_fmt: str = "checkpoints/extrap/blrSpool_s{s}"
    walker_step: int = 0
    cutoff: float = H_CUT
    pool_trees: int = 100000
    fit_bs: int = 1024
    max_epochs: int = 50
    fit_lr: float = 1e-3
    stop_tol: float = 1e-4
    l2: float = 1e-3
    perm_seed: int = 0
    num_workers: int = 4
    device: str = "cuda"
    eval_bs: int = 256
    entry: int = 0                                  # the record entry probed: 0 h1, 1 h2, 2 h3
    settings: str = ",".join(SETTINGS)
    rule_setting: str = RULE_SETTING
    score_fit: int = 1                              # also fit on the score trees (even/odd)
    readout: int = 1                                # also the walkers' own readouts
    out_name: str = "own_diag.json"
    target: str = "A"                               # the name probed among the tree's seven: A or B
    rule: int = 1                                   # the decision rule on rule_setting (0: none, the probe reported)

    def seeds(self) -> list:
        return [int(s) for s in self.walker_seeds.split(",") if s.strip()]

    def setting_list(self) -> list:
        return [x for x in self.settings.split(",") if x.strip()]


TARGET_INDEX = {"A": 1, "B": 2}                     # among the seven: X, A, B, A1, A2, B1, B2
H2_PRESET = dict(entry=1, settings="raw_stageA,raw_own", rule_setting="raw_stageA", score_fit=0, readout=0,
                 out_name="own_diag_h2.json")                # A at h2 (README, step 6): no type is added at h2


def rows_of(h1: torch.Tensor, types: torch.Tensor, nodes: torch.Tensor, x: torch.Tensor, E_type: torch.Tensor,
            E_cand: torch.Tensor, typed: bool) -> tuple:
    """(rows [R, W], candidates [R, 7, W], the tree of each row [R]): the type-added h1 (A's type added at h1's RMS,
    with E_type, as the head sees it: a row per observed type, a = 0 then 1) or the raw h1 (a row per tree); the
    tree's seven names (X, A, B, A1, A2, B1, B2) from E_cand, A the second."""
    N = len(h1)
    seven = E_cand[torch.cat([x[:, None], nodes], 1) - FIRST_NODE]
    tree = torch.arange(N, device=h1.device)
    if not typed:
        return h1.float(), seven, tree
    kt = E_type[types - FIRST_NODE]
    X = torch.stack([hp.key_entry1(h1.float()[:, None], kt[:, a])[:, 0] for a in (0, 1)], 1)
    return X.reshape(2 * N, -1), seven.repeat_interleave(2, 0), tree.repeat_interleave(2)


def readout_rows(head, h1: torch.Tensor, types: torch.Tensor, nodes: torch.Tensor, x: torch.Tensor,
                 E_type: torch.Tensor, typed: bool) -> float:
    """A walker's own readout: its tied head on h1 (raw, or type-added as rows_of), the argmax among the seven names."""
    X, _, tree = rows_of(h1, types, nodes, x, E_type, E_type, typed)
    seven = torch.cat([x[:, None], nodes], 1)[tree]
    with torch.no_grad():
        lg = head(X.float())
        return float((lg[torch.arange(len(X), device=X.device)[:, None], seven].argmax(-1) == 1).double().mean())


def split_errors(ok: torch.Tensor, coin_rows: torch.Tensor) -> dict:
    """A probe's accuracy on its scored rows and its error rate where the coin fires and where it doesn't."""
    err, c = ~ok.cpu(), coin_rows.cpu().bool()
    return {"accuracy": float(ok.double().mean()), "error_fires": float(err[c].double().mean()) if bool(c.any()) else None,
            "error_calm": float(err[~c].double().mean()) if bool((~c).any()) else None,
            "rows_fires": int(c.sum()), "rows_calm": int((~c).sum())}


def ce_of(P: torch.Tensor, X: torch.Tensor, cand: torch.Tensor, l2: float, true: int = 1) -> tuple:
    x = X.float()
    x = x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
    sc = torch.einsum("rw,rcw->rc", x @ P.T, cand.float())
    tgt = torch.full((len(x),), true, dtype=torch.long, device=x.device)
    return torch.nn.functional.cross_entropy(sc, tgt) + l2 * P.square().sum(), sc


def pool_fit(make, n: int, W: int, cfg: DiagConfig, dev) -> tuple:
    """The probe fit on n pool trees by minibatches (make(tree indices) -> (rows, candidates, trees)): Adam from zero,
    the mean cross-entropy over the seven plus l2 times the sum of P^2; epochs over the trees shuffled per epoch (seed
    perm_seed) until an epoch's mean loss falls by less than stop_tol, at most max_epochs. (P, {epochs, stopped,
    loss_fit: a full pass, epoch_losses})."""
    P = torch.zeros(W, W, device=dev, requires_grad=True)
    opt = torch.optim.Adam([P], lr=cfg.fit_lr)
    g = torch.Generator().manual_seed(cfg.perm_seed)
    losses, stopped = [], False
    with torch.enable_grad():
        for _ in range(cfg.max_epochs):
            perm = torch.randperm(n, generator=g)
            tot, cnt = 0.0, 0
            for i in range(0, n, cfg.fit_bs):
                X, C, _ = make(perm[i:i + cfg.fit_bs])
                loss, _ = ce_of(P, X, C, cfg.l2, TARGET_INDEX[cfg.target])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(X)
                cnt += len(X)
            losses.append(tot / cnt)
            if len(losses) > 1 and losses[-2] - losses[-1] < cfg.stop_tol:
                stopped = True
                break
    P = P.detach()
    with torch.no_grad():
        tot, cnt = 0.0, 0
        for i in range(0, n, cfg.fit_bs):
            X, C, _ = make(torch.arange(i, min(n, i + cfg.fit_bs)))
            tot += float(ce_of(P, X, C, cfg.l2, TARGET_INDEX[cfg.target])[0]) * len(X)
            cnt += len(X)
    return P, {"epochs": len(losses), "stopped": stopped, "loss_fit": tot / cnt, "epoch_losses": losses}


class IndexChunks(torch.utils.data.IterableDataset):
    """The pool's episodes (hint_data.episode, as in training) for indices 0 ... n - 1 in chunks; worker k of K makes
    chunks k, k + K, ...; each chunk carries its indices."""

    def __init__(self, seed: int, n: int, bs: int, edges: int, num_targets: int):
        self.seed, self.n, self.bs, self.edges, self.num_targets = seed, n, bs, edges, num_targets

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        k, nk = (info.id, info.num_workers) if info is not None else (0, 1)
        for j in range(k, (self.n + self.bs - 1) // self.bs, nk):
            idx = range(j * self.bs, min(self.n, (j + 1) * self.bs))
            b = collate([hd.episode("train", self.seed, i, self.edges, self.num_targets, policy="deterministic",
                                    failure_only=True) for i in idx])
            b["index"] = torch.as_tensor(list(idx))
            yield b


def diagnose(cfg: DiagConfig) -> dict:
    """The diagnostic per walker (README, step 6): the walkers' own readouts, the head-form probe in four settings
    fit on the score trees and on pool trees, the errors split by the coin; own_diag.json in the pool run; the rule."""
    dev = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    amp = dev.type == "cuda"
    out = {}
    for s in cfg.seeds():
        pd = cfg.pool_fmt.format(s=s)
        rp = os.path.join(pd, cfg.out_name)
        if os.path.exists(rp):
            with open(rp) as f:
                out[s] = json.load(f)
            continue
        t0 = time.time()
        Pool = torch.load(os.path.join(pd, "pool.pt"), map_location="cpu", weights_only=False)
        SETS = torch.load(os.path.join(pd, "sets.pt"), map_location="cpu", weights_only=False)
        OWN = torch.load(os.path.join(pd, "own.pt"), map_location="cpu", weights_only=False)
        S, R = SETS["score"], OWN["score"]
        if not torch.equal(R["x"], S["x"]) or not torch.equal(R["valid"], S["valid"]):
            raise ValueError(f"{pd}: the own record's score trees differ from step 5's")
        wm, _, _, t, data, _ = hl.load_hint_walker(cfg.hint_walker_fmt.format(s=s), dev)
        model, ta, _, _, wstep = load_walker(cfg.walker_fmt.format(s=s), dev, cfg.walker_step)
        iso_a, edges, nt = isolation(ta), t["edges"], data.num_targets
        E = {"stageA": hp.name_embeddings(model), "own": hp.name_embeddings(wm)}
        heads = {"stageA": model.head, "own": wm.head}
        # the score trees' valid first walks
        v = S["valid"]
        tr = hd.episode_set(S["seed"], S["size"], edges, nt, "deterministic")
        b = hl.relabel(tr, S["nodes"], v)
        b = {k: x[v] for k, x in b.items()}
        sc = {"types": b["types"].to(dev), "nodes": b["nodes"].to(dev), "x": b["x"].to(dev),
              "h1": {"stageA": stage_a_record(model, b, iso_a, amp, cfg.eval_bs, dev)[:, cfg.entry].float(),
                     "own": R["hs"][v][:, cfg.entry].to(dev).float()},
              "coin": (S["share"][v, COIN_PID] < cfg.cutoff).to(dev)}
        # the pool trees: indices 0 ... pool_trees - 1 with a valid first walk
        n = min(cfg.pool_trees, len(Pool["x"]))
        parts = {"types": [], "nodes": [], "x": [], "stageA": [], "own": []}
        loader = DataLoader(IndexChunks(s, n, cfg.eval_bs, edges, nt), batch_size=None, num_workers=cfg.num_workers,
                            prefetch_factor=4 if cfg.num_workers > 0 else None)
        got = {}
        for bt in loader:
            idx = bt.pop("index")
            if not torch.equal(bt["x"].long(), Pool["x"][idx]) or not torch.equal(OWN["pool"]["x"][idx], Pool["x"][idx]):
                raise ValueError(f"{pd}: the pool's trees and the regenerated episodes differ")
            keep = Pool["valid"][idx]
            bb = hl.relabel(bt, Pool["nodes"][idx], Pool["valid"][idx])
            bb = {k: x[keep] for k, x in bb.items()}
            hA = (hp.forced_record(model, bb["tok"].to(dev), bb["path"].to(dev), iso_a, amp)["hs"][:, cfg.entry].float().cpu()
                  if bool(keep.any()) else torch.zeros(0, model.config.width))
            got[int(idx[0])] = (bb["types"], bb["nodes"], bb["x"].long(), hA,
                                OWN["pool"]["hs"][idx][keep][:, cfg.entry].float())
        for j in sorted(got):
            for k, x in zip(("types", "nodes", "x", "stageA", "own"), got[j]):
                parts[k].append(x)
        pl = {k: torch.cat(x).to(dev) for k, x in parts.items()}
        npool = len(pl["x"])
        res = {"run": os.path.basename(pd.rstrip("/")), "seed": s, "device": gpu, "walker_step": wstep,
               "n_score": int(v.sum()), "n_pool": npool, "pool_trees": n, "config": dataclasses.asdict(cfg),
               "readout": {}, "probes": {}}
        for rec in RECORDS:
            if cfg.readout:
                res["readout"][rec] = {
                    ("typed" if typed else "raw"): readout_rows(heads[rec], sc["h1"][rec], sc["types"], sc["nodes"],
                                                                sc["x"], E["stageA"], typed) for typed in (True, False)}
            res["probes"][rec] = {}
            for st in cfg.setting_list():
                typed, emb = st.startswith("typed"), st.split("_")[1]
                X, C, tree = rows_of(sc["h1"][rec], sc["types"], sc["nodes"], sc["x"], E["stageA"], E[emb], typed)
                sfit = None
                ti = TARGET_INDEX[cfg.target]
                if cfg.score_fit:
                    ones = torch.full((len(X),), ti, dtype=torch.long, device=dev)
                    ok, odd = bilinear_rows(X, C, ones, tree, cfg.l2)
                    sfit = split_errors(ok, sc["coin"][tree][odd])

                def make(ix, rec=rec, typed=typed, emb=emb):
                    ix = ix.to(dev)
                    return rows_of(pl[rec][ix], pl["types"][ix], pl["nodes"][ix], pl["x"][ix], E["stageA"], E[emb], typed)
                P, info = pool_fit(make, npool, model.config.width, cfg, dev)
                with torch.no_grad():
                    loss_s, scs = ce_of(P, X, C, cfg.l2, ti)
                pfit = {**split_errors(scs.argmax(-1) == ti, sc["coin"][tree]), **info, "loss_score": float(loss_s)}
                res["probes"][rec][st] = {"score_fit": sfit, "pool_fit": pfit}
                print(f"long s{s} {rec} {st}: score fit {_f(sfit and sfit['accuracy'], 4)}; pool fit {pfit['accuracy']:.4f} "
                      f"({info['epochs']} epochs, loss {info['loss_fit']:.4f})", flush=True)
        res["rule"] = (res["probes"]["own"][cfg.rule_setting]["pool_fit"]["accuracy"] >= GATE_A - EPS) if cfg.rule else None
        res["minutes"] = (time.time() - t0) / 60
        with open(rp + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(rp + ".tmp", rp)
        out[s] = res
        del wm, model, pl
    print_diag(out)
    return out


def print_diag(results: dict) -> dict:
    """The readouts, the probes' tables, the rule ({walker seed: own_diag.json or own_diag_h2.json})."""
    conf = next(iter(results.values()))["config"]
    hk = f"h{conf.get('entry', 0) + 1}"
    rule_st = conf.get("rule_setting", RULE_SETTING)
    sts = [x for x in conf.get("settings", ",".join(SETTINGS)).split(",") if x]
    if any(r["readout"] for r in results.values()):
        print(f"\n**The walkers' own readouts** (the tied head on {hk}, the argmax among the seven names; the score trees' "
              "valid first walks): raw / type-added")
        for s, r in sorted(results.items()):
            print(f"- long s{s}: " + "; ".join(f"{rec} {hk} {_f(x['raw'], 4)} / {_f(x['typed'], 4)}"
                                               for rec, x in r["readout"].items()))
    tg = conf.get("target", "A")
    print(f"\n**The head-form probe** ({tg} among the seven, at {hk}; the score-tree fit scored on odd trees, the pool fit "
          "on all the score trees; error where the coin fires / where it doesn't):")
    print(f"| walker | {hk} | setting | score fit | its errors | pool fit | its errors | epochs (stop) | loss: fit / score |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s, r in sorted(results.items()):
        for rec, ps in r["probes"].items():
            for st, x in ps.items():
                a, b = x["score_fit"], x["pool_fit"]
                sa = "– | –" if a is None else f"{_f(a['accuracy'], 4)} | {_f(a['error_fires'], 3)} / {_f(a['error_calm'], 3)}"
                print(f"| long s{s} | {rec} | {st} | {sa} | {_f(b['accuracy'], 4)} | {_f(b['error_fires'], 3)} / "
                      f"{_f(b['error_calm'], 3)} | {b['epochs']} ({'stop' if b['stopped'] else 'cap'}) | "
                      f"{b['loss_fit']:.4f} / {b['loss_score']:.4f} |")
    for s, r in sorted(results.items()):
        print(f"- long s{s}: {r['n_pool']:,} pool trees of {r['pool_trees']:,}, {r['n_score']:,} score trees; "
              f"{r['minutes']:.1f} min on {r['device']}")
    if not conf.get("rule", 1):
        return {"rule": None, "own_settings": None}
    passes = bool(results) and all(r["rule"] for r in results.values())
    print(f"\n**The rule** (the own {hk}, {rule_st}, fit on pool trees: >= {GATE_A} on both walkers): "
          + "; ".join(f"long s{s} {'passes' if r['rule'] else 'fails'}" for s, r in sorted(results.items()))
          + f" — {'passes' if passes else 'fails'}")
    own_pass = {st: all(r["probes"]["own"][st]["pool_fit"]["accuracy"] >= GATE_A - EPS for r in results.values())
                for st in sts}
    print(f"**Own {hk} settings at >= 0.9 on both walkers (pool fit):** "
          + ", ".join(f"{st} {'yes' if x else 'no'}" for st, x in own_pass.items()))
    return {"rule": passes, "own_settings": own_pass}


def diag_report(dirs: list, name: str = "own_diag.json") -> dict:
    res = {}
    for d in dirs:
        with open(os.path.join(d, name)) as f:
            r = json.load(f)
        res[r["seed"]] = r
    return print_diag(res)


# ---------------------------------------------------------------- the head sets

def headsets() -> list:
    """(record, source, arm, merge): the 8 main cells, the 6 controls (own record, independent)."""
    main = [(rec, v, "main", k) for rec in RECORDS for v in hs.SOURCES for k in hs.KINDS]
    controls = [("own", v, a, "indep") for v in hs.SOURCES for a in hs.CONTROL_ARMS]
    return main + controls


def hs_name(k: tuple) -> str:
    return "_".join(k)


def step5_name(k: tuple) -> str:
    """The step 5 head set a stage A cell replicates (J_new at H)."""
    rec, v, a, kind = k
    return hs.hs_name((v, a, kind, "new", "H"))


def own_features(fe: dict, own_hs: torch.Tensor, bt: dict, E: torch.Tensor, conds: bool) -> dict:
    """fe (hint_pilot.frozen_features) with the record replaced by the own states own_hs [B, 3, W]: A's type added to
    h1 as frozen_features adds it (both types with conds, else the batch's own a); o', visited and the rest kept."""
    kt = E[bt["types"] - FIRST_NODE]
    ar = torch.arange(len(kt), device=kt.device)
    pick = lambda which: kt[:, which] if which in (0, 1) else kt[ar, bt[which]]  # noqa: E731
    h = own_hs.float()
    rec = {None: h}
    for a in ((0, 1) if conds else ("a",)):
        rec[a] = hp.key_entry1(h, pick(a))
    return {**fe, "rec": rec}


def initialize(heads: dict, head_seed: int, W: int, f0: dict, device) -> dict:
    """Step 5's initialization per record and arm: torch.manual_seed(head_seed), a HintHeads, W_f scaled on the step-0
    batch with the head set's own input (f0: {record: features}); the shared cells take that head, the independent
    ones its twin."""
    wf = {}
    for rec in RECORDS:
        for v, a in hp.HEADSETS:
            ks = [k for k in heads if k[:3] == (rec, v, a)]
            if not ks:
                continue
            torch.manual_seed(head_seed)
            h = hp.HintHeads(W).to(device)
            wf[f"{rec}_{v}_{a}"] = hp.wf_scale(h, *hp.headset_input(f0[rec], v, a, "r", "a"))
            for k in ks:
                heads[k].load_state_dict(h.state_dict() if k[3] == "shared" else hm.twin_state(h.state_dict()))
    return wf


# ---------------------------------------------------------------- the new measurements

def per_tree_A(P: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
    """The favorite's mass on A per visited tree, averaged over the matched conditions."""
    return P[vis][:, MATCH, 0, hd.A].mean(1)


def coin_split(P: torch.Tensor, vis: torch.Tensor, coin: torch.Tensor) -> dict:
    """On matched failures, the favorite's mean mass on A where the coin fires under (empty, A1) at H and where it
    doesn't, the difference, and the trees in each group."""
    a, c = per_tree_A(P, vis), coin[vis].bool()
    f = float(a[c].mean()) if bool(c.any()) else None
    q = float(a[~c].mean()) if bool((~c).any()) else None
    return {"fires": f, "calm": q, "difference": None if f is None or q is None else f - q,
            "n_fires": int(c.sum()), "n_calm": int((~c).sum())}


def share_mass(P: torch.Tensor, vis: torch.Tensor, share: torch.Tensor) -> dict:
    """On matched failures, the favorite's mass on A against the first walk's leader share at X: per quartile bin of
    the share (bins by the quartiles; ties at an edge go below), the trees and the mean mass; and Pearson's r."""
    a, s = per_tree_A(P, vis), share[vis].double()
    if len(s) < 2:
        return {"edges": None, "bins": [], "r": None}
    q = torch.quantile(s, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
    b = torch.bucketize(s, q)
    bins = [{"n": int((b == i).sum()), "mass": float(a[b == i].mean()) if bool((b == i).any()) else None}
            for i in range(4)]
    sa, ss = a - a.mean(), s - s.mean()
    den = float(sa.norm() * ss.norm())
    return {"edges": [float(z) for z in q], "bins": bins, "r": float((sa * ss).sum()) / den if den > 0 else None}


# ---------------------------------------------------------------- training

@dataclasses.dataclass
class OwnConfig:
    mode: str = "train"
    walker: str = ""
    c1: str = ""
    pool: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    seed: int = 0
    replicate: int = 0
    cutoff: float = H_CUT
    step5_fmt: str = "checkpoints/extrap/blrS_s{s}_r{r}"
    walker_step: int = 0
    c1_step: int = hp.C1_STEPS
    steps: int = 10000
    batch_size: int = 128
    lr: float = 1e-3
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    first_check: int = 100
    check_interval: int = 500
    probe_interval: int = 2000
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    eval_bs: int = 256

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    @property
    def head_seed(self) -> int:
        return self.seed + hl.REPLICATE_OFFSET * self.replicate

    def validate(self) -> None:
        if not self.walker or not self.c1 or not self.pool or not self.run_name:
            raise ValueError("--walker, --c1, --pool and --run_name are required")
        if not 0.5 < self.cutoff <= 1:
            raise ValueError(f"--cutoff must lie in (0.5, 1], got {self.cutoff}")
        if not 0 <= self.replicate < hl.REPLICATES:
            raise ValueError(f"replicate must be in 0 ... {hl.REPLICATES - 1}, got {self.replicate}")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval ({self.check_interval})")
        if self.probe_interval < 1 or self.probe_interval % self.check_interval:
            raise ValueError(f"probe_interval ({self.probe_interval}) must be a multiple of check_interval")
        if not 0 < self.first_check < self.check_interval:
            raise ValueError(f"first_check ({self.first_check}) must lie between 0 and check_interval")


def set_features(model, c1, st: dict, ow: dict, key: str, edges: int, nt: int, n: int, isolate, amp: bool,
                 E: torch.Tensor, cut: float, eval_bs: int, device, extra: dict = None) -> tuple:
    """One tree set's frozen features for scoring (the four conditions): ([(batch, {record: features})], the invalid
    trees); st the pool run's set (sets.pt), ow the own record's (own.pt); extra: more per-tree tensors for the batches
    ({name: [N, ...]}, the set's trees in order)."""
    tr = hd.episode_set(st["seed"], st["size"], edges, nt, "deterministic")
    if not torch.equal(tr["x"].long(), st["x"]) or not torch.equal(ow["x"], st["x"]):
        raise ValueError(f"the pool's {key} trees, the own record's and the regenerated set differ")
    b = hl.relabel(tr, st["nodes"], st["valid"])
    b["table7"] = hs.tables_of(st["g_ext"])
    b["t_H0"], b["t_H1"] = hs.rule_tables(st, cut)
    b["own_hs"], b["lead_share"] = ow["hs"], ow["share"]
    b["coin"] = st["share"][:, COIN_PID] < cut
    b.update(extra or {})
    keep = st["valid"]
    b = {k: v[keep] for k, v in b.items()}
    feats = hp.features_of_set(model, c1, b, n, isolate, nt, amp, E, eval_bs, device)
    return ([(bt, {"stageA": fe, "own": own_features(fe, bt["own_hs"], bt, E, True)}) for bt, fe in feats],
            int((~keep).sum()))


def of(feats: list, rec: str) -> list:
    """A record's features from set_features' list."""
    return [(bt, F[rec]) for bt, F in feats]


def load_own(pool: str, size: int) -> tuple:
    """(own.pt, own_record.json) of a pool run; refused unless the record is step 5's first walks exactly."""
    rp = os.path.join(pool, "own_record.json")
    if not os.path.exists(rp) or not os.path.exists(os.path.join(pool, "own.pt")):
        raise FileNotFoundError(f"{pool}: no own record (hint_own --mode record)")
    with open(rp) as f:
        info = json.load(f)
    bad = {k: x["differences"] for k, x in info["reproduction"].items() if not x["exact"]}
    if bad:
        raise ValueError(f"{pool}: the own record's first walks differ from step 5's ({bad} trees)")
    OWN = torch.load(os.path.join(pool, "own.pt"), map_location="cpu", weights_only=False)
    if len(OWN["pool"]["x"]) != size:
        raise ValueError(f"{pool}: the own record holds {len(OWN['pool']['x'])} pool trees, the pool {size}")
    return OWN, info


def train(cfg: OwnConfig, stop_after: int = None) -> dict:
    """Train (or resume) one walker and head seed's 14 head sets; returns result.json's content. stop_after: save
    and return at this step (an interruption, in tests)."""
    cfg.validate()
    result_path = os.path.join(cfg.run_dir, "result.json")
    if os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    c1 = hp.load_c1(cfg.c1, model, cfg.walker, device, cfg.c1_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E = hp.name_embeddings(model)
    W = model.config.width
    P, SETS = hs.load_pool(hs.StochConfig(walker=cfg.walker, pool=cfg.pool, seed=cfg.seed, batch_size=cfg.batch_size),
                           edges, nt)
    size = int(P["meta"]["size"])
    OWN, info = load_own(cfg.pool, size)
    cut = cfg.cutoff
    HS = headsets()
    NAMES = [hs_name(k) for k in HS]
    heads = {k: (hp.HintHeads(W) if k[3] == "shared" else hm.TwinHintHeads(W)).to(device) for k in HS}

    def optimizers():
        return {k: torch.optim.AdamW(hp.param_groups(h, cfg.weight_decay) if k[3] == "shared"
                                     else hm.groups(h, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
                for k, h in heads.items()}

    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    clipped = {k: 0 for k in NAMES}
    no_pair = {k: 0 for k in NAMES}
    sets = {}

    def pool_batch(bt: dict) -> dict:
        idx = bt.pop("index")
        if not bool((P["x"][idx] == bt["x"]).all()) or not bool((OWN["pool"]["x"][idx] == bt["x"]).all()):
            raise ValueError("the pool's trees, the own record's and the regenerated episodes differ")
        b = hl.relabel(bt, P["nodes"][idx], P["valid"][idx])
        sub = {k: P[k][idx] for k in ("share", "lead_low", "g_ext", "f_ext", "g_atx", "f_atx")}
        b["t_H0"], b["t_H1"] = hs.rule_tables(sub, cut)
        b["own_hs"] = OWN["pool"]["hs"][idx]
        return b

    def both(fe: dict, bt: dict, conds: bool) -> dict:
        return {"stageA": fe, "own": own_features(fe, bt["own_hs"], bt, E, conds)}

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        opts = optimizers()
        for k, nm in zip(HS, NAMES):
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
        f0 = both(hp.frozen_features(model, c1, b0, n, isolate, nt, amp, E, conds=False), b0, False)
        wf = initialize(heads, cfg.head_seed, W, f0, device)
        opts = optimizers()
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
            json.dump({"hint_own": dataclasses.asdict(cfg), "head_seed": cfg.head_seed, "device": gpu, "cutoff": cut,
                       "walker_step": wstep, "n_max": n, "wf_scale": wf, "headsets": NAMES,
                       "num_params": {nm: sum(p.numel() for p in heads[k].parameters()) for k, nm in zip(HS, NAMES)},
                       "pool": {"dir": cfg.pool, "size": size, "device": P["meta"]["device"],
                                "first_valid": P["meta"]["first_valid"], "hint_walker": P["meta"]["hint_walker"]},
                       "own_record": {"device": info["device"], "iterations": info["iterations"],
                                      "gate": info["precheck"]["gate"]}}, f, indent=1)
        open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name}: seed {cfg.seed}, replicate {cfg.replicate} (head seed {cfg.head_seed}), {len(HS)} head "
          f"sets on {gpu}; cutoff {cut:.2f}; pool {cfg.pool} ({size:,} trees, built on {P['meta']['device']}; own record "
          f"on {info['device']})", flush=True)

    def save():
        ck = {"heads": {nm: heads[k].state_dict() for k, nm in zip(HS, NAMES)},
              "optimizer": {nm: opts[k].state_dict() for k, nm in zip(HS, NAMES)}, "step": step,
              "clipped": clipped, "no_pair": no_pair, "config": dataclasses.asdict(cfg)}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def labeled(key: str):
        if key not in sets:
            sets[key] = set_features(model, c1, SETS[key], OWN[key], key, edges, nt, n, isolate, amp, E, cut,
                                     cfg.eval_bs, device)
        return sets[key]

    rule_keys = {"H": ["t_H0", "t_H1"], "greedy": ["table7"]}

    def check(at: int):
        feats, ninv = labeled("check")
        Ts = hs.set_tables(feats, rule_keys["H"])
        coin = torch.cat([bt["coin"].cpu() for bt, _ in feats])
        row = {"step": at, "check": {}, "clipped": {k: clipped[k] / max(1, at) for k in NAMES},
               "no_pair_train": dict(no_pair)}
        for k, nm in zip(HS, NAMES):
            Pk, ce, cc, vis = hs.head_outputs(heads[k], of(feats, k[0]), k[1], k[2], E)
            s = hs.rule_scores(Pk, ce, cc, Ts, vis, ninv)
            row["check"][nm] = {"overall": s["expected"]["overall"], "match": s["expected"]["match"],
                                "mismatch": s["expected"]["mismatch"], "drop_match": s["drop_match"],
                                "fav_A": hs.fav_A(Pk, vis), "coin": coin_split(Pk, vis, coin)}
        if at % cfg.probe_interval == 0:
            row["probes"] = {nm: hi.probe_slim(hi.probes(heads[k], of(feats, k[0]), k[1], E))
                             for k, nm in zip(HS, NAMES) if k[2] == "main"}
        log(row)
        print(f"step {at}: " + "; ".join(f"{nm} {_f(s['overall'])} (match {_f(s['match'])}, drop {_f(s['drop_match'])})"
                                         for nm, s in row["check"].items() if "_main_" in nm), flush=True)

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
        F = both(hp.frozen_features(model, c1, bt, n, isolate, nt, amp, E, conds=False), bt, False)
        vis = F["stageA"]["visited"] & bt["walker_valid"]
        match = bt["r"] == bt["a"]
        for k, nm in zip(HS, NAMES):
            rec, v, a, kind = k
            h, opt = heads[k], opts[k]
            for g in opt.param_groups:
                g["lr"] = hl.lr_at(step, cfg)
            o1, hs_ = hp.headset_input(F[rec], v, a, "r", "a")
            _, lp = hl.class_lp(h, o1, hs_, E, bt, False)
            tm = hp.target_mask(a, match)
            J, ok = hs.objective_two(lp, bt["t_H0"], bt["t_H1"], tm, "new")
            lab_ = (vis & ok).float()
            loss = -(J * lab_).sum() / lab_.sum().clamp(min=1)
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
    res = {"run": cfg.run_name, "kind": "own", "seed": cfg.seed, "replicate": cfg.replicate,
           "head_seed": cfg.head_seed, "walker": cfg.walker, "c1": cfg.c1, "pool": cfg.pool,
           "hint_walker": P["meta"]["hint_walker"], "pool_device": P["meta"]["device"], "record_device": info["device"],
           "device": gpu, "cutoff": cut, "walker_step": wstep, "status": "completed", "end_step": step,
           "step5_run": cfg.step5_fmt.format(s=cfg.seed, r=cfg.replicate),
           "clipped": {k: clipped[k] / step for k in NAMES}, "no_pair_train": no_pair}
    feats, ninv = labeled("score")
    Ts = {r: hs.set_tables(feats, ks) for r, ks in rule_keys.items()}
    vis_all = torch.cat([F["stageA"]["visited"].cpu() for _, F in feats]).bool()
    coin = torch.cat([bt["coin"].cpu() for bt, _ in feats])
    share = torch.cat([bt["lead_share"].cpu() for bt, _ in feats])
    res["n_score"], res["n_invalid"] = int(vis_all.sum()), ninv
    res["coin_visited"] = {"n_fires": int((coin & vis_all).sum()), "n_calm": int((~coin & vis_all).sum())}
    res["rows"] = {r: hs.rows_of(T, vis_all) for r, T in Ts.items()}
    res["eval"], res["coin"], res["share_mass"], res["classes"], res["probes_final"] = {}, {}, {}, {}, {}
    for k, nm in zip(HS, NAMES):
        fk = of(feats, k[0])
        Pk, ce, cc, vis = hs.head_outputs(heads[k], fk, k[1], k[2], E)
        res["eval"][nm] = {r: hs.rule_scores(Pk, ce, cc, T, vis, ninv) for r, T in Ts.items()}
        res["coin"][nm] = coin_split(Pk, vis, coin)
        res["share_mass"][nm] = share_mass(Pk, vis, share)
        res["classes"][nm] = hs.class_mass(Pk, vis)
        if k[2] == "main":
            res["probes_final"][nm] = hi.probes(heads[k], fk, k[1], E)
    res["identity"] = hp.set_checks(model, c1, of(feats, "stageA"), E)
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    res["checks"] = [{"step": r["step"], **r["check"]} for r in rows if "check" in r]
    res["probe_checks"] = [{"step": r["step"], **r["probes"]} for r in rows if "probes" in r]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the criterion, the predictions, the report

def meets(r: dict, nm: str) -> bool:
    """Step 5's per-seed condition at H: expected overall >= 0.70 and the favorite-off drop on matched retries >= G / 2
    (G on the job's score trees at H)."""
    e = r["eval"][nm]["H"]
    return bool(e["expected"]["overall"] >= hs.LINE - EPS and e["drop_match"] >= r["rows"]["H"]["G"] / 2 - EPS)


def margins(r: dict, nm: str) -> dict:
    """How far a seed's cell lies from each line (expected overall - 0.70, drop - G / 2), and whether either is within
    NEAR_LINE."""
    e = r["eval"][nm]["H"]
    a, b = e["expected"]["overall"] - hs.LINE, e["drop_match"] - r["rows"]["H"]["G"] / 2
    return {"overall": a, "drop": b, "near": bool(abs(a) <= NEAR_LINE + EPS or abs(b) <= NEAR_LINE + EPS)}


STEP5_FIELDS = (("expected", "overall"), ("expected", "match"), ("expected", "mismatch"), ("drop_match", None))


def step5_check(r: dict, s5: dict) -> dict:
    """Prediction 3 for one run: each stage A cell against step 5's same head set (the same walker and replicate),
    under H and greedy: whether the scores are equal, and the difference in expected overall at H; holds: equal where
    the device names match exactly, else within REPRO_OVERALL."""
    same = r["device"] == s5["device"]
    out = {"step5_run": s5["run"], "device": r["device"], "step5_device": s5["device"], "same_device": same,
           "cells": {}}
    get = lambda e, a, b: e[a] if b is None else e[a][b]  # noqa: E731
    for k in headsets():
        if k[0] != "stageA":
            continue
        nm, n5 = hs_name(k), step5_name(k)
        eq = all(get(r["eval"][nm][q], a, b) == get(s5["eval"][n5][q], a, b) for q in ("H", "greedy")
                 for a, b in STEP5_FIELDS)
        d = r["eval"][nm]["H"]["expected"]["overall"] - s5["eval"][n5]["H"]["expected"]["overall"]
        out["cells"][nm] = {"equal": eq, "difference": d,
                            "holds": bool(eq if same else abs(d) <= REPRO_OVERALL + EPS)}
    out["holds"] = all(x["holds"] for x in out["cells"].values())
    return out


READ_PARITY = {(True, True): "parity holds (both learned): the head learns from the walker's own states as well as "
                             "from the reconstruction",
               (False, False): "parity holds (neither learned)",
               (False, True): "own fails where stage A passes: the reconstruction carried something the own states don't "
                              "make readable to the merge (the probes say what)",
               (True, False): "own passes where stage A fails: the walker's own states carry more than the "
                              "reconstruction"}


def compare(runs: list, records: dict = None, step5: dict = None) -> dict:
    """The criterion per walker and cell, predictions 1-4 and the readings, from the runs' result.json, the pool runs'
    own_record.json ({walker seed: record}) and step 5's runs ({run name: result.json})."""
    by = {}
    for r in runs:
        by.setdefault(r["seed"], []).append(r)
    walkers = sorted(by)
    crit = {}
    for w in walkers:
        rs = sorted(by[w], key=lambda r: r["replicate"])
        for k in headsets():
            nm = hs_name(k)
            ms = [meets(r, nm) for r in rs]
            crit[(w, nm)] = {"meets": ms, "count": sum(ms), "learned": sum(ms) >= hs.SEEDS_NEEDED,
                             "margins": [margins(r, nm) for r in rs], "replicates": [r["replicate"] for r in rs]}
    L = lambda w, rec, v, kind: crit[(w, hs_name((rec, v, "main", kind)))]["learned"]  # noqa: E731
    P = {}
    sec = {w: (records[w]["revised"]["secondary"] if "revised" in records[w] else records[w]["precheck"]["gate"]["secondary"])
           for w in walkers if records and w in records}
    if records and all(w in records for w in walkers):
        g = {w: records[w]["precheck"]["gate"] for w in walkers}
        P["1_precheck"] = {"walkers": g, "met": all(x["passes"] and x["p1_A1"] and x["secondary"] and x["p1_auc_stageA"]
                                                    for x in g.values())}
    else:
        g = {}
        P["1_precheck"] = {"walkers": None, "met": None}
    par = {}
    for w in walkers:
        for (v, kind), want in EXPECTED.items():
            o, s = L(w, "own", v, kind), L(w, "stageA", v, kind)
            cs = [crit[(w, hs_name((rec, v, "main", kind)))] for rec in RECORDS]
            near = sorted({rep for c in cs for rep, m in zip(c["replicates"], c["margins"]) if m["near"]})
            par[f"s{w} {v} {kind}"] = {"own": o, "stageA": s, "parity": o == s, "expected": want,
                                       "as_expected": o == want and s == want, "near_replicates": near}
    P["2_parity"] = {"cells": par, "met": all(x["parity"] for x in par.values())}
    p3 = []
    for r in runs:
        s5 = (step5 or {}).get(os.path.basename(r["step5_run"].rstrip("/")))
        p3.append({"run": r["run"], **(step5_check(r, s5) if s5 else {"step5_run": r["step5_run"], "holds": None})})
    P["3_step5"] = {"runs": p3, "met": None if any(x["holds"] is None for x in p3) else all(x["holds"] for x in p3)}
    p4 = {}
    for w in walkers:
        rs = sorted(by[w], key=lambda r: r["replicate"])
        for v, kind in EXPECTED:
            if not L(w, "own", v, kind):
                continue
            on, sn = hs_name(("own", v, "main", kind)), hs_name(("stageA", v, "main", kind))
            od = [r["coin"][on]["difference"] for r in rs]
            sd = [r["coin"][sn]["difference"] for r in rs]
            ho = sum(d is not None and d >= COIN_DIFF - EPS for d in od) >= hs.SEEDS_NEEDED
            hsA = sum(d is not None and abs(d) < COIN_STAGEA for d in sd) >= hs.SEEDS_NEEDED
            p4[f"s{w} {v} {kind}"] = {"own": od, "stageA": sd, "own_holds": ho, "stageA_holds": hsA,
                                      "read": sec.get(w)}
    read = [x for x in p4.values() if x["read"]]
    P["4_secondary"] = {"cells": p4, "met": (all(x["own_holds"] and x["stageA_holds"] for x in read) if read else None)}
    readings = {}
    for w in walkers:
        for v, kind in EXPECTED:
            readings[f"s{w} {v} {kind}"] = READ_PARITY[(L(w, "own", v, kind), L(w, "stageA", v, kind))]
        cs = [x for k, x in p4.items() if k.startswith(f"s{w} ")]
        if not sec.get(w):
            readings[f"s{w} secondary"] = "not read (the secondary read's condition not met, or the pre-check missing)"
        elif cs and all(x["own_holds"] and x["stageA_holds"] for x in cs):
            readings[f"s{w} secondary"] = "met: the head uses the walker's confidence, which the reconstruction could " \
                                          "not give it"
        else:
            readings[f"s{w} secondary"] = "not met" if cs else "no learned own cell"
    return {"criterion": {f"s{w} {nm}": x for (w, nm), x in crit.items()}, "predictions": P, "readings": readings,
            "devices": {r["run"]: r["device"] for r in runs}}


def print_run(r: dict) -> None:
    print(f"\n{r['run']}: walker s{r['seed']}, replicate {r['replicate']}, {r['end_step']} steps on {r['device']} (pool "
          f"on {r['pool_device']}, own record on {r['record_device']}); cutoff {r['cutoff']:.2f}; the score trees: "
          + "; ".join(f"{q}: G {x['G']:+.4f}, S {x['S']:.4f}, collision {x['collision']:+.4f}"
                      for q, x in r["rows"].items())
          + f"; visited trees where the coin fires {r['coin_visited']['n_fires']}, not {r['coin_visited']['n_calm']}")
    print("| head set | rule | expected overall | retries match / mismatch | drop: matched / overall | learned the match | "
          "swap loss match / mismatch (fraction) | mass on A, matched: coin fires / not (difference) | meets | clipped |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for nm, ev in r["eval"].items():
        for q in ("H", "greedy"):
            e = ev[q]
            sw = e["swap"]
            fr = lambda k: "–" if sw["fraction"][k] is None else f"{sw['fraction'][k]:.2f}"  # noqa: E731
            c = r["coin"][nm]
            cd = "–" if c["difference"] is None else f"{c['difference']:+.4f}"
            cs = f"{_f(c['fires'], 4)} / {_f(c['calm'], 4)} ({cd})" if q == "H" else "–"
            print(f"| {nm} | {q} | {_f(e['expected']['overall'])} | {_f(e['expected']['match'])} / "
                  f"{_f(e['expected']['mismatch'])} | {_f(e['drop_match'])} / {_f(e['drop_overall'])} | "
                  f"{'yes' if e['learned_match'] else 'no'} | {_f(sw['loss']['match'], 4)} ({fr('match')}) / "
                  f"{_f(sw['loss']['mismatch'], 4)} ({fr('mismatch')}) | {cs} | "
                  + (("yes" if meets(r, nm) else "no") if q == "H" and "_main_" in nm else "–")
                  + f" | {_f(r['clipped'][nm], 2)} |")
    print("Reported, not read: under greedy execution, the favorite's mass on A on matched failures against the first "
          "walk's leader share (quartile bins: trees, mass; Pearson's r):")
    for nm, x in r["share_mass"].items():
        print(f"- {nm}: " + ", ".join(f"{b['n']}: {_f(b['mass'], 4)}" for b in x["bins"]) + f"; r {_f(x['r'], 3)}")


def report(dirs: list) -> dict:
    runs = []
    for d in dirs:
        p = os.path.join(d, "result.json")
        if not os.path.exists(p):
            print(f"{d}: no result.json")
            continue
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        return {}
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        print_run(r)
    records, step5 = {}, {}
    for r in runs:
        rp = os.path.join(r["pool"], "own_record.json")
        if os.path.exists(rp) and r["seed"] not in records:
            with open(rp) as f:
                records[r["seed"]] = json.load(f)
        vp = os.path.join(r["pool"], "own_revised.json")
        if r["seed"] in records and os.path.exists(vp):
            with open(vp) as f:
                records[r["seed"]]["revised"] = json.load(f)
        sp = os.path.join(r["step5_run"], "result.json")
        if os.path.exists(sp):
            with open(sp) as f:
                step5[os.path.basename(r["step5_run"].rstrip("/"))] = json.load(f)
    c = compare(runs, records, step5)
    P = c["predictions"]
    met = lambda x: "–" if x is None else ("met" if x else "missed")  # noqa: E731
    yn = lambda x: "yes" if x else "no"  # noqa: E731
    print("\n**Devices:** " + "; ".join(f"{k} {v}" for k, v in c["devices"].items()))
    print(f"\n**The criterion** (at H: expected overall >= {hs.LINE} and the favorite-off drop on matched retries >= "
          f"G / 2 in the same seed, in at least {hs.SEEDS_NEEDED} of 3 seeds per walker; within {NEAR_LINE} of a line: "
          f"marked *):")
    for k, x in c["criterion"].items():
        print(f"- {k}: " + " / ".join(("yes" if m else "no") + ("*" if g["near"] else "")
                                      for m, g in zip(x["meets"], x["margins"]))
              + f" ({x['count']}): {'learned' if x['learned'] else 'not learned'}")
    p1 = P["1_precheck"]
    print(f"\n1. Pre-check: {met(p1['met'])}" + ("" if not p1["walkers"] else " (" + "; ".join(
        f"s{w}: gate {yn(x['passes'])}, A1 {yn(x['p1_A1'])}, own AUC {yn(x['secondary'])}, stage A AUC "
        f"{yn(x['p1_auc_stageA'])}" for w, x in p1["walkers"].items()) + ")"))
    print("2. Parity (own against the same jobs' stage A pair; step 5's verdicts the expectation): " + "; ".join(
        f"{k}: own {yn(x['own'])}, stage A {yn(x['stageA'])}, parity {yn(x['parity'])}, as expected "
        f"{yn(x['as_expected'])}" + (f", hinges on the margin (within {NEAR_LINE}) in r{x['near_replicates']}"
                                     if x["near_replicates"] else "")
        for k, x in P["2_parity"]["cells"].items()) + f" — {met(P['2_parity']['met'])}")
    print("3. The stage A cells against step 5 (equal where the device names match exactly, else within "
          f"{REPRO_OVERALL} in expected overall at H): " + "; ".join(
              f"{x['run']}: " + ("step 5 not found" if x["holds"] is None else
                                 f"{'same' if x['same_device'] else 'different'} device ({x['device']} / "
                                 f"{x['step5_device']}), " + ", ".join(
                                     f"{nm} " + ("equal" if y["equal"] else format(y["difference"], "+.5f"))
                                     for nm, y in x["cells"].items()))
              for x in P["3_step5"]["runs"]) + f" — {met(P['3_step5']['met'])}")
    print(f"4. The secondary read (learned own cells: the coin-split difference >= {COIN_DIFF} in >= 2 of 3 seeds; their "
          f"stage A pairs: |difference| < {COIN_STAGEA} in >= 2 of 3 seeds; read only where the own h1's AUC >= "
          f"{AUC_LINE}): " + ("; ".join(
              f"{k}: own " + ", ".join(_f(d, 4) for d in x["own"]) + f" ({yn(x['own_holds'])}), stage A "
              + ", ".join(_f(d, 4) for d in x["stageA"]) + f" ({yn(x['stageA_holds'])})"
              + ("" if x["read"] else ", not read") for k, x in P["4_secondary"]["cells"].items()) or "no learned own cell")
          + f" — {met(P['4_secondary']['met'])}")
    print("\n**The readings:**")
    for k, x in c["readings"].items():
        print(f"- {k}: {x}")
    return c


# ---------------------------------------------------------------- the diagnostic on the saved weights

B_PRESET = dict(entry=0, target="B", settings="typed_stageA", rule_setting="typed_stageA", score_fit=0, readout=0,
                rule=0, out_name="own_diag_b_h1.json")     # the amendment: B at h1 as the head sees it, reported
MARGIN_CUT = 0.90                                            # the own walker's first-walk margin at A: low below, high at or above
RULE_CELLS = ("oracle_main_shared", "oracle_main_indep")
INSPECT_NAME = "own_inspect.json"
INSPECT_TARGETS = {"A": 0, "B": 1, "A1": 2}                  # columns of the tree's nodes (A, B, A1, A2, B1, B2)
INSPECT_STAGES = ("f1", "f2", "f", "S4")                     # S1 (each head's output and both together), S4 (o'' raw)
MASS_CLASSES = ("empty", "A", "B", "A1", "A2", "rest")
COND_NAMES = [f"({r}, {a}) {'matched' if r == a else 'mismatched'}" for r, a in hp.CONDS]


@dataclasses.dataclass
class InspectConfig:
    walker_seeds: str = "0,1"
    run_fmt: str = "checkpoints/extrap/blrO_s{s}_r{r}"
    replicates: int = hl.REPLICATES
    device: str = "cuda"
    eval_bs: int = 256

    def runs(self) -> list:
        return [self.run_fmt.format(s=int(s), r=r) for s in self.walker_seeds.split(",") if s.strip()
                for r in range(self.replicates)]


def class_masses(P: torch.Tensor, vis: torch.Tensor, coin: torch.Tensor) -> dict:
    """Each slot's mean mass per condition on empty, A, B, A1, A2 and the rest (B1 + B2), on the visited trees where
    the coin fires and where it doesn't; the trees in each group."""
    p = torch.cat([P[..., :hd.B1], P[..., hd.B1:].sum(-1, keepdim=True)], -1)           # [N, 4, 2, 6]
    groups = {"fires": vis & coin.bool(), "calm": vis & ~coin.bool()}
    out = {"n": {g: int(m.sum()) for g, m in groups.items()}}
    for s, slot in enumerate(("favorite", "disfavorite")):
        out[slot] = {g: [{nm: float(p[m][:, c, s, i].mean()) if bool(m.any()) else None
                          for i, nm in enumerate(MASS_CLASSES)} for c in range(4)] for g, m in groups.items()}
    return out


def a2_masses(P: torch.Tensor, vis: torch.Tensor, coin: torch.Tensor, high: torch.Tensor) -> dict:
    """Each slot's mean mass on A2 per condition on the visited trees, by the margin at A (low: below MARGIN_CUT, high:
    at or above) and by the margin within each coin group; the trees in each group."""
    c, h = coin.bool(), high.bool()
    groups = {"low": vis & ~h, "high": vis & h, "fires_low": vis & c & ~h, "fires_high": vis & c & h,
              "calm_low": vis & ~c & ~h, "calm_high": vis & ~c & h}
    out = {"n": {g: int(m.sum()) for g, m in groups.items()}}
    for s, slot in enumerate(("favorite", "disfavorite")):
        out[slot] = {g: [float(P[m][:, k, s, hd.A2].mean()) if bool(m.any()) else None for k in range(4)]
                     for g, m in groups.items()}
    return out


def b_rule_terms(masses: dict) -> dict:
    """The amendment's slot where B hurts, pooled over the two kinds, where the coin fires: the mean over the
    disfavorite on the mismatched conditions and the favorite on the matched ones of the mass on B and on A."""
    ent = [("favorite" if hp.CONDS[k][0] == hp.CONDS[k][1] else "disfavorite", k) for k in range(4)]
    get = lambda q: _mean([masses[slot]["fires"][k][q] for slot, k in ent])  # noqa: E731
    return {"B": get("B"), "A": get("A")}


def copy_report(m, feats: list, v: str, E: torch.Tensor) -> dict:
    """One merge copy: the attention per head (attention_split: null, h1, h2, h3, outcome; matched / mismatched) and
    the staged probes (A, B, A1 per kind) at S1 (f1, f2, f) and S4."""
    T = hm.stage_tensors(m, feats, v)
    return {"attention": hfv.attention_split(m, feats, v), "n_probe": len(T["nodes"]),
            "probes": {st: {t: hm.probe_kinds(T[st], T["nodes"], T["x"], E, c) for t, c in INSPECT_TARGETS.items()}
                       for st in INSPECT_STAGES}}


def inspect_run(run_dir: str, device: str = "cuda", eval_bs: int = 256) -> dict:
    """The diagnostic on one run's final weights (README, step 6): own_inspect.json in the run."""
    out_path = os.path.join(run_dir, INSPECT_NAME)
    if os.path.exists(out_path):
        print(f"{run_dir}: done ({out_path})", flush=True)
        with open(out_path) as f:
            return json.load(f)
    ckpt_path, rp = os.path.join(run_dir, "ckpt_latest.pt"), os.path.join(run_dir, "result.json")
    for p in (os.path.join(run_dir, "config.json"), rp, ckpt_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: missing (a completed hint_own run is needed)")
    with open(os.path.join(run_dir, "config.json")) as f:
        oc = OwnConfig(**json.load(f)["hint_own"])
    with open(rp) as f:
        res = json.load(f)
    t0 = time.time()
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    amp = dev.type == "cuda"
    model, t, data, n, wstep = load_walker(oc.walker, dev, oc.walker_step)
    c1 = hp.load_c1(oc.c1, model, oc.walker, dev, oc.c1_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E, W = hp.name_embeddings(model), model.config.width
    P, SETS = hs.load_pool(hs.StochConfig(walker=oc.walker, pool=oc.pool, seed=oc.seed, batch_size=oc.batch_size),
                           edges, nt)
    OWN, _ = load_own(oc.pool, int(P["meta"]["size"]))
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    if ck["step"] != res["end_step"]:
        raise ValueError(f"{run_dir}: the checkpoint is at step {ck['step']}, the result at {res['end_step']}")
    feats, ninv = set_features(model, c1, SETS["score"], OWN["score"], "score", edges, nt, n, isolate, amp, E,
                               res["cutoff"], eval_bs, dev)
    Ts = hs.set_tables(feats, ["t_H0", "t_H1"])
    coin = torch.cat([bt["coin"].cpu() for bt, _ in feats])
    # the own walker's first-walk margin at A on the score trees (recomputed; the decodes against the record's)
    wm, wn, wiso, wt, wdata, _ = hl.load_hint_walker(res["hint_walker"], dev)
    st = SETS["score"]
    trees = hd.episode_set(st["seed"], st["size"], wt["edges"], wdata.num_targets, "deterministic")
    dec, margin = margin_at_A(wm, trees, wn, wiso, amp, int(P["meta"]["config"]["walker_bs"]), dev)
    del wm
    keep = st["valid"]
    high = margin[keep] >= MARGIN_CUT
    out = {"run": res["run"], "seed": res["seed"], "replicate": res["replicate"], "device": gpu,
           "train_device": res["device"], "step": ck["step"], "pool": oc.pool, "n_invalid": ninv,
           "margin": {"cut": MARGIN_CUT, "dec_differ": int((dec != OWN["score"]["dec"].long()).any(1).sum()),
                      "dec_differ_valid": int((dec != OWN["score"]["dec"].long()).any(1)[keep].sum()),
                      "n_high": int(high.sum()), "n_low": int((~high).sum()),
                      "quartiles": [float(q) for q in torch.quantile(margin[keep].double(),
                                                                    torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))]},
           "cells": {}}
    for k in headsets():
        if k[2] != "main":
            continue
        nm = hs_name(k)
        h = (hp.HintHeads(W) if k[3] == "shared" else hm.TwinHintHeads(W)).to(dev)
        h.load_state_dict(ck["heads"][nm])
        fk = of(feats, k[0])
        Pk, ce, cc, vis = hs.head_outputs(h, fk, k[1], "main", E)
        s = hs.rule_scores(Pk, ce, cc, Ts, vis, ninv)
        e0 = res["eval"][nm]["H"]
        mine = {"learned_match": s["learned_match"], "retries_match": s["expected"]["match"],
                "retries_mismatch": s["expected"]["mismatch"], "overall": s["expected"]["overall"]}
        theirs = {"learned_match": e0["learned_match"], "retries_match": e0["expected"]["match"],
                  "retries_mismatch": e0["expected"]["mismatch"], "overall": e0["expected"]["overall"]}
        out["cells"][nm] = {
            "match": {**mine, "result": theirs,
                      "difference": {q: mine[q] - theirs[q] for q in ("retries_match", "retries_mismatch", "overall")}},
            "masses": class_masses(Pk, vis, coin),
            "a2": a2_masses(Pk, vis, coin, high),
            "copies": {c: copy_report(m, fk, k[1], E) for c, m in hm.copies(h).items()}}
        print(f"{res['run']} {nm}: retries {mine['retries_match']:.3f} / {mine['retries_mismatch']:.3f} "
              f"(result {theirs['retries_match']:.3f} / {theirs['retries_mismatch']:.3f})", flush=True)
    out["minutes"] = (time.time() - t0) / 60
    with open(out_path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
    return out


def inspect(dcfg: DiagConfig, icfg: InspectConfig) -> dict:
    """The job: the head-form probe for B at h1 per walker (own_diag_b_h1.json), then the diagnostic per run."""
    probe_b = diagnose(dataclasses.replace(dcfg, **B_PRESET))
    runs = [inspect_run(d, icfg.device, icfg.eval_bs) for d in icfg.runs()]
    tables = print_inspect(runs)
    return {"probe_b": probe_b, "runs": runs, "rule": tables["rule"]}


def _mean(xs: list):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _spread(xs: list) -> float:
    xs = [x for x in xs if x is not None]
    return max(xs) - min(xs) if xs else 0.0


def _vec(xs) -> str:
    return " / ".join(f"{x:.3f}" for x in xs)


def print_inspect(runs: list) -> dict:
    """The diagnostic's tables, the three replicates of each walker averaged (each table's largest range across them
    given below it); the heads ordered by role: the head with the most attention on h1 over all conditions first."""
    by = {}
    for r in runs:
        by.setdefault(r["seed"], []).append(r)
    cells = [hs_name(k) for k in headsets() if k[2] == "main"]
    pair = {nm: nm.replace("own_", "stageA_", 1) for nm in cells if nm.startswith("own_")}
    order = [x for nm in pair for x in (nm, pair[nm])]
    print("\n**Runs:** " + "; ".join(f"{r['run']} on {r['device']} (trained on {r['train_device']}), step {r['step']}, "
                                     f"{r['minutes']:.1f} min" for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"]))))
    # 1. the match and the retries
    print("\n**1. The match and the retries per kind at H** (per replicate r0 / r1 / r2; the largest difference from "
          "result.json beside):")
    print("| walker | head set | learned the match | retries matched | retries mismatched | max abs difference from result.json |")
    print("|---|---|---|---|---|---|")
    for w in sorted(by):
        rs = sorted(by[w], key=lambda r: r["replicate"])
        for nm in order:
            ms = [r["cells"][nm]["match"] for r in rs]
            dmax = max(abs(d) for m in ms for d in m["difference"].values())
            print(f"| long s{w} | {nm} | {' / '.join('yes' if m['learned_match'] else 'no' for m in ms)} | "
                  f"{_vec(m['retries_match'] for m in ms)} | {_vec(m['retries_mismatch'] for m in ms)} | {dmax:.2e} |")
    # 2. the class masses
    print("\n**2. The class masses** (each slot's mean mass per condition (r, a): empty / A / B / A1 / A2 / rest; "
          "where the coin fires under (empty, A1) at H, and where it doesn't; the mean of the three replicates):")
    for w in sorted(by):
        rs = by[w]
        n = rs[0]["cells"][order[0]]["masses"]["n"]
        print(f"\nlong s{w} (visited trees: coin fires {n['fires']}, not {n['calm']}):")
        print("| head set | slot | condition | coin fires: empty / A / B / A1 / A2 / rest | coin doesn't fire: empty / A / B / A1 / A2 / rest |")
        print("|---|---|---|---|---|---|")
        spread = 0.0
        for nm in order:
            for slot in ("favorite", "disfavorite"):
                for c in range(4):
                    row = {}
                    for g in ("fires", "calm"):
                        vals = [[r["cells"][nm]["masses"][slot][g][c][q] for r in rs] for q in MASS_CLASSES]
                        spread = max(spread, max(_spread(v) for v in vals))
                        row[g] = " / ".join(_f(_mean(v), 3) for v in vals)
                    print(f"| {nm} | {slot} | {COND_NAMES[c]} | {row['fires']} | {row['calm']} |")
        print(f"Largest range across the replicates: {spread:.3f}")
    # 3. the attention, and A at S1 in each head's own output
    print("\n**3. The attention per entry** (null / h1 / h2 / h3 / outcome, matched and mismatched conditions; per merge "
          "copy, the heads by role; the mean of the three replicates), **with A at S1 in the head's own output** (f1 for "
          "head 0, f2 for head 1: matched / mismatched):")
    print("| walker | head set | copy | head | which head, r0 / r1 / r2 | attention, matched | attention, mismatched | A at S1 (own output): matched / mismatched |")
    print("|---|---|---|---|---|---|---|---|")
    spread = 0.0
    for w in sorted(by):
        rs = sorted(by[w], key=lambda r: r["replicate"])
        for nm in order:
            for cp in rs[0]["cells"][nm]["copies"]:
                xs = [r["cells"][nm]["copies"][cp] for r in rs]
                for role in ("on h1", "other"):
                    idx = [x["attention"]["h1_head"] if role == "on h1" else 1 - x["attention"]["h1_head"] for x in xs]
                    att = {kd: [[x["attention"]["heads"][i][kd][e] for x, i in zip(xs, idx)] for e in range(5)]
                           for kd in ("match", "mismatch")}
                    pa = {kd: [x["probes"][f"f{i + 1}"]["A"][kd] for x, i in zip(xs, idx)] for kd in ("match", "mismatch")}
                    spread = max(spread, max(_spread(v) for kd in att for v in att[kd]))
                    print(f"| long s{w} | {nm} | {cp} | {role} | {' / '.join(str(i) for i in idx)} | "
                          f"{_vec(_mean(v) for v in att['match'])} | {_vec(_mean(v) for v in att['mismatch'])} | "
                          f"{_f(_mean(pa['match']), 3)} / {_f(_mean(pa['mismatch']), 3)} |")
    print(f"Largest range of an attention weight across the replicates: {spread:.3f}")
    # 4. the staged probes
    print("\n**4. The staged probes** (ridge to the stage A name embedding, the nearest of the tree's seven names, fit on "
          "even score trees and scored on odd; matched / mismatched; per merge copy; the mean of the three replicates). "
          "S1: the output of the head on h1, of the other head, and both together (f); S4: o'' raw.")
    for t in INSPECT_TARGETS:
        print(f"\n{t}:")
        print("| walker | head set | copy | S1, head on h1 | S1, other head | S1, both (f) | S4 |")
        print("|---|---|---|---|---|---|---|")
        spread = 0.0
        for w in sorted(by):
            rs = by[w]
            for nm in order:
                for cp in rs[0]["cells"][nm]["copies"]:
                    xs = [r["cells"][nm]["copies"][cp] for r in rs]
                    cols = []
                    for st in ("on h1", "other", "f", "S4"):
                        def key(x, st=st):
                            if st in ("f", "S4"):
                                return st
                            i = x["attention"]["h1_head"]
                            return f"f{(i if st == 'on h1' else 1 - i) + 1}"
                        v = {kd: [x["probes"][key(x)][t][kd] for x in xs] for kd in ("match", "mismatch")}
                        spread = max(spread, _spread(v["match"]), _spread(v["mismatch"]))
                        cols.append(f"{_f(_mean(v['match']), 3)} / {_f(_mean(v['mismatch']), 3)}")
                    print(f"| long s{w} | {nm} | {cp} | " + " | ".join(cols) + " |")
        print(f"Largest range across the replicates: {spread:.3f}")
    # the amendment: the mass on A2 by the margin at A, and the decision rule
    print(f"\n**5. The mass on A2** (each slot's mean mass on A2 per condition (r, a); by the own walker's first-walk margin "
          f"at A, below {MARGIN_CUT} / at least {MARGIN_CUT}; then within the coin's groups; the mean of the three "
          f"replicates):")
    for w in sorted(by):
        rs = by[w]
        m0 = [r["margin"] for r in sorted(rs, key=lambda r: r["replicate"])]
        n = rs[0]["cells"][order[0]]["a2"]["n"]
        print(f"\nlong s{w}: visited trees with the margin below / at least {MARGIN_CUT}: {n['low']} / {n['high']} (coin "
              f"fires {n['fires_low']} / {n['fires_high']}; doesn't {n['calm_low']} / {n['calm_high']}); the margin's "
              f"quartiles on the valid score trees " + ", ".join(f"{q:.3f}" for q in m0[0]["quartiles"])
              + "; trees whose recomputed first walk differs from the record's: "
              + " / ".join(str(m["dec_differ"]) for m in m0) + " (per replicate)")
        print("| head set | slot | condition | margin low / high | coin fires: low / high | coin doesn't fire: low / high |")
        print("|---|---|---|---|---|---|")
        spread = 0.0
        for nm in order:
            for slot in ("favorite", "disfavorite"):
                for c in range(4):
                    cols = []
                    for gs in (("low", "high"), ("fires_low", "fires_high"), ("calm_low", "calm_high")):
                        vals = [[r["cells"][nm]["a2"][slot][g][c] for r in rs] for g in gs]
                        spread = max(spread, max(_spread(v) for v in vals))
                        cols.append(" / ".join(_f(_mean(v), 3) for v in vals))
                    print(f"| {nm} | {slot} | {COND_NAMES[c]} | " + " | ".join(cols) + " |")
        print(f"Largest range across the replicates: {spread:.3f}")
    print("\n**The decision rule** (the amendment: the own oracle cells against their stage A pairs where the coin fires, "
          "in the slot where B hurts, the disfavorite on mismatched failures and the favorite on matched ones, pooled "
          "over the two kinds; the mean of the three replicates; holds where B gains at least half of what A loses):")
    print("| walker | merge | mass on B: own / stage A | B gains | mass on A: own / stage A | A loses | B gains >= A loses / 2 |")
    print("|---|---|---|---|---|---|---|")
    rule = {}
    for w in sorted(by):
        rs = by[w]
        for cell in RULE_CELLS:
            t = {rec: [b_rule_terms(r["cells"][f"{rec}_{cell}"]["masses"]) for r in rs] for rec in RECORDS}
            mb = {rec: _mean([x["B"] for x in t[rec]]) for rec in RECORDS}
            ma = {rec: _mean([x["A"] for x in t[rec]]) for rec in RECORDS}
            gain, loss = mb["own"] - mb["stageA"], ma["stageA"] - ma["own"]
            ok = bool(gain >= loss / 2 - EPS)
            rule[f"s{w} {cell}"] = {"B_own": mb["own"], "B_stageA": mb["stageA"], "A_own": ma["own"],
                                    "A_stageA": ma["stageA"], "gain": gain, "loss": loss, "holds": ok}
            print(f"| long s{w} | {cell.split('_')[-1]} | {mb['own']:.4f} / {mb['stageA']:.4f} | {gain:+.4f} | "
                  f"{ma['own']:.4f} / {ma['stageA']:.4f} | {loss:+.4f} | {'yes' if ok else 'no'} |")
    held = bool(rule) and all(x["holds"] for x in rule.values()) and len(by) == 2
    print(f"**The rule:** {'holds' if held else 'fails'} (" + "; ".join(
        f"{k} {'yes' if x['holds'] else 'no'}" for k, x in rule.items()) + ")"
          + ("" if len(by) == 2 else f" — {len(by)} walker(s) only, the rule needs both"))
    return {"walkers": sorted(by), "runs": len(runs), "rule": {"holds": held, "cells": rule}}


def inspect_report(dirs: list) -> dict:
    """The diagnostic's tables and the amendment's rule (own_inspect.json in each run), and the head-form probe for B
    at h1 (own_diag_b_h1.json in each run's pool)."""
    runs, pools = [], []
    for d in dirs:
        p = os.path.join(d, INSPECT_NAME)
        if not os.path.exists(p):
            print(f"{d}: no {INSPECT_NAME}")
            continue
        with open(p) as f:
            runs.append(json.load(f))
        if runs[-1]["pool"] not in pools:
            pools.append(runs[-1]["pool"])
    out = {"tables": print_inspect(runs) if runs else None}
    pools = [p for p in pools if os.path.exists(os.path.join(p, B_PRESET["out_name"]))]
    if pools:
        print("\n**The head-form probe for B at h1** (the amendment: the own and the stage A h1 as the head sees each, A's "
              "type added; against the stage A embeddings; pool fit; reported):")
        out["probe_b"] = diag_report(pools, B_PRESET["out_name"])
    return out


# ---------------------------------------------------------------- the command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--precheck", nargs="+", default=None)
    p.add_argument("--revised", nargs="+", default=None)
    p.add_argument("--diagnosed", nargs="+", default=None)
    p.add_argument("--diagnosed_h2", nargs="+", default=None)
    p.add_argument("--inspected", nargs="+", default=None)
    seen = set()
    for C in (OwnConfig, RecordConfig, DiagConfig, InspectConfig):
        for f in dataclasses.fields(C):
            if f.name in seen:
                continue
            seen.add(f.name)
            typ = {"int": int, "float": float}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            p.add_argument(f"--{f.name}", type=typ, default=None)
    return p.parse_args(argv)


def _cfg(C, a):
    return C(**{f.name: getattr(a, f.name) for f in dataclasses.fields(C) if getattr(a, f.name) is not None})


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    if a.precheck:
        records_report(a.precheck)
        return
    if a.revised:
        revised_report(a.revised)
        return
    if a.diagnosed:
        diag_report(a.diagnosed)
        return
    if a.diagnosed_h2:
        diag_report(a.diagnosed_h2, H2_PRESET["out_name"])
        return
    if a.inspected:
        inspect_report(a.inspected)
        return
    if a.mode == "inspect":
        inspect(_cfg(DiagConfig, a), _cfg(InspectConfig, a))
        return
    if a.mode == "diagnose":
        diagnose(_cfg(DiagConfig, a))
        return
    if a.mode == "diagnose_h2":
        diagnose(dataclasses.replace(_cfg(DiagConfig, a), **H2_PRESET))
        return
    if a.mode == "record":
        build_records(_cfg(RecordConfig, a))
        return
    if a.mode == "revise":
        revise(_cfg(RecordConfig, a))
        return
    train(_cfg(OwnConfig, a))


if __name__ == "__main__":
    main(sys.argv[1:])
