"""No-training diagnostic: do the lookup layer's heads act as slots for the candidates? (README.md,
"Heads as slots").

    python -m looped_lm.extrap.head_slots --runs RUN_DIR [RUN_DIR ...] --out PATH [--samples 4000]
        [--ckpt latest] [--bs 256] [--device cuda] [--report]
    python -m looped_lm.extrap.head_slots --verdict --halt4 PATH --halt8 PATH --slots8 PATH [--slots4 PATH]

On fork-tree S runs with eval_snap (soft handoff, frontier teacher, the snapped handoff at their own
tau), the held-out set at d = 4 (eval_set, the samples halt_diag reads), the first query, the hop
after the fork at x (iteration K = 3, reading F_2 from the blend of F_1 = {a_1, c_1}), on the
model's snapped forward:
- kept to the samples whose snapped support at k = 2 equals F_1 (so the vector handed to k = 3 is
  exactly the even mix of a_1 and c_1, the same input for every model);
- the candidates: the nodes of F_2 (width 1 ... 4), each read through its edge from its parent in
  F_1 (parent > candidate, three tokens; candidate_edges);
- in the lookup layer (core LOOKUP_LAYER), per head: each candidate's share of the head's attention
  on the candidates' edges (its three tokens' probabilities, over the sum on all candidates'
  edges); the head commits to the candidate with the largest share if that share is >= the
  threshold (COMMIT; also COMMIT_ALSO), else to none;
- per width of F_2 (2, 3, 4) and per side / width (halt_diag.cell_split's sides: which of x's
  children fork): the coverage (the number of distinct candidates the committed heads cover), the
  fraction with every candidate covered, the committed heads; per head the fraction committed, the
  role of its candidate (a_2, a_2's sibling, another: c_1's children), its attention mass on the
  candidates' edges; per pair of heads the fraction committing to the same candidate; at width 2
  the correlation across samples of each head's share difference (a_2's edge minus the other's,
  raw shares), as in offset_diag's lookup check; and the link to survival: a_2 kept at k = 3 (in
  the snapped support) when a committed head covers a_2 and when none does.

--verdict (README "Heads as slots", the prediction): from halt_diag's JSONs of the 4- and 8-head
runs (the primary cell: d = 4, k = 3, survival by the width of F_2) and this diagnostic's JSON of
the 8-head runs:
- the gap at width w: survival at width 2 minus at width w; the 4-head reference: pooled over its
  runs; the 8-head gaps per run;
- a width (3 or 4) whose 4-head pooled gap is below UNINFORMATIVE is uninformative: reported as
  such, no comparison there;
- the gaps halve if, in at least SEEDS_LINE of the 8-head runs, every informative width's gap is at
  most HALVED times the 4-head pooled gap; the full verdict needs both widths informative, else it
  is reported as partial (on the informative width) or none;
- the coverage tracks the width if the 8-head runs' mean coverage (at COMMIT, pooled) is >=
  w - TRACKS at widths 2, 3 and 4;
- the guard: the 8-head pooled width-2 survival more than GUARD below the 4-head one is flagged;
- the cases: both: heads as slots supported; the gaps halve without the coverage tracking: the
  width cost falls with more heads, not through slots; the coverage tracks without the gaps
  halving: the heads cover the candidates, the loss is downstream; neither: heads aren't the
  binding limit (32-dim heads may be too narrow; the follow-up is 8 x 64 at width 512).

Writes the JSON (rewritten after each run; "complete": false until the last) and prints the
tables; --report prints them again from the JSON.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from ..dataset_generation.vocab import TARGETS
from .data import attention_mask, eval_set, isolation
from .frozen import frozen_readout, node_ids, snap_support
from .grid import frozen_handoff, load_run
from .halt_diag import SIDES, primary_cell

D, K = 4, 3
LOOKUP_LAYER = 1                 # core 1: the lookup layer
COMMIT = 0.75                    # a head commits if one candidate holds >= this of its candidates' attention
COMMIT_ALSO = (0.6, 0.9)
THRESHOLDS = (0.6, 0.75, 0.9)
WIDTHS = (2, 3, 4)
ROLES = ("a2", "sibling", "other")
UNINFORMATIVE = 0.10             # a 4-head pooled gap below this: the comparison at that width is uninformative
HALVED = 0.5                     # an 8-head gap at most this times the 4-head pooled gap
SEEDS_LINE = 2                   # ... in at least this many 8-head runs
TRACKS = 0.5                     # coverage >= w - TRACKS at every width
GUARD = 0.03                     # 8-head width-2 survival more than this below the 4-head one: flagged
EPS = 1e-9                       # the lines hold at their values despite rounding (0.75 - 0.65 < 0.10 in floats)


def candidate_edges(tok: torch.Tensor, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
    """[B, F, 3]: the positions of the edge parent > candidate for each slot of f2 [B, F] (the parent
    in f1 [B, F1]; -1 slots: -1). The edges are 3 tokens each from position 1, before the target
    list; each candidate must have exactly one such edge."""
    t0 = (tok == TARGETS).int().argmax(1)                       # [B]
    E = (tok.shape[1] - 1) // 3
    src, dst = tok[:, 1:1 + 3 * E:3], tok[:, 3:3 + 3 * E:3]     # [B, E]
    slot = torch.arange(E, device=tok.device)[None]
    ok = (1 + 3 * slot + 2) < t0[:, None]
    from_f1 = ((src[:, :, None] == f1[:, None, :]) & (f1[:, None, :] >= 0)).any(-1) & ok   # [B, E]
    hit = (dst[:, None, :] == f2[:, :, None]) & from_f1[:, None, :] & (f2[:, :, None] >= 0)  # [B, F, E]
    n = hit.sum(-1)
    if bool(((n != 1) & (f2 >= 0)).any()):
        raise ValueError("a candidate without exactly one edge from F_1")
    start = 1 + 3 * hit.int().argmax(-1)
    sp = start[..., None] + torch.arange(3, device=tok.device)
    return torch.where((f2 >= 0)[..., None], sp, torch.full_like(sp, -1))


def candidate_shares(probs: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
    """[B, H, F]: each candidate's raw attention share (its edge's three tokens' probabilities summed;
    0 for -1 slots). probs [B, H, S'] (one query, over its keys)."""
    B, H = probs.shape[:2]
    F_ = spans.shape[1]
    idx = spans.clamp(min=0).reshape(B, 1, F_ * 3).expand(-1, H, -1)
    p = probs.float().gather(2, idx).view(B, H, F_, 3).sum(-1)
    return p * (spans[:, None, :, 0] >= 0).float()


def commitments(shares: torch.Tensor, thr: float) -> torch.Tensor:
    """[B, H]: the candidate slot each head commits to (the largest share of its candidates' attention,
    if that share is >= thr), -1 for none."""
    tot = shares.sum(-1, keepdim=True)
    rel = shares / tot.clamp(min=1e-30)
    top, arg = rel.max(-1)
    return torch.where((top >= thr) & (tot[..., 0] > 0), arg, torch.full_like(arg, -1))


def coverage(com: torch.Tensor, F_: int) -> torch.Tensor:
    """[B]: the number of distinct candidate slots among the heads' commitments com [B, H] (-1: none)."""
    hit = torch.zeros(com.shape[0], F_ + 1, dtype=torch.bool, device=com.device)
    hit.scatter_(1, (com + 1).clamp(min=0), True)
    return hit[:, 1:].sum(-1)


@torch.no_grad()
def slot_samples(model, batch: dict, tau: float, isolate, bs: int = 256) -> dict:
    """Per sample of a d = 4 fork-tree set (module docstring): width [N], side [N] (SIDES index),
    cond [N] (snapped support at k = 2 equals F_1), kept [N] (a_2 in the snapped support at k = 3),
    shares [N, H, F] (raw, the lookup layer at k = 3), role [N, F] (ROLES index; -1 empty slot)."""
    if len(model.core) <= LOOKUP_LAYER:
        raise ValueError(f"the lookup layer is core {LOOKUP_LAYER}; the model has {len(model.core)} core layers")
    was = model.training
    model.eval()
    device = next(model.parameters()).device
    ids = node_ids(model.config.vocab_size, device)
    col = torch.full((model.config.vocab_size,), -1, dtype=torch.long, device=device)
    col[ids] = torch.arange(len(ids), device=device)
    out = {k: [] for k in ("width", "side", "cond", "kept", "shares", "role")}
    for i in range(0, len(batch["tokens"]), bs):
        tok, pos, walk = (batch[x][i:i + bs].to(device) for x in ("tokens", "pos", "walk"))
        if not (batch["forks"][i:i + bs, 0, 0]).all():
            raise ValueError("head_slots needs a fork at x (fork trees, d >= 3)")
        front = batch["frontier"][i:i + bs, 0].to(device)       # [b, P, F]
        fk0 = batch["fork_kids"][i:i + bs, 0, 0].to(device)
        sib = batch["sibling"][i:i + bs, 0, K - 1].to(device)
        a1, a2 = walk[:, 0, 1], walk[:, 0, K - 1]
        f1, f2 = front[:, K - 2], front[:, K - 1]
        mixed = fk0[:, 0] >= 0
        side = torch.where(mixed & (fk0[:, 1] == a1), 1, torch.where(mixed, 2, torch.where(sib >= 0, 3, 0)))
        spans = candidate_edges(tok, f1, f2)
        role = torch.where(f2 == a2[:, None], 0, torch.where(f2 == sib[:, None], 1, 2))
        role = torch.where(f2 >= 0, role, torch.full_like(role, -1))
        st, probe = {}, {"k": K}

        def readout(kk, h):
            if kk in (K - 1, K):
                st[kk] = snap_support(model, h[:, :1], tau)[:, 0]   # [b, nodes]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            frozen_readout(model, tok, pos, K, readout, attention_mask(tok, isolate), "soft", None, snap=tau,
                           probe=probe)
        want = torch.zeros_like(st[K - 1])
        rows = torch.arange(len(tok), device=device)[:, None].expand_as(f1)
        want[rows[f1 >= 0], col[f1[f1 >= 0]]] = True
        cond = (st[K - 1] == want).all(-1)
        kept = st[K].gather(1, col[a2][:, None])[:, 0]
        probs = probe["attn"][LOOKUP_LAYER][:, :, 0]               # [b, H, S + Q], query 0
        for k, v in (("width", (f2 >= 0).sum(-1)), ("side", side), ("cond", cond), ("kept", kept),
                     ("shares", candidate_shares(probs, spans)), ("role", role)):
            out[k].append(v.cpu())
    model.train(was)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def _corr_matrix(x: np.ndarray) -> list:
    if len(x) < 3:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(x.T)
    return [[None if np.isnan(v) else float(v) for v in row] for row in np.atleast_2d(c)]


def summarize(s: dict, mask: np.ndarray, w: int) -> dict:
    """The summary of the samples in mask (cond applied by the caller), all of width w."""
    n = int(mask.sum())
    H = s["shares"].shape[1]
    out = {"n": n, "heads": H}
    if not n:
        return out
    sh = torch.from_numpy(s["shares"][mask])
    role = s["role"][mask]
    kept = s["kept"][mask].astype(bool)
    out["kept"] = float(kept.mean())
    out["mass"] = [float(v) for v in sh.sum(-1).mean(0)]
    out["by_thr"] = {}
    for thr in THRESHOLDS:
        com = commitments(sh, thr)
        cov = coverage(com, sh.shape[-1]).numpy()
        out["by_thr"][f"{thr:g}"] = {"coverage": float(cov.mean()), "all_covered": float((cov == w).mean()),
                                     "committed": float((com >= 0).sum(1).float().mean())}
    com = commitments(sh, COMMIT).numpy()
    rows = np.arange(n)
    crole = np.where(com >= 0, role[rows[:, None], com.clip(min=0)], -1)       # [n, H]
    out["per_head"] = [{"committed": float((com[:, h] >= 0).mean()),
                        "role": {r: float((crole[:, h] == j).mean()) for j, r in enumerate(ROLES)}}
                       for h in range(H)]
    out["same"] = [[float(((com[:, g] >= 0) & (com[:, g] == com[:, h])).mean()) for h in range(H)] for g in range(H)]
    a2_slot = np.argmax(role == 0, axis=1)
    has_a2 = (role == 0).any(1)
    covered = ((com == a2_slot[:, None]) & (com >= 0)).any(1) & has_a2
    out["link"] = {"covered_n": int(covered.sum()), "covered_kept": float(kept[covered].mean()) if covered.any() else None,
                   "uncovered_n": int((~covered).sum()),
                   "uncovered_kept": float(kept[~covered].mean()) if (~covered).any() else None}
    if w == 2:
        other = np.argmax((role >= 0) & (role != 0), axis=1)
        x = sh.numpy()
        delta = x[rows, :, a2_slot] - x[rows, :, other]                       # [n, H]
        out["delta_corr"] = _corr_matrix(delta)
    return out


def slots_run(run_dir: str, device, samples: int = 4000, ckpt: str = "latest", bs: int = 256) -> dict:
    model, train, data, ck = load_run(run_dir, ckpt, device)
    if frozen_handoff(train) != "soft" or train.get("walk_target") != "frontier" or not train.get("eval_snap") \
            or not train.get("fork_tree"):
        raise ValueError(f"{run_dir}: head_slots reads fork-tree S runs with eval_snap")
    s = slot_samples(model, eval_set(data, D, samples), train["eval_snap"], isolation(train), bs)
    print(f"{run_dir} ({ckpt}): done", flush=True)
    cond = s["cond"].astype(bool)
    out = {"run": run_dir, "step": ck.get("step"), "ckpt": ckpt, "tau": train["eval_snap"], "samples": samples,
           "heads": int(s["shares"].shape[1]), "cond": float(cond.mean()), "by_width": {}, "by_side": {}}
    for w in WIDTHS:
        out["by_width"][str(w)] = summarize(s, cond & (s["width"] == w), w)
        for sd, name in enumerate(SIDES):
            m = cond & (s["width"] == w) & (s["side"] == sd)
            if m.any():
                out["by_side"][f"{name}/{w}"] = summarize(s, m, w)
    return out


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def print_run(r: dict) -> None:
    name = os.path.basename(r["run"].rstrip("/"))
    print(f"\n## {name} (step {r['step']}, {r['heads']} heads; d = {D}, k = {K}, core {LOOKUP_LAYER}; "
          f"{r['samples']} samples, {r['cond']:.3f} with the support at k = 2 equal to F_1)\n")
    print(f"coverage: distinct candidates covered by committed heads (mean), all covered, committed heads, at "
          + " / ".join(f"{t:g}" for t in THRESHOLDS) + "; a_2 kept, and kept when a committed head (at "
          f"{COMMIT:g}) covers a_2 / when none does\n")
    print("| case | n | coverage | all covered | committed heads | a_2 kept | covered: kept (n) | not covered: kept (n) |")
    print("|---|---|---|---|---|---|---|---|")
    cases = [(f"width {w}", r["by_width"][str(w)]) for w in WIDTHS] + list(r["by_side"].items())
    for label, x in cases:
        if not x.get("n"):
            continue
        bt = x["by_thr"]
        lk = x["link"]
        print(f"| {label} | {x['n']} | " + " / ".join(_f(bt[f'{t:g}']['coverage'], 2) for t in THRESHOLDS) + " | "
              + " / ".join(_f(bt[f'{t:g}']['all_covered'], 2) for t in THRESHOLDS) + " | "
              + " / ".join(_f(bt[f'{t:g}']['committed'], 2) for t in THRESHOLDS)
              + f" | {_f(x['kept'])} | {_f(lk['covered_kept'])} ({lk['covered_n']}) | "
              f"{_f(lk['uncovered_kept'])} ({lk['uncovered_n']}) |")
    print(f"\nper head (at {COMMIT:g}): committed, the role of its candidate (a_2 / sibling / other), the attention "
          "mass on the candidates' edges\n")
    print("| width | head | committed | a_2 | sibling | other | mass |")
    print("|---|---|---|---|---|---|---|")
    for w in WIDTHS:
        x = r["by_width"][str(w)]
        if not x.get("n"):
            continue
        for h, ph in enumerate(x["per_head"]):
            print(f"| {w} | {h} | {_f(ph['committed'], 2)} | " + " | ".join(_f(ph['role'][k], 2) for k in ROLES)
                  + f" | {_f(x['mass'][h], 2)} |")
    for w in WIDTHS:
        x = r["by_width"][str(w)]
        if not x.get("n"):
            continue
        print(f"\nwidth {w}: per pair of heads, the fraction committing to the same candidate"
              + (" (upper) and the correlation of their share differences, a_2's edge minus the other's (lower)"
                 if w == 2 else "") + "\n")
        H = len(x["same"])
        print("| head | " + " | ".join(str(h) for h in range(H)) + " |")
        print("|---|" + "---|" * H)
        dc = x.get("delta_corr")
        for g in range(H):
            cells = []
            for h in range(H):
                if g == h:
                    cells.append("-")
                elif g < h or dc is None:
                    cells.append(_f(x["same"][g][h], 2))
                else:
                    cells.append(_f(dc[g][h], 2))
            print(f"| {g} | " + " | ".join(cells) + " |")


def pooled_cells(halt_runs: list) -> tuple:
    """({width: survival pooled over the runs}, [{width: survival} per run]) of the primary cell."""
    tot, per = {}, []
    for r in halt_runs:
        pc = primary_cell(r)
        per.append({int(w): (n / m if m else None) for w, (n, m, _) in pc.items()})
        for w, (n, m, _) in pc.items():
            a, b = tot.get(int(w), (0.0, 0.0))
            tot[int(w)] = (a + n, b + m)
    return {w: (a / b if b else None) for w, (a, b) in tot.items()}, per


def verdict(halt4: list, halt8: list, slots8: list) -> dict:
    """The prediction's reading (module docstring)."""
    p4, _ = pooled_cells(halt4)
    p8, per8 = pooled_cells(halt8)
    out = {"surv4": p4, "surv8": p8, "surv8_runs": per8, "widths": {}}
    informative = []
    gap = lambda c, w: None if c.get(2) is None or c.get(w) is None else c[2] - c[w]  # noqa: E731
    for w in (3, 4):
        g4 = gap(p4, w)
        gaps8 = [gap(s, w) for s in per8]
        x = {"gap4": g4, "gap8": gaps8, "gap8_pooled": gap(p8, w)}
        if g4 is None or any(g is None for g in gaps8):
            x["result"] = "missing (no hops at width 2 or at this width in a run)"
        elif g4 < UNINFORMATIVE - EPS:
            x["result"] = "uninformative"
        else:
            informative.append(w)
            x["halved"] = [g <= HALVED * g4 + EPS for g in gaps8]
            x["result"] = "halved" if sum(x["halved"]) >= SEEDS_LINE else "not halved"
        out["widths"][w] = x
    if informative:
        same = [all(out["widths"][w]["halved"][i] for w in informative) for i in range(len(per8))]
        out["halve"] = sum(same) >= SEEDS_LINE
        out["halve_runs"] = same
    else:
        out["halve"] = None
    out["scope"] = "full" if len(informative) == 2 else ("partial" if informative else "none")
    cov = {}
    for w in WIDTHS:
        n = sum(r["by_width"][str(w)].get("n", 0) for r in slots8)
        c = sum(r["by_width"][str(w)]["by_thr"][f"{COMMIT:g}"]["coverage"] * r["by_width"][str(w)]["n"]
                for r in slots8 if r["by_width"][str(w)].get("n"))
        cov[w] = c / n if n else None
    out["coverage8"] = cov
    out["tracks"] = all(cov[w] is not None and cov[w] >= w - TRACKS - EPS for w in WIDTHS)
    out["guard"] = p8.get(2) is not None and p4.get(2) is not None and p8[2] < p4[2] - GUARD - EPS
    if out["halve"] is None:
        out["case"] = "no verdict: neither width is informative (" + ", ".join(
            f"width {w} {x['result']}" for w, x in out["widths"].items()) + ")"
    elif out["halve"] and out["tracks"]:
        out["case"] = "heads as slots supported"
    elif out["halve"]:
        out["case"] = "the width cost falls with more heads, but not through slots (the coverage doesn't track)"
    elif out["tracks"]:
        out["case"] = "the heads cover the candidates; the loss happens downstream (the gaps don't halve)"
    else:
        out["case"] = ("heads aren't the binding limit (caveat: 32-dim heads may be too narrow; the follow-up is "
                       "8 x 64 at width 512)")
    if out["scope"] == "partial":
        out["case"] += f" (partial: only width {informative[0]} is informative)"
    return out


def print_verdict(v: dict) -> None:
    print("\n## heads as slots: the prediction (README \"Heads as slots\")\n")
    print("the primary cell (d = 4, k = 3): survival by the width of F_2, 4 heads pooled / 8 heads pooled "
          "[8 heads per run]\n")
    print("| width | 4 heads | 8 heads | 8 heads per run |")
    print("|---|---|---|---|")
    for w in sorted(set(v["surv4"]) | set(v["surv8"])):
        print(f"| {w} | {_f(v['surv4'].get(w))} | {_f(v['surv8'].get(w))} | "
              + " / ".join(_f(s.get(w)) for s in v["surv8_runs"]) + " |")
    print(f"\nthe gaps to width 2: the 4-head pooled gap (uninformative below {UNINFORMATIVE:g}), the 8-head gaps per "
          f"run (halved: <= {HALVED:g} x the 4-head gap, in >= {SEEDS_LINE} runs)\n")
    for w, x in sorted(v["widths"].items()):
        print(f"- width {w}: 4 heads {_f(x['gap4'])}; 8 heads " + " / ".join(_f(g) for g in x["gap8"])
              + f" (pooled {_f(x['gap8_pooled'])}) -> **{x['result']}**")
    print(f"- coverage, 8 heads at {COMMIT:g} (tracks: >= w - {TRACKS:g} at every width): "
          + ", ".join(f"width {w} {_f(c, 2)}" for w, c in v["coverage8"].items())
          + f" -> **{'tracks' if v['tracks'] else 'does not track'}**")
    if v["guard"]:
        print(f"- **the guard: the 8-head width-2 survival is more than {GUARD:g} below the 4-head one** "
              f"({v['surv8'][2]:.3f} against {v['surv4'][2]:.3f})")
    print(f"\n**{v['case']}**")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.head_slots", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--out", default=None)
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--ckpt", default="latest")
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", action="store_true", help="print the tables of an existing JSON (--out) only")
    p.add_argument("--verdict", action="store_true", help="the prediction, from the halt_diag and head_slots JSONs")
    p.add_argument("--halt4", help="halt_diag JSON of the 4-head runs")
    p.add_argument("--halt8", help="halt_diag JSON of the 8-head runs")
    p.add_argument("--slots4", help="this diagnostic's JSON of the 4-head runs (printed alongside)")
    p.add_argument("--slots8", help="this diagnostic's JSON of the 8-head runs")
    a = p.parse_args(argv)
    if a.verdict:
        if not (a.halt4 and a.halt8 and a.slots8):
            p.error("--verdict needs --halt4, --halt8 and --slots8")
        snap = lambda path: [r for r in json.load(open(path))["runs"] if r["kind"] == "snap"]  # noqa: E731
        for path in (a.slots4, a.slots8):
            for r in (json.load(open(path))["runs"] if path else []):
                print_run(r)
        print_verdict(verdict(snap(a.halt4), snap(a.halt8), json.load(open(a.slots8))["runs"]))
        return 0
    if not a.out:
        p.error("--out is required")
    if a.report:
        for r in json.load(open(a.out))["runs"]:
            print_run(r)
        return 0
    for rd in a.runs:
        if not os.path.exists(os.path.join(rd, f"ckpt_{a.ckpt}.pt")):
            p.error(f"{rd}: no ckpt_{a.ckpt}.pt")
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    res = {"complete": False, "runs": []}

    def save():
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, a.out)
    for rd in a.runs:
        res["runs"].append(slots_run(rd, device, a.samples, a.ckpt, a.bs))
        save()
        print_run(res["runs"][-1])
    res["complete"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
