"""No-training diagnostic: halting by fixed point, and whether the snapped support keeps the path node
(README.md, "Branching 2: plural states", "Halting by fixed point, and the path node kept").

    python -m looped_lm.extrap.halt_diag --h RUN_DIR [RUN_DIR ...] --snap RUN_DIR [RUN_DIR ...] --out PATH
        [--depth_max 0] [--n_max 0] [--samples 0] [--device cuda] [--ckpt latest] [--report]
    python -m looped_lm.extrap.halt_diag --split --snap RUN_DIR [...] --out PATH [--split_depths 4] [--ckpt latest]

Both kinds run on the grid's held-out sets (d = 1 ... depth_max, the first query, n = 1 ... n_max;
the grid's defaults: 3 D_train or the edge budget, 4x the largest training count), in one pass to
n_max per depth.

--h: the b = 1 H runs (frozen context, hard handoff), at inference on their own argmax over the node
tokens. --snap: the branching-2 S runs with eval_snap (soft handoff, frontier teacher), read with the
snapped handoff at their own tau (frozen.snap_support).

Decoded node at iteration k: the argmax of head(h_k) over the node tokens (the node H hands over).

Halting by fixed point:
- H: stop at the first k >= 2 whose decoded node equals iteration k - 1's; the answer is that node.
- snap: stop at the first k >= 2 whose snapped support is a single listed target, equal to iteration
  k - 1's support; the answer is that target.
- Not stopped by n_max: the answer is the decoded node at n_max (counted as "never").
Per depth: the accuracy, the fraction stopped and the mean stopping iteration over those; the errors
split into stopped on a wrong fixed point and never stopped (wrong at n_max). Next to it, the decoded
node's accuracy at the fixed count n_fixed (the largest training count) and at n = d + 1 (the oracle
count), and the grid's readout (argmax over the vocabulary) at n = d + 1.

The path node kept (snap only), per iteration k = 1 ... d + 1: the rate at which the path node
a_{k-1} (x at k = 1, t from k = d + 1) is in the snapped support, next to the rate at which the
support equals F_{k-1}. Both pooled over the iterations whose F_{k-1} has two nodes and those with
one. The product of the per-k kept rates over k = 1 ... d + 1, the rate at which it is kept at every
one of those k in the same sample, against the accuracy at n = d + 1.

Survival per hop type (snap only; README "More forks", step 0), per sample: P(kept at k | kept at
k - 1) over the hops k = 2 ... d + 1 of each type (hop_types): k2 (k = 2 with a fork at x), after
(k = p + 3 for each fork of the path at a_p), multi (F_{k-1} of two or more nodes), one; multi also
by the width of F_{k-1}; also per k, with the path node's mean probability (softmax over the node
tokens) over the hops counted. The width test (width_test): these pooled over the depths up to
D_train and beyond it, by type and width; and the primary cell, d = 4, the hop after the fork at x
(k = 3), by width. The tilt (fork trees; tilt_counts): at the hops reading a path
fork's leaf child and forking child, the weight and probability of each, by which one is the path
child. And fork_tree_prediction: the product of these rates over the hops of the
fork-tree shapes (dataset_generation/fork_tree.py), averaged exactly over them, per depth and run.

--split (README "More forks", the follow-up): only the hop after the fork at x (k = 3) of each --snap
fork-tree run, at --split_depths (default 4), split by which of x's children fork and by the width
of F_2 (cell_split): the path node kept, its sibling kept, their probabilities.

Writes the JSON (rewritten after each run; "complete": false until the last) and prints the tables;
--report prints them again from the JSON.
"""
import argparse
import json
import os
import sys

import torch

from .cot import listed_targets
from .data import attention_mask, eval_set, isolation, n_range
from .frozen import frozen_readout, node_ids, snap_support
from .grid import frozen_handoff, grid_defaults, load_run


@torch.no_grad()
def halt_set(model, batch: dict, d: int, n_max: int, n_fixed: int, device, amp: bool, num_targets: int,
             isolate, tau: float = None, bs: int = 256) -> dict:
    """One depth's set (module docstring). tau None: the hard handoff on its own argmax (H); else the
    soft handoff snapped at tau, with the path-node and support-match counts."""
    if not 1 <= d < n_max or not 1 <= n_fixed <= n_max:
        raise ValueError(f"d = {d}, n_fixed = {n_fixed}, n_max = {n_max}")
    was = model.training
    model.eval()
    ids = node_ids(model.config.vocab_size, device)
    col = torch.full((model.config.vocab_size,), -1, dtype=torch.long, device=device)
    col[ids] = torch.arange(len(ids), device=device)
    snap = tau is not None
    K = d + 1
    c = {x: 0 for x in ("acc", "stopped", "stop_sum", "wrong_fixed", "never", "never_right",
                        "acc_fixed", "acc_oracle", "grid_oracle", "kept_all")}
    kept, eq, n_open, kept_open, eq_open = (torch.zeros(K, dtype=torch.float64, device=device) for _ in range(5))
    W = 1 + (batch["frontier"].shape[-1] if snap else 1)
    # [type, k, width of F_{k-1}]: kept at k - 1 and k; kept at k - 1; returned; the path node's probability
    hop_num, hop_den, hop_ret, hop_p = (torch.zeros(len(HOP_TYPES), K + 1, W, dtype=torch.float64, device=device)
                                        for _ in range(4))
    tilt = torch.zeros(2, len(TILT), dtype=torch.float64, device=device)  # [the path child: leaf / forking, TILT]
    S = len(batch["tokens"])
    for i in range(0, S, bs):
        tok, pos, tgt, walk = (batch[x][i:i + bs].to(device) for x in ("tokens", "pos", "target", "walk"))
        b, t0, walk0 = len(tok), tgt[:, 0], walk[:, 0]
        front = batch["frontier"][i:i + bs, 0].to(device) if snap else None  # [b, P, F]
        forks = batch["forks"][i:i + bs, 0].to(device) if snap else None  # [b, P]
        fkids = batch["fork_kids"][i:i + bs, 0].to(device) if snap and "fork_kids" in batch else None  # [b, P, 2]
        targets = listed_targets(tok, num_targets)
        st = {"prev": None, "stop": torch.zeros(b, dtype=torch.long, device=device),
              "ans": torch.full((b,), -1, dtype=torch.long, device=device),
              "kept_all": torch.ones(b, dtype=torch.bool, device=device), "kept_prev": None}

        def readout(k, h):
            logits = model.head(h[:, 0]).float()  # [b, V]
            node = ids[logits[:, ids].argmax(-1)]  # [b]
            if k == K:
                c["acc_oracle"] += int((node == t0).sum())
                c["grid_oracle"] += int((logits.argmax(-1) == t0).sum())
            if k == n_fixed:
                c["acc_fixed"] += int((node == t0).sum())
            free = st["stop"] == 0
            if snap:
                sup = snap_support(model, h[:, :1], tau)[:, 0]  # [b, nodes]
                single = sup.sum(-1) == 1
                one = ids[sup.int().argmax(-1)]  # the node of a single-node support
                cur = torch.where(single & (one[:, None] == targets).any(-1), one, torch.full_like(one, -1))
                if k <= K:
                    a = walk0[:, min(k - 1, walk0.shape[1] - 1)]
                    has = sup.gather(1, col[a][:, None])[:, 0]
                    fk = front[:, min(k - 1, front.shape[1] - 1)]  # [b, F]
                    truth = torch.zeros(b, len(ids) + 1, dtype=torch.bool, device=device)
                    truth.scatter_(1, torch.where(fk >= 0, col[fk.clamp(min=0)], torch.full_like(fk, len(ids))), True)
                    same = (sup == truth[:, :len(ids)]).all(-1)
                    opn = (fk[:, 1:] >= 0).any(-1) if fk.shape[-1] > 1 else torch.zeros_like(same)
                    kept[k - 1] += has.sum()
                    eq[k - 1] += same.sum()
                    n_open[k - 1] += opn.sum()
                    kept_open[k - 1] += (has & opn).sum()
                    eq_open[k - 1] += (same & opn).sum()
                    st["kept_all"] &= has
                    if k >= 2:
                        width = (fk >= 0).sum(-1)
                        typ = hop_types(k, width, forks)
                        prev = st["kept_prev"]
                        kk = torch.full_like(typ, k)
                        pa = torch.softmax(logits[:, ids], -1).gather(1, col[a][:, None])[:, 0].double()
                        hop_den.index_put_((typ, kk, width), prev.double(), accumulate=True)
                        hop_num.index_put_((typ, kk, width), (prev & has).double(), accumulate=True)
                        hop_ret.index_put_((typ, kk, width), (~prev & has).double(), accumulate=True)
                        hop_p.index_put_((typ, kk, width), prev.double() * pa, accumulate=True)
                    st["kept_prev"] = has
                    if fkids is not None and 2 <= k <= fkids.shape[1] + 1:
                        tilt.add_(tilt_counts(logits[:, ids], sup, col, fkids[:, k - 2], a))
            else:
                cur = node
            if st["prev"] is not None:
                hit = free & (cur >= 0) & (cur == st["prev"])
                st["stop"][hit] = k
                st["ans"][hit] = cur[hit]
            st["prev"] = cur
            if k == n_max:
                rest = st["stop"] == 0
                st["ans"][rest] = node[rest]
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            frozen_readout(model, tok, pos, n_max, readout, attention_mask(tok, isolate),
                           "soft" if snap else "hard", None, snap=tau)
        right, stopped = st["ans"] == t0, st["stop"] > 0
        c["acc"] += int(right.sum())
        c["stopped"] += int(stopped.sum())
        c["stop_sum"] += int(st["stop"][stopped].sum())
        c["wrong_fixed"] += int((stopped & ~right).sum())
        c["never"] += int((~stopped).sum())
        c["never_right"] += int((~stopped & right).sum())
        c["kept_all"] += int(st["kept_all"].sum())
    model.train(was)
    out = {"samples": S, "n_fixed": n_fixed, "acc": c["acc"] / S, "stopped": c["stopped"] / S,
           "mean_stop": c["stop_sum"] / c["stopped"] if c["stopped"] else None,
           "wrong_fixed_point": c["wrong_fixed"] / S, "never": c["never"] / S,
           "never_wrong": (c["never"] - c["never_right"]) / S, "never_right": c["never_right"] / S,
           "acc_fixed": c["acc_fixed"] / S, "acc_oracle": c["acc_oracle"] / S, "grid_oracle": c["grid_oracle"] / S}
    if snap:
        n_cl = S - n_open
        prod = float(torch.prod(kept / S))
        out.update(path_kept=(kept / S).tolist(), support_eq=(eq / S).tolist(), open=n_open.long().tolist(),
                   path_kept_open=float(kept_open.sum() / n_open.sum()) if n_open.sum() else None,
                   path_kept_closed=float((kept - kept_open).sum() / n_cl.sum()),
                   support_eq_open=float(eq_open.sum() / n_open.sum()) if n_open.sum() else None,
                   support_eq_closed=float((eq - eq_open).sum() / n_cl.sum()),
                   path_kept_product=prod, path_kept_all=c["kept_all"] / S,
                   hops={t: {"kept": hop_num[j].sum(0).tolist(), "of": hop_den[j].sum(0).tolist(),
                             "returned": hop_ret[j].sum(0).tolist(), "p_path": hop_p[j].sum(0).tolist(),
                             "kept_k": hop_num[j].tolist(), "of_k": hop_den[j].tolist(), "p_path_k": hop_p[j].tolist()}
                         for j, t in enumerate(HOP_TYPES)},
                   tilt={side: dict(zip(TILT, tilt[j].tolist())) for j, side in enumerate(("path_leaf", "path_fork"))})
    return out


SIDES = ("neither", "path", "dead", "both")
SPLIT = ("n", "of", "kept", "sib_kept", "both_kept", "sib_only", "p_path", "p_sib", "p_rest", "sib_wins")


@torch.no_grad()
def cell_split(model, batch: dict, tau: float, isolate, k: int = 3, bs: int = 256) -> dict:
    """The hop after the fork at x (iteration k = 3, reading F_2 from the snapped blend of F_1), split by
    which of x's two children fork (SIDES: neither, the path's child a_1, the dead child, both) and by
    the width of F_2. Per case, {side/width: SPLIT}: n samples; of: kept at k - 1; over those: kept
    (the path node a_2 in the snapped support at k), sib_kept (a_2's sibling, the other child of a_1,
    in it), both_kept, sib_only (the sibling kept, a_2 dropped); the sums of a_2's probability
    (softmax over the node tokens), the sibling's and the rest of F_2's; sib_wins (the sibling's
    probability above a_2's). Fork trees, d >= 3 (a fork at x)."""
    was = model.training
    model.eval()
    device = next(model.parameters()).device
    ids = node_ids(model.config.vocab_size, device)
    col = torch.full((model.config.vocab_size,), -1, dtype=torch.long, device=device)
    col[ids] = torch.arange(len(ids), device=device)
    out = {}
    for i in range(0, len(batch["tokens"]), bs):
        tok, pos, walk = (batch[x][i:i + bs].to(device) for x in ("tokens", "pos", "walk"))
        front = batch["frontier"][i:i + bs, 0].to(device)  # [b, P, F]
        fk0 = batch["fork_kids"][i:i + bs, 0, 0].to(device)  # [b, 2] at x
        sib = batch["sibling"][i:i + bs, 0, k - 1].to(device)  # a_{k-1}'s sibling
        a1, a = walk[:, 0, 1], walk[:, 0, k - 1]
        if not (batch["forks"][i:i + bs, 0, 0]).all():
            raise ValueError("cell_split needs a fork at x (fork trees, d >= 3)")
        mixed = fk0[:, 0] >= 0
        side = torch.where(mixed & (fk0[:, 1] == a1), 1, torch.where(mixed, 2, torch.where(sib >= 0, 3, 0)))
        f = front[:, k - 1]
        width = (f >= 0).sum(-1)
        st = {}

        def readout(kk, h):
            if kk == k - 1:
                st["prev"] = snap_support(model, h[:, :1], tau)[:, 0].gather(1, col[a1][:, None])[:, 0]
            if kk != k:
                return
            sup = snap_support(model, h[:, :1], tau)[:, 0]
            p = torch.softmax(model.head(h[:, 0])[:, ids].float(), -1)
            has = sup.gather(1, col[a][:, None])[:, 0]
            cs = col[sib.clamp(min=0)].clamp(min=0)
            sk = sup.gather(1, cs[:, None])[:, 0] & (sib >= 0)
            pa = p.gather(1, col[a][:, None])[:, 0]
            ps = torch.where(sib >= 0, p.gather(1, cs[:, None])[:, 0], torch.zeros_like(pa))
            pf = torch.where(f >= 0, p.gather(1, col[f.clamp(min=0)].clamp(min=0)), torch.zeros_like(f, dtype=p.dtype))
            prev = st["prev"]
            rows = torch.stack([torch.ones_like(pa), prev.float(), (prev & has).float(), (prev & sk).float(),
                                (prev & has & sk).float(), (prev & sk & ~has).float(), prev * pa, prev * ps,
                                prev * (pf.sum(-1) - pa - ps), (prev & (ps > pa)).float()], -1).double()
            for sd in range(len(SIDES)):
                for w in width.unique().tolist():
                    m = (side == sd) & (width == w)
                    if m.any():
                        key = f"{SIDES[sd]}/{w}"
                        acc = out.setdefault(key, [0.0] * len(SPLIT))
                        out[key] = [x + y for x, y in zip(acc, rows[m].sum(0).tolist())]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            frozen_readout(model, tok, pos, k, readout, attention_mask(tok, isolate), "soft", None, snap=tau)
    model.train(was)
    return {key: dict(zip(SPLIT, v)) for key, v in sorted(out.items())}


def split_run(run_dir: str, device, depths=(4,), samples: int = 0, ckpt: str = "latest") -> dict:
    model, train, data, ck = load_run(run_dir, ckpt, device)
    if frozen_handoff(train) != "soft" or not train.get("eval_snap") or not train.get("fork_tree"):
        raise ValueError(f"{run_dir}: --split reads fork-tree S runs with eval_snap")
    samples = samples or train.get("grid_samples", 1000)
    out = {"run": run_dir, "kind": "split", "step": ck.get("step"), "tau": train["eval_snap"], "samples": samples,
           "per_depth": {}}
    for d in depths:
        out["per_depth"][str(d)] = cell_split(model, eval_set(data, d, samples), train["eval_snap"], isolation(train))
    return out


def print_split(r: dict) -> None:
    print(f"\n## {r['run']} (the hop after the fork at x, k = 3, by side and the width of F_2; step {r['step']}, "
          f"{r['samples']} samples per depth, tau = {r['tau']:g})\n")
    print("over the samples whose a_1 was kept at k = 2 (of): a_2 kept, its sibling (the other child of a_1) kept, "
          "both, the sibling kept with a_2 dropped; mean probability of a_2, the sibling and the rest of F_2; "
          "the sibling's probability above a_2's\n")
    print("| d | side / width | n | of | a_2 kept | sibling kept | both | sibling only | p(a_2) | p(sibling) "
          "| p(rest) | sibling above a_2 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d, cases in r["per_depth"].items():
        for key, v in cases.items():
            m = v["of"]
            if not m:
                continue
            f = lambda x: f"{v[x] / m:.3f}"  # noqa: E731
            sib = key.split("/")[0] in ("path", "both")
            cells = [str(int(v["n"])), str(int(m)), f("kept")] + ([f("sib_kept"), f("both_kept"), f("sib_only")]
                                                                if sib else ["-", "-", "-"])
            cells += [f("p_path"), f("p_sib") if sib else "-", f("p_rest"), f("sib_wins") if sib else "-"]
            print(f"| {d} | {key} | " + " | ".join(cells) + " |")


HOP_TYPES = ("k2", "after", "multi", "one")
TILT = ("n", "w_leaf", "w_fork", "p_leaf", "p_fork", "share_leaf")


def tilt_counts(node_logits: torch.Tensor, sup: torch.Tensor, col: torch.Tensor, fc: torch.Tensor,
                path_node: torch.Tensor) -> torch.Tensor:
    """[2, TILT] sums over the samples whose F_{k-1} holds a path fork's leaf child and forking child
    (fc [b, 2], data.fork_children at a_{k-2}; -1 elsewhere), split by which one is the path node
    a_{k-1}: n; the weight of each in the handed-over mix (the even mix of the snapped support sup);
    its probability under softmax(head) over the node tokens; and the leaf child's share of the two,
    p_leaf / (p_leaf + p_fork)."""
    ok = fc[:, 0] >= 0
    j = col[fc.clamp(min=0)].clamp(min=0)  # [b, 2] node columns (any column where not ok)
    p = torch.softmax(node_logits.float(), -1).gather(1, j)  # [b, 2]
    w = (sup.double() / sup.sum(-1, keepdim=True)).gather(1, j)
    den = p.sum(-1)
    share = torch.where(den > 0, p[:, 0] / den.clamp(min=1e-30), torch.full_like(den, 0.5))
    stats = torch.stack([torch.ones_like(den), w[:, 0].float(), w[:, 1].float(), p[:, 0], p[:, 1], share], -1)
    side = (path_node == fc[:, 1]).long()
    out = torch.zeros(2, len(TILT), dtype=torch.float64, device=fc.device)
    return out.index_add_(0, side[ok], stats[ok].double())


def hop_types(k: int, width: torch.Tensor, forks: torch.Tensor) -> torch.Tensor:
    """[b] index into HOP_TYPES of hop k (iteration k, reading F_{k-1} of `width` nodes): k2 (k = 2 with
    a fork at x: x's two successors); after (k = p + 3 for a fork of the path at a_p: the first lookup
    from a blend holding the dead end's first node); multi (F_{k-1} of two or more nodes); one."""
    typ = torch.where(width >= 2, HOP_TYPES.index("multi"), HOP_TYPES.index("one"))
    if k >= 3 and k - 3 < forks.shape[1]:
        typ = torch.where(forks[:, k - 3], HOP_TYPES.index("after"), typ)
    if k == 2:
        typ = torch.where(forks[:, 0], HOP_TYPES.index("k2"), typ)
    return typ


def survival(x: dict) -> dict:
    """From a depth's "hops": per hop type, P(kept at k | kept at k - 1) pooled over its hops, and
    by the width of F_{k-1}; None where no hop."""
    out = {}
    for t, h in x["hops"].items():
        n, m = sum(h["kept"]), sum(h["of"])
        out[t] = {"rate": n / m if m else None, "of": m,
                  "by_width": {w: (a / b if b else None) for w, (a, b) in enumerate(zip(h["kept"], h["of"])) if b}}
    return out


def fork_tree_prediction(rates: dict, d: int):
    """The accuracy at n = d + 1 predicted for fork trees at depth d: the product over the hops
    k = 2 ... d + 1 of the survival rate of each hop's type (rates: type -> rate), averaged exactly
    over the fork-tree outcomes (fork_tree.outcomes). None if a type it needs has no rate."""
    from ..dataset_generation import fork_tree
    total = 0.0
    for p, t in fork_tree.outcomes(d):
        route = [0] + t.chains()[t.leaves.index(t.target_leaf)]
        nodes = set(t.forks())
        on_path = {pos for pos, u in enumerate(route[:-1]) if u in nodes}
        widths = fork_tree.frontier_widths(t, d)
        prod = 1.0
        for k in range(2, d + 2):
            if k == 2 and 0 in on_path:
                typ = "k2"
            elif k - 3 in on_path:
                typ = "after"
            else:
                typ = "multi" if widths[k - 1] >= 2 else "one"
            if rates.get(typ) is None:
                return None
            prod *= rates[typ]
        total += float(p) * prod
    return total


def diagnose(run_dir: str, kind: str, device, depth_max: int = 0, n_max: int = 0, samples: int = 0,
             ckpt: str = "latest") -> dict:
    model, train, data, ck = load_run(run_dir, ckpt, device)
    h = frozen_handoff(train)
    if kind == "h" and (h != "hard" or train.get("branching", 1) != 1):
        raise ValueError(f"{run_dir}: --h reads the b = 1 H runs (frozen context, hard handoff)")
    if kind == "snap" and (h != "soft" or train.get("walk_target") != "frontier" or not train.get("eval_snap")):
        raise ValueError(f"{run_dir}: --snap reads S runs with eval_snap (soft handoff, frontier teacher)")
    d_max, n_def, d_train = grid_defaults(train, data)
    depth_max, n_max = depth_max or d_max, n_max or n_def
    samples = samples or train.get("grid_samples", 1000)
    n_fixed = n_range(d_train, train["n_ratio"], train.get("n_offset", 0))[1]
    tau = train["eval_snap"] if kind == "snap" else None
    amp, iso = torch.device(device).type == "cuda", isolation(train)
    out = {"run": run_dir, "kind": kind, "step": ck.get("step"), "tau": tau, "n_max": n_max, "n_fixed": n_fixed,
           "d_train": d_train, "samples": samples, "per_depth": {}}
    for d in range(1, depth_max + 1):
        r = halt_set(model, eval_set(data, d, samples), d, n_max, n_fixed, device, amp, data.num_targets, iso, tau)
        out["per_depth"][str(d)] = r
        print(f"{run_dir} d = {d}: halting {r['acc']:.3f}, oracle {r['acc_oracle']:.3f}, "
              f"fixed n = {n_fixed} {r['acc_fixed']:.3f}", flush=True)
    return out


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def print_run(r: dict) -> None:
    what = "H, b = 1, its own argmax" if r["kind"] == "h" else f"S, b = 2, snapped handoff (tau = {r['tau']:g})"
    print(f"\n## {r['run']} ({what}; step {r['step']}, {r['samples']} samples per depth, n to {r['n_max']})\n")
    print(f"halting by fixed point (the errors: stopped on a wrong fixed point, never stopped and wrong at "
          f"n = {r['n_max']}; fixed: the decoded node at n = {r['n_fixed']}, the largest training count)\n")
    print("| d | halting: acc | stopped | mean stop k | wrong fixed point | never, wrong | never, right "
          f"| fixed n = {r['n_fixed']} | oracle n = d + 1 | grid's readout, n = d + 1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for d, x in r["per_depth"].items():
        print(f"| {d} | " + " | ".join([_f(x["acc"]), _f(x["stopped"]), _f(x["mean_stop"], 2),
                                         _f(x["wrong_fixed_point"]), _f(x["never_wrong"]), _f(x["never_right"]),
                                         _f(x["acc_fixed"]), _f(x["acc_oracle"]), _f(x["grid_oracle"])]) + " |")
    if r["kind"] != "snap":
        return
    K = max(len(x["path_kept"]) for x in r["per_depth"].values())
    print("\nthe path node a_(k-1) in the snapped support (kept), and the support equal to F_(k-1) (eq), "
          "per k = 1 ... d + 1; pooled over the k whose F_(k-1) has two nodes and those with one\n")
    print("| d | " + " | ".join(f"k = {k}: kept / eq" for k in range(1, K + 1))
          + " | two nodes: kept / eq | one node: kept / eq |")
    print("|---|" + "---|" * K + "---|---|")
    for d, x in r["per_depth"].items():
        cells = [f"{a:.3f} / {e:.3f}" for a, e in zip(x["path_kept"], x["support_eq"])] + [""] * (K - len(x["path_kept"]))
        cells += [f"{_f(x['path_kept_open'])} / {_f(x['support_eq_open'])}",
                  f"{_f(x['path_kept_closed'])} / {_f(x['support_eq_closed'])}"]
        print(f"| {d} | " + " | ".join(cells) + " |")
    print("\n| d | product of kept, k = 1 ... d + 1 | kept at every k (same sample) | acc at n = d + 1 (decoded node) |")
    print("|---|---|---|---|")
    for d, x in r["per_depth"].items():
        print(f"| {d} | {_f(x['path_kept_product'])} | {_f(x['path_kept_all'])} | {_f(x['acc_oracle'])} |")
    if not all("hops" in x for x in r["per_depth"].values()):
        return
    print("\nsurvival per hop type, P(kept at k | kept at k - 1) over the samples (hops counted: the samples "
          "kept at k - 1); multi by the width of F_(k-1); returned: not kept at k - 1, kept at k (fraction of "
          "all hops)\n")
    print("| d | k2 | after | multi | one | multi, 2 nodes | multi, 3 | multi, 4 | returned |")
    print("|---|---|---|---|---|---|---|---|---|")
    for d, x in r["per_depth"].items():
        sv = survival(x)
        cell = lambda t: "-" if sv[t]["rate"] is None else f"{sv[t]['rate']:.3f} ({int(sv[t]['of'])})"  # noqa: E731
        bw = sv["multi"]["by_width"]
        ret = sum(sum(h["returned"]) for h in x["hops"].values()) / (int(d) * x["samples"])
        print(f"| {d} | " + " | ".join([cell("k2"), cell("after"), cell("multi"), cell("one")]
                                        + [_f(bw.get(w)) for w in (2, 3, 4)] + [f"{ret:.4f}"]) + " |")
    print_width_test(r)
    print_tilt(r)


def width_test(r: dict, lo: int, hi: int) -> dict:
    """Survival per hop pooled over the depths lo ... hi of a run: {type or "all": {width: (kept, of)}},
    widths 2 and up."""
    out = {t: {} for t in HOP_TYPES + ("all",)}
    for d, x in r["per_depth"].items():
        if not lo <= int(d) <= hi:
            continue
        for t, h in x["hops"].items():
            for w, (a, b) in enumerate(zip(h["kept"], h["of"])):
                if w >= 2 and b:
                    for key in (t, "all"):
                        n, m = out[key].get(w, (0.0, 0.0))
                        out[key][w] = (n + a, m + b)
    return out


def primary_cell(r: dict, d: int = 4, k: int = 3) -> dict:
    """The after hops at iteration k of depth d, by the width of F_{k-1}: {width: (kept, of, sum of the
    path node's probability)}; {} if the depth or the counts per k are missing."""
    x = r["per_depth"].get(str(d))
    if x is None or "of_k" not in x["hops"]["after"]:
        return {}
    h = x["hops"]["after"]
    return {w: (h["kept_k"][k][w], m, h["p_path_k"][k][w]) for w, m in enumerate(h["of_k"][k]) if m}


def print_width_test(r: dict) -> None:
    D = r.get("d_train") or 0
    depths = [int(d) for d in r["per_depth"]]
    print("\nthe width test (README \"More forks\"): survival per hop by the width of F_(k-1), pooled over "
          "depths, rate (hops)\n")
    print("| depths | type | width 2 | width 3 | width 4 |")
    print("|---|---|---|---|---|")
    for lo, hi in ((1, D), (D + 1, max(depths))):
        if lo > hi:
            continue
        wt = width_test(r, lo, hi)
        for t in ("after", "multi", "k2", "all"):
            if not wt[t]:
                continue
            cells = [f"{a / b:.3f} ({int(b)})" if b else "-" for a, b in (wt[t].get(w, (0, 0)) for w in (2, 3, 4))]
            print(f"| {lo}-{hi} | {t} | " + " | ".join(cells) + " |")
    pc = primary_cell(r)
    if pc:
        print("\nthe primary cell: d = 4, the hop after the fork at x (k = 3, from the blend {a_1, c_1}), by the "
              "width of F_2: survival (hops), the path node's mean probability\n")
        print("| width | survival (hops) | path node's probability |")
        print("|---|---|---|")
        for w, (n, m, pp) in sorted(pc.items()):
            print(f"| {w} | {n / m:.3f} ({int(m)}) | {pp / m:.3f} |")


def print_tilt(r: dict) -> None:
    rows = [(d, x["tilt"]) for d, x in r["per_depth"].items() if "tilt" in x
            and sum(v["n"] for v in x["tilt"].values())]
    if not rows:
        return
    print("\nthe tilt at a path fork with one leaf child and one forking child, at the hop reading both: "
          "the mean weight of each in the handed-over (snapped) mix, the mean probability of each "
          "(softmax over the node tokens), the leaf child's mean share of the two; by which child is the "
          "path's\n")
    print("| d | path child | n | mix: leaf / forking | prob: leaf / forking | leaf's share |")
    print("|---|---|---|---|---|---|")
    pooled = {}
    for d, tl in rows:
        for side, v in list(tl.items()) + [("both", {k: sum(x[k] for x in tl.values()) for k in TILT})]:
            if side != "both":
                acc = pooled.setdefault(side, dict.fromkeys(TILT, 0.0))
                for k in TILT:
                    acc[k] += v[k] if int(d) <= (r.get("d_train") or 0) else 0.0
            if v["n"]:
                n = v["n"]
                print(f"| {d} | {side} | {int(n)} | {v['w_leaf'] / n:.3f} / {v['w_fork'] / n:.3f} | "
                      f"{v['p_leaf'] / n:.3f} / {v['p_fork'] / n:.3f} | {v['share_leaf'] / n:.3f} |")
    both = {k: sum(x[k] for x in pooled.values()) for k in TILT}
    for side, v in list(pooled.items()) + [("both", both)]:
        if v["n"]:
            n = v["n"]
            print(f"| 1-{r.get('d_train')} | {side} | {int(n)} | {v['w_leaf'] / n:.3f} / {v['w_fork'] / n:.3f} | "
                  f"{v['p_leaf'] / n:.3f} / {v['p_fork'] / n:.3f} | {v['share_leaf'] / n:.3f} |")


def print_prediction(runs: list) -> None:
    """fork_tree_prediction per depth and run, from each run's survival per hop type at that depth."""
    snaps = [r for r in runs if r["kind"] == "snap" and all("hops" in x for x in r["per_depth"].values())]
    if not snaps:
        return
    print("\nprediction for fork trees: accuracy at n = d + 1 = the product of the survival per hop type "
          "(this run's, at the same depth), averaged exactly over the fork-tree shapes\n")
    print("| d | " + " | ".join(r["run"] for r in snaps) + " |")
    print("|---|" + "---|" * len(snaps))
    for d in snaps[0]["per_depth"]:
        cells = []
        for r in snaps:
            sv = survival(r["per_depth"][d])
            cells.append(_f(fork_tree_prediction({t: v["rate"] for t, v in sv.items()}, int(d))))
        print(f"| {d} | " + " | ".join(cells) + " |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.halt_diag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h", nargs="*", default=[], help="b = 1 H runs (frozen context, hard handoff)")
    p.add_argument("--snap", nargs="*", default=[], help="branching-2 S runs with eval_snap")
    p.add_argument("--out", required=True)
    p.add_argument("--depth_max", type=int, default=0)
    p.add_argument("--n_max", type=int, default=0)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", action="store_true", help="print the tables of an existing JSON (--out) only")
    p.add_argument("--split", action="store_true",
                   help="only the hop after the fork at x by side and width (cell_split), for the --snap runs")
    p.add_argument("--split_depths", default="4")
    p.add_argument("--ckpt", default="latest", help="the checkpoint read: ckpt_<this>.pt in each run")
    a = p.parse_args(argv)
    if a.report:
        runs = json.load(open(a.out))["runs"]
        for r in runs:
            print_split(r) if r["kind"] == "split" else print_run(r)
        print_prediction([r for r in runs if r["kind"] != "split"])
        return 0
    for rd in a.h + a.snap:
        if not os.path.exists(os.path.join(rd, f"ckpt_{a.ckpt}.pt")):
            p.error(f"{rd}: no ckpt_{a.ckpt}.pt")
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    res = {"complete": False, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
           "runs": []}

    def save():
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, a.out)
    if a.split:
        for rd in a.snap:
            res["runs"].append(split_run(rd, device, [int(x) for x in a.split_depths.split(",")], a.samples, a.ckpt))
            save()
            print_split(res["runs"][-1])
        res["complete"] = True
        save()
        return 0
    for kind, rds in (("h", a.h), ("snap", a.snap)):
        for rd in rds:
            res["runs"].append(diagnose(rd, kind, device, a.depth_max, a.n_max, a.samples, a.ckpt))
            save()
            print_run(res["runs"][-1])
    res["complete"] = True
    save()
    print_prediction(res["runs"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
