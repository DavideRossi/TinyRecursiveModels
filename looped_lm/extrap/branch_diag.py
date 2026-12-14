"""No-training diagnostic of the branching-2 S-TF runs, and of stage A's chain of thought beyond its
trained depth (README.md, "Branching 2: plural states", "Diagnostic on the S-TF checkpoints").

    python -m looped_lm.extrap.branch_diag --stf RUN_DIR [RUN_DIR ...] [--cot RUN_DIR ...] [--h RUN_DIR ...]
        --out PATH [--taus 0.1 0.2 0.3] [--depth_max 0] [--n_max 0] [--samples 0] [--cot_depth_max 12]
        [--device cuda] [--report]

S-TF runs (frozen context, soft handoff, frontier teacher), on the grid's held-out sets (d = 1 ...
depth_max, the first query, n = 1 ... n_max): the same weights read with these handoffs at inference:
- own: the run's own soft distribution (the grid's forward);
- oracle: the exact teacher mix, the even mix of the true frontier F_{k-1}'s embeddings (as in training);
- snap tau, one per --taus: the even mix of the nodes whose probability (softmax over the node tokens)
  is >= tau, the argmax node if none is (frozen.snap_support), rescaled as in training.
Per depth and handoff: the first-query accuracy at every n, and per iteration k the readout's mass
by category; for snap also how often the snapped support equals F_{k-1}, and its mean size.

Categories: the softmax of the readout over the node tokens and ⊥, at iteration k with
j = min(k - 1, d); each token counted once, in this order:
  path (a_j); dead_end (b_j, while j <= l); bot (⊥); previous (a_{j-1}, and b_{j-1} where
  1 <= j - 1 <= l); component (any other node of x's two branches, so that the categories cover every
  token); other_target (the listed targets but the answer); off (every other node).
Reported per k = 1 ... d + 1, holding (k = d + 2 ... n_max) as their mean, and the iteration after the
dead end ends (k = l + 2: the frontier has just shrunk to the path node).

Attention (own handoff): at iteration 3, the hop after the branch (handed the mix of a_1 and b_1), the
first query's attention mass on the path edge (a_1 > a_2, its three tokens) and on the dead end's
(b_1 > b_2, or b_1 > ⊥ when l = 1), per core and coda layer and head, binned by
r = p(a_1) / (p(a_1) + p(b_1)) of the distribution handed over (iteration 2's, over the node tokens),
over the depths >= 2. The path edge's share of the two tracking r would be one lookup of a superposed
query; shares collapsing toward the larger, attention choosing.

Stage A's chain of thought (--cot: path_sep, branching 1, its own held-out sets) to d = cot_depth_max:
greedy decoding of the first query, at most 2d + 4 nodes. Accuracy (ended on the target), exact path,
nodes and tokens written, and how the others end (fractions of every sample; with the accuracy they
sum to 1): past_target (the whole path written, not ended at t), short (ended on a path node before
t, right up to there), left_target / left_other / never (left the path, then ended on another listed
target / on another node / never ended); the mean right prefix (nodes) of the samples not right.
--h: the b = 1 H runs, whose grid.json (accuracy at n = d + 1, walk through) is copied beside it.

Writes the JSON (rewritten after each run; "complete": false until the last) and prints the tables;
--report prints them again from the JSON.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from ..dataset_generation.vocab import DEAD_END, TARGETS
from .cot import decode, listed_targets
from .data import attention_mask, eval_set, isolation
from .frozen import frozen_readout, node_ids, snap_support
from .grid import branch_summary, frozen_handoff, grid_defaults, load_run, walk_through

CATEGORIES = ("path", "dead_end", "bot", "previous", "component", "other_target", "off")
ENDINGS = ("past_target", "short", "left_target", "left_other", "never")
BINS = (0.0, 0.3, 0.45, 0.5, 0.55, 0.7, 1.0)
ATTN_K = 3  # the hop after the branch: handed iteration 2's mix of a_1 and b_1


def columns(vocab_size: int, device) -> tuple:
    """(cols [N]: the node tokens then ⊥; col [vocab]: token -> its index in cols, -1 elsewhere)."""
    cols = torch.cat([node_ids(vocab_size, device), torch.tensor([DEAD_END], device=device)])
    col = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
    col[cols] = torch.arange(len(cols), device=device)
    return cols, col


def categories(walk0, dead, targets, d: int, k: int, col, N: int) -> torch.Tensor:
    """[B, N] category index (CATEGORIES) of every column (columns(): the node tokens, then ⊥) at
    iteration k. walk0 [B, >= d + 1]: a_0 = x ... a_d; dead [B, >= d + 1]: b_i at index i = 1 ... l,
    -1 elsewhere; targets [B, T]: the listed targets."""
    B = len(walk0)
    cat = torch.full((B, N + 1), CATEGORIES.index("off"), dtype=torch.long, device=walk0.device)  # N: a sink

    def put(tok, c):  # reverse precedence: a later put overrides
        idx = torch.where(tok >= 0, col[tok.clamp(min=0)], torch.full_like(tok, N))
        cat.scatter_(1, idx, torch.full_like(idx, CATEGORIES.index(c)))
    j = min(k - 1, d)
    put(targets, "other_target")
    put(walk0[:, :d + 1], "component")
    put(dead[:, 1:d + 1], "component")
    if j >= 1:
        put(walk0[:, j - 1:j], "previous")
        if j >= 2:
            put(dead[:, j - 1:j], "previous")
        put(dead[:, j:j + 1], "dead_end")
    cat[:, col[DEAD_END]] = CATEGORIES.index("bot")
    put(walk0[:, j:j + 1], "path")
    return cat[:, :N]


def edge_source_pos(tok: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """[B]: the position of the edge whose source is src [B] (its first token; the edges are 3 tokens
    each from position 1, before the target list). Exactly one such edge per sample."""
    pos = torch.arange(tok.shape[1], device=tok.device)[None]
    t0 = (tok == TARGETS).int().argmax(1)[:, None]
    hit = (pos >= 1) & ((pos - 1) % 3 == 0) & (pos < t0) & (tok == src[:, None])
    if not bool((hit.sum(1) == 1).all()):
        raise ValueError("a source with no edge, or with several")
    return hit.int().argmax(1)


@torch.no_grad()
def read_set(model, batch: dict, d: int, n_max: int, device, amp: bool, num_targets: int, isolate,
             mode: str = "own", tau: float = None, attn: bool = False, bs: int = 256) -> dict:
    """One handoff (mode own | oracle | snap with tau) on one depth's set (module docstring). Returns
    {"first": [n_max], "mass": [n_max][categories], "after_dead_end": [categories] or None,
    "after_count", "samples"}; snap adds "support_eq", "support_eq_open", "support_eq_closed", "open"
    (counts per k) and "support_size" (per k); attn adds "attn": per-sample arrays (r, pair, ell, path
    [N, layers, heads], dead) at iteration ATTN_K."""
    if mode not in ("own", "oracle", "snap") or (mode == "snap") != (tau is not None):
        raise ValueError(f"mode {mode!r}, tau {tau!r}")
    was = model.training
    model.eval()
    cols, col = columns(model.config.vocab_size, device)
    N, C, n_nodes = len(cols), len(CATEGORIES), len(cols) - 1
    acc = torch.zeros(n_max, dtype=torch.long, device=device)
    mass = torch.zeros(n_max, C, dtype=torch.float64, device=device)
    after = torch.zeros(C, dtype=torch.float64, device=device)
    after_n = torch.zeros((), dtype=torch.long, device=device)
    eq, eq_open, n_open, size = (torch.zeros(n_max, dtype=torch.float64, device=device) for _ in range(4))
    att = {"r": [], "pair": [], "ell": [], "path": [], "dead": []}
    S = len(batch["tokens"])
    for i in range(0, S, bs):
        tok, pos, tgt, walk, front, ell = (batch[x][i:i + bs].to(device)
                                           for x in ("tokens", "pos", "target", "walk", "frontier", "ell"))
        b, f0, ell0, walk0 = len(tok), front[:, 0], ell[:, 0], walk[:, 0]
        dead = f0[..., 1] if f0.shape[-1] >= 2 else torch.full_like(walk0, -1)
        targets = listed_targets(tok, num_targets)
        P = f0.shape[1]
        r2 = {}
        want = attn and d >= 2 and n_max >= ATTN_K

        def readout(k, h):
            logits = model.head(h[:, 0]).float()  # [b, V]
            acc[k - 1] += (logits.argmax(-1) == tgt[:, 0]).sum()
            p = torch.softmax(logits[:, cols], -1)
            m = torch.zeros(b, C, dtype=torch.float64, device=device)
            m.scatter_add_(1, categories(walk0, dead, targets, d, k, col, N), p.double())
            mass[k - 1] += m.sum(0)
            hit = (ell0 >= 1) & (ell0 + 2 == k)
            after.add_(m[hit].sum(0))
            after_n.add_(hit.sum())
            if mode == "snap":
                sup = snap_support(model, h[:, :1], tau)[:, 0]  # [b, nodes]
                fk = f0[:, min(k - 1, P - 1)]
                truth = torch.zeros(b, N + 1, dtype=torch.bool, device=device)
                truth.scatter_(1, torch.where(fk >= 0, col[fk.clamp(min=0)], torch.full_like(fk, N)), True)
                same = (sup == truth[:, :n_nodes]).all(-1)
                opn = (fk[:, 1:] >= 0).any(-1) if fk.shape[-1] > 1 else torch.zeros_like(same)
                eq[k - 1] += same.sum()
                eq_open[k - 1] += (same & opn).sum()
                n_open[k - 1] += opn.sum()
                size[k - 1] += sup.sum()
            if want and k == 2:
                q = torch.softmax(logits[:, cols[:n_nodes]], -1)
                pa, pb = q.gather(1, col[walk0[:, 1:2]])[:, 0], q.gather(1, col[dead[:, 1:2].clamp(min=0)])[:, 0]
                r2["r"], r2["pair"] = pa / (pa + pb), pa + pb
        probe = {"k": ATTN_K} if want else None
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            frozen_readout(model, tok, pos, n_max, readout, attention_mask(tok, isolate), "soft",
                           front if mode == "oracle" else None, snap=tau, probe=probe)
        if probe is not None:
            L = tok.shape[1]
            spans = {}
            for name, src in (("path", walk0[:, 1]), ("dead", dead[:, 1])):
                spans[name] = edge_source_pos(tok, src)[:, None] + torch.arange(3, device=device)[None]  # [b, 3]
            for name, sp in spans.items():
                per = [a[:, :, 0, :L].gather(2, sp[:, None, :].expand(-1, a.shape[1], -1)).sum(-1)
                       for a in probe["attn"]]  # each [b, heads]
                att[name].append(torch.stack(per, 1).cpu())
            att["r"].append(r2["r"].cpu())
            att["pair"].append(r2["pair"].cpu())
            att["ell"].append(ell0.cpu())
    model.train(was)
    out = {"mode": mode, "tau": tau, "first": (acc.double() / S).tolist(), "mass": (mass / S).tolist(),
           "after_dead_end": (after / after_n).tolist() if int(after_n) else None, "after_count": int(after_n),
           "samples": S}
    if mode == "snap":
        out.update(support_eq=(eq / S).tolist(), open=n_open.long().tolist(),
                   support_eq_open=(eq_open / n_open.clamp(min=1)).tolist(),
                   support_eq_closed=((eq - eq_open) / (S - n_open).clamp(min=1)).tolist(),
                   support_size=(size / S).tolist())
    if attn and att["r"]:
        out["attn"] = {x: torch.cat(v).numpy() for x, v in att.items()}
    return out


def attention_summary(parts: list, layers: list) -> dict:
    """Pools read_set's per-sample attention arrays (parts: one per depth) into the bins of r, per group
    (all, l = 1, l >= 2): per bin the count, the mean r and p(a_1) + p(b_1), the mean mass on each edge
    [layers][heads]; per layer, the least-squares line of the path edge's share (heads pooled) on r."""
    if not parts:
        return None
    cat = {x: np.concatenate([p[x] for p in parts]) for x in parts[0]}
    r, ell, ap, ad = cat["r"].astype(float), cat["ell"], cat["path"].astype(float), cat["dead"].astype(float)
    out = {"bins": list(BINS), "layers": layers, "groups": {}}
    for g, sel in (("all", ell >= 1), ("ell1", ell == 1), ("ell2+", ell >= 2)):
        rows = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = sel & (r >= lo) & ((r < hi) if hi < 1 else (r <= hi))
            n = int(m.sum())
            rows.append({"lo": lo, "hi": hi, "n": n, "r_mean": float(r[m].mean()) if n else None,
                         "pair_mean": float(cat["pair"][m].mean()) if n else None,
                         "path": ap[m].mean(0).tolist() if n else None, "dead": ad[m].mean(0).tolist() if n else None})
        share = ap[sel].mean(-1) / np.maximum(ap[sel].mean(-1) + ad[sel].mean(-1), 1e-12)  # [n, layers]
        fit = []
        for li in range(ap.shape[1]):
            ok = len(np.unique(r[sel])) > 1
            slope, icept = np.polyfit(r[sel], share[:, li], 1) if ok else (None, None)
            fit.append({"slope": None if slope is None else float(slope),
                        "intercept": None if icept is None else float(icept),
                        "r_sd": float(r[sel].std()) if sel.any() else None})
        out["groups"][g] = {"samples": int(sel.sum()), "bins": rows, "fit": fit}
    return out


def diagnose_stf(run_dir: str, device, taus, depth_max: int = 0, n_max: int = 0, samples: int = 0) -> dict:
    model, train, data, ck = load_run(run_dir, "latest", device)
    if frozen_handoff(train) != "soft" or train.get("walk_target") != "frontier":
        raise ValueError(f"{run_dir}: branch_diag reads S-TF runs (frozen context, soft handoff, frontier teacher)")
    d_max, n_def, _ = grid_defaults(train, data)
    depth_max, n_max = depth_max or d_max, n_max or n_def
    samples = samples or train.get("grid_samples", 1000)
    amp, iso = torch.device(device).type == "cuda", isolation(train)
    layers = [f"core {i}" for i in range(len(model.core))] + [f"coda {i}" for i in range(len(model.coda))]
    modes = [("own", None), ("oracle", None)] + [("snap", t) for t in taus]
    out = {"run": run_dir, "kind": "stf", "step": ck.get("step"), "depths": list(range(1, depth_max + 1)),
           "n_max": n_max, "samples": samples, "categories": list(CATEGORIES), "taus": list(taus),
           "handoffs": {}, "attention": None}
    parts = []
    for d in out["depths"]:
        s = eval_set(data, d, samples)
        for mode, tau in modes:
            key = mode if tau is None else f"snap {tau:g}"
            r = read_set(model, s, d, n_max, device, amp, data.num_targets, iso, mode, tau, attn=mode == "own")
            if "attn" in r:
                parts.append(r.pop("attn"))
            out["handoffs"].setdefault(key, {})[str(d)] = r
            print(f"{run_dir} d = {d} {key}: accuracy at n = d + 1 {r['first'][d]:.3f}", flush=True)
    out["attention"] = attention_summary(parts, layers)
    gpath = os.path.join(run_dir, "grid.json")
    if os.path.exists(gpath):
        g = json.load(open(gpath))
        bsum = branch_summary(g) if "branch" in g else {}
        out["grid"] = {str(d): {"acc_at_d_plus_1": g["first"][str(d)][d],
                                "frontier_mass_min": bsum.get(str(d), {}).get("frontier_mass_min")}
                       for d in out["depths"] if str(d) in g["first"]}
    return out


@torch.no_grad()
def cot_endings(model, batch: dict, d: int, num_targets: int, device, amp: bool, bs: int = 256) -> dict:
    """Stage A's chain of thought at one depth (module docstring)."""
    was = model.training
    model.eval()
    max_nodes = 2 * d + 4
    P = int(batch["pos"][0, 0]) + 1
    if not bool((batch["pos"][:, 0] + 1 == P).all()):
        raise ValueError("first-query prompts of different lengths")
    S = len(batch["tokens"])
    c = dict(acc=0, exact=0, ended=0, nodes=0, tokens=0, prefix_wrong=0, **{e: 0 for e in ENDINGS})
    for i in range(0, S, bs):
        prompts = batch["tokens"][i:i + bs, :P].to(device)
        tgt = batch["target"][i:i + bs, 0].to(device)
        path = batch["walk"][i:i + bs, 0, 1:d + 1].to(device)  # a_1 ... a_d
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            r = decode(model, prompts, max_nodes)
        nodes, length, answer = r["nodes"], r["length"], r["answer"]
        done = length > 0
        prefix = (nodes[:, :d] == path).long().cumprod(-1).sum(-1)
        ok = done & (answer == tgt)
        past = ~ok & (prefix == d)
        short = ~ok & done & (length < d) & (prefix >= length)
        left = ~ok & ~past & ~short
        others = listed_targets(prompts, num_targets)
        on_target = (others == answer[:, None]).any(-1) & (answer != tgt)
        c["acc"] += int(ok.sum())
        c["exact"] += int((ok & (length == d) & (prefix == d)).sum())
        c["ended"] += int(done.sum())
        c["nodes"] += int(length[done].sum())
        c["tokens"] += int(r["row_tokens"][done].sum())
        c["prefix_wrong"] += int(prefix[~ok].sum())
        c["past_target"] += int(past.sum())
        c["short"] += int(short.sum())
        c["left_target"] += int((left & done & on_target).sum())
        c["left_other"] += int((left & done & ~on_target).sum())
        c["never"] += int((left & ~done).sum())
    model.train(was)
    wrong = S - c["acc"]
    return {"acc": c["acc"] / S, "exact": c["exact"] / S, "ended": c["ended"] / S,
            "mean_nodes": c["nodes"] / c["ended"] if c["ended"] else None,
            "mean_tokens": c["tokens"] / c["ended"] if c["ended"] else None,
            "endings": {e: c[e] / S for e in ENDINGS},
            "prefix_wrong": c["prefix_wrong"] / wrong if wrong else None, "max_nodes": max_nodes, "samples": S}


def diagnose_cot(run_dir: str, device, depth_max: int, samples: int = 0) -> dict:
    model, train, data, ck = load_run(run_dir, "latest", device)
    if train.get("answer_format") != "path_sep" or isolation(train):
        raise ValueError(f"{run_dir}: the chain-of-thought part reads stage A's path_sep runs (no mask)")
    depth_max = min(depth_max, data.max_depth())
    samples = samples or train.get("grid_samples", 1000)
    amp = torch.device(device).type == "cuda"
    out = {"run": run_dir, "kind": "cot", "step": ck.get("step"), "depths": list(range(1, depth_max + 1)),
           "samples": samples, "per_depth": {}}
    for d in out["depths"]:
        r = cot_endings(model, eval_set(data, d, samples), d, data.num_targets, device, amp)
        out["per_depth"][str(d)] = r
        print(f"{run_dir} d = {d}: chain of thought, accuracy {r['acc']:.3f}, ended {r['ended']:.3f}", flush=True)
    return out


def h_walks(run_dirs, threshold: float = 0.9) -> dict:
    """The b = 1 H runs' grid.json: per depth the accuracy at n = d + 1 and the walk through."""
    out = {}
    for rd in run_dirs:
        g = json.load(open(os.path.join(rd, "grid.json")))
        out[rd] = {str(d): {"acc_at_d_plus_1": g["first"][str(d)][d], "walk_through": walk_through(g["walk"][str(d)], threshold)}
                   for d in g["depths"]}
    return out


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def print_stf(r: dict) -> None:
    hs, ds, n_max = r["handoffs"], r["depths"], r["n_max"]
    keys = list(hs)
    print(f"\n## {r['run']} (S-TF, step {r['step']}, {r['samples']} samples per depth)\n")
    g = r.get("grid", {})
    for title, last in (("accuracy at n = d + 1", False), (f"accuracy at n = {n_max}", True)):
        print(f"(1, 2) {title}, per handoff at inference (own: the grid's forward)\n")
        print(("| d | " if last else "| d | the run's grid | ") + " | ".join(keys) + " |")
        print("|---|" + ("" if last else "---|") + "---|" * len(keys))
        for d in ds:
            grid = [] if last else [_f(g.get(str(d), {}).get("acc_at_d_plus_1"))]
            at = n_max - 1 if last else d
            print(f"| {d} | " + " | ".join(grid + [_f(hs[k][str(d)]["first"][at]) for k in keys]) + " |")
        print()
    print("(2) the frontier mass per k (path + dead_end; softmax over the node tokens and ⊥), k = 1 ... d + 1: "
          "mean and lowest (k)\n")
    print("| d | " + " | ".join(f"{k}: mean | {k}: lowest (k)" for k in ("own", "oracle")) + " |")
    print("|---|" + "---|---|" * 2)
    for d in ds:
        cells = []
        for k in ("own", "oracle"):
            fm = [m[0] + m[1] for m in hs[k][str(d)]["mass"][:d + 1]]
            lo = int(np.argmin(fm))
            cells += [_f(float(np.mean(fm))), f"{fm[lo]:.3f} ({lo + 1})"]
        print(f"| {d} | " + " | ".join(cells) + " |")
    for t in r["taus"]:
        x = hs[f"snap {t:g}"]
        K = max(ds) + 1
        print(f"\n(1) snap {t:g}: the snapped support equals F_(k-1), per k; then pooled over k = 1 ... d + 1 "
              "where F_(k-1) has two nodes (open) and one (closed); the mean support size\n")
        print("| d | " + " | ".join(f"k = {k}" for k in range(1, K + 1)) + " | open | closed | size |")
        print("|---|" + "---|" * (K + 3))
        for d in ds:
            s = x[str(d)]
            n = s["samples"]
            o = s["open"][:d + 1]
            eo = sum(s["support_eq_open"][k] * o[k] for k in range(d + 1))
            ec = sum(s["support_eq"][k] * n for k in range(d + 1)) - eo
            no, nc = sum(o), n * (d + 1) - sum(o)
            cells = [_f(s["support_eq"][k]) if k <= d else "" for k in range(K)]
            cells += [_f(eo / no) if no else "-", _f(ec / nc) if nc else "-", _f(float(np.mean(s["support_size"][:d + 1])), 2)]
            print(f"| {d} | " + " | ".join(cells) + " |")
    a = r.get("attention")
    if a:
        print(f"\n(3) attention at iteration {ATTN_K} (the hop after the branch), own handoff, d >= 2: the path "
              "edge's share of the mass on the two edges, share (mass on the two), by r = p(a_1) / (p(a_1) + p(b_1)) "
              "handed over; heads pooled, then each head (all samples)\n")
        for g, x in a["groups"].items():
            bins = x["bins"]
            print(f"group {g} ({x['samples']} samples); bins: "
                  + ", ".join(f"[{b['lo']:g}, {b['hi']:g}]: n {b['n']}, r {_f(b['r_mean'])}, p(a_1) + p(b_1) "
                              f"{_f(b['pair_mean'])}" for b in bins) + "\n")
            print("| layer | head | " + " | ".join(f"r {b['lo']:g}-{b['hi']:g}" for b in bins)
                  + " | slope of the share on r | intercept |")
            print("|---|---|" + "---|" * (len(bins) + 2))
            for li, name in enumerate(a["layers"]):
                H = len(next(b for b in bins if b["n"])["path"][li]) if any(b["n"] for b in bins) else 0
                for hd in (["all"] + list(range(H)) if g == "all" else ["all"]):
                    cells = []
                    for b in bins:
                        if not b["n"]:
                            cells.append("-")
                            continue
                        pa = np.asarray(b["path"][li]) if hd == "all" else np.asarray([b["path"][li][hd]])
                        pd = np.asarray(b["dead"][li]) if hd == "all" else np.asarray([b["dead"][li][hd]])
                        tot = pa.sum() + pd.sum()
                        cells.append(f"{pa.sum() / tot:.2f} ({tot / len(pa):.2f})" if tot > 0 else "-")
                    fit = x["fit"][li]
                    tail = [_f(fit["slope"], 2), _f(fit["intercept"], 2)] if hd == "all" else ["", ""]
                    print(f"| {name} | {hd} | " + " | ".join(cells + tail) + " |")
            print()
    print("(4) own handoff: mass by category per k (softmax over the node tokens and ⊥); hold: the mean over "
          f"k = d + 2 ... {n_max}; l + 2: the iteration after the dead end ends\n")
    names = r["categories"]
    print("| d | k | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for d in ds:
        s = hs["own"][str(d)]
        rows = [(str(k), s["mass"][k - 1]) for k in range(1, d + 2)]
        if n_max > d + 1:
            rows.append(("hold", np.mean(s["mass"][d + 1:], 0)))
        if s["after_dead_end"]:
            rows.append((f"l + 2 ({s['after_count']})", s["after_dead_end"]))
        for k, m in rows:
            print(f"| {d} | {k} | " + " | ".join(f"{v:.3f}" for v in m) + " |")


def print_cot(r: dict, h: dict) -> None:
    print(f"\n## {r['run']} (stage A chain of thought, path_sep, b = 1; step {r['step']}, {r['samples']} samples "
          "per depth)\n")
    print("| d | accuracy | exact | ended | mean nodes | mean tokens (2d when right) | " + " | ".join(ENDINGS)
          + " | right prefix, not right |")
    print("|---|---|---|---|---|---|" + "---|" * (len(ENDINGS) + 1))
    for d in r["depths"]:
        x = r["per_depth"][str(d)]
        print(f"| {d} | {x['acc']:.3f} | {x['exact']:.3f} | {x['ended']:.3f} | {_f(x['mean_nodes'], 2)} | "
              f"{_f(x['mean_tokens'], 2)} ({2 * d}) | " + " | ".join(f"{x['endings'][e]:.3f}" for e in ENDINGS)
              + f" | {_f(x['prefix_wrong'], 2)} |")
    if h:
        runs = list(h)
        print("\nH (b = 1, frozen, hard handoff): accuracy at n = d + 1 (walk through k)\n")
        print("| d | " + " | ".join(os.path.basename(x.rstrip("/")) for x in runs) + " |")
        print("|---|" + "---|" * len(runs))
        for d in r["depths"]:
            print(f"| {d} | " + " | ".join(f"{h[x][str(d)]['acc_at_d_plus_1']:.3f} ({h[x][str(d)]['walk_through']})"
                                          if str(d) in h[x] else "-" for x in runs) + " |")


def print_all(res: dict) -> None:
    for r in res["runs"]:
        print_stf(r) if r["kind"] == "stf" else print_cot(r, res.get("h"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.branch_diag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stf", nargs="*", default=[])
    p.add_argument("--cot", nargs="*", default=[])
    p.add_argument("--h", nargs="*", default=[], help="b = 1 H runs: their grid.json beside the chain of thought")
    p.add_argument("--out", required=True)
    p.add_argument("--taus", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    p.add_argument("--depth_max", type=int, default=0)
    p.add_argument("--n_max", type=int, default=0)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--cot_depth_max", type=int, default=12)
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", action="store_true", help="print the tables of an existing JSON (--out) only")
    a = p.parse_args(argv)
    if a.report:
        print_all(json.load(open(a.out)))
        return 0
    for rd in a.stf + a.cot + a.h:
        need = "grid.json" if rd in a.h else "ckpt_latest.pt"
        if not os.path.exists(os.path.join(rd, need)):
            p.error(f"{rd}: no {need}")
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    res = {"complete": False, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
           "h": h_walks(a.h) if a.h else None, "runs": []}

    def save():
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, a.out)
    for rd in a.stf:
        res["runs"].append(diagnose_stf(rd, device, a.taus, a.depth_max, a.n_max, a.samples))
        save()
        print_stf(res["runs"][-1])
    for rd in a.cot:
        res["runs"].append(diagnose_cot(rd, device, a.cot_depth_max, a.samples))
        save()
        print_cot(res["runs"][-1], res["h"])
    res["complete"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
