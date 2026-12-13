"""Decode identity and clock test of a trained run (README.md, "Pilot 4"): no training.

    python -m looped_lm.extrap.walk_diag RUN_DIR [RUN_DIR ...] [--ckpt latest] [--depth_max 0]
        [--k_max 32] [--samples 1000] [--probe_samples 3000] [--device cuda]   writes RUN_DIR/walk_diag.json

1. Decode identity. On the held-out set of every depth d = 1 ... depth_max (the grid's: split
   eval, EVAL_SEED, stream d, indices 0 ... samples - 1; depth_max 0: the grid's default), after
   every iteration k = 1 ... k_max, the node decoded at the first query's "?" (coda and head, as
   the answer), with the expected index e = min(k - 1, d) on the query's path x = a_0, a_1, ...,
   a_d (the target). Each decode is one of:
   - "expected": a_e (x at k = 1, the target from k = d + 1 on);
   - "x": the source, when it isn't expected;
   - "lag 1", "lag 2+": a_j of the path with 1 <= j < e, j = e - 1 or j <= e - 2;
   - "ahead": a_j with j > e;
   - "other target": one of the sample's targets, not on the path;
   - "off path": any other node name;
   - "non-node": any other token.
   The offsets j - e of the path decodes are also kept (offsets in walk_diag.json).
2. Clock, at the first query's "?":
   (a) the RMS of the state s_k (the core's output after iteration k, before the coda) per depth
       and k, the mean over the samples; and its relative change ||s_k - s_{k-1}|| / ||s_{k-1}||
       (a state that still moves carries k whether or not the step uses it: read (b) with it);
   (b) a linear probe for k on s_k at holding iterations only: depth 1, k = 3 ... 9 (the target
       has been the current node since k = 2, so the task content is the same at every k).
       Samples: probe_samples of depth 1 from the eval split, indices from `samples` on (none
       of them in the held-out set above); 2/3 of the samples train the probe, the other 1/3 test
       it (every k of a sample on the same side). Multinomial logistic regression on the
       standardized states (L2 1e-3, L-BFGS). Reported: test accuracy against chance 1/7, the
       test confusion matrix, and the same probe on the RMS alone (a counter carried by the norm
       only).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from ..dataset_generation.generate import make_sample
from ..dataset_generation.vocab import QUERY, TARGETS, VOCAB
from .data import EVAL_SEED, attention_mask, encode
from .grid import grid_defaults, load_run, refuse_frozen

CATEGORIES = ("expected", "x", "lag 1", "lag 2+", "ahead", "other target", "off path", "non-node")
PROBE_DEPTH, PROBE_KS = 1, tuple(range(3, 10))


@torch.no_grad()
def run_states(model, batch: dict, k_max: int, device, amp: bool, isolate: bool, keep_states: bool = False,
               bs: int = 128):
    """(decoded token [N, k_max], RMS of s_k [N, k_max], relative change ||s_k - s_{k-1}|| / ||s_{k-1}||
    [N, k_max] (0 at k = 1), s_k [N, k_max, W] float or None) at the first query's "?" after
    iterations k = 1 ... k_max."""
    model.eval()
    N = len(batch["tokens"])
    pred = np.zeros((N, k_max), dtype=np.int64)
    rms = np.zeros((N, k_max), dtype=np.float32)
    change = np.zeros((N, k_max), dtype=np.float32)
    states = np.zeros((N, k_max, model.config.width), dtype=np.float32) if keep_states else None
    for i in range(0, N, bs):
        tok, pos = batch["tokens"][i:i + bs].to(device), batch["pos"][i:i + bs, 0].to(device)
        rows = torch.arange(len(tok), device=device)
        out = []

        def readout(k, h):
            out.append(model.head(h[rows, pos]).argmax(-1))
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            _, _, kept = model._run(tok, attention_mask(tok, isolate), states=True, n_loops=k_max, readout=readout)
        s = torch.stack([x[rows, pos].float() for x in kept], 1)  # [b, k_max, W]
        pred[i:i + len(tok)] = torch.stack(out, 1).cpu().numpy()
        rms[i:i + len(tok)] = s.square().mean(-1).sqrt().cpu().numpy()
        change[i:i + len(tok), 1:] = ((s[:, 1:] - s[:, :-1]).norm(dim=-1) / s[:, :-1].norm(dim=-1)).cpu().numpy()
        if keep_states:
            states[i:i + len(tok)] = s.cpu().numpy()
    return pred, rms, change, states


def target_list(tokens) -> set:
    """The sample's targets: the tokens between "T:" and the first "Q:"."""
    toks = [int(t) for t in tokens]
    i = toks.index(TARGETS)
    return set(toks[i + 1:toks.index(QUERY, i)])


def categorize(pred: np.ndarray, walk: np.ndarray, tokens: np.ndarray, d: int) -> tuple:
    """(counts [k_max, len(CATEGORIES)], {k: {offset: count}}) for one depth; pred [N, k_max], walk
    [N, Q, P] (data.walk_nodes), tokens [N, L]."""
    N, k_max = pred.shape
    counts = np.zeros((k_max, len(CATEGORIES)), dtype=np.int64)
    offsets = [dict() for _ in range(k_max)]
    for n in range(N):
        path = [int(v) for v in walk[n, 0, :d + 1]]
        index = {v: j for j, v in enumerate(path)}
        targets = target_list(tokens[n])
        for k in range(1, k_max + 1):
            v, e = int(pred[n, k - 1]), min(k - 1, d)
            j = index.get(v)
            if j is not None:
                offsets[k - 1][j - e] = offsets[k - 1].get(j - e, 0) + 1
                c = ("expected" if j == e else "x" if j == 0 else "lag 1" if j == e - 1 else "lag 2+" if j < e
                     else "ahead")
            elif v in targets:
                c = "other target"
            elif VOCAB.is_node(v):
                c = "off path"
            else:
                c = "non-node"
            counts[k - 1, CATEGORIES.index(c)] += 1
    return counts, offsets


def fit_probe(x_train, y_train, x_test, y_test, classes: int, l2: float = 1e-3, iters: int = 200) -> dict:
    """Multinomial logistic regression on standardized features: train and test accuracy, the test
    confusion matrix (rows true, columns predicted)."""
    xt, xs = torch.tensor(x_train, dtype=torch.float64), torch.tensor(x_test, dtype=torch.float64)
    mu, sd = xt.mean(0), xt.std(0).clamp_min(1e-8)
    xt, xs = (xt - mu) / sd, (xs - mu) / sd
    yt, ys = torch.tensor(y_train), torch.tensor(y_test)
    w = torch.zeros(xt.shape[1], classes, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(classes, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xt @ w + b, yt) + l2 * w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        pt, ps = (xt @ w + b).argmax(1), (xs @ w + b).argmax(1)
    conf = np.zeros((classes, classes), dtype=np.int64)
    for t, p in zip(ys.tolist(), ps.tolist()):
        conf[t, p] += 1
    return {"train_acc": (pt == yt).double().mean().item(), "test_acc": (ps == ys).double().mean().item(),
            "confusion": conf.tolist()}


def clock_probe(model, data, train: dict, samples: int, probe_samples: int, device, amp: bool) -> dict:
    """The linear probe for k (PROBE_KS) on s_k at depth PROBE_DEPTH, and on its RMS alone."""
    task = data.task(PROBE_DEPTH)
    ss = [make_sample(task, EVAL_SEED, samples + i, "eval", stream=PROBE_DEPTH) for i in range(probe_samples)]
    _, rms, _, states = run_states(model, encode(ss), max(PROBE_KS), device, amp,
                                   train.get("edge_isolation", False), keep_states=True)
    ks = np.asarray(PROBE_KS)
    n_train = (2 * probe_samples) // 3
    x = states[:, ks - 1]  # [N, len(ks), W]
    r = rms[:, ks - 1][..., None]
    y = np.broadcast_to(np.arange(len(ks)), (probe_samples, len(ks)))
    split = lambda a: (a[:n_train].reshape(-1, a.shape[-1]), a[n_train:].reshape(-1, a.shape[-1]))  # noqa: E731
    (xa, xb), (ra, rb) = split(x), split(r)
    ya, yb = y[:n_train].reshape(-1), y[n_train:].reshape(-1)
    return {"depth": PROBE_DEPTH, "ks": list(PROBE_KS), "chance": 1 / len(ks), "train_samples": n_train,
            "test_samples": probe_samples - n_train,
            "state": fit_probe(xa, ya, xb, yb, len(ks)), "rms_only": fit_probe(ra, ya, rb, yb, len(ks))}


def analyze(run_dir: str, ckpt: str, depth_max: int, k_max: int, samples: int, probe_samples: int, device) -> dict:
    model, train, data, ck = load_run(run_dir, ckpt, device)
    refuse_frozen(train, "walk_diag.py")
    amp = device.type == "cuda"
    depth_max = depth_max or grid_defaults(train, data)[0]
    isolate = train.get("edge_isolation", False)
    res = {"run": run_dir, "ckpt": ckpt, "step": ck.get("step"), "k_max": k_max, "samples": samples,
           "categories": list(CATEGORIES), "decode": {}, "offsets": {}, "rms": {}, "change": {}}
    for d in range(1, depth_max + 1):
        task = data.task(d)
        ss = [make_sample(task, EVAL_SEED, i, "eval", stream=d) for i in range(samples)]
        b = encode(ss)
        pred, rms, change, _ = run_states(model, b, k_max, device, amp, isolate)
        counts, offsets = categorize(pred, b["walk"].numpy(), b["tokens"].numpy(), d)
        res["decode"][str(d)] = (counts / samples).tolist()
        res["offsets"][str(d)] = [{str(o): c for o, c in sorted(off.items())} for off in offsets]
        res["rms"][str(d)] = rms.mean(0).tolist()
        res["change"][str(d)] = change.mean(0).tolist()
        print(f"{run_dir}: d = {d} done", flush=True)
    res["probe"] = clock_probe(model, data, train, samples, probe_samples, device, amp)
    with open(os.path.join(run_dir, "walk_diag.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def print_result(r: dict) -> None:
    print(f"\n## {r['run']} (ckpt {r['ckpt']}, step {r['step']}), {r['samples']} samples per depth\n")
    print("### Decode identity at the first query's \"?\" (% of samples; e = min(k - 1, d))")
    for d, rows in r["decode"].items():
        k_show = min(r["k_max"], 2 * int(d) + 4)
        print(f"\nd = {d}\n")
        print("| k | e | " + " | ".join(r["categories"]) + " |")
        print("|---|---|" + "---|" * len(r["categories"]))
        for k in range(1, k_show + 1):
            print(f"| {k} | {min(k - 1, int(d))} | " + " | ".join(f"{100 * x:.0f}" for x in rows[k - 1]) + " |")
    k_max = r["k_max"]
    for key, title in (("rms", "RMS of the state s_k"),
                       ("change", "relative change of the state, ||s_k - s_{k-1}|| / ||s_{k-1}||,")):
        print(f"\n### {title} at the first query's \"?\", rows d, columns k\n")
        print("| d | " + " | ".join(str(k) for k in range(1, k_max + 1)) + " |")
        print("|---|" + "---|" * k_max)
        for d, v in r[key].items():
            print(f"| {d} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    p = r["probe"]
    print(f"\n### Clock probe: k = {p['ks'][0]} ... {p['ks'][-1]} at depth {p['depth']} (holding), "
          f"{p['train_samples']} samples to train, {p['test_samples']} to test, chance {p['chance']:.3f}\n")
    for name in ("state", "rms_only"):
        q = p[name]
        print(f"- {name}: test accuracy {q['test_acc']:.3f} (train {q['train_acc']:.3f})")
    print("\ntest confusion matrix of the state probe (rows true k, columns predicted k):\n")
    print("| k | " + " | ".join(str(k) for k in p["ks"]) + " |")
    print("|---|" + "---|" * len(p["ks"]))
    for k, row in zip(p["ks"], p["state"]["confusion"]):
        print(f"| {k} | " + " | ".join(str(c) for c in row) + " |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.walk_diag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--ckpt", default="latest")
    p.add_argument("--depth_max", type=int, default=0, help="0: the grid's (3 D_train, within the edge budget)")
    p.add_argument("--k_max", type=int, default=32)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--probe_samples", type=int, default=3000)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    device = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    for run in a.run_dirs:
        print_result(analyze(run, a.ckpt, a.depth_max, a.k_max, a.samples, a.probe_samples, device))


if __name__ == "__main__":
    sys.exit(main())
