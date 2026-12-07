"""Window or pointers? Accuracy of a mixed-k checkpoint per k and per landing distance (README.md,
Step 3), on the run's own distribution and on a long-hop OOD one. CPU, no training.

    python -m looped_lm.phop.probe CKPT [CKPT ...] [--samples 8192] [--bin 10] [--freqs 0.45 0.45 0.05 0.05]

The landing distance of a target at symbol position i is i - find^k(i): how far back its k-th hop
lands. A model that reads a bounded window of recent symbols loses accuracy beyond the window,
whatever its depth; a model that follows pointers does not. Two sets per checkpoint, the same N and
k range as its training: "in" (the run's held-out set) and "skewed" (no repeated neighbours,
symbols drawn with weights --freqs, so chains through the rare symbols jump far back). Per set:
accuracy per k, per (k, distance bin) and per distance bin pooled over k >= 1, with counts, and the
distribution of distances. Writes probe_<checkpoint>.json next to the checkpoint.
"""
import argparse
import dataclasses
import json
import os
import sys

import numpy as np
import torch

from ..model import LoopedLM, ModelConfig
from .data import batch, find_mixed
from .train_phop import EVAL_SEED, PhopTrainConfig

SKEWED_SEED = 54321  # the OOD set: split "eval", this seed


def load(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = LoopedLM(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    names = {f.name for f in dataclasses.fields(PhopTrainConfig)}
    cfg = PhopTrainConfig(**{k: v for k, v in ck["train_config"].items() if k in names})
    if cfg.k_max < 0:
        raise ValueError(f"{path}: not a mixed-k run (k_max < 0)")
    return model.eval(), cfg, int(ck["step"])


@torch.no_grad()
def probe_set(model, data, seed: int, samples: int, width: int, bs: int = 256) -> dict:
    """Accuracy per k, per (k, distance bin) and per distance bin (k >= 1), with counts."""
    x, y = batch(data, "eval", seed, range(samples))
    ks = x[:, 0] - data.alphabet
    ptr, _ = find_mixed(x[:, 1:], ks)
    dist = np.arange(data.length)[None, :] - ptr  # symbol coordinates; valid where ptr >= 0
    preds = []
    for i in range(0, samples, bs):
        logits = model.head(model(torch.from_numpy(x[i:i + bs])))[..., :data.alphabet]
        preds.append(logits.argmax(-1).numpy())
    pred = np.concatenate(preds)[:, 1:]
    tgt = y[:, 1:]
    m = tgt >= 0
    ok = (pred == tgt) & m
    nb = data.length // width + 1
    kk = np.broadcast_to(ks[:, None], m.shape)
    bins = np.where(m, dist // width, 0)
    n_kb = np.zeros((data.k_max + 1, nb), dtype=np.int64)
    c_kb = np.zeros_like(n_kb)
    np.add.at(n_kb, (kk[m], bins[m]), 1)
    np.add.at(c_kb, (kk[m], bins[m]), ok[m].astype(np.int64))
    acc = lambda c, n: [float(a / b) if b else None for a, b in zip(c, n)]  # noqa: E731
    n_b, c_b = n_kb[1:].sum(0), c_kb[1:].sum(0)
    return {"samples": samples, "bin_width": width,
            "bins": [f"{b * width}-{b * width + width - 1}" for b in range(nb)],
            "acc_per_k": acc(c_kb.sum(1), n_kb.sum(1)), "n_per_k": n_kb.sum(1).tolist(),
            "acc_per_bin": acc(c_b, n_b), "n_per_bin": n_b.tolist(),
            "acc_per_k_bin": [acc(c, n) for c, n in zip(c_kb, n_kb)], "n_per_k_bin": n_kb.tolist(),
            "defined": float(m.mean())}


def table(name: str, r: dict) -> str:
    lines = [f"  {name}: accuracy per k (k = 0 ...): " + " ".join(f"{a:.3f}" if a is not None else "  -  "
                                                                for a in r["acc_per_k"]),
             f"  {name}: per landing distance (k >= 1): " + ", ".join(
                 f"{b} {a:.3f} (n {n})" for b, a, n in zip(r["bins"], r["acc_per_bin"], r["n_per_bin"]) if n)]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.phop.probe", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--samples", type=int, default=8192)
    p.add_argument("--bin", type=int, default=10)
    p.add_argument("--freqs", type=float, nargs="+", default=[0.45, 0.45, 0.05, 0.05])
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    for path in a.checkpoints:
        model, cfg, step = load(path)
        data = dataclasses.replace(cfg.data(), target="all")
        skewed = dataclasses.replace(data, sampler="skewed", freqs=tuple(a.freqs))
        out = {"checkpoint": path, "step": step, "freqs": a.freqs,
               "in": probe_set(model, data, EVAL_SEED, a.samples, a.bin),
               "skewed": probe_set(model, skewed, SKEWED_SEED, a.samples, a.bin)}
        print(f"{path} (step {step}, N {data.length}, k <= {data.k_max})")
        print(table("in    ", out["in"]))
        print(table("skewed", out["skewed"]), flush=True)
        dest = os.path.join(os.path.dirname(path), "probe_" + os.path.splitext(os.path.basename(path))[0] + ".json")
        with open(dest, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
