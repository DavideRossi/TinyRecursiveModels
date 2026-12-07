"""The core's states of a trained p-hop checkpoint (README.md, injection): for each iteration, RMS of
the state, its ratio to RMS(e) and its mean cosine with e, on held-out sequences of the run's data.

    python -m looped_lm.phop.loop_stats checkpoints/phop_val3/val_1x6inj_all/ckpt_latest.pt [--samples 64]

Prints the statistics and writes them to loop_stats_<checkpoint>.json next to the checkpoint.
"""
import argparse
import dataclasses
import json
import os
import sys

import torch

from ..model import LoopedLM, ModelConfig
from .data import batch
from .train_phop import EVAL_SEED, PhopTrainConfig, loop_stats


def stats_of(path: str, samples: int = 64) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = LoopedLM(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    names = {f.name for f in dataclasses.fields(PhopTrainConfig)}
    cfg = PhopTrainConfig(**{k: v for k, v in ck["train_config"].items() if k in names})
    x, _ = batch(dataclasses.replace(cfg.data(), target="all"), "eval", EVAL_SEED, range(samples))
    return {"step": int(ck["step"]), "injection": (model.config.injection if model.config.input_injection else "none"),
            **loop_stats(model, torch.from_numpy(x))}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.phop.loop_stats", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--samples", type=int, default=64)
    a = p.parse_args(argv)
    s = stats_of(a.checkpoint, a.samples)
    print(f"{a.checkpoint}: step {s['step']}, injection {s['injection']}, RMS(e) {s['rms_e']:.4f}")
    for i, (r, q, c) in enumerate(zip(s["rms"], s["rms_ratio"], s["cos_e"]), 1):
        print(f"  after iteration {i}: RMS(s) {r:.4f}  RMS(s)/RMS(e) {q:6.2f}  cos(s, e) {c:.3f}")
    dest = os.path.join(os.path.dirname(a.checkpoint),
                        "loop_stats_" + os.path.splitext(os.path.basename(a.checkpoint))[0] + ".json")
    with open(dest, "w") as f:
        json.dump(s, f, indent=1)
    print(f"wrote {dest}")


if __name__ == "__main__":
    sys.exit(main())
