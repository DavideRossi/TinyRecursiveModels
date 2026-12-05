"""Logit lens on strided dfs_term answers (README section 6, "Strides"): CPU, no training.

    python -m looped_lm.diagnostics.logit_lens CHECKPOINT [--suite looped_lm/data/eval_suite_stride]
        [--depths 3 4 5 6 7 8] [--num 200] [--out FILE.json]

At every position that predicts a node after a step token (first queries), the residual stream
after each layer (the embedding, then every block applied: prelude, each iteration of the core,
coda) goes through the final norm and the head, and the top prediction is compared with:
  - stride2/dD (">2" steps whose answer is a node): the 1-hop node (the node in between) and the
    2-hop node (the answer);
  - stride1/dD (">" steps whose answer is a node that has a successor node): the 1-hop node (the
    answer) and the 2-hop node (its successor).
Per layer, the share of positions whose top prediction is each. With the model's own output mask
(mask_stride_outputs), as in its head. The last layer's top prediction is the model's prediction.
"""
import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch

from ..dataset_generation.vocab import ARROW, QUERY, VOCAB
from ..evaluate import load_checkpoint
from ..evaluation import load_set


def layer_labels(model) -> List[str]:
    c = model.config
    out = ["embed"] + [f"P{i + 1}" for i in range(c.prelude_layers)]
    out += [f"C{i + 1}" + (f".{it + 1}" if c.n_loops > 1 else "") for it in range(c.n_loops) for i in range(c.core_layers)]
    return out + [f"K{i + 1}" for i in range(c.coda_layers)]


@torch.no_grad()
def lens_top(model, tokens: torch.Tensor, rows: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Top predictions [layers, n] at (rows, pos) from the residual after the embedding and after
    every block applied, through the final norm and the head (the forward pass of LoopedLM)."""
    S = tokens.shape[1]
    cos, sin = model.rotary(S)
    tops = []

    def read(x):
        tops.append(model.head(model.final_norm(x[rows, pos])).argmax(-1))
    e = model.embed(tokens)
    read(e)
    for block in model.prelude:
        e = block(e, cos, sin)
        read(e)
    x = e
    for i in range(model.config.n_loops):
        if i and model.config.input_injection:
            x = x + e
        for block in model.core:
            x = block(x, cos, sin)
            read(x)
    for block in model.coda:
        x = block(x, cos, sin)
        read(x)
    return torch.stack(tops)


def successors(tokens: np.ndarray) -> Dict[int, int]:
    """The successor of every edge source, from the edge list (arrow syntax, before the first Q:)."""
    q0 = int(np.flatnonzero(tokens == QUERY)[0])
    arrows = np.flatnonzero(tokens[:q0] == ARROW)
    return {int(tokens[i - 1]): int(tokens[i + 1]) for i in arrows}


def probe_set(model, loaded: dict, hops: int, given: int) -> dict:
    """Per layer, the share of positions (the token after a step of `hops` hops, given = 1 for
    ">k" and 0 for ">", whose answer is a node; for 1-hop steps also with a node after it) whose
    lens top prediction is the 1-hop node and the 2-hop node."""
    labels = layer_labels(model)
    hit1, hit2, n = np.zeros(len(labels)), np.zeros(len(labels)), 0
    for batch in loaded["batches"]:
        tok = batch["tokens"]
        m = (batch["hop_k"] == hops) & (batch["hop_given"] == given) & (batch["hop_kind"] == 1) & (batch["query_index"] == 0)
        rows, pos = m.nonzero(as_tuple=True)
        one, two, keep = [], [], []
        succ = {}
        for j, (r, t) in enumerate(zip(rows.tolist(), pos.tolist())):
            if r not in succ:
                succ[r] = successors(tok[r].numpy())
            h1 = int(batch["hop1"][r, t])
            h2 = int(tok[r, t]) if hops == 2 else succ[r][h1]
            if VOCAB.is_node(h2):  # ">" steps: only where the answer's successor is a node, not ⊥ / ★
                one.append(h1)
                two.append(h2)
                keep.append(j)
        if not keep:
            continue
        keep = torch.tensor(keep)
        top = lens_top(model, tok, rows[keep], pos[keep] - 1)  # predicted at the position before
        hit1 += (top == torch.tensor(one)).float().sum(1).numpy()
        hit2 += (top == torch.tensor(two)).float().sum(1).numpy()
        n += len(keep)
    return {"n": n, "layers": labels, "top_is_hop1": (hit1 / max(n, 1)).tolist(),
            "top_is_hop2": (hit2 / max(n, 1)).tolist()}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.diagnostics.logit_lens", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="run directory (its ckpt_latest.pt) or checkpoint file")
    p.add_argument("--suite", default="looped_lm/data/eval_suite_stride")
    p.add_argument("--depths", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8])
    p.add_argument("--num", type=int, default=200, help="samples per set")
    p.add_argument("--max_tokens", type=int, default=16384, help="padded tokens per batch")
    p.add_argument("--out", default=None, help="JSON output (default: <run dir>/eval/lens/<checkpoint>.json)")
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model, ckpt, path = load_checkpoint(a.checkpoint, "cpu")
    out = {"checkpoint": path, "step": int(ckpt.get("step", -1)), "sets": {}}
    for family, hops, given in (("stride2", 2, 1), ("stride1", 1, 0)):
        for d in a.depths:
            name = f"{family}/d{d}"
            r = probe_set(model, load_set(os.path.join(a.suite, name), a.num, a.max_tokens), hops, given)
            out["sets"][name] = r
            print(f"{name}: n {r['n']}")
            for lab, x1, x2 in zip(r["layers"], r["top_is_hop1"], r["top_is_hop2"]):
                print(f"   {lab:>6s}  top = 1-hop {x1:.3f}   top = 2-hop {x2:.3f}")
    dest = a.out or os.path.join(os.path.dirname(path), "eval", "lens",
                                 os.path.splitext(os.path.basename(path))[0] + ".json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
