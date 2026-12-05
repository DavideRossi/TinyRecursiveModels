"""Edge isolation: does a model precompose pointers while reading the edges? CPU, no training.

    python -m looped_lm.diagnostics.edge_isolation CHECKPOINT [--stride_suite looped_lm/data/eval_suite_stride]
        [--term_suite looped_lm/data/eval_suite_term_dfs_term] [--no_stride] [--num 200] [--out FILE.json]

Every position of the edge list may attend only to the tokens of its own edge (src, >, dst, in
arrow syntax) and to BOS; the target list, the queries and the answers keep full causal attention.
Information can then not move between edges before the queries: a model that stores composed
pointers at the later edge of a pair (precomputation in the prompt) loses them, while a single
lookup at the query (a node and its successor are in one edge) survives. Reported with and
without the restriction:
  - strided sets (unless --no_stride): node accuracy after ">2" (stride2/d3 ... d8) and after ">"
    (stride1/d3 ... d8), first queries (evaluation.hop_summary);
  - the plain dfs_term cfg/train_d1 ... d8: first-query exact match and token kinds (a control: a
    model without strides must keep its ordinary lookups under the restriction).
"""
import argparse
import json
import os

import torch
from torch import nn

from ..dataset_generation.vocab import TARGETS
from ..evaluate import load_checkpoint
from ..evaluation import evaluate_set, load_set


def edge_mask(tokens: torch.Tensor) -> torch.Tensor:
    """[B, 1, S, S] boolean: causal attention, except that a position of the edge list (after BOS,
    before the target list "T:"; arrow syntax, 3 tokens per edge) may attend only to BOS and to the
    earlier tokens of its own edge."""
    B, S = tokens.shape
    pos = torch.arange(S, device=tokens.device)
    causal = pos[None, :] <= pos[:, None]  # [q, k]
    is_t = tokens == TARGETS
    first_t = torch.where(is_t.any(1), is_t.float().argmax(1), torch.full((B,), S, device=tokens.device))  # [B]
    in_edges = (pos[None, :] >= 1) & (pos[None, :] < first_t[:, None])  # [B, S]
    edge_id = torch.where(in_edges, (pos[None, :] - 1) // 3, -1)  # [B, S]
    same = edge_id[:, :, None] == edge_id[:, None, :]  # [B, q, k]
    allowed = same | (pos[None, None, :] == 0) | ~in_edges[:, :, None]  # queries outside the edges: anything
    return (causal[None] & allowed)[:, None]


class Restricted(nn.Module):
    """The model with edge_mask (restrict=True) or plain causal attention; head() as the model's."""

    def __init__(self, model, restrict: bool):
        super().__init__()
        self.model, self.restrict = model, restrict

    def forward(self, tokens):
        return self.model(tokens, attn_mask=edge_mask(tokens) if self.restrict else None)

    def head(self, hidden):
        return self.model.head(hidden)


def node_accuracy(r: dict, step: str) -> dict:
    """{n, accuracy} of the token after `step` when it is a node, pooled over the set's depths."""
    e = [v["node"] for v in r.get("first_query_hops", {}).get(step, {}).values() if "node" in v]
    n = sum(x["n"] for x in e)
    return {"n": n, "accuracy": sum(x["n"] * x["accuracy"] for x in e) / n if n else float("nan")}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.diagnostics.edge_isolation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--stride_suite", default="looped_lm/data/eval_suite_stride")
    p.add_argument("--term_suite", default="looped_lm/data/eval_suite_term_dfs_term")
    p.add_argument("--no_stride", action="store_true", help="only the plain dfs_term control")
    p.add_argument("--depths", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8])
    p.add_argument("--num", type=int, default=200, help="samples per set")
    p.add_argument("--max_tokens", type=int, default=16384)
    p.add_argument("--out", default=None, help="default: <run dir>/eval/edge_isolation/<checkpoint>.json")
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model, ckpt, path = load_checkpoint(a.checkpoint, "cpu")
    out = {"checkpoint": path, "step": int(ckpt.get("step", -1)), "sets": {}}
    jobs = []
    if not a.no_stride:
        jobs += [(f"stride2/d{d}", a.stride_suite, ">2") for d in a.depths]
        jobs += [(f"stride1/d{d}", a.stride_suite, ">") for d in a.depths]
    jobs += [(f"cfg/train_d{d}", a.term_suite, None) for d in range(1, 9)]
    for name, suite, step in jobs:
        data = load_set(os.path.join(suite, name), a.num, a.max_tokens)
        entry = {}
        for restrict in (False, True):
            r = evaluate_set(Restricted(model, restrict), data, "cpu", amp=False)
            key = "restricted" if restrict else "full"
            entry[key] = {"first_query_exact_match": r["first_query_exact_match"],
                          "token_kinds": r.get("first_query_token_kinds", {})}
            if step is not None:
                entry[key]["node_after_step"] = node_accuracy(r, step)
        out["sets"][name] = entry
        line = f"{name:16s}"
        for key in ("full", "restricted"):
            e = entry[key]
            line += f"  {key}: exact {e['first_query_exact_match']:.3f}"
            if step is not None:
                line += f", node after {step} {e['node_after_step']['accuracy']:.3f} (n {e['node_after_step']['n']})"
        print(line, flush=True)
    dest = a.out or os.path.join(os.path.dirname(path), "eval", "edge_isolation",
                                 os.path.splitext(os.path.basename(path))[0] + ".json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
