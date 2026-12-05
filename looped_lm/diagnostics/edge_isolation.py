"""Edge isolation: does a model precompose pointers while reading the prompt? CPU, no training.

    python -m looped_lm.diagnostics.edge_isolation CHECKPOINT [--stride_suite looped_lm/data/eval_suite_stride]
        [--term_suite looped_lm/data/eval_suite_term_dfs_term] [--no_stride] [--modes full isolated]
        [--num 200] [--out FILE.json]

Attention modes:
  full      causal attention (the model as trained);
  edges     every position of the edge list attends only to BOS and the earlier tokens of its own
            edge (src, >, dst; arrow syntax);
  isolated  edges, and also every position of the target list (T: and the targets) attends only to
            BOS and the earlier positions of the target list.
In every mode the queries and the answers keep full causal attention. With the prompt isolated,
nothing can be composed across edges (or along a chain in the target list) before the queries: a
model that stores composed pointers in the prompt loses them, while a single lookup at the query
(a node and its successor share an edge) survives. Reported per mode:
  - strided sets (unless --no_stride): node accuracy after ">2" (stride2/d3 ... d8; also split by
    whether the 2-hop node is a target, i.e. in the sample's target list) and after ">"
    (stride1/d3 ... d8), first queries;
  - the plain dfs_term cfg/train_d1 ... d8: first-query exact match and token kinds (a control: a
    model without strides must keep its ordinary lookups when the prompt is isolated).
"""
import argparse
import json
import os

import torch
from torch import nn

from ..dataset_generation.vocab import ARROW, QUERY, TARGETS, VOCAB
from ..evaluate import load_checkpoint
from ..evaluation import evaluate_set, load_set
from ..objective import to_device

MODES = ("full", "edges", "isolated")


def _first(tokens: torch.Tensor, token: int) -> torch.Tensor:
    """[B]: the position of the first `token` in each row (the length if none)."""
    hit = tokens == token
    return torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(hit[:, 0], tokens.shape[1], dtype=torch.long))


def prompt_mask(tokens: torch.Tensor, isolate_targets: bool = True) -> torch.Tensor:
    """[B, 1, S, S] boolean: causal attention, except that a position of the edge list (after BOS,
    before "T:"; 3 tokens per edge) may attend only to BOS and the earlier tokens of its own edge,
    and (isolate_targets) a position of the target list ("T:" up to the first "Q:") only to BOS and
    the earlier positions of the target list. Arrow syntax, target list after the edges."""
    B, S = tokens.shape
    pos = torch.arange(S, device=tokens.device)
    causal = pos[None, :] <= pos[:, None]  # [q, k]
    t0, q0 = _first(tokens, TARGETS), _first(tokens, QUERY)
    in_edges = (pos[None, :] >= 1) & (pos[None, :] < t0[:, None])  # [B, S]
    in_targets = (pos[None, :] >= t0[:, None]) & (pos[None, :] < q0[:, None])
    edge_id = torch.where(in_edges, (pos[None, :] - 1) // 3, -1)
    bos = pos[None, None, :] == 0
    same_edge = (edge_id[:, :, None] == edge_id[:, None, :]) & in_edges[:, None, :]
    allowed = torch.where(in_edges[:, :, None], same_edge | bos, torch.ones_like(same_edge))
    if isolate_targets:
        allowed = torch.where(in_targets[:, :, None], in_targets[:, None, :] | bos, allowed)
    return (causal[None] & allowed)[:, None]


def edge_mask(tokens: torch.Tensor) -> torch.Tensor:
    """prompt_mask with the edges only (the target list keeps causal attention)."""
    return prompt_mask(tokens, isolate_targets=False)


class Restricted(nn.Module):
    """The model with attention mode `mode` (MODES); head() as the model's."""

    def __init__(self, model, mode: str):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.model, self.mode = model, mode

    def forward(self, tokens):
        if self.mode == "full":
            return self.model(tokens)
        return self.model(tokens, attn_mask=prompt_mask(tokens, isolate_targets=self.mode == "isolated"))

    def head(self, hidden):
        return self.model.head(hidden)


def node_accuracy(r: dict, step: str) -> dict:
    """{n, accuracy} of the token after `step` when it is a node, pooled over the set's depths."""
    e = [v["node"] for v in r.get("first_query_hops", {}).get(step, {}).values() if "node" in v]
    n = sum(x["n"] for x in e)
    return {"n": n, "accuracy": sum(x["n"] * x["accuracy"] for x in e) / n if n else float("nan")}


@torch.no_grad()
def two_hop_by_target(wrapped, data: dict) -> dict:
    """Node accuracy after ">2" (first queries), split by whether the 2-hop node is in the sample's
    target list ("target" / "not_target"), and by whether it is inside its branch, i.e. its
    successor is a node, not ⊥ or ★ ("inside_branch" / "branch_end"); each {n, accuracy}. A node
    inside the branch is never a target, so nothing in the target list can help predict it."""
    wrapped.eval()
    cnt = {"target": [0, 0], "not_target": [0, 0], "inside_branch": [0, 0], "branch_end": [0, 0]}
    for batch in data["batches"]:
        b = to_device(batch, "cpu")
        tok = b["tokens"]
        m = (b["hop_k"] == 2) & (b["hop_given"] == 1) & (b["hop_kind"] == 1) & (b["query_index"] == 0)
        rows, pos = m.nonzero(as_tuple=True)
        if not len(rows):
            continue
        pred = wrapped.head(wrapped(tok)[rows, pos - 1]).argmax(-1)
        ok = (pred == tok[rows, pos]).tolist()
        t0, q0 = _first(tok, TARGETS), _first(tok, QUERY)
        succ = {}
        for r, t, good in zip(rows.tolist(), pos.tolist(), ok):
            if r not in succ:  # the successor of every edge source, from the edge list
                row = tok[r, :int(t0[r])].tolist()
                succ[r] = {row[i - 1]: row[i + 1] for i in range(1, len(row) - 1) if row[i] == ARROW}
            node = int(tok[r, t])
            listed = node in set(tok[r, int(t0[r]) + 1:int(q0[r])].tolist())
            inside = VOCAB.is_node(succ[r].get(node, -1))
            for key in ("target" if listed else "not_target", "inside_branch" if inside else "branch_end"):
                cnt[key][0] += 1
                cnt[key][1] += int(good)
    return {k: {"n": n, "accuracy": c / n if n else float("nan")} for k, (n, c) in cnt.items()}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.diagnostics.edge_isolation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--stride_suite", default="looped_lm/data/eval_suite_stride")
    p.add_argument("--term_suite", default="looped_lm/data/eval_suite_term_dfs_term")
    p.add_argument("--no_stride", action="store_true", help="only the plain dfs_term control")
    p.add_argument("--modes", nargs="+", choices=MODES, default=["full", "isolated"])
    p.add_argument("--depths", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8])
    p.add_argument("--num", type=int, default=200, help="samples per set")
    p.add_argument("--max_tokens", type=int, default=16384)
    p.add_argument("--out", default=None, help="default: <run dir>/eval/edge_isolation/<checkpoint>.json")
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model, ckpt, path = load_checkpoint(a.checkpoint, "cpu")
    out = {"checkpoint": path, "step": int(ckpt.get("step", -1)), "modes": a.modes, "sets": {}}
    jobs = []
    if not a.no_stride:
        jobs += [(f"stride2/d{d}", a.stride_suite, ">2") for d in a.depths]
        jobs += [(f"stride1/d{d}", a.stride_suite, ">") for d in a.depths]
    jobs += [(f"cfg/train_d{d}", a.term_suite, None) for d in range(1, 9)]
    for name, suite, step in jobs:
        data = load_set(os.path.join(suite, name), a.num, a.max_tokens)
        entry, line = {}, f"{name:16s}"
        for mode in a.modes:
            w = Restricted(model, mode)
            r = evaluate_set(w, data, "cpu", amp=False)
            e = {"first_query_exact_match": r["first_query_exact_match"],
                 "token_kinds": r.get("first_query_token_kinds", {})}
            line += f"  {mode}: exact {e['first_query_exact_match']:.3f}"
            if step is not None:
                e["node_after_step"] = node_accuracy(r, step)
                line += f", node after {step} {e['node_after_step']['accuracy']:.3f} (n {e['node_after_step']['n']})"
            if step == ">2":
                e["two_hop_by_target"] = two_hop_by_target(w, data)
                tt = e["two_hop_by_target"]
                line += (f" [target {tt['target']['accuracy']:.3f} n {tt['target']['n']}, "
                         f"other {tt['not_target']['accuracy']:.3f} n {tt['not_target']['n']}; "
                         f"inside {tt['inside_branch']['accuracy']:.3f} n {tt['inside_branch']['n']}]")
            entry[mode] = e
        out["sets"][name] = entry
        print(line, flush=True)
    # The cleanest test: 2-hop nodes inside the branch (never targets) at d >= 5, pooled
    pooled = {}
    for mode in a.modes:
        n = c = 0
        for name, entry in out["sets"].items():
            if name.startswith("stride2/d") and int(name.split("/d")[1]) >= 5:
                x = entry[mode]["two_hop_by_target"]["inside_branch"]
                n, c = n + x["n"], c + x["n"] * (x["accuracy"] if x["n"] else 0)
        pooled[mode] = {"n": n, "accuracy": c / n if n else float("nan")}
    if not a.no_stride:
        out["two_hop_inside_branch_d5plus"] = pooled
        print("2-hop nodes inside the branch, d >= 5: " +
              ", ".join(f"{m} {v['accuracy']:.3f} (n {v['n']})" for m, v in pooled.items()), flush=True)
    dest = a.out or os.path.join(os.path.dirname(path), "eval", "edge_isolation",
                                 os.path.splitext(os.path.basename(path))[0] + ".json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
