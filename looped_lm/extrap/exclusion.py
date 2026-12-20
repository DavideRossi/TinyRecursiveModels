"""Stage B, exclusion: test 1 of docs/Bounded_Latent_Reasoning_plan.md (the reference: the sequence,
the pieces, the scoring and the criteria). The stage A walker stays frozen; only the pieces below train.

    python -m looped_lm.extrap.exclusion --walker checkpoints/extrap/blrA_s0 --arm main --seed 0 \
        --run_name blrB_main_s0 [--steps 5000]
    python -m looped_lm.extrap.exclusion --walker ... --arm main --bench_steps 200   (the step time, and the
        decision loss, keeping and switching on bench_samples per depth of seed 12345 at step 0 and at the
        last step; nothing written)
    python -m looped_lm.extrap.exclusion --report checkpoints/extrap/blrB_* [--checks checkpoints/extrap/blrB_main_s0]
    python -m looped_lm.extrap.exclusion --rescore RUN_DIR [RUN_DIR ...]   (score finished runs again from
        their final weights; result.json rewritten, the earlier one kept as result_scoring1.json)
    ... --pointer_hops 2   (the decision's pointer in two hops: Heads)
    ... --decision binary   (the decision a 2-way readout, keep or switch, from norm(o') (the control: from
        its own query input); cross-entropy on the observed outcome's label; switch means x's other child)

One sample: stage A's prompt (4 queries generated) cut after query 0's "?" (slot p0), so the graphs
are stage A's and the other queried components are distractors.
- The walk: the frozen walker at the "?" (frozen.frozen_readout, the hard handoff on its own argmax,
  ⊥ included), n_max = the walker's largest training count (10); the outcome by rule
  (walker.halt_outcome): success (stopped on a listed target), failure (⊥), unresolved (anything else).
- The outer position O (slot p0 + 1): a trainable embedding e_O (initialized as the "?" row) through
  the frozen prelude and core once, attending to slots 0 ... p0 at iteration 1 (the "?" too, never
  its walk) and to itself; o is its core output. Nothing reads O's keys and values.
- The step record: the walk's final-norm readouts h_1 ... h_stop (all n_max without a stop), plus one
  entry u(outcome), a learned embedding of success / failure / unresolved.
- The merge: f = the feedback head (one attention, query from [rms(o); u(outcome)], over the record);
  g = sigmoid(W_g [rms(o); f] + b_g); o' = o + g * W_f f. The record is then discarded.
- The decision (--decision pointer, the default): a pointer, its query W_q norm(o') over the prompt's edges, each keyed W_k [E(s); E(t)]
  (E the walker's frozen embedding), its value its destination: the decision is the destination
  with the most attention mass; the loss -log of the mass on the label's edges. The labels follow
  the observed outcome: c after success, the other child c' of x after failure; unresolved samples
  are out of the loss. --decision binary: a 2-way readout instead, keep or switch, from norm(o') (the
  control: its own query input), cross-entropy on the same labels; keep decides c, switch c'.
- After a switch, "Q: x try c' ?" is walked, isolated from query 0, O and everything after the target
  list, with query 0's position ids: computed as query 0 rerun with c' in place of c.
Arms: main (as above); flag (f = u(outcome), no feedback head); control (no O, no merge: the
pointer's query from norm([h_1 at the "?"; u(outcome)])).

Training: a fixed number of steps (5,000), no early stop; checks every check_interval steps on split
eval seed EVAL_SEED (check_samples per depth), logged only. The final weights are scored on split
eval seed score_seed (34567; read by neither the checks nor stage A's gate), score_samples per depth:
keeping (decision c, over observed successes), switching (decision c', over observed failures), the
unresolved, end to end (the final answer the true target: keep, the first walk's halting node; c',
the walk from c'; any other output, wrong), the rule pipeline (the same walks, keep on success,
switch on failure, unresolved wrong), the single walk from the right child, and the pointer's mass on
the edges leaving x (hops 2, on successes and failures: also hop 1's mass on the edge ending at c).
End to end compares the final answer with the true target, the end of the path child's chain
(follow). On failures, the report also gives the mass on x > c', on x > c and on every
other edge, and the decision's distribution over c, c' and neither, at the final checkpoint and
(--checks) at each check. The run passes if keeping and switching are >= 0.98 and end to end is within 0.02
of the rule pipeline. --report: per run, then per seed the flag arm against main (within 0.01 on each
of keeping, switching, end to end) and the control (reported), and the verdict of test 1: main passes
in every seed and the flag arm is within 0.01 in every seed.
"""
import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import ARROW, ASK, TARGETS
from ..model.layers import RMSNorm
from .cot import listed_targets
from .data import EVAL_SEED, StageStream, attention_mask, eval_set, isolation, n_range
from .frozen import frozen_readout, full_block, query_block, rms, walk_ids
from .grid import frozen_handoff, load_run
from .walker import FAILURE, SUCCESS, halt_outcome

ARMS = ("main", "flag", "control")
DECISIONS = ("pointer", "binary")
SCORE_SEED = 34567
STREAM_STAGE = 10          # StageStream stage: the training stream is stream 11 of split "train"
WALKER_STEPS = {"blrA_s0": 7500, "blrA_s1": 7500, "blrA_s2": 8000}  # the steps stage A's gate read
O_SUCCESS, O_FAILURE, O_UNRESOLVED = range(3)
LINE, FLAG_TOL, E2E_TOL = 0.98, 0.01, 0.02
EPS = 1e-9


@dataclasses.dataclass
class ExclusionConfig:
    walker: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    arm: str = "main"
    seed: int = 0
    walker_step: int = 0      # 0: WALKER_STEPS by the walker's directory name (any step if not listed)
    steps: int = 5000
    batch_size: int = 128
    lr: float = 1e-3
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    check_interval: int = 500
    check_samples: int = 1000
    score_samples: int = 2000
    score_seed: int = SCORE_SEED
    depths: str = "1,2,3,4"
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0
    bench_samples: int = 64   # the bench's probe: this many per depth of split eval seed EVAL_SEED
    pointer_hops: int = 1     # 2: the decision's pointer in two hops (Heads)
    decision: str = "pointer"  # pointer (a node, over the edges) | binary (keep or switch: Heads)
    eval_bs: int = 256

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def depth_list(self) -> list:
        return [int(x) for x in self.depths.split(",")]

    def validate(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if self.pointer_hops not in (1, 2):
            raise ValueError(f"pointer_hops must be 1 or 2, got {self.pointer_hops}")
        if self.decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}, got {self.decision!r}")
        if self.decision == "binary" and self.pointer_hops != 1:
            raise ValueError("pointer_hops applies to the pointer decision only")
        if not self.walker:
            raise ValueError("--walker is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.score_seed == EVAL_SEED:
            raise ValueError(f"score_seed must differ from the checks' seed {EVAL_SEED}")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval "
                             f"({self.check_interval})")


# ---------------------------------------------------------------- the walker and one sample's parts

def load_walker(path: str, device, expected_step: int = 0):
    """(model, train config, ExtrapData, n_max, step) of a stage A walker (ckpt_latest), frozen. The step
    must be the gated one (expected_step, else WALKER_STEPS by the directory name if listed)."""
    model, t, data, ck = load_run(path, "latest", device)
    if not t.get("proposal") or frozen_handoff(t) != "hard" or not t.get("absorbing_dead_end"):
        raise ValueError(f"{path}: a walker is a proposal run with the hard handoff and absorbing_dead_end")
    want = expected_step or WALKER_STEPS.get(os.path.basename(path.rstrip("/")))
    if want and ck.get("step") != want:
        raise ValueError(f"{path}: the walker is at step {ck.get('step')}, the gated one is {want}")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    d_train = max(int(x) for x in t["stages"].split(","))
    n_max = n_range(d_train, t["n_ratio"], t.get("n_offset", 0))[1]
    return model, t, data, n_max, ck.get("step")


def follow(src: torch.Tensor, dst: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """[B]: where the chain from start ends, following each node's one out-edge to a self-loop (a target,
    or ⊥ by "⊥ > ⊥")."""
    node = start
    for _ in range(src.shape[1] + 1):
        m = src == node[:, None]
        if not bool((m.sum(1) == 1).all()):
            raise ValueError("every node past x must have exactly one out-edge")
        nxt = (dst * m).sum(1)
        if torch.equal(nxt, node):
            return node
        node = nxt
    raise ValueError("a chain doesn't reach a self-loop")


def prepare(batch: dict, num_targets: int) -> dict:
    """Query 0 of an encoded proposal batch: the tokens up to its "?" (tok [B, p0 + 1]), x, c, the other
    child c' of x (from the edge list), the edges' sources and destinations [B, E], the listed targets,
    the proposed walk's terminal (t or ⊥) and side, the true target (the end of the path child's chain:
    the answer end to end), the depth."""
    tok, pos = batch["tokens"], batch["pos"]
    p0 = int(pos[0, 0])
    if not bool((pos[:, 0] == p0).all()):
        raise ValueError("query 0's '?' must be at the same slot in every sample (a fixed edge count)")
    tok = tok[:, :p0 + 1]
    t0 = int((tok[0] == TARGETS).int().argmax())
    if not bool((tok[:, t0] == TARGETS).all()) or (t0 - 1) % 3:
        raise ValueError("the target list must start at the same slot in every sample, after whole edges")
    if not bool((tok[:, 2:t0:3] == ARROW).all()):
        raise ValueError("the edge list must be 's > t' triples")
    src, dst = tok[:, 1:t0:3], tok[:, 3:t0:3]
    x, c = tok[:, p0 - 3], tok[:, p0 - 1]
    other_m = (src == x[:, None]) & (dst != c[:, None])
    if not bool((other_m.sum(1) == 1).all()) or not bool(((src == x[:, None]) & (dst == c[:, None])).any(1).all()):
        raise ValueError("x must have exactly two children, c among them")
    other = (dst * other_m).sum(1)
    true_success = batch["outcome"][:, 0].bool()
    return {"tok": tok, "p0": p0, "x": x, "c": c, "other": other, "src": src, "dst": dst,
            "targets": listed_targets(tok, num_targets), "terminal": batch["target"][:, 0],
            "true_success": true_success, "true_target": follow(src, dst, torch.where(true_success, c, other)),
            "depth": batch["depth"]}


@torch.no_grad()
def walk(model, tok: torch.Tensor, p0: int, n: int, isolate, keep: dict = None) -> tuple:
    """The frozen walker's own walk at slot p0 for n iterations: (decoded [B, n] (walk_ids, ⊥ included),
    the final-norm readouts h_1 ... h_n [B, n, W]). keep: receives the kept keys and values ("core",
    "coda") and, computed here, the prelude's ("prelude")."""
    wids = walk_ids(model.config.vocab_size, tok.device, True)
    dec, hs = [], []

    def readout(k, h):
        hs.append(h[:, 0])
        dec.append(wids[model.head(h[:, 0])[..., wids].float().argmax(-1)])
    mask = attention_mask(tok, isolate)
    pos = torch.full((len(tok), 1), p0, dtype=torch.long, device=tok.device)
    frozen_readout(model, tok, pos, n, readout, mask, "hard", None, keep=keep, dead_end=True)
    if keep is not None:
        e, cos, sin = model.inputs(tok)
        kv_pre = []
        for block in model.prelude:
            e, kv = full_block(block, e, cos, sin, mask)
            kv_pre.append(kv)
        keep["prelude"] = kv_pre
    return torch.stack(dec, 1), torch.stack(hs, 1)


def outcome_of(dec: torch.Tensor, targets: torch.Tensor) -> tuple:
    """(outcome [B] (O_SUCCESS, O_FAILURE, O_UNRESOLVED), halting node [B], stop [B]: walker.halt_outcome)."""
    out, node, stop = halt_outcome(dec, targets)
    three = torch.where(out == SUCCESS, O_SUCCESS, torch.where(out == FAILURE, O_FAILURE, O_UNRESOLVED))
    return three, node, stop


def outer_state(model, e_o: torch.Tensor, keep: dict, p0: int, B: int) -> torch.Tensor:
    """o [B, W]: the outer position (slot p0 + 1, embedding e_o [W]) through the frozen prelude and core
    once, attending to the kept iteration-1 keys and values of slots 0 ... p0 and to itself."""
    cos, sin = model.rotary(p0 + 2)
    cq, sq = cos[p0 + 1:p0 + 2], sin[p0 + 1:p0 + 2]
    ctx = torch.ones(B, 1, 1, p0 + 1, dtype=torch.bool, device=e_o.device)
    x = e_o.expand(B, 1, -1)
    for block, kv in zip(model.prelude, keep["prelude"]):
        x = query_block(block, x, cq, sq, kv, ctx)
    for block, kv in zip(model.core, keep["core"]):
        x = query_block(block, x, cq, sq, kv, ctx)
    return x[:, 0]


def record_mask(stop: torch.Tensor, n: int) -> torch.Tensor:
    """[B, n] bool: the record's hop entries, k = 1 ... stop (all n without a stop)."""
    k = torch.arange(1, n + 1, device=stop.device)[None]
    return (k <= stop[:, None]) | (stop[:, None] == 0)


def _unit(x: torch.Tensor) -> torch.Tensor:
    return (x.float() / rms(x)).to(torch.float32)


class Heads(nn.Module):
    """The trainable pieces of one arm (module docstring); width W. hops 2: the decision's pointer in two
    hops. Hop 1: a query from the arm's query input (o', or the control's [h_1; u]) over the edges, reading
    the attended edges' source embeddings (intended: the edge ending at c, so it reads x). Hop 2: the
    pointer, its query from [norm(query input); norm(hop 1's output)]; the decision is hop 2's.
    decision "binary": no pointer; a 2-way readout W_b norm(query input) + b_b, keep (0) or switch (1)."""

    def __init__(self, arm: str, width: int, e_init: torch.Tensor, eps: float = 1e-5, hops: int = 1,
                 decision: str = "pointer"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        if hops not in (1, 2):
            raise ValueError(f"hops must be 1 or 2, got {hops}")
        if decision not in DECISIONS or (decision == "binary" and hops != 1):
            raise ValueError(f"decision must be one of {DECISIONS} (binary with one hop), got {decision!r}, {hops}")
        self.arm, self.hops, self.decision, W = arm, hops, decision, width
        self.u = nn.Embedding(3, W)                       # success, failure, unresolved
        if arm != "control":
            self.e_o = nn.Parameter(e_init.detach().clone().float())
            self.gate = nn.Linear(2 * W, W)               # W_g, b_g
            self.w_f = nn.Linear(W, W, bias=False)
        if arm == "main":
            self.fb_norm = RMSNorm(W, eps)
            self.fb_q = nn.Linear(2 * W, W, bias=False)
            self.fb_k = nn.Linear(W, W, bias=False)
            self.fb_v = nn.Linear(W, W, bias=False)
        qin = 2 * W if arm == "control" else W
        if decision == "binary":
            self.bin_norm = RMSNorm(qin, eps)
            self.bin = nn.Linear(qin, 2)
        elif hops == 2:
            self.h1_norm = RMSNorm(qin, eps)
            self.h1_q = nn.Linear(qin, W, bias=False)
            self.h1_k = nn.Linear(2 * W, W, bias=False)
            self.r_norm = RMSNorm(W, eps)
        if decision == "pointer":
            self.q_norm = RMSNorm(qin, eps)
            self.q = nn.Linear(qin + (W if hops == 2 else 0), W, bias=False)
            self.k = nn.Linear(2 * W, W, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def feedback(self, o: torch.Tensor, u: torch.Tensor, hs: torch.Tensor, rmask: torch.Tensor) -> torch.Tensor:
        """f [B, W]: one attention, its query from [rms(o); u], over the record [h_1 ... h_n, u] (rmask:
        the valid hop entries)."""
        rec = torch.cat([self.fb_norm(hs.float()), u[:, None]], 1)                    # [B, n + 1, W]
        valid = torch.cat([rmask, torch.ones_like(rmask[:, :1])], 1)
        q = self.fb_q(torch.cat([_unit(o), u], -1))
        s = (self.fb_k(rec) @ q[..., None])[..., 0] / math.sqrt(q.shape[-1])
        a = s.masked_fill(~valid, float("-inf")).softmax(-1)
        return (a[..., None] * self.fb_v(rec)).sum(1)

    def merge(self, o: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """o' = o + g * W_f f, g = sigmoid(W_g [rms(o); f] + b_g)."""
        o = o.float()
        g = torch.sigmoid(self.gate(torch.cat([_unit(o), f], -1)))
        return o + g * self.w_f(f)

    def pointer(self, qin: torch.Tensor, edge_keys: torch.Tensor, read: torch.Tensor = None) -> torch.Tensor:
        """The attention [B, E] of the query W_q norm(qin) (hops 2: W_q [norm(qin); norm(read)], read hop 1's
        output) over the edges keyed W_k [E(s); E(t)]."""
        x = self.q_norm(qin.float())
        if read is not None:
            x = torch.cat([x, self.r_norm(read.float())], -1)
        q = self.q(x)
        s = (self.k(edge_keys) @ q[..., None])[..., 0] / math.sqrt(q.shape[-1])
        return s.softmax(-1)

    def binary(self, qin: torch.Tensor) -> torch.Tensor:
        """The binary decision's logits [B, 2] (keep, switch)."""
        return self.bin(self.bin_norm(qin.float()))

    def hop1(self, qin: torch.Tensor, edge_keys: torch.Tensor) -> torch.Tensor:
        """Hop 1's attention [B, E] (hops 2): the query W_q1 norm(qin) over the edges keyed W_k1 [E(s); E(t)]."""
        q = self.h1_q(self.h1_norm(qin.float()))
        s = (self.h1_k(edge_keys) @ q[..., None])[..., 0] / math.sqrt(q.shape[-1])
        return s.softmax(-1)


def read_sources(alpha: torch.Tensor, src: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    """[B, W]: the attention-weighted source embeddings of the edges (hop 1's output)."""
    return (alpha[..., None] * E[src]).sum(1)


def edge_keys(model, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """[B, E, 2W]: [E(s); E(t)] per edge, from the walker's frozen embedding."""
    E = model.embed.weight.detach().float()
    return torch.cat([E[src], E[dst]], -1)


def decide(alpha: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """[B]: the destination with the most attention mass (summed over the edges that end there)."""
    same = (dst[:, :, None] == dst[:, None, :]).to(alpha.dtype)                       # [B, E, E]
    mass = (same @ alpha[..., None])[..., 0]
    return dst.gather(1, mass.argmax(1, keepdim=True))[:, 0]


def forward(model, heads: Heads, prep: dict, n: int, isolate, amp: bool, outcome: torch.Tensor = None,
            gate_off: bool = False) -> dict:
    """The walk (no gradient), the outcome, then the arm's pieces: {alpha [B, E] (the decision's pointer),
    alpha1 (hop 1's, hops 2; else None), logits2 [B, 2] (the binary decision; else None; alpha then None),
    decision [B] (a node: binary, c on keep and c' on switch), label [B] (c after success, c' after
    failure), labelled [B], outcome [B], node [B], stop [B], o, o2 (o')}. outcome: overrides the walk's
    (tests).
    gate_off: g = 0, so o' = o (tests)."""
    tok, p0 = prep["tok"], prep["p0"]
    keep = {}
    dev = tok.device.type
    with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
        dec, hs = walk(model, tok, p0, n, isolate, keep)
    out3, node, stop = outcome_of(dec, prep["targets"])
    if outcome is not None:
        out3 = outcome
    u = heads.u(out3)
    o = o2 = None
    if heads.arm == "control":
        qin = torch.cat([hs[:, 0].float(), u], -1)
    else:
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
            o = outer_state(model, heads.e_o, keep, p0, len(tok))
        o = o.float()
        if heads.arm == "main":
            f = heads.feedback(o, u, hs, record_mask(stop, n))
        else:
            f = u
        o2 = o if gate_off else heads.merge(o, f)
        qin = o2
    label = torch.where(out3 == O_SUCCESS, prep["c"], prep["other"])
    base = {"label": label, "labelled": out3 != O_UNRESOLVED, "outcome": out3, "node": node, "stop": stop,
            "o": o, "o2": o2}
    if heads.decision == "binary":
        logits2 = heads.binary(qin)
        return dict(base, alpha=None, alpha1=None, logits2=logits2,
                    decision=torch.where(logits2.argmax(-1) == 1, prep["other"], prep["c"]))
    keys = edge_keys(model, prep["src"], prep["dst"])
    alpha1 = None
    if heads.hops == 2:
        alpha1 = heads.hop1(qin, keys)
        alpha = heads.pointer(qin, keys, read_sources(alpha1, prep["src"], model.embed.weight.detach().float()))
    else:
        alpha = heads.pointer(qin, keys)
    return dict(base, alpha=alpha, alpha1=alpha1, logits2=None, decision=decide(alpha, prep["dst"]))


def sample_nll(r: dict, prep: dict) -> torch.Tensor:
    """[B]: the pointer's -log mass on the label's edges, or the binary decision's cross-entropy (keep after
    success, switch after failure)."""
    if r.get("logits2") is not None:
        return F.cross_entropy(r["logits2"].float(), (r["outcome"] == O_FAILURE).long(), reduction="none")
    mass = (r["alpha"] * (prep["dst"] == r["label"][:, None])).sum(1)
    return -torch.log(mass.clamp(min=EPS))


def decision_loss(r: dict, prep: dict) -> torch.Tensor:
    """The mean sample_nll over the labelled samples (0 with none)."""
    nll = sample_nll(r, prep)
    m = r["labelled"].float()
    return (nll * m).sum() / m.sum().clamp(min=1)


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate_set(model, heads: Heads, batch: dict, n: int, isolate, num_targets: int, amp: bool, bs: int,
                 second: bool) -> dict:
    """Per sample, one depth's set: outcome, decision, c, other, x mass (the pointer's mass on the edges
    leaving x, on x > c' and x > c), hops 2: hop 1's mass on the edge ending at c; whether the first walk
    halted on the true target, and with second whether the walk from c' (query 0 rerun with c' in place
    of c) did."""
    was = heads.training
    heads.eval()
    rows = []
    for i in range(0, len(batch["tokens"]), bs):
        part = {k: v[i:i + bs].to(heads.u.weight.device) for k, v in batch.items() if torch.is_tensor(v)}
        prep = prepare(part, num_targets)
        r = forward(model, heads, prep, n, isolate, amp)
        a, src, dst = r["alpha"], prep["src"], prep["dst"]
        row = {"outcome": r["outcome"], "decision": r["decision"], "c": prep["c"], "other": prep["other"],
               "true_success": prep["true_success"], "depth": prep["depth"],
               "first_ok": (r["stop"] > 0) & (r["node"] == prep["true_target"]), "loss": sample_nll(r, prep)}
        if a is not None:
            from_x = src == prep["x"][:, None]
            row.update(x_mass=(a * from_x).sum(1), x_other_mass=(a * (from_x & (dst == prep["other"][:, None]))).sum(1),
                       x_c_mass=(a * (from_x & (dst == prep["c"][:, None]))).sum(1))
        else:
            row["p_switch"] = r["logits2"].float().softmax(-1)[:, 1]
        if r["alpha1"] is not None:
            row["hop1_c_mass"] = (r["alpha1"] * (dst == prep["c"][:, None])).sum(1)
        if second:
            tok2 = prep["tok"].clone()
            tok2[:, prep["p0"] - 1] = prep["other"]
            with torch.autocast(device_type=tok2.device.type, dtype=torch.bfloat16, enabled=amp):
                dec2, _ = walk(model, tok2, prep["p0"], n, isolate)
            _, node2, stop2 = outcome_of(dec2, prep["targets"])
            row["second_ok"] = (stop2 > 0) & (node2 == prep["true_target"])
        rows.append({k: v.cpu() for k, v in row.items()})
    heads.train(was)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def _rate(x: torch.Tensor):
    return float(x.float().mean()) if len(x) else None


def summarize(s: dict) -> dict:
    """The scores of a set of samples (evaluate_set's arrays, any selection)."""
    out3, dec, c, other = s["outcome"], s["decision"], s["c"], s["other"]
    suc, fail, unr = out3 == O_SUCCESS, out3 == O_FAILURE, out3 == O_UNRESOLVED
    keep, switch = dec == c, dec == other
    r = {"n": len(out3), "n_success": int(suc.sum()), "n_failure": int(fail.sum()), "n_unresolved": int(unr.sum()),
         "keeping": _rate(keep[suc]), "switching": _rate(switch[fail]),
         "neither_after_success": _rate(~keep[suc] & ~switch[suc]),
         "neither_after_failure": _rate(~keep[fail] & ~switch[fail]),
         "unresolved_rate": _rate(unr), "unresolved_keep": _rate(keep[unr]), "unresolved_switch": _rate(switch[unr]),
         "loss": _rate(s["loss"][~unr]),
         "x_mass": None if "x_mass" not in s else
         {side: {"from_x": _rate(s["x_mass"][m]), "x_other": _rate(s["x_other_mass"][m]),
                 "x_c": _rate(s["x_c_mass"][m])} for side, m in (("failure", fail), ("success", suc))}}
    if "p_switch" in s:
        r["p_switch"] = {side: _rate(s["p_switch"][m]) for side, m in (("failure", fail), ("success", suc))}
    if "hop1_c_mass" in s:
        r["hop1"] = {side: {"to_c": _rate(s["hop1_c_mass"][m])} for side, m in (("failure", fail), ("success", suc))}
    if "second_ok" in s:
        first, second = s["first_ok"], s["second_ok"]
        r["end_to_end"] = _rate(torch.where(keep, first, torch.where(switch, second, torch.zeros_like(first))))
        r["rule"] = _rate(torch.where(suc, first, torch.where(fail, second, torch.zeros_like(first))))
        r["single_walk"] = _rate(torch.where(s["true_success"], first, second))
    return r


def score(model, heads: Heads, data, depths, samples: int, seed: int, n: int, isolate, amp: bool, bs: int,
          second: bool) -> dict:
    """{"depths": {h: summarize}, "pooled": summarize over the depths}."""
    per = {h: evaluate_set(model, heads, eval_set(data, h, samples, seed), n, isolate, data.num_targets, amp, bs,
                           second) for h in depths}
    pooled = {k: torch.cat([p[k] for p in per.values()]) for k in next(iter(per.values()))}
    return {"seed": seed, "samples": samples, "depths": {str(h): summarize(p) for h, p in per.items()},
            "pooled": summarize(pooled)}


def run_case(pooled: dict) -> dict:
    """The run's own criteria: keeping and switching >= LINE, end to end within E2E_TOL of the rule."""
    fails = []
    for k in ("keeping", "switching"):
        if pooled[k] is None or pooled[k] < LINE - EPS:
            fails.append(k)
    if pooled.get("end_to_end") is not None and pooled["end_to_end"] < pooled["rule"] - E2E_TOL - EPS:
        fails.append("end_to_end")
    return {"case": "fail" if fails else "pass", "failing": fails}


# ---------------------------------------------------------------- training

def lr_at(step: int, cfg: ExclusionConfig) -> float:
    return cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)


def param_groups(heads: Heads, weight_decay: float) -> list:
    decay = [p for name, p in heads.named_parameters() if p.ndim >= 2 and not name.startswith("u.")]
    rest = [p for name, p in heads.named_parameters() if not (p.ndim >= 2 and not name.startswith("u."))]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}]


def train(cfg: ExclusionConfig, stop_after: int = None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after: save and return at this step
    (an interruption, in tests)."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    isolate = isolation(t)
    torch.manual_seed(cfg.seed)
    heads = Heads(cfg.arm, model.config.width, model.embed.weight[ASK], hops=cfg.pointer_hops,
                  decision=cfg.decision).to(device)
    opt = torch.optim.AdamW(param_groups(heads, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    num_params = sum(p.numel() for p in heads.parameters())
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    if not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            heads.load_state_dict(ck["heads"])
            opt.load_state_dict(ck["optimizer"])
            step = ck["step"]
            print(f"resumed {cfg.run_dir} at step {step}", flush=True)
        else:
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"exclusion": dataclasses.asdict(cfg), "walker_step": wstep, "n_max": n,
                           "num_params": num_params}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: arm {cfg.arm}, decision {cfg.decision}, pointer hops {cfg.pointer_hops}, "
          f"{num_params:,} trainable "
          f"parameters; walker {cfg.walker} "
          f"(step {wstep}, frozen), n_max {n}", flush=True)
    depths = cfg.depth_list()
    sets = {} if bench else {h: eval_set(data, h, cfg.check_samples) for h in depths}

    def save():
        if bench:
            return
        ck = {"heads": heads.state_dict(), "optimizer": opt.state_dict(), "step": step,
              "config": dataclasses.asdict(cfg), "walker_step": wstep}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    def probe():
        """The bench's check that the decision learns: loss, keeping and switching on a small set."""
        p = score(model, heads, data, depths, cfg.bench_samples, EVAL_SEED, n, isolate, amp, cfg.eval_bs, False)["pooled"]
        print(f"bench check at step {step} ({p['n']} samples, split eval seed {EVAL_SEED}): decision loss "
              f"{_f(p['loss'])}, keeping {_f(p['keeping'])} ({p['n_success']}), switching {_f(p['switching'])} "
              f"({p['n_failure']}), unresolved {p['n_unresolved']}", flush=True)

    if bench:
        probe()
    loader = DataLoader(StageStream(data, max(depths), cfg.seed, STREAM_STAGE, cfg.batch_size, step),
                        batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses, accs, times = [], [], []
    heads.train()
    total = cfg.bench_steps if bench else cfg.steps
    while step < total:
        t0 = time.time()
        batch = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        prep = prepare(batch, data.num_targets)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        r = forward(model, heads, prep, n, isolate, amp)
        loss = decision_loss(r, prep)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        losses.append(loss.item())
        accs.append(_rate((r["decision"] == r["label"])[r["labelled"]]) or 0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": statistics.mean(losses), "train/acc": statistics.mean(accs),
                 "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses, accs, times = [], [], []
        if step % cfg.check_interval == 0:
            c = score(model, heads, data, depths, cfg.check_samples, EVAL_SEED, n, isolate, amp, cfg.eval_bs, False)
            p = c["pooled"]
            log({"step": step, "check": c})
            xm = p["x_mass"]["failure"] if p["x_mass"] else {"from_x": None, "x_other": None}
            print(f"step {step}: check keeping {_f(p['keeping'])} switching {_f(p['switching'])} "
                  f"(unresolved {_f(p['unresolved_rate'])}; failure mass on x's edges {_f(xm['from_x'])}, "
                  f"x > c' {_f(xm['x_other'])}) ["
                  + " ".join(f"h{h} {_f(d['keeping'], 2)}/{_f(d['switching'], 2)}" for h, d in c["depths"].items())
                  + "]", flush=True)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        probe()
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {step} steps, arm {cfg.arm}, median step {ms:.1f} ms over the last {len(half)}; batch "
              f"{cfg.batch_size}, {prep['tok'].numel():,} tokens", flush=True)
        return {"step_ms": ms}
    save()
    s = score(model, heads, data, depths, cfg.score_samples, cfg.score_seed, n, isolate, amp, cfg.eval_bs, True)
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        checks = [json.loads(line) for line in f if '"check"' in line]
    res = {"run": cfg.run_name, "arm": cfg.arm, "seed": cfg.seed, "pointer_hops": cfg.pointer_hops,
           "decision": cfg.decision,
           "walker": cfg.walker, "walker_step": wstep,
           "status": "completed", "end_step": step, "num_params": num_params, "n_max": n,
           "last_check": checks[-1]["check"]["pooled"] if checks else None, "score": s, **run_case(s["pooled"])}
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the report

def _f(x, nd=3):
    """x to nd decimals, "–" for None; a value that rounds to zero prints unsigned (never "-0.000")."""
    if x is None:
        return "–"
    x = round(x, nd)
    return f"{0.0 if x == 0 else x:.{nd}f}"


def failures(d: dict) -> dict:
    """On a summary's failure samples: the pointer's mass on x > c', on x > c and on every other edge, and
    the decision's distribution over c, c' and neither (None without failures)."""
    sw, ne = d["switching"], d["neither_after_failure"]
    if not d["n_failure"] or sw is None:
        return {"n": d["n_failure"], "mass": None, "decision": None}
    xm = d["x_mass"]["failure"] if d.get("x_mass") else None
    mass = None if xm is None else {"x > c'": xm["x_other"], "x > c": xm["x_c"], "else": max(0.0, 1 - xm["from_x"])}
    return {"n": d["n_failure"], "mass": mass, "decision": {"c": max(0.0, 1 - sw - ne), "c'": sw, "neither": ne}}


def print_failures(rows: list, label: str) -> None:
    """rows: (label value, summary) pairs; one line each (failures)."""
    print(f"| {label} | failures | mass: x > c' / x > c / else | decision: c / c' / neither |")
    print("|---|---|---|---|")
    for key, d in rows:
        f = failures(d)
        m = " / ".join(_f(v) for v in f["mass"].values()) if f["mass"] else "–"
        c = " / ".join(_f(v) for v in f["decision"].values()) if f["decision"] else "–"
        print(f"| {key} | {f['n']} | {m} | {c} |")


def print_checks(run_dir: str) -> None:
    """The failure breakdown at every check of a run (metrics.jsonl: split eval seed EVAL_SEED)."""
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        print(f"{run_dir}: no metrics.jsonl\n")
        return
    with open(path) as f:
        checks = [json.loads(line) for line in f if '"check"' in line]
    print(f"### {os.path.basename(run_dir.rstrip('/'))}: failures at each check (split eval seed {EVAL_SEED}, "
          f"pooled over the depths)\n")
    print_failures([(c["step"], c["check"]["pooled"]) for c in checks], "step")
    print()


def print_run(r: dict) -> None:
    s = r["score"]
    print(f"## {r['run']} (arm {r['arm']}, seed {r['seed']}, decision {r.get('decision', 'pointer')}"
          f"{', pointer hops 2' if r.get('pointer_hops', 1) == 2 else ''}; walker "
          f"{os.path.basename(r['walker'].rstrip('/'))} at step {r['walker_step']}; step {r['end_step']}; "
          f"{r['num_params']:,} trainable parameters; split eval seed {s['seed']}, {s['samples']} per depth"
          f"{'; rescored: ' + r['rescored'] if r.get('rescored') else ''})\n")
    print("| h | n | success / failure / unresolved | keeping | switching | end to end | rule | single walk | "
          "failure: mass on x's edges (x > c', x > c) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for h, d in list(s["depths"].items()) + [("all", s["pooled"])]:
        xm = d["x_mass"]["failure"] if d.get("x_mass") else {"from_x": None, "x_other": None, "x_c": None}
        print(f"| {h} | {d['n']} | {d['n_success']} / {d['n_failure']} / {d['n_unresolved']} | {_f(d['keeping'])} | "
              f"{_f(d['switching'])} | {_f(d.get('end_to_end'))} | {_f(d.get('rule'))} | {_f(d.get('single_walk'))} | "
              f"{_f(xm['from_x'])} ({_f(xm['x_other'])}, {_f(xm['x_c'])}) |")
    p = s["pooled"]
    if p.get("p_switch"):
        print(f"\n- the binary decision's mean probability of switching: {_f(p['p_switch']['success'])} after success, "
              f"{_f(p['p_switch']['failure'])} after failure")
    print(f"\n- neither c nor c': {_f(p['neither_after_success'])} after success, {_f(p['neither_after_failure'])} "
          f"after failure; unresolved {p['n_unresolved']} (kept {_f(p['unresolved_keep'])}, switched "
          f"{_f(p['unresolved_switch'])})")
    print(f"- the run (keeping and switching >= {LINE}, end to end within {E2E_TOL} of the rule): **{r['case']}**"
          + (f" ({', '.join(r['failing'])})" if r["failing"] else "") + "\n")
    print("failures, the final checkpoint:\n")
    print_failures(list(s["depths"].items()) + [("all", s["pooled"])], "h")
    print()
    if "hop1" in s["pooled"]:
        print("the two hops, the final checkpoint: hop 1's mass on the edge ending at c; hop 2's on x > c', x > c "
              "and every other edge\n")
        print("| h | side | n | hop 1: edge ending at c | hop 2: x > c' / x > c / else |")
        print("|---|---|---|---|---|")
        for h, d in list(s["depths"].items()) + [("all", s["pooled"])]:
            for side in ("success", "failure"):
                xm = d["x_mass"][side]
                rest = None if xm["from_x"] is None else 1 - xm["from_x"]
                print(f"| {h} | {side} | {d['n_' + side]} | {_f(d['hop1'][side]['to_c'])} | "
                      f"{_f(xm['x_other'])} / {_f(xm['x_c'])} / {_f(rest)} |")
        print()


def compare(runs: list) -> dict:
    """Per seed: main's case, the flag and control arms' differences from main (keeping, switching,
    end to end), the flag within FLAG_TOL; the verdict of test 1."""
    if len({(r.get("pointer_hops", 1), r.get("decision", "pointer")) for r in runs}) > 1:
        raise ValueError("compare one attempt at a time: these runs differ in pointer_hops or decision")
    by = {}
    for r in runs:
        by.setdefault(r["seed"], {})[r["arm"]] = r
    keys = ("keeping", "switching", "end_to_end")
    seeds = {}
    for seed, arms in sorted(by.items()):
        e = {"main": arms["main"]["case"] if "main" in arms else None}
        for arm in ("flag", "control"):
            if arm in arms and "main" in arms:
                m, a = arms["main"]["score"]["pooled"], arms[arm]["score"]["pooled"]
                diff = {k: (a[k] - m[k]) if a.get(k) is not None and m.get(k) is not None else None for k in keys}
                e[arm] = {"diff": diff, "within": all(v is not None and abs(v) <= FLAG_TOL + EPS for v in diff.values())}
        seeds[seed] = e
    complete = all(e["main"] is not None and "flag" in e for e in seeds.values()) and len(seeds) > 0
    holds = complete and all(e["main"] == "pass" and e["flag"]["within"] for e in seeds.values())
    return {"seeds": seeds, "complete": complete,
            "verdict": "holds" if holds else ("doesn't hold" if complete else "incomplete"),
            "main_passed": sum(e["main"] == "pass" for e in seeds.values()),
            "flag_within": sum(bool(e.get("flag", {}).get("within")) for e in seeds.values())}


def report(run_dirs: list) -> dict:
    runs = []
    for d in run_dirs:
        path = os.path.join(d, "result.json")
        if not os.path.exists(path):
            print(f"{d}: no result.json\n")
            continue
        with open(path) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: (r["seed"], ARMS.index(r["arm"])))
    for r in runs:
        print_run(r)
    c = compare(runs)
    print(f"against main, per seed (arm − main; the flag within {FLAG_TOL} gated, the control reported)\n")
    print("| seed | main | flag: keeping / switching / end to end | within | control: keeping / switching / "
          "end to end | within |")
    print("|---|---|---|---|---|---|")
    for seed, e in c["seeds"].items():
        cells = []
        for arm in ("flag", "control"):
            x = e.get(arm)
            cells += (["–", "–"] if x is None else
                      [" / ".join(_f(x["diff"][k]) for k in ("keeping", "switching", "end_to_end")),
                       "yes" if x["within"] else "no"])
        print(f"| {seed} | {e['main'] or '–'} | " + " | ".join(cells) + " |")
    print(f"\n**Test 1: {c['verdict']}** (main passes in {c['main_passed']} of {len(c['seeds'])} seeds; the flag arm "
          f"within {FLAG_TOL} in {c['flag_within']})")
    return c


def rescore(run_dir: str, device="cuda", bs: int = 256) -> dict:
    """Score a finished run again from its final weights (ckpt_latest.pt) on its own score seed, with the
    end-to-end columns against the true target; the earlier result.json is kept as result_scoring1.json."""
    path = os.path.join(run_dir, "result.json")
    with open(path) as f:
        res = json.load(f)
    device = torch.device(device if str(device) != "cuda" or torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(run_dir, "ckpt_latest.pt"), map_location=device, weights_only=False)
    names = {f.name for f in dataclasses.fields(ExclusionConfig)}
    cfg = ExclusionConfig(**{k: v for k, v in ck["config"].items() if k in names})
    if ck["step"] != res["end_step"]:
        raise ValueError(f"{run_dir}: ckpt_latest is at step {ck['step']}, the result at {res['end_step']}")
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    heads = Heads(cfg.arm, model.config.width, model.embed.weight[ASK], hops=cfg.pointer_hops,
                  decision=cfg.decision).to(device)
    heads.load_state_dict(ck["heads"])
    s = score(model, heads, data, cfg.depth_list(), cfg.score_samples, cfg.score_seed, n, isolation(t),
              device.type == "cuda", bs, True)
    keep = os.path.join(run_dir, "result_scoring1.json")
    if not os.path.exists(keep):
        with open(keep, "w") as f:
            json.dump(res, f, indent=1)
    res.update(score=s, rescored="true targets", **run_case(s["pooled"]))
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.exclusion", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", metavar="RUN_DIR")
    p.add_argument("--rescore", nargs="+", metavar="RUN_DIR",
                   help="score finished runs again from their final weights (true targets end to end)")
    p.add_argument("--checks", nargs="*", default=[], metavar="RUN_DIR",
                   help="with --report: also the failure breakdown at each check of these runs")
    for f in dataclasses.fields(ExclusionConfig):
        p.add_argument(f"--{f.name}", type=f.type if f.type in (int, float) else str, default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.rescore:
        for d in a.rescore:
            rescore(d, a.device, a.eval_bs)
        return 0
    if a.report:
        report(a.report)
        for d in a.checks:
            print()
            print_checks(d)
        return 0
    cfg = ExclusionConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(ExclusionConfig)})
    train(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
