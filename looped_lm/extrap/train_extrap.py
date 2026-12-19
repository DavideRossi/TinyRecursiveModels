"""Train a looped model on graph reachability with a random iteration count per step (README.md).

    python -m looped_lm.extrap.train_extrap --preset pilot --run_name pilot_s0 --seed 0
    python -m looped_lm.extrap.train_extrap --preset main --run_name main_s0 --seed 0 [--bptt truncated:4]
    python -m looped_lm.extrap.train_extrap --preset pilot --bench_steps 200     (step time only, nothing written)
    python -m looped_lm.extrap.train_extrap --preset pilot --run_name pilot_p1_s0 --seed 0 \
        --init_from checkpoints/looped_lm/extrap_p1_s0/ckpt_latest.pt   (model weights of a phase 1 run)
    ... --n_offset 1 --self_loops true --edge_isolation true    (counts D_s + 1 ... 2 D_s + 1; "t > t" on
        every target; edge-list positions attend only within their own edge, in training and evaluation)
    ... --walk_supervision true    (also a loss after every iteration: the current node of each query's path)
    ... --answer_format path_sep   (chain of thought, cot.py: the plain stack at n = 1 writes a_1 > ... > t;
        the loss on every answer token; the check: first-query answer accuracy by greedy decoding)
    ... --frozen_context true --handoff latent|soft|hard   (frozen.py: from iteration 2 on only the query
        positions iterate, over the context computed once; the query hands on its state, a soft mix of
        node embeddings, or one node embedding; training, checks and grid alike)
    ... --handoff hard --teacher_forcing false   (the hard handoff on its own argmax in training too,
        no gradient to earlier iterations through the discrete index; the embedding row still trains)
    ... --handoff soft --eval_snap 0.1   (the checks and the grid hand over the snapped support: the even
        mix of the nodes at probability >= 0.1, frozen.snap_support; training unchanged; the grid keeps
        the own soft handoff's numbers too)
    ... --proposal true --absorbing_dead_end true --branching 2 --dead_end_terminals true --self_loops true
        --frozen_context true --handoff hard --walk_supervision true --n_offset 2
        (docs/Bounded_Latent_Reasoning_plan.md, stage A: each query "Q: x try c ?" names a child c of x,
        the walk runs from c to the target or to ⊥, which "⊥ > ⊥" holds; the depth is the walk depth from
        c; the hard handoff decodes to ⊥ too; halting and the gate: walker.py)

Curriculum: stages of maximum depth D_s (--stages, e.g. 1,2,3,4); in a stage each sample's depth
is uniform over 1 ... D_s, and each step's iteration count n uniform over D_s + n_offset ...
round(n_ratio * D_s) + n_offset (data.n_for_step; n_offset 0 by default). The loss is the cross-entropy of every query's answer, read after the last
iteration. Every check_interval steps of a stage, the check: first-query accuracy on the held-out
set of every depth 1 ... D_s (check_samples each), read after every iteration; the stage passes
when every depth is at >= threshold at every training count of the stage (the lowest over depths
and counts). A stage that hasn't passed after stage_steps steps fails the run. --stage_budget
true: a fixed budget instead, every stage runs exactly stage_steps steps (a multiple of
check_interval); the checks are logged and don't gate; at the budget's end the stage ends (reason
"budget", with whether its last check reached the threshold) and the next begins; the run completes
after the last. --extend_steps N (with stage_budget): a completed run resumed from its checkpoint
(weights, optimizer, step, data stream) with its last stage's budget extended by N steps in all
(N is the total: a run extended by 12000 is extended again by 24000, not 12000); its
result.json and grid.json are kept as result_step<S>.json and grid_step<S>.json (S: the step it
had completed at), and the last stage's checkpoint ckpt_stage<K>.pt copied to ckpt_step<S>.pt. A run whose
last stage passed at the threshold (no stage_budget) is extended the same way by a fixed N steps from
the step it completed at (a multiple of check_interval; no early stop; the stage then ends with reason
"extended" and whether its last check reached the threshold); a run of either kind is extended only
under the setting it was trained with. The model is the
looped LM with linear injection (prelude 1, core 2, coda 1 by default), its n_loops set to the
largest training count. --bptt full: gradients through every iteration; truncated:k: through the
last k only. --edge_isolation true: every attention layer (prelude, core at every iteration, coda)
lets an edge-list position attend only to BOS and the earlier tokens of its own edge, so nothing
is composed across edges; the target list and the queries attend to everything before them. The
check, the grid and the diagnostics use the same mask. --walk_supervision true: the coda and head
also read every query's position after every iteration k, with the current node of its path as
target (k = 1: x; k = 2: a_1; ...; k >= d + 1: the target); the loss is (1 - walk_weight) the final
answer's + walk_weight the mean of the n per-iteration losses (walk_loss). The check and the grid
record this current-node accuracy in any case. --graded_alpha lo,hi (walk_target frontier, branching
2): graded handoff training (README "Graded handoff training"); each query of each sample draws
alpha ~ U[lo, hi] (a pure function of seed and step: data.alpha_for_step), and at every hop whose
frontier has two nodes the teacher hands over alpha on the path node and 1 - alpha on the dead end's,
the per-iteration targets weighted the same from F_2 on (frozen.frontier_weights). --save_steps
S1,S2,...: the weights also kept at these steps, as ckpt_step<S>.pt (alpha_sweep --ckpt stepS).

Each check row of metrics.jsonl (and the job's log) holds the first-query accuracy of every depth
at every readout count n = 1 ... the stage's largest training count, below its training counts too
(check/acc), so that a stalled stage shows whether the lookup hasn't formed (n = 1 at chance) or
holding breaks it (n = 1 up, larger n down). The run directory holds config.json, metrics.jsonl
(training logs and the check rows), ckpt_latest.pt (resumed when the run is started again), ckpt_stage<k>.pt
(the weights when stage k passed), ckpt_step<S>.pt (--save_steps), and at the end result.json (status completed | failed, the
stage log) and grid.json (the (d, n) grid, grid.py), unless --grid false. A run with result.json
is done and not restarted.
"""
import argparse
import dataclasses
import json
import os
import shutil
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..model import LoopedLM, ModelConfig
from ..model.layers import Block
from ..train import _add_fields, param_groups
from .cot import cot_accuracy, cot_loss, trace_accuracy, trace_budget
from .frozen import HANDOFFS, frontier_weights, frozen_readout
from .data import ExtrapData, StageStream, alpha_for_step, attention_mask, eval_set, n_for_step, n_range
from .grid import accuracy_by_n, write_grid, write_trace_grid

PRESETS = {
    "pilot": {"stages": "1,2,3,4", "edges": 128, "batch_size": 128},
    "main": {"stages": "1,2,4,6,8", "edges": 256, "batch_size": 64},
}
MODEL_DEFAULTS = {"prelude_layers": 1, "core_layers": 2, "coda_layers": 1, "mlp_hidden": 1024, "injection": "linear"}


@dataclasses.dataclass
class ExtrapTrainConfig:
    run_name: str = "extrap"
    out_dir: str = "checkpoints/extrap"
    preset: str = ""                     # pilot | main: defaults for stages, edges, batch_size (flags override)
    stages: str = "1,2,3,4"              # maximum depth of each curriculum stage; the last is D_train
    edges: int = 128                     # E, every sample
    num_targets: int = 8
    num_queries: int = 4
    branching: int = 1
    dead_end_shorter: bool = False       # dead ends of lengths 1 ... d - 1 (branching 1 at d = 1; data.py)
    dead_end_terminals: bool = False     # "x > ⊥" after every dead end (the vocabulary gains ⊥)
    fork_tree: bool = False              # forks along the path, decoy forks in the dead ends (fork_tree.py)
    proposal: bool = False               # "Q: x try c ?": the walk from the named child c to t or ⊥ (data.py)
    absorbing_dead_end: bool = False     # the edge "⊥ > ⊥"; the hard handoff then decodes to ⊥ too
    edge_order: str = "random"           # random | reverse (each chain's edges after their successors)
    self_loops: bool = False             # an edge "t > t" on every target, counted in the edges
    n_ratio: float = 2.0                 # training counts D_s + n_offset ... round(n_ratio * D_s) + n_offset
    n_offset: int = 0
    edge_isolation: bool = False         # edge-list positions attend only within their own edge (data.attention_mask)
    isolate_targets: bool = False        # (with edge_isolation) the target list attends only to BOS and itself
    walk_supervision: bool = False       # also a loss after every iteration k: the current node a_{k-1} (walk_loss)
    walk_weight: float = 0.5             # the loss: (1 - w) final answer + w mean over the iterations
    walk_target: str = "path"            # path: the current node on the path | frontier: the uniform
    #                                      distribution over the true frontier F_{k-1} (soft labels; the soft
    #                                      handoff then teacher-forced on the frontier's even mix)
    graded_alpha: str = ""               # "lo,hi" (walk_target frontier, branching 2): graded handoff training;
    #                                      per sample and query alpha ~ U[lo, hi] (alpha_for_step); at every
    #                                      two-node hop the teacher hands over alpha on the path node, 1 - alpha
    #                                      on the dead end's, and the targets carry the same weights from F_2 on
    #                                      (frontier_weights; README "Graded handoff training")
    answer_format: str = "direct"        # direct | path_sep | dfs_dead: chain of thought (cot.py): one pass at
    #                                      n = 1, the loss on every answer token, the check by greedy decoding
    frozen_context: bool = False         # from iteration 2 on only the query positions iterate (frozen.py)
    handoff: str = "latent"              # latent | soft | hard: what the query passes on (frozen context only)
    teacher_forcing: bool = True         # hard handoff in training: the true current node (true) or its own
    #                                      argmax (false; the embedding row trains, as the teacher's)
    eval_snap: float = 0.0               # > 0 (soft handoff): the checks and the grid hand over the even mix of
    #                                      the nodes at probability >= eval_snap (frozen.snap_support); training
    #                                      unchanged; the grid also keeps the own soft handoff's ("own")
    bptt: str = "full"                   # full | truncated:k
    seed: int = 0                        # model initialization, training stream and iteration counts
    batch_size: int = 128
    lr: float = 3e-4
    warmup_steps: int = 1000             # then constant
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    stage_steps: int = 30000             # a stage still short of the threshold after this many steps fails the run
    stage_budget: bool = False           # every stage runs exactly stage_steps steps; checks logged, not gating
    extend_steps: int = 0                # resume a completed run, its last stage extended by this many in all
    check_interval: int = 500
    check_samples: int = 1000
    threshold: float = 0.9
    log_interval: int = 100
    ckpt_interval: int = 2000
    save_steps: str = ""                 # "S1,S2,...": the weights also kept at these steps (ckpt_step<S>.pt)
    grid: bool = True                    # the (d, n) grid at the end (grid.json)
    grid_depth_max: int = 0              # 0: 3 D_train (at most E / (T b))
    grid_n_max: int = 0                  # 0: 4x the largest training count
    grid_samples: int = 1000
    compile: bool = True                 # each block compiled (the iteration count varies, the blocks don't)
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0                 # > 0: time this many steps of the last stage, write nothing
    init_from: str = ""                  # a checkpoint (train.py's or this one's): its model weights only, at
    #                                      the start of a new run (fresh optimizer and schedule; ignored on resume)

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def data(self) -> ExtrapData:
        return ExtrapData(edges=self.edges, num_targets=self.num_targets, num_queries=self.num_queries,
                          branching=self.branching, edge_order=self.edge_order, self_loops=self.self_loops,
                          answer_format=self.answer_format, dead_end_shorter=self.dead_end_shorter,
                          dead_end_terminals=self.dead_end_terminals, fork_tree=self.fork_tree,
                          proposal=self.proposal, absorbing_dead_end=self.absorbing_dead_end)

    @property
    def cot(self) -> bool:
        return self.answer_format in ("path_sep", "dfs_dead")

    @property
    def isolation(self):
        """The mask (data.attention_mask): False, True (the edges) or "targets" (and the target list)."""
        return "targets" if self.edge_isolation and self.isolate_targets else self.edge_isolation

    def counts(self, max_depth: int) -> tuple:
        """The training counts (lo, hi) of a stage of maximum depth max_depth (chain of thought: 1, 1)."""
        return (1, 1) if self.cot else n_range(max_depth, self.n_ratio, self.n_offset)

    def stage_depths(self) -> list:
        ds = [int(x) for x in self.stages.split(",")]
        if not ds or ds[0] < 1 or any(b <= a for a, b in zip(ds, ds[1:])):
            raise ValueError(f"stages must be increasing depths >= 1, got {self.stages!r}")
        if self.stage_budget and (self.stage_steps < 1 or self.stage_steps % self.check_interval):
            raise ValueError(f"stage_budget needs stage_steps a positive multiple of check_interval "
                             f"({self.stage_steps}, {self.check_interval})")
        return ds

    def alpha_range(self):
        """None, or (lo, hi) of graded_alpha: 0 < lo <= hi < 1."""
        if not self.graded_alpha:
            return None
        try:
            lo, hi = (float(x) for x in self.graded_alpha.split(","))
        except ValueError:
            lo = hi = -1.0
        if not 0 < lo <= hi < 1:
            raise ValueError(f"graded_alpha must be 'lo,hi' with 0 < lo <= hi < 1, got {self.graded_alpha!r}")
        return lo, hi

    def save_at(self) -> set:
        """The steps of save_steps (positive integers)."""
        try:
            steps = {int(x) for x in self.save_steps.split(",") if x.strip()}
        except ValueError:
            steps = {0}
        if any(x < 1 for x in steps):
            raise ValueError(f"save_steps must be positive steps, comma-separated, got {self.save_steps!r}")
        return steps

    def check_graded(self) -> None:
        """graded_alpha needs walk_target frontier (with it the soft handoff, frozen context, teacher
        forcing and walk supervision), branching 2 and no fork trees (one dead end per query: slot 1)."""
        if self.alpha_range() is None:
            return
        problems = [s for bad, s in ((self.walk_target != "frontier", "walk_target frontier"),
                                     (self.branching != 2, "branching 2"), (self.fork_tree, "fork_tree false"))
                    if bad]
        if problems:
            raise ValueError("graded_alpha needs " + ", ".join(problems))

    def grad_last(self):
        """None (full backpropagation) or k (the last k iterations)."""
        if self.bptt == "full":
            return None
        kind, _, k = self.bptt.partition(":")
        if kind != "truncated" or not k.isdigit() or int(k) < 1:
            raise ValueError(f"bptt must be 'full' or 'truncated:k' with k >= 1, got {self.bptt!r}")
        return int(k)

    def check_walk(self) -> None:
        """walk_supervision needs: n_offset >= 1 (at n = d the final answer would be the target and the
        iteration's node a_{d-1}); full backpropagation (every iteration's loss reaches the core);
        branching 1 (the path is then the only walk from x), or dead_end_shorter (the path is the one
        branch that reaches the target, and the frontier is defined); 0 < walk_weight <= 1. Also:
        isolate_targets needs edge_isolation; walk_target path or frontier."""
        if self.isolate_targets and not self.edge_isolation:
            raise ValueError("isolate_targets needs edge_isolation true (it extends the edge mask)")
        if self.walk_target not in ("path", "frontier"):
            raise ValueError(f"walk_target must be path or frontier, got {self.walk_target!r}")
        if not self.walk_supervision:
            if self.walk_target != "path":
                raise ValueError("walk_target frontier needs walk_supervision true")
            return
        problems = [s for bad, s in ((self.n_offset < 1, "n_offset >= 1"), (self.bptt != "full", "bptt full"),
                                     (self.branching != 1 and not self.dead_end_shorter and not self.proposal,
                                      "branching 1, dead_end_shorter or proposal"),
                                     (not 0 < self.walk_weight <= 1, "0 < walk_weight <= 1")) if bad]
        if problems:
            raise ValueError("walk_supervision needs " + ", ".join(problems))

    def check_frozen(self) -> None:
        """frozen_context (frozen.py) needs full backpropagation and refuses chain of thought; the soft
        and hard handoffs need frozen context, and the hard one walk supervision (its teacher, and the
        per-iteration loss); teacher_forcing false needs the hard handoff; walk_target frontier needs
        the soft handoff with teacher forcing (its teacher: the frontier's even mix)."""
        if self.handoff not in HANDOFFS:
            raise ValueError(f"handoff must be one of {HANDOFFS}, got {self.handoff!r}")
        if not self.frozen_context:
            if self.handoff != "latent":
                raise ValueError(f"handoff {self.handoff} needs frozen_context true")
        if not self.teacher_forcing and (self.handoff != "hard" or not self.frozen_context):
            raise ValueError("teacher_forcing false needs frozen_context true and handoff hard")
        if self.walk_target == "frontier" and (self.handoff != "soft" or not self.frozen_context
                                               or not self.teacher_forcing):
            raise ValueError("walk_target frontier needs frozen_context true, handoff soft and teacher_forcing true")
        if not 0 <= self.eval_snap <= 1 or (self.eval_snap and (self.handoff != "soft" or not self.frozen_context)):
            raise ValueError("eval_snap must be in [0, 1], and > 0 needs frozen_context true and handoff soft")
        if not self.frozen_context:
            return
        problems = [s for bad, s in ((self.bptt != "full", "bptt full"), (self.cot, "answer_format direct"),
                                     (self.handoff == "hard" and not self.walk_supervision,
                                      "walk_supervision true (handoff hard)")) if bad]
        if problems:
            raise ValueError("frozen_context needs " + ", ".join(problems))

    def check_proposal(self) -> None:
        """absorbing_dead_end needs dead_end_terminals; proposal needs absorbing_dead_end, branching 2,
        dead_end_terminals, self_loops, no dead_end_shorter or fork_tree, frozen context with the hard
        handoff and walk supervision on the path (the walk from c), and the direct answer."""
        if self.absorbing_dead_end and not self.dead_end_terminals:
            raise ValueError("absorbing_dead_end needs dead_end_terminals")
        if not self.proposal:
            return
        problems = [s for bad, s in ((not self.absorbing_dead_end, "absorbing_dead_end true"),
                                     (self.branching != 2, "branching 2"),
                                     (not self.dead_end_terminals, "dead_end_terminals true"),
                                     (not self.self_loops, "self_loops true"),
                                     (self.dead_end_shorter, "dead_end_shorter false"),
                                     (self.fork_tree, "fork_tree false"),
                                     (not self.frozen_context or self.handoff != "hard",
                                      "frozen_context true and handoff hard"),
                                     (not self.walk_supervision or self.walk_target != "path",
                                      "walk_supervision true, walk_target path"),
                                     (self.answer_format != "direct", "answer_format direct")) if bad]
        if problems:
            raise ValueError("proposal needs " + ", ".join(problems))

    @property
    def dead_end(self) -> bool:
        """Whether the hard handoff decodes to ⊥ too (absorbing_dead_end with the hard handoff)."""
        return self.absorbing_dead_end and self.frozen == "hard"

    @property
    def frozen(self):
        """The handoff with frozen context, else None."""
        return self.handoff if self.frozen_context else None

    def check_cot(self) -> None:
        """Chain of thought (answer_format path_sep or dfs_dead) is a plain pass at n = 1: it refuses
        the walk supervision; path_sep needs branching 1, dfs_dead dead_end_terminals. The mask is
        allowed (README "Branching 2": the same mask as the loops; stage A ran without)."""
        if not self.cot:
            if self.answer_format != "direct":
                raise ValueError(f"answer_format must be direct, path_sep or dfs_dead, got {self.answer_format!r}")
            return
        problems = [s for bad, s in ((self.walk_supervision, "walk_supervision false"),
                                     (self.answer_format == "path_sep" and self.branching != 1, "branching 1"),
                                     (self.answer_format == "dfs_dead" and not self.dead_end_terminals,
                                      "dead_end_terminals true")) if bad]
        if problems:
            raise ValueError(f"answer_format {self.answer_format} needs " + ", ".join(problems))


def lr_at(step: int, cfg: ExtrapTrainConfig) -> float:
    """Linear warm-up over warmup_steps, then constant."""
    return cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)


def answer_loss(model, batch: dict, n: int, grad_last=None, isolate: bool = False, frozen: str = None):
    """(mean cross-entropy over every query's answer, first-query correct [B]) after n iterations;
    isolate: with the edge-isolation mask; frozen: the handoff with frozen context (frozen.py)."""
    tok = batch["tokens"]
    if frozen:
        logits = model.head(frozen_readout(model, tok, batch["pos"], n, None, attention_mask(tok, isolate),
                                           frozen)).float()
    else:
        hidden = model(tok, attn_mask=attention_mask(tok, isolate), n_loops=n, grad_last=grad_last)
        rows = torch.arange(len(hidden), device=hidden.device)[:, None]
        logits = model.head(hidden[rows, batch["pos"]]).float()  # [B, Q, V]
    loss = F.cross_entropy(logits.flatten(0, 1), batch["target"].flatten())
    return loss, logits[:, 0].argmax(-1) == batch["target"][:, 0]


def walk_loss(model, batch: dict, n: int, isolate: bool = False, weight: float = 0.5, frozen: str = None,
              teacher_forcing: bool = True, walk_target: str = "path", dead_end: bool = False):
    """(loss, first-query correct [B], {"final": answer loss, "walk": mean per-iteration loss}) after n
    iterations, with the coda and head read after every iteration k = 1 ... n at every query's
    position: the per-iteration target is the current node a_{k-1} of the query's path (x at k = 1,
    the target from k = d + 1 on; data.walk_nodes). loss = (1 - weight) final + weight walk, the walk
    term the mean over the n iterations with equal weights. Full backpropagation only. frozen: the
    handoff with frozen context (frozen.py); the hard one is handed the true current node (teacher
    forcing), or with teacher_forcing False its own argmax node (no gradient to earlier
    iterations through the discrete index; the embedding row handed over trains, as the teacher's).
    walk_target "frontier" (branching 2): the per-iteration target is the uniform distribution over
    the true frontier F_{k-1} (batch["frontier"]; cross-entropy against soft labels over the
    vocabulary, its floor the labels' entropy), and the soft handoff is handed the frontier's even mix
    (frozen.handoff_vector). With batch["alpha"] [B, Q] (graded_alpha): the handoff weighs the frontier
    alpha (path) / 1 - alpha (dead end) from F_1 on, the targets from F_2 on (frozen.frontier_weights:
    the readout of F_1 is handed {x}, where alpha is not observable, and keeps the even target).
    dead_end: the hard handoff's argmax may be ⊥ (frozen.walk_ids; without teacher forcing)."""
    tok, pos, walk = batch["tokens"], batch["pos"], batch["walk"]
    rows = torch.arange(len(tok), device=tok.device)[:, None]
    P = walk.shape[-1]
    terms, last = [], {}
    front = batch["frontier"] if walk_target == "frontier" else None
    alpha = batch.get("alpha") if front is not None else None
    w_target = None if front is None else frontier_weights(front, alpha, 2)
    w_hand = None if alpha is None else frontier_weights(front, alpha, 1)

    def readout(k, h):
        logits = model.head(h if frozen else h[rows, pos]).float()  # [B, Q, V]
        if front is None:
            terms.append(F.cross_entropy(logits.flatten(0, 1), walk[:, :, min(k - 1, P - 1)].flatten()))
        else:
            j = min(k - 1, front.shape[2] - 1)
            q = torch.zeros_like(logits).scatter_add_(-1, front[:, :, j].clamp(min=0), w_target[:, :, j])
            terms.append(F.cross_entropy(logits.flatten(0, 1), q.flatten(0, 1)))
        if k == n:
            last["logits"] = logits
    if frozen:
        teacher = (walk if frozen == "hard" and teacher_forcing else front if frozen == "soft" else None)
        frozen_readout(model, tok, pos, n, readout, attention_mask(tok, isolate), frozen, teacher,
                       teacher_weights=w_hand if frozen == "soft" else None, dead_end=dead_end)
    else:
        model.readout_states(tok, n, readout, attention_mask(tok, isolate))
    logits = last["logits"]
    final = F.cross_entropy(logits.flatten(0, 1), batch["target"].flatten())
    w = torch.stack(terms).mean()
    return ((1 - weight) * final + weight * w, logits[:, 0].argmax(-1) == batch["target"][:, 0],
            {"final": final.detach(), "walk": w.detach()})


def check(model, sets: dict, max_depth: int, n_ratio: float, device, amp: bool, n_offset: int = 0,
          isolate: bool = False, frozen: str = None, snap: float = None, dead_end: bool = False) -> dict:
    """The stage check: accuracy (first query) at every depth 1 ... max_depth and count 1 ... hi; value:
    the lowest over depths and the training counts lo ... hi; walk: the current-node accuracy at every
    depth and count (grid.accuracy_by_n; snap: with the snapped handoff)."""
    lo, hi = n_range(max_depth, n_ratio, n_offset)
    r = {d: accuracy_by_n(model, sets[d], hi, device, amp, isolate=isolate, frozen=frozen, snap=snap,
                          dead_end=dead_end)
         for d in range(1, max_depth + 1)}
    acc = {d: x["first"] for d, x in r.items()}
    per_depth = {d: min(a[lo - 1:hi]) for d, a in acc.items()}
    return {"value": min(per_depth.values()), "per_depth": per_depth, "acc": acc, "n_lo": lo, "n_hi": hi,
            "walk": {d: x["walk"] for d, x in r.items()}}


def cot_check(model, sets: dict, max_depth: int, device, amp: bool, fmt: str = "path_sep", isolate=False) -> dict:
    """The stage check of chain of thought: greedy decoding of the first query at every depth
    1 ... max_depth (path_sep: cot.cot_accuracy, at most max_depth + 4 nodes; dfs_dead:
    cot.trace_accuracy, at most trace_budget(max_depth) tokens); value: the lowest answer accuracy."""
    if fmt == "dfs_dead":
        r = {d: trace_accuracy(model, sets[d], device, amp, trace_budget(max_depth), isolate=isolate)
             for d in range(1, max_depth + 1)}
    else:
        r = {d: cot_accuracy(model, sets[d], device, amp, max_depth + 4) for d in range(1, max_depth + 1)}
    per_depth = {d: x["acc"] for d, x in r.items()}
    return {"value": min(per_depth.values()), "per_depth": per_depth, "cot": r}


def stage_entry(k: int, max_depth: int, start: int) -> dict:
    return {"stage": k, "max_depth": max_depth, "start_step": start, "end_step": None, "reason": "running",
            "check": None}


def after_check(state: dict, value: float, step: int, cfg: ExtrapTrainConfig, num_stages: int):
    """Apply a check's value at `step` (in place); returns passed | completed | failed | None."""
    entry = state["log"][-1]
    entry["check"] = value
    k = state["stage"]
    if state.get("extend_base") is not None and k + 1 == num_stages:  # a threshold run extended: fixed steps
        if step < state["extend_base"] + state["extended"]:
            return None
        entry.update(end_step=step, reason="extended", check_passed=value >= cfg.threshold)
        state["status"] = "completed"
        return "completed"
    if cfg.stage_budget:
        budget = cfg.stage_steps + (state.get("extended", 0) if k + 1 == num_stages else 0)
        if step - state["stage_start"] < budget:
            return None
        last = k + 1 == num_stages
        entry.update(end_step=step, reason="budget", check_passed=value >= cfg.threshold)
        if last:
            state["status"] = "completed"
            return "completed"
        state.update(stage=k + 1, stage_start=step)
        state["log"].append(stage_entry(k + 1, cfg.stage_depths()[k + 1], step))
        return "passed"
    if value >= cfg.threshold:
        last = k + 1 == num_stages
        entry.update(end_step=step, reason="completed" if last else "passed")
        if last:
            state["status"] = "completed"
            return "completed"
        state.update(stage=k + 1, stage_start=step)
        state["log"].append(stage_entry(k + 1, cfg.stage_depths()[k + 1], step))
        return "passed"
    if step - state["stage_start"] >= cfg.stage_steps:
        entry.update(end_step=step, reason="max_steps")
        state["status"] = "failed"
        return "failed"
    return None


def load_init(model: LoopedLM, path: str, model_cfg: ModelConfig) -> None:
    """The model weights of a checkpoint with a "model" and a "model_config" entry (looped_lm.train's,
    e.g. a phase 1 induction run, or this trainer's). The model configs must agree except in n_loops,
    which only sets the initialization scale here (each call sets its own count). A model without
    the injection map W (n_loops = 1: chain of thought) takes every weight but W, which only the loop
    uses; nothing else may be left out. A larger vocabulary here (⊥, dead_end_terminals) takes the
    checkpoint's embedding rows and keeps its own initialization for the new ones, with a log line."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    theirs, ours = dict(saved["model_config"]), model_cfg.to_dict()
    grow = theirs.get("vocab_size", ours["vocab_size"]) < ours["vocab_size"]
    diff = sorted(k for k in set(theirs) | set(ours) if k != "n_loops" and not (grow and k == "vocab_size")
                  and theirs.get(k) != ours.get(k))
    if diff:
        raise ValueError(f"--init_from {path}: model config differs in " +
                         ", ".join(f"{k} ({theirs.get(k)} there, {ours.get(k)} here)" for k in diff))
    state = dict(saved["model"])
    if grow:
        own = model.embed.weight.detach().clone()
        old = state["embed.weight"]
        own[:len(old)] = old.to(own.dtype)
        state["embed.weight"] = own
        print(f"--init_from {path}: vocabulary {theirs['vocab_size']} there, {ours['vocab_size']} here: "
              f"{ours['vocab_size'] - theirs['vocab_size']} new embedding row(s), initialized as the model's",
              flush=True)
    if not model_cfg.linear_injection and "inject.weight" in state and "inject.weight" not in model.state_dict():
        w = state.pop("inject.weight")
        print(f"--init_from {path}: dropped inject.weight ({w.numel():,} parameters), the injection map: "
              f"the model built here has none (n_loops = {model_cfg.n_loops})", flush=True)
    model.load_state_dict(state)


def compile_blocks(model: LoopedLM) -> None:
    for m in model.modules():
        if isinstance(m, Block):
            m.compile()


def reopen_completed(cfg: ExtrapTrainConfig) -> None:
    """--extend_steps on a run with result.json: if its checkpoint's last stage hasn't had this extension,
    reopen it (status running, the last stage's budget extended) and keep the finished run's result,
    grid and last-stage checkpoint under their step; otherwise leave it (done). A run completed at the
    threshold (no stage_budget) runs a fixed extend_steps from the step it first completed at
    (extend_base). A stage_budget run is extended only with stage_budget, a threshold run only without."""
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state, step = ck["state"], ck["step"]
    reason = state["log"][-1]["reason"]
    if reason not in ("budget", "completed", "extended", "running"):
        raise ValueError(f"{cfg.run_dir}: extend_steps resumes a completed run (its last stage: {reason})")
    if (reason == "budget") != cfg.stage_budget and reason != "running":
        raise ValueError(f"{cfg.run_dir}: a run completed under stage_budget is extended with stage_budget true, "
                         f"one completed at the threshold without it (its last stage: {reason})")
    if state.get("extended", 0) >= cfg.extend_steps or state["status"] != "completed":
        return
    k = state["stage"]
    if reason != "budget":
        state.setdefault("extend_base", step)
    state["log"][-1].update(end_step=None, reason="running", extended_from=step)
    state.update(status="running", extended=cfg.extend_steps)
    for a, b in (("result.json", f"result_step{step}.json"), ("grid.json", f"grid_step{step}.json")):
        if os.path.exists(os.path.join(cfg.run_dir, a)):
            os.replace(os.path.join(cfg.run_dir, a), os.path.join(cfg.run_dir, b))
    a, b = (os.path.join(cfg.run_dir, x) for x in (f"ckpt_stage{k}.pt", f"ckpt_step{step}.pt"))
    if os.path.exists(a) and not os.path.exists(b):
        shutil.copyfile(a, b)
    ck["state"] = state
    torch.save(ck, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)
    print(f"{cfg.run_dir}: completed at step {step}; stage {k} extended by {cfg.extend_steps} steps", flush=True)


def train(cfg: ExtrapTrainConfig, model_cfg: ModelConfig, stop_after: int = None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after: save a checkpoint and
    return at this step, without a result (an interruption, in tests)."""
    data, depths = cfg.data(), cfg.stage_depths()
    grad_last = cfg.grad_last()
    cfg.check_walk()
    cfg.check_cot()
    cfg.check_frozen()
    cfg.check_graded()
    cfg.check_proposal()
    alphas, save_at = cfg.alpha_range(), cfg.save_at()
    n_hi = cfg.counts(depths[-1])[1]
    if 3 * depths[-1] > data.max_depth() and not cfg.grid_depth_max:
        print(f"note: the edge budget holds depths up to {data.max_depth()}, less than 3 D_train", flush=True)
    model_cfg = dataclasses.replace(model_cfg, n_loops=n_hi, vocab_size=data.vocab_size)
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    if cfg.extend_steps < 0 or (cfg.extend_steps and not cfg.stage_budget and cfg.extend_steps % cfg.check_interval):
        raise ValueError(f"extend_steps must be >= 0, and without stage_budget a multiple of check_interval "
                         f"({cfg.extend_steps}, {cfg.check_interval})")
    if not bench and os.path.exists(result_path) and cfg.extend_steps:
        reopen_completed(cfg)
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.manual_seed(cfg.seed)
    model = LoopedLM(model_cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    step = 0
    state = {"stage": len(depths) - 1 if bench else 0, "stage_start": 0, "status": "running",
             "log": [stage_entry(0, depths[0], 0)]}
    if not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            step, state = ck["step"], ck["state"]
            print(f"resumed {cfg.run_dir} at step {step} (stage {state['stage']})", flush=True)
        else:
            if cfg.init_from:
                load_init(model, cfg.init_from, model_cfg)
                print(f"{cfg.run_dir}: model weights from {cfg.init_from}", flush=True)
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"train": dataclasses.asdict(cfg), "model": model_cfg.to_dict(),
                           "num_params": model.num_params()}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
            print(f"{cfg.run_dir}: {model.num_params():,} parameters, stages {depths}, counts up to {n_hi}, "
                  f"bptt {cfg.bptt}", flush=True)
    sets = {} if bench else {d: eval_set(data, d, cfg.check_samples) for d in range(1, depths[-1] + 1)}
    if cfg.compile and device.type == "cuda":
        compile_blocks(model)

    def save(path=ckpt_path, weights_only=False):
        if bench:
            return
        ck = {"model": model.state_dict(), "step": step, "state": state, "model_config": model_cfg.to_dict(),
              "train_config": dataclasses.asdict(cfg)}
        if not weights_only:
            ck["optimizer"] = opt.state_dict()
        tmp = path + ".tmp"
        torch.save(ck, tmp)
        os.replace(tmp, path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    it, it_stage = None, None
    losses, accs, ns, times, parts = [], [], [], [], []
    model.train()
    while state["status"] == "running":
        k = state["stage"]
        if it_stage != k:  # a new stage: its own stream, from its step
            loader = DataLoader(StageStream(data, depths[k], cfg.seed, k, cfg.batch_size, step - state["stage_start"]),
                                batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                                prefetch_factor=4 if cfg.num_workers > 0 else None)
            it, it_stage = iter(loader), k
        lo, hi = cfg.counts(depths[k])
        t0 = time.time()
        batch = {key: v.to(device, non_blocking=True) for key, v in next(it).items()}
        n = n_for_step(cfg.seed, step, lo, hi)
        if alphas:
            batch["alpha"] = torch.from_numpy(alpha_for_step(cfg.seed, step, tuple(batch["walk"].shape[:2]),
                                                             *alphas)).float().to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            if cfg.cot:
                loss, ok = cot_loss(model, batch, cfg.isolation)
            elif cfg.walk_supervision:
                loss, ok, part = walk_loss(model, batch, n, cfg.isolation, cfg.walk_weight, cfg.frozen,
                                           cfg.teacher_forcing, cfg.walk_target, cfg.dead_end)
                parts.append(part)
            else:
                loss, ok = answer_loss(model, batch, n, grad_last, cfg.isolation, cfg.frozen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        losses.append(loss.item())
        accs.append(ok.float().mean().item())
        ns.append(n)
        times.append(time.time() - t0)
        if bench:
            if step >= cfg.bench_steps:
                half = times[len(times) // 2:]
                ms = 1000 * statistics.median(half)
                print(f"bench: {step} steps of stage {k} (depths 1-{depths[k]}, counts {lo}-{hi}), median step "
                      f"{ms:.1f} ms over the last {len(half)}; batch {cfg.batch_size}, "
                      f"{batch['tokens'].numel():,} tokens", flush=True)
                return {"step_ms": ms}
            continue
        if step % cfg.log_interval == 0:
            row = {"step": step, "stage": k, "train/loss": statistics.mean(losses),
                   "train/acc_first": statistics.mean(accs), "train/n_mean": statistics.mean(ns),
                   "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)}
            if parts:
                row.update({f"train/loss_{key}": statistics.mean(p[key].item() for p in parts)
                            for key in ("final", "walk")})
            log(row)
            losses, accs, ns, times, parts = [], [], [], [], []
        if (step - state["stage_start"]) % cfg.check_interval == 0 and cfg.cot:
            c = cot_check(model, sets, depths[k], device, amp, cfg.answer_format, cfg.isolation)
            log({"step": step, "stage": k, "check/value": c["value"],
                 "check/per_depth": {str(d): v for d, v in c["per_depth"].items()},
                 "check/cot": {str(d): v for d, v in c["cot"].items()}})
            outcome = after_check(state, c["value"], step, cfg, len(depths))
            print(f"step {step} stage {k} (d <= {depths[k]}, chain of thought): check {c['value']:.3f} ["
                  + " ".join(f"d{d} {v:.2f}" for d, v in c["per_depth"].items()) + "]"
                  + (f" -> {outcome}" if outcome else ""), flush=True)
            for d, x in c["cot"].items():
                mean = x.get("mean_nodes", x.get("mean_tokens"))
                print(f"    d{d}: answer {x['acc']:.2f}, exact {x['exact']:.2f}, ended {x['ended']:.2f}, "
                      f"mean {'nodes' if 'mean_nodes' in x else 'tokens'} "
                      f"{mean if mean is None else round(mean, 2)}", flush=True)
            if outcome in ("passed", "completed"):
                save(os.path.join(cfg.run_dir, f"ckpt_stage{k}.pt"), weights_only=True)
        elif (step - state["stage_start"]) % cfg.check_interval == 0:
            c = check(model, sets, depths[k], cfg.n_ratio, device, amp, cfg.n_offset, cfg.isolation, cfg.frozen,
                      cfg.eval_snap or None, cfg.dead_end)
            log({"step": step, "stage": k, "check/value": c["value"], "check/n_lo": c["n_lo"], "check/n_hi": c["n_hi"],
                 "check/per_depth": {str(d): v for d, v in c["per_depth"].items()},
                 "check/acc": {str(d): v for d, v in c["acc"].items()},
                 "check/walk": {str(d): v for d, v in c["walk"].items()}})
            outcome = after_check(state, c["value"], step, cfg, len(depths))
            print(f"step {step} stage {k} (d <= {depths[k]}, n {c['n_lo']}-{c['n_hi']}"
                  f"{f', snap {cfg.eval_snap:g}' if cfg.eval_snap else ''}): check {c['value']:.3f} "
                  f"[" + " ".join(f"d{d} {v:.2f}" for d, v in c["per_depth"].items()) + "]"
                  + (f" -> {outcome}" if outcome else ""), flush=True)
            for d, a in c["acc"].items():  # every readout count 1 ... hi, trained or not
                print(f"    d{d} by n = 1..{c['n_hi']}: " + " ".join(f"{x:.2f}" for x in a), flush=True)
            if cfg.walk_supervision:
                for d, a in c["walk"].items():
                    print(f"    d{d} walk k = 1..{c['n_hi']}: " + " ".join(f"{x:.2f}" for x in a), flush=True)
            if outcome in ("passed", "completed"):
                save(os.path.join(cfg.run_dir, f"ckpt_stage{k}.pt"), weights_only=True)
        if step in save_at:
            save(os.path.join(cfg.run_dir, f"ckpt_step{step}.pt"), weights_only=True)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and state["status"] == "running":
            save()
            return {"interrupted_at": step}
    save()
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    checks = [r for r in rows if "check/value" in r]
    res = {"run": cfg.run_name, "status": state["status"], "end_step": step, "stages": state["log"],
           "stages_passed": sum(e["reason"] in ("passed", "completed", "extended") or bool(e.get("check_passed"))
                                for e in state["log"]),
           "num_stages": len(depths), "d_train": depths[-1], "bptt": cfg.bptt,
           "last_check": checks[-1] if checks else None}
    if cfg.grid and not cfg.cot:  # (path_sep chain of thought: no iteration count; cost.py evaluates it)
        g = write_grid(cfg.run_dir, model, dataclasses.asdict(cfg), data, device, amp, step=step,
                       depth_max=cfg.grid_depth_max, n_max=cfg.grid_n_max, samples=cfg.grid_samples)
        res["grid_summary"] = g["summary"]
    elif cfg.grid and cfg.answer_format == "dfs_dead":  # decoding per depth, with tokens and passes
        g = write_trace_grid(cfg.run_dir, model, dataclasses.asdict(cfg), data, device, amp, step=step,
                             depth_max=cfg.grid_depth_max, samples=cfg.grid_samples)
        res["grid_summary"] = g["summary"]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{cfg.run_name}: {state['status']} at step {step}, {res['stages_passed']} of {len(depths)} stages passed",
          flush=True)
    return res


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.train_extrap", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    seen = set()
    _add_fields(p, ExtrapTrainConfig, seen)
    _add_fields(p, ModelConfig, seen)
    p.set_defaults(**MODEL_DEFAULTS)
    pre, _ = p.parse_known_args(argv)
    if pre.preset:
        if pre.preset not in PRESETS:
            raise SystemExit(f"--preset must be one of {sorted(PRESETS)}, got {pre.preset!r}")
        p.set_defaults(**PRESETS[pre.preset])
    a = vars(p.parse_args(argv))
    cfg = ExtrapTrainConfig(**{f.name: a[f.name] for f in dataclasses.fields(ExtrapTrainConfig)})
    model_cfg = ModelConfig(**{f.name: a[f.name] for f in dataclasses.fields(ModelConfig)})
    cfg.stage_depths(), cfg.grad_last(), cfg.check_walk(), cfg.check_cot(), cfg.check_frozen()  # checks
    cfg.check_graded(), cfg.check_proposal(), cfg.save_at()
    return cfg, model_cfg


def main(argv=None):
    cfg, model_cfg = parse_args(argv)
    train(cfg, model_cfg)


if __name__ == "__main__":
    sys.exit(main())
