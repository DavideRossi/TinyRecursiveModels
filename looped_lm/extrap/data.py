"""The task (README.md, "Task"): graph reachability with the direct answer, on the generator of
looped_lm/dataset_generation, with one depth and branching per sample (uniform_shape) and a fixed
edge count, so that every sample has the same length at every depth.

A batch is a dict of tensors: tokens [B, L], pos [B, Q] (the position predicting each query's
answer: the "?" before it), target [B, Q] (the answer token, a target name), depth [B] and walk
[B, Q, P] (each query's path from its source, for the per-iteration targets: walk_nodes). Query 0
is the first query of each sample, the metric's (no earlier answer to exclude).

answer_format "path_sep" (the chain-of-thought side of the cost comparison, README "Cost: a
looped walk against chain of thought"): each answer is the queried path with its nodes joined by
">", a_1 > a_2 > ... > t (the generator's dfs_sep at branching 1, 2d - 1 tokens), then ";" (or
<eos> after the last query). Samples then grow with depth and a batch is padded at the end; pos is
still the "?", target the final node t, and lm_pos / lm_tgt [B, N] list every answer token and end
token with the position predicting it (padding: position 0, target -100; direct batches have them
too, the answer and its end token, unused).

Branching 2 (README "Branching 2: plural states"): dead_end_shorter (each dead end ends before the
target's depth: lengths 1 ... d - 1; branching 1 at d = 1) and dead_end_terminals ("x > ⊥" after
every dead end; ⊥ is token DEAD_END, so the model's vocabulary is VOCAB_SIZE_DEAD). Every batch then
also has frontier [B, Q, P, F] (frontier_nodes: the nodes k hops from each query's source, the path
node first, -1 where none; ⊥ never), ell [B, Q] (the dead end's length; 0 without one) and forks
[B, Q, P] (path_forks: whether a_p has a dead end leaving the path). fork_tree: forks along the path
and decoy forks in the dead ends (dataset_generation/fork_tree.py); fork_kids [B, Q, P, 2]
(fork_children: at a path fork with one leaf child and one forking child, the two; -1 elsewhere);
sibling [B, Q, P] (path_siblings: the other child of each path node's parent; -1 where none).
answer_format "dfs_dead" (chain of thought with backtracking): each answer is the generator's
dfs_dead trace, every branch in edge order written to its end, a dead end as "b_1 > ... > b_l > ⊥
<bt>", the target's branch as "a_1 > ... > t", then ";" (lm_pos / lm_tgt as path_sep's).

Proposals (proposal, docs/Bounded_Latent_Reasoning_plan.md, stage A): each query "Q: x try c ?"
names a child c of x (TaskConfig.proposal); the depth is the walk depth h from c, and the answer
where the walk ends: the target t or ⊥ (absorbing_dead_end: the edge "⊥ > ⊥"; the vocabulary is
PROPOSE_VOCAB's). walk [B, Q, P] is then c, ..., the terminal (t or ⊥), then the terminal again;
outcome [B, Q] is 1 where the walk from c reaches the target (success), 0 where it ends in ⊥. No
frontier (one branch is walked).
"""
import dataclasses

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..dataset_generation.config import TaskConfig
from ..dataset_generation.generate import make_batch, make_sample
from ..dataset_generation.vocab import DEAD_END, NODE_POOL, PAD, PROPOSE_VOCAB
from ..diagnostics.edge_isolation import edge_mask, prompt_mask

EVAL_SEED = 12345        # held-out sets: split "eval", this seed, stream = the depth, indices 0 ... N - 1
N_NAMESPACE = 7001       # first word of the seed of each step's iteration count
ALPHA_NAMESPACE = 7002   # first word of the seed of each step's graded-handoff weights
ANSWER_FORMATS = {"direct": "direct", "path_sep": "dfs_sep", "dfs_dead": "dfs_dead"}  # ours -> the generator's
VOCAB_SIZE_DEAD = DEAD_END + 1  # VOCAB and ⊥ (dead_end_terminals)


@dataclasses.dataclass
class ExtrapData:
    edges: int = 128          # E, every sample (train and test): deeper graphs replace padding
    num_targets: int = 8      # T: queried components + distractors, all with the sample's depth
    num_queries: int = 4
    branching: int = 1
    edge_order: str = "random"    # random | reverse (each chain's edges after their successors, chains interleaved)
    self_loops: bool = False      # an edge "t > t" on every target (counted in E)
    answer_format: str = "direct"  # direct (the target) | path_sep (a_1 > ... > t: chain of thought; branching 1)
    #                                | dfs_dead (chain of thought with backtracking; needs dead_end_terminals)
    dead_end_shorter: bool = False    # dead ends of lengths 1 ... d - 1 (branching 1 at d = 1)
    dead_end_terminals: bool = False  # "x > ⊥" after every dead end
    fork_tree: bool = False           # forks along the path and decoy forks in the dead ends (fork_tree.py)
    proposal: bool = False            # "Q: x try c ?": the walk from the named child c (module docstring)
    absorbing_dead_end: bool = False  # the edge "⊥ > ⊥" (with dead_end_terminals)

    def __post_init__(self):
        if self.answer_format not in ANSWER_FORMATS:
            raise ValueError(f"answer_format must be one of {sorted(ANSWER_FORMATS)}, got {self.answer_format!r}")
        if self.answer_format == "path_sep" and self.branching != 1:
            raise ValueError("answer_format path_sep needs branching 1 (the path is then the only branch)")
        if self.answer_format == "dfs_dead" and not self.dead_end_terminals:
            raise ValueError("answer_format dfs_dead needs dead_end_terminals (its dead ends end in \"> ⊥\")")

    @property
    def vocab_size(self) -> int:
        """The model's vocabulary: VOCAB, and ⊥ with dead_end_terminals; PROPOSE_VOCAB with proposals."""
        from ..dataset_generation.vocab import VOCAB
        if self.proposal:
            return PROPOSE_VOCAB.size
        return VOCAB_SIZE_DEAD if self.dead_end_terminals else VOCAB.size

    def task(self, depth) -> TaskConfig:
        """The generator config: depth an int (one depth) or (lo, hi) (uniform over lo ... hi per sample)."""
        spec = int(depth) if isinstance(depth, (int, np.integer)) else {"range": [int(depth[0]), int(depth[1])]}
        name = f"extrap_d{spec}" if isinstance(spec, int) else f"extrap_d{depth[0]}-{depth[1]}"
        return TaskConfig.from_dict(dict(
            name=name, targets_mode="fixed", num_queries=self.num_queries, num_targets=self.num_targets,
            depth=spec, branching=self.branching, total_edges=self.edges, edge_order=self.edge_order,
            answer_format=ANSWER_FORMATS[self.answer_format], pool_size=NODE_POOL, uniform_shape=True,
            target_self_loops=self.self_loops, dead_end_shorter=self.dead_end_shorter,
            dead_end_terminals=self.dead_end_terminals, fork_tree=self.fork_tree,
            dead_end_absorbing=self.absorbing_dead_end, proposal=self.proposal))

    def max_depth(self) -> int:
        """The deepest graphs the edge budget holds (T components of that depth, the T self-loops and
        "⊥ > ⊥")."""
        loops = self.num_targets if self.self_loops else 0
        if not (self.dead_end_shorter or self.dead_end_terminals):
            return (self.edges - loops) // (self.num_targets * self.branching)
        task = self.task(1)
        d = 0
        while self.num_targets * task.component_edges(d + 1, self.branching) + task.extra_edges <= self.edges:
            d += 1
        return d


def encode(samples) -> dict:
    """Samples (generate.Sample) as a batch dict. Direct answers: the samples must have the same
    length (the edge count is fixed). Longer answers (path_sep): padded at the end with <pad>. Every
    batch has lm_pos / lm_tgt (module docstring); the direct loss doesn't read them."""
    if len({len(s.queries) for s in samples}) != 1:
        raise ValueError("samples with different numbers of queries")
    direct = all(q["answer_end"] - q["answer_start"] == 1 for s in samples for q in s.queries)
    lengths = {len(s) for s in samples}
    if direct and len(lengths) != 1:
        raise ValueError(f"samples of different lengths {sorted(lengths)}: the edge count must be fixed")
    tokens = np.full((len(samples), max(lengths)), PAD, dtype=np.int64)
    for i, s in enumerate(samples):
        tokens[i, :len(s)] = s.tokens
    pos = np.asarray([[q["answer_start"] - 1 for q in s.queries] for s in samples], dtype=np.int64)
    last = np.asarray([[q["answer_end"] - 1 for q in s.queries] for s in samples], dtype=np.int64)
    target = np.take_along_axis(tokens, last, axis=1)  # the answer's last token: the target
    depth = np.asarray([s.queries[0]["depth"] for s in samples], dtype=np.int64)
    # every answer token and the end token after it, each with the position predicting it (cot_loss)
    rows = [[p for q in s.queries for p in range(q["answer_start"] - 1, q["answer_end"])] for s in samples]
    N = max(len(r) for r in rows)
    lm_pos = np.zeros((len(samples), N), dtype=np.int64)
    lm_tgt = np.full((len(samples), N), -100, dtype=np.int64)
    for i, r in enumerate(rows):
        lm_pos[i, :len(r)] = r
        lm_tgt[i, :len(r)] = tokens[i, np.asarray(r) + 1]
    out = {"tokens": torch.from_numpy(tokens), "pos": torch.from_numpy(pos), "target": torch.from_numpy(target),
           "depth": torch.from_numpy(depth), "walk": torch.from_numpy(walk_nodes(samples)),
           "lm_pos": torch.from_numpy(lm_pos), "lm_tgt": torch.from_numpy(lm_tgt)}
    if all("walk" in q for s in samples for q in s.queries):  # proposals: the walk from c, no frontier
        out["outcome"] = torch.tensor([[q["outcome"] == "success" for q in s.queries] for s in samples])
    elif all("branches" in q for s in samples for q in s.queries):
        out["frontier"], out["ell"] = (torch.from_numpy(x) for x in frontier_nodes(samples))
        out["forks"] = torch.from_numpy(path_forks(samples, out["walk"].shape[-1]))
        out["fork_kids"] = torch.from_numpy(fork_children(samples, out["walk"].shape[-1]))
        out["sibling"] = torch.from_numpy(path_siblings(samples, out["walk"].shape[-1]))
    return out


def _children(q) -> dict:
    """A query's tree as node -> set of children, from its branches (the routes from the source)."""
    kids = {}
    for b in q["branches"]:
        prev = q["source"]
        for u in b:
            kids.setdefault(prev, set()).add(u)
            prev = u
    return kids


def path_siblings(samples, P: int) -> np.ndarray:
    """[B, Q, P]: at k >= 1, the other child of a_{k-1} when a_{k-1} has two children (the path node
    a_k's sibling); -1 elsewhere (k = 0, one child, past the target)."""
    out = np.full((len(samples), len(samples[0].queries), P), -1, dtype=np.int64)
    for i, s in enumerate(samples):
        for j, q in enumerate(s.queries):
            kids, route = _children(q), [q["source"]] + list(q["path"])
            for k in range(1, len(route)):
                other = kids.get(route[k - 1], set()) - {route[k]}
                if len(other) == 1:
                    out[i, j, k] = next(iter(other))
    return out


def fork_children(samples, P: int) -> np.ndarray:
    """[B, Q, P, 2]: at each path node a_p (a_0 = x) with two children of which one is a leaf
    child (the head of a chain: at most one child of its own) and the other a forking child (two),
    (the leaf child, the forking child); -1 elsewhere (no fork, or two children of the same kind:
    always so without fork_tree)."""
    out = np.full((len(samples), len(samples[0].queries), P, 2), -1, dtype=np.int64)
    for i, s in enumerate(samples):
        for j, q in enumerate(s.queries):
            kids = _children(q)
            for p, a in enumerate([q["source"]] + list(q["path"])):
                c = sorted(kids.get(a, ()), key=lambda u: len(kids.get(u, ())))
                if len(c) == 2 and len(kids.get(c[0], ())) <= 1 and len(kids.get(c[1], ())) == 2:
                    out[i, j, p] = c
    return out


def path_forks(samples, P: int) -> np.ndarray:
    """[B, Q, P] bool: forks[..., p] whether the path node a_p (a_0 = x) has two children, the
    path's and a dead end's (a branch leaving the path there)."""
    out = np.zeros((len(samples), len(samples[0].queries), P), dtype=bool)
    for i, s in enumerate(samples):
        for j, q in enumerate(s.queries):
            path = list(q["path"])
            for k, b in enumerate(q["branches"]):
                if k == q["target_branch"]:
                    continue
                p = next(n for n in range(len(b)) if n >= len(path) or b[n] != path[n])
                out[i, j, p] = True
    return out


def frontier_nodes(samples) -> tuple:
    """(frontier [B, Q, P, F], ell [B, Q]). frontier[..., k, :]: the nodes reached from each query's
    source by walks of exactly k hops (F_k; the iteration-(k + 1) node set): F_0 = {x}; then the path
    node a_k (the target from k = d on, held by its self-loop) in slot 0, and the k-th node of each
    dead end that is still that long in the next slots; -1 where none. ⊥ is never in it: a dead end
    leaves the frontier after its last node. P as walk_nodes, F the most branches of any query.
    ell: the length of each query's dead end (the longest, with several), 0 without one. Fork trees
    (fork_tree): the branches are the leaves' routes from the source, sharing their prefixes; each
    node is listed once."""
    P = 1 + max(len(q["path"]) for s in samples for q in s.queries)
    F = max(len(q["branches"]) for s in samples for q in s.queries)
    out = np.full((len(samples), len(samples[0].queries), P, F), -1, dtype=np.int64)
    ell = np.zeros((len(samples), len(samples[0].queries)), dtype=np.int64)
    for i, s in enumerate(samples):
        for j, q in enumerate(s.queries):
            path = q["path"]
            dead = [b for k, b in enumerate(q["branches"]) if k != q["target_branch"]]
            ell[i, j] = max((len(b) for b in dead), default=0)
            out[i, j, 0, 0] = q["source"]
            for k in range(1, P):
                out[i, j, k, 0] = path[min(k, len(path)) - 1]
                live = []
                for b in dead:
                    if k <= len(b) and b[k - 1] != out[i, j, k, 0] and b[k - 1] not in live:
                        live.append(b[k - 1])
                out[i, j, k, 1:1 + len(live)] = live
    return out, ell


def walk_nodes(samples) -> np.ndarray:
    """[B, Q, P] (P = 1 + the largest depth): the nodes of each query's path, a_0 = x (the source),
    a_1, ..., a_d = the target, then the target again up to P - 1. walk[..., min(k - 1, P - 1)] is
    the current node after iteration k (iteration 1: x; iteration d + 1 onward: the target, held by
    its self-loop). With branching 1 the path is the only walk from x. Proposals: the walk from the
    named child c instead, c ... the terminal (t or ⊥), so iteration 1 reads c and iteration h + 1
    the terminal."""
    paths = [[list(q["walk"]) if "walk" in q else [q["source"]] + list(q["path"]) for q in s.queries]
             for s in samples]
    P = max(len(p) for ps in paths for p in ps)
    return np.asarray([[p + [p[-1]] * (P - len(p)) for p in ps] for ps in paths], dtype=np.int64)


def eval_set(data: ExtrapData, depth: int, size: int, seed: int = EVAL_SEED) -> dict:
    """The held-out set of one depth: the same for every run (split eval, EVAL_SEED, stream = depth).
    Another seed gives a set of the same split that the checks (EVAL_SEED) never read."""
    task = data.task(depth)
    return encode([make_sample(task, seed, i, "eval", stream=depth) for i in range(size)])


def train_batch(data: ExtrapData, max_depth: int, seed: int, stage: int, j: int, batch_size: int) -> dict:
    """Batch j of curriculum stage `stage` (0-based; stream stage + 1): depths uniform over 1 ... max_depth."""
    return encode(make_batch(data.task((1, max_depth)), seed, j, batch_size, "train", stream=stage + 1))


class StageStream(IterableDataset):
    """Batches start, start + 1, ... of one stage; worker w of W makes batches w, w + W, ..., and the
    DataLoader returns them in order, so the stream is the same for any number of workers."""

    def __init__(self, data: ExtrapData, max_depth: int, seed: int, stage: int, batch_size: int, start: int):
        self.data, self.max_depth, self.seed, self.stage = data, max_depth, seed, stage
        self.batch_size, self.start = batch_size, start

    def __iter__(self):
        info = get_worker_info()
        w, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        j = self.start + w
        while True:
            yield train_batch(self.data, self.max_depth, self.seed, self.stage, j, self.batch_size)
            j += nw


def attention_mask(tokens: torch.Tensor, edge_isolation):
    """None (causal attention), or with edge_isolation the mask of diagnostics/edge_isolation.py,
    mode edges: each position of the edge list attends only to BOS and the earlier tokens of its
    own edge (a target self-loop is an edge like any other); the target list and the queries keep
    causal attention to everything before them. edge_isolation "targets" (isolation()): also the
    target list attends only to BOS and itself, so it sees no edge. [B, 1, S, S] boolean, True: may
    attend."""
    if edge_isolation == "targets":
        return prompt_mask(tokens, isolate_targets=True)
    return edge_mask(tokens) if edge_isolation else None


def isolation(train: dict):
    """The mask of a run from its train config: False, True (the edges) or "targets" (the edges and
    the target list, isolate_targets)."""
    if not train.get("edge_isolation", False):
        return False
    return "targets" if train.get("isolate_targets", False) else True


def n_range(max_depth: int, ratio: float = 2.0, offset: int = 0) -> tuple:
    """The training iteration counts of a stage of maximum depth D: D + offset ... round(ratio * D) + offset."""
    return max_depth + offset, max(max_depth, int(round(ratio * max_depth))) + offset


def n_for_step(seed: int, step: int, lo: int, hi: int) -> int:
    """The iteration count of training step `step` (0-based), uniform over lo ... hi: a pure function
    of (seed, step), so a resumed run draws the same counts."""
    return int(np.random.default_rng([N_NAMESPACE, int(seed), int(step)]).integers(lo, hi + 1))


def alpha_for_step(seed: int, step: int, shape: tuple, lo: float, hi: float) -> np.ndarray:
    """The graded handoff's path weights of training step `step` (0-based), one per sample and query
    (shape [B, Q]), each uniform over [lo, hi]: a pure function of (seed, step), as n_for_step."""
    return np.random.default_rng([ALPHA_NAMESPACE, int(seed), int(step)]).uniform(lo, hi, size=shape)
