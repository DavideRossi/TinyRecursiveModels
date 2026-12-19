"""Sample generation: a pure function of (config, split, seed, stream, index).

A sample is a set of disjoint components. A component is a source with b non-branching paths
("branches") of d edges each; at most one branch ends at a target, the others end at dead ends.
Queried components and distractor components are drawn from the same shape distributions and
have exactly one target each. Extra components pad the sample to the configured edge count; the
last one ("filler") takes the exact remainder and has no target.

targets_mode "per_component": num_distractors distractors, and the padding components carry a
target each. targets_mode "fixed": num_targets targets (queries + distractors); if the components
exceed the edge budget, distractors lose dead-end branches ("trimming"); padding carries no target.

terminal_edges: every branch end gets one more edge, "x > ⊥" (dead end) or "t > ★" (target), so a
branch costs depth + 1 edges. No component has fewer than 2 edges then, so padding never leaves
exactly 1 edge to fill, and a remainder of 1 that the required components leave is filled with an
isolated node and its terminal edge (a filler of depth 0).

absorbing_terminals: the edges "⊥ > ⊥" and "★ > ★", one each, shuffled with the others; the
components get the edge count minus these two. target_self_loops: an edge "t > t" per target,
placed the same way; the components get the edge count minus these. dead_end_shorter (uniform_shape):
the target's branch has depth d, each dead end a length drawn from 1 ... d - 1 (one branch at d = 1).
dead_end_terminals: "x > ⊥" after every branch end that is not a target (padding and filler
included); the targets keep their self-loops. stride_mix: the step tokens of dfs_term answers,
drawn with a generator of their own (stride_rng), so the graphs and queries don't depend on it.
fork_tree (with dead_end_shorter): every component a fork tree (fork_tree.py), its edges shuffled
with the others; dfs_dead answers are then its depth-first trace (formats.dfs_dead_tree).
dead_end_absorbing: one edge "⊥ > ⊥", placed like the self-loops. proposal (config.py): every
component two branches from its source, the query "Q: x try c ?" naming one child c, the answer
where the walk from c ends (t or ⊥); each query's metadata adds proposed (c), proposed_branch,
outcome (success | failure), terminal and walk (c ... the terminal: h + 1 nodes).
See README.md.
"""
import dataclasses
from typing import Any, List, Optional

import numpy as np

from .config import PROPOSAL_OTHER, TaskConfig
from . import fork_tree
from .formats import ROLE_END, ROLE_FINAL, ROLE_OTHER, ROLE_STRIDE, answer_tokens, dfs_dead_tree
from .vocab import (ARROW, ASK, BOS, DEAD_END, EOS, PROPOSE, PROPOSE_VOCAB, QUERY, SEP, TARGET_END, TARGETS, VOCAB,
                    Vocab)

# Seed namespaces: the same seed number gives unrelated samples in different splits
SPLITS = {"train": 0, "eval": 1, "debug": 2}
PADDING_ATTEMPTS = 16  # draws of a padding component that doesn't fit before using the filler


@dataclasses.dataclass
class Component:
    kind: str                 # query | distractor | padding | filler
    depth: int
    branching: int
    target_branch: Optional[int]  # index into branches of the branch ending at the target; None: no target
    drawn_branching: int = 0  # the branching before trimming (fixed mode); 0: same as branching
    term: int = 0             # 1: terminal edges (one more edge per branch)
    source: int = -1          # token ids, assigned after the shape is fixed
    branches: List[List[int]] = dataclasses.field(default_factory=list)
    lengths: Optional[List[int]] = None  # per branch (dead_end_shorter); None: every branch has depth edges
    dead_term: int = 0        # 1: "x > ⊥" after every branch end that is not the target (dead_end_terminals)
    tree: Optional[Any] = None  # fork_tree.Tree (fork_tree): branches are then its leaves' routes from the source
    names: Optional[List[int]] = None  # fork_tree: per tree node, its token id
    proposed: Optional[int] = None  # proposal: index into branches of the branch the query names

    @property
    def num_edges(self) -> int:
        if self.tree is not None:
            return self.tree.num_edges(self.dead_term, self.target_branch is not None)
        nodes = sum(self.lengths) if self.lengths is not None else self.depth * self.branching
        dead_ends = self.branching - (self.target_branch is not None)
        return nodes + self.term * self.branching + self.dead_term * dead_ends

    @property
    def num_nodes(self) -> int:
        if self.tree is not None:
            return len(self.tree.parents)
        return 1 + (sum(self.lengths) if self.lengths is not None else self.depth * self.branching)


@dataclasses.dataclass
class Sample:
    tokens: np.ndarray        # int32 [L]
    loss_mask: np.ndarray     # bool [L]: answer tokens (but stride tokens) and the end token after each answer
    query_index: np.ndarray   # int16 [L]: query of the token (Q: x ? answer end), -1 elsewhere
    depth: np.ndarray         # int16 [L]: d of the token's query, 0 elsewhere
    branching: np.ndarray     # int16 [L]: b of the token's query, 0 elsewhere
    role: np.ndarray          # int8 [L]: formats.ROLE_*
    pred_pos: np.ndarray      # int32 [L]: for final answers, the position predicting them (pos - 1); -1 elsewhere
    queries: List[dict]       # per query: source, target, path, depth, branching, branch_order, positions
    num_edges: int
    num_components: int
    num_targets: int
    key: tuple                # (split, seed, stream, index)
    trimmed: bool = False     # fixed mode: some distractor lost branches to fit the edge budget
    branches_removed: int = 0
    distractors: List[dict] = dataclasses.field(default_factory=list)
    # per unqueried component with a target, in generation order: depth, drawn_branching, branching

    def __len__(self):
        return len(self.tokens)

    def text(self, vocab: Vocab = PROPOSE_VOCAB, pretty: bool = True) -> str:
        return vocab.to_text(self.tokens, pretty=pretty)


def sample_rng(split: str, seed: int, stream: int, index: int) -> np.random.Generator:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, got {split!r}")
    if min(seed, stream, index) < 0:
        raise ValueError("seed, stream and index must be non-negative")
    return np.random.default_rng(np.random.SeedSequence([SPLITS[split], int(seed), int(stream), int(index)]))


STRIDE_CHILD = 6  # spawn key of the stride generator (fixed mode's six step generators use 0-5)


def stride_rng(split: str, seed: int, stream: int, index: int) -> np.random.Generator:
    """The generator of a sample's stride draws: independent of everything else the sample draws."""
    return np.random.default_rng(np.random.SeedSequence([SPLITS[split], int(seed), int(stream), int(index)],
                                                        spawn_key=(STRIDE_CHILD,)))


# Namespace of the per-batch generators (first word of their seed; the samples' is the split's 0-2)
BATCH_NAMESPACE = 1000


def batch_rng(split: str, seed: int, stream: int, batch: int) -> np.random.Generator:
    """Generator of batch number `batch` of (split, seed, stream): independent of every sample's."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, got {split!r}")
    if min(seed, stream, batch) < 0:
        raise ValueError("seed, stream and batch must be non-negative")
    return np.random.default_rng(np.random.SeedSequence(
        [BATCH_NAMESPACE + SPLITS[split], int(seed), int(stream), int(batch)]))


def batch_edges(config: TaskConfig, seed: int, batch: int, split: str = "train", stream: int = 0) -> int:
    """Edge count shared by the samples of batch `batch`, drawn from total_edges with the batch's own
    generator: it doesn't depend on anything the samples draw (depths, branchings, ...)."""
    config.check_batch_edges()
    return config.total_edges.sample(batch_rng(split, seed, stream, batch))


def make_batch(config: TaskConfig, seed: int, batch: int, batch_size: int, split: str = "train",
               stream: int = 0, vocab: Vocab = VOCAB) -> List["Sample"]:
    """Batch number `batch`: samples batch*B ... batch*B + B - 1, all with the batch's edge count."""
    edges = batch_edges(config, seed, batch, split, stream)
    return [make_sample(config, seed, k, split, stream, vocab, total_edges=edges)
            for k in range(batch * batch_size, (batch + 1) * batch_size)]


def _fits(size: int, remaining: int, t: int) -> bool:
    """A padding component of `size` edges fits; with terminal edges (t = 1) it must not leave
    exactly 1 edge, which no component can fill."""
    return size <= remaining and (not t or remaining - size != 1)


def _filler_shape(r: int, config: TaskConfig, rng: np.random.Generator):
    """(depth, branching) with (depth + t) * branching == r, as close to the distractor shapes as
    possible; with terminal edges and r = 1, (0, 1): an isolated node and its terminal edge."""
    t = config.term
    shapes = [(r // b - t, b) for b in range(1, r + 1) if r % b == 0 and r // b - t >= 1]
    if not shapes:
        return 0, 1
    depths, branchings = set(config.d_depth.support), set(config.d_branching.support)
    for keep in (lambda d, b: d in depths and b in branchings,
                 lambda d, b: b in branchings and config.d_depth.min <= d <= config.d_depth.max,
                 lambda d, b: b in branchings,
                 lambda d, b: config.d_depth.min <= d <= config.d_depth.max,
                 lambda d, b: True):
        good = [s for s in shapes if keep(*s)]
        if good:
            return good[int(rng.integers(len(good)))]


def _components(config: TaskConfig, rng: np.random.Generator, total_edges: Optional[int] = None) -> List[Component]:
    t = config.term
    comps = []
    for _ in range(config.num_queries.sample(rng)):
        d, b = config.depth.sample(rng), config.branching.sample(rng)
        comps.append(Component("query", d, b, int(rng.integers(b)), term=t))
    for _ in range(config.num_distractors.sample(rng)):
        d, b = config.d_depth.sample(rng), config.d_branching.sample(rng)
        comps.append(Component("distractor", d, b, int(rng.integers(b)), term=t))
    edges = sum(c.num_edges for c in comps)
    if config.total_edges is not None:
        target = config.total_edges.sample(rng)  # drawn even when overridden: the later draws stay the same
        if total_edges is not None:
            assert edges + config.extra_edges <= total_edges, (
                f"{edges + config.extra_edges} edges needed, more than the batch's {total_edges}; "
                f"TaskConfig.check_batch_edges should have refused this config")
            target = total_edges
        target -= config.extra_edges  # the absorbing edges' share of the count
        remaining = max(target, edges) - edges
        failures = 0
        while remaining > 0:
            d, b = config.d_depth.sample(rng), config.d_branching.sample(rng)
            if _fits(config.component_edges(d, b), remaining, t):
                comps.append(Component("padding", d, b, int(rng.integers(b)), term=t))
                remaining -= config.component_edges(d, b)
                failures = 0
                continue
            failures += 1
            if failures >= PADDING_ATTEMPTS:
                d, b = _filler_shape(remaining, config, rng)
                comps.append(Component("filler", d, b, None, term=t))
                remaining = 0
    return comps


def _pad(comps: List[Component], remaining: int, config: TaskConfig, rng: np.random.Generator) -> None:
    """Fixed mode: target-less padding components of distractor shapes while they fit, then the filler."""
    t = config.term
    failures = 0
    while remaining > 0:
        d, b = config.d_depth.sample(rng), config.d_branching.sample(rng)
        if _fits(config.component_edges(d, b), remaining, t):
            comps.append(Component("padding", d, b, None, term=t))
            remaining -= config.component_edges(d, b)
            failures = 0
            continue
        failures += 1
        if failures >= PADDING_ATTEMPTS:
            d, b = _filler_shape(remaining, config, rng)
            comps.append(Component("filler", d, b, None, term=t))
            remaining = 0


def _components_fixed(config: TaskConfig, rngs: dict, total_edges: Optional[int]) -> List[Component]:
    """Fixed mode: num_queries queried components and num_targets - num_queries distractors, all
    shapes drawn first; then the distractors are trimmed to the budget (trim_edges, else the edge
    count), never the queried components and never a depth; then target-less padding up to the
    edge count. Each step has its own generator, so two configs that differ only in a later step
    (the companion pairs) share everything drawn before it."""
    rng = rngs["shapes"]
    t = config.term
    if config.uniform_shape:
        return _components_uniform(config, rngs, total_edges)
    comps = []
    for _ in range(config.num_queries.sample(rng)):
        d, b = config.depth.sample(rng), config.branching.sample(rng)
        comps.append(Component("query", d, b, int(rng.integers(b)), drawn_branching=b, term=t))
    num_targets = config.num_targets.sample(rng)
    distractors = []
    for _ in range(num_targets - len(comps)):
        d, b = config.d_depth.sample(rng), config.d_branching.sample(rng)
        distractors.append(Component("distractor", d, b, None, drawn_branching=b, term=t))
    target = config.total_edges.sample(rng) if config.total_edges is not None else None
    if total_edges is not None:
        target = total_edges
    query_edges = sum(c.num_edges for c in comps)
    if target is not None:
        reserve = config.extra_edges  # the absorbing edges' share of the count
        target -= reserve
        floor = query_edges + sum(c.depth + t for c in distractors)  # distractors as single chains
        if total_edges is not None:
            assert floor <= total_edges - reserve, (
                f"{floor + reserve} edges needed, more than the batch's {total_edges}; "
                f"TaskConfig.check_batch_edges should have refused this config")
        target = max(target, floor)
        budget = (max(min(config.trim_edges - reserve, target), floor) if config.trim_edges is not None
                  else target)
        trim = rngs["trim"]
        size = query_edges + sum(c.num_edges for c in distractors)
        while size > budget:  # remove one dead-end branch of a random distractor with b > 1
            cands = [c for c in distractors if c.branching > 1]
            c = cands[int(trim.integers(len(cands)))]
            c.branching -= 1
            size -= c.depth + t
    for c in distractors:  # the target's branch, among the branches that remain
        c.target_branch = int(rngs["trim"].integers(c.branching))
    comps += distractors
    if target is not None:
        _pad(comps, target - sum(c.num_edges for c in comps), config, rngs["pad"])
    return comps


def _components_uniform(config: TaskConfig, rngs: dict, total_edges: Optional[int]) -> List[Component]:
    """Fixed mode with uniform_shape: one (depth, branching) for the whole sample; num_queries
    queried components, num_targets - num_queries distractors and target-less padding, all of that
    shape, then the filler with the remainder (no target). Nothing is trimmed (TaskConfig refuses an
    edge count below the untrimmed worst case)."""
    rng, t = rngs["shapes"], config.term
    if config.dead_end_shorter:
        return _components_dead_ends(config, rngs, total_edges)
    if config.proposal:
        return _components_proposal(config, rngs, total_edges)
    d, b = config.depth.sample(rng), config.branching.sample(rng)
    q = config.num_queries.sample(rng)
    num_targets = config.num_targets.sample(rng)
    dt = int(config.dead_end_terminals)
    comps = [Component("query", d, b, int(rng.integers(b)), drawn_branching=b, term=t, dead_term=dt)
             for _ in range(q)]
    comps += [Component("distractor", d, b, int(rngs["trim"].integers(b)), drawn_branching=b, term=t, dead_term=dt)
              for _ in range(num_targets - q)]
    target = config.total_edges.sample(rng) if config.total_edges is not None else None
    if total_edges is not None:
        target = total_edges
    if target is None:
        return comps
    remaining = target - config.extra_edges - sum(c.num_edges for c in comps)
    assert remaining >= 0, f"{target - remaining} edges needed, more than {target}; TaskConfig should have refused this"
    size = Component("padding", d, b, None, term=t, dead_term=dt).num_edges
    while _fits(size, remaining, t or dt):
        comps.append(Component("padding", d, b, None, drawn_branching=b, term=t, dead_term=dt))
        remaining -= size
    if remaining > 0:
        comps.append(_filler(remaining, config, rngs["pad"]))
    return comps


def _components_proposal(config: TaskConfig, rngs: dict, total_edges: Optional[int]) -> List[Component]:
    """proposal (config.py): one walk depth h per sample; every component has two branches from its
    source, the named one of walk depth h and the other of walk depth h' (PROPOSAL_OTHER). A branch
    of walk depth w ending at the target has w + 1 nodes; a dead end, w nodes and its "> ⊥". Each
    component with a target draws its side: the named branch is the target's (success) or the
    dead end (failure). Queries, then distractors (num_targets - num_queries; drawn the same way,
    their side never asked), then target-less padding (two dead ends, of walk depths h and h') while
    it fits, then the filler with the remainder."""
    rng = rngs["shapes"]
    h = config.depth.sample(rng)
    q = config.num_queries.sample(rng)
    num_targets = config.num_targets.sample(rng)
    lo, hi = PROPOSAL_OTHER

    def comp(kind: str, r: np.random.Generator) -> Component:
        other = int(r.integers(lo, hi + 1))
        if kind == "padding":
            return Component(kind, h, 2, None, drawn_branching=2, lengths=[h, other], dead_term=1)
        success = bool(r.integers(2))
        walk_path, walk_dead = (h, other) if success else (other, h)
        return Component(kind, h, 2, 0, drawn_branching=2, lengths=[walk_path + 1, walk_dead], dead_term=1,
                         proposed=0 if success else 1)
    comps = [comp("query", rng) for _ in range(q)]
    comps += [comp("distractor", rngs["trim"]) for _ in range(num_targets - q)]
    target = config.total_edges.sample(rng) if config.total_edges is not None else None
    if total_edges is not None:
        target = total_edges
    if target is None:
        return comps
    remaining = target - config.extra_edges - sum(c.num_edges for c in comps)
    assert remaining >= 0, f"{target - remaining} edges needed, more than {target}; TaskConfig should have refused this"
    failures = 0
    while remaining > 0:
        c = comp("padding", rngs["pad"])
        if _fits(c.num_edges, remaining, 1):
            comps.append(c)
            remaining -= c.num_edges
            failures = 0
            continue
        failures += 1
        if failures >= PADDING_ATTEMPTS:
            comps.append(_filler(remaining, config, rngs["pad"]))
            remaining = 0
    return comps


def _filler(r: int, config: TaskConfig, rng: np.random.Generator) -> Component:
    """The target-less filler of r edges; with dead_end_terminals each of its branches ends in "> ⊥"
    (r = 1: an isolated node and its "> ⊥")."""
    dt = int(config.dead_end_terminals)
    if not dt:
        fd, fb = _filler_shape(r, config, rng)
        return Component("filler", fd, fb, None, term=config.term)
    shapes = [(r // b - 1, b) for b in range(1, r + 1) if r % b == 0 and r // b - 1 >= 1]
    fd, fb = shapes[int(rng.integers(len(shapes)))] if shapes else (0, 1)
    return Component("filler", fd, fb, None, dead_term=1)


def _components_dead_ends(config: TaskConfig, rngs: dict, total_edges: Optional[int]) -> List[Component]:
    """uniform_shape with dead_end_shorter: one (depth d, branching b) per sample (b = 1 at d = 1);
    in every component one branch of length d (the target's, in a component with a target) and the
    others of lengths drawn from 1 ... d - 1, each. num_queries queried components, num_targets -
    num_queries distractors, then target-less padding of the same shapes while it fits, then the
    filler with the remainder."""
    rng, dt = rngs["shapes"], int(config.dead_end_terminals)
    d, b = config.depth.sample(rng), config.branching.sample(rng)
    if d == 1:
        b = 1
    q = config.num_queries.sample(rng)
    num_targets = config.num_targets.sample(rng)

    def comp(kind: str, with_target: bool, r: np.random.Generator) -> Component:
        if config.fork_tree:
            t = fork_tree.build(d, lambda n: int(r.integers(n)))
            return Component(kind, d, len(t.leaves), t.leaves.index(t.target_leaf) if with_target else None,
                             drawn_branching=len(t.leaves), dead_term=dt, tree=t)
        long = int(r.integers(b))
        lengths = [d if k == long else int(r.integers(1, d)) for k in range(b)]
        return Component(kind, d, b, long if with_target else None, drawn_branching=b, lengths=lengths,
                         dead_term=dt)
    comps = [comp("query", True, rng) for _ in range(q)]
    comps += [comp("distractor", True, rngs["trim"]) for _ in range(num_targets - q)]
    target = config.total_edges.sample(rng) if config.total_edges is not None else None
    if total_edges is not None:
        target = total_edges
    if target is None:
        return comps
    remaining = target - config.extra_edges - sum(c.num_edges for c in comps)
    assert remaining >= 0, f"{target - remaining} edges needed, more than {target}; TaskConfig should have refused this"
    failures = 0
    while remaining > 0:
        c = comp("padding", False, rngs["pad"])
        if _fits(c.num_edges, remaining, dt):
            comps.append(c)
            remaining -= c.num_edges
            failures = 0
            continue
        failures += 1
        if failures >= PADDING_ATTEMPTS:
            comps.append(_filler(remaining, config, rngs["pad"]))
            remaining = 0
    return comps


def make_sample(config: TaskConfig, seed: int, index: int, split: str = "train", stream: int = 0,
                vocab: Vocab = VOCAB, total_edges: Optional[int] = None) -> Sample:
    """Sample number `index` of the stream (split, seed, stream): a pure function of its arguments.
    total_edges: the edge count to use instead of the sample's own draw (the batch's, see make_batch)."""
    if config.fixed:
        root = np.random.SeedSequence([SPLITS[split], int(seed), int(stream), int(index)])
        sample_rng(split, seed, stream, index)  # argument checks
        rngs = dict(zip(("shapes", "trim", "pad", "names", "order", "queries"),
                        (np.random.default_rng(c) for c in root.spawn(6))))
        comps = _components_fixed(config, rngs, total_edges)
        rng = rngs["order"]
        names_rng, lists_rng = rngs["names"], rngs["queries"]
    else:
        rng = sample_rng(split, seed, stream, index)
        comps = _components(config, rng, total_edges)
        names_rng = lists_rng = rng

    # Node names, drawn without replacement from the pool
    num_nodes = sum(c.num_nodes for c in comps)
    assert num_nodes <= config.pool_size, f"{num_nodes} nodes > pool of {config.pool_size}"
    names = [vocab.node(int(i)) for i in names_rng.permutation(config.pool_size)[:num_nodes]]
    it = iter(names)
    for c in comps:
        c.source = next(it)
        if c.tree is not None:
            c.names = [c.source] + [next(it) for _ in range(len(c.tree.parents) - 1)]
            c.branches = [[c.names[i] for i in route] for route in c.tree.chains()]
            continue
        c.branches = [[next(it) for _ in range(c.lengths[k] if c.lengths is not None else c.depth)]
                      for k in range(c.branching)]

    # Edges: one sequence per branch, ordered as configured
    # (with terminal edges, each branch's last edge goes from its end to ⊥, or ★ for the target's branch)
    branch_edges = []
    for c in comps:
        if c.tree is not None:  # one sequence: the tree's edges, then "> ⊥" after every dead leaf
            seq = [(c.names[par], c.names[i]) for i, par in enumerate(c.tree.parents) if i]
            seq += [(c.names[leaf], DEAD_END) for k, leaf in enumerate(c.tree.leaves) if k != c.target_branch]
            branch_edges.append(seq)
            continue
        for k, br in enumerate(c.branches):
            seq = list(zip([c.source] + br[:-1], br))
            if config.terminal_edges:
                seq.append(((br or [c.source])[-1], TARGET_END if k == c.target_branch else DEAD_END))
            elif c.dead_term and k != c.target_branch:
                seq.append(((br or [c.source])[-1], DEAD_END))
            branch_edges.append(seq[::-1] if config.edge_order == "reverse" else seq)
    if config.absorbing_terminals:  # one sequence each, ordered among the others like a branch
        branch_edges += [[(DEAD_END, DEAD_END)], [(TARGET_END, TARGET_END)]]
    if config.dead_end_absorbing:  # "⊥ > ⊥", likewise
        branch_edges.append([(DEAD_END, DEAD_END)])
    if config.target_self_loops:  # "t > t" per target, likewise
        branch_edges += [[(c.branches[c.target_branch][-1],) * 2] for c in comps if c.target_branch is not None]
    if config.edge_order == "random":
        flat = [e for seq in branch_edges for e in seq]
        edges = [flat[i] for i in rng.permutation(len(flat))]
    else:
        # Random interleaving that keeps each branch's own order
        labels = np.repeat(np.arange(len(branch_edges)), [len(s) for s in branch_edges])
        rng.shuffle(labels)
        cursor = [0] * len(branch_edges)
        edges = []
        for lab in labels:
            edges.append(branch_edges[lab][cursor[lab]])
            cursor[lab] += 1
    edge_pos = {e: i for i, e in enumerate(edges)}

    # Canonical branch order: by the position of each branch's first edge
    for c in comps:
        if c.depth == 0 or c.tree is not None:  # the isolated filler node; fork trees keep their leaf order
            continue
        order = sorted(range(c.branching), key=lambda k: edge_pos[(c.source, c.branches[k][0])])
        if c.target_branch is not None:
            c.target_branch = order.index(c.target_branch)
        if c.proposed is not None:
            c.proposed = order.index(c.proposed)
        c.branches = [c.branches[k] for k in order]

    targets = [c.branches[c.target_branch][-1] for c in comps if c.target_branch is not None]
    targets = [targets[i] for i in lists_rng.permutation(len(targets))]
    queried = [c for c in comps if c.kind == "query"]
    queried = [queried[i] for i in lists_rng.permutation(len(queried))]  # query order independent of the graph

    # Tokens
    toks, roles, qidx, qd, qb, pred, mask = [], [], [], [], [], [], []

    def emit(ids, role=ROLE_OTHER, q=-1, d=0, b=0, m=False, role_list=None):
        for k, t in enumerate(ids):
            r = role_list[k] if role_list is not None else role
            pred.append(len(toks) - 1 if r == ROLE_FINAL else -1)
            toks.append(t)
            roles.append(r)
            qidx.append(q)
            qd.append(d)
            qb.append(b)
            mask.append(m and r != ROLE_STRIDE)  # stride tokens are given, never predicted

    step = None
    if config.stride_mix is not None and config.answer_format == "dfs_term":
        steps, probs = config.step_tokens()
        srng = stride_rng(split, seed, stream, index)
        step = lambda: int(steps[srng.choice(len(steps), p=probs)])  # noqa: E731

    emit([BOS])
    target_block = [TARGETS] + targets
    if config.targets_position == "before":
        emit(target_block)
    pair = config.syntax == "pair"
    for s, t in edges:
        emit([s, t, SEP] if pair else [s, ARROW, t])
    if config.targets_position == "after":
        emit(target_block)
    queries = []
    for qi, c in enumerate(queried):
        prompt_pos = len(toks)
        if config.proposal:
            emit([QUERY, c.source, PROPOSE, c.branches[c.proposed][0], ASK], q=qi, d=c.depth, b=c.branching)
        else:
            emit([QUERY, c.source] if pair else [QUERY, c.source, ASK], q=qi, d=c.depth, b=c.branching)
        if config.proposal:  # where the walk from the named child ends
            success = c.proposed == c.target_branch
            ids, rls = [c.branches[c.target_branch][-1] if success else DEAD_END], [ROLE_FINAL]
        elif c.tree is not None and config.answer_format == "dfs_dead":
            kids = {}
            for i, par in enumerate(c.tree.parents[1:], 1):
                kids.setdefault(c.names[par], []).append(c.names[i])
            for u, vs in kids.items():
                vs.sort(key=lambda v, u=u: edge_pos[(u, v)])
            ids, rls = dfs_dead_tree(kids, c.source, c.names[c.tree.target_leaf])
        else:
            ids, rls = answer_tokens(config.answer_format, c.branches, c.target_branch, c.source, step)
        answer_start = len(toks)
        emit(ids, q=qi, d=c.depth, b=c.branching, m=True, role_list=rls)
        answer_end = len(toks)
        emit([SEP if qi < len(queried) - 1 else EOS], role=ROLE_END, q=qi, d=c.depth, b=c.branching, m=True)
        path = c.branches[c.target_branch]
        meta = {"source": c.source, "target": path[-1], "path": list(path), "depth": c.depth,
                "branching": c.branching, "branch_order": [br[0] for br in c.branches]}
        if config.dead_end_shorter or config.dead_end_terminals:  # (only there: older samples' metadata unchanged)
            meta.update(branches=[list(br) for br in c.branches], target_branch=c.target_branch)
        if config.proposal:
            br, success = c.branches[c.proposed], c.proposed == c.target_branch
            meta.update(proposed=br[0], proposed_branch=c.proposed, outcome="success" if success else "failure",
                        terminal=ids[0], walk=list(br) + ([] if success else [DEAD_END]))
        queries.append(dict(meta, prompt_pos=prompt_pos, answer_start=answer_start, answer_end=answer_end))

    distractors = [{"depth": c.depth, "drawn_branching": c.drawn_branching or c.branching, "branching": c.branching}
                   for c in comps if c.kind != "query" and c.target_branch is not None]
    removed = sum(x["drawn_branching"] - x["branching"] for x in distractors)
    return Sample(
        tokens=np.asarray(toks, dtype=np.int32), loss_mask=np.asarray(mask, dtype=bool),
        query_index=np.asarray(qidx, dtype=np.int16), depth=np.asarray(qd, dtype=np.int16),
        branching=np.asarray(qb, dtype=np.int16), role=np.asarray(roles, dtype=np.int8),
        pred_pos=np.asarray(pred, dtype=np.int32), queries=queries, num_edges=len(edges),
        num_components=len(comps), num_targets=len(targets), key=(split, seed, stream, index),
        trimmed=removed > 0, branches_removed=removed, distractors=distractors)
