"""Task configuration: the knobs of one data stream or evaluation set, saved as JSON."""
import dataclasses
import itertools
import json
import warnings
from typing import Any, List, Optional

import numpy as np

from .vocab import ARROW, NODE_POOL, STRIDES, stride_token

STEP_NAMES = [">"] + STRIDES  # the keys of stride_mix

EDGE_ORDERS = ("random", "reverse", "forward")
TARGET_POSITIONS = ("after", "before")
ANSWER_FORMATS = ("direct", "path", "frontier", "dfs", "dfs_sep", "dfs_term", "dfs_dead", "copy")
TARGETS_MODES = ("per_component", "fixed")
SYNTAXES = ("arrow", "pair")
PROPOSAL_OTHER = (1, 4)  # proposal: the walk depth of the branch the query doesn't name, uniform over lo ... hi


class Dist:
    """A distribution over positive integers.

    Spec forms (JSON): an int (constant), a list of ints (uniform over them),
    {"range": [lo, hi]} (uniform over lo..hi inclusive), or {"values": [...], "probs": [...]}.
    """

    def __init__(self, values: List[int], probs: Optional[List[float]] = None, spec: Any = None):
        if not values:
            raise ValueError("a distribution needs at least one value")
        self.values = np.asarray([int(v) for v in values], dtype=np.int64)
        if probs is None:
            self.probs = None
        else:
            p = np.asarray(probs, dtype=np.float64)
            if p.shape != self.values.shape or (p < 0).any() or p.sum() <= 0:
                raise ValueError(f"invalid probabilities {probs} for values {values}")
            self.probs = p / p.sum()
        self.spec = spec if spec is not None else self._default_spec()

    def _default_spec(self):
        if self.probs is None:
            return [int(v) for v in self.values]
        return {"values": [int(v) for v in self.values], "probs": [float(p) for p in self.probs]}

    @classmethod
    def from_spec(cls, spec: Any) -> "Dist":
        if isinstance(spec, Dist):
            return spec
        if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
            return cls([int(spec)], spec=int(spec))
        if isinstance(spec, (list, tuple)):
            return cls(list(spec), spec=list(spec))
        if isinstance(spec, dict) and "range" in spec:
            lo, hi = spec["range"]
            if lo > hi:
                raise ValueError(f"empty range {spec}")
            return cls(list(range(int(lo), int(hi) + 1)), spec={"range": [int(lo), int(hi)]})
        if isinstance(spec, dict) and "values" in spec:
            return cls(spec["values"], spec.get("probs"), spec=spec)
        raise ValueError(f"cannot read a distribution from {spec!r}")

    def sample(self, rng: np.random.Generator) -> int:
        if len(self.values) == 1:
            return int(self.values[0])
        return int(rng.choice(self.values, p=self.probs))

    @property
    def support(self) -> List[int]:
        if self.probs is None:
            return sorted(set(int(v) for v in self.values))
        return sorted(set(int(v) for v, p in zip(self.values, self.probs) if p > 0))

    @property
    def min(self) -> int:
        return min(self.support)

    @property
    def max(self) -> int:
        return max(self.support)

    def __repr__(self):
        return f"Dist({self.spec})"


def _dist_or_none(x):
    return None if x is None else Dist.from_spec(x)


@dataclasses.dataclass
class TaskConfig:
    """Knobs of the task. Distributions are sampled per sample (num_queries, num_targets,
    num_distractors, total_edges) or per component (depth, branching; distractor_* for the
    distractor components).

    targets_mode: how many targets a sample has (README, "Component shapes"):
        per_component: num_distractors distractors, and every padding component carries a target
                       too, so the number of targets grows with the edge count (the original mode);
        fixed: num_targets targets per sample (num_queries queried components and the rest
               distractors); distractors are trimmed (dead-end branches removed) when the edge
               count is short, and padding components carry no target.
    depth: edges from a source to the end of each of its paths (a path has depth - 1 intermediate nodes)
    branching: paths leaving a source (one ends at a target, the others at dead ends)
    num_queries: queried sources per sample
    num_targets: (fixed) targets per sample, >= num_queries + 1
    num_distractors: (per_component) unqueried components with a target, before padding
    distractor_depth, distractor_branching: their shape distributions (None: same as the queries)
    total_edges: None, or the edge count to reach with padding components
                 (the larger of this and the edges the sample needs anyway)
    trim_edges: (fixed, optional) the edge budget the distractors are trimmed to, when it should be
                smaller than total_edges (the rest is padding); None: total_edges
    edge_order: random | reverse (each edge after its successor) | forward (each edge before it)
    targets_position: after | before the edges
    answer_format: direct | path | frontier | dfs | dfs_sep (dfs with ">" between the nodes of a
                   branch) | dfs_term (dfs_sep with each branch ending in "> ⊥" or "> ★"; needs
                   terminal_edges) | copy (a pipeline check: the answer is the
                   queried name itself, the token right after "Q:")
    terminal_edges: every branch end gets one more edge, to "⊥" (a dead end) or "★" (a target), in
                    every component; these edges count toward the edge count. Off by default, and
                    then left out of the saved config, so existing configs are unchanged.
    absorbing_terminals: (needs terminal_edges) one edge "⊥ > ⊥" and one "★ > ★" per sample,
                    shuffled with the others and counted in the edge count, so that a walk past a
                    branch's end stays on its terminal. The data use STRIDE_VOCAB. Off by default
                    (and then left out of the saved config).
    stride_mix: (needs absorbing_terminals; used by dfs_term answers, ignored by the other formats)
                the distribution of each step of a branch after its first node, as
                {step token: probability} over ">" (one hop, the plain dfs_term separator) and
                ">1" ... ">8" (k hops; ">1" is one hop with its own token): ">k x" writes the node
                k hops ahead of the node written before, or the branch's terminal when the walk
                reaches it (through the absorbing edge past it). Each step is drawn independently,
                with a generator of its own, so configs that differ only here have the same graphs
                and queries. None (default, left out of the saved config): every step is ">".
    syntax: how edges and query prompts are written. arrow (default): edges "x > t", prompts
            "Q: x ?", the answer after "?". pair: edges "x t ;", prompts "Q: x", the answer right
            after x, so that one lookup is the classic two-part induction circuit (the answer's
            position has x as its predecessor, like the destination of the edge "x t"). pair
            needs targets_position "after" (a target list before pairs would be ambiguous).
    pool_size: node names are drawn from the first pool_size names of the vocabulary
    uniform_shape: (fixed mode) one (depth, branching) per sample, drawn from depth and branching,
                   for every component: queried, distractors and padding (the filler takes the
                   remainder and has no target). Every target is then at the same depth from its
                   source, so depth_match and branching_root are at chance by construction. Needs
                   no distractor_depth / distractor_branching and no trimming (total_edges at least
                   the untrimmed worst case). Off by default (and then left out of the saved config).
    target_self_loops: (fixed mode, one num_targets value, no terminal_edges) one edge "t > t" on
                   every target, so that a walk past a target stays on it. Each is a one-edge
                   sequence placed among the branches like the absorbing edges (any position with
                   edge_order random; randomly interleaved with forward / reverse). They count
                   toward the edge count (num_targets edges of padding fewer). Off by default (and
                   then left out of the saved config).
    dead_end_shorter: (uniform_shape) the target's branch has the sample's depth d, every dead-end
                   branch a length drawn uniformly from 1 ... d - 1, per branch; at d = 1 no dead end
                   fits, so the component is one branch (branching 1). A target-less padding
                   component has the same branch lengths (no branch ends at a target). Off by
                   default (and then left out of the saved config).
    dead_end_terminals: every branch end that is not a target gets one more edge, "x > ⊥" (a dead
                   end; padding and filler included), and a target none. Unlike terminal_edges it
                   is allowed with target_self_loops (the target's own edge is its self-loop). The
                   answer format dfs_dead needs it. Off by default (and then left out of the saved
                   config).
    fork_tree:     (dead_end_shorter, dead_end_terminals, branching 2, random edge order; answer
                   formats direct and dfs_dead) every component a fork tree (fork_tree.py): forks
                   along the path and decoy forks in the dead ends, 2-4 leaves, every dead end ending
                   before the target's depth. Off by default (and then left out of the saved config).
    dead_end_absorbing: (dead_end_terminals) one edge "⊥ > ⊥" per sample, shuffled with the others and
                   counted in the edge count, so that a walk that reaches ⊥ stays there. Off by default
                   (and then left out of the saved config).
    proposal:      (uniform_shape, dead_end_terminals, dead_end_absorbing, target_self_loops, branching 2,
                   answer format direct, syntax arrow; no dead_end_shorter, no fork_tree) each query
                   names one child c of its source x: the prompt "Q: x try c ?" (vocab.PROPOSE), and the
                   answer is where the walk from c ends, the target t or ⊥. Every component has two
                   branches from its source, one ending at its target (with its self-loop), the other in
                   "> ⊥". depth is the walk depth h of the named branch, counted from c: h hops from c to
                   t (a branch of h + 1 nodes) or to ⊥ (a dead end of h nodes); the other branch's walk
                   depth is drawn from PROPOSAL_OTHER, independent of the side. One h per sample;
                   each component draws its side (the named branch is the target's or the dead end)
                   with probability 1/2, distractors alike (their named branch is never asked);
                   padding has two dead ends of walk depths h and one from PROPOSAL_OTHER. A component
                   then has h + h' + 2 edges either way. The data use PROPOSE_VOCAB. Off by default
                   (and then left out of the saved config).
    """
    name: str = "default"
    depth: Any = 4
    branching: Any = 2
    num_queries: Any = 1
    num_distractors: Any = None  # per_component: None means 1
    targets_mode: str = "per_component"
    num_targets: Any = None
    distractor_depth: Any = None
    distractor_branching: Any = None
    total_edges: Any = None
    trim_edges: Optional[int] = None
    edge_order: str = "random"
    targets_position: str = "after"
    answer_format: str = "direct"
    syntax: str = "arrow"
    pool_size: int = NODE_POOL
    terminal_edges: bool = False
    absorbing_terminals: bool = False
    stride_mix: Optional[dict] = None
    uniform_shape: bool = False
    target_self_loops: bool = False
    dead_end_shorter: bool = False
    dead_end_terminals: bool = False
    fork_tree: bool = False
    dead_end_absorbing: bool = False
    proposal: bool = False

    def __post_init__(self):
        self.depth = Dist.from_spec(self.depth)
        self.branching = Dist.from_spec(self.branching)
        self.num_queries = Dist.from_spec(self.num_queries)
        if self.targets_mode == "per_component" and self.num_distractors is None:
            self.num_distractors = 1
        self.num_distractors = _dist_or_none(self.num_distractors)
        self.num_targets = _dist_or_none(self.num_targets)
        self.distractor_depth = _dist_or_none(self.distractor_depth)
        self.distractor_branching = _dist_or_none(self.distractor_branching)
        self.total_edges = _dist_or_none(self.total_edges)
        self.validate()

    # ---------------------------------------------------------------- derived quantities
    @property
    def d_depth(self) -> Dist:
        return self.distractor_depth if self.distractor_depth is not None else self.depth

    @property
    def d_branching(self) -> Dist:
        return self.distractor_branching if self.distractor_branching is not None else self.branching

    @property
    def fixed(self) -> bool:
        return self.targets_mode == "fixed"

    @property
    def term(self) -> int:
        """Edges per branch beyond its depth: 1 with terminal edges, else 0."""
        return int(self.terminal_edges)

    def component_edges(self, depth: int, branching: int) -> int:
        """Edges of a component of this shape with a target (terminal edges included); with
        dead_end_shorter, at its longest (every dead end of length d - 1)."""
        dead = int(self.dead_end_terminals)
        if self.proposal:  # the named branch at walk depth h, the other at its longest
            return depth + PROPOSAL_OTHER[1] + 2
        if self.fork_tree:
            from .fork_tree import max_edges
            return max_edges(depth, dead)
        if self.dead_end_shorter:
            b = branching if depth > 1 else 1
            return depth + (b - 1) * (depth - 1 + dead)
        return (depth + self.term) * branching + (branching - 1) * dead

    @property
    def extra_edges(self) -> int:
        """Edges outside every component: the two absorbing edges (or "⊥ > ⊥" alone, dead_end_absorbing),
        and the targets' self-loops."""
        loops = self.num_targets.max if self.target_self_loops and self.num_targets is not None else 0
        return 2 * int(self.absorbing_terminals) + int(self.dead_end_absorbing) + loops

    def step_tokens(self):
        """(token ids, probabilities) of the steps of a dfs_term branch (stride_mix; ">" alone if None)."""
        if self.stride_mix is None:
            return [ARROW], [1.0]
        names = [k for k in STEP_NAMES if k in self.stride_mix]
        p = np.asarray([float(self.stride_mix[k]) for k in names])
        return [ARROW if k == ">" else stride_token(int(k[1:])) for k in names], list(p / p.sum())

    def _query_distractor_counts(self):
        """(queries, distractors) pairs the sample can draw."""
        if self.fixed:
            return [(q, t - q) for q, t in itertools.product(self.num_queries.support, self.num_targets.support)]
        return [(q, k) for q, k in itertools.product(self.num_queries.support, self.num_distractors.support)]

    def max_required_edges(self) -> int:
        """The most edges a sample can need, before padding, in the worst case.
        per_component: every queried and distractor component at maximum size.
        fixed: queried components at maximum size, distractors trimmed to single chains of maximum
        depth (trimming takes care of everything above that); with uniform_shape (no trimming),
        every component at maximum size. Terminal edges included."""
        if self.uniform_shape:
            return self.max_untrimmed_edges()
        q_size = self.component_edges(self.depth.max, self.branching.max)
        d_size = self._distractor_floor()
        return max(q * q_size + k * d_size for q, k in self._query_distractor_counts()) + self.extra_edges

    def _distractor_floor(self) -> int:
        return (self.component_edges(self.d_depth.max, 1) if self.fixed
                else self.component_edges(self.d_depth.max, self.d_branching.max))

    def max_untrimmed_edges(self) -> int:
        """The most edges of the queried and distractor components at their drawn shapes."""
        return max(q * self.component_edges(self.depth.max, self.branching.max)
                   + k * self.component_edges(self.d_depth.max, self.d_branching.max)
                   for q, k in self._query_distractor_counts()) + self.extra_edges

    def worst_case_text(self) -> str:
        q_size = self.component_edges(self.depth.max, self.branching.max)
        q, k = max(self._query_distractor_counts(), key=lambda qk: qk[0] * q_size + qk[1] * self._distractor_floor())
        term = ", terminal edges included" if self.terminal_edges else ""
        if self.absorbing_terminals:
            term += ", + 2 absorbing edges"
        if self.dead_end_absorbing:
            term += ", + the edge ⊥ > ⊥"
        if self.target_self_loops:
            term += f", + {self.num_targets.max} target self-loops"
        if self.fixed:
            return (f"{q} queries x {q_size} edges at maximum depth and branching "
                    f"+ {k} distractors as single chains of depth {self.d_depth.max}{term}")
        return (f"{q} queries x {q_size} + {k} distractors x {self._distractor_floor()}, at maximum depth "
                f"and branching{term}")

    def check_batch_edges(self) -> None:
        """Required for one edge count per batch (TrainStream): every edge count in total_edges must fit
        the worst case of the per-sample draws, so the count never has to depend on them."""
        if self.total_edges is None:
            raise ValueError(f"config {self.name!r}: the training stream needs total_edges (one edge count "
                             f"per batch); without it, a sample's length would follow its depths and branchings")
        need = self.max_required_edges()
        if self.total_edges.min < need:
            counts = "num_targets" if self.fixed else "num_distractors"
            raise ValueError(
                f"config {self.name!r}: total_edges starts at {self.total_edges.min}, but a sample can need "
                f"{need} edges ({self.worst_case_text()}). Raise the minimum of total_edges to {need} or more, "
                f"or lower num_queries, {counts}, depth or branching.")

    def max_edges(self) -> int:
        if self.total_edges is None:
            return self.max_untrimmed_edges() if self.fixed else self.max_required_edges()
        return max(self.total_edges.max, self.max_required_edges())

    def max_nodes(self) -> int:
        """Upper bound on the nodes of a sample: edges + components (one source each)."""
        components = self.num_targets.max if self.fixed else self.num_queries.max + self.num_distractors.max
        if self.total_edges is not None:
            min_size = 1 if self.dead_end_shorter else self.d_depth.min * self.d_branching.min
            components += self.total_edges.max // min_size + 1
        return self.max_edges() + components

    def validate(self) -> None:
        if self.edge_order not in EDGE_ORDERS:
            raise ValueError(f"edge_order must be one of {EDGE_ORDERS}, got {self.edge_order!r}")
        if self.targets_position not in TARGET_POSITIONS:
            raise ValueError(f"targets_position must be one of {TARGET_POSITIONS}, got {self.targets_position!r}")
        if self.answer_format not in ANSWER_FORMATS:
            raise ValueError(f"answer_format must be one of {ANSWER_FORMATS}, got {self.answer_format!r}")
        if self.syntax not in SYNTAXES:
            raise ValueError(f"syntax must be one of {SYNTAXES}, got {self.syntax!r}")
        if self.syntax == "pair" and self.answer_format in ("dfs_sep", "dfs_term"):
            raise ValueError(f"answer_format {self.answer_format!r} needs syntax 'arrow': its \">\" mirrors the "
                             f"edges \"x > t\"")
        if not isinstance(self.terminal_edges, bool):
            raise ValueError(f"terminal_edges must be true or false, got {self.terminal_edges!r}")
        if self.answer_format == "dfs_term" and not self.terminal_edges:
            raise ValueError("answer_format 'dfs_term' needs terminal_edges: its branches end with the terminal edge")
        if not isinstance(self.absorbing_terminals, bool):
            raise ValueError(f"absorbing_terminals must be true or false, got {self.absorbing_terminals!r}")
        if self.absorbing_terminals and not self.terminal_edges:
            raise ValueError("absorbing_terminals needs terminal_edges: they continue the terminal edges")
        if self.stride_mix is not None:
            if not self.absorbing_terminals:
                raise ValueError("stride_mix needs absorbing_terminals: a stride may walk past a branch's end")
            if not isinstance(self.stride_mix, dict) or not self.stride_mix:
                raise ValueError(f"stride_mix must be a non-empty object {{step: probability}}, got {self.stride_mix!r}")
            bad = sorted(set(self.stride_mix) - set(STEP_NAMES))
            if bad:
                raise ValueError(f"stride_mix: unknown steps {bad}; steps are {STEP_NAMES}")
            p = [self.stride_mix[k] for k in self.stride_mix]
            if any(not isinstance(x, (int, float)) or isinstance(x, bool) or x < 0 for x in p) or sum(p) <= 0:
                raise ValueError(f"stride_mix: probabilities must be non-negative numbers with a positive sum, "
                                 f"got {self.stride_mix!r}")
        if not isinstance(self.uniform_shape, bool):
            raise ValueError(f"uniform_shape must be true or false, got {self.uniform_shape!r}")
        if self.uniform_shape:
            if self.targets_mode != "fixed":
                raise ValueError("uniform_shape needs targets_mode 'fixed'")
            if self.distractor_depth is not None or self.distractor_branching is not None:
                raise ValueError("uniform_shape: every component takes the sample's depth and branching; "
                                 "distractor_depth and distractor_branching must be unset")
            if self.trim_edges is not None:
                raise ValueError("uniform_shape: no trimming (a trimmed distractor would have fewer branches)")
        for name in ("dead_end_shorter", "dead_end_terminals", "fork_tree", "dead_end_absorbing", "proposal"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false, got {getattr(self, name)!r}")
        if self.dead_end_shorter and not self.uniform_shape:
            raise ValueError("dead_end_shorter needs uniform_shape (one depth per sample, the dead ends shorter)")
        if self.dead_end_terminals and not self.uniform_shape:
            raise ValueError("dead_end_terminals needs uniform_shape (its components are built there)")
        if self.dead_end_terminals and self.terminal_edges:
            raise ValueError("dead_end_terminals and terminal_edges: the dead ends would have two terminal edges")
        if self.answer_format == "dfs_dead" and not self.dead_end_terminals:
            raise ValueError("answer_format 'dfs_dead' needs dead_end_terminals: its dead ends end with \"> ⊥\"")
        if self.fork_tree and not (self.dead_end_shorter and self.dead_end_terminals):
            raise ValueError("fork_tree needs dead_end_shorter and dead_end_terminals")
        if self.fork_tree and (self.branching.support != [2] or self.edge_order != "random"):
            raise ValueError("fork_tree needs branching 2 and edge_order random")
        if self.fork_tree and self.answer_format not in ("direct", "dfs_dead"):
            raise ValueError("fork_tree: answer_format direct or dfs_dead")
        if self.dead_end_absorbing and not self.dead_end_terminals:
            raise ValueError("dead_end_absorbing needs dead_end_terminals: it continues the dead ends' \"> ⊥\"")
        if self.proposal:
            needs = [n for bad, n in ((not self.uniform_shape, "uniform_shape"),
                                      (not self.dead_end_terminals, "dead_end_terminals"),
                                      (not self.dead_end_absorbing, "dead_end_absorbing"),
                                      (not self.target_self_loops, "target_self_loops"),
                                      (self.branching.support != [2], "branching 2"),
                                      (self.answer_format != "direct", "answer_format direct"),
                                      (self.syntax != "arrow", "syntax arrow"),
                                      (self.dead_end_shorter, "no dead_end_shorter"),
                                      (self.fork_tree, "no fork_tree")) if bad]
            if needs:
                raise ValueError("proposal needs " + ", ".join(needs))
        if self.answer_format == "dfs_dead" and self.syntax != "arrow":
            raise ValueError("answer_format 'dfs_dead' needs syntax 'arrow'")
        if not isinstance(self.target_self_loops, bool):
            raise ValueError(f"target_self_loops must be true or false, got {self.target_self_loops!r}")
        if self.target_self_loops:
            if self.targets_mode != "fixed":
                raise ValueError("target_self_loops needs targets_mode 'fixed'")
            if self.num_targets is not None and self.num_targets.min != self.num_targets.max:
                raise ValueError("target_self_loops needs one num_targets value (the self-loops' share of the "
                                 "edge count is fixed)")
            if self.terminal_edges:
                raise ValueError("target_self_loops and terminal_edges: a target would have two out-edges")
        if self.syntax == "pair" and self.targets_position != "after":
            raise ValueError("syntax 'pair' needs targets_position 'after': a target list followed by "
                             "pairs 'x t ;' has no boundary")
        if self.targets_mode not in TARGETS_MODES:
            raise ValueError(f"targets_mode must be one of {TARGETS_MODES}, got {self.targets_mode!r}")
        for name in ("depth", "branching", "num_queries"):
            if getattr(self, name).min < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.d_depth.min < 1 or self.d_branching.min < 1:
            raise ValueError("distractor depth and branching must be >= 1")
        if self.fixed:
            if self.num_targets is None:
                raise ValueError(f"config {self.name!r}: targets_mode 'fixed' needs num_targets")
            if self.num_distractors is not None:
                raise ValueError(f"config {self.name!r}: num_distractors is not used with targets_mode 'fixed' "
                                 f"(the distractors are num_targets - num_queries)")
            if self.num_targets.min < self.num_queries.max + 1:
                raise ValueError(f"config {self.name!r}: num_targets must be >= num_queries + 1 in every sample "
                                 f"(num_targets from {self.num_targets.min}, num_queries up to {self.num_queries.max})")
            if self.trim_edges is not None:
                if self.total_edges is None or self.trim_edges > self.total_edges.min:
                    raise ValueError("trim_edges needs total_edges, and must not exceed its minimum")
                if self.trim_edges < self.max_required_edges():
                    raise ValueError(f"trim_edges {self.trim_edges} is below what a sample can need "
                                     f"({self.max_required_edges()}: {self.worst_case_text()})")
            b_max = max(self.branching.max, self.d_branching.max)
            if self.num_targets.min < b_max:
                warnings.warn(f"config {self.name!r}: num_targets can be {self.num_targets.min}, fewer than the "
                              f"maximum branching {b_max}: backward search from the targets is then cheaper "
                              f"than forward search (README, \"Backward search\")", stacklevel=3)
        else:
            if self.num_targets is not None or self.trim_edges is not None:
                raise ValueError(f"config {self.name!r}: num_targets and trim_edges need targets_mode 'fixed'")
            if self.num_distractors.min < 0:
                raise ValueError("num_distractors must be >= 0")
            if self.num_queries.min + self.num_distractors.min < 2:
                raise ValueError("every sample needs at least 2 targets: num_queries + num_distractors >= 2")
        if self.total_edges is not None and self.total_edges.min < 1:
            raise ValueError("total_edges must be >= 1")
        if self.uniform_shape and self.total_edges is not None and self.total_edges.min < self.max_untrimmed_edges():
            raise ValueError(f"config {self.name!r}: uniform_shape needs total_edges >= {self.max_untrimmed_edges()} "
                             f"(every component at maximum depth and branching), so that nothing is trimmed; "
                             f"got a minimum of {self.total_edges.min}")
        if not 1 <= self.pool_size <= NODE_POOL:
            raise ValueError(f"pool_size must be in 1..{NODE_POOL} (the vocabulary), got {self.pool_size}")
        if self.max_nodes() > self.pool_size:
            raise ValueError(f"config {self.name!r}: up to {self.max_nodes()} nodes per sample, "
                             f"more than the pool of {self.pool_size} names")

    # ---------------------------------------------------------------- (de)serialization
    def to_dict(self) -> dict:
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if f.name in ("terminal_edges", "absorbing_terminals", "stride_mix", "uniform_shape",
                          "target_self_loops", "dead_end_shorter", "dead_end_terminals", "fork_tree",
                          "dead_end_absorbing", "proposal") and not v:
                continue  # left out when off: the configs (and fingerprints) of existing data are unchanged
            out[f.name] = v.spec if isinstance(v, Dist) else v
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "TaskConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def replace(self, **changes) -> "TaskConfig":
        d = self.to_dict()
        d.update(changes)
        return TaskConfig.from_dict(d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1)

    @classmethod
    def load(cls, path: str) -> "TaskConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))
