"""Fork trees (TaskConfig.fork_tree; looped_lm/extrap README "More forks: wider frontiers"): components
with forks along the path, and decoy forks in the dead ends, so that at every fork of the path the two
children are alike in shape.

A component is a binary tree with 2-4 leaves, one of the shapes in SHAPES (nested pairs, None a leaf):
  S2  = (leaf, leaf)                      one fork
  S3  = ((leaf, leaf), leaf)              two forks
  S4b = ((leaf, leaf), (leaf, leaf))      three forks, balanced
  S4c = (((leaf, leaf), leaf), leaf)      three forks, a caterpillar
- Depths: the root is the source x at depth 0. An internal child of a fork at depth j is one node at
  depth j + 1, itself a fork; forks therefore sit at depths 0, 1, 2 by their level in the shape.
- The target's leaf: a fair coin at every fork from the root picks the child on the path; the leaf
  reached is a chain to the target at depth d. Every other leaf is a dead end: a chain of length
  l uniform on 1 ... d - 1 - j (j the depth of its fork), then "> ⊥". So the shape on either side of
  a fork of the path is the same in distribution: only the leaves' lengths tell the sides apart, and
  every dead end ends before depth d.
- Feasible shapes at depth d: those whose forks are at depths <= d - 3 (levels <= d - 2). A fork at
  d - 2 would have its path child's successor be the target and its dead sibling end at once. d <= 2:
  no fork (a chain); d = 3: S2; d = 4: S2, S3, S4b; d >= 5: all four. Drawn uniformly.
- Frontier width (the nodes at a depth) <= the leaves <= 4.
A target-less (padding) component has the same shape; its coin-picked leaf has length d - j and ends
in "> ⊥" too.

Draws go through a chooser (choose(n) -> 0 ... n - 1), so that outcomes() enumerates every outcome with
its exact probability.
"""
from fractions import Fraction
from typing import Callable, List, NamedTuple, Optional

SHAPES = {"S2": (None, None), "S3": ((None, None), None), "S4b": ((None, None), (None, None)),
          "S4c": (((None, None), None), None)}


def levels(shape) -> int:
    """Forks on the longest root-to-leaf route."""
    return 0 if shape is None else 1 + max(levels(shape[0]), levels(shape[1]))


def feasible(d: int) -> List[str]:
    """The shapes drawn at depth d (module docstring); [] for a chain."""
    return [k for k, s in SHAPES.items() if levels(s) <= d - 2]


class Tree(NamedTuple):
    shape: Optional[str]      # None: a chain (no fork)
    parents: List[int]        # per node, its parent's index; node 0 the source (-1)
    depth: List[int]          # per node
    leaves: List[int]         # leaf node indices
    target_leaf: int          # the coin-picked leaf (the target's, in a component with a target)

    def chains(self) -> List[List[int]]:
        """Per leaf, its route from the source (node indices, the source left out)."""
        out = []
        for leaf in self.leaves:
            route, u = [], leaf
            while u != 0:
                route.append(u)
                u = self.parents[u]
            out.append(route[::-1])
        return out

    def num_edges(self, dead_term: int, with_target: bool) -> int:
        """Tree edges, and "> ⊥" after every dead leaf (every leaf without a target)."""
        dead = len(self.leaves) - int(with_target)
        return len(self.parents) - 1 + dead_term * dead

    def forks(self) -> List[int]:
        """The fork nodes (two children)."""
        kids = [0] * len(self.parents)
        for p in self.parents[1:]:
            kids[p] += 1
        return [i for i, k in enumerate(kids) if k == 2]


def build(d: int, choose: Callable[[int], int]) -> Tree:
    """One draw at depth d (module docstring)."""
    parents, depth, leaves = [-1], [0], []
    target = [None]
    names = feasible(d)
    if not names:  # a chain of d nodes
        for t in range(d):
            parents.append(t)
            depth.append(t + 1)
        return Tree(None, parents, depth, [d], d)
    name = names[choose(len(names))]

    def chain(start: int, j: int, length: int) -> int:
        u = start
        for t in range(length):
            parents.append(u)
            depth.append(j + 1 + t)
            u = len(parents) - 1
        return u

    def grow(sub, node: int, j: int, on_path: bool) -> None:
        path_child = choose(2) if on_path else -1
        for ci, child in enumerate(sub):
            here = on_path and ci == path_child
            if child is None:
                length = d - j if here else 1 + choose(d - 1 - j)
                leaf = chain(node, j, length)
                leaves.append(leaf)
                if here:
                    target[0] = leaf
            else:
                parents.append(node)
                depth.append(j + 1)
                grow(child, len(parents) - 1, j + 1, here)
    grow(SHAPES[name], 0, 0, True)
    return Tree(name, parents, depth, leaves, target[0])


class _More(Exception):
    def __init__(self, n):
        self.n = n


def outcomes(d: int) -> list:
    """Every outcome of build(d) with its probability: [(Fraction, Tree)]."""
    out, stack = [], [[]]
    while stack:
        prefix = stack.pop()
        seen = []

        def choose(n, prefix=prefix, seen=seen):
            if len(seen) < len(prefix):
                seen.append(n)
                return prefix[len(seen) - 1]
            raise _More(n)
        try:
            tree = build(d, choose)
        except _More as e:
            stack += [prefix + [v] for v in range(e.n)]
            continue
        p = Fraction(1)
        for n in seen:
            p /= n
        out.append((p, tree))
    return out


def max_edges(d: int, dead_term: int, with_target: bool = True) -> int:
    """The most edges of a component at depth d."""
    return max(t.num_edges(dead_term, with_target) for _, t in outcomes(d))


def frontier_widths(tree: Tree, d: int) -> List[int]:
    """|F_k| for k = 0 ... d: the nodes at depth k (a leaf's chain ends at its leaf)."""
    w = [0] * (d + 1)
    for k in tree.depth:
        w[k] += 1
    return w
