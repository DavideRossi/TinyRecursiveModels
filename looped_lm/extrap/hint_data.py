"""The hintable walker's pilot (docs/Hintable_walker_proposal.md; README, "Hintable walker, step 1"): the
episodes and the procedural walkers' tables.

One episode:
- The requirement: stage C1's sample (retention_data.lock_sample, streams REQ_STREAM + stream, so never C's
  own), walked to ⊥ by the frozen walker; the required type's embedding goes where C1's key went.
- The tree: stage C's prompt shape (edges edges, num_targets listed targets, "?" at the same slot):
  X > A, X > B, A > A1, A > A2, B > B1, B > B2, a self-loop on each leaf, the four leaves listed; num_targets
  - 4 distractor components of stage A's proposal shape, target-less padding, the filler chain, "⊥ > ⊥";
  edges and targets shuffled; the query "Q: X try A ?" for the first path's child A.
- The labels: the deterministic walker's order ranks children by where their edge sits in the edge list,
  earliest first; A is X's first child and A1 A's first (deterministic), or a coin at X and one at the
  chosen branch (uniform; both coins always drawn, so the stream is the same for both walkers); B1 is B's
  first child by the order, for both walkers.
- The types: two distinct node names absent from both graphs; training draws outside the held-out set
  HELD_OUT_TYPES (256 names, fixed), the held-out sets inside it.
- The latents: r (which type is required), a (which type is on A; B has the other), the working leaves wa,
  wb (0: A1 / B1). The first attempt X > A > A1 succeeds iff r == a and wa == 0. failure_only: redrawn
  until it fails (training).

The hint classes: 0 empty, 1 A, 2 B, 3 A1, 4 A2, 5 B1, 6 B2; the leaves 0 A1, 1 A2, 2 B1, 3 B2.
"""
import itertools

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..dataset_generation.vocab import ARROW, ASK, BOS, DEAD_END, NODE_POOL, PROPOSE, QUERY, TARGETS
from .retention_data import FIRST_NODE, PADDING_ATTEMPTS, _chain_edges, collate, lock_sample

NAMESPACE = 7411           # the tree's own seed namespace
SPLITS = {"train": 0, "eval": 1}
REQ_STREAM = 100           # the requirement's lock_sample stream: REQ_STREAM + stream
HELD_OUT, HELD_OUT_SEED = 256, 7412
CLASSES = ("empty", "A", "B", "A1", "A2", "B1", "B2")
LEAVES = ("A1", "A2", "B1", "B2")
EMPTY, A, B, A1, A2, B1, B2 = range(7)
POLICIES = ("uniform", "deterministic")
TREE_EDGES = 10
_H = None


def held_out_types() -> np.ndarray:
    """The 256 held-out type names (token ids), sorted; fixed, the same for every seed."""
    global _H
    if _H is None:
        _H = np.sort(np.random.default_rng([NAMESPACE, HELD_OUT_SEED]).choice(NODE_POOL, HELD_OUT, replace=False)
                     + FIRST_NODE)
    return _H


def episode(split: str, seed: int, index: int, edges: int = 160, num_targets: int = 8, stream: int = 0,
            policy: str = "deterministic", held_out: bool = False, failure_only: bool = False) -> dict:
    """Episode `index` of (split, seed, stream): a pure function of its arguments (module docstring)."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    if num_targets < 4:
        raise ValueError(f"num_targets must be >= 4, got {num_targets}")
    req = lock_sample(split, seed, index, edges, num_targets, stream=REQ_STREAM + stream)
    ss = np.random.SeedSequence([NAMESPACE, SPLITS[split], int(seed), int(stream), int(index)])
    g_shape, g_names, g_order, g_walk, g_types, g_lat = (np.random.default_rng(s) for s in ss.spawn(6))
    draw = lambda r: int(r.integers(1, 5))  # noqa: E731
    dist = [(draw(g_shape), draw(g_shape)) for _ in range(num_targets - 4)]
    remaining = edges - TREE_EDGES - sum(p + q + 3 for p, q in dist) - 1
    if remaining < 0:
        raise ValueError(f"{edges} edges are too few for the tree and {len(dist)} distractors")
    pads, fails = [], 0
    while remaining > 0 and fails < PADDING_ATTEMPTS:
        p, q = draw(g_shape), draw(g_shape)
        if p + q + 2 <= remaining:
            pads.append((p, q))
            remaining -= p + q + 2
            fails = 0
        else:
            fails += 1
    filler = remaining
    n_nodes = 7 + sum(p + q + 2 for p, q in dist) + sum(1 + p + q for p, q in pads) + filler
    if n_nodes > NODE_POOL:
        raise ValueError(f"{n_nodes} nodes, more than the pool of {NODE_POOL}")
    it = iter((g_names.choice(NODE_POOL, n_nodes, replace=False) + FIRST_NODE).tolist())
    take = lambda k: [next(it) for _ in range(k)]  # noqa: E731
    x, kids = take(1)[0], take(2)
    leaves = [take(2), take(2)]
    E = [(x, kids[0]), (x, kids[1])]
    for k in range(2):
        E += [(kids[k], leaves[k][0]), (kids[k], leaves[k][1]), (leaves[k][0], leaves[k][0]),
              (leaves[k][1], leaves[k][1])]
    targets = leaves[0] + leaves[1]
    for p, q in dist:
        s, tb, db = take(1)[0], take(p + 1), take(q)
        E += list(zip([s] + tb[:-1], tb)) + [(tb[-1], tb[-1])] + [(s, db[0])] + _chain_edges(db)
        targets.append(tb[-1])
    for p, q in pads:
        s, d1, d2 = take(1)[0], take(p), take(q)
        E += [(s, d1[0])] + _chain_edges(d1) + [(s, d2[0])] + _chain_edges(d2)
    if filler:
        E += _chain_edges(take(filler))
    E.append((DEAD_END, DEAD_END))
    assert len(E) == edges, (len(E), edges)
    E = [E[i] for i in g_order.permutation(len(E))]
    targets = [targets[i] for i in g_order.permutation(len(targets))]
    where = {e: i for i, e in enumerate(E)}
    first = lambda parent, cs: min(range(2), key=lambda i: where[(parent, cs[i])])  # noqa: E731
    coins = (int(g_walk.integers(2)), int(g_walk.integers(2)))
    if policy == "deterministic":
        ka = first(x, kids)
        la = first(kids[ka], leaves[ka])
    else:
        ka, la = coins[0], coins[1]
    kb = 1 - ka
    lb = first(kids[kb], leaves[kb])
    nodes = [kids[ka], kids[kb], leaves[ka][la], leaves[ka][1 - la], leaves[kb][lb], leaves[kb][1 - lb]]
    tok = [BOS] + [t for s, u in E for t in (s, ARROW, u)] + [TARGETS] + targets + [QUERY, x, PROPOSE, nodes[0], ASK]

    used = set(tok) | set(req["tok"].tolist())
    H = held_out_types()
    pool = H if held_out else np.setdiff1d(np.arange(NODE_POOL) + FIRST_NODE, H)
    cand = np.asarray([v for v in pool.tolist() if v not in used])
    types = g_types.choice(cand, 2, replace=False)
    while True:
        r, a, wa, wb = (int(g_lat.integers(2)) for _ in range(4))
        if not failure_only or not (r == a and wa == 0):
            break
    return {"tok": np.asarray(tok, dtype=np.int64), "x": x, "nodes": np.asarray(nodes, dtype=np.int64),
            "path": np.asarray([nodes[0], nodes[2]], dtype=np.int64), "types": np.asarray(types, dtype=np.int64),
            "r": r, "a": a, "wa": wa, "wb": wb, "req_tok": req["tok"], "req_j": req["j"],
            "req_mark_src": req["mark_src"], "req_mark_dst": req["mark_dst"]}


def episode_batch(split: str, seed: int, start: int, size: int, edges: int, num_targets: int, stream: int = 0,
                  **kw) -> dict:
    return collate([episode(split, seed, i, edges, num_targets, stream, **kw) for i in range(start, start + size)])


def episode_set(seed: int, size: int, edges: int, num_targets: int, policy: str, held_out: bool = False) -> dict:
    """A held-out set of trees: split eval, stream 1 (held_out: stream 2, both types from the held-out names)."""
    return episode_batch("eval", seed, 0, size, edges, num_targets, stream=2 if held_out else 1, policy=policy,
                         held_out=held_out)


class EpisodeStream(IterableDataset):
    """Training batches start, start + 1, ... of failures (split train, stream 0); worker k of K makes batches k,
    k + K, ..., so the stream is the same for any number of workers."""

    def __init__(self, seed: int, batch_size: int, start: int, edges: int, num_targets: int, policy: str):
        self.seed, self.batch_size, self.start, self.edges, self.num_targets = seed, batch_size, start, edges, num_targets
        self.policy = policy

    def __iter__(self):
        info = get_worker_info()
        k, nk = (info.id, info.num_workers) if info is not None else (0, 1)
        j = self.start + k
        while True:
            yield episode_batch("train", self.seed, j * self.batch_size, self.batch_size, self.edges, self.num_targets,
                                policy=self.policy, failure_only=True)
            j += nk


# ---------------------------------------------------------------- the procedural walkers

def _fork(children: tuple, fav: int, dis: int, policy: str) -> dict:
    """{child: probability} at a fork with children in the walker's order: the favorite if a child (and not also
    the disfavorite); otherwise the eligible children (all but the disfavorite), uniformly or the first."""
    if fav in children and fav != dis:
        return {fav: 1.0}
    elig = [c for c in children if c != dis]
    if policy == "deterministic":
        return {elig[0]: 1.0}
    return {c: 1.0 / len(elig) for c in elig}


def retry_table(policy: str) -> np.ndarray:
    """[7, 7, 4]: P(the retry from X ends at leaf t | favorite class, disfavorite class)."""
    kids = {A: (A1, A2), B: (B1, B2)}
    t = np.zeros((7, 7, 4))
    for f, d in itertools.product(range(7), range(7)):
        for c, pc in _fork((A, B), f, d, policy).items():
            for leaf, pl in _fork(kids[c], f, d, policy).items():
                t[f, d, leaf - A1] += pc * pl
    return t


ASSIGNMENTS = tuple(itertools.product((A, B), (A1, A2), (B1, B2)))    # a default child at X, at A, at B


def assignment_table(defaults: tuple) -> np.ndarray:
    """[7, 7, 4]: the retry's leaf (0/1) under one assignment of a default child per fork (X, A, B): the rules of
    _fork with the default first in the walker's order (a favorite that is a child and not the disfavorite wins;
    otherwise the first eligible child, the default unless avoided; avoidance wins a collision)."""
    dx, da, db = defaults
    kids = {A: (A1, A2), B: (B1, B2)}
    first = lambda ch, d: (d,) + tuple(c for c in ch if c != d)  # noqa: E731
    t = np.zeros((7, 7, 4))
    for f, d in itertools.product(range(7), range(7)):
        for c, pc in _fork(first((A, B), dx), f, d, "deterministic").items():
            for leaf, pl in _fork(first(kids[c], da if c == A else db), f, d, "deterministic").items():
                t[f, d, leaf - A1] += pc * pl
    return t


def assignment_tables() -> np.ndarray:
    """[8, 7, 7, 4]: the eight equally likely assignments (ASSIGNMENTS), independent of the first walk; their mean is
    retry_table("uniform")."""
    return np.stack([assignment_table(a) for a in ASSIGNMENTS])


def overall_of(table: np.ndarray, match_pair: tuple, mismatch_pair: tuple) -> float:
    """The expected success over both attempts (the first fails with prob 3/4: a match whose A1 is defective,
    1/4; a mismatch, 1/2) with these hints on a match and on a mismatch."""
    pm, pmm = table[match_pair], table[mismatch_pair]
    return 0.25 + 0.25 * pm[A2 - A1] + 0.5 * (pmm[B1 - A1] + pmm[B2 - A1]) / 2


def optimal_pairs(table: np.ndarray, match: bool, allowed=range(7)) -> list:
    """The pairs (favorite, disfavorite) within `allowed` that make the retry's success on this condition
    maximal over all 49 pairs (match: P(A2); mismatch: the mean of P(B1) and P(B2))."""
    val = (lambda p: table[p][A2 - A1]) if match else (lambda p: (table[p][B1 - A1] + table[p][B2 - A1]) / 2)
    best = max(val(p) for p in itertools.product(range(7), range(7)))
    return [p for p in itertools.product(allowed, allowed) if abs(val(p) - best) < 1e-12]


def optimal_policies(table: np.ndarray, allowed=range(7)) -> list:
    """The optimal policies (the match pair, the mismatch pair) within `allowed`."""
    return list(itertools.product(optimal_pairs(table, True, allowed), optimal_pairs(table, False, allowed)))


def ablation(table: np.ndarray, policy: tuple) -> tuple:
    """(overall with the favorite slot disabled, with the disfavorite disabled) for a policy (match pair,
    mismatch pair)."""
    (fm, dm), (fx, dx) = policy
    return overall_of(table, (EMPTY, dm), (EMPTY, dx)), overall_of(table, (fm, EMPTY), (fx, EMPTY))


def acceptable(table: np.ndarray, pair: tuple, match: bool) -> bool:
    """The whole-path rule: all the retry's probability on acceptable paths (keep: X > A > A2 on a match;
    revise: X > B > B1 or B2 on a mismatch)."""
    p = table[pair]
    return bool(abs(p[A2 - A1] - 1) < 1e-12) if match else bool(abs(p[B1 - A1] + p[B2 - A1] - 1) < 1e-12)
