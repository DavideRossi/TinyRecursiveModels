"""Stage C's graphs (docs/Bounded_Latent_Reasoning_plan.md, stage C): the locked fork, the marked hop and
the key. The prompt has stage A's layout cut after query 0's "?" ("<bos>", the edges as "s > t" triples
in random order, "T:" and the listed targets in random order, "Q: x try b1 ?"), so its "?" is at slot
p0 = 3 * edges + num_targets + 5 in every sample (494 with 160 edges and 8 targets).

One sample:
- The lock: x > b1 > ... > b_w > ⊥ (the dead end the query names; w uniform over 1 ... 4, the walk depth
  from b1) and x > a1; a1 > e_i for four exits, each e_i > ... > t_i in d hops (d uniform over 1 ... 4,
  independent of w, the same for every exit) with the self-loop t_i > t_i: w + 4 d + 10 edges.
- num_targets - 4 distractor components of stage A's proposal shape (a source, a branch of walk depth p
  to its target with its self-loop, a dead end of walk depth q; p, q uniform over 1 ... 4), never queried.
- Then target-less padding (a source and two dead ends, of walk depths uniform over 1 ... 4) while it
  fits (16 failed draws in a row end it), the filler with the rest (one chain of r edges into ⊥), and
  "⊥ > ⊥": exactly `edges` edges.
- The marked hop: j uniform over 1 ... w; the marked edge is b_j > b_{j+1} (b_{w+1} = ⊥, so the ⊥
  edge is markable). The walk from b1 crosses it at iteration j + 1 (iteration 1 decodes b1).
- The key, from its own random stream, so the tokens are the same for every key: the four exits in a
  random candidate order (exits [4]), the correct candidate istar uniform over 0 ... 3, the mapping sigma
  uniform over all 24 permutations (entry i pairs key symbol sigma[i] with candidate i), and kstar =
  sigma[istar], the key symbol of the correct exit (C2). C1's key is the correct exit itself.
- Distractor marks (bookkeeping, never in the tokens; for the keys-visible comparison, later): one
  marked edge on every other dead end (the distractors', the padding's, the filler), drawn the same way,
  with a decoy key uniform over all four.

Stage D, selection (select=True): w uniform over 2 ... 4; every dead-end step keyed, from the key stream
after the candidate order: kappa (the first w of a random permutation of the four key symbols; kappa[i - 1]
the key of step b_i, padded with -1), the cued step m uniform over 1 ... w, the mapping sigma uniform over
all 24; cue = b_m, kstar = kappa[m - 1] and istar the candidate with sigma[istar] = kstar. j and the marks are
still drawn (unused), so the marks stream is the same as stage C's.

Stage E, using the fact (listing=True): stage C2's sample, plus the order in which the lock's four entries
are listed after the merge: listing, a random permutation from the key stream after sigma (independent of
sigma; listing[s] is the candidate whose entry "K_sigma[c] > exits[c]" sits at slot s), and sstar, the slot of
the correct candidate's entry. Every other field, and stage C's samples, are unchanged.

Eval sets: split "eval", stream w (the dead end's walk depth fixed), d random; the precondition's sets
(lock_set with same_depth): w = d = h.
"""
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..dataset_generation.vocab import (ARROW, ASK, BOS, DEAD_END, NODE_POOL, PROPOSE, QUERY, SPECIALS,
                                        TARGETS)

EXITS = 4
DEPTHS = (1, 2, 3, 4)
NAMESPACE = 7301           # the generator's own seed namespace (data.py's streams never use it)
SPLITS = {"train": 0, "eval": 1}
PADDING_ATTEMPTS = 16
MAX_MARKS = 64
FIRST_NODE = len(SPECIALS)


def prompt_len(edges: int, num_targets: int) -> int:
    return 1 + 3 * edges + 1 + num_targets + 5


def _chain_edges(nodes: list) -> list:
    """The edges of a chain read from its first node: n1 > n2, ..., n_last > ⊥."""
    return list(zip(nodes, nodes[1:] + [DEAD_END]))


def lock_sample(split: str, seed: int, index: int, edges: int = 160, num_targets: int = 8, stream: int = 0,
                w: int = None, d: int = None, key_seed: int = None, select: bool = False,
                listing: bool = False) -> dict:
    """Sample `index` of (split, seed, stream): a pure function of its arguments (module docstring).
    w, d: fixed walk depths (else drawn); key_seed: the key's stream from this seed instead (tests: the
    tokens don't depend on it); select: stage D's keys and cue; listing: stage E's listing order (module
    docstring)."""
    if select and listing:
        raise ValueError("select and listing are separate stages")
    if num_targets < EXITS:
        raise ValueError(f"num_targets must be >= {EXITS}, got {num_targets}")
    ss = np.random.SeedSequence([NAMESPACE, SPLITS[split], int(seed), int(stream), int(index)])
    g_shape, g_names, g_order, g_key, g_marks = (np.random.default_rng(s) for s in ss.spawn(5))
    if key_seed is not None:
        g_key = np.random.default_rng([NAMESPACE, int(key_seed)])
    draw = lambda r: int(r.integers(1, 5))  # noqa: E731
    w = w or (int(g_shape.integers(2, 5)) if select else draw(g_shape))
    d = d or draw(g_shape)
    j = int(g_marks.integers(1, w + 1))
    dist = [(draw(g_shape), draw(g_shape)) for _ in range(num_targets - EXITS)]
    remaining = edges - (w + 4 * d + 10) - sum(p + q + 3 for p, q in dist) - 1
    if remaining < 0:
        raise ValueError(f"{edges} edges are too few for the lock and {len(dist)} distractors")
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
    n_nodes = (2 + w + EXITS + EXITS * d) + sum(p + q + 2 for p, q in dist) + sum(1 + p + q for p, q in pads) + filler
    if n_nodes > NODE_POOL:
        raise ValueError(f"{n_nodes} nodes, more than the pool of {NODE_POOL}")
    it = iter((g_names.choice(NODE_POOL, n_nodes, replace=False) + FIRST_NODE).tolist())
    take = lambda k: [next(it) for _ in range(k)]  # noqa: E731

    x, b, a1, ex = take(1)[0], take(w), take(1)[0], take(EXITS)
    chains = [[e] + take(d) for e in ex]                                  # e_i, ..., t_i
    E = [(x, b[0])] + _chain_edges(b) + [(x, a1)] + [(a1, e) for e in ex]
    targets = []
    for ch in chains:
        E += list(zip(ch, ch[1:])) + [(ch[-1], ch[-1])]
        targets.append(ch[-1])
    dead_ends = []
    for p, q in dist:
        s, tb, db = take(1)[0], take(p + 1), take(q)
        E += list(zip([s] + tb[:-1], tb)) + [(tb[-1], tb[-1])] + [(s, db[0])] + _chain_edges(db)
        targets.append(tb[-1])
        dead_ends.append(db)
    for p, q in pads:
        s, d1, d2 = take(1)[0], take(p), take(q)
        E += [(s, d1[0])] + _chain_edges(d1) + [(s, d2[0])] + _chain_edges(d2)
        dead_ends += [d1, d2]
    if filler:
        f = take(filler)
        E += _chain_edges(f)
        dead_ends.append(f)
    E.append((DEAD_END, DEAD_END))
    assert len(E) == edges, (len(E), edges)
    E = [E[i] for i in g_order.permutation(len(E))]
    targets = [targets[i] for i in g_order.permutation(len(targets))]
    tok = [BOS] + [t for s, u in E for t in (s, ARROW, u)] + [TARGETS] + targets + [QUERY, x, PROPOSE, b[0], ASK]

    perm = g_key.permutation(EXITS)
    exits = [ex[i] for i in perm]
    walk2 = [chains[i] + [chains[i][-1]] * (4 - d) for i in perm]        # [4, 5]: e_i ... t_i, padded
    if select:
        kappa = g_key.permutation(EXITS)[:w]
        m = int(g_key.integers(1, w + 1))
        sigma = g_key.permutation(EXITS)
        kstar = int(kappa[m - 1])
        istar = int(np.flatnonzero(sigma == kstar)[0])
    else:
        istar = int(g_key.integers(EXITS))
        sigma = g_key.permutation(EXITS)
    order = g_key.permutation(EXITS) if listing else None
    marks = []
    for de in dead_ends:
        k = int(g_marks.integers(len(de)))
        marks.append((de[k], (de + [DEAD_END])[k + 1], int(g_marks.integers(EXITS))))
    if len(marks) > MAX_MARKS:
        raise ValueError(f"{len(marks)} distractor marks, more than {MAX_MARKS}")
    marks += [(-1, -1, -1)] * (MAX_MARKS - len(marks))
    bb = b + [DEAD_END]
    extra = {}
    if select:
        extra = {"kappa": np.asarray(kappa.tolist() + [-1] * (EXITS - w), dtype=np.int64), "m": m, "cue": b[m - 1]}
    if listing:
        extra = {"listing": np.asarray(order, dtype=np.int64), "sstar": int(np.flatnonzero(order == istar)[0])}
    return {**extra, "tok": np.asarray(tok, dtype=np.int64), "x": x, "a1": a1, "w": w, "d": d, "j": j,
            "b": np.asarray(b + [-1] * (4 - w), dtype=np.int64), "mark_src": bb[j - 1], "mark_dst": bb[j],
            "walk1": np.asarray(bb + [DEAD_END] * (4 - w), dtype=np.int64),
            "exits": np.asarray(exits, dtype=np.int64), "exit_targets": np.asarray([c[-1] for c in walk2]),
            "walk2": np.asarray(walk2, dtype=np.int64), "istar": istar, "sigma": np.asarray(sigma, dtype=np.int64),
            "kstar": int(sigma[istar]), "marks": np.asarray(marks, dtype=np.int64)}


def collate(samples: list) -> dict:
    """The samples' fields stacked as tensors [B, ...]."""
    return {k: torch.as_tensor(np.stack([np.asarray(s[k]) for s in samples])) for k in samples[0]}


def lock_batch(split: str, seed: int, start: int, size: int, edges: int, num_targets: int, stream: int = 0,
               **kw) -> dict:
    return collate([lock_sample(split, seed, i, edges, num_targets, stream, **kw) for i in range(start, start + size)])


def lock_set(seed: int, w: int, size: int, edges: int, num_targets: int, same_depth: bool = False,
             select: bool = False, listing: bool = False) -> dict:
    """A held-out set: split eval, stream w, the dead end's walk depth w (same_depth: the exits' too)."""
    return lock_batch("eval", seed, 0, size, edges, num_targets, stream=w, w=w, d=w if same_depth else None,
                      select=select, listing=listing)


class LockStream(IterableDataset):
    """Training batches start, start + 1, ... (split train, stream 0, w and d drawn); worker k of K makes
    batches k, k + K, ..., so the stream is the same for any number of workers."""

    def __init__(self, seed: int, batch_size: int, start: int, edges: int, num_targets: int, select: bool = False,
                 listing: bool = False):
        self.seed, self.batch_size, self.start, self.edges, self.num_targets = seed, batch_size, start, edges, num_targets
        self.select, self.listing = select, listing

    def __iter__(self):
        info = get_worker_info()
        k, nk = (info.id, info.num_workers) if info is not None else (0, 1)
        j = self.start + k
        while True:
            yield lock_batch("train", self.seed, j * self.batch_size, self.batch_size, self.edges, self.num_targets,
                             select=self.select, listing=self.listing)
            j += nk
