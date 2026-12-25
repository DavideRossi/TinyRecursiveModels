"""The hintable walker, steps 2 and 3 (docs/Hintable_walker_proposal.md; README, "Hintable walker, steps 2 and
3"): the forests, the hint semantics, the query mask, the pilot's trees in the walker's format.

A prompt: "<bos>", the edges as "s > t" triples in random order, "T:" and the listed targets in random order,
then queries "Q: s f d ?" (s the start, f the favorite, d the disfavorite: a node name or HINT_EMPTY).
- The forest (stage C's shape: `edges` edges, `num_targets` listed targets, one "⊥ > ⊥"): trees whose internal
  nodes have 2 or 3 children (a child below the root internal with probability P_INTERNAL up to depth
  MAX_DEPTH, else a leaf with a self-loop, listed), drawn while 2 or more of the listed targets are left (a
  draw over the budget redrawn; TREE_ATTEMPTS failures in a row: a two-leaf tree); one left: one stage A
  proposal-shape component (a source, a branch to the target, a dead end). Then stage C's padding and filler.
- The queries: STARTS starts, each a uniformly drawn internal node of any tree, each run as VARIANTS queries
  (0 the original; 1 the favorite emptied; 2 the disfavorite emptied; 3 both), query q = VARIANTS * start + v.
- The hints (draw_hints): each slot independently (SLOT_SHARES), then a collision with probability COLLISION.
- The eligible set at x (eligible): the favorite alone if it is a child of x and not also the disfavorite;
  else x's children minus the disfavorite; at a leaf {leaf}; at iteration 1, {s} (iteration k decodes the
  current node a_{k-1}: iteration 1 copies s).
- Training targets per query: the teacher path (s, then u uniform over the eligible set at each node, the
  leaf repeated), the eligible set per iteration (originals only), and the reference variant per iteration
  (ref_of: at an iteration k >= 2 where some slot names a non-child of the current node, at a leaf any
  non-empty slot, the variant with exactly those slots emptied).
"""
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..dataset_generation.vocab import ARROW, ASK, BOS, DEAD_END, NODE_POOL, QUERY, TARGETS
from ..diagnostics.edge_isolation import prompt_mask
from .retention_data import FIRST_NODE, PADDING_ATTEMPTS, _chain_edges, collate

NAMESPACE = 7501
SPLITS = {"train": 0, "eval": 1}
HINT_EMPTY = 2070          # the learned empty token, after "try" (2069)
VOCAB_SIZE = 2071
QLEN = 5                   # "Q: s f d ?"
STARTS, VARIANTS = 4, 4
P_INTERNAL, MAX_DEPTH, TREE_ATTEMPTS = 0.6, 3, 32
COLLISION = 0.05
# per slot: empty, a descendant (half a child), the start itself, in the tree not a descendant, off the tree (a
# node of another component), absent from the prompt
SLOT_SHARES = {"f": (0.25, 0.45, 0.05, 0.10, 0.08, 0.07), "d": (0.25, 0.50, 0.0, 0.10, 0.08, 0.07)}
KINDS = ("empty", "descendant", "start", "in_tree", "off_tree", "absent")


# ---------------------------------------------------------------- structure

def structure(tok) -> dict:
    """From a prompt's tokens (any queries after it): {kids: {x: [children in edge order]} (self-loops left
    out), leaves: set (self-loop only), nodes: the prompt's node names (⊥ left out)}."""
    tok = [int(t) for t in tok]
    t0 = tok.index(TARGETS)
    kids, leaves, nodes = {}, set(), set()
    for i in range(1, t0, 3):
        s, t = tok[i], tok[i + 2]
        for v in (s, t):
            if v != DEAD_END:
                nodes.add(v)
        if s == t:
            if s != DEAD_END:
                leaves.add(s)
        else:
            kids.setdefault(s, []).append(t)
    return {"kids": kids, "leaves": leaves, "nodes": nodes}


def component(st: dict, s: int) -> set:
    """The nodes connected to s through edges (either direction), ⊥ left out."""
    adj = {}
    for x, cs in st["kids"].items():
        for c in cs:
            if c != DEAD_END:
                adj.setdefault(x, set()).add(c)
                adj.setdefault(c, set()).add(x)
    seen, todo = {s}, [s]
    while todo:
        for y in adj.get(todo.pop(), ()):
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return seen


def descendants(st: dict, s: int) -> set:
    out, todo = set(), list(st["kids"].get(s, []))
    while todo:
        x = todo.pop()
        if x not in out and x != DEAD_END:
            out.add(x)
            todo += [c for c in st["kids"].get(x, []) if c != x]
    return out


def height(st: dict, s: int) -> int:
    cs = [c for c in st["kids"].get(s, []) if c != s]
    return 0 if not cs else 1 + max(height(st, c) for c in cs)


def eligible(st: dict, x: int, f: int, d: int) -> list:
    """The eligible children at x under the hints (module docstring); at a leaf [x]."""
    if x in st["leaves"]:
        return [x]
    cs = st["kids"].get(x, [])
    if f in cs and f != d:
        return [f]
    return [c for c in cs if c != d]


def nonchild_slots(st: dict, x: int, f: int, d: int) -> tuple:
    """(favorite, disfavorite): whether each slot names a non-child of x (at a leaf: any non-empty slot)."""
    leaf = x in st["leaves"]
    cs = st["kids"].get(x, [])
    return tuple(h != HINT_EMPTY and (leaf or h not in cs) for h in (f, d))


def variant_hints(f: int, d: int, v: int) -> tuple:
    return (f if v in (0, 2) else HINT_EMPTY, d if v in (0, 1) else HINT_EMPTY)


def ref_variant(st: dict, x: int, f: int, d: int) -> int:
    """The reference variant at x: 1 (favorite emptied), 2 (disfavorite emptied), 3 (both), 0 if none."""
    nf, nd = nonchild_slots(st, x, f, d)
    return (1 if nf else 0) + (2 if nd else 0)


def fork_tag(st: dict, x: int, f: int, d: int) -> str:
    cs = st["kids"].get(x, [])
    if f == d and f in cs:
        return "collision on a child"
    if f in cs and d in cs:
        return "both"
    if f in cs:
        return "favorite applies"
    if d in cs:
        return "disfavorite applies"
    if f != HINT_EMPTY or d != HINT_EMPTY:
        return "non-child hints only"
    return "nothing"


TAGS = ("favorite applies", "disfavorite applies", "both", "collision on a child", "non-child hints only", "nothing")


def draw_hints(rng, st: dict, s: int, tree: set, pool_absent) -> tuple:
    """(favorite, disfavorite, (kind_f, kind_d)) for start s (module docstring). tree: s's tree; pool_absent():
    a name absent from the prompt."""
    kids = list(st["kids"].get(s, []))
    desc = descendants(st, s)
    deeper = sorted(desc - set(kids))
    in_tree = sorted(tree - desc - {s})
    off = sorted(st["nodes"] - tree)

    def one(slot):
        k = KINDS[int(rng.choice(6, p=SLOT_SHARES[slot]))]
        if k == "in_tree" and not in_tree:
            k = "off_tree"
        if k == "empty":
            return HINT_EMPTY, k
        if k == "descendant":
            pick = kids if (rng.random() < 0.5 or not deeper) else deeper
            return int(pick[int(rng.integers(len(pick)))]), k
        if k == "start":
            return s, k
        if k == "in_tree":
            return int(in_tree[int(rng.integers(len(in_tree)))]), k
        if k == "off_tree":
            return int(off[int(rng.integers(len(off)))]), k
        return pool_absent(), k
    (f, kf), (d, kd) = one("f"), one("d")
    if f != HINT_EMPTY and rng.random() < COLLISION:
        d, kd = f, "collision"
    return f, d, (kf, kd)


def teacher_path(rng, st: dict, s: int, f: int, d: int, n: int) -> list:
    """s, then u uniform over the eligible set at each node, the leaf repeated: n - 1 nodes (iteration k + 1 is
    handed node k - 1)."""
    path = [s]
    while len(path) < n - 1:
        el = eligible(st, path[-1], f, d)
        path.append(int(el[int(rng.integers(len(el)))]))
    return path


def query_targets(st: dict, path: list, s: int, f: int, d: int, n: int) -> tuple:
    """(eligible ids [n, 3] (-1 padded): iteration 1 {s}, iteration k >= 2 the eligible set at path[k - 2]; the
    reference variant [n] (0: none))."""
    el = np.full((n, 3), -1, dtype=np.int64)
    ref = np.zeros(n, dtype=np.int64)
    el[0, 0] = s
    for k in range(2, n + 1):
        x = path[k - 2]
        e = eligible(st, x, f, d)
        el[k - 1, :len(e)] = e
        ref[k - 1] = ref_variant(st, x, f, d)
    return el, ref


# ---------------------------------------------------------------- the forest

def _draw_tree(rng) -> list:
    """A tree shape: kids[i] the local children of node i (0 the root)."""
    kids, depth, internal = [[]], [0], [True]
    i = 0
    while i < len(kids):
        if internal[i]:
            for _ in range(int(rng.integers(2, 4))):
                j = len(kids)
                kids[i].append(j)
                kids.append([])
                depth.append(depth[i] + 1)
                internal.append(depth[i] + 1 < MAX_DEPTH and bool(rng.random() < P_INTERNAL))
        i += 1
    return kids


def _leaves(shape: list) -> int:
    return sum(1 for k in shape if not k)


def forest_sample(split: str, seed: int, index: int, edges: int = 160, num_targets: int = 8, n: int = 10,
                  stream: int = 0) -> dict:
    """Prompt `index` of (split, seed, stream): a pure function of its arguments (module docstring).
    {tok [S], qpos [Q], teacher [Q, n - 1], elig [Q, n, 3], orig [Q], ref [Q, n] (the reference query's index,
    -1 none), starts [STARTS], hints [STARTS, 2], kinds [STARTS, 2] (KINDS index, 6 a collision)}."""
    ss = np.random.SeedSequence([NAMESPACE, SPLITS[split], int(seed), int(stream), int(index)])
    g_shape, g_names, g_order, g_start, g_hint, g_walk = (np.random.default_rng(x) for x in ss.spawn(6))
    draw = lambda r: int(r.integers(1, 5))  # noqa: E731
    shapes, left = [], num_targets
    while left >= 2:
        for _ in range(TREE_ATTEMPTS):
            sh = _draw_tree(g_shape)
            if _leaves(sh) <= left:
                break
        else:
            sh = [[1, 2], [], []]
        shapes.append(sh)
        left -= _leaves(sh)
    comp = [(draw(g_shape), draw(g_shape))] if left == 1 else []
    used = sum(len(sh) - 1 + _leaves(sh) for sh in shapes) + sum(p + q + 3 for p, q in comp)
    remaining = edges - used - 1
    if remaining < 0:
        raise ValueError(f"{edges} edges are too few for the forest")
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
    n_nodes = sum(len(sh) for sh in shapes) + sum(p + q + 2 for p, q in comp) + sum(1 + p + q for p, q in pads) + filler
    if n_nodes > NODE_POOL:
        raise ValueError(f"{n_nodes} nodes, more than the pool of {NODE_POOL}")
    names = (g_names.permutation(NODE_POOL) + FIRST_NODE).tolist()
    it = iter(names[:n_nodes])
    take = lambda k: [next(it) for _ in range(k)]  # noqa: E731
    E, targets, internal_nodes = [], [], []
    for sh in shapes:
        ids = take(len(sh))
        for i, cs in enumerate(sh):
            if cs:
                internal_nodes.append(ids[i])
                E += [(ids[i], ids[c]) for c in cs]
            else:
                E.append((ids[i], ids[i]))
                targets.append(ids[i])
    for p, q in comp:
        s, tb, db = take(1)[0], take(p + 1), take(q)
        E += list(zip([s] + tb[:-1], tb)) + [(tb[-1], tb[-1])] + [(s, db[0])] + _chain_edges(db)
        targets.append(tb[-1])
    for p, q in pads:
        s, d1, d2 = take(1)[0], take(p), take(q)
        E += [(s, d1[0])] + _chain_edges(d1) + [(s, d2[0])] + _chain_edges(d2)
    if filler:
        E += _chain_edges(take(filler))
    E.append((DEAD_END, DEAD_END))
    assert len(E) == edges and len(targets) == num_targets, (len(E), len(targets))
    E = [E[i] for i in g_order.permutation(len(E))]
    targets = [targets[i] for i in g_order.permutation(len(targets))]
    prompt = [BOS] + [t for s, u in E for t in (s, ARROW, u)] + [TARGETS] + targets
    st = structure(prompt)
    absent = names[n_nodes:]
    pool_absent = lambda: int(absent[int(g_hint.integers(len(absent)))])  # noqa: E731
    Q = STARTS * VARIANTS
    toks, teacher = [], np.zeros((Q, n - 1), dtype=np.int64)
    elig = np.full((Q, n, 3), -1, dtype=np.int64)
    ref = np.full((Q, n), -1, dtype=np.int64)
    orig = np.zeros(Q, dtype=bool)
    starts, hints, kinds = [], [], []
    for j in range(STARTS):
        s = int(internal_nodes[int(g_start.integers(len(internal_nodes)))])
        f, d, (kf, kd) = draw_hints(g_hint, st, s, component(st, s), pool_absent)
        path = teacher_path(g_walk, st, s, f, d, n)
        el, rv = query_targets(st, path, s, f, d, n)
        for v in range(VARIANTS):
            q = VARIANTS * j + v
            hf, hd = variant_hints(f, d, v)
            toks += [QUERY, s, hf, hd, ASK]
            teacher[q] = path
        elig[VARIANTS * j] = el
        orig[VARIANTS * j] = True
        ref[VARIANTS * j] = np.where(rv > 0, VARIANTS * j + rv, -1)
        starts.append(s)
        hints.append((f, d))
        kinds.append((KINDS.index(kf), 6 if kd == "collision" else KINDS.index(kd)))
    tok = prompt + toks
    P = len(prompt)
    return {"tok": np.asarray(tok, dtype=np.int64), "qpos": P + QLEN * np.arange(Q) + QLEN - 1, "teacher": teacher,
            "elig": elig, "orig": orig, "ref": ref, "starts": np.asarray(starts), "hints": np.asarray(hints),
            "kinds": np.asarray(kinds)}


def forest_batch(split: str, seed: int, start: int, size: int, edges: int, num_targets: int, n: int,
                 stream: int = 0) -> dict:
    return collate([forest_sample(split, seed, i, edges, num_targets, n, stream) for i in range(start, start + size)])


class ForestStream(IterableDataset):
    """Training batches start, start + 1, ... (split train, stream 0); worker k of K makes batches k, k + K, ..."""

    def __init__(self, seed: int, batch_size: int, start: int, edges: int, num_targets: int, n: int):
        self.seed, self.batch_size, self.start, self.edges, self.num_targets, self.n = (
            seed, batch_size, start, edges, num_targets, n)

    def __iter__(self):
        info = get_worker_info()
        k, nk = (info.id, info.num_workers) if info is not None else (0, 1)
        j = self.start + k
        while True:
            yield forest_batch("train", self.seed, j * self.batch_size, self.batch_size, self.edges, self.num_targets,
                               self.n)
            j += nk


# ---------------------------------------------------------------- the mask and the pilot's trees

def query_mask(tokens: torch.Tensor, isolate_targets: bool = True) -> torch.Tensor:
    """[B, 1, S, S]: stage A's prompt mask (the edges, and with isolate_targets the target list, isolated),
    except that each query ("Q:" and the QLEN - 1 tokens after it) attends only to the prompt before the first
    "Q:" and, causally, to its own tokens."""
    m = prompt_mask(tokens, isolate_targets)
    B, S = tokens.shape
    pos = torch.arange(S, device=tokens.device)
    q0 = (tokens == QUERY).int().argmax(1)                                       # [B]
    if not bool((q0 == q0[:1]).all()):
        raise ValueError("the first query must start at the same slot in every sample")
    q0 = int(q0[0])
    in_q = pos >= q0
    qid = torch.where(in_q, (pos - q0) // QLEN, -1)
    allowed = (~in_q)[None, :] | (qid[:, None] == qid[None, :])                 # [q, k]
    allowed = torch.where(in_q[:, None], allowed, torch.ones_like(allowed))
    return m & allowed[None, None]


def with_queries(prompt: torch.Tensor, queries: torch.Tensor) -> tuple:
    """(tokens [B, P + QLEN Q], the "?" positions [Q]) for prompts [B, P] (up to the target list's end) and
    queries [B, Q, 3] (s, f, d)."""
    B, Q = queries.shape[:2]
    q = torch.cat([torch.full((B, Q, 1), QUERY, dtype=prompt.dtype), queries.to(prompt.dtype),
                   torch.full((B, Q, 1), ASK, dtype=prompt.dtype)], -1)
    P = prompt.shape[1]
    return torch.cat([prompt, q.flatten(1)], 1), P + QLEN * torch.arange(Q) + QLEN - 1


def pilot_prompt(tok: torch.Tensor) -> torch.Tensor:
    """The pilot's tree prompts (hint_data, "Q: X try A ?" after the target list) cut before "Q:"."""
    q0 = (tok == QUERY).int().argmax(1)
    if not bool((q0 == q0[:1]).all()):
        raise ValueError("the query must start at the same slot in every sample")
    return tok[:, :int(q0[0])]


def pilot_gate_set(batch: dict, seed: int) -> dict:
    """The pilot's trees (hint_data's set, batch) in the walker's format: per tree one start, X, with hints drawn
    as in training (s's tree: X's), run as the VARIANTS queries. {tok, qpos, starts [B, 1], hints [B, 1, 2]}."""
    prompt = pilot_prompt(batch["tok"])
    B = len(prompt)
    qs, hints = [], []
    for i in range(B):
        p = prompt[i].tolist()
        st = structure(p)
        rng = np.random.default_rng([NAMESPACE, 99, int(seed), i])
        x = int(batch["x"][i])
        absent = sorted(set(range(FIRST_NODE, FIRST_NODE + NODE_POOL)) - st["nodes"])
        f, d, _ = draw_hints(rng, st, x, component(st, x), lambda: int(absent[int(rng.integers(len(absent)))]))
        qs.append([[x, *variant_hints(f, d, v)] for v in range(VARIANTS)])
        hints.append([(f, d)])
    tok, qpos = with_queries(prompt, torch.tensor(qs))
    return {"tok": tok, "qpos": qpos, "starts": batch["x"][:, None], "hints": torch.tensor(hints)}
