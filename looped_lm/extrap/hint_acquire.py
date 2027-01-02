"""Can the walker acquire the observation after committing? (docs/Acquiring_the_observation_proposal.md, draft 3, the
reference; looped_lm/extrap/README.md, "Hintable walker, step 11": the design, the lookup job and its checks, the
evaluation, the controls, the predictions and the readings). Evaluation only: nothing is trained.

    python -m looped_lm.extrap.hint_acquire --mode lookup --walker_seeds 0,1
        (one job: per walker, the lookup prompts of the score trees' valid first walks and the frozen hintable walker's
         lookups on them, stored as lookup.pt beside the pool's own record, lookup.json with the checks)
    python -m looped_lm.extrap.hint_acquire --lookup_report checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
    python -m looped_lm.extrap.hint_acquire --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \\
        --pool checkpoints/extrap/blrSpool_s0 --seed 0 --replicate 0 --run_name blrQ_s0_r0
    python -m looped_lm.extrap.hint_acquire --report RUN_DIR [RUN_DIR ...]

The lookup prompt (lookup_layout, render): the walkers' training format (the walker's edges and listed targets; stage
C's padding and filler as hint_forest.forest_sample draws them; "⊥ > ⊥"), holding CHAINS disjoint chains root > middle >
terminal, each terminal self-looped and listed, no other target. Two are real: A > type(A) > t_A and B > type(B) > t_B
(A and B the tree's branches as the walker's own first walk labels them); the other six take fresh names for all three
nodes. Every fresh name is drawn outside {A, B, both types}. The edges and the targets are shuffled. One draw per tree
(seeded by the walker seed and the tree's index in the score set, shared by every replicate) serves both type
assignments: assignment a binds types[a] to A and types[1 - a] to B, so the two prompts differ only in the two type
tokens. The reshuffle (stream 1) keeps the real chains (names, terminals, edge and target-list positions) and redraws
everything else (the distractors' names, the padding, the filler, the order of the other edges and targets).

The lookup: "Q: A ∅ ∅ ?" (and, on the same prompt, "Q: B ∅ ∅ ?"), LOOKUP_ITERS iterations of the frozen hintable
walker (hint_walker.greedy_walks): iteration 1 copies the start, iteration 2 hops; p is iteration 2's distribution over
the 2,048 names and ⊥. Also run with the first handoff forced to the start (the teacher), a diagnostic.

The evaluation (one job per walker and head seed): step 10's saved V6·O and V6·C1 heads (blrK's ckpt_latest.pt), the
score trees' features as step 10 computed them, the reproduction of step 10's scores; entry 1's key replaced by
    decoded     rms(c1) unit(Ē[the top token])
    continuous  rms(c1) unit(p Ē)
Ē the stage A walker's name embeddings with its ⊥ embedding appended (row 2048, ⊥'s token - FIRST_NODE); the value (c1,
h2, h3), entries 2 and 3 and o' kept. The controls: the swap of the bindings (assignment 1 - a's lookup scored against
assignment a), the start at B, the reshuffle, the placebo (the 50/50 mixture of both bindings, 1/2 (S_main + S_swap),
checked against its ceiling). Section 1: the first value c1 (and, reported, h2 and h3 together) permuted across the
visited trees with step 10's donors, the keys kept, measured on the raw 2,049 entries.
"""
import argparse
import dataclasses
import hashlib
import json
import os
import time

import numpy as np
import torch

from ..dataset_generation.vocab import ARROW, BOS, DEAD_END, NODE_POOL, TARGETS
from .data import isolation
from .exclusion import _f, _unit, load_walker
from .frozen import rms, walk_ids
from .retention_data import FIRST_NODE, PADDING_ATTEMPTS, _chain_edges
from . import hint_committed as hc
from . import hint_data as hd
from . import hint_forest as hf
from . import hint_learned as hl
from . import hint_merge as hm
from . import hint_own as ho
from . import hint_pilot as hp
from . import hint_raw as hr
from . import hint_stoch as hs
from . import hint_value as hv
from . import hint_walker as hw

V6O, V6C = hc.V6O, hc.V6C
CELLS = (V6O, V6C)
LABEL = {V6O: "V6·O", V6C: "V6·C1"}
PRIMARY = V6C                                                    # C1 primary, the oracle reported
ACQUIRED = ("decoded", "continuous")
LOOKUP_NAMESPACE = 7611
LOOKUP_PT, LOOKUP_JSON = "lookup.pt", "lookup.json"
CHAINS, REAL = 8, 2
LOOKUP_ITERS = 2
TA, TB = -1, -2                                                  # the type slots of a layout
CONF_CUT = 0.99                                                  # the confidence groups' cutoff (descriptive)
GROUPS = ("confident", "unsure", "incorrect")
SPARSE = 20                                                      # a group below this many pairs is flagged sparse
ACC_LINE = 0.98                                                  # prediction 2
LOSS_LINE = 0.01                                                 # the pass: a mean loss of at most one point
P4_LINE = 0.002                                                  # prediction 4: within ±0.2 points
FOLLOW_LINE = 0.98                                               # prediction 5 and the swap reading
P6_GAIN = 0.50                                                   # prediction 6 and section 1's "follows"
PERM_SEED, DRAWS = hc.PERM_SEED, hc.DRAWS
PERMUTED_ENTRIES = {"c1": (0,), "later": (1, 2)}                 # section 1: c1; h2 and h3 together (reported)
SLOTS = hc.SLOTS
KINDS = hc.KINDS
INDICATED = (("favorite", "match"), ("avoid", "mismatch"))       # where the donor's branch name should appear
EPS = hv.EPS
BOUND_TOL = 1e-12
H_KEYS = hc.H_KEYS
SECONDARY_WALKER = hv.SECONDARY_WALKER


# ---------------------------------------------------------------- the lookup prompt

def _pads(rng, remaining: int) -> tuple:
    """forest_sample's padding: components (a source, two dead-end chains of 1-4 nodes) while they fit, then the
    filler chain's length."""
    draw = lambda: int(rng.integers(1, 5))  # noqa: E731
    pads, fails = [], 0
    while remaining > 0 and fails < PADDING_ATTEMPTS:
        p, q = draw(), draw()
        if p + q + 2 <= remaining:
            pads.append((p, q))
            remaining -= p + q + 2
            fails = 0
        else:
            fails += 1
    return pads, remaining


def _others(take, rng, remaining: int) -> tuple:
    """The six distractor chains (fresh root, middle, terminal) and the padding and filler, as edges (the chains first),
    with the distractors' terminals."""
    E, terms = [], []
    for _ in range(CHAINS - REAL):
        r_, m_, t_ = take(3)
        E += [(r_, m_), (m_, t_), (t_, t_)]
        terms.append(t_)
    pads, filler = _pads(rng, remaining)
    for p, q in pads:
        s, d1, d2 = take(1)[0], take(p), take(q)
        E += [(s, d1[0])] + _chain_edges(d1) + [(s, d2[0])] + _chain_edges(d2)
    if filler:
        E += _chain_edges(take(filler))
    E.append((DEAD_END, DEAD_END))
    return E, terms


def _namer(rng, exclude: set):
    names = [int(x) for x in (rng.permutation(NODE_POOL) + FIRST_NODE) if int(x) not in exclude]
    it = iter(names)
    return lambda k: [next(it) for _ in range(k)]


def lookup_layout(seed: int, index: int, A: int, B: int, types: tuple, edges: int, nt: int) -> dict:
    """The main lookup prompt's draw for one tree (a pure function of its arguments): {edges: [(s, t)] in prompt order
    with the type slots TA, TB, targets: the listed terminals in order, real_edges, real_targets: their positions,
    terminals: (t_A, t_B)}."""
    if nt != CHAINS:
        raise ValueError(f"the lookup prompt lists {CHAINS} terminals; the walker's format lists {nt} targets")
    if len({A, B, *types}) != 4:
        raise ValueError(f"A, B and the two types must be four names: {A}, {B}, {types}")
    ss = np.random.SeedSequence([LOOKUP_NAMESPACE, int(seed), int(index), 0])
    g_shape, g_names, g_order = (np.random.default_rng(x) for x in ss.spawn(3))
    take = _namer(g_names, {A, B, *types})
    tA, tB = take(2)
    real = [(A, TA), (TA, tA), (tA, tA), (B, TB), (TB, tB), (tB, tB)]
    other, terms = _others(take, g_shape, edges - 3 * CHAINS - 1)
    E = real + other
    if len(E) != edges:
        raise ValueError(f"{len(E)} edges drawn, the format has {edges}")
    order = g_order.permutation(len(E))
    E = [E[i] for i in order]
    targets = [tA, tB] + terms
    torder = g_order.permutation(len(targets))
    targets = [targets[i] for i in torder]
    real_set = set(range(len(real)))
    return {"edges": E, "targets": targets, "terminals": (tA, tB),
            "real_edges": sorted(int(j) for j, i in enumerate(order) if int(i) in real_set),
            "real_targets": sorted(int(j) for j, i in enumerate(torder) if int(i) < REAL)}


def reshuffled_layout(main: dict, seed: int, index: int, A: int, B: int, types: tuple, edges: int, nt: int) -> dict:
    """The reshuffle (stream 1): the real chains' edges and terminals kept at their positions; the distractors' names,
    the padding, the filler and the order of the other edges and targets redrawn."""
    ss = np.random.SeedSequence([LOOKUP_NAMESPACE, int(seed), int(index), 1])
    g_shape, g_names, g_order = (np.random.default_rng(x) for x in ss.spawn(3))
    tA, tB = main["terminals"]
    take = _namer(g_names, {A, B, *types, tA, tB})
    other, terms = _others(take, g_shape, edges - 3 * CHAINS - 1)
    free = [i for i in range(edges) if i not in set(main["real_edges"])]
    if len(other) != len(free):
        raise ValueError(f"{len(other)} other edges for {len(free)} positions")
    E = list(main["edges"])
    for pos, i in zip(free, g_order.permutation(len(other))):
        E[pos] = other[i]
    tfree = [i for i in range(nt) if i not in set(main["real_targets"])]
    targets = list(main["targets"])
    for pos, i in zip(tfree, g_order.permutation(len(terms))):
        targets[pos] = terms[i]
    return {**main, "edges": E, "targets": targets}


def render(layout: dict, type_A: int, type_B: int) -> list:
    """The prompt's tokens: "<bos>", the edges "s > t", "T:", the listed terminals; the type slots filled."""
    fill = lambda v: type_A if v == TA else (type_B if v == TB else v)  # noqa: E731
    return [BOS] + [t for s, u in layout["edges"] for t in (fill(s), ARROW, fill(u))] + [TARGETS] + layout["targets"]


def prompt_checks(tok: list, A: int, B: int, type_A: int, type_B: int, edges: int, nt: int) -> dict:
    """One lookup prompt's structure: the edge and target counts and "⊥ > ⊥"; the CHAINS chains (each listed target a
    self-looped terminal whose only parent is a middle whose only parent is a parentless root; roots and middles with
    one child); the two real chains A > type(A) > t and B > type(B) > t; the chains disjoint; no distractor middle a
    type; A, B and the types nowhere else in the chains."""
    t0 = tok.index(TARGETS)
    E = [(tok[i], tok[i + 2]) for i in range(1, t0, 3)]
    targets = tok[t0 + 1:]
    kids, parents = {}, {}
    for s, u in E:
        if s != u:
            kids.setdefault(s, []).append(u)
            parents.setdefault(u, []).append(s)
    loops = {s for s, u in E if s == u}
    chains, ok_chain = [], True
    for t in targets:
        p1 = parents.get(t, [])
        if t not in loops or kids.get(t) or len(p1) != 1:
            ok_chain = False
            continue
        m = p1[0]
        p2 = parents.get(m, [])
        if kids.get(m) != [t] or len(p2) != 1 or m in loops:
            ok_chain = False
            continue
        r = p2[0]
        if kids.get(r) != [m] or parents.get(r) or r in loops:
            ok_chain = False
            continue
        chains.append((r, m, t))
    names = [x for c in chains for x in c]
    by_root = {c[0]: c for c in chains}
    real = (by_root.get(A, (None, None))[1] == type_A and by_root.get(B, (None, None))[1] == type_B)
    special = {A, B, type_A, type_B}
    dist = [c for c in chains if c[0] not in (A, B)]
    return {"edges": len(E) == edges, "targets": len(targets) == nt and len(set(targets)) == nt,
            "dead_end": E.count((DEAD_END, DEAD_END)) == 1,
            "chains": ok_chain and len(chains) == CHAINS, "real": real, "disjoint": len(set(names)) == len(names),
            "not_types": all(c[1] not in (type_A, type_B) for c in dist),
            "distractors_fresh": all(x not in special for c in dist for x in c)}


def tree_prompts(seed: int, index: int, A: int, B: int, types: tuple, edges: int, nt: int) -> dict:
    """One tree's four prompts (main and reshuffle, per assignment a: type(A) = types[a]) and their checks: each
    prompt's structure; the two assignments' prompts equal up to the two type tokens, exchanged; the reshuffle keeping
    the real chains' edges and terminals at their positions."""
    lay = lookup_layout(seed, index, A, B, types, edges, nt)
    res = reshuffled_layout(lay, seed, index, A, B, types, edges, nt)
    out = {"main": [], "resh": []}
    checks = {}
    for a in (0, 1):
        ty = (types[a], types[1 - a])
        for k, L in (("main", lay), ("resh", res)):
            tok = render(L, *ty)
            out[k].append(tok)
            for c, v in prompt_checks(tok, A, B, *ty, edges, nt).items():
                checks[c] = checks.get(c, True) and v
    sw = {types[0]: types[1], types[1]: types[0]}
    checks["assignments_swap"] = all([sw.get(x, x) for x in out[k][0]] == out[k][1] for k in ("main", "resh"))
    real_e = all(lay["edges"][i] == res["edges"][i] for i in lay["real_edges"])
    real_t = all(lay["targets"][i] == res["targets"][i] for i in lay["real_targets"])
    checks["reshuffle_keeps_real"] = real_e and real_t and len(lay["real_edges"]) == 3 * REAL
    checks["reshuffle_redraws"] = set(lay["edges"]) != set(res["edges"])
    return {**out, "checks": checks}


def prompt_hash(T: torch.Tensor) -> str:
    return hashlib.sha256(T.to(torch.int64).contiguous().numpy().tobytes()).hexdigest()[:16]


def score_trees(SETS: dict, edges: int, nt: int) -> dict:
    """The score trees with a valid first walk, relabeled with the walker's own first walks (A, B as scored): {index
    (in the score set), x, A, B, types}."""
    S = SETS["score"]
    tr = hd.episode_set(S["seed"], S["size"], edges, nt, "deterministic")
    if not torch.equal(tr["x"].long(), S["x"]):
        raise ValueError("the pool's score trees and the regenerated set differ")
    b = hl.relabel(tr, S["nodes"], S["valid"])
    keep = S["valid"].bool()
    return {"index": keep.nonzero().squeeze(1), "x": S["x"][keep], "A": b["nodes"][keep, 0].long(),
            "B": b["nodes"][keep, 1].long(), "types": b["types"][keep].long()}


def build_prompts(seed: int, trees: dict, edges: int, nt: int) -> tuple:
    """(main [N, 2, S], resh [N, 2, S] token tensors, the checks: each True on every tree)."""
    main, resh, checks = [], [], {}
    for i in range(len(trees["A"])):
        p = tree_prompts(seed, int(trees["index"][i]), int(trees["A"][i]), int(trees["B"][i]),
                         tuple(int(x) for x in trees["types"][i]), edges, nt)
        main.append(p["main"])
        resh.append(p["resh"])
        for k, v in p["checks"].items():
            checks[k] = checks.get(k, 0) + int(not v)
    return (torch.tensor(main, dtype=torch.long), torch.tensor(resh, dtype=torch.long),
            {k: {"failures": v, "ok": v == 0} for k, v in checks.items()})


# ---------------------------------------------------------------- the lookup job

@dataclasses.dataclass
class LookupConfig:
    walker_seeds: str = "0,1"
    hint_walker_fmt: str = "checkpoints/extrap/blrW_long_s{s}"
    pool_fmt: str = "checkpoints/extrap/blrSpool_s{s}"
    device: str = "cuda"
    lookup_bs: int = 64

    def seeds(self) -> list:
        return [int(s) for s in self.walker_seeds.split(",") if s.strip()]


def _walk(wm, prompt: torch.Tensor, starts: torch.Tensor, iso: bool, amp: bool, bs: int, dev, forced: bool) -> tuple:
    """Iterations 1 and 2 of the queries "Q: s ∅ ∅ ?" (starts [M, Q]) on prompts [M, S]: (decodes [M, Q, 2], iteration
    2's p [M, Q, 2,049]); forced: the first handoff is the start."""
    E = hf.HINT_EMPTY
    q = torch.stack([starts, torch.full_like(starts, E), torch.full_like(starts, E)], -1)
    teacher = starts[..., None] if forced else None
    dec, p = hw.greedy_walks(wm, prompt, q, LOOKUP_ITERS, iso, amp, bs, dev, p_at=LOOKUP_ITERS - 1, teacher=teacher)
    return torch.as_tensor(dec).long(), torch.as_tensor(p).float()


def _top2(p: torch.Tensor, wids: torch.Tensor) -> tuple:
    v, ix = p.topk(2, -1)
    return wids[ix], v


def lookup_summary(L: dict, sel: torch.Tensor = None) -> dict:
    """The lookups' rates on the trees sel (all by default), over the pairs (tree, assignment): the copy, the hop given
    a correct copy, the accuracy and the errors' kinds (the other type, ⊥, another name); the start at B and both
    starts; the swap (assignment 1 - a's lookup against a); the reshuffle; the forced first handoff; the confidence
    groups (counts, the mean p on the true type)."""
    T = L["trees"]
    sel = torch.ones(len(T["A"]), dtype=torch.bool) if sel is None else sel.bool()
    ty = T["types"][sel]
    own = torch.stack([ty[:, 0], ty[:, 1]], 1)                  # type(A) per assignment
    other = torch.stack([ty[:, 1], ty[:, 0]], 1)
    A = T["A"][sel][:, None].expand(-1, 2)
    B = T["B"][sel][:, None].expand(-1, 2)
    m = {k: x[sel] for k, x in L["main"].items()}
    f = {k: x[sel] for k, x in L["forced"].items()}
    r = {k: x[sel] for k, x in L["resh"].items()}
    dA, dB = m["dec"][:, :, 0], m["dec"][:, :, 1]               # [n, 2 (a), 2 (iteration)]
    copyA = dA[..., 0] == A
    topA = dA[..., 1]
    corr = topA == own
    corrB = dB[..., 1] == other
    n = int(corr.numel())
    fr = lambda x: float(x.double().mean()) if x.numel() else None  # noqa: E731
    pt = m["ptrue"][..., 0]
    top = m["top2p"][..., 0, 0]
    groups = {"confident": corr & (top >= CONF_CUT), "unsure": corr & (top < CONF_CUT), "incorrect": ~corr}
    fcorr = f["dec"][:, :, 0, 1] == own
    return {"n_trees": int(sel.sum()), "n_pairs": n, "copy": fr(copyA), "hop_given_copy": fr(corr[copyA]),
            "accuracy": fr(corr), "errors": int((~corr).sum()), "other_type": int((topA == other).sum()),
            "dead_end": int((topA == DEAD_END).sum()),
            "other_name": int((~corr & (topA != other) & (topA != DEAD_END)).sum()),
            "copy_B": fr(dB[..., 0] == B), "accuracy_B": fr(corrB), "both_own": fr(corr & corrB),
            "swap_follows": fr(corr.flip(1)), "reshuffle_unchanged": fr(r["dec"][..., 1] == topA),
            "reshuffle_accuracy": fr(r["dec"][..., 1] == own),
            "forced_accuracy": fr(fcorr), "forced_accuracy_on_copy_failures": fr(fcorr[~copyA]),
            "n_copy_failures": int((~copyA).sum()),
            "groups": {g: {"n": int(x.sum()), "p_true": fr(pt[x])} for g, x in groups.items()},
            "mean_p_true": fr(pt), "mean_top": fr(top)}


def build_lookups(cfg: LookupConfig) -> dict:
    """Per walker seed: lookup.pt (the score trees' lookups) and lookup.json (the checks, the summary) in the pool run;
    then the tables, printed."""
    dev = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    amp = dev.type == "cuda"
    out = {}
    for s in cfg.seeds():
        pd = cfg.pool_fmt.format(s=s)
        rp = os.path.join(pd, LOOKUP_JSON)
        if os.path.exists(rp):
            print(f"{pd}: lookups done ({rp})", flush=True)
            with open(rp) as f:
                out[s] = json.load(f)
            continue
        t0 = time.time()
        P = torch.load(os.path.join(pd, "pool.pt"), map_location="cpu", weights_only=False)
        SETS = torch.load(os.path.join(pd, "sets.pt"), map_location="cpu", weights_only=False)
        m = P["meta"]
        hwd = cfg.hint_walker_fmt.format(s=s)
        if os.path.basename(m["hint_walker"].rstrip("/")) != os.path.basename(hwd.rstrip("/")) or m["seed"] != s:
            raise ValueError(f"{pd}: built with {m['hint_walker']} (seed {m['seed']}), not {hwd} (seed {s})")
        OWN, _ = ho.load_own(pd, int(m["size"]))
        wm, n, iso, t, data, conf = hl.load_hint_walker(hwd, dev)
        edges, nt = t["edges"], data.num_targets
        trees = score_trees(SETS, edges, nt)
        if not torch.equal(OWN["score"]["x"], SETS["score"]["x"]):
            raise ValueError(f"{pd}: the own record's score trees differ from the pool's")
        main, resh, checks = build_prompts(s, trees, edges, nt)
        N, S = len(trees["A"]), main.shape[-1]
        wids = walk_ids(wm.config.vocab_size, "cpu", True)
        starts = torch.stack([trees["A"], trees["B"]], 1)[:, None].expand(-1, 2, -1).reshape(2 * N, 2)
        own = torch.stack([trees["types"], trees["types"].flip(1)], 2)            # [N, a, query]: the own type
        L = {"trees": trees}
        for name, pr, st, forced in (("main", main, starts, False), ("forced", main, starts, True),
                                     ("resh", resh, starts[:, :1], False)):
            dec, p = _walk(wm, pr.reshape(2 * N, S), st, iso, amp, cfg.lookup_bs, dev, forced)
            Q = st.shape[1]
            ptrue = p.gather(-1, (own[:, :, :Q].reshape(2 * N, Q) - FIRST_NODE)[..., None]).squeeze(-1)
            t2, v2 = _top2(p, wids)
            x = {"dec": dec.reshape(N, 2, Q, LOOKUP_ITERS), "ptrue": ptrue.reshape(N, 2, Q),
                 "top2": t2.reshape(N, 2, Q, 2), "top2p": v2.reshape(N, 2, Q, 2)}
            if name == "resh":
                x = {k: v.squeeze(2) for k, v in x.items()}                          # the A query only
            if name != "forced":
                x["p"] = p[:, 0].reshape(N, 2, -1).contiguous()                     # the A query's full p
            L[name] = x
            print(f"lookups s{s} {name}: {N:,} trees, {(time.time() - t0) / 60:.1f} min", flush=True)
        summ = lookup_summary(L)
        meta = {"run": os.path.basename(pd.rstrip("/")), "seed": s, "hint_walker": hwd, "n_max": n,
                "iterations": LOOKUP_ITERS, "device": gpu, "edges": edges, "num_targets": nt, "prompt_tokens": S,
                "prompt_hash": {"main": prompt_hash(main), "resh": prompt_hash(resh)}, "n_trees": N,
                "score_size": int(SETS["score"]["size"]), "config": dataclasses.asdict(cfg)}
        torch.save({**L, "meta": meta}, os.path.join(pd, LOOKUP_PT + ".tmp"))
        os.replace(os.path.join(pd, LOOKUP_PT + ".tmp"), os.path.join(pd, LOOKUP_PT))
        res = {**{k: v for k, v in meta.items() if k != "config"}, "config": meta["config"], "checks": checks,
               "ok": all(x["ok"] for x in checks.values()), "summary": summ, "minutes": (time.time() - t0) / 60}
        with open(rp + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(rp + ".tmp", rp)
        out[s] = res
        print(f"{pd}: lookups written ({N:,} trees, {res['minutes']:.1f} min on {gpu})", flush=True)
        del wm
    print_lookups(out)
    return out


def print_lookups(results: dict) -> dict:
    """The checks and the summary per walker ({walker seed: lookup.json})."""
    yn = lambda x: "yes" if x else "**no**"  # noqa: E731
    print("\n**The prompt checks** (failures per check over the valid score trees; each tree: both assignments' main and "
          "reshuffled prompts):")
    for s, r in sorted(results.items()):
        print(f"- long s{s}: {r['n_trees']:,} trees, {r['prompt_tokens']} tokens, hash main {r['prompt_hash']['main']}, "
              f"reshuffle {r['prompt_hash']['resh']}; " + ", ".join(f"{k} {x['failures']}" for k, x in r["checks"].items())
              + f"; all pass: {yn(r['ok'])} ({r['device']}, {r['minutes']:.1f} min)")
    print("\n**The lookups** (over the valid score trees' pairs of tree and assignment; iteration 1 copies the start, "
          "iteration 2 hops):")
    print("| walker | pairs | copy | hop given copy | accuracy | errors: other type / ⊥ / other name | start at B | both "
          "starts | swap follows | reshuffle unchanged | forced: accuracy (on copy failures) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s, r in sorted(results.items()):
        x = r["summary"]
        print(f"| long s{s} | {x['n_pairs']:,} | {_f(x['copy'], 4)} | {_f(x['hop_given_copy'], 4)} | "
              f"{_f(x['accuracy'], 4)} | {x['other_type']} / {x['dead_end']} / {x['other_name']} | "
              f"{_f(x['accuracy_B'], 4)} | {_f(x['both_own'], 4)} | {_f(x['swap_follows'], 4)} | "
              f"{_f(x['reshuffle_unchanged'], 4)} | {_f(x['forced_accuracy'], 4)} "
              f"({_f(x['forced_accuracy_on_copy_failures'], 4)} of {x['n_copy_failures']}) |")
    print("- confidence groups (count, mean p on the true type): " + "; ".join(
        f"long s{s} " + ", ".join(f"{g} {x['n']} ({_f(x['p_true'], 4)})" for g, x in r["summary"]["groups"].items())
        for s, r in sorted(results.items())))
    ok = bool(results) and all(r["ok"] for r in results.values())
    print(f"**The checks:** {'pass on every prompt of both walkers' if ok else 'fail: the evaluation refuses'}")
    return {"ok": ok}


def lookup_report(dirs: list) -> dict:
    res = {}
    for d in dirs:
        with open(os.path.join(d, LOOKUP_JSON)) as f:
            r = json.load(f)
        res[r["seed"]] = r
    return print_lookups(res)


def load_lookups(pool: str, trees: dict, edges: int, nt: int, seed: int) -> tuple:
    """(lookup.pt, lookup.json) of a pool run; refused unless its checks pass, its trees are the score trees given,
    and the prompts regenerated here hash as stored."""
    rp, pp = os.path.join(pool, LOOKUP_JSON), os.path.join(pool, LOOKUP_PT)
    if not os.path.exists(rp) or not os.path.exists(pp):
        raise FileNotFoundError(f"{pool}: no lookups (hint_acquire --mode lookup)")
    with open(rp) as f:
        info = json.load(f)
    if not info["ok"]:
        raise ValueError(f"{pool}: the lookup prompts' checks fail ({info['checks']})")
    L = torch.load(pp, map_location="cpu", weights_only=False)
    for k in ("index", "x", "A", "B", "types"):
        if not torch.equal(L["trees"][k], trees[k]):
            raise ValueError(f"{pool}: the lookups' trees ({k}) differ from the score trees")
    main, resh, checks = build_prompts(seed, trees, edges, nt)
    if prompt_hash(main) != info["prompt_hash"]["main"] or prompt_hash(resh) != info["prompt_hash"]["resh"]:
        raise ValueError(f"{pool}: the regenerated lookup prompts differ from the stored ones")
    if not all(x["ok"] for x in checks.values()):
        raise ValueError(f"{pool}: the regenerated lookup prompts fail their checks")
    return L, info


# ---------------------------------------------------------------- the acquired keys

def e_ext(model, E: torch.Tensor) -> torch.Tensor:
    """Ē [NODE_POOL + 1, W]: the stage A walker's name embeddings, then its ⊥ (row DEAD_END - FIRST_NODE)."""
    if DEAD_END - FIRST_NODE != NODE_POOL:
        raise ValueError("⊥ must follow the node names")
    return torch.cat([E, model.embed.weight[DEAD_END].detach().float()[None]], 0)


def v6_keys(fe: dict, obs: torch.Tensor) -> dict:
    """V6's keys per assignment with entry 1's observation term from obs [B, 2, W] (row a: the observation for
    assignment a): (rms(c1) unit(obs[:, a]), h2, h3), as hint_value.cell_features builds them."""
    base = fe["vals"][0]
    return {a: torch.cat([rms(base[:, :1]) * _unit(obs[:, a])[:, None], base[:, 1:]], 1) for a in (0, 1)}


def decoded_obs(Ee: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    return Ee[tok - FIRST_NODE]


def continuous_obs(Ee: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """[B, 2, W]: the p-weighted mean of Ē per assignment (p [B, 2, 2,049] over the names and ⊥)."""
    return torch.einsum("bav,vw->baw", p.float(), Ee)


def with_keys(feats: list, keys: list) -> list:
    """A cell's features with its keys replaced (keys: per batch {a: [B, 3, W]}), the values kept."""
    return [(bt, {**fe, "rec": {a: hp.KV(k[a], fe["vals"][a]) for a in (0, 1)}, "keys": k})
            for (bt, fe), k in zip(feats, keys)]


def leaf_mean(P: torch.Tensor, Ts: list) -> torch.Tensor:
    return torch.stack([hs.leaves(P[:, :, 0], P[:, :, 1], T) for T in Ts]).mean(0)


def pair_success(L: torch.Tensor) -> torch.Tensor:
    """[N, 2] expected success per tree and assignment a (over r, the working leaves): (1 + M + R) / 4, hint_pilot.per_tree's
    terms of the two conditions (r, a)."""
    pa2 = L[..., hd.A2 - hd.A1]
    pb = (L[..., hd.B1 - hd.A1] + L[..., hd.B2 - hd.A1]) / 2
    match = torch.tensor([r == a for r, a in hp.CONDS])
    term = torch.where(match, 2 + 2 * pa2, 4 * pb)                              # [N, 4]
    c = lambda r, a: 2 * r + a  # noqa: E731
    return torch.stack([(term[:, c(0, a)] + term[:, c(1, a)]) / 8 for a in (0, 1)], 1)


def ceiling(Ts: list, vis: torch.Tensor, n_invalid: int) -> float:
    """The placebo's ceiling: per visited tree, the best single hint pair (f, d) used on every condition (the tables
    averaged), its expected overall; summed over the visited trees over (visited + invalid)."""
    T = torch.stack(Ts).mean(0)[vis]                                             # [n, 7, 7, 4]
    n = len(T)
    L = T.reshape(n, 49, 1, 4).expand(-1, -1, 4, -1).reshape(n * 49, 4, 4)
    S = hp.per_tree(L)["overall"].reshape(n, 49)
    return float(S.max(1).values.sum() / (n + n_invalid))


def _eq_rows(X: torch.Tensor, Y: torch.Tensor, pairs: torch.Tensor) -> bool:
    """X, Y [N, 4, ...] equal bit for bit on the conditions of the pairs (tree, a) marked in pairs [N, 2]."""
    for a in (0, 1):
        rows = pairs[:, a]
        for r in (0, 1):
            c = 2 * r + a
            if not torch.equal(X[rows, c], Y[rows, c]):
                return False
    return True


# ---------------------------------------------------------------- section 1: the first value permuted

@torch.no_grad()
def value_permutations(h, feats: list, E: torch.Tensor, Ts: list, n_invalid: int, src: str, entries: tuple,
                       draws: int = DRAWS, seed: int = PERM_SEED) -> dict:
    """The value's entries (c1: (0,); later: (1, 2)) permuted across the visited trees, each rescaled to the recipient's
    RMS (hint_committed.permuted_c1), the keys kept. Per draw, on the raw 2,049 entries and per slot and kind (the
    donors with the recipient's A left out): the change in probability on A and the gain on the donor's A (the mean and
    the mean absolute change per tree and condition); the normal and permuted expected success (overall, matched,
    mismatched); the shares of donors with the same A and whose A is one of the recipient's six labeled nodes; the donors'
    hash. The identity permutation must reproduce the normal class outputs bit for bit (identity_equal)."""
    sizes = [len(fe["vals"][0]) for _, fe in feats]
    V = torch.cat([fe["vals"][0] for _, fe in feats])                             # [N, 3, W]
    vis = torch.cat([fe["visited"].cpu() for _, fe in feats]).bool()
    nodes = torch.cat([bt["nodes"].cpu() for bt, _ in feats]).long()
    idx = vis.nonzero().squeeze(1)
    n = len(idx)
    normal = hs.head_outputs(h, feats, src, hv.ARM, E)
    was = h.training
    h.eval()

    def moved(pi: torch.Tensor) -> list:
        Vp = V.clone()
        for j in entries:
            Vp[:, j] = hc.permuted_c1(V[:, j].contiguous(), idx, pi)
        return list(torch.split(Vp, sizes))

    def run(parts: list, donor_A: torch.Tensor) -> tuple:
        P, ce, cc, pa, pd = [], [], [], [], []
        off = 0
        for i, (bt, fe) in enumerate(feats):
            dA = donor_A[off:off + sizes[i]].to(bt["nodes"].device)
            off += sizes[i]
            p, e, c, xa, xd = [], [], [], [], []
            for r, a in hp.CONDS:
                lg, lp = hl.class_lp(h, fe["o1"][(src, r)], hp.KV(fe["keys"][a], parts[i]), E, bt, False)
                p.append(lp.double().exp())
                e.append(hp.hint_classes(lg, bt["nodes"])[0])
                c.append(lp.argmax(-1))
                q = lg.double().softmax(-1)                                          # [B, 2, 2,049]
                xa.append(q.gather(-1, (bt["nodes"][:, 0] - FIRST_NODE)[:, None, None].expand(-1, 2, 1)).squeeze(-1))
                xd.append(q.gather(-1, (dA - FIRST_NODE)[:, None, None].expand(-1, 2, 1)).squeeze(-1))
            P.append(torch.stack(p, 1).cpu())
            ce.append(torch.stack(e, 1).cpu())
            cc.append(torch.stack(c, 1).cpu())
            pa.append(torch.stack(xa, 1).cpu())
            pd.append(torch.stack(xd, 1).cpu())
        return torch.cat(P), torch.cat(ce), torch.cat(cc), torch.cat(pa), torch.cat(pd)

    own_A = nodes[:, 0]
    ident = run(moved(torch.arange(n)), own_A)
    identity = all(torch.equal(x, y) for x, y in zip(ident[:3], normal[:3]))
    en = hs.rule_scores(*normal[:3], Ts, vis, n_invalid)["expected"]
    rows = []
    for d in range(draws):
        s = seed + d
        pi = hr.derangement(n, s)
        donor_A = own_A.clone()
        donor_A[idx] = own_A[idx[pi]]
        normal_d = run(moved(torch.arange(n)), donor_A)                              # the donor's A before
        Pp, cep, ccp, pa, pd = run(moved(pi), donor_A)
        ep = hs.rule_scores(Pp, cep, ccp, Ts, vis, n_invalid)["expected"]
        diff = own_A[idx] != own_A[idx[pi]]
        keep = idx[diff]
        dA = (pa - ident[3])[keep]                                                   # [m, 4, 2]
        gD = (pd - normal_d[4])[keep]
        row = {"seed": s, "donors": hc.donors_hash(idx, pi), "same_A": float((~diff).double().mean()),
               "in_tree": float((nodes[idx] == own_A[idx[pi]][:, None]).any(1).double().mean()),
               "n_compared": int(diff.sum())}
        row.update({f"drop_{k}": en[k] - ep[k] for k in ("overall", "match", "mismatch")})
        row.update({f"permuted_{k}": ep[k] for k in ("overall", "match", "mismatch")})
        for si, slot in enumerate(SLOTS):
            for kind, sel in KINDS:
                row[f"A_{slot}_{kind}"] = float(dA[:, sel, si].mean())
                row[f"A_{slot}_{kind}_abs"] = float(dA[:, sel, si].abs().mean())
                row[f"donor_{slot}_{kind}"] = float(gD[:, sel, si].mean())
                row[f"donor_{slot}_{kind}_abs"] = float(gD[:, sel, si].abs().mean())
        rows.append(row)
    h.train(was)
    keys = [k for k in rows[0] if k not in ("seed", "donors")]
    agg = {k: {"mean": sum(r[k] for r in rows) / len(rows), "min": min(r[k] for r in rows),
               "max": max(r[k] for r in rows)} for k in keys}
    pA = ident[3][idx]
    return {"source": src, "entries": list(entries), "n": n, "identity_equal": identity,
            "normal": {**{k: en[k] for k in ("overall", "match", "mismatch")},
                       **{f"A_{slot}_{kind}": float(pA[:, sel, si].mean()) for si, slot in enumerate(SLOTS)
                          for kind, sel in KINDS}},
            "draws": rows, "summary": agg}


# ---------------------------------------------------------------- the evaluation

@dataclasses.dataclass
class AcquireConfig:
    walker: str = ""
    c1: str = ""
    pool: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    seed: int = 0
    replicate: int = 0
    cutoff: float = hv.H_CUT
    step10_fmt: str = "checkpoints/extrap/blrK_s{s}_r{r}"
    walker_step: int = 0
    c1_step: int = hp.C1_STEPS
    batch_size: int = 128
    device: str = "cuda"
    eval_bs: int = 256

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)


def load_heads(step10: str, W: int, device) -> tuple:
    """Step 10's V6·O and V6·C1 heads (ckpt_latest.pt, the final step) and its result.json."""
    rp, cp = os.path.join(step10, "result.json"), os.path.join(step10, "ckpt_latest.pt")
    for p in (rp, cp):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: missing (step 10's completed run is needed)")
    with open(rp) as f:
        r10 = json.load(f)
    ck = torch.load(cp, map_location=device, weights_only=False)
    if ck["step"] != r10["end_step"]:
        raise ValueError(f"{cp}: step {ck['step']}, the run's final step is {r10['end_step']}")
    heads = {}
    for c in CELLS:
        h = hm.TwinHintHeads(W).to(device)
        h.load_state_dict(ck["heads"][c])
        h.eval()
        heads[c] = h
    return heads, r10


def _split(x: torch.Tensor, sizes: list) -> list:
    return list(torch.split(x, sizes))


@torch.no_grad()
def evaluate(cfg: AcquireConfig) -> dict:
    """One walker and head seed: the reproduction of step 10's V6 scores, the acquired keys, the controls, section 1;
    result.json (refused if a check fails)."""
    result_path = os.path.join(cfg.run_dir, "result.json")
    if os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    t0 = time.time()
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    c1m = hp.load_c1(cfg.c1, model, cfg.walker, device, cfg.c1_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E = hp.name_embeddings(model)
    Ee = e_ext(model, E)
    W = model.config.width
    P, SETS = hs.load_pool(hs.StochConfig(walker=cfg.walker, pool=cfg.pool, seed=cfg.seed, batch_size=cfg.batch_size),
                           edges, nt)
    OWN, info = ho.load_own(cfg.pool, int(P["meta"]["size"]))
    HO, hinfo = hv.load_handoff(cfg.pool, OWN)
    trees = score_trees(SETS, edges, nt)
    LK, linfo = load_lookups(cfg.pool, trees, edges, nt, cfg.seed)
    step10 = cfg.step10_fmt.format(s=cfg.seed, r=cfg.replicate)
    heads, r10 = load_heads(step10, W, device)
    if r10["seed"] != cfg.seed or r10["replicate"] != cfg.replicate:
        raise ValueError(f"{step10}: seed {r10['seed']}, replicate {r10['replicate']}")
    print(f"{cfg.run_name}: seed {cfg.seed}, replicate {cfg.replicate}, step 10's {os.path.basename(step10)} on {gpu}; "
          f"lookups on {linfo['device']}", flush=True)
    # the score trees' features, as step 10 computed them
    feats0, ninv = ho.set_features(model, c1m, SETS["score"], OWN["score"], "score", edges, nt, n, isolate, amp, E,
                                   cfg.cutoff, cfg.eval_bs, device, extra={"own_c1": HO["score"]["c1"]})
    feats = [(bt, hv.cell_features({"stageA": F["stageA"], "own": ho.own_features(F["stageA"], bt["own_hs"], bt, E,
                                                                                    True)}, bt, E, True, CELLS))
             for bt, F in feats0]
    of = lambda c: [(bt, C[c]) for bt, C in feats]  # noqa: E731
    rule_keys = {"H": H_KEYS, "greedy": ["table7"]}
    Ts = {r: hs.set_tables(feats, ks) for r, ks in rule_keys.items()}
    vis = torch.cat([C[CELLS[0]]["visited"].cpu() for _, C in feats]).bool()
    q = int(vis.sum()) / (int(vis.sum()) + ninv)
    res = {"run": cfg.run_name, "kind": "acquire", "seed": cfg.seed, "replicate": cfg.replicate,
           "head_seed": r10.get("head_seed"), "walker": cfg.walker, "c1": cfg.c1, "pool": cfg.pool, "device": gpu,
           "cutoff": cfg.cutoff, "walker_step": wstep, "step10_run": step10, "step10_device": r10["device"],
           "lookup_device": linfo["device"], "lookup_hash": linfo["prompt_hash"], "pool_device": P["meta"]["device"],
           "record_device": info["device"], "handoff_device": hinfo["device"], "n_score": int(vis.sum()),
           "n_invalid": ninv, "rows": {r: hs.rows_of(T, vis) for r, T in Ts.items()}, "eval": {}, "reproduction": {}}
    # the lookups, aligned with the features' trees (the valid score trees, in order)
    nodes = torch.cat([bt["nodes"].cpu() for bt, _ in feats]).long()
    types = torch.cat([bt["types"].cpu() for bt, _ in feats]).long()
    if not (torch.equal(nodes[:, 0], trees["A"]) and torch.equal(nodes[:, 1], trees["B"])
            and torch.equal(types, trees["types"])):
        raise ValueError("the lookups' trees and the features' trees differ")
    sizes = [len(bt["nodes"]) for bt, _ in feats]
    own = types                                                                  # [N, 2]: type(A) per assignment a
    tok = {"main": LK["main"]["dec"][:, :, 0, 1], "resh": LK["resh"]["dec"][:, :, 1]}
    tok["swap"] = tok["main"].flip(1)
    pp = {"main": LK["main"]["p"], "resh": LK["resh"]["p"]}
    pp["swap"] = pp["main"].flip(1)
    correct = tok["main"] == own
    follows = tok["swap"] == own.flip(1)
    unchanged = tok["resh"] == tok["main"]
    res["lookups"] = lookup_summary(LK, vis)
    res["lookups_all"] = linfo["summary"]
    checks, acq, ctrl, groups, errors, s1 = {}, {}, {}, {}, {}, {}
    vp = vis[:, None].expand(-1, 2)
    Hs = Ts["H"]
    for c in CELLS:
        h, src, fc = heads[c], hv.source(c), of(c)
        Pk, ce, cc, v_ = hs.head_outputs(h, fc, src, hv.ARM, E)
        res["eval"][c] = {r: hs.rule_scores(Pk, ce, cc, T, v_, ninv) for r, T in Ts.items()}
        res["reproduction"][c] = hv.reproduces(res, r10, c, c, False)
        sup = {"P": Pk, "S": pair_success(leaf_mean(Pk, Hs))}

        def run(obs_of) -> dict:
            ks = [v6_keys(fe, obs_of(i, bt, fe)) for i, (bt, fe) in enumerate(fc)]
            Px, cex, ccx, vx = hs.head_outputs(h, with_keys(fc, ks), src, hv.ARM, E)
            return {"P": Px, "keys": ks, "scores": hs.rule_scores(Px, cex, ccx, Hs, vx, ninv),
                    "S": pair_success(leaf_mean(Px, Hs))}
        dev_ = lambda x: x.to(Ee.device)  # noqa: E731
        split_tok = {k: _split(x, sizes) for k, x in tok.items()}
        split_p = {k: _split(x, sizes) for k, x in pp.items()}
        rebuilt = run(lambda i, bt, fe: decoded_obs(Ee, dev_(bt["types"].long())))
        checks[f"{c} supplied_keys_rebuilt"] = all(torch.equal(k[a], fe["keys"][a]) for k, (_, fe) in
                                                   zip(rebuilt["keys"], fc) for a in (0, 1)) and \
            torch.equal(rebuilt["P"], Pk)
        R = {}
        for k in ("main", "swap", "resh"):
            R[f"decoded_{k}"] = run(lambda i, bt, fe, k=k: decoded_obs(Ee, dev_(split_tok[k][i])))
            R[f"continuous_{k}"] = run(lambda i, bt, fe, k=k: continuous_obs(Ee, dev_(split_p[k][i])))
        flip = run(lambda i, bt, fe: decoded_obs(Ee, dev_(bt["types"].long().flip(1))))      # the key-only flip
        # the checks: a correct decoded lookup reproduces V6's key and hints; the swap's hints equal the key-only
        # flip's where it follows; the reshuffle's where it is unchanged
        ck_keys = True
        off = 0
        for (bt, fe), k in zip(fc, R["decoded_main"]["keys"]):
            cr = correct[off:off + len(bt["nodes"])].to(k[0].device)
            off += len(bt["nodes"])
            for a in (0, 1):
                ck_keys = ck_keys and torch.equal(k[a][cr[:, a]], fe["keys"][a][cr[:, a]])
        checks[f"{c} decoded_correct_keys"] = ck_keys
        checks[f"{c} decoded_correct_hints"] = _eq_rows(R["decoded_main"]["P"], Pk, correct)
        checks[f"{c} swap_equals_flip"] = _eq_rows(R["decoded_swap"]["P"], flip["P"], follows)
        checks[f"{c} reshuffle_identical"] = _eq_rows(R["decoded_resh"]["P"], R["decoded_main"]["P"], unchanged)
        # the scores, the bound, the error breakdown
        S_sup = res["eval"][c]["H"]["expected"]
        out = {}
        for key in ACQUIRED:
            x = R[f"{key}_main"]
            e = x["scores"]["expected"]
            out[key] = {"H": x["scores"],
                        "paired": {k: e[k] - S_sup[k] for k in ("overall", "match", "mismatch")}}
        err = vp & ~correct
        n_pairs, n_err = int(vp.sum()), int(err.sum())
        eps = n_err / n_pairs if n_pairs else 0.0
        dS = S_sup["overall"] - out["decoded"]["H"]["expected"]["overall"]
        cost = (sup["S"] - R["decoded_main"]["S"])[err]
        mean_cost = float(cost.mean()) if n_err else 0.0
        errors[c] = {"n_pairs": n_pairs, "errors": n_err, "epsilon": eps, "loss": dS, "bound": eps / 2,
                     "other_type": int((err & (tok["main"] == own.flip(1))).sum()),
                     "dead_end": int((err & (tok["main"] == DEAD_END)).sum()), "mean_cost": mean_cost,
                     "identity_residual": dS - q * eps * mean_cost}
        checks[f"{c} bound"] = abs(dS) <= eps / 2 + BOUND_TOL
        checks[f"{c} error_identity"] = abs(errors[c]["identity_residual"]) <= BOUND_TOL
        # the confidence groups: the paired difference continuous - decoded per pair
        top = LK["main"]["top2p"][:, :, 0, 0]
        gsel = {"confident": correct & (top >= CONF_CUT), "unsure": correct & (top < CONF_CUT), "incorrect": ~correct}
        diff = R["continuous_main"]["S"] - R["decoded_main"]["S"]
        ptrue = LK["main"]["ptrue"][:, :, 0]
        groups[c] = {g: {"n": int((x & vp).sum()), "p_true": float(ptrue[x & vp].mean()) if bool((x & vp).any()) else None,
                         "diff": float(diff[x & vp].mean()) if bool((x & vp).any()) else None,
                         "sparse": int((x & vp).sum()) < SPARSE} for g, x in gsel.items()}
        # the controls: the swap (reported scores), the reshuffle, the placebo and its ceiling
        cl = ceiling(Hs, vis, ninv)
        cx = {"ceiling": cl}
        for key in ACQUIRED:
            m_, s_, r_ = R[f"{key}_main"], R[f"{key}_swap"], R[f"{key}_resh"]
            Lp = (leaf_mean(m_["P"], Hs) + leaf_mean(s_["P"], Hs)) / 2
            S_pl = hl.expected_scores(Lp, vis, ninv)["overall"]
            half = (m_["scores"]["expected"]["overall"] + s_["scores"]["expected"]["overall"]) / 2
            cx[key] = {"swap": {"overall": s_["scores"]["expected"]["overall"],
                                "match": s_["scores"]["expected"]["match"],
                                "mismatch": s_["scores"]["expected"]["mismatch"]},
                       "reshuffle": {"overall": r_["scores"]["expected"]["overall"],
                                     "change": r_["scores"]["expected"]["overall"] - m_["scores"]["expected"]["overall"],
                                     "mean_abs_hint_change": float((r_["P"] - m_["P"])[vis].abs().mean())},
                       "placebo": {"overall": S_pl, "half_sum": half, "residual": S_pl - half,
                                   "below_ceiling": S_pl <= cl + EPS}}
            checks[f"{c} placebo_{key}_ceiling"] = S_pl <= cl + EPS
            checks[f"{c} placebo_{key}_mixture"] = abs(S_pl - half) <= BOUND_TOL
        ctrl[c] = cx
        acq[c] = out
        # section 1: the first value (and, reported, h2 and h3) permuted with step 10's donors
        s1[c] = {k: value_permutations(h, fc, E, Hs, ninv, src, ent) for k, ent in PERMUTED_ENTRIES.items()}
        for k, x in s1[c].items():
            checks[f"{c} permutation_{k}_identity"] = x["identity_equal"]
    d10 = [d["donors"] for d in r10.get("permutations", {}).get(hc.V5O, {}).get("draws", [])]
    res["donors_step10"] = {"step10": d10, "here": [d["donors"] for d in s1[V6O]["c1"]["draws"]]}
    res["donors_step10"]["equal"] = res["donors_step10"]["step10"] == res["donors_step10"]["here"]
    res.update({"acquired": acq, "controls": ctrl, "groups": groups, "errors": errors, "section1": s1,
                "checks": checks, "minutes": (time.time() - t0) / 60})
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise RuntimeError(f"step 11's checks fail: {bad}")
    os.makedirs(cfg.run_dir, exist_ok=True)
    with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
        json.dump({"hint_acquire": dataclasses.asdict(cfg), "device": gpu, "step10_run": step10}, f, indent=1)
    with open(result_path + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(result_path + ".tmp", result_path)
    print(f"{cfg.run_name}: written ({res['minutes']:.1f} min on {gpu})", flush=True)
    return res


# ---------------------------------------------------------------- the criteria, the predictions, the readings

def acquired_eval(r: dict, c: str, key: str) -> dict:
    return r["eval"][c]["H"] if key == "supplied" else r["acquired"][c][key]["H"]


def meets(r: dict, c: str, key: str) -> bool:
    """Usefulness per seed (step 5's, at H): expected overall >= 0.70 and the favorite-off drop on matched retries >=
    G / 2, G on the job's score trees."""
    e = acquired_eval(r, c, key)
    return bool(e["expected"]["overall"] >= hs.LINE - EPS and e["drop_match"] >= r["rows"]["H"]["G"] / 2 - EPS)


def swap_meets(r: dict, c: str, key: str) -> bool:
    sw = acquired_eval(r, c, key)["swap"]
    return bool(sw["loss"]["mismatch"] >= sw["reference"]["mismatch"] / 2 - EPS)


READ_KEYS = {
    "both": "The continuous interface works. If the predictions are nearly one-hot, the experiment says little about "
            "handling uncertainty.",
    "decoded": "This frozen head loses performance with the mixture. Check whether the loss persists on correct lookups "
               "before attributing it to mixing.",
    "continuous": "Check whether the probability kept on the true type rescues retries when the top token is wrong.",
    "neither": "Use the copy, hop and binding checks to locate the retrieval errors. Compare both keys on correct "
               "lookups to assess any further loss."}
READ_BINDING = "If the decoded lookup doesn't follow the swap, the lookup isn't reading the binding, and the acquired " \
               "key isn't the observation."
READ_OTHER = "Any other pattern is recorded and examined before it is read."
READ_FOLLOWS = "The donor's name follows: V6 retrieves the action from that entry."


def compare(runs: list) -> dict:
    """Per walker: the reproduction, the lookups (the same in every replicate), per cell and acquired key the criteria
    and the paired loss, the pass; the confidence groups; the controls; section 1; predictions 1-6; the readings."""
    by = {}
    for r in runs:
        by.setdefault(r["seed"], []).append(r)
    walkers = sorted(by)
    rs_ = {w: sorted(by[w], key=lambda r: r["replicate"]) for w in walkers}
    look = {w: rs_[w][0]["lookups"] for w in walkers}
    look_same = {w: all(r["lookups"] == look[w] for r in rs_[w]) for w in walkers}
    crit = {}
    for w in walkers:
        for c in CELLS:
            for key in ("supplied",) + ACQUIRED:
                ms = [meets(r, c, key) for r in rs_[w]]
                sm = [swap_meets(r, c, key) for r in rs_[w]]
                loss = [r["eval"][c]["H"]["expected"]["overall"] - acquired_eval(r, c, key)["expected"]["overall"]
                        for r in rs_[w]]
                ml = sum(loss) / len(loss)
                crit[(w, c, key)] = {"meets": ms, "useful": sum(ms) >= hs.SEEDS_NEEDED, "swap": sm,
                                     "swap_met": sum(sm) >= hs.SEEDS_NEEDED, "loss": loss, "mean_loss": ml,
                                     "loss_ok": ml <= LOSS_LINE + EPS}
    passes = {}
    for c in CELLS:
        for key in ACQUIRED:
            ok = all(crit[(w, c, key)]["useful"] and crit[(w, c, key)]["loss_ok"] for w in walkers)
            sw = crit[(SECONDARY_WALKER, c, key)]["swap_met"] if SECONDARY_WALKER in walkers else None
            passes[(c, key)] = {"met": bool(ok and sw) if sw is not None else None,
                                "useful_loss": ok, "swap_s1": sw}
    grp = {}
    for w in walkers:
        for c in CELLS:
            g = {}
            for name in GROUPS:
                xs = [r["groups"][c][name] for r in rs_[w]]
                ds = [x["diff"] for x in xs if x["diff"] is not None]
                g[name] = {"n": xs[0]["n"], "p_true": xs[0]["p_true"], "diffs": [x["diff"] for x in xs],
                           "mean_diff": sum(ds) / len(ds) if ds else None, "sparse": xs[0]["sparse"]}
            grp[(w, c)] = g
    s1 = {}
    for w in walkers:
        for c in CELLS:
            for k in PERMUTED_ENTRIES:
                seeds = [{kk: x["mean"] for kk, x in r["section1"][c][k]["summary"].items()} for r in rs_[w]]
                mean = {kk: sum(s[kk] for s in seeds) / len(seeds) for kk in seeds[0]}
                follows = {f"{slot}_{kind}": mean[f"donor_{slot}_{kind}"] >= P6_GAIN - EPS for slot, kind in INDICATED}
                donors = [[d["donors"] for d in r["section1"][c][k]["draws"]] for r in rs_[w]]
                s1[(w, c, k)] = {"seeds": seeds, "mean": mean, "follows": follows,
                                 "donors_agree": all(x == donors[0] for x in donors),
                                 "donors_step10": all(r["donors_step10"]["equal"] for r in rs_[w])}
    repro = [{"run": r["run"], **{c: r["reproduction"][c] for c in CELLS}} for r in runs]
    P = {}
    xs = [x[c] for x in repro for c in CELLS]
    P["1_reproduces"] = {"met": all(x["holds"] for x in xs)}
    acc = {w: look[w]["accuracy"] for w in walkers}
    P["2_accuracy"] = {"accuracy": acc, "met": all(a is not None and a >= ACC_LINE - EPS for a in acc.values())}
    P["3_decoded"] = {"met": passes[(PRIMARY, "decoded")]["met"]}
    p4 = {w: grp[(w, PRIMARY)]["confident"]["mean_diff"] for w in walkers}
    close = all(x is not None and abs(x) <= P4_LINE + EPS for x in p4.values())
    cp = passes[(PRIMARY, "continuous")]["met"]
    P["4_continuous"] = {"passes": cp, "confident_diff": p4, "close": close,
                         "met": None if cp is None else bool(cp and close)}
    p5 = {w: {"swap": look[w]["swap_follows"], "reshuffle": look[w]["reshuffle_unchanged"]} for w in walkers}
    P["5_controls"] = {"rates": p5, "met": all(x["swap"] >= FOLLOW_LINE - EPS and x["reshuffle"] >= FOLLOW_LINE - EPS
                                               for x in p5.values())}
    p6 = {w: {f"{slot}_{kind}": s1[(w, PRIMARY, "c1")]["mean"][f"donor_{slot}_{kind}"] for slot, kind in INDICATED}
          for w in walkers}
    P["6_diagnostic"] = {"gains": p6, "met": all(v >= P6_GAIN - EPS for x in p6.values() for v in x.values())}
    dp, cpm = passes[(PRIMARY, "decoded")]["met"], passes[(PRIMARY, "continuous")]["met"]
    row = None if dp is None or cpm is None else (
        "both" if dp and cpm else "decoded" if dp else "continuous" if cpm else "neither")
    binding = any(look[w]["swap_follows"] < FOLLOW_LINE - EPS for w in walkers)
    return {"walkers": walkers, "lookups": look, "lookups_same": look_same,
            "criteria": {f"s{w} {c} {k}": x for (w, c, k), x in crit.items()},
            "passes": {f"{c} {k}": x for (c, k), x in passes.items()},
            "groups": {f"s{w} {c}": x for (w, c), x in grp.items()},
            "section1": {f"s{w} {c} {k}": x for (w, c, k), x in s1.items()}, "reproduction": repro,
            "predictions": P, "reading": row, "binding": binding,
            "devices": {r["run"]: r["device"] for r in runs}}


# ---------------------------------------------------------------- the report

def print_run(r: dict) -> None:
    yn = lambda x: "yes" if x else "**no**"  # noqa: E731
    print(f"\n{r['run']}: walker s{r['seed']}, replicate {r['replicate']} on {r['device']} (step 10 on "
          f"{r['step10_device']}, lookups on {r['lookup_device']}); {r['n_score']} visited score trees, "
          f"{r['n_invalid']} invalid; G {r['rows']['H']['G']:+.4f}, C {r['rows']['H']['collision']:+.4f}; "
          f"{r['minutes']:.1f} min")
    print("| cell | key | expected overall | matched / mismatched | change from supplied: overall / matched / "
          "mismatched | drop on matched | swap loss (C / 2) | useful |")
    print("|---|---|---|---|---|---|---|---|")
    for c in CELLS:
        for key in ("supplied",) + ACQUIRED:
            e = acquired_eval(r, c, key)
            pdiff = ("–" if key == "supplied" else " / ".join(f"{v:+.5f}" for v in r["acquired"][c][key]["paired"].values()))
            print(f"| {LABEL[c]} | {key} | {e['expected']['overall']:.5f} | {e['expected']['match']:.4f} / "
                  f"{e['expected']['mismatch']:.4f} | {pdiff} | {e['drop_match']:.4f} | "
                  f"{e['swap']['loss']['mismatch']:.4f} ({e['swap']['reference']['mismatch'] / 2:.4f}) | "
                  f"{yn(meets(r, c, key))} |")
    for c in CELLS:
        x = r["errors"][c]
        print(f"- {LABEL[c]}, the decoded key's errors: {x['errors']} of {x['n_pairs']} pairs (epsilon {x['epsilon']:.5f}; "
              f"the other type {x['other_type']}, ⊥ {x['dead_end']}); loss {x['loss']:+.6f} against epsilon / 2 "
              f"{x['bound']:.6f}; mean cost per error {x['mean_cost']:+.5f}")
        g = r["groups"][c]
        print(f"- {LABEL[c]}, continuous - decoded per pair: " + "; ".join(
            f"{k} n {v['n']} (p on the true type {_f(v['p_true'], 4)}): {_f(v['diff'], 6)}"
            + (" (sparse)" if v["sparse"] else "") for k, v in g.items()))
        cx = r["controls"][c]
        print(f"- {LABEL[c]}, controls (ceiling {cx['ceiling']:.5f}): " + "; ".join(
            f"{k}: swap {v['swap']['overall']:.5f}, reshuffle {v['reshuffle']['change']:+.6f} (mean |hint change| "
            f"{v['reshuffle']['mean_abs_hint_change']:.2e}), placebo {v['placebo']['overall']:.5f}"
            for k, v in ((k, cx[k]) for k in ACQUIRED)))
        for k, y in r["section1"][c].items():
            s = y["summary"]
            print(f"- {LABEL[c]}, {k} permuted ({y['n']} trees; identity {'bit for bit' if y['identity_equal'] else '**differs**'}; "
                  f"same A {s['same_A']['mean']:.4f}, in the tree {s['in_tree']['mean']:.4f}): drop overall "
                  f"{s['drop_overall']['mean']:+.5f} (matched {s['drop_match']['mean']:+.5f}, mismatched "
                  f"{s['drop_mismatch']['mean']:+.5f}); " + "; ".join(
                      f"{slot} {kind}: A {s[f'A_{slot}_{kind}']['mean']:+.4f} ({s[f'A_{slot}_{kind}_abs']['mean']:.4f}), "
                      f"donor {s[f'donor_{slot}_{kind}']['mean']:+.4f} ({s[f'donor_{slot}_{kind}_abs']['mean']:.4f})"
                      for slot in SLOTS for kind, _ in KINDS))
    print("- checks: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in r["checks"].items()))


def _load(path: str):
    return hv._load(path) if path else None


def report(dirs: list) -> dict:
    runs = [r for r in (_load(d) for d in dirs) if r is not None]
    for d in dirs:
        if _load(d) is None:
            print(f"{d}: no result.json")
    if not runs:
        return {}
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        print_run(r)
    c = compare(runs)
    P = c["predictions"]
    met = lambda x: "–" if x is None else ("met" if x else "missed")  # noqa: E731
    print("\n**Devices:** " + "; ".join(f"{k} {v}" for k, v in c["devices"].items()))
    print(f"\n**The reproduction** (V6·O and V6·C1 against step 10's: equal where the device names match exactly, else "
          f"within {hv.REPRO} in expected overall at H):")
    for x in c["reproduction"]:
        print(f"- {x['run']}: " + "; ".join(
            f"{LABEL[k]} {'same' if x[k]['same_device'] else 'different'} device ({x[k]['device']}), "
            + ("equal" if x[k]["equal"] else format(x[k]["difference"], "+.5f")) + f": {'holds' if x[k]['holds'] else 'fails'}"
            for k in CELLS))
    print("\n**The lookups** (the scored pairs of tree and assignment; the same in every replicate):")
    for w, x in c["lookups"].items():
        print(f"- long s{w}: {x['n_pairs']} pairs; copy {_f(x['copy'], 4)}, hop given copy {_f(x['hop_given_copy'], 4)}, "
              f"accuracy {_f(x['accuracy'], 4)} ({x['errors']} errors: the other type {x['other_type']}, ⊥ "
              f"{x['dead_end']}, another name {x['other_name']}); start at B {_f(x['accuracy_B'], 4)}, both starts "
              f"{_f(x['both_own'], 4)}; swap follows {_f(x['swap_follows'], 4)}; reshuffle unchanged "
              f"{_f(x['reshuffle_unchanged'], 4)}; forced first handoff {_f(x['forced_accuracy'], 4)}"
              + ("" if c["lookups_same"][w] else " (**differ across the replicates**)"))
    print(f"\n**The criteria per acquired key** (usefulness in at least {hs.SEEDS_NEEDED} of 3 seeds; the swap test on "
          f"long s1; the mean loss against supplied V6 paired by seed <= {LOSS_LINE}):")
    for k, x in c["criteria"].items():
        w, cell, key = k.split(" ")
        if key == "supplied":
            continue
        print(f"- {w} {LABEL[cell]} {key}: useful " + " / ".join("yes" if m else "no" for m in x["meets"])
              + f" ({'meets' if x['useful'] else 'does not meet'}); swap " + " / ".join("yes" if m else "no" for m in x["swap"])
              + f"; loss " + ", ".join(f"{v:+.5f}" for v in x["loss"]) + f", mean {x['mean_loss']:+.5f} "
              + ("(within)" if x["loss_ok"] else "(**above**)"))
    for k, x in c["passes"].items():
        cell, key = k.split(" ")
        print(f"- {LABEL[cell]} {key}: {'passes' if x['met'] else 'does not pass'}" + ("" if cell == PRIMARY else " (reported)"))
    print("\n**The confidence groups** (per walker: count, mean p on the true type; continuous - decoded per pair, per "
          "head seed):")
    for k, g in c["groups"].items():
        w, cell = k.split(" ")
        print(f"- {w} {LABEL[cell]}: " + "; ".join(
            f"{name} {x['n']} ({_f(x['p_true'], 4)}): " + ", ".join(_f(d, 6) for d in x["diffs"])
            + f", mean {_f(x['mean_diff'], 6)}" + (" (sparse)" if x["sparse"] else "") for name, x in g.items()))
    print(f"\n**Section 1** (per walker, cell and permuted entries: the mean over the seeds of the means over the draws; "
          f"\"follows\": the donor's gain >= {P6_GAIN} in the indicated slot):")
    for k, x in c["section1"].items():
        w, cell, ent = k.split(" ")
        m = x["mean"]
        print(f"- {w} {LABEL[cell]} {ent}: " + "; ".join(
            f"{slot} {kind}: A {m[f'A_{slot}_{kind}']:+.4f} (mean absolute {m[f'A_{slot}_{kind}_abs']:.4f}), donor "
            f"{m[f'donor_{slot}_{kind}']:+.4f} ({m[f'donor_{slot}_{kind}_abs']:.4f})" for slot in SLOTS for kind, _ in KINDS)
            + f"; drop {m['drop_overall']:+.5f} (matched {m['drop_match']:+.5f}, mismatched {m['drop_mismatch']:+.5f}); "
            + "; ".join(f"{s_}: {READ_FOLLOWS if v else 'read after the fact'}" for s_, v in x["follows"].items())
            + f"; donors {'agree' if x['donors_agree'] else '**differ**'} across the replicates, "
              f"{'equal' if x['donors_step10'] else '**differ from**'} step 10's")
    print("\n**The predictions:**")
    print(f"1. V6·O and V6·C1 reproduce step 10: {met(P['1_reproduces']['met'])}")
    print("2. Lookup accuracy >= 98% on both walkers: " + "; ".join(
        f"long s{w} {_f(a, 4)}" for w, a in P["2_accuracy"]["accuracy"].items()) + f" — {met(P['2_accuracy']['met'])}")
    print(f"3. Decoded feedback passes: {met(P['3_decoded']['met'])}")
    p4 = P["4_continuous"]
    print(f"4. Continuous feedback passes ({met(p4['passes'])}) and, on confident correct lookups, the paired difference "
          f"is within ±{P4_LINE}: " + "; ".join(f"long s{w} {_f(v, 6)}" for w, v in p4["confident_diff"].items())
          + f" — {met(p4['met'])}")
    print("5. The controls behave (swap followed, reshuffle unchanged, each >= 98%): " + "; ".join(
        f"long s{w} {_f(x['swap'], 4)} / {_f(x['reshuffle'], 4)}" for w, x in P["5_controls"]["rates"].items())
          + f" — {met(P['5_controls']['met'])}")
    print("6. With C1, the donor's branch gains >= 0.50 in each indicated slot: " + "; ".join(
        f"long s{w} " + ", ".join(f"{k} {v:+.4f}" for k, v in x.items()) for w, x in P["6_diagnostic"]["gains"].items())
          + f" — {met(P['6_diagnostic']['met'])}")
    print("\n**The reading:** " + ("–" if c["reading"] is None else READ_KEYS[c["reading"]])
          + (f" {READ_BINDING}" if c["binding"] else ""))
    return c


# ---------------------------------------------------------------- the command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="eval", choices=("eval", "lookup"))
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--lookup_report", nargs="+", default=None)
    seen = set()
    for cls in (AcquireConfig, LookupConfig):
        for f in dataclasses.fields(cls):
            if f.name in seen:
                continue
            seen.add(f.name)
            typ = {"int": int, "float": float}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            p.add_argument(f"--{f.name}", type=typ, default=None)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    if a.lookup_report:
        lookup_report(a.lookup_report)
        return
    cls = LookupConfig if a.mode == "lookup" else AcquireConfig
    cfg = cls(**{f.name: getattr(a, f.name) for f in dataclasses.fields(cls) if getattr(a, f.name) is not None})
    if a.mode == "lookup":
        build_lookups(cfg)
    else:
        evaluate(cfg)


if __name__ == "__main__":
    main()
