"""Tests of the generator, the datasets, storage and the audit (looped_lm/dataset_generation).

    python tests/looped_lm/test_generator.py
"""
import itertools
import json
import os
import sys
import tempfile
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from looped_lm.dataset_generation import audit as audit_mod  # noqa: E402
from looped_lm.dataset_generation import formats, suite  # noqa: E402
from looped_lm.dataset_generation.checker import CheckError, check_sample, parse  # noqa: E402
from looped_lm.dataset_generation.config import ANSWER_FORMATS, EDGE_ORDERS, TARGET_POSITIONS, TaskConfig  # noqa: E402
from looped_lm.dataset_generation.dataset import GeneratedDataset, StoredDataset, TrainStream, collate  # noqa: E402
from looped_lm.dataset_generation.generate import batch_edges, make_batch, make_sample  # noqa: E402
from looped_lm.dataset_generation.storage import (HOP_NODE, HOP_TERMINAL_ABSORBED, HOP_TERMINAL_EXACT,  # noqa: E402
                                                  StoredSet, hop_metadata, write_set)
from looped_lm.dataset_generation.vocab import (ARROW, ASK, BACKTRACK, CLOSE, DEAD_END, EOS, OPEN, QUERY, SEP,  # noqa: E402
                                                STRIDE_TOKENS, STRIDE_VOCAB, TARGET_END, TERM_VOCAB, VOCAB, Vocab,
                                                hops, stride_token)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_checker import N, seq  # noqa: E402

# dfs_dead belongs to one task (uniform shapes, dead ends ending in "> ⊥"): tests/looped_lm/test_extrap.py
FORMATS = [f for f in ANSWER_FORMATS if f != "dfs_dead"]

MIXED = dict(depth={"range": [1, 6]}, branching={"range": [1, 4]}, num_queries={"range": [1, 3]},
             num_distractors={"range": [1, 3]}, total_edges={"range": [8, 150]})
# For the training stream: one distractor, and every edge count fits the worst case 3 * 24 + 24 = 96
STREAM = dict(MIXED, num_distractors=1, total_edges={"range": [96, 150]})
# Fixed mode: 4-7 targets; worst case 3 queries x 24 + 4 distractors as chains of depth 6 = 96
FIXED = dict(targets_mode="fixed", depth={"range": [1, 6]}, branching={"range": [1, 4]},
             num_queries={"range": [1, 3]}, num_targets={"range": [4, 7]}, total_edges={"range": [96, 150]})
# Fixed mode, trimming often: worst case 2 x 36 + 9 chains x 6 = 126 edges, untrimmed up to 10 x 36 = 360
TIGHT = dict(targets_mode="fixed", depth={"range": [2, 6]}, branching={"range": [2, 6]},
             num_queries={"range": [1, 2]}, num_targets={"range": [6, 10]}, total_edges={"range": [126, 200]})
SUITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "looped_lm", "dataset_generation",
                     "configs", "eval_suite.json")
CONFIGS = os.path.join(os.path.dirname(SUITE))


def same_sample(a, b):
    for k in ("tokens", "loss_mask", "query_index", "depth", "branching", "role", "pred_pos"):
        x = a[k] if isinstance(a, dict) else getattr(a, k)
        y = b[k] if isinstance(b, dict) else getattr(b, k)
        if not np.array_equal(np.asarray(x), np.asarray(y)):
            return False
    qa = a["queries"] if isinstance(a, dict) else a.queries
    qb = b["queries"] if isinstance(b, dict) else b.queries
    return qa == qb


def test_checker_accepts_every_configuration():
    n = 0
    for fmt, order, pos, term in itertools.product(FORMATS, EDGE_ORDERS, TARGET_POSITIONS, (False, True)):
        if fmt == "dfs_term" and not term:
            continue
        cfg = TaskConfig(**MIXED, answer_format=fmt, edge_order=order, targets_position=pos, terminal_edges=term)
        for i in range(25):
            s = make_sample(cfg, 5, i)
            check_sample(s, fmt, order, pos, num_edges=s.num_edges, terminal_edges=term)
            n += 1
    # Separate distractor distributions and no padding
    cfg = TaskConfig(depth=3, branching=2, num_queries=2, num_distractors=4, distractor_depth={"range": [1, 9]},
                     distractor_branching=[1, 5], answer_format="dfs")
    for i in range(50):
        check_sample(make_sample(cfg, 0, i), "dfs")
    assert n == 25 * (2 * len(FORMATS) - 1) * len(EDGE_ORDERS) * len(TARGET_POSITIONS) == 1950


def test_edge_count_and_targets():
    cfg = TaskConfig(**dict(MIXED, total_edges=97))
    for i in range(100):
        s = make_sample(cfg, 0, i)
        assert s.num_edges == 97
        assert s.num_targets >= 2
    # total_edges smaller than what the sample needs: the sample keeps its components
    cfg = TaskConfig(depth=5, branching=4, num_queries=2, num_distractors=1, total_edges=10)
    s = make_sample(cfg, 0, 0)
    assert s.num_edges == 60 and s.num_components == 3


def test_queried_and_distractor_components_have_one_target():
    cfg = TaskConfig(depth=3, branching=3, num_queries=2, num_distractors=2, total_edges=50)
    for i in range(50):
        s = make_sample(cfg, 1, i)
        # 4 components with a target (9 edges each), padding of 9-edge components with a target,
        # then a filler without a target: 50 = 5 * 9 + 5
        assert s.num_targets == 5 and s.num_components == 6


def test_determinism():
    cfg = TaskConfig(**MIXED, answer_format="frontier")
    a, b = make_sample(cfg, 3, 17), make_sample(cfg, 3, 17)
    assert same_sample(a, b)
    others = [make_sample(cfg, 3, 18), make_sample(cfg, 4, 17), make_sample(cfg, 3, 17, split="eval"),
              make_sample(cfg, 3, 17, stream=1)]
    assert not any(same_sample(a, o) for o in others)


def stream_items(num_workers, batch_size, n):
    cfg = TaskConfig(**STREAM, pool_size=2048)
    loader = DataLoader(TrainStream(cfg, seed=2, batch_size=batch_size), batch_size=None, num_workers=num_workers,
                        collate_fn=None if batch_size is None else (lambda x: x))
    return list(itertools.islice(iter(loader), n))


def test_stream_independent_of_worker_count():
    ref = stream_items(0, None, 12)
    assert [int(it["index"]) for it in ref] == list(range(12))
    for w in (1, 2, 3):
        got = stream_items(w, None, 12)
        for x, y in zip(ref, got):
            assert int(x["index"]) == int(y["index"]) and torch.equal(x["tokens"], y["tokens"])
            assert torch.equal(x["loss_mask"], y["loss_mask"]) and x["queries"] == y["queries"]
    ref = stream_items(0, 4, 5)
    for w in (2, 3):
        got = stream_items(w, 4, 5)
        for x, y in zip(ref, got):
            assert torch.equal(x["index"], y["index"]) and torch.equal(x["tokens"], y["tokens"])
    assert ref[1]["index"].tolist() == [4, 5, 6, 7]


def test_ranks_partition_the_stream():
    cfg = TaskConfig(**STREAM)
    single = [int(it["index"]) for it in itertools.islice(iter(TrainStream(cfg, seed=0)), 12)]
    ranks = [[int(it["index"]) for it in itertools.islice(iter(TrainStream(cfg, seed=0, rank=r, world_size=3)), 4)]
             for r in range(3)]
    assert sorted(sum(ranks, [])) == single
    # Batches: rank r of R takes batches r, r + R, ... of the same global sequence
    batches = list(itertools.islice(iter(TrainStream(cfg, seed=0, batch_size=4)), 6))
    for r in range(3):
        mine = list(itertools.islice(iter(TrainStream(cfg, seed=0, batch_size=4, rank=r, world_size=3)), 2))
        for k, b in enumerate(mine):
            ref = batches[r + 3 * k]
            assert torch.equal(b["index"], ref["index"]) and torch.equal(b["tokens"], ref["tokens"])


def test_map_style_independent_of_access_order():
    cfg = TaskConfig(**MIXED)
    ds = GeneratedDataset(cfg, 20, seed=9, split="eval", stream=4)
    fwd = [ds[i] for i in range(20)]
    for i in np.random.default_rng(0).permutation(20):
        assert torch.equal(ds[int(i)]["tokens"], fwd[int(i)]["tokens"])
    assert torch.equal(fwd[7]["tokens"], torch.as_tensor(make_sample(cfg, 9, 7, "eval", 4).tokens, dtype=torch.long))


def test_canonical_order_in_frontier_and_dfs():
    for order in EDGE_ORDERS:
        for fmt in ("frontier", "dfs", "dfs_sep"):
            cfg = TaskConfig(depth={"range": [2, 5]}, branching={"range": [2, 5]}, num_queries=3, num_distractors=1,
                             edge_order=order, answer_format=fmt)
            for i in range(30):
                s = make_sample(cfg, 0, i)
                toks = s.tokens.tolist()
                head = toks[:s.queries[0]["prompt_pos"]]  # the edges (dfs_sep answers also hold ">")
                edges = [(head[k], head[k + 2]) for k in range(len(head) - 2) if head[k + 1] == ARROW]
                for q in s.queries:
                    pos = [edges.index((q["source"], f)) for f in q["branch_order"]]
                    assert pos == sorted(pos), "branch order is not the order of the first edges"
                    ans = toks[q["answer_start"]:q["answer_end"]]
                    if fmt == "frontier":
                        b = q["branching"]
                        for level in range(q["depth"]):
                            block = ans[level * (b + 2):(level + 1) * (b + 2)]
                            assert block[0] == OPEN and block[-1] == CLOSE
                            if level == 0:
                                assert block[1:-1] == q["branch_order"]
                            # Every node of the level continues the branch at the same rank
                            prev = [q["source"]] * b if level == 0 else \
                                ans[(level - 1) * (b + 2) + 1:level * (b + 2) - 1]
                            assert all((p, c) in edges for p, c in zip(prev, block[1:-1]))
                        assert ans[-1] == q["target"]
                    else:
                        segments, cur = [], []
                        for t in ans:
                            if t == BACKTRACK:
                                segments.append(cur)
                                cur = []
                            else:
                                cur.append(t)
                        segments.append(cur)
                        if fmt == "dfs_sep":  # node > node > ... within a branch
                            assert all(all(t == ARROW for t in seg[1::2]) for seg in segments)
                            segments = [seg[::2] for seg in segments]
                        assert [seg[0] for seg in segments] == q["branch_order"][:len(segments)]
                        assert segments[-1] == q["path"]
                        assert all(len(seg) == q["depth"] for seg in segments)


def test_loss_mask():
    for fmt in FORMATS:
        cfg = TaskConfig(**MIXED, answer_format=fmt, targets_position="before", terminal_edges=fmt == "dfs_term")
        for i in range(30):
            s = make_sample(cfg, 0, i)
            expected = np.zeros(len(s), bool)
            for q in s.queries:
                expected[q["answer_start"]:q["answer_end"] + 1] = True  # answer + its ; or EOS
                assert not s.loss_mask[q["prompt_pos"]:q["answer_start"]].any()
            assert np.array_equal(s.loss_mask, expected)
            assert not s.loss_mask[:s.queries[0]["prompt_pos"]].any()  # never the edges or the target list
            assert (s.role[s.loss_mask] != formats.ROLE_OTHER).all()
            assert (s.role[~s.loss_mask] == formats.ROLE_OTHER).all()
            finals = np.nonzero(s.role == formats.ROLE_FINAL)[0]
            assert len(finals) == len(s.queries)
            assert np.array_equal(s.pred_pos[finals], finals - 1)
            assert (s.pred_pos[s.role != formats.ROLE_FINAL] == -1).all()
            final_of = "source" if fmt == "copy" else "target"
            assert [int(s.tokens[f]) for f in finals] == [q[final_of] for q in s.queries]


def test_query_order_independent_of_graph_order():
    cfg = TaskConfig(depth=2, branching=2, num_queries=2, num_distractors=2)
    in_edge_order = 0
    n = 400
    for i in range(n):
        s = make_sample(cfg, 0, i)
        p = parse(s.tokens)
        first = [min(k for k, (u, _) in enumerate(p.edges) if u == q["source"]) for q in s.queries]
        in_edge_order += first[0] < first[1]
    assert 0.4 < in_edge_order / n < 0.6, in_edge_order / n


def test_pool_size_checks():
    try:
        TaskConfig(depth=32, branching=8, num_queries=4, num_distractors=4)
    except ValueError as e:
        assert "pool" in str(e)
    else:
        raise AssertionError("expected the pool check to fail")
    small = TaskConfig(**STREAM, pool_size=1000)
    try:
        TrainStream(small)
    except ValueError as e:
        assert "full pool" in str(e)
    else:
        raise AssertionError("training must refuse a small pool")
    next(iter(TrainStream(small, allow_small_pool=True)))
    s = make_sample(small, 0, 0)
    assert all(t < VOCAB.node(1000) for t in s.tokens if VOCAB.is_node(t))


def test_storage_round_trip_and_collate():
    cfg = TaskConfig(**MIXED, answer_format="dfs", edge_order="reverse")
    with tempfile.TemporaryDirectory() as d:
        write_set(d, cfg, 30, seed=1, stream=7, split="eval", readable=3)
        st = StoredSet(d)
        assert len(st) == 30 and st.config.to_dict() == cfg.to_dict()
        for i in range(30):
            rec = st.get(i)
            assert same_sample(rec, make_sample(cfg, 1, i, "eval", 7))
            check_sample(rec, "dfs", "reverse", num_edges=rec["num_edges"])
        with open(os.path.join(d, "samples.jsonl")) as f:
            assert len(f.readlines()) == 3
        ds = StoredDataset(d)
        batch = collate([ds[i] for i in range(5)])
        L = int(batch["length"].max())
        assert batch["tokens"].shape == (5, L)
        for i in range(5):
            n = int(batch["length"][i])
            assert torch.equal(batch["tokens"][i, :n], ds[i]["tokens"])
            assert (batch["tokens"][i, n:] == 0).all() and not batch["loss_mask"][i, n:].any()
            assert (batch["pred_pos"][i, n:] == -1).all()


def test_suite_expansion():
    s = {"seed": 3, "base": {"num_distractors": 1, "answer_format": "path"},
         "grid": {"depths": [2, 4], "branchings": [1, 3], "num_samples": 10},
         "mixed": [{"name": "m", "num_samples": 5, "overrides": {"depth": {"range": [1, 4]}, "num_queries": 3}}]}
    specs = suite.expand(s)
    assert [x.name for x in specs] == ["grid/d2_b1", "grid/d2_b3", "grid/d4_b1", "grid/d4_b3", "mixed/m"]
    grid = [x for x in specs if x.name.startswith("grid")]
    assert {x.config.total_edges.max for x in grid} == {24}  # 2 components of the largest cell (4 * 3 each)
    assert len({x.stream for x in specs}) == len(specs)
    for x in grid:
        for i in range(5):
            sm = make_sample(x.config, x.seed, i, "eval", x.stream)
            assert sm.num_edges == 24 and len(sm.queries) == 1
            check_sample(sm, "path")


def test_suite_configs_section():
    """cfg/<name>: held-out samples of a training config file (path relative to the suite), in the
    eval split, never the training stream's."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "lookup.json"), "w") as f:
            json.dump({"name": "lookup", "depth": 1, "branching": 1, "num_queries": 2, "targets_mode": "fixed",
                        "num_targets": 5, "total_edges": {"range": [10, 20]}}, f)
        with open(os.path.join(d, "suite.json"), "w") as f:
            json.dump({"seed": 1, "base": {"num_queries": 3},
                        "configs": [{"name": "lookup", "config": "lookup.json", "num_samples": 7},
                                    {"name": "lookup_e30", "config": "lookup.json", "num_samples": 3,
                                     "overrides": {"total_edges": 30}}]}, f)
        specs = suite.expand(suite.load(os.path.join(d, "suite.json")))
    assert [x.name for x in specs] == ["cfg/lookup", "cfg/lookup_e30"]
    a, b = specs
    assert a.config.num_queries.max == 2 and a.num_samples == 7     # the file's fields; base does not apply
    assert b.config.total_edges.min == b.config.total_edges.max == 30 and a.stream != b.stream
    for i in range(5):
        ev = make_sample(a.config, a.seed, i, "eval", a.stream)
        check_sample(ev, "direct")
        tr = make_sample(a.config, a.seed, i, "train", 0)
        assert not np.array_equal(ev.tokens, tr.tokens)


def test_eval_suite_held_out_configs():
    """The suite's cfg/ sets are the training configs they name, under their set name."""
    specs = {x.name: x for x in suite.expand(suite.load(SUITE)) if x.name.startswith("cfg/")}
    depths = range(1, 9)
    assert set(specs) == {"cfg/lookup_q16", "cfg/lookup_long", "cfg/train"} | {f"cfg/train_d{d}" for d in depths}
    cases = [("cfg/lookup_q16", "diag_lookup_q16.json", 1000, {}), ("cfg/lookup_long", "diag_lookup_long.json", 1000, {}),
             ("cfg/train", "train.json", 2000, {})] + [(f"cfg/train_d{d}", "train.json", 1000, {"depth": d}) for d in depths]
    for name, file, num, over in cases:
        cfg = TaskConfig.from_dict(dict(json.load(open(os.path.join(os.path.dirname(SUITE), file))), **over))
        assert specs[name].config.to_dict() == cfg.replace(name=name).to_dict() and specs[name].num_samples == num
    long = specs["cfg/lookup_long"].config
    assert (long.num_queries.max, long.num_targets.min, long.total_edges.min, long.total_edges.max) == (4, 5, 192, 512)


def test_write_with_another_answer_format():
    """write --answer_format: the same graphs with answers in that format, by default in
    looped_lm/data/<suite>_<format>."""
    from looped_lm.dataset_generation import cli
    with tempfile.TemporaryDirectory() as d:
        old = cli.DATA_DIR
        cli.DATA_DIR = d
        try:
            cli.main(["write", "--suite", SUITE, "--only", "cfg/train_d2", "grid/d4_b2", "--num", "5"])
            cli.main(["write", "--suite", SUITE, "--only", "cfg/train_d2", "grid/d4_b2", "--num", "5",
                      "--answer_format", "frontier", "--check"])
        finally:
            cli.DATA_DIR = old
        for name in ("cfg/train_d2", "grid/d4_b2"):
            a, b = StoredSet(os.path.join(d, "eval_suite", name)), StoredSet(os.path.join(d, "eval_suite_frontier", name))
            assert a.config.answer_format == "direct" and b.config.answer_format == "frontier"
            assert b.config.to_dict() == a.config.replace(answer_format="frontier").to_dict()
            for i in range(5):
                ra, rb = a.get(i), b.get(i)
                assert [q["path"] for q in ra["queries"]] == [q["path"] for q in rb["queries"]]
                assert ra["num_edges"] == rb["num_edges"] and len(rb["tokens"]) > len(ra["tokens"])
                n = ra["queries"][0]["prompt_pos"]  # identical up to the first query
                assert np.array_equal(ra["tokens"][:n], rb["tokens"][:n])


def test_audit_at_chance_and_detects_a_planted_shortcut():
    cfg = TaskConfig(depth=3, branching=3, num_queries=1, num_distractors=5, total_edges=54)
    r = audit_mod.audit(cfg, 600)
    for name in audit_mod.HEURISTICS:
        assert r[name]["flag"] == "", (name, r[name])
    # With terminal edges (the heuristics walk the graph without them), in both target positions
    for pos in ("after", "before"):
        r = audit_mod.audit(cfg.replace(total_edges=72, terminal_edges=True, targets_position=pos), 600)
        for name in audit_mod.HEURISTICS:
            assert r[name]["flag"] == "", (pos, name, r[name])
    # Plant a shortcut: the answer moved to the front of the target list
    orig = audit_mod.make_sample

    def leaky(*a, **k):
        s = orig(*a, **k)
        toks = s.tokens.tolist()
        p = parse(toks)
        t = s.queries[0]["target"]
        lst = [t] + [x for x in p.targets if x != t]
        toks[p.targets_pos + 1:p.targets_pos + 1 + len(lst)] = lst
        s.tokens = np.asarray(toks, dtype=np.int32)
        return s

    audit_mod.make_sample = leaky
    try:
        r = audit_mod.audit(cfg, 300)
    finally:
        audit_mod.make_sample = orig
    assert r["first_listed"]["flag"] == "ABOVE CHANCE" and r["first_listed"]["accuracy"] == 1.0


def edges_per_row(tokens: torch.Tensor):
    return (tokens == ARROW).sum(1).tolist()


def test_batch_shares_edge_count_for_any_worker_count():
    cfg = TaskConfig(**STREAM)
    ref = stream_items(0, 8, 6)
    for j, b in enumerate(ref):
        assert edges_per_row(b["tokens"]) == [batch_edges(cfg, 2, j)] * 8
    assert len({edges_per_row(b["tokens"])[0] for b in ref}) > 1  # different batches, different counts
    for w in (1, 2, 3):
        for x, y in zip(ref, stream_items(w, 8, 6)):
            assert torch.equal(x["index"], y["index"]) and torch.equal(x["tokens"], y["tokens"])
            assert torch.equal(x["loss_mask"], y["loss_mask"]) and x["queries"] == y["queries"]
    # Without batch_size, every sample is a batch of one
    for j, it in enumerate(stream_items(0, None, 5)):
        assert edges_per_row(it["tokens"][None]) == [batch_edges(cfg, 2, j)]
    # Every other draw is the sample's own: the same components as the map-style sample, only padded
    # to another edge count
    s, t = make_batch(cfg, 2, 3, 8)[5], make_sample(cfg, 2, 3 * 8 + 5)
    assert [(q["depth"], q["branching"]) for q in s.queries] == [(q["depth"], q["branching"]) for q in t.queries]
    for x in make_batch(cfg, 2, 3, 8):
        check_sample(x, cfg.answer_format, cfg.edge_order, cfg.targets_position, num_edges=x.num_edges)


def test_batch_edge_count_uncorrelated_with_depth_and_branching():
    # Per sample: its edge count against what it drew. Under independence each correlation has sd
    # about 1/sqrt(#samples) (the sample's draws are independent across samples, even within a batch)
    cfg = TaskConfig(**STREAM)
    n, bs = 3000, 4
    edges, cols = [], {"depth": [], "branching": [], "query edges (sum d*b)": [], "queries": [], "tokens": []}
    for j in range(n):
        for x in make_batch(cfg, 11, j, bs):
            edges.append(x.num_edges)
            cols["depth"].append(np.mean([q["depth"] for q in x.queries]))
            cols["branching"].append(np.mean([q["branching"] for q in x.queries]))
            cols["query edges (sum d*b)"].append(sum(q["depth"] * q["branching"] for q in x.queries))
            cols["queries"].append(len(x.queries))
            cols["tokens"].append(len(x))
    assert set(edges) == set(cfg.total_edges.support)  # the whole range, drawn per batch
    bound = 4 / np.sqrt(len(edges))
    for k, v in cols.items():
        r = np.corrcoef(edges, v)[0, 1]
        if k == "tokens":
            assert r > 0.5, r  # the test can see a dependence: length follows the edge count
        else:
            assert abs(r) < bound, (k, r, bound)


def test_batch_edges_config_check():
    TrainStream(TaskConfig(**STREAM))  # minimum 96 = 3 queries x 24 + 1 distractor x 24: fits exactly
    for bad, msg in ((dict(STREAM, total_edges={"range": [95, 150]}), "starts at 95, but a sample can need 96"),
                     (dict(STREAM, num_distractors=2), "starts at 96, but a sample can need 120"),
                     (dict(STREAM, total_edges=None), "needs total_edges")):
        try:
            TrainStream(TaskConfig(**bad))
        except ValueError as e:
            assert msg in str(e), str(e)
        else:
            raise AssertionError(f"expected the check to refuse {bad}")
    train = TaskConfig.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "looped_lm",
                                         "dataset_generation", "configs", "train.json"))
    TrainStream(train)


def test_exclusion_heuristics_on_a_hand_built_sample():
    # Query s (s > a1 > a2, target a2); distractors u > c1 > c2 and x > y > z (targets c2, z): T = 3
    rng = np.random.default_rng(0)
    cases = [
        # s's edge at 0; incoming edges of a2, c2, z at 1, 3, 5: the nearest is a2, the answer.
        # Target list after the edges, a2 last: the most recent is a2 too. Both exclude the answer.
        ("s > a1 a1 > a2 u > c1 c1 > c2 x > y y > z", "T: c2 z a2", N["a2"], N["a2"], 0.0),
        # s's edge at 1; incoming edges of c2, a2, z at 0, 4, 5: the nearest is c2. Last listed: c2.
        ("c1 > c2 s > a1 u > c1 x > y a1 > a2 y > z", "T: a2 z c2", N["c2"], N["c2"], 0.5),
    ]
    for edges, targets, nearest, recent, expected in cases:
        toks = seq(f"<bos> {edges} {targets} Q: s ? a2 <eos>")
        g = audit_mod.heuristic_guesses(toks, [2], rng)
        assert g["proximity"] == [nearest] and g["recent"] == [recent]
        for name, base in audit_mod.EXCLUSION.items():
            assert audit_mod.exclusion_hits(g[base], [N["a2"]], 3) == [expected], name
    # Chance and ceiling: an exclusion heuristic whose excluded target is the answer 1/T of the time
    # scores 1/T exactly; one that never excludes the answer scores the ceiling 1/(T-1)
    T = 4
    hits = audit_mod.exclusion_hits([0, 1, 2, 3], [0, 0, 0, 0], T)
    assert np.isclose(np.mean(hits), 1 / T) and max(hits) == 1 / (T - 1)


def test_old_mode_reproduces_previous_samples():
    import per_component_reference as ref
    with open(ref.PATH) as f:
        expected = json.load(f)
    assert json.loads(json.dumps(ref.compute())) == expected


def test_fixed_mode_targets_trimming_and_queries():
    tight = TaskConfig(**dict(TIGHT, total_edges=126))
    loose = TaskConfig(**dict(TIGHT, total_edges=400))  # never trims: at most 10 x 36 = 360
    num_trimmed, n = 0, 0
    formats = [f for f in FORMATS if f != "dfs_term"]  # terminal edges: test_terminal_edges_budget
    for c, (fmt, order, pos) in enumerate(itertools.product(formats, EDGE_ORDERS, TARGET_POSITIONS)):
        t_cfg, l_cfg = (c.replace(answer_format=fmt, edge_order=order, targets_position=pos) for c in (tight, loose))
        for i in range(12 * c, 12 * c + 12):
            n += 1
            s, u = make_sample(t_cfg, 4, i), make_sample(l_cfg, 4, i)
            for x, cfg in ((s, t_cfg), (u, l_cfg)):
                check_sample(x, fmt, order, pos, num_edges=cfg.total_edges.max, num_targets=x.num_targets)
            # The same draws: T, queried shapes, drawn distractor shapes (the loose sample is untrimmed)
            assert s.num_targets == u.num_targets and 6 <= s.num_targets <= 10
            assert [(q["depth"], q["branching"]) for q in s.queries] == [(q["depth"], q["branching"]) for q in u.queries]
            assert not u.trimmed and all(x["drawn_branching"] == x["branching"] for x in u.distractors)
            assert [(x["depth"], x["drawn_branching"]) for x in s.distractors] == \
                   [(x["depth"], x["branching"]) for x in u.distractors]
            assert len(s.distractors) == s.num_targets - len(s.queries)
            # Trimming: only as much as needed; never below one branch
            need = sum(q["depth"] * q["branching"] for q in s.queries) + sum(x["depth"] * x["branching"]
                                                                            for x in s.distractors)
            assert need <= 126 and all(x["branching"] >= 1 for x in s.distractors)
            if s.trimmed:  # trimming stops at the first fit: the last branch removed would not fit back
                num_trimmed += 1
                assert any(need + x["depth"] > 126 for x in s.distractors if x["branching"] < x["drawn_branching"])
    assert 0.2 * n < num_trimmed < n, (num_trimmed, n)


def test_fixed_mode_validation():
    for bad, msg in ((dict(FIXED, num_targets=3), "num_targets must be >= num_queries + 1"),
                     (dict(FIXED, num_distractors=2), "num_distractors is not used"),
                     (dict(FIXED, num_targets=None), "needs num_targets"),
                     (dict(MIXED, num_targets=5), "need targets_mode 'fixed'")):
        try:
            TaskConfig(**bad)
        except ValueError as e:
            assert msg in str(e), str(e)
        else:
            raise AssertionError(f"expected {msg}")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        TaskConfig(**dict(FIXED, branching=8, num_targets={"range": [4, 9]}))
        assert any("backward search" in str(x.message) for x in w)


def test_check_batch_edges_fixed_worst_case():
    TrainStream(TaskConfig(**FIXED))  # 3 x 24 + 4 x 6 = 96: fits exactly
    try:
        TrainStream(TaskConfig(**dict(FIXED, total_edges={"range": [95, 150]})))
    except ValueError as e:
        assert "a sample can need 96 edges (3 queries x 24 edges at maximum depth and branching + 4 distractors " \
               "as single chains of depth 6)" in str(e), str(e)
    else:
        raise AssertionError("expected the check to refuse")
    train = TaskConfig.load(os.path.join(os.path.dirname(SUITE), "train.json"))
    assert train.fixed and train.max_required_edges() == 4 * 32 + 8 * 8 == train.total_edges.min


def test_fixed_mode_edge_count_independent_of_queries():
    # Per sample, its batch's edge count against its queried shapes; and the queried shapes do not
    # depend on the edge count at all (same draws whatever E is)
    cfg = TaskConfig(**TIGHT)
    n, bs = 3000, 4
    edges, cols, trimmed = [], {"depth": [], "branching": [], "d*b": []}, []
    for j in range(n):
        for x in make_batch(cfg, 12, j, bs):
            edges.append(x.num_edges)
            cols["depth"].append(np.mean([q["depth"] for q in x.queries]))
            cols["branching"].append(np.mean([q["branching"] for q in x.queries]))
            cols["d*b"].append(sum(q["depth"] * q["branching"] for q in x.queries))
            trimmed.append(x.trimmed)
    assert 0.05 < np.mean(trimmed) < 0.95  # trimming happens, and nothing is resampled because of it
    bound = 4 / np.sqrt(len(edges))
    for k, v in cols.items():
        r = np.corrcoef(edges, v)[0, 1]
        assert abs(r) < bound, (k, r, bound)
    for i in range(50):
        shapes = {E: [(q["depth"], q["branching"]) for q in make_sample(cfg, 12, i, total_edges=E).queries]
                  for E in (126, 160, 200)}
        assert shapes[126] == shapes[160] == shapes[200]


def test_fixed_mode_metadata_checked_and_stored():
    cfg = TaskConfig(**dict(TIGHT, total_edges=126))
    s = next(make_sample(cfg, 1, i) for i in range(100) if make_sample(cfg, 1, i).trimmed)
    check_sample(s, cfg.answer_format, num_targets=s.num_targets)
    for field, value in (("branches_removed", s.branches_removed + 1), ("trimmed", False),
                         ("distractors", [dict(x, branching=x["drawn_branching"]) for x in s.distractors]),
                         ("distractors", [dict(x, depth=x["depth"] + 1) for x in s.distractors])):  # shapes only
        bad = dict(vars(s), **{field: value})
        try:
            check_sample(bad, cfg.answer_format)
        except CheckError:
            pass
        else:
            raise AssertionError(f"tampered {field} accepted")
    with tempfile.TemporaryDirectory() as d:
        write_set(d, cfg, 40, seed=1, stream=0, split="debug")
        st = StoredSet(d)
        for i in range(40):
            rec, g = st.get(i), make_sample(cfg, 1, i, "debug")
            assert rec["trimmed"] == g.trimmed and rec["branches_removed"] == g.branches_removed
            assert rec["distractors"] == g.distractors
            check_sample(rec, cfg.answer_format, num_targets=rec["num_targets"])
        b = collate([StoredDataset(d)[i] for i in range(4)])
        assert b["trimmed"].tolist() == [make_sample(cfg, 1, i, "debug").trimmed for i in range(4)]


def test_branching_root_heuristic():
    # Roots: s (2 branches, the answer a2), u and x (chains): branching_root always picks a2
    toks = seq("<bos> s > a1 a1 > a2 s > b1 b1 > b2 u > c1 c1 > c2 x > y y > z T: c2 z a2 Q: s ? a2 <eos>")
    for k in range(5):
        assert audit_mod.heuristic_guesses(toks, [2], np.random.default_rng(k))["branching_root"] == [N["a2"]]


def test_suite_fixed_grid_companions_diag():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        specs = {s.name: s for s in suite.expand(suite.load(SUITE))}
    assert any("companion/d32_b8 skipped" in str(x.message) for x in w)  # 2,056 names > the pool
    grid = {k: v for k, v in specs.items() if k.startswith("grid/")}
    assert len(grid) == 32 and all(v.config.num_targets.spec == 8 and v.config.total_edges.spec == 512
                                   and v.config.num_queries.max == 1 for v in grid.values())
    trimming = sorted(k[5:] for k, v in grid.items() if v.config.max_untrimmed_edges() > 512)
    assert trimming == sorted(["d12_b8", "d16_b8", "d24_b4", "d24_b8", "d32_b4", "d32_b8"])
    comps = sorted(k for k in specs if k.startswith("companion/"))
    assert comps == sorted(f"companion/{c}_{v}" for c in trimming if c != "d32_b8" for v in "AB")
    diag = sorted(k for k in specs if k.startswith("diag/"))
    assert len(diag) == 11 and "diag/b8_t6" not in diag
    assert {specs[k].config.total_edges.spec for k in diag} == {512}  # as the grid
    auto = suite.expand(dict(suite.load(SUITE), diag=dict(suite.load(SUITE)["diag"], total_edges=None)))
    assert {x.config.total_edges.spec for x in auto if x.name.startswith("diag/")} == {8 * 8 + 11 * 8}  # smallest fit
    # Paired companions: same T, edge count and queried component (names and, in random order,
    # edge positions); A untrimmed, B trimmed as the 512-edge grid cell
    A, B = specs["companion/d16_b8_A"], specs["companion/d16_b8_B"]
    assert A.stream == B.stream and A.config.total_edges.spec == B.config.total_edges.spec == 1024
    for i in range(10):
        a, b = (make_sample(x.config, x.seed, i, "eval", x.stream) for x in (A, B))
        check_sample(b, b_fmt := B.config.answer_format, num_edges=1024, num_targets=8)
        check_sample(a, b_fmt, num_edges=1024, num_targets=8)
        assert not a.trimmed and b.trimmed and a.num_edges == b.num_edges and a.num_targets == b.num_targets
        assert a.queries == b.queries  # source, target, path, branch order and token positions
        assert sum(x["depth"] * x["branching"] for x in b.distractors) + 128 <= 512
        pa, pb = parse(a.tokens), parse(b.tokens)
        q_edges = [k for k, (u, v) in enumerate(pa.edges) if u in [a.queries[0]["source"]] + a.queries[0]["path"]
                   or v in a.queries[0]["path"]]
        assert all(pa.edges[k] == pb.edges[k] for k in q_edges)
    # depth_match at chance in grid cells, trimmed or not
    for cell in ("grid/d4_b2", "grid/d16_b8"):
        r = audit_mod.audit(specs[cell].config, 400)
        assert r["depth_match"]["flag"] == "" and abs(r["depth_match"]["chance"] - 1 / 8) < 1e-12, (cell, r["depth_match"])



def test_copy_format():
    """Pipeline check format: the answer is the queried name (the token right after "Q:"), predicted
    from "?"; the checker accepts it and rejects it as any other format."""
    cfg = TaskConfig(**FIXED, answer_format="copy")
    for i in range(40):
        s = make_sample(cfg, 0, i)
        check_sample(s, "copy", num_targets=s.num_targets)
        answers = np.nonzero(s.role == formats.ROLE_FINAL)[0]
        assert len(answers) == len(s.queries)
        for a, q in zip(answers, s.queries):
            assert s.tokens[a] == q["source"] == s.tokens[a - 2] and s.pred_pos[a] == a - 1
        try:
            check_sample(s, "direct", num_targets=s.num_targets)
        except CheckError:
            pass
        else:
            raise AssertionError("a copy answer must fail as 'direct'")
    # The same sample in direct format differs only in the answers
    d = make_sample(cfg.replace(answer_format="direct"), 0, 3)
    c = make_sample(cfg, 0, 3)
    differ = np.nonzero(d.tokens != c.tokens)[0]
    assert len(differ) and all(c.role[k] == formats.ROLE_FINAL for k in differ)


def test_pair_syntax():
    """Pair syntax ("x t ;", "Q: x"): valid in every format but dfs_sep and dfs_term and every order; the same graph,
    targets and queries as arrow syntax; the answer predicted from the queried name, whose edge destination has
    it as predecessor; arrow samples unchanged; misuse rejected."""
    for fmt, order in itertools.product([f for f in FORMATS if f not in ("dfs_sep", "dfs_term")], EDGE_ORDERS):
        for base in (FIXED, MIXED):
            arrow_cfg = TaskConfig(**base, answer_format=fmt, edge_order=order)
            pair_cfg = arrow_cfg.replace(syntax="pair")
            for i in range(6):
                a, p = make_sample(arrow_cfg, 1, i), make_sample(pair_cfg, 1, i)
                check_sample(p, fmt, order, "after", num_edges=p.num_edges, syntax="pair")
                try:
                    check_sample(p, fmt, syntax="arrow")
                except CheckError:
                    pass
                else:
                    raise AssertionError("a pair sample must fail as arrow")
                pa, pp = parse(a.tokens), parse(p.tokens)
                assert pa.syntax == "arrow" and pp.syntax == "pair"
                assert pa.edges == pp.edges and pa.targets == pp.targets
                assert [q["answer"] for q in pa.queries] == [q["answer"] for q in pp.queries]
                assert len(p.tokens) == len(a.tokens) - len(p.queries) and ARROW not in p.tokens and ASK not in p.tokens
                for (u, v), k, dpos in zip(pp.edges, pp.edge_token_pos, pp.edge_dest_pos):
                    assert dpos == k + 1 and p.tokens[k + 2] == SEP
                for q in p.queries:
                    assert p.tokens[q["prompt_pos"]] == QUERY and q["answer_start"] == q["prompt_pos"] + 2
                    if fmt == "direct":  # the predicting position holds the source
                        assert p.pred_pos[q["answer_start"]] == q["prompt_pos"] + 1
                        assert p.tokens[p.pred_pos[q["answer_start"]]] == q["source"]
    # The default is arrow, and an explicit "arrow" gives the same samples
    cfg = TaskConfig(**FIXED)
    assert cfg.syntax == "arrow" and TaskConfig.from_dict({k: v for k, v in cfg.to_dict().items() if k != "syntax"}).syntax == "arrow"
    assert all(np.array_equal(make_sample(cfg, 0, i).tokens, make_sample(cfg.replace(syntax="arrow"), 0, i).tokens)
               for i in range(5))
    # Misuse: pair with the target list before the edges, unknown syntax, mixed edges
    for bad in (dict(syntax="pair", targets_position="before"), dict(syntax="slash"),
                dict(syntax="pair", answer_format="dfs_sep")):
        try:
            TaskConfig(**FIXED, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} must be rejected")
    p = make_sample(TaskConfig(**FIXED, syntax="pair"), 0, 0)
    k = parse(p.tokens).edge_token_pos[1]
    mixed = p.tokens.copy()
    mixed[k + 1], mixed[k + 2] = ARROW, p.tokens[k + 1]  # second edge rewritten as "u > v"
    try:
        parse(mixed)
    except CheckError as e:
        assert "syntax" in str(e)
    else:
        raise AssertionError("mixed syntaxes must be rejected")

def test_terminal_edges_off_by_default_and_vocabularies():
    """terminal_edges is off by default and then absent from the saved config; VOCAB and its
    fingerprint are unchanged; TERM_VOCAB appends ⊥ and ★, which are not node names; a set records
    VOCAB without terminal edges and TERM_VOCAB with them, and reads back either way; dfs_term
    needs terminal edges."""
    cfg = TaskConfig(**FIXED)
    assert not cfg.terminal_edges and "terminal_edges" not in cfg.to_dict()
    assert cfg.replace(terminal_edges=True).to_dict()["terminal_edges"] is True
    assert TaskConfig.from_dict(cfg.replace(terminal_edges=True).to_dict()).terminal_edges
    assert VOCAB.size == 2059 and VOCAB.fingerprint() == "b3cf5d159aec9718"  # the fingerprint of every existing set
    assert TERM_VOCAB.size == 2061 and TERM_VOCAB.tokens[:VOCAB.size] == VOCAB.tokens
    assert TERM_VOCAB.decode([DEAD_END, TARGET_END]) == ["⊥", "★"] and (DEAD_END, TARGET_END) == (2059, 2060)
    assert not any(v.is_node(t) for v in (VOCAB, TERM_VOCAB) for t in (DEAD_END, TARGET_END))
    assert TERM_VOCAB.is_node(DEAD_END - 1) and TERM_VOCAB.is_terminal(DEAD_END) and not VOCAB.is_terminal(DEAD_END)
    for bad in (dict(answer_format="dfs_term"), dict(terminal_edges="yes")):
        try:
            TaskConfig(**FIXED, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    with tempfile.TemporaryDirectory() as d:
        for v in (VOCAB, TERM_VOCAB):
            v.save(os.path.join(d, "v.json"))
            assert Vocab.load(os.path.join(d, "v.json")).tokens == v.tokens
            assert ("terminals" in json.load(open(os.path.join(d, "v.json")))) == v.terminals
        term = cfg.replace(terminal_edges=True, answer_format="dfs_term")
        for c, name, vocab in ((cfg, "plain", VOCAB), (term, "term", TERM_VOCAB)):
            meta = write_set(os.path.join(d, name), c, 20, seed=1, stream=3, readable=2)
            assert (meta["vocab_fingerprint"], meta["vocab_size"]) == (vocab.fingerprint(), vocab.size)
            st = StoredSet(os.path.join(d, name))
            assert st.vocab is vocab and st.config.to_dict() == c.to_dict()
            for i in range(20):
                rec = st.get(i)
                assert same_sample(rec, make_sample(c, 1, i, "eval", 3))  # roles and pred_pos rebuilt, dfs_term too
                check_sample(rec, c.answer_format, num_edges=rec["num_edges"], terminal_edges=c.terminal_edges)
        try:
            StoredSet(os.path.join(d, "term"), vocab=VOCAB)
        except ValueError as e:
            assert "different vocabulary" in str(e)
        else:
            raise AssertionError("a terminal-edge set must not read as VOCAB")


def _answer(s, q):
    return [int(t) for t in s.tokens[q["answer_start"]:q["answer_end"]]]


def test_terminal_edges_structure_and_budget():
    """With terminal edges, every branch end of every component has one, ★ exactly at the targets
    (the checker), the sample has exactly its edge count (each branch costing depth + 1), trimming
    removes no more than needed, and dfs_term answers are dfs_sep with each branch closed by "> ⊥"
    (then <bt>) or "> ★" (then the end token), within max_answer_length."""
    tight = dict(TIGHT, total_edges=160)  # worst case with terminal edges: 2 x 42 + 9 chains x 7 = 147
    for base, order in itertools.product((FIXED, MIXED, tight), EDGE_ORDERS):
        cfg = TaskConfig(**base, edge_order=order, terminal_edges=True, answer_format="dfs_term")
        for i in range(40):
            s = make_sample(cfg, 2, i)
            check_sample(s, "dfs_term", order, num_edges=s.num_edges, terminal_edges=True,
                         num_targets=s.num_targets if cfg.fixed else None)
            p = parse(s.tokens)
            assert sum(v == TARGET_END for _, v in p.edges) == s.num_targets
            if base is tight:
                assert s.num_edges == 160
                need = sum((q["depth"] + 1) * q["branching"] for q in s.queries) + \
                    sum((x["depth"] + 1) * x["branching"] for x in s.distractors)
                assert need <= 160
                if s.trimmed:
                    assert any(need + x["depth"] + 1 > 160 for x in s.distractors if x["branching"] < x["drawn_branching"])
            for q in s.queries:
                ans = _answer(s, q)
                end = int(s.tokens[q["answer_end"]])
                assert ans[-2:] == [ARROW, TARGET_END] and ans[-3] == q["target"] and end in (SEP, EOS)
                assert ans.count(TARGET_END) == 1 and ans.count(DEAD_END) == ans.count(BACKTRACK) == q["branch_order"].index(
                    q["path"][0])
                for k, t in enumerate(ans[:-1]):
                    if t == DEAD_END:
                        assert ans[k + 1] == BACKTRACK
                    if VOCAB.is_node(t):
                        assert ans[k + 1] == ARROW
                assert len(ans) <= formats.max_answer_length("dfs_term", q["depth"], q["branching"])
                if q["path"][0] == q["branch_order"][-1]:  # the target's branch is the last: the worst case
                    assert len(ans) == formats.max_answer_length("dfs_term", q["depth"], q["branching"])
    # train_term.json: train.json with terminal edges and the worst case 4 x 36 + 8 chains x 9 = 216
    train = TaskConfig.load(os.path.join(CONFIGS, "train.json"))
    term = TaskConfig.load(os.path.join(CONFIGS, "train_term.json"))
    assert {k: v for k, v in term.to_dict().items() if k not in ("name", "total_edges", "terminal_edges")} == \
        {k: v for k, v in train.to_dict().items() if k not in ("name", "total_edges")}
    assert term.terminal_edges and term.total_edges.spec == {"range": [216, 512]} and term.max_required_edges() == 216
    try:
        TrainStream(train.replace(terminal_edges=True))
    except ValueError as e:
        assert "starts at 192, but a sample can need 216" in str(e) and "terminal edges included" in str(e), str(e)
    else:
        raise AssertionError("train.json's edge range must not fit terminal edges")
    stream = TrainStream(term.replace(answer_format="dfs_term"), seed=0, batch_size=8)
    for b in range(6):
        batch = make_batch(stream.config, 0, b, 8)
        n = batch_edges(stream.config, 0, b)
        for s in batch:
            assert s.num_edges == n
            check_sample(s, "dfs_term", num_edges=n, num_targets=s.num_targets, terminal_edges=True)


def test_terminal_edge_suite():
    """configs/eval_suite_term.json: eval_suite.json with terminal edges in every set; its cfg/
    sets are train_term.json (with the depth of train_d<d>); every grid cell has 512 edges and 8
    targets, and 9 cells trim (8 x (d + 1) x b > 512)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        specs = {x.name: x for x in suite.expand(suite.load(os.path.join(CONFIGS, "eval_suite_term.json")))}
        plain = {x.name: x for x in suite.expand(suite.load(SUITE))}
    assert all(s.config.terminal_edges for s in specs.values())
    term = TaskConfig.load(os.path.join(CONFIGS, "train_term.json"))
    assert {n for n in specs if n.startswith("cfg/")} == {"cfg/train"} | {f"cfg/train_d{d}" for d in range(1, 9)}
    for d in range(1, 9):
        assert specs[f"cfg/train_d{d}"].config.to_dict() == term.replace(depth=d, name=f"cfg/train_d{d}").to_dict()
    grid = {n: s for n, s in specs.items() if n.startswith("grid/")}
    assert set(grid) == {n for n in plain if n.startswith("grid/")} and len(grid) == 32
    trims = set()
    for n, s in grid.items():
        c = s.config
        assert c.total_edges.spec == 512 and c.num_targets.spec == 8 and s.stream == plain[n].stream
        assert {k: v for k, v in c.to_dict().items() if k != "terminal_edges"} == plain[n].config.to_dict()
        if 8 * (c.depth.max + 1) * c.branching.max > 512:
            trims.add(n)
    assert trims == {f"grid/d{d}_b{b}" for d, b in ((8, 8), (12, 8), (16, 4), (16, 8), (24, 4), (24, 8), (32, 2),
                                                     (32, 4), (32, 8))}
    for n in sorted(trims)[:3] + ["grid/d1_b1", "grid/d4_b2"]:
        s = make_sample(grid[n].config, 1, 0, "eval", grid[n].stream)
        assert s.num_edges == 512 and s.trimmed == (n in trims)
        check_sample(s, "direct", num_edges=512, num_targets=8, terminal_edges=True)


def test_terminal_edges_remainder_of_one():
    """No component has fewer than 2 edges with terminal edges: padding never leaves exactly 1
    edge, the filler has (depth + 1) x branching edges, and a remainder of 1 left by the required
    components is the isolated filler "x > ⊥"."""
    from looped_lm.dataset_generation.generate import _filler_shape, _fits
    cfg = TaskConfig(targets_mode="fixed", depth=1, branching=1, num_queries=1, num_targets=2, total_edges=5,
                     terminal_edges=True)  # 2 + 2 edges required: 1 left
    for i in range(5):
        s = make_sample(cfg, 0, i)
        check_sample(s, "direct", num_edges=5, num_targets=2, terminal_edges=True)
        p = parse(s.tokens)
        regular = {x for u, v in p.edges if VOCAB.is_node(v) for x in (u, v)}
        isolated = [(u, v) for u, v in p.edges if not VOCAB.is_node(v) and u not in regular]
        assert len(isolated) == 1 and isolated[0][1] == DEAD_END
    assert not _fits(4, 5, 1) and _fits(4, 5, 0) and _fits(5, 5, 1) and _fits(3, 5, 1) and not _fits(6, 5, 1)
    rng = np.random.default_rng(0)
    big = TaskConfig(**FIXED, terminal_edges=True)
    assert _filler_shape(1, big, rng) == (0, 1)
    for r in range(2, 60):
        d, b = _filler_shape(r, big, rng)
        assert (d + 1) * b == r and d >= 1
        d, b = _filler_shape(r, TaskConfig(**FIXED), rng)
        assert d * b == r
    # In the training config, the isolated filler appears only for a remainder of 1: rarely
    term = TaskConfig.load(os.path.join(CONFIGS, "train_term.json"))
    n_iso = 0
    for i in range(300):
        s = make_sample(term, 0, i)
        p = parse(s.tokens)
        regular = {x for u, v in p.edges if VOCAB.is_node(v) for x in (u, v)}
        n_iso += sum(1 for u, v in p.edges if not VOCAB.is_node(v) and u not in regular)
    assert n_iso < 30, n_iso


STRIDE_CFG = os.path.join(CONFIGS, "train_stride2_b1.json")
STRIDE_SUITE = os.path.join(CONFIGS, "eval_suite_stride.json")


def _sample_hash(cfg) -> str:
    """Hash of 200 samples, computed with the code before the stride options and after (equal)."""
    import hashlib
    h = hashlib.sha256()
    for i in range(200):
        s = make_sample(cfg, 3, i, split="eval", stream=7)
        for k in ("tokens", "loss_mask", "role", "pred_pos", "depth", "branching", "query_index"):
            h.update(np.asarray(getattr(s, k)).astype(np.int64).tobytes())
        h.update(json.dumps(s.queries).encode())
    return h.hexdigest()[:16]


def test_stride_vocabulary_config_and_defaults():
    """STRIDE_VOCAB appends >1 ... >8 (2061 ... 2068) to TERM_VOCAB, whose tokens and fingerprint
    (and VOCAB's) are unchanged; absorbing_terminals and stride_mix are off by default and then absent
    from the saved config, and every sample of a config without them is what it was before (hashes
    from the code before the stride options); invalid settings are refused."""
    assert STRIDE_VOCAB.size == 2069 and STRIDE_VOCAB.tokens[:TERM_VOCAB.size] == TERM_VOCAB.tokens
    assert TERM_VOCAB.fingerprint() == "31caaf701399cac5" and VOCAB.fingerprint() == "b3cf5d159aec9718"
    assert STRIDE_TOKENS == tuple(range(2061, 2069)) and STRIDE_VOCAB.decode([stride_token(1), stride_token(8)]) == [">1", ">8"]
    assert [hops(ARROW)] + [hops(stride_token(k)) for k in range(1, 9)] == [1] + list(range(1, 9))
    assert not any(STRIDE_VOCAB.is_node(t) or STRIDE_VOCAB.is_terminal(t) for t in STRIDE_TOKENS)
    assert STRIDE_VOCAB.is_stride(stride_token(2)) and not TERM_VOCAB.is_stride(stride_token(2))
    with tempfile.TemporaryDirectory() as d:
        STRIDE_VOCAB.save(os.path.join(d, "v.json"))
        assert Vocab.load(os.path.join(d, "v.json")).tokens == STRIDE_VOCAB.tokens
    cfg = TaskConfig(**FIXED, terminal_edges=True)
    assert not cfg.absorbing_terminals and cfg.stride_mix is None and cfg.extra_edges == 0
    assert "absorbing_terminals" not in cfg.to_dict() and "stride_mix" not in cfg.to_dict()
    mix = {">": 0.25, ">1": 0.25, ">2": 0.5}
    full = cfg.replace(absorbing_terminals=True, stride_mix=mix)
    assert TaskConfig.from_dict(full.to_dict()).stride_mix == mix and full.extra_edges == 2
    assert full.step_tokens() == ([ARROW, stride_token(1), stride_token(2)], [0.25, 0.25, 0.5])
    assert full.max_required_edges() == cfg.max_required_edges() + 2
    for bad in (dict(absorbing_terminals=True), dict(terminal_edges=True, stride_mix={">2": 1}),
                dict(terminal_edges=True, absorbing_terminals=True, stride_mix={">9": 1}),
                dict(terminal_edges=True, absorbing_terminals=True, stride_mix={">2": -1}),
                dict(terminal_edges=True, absorbing_terminals=True, stride_mix={}),
                dict(terminal_edges=True, absorbing_terminals="yes")):
        try:
            TaskConfig(**FIXED, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    golden = {"train.json": ("30b841848e8ac74a", {}), "train_term.json": ("50d0fbface726c31", {"answer_format": "dfs_term"})}
    for name, (h, over) in golden.items():
        assert _sample_hash(TaskConfig.load(os.path.join(CONFIGS, name)).replace(**over)) == h, name
    mixed = TaskConfig(depth={"range": [1, 6]}, branching={"range": [1, 4]}, num_queries={"range": [1, 3]},
                       num_distractors={"range": [1, 3]}, total_edges={"range": [8, 150]}, terminal_edges=True,
                       answer_format="dfs_term")
    assert _sample_hash(mixed) == "2cfe3b21b49340e6"


def test_absorbing_edges_and_strides_generated():
    """Every sample has exactly one "⊥ > ⊥" and one "★ > ★", in shuffled positions, within its edge
    count (the batch's); its answers pass the checker with the config's steps (each ">k x" k hops
    ahead, past the end only through an absorbing edge); the steps follow stride_mix; stride tokens
    have the stride role and no loss; the final role is on the target or, when skipped, on ★. The
    variants of stride_mix have the same graphs and queries, and pure ">" is plain dfs_term. In
    every edge order and in per-component mode too."""
    cfg = TaskConfig.load(STRIDE_CFG)
    assert cfg.answer_format == "dfs_term" and cfg.branching.support == [1] and cfg.max_required_edges() == 110
    counts, positions = {}, set()
    for j in range(25):
        for s in make_batch(cfg, 0, j, 8):
            check_sample(s, "dfs_term", "random", num_edges=s.num_edges, num_targets=s.num_targets,
                         terminal_edges=True, absorbing_terminals=True, steps=cfg.step_tokens()[0])
            assert s.num_edges == batch_edges(cfg, 0, j)
            p = parse(s.tokens)
            absorbing = [k for k, (u, v) in enumerate(p.edges) if u in (DEAD_END, TARGET_END)]
            assert sorted(p.edges[k] for k in absorbing) == [(DEAD_END, DEAD_END), (TARGET_END, TARGET_END)]
            positions.add(tuple(absorbing))
            for q in s.queries:
                lo, hi = q["answer_start"], q["answer_end"]
                ans = s.tokens[lo:hi]
                for t in ans:
                    if t == ARROW or t in STRIDE_TOKENS:
                        counts[int(t)] = counts.get(int(t), 0) + 1
                stride = np.isin(ans, STRIDE_TOKENS)
                assert (s.role[lo:hi][stride] == formats.ROLE_STRIDE).all() and not s.loss_mask[lo:hi][stride].any()
                final = lo + int(np.flatnonzero(s.role[lo:hi] == formats.ROLE_FINAL)[0])
                assert s.tokens[final] == (q["target"] if q["target"] in ans else TARGET_END)
                assert s.pred_pos[final] == final - 1
    n = sum(counts.values())
    assert n > 1000 and len(positions) > 50
    for t, p in zip(*cfg.step_tokens()):
        assert abs(counts[t] / n - p) < 0.04, (t, counts[t] / n, p)
    variants = {name: cfg.replace(stride_mix=m) for name, m in
                (("plain", {">": 1}), ("tok", {">1": 1}), ("two", {">2": 1}), ("mix", cfg.stride_mix))}
    for i in range(30):
        ss = {name: make_sample(c, 4, i, "eval", 9) for name, c in variants.items()}
        prompt = {name: s.tokens[:s.queries[0]["prompt_pos"]].tolist() for name, s in ss.items()}
        assert all(prompt[n] == prompt["plain"] for n in prompt)
        keys = ("source", "target", "path", "depth", "branching", "branch_order")
        assert all([{k: q[k] for k in keys} for q in s.queries] == [{k: q[k] for k in keys} for q in ss["plain"].queries]
                   for s in ss.values())
        for q in ss["plain"].queries:
            ans = _answer(ss["plain"], q)
            assert not set(ans) & set(STRIDE_TOKENS) and ans == formats.answer_tokens(
                "dfs_term", [q["path"]], 0)[0]
        for q in ss["tok"].queries:
            assert _answer(ss["tok"], q) == [stride_token(1) if t == ARROW else t for t in
                                             formats.answer_tokens("dfs_term", [q["path"]], 0)[0]]
        for q in ss["two"].queries:  # c1 >2 h3 >2 h5 ... then ★: exactly at hop 2 for even d, past it for odd d
            ans = _answer(ss["two"], q)
            assert ans == [x for h in q["path"][::2] for x in (h, stride_token(2))] + [TARGET_END]
    for base, order in itertools.product((FIXED, MIXED), EDGE_ORDERS):
        c = TaskConfig(**base, edge_order=order, terminal_edges=True, absorbing_terminals=True,
                       stride_mix={">": 0.3, ">2": 0.4, ">3": 0.3}, answer_format="dfs_term")
        for i in range(30):
            s = make_sample(c, 2, i)
            check_sample(s, "dfs_term", order, num_edges=s.num_edges, terminal_edges=True, absorbing_terminals=True,
                         steps=c.step_tokens()[0], num_targets=s.num_targets if c.fixed else None)


def test_stride_sets_suite_and_hops():
    """A strided set is written with STRIDE_VOCAB and reads back with the generator's metadata; the
    suite's variants are named <variant>/d<d> and share a stream per depth (the same graphs), with
    distinct streams across depths; hop_metadata matches an independent walk along each query's
    path (b1): the hops, the kind of landing (a node, the terminal exactly, or past it), the 1-hop
    successor, and the order of the first two hops' edges in the edge list."""
    cfg = TaskConfig.load(STRIDE_CFG)
    with tempfile.TemporaryDirectory() as d:
        meta = write_set(os.path.join(d, "s"), cfg, 20, seed=1, stream=3, readable=2)
        assert (meta["vocab_fingerprint"], meta["vocab_size"]) == (STRIDE_VOCAB.fingerprint(), 2069)
        st = StoredSet(os.path.join(d, "s"))
        assert st.vocab is STRIDE_VOCAB
        for i in range(20):
            rec = st.get(i)
            assert same_sample(rec, make_sample(cfg, 1, i, "eval", 3))
            check_sample(rec, "dfs_term", num_edges=rec["num_edges"], absorbing_terminals=True,
                         steps=cfg.step_tokens()[0])
    specs = suite.expand(suite.load(STRIDE_SUITE))
    assert [s.name for s in specs] == [f"{v}/d{d}" for d in range(1, 9) for v in ("stride1", "stride1tok", "stride2")]
    streams = {}
    for s in specs:
        streams.setdefault(s.name.split("/")[1], set()).add(s.stream)
        assert s.config.depth.support == [int(s.name.split("/d")[1])] and s.config.absorbing_terminals
    assert all(len(v) == 1 for v in streams.values()) and len({min(v) for v in streams.values()}) == 8
    by = {s.name: s for s in specs}
    for d in (3, 5):
        a, b = (make_sample(by[f"{v}/d{d}"].config, 1, 0, "eval", by[f"{v}/d{d}"].stream) for v in ("stride1", "stride2"))
        assert a.tokens[:a.queries[0]["prompt_pos"]].tolist() == b.tokens[:b.queries[0]["prompt_pos"]].tolist()
    kinds = {}
    for k_mix in ({">2": 1}, {">1": 1}, {">": 1}, cfg.stride_mix):
        c = cfg.replace(stride_mix=k_mix)
        for i in range(40):
            s = make_sample(c, 5, i, "eval", 2)
            hm = hop_metadata(s.tokens, s.queries)
            p = parse(s.tokens)
            epos = {e: k for k, e in enumerate(p.edges)}
            seen = np.zeros(len(s.tokens), bool)
            for q in s.queries:
                chain = [q["source"]] + q["path"] + [TARGET_END]
                level = 1  # of the last node written (chain index)
                for t in range(q["answer_start"] + 1, q["answer_end"], 2):  # the step tokens
                    k = hops(int(s.tokens[t]))
                    x = t + 1
                    seen[x] = True
                    assert hm["hop_k"][x] == k and hm["hop_given"][x] == int(s.tokens[t] != ARROW)
                    reach = level + k
                    end = len(chain) - 1
                    kind = HOP_NODE if reach < end else HOP_TERMINAL_EXACT if reach == end else HOP_TERMINAL_ABSORBED
                    assert hm["hop_kind"][x] == kind and hm["hop1"][x] == chain[level + 1]
                    kinds[kind] = kinds.get(kind, 0) + 1
                    if k >= 2 and level + 1 < end:
                        e1 = epos[(chain[level], chain[level + 1])]
                        e2 = epos[(chain[level + 1], chain[level + 2])]
                        assert hm["hop_order"][x] == int(e2 > e1)
                    else:
                        assert hm["hop_order"][x] == -1
                    level = min(reach, end)
            assert not hm["hop_k"][~seen].any() and (hm["hop1"][~seen] == -1).all()
    assert all(kinds.get(k, 0) > 20 for k in (HOP_NODE, HOP_TERMINAL_EXACT, HOP_TERMINAL_ABSORBED)), kinds


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
