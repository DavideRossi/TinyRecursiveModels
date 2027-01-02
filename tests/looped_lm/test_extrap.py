"""Tests of the depth-extrapolation code (looped_lm/extrap), the generator's uniform_shape and the
model's iteration-count override, truncated backpropagation and per-iteration readout. CPU.

    python tests/looped_lm/test_extrap.py
"""
import json
import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from looped_lm.dataset_generation.checker import CheckError, check_sample, parse  # noqa: E402
from looped_lm.dataset_generation.config import TaskConfig  # noqa: E402
from looped_lm.dataset_generation.generate import make_sample  # noqa: E402
from looped_lm.dataset_generation.vocab import ASK, TARGETS, VOCAB  # noqa: E402
from looped_lm.extrap import audit as ex_audit  # noqa: E402
from looped_lm.extrap import edge_order as ex_order  # noqa: E402
from looped_lm.extrap import grid as ex_grid  # noqa: E402
from looped_lm.extrap.data import (ExtrapData, attention_mask, encode, eval_set, isolation, n_for_step, n_range,  # noqa: E402
                                   train_batch)
from looped_lm.extrap.train_extrap import (ExtrapTrainConfig, after_check, answer_loss, parse_args,  # noqa: E402
                                           stage_entry, train, walk_loss)
from looped_lm.model import LoopedLM, ModelConfig  # noqa: E402

BASE = dict(name="u", targets_mode="fixed", num_queries=4, num_targets=8, branching=1, total_edges=128,
            answer_format="direct", uniform_shape=True)


def walk(edges, source, hops):
    nxt = dict(edges)
    u = source
    for _ in range(hops):
        u = nxt[u]
    return u


def test_uniform_shape_generator():
    """Every component of a sample has the sample's depth (queried, distractors, padding; the filler
    is shorter and has no target); the length is the same at every depth; the answer is d hops from
    the queried source and no other target is reachable from it; every target is d hops from its
    root. Configs that can't hold it are refused; off, it is left out of the saved config."""
    lengths = set()
    for spec in (1, 3, 5, 12, {"range": [1, 4]}):
        task = TaskConfig.from_dict(dict(BASE, depth=spec))
        for i in range(30):
            s = make_sample(task, 0, i, "debug")
            lengths.add(len(s))
            d = s.queries[0]["depth"]
            assert all(q["depth"] == d for q in s.queries) and all(x["depth"] == d for x in s.distractors)
            assert s.num_targets == 8 and s.num_edges == 128 and not s.trimmed
            p = parse(s.tokens)
            nxt = dict(p.edges)
            prev = {v: u for u, v in p.edges}
            for q in s.queries:
                assert walk(p.edges, q["source"], d) == q["target"] and q["target"] not in nxt
                assert not ({walk(p.edges, q["source"], h) for h in range(d)} & set(p.targets))
            for t in p.targets:  # d hops back to a source with no incoming edge
                u = walk([(v, u) for u, v in p.edges], t, d)
                assert u not in prev
            # components: chains of depth d (all but at most one, the filler, shorter, without target)
            roots = [u for u, _ in p.edges if u not in prev]
            chain = {}
            for r in roots:
                n, u = 0, r
                while u in nxt:
                    u, n = nxt[u], n + 1
                chain[r] = (n, u)
            short = [n for n, end in chain.values() if n != d]
            assert len(short) <= 1 and all(n < d for n in short)
            assert all(end not in p.targets for n, end in chain.values() if n != d)
    assert lengths == {414}
    for bad in (dict(BASE, depth=2, targets_mode="per_component", num_targets=None),
                dict(BASE, depth=2, distractor_depth=3),
                dict(BASE, depth=17)):  # 8 x 17 > 128
        try:
            TaskConfig.from_dict(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    plain = dict(BASE, depth=2)
    del plain["uniform_shape"]
    assert "uniform_shape" not in TaskConfig.from_dict(plain).to_dict()
    assert TaskConfig.from_dict(dict(BASE, depth=2)).to_dict()["uniform_shape"] is True


def test_target_self_loops():
    """target_self_loops: one "t > t" per target and on nothing else, inside the same edge count
    (so the same length); the checker accepts the samples (and the chain order with reverse) and
    refuses a set without them when they are required; the answer is unchanged by a walk past the
    target; refused configs; left out of the saved config when off."""
    for order in ("random", "reverse"):
        task = TaskConfig.from_dict(dict(BASE, depth=5, target_self_loops=True, edge_order=order))
        for i in range(20):
            s = make_sample(task, 0, i, "debug")
            p = parse(s.tokens)
            loops = [u for u, v in p.edges if u == v]
            assert sorted(loops) == sorted(p.targets) and len(s) == 414 and s.num_edges == 128
            check_sample(s, "direct", edge_order=order, num_edges=128, num_targets=8, target_self_loops=True)
            for q in s.queries:  # past the target, the walk stays on it
                assert walk(p.edges, q["source"], 5) == walk(p.edges, q["source"], 9) == q["target"]
    plain = make_sample(TaskConfig.from_dict(dict(BASE, depth=5)), 0, 0, "debug")
    try:
        check_sample(plain, "direct", target_self_loops=True)
        raise AssertionError("missing self-loops accepted")
    except CheckError:
        pass
    assert ExtrapData(edges=128, self_loops=True).max_depth() == 15 and ExtrapData(edges=128).max_depth() == 16
    TaskConfig.from_dict(dict(BASE, depth=15, target_self_loops=True))
    for bad in (dict(BASE, depth=16, target_self_loops=True),  # 8 x 16 + 8 > 128
                dict(BASE, depth=2, target_self_loops=True, num_targets={"range": [6, 8]}),
                dict(BASE, depth=2, target_self_loops=True, terminal_edges=True)):
        try:
            TaskConfig.from_dict(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    assert "target_self_loops" not in TaskConfig.from_dict(dict(BASE, depth=2)).to_dict()


def test_edge_isolation_mask():
    """The edge-isolation mask on this task's samples (self-loops included): an edge-list position
    attends only to BOS and the earlier tokens of its own edge, every position from "T:" on to
    everything before it. In the model, at every iteration, changing one edge's tokens leaves the
    other edges' hidden states unchanged and changes the target list's and the queries'; the
    readout with the mask equals forward with it; the loss sees the mask; a tiny run with it
    trains, checks and writes its grid, and its config records it."""
    data = ExtrapData(edges=40, self_loops=True)
    b = train_batch(data, 3, seed=0, stage=2, j=0, batch_size=4)
    tok = b["tokens"]
    m = attention_mask(tok, True)
    assert attention_mask(tok, False) is None
    S = tok.shape[1]
    t_pos = int((tok[0] == TARGETS).nonzero()[0])
    assert t_pos == 1 + 3 * 40
    for q in range(S):
        for k in range(S):
            if k > q:
                ok = False
            elif 1 <= q < t_pos:
                ok = k == 0 or (k >= 1 and (k - 1) // 3 == (q - 1) // 3)
            else:
                ok = True
            assert bool(m[0, 0, q, k]) == ok, (q, k)
    model = LoopedLM(tiny_cfg()).eval()
    changed = tok.clone()
    changed[0, 3] = changed[0, 1]  # edge 0's destination renamed (to its source: a self-loop now)
    with torch.no_grad():
        for n in (1, 3):
            h0 = model(tok, attn_mask=m, n_loops=n)
            h1 = model(changed, attn_mask=attention_mask(changed, True), n_loops=n)
            assert torch.allclose(h0[0, 4:t_pos], h1[0, 4:t_pos], atol=1e-6)  # the other edges
            assert not torch.allclose(h0[0, t_pos:], h1[0, t_pos:])  # target list and queries
            assert not torch.allclose(model(tok, n_loops=n)[0, 4:t_pos], model(changed, n_loops=n)[0, 4:t_pos])
        seen = {}
        model.readout_states(tok, 3, lambda i, h: seen.__setitem__(i, h), m)
        assert torch.allclose(seen[3], model(tok, attn_mask=m, n_loops=3), atol=1e-5)
        l0, l1 = answer_loss(model, b, 3), answer_loss(model, b, 3, isolate=True)
        assert l0[0].item() != l1[0].item()  # (a small difference at initialization)
    with tempfile.TemporaryDirectory() as d:
        res = train(run_cfg(d, run_name="iso", edge_isolation=True, self_loops=True, n_offset=1, grid_n_max=4),
                    tiny_cfg())
        assert res["status"] == "completed" and "grid_summary" in res
        assert json.load(open(os.path.join(d, "iso", "config.json")))["train"]["edge_isolation"] is True
        r = ex_order.analyze(os.path.join(d, "iso"), "latest", 0, 16, 0, torch.device("cpu"))
        assert r["depth"] == 2


def test_audit_with_self_loops_and_reverse_order():
    """With self-loops the audit has the loop heuristics too, and at random order every heuristic
    is at chance; with reverse order the audit runs (its proximity result is for the README)."""
    cfg = ExtrapTrainConfig(stages="1,2", edges=40, self_loops=True)
    out = ex_audit.run_audit(cfg, samples=300)
    assert out["heuristics"][-2:] == ["self_loop", "loop_proximity"]
    assert out["flagged"] == [], out["flagged"]
    ex_audit.print_audit(out)
    out = ex_audit.run_audit(ExtrapTrainConfig(stages="1,2", edges=40, self_loops=True, edge_order="reverse"),
                             samples=100)
    assert set(out["sets"]["test d 2"]) == set(out["heuristics"])


def test_audit_at_chance():
    """No heuristic beats chance on a small preset (2 stages, test depths 1-4)."""
    cfg = ExtrapTrainConfig(stages="1,2", edges=32)
    out = ex_audit.run_audit(cfg, samples=300)
    assert set(out["sets"]) == {"train stage 0 (d 1-1)", "train stage 1 (d 1-2)", "test d 1", "test d 2", "test d 3",
                                "test d 4"}
    assert out["flagged"] == [], out["flagged"]
    ex_audit.print_audit(out)


def test_batches_and_counts():
    """A batch: pos is the "?" before each answer, target the answer (a target name), depth the
    sample's; eval sets are fixed; the counts of a step are a pure function of (seed, step) and cover
    lo ... hi."""
    data = ExtrapData(edges=32)
    b = train_batch(data, 3, seed=0, stage=2, j=5, batch_size=6)
    assert b["tokens"].shape == (6, 1 + 3 * 32 + 9 + 4 * 5) and b["pos"].shape == (6, 4)
    rows = torch.arange(6)[:, None]
    assert (b["tokens"][rows, b["pos"]] == ASK).all()
    assert all(VOCAB.is_node(int(t)) for t in b["target"].flatten())
    assert set(b["depth"].tolist()) <= {1, 2, 3}
    e1, e2 = eval_set(data, 2, 5), eval_set(data, 2, 5)
    assert torch.equal(e1["tokens"], e2["tokens"]) and (e1["depth"] == 2).all()
    assert not torch.equal(eval_set(data, 3, 5)["tokens"], e1["tokens"])
    assert n_range(1) == (1, 2) and n_range(4) == (4, 8) and n_range(3, 1.5) == (3, 4)
    assert n_range(1, 2.0, 1) == (2, 3) and n_range(4, 2.0, 1) == (5, 9)
    assert ExtrapTrainConfig(n_offset=1).counts(4) == (5, 9)
    ns = [n_for_step(0, s, 4, 8) for s in range(400)]
    assert set(ns) == {4, 5, 6, 7, 8} and ns == [n_for_step(0, s, 4, 8) for s in range(400)]
    assert ns != [n_for_step(1, s, 4, 8) for s in range(400)]
    try:
        encode([make_sample(data.task(2), 0, 0), make_sample(ExtrapData(edges=40).task(2), 0, 0)])
        raise AssertionError("mixed lengths accepted")
    except ValueError:
        pass


def tiny_cfg(**kw):
    c = dict(width=32, num_heads=2, head_dim=16, mlp_hidden=64, prelude_layers=1, core_layers=2, coda_layers=1,
             n_loops=4, injection="linear")
    c.update(kw)
    return ModelConfig(**c)


def test_iteration_override_readout_and_truncation():
    """forward(n_loops=n) equals a model built with n_loops = n (same weights); the readout after
    iteration i equals forward(n_loops=i); grad_last >= n gives the full gradient, grad_last = 1
    the gradient of the last iteration alone (the earlier ones as constants), with the same loss."""
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg())
    tok = torch.randint(0, 200, (2, 24))
    for n in (2, 5):  # (n_loops = 1 has no injection map W)
        other = LoopedLM(tiny_cfg(n_loops=n))
        other.load_state_dict(m.state_dict())
        assert torch.allclose(m(tok, n_loops=n), other(tok), atol=1e-6)
    seen = {}
    m.readout_states(tok, 6, lambda i, h: seen.__setitem__(i, h))
    assert sorted(seen) == list(range(1, 7))
    for i, h in seen.items():
        assert torch.allclose(h, m(tok, n_loops=i), atol=1e-6)

    def grads(**kw):
        m.zero_grad()
        loss = m(tok, n_loops=4, **kw).square().mean()
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    lf, gf = grads()
    l4, g4 = grads(grad_last=4)
    l1, g1 = grads(grad_last=1)
    assert lf == l4 == l1
    assert all(torch.allclose(gf[k], g4[k]) for k in gf)
    # reference for grad_last = 1: iterations 1-3 without gradients, then the last with them
    m.zero_grad()
    e, cos, sin = m.inputs(tok)
    for blk in m.prelude:
        e = blk(e, cos, sin)
    with torch.no_grad():
        x = e
        for i in range(3):
            if i:
                x = m.inject_input(x, e)
            for blk in m.core:
                x = blk(x, cos, sin)
    x = m.inject_input(x, e)
    for blk in m.core:
        x = blk(x, cos, sin)
    m._coda(x, cos, sin).square().mean().backward()
    assert set(g1) == {k for k, p in m.named_parameters() if p.grad is not None}
    assert all(torch.allclose(g1[k], p.grad, atol=1e-6) for k, p in m.named_parameters() if p.grad is not None)
    assert not torch.allclose(g1["core.0.attn.qkv_proj.weight"], gf["core.0.attn.qkv_proj.weight"])
    for bad in (dict(n_loops=0), dict(grad_last=0)):
        try:
            m(tok, **bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass


def test_stage_logic():
    """A check at or above the threshold passes the stage (the next starts at that step); the last
    stage's pass completes the run; a stage still below it after stage_steps fails it."""
    cfg = ExtrapTrainConfig(stages="1,2,4", stage_steps=1000, threshold=0.9)
    st = {"stage": 0, "stage_start": 0, "status": "running", "log": [stage_entry(0, 1, 0)]}
    assert after_check(st, 0.5, 500, cfg, 3) is None
    assert after_check(st, 0.95, 600, cfg, 3) == "passed" and st["stage"] == 1 and st["stage_start"] == 600
    assert st["log"][0]["reason"] == "passed" and st["log"][1]["max_depth"] == 2
    assert after_check(st, 0.89, 1500, cfg, 3) is None  # 900 steps into the stage
    assert after_check(st, 0.92, 1600, cfg, 3) == "passed"
    assert after_check(st, 0.5, 2600, cfg, 3) == "failed" and st["status"] == "failed"
    assert st["log"][-1]["reason"] == "max_steps" and st["log"][-1]["end_step"] == 2600
    st = {"stage": 2, "stage_start": 0, "status": "running", "log": [stage_entry(2, 4, 0)]}
    assert after_check(st, 0.9, 100, cfg, 3) == "completed" and st["status"] == "completed"


def test_summarize_grid():
    """n_start, stays / first drop, and the slopes per range."""
    first = {"1": [0.2, 0.95, 0.97, 0.99], "2": [0.1, 0.2, 0.95, 0.5], "3": [0.1, 0.1, 0.1, 0.92],
             "4": [0.1] * 4, "5": [0.1, 0.1, 0.1, 0.1]}
    s = ex_grid.summarize_grid(first, 0.9, d_train=2)
    p = s["per_depth"]
    assert p["1"]["n_start"] == 2 and p["1"]["stays"] and p["1"]["min_after_start"] == 0.95
    assert p["2"]["n_start"] == 3 and not p["2"]["stays"] and p["2"]["first_drop"] == 4
    assert p["2"]["min_after_start"] == 0.5 and p["4"]["n_start"] is None
    assert abs(s["slopes"]["d<=D"]["slope"] - 1.0) < 1e-9
    assert s["slopes"]["D<d<=2D"] == {"slope": None, "depths_solved": 1, "depths": 2}
    assert s["slopes"]["d>2D"]["depths"] == 1
    walk = {k: [0.95, 0.92, 0.5, 0.99] for k in first}
    walk["4"] = [0.3] * 4
    s = ex_grid.summarize_grid(first, 0.9, d_train=2, walk=walk)
    assert s["per_depth"]["1"]["walk_through"] == 2 and s["per_depth"]["4"]["walk_through"] == 0
    assert ex_grid.walk_through([0.9] * 3, 0.9) == 3


def test_presets_and_options():
    cfg, mc = parse_args(["--preset", "main", "--run_name", "x"])
    assert (cfg.stages, cfg.edges, cfg.batch_size) == ("1,2,4,6,8", 256, 64)
    assert (mc.prelude_layers, mc.core_layers, mc.coda_layers, mc.mlp_hidden, mc.injection) == (1, 2, 1, 1024, "linear")
    cfg, _ = parse_args(["--preset", "pilot", "--batch_size", "32", "--bptt", "truncated:3"])
    assert (cfg.stages, cfg.edges, cfg.batch_size, cfg.grad_last()) == ("1,2,3,4", 128, 32, 3)
    assert ExtrapTrainConfig().grad_last() is None
    for argv in (["--bptt", "truncated"], ["--stages", "2,1"], ["--preset", "nope"]):
        try:
            parse_args(argv)
            raise AssertionError(f"accepted {argv}")
        except (ValueError, SystemExit):
            pass


def run_cfg(d, **kw):
    c = dict(out_dir=d, run_name="r", stages="1,2", edges=32, batch_size=8, stage_steps=4, check_interval=2,
             check_samples=16, grid_samples=8, log_interval=1, ckpt_interval=100, num_workers=0, compile=False,
             device="cpu", threshold=0.0, warmup_steps=2)
    c.update(kw)
    return ExtrapTrainConfig(**c)


def test_training_runs_resumes_and_writes_the_grid():
    """A tiny run: threshold 0 passes every stage at its first check (stage checkpoints, result,
    grid of depths 1-4 by counts 1-16); an interrupted run resumed from its checkpoint ends with
    the same weights and logs as the uninterrupted one; threshold > 1 fails at the stage limit;
    stage_budget runs every stage to stage_steps whatever the checks (logged at every interval),
    and refuses a budget that isn't a positive multiple of check_interval; extend_steps resumes a
    completed budget run with its last stage longer (the finished result and stage checkpoint kept
    under their step), once per total (a larger total extends it again), and needs stage_budget for a
    budget run; a run completed at the threshold runs a fixed extend_steps from the step it completed
    at, no early stop (reason "extended"), only without stage_budget and in multiples of
    check_interval."""
    with tempfile.TemporaryDirectory() as d:
        mc = tiny_cfg()
        res = train(run_cfg(d), mc)
        rd = os.path.join(d, "r")
        assert res["status"] == "completed" and res["stages_passed"] == 2 and res["end_step"] == 4
        assert [e["end_step"] for e in res["stages"]] == [2, 4]
        for f in ("config.json", "metrics.jsonl", "ckpt_latest.pt", "ckpt_stage0.pt", "ckpt_stage1.pt", "grid.json"):
            assert os.path.exists(os.path.join(rd, f)), f
        g = json.load(open(os.path.join(rd, "grid.json")))
        assert g["depths"] == [1, 2, 3, 4] and g["n_max"] == 16 and len(g["first"]["3"]) == 16
        assert json.load(open(os.path.join(rd, "config.json")))["model"]["n_loops"] == 4  # 2 x D_train
        checks = [json.loads(l) for l in open(os.path.join(rd, "metrics.jsonl")) if "check/value" in l]
        assert [c["check/n_hi"] for c in checks] == [2, 4] and set(checks[1]["check/per_depth"]) == {"1", "2"}
        # every readout count 1 ... 2 D_s at every depth, below the trained counts too
        assert [len(a) for a in checks[1]["check/acc"].values()] == [4, 4]
        assert all(len(a) == 2 for a in checks[0]["check/acc"].values())
        ex_grid.print_report(rd, 0.9, cells=True)
        assert train(run_cfg(d), mc) == json.load(open(os.path.join(rd, "result.json")))  # done: not redone

        full = train(run_cfg(d, run_name="full", stages="1,2,3", stage_steps=8, grid=False, threshold=0.0), mc)
        part = train(run_cfg(d, run_name="part", stages="1,2,3", stage_steps=8, grid=False, threshold=0.0), mc,
                     stop_after=3)
        assert part == {"interrupted_at": 3}
        resumed = train(run_cfg(d, run_name="part", stages="1,2,3", stage_steps=8, grid=False, threshold=0.0), mc)
        assert resumed["stages"] == full["stages"] and resumed["end_step"] == full["end_step"] == 6
        a = torch.load(os.path.join(d, "full", "ckpt_latest.pt"), weights_only=False)["model"]
        b = torch.load(os.path.join(d, "part", "ckpt_latest.pt"), weights_only=False)["model"]
        assert all(torch.equal(a[k], b[k]) for k in a)
        losses = lambda r: [json.loads(l)["train/loss"] for l in open(os.path.join(d, r, "metrics.jsonl"))  # noqa: E731
                            if "train/loss" in l]
        assert losses("full") == losses("part")

        res = train(run_cfg(d, run_name="fail", threshold=1.01, grid=False), mc)
        assert res["status"] == "failed" and res["stages_passed"] == 0 and res["end_step"] == 4
        assert res["stages"][0]["reason"] == "max_steps"

        # stage_budget: every stage runs its budget, threshold 0 (passing at once) or 1.01 (never)
        for th, passed in ((0.0, 2), (1.01, 0)):
            res = train(run_cfg(d, run_name=f"budget{th}", threshold=th, stage_budget=True, grid=False), mc)
            assert res["status"] == "completed" and res["end_step"] == 8 and res["stages_passed"] == passed, res
            assert [(e["start_step"], e["end_step"], e["reason"], e["check_passed"]) for e in res["stages"]] == \
                [(0, 4, "budget", passed > 0), (4, 8, "budget", passed > 0)]
            checks = [json.loads(l)["step"] for l in open(os.path.join(d, f"budget{th}", "metrics.jsonl"))
                      if "check/value" in l]
            assert checks == [2, 4, 6, 8]
        for kw in (dict(stage_steps=5), dict(stage_steps=0)):
            try:
                run_cfg(d, stage_budget=True, **kw).stage_depths()
                raise AssertionError(f"accepted {kw}")
            except ValueError:
                pass
        # extend_steps: the completed run resumed, its last stage 4 steps longer; the finished run kept
        rd = os.path.join(d, "budget0.0")
        w8 = torch.load(os.path.join(rd, "ckpt_stage1.pt"), weights_only=False)["model"]
        ext = dict(run_name="budget0.0", threshold=0.0, stage_budget=True, grid=False, extend_steps=4)
        res = train(run_cfg(d, **ext), mc)
        assert res["status"] == "completed" and res["end_step"] == 12, res
        assert [(e["start_step"], e["end_step"], e["reason"]) for e in res["stages"]] == \
            [(0, 4, "budget"), (4, 12, "budget")] and res["stages"][1]["extended_from"] == 8
        assert json.load(open(os.path.join(rd, "result_step8.json")))["end_step"] == 8
        w = torch.load(os.path.join(rd, "ckpt_step8.pt"), weights_only=False)["model"]
        assert all(torch.equal(w[k], w8[k]) for k in w8)
        checks = [json.loads(l)["step"] for l in open(os.path.join(rd, "metrics.jsonl")) if "check/value" in l]
        assert checks == [2, 4, 6, 8, 10, 12]
        assert train(run_cfg(d, **ext), mc)["end_step"] == 12  # done: not extended twice
        # a second extension: extend_steps is the total, so 8 adds 4 more; the 12-step run kept
        w12 = torch.load(os.path.join(rd, "ckpt_stage1.pt"), weights_only=False)["model"]
        res = train(run_cfg(d, **dict(ext, extend_steps=8)), mc)
        assert res["end_step"] == 16 and res["stages"][1]["extended_from"] == 12, res
        assert json.load(open(os.path.join(rd, "result_step12.json")))["end_step"] == 12
        assert json.load(open(os.path.join(rd, "result_step8.json")))["end_step"] == 8
        w = torch.load(os.path.join(rd, "ckpt_step12.pt"), weights_only=False)["model"]
        assert all(torch.equal(w[k], w12[k]) for k in w12)
        checks = [json.loads(l)["step"] for l in open(os.path.join(rd, "metrics.jsonl")) if "check/value" in l]
        assert checks == [2, 4, 6, 8, 10, 12, 14, 16]
        try:
            train(run_cfg(d, run_name="budget0.0", extend_steps=4), mc)
            raise AssertionError("accepted extend_steps without stage_budget")
        except ValueError:
            pass
        # a run completed at the threshold (step 4), then a fixed 4 steps at its last stage
        thr = dict(run_name="thr", threshold=0.0, grid=False)
        assert train(run_cfg(d, **thr), mc)["end_step"] == 4
        w4 = torch.load(os.path.join(d, "thr", "ckpt_stage1.pt"), weights_only=False)["model"]
        res = train(run_cfg(d, **thr, extend_steps=4), mc)
        assert res["status"] == "completed" and res["end_step"] == 8 and res["stages_passed"] == 2, res
        assert [(e["start_step"], e["end_step"], e["reason"]) for e in res["stages"]] == \
            [(0, 2, "passed"), (2, 8, "extended")] and res["stages"][1]["extended_from"] == 4
        assert res["stages"][1]["check_passed"] and json.load(open(os.path.join(d, "thr", "result_step4.json")))[
            "end_step"] == 4
        w = torch.load(os.path.join(d, "thr", "ckpt_step4.pt"), weights_only=False)["model"]
        assert all(torch.equal(w[k], w4[k]) for k in w4)
        checks = [json.loads(l)["step"] for l in open(os.path.join(d, "thr", "metrics.jsonl")) if "check/value" in l]
        assert checks == [2, 4, 6, 8]
        assert train(run_cfg(d, **thr, extend_steps=4), mc)["end_step"] == 8  # done: not extended twice
        assert train(run_cfg(d, **thr, extend_steps=6), mc)["end_step"] == 10  # the total, from step 4
        for bad in (dict(extend_steps=7), dict(extend_steps=8, stage_budget=True)):
            try:
                train(run_cfg(d, **thr, **bad), mc)
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass

        # counts D_s + 1 ... 2 D_s + 1 (check and training), self-loops and reverse order in the data
        res = train(run_cfg(d, run_name="off", n_offset=1, self_loops=True, edge_order="reverse", grid_n_max=6), mc)
        checks = [json.loads(l) for l in open(os.path.join(d, "off", "metrics.jsonl")) if "check/value" in l]
        assert [(c["check/n_lo"], c["check/n_hi"]) for c in checks] == [(2, 3), (3, 5)]
        assert [len(a) for a in checks[1]["check/acc"].values()] == [5, 5]
        assert json.load(open(os.path.join(d, "off", "config.json")))["model"]["n_loops"] == 5
        model, t, data, _ = ex_grid.load_run(os.path.join(d, "off"))
        assert data.self_loops and data.edge_order == "reverse" and ex_grid.grid_defaults(t, data)[1] == 6

        # walk supervision: its loss terms logged, the current-node accuracy in the checks and the grid
        res = train(run_cfg(d, run_name="walk", n_offset=1, self_loops=True, edge_isolation=True,
                            walk_supervision=True, grid_n_max=6), mc)
        assert res["status"] == "completed" and "walk_through" in res["grid_summary"]["per_depth"]["3"]
        rows = [json.loads(l) for l in open(os.path.join(d, "walk", "metrics.jsonl"))]
        assert all("train/loss_walk" in r and "train/loss_final" in r for r in rows if "train/loss" in r)
        checks = [r for r in rows if "check/value" in r]
        assert [len(a) for a in checks[1]["check/walk"].values()] == [5, 5]
        g = json.load(open(os.path.join(d, "walk", "grid.json")))
        assert set(g["walk"]) == set(g["first"]) == {"1", "2", "3"} and len(g["walk"]["3"]) == 6
        ex_grid.print_report(os.path.join(d, "walk"), 0.9, cells=True)
        try:
            train(run_cfg(d, run_name="walk0", walk_supervision=True), mc)
            raise AssertionError("walk supervision with n_offset 0 was accepted")
        except ValueError:
            pass


def test_edge_order_diagnostic():
    """chain_pattern reads the listing order of the first query's chain: all pairs in order with
    edge_order forward, none with reverse, each pair about half the time with random; analyze runs
    on a finished run at its last stage's depth and splits n = d and n = d + 1 by pattern."""
    for order, want in (("forward", "+++"), ("reverse", "---")):
        task = TaskConfig.from_dict(dict(ExtrapData(edges=64).task(4).to_dict(), edge_order=order))
        assert {ex_order.chain_pattern(make_sample(task, 0, i)) for i in range(20)} == {want}
    pats = [ex_order.chain_pattern(make_sample(ExtrapData(edges=64).task(4), 0, i)) for i in range(400)]
    for k in range(3):
        assert 0.4 < sum(p[k] == "+" for p in pats) / len(pats) < 0.6
    with tempfile.TemporaryDirectory() as d:
        train(run_cfg(d, grid=False), tiny_cfg())
        r = ex_order.analyze(os.path.join(d, "r"), "latest", 0, 32, 0, torch.device("cpu"))
        assert r["depth"] == 2 and r["n_max"] == 4 and len(r["acc_by_n"]) == 4
        assert sum(e["n"] for e in r["split"]["pattern"].values()) == 32 == r["split"]["all"]["n"]
        assert set(r["split"]["pattern"]) <= {"+", "-"} and len(r["split"]["all"]["acc"]) == 2
        assert sum(r["unsolved"]["pattern_counts"].values()) == r["unsolved"]["n"]
        ex_order.print_result(r)
        assert os.path.exists(os.path.join(d, "r", "edge_order.json"))


def test_answer_loss_overfits_one_batch():
    """The loss reads the answers where the model predicts them: a small model memorizes one fixed
    batch (every answer, at a random count of the stage's range each step) and then gets every
    first query right at each count, read with accuracy_by_n."""
    torch.manual_seed(0)
    from looped_lm.extrap.train_extrap import answer_loss
    data = ExtrapData(edges=16, num_targets=4, num_queries=2)
    b = train_batch(data, 2, seed=0, stage=1, j=0, batch_size=8)
    m = LoopedLM(tiny_cfg(width=64, head_dim=32, mlp_hidden=128))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for step in range(300):
        loss, _ = answer_loss(m, b, n_for_step(0, step, 2, 4))
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = ex_grid.accuracy_by_n(m, b, 4, "cpu", False)
    assert loss.item() < 0.05 and min(acc["first"][1:]) == 1.0 and min(acc["all"][1:]) == 1.0, (loss.item(), acc)


def test_walk_targets():
    """walk [B, Q, P]: a_0 is the token before each "?" (the queried source), each step follows an
    edge of the sample, a_d is the answer, and past it the target is repeated (P = 1 + the batch's
    largest depth); the eval set of depth d has P = d + 1."""
    data = ExtrapData(edges=48, self_loops=True)
    b = train_batch(data, 3, seed=0, stage=2, j=1, batch_size=8)
    tok, pos, walk, depth = b["tokens"], b["pos"], b["walk"], b["depth"]
    rows = torch.arange(8)[:, None]
    assert walk.shape == (8, 4, int(depth.max()) + 1)
    assert torch.equal(walk[:, :, 0], tok[rows, pos - 1])
    for i in range(8):
        edges = set(ex_order.edge_positions(tok[i]))
        d = int(depth[i])
        for q in range(4):
            w = walk[i, q].tolist()
            assert w[d] == int(b["target"][i, q]) and set(w[d:]) == {w[d]}
            assert all((w[j], w[j + 1]) in edges for j in range(d))
            assert (w[d], w[d]) in edges  # its self-loop
    assert eval_set(data, 2, 4)["walk"].shape == (4, 4, 3)


def test_walk_loss_and_its_settings():
    """walk_loss: (1 - w) the final answer's loss + w the mean over iterations k = 1 ... n of the
    cross-entropy against a_{min(k - 1, d)}, every query, read through the coda and head; its final
    term equals answer_loss; gradients reach the core. walk_supervision refuses n_offset 0,
    truncated backpropagation, branching > 1."""
    import torch.nn.functional as F
    torch.manual_seed(0)
    data = ExtrapData(edges=16, num_targets=4, num_queries=2)
    b = train_batch(data, 2, seed=0, stage=1, j=0, batch_size=6)
    m = LoopedLM(tiny_cfg())
    n = 4
    loss, ok, part = walk_loss(m, b, n, weight=0.25)
    ref_final, ref_ok = answer_loss(m, b, n)
    assert torch.allclose(part["final"], ref_final.detach(), atol=1e-5) and torch.equal(ok, ref_ok)
    rows = torch.arange(6)[:, None]
    terms = []
    for k in range(1, n + 1):
        logits = m.head(m(b["tokens"], n_loops=k)[rows, b["pos"]]).float()
        tgt = b["walk"][:, :, min(k - 1, b["walk"].shape[-1] - 1)]
        terms.append(F.cross_entropy(logits.flatten(0, 1), tgt.flatten()))
    assert torch.allclose(part["walk"], torch.stack(terms).mean(), atol=1e-5)
    assert torch.allclose(loss, 0.75 * part["final"] + 0.25 * part["walk"], atol=1e-5)
    loss.backward()
    assert m.core[0].attn.qkv_proj.weight.grad.abs().sum() > 0
    ExtrapTrainConfig(walk_supervision=True, n_offset=1).check_walk()
    ExtrapTrainConfig(n_offset=0).check_walk()  # off: nothing to check
    for kw in (dict(n_offset=0), dict(n_offset=1, bptt="truncated:2"), dict(n_offset=1, branching=2),
               dict(n_offset=1, walk_weight=0.0)):
        try:
            ExtrapTrainConfig(walk_supervision=True, **kw).check_walk()
            raise AssertionError(f"accepted {kw}")
        except ValueError:
            pass


def test_walk_loss_overfits_one_batch():
    """With walk supervision a small model memorizes one fixed batch: the current node is decoded at
    every iteration (x, then a_1, ..., then the target held), read with accuracy_by_n's walk."""
    torch.manual_seed(0)
    data = ExtrapData(edges=16, num_targets=4, num_queries=2, self_loops=True)
    b = train_batch(data, 2, seed=0, stage=1, j=0, batch_size=8)
    m = LoopedLM(tiny_cfg(width=64, head_dim=32, mlp_hidden=128))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for step in range(300):
        loss, _, _ = walk_loss(m, b, n_for_step(0, step, 3, 5))
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = ex_grid.accuracy_by_n(m, b, 5, "cpu", False)
    assert min(acc["walk"]) == 1.0 and min(acc["first"][2:]) == 1.0, (loss.item(), acc)


def test_walk_diagnostics():
    """Decode identity: hand-made decodes land in their categories (expected, x, lag 1, lag 2+, ahead,
    other target, off path, non-node) with their offsets; on a model, "expected" equals the grid's
    current-node accuracy and the categories sum to 1. The probe separates separable classes and
    sits near chance on noise. analyze writes walk_diag.json on a tiny run."""
    import numpy as np
    from looped_lm.extrap import walk_diag as wd
    data = ExtrapData(edges=48, self_loops=True)
    b = eval_set(data, 3, 1)
    tok, walk = b["tokens"].numpy(), b["walk"].numpy()
    path = [int(v) for v in walk[0, 0]]  # x, a1, a2, a3
    other = next(t for t in wd.target_list(tok[0]) if t != path[-1])
    off = next(v for v in range(VOCAB.first_node, VOCAB.first_node + 2048)
               if v not in path and v not in wd.target_list(tok[0]))
    # k = 1 ... 8, e = 0, 1, 2, 3, 3, 3, 3, 3
    pred = np.asarray([[path[0], path[0], path[1], path[1], path[3], other, off, ASK]])
    counts, offsets = wd.categorize(pred, walk, tok, 3)
    want = ["expected", "x", "lag 1", "lag 2+", "expected", "other target", "off path", "non-node"]
    for k, c in enumerate(want):
        assert counts[k, wd.CATEGORIES.index(c)] == 1 and counts[k].sum() == 1, (k, counts[k])
    assert offsets[1] == {-1: 1} and offsets[3] == {-2: 1} and offsets[4] == {0: 1} and offsets[6] == {}
    pred[:, 2] = path[2]
    pred[:, 1] = path[3]
    counts, _ = wd.categorize(pred, walk, tok, 3)
    assert counts[1, wd.CATEGORIES.index("ahead")] == 1 and counts[2, wd.CATEGORIES.index("expected")] == 1

    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 50)
    x = rng.normal(size=(200, 8)) + 5 * np.eye(8)[y]
    sep = wd.fit_probe(x[::2], y[::2], x[1::2], y[1::2], 4)
    noise = wd.fit_probe(rng.normal(size=(400, 8)), np.tile(np.arange(4), 100), rng.normal(size=(400, 8)),
                         np.tile(np.arange(4), 100), 4)
    assert sep["test_acc"] == 1.0 and noise["test_acc"] < 0.4 and np.asarray(sep["confusion"]).sum() == 100

    with tempfile.TemporaryDirectory() as d:
        train(run_cfg(d, n_offset=1, self_loops=True, edge_isolation=True, walk_supervision=True, grid=False),
              tiny_cfg())
        rd = os.path.join(d, "r")
        r = wd.analyze(rd, "latest", 3, 6, 12, 9, torch.device("cpu"))
        model, t, dat, _ = ex_grid.load_run(rd)
        acc = ex_grid.accuracy_by_n(model, eval_set(dat, 2, 12), 6, "cpu", False, isolate=True)
        assert np.allclose([row[0] for row in r["decode"]["2"]], acc["walk"])
        assert all(abs(sum(row) - 1) < 1e-9 for rows in r["decode"].values() for row in rows)
        assert len(r["rms"]["3"]) == 6 and r["probe"]["train_samples"] == 6 and r["probe"]["chance"] == 1 / 7
        assert r["change"]["3"][0] == 0 and min(r["change"]["3"][1:]) > 0
        assert np.asarray(r["probe"]["state"]["confusion"]).sum() == 3 * 7
        wd.print_result(r)
        assert os.path.exists(os.path.join(rd, "walk_diag.json"))


INDUCTION_LONG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "looped_lm", "diagnostics",
                              "configs", "induction_long.json")


def test_phase1_random_counts_then_extrap_from_its_weights():
    """train.py with --n_loops_min 1 --n_loops_max 2: each step's count is a pure function of
    (seed, step), both counts occur, and loss_and_stats gets it; without them the model's own count
    is used. The phase 1 checkpoint (n_loops 2) then initializes an extrap run (n_loops 4): the
    weights are its own at step 1 with lr 0; a different model config is refused."""
    import looped_lm.train as train_module
    from looped_lm.train import TrainConfig, step_loops
    off = TrainConfig()
    assert step_loops(0, off) is None
    on = TrainConfig(n_loops_min=1, n_loops_max=2)
    ns = [step_loops(s, on) for s in range(200)]
    assert set(ns) == {1, 2} and ns == [step_loops(s, on) for s in range(200)]
    with tempfile.TemporaryDirectory() as d:
        p1_model = tiny_cfg(n_loops=2)
        p1 = TrainConfig(run_name="p1", out_dir=d, data_config=INDUCTION_LONG, steps=6, warmup_steps=2, batch_size=2,
                         num_workers=0, log_interval=2, eval_interval=0, ckpt_interval=0, keep_interval=0,
                         wandb="off", device="cpu", n_loops_min=1, n_loops_max=2)
        real, seen = train_module.loss_and_stats, []

        def recording(model, batch, n_loops=None):
            seen.append(n_loops)
            return real(model, batch, n_loops=n_loops)
        train_module.loss_and_stats = recording
        try:
            train_module.train(p1, p1_model)
        finally:
            train_module.loss_and_stats = real
        assert seen == [step_loops(s, p1) for s in range(6)]
        ckpt = os.path.join(d, "p1", "ckpt_latest.pt")
        w1 = torch.load(ckpt, weights_only=False)["model"]

        cfg = run_cfg(d, run_name="x", init_from=ckpt, lr=0.0, grid=False)
        assert train(cfg, tiny_cfg(), stop_after=1) == {"interrupted_at": 1}
        w = torch.load(os.path.join(d, "x", "ckpt_latest.pt"), weights_only=False)["model"]
        assert all(torch.equal(w[k], w1[k]) for k in w1)
        assert json.load(open(os.path.join(d, "x", "config.json")))["train"]["init_from"] == ckpt
        try:
            train(run_cfg(d, run_name="bad", init_from=ckpt), tiny_cfg(mlp_hidden=32))
            raise AssertionError("a different model config was accepted")
        except ValueError as e:
            assert "mlp_hidden" in str(e)
    try:
        train_module.train(TrainConfig(n_loops_min=2, n_loops_max=1), tiny_cfg())
        raise AssertionError("an empty count range was accepted")
    except ValueError:
        pass


def test_path_sep_data():
    """path_sep answers: a_1 > ... > t then the end token, with lm_pos / lm_tgt listing every answer
    token and end token after the position predicting it; target is t; the prompts up to the first
    "?" are the direct sets' (the same graphs and queries); mixed-depth batches are padded at the end;
    branching other than 1 is refused."""
    from looped_lm.dataset_generation.vocab import ARROW, EOS, PAD, SEP
    cot, direct = ExtrapData(answer_format="path_sep"), ExtrapData()
    assert cot.task(3).answer_format == "dfs_sep"
    s, s0 = eval_set(cot, 3, 4), eval_set(direct, 3, 4)
    P = int(s["pos"][0, 0]) + 1
    assert P == 397 and torch.equal(s["tokens"][:, :P], s0["tokens"][:, :P]) and torch.equal(s["target"], s0["target"])
    assert torch.equal(s["target"][:, 0], s["walk"][:, 0, 3])
    for i in range(4):
        r = s["lm_pos"][i][s["lm_tgt"][i] != -100]
        assert r[:6].tolist() == list(range(396, 402))  # query 0: a1 > a2 > t ;
        assert torch.equal(s["lm_tgt"][i][:6], s["tokens"][i, r[:6] + 1])
        assert s["tokens"][i, 398].item() == ARROW and s["tokens"][i, 402].item() in (SEP, EOS)
        assert torch.equal(s["tokens"][i, 397:402:2], s["walk"][i, 0, 1:4])
    b = train_batch(cot, 4, seed=0, stage=3, j=0, batch_size=16)
    short = b["depth"].argmin()
    L = 414 + 4 * (2 * int(b["depth"].max()) - 2)
    assert b["tokens"].shape[1] == L and b["depth"].min() < b["depth"].max()
    assert b["tokens"][short, -1].item() == PAD and (b["lm_tgt"][short] == -100).any()
    try:
        ExtrapData(answer_format="path_sep", branching=2)
        raise AssertionError("path_sep with branching 2 was accepted")
    except ValueError:
        pass


def test_cot_cache_decode_and_loss():
    """The cached pass equals the full pass at n_loops = 1 (prefix, then a 2-token chunk, then the
    rest); decode with and without the cache agree; a small model fitted to one batch with cot_loss
    then writes every path, ends after the target, and answers right by greedy decoding."""
    from looped_lm.extrap.cot import cached_pass, cot_accuracy, cot_loss, decode, listed_targets, plain_blocks
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg()).eval()
    tok = torch.randint(0, 200, (2, 20))
    full = m(tok, n_loops=1)
    kv, blocks = [None] * 4, plain_blocks(m)
    parts = [cached_pass(m, blocks, tok[:, a:b], kv, a) for a, b in ((0, 12), (12, 14), (14, 20))]
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-5)
    data = ExtrapData(edges=16, num_targets=4, num_queries=2, answer_format="path_sep")
    b = eval_set(data, 3, 8)
    prompts = b["tokens"][:, :int(b["pos"][0, 0]) + 1]
    r1, r2 = decode(m, prompts, 5), decode(m, prompts, 5, cache=False)
    assert all(torch.equal(r1[k], r2[k]) for k in ("nodes", "length", "answer")) and r1["passes"] == r2["passes"]
    m = LoopedLM(tiny_cfg(width=64, head_dim=32, mlp_hidden=128))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        loss, ok = cot_loss(m, b)
        opt.zero_grad()
        loss.backward()
        opt.step()
    a = cot_accuracy(m, b, "cpu", False, 6)
    assert loss.item() < 0.05 and a["acc"] == a["exact"] == a["ended"] == 1.0 and a["mean_nodes"] == 3.0, (loss, a)
    assert a["mean_passes"] == 4.0 and a["mean_tokens"] == 6.0, a
    r = decode(m.eval(), prompts, 6)
    assert r["passes"] == 4 and (r["length"] == 3).all() and torch.equal(r["answer"], b["target"][:, 0])
    # the oracle stop: the listed targets hold every query's target; d passes, 2d - 1 tokens
    listed = listed_targets(prompts, data.num_targets)
    assert all(int(t) in listed[i].tolist() for i, t in enumerate(b["target"][:, 0]))
    ro = decode(m, prompts, 6, stop_at=listed)
    assert ro["passes"] == 3 and (ro["row_passes"] == 3).all() and (ro["row_tokens"] == 5).all()
    assert torch.equal(ro["nodes"], r["nodes"]) and torch.equal(ro["answer"], r["answer"])
    ao = cot_accuracy(m, b, "cpu", False, 6, oracle_targets=data.num_targets)
    assert ao["acc"] == ao["exact"] == 1.0 and ao["mean_passes"] == 3.0 and ao["mean_tokens"] == 5.0, ao
    m0 = LoopedLM(tiny_cfg()).eval()
    r1, r2 = (decode(m0, prompts, 5, cache=c, stop_at=listed) for c in (True, False))
    assert all(torch.equal(r1[k], r2[k]) for k in ("nodes", "length", "answer", "row_passes", "row_tokens"))


def test_cot_training_run():
    """A tiny chain-of-thought run: n = 1 at every step, the check by greedy decoding (check/cot),
    no grid; the edge-isolation mask is accepted; path_sep refuses walk supervision and branching 2,
    dfs_dead a task without dead-end terminals."""
    with tempfile.TemporaryDirectory() as d:
        res = train(run_cfg(d, run_name="cot", answer_format="path_sep"), tiny_cfg())
        rd = os.path.join(d, "cot")
        assert res["status"] == "completed" and "grid_summary" not in res
        assert not os.path.exists(os.path.join(rd, "grid.json"))
        rows = [json.loads(l) for l in open(os.path.join(rd, "metrics.jsonl"))]
        assert all(r["train/n_mean"] == 1 for r in rows if "train/loss" in r)
        checks = [r for r in rows if "check/value" in r]
        assert set(checks[1]["check/cot"]) == {"1", "2"} and "exact" in checks[1]["check/cot"]["2"]
        assert json.load(open(os.path.join(rd, "config.json")))["model"]["n_loops"] == 1
        model, t, data, _ = ex_grid.load_run(rd)
        assert data.answer_format == "path_sep"
        run_cfg(d, answer_format="path_sep", edge_isolation=True).check_cot()
        for kw in (dict(answer_format="path_sep", walk_supervision=True, n_offset=1),
                   dict(answer_format="path_sep", branching=2, dead_end_shorter=True, dead_end_terminals=True),
                   dict(answer_format="dfs_dead", branching=2, dead_end_shorter=True)):
            try:
                train(run_cfg(d, run_name="bad", **kw), tiny_cfg())
                raise AssertionError(f"{kw} was accepted")
            except ValueError:
                pass


def test_cot_init_from_looped_checkpoint():
    """A chain-of-thought run (n_loops = 1, no injection map) starts from a looped checkpoint: every
    weight but inject.weight is taken as is, with a log line; the other way round (a looped model
    from a checkpoint without W) is still refused."""
    import contextlib
    import io
    with tempfile.TemporaryDirectory() as d:
        assert train(run_cfg(d, run_name="loop", grid=False), tiny_cfg(), stop_after=1) == {"interrupted_at": 1}
        ckpt = os.path.join(d, "loop", "ckpt_latest.pt")
        w0 = torch.load(ckpt, weights_only=False)["model"]
        assert "inject.weight" in w0
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r = train(run_cfg(d, run_name="cot", answer_format="path_sep", init_from=ckpt, lr=0.0), tiny_cfg(),
                      stop_after=1)
        assert r == {"interrupted_at": 1}
        assert f"dropped inject.weight ({w0['inject.weight'].numel():,} parameters)" in out.getvalue()
        cot_ckpt = os.path.join(d, "cot", "ckpt_latest.pt")
        w = torch.load(cot_ckpt, weights_only=False)["model"]
        assert set(w) == set(w0) - {"inject.weight"} and all(torch.equal(w[k], w0[k]) for k in w)
        model, _, _, _ = ex_grid.load_run(os.path.join(d, "cot"))
        assert model.num_params() == LoopedLM(tiny_cfg()).num_params() - w0["inject.weight"].numel()
        try:
            train(run_cfg(d, run_name="bad", init_from=cot_ckpt), tiny_cfg(), stop_after=1)
            raise AssertionError("a looped model was built from a checkpoint without the injection map")
        except RuntimeError as e:
            assert "inject.weight" in str(e)


def _frozen_batch(iso=False, depth=2, size=3):
    data = ExtrapData(edges=32, num_targets=4, num_queries=3, self_loops=True)
    b = eval_set(data, depth, size)
    return b, attention_mask(b["tokens"], iso)


def test_frozen_n1_equals_the_model():
    """At n = 1 the frozen forward is the model's forward read at the query positions, with and
    without the mask, for every handoff (none is used at n = 1)."""
    from looped_lm.extrap.frozen import HANDOFFS, frozen_readout
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg()).eval()
    for iso in (False, True):
        b, mask = _frozen_batch(iso)
        rows = torch.arange(len(b["tokens"]))[:, None]
        ref = m(b["tokens"], attn_mask=mask, n_loops=1)[rows, b["pos"]]
        for h in HANDOFFS:
            out = frozen_readout(m, b["tokens"], b["pos"], 1, None, mask, h, b["walk"] if h == "hard" else None)
            assert torch.allclose(out, ref, atol=1e-5), (iso, h)


def _slow_frozen_latent(m, tok, pos, n, mask):
    """A reference for the latent handoff written with the model's own blocks: each query alone,
    at each iteration, appended to the sequence as one extra position (its own rotary position) that
    sees the context's rows of the iteration-1 mask (without the query columns) and itself; the
    context runs with its iteration-1 inputs and never sees the extra position. Returns the states
    and readouts [n][B, Q, W]."""
    from looped_lm.extrap.frozen import rms
    B, S = tok.shape
    qpos = pos[0]
    e, cos, sin = m.inputs(tok)
    for blk in m.prelude:
        e = blk(e, cos, sin, mask)
    s1 = e
    for blk in m.core:
        s1 = blk(s1, cos, sin, mask)
    y = s1
    for blk in m.coda:
        y = blk(y, cos, sin, mask)
    states, outs = [s1[:, qpos]], [m.final_norm(y)[:, qpos]]
    base = (torch.ones(S, S, dtype=torch.bool).tril()[None, None].expand(B, 1, S, S) if mask is None
            else mask.expand(B, 1, S, S))
    for k in range(2, n + 1):
        s_k, h_k = [], []
        for j, p in enumerate(qpos.tolist()):
            row = base[:, :, p:p + 1, :].clone()
            row[..., qpos] = False
            ext = torch.zeros(B, 1, S + 1, S + 1, dtype=torch.bool)
            ext[:, :, :S, :S] = base
            ext[:, :, S:, :S] = row
            ext[:, :, S, S] = True
            c2, s2 = torch.cat([cos, cos[p:p + 1]]), torch.cat([sin, sin[p:p + 1]])
            prev = states[-1][:, j:j + 1]
            v = prev * (rms(states[0][:, j:j + 1]) / rms(prev))
            x = torch.cat([e, m.inject_input(v, e[:, p:p + 1])], dim=1)
            for blk in m.core:
                x = blk(x, c2, s2, ext)
            yq = torch.cat([s1, x[:, S:]], dim=1)
            for blk in m.coda:
                yq = blk(yq, c2, s2, ext)
            s_k.append(x[:, S:])
            h_k.append(m.final_norm(yq)[:, S:])
        states.append(torch.cat(s_k, 1))
        outs.append(torch.cat(h_k, 1))
    return states, outs


def test_frozen_latent_matches_a_slow_reference():
    """The latent handoff over n = 4 iterations equals the slow reference (each query alone, the
    model's own blocks), with and without the mask: frozen context, no attention between queries,
    rescaling to the RMS of s_1."""
    from looped_lm.extrap.frozen import frozen_readout
    torch.manual_seed(1)
    m = LoopedLM(tiny_cfg()).eval()
    for iso in (False, True):
        b, mask = _frozen_batch(iso, depth=3)
        hs, keep = [], {}
        frozen_readout(m, b["tokens"], b["pos"], 4, lambda k, h: hs.append(h), mask, "latent", keep=keep)
        states, outs = _slow_frozen_latent(m, b["tokens"], b["pos"], 4, mask)
        for k in range(4):
            assert torch.allclose(keep["states"][k], states[k], atol=1e-5), (iso, k)
            assert torch.allclose(hs[k], outs[k], atol=1e-5), (iso, k)


def test_frozen_queries_independent_gradient_reaches_the_context():
    """Hard handoff with a teacher: changing the nodes handed to query 1 leaves query 0 unchanged at
    every iteration; iteration k depends only on the node handed to it (a different node at
    iteration 2 changes iteration 2, not iteration 3); the loss of iteration 3 alone has a gradient
    on the kept keys and values of the context (not detached)."""
    from looped_lm.extrap.frozen import frozen_readout
    torch.manual_seed(2)
    m = LoopedLM(tiny_cfg()).eval()
    b, mask = _frozen_batch(True, depth=3)
    tok, pos, walk = b["tokens"], b["pos"], b["walk"]

    def run(teacher):
        hs = []
        frozen_readout(m, tok, pos, 4, lambda k, h: hs.append(h), mask, "hard", teacher)
        return hs
    ref = run(walk)
    w1 = walk.clone()
    w1[:, 1] = walk[:, 2]  # query 1 handed query 2's nodes
    alt = run(w1)
    for k in range(4):
        assert torch.allclose(alt[k][:, 0], ref[k][:, 0], atol=1e-6) and torch.allclose(alt[k][:, 2], ref[k][:, 2])
    assert not torch.allclose(alt[1][:, 1], ref[1][:, 1])
    w2 = walk.clone()
    w2[:, :, 0] = walk[:, :, 2]  # another node handed over after iteration 1 only
    alt = run(w2)
    assert not torch.allclose(alt[1], ref[1]) and torch.allclose(alt[2], ref[2], atol=1e-6)
    keep, hs = {}, []
    frozen_readout(m, tok, pos, 3, lambda k, h: hs.append(h), mask, "hard", walk, keep=keep)
    k_ctx = keep["core"][0][0]
    g = torch.autograd.grad(m.head(hs[2]).logsumexp(-1).sum(), k_ctx)[0]
    assert k_ctx.requires_grad and g[..., :int(pos[0, 0]), :].abs().sum() > 0


def test_frozen_handoff_vectors():
    """latent: s rescaled (at iteration 2 the state s_1 itself); soft: the probability-weighted node
    embedding at the RMS of s_1, with a gradient through the softmax; hard: one node embedding
    (the teacher's, else the argmax over node tokens; both with a gradient into the embedding),
    at that RMS; refused names."""
    from looped_lm.extrap.frozen import handoff_vector, node_ids, rms
    torch.manual_seed(3)
    m = LoopedLM(tiny_cfg())
    s = torch.randn(2, 3, 32)
    h = torch.randn(2, 3, 32, requires_grad=True)
    scale = rms(s) * 2
    assert torch.allclose(handoff_vector(m, "latent", s, h, rms(s)), s, atol=1e-5)
    ids = node_ids(m.config.vocab_size, "cpu")
    assert len(ids) == 2048 and all(VOCAB.is_node(int(i)) for i in ids[:5])
    v = handoff_vector(m, "soft", s, h, scale)
    p = torch.softmax(m.head(h)[..., ids], -1)
    ref = p @ m.embed.weight[ids]
    assert torch.allclose(v, ref * scale / rms(ref), atol=1e-5) and torch.allclose(rms(v), scale, atol=1e-4)
    assert torch.autograd.grad(v.sum(), h)[0].abs().sum() > 0
    vh = handoff_vector(m, "hard", s, h, scale)
    top = ids[m.head(h)[..., ids].argmax(-1)]
    e = m.embed(top)
    assert torch.allclose(vh, e * scale / rms(e), atol=1e-5) and vh.requires_grad
    assert torch.autograd.grad(vh.sum(), m.embed.weight)[0].abs().sum() > 0
    walk = torch.randint(11, 200, (2, 3, 5))
    e = m.embed(walk[:, :, 1])
    vt = handoff_vector(m, "hard", s, h, scale, walk, k=2)
    assert torch.allclose(vt, e * scale / rms(e), atol=1e-5) and vt.requires_grad
    try:
        handoff_vector(m, "mixed", s, h, scale)
        raise AssertionError("an unknown handoff was accepted")
    except ValueError:
        pass


def test_frozen_hard_fits_and_walks():
    """A small model trained with the hard handoff (teacher forcing, walk_loss) on one batch walks
    at inference (its own argmax handed over): every current node right through iteration d + 1,
    the answer right at n = d + 1, held by the self-loop after."""
    from looped_lm.extrap.grid import accuracy_by_n
    torch.manual_seed(4)
    data = ExtrapData(edges=16, num_targets=4, num_queries=2, self_loops=True)
    b = eval_set(data, 2, 8)
    m = LoopedLM(tiny_cfg(width=64, head_dim=32, mlp_hidden=128))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for step in range(300):
        loss, ok, _ = walk_loss(m, b, 3 + step % 3, False, 0.5, "hard")
        opt.zero_grad()
        loss.backward()
        opt.step()
    r = accuracy_by_n(m, b, 6, "cpu", False, frozen="hard")
    assert loss.item() < 0.05 and r["walk"][:3] == [1.0, 1.0, 1.0] and r["first"][2:] == [1.0] * 4, (loss, r)
    tf = accuracy_by_n(m, b, 6, "cpu", False, frozen="hard", teacher=True)
    assert tf["walk"] == [1.0] * 6, tf
    # without teacher forcing the loss is the one of the forward on its own argmax
    from looped_lm.extrap.frozen import frozen_readout
    from looped_lm.extrap.data import attention_mask as amask
    own, _, part = walk_loss(m, b, 4, False, 0.5, "hard", teacher_forcing=False)
    terms = []
    frozen_readout(m, b["tokens"], b["pos"], 4, lambda k, h: terms.append(torch.nn.functional.cross_entropy(
        m.head(h).float().flatten(0, 1), b["walk"][:, :, min(k - 1, b["walk"].shape[-1] - 1)].flatten())),
        amask(b["tokens"], False), "hard")
    assert torch.allclose(part["walk"], torch.stack(terms).mean(), atol=1e-5)


def test_soft_diag_categories():
    """soft_diag's node categories on a hand-made path a_0 ... a_3 and target list: the current node,
    the previous and next path nodes, the other path nodes, the other listed targets (the true target
    counted as a path node), everything else off the path; holding (k > d + 1) has no next node."""
    from looped_lm.extrap.soft_diag import CATEGORIES, categories
    walk0 = torch.tensor([[10, 11, 12, 13, 13, 13]])
    targets = torch.tensor([[20, 13, 21]])
    col = torch.arange(30)
    name = lambda cat, i: CATEGORIES[int(cat[0, i])]
    c = categories(walk0, targets, 3, 1, col, 30)
    assert [name(c, i) for i in (10, 11, 12, 13, 20, 21, 5)] == \
        ["current", "next", "other_path", "other_path", "other_target", "other_target", "off_path"]
    c = categories(walk0, targets, 3, 3, col, 30)
    assert [name(c, i) for i in (10, 11, 12, 13)] == ["other_path", "previous", "current", "next"]
    c = categories(walk0, targets, 3, 6, col, 30)
    assert [name(c, i) for i in (10, 11, 12, 13, 20)] == ["other_path", "other_path", "previous", "current",
                                                          "other_target"]


def test_handoff_diag_categories_and_inject_perm():
    """handoff_diag.categorize takes the first matching candidate, then a listed target, then other.
    frozen_readout's inject_perm: the identity changes nothing; another permutation leaves iteration
    1 alone and changes later iterations, with the same context and handoff."""
    from looped_lm.extrap.frozen import frozen_readout
    from looped_lm.extrap.handoff_diag import categorize
    pred = torch.tensor([5, 6, 7, 8, 9])
    cands = [torch.tensor([5, 6, 0, 0, 0]), torch.tensor([5, 0, 7, 0, 0])]
    targets = torch.tensor([[8, 1]] * 5)
    assert categorize(pred, cands, targets).tolist() == [0, 0, 1, 2, 3]
    torch.manual_seed(5)
    m = LoopedLM(tiny_cfg()).eval()
    b, mask = _frozen_batch(depth=2, size=3)
    outs = {}
    for name, perm in (("none", None), ("id", torch.arange(3)), ("roll", torch.tensor([1, 2, 0]))):
        hs = []
        frozen_readout(m, b["tokens"], b["pos"], 3, lambda k, h: hs.append(h), mask, "hard", b["walk"],
                       inject_perm=perm)
        outs[name] = hs
    assert all(torch.equal(a, c) for a, c in zip(outs["none"], outs["id"]))
    assert torch.equal(outs["none"][0], outs["roll"][0]) and not torch.allclose(outs["none"][1], outs["roll"][1])


def test_frozen_training_runs():
    """A tiny run of each handoff with frozen context, mask, self-loops, n_offset 1 and walk
    supervision: checks and grid through the frozen forward; the hard one's grid also has the
    per-step accuracy with the true node (walk_tf) and the hop products (the hold step apart). The
    hard one on its own argmax (teacher_forcing false) trains too. soft_diag reads the soft run: the
    argmax handoff's grid and the soft distribution by node category (summing to 1). handoff_diag
    reads the hard run: with its own injection the successor's fraction is walk_tf; every row sums
    to 1, with the injection swapped too; a soft run is refused. Refused: soft
    or hard without frozen context, hard without walk supervision, teacher_forcing false but for the
    hard handoff, frozen context with chain of thought or truncated backpropagation; walk_diag
    refuses a frozen run, soft_diag a run that isn't soft."""
    import contextlib
    import io
    from looped_lm.extrap import walk_diag
    with tempfile.TemporaryDirectory() as d:
        base = dict(n_offset=1, self_loops=True, edge_isolation=True, walk_supervision=True, frozen_context=True)
        for h in ("latent", "soft", "hard"):
            res = train(run_cfg(d, run_name=h, handoff=h, **base), tiny_cfg())
            assert res["status"] == "completed" and "grid_summary" in res, (h, res)
            g = json.load(open(os.path.join(d, h, "grid.json")))
            assert g["frozen_handoff"] == h and ("walk_tf" in g) == (h == "hard")
            rows = [json.loads(l) for l in open(os.path.join(d, h, "metrics.jsonl"))]
            assert any("check/walk" in r for r in rows) and any("train/loss_walk" in r for r in rows)
        res = train(run_cfg(d, run_name="answer_only", handoff="soft", frozen_context=True, n_offset=1,
                            self_loops=True, grid=False), tiny_cfg())  # answer_loss through the frozen forward
        assert res["status"] == "completed"
        g = json.load(open(os.path.join(d, "hard", "grid.json")))
        hp = g["summary"]["hop_products"]
        assert set(hp) == set(g["first"]) and hp["1"]["acc_at_d_plus_1"] == g["first"]["1"][1]
        tf2 = g["walk_tf"]["2"]
        assert abs(hp["2"]["product_to_d_plus_1"] - tf2[0] * tf2[1] * tf2[2]) < 1e-9
        assert abs(hp["2"]["hold_mean"] - sum(tf2[3:]) / len(tf2[3:])) < 1e-9 and hp["2"]["hold_min"] == min(tf2[3:])
        res = train(run_cfg(d, run_name="hard_own", handoff="hard", teacher_forcing=False, **base), tiny_cfg())
        assert res["status"] == "completed" and "walk_tf" in json.load(open(os.path.join(d, "hard_own", "grid.json")))
        from looped_lm.extrap import soft_diag
        sd_out = os.path.join(d, "soft_diag.json")
        with contextlib.redirect_stdout(io.StringIO()) as sd_log:
            soft_diag.main([os.path.join(d, "soft"), "--samples", "6", "--device", "cpu", "--out", sd_out])
        r = json.load(open(sd_out))["runs"][0]
        dist = r["soft_distribution"]
        assert r["categories"][0] == "current" and set(dist) == set(r["argmax"]["first"])
        for key, x in dist.items():
            assert len(x["all"]) == r["n_max"] and all(abs(sum(m) - 1) < 1e-4 for m in x["all"])
        assert "walk_tf" in r["argmax"] and "soft distribution" in sd_log.getvalue()
        try:
            soft_diag.main([os.path.join(d, "hard"), "--samples", "6", "--device", "cpu", "--out", sd_out])
            raise AssertionError("soft_diag accepted a hard run")
        except ValueError:
            pass
        from looped_lm.extrap import handoff_diag
        hd_out = os.path.join(d, "handoff_diag.json")
        with contextlib.redirect_stdout(io.StringIO()) as hd_log:
            handoff_diag.main([os.path.join(d, "hard"), "--samples", "8", "--device", "cpu", "--out", hd_out])
        r, g = json.load(open(hd_out))["runs"][0], json.load(open(os.path.join(d, "hard", "grid.json")))
        for key in r["own"]:
            for cond in ("own", "swapped"):
                assert all(abs(sum(row) - 1) < 1e-9 for row in r[cond][key][1:]) and sum(r[cond][key][0]) == 0
            # own injection, the true node handed over: the successor's fraction is the grid's walk_tf
            assert all(abs(row[0] - tf) < 1e-9 for row, tf in zip(r["own"][key][1:], g["walk_tf"][key][1:]))
        assert "(2) the injection of another sample" in hd_log.getvalue()
        try:
            handoff_diag.main([os.path.join(d, "soft"), "--samples", "4", "--device", "cpu", "--out", hd_out])
            raise AssertionError("handoff_diag accepted a soft run")
        except ValueError:
            pass
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ex_grid.print_report(os.path.join(d, "hard"), 0.9, True)
        assert "product of the per-step accuracies" in out.getvalue() and "per-step accuracy" in out.getvalue()
        bad = [dict(handoff="soft"), dict(handoff="hard", frozen_context=True),
               dict(answer_format="path_sep", frozen_context=True),
               dict(frozen_context=True, bptt="truncated:1"), dict(handoff="other", frozen_context=True),
               dict(teacher_forcing=False, handoff="soft", frozen_context=True, walk_supervision=True),
               dict(teacher_forcing=False)]
        for kw in bad:
            try:
                train(run_cfg(d, run_name="bad", **kw), tiny_cfg())
                raise AssertionError(f"{kw} was accepted")
            except ValueError:
                pass
        try:
            walk_diag.analyze(os.path.join(d, "latent"), "latest", 2, 4, 4, 4, torch.device("cpu"))
            raise AssertionError("walk_diag accepted a frozen run")
        except ValueError as e:
            assert "frozen" in str(e)


def test_cost_harness():
    """The latent side's prompt cut after the first "?" gives the grid's first-query state (with and
    without the mask); cost.main measures a tiny latent run and a tiny chain-of-thought run on CPU
    and writes every field, with the serial layers of each side."""
    from looped_lm.extrap import cost
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg()).eval()
    s = eval_set(ExtrapData(edges=32), 2, 4)
    rows = torch.arange(4)
    for iso in (False, True):
        full = m(s["tokens"], attn_mask=attention_mask(s["tokens"], iso), n_loops=3)[rows, s["pos"][:, 0]]
        x = cost.prompts_of(s)
        cut = m(x, attn_mask=attention_mask(x, iso), n_loops=3)[:, -1]
        assert torch.allclose(full, cut, atol=1e-5)
    with tempfile.TemporaryDirectory() as d:
        train(run_cfg(d, run_name="lat", grid=False), tiny_cfg())
        train(run_cfg(d, run_name="cot", answer_format="path_sep"), tiny_cfg())
        out = os.path.join(d, "cost.json")
        cost.main(["--latent", os.path.join(d, "lat"), "--cot", os.path.join(d, "cot"), "--out", out,
                   "--depth_max", "2", "--samples", "8", "--n_max", "4", "--latency_queries", "2", "--warmup", "1",
                   "--batches", "4", "--throughput_reps", "1", "--flop_queries", "1", "--device", "cpu",
                   "--threshold", "0"])
        r = json.load(open(out))
        lat, ct = r["latent"][0], r["cot"][0]
        assert lat["n_all"] == 1 and lat["n_start"] == {"1": 1, "2": 1} and len(lat["acc"]["2"]) == 4
        for setting in ("single", "oracle"):
            row = lat[setting]["2"]
            assert row["serial_layers"] == 4 and row["flops"] > 0 and row["kv_bytes_kept"] == 0
            assert row["throughput"]["4"]["queries_per_s"] > 0 and row["latency_ms"]["queries"] == 2
        for setting in ("self_stop", "oracle"):
            c2 = ct[setting]["2"]
            assert c2["serial_layers"] == 4 * c2["passes"] and c2["kv_bytes_kept"] > 0 and c2["flops"] > 0
            assert set(ct["slopes"][setting]) == {"serial_layers", "latency_ms", "flops"}
        assert lat["slopes"]["single"]["serial_layers"] == 0 and lat["slopes"]["oracle"]["serial_layers"] == 0
        assert r["device"] == "cpu" and r["complete"] is True
        small = ["--depth_max", "2", "--samples", "8", "--n_max", "4", "--latency_queries", "2", "--warmup", "1",
                 "--batches", "4", "--throughput_reps", "1", "--flop_queries", "1", "--device", "cpu"]
        # a missing checkpoint: refused before anything is measured or written
        out2 = os.path.join(d, "cost2.json")
        try:
            cost.main(["--latent", os.path.join(d, "lat"), "--cot", os.path.join(d, "nope"), "--out", out2] + small)
            raise AssertionError("a missing checkpoint was accepted")
        except SystemExit as e:
            assert "nope" in str(e) and not os.path.exists(out2)
        # a later failure (a direct-answer run given as chain of thought) keeps the finished latent model
        try:
            cost.main(["--latent", os.path.join(d, "lat"), "--cot", os.path.join(d, "lat"), "--out", out2] + small)
            raise AssertionError("a direct-answer run was measured as chain of thought")
        except ValueError:
            pass
        r2 = json.load(open(out2))
        assert r2["complete"] is False and len(r2["latent"]) == 1 and r2["cot"] == []
    rows = {"1": {"serial_layers": 6, "flops": 6e9, "latency_ms": {"median": 2.0}},
            "4": {"serial_layers": 12, "flops": 12.3e9, "latency_ms": {"median": 3.5}}}
    s = cost.slopes(rows, 1, 4)
    assert s["serial_layers"] == 2 and abs(s["flops"] - 2.1e9) < 1 and s["latency_ms"] == 0.5
    assert cost.slopes({"1": {"n": None}}, 1, 4)["serial_layers"] is None


B2 = dict(branching=2, dead_end_shorter=True, dead_end_terminals=True, self_loops=True)


def test_branching2_generator_and_checker():
    """Branching 2 with dead ends shorter than the path, each ending in "> ⊥" (README "Branching
    2"): at every depth 1-8 the same 438 tokens with 136 edges; per query (d >= 2) the target's
    branch of length d and a dead end of length 1 ... d - 1, its last node's only edge "> ⊥" (b = 1
    at d = 1); ⊥ never from a target or an inner node; branches in the order of their first edge;
    the checker accepts the samples and refuses a dead end as long as the path; dfs_dead writes
    the dead ends before the target's branch with "> ⊥ <bt>"; refused configs."""
    from looped_lm.dataset_generation.vocab import ARROW, BACKTRACK, DEAD_END
    data = ExtrapData(edges=136, **B2)
    assert data.max_depth() == 8 and data.vocab_size == DEAD_END + 1
    ells = {}
    for d in range(1, 9):
        task = data.task(d)
        for i in range(6):
            s = make_sample(task, 0, i, "debug")
            assert len(s) == 438 and s.num_edges == 136, (d, len(s))
            check_sample(s, "direct", num_edges=136, num_targets=8, target_self_loops=True,
                         dead_end_shorter=True, dead_end_terminals=True)
            p = parse(s.tokens)
            out = {}
            for u, v in p.edges:
                out.setdefault(u, []).append(v)
            pos = {e: k for k, e in enumerate(p.edges)}
            for q in s.queries:
                br, tb = q["branches"], q["target_branch"]
                assert len(br) == (2 if d >= 2 else 1) and br[tb] == list(q["path"]) and len(br[tb]) == d
                assert out[q["target"]] == [q["target"]]
                order = [pos[(q["source"], b[0])] for b in br]
                assert order == sorted(order)
                for k, b in enumerate(br):
                    if k != tb:
                        assert 1 <= len(b) <= d - 1 and out[b[-1]] == [DEAD_END]
                        assert all(out[u] == [v] for u, v in zip(b, b[1:]))
                        ells.setdefault(d, set()).add(len(b))
    assert all(ells[d] == set(range(1, d)) for d in (2, 3, 4)), ells
    # refused: branches of equal length (b = 2 without dead_end_shorter), dead ends without "> ⊥"
    for kw, check in ((dict(branching=2), dict(dead_end_shorter=True)),
                      (dict(branching=2, dead_end_shorter=True), dict(dead_end_terminals=True))):
        s = make_sample(TaskConfig.from_dict(dict(BASE, depth=3, **kw)), 0, 0, "debug")
        try:
            check_sample(s, "direct", **check)
            raise AssertionError(f"{kw} accepted as {check}")
        except CheckError:
            pass
    dfs = ExtrapData(edges=136, answer_format="dfs_dead", **B2)
    for d in (1, 3):
        for i in range(6):
            s = make_sample(dfs.task(d), 0, i, "debug")
            check_sample(s, "dfs_dead", target_self_loops=True, dead_end_shorter=True, dead_end_terminals=True)
            q = s.queries[0]
            want = []
            for k, b in enumerate(q["branches"]):
                want += [x for u in b for x in (ARROW, u)][1:]
                if k == q["target_branch"]:
                    break
                want += [ARROW, DEAD_END, BACKTRACK]
            assert list(s.tokens[q["answer_start"]:q["answer_end"]]) == want
    for bad in (dict(BASE, depth=3, branching=2, dead_end_shorter=True, uniform_shape=False),
                dict(BASE, depth=3, branching=2, dead_end_terminals=True, terminal_edges=True),
                dict(BASE, depth=3, branching=2, answer_format="dfs_dead")):
        try:
            TaskConfig.from_dict(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    assert "dead_end_shorter" not in TaskConfig.from_dict(dict(BASE, depth=2)).to_dict()


def test_frontier_and_target_isolation():
    """frontier [B, Q, P, F]: x at k = 0, then the path node in slot 0 (the target from k = d on)
    and the dead end's k-th node in slot 1 while k <= ell, -1 after; ⊥ never in it. The "targets"
    mask: as the edge mask, except that the target list sees BOS and itself only."""
    from looped_lm.dataset_generation.vocab import DEAD_END
    data = ExtrapData(edges=136, **B2)
    b = eval_set(data, 4, 16)
    f, ell, walk = b["frontier"], b["ell"], b["walk"]
    assert f.shape[:3] == walk.shape and f.shape[-1] == 2 and not (f == DEAD_END).any()
    assert torch.equal(f[..., 0], walk)
    for i in range(16):
        for j in range(f.shape[1]):
            e = int(ell[i, j])
            assert 1 <= e <= 3
            assert (f[i, j, 1:e + 1, 1] >= 0).all() and (f[i, j, e + 1:, 1] == -1).all() and f[i, j, 0, 1] == -1
    tok = b["tokens"]
    m1, m2 = attention_mask(tok, True), attention_mask(tok, "targets")
    t0 = int((tok[0] == TARGETS).nonzero()[0])
    from looped_lm.dataset_generation.vocab import QUERY
    q0 = int((tok[0] == QUERY).nonzero()[0])
    rows = torch.zeros(tok.shape[1], dtype=torch.bool)
    rows[t0:q0] = True
    assert torch.equal(m1[:, :, ~rows], m2[:, :, ~rows])
    assert not m2[0, 0, t0:q0, 1:t0].any() and m1[0, 0, t0:q0, 1:t0].all()
    assert m2[0, 0, t0:q0, 0].all() and torch.equal(m2[0, 0, t0:q0, t0:q0], m1[0, 0, t0:q0, t0:q0])


def test_frontier_teacher_loss_and_settings():
    """The soft handoff's frontier teacher: the even mix of F_{k-1}'s embeddings (-1 slots left out),
    at the RMS of s_1, with a gradient into the embedding. walk_target frontier: the per-iteration
    term is the cross-entropy against the uniform labels over F_{k-1}, the floor of its entropy
    (log 2 while a dead end is open); the loss backpropagates. Refused settings."""
    from looped_lm.extrap.frozen import handoff_vector, rms
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg(vocab_size=ExtrapData(**B2).vocab_size))
    data = ExtrapData(edges=72, num_targets=8, **B2)
    b = eval_set(data, 3, 4)
    s, h = torch.randn(4, b["pos"].shape[1], 32), torch.randn(4, b["pos"].shape[1], 32)
    scale = rms(s)
    for k in (1, 2, 4):
        f = b["frontier"][:, :, min(k - 1, b["frontier"].shape[2] - 1)]
        e = torch.stack([torch.stack([m.embed(r[r >= 0]).mean(0) for r in fq]) for fq in f])
        v = handoff_vector(m, "soft", s, h, scale, b["frontier"], k=k)
        assert torch.allclose(v, e * scale / rms(e), atol=1e-5)
    assert torch.autograd.grad(v.sum(), m.embed.weight)[0].abs().sum() > 0
    loss, ok, part = walk_loss(m, b, 4, "targets", 0.5, "soft", walk_target="frontier")
    loss.backward()
    assert torch.isfinite(loss) and m.core[0].attn.qkv_proj.weight.grad.abs().sum() > 0
    from looped_lm.extrap.frozen import frozen_readout
    logs = []
    with torch.no_grad():
        frozen_readout(m, b["tokens"], b["pos"], 4, lambda k, h: logs.append(m.head(h).float()),
                       attention_mask(b["tokens"], "targets"), "soft", b["frontier"])
    terms = []
    for k, lg in enumerate(logs, 1):
        f, lp = b["frontier"][:, :, min(k - 1, 3)], lg.log_softmax(-1)
        terms.append(torch.stack([-lp[i, j, f[i, j][f[i, j] >= 0]].mean()
                                  for i in range(f.shape[0]) for j in range(f.shape[1])]).mean())
    assert torch.allclose(part["walk"], torch.stack(terms).mean(), atol=1e-4), (part, terms)
    ExtrapTrainConfig(walk_supervision=True, n_offset=1, walk_target="frontier", frozen_context=True,
                      handoff="soft", edge_isolation=True, isolate_targets=True, **B2).check_walk()
    for kw in (dict(walk_target="frontier"), dict(walk_target="nodes", walk_supervision=True, n_offset=1),
               dict(isolate_targets=True), dict(walk_supervision=True, n_offset=1, branching=2)):
        try:
            ExtrapTrainConfig(**kw).check_walk()
            raise AssertionError(f"accepted {kw}")
        except ValueError:
            pass
    for kw in (dict(handoff="hard"), dict(handoff="soft", teacher_forcing=False), dict(handoff="latent")):
        try:
            ExtrapTrainConfig(walk_supervision=True, n_offset=1, walk_target="frontier", frozen_context=True,
                              **B2, **kw).check_frozen()
            raise AssertionError(f"accepted {kw}")
        except ValueError:
            pass


def test_dfs_dead_trace_decode_and_fit():
    """dfs_dead chain of thought with the "targets" mask: decode_trace with and without the cache
    agree; a small model fitted to one batch writes every trace exactly (dead end, ⊥, backtrack,
    path, end), answers right, and its tokens per answer equal the data's (2d if the target's
    branch comes first, 2d + 2 ell + 2 if the dead end does)."""
    from looped_lm.extrap.cot import cot_loss, decode_trace, trace_accuracy, trace_budget
    torch.manual_seed(0)
    data = ExtrapData(edges=56, num_targets=8, num_queries=2, answer_format="dfs_dead", **B2)
    b = eval_set(data, 3, 8)
    P = int(b["pos"][0, 0]) + 1
    prompts = b["tokens"][:, :P]
    m0 = LoopedLM(tiny_cfg(n_loops=1, vocab_size=data.vocab_size)).eval()
    r1, r2 = (decode_trace(m0, prompts, 9, isolate="targets", cache=c) for c in (True, False))
    assert all(torch.equal(r1[k], r2[k]) for k in ("tokens", "length", "answer")) and r1["passes"] == r2["passes"]
    m = LoopedLM(tiny_cfg(width=64, head_dim=32, mlp_hidden=128, n_loops=1, vocab_size=data.vocab_size))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(400):
        loss, _ = cot_loss(m, b, "targets")
        opt.zero_grad()
        loss.backward()
        opt.step()
    a = trace_accuracy(m, b, "cpu", False, trace_budget(3), isolate="targets")
    assert a["acc"] == a["exact"] == a["ended"] == 1.0 and a["mean_tokens"] == a["ref_tokens"], (loss, a)
    assert set(a["by_ell"]) <= {"1", "2"} and sum(x["samples"] for x in a["by_ell"].values()) == 8
    assert 6 <= a["ref_tokens"] <= 12  # 2d = 6 (target's branch first) ... 2d + 2 ell + 2 = 12 (ell 2 first)

def test_branching2_runs_and_grids():
    """Tiny branching-2 runs of the three conditions (README "Branching 2"), each from a branching-1
    checkpoint whose embedding grows by the ⊥ row (log line; the old rows copied): H-TF and S-TF
    write the grid with the branch table (first hop by ell, accuracy given the first hop, the
    frontier mass), CoT dfs_dead the trace grid (answer, exact, tokens, 2d + ell + 1)."""
    import contextlib
    import io
    base = dict(edges=72, stages="1,2,3", grid_depth_max=4, n_offset=1, edge_isolation=True, isolate_targets=True,
                **B2)
    runs = {"htf": dict(walk_supervision=True, frozen_context=True, handoff="hard"),
            "stf": dict(walk_supervision=True, frozen_context=True, handoff="soft", walk_target="frontier"),
            "cot": dict(answer_format="dfs_dead")}
    with tempfile.TemporaryDirectory() as d:
        assert train(run_cfg(d, run_name="b1", grid=False, self_loops=True), tiny_cfg(), stop_after=1) == \
            {"interrupted_at": 1}
        ckpt = os.path.join(d, "b1", "ckpt_latest.pt")
        w0 = torch.load(ckpt, weights_only=False)["model"]["embed.weight"]
        for name, kw in runs.items():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                res = train(run_cfg(d, run_name=name, init_from=ckpt, **base, **kw), tiny_cfg())
            assert res["status"] == "completed", (name, res)
            assert "1 new embedding row(s)" in out.getvalue(), out.getvalue()[:400]
            rd = os.path.join(d, name)
            model, t, data, _ = ex_grid.load_run(rd)
            assert model.config.vocab_size == w0.shape[0] + 1 and data.dead_end_terminals
            w = torch.load(os.path.join(rd, "ckpt_latest.pt"), weights_only=False)["model"]["embed.weight"]
            assert w.shape[0] == w0.shape[0] + 1
            g = json.load(open(os.path.join(rd, "grid.json")))
            if name == "cot":
                r = g["per_depth"]["3"]
                assert g["kind"] == "trace" and {"acc", "exact", "mean_tokens", "ref_tokens", "expected_tokens",
                                                 "by_ell"} <= set(r)
            else:
                br = g["branch"]["3"]
                assert {"first_hop", "first_hop_by_ell", "acc_given_first_hop", "frontier_mass"} <= set(br)
                assert set(br["first_hop_by_ell"]) <= {"1", "2"} and len(br["frontier_mass"]) == g["n_max"]
                sm = g["summary"]["branch"]
                assert set(sm) == {"2", "3", "4"} and {"guessing_baseline", "frontier_mass_min"} <= set(sm["3"])
            with contextlib.redirect_stdout(io.StringIO()) as rep:
                ex_grid.print_report(rd, 0.9, False)
            assert ("first hop" in rep.getvalue()) == (name != "cot")


def test_branch_audit_lookahead():
    """The branch-point audit: j-hop lookahead (pick the child not reaching ⊥ within j hops) is
    right for every dead end of ell <= j and at chance for longer ones; the other heuristics are
    near chance and not flagged."""
    from looped_lm.extrap.audit import BRANCH_HEURISTICS, branch_audit
    data = ExtrapData(edges=136, **B2)
    r = branch_audit(data.task(5), 150, 4.0)
    assert r["lookahead_3"]["by_ell"]["3"] == 1.0 and r["lookahead_1"]["by_ell"]["1"] == 1.0
    assert 0.3 < r["lookahead_1"]["by_ell"]["4"] < 0.7 and r["lookahead_3"]["accuracy"] < 1.0
    assert all(not r[h]["flag"] for h in BRANCH_HEURISTICS) and all(abs(r[h]["z"]) < 4 for h in BRANCH_HEURISTICS)


def test_snap_handoff_and_attention_probe():
    """frozen.py's diagnostics: the snapped soft handoff is the argmax node's embedding when no node
    reaches tau and the even mix of every node at tau 0, rescaled as the others; the probe's attention
    probabilities sum to 1, are 0 where masked, and times the values give the block's output; a
    forward with snap above 1 equals the hard handoff's on its own argmax."""
    from looped_lm.extrap.frozen import (_finish, _qkv, context_mask, frozen_readout, handoff_vector, node_ids,
                                         query_block, rms)
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg(vocab_size=ExtrapData(**B2).vocab_size)).eval()
    b = eval_set(ExtrapData(edges=72, num_targets=8, **B2), 3, 4)
    s, h = torch.randn(4, 4, 32), torch.randn(4, 4, 32)
    scale = rms(s)
    hard = handoff_vector(m, "hard", s, h, scale)
    assert torch.allclose(handoff_vector(m, "soft", s, h, scale, snap=1.01), hard, atol=1e-6)
    e = m.embed.weight[node_ids(m.config.vocab_size, "cpu")].mean(0).expand(4, 4, -1)
    assert torch.allclose(handoff_vector(m, "soft", s, h, scale, snap=0.0), e * scale / rms(e), atol=1e-5)
    mask = attention_mask(b["tokens"], "targets")
    with torch.no_grad():
        ref = frozen_readout(m, b["tokens"], b["pos"], 4, None, mask, "hard")
        probe = {"k": 3}
        out = frozen_readout(m, b["tokens"], b["pos"], 4, None, mask, "soft", snap=1.01, probe=probe)
        assert torch.allclose(out, ref, atol=1e-5) and len(probe["attn"]) == 3
        B, S = b["tokens"].shape
        assert probe["attn"][0].shape == (B, 2, 4, S + 4)
        qpos = b["pos"][0]
        ctx = context_mask(B, S, qpos, mask)
        block, xq = m.core[0], torch.randn(B, 4, 32)
        kv = (torch.randn(B, 2, S, 16), torch.randn(B, 2, S, 16))
        cos, sin = m.inputs(b["tokens"])[1:]
        probs = []
        y = query_block(block, xq, cos[qpos], sin[qpos], kv, ctx, probs)
        p = probs[0]
        allowed = torch.cat([ctx, torch.eye(4, dtype=torch.bool).expand(B, 1, 4, 4)], -1)
        assert torch.allclose(p.sum(-1), torch.ones(B, 2, 4)) and (p[~allowed.expand_as(p)] == 0).all()
        v = _qkv(block, xq, cos[qpos], sin[qpos])[2]
        assert torch.allclose(_finish(block, xq, p @ torch.cat([kv[1], v], 2)), y, atol=1e-5)
    try:
        frozen_readout(m, b["tokens"], b["pos"], 2, None, mask, "soft", b["frontier"], snap=0.2)
        raise AssertionError("snap with a teacher was accepted")
    except ValueError:
        pass


def test_branch_diag():
    """branch_diag.py: the categories on a hand-made path and dead end; the edge of a source; on a tiny
    S-TF run, the own handoff's accuracy equals the grid's, the oracle at d = 1 equals the hard
    handoff with the true node, every handoff's categories sum to 1 at every k, the snapped support's
    agreement is a fraction, the attention bins count every sample of d >= 2; on a tiny path_sep run
    the endings and the accuracy sum to 1; the report prints; refused runs."""
    import contextlib
    import io
    from looped_lm.dataset_generation.vocab import ARROW, DEAD_END
    from looped_lm.extrap import branch_diag as bd
    cols, col = bd.columns(ExtrapData(**B2).vocab_size, "cpu")
    x, a1, a2, a3, b1, b2, t2, z = 20, 21, 22, 23, 24, 25, 26, 27
    walk0, dead = torch.tensor([[x, a1, a2, a3]]), torch.tensor([[-1, b1, b2, -1]])
    want = {1: dict(path=[x], component=[a1, a2, a3, b1, b2]),
            2: dict(path=[a1], dead_end=[b1], previous=[x], component=[a2, a3, b2]),
            3: dict(path=[a2], dead_end=[b2], previous=[a1, b1], component=[x, a3]),
            4: dict(path=[a3], previous=[a2, b2], component=[x, a1, b1]),
            6: dict(path=[a3], previous=[a2, b2], component=[x, a1, b1])}
    for k, w in want.items():
        c = bd.categories(walk0, dead, torch.tensor([[a3, t2]]), 3, k, col, len(cols))[0]
        name = lambda tok: bd.CATEGORIES[int(c[col[tok]])]  # noqa: E731
        for cat, toks in w.items():
            assert all(name(t) == cat for t in toks), (k, cat, [name(t) for t in toks])
        assert name(t2) == "other_target" and name(z) == "off" and name(DEAD_END) == "bot"
    data = ExtrapData(edges=72, num_targets=8, **B2)
    s = eval_set(data, 3, 8)
    src = s["frontier"][:, 0, 1, 1]
    at = bd.edge_source_pos(s["tokens"], src)
    assert torch.equal(s["tokens"][torch.arange(8), at], src) and (s["tokens"][torch.arange(8), at + 1] == ARROW).all()
    base = dict(edges=72, stages="1,2,3", grid_depth_max=4, n_offset=1, edge_isolation=True, isolate_targets=True,
                walk_supervision=True, frozen_context=True, handoff="soft", walk_target="frontier", **B2)
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            train(run_cfg(d, run_name="stf", **base), tiny_cfg(vocab_size=data.vocab_size))
            train(run_cfg(d, run_name="cot", answer_format="path_sep"), tiny_cfg())
            train(run_cfg(d, run_name="htf", **dict(base, handoff="hard", walk_target="path")),
                  tiny_cfg(vocab_size=data.vocab_size))
        stf, cot, out = os.path.join(d, "stf"), os.path.join(d, "cot"), os.path.join(d, "bd.json")
        with contextlib.redirect_stdout(io.StringIO()) as log:
            assert bd.main(["--stf", stf, "--cot", cot, "--h", stf, "--out", out, "--device", "cpu",
                            "--cot_depth_max", "3", "--samples", "16"]) == 0
        assert "(3) attention" in log.getvalue() and "past_target" in log.getvalue()
        res = json.load(open(out))
        assert res["complete"] and [r["kind"] for r in res["runs"]] == ["stf", "cot"]
        r = res["runs"][0]
        assert set(r["handoffs"]) == {"own", "oracle", "snap 0.1", "snap 0.2", "snap 0.3"}
        model, t, _, _ = ex_grid.load_run(stf)
        for dd in r["depths"]:
            es = eval_set(data, dd, 16)
            own = ex_grid.accuracy_by_n(model, es, r["n_max"], "cpu", False, isolate="targets", frozen="soft")
            assert r["handoffs"]["own"][str(dd)]["first"] == own["first"], dd
            for key, h in r["handoffs"].items():
                assert all(abs(sum(m) - 1) < 1e-6 for m in h[str(dd)]["mass"]), (key, dd)
                if key.startswith("snap"):
                    assert all(0 <= e <= 1 for e in h[str(dd)]["support_eq"])
        tf = ex_grid.accuracy_by_n(model, eval_set(data, 1, 16), r["n_max"], "cpu", False, isolate="targets",
                                   frozen="hard", teacher=True)["first"]
        assert all(abs(a - b) < 1e-9 for a, b in zip(r["handoffs"]["oracle"]["1"]["first"], tf))
        a = r["attention"]
        assert a["layers"] == ["core 0", "core 1", "coda 0"]
        assert a["groups"]["all"]["samples"] == 16 * (len(r["depths"]) - 1) == sum(x["n"] for x in a["groups"]["all"]["bins"])
        assert a["groups"]["ell1"]["samples"] + a["groups"]["ell2+"]["samples"] == a["groups"]["all"]["samples"]
        c = res["runs"][1]
        for dd, x in c["per_depth"].items():
            assert abs(x["acc"] + sum(x["endings"].values()) - 1) < 1e-9, (dd, x)
        assert set(res["h"][stf]) == {"1", "2", "3", "4"}
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            bd.main(["--out", out, "--report"])
        assert "(4) own handoff" in rep.getvalue() and "H (b = 1" in rep.getvalue()
        for bad, kw in ((os.path.join(d, "htf"), "stf"), (stf, "cot")):
            try:
                (bd.diagnose_stf(bad, "cpu", [0.2]) if kw == "stf" else bd.diagnose_cot(bad, "cpu", 3))
                raise AssertionError(f"{bad} accepted as {kw}")
            except ValueError:
                pass


def test_eval_snap_resumed_run():
    """--eval_snap: an S-TF run started from another's weights (stages 2, 3) checks with the snapped
    handoff (log line); its grid is the snapped one, equal to branch_diag's snapped read, with the
    support's agreement per k, and keeps the own handoff's (equal to branch_diag's own); the report
    prints both; eval_snap refused without the soft handoff and outside [0, 1]."""
    import contextlib
    import io
    from looped_lm.extrap import branch_diag as bd
    data = ExtrapData(edges=72, num_targets=8, **B2)
    base = dict(edges=72, grid_depth_max=4, n_offset=1, edge_isolation=True, isolate_targets=True,
                walk_supervision=True, frozen_context=True, handoff="soft", walk_target="frontier", **B2)
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            train(run_cfg(d, run_name="stf", stages="1,2", grid=False, **base), tiny_cfg(vocab_size=data.vocab_size))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = train(run_cfg(d, run_name="snap", stages="2,3", eval_snap=0.1,
                                init_from=os.path.join(d, "stf", "ckpt_latest.pt"), **base),
                        tiny_cfg(vocab_size=data.vocab_size))
        assert res["status"] == "completed" and "snap 0.1): check" in out.getvalue(), out.getvalue()[:500]
        g = json.load(open(os.path.join(d, "snap", "grid.json")))
        assert g["eval_snap"] == 0.1 and set(g["own"]) == {"first", "walk", "branch"}
        b = g["branch"]["3"]
        assert len(b["support_eq"]) == g["n_max"] and all(0 <= x <= 1 for x in b["support_eq"])
        model, t, _, _ = ex_grid.load_run(os.path.join(d, "snap"))
        s3 = eval_set(data, 3, 8)
        r = bd.read_set(model, s3, 3, g["n_max"], "cpu", False, 8, "targets", "snap", 0.1)
        assert r["first"] == g["first"]["3"] and r["support_eq"] == b["support_eq"]
        assert bd.read_set(model, s3, 3, g["n_max"], "cpu", False, 8, "targets")["first"] == g["own"]["first"]["3"]
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            ex_grid.print_report(os.path.join(d, "snap"), 0.9, False)
        assert "snapped handoff (tau = 0.1)" in rep.getvalue()
        assert "frontier (the snapped handoff, tau = 0.1;" in rep.getvalue()
        assert "own forward" not in rep.getvalue()
    for kw in (dict(eval_snap=0.1, handoff="hard", walk_supervision=True, n_offset=1, frozen_context=True),
               dict(eval_snap=0.1), dict(eval_snap=1.5, handoff="soft", frozen_context=True)):
        try:
            ExtrapTrainConfig(**kw).check_frozen()
            raise AssertionError(f"accepted {kw}")
        except ValueError:
            pass


def _halt_reference(model, s, d, n_max, n_fixed, tau, num_targets, isolate):
    """halt_diag's halting and path-node counts, from every iteration's decode kept whole, per sample."""
    from looped_lm.extrap.cot import listed_targets
    from looped_lm.extrap.frozen import frozen_readout, node_ids, snap_support
    ids = node_ids(model.config.vocab_size, "cpu")
    nodes, sups = [], []

    def readout(k, h):
        nodes.append(ids[model.head(h[:, 0]).float()[:, ids].argmax(-1)])
        if tau is not None:
            sups.append(snap_support(model, h[:, :1], tau)[:, 0])
    model.eval()
    with torch.no_grad():
        frozen_readout(model, s["tokens"], s["pos"], n_max, readout, attention_mask(s["tokens"], isolate),
                       "soft" if tau is not None else "hard", None, snap=tau)
    targets = listed_targets(s["tokens"], num_targets).tolist()
    S, t0 = len(s["tokens"]), s["target"][:, 0].tolist()
    c = dict(acc=0, stopped=0, stop_sum=0, wrong=0, never_wrong=0, fixed=0, oracle=0, kept_all=0)
    kept = [0] * (d + 1)
    for i in range(S):
        cur = []
        for k in range(n_max):
            if tau is None:
                cur.append(int(nodes[k][i]))
            else:
                on = ids[sups[k][i]].tolist()
                cur.append(on[0] if len(on) == 1 and on[0] in targets[i] else None)
        stop = next((k + 1 for k in range(1, n_max) if cur[k] is not None and cur[k] == cur[k - 1]), 0)
        ans = cur[stop - 1] if stop else int(nodes[-1][i])
        c["acc"] += ans == t0[i]
        c["stopped"] += stop > 0
        c["stop_sum"] += stop
        c["wrong"] += stop > 0 and ans != t0[i]
        c["never_wrong"] += stop == 0 and ans != t0[i]
        c["fixed"] += int(nodes[n_fixed - 1][i]) == t0[i]
        c["oracle"] += int(nodes[d][i]) == t0[i]
        if tau is not None:
            w = s["walk"][i, 0].tolist()
            has = [w[min(k, len(w) - 1)] in ids[sups[k][i]].tolist() for k in range(d + 1)]
            kept = [a + b for a, b in zip(kept, has)]
            c["kept_all"] += all(has)
    return c, [x / S for x in kept]


def test_halt_set_scripted():
    """halt_diag.halt_set on scripted decodes (d = 2, n to 6, fixed count 4; the readout's logits put
    the support's nodes far above the rest; fork_kids at x: the leaf and forking child, b1 / a1 in two
    samples and a1 / b1 in two): H stops right, on a wrong fixed point, never (wrong at
    n = 6), never (right at n = 6); the snapped handoff the same four cases, a wrong stop on another
    listed target and a never-stop on a repeated node that isn't listed; the path node kept and the
    support's agreement per k, pooled, their product and the joint rate, the tilt at k = 2 and the width
    test, by hand."""
    from types import SimpleNamespace
    from looped_lm.extrap import halt_diag as hd
    from looped_lm.extrap.frozen import node_ids
    V = ExtrapData(**B2).vocab_size
    x, a1, b1, t, t2, z = node_ids(V, "cpu")[:6].tolist()
    model = SimpleNamespace(head=torch.nn.Identity(), config=SimpleNamespace(vocab_size=V), training=False,
                            eval=lambda: None, train=lambda was: None)
    batch = dict(tokens=torch.tensor([[TARGETS, t, t2]] * 4), pos=torch.zeros(4, 1, dtype=torch.long),
                 target=torch.full((4, 1), t), walk=torch.tensor([[[x, a1, t]]] * 4),
                 frontier=torch.tensor([[[[x, -1], [a1, b1], [t, -1]]]] * 4),
                 forks=torch.tensor([[[True, False, False]]] * 4),
                 fork_kids=torch.tensor([[[[b1, a1], [-1, -1], [-1, -1]]]] * 2 + [[[[a1, b1], [-1, -1], [-1, -1]]]] * 2))
    scripts = {"h": [[x, a1, t, t, t, t], [x, a1, z, z, z, z], [x, a1, t, z, t, z], [x, a1, z, t, z, t]],
               "snap": [[[x], [a1, b1], [t], [t], [t], [t]], [[x], [b1], [t2], [t2], [t2], [t2]],
                        [[x], [a1], [t], [t, z], [t], [t, z]], [[x], [a1, b1], [z], [z], [z], [z]]]}

    def fake(kind):
        def run(model, tok, pos, n, readout, mask, handoff, teacher, snap=None):
            assert handoff == ("soft" if kind == "snap" else "hard") and (snap is not None) == (kind == "snap")
            for k in range(1, n + 1):
                h = torch.zeros(len(tok), 1, V)
                for i, sc in enumerate(scripts[kind]):
                    on = sc[k - 1] if kind == "snap" else [sc[k - 1]]
                    for j, node in enumerate(on):
                        h[i, 0, node] = 20.5 if j == 0 else 20.0  # the first listed is the argmax
                readout(k, h)
        return run
    keep = hd.frozen_readout
    try:
        hd.frozen_readout = fake("h")
        r = hd.halt_set(model, batch, 2, 6, 4, "cpu", False, 2, False)
        assert (r["acc"], r["stopped"], r["mean_stop"]) == (0.5, 0.5, 4.0), r
        assert (r["wrong_fixed_point"], r["never"], r["never_wrong"], r["never_right"]) == (0.25, 0.5, 0.25, 0.25)
        assert (r["acc_fixed"], r["acc_oracle"]) == (0.5, 0.5) and "path_kept" not in r
        hd.frozen_readout = fake("snap")
        r = hd.halt_set(model, batch, 2, 6, 4, "cpu", False, 2, False, tau=0.1)
        assert (r["acc"], r["stopped"], r["mean_stop"]) == (0.5, 0.5, 4.0), r
        assert (r["wrong_fixed_point"], r["never_wrong"], r["never_right"]) == (0.25, 0.25, 0.25)
        assert (r["acc_fixed"], r["acc_oracle"]) == (0.5, 0.5)
        assert r["path_kept"] == [1.0, 0.75, 0.5] and r["support_eq"] == [1.0, 0.5, 0.5] and r["open"] == [0, 4, 0]
        assert (r["path_kept_open"], r["support_eq_open"], r["path_kept_closed"], r["support_eq_closed"]) == \
            (0.75, 0.5, 0.75, 0.75)
        assert abs(r["path_kept_product"] - 0.375) < 1e-12 and r["path_kept_all"] == 0.5
        # hop types: k = 2 (fork at x, F_1 of 2 nodes): 4 kept at k = 1, 3 kept at k = 2; k = 3 (after the
        # fork at x, F_2 = {t}): 3 kept at k = 2, 2 of them kept at k = 3; nothing returned
        h = r["hops"]
        assert h["k2"]["of"][2] == 4 and h["k2"]["kept"][2] == 3 and sum(h["k2"]["of"]) == 4
        assert h["after"]["of"][1] == 3 and h["after"]["kept"][1] == 2 and sum(h["after"]["of"]) == 3
        assert sum(h["multi"]["of"]) == sum(h["one"]["of"]) == 0
        assert all(sum(v["returned"]) == 0 for v in h.values())
        sv = hd.survival(r | {"samples": 4})
        assert sv["k2"]["rate"] == 0.75 and abs(sv["after"]["rate"] - 2 / 3) < 1e-12 and sv["multi"]["rate"] is None
        # tilt at k = 2: path child forking (samples 0, 1: supports {a1, b1} and {b1}); path child the
        # leaf (2, 3: {a1} and {a1, b1}); the first listed at 20.5, the second at 20.0
        lo = 1 / (1 + math.exp(0.5))
        for side, (wl, wf, share) in (("path_fork", (1.5, 0.5, lo + 1)), ("path_leaf", (1.5, 0.5, 1 + (1 - lo)))):
            v = r["tilt"][side]
            assert v["n"] == 2 and abs(v["w_leaf"] - wl) < 1e-6 and abs(v["w_fork"] - wf) < 1e-6, (side, v)
            assert abs(v["share_leaf"] - share) < 1e-6
        rf = {"per_depth": {"2": r | {"samples": 4}}, "d_train": 2}
        # per k: the same counts at k = 2 (k2) and k = 3 (after); the path node's probability summed over the
        # hops counted: k = 2, a1 in {a1, b1} twice, alone once, absent once; k = 3, t alone twice, absent once
        assert h["k2"]["of_k"][2][2] == 4 and h["k2"]["kept_k"][2][2] == 3 and h["after"]["of_k"][3][1] == 3
        assert abs(h["k2"]["p_path_k"][2][2] - (2 * (1 - lo) + 1)) < 1e-4 and abs(h["k2"]["p_path"][2] - (2 * (1 - lo) + 1)) < 1e-4
        pc = hd.primary_cell(rf, d=2, k=3)
        assert set(pc) == {1} and pc[1][:2] == (2.0, 3.0) and abs(pc[1][2] - 2) < 1e-4 and hd.primary_cell(rf) == {}
        wt = hd.width_test(rf, 1, 2)
        assert wt["k2"] == {2: (3.0, 4.0)} and wt["all"] == {2: (3.0, 4.0)} and wt["after"] == {}
        hd.print_width_test(rf)
        hd.print_tilt(rf)
    finally:
        hd.frozen_readout = keep



def test_fork_tree_shapes():
    """fork_tree.py: per depth the outcomes' probabilities sum to 1; d <= 2 is a chain; every shape
    within its feasible set (forks at depths <= d - 3); the target at depth d, every dead leaf above
    it; frontier width <= 4; at every fork of the path the path's child and the other one fork
    (have two children) with the same probability, exactly; the most edges as counted."""
    from fractions import Fraction
    from looped_lm.dataset_generation import fork_tree as ft
    assert ft.feasible(2) == [] and ft.feasible(3) == ["S2"] and ft.feasible(4) == ["S2", "S3", "S4b"]
    for d in range(1, 9):
        o = ft.outcomes(d)
        assert sum(p for p, _ in o) == 1
        internal = {"path": Fraction(0), "other": Fraction(0)}
        for p, t in o:
            assert t.depth[t.target_leaf] == d and all(t.depth[l] < d for l in t.leaves if l != t.target_leaf)
            assert max(ft.frontier_widths(t, d)) <= 4 and ft.frontier_widths(t, d)[d] == 1
            forks = set(t.forks())
            assert all(t.depth[f] <= d - 3 for f in forks)
            kids = {}
            for i, par in enumerate(t.parents[1:], 1):
                kids.setdefault(par, []).append(i)
            route = [0] + t.chains()[t.leaves.index(t.target_leaf)]
            for j, u in enumerate(route[:-1]):
                if u in forks:
                    other = [c for c in kids[u] if c != route[j + 1]][0]
                    internal["path"] += p * (route[j + 1] in forks)
                    internal["other"] += p * (other in forks)
        assert internal["path"] == internal["other"], (d, internal)
        assert ft.max_edges(d, 1) == max(t.num_edges(1, True) for _, t in o)
    assert ft.max_edges(8, 1) == 30 and ft.outcomes(2)[0][1].shape is None


def test_fork_tree_samples():
    """Fork-tree samples (ExtrapData fork_tree): every sample at E = 248 edges; each query's edges from
    the prompt form its tree (in-degree 1, the routes as listed, "> ⊥" after every dead leaf and no
    other node, the target's self-loop); the frontier lists the nodes at each depth once, at most 4,
    the path's node first; forks marks the path nodes with two children; the dfs_dead answer is a
    depth-first walk of the tree in edge order ending at the target; refused configs."""
    from looped_lm.dataset_generation.checker import parse
    from looped_lm.dataset_generation.formats import dfs_dead_tree
    from looped_lm.dataset_generation.vocab import ARROW, BACKTRACK, DEAD_END
    base = dict(edges=248, num_targets=8, branching=2, self_loops=True, dead_end_shorter=True,
                dead_end_terminals=True, fork_tree=True)
    n_mixed = {d: 0 for d in (2, 3, 4, 6, 8)}
    for fmt in ("direct", "dfs_dead"):
        data = ExtrapData(answer_format=fmt, **base)
        assert data.max_depth() == 8
        for d in (2, 3, 4, 6, 8):
            ss = [make_sample(data.task(d), 3, i, "eval", stream=d) for i in range(6)]
            assert {s.num_edges for s in ss} == {248}
            b = encode(ss) if fmt == "direct" else None
            for i, s in enumerate(ss):
                p = parse(s.tokens)
                kids, bots = {}, set()
                for u, v in p.edges:
                    if v == DEAD_END:
                        bots.add(u)
                    elif u != v:
                        kids.setdefault(u, []).append(v)
                for j, q in enumerate(s.queries):
                    path, x = q["path"], q["source"]
                    assert len(path) == d and path[-1] in p.targets and (path[-1], path[-1]) in p.edges
                    nodes, depth, front = {x}, {x: 0}, [x]
                    while front:
                        nxt = []
                        for u in front:
                            for v in kids.get(u, []):
                                assert v not in nodes
                                nodes.add(v)
                                depth[v] = depth[u] + 1
                                nxt.append(v)
                        front = nxt
                    leaves = {u for u in nodes if u not in kids}
                    assert leaves - {path[-1]} == bots & nodes and path[-1] not in bots
                    assert sorted(map(tuple, q["branches"])) == sorted(
                        tuple(r) for r in ([depth_route(v, kids, x) for v in leaves]))
                    assert all(depth[u] < d for u in leaves if u != path[-1])
                    if b is not None:
                        f = b["frontier"][i, j]
                        for k in range(d + 1):
                            at = sorted(u for u in nodes if depth[u] == k)
                            row = [int(v) for v in f[k] if v >= 0]
                            assert sorted(row) == at and row[0] == ([x] + path)[k] and len(row) <= 4
                        forks = b["forks"][i, j]
                        assert [bool(forks[k]) for k in range(d)] == [len(kids.get(u, [])) == 2
                                                                       for u in [x] + path[:-1]]
                        fk = b["fork_kids"][i, j]
                        for k, u in enumerate([x] + path):
                            c = sorted(kids.get(u, []), key=lambda v: len(kids.get(v, [])))
                            mixed = len(c) == 2 and [len(kids.get(v, [])) for v in c] in ([0, 2], [1, 2])
                            assert fk[k].tolist() == (c if mixed else [-1, -1])
                            n_mixed[d] += mixed
                        route = [x] + path
                        sib = b["sibling"][i, j]
                        for k in range(1, d + 1):
                            other = [v for v in kids.get(route[k - 1], []) if v != route[k]]
                            assert int(sib[k]) == (other[0] if other else -1), (k, other, sib)
                        assert int(sib[0]) == -1
                    else:
                        ans = [int(t) for t in s.tokens[q["answer_start"]:q["answer_end"]]]
                        pos = {e: k for k, e in enumerate(p.edges)}
                        order = {u: sorted(vs, key=lambda v, u=u: pos[(u, v)]) for u, vs in kids.items() if u in nodes}
                        assert ans == dfs_dead_tree(order, x, path[-1])[0]
                        assert ans[-1] == path[-1] and ans.count(BACKTRACK) == ans.count(DEAD_END)
                        # replay: a node after a node is its child; after <bt>, a child not yet
                        # visited of the deepest node on the current route that has one
                        route, seen, after_bt = [x], {x}, False
                        for t in ans:
                            if t in (ARROW, DEAD_END):
                                continue
                            if t == BACKTRACK:
                                after_bt = True
                                continue
                            if after_bt:
                                while not [v for v in kids.get(route[-1], []) if v not in seen]:
                                    route.pop()
                                after_bt = False
                            assert t in kids.get(route[-1], []) and t not in seen, (route[-1], t)
                            route.append(t)
                            seen.add(t)
    # a leaf child next to a forking child: never at d <= 3 (S2 only), at d = 4 (S3) and beyond
    assert n_mixed[2] == n_mixed[3] == 0 and all(n_mixed[d] > 0 for d in (4, 6, 8)), n_mixed
    sf = encode([make_sample(ExtrapData(**B2).task(4), 3, i, "eval", stream=4) for i in range(4)])
    assert (sf["fork_kids"] == -1).all()
    for kw in (dict(fork_tree=True), dict(fork_tree=True, dead_end_shorter=True, dead_end_terminals=True,
                                         edge_order="reverse")):
        try:
            ExtrapData(**dict(dict(edges=248, branching=2), **kw)).task(4)
            raise AssertionError(f"accepted {kw}")
        except ValueError:
            pass


def depth_route(v, kids, x):
    """The route from x to v (x left out) in a tree given as kids."""
    parent = {c: u for u, cs in kids.items() for c in cs}
    route = [v]
    while parent[route[-1]] != x:
        route.append(parent[route[-1]])
    return route[::-1]


def test_fork_tree_audit_and_prediction():
    """The audit on fork trees (few samples): no heuristic flagged; lookahead_1 right at every fork
    whose other child is a dead end of length 1, and the decoy forks among the forks counted; the
    single-fork branch audit as before (one fork per query, at x). fork_tree_prediction: 1 with every
    rate 1; at d = 3 (one fork at x) k2 x after x one; at d = 4 the exact mixture over S2, S3 and S4b."""
    from looped_lm.extrap import audit as ex_audit2
    from looped_lm.extrap.halt_diag import fork_tree_prediction
    cfg = ExtrapTrainConfig(preset="pilot", branching=2, dead_end_shorter=True, dead_end_terminals=True,
                            self_loops=True, fork_tree=True, edges=248, stages="1,2,3,4")
    data = cfg.data()
    for d in (4, 6):
        r = ex_audit2.branch_audit(data.task(d), 60, 3.5)
        assert not any(r[h]["flag"] for h in ex_audit2.BRANCH_HEURISTICS), {h: r[h]["z"] for h in ex_audit2.BRANCH_HEURISTICS}
        assert r["lookahead_1"]["by_ell"]["1"] == 1.0 and "0" in r["lookahead_1"]["by_ell"]
        assert r["_forks"]["forks"] > r["_forks"]["queries"]
    single = ExtrapTrainConfig(preset="pilot", branching=2, dead_end_shorter=True, dead_end_terminals=True,
                               self_loops=True, edges=136).data()
    r = ex_audit2.branch_audit(single.task(5), 40, 3.5)
    assert r["_forks"]["forks"] == r["_forks"]["queries"] and r["lookahead_1"]["by_ell"]["1"] == 1.0
    one = {t: 1.0 for t in ("k2", "after", "multi", "one")}
    assert abs(fork_tree_prediction(one, 6) - 1) < 1e-12
    a, b, c, e = 0.9, 0.8, 0.7, 0.6
    rates = {"k2": a, "after": b, "multi": c, "one": e}
    assert abs(fork_tree_prediction(rates, 3) - a * b * e) < 1e-12
    want = (a * b * (c / 3 + 2 * e / 3) * e + (a * b * b * e + a * b * (3 * c / 4 + e / 4) * e) / 2 + a * b * b * e) / 3
    assert abs(fork_tree_prediction(rates, 4) - want) < 1e-12
    assert fork_tree_prediction(dict(rates, multi=None), 4) is None


def test_halt_diag():
    """halt_diag.py: on a tiny b = 1 H run and a tiny branching-2 S run with eval_snap, the halting
    counts (accuracy, stopped, stopping iteration, wrong fixed points, never stopped), the accuracy at
    the fixed and the oracle count and the path node kept per k match a per-sample reference over the
    whole decode; the snapped support's agreement equals branch_diag's; kept >= equal at every k; the
    errors and the accuracy sum to 1; the grid's readout at n = d + 1 equals the grid's; the report
    prints; on a tiny fork-tree S run, the tilt counted at every path fork with a leaf child and a
    forking child (none at d <= 3) and its tables print, and its grid without the single-fork
    entries (the frontier table instead); a fork-tree chain-of-thought run's trace grid without
    2d + l + 1 and the accuracy by l; refused runs."""
    import contextlib
    import io
    from looped_lm.extrap import branch_diag as bd
    from looped_lm.extrap import halt_diag as hd
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            train(run_cfg(d, run_name="hard", stages="1,2", n_offset=1, self_loops=True, edge_isolation=True,
                          walk_supervision=True, frozen_context=True, handoff="hard", grid_depth_max=3), tiny_cfg())
            data2 = ExtrapData(edges=72, num_targets=8, **B2)
            base = dict(edges=72, grid_depth_max=4, n_offset=1, edge_isolation=True, isolate_targets=True,
                        walk_supervision=True, frozen_context=True, handoff="soft", walk_target="frontier", **B2)
            train(run_cfg(d, run_name="snap", stages="1,2", eval_snap=0.1, **base), tiny_cfg(vocab_size=data2.vocab_size))
        out = os.path.join(d, "halt.json")
        with contextlib.redirect_stdout(io.StringIO()):
            hd.main(["--h", os.path.join(d, "hard"), "--snap", os.path.join(d, "snap"), "--samples", "12",
                     "--device", "cpu", "--out", out])
        res = json.load(open(out))
        assert res["complete"] and [r["kind"] for r in res["runs"]] == ["h", "snap"]
        for r in res["runs"]:
            rd = r["run"]
            model, t, data, _ = ex_grid.load_run(rd)
            g = json.load(open(os.path.join(rd, "grid.json")))
            assert r["n_fixed"] == 5 and r["n_max"] == g["n_max"] and set(r["per_depth"]) == set(g["first"])
            for ds, x in r["per_depth"].items():
                dd = int(ds)
                s = eval_set(data, dd, 12)
                c, kept = _halt_reference(model, s, dd, r["n_max"], r["n_fixed"], r["tau"], data.num_targets,
                                          isolation(t))
                S = 12
                assert x["acc"] == c["acc"] / S and x["stopped"] == c["stopped"] / S, (rd, dd, x, c)
                assert x["mean_stop"] == (c["stop_sum"] / c["stopped"] if c["stopped"] else None)
                assert x["wrong_fixed_point"] == c["wrong"] / S and x["never_wrong"] == c["never_wrong"] / S
                assert abs(x["acc"] + x["wrong_fixed_point"] + x["never_wrong"] - 1) < 1e-9
                assert x["acc_fixed"] == c["fixed"] / S and x["acc_oracle"] == c["oracle"] / S
                if r["kind"] == "snap":
                    assert x["path_kept"] == kept and x["path_kept_all"] == c["kept_all"] / S
                    sd = bd.read_set(model, s, dd, r["n_max"], "cpu", False, 8, "targets", "snap", 0.1)
                    assert x["support_eq"] == sd["support_eq"][:dd + 1]
                    assert x["grid_oracle"] == sd["first"][dd]
                    assert all(k >= e for k, e in zip(x["path_kept"], x["support_eq"]))
                    assert abs(x["path_kept_product"] - float(torch.tensor(kept, dtype=torch.float64).prod())) < 1e-9
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            hd.main(["--out", out, "--report"])
        assert "halting by fixed point" in rep.getvalue() and "product of kept" in rep.getvalue()
        # a fork-tree S run: the tilt counted at every path fork with a leaf and a forking child
        with contextlib.redirect_stdout(io.StringIO()):
            tree = dict(base, edges=248, fork_tree=True)
            train(run_cfg(d, run_name="tree", stages="1,2", eval_snap=0.1, **tree), tiny_cfg(vocab_size=data2.vocab_size))
            r = hd.diagnose(os.path.join(d, "tree"), "snap", "cpu", samples=8)
        _, _, data_t, _ = ex_grid.load_run(os.path.join(d, "tree"))
        for ds, x in r["per_depth"].items():
            n_mixed = int((eval_set(data_t, int(ds), 8)["fork_kids"][:, 0, :, 0] >= 0).sum())
            tl = x["tilt"]
            assert sum(v["n"] for v in tl.values()) == n_mixed and (n_mixed > 0) == (int(ds) >= 4), (ds, tl)
            assert all(v["w_leaf"] + v["w_fork"] <= v["n"] + 1e-9 for v in tl.values())
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            hd.print_run(r)
        assert "the width test" in rep.getvalue() and "the tilt" in rep.getvalue()
        # the split by side sums to the primary cell; the sibling only where a_1 forks
        sp = hd.split_run(os.path.join(d, "tree"), "cpu", [4], samples=8)["per_depth"]["4"]
        pc = hd.primary_cell(r)
        assert sum(v["n"] for v in sp.values()) == 8
        for w in {int(k.split("/")[1]) for k in sp} | set(pc):
            cases = [v for k, v in sp.items() if int(k.split("/")[1]) == w]
            got = (sum(v["kept"] for v in cases), sum(v["of"] for v in cases), sum(v["p_path"] for v in cases))
            want = pc.get(w, (0.0, 0.0, 0.0))
            assert got[:2] == want[:2] and abs(got[2] - want[2]) < 1e-4, (w, got, want)
        for k, v in sp.items():
            assert v["kept"] <= v["of"] <= v["n"] and v["both_kept"] <= min(v["kept"], v["sib_kept"])
            assert v["sib_only"] == v["sib_kept"] - v["both_kept"]
            if k.split("/")[0] in ("neither", "dead"):
                assert v["sib_kept"] == v["p_sib"] == v["sib_wins"] == 0
        out2 = os.path.join(d, "split.json")
        with contextlib.redirect_stdout(io.StringIO()):
            hd.main(["--split", "--snap", os.path.join(d, "tree"), "--samples", "8", "--device", "cpu", "--out", out2])
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            hd.main(["--out", out2, "--report"])
        assert json.load(open(out2))["runs"][0]["per_depth"]["4"] == sp and "side / width" in rep.getvalue()
        # its grid: the single-fork entries left out, the frontier table instead of the branch table
        g = json.load(open(os.path.join(d, "tree", "grid.json")))
        assert g["fork_tree"] and g["branch"] and g["own"]["branch"]
        assert all(k not in b for b in list(g["branch"].values()) + list(g["own"]["branch"].values())
                   for k in ex_grid.FORK_TREE_DROPPED)
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            ex_grid.print_report(os.path.join(d, "tree"), 0.9, False)
        assert "fork trees: the frontier" in rep.getvalue() and "first hop" not in rep.getvalue()
        # a fork-tree chain-of-thought run: its trace grid without 2d + l + 1 and the accuracy by l
        with contextlib.redirect_stdout(io.StringIO()):
            train(run_cfg(d, run_name="tree_cot", stages="1,2", edges=248, grid_depth_max=4, answer_format="dfs_dead",
                          fork_tree=True, edge_isolation=True, isolate_targets=True,
                          **{k: v for k, v in B2.items() if k != "answer_format"}),
                  tiny_cfg(vocab_size=data2.vocab_size))
        g = json.load(open(os.path.join(d, "tree_cot", "grid.json")))
        assert g["kind"] == "trace" and g["fork_tree"] and set(g["per_depth"]) == {"1", "2", "3", "4"}
        assert all(x["expected_tokens"] is None and "by_ell" not in x for x in g["per_depth"].values())
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            ex_grid.print_report(os.path.join(d, "tree_cot"), 0.9, False)
        assert "answer accuracy by the dead end" not in rep.getvalue()
        for kind, rd in (("h", "snap"), ("snap", "hard")):
            try:
                hd.diagnose(os.path.join(d, rd), kind, "cpu", samples=4)
                raise AssertionError(f"accepted {kind} {rd}")
            except ValueError:
                pass


def test_alpha_sweep():
    """alpha_sweep.py: the cell's samples have the asked depth and dead-end length and come from the
    held-out stream in order; the edge spans hold (source, >, successor); the walk on the shared
    context with the U handoff equals frozen_readout's own soft handoff, with B the frontier teacher's,
    and so does B with the blend at alpha = 0.5; R equals B where the frontier has one node; every
    position's p W_O v plus the query's own term sums to the attention output, and |c| <= att x value;
    the blend with alpha on the dead end equals 1 - alpha on the path; on a tiny S-TF run, k = 3 is the
    same in every condition, B's D_k is 0 after k = 3, the counts add up, the CLI writes the JSON and
    the report prints; refused runs."""
    import contextlib
    import io
    import numpy as np
    from looped_lm.dataset_generation.vocab import ARROW, DEAD_END
    from looped_lm.extrap import alpha_sweep as asw
    from looped_lm.extrap.frozen import _qkv, frozen_readout, query_block
    data = ExtrapData(edges=72, num_targets=8, **B2)
    s = asw.cell_set(data, 4, 2, 3, 10, chunk=8)
    assert len(s["tokens"]) == 10 and (s["depth"] == 4).all()
    assert ((s["ell"][:, 0] >= 2) & (s["ell"][:, 0] <= 3)).all()
    ev = eval_set(data, 4, 64)
    first = int(((ev["ell"][:, 0] >= 2) & (ev["ell"][:, 0] <= 3)).int().argmax())
    assert torch.equal(s["tokens"][0], ev["tokens"][first])
    tok, walk0, front0, ell0 = s["tokens"], s["walk"][:, 0], s["frontier"][:, 0], s["ell"][:, 0]
    sp = asw.hop_spans(tok, walk0, front0, 4)
    rows = torch.arange(10)
    for k, x in sp.items():
        a, b = x[:, 0], x[:, 1]
        assert torch.equal(tok[rows, a[:, 0]], walk0[:, k - 2]) and (tok[rows, a[:, 1]] == ARROW).all()
        assert torch.equal(tok[rows, a[:, 2]], walk0[:, k - 1])
        has = front0[:, k - 2, 1] >= 0
        assert ((b[:, 0] >= 0) == has).all() and torch.equal(tok[rows[has], b[has, 0]], front0[has, k - 2, 1])
        succ = torch.where(k - 1 <= ell0, front0[:, k - 1, 1], torch.full_like(ell0, DEAD_END))
        assert torch.equal(tok[rows[has], b[has, 2]], succ[has]), k
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg(vocab_size=data.vocab_size)).eval()
    mask = attention_mask(tok, "targets")
    c = asw.context(m, tok, s["pos"], mask)

    def ref(teacher):
        hs = []
        with torch.no_grad():
            frozen_readout(m, tok, s["pos"], 5, lambda k, h: hs.append(h[:, 0]), mask, "soft",
                           s["frontier"] if teacher else None)
        return hs
    for cond, teacher, alpha in (("U", False, None), ("B", True, None), ("B", True, 0.5)):
        hs = asw.walk(m, c, 5, asw.handoff_fn(m, cond, front0, "path", alpha))[0]
        assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(hs, ref(teacher))), (cond, alpha)
    h = torch.randn(10, 1, 32)
    vr, vb = (asw.handoff_fn(m, cond, front0)(2, h) for cond in ("R", "B"))
    assert torch.allclose(vr, vb, atol=1e-6)
    # every position's contribution, and the query's own, sum to the attention output
    block, kv = m.core[1], c["kv_core"][1]
    xq = torch.randn(10, 1, 32)
    probs = []
    with torch.no_grad():
        query_block(block, xq, c["cos"], c["sin"], kv, c["ctx"], probs)
        S = tok.shape[1]
        allpos = torch.cat([torch.arange(S), torch.full((-S % 3,), -1)]).view(1, -1, 3).expand(10, -1, -1)
        att, wv, cv = asw.edge_terms(block, probs[0], kv[1], allpos)
        v_own = _qkv(block, xq, c["cos"], c["sin"])[2]
        p = probs[0]
        out = block.attn.o_proj((p @ torch.cat([kv[1], v_own], 2)).transpose(1, 2).reshape(10, 1, -1))[:, 0]
        H = p.shape[1]
        own = block.attn.o_proj((p[..., -1:] * v_own).transpose(1, 2).reshape(10, 1, -1))[:, 0]
        assert torch.allclose(cv.sum(1) + own, out, atol=1e-5)
        assert torch.allclose(att.sum(1) + p[:, :, 0, -1].mean(1), torch.ones(10), atol=1e-5) and H == 2
        assert (cv.norm(dim=-1) <= wv + 1e-5).all()
    # alpha on the dead end is 1 - alpha on the path
    b0 = {"tok": tok, "walk": walk0, "front": front0, "ell": ell0, "target": s["target"][:, 0]}
    for cond in asw.CONDITIONS:
        x = asw.setting_arrays(m, c, b0, 4, cond, "dead", 0.8)
        y = asw.setting_arrays(m, c, b0, 4, cond, "path", 0.2)
        assert np.allclose(x["r"], y["r"], atol=1e-5, equal_nan=True) and (x["acc"] == y["acc"]).all()
        assert x["look"].shape == (10, 3, 3, 2, 3) and (x["typ"] == np.where(np.arange(2, 5)[None] <= ell0.numpy()[:, None], 0,
                                                       np.where(np.arange(2, 5)[None] == ell0.numpy()[:, None] + 1, 1, 2))).all()
    base = dict(edges=72, stages="1,2", grid_depth_max=4, n_offset=1, edge_isolation=True, isolate_targets=True,
                walk_supervision=True, frozen_context=True, handoff="soft", walk_target="frontier", **B2)
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            train(run_cfg(d, run_name="stf", **base), tiny_cfg(vocab_size=data.vocab_size))
            train(run_cfg(d, run_name="htf", **dict(base, handoff="hard", walk_target="path")),
                  tiny_cfg(vocab_size=data.vocab_size))
        stf, out = os.path.join(d, "stf"), os.path.join(d, "sweep.json")
        with contextlib.redirect_stdout(io.StringIO()) as log:
            assert asw.main(["--runs", stf, "--out", out, "--device", "cpu", "--samples", "6", "--bs", "4",
                             "--cell", "main", "4", "2", "3", "--cell", "control", "3", "2", "2"]) == 0
        assert "(1) the one-step map" in log.getvalue() and "(5) perturbations" in log.getvalue()
        res = json.load(open(out))
        assert res["complete"] and len(res["runs"]) == 1
        r = res["runs"][0]
        assert set(r["cells"]) == {"main", "control"} and r["layers"] == ["core 0", "core 1", "coda 0"]
        for name, x in r["cells"].items():
            assert sum(x["ell_counts"].values()) == 6
            assert all(sum(v.values()) == 6 for v in x["hop_types"].values())
            cs = x["conditions"]
            for key in (asw.skey(*st) for st in asw.settings()):
                k3 = [cs[cond]["settings"][key]["hops"]["3"] for cond in asw.CONDITIONS]
                for t in asw.TYPES:
                    if t in k3[0]:
                        assert all(abs(g[t]["r"]["mean"] - k3[0][t]["r"]["mean"]) < 1e-6 for g in k3 if "r" in g[t])
                v = cs["U"]["settings"][key]
                assert 0 <= v["acc"] <= 1 and 0 <= v["kept_all"] <= 1
            for pair, per in cs["B"]["pairs"].items():
                for k, g in per.items():
                    if int(k) > 3:
                        assert all(abs(dd["mean"]) < 1e-6 for dd in g.values() if dd["n"]), (name, pair, k)
            assert x["map"]["slope_at_half"]["r"]["n"] == x["hop_types"]["3"]["two"]
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            asw.main(["--out", out, "--report"])
        assert "(4) the lookup in core 1" in rep.getvalue() and "(6) the reading's verdicts" in rep.getvalue()
        assert "B's absolute line" in rep.getvalue()
        assert "(5b) saturation" in rep.getvalue()
        for x in r["cells"].values():
            for cond in asw.CONDITIONS:
                for key, v in x["conditions"][cond]["settings"].items():
                    h3, prev = v["hops"]["3"]["two"], 1.0
                    assert h3["uncommitted_through"]["rate"] == h3["uncommitted"], key
                    for k in sorted(v["hops"], key=int):
                        th = v["hops"][k].get("two", {}).get("uncommitted_through")
                        if th:  # uncommitted at every hop so far: never rises with k
                            assert th["rate"] <= prev + 1e-12 and 0 <= v["hops"][k]["two"]["uncommitted"] <= 1
                            prev = th["rate"]
                for pair, per in x["conditions"][cond]["pairs"].items():
                    assert all(0 <= g["opposite"] <= 1 for hop in per.values() for g in hop.values())
                    if cond == "B":  # B forgets alpha after k = 3: no pair splits later unless at k = 3
                        assert all(g["opposite"] == 0 for k, hop in per.items() if int(k) > 3 for g in hop.values())
        bl = asw.b_line(r)
        assert set(bl["acc"]) == {"main", "control"} and bl["succeeds"] == all(v >= 0.9 for v in bl["acc"].values())
        assert ("all three fail" in rep.getvalue()) == (not bl["succeeds"])
        fake = {"cells": {n: {"conditions": {"B": {"settings": {"path 0.5": {"acc": a}}}}}
                          for n, a in (("main", 0.9), ("control", 0.95))}}
        assert asw.b_line(fake)["succeeds"]
        fake["cells"]["main"]["conditions"]["B"]["settings"]["path 0.5"]["acc"] = 0.899
        assert not asw.b_line(fake)["succeeds"]
        v = asw.verdicts(r["cells"]["main"])
        assert v["summary"]["range"]["U"]["settings"] == 14 and len(v["per_setting"]) == len(asw.settings())
        assert all(dd["k"] == [3] for dd in v["dynamics"].values())  # d = 4, l 2-3: two nodes at every sample's k = 3
        try:
            asw.sweep_run(os.path.join(d, "htf"), "cpu", samples=2)
            raise AssertionError("a hard-handoff run was accepted")
        except ValueError:
            pass
    assert [asw.acc_verdict(x) for x in (0.02, -0.05, -0.0501, -0.10, -0.1001)] == \
        ["succeeds", "succeeds", "partial", "partial", "fails"]
    assert [asw.d_class(x) for x in (0.8, 1.25, 0.79, 1.26)] == ["preservation", "preservation", "equalization",
                                                                 "amplification"]
    assert asw.dyn_verdict([1.3, 1.5]) == "amplification" and asw.dyn_verdict([1.0, 1.3]) == "mixed"


def test_graded_handoff():
    """Graded handoff training: frontier_weights put alpha on the path and 1 - alpha on the dead end from
    the given index on, even before, 1 on the path node once the dead end has ended, and sum to 1; the
    weighted teacher is alpha E[a] + (1 - alpha) E[b]; at alpha = 0.5 the loss equals the even one, and
    otherwise its walk term is the cross-entropy against the weighted labels (even at F_1); the draw is
    one alpha per sample and query, a pure function of (seed, step) in [lo, hi]; refused settings; a
    tiny graded run from an S-TF run keeps ckpt_step<S>.pt, resumes to the same weights, and is swept
    with condition U on two checkpoints (no B: no verdicts against B, no B line; the graded prediction
    and its trend printed); the prediction's thresholds at their edges."""
    import contextlib
    import io
    import numpy as np
    from looped_lm.extrap import alpha_sweep as asw
    from looped_lm.extrap.data import alpha_for_step
    from looped_lm.extrap.frozen import frontier_weights, handoff_vector, rms
    data = ExtrapData(edges=72, num_targets=8, **B2)
    b = eval_set(data, 4, 16)
    front, ell = b["frontier"], b["ell"]
    B, Q, P, F_ = front.shape
    alpha = torch.rand(B, Q) * 0.9 + 0.05
    even = frontier_weights(front)
    assert torch.allclose(even.sum(-1), torch.ones(B, Q, P))
    assert torch.allclose(even, (front >= 0).float() / (front >= 0).float().sum(-1, keepdim=True))
    for start in (1, 2):
        w = frontier_weights(front, alpha, start)
        assert torch.allclose(w.sum(-1), torch.ones(B, Q, P)) and (w[front < 0] == 0).all()
        for j in range(P):
            two = (front[:, :, j, 1] >= 0)
            if j < start:
                assert torch.allclose(w[:, :, j], even[:, :, j])
            else:
                assert torch.allclose(w[:, :, j, 0][two], alpha[two]) and torch.allclose(w[:, :, j, 1][two], 1 - alpha[two])
                assert (w[:, :, j, 0][~two] == 1).all()
            if j >= 1:  # the frontier follows ell: two nodes while j <= ell
                assert torch.equal(two, (j <= ell) & (ell > 0))
    assert torch.allclose(frontier_weights(front, torch.full((B, Q), 0.5), 1), even)
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg(vocab_size=data.vocab_size))
    s_, h_ = torch.randn(B, Q, 32), torch.randn(B, Q, 32)
    scale = rms(s_)
    w1 = frontier_weights(front, alpha, 1)
    for k in (1, 2, 3):
        f = front[:, :, k - 1]
        a_, two = alpha[..., None], (f[..., 1:2] >= 0).float()
        e = m.embed(f[..., 0]) * torch.where(two > 0, a_, torch.ones_like(a_)) \
            + m.embed(f[..., 1].clamp(min=0)) * (1 - a_) * two
        v = handoff_vector(m, "soft", s_, h_, scale, front, k=k, weights=w1)
        assert torch.allclose(v, e * scale / rms(e), atol=1e-5), k
    args = (m, b, 6, "targets", 0.5, "soft")
    l0, _, p0 = walk_loss(*args, walk_target="frontier")
    l5, _, p5 = walk_loss(*args[:1], dict(b, alpha=torch.full((B, Q), 0.5)), *args[2:], walk_target="frontier")
    assert torch.allclose(l0, l5, atol=1e-6) and torch.allclose(p0["walk"], p5["walk"], atol=1e-6)
    lg, _, pg = walk_loss(*args[:1], dict(b, alpha=alpha), *args[2:], walk_target="frontier")
    assert not torch.allclose(lg, l0)
    from looped_lm.extrap.frozen import frozen_readout
    logs = []
    with torch.no_grad():
        frozen_readout(m, b["tokens"], b["pos"], 6, lambda k, h: logs.append(m.head(h).float()),
                       attention_mask(b["tokens"], "targets"), "soft", front, teacher_weights=w1)
    w2 = frontier_weights(front, alpha, 2)
    terms = []
    for k, lg_ in enumerate(logs, 1):
        j = min(k - 1, P - 1)
        lp, f, w = lg_.log_softmax(-1), front[:, :, j], w2[:, :, j]
        terms.append(-(lp.gather(-1, f.clamp(min=0)) * w).sum(-1).mean())
    assert torch.allclose(pg["walk"], torch.stack(terms).mean(), atol=1e-4)
    try:
        frozen_readout(m, b["tokens"], b["pos"], 2, None, None, "soft", None, teacher_weights=w1)
        raise AssertionError("teacher_weights without a teacher accepted")
    except ValueError:
        pass
    x = alpha_for_step(3, 17, (8, 4), 0.05, 0.95)
    assert x.shape == (8, 4) and (x >= 0.05).all() and (x <= 0.95).all() and len(np.unique(x)) == 32
    assert np.array_equal(x, alpha_for_step(3, 17, (8, 4), 0.05, 0.95))
    assert not np.array_equal(x, alpha_for_step(3, 18, (8, 4), 0.05, 0.95))
    assert not np.array_equal(x, alpha_for_step(4, 17, (8, 4), 0.05, 0.95))
    stf = dict(walk_supervision=True, n_offset=1, walk_target="frontier", frozen_context=True, handoff="soft",
               edge_isolation=True, isolate_targets=True, **B2)
    c = ExtrapTrainConfig(graded_alpha="0.05,0.95", save_steps="6000,12000", **stf)
    c.check_graded()
    assert c.alpha_range() == (0.05, 0.95) and c.save_at() == {6000, 12000} and ExtrapTrainConfig().save_at() == set()
    for kw in (dict(stf, graded_alpha="0,0.5"), dict(stf, graded_alpha="0.6,0.4"), dict(stf, graded_alpha="0.5"),
               dict(stf, graded_alpha="a,b"), dict(stf, graded_alpha="0.1,0.9", fork_tree=True),
               dict(stf, graded_alpha="0.1,0.9", walk_target="path"),
               dict(stf, graded_alpha="0.1,0.9", branching=1, dead_end_terminals=False)):
        try:
            ExtrapTrainConfig(**kw).check_graded()
            raise AssertionError(f"accepted {kw}")
        except ValueError:
            pass
    for bad in ("0,5", "a", "-3"):
        try:
            ExtrapTrainConfig(save_steps=bad).save_at()
            raise AssertionError(f"accepted save_steps {bad}")
        except ValueError:
            pass
    base = dict(edges=72, grid_depth_max=4, **stf)
    mc = tiny_cfg(vocab_size=data.vocab_size)
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            train(run_cfg(d, run_name="stf", stages="1,2", grid=False, **base), mc)
            init = os.path.join(d, "stf", "ckpt_latest.pt")
            graded = dict(stages="2", stage_budget=True, stage_steps=6, grid=False, graded_alpha="0.05,0.95",
                          save_steps="2,4", init_from=init, **base)
            full = train(run_cfg(d, run_name="g", **graded), mc)
            assert train(run_cfg(d, run_name="gp", **graded), mc, stop_after=3) == {"interrupted_at": 3}
            part = train(run_cfg(d, run_name="gp", **graded), mc)
        assert full["status"] == part["status"] == "completed" and full["end_step"] == part["end_step"] == 6
        a_ = torch.load(os.path.join(d, "g", "ckpt_latest.pt"), weights_only=False)["model"]
        b_ = torch.load(os.path.join(d, "gp", "ckpt_latest.pt"), weights_only=False)["model"]
        assert all(torch.equal(a_[k], b_[k]) for k in a_)
        ck2 = torch.load(os.path.join(d, "g", "ckpt_step2.pt"), weights_only=False)
        assert ck2["step"] == 2 and "optimizer" not in ck2 and os.path.exists(os.path.join(d, "g", "ckpt_step4.pt"))
        assert not any(torch.equal(ck2["model"][k], a_[k]) for k in a_ if k.startswith("core"))
        out = os.path.join(d, "sweep.json")
        cells = ["--cell", "main", "4", "2", "3", "--cell", "control", "3", "2", "2"]
        with contextlib.redirect_stdout(io.StringIO()) as log:
            assert asw.main(["--runs", os.path.join(d, "g"), "--out", out, "--device", "cpu", "--samples", "6",
                             "--bs", "4", "--conditions", "U", "--ckpt", "step2", "latest"] + cells) == 0
        res = json.load(open(out))
        assert res["complete"] and [r["checkpoint"] for r in res["runs"]] == ["step2", "latest"]
        assert [r["step"] for r in res["runs"]] == [2, 6] and all(r["conditions"] == ["U"] for r in res["runs"])
        assert all(set(x["conditions"]) == {"U"} for r in res["runs"] for x in r["cells"].values())
        assert res["runs"][0]["graded_alpha"] == "0.05,0.95"
        for text in (log.getvalue(),):
            assert "B not swept" in text and "B's absolute line" not in text and "the graded prediction" in text
            assert "on each run's last checkpoint (control cell): g (latest)" in text
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            asw.main(["--out", out, "--report"])
        assert "the graded prediction" in rep.getvalue()
        v = asw.verdicts(res["runs"][1]["cells"]["main"])
        assert v["summary"] is None and set(v["dynamics"]) == {"0.49/0.51 U", "0.2/0.22 U"}
        g = asw.graded_checks(res["runs"][1]["cells"]["control"])
        assert g["k"] == [3] and [a for a, _ in g["a"]] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        m_ = res["runs"][1]["cells"]["control"]["map"]["settings"]
        assert g["a_ok"] == all(abs(asw._med(m_[asw.skey("path", a)]["r_alpha"]) - a) <= 0.1 + 1e-9 for a, _ in g["a"])
        try:
            asw.main(["--runs", os.path.join(d, "g"), "--out", out, "--device", "cpu", "--ckpt", "step3"])
            raise AssertionError("a missing checkpoint accepted")
        except SystemExit:
            pass

    # the thresholds at their edges, on a fake cell (two two-node hops, 3 and 4)
    def fake(dev=0.1, q10=None, q90=None, unc=0.8):
        st = {}
        for side, a in asw.settings():
            q = [a] * len(asw.QUANTILES)
            if side == "path" and a in asw.GRADED_SPREAD_AT:
                q[asw.Q10], q[asw.Q90] = (a - 0.15 if q10 is None else q10), (a + 0.15 if q90 is None else q90)
            if side == "path" and a == 0.3:
                q[asw.Q50] = a + dev
            st[asw.skey(side, a)] = {"r_alpha": {"n": 4, "q": q}}
        hop = {"two": {"uncommitted": 0.9, "uncommitted_through": {"n": 4, "rate": unc}}}
        cond = {asw.skey(side, a): {"acc": 1.0, "hops": {"3": hop, "4": hop}} for side, a in asw.settings()}
        return {"samples": 4, "hop_types": {"3": {"two": 4}, "4": {"two": 4}, "5": {"two": 0}},
                "map": {"settings": st}, "conditions": {"U": {"settings": cond}}}
    assert asw.graded_checks(fake())["ok"] and asw.graded_checks(fake())["k"] == [3, 4]
    assert not asw.graded_checks(fake(dev=0.11))["a_ok"] and not asw.graded_checks(fake(dev=-0.11))["a_ok"]
    assert not asw.graded_checks(fake(q10=0.14))["b_ok"] and not asw.graded_checks(fake(q90=0.86))["b_ok"]
    assert not asw.graded_checks(fake(unc=0.79))["c_ok"] and asw.graded_checks(fake(unc=0.8))["c_ok"]
    runs = [{"run": f"s{i}", "step": 18000, "checkpoint": "latest", "cells": {"control": fake(), "main": fake(unc=0)}}
            for i in range(3)]
    assert asw.graded_verdict(runs)["verdict"] == "preservation"  # the main cell is secondary
    runs[2]["cells"]["control"] = fake(unc=0.5)
    assert asw.graded_verdict(runs)["verdict"] == "the switch persists"
    runs.append({"run": "s2", "step": 6000, "checkpoint": "step6000", "cells": {"control": fake()}})
    assert asw.graded_verdict(runs)["checkpoints"]["s2"] == "latest"  # each run's last checkpoint

def test_offset_diag():
    """offset_diag.py: r_3 per sample equals alpha_sweep's (condition U, path side) at every alpha; the
    features are the embeddings' cosine and norms and the edges' list indices; Spearman, monotonicity,
    the correlations, R^2 (in sample and cross-validated) on known inputs; the boosted trees fit a
    nonlinear target the linear fit misses, about 0 on noise, leaves of at least min_leaf; the reading
    at its thresholds' edges and its five cases; on a tiny S-TF run the CLI writes the JSON and the
    report prints with the reading; refused runs and cells."""
    import contextlib
    import io
    import numpy as np
    from looped_lm.extrap import alpha_sweep as asw
    from looped_lm.extrap import offset_diag as od
    assert len(od.ALPHAS) == 16 and list(od.ALPHAS) == sorted(od.ALPHAS) and 0.5 in od.ALPHAS
    # statistics on known inputs
    al = np.asarray(od.ALPHAS)
    r = np.stack([al, al[::-1], np.full(16, 0.3), np.where(al < 0.5, 0.0, 1.0), al + 0.2 * (np.arange(16) % 2)])
    rho = od.spearman(r)
    assert np.isclose(rho[0], 1) and np.isclose(rho[1], -1) and np.isnan(rho[2]) and 0.8 < rho[3] < 1 and rho[4] < 1
    assert od.monotone(r, 1e-6).tolist() == [True, False, True, True, False]
    assert od.ranks(np.array([[3.0, 1.0, 3.0, 2.0]])).tolist() == [[3.5, 1.0, 3.5, 2.0]]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = 2 * X[:, 0] - X[:, 2] + 0.5
    assert np.isclose(od.r2(X, y), 1) and np.isclose(od.r2_cv(X, y), 1)
    assert od.r2(X[:, [1]], y) < 0.05 and od.r2_cv(X[:, [1]], y) < 0.05
    assert np.isclose(od.corr(X[:, 0], 3 * X[:, 0] + 1), 1)
    # a stable offset: r = alpha + b_s exactly -> pair correlations 1, all variance between samples
    b = rng.uniform(-0.1, 0.1, size=200)
    feats = {k: rng.normal(size=200) for g in od.GROUPS.values() for k in g}
    feats["norm_a1"] = b * 3 + 1
    sm = od.summarize(al[None] + b[:, None], feats)
    assert np.isclose(sm["offset"]["mean_pair_corr"], 1) and np.isclose(sm["offset"]["between_share"], 1)
    assert np.isclose(sm["offset"]["within_sd"], 0, atol=1e-12)
    assert np.isclose(sm["explained"]["features"]["norm_a1"]["r2"], 1)
    assert np.isclose(sm["explained"]["groups"]["embedding"]["r2_cv"], 1)
    assert sm["explained"]["groups"]["position"]["r2_cv"] < 0.1 and sm["monotonicity"]["monotone"] == 1
    # the boosted trees: a nonlinear target the linear fit misses; noise gives about 0
    Xn = rng.normal(size=(600, 4))
    yn = np.where(Xn[:, 0] > 0, 1.0, -1.0) * (Xn[:, 1] > 0)
    assert od.r2_cv_trees(Xn, yn) > 0.9 and od.r2_cv(Xn, yn) < 0.5 and od.r2_cv_trees(Xn, rng.normal(size=600)) < 0.05
    tree = od.fit_tree(Xn, yn, 2, 20)
    assert tree[0] == "split" and od.predict_tree(tree, Xn).shape == (600,)
    leaves = []

    def walk_leaves(t, idx):
        if t[0] == "leaf":
            leaves.append(len(idx))
            return
        m = Xn[idx, t[1]] <= t[2]
        walk_leaves(t[3], idx[m])
        walk_leaves(t[4], idx[~m])
    walk_leaves(tree, np.arange(600))
    assert min(leaves) >= 20 and sum(leaves) == 600
    assert sm["explained"]["trees_all"]["r2_cv"] > 0.9  # b is exactly linear in norm_a1
    # the reading at its thresholds' edges
    assert [od.explained_class(x) for x in (0.5, 0.4999, 0.2, 0.1999, float("nan"))] == \
        ["explained", "partly explained", "partly explained", "not explained", "not explained"]

    def fake(mono=0.9, pair=0.7, emb=0.1, pos=0.1, trees=0.1):
        return {"monotonicity": {"monotone_loose": mono}, "offset": {"mean_pair_corr": pair},
                "explained": {"groups": {"embedding": {"r2_cv": emb}, "position": {"r2_cv": pos}},
                              "trees_all": {"r2_cv": trees}}}
    cases = [od.reading(fake(**kw))["case"] for kw in (
        dict(mono=0.899), dict(pair=0.699), dict(emb=0.5), dict(pos=0.5), dict(emb=0.6, pos=0.6), dict(),
        dict(emb=0.4, trees=0.5), dict(mono=0.899, emb=0.9))]
    assert cases[0].startswith("not monotone") and cases[7].startswith("not monotone")
    assert cases[1].startswith("monotone, not stable")
    assert "embeddings" in cases[2] and "positions" not in cases[2] and "positions" in cases[3]
    assert "embeddings" in cases[4] and "positions" in cases[4]
    assert cases[5].endswith("source unknown") and "nonlinearly" in cases[6]
    assert od.reading(fake(emb=0.3))["classes"]["embedding"] == "partly explained"
    data = ExtrapData(edges=72, num_targets=8, **B2)
    base = dict(edges=72, stages="1,2", grid_depth_max=4, n_offset=1, edge_isolation=True, isolate_targets=True,
                walk_supervision=True, frozen_context=True, handoff="soft", walk_target="frontier", **B2)
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            train(run_cfg(d, run_name="stf", **base), tiny_cfg(vocab_size=data.vocab_size))
            train(run_cfg(d, run_name="htf", **dict(base, handoff="hard", walk_target="path")),
                  tiny_cfg(vocab_size=data.vocab_size))
        stf = os.path.join(d, "stf")
        model, t, _, _ = ex_grid.load_run(stf)
        batch = asw.cell_set(data, 3, 2, 2, 10, chunk=8)
        r3, f, extra = od.r3_and_features(model, batch, isolation(t), "cpu", bs=4)
        assert r3.shape == (10, 16) and extra is None
        tok, pos = batch["tokens"], batch["pos"]
        c = asw.context(model, tok, pos, attention_mask(tok, isolation(t)))
        b0 = {"tok": tok, "walk": batch["walk"][:, 0], "front": batch["frontier"][:, 0], "ell": batch["ell"][:, 0],
              "target": batch["target"][:, 0]}
        for i, a in enumerate(od.ALPHAS):
            ref = asw.setting_arrays(model, c, b0, 3, "U", "path", a)["r"][:, 0]
            assert np.allclose(r3[:, i], ref, atol=1e-5), a
        fr, E = batch["frontier"][:, 0], model.embed.weight.float()
        a1, b1 = fr[:, 1, 0], fr[:, 1, 1]
        assert np.allclose(f["cos_a1_b1"], torch.cosine_similarity(E[a1], E[b1], dim=-1).detach().numpy(), atol=1e-6)
        assert np.allclose(f["norm_b2"], E[fr[:, 2, 1]].norm(dim=-1).detach().numpy(), atol=1e-5)
        for row in range(10):
            ia, ib = int(f["edge_a"][row]), int(f["edge_b"][row])
            assert tok[row, 1 + 3 * ia] == a1[row] and tok[row, 1 + 3 * ia + 2] == fr[row, 2, 0]
            assert tok[row, 1 + 3 * ib] == b1[row] and tok[row, 1 + 3 * ib + 2] == fr[row, 2, 1]
            assert f["distance"][row] == ia - ib and f["path_first"][row] == float(ia < ib)
        # the injection features
        from looped_lm.extrap.frozen import full_block, query_block, rms
        eq = c["e"][:, 0].float()
        with torch.no_grad():  # the scale: the RMS of the query's s_1 (iteration 1's core output)
            e_, cos_, sin_ = model.inputs(tok)
            m_ = attention_mask(tok, isolation(t))
            for blk in model.prelude:
                e_ = blk(e_, cos_, sin_, m_)
            x_ = e_
            for blk in model.core:
                x_ = full_block(blk, x_, cos_, sin_, m_)[0]
        q0 = pos[:, 0]
        assert np.allclose(f["scale"], rms(x_[torch.arange(10), q0]).flatten().numpy(), atol=1e-5)
        assert torch.allclose(c["e"][:, 0], e_[torch.arange(10), q0], atol=1e-6)
        assert np.allclose(f["e_norm"], eq.norm(dim=-1).numpy(), atol=1e-5)
        assert np.allclose(f["cos_e_b1"], torch.cosine_similarity(eq, E[b1], dim=-1).detach().numpy(), atol=1e-5)
        # the interventions: the identity versions equal the unchanged walk; the real ones change it
        f0 = fr
        base = od.walk3(model, c, f0, 0.5)
        assert torch.allclose(od.walk3(model, c, f0, 0.5, e3=c["e"]), base, atol=1e-6)
        assert torch.allclose(od.walk3(model, c, f0, 0.5, scale=c["scale"].clone()), base, atol=1e-6)
        assert torch.allclose(od.walk3(model, c, f0, 0.5, ctx3=c["ctx"]), base, atol=1e-6)
        perm = torch.roll(torch.arange(10), 1)
        assert not torch.allclose(od.walk3(model, c, f0, 0.5, e3=c["e"][perm]), base, atol=1e-4)
        assert not torch.allclose(od.walk3(model, c, f0, 0.5, scale=torch.full_like(c["scale"], 3.0)), base, atol=1e-4)
        rm = od.restricted_mask(c, tok, a1, b1)
        assert rm.shape == c["ctx"].shape and not (rm & ~c["ctx"]).any() and rm[..., 0].all()
        assert (rm.sum((1, 2, 3)) == 7).all()  # BOS and the two edges' three tokens
        for row in range(10):
            on = set(torch.nonzero(rm[row, 0, 0]).flatten().tolist())
            assert on == {0} | set(asw.edge_spans(tok, a1)[row].tolist()) | set(asw.edge_spans(tok, b1)[row].tolist())
        assert not torch.allclose(od.walk3(model, c, f0, 0.5, ctx3=rm), base, atol=1e-4)
        r3i, _, ex = od.r3_and_features(model, batch, isolation(t), "cpu", bs=5, interventions=True)
        assert np.allclose(r3i, r3, atol=1e-6) and set(ex["r3"]) == set(od.INTERVENTIONS)
        assert ex["donor"].tolist() == [4, 0, 1, 2, 3, 9, 5, 6, 7, 8]
        assert np.isclose(ex["global_scale"], c["scale"].mean().item(), atol=1e-6)
        try:
            od.r3_and_features(model, batch, isolation(t), "cpu", bs=3, interventions=True)  # a batch of 1
            raise AssertionError("a swap batch of one sample accepted")
        except ValueError:
            pass
        fake = {"r3": {"swap": r3i[ex["donor"]], "scale": r3i, "restrict": r3i * 0.5 + 0.25},
                "donor": ex["donor"], "global_scale": 1.0}
        iv = od.intervention_summary(r3i, fake)
        assert np.isclose(iv["swap"]["corr_donor"], 1) and np.isclose(iv["scale"]["sd_ratio"], 1)
        assert np.isclose(iv["scale"]["corr_own"], 1) and np.isclose(iv["restrict"]["sd_ratio"], 0.5)
        # the interventions' reading at its lines
        assert [od.sd_class(x) for x in (0.5, 0.5001, 0.8, 0.8001, float("nan"))] == \
            ["shrinks", "partly", "partly", "unchanged", "unchanged"]

        def ivf(donor=0.1, own=0.9, swap=1.0, scale=1.0, restrict=1.0):
            return {"swap": {"corr_donor": donor, "corr_own": own, "sd_ratio": swap},
                    "scale": {"sd_ratio": scale}, "restrict": {"sd_ratio": restrict}}
        rd = od.intervention_reading
        assert rd(ivf(donor=0.5, own=0.4))["follows_donor"] and not rd(ivf(donor=0.49, own=0.1))["follows_donor"]
        assert not rd(ivf(donor=0.6, own=0.6))["follows_donor"]
        assert rd(ivf())["reading"] == ["none: the source remains unknown"]
        assert "injection carries the bias" in rd(ivf(donor=0.7, own=0.2))["reading"][0]
        assert "the scale" in rd(ivf(scale=0.5))["reading"][0] and "partly" in rd(ivf(scale=0.8))["reading"][0]
        assert "context leakage" in rd(ivf(restrict=0.3))["reading"][0] and len(rd(ivf(scale=0.4, restrict=0.4))["reading"]) == 2
        assert "unknown" not in rd(ivf(swap=0.7))["reading"][0]
        # the lookup check: the probe's logits give query_block's probabilities; the probe changes nothing
        blk, kv1 = model.core[od.LOOKUP_LAYER], c["kv_core"][od.LOOKUP_LAYER]
        xq = torch.randn(10, 1, model.embed.weight.shape[1])
        probs = []
        with torch.no_grad():
            query_block(blk, xq, c["cos"], c["sin"], kv1, c["ctx"], probs)
            sc = od.attention_scores(blk, xq, c["cos"], c["sin"], kv1, c["ctx"])
        assert sc.shape == probs[0].shape and torch.allclose(sc.softmax(-1), probs[0], atol=1e-6)
        probe = {}
        assert torch.allclose(od.walk3(model, c, f0, 0.5, probe=probe), base, atol=1e-6)
        assert probe["scores"].shape == (10, model.core[0].attn.num_heads, 1, tok.shape[1] + 1)
        # the asymmetry on hand-made logits
        hs = torch.full((1, 2, 1, 8), -1e9)
        hs[0, 0, 0, :7] = torch.tensor([0.0, 1.0, 2.0, 0.5, -1.0, 0.0, 3.0])
        hs[0, 1, 0, :7] = 0.0
        sa_, sb_ = torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])
        dl, ds = od.edge_asymmetry(hs, sa_, sb_)
        p0 = hs[0, 0, 0].softmax(-1)
        assert np.isclose(dl[0, 0].item(), (torch.logsumexp(hs[0, 0, 0, 1:4], 0) - torch.logsumexp(hs[0, 0, 0, 4:7], 0)).item(), atol=1e-6)
        assert np.isclose(ds[0, 0].item(), (p0[1:4].sum() - p0[4:7].sum()).item(), atol=1e-6)
        assert abs(dl[0, 1].item()) < 1e-6 and abs(ds[0, 1].item()) < 1e-6
        hs[0, 1, 0, 5] = float("-inf")
        try:
            od.edge_asymmetry(hs, sa_, sb_)
            raise AssertionError("a masked edge accepted")
        except ValueError:
            pass
        # the position swap: the two edges exchanged, nothing else; twice is the identity
        sa, sb = asw.edge_spans(tok, a1), asw.edge_spans(tok, b1)
        tok2 = od.swap_edges(tok, sa, sb)
        assert torch.equal(od.swap_edges(tok2, sa, sb), tok)
        assert torch.equal(asw.edge_spans(tok2, a1), sb) and torch.equal(asw.edge_spans(tok2, b1), sa)
        keep = torch.ones_like(tok, dtype=torch.bool)
        keep[torch.arange(10)[:, None], sa] = False
        keep[torch.arange(10)[:, None], sb] = False
        assert torch.equal(tok2[keep], tok[keep])
        # point 0: with the runs' mask (edges and targets isolated) the other edges' kept keys and values
        # don't change; with causal attention they do
        c2 = asw.context(model, tok2, pos, attention_mask(tok2, isolation(t)))
        assert isolation(t) == "targets" and od.other_edges_kv_change(c, c2, tok, sa, sb) < 1e-6
        cn, cn2 = asw.context(model, tok, pos, None), asw.context(model, tok2, pos, None)
        assert od.other_edges_kv_change(cn, cn2, tok, sa, sb) > 1e-4
        # and so, with the restricted context at k = 3, r_3 doesn't depend on any other edge (given the
        # injected input and the scale)
        tok3 = tok.clone()
        t0 = int((tok[0] == asw.TARGETS).nonzero()[0])
        for row in range(10):
            used = {int(sa[row, 0] - 1) // 3, int(sb[row, 0] - 1) // 3}
            free = [j for j in range((t0 - 1) // 3) if j not in used]
            j1, j2 = free[0], free[-1]
            for o in range(3):
                tok3[row, 1 + 3 * j1 + o], tok3[row, 1 + 3 * j2 + o] = tok[row, 1 + 3 * j2 + o], tok[row, 1 + 3 * j1 + o]
        assert not torch.equal(tok3, tok)
        c3 = asw.context(model, tok3, pos, attention_mask(tok3, isolation(t)))
        h_r = od.walk3(model, c, f0, 0.5, ctx3=rm)
        drest = (od.walk3(model, c3, f0, 0.5, ctx3=rm, e3=c["e"], scale=c["scale"]) - h_r).abs().max().item()
        dfull = (od.walk3(model, c3, f0, 0.5, e3=c["e"], scale=c["scale"]) - base).abs().max().item()
        assert drest < 1e-6 and dfull > 1e-6  # the full context sees the moved edges (a small change here)
        # the summary and its reading
        r3l, _, exl = od.r3_and_features(model, batch, isolation(t), "cpu", bs=4, lookup=True)
        lkx = exl["lookup"]
        H = model.core[0].attn.num_heads
        assert np.allclose(r3l, r3, atol=1e-6) and "r3" not in exl
        assert lkx["dlogit"].shape == (10, H) and lkx["dshare"].shape == (10, H) and lkx["r3_posswap"].shape == (10, 16)
        assert lkx["other_edges_kv_change"] < 1e-6
        i5 = od.ALPHAS.index(0.5)
        bb = r3l[:, i5] - 0.5
        fk = {"dlogit": np.column_stack([2 * bb + 1] + [rng.normal(size=10)] * (H - 1)), "dshare": -lkx["dshare"],
              "r3_posswap": 1 - r3l, "other_edges_kv_change": 0.0}
        ls = od.lookup_summary(r3l, fk)
        assert np.isclose(ls["corr"]["dlogit"]["heads"][0], 1) and np.isclose(ls["posswap"]["corr_own"], -1)
        assert np.isclose(ls["posswap"]["sd_ratio"], 1)
        assert od.lookup_reading(ls)["at_lookup"] and od.lookup_reading(ls)["swap"] == "position"

        def lkf(best=0.1, sw=0.0):
            return {"corr": {"dlogit": {"sum": best, "heads": [0.0, 0.0]}, "dshare": {"sum": 0.0, "heads": [0.0, 0.0]}},
                    "posswap": {"corr_own": sw}}
        lr = od.lookup_reading
        assert lr(lkf(0.5))["at_lookup"] and lr(lkf(-0.5))["at_lookup"] and not lr(lkf(0.4999))["at_lookup"]
        assert [lr(lkf(sw=x))["swap"] for x in (-0.5, -0.4999, 0.4999, 0.5)] == ["position", "mixed", "mixed", "content"]
        assert "not attributed" in lr(lkf())["reading"][0] and "created at the lookup" in lr(lkf(0.7))["reading"][0]
        od.LOOKUP_LAYER = 2
        try:
            od.r3_and_features(model, batch, isolation(t), "cpu", bs=4, lookup=True)
            raise AssertionError("a lookup layer past the core accepted")
        except ValueError:
            pass
        finally:
            od.LOOKUP_LAYER = 1
        out = os.path.join(d, "offset.json")
        with contextlib.redirect_stdout(io.StringIO()) as log:
            assert od.main(["--runs", stf, stf, "--out", out, "--device", "cpu", "--samples", "12", "--bs", "8",
                            "--cell", "control", "3", "2", "2"]) == 0
        res = json.load(open(out))
        assert res["complete"] and len(res["runs"]) == 2 and len(res["runs"][0]["r3"]) == 12
        assert res["runs"][0]["summary"] == res["runs"][1]["summary"]
        assert "(1) monotonicity" in log.getvalue() and "**all**" in log.getvalue() and "(4) the reading" in log.getvalue()
        assert "(5) interventions" not in log.getvalue() and "| **injection** |" in log.getvalue()
        out2 = os.path.join(d, "offset_iv.json")
        with contextlib.redirect_stdout(io.StringIO()) as log2:
            assert od.main(["--runs", stf, "--out", out2, "--device", "cpu", "--samples", "12", "--bs", "6",
                            "--cell", "control", "3", "2", "2", "--interventions"]) == 0
        r_iv = json.load(open(out2))["runs"][0]
        assert set(r_iv["interventions"]) == {"global_scale", "unchanged", "swap", "scale", "restrict"}
        assert "corr_donor" in r_iv["interventions"]["swap"] and len(r_iv["r3_interventions"]["restrict"]) == 12
        assert "(5) interventions" in log2.getvalue() and "the reading: follows the donor" in log2.getvalue()
        assert "(6) the offset at the lookup" not in log2.getvalue()
        out3 = os.path.join(d, "offset_lk.json")
        with contextlib.redirect_stdout(io.StringIO()) as log3:
            assert od.main(["--runs", stf, "--out", out3, "--device", "cpu", "--samples", "12", "--bs", "6",
                            "--cell", "control", "3", "2", "2", "--lookup"]) == 0
        r_lk = json.load(open(out3))["runs"][0]
        assert "interventions" not in r_lk and r_lk["lookup"]["other_edges_kv_change"] < 1e-6
        assert len(r_lk["lookup_samples"]["r3_posswap"]) == 12 and len(r_lk["lookup_samples"]["dlogit"][0]) == H
        assert "(6) the offset at the lookup" in log3.getvalue() and "the position swap" in log3.getvalue()
        assert "(5) interventions" not in log3.getvalue()
        with contextlib.redirect_stdout(io.StringIO()) as rep3:
            od.main(["--out", out3, "--report"])
        assert "(6) the offset at the lookup" in rep3.getvalue() and "**" in rep3.getvalue().split("(6)")[1]
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            od.main(["--out", out, "--report"])
        assert "(3) what explains b_s" in rep.getvalue()
        for args in ((os.path.join(d, "htf"), "cpu"), (stf, "cpu", ("c", 3, 1, 2))):
            try:
                od.offset_run(*args, samples=4)
                raise AssertionError(f"accepted {args}")
            except ValueError:
                pass

def _fake_halt(rates: dict, n: int = 1024) -> dict:
    """A halt_diag run whose primary cell (d = 4, k = 3) has survival rates[w] at each width w."""
    W = 5
    kept = [[0.0] * W for _ in range(4)]
    of = [[0.0] * W for _ in range(4)]
    for w, r in rates.items():
        kept[3][w], of[3][w] = r * n, float(n)
    return {"kind": "snap", "per_depth": {"4": {"hops": {"after": {"kept_k": kept, "of_k": of,
                                                                   "p_path_k": [[0.0] * W for _ in range(4)]}}}}}


def _fake_slots(cov: dict, n: int = 100) -> dict:
    return {"by_width": {str(w): {"n": n, "by_thr": {"0.75": {"coverage": c}}} for w, c in cov.items()}}


def test_head_slots():
    """head_slots.py (README "Heads as slots"): the candidates' edges (parent in F_1 > candidate); on a
    tiny fork-tree S run with eval_snap, per sample the width, the side (halt_diag's split counts), the
    roles, the support at k = 2 against F_1, a_2 kept at k = 3 and each head's share of each
    candidate's edge in the lookup layer, all against a direct reference; 4 x 8 and 2 x 16 heads with
    the same parameter count; the commitments, the coverage and the summary on known inputs; the
    verdict at its lines (0.10 uninformative, halving at 0.5, 2 of 3 runs, w - 0.5, the guard 0.03) and
    its cases; the CLI, the report and the verdict print; refused runs."""
    import contextlib
    import io
    import numpy as np
    from looped_lm.dataset_generation.vocab import ARROW
    from looped_lm.extrap import halt_diag as hd
    from looped_lm.extrap import head_slots as hs
    from looped_lm.extrap.frozen import frozen_readout, node_ids, snap_support
    # the commitments and the coverage on known shares
    sh = torch.tensor([[[0.75, 0.125, 0.125], [0.25, 0.25, 0.0], [0.0, 0.0, 0.0], [0.0, 0.375, 0.125]]])
    assert hs.commitments(sh, 0.75).tolist() == [[0, -1, -1, 1]]     # 0.75 of the candidates' attention commits
    assert hs.commitments(sh, 0.5).tolist() == [[0, 0, -1, 1]]
    assert hs.commitments(sh, 0.76).tolist() == [[-1, -1, -1, -1]]
    assert hs.coverage(torch.tensor([[0, -1, -1, 1], [2, 2, 2, -1], [-1, -1, -1, -1]]), 3).tolist() == [2, 1, 0]
    spans = torch.tensor([[[1, 2, 3], [7, 8, 9], [-1, -1, -1]]])
    probs = torch.zeros(1, 2, 12)
    probs[0, 0, 1:4] = 0.1
    probs[0, 1, 8] = 0.5
    assert torch.allclose(hs.candidate_shares(probs, spans), torch.tensor([[[0.3, 0.0, 0.0], [0.0, 0.5, 0.0]]]))
    # a tiny fork-tree S run (and one with twice the heads at half the size, the same parameters)
    data = ExtrapData(edges=248, num_targets=8, fork_tree=True, **B2)
    tree = dict(edges=248, grid_depth_max=4, n_offset=1, edge_isolation=True, isolate_targets=True,
                walk_supervision=True, frozen_context=True, handoff="soft", walk_target="frontier", fork_tree=True,
                eval_snap=0.1, **B2)
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            train(run_cfg(d, run_name="t2", stages="3,4", **tree), tiny_cfg(vocab_size=data.vocab_size))
            train(run_cfg(d, run_name="t4", stages="3,4", **tree),
                  tiny_cfg(vocab_size=data.vocab_size, num_heads=4, head_dim=8))
            single = dict(tree, edges=72, fork_tree=False)
            train(run_cfg(d, run_name="one", stages="1,2", **single),
                  tiny_cfg(vocab_size=ExtrapData(edges=72, num_targets=8, **B2).vocab_size))
        m2, t, _, _ = ex_grid.load_run(os.path.join(d, "t2"))
        m4, _, _, _ = ex_grid.load_run(os.path.join(d, "t4"))
        assert m4.config.num_heads == 4 and m2.config.num_heads == 2
        assert sum(p.numel() for p in m2.parameters()) == sum(p.numel() for p in m4.parameters())
        batch = eval_set(data, 4, 12)
        tok, front = batch["tokens"], batch["frontier"][:, 0]
        sp = hs.candidate_edges(tok, front[:, 1], front[:, 2])
        for row in range(12):
            for f in range(front.shape[-1]):
                cnd = int(front[row, 2, f])
                if cnd < 0:
                    assert (sp[row, f] == -1).all()
                    continue
                p0 = int(sp[row, f, 0])
                assert int(tok[row, p0]) in front[row, 1].tolist() and int(tok[row, p0 + 1]) == ARROW
                assert int(tok[row, p0 + 2]) == cnd and (p0 - 1) % 3 == 0
        for model, H in ((m2, 2), (m4, 4)):
            s = hs.slot_samples(model, batch, 0.1, isolation(t), bs=5)
            assert s["shares"].shape == (12, H, front.shape[-1])
            assert s["width"].tolist() == (front[:, 2] >= 0).sum(-1).tolist()
            a2, sib = batch["walk"][:, 0, 2], batch["sibling"][:, 0, 2]
            for row in range(12):
                rl = s["role"][row].tolist()
                assert rl.count(0) == 1 and rl.count(1) == int(sib[row] >= 0)
                assert front[row, 2, rl.index(0)] == a2[row]
            # the reference: the support at k = 2 and 3, and core 1's attention at k = 3, read directly
            ids = node_ids(model.config.vocab_size, "cpu")
            col = {int(v): i for i, v in enumerate(ids)}
            st, probe = {}, {"k": 3}

            def readout(kk, h):
                st[kk] = snap_support(model, h[:, :1], 0.1)[:, 0]
                if kk == 3:
                    st["p"] = torch.softmax(model.head(h[:, 0])[:, ids].float(), -1)
            with torch.no_grad():
                frozen_readout(model, tok, batch["pos"], 3, readout, attention_mask(tok, isolation(t)), "soft", None,
                               snap=0.1, probe=probe)
            att = probe["attn"][hs.LOOKUP_LAYER][:, :, 0]
            for row in range(12):
                f1 = {int(v) for v in front[row, 1] if v >= 0}
                sup2 = {int(ids[j]) for j in torch.nonzero(st[2][row]).flatten()}
                assert bool(s["cond"][row]) == (sup2 == f1)
                assert bool(s["kept"][row]) == bool(st[3][row, col[int(a2[row])]])
                for f in range(front.shape[-1]):
                    cnd = int(front[row, 2, f])
                    if cnd < 0:
                        assert s["parent"][row, f] == -1 and s["prob"][row, f] == 0
                    else:
                        assert int(front[row, 1, s["parent"][row, f]]) == int(tok[row, sp[row, f, 0]])
                        assert abs(s["prob"][row, f] - float(st["p"][row, col[cnd]])) < 1e-6
                    want = 0.0 if front[row, 2, f] < 0 else float(att[row, :, sp[row, f]].sum(-1)[0])
                    for h in range(H):
                        w_h = 0.0 if front[row, 2, f] < 0 else float(att[row, h, sp[row, f]].sum())
                        assert abs(s["shares"][row, h, f] - w_h) < 1e-5
                    assert want >= 0
        # the sides: the same counts per side / width as halt_diag's split
        s = hs.slot_samples(m2, batch, 0.1, isolation(t), bs=5)
        split = hd.cell_split(m2, batch, 0.1, isolation(t))
        got = {}
        for sd_, w in zip(s["side"].tolist(), s["width"].tolist()):
            key = f"{hd.SIDES[sd_]}/{w}"
            got[key] = got.get(key, 0) + 1
        assert got == {k: int(v["n"]) for k, v in split.items()}
        # the summary on known inputs: 4 heads, width 2; heads 0 / 1 commit to a_2 / the other, head 2 to
        # a_2 in half the samples, head 3 never
        N = 8
        shares = np.zeros((N, 4, 4))
        shares[:, 0, 0], shares[:, 1, 1] = 1.0, 1.0
        shares[:4, 2, 0], shares[4:, 2, 1] = 1.0, 1.0
        shares[:, 3, :2] = 0.5
        shares[:, 0, 1] = np.linspace(0.0, 0.2, N)      # a share difference that varies for the correlations
        shares[:, 1, 0] = np.linspace(0.0, 0.2, N)
        syn = {"shares": shares, "role": np.tile([0, 2, -1, -1], (N, 1)), "kept": np.array([1, 1, 1, 0, 1, 0, 0, 0]),
               "width": np.full(N, 2), "side": np.zeros(N, dtype=int), "cond": np.ones(N, dtype=bool)}
        x = hs.summarize(syn, np.ones(N, dtype=bool), 2)
        assert x["n"] == N and x["heads"] == 4 and x["kept"] == 0.5
        assert x["by_thr"]["0.75"]["coverage"] == 2 and x["by_thr"]["0.75"]["all_covered"] == 1
        assert x["by_thr"]["0.75"]["committed"] == 3
        ph = x["per_head"]
        assert [p["committed"] for p in ph] == [1, 1, 1, 0]
        assert ph[0]["role"] == {"a2": 1, "sibling": 0, "other": 0} and ph[1]["role"]["other"] == 1
        assert ph[2]["role"] == {"a2": 0.5, "sibling": 0, "other": 0.5}
        assert x["same"][0][2] == 0.5 and x["same"][1][2] == 0.5 and x["same"][0][1] == 0 and x["same"][0][3] == 0
        assert x["link"] == {"covered_n": N, "covered_kept": 0.5, "uncovered_n": 0, "uncovered_kept": None}
        assert abs(x["delta_corr"][0][1] + 1) < 1e-9          # head 0's difference falls as head 1's rises: a pair
        syn["shares"][:4, 0, :] = 0.0                          # head 0 silent on the first four: a_2 uncovered there
        syn["shares"][:4, 2, :] = 0.0
        x = hs.summarize(syn, np.ones(N, dtype=bool), 2)
        assert x["link"]["uncovered_n"] == 4 and x["link"]["uncovered_kept"] == 0.75 and x["link"]["covered_kept"] == 0.25
        # --parents: commitment per parent, the readout by role, the ratio and the reading at their lines
        shp = torch.tensor([[[0.375, 0.375, 0.25], [0.5, 0.25, 0.25], [0.0, 0.0, 1.0]]])   # 3 heads, 3 candidates
        par = torch.tensor([[0, 0, 1]])                                                      # a_1 forks
        assert hs.parent_commitments(shp, par, 0.75).tolist() == [[0, 0, 1]]
        assert hs.parent_commitments(shp, par, 0.76).tolist() == [[-1, -1, 1]]
        assert hs.commitments(shp, 0.75).tolist() == [[-1, -1, 2]]       # per candidate, heads 0 and 1 don't
        n3 = 4
        flow_p = {"shares": np.zeros((n3, 2, 4)), "role": np.tile([0, 1, 2, -1], (n3, 1)),
                  "parent": np.tile([0, 0, 1, -1], (n3, 1)), "prob": np.tile([0.25, 0.25, 0.5, 0.0], (n3, 1))}
        rc = hs.readout_cell(flow_p, np.ones(n3, dtype=bool), "path/3")
        assert abs(rc["ratio"] - 0.5) < 1e-12 and abs(rc["ratio_median"] - 0.5) < 1e-12
        assert rc["roles"]["other"]["mean"] == 0.5 and rc["roles"]["a2"]["flow"] == 0.25
        assert abs(rc["roles"]["a2"]["uniform"] - 1 / 3) < 1e-12 and abs(rc["f2_mass"]["mean"] - 1) < 1e-12
        uni = dict(flow_p, prob=np.tile([1 / 3, 1 / 3, 1 / 3, 0.0], (n3, 1)))
        assert abs(hs.readout_cell(uni, np.ones(n3, dtype=bool), "path/3")["ratio"] - 1) < 1e-12
        dead = dict(flow_p, role=np.tile([0, 2, 2, -1], (n3, 1)), parent=np.tile([0, 1, 1, -1], (n3, 1)),
                    prob=np.tile([0.5, 0.25, 0.25, 0.0], (n3, 1)))
        rc = hs.readout_cell(dead, np.ones(n3, dtype=bool), "dead/3")
        assert abs(rc["ratio"] - 0.5) < 1e-12 and set(rc["roles"]) == {"a2", "other"}
        assert [hs.ratio_class(x) for x in (0.4, 0.3999, 0.6, 0.6001, 0.9, 1.1, 1.1001, None)] == [
            "follows probability flow", "under-weights the branching parent's children, even relative to probability "
            "flow", "follows probability flow", "in between", "uniform", "uniform", "in between", "-"]
        prd = lambda c2, c3, c4: hs.parents_reading({  # noqa: E731
            "readout": {"path/3": {"ratio": 0.5}, "dead/3": {"ratio": 1.0}},
            "by_width": {w: {"0.75": {"coverage": c}} for w, c in (("2", c2), ("3", c3), ("4", c4))}})
        assert prd(1.8, 1.9, 2.0)["per_parent"] and not prd(1.8, 1.79, 2.0)["per_parent"]
        assert prd(2, 2, 2)["ratio"] == {"path/3": "follows probability flow", "dead/3": "uniform"}
        # the verdict at its lines
        h4 = [_fake_halt({2: 0.75, 3: 0.5, 4: 0.25})] * 3      # 4-head gaps 0.25 and 0.5
        ok8 = _fake_halt({2: 0.75, 3: 0.625, 4: 0.5})           # gaps exactly half: halved
        no8 = _fake_halt({2: 0.75, 3: 0.5, 4: 0.5})
        tracks, not_tracks = [_fake_slots({2: 1.5, 3: 2.5, 4: 3.5})], [_fake_slots({2: 1.5, 3: 2.5, 4: 3.4})]
        v = hs.verdict(h4, [ok8, ok8, no8], tracks)
        assert v["halve"] and v["tracks"] and v["case"] == "heads as slots supported" and v["scope"] == "full"
        assert v["widths"][3]["halved"] == [True, True, False] and not v["guard"]
        assert not hs.verdict(h4, [ok8, no8, no8], tracks)["halve"]
        assert "not through slots" in hs.verdict(h4, [ok8, ok8, ok8], not_tracks)["case"]
        assert "downstream" in hs.verdict(h4, [no8] * 3, tracks)["case"]
        assert "binding limit" in hs.verdict(h4, [no8] * 3, not_tracks)["case"]
        w3_small = [_fake_halt({2: 0.75, 3: 0.6875, 4: 0.25})] * 3    # 4-head gap 0.0625 at width 3
        v = hs.verdict(w3_small, [ok8] * 3, tracks)
        assert v["widths"][3]["result"] == "uninformative" and v["scope"] == "partial" and "partial" in v["case"]
        both_small = [_fake_halt({2: 0.75, 3: 0.6875, 4: 0.6875})] * 3
        assert hs.verdict(both_small, [ok8] * 3, tracks)["case"].startswith("no verdict")
        edge = [_fake_halt({2: 0.75, 3: 0.65, 4: 0.25})] * 3            # gap 0.10: informative
        assert hs.verdict(edge, [ok8] * 3, tracks)["widths"][3]["result"] != "uninformative"
        low = _fake_halt({2: 0.71875, 3: 0.59375, 4: 0.46875})          # width 2 0.03125 below the 4-head one
        assert hs.verdict(h4, [low] * 3, tracks)["guard"]
        assert not hs.verdict(h4, [_fake_halt({2: 0.734375, 3: 0.609375, 4: 0.484375})] * 3, tracks)["guard"]
        # the CLI, the report, the verdict; refused runs
        out = os.path.join(d, "slots.json")
        with contextlib.redirect_stdout(io.StringIO()) as log:
            assert hs.main(["--runs", os.path.join(d, "t2"), os.path.join(d, "t4"), "--samples", "12", "--bs", "6",
                            "--device", "cpu", "--out", out]) == 0
        res = json.load(open(out))
        assert res["complete"] and [r["heads"] for r in res["runs"]] == [2, 4]
        assert set(res["runs"][0]["by_width"]) == {"2", "3", "4"} and "per head (at 0.75)" in log.getvalue()
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            hs.main(["--out", out, "--report"])
        assert "coverage" in rep.getvalue() and "commitment per parent" not in rep.getvalue()
        outp = os.path.join(d, "parents.json")
        with contextlib.redirect_stdout(io.StringIO()) as logp:
            assert hs.main(["--parents", "--runs", os.path.join(d, "t4"), "--samples", "12", "--bs", "6",
                            "--device", "cpu", "--out", outp]) == 0
        rp = json.load(open(outp))["runs"][0]["parents"]
        assert set(rp["readout"]) == {"path/3", "dead/3", "both/4"} and set(rp["by_width"]) == {"2", "3", "4"}
        assert "commitment per parent" in logp.getvalue()
        with contextlib.redirect_stdout(io.StringIO()) as repp:
            hs.main(["--out", outp, "--report"])
        assert "the ratio forking parent's child" in repp.getvalue()
        h4p, h8p = os.path.join(d, "h4.json"), os.path.join(d, "h8.json")
        json.dump({"runs": h4}, open(h4p, "w"))
        json.dump({"runs": [ok8, ok8, no8]}, open(h8p, "w"))
        with contextlib.redirect_stdout(io.StringIO()) as ver:  # the tiny runs' slots: few samples with cond
            hs.main(["--verdict", "--halt4", h4p, "--halt8", h8p, "--slots4", out, "--slots8", out])
        want = hs.verdict(h4, [ok8, ok8, no8], res["runs"])["case"]
        assert "the prediction" in ver.getvalue() and f"**{want}**" in ver.getvalue() and "## t4" in ver.getvalue()
        for bad in (os.path.join(d, "one"),):
            try:
                hs.slots_run(bad, "cpu", samples=4)
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        hs.LOOKUP_LAYER = 2
        try:
            hs.slot_samples(m2, batch, 0.1, isolation(t))
            raise AssertionError("a lookup layer past the core accepted")
        except ValueError:
            pass
        finally:
            hs.LOOKUP_LAYER = 1


PROP = dict(branching=2, dead_end_terminals=True, self_loops=True, proposal=True, absorbing_dead_end=True)


def test_proposal_generator():
    """Proposals (docs/Bounded_Latent_Reasoning_plan.md, stage A): the token "try" after the strides
    (STRIDE_VOCAB unchanged); with 160 edges the edge budget holds h up to 12, every sample 518
    tokens; one "⊥ > ⊥" edge; each query "Q: x try c ?" with c one of x's two children; the walk from
    c reaches the terminal (t or ⊥) in exactly h hops and stays there; the answer is the terminal and
    the outcome says which; both sides and every other-branch walk depth 1 ... 4 occur; a pure
    function of its key; refused configs; the new fields left out of configs without them."""
    from looped_lm.dataset_generation.vocab import ARROW, DEAD_END, PROPOSE, PROPOSE_VOCAB, QUERY, STRIDE_VOCAB
    assert PROPOSE == STRIDE_VOCAB.size == 2069 and PROPOSE_VOCAB.size == 2070
    assert PROPOSE_VOCAB.tokens[:STRIDE_VOCAB.size] == STRIDE_VOCAB.tokens and PROPOSE_VOCAB.decode([PROPOSE]) == ["try"]
    data = ExtrapData(edges=160, **PROP)
    assert data.max_depth() == 12 and data.vocab_size == 2070
    sides, others = set(), set()
    for h in (1, 2, 4, 12):
        task = data.task(h)
        for i in range(8):
            s = make_sample(task, 0, i, "debug")
            assert len(s) == 518 and s.num_edges == 160, (h, len(s))
            assert list(make_sample(task, 0, i, "debug").tokens) == list(s.tokens)
            e = s.tokens[1:1 + 3 * 160].reshape(160, 3)
            assert (e[:, 1] == ARROW).all()
            out = {}
            for u, v in e[:, [0, 2]].tolist():
                out.setdefault(u, []).append(v)
            assert out[DEAD_END] == [DEAD_END]
            listed = set(s.tokens[1 + 3 * 160 + 1:1 + 3 * 160 + 9].tolist())
            for q in s.queries:
                x, c, pp = q["source"], q["proposed"], q["prompt_pos"]
                assert list(s.tokens[pp:pp + 5]) == [QUERY, x, PROPOSE, c, ASK] and q["depth"] == h
                assert len(out[x]) == 2 and c in out[x] and sorted(out[x]) == sorted(b[0] for b in q["branches"])
                w = [c]
                for _ in range(h):
                    assert len(out[w[-1]]) == 1
                    w.append(out[w[-1]][0])
                assert w == q["walk"] and w[-1] == q["terminal"] and out[w[-1]] == [w[-1]] and len(set(w)) == h + 1
                assert int(s.tokens[q["answer_start"]]) == q["terminal"]
                success = q["outcome"] == "success"
                assert success == (w[-1] == q["target"] and w[-1] in listed) and success != (w[-1] == DEAD_END)
                assert (q["proposed_branch"] == q["target_branch"]) == success
                k = 1 - q["proposed_branch"]
                other = q["branches"][k]
                wd = len(other) - 1 if k == q["target_branch"] else len(other)
                assert 1 <= wd <= 4
                sides.add(q["outcome"])
                others.add(wd)
    assert sides == {"success", "failure"} and others == {1, 2, 3, 4}, (sides, others)
    pbase = dict(BASE, depth=3, branching=2, total_edges=160, target_self_loops=True, dead_end_terminals=True,
                 dead_end_absorbing=True, proposal=True)
    TaskConfig.from_dict(pbase)
    for bad in (dict(pbase, dead_end_absorbing=False), dict(pbase, dead_end_shorter=True),
                dict(pbase, branching=3), dict(pbase, target_self_loops=False),
                dict(pbase, proposal=False, dead_end_terminals=False), dict(pbase, total_edges=80)):
        try:
            TaskConfig.from_dict(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    d0 = TaskConfig.from_dict(dict(BASE, depth=2)).to_dict()
    assert "proposal" not in d0 and "dead_end_absorbing" not in d0


def test_proposal_batches_and_decoder():
    """The proposal batch: walk is c ... the terminal, then the terminal again; target the terminal;
    outcome; no frontier. frozen.walk_ids: the node tokens, and ⊥ after them with dead_end (refused
    without ⊥ in the vocabulary); the hard handoff hands over ⊥'s embedding when ⊥ is the argmax
    with dead_end, and the best node without it (as before)."""
    from looped_lm.dataset_generation.vocab import DEAD_END
    from looped_lm.extrap.data import EVAL_SEED
    from looped_lm.extrap.frozen import frozen_readout, handoff_vector, node_ids, rms, walk_ids
    data = ExtrapData(edges=160, **PROP)
    b = eval_set(data, 3, 6)
    assert "frontier" not in b and b["outcome"].dtype == torch.bool and b["walk"].shape[-1] == 4
    for i in range(6):
        s = make_sample(data.task(3), EVAL_SEED, i, "eval", stream=3)
        for j, q in enumerate(s.queries):
            assert b["walk"][i, j].tolist() == q["walk"] and int(b["target"][i, j]) == q["terminal"]
            assert bool(b["outcome"][i, j]) == (q["outcome"] == "success")
    ids = node_ids(2070, "cpu")
    assert torch.equal(walk_ids(2070, "cpu"), ids)
    w = walk_ids(2070, "cpu", True)
    assert torch.equal(w[:-1], ids) and int(w[-1]) == DEAD_END
    try:
        walk_ids(DEAD_END, "cpu", True)
        raise AssertionError("dead_end accepted without ⊥ in the vocabulary")
    except ValueError:
        pass
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg(vocab_size=2070))
    with torch.no_grad():
        m.embed.weight[DEAD_END] = 10 * torch.nn.functional.normalize(torch.randn(32), dim=0)
    h = m.embed.weight[DEAD_END].detach().clone().expand(2, 1, 32)
    s_ = torch.randn(2, 1, 32)
    scale = rms(s_)
    v = handoff_vector(m, "hard", s_, h, scale, dead_end=True)
    e = m.embed.weight[DEAD_END].detach()
    assert torch.allclose(v[0, 0], e * (scale[0, 0] / rms(e[None]))[0], atol=1e-5)
    best = ids[m.head(h)[..., ids].argmax(-1)]
    assert torch.allclose(handoff_vector(m, "hard", s_, h, scale), m.embed(best) * (scale / rms(m.embed(best))),
                          atol=1e-5)
    try:
        frozen_readout(m, b["tokens"][:1], b["pos"][:1], 2, handoff="soft", dead_end=True)
        raise AssertionError("dead_end accepted with the soft handoff")
    except ValueError:
        pass


def test_halt_outcome():
    """walker.halt_outcome on scripted walks: a listed target repeated (success, also a wrong one),
    ⊥ repeated (failure), another node repeated (other), no fixed point (none); stop at the first
    k >= 2 equal to k - 1; with ⊥ terminal by rule, ⊥ ends the walk at once. halting_summary's
    correct: stopped on the terminal."""
    from looped_lm.dataset_generation.vocab import DEAD_END
    from looped_lm.extrap import walker as wk
    D = DEAD_END
    dec = torch.tensor([[5, 6, 100, 100, 100], [5, 6, D, D, D], [5, 6, 7, 7, 7], [5, 6, 7, 8, 9],
                        [5, 101, 101, 0, 0], [5, 5, 6, 6, 6], [D, 6, 7, 8, 9]])
    targets = torch.tensor([[100, 101]]).expand(7, 2)
    o, node, stop = wk.halt_outcome(dec, targets)
    S, F_, O, N = wk.SUCCESS, wk.FAILURE, wk.OTHER, wk.NONE
    assert o.tolist() == [S, F_, O, N, S, O, N] and stop.tolist() == [4, 4, 4, 0, 3, 2, 0]
    assert node.tolist() == [100, D, 7, 9, 101, 5, 9]
    o2, node2, stop2 = wk.halt_outcome(dec, targets, dead_terminal=True)
    assert o2.tolist() == [S, F_, O, N, S, O, F_] and stop2.tolist() == [4, 3, 4, 0, 3, 2, 1]
    terminal = torch.tensor([100, D, 100, 100, 100, D, D])
    success = torch.tensor([True, False, True, True, True, False, False])
    hs = wk.halting_summary(dec, targets, terminal, success)
    assert hs["success"]["n"] == 4 and hs["success"]["correct"] == 0.25 and hs["success"]["wrong_target"] == 0.25
    assert abs(hs["failure"]["correct"] - 1 / 3) < 1e-6 and abs(hs["failure"]["outcomes"]["other"] - 1 / 3) < 1e-6
    assert abs(wk.halting_summary(dec, targets, terminal, success, True)["failure"]["correct"] - 2 / 3) < 1e-6


def _fake_walker(cells: dict, halt: float, rule: float, bot: float = 1.0) -> dict:
    q = {"cells": dict(cells, **{"⊥ > ⊥": bot}),
         "halt": {sd: {"correct": halt} for sd in ("success", "failure")},
         "halt_rule": {sd: {"correct": rule} for sd in ("success", "failure")}}
    return {"depths": {"1": {"q0": q}}}


def test_walker_gate_and_proposal_run():
    """A tiny proposal run from a branching-1 checkpoint (11 new embedding rows: ⊥ and PROPOSE_VOCAB's
    tail) trains, checks and writes the grid with ⊥ in the hard decoder; walker.py on it: the own walk
    is reproduced exactly when its own decoded nodes are handed over as the teacher (an iteration
    reads the handed node alone), the summaries and the gate's fields, the CLI and the report with
    the curriculum; the gate at its line (0.98 passes), the fallback (only ⊥ > ⊥ below, halting with
    ⊥ terminal by rule passes) and the fail cases; refused configs and runs."""
    import contextlib
    import io
    from looped_lm.extrap import walker as wk
    with tempfile.TemporaryDirectory() as d:
        assert train(run_cfg(d, run_name="b1", grid=False, self_loops=True), tiny_cfg(), stop_after=1) == \
            {"interrupted_at": 1}
        ckpt = os.path.join(d, "b1", "ckpt_latest.pt")
        kw = dict(run_name="prop", init_from=ckpt, stages="1,2", edges=81, n_offset=2, edge_isolation=True,
                  isolate_targets=True, walk_supervision=True, frozen_context=True, handoff="hard",
                  grid_depth_max=3, **PROP)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = train(run_cfg(d, **kw), tiny_cfg())
        assert res["status"] == "completed" and "11 new embedding row(s)" in out.getvalue(), out.getvalue()[:400]
        rd = os.path.join(d, "prop")
        g = json.load(open(os.path.join(rd, "grid.json")))
        assert set(g["walk_tf"]) == {"1", "2", "3"} and g["n_max"] == 24
        model, t, data, _ = ex_grid.load_run(rd)
        assert data.proposal and data.absorbing_dead_end and model.config.vocab_size == 2070
        batch = eval_set(data, 2, 6)
        own = wk.walk_decode(model, batch, 6, "cpu", False, isolation(t), bs=4)
        again = wk.walk_decode(model, dict(batch, walk=own), 6, "cpu", False, isolation(t), teacher=True, bs=4)
        assert torch.equal(own[..., 1:], again[..., 1:])
        r = wk.walker_run(rd, "cpu", depths=(1, 2), samples=8, bs=4)
        assert r["n_max"] == 6 and r["n_long"] == 24 and r["curriculum"]["status"] == "completed"
        q = r["depths"]["2"]["q0"]
        assert set(q["cells"]) == {"k1", "k2", "k3", "t > t", "⊥ > ⊥"} and len(q["hop"]["pooled"]) == 6
        assert q["halt"]["success"]["n"] + q["halt"]["failure"]["n"] == 8 and r["depths"]["2"]["all"]["n"] == 32
        assert r["gate"]["case"] in ("pass", "fallback", "fail") and r["eval_seed"] == 12345
        from looped_lm.extrap.data import EVAL_SEED
        assert torch.equal(eval_set(data, 1, 4)["tokens"], eval_set(data, 1, 4, EVAL_SEED)["tokens"])
        assert not torch.equal(eval_set(data, 1, 4)["tokens"], eval_set(data, 1, 4, 23456)["tokens"])
        r2 = wk.walker_run(rd, "cpu", depths=(1,), samples=8, bs=4, eval_seed=23456)
        assert r2["eval_seed"] == 23456
        with contextlib.redirect_stdout(io.StringIO()) as rep2:
            wk.print_run(r2)
        assert "seed 23456 (never read by the stage checks)" in rep2.getvalue()
        jp = os.path.join(d, "walker.json")
        with contextlib.redirect_stdout(io.StringIO()):
            wk.main(["--runs", rd, "--out", jp, "--depths", "1,2", "--samples", "8", "--device", "cpu", "--bs", "4"])
        with contextlib.redirect_stdout(io.StringIO()) as rep:
            wk.main(["--out", jp, "--report"])
        assert "curriculum: completed" in rep.getvalue() and "**The gate:" in rep.getvalue()
        assert json.load(open(jp))["complete"]
        for bad in (os.path.join(d, "b1"),):
            try:
                wk.walker_run(bad, "cpu", depths=(1,), samples=4)
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        for bad in (dict(kw, absorbing_dead_end=False), dict(kw, handoff="soft", walk_target="frontier"),
                    dict(kw, walk_supervision=False), dict(kw, proposal=False, dead_end_terminals=False)):
            try:
                train(run_cfg(d, **dict(bad, run_name="bad")), tiny_cfg())
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
    ok = {"k1": 0.98, "k2": 1.0, "t > t": 0.99}
    assert wk.run_gate(_fake_walker(ok, 0.98, 0.98))["case"] == "pass"
    assert wk.run_gate(_fake_walker(ok, 0.5, 0.98, bot=0.97))["case"] == "fallback"
    assert wk.run_gate(_fake_walker(ok, 0.99, 0.97, bot=0.97))["case"] == "fail"
    assert wk.run_gate(_fake_walker(dict(ok, k1=0.979), 0.99, 0.99))["case"] == "fail"
    assert wk.run_gate(_fake_walker(ok, 0.979, 0.99))["case"] == "fail"
    runs = [{"gate": {"case": c}} for c in ("pass", "fallback", "pass")]
    assert wk.overall(runs)["verdict"].startswith("holds with the fallback")
    assert wk.overall(runs[:1] + runs[2:])["verdict"] == "holds"
    assert wk.overall(runs + [{"gate": {"case": "fail"}}])["verdict"] == "doesn't hold"



def _tiny_walker(d, name="w", step=5):
    """A random tiny proposal walker saved as a stage A run (stages 1,2: n_max 6)."""
    import dataclasses
    cfg = run_cfg(d, run_name=name, stages="1,2", edges=81, n_offset=2, edge_isolation=True, isolate_targets=True,
                  walk_supervision=True, frozen_context=True, handoff="hard", **PROP)
    torch.manual_seed(0)
    m = LoopedLM(tiny_cfg(vocab_size=2070, n_loops=6))
    rd = os.path.join(d, name)
    os.makedirs(rd)
    torch.save({"model": m.state_dict(), "model_config": m.config.to_dict(), "train_config": dataclasses.asdict(cfg),
                "step": step, "state": {}}, os.path.join(rd, "ckpt_latest.pt"))
    return rd


def test_exclusion_parts():
    """Stage B (docs/Bounded_Latent_Reasoning_plan.md): query 0 with queries 1-3 dropped gives the walker's
    exact outputs; o equals a full pass with the outer slot appended; the decision reads o' (with g = 0 it
    equals the decision from o, and W_f changes it); the walk after a switch, computed as query 0 with c',
    equals the appended query isolated from query 0 and O with query 0's position ids; c' is the generator's
    other child; the record, the outcomes and the pointer's decision; gradients reach every piece and
    none the walker; the arms' pieces; end to end equals the rule when the decisions are the rule's; the
    walker's step is checked."""
    from torch import nn
    from looped_lm.extrap import exclusion as ex
    from looped_lm.extrap.data import EVAL_SEED
    from looped_lm.extrap.frozen import frozen_readout, walk_ids
    from looped_lm.dataset_generation.vocab import ASK, DEAD_END
    with tempfile.TemporaryDirectory() as d:
        rd = _tiny_walker(d)
        model, t, data, n, step = ex.load_walker(rd, "cpu")
        assert n == 6 and step == 5 and not any(p.requires_grad for p in model.parameters())
        iso = isolation(t)
        batch = eval_set(data, 2, 6)
        prep = ex.prepare(batch, data.num_targets)
        p0, B = prep["p0"], len(prep["tok"])
        # 1. query 0 alone, against the full four-query walk
        wids = walk_ids(2070, "cpu", True)
        hs, dec = [], []

        def readout(k, h):
            hs.append(h[:, 0])
            dec.append(wids[model.head(h[:, 0])[..., wids].argmax(-1)])
        with torch.no_grad():
            frozen_readout(model, batch["tokens"], batch["pos"], n, readout, attention_mask(batch["tokens"], iso),
                           "hard", None, dead_end=True)
        keep = {}
        dec0, hs0 = ex.walk(model, prep["tok"], p0, n, iso, keep)
        assert torch.equal(dec0, torch.stack(dec, 1)) and torch.allclose(hs0, torch.stack(hs, 1), atol=1e-5)
        # 2. o: the outer slot appended to the sequence, embedding e_O
        heads = ex.Heads("main", 32, model.embed.weight[ASK])
        tok_ext = torch.cat([prep["tok"], torch.full((B, 1), ASK)], 1)
        mask = attention_mask(tok_ext, iso)
        assert bool(mask[:, 0, -1, :].all())
        with torch.no_grad():
            e, cos, sin = model.inputs(tok_ext)
            e[:, -1] = heads.e_o
            for blk in model.prelude:
                e = blk(e, cos, sin, mask)
            for blk in model.core:
                e = blk(e, cos, sin, mask)
            o = ex.outer_state(model, heads.e_o, keep, p0, B)
        assert torch.allclose(o, e[:, -1], atol=1e-5)
        # 3. the decision reads o'
        forced = torch.tensor([0, 1, 0, 1, 0, 1])
        r_off = ex.forward(model, heads, prep, n, iso, False, outcome=forced, gate_off=True)
        keys = ex.edge_keys(model, prep["src"], prep["dst"])
        assert torch.equal(r_off["o2"], r_off["o"])
        assert torch.allclose(r_off["alpha"], heads.pointer(r_off["o"], keys))
        r1 = ex.forward(model, heads, prep, n, iso, False, outcome=forced)
        with torch.no_grad():
            heads.w_f.weight.mul_(5.0)
        r2 = ex.forward(model, heads, prep, n, iso, False, outcome=forced)
        r2_off = ex.forward(model, heads, prep, n, iso, False, outcome=forced, gate_off=True)
        assert not torch.allclose(r1["alpha"], r2["alpha"]) and not torch.allclose(r1["o2"], r1["o"])
        assert torch.allclose(r2_off["alpha"], r_off["alpha"])
        # 4. the walk after a switch: query 0 with c', against the appended query (isolated, query 0's ids)
        tok2 = prep["tok"].clone()
        tok2[:, p0 - 1] = prep["other"]
        dec2, hs2 = ex.walk(model, tok2, p0, n, iso)
        q2 = tok2[:, p0 - 4:p0 + 1]
        app = torch.cat([prep["tok"], torch.full((B, 2), ASK), q2], 1)
        S = app.shape[1]
        ids = torch.cat([torch.arange(p0 + 3), torch.arange(p0 - 4, p0 + 1)])
        m2 = attention_mask(app, iso).clone()
        m2[:, :, p0 + 3:, :] = False
        m2[:, :, p0 + 3:, :p0 - 4] = True
        m2[:, :, p0 + 3:, p0 + 3:] = torch.tril(torch.ones(5, 5, dtype=torch.bool))

        class Rot(nn.Module):
            def __init__(self, rot):
                super().__init__()
                self.rot = rot

            def forward(self, L):
                c, s_ = self.rot(int(ids.max()) + 1)
                return c[ids[:L]], s_[ids[:L]]
        rot = model.rotary
        model.rotary = Rot(rot)
        hs_app = []
        try:
            with torch.no_grad():
                frozen_readout(model, app, torch.full((B, 1), S - 1), n, lambda k, h: hs_app.append(h[:, 0]), m2,
                               "hard", None, dead_end=True)
        finally:
            model.rotary = rot
        assert torch.allclose(torch.stack(hs_app, 1), hs2, atol=1e-5)
        # 5. c' is the generator's other child of x
        task = data.task(2)
        for i in range(B):
            q = make_sample(task, EVAL_SEED, i, "eval", stream=2).queries[0]
            assert {int(prep["c"][i]), int(prep["other"][i])} == set(q["branch_order"])
            assert int(prep["true_target"][i]) == q["target"]
        ok = prep["true_success"]
        assert bool(ok.any()) and bool((~ok).any())
        assert torch.equal(prep["true_target"][ok], prep["terminal"][ok]) and bool((prep["terminal"][~ok] == DEAD_END).all())
        # 5b. end to end on real targets: with the walks replaced by the graph's own (an oracle walker), the
        # rule pipeline and the single walk are exact, and end to end counts the right decisions
        from looped_lm.dataset_generation.vocab import TARGETS as _T

        def oracle(tok, p0_, n_):
            t0 = int((tok[0] == _T).int().argmax())
            src, dst = tok[:, 1:t0:3], tok[:, 3:t0:3]
            node, out_ = tok[:, p0_ - 1], []
            for _ in range(n_):
                out_.append(node)
                node = (dst * (src == node[:, None])).sum(1)
            return torch.stack(out_, 1)
        real_walk = ex.walk

        def fake_walk(model_, tok, p0_, n_, isolate, keep=None):
            return oracle(tok, p0_, n_), real_walk(model_, tok, p0_, n_, isolate, keep)[1]
        ex.walk = fake_walk
        try:
            big = eval_set(data, 2, 24)
            arr = ex.evaluate_set(model, heads, big, n, iso, data.num_targets, False, 8, True)
        finally:
            ex.walk = real_walk
        sm = ex.summarize(arr)
        assert sm["n_unresolved"] == 0 and sm["rule"] == 1.0 and sm["single_walk"] == 1.0
        right = ((arr["outcome"] == ex.O_SUCCESS) & (arr["decision"] == arr["c"])) | \
                ((arr["outcome"] == ex.O_FAILURE) & (arr["decision"] == arr["other"]))
        assert torch.equal(arr["outcome"] == ex.O_SUCCESS, arr["true_success"])
        assert abs(sm["end_to_end"] - right.float().mean().item()) < 1e-9
        # 6. the record, the outcomes, the pointer's decision
        assert ex.record_mask(torch.tensor([0, 2]), 3).tolist() == [[True] * 3, [True, True, False]]
        tg = torch.tensor([[7, 8]] * 4)
        o3, _, _ = ex.outcome_of(torch.tensor([[5, 7, 7], [5, DEAD_END, DEAD_END], [5, 6, 6], [5, 6, 5]]), tg)
        assert o3.tolist() == [ex.O_SUCCESS, ex.O_FAILURE, ex.O_UNRESOLVED, ex.O_UNRESOLVED]
        assert ex.decide(torch.tensor([[0.3, 0.3, 0.4]]), torch.tensor([[9, 9, 4]])).tolist() == [9]
        # 7. gradients: every piece, never the walker
        before = {k: v.clone() for k, v in model.state_dict().items()}
        r = ex.forward(model, heads, prep, n, iso, False, outcome=forced)
        loss = ex.decision_loss(r, prep)
        loss.backward()
        assert all(p.grad is None for p in model.parameters())
        for name, p_ in heads.named_parameters():
            assert p_.grad is not None and float(p_.grad.abs().sum()) > 0, name
        opt = torch.optim.AdamW(heads.parameters(), lr=1e-2)
        opt.step()
        assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
        r_unr = ex.forward(model, heads, prep, n, iso, False, outcome=torch.full((B,), ex.O_UNRESOLVED))
        assert float(ex.decision_loss(r_unr, prep).detach()) == 0.0
        # 8. the arms' pieces
        names = lambda arm: {k.split(".")[0] for k, _ in ex.Heads(arm, 32, model.embed.weight[ASK]).named_parameters()}  # noqa: E731
        assert names("main") == {"u", "e_o", "gate", "w_f", "fb_norm", "fb_q", "fb_k", "fb_v", "q_norm", "q", "k"}
        assert names("flag") == {"u", "e_o", "gate", "w_f", "q_norm", "q", "k"}
        assert names("control") == {"u", "q_norm", "q", "k"}
        for arm in ("flag", "control"):
            h_ = ex.Heads(arm, 32, model.embed.weight[ASK])
            ex.decision_loss(ex.forward(model, h_, prep, n, iso, False, outcome=forced), prep).backward()
            assert all(p_.grad is not None for p_ in h_.parameters())
        # 9. end to end with the rule's decisions equals the rule
        oc = torch.tensor([0, 0, 1, 1, 2, 2])
        c, other = torch.arange(6), torch.arange(6) + 10
        fake = {"outcome": oc, "decision": torch.where(oc == 0, c, torch.where(oc == 1, other, 99)), "c": c, "other": other,
                "true_success": torch.tensor([1, 0, 0, 1, 1, 0]).bool(), "depth": torch.ones(6),
                "x_mass": torch.ones(6), "x_other_mass": torch.ones(6), "x_c_mass": torch.zeros(6),
                "first_ok": torch.tensor([1, 0, 0, 1, 1, 0]).bool(), "second_ok": torch.tensor([0, 1, 1, 0, 1, 1]).bool(),
                "loss": torch.zeros(6)}
        sm = ex.summarize(fake)
        assert abs(sm["end_to_end"] - 1 / 3) < 1e-6 and sm["end_to_end"] == sm["rule"]
        assert sm["keeping"] == sm["switching"] == 1.0
        assert sm["single_walk"] == 1.0 and sm["n_unresolved"] == 2
        assert ex.run_case(sm)["case"] == "pass"
        assert ex.run_case(dict(sm, keeping=0.979))["failing"] == ["keeping"]
        assert ex.run_case(dict(sm, end_to_end=sm["rule"] - 0.021))["failing"] == ["end_to_end"]
        fd = ex.failures(sm)
        assert fd["n"] == 2 and fd["decision"] == {"c": 0.0, "c'": 1.0, "neither": 0.0}
        assert fd["mass"] == {"x > c'": 1.0, "x > c": 0.0, "else": 0.0}
        assert ex.failures(dict(sm, n_failure=0, switching=None))["mass"] is None
        # 10. the walker's step
        for bad in (dict(expected_step=6),):
            try:
                ex.load_walker(rd, "cpu", **bad)
                raise AssertionError("accepted a walker at another step")
            except ValueError:
                pass
        gated = _tiny_walker(d, name="blrA_s0", step=7499)
        try:
            ex.load_walker(gated, "cpu")
            raise AssertionError("accepted blrA_s0 at step 7499")
        except ValueError:
            pass


def test_exclusion_pointer_hops():
    """The fallback readout (pointer_hops 2): hop 1 attending fully to x > c returns E(x), and that is what
    hop 2's query reads; gradients reach both hops in every arm; with one hop the pieces and the readout are
    the first attempt's."""
    from looped_lm.extrap import exclusion as ex
    from looped_lm.dataset_generation.vocab import ASK
    torch.manual_seed(0)
    E = torch.randn(12, 8)
    src, dst = torch.tensor([[1, 1, 2, 3]]), torch.tensor([[4, 5, 6, 7]])     # x = 1 > c = 4, x > c' = 5, ...
    onehot = torch.tensor([[1.0, 0, 0, 0]])
    assert torch.equal(ex.read_sources(onehot, src, E), E[1][None])
    assert torch.allclose(ex.read_sources(torch.tensor([[0.5, 0, 0.5, 0]]), src, E), (E[1] + E[2])[None] / 2)
    with tempfile.TemporaryDirectory() as d:
        rd = _tiny_walker(d)
        model, t, data, n, _ = ex.load_walker(rd, "cpu")
        iso = isolation(t)
        prep = ex.prepare(eval_set(data, 2, 6), data.num_targets)
        forced = torch.tensor([0, 1, 0, 1, 0, 1])
        Em = model.embed.weight.detach().float()
        for arm in ex.ARMS:
            h2 = ex.Heads(arm, 32, model.embed.weight[ASK], hops=2)
            names = {k.split(".")[0] for k, _ in h2.named_parameters()}
            assert {"h1_norm", "h1_q", "h1_k", "r_norm"} <= names
            r = ex.forward(model, h2, prep, n, iso, False, outcome=forced)
            assert r["alpha1"] is not None and torch.allclose(r["alpha1"].sum(1), torch.ones(6))
            ex.decision_loss(r, prep).backward()
            for name, p_ in h2.named_parameters():
                assert p_.grad is not None and float(p_.grad.abs().sum()) > 0, (arm, name)
            # hop 1 forced onto x > c: hop 2's query reads E(x)
            xc = (prep["src"] == prep["x"][:, None]) & (prep["dst"] == prep["c"][:, None])
            h2.hop1 = lambda qin, keys, m=xc: m.float()
            r = ex.forward(model, h2, prep, n, iso, False, outcome=forced)
            assert torch.allclose(ex.read_sources(r["alpha1"], prep["src"], Em), Em[prep["x"]])
            qin = r["o2"] if arm != "control" else None
            if qin is not None:
                keys = ex.edge_keys(model, prep["src"], prep["dst"])
                assert torch.allclose(r["alpha"], h2.pointer(qin, keys, Em[prep["x"]]))
        h1 = ex.Heads("main", 32, model.embed.weight[ASK], hops=1)
        assert not any(k.startswith(("h1_", "r_norm")) for k in h1.state_dict()) and h1.q.in_features == 32
        r = ex.forward(model, h1, prep, n, iso, False, outcome=forced)
        assert r["alpha1"] is None
        assert torch.allclose(r["alpha"], h1.pointer(r["o2"], ex.edge_keys(model, prep["src"], prep["dst"])))
        for bad in (0, 3):
            try:
                ex.Heads("main", 32, model.embed.weight[ASK], hops=bad)
                raise AssertionError(f"accepted hops {bad}")
            except ValueError:
                pass


def test_exclusion_binary_decision():
    """The binary decision (--decision binary): a 2-way readout, keep decides c and switch c'; the loss is
    the cross-entropy on the observed outcome's label; gradients reach every piece of each arm and never the
    walker; each arm learns keep after success and switch after failure on a fixed batch; refused with two
    pointer hops."""
    from looped_lm.extrap import exclusion as ex
    from looped_lm.dataset_generation.vocab import ASK
    with tempfile.TemporaryDirectory() as d:
        rd = _tiny_walker(d)
        model, t, data, n, _ = ex.load_walker(rd, "cpu")
        iso = isolation(t)
        prep = ex.prepare(eval_set(data, 2, 8), data.num_targets)
        forced = torch.tensor([0, 1, 0, 1, 0, 1, 2, 2])
        want = {"main": {"u", "e_o", "gate", "w_f", "fb_norm", "fb_q", "fb_k", "fb_v", "bin_norm", "bin"},
                "flag": {"u", "e_o", "gate", "w_f", "bin_norm", "bin"}, "control": {"u", "bin_norm", "bin"}}
        for arm in ex.ARMS:
            torch.manual_seed(0)
            h = ex.Heads(arm, 32, model.embed.weight[ASK], decision="binary")
            assert {k.split(".")[0] for k, _ in h.named_parameters()} == want[arm]
            r = ex.forward(model, h, prep, n, iso, False, outcome=forced)
            assert r["alpha"] is None and r["logits2"].shape == (8, 2)
            assert torch.equal(r["decision"], torch.where(r["logits2"].argmax(-1) == 1, prep["other"], prep["c"]))
            want_loss = torch.nn.functional.cross_entropy(r["logits2"][:6], (forced[:6] == 1).long())
            loss = ex.decision_loss(r, prep)
            assert torch.allclose(loss, want_loss, atol=1e-6)
            loss.backward()
            assert all(p_.grad is None for p_ in model.parameters())
            for name, p_ in h.named_parameters():
                assert p_.grad is not None and float(p_.grad.abs().sum()) > 0, (arm, name)
            opt = torch.optim.Adam(h.parameters(), lr=1e-2)
            for _ in range(150):
                opt.zero_grad()
                ex.decision_loss(ex.forward(model, h, prep, n, iso, False, outcome=forced), prep).backward()
                opt.step()
            r = ex.forward(model, h, prep, n, iso, False, outcome=forced)
            assert torch.equal(r["decision"][:6], r["label"][:6]), arm
        for bad in (dict(decision="x"), dict(decision="binary", hops=2)):
            try:
                ex.Heads("main", 32, model.embed.weight[ASK], **bad)
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
    assert ex._f(-0.0004) == "0.000" and ex._f(-0.0006) == "-0.001" and ex._f(None) == "–"
    sm = {"n_failure": 10, "switching": 0.6, "neither_after_failure": 0.4000001, "x_mass": None}
    f = ex.failures(sm)
    assert f["decision"]["c"] == 0.0 and f["mass"] is None


def test_exclusion_training_and_report():
    """A stage B run on a tiny walker: interrupted and resumed, completed with the score (a seed the checks
    never read) and the run's case; the three arms of one seed in the report; the bench; refused configs."""
    import contextlib
    import io
    from looped_lm.extrap import exclusion as ex
    from looped_lm.extrap.data import EVAL_SEED
    with tempfile.TemporaryDirectory() as d:
        rd = _tiny_walker(d)
        kw = dict(walker=rd, out_dir=d, steps=4, check_interval=2, check_samples=8, score_samples=8, depths="1,2",
                  batch_size=8, num_workers=0, device="cpu", log_interval=1, ckpt_interval=100, eval_bs=4)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert ex.train(ex.ExclusionConfig(run_name="m", **kw), stop_after=2) == {"interrupted_at": 2}
            res = ex.train(ex.ExclusionConfig(run_name="m", **kw))
        assert "resumed" in out.getvalue() and res["status"] == "completed" and res["end_step"] == 4
        assert res["score"]["seed"] == ex.SCORE_SEED != EVAL_SEED and set(res["score"]["depths"]) == {"1", "2"}
        p = res["score"]["pooled"]
        assert p["n"] == 16 and {"end_to_end", "rule", "single_walk", "keeping", "x_mass"} <= set(p)
        assert res["case"] in ("pass", "fail")
        rows = [json.loads(x) for x in open(os.path.join(d, "m", "metrics.jsonl"))]
        assert [r["step"] for r in rows if "check" in r] == [2, 4]
        assert ex.train(ex.ExclusionConfig(run_name="m", **kw)) == res
        # rescore from the final weights, also a run saved before pointer_hops existed
        ckp = os.path.join(d, "m", "ckpt_latest.pt")
        ck = torch.load(ckp, weights_only=False)
        del ck["config"]["pointer_hops"]
        torch.save(ck, ckp)
        with contextlib.redirect_stdout(io.StringIO()):
            rs = ex.rescore(os.path.join(d, "m"), "cpu", 4)
        assert rs["rescored"] == "true targets" and rs["score"]["seed"] == ex.SCORE_SEED and rs["end_step"] == 4
        assert json.load(open(os.path.join(d, "m", "result_scoring1.json")))["score"] == res["score"]
        assert json.load(open(os.path.join(d, "m", "result.json")))["rescored"] == "true targets"
        with contextlib.redirect_stdout(io.StringIO()):
            ex.rescore(os.path.join(d, "m"), "cpu", 4)
        assert json.load(open(os.path.join(d, "m", "result_scoring1.json")))["score"] == res["score"]
        with contextlib.redirect_stdout(io.StringIO()):
            r2 = ex.train(ex.ExclusionConfig(run_name="h2", pointer_hops=2, score_seed=45678, **kw))
        assert r2["pointer_hops"] == 2 and r2["score"]["seed"] == 45678 and "hop1" in r2["score"]["pooled"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ex.print_run(r2)
        assert "the two hops" in out.getvalue() and "pointer hops 2" in out.getvalue()
        try:
            ex.compare([res, r2])
            raise AssertionError("compared runs with different pointer_hops")
        except ValueError:
            pass
        with contextlib.redirect_stdout(io.StringIO()):
            r3 = ex.train(ex.ExclusionConfig(run_name="b3", decision="binary", score_seed=56789, **kw))
        assert r3["decision"] == "binary" and r3["score"]["seed"] == 56789
        p3 = r3["score"]["pooled"]
        assert p3["x_mass"] is None and set(p3["p_switch"]) == {"success", "failure"} and "end_to_end" in p3
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ex.print_run(r3)
            ex.main(["--report", os.path.join(d, "b3"), "--checks", os.path.join(d, "b3")])
        assert "decision binary" in out.getvalue() and "failures at each check" in out.getvalue()
        try:
            ex.compare([res, r3])
            raise AssertionError("compared runs with different decisions")
        except ValueError:
            pass
        for arm in ("flag", "control"):
            ex.train(ex.ExclusionConfig(run_name=arm, arm=arm, **kw))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c = ex.report([os.path.join(d, x) for x in ("control", "m", "flag")])
        assert c["complete"] and set(c["seeds"][0]) == {"main", "flag", "control"}
        assert "Test 1:" in out.getvalue() and "| all |" in out.getvalue()
        assert "failures, the final checkpoint" in out.getvalue()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ex.main(["--report", os.path.join(d, "m"), "--checks", os.path.join(d, "m")])
        assert "failures at each check" in out.getvalue() and "| 2 | " in out.getvalue() and "| 4 | " in out.getvalue()
        fake = [{"seed": 0, "arm": a, "case": "pass", "score": {"pooled": {"keeping": 0.99, "switching": 0.99 - dk,
                                                                         "end_to_end": 0.97}}}
                for a, dk in (("main", 0.0), ("flag", 0.01), ("control", 0.05))]
        cc = ex.compare(fake)
        assert cc["verdict"] == "holds" and not cc["seeds"][0]["control"]["within"]
        assert ex.compare([fake[0], dict(fake[1], score={"pooled": dict(keeping=0.99, switching=0.97, end_to_end=0.97)})])[
            "verdict"] == "doesn't hold"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert "step_ms" in ex.train(ex.ExclusionConfig(**dict(kw, bench_steps=2, bench_samples=4)))
        assert "bench check at step 0 (8 samples" in out.getvalue() and "bench check at step 2 " in out.getvalue()
        assert not os.path.exists(os.path.join(d, "bench"))
        for bad in (dict(arm="x"), dict(score_seed=EVAL_SEED), dict(steps=3), dict(walker=""), dict(pointer_hops=3),
                    dict(decision="x"), dict(decision="binary", pointer_hops=2)):
            try:
                ex.ExclusionConfig(run_name="bad", **dict(kw, **bad)).validate()
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        assert ex.parse_args(["--walker", rd, "--run_name", "r", "--steps", "10"]).steps == 10


def test_retention_generator():
    """Stage C's graphs (retention_data.py): stage A's prompt layout with "Q: x try b1 ?"; x's children b1
    and a1; a1's four children the exits, each reaching its own listed target in d hops; the dead end
    reaching ⊥ in w hops; one "⊥ > ⊥"; the marked edge on the dead end, j uniform over 1 ... w (⊥'s edge
    included); the distractor marks on other dead ends, never in the tokens; the tokens the same for every
    key; the correct candidate uniform, the mapping uniform over all 24; deterministic; the eval sets."""
    import numpy as np
    from looped_lm.extrap import retention_data as rd
    from looped_lm.dataset_generation.vocab import ARROW, CLOSE, DEAD_END, OPEN, PROPOSE, QUERY
    for edges in (160, 81):
        t0 = 1 + 3 * edges
        for i in range(30):
            s = rd.lock_sample("train", 3, i, edges, 8)
            tok, w, d = s["tok"], s["w"], s["d"]
            assert len(tok) == rd.prompt_len(edges, 8) and tok[t0] == TARGETS and (tok[2:t0:3] == ARROW).all()
            assert tok[-5:].tolist() == [QUERY, s["x"], PROPOSE, s["b"][0], ASK]
            assert not np.isin([OPEN, CLOSE], tok).any()
            src, dst = tok[1:t0:3], tok[3:t0:3]
            out = lambda u: sorted(dst[src == u].tolist())  # noqa: E731
            assert out(s["x"]) == sorted([s["b"][0], s["a1"]]) and out(s["a1"]) == sorted(s["exits"].tolist())
            assert ((src == DEAD_END) & (dst == DEAD_END)).sum() == 1
            listed = tok[t0 + 1:t0 + 9].tolist()
            node, walk1 = s["b"][0], [s["b"][0]]
            for _ in range(w):
                node = out(node)[0]
                walk1.append(node)
            assert node == DEAD_END and walk1 == s["walk1"][:w + 1].tolist() and s["b"][:w].tolist() == walk1[:w]
            assert 1 <= s["j"] <= w and (s["mark_src"], s["mark_dst"]) == (walk1[s["j"] - 1], walk1[s["j"]])
            for k in range(4):
                node, chain = s["exits"][k], [s["exits"][k]]
                for _ in range(d):
                    node = out(node)[0]
                    chain.append(node)
                assert out(node) == [node] and node in listed and node == s["exit_targets"][k]
                assert chain == s["walk2"][k][:d + 1].tolist()
            assert len(set(s["exit_targets"].tolist())) == 4 and s["kstar"] == s["sigma"][s["istar"]]
            lock = set(walk1) | {s["x"], s["a1"]} | set(s["walk2"].flatten().tolist())
            for ms, md, decoy in s["marks"].tolist():
                if ms < 0:
                    continue
                assert ((src == ms) & (dst == md)).any() and ms not in lock and 0 <= decoy < 4
            again = rd.lock_sample("train", 3, i, edges, 8)
            assert all(np.array_equal(np.asarray(again[k]), np.asarray(s[k])) for k in s)
    base = rd.lock_sample("train", 5, 0)
    keys = [rd.lock_sample("train", 5, 0, key_seed=k) for k in range(8)]
    assert all(np.array_equal(k["tok"], base["tok"]) and np.array_equal(k["marks"], base["marks"]) for k in keys)
    assert len({(k["istar"], tuple(k["sigma"].tolist())) for k in keys}) > 1
    b = rd.lock_set(777, 4, 2000, 160, 8)
    assert (b["w"] == 4).all() and set(b["d"].tolist()) == {1, 2, 3, 4}
    for x, lo, hi in ((b["j"] - 1, 400, 600), (b["istar"], 400, 600)):
        counts = torch.bincount(x, minlength=4)
        assert counts.min() >= lo and counts.max() <= hi, counts
    perms = {tuple(p) for p in b["sigma"].tolist()}
    sig = torch.tensor([hash(tuple(p)) for p in b["sigma"].tolist()])
    assert len(perms) == 24 and min(int((sig == hash(p)).sum()) for p in perms) >= 40
    tr = rd.lock_batch("train", 0, 0, 200, 160, 8)
    assert set(tr["w"].tolist()) == set(tr["d"].tolist()) == {1, 2, 3, 4}
    pre = rd.lock_set(777, 3, 5, 160, 8, same_depth=True)
    assert (pre["w"] == 3).all() and (pre["d"] == 3).all()
    stream = iter(rd.LockStream(0, 4, 2, 160, 8))
    assert torch.equal(next(stream)["tok"], rd.lock_batch("train", 0, 8, 4, 160, 8)["tok"])


def test_retention_parts():
    """Stage C (docs/Bounded_Latent_Reasoning_plan.md): the visit (iteration j decoded b_j, j + 1 b_{j+1});
    the key added to entry j + 1 only where visited, at the entry's RMS; the walk the same for every key;
    with the keyed entry masked, o' and the decision are the same for every key (so an arm that doesn't
    read the keyed entry is at chance by construction); the decision reads o' (g = 0: the decision from o;
    W_f changes it); the matched feedback swap; the candidates' order permutes the scores; C2's implied
    key the same under all 24 mappings; gradients reach every piece of each arm and never the walker; the
    pieces and their sizes; main and the oracle learn the lock on a fixed batch; the precondition's sets;
    walk 2."""
    from looped_lm.extrap import exclusion as ex
    from looped_lm.extrap import retention as rt
    from looped_lm.extrap import retention_data as rd
    from looped_lm.extrap.frozen import rms
    from looped_lm.dataset_generation.vocab import DEAD_END
    W = 256
    sizes = {("c1", "main"): 591616, ("c2", "main"): 592640, ("c1", "oracle"): 131328, ("c2", "oracle"): 132352,
             ("c1", "pooling"): 395008, ("c2", "pooling"): 396032}
    for (v, a), want in sizes.items():
        assert sum(p.numel() for p in rt.Heads(v, a, W, torch.zeros(W)).parameters()) == want, (v, a)
    names = {"main": {"e_o", "u", "gate", "w_f", "fb_norm", "fb_v", "fb_q", "fb_k", "r_norm", "r_q", "r_k"},
             "pooling": {"e_o", "u", "gate", "w_f", "fb_norm", "fb_v", "r_norm", "r_q", "r_k"},
             "oracle": {"r_norm", "r_q", "r_k"}}
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = ex.load_walker(wd, "cpu")
        iso, nt, E = isolation(t), data.num_targets, t["edges"]
        bt = rd.lock_set(4242, 2, 8, E, nt)
        B = len(bt["tok"])
        # the visit and the key
        dec = torch.full((B, n), DEAD_END)
        dec[torch.arange(B), bt["j"] - 1] = bt["mark_src"]
        dec[torch.arange(B), bt["j"]] = bt["mark_dst"]
        none = torch.zeros(B, dtype=torch.long)
        assert rt.visited_of(dec, bt, none).all() and rt.visited_of(dec, bt, bt["j"] + 1).all()
        assert not rt.visited_of(dec, bt, bt["j"]).any()          # stopped before the crossing
        dec[0, bt["j"][0]] = bt["mark_src"][0]
        assert not rt.visited_of(dec, bt, none)[0] and rt.visited_of(dec, bt, none)[1:].all()
        hs = torch.randn(B, n, 32)
        k = torch.randn(B, 32)
        vis = torch.arange(B) % 2 == 0
        rec = rt.attach_key(hs, bt["j"], vis, k)
        diff = (rec - hs).abs().sum(-1) > 0
        at = torch.zeros(B, n, dtype=torch.bool)
        at[torch.arange(B), bt["j"]] = True
        assert torch.equal(diff, at & vis[:, None])
        added = (rec - hs)[at & vis[:, None]]
        assert torch.allclose(rms(added), rms(hs[at & vis[:, None]]), rtol=1e-4)

        def rekey(b, i):
            """The same graph with candidate i correct."""
            istar = torch.full_like(b["istar"], i)
            return dict(b, istar=istar, kstar=b["sigma"].gather(1, istar[:, None])[:, 0])
        for v in rt.VARIANTS:
            for arm in rt.ARMS:
                torch.manual_seed(0)
                h = rt.Heads(v, arm, 32, model.embed.weight[ASK])
                assert {nm.split(".")[0] for nm, _ in h.named_parameters()} == names[arm] | ({"keys"} if v == "c2" else set())
                r = rt.forward(model, h, bt, n, iso, nt, False, force_visit=True)
                assert r["scores"].shape == (B, 4) and r["labelled"].all()
                rs = [rt.forward(model, h, rekey(bt, i), n, iso, nt, False, force_visit=True) for i in range(4)]
                assert all(torch.equal(x["dec"], rs[0]["dec"]) and torch.equal(x["stop"], rs[0]["stop"]) for x in rs)
                assert any(not torch.allclose(x["o2"], rs[0]["o2"]) for x in rs[1:])
                if arm != "oracle":
                    ms = [rt.forward(model, h, rekey(bt, i), n, iso, nt, False, force_visit=True, mask_keyed=True)
                          for i in range(4)]
                    assert all(torch.equal(x["o2"], ms[0]["o2"]) for x in ms)
                    if v == "c1":   # C2's candidates are the keys, the same for every key too
                        assert all(torch.equal(x["choice"], ms[0]["choice"]) for x in ms)
                    r0 = rt.forward(model, h, bt, n, iso, nt, False, force_visit=True, gate_off=True)
                    _, cand = rt.key_vectors(model, h, bt)
                    assert torch.allclose(r0["scores"], h.readout(r0["o"], cand))
                    swap = rt.forward(model, h, rekey(bt, 1), n, iso, nt, False, force_visit=True, f_override=rs[3]["f"])
                    assert torch.allclose(swap["scores"], rs[3]["scores"]) and torch.equal(swap["choice"], rs[3]["choice"])
                    with torch.no_grad():
                        h.w_f.weight.add_(0.5)
                    assert not torch.allclose(rt.forward(model, h, bt, n, iso, nt, False, force_visit=True)["scores"],
                                              r["scores"])
                    with torch.no_grad():
                        h.w_f.weight.sub_(0.5)
                pi = torch.tensor([2, 0, 3, 1])
                inv = torch.argsort(pi)
                bp = dict(bt, exits=bt["exits"][:, pi], sigma=bt["sigma"][:, pi], exit_targets=bt["exit_targets"][:, pi],
                          walk2=bt["walk2"][:, pi], istar=inv[bt["istar"]])
                rp = rt.forward(model, h, bp, n, iso, nt, False, force_visit=True)
                assert torch.allclose(rp["scores"], r["scores"][:, pi], atol=1e-5)
                if v == "c2":
                    ik = rt.implied_keys(h, r["o2"])
                    assert (ik == ik[:, :1]).all()
                    best = h.readout(r["o2"], h.keys(torch.arange(4).expand(B, -1))).argmax(-1)
                    assert torch.equal(ik[:, 0], best)
                h.zero_grad()
                rt.decision_loss(rt.forward(model, h, bt, n, iso, nt, False, force_visit=True), bt).backward()
                assert all(p.grad is None for p in model.parameters())
                for nm, p in h.named_parameters():
                    assert p.grad is not None and float(p.grad.abs().sum()) > 0, (v, arm, nm)
                if arm == "pooling":
                    continue
                opt = torch.optim.Adam(h.parameters(), lr=1e-2)
                for _ in range(300):
                    opt.zero_grad()
                    rt.decision_loss(rt.forward(model, h, bt, n, iso, nt, False, force_visit=True), bt).backward()
                    opt.step()
                assert torch.equal(rt.forward(model, h, bt, n, iso, nt, False, force_visit=True)["choice"], bt["istar"]), (v, arm)
        # without force_visit, the loss reads the visited samples only
        h = rt.Heads("c1", "main", 32, model.embed.weight[ASK])
        r = rt.forward(model, h, bt, n, iso, nt, False)
        assert torch.equal(r["labelled"], r["visited"]) and torch.equal(r["visited"], rt.visited_of(r["dec"], bt, r["stop"]))
        # walk 2: from the correct exit, as an explicit walk of "Q: a1 try e* ?"
        tok2 = bt["tok"].clone()
        p0 = tok2.shape[1] - 1
        tok2[:, p0 - 3], tok2[:, p0 - 1] = bt["a1"], bt["exits"].gather(1, bt["istar"][:, None])[:, 0]
        dec2, _ = ex.walk(model, tok2, p0, n, iso)
        _, node2, stop2 = ex.outcome_of(dec2, rd_listed(tok2, nt))
        want = (stop2 > 0) & (node2 == bt["exit_targets"].gather(1, bt["istar"][:, None])[:, 0])
        assert torch.equal(rt.walk2_ok(model, bt, bt["istar"], n, iso, nt, False), want)
        # the precondition's set
        pb = rt.precondition_batch(4242, 3, 5, E, nt)
        assert pb["tokens"].shape[0] == 25 and pb["walk"].shape == (25, 1, 4) and pb["outcome"][:5].sum() == 0
        assert (pb["outcome"][5:] == 1).all() and (pb["target"][:5] == DEAD_END).all()
        ps = rd.lock_set(4242, 3, 5, E, nt, same_depth=True)
        assert torch.equal(pb["tokens"][5:10, p0 - 1], ps["exits"][:, 0]) and (pb["tokens"][5:, p0 - 3] == ps["a1"].repeat(4)).all()
        assert torch.equal(pb["target"][5:10, 0], ps["exit_targets"][:, 0])


def rd_listed(tok, nt):
    from looped_lm.extrap.cot import listed_targets
    return listed_targets(tok, nt)


def test_retention_training_and_report():
    """Stage C's runs: training writes the config, the metrics, the checkpoint and the result (the visit
    rate, the conditional and overall accuracy, end to end and its ceiling, per w, per (w, j) and per
    distance); resume after an interruption; the oracle and pooling arms; the precondition (stage A's gate
    on stage C graphs); the bench; the report with the verdicts per variant and the checks; refusals."""
    import contextlib
    import io
    from looped_lm.extrap import retention as rt
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, check_samples=3, score_samples=3, log_interval=1,
                  ckpt_interval=100, num_workers=0, device="cpu", batch_size=4, warmup_steps=2, eval_bs=8)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r1 = rt.train(rt.RetentionConfig(run_name="c1m", variant="c1", arm="main", **kw))
            assert rt.train(rt.RetentionConfig(run_name="c2o", variant="c2", arm="oracle", **kw),
                            stop_after=2) == {"interrupted_at": 2}
            r2 = rt.train(rt.RetentionConfig(run_name="c2o", variant="c2", arm="oracle", **kw))
            r3 = rt.train(rt.RetentionConfig(run_name="c1p", variant="c1", arm="pooling", **kw))
            pre = rt.train(rt.RetentionConfig(run_name="pre", precondition=True, pre_samples=3, **kw))
            bench = rt.train(rt.RetentionConfig(run_name="", bench_steps=2, variant="c2", arm="main", **kw))
        assert "resumed" in out.getvalue() and bench["step_ms"] > 0
        assert r2["end_step"] == 4 and r2["criterion"] == "overall >= 0.98" and r1["criterion"] == "conditional >= 0.9"
        for r in (r1, r2, r3):
            p = r["score"]["pooled"]
            assert r["case"] in ("pass", "fail") and p["n"] == 12 and set(r["score"]["by_w"]) == {"1", "2", "3", "4"}
            assert {"visit_rate", "conditional", "overall", "end_to_end", "ceiling", "by_j", "by_distance",
                    "loss_visited", "loss_unvisited", "n_unvisited"} <= set(p)
            nv = p["n_unvisited"]
            if 0 < nv < p["n"]:
                mix = (p["loss_visited"] * (p["n"] - nv) + p["loss_unvisited"] * nv) / p["n"]
                assert abs(mix - p["loss"]) < 1e-5
            assert len(r["score"]["by_wj"]) == 10
        assert pre["kind"] == "precondition" and pre["gate"]["case"] in ("pass", "fallback", "fail")
        assert set(pre["depths"]) == {"1", "2", "3", "4"}
        assert os.path.exists(os.path.join(d, "c1m", "ckpt_latest.pt"))
        with open(os.path.join(d, "c1m", "metrics.jsonl")) as f:
            assert sum('"check"' in line for line in f) == 2
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rep = rt.report([os.path.join(d, x) for x in ("pre", "c1m", "c2o", "c1p", "nothing")])
            rt.main(["--checks", os.path.join(d, "c1m")])
        s = out.getvalue()
        assert "The precondition:" in s and "Test 2, C1" in s and "each check" in s
        assert "Test 2, C2" not in s and "Uniform pooling, C1" in s   # C2 has only an oracle run here
        assert "loss, unvisited (n)" in s
        assert "no result.json" in s and rep["test2"]["c1"]["main_runs"] == 1
        fake = lambda v, a, seed, case: {"variant": v, "arm": a, "seed": seed, "case": case}  # noqa: E731
        c = rt.compare([fake("c1", "main", 0, "pass"), fake("c1", "main", 1, "fail"), fake("c1", "main", 2, "pass"),
                        fake("c2", "main", 0, "fail"), fake("c2", "main", 1, "fail"), fake("c2", "oracle", 0, "pass")])
        assert c["c1"]["verdict"] == "holds" and c["c2"]["verdict"] == "doesn't hold" and c["c2"]["oracle_passed"] == 1
        assert rt.compare([fake("c1", "main", 0, "fail")])["c1"]["verdict"] == "incomplete"
        pc = rt.compare([fake("c2", "pooling", s_, c_) for s_, c_ in ((0, "pass"), (1, "pass"), (2, "fail"))])["c2"]
        assert pc["pooling_verdict"] == "holds" and pc["pooling_passed"] == 2 and pc["main_runs"] == 0
        for bad in (dict(variant="c3"), dict(arm="flag"), dict(score_seed=12345), dict(pre_seed=78901),
                    dict(steps=5), dict(walker="")):
            try:
                rt.RetentionConfig(**dict(kw, run_name="x", **bad)).validate()
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        a = rt.parse_args(["--walker", wd, "--run_name", "r", "--precondition", "--variant", "c2"])
        assert a.precondition and a.variant == "c2" and a.steps == 10000



def _sample_hash(s):
    import hashlib
    import numpy as np
    h = hashlib.sha256()
    for k in sorted(s):
        h.update(k.encode())
        h.update(np.ascontiguousarray(np.asarray(s[k], dtype=np.int64)).tobytes())
    return h.hexdigest()[:16]


def test_selection_generator():
    """Stage D's graphs (retention_data.py, select=True): stage C's samples unchanged; w over 2 ... 4; every
    dead-end step keyed, the keys distinct (an injection of the four), padded; the cued step m uniform over
    1 ... w; the cue b_m; the label the candidate the mapping pairs with the cued step's key; the tokens the
    same for every key stream; the eval sets and the training stream."""
    import numpy as np
    from looped_lm.extrap import retention_data as rd
    # stage C's samples, pinned before stage D's mode was added
    assert _sample_hash(rd.lock_sample("train", 0, 0, 160, 8)) == "1be277246b061312"
    assert _sample_hash(rd.lock_sample("train", 3, 7, 160, 8)) == "0ac8f0f36aae815a"
    assert _sample_hash(rd.lock_sample("eval", 78901, 5, 160, 8, stream=2, w=2)) == "b7499405fcc6b302"
    for i in range(40):
        s = rd.lock_sample("train", 3, i, 160, 8, select=True)
        w, kap = s["w"], s["kappa"].tolist()
        assert 2 <= w <= 4 and len(set(kap[:w])) == w and all(0 <= k < 4 for k in kap[:w]) and kap[w:] == [-1] * (4 - w)
        assert 1 <= s["m"] <= w and s["cue"] == s["b"][s["m"] - 1] and s["kstar"] == kap[s["m"] - 1]
        assert s["sigma"][s["istar"]] == s["kstar"] and sorted(s["sigma"].tolist()) == [0, 1, 2, 3]
        assert s["b"][:w].tolist() == s["walk1"][:w].tolist()
    base = rd.lock_sample("train", 5, 0, select=True)
    keys = [rd.lock_sample("train", 5, 0, key_seed=k, select=True) for k in range(8)]
    assert all(np.array_equal(k["tok"], base["tok"]) and k["w"] == base["w"] for k in keys)
    assert len({(k["m"], tuple(k["kappa"].tolist()), tuple(k["sigma"].tolist())) for k in keys}) > 1
    tr = rd.lock_batch("train", 0, 0, 300, 160, 8, select=True)
    assert set(tr["w"].tolist()) == {2, 3, 4}
    b = rd.lock_set(777, 3, 1500, 160, 8, select=True)
    assert (b["w"] == 3).all() and set(b["m"].tolist()) == {1, 2, 3}
    for x, k_, lo, hi in ((b["m"] - 1, 3, 420, 580), (b["istar"], 4, 300, 450), (b["kstar"], 4, 300, 450)):
        counts = torch.bincount(x, minlength=k_)
        assert counts.min() >= lo and counts.max() <= hi, counts
    stream = iter(rd.LockStream(0, 4, 2, 160, 8, select=True))
    assert torch.equal(next(stream)["kappa"], rd.lock_batch("train", 0, 8, 4, 160, 8, select=True)["kappa"])


def test_selection_parts():
    """Stage D (docs/Bounded_Latent_Reasoning_plan.md): a step reached (iterations 1 ... i decoded b_1 ... b_i,
    within the stop) and visited (every keyed step); each key on its step's entry only where reached, at the
    entry's RMS; the cue added to u at u's RMS, in the query and the record's last entry; without the cue the
    scores are the same for every cued step (the 1/w cap); pooling forgets the entries' order; the attention
    statistics, the error offsets and the walker's own match on hand-set inputs; stage C's feedback unchanged;
    gradients reach every piece of each arm and never the walker; main learns a fixed batch."""
    from looped_lm.extrap import exclusion as ex
    from looped_lm.extrap import retention as rt
    from looped_lm.extrap import retention_data as rd
    from looped_lm.extrap import selection as sl
    from looped_lm.extrap.frozen import rms
    from looped_lm.dataset_generation.vocab import DEAD_END
    for arm, want in (("main", 592640), ("pooling", 396032)):
        assert sum(p.numel() for p in rt.Heads("c2", arm, 256, torch.zeros(256)).parameters()) == want
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = ex.load_walker(wd, "cpu")
        iso, nt, E = isolation(t), data.num_targets, t["edges"]
        bt = rd.lock_set(4242, 3, 6, E, nt, select=True)
        B = len(bt["tok"])
        # reached and visited
        dec = torch.full((B, n), DEAD_END)
        dec[:, :3] = bt["b"][:, :3]
        none = torch.zeros(B, dtype=torch.long)
        assert sl.reached_of(dec, bt, none)[:, :3].all() and not sl.reached_of(dec, bt, none)[:, 3].any()
        assert sl.reached_of(dec, bt, torch.full_like(none, 4))[:, :3].all()
        early = sl.reached_of(dec, bt, torch.full_like(none, 2))
        assert early[:, :2].all() and not early[:, 2:].any()
        dec[0, 1] = DEAD_END
        r0 = sl.reached_of(dec, bt, none)
        assert r0[0].tolist() == [True, False, False, False] and r0[1:, :3].all()
        # the keys
        hs = torch.randn(B, n, 32)
        K = torch.randn(B, 4, 32)
        reach = torch.rand(B, 4) < 0.5
        rec = sl.attach_keys(hs, reach, K)
        diff = (rec - hs).abs().sum(-1) > 0
        assert torch.equal(diff[:, :4], reach) and not diff[:, 4:].any()
        assert torch.allclose(rms(rec[:, :4][reach] - hs[:, :4][reach]), rms(hs[:, :4][reach]), rtol=1e-4)
        # the cue
        u, c = torch.randn(B, 32), torch.randn(B, 32)
        add = sl.add_cue(u, c) - u
        assert torch.allclose(rms(add), rms(u), rtol=1e-4)
        assert torch.allclose(torch.nn.functional.cosine_similarity(add, c), torch.ones(B), atol=1e-5)
        # attention statistics, error offsets, the walker's own match
        a = torch.tensor([[0.1, 0.6, 0.1, 0.1, 0.0, 0.1], [0.5, 0.1, 0.1, 0.0, 0.0, 0.3]])
        st = sl.attention_stats(a, torch.tensor([2, 2]), torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]).bool(),
                                torch.ones(2, 5, dtype=torch.bool))
        for k, want in (("attn_cued", [0.6, 0.1]), ("attn_other_keyed", [0.2, 0.5]), ("attn_unkeyed", [0.1, 0.1]),
                        ("attn_outcome", [0.1, 0.3])):
            assert torch.allclose(st[k], torch.tensor(want)), k
        assert st["attn_argmax"].tolist() == [True, False]
        eb = {"sigma": torch.tensor([[2, 1, 3, 0]] * 3), "kappa": torch.tensor([[0, 2, -1, -1]] * 3),
              "m": torch.tensor([2, 2, 2])}
        assert sl.error_offset(torch.tensor([0, 3, 2]), eb).tolist() == [0, -1, sl.ABSENT]
        hs2 = torch.zeros(2, 5, 3)
        hs2[0, 2, 0] = 1.0
        hs2[1, 4, 1] = 1.0
        mask = torch.ones(2, 5, dtype=torch.bool)
        mask[1, 4] = False
        hs2[1, 1, 1] = 0.5
        assert sl.own_match(hs2, torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]), mask).tolist() == [2, 1]
        for arm in sl.ARMS:
            torch.manual_seed(0)
            h = rt.Heads("c2", arm, 32, model.embed.weight[ASK])
            r = sl.forward(model, h, bt, n, iso, nt, False, force_visit=True)
            assert r["labelled"].all() and r["scores"].shape == (B, 4) and r["attn"].shape == (B, n + 1)
            cue = model.embed.weight.detach().float()[bt["cue"]]
            assert torch.allclose(r["u2"], sl.add_cue(h.u(r["outcome"]), cue))
            rec = sl.attach_keys(ex.walk(model, bt["tok"], bt["tok"].shape[1] - 1, n, iso)[1], r["reached"],
                                 h.keys(bt["kappa"].clamp(min=0)))
            f, a_ = h.feedback(r["o"], r["u2"], rec, r["rmask"], return_attn=True)
            assert torch.allclose(f, r["f"]) and torch.allclose(a_, r["attn"])
            assert torch.allclose(h.feedback(r["o"], r["u2"], rec, r["rmask"]), f)     # stage C's call unchanged
            # without the cue, the scores are the same whichever step is cued
            recue = [dict(bt, m=torch.full_like(bt["m"], mm), cue=bt["b"][:, mm - 1]) for mm in (1, 2, 3)]
            nc = [sl.forward(model, h, x, n, iso, nt, False, cue=False, force_visit=True)["scores"] for x in recue]
            assert all(torch.equal(x, nc[0]) for x in nc)
            wc = [sl.forward(model, h, x, n, iso, nt, False, force_visit=True)["scores"] for x in recue]
            assert any(not torch.allclose(x, wc[0]) for x in wc[1:])
            if arm == "pooling":
                pi = torch.randperm(n)
                full = torch.ones(B, n, dtype=torch.bool)
                assert torch.allclose(h.feedback(r["o"], r["u2"], rec, full), h.feedback(r["o"], r["u2"], rec[:, pi], full),
                                      atol=1e-5)
            h.zero_grad()
            rt.decision_loss(sl.forward(model, h, bt, n, iso, nt, False, force_visit=True), bt).backward()
            assert all(p.grad is None for p in model.parameters())
            for nm, p in h.named_parameters():
                assert p.grad is not None and float(p.grad.abs().sum()) > 0, (arm, nm)
        h = rt.Heads("c2", "main", 32, model.embed.weight[ASK])
        opt = torch.optim.Adam(h.parameters(), lr=1e-2)
        for _ in range(300):
            opt.zero_grad()
            rt.decision_loss(sl.forward(model, h, bt, n, iso, nt, False, force_visit=True), bt).backward()
            opt.step()
        assert torch.equal(sl.forward(model, h, bt, n, iso, nt, False, force_visit=True)["choice"], bt["istar"])
        r = sl.forward(model, h, bt, n, iso, nt, False)
        assert torch.equal(r["visited"], sl.reached_of(r["dec"], bt, r["stop"]).sum(1) == bt["w"])


def test_selection_training_and_report():
    """Stage D's runs: training writes the config, the metrics, the checkpoint and the result (per w, per
    (w, m), the loss split, the attention, the errors, the walker's own match); resume after an interruption;
    the bench; the report with test 3's verdict, pooling against 0.90 and the prediction, and the reading
    rule; the checks; refusals."""
    import contextlib
    import io
    from looped_lm.extrap import selection as sl
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, check_samples=3, score_samples=3, log_interval=1,
                  ckpt_interval=100, num_workers=0, device="cpu", batch_size=4, warmup_steps=2, eval_bs=8)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r1 = sl.train(sl.SelectionConfig(run_name="m0", arm="main", **kw))
            assert sl.train(sl.SelectionConfig(run_name="p0", arm="pooling", **kw), stop_after=2) == {"interrupted_at": 2}
            r2 = sl.train(sl.SelectionConfig(run_name="p0", arm="pooling", **kw))
            bench = sl.train(sl.SelectionConfig(run_name="", bench_steps=2, arm="main", **kw))
        assert "resumed" in out.getvalue() and bench["step_ms"] > 0 and r2["end_step"] == 4
        for r in (r1, r2):
            s = r["score"]
            p = s["pooled"]
            assert r["case"] in ("pass", "fail") and r["criterion"] == "conditional >= 0.9" and "near_chance" in r
            assert s["seed"] == 89012 and p["n"] == 9 and set(s["by_w"]) == {"2", "3", "4"} and len(s["by_wm"]) == 9
            assert {"visit_rate", "conditional", "overall", "end_to_end", "ceiling", "loss_visited", "loss_unvisited",
                    "n_unvisited", "own_match", "own_next", "errors", *sl.ATTN} <= set(p)
            assert {"conditional", "attn_cued", "attn_argmax", "own_match"} <= set(s["by_wm"]["4,4"])
        with open(os.path.join(d, "m0", "metrics.jsonl")) as f:
            assert sum('"check"' in line for line in f) == 2
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sl.report([os.path.join(d, x) for x in ("m0", "p0", "nothing")])
            sl.main(["--checks", os.path.join(d, "m0")])
        s = out.getvalue()
        pooled = {"visit_rate": 0.9, "conditional": 0.36, "overall": 0.33, "loss": 1.0, "loss_visited": 1.0,
                  "loss_unvisited": 2.0, "n_unvisited": 5, "attn_cued": 0.17, "attn_argmax": 0.362}
        rows = {}
        for arm in ("main", "pooling"):   # a check row with attention values: only main's are shown
            os.makedirs(os.path.join(d, "fake_" + arm))
            with open(os.path.join(d, "fake_" + arm, "config.json"), "w") as f:
                json.dump({"selection": {"arm": arm}}, f)
            with open(os.path.join(d, "fake_" + arm, "metrics.jsonl"), "w") as f:
                f.write(json.dumps({"step": 7, "check": {"pooled": pooled}}) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                sl.main(["--checks", os.path.join(d, "fake_" + arm)])
            rows[arm] = [x for x in out.getvalue().splitlines() if x.startswith("| 7 |")]
        assert rows["main"] == ["| 7 | 0.900 | 0.360 | 0.330 | 1.000 | 1.000 | 2.000 (5) | 0.170 | 0.362 |"]
        assert rows["pooling"] == ["| 7 | 0.900 | 0.360 | 0.330 | 1.000 | 1.000 | 2.000 (5) | – | – |"]
        for want in ("Test 3:", "Uniform pooling:", "the walker's own match", "mass on the cued entry",
                     "loss, unvisited (n)", "no result.json", "each check"):
            assert want in s, want
        fake = lambda a, seed, case, near=False: {"arm": a, "seed": seed, "case": case, "near_chance": near}  # noqa: E731
        main3 = [fake("main", 0, "pass"), fake("main", 1, "pass"), fake("main", 2, "fail")]
        c = sl.compare(main3 + [fake("pooling", k, "fail", k < 2) for k in range(3)])
        assert c["verdict"] == "holds" and c["reading"] == "shown" and c["pooling_near"] == 2
        assert sl.compare(main3 + [fake("pooling", 0, "fail"), fake("pooling", 1, "pass")])["reading"] == "not shown"
        assert sl.compare(main3 + [fake("pooling", 0, "fail")])["reading"] == "pending"
        assert sl.compare([fake("main", k, "fail") for k in range(3)])["reading"] is None
        for bad in (dict(arm="oracle"), dict(score_seed=12345), dict(steps=5), dict(walker="")):
            try:
                sl.SelectionConfig(**dict(kw, run_name="x", **bad)).validate()
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        a = sl.parse_args(["--walker", wd, "--run_name", "r", "--arm", "pooling"])
        assert a.arm == "pooling" and a.steps == 10000 and a.score_seed == 89012


def test_lock_use_generator():
    """Stage E's graphs (retention_data.py, listing=True): stage C's and D's samples unchanged; the listing a
    permutation of the candidates, the correct entry's slot sstar; every other field as C2's sample; the tokens
    the same for every key stream; the eval sets and the training stream; select and listing refused together."""
    from looped_lm.extrap import retention_data as rd
    assert _sample_hash(rd.lock_sample("train", 0, 0, 160, 8)) == "1be277246b061312"
    assert _sample_hash(rd.lock_sample("train", 3, 7, 160, 8)) == "0ac8f0f36aae815a"
    assert _sample_hash(rd.lock_sample("eval", 78901, 5, 160, 8, stream=2, w=2)) == "b7499405fcc6b302"
    slots = []
    for i in range(60):
        c2 = rd.lock_sample("train", 5, i, 160, 8)
        s = rd.lock_sample("train", 5, i, 160, 8, listing=True)
        assert set(s) == set(c2) | {"listing", "sstar"}
        assert all(_sample_hash({k: s[k]}) == _sample_hash({k: c2[k]}) for k in c2)
        assert sorted(s["listing"].tolist()) == [0, 1, 2, 3] and s["listing"][s["sstar"]] == s["istar"]
        assert s["sigma"][s["listing"][s["sstar"]]] == s["kstar"]
        slots.append(s["sstar"])
        other = rd.lock_sample("train", 5, i, 160, 8, listing=True, key_seed=99)
        assert (other["tok"] == s["tok"]).all()
    assert set(slots) == {0, 1, 2, 3}
    b = rd.lock_set(4242, 2, 5, 160, 8, listing=True)
    assert b["listing"].shape == (5, 4) and (b["w"] == 2).all()
    st = next(iter(rd.LockStream(1, 3, 0, 160, 8, listing=True)))
    assert st["listing"].shape == (3, 4)
    try:
        rd.lock_sample("train", 0, 0, 160, 8, select=True, listing=True)
        raise AssertionError("accepted select and listing")
    except ValueError:
        pass


def test_lock_use_parts():
    """Stage E (docs/Bounded_Latent_Reasoning_plan.md): the parameters; the lock's states from isolated entries at
    the last edge's position ids equal a full pass with the lock appended after O under edge isolation, whatever
    the prompt; o' doesn't depend on the lock; the table's gather equals computing each entry; shuffling the
    listing leaves the exit distribution unchanged and permutes layer 2's entry masses; the sweep on saved o'
    equals recomputing under each mapping; the oracle's o'; with the keyed entry masked the decision is the
    same for every key; with g = 0, o' = o; gradients reach every piece, K through each path, never the walker;
    the attention statistics (by token, entropy, logit scale) on hand-set weights; fallback (i)'s one layer: its
    query from o', O never attended, e_D only the residual base, the shuffle, the sweep and the gradients as
    above; the third attempt's W_f scaling (the update at o's RMS); the fourth attempt's QK-norm (the logits
    TAU * cos, bounded, the block's by hand; the block's and the feedback head's attention unchanged by scaling
    W_q, W_k, unlike the dot product; gradients reach every piece; the oracle's block bounded too, for stage E2); the linear probe on hand-made data; the
    collapse measures on hand-set rows; main learns a fixed batch."""
    from looped_lm.extrap import exclusion as ex
    from looped_lm.extrap import lock_use as lu
    from looped_lm.extrap import retention_data as rd
    from looped_lm.extrap.data import attention_mask
    from looped_lm.extrap.frozen import full_block, rms
    from looped_lm.extrap.retention import MAPPINGS
    from looped_lm.dataset_generation.vocab import ARROW
    z = torch.zeros(256)
    assert sum(p.numel() for p in lu.LockHeads("main", 256, z, z, z, 1.0).parameters()) == 921856
    assert sum(p.numel() for p in lu.LockHeads("oracle", 256, z, z, z, 1.0).parameters()) == 461568
    assert sum(p.numel() for p in lu.LockHeads("main", 256, z, z, z, 1.0, layers=1).parameters()) == 724736
    assert sum(p.numel() for p in lu.LockHeads("oracle", 256, z, z, z, 1.0, layers=1).parameters()) == 264448
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = ex.load_walker(wd, "cpu")
        iso, nt, E = isolation(t), data.num_targets, t["edges"]
        bt = rd.lock_set(4242, 3, 6, E, nt, listing=True)
        B, P = bt["tok"].shape
        torch.manual_seed(0)
        h = lu.new_heads(model, "main")
        assert torch.allclose(rms(h.keys.weight), torch.full((4, 1), lu.key_scale_of(model)), rtol=1e-4)
        r = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)

        # the lock in context: [prompt, O, "lock:", 4 x (K > e)], edge isolation, the shared position ids
        def in_context(tok):
            ent_pos, hdr_pos = lu.lock_positions(E)
            L = P + 1 + lu.LOCK
            pos = torch.tensor(list(range(P + 1)) + [hdr_pos] + list(ent_pos) * 4)
            emb = model.embed(torch.cat([tok, torch.zeros(B, L - P, dtype=torch.long)], 1)).float().clone()
            emb[:, P] = h.e_o
            emb[:, P + 1] = h.e_lock
            for s in range(4):
                c = bt["listing"][:, s]
                first = P + 2 + 3 * s
                emb[:, first] = h.keys(bt["sigma"].gather(1, c[:, None])[:, 0])
                emb[:, first + 1] = model.embed.weight[ARROW]
                emb[:, first + 2] = model.embed(bt["exits"].gather(1, c[:, None])[:, 0])
            mask = torch.zeros(B, 1, L, L, dtype=torch.bool)
            mask[:, :, :P, :P] = attention_mask(tok, iso).expand(B, 1, P, P)
            mask[:, :, P, :P + 1] = True                      # O: the prompt and itself
            mask[:, :, P + 1:, 0] = True                      # the lock: BOS ...
            mask[:, :, P + 1, P + 1] = True                   # ... "lock:" itself
            for s in range(4):
                first = P + 2 + 3 * s
                for a in range(3):
                    mask[:, :, first + a, first:first + a + 1] = True   # ... and its own entry's earlier tokens
            cos, sin = model.rotary(int(pos.max()) + 1)
            cos, sin = cos[pos], sin[pos]
            x = emb
            for blk in list(model.prelude) + list(model.core):
                x, _ = full_block(blk, x, cos, sin, mask)
            return x[:, P + 1:]
        lock = lu.lock_of(r["table"], r["header"], bt["sigma"], bt["listing"])
        assert torch.allclose(in_context(bt["tok"]), lock, atol=1e-5)
        assert torch.allclose(in_context(bt["tok"].roll(1, 0)), lock, atol=1e-5)    # another prompt, the same lock
        # o' doesn't depend on the lock
        r2 = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True, sigma=bt["sigma"].roll(1, 0),
                        listing=bt["listing"].roll(1, 0))
        assert torch.equal(r2["o2"], r["o2"])
        # the table's gather equals each entry computed directly
        for s in range(4):
            c = bt["listing"][:, s]
            direct = lu.entry_states(model, h.keys(bt["sigma"].gather(1, c[:, None])[:, 0]),
                                     bt["exits"].gather(1, c[:, None])[:, 0], E)
            assert torch.allclose(direct, lock[:, 1 + 3 * s:4 + 3 * s], atol=1e-6)
        # shuffling the listing: the exit distribution unchanged; layer 2's entry masses permuted with it
        g = torch.Generator().manual_seed(1)
        perm = torch.stack([torch.randperm(4, generator=g) for _ in range(B)])
        lst2 = bt["listing"].gather(1, perm)
        r3 = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True, listing=lst2)
        assert torch.allclose(r3["scores"], r["scores"], atol=1e-6, rtol=0) and torch.equal(r3["choice"], r["choice"])
        for a_, b_ in (("a1", "a1"), ("a2", "a2")):
            assert torch.allclose(r3[a_][:, :2], r[b_][:, :2], atol=1e-6)
            ent3 = r3[a_][:, 2:].view(B, 4, 3)
            ent = r[a_][:, 2:].view(B, 4, 3)
            assert torch.allclose(ent3, ent.gather(1, perm[..., None].expand(B, 4, 3)), atol=1e-6)
        # the sweep on saved o' equals recomputing everything under each mapping
        imp = lu.sweep(h, r, bt)
        assert imp.shape == (B, 24)
        for k, m in enumerate(MAPPINGS):
            sig = torch.tensor(m).expand(B, -1)
            rk = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True, sigma=sig)
            assert torch.equal(sig.gather(1, rk["choice"][:, None])[:, 0], imp[:, k])
        # the oracle's o'; the keyed entry masked: the same decision for every key; g = 0: o' = o
        torch.manual_seed(0)
        ho = lu.new_heads(model, "oracle")
        ro = lu.forward(model, ho, bt, n, iso, nt, False, E)
        k = ho.keys(bt["kstar"])
        assert ro["labelled"].all() and torch.allclose(ro["o2"], ro["o"] + rms(ro["o"]) * k / rms(k), atol=1e-6)
        rekey = [dict(bt, istar=torch.full_like(bt["istar"], i), kstar=bt["sigma"][:, i]) for i in range(4)]
        sc = [lu.forward(model, h, x, n, iso, nt, False, E, force_visit=True, mask_keyed=True)["scores"] for x in rekey]
        assert all(torch.equal(x, sc[0]) for x in sc)
        sc = [lu.forward(model, h, x, n, iso, nt, False, E, force_visit=True)["scores"] for x in rekey]
        assert any(not torch.allclose(x, sc[0]) for x in sc[1:])
        assert torch.equal(lu.forward(model, h, bt, n, iso, nt, False, E, gate_off=True)["o2"], r["o"])
        # gradients: every piece of each arm, K through each path, never the walker
        for hh in (h, ho):
            hh.zero_grad()
            lu.decision_loss(lu.forward(model, hh, bt, n, iso, nt, False, E, force_visit=True), bt).backward()
            assert all(p.grad is None for p in model.parameters())
            for nm, p in hh.named_parameters():
                assert p.grad is not None and float(p.grad.abs().sum()) > 0, (hh.arm, nm)
        assert {nm for nm, _ in ho.named_parameters()} == {
            nm for nm, _ in h.named_parameters() if nm.startswith(("keys.", "e_d", "e_lock", "n_x.", "n_s.", "b_q.",
                                                                   "b_k.", "b_v.", "o_norm.", "w_o."))}
        for path in ("record", "lock"):
            h.zero_grad()
            lu.decision_loss(lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True, detach=path), bt).backward()
            assert float(h.keys.weight.grad.abs().sum()) > 0, path
        # the attention statistics on hand-set weights
        a1 = torch.zeros(2, 14)
        a1[:, 0], a1[:, 1], a1[:, 2] = 0.7, 0.1, 0.2
        a2 = torch.zeros(2, 14)
        a2[0, 0], a2[0, 2 + 3], a2[0, 4 + 3], a2[0, 2] = 0.1, 0.2, 0.6, 0.1     # sample 0: slot 1 correct
        a2[1, 1], a2[1, 2 + 9], a2[1, 3 + 9] = 0.5, 0.25, 0.25                  # sample 1: slot 3 correct
        st = lu.attention_stats(a1, a2, torch.tensor([1, 3]))
        for key, want in (("l1_o", [0.7, 0.7]), ("l1_header", [0.1, 0.1]), ("l2_k", [0.2, 0.25]),
                          ("l2_arrow", [0.0, 0.25]), ("l2_e", [0.6, 0.0]), ("l2_other", [0.1, 0.0]),
                          ("l2_o", [0.1, 0.0]), ("l2_header", [0.0, 0.5]), ("l2_other_k", [0.1, 0.0]),
                          ("l2_other_arrow", [0.0, 0.0]), ("l2_other_e", [0.0, 0.0])):
            assert torch.allclose(st[key], torch.tensor(want)), key
        ent = -(0.7 * math.log(0.7) + 0.1 * math.log(0.1) + 0.2 * math.log(0.2))
        assert torch.allclose(st["ent_1"], torch.tensor([ent, ent]))
        assert torch.allclose(lu._entropy(torch.full((1, 13), 1 / 13)), torch.tensor([math.log(13)]))
        zz = torch.tensor([[float("-inf"), 1.0, 3.0], [2.0, 2.0, 2.0]])
        assert torch.allclose(lu._scale(zz), torch.tensor([1.0, 0.0]))
        # fallback (i), one layer: the query from o', O never attended, e_D only the residual base
        for arm in lu.ARMS:
            torch.manual_seed(0)
            h1 = lu.new_heads(model, arm, layers=1)
            assert len(h1.b_q) == 1
            r1 = lu.forward(model, h1, bt, n, iso, nt, False, E, force_visit=True)
            assert torch.equal(r1["a1"], r1["a2"]) and (r1["a1"][:, 0] == 0).all() and torch.isinf(r1["z1"][:, 0]).all()
            lock1 = lu.lock_of(r1["table"], r1["header"], bt["sigma"], bt["listing"])
            _, a_, _ = h1.block(r1["o2"], lock1)
            with torch.no_grad():
                h1.e_d.add_(1.0)
            x_, a_d, _ = h1.block(r1["o2"], lock1)
            assert torch.equal(a_d[0], a_[0])                                   # e_D: not in the query
            _, a_o, _ = h1.block(r1["o2"] + torch.randn_like(r1["o2"]), lock1)
            assert not torch.allclose(a_o[0], a_[0])                            # o': the query
            r4 = lu.forward(model, h1, bt, n, iso, nt, False, E, force_visit=True, listing=lst2)
            assert torch.allclose(r4["scores"], lu.forward(model, h1, bt, n, iso, nt, False, E, force_visit=True)["scores"],
                                  atol=1e-6, rtol=0)
            r1 = lu.forward(model, h1, bt, n, iso, nt, False, E, force_visit=True)
            imp = lu.sweep(h1, r1, bt)
            for k, m in enumerate(MAPPINGS):
                sig = torch.tensor(m).expand(B, -1)
                rk = lu.forward(model, h1, bt, n, iso, nt, False, E, force_visit=True, sigma=sig)
                assert torch.equal(sig.gather(1, rk["choice"][:, None])[:, 0], imp[:, k])
            h1.zero_grad()
            lu.decision_loss(r1, bt).backward()
            assert all(p.grad is None for p in model.parameters())
            for nm, p in h1.named_parameters():
                assert p.grad is not None and float(p.grad.abs().sum()) > 0, (arm, nm)
        # the third attempt: W_f scaled so the update starts at o's RMS
        torch.manual_seed(0)
        hw = lu.new_heads(model, "main", layers=1)
        w0 = hw.w_f.weight.detach().clone()
        info = lu.wf_scale(model, hw, bt, n, iso, nt, False, E)
        assert torch.allclose(hw.w_f.weight, w0 * info["factor"]) and info["factor"] > 1
        assert abs(info["rms_update_after"] / info["rms_o"] - 1) < 1e-4
        # the fourth attempt: QK-norm, the logits TAU * cos(q, k) in the block and the feedback head (main only)
        torch.manual_seed(0)
        hq = lu.new_heads(model, "main", layers=1, attn="qknorm")
        rq = lu.forward(model, hq, bt, n, iso, nt, False, E, force_visit=True)
        lockq = lu.lock_of(rq["table"], rq["header"], bt["sigma"], bt["listing"])
        with torch.no_grad():
            sq = hq.n_s[0](torch.cat([rq["o2"][:, None], lockq], 1))
            want = lu.TAU * torch.nn.functional.cosine_similarity(hq.b_k[0](sq), hq.b_q[0](hq.n_x[0](rq["o2"]))[:, None], -1)
            assert torch.allclose(rq["z1"][:, 1:], want[:, 1:], atol=1e-5) and torch.isinf(rq["z1"][:, 0]).all()
            assert float(rq["z1"][:, 1:].abs().max()) <= lu.TAU + 1e-5
            zr = hq.logits(100 * torch.randn(3, 5, hq.w_o.in_features), 100 * torch.randn(3, hq.w_o.in_features))
            assert float(zr.abs().max()) <= lu.TAU + 1e-5 and float(zr.abs().max()) > 0
            for mod, x in ((hq.b_q[0], 10.0), (hq.b_k[0], 7.0), (hq.fb_q, 10.0), (hq.fb_k, 3.0)):
                mod.weight.mul_(x)
        rq2 = lu.forward(model, hq, bt, n, iso, nt, False, E, force_visit=True)
        assert torch.allclose(rq2["f"], rq["f"], atol=1e-5) and torch.allclose(rq2["a1"], rq["a1"], atol=1e-5)  # scale-free
        torch.manual_seed(0)
        hd = lu.new_heads(model, "main", layers=1)
        rd = lu.forward(model, hd, bt, n, iso, nt, False, E, force_visit=True)
        with torch.no_grad():
            hd.b_q[0].weight.mul_(10.0)
            hd.fb_q.weight.mul_(10.0)
        rd2 = lu.forward(model, hd, bt, n, iso, nt, False, E, force_visit=True)
        assert not torch.allclose(rd2["f"], rd["f"], atol=1e-5) and not torch.allclose(rd2["a1"], rd["a1"], atol=1e-5)
        hq.zero_grad()
        lu.decision_loss(lu.forward(model, hq, bt, n, iso, nt, False, E, force_visit=True), bt).backward()
        for nm, p in hq.named_parameters():
            assert p.grad is not None and float(p.grad.abs().sum()) > 0, ("qknorm", nm)
        ho = lu.new_heads(model, "oracle", layers=1, attn="qknorm")   # stage E2's oracle: QK-norm in the block
        zo = lu.forward(model, ho, bt, n, iso, nt, False, E)["z1"].detach()
        assert float(zo[torch.isfinite(zo)].abs().max()) <= lu.TAU + 1e-5
        # the linear probe: separable labels near 1, unrelated features near chance, too few samples None
        g = torch.Generator().manual_seed(3)
        y = torch.randint(0, 4, (400,), generator=g)
        x = torch.randn(400, 16, generator=g)
        x[:, :4] += 4 * torch.nn.functional.one_hot(y, 4)
        assert lu.linear_probe(x, y) > 0.95
        assert lu.linear_probe(torch.randn(400, 16, generator=g), y) < 0.5
        assert lu.linear_probe(x[:3], y[:3]) is None
        # the collapse measures through step 1,000
        rows = [{"step": 100, "train/loss": 1.0, "grad/q1": 1e-3},
                {"step": 500, "check": {"pooled": {"ent_2": 2.0}, "probes": {"o2": 0.95}}},
                {"step": 1000, "check": {"pooled": {"ent_2": 1.5}, "probes": {"o2": 0.99}}},
                {"step": 1100, "train/loss": 1.0, "grad/q1": 1e-9}]
        c = lu.collapse_measures(rows, 1)
        assert c["no_collapse"] and c["first_probe_above"] == 500 and c["probe_by"] and c["min_grad_q"] == 1e-3
        rows[0]["grad/q1"] = 5e-5
        rows[1]["check"]["probes"]["o2"] = 0.5
        rows[2]["check"]["probes"]["o2"] = 0.8
        c = lu.collapse_measures(rows, 1)
        assert not c["no_collapse"] and c["first_probe_above"] is None and not c["probe_by"]
        # main learns a fixed batch
        torch.manual_seed(0)
        h = lu.new_heads(model, "main")
        opt = torch.optim.Adam(h.parameters(), lr=1e-2)
        for _ in range(300):
            opt.zero_grad()
            lu.decision_loss(lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True), bt).backward()
            opt.step()
        assert torch.equal(lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)["choice"], bt["istar"])


def test_lock_use_training_and_report():
    """Stage E's runs: training writes the config, the metrics, the checkpoint and the result (per w, per (w, j),
    the sweep, consistency, the attention by token, the loss split, accuracy per key, the first check at 0.98);
    the gradient norms on W_q and W_k in the training rows; a one-layer run; a third-attempt run (W_f's factor in
    config.json and the result, the collapse measures, the probes at each check); a fourth-attempt run (QK-norm:
    the counts over main's seeds, the probe by step 2,000); resume after an interruption; the
    bench; the report with the oracle's precondition (and how many reached 0.98 by step 2,000) and test 4, read
    only if the oracle holds 3 of 3, refusing to mix attempts; the checks; refusals."""
    import contextlib
    import io
    from looped_lm.extrap import lock_use as lu
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, check_samples=3, score_samples=3, log_interval=1,
                  ckpt_interval=100, num_workers=0, device="cpu", batch_size=4, warmup_steps=2, eval_bs=8)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r1 = lu.train(lu.LockUseConfig(run_name="m0", arm="main", **kw))
            assert lu.train(lu.LockUseConfig(run_name="o0", arm="oracle", **kw), stop_after=2) == {"interrupted_at": 2}
            r2 = lu.train(lu.LockUseConfig(run_name="o0", arm="oracle", **kw))
            bench = lu.train(lu.LockUseConfig(run_name="", bench_steps=2, arm="main", **kw))
            r3 = lu.train(lu.LockUseConfig(run_name="o1", arm="oracle", layers=1, **kw))
            r4 = lu.train(lu.LockUseConfig(run_name="w1", arm="main", layers=1, wf_init="o_rms", **kw))
            r5 = lu.train(lu.LockUseConfig(run_name="q1", arm="main", layers=1, wf_init="o_rms", attn="qknorm", **kw))
        assert "resumed" in out.getvalue() and bench["step_ms"] > 0 and r2["end_step"] == 4
        for r, line in ((r1, "0.9"), (r2, "0.98")):
            s = r["score"]
            p = s["pooled"]
            assert r["case"] in ("pass", "fail") and r["criterion"] == f"accuracy over the sweep >= {line}"
            assert s["seed"] == 90123 and p["n"] == 12 and set(s["by_w"]) == {"1", "2", "3", "4"} and len(s["by_wj"]) == 10
            assert {"visit_rate", "conditional", "overall", "sweep", "consistency_median", "consistency", "modal_ok",
                    "end_to_end", "ceiling", "loss_visited", "loss_unvisited", "n_unvisited", *lu.ATTN} <= set(p)
            assert set(p["consistency"]) == {"24", "18-23", "12-17", "6-11"}
            assert {"conditional", "sweep"} <= set(s["by_wj"]["4,4"]) and "consistency_prediction" in r
            assert set(p["by_key"]) == {"0", "1", "2", "3"} and {"n", "conditional", "sweep"} <= set(p["by_key"]["0"])
            assert sum(v["n"] for v in p["by_key"].values()) == int(p["n"] * (1 if r is r2 else p["visit_rate"]) + 0.5)
            assert "first_check_at_line" in r and r["layers"] == 2
        assert r3["layers"] == 1 and r3["num_params"] < r2["num_params"] and r3["score"]["pooled"]["l1_o"] == 0
        assert r3["wf_init"] == "default" and r3["wf_scale"] is None
        assert r4["wf_init"] == "o_rms" and r4["wf_scale"]["factor"] > 1
        assert abs(r4["wf_scale"]["rms_update_after"] / r4["wf_scale"]["rms_o"] - 1) < 1e-3
        with open(os.path.join(d, "w1", "config.json")) as f:
            assert json.load(f)["wf_scale"] == r4["wf_scale"]
        assert {"min_entropy", "min_grad_q", "no_collapse", "first_probe_above", "probe_by"} <= set(r4["collapse"])
        assert r4["attn"] == "dot" and r4["collapse"]["probe_by_step"] == 1000
        assert r5["attn"] == "qknorm" and r5["collapse"]["probe_by_step"] == 2000 and "grad_ok" in r5["collapse"]
        assert r5["wf_scale"]["factor"] > 1 and r5["num_params"] == r4["num_params"]
        with open(os.path.join(d, "q1", "config.json")) as f:
            assert json.load(f)["lock_use"]["attn"] == "qknorm"
        with open(os.path.join(d, "o1", "metrics.jsonl")) as f:
            pr = [json.loads(line)["check"]["probes"] for line in f if '"check"' in line]
        assert len(pr) == 2 and all(set(x) == {"o2", "f"} and x["f"] is None for x in pr)   # the oracle has no f
        assert all(x["o2"] is None or 0 <= x["o2"] <= 1 for x in pr)
        for run, keys in (("m0", {"grad/q1", "grad/k1", "grad/q2", "grad/k2"}), ("o1", {"grad/q1", "grad/k1"})):
            with open(os.path.join(d, run, "metrics.jsonl")) as f:
                tr = [json.loads(line) for line in f if "train/loss" in line]
            assert tr and all(keys <= set(x) and not ({"grad/q2"} - keys) & set(x) for x in tr), run
            assert all(x[k] >= 0 for x in tr for k in keys)
            if run == "o1":                # the oracle's loss covers every sample (main's tiny batches: none visited)
                assert all(x[k] > 0 for x in tr for k in keys)
        assert r2["score"]["pooled"]["conditional"] is not None          # the oracle: over every sample
        with open(os.path.join(d, "m0", "metrics.jsonl")) as f:
            assert sum('"check"' in line for line in f) == 2
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            lu.report([os.path.join(d, x) for x in ("m0", "o0", "nothing")])
            lu.main(["--checks", os.path.join(d, "m0")])
            lu.report([os.path.join(d, "o1")])
            lu.main(["--checks", os.path.join(d, "o1")])
            lu.report([os.path.join(d, "o1"), os.path.join(d, "w1")])        # fallback (i)'s oracle, the third main
            lu.report([os.path.join(d, "o1"), os.path.join(d, "q1")])        # ... the fourth
        s = out.getvalue()
        for want in ("QK-norm (TAU 5)", "Over main's seeds (1):** the gradient norm on W_q above 0.0001 through step "
                     "1000 in", "by step 2000 in", "(by step 2000: "):
            assert want in s, want
        for want in ("The oracle (the precondition", "Test 4:", "over the sweep", "consistency", "layer 2, on the "
                     "correct entry: K", "layer 1: on O", "no result.json", "each check", "last on K", "by key k*",
                     "the layer (query from o', over the lock), on the correct entry", "logit scale", "grad W_q",
                     "by step 2,000", "the first check at or above 0.98", "W_f at o's scale (the step-0 batch): factor",
                     "In main's passing seeds", "through step 1000", "probe o'"):
            assert want in s, want
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                lu.report([os.path.join(d, x) for x in ("m0", "o1")])
            raise AssertionError("mixed the attempts")
        except ValueError:
            pass
        fake = lambda a, seed, case, first=None: {"arm": a, "seed": seed, "case": case, "first_check_at_line": first}  # noqa: E731
        main3 = [fake("main", 0, "pass"), fake("main", 1, "pass"), fake("main", 2, "fail")]
        c = lu.compare(main3 + [fake("oracle", k, "pass", (1500, 2000, 2500)[k]) for k in range(3)])
        assert c["oracle"] == "holds" and c["verdict"] == "holds" and c["test4"] == "holds" and c["oracle_by_2000"] == 2
        c = lu.compare(main3 + [fake("oracle", 0, "pass"), fake("oracle", 1, "fail"), fake("oracle", 2, "pass")])
        assert c["oracle"] == "fails" and c["test4"] == "not read"
        assert lu.compare(main3 + [fake("oracle", 0, "pass")])["test4"] == "pending"
        c = lu.compare([fake("main", k, "fail") for k in range(3)] + [fake("oracle", k, "pass") for k in range(3)])
        assert c["test4"] == "doesn't hold"
        wfm = [dict(fake("main", k, "pass"), wf_init="o_rms", collapse={"no_collapse": k < 2, "probe_by": k == 0})
               for k in range(3)]
        c = lu.compare(wfm + [fake("oracle", k, "pass") for k in range(3)])
        assert c["main_passing_no_collapse"] == 2 and c["main_passing_probe_by"] == 1 and c["main_wf"] == ["o_rms"]
        try:
            lu.compare(wfm[:2] + [fake("main", 2, "pass")])
            raise AssertionError("mixed the W_f initializations")
        except ValueError:
            pass
        qkm = [dict(fake("main", k, ("pass", "fail", "fail")[k]), wf_init="o_rms", attn="qknorm",
                    collapse={"grad_ok": k < 2, "probe_by": k == 1}) for k in range(3)]
        c = lu.compare(qkm + [fake("oracle", k, "pass") for k in range(3)])
        assert c["main_grad_ok"] == 2 and c["main_probe_by"] == 1 and c["main_attn"] == ["qknorm"]
        try:
            lu.compare(wfm[:2] + qkm[2:])
            raise AssertionError("mixed the attention")
        except ValueError:
            pass
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                lu.report([os.path.join(d, x) for x in ("w1", "q1")])
            raise AssertionError("mixed the third and the fourth attempt")
        except ValueError:
            pass
        for bad in (dict(arm="pooling"), dict(score_seed=12345), dict(steps=5), dict(walker=""), dict(layers=3),
                    dict(wf_init="x"), dict(arm="oracle", wf_init="o_rms"), dict(attn="x"),
                    dict(arm="oracle", attn="qknorm")):
            try:
                lu.LockUseConfig(**dict(kw, run_name="x", **bad)).validate()
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        a = lu.parse_args(["--walker", wd, "--run_name", "r", "--arm", "oracle", "--layers", "1"])
        assert a.arm == "oracle" and a.steps == 10000 and a.score_seed == 90123 and a.layers == 1
        assert lu.parse_args(["--walker", wd]).layers == 2 and lu.parse_args(["--walker", wd]).wf_init == "default"
        assert lu.parse_args(["--walker", wd, "--wf_init", "o_rms"]).wf_init == "o_rms"
        assert lu.parse_args(["--walker", wd]).attn == "dot" and lu.parse_args(["--walker", wd, "--attn", "qknorm"]).attn == "qknorm"


def test_lock_mech():
    """Stage E's mechanism check (no training): the terms sum to the decision vector; full-vocabulary scoring of the
    four exits reproduces the trained logits; the decomposition by position sums to each exit's score, and in z
    units to its z; the roles sum to the correct exit's z and the wrong exits' mean z, the attention groups to 1;
    the node groups; rank and top-1 on hand-set scores; the readings on hand-set medians; the sweep's accuracy
    equals lock_use's; a run evaluated end to end, the report; two layers (stage E3): the terms sum to the decision
    vector, the positions' parts to the layers' parts, a run evaluated."""
    import contextlib
    import io
    from looped_lm.extrap import lock_mech as lm
    from looped_lm.extrap import lock_use as lu
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention import MAPPINGS
    from looped_lm.extrap.retention_data import EXITS, FIRST_NODE, lock_batch
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = load_walker(wd, "cpu")
        iso, E, nt = isolation(t), t["edges"], data.num_targets
        bt = lock_batch("eval", 90123, 0, 16, E, nt, stream=2, listing=True)
        En = lm.node_embeddings(model)
        sq = math.sqrt(En.shape[1])
        in_tok, walk = lm.node_masks(bt)
        for i in range(len(bt["tok"])):
            toks = {int(x) - FIRST_NODE for x in bt["tok"][i] if FIRST_NODE <= int(x) < FIRST_NODE + 2048}
            assert set(torch.nonzero(in_tok[i])[:, 0].tolist()) == toks
            w = int(bt["w"][i])
            want = {int(bt["x"][i]), int(bt["a1"][i])} | {int(v) for v in bt["b"][i][:w]}
            assert set((torch.nonzero(walk[i])[:, 0] + FIRST_NODE).tolist()) == want and len(want) == w + 2
            assert all(int(e) - FIRST_NODE in toks for e in bt["exits"][i]) and not walk[i][bt["exits"][i] - FIRST_NODE].any()
        for arm, attn in (("main", "dot"), ("main", "qknorm"), ("oracle", "dot")):
            torch.manual_seed(1)
            h = lu.new_heads(model, arm, layers=1, attn=attn)
            with torch.no_grad():                    # a non-trivial norm gain and residual
                h.o_norm.weight.mul_(1 + 0.5 * torch.rand_like(h.o_norm.weight))
                h.e_d.add_(torch.randn_like(h.e_d))
                for p in h.b_q.parameters():
                    p.mul_(20)
            h.eval()
            with torch.no_grad():
                r = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)
                for k in (0, 7, 23):
                    sig = torch.tensor(MAPPINGS[k]).expand(len(bt["tok"]), -1)
                    lock = lu.lock_of(r["table"], r["header"], sig, bt["listing"])
                    terms, a, x, _ = lm.terms_of(h, r["o2"], lock)
                    x2, attn_, _ = h.block(r["o2"], lock)
                    assert torch.equal(x, x2) and torch.equal(a, attn_[0]) and float(a[:, 0].abs().max()) == 0
                    q = h.w_o(h.o_norm(x))
                    assert torch.allclose(terms.sum(1), q, atol=1e-5, rtol=1e-4)                  # the terms sum
                    scores = q @ En.T / sq
                    ex_scores = scores.gather(1, bt["exits"] - FIRST_NODE)
                    assert torch.allclose(ex_scores, h.decide(x, r["cand"]), atol=1e-5, rtol=1e-4)  # = the trained logits
                    if k == 0:
                        rs = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True, sigma=sig)
                        assert torch.allclose(ex_scores, rs["scores"], atol=1e-5, rtol=1e-4)
                    cstar = (sig == bt["kstar"][:, None]).float().argmax(1)
                    u = lm.unit_stats(scores, bt["exits"], cstar, in_tok, walk)
                    contrib = torch.einsum("btw,bcw->btc", terms, En[bt["exits"] - FIRST_NODE]) / sq
                    assert torch.allclose(contrib.sum(1), ex_scores, atol=1e-5, rtol=1e-4)        # the decomposition sums
                    absent = (~in_tok).float()
                    base = torch.einsum("btw,bw->bt", terms, absent @ En / absent.sum(-1, keepdim=True)) / sq
                    assert torch.allclose(base.sum(1), u["mu"], atol=1e-5, rtol=1e-4)
                    cz = (contrib - base[..., None]) / u["sd"][:, None, None]
                    zx = (ex_scores - u["mu"][:, None]) / u["sd"][:, None]
                    assert torch.allclose(cz.sum(1), zx, atol=1e-4, rtol=1e-4)
                    i = torch.arange(len(cstar))
                    assert torch.allclose(u["z_correct"], zx[i, cstar], atol=1e-5)
                    rr = lm.roles(cz, a, bt["listing"], cstar)
                    c_sum = sum(rr[f"c_{g}_{tk}"] for g in ("correct", "wrongents") for tk in lm.TOKENS) + rr["c_header"] + rr["c_o"] + rr["c_residual"]
                    w_sum = sum(rr[f"w_{g}_{tk}"] for g in ("own", "correct", "otherwrong") for tk in lm.TOKENS) + rr["w_header"] + rr["w_o"] + rr["w_residual"]
                    assert torch.allclose(c_sum, u["z_correct"], atol=1e-4) and torch.allclose(w_sum, u["z_wrong"], atol=1e-4)
                    a_sum = sum(rr[f"a_{g}_{tk}"] for g in ("correct", "wrongents") for tk in lm.TOKENS) + rr["a_header"]
                    assert torch.allclose(a_sum, torch.ones_like(a_sum), atol=1e-5)
                    same = cstar == bt["istar"]          # where the mapping's correct candidate is the drawn one's
                    assert bool(same.any())
                    st = lu.attention_stats(a, a, bt["sstar"])
                    assert torch.allclose(rr["a_correct_e"][same], st["l2_e"][same])
                    assert torch.allclose(rr["a_correct_K"][same], st["l2_k"][same])
        # rank and top-1 on hand-set scores; the readings
        sc = torch.zeros(1, 2048)
        ex = torch.tensor([[FIRST_NODE + 5, FIRST_NODE + 6, FIRST_NODE + 7, FIRST_NODE + 8]])
        sc[0, 5], sc[0, 100], sc[0, 6] = 2.0, 3.0, -1.0
        tk = torch.zeros(1, 2048, dtype=torch.bool)
        tk[0, 5:9] = True
        u = lm.unit_stats(sc, ex, torch.tensor([0]), tk, torch.zeros_like(tk))
        assert int(u["rank"]) == 2 and abs(float(u["mu"]) - 3.0 / 2044) < 1e-6
        assert lm.reading(3.5, 0.0, 0.8) == "positive retrieval" and lm.reading(3.5, -3.2, 0.8) == "hybrid"
        assert lm.reading(0.5, -3.5, 0.0) == "elimination" and lm.reading(1.5, -3.5, 0.0) == "neither"
        assert lm.reading(3.5, 0.0, 0.3) == "neither" and lm.reading(0.0, 0.0, 0.0) == "neither"
        # a trained run end to end: the sweep's accuracy equals lock_use's; the report; two layers refused
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, check_samples=3, score_samples=3, log_interval=1,
                  ckpt_interval=100, num_workers=0, device="cpu", batch_size=4, warmup_steps=2, eval_bs=8)
        with contextlib.redirect_stdout(io.StringIO()):
            ro = lu.train(lu.LockUseConfig(run_name="o1", arm="oracle", layers=1, **kw))
            lu.train(lu.LockUseConfig(run_name="o2", arm="oracle", **kw))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = lm.evaluate([os.path.join(d, "o1")], os.path.join(d, "mech"), "cpu", 3, 90123, 8)
            lm.main(["--report", os.path.join(d, "mech")])
        r1 = res["runs"][0]
        assert r1["units"] == 12 * 24 and abs(r1["sweep_accuracy"] - ro["score"]["pooled"]["sweep"]) < 1e-6
        assert r1["reading"] in ("positive retrieval", "elimination", "hybrid", "neither") and r1["predicted"] == "elimination"
        assert 1 <= r1["rank"][1] <= 2048 and 0 <= r1["top1"] <= 1 and len(r1["z_correct"]) == 3
        with open(os.path.join(d, "mech", "result.json")) as f:
            assert json.load(f)["runs"][0]["run"] == "o1"
        for want in ("the mechanism check", "z wrong exits", "own entry K / > / e", "| o1 |", "own e term < 0"):
            assert want in out.getvalue(), want
        with contextlib.redirect_stdout(io.StringIO()):                   # two layers (stage E3): decomposed too
            r2 = lm.evaluate([os.path.join(d, "o2")], os.path.join(d, "mech2"), "cpu", 3, 90123, 8)["runs"][0]
        assert r2["units"] == 12 * 24 and {"c_layer1", "c_layer2", "w_layer1", "w_layer2"} <= set(r2["decomposition"])
        dd = r2["decomposition"]
        c_sum = sum(dd[f"c_{g}_{tk}"] for g in ("correct", "wrongents") for tk in lm.TOKENS) + dd["c_header"] + dd["c_o"]
        assert abs(c_sum - (dd["c_layer1"] + dd["c_layer2"])) < 1e-4      # the positions' parts = the layers' parts
        torch.manual_seed(3)
        h2 = lu.new_heads(model, "main", layers=2)
        with torch.no_grad():
            h2.o_norm.weight.mul_(1.5)
            r = lu.forward(model, h2, bt, n, iso, nt, False, E, force_visit=True)
            terms, a, x, lt = lm.terms_of(h2, r["o2"], r["lock"])
            assert torch.allclose(terms.sum(1), h2.w_o(h2.o_norm(x)), atol=1e-5, rtol=1e-4)
            assert torch.allclose(terms[:, 1:].sum(1), lt.sum(1), atol=1e-5, rtol=1e-4) and lt.shape[1] == 2
            assert torch.allclose((terms.sum(1) @ En.T / sq).gather(1, bt["exits"] - FIRST_NODE), r["scores"],
                                  atol=1e-5, rtol=1e-4)


def test_lock_open():
    """Stage E2 (the open-vocabulary objective): full-vocabulary scores of the four exits equal the trained logits
    restricted to them; the loss is the cross-entropy on the correct exit's index over the labelled samples; an
    off-list prediction is invalid in the sweep, an exit implies its key, the sweep equals recomputing each mapping;
    the sweep's stats (hits, the invalid share, consistency over the valid ones); the check schedule; runs (main
    and oracle, both attention types, an interruption and resume), the result, the checks, the report per attention
    type; refusals."""
    import contextlib
    import io
    from looped_lm.extrap import lock_mech as lm
    from looped_lm.extrap import lock_open as lo
    from looped_lm.extrap import lock_use as lu
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention import MAPPINGS
    from looped_lm.extrap.retention_data import FIRST_NODE, lock_batch
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = load_walker(wd, "cpu")
        iso, E, nt = isolation(t), t["edges"], data.num_targets
        bt = lock_batch("eval", 90123, 0, 12, E, nt, stream=3, listing=True)
        En = lm.node_embeddings(model)
        ex = bt["exits"] - FIRST_NODE
        for arm, attn in (("main", "dot"), ("main", "qknorm"), ("oracle", "qknorm")):
            torch.manual_seed(2)
            h = lu.new_heads(model, arm, layers=1, attn=attn)
            r = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)
            lg = lo.open_logits(h, r["x2"], En)
            assert lg.shape == (12, 2048)
            assert torch.allclose(lg.gather(1, ex), r["scores"], atol=1e-5, rtol=1e-4)     # = the trained logits
            sig = torch.tensor(MAPPINGS[5]).expand(12, -1)
            r5 = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True, sigma=sig)
            assert torch.allclose(lo.open_logits(h, r5["x2"], En).gather(1, ex), r5["scores"], atol=1e-5, rtol=1e-4)
            lab = torch.ones(12, dtype=torch.bool)
            lab[::3] = False
            want = torch.nn.functional.cross_entropy(lg[lab], (bt["exits"].gather(1, bt["istar"][:, None])[:, 0] - FIRST_NODE)[lab])
            assert torch.allclose(lo.open_loss(lg, bt, lab), want)
            lo.open_loss(lg, bt, r["labelled"] | True).backward()
            assert h.w_o.weight.grad is not None and all(p.grad is None for p in model.parameters())
            with torch.no_grad():
                for E_try in (En, torch.where(torch.zeros(2048, 1, dtype=torch.bool).index_fill_(0, ex.flatten(), True),
                                              En, torch.zeros_like(En))):      # all nodes; only the exits non-zero
                    imp, four = lo.open_sweep(h, r, bt, E_try)
                    for k in (0, 11, 23):
                        sk = torch.tensor(MAPPINGS[k]).expand(12, -1)
                        rk = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True, sigma=sk)
                        top = lo.open_logits(h, rk["x2"], E_try).argmax(-1)
                        on = (ex == top[:, None]).any(1)
                        assert torch.equal(imp[:, k] == -1, ~on)                        # off-list: invalid
                        c = (ex == top[:, None]).float().argmax(1)
                        assert torch.equal(imp[:, k][on], sk.gather(1, c[:, None])[:, 0][on])
                        assert torch.equal(four[:, k], sk.gather(1, rk["choice"][:, None])[:, 0])
        # implied keys and the sweep's stats on hand-set values
        exits = torch.tensor([[FIRST_NODE + 3, FIRST_NODE + 9, FIRST_NODE + 4, FIRST_NODE + 7]])
        sg = torch.tensor([[2, 0, 3, 1]])
        for node, key in ((3, 2), (9, 0), (4, 3), (7, 1), (5, -1), (0, -1)):
            assert int(lo.implied_keys(torch.tensor([node]), exits, sg)) == key
        imp = torch.tensor([[1] * 12 + [2] * 6 + [-1] * 6, [-1] * 24, [0] * 8 + [3] * 8 + [1] * 8])
        st = lo.sweep_stats(imp, torch.tensor([1, 1, 0]))
        assert st["hits"].tolist() == [12, 0, 8] and torch.allclose(st["invalid"], torch.tensor([0.25, 1.0, 0.0]))
        assert abs(float(st["cons_valid"][0]) - 12 / 18) < 1e-6 and torch.isnan(st["cons_valid"][1])
        assert abs(float(st["cons_valid"][2]) - 1 / 3) < 1e-6 and st["modal_ok"].tolist() == [True, False, False]
        # the check schedule: every 100 to 2,000, every 500 after
        cfg = lo.LockOpenConfig(walker=wd, run_name="x")
        assert sum(lo.is_check(cfg, s_) for s_ in range(1, 10001)) == 36 and lo.is_check(cfg, 2000) and not lo.is_check(cfg, 2100)
        assert cfg.wf_init == "o_rms" and lo.LockOpenConfig(walker=wd, run_name="x", arm="oracle").wf_init == "default"
        assert lo.stalled({"exit_mass": 0.97, "loss": 1.40}) and not lo.stalled({"exit_mass": 0.97, "loss": 0.5})
        assert not lo.stalled({"exit_mass": 0.5, "loss": 1.39})
        # runs
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, dense_until=2, dense_interval=1, check_samples=3,
                  score_samples=3, log_interval=1, ckpt_interval=100, num_workers=0, device="cpu", batch_size=4,
                  warmup_steps=2, eval_bs=8)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert lo.train(lo.LockOpenConfig(run_name="od", arm="oracle", **kw), stop_after=2) == {"interrupted_at": 2}
            r_od = lo.train(lo.LockOpenConfig(run_name="od", arm="oracle", **kw))
            r_oq = lo.train(lo.LockOpenConfig(run_name="oq", arm="oracle", attn="qknorm", **kw))
            r_mq = lo.train(lo.LockOpenConfig(run_name="mq", arm="main", attn="qknorm", **kw))
            bench = lo.train(lo.LockOpenConfig(run_name="", bench_steps=2, arm="main", **kw))
        assert "resumed" in out.getvalue() and bench["step_ms"] > 0 and "W_f at o's scale" in out.getvalue()
        with open(os.path.join(d, "od", "metrics.jsonl")) as f:
            rows = [json.loads(line) for line in f]
        assert [x["step"] for x in rows if "check" in x] == [1, 2, 4]
        assert all({"grad/q1", "grad/k1", "train/acc4", "train/acc_open"} <= set(x) for x in rows if "train/loss" in x)
        ck = [x["check"] for x in rows if "check" in x]
        assert all(set(c["probes"]) == {"o2", "f", "x1"} and c["probes"]["x1"] is None and c["mech"]["units"] == 12
                   for c in ck)                                                    # the oracle: all, drawn
        for r_ in (r_od, r_oq, r_mq):
            p = r_["score"]["pooled"]
            assert r_["kind"] == "lock_open" and r_["case"] in ("pass", "fail") and set(r_["score"]["by_w"]) == {"1", "2", "3", "4"}
            assert {"loss", "exit_mass", "acc4", "acc_open", "offlist", "ent_2", "scale_2"} <= set(p)
            if p["n_labelled"]:                      # the tiny main runs visit nothing: None
                assert 0 <= p["exit_mass"] <= 1 and p["offlist"] + p["acc_open"] <= 1 + 1e-9   # correct implies on-list
            else:
                assert p["exit_mass"] is None and r_["score"]["mech"] is None
            assert {"first_mass_at", "first_acc4_at", "prediction2", "stalled", "collapse"} <= set(r_)
        p = r_od["score"]["pooled"]
        assert {"sweep", "sweep4", "invalid", "consistency_valid_median", "modal_ok", "end_to_end", "ceiling"} <= set(p)
        assert r_od["score"]["mech"]["units"] == 12 * 24 and abs(r_od["score"]["mech"]["top1"] - p["sweep"]) < 1e-9
        assert r_od["criterion"] == "open-vocabulary accuracy over the sweep >= 0.98" and r_od["wf_scale"] is None
        assert r_mq["attn"] == "qknorm" and r_mq["wf_scale"]["factor"] > 0 and r_mq["criterion"].endswith(">= 0.9")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c = lo.report([os.path.join(d, x) for x in ("od", "oq", "mq", "nothing")])
            lo.main(["--checks", os.path.join(d, "od"), os.path.join(d, "mq")])
        for want in ("stage E2, open vocabulary", "over the sweep (open)", "invalid", "exit mass", "ln 2048",
                     "the mechanism (over the sweep)", "Prediction 1", "Prediction 2", "never used the key",
                     "**dot: the oracle", "**qknorm: the oracle", "no result.json", "each check", "z correct"):
            assert want in out.getvalue(), want
        assert set(c) == {"dot", "qknorm"} and c["dot"]["oracle_runs"] == 1 and c["qknorm"]["main_runs"] == 1
        fake = lambda a, at, seed, case, reading=None, p2=None: {  # noqa: E731
            "run": f"{a}{at}{seed}", "arm": a, "attn": at, "seed": seed, "case": case, "prediction2": p2,
            "stalled": False, "score": {"mech": {"reading": reading}}}
        runs = ([fake("oracle", "qknorm", k, "pass", "positive retrieval", True) for k in range(3)]
                + [fake("main", "qknorm", 0, "pass", "hybrid", True), fake("main", "qknorm", 1, "pass", "elimination", False),
                   fake("main", "qknorm", 2, "fail", "neither", None)]
                + [fake("oracle", "dot", 0, "pass"), fake("oracle", "dot", 1, "fail"), fake("oracle", "dot", 2, "pass")]
                + [fake("main", "dot", k, "pass") for k in range(3)])
        c = lo.compare(runs)
        assert c["qknorm"]["oracle"] == "holds" and c["qknorm"]["reading"] == "holds" and c["qknorm"]["main_passed"] == 2
        assert c["qknorm"]["passing"] == 5 and c["qknorm"]["passing_retrieval"] == 4
        assert (c["qknorm"]["pred2_met"], c["qknorm"]["pred2_not_met"], c["qknorm"]["pred2_na"]) == (4, 1, 1)
        assert c["dot"]["oracle"] == "fails" and c["dot"]["reading"] == "not read"
        for bad in (dict(layers=3), dict(attn="x"), dict(arm="pooling"), dict(score_seed=12345), dict(steps=5),
                    dict(dense_until=3), dict(walker="")):
            try:
                lo.LockOpenConfig(**dict(kw, run_name="x", **bad)).validate()
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        lo.LockOpenConfig(**dict(kw, run_name="x", arm="oracle", attn="qknorm")).validate()
        a = lo.parse_args(["--walker", wd, "--run_name", "r", "--attn", "qknorm"])
        assert a.layers == 1 and a.steps == 10000 and a.check_interval == 500 and a.dense_until == 2000 and a.dense_interval == 100


def test_lock_open_two_layers():
    """Stage E3 (lock_open with two layers): the block with the same o' in both layers is the block; the swap code
    with the sample's own o' as the donor reproduces the unswapped decision in every swap; with the donor's o' in both
    layers it is the donor's own decision; the donors' keys differ from k*; x_1 is the first layer's state; the
    early checks (10, 25, 50; 39 checks in 10,000 steps) and a run's check steps; a two-layer run: the probe on x_1,
    layer 1's mass on O, the gradient norms per layer at each check, the swap test, the decomposition per layer, the
    report against an E2 baseline; prediction 3 and the swap lines in compare; refusals."""
    import contextlib
    import io
    from looped_lm.extrap import lock_mech as lm
    from looped_lm.extrap import lock_open as lo
    from looped_lm.extrap import lock_use as lu
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention_data import FIRST_NODE, lock_batch
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = load_walker(wd, "cpu")
        iso, E, nt = isolation(t), t["edges"], data.num_targets
        bt = lock_batch("eval", 90123, 0, 12, E, nt, stream=1, listing=True)
        En = lm.node_embeddings(model)
        for arm in ("main", "oracle"):
            torch.manual_seed(4)
            h = lu.new_heads(model, arm, layers=2)
            with torch.no_grad():
                for p_ in list(h.b_q.parameters()) + list(h.b_k.parameters()):
                    p_.mul_(30)                       # sharp attention, so a swapped o' matters
                r = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)
                x, attn, _, xs = h.block(r["o2"], r["lock"], return_states=True)
                assert torch.equal(x, r["x2"]) and torch.equal(xs[0], r["x1"]) and torch.equal(xs[1], x)
                x_same, _, _ = h.block(r["o2"], r["lock"], o2_layers=[r["o2"], r["o2"]])
                assert torch.equal(x_same, x)
                top = lo.open_logits(h, r["x2"], En).argmax(-1)
                for name, dec in lo.swap_decisions(h, r, r["o2"], En).items():
                    assert torch.equal(dec, top), name                       # identical o': the unswapped decision
                kd = lo.donor_keys(bt["kstar"], torch.Generator().manual_seed(0))
                assert not (kd == bt["kstar"]).any() and set(kd.tolist()) <= {0, 1, 2, 3}
                rd = lu.forward(model, h, {**bt, "kstar": kd}, n, iso, nt, False, E, force_visit=True)
                assert not torch.allclose(rd["o2"], r["o2"])
                sw = lo.swap_decisions(h, r, rd["o2"], En)
                assert torch.equal(sw["both"], lo.open_logits(h, rd["x2"], En).argmax(-1))   # the donor's own decision
                x_l1, a_l1, _ = h.block(r["o2"], r["lock"], o2_layers=[rd["o2"], r["o2"]])
                assert not torch.allclose(a_l1[0], attn[0])                    # layer 1 reads the donor's o'
                _, _, z_ref = h.block(r["o2"], r["lock"])
                _, a_l2, z_l2 = h.block(r["o2"], r["lock"], o2_layers=[r["o2"], rd["o2"]])
                assert torch.equal(a_l2[0], attn[0]) and torch.equal(z_l2[0], z_ref[0])   # layer 2 only: layer 1 untouched
                assert not torch.allclose(z_l2[1][:, 0], z_ref[1][:, 0])          # layer 2's key at O is the donor's
        # the early checks
        cfg = lo.LockOpenConfig(walker=wd, run_name="x", layers=2, early_checks="10,25,50")
        cfg.validate()
        steps = [s_ for s_ in range(1, 10001) if lo.is_check(cfg, s_)]
        assert steps[:5] == [10, 25, 50, 100, 200] and len(steps) == 39 and not lo.is_check(cfg, 20)
        for bad in (dict(early_checks="0"), dict(early_checks="a,b"), dict(layers=3), dict(early_checks="20000")):
            try:
                lo.LockOpenConfig(**dict(dict(walker=wd, run_name="x"), **bad)).validate()
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        # runs: an E2 baseline and an E3 run (oracle: every sample labelled)
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, dense_until=2, dense_interval=2, check_samples=3,
                  score_samples=3, log_interval=1, ckpt_interval=100, num_workers=0, device="cpu", batch_size=4,
                  warmup_steps=2, eval_bs=8)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            lo.train(lo.LockOpenConfig(run_name="e2", arm="oracle", **kw))
            r3 = lo.train(lo.LockOpenConfig(run_name="e3", arm="oracle", layers=2, early_checks="1,3", **kw))
            r3m = lo.train(lo.LockOpenConfig(run_name="e3m", arm="main", layers=2, early_checks="1,3", **kw))
        assert "on x_1" in out.getvalue() and "layer 1 on O" in out.getvalue()
        with open(os.path.join(d, "e3", "metrics.jsonl")) as f:
            rows = [json.loads(line) for line in f]
        ck = [x for x in rows if "check" in x]
        assert [x["step"] for x in ck] == [1, 2, 3, 4]
        assert all(set(x["check"]["grads"]) == {"q1", "k1", "q2", "k2"} and x["check"]["grads"]["q1"] > 0 for x in ck)
        assert all(x["check"]["probes"]["x1"] is not None and "l1_o" in x["check"]["pooled"] for x in ck)
        assert all({"grad/q1", "grad/k1", "grad/q2", "grad/k2"} <= set(x) for x in rows if "train/loss" in x)
        p = r3["score"]["pooled"]
        for nm in lo.SWAPS:
            assert 0 <= p[f"swap_{nm}_follow"] <= 1 and 0 <= p[f"swap_{nm}_same"] <= 1
        assert r3["layers"] == 2 and "first_open_at" in r3 and r3["early_checks"] == "1,3"
        assert {"c_layer1", "c_layer2"} <= set(r3["score"]["mech"]["decomposition"]) and r3m["layers"] == 2
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c = lo.report([os.path.join(d, "e3"), os.path.join(d, "e3m")], [os.path.join(d, "e2")])
            lo.main(["--checks", os.path.join(d, "e3")])
            lo.main(["--report", os.path.join(d, "e3"), "--baseline", os.path.join(d, "e2")])
        for want in ("stage E3, two layers", "the swap test", "layer 1 (query from e_D): on O", "on x_1",
                     "Prediction 3", "Prediction 4", "**dot, two layers:", "each layer's part", "probe x_1",
                     "the first check at or above 0.98"):
            assert want in out.getvalue(), want
        assert set(c) == {"dot, two layers"}
        fake = lambda a, seed, case, fo, f1, s2, layers=2: {  # noqa: E731
            "run": f"{a}{layers}{seed}", "arm": a, "attn": "dot", "seed": seed, "case": case, "layers": layers,
            "first_open_at": fo, "stalled": False,
            "score": {"mech": {"reading": "positive retrieval"}, "pooled": {"swap_layer1_follow": f1, "swap_layer2_same": s2}}}
        runs = [fake("oracle", k, "pass", 500, 0.95, 0.97) for k in range(3)] + [
            fake("main", 0, "pass", 600, 0.95, 0.5), fake("main", 1, "pass", 100, 0.5, 0.95), fake("main", 2, "fail", None, 0, 0)]
        base = [fake("main", k, "pass", 100, 0, 0, layers=1) for k in range(3)] + [fake("oracle", 0, "pass", 500, 0, 0, layers=1)]
        c = lo.compare(runs, base)["dot, two layers"]
        assert c["oracle"] == "holds" and c["main_passed"] == 2 and c["passing"] == 5
        assert c["swap1_follow"] == 4 and c["swap2_same"] == 4
        assert set(c["first_vs_e2"]) == {"main20", "main21", "oracle20"} and c["pred3_met"] == 1   # 600 > 100 only


def test_lock_open_full_context():
    """Stage E4 (the full context): the prompt's states are the iteration-1 core outputs; with the prompt masked the
    block reproduces E3's computation (the same weights in E3's heads), unmasked it differs; the masses on O, the lock
    and the prompt sum to 1 per layer; layer 2's mass on the exits' tokens in the prompt by hand; the feedback head's
    mass on the keyed step, by key; the decomposition with the prompt's term sums to the decision vector and, in z
    units, to the correct exit's z; the sweep and the swap code with the prompt; runs, the report against an E3
    baseline, the checks; prediction 4's lock line in compare; refusals."""
    import contextlib
    import io
    from looped_lm.extrap import lock_mech as lm
    from looped_lm.extrap import lock_open as lo
    from looped_lm.extrap import lock_use as lu
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention import MAPPINGS
    from looped_lm.extrap.retention_data import FIRST_NODE, lock_batch
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = load_walker(wd, "cpu")
        iso, E, nt = isolation(t), t["edges"], data.num_targets
        bt = lock_batch("eval", 90123, 0, 12, E, nt, stream=1, listing=True)
        En = lm.node_embeddings(model)
        tok = bt["tok"]
        # the prompt's states: the prelude and the core once over the prompt, with the walker's mask
        with torch.no_grad():
            mask = attention_mask(tok, iso)
            x, cos, sin = model.inputs(tok)
            for blk in list(model.prelude) + list(model.core):
                x = blk(x, cos, sin, mask)
        L = lu.LOCK
        for arm in ("main", "oracle"):
            torch.manual_seed(5)
            hf = lu.new_heads(model, arm, layers=2, context="full")
            with torch.no_grad():
                for p_ in list(hf.b_q.parameters()) + list(hf.b_k.parameters()):
                    p_.mul_(30)
            hl = lu.new_heads(model, arm, layers=2)
            hl.load_state_dict(hf.state_dict())                                    # no new parameters
            hf.eval()
            hl.eval()
            with torch.no_grad():
                r = lu.forward(model, hf, bt, n, iso, nt, False, E, force_visit=True)
                rl = lu.forward(model, hl, bt, n, iso, nt, False, E, force_visit=True)
                P = tok.shape[1]
                assert r["prompt"].shape == (len(tok), P, x.shape[-1]) and rl["prompt"] is None
                assert torch.allclose(r["prompt"], x.float(), atol=1e-5)
                assert torch.equal(r["o2"], rl["o2"]) and torch.equal(r["lock"], rl["lock"])
                assert r["a1"].shape[1] == 1 + L + P and rl["a1"].shape[1] == 1 + L
                # the prompt masked: E3's computation
                off = torch.zeros(len(tok), P, dtype=torch.bool)
                xm, am, zm, xsm = hf.block(r["o2"], r["lock"], prompt=r["prompt"], prompt_valid=off, return_states=True)
                x3, a3, z3, xs3 = hl.block(rl["o2"], rl["lock"], return_states=True)
                assert torch.allclose(xm, x3, atol=1e-6) and torch.allclose(xsm[0], xs3[0], atol=1e-6)
                assert torch.allclose(xm, rl["x2"], atol=1e-6)
                for li in range(2):
                    assert torch.allclose(am[li][:, :1 + L], a3[li], atol=1e-6) and float(am[li][:, 1 + L:].abs().max()) == 0
                    assert torch.allclose(zm[li][:, :1 + L], z3[li], atol=1e-5)
                assert torch.equal(lo.open_logits(hf, xm, En).argmax(-1), lo.open_logits(hl, rl["x2"], En).argmax(-1))
                assert not torch.allclose(r["x2"], rl["x2"], atol=1e-4)               # unmasked, the prompt matters
                # the masses
                st = lu.attention_stats(r["a1"], r["a2"], bt["sstar"], r["z1"], r["z2"])
                assert torch.allclose(st["l1_o"] + st["l1_lock"] + st["l1_prompt"], torch.ones(len(tok)), atol=1e-5)
                tot2 = st["l2_o"] + st["l2_header"] + st["l2_k"] + st["l2_arrow"] + st["l2_e"] + st["l2_other"] + st["l2_prompt"]
                assert torch.allclose(tot2, torch.ones(len(tok)), atol=1e-5) and float(st["l2_prompt"].min()) > 0
                st3 = lu.attention_stats(rl["a1"], rl["a2"], bt["sstar"])
                assert float(st3["l1_prompt"].abs().max()) == 0 and float(st3["l2_prompt"].abs().max()) == 0
                pc, po = lo.prompt_exit_mass(r["a2"], bt)
                for i in range(len(tok)):
                    ce = int(bt["exits"][i, bt["istar"][i]])
                    ex = set(bt["exits"][i].tolist())
                    w = r["a2"][i, 1 + L:]
                    want_c = sum(float(w[q]) for q in range(P) if int(tok[i, q]) == ce)
                    want_o = sum(float(w[q]) for q in range(P) if int(tok[i, q]) in ex and int(tok[i, q]) != ce)
                    assert abs(float(pc[i]) - want_c) < 1e-6 and abs(float(po[i]) - want_o) < 1e-6
                    assert any(int(tk) == ce for tk in tok[i])                    # the exits are in the prompt
                # the feedback head's mass on the keyed step
                if arm == "main":
                    assert torch.allclose(r["fb_attn"].sum(-1), torch.ones(len(tok)), atol=1e-5)
                    km = lo.keyed_mass(r["fb_attn"], bt["j"])
                    assert all(abs(float(km[i]) - float(r["fb_attn"][i, bt["j"][i]])) < 1e-7 for i in range(len(tok)))
                else:
                    assert r["fb_attn"] is None
                # the decomposition with the prompt's term
                terms, a, xx, lt = lm.terms_of(hf, r["o2"], r["lock"], r["prompt"])
                assert terms.shape[1] == 2 + L + 1 and torch.equal(a, r["a2"])
                q = hf.w_o(hf.o_norm(xx))
                assert torch.allclose(terms.sum(1), q, atol=1e-5, rtol=1e-4)
                assert torch.allclose(terms[:, 1:].sum(1), lt.sum(1), atol=1e-5, rtol=1e-4)
                u = lm.mech_batch(model, hf, bt, n, iso, nt, False, E, En, r=r, sigmas=[bt["sigma"]])
                c_sum = sum(u[f"c_{g}_{tk}"] for g in ("correct", "wrongents") for tk in lm.TOKENS) + u["c_header"] + u["c_o"] + u["c_residual"] + u["c_prompt"]
                w_sum = sum(u[f"w_{g}_{tk}"] for g in ("own", "correct", "otherwrong") for tk in lm.TOKENS) + u["w_header"] + u["w_o"] + u["w_residual"] + u["w_prompt"]
                assert torch.allclose(c_sum, u["z_correct"], atol=1e-4) and torch.allclose(w_sum, u["z_wrong"], atol=1e-4)
                assert torch.allclose(u["a_prompt"], st["l2_prompt"][r["labelled"]].float(), atol=1e-6)
                # the sweep and the swap code with the prompt
                imp, _ = lo.open_sweep(hf, r, bt, En)
                sig = torch.tensor(MAPPINGS[5]).expand(len(tok), -1)
                r5 = lu.forward(model, hf, bt, n, iso, nt, False, E, force_visit=True, sigma=sig)
                assert torch.equal(imp[:, 5], lo.implied_keys(lo.open_logits(hf, r5["x2"], En).argmax(-1), bt["exits"], sig))
                top = lo.open_logits(hf, r["x2"], En).argmax(-1)
                for name, dec in lo.swap_decisions(hf, r, r["o2"], En).items():
                    assert torch.equal(dec, top), name
                kd = lo.donor_keys(bt["kstar"], torch.Generator().manual_seed(0))
                rd = lu.forward(model, hf, {**bt, "kstar": kd}, n, iso, nt, False, E, force_visit=True)
                assert torch.equal(rd["prompt"], r["prompt"])                     # the prompt doesn't depend on the key
                assert torch.equal(lo.swap_decisions(hf, r, rd["o2"], En)["both"], lo.open_logits(hf, rd["x2"], En).argmax(-1))
        # the per-key summary of the keyed mass
        s_ = {"labelled": torch.tensor([True, True, True, False]), "visited": torch.tensor([True, True, True, False]),
              "kstar": torch.tensor([0, 0, 2, 0]), "fb_keyed": torch.tensor([0.2, 0.4, 0.9, 1.0])}
        sm = lo.summarize(s_)
        assert abs(sm["fb_keyed_k0"] - 0.3) < 1e-6 and sm["fb_keyed_k1"] is None and abs(sm["fb_keyed_k2"] - 0.9) < 1e-6
        # refusals
        for bad in (dict(context="full"), dict(context="x"), dict(context="full", layers=1)):
            try:
                lo.LockOpenConfig(**dict(dict(walker=wd, run_name="x"), **bad)).validate()
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        lo.LockOpenConfig(walker=wd, run_name="x", layers=2, context="full").validate()
        try:
            lu.new_heads(model, "main", layers=1, context="full")
            raise AssertionError("accepted context full with one layer")
        except ValueError:
            pass
        # runs: an E3 baseline and E4 runs
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, dense_until=2, dense_interval=2, check_samples=3,
                  score_samples=3, log_interval=1, ckpt_interval=100, num_workers=0, device="cpu", batch_size=4,
                  warmup_steps=2, eval_bs=8, layers=2, early_checks="1")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            lo.train(lo.LockOpenConfig(run_name="e3", arm="oracle", **kw))
            r4 = lo.train(lo.LockOpenConfig(run_name="e4", arm="oracle", context="full", **kw))
            r4m = lo.train(lo.LockOpenConfig(run_name="e4m", arm="main", context="full", **kw))
        assert r4["context"] == "full" and r4m["context"] == "full"
        p = r4["score"]["pooled"]
        assert p["l1_prompt"] > 0 and p["l2_prompt"] > 0 and p["l2_prompt_correct"] is not None
        assert abs(p["l1_o"] + p["l1_lock"] + p["l1_prompt"] - 1) < 1e-5
        assert "c_prompt" in r4["score"]["mech"]["decomposition"] and p.get("fb_keyed") is None     # the oracle: no head
        assert p["l2_o"] is not None and 0 <= p["l2_o"] <= 1
        os.makedirs(os.path.join(d, "keys_like"))
        with open(os.path.join(d, "keys_like", "result.json"), "w") as f:
            json.dump({"kind": "lock_keys", "runs": []}, f)
        with contextlib.redirect_stdout(io.StringIO()):
            got = lo.load_results([os.path.join(d, "e3"), os.path.join(d, "keys_like")])
        assert [x["run"] for x in got] == ["e3"]                                  # another kind's result is skipped
        with open(os.path.join(d, "e4", "metrics.jsonl")) as f:
            ck = [x for x in (json.loads(line) for line in f) if "check" in x]
        assert [x["step"] for x in ck] == [1, 2, 4] and all(x["check"]["pooled"]["l1_prompt"] > 0 for x in ck)
        with open(os.path.join(d, "e4", "config.json")) as f:
            assert json.load(f)["lock_open"]["context"] == "full"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c = lo.report([os.path.join(d, "e4"), os.path.join(d, "e4m")], [os.path.join(d, "e3")])
            lo.main(["--checks", os.path.join(d, "e4")])
        for want in ("stage E4, two layers, the full context", "layer 2 on the prompt", "on the correct exit's tokens there",
                     "on the prompt", "the prompt's part of the score", "later than E3's",
                     "layer 2 mostly on the lock's correct e", "layer 1 on the lock / the prompt",
                     "**dot, two layers, the full context:"):
            assert want in out.getvalue(), want
        assert set(c) == {"dot, two layers, the full context"}
        # prediction 3 against E3 and prediction 4's lock line
        fake = lambda a, seed, case, fo, e, pcm, ctx="full": {  # noqa: E731
            "run": f"{a}{ctx}{seed}", "arm": a, "attn": "dot", "seed": seed, "case": case, "layers": 2, "context": ctx,
            "first_open_at": fo, "stalled": False,
            "score": {"mech": {"reading": "positive retrieval"}, "pooled": {
                "swap_layer1_follow": 1.0, "swap_layer2_same": 1.0, "l2_e": e, "l2_prompt_correct": pcm,
                "l2_prompt_other": 0.0}}}
        runs = [fake("oracle", k, "pass", 300, 0.9, 0.05) for k in range(3)] + [
            fake("main", 0, "pass", 200, 0.6, 0.3), fake("main", 1, "pass", 500, 0.45, 0.0), fake("main", 2, "fail", None, 0, 0)]
        base = [fake("oracle", k, "pass", 200, 0, 0, ctx="lock") for k in range(3)] + [fake("main", 0, "pass", 200, 0, 0, ctx="lock")]
        cc = lo.compare(runs, base)["dot, two layers, the full context"]
        assert cc["lock_e"] == 4 and cc["passing"] == 5                         # main s1 at 0.45 below the line
        assert set(cc["first_vs_e2"]) == {"oraclefull0", "oraclefull1", "oraclefull2", "mainfull0"} and cc["pred3_met"] == 3


def test_lock_e4_diagnosis():
    """Stage E4's diagnosis. Context expansion: the nested masks; forward's prompt mask is the block's; at 0 prompt
    positions the expansion reproduces the E3 run's recorded score (the sweep, layer 1's mass on O, the swaps); the
    masses sum to 1; E4 runs refused; the reading. The gradient split: A + B is the loss, the terms' gradients on O's
    logit add up to the loss's; the rerun reproduces the original run (layer 1's mass on O at its logged checks); the
    run conditions and the verdict on hand-set values; the reports."""
    import contextlib
    import io
    from looped_lm.extrap import lock_expand as lx
    from looped_lm.extrap import lock_mech as lm
    from looped_lm.extrap import lock_open as lo
    from looped_lm.extrap import lock_split as ls
    from looped_lm.extrap import lock_use as lu
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention import MAPPINGS
    from looped_lm.extrap.retention_data import lock_batch
    # the nested masks
    ms = lx.nested_masks(5, 20, (0, 3, 8, 20, 495), torch.Generator().manual_seed(0))
    assert [int(ms[k][0].sum()) for k in (0, 3, 8, 20, 495)] == [0, 3, 8, 20, 20]
    assert bool((ms[3] <= ms[8]).all()) and bool((ms[8] <= ms[20]).all()) and not torch.equal(ms[8][0], ms[8][1])
    assert lx.reading(0.95, 0.92) == "handles the distractors" and lx.reading(0.95, 0.5).startswith("doesn't")
    assert lx.reading(0.85, 0.95).startswith("doesn't") and lx.reading(None, None).startswith("doesn't")
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = load_walker(wd, "cpu")
        iso, E, nt = isolation(t), t["edges"], data.num_targets
        En = lm.node_embeddings(model)
        bt = lock_batch("eval", 90123, 0, 8, E, nt, stream=1, listing=True)
        torch.manual_seed(2)
        hf = lu.new_heads(model, "oracle", layers=2, context="full")
        hf.eval()
        with torch.no_grad():
            m = lx.nested_masks(8, bt["tok"].shape[1], (7,), torch.Generator().manual_seed(1))[7]
            r = lu.forward(model, hf, bt, n, iso, nt, False, E, force_visit=True, prompt_valid=m)
            x, a, _ = hf.block(r["o2"], r["lock"], prompt=r["prompt"], prompt_valid=m)
            assert torch.equal(x, r["x2"]) and float(a[0][:, 1 + lu.LOCK:][~m].abs().max()) == 0
            assert torch.allclose(a[0][:, 1 + lu.LOCK:].sum(-1), a[0][:, 1 + lu.LOCK:][m].view(8, 7).sum(-1))
            imp, _ = lo.open_sweep(hf, r, bt, En)                              # the sweep keeps the mask
            sig = torch.tensor(MAPPINGS[3]).expand(8, -1)
            x3, _, _ = hf.block(r["o2"], lu.lock_of(r["table"], r["header"], sig, bt["listing"]), prompt=r["prompt"],
                                prompt_valid=m)
            assert torch.equal(imp[:, 3], lo.implied_keys(lo.open_logits(hf, x3, En).argmax(-1), bt["exits"], sig))
            terms, _, xx, _ = lm.terms_of(hf, r["o2"], r["lock"], r["prompt"], m)
            assert torch.allclose(xx, r["x2"]) and torch.allclose(terms.sum(1), hf.w_o(hf.o_norm(xx)), atol=1e-5, rtol=1e-4)
        # tiny runs: an E3 oracle (expansion and split), an E4 oracle (split)
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, dense_until=2, dense_interval=2, check_samples=3,
                  score_samples=3, log_interval=1, ckpt_interval=100, num_workers=0, device="cpu", batch_size=4,
                  warmup_steps=2, eval_bs=8, layers=2, early_checks="1")
        with contextlib.redirect_stdout(io.StringIO()):
            r3 = lo.train(lo.LockOpenConfig(run_name="e3o", arm="oracle", **kw))
            lo.train(lo.LockOpenConfig(run_name="e4o", arm="oracle", context="full", **kw))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = lx.evaluate([os.path.join(d, "e3o")], os.path.join(d, "expand"), "cpu", 3, 90123, 8, sizes=(0, 5, 495))
            lx.main(["--report", os.path.join(d, "expand")])
        rx = res["runs"][0]
        b0, p3 = rx["by_size"]["0"], r3["score"]["pooled"]
        for k in ("sweep", "l1_o", "swap_layer1_follow", "swap_layer1_same", "swap_layer2_follow", "swap_layer2_same"):
            assert abs(b0[k] - p3[k]) < 1e-6, k                                # 0 prompt positions: E3's score
        assert b0["l1_prompt"] == 0 and rx["by_size"]["495"]["l1_prompt"] > 0 and rx["prompt_len"] == bt["tok"].shape[1]
        for k in ("0", "5", "495"):
            bb = rx["by_size"][k]
            assert abs(bb["l1_o"] + bb["l1_lock"] + bb["l1_prompt"] - 1) < 1e-5
        assert rx["by_size"]["5"]["l1_prompt"] < rx["by_size"]["495"]["l1_prompt"]
        for want in ("context expansion", "| e3o | 495 |", "Handles the distractors:"):
            assert want in out.getvalue(), want
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                lx.evaluate([os.path.join(d, "e4o")], os.path.join(d, "x"), "cpu", 3, 90123, 8)
            raise AssertionError("expanded an E4 run")
        except ValueError:
            pass
        # the gradient split: the terms and their gradients add up
        torch.manual_seed(3)
        h = lu.new_heads(model, "oracle", layers=2, context="full")
        with torch.enable_grad():
            r = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)
            logits = lo.open_logits(h, r["x2"], En)
            A, B = ls.split_terms(logits, bt)
            ce = torch.nn.functional.cross_entropy(logits, lo.gold_of(bt), reduction="none")
            assert torch.allclose(A + B, ce, atol=1e-5) and bool((A >= 0).all()) and bool((B >= 0).all())
            ga = torch.autograd.grad(A.sum(), r["z1"], retain_graph=True)[0][:, 0]
            gb = torch.autograd.grad(B.sum(), r["z1"], retain_graph=True)[0][:, 0]
            gc = torch.autograd.grad(ce.sum(), r["z1"])[0][:, 0]
            assert torch.allclose(ga + gb, gc, atol=1e-6) and float(ga.abs().max()) > 0
        # the rerun reproduces the original runs (CPU: exactly) and leaves them untouched
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = ls.evaluate([os.path.join(d, "e4o"), os.path.join(d, "e3o")], os.path.join(d, "split"), "cpu", 3, 8,
                              steps=(1, 2))
            ls.main(["--report", os.path.join(d, "split")])
        for rr in res["runs"]:
            assert set(rr["by_step"]) == {"1", "2"} and rr["context"] == ("full" if rr["run"] == "e4o" else "lock")
            for s_ in ("1", "2"):
                assert abs(rr["by_step"][s_]["l1_o"] - rr["original_l1_o"][s_]) < 1e-5, (rr["run"], s_)
            b = rr["by_step"]["2"]
            assert b["n"] == 12 and b["gA"]["mean"] is not None and 0 <= b["gA"]["above0"] <= 1
        assert res["runs"][0]["by_step"]["2"]["l1_prompt"] > 0 and res["runs"][1]["by_step"]["2"]["l1_prompt"] == 0
        assert os.path.exists(os.path.join(d, "e4o", "result.json"))                  # the original run untouched
        for want in ("the gradient split", "| e4o | 1 |", "The competition hypothesis:"):
            assert want in out.getvalue(), want
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ls.evaluate([os.path.join(d, "e3o")], os.path.join(d, "split"), "cpu", 3, 8, steps=(1, 2))
            raise AssertionError("reran over an existing checkpoint")
        except SystemExit:
            pass
    # the run conditions and the verdict on hand-set values
    st = lambda ga, gb: {"gA": {"mean": ga}, "gB": {"mean": gb}}  # noqa: E731
    yes4 = {str(s_): st(2e-3, -1e-3) for s_ in ls.READ_STEPS}
    assert ls.run_condition("full", yes4)["all"] and not ls.run_condition("lock", yes4)["all"]
    no4 = dict(yes4, **{"50": st(-2e-3, 1e-3)})                                # A's gradient raises O's score
    assert not ls.run_condition("full", no4)["all"] and ls.run_condition("full", no4)["per_step"]["50"] is False
    small = dict(yes4, **{"25": st(1e-3, -2e-3)})
    assert not ls.run_condition("full", small)["all"]
    yes3 = {str(s_): st(1e-4, -1e-3) for s_ in ls.READ_STEPS}
    assert ls.run_condition("lock", yes3)["all"]
    fake = lambda ctx, ok: {"context": ctx, "condition": {"all": ok}}  # noqa: E731
    assert ls.verdict([fake("full", True)] * 3 + [fake("lock", True)] * 3) == ls.SUPPORTED
    assert ls.verdict([fake("full", True)] * 3 + [fake("lock", True)] * 2 + [fake("lock", False)]) == ls.NOT_SUPPORTED
    assert ls.verdict([fake("full", True)] * 3) == ls.NOT_SUPPORTED


def test_lock_keys():
    """Stage E3's key check (no training): the pairings and readings on hand-set matrices; the sweep's confusion
    matrix by k* with the invalid column; the probe's confusion matrix agrees with its accuracy; layer 1 by key; runs
    evaluated end to end (the cosines are the heads' keys', the sweep's diagonal is lock_open's sweep accuracy, a main
    run with no visited sample), the report."""
    import contextlib
    import io
    from looped_lm.extrap import lock_keys as lk
    from looped_lm.extrap import lock_open as lo
    from looped_lm.extrap import lock_use as lu
    # pairings: cosines
    cos = torch.eye(4).tolist()
    cos[0][2] = cos[2][0] = 0.95
    cos[1][3] = cos[3][1] = 0.92
    assert lk.cos_pairs(cos) == ((0, 2), (1, 3)) and not lk.distinct(cos)
    cos[1][3] = cos[3][1] = 0.85
    assert lk.cos_pairs(cos) is None and lk.cos_matching(cos)[0] == ((0, 2), (1, 3))
    flat = [[1.0 if a == b else 0.1 * (-1) ** (a + b) for b in range(4)] for a in range(4)]
    assert lk.distinct(flat) and lk.cos_pairs(flat) is None
    # pairings: confusion matrices (rows k*, columns K1-K4 and invalid)
    paired = [[50, 1, 49, 0, 0], [0, 48, 2, 50, 0], [47, 0, 53, 0, 0], [1, 50, 0, 49, 0]]
    assert lk.conf_pairs(paired) == ((0, 2), (1, 3)) and lk.conf_pairs([r[:4] for r in paired]) == ((0, 2), (1, 3))
    assert lk.conf_pairs([[50, 20, 30, 0, 0], [0, 48, 2, 50, 0], [47, 0, 53, 0, 0], [1, 50, 0, 49, 0]]) is None  # 0.8
    assert lk.conf_pairs([[50, 1, 49, 0, 0], [0, 50, 0, 50, 0], [0, 50, 50, 0, 0], [1, 50, 0, 49, 0]]) is None  # not mutual
    assert lk.conf_pairs([[50, 0, 40, 0, 10], [0, 50, 0, 50, 0], [50, 0, 50, 0, 0], [0, 50, 0, 50, 0]]) == ((0, 2), (1, 3))
    assert lk.conf_pairs([[50, 0, 30, 0, 20], [0, 50, 0, 50, 0], [50, 0, 50, 0, 0], [0, 50, 0, 50, 0]]) is None  # invalid
    assert lk.conf_pairs([[0] * 5] + paired[1:]) is None
    assert lk.conf_pairs([[95, 0, 5, 0, 0], [0, 96, 0, 4, 0], [3, 0, 97, 0, 0], [0, 2, 0, 98, 0]]) is None  # accurate
    pairs_cos = torch.eye(4).tolist()
    pairs_cos[0][2] = pairs_cos[2][0] = pairs_cos[1][3] = pairs_cos[3][1] = 0.95
    assert lk.merge_reading(pairs_cos, paired) == lk.READ_EMB
    assert lk.merge_reading(flat, paired) == lk.READ_PATH
    other = [[50, 49, 1, 0, 0], [48, 50, 2, 0, 0], [0, 0, 53, 47, 0], [1, 0, 50, 49, 0]]          # K1-K2, K3-K4
    assert lk.conf_pairs(other) == ((0, 1), (2, 3)) and lk.merge_reading(pairs_cos, other) == lk.READ_NONE
    diag = [[100 if a == b else 0 for b in range(5)] for a in range(4)]
    assert lk.merge_reading(flat, diag) == lk.READ_NONE and lk.merge_reading(pairs_cos, diag) == lk.READ_NONE
    # the split by key
    bk = lambda os_, hs: [{"o": o, "header": h} for o, h in zip(os_, hs)]  # noqa: E731
    assert lk.split_reading(bk([0.9, 0.1, 0.95, 0.99], [0.05, 0.85, 0.0, 0.0])) == lk.SPLIT_YES
    assert lk.split_reading(bk([0.9, 0.1, 0.1, 0.99], [0.05, 0.85, 0.85, 0.0])) == lk.SPLIT_NO
    assert lk.split_reading(bk([0.75] * 4, [0.25] * 4)) == lk.SPLIT_NO
    assert lk.split_reading(bk([0.9, 0.1, 0.4, 0.99], [0.05, 0.85, 0.0, 0.0])) == lk.SPLIT_NO
    assert lk.split_reading(bk([None] * 4, [None] * 4)) == lk.SPLIT_NO
    kst = torch.tensor([0, 0, 1, 3])
    by = lk.layer1_by_key(kst, torch.tensor([0.9, 0.7, 0.1, 0.5]), torch.tensor([0.0, 0.2, 0.8, 0.5]))
    assert by[0]["n"] == 2 and abs(by[0]["o"] - 0.8) < 1e-6 and abs(by[0]["header"] - 0.1) < 1e-6
    assert by[1]["header_over_o"] == 1.0 and by[2]["n"] == 0 and by[2]["o"] is None and by[3]["header_over_o"] == 0.0
    # the sweep's confusion matrix
    imp = torch.tensor([[0, 0, 2, -1], [1, 1, 1, 1], [3, -1, -1, 0]])
    sc = lk.sweep_confusion(torch.tensor([0, 1, 0]), imp)
    assert sc[0] == [3, 0, 1, 1, 3] and sc[1] == [0, 4, 0, 0, 0] and sc[2] == [0] * 5 and sum(map(sum, sc)) == 12
    # the probe's confusion matrix agrees with its accuracy
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 4, (200,), generator=g)
    x = torch.randn(200, 8, generator=g) + 0.8 * torch.nn.functional.one_hot(y, 8).float()
    cm = lu.linear_probe(x, y, confusion=True)
    acc = lu.linear_probe(x, y)
    assert len(cm) == 4 and sum(map(sum, cm)) == 100 and abs(sum(cm[i][i] for i in range(4)) / 100 - acc) < 1e-9
    assert [sum(r) for r in cm] == torch.bincount(y[1::2], minlength=4).tolist()
    assert lu.linear_probe(x[:2], y[:2], confusion=True) is None
    # runs end to end
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, dense_until=2, dense_interval=2, check_samples=3,
                  score_samples=3, log_interval=1, ckpt_interval=100, num_workers=0, device="cpu", batch_size=4,
                  warmup_steps=2, eval_bs=8)
        with contextlib.redirect_stdout(io.StringIO()):
            ro = lo.train(lo.LockOpenConfig(run_name="o3", arm="oracle", layers=2, **kw))
            lo.train(lo.LockOpenConfig(run_name="m3", arm="main", layers=2, **kw))
            lo.train(lo.LockOpenConfig(run_name="m2", arm="main", **kw))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = lk.evaluate([os.path.join(d, x) for x in ("o3", "m3", "m2")], os.path.join(d, "keys"), "cpu", 3,
                              90123, 8)
            lk.main(["--report", os.path.join(d, "keys")])
        r3, rm, r2 = res["runs"]
        ck = torch.load(os.path.join(d, "o3", "ckpt_latest.pt"), weights_only=False)
        kv = torch.nn.functional.normalize(ck["heads"]["keys.weight"].float(), dim=-1)
        assert torch.allclose(torch.tensor(r3["key_cos"]), kv @ kv.T, atol=1e-6)
        assert r3["n_labelled"] == 12 and sum(map(sum, r3["sweep_confusion"])) == 12 * 24
        diag_share = sum(r3["sweep_confusion"][i][i] for i in range(4)) / (12 * 24)
        assert abs(diag_share - ro["score"]["pooled"]["sweep"]) < 1e-6
        assert set(r3["probes"]) == {"o2"} and len(r3["layer1_by_key"]) == 4
        assert sum(b["n"] for b in r3["layer1_by_key"]) == 12 and r3["split_reading"] in (lk.SPLIT_YES, lk.SPLIT_NO)
        assert r3["merge_reading"] in (lk.READ_EMB, lk.READ_PATH, lk.READ_NONE)
        assert set(rm["probes"]) == {"o2", "f"} and "layer1_by_key" in rm and rm["layers"] == 2
        assert "layer1_by_key" not in r2 and r2["layers"] == 1
        with open(os.path.join(d, "keys", "result.json")) as f:
            assert [x["run"] for x in json.load(f)["runs"]] == ["o3", "m3", "m2"]
        for want in ("the key check", "cosine similarities", "the best pairing by cosine", "implied keys over the "
                     "sweep", "the probe on o'", "**the merge:", "Layer 1's attention by k*", "more on lock: than on O"):
            assert want in out.getvalue(), want


def test_lock_e5_head_start():
    """Stage E5 (the faded head start): the schedule; the bias reaches layer 1's logit for O only (not layer 2's, not
    a one-layer block), and with all logits equal it gives O e^b / (e^b + N - 1), 1/14 at E4's 509 positions; with the
    head start at 0 the two scorings are identical, above 0 they differ; the readings on hand-set checks; refusals; a
    run: the step-0 check, the checks through HEAD_END scored twice, the reading in the result, the report and the
    side-by-side table."""
    import contextlib
    import io
    import math
    from looped_lm.extrap import lock_open as lo
    from looped_lm.extrap import lock_use as lu
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention_data import lock_batch
    # the schedule
    on, off = type("C", (), {"head_start": 1})(), type("C", (), {"head_start": 0})()
    H = lo.HEAD_START
    assert abs(H - math.log(508 / 13)) < 1e-12 and abs(math.exp(H) / (math.exp(H) + 508) - 1 / 14) < 1e-12
    assert [lo.head_start_at(on, s) for s in (0, 1, 500)] == [H, H, H]
    assert abs(lo.head_start_at(on, 750) - H / 2) < 1e-12 and abs(lo.head_start_at(on, 900) - H / 5) < 1e-12
    assert lo.head_start_at(on, 1000) == 0.0 and lo.head_start_at(on, 5000) == 0.0
    assert all(lo.head_start_at(off, s) == 0.0 for s in (0, 500, 750))
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        model, t, data, n, _ = load_walker(wd, "cpu")
        iso, E, nt = isolation(t), t["edges"], data.num_targets
        bt = lock_batch("eval", 90123, 0, 6, E, nt, stream=1, listing=True)
        torch.manual_seed(3)
        h = lu.new_heads(model, "main", layers=2, context="full")
        h.eval()
        with torch.no_grad():
            r0 = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)
            h.o_bias = 1.7
            r1 = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)
            dz = r1["z1"] - r0["z1"]
            assert torch.allclose(dz[:, 0], torch.full_like(dz[:, 0], 1.7), atol=1e-5) and float(dz[:, 1:].abs().max()) < 1e-5
            assert float((r1["a1"][:, 0] - r0["a1"][:, 0]).min()) > 0 and not torch.allclose(r1["x2"], r0["x2"])
            # layer 2's logits for the same x_1 are untouched: the bias is layer 1's only
            x, at, zz, xs = h.block(r1["o2"], r1["lock"], prompt=r1["prompt"], return_states=True)
            h.o_bias = 0.0
            s2 = h.n_s[1](torch.cat([r1["o2"][:, None], r1["lock"], r1["prompt"]], 1))
            want = h.logits(h.b_k[1](s2), h.b_q[1](h.n_x[1](xs[0])))
            assert torch.allclose(zz[1], want, atol=1e-5)
            # equal logits everywhere: O's share e^b / (e^b + N - 1)
            for p_ in h.b_q[0].parameters():
                p_.zero_()
            h.o_bias = H
            r2 = lu.forward(model, h, bt, n, iso, nt, False, E, force_visit=True)
            N = r2["a1"].shape[1]
            assert torch.allclose(r2["a1"][:, 0], torch.full_like(r2["a1"][:, 0], math.exp(H) / (math.exp(H) + N - 1)), atol=1e-5)
            h.o_bias = 0.0
            # a one-layer block ignores it (O isn't attended there)
            h1 = lu.new_heads(model, "oracle", layers=1)
            h1.eval()
            ra = lu.forward(model, h1, bt, n, iso, nt, False, E)
            h1.o_bias = 2.0
            rb = lu.forward(model, h1, bt, n, iso, nt, False, E)
            assert torch.equal(ra["x2"], rb["x2"])
        # the unit test: with the head start at 0 the two scorings are identical; above 0 they differ
        En = lo.lm.node_embeddings(model)
        torch.manual_seed(4)
        hs = lu.new_heads(model, "oracle", layers=2, context="full")
        sc = lambda: lo.score(model, hs, 12345, 3, E, nt, n, iso, False, 8, False, En, True)  # noqa: E731
        c, c_off = lo.scored_twice(hs, sc, 0.0)
        assert json.dumps(c, sort_keys=True) == json.dumps(c_off, sort_keys=True) and hs.o_bias == 0.0
        c, c_off = lo.scored_twice(hs, sc, H)
        assert c["pooled"]["l1_o"] > c_off["pooled"]["l1_o"] and hs.o_bias == H
        hs.o_bias = 0.0
        assert json.dumps(sc(), sort_keys=True) == json.dumps(c_off, sort_keys=True)
    # the readings, on hand-set checks (accuracy over the visited samples: with / without)
    def rows(pairs):
        return [{"step": s, "check": {"pooled": {"acc_open_visited": a}},
                 **({"check_off": {"pooled": {"acc_open_visited": b}}} if b is not None else {})} for s, a, b in pairs]
    steps = (0, 10, 25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100)
    def run(w, wo):
        return lo.head_start_reading(rows([(s, w(s), wo(s) if s <= 1000 else None) for s in steps]))
    assert run(lambda s: 0.9 if s >= 300 else 0.1, lambda s: 0.6 if s >= 400 else 0.1)["reading"] == "both rise"
    g = run(lambda s: 0.9 if s >= 300 else 0.1, lambda s: 0.2 if s < 1000 else 0.9)
    assert g["reading"].startswith("dependent; the gap closes") and g["first_with"] == 300 and g["first_without"] == 1000
    assert run(lambda s: 0.9 if 300 <= s < 1000 else 0.2, lambda s: 0.2)["reading"].startswith("dependent; the gap doesn't")
    assert run(lambda s: 0.3 if s <= 1000 else 0.9, lambda s: 0.1)["reading"] == "neither"   # after 1,000 not read
    assert run(lambda s: 0.7 if s >= 700 else 0.2, lambda s: 0.2)["reading"].startswith("none of the three")
    assert run(lambda s: 0.5, lambda s: 0.5)["reading"] == "both rise"                       # the line inclusive
    # refusals
    for bad in (dict(head_start=1, layers=2), dict(head_start=2, layers=2, context="full")):
        try:
            lo.LockOpenConfig(**dict(dict(walker="w", run_name="x"), **bad)).validate()
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        lo.LockOpenConfig(walker=wd, run_name="x", layers=2, context="full", head_start=1).validate()
        kw = dict(walker=wd, out_dir=d, steps=4, check_interval=2, dense_until=2, dense_interval=2, check_samples=3,
                  score_samples=3, log_interval=1, ckpt_interval=100, num_workers=0, device="cpu", batch_size=4,
                  warmup_steps=2, eval_bs=8, layers=2, early_checks="1", context="full")
        with contextlib.redirect_stdout(io.StringIO()):
            r5 = lo.train(lo.LockOpenConfig(run_name="e5", arm="oracle", head_start=1, **kw))
            r5m = lo.train(lo.LockOpenConfig(run_name="e5m", arm="main", head_start=1, **kw))
            r4 = lo.train(lo.LockOpenConfig(run_name="e4", arm="oracle", **kw))
        assert r5["head_start"] == 1 and r5["head_start_reading"]["reading"] and r4["head_start_reading"] is None
        with open(os.path.join(d, "e5", "metrics.jsonl")) as f:
            ck = [x for x in (json.loads(line) for line in f) if "check" in x]
        assert [x["step"] for x in ck] == [0, 1, 2, 4] and all("check_off" in x and x["head_start"] == H for x in ck)
        assert all(x["check"]["pooled"]["l1_o"] > x["check_off"]["pooled"]["l1_o"] for x in ck)
        assert all(x["check"]["probes"].get("x1") is not None and x["check_off"]["probes"].get("x1") is not None for x in ck)
        with open(os.path.join(d, "e4", "metrics.jsonl")) as f:
            ck4 = [x for x in (json.loads(line) for line in f) if "check" in x]
        assert [x["step"] for x in ck4] == [1, 2, 4] and not any("check_off" in x for x in ck4)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cc = lo.report([os.path.join(d, "e5"), os.path.join(d, "e5m"), os.path.join(d, "e4")])
            lo.main(["--checks", os.path.join(d, "e5")])
        for want in ("stage E5, two layers, the full context, the head start", "the head start (accuracy over the visited",
                     "**dot, two layers, the full context, the head start:", "layer 1 on O >= 0.5 in",
                     "The head start's readings: e5", "scored with the head start at its current value and with it removed",
                     "| 0 | 3.666 |"):
            assert want in out.getvalue(), want
        assert set(cc) == {"dot, two layers, the full context", "dot, two layers, the full context, the head start"}
        # prediction 3's counts over hand-set passing runs
        fake = lambda a, s, l1, e, f1, s2: {  # noqa: E731
            "run": f"{a}{s}", "arm": a, "attn": "dot", "seed": s, "case": "pass", "layers": 2, "context": "full",
            "head_start": 1, "head_start_reading": {"reading": "both rise"}, "first_open_at": 100, "stalled": False,
            "score": {"mech": {"reading": "positive retrieval"}, "pooled": {
                "l1_o": l1, "l2_e": e, "swap_layer1_follow": f1, "swap_layer2_same": s2}}}
        runs = [fake("oracle", 0, 0.9, 0.95, 1.0, 1.0), fake("oracle", 1, 0.4, 0.95, 1.0, 1.0),
                fake("oracle", 2, 0.9, 0.85, 1.0, 1.0), fake("main", 0, 0.9, 0.95, 0.5, 1.0)]
        e5 = lo.compare(runs)["dot, two layers, the full context, the head start"]["e5"]
        assert e5 == {"l1_o": 3, "lock_e": 3, "swap1": 3, "swap2": 4, "all": 1}


# ---------------------------------------------------------------- the hintable walker's pilot

def _fake_c1(d, wd, step=10000, arm="main", walker=None):
    """A random C1 main merge saved as retention.py saves its runs (for the given walker)."""
    from looped_lm.extrap import retention as rt
    from looped_lm.extrap.exclusion import load_walker
    model, *_ = load_walker(wd, "cpu")
    torch.manual_seed(1)
    h = rt.Heads("c1", arm, model.config.width, model.embed.weight[ASK])
    rd = os.path.join(d, f"c1_{arm}_{step}_{os.path.basename(walker or wd)}")
    os.makedirs(rd)
    torch.save({"heads": h.state_dict(), "step": step, "config": {"variant": "c1", "arm": arm, "walker": walker or wd}},
               os.path.join(rd, "ckpt_latest.pt"))
    return rd


def _all_visited(dec, bt, stop):
    """visited_of for a tiny random walker, which never crosses the marked edge: every walk counts as visited."""
    return torch.ones_like(stop, dtype=torch.bool)


def test_hint_episodes():
    """The pilot's episodes (hint_data.py): stage C's prompt shape (495 tokens, "?" at 494) with the two-level tree,
    its leaves listed and self-looped, "Q: X try A ?"; the deterministic labels by edge order, the uniform walker's
    coins, the same graph for both walkers; types absent from both graphs and from the tokens, outside the held-out
    names in training and inside them in the held-out sets; the requirement is C1's sample on its own stream; a pure
    function; failure_only; about a third of the failures are matches; refusals."""
    from looped_lm.dataset_generation.vocab import ARROW, DEAD_END, PROPOSE, QUERY
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap.retention_data import FIRST_NODE, lock_sample
    H = hd.held_out_types()
    assert len(H) == 256 and len(set(H.tolist())) == 256 and list(H) == sorted(H) and H.min() >= FIRST_NODE
    assert (H == hd.held_out_types()).all()
    agree, succ, fails, matches = 0, 0, 0, 0
    for i in range(40):
        e = hd.episode("train", 3, i, 160, 8, policy="deterministic")
        u = hd.episode("train", 3, i, 160, 8, policy="uniform")
        tok = e["tok"].tolist()
        assert len(tok) == 495 and tok[494] == ASK and tok[490] == QUERY and tok[492] == PROPOSE
        assert tok[491] == e["x"] and tok[493] == e["nodes"][0] and (e["path"] == e["nodes"][[0, 2]]).all()
        assert all(tok[2 + 3 * k] == ARROW for k in range(160)) and tok[481] == TARGETS
        E = [(tok[1 + 3 * k], tok[3 + 3 * k]) for k in range(160)]
        a, b, a1, a2, b1, b2 = e["nodes"].tolist()
        x = e["x"]
        for s, t in ((x, a), (x, b), (a, a1), (a, a2), (b, b1), (b, b2), (a1, a1), (a2, a2), (b1, b1), (b2, b2)):
            assert (s, t) in E
        for v, kids in ((x, {a, b}), (a, {a1, a2}), (b, {b1, b2})):
            assert {t for s, t in E if s == v} == kids
        assert set(tok[482:490]) >= {a1, a2, b1, b2} and E.count((DEAD_END, DEAD_END)) == 1
        assert E.index((x, a)) < E.index((x, b)) and E.index((a, a1)) < E.index((a, a2))
        assert E.index((b, b1)) < E.index((b, b2))
        ut = u["tok"].tolist()
        assert ut[:493] == tok[:493] and set(u["nodes"].tolist()) == set(e["nodes"].tolist())
        ub = u["nodes"].tolist()[1]
        assert E.index((ub, u["nodes"][4])) < E.index((ub, u["nodes"][5]))       # B1 by the order, both walkers
        agree += int(u["nodes"][0] == a)
        types = e["types"].tolist()
        assert len(set(types)) == 2 and not set(types) & (set(tok) | set(e["req_tok"].tolist()))
        assert not set(types) & set(H.tolist())
        h = hd.episode("eval", 3, i, 160, 8, stream=2, policy="deterministic", held_out=True)
        assert set(h["types"].tolist()) <= set(H.tolist()) and not set(h["types"].tolist()) & set(h["tok"].tolist())
        assert (e["req_tok"] == lock_sample("train", 3, i, 160, 8, stream=hd.REQ_STREAM)["tok"]).all()
        assert e["req_j"] == lock_sample("train", 3, i, 160, 8, stream=hd.REQ_STREAM)["j"]
        again = hd.episode("train", 3, i, 160, 8, policy="deterministic")
        assert all((np.asarray(again[k]) == np.asarray(e[k])).all() for k in e)
        succ += int(e["r"] == e["a"] and e["wa"] == 0)
    assert 5 < agree < 35 and succ > 0
    for i in range(300):
        f = hd.episode("train", 4, i, 160, 8, policy="uniform", failure_only=True)
        assert not (f["r"] == f["a"] and f["wa"] == 0)
        matches += int(f["r"] == f["a"])
        fails += 1
    assert 0.25 < matches / fails < 0.42
    bt = hd.episode_batch("train", 0, 0, 4, 160, 8, policy="uniform", failure_only=True)
    assert bt["tok"].shape == (4, 495) and bt["types"].shape == (4, 2) and bt["nodes"].shape == (4, 6)
    for bad in (dict(policy="greedy"), dict(edges=40)):
        try:
            hd.episode("train", 0, 0, **{"edges": 160, "num_targets": 8, **bad})
            raise AssertionError(bad)
        except ValueError:
            pass


def test_hint_tables():
    """The procedural walkers' tables reproduce the proposal's numbers: the ceilings (50, 50, 50, 75; retries 1/3
    and 2/3), the slots (75 / 75; disfavorite only 62.5 / 75), no feedback 25 / 43.75, the intended hints' ablation
    (62.5 / 50, 75 / 25), the optimal policies (24 / 120 over all classes; 3 / 9 over {empty, A, A1}; 4 / 20 with A2)
    and the ablation ranges (37.5-62.5, 25-75); the record-reachable predictions and the A2 exceptions; collisions,
    hints naming no child, log(P(B)/2); the whole-path rule."""
    import itertools
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_pilot as hp
    E_, A, B, A1, A2, B1, B2 = range(7)
    tu, td = hd.retry_table("uniform"), hd.retry_table("deterministic")
    for t in (tu, td):
        assert np.allclose(t.sum(-1), 1)
    assert np.allclose(tu[E_, E_], 0.25) and np.allclose(tu[A, A1], [0, 1, 0, 0]) and np.allclose(tu[A, A], [0, 0, .5, .5])
    assert np.allclose(tu[B1, E_], [.25, .25, .5, 0]) and np.allclose(tu[A2, B], [0, 1, 0, 0])
    assert np.allclose(td[E_, E_], [1, 0, 0, 0]) and np.allclose(td[E_, A], [0, 0, 1, 0]) and np.allclose(td[A2, E_], [0, 1, 0, 0])
    assert np.allclose(td[B, B], [1, 0, 0, 0]) and np.allclose(td[B1, A1], [0, 1, 0, 0])
    pairs = list(itertools.product(range(7), range(7)))
    for t in (tu, td):
        const = max(0.25 + 0.75 * t[p][1:].mean() for p in pairs)                 # T = {A2, B1, B2}: one observation or none
        assert abs(const - 0.5) < 1e-12 and abs((const - 0.25) / 0.75 - 1 / 3) < 1e-12
        best = max(hd.overall_of(t, p, q) for p in pairs for q in pairs)
        assert abs(best - 0.75) < 1e-12 and abs((best - 0.25) / 0.75 - 2 / 3) < 1e-12
    dis_only = lambda t: max(hd.overall_of(t, (E_, a), (E_, b)) for a in range(7) for b in range(7))  # noqa: E731
    assert abs(dis_only(tu) - 0.625) < 1e-12 and abs(dis_only(td) - 0.75) < 1e-12
    assert abs(hd.overall_of(td, (E_, E_), (E_, E_)) - 0.25) < 1e-12 and abs(hd.overall_of(tu, (E_, E_), (E_, E_)) - 0.4375) < 1e-12
    iu, idt = ((A, A1), (E_, A)), ((E_, A1), (E_, A))
    assert hd.overall_of(tu, *iu) == 0.75 and hd.overall_of(td, *idt) == 0.75
    assert hd.ablation(tu, iu) == (0.625, 0.5) and hd.ablation(td, idt) == (0.75, 0.25)
    counts = {(t, k): len(hd.optimal_policies(tab, s)) for t, tab in (("u", tu), ("d", td)) for k, s in hp.REACH.items()}
    assert counts == {("u", "all"): 24, ("d", "all"): 120, ("u", "empty, A, A1, A2"): 4, ("d", "empty, A, A1, A2"): 20,
                      ("u", "empty, A, A1"): 3, ("d", "empty, A, A1"): 9}
    assert hd.optimal_pairs(tu, True, hp.REACH["empty, A, A1"]) == [(A, A1)]
    for tab, lo, hi in ((tu, 0.375, 0.625), (td, 0.25, 0.75)):
        ab = [x for p in hd.optimal_policies(tab) for x in hd.ablation(tab, p)]
        assert abs(min(ab) - lo) < 1e-12 and abs(max(ab) - hi) < 1e-12
    rr = lambda tab, k: {hd.ablation(tab, p) for p in hd.optimal_policies(tab, hp.REACH[k])}  # noqa: E731
    assert rr(td, "empty, A, A1") == {(0.75, 0.25)} and rr(tu, "empty, A, A1") == {(0.625, 0.5), (0.625, 0.375)}
    assert rr(td, "empty, A, A1, A2") == {(0.75, 0.25), (0.75, 0.5), (0.5, 0.5)}
    assert rr(tu, "empty, A, A1, A2") == rr(tu, "empty, A, A1")
    assert hd.ablation(td, ((A2, E_), (E_, A))) == (0.5, 0.5) and hd.ablation(td, ((A2, A1), (E_, A))) == (0.75, 0.5)
    # log(P(B)/2) on a mismatch, whatever the walker does at B
    mm = hp.target_mask("main", torch.tensor([False]))
    for t in (tu, td):
        tt = torch.tensor(t, dtype=torch.float64)
        for (f, d_), pb in (((E_, A), 1.0), ((E_, E_), 0.5 if t is tu else 0.0)):
            lp = torch.full((1, 2, 7), -1e9, dtype=torch.float64)
            lp[0, 0, f], lp[0, 1, d_] = 0.0, 0.0
            J = float(hp.objective(lp, tt, mm.double()))
            assert (pb == 0 and J < -100) or abs(J - math.log(pb / 2)) < 1e-9
    assert hd.acceptable(tu, (A, A1), True) and not hd.acceptable(tu, (E_, A1), True)
    assert hd.acceptable(tu, (E_, A), False) and hd.acceptable(td, (E_, A1), True) and not hd.acceptable(td, (E_, E_), False)


def test_hint_parts():
    """The pilot's pieces on a tiny walker: the forced record (h1 and h2 don't depend on A1, h3 does; h2 depends on
    A); A's type on entry 1 only, at h1's RMS; the first merge reproduces C1's forward with E(type) as the key, and
    the oracle's o' = o + rms(o) unit(k); withheld means unkeyed; the second merge's null entry has value 0 and the
    attention sums to 1; W_f's scale; the collapse sums to 1 and puts X and outside names in empty; the hint classes;
    T per arm; no gradient reaches the walker or C1; per_tree on hand-set hints; load_c1's refusals; a deterministic
    head set learns the acceptable revision on a fixed batch."""
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import retention as rt
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.frozen import rms
    from looped_lm.extrap.retention_data import FIRST_NODE, collate, lock_sample
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited), \
            um.patch.object(rt, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        model, t, data, n, _ = load_walker(wd, "cpu")
        c1 = hp.load_c1(c1p, model, wd, "cpu")
        iso, Ed, nt = isolation(t), t["edges"], data.num_targets
        E = hp.name_embeddings(model)
        assert E.shape == (2048, 32)
        bt = hd.episode_batch("train", 0, 0, 6, Ed, nt, policy="deterministic", failure_only=True)
        B = 6
        # the forced record
        tr = hp.forced_record(model, bt["tok"], bt["path"], iso, False)
        assert tr["hs"].shape == (B, 3, 32) and tr["dec"].shape == (B, 3) and torch.allclose(tr["p2"].sum(-1), torch.ones(B))
        p_other = bt["path"].clone()
        p_other[:, 1] = bt["nodes"][:, 3]                                       # A2 in place of A1
        t2 = hp.forced_record(model, bt["tok"], p_other, iso, False)
        assert torch.allclose(t2["hs"][:, :2], tr["hs"][:, :2]) and not torch.allclose(t2["hs"][:, 2], tr["hs"][:, 2])
        p_b = bt["path"].clone()
        p_b[:, 0] = bt["nodes"][:, 1]
        t3 = hp.forced_record(model, bt["tok"], p_b, iso, False)
        assert torch.allclose(t3["hs"][:, 0], tr["hs"][:, 0]) and not torch.allclose(t3["hs"][:, 1], tr["hs"][:, 1])
        k = torch.randn(B, 32)
        keyed = hp.key_entry1(tr["hs"], k)
        assert torch.equal(keyed[:, 1:], tr["hs"][:, 1:])
        assert torch.allclose(rms(keyed[:, 0] - tr["hs"][:, 0]), rms(tr["hs"][:, 0]), rtol=1e-4)
        # the first merge: C1's forward with E(type) as the key
        req = hp.requirement(model, c1, bt, n, iso, nt, False)
        assert req["visited"].all()
        kt = E[bt["types"][:, 0] - FIRST_NODE]
        cs = collate([lock_sample("train", 0, i, Ed, nt, stream=hd.REQ_STREAM) for i in range(B)])
        assert torch.equal(cs["tok"], bt["req_tok"])
        cs["exits"][:, 0] = bt["types"][:, 0]
        cs["istar"] = torch.zeros(B, dtype=torch.long)
        ref = rt.forward(model, c1, cs, n, iso, nt, False)
        assert torch.allclose(hp.first_merge(c1, req, kt, "c1"), ref["o2"], atol=1e-5)
        assert torch.allclose(req["o"], ref["o"], atol=1e-6)
        assert not torch.allclose(hp.first_merge(c1, req, None, "c1"), ref["o2"])
        o = req["o"]
        assert torch.allclose(hp.first_merge(c1, req, kt, "oracle"), o + rms(o) * kt / rms(kt))
        assert torch.equal(hp.first_merge(c1, req, None, "oracle"), o)
        fe = hp.frozen_features(model, c1, bt, n, iso, nt, False, E, conds=False)
        fc = hp.frozen_features(model, c1, bt, n, iso, nt, False, E, conds=True)
        ar = torch.arange(B)
        for v in hp.VARIANTS:
            for r in (0, 1):
                sel = bt["r"] == r
                assert torch.allclose(fe["o1"][(v, "r")][sel], fc["o1"][(v, r)][sel])
        for arm in hp.ARMS:
            o1, hs = hp.headset_input(fe, "c1", arm, "r", "a")
            assert torch.equal(o1, fe["o1"][("c1", "r" if arm in ("main", "obs_off") else None)])
            assert torch.equal(hs, fe["rec"]["a" if arm in ("main", "req_off") else None])
        assert torch.allclose(fe["rec"]["a"], hp.key_entry1(tr["hs"], E[bt["types"][ar, bt["a"]] - FIRST_NODE]))
        # the second merge
        torch.manual_seed(0)
        h = hp.HintHeads(32)
        assert {nm.split(".")[0] for nm, _ in h.named_parameters()} == {
            "u_fail", "fb_norm", "fb_q", "fb_k", "fb_v", "null_k", "gate", "w_f", "p_norm", "p_q", "p_k", "empty"}
        o1, hs = hp.headset_input(fe, "oracle", "main", "r", "a")
        o2, att = h.merge(o1, hs, return_attn=True)
        assert att.shape == (B, 2, 5) and torch.allclose(att.sum(-1), torch.ones(B, 2))
        with torch.no_grad():
            for m in h.fb_k:
                m.weight.zero_()
            f, a_ = h.heads(o1, hs)
            rec = torch.cat([h.fb_norm(hs), h.u_fail.expand(B, 1, 32)], 1)
            assert torch.allclose(a_, torch.full_like(a_, 0.2))
            assert torch.allclose(f[:, :32], h.fb_v[0](rec).sum(1) / 5, atol=1e-6)
        torch.manual_seed(0)
        h = hp.HintHeads(32)
        w = hp.wf_scale(h, o1, hs)
        assert abs(w["rms_update_after"] - w["rms_o"]) / w["rms_o"] < 1e-3
        # the collapse and the classes
        lg = h.logits(o2, E)
        assert lg.shape == (B, 2, 2049)
        lp = hp.collapse(lg, bt["nodes"])
        assert torch.allclose(lp.exp().sum(-1), torch.ones(B, 2), atol=1e-5)
        z = torch.zeros(B, 2, 2049)
        z[:, 0, bt["x"] - FIRST_NODE] = 50.0
        z[ar, 1, bt["nodes"][:, 2] - FIRST_NODE] = 50.0                          # A1 in the disfavorite slot
        cz = hp.collapse(z, bt["nodes"])
        assert (cz[:, 0, 0] > -1e-6).all() and (cz[:, 1, 3] > -1e-6).all()
        cls, et = hp.hint_classes(z, bt["nodes"])
        assert (cls[:, 0] == 0).all() and (cls[:, 1] == 3).all() and not et.any()
        z2 = torch.zeros(B, 2, 2049)
        z2[:, :, -1] = 9.0
        z2[ar, 1, bt["nodes"][:, 0] - FIRST_NODE] = 20.0
        cls, et = hp.hint_classes(z2, bt["nodes"])
        assert (cls[:, 0] == 0).all() and et[:, 0].all() and (cls[:, 1] == 1).all() and not et[:, 1].any()
        mt = torch.tensor([True, False])
        assert hp.target_mask("main", mt).tolist() == [[0, 1, 0, 0], [0, 0, 1, 1]]
        assert all(hp.target_mask(a, mt).tolist() == [[0, 1, 1, 1]] * 2 for a in hp.ARMS[1:])
        # per_tree: the intended hints of the deterministic walker give 0.75, retries 2/3
        td = torch.tensor(hd.retry_table("deterministic"))
        leaf = torch.stack([td[0, 3] if r == a else td[0, 1] for r, a in hp.CONDS])[None]
        pt = hp.per_tree(leaf)
        assert abs(float(pt["overall"][0]) - 0.75) < 1e-9 and abs(float(pt["retries"][0]) - 2 / 3) < 1e-9
        assert float(pt["match"][0]) == 1.0 and float(pt["mismatch"][0]) == 0.5
        none = torch.stack([td[0, 0]] * 4)[None]
        assert abs(float(hp.per_tree(none)["overall"][0]) - 0.25) < 1e-9
        # no gradient reaches the walker or C1; a deterministic head set learns a fixed batch
        bt = hd.episode_batch("train", 0, 0, 32, Ed, nt, policy="deterministic", failure_only=True)
        fe = hp.frozen_features(model, c1, bt, n, iso, nt, False, E, conds=False)
        table = torch.tensor(hd.retry_table("deterministic"), dtype=torch.float32)
        torch.manual_seed(0)
        h = hp.HintHeads(32)
        o1, hs = hp.headset_input(fe, "oracle", "main", "r", "a")
        hp.wf_scale(h, o1, hs)
        opt = torch.optim.AdamW(h.parameters(), lr=3e-3)
        match = bt["r"] == bt["a"]
        for i in range(200):
            J = hp.objective(hp.collapse(h.logits(h.merge(o1, hs), E), bt["nodes"]), table, hp.target_mask("main", match))
            opt.zero_grad()
            (-J.mean()).backward()
            opt.step()
        assert all(p.grad is None for p in list(model.parameters()) + list(c1.parameters()))
        cls, _ = hp.hint_classes(h.logits(h.merge(o1, hs), E), bt["nodes"])
        tn = hd.retry_table("deterministic")
        ok = [hd.acceptable(tn, tuple(c.tolist()), bool(m)) for c, m in zip(cls, match)]
        assert sum(ok) >= 29, sum(ok)
        # load_c1's refusals
        for kw in (dict(arm="oracle"), dict(step=9000), dict(walker=os.path.join(d, "other"))):
            p = _fake_c1(d, wd, **kw)
            try:
                hp.load_c1(p, model, wd, "cpu")
                raise AssertionError(kw)
            except ValueError:
                pass


def test_hint_pilot_runs():
    """Tiny pilot runs (both walkers, every walk counted as visited): the step-0 check with the identity check, the
    checks, the 8 head sets scored (trained and held-out types), W_f's scale per head set in config.json; an
    interrupted run resumed matches an uninterrupted one; refusals; the report; compare on hand-set results (the
    criterion, the controls near 0.50 and above it, C1 against the oracle, held-out types, the identity check, the
    ablation of a record-reachable policy)."""
    import contextlib
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_pilot as hp
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        kw = dict(walker=wd, c1=c1p, out_dir=d, steps=4, batch_size=8, check_interval=2, check_trees=8, score_trees=8,
                  log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2, walker_step=5)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = {p: hp.train(hp.HintConfig(run_name=p, policy=p, **kw)) for p in ("uniform", "deterministic")}
            first = hp.train(hp.HintConfig(run_name="cut", policy="uniform", **kw), stop_after=2)
            again = hp.train(hp.HintConfig(run_name="cut", policy="uniform", **kw))
        assert first == {"interrupted_at": 2}
        r = res["uniform"]
        assert set(r["score"]) == set(r["held_out"]) == {f"{v}_{a}" for v in hp.VARIANTS for a in hp.ARMS}
        assert all(s["case"] in ("pass", "fail") and s["n"] == 8 and "probes" in s for s in r["score"].values())
        assert {"h1_decodes_A", "h3_decodes_A1", "h2_on_A1", "visit_rate", "c1_readout"} <= set(r["identity"])
        assert [c["step"] for c in r["checks"]] == [0, 2, 4]
        with open(os.path.join(d, "uniform", "metrics.jsonl")) as f:
            rows = [json.loads(line) for line in f]
        assert "identity" in [x for x in rows if "check" in x][0]
        with open(os.path.join(d, "uniform", "config.json")) as f:
            assert len(json.load(f)["wf_scale"]) == 8
        a = torch.load(os.path.join(d, "cut", "ckpt_latest.pt"), weights_only=False)["heads"]
        b = torch.load(os.path.join(d, "uniform", "ckpt_latest.pt"), weights_only=False)["heads"]
        assert all(torch.allclose(a[k][p], b[k][p]) for k in a for p in a[k])
        assert again["score"]["c1_main"]["overall"] == r["score"]["c1_main"]["overall"]
        for bad in (dict(policy="greedy"), dict(c1=""), dict(steps=5), dict(score_seed=hp.EVAL_SEED)):
            try:
                hp.HintConfig(**{**kw, "run_name": "x", **bad}).validate()
                raise AssertionError(bad)
            except ValueError:
                pass
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hp.main(["--report", os.path.join(d, "uniform"), os.path.join(d, "deterministic")])
        for want in ("**uniform walker**", "**deterministic walker**", "| oracle_main |", "the identity check",
                     "controls' overall (prediction: within 0.02 of 0.50)", "C1's merge minus the oracle"):
            assert want in out.getvalue(), want
    # compare on hand-set results
    def fake(seed, main_c1, main_or, ctrl, ho, ident, pol=((0, 3), (0, 1)), fo=0.75, do=0.25):
        p = {"optimal": {"all": True, "empty, A, A1, A2": True, "empty, A, A1": True}}
        sc = {}
        for v in hp.VARIANTS:
            for arm in hp.ARMS:
                ov = (main_c1 if v == "c1" else main_or) if arm == "main" else ctrl
                sc[f"{v}_{arm}"] = {"overall": {"mean": ov}, "case": "pass" if ov >= 0.7 else "fail", "policy": p,
                                    "fav_off": {"mean": fo}, "dis_off": {"mean": do}}
        return {"run": f"r{seed}", "policy": "deterministic", "seed": seed, "score": sc,
                "held_out": {k: {"overall": {"mean": s["overall"]["mean"] + ho}} for k, s in sc.items()},
                "identity": {"h1_decodes_A": ident, "h3_decodes_A1": ident}}
    c = hp.compare([fake(0, 0.74, 0.75, 0.5, 0.0, 0.99), fake(1, 0.6, 0.75, 0.51, -0.01, 0.99),
                    fake(2, 0.74, 0.75, 0.49, 0.0, 0.99)])["deterministic"]
    assert c["c1_main_passes"] == 2 and c["c1_criterion"] == "holds" and c["oracle_main_passes"] == 3
    assert c["controls_near_half"] and not c["controls_above_half"] and not c["c1_near_oracle"]
    assert c["held_out_near"] and c["identity_passes"] and all(x["met"] for x in c["ablation_record_reachable"])
    c = hp.compare([fake(s, 0.75, 0.75, 0.6, 0.05, 0.9, fo=0.5) for s in range(3)])["deterministic"]
    assert not c["controls_near_half"] and len(c["controls_above_half"]) == 6 and c["c1_near_oracle"]
    assert not c["held_out_near"] and not c["identity_passes"] and not any(x["met"] for x in c["ablation_record_reachable"])


# ---------------------------------------------------------------- the unused favorite (hint_favorite.py)

def _fav_problem(W=16, B=24, seed=0):
    """Synthetic inputs for one head set: o', the record, E, the tree's nodes, the match, the uniform table."""
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap.retention_data import FIRST_NODE
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(2048, W, generator=g)
    nodes = torch.stack([FIRST_NODE + torch.randperm(2048, generator=g)[:6] for _ in range(B)])
    return {"o1": torch.randn(B, W, generator=g), "hs": torch.randn(B, 3, W, generator=g), "E": E, "nodes": nodes,
            "match": torch.arange(B) % 3 == 0, "table": torch.tensor(hd.retry_table("uniform"), dtype=torch.float32)}


def _fav_step(h, opt, pr, clip):
    from looped_lm.extrap import hint_pilot as hp
    lp = hp.collapse(h.logits(h.merge(pr["o1"], pr["hs"]), pr["E"]), pr["nodes"])
    loss = -hp.objective(lp, pr["table"], hp.target_mask("main", pr["match"])).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(h.parameters(), clip))
    opt.step()
    return norm


def test_hint_favorite_parts():
    """hint_favorite's pieces: the split heads compute the pilot's function; the split leaves the continue arm's
    updates unchanged (equal to the unsplit parameter's, gradient clipping triggered), each row keeping its moments
    and step; the reset: the favorite's tensors as a fresh HintHeads after manual_seed(seed), their state dropped,
    the rest as saved, the warmup reaching only them (own groups, lr / warmup at the restart, the others at lr), near
    uniform (p x 2049 about 1); check 1's slopes on hand-set distributions (b = 0.2: -0.11 everywhere, +1/3 on matches
    only; the doc's table), the logit gradient against autograd, R < 1e-6 left out and counted; the readings."""
    import copy
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_favorite as hf
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap.retention_data import FIRST_NODE
    W = 16
    pr = _fav_problem(W)
    pcfg = {"weight_decay": 0.1, "lr": 1e-2, "beta1": 0.9, "beta2": 0.95, "warmup_steps": 5}
    # the split heads compute the same function
    torch.manual_seed(3)
    h0 = hp.HintHeads(W)
    hs_ = hf.SplitHintHeads(W)
    hs_.load_state_dict(hf.split_state(h0.state_dict()))
    o2 = h0.merge(pr["o1"], pr["hs"])
    assert torch.allclose(h0.logits(o2, pr["E"]), hs_.logits(o2, pr["E"]))
    # a "saved" pilot head set: 3 steps of AdamW with the pilot's groups
    opt0 = torch.optim.AdamW(hp.param_groups(h0, 0.1), lr=1e-2, betas=(0.9, 0.95))
    for _ in range(3):
        _fav_step(h0, opt0, pr, 1.0)
    sd, osd = {k: v.clone() for k, v in h0.state_dict().items()}, copy.deepcopy(opt0.state_dict())
    # the continue arm: the split's updates equal the unsplit parameter's, clipping triggered
    hc, oc = hf.convert(sd, osd, W, 7, pcfg, False, "cpu")
    assert not any(g["warmup"] for g in oc.param_groups) and len(oc.param_groups) == 2
    st = {nm: oc.state[p] for nm, p in hc.named_parameters()}
    e_state = opt0.state[h0.empty]
    for j, nm in enumerate(("empty_fav", "empty_dis")):
        assert torch.equal(st[nm]["exp_avg"], e_state["exp_avg"][j:j + 1])
        assert torch.equal(st[nm]["exp_avg_sq"], e_state["exp_avg_sq"][j:j + 1]) and float(st[nm]["step"]) == 3
    assert torch.equal(st["p_q.0.weight"]["exp_avg"], opt0.state[h0.p_q[0].weight]["exp_avg"])
    for i in range(4):
        hf.set_lr(oc, 10 + i, 10, pcfg)               # past the pilot's warmup: lr as opt0's
        n0, n1 = _fav_step(h0, opt0, pr, 1e-4), _fav_step(hc, oc, pr, 1e-4)
        assert n0 > 1e-4 and abs(n0 - n1) < 1e-5 * n0
    a, b = hf.split_state(h0.state_dict()), hc.state_dict()
    assert set(a) == set(b) and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a), \
        max(float((a[k] - b[k]).abs().max()) for k in a)
    # the reset arm
    hr, orr = hf.convert(sd, osd, W, 7, pcfg, True, "cpu")
    hc2, oc2 = hf.convert(sd, osd, W, 7, pcfg, False, "cpu")             # two arms from one saved state share nothing
    ptrs = lambda o: {t.data_ptr() for s in o.state.values() for t in s.values() if torch.is_tensor(t)}  # noqa: E731
    assert not ptrs(orr) & ptrs(oc2) and not ptrs(oc2) & {t.data_ptr() for s in osd["state"].values() for t in s.values()}
    torch.manual_seed(7)
    fresh = hf.split_state(hp.HintHeads(W).state_dict())
    ssd = hf.split_state(sd)
    for k, v in hr.state_dict().items():
        assert torch.equal(v, fresh[k] if k in hf.RESET_PARAMS else ssd[k]), k
    assert not torch.equal(fresh["p_q.0.weight"], ssd["p_q.0.weight"])
    names = {id(p): nm for nm, p in hr.named_parameters()}
    warm = {names[id(p)] for g in orr.param_groups if g["warmup"] for p in g["params"]}
    assert warm == set(hf.RESET_PARAMS)
    decay = {names[id(p)]: g["weight_decay"] for g in orr.param_groups for p in g["params"]}
    assert decay["p_q.0.weight"] == decay["p_k.0.weight"] == 0.1 and decay["p_norm.0.weight"] == decay["empty_fav"] == 0
    assert decay["p_q.1.weight"] == 0.1 and decay["empty_dis"] == 0
    for nm, p in hr.named_parameters():
        assert (p in orr.state) == (nm not in hf.RESET_PARAMS), nm
    hf.set_lr(orr, 10, 10, pcfg)
    assert all(abs(g["lr"] - (1e-2 / 5 if g["warmup"] else 1e-2)) < 1e-12 for g in orr.param_groups)
    hf.set_lr(orr, 10 + 4, 10, pcfg)
    assert all(abs(g["lr"] - 1e-2) < 1e-12 for g in orr.param_groups)
    hf.set_lr(orr, 10 + 1, 10, pcfg)
    _fav_step(hr, orr, pr, 1.0)
    assert all(p in orr.state for p in hr.parameters())
    # the reset favorite is near uniform (a walker-like scale: W 256, E and o'' of RMS about 1 or more)
    pr2 = _fav_problem(256, 64, seed=1)
    h2 = hf.SplitHintHeads(256)
    h2.load_state_dict({**h2.state_dict(), **hf.fresh_favorite(256, 0)})
    with torch.no_grad():
        p = h2.logits(5 * pr2["o1"], pr2["E"])[:, 0].softmax(-1) * 2049
    assert 0.9 < float(p.mean()) < 1.1 and 0.5 < float(p.min()) and float(p.max()) < 2, (p.mean(), p.min(), p.max())
    # check 1's slopes on hand-set distributions: the favorite at empty; the disfavorite on A1 on matches, b on A and
    # the rest on A1 on mismatches
    t = torch.tensor(hd.retry_table("uniform"))

    def hand(b, eps=1e-12):
        P = torch.full((1, 4, 2, 7), eps, dtype=torch.float64)
        P[..., 0, hd.EMPTY] = 1
        for c, m in enumerate(hf.MATCH):
            if m:
                P[0, c, 1, hd.A1] = 1
            else:
                P[0, c, 1, hd.A], P[0, c, 1, hd.A1] = b, 1 - b + eps
        return (P / P.sum(-1, keepdim=True)).log()
    vis = torch.ones(1, dtype=torch.bool)
    s = hf.summarize(hf.quantities(hand(0.2), t), vis)
    assert abs(s["match"]["slope"] - 1) < 1e-6 and abs(s["mismatch"]["slope"] + 2 / 3) < 1e-6
    assert abs(s["everywhere"] + 1 / 9) < 1e-6 and abs(s["matches_only"] - 1 / 3) < 1e-6
    assert abs(s["mismatch"]["dis_A"] - 0.2) < 1e-9 and abs(s["match"]["dis_A1"] - 1) < 1e-9
    for b, want in ((1, 1 / 3), (0.8, 0.26), (0.5, 0.11), (1 / 3, 0)):
        assert abs(hf.summarize(hf.quantities(hand(b), t), vis)["everywhere"] - want) < 0.005, b
    # the logit gradient against autograd, per condition
    lg = (torch.randn(3, 2, 2049, dtype=torch.float64) * 2).requires_grad_(True)
    nodes = pr["nodes"][:3]
    lp = hp.collapse(lg, nodes)
    q = hf.quantities(lp.detach()[:, None].expand(3, 4, 2, 7), t)
    for c, m in enumerate(hf.MATCH):
        J = hp.objective(lp, t, hp.target_mask("main", torch.full((3,), m))).sum()
        gr, = torch.autograd.grad(J, lg, retain_graph=True)
        ia = (nodes[:, 0] - FIRST_NODE)
        assert torch.allclose(gr[torch.arange(3), 0, ia], q["grad"][:, c], atol=1e-9)
        Rf = q["R_f"][:, c]
        pf = lp.detach()[:, 0].exp()
        assert torch.allclose(q["R"][:, c], (pf * Rf).sum(-1)) and torch.allclose(q["R"][:, c], J.new_tensor(0) + torch.exp(
            hp.objective(lp.detach(), t, hp.target_mask("main", torch.full((3,), m)))))
    # R < 1e-6: a match whose disfavorite avoids A (nothing reaches A2) is left out and counted
    P = hand(0.5).exp()
    P[0, 0, 1] = 1e-12
    P[0, 0, 1, hd.A] = 1
    s = hf.summarize(hf.quantities(P.log(), t), vis)
    assert s["match"]["n_R_small"] == 1 and s["mismatch"]["n_R_small"] == 0 and abs(s["match"]["slope"] - 1) < 1e-6
    # p_A x 2049: arithmetic and geometric means, the ratio
    P = hand(0.5).exp().repeat(2, 1, 1, 1)
    P[0, :, 0, hd.A], P[1, :, 0, hd.A] = 4 / 2049, 1 / 2049
    s = hf.summarize(hf.quantities(P.log(), t), torch.ones(2, dtype=torch.bool))
    assert abs(s["match"]["pA_x2049"] - 2.5) < 1e-6 and abs(s["match"]["pA_x2049_geo"] - 2) < 1e-6
    assert abs(s["pA_ratio"] - 1) < 1e-9
    # the readings
    assert hf.reading(False, True, 0) == "the saved favorite was stuck, in its weights"
    assert hf.reading(True, True, 2).startswith("stuck, then freed") and hf.reading(True, True, 1) == "too little training"
    assert hf.reading(False, False, 3).startswith("blocked") and hf.reading(True, False, 0).startswith("none of the three")


def test_hint_favorite_runs():
    """Tiny runs (every walk counted as visited): check 1 on a pilot run (favorite_check.json; the scores recomputed
    equal result.json's, the pooled probe the pilot's; the optimizer's step); check 2: the checks at the restart,
    after first_check and every check_interval, the restart's check 1 equal to check 1, the continue arm equal to the
    pilot trained straight to the same step, an interrupted run resumed equal to an uninterrupted one, the criterion's
    conditions, refusals, the report."""
    import contextlib
    import io
    import shutil
    import unittest.mock as um
    from looped_lm.extrap import hint_favorite as hf
    from looped_lm.extrap import hint_pilot as hp
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        kw = dict(walker=wd, c1=c1p, out_dir=d, batch_size=8, check_interval=2, check_trees=8, score_trees=8,
                  log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2, walker_step=5,
                  policy="uniform")
        fk = dict(out_dir=d, steps=4, first_check=1, check_interval=2, log_interval=1, ckpt_interval=2, num_workers=0,
                  device="cpu", eval_bs=8)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hp.train(hp.HintConfig(run_name="src", steps=4, **kw))
            hp.train(hp.HintConfig(run_name="long", steps=8, **kw))
            src = os.path.join(d, "src")
            c = hf.check1(src, "cpu", 8)
            r = hf.train(hf.FavConfig(source=src, run_name="fav", **fk))
            first = hf.train(hf.FavConfig(source=src, run_name="cut", **fk), stop_after=6)
            again = hf.train(hf.FavConfig(source=src, run_name="cut", **fk))
        assert os.path.exists(os.path.join(src, "favorite_check.json")) and c["optimizer_step"]["c1"] == [4.0]
        for v in ("c1", "oracle"):
            q, rj = c["heads"][v], c["result_json"][v]
            assert abs(q["overall"] - rj["overall"]) < 1e-9 and abs(q["match_retry"] - rj["match_retry"]) < 1e-9
            assert q["probe_A"]["pooled"] == rj["probe_A"]
            assert q["match"]["n"] == 16 and q["mismatch"]["n"] == 16
        assert first == {"interrupted_at": 6}
        assert [x["step"] for x in r["checks"]] == [4, 5, 6, 8]
        for v in ("c1", "oracle"):
            a, b = r["check1_restart"][f"{v}_continue"], c["heads"][v]
            assert abs(a["everywhere"] - b["everywhere"]) < 1e-6 and abs(a["match"]["pA_x2049"] - b["match"]["pA_x2049"]) < 1e-6
        assert set(r["score"]) == {"c1_continue", "c1_reset", "oracle_continue", "oracle_reset"}
        assert all(set(s["conditions"]) == {"match", "mismatch", "fav_drop"} for s in r["score"].values())
        pm = r["pilot"]["c1"]["mismatch_retry"]
        assert abs(r["score"]["c1_continue"]["mismatch_threshold"] - (pm - 0.03)) < 1e-12
        ck = torch.load(os.path.join(d, "fav", "ckpt_latest.pt"), weights_only=False)
        lg = torch.load(os.path.join(d, "long", "ckpt_latest.pt"), weights_only=False)
        assert ck["step"] == lg["step"] == 8
        for v in ("c1", "oracle"):
            a, b = ck["heads"][f"{v}_continue"], hf.split_state(lg["heads"][f"{v}_main"])
            assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a), v
            rs = ck["heads"][f"{v}_reset"]
            assert not torch.allclose(rs["p_q.0.weight"], a["p_q.0.weight"])
        cu = torch.load(os.path.join(d, "cut", "ckpt_latest.pt"), weights_only=False)
        assert all(torch.allclose(cu["heads"][k][p], ck["heads"][k][p]) for k in ck["heads"] for p in ck["heads"][k])
        assert again["score"]["c1_reset"]["overall"] == r["score"]["c1_reset"]["overall"]
        # refusals
        for bad in (dict(first_check=2), dict(steps=5), dict(source=""), dict(run_name="src")):
            try:
                hf.FavConfig(**{**fk, "source": src, "run_name": "x", **bad}).validate()
                raise AssertionError(bad)
            except ValueError:
                pass
        shutil.copytree(src, os.path.join(d, "bad"))
        with open(os.path.join(d, "bad", "result.json")) as f:
            rr = json.load(f)
        rr["end_step"] = 5
        with open(os.path.join(d, "bad", "result.json"), "w") as f:
            json.dump(rr, f)
        os.remove(os.path.join(d, "bad", "favorite_check.json"))
        try:
            hf.check1(os.path.join(d, "bad"), "cpu", 8)
            raise AssertionError("step")
        except ValueError:
            pass
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmp = hf.report([src, os.path.join(d, "fav")])
        for want in ("src (check 1)", "fav (check 2)", "**the reading:**", "| c1_reset |", "**Predictions:**",
                     "check2_oracle_neither_passes"):
            assert want in out.getvalue(), want
        assert set(cmp["predictions"]) >= {"check1_c1_everywhere_positive", "sanity_c1_match_slope_ge_0.9"}
        # the attention check: the pooled attention equals result.json's (the pilot's and the run's); the two kinds
        # average back to it; the head on h1 and the prediction as defined
        fav = os.path.join(d, "fav")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            at = hf.attention(fav, "cpu", 8)
            assert hf.attention(fav, "cpu", 8) == at
            hf.report([fav])
        assert set(at["headsets"]) == {"pilot_c1", "pilot_oracle", "c1_continue", "c1_reset", "oracle_continue",
                                       "oracle_reset"} and at["pilot_step"] == 4 and at["step"] == 8
        for k, x in at["headsets"].items():
            rj = at["result_json"][k]
            for i in range(2):
                hh = x["heads"][i]
                assert max(abs(hh["all"][j] - rj[i][j]) for j in range(5)) < 1e-5, k
                assert max(abs((hh["match"][j] + hh["mismatch"][j]) / 2 - hh["all"][j]) for j in range(5)) < 1e-6
                assert abs(sum(hh["match"]) - 1) < 1e-5
            h = x["h1_head"]
            assert x["heads"][h]["all"][1] >= x["heads"][1 - h]["all"][1]
            assert x["prediction"] == (x["heads"][h]["match"][1] < 0.1 and x["heads"][h]["mismatch"][1] > 0.8)
        assert "fav (attention to h1)" in out.getvalue() and "| pilot_c1 |" in out.getvalue()
        os.remove(os.path.join(fav, "attention_split.json"))
        os.rename(os.path.join(fav, "ckpt_latest.pt"), os.path.join(fav, "x.pt"))
        try:
            hf.attention(fav, "cpu", 8)
            raise AssertionError("no checkpoint")
        except FileNotFoundError:
            pass
    # compare on hand-set results
    def fake(seed, meets, pa, ov=0.72):
        return {"seed": seed, "score": {hf.hs_name(v, a): {"meets": meets[(v, a)], "overall": {"mean": ov}}
                                        for v, a in hf.HEADSETS},
                "check1_restart": {"c1_continue": {"match": {"pA_x2049": pa}}}}
    both = {k: k[0] == "c1" for k in hf.HEADSETS}
    c = hf.compare([fake(s, both, 0.05 if s else 0.5) for s in range(3)], [])
    assert c["reading"].startswith("stuck, then freed") and c["predictions"]["check2_oracle_neither_passes"]
    assert not c["predictions"]["check2_c1_continue_fails_reset_passes"] and c["predictions"]["check2_c1_reset_overall_ge_0.70"]
    c = hf.compare([fake(s, both, 0.05 if s == 0 else 0.5) for s in range(3)], [])
    assert c["reading"] == "too little training"
    only_reset = {k: k == ("c1", "reset") for k in hf.HEADSETS}
    c = hf.compare([fake(s, only_reset if s else both, 0.01, 0.6) for s in range(3)], [])
    assert c["passes"]["c1_continue"]["seeds_meeting"] == 1 and c["reading"] == "the saved favorite was stuck, in its weights"
    assert c["predictions"]["check2_c1_continue_fails_reset_passes"] and not c["predictions"]["check2_c1_reset_overall_ge_0.70"]


# ---------------------------------------------------------------- the shared merge (hint_merge.py; hint_pairs' signal)

def _merge_feats(pr, N=None):
    """Fake (bt, fe) features for hint_merge's stages: o' per requirement, the record per observed type."""
    from looped_lm.extrap import hint_merge as hm  # noqa: F401
    g = torch.Generator().manual_seed(11)
    B, W = pr["o1"].shape
    fe = {"o1": {("c1", r): torch.randn(B, W, generator=g) for r in (0, 1)},
          "rec": {a: torch.randn(B, 3, W, generator=g) for a in (0, 1)}, "visited": torch.ones(B, dtype=torch.bool)}
    bt = {"nodes": pr["nodes"], "x": pr["nodes"][:, 0] * 0 + 20}
    return [(bt, fe)]


def test_hint_merge_parts():
    """hint_merge's pieces: the clone computes the saved head's function (o'' per slot, both copies equal), the copies'
    gradients sum to the shared merge's, each copy holds its own clone of the saved AdamW state (step included; nothing
    shared), weight decay by the stripped name; independent merges from a step-0 head equal the shared head; the balanced
    loss (half per kind on a batch with a third matches, mean weight 1; the original as the pilot's); the stages (S4 =
    o' + S3 = the merge's o'', [f1; f2]; the probe per kind equal to hint_favorite's split; an A planted in one kind
    read there only); section 1's predictions on hand reports; step 4's signal on hand tables: a rescue at the
    avoid-only state 1 - p_A, a stable failure 0, the uniform walker's matched p_A (R_A / R - 1), a mismatched flip,
    a step-0 table by hand, the logit gradient against autograd over 2,049 entries, R = 0 counted, the classes."""
    import copy
    import numpy as np
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_favorite as hf
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_pairs as hpa
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap.retention_data import FIRST_NODE
    W, B = 16, 24
    pr = _fav_problem(W, B)
    pcfg = {"weight_decay": 0.1, "lr": 1e-2, "beta1": 0.9, "beta2": 0.95, "warmup_steps": 5}
    torch.manual_seed(3)
    h0 = hp.HintHeads(W)
    opt0 = torch.optim.AdamW(hp.param_groups(h0, 0.1), lr=1e-2, betas=(0.9, 0.95))
    for _ in range(3):
        _fav_step(h0, opt0, pr, 1.0)
    sd, osd = {k: v.clone() for k, v in h0.state_dict().items()}, copy.deepcopy(opt0.state_dict())
    # the clone computes the saved head's function
    ht, ot = hm.clone_from(sd, osd, W, pcfg, "cpu")
    o2, o2t = h0.merge(pr["o1"], pr["hs"]), ht.merge(pr["o1"], pr["hs"])
    assert o2t.shape == (B, 2, W) and torch.allclose(o2t[:, 0], o2) and torch.allclose(o2t[:, 1], o2)
    assert torch.allclose(ht.logits(o2t, pr["E"]), h0.logits(o2, pr["E"]))
    assert set(hm.copies(ht)) == {"favorite", "disfavorite"} and set(hm.copies(h0)) == {"shared"}
    # the copies' gradients sum to the shared merge's; the projections' equal
    h1 = hp.HintHeads(W)
    h1.load_state_dict(sd)

    def loss_of(h):
        return hm.headset_loss(h, pr["o1"], pr["hs"], pr["E"], pr["nodes"], pr["table"], pr["match"],
                               torch.ones(B), False)
    loss_of(h1).backward()
    loss_of(ht).backward()
    g1 = {nm: p.grad for nm, p in h1.named_parameters()}
    gt = {nm: p.grad for nm, p in ht.named_parameters()}
    for nm, g in gt.items():
        if nm.startswith("merges.0."):
            b = hm.base_name(nm)
            assert torch.allclose(g + gt["merges.1." + b], g1[b], atol=1e-6), nm
        elif not nm.startswith("merges."):
            want = g1["empty"][0:1] if nm == "empty_fav" else g1["empty"][1:2] if nm == "empty_dis" else g1[nm]
            assert torch.allclose(g, want, atol=1e-7), nm
    assert any(not torch.allclose(gt[nm], gt["merges.1." + hm.base_name(nm)]) for nm in gt if nm.startswith("merges.0."))
    # each copy's optimizer state: the saved one, cloned (step included); nothing shared
    saved = hf.state_by_name(osd, W, pcfg)
    names = {id(p): nm for nm, p in ht.named_parameters()}
    assert len(ot.state) == len(names)
    for p, st in ot.state.items():
        sv = saved[hm.base_name(names[id(p)])]
        assert all(torch.equal(st[k], sv[k]) for k in ("exp_avg", "exp_avg_sq", "step")), names[id(p)]
    ptr = lambda st: {t.data_ptr() for t in st.values() if torch.is_tensor(t)}  # noqa: E731
    by = {names[id(p)]: ptr(st) for p, st in ot.state.items()}
    assert all(not by[f"merges.0.{hm.base_name(n)}"] & by[n] for n in by if n.startswith("merges.1."))
    assert not set().union(*by.values()) & {t.data_ptr() for s in osd["state"].values() for t in s.values()}
    decay = {names[id(p)]: g["weight_decay"] for g in ot.param_groups for p in g["params"]}
    for n in ("merges.0.u_fail", "merges.1.null_k", "merges.0.fb_norm.weight", "merges.1.gate.bias", "empty_fav",
              "p_norm.0.weight"):
        assert decay[n] == 0.0, n
    for n in ("merges.0.fb_q.0.weight", "merges.1.w_f.weight", "merges.0.gate.weight", "p_q.0.weight", "p_k.1.weight"):
        assert decay[n] == 0.1, n
    pilot = {id(p): g["weight_decay"] for g in hp.param_groups(h0, 0.1) for p in g["params"]}
    assert {nm: d for nm, d in decay.items() if not nm.startswith(("merges.1.", "empty_"))} == {
        ("merges.0." + nm if nm.split(".")[0] in hm.MERGE_PARAMS else nm): pilot[id(p)]
        for nm, p in h0.named_parameters() if nm != "empty"}
    # independent merges from a step-0 head equal the shared head
    torch.manual_seed(5)
    hz = hp.HintHeads(W)
    tw = hm.TwinHintHeads(W)
    tw.load_state_dict(hm.twin_state(hz.state_dict()))
    assert torch.allclose(tw.logits(tw.merge(pr["o1"], pr["hs"]), pr["E"]),
                          hz.logits(hz.merge(pr["o1"], pr["hs"]), pr["E"]))
    # the balanced loss: half per kind on a batch with a third matches (B 24: 8 matches), mean weight 1
    lab = torch.ones(B)
    J = hp.objective(hp.collapse(h1.logits(h1.merge(pr["o1"], pr["hs"]), pr["E"]), pr["nodes"]), pr["table"],
                     hp.target_mask("main", pr["match"]))
    m = pr["match"]
    with torch.no_grad():
        Lb = hm.headset_loss(h1, pr["o1"], pr["hs"], pr["E"], pr["nodes"], pr["table"], m, lab, True)
        Lo = hm.headset_loss(h1, pr["o1"], pr["hs"], pr["E"], pr["nodes"], pr["table"], m, lab, False)
    assert int(m.sum()) * 3 == B and abs(float(hm.loss_weights(m, True).mean()) - 1) < 1e-7
    assert abs(float(Lb) - float((0.5 * (-J[m]).mean() + 0.5 * (-J[~m]).mean()).detach())) < 1e-5
    assert abs(float(Lo) - float((-(J * lab).sum() / lab.sum()).detach())) < 1e-6 and hm.loss_weights(m, False) is None
    # the stages
    feats = _merge_feats(pr)
    T = hm.stage_tensors(h0, feats, "c1")
    fe = feats[0][1]
    for c, (r, a) in enumerate(hp.CONDS):
        o1, hs = fe["o1"][("c1", r)], fe["rec"][a]
        assert torch.allclose(T["S4"][:, c], h0.merge(o1, hs), atol=1e-6) and torch.allclose(T["o1"][:, c], o1)
        assert torch.allclose(T["h2"][:, c], hs[:, 1])
    assert torch.allclose(T["S4"], T["o1"] + T["S3"], atol=1e-6) and torch.allclose(T["f"], torch.cat([T["f1"], T["f2"]], -1))
    assert torch.allclose(T["S4n"].pow(2).mean(-1), torch.ones(B, 4), atol=1e-5)
    E = pr["E"]
    pk = hm.probe_kinds(T["S4"], T["nodes"], T["x"], E, 0)
    ps = hf.probe_split(T["S4"], T["nodes"], T["x"], E)
    assert pk["match"] == ps["match"] and pk["mismatch"] == ps["mismatch"]
    # an A planted in matched conditions only (big set, plain features)
    pr2 = _fav_problem(W, 400, seed=4)
    g = torch.Generator().manual_seed(2)
    X = torch.randn(400, 4, W, generator=g)
    mm = hm.MATCH
    X[:, mm] = E[pr2["nodes"][:, 0] - FIRST_NODE][:, None] + 0.05 * X[:, mm]
    pk = hm.probe_kinds(X, pr2["nodes"], pr2["nodes"][:, 0] * 0 + FIRST_NODE, E, 0)
    assert pk["match"] >= 0.95 and pk["mismatch"] <= 0.3, pk
    r = hm.rms_kinds(torch.cat([torch.ones(2, 2, 3), 2 * torch.ones(2, 2, 3)], 1))
    assert abs(r["match"] - 1.5) < 1e-9 and abs(r["mismatch"] - 1.5) < 1e-9          # conditions 0, 3 match
    # section 1's predictions on hand reports
    def rep(h1_head, a_match_other, a_mismatch=0.9, a1=0.9):
        st = {s: {"A": {"match": 0.1, "mismatch": a_mismatch}, "A1": {"match": a1, "mismatch": 0.5}} for s in hm.STAGES}
        st["h1"]["A"] = {"match": 0.95, "mismatch": 0.95}
        st["h3"]["A1"]["match"] = 0.95
        st["f" + str(1 + (1 - h1_head))]["A"]["match"] = a_match_other
        st["f" + str(1 + h1_head)]["A"]["match"] = 0.9                                   # the head on h1: not read
        return {"stages": st, "attention": {"h1_head": h1_head}}
    p = hm.stage_predictions(rep(1, 0.15))
    assert p["the_head_reading_h2"] == "f1" and all(p[k] for k in ("S0_A_both", "A_match_chance_from_S1",
                                                                   "A_mismatch_reads", "A1_match_reads"))
    assert not hm.stage_predictions(rep(0, 0.3))["A_match_chance_from_S1"]
    assert not hm.stage_predictions(rep(0, 0.1, a_mismatch=0.7))["A_mismatch_reads"]
    assert not hm.stage_predictions(rep(0, 0.1, a1=0.79))["A1_match_reads"]
    # step 4's signal on hand tables
    ix, p = hpa.CLASSES.index, 1 / 2049
    pf, pd = hpa.head_state("avoid_only", "match", 0), hpa.head_state("avoid_only", "match", 1)
    Tm = np.zeros((7, 7))
    Tm[ix("A"), ix("A1")] = 1
    assert abs(hpa.favor_A(Tm, pf, pd)["grad"] - (1 - p)) < 1e-12 and hpa.failure_classes(Tm, "match") == "rescue"
    Tm[0, ix("A1")] = 1
    assert abs(hpa.favor_A(Tm, pf, pd)["grad"]) < 1e-15 and hpa.failure_classes(Tm, "match") == "stable"
    u = hpa.uniform_tables()
    R = p * 0.92 + (1 - p) * 0.46
    assert abs(hpa.favor_A(u["match"], pf, pd)["grad"] - p * (0.92 / R - 1)) < 1e-12
    pf, pd = hpa.head_state("avoid_only", "mismatch", 0), hpa.head_state("avoid_only", "mismatch", 1)
    Tx = np.zeros((7, 7))
    Tx[0, ix("A")] = Tx[ix("A"), ix("A")] = Tx[0, 0] = 1                                  # flips at X, collision honored
    R = p * 0.87 + (1 - p)
    assert abs(hpa.favor_A(Tx, pf, pd)["grad"] - p * (0.87 / R - 1)) < 1e-15 and hpa.failure_classes(Tx, "mismatch") == "unblocked"
    Tx[ix("A"), ix("A")] = 0
    assert hpa.failure_classes(Tx, "mismatch") == "blocked" and hpa.failure_classes(np.zeros((7, 7)), "mismatch") == "neither"
    # step 0: a table by hand, and the logit gradient against autograd over 2,049 entries
    rng = np.random.default_rng(0)
    Ts = (rng.random((7, 7)) < 0.3).astype(float)
    pf0, pd0 = hpa.head_state("step0", "match", 0), hpa.head_state("step0", "match", 1)
    assert abs(pf0.sum() - 1) < 1e-12 and abs(pf0[0] - 2043 / 2049) < 1e-15
    Rh = sum(pf0[f] * pd0[d] * Ts[f, d] for f in range(7) for d in range(7))
    RA = sum(pd0[d] * Ts[ix("A"), d] for d in range(7))
    got = hpa.favor_A(Ts, pf0, pd0)
    assert abs(got["R"] - Rh) < 1e-15 and abs(got["grad"] - pf0[ix("A")] * (RA / Rh - 1)) < 1e-15
    z = torch.zeros(2049, dtype=torch.float64, requires_grad=True)                     # entries 0-5: A, B, A1, A2, B1, B2
    pe = z.softmax(-1)
    pc = torch.cat([pe[6:].sum(-1, keepdim=True), pe[:6]])
    Rz = pc @ (torch.tensor(Ts) @ torch.tensor(pd0))
    gz, = torch.autograd.grad(Rz.log(), z)
    assert abs(float(gz[0]) - got["grad"]) < 1e-15
    v8 = hpa.head_state("step0", "match", 0, 8)
    assert len(v8) == 8 and abs(v8.sum() - 1) < 1e-12 and abs(v8[0] - 2 / 2049) < 1e-15 and abs(v8[7] - 2041 / 2049) < 1e-15
    # signal() on hand outcomes: a rescue, a stable tree, an invalid first walk (R = 0 counted)
    def code(T, acc):
        return "".join(acc if T.reshape(-1)[j] else "o" for j in range(T.size))
    Tr, Tst = np.zeros((7, 7)), np.zeros((7, 7))
    Tr[ix("A"), ix("A1")] = 1
    Tst[0, ix("A1")] = Tst[ix("A"), ix("A1")] = 1
    c8 = lambda c: "".join(c[f * 7 + d] if f < 7 and d < 7 else "o" for f in range(8) for d in range(8))  # noqa: E731
    cs = [code(Tr, "k"), code(Tst, "k"), None]
    o = {"run": "x", "seed": 0, "step": 1, "long": True, "n": 3, "codes": cs,
         "outside": {"codes": [None if c is None else c8(c) for c in cs]}}
    sg = hpa.signal(o)
    mtc = sg["states"]["avoid_only/harness"]["match"]
    assert mtc["n_R_zero"] == 1 and abs(mtc["grad"] - (1 - p) / 2) < 1e-12
    assert mtc["classes"]["rescue"]["fraction"] == mtc["classes"]["stable"]["fraction"] == mtc["classes"]["invalid"]["fraction"] == 1 / 3
    assert abs(mtc["ratio"] - mtc["grad"] / hpa.favor_A(u["match"], hpa.head_state("avoid_only", "match", 0),
                                                         hpa.head_state("avoid_only", "match", 1))["grad"]) < 1e-9
    assert set(sg["states"]) == {f"{s}/{m}" for s in hpa.STATES for m in hpa.MAPPINGS}
    assert sg["states"]["step0/outside"]["match"]["n"] == 3


def test_hint_merge_runs():
    """Tiny runs (every walk counted as visited): the clone's continue replica equals the pre-check's continue arm; the
    clone at the restart scores as the saved head, its copies then differ; the fresh 2 x 2's replica equals the pilot
    trained from step 0, all four cells equal at step 0, the balanced cells move differently; the checks and probes
    where set; an interrupted run resumed equals an uninterrupted one; section 1 on a pre-check run (its S4 split
    equal to check 1's); refusals; the report; the readings and signatures on hand-set results."""
    import contextlib
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_favorite as hf
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_pilot as hp
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        kw = dict(walker=wd, c1=c1p, out_dir=d, batch_size=8, check_interval=2, check_trees=8, score_trees=8,
                  log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2, walker_step=5,
                  policy="uniform")
        mk = dict(out_dir=d, steps=4, first_check=1, check_interval=2, probe_interval=2, log_interval=1, ckpt_interval=2,
                  num_workers=0, device="cpu", eval_bs=8)
        fk = {k: v for k, v in mk.items() if k != "probe_interval"}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hp.train(hp.HintConfig(run_name="src", steps=4, **kw))
            src = os.path.join(d, "src")
            rc = hm.train(hm.MergeConfig(mode="clone", source=src, run_name="mc", **mk))
            rv = hf.train(hf.FavConfig(source=src, run_name="fav", **fk))
            rf = hm.train(hm.MergeConfig(mode="fresh", source=src, run_name="mf", **{**mk, "steps": 4}))
            cut = hm.train(hm.MergeConfig(mode="clone", source=src, run_name="cut", **mk), stop_after=6)
            again = hm.train(hm.MergeConfig(mode="clone", source=src, run_name="cut", **mk))
            c = hf.check1(src, "cpu", 8)
            st = hm.stages(os.path.join(d, "fav"), "cpu", 8)
            cmp = hm.report([os.path.join(d, x) for x in ("mc", "mf", "fav")])
        load = lambda n: torch.load(os.path.join(d, n, "ckpt_latest.pt"), weights_only=False)  # noqa: E731
        mc, fav, mf, s0 = load("mc"), load("fav"), load("mf"), load("src")
        # the clone's replica equals the pre-check's continue arm
        a, b = mc["heads"]["continue"], fav["heads"]["c1_continue"]
        assert set(a) == set(b) and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
        assert abs(rc["score"]["continue"]["overall"]["mean"] - rv["score"]["c1_continue"]["overall"]["mean"]) < 1e-6
        assert [x["step"] for x in rc["checks"]] == [4, 5, 6, 8] and [x["step"] for x in rc["probes"]] == [4, 6, 8]
        c0 = rc["checks"][0]
        assert abs(c0["clone"]["overall"] - c0["continue"]["overall"]) < 1e-6
        assert abs(c0["clone"]["match"]["pA_x2049"] - c0["continue"]["match"]["pA_x2049"]) < 1e-6
        cl = mc["heads"]["clone"]
        assert not torch.allclose(cl["merges.0.w_f.weight"], cl["merges.1.w_f.weight"])
        assert set(rc["probes_final"]["clone"]) == {"favorite", "disfavorite"} and 0 <= rc["clipped"]["clone"] <= 1
        # the fresh 2 x 2: the replica equals the pilot trained from step 0
        a, b = mf["heads"]["shared_original"], s0["heads"]["c1_main"]
        assert set(a) == set(b) and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
        assert [x["step"] for x in rf["checks"]] == [0, 1, 2, 4] and [x["step"] for x in rf["probes"]] == [0, 2, 4]
        z = rf["checks"][0]
        assert all(abs(z[k]["overall"] - z["shared_original"]["overall"]) < 1e-6 for k in z if k != "step")
        assert not torch.allclose(mf["heads"]["shared_balanced"]["w_f.weight"], a["w_f.weight"])
        assert abs(rf["score"]["shared_original"]["overall"]["mean"] - rf["pilot"]["overall"]) < 1e-6
        # an interrupted run resumed equals an uninterrupted one
        assert cut == {"interrupted_at": 6}
        cu = load("cut")
        assert all(torch.allclose(cu["heads"][h][k], mc["heads"][h][k]) for h in mc["heads"] for k in mc["heads"][h])
        assert again["score"]["clone"]["overall"] == rc["score"]["clone"]["overall"]
        # section 1 on the pre-check run: the pilot's S4 split equals check 1's
        pc = st["headsets"]["pilot_c1"]["shared"]["stages"]["S4"]["A"]
        assert pc["match"] == c["heads"]["c1"]["probe_A"]["match"] and pc["mismatch"] == c["heads"]["c1"]["probe_A"]["mismatch"]
        assert set(st["headsets"]) == {"pilot_c1", "pilot_oracle", "c1_continue", "c1_reset", "oracle_continue",
                                       "oracle_reset"} and hm.stages_read(st) == ["pilot_c1", "c1_continue", "c1_reset"]
        for want in ("(staged probes)", "**Section 1's predictions**", "mc (clone)", "mf (fresh)", "**the reading:**",
                     "replica s0 minus its control"):
            assert want in out.getvalue(), want
        assert "clone_fails" in cmp["predictions"] and "fresh_sign_row" in cmp["predictions"]
        # refusals
        for bad in (dict(mode="x"), dict(probe_interval=3), dict(source=""), dict(first_check=2), dict(run_name="src")):
            try:
                hm.MergeConfig(**{**mk, "mode": "clone", "source": src, "run_name": "x", **bad}).validate()
                raise AssertionError(bad)
            except ValueError:
                pass
    # the readings and signatures on hand-set results
    def probe(fm, fmm, dm=0.9):
        mk_ = lambda a, b: {"stages": {"S4": {"A": {"match": a, "mismatch": b}}}}  # noqa: E731
        return {"favorite": mk_(fm, fmm), "disfavorite": mk_(0.1, dm)}

    def fresh(seed, meets, io, ib, na):
        cells = [c for c, _, _ in hm.CELLS["fresh"]]
        sc = {c: {"meets": meets[c], "overall": {"mean": 0.6}, "match": {"mean": 0.5}, "mismatch": {"mean": 0.5},
                  "names_A_mismatch": na} for c in cells}
        return {"mode": "fresh", "seed": seed, "start_step": 0, "score": sc,
                "pilot": {"overall": 0.6, "match_retry": 0.5, "mismatch_retry": 0.5},
                "probes": [{"step": 5000, "independent_original": probe(*io), "independent_balanced": probe(*ib)}]}
    sign = {"shared_original": False, "shared_balanced": False, "independent_original": False, "independent_balanced": True}
    c = hm.compare([fresh(s, sign, (0.1, 0.15), (0.6, 0.9), 0.7) for s in range(3)])
    assert c["fresh"]["reading"].startswith("sign") and c["predictions"]["fresh_sign_row"]
    assert c["predictions"]["fresh_sign_signatures"] and c["fresh"]["replica"][0]["overall"] == 0
    c = hm.compare([fresh(s, sign, (0.1, 0.25), (0.6, 0.9), 0.7) for s in range(3)])
    assert not c["predictions"]["fresh_sign_signatures"]
    other = {**sign, "shared_balanced": True, "independent_balanced": False}
    assert hm.compare([fresh(s, other, (0.1, 0.1), (0.6, 0.6), 0.7) for s in range(3)])["fresh"]["reading"].startswith("another")

    def clone(seed, meets, fm, fmm, dm):
        return {"mode": "clone", "seed": seed, "score": {"clone": {"meets": meets}, "continue": {"meets": False}},
                "probes_final": {"clone": probe(fm, fmm, dm)}}
    c = hm.compare([clone(s, False, 0.15, 0.4, 0.9) for s in range(3)])
    assert c["predictions"]["clone_fails"] and c["clone"]["sign_seeds"] == 3 and c["clone"]["sharing_seeds"] == 0
    c = hm.compare([clone(s, s > 0, 0.3, 0.9, 0.9) for s in range(3)])
    assert not c["predictions"]["clone_fails"] and c["clone"]["sharing_seeds"] == 3 and c["clone"]["sign_seeds"] == 0


# ---------------------------------------------------------------- the hintable walker, steps 2 and 3

def _oracle_walk(st, s, f, d, n, rule=None):
    """A walk by the hint semantics, the first eligible child in edge order (rule: another choice function)."""
    from looped_lm.extrap import hint_forest as hf
    rule = rule or (lambda st_, x, f_, d_: hf.eligible(st_, x, f_, d_)[0])
    out = [s]
    while len(out) < n:
        out.append(rule(st, out[-1], f, d))
    return out


def _oracle_decodes(tok, qpos, n, rule=None):
    """(dec [Q, n], tdec [Q, n]) of an oracle walker on one prompt: tdec teacher-forced along each group's
    original walk."""
    from looped_lm.extrap import hint_forest as hf
    st = hf.structure(tok)
    rule = rule or (lambda st_, x, f_, d_: hf.eligible(st_, x, f_, d_)[0])
    qs = [(tok[p - 3], tok[p - 2], tok[p - 1]) for p in qpos]
    dec = np.array([_oracle_walk(st, s, f, d, n, rule) for s, f, d in qs])
    tdec = dec.copy()
    for q, (s, f, d) in enumerate(qs):
        o = dec[(q // hf.VARIANTS) * hf.VARIANTS]
        for k in range(1, n):
            tdec[q, k] = rule(st, int(o[k - 1]), f, d)
    return dec, tdec


def test_hint_forest():
    """The forests (hint_forest.py): stage C's shape (570 tokens with 16 queries, query 0's "?" at 494 as the
    pilot's); internal tree nodes with 2 or 3 children, the 8 leaves self-looped and listed; starts internal, of
    height 1 to 3; a pure function; the hint kinds' shares and collisions; absent names absent; the eligible set,
    the non-child slots, the reference variant and the fork tags on hand cases; the teacher path eligible at every
    step, the targets and the references; the variants' tokens; the pilot's trees in the walker's format; the query
    mask (a query sees the prompt and its own tokens only)."""
    import collections
    from looped_lm.dataset_generation.vocab import ARROW, QUERY
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_forest as hf
    E = hf.HINT_EMPTY
    kinds, heights, ways = collections.Counter(), collections.Counter(), collections.Counter()
    for i in range(120):
        s = hf.forest_sample("train", 1, i)
        tok = s["tok"].tolist()
        assert len(tok) == 570 and list(s["qpos"]) == [494 + 5 * q for q in range(16)] and tok[494] == ASK
        assert all(tok[2 + 3 * k] == ARROW for k in range(160)) and tok[481] == TARGETS and tok[490] == QUERY
        st = hf.structure(tok)
        assert set(tok[482:490]) == st["leaves"] - {2059} and len(set(tok[482:490])) == 8
        for j in range(4):
            x = int(s["starts"][j])
            assert x in st["kids"] and x not in st["leaves"] and 1 <= hf.height(st, x) <= 3
            heights[hf.height(st, x)] += 1
            for y in [x] + sorted(hf.descendants(st, x)):
                if y not in st["leaves"]:
                    assert len(st["kids"][y]) in (2, 3)
                    ways[len(st["kids"][y])] += 1
                else:
                    assert y in tok[482:490]
            f, d = (int(v) for v in s["hints"][j])
            kinds["f", s["kinds"][j][0]] += 1
            kinds["d", s["kinds"][j][1]] += 1
            if s["kinds"][j][0] == hf.KINDS.index("absent"):
                assert f not in st["nodes"]
            if s["kinds"][j][1] == 6:
                assert d == f
            q = 4 * j
            assert [tok[p] for p in range(s["qpos"][q] - 3, s["qpos"][q] + 1)] == [x, f, d, ASK]
            for v in range(1, 4):
                assert tuple(tok[s["qpos"][q + v] - 2:s["qpos"][q + v]]) == hf.variant_hints(f, d, v)
            path = [int(v) for v in s["teacher"][q]]
            assert path[0] == x and all(path[k + 1] in hf.eligible(st, path[k], f, d) for k in range(len(path) - 1))
            assert (s["teacher"][q:q + 4] == s["teacher"][q]).all()
            assert s["orig"][q] and not s["orig"][q + 1:q + 4].any() and (s["elig"][q + 1:q + 4] == -1).all()
            assert list(s["elig"][q][0]) == [x, -1, -1]
            for k in range(2, 11):
                cur = path[k - 2]
                el = [int(v) for v in s["elig"][q][k - 1] if v >= 0]
                assert el == hf.eligible(st, cur, f, d)
                rv = hf.ref_variant(st, cur, f, d)
                assert s["ref"][q][k - 1] == (q + rv if rv else -1)
        again = hf.forest_sample("train", 1, i)
        assert all((np.asarray(again[k]) == np.asarray(s[k])).all() for k in s)
    tot = sum(v for (sl, _), v in kinds.items() if sl == "f")
    share = lambda sl, k: kinds[sl, hf.KINDS.index(k)] / tot  # noqa: E731
    assert 0.18 < share("f", "empty") < 0.32 and 0.37 < share("f", "descendant") < 0.53 and share("f", "start") > 0.01
    assert share("d", "start") == 0 and kinds["d", 6] > 0
    assert set(heights) == {1, 2, 3} and ways[3] > 0 and ways[2] > ways[3]
    # hand cases: x > a, b, c; a > a1, a2; leaves b, c, a1, a2
    x, a, b, c, a1, a2, z = 20, 21, 22, 23, 24, 25, 26
    st = {"kids": {x: [a, b, c], a: [a1, a2]}, "leaves": {b, c, a1, a2}, "nodes": {x, a, b, c, a1, a2}}
    assert hf.eligible(st, x, E, E) == [a, b, c] and hf.eligible(st, x, b, E) == [b] and hf.eligible(st, x, E, b) == [a, c]
    assert hf.eligible(st, x, b, b) == [a, c] and hf.eligible(st, x, x, E) == [a, b, c] and hf.eligible(st, x, a1, a) == [b, c]
    assert hf.eligible(st, b, a, b) == [b] and hf.eligible(st, a, a, a1) == [a2]
    assert hf.nonchild_slots(st, x, a1, b) == (True, False) and hf.nonchild_slots(st, b, b, E) == (True, False)
    assert hf.ref_variant(st, x, a1, b) == 1 and hf.ref_variant(st, x, b, z) == 2 and hf.ref_variant(st, x, z, z) == 3
    assert hf.ref_variant(st, x, b, b) == 0 and hf.ref_variant(st, x, E, E) == 0 and hf.ref_variant(st, a1, E, a1) == 2
    assert hf.fork_tag(st, x, b, b) == "collision on a child" and hf.fork_tag(st, x, b, c) == "both"
    assert hf.fork_tag(st, x, a1, E) == "non-child hints only" and hf.fork_tag(st, x, E, E) == "nothing"
    assert hf.fork_tag(st, x, x, c) == "disfavorite applies"
    # the pilot's trees in the walker's format
    trees = hd.episode_set(5, 6, 160, 8, "deterministic")
    g = hf.pilot_gate_set(trees, 5)
    assert g["tok"].shape == (6, 510) and g["qpos"].tolist() == [494, 499, 504, 509]
    assert (g["tok"][:, :490] == trees["tok"][:, :490]).all() and (g["tok"][:, 491] == trees["x"]).all()
    for i in range(6):
        f, d = g["hints"][i, 0].tolist()
        assert g["tok"][i, 492].item() == f and g["tok"][i, 493].item() == d
    # the query mask
    s = hf.forest_sample("eval", 2, 0)
    m = hf.query_mask(torch.as_tensor(s["tok"])[None])[0, 0]
    qp = s["qpos"]
    assert m[qp[1], qp[1] - 4:qp[1] + 1].all() and not m[qp[1], qp[0] - 4:qp[0] + 1].any()
    assert m[qp[1], :490].sum() == m[qp[0], :490].sum() and not m[qp[0], qp[0] + 1:].any()
    assert torch.equal(m[:490, :490], hf.prompt_mask(torch.as_tensor(s["tok"])[None])[0, 0, :490, :490])


def test_hint_walker_parts():
    """The learned walker's pieces on a tiny walker: the empty token (vocabulary 2,071, its row at the names' RMS,
    never decoded; every other weight the stage A walker's); with the query mask a query's outputs don't depend on
    another query's tokens and equal those of a single-query prompt; the eligible-set loss by hand; the consistency
    term 0 when the variants equal the original and no gradient into the reference; the losses fit a fixed batch;
    walk_check; the gate's analysis on oracle decodes (every cell 1.0) and on decodes that ignore the disfavorite,
    or change under non-child hints; step 3 with oracle walkers (both columns 1.0, overall 0.75) and with one that
    ignores the disfavorite."""
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_forest as hf
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.frozen import rms, walk_ids
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        base, *_ = load_walker(wd, "cpu", 5)
        torch.manual_seed(0)
        model, t, data, n, _ = hw.build_model(wd, "cpu", 0, 5)
        Ed, nt = t["edges"], data.num_targets
        W = model.embed.weight
        assert W.shape[0] == 2071 and torch.equal(W[:2070], base.embed.weight)
        assert torch.allclose(rms(W[2070:]), W[11:2059].float().square().mean().sqrt(), rtol=1e-4)
        assert all(torch.equal(p, base.state_dict()[k]) for k, p in model.state_dict().items() if k != "embed.weight")
        assert 2070 not in walk_ids(2071, "cpu", True).tolist() and all(p.requires_grad for p in model.parameters())
        # the query mask
        bt = hf.forest_batch("train", 0, 0, 2, Ed, nt, n)
        with torch.no_grad():
            lp = hw.run_queries(model, bt["tok"], bt["qpos"][0], n, True, False, bt["teacher"])
            t2 = bt["tok"].clone()
            p1 = int(bt["qpos"][0, 1])
            t2[:, p1 - 2] = t2[:, p1 - 3]                                         # query 1's favorite changed
            lp2 = hw.run_queries(model, t2, bt["qpos"][0], n, True, False, bt["teacher"])
            assert torch.allclose(lp2[:, 0], lp[:, 0], atol=1e-5) and torch.allclose(lp2[:, 2:], lp[:, 2:], atol=1e-5)
            assert not torch.allclose(lp2[:, 1], lp[:, 1])
            one = hw.run_queries(model, bt["tok"][:, :495], bt["qpos"][0][:1], n, True, False, bt["teacher"][:, :1])
            assert torch.allclose(one[:, 0], lp[:, 0], atol=1e-5)
        # the losses
        le, cons, info = hw.losses(model, bt, n, True, False)
        el = bt["elig"]
        man = []
        for b in range(2):
            for q in range(16):
                for k in range(n):
                    if bt["orig"][b, q] and el[b, q, k, 0] >= 0:
                        ids = [int(v) - 11 for v in el[b, q, k] if v >= 0]
                        man.append(-torch.logsumexp(lp[b, q, k, ids], 0))
        assert torch.allclose(le, torch.stack(man).mean(), atol=1e-5) and info["n_cons"] == int((bt["ref"] >= 0).sum())
        ents = []
        for b in range(2):
            for q in range(16):
                for k in range(n):
                    ids = [int(v) - 11 for v in el[b, q, k] if v >= 0]
                    if bt["orig"][b, q] and len(ids) >= 2:
                        pq = lp[b, q, k, ids].softmax(0)
                        ents.append(-(pq * pq.log()).sum())
        assert info["n_commit"] == len(ents) > 0 and torch.allclose(info["entropy"], torch.stack(ents).mean(), atol=1e-5)
        assert info["entropy"].requires_grad
        same = dict(bt, tok=bt["tok"].clone())
        for q in range(16):
            p = int(bt["qpos"][0, q])
            base_q = (q // 4) * 4
            same["tok"][:, p - 2:p] = bt["tok"][:, int(bt["qpos"][0, base_q]) - 2:int(bt["qpos"][0, base_q])]
        _, c0, _ = hw.losses(model, same, n, True, False)
        assert abs(float(c0.detach())) < 1e-6
        leaf = lp.detach().clone().requires_grad_(True)
        with um.patch.object(hw, "run_queries", lambda *a, **k: leaf):
            _, cons2, _ = hw.losses(model, bt, n, True, False)
        cons2.backward()
        rm = bt["ref"] >= 0
        b_, _, k_ = rm.nonzero(as_tuple=True)
        refs = torch.zeros_like(rm)
        refs[b_, bt["ref"][rm], k_] = True
        assert bool(refs.any()) and not bool((refs & rm).any())
        assert leaf.grad[refs].abs().max() == 0 and leaf.grad[rm].abs().max() > 0
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        first = None
        for i in range(150):
            le, cons, _ = hw.losses(model, bt, n, True, False)
            first = first if first is not None else float(le)
            opt.zero_grad()
            (le + cons).backward()
            opt.step()
        assert float(le) < 0.25 * first, (first, float(le))
    # walk_check
    x, a, b, a1, a2 = 20, 21, 22, 23, 24
    st = {"kids": {x: [a, b], a: [a1, a2]}, "leaves": {b, a1, a2}, "nodes": {x, a, b, a1, a2}}
    w = hw.walk_check([x, a, a2, a2, a2], x, st)
    assert w["valid"] and w["path"] == [x, a, a2] and w["forks"] == [(1, x, a), (2, a, a2)]
    assert not hw.walk_check([a, a, a2], x, st)["valid"] and not hw.walk_check([x, a, a2, a1], x, st)["valid"]
    w = hw.walk_check([x, a1, a1], x, st)
    assert not w["valid"] and w["forks"] == [(1, x, a1)]
    assert not hw.walk_check([x, a, a2], x, st)["valid"]                     # no fixed point
    # the gate's analysis on oracle decodes
    fb = hf.forest_batch("eval", 3, 0, 20, 160, 8, 10)
    trees = hd.episode_set(6, 20, 160, 8, "deterministic")
    pg = hf.pilot_gate_set(trees, 6)
    for rule, good in ((None, True), (lambda st_, x_, f_, d_: hf.eligible(st_, x_, f_, hf.HINT_EMPTY)[0], False)):
        for tok, qpos, starts, hints in ((fb["tok"], fb["qpos"][0], fb["starts"], fb["hints"]),
                                         (pg["tok"], pg["qpos"], pg["starts"], pg["hints"])):
            acc = hw.new_acc()
            for i in range(len(tok)):
                dec, tdec = _oracle_decodes(tok[i].tolist(), qpos.tolist(), 10, rule)
                P = np.full((len(qpos), 10, 2049), 1 / 2049)
                hw.analyze(acc, tok[i].tolist(), starts[i].tolist(), hints[i].tolist(), dec, tdec, P)
            g = hw.finish(acc, pilot=starts.shape[1] == 1)
            assert g["valid"] == 1.0
            if good:
                assert all(v == 1.0 for v in g["cells"].values() if v is not None) and g["passes"] == (g["n"]["three_way"] > 0
                                                                                                   and g["n"]["favorite_at_own_node"] > 0)
                assert g["split_empty"]["all"]["share_mean"] == 0.5 or g["split_empty"]["all"]["share_mean"] > 0.33
            else:
                assert g["eligible_by_tag"].get("disfavorite applies", {"rate": 0.0})["rate"] < 1.0
    acc = hw.new_acc()
    flip = lambda st_, x_, f_, d_: hf.eligible(st_, x_, f_, d_)[-1 if (f_, d_) == (hf.HINT_EMPTY, hf.HINT_EMPTY) else 0]  # noqa: E731
    for i in range(len(fb["tok"])):
        tok = fb["tok"][i].tolist()
        dec, tdec = _oracle_decodes(tok, fb["qpos"][0].tolist(), 10, flip)
        hw.analyze(acc, tok, fb["starts"][i].tolist(), fb["hints"][i].tolist(), dec, tdec, np.full((16, 10, 2049), 1 / 2049))
    assert hw.finish(acc)["stable"] < 1.0
    # step 3 with oracle walkers

    def fake_walks(rule):
        def go(model, prompt, queries, n, iso, amp, bs, dev):
            out = []
            for i in range(len(prompt)):
                st_ = hf.structure(prompt[i].tolist())
                out.append([_oracle_walk(st_, *[int(v) for v in q], n, rule) for q in queries[i]])
            return np.array(out)
        return go
    with um.patch.object(hw, "greedy_walks", fake_walks(None)):
        r = hw.retry(None, trees, 10, True, False, 8, "cpu")
    assert r["deterministic"] == 1.0 and r["uniform"] == 1.0 and r["first_valid"] == 1.0 and r["passes"]
    assert abs(r["overall_deterministic"] - 0.75) < 1e-9
    with um.patch.object(hw, "greedy_walks", fake_walks(lambda st_, x_, f_, d_: hf.eligible(st_, x_, f_, hf.HINT_EMPTY)[0])):
        r = hw.retry(None, trees, 10, True, False, 8, "cpu")
    assert r["keep_deterministic"] == 0.0 and r["revise"] == 0.0 and r["keep_uniform"] == 0.0 and not r["passes"]


def test_hint_walker_runs():
    """Tiny walker runs: training, the checks, the gate on forests and on the pilot's trees, step 3, result.json;
    an interrupted run resumed matches an uninterrupted one; refusals; the report."""
    import contextlib
    import io
    from looped_lm.extrap import hint_walker as hw
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        kw = dict(init=wd, out_dir=d, steps=4, batch_size=2, check_interval=2, check_forests=3, score_forests=4,
                  pilot_trees=4, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r = hw.train(hw.WalkerConfig(run_name="hw", **kw))
            assert hw.train(hw.WalkerConfig(run_name="cut", **kw), stop_after=2) == {"interrupted_at": 2}
            hw.train(hw.WalkerConfig(run_name="cut", **kw))
            hw.main(["--report", os.path.join(d, "hw")])
        assert {"gate_forests", "gate_pilot", "retry", "gate_passes", "checks"} <= set(r)
        assert [c["step"] for c in r["checks"]] == [2, 4] and r["gate_pilot"]["n"]["walks"] == 4
        assert r["gate_forests"]["n"]["walks"] == 16 and set(r["gate_forests"]["cells"]) == {
            "valid walks", "eligible, all forks", "eligible, three-way forks", "eligible, a favorite at its own node",
            "stability"}
        a = torch.load(os.path.join(d, "cut", "ckpt_latest.pt"), weights_only=False)["model"]
        b = torch.load(os.path.join(d, "hw", "ckpt_latest.pt"), weights_only=False)["model"]
        assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
        for want in ("| held-out forests |", "| the pilot's trees |", "step 3: the deterministic column",
                     "**main, the gate** passes in", "**main, step 3, the deterministic column**",
                     "| main | s0 |"):
            assert want in out.getvalue(), want
        assert os.path.exists(os.path.join(d, "hw", "margins.json"))
        for bad in (dict(init=""), dict(steps=5), dict(score_seed=hw.EVAL_SEED), dict(commit_weight=-0.1),
                    dict(cons_weight=-1.0)):
            try:
                hw.WalkerConfig(**{**kw, "run_name": "x", **bad}).validate()
                raise AssertionError(bad)
            except ValueError:
                pass


def test_hint_margin():
    """The margin check (hint_margin.py): its forks are the gate's stability forks (oracle decodes, a walker that
    flips under non-child hints), the reference's share among eligible children by hand; the bins, the one-child
    row, the fraction of flips below 0.7 on hand rows; step 3's per-tree rows with oracle walkers (all kept) and with
    walkers failing at X (a non-child disfavorite flips X's choice) or at A (the disfavorite ignored); a tiny run
    evaluated, its recomputed stability and keep equal to result.json's; refusals; the report."""
    import contextlib
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_forest as hf
    from looped_lm.extrap import hint_margin as hm
    from looped_lm.extrap import hint_walker as hw
    E = hf.HINT_EMPTY
    rng = np.random.default_rng(0)
    fb = hf.forest_batch("eval", 3, 0, 30, 160, 8, 10)
    flip = lambda st_, x_, f_, d_: hf.eligible(st_, x_, f_, d_)[-1 if (f_, d_) == (E, E) else 0]  # noqa: E731
    for rule in (None, flip):
        acc, rows = hw.new_acc(), []
        for i in range(len(fb["tok"])):
            tok = fb["tok"][i].tolist()
            dec, tdec = _oracle_decodes(tok, fb["qpos"][0].tolist(), 10, rule)
            P = rng.dirichlet(np.ones(2049), size=(16, 10))
            hw.analyze(acc, tok, fb["starts"][i].tolist(), fb["hints"][i].tolist(), dec, tdec, P)
            r = hm.stability_rows(tok, fb["starts"][i].tolist(), fb["hints"][i].tolist(), dec, tdec, P)
            rows += r
            st = hf.structure(tok)
            s, (f, d) = int(fb["starts"][i][0]), fb["hints"][i][0].tolist()
            for k, x, y in hw.walk_check(dec[0].tolist(), s, st)["forks"]:
                rv = hf.ref_variant(st, x, f, d)
                if rv:
                    el = hf.eligible(st, x, f, d)
                    pe = P[rv, k][[e - 11 for e in el]]
                    assert abs(r[0][0] - pe.max() / pe.sum()) < 1e-9 and r[0][2] == len(el)
                    break
        assert [b for _, b, _ in rows] == acc["stable"] and len(rows) > 50
        assert all(b for _, b, _ in rows) == (rule is None)
    # the bins on hand rows
    rows = [(0.45, False, 3), (0.55, True, 2), (0.65, False, 2), (0.75, False, 2), (0.995, True, 2), (1.0, False, 1),
            (0.95, True, 3)]
    b = hm.binned(rows)
    assert [x["n"] for x in b["bins"]] == [1, 1, 1, 1, 0, 1, 1] and [x["fails"] for x in b["bins"]] == [1, 0, 1, 1, 0, 0, 0]
    assert b["one"] == {"n": 1, "fails": 1, "rate": 0.0} and b["fails"] == 4 and b["fails_low"] == 2
    assert b["fails_low_frac"] == 0.5 and abs(b["rate"] - 3 / 7) < 1e-12
    assert [x["bin"] for x in b["bins"]] == ["< 0.5", "0.5–0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", "0.9–0.99", "≥ 0.99"]
    assert hm.binned([(0.9, True, 2)])["fails_low_frac"] is None
    # step 3's rows
    trees = hd.episode_set(6, 16, 160, 8, "deterministic")

    def fake_walks(rule):
        def go(model, prompt, queries, n, iso, amp, bs, dev, p_at=None):
            out = []
            for i in range(len(prompt)):
                st_ = hf.structure(prompt[i].tolist())
                out.append([_oracle_walk(st_, *[int(v) for v in q], n, rule) for q in queries[i]])
            out = np.array(out)
            if p_at is None:
                return out
            P = np.zeros((*out.shape[:2], 2049))
            for i in range(len(prompt)):
                for q in range(out.shape[1]):
                    st_ = hf.structure(prompt[i].tolist())
                    kids = st_["kids"][int(out[i, q, 0])]
                    P[i, q, out[i, q, 1] - 11] = 0.55 + 0.02 * i
                    P[i, q, [c - 11 for c in kids if c != out[i, q, 1]]] = 0.45 - 0.02 * i
            return out, P
        return go
    def at_x(st_, x, f, d):
        el = hf.eligible(st_, x, f, d)
        return el[-1] if d not in st_["kids"].get(x, [d]) and d != E and len(el) > 1 else el[0]
    ign = lambda st_, x, f, d: hf.eligible(st_, x, f, E)[0]  # noqa: E731
    for rule, where in ((None, "kept"), (at_x, "at X"), (ign, "at A")):
        with um.patch.object(hw, "greedy_walks", fake_walks(rule)):
            r = hw.retry(None, trees, 10, True, False, 8, "cpu", rows=True)
        assert len(r["rows"]) == 16 and all(x["failed"] == where for x in r["rows"])
        assert all(abs(x["share_x"] - (0.55 + 0.02 * i)) < 1e-9 for i, x in enumerate(r["rows"]))
        k = hm.keep_set(r["rows"])
        assert k["rate"] == (1.0 if where == "kept" else 0.0) and k["failed"].get(where, 16) == 16
        assert k["fails_low_frac"] == (None if where == "kept" else 0.5)
    # a tiny run
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        kw = dict(init=wd, out_dir=d, steps=2, batch_size=2, check_interval=2, check_forests=3, score_forests=4,
                  pilot_trees=4, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(run_name="hw", **kw))
            rd = os.path.join(d, "hw")
            m = hm.evaluate(rd, "cpu", 2)
            assert hm.evaluate(rd, "cpu", 2) == m
            hm.main(["--report", rd])
        rj, c = m["result_json"], m["recomputed"]
        assert m["forests"]["rate"] == rj["stable_forests"] and m["pilot"]["rate"] == rj["stable_pilot"]
        assert c["keep_deterministic"] == rj["keep_deterministic"] and c["keep_uniform"] == rj["keep_uniform"]
        for want in ("Stability by the reference's top share", "| ≥ 0.99 |", "| one eligible child |",
                     "**The readings' line**", "Step 3, the deterministic keep"):
            assert want in out.getvalue(), want
        os.remove(os.path.join(rd, "margins.json"))
        ck = torch.load(os.path.join(rd, "ckpt_latest.pt"), weights_only=False)
        ck["step"] = 1
        torch.save(ck, os.path.join(rd, "ckpt_latest.pt"))
        for bad in ("step", "missing"):
            if bad == "missing":
                os.remove(os.path.join(rd, "ckpt_latest.pt"))
            try:
                hm.evaluate(rd, "cpu", 2)
                raise AssertionError(bad)
            except (ValueError, FileNotFoundError):
                pass


def test_hint_walker_arms():
    """The arms (consistency weight 1 or 5, commitment weight 0 or 0.1): the labels; a commitment step lowers the
    eligible-set entropy of a fixed batch; a tiny run of the both arm records its weights, writes margins.json, and
    the report puts the arms side by side."""
    import contextlib
    import io
    from looped_lm.extrap import hint_forest as hf
    from looped_lm.extrap import hint_walker as hw
    assert [hw.arm({"cons_weight": c, "commit_weight": m}) for c, m in ((1.0, 0.0), (1.0, 0.1), (5.0, 0.0), (5.0, 0.1))] == \
        ["main", "commit", "consist", "both"] and hw.arm({}) == "main" and hw.arm({"cons_weight": 2.0}).startswith("consistency")
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        torch.manual_seed(0)
        model, t, data, n, _ = hw.build_model(wd, "cpu", 0, 5)
        bt = hf.forest_batch("train", 0, 0, 4, t["edges"], data.num_targets, n)
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
        e0 = float(hw.losses(model, bt, n, True, False)[2]["entropy"])
        for _ in range(5):
            opt.zero_grad()
            hw.losses(model, bt, n, True, False)[2]["entropy"].backward()
            opt.step()
        assert float(hw.losses(model, bt, n, True, False)[2]["entropy"]) < e0
        kw = dict(init=wd, out_dir=d, steps=2, batch_size=2, check_interval=2, check_forests=3, score_forests=4,
                  pilot_trees=4, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(run_name="m", **kw))
            r = hw.train(hw.WalkerConfig(run_name="b", cons_weight=5.0, commit_weight=0.1, **kw))
            rep = hw.report([os.path.join(d, "m"), os.path.join(d, "b")])
        assert r["cons_weight"] == 5.0 and r["commit_weight"] == 0.1 and os.path.exists(os.path.join(d, "b", "margins.json"))
        with open(os.path.join(d, "b", "metrics.jsonl")) as f:
            assert any("train/entropy" in json.loads(line) for line in f)
        assert set(rep) == {"main", "both"} and "| both | s0 |" in out.getvalue() and "(both: consistency weight 5" in out.getvalue()


def test_hint_pairs():
    """The 49 hint pairs (hint_pairs.py): the queries (classes to tokens, empty for an invalid first walk); (a), the
    best fixed policy, the held-out choice and the intended pairs on hand tables; with an oracle walker every
    failure has an acceptable pair, the intended and the best policies give 1.0 (overall 0.75), and a walker that
    ignores the disfavorite fails the intended pairs but keeps by favoring A2 and revises by favoring B; a tiny run evaluated, refusals, the report."""
    import contextlib
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_forest as hf
    from looped_lm.extrap import hint_pairs as hp
    from looped_lm.extrap import hint_walker as hw
    E = hf.HINT_EMPTY
    lab = {"X": 20, "A": 21, "B": 22, "A1": 23, "A2": 24, "B1": 25, "B2": 26, "Bs": {25, 26}}
    q = hp.pair_queries(lab, 20)
    assert len(q) == 49 and q[0] == [20, E, E] and q[hp.PAIRS.index(("A", "A1"))] == [20, 21, 23]
    assert q[hp.PAIRS.index(("B2", "empty"))] == [20, 26, E] and hp.pair_queries(None, 20) == [[20, E, E]] * 49
    # hand tables: 4 trees; tree 3 invalid
    keep, rev = np.zeros((4, 49)), np.zeros((4, 49))
    im, ix = hp.PAIRS.index(("empty", "A1")), hp.PAIRS.index(("empty", "A"))
    keep[0, im] = keep[1, im] = keep[2, 5] = 1
    rev[:3, ix] = 1
    rev[1, 7] = 1
    valid = np.array([1.0, 1, 1, 0])
    sm = hp.summarize(keep, rev, valid)
    assert abs(sm["some_pair"]["rate"] - 0.75) < 1e-12 and sm["some_pair"]["match"] == 0.75
    b = sm["best"]
    assert b["match"] == "favor empty, avoid A1" and b["mismatch"] == "favor empty, avoid A"
    assert abs(b["rate"] - (4 * 0.5 + 8 * 0.75) / 12) < 1e-12 and abs(b["overall"] - (4 * .75 + 4 * .5 + 4 * .75) / 16) < 1e-12
    assert sm["intended"] == b and sm["best_held_out"]["mismatch"] == "favor empty, avoid A"
    assert sm["top_match"][0] == {"pair": "favor empty, avoid A1", "rate": 0.5}
    # the restricted best policies: the global best outside the sets; exact over the sets' pairs
    keep, rev = np.zeros((4, 49)), np.zeros((4, 49))
    ix = hp.PAIRS.index
    keep[:, ix(("A2", "B"))] = 1
    keep[:2, ix(("A", "A1"))] = 1
    keep[:3, ix(("A2", "A1"))] = 1
    rev[:, ix(("B", "A"))] = 1
    rev[:3, ix(("A1", "A"))] = 1
    rev[:2, ix(("empty", "A"))] = 1
    valid = np.ones(4)
    assert len(hp.restricted_index(hp.RESTRICTED["empty, A, A1"])) == 9
    assert len(hp.restricted_index(hp.RESTRICTED["empty, A, A1, A2"])) == 16
    rs = hp.restricted(keep, rev, valid)
    assert rs["unrestricted"]["match"] == "favor A2, avoid B" and rs["unrestricted"] == hp.summarize(keep, rev, valid)["best"]
    r3, r4 = rs["restricted"]["empty, A, A1"]["best"], rs["restricted"]["empty, A, A1, A2"]["best"]
    assert r3["match"] == "favor A, avoid A1" and r3["mismatch"] == "favor A1, avoid A" and r3["keep"] == 0.5
    assert abs(r3["rate"] - (4 * 0.5 + 8 * 0.75) / 12) < 1e-12
    assert r4["match"] == "favor A2, avoid A1" and r4["keep"] == 0.75 and r4["mismatch"] == "favor A1, avoid A"
    assert rs["keep"][ix(("A2", "B"))] == 1.0 and len(rs["revise"]) == 49
    # the rule: the long walker first, then main's; at least two seeds
    fk = lambda run, seed, long, rate: {"run": run, "seed": seed, "long": long,  # noqa: E731
                                        "restricted": {"empty, A, A1": {"best": {"rate": rate}}}}
    c = hp.choose([fk("m0", 0, False, .99), fk("l0", 0, True, .985), fk("m1", 1, False, .99), fk("l1", 1, True, .97),
                   fk("m2", 2, False, .97), fk("l2", 2, True, .975)])
    assert c["walkers"] == {0: "l0", 1: "m1", 2: None} and c["qualifying"] == 2 and c["step4"] and c["complete"]
    c = hp.choose([fk("m0", 0, False, .99), fk("l1", 1, True, .97)])
    assert c["walkers"] == {0: "m0", 1: None} and not c["step4"] and not c["complete"]
    # oracle walkers on the pilot's trees

    def fake(rule):
        def go(model, prompt, queries, n, iso, amp, bs, dev, p_at=None):
            out = np.array([[_oracle_walk(hf.structure(prompt[i].tolist()), *[int(v) for v in qq], n, rule)
                             for qq in queries[i]] for i in range(len(prompt))])
            return out if p_at is None else (out, np.zeros((*out.shape[:2], 2049)))
        return go
    trees = hd.episode_set(6, 12, 160, 8, "deterministic")
    ign = lambda st_, x, f, d: hf.eligible(st_, x, f, E)[0]  # noqa: E731
    for rule in (None, ign):
        with um.patch.object(hw, "greedy_walks", fake(rule)), um.patch.object(hp, "greedy_walks", fake(rule)):
            prompt, sts, labels, _ = hw.first_attempt(None, trees, 10, True, False, 4, "cpu")
            qs = torch.tensor([hp.pair_queries(lab_, int(trees["x"][i])) for i, lab_ in enumerate(labels)])
            dec = hp.pair_walks(None, prompt, qs, 10, True, False, 4, "cpu")
            assert dec.shape == (12, 49, 10)
            sm = hp.summarize(*hp.tables(labels, sts, dec))
        assert sm["first_valid"] == 1.0 and sm["some_pair"]["rate"] == 1.0
        assert sm["best"]["rate"] == 1.0 and abs(sm["best"]["overall"] - 0.75) < 1e-12
        if rule is None:
            assert sm["intended"]["rate"] == 1.0
        else:
            assert sm["intended"]["keep"] == 0.0 and sm["intended"]["revise"] == 0.0
            assert sm["best"]["match"] == "favor A2, avoid empty" and sm["best"]["mismatch"] == "favor B, avoid empty"
    # a tiny run
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        kw = dict(init=wd, out_dir=d, steps=2, batch_size=2, check_interval=2, check_forests=3, score_forests=4,
                  pilot_trees=4, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(run_name="hw", **kw))
            rd = os.path.join(d, "hw")
            assert os.path.exists(os.path.join(rd, "pairs.json"))
            os.remove(os.path.join(rd, "pairs.json"))
            r = hp.evaluate(rd, "cpu", 2)
            assert hp.evaluate(rd, "cpu", 2) == r
            hp.main(["--report", rd])
        assert r["n"] == 4 and r["step"] == 2 and "| hw | 2 |" in out.getvalue() and "(b) the best fixed policy" in out.getvalue()
        assert r["result_json"]["first_valid"] == r["first_valid"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rr = hp.evaluate_restricted(rd, "cpu", 2)
            assert hp.evaluate_restricted(rd, "cpu", 2) == rr
            hp.main(["--report", rd])
        assert rr["unrestricted"] == r["best"] and rr["pairs_json_best"] == r["best"] and not rr["long"]
        assert abs(max(rr["keep"]) - r["top_match"][0]["rate"]) < 1e-12
        assert "hw (restricted)" in out.getvalue() and "**The rule**" in out.getvalue()
        # a long walker is read from the config (hint_walker.resume_from), also for a file written without it
        assert not hp.is_long(rd)
        with open(os.path.join(rd, "config.json")) as f:
            cf = json.load(f)
        cf["hint_walker"]["resume_from"] = "elsewhere"
        with open(os.path.join(rd, "config.json"), "w") as f:
            json.dump(cf, f)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hp.report_restricted([rd])
        assert hp.is_long(rd) and "step 2, long" in out.getvalue()
        # step 4's signal: the per-failure outcomes reproduce the 49 pairs' rates; the 64-pair variant holds them; the
        # outside names are absent from the prompts; the signal and its report
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            oc = hp.evaluate_outcomes(rd, "cpu", 2)
            assert hp.evaluate_outcomes(rd, "cpu", 2) == oc
            sg = hp.evaluate_signal(rd)
            hp.main(["--report", rd])
        assert oc["n"] == 4 and oc["long"] and len(oc["pairs"]) == 49 and len(oc["outside"]["pairs"]) == 64
        kp, rv, vd = hp.tables_of(oc["codes"], 49)
        assert np.allclose(kp.mean(0), rr["keep"]) and np.allclose(rv.mean(0), rr["revise"])
        assert oc["check"]["max_diff_vs_restricted"] == 0 and oc["check"]["best_rate"] == oc["check"]["pairs_json_best_rate"]
        p64 = [(f, d_) for f in hp.CLASSES8 for d_ in hp.CLASSES8]
        for c49, c64 in zip(oc["codes"], oc["outside"]["codes"]):
            assert (c49 is None) == (c64 is None)
            if c49 is not None:
                assert all(c64[p64.index(p)] == c49[j] for j, p in enumerate(hp.PAIRS))
        from looped_lm.extrap.retention_data import FIRST_NODE
        from looped_lm.dataset_generation.vocab import NODE_POOL
        assert all(FIRST_NODE <= t < FIRST_NODE + NODE_POOL for t in oc["outside"]["tokens"])
        st_ = {"nodes": set(range(FIRST_NODE, FIRST_NODE + NODE_POOL - 3))}
        assert hp.outside_name(st_, 5) in range(FIRST_NODE + NODE_POOL - 3, FIRST_NODE + NODE_POOL)
        assert hp.outside_name(st_, 5) == hp.outside_name(st_, 5)
        assert set(sg["states"]) == {f"{s}/{m}" for s in hp.STATES for m in hp.MAPPINGS}
        assert "**Step 4's signal**" in out.getvalue() and "the prediction (step 0" in out.getvalue()
        os.remove(os.path.join(rd, "pairs.json"))
        os.remove(os.path.join(rd, "ckpt_latest.pt"))
        try:
            hp.evaluate(rd, "cpu", 2)
            raise AssertionError("no checkpoint")
        except FileNotFoundError:
            pass


def test_hint_walker_resume_from():
    """A run started from another's final checkpoint (resume_from) for more steps equals one uninterrupted run of
    the same recipe; its config records the start step, its checks cover only its own steps, the report labels it;
    refusals: a recipe that differs, no more steps, the source not completed, the run's own directory."""
    import contextlib
    import io
    import shutil
    from looped_lm.extrap import hint_walker as hw
    with tempfile.TemporaryDirectory() as d:
        wd = _tiny_walker(d)
        kw = dict(init=wd, out_dir=d, batch_size=2, check_forests=3, score_forests=4, pilot_trees=4, log_interval=1,
                  ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2, margins=0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(run_name="src", steps=2, check_interval=2, **kw))
            hw.train(hw.WalkerConfig(run_name="full", steps=4, check_interval=2, **kw))
            r = hw.train(hw.WalkerConfig(run_name="long", steps=4, check_interval=2, resume_from=os.path.join(d, "src"), **kw))
            hw.report([os.path.join(d, x) for x in ("src", "long")])
        a = torch.load(os.path.join(d, "long", "ckpt_latest.pt"), weights_only=False)["model"]
        b = torch.load(os.path.join(d, "full", "ckpt_latest.pt"), weights_only=False)["model"]
        assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
        with open(os.path.join(d, "long", "config.json")) as f:
            assert json.load(f)["start_step"] == 2
        assert [c["step"] for c in r["checks"]] == [4] and r["end_step"] == 4
        assert "| main, 4 steps | s0 |" in out.getvalue()
        for bad, err in ((dict(steps=4, lr=1e-3), ValueError), (dict(steps=2), ValueError)):
            try:
                hw.train(hw.WalkerConfig(run_name="bad", check_interval=2, resume_from=os.path.join(d, "src"), **{**kw, **bad}))
                raise AssertionError(bad)
            except err:
                pass
            shutil.rmtree(os.path.join(d, "bad"), ignore_errors=True)
        os.remove(os.path.join(d, "src", "result.json"))
        try:
            hw.train(hw.WalkerConfig(run_name="bad", steps=4, check_interval=2, resume_from=os.path.join(d, "src"), **kw))
            raise AssertionError("not completed")
        except FileNotFoundError:
            pass
        try:
            hw.WalkerConfig(run_name="long", steps=4, check_interval=2, resume_from=os.path.join(d, "long"), **kw).validate()
            raise AssertionError("own directory")
        except ValueError:
            pass


def _oracle_greedy(rule=None):
    """hint_walker.greedy_walks replaced by the oracle walk (the hint semantics, the first eligible child)."""
    from looped_lm.extrap import hint_forest as hf

    def go(model, prompt, queries, n, iso, amp, bs, dev, p_at=None):
        out = np.array([[_oracle_walk(hf.structure(prompt[i].tolist()), *[int(v) for v in qq], n, rule)
                         for qq in queries[i]] for i in range(len(prompt))])
        return out if p_at is None else (out, np.zeros((*out.shape[:2], 2049)))
    return go


def test_hint_learned_parts():
    """Step 4's parts (hint_learned.py): the vectorized path codes equal hint_walker.classify (oracle and corrupted
    decodes); the oracle walker's per-tree tables reproduce the deterministic walker's objective and scores; the 8-class
    collapse sums to one and merges back into the 7 classes; the class objective equals the brute-force sum over all
    2,049 x 2,049 entries (with the mapping and with the outside class); a failure no pair rescues is out of the loss
    with finite gradients; the quantities with per-tree tables equal check 1's with one table; the pool's permutation;
    the relabeling; the scores with invalid first walks; the ceilings and the no-match bound on hand codes."""
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_favorite as hfv
    from looped_lm.extrap import hint_forest as hf
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.retention_data import FIRST_NODE
    from looped_lm.dataset_generation.vocab import NODE_POOL
    trees = hd.episode_set(6, 12, 160, 8, "deterministic")
    with um.patch.object(hw, "greedy_walks", _oracle_greedy()):
        wt = hl.walker_tables(None, trees, 10, True, False, 4, "cpu")
        prompt, sts, labels, _ = hw.first_attempt(None, trees, 10, True, False, 4, "cpu")
        q = torch.tensor([hpr.pair_queries(lab, int(trees["x"][i])) for i, lab in enumerate(labels)])
        dec = hl.walks(None, prompt, q, 10, True, False, 4, "cpu")
    assert bool(wt["valid"].all()) and wt["codes"].shape == (12, 49) and wt["extra"].shape == (12, 15)
    # the oracle's first attempt is the deterministic walker's: the episode's labels
    assert torch.equal(wt["nodes"], trees["nodes"].long())
    ch = {"keep": hl.KEEP, "revise": hl.REVISE, "other": 0}
    ref = torch.tensor([[ch[hw.classify(dec[i, j].tolist(), labels[i], sts[i])] for j in range(49)] for i in range(12)])
    assert torch.equal(wt["codes"].long(), ref)
    rng = np.random.default_rng(0)
    bad = dec.copy()
    for i in range(12):
        nodes = [int(trees["x"][i])] + trees["nodes"][i].tolist()
        for j in range(49):
            if rng.random() < 0.6:
                k = int(rng.integers(0, 4))
                bad[i, j, k] = nodes[int(rng.integers(len(nodes)))]
    ref = torch.tensor([[ch[hw.classify(bad[i, j].tolist(), labels[i], sts[i])] for j in range(49)] for i in range(12)])
    got = hl.classify_codes(bad, trees["x"], trees["nodes"])
    assert torch.equal(got.long(), ref) and int((ref == 0).sum()) > int((wt["codes"] == 0).sum())
    # the oracle walker's tables reproduce the deterministic walker's objective and scores
    det = torch.tensor(hd.retry_table("deterministic"), dtype=torch.float32)
    t7 = hl.tables7(wt["codes"])
    assert torch.equal(hl.tables8(wt["codes"], wt["extra"])[:, :7, :7], t7)
    torch.manual_seed(0)
    lp = torch.randn(12, 2, 7).log_softmax(-1)
    for arm in ("main", "req_off"):
        for m in (True, False):
            tm = hp.target_mask(arm, torch.full((12,), m))
            J, ok = hl.objective(lp, t7, tm)
            assert bool(ok.all()) and torch.allclose(J, hp.objective(lp, det, tm), atol=1e-5)
    cls = torch.randint(0, 7, (12, 4, 2))
    ar = torch.arange(12)[:, None]
    a = hp.per_tree(t7[ar, cls[..., 0], cls[..., 1]])
    b = hp.per_tree(det[cls[..., 0], cls[..., 1]])
    assert all(torch.allclose(a[k], b[k]) for k in a)
    assert torch.equal(hl.acceptable(t7[ar, cls[..., 0], cls[..., 1]]), torch.tensor(
        [[hd.acceptable(det.double().numpy(), tuple(cls[i, c].tolist()), hfv.MATCH[c]) for c in range(4)] for i in range(12)]))
    # the 8-class collapse
    logits = torch.randn(12, 2, NODE_POOL + 1, dtype=torch.float64)
    l8 = hl.collapse8(logits, trees["nodes"], trees["x"])
    l7 = hp.collapse(logits, trees["nodes"])
    assert torch.allclose(l8.logsumexp(-1), torch.zeros(12, 2, dtype=torch.float64))
    assert torch.allclose(torch.logaddexp(l8[..., 0], l8[..., 7]), l7[..., 0]) and torch.allclose(l8[..., 1:7], l7[..., 1:])
    # the class objective against the brute-force sum over the entries
    t8 = hl.tables8(wt["codes"], wt["extra"]).double()
    for i in range(3):
        tm = hp.target_mask("main", torch.tensor([i % 2 == 0]))[0].double()
        pr = logits[i].softmax(-1)
        nodes = (trees["nodes"][i] - FIRST_NODE).tolist()
        c7 = torch.zeros(NODE_POOL + 1, dtype=torch.long)
        for j, e in enumerate(nodes):
            c7[e] = j + 1
        c8 = torch.full((NODE_POOL + 1,), 7, dtype=torch.long)
        c8[NODE_POOL] = c8[int(trees["x"][i]) - FIRST_NODE] = 0
        for j, e in enumerate(nodes):
            c8[e] = j + 1
        for cl, tab, lpc in ((c7, t7[i].double(), l7[i]), (c8, t8[i], l8[i])):
            M = (tab * tm).sum(-1) / tm.sum()
            full = M[cl][:, cl]                                                   # [2049, 2049]
            brute = torch.log(pr[0] @ full @ pr[1])
            J, _ = hl.objective(lpc[None], tab[None], tm[None])
            assert torch.allclose(J[0], brute, atol=1e-9), (float(J[0]), float(brute))
    # a failure no pair rescues: out of the loss, counted, the gradients finite
    t0 = t7.clone()
    t0[0] = 0
    lpg = torch.randn(12, 2, 7, requires_grad=True)
    J, ok = hl.objective(lpg.log_softmax(-1), t0, hp.target_mask("main", torch.ones(12, dtype=torch.bool)))
    assert not bool(ok[0]) and bool(ok[1:].all()) and float(J[0].detach()) == 0.0
    lab = ok.float()
    (-(J * lab).sum() / lab.sum()).backward()
    assert bool(torch.isfinite(lpg.grad).all()) and float(lpg.grad[0].abs().sum()) == 0.0
    # the quantities with per-tree tables equal check 1's with one table
    lp4 = torch.randn(12, 4, 2, 7).log_softmax(-1)
    qa = hl.quantities(lp4, det.expand(12, 7, 7, 4))
    qb = hfv.quantities(lp4, det)
    assert all(torch.allclose(qa[k], qb[k]) for k in qa)
    # the pool's permutation: every index once per epoch, by the head seed
    ep = np.concatenate([hl.pool_indices(3, 32, 8, s) for s in range(4)])
    assert sorted(ep.tolist()) == list(range(32))
    assert np.array_equal(hl.pool_indices(3, 32, 8, 5), hl.pool_indices(3, 32, 8, 5))
    assert not np.array_equal(hl.pool_indices(3, 32, 8, 0), hl.pool_indices(103, 32, 8, 0))
    assert not np.array_equal(np.concatenate([hl.pool_indices(3, 32, 8, s) for s in range(4)]),
                              np.concatenate([hl.pool_indices(3, 32, 8, s) for s in range(4, 8)]))
    # the relabeling
    sw = trees["nodes"].clone()
    sw[:, [0, 1]] = sw[:, [1, 0]]
    valid = torch.tensor([True] * 6 + [False] * 6)
    rb = hl.relabel(trees, sw, valid)
    assert torch.equal(rb["nodes"][:6], sw[:6]) and torch.equal(rb["nodes"][6:], trees["nodes"][6:])
    assert torch.equal(rb["tok"][:, -2], rb["nodes"][:, 0]) and torch.equal(rb["path"], rb["nodes"][:, [0, 2]])
    assert torch.equal(rb["tok"][:, :-2], trees["tok"][:, :-2]) and torch.equal(trees["tok"][:, -2], trees["nodes"][:, 0])
    # the scores: an invalid first walk fails every combination; the plateau's flag
    leaf = torch.zeros(4, 4, 4)
    match = torch.tensor(hfv.MATCH)
    leaf[:, match, hd.A2 - hd.A1] = 1
    leaf[:, ~match, hd.B1 - hd.A1] = 1
    leaf[3, 0] = 0
    sc = hl._score(leaf, torch.ones(4, dtype=torch.bool), 1)
    assert abs(sc["overall_all"] - (3 * 0.75 + (0.75 - 2 / 16)) / 5) < 1e-6 and abs(sc["matched_groups_all"] - 3 / 5) < 1e-6
    assert sc["matched_groups"] == 0.75 and sc["learned"] and hl.case(sc)["case"] == "fail"
    assert sc["acceptable"] == {"match": 7 / 8, "mismatch": 1.0}
    flat = torch.zeros(4, 4, 4)
    flat[:, :, hd.A2 - hd.A1] = 1                                                    # avoid A1 everywhere
    assert not hl._score(flat, torch.ones(4, dtype=torch.bool), 0)["learned"]
    # the ceilings on hand codes
    ix = hpr.PAIRS.index
    codes = [["o"] * 49 for _ in range(4)]
    for i in range(4):
        codes[i][ix(("empty", "A"))] = "r"
        codes[i][ix(("A", "A1"))] = "k"
    codes[0][ix(("empty", "A1"))] = codes[1][ix(("empty", "A1"))] = "k"
    codes[2][ix(("A2", "A1"))] = "k"
    codes[3][ix(("A", "A1"))] = "o"
    c = hl.ceilings_of({"codes": ["".join(x) for x in codes[:3]] + ["".join(codes[3])] + [None]})
    b3 = c["best over {empty, A, A1}"]
    assert b3["match"] == "favor A, avoid A1" and b3["mismatch"] == "favor empty, avoid A"
    assert abs(b3["matched_groups"] - 3 / 5) < 1e-12 and abs(b3["overall"] - (4 * 4 + 4 * 3 + 4 * 4) / 16 / 5) < 1e-12
    assert c["avoid-only"]["keep"] == 2 / 5 and c["favor A2, avoid A1; avoid A"]["keep"] == 1 / 5
    assert c["best over {empty, A, A1}, the favorite not A"]["match"] == "favor empty, avoid A1"
    assert abs(c["no_match_bound"]["keep_plus_revise"] - 4 / 5) < 1e-12 and c["no_match_bound"]["pair"] == "favor empty, avoid A" and c["first_valid"] == 4 / 5
    # the diagnostic on a hand head: the favorite's A1 entry the largest single entry (3 against 0 for the 2,043 others),
    # its class mass on empty; the disfavorite on A1; the walker keeps under (empty, A1) only
    N = 2
    nodes = FIRST_NODE + torch.arange(6)[None].expand(N, 6)

    class Hand:
        training = False

        def eval(self):
            pass

        def train(self, was):
            pass

        def merge(self, o1, hs):
            return o1

        def logits(self, x, E):
            lg = torch.zeros(len(x), 2, NODE_POOL + 1)
            lg[:, 0, 2] = 3.0
            lg[:, 1, 2] = 10.0
            return lg
    t7 = torch.zeros(N, 7, 7, 4)
    t7[:, hd.EMPTY, hd.A1, hd.A2 - hd.A1] = 1
    t7[:, hd.EMPTY, hd.A, hd.B1 - hd.A1] = 1
    keys = {"o1": {("oracle", r): torch.zeros(N, 1) for r in (0, 1)}, "rec": {a: None for a in (0, 1)},
            "visited": torch.ones(N, dtype=torch.bool)}
    dg = hl.diag_headset(Hand(), [({"x": torch.full((N,), FIRST_NODE + 7), "nodes": nodes, "table7": t7}, keys)],
                         "oracle", None, 0)
    f = dg["favorite_matched"]
    pa1 = math.exp(3) / (math.exp(3) + NODE_POOL)
    assert abs(f["p"]["A1"] - pa1) < 1e-6 and abs(f["p"]["empty"] - (1 - 5 / (math.exp(3) + NODE_POOL) - pa1)) < 1e-6
    assert f["entry_argmax"]["A1"] == 1.0 and f["class_argmax"]["empty"] == 1.0 and f["p_A1_above_half"] == 0.0
    assert f["entry_A1"]["class_argmax_empty"] == 1.0
    assert abs(f["entry_A1"]["top_never_child"] - 1 / (math.exp(3) + NODE_POOL)) < 1e-6
    assert dg["entries"]["match"] == 0.0 and dg["classes"]["match"] == 1.0 and dg["fav_off_entries"]["match"] == 1.0
    assert dg["entries"]["matched_groups_all"] == 0.0 and dg["classes"]["matched_groups_all"] == 0.0  # mismatches fail
    assert abs(dg["expected"]["match"] - f["p"]["empty"] * math.exp(10) / (math.exp(10) + NODE_POOL)) < 1e-6
    assert dg["objective"]["mismatch"] is not None and dg["objective"]["match"] < 0
    r = hl.diag_reading(dg)
    assert r == {"mass_on_empty": True, "A1_by_entries_only": True, "holds": True}
    dg["favorite_matched"]["p"].update(A1=0.6, empty=0.4)
    assert hl.diag_reading(dg) == {"mass_on_empty": False, "A1_by_entries_only": True, "holds": False}
    # the pre-check: expected scores against a brute-force sum over the four conditions' joint hint draws (49^4 per
    # tree), on random 0/1 tables and random distributions
    g = torch.Generator().manual_seed(5)
    N = 3
    code = torch.randint(0, 3, (N, 4, 7, 7), generator=g)
    T = hl._onehot(code)                                                                   # [N, 4, 7, 7, 4]
    F = torch.rand(N, 4, 7, generator=g, dtype=torch.float64).softmax(-1)
    Q = (3 * torch.rand(N, 4, 7, generator=g, dtype=torch.float64)).softmax(-1)
    leaf = torch.einsum("ncf,ncd,ncfdt->nct", F, Q, T.double())
    vis = torch.tensor([True, True, False])
    ex = hl.expected_scores(leaf, vis, 2)
    mt = torch.tensor(hfv.MATCH)
    tot_g, tot_o = 0.0, 0.0
    for i in range(2):
        pr, ac, ov = [], [], []
        for c in range(4):
            pc = (F[i, c][:, None] * Q[i, c][None]).flatten().numpy()
            if mt[c]:
                a_c = (code[i, c] == hl.KEEP).flatten().double().numpy()
                ov.append(2 + 2 * (pc * a_c).sum())                             # first attempt 2, retry 2 x keep
            else:
                a_c = (code[i, c] == hl.REVISE).flatten().double().numpy()
                ov.append((4 * pc * a_c / 2).sum())                                  # 4 retries, revise succeeds half
            pr.append(pc)
            ac.append(a_c)
        joint_p = np.einsum("a,b,c,d->abcd", *pr)
        joint_a = np.einsum("a,b,c,d->abcd", *ac)
        tot_g += float((joint_p * joint_a).sum())
        tot_o += sum(ov) / 16
    assert abs(ex["matched_groups"] - tot_g / 4) < 1e-9 and abs(ex["overall"] - tot_o / 4) < 1e-9
    # the rows: the learned and fixed favorites; A by the true match and by the disfavorite's judgment; the best per
    # failure at least as good as every other row on each failure
    t7 = T[:, 0].double()
    pf, qd = F[:, 0], Q[:, 0]
    qd[0, hd.A1], qd[0, hd.A] = 0.5, 0.0
    qd[1, hd.A1], qd[1, hd.A] = 0.0, 0.5
    match = torch.tensor([True, False, True])
    R = hl.favorite_rows(pf, qd, t7, match)
    assert torch.equal(R["learned"], pf) and bool((R["empty"].argmax(-1) == hd.EMPTY).all())
    assert R["A_by_true_match"].argmax(-1).tolist() == [hd.A, hd.EMPTY, hd.A]
    assert R["A_by_disfavorite"].argmax(-1).tolist()[:2] == [hd.A, hd.EMPTY]
    w = torch.where(match[:, None], torch.tensor([0.0, 1, 0, 0]), torch.tensor([0.0, 0, 0.5, 0.5])).double()
    succ = {k: torch.einsum("bf,bd,bfdt,bt->b", x, qd, t7, w) for k, x in R.items()}
    assert all(bool((succ["best_per_failure"] >= x - 1e-12).all()) for x in succ.values())


def test_hint_learned_runs():
    """Tiny step-4 runs with the oracle walker (every walk counted as visited): the pool (its trees the stream's, its
    codes the live tables'); the score trees' tables equal hint_pairs' outcomes; two replicates trained (checks, probes
    with A2, the scores, the run without the mapping equal to the mapping's under the oracle, which ignores non-children,
    held-out types); an interrupted run resumed equals an uninterrupted one; the bench; refusals (a GPU other than the
    required one, a pool for another seed); the report and the predictions on hand-set results."""
    import contextlib
    import copy
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_walker as hw
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        with um.patch.object(hw, "greedy_walks", _oracle_greedy()), um.patch.object(hpr, "greedy_walks", _oracle_greedy()), \
                contextlib.redirect_stdout(out):
            pk = dict(mode="pool", hint_walker=hwd, seed=0, out_dir=d, pool_size=32, pool_bs=8, num_workers=0,
                      device="cpu", require_gpu="", walker_bs=4)
            meta = hl.build_pool(hl.LearnedConfig(run_name="pool", **pk))
            assert hl.build_pool(hl.LearnedConfig(run_name="pool", **pk)) == json.load(open(os.path.join(d, "pool", "pool.json")))
            P = torch.load(os.path.join(d, "pool", "pool.pt"), weights_only=False)
            wm, n, iso, t, data, _ = hl.load_hint_walker(hwd, "cpu")
            eb = hd.episode_batch("train", 0, 8, 8, t["edges"], data.num_targets, policy="deterministic", failure_only=True)
            live = hl.walker_tables(wm, eb, n, iso, False, 4, "cpu", offset=8)
            assert torch.equal(P["x"][8:16], eb["x"].long()) and meta["first_valid"] == 1.0 and meta["size"] == 32
            assert all(torch.equal(P[k][8:16], live[k]) for k in ("valid", "nodes", "codes", "extra", "outside"))
            # the score trees' tables equal hint_pairs' outcomes (the same trees, the same outside names)
            oc = hpr.evaluate_outcomes(hwd, "cpu", 2)
            st = hd.episode_set(hw.PILOT_SEED, 4, t["edges"], data.num_targets, "deterministic")
            wt = hl.walker_tables(wm, st, n, iso, False, 4, "cpu")
            ch = {"k": hl.KEEP, "r": hl.REVISE, "o": 0}
            assert torch.equal(wt["codes"].long(), torch.tensor([[ch[x] for x in c] for c in oc["codes"]]))
            assert wt["outside"].tolist() == oc["outside"]["tokens"]
            c64 = torch.tensor([[ch[x] for x in c] for c in oc["outside"]["codes"]])
            t8 = hl.tables8(wt["codes"], wt["extra"])
            assert torch.equal(t8.reshape(4, 64, 4), hl._onehot(c64))
            kw = dict(walker=wd, c1=c1p, hint_walker=hwd, pool=os.path.join(d, "pool"), out_dir=d, seed=0, steps=4,
                      batch_size=8, first_check=1, check_interval=2, probe_interval=2, check_trees=8, score_trees=8,
                      log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2, walker_step=5,
                      require_gpu="", eval_bs=4, walker_bs=4)
            r0 = hl.train(hl.LearnedConfig(run_name="r0", **kw))
            r1 = hl.train(hl.LearnedConfig(run_name="r1", replicate=1, **kw))
            assert hl.train(hl.LearnedConfig(run_name="cut", **kw), stop_after=2) == {"interrupted_at": 2}
            again = hl.train(hl.LearnedConfig(run_name="cut", **kw))
            bench = hl.train(hl.LearnedConfig(bench_steps=2, **{**kw, "pool": ""}))
            dg = hl.diagnose(os.path.join(d, "r0"), "cpu")
            assert hl.diagnose(os.path.join(d, "r0"), "cpu") == json.loads(json.dumps(dg))   # read from diag.json
            hl.main(["--diagnose", os.path.join(d, "r0"), "--device", "cpu"])
            pc = hl.precheck(os.path.join(d, "r0"), "cpu")
            assert hl.precheck(os.path.join(d, "r0"), "cpu") == json.loads(json.dumps(pc))   # read from precheck.json
            hl.main(["--precheck", os.path.join(d, "r0"), "--device", "cpu"])
        assert set(r0["score"]) == set(r0["score_unmapped"]) == set(r0["held_out"]) == set(hl.NAMES)
        assert [c["step"] for c in r0["checks"]] == [0, 1, 2, 4] and [c["step"] for c in r0["probe_checks"]] == [0, 2, 4]
        assert r0["head_seed"] == 0 and r1["head_seed"] == 100 and r0["reuse"] == 1.0 and r0["pool_size"] == 32
        pf = r0["probes_final"]["c1_main"]
        assert set(pf["stages"]["h2"]) >= {"A", "A1", "A2", "rms"} and pf["h1_head_rms_ratio"] is not None
        for k in hl.NAMES:
            s, u = r0["score"][k], r0["score_unmapped"][k]
            assert s["n_invalid"] == 0 and s["case"] in ("pass", "fail") and len(s["class_counts"]) == 4
            assert abs(s["overall_all"] - u["overall_all"]) < 1e-9 and s["matched_groups_all"] == u["matched_groups_all"]
        a = torch.load(os.path.join(d, "cut", "ckpt_latest.pt"), weights_only=False)
        b = torch.load(os.path.join(d, "r0", "ckpt_latest.pt"), weights_only=False)
        b1 = torch.load(os.path.join(d, "r1", "ckpt_latest.pt"), weights_only=False)
        assert not torch.allclose(b["heads"]["c1_main"]["p_q.0.weight"], b1["heads"]["c1_main"]["p_q.0.weight"])
        assert all(torch.allclose(a["heads"][k][p], b["heads"][k][p]) for k in a["heads"] for p in a["heads"][k])
        assert a["clipped"] == b["clipped"] and again["score"]["c1_main"] == r0["score"]["c1_main"]
        with open(os.path.join(d, "r0", "config.json")) as f:
            conf = json.load(f)
        assert conf["device"] == "cpu" and conf["head_seed"] == 0 and len(conf["wf_scale"]) == 10
        assert conf["pool"]["reuse"] == 1.0
        assert {"step_ms", "tables_ms", "device"} <= set(bench)
        # the diagnostic: the entries' decode reproduces the run's scores; the class probabilities and shares sum to one
        assert set(dg["headsets"]) == set(hl.READ) and dg["step"] == 4 and "The reading" in out.getvalue()
        for k, x in dg["headsets"].items():
            s = r0["score"][k]
            assert abs(x["vs_result"]["overall_all"]) < 1e-9 and abs(x["vs_result"]["matched_groups_all"]) < 1e-9
            assert abs(x["expected"]["overall"] - s["expected"]["mean"]) < 1e-6
            assert abs(x["fav_off_entries"]["overall_all"] - s["fav_off"]["mean"]) < 1e-6
            f = x["favorite_matched"]
            assert all(abs(sum(f[q].values()) - 1) < 1e-6 for q in ("p", "entry_argmax", "class_argmax"))
            assert abs(f["entry_argmax"]["A1"] - s["names"]["favorite"]["A1"]["match"]) < 1e-9
            assert set(x["reading"]) == {"mass_on_empty", "A1_by_entries_only", "holds"}
        # the pre-check: the learned row reproduces the run's expected success; the best row bounds the others
        assert set(pc["headsets"]) == set(hl.READ) and "Ranges per seed" in out.getvalue()
        for k, x in pc["headsets"].items():
            assert abs(x["vs_result"]["expected_valid"]) < 1e-6
            assert abs(x["learned"]["overall"] - dg["headsets"][k]["expected"]["overall"]) < 1e-6   # no invalid walks
            for row in hl.PRECHECK_ROWS:
                assert x["best_per_failure"]["overall"] >= x[row]["overall"] - 1e-9
                assert x["best_per_failure"]["matched_groups"] >= x[row]["matched_groups"] - 1e-9
        # refusals
        for bad in (dict(mode="greedy"), dict(hint_walker=""), dict(pool=""), dict(replicate=3), dict(steps=5),
                    dict(probe_interval=3), dict(first_check=2), dict(score_seed=hl.EVAL_SEED)):
            try:
                hl.LearnedConfig(**{**kw, "run_name": "x", **bad}).validate()
                raise AssertionError(bad)
            except ValueError:
                pass
        try:
            hl.device_of(hl.LearnedConfig(**{**kw, "run_name": "x", "require_gpu": "L40S"}))
            raise AssertionError("cpu is no L40S")
        except RuntimeError:
            pass
        try:
            hl.load_pool(hl.LearnedConfig(**{**kw, "run_name": "x", "seed": 1}), t["edges"], data.num_targets)
            raise AssertionError("another seed's pool")
        except ValueError:
            pass
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hl.main(["--report", os.path.join(d, "r0"), os.path.join(d, "r1")])
        for want in ("| c1_main |", "**The criterion**", "**Predictions:**", "p_A x 2049 on matched failures"):
            assert want in out.getvalue(), want
    # the criterion and the predictions on hand-set results: 2 seeds x 3 replicates

    def fake(seed, rep, passes, learned_at, names_A, late_A, ratio, pA, c1_ok=(True, False), drop=0.0):
        r = copy.deepcopy(r0)
        r["seed"], r["replicate"] = seed, rep
        for k in hl.READ:
            s = r["score"][k]
            s["case"] = "pass" if passes[k] else "fail"
            s["overall_all"], s["matched_groups_all"] = (0.74, 0.95) if passes[k] else (0.73, 0.85)
            s["names"]["favorite"]["A"]["match"] = names_A
            s["overall"] = {"mean": 0.74}
            s["fav_off"] = {"mean": 0.74 - drop}
            r["learned_at"][k] = learned_at
            r["probes_final"][k]["h1_head_rms_ratio"] = ratio
        r["score"]["c1_main"]["overall_all"], r["score"]["c1_main"]["matched_groups_all"] = (
            0.73 if c1_ok[0] else 0.6, 0.85 if not c1_ok[1] else 0.95)
        r["score"]["c1_main"]["case"] = "pass" if c1_ok[0] and c1_ok[1] else "fail"
        for k in hl.CONTROLS:
            r["score"][k]["overall_all"] = 0.5
        for k in hl.READ:
            r["held_out"][k]["overall_all"] = r["score"][k]["overall_all"] - 0.01
        r["probe_checks"] = [{"step": s, **{k: {"A_S4": {"match": late_A, "mismatch": 0.9}} for k in hl.READ}}
                             for s in (0, 1000, 2000, 10000)]
        r["favorite_checks"] = [{"step": s, **{k: {"match": x, "mismatch": 1.0} for k in hl.READ}}
                                for s, x in zip((0, 500, 1000, 10000), pA)]
        return r
    good = dict(passes={"oracle_main": True, "c1_main": False}, learned_at=1000, names_A=0.02, late_A=0.15, ratio=0.1,
                pA=(1.0, 3.0, 2.0, 0.5))
    runs = [fake(s, k, **good) for s in (0, 1) for k in range(3)]
    c = hl.compare(runs)
    assert c["criterion"]["oracle_main"]["holds"] and not c["criterion"]["c1_main"]["holds"]
    P = c["predictions"]
    assert P["1_learn_by_2000"] and P["2_block"]["met"] and P["3_rise_then_fall"]["met"] and P["4_fav_off_drop"]["met"]
    assert P["5_c1_overall_not_groups"]["met"] and P["6_oracle_passes"]["met"]
    assert P["7_controls_near_half"]["met"] and P["7_held_out_near"]["met"]
    # one replicate per seed fails the criterion: the seeds still pass (2 of 3); two do: the seed fails
    runs[0]["score"]["oracle_main"]["case"] = "fail"
    assert hl.compare(runs)["criterion"]["oracle_main"]["holds"]
    runs[1]["score"]["oracle_main"]["case"] = "fail"
    assert not hl.compare(runs)["criterion"]["oracle_main"]["holds"]
    # the fork: a replicate that never left the plateau is out of predictions 2-4, and misses prediction 1
    runs = [fake(s, k, **good) for s in (0, 1) for k in range(3)]
    runs[2]["learned_at"] = {k: None for k in hl.NAMES}
    runs[2]["score"]["oracle_main"]["names"]["favorite"]["A"]["match"] = 0.9
    P = hl.compare(runs)["predictions"]
    assert not P["1_learn_by_2000"] and P["2_block"]["met"]
    # the favorite naming A on matched failures misses prediction 2; A in o'' above chance too
    runs = [fake(s, k, **{**good, "names_A": 0.5}) for s in (0, 1) for k in range(3)]
    assert not hl.compare(runs)["predictions"]["2_block"]["met"]
    runs = [fake(s, k, **{**good, "late_A": 0.4}) for s in (0, 1) for k in range(3)]
    assert not hl.compare(runs)["predictions"]["2_block"]["met"]
    runs = [fake(s, k, **{**good, "pA": (1.0, 0.8, 0.5, 0.2)}) for s in (0, 1) for k in range(3)]
    assert not hl.compare(runs)["predictions"]["3_rise_then_fall"]["met"]
    runs = [fake(s, k, **{**good, "drop": 0.05}) for s in (0, 1) for k in range(3)]
    assert not hl.compare(runs)["predictions"]["4_fav_off_drop"]["met"]


def test_hint_indep_runs():
    """Step 4 with independent merges (hint_indep.py) on tiny runs with the oracle walker: the shared head sets
    reproduce a step-4 run of the same seed and replicate (weights and scores); each independent head set equals its
    arm's shared head at step 0 (the same class log-probabilities on both slots); the expected matched groups on a
    hand-set case; an interrupted run resumed equals an uninterrupted one; refusals; the report, the forms the
    pre-check fixes, and the predictions on hand-set results."""
    import contextlib
    import copy
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_indep as hi
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_walker as hw
    # the expected matched groups on a hand-set case: acceptance 0.9, 0.8 (matched: A2), 1.0, 0.5 (mismatched: B1 + B2)
    leaf = torch.zeros(1, 4, 4, dtype=torch.float64)
    leaf[0, 0, hd.A2 - hd.A1], leaf[0, 3, hd.A2 - hd.A1] = 0.9, 0.8
    leaf[0, 1, hd.B1 - hd.A1], leaf[0, 2, hd.B1 - hd.A1], leaf[0, 2, hd.B2 - hd.A1] = 1.0, 0.25, 0.25
    ex = hl.expected_scores(leaf, torch.ones(1, dtype=torch.bool), 1)
    assert abs(ex["matched_groups"] - 0.9 * 1.0 * 0.5 * 0.8 / 2) < 1e-12
    assert abs(ex["overall"] - (2 + 2 * 0.9 + 2 + 2 * 0.8 + 4 * 0.5 + 4 * 0.25) / 16 / 2) < 1e-12
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        with um.patch.object(hw, "greedy_walks", _oracle_greedy()), um.patch.object(hpr, "greedy_walks", _oracle_greedy()), \
                contextlib.redirect_stdout(out):
            hl.build_pool(hl.LearnedConfig(mode="pool", hint_walker=hwd, seed=0, out_dir=d, run_name="pool",
                                           pool_size=32, pool_bs=8, num_workers=0, device="cpu", require_gpu="",
                                           walker_bs=4))
            kw = dict(walker=wd, c1=c1p, hint_walker=hwd, pool=os.path.join(d, "pool"), out_dir=d, seed=0, steps=4,
                      batch_size=8, first_check=1, check_interval=2, probe_interval=2, check_trees=8, score_trees=8,
                      log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2, walker_step=5,
                      require_gpu="", eval_bs=4, walker_bs=4)
            s4 = hl.train(hl.LearnedConfig(run_name="blrL_s0_r0", **kw))
            hl.precheck(os.path.join(d, "blrL_s0_r0"), "cpu")
            ri = hi.train(hl.LearnedConfig(run_name="blrI_s0_r0", **kw))
            assert hi.train(hl.LearnedConfig(run_name="cut", **kw), stop_after=2) == {"interrupted_at": 2}
            again = hi.train(hl.LearnedConfig(run_name="cut", **kw))
            # the independent heads at step 0 equal the shared head of their arm
            from looped_lm.extrap.exclusion import load_walker
            model, t, data, n, _ = load_walker(wd, "cpu", 5)
            c1 = hp.load_c1(c1p, model, wd, "cpu", hp.C1_STEPS)
            E = hp.name_embeddings(model)
            P = torch.load(os.path.join(d, "pool", "pool.pt"), weights_only=False)
            idx = hl.pool_indices(0, 32, 8, 0)
            from looped_lm.extrap.retention_data import collate
            b0 = collate([hd.episode("train", 0, int(i), t["edges"], data.num_targets, policy="deterministic",
                                     failure_only=True) for i in idx])
            b0 = hl.relabel(b0, P["nodes"][idx], P["valid"][idx])
            f0 = hp.frozen_features(model, c1, b0, n, isolation(t), data.num_targets, False, E, conds=False)
            heads = hi.skeletons(model.config.width, "cpu")
            hi.initialize(heads, 0, model.config.width, f0, "cpu")
        # the shared head sets reproduce step 4's (weights and scores)
        a = torch.load(os.path.join(d, "blrI_s0_r0", "ckpt_latest.pt"), weights_only=False)
        b = torch.load(os.path.join(d, "blrL_s0_r0", "ckpt_latest.pt"), weights_only=False)
        for k, k4 in hi.STEP4.items():
            assert all(torch.equal(a["heads"][k][p], b["heads"][k4][p]) for p in b["heads"][k4])
            assert ri["score"][k]["overall_all"] == s4["score"][k4]["overall_all"]
            assert abs(ri["score"][k]["expected_all"]["overall"] - s4["score"][k4]["expected_all"]["overall"]) < 1e-9
        # step 0: the twins equal the shared heads (both slots' class log-probabilities)
        for v, arm in hp.HEADSETS:
            torch.manual_seed(0)
            h = hp.HintHeads(model.config.width)
            hp.wf_scale(h, *hp.headset_input(f0, v, arm, "r", "a"))
            o1, hs = hp.headset_input(f0, v, arm, "r", "a")
            _, lp0 = hl.class_lp(h, o1, hs, E, b0, False)
            _, lp1 = hl.class_lp(heads[(v, arm, "indep")], o1, hs, E, b0, False)
            assert torch.allclose(lp0, lp1, atol=1e-6), (v, arm)
            if (v, arm) in hi.SHARED:
                assert torch.allclose(hl.class_lp(heads[(v, arm, "shared")], o1, hs, E, b0, False)[1], lp0, atol=1e-6)
        assert isinstance(heads[("oracle", "main", "indep")], hm.TwinHintHeads)
        # resume equals uninterrupted
        c = torch.load(os.path.join(d, "cut", "ckpt_latest.pt"), weights_only=False)
        assert all(torch.allclose(c["heads"][k][p], a["heads"][k][p]) for k in a["heads"] for p in a["heads"][k])
        assert again["score"]["c1_main_indep"] == ri["score"]["c1_main_indep"]
        # the run's content
        assert set(ri["score"]) == set(hi.NAMES) == set(ri["held_out"]) and set(ri["precheck_rows"]) == set(hi.MAIN)
        assert set(ri["probes_final"]["oracle_main_indep"]) == {"favorite", "disfavorite"}
        assert set(ri["probes_final"]["oracle_main_shared"]) == {"shared"}
        assert "S4n" in ri["probes_final"]["c1_main_indep"]["favorite"]["stages"]
        fc = ri["favorite_classes_final"]["c1_main_indep"]
        assert len(fc["by_condition"]) == 4 and abs(sum(fc["by_condition"][0].values()) - 1) < 1e-6
        assert [x["step"] for x in ri["checks"]] == [0, 1, 2, 4] and [x["step"] for x in ri["probe_checks"]] == [0, 2, 4]
        conf = json.load(open(os.path.join(d, "blrI_s0_r0", "config.json")))
        assert conf["device"] == "cpu" and len(conf["wf_scale"]) == 8
        for bad in (dict(mode="pool"), dict(bench_steps=2)):
            try:
                hi.train(hl.LearnedConfig(**{**kw, "run_name": "x", **bad}))
                raise AssertionError(bad)
            except ValueError:
                pass
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hi.main(["--report", os.path.join(d, "blrI_s0_r0"), "--step4_dir", d])
        for want in ("| c1_main_indep |", "**The criterion**", "**Predictions:**", "rows 4 / 5 / 6"):
            assert want in out.getvalue(), want
        # the best fixed mass on A: q = 0 and q = 1 reproduce the run's rows 2 and 3; q* maximizes the objective
        with um.patch.object(hw, "greedy_walks", _oracle_greedy()), um.patch.object(hpr, "greedy_walks", _oracle_greedy()), \
                contextlib.redirect_stdout(io.StringIO()):
            fmr = hi.fixed_mass(os.path.join(d, "blrI_s0_r0"), "cpu")
            res_, _, ck_, model_, E_, feats_, ninv_ = hl._saved_run(os.path.join(d, "blrI_s0_r0"), "cpu")
        assert set(fmr["headsets"]) == set(hi.READ)
        for nm, x in fmr["headsets"].items():
            assert x["check"]["q0_vs_empty"] < 1e-9 and x["check"]["q1_vs_A"] < 1e-9, (nm, x["check"])
            assert 0 <= x["q_star"] <= 1 and 0 <= x["mass_A_learned"] <= 1
            assert x["n_used"] + x["n_no_pair"] + x["n_no_reach"] == x["n_failures"]
            h = hm.TwinHintHeads(model_.config.width)
            h.load_state_dict(ck_["heads"][nm])
            T = hi.fixed_mass_terms(h, feats_, nm.split("_")[0], E_)
            use = T["vis"][:, None] & T["ok"] & ((T["SE"] + T["SA"]) > 0)
            w = torch.tensor(hi.MIX, dtype=torch.float64).expand_as(T["SE"])[use]
            Jq = lambda q: float((w * ((1 - q) * T["SE"][use] + q * T["SA"][use]).log()).sum() / w.sum())  # noqa: E731
            assert all(x["J_q_star"] >= Jq(q) - 1e-12 for q in torch.linspace(0.001, 0.999, 101).tolist())
            assert abs(x["J_q_star"] - Jq(x["q_star"])) < 1e-12
            # the expected scores at q*
            assert abs(x["at_q_star"]["matched_groups"] - hl.expected_scores(
                (1 - x["q_star"]) * T["leafE"] + x["q_star"] * T["leafA"], T["vis"], ninv_)["matched_groups"]) < 1e-12
        assert json.load(open(os.path.join(d, "blrI_s0_r0", "fixed_mass.json")))["headsets"].keys() == fmr["headsets"].keys()
        # the bisection on hand cases: 1/3 log q + 2/3 log(1 - q) peaks at 1/3; endpoints
        one, zero = torch.ones(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)
        q = hi.best_fixed_mass(torch.cat([zero, one]), torch.cat([one, zero]), torch.tensor([1 / 3, 2 / 3], dtype=torch.float64))
        assert abs(q - 1 / 3) < 1e-12
        assert hi.best_fixed_mass(one, 2 * one, one) == 1.0 and hi.best_fixed_mass(2 * one, one, one) == 0.0
        q = hi.best_fixed_mass(torch.tensor([0.5, 1.0], dtype=torch.float64), torch.tensor([1.0, 0.5], dtype=torch.float64),
                               torch.tensor([0.5, 0.5], dtype=torch.float64))
        assert abs(q - 0.5) < 1e-12
        # the pairs' revise rates from a hand outcomes file
        with tempfile.TemporaryDirectory() as d2:
            names = [f"favor {f}, avoid {g}" for f in hd.CLASSES for g in hd.CLASSES]
            codes = ["o" * 49, "o" * 49, None]
            codes[0] = codes[0][:hi.PAIR_EMPTY_A] + "r" + codes[0][hi.PAIR_EMPTY_A + 1:]
            codes[1] = codes[1][:hi.PAIR_EMPTY_A] + "r" + codes[1][hi.PAIR_EMPTY_A + 1:hi.PAIR_A_A] + "r" + codes[1][hi.PAIR_A_A + 1:]
            json.dump({"run": "w", "pairs": names, "codes": codes}, open(os.path.join(d2, "pairs_outcomes.json"), "w"))
            pr = hi.pair_revise_rates(d2)
            assert pr["n"] == 2 and pr["empty_A"] == 1.0 and pr["A_A"] == 0.5
            assert hi.pair_revise_rates(os.path.join(d2, "none")) is None
        # the prediction's count
        fk = lambda q, m: {"headsets": {"oracle_main_indep": {"q_star": q, "mass_A_learned": m}}}  # noqa: E731
        assert hi.fixed_mass_prediction([fk(0.2, 0.16)] * 4 + [fk(0.3, 0.1)] * 2)["met"]
        assert not hi.fixed_mass_prediction([fk(0.2, 0.16)] * 3 + [fk(0.3, 0.1)] * 3)["met"]
        assert not hi.fixed_mass_prediction([fk(0.2, 0.16)] * 5)["met"]
        pc4 = json.load(open(os.path.join(d, "blrL_s0_r0", "precheck.json")))
    # the criterion, the forms and the predictions on hand-set results: 2 seeds x 3 replicates

    def fake(seed, rep, ok=True, c1_ok=False, share=0.7, s4n=0.9, learned=500, row6=0.85, ctrl=0.5):
        r = copy.deepcopy(ri)
        r["seed"], r["replicate"], r["run"] = seed, rep, f"blrI_s{seed}_r{rep}"
        for k in hi.NAMES:
            r["learned_at"][k] = learned
        for k, good in (("oracle_main_indep", ok), ("c1_main_indep", c1_ok)):
            r["score"][k]["expected_all"].update(overall=0.73, matched_groups=0.93 if good else 0.85)
            r["favorite_classes_final"][k]["A_above_half_matched"] = share
            r["probes_final"][k]["favorite"]["stages"]["S4n"]["A"]["match"] = s4n
        r["precheck_rows"]["c1_main_indep"]["best_per_failure"]["matched_groups"] = row6
        for k in hi.CONTROLS:
            r["score"][k]["expected_all"]["overall"] = ctrl
        return r

    def step4(seed, rep, row4=0.93, c1_row6=0.85):
        pc = copy.deepcopy(pc4)
        pc["headsets"]["oracle_main"]["A_by_true_match"]["matched_groups"] = row4
        pc["headsets"]["c1_main"]["best_per_failure"]["matched_groups"] = c1_row6
        r4 = copy.deepcopy(s4)
        for k, k4 in hi.STEP4.items():
            r4["score"][k4]["overall_all"] = ri["score"][k]["overall_all"] + 0.001
            pc["headsets"][k4]["learned"]["overall"] = ri["score"][k]["expected_all"]["overall"] - 0.002
        return {"result": r4, "precheck": pc}
    runs = [fake(s, k) for s in (0, 1) for k in range(3)]
    S4 = {(s, k): step4(s, k) for s in (0, 1) for k in range(3)}
    cmp_ = hi.compare(runs, S4)
    P_ = cmp_["predictions"]
    assert cmp_["criterion"]["oracle_main_indep"]["holds"] and not cmp_["criterion"]["c1_main_indep"]["holds"]
    assert P_["1_shared_reproduces_step4"]["met"] and P_["2_favorite_learns_A"]["met"]
    assert P_["3_oracle_and_c1"]["met"] and P_["4_controls_near_half"]["met"]
    assert cmp_["forms"] == {0: {"oracle": "passes", "c1_arithmetic": True}, 1: {"oracle": "passes", "c1_arithmetic": True}}
    # the pre-check puts oracle main's row 4 below 0.90 on seed 1 (2 of 3): the form there is "fails"
    S4b = {k: (step4(*k, row4=0.88) if k[0] == 1 and k[1] < 2 else v) for k, v in S4.items()}
    c2 = hi.compare(runs, S4b)
    assert c2["forms"][1]["oracle"] == "fails" and not c2["predictions"]["3_oracle_and_c1"]["met"]
    runs_b = [fake(s, k, ok=(s == 0)) for s in (0, 1) for k in range(3)]
    assert hi.compare(runs_b, S4b)["predictions"]["3_oracle_and_c1"]["met"]
    # C1's row 6 at or above 0.90: the favorite limits it; prediction 3 missed
    runs_c = [fake(s, k, row6=0.95) for s in (0, 1) for k in range(3)]
    assert not hi.compare(runs_c, S4)["predictions"]["3_oracle_and_c1"]["met"]
    # prediction 2: two replicates of a seed miss; a replicate that never left the plateau is out
    runs_d = [fake(s, k, share=0.3 if (s == 1 and k > 0) else 0.7) for s in (0, 1) for k in range(3)]
    assert not hi.compare(runs_d, S4)["predictions"]["2_favorite_learns_A"]["met"]
    runs_e = [fake(s, k, learned=None if (s == 1 and k == 0) else 500) for s in (0, 1) for k in range(3)]
    assert hi.compare(runs_e, S4)["predictions"]["2_favorite_learns_A"]["met"]
    # a shared head set off step 4 by more than 0.005: prediction 1 missed; a control off 0.5: prediction 4 missed
    S4c = {k: step4(*k) for k in S4}
    S4c[(0, 0)]["result"]["score"]["c1_main"]["overall_all"] += 0.01
    assert not hi.compare(runs, S4c)["predictions"]["1_shared_reproduces_step4"]["met"]
    runs_f = [fake(s, k, ctrl=0.53 if k == 0 else 0.5) for s in (0, 1) for k in range(3)]
    assert not hi.compare(runs_f, S4)["predictions"]["4_controls_near_half"]["met"]


# ---------------------------------------------------------------- the uniform walker's objective over its defaults

def test_hint_assign_parts():
    """The eight default assignments (hint_data.assignment_tables): their mean is the pilot's table for all 49 pairs;
    the forcing pairs (favor A, avoid A1; favor A2, avoid B) keep in all eight, avoid-only in the four where X defaults
    to A; on a mismatch avoid A revises in all eight. The new objective equals the old one when the eight tables are
    equal. At both slots uniform over the 2,049 entries, the favor-A logit gradients are the draft's."""
    from looped_lm.extrap import hint_assign as ha
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap.retention_data import FIRST_NODE
    from looped_lm.extrap import hint_data as hd
    T, U = hd.assignment_tables(), hd.retry_table("uniform")
    assert T.shape == (8, 7, 7, 4) and np.array_equal(T.mean(0), U)
    assert set(np.unique(T)) == {0.0, 1.0} and np.array_equal(T.sum(-1), np.ones((8, 7, 7)))
    a2 = hd.A2 - hd.A1
    assert all(T[i, hd.A, hd.A1, a2] == 1 and T[i, hd.A2, hd.B, a2] == 1 for i in range(8))
    rev = lambda i, p: T[i, p[0], p[1], hd.B1 - hd.A1] + T[i, p[0], p[1], hd.B2 - hd.A1]  # noqa: E731
    assert all(rev(i, (hd.A, hd.A)) == 1 and rev(i, (hd.EMPTY, hd.A)) == 1 for i in range(8))
    avoid_only = [T[i, hd.EMPTY, hd.A1, a2] for i in range(8)]
    assert avoid_only == [1.0 if hd.ASSIGNMENTS[i][0] == hd.A else 0.0 for i in range(8)] and sum(avoid_only) == 4
    # J new = J old when the eight tables are equal; differs with the real ones
    torch.manual_seed(0)
    lp = torch.randn(5, 2, 7).log_softmax(-1)
    tm = hp.target_mask("main", torch.tensor([True, False, True, False, True]))
    Ut = torch.tensor(U, dtype=torch.float32)
    same = ha.objective_assign(lp, Ut[None].expand(8, -1, -1, -1), tm)
    assert torch.allclose(same, hp.objective(lp, Ut, tm), atol=1e-6)
    new = ha.objective_assign(lp, torch.tensor(T, dtype=torch.float32), tm)
    assert bool((new <= hp.objective(lp, Ut, tm) + 1e-6).all()) and not torch.allclose(new, same)   # Jensen
    # the draft's gradients at both slots uniform (float64; the favorite's logit for A's name)
    nodes = torch.arange(6)[None] + FIRST_NODE
    want = {(True, "old"): 0.000488, (True, "new"): 0.249695, (False, "old"): -0.000488, (False, "new"): -0.000366}
    for (match, obj), g_want in want.items():
        z = torch.zeros(1, 2, hp.NODE_POOL + 1, dtype=torch.float64, requires_grad=True)
        lp = hp.collapse(z, nodes)
        J = ha.objective_of(obj, lp, torch.tensor(U), torch.tensor(T), hp.target_mask("main", torch.tensor([match])))
        J.sum().backward()
        assert abs(float(z.grad[0, 0, 0]) - g_want) < 1e-6, (match, obj, float(z.grad[0, 0, 0]))
    # the measurements' helpers: the acceptability table and matched groups
    acc = ha.acceptable_table(U)
    assert acc[hd.A, hd.A1, 1] and acc[hd.EMPTY, hd.A, 0] and not acc[hd.EMPTY, hd.A1, 1]
    # conditions (r, a) in hp.CONDS: 0 and 3 matched, 1 and 2 mismatched; tree 1 misses on its last condition
    good = [[hd.A, hd.A1], [hd.A, hd.A], [hd.A, hd.A], [hd.A, hd.A1]]
    cls = torch.tensor([good, good[:3] + [[hd.EMPTY, hd.A1]]])
    assert ha.matched_groups(cls, acc) == 0.5


def test_hint_assign_runs():
    """Tiny runs (every walk counted as visited): the shared old cells equal the pilot's c1_main and oracle_main trained
    from step 0 (weights and scores); at step 0 the four main cells of a source give the same logits and a twin's copies
    are equal; the checks and probes where set; an interrupted run resumed equals an uninterrupted one; refusals; the
    report; compare on hand-set results (the criterion, predictions 1-5, the controls' check, the readings, the
    favorites on A2)."""
    import contextlib
    import copy
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_assign as ha
    from looped_lm.extrap import hint_favorite as hfv
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_pilot as hp
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        kw = dict(walker=wd, c1=c1p, out_dir=d, batch_size=8, check_interval=2, check_trees=8, score_trees=8,
                  log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2, walker_step=5,
                  policy="uniform", steps=4)
        ak = dict(out_dir=d, first_check=1, check_interval=2, probe_interval=2, log_interval=1, ckpt_interval=2,
                  num_workers=0, device="cpu", eval_bs=8)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hp.train(hp.HintConfig(run_name="src", **kw))
            src = os.path.join(d, "src")
            r = ha.train(ha.AssignConfig(source=src, run_name="ua", **ak))
            cut = ha.train(ha.AssignConfig(source=src, run_name="cut", **ak), stop_after=2)
            again = ha.train(ha.AssignConfig(source=src, run_name="cut", **ak))
            bench = ha.train(ha.AssignConfig(source=src, bench_steps=2, **ak))
            cmp = ha.report([os.path.join(d, "ua")])
            fh = ha.heads_report([os.path.join(d, "ua")])
        load = lambda n: torch.load(os.path.join(d, n, "ckpt_latest.pt"), weights_only=False)  # noqa: E731
        ua, s0 = load("ua"), load("src")
        # the shared old cells are the pilot's replicas
        for v in ("c1", "oracle"):
            a, b = ua["heads"][f"{v}_main_shared_old"], s0["heads"][f"{v}_main"]
            assert set(a) == set(b) and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a), v
            assert not torch.allclose(ua["heads"][f"{v}_main_shared_new"]["w_f.weight"], a["w_f.weight"])
        rows = cmp["predictions"]["1_shared_old_reproduces_pilot"]["rows"]
        assert len(rows) == 2 and all(abs(x["overall"]) < 1e-6 and abs(x["expected"]) < 1e-6 for x in rows)
        assert set(r["score"]) == set(r["assess"]) == set(ha.NAMES) and len(ha.NAMES) == 14
        assert set(r["probes_final"]) == set(ha.MAIN_NAMES) and set(r["two_by_two_form"]) == set(ha.MAIN_NAMES)
        # the feedback heads: both heads, the one on h1 first, attention summing to 1, A at S1 from the head's own output
        for nm in ha.HEADS_CELLS:
            hs, x = fh["ua"][nm], r["probes_final"][nm]["shared"]
            assert [h["head"] for h in hs] == [x["attention"]["h1_head"], 1 - x["attention"]["h1_head"]]
            for h in hs:
                assert all(abs(sum(h["attention"][k].values()) - 1) < 1e-4 for k in ("match", "mismatch"))
                assert h["A"] == x["stages"][f"f{h['head'] + 1}"]["A"]
        assert set(r["probes_final"]["c1_main_indep_new"]) == {"favorite", "disfavorite"}
        assert set(r["probes_final"]["c1_main_shared_new"]) == {"shared"}
        assert r["device"] == "cpu" and all(0 <= x <= 1 for x in r["clipped"].values())
        a = r["assess"]["c1_main_indep_new"]
        assert abs(a["expected"]["overall"]["mean"] - r["score"]["c1_main_indep_new"]["expected"]["mean"]) < 1e-6
        assert abs(a["entries"]["overall"] - r["score"]["c1_main_indep_new"]["overall"]["mean"]) < 1e-6
        assert abs(a["entries"]["matched_groups"] - r["score"]["c1_main_indep_new"]["matched_groups"]) < 1e-9
        assert abs(sum(a["probs"]["favorite"][0].values()) - 1) < 1e-6 and a["J_new"] <= a["J_old"] + 1e-6
        assert [c["step"] for c in r["checks"]] == [0, 1, 2, 4] and [c["step"] for c in r["probe_checks"]] == [0, 2, 4]
        with open(os.path.join(d, "ua", "config.json")) as f:
            conf = json.load(f)
        assert conf["device"] == "cpu" and len(conf["wf_scale"]) == 8 and len(conf["assignments"]) == 8
        # step 0: the four main cells of a source give the same logits; a twin's copies are equal
        P = hfv.load_pilot(src, torch.device("cpu"))
        heads, _ = ha.build(P, torch.device("cpu"), False)
        bt = {k: x for k, x in hd_batch(P).items()}
        fe = hp.frozen_features(P["model"], P["c1"], bt, P["n"], P["iso"], P["nt"], False, P["E"], conds=False)
        for v in ("oracle", "c1"):
            o1, hs = hp.headset_input(fe, v, "main", "r", "a")
            ref = heads[(v, "main", "shared", "old")]
            lg0 = ref.logits(ref.merge(o1, hs), P["E"])
            for k in ha.MAIN:
                if k[0] == v:
                    h = heads[k]
                    assert torch.allclose(h.logits(h.merge(o1, hs), P["E"]), lg0, atol=1e-6), k
            t = heads[(v, "main", "indep", "new")]
            m0, m1 = t.merges[0].state_dict(), t.merges[1].state_dict()
            assert all(torch.equal(m0[k], m1[k]) for k in m0)
        z = r["checks"][0]
        for v in ("oracle", "c1"):
            cells = [f"{v}_main_{k}_{o}" for k in ("shared", "indep") for o in ("old", "new")]
            assert all(abs(z[c]["expected"] - z[cells[0]]["expected"]) < 1e-6 for c in cells)
        # an interrupted run resumed equals an uninterrupted one
        assert cut == {"interrupted_at": 2}
        cu = load("cut")
        assert all(torch.allclose(cu["heads"][h][k], ua["heads"][h][k]) for h in ua["heads"] for k in ua["heads"][h])
        assert again["assess"]["c1_main_indep_new"]["expected"] == r["assess"]["c1_main_indep_new"]["expected"]
        assert set(bench) == {"step_ms", "check_s", "probe_s", "estimate_min", "device"}
        assert not os.path.exists(os.path.join(d, "ckpt_latest.pt"))
        for want in ("ua: seed 0", "**The criterion**", "1. The shared old cells", "**The readings, per source:**",
                     "**Learned the match**", "bench:"):
            assert want in out.getvalue(), want
        # refusals
        for bad in (dict(source=""), dict(probe_interval=3), dict(first_check=2), dict(run_name="src")):
            try:
                ha.AssignConfig(**{**ak, "source": src, "run_name": "x", **bad}).validate()
                raise AssertionError(bad)
            except ValueError:
                pass
        try:
            ha.AssignConfig(**{**ak, "source": src, "run_name": "x", "check_interval": 3, "probe_interval": 3,
                               "first_check": 1}).validate(4)
            raise AssertionError("steps")
        except ValueError:
            pass
    # compare on hand-set results

    def fake(seed, learned=(), match=True, fav=(0.9, 0.85), fav_a2=0.01, repro=0.0, ctrl=0.5, device="NVIDIA L40S"):
        x = copy.deepcopy(r)
        x["seed"], x["run"], x["device"] = seed, f"blrU_s{seed}", device
        for nm in ha.NAMES:
            a = x["assess"][nm]
            good = nm in learned
            a["expected"]["overall"]["mean"] = 0.73 if good else 0.60
            a["fav_drop"] = 0.12 if good else 0.0
            a["learned_match"] = match
            a["mass"]["fav_A"] = {"match": fav[0], "mismatch": fav[1]}
            a["mass"]["fav_A2"] = {"match": fav_a2, "mismatch": 0.0}
        for nm in ha.CONTROL_NAMES:
            x["assess"][nm]["expected"]["overall"]["mean"] = ctrl
        for v in ("oracle", "c1"):
            nm = f"{v}_main_shared_old"
            x["pilot"][v] = {"overall": x["score"][nm]["overall"]["mean"] + repro,
                             "expected": x["score"][nm]["expected"]["mean"]}
        return x
    new = [f"{v}_main_{k}_new" for v in ("oracle", "c1") for k in ("shared", "indep")]
    c = ha.compare([fake(s, new) for s in range(3)])
    P_ = c["predictions"]
    assert all(c["criterion"][f"{v}_{k}_new"]["learned"] for v in ("oracle", "c1") for k in ("shared", "indep"))
    assert P_["1_shared_old_reproduces_pilot"]["met"] and P_["2_favorite_learned_new"]["met"]
    assert P_["3_match_learned_new"]["met"] and P_["4_favorite_unconditional"]["met"] and P_["5_old_at_most_one"]["met"]
    assert c["controls"]["holds"] and c["readings"]["c1"].startswith("the favorite is learned with both")
    assert c["not_l40s"] == [] and c["favorite_on_A2"] == []
    # learned in one seed only: not learned; the reading "neither"; prediction 4 not read
    c = ha.compare([fake(s, new if s == 0 else ()) for s in range(3)])
    assert not c["predictions"]["2_favorite_learned_new"]["met"] and c["readings"]["oracle"].startswith("learned with neither")
    c = ha.compare([fake(s) for s in range(3)])
    assert c["predictions"]["4_favorite_unconditional"]["met"] is None
    # only independent: that reading; only shared: a pattern not listed
    indep = [x for x in new if "indep" in x]
    assert ha.compare([fake(s, indep) for s in range(3)])["readings"]["c1"].startswith("learned only with independent")
    shared = [x for x in new if "shared" in x]
    assert ha.compare([fake(s, shared) for s in range(3)])["readings"]["c1"].startswith("a pattern not listed")
    # a conditional favorite; a match not learned; the pilot off by more than 0.005; old cells learned in 2 seeds;
    # a control off 0.50; another GPU; a favorite on A2
    assert not ha.compare([fake(s, new, fav=(0.9, 0.5)) for s in range(3)])["predictions"]["4_favorite_unconditional"]["met"]
    assert not ha.compare([fake(s, new, match=False) for s in range(3)])["predictions"]["3_match_learned_new"]["met"]
    assert not ha.compare([fake(s, new, repro=0.01) for s in range(3)])["predictions"]["1_shared_old_reproduces_pilot"]["met"]
    old = ["c1_main_indep_old"]
    c = ha.compare([fake(s, new + (old if s < 2 else [])) for s in range(3)])
    assert not c["predictions"]["5_old_at_most_one"]["met"] and c["predictions"]["5_old_at_most_one"]["cells"]["c1_indep_old"] == 2
    assert not ha.compare([fake(s, new, ctrl=0.53 if s == 1 else 0.5) for s in range(3)])["controls"]["holds"]
    assert ha.compare([fake(s, new, device="NVIDIA H100 NVL" if s == 2 else "NVIDIA L40S") for s in range(3)])["not_l40s"] == ["blrU_s2"]
    assert len(ha.compare([fake(s, new, fav_a2=0.95) for s in range(3)])["favorite_on_A2"]) == 12


def hd_batch(P):
    """The source pilot's step-0 batch (hint_assign.build's)."""
    from looped_lm.extrap import hint_data as hd
    pc = P["pcfg"]
    return hd.episode_batch("train", pc["seed"], 0, pc["batch_size"], P["edges"], P["nt"], policy=pc["policy"],
                            failure_only=True)


def _stoch_S(g, f, share, lead_low, g_atx=None, f_atx=None):
    """A hand-set table source for hint_stoch (per tree and pair: codes, choices at X, shares, the leader's ID side)."""
    g, f = torch.as_tensor(g, dtype=torch.int8), torch.as_tensor(f, dtype=torch.int8)
    z = lambda x, c: torch.as_tensor(x, dtype=torch.int8) if x is not None else torch.full_like(c, 1)  # noqa: E731
    return {"g_ext": g, "f_ext": f, "share": torch.as_tensor(share, dtype=torch.float32),
            "lead_low": torch.as_tensor(lead_low, dtype=torch.bool), "g_atx": z(g_atx, g), "f_atx": z(f_atx, f)}


def test_hint_stoch_parts():
    """The stochastic walker's parts (hint_stoch.py): the path codes against hint_walker.walk_check; the two tables
    average to the tie rule's expected success, and at cutoff 0 both equal step 4's table; J_new = J_old (and step 4's
    J) when the two tables are equal; G, S, rescues and reversals (and those decided at X), the collision cost and the
    invalid walks on hand-built cases; the starting gradient equals hint_learned.quantities' on one table; the swap test
    on hand-set heads (an unconditional favorite loses 0, the ideal conditional one loses each reference); the choice
    of L and H (a pair, the tie-break, the limitation, one cutoff, none)."""
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.retention_data import FIRST_NODE
    # the codes against walk_check on oracle and corrupted decodes
    trees = hd.episode_set(6, 12, 160, 8, "deterministic")
    rng = np.random.default_rng(0)
    from looped_lm.extrap import hint_forest as hf
    for i in range(12):
        st = hf.structure(hf.pilot_prompt(trees["tok"][i:i + 1])[0].tolist())
        x = int(trees["x"][i])
        A, B, A1, A2, B1, B2 = trees["nodes"][i].tolist()
        lab = {"X": x, "A": A, "B": B, "A1": A1, "A2": A2, "B1": B1, "B2": B2, "Bs": {B1, B2}}
        cands = [[x, A, A2, A2, A2], [x, A, A1, A1, A1], [x, B, B2, B2, B2], [x, B, B1, B1, B1], [x, A, A2, A1, A1],
                 [x, B, A1, A1, A1], [A, A, A2, A2, A2], [x, x, A, A2, A2]]
        pool = [x, A, B, A1, A2, B1, B2]
        cands += [[x] + [int(rng.choice(pool)) for _ in range(4)] for _ in range(20)]
        code, atx = hs.ext_codes(np.array([cands]), trees["x"][i:i + 1], trees["nodes"][i:i + 1])
        for j, c in enumerate(cands):
            w = hw.walk_check(c, x, st)
            cl = hw.classify(c, lab, st)
            want = {"keep": hs.KEEP, "revise": hs.REVISE}.get(cl, hs.WRONG if w["valid"] and w["path"] == [x, A, A1]
                                                             else hs.INVALID)
            assert int(code[0, j]) == want, (c, cl, w)
            assert int(atx[0, j]) == (hs.AT_A if c[0] == x and c[1] == A else hs.AT_B if c[0] == x and c[1] == B
                                      else hs.AT_OTHER)
    # the two tables average to the tie rule's expected success; cutoff 0: both greedy (step 4's table)
    N = 50
    g = torch.as_tensor(rng.integers(0, 4, (N, 49)), dtype=torch.int8)
    f = torch.as_tensor(rng.integers(0, 4, (N, 49)), dtype=torch.int8)
    S = _stoch_S(g, f, rng.uniform(0.5, 1.0, (N, 49)), rng.integers(0, 2, (N, 49)).astype(bool))
    step4 = hl.tables7(torch.where(g == hs.WRONG, torch.zeros_like(g), g))
    for c in (0.0,) + hs.CUTOFFS:
        T0, T1 = hs.rule_tables(S, c)
        fires = (S["share"] < c)[..., None].float()
        coin = (1 - fires) * hl._onehot(g) + fires * (hl._onehot(g) + hl._onehot(f)) / 2
        assert torch.allclose((T0 + T1) / 2, coin.reshape(N, 7, 7, 4))
        if c == 0.0:
            assert torch.equal(T0, step4) and torch.equal(T1, step4)
    # J_new = J_old = step 4's J with equal tables
    lp = torch.randn(N, 2, 7).log_softmax(-1)
    tm = hp.target_mask("main", torch.rand(N) < 0.5)
    J4, ok4 = hl.objective(lp, step4, tm)
    for o in ("old", "new"):
        J, ok = hs.objective_two(lp, step4, step4, tm, o)
        assert torch.equal(ok, ok4) and torch.allclose(J[ok], J4[ok], atol=1e-5)
    T0, T1 = hs.rule_tables(S, 0.9)
    Jo, oko = hs.objective_two(lp, T0, T1, tm, "old")
    Jn, _ = hs.objective_two(lp, T0, T1, tm, "new")
    assert bool((Jn[oko] <= Jo[oko] + 1e-6).all())
    # G, S, rescues, reversals, at X, the collision cost, the invalid walks on hand cases (4 trees, cutoff 0.8)
    e1, a1, ea, aa = hs.pid(hd.EMPTY, hd.A1), hs.pid(hd.A, hd.A1), hs.pid(hd.EMPTY, hd.A), hs.pid(hd.A, hd.A)
    g = torch.zeros(4, 49, dtype=torch.int8)
    f = torch.zeros(4, 49, dtype=torch.int8)
    share = torch.ones(4, 49)
    low = torch.ones(4, 49, dtype=torch.bool)
    gx = torch.full((4, 49), hs.AT_A, dtype=torch.int8)
    fx = torch.full((4, 49), hs.AT_B, dtype=torch.int8)
    # tree 0: avoid-only keeps under one outcome (the leader, the lower ID), favor A keeps under both: in S, a rescue
    g[0, e1], f[0, e1], share[0, e1] = hs.KEEP, hs.REVISE, 0.6
    g[0, a1] = hs.KEEP
    # tree 1: avoid-only fails under both (greedy chose B), favor A keeps: two rescues, decided at X
    g[1, e1], gx[1, e1] = hs.REVISE, hs.AT_B
    g[1, a1] = hs.KEEP
    # tree 2: both keep, no coin; tree 3: avoid-only keeps, favor A goes invalid under the forced outcome (a reversal,
    # at X: the forced walk left at X), and the coin fires
    g[2, e1], g[2, a1] = hs.KEEP, hs.KEEP
    g[3, e1], g[3, a1], f[3, a1], share[3, a1], low[3, a1] = hs.KEEP, hs.KEEP, hs.INVALID, 0.7, False
    fx[3, a1] = hs.AT_OTHER
    for t in range(4):
        g[t, ea], g[t, aa] = hs.REVISE, hs.REVISE
    g[3, aa], f[3, aa], share[3, aa], low[3, aa] = hs.REVISE, hs.WRONG, 0.75, True
    S = {**_stoch_S(g, f, share, low, gx, fx), "valid": torch.ones(4, dtype=torch.bool), "nodes": trees["nodes"][:4]}
    p0 = hs.precheck_at(S, 0.0)
    p = hs.precheck_at(S, 0.8, p0["invalid"])
    # rows: (empty, A1) keeps on trees 0, 2, 3 under both outcomes at greedy; at 0.8 tree 0's high table (the runner-up)
    # revises: 2.5 / 4; (A, A1): trees 0, 1, 2 keep, tree 3 keeps in one table: 3.5 / 4
    assert abs(p0["rows"]["empty_A1"] - 0.75) < 1e-9 and abs(p["rows"]["empty_A1"] - 2.5 / 4) < 1e-9
    assert abs(p["rows"]["A_A1"] - 3.5 / 4) < 1e-9 and abs(p["G"] - 1.0 / 4) < 1e-9
    # rescues: tree 0 high (1), tree 1 both (2) = 3 of 8; reversals: tree 3, one table = 1 of 8
    assert abs(p["rescues"] - 3 / 8) < 1e-9 and abs(p["reversals"] - 1 / 8) < 1e-9
    # at X: tree 1's two rescues (AT_B against AT_A), tree 0's (the runner-up's AT_B), tree 3's reversal (AT_OTHER)
    assert abs(p["rescues_at_X"] - 3 / 8) < 1e-9 and abs(p["reversals_at_X"] - 1 / 8) < 1e-9
    assert abs(p["S"] - 1 / 4) < 1e-9 and p0["S"] == 0.0
    # the collision cost: (A, A) on tree 3 goes WRONG under the high table (the leader is the lower ID): 1 - 1/8
    assert abs(p["collision"] - 1 / 8) < 1e-9 and abs(p0["collision"]) < 1e-12
    assert abs(p["invalid"]["A_A1"] - 1 / 8) < 1e-9 and abs(p["rise"]["A_A1"] - 1 / 8) < 1e-9
    assert p["fires"]["empty_A1"] == 0.25 and p["fires"]["A_A1"] == 0.25
    # the post-hoc check: no single pair best under both tables. Tree 0: pair 1 keeps in the low table and revises in
    # the high one, pair 2 keeps only in the low one, pair 3 only in the high one (matched: no common best pair;
    # mismatched: the low table has no successful pair, so every pair is at its max); tree 1: pair 1 keeps in both;
    # tree 2: an invalid first walk, not counted. The rule policy ((A, A1) on a match, (empty, A) = pair 1 on a
    # mismatch): matched, tree 0 misses (its pair keeps in neither table), tree 1 reaches both maxima; mismatched,
    # both reach them (tree 0: pair 1 revises in the high table, the low one has no successful pair; tree 1: none)
    go, fo = torch.zeros(3, 49, dtype=torch.int8), torch.zeros(3, 49, dtype=torch.int8)
    sh, lo = torch.ones(3, 49), torch.zeros(3, 49, dtype=torch.bool)
    go[0, 1], fo[0, 1], sh[0, 1], lo[0, 1] = hs.KEEP, hs.REVISE, 0.7, True
    fo[0, 2], sh[0, 2], lo[0, 2] = hs.KEEP, 0.7, False
    fo[0, 3], sh[0, 3], lo[0, 3] = hs.KEEP, 0.7, True
    go[1, 1], go[1, hs.pid(hd.A, hd.A1)] = hs.KEEP, hs.KEEP
    go[2], fo[2], sh[2] = go[0], fo[0], sh[0]
    So = {**_stoch_S(go, fo, sh, lo), "valid": torch.tensor([True, True, False])}
    o0, o8 = hs.no_common_optimum(So, 0.0), hs.no_common_optimum(So, 0.8)
    assert o0["n"] == 2 and o0["match"]["share"] == 0.0 and o0["mismatch"]["share"] == 0.0
    assert o0["match"]["rule"] == 0.5 and o0["mismatch"]["rule"] == 1.0
    assert o8["match"] == {"share": 0.5, "in_loss": 1.0, "share_in_loss": 0.5, "rule": 0.5, "rule_misses": 1}
    assert o8["mismatch"] == {"share": 0.0, "in_loss": 0.0, "share_in_loss": 0.0, "rule": 1.0, "rule_misses": 0}
    # the starting gradient on one table equals hint_learned.quantities' grad (both slots uniform over 2,049 entries)
    N = 40
    codes = torch.as_tensor(rng.choice([0, 1, 2], (N, 49), p=[0.3, 0.4, 0.3]), dtype=torch.int8)
    codes[:, hs.pid(hd.A, hd.A1)] = hs.KEEP
    codes[:, hs.pid(hd.EMPTY, hd.A)] = hs.REVISE
    nodes = trees["nodes"][:12].repeat(4, 1)[:N]
    T = hl.tables7(codes)
    gr = hs.gradients(nodes, [T, T])
    logits = torch.zeros(N, 2, 2049, dtype=torch.float64)
    lp = hp.collapse(logits, nodes)
    q = hl.quantities(lp[:, None].expand(-1, 4, -1, -1), T)
    m = torch.tensor([r == a for r, a in hp.CONDS])
    assert abs(gr["old"]["match"] - float(q["grad"][:, m].mean())) < 1e-9
    assert abs(gr["old"]["mismatch"] - float(q["grad"][:, ~m].mean())) < 1e-9
    assert all(abs(gr["old"][k] - gr["new"][k]) < 1e-12 for k in ("match", "mismatch", "mix"))
    # the swap test: an unconditional favorite loses 0; the ideal conditional head loses each reference
    S = {**_stoch_S(torch.as_tensor(rng.integers(0, 4, (N, 49))), torch.as_tensor(rng.integers(0, 4, (N, 49))),
                    rng.uniform(0.5, 1.0, (N, 49)), rng.integers(0, 2, (N, 49)).astype(bool))}
    Ts = [t.double() for t in hs.rule_tables(S, 0.9)]
    vis = torch.ones(N, dtype=torch.bool)
    oh = lambda c: torch.nn.functional.one_hot(torch.tensor(c), 7).double()  # noqa: E731
    P = torch.zeros(N, 4, 2, 7, dtype=torch.float64)
    for c, mt in enumerate(hfv_match()):
        P[:, c, 0] = oh(hd.A) if mt else oh(hd.EMPTY)
        P[:, c, 1] = oh(hd.A1) if mt else oh(hd.A)
    sw = hs.swap_test(P, Ts, vis)
    assert abs(sw["loss"]["match"] - sw["reference"]["match"]) < 1e-12
    assert abs(sw["loss"]["mismatch"] - sw["reference"]["mismatch"]) < 1e-12
    rw = hs.rows_of(Ts, vis)
    assert sw["reference"] == {"match": rw["G"], "mismatch": rw["collision"]}
    P2 = P.clone()
    P2[:, :, 0] = torch.softmax(torch.randn(N, 1, 7, dtype=torch.float64), -1)
    sw2 = hs.swap_test(P2, Ts, vis)
    assert abs(sw2["loss"]["match"]) < 1e-12 and abs(sw2["loss"]["mismatch"]) < 1e-12
    # rule_scores on the ideal head: the drop on matched retries is G under the rule (the disfavorite on A1 there)
    sc = hs.rule_scores(P, P.argmax(-1), P.argmax(-1), Ts, vis, 0)
    assert abs(sc["drop_match"] - rw["G"]) < 1e-12 and abs(sc["rescues"] - sc["reversals"] - rw["G"]) < 1e-12
    # the choice of L and H
    def pc(vals):
        return {"rows": [{"cutoff": 0.0}] + [{"cutoff": c, "eligible": c in vals, "G": vals.get(c, (0, 0))[0],
                                              "S": vals.get(c, (0, 0))[1]} for c in hs.CUTOFFS]}
    a = pc({0.8: (0.10, 0.02), 0.9: (0.14, 0.06), 0.95: (0.16, 0.07)})
    b = pc({0.8: (0.11, 0.03), 0.9: (0.15, 0.08), 0.95: (0.17, 0.09)})
    ch = hs.choose({0: a, 1: b})
    assert ch["case"] == "pair" and (ch["L"], ch["H"]) == (0.8, 0.95) and not ch["limitation"]
    assert abs(ch["smallest"] - 0.05) < 1e-9
    # a tie on the smallest increase: the larger sum
    a = pc({0.8: (0.10, 0.00), 0.9: (0.13, 0.03), 0.95: (0.16, 0.03)})
    b = pc({0.8: (0.10, 0.00), 0.9: (0.13, 0.03), 0.95: (0.13, 0.03)})
    ch = hs.choose({0: a, 1: b})
    assert (ch["L"], ch["H"]) == (0.8, 0.95) and ch["limitation"] is False
    a = pc({0.9: (0.11, 0.01), 0.95: (0.12, 0.015)})
    ch = hs.choose({0: a, 1: a})
    assert ch["case"] == "pair" and ch["limitation"]
    assert hs.choose({0: pc({0.9: (0.1, 0)}), 1: pc({0.9: (0.1, 0), 0.95: (0.1, 0)})})["case"] == "single"
    assert hs.choose({0: pc({0.9: (0.1, 0)}), 1: pc({0.95: (0.1, 0)})})["case"] == "stop"


def hfv_match():
    from looped_lm.extrap import hint_favorite as hfv
    return hfv.MATCH


def _oracle_stoch(share_of):
    """hint_walker.greedy_walks replaced by the oracle walk with the stochastic walker's options: the two most probable
    outputs at X (the oracle's choice and X's other child, the leader's share share_of(x, f, d)) and the partial teacher
    (the walk continues from the forced node by the oracle; the decode at X stays the own choice)."""
    from looped_lm.extrap import hint_forest as hf

    def go(model, prompt, queries, n, iso, amp, bs, dev, p_at=None, top2_at=None, teacher=None):
        N, Q = queries.shape[:2]
        dec = np.zeros((N, Q, n), dtype=np.int64)
        tk = np.zeros((N, Q, 2), dtype=np.int64)
        pr = np.zeros((N, Q, 2), dtype=np.float32)
        for i in range(N):
            st = hf.structure(prompt[i].tolist())
            for q in range(Q):
                s, f, d = (int(v) for v in queries[i, q])
                w = _oracle_walk(st, s, f, d, n)
                if teacher is not None and int(teacher[i, q, 1]) >= 0:
                    c = int(teacher[i, q, 1])
                    rest = _oracle_walk(st, c, f, d, n - 1) if (c in st["kids"] or c in st["leaves"]) else [c] * (n - 1)
                    w = w[:2] + rest[1:]
                dec[i, q] = w
                other = [c for c in st["kids"].get(s, []) if c != w[1]]
                tk[i, q] = (w[1], other[0] if other else w[1] + 1)
                sh = share_of(s, f, d)
                pr[i, q] = (sh * 0.9, (1 - sh) * 0.9)
        if p_at is not None:
            return dec, np.zeros((N, Q, 2049))
        return (dec, (tk, pr)) if top2_at is not None else dec
    return go


def _share(s, f, d):
    return 0.55 + 0.4 * (((s * 31 + f * 17 + d * 7) % 11) / 10)


def test_hint_stoch_runs():
    """Tiny runs of the stochastic walker (hint_stoch.py) with the oracle walker: the partial teacher on the real tiny
    walker (all -1 is greedy, forcing the own choice is greedy, top2's first is the argmax); the pool's step-4 fields
    equal step 4's pool (the reproduction check exact) and the set tables the live ones; the pre-check's rows; one
    training job (32 head sets: names, the cutoffs, the greedy shared cells equal step 4's head sets trained on the same
    pool, the cells of an arm equal at step 0, the evaluation under three rules, the probes); an interrupted run resumed
    equals an uninterrupted one; refusals; the reports; compare on hand-set results (the criterion, predictions 1-5,
    the readings, L against H)."""
    import contextlib
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_forest as hf
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention_data import collate
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        # the partial teacher on the real tiny walker
        wm, n, iso, t, data, _ = hl.load_hint_walker(hwd, "cpu")
        tr = hd.episode_set(6, 4, t["edges"], data.num_targets, "deterministic")
        prompt = hf.pilot_prompt(tr["tok"])
        qs = torch.stack([torch.stack([tr["x"], torch.full_like(tr["x"], hf.HINT_EMPTY), tr["nodes"][:, c]], -1)
                          for c in range(3)], 1)
        dec = hw.greedy_walks(wm, prompt, qs, n, iso, False, 2, "cpu")
        dec2, (tk, pr) = hw.greedy_walks(wm, prompt, qs, n, iso, False, 2, "cpu", top2_at=1)
        assert np.array_equal(dec, dec2) and np.array_equal(tk[..., 0], dec[..., 1]) and (pr[..., 0] >= pr[..., 1]).all()
        none = torch.full((*qs.shape[:2], n - 1), -1)
        assert np.array_equal(hw.greedy_walks(wm, prompt, qs, n, iso, False, 2, "cpu", teacher=none), dec)
        own = none.clone()
        own[..., 1] = torch.as_tensor(dec[..., 1])
        assert np.array_equal(hw.greedy_walks(wm, prompt, qs, n, iso, False, 2, "cpu", teacher=own), dec)
        full = torch.as_tensor(dec[..., 1:])
        assert np.array_equal(hw.greedy_walks(wm, prompt, qs, n, iso, False, 2, "cpu", teacher=full), dec)
        fake = _oracle_stoch(_share)
        with um.patch.object(hw, "greedy_walks", fake), um.patch.object(hpr, "greedy_walks", fake), \
                contextlib.redirect_stdout(out):
            hl.build_pool(hl.LearnedConfig(mode="pool", hint_walker=hwd, seed=0, out_dir=d, run_name="pool",
                                           pool_size=32, pool_bs=8, num_workers=0, device="cpu", require_gpu="",
                                           walker_bs=4))
            pk = dict(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "pool"),
                      run_fmt="spool_s{s}", out_dir=d, pool_size=32, pool_bs=8, check_trees=8, score_trees=8,
                      calib_trees=8, num_workers=0, device="cpu", walker_bs=4)
            res = hs.build_pools(hs.PoolConfig(**pk))[0]
            assert hs.build_pools(hs.PoolConfig(**pk))[0] == res
            sp = os.path.join(d, "spool_s0")
            rep = res["reproduction"]
            assert rep["available"] and rep["exact"] and rep["differences"] == 0
            assert len(res["precheck"]["rows"]) == 1 + len(hs.CUTOFFS) and res["precheck"]["rows"][0]["cutoff"] == 0.0
            assert all(isinstance(r["eligible"], bool) for r in res["precheck"]["rows"][1:])
            # the set tables equal the live ones; the shares the fake's
            S = torch.load(os.path.join(sp, "sets.pt"), weights_only=False)
            st = hd.episode_set(hp.SCORE_SEED, 8, t["edges"], data.num_targets, "deterministic")
            live = hs.stoch_tables(wm, st, n, iso, False, 4, "cpu")
            assert all(torch.equal(S["score"][k], live[k]) for k in hs.SET_KEYS)
            assert torch.equal(S["score"]["x"], st["x"].long()) and S["calib"]["seed"] == hs.CALIB_SEED
            v = live["valid"]
            assert bool(v.any()) and ((live["share"][v] >= 0.55 - 1e-6) & (live["share"][v] <= 0.95 + 1e-6)).all()
            P = torch.load(os.path.join(sp, "pool.pt"), weights_only=False)
            assert torch.equal(torch.where(P["g_ext"] == hs.WRONG, torch.zeros_like(P["g_ext"]), P["g_ext"]),
                               P["codes"].to(P["g_ext"].dtype))
            assert bool((P["f_ext"] != P["g_ext"]).any())
            # the post-hoc check on the pool run: greedy has a common best pair everywhere; written and read back
            oc = hs.optimum_check([sp], "0.90,0.99")[sp]
            assert oc["cutoffs"] == [0.0, 0.9, 0.99] and oc["seed"] == 0
            assert all(oc["sets"][k][0][c]["share"] == 0.0 for k in ("score", "pool") for c in ("match", "mismatch"))
            assert oc["sets"]["score"][1] == hs.no_common_optimum(S["score"], 0.9)
            assert oc["sets"]["pool"][2] == hs.no_common_optimum(P, 0.99)
            assert hs.optimum_check([sp], "0.90,0.99")[sp] == oc
            # a file written before the rule policy's count is recomputed
            op = os.path.join(sp, "optimum.json")
            old = json.loads(json.dumps(oc))
            for xs in old["sets"].values():
                for x in xs:
                    for k in ("match", "mismatch"):
                        del x[k]["rule"], x[k]["rule_misses"]
            with open(op, "w") as f:
                json.dump(old, f)
            assert hs.optimum_check([sp], "0.90,0.99")[sp] == oc
            kw = dict(walker=wd, c1=c1p, out_dir=d, seed=0, steps=4, batch_size=8, first_check=1, check_interval=2,
                      probe_interval=2, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                      walker_step=5, eval_bs=4)
            s4 = hl.train(hl.LearnedConfig(run_name="s4", hint_walker=hwd, pool=os.path.join(d, "pool"), check_trees=8,
                                           score_trees=8, require_gpu="", walker_bs=4, **kw))
            sk = dict(pool=sp, cutoffs="0.7,0.9", **kw)
            r = hs.train(hs.StochConfig(run_name="s", **sk))
            assert hs.train(hs.StochConfig(run_name="cut", **sk), stop_after=2) == {"interrupted_at": 2}
            again = hs.train(hs.StochConfig(run_name="cut", **sk))
            # the cells of an arm are equal at step 0
            model, tt, dt, nn_, _ = load_walker(wd, "cpu", 5)
            c1 = hp.load_c1(c1p, model, wd, "cpu", hp.C1_STEPS)
            E = hp.name_embeddings(model)
            idx = hl.pool_indices(0, 32, 8, 0)
            b0 = collate([hd.episode("train", 0, int(i), tt["edges"], dt.num_targets, policy="deterministic",
                                     failure_only=True) for i in idx])
            b0 = hl.relabel(b0, P["nodes"][idx], P["valid"][idx])
            f0 = hp.frozen_features(model, c1, b0, nn_, isolation(tt), dt.num_targets, False, E, conds=False)
            HS = hs.headsets(("L", "H"))
            from looped_lm.extrap import hint_merge as hm
            heads = {k: (hp.HintHeads(model.config.width) if k[2] == "shared" else hm.TwinHintHeads(model.config.width))
                     for k in HS}
            hs.initialize(heads, 0, model.config.width, f0, "cpu")
            for k in HS:
                ref = next(j for j in HS if j[:3] == k[:3])
                o1, hs_ = hp.headset_input(f0, k[0], k[1], "r", "a")
                assert torch.allclose(hl.class_lp(heads[k], o1, hs_, E, b0, False)[1],
                                      hl.class_lp(heads[ref], o1, hs_, E, b0, False)[1], atol=1e-6)
            hs.report([os.path.join(d, "s")])
            hs.precheck_report([sp])
        a = torch.load(os.path.join(d, "s", "ckpt_latest.pt"), weights_only=False)
        b = torch.load(os.path.join(d, "s4", "ckpt_latest.pt"), weights_only=False)
        # the greedy shared cells are step 4's head sets trained on the same pool
        for v in ("oracle", "c1"):
            x, y = a["heads"][f"{v}_main_shared_greedy"], b["heads"][f"{v}_main"]
            assert set(x) == set(y) and all(torch.equal(x[p], y[p]) for p in y), v
            assert not torch.equal(a["heads"][f"{v}_main_shared_new_H"]["w_f.weight"], x["w_f.weight"])
        assert abs(r["eval"]["oracle_main_shared_greedy"]["greedy"]["expected"]["overall"]
                   - s4["score"]["oracle_main"]["expected_all"]["overall"]) < 1e-9
        # resume equals uninterrupted
        c = torch.load(os.path.join(d, "cut", "ckpt_latest.pt"), weights_only=False)
        assert all(torch.allclose(c["heads"][k][p], a["heads"][k][p]) for k in a["heads"] for p in a["heads"][k])
        assert again["eval"]["c1_main_indep_new_L"] == r["eval"]["c1_main_indep_new_L"]
        # the run's content
        names = [hs.hs_name(k) for k in hs.headsets(("L", "H"))]
        assert len(names) == 32 and set(r["eval"]) == set(names) and r["cutoffs"] == {"L": 0.7, "H": 0.9}
        assert all(set(x) == {"greedy", "L", "H"} for x in r["eval"].values())
        assert set(r["probes_final"]) == {nm for nm in names if "_main_" in nm} and len(r["probes_final"]) == 20
        assert set(r["probes_final"]["oracle_main_indep_new_H"]) == {"favorite", "disfavorite"}
        assert [x["step"] for x in r["checks"]] == [0, 1, 2, 4] and [x["step"] for x in r["probe_checks"]] == [0, 2, 4]
        assert set(r["rows"]) == {"greedy", "L", "H"} and r["rows"]["greedy"]["S"] == 0.0
        conf = json.load(open(os.path.join(d, "s", "config.json")))
        assert conf["device"] == "cpu" and len(conf["wf_scale"]) == 8 and conf["cutoffs"] == {"L": 0.7, "H": 0.9}
        txt = out.getvalue()
        assert "Reproduction against step 4's pool: 0 trees differ" in txt and "The criterion" in txt
        # refusals
        for bad in (dict(cutoffs=""), dict(cutoffs="0.9,0.7"), dict(cutoffs="0.4"), dict(cutoffs="0.7,0.8,0.9"),
                    dict(replicate=3), dict(pool="")):
            try:
                hs.StochConfig(run_name="x", **{**sk, **bad}).validate()
                raise AssertionError(bad)
            except ValueError:
                pass
        try:
            hs.PoolConfig(**{**pk, "calib_seed": hp.SCORE_SEED}).validate()
            raise AssertionError("calib seed")
        except ValueError:
            pass
    # compare on hand-set results
    def fake(seed, rep, learned=(), match=None, swap=None):
        G = {"greedy": 0.02, "L": 0.10, "H": 0.14}
        ev = {}
        for k in hs.headsets(("L", "H")):
            nm = hs.hs_name(k)
            ev[nm] = {}
            for q in ("greedy", "L", "H"):
                ok = nm in learned and q == k[4]
                mt = (match or {}).get((nm, q), (0.60, 0.55))
                ev[nm][q] = {"expected": {"overall": 0.72 if ok else 0.65, "match": mt[0]}, "fav_off": {"match": mt[1]},
                             "drop_match": G[q] if ok else 0.0,
                             "swap": {"loss": {"match": 0.0, "mismatch": (swap or {}).get((nm, q), 0.0)},
                                      "reference": {"match": G[q], "mismatch": 0.04}}}
        return {"run": f"s{seed}r{rep}", "seed": seed, "replicate": rep, "device": "cpu", "cutoffs": {"L": 0.8, "H": 0.95},
                "eval": ev, "rows": {q: {"G": x} for q, x in G.items()}}
    good = [f"{v}_main_{k}_new_H" for v, k in (("oracle", "indep"), ("c1", "indep"), ("oracle", "shared"))]
    tr = {}
    for v in ("oracle", "c1"):
        tr[(f"{v}_main_indep_new_H", "greedy")] = (0.62, 0.55)
    sw = {("oracle_main_shared_new_H", "H"): 0.03}
    runs = [fake(w, i, learned=good if i < 2 else (), match=tr, swap=sw) for w in (0, 1) for i in range(3)]
    pre = {w: {"rows": [{"cutoff": 0.0}] + [{"cutoff": c, "eligible": c in (0.8, 0.95), "G": 0.1, "S": 0.0}
                                            for c in hs.CUTOFFS]} for w in (0, 1)}
    cm = hs.compare(runs, pre)
    P = cm["predictions"]
    assert P["1_precheck"]["met"] and P["2_learnable_new_H"]["met"] and P["3_old_never"]["met"]
    assert P["4_transfer"]["met"] and P["5_conditioning"]["met"]
    assert cm["criterion"]["s0 oracle_main_indep_new_H"]["count"] == 2 and cm["criterion"]["s0 oracle_main_indep_new_H"]["learned"]
    assert not cm["criterion"]["s1 c1_main_shared_new_H"]["learned"]
    assert cm["readings"]["s0 oracle indep H"] == hs.READINGS[(False, True)]
    assert cm["readings"]["s1 c1 shared H"] == hs.READINGS[(False, False)]
    assert cm["L_against_H"]["s0 oracle indep new"] == hs.L_AGAINST_H[(False, True)]
    # each prediction missing
    runs = [fake(w, i, learned=(good + ["c1_main_shared_old_L"]) if i < 2 else (), match=None,
                 swap={("oracle_main_shared_new_H", "H"): 0.01}) for w in (0, 1) for i in range(3)]
    pre[1]["rows"][4]["eligible"] = False
    cm = hs.compare(runs, pre)
    P = cm["predictions"]
    assert P["1_precheck"]["met"] is False and P["3_old_never"]["met"] is False
    assert P["4_transfer"]["met"] is False and P["5_conditioning"]["met"] is False
    assert cm["readings"]["s0 c1 shared L"] == hs.READINGS[(True, False)]
    runs = [fake(w, i, learned=good[:2] if i < 2 else ()) for w in (0, 1) for i in range(3)]
    assert hs.compare(runs)["predictions"]["2_learnable_new_H"]["met"] is False
    assert hs.compare(runs)["predictions"]["1_precheck"]["met"] is None



def test_hint_own_parts():
    """The own-states step's parts (hint_own.py): the AUC (ties a half) and the binary probe on separable data; the
    ridge R^2 on a linear target and on noise; the own record keyed as frozen_features keys the stage A one; the
    coin split and the mass against the leader share on hand-set heads; the gate; compare on hand-set results (the
    criterion with the margins, predictions 1-4, the readings)."""
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_own as ho
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap.retention_data import FIRST_NODE
    # the AUC: ties count a half; a separable probe scores 1, a reversed score 0
    assert ho.auc(torch.tensor([1.0, 1.0, 0.0]), torch.tensor([1, 0, 0])) == 0.75
    assert ho.auc(torch.tensor([0.0, 1.0]), torch.tensor([1, 0])) == 0.0
    assert ho.auc(torch.tensor([0.0, 1.0]), torch.tensor([1, 1])) is None
    g = torch.Generator().manual_seed(0)
    N = 200
    y = torch.arange(N) % 3 == 0
    x = torch.randn(N, 5, generator=g)
    x[:, 2] += 12 * y.double()
    groups = torch.arange(N) // 2
    assert ho.logistic_auc(x, y, groups) == 1.0
    assert ho.logistic_auc(x, torch.zeros(N, dtype=torch.bool), groups) is None
    # the R^2: a linear target about 1, noise at most about 0
    t = x @ torch.tensor([1.0, -2.0, 0.5, 0.0, 3.0]) + 0.7
    assert ho.ridge_r2(x, t, groups) > 0.999
    assert ho.ridge_r2(x, torch.randn(N, generator=g), groups) < 0.05
    # the own record keyed as frozen_features keys: h1 + rms(h1) unit(E(type a)), both types with conds
    W = 8
    E = torch.randn(30, W, generator=g)
    B = 5
    own = torch.randn(B, 3, W, generator=g)
    bt = {"types": FIRST_NODE + torch.randint(0, 30, (B, 2), generator=g), "a": torch.randint(0, 2, (B,), generator=g)}
    fe = {"o1": {"x": 1}, "rec": {None: None}, "visited": torch.ones(B, dtype=torch.bool)}
    f = ho.own_features(fe, own, bt, E, conds=False)
    k = E[bt["types"][torch.arange(B), bt["a"]] - FIRST_NODE]
    assert torch.equal(f["rec"][None], own) and torch.equal(f["rec"]["a"], hp.key_entry1(own, k))
    assert f["o1"] is fe["o1"] and f["visited"] is fe["visited"] and fe["rec"] == {None: None}
    fc = ho.own_features(fe, own, bt, E, conds=True)
    assert set(fc["rec"]) == {None, 0, 1}
    assert torch.equal(fc["rec"][1], hp.key_entry1(own, E[bt["types"][:, 1] - FIRST_NODE]))
    assert torch.equal(fc["rec"][0][:, 1:], own[:, 1:])
    # the coin split: 5 trees, tree 4 not visited; the favorite's mass on A on the matched conditions (0 and 3)
    P = torch.zeros(5, 4, 2, 7, dtype=torch.float64)
    mass = [(0.8, 0.6), (0.5, 0.5), (0.1, 0.3), (0.0, 0.2), (1.0, 1.0)]
    for i, (m0, m3) in enumerate(mass):
        P[i, 0, 0, hd.A], P[i, 3, 0, hd.A] = m0, m3
        P[i, 1, 0, hd.A] = P[i, 2, 0, hd.A] = 0.9                 # mismatched conditions: not counted
    vis = torch.tensor([True, True, True, True, False])
    coin = torch.tensor([True, True, False, False, True])
    c = ho.coin_split(P, vis, coin)
    assert abs(c["fires"] - 0.6) < 1e-12 and abs(c["calm"] - 0.15) < 1e-12 and abs(c["difference"] - 0.45) < 1e-12
    assert (c["n_fires"], c["n_calm"]) == (2, 2)
    c = ho.coin_split(P, vis, torch.zeros(5, dtype=torch.bool))
    assert c["fires"] is None and c["difference"] is None and c["n_calm"] == 4
    sm = ho.share_mass(P, vis, torch.tensor([0.6, 0.7, 0.8, 0.9, 0.5]))
    assert [b["n"] for b in sm["bins"]] == [1, 1, 1, 1] and abs(sm["bins"][0]["mass"] - 0.7) < 1e-12
    assert sm["r"] < -0.9
    # the gate
    pk = lambda a, b: {"match": a, "mismatch": b}  # noqa: E731
    src = lambda a, a1, auc: {"A_h1": pk(*a), "A1_h2": pk(*a1), "A1_h3": pk(0.5, 0.5), "coin_auc": auc}  # noqa: E731
    g_ = ho.gate_of({"sources": {"own": src((0.95, 0.91), (0.95, 0.92), 0.75), "stageA": src((1, 1), (1, 1), 0.55)}})
    assert g_ == {"passes": True, "secondary": True, "p1_A1": True, "p1_auc_stageA": True}
    g_ = ho.gate_of({"sources": {"own": src((0.95, 0.89), (0.95, 0.85), None), "stageA": src((1, 1), (1, 1), 0.65)}})
    assert g_ == {"passes": False, "secondary": False, "p1_A1": False, "p1_auc_stageA": False}

    # compare on hand-set results
    def fake(seed, rep, learned=(), near=(), coin=None, dev="L40S"):
        ev, cn = {}, {}
        for k in ho.headsets():
            nm = ho.hs_name(k)
            ok = nm in learned
            ov = (0.702 if nm in near else 0.72) if ok else 0.65
            ev[nm] = {q: {"expected": {"overall": ov, "match": 0.6, "mismatch": 0.6}, "drop_match": 0.07 if ok else 0.0}
                      for q in ("H", "greedy")}
            cn[nm] = {"difference": (coin or {}).get(nm, 0.0)}
        return {"run": f"o{seed}r{rep}", "seed": seed, "replicate": rep, "device": dev, "eval": ev, "coin": cn,
                "rows": {"H": {"G": 0.12}}, "step5_run": f"x/s5_s{seed}_r{rep}"}
    cells = [(v, k) for (v, k), w in ho.EXPECTED.items() if w]
    learned = [ho.hs_name((rec, v, "main", k)) for rec in ho.RECORDS for v, k in cells]
    coin = {ho.hs_name(("own", v, "main", k)): 0.15 for v, k in cells}
    runs = [fake(w, i, learned if i < 2 else (), near=["own_c1_main_indep"] if (w, i) == (0, 1) else (), coin=coin)
            for w in (0, 1) for i in range(3)]
    gate = {"passes": True, "secondary": True, "p1_A1": True, "p1_auc_stageA": True}
    rec = {w: {"precheck": {"gate": dict(gate)}} for w in (0, 1)}

    def s5(r, shift=0.0, dev="L40S"):
        ev = {}
        for k in ho.headsets():
            if k[0] == "stageA":
                e = json.loads(json.dumps(r["eval"][ho.hs_name(k)]))
                e["H"]["expected"]["overall"] += shift
                ev[ho.step5_name(k)] = e
        return {"run": f"s5_s{r['seed']}_r{r['replicate']}", "device": dev, "eval": ev}
    step5 = {f"s5_s{r['seed']}_r{r['replicate']}": s5(r) for r in runs}
    cm = ho.compare(runs, rec, step5)
    P = cm["predictions"]
    assert P["1_precheck"]["met"] and P["2_parity"]["met"] and P["3_step5"]["met"] and P["4_secondary"]["met"]
    x = cm["criterion"]["s0 own_c1_main_indep"]
    assert x["count"] == 2 and x["learned"] and [m["near"] for m in x["margins"]] == [False, True, False]
    assert P["2_parity"]["cells"]["s0 c1 indep"]["near_replicates"] == [1]
    assert P["2_parity"]["cells"]["s1 c1 indep"]["near_replicates"] == []
    assert P["2_parity"]["cells"]["s0 c1 shared"] == {"own": False, "stageA": False, "parity": True, "expected": False,
                                                       "as_expected": True, "near_replicates": []}
    assert cm["readings"]["s0 oracle indep"] == ho.READ_PARITY[(True, True)]
    assert cm["readings"]["s0 c1 shared"] == ho.READ_PARITY[(False, False)]
    assert cm["readings"]["s1 secondary"].startswith("met")
    assert all(x["same_device"] and all(y["equal"] for y in x["cells"].values()) for x in P["3_step5"]["runs"])
    # each prediction missing: own fails on s1 oracle shared; a stage A cell differs from step 5 on the same device
    # (but within 0.005 on another device holds); the stage A pairs condition on the coin; s0's AUC below the line
    lr2 = [nm for nm in learned if nm != "own_oracle_main_shared"]
    coin2 = {**coin, "stageA_oracle_main_indep": -0.06}
    runs = [fake(w, i, (learned if w == 0 else lr2) if i < 2 else (), coin=coin2) for w in (0, 1) for i in range(3)]
    step5 = {f"s5_s{r['seed']}_r{r['replicate']}": s5(r, 0.001 if r["seed"] == 0 else 0.004,
                                                      "L40S" if r["seed"] == 0 else "A100") for r in runs}
    rec[0]["precheck"]["gate"]["secondary"] = False
    cm = ho.compare(runs, rec, step5)
    P = cm["predictions"]
    assert P["1_precheck"]["met"] is False and P["2_parity"]["met"] is False and P["3_step5"]["met"] is False
    assert not P["2_parity"]["cells"]["s1 oracle shared"]["parity"]
    assert cm["readings"]["s1 oracle shared"] == ho.READ_PARITY[(False, True)]
    p3 = {x["run"]: x for x in P["3_step5"]["runs"]}
    assert not p3["o0r0"]["holds"] and p3["o1r0"]["holds"] and not p3["o1r0"]["same_device"]
    assert P["4_secondary"]["cells"]["s0 oracle indep"]["read"] is False
    assert P["4_secondary"]["cells"]["s1 oracle indep"]["stageA_holds"] is False and P["4_secondary"]["met"] is False
    assert "s1 oracle shared" not in P["4_secondary"]["cells"]
    assert cm["readings"]["s0 secondary"].startswith("not read") and cm["readings"]["s1 secondary"] == "not met"
    cm = ho.compare(runs)
    assert cm["predictions"]["1_precheck"]["met"] is None and cm["predictions"]["3_step5"]["met"] is None
    # the revised condition for the secondary read replaces the first where recorded
    rec[0]["revised"] = {"secondary": True}
    cm = ho.compare(runs, rec, step5)
    assert cm["predictions"]["4_secondary"]["cells"]["s0 oracle indep"]["read"] is True
    assert cm["predictions"]["1_precheck"]["met"] is False
    # the revision's instruments: the bilinear probe learns a rotated readout; the ridge errors equal ridge_probe's;
    # the leader's share of the two most probable outputs
    Wd, NN = 16, 400
    g = torch.Generator().manual_seed(0)
    En = torch.randn(60, Wd, generator=g)
    M = torch.linalg.qr(torch.randn(Wd, Wd, generator=g))[0]
    idx = torch.stack([torch.randperm(60, generator=g)[:7] for _ in range(NN)])
    cand = En[idx]
    Xr = (cand[:, 1] @ M) * 3 + 0.05 * torch.randn(NN, Wd, generator=g)
    grp = torch.arange(NN)
    assert ho.bilinear_probe(Xr, cand, torch.ones(NN, dtype=torch.long), grp) == 1.0
    ok_, odd = ho.ridge_correct(Xr, cand[:, 1], cand, torch.ones(NN, dtype=torch.long), grp)
    assert abs(float(ok_.double().mean()) - hp.ridge_probe(Xr, cand[:, 1], cand, torch.ones(NN, dtype=torch.long), grp)) < 1e-12
    assert int(odd.sum()) == NN // 2
    sh = ho.top2_share(torch.log(torch.tensor([[0.6, 0.2, 0.2], [0.1, 0.1, 0.8]])))
    assert torch.allclose(sh, torch.tensor([0.75, 0.8 / 0.9]))
    # the diagnostic's pool fit by minibatches reaches the rotated readout and stops by the rule; the error split
    dc = ho.DiagConfig(fit_bs=50, max_epochs=300, fit_lr=1e-2, device="cpu")
    P_, info = ho.pool_fit(lambda ix: (Xr[ix], cand[ix], ix), NN, Wd, dc, "cpu")
    acc = float((ho.ce_of(P_, Xr, cand, dc.l2)[1].argmax(-1) == 1).double().mean())
    assert acc >= 0.99 and info["stopped"] and info["epochs"] == len(info["epoch_losses"]) < 300
    assert info["epoch_losses"][-1] < info["epoch_losses"][0] and info["loss_fit"] > 0
    se = ho.split_errors(torch.tensor([True, False, False, True]), torch.tensor([True, True, False, False]))
    assert se == {"accuracy": 0.5, "error_fires": 0.5, "error_calm": 0.5, "rows_fires": 2, "rows_calm": 2}
    # the rows: a type-added h1 gives a row per observed type (a = 0 then 1) as key_entry1; a raw h1 one per tree
    h1 = torch.randn(3, Wd, generator=g)
    ty = FIRST_NODE + torch.randint(0, 60, (3, 2), generator=g)
    nd = FIRST_NODE + torch.randint(0, 60, (3, 6), generator=g)
    xx = FIRST_NODE + torch.randint(0, 60, (3,), generator=g)
    Xt, Ct, tt = ho.rows_of(h1, ty, nd, xx, En, En, True)
    assert Xt.shape == (6, Wd) and tt.tolist() == [0, 0, 1, 1, 2, 2] and torch.equal(Ct[1, 1], En[nd[0, 0] - FIRST_NODE])
    assert torch.allclose(Xt[3], hp.key_entry1(h1[:, None], En[ty[:, 1] - FIRST_NODE])[1, 0])
    Xr_, _, tr_ = ho.rows_of(h1, ty, nd, xx, En, En, False)
    assert torch.equal(Xr_, h1) and tr_.tolist() == [0, 1, 2]


def _fake_own_walks(width):
    """hint_own.own_walks replaced by the oracle's first walk (_oracle_stoch's, so the pool's first walks and shares)
    with states drawn per tree from X."""
    from looped_lm.extrap import hint_forest as hf
    go = _oracle_stoch(_share)

    def walks(wm, prompt, X, n, iso, amp, bs, dev, top_at=1):
        q0 = torch.stack([X, torch.full_like(X, hf.HINT_EMPTY), torch.full_like(X, hf.HINT_EMPTY)], -1)[:, None]
        dec, (tk, pr) = go(wm, prompt, q0, n, iso, amp, bs, dev, top2_at=top_at)
        st = torch.stack([torch.randn(3, width, generator=torch.Generator().manual_seed(int(x))) for x in X])
        return torch.as_tensor(dec[:, 0]), torch.as_tensor(tk[:, 0]), torch.as_tensor(pr[:, 0]), st
    return walks


def test_hint_own_runs():
    """Tiny runs of the own-states step (hint_own.py): on the real tiny hintable walker, the own first walk equals
    hint_walker's (decodes, the two outputs at X, labels), each kept state decodes the next output, and the record
    job's first walks and paths equal step 5's pool and sets exactly; with the oracle walker, the record job (own.pt,
    own_record.json, read back) and one training job: the stage A cells equal hint_stoch's J_new H head sets trained on
    the same pool (weights and scores), the own cells start from their pair's weights but W_f, the coin split and the
    greedy scores reported; an interrupted run resumed equals an uninterrupted one; refusals; the reports."""
    import contextlib
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_forest as hf
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_own as ho
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.frozen import walk_ids
    from looped_lm.extrap.retention_data import collate
    from looped_lm.extrap import hint_merge as hm
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        wm, n, iso, t, data, _ = hl.load_hint_walker(hwd, "cpu")
        # the own first walk on the real walker equals hint_walker's; each state decodes the next output
        tr = hd.episode_set(6, 6, t["edges"], data.num_targets, "deterministic")
        R = ho.own_record(wm, tr, n, iso, False, 4, "cpu")
        prompt, _, labels, _ = hw.first_attempt(wm, tr, n, iso, False, 4, "cpu")
        q0 = torch.stack([tr["x"], torch.full_like(tr["x"], hf.HINT_EMPTY), torch.full_like(tr["x"], hf.HINT_EMPTY)],
                         -1)[:, None]
        dec, (tk, pr) = hw.greedy_walks(wm, prompt, q0, n, iso, False, 4, "cpu", top2_at=1)
        assert np.array_equal(R["dec"].numpy(), dec[:, 0]) and R["hs"].shape == (6, 3, wm.config.width)
        assert torch.equal(R["valid"], torch.tensor([lab is not None for lab in labels]))
        assert torch.equal(R["lead"].long(), torch.as_tensor(tk[:, 0, 0]).long())
        wids = walk_ids(wm.config.vocab_size, "cpu", True)
        for j in range(3):
            assert torch.equal(wids[wm.head(R["hs"][:, j])[..., wids].argmax(-1)], torch.as_tensor(dec[:, 0, j + 1]))
        # the record job on step 5's pool built with the real walker: the first walks and paths equal exactly
        rk = dict(walker_seeds="0", hint_walker_fmt=hwd, walker_fmt=wd, walker_step=5, num_workers=0, device="cpu",
                  eval_bs=4)
        with contextlib.redirect_stdout(out):
            hs.build_pools(hs.PoolConfig(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "none"),
                                         run_fmt="rpool_s{s}", out_dir=d, pool_size=16, pool_bs=8, check_trees=8,
                                         score_trees=8, calib_trees=8, num_workers=0, device="cpu", walker_bs=4))
            rr = ho.build_records(ho.RecordConfig(pool_fmt=os.path.join(d, "rpool_s{s}"), **rk))[0]
        assert set(rr["reproduction"]) == {"pool", "score", "check"}
        assert all(x["exact"] and x["differences"] == 0 for x in rr["reproduction"].values()), rr["reproduction"]
        assert rr["iterations"] == [2, 3, 4] and rr["walker_bs"] == 4 and rr["pool_bs"] == 8
        # the oracle walker: step 5's pool, the own record, training
        fake = _oracle_stoch(_share)
        with um.patch.object(hw, "greedy_walks", fake), um.patch.object(hpr, "greedy_walks", fake), \
                um.patch.object(ho, "own_walks", _fake_own_walks(wm.config.width)), contextlib.redirect_stdout(out):
            pk = dict(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "none"),
                      run_fmt="spool_s{s}", out_dir=d, pool_size=32, pool_bs=8, check_trees=8, score_trees=8,
                      calib_trees=8, num_workers=0, device="cpu", walker_bs=4)
            hs.build_pools(hs.PoolConfig(**pk))
            sp = os.path.join(d, "spool_s0")
            rc = ho.RecordConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, **rk)
            rec = ho.build_records(rc)[0]
            assert ho.build_records(rc)[0] == rec
        assert all(x["exact"] for x in rec["reproduction"].values())
        assert all(x["share_max_diff"] == 0.0 and x["lead_differ"] == 0 for x in rec["reproduction"].values())
        pc = rec["precheck"]
        S = torch.load(os.path.join(sp, "sets.pt"), weights_only=False)
        v = S["score"]["valid"]
        assert pc["n"] == int(v.sum()) > 0 and pc["coin"]["n_fires"] == int((S["score"]["share"][v, ho.COIN_PID] < 0.9).sum())
        assert set(pc["sources"]) == {"stageA", "own"} and set(pc["gate"]) == {"passes", "secondary", "p1_A1",
                                                                                "p1_auc_stageA"}
        O = torch.load(os.path.join(sp, "own.pt"), weights_only=False)
        P = torch.load(os.path.join(sp, "pool.pt"), weights_only=False)
        assert set(O) == {"pool", "score", "check", "meta"} and O["pool"]["hs"].dtype == torch.float32
        assert torch.equal(O["pool"]["valid"], P["valid"]) and torch.equal(O["pool"]["nodes"], P["nodes"].long())
        # the revision's job: the ridge probe's accuracy equals the pre-check's; written and read back
        with contextlib.redirect_stdout(out):
            rv = ho.revise(rc)[0]
            assert ho.revise(rc)[0] == rv
            ho.revised_report([sp])
        assert rv["n"] == pc["n"] and set(rv["gate"]) == {"own", "stageA", "own_readout"}
        assert all(abs(rv["ridge_errors"][k]["accuracy"] - pc["sources"]["own"]["A_h1"][k]) < 1e-12
                   for k in ("match", "mismatch"))
        e = rv["ridge_errors"]["match"]
        assert e["rows_fires"] + e["rows_calm"] == 2 * (pc["n"] // 2)
        assert 0 <= rv["gate"]["own_readout"] <= 1 and rv["condition"]["n_fires"] == pc["coin"]["n_fires"]
        assert rv["passes"] == all(rv["gate"]["own"][k] >= 0.9 for k in ("match", "mismatch"))
        # the diagnostic: the score-tree fit in the head's exact setting is the revised gate's probe; written, read back
        dk = ho.DiagConfig(walker_seeds="0", hint_walker_fmt=hwd, walker_fmt=wd, pool_fmt=os.path.join(d, "spool_s{s}"),
                           walker_step=5, cutoff=0.9, pool_trees=24, fit_bs=8, max_epochs=3, num_workers=0, device="cpu",
                           eval_bs=4)
        with contextlib.redirect_stdout(out):
            dg = ho.diagnose(dk)[0]
            assert ho.diagnose(dk)[0] == dg
            dr = ho.diag_report([sp])
        assert dg["n_pool"] == 24 and dg["n_score"] == pc["n"] and set(dg["probes"]) == {"stageA", "own"}
        assert all(set(x) == set(ho.SETTINGS) for x in dg["probes"].values())
        assert dg["probes"]["own"]["typed_stageA"]["score_fit"]["accuracy"] == rv["gate"]["own"]["match"]
        assert dg["probes"]["stageA"]["typed_stageA"]["score_fit"]["accuracy"] == rv["gate"]["stageA"]["match"]
        pf = dg["probes"]["own"]["raw_own"]["pool_fit"]
        assert 1 <= pf["epochs"] <= 3 and pf["rows_fires"] + pf["rows_calm"] == pc["n"]
        assert dg["probes"]["own"]["typed_own"]["pool_fit"]["rows_fires"] + \
            dg["probes"]["own"]["typed_own"]["pool_fit"]["rows_calm"] == 2 * pc["n"]
        assert all(0 <= x[k] <= 1 for x in dg["readout"].values() for k in ("raw", "typed"))
        assert dg["rule"] == (dg["probes"]["own"]["typed_stageA"]["pool_fit"]["accuracy"] >= 0.9)
        assert set(dr) == {"rule", "own_settings"}
        # A at h2: the preset (no type added; pool fit only; own_diag_h2.json beside own_diag.json)
        import dataclasses as _dc
        with contextlib.redirect_stdout(out):
            d2 = ho.diagnose(_dc.replace(dk, **ho.H2_PRESET))[0]
            r2 = ho.diag_report([sp], "own_diag_h2.json")
        assert os.path.exists(os.path.join(sp, "own_diag.json")) and os.path.exists(os.path.join(sp, "own_diag_h2.json"))
        assert d2["config"]["entry"] == 1 and d2["readout"] == {} and set(r2["own_settings"]) == {"raw_stageA", "raw_own"}
        assert all(set(x) == {"raw_stageA", "raw_own"} and all(y["score_fit"] is None for y in x.values())
                   for x in d2["probes"].values())
        assert d2["rule"] == (d2["probes"]["own"]["raw_stageA"]["pool_fit"]["accuracy"] >= 0.9)
        assert d2["probes"]["own"]["raw_own"]["pool_fit"]["rows_fires"] + \
            d2["probes"]["own"]["raw_own"]["pool_fit"]["rows_calm"] == pc["n"]
        assert d2["probes"]["own"]["raw_own"] != dg["probes"]["own"]["raw_own"]
        kw = dict(walker=wd, c1=c1p, out_dir=d, seed=0, steps=4, batch_size=8, first_check=1, check_interval=2,
                  probe_interval=2, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=4)
        with contextlib.redirect_stdout(out):
            s5 = hs.train(hs.StochConfig(run_name="s5_s0_r0", pool=sp, cutoffs="0.7,0.9", **kw))
            ok = dict(pool=sp, cutoff=0.9, step5_fmt=os.path.join(d, "s5_s{s}_r{r}"), **kw)
            r = ho.train(ho.OwnConfig(run_name="o", **ok))
            assert ho.train(ho.OwnConfig(run_name="cut", **ok), stop_after=2) == {"interrupted_at": 2}
            again = ho.train(ho.OwnConfig(run_name="cut", **ok))
            assert ho.train(ho.OwnConfig(run_name="o", **ok)) == r
        names = [ho.hs_name(k) for k in ho.headsets()]
        assert len(names) == 14 and set(r["eval"]) == set(names) and r["cutoff"] == 0.9
        assert sum(nm.startswith("own_") for nm in names) == 10 and "own_c1_both_off_indep" in names
        # the stage A cells equal hint_stoch's J_new H head sets: weights and scores
        a = torch.load(os.path.join(d, "o", "ckpt_latest.pt"), weights_only=False)
        b = torch.load(os.path.join(d, "s5_s0_r0", "ckpt_latest.pt"), weights_only=False)
        for k in ho.headsets():
            if k[0] == "stageA":
                x, y = a["heads"][ho.hs_name(k)], b["heads"][ho.step5_name(k)]
                assert set(x) == set(y) and all(torch.equal(x[p], y[p]) for p in y), k
                for q in ("H", "greedy"):
                    assert r["eval"][ho.hs_name(k)][q] == s5["eval"][ho.step5_name(k)][q], (k, q)
        c3 = ho.step5_check(r, json.load(open(os.path.join(d, "s5_s0_r0", "result.json"))))
        assert c3["same_device"] and c3["holds"] and all(x["equal"] for x in c3["cells"].values())
        # the own cells start from their stage A pair's weights, W_f aside (scaled with their own input)
        model, tt, dt, nn_, _ = load_walker(wd, "cpu", 5)
        c1 = hp.load_c1(c1p, model, wd, "cpu", hp.C1_STEPS)
        E = hp.name_embeddings(model)
        idx = hl.pool_indices(0, 32, 8, 0)
        b0 = collate([hd.episode("train", 0, int(i), tt["edges"], dt.num_targets, policy="deterministic",
                                 failure_only=True) for i in idx])
        b0 = hl.relabel(b0, P["nodes"][idx], P["valid"][idx])
        fe = hp.frozen_features(model, c1, b0, nn_, isolation(tt), dt.num_targets, False, E, conds=False)
        f0 = {"stageA": fe, "own": ho.own_features(fe, O["pool"]["hs"][torch.as_tensor(idx)], b0, E, False)}
        W = model.config.width
        heads = {k: (hp.HintHeads(W) if k[3] == "shared" else hm.TwinHintHeads(W)) for k in ho.headsets()}
        wf = ho.initialize(heads, 0, W, f0, "cpu")
        assert set(wf) == {f"{rec}_{v}_main" for rec in ho.RECORDS for v in ("oracle", "c1")} | \
            {f"own_{v}_{a}" for v in ("oracle", "c1") for a in ("req_off", "obs_off", "both_off")}
        conf = json.load(open(os.path.join(d, "o", "config.json")))
        assert conf["wf_scale"] == wf and conf["device"] == "cpu"
        for v in ("oracle", "c1"):
            for kind in ("shared", "indep"):
                x, y = heads[("own", v, "main", kind)].state_dict(), heads[("stageA", v, "main", kind)].state_dict()
                assert all(torch.equal(x[p], y[p]) for p in y if "w_f" not in p)
                assert not all(torch.equal(x[p], y[p]) for p in y if "w_f" in p)
        # the content: the coin split, the greedy scores, the share against the mass, the probes
        assert all(set(x) == {"H", "greedy"} for x in r["eval"].values())
        cv = r["coin_visited"]
        assert all(x["n_fires"] == cv["n_fires"] and x["n_calm"] == cv["n_calm"] for x in r["coin"].values())
        assert cv["n_fires"] + cv["n_calm"] == r["n_score"]
        assert set(r["probes_final"]) == {nm for nm in names if "_main_" in nm} and len(r["probes_final"]) == 8
        assert sum(x["n"] for x in r["share_mass"]["own_oracle_main_indep"]["bins"]) == r["n_score"]
        assert set(r["rows"]) == {"H", "greedy"} and abs(r["rows"]["H"]["G"] - s5["rows"]["H"]["G"]) < 1e-12
        assert [x["step"] for x in r["checks"]] == [0, 1, 2, 4] and [x["step"] for x in r["probe_checks"]] == [0, 2, 4]
        # resume equals uninterrupted
        c = torch.load(os.path.join(d, "cut", "ckpt_latest.pt"), weights_only=False)
        assert all(torch.allclose(c["heads"][k][p], a["heads"][k][p]) for k in a["heads"] for p in a["heads"][k])
        assert again["eval"]["own_c1_main_indep"] == r["eval"]["own_c1_main_indep"]
        # the diagnostic on the saved weights: the scores recomputed equal result.json's (the same device), the masses
        # agree with result.json's classes, the attention and the S4 probe with its probes_final; the A2 masses by the
        # margin at A (the first walk recomputed equals the record's); the rule; the probe for B at h1
        out = io.StringIO()
        with um.patch.object(ho, "own_walks", _fake_own_walks(wm.config.width)), contextlib.redirect_stdout(out):
            ins = ho.inspect(dk, ho.InspectConfig(walker_seeds="0", run_fmt=os.path.join(d, "o"), replicates=1,
                                                  device="cpu", eval_bs=4))
            assert ho.inspect_run(os.path.join(d, "o"), "cpu", 4) == ins["runs"][0]
            irep = ho.inspect_report([os.path.join(d, "o")])
        txt = out.getvalue()
        assert "The class masses" in txt and "The attention per entry" in txt and "probe for B at h1" in txt
        assert "The decision rule" in txt and "The mass on A2" in txt
        iv = ins["runs"][0]
        mains = [nm for nm in names if "_main_" in nm]
        assert set(iv["cells"]) == set(mains) and iv["step"] == 4 and iv["n_invalid"] == r["n_invalid"]
        mg = iv["margin"]
        assert mg["dec_differ"] == 0 and mg["n_high"] + mg["n_low"] == pc["n"] and mg["n_high"] > 0 and mg["n_low"] > 0
        for nm in mains:
            x = iv["cells"][nm]
            assert all(dv == 0 for dv in x["match"]["difference"].values())
            assert x["match"]["learned_match"] == r["eval"][nm]["H"]["learned_match"]
            n = x["masses"]["n"]
            assert n["fires"] == r["coin_visited"]["n_fires"] and n["fires"] + n["calm"] == r["n_score"]
            for slot in ("favorite", "disfavorite"):
                for c in range(4):
                    for g in ("fires", "calm"):
                        assert (abs(sum(x["masses"][slot][g][c].values()) - 1) < 1e-6 if n[g]
                                else all(q is None for q in x["masses"][slot][g][c].values()))
                    both = sum(n[g] * x["masses"][slot][g][c]["A"] for g in ("fires", "calm") if n[g])
                    assert abs(both / r["n_score"] - r["classes"][nm][slot][c]["A"]) < 1e-9
            a2 = x["a2"]
            assert a2["n"]["low"] + a2["n"]["high"] == r["n_score"]
            assert a2["n"]["fires_low"] + a2["n"]["fires_high"] == n["fires"]
            for slot in ("favorite", "disfavorite"):
                for c in range(4):
                    tot = sum(a2["n"][g] * a2[slot][g][c] for g in ("low", "high") if a2["n"][g])
                    assert abs(tot / r["n_score"] - r["classes"][nm][slot][c]["A2"]) < 1e-9
                    if n["fires"]:
                        assert abs(x["masses"][slot]["fires"][c]["A2"] * n["fires"] - sum(
                            a2["n"][g] * a2[slot][g][c] for g in ("fires_low", "fires_high") if a2["n"][g])) < 1e-9
            assert set(x["copies"]) == ({"shared"} if nm.endswith("_shared") else {"favorite", "disfavorite"})
            for cp, y in x["copies"].items():
                pf = r["probes_final"][nm][cp]
                assert y["attention"]["heads"] == pf["attention"]["heads"]
                assert y["probes"]["S4"]["A"] == pf["stages"]["S4"]["A"] and y["probes"]["f1"]["A1"] == pf["stages"]["f1"]["A1"]
                assert set(y["probes"]) == set(ho.INSPECT_STAGES) and all(set(z) == {"A", "B", "A1"} for z in y["probes"].values())
        # the rule: its terms by hand from the masses (one replicate here; one walker, so it cannot hold)
        for cell in ho.RULE_CELLS:
            q = ins["rule"]["cells"][f"s0 {cell}"]
            mo, ma_ = iv["cells"][f"own_{cell}"]["masses"], iv["cells"][f"stageA_{cell}"]["masses"]
            ent = [("favorite", 0), ("disfavorite", 1), ("disfavorite", 2), ("favorite", 3)]
            if n["fires"]:
                bo = sum(mo[sl]["fires"][k]["B"] for sl, k in ent) / 4
                bs_ = sum(ma_[sl]["fires"][k]["B"] for sl, k in ent) / 4
                ao = sum(mo[sl]["fires"][k]["A"] for sl, k in ent) / 4
                as_ = sum(ma_[sl]["fires"][k]["A"] for sl, k in ent) / 4
                assert abs(q["gain"] - (bo - bs_)) < 1e-12 and abs(q["loss"] - (as_ - ao)) < 1e-12
                assert q["holds"] == (q["gain"] >= q["loss"] / 2 - 1e-9)
        assert ins["rule"]["holds"] is False
        d3 = ins["probe_b"][0]
        assert os.path.exists(os.path.join(sp, "own_diag_b_h1.json")) and d3["config"]["entry"] == 0
        assert d3["config"]["target"] == "B" and d3["rule"] is None and d3["readout"] == {}
        assert all(set(z) == {"typed_stageA"} for z in d3["probes"].values())
        g3 = d3["probes"]["own"]["typed_stageA"]["pool_fit"]
        assert g3["rows_fires"] + g3["rows_calm"] == 2 * pc["n"] and set(irep) == {"tables", "probe_b"}
        # the B probe's target: on the stage A h1 with A's type added, B scores differently from A
        assert d3["probes"]["stageA"]["typed_stageA"] != dg["probes"]["stageA"]["typed_stageA"]["pool_fit"]
        try:
            ho.inspect_run(os.path.join(d, "none"), "cpu", 4)
            raise AssertionError("refused")
        except FileNotFoundError:
            pass
        # the reports
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cm = ho.report([os.path.join(d, "o")])
            g = ho.records_report([sp])
        txt = out.getvalue()
        assert "The criterion" in txt and "Reproduction" in txt and "The gate" in txt and "Reported, not read" in txt
        assert cm["predictions"]["3_step5"]["met"] and set(g) == {"gate", "prediction_1"}
        # refusals: a record that differs from step 5's, a missing one, bad configs
        rp = os.path.join(sp, "own_record.json")
        bad = json.load(open(rp))
        bad["reproduction"]["score"]["exact"] = False
        json.dump(bad, open(rp, "w"))
        for fn in (lambda: ho.load_own(sp, 32), lambda: ho.load_own(os.path.join(d, "rpool_s0"), 32),
                   lambda: ho.load_own(os.path.join(d, "none"), 32)):
            try:
                fn()
                raise AssertionError("refused")
            except (ValueError, FileNotFoundError):
                pass
        for badc in (dict(cutoff=0.4), dict(replicate=3), dict(pool=""), dict(steps=3)):
            try:
                ho.OwnConfig(run_name="x", **{**ok, **badc}).validate()
                raise AssertionError(badc)
            except ValueError:
                pass



def _old_heads(self, o1, hs):
    """hint_pilot.HintHeads.heads as it was before step 7 (verbatim): the reference for the original head."""
    from looped_lm.extrap.exclusion import _unit
    B, W = o1.shape
    u = self.u_fail.expand(B, W)
    rec = torch.cat([self.fb_norm(hs.float()), u[:, None]], 1)                  # [B, 4, W]
    qin = torch.cat([_unit(o1), u], -1)
    fs, att = [], []
    for i in range(2):
        q = self.fb_q[i](qin)
        s = torch.cat([(q * self.null_k[i]).sum(-1, keepdim=True), (self.fb_k[i](rec) @ q[..., None])[..., 0]], 1)
        a = (s / math.sqrt(W)).softmax(-1)
        fs.append((a[:, 1:, None] * self.fb_v[i](rec)).sum(1))
        att.append(a)
    return torch.cat(fs, -1), torch.stack(att, 1)


def test_hint_value_parts():
    """Step 7's parts (hint_value.py, hint_pilot.KV): the original head (a tensor record) equals the pre-step-7 code
    bit for bit, outputs and every parameter's gradient, in both copies of a twin; a KV whose values equal its keys
    gives the same outputs bit for bit; a KV's attention is its keys' alone and its values change only f; stage_tensors
    reads h1-h3 from a KV's keys; the matched retry success split by the coin recombines to rule_scores' acceptance."""
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_value as hv
    torch.manual_seed(0)
    W, B = 32, 12
    o1, hs_ = torch.randn(B, W), torch.randn(B, 3, W)
    h = hp.HintHeads(W)
    for p_ in h.parameters():                                   # the zero-initialized parameters made nonzero
        p_.data.add_(0.1 * torch.randn_like(p_))

    def run(fn):
        h.zero_grad()
        f, a = fn()
        (f.square().sum() + (a * torch.arange(5.0)).sum()).backward()
        return f.detach(), a.detach(), {n: p_.grad.clone() for n, p_ in h.named_parameters() if p_.grad is not None}
    f0, a0, g0 = run(lambda: _old_heads(h, o1, hs_))
    f1, a1, g1 = run(lambda: h.heads(o1, hs_))
    assert torch.equal(f0, f1) and torch.equal(a0, a1) and set(g0) == set(g1)
    assert all(torch.equal(g0[k], g1[k]) for k in g0)
    f2, a2 = h.heads(o1, hp.KV(hs_, hs_.clone()))
    assert torch.equal(f2, f0) and torch.equal(a2, a0)
    vals = torch.randn(B, 3, W)
    f3, a3 = h.heads(o1, hp.KV(hs_, vals))
    assert torch.equal(a3, a0) and not torch.equal(f3, f0)
    f4, a4 = h.heads(o1, hp.KV(vals, hs_))
    assert not torch.equal(a4, a0)
    # the twin: both copies run the original head; wf_scale with a KV runs
    tw = hm.TwinHintHeads(W)
    tw.load_state_dict(hm.twin_state(h.state_dict()))
    for m in tw.merges:
        assert torch.equal(m.heads(o1, hs_)[0], _old_heads(m, o1, hs_)[0])
    o2a = tw.merge(o1, hs_)
    o2b = tw.merge(o1, hp.KV(hs_, hs_.clone()))
    assert torch.equal(o2a, o2b) and o2a.shape == (B, 2, W)
    h2 = hp.HintHeads(W)
    h2.load_state_dict(h.state_dict())
    w1 = hp.wf_scale(h, o1, hs_)
    w2 = hp.wf_scale(h2, o1, hp.KV(hs_, hs_.clone()))
    assert w1 == w2
    # stage_tensors: h1-h3 from a KV's keys
    nodes = torch.arange(6)[None].expand(B, 6) + 3
    fe = {"o1": {("oracle", c): o1 for c in (None, 0, 1)}, "rec": {a: hp.KV(hs_, vals) for a in (None, 0, 1)}}
    T = hm.stage_tensors(h, [({"nodes": nodes, "x": torch.full((B,), 2)}, fe)], "oracle")
    assert torch.equal(T["h1"][:, 0], hs_[:, 0]) and torch.equal(T["h3"][:, 3], hs_[:, 2])
    # the matched retry success split by the coin recombines to rule_scores' acceptance on matched conditions
    N = 10
    P = torch.rand(N, 4, 2, 7).double()
    P = P / P.sum(-1, keepdim=True)
    Ts = [torch.rand(N, 7, 7, 4).double() for _ in range(2)]
    Ts = [T_ / T_.sum(-1, keepdim=True) for T_ in Ts]
    vis = torch.tensor([True] * 8 + [False] * 2)
    coin = torch.tensor([True, False] * 5)
    rc = hv.retry_coin(P, Ts, vis, coin)
    sc = hs.rule_scores(P, torch.zeros(N, 4, 2, dtype=torch.long), torch.zeros(N, 4, 2, dtype=torch.long), Ts, vis, 0)
    assert abs(rc["all"] - sc["expected"]["acceptable"]["match"]) < 1e-12
    assert rc["n_fires"] == 4 and rc["n_calm"] == 4
    assert abs((rc["fires"] * 4 + rc["calm"] * 4) / 8 - rc["all"]) < 1e-12
    assert hd.A == 1 and hv.CELLS[0] == "stageA_ref" and hv.STEP5_CELL == "oracle_main_indep_new_H"


def _fake_handoff_walks(width):
    """hint_value.handoff_walks replaced, consistent with _fake_own_walks: its decodes and states; c1 the hintable
    walker's embedding of iteration 2's decode, the checks set as passed."""
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap.retention_data import FIRST_NODE
    own = _fake_own_walks(width)

    def walks(wm, prompt, X, n, iso, amp, bs, dev):
        dec, _, _, st = own(wm, prompt, X, n, iso, amp, bs, dev)
        E = hp.name_embeddings(wm).cpu()
        dec = torch.as_tensor(dec).long()
        tok = dec[:, 1]
        ok = (tok >= FIRST_NODE) & (tok < FIRST_NODE + len(E))
        c1 = torch.where(ok[:, None], E[(tok - FIRST_NODE).clamp(0, len(E) - 1)], torch.zeros(1, width))
        N = len(X)
        return {"dec": dec, "hs": st, "c1": c1.float(), "tok": tok, "c1_equal": torch.ones(N, dtype=torch.bool),
                "input_equal": torch.ones(N, dtype=torch.bool), "c1_diff": torch.zeros(N), "input_diff": torch.zeros(N)}
    return walks


def test_hint_value_runs():
    """Tiny runs of step 7 (hint_value.py): the handoff walk on the real tiny hintable walker decodes and keeps the
    states as hint_own.own_walks does, bit for bit, its c1 points along the walker's embedding of A, its checks hold
    with and without bf16 autocast, and the capture is removed after; the handoff job on step 5's pool built with the real walker is exact on every set (written, read
    back); with the oracle walker, one training job: the reference and variant 1 equal step 6's stage A and own
    independent oracle cells trained on the same pool (weights and scores), variants 2 and 3 start from variant 1's
    weights but W_f; the flips (both flipped equals the other type), the coin splits, the report (prediction 1 and the
    reference's checks on the same device); an interrupted run resumed equals an uninterrupted one; refusals."""
    import contextlib
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_forest as hf
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_own as ho
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_value as hv
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention_data import FIRST_NODE, collate
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        wm, n, iso, t, data, _ = hl.load_hint_walker(hwd, "cpu")
        # the handoff walk on the real walker: the own walk's decodes and states; c1 along E_hw(A); the capture removed
        tr = hd.episode_set(6, 6, t["edges"], data.num_targets, "deterministic")
        prompt = hf.pilot_prompt(tr["tok"])
        Hw = hv.handoff_walks(wm, prompt, tr["x"].long(), n, iso, False, 4, "cpu")
        dec, _, _, st = ho.own_walks(wm, prompt, tr["x"].long(), n, iso, False, 4, "cpu")
        assert torch.equal(Hw["dec"], dec) and torch.equal(Hw["hs"], st) and "inject_input" not in vars(wm)
        assert bool(Hw["c1_equal"].all()) and bool(Hw["input_equal"].all()) and torch.equal(Hw["tok"], dec[:, 1])
        Ha = hv.handoff_walks(wm, prompt, tr["x"].long(), n, iso, True, 4, "cpu")     # bf16 autocast, as on a GPU
        assert bool(Ha["c1_equal"].all()) and bool(Ha["input_equal"].all()) and "inject_input" not in vars(wm)
        assert torch.equal(Ha["c1"].to(torch.bfloat16).float(), Ha["c1"])               # the bf16 handoff, as handed over
        Ehw = wm.embed.weight[Hw["tok"]].float()
        cs = torch.nn.functional.cosine_similarity(Hw["c1"].double(), Ehw.double(), dim=-1)
        assert bool((cs > 1 - 1e-6).all()) and Hw["c1"].shape == (6, wm.config.width)
        # the handoff job on step 5's pool built with the real walker: exact on every set
        rk = dict(walker_seeds="0", hint_walker_fmt=hwd, walker_fmt=wd, walker_step=5, num_workers=0, device="cpu",
                  eval_bs=4)
        hk = dict(rk, pool_trees=24, fit_bs=8, max_epochs=3)
        with contextlib.redirect_stdout(out):
            hs.build_pools(hs.PoolConfig(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "none"),
                                         run_fmt="rpool_s{s}", out_dir=d, pool_size=16, pool_bs=8, check_trees=8,
                                         score_trees=8, calib_trees=8, num_workers=0, device="cpu", walker_bs=4))
            ho.build_records(ho.RecordConfig(pool_fmt=os.path.join(d, "rpool_s{s}"), **rk))
            hc = hv.HandoffConfig(pool_fmt=os.path.join(d, "rpool_s{s}"), **hk)
            ho_ = hv.build_handoff(hc)[0]
            assert hv.build_handoff(hc)[0] == ho_
            hrep = hv.handoff_report([os.path.join(d, "rpool_s0")])
        rp_ = os.path.join(d, "rpool_s0")
        assert ho_["exact"] and set(ho_["checks"]) == {"pool", "score", "check"} and set(hrep) == {"gate", "exact"}
        assert all(x["hs_equal"] and x["dec_differ"] == 0 and x["c1_unequal"] == 0 for x in ho_["checks"].values())
        if ho_["n_pool"] == 0 or ho_["n_score"] == 0:          # the tiny walker: no valid first walk, no probe
            assert ho_["probes"] is None and ho_["gate"] is False
        assert ho_["cos"]["names"]["n"] > 0 and ho_["cos"]["names"]["min"] <= ho_["cos"]["names"]["max"] <= 1 + 1e-9
        Cr = torch.load(os.path.join(rp_, hv.HANDOFF_PT), weights_only=False)
        Or = torch.load(os.path.join(rp_, "own.pt"), weights_only=False)
        assert Cr["pool"]["c1"].shape == (16, wm.config.width) and Cr["pool"]["c1"].dtype == torch.float32
        assert torch.equal(Cr["score"]["tok"].long(), Or["score"]["dec"][:, 1].long())
        # the oracle walker: step 5's pool, the own record, the handoff (consistent fakes), step 5's and step 6's runs
        fake = _oracle_stoch(_share)
        with um.patch.object(hw, "greedy_walks", fake), um.patch.object(hpr, "greedy_walks", fake), \
                um.patch.object(ho, "own_walks", _fake_own_walks(wm.config.width)), \
                um.patch.object(hv, "handoff_walks", _fake_handoff_walks(wm.config.width)), \
                contextlib.redirect_stdout(out):
            hs.build_pools(hs.PoolConfig(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "none"),
                                         run_fmt="spool_s{s}", out_dir=d, pool_size=32, pool_bs=8, check_trees=8,
                                         score_trees=8, calib_trees=8, num_workers=0, device="cpu", walker_bs=4))
            sp = os.path.join(d, "spool_s0")
            ho.build_records(ho.RecordConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, **rk))
            hb = hv.build_handoff(hv.HandoffConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, **hk))[0]
        assert hb["exact"] and set(hb["probes"]) == set(hv.PROBE_SETTINGS)
        assert hb["gate"] == all(x["accuracy"] >= 0.9 for x in hb["probes"].values())
        pf = hb["probes"]["c1_e1"]
        assert pf["rows_fires"] + pf["rows_calm"] == 2 * hb["n_score"] and 1 <= pf["epochs"] <= 3 and hb["n_pool"] > 0
        assert hb["probes"]["c1"]["rows_fires"] + hb["probes"]["c1"]["rows_calm"] == hb["n_score"]
        assert -1 <= hb["cos"]["trees"]["min"] <= hb["cos"]["trees"]["mean"] <= hb["cos"]["trees"]["max"] <= 1 + 1e-9
        jp = os.path.join(sp, hv.HANDOFF_JSON)
        info = json.load(open(jp))
        gate_was = info["gate"]
        info["gate"] = True                                    # the tiny probe's verdict aside: training needs the gate
        json.dump(info, open(jp, "w"))
        kw = dict(walker=wd, c1=c1p, out_dir=d, seed=0, steps=4, batch_size=8, first_check=1, check_interval=2,
                  probe_interval=2, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=4, pool=sp, cutoff=0.9)
        vk = dict(kw, step6_fmt=os.path.join(d, "o_s{s}_r{r}"), step5_fmt=os.path.join(d, "s5_s{s}_r{r}"))
        with contextlib.redirect_stdout(out):
            s5 = hs.train(hs.StochConfig(run_name="s5_s0_r0", cutoffs="0.7,0.9",
                                         **{k: v for k, v in kw.items() if k != "cutoff"}))
            ro = ho.train(ho.OwnConfig(run_name="o_s0_r0", step5_fmt=os.path.join(d, "s5_s{s}_r{r}"), **kw))
            r = hv.train(hv.ValueConfig(run_name="v_s0_r0", **vk))
            assert hv.train(hv.ValueConfig(run_name="v_s0_r0", **vk)) == r
            assert hv.train(hv.ValueConfig(run_name="vcut", **vk), stop_after=2) == {"interrupted_at": 2}
            again = hv.train(hv.ValueConfig(run_name="vcut", **vk))
        assert set(r["eval"]) == set(hv.CELLS) and r["cutoff"] == 0.9 and r["device"] == "cpu"
        # the reference and variant 1 equal step 6's cells: weights and scores
        a = torch.load(os.path.join(d, "v_s0_r0", "ckpt_latest.pt"), weights_only=False)
        b = torch.load(os.path.join(d, "o_s0_r0", "ckpt_latest.pt"), weights_only=False)
        for c, c6 in hv.STEP6_CELL.items():
            x, y = a["heads"][c], b["heads"][c6]
            assert set(x) == set(y) and all(torch.equal(x[p_], y[p_]) for p_ in y), c
            for q in ("H", "greedy"):
                assert r["eval"][c][q] == ro["eval"][c6][q], (c, q)
            assert r["coin"][c] == ro["coin"][c6]
        assert r["eval"]["stageA_ref"]["H"] == s5["eval"][hv.STEP5_CELL]["H"]
        conf = json.load(open(os.path.join(d, "v_s0_r0", "config.json")))
        conf6 = json.load(open(os.path.join(d, "o_s0_r0", "config.json")))
        assert conf["wf_scale"]["own_v1_h1e1"] == conf6["wf_scale"]["own_oracle_main"]
        assert conf["wf_scale"]["stageA_ref"] == conf6["wf_scale"]["stageA_oracle_main"]
        assert conf["handoff"]["gate"] and conf["handoff"]["exact"]
        # variants 2 and 3 start from variant 1's weights but W_f; their values differ from the keys at entry 1 only
        model, tt, dt, nn_, _ = load_walker(wd, "cpu", 5)
        c1m = hp.load_c1(c1p, model, wd, "cpu", hp.C1_STEPS)
        E = hp.name_embeddings(model)
        P = torch.load(os.path.join(sp, "pool.pt"), weights_only=False)
        O = torch.load(os.path.join(sp, "own.pt"), weights_only=False)
        Cs = torch.load(os.path.join(sp, hv.HANDOFF_PT), weights_only=False)
        idx = hl.pool_indices(0, 32, 8, 0)
        b0 = collate([hd.episode("train", 0, int(i), tt["edges"], dt.num_targets, policy="deterministic",
                                 failure_only=True) for i in idx])
        b0 = hl.relabel(b0, P["nodes"][idx], P["valid"][idx])
        b0["own_hs"], b0["own_c1"] = O["pool"]["hs"][torch.as_tensor(idx)], Cs["pool"]["c1"][torch.as_tensor(idx)]
        fe = hp.frozen_features(model, c1m, b0, nn_, isolation(tt), dt.num_targets, False, E, conds=False)
        f0 = hv.cell_features({"stageA": fe, "own": ho.own_features(fe, b0["own_hs"], b0, E, False)}, b0, E, False)
        W = model.config.width
        heads = {c: hm.TwinHintHeads(W) for c in hv.CELLS}
        wf = hv.initialize(heads, 0, W, f0, "cpu")
        assert {c: wf[c] for c in hv.CELLS} == conf["wf_scale"]
        x1 = heads["own_v1_h1e1"].state_dict()
        for c in ("own_v2_c1e1", "own_v3_c1"):
            y = heads[c].state_dict()
            assert all(torch.equal(x1[p_], y[p_]) for p_ in y if "w_f" not in p_)
            kv = f0[c]["rec"]["a"]
            assert isinstance(kv, hp.KV) and torch.equal(kv.keys, f0["own_v1_h1e1"]["rec"]["a"])
            assert torch.equal(kv.values[:, 1:], b0["own_hs"].float()[:, 1:])
            assert not torch.equal(kv.values[:, 0], kv.keys[:, 0])
        v2 = f0["own_v2_c1e1"]["rec"]["a"].values[:, 0]
        ar = torch.arange(len(idx))
        assert torch.equal(v2, hp.key_entry1(b0["own_c1"].float()[:, None], E[b0["types"][ar, b0["a"]] - FIRST_NODE])[:, 0])
        assert torch.equal(f0["own_v3_c1"]["rec"]["a"].values[:, 0], b0["own_c1"].float())
        # the measurements: the flips, the coin splits
        for c in hv.CELLS:
            fl = r["flips"][c]
            assert fl["both_equal"] and fl["n"] == r["n_score"] and fl["value_typed"] == hv.VALUE_TYPED[c]
            assert (fl["match"]["value"] is None) == (c == "own_v3_c1")
            cm = r["classes"][c]["favorite"]
            for kind, conds in (("match", (0, 3)), ("mismatch", (1, 2))):
                assert abs(fl[kind]["normal"] - sum(cm[k]["A"] for k in conds) / 2) < 1e-6
            rc = r["retry_coin"][c]
            assert abs(rc["all"] - r["eval"][c]["H"]["expected"]["acceptable"]["match"]) < 1e-12
            assert rc["n_fires"] == r["coin_visited"]["n_fires"] and rc["n_calm"] == r["coin_visited"]["n_calm"]
            assert abs(sum(rc[g] * rc[f"n_{g}"] for g in ("fires", "calm") if rc[f"n_{g}"]) / r["n_score"]
                       - rc["all"]) < 1e-12
        assert set(r["probes_final"]) == set(hv.CELLS) and [x["step"] for x in r["checks"]] == [0, 1, 2, 4]
        # resume equals uninterrupted
        c_ = torch.load(os.path.join(d, "vcut", "ckpt_latest.pt"), weights_only=False)
        assert all(torch.allclose(c_["heads"][k][p_], a["heads"][k][p_]) for k in a["heads"] for p_ in a["heads"][k])
        assert again["eval"]["own_v3_c1"] == r["eval"]["own_v3_c1"]
        # the report: prediction 1 and the reference's checks on the same device
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cm_ = hv.report([os.path.join(d, "v_s0_r0")])
        txt = out.getvalue()
        assert "The primary criterion" in txt and "The secondary criterion" in txt and "The readings" in txt
        x = cm_["reproduction"][0]
        assert x["v1_step6"]["equal"] and x["v1_step6"]["holds"] and x["ref_step6"]["holds"]
        assert x["ref_step5"]["same_device"] and x["ref_step5"]["holds"]
        assert cm_["predictions"]["1_reproduces"]["met"] and cm_["reference_check"] is True
        assert cm_["predictions"]["4_secondary"]["met"] is None                       # one walker: long s1 missing
        assert cm_["readings"]["swap"].startswith("not read")
        assert cm_["readings"]["primary"] == hv.READ_PRIMARY[(cm_["passes"]["own_v2_c1e1"], cm_["passes"]["own_v3_c1"])]
        # a different device: equal is not required, the tolerance is; step 5 is not compared
        moved = dict(r, device="other")
        rr = hv.reproduces(moved, ro, "own_v1_h1e1", "own_oracle_main_indep", False)
        assert not rr["same_device"] and rr["holds"] is True and \
            hv.reproduces(moved, s5, "stageA_ref", hv.STEP5_CELL, True)["holds"] is None
        # refusals: the gate failing, inexact checks, a missing handoff
        for change in (dict(gate=False), dict(exact=False)):
            json.dump({**info, **change}, open(jp, "w"))
            try:
                hv.load_handoff(sp, O)
                raise AssertionError(change)
            except ValueError:
                pass
        json.dump({**info, "gate": gate_was}, open(jp, "w"))
        try:
            hv.load_handoff(os.path.join(d, "none"), O)
            raise AssertionError("refused")
        except FileNotFoundError:
            pass
        try:
            hv.ValueConfig(run_name="x", **{**vk, "cutoff": 0.4}).validate()
            raise AssertionError("refused")
        except ValueError:
            pass


def test_hint_raw_runs():
    """Tiny runs of step 8 (hint_raw.py) with the oracle walker: V1 and V3 trained in three head sets equal step 7's
    variant 1 and variant 3 trained in four (weights, scores, flips, coin splits); V4's keys are V1's and its values the
    own record's raw (h1, h2, h3); V4 starts from V1's weights but W_f; the derangement; the value permutations (the
    identity check, the draws, the summaries; refusals); an interrupted run resumed equals an uninterrupted one; the
    report against step 7's run; the criteria's thresholds, the predictions and the readings on edited runs."""
    import contextlib
    import copy
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_own as ho
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_raw as hr
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_value as hv
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention_data import collate
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        wm = hl.load_hint_walker(hwd, "cpu")[0]
        rk = dict(walker_seeds="0", hint_walker_fmt=hwd, walker_fmt=wd, walker_step=5, num_workers=0, device="cpu",
                  eval_bs=4)
        fake = _oracle_stoch(_share)
        with um.patch.object(hw, "greedy_walks", fake), um.patch.object(hpr, "greedy_walks", fake), \
                um.patch.object(ho, "own_walks", _fake_own_walks(wm.config.width)), \
                um.patch.object(hv, "handoff_walks", _fake_handoff_walks(wm.config.width)), \
                contextlib.redirect_stdout(out):
            hs.build_pools(hs.PoolConfig(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "none"),
                                         run_fmt="spool_s{s}", out_dir=d, pool_size=32, pool_bs=8, check_trees=8,
                                         score_trees=8, calib_trees=8, num_workers=0, device="cpu", walker_bs=4))
            sp = os.path.join(d, "spool_s0")
            ho.build_records(ho.RecordConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, **rk))
            hv.build_handoff(hv.HandoffConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, pool_trees=24,
                                              fit_bs=8, max_epochs=3, **rk))
        jp = os.path.join(sp, hv.HANDOFF_JSON)
        info = json.load(open(jp))
        info["gate"] = True                                    # the tiny probe's verdict aside: training needs the gate
        json.dump(info, open(jp, "w"))
        kw = dict(walker=wd, c1=c1p, out_dir=d, seed=0, steps=4, batch_size=8, first_check=1, check_interval=2,
                  probe_interval=2, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=4, pool=sp, cutoff=0.9)
        rkw = dict(kw, step7_fmt=os.path.join(d, "v_s{s}_r{r}"))
        with contextlib.redirect_stdout(out):
            r7 = hv.train(hv.ValueConfig(run_name="v_s0_r0", **kw))
            r = hr.train(hr.RawConfig(run_name="r_s0_r0", **rkw))
            assert hr.train(hr.RawConfig(run_name="r_s0_r0", **rkw)) == r
            assert hr.train(hr.RawConfig(run_name="rcut", **rkw), stop_after=2) == {"interrupted_at": 2}
            again = hr.train(hr.RawConfig(run_name="rcut", **rkw))
        assert set(r["eval"]) == set(hr.CELLS) and r["kind"] == "raw" and r["step6_run"] is None
        assert r["step7_run"] == os.path.join(d, "v_s0_r0")
        # V1 and V3 in three head sets equal step 7's in four: weights, scores, flips, coin splits, classes
        a = torch.load(os.path.join(d, "r_s0_r0", "ckpt_latest.pt"), weights_only=False)
        b = torch.load(os.path.join(d, "v_s0_r0", "ckpt_latest.pt"), weights_only=False)
        assert set(a["heads"]) == set(hr.CELLS)
        for c in (hr.V1, hr.V3):
            x, y = a["heads"][c], b["heads"][c]
            assert set(x) == set(y) and all(torch.equal(x[p_], y[p_]) for p_ in y), c
            for k in ("eval", "coin", "retry_coin", "flips", "classes"):
                assert r[k][c] == r7[k][c], (c, k)
            assert r["clipped"][c] == r7["clipped"][c]
        assert [x[hr.V3] for x in r["checks"]] == [x[hr.V3] for x in r7["checks"]]
        assert r["identity"] == r7["identity"] and r["rows"] == r7["rows"]
        conf = json.load(open(os.path.join(d, "r_s0_r0", "config.json")))
        conf7 = json.load(open(os.path.join(d, "v_s0_r0", "config.json")))
        assert conf["cells"] == list(hr.CELLS) and all(conf["wf_scale"][c] == conf7["wf_scale"][c] for c in (hr.V1, hr.V3))
        # V4's record: V1's keys, the raw own states as values; V4 starts from V1's weights but W_f
        model, tt, dt, nn_, _ = load_walker(wd, "cpu", 5)
        c1m = hp.load_c1(c1p, model, wd, "cpu", hp.C1_STEPS)
        E = hp.name_embeddings(model)
        P = torch.load(os.path.join(sp, "pool.pt"), weights_only=False)
        O = torch.load(os.path.join(sp, "own.pt"), weights_only=False)
        Cs = torch.load(os.path.join(sp, hv.HANDOFF_PT), weights_only=False)
        idx = hl.pool_indices(0, 32, 8, 0)
        b0 = collate([hd.episode("train", 0, int(i), tt["edges"], dt.num_targets, policy="deterministic",
                                 failure_only=True) for i in idx])
        b0 = hl.relabel(b0, P["nodes"][idx], P["valid"][idx])
        b0["own_hs"], b0["own_c1"] = O["pool"]["hs"][torch.as_tensor(idx)], Cs["pool"]["c1"][torch.as_tensor(idx)]
        fe = hp.frozen_features(model, c1m, b0, nn_, isolation(tt), dt.num_targets, False, E, conds=False)
        F_ = {"stageA": fe, "own": ho.own_features(fe, b0["own_hs"], b0, E, False)}
        f0 = hv.cell_features(F_, b0, E, False, hr.CELLS)
        assert set(f0) == set(hr.CELLS) and set(hv.cell_features(F_, b0, E, False)) == set(hv.CELLS)
        kv = f0[hr.V4]["rec"]["a"]
        assert isinstance(kv, hp.KV) and torch.equal(kv.keys, f0[hr.V1]["rec"]["a"])
        assert torch.equal(kv.values, b0["own_hs"].float()) and not torch.equal(kv.values[:, 0], kv.keys[:, 0])
        assert torch.equal(kv.values[:, 1:], kv.keys[:, 1:])
        W = model.config.width
        heads = {c: hm.TwinHintHeads(W) for c in hr.CELLS}
        wf = hv.initialize(heads, 0, W, f0, "cpu", hr.CELLS)
        assert wf == conf["wf_scale"]
        x1, x4 = heads[hr.V1].state_dict(), heads[hr.V4].state_dict()
        assert all(torch.equal(x1[p_], x4[p_]) for p_ in x4 if "w_f" not in p_)
        o1 = f0[hr.V4]["o1"][(hv.SOURCE, "r")]
        hand = hp.KV(f0[hr.V1]["rec"]["a"], b0["own_hs"].float())
        assert torch.equal(heads[hr.V4].merge(o1, kv), heads[hr.V4].merge(o1, hand))
        assert r["flips"][hr.V4]["value_typed"] is False and r["flips"][hr.V4]["match"]["value"] is None
        # the derangement: a permutation without a fixed point, reproducible from its seed
        for n_ in (2, 3, 17):
            pi = hr.derangement(n_, 8001)
            assert sorted(pi.tolist()) == list(range(n_)) and bool((pi != torch.arange(n_)).all())
            assert torch.equal(pi, hr.derangement(n_, 8001))
        try:
            hr.derangement(1, 0)
            raise AssertionError("refused")
        except ValueError:
            pass
        # the permutations in the result: the identity check, the seeds, the summaries
        assert set(r["permutations"]) == set(hr.PERMUTED)
        for c in hr.PERMUTED:
            assert set(r["permutations"][c]) == set(hr.ENTRIES)
            for k, e in hr.ENTRIES.items():
                y = r["permutations"][c][k]
                assert y["identity_equal"] and y["entry"] == e and y["n"] == r["n_score"]
                assert y["n_fires"] + y["n_calm"] == y["n"] == r["coin_visited"]["n_fires"] + r["coin_visited"]["n_calm"]
                assert [q["seed"] for q in y["draws"]] == [hr.PERM_SEED + 100 * e + j for j in range(hr.DRAWS)]
                for q in ("match", "mismatch", "same_A"):
                    vals = [z[q] for z in y["draws"]]
                    assert abs(y["summary"][q]["mean"] - sum(vals) / len(vals)) < 1e-12
                    assert y["summary"][q]["min"] == min(vals) and y["summary"][q]["max"] == max(vals)
                for z in y["draws"]:
                    assert abs(y["normal"]["match"] - z["permuted_match"] - z["match"]) < 1e-9
                    if z["match_fires"] is not None and z["match_calm"] is not None:
                        assert abs((z["match_fires"] * y["n_fires"] + z["match_calm"] * y["n_calm"]) / y["n"]
                                   - z["match"]) < 1e-9
                assert abs(y["normal"]["match"] - r["flips"][c]["match"]["normal"]) < 1e-9
        # a permutation computed by hand: entry 1 of V4, draw 0, on the score trees
        sets_ = {}

        def grab(heads_, cell_feats, E_, res, ctx=None):
            sets_["f"], sets_["h"] = {c: cell_feats(c) for c in hr.CELLS}, heads_
            return {}
        with contextlib.redirect_stdout(out):
            hv.train(hr.RawConfig(run_name="grab", **rkw), cells=hr.CELLS, extra=grab)
        feats4, h4 = sets_["f"][hr.V4], sets_["h"][hr.V4]
        h4.eval()
        vis = torch.cat([fe_["visited"] for _, fe_ in feats4]).bool()
        V = torch.cat([fe_["vals"][0] for _, fe_ in feats4])
        ii = vis.nonzero().squeeze(1)
        pi = hr.derangement(len(ii), hr.PERM_SEED + 100)
        Vp = V.clone()
        Vp[ii, 0] = V[ii[pi], 0]
        parts = torch.split(Vp, [len(fe_["vals"][0]) for _, fe_ in feats4])
        with torch.no_grad():
            pm = torch.cat([torch.stack([hl.class_lp(h4, fe_["o1"][(hv.SOURCE, rr)], hp.KV(fe_["keys"][aa], parts[i]), E,
                                                     bt, False)[1].exp()[:, 0, hd.A].double() for rr, aa in hp.CONDS], 1)
                            for i, (bt, fe_) in enumerate(feats4)])[vis]
        z0 = r["permutations"][hr.V4]["first"]["draws"][0]
        assert abs(float(pm[:, hv.MATCH].mean()) - z0["permuted_match"]) < 1e-12
        assert abs(float(pm[:, ~hv.MATCH].mean()) - z0["permuted_mismatch"]) < 1e-12
        # refusals: a cell whose values carry the type, or the tensor path; a failing identity check
        for c in (hr.V1,):
            try:
                hr.permutations(sets_["h"][c], sets_["f"][c], E, 1)
                raise AssertionError("refused")
            except ValueError:
                pass
        bad = {"identity_equal": False}
        with um.patch.object(hr, "permutations", lambda *a_, **k_: bad), contextlib.redirect_stdout(out):
            try:
                hr.train(hr.RawConfig(run_name="rbad", **rkw))
                raise AssertionError("refused")
            except RuntimeError:
                pass
        assert not os.path.exists(os.path.join(d, "rbad", "result.json"))
        # resume equals uninterrupted
        c_ = torch.load(os.path.join(d, "rcut", "ckpt_latest.pt"), weights_only=False)
        assert all(torch.allclose(c_["heads"][k][p_], a["heads"][k][p_]) for k in a["heads"] for p_ in a["heads"][k])
        assert again["eval"][hr.V4] == r["eval"][hr.V4]
        # the report against step 7's run: prediction 1 on the same device, one walker
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cm = hr.report([os.path.join(d, "r_s0_r0")])
        txt = out.getvalue()
        assert "The value permutations" in txt and "The paired differences" in txt and "The readings" in txt
        assert cm["reproduction"][0][hr.V1]["equal"] and cm["reproduction"][0][hr.V3]["holds"]
        assert cm["predictions"]["1_reproduces"]["met"] is True
        assert cm["predictions"]["3_v4_misses_s1"]["met"] is None and cm["predictions"]["5_secondary_v4"]["met"] is None
        d0 = cm["differences"][0][0]
        assert d0["v2_step7"] == r7["eval"]["own_v2_c1e1"]["H"]["expected"]["overall"]
        assert d0["v4_v1"] == hr.overall(r, hr.V4) - hr.overall(r, hr.V1)
        # the thresholds, the predictions and the readings on edited runs (two walkers, three seeds each)

        def edit(s, rep, v1, v3, v4, fires=(0.9, 0.9), calm=(0.9, 0.9)):
            x = copy.deepcopy(r)
            x.update(seed=s, replicate=rep, run=f"e_s{s}_r{rep}", step7_run="none")
            for c, v in ((hr.V1, v1), (hr.V3, v3), (hr.V4, v4)):
                x["eval"][c]["H"]["expected"]["overall"] = v
            x["coin"][hr.V3].update(fires=fires[0], calm=calm[0])
            x["coin"][hr.V4].update(fires=fires[1], calm=calm[1])
            return x
        runs = ([edit(0, q, 0.60, 0.70, 0.695) for q in range(3)]                     # V3 - V4 0.005: approaches V3
                + [edit(1, q, 0.60, 0.70, 0.62) for q in range(3)])                     # V4 - V1 0.02: stays near V1
        cm = hr.compare(runs)
        assert cm["readings"][0]["row"] == "approach" and cm["readings"][1]["row"] == "near"
        assert cm["predictions"]["1_reproduces"]["met"] is None and cm["differences"][0][0]["v2_step7"] is None
        runs = ([edit(0, q, 0.60, 0.70, 0.66) for q in range(3)]                        # partial: 0.06 and 0.04
                + [edit(1, q, 0.60, 0.62, 0.615) for q in range(3)])                    # both hold: another pattern
        cm = hr.compare(runs)
        assert cm["readings"][0]["row"] == "partial" and cm["readings"][1]["row"] == "other"
        assert cm["predictions"]["2_partial"]["counts"] == {0: 3, 1: 0} and not cm["predictions"]["2_partial"]["met"]
        runs = ([edit(0, q, 0.60, 0.75, 0.80) for q in range(3)]                        # V4 above V3: approaches (signed)
                + [edit(1, q, 0.60, 0.70, 0.55) for q in range(3)])                     # V4 below V1: near V1 (signed)
        cm = hr.compare(runs)
        assert cm["readings"][0]["row"] == "approach" and cm["readings"][1]["row"] == "near"
        # at least is inclusive, below is strict (exact binary fractions: no rounding at the thresholds)
        t = [edit(0, q, 0.5, 0.5 + 0.0625, 0.5 + 0.03125) for q in range(3)]
        with um.patch.object(hr, "P2_GAIN", 0.03125), um.patch.object(hr, "P2_GAP", 0.03125), \
                um.patch.object(hr, "APPROACH", 0.03125), um.patch.object(hr, "NEAR", 0.03125):
            cm = hr.compare(t)
        assert cm["predictions"]["2_partial"]["counts"] == {0: 3} and cm["readings"][0]["row"] == "partial"
        # prediction 4: (V3 - V4) where the coin fires minus where it doesn't, averaged over seeds
        runs = [edit(s, q, 0.6, 0.7, 0.65, fires=(0.95, 0.80), calm=(0.96, 0.90)) for s in (0, 1) for q in range(3)]
        p4 = hr.compare(runs)["predictions"]["4_close_calls"]
        assert abs(p4["walkers"][0]["mean"] - ((0.95 - 0.80) - (0.96 - 0.90))) < 1e-12 and p4["met"]
        runs = [edit(s, q, 0.6, 0.7, 0.65, fires=(0.95, 0.92), calm=(0.96, 0.92)) for s in (0, 1) for q in range(3)]
        assert hr.compare(runs)["predictions"]["4_close_calls"]["met"] is False
        # prediction 3 and 5 on long s1
        cm = hr.compare([edit(s, q, 0.6, 0.7, 0.65) for s in (0, 1) for q in range(3)])
        s1v4 = cm["criterion"][f"s1 {hr.V4}"]
        assert cm["predictions"]["3_v4_misses_s1"]["met"] == (not s1v4["met"])
        assert cm["predictions"]["5_secondary_v4"]["met"] == cm["secondary"][f"s1 {hr.V4}"]["met"]


def test_hint_retained_runs():
    """Tiny runs of step 9 (hint_retained.py) with the oracle walker: A·O and A·C1 equal step 6's stage A cells
    (stageA_oracle_main_indep, stageA_c1_main_indep; weights, scores, coin splits, W_f scales) and step 5's at H; V3·O
    equals step 8's V3 and step 7's variant 3; A·O and V3·O in a two-cell job equal the four-cell job's; V3·C1 differs
    from V3·O only in o' (the features, the initial weights but W_f, V3·O's weights on V3·C1's features with the oracle's
    o'); diagnostic 1 (the threshold by hand, ties to the smallest; the AUC; the file written before the score trees'
    scores; the two-candidate readout); diagnostic 2 (the checks, the gate-only row, "both" against the other kind, a
    failing check refused); the cost split adds up; resume; the report (prediction 1 on the same device); the parity
    rows, the opposing flag, prediction 5 and diagnostic 1's agreement on edited runs."""
    import contextlib
    import copy
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_own as ho
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_raw as hr
    from looped_lm.extrap import hint_retained as ht
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_value as hv
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.exclusion import load_walker
    from looped_lm.extrap.retention_data import collate
    AO, AC, VO, VC = ht.AO, ht.AC, ht.VO, ht.VC
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        wm = hl.load_hint_walker(hwd, "cpu")[0]
        rk = dict(walker_seeds="0", hint_walker_fmt=hwd, walker_fmt=wd, walker_step=5, num_workers=0, device="cpu",
                  eval_bs=4)
        fake = _oracle_stoch(_share)
        with um.patch.object(hw, "greedy_walks", fake), um.patch.object(hpr, "greedy_walks", fake), \
                um.patch.object(ho, "own_walks", _fake_own_walks(wm.config.width)), \
                um.patch.object(hv, "handoff_walks", _fake_handoff_walks(wm.config.width)), \
                contextlib.redirect_stdout(out):
            hs.build_pools(hs.PoolConfig(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "none"),
                                         run_fmt="spool_s{s}", out_dir=d, pool_size=32, pool_bs=8, check_trees=8,
                                         score_trees=8, calib_trees=8, num_workers=0, device="cpu", walker_bs=4))
            sp = os.path.join(d, "spool_s0")
            ho.build_records(ho.RecordConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, **rk))
            hv.build_handoff(hv.HandoffConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, pool_trees=24,
                                              fit_bs=8, max_epochs=3, **rk))
        jp = os.path.join(sp, hv.HANDOFF_JSON)
        info = json.load(open(jp))
        info["gate"] = True                                    # the tiny probe's verdict aside: training needs the gate
        json.dump(info, open(jp, "w"))
        kw = dict(walker=wd, c1=c1p, out_dir=d, seed=0, steps=4, batch_size=8, first_check=1, check_interval=2,
                  probe_interval=2, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=4, pool=sp, cutoff=0.9)
        s5f, s6f = os.path.join(d, "s5_s{s}_r{r}"), os.path.join(d, "o_s{s}_r{r}")
        tkw = dict(kw, step6_fmt=s6f, step5_fmt=s5f, step8_fmt=os.path.join(d, "r_s{s}_r{r}"),
                   step7_fmt=os.path.join(d, "v_s{s}_r{r}"))
        seen = []
        real_scores = ht.single_scores

        def spy(c1, feats, E_):
            seen.append(os.path.exists(os.path.join(d, "t_s0_r0", ht.THRESHOLD_JSON)))
            return real_scores(c1, feats, E_)
        with contextlib.redirect_stdout(out):
            s5 = hs.train(hs.StochConfig(run_name="s5_s0_r0", cutoffs="0.7,0.9",
                                         **{k: v for k, v in kw.items() if k != "cutoff"}))
            ro = ho.train(ho.OwnConfig(run_name="o_s0_r0", step5_fmt=s5f, **kw))
            r7 = hv.train(hv.ValueConfig(run_name="v_s0_r0", step6_fmt=s6f, step5_fmt=s5f, **kw))
            r8 = hr.train(hr.RawConfig(run_name="r_s0_r0", step7_fmt=os.path.join(d, "v_s{s}_r{r}"), **kw))
            with um.patch.object(ht, "single_scores", spy):
                rt = ht.train(ht.RetainedConfig(run_name="t_s0_r0", **tkw))
            assert ht.train(ht.RetainedConfig(run_name="t_s0_r0", **tkw)) == rt
            assert ht.train(ht.RetainedConfig(run_name="tcut", **tkw), stop_after=2) == {"interrupted_at": 2}
            again = ht.train(ht.RetainedConfig(run_name="tcut", **tkw))
            two = hv.train(ht.RetainedConfig(run_name="two", **tkw), cells=(AO, VO))
        assert seen == [False, True]                           # the threshold's file before the score trees' scores
        assert set(rt["eval"]) == set(ht.CELLS) and rt["kind"] == "retained" and rt["device"] == "cpu"
        assert rt["step6_run"] == os.path.join(d, "o_s0_r0") and rt["step8_run"] == os.path.join(d, "r_s0_r0")
        ck = {n: torch.load(os.path.join(d, n, "ckpt_latest.pt"), weights_only=False)["heads"]
              for n in ("t_s0_r0", "o_s0_r0", "v_s0_r0", "r_s0_r0", "two", "tcut")}
        same = lambda x, y: set(x) == set(y) and all(torch.equal(x[p_], y[p_]) for p_ in y)  # noqa: E731
        # A·O and A·C1 are step 6's stage A cells, and step 5's at H
        conf = json.load(open(os.path.join(d, "t_s0_r0", "config.json")))
        conf6 = json.load(open(os.path.join(d, "o_s0_r0", "config.json")))
        for c, c6 in ht.STEP6_CELL.items():
            assert same(ck["t_s0_r0"][c], ck["o_s0_r0"][c6]), c
            for q in ("H", "greedy"):
                assert rt["eval"][c][q] == ro["eval"][c6][q], (c, q)
            assert rt["coin"][c] == ro["coin"][c6]
            assert rt["eval"][c]["H"] == s5["eval"][ht.STEP5_CELL[c]]["H"]
        assert conf["wf_scale"][AO] == conf6["wf_scale"]["stageA_oracle_main"]
        assert conf["wf_scale"][AC] == conf6["wf_scale"]["stageA_c1_main"]
        # V3·O is step 8's V3 and step 7's variant 3
        for n, rr in (("r_s0_r0", r8), ("v_s0_r0", r7)):
            assert same(ck["t_s0_r0"][VO], ck[n][VO]), n
            for k in ("eval", "coin", "retry_coin", "flips", "classes"):
                assert rt[k][VO] == rr[k][VO], (n, k)
        # the reference cells in a two-cell job equal the four-cell job's
        for c in (AO, VO):
            assert same(ck["two"][c], ck["t_s0_r0"][c]), c
            for k in ("eval", "coin", "retry_coin", "flips", "classes", "probes_final"):
                assert two[k][c] == rt[k][c], (c, k)
        assert two["identity"] == rt["identity"] and two["rows"] == rt["rows"]
        # V3·C1 differs from V3·O only in o': the features, the initial weights but W_f
        model, tt, dt, nn_, _ = load_walker(wd, "cpu", 5)
        c1m = hp.load_c1(c1p, model, wd, "cpu", hp.C1_STEPS)
        E = hp.name_embeddings(model)
        P = torch.load(os.path.join(sp, "pool.pt"), weights_only=False)
        O = torch.load(os.path.join(sp, "own.pt"), weights_only=False)
        Cs = torch.load(os.path.join(sp, hv.HANDOFF_PT), weights_only=False)
        idx = hl.pool_indices(0, 32, 8, 0)
        b0 = collate([hd.episode("train", 0, int(i), tt["edges"], dt.num_targets, policy="deterministic",
                                 failure_only=True) for i in idx])
        b0 = hl.relabel(b0, P["nodes"][idx], P["valid"][idx])
        b0["own_hs"], b0["own_c1"] = O["pool"]["hs"][torch.as_tensor(idx)], Cs["pool"]["c1"][torch.as_tensor(idx)]
        fe = hp.frozen_features(model, c1m, b0, nn_, isolation(tt), dt.num_targets, False, E, conds=False)
        f0 = hv.cell_features({"stageA": fe, "own": ho.own_features(fe, b0["own_hs"], b0, E, False)}, b0, E, False,
                              ht.CELLS)
        assert set(f0) == set(ht.CELLS) and hv.source(VC) == hv.source(AC) == "c1"
        assert hv.source(VO) == hv.source(AO) == "oracle" and all(hv.source(c) == "oracle" for c in hv.CELLS)
        for o_, c_ in ((VO, VC), (AO, AC)):
            x, y = f0[o_], f0[c_]
            assert set(x) == set(y) and all(x[k] is y[k] for k in x if k not in ("rec", "keys", "vals"))
            assert all(torch.equal(x[k]["a"], y[k]["a"]) for k in ("keys", "vals"))
            xo, xr = hp.headset_input(x, hv.source(o_), hv.ARM, "r", "a")
            yo, yr = hp.headset_input(y, hv.source(c_), hv.ARM, "r", "a")
            assert type(xr) is type(yr) and (torch.equal(xr, yr) if torch.is_tensor(xr)
                                              else torch.equal(xr.keys, yr.keys) and torch.equal(xr.values, yr.values))
            assert torch.equal(xo, fe["o1"][("oracle", "r")]) and torch.equal(yo, fe["o1"][("c1", "r")])
            assert not torch.equal(xo, yo)
        assert isinstance(f0[VC]["rec"]["a"], hp.KV) and torch.is_tensor(f0[AC]["rec"]["a"])
        W = model.config.width
        heads = {c: hm.TwinHintHeads(W) for c in ht.CELLS}
        assert hv.initialize(heads, 0, W, f0, "cpu", ht.CELLS) == conf["wf_scale"]
        for o_, c_ in ((VO, VC), (AO, AC)):
            x, y = heads[o_].state_dict(), heads[c_].state_dict()
            assert all(torch.equal(x[p_], y[p_]) for p_ in x if "w_f" not in p_)
        # V3·O's trained weights on V3·C1's score features with the oracle's o' give V3·O's output
        sets_ = {}

        def grab(heads_, cell_feats, E_, res, ctx):
            sets_["f"], sets_["h"], sets_["ctx"] = {c: cell_feats(c) for c in ht.CELLS}, heads_, ctx
            return {}
        with contextlib.redirect_stdout(out):
            hv.train(ht.RetainedConfig(run_name="grab", **tkw), cells=ht.CELLS, extra=grab)
        hvo = sets_["h"][VO]
        a_ = hs.head_outputs(hvo, sets_["f"][VO], "oracle", hv.ARM, E)
        b_ = hs.head_outputs(hvo, sets_["f"][VC], "oracle", hv.ARM, E)
        assert all(torch.equal(x, y) for x, y in zip(a_, b_))
        # diagnostic 1: the threshold by hand (ties to the smallest), the balanced accuracy, the AUC, the scale
        S = torch.tensor([[3.0, 1.0, 0.0, 2.0], [5.0, 4.0, 4.0, 6.0]], dtype=torch.float64)   # matched: columns 0, 3
        th = ht.choose_threshold(S)
        assert th == {"threshold": 2.0, "balanced_accuracy": 0.75, "n_candidates": 7, "n_tied": 2}
        ev = ht.evaluate_single(S, 2.0)
        assert ev["tpr"] == 1.0 and ev["tnr"] == 0.5 and ev["balanced_accuracy"] == 0.75 and ev["auc"] == 0.75
        assert ev["within_tree"] == 1.0 and ht.evaluate_single(S, 5.0)["balanced_accuracy"] == 0.75
        st = rt["single_type"]
        assert json.load(open(os.path.join(d, "t_s0_r0", ht.THRESHOLD_JSON))) == {k: st[k] for k in ("threshold", "check")}
        assert abs(st["two_candidate"]["accuracy"] - rt["identity"]["c1_readout"]["c1"]) < 1e-9
        assert st["two_candidate"]["n"] == 2 * rt["n_score"] and st["score"]["n"] == rt["n_score"]
        sc = ht.single_scores(c1m, sets_["f"][AO], E)
        assert torch.equal(sc["scores"], ht.single_scores(c1m, sets_["f"][VC], E)["scores"])
        ck_ = ht.single_scores(c1m, sets_["ctx"]["check"](AO), E)
        assert ht.choose_threshold(ck_["scores"]) == st["threshold"]
        assert ht.evaluate_single(sc["scores"], st["threshold"]["threshold"]) == st["score"]
        # diagnostic 2: the checks; the gate-only row leaves the attention; "both" gives the other kind's normal mass
        for c in ht.CELLS:
            x = rt["swaps"][c]
            assert all(x["checks"].values()) and x["n"] == rt["n_score"]
            assert all(v == 0.0 for kind in ("match", "mismatch") for row in x[kind]["change"]["gate"]["attention"]
                       for v in row)
            assert abs(x["match"]["fav_A"] - rt["flips"][c]["match"]["normal"]) < 1e-12
            assert abs(x["match"]["change"]["both"]["fav_A"] - (x["mismatch"]["fav_A"] - x["match"]["fav_A"])) < 1e-12
            assert abs(x["mismatch"]["change"]["both"]["fav_A"] - (x["match"]["fav_A"] - x["mismatch"]["fav_A"])) < 1e-12
        h_ = sets_["h"][VC]
        with torch.no_grad():
            bt_, fe_ = sets_["f"][VC][0]
            o_, ot_, rec_ = fe_["o1"][("c1", 0)], fe_["o1"][("c1", 1)], fe_["rec"][0]
            o2, at = ht.split_merge(h_, o_, o_, rec_)
            assert torch.equal(o2, h_.merge(o_, rec_)) and torch.equal(at, h_.merge(o_, rec_, return_attn=True)[1])
            assert torch.equal(ht.split_merge(h_, ot_, o_, rec_)[1], h_.merge(ot_, rec_, return_attn=True)[1])
        bad = {"checks": {"both_equal": False}}
        with um.patch.object(ht, "requirement_swaps", lambda *a_, **k_: bad), contextlib.redirect_stdout(out):
            try:
                ht.train(ht.RetainedConfig(run_name="tbad", **tkw))
                raise AssertionError("refused")
            except RuntimeError:
                pass
        assert not os.path.exists(os.path.join(d, "tbad", "result.json"))
        # the cost split adds up to Delta
        for rec in ht.RECORDS:
            z = ht.cost_split(rt, rec)
            assert abs(z["residual"]) <= ht.RESIDUAL and z["q"] == rt["n_score"] / (rt["n_score"] + rt["n_invalid"])
        # resume equals uninterrupted
        assert all(torch.allclose(ck["tcut"][k][p_], ck["t_s0_r0"][k][p_]) for k in ck["t_s0_r0"]
                   for p_ in ck["t_s0_r0"][k])
        assert again["eval"][VC] == rt["eval"][VC]
        # the report: prediction 1 on the same device; the reported comparisons
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cm = ht.report([os.path.join(d, "t_s0_r0")])
        txt = out.getvalue()
        for s_ in ("Diagnostic 1", "Diagnostic 2", "The primary comparison", "Where the cost falls", "Composition"):
            assert s_ in txt, s_
        x = cm["reproduction"][0]
        assert all(x[c]["equal"] and x[c]["holds"] for c in (AO, AC, VO))
        assert all(y["equal"] and y["holds"] for y in x["reported"].values())
        assert cm["predictions"]["1_reproduces"]["met"] is True and cm["residual_ok"]
        assert cm["predictions"]["3_swap_s1"]["met"] is None and cm["composition"]["both_s1"] is None
        # edited runs: the parity rows (inclusive at ±PARITY), the opposing flag (strict), prediction 5 (strict)

        def edit(s, rep, vc, ac=0.75, m=(0.75, 0.75), u=(0.5, 0.5)):
            x = copy.deepcopy(rt)
            x.update(seed=s, replicate=rep, run=f"e_s{s}_r{rep}", step6_run="none", step8_run="none",
                     step7_run="none", step5_run="none")
            for c, v in ((AO, 0.75), (AC, ac), (VO, 0.75), (VC, vc)):
                x["eval"][c]["H"]["expected"]["overall"] = v
            x["eval"][VO]["H"]["expected"].update(match=m[0], mismatch=u[0])
            x["eval"][VC]["H"]["expected"].update(match=m[1], mismatch=u[1])
            return x
        q_ = 0.03125
        with um.patch.object(ht, "PARITY", q_):
            cm = ht.compare([edit(0, i, 0.75 - q_) for i in range(3)] + [edit(1, i, 0.75 - 2 * q_) for i in range(3)])
            assert cm["primary"][0]["row"] == "parity" and cm["primary"][0]["mean"]["D"] == q_
            assert cm["primary"][1]["row"] == "more" and not cm["predictions"]["2_parity"]["met"]
            cm = ht.compare([edit(0, i, 0.75 + q_) for i in range(3)] + [edit(1, i, 0.75 + 2 * q_) for i in range(3)])
            assert cm["primary"][0]["row"] == "parity" and cm["primary"][1]["row"] == "less"
            assert cm["primary"][1]["reading"] == "V3 pays less for replacing the oracle"
            cm = ht.compare([edit(0, i, v) for i, v in enumerate((0.75 - 2 * q_, 0.75 + 2 * q_, 0.75))]
                            + [edit(1, i, v) for i, v in enumerate((0.75 - q_, 0.75 + 2 * q_, 0.75))])
            assert cm["primary"][0]["opposing"] and cm["primary"][0]["row"] == "parity"
            assert not cm["primary"][1]["opposing"] and cm["predictions"]["2_parity"]["met"]
        ms = lambda m, u: [edit(s, i, 0.75, m=m, u=u) for s in (0, 1) for i in range(3)]  # noqa: E731
        assert ht.compare(ms((0.75, 0.5), (0.5, 0.5)))["predictions"]["5_matched_cost"]["met"]
        assert not ht.compare(ms((0.5, 0.5), (0.75, 0.5)))["predictions"]["5_matched_cost"]["met"]
        assert not ht.compare(ms((0.75, 0.5), (0.625, 0.5)))["predictions"]["5_matched_cost"]["met"]   # equal: strict
        cm = ht.compare(ms((0.75, 0.75), (0.5, 0.5)))
        assert cm["predictions"]["1_reproduces"]["met"] is None and cm["single_type"][0]["agree"]
        s1vc = cm["criterion"][f"s1 {VC}"]
        assert cm["predictions"]["4_useful_s1"]["met"] == s1vc["met"]
        assert cm["predictions"]["3_swap_s1"]["met"] == cm["secondary"][f"s1 {VC}"]["met"]
        assert cm["composition"]["both_s1"] == [i for i in range(3) if s1vc["meets"][i]
                                                and cm["secondary"][f"s1 {VC}"]["meets"][i]]
        rs = ms((0.75, 0.75), (0.5, 0.5))
        rs[1]["single_type"] = copy.deepcopy(rs[1]["single_type"])
        rs[1]["single_type"]["threshold"]["threshold"] += 0.5
        x = ht.compare(rs)["single_type"][0]
        assert not x["agree"] and x["spread"] == 0.5


def test_hint_committed_runs():
    """Tiny runs of step 10 (hint_committed.py) with the oracle walker: V3·O and V3·C1 equal step 9's (weights, scores,
    flips, coin splits, classes, probes, swaps); V5 and V6 differ from V3 only in entry 1's key (the features; their
    values are V3's tensors; the initial weights but W_f); V6's normalized first key per observed type; the permutation
    (permuted_c1's rescaling; the key's observation term kept; the identity check; the same donors for both sources;
    the seeds; the summaries; a failing check refused); the three-way cost split adds up; resume; the report (prediction
    1 on the same device; step 9's stage A cost); the readings, the parity marks, the opposing flags and predictions 2-6
    on edited runs; a reproduction miss recomputed with step 9's V3 scores."""
    import contextlib
    import copy
    import io
    import unittest.mock as um
    from looped_lm.extrap import hint_committed as hc
    from looped_lm.extrap import hint_data as hd
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_merge as hm
    from looped_lm.extrap import hint_own as ho
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_raw as hr
    from looped_lm.extrap import hint_retained as ht
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_value as hv
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.exclusion import _unit, load_walker
    from looped_lm.extrap.frozen import rms
    from looped_lm.extrap.retention_data import FIRST_NODE, collate
    V3O, V3C, V5O, V5C, V6O, V6C = hc.CELLS
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        wm = hl.load_hint_walker(hwd, "cpu")[0]
        rk = dict(walker_seeds="0", hint_walker_fmt=hwd, walker_fmt=wd, walker_step=5, num_workers=0, device="cpu",
                  eval_bs=4)
        fake = _oracle_stoch(_share)
        with um.patch.object(hw, "greedy_walks", fake), um.patch.object(hpr, "greedy_walks", fake), \
                um.patch.object(ho, "own_walks", _fake_own_walks(wm.config.width)), \
                um.patch.object(hv, "handoff_walks", _fake_handoff_walks(wm.config.width)), \
                contextlib.redirect_stdout(out):
            hs.build_pools(hs.PoolConfig(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "none"),
                                         run_fmt="spool_s{s}", out_dir=d, pool_size=32, pool_bs=8, check_trees=8,
                                         score_trees=8, calib_trees=8, num_workers=0, device="cpu", walker_bs=4))
            sp = os.path.join(d, "spool_s0")
            ho.build_records(ho.RecordConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, **rk))
            hv.build_handoff(hv.HandoffConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, pool_trees=24,
                                              fit_bs=8, max_epochs=3, **rk))
        jp = os.path.join(sp, hv.HANDOFF_JSON)
        info = json.load(open(jp))
        info["gate"] = True                                    # the tiny probe's verdict aside: training needs the gate
        json.dump(info, open(jp, "w"))
        kw = dict(walker=wd, c1=c1p, out_dir=d, seed=0, steps=4, batch_size=8, first_check=1, check_interval=2,
                  probe_interval=2, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=4, pool=sp, cutoff=0.9)
        tkw = dict(kw, step6_fmt=os.path.join(d, "o_s{s}_r{r}"), step5_fmt=os.path.join(d, "s5_s{s}_r{r}"),
                   step8_fmt=os.path.join(d, "r_s{s}_r{r}"), step7_fmt=os.path.join(d, "v_s{s}_r{r}"))
        kkw = dict(kw, step9_fmt=os.path.join(d, "t_s{s}_r{r}"))
        with contextlib.redirect_stdout(out):
            rt = ht.train(ht.RetainedConfig(run_name="t_s0_r0", **tkw))
            rk_ = hc.train(hc.CommittedConfig(run_name="k_s0_r0", **kkw))
            assert hc.train(hc.CommittedConfig(run_name="k_s0_r0", **kkw)) == rk_
            assert hc.train(hc.CommittedConfig(run_name="kcut", **kkw), stop_after=2) == {"interrupted_at": 2}
            again = hc.train(hc.CommittedConfig(run_name="kcut", **kkw))
        assert set(rk_["eval"]) == set(hc.CELLS) and rk_["kind"] == "committed" and rk_["device"] == "cpu"
        assert rk_["step9_run"] == os.path.join(d, "t_s0_r0") and rk_["step6_run"] is None and rk_["step5_run"] is None
        ck = {n: torch.load(os.path.join(d, n, "ckpt_latest.pt"), weights_only=False)["heads"]
              for n in ("t_s0_r0", "k_s0_r0", "kcut")}
        same = lambda x, y: set(x) == set(y) and all(torch.equal(x[p_], y[p_]) for p_ in y)  # noqa: E731
        # V3·O and V3·C1 are step 9's, bit for bit
        for c in (V3O, V3C):
            assert same(ck["k_s0_r0"][c], ck["t_s0_r0"][hc.STEP9_CELL[c]]), c
            for k in ("eval", "coin", "retry_coin", "flips", "classes", "probes_final", "swaps"):
                assert rk_[k][c] == rt[k][hc.STEP9_CELL[c]], (c, k)
        assert rk_["identity"] == rt["identity"] and rk_["rows"] == rt["rows"]
        # V5 and V6 differ from V3 only in entry 1's key; their values are V3's tensors
        assert all(hv.source(c) == "c1" for c in (V3C, V5C, V6C)) and all(hv.source(c) == "oracle" for c in (V3O, V5O, V6O))
        assert all(c not in hv.CELLS for c in (V5O, V5C, V6O, V6C))
        model, tt, dt, nn_, _ = load_walker(wd, "cpu", 5)
        c1m = hp.load_c1(c1p, model, wd, "cpu", hp.C1_STEPS)
        E = hp.name_embeddings(model)
        P = torch.load(os.path.join(sp, "pool.pt"), weights_only=False)
        O = torch.load(os.path.join(sp, "own.pt"), weights_only=False)
        Cs = torch.load(os.path.join(sp, hv.HANDOFF_PT), weights_only=False)
        idx = hl.pool_indices(0, 32, 8, 0)
        b0 = collate([hd.episode("train", 0, int(i), tt["edges"], dt.num_targets, policy="deterministic",
                                 failure_only=True) for i in idx])
        b0 = hl.relabel(b0, P["nodes"][idx], P["valid"][idx])
        b0["own_hs"], b0["own_c1"] = O["pool"]["hs"][torch.as_tensor(idx)], Cs["pool"]["c1"][torch.as_tensor(idx)]
        fe = hp.frozen_features(model, c1m, b0, nn_, isolation(tt), dt.num_targets, False, E, conds=True)
        F = {"stageA": fe, "own": ho.own_features(fe, b0["own_hs"], b0, E, True)}
        f0 = hv.cell_features(F, b0, E, True, hc.CELLS)
        c1 = b0["own_c1"].float()
        kt = E[b0["types"] - FIRST_NODE]
        for a in (0, 1):
            obs = rms(c1) * _unit(kt[:, a])
            assert torch.equal(f0[V6O]["keys"][a][:, 0], obs)
            assert torch.equal(f0[V5O]["keys"][a][:, 0], c1 + obs)
            assert torch.equal(f0[V5O]["keys"][a], hv.cell_features(F, b0, E, True, ("own_v2_c1e1",))["own_v2_c1e1"]
                               ["vals"][a])
            for c in (V5O, V5C, V6O, V6C):
                assert torch.equal(f0[c]["keys"][a][:, 1:], f0[V3O]["keys"][a][:, 1:]), (c, a)
                assert f0[c]["vals"][a] is f0[V3O]["vals"][a] and isinstance(f0[c]["rec"][a], hp.KV)
                assert f0[c]["rec"][a].values is f0[V3O]["vals"][a]
                assert not torch.equal(f0[c]["keys"][a][:, 0], f0[V3O]["keys"][a][:, 0])
            for o_, c_ in ((V5O, V5C), (V6O, V6C)):
                assert f0[o_]["keys"][a] is f0[c_]["keys"][a]
        for c in hc.CELLS:
            assert all(f0[c][k] is f0[V3O][k] for k in f0[c] if k not in ("rec", "keys", "vals"))
        # the same initial weights but W_f
        W = model.config.width
        heads = {c: hm.TwinHintHeads(W) for c in hc.CELLS}
        conf = json.load(open(os.path.join(d, "k_s0_r0", "config.json")))
        fa = hp.frozen_features(model, c1m, b0, nn_, isolation(tt), dt.num_targets, False, E, conds=False)
        fa_ = hv.cell_features({"stageA": fa, "own": ho.own_features(fa, b0["own_hs"], b0, E, False)}, b0, E, False,
                               hc.CELLS)
        assert hv.initialize(heads, 0, W, fa_, "cpu", hc.CELLS) == conf["wf_scale"]
        for c in hc.CELLS:
            x, y = heads[V3O].state_dict(), heads[c].state_dict()
            assert all(torch.equal(x[p_], y[p_]) for p_ in x if "w_f" not in p_), c
        # V6's normalized first key: the same per observed type up to the normalization's eps and rounding
        vk = rk_["v6_key"]
        assert vk["max_diff"] < 1e-4 * vk["max_abs"] and vk["n_types"] >= 1 and vk["rms_c1"]["min"] > 0
        # the permutation: the rescaling, the key's observation term, the identity check, the donors, the seeds
        C = c1
        vi = torch.arange(0, len(C), 2)
        pi = hr.derangement(len(vi), 3)
        Cp = hc.permuted_c1(C, vi, pi)
        assert torch.equal(hc.permuted_c1(C, vi, torch.arange(len(vi))), C)
        rest = torch.ones(len(C), dtype=torch.bool)
        rest[vi] = False
        assert torch.equal(Cp[rest], C[rest])
        assert torch.allclose(rms(Cp[vi]), rms(C[vi]), rtol=1e-5)
        assert torch.allclose(_unit(Cp[vi]), _unit(C[vi[pi]]), atol=1e-5)
        base = f0[V5O]["vals"][0]
        key = hp.key_entry1(torch.cat([Cp[:, None], base[:, 1:]], 1), kt[:, 0], ref=base[:, :1])
        assert torch.equal(key[:, 1:], base[:, 1:]) and torch.allclose(key[:, 0] - Cp, rms(C) * _unit(kt[:, 0]), atol=1e-5)
        assert torch.equal(hp.key_entry1(base, kt[:, 0], ref=base[:, :1]), hp.key_entry1(base, kt[:, 0]))
        pr = rk_["permutations"]
        assert set(pr) == set(hc.PERMUTED)
        for c in hc.PERMUTED:
            x = pr[c]
            assert x["identity_equal"] and x["n"] == rk_["n_score"] and x["source"] == hv.source(c)
            assert [r_["seed"] for r_ in x["draws"]] == [hc.PERM_SEED + i for i in range(hc.DRAWS)]
            assert x["normal"]["overall"] == rk_["eval"][c]["H"]["expected"]["overall"]
            assert x["normal"]["match"] == rk_["eval"][c]["H"]["expected"]["match"]
            for k, y in x["summary"].items():
                vs = [r_[k] for r_ in x["draws"]]
                assert abs(y["mean"] - sum(vs) / len(vs)) < 1e-12 and y["min"] == min(vs) and y["max"] == max(vs)
            assert all(r_[f"{k}_abs"] >= abs(r_[k]) - 1e-12 for r_ in x["draws"] for k in
                       (f"{sl}_{kd}" for sl in hc.SLOTS for kd in ("match", "mismatch")))
        assert [r_["donors"] for r_ in pr[V5O]["draws"]] == [r_["donors"] for r_ in pr[V5C]["draws"]]
        assert len({r_["donors"] for r_ in pr[V5O]["draws"]}) == hc.DRAWS
        vis_ = torch.arange(rk_["n_score"])
        assert pr[V5O]["draws"][0]["donors"] == hc.donors_hash(vis_, hr.derangement(len(vis_), hc.PERM_SEED))
        bad = {V5O: {**pr[V5O], "identity_equal": False}, V5C: pr[V5C]}
        with um.patch.object(hc, "commitment_permutations", lambda h_, f_, E_, T_, n_, s_: bad[V5O if s_ == "oracle" else V5C]), \
                contextlib.redirect_stdout(out):
            try:
                hc.train(hc.CommittedConfig(run_name="kbad", **kkw))
                raise AssertionError("refused")
            except RuntimeError:
                pass
        assert not os.path.exists(os.path.join(d, "kbad", "result.json"))
        bad_sw = {"checks": {"both_equal": False}}
        with um.patch.object(ht, "requirement_swaps", lambda *a_, **k_: bad_sw), contextlib.redirect_stdout(out):
            try:
                hc.train(hc.CommittedConfig(run_name="kbad2", **kkw))
                raise AssertionError("refused")
            except RuntimeError:
                pass
        assert not os.path.exists(os.path.join(d, "kbad2", "result.json"))
        # the three-way cost split adds up to Delta
        for v, (o_, c_) in hc.VARIANTS.items():
            z = hc.cost_split(rk_, o_, c_)
            assert abs(z["residual"]) <= hc.RESIDUAL and z["delta"] == hc.overall(rk_, o_) - hc.overall(rk_, c_)
        # resume equals uninterrupted
        assert all(torch.allclose(ck["kcut"][k][p_], ck["k_s0_r0"][k][p_]) for k in ck["k_s0_r0"]
                   for p_ in ck["k_s0_r0"][k])
        # the report: prediction 1 on the same device; step 9's stage A cost
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cm = hc.report([os.path.join(d, "k_s0_r0")])
        txt = out.getvalue()
        for s_ in ("The permutation of the commitment", "The readings", "split in three", "Against step 9's stage A",
                   "The predictions", "V6's first key"):
            assert s_ in txt, s_
        x = cm["reproduction"][0]
        assert all(x[c]["equal"] and x[c]["holds"] for c in (V3O, V3C))
        assert cm["predictions"]["1_reproduces"]["met"] is True and cm["residual_ok"] and cm["substituted"] is None
        h0 = cm["historical"][0]["seeds"][0]
        assert h0["found"] and h0["same_device"]
        assert h0["delta_A"] == hc.overall(rt, ht.AO) - hc.overall(rt, ht.AC)
        assert h0["minus_A"]["V5"] == cm["primary"][0]["seeds"][0]["cost"]["V5"] - h0["delta_A"]
        assert cm["predictions"]["6_swap_s1"]["met"] is None
        # edited runs: the readings (every matching row), the parity marks (inclusive), the opposing flags (strict)
        q_ = 0.03125

        def edit(s, rep, S=None, perm=None, dev="cpu"):
            x = copy.deepcopy(rk_)
            x.update(seed=s, replicate=rep, run=f"e_s{s}_r{rep}", step9_run="none", device=dev)
            for c in hc.CELLS:
                x["eval"][c]["H"]["expected"]["overall"] = (S or {}).get(c, 0.75)
            for c, vals in (perm or {}).items():
                for k, v in vals.items():
                    x["permutations"][c]["summary"][k]["mean"] = v
            return x
        runs = lambda S, perm=None: [edit(s, i, S, perm) for s in (0, 1) for i in range(3)]  # noqa: E731
        with um.patch.object(hc, "PARITY", q_):
            cm = hc.compare(runs({V5C: 0.75 + q_, V6C: 0.75 - 2 * q_}))
            p0 = cm["primary"][0]
            assert p0["readings"]["V5"] == ["helps", "no_removal"] and p0["readings"]["V6"] == ["other"]
            assert p0["mean"]["V5 g_C1"] == q_ and p0["parity"]["V5 g_C1"] and not p0["parity"]["V6 g_C1"]
            assert p0["between"] == "below" and p0["mean"]["V6-V5 C1"] == -3 * q_
            P_ = cm["predictions"]
            assert P_["2_oracle_parity"]["met"] and P_["3_v5_c1"]["met"] and not P_["4_v6_vs_v5"]["met"]
            cm = hc.compare(runs({V5C: 0.75 + 2 * q_, V5O: 0.75 - q_, V6C: 0.75 + 3 * q_, V6O: 0.75 - 2 * q_}))
            p0 = cm["primary"][0]
            assert p0["readings"]["V5"] == ["helps", "deliberation"] and p0["readings"]["V6"] == ["deliberation"]
            assert p0["between"] == "within" and p0["mean"]["V6 E"] == -5 * q_
            assert not cm["predictions"]["2_oracle_parity"]["met"] and cm["predictions"]["4_v6_vs_v5"]["met"]
            cm = hc.compare(runs({V5C: 0.75 - q_, V6C: 0.75 + q_ + q_ / 2}))
            assert cm["primary"][0]["between"] == "above" and cm["primary"][0]["readings"]["V5"] == ["no_removal"]
            assert not cm["predictions"]["3_v5_c1"]["met"]
            xs = [edit(0, i, {V5C: 0.75 + v}) for i, v in enumerate((2 * q_, -2 * q_, 0.0))] + \
                 [edit(1, i, {V5C: 0.75 + v}) for i, v in enumerate((q_, -2 * q_, 0.0))]
            cm = hc.compare(xs)
            assert cm["primary"][0]["opposing"]["V5 g_C1"] and not cm["primary"][1]["opposing"]["V5 g_C1"]
            assert not cm["primary"][0]["opposing"]["V6 g_C1"]
        # prediction 5: the drop one-sided and inclusive; |the mean signed change| per slot and kind
        ok = {"drop_overall": 0.0078125, "favorite_match": -0.046875, "avoid_mismatch": 0.046875}
        assert hc.compare(runs(None, {V5O: ok, V5C: ok}))["predictions"]["5_permutation"]["met"]
        assert hc.compare(runs(None, {V5O: {"drop_overall": -0.5}, V5C: ok}))["predictions"]["5_permutation"]["met"]
        assert not hc.compare(runs(None, {V5O: ok, V5C: {"drop_overall": 0.015625}}))["predictions"]["5_permutation"]["met"]
        cm = hc.compare(runs(None, {V5O: ok, V5C: {"avoid_match": -0.0625}}))
        assert not cm["predictions"]["5_permutation"]["met"]
        assert cm["predictions"]["5_permutation"]["checks"] == {f"s0 {V5O}": True, f"s0 {V5C}": False,
                                                                f"s1 {V5O}": True, f"s1 {V5C}": False}
        with um.patch.object(hc, "P5_DROP", 0.0078125), um.patch.object(hc, "P5_SLOT", 0.046875):
            assert hc.compare(runs(None, {V5O: ok, V5C: ok}))["predictions"]["5_permutation"]["met"]
        xs = runs(None)
        xs[1]["permutations"][V5O]["draws"][0]["donors"] = "other"
        cm = hc.compare(xs)
        assert not cm["permutation"][0][V5O]["donors_agree"] and cm["permutation"][1][V5O]["donors_agree"]
        # prediction 6 follows the swap test of V5·C1 and V6·C1 on long s1
        cm = hc.compare(runs(None))
        s1 = lambda c: cm["secondary"][f"s1 {c}"]["met"]  # noqa: E731
        assert cm["predictions"]["6_swap_s1"]["met"] == (s1(V5C) and s1(V6C))
        # a reproduction miss: the verdicts recomputed with step 9's V3 scores
        s9 = copy.deepcopy(rt)
        s9["device"] = "other"
        s9["eval"]["own_v3_c1"]["H"]["expected"]["overall"] = 0.75                 # V3·O as the job's: g_O unchanged
        s9["eval"]["own_v3_ret"]["H"]["expected"]["overall"] = 0.75 - 2 * q_
        xs = runs(None)
        for x in xs:
            x["step9_run"] = "t9"
        cm = hc.compare(xs, {"step9": {"t9": s9}})
        assert cm["predictions"]["1_reproduces"]["met"] is False
        ch = cm["substituted"]["changed"]
        assert ch["predictions"]["job"]["3_v5_c1"] is False and ch["predictions"]["step9"]["3_v5_c1"] is True
        s9["eval"]["own_v3_ret"]["H"]["expected"]["overall"] = 0.75 + 0.0078125
        cm = hc.compare(xs, {"step9": {"t9": s9}})
        assert cm["predictions"]["1_reproduces"]["met"] is False and "predictions" not in cm["substituted"]["changed"]
        assert not cm["historical"][0]["seeds"][0]["same_device"]


def _fake_lookups(seen=None):
    """hint_walker.greedy_walks for the lookups, reading the prompt's edges: iteration 1 copies the start (⊥ on some
    starts: a copy failure), iteration 2 follows the handoff's edge (the teacher's where given); per start and middle, a
    confident hop, an unsure one, ⊥ or, for query A beside a query B, B's type. p over the 2,048 names and ⊥."""
    from looped_lm.dataset_generation.vocab import ARROW, DEAD_END, TARGETS
    from looped_lm.extrap.retention_data import FIRST_NODE

    def fake(model, prompt, queries, n, iso, amp, bs, dev, p_at=None, top2_at=None, teacher=None):
        assert n == 2 and p_at == 1
        N, Q = queries.shape[:2]
        dec = np.zeros((N, Q, n), dtype=np.int64)
        P = np.zeros((N, Q, 2049), dtype=np.float32)
        for i in range(N):
            tok = prompt[i].tolist()
            t0 = tok.index(TARGETS)
            kid = {}
            for j in range(1, t0, 3):
                assert tok[j + 1] == ARROW
                if tok[j] != tok[j + 2]:
                    kid[tok[j]] = tok[j + 2]
            for q in range(Q):
                s = int(queries[i, q, 0])
                mid = kid.get(s, DEAD_END)
                h = (s * 7 + mid * 13) % 10
                first = DEAD_END if h == 0 else s
                hand = first if teacher is None else int(teacher[i, q, 0])
                if seen is not None:
                    seen.append(teacher is not None)
                if hand == DEAD_END:
                    ans, p = DEAD_END, {DEAD_END: 1.0}
                else:
                    m_ = kid[hand]
                    if h == 1:
                        ans, p = DEAD_END, {DEAD_END: 0.9, m_: 0.1}
                    elif h == 2:
                        other = FIRST_NODE + (m_ - FIRST_NODE + 5) % 2048
                        ans, p = m_, {m_: 0.6, other: 0.4}
                    elif h == 3 and Q == 2 and q == 0:
                        b_ = kid[int(queries[i, 1, 0])]
                        ans, p = b_, {b_: 0.7, m_: 0.3}
                    else:
                        ans, p = m_, {m_: 0.995, DEAD_END: 0.005}
                dec[i, q] = (first, ans)
                for k, v in p.items():
                    P[i, q, k - FIRST_NODE] += v
        return dec, P
    return fake


def test_hint_acquire_runs():
    """Step 11 (hint_acquire.py) on a tiny step 10 run: the lookup prompt (the format, the chains, the real bindings, one
    draw for both assignments, the reshuffle keeping the real chains; each check catches a broken prompt); the lookup
    job (the stored decodes and p, the summary, the forced first handoff, done once); the evaluation (step 10's V6
    scores reproduced; a correct decoded lookup gives V6's key and hints, the swap's follows the key-only flip, the
    reshuffle's unchanged ones are identical; the bound, the error identity, the placebo as the mixture below its
    ceiling; the confidence groups; section 1 with step 10's donors); the refusals; the report; the criteria,
    predictions 2-6 and the readings on edited runs."""
    import contextlib
    import copy
    import io
    import unittest.mock as um
    from looped_lm.dataset_generation.vocab import ARROW, BOS, DEAD_END, TARGETS
    from looped_lm.extrap import hint_acquire as ha
    from looped_lm.extrap import hint_committed as hc
    from looped_lm.extrap import hint_learned as hl
    from looped_lm.extrap import hint_own as ho
    from looped_lm.extrap import hint_pairs as hpr
    from looped_lm.extrap import hint_pilot as hp
    from looped_lm.extrap import hint_stoch as hs
    from looped_lm.extrap import hint_value as hv
    from looped_lm.extrap import hint_walker as hw
    from looped_lm.extrap.exclusion import _unit, load_walker
    from looped_lm.extrap.frozen import rms
    from looped_lm.extrap.retention_data import FIRST_NODE
    V6O, V6C = ha.CELLS
    # the lookup prompt
    A, B, T0, T1 = 11, 40, 77, 91
    p = ha.tree_prompts(3, 5, A, B, (T0, T1), 81, 8)
    assert all(p["checks"].values()) and p == ha.tree_prompts(3, 5, A, B, (T0, T1), 81, 8)
    assert p["main"] != ha.tree_prompts(3, 6, A, B, (T0, T1), 81, 8)["main"]
    tok = p["main"][0]
    assert len(tok) == 1 + 3 * 81 + 1 + 8 and tok[0] == BOS
    t0 = tok.index(TARGETS)
    edges = [(tok[i], tok[i + 2]) for i in range(1, t0, 3)]
    targets = tok[t0 + 1:]
    assert all(tok[i + 1] == ARROW for i in range(1, t0, 3)) and (A, T0) in edges and (B, T1) in edges
    lay = ha.lookup_layout(3, 5, A, B, (T0, T1), 81, 8)
    assert p["main"][1] == ha.render(lay, T1, T0) and p["main"][0] == ha.render(lay, T0, T1)
    assert sum(1 for s, t in edges if s == t) == 9 and edges.count((DEAD_END, DEAD_END)) == 1
    tA, tB = lay["terminals"]
    assert (T0, tA) in edges and (T1, tB) in edges and targets.count(tA) == 1 and len(set(targets)) == 8
    res_ = ha.reshuffled_layout(lay, 3, 5, A, B, (T0, T1), 81, 8)
    assert all(res_["edges"][i] == lay["edges"][i] for i in lay["real_edges"])
    assert all(res_["targets"][i] == lay["targets"][i] for i in lay["real_targets"])
    assert sum(res_["edges"][i] != lay["edges"][i] for i in range(81)) > 30
    ck = lambda t: ha.prompt_checks(t, A, B, T0, T1, 81, 8)  # noqa: E731
    assert all(ck(tok).values())
    par = {t: s for s, t in edges if s != t}
    t_ = next(t for t in targets if t not in (tA, tB))
    m_ = par[t_]
    r_ = par[m_]
    pos = lambda e: 1 + 3 * edges.index(e)  # noqa: E731
    bad = list(tok)
    bad[pos((r_, m_)) + 2] = bad[pos((m_, t_))] = T0                            # a distractor's middle made a type
    assert not ck(bad)["not_types"] or not ck(bad)["chains"]
    bad = list(tok)
    bad[t0 + 1] = bad[t0 + 2]                                                   # a target listed twice
    assert not ck(bad)["targets"]
    bad = list(tok)
    bad[pos((r_, m_)) + 2] = tA                                                 # a root pointed at A's terminal
    assert not ck(bad)["chains"]
    bad = list(tok)
    bad[pos((r_, m_))] = A                                                      # A reused in a distractor
    assert not all(ck(bad).values())
    assert not ha.prompt_checks(tok, A, B, T1, T0, 81, 8)["real"]
    for args in ((3, 5, A, B, (T0, T1), 81, 7), (3, 5, A, A, (T0, T1), 81, 8)):
        try:
            ha.lookup_layout(*args)
            raise AssertionError("refused")
        except ValueError:
            pass
    # the keys: a one-hot p gives the decoded key; V6's key from the observation
    Ee = torch.randn(2049, 16)
    tk = torch.tensor([[FIRST_NODE + 3, DEAD_END], [FIRST_NODE + 7, FIRST_NODE + 2047]])
    oh = torch.nn.functional.one_hot(tk - FIRST_NODE, 2049).float()
    assert torch.equal(ha.continuous_obs(Ee, oh), ha.decoded_obs(Ee, tk))
    assert torch.equal(ha.decoded_obs(Ee, tk)[0, 1], Ee[2048])
    with tempfile.TemporaryDirectory() as d, um.patch.object(hp, "visited_of", _all_visited):
        wd = _tiny_walker(d)
        c1p = _fake_c1(d, wd)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hw.train(hw.WalkerConfig(init=wd, run_name="hw", out_dir=d, steps=2, batch_size=2, check_interval=2,
                                     check_forests=3, score_forests=4, pilot_trees=4, log_interval=1, ckpt_interval=2,
                                     num_workers=0, device="cpu", warmup_steps=2, walker_step=5, eval_bs=2))
        hwd = os.path.join(d, "hw")
        wm = hl.load_hint_walker(hwd, "cpu")[0]
        rk = dict(walker_seeds="0", hint_walker_fmt=hwd, walker_fmt=wd, walker_step=5, num_workers=0, device="cpu",
                  eval_bs=4)
        fake = _oracle_stoch(_share)
        with um.patch.object(hw, "greedy_walks", fake), um.patch.object(hpr, "greedy_walks", fake), \
                um.patch.object(ho, "own_walks", _fake_own_walks(wm.config.width)), \
                um.patch.object(hv, "handoff_walks", _fake_handoff_walks(wm.config.width)), \
                contextlib.redirect_stdout(out):
            hs.build_pools(hs.PoolConfig(walker_seeds="0", hint_walker_fmt=hwd, step4_pool_fmt=os.path.join(d, "none"),
                                         run_fmt="spool_s{s}", out_dir=d, pool_size=32, pool_bs=8, check_trees=8,
                                         score_trees=8, calib_trees=8, num_workers=0, device="cpu", walker_bs=4))
            sp = os.path.join(d, "spool_s0")
            ho.build_records(ho.RecordConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, **rk))
            hv.build_handoff(hv.HandoffConfig(pool_fmt=os.path.join(d, "spool_s{s}"), cutoff=0.9, pool_trees=24,
                                              fit_bs=8, max_epochs=3, **rk))
        jp = os.path.join(sp, hv.HANDOFF_JSON)
        info = json.load(open(jp))
        info["gate"] = True
        json.dump(info, open(jp, "w"))
        kw = dict(walker=wd, c1=c1p, out_dir=d, seed=0, steps=4, batch_size=8, first_check=1, check_interval=2,
                  probe_interval=2, log_interval=1, ckpt_interval=2, num_workers=0, device="cpu", warmup_steps=2,
                  walker_step=5, eval_bs=4, pool=sp, cutoff=0.9, step9_fmt=os.path.join(d, "t_s{s}_r{r}"))
        with contextlib.redirect_stdout(out):
            rk_ = hc.train(hc.CommittedConfig(run_name="k_s0_r0", **kw))
        # the lookup job
        seen = []
        lkw = dict(walker_seeds="0", hint_walker_fmt=hwd, pool_fmt=os.path.join(d, "spool_s{s}"), device="cpu",
                   lookup_bs=3)
        with um.patch.object(hw, "greedy_walks", _fake_lookups(seen)), contextlib.redirect_stdout(out):
            lj = ha.build_lookups(ha.LookupConfig(**lkw))[0]
            assert ha.build_lookups(ha.LookupConfig(**lkw))[0] == lj
        assert "The prompt checks" in out.getvalue() and "The lookups" in out.getvalue()
        assert lj["ok"] and all(x["ok"] for x in lj["checks"].values()) and lj["device"] == "cpu"
        assert any(seen) and not all(seen)
        L = torch.load(os.path.join(sp, ha.LOOKUP_PT), weights_only=False)
        SETS = torch.load(os.path.join(sp, "sets.pt"), weights_only=False)
        N = int(SETS["score"]["valid"].sum())
        tr = L["trees"]
        assert len(tr["A"]) == N and torch.equal(tr["index"], SETS["score"]["valid"].nonzero().squeeze(1))
        assert L["main"]["dec"].shape == (N, 2, 2, 2) and L["main"]["p"].shape == (N, 2, 2049)
        assert L["resh"]["dec"].shape == (N, 2, 2) and L["resh"]["p"].shape == (N, 2, 2049)
        assert L["forced"]["dec"].shape == (N, 2, 2, 2) and "p" not in L["forced"]
        assert torch.allclose(L["main"]["p"].sum(-1), torch.ones(N, 2))
        own = tr["types"]
        top = L["main"]["dec"][:, :, 0, 1]
        sm = lj["summary"]
        assert sm["n_pairs"] == 2 * N and abs(sm["accuracy"] - float((top == own).double().mean())) < 1e-12
        assert sm["errors"] == int((top != own).sum()) == sm["other_type"] + sm["dead_end"] + sm["other_name"]
        assert sm["copy"] < 1 and sm["accuracy"] < 1 and sm["errors"] > 0
        assert sm["swap_follows"] == sm["accuracy"]                             # the swap is the other assignment's lookup
        assert sum(g["n"] for g in sm["groups"].values()) == 2 * N
        assert torch.equal(L["forced"]["dec"][..., 0], L["main"]["dec"][..., 0])   # the decodes: own argmax
        assert sm["forced_accuracy"] >= sm["accuracy"] and sm["forced_accuracy_on_copy_failures"] > 0
        fcopy = L["main"]["dec"][:, :, 0, 0] != tr["A"][:, None]
        assert bool(fcopy.any()) and bool((L["main"]["dec"][:, :, 0, 1][fcopy] == DEAD_END).all())
        assert torch.equal(L["main"]["ptrue"][:, :, 0], L["main"]["p"].gather(-1, (own - FIRST_NODE)[..., None])
                           .squeeze(-1))
        with contextlib.redirect_stdout(out):
            assert ha.lookup_report([sp])["ok"]
        # the evaluation
        akw = dict(walker=wd, c1=c1p, pool=sp, out_dir=d, seed=0, replicate=0, cutoff=0.9,
                   step10_fmt=os.path.join(d, "k_s{s}_r{r}"), walker_step=5, batch_size=8, device="cpu", eval_bs=4)
        with contextlib.redirect_stdout(out):
            r = ha.evaluate(ha.AcquireConfig(run_name="q_s0_r0", **akw))
            assert ha.evaluate(ha.AcquireConfig(run_name="q_s0_r0", **akw)) == r
        assert all(r["checks"].values()) and r["kind"] == "acquire"
        for c in ha.CELLS:
            assert r["eval"][c] == rk_["eval"][c] and r["reproduction"][c]["equal"] and r["reproduction"][c]["holds"]
            e = r["errors"][c]
            assert e["errors"] == sm["errors"] and e["n_pairs"] == 2 * N and abs(e["loss"]) <= e["bound"] + 1e-12
            assert abs(e["identity_residual"]) <= 1e-12
            dl = r["eval"][c]["H"]["expected"]["overall"] - r["acquired"][c]["decoded"]["H"]["expected"]["overall"]
            assert abs(e["loss"] - dl) < 1e-15 and abs(r["acquired"][c]["decoded"]["paired"]["overall"] + dl) < 1e-15
            assert sum(g["n"] for g in r["groups"][c].values()) == 2 * N
            assert all(g["sparse"] for g in r["groups"][c].values())
            cx = r["controls"][c]
            for k in ha.ACQUIRED:
                assert cx[k]["placebo"]["overall"] <= cx["ceiling"] + 1e-9 and abs(cx[k]["placebo"]["residual"]) < 1e-12
            for k, x in r["section1"][c].items():
                assert x["identity_equal"] and x["n"] == r["n_score"] and x["entries"] == list(ha.PERMUTED_ENTRIES[k])
                assert [y["seed"] for y in x["draws"]] == [hc.PERM_SEED + i for i in range(hc.DRAWS)]
                assert x["normal"]["overall"] == r["eval"][c]["H"]["expected"]["overall"]
                assert all(y[f"donor_{sl}_{kd}_abs"] >= abs(y[f"donor_{sl}_{kd}"]) - 1e-12 for y in x["draws"]
                           for sl in hc.SLOTS for kd in ("match", "mismatch"))
        assert r["donors_step10"]["equal"] and len(r["donors_step10"]["here"]) == hc.DRAWS
        assert r["section1"][V6O]["c1"]["draws"][0]["donors"] == r["section1"][V6C]["later"]["draws"][0]["donors"]
        assert r["lookups"] == sm                                                  # every valid tree visited here
        # a correct decoded lookup reproduces V6's key exactly (independently rebuilt)
        model, tt, dt, nn_, _ = load_walker(wd, "cpu", 5)
        E = hp.name_embeddings(model)
        Ee = ha.e_ext(model, E)
        assert torch.equal(Ee[:2048], E) and torch.equal(Ee[2048], model.embed.weight[DEAD_END].float())
        base = torch.randn(N, 3, E.shape[1])
        k6 = ha.v6_keys({"vals": {0: base, 1: base}}, ha.decoded_obs(Ee, own))
        for a in (0, 1):
            assert torch.equal(k6[a], torch.cat([rms(base[:, :1]) * _unit(E[own[:, a] - FIRST_NODE])[:, None],
                                                 base[:, 1:]], 1))
        # the report
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cm = ha.report([os.path.join(d, "q_s0_r0"), os.path.join(d, "none")])
        txt = out.getvalue()
        for s_ in ("The reproduction", "The lookups", "The criteria per acquired key", "The confidence groups",
                   "Section 1", "The predictions", "The reading", "no result.json"):
            assert s_ in txt, s_
        assert cm["predictions"]["1_reproduces"]["met"] is True
        assert cm["predictions"]["2_accuracy"]["met"] is False
        # the refusals: the lookups' checks, their prompts, a failing check, step 10's step
        lp_ = os.path.join(sp, ha.LOOKUP_JSON)
        keep = json.load(open(lp_))
        for edit_ in (lambda x: x.update(ok=False), lambda x: x["prompt_hash"].update(main="0")):
            x = copy.deepcopy(keep)
            edit_(x)
            json.dump(x, open(lp_, "w"))
            try:
                with contextlib.redirect_stdout(out):
                    ha.evaluate(ha.AcquireConfig(run_name="qbad", **akw))
                raise AssertionError("refused")
            except ValueError:
                pass
        json.dump(keep, open(lp_, "w"))
        with um.patch.object(ha, "ceiling", lambda *a_: -1.0), contextlib.redirect_stdout(out):
            try:
                ha.evaluate(ha.AcquireConfig(run_name="qbad", **akw))
                raise AssertionError("refused")
            except RuntimeError:
                pass
        assert not os.path.exists(os.path.join(d, "qbad", "result.json"))
        with um.patch.object(ha, "load_heads", lambda *a_: (_ for _ in ()).throw(ValueError("step"))):
            try:
                ha.evaluate(ha.AcquireConfig(run_name="qbad", **akw))
                raise AssertionError("refused")
            except ValueError:
                pass
        ck10 = os.path.join(d, "k_s0_r0", "ckpt_latest.pt")
        x = torch.load(ck10, weights_only=False)
        x["step"] -= 1
        torch.save(x, os.path.join(d, "k_s0_r0", "ckpt_alt.pt"))
        os.replace(ck10, ck10 + ".keep")
        os.replace(os.path.join(d, "k_s0_r0", "ckpt_alt.pt"), ck10)
        try:
            ha.load_heads(os.path.join(d, "k_s0_r0"), model.config.width, "cpu")
            raise AssertionError("refused")
        except ValueError:
            pass
        os.replace(ck10 + ".keep", ck10)
        # edited runs: the criteria, the pass, predictions 2-6 and the readings
        q_ = 0.0078125

        def edit(s, rep, dec=0.0, cont=0.0, acc=0.99, follow=0.99, resh=0.99, conf=0.0, gain=0.6):
            x = copy.deepcopy(r)
            x.update(seed=s, replicate=rep, run=f"e_s{s}_r{rep}")
            x["lookups"].update(accuracy=acc, swap_follows=follow, reshuffle_unchanged=resh)
            for c in ha.CELLS:
                for e_ in [x["eval"][c]["H"]] + [x["acquired"][c][k]["H"] for k in ha.ACQUIRED]:
                    e_["drop_match"] = 1.0
                    e_["swap"] = {"loss": {"match": 1.0, "mismatch": 1.0}, "reference": {"match": 1.0, "mismatch": 1.0}}
                x["eval"][c]["H"]["expected"]["overall"] = 0.75
                x["acquired"][c]["decoded"]["H"]["expected"]["overall"] = 0.75 - dec
                x["acquired"][c]["continuous"]["H"]["expected"]["overall"] = 0.75 - cont
                x["groups"][c]["confident"]["diff"] = conf
                for sl, kd in ha.INDICATED:
                    x["section1"][c]["c1"]["summary"][f"donor_{sl}_{kd}"]["mean"] = gain
            return x
        runs = lambda **k: [edit(s, i, **k) for s in (0, 1) for i in range(3)]  # noqa: E731
        cm = ha.compare(runs())
        P_ = cm["predictions"]
        assert cm["reading"] == "both" and not cm["binding"] and all(cm["lookups_same"].values())
        assert P_["2_accuracy"]["met"] and P_["3_decoded"]["met"] and P_["4_continuous"]["met"]
        assert P_["5_controls"]["met"] and P_["6_diagnostic"]["met"]
        with um.patch.object(ha, "LOSS_LINE", 2 * q_), um.patch.object(ha, "P4_LINE", q_):
            cm = ha.compare(runs(dec=2 * q_, cont=2 * q_ + q_ / 2, conf=q_))
            assert cm["reading"] == "decoded" and cm["predictions"]["4_continuous"]["met"] is False
            assert cm["predictions"]["4_continuous"]["close"]
            cm = ha.compare(runs(dec=3 * q_, conf=-q_))
            assert cm["reading"] == "continuous" and cm["predictions"]["4_continuous"]["met"]
            cm = ha.compare(runs(dec=3 * q_, cont=3 * q_, conf=2 * q_))
            assert cm["reading"] == "neither" and not cm["predictions"]["4_continuous"]["close"]
        xs = runs(acc=0.98, follow=0.98, resh=0.98, gain=0.5)
        cm = ha.compare(xs)
        assert cm["predictions"]["2_accuracy"]["met"] and cm["predictions"]["5_controls"]["met"]
        assert cm["predictions"]["6_diagnostic"]["met"] and not cm["binding"]
        cm = ha.compare(runs(acc=0.97, follow=0.97, gain=0.49))
        assert not cm["predictions"]["2_accuracy"]["met"] and not cm["predictions"]["5_controls"]["met"]
        assert not cm["predictions"]["6_diagnostic"]["met"] and cm["binding"] and cm["reading"] == "both"
        assert not any(cm["section1"][f"s0 {V6C} c1"]["follows"].values())
        xs = runs()
        xs[4]["lookups"]["copy"] = 0.0
        assert not ha.compare(xs)["lookups_same"][1]
        xs = runs()                                                             # usefulness in 2 of 3 seeds
        xs[0]["acquired"][V6C]["decoded"]["H"]["expected"]["overall"] = 0.6
        cm = ha.compare(xs)
        assert cm["criteria"][f"s0 {V6C} decoded"]["useful"] and cm["passes"][f"{V6C} decoded"]["met"] is False
        assert cm["criteria"][f"s0 {V6C} decoded"]["meets"] == [False, True, True]
        xs = runs()                                                             # the swap on long s1 only
        for x in xs[:3]:
            x["acquired"][V6C]["decoded"]["H"]["swap"]["loss"]["mismatch"] = 0.0
        assert ha.compare(xs)["passes"][f"{V6C} decoded"]["met"] is True
        for x in xs[3:5]:
            x["acquired"][V6C]["decoded"]["H"]["swap"]["loss"]["mismatch"] = 0.0
        cm = ha.compare(xs)
        assert cm["passes"][f"{V6C} decoded"]["met"] is False and cm["reading"] == "continuous"
        xs = runs()
        xs[0]["donors_step10"]["equal"] = False
        assert not ha.compare(xs)["section1"][f"s0 {V6O} c1"]["donors_step10"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
