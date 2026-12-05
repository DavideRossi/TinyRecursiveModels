"""Tests of the p-hop induction code (looped_lm/phop) and the input-injection flag. CPU.

    python tests/looped_lm/test_phop.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from looped_lm.model import LoopedLM, ModelConfig  # noqa: E402
from looped_lm.phop import grid  # noqa: E402
from looped_lm.phop.data import PhopConfig, batch, find1, hops, sample, train_indices  # noqa: E402
from looped_lm.phop.train_phop import PhopStream, parse_args, summarize, train_phop  # noqa: E402


def reference_hop(x, p):
    """hop_p at every position, straight from Definition 4.1 with 1-based positions (⊥ = -1)."""
    X = [None] + list(int(v) for v in x)  # X[1] ... X[n]
    n = len(x)

    def find1_ref(i):
        if i == 0:
            return 0
        return max([0] + [j for j in range(2, i + 1) if X[j - 1] == X[i]])
    out = []
    for i in range(1, n + 1):
        f = i
        for _ in range(p):
            f = find1_ref(f)
        out.append(X[f] if f != 0 else -1)
    return out


def test_hops_match_the_definition():
    """The fast find^1 and hop_p equal the brute-force definition on random sequences with
    repeated neighbours allowed (the fixed point j = i included), for alphabets 2-5 and p = 0 ... 10."""
    rng = np.random.default_rng(0)
    for _ in range(60):
        a, n = int(rng.integers(2, 6)), int(rng.integers(2, 40))
        x = rng.integers(0, a, size=(3, n))
        for p in range(11):
            _, h = hops(x, p)
            for b in range(3):
                assert h[b].tolist() == reference_hop(x[b], p), (x[b].tolist(), p)
    assert hops(np.array([[0, 1, 2]]), 0)[1].tolist() == [[0, 1, 2]]  # hop_0 is the identity
    # the example of Sanford et al. (2024): the 2-hop of "baebcabebdea" at the last position is c
    s = "baebcabebdea"
    x = np.array([[ord(ch) - ord("a") for ch in s]])
    assert chr(hops(x, 2)[1][0, -1] + ord("a")) == "c"
    assert find1(np.array([[0, 1, 0, 1]])).tolist() == [[-1, -1, 1, 2]]


def test_samplers_and_targets():
    """A sample is a pure function of (split, seed, index), different for other indices, seeds and
    splits; no symbol repeats its neighbour; saunshi sequences always have a defined p-hop at the
    last position; targets are hop_p with -1 where undefined (target all) or only the last position
    (target last); a finite training set cycles; batches equal the per-sample computation."""
    cfg = PhopConfig(p=16, alphabet=4, length=256)
    a = sample(cfg, "train", 3, 5)
    assert np.array_equal(a, sample(cfg, "train", 3, 5)) and len(a) == 256 and set(a.tolist()) <= {0, 1, 2, 3}
    assert not np.array_equal(a, sample(cfg, "train", 3, 6)) and not np.array_equal(a, sample(cfg, "train", 4, 5))
    assert not np.array_equal(a, sample(cfg, "eval", 3, 5))
    for i in range(50):
        x = sample(cfg, "train", 0, i)
        assert (x[1:] != x[:-1]).all()
    hard = PhopConfig(p=32, alphabet=4, length=160, sampler="saunshi")  # a 32-hop goes back about 100 positions
    x, y = batch(hard, "train", 1, range(40))
    assert (y[:, -1] >= 0).all()
    for b in range(40):
        assert y[b].tolist() == reference_hop(x[b], 32)
    last = PhopConfig(p=4, alphabet=4, length=50, target="last")
    x, y = batch(last, "eval", 0, range(10))
    assert (y[:, :-1] == -1).all() and y[:, -1].tolist() == [reference_hop(x[b], 4)[-1] for b in range(10)]
    finite = PhopConfig(train_size=10)
    assert train_indices(finite, 3, 4).tolist() == [2, 3, 4, 5] and train_indices(PhopConfig(), 3, 4).tolist() == [12, 13, 14, 15]
    # Undefined hops: the start of the sequence for large p
    x, y = batch(PhopConfig(p=8, length=40), "train", 0, range(20))
    assert (y[:, 0] == -1).all() and (y >= 0).any()


def test_stream_is_worker_independent():
    cfg = PhopConfig(p=2, length=32)
    one = PhopStream(cfg, 0, 4, start=5)
    it = iter(torch.utils.data.DataLoader(one, batch_size=None, num_workers=0))
    a = [next(it) for _ in range(4)]
    it2 = iter(torch.utils.data.DataLoader(PhopStream(cfg, 0, 4, start=5), batch_size=None, num_workers=2))
    b = [next(it2) for _ in range(4)]
    assert all(torch.equal(u[0], v[0]) and torch.equal(u[1], v[1]) for u, v in zip(a, b))
    x, y = batch(cfg, "train", 0, train_indices(cfg, 5, 4))
    assert torch.equal(a[0][0], torch.from_numpy(x))


def test_input_injection_flag():
    """input_injection is on by default and then absent from the saved config; off, n_loops = 1 is
    unchanged and n_loops = 3 is the core applied three times without adding e."""
    c = ModelConfig(vocab_size=8, width=16, num_heads=2, head_dim=8, mlp_hidden=32, core_layers=1, n_loops=3,
                    max_positions=32)
    assert c.input_injection and "input_injection" not in c.to_dict()
    off = ModelConfig.from_dict(dict(c.to_dict(), input_injection=False))
    assert off.to_dict()["input_injection"] is False
    torch.manual_seed(0)
    m_on = LoopedLM(c)
    m_off = LoopedLM(off)
    m_off.load_state_dict(m_on.state_dict())
    tok = torch.randint(0, 8, (2, 10))
    with torch.no_grad():
        cos, sin = m_off.rotary(10)
        x = m_off.embed(tok)
        for _ in range(3):
            x = m_off.core[0](x, cos, sin)
        assert torch.allclose(m_off(tok), m_off.final_norm(x), atol=1e-6)
        assert not torch.allclose(m_on(tok), m_off(tok))
        one_on = LoopedLM(ModelConfig(**dict(c.to_dict(), n_loops=1)))
        one_off = LoopedLM(ModelConfig(**dict(c.to_dict(), n_loops=1, input_injection=False)))
        one_off.load_state_dict(one_on.state_dict())
        assert torch.equal(one_on(tok), one_off(tok))


TINY = ["--width", "32", "--num_heads", "2", "--head_dim", "16", "--mlp_hidden", "64", "--core_layers", "2",
        "--length", "32", "--batch_size", "16", "--eval_samples", "64", "--eval_interval", "10", "--log_interval", "5",
        "--warmup_steps", "5", "--device", "cpu", "--compile", "false", "--num_workers", "0"]


def test_training_writes_results_resumes_and_masks():
    """A short run writes config.json, metrics.jsonl and result.json with the run's metric, and is not
    redone; interrupted (a checkpoint at step 10) and started again it ends at the same weights as an
    uninterrupted run; the loss ignores positions without a target (changing their symbols' targets
    to -1 elsewhere does not change it); target last reports acc_last as its metric."""
    from looped_lm.phop.train_phop import loss_on
    with tempfile.TemporaryDirectory() as d:
        cfg, mc = parse_args(TINY + ["--run_name", "a", "--out_dir", d, "--p", "2", "--steps", "20", "--ckpt_interval", "10"])
        res = train_phop(cfg, mc)
        assert set(os.listdir(os.path.join(d, "a"))) >= {"config.json", "metrics.jsonl", "result.json", "ckpt_latest.pt"}
        assert res["metric"] == "eval/acc_all" and res["end_step"] == 20 and 0 <= res["final"] <= 1
        assert train_phop(cfg, mc) == res  # done: not redone
        # resume: a run interrupted at step 10 (its checkpoint, no result) continues to the same weights
        cfg2, _ = parse_args(TINY + ["--run_name", "b", "--out_dir", d, "--p", "2", "--steps", "20", "--ckpt_interval", "10"])
        assert train_phop(cfg2, mc, stop_after=10)["interrupted_at"] == 10
        assert not os.path.exists(os.path.join(d, "b", "result.json"))
        assert torch.load(os.path.join(d, "b", "ckpt_latest.pt"), weights_only=False)["step"] == 10
        assert train_phop(cfg2, mc)["final"] == res["final"]
        wa = torch.load(os.path.join(d, "a", "ckpt_latest.pt"), weights_only=False)["model"]
        wb = torch.load(os.path.join(d, "b", "ckpt_latest.pt"), weights_only=False)["model"]
        assert all(torch.allclose(wa[k], wb[k], atol=1e-6) for k in wa)
        cfg4, _ = parse_args(TINY + ["--run_name", "c", "--out_dir", d, "--p", "2", "--steps", "10", "--target", "last",
                                     "--sampler", "saunshi"])
        assert train_phop(cfg4, mc)["metric"] == "eval/acc_last"
    model = LoopedLM(ModelConfig(vocab_size=4, width=16, num_heads=2, head_dim=8, mlp_hidden=32, core_layers=1,
                                 max_positions=32))
    x, y = batch(PhopConfig(p=2, length=32), "train", 0, range(4))
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    l1, logits = loss_on(model, x, y)
    m = y >= 0
    assert torch.allclose(l1, torch.nn.functional.cross_entropy(logits[m], y[m]))


def test_summary_and_early_stop():
    """summarize: the first steps at the success and stop thresholds, the final value, success, and
    the loss trend over the last 2,000 steps; a run whose metric stays at 1.0 stops early, stop_extra
    steps after its third evaluation at the threshold."""
    cfg, _ = parse_args(["--steps", "6000"])
    rows = [{"step": s, "train/loss": 1.0 - s / 10000} for s in range(100, 6001, 100)]
    rows += [{"step": s, "eval/acc_all": min(1.0, s / 4000)} for s in range(500, 6001, 500)]
    r = summarize(rows, cfg, 6000, False)
    assert r["steps_to_success"] == 4000 and r["steps_to_stop_threshold"] == 4000 and r["final"] == 1.0 and r["success"]
    assert r["loss_decreasing"] and r["loss_rel_drop"] > 0.01
    flat = summarize([{"step": s, "train/loss": 1.0} for s in range(100, 6001, 100)] + [{"step": 6000, "eval/acc_all": 0.5}],
                     cfg, 6000, False)
    assert not flat["success"] and not flat["loss_decreasing"]
    import looped_lm.phop.train_phop as tp
    real = tp.evaluate
    # a stand-in for the evaluation: always 1.0
    tp.evaluate = lambda *a, **k: {"eval/acc_all": 1.0, "eval/acc_last": 1.0, "eval/loss_all": 0.0,
                                   "eval/loss_last": 0.0, "eval/n_all": 1, "eval/n_last": 1}
    try:
        with tempfile.TemporaryDirectory() as d:
            cfg, mc = parse_args(TINY + ["--run_name", "e", "--out_dir", d, "--p", "1", "--steps", "100",
                                         "--stop_logs", "3", "--stop_extra", "20"])
            res = train_phop(cfg, mc)
        assert res["stopped_early"] and res["end_step"] == 50  # threshold met at 30 (evals 10, 20, 30), +20
    finally:
        tp.evaluate = real


def test_adafactor_step_abort_and_smoke():
    """Adafactor: with adafactor_scale false (the default) the first step moves every element of a
    1-D parameter by exactly lr; with true by lr x RMS(parameter) (torch's default, the cause of the
    first validation's failure). The abort rule ends a long run at abort_step when the training
    loss is within abort_tolerance of ln(alphabet), with the reason in result.json (and not with a
    tolerance of 0, nor at the cap); a smoke test (stop_after) writes smoke.json and no result."""
    import math
    from looped_lm.phop.train_phop import make_optimizer

    class One(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.full((50,), 0.02))
    for scale, expected in ((False, 1e-3), (True, 1e-3 * 0.02)):
        cfg, _ = parse_args(["--lr", "1e-3", "--adafactor_scale", str(scale).lower()])
        m = One()
        opt = make_optimizer(m, cfg)
        before = m.w.detach().clone()
        m.w.grad = torch.randn(50)
        opt.step()
        delta = (m.w.detach() - before).abs()
        assert torch.allclose(delta, torch.full((50,), expected), rtol=1e-3), (scale, delta[:3])
    with tempfile.TemporaryDirectory() as d:
        cfg, mc = parse_args(TINY + ["--run_name", "ab", "--out_dir", d, "--p", "2", "--steps", "60",
                                     "--abort_step", "20", "--abort_tolerance", "1.0"])
        res = train_phop(cfg, mc)
        assert res["end_step"] == 20 and "within 100% of chance" in res["abort_reason"]
        assert res["status"].startswith("aborted: inconclusive") and not res["success"]
        assert parse_args([])[0].abort_tolerance == 0.02
        rows = [json.loads(l) for l in open(os.path.join(d, "ab", "metrics.jsonl"))]
        assert any("abort" in r for r in rows) and any("eval/acc_all" in r and r["step"] == 20 for r in rows)
        cfg, mc = parse_args(TINY + ["--run_name", "no", "--out_dir", d, "--p", "2", "--steps", "30",
                                     "--abort_step", "20", "--abort_tolerance", "0"])
        res = train_phop(cfg, mc)
        assert res["abort_reason"] is None and res["status"] == "completed"
        cfg, mc = parse_args(TINY + ["--run_name", "cap", "--out_dir", d, "--p", "2", "--steps", "20",
                                     "--abort_step", "20", "--abort_tolerance", "1.0"])
        assert train_phop(cfg, mc)["abort_reason"] is None  # at the cap: no abort
        cfg, mc = parse_args(TINY + ["--run_name", "sm", "--out_dir", d, "--p", "2", "--steps", "100",
                                     "--stop_after", "15"])
        out = train_phop(cfg, mc)
        smoke = json.load(open(os.path.join(d, "sm", "smoke.json")))
        assert out["interrupted_at"] == smoke["step"] == 15 and abs(smoke["chance"] - math.log(4)) < 1e-12
        assert set(smoke) >= {"train_loss_last_200", "left_chance", "eval"}
        assert smoke["metric"] == "eval/acc_all" and smoke["passed"] == (smoke["eval"]["eval/acc_all"] >= 0.9)
        assert not os.path.exists(os.path.join(d, "sm", "result.json"))


def test_grid_rule_names_and_report():
    """The two ladders (every effective depth 2-8 has a fixed and a looped model), run names, the
    predicted thresholds 2 ... 7 for p = 1 ... 32, the skip-larger-p rule (all seeds failed or skipped
    at the previous p, not before), and a report over hand-written results."""
    assert [grid.effective_depth(f"L{L}") for L in range(1, 9)] == list(range(1, 9))
    assert [grid.effective_depth(f"loop1x{n}") for n in range(2, 9)] == list(range(2, 9))
    assert [grid.threshold(p) for p in grid.P_VALUES] == [2, 3, 4, 5, 6, 7]
    opts = grid.options("loop1x4", 8, 2, "/tmp/x")
    cfg, mc = parse_args(opts)
    assert (mc.core_layers, mc.n_loops, mc.input_injection, mc.width, mc.num_heads, mc.mlp_hidden) == (1, 4, True, 128, 8, 512)
    assert (cfg.p, cfg.seed, cfg.steps, cfg.optimizer, cfg.lr, cfg.warmup_steps, cfg.target) == \
        (8, 2, 20000, "adafactor", 1e-3, 2000, "all") and cfg.run_name == "loop1x4_p8_s2"
    with tempfile.TemporaryDirectory() as d:
        def put(model, p, s, success, extra=None):
            os.makedirs(os.path.join(d, grid.run_name(model, p, s)), exist_ok=True)
            with open(os.path.join(d, grid.run_name(model, p, s), "result.json"), "w") as f:
                json.dump(dict({"success": success, "final": 0.95 if success else 0.4, "steps_to_success": 3000,
                                "loss_decreasing": True, "loss_rel_drop": 0.05}, **(extra or {})), f)
        assert not grid.should_skip(d, "L2", 1)
        for s in grid.SEEDS:
            put("L2", 1, s, s == 0)
        assert not grid.should_skip(d, "L2", 2)  # one seed succeeded at p = 1
        for s in grid.SEEDS:
            put("L2", 2, s, False)
        assert grid.should_skip(d, "L2", 4)
        grid.run("L2", 4, grid.SEEDS, d)  # writes skip.json, trains nothing
        assert all(grid.status(d, "L2", 4, s) == "skipped" for s in grid.SEEDS) and grid.should_skip(d, "L2", 8)
        summary = grid.report(d)
        assert summary["L2"]["largest_p_any_seed"] == 1 and summary["L2"]["largest_p_solved"] == 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
