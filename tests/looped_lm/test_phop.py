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
        # mixed k: the stop value is the lowest accuracy over k; one k at 0.98 holds the run to the cap
        for low, stops in ((0.98, False), (0.995, True)):
            tp.evaluate = lambda *a, low=low, **k: {"eval/acc_all": 1.0, "eval/acc_last": 1.0, "eval/loss_all": 0.0,
                                                    "eval/loss_last": 0.0, "eval/n_all": 1, "eval/n_last": 1,
                                                    **{f"eval/acc_k{j}": (low if j == 2 else 1.0) for j in range(4)}}
            with tempfile.TemporaryDirectory() as d:
                cfg, mc = parse_args(TINY + ["--run_name", "e", "--out_dir", d, "--k_max", "3", "--steps", "100",
                                             "--stop_logs", "3", "--stop_extra", "20"])
                res = train_phop(cfg, mc)
            assert res["stopped_early"] == stops and res["end_step"] == (50 if stops else 100)
            assert res["steps_to_stop_threshold"] == (10 if stops else None)
            assert tp.stop_value({f"eval/acc_k{j}": (low if j == 2 else 1.0) for j in range(4)}, cfg) == low
        # the plateau stop: progress = largest k changes, or some k's accuracy moves by > delta from the anchor
        seq = {10: [1, .5, .1, .1], 20: [1, .53, .1, .1], 30: [1, .56, .1, .1], 40: [1, .57, .1, .1],
               50: [1, .58, .1, .1], 60: [1, .95, .1, .1], 70: [1, .95, .1, .1]}
        hist = sorted(seq.items())
        assert tp.last_progress(hist[:2], 0.9, 0.05) == 10  # 0.03: not progress
        assert tp.last_progress(hist[:3], 0.9, 0.05) == 30  # 0.06 from the anchor (10): progress
        assert tp.last_progress(hist, 0.9, 0.05) == 60 and tp.last_progress([], 0.9, 0.05) is None
        rows = [{"step": s, **{f"eval/acc_k{j}": a for j, a in enumerate(v)}} for s, v in hist]
        assert tp.eval_history(rows + [{"step": 20, **{f"eval/acc_k{j}": 0.0 for j in range(4)}}], 3, 40)[1] == (20, [0.0] * 4)
        calls = {"n": 0}

        def stand_in(*a, **k):  # step 10 * n: seq above, then flat
            calls["n"] += 1
            v = seq.get(10 * calls["n"], seq[70])
            return {"eval/acc_all": 1.0, "eval/acc_last": 1.0, "eval/loss_all": 0.0, "eval/loss_last": 0.0,
                    "eval/n_all": 1, "eval/n_last": 1, **{f"eval/acc_k{j}": a for j, a in enumerate(v)}}
        tp.evaluate = stand_in
        with tempfile.TemporaryDirectory() as d:
            cfg, mc = parse_args(TINY + ["--run_name", "pl", "--out_dir", d, "--k_max", "3", "--steps", "200",
                                         "--plateau_window", "40", "--min_lr_ratio", "1.0"])
            res = train_phop(cfg, mc)
            assert (res["stop_reason"], res["end_step"], res["last_progress_step"], res["flat_steps"]) == \
                ("plateau", 100, 60, 40)
            assert tp.stop_reason({"stopped_early": True}) == "all_solved" and tp.stop_reason({}) == "cap"
            # extension: a run that ended at its cap goes on with a larger --steps (constant lr only)
            calls["n"] = 0
            base = TINY + ["--out_dir", d, "--k_max", "3", "--min_lr_ratio", "1.0"]
            cfg, mc = parse_args(base + ["--run_name", "x", "--steps", "30"])
            assert train_phop(cfg, mc)["stop_reason"] == "cap"
            cfg, mc = parse_args(base + ["--run_name", "x", "--steps", "50"])
            res = train_phop(cfg, mc)
            assert (res["stop_reason"], res["end_step"]) == ("cap", 50)
            assert json.load(open(os.path.join(d, "x", "config.json")))["train"]["steps"] == 50
            steps = [r["step"] for r in map(json.loads, open(os.path.join(d, "x", "metrics.jsonl"))) if "eval/acc_k0" in r]
            assert steps == [10, 20, 30, 40, 50]
            cfg, mc = parse_args(base + ["--run_name", "x", "--steps", "70", "--min_lr_ratio", "0.1"])
            assert train_phop(cfg, mc)["end_step"] == 50  # the schedule depends on --steps: not extended
            cfg, mc = parse_args(base + ["--run_name", "pl", "--steps", "400", "--plateau_window", "40"])
            assert train_phop(cfg, mc)["end_step"] == 100  # ended by the plateau stop, same window: not extended
            # ... with the window off it goes on to the cap, and records its earlier end
            cfg, mc = parse_args(base + ["--run_name", "pl", "--steps", "140", "--plateau_window", "0"])
            res = train_phop(cfg, mc)
            assert (res["stop_reason"], res["end_step"], res["last_progress_step"], res["flat_steps"]) == \
                ("cap", 140, 60, 80)
            assert res["extended_from"] == [{"end_step": 100, "stop_reason": "plateau"}]
            steps = [r["step"] for r in map(json.loads, open(os.path.join(d, "pl", "metrics.jsonl"))) if "eval/acc_k0" in r]
            assert steps == list(range(10, 150, 10))
            cfg, mc = parse_args(base + ["--run_name", "pl", "--steps", "160"])
            assert train_phop(cfg, mc)["extended_from"] == [{"end_step": 100, "stop_reason": "plateau"},
                                                            {"end_step": 140, "stop_reason": "cap"}]
        # extendable: a larger --steps, and a cap, or a plateau stop the new window would not repeat at once
        plat = {"stop_reason": "plateau", "end_step": 100, "last_progress_step": 60}
        mk = lambda **o: tp.PhopTrainConfig(**{"steps": 200, **o})  # noqa: E731
        assert tp.extendable(plat, mk(plateau_window=0)) and tp.extendable(plat, mk(plateau_window=50))
        assert not tp.extendable(plat, mk(plateau_window=40)) and not tp.extendable(plat, mk(steps=100, plateau_window=0))
        assert tp.extendable({"stop_reason": "cap", "end_step": 100}, mk())
        assert not tp.extendable({"stop_reason": "all_solved", "end_step": 100}, mk())
        assert tp.solved_ks([1, .95, .5, .92, .91, .1, .9], 0.9) == [0, 1, 3, 4, 6]
        assert tp.k_ranges([0, 1, 3, 4, 6]) == "0-1,3-4,6" and tp.k_ranges([]) == "-" and tp.k_ranges([5]) == "5"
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


def test_mixed_k_data():
    """Mixed k (Sanford et al.'s protocol): each sample is its k token then the symbols; k is uniform
    in 0 ... k_max; the targets are -1 at the k token and hop_k of the symbols (as hops at that k);
    a sample is a pure function of (split, seed, index), the same alone and in any batch."""
    c = PhopConfig(k_max=6, length=40)
    assert (c.vocab_size, c.seq_len) == (11, 41)
    x, y = batch(c, "train", 3, range(600))
    ks = x[:, 0] - 4
    assert x.shape == y.shape == (600, 41) and ks.min() == 0 and ks.max() == 6
    assert np.bincount(ks).min() > 600 / 7 * 0.6  # every k present, about uniformly
    assert (y[:, 0] == -1).all() and (x[:, 1:] < 4).all() and (x[:, 2:] != x[:, 1:-1]).all()
    for b in range(0, 600, 37):
        assert (y[b, 1:] == hops(x[b:b + 1, 1:], int(ks[b]))[1][0]).all()
    x2, y2 = batch(c, "train", 3, [5, 1])
    assert (x2[0] == x[5]).all() and (y2[1] == y[1]).all() and (sample(c, "train", 3, 5) == x[5]).all()
    assert not (batch(c, "eval", 3, [5])[0][0] == x[5]).all()
    try:
        PhopConfig(k_max=4, sampler="saunshi")
        raise AssertionError("saunshi with mixed k must be refused")
    except ValueError:
        pass
    # skewed (the OOD set): no repeated neighbours, rare symbols rarer, pure; find_mixed's pointers
    from looped_lm.phop.data import find_mixed
    sk = PhopConfig(k_max=6, length=40, sampler="skewed", freqs=(0.45, 0.45, 0.05, 0.05))
    xs, ys = batch(sk, "eval", 2, range(300))
    s = xs[:, 1:]
    assert (s[:, 1:] != s[:, :-1]).all() and np.bincount(s.ravel(), minlength=4)[2:].sum() < 0.25 * s.size
    assert (batch(sk, "eval", 2, [7])[0][0] == xs[7]).all()
    ptr, yy = find_mixed(s, xs[:, 0] - 4)
    assert (yy == ys[:, 1:]).all() and (np.where(ptr >= 0, np.take_along_axis(s, np.maximum(ptr, 0), 1), -1) == yy).all()
    for bad in [dict(freqs=(0.5, 0.5)), dict(freqs=(1, 1, 0, 1))]:
        try:
            PhopConfig(sampler="skewed", **bad)
            raise AssertionError(f"skewed with {bad} must be refused")
        except ValueError:
            pass


def test_linear_injection_and_loop_states():
    """injection "linear": W [s ; e] with W = [I, I] / 2 at init, excluded from weight decay, 2 d^2
    more parameters, saved in the config (and "add" absent at its default); the forward pass equals
    the loop written out; loop_states returns e and one state per iteration, and with additive
    injection s_i - (i-1) e stays small at init (the copies of e accumulate); loop_stats reports it."""
    from looped_lm.phop.train_phop import loop_stats
    from looped_lm.train import param_groups
    base = dict(vocab_size=8, width=16, num_heads=2, head_dim=8, mlp_hidden=32, core_layers=1, n_loops=3, max_positions=32)
    lin = ModelConfig(**base, injection="linear")
    assert lin.to_dict()["injection"] == "linear" and "injection" not in ModelConfig(**base).to_dict()
    assert not ModelConfig(**dict(base, n_loops=1), injection="linear").linear_injection
    torch.manual_seed(0)
    m = LoopedLM(lin)
    assert m.num_params() == lin.expected_num_params() == LoopedLM(ModelConfig(**base)).num_params() + 2 * 16 * 16
    eye = torch.eye(16)
    assert torch.equal(m.inject.weight, torch.cat([eye, eye], 1) / 2)
    decayed = {id(p) for p in param_groups(m, 0.1)[0]["params"]}
    assert id(m.inject.weight) not in decayed
    tok = torch.randint(0, 8, (2, 10))
    with torch.no_grad():
        cos, sin = m.rotary(10)
        e = m.embed(tok)
        x = m.core[0](e, cos, sin)
        for _ in range(2):
            x = m.core[0](m.inject(torch.cat([x, e], -1)), cos, sin)
        assert torch.allclose(m(tok), m.final_norm(x), atol=1e-6)
        e2, states = m.loop_states(tok)
        assert torch.equal(e2, e) and len(states) == 3 and torch.allclose(states[-1], x, atol=1e-6)
        add = LoopedLM(ModelConfig(**dict(base, n_loops=4)))
        e, states = add.loop_states(tok)
        for i, s in enumerate(states, 1):  # i copies of e, plus the core's small output at init
            assert (s - i * e).pow(2).mean().sqrt() < 0.2 * i * e.pow(2).mean().sqrt()
    st = loop_stats(add, tok)
    assert len(st["rms"]) == 4 and 3.5 < st["rms_ratio"][-1] < 4.5 and st["cos_e"][-1] > 0.95


def test_learned_positions():
    """positions "learned": a position embedding added to the tokens' (max_positions x d more
    parameters, in the saved config, "rope" absent at its default), no rotary (the forward pass
    equals the blocks run with cos = 1, sin = 0, i.e. no rotation); positions matter; the grid's
    L<d>_abs models use it."""
    base = dict(vocab_size=8, width=16, num_heads=2, head_dim=8, mlp_hidden=32, core_layers=2, max_positions=12)
    c = ModelConfig(**base, positions="learned")
    assert c.to_dict()["positions"] == "learned" and "positions" not in ModelConfig(**base).to_dict()
    torch.manual_seed(0)
    m = LoopedLM(c)
    assert m.num_params() == c.expected_num_params() == LoopedLM(ModelConfig(**base)).num_params() + 12 * 16
    tok = torch.randint(0, 8, (2, 10))
    with torch.no_grad():
        x = m.embed(tok) + m.pos_embed.weight[:10]
        one, zero = torch.ones(10, 8), torch.zeros(10, 8)
        for blk in m.core:
            x = blk(x, one, zero)
        assert torch.allclose(m(tok), m.final_norm(x), atol=1e-6)
        same = torch.full((1, 10), 3)
        out = m(same)
        assert not torch.allclose(out[0, 4], out[0, 7], atol=1e-4)  # same token, different positions
    _, mc = parse_args(grid.options("L4_abs", 0, "/tmp/x"))
    assert mc.positions == "learned" and mc.core_layers == 4 and grid.effective_depth("L4_abs") == 4


def test_mixed_k_training_and_per_k_metrics():
    """A mixed-k run: the model's vocabulary holds the k tokens and its positions the prefix; the
    loss and predictions use the alphabet's logits only; the evaluation reports acc_k{k} matching
    a direct count; result.json has acc_per_k, largest_k_solved and first_step_solved_k; a looped
    run writes loop_stats.json at init and at the end. largest_k_solved stops at the first k below
    the threshold."""
    from looped_lm.phop.train_phop import evaluate, largest_k_solved, loss_spikes
    assert largest_k_solved([1, .95, .91, .5, .99], 0.9) == 2 and largest_k_solved([.5, 1], 0.9) == -1
    assert largest_k_solved([1, 1, 1], 0.9) == 2
    logged = [{"step": s, "train/loss": v, "train/loss_max": 2 * v}
              for s, v in [(900, 1.0), (1000, 2.0), (1100, 0.5), (1200, 0.59), (1300, 0.61), (1400, 0.9)]]
    assert loss_spikes(logged) == [(1400, 0.9, 0.61, 1.8)]  # after step 1000, > 20% above the previous window
    tiny = [{"step": s, "train/loss": v} for s, v in [(2000, 0.001), (2100, 0.002), (2200, 0.06)]]
    assert loss_spikes(tiny) == [(2200, 0.06, 0.002, None)]  # doubling at 1e-3 is not a spike (floor 0.05 nats)
    with tempfile.TemporaryDirectory() as d:
        cfg, mc = parse_args(TINY + ["--run_name", "m", "--out_dir", d, "--k_max", "3", "--steps", "20",
                                     "--n_loops", "2", "--core_layers", "1", "--optimizer", "adamw", "--lr", "3e-3"])
        res = train_phop(cfg, mc)
        assert len(res["acc_per_k"]) == 4 and -1 <= res["largest_k_solved"] <= 3 and len(res["first_step_solved_k"]) == 4
        model_cfg = json.load(open(os.path.join(d, "m", "config.json")))["model"]
        assert (model_cfg["vocab_size"], model_cfg["max_positions"]) == (8, 33)
        stats = json.load(open(os.path.join(d, "m", "loop_stats.json")))
        assert set(stats) == {"init", "final", "max_rms_ratio", "max_rms_ratio_step"} and len(stats["final"]["rms"]) == 2
        assert res["loop_stats"] == stats and isinstance(res["loss_spikes"], list)
        rows = [json.loads(line) for line in open(os.path.join(d, "m", "metrics.jsonl"))]
        seen = [max(r["loop/rms_ratio"]) for r in rows if "loop/rms_ratio" in r]
        assert len(seen) == 2 and stats["max_rms_ratio"] == max(seen)  # evaluations at steps 10 and 20
        assert all("train/loss_max" in r for r in rows if "train/loss" in r)
        ck = torch.load(os.path.join(d, "m", "ckpt_latest.pt"), weights_only=False)
        # the probe's CLI: the skewed set needs one weight per symbol, skipped otherwise
        from looped_lm.phop import probe
        path = os.path.join(d, "m", "ckpt_latest.pt")
        for freqs, skipped in ((["0.5", "0.5"], True), (["0.4", "0.4", "0.1", "0.1"], False)):
            probe.main([path, "--samples", "32", "--bin", "5", "--freqs"] + freqs)
            out = json.load(open(os.path.join(d, "m", "probe_ckpt_latest.json")))
            assert (out["skewed"] is None) == skipped and out["in"]["bin_width"] == 5
        # --loops: counts relative to the trained n (2), repeats dropped; n reproduces the probe
        assert [probe.loops_value(s, 4) for s in ("n", "n+1", "n+2", "2n", "2n-1", "7")] == [4, 5, 6, 8, 7, 7]
        probe.main([path, "--loops", "n", "n+1", "2n", "n+2", "--samples", "32", "--bin", "5"])
        lp = json.load(open(os.path.join(d, "m", "probe_ckpt_latest_loops.json")))
        assert lp["n_loops"] == 2 and list(lp["by_loops"]) == ["2", "3", "4"]  # 2n = n+2 = 4
        assert lp["by_loops"]["2"]["acc_per_k"] == out["in"]["acc_per_k"]
        m3 = probe.load(path, 3)[0]  # the same weights, the core applied three times
        xs = torch.from_numpy(batch(cfg.data(), "eval", 1, range(4))[0])
        with torch.no_grad():
            e, cos, sin = m3.inputs(xs)
            s = e
            for i in range(3):
                s = m3.inject_input(s, e) if i else s
                for blk in m3.core:
                    s = blk(s, cos, sin, None)
            assert torch.allclose(m3(xs), m3.final_norm(s), atol=1e-6) and m3.config.n_loops == 3
        rep = probe.loops_report(d)["m"]
        base = set(k for k, a in enumerate(lp["by_loops"]["2"]["acc_per_k"]) if a >= 0.9)
        for N in (3, 4):
            S = set(rep["by_loops"][N]["solved"])
            assert rep["by_loops"][N]["lost"] == sorted(base - S) and rep["by_loops"][N]["gained"] == sorted(S - base)
        probe.print_loops(probe.loops_report(d))
    model = LoopedLM(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    x, y = batch(cfg.data(), "eval", 1, range(64))
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    ev = evaluate(model, x, y, "cpu", False, classes=4, k_max=3)
    with torch.no_grad():
        full = model.head(model(x))
        pred = full[..., :4].argmax(-1)
    assert full.shape[-1] == 8
    for k in range(4):
        rows = x[:, 0] == 4 + k
        m = (y >= 0) & rows[:, None]
        assert ev[f"eval/n_k{k}"] == int(m.sum())
        assert abs(ev[f"eval/acc_k{k}"] - float((pred[m] == y[m]).float().mean())) < 1e-6  # float32 mean
    # the probe: per k as the training evaluation on the same held-out set; the distance bins add up
    from looped_lm.phop.probe import probe_set
    from looped_lm.phop.train_phop import EVAL_SEED
    data = cfg.data()
    pr = probe_set(model, data, EVAL_SEED, cfg.eval_samples, 5)
    ex, ey = batch(data, "eval", EVAL_SEED, range(cfg.eval_samples))
    ev = evaluate(model, torch.from_numpy(ex), torch.from_numpy(ey), "cpu", False, classes=4, k_max=3)
    assert all(abs(pr["acc_per_k"][k] - ev[f"eval/acc_k{k}"]) < 1e-9 for k in range(4))
    assert pr["n_per_k"] == [ev[f"eval/n_k{k}"] for k in range(4)]
    assert [sum(r) for r in pr["n_per_k_bin"]] == pr["n_per_k"] and sum(pr["n_per_bin"]) == sum(pr["n_per_k"][1:])
    assert pr["n_per_k_bin"][0][1:] == [0] * (len(pr["bins"]) - 1)  # k = 0 lands where it starts


def test_grid_models_options_and_report():
    """The ladders (every effective depth 2-8 has a fixed model and looped ones in three injection
    variants), the bound 2^(d-1) - 1, a run's options (COMMON, the validation preset, overrides),
    and the report over hand-written results: largest k per seed, beyond-bound flags, the
    validation against Sanford et al. (one-sided, tolerance 0.05)."""
    assert [grid.effective_depth(f"L{L}") for L in range(1, 9)] == list(range(1, 9))
    for suffix in ("", "_noinj", "_lin"):
        assert [grid.effective_depth(f"loop1x{n}{suffix}") for n in range(2, 9)] == list(range(2, 9))
    assert [grid.bound(d) for d in (2, 4, 5, 6, 7)] == [1, 7, 15, 31, 63]
    cfg, mc = parse_args(grid.options("loop1x6_lin", 2, "/tmp/x"))
    assert (mc.core_layers, mc.n_loops, mc.injection, mc.width, mc.num_heads, mc.head_dim, mc.mlp_hidden) == \
        (1, 6, "linear", 128, 4, 32, 512)
    assert (cfg.k_max, cfg.length, cfg.optimizer, cfg.lr, cfg.beta2, cfg.weight_decay, cfg.warmup_steps,
            cfg.min_lr_ratio, cfg.steps, cfg.stop_logs, cfg.seed, cfg.run_name) == \
        (32, 256, "adamw", 3e-4, 0.999, 0.01, 1000, 0.1, 50000, 0, 2, "loop1x6_lin_s2")
    _, mc = parse_args(grid.options("loop1x6_noinj", 0, "/tmp/x"))
    assert not mc.input_injection
    cfg, _ = parse_args(grid.options("L4", 0, "/tmp/x") + grid.VALIDATION)
    assert (cfg.k_max, cfg.length, cfg.steps) == (16, 98, 50000)
    cfg, mc = parse_args(grid.options("loop1x3_noinj", 1, "/tmp/x") + grid.PRESETS["a16"])
    assert (cfg.alphabet, cfg.length, cfg.k_max, cfg.steps, cfg.stop_logs, cfg.stop_threshold, cfg.stop_extra,
            cfg.num_workers, cfg.lr) == (16, 512, 16, 50000, 3, 0.99, 2000, 7, 3e-4)
    assert grid.PRESETS["validation"] == grid.VALIDATION
    cfg, _ = parse_args(grid.options("L5", 0, "/tmp/x") + grid.PRESETS["a16_long"])
    assert (cfg.alphabet, cfg.length, cfg.min_lr_ratio, cfg.steps, cfg.plateau_window, cfg.plateau_delta,
            cfg.stop_logs, cfg.stop_threshold) == (16, 512, 1.0, 200000, 40000, 0.05, 3, 0.99)
    import looped_lm.phop.grid as g
    seen = []
    real_run, g.run = g.run, lambda model, seeds, out_dir, extra=(): seen.append((model, list(seeds), out_dir, list(extra)))
    try:  # the CLI: --preset a16, --validation = --preset validation, overrides after the preset
        g.main(["run", "L2", "--seeds", "0", "--out_dir", "o", "--preset", "a16", "--steps", "100"])
        g.main(["run", "L2", "--seeds", "1", "--validation"])
        assert seen[0] == ("L2", [0], "o", grid.A16 + ["--steps", "100"]) and seen[1][3] == grid.VALIDATION
    finally:
        g.run = real_run
    assert grid.SANFORD[4][4] == 0.985 and grid.SANFORD[6][16] == 0.938
    with tempfile.TemporaryDirectory() as d:
        def put(model, s, accs):
            os.makedirs(os.path.join(d, grid.run_name(model, s)), exist_ok=True)
            from looped_lm.phop.train_phop import largest_k_solved
            with open(os.path.join(d, grid.run_name(model, s), "result.json"), "w") as f:
                json.dump({"acc_per_k": accs, "largest_k_solved": largest_k_solved(accs, 0.9),
                           "loss_decreasing": False, "loss_rel_drop": 0.0}, f)
        for s in range(3):
            put("L4", s, [min(1.0, a + 0.01) for a in grid.SANFORD[4]])  # better than theirs: passes
            put("L5", s, [a - (0.1 if k == 12 else 0) for k, a in enumerate(grid.SANFORD[5])])  # 0.1 below at k = 12
        put("L2", 0, [1.0, 1.0, 0.95] + [0.3] * 14)  # k <= 2 solved at depth 2: beyond the bound 1
        assert grid.choose_injection(grid.collect(d))["chosen"] is None  # no looped runs yet
        for s in range(3):  # the injection rule: largest mean largest_k_solved, a tie -> no injection
            put("loop1x6", s, [1.0] * (8 + s) + [0.5] * (9 - s))       # k = 7, 8, 9: mean 8
            put("loop1x6_lin", s, [1.0] * 9 + [0.5] * 8)                # k = 8: mean 8
            put("loop1x6_noinj", s, [1.0] * 6 + [0.5] * 11)             # k = 5: mean 5
        choice = grid.choose_injection(grid.collect(d))
        assert choice["means"] == {"": 8, "_noinj": 5, "_lin": 8} and choice["tie"] and choice["chosen"] == "_noinj"
        put("loop1x6_lin", 0, [1.0] * 10 + [0.5] * 7)                   # k = 9, 8, 8: mean 8.33
        assert grid.choose_injection(grid.collect(d))["chosen"] == "_lin"
        put("loop1x4_noinj", 0, [1.0] * 8 + [0.3] + [1.0] * 3 + [0.3] * 5)  # a hole at k = 8; 9-11 beyond 7
        summary = grid.report(d, check_validation=True, json_out=os.path.join(d, "r.json"))
        val = grid.validation(grid.collect(d))
        assert val["L4"]["pass"] and not val["L5"]["pass"] and val["L5"]["below"] == [12] and "L6" not in val
        assert summary["L4"]["largest_k_solved"] == [7, 7, 7] and summary["L2"]["largest_k_solved"] == [2]
        assert summary["loop1x4_noinj"]["largest_k_solved"] == [7]
        assert summary["loop1x4_noinj"]["solved_k"] == [list(range(8)) + [9, 10, 11]]
        rj = json.load(open(os.path.join(d, "r.json")))
        assert ["loop1x4_noinj", 0, [9, 10, 11]] in rj["beyond_bound"] and ["L2", 0, [2]] in rj["beyond_bound"]
        assert rj["holes"] == [["loop1x4_noinj", 0, list(range(8)) + [9, 10, 11]]]
        with tempfile.TemporaryDirectory() as d16:  # compare: largest k per (depth, alphabet)
            d4 = d
            d = d16
            put("L2", 0, [1.0, 0.95, 0.5] + [0.3] * 14)
            put("loop1x6_noinj", 2, [1.0] * 3 + [0.5] * 14)
            by = grid.compare(d4, d16, "_noinj")
            assert by["A4"][2] == {"fixed": [2], "looped": []} and by["A16"][2] == {"fixed": [1], "looped": []}
            assert by["A4"][6] == {"fixed": [], "looped": [5, 5, 5]} and by["A16"][6]["looped"] == [2]


def test_probe_summary():
    """probe --report: the reach is the last pooled bin at >= the threshold in every seed (every
    earlier bin too, and >= min_n targets); per k, the cells with >= min_n targets in every seed,
    averaged over seeds."""
    from looped_lm.phop import probe
    assert probe.reach([1.0, 0.95, 0.85, 0.99], [500] * 4, 0.9, 100) == 1  # stops at the first failing bin
    assert probe.reach([1.0, 0.95, 0.95], [500, 500, 50], 0.9, 100) == 1  # too few targets
    assert probe.reach([0.5, 1.0], [500, 500], 0.9, 100) is None
    bins = ["0-9", "10-19", "20-29"]
    with tempfile.TemporaryDirectory() as d:
        for s, (pooled, k1) in enumerate([([1.0, 0.95, 0.5], [0.9, 0.8, None]), ([1.0, 0.85, 0.5], [1.0, 0.6, None])]):
            os.makedirs(os.path.join(d, f"L2_s{s}"))
            os.makedirs(os.path.join(d, f"L3_s{s}"))
            p = {"in": {"bins": bins, "acc_per_bin": pooled, "n_per_bin": [1000, 1000, 1000],
                        "acc_per_k": [1.0, 0.9], "acc_per_k_bin": [[1.0, None, None], k1],
                        "n_per_k_bin": [[100, 0, 0], [500, 100 + 50 * s, 0]]}}
            json.dump(p, open(os.path.join(d, f"L2_s{s}", "probe_ckpt_latest.json"), "w"))
        s = probe.summary(d)
        assert list(s) == ["L2"]  # L3 has no probe files
        assert s["L2"]["reach_per_seed"] == ["10-19", "0-9"] and s["L2"]["reach"] == "0-9"
        assert [(b, round(a, 9), n) for b, a, n in s["L2"]["cells"][1]] == [("0-9", 0.95, 500), ("10-19", 0.7, 100)]
    # --rows: the bulk is the bins of the 10th / 50th / 90th percentiles; drop over it; the shape
    pf = probe.profile([1.0, 0.99, 0.98, 0.97, 0.3], [100, 400, 400, 100, 10])
    assert pf["bulk"] == [1, 2, 3] and pf["acc_bulk"] == [0.99, 0.98, 0.97] and abs(pf["drop"] - 0.02) < 1e-9
    assert pf["shape"] == "flat" and pf["reach"] == 3  # the 0.3 cell has 10 targets: not read, the reach ends
    assert probe.profile([0.9, 0.8, 0.5, 0.4], [100, 400, 400, 100])["shape"] == "falling"
    assert probe.profile([0.15, 0.12, 0.11, 0.6], [100, 400, 400, 60])["shape"] == "chance"  # the tail cell is not bulk
    assert probe.profile([0.95, 0.8], [10, 1000])["reach"] is None  # the first readable bin fails
    assert probe.profile([0.95, 0.99, 0.95], [10, 1000, 1000])["reach"] == 2  # starts at the first readable bin
    assert probe.profile([0.9, 0.8], [10, 20], min_n=50)["shape"] is None  # the bulk is not readable
    # rows: largest solved (and within the bound if beyond), first unsolved, top solved (a hole), bound + 1
    accs = [1.0] * 9 + [0.3] + [1.0] * 6 + [0.4]  # depth 6: solved 0-8, 10-15
    assert probe.run_rows({"acc_per_k": accs}, 6) == {8: ["largest solved"], 9: ["first unsolved"], 15: ["top solved"]}
    assert probe.run_rows({"acc_per_k": [1.0] * 9 + [0.5] * 8}, 4) == \
        {7: ["largest solved within the bound"], 8: ["largest solved", "bound + 1"], 9: ["first unsolved"]}
    with tempfile.TemporaryDirectory() as d:  # the verdict comes from the largest solved k within the bound
        bins = ["0-9", "10-19", "20-29"]
        flat, fall = [1.0, 1.0, 0.99], [0.99, 0.9, 0.6]
        for run, k_rows in (("L4_s0", {7: flat, 8: fall}), ("L2_s0", {1: fall})):
            os.makedirs(os.path.join(d, run))
            acc_k = [1.0] * 9 + [0.2] * 8 if run == "L4_s0" else [1.0, 0.92] + [0.2] * 15
            akb = [k_rows.get(k, [a] * 3) for k, a in enumerate(acc_k)]
            json.dump({"step": 5, "in": {"bins": bins, "acc_per_k": acc_k, "acc_per_k_bin": akb,
                                         "n_per_k_bin": [[300, 400, 300]] * 17}},
                      open(os.path.join(d, run, "probe_ckpt_latest.json"), "w"))
        r = probe.rows_report(d)
        assert r["L4_s0"]["verdict"] == f"pointer composition (at k = 7); beyond the bound, k = 8: {probe.FALLING}"
        assert r["L2_s0"]["verdict"] == probe.FALLING and [x["k"] for x in r["L2_s0"]["rows"]] == [1, 2]
        os.remove(os.path.join(d, "L4_s0", "probe_ckpt_latest.json"))
        p = json.load(open(os.path.join(d, "L2_s0", "probe_ckpt_latest.json")))
        p["in"]["acc_per_k_bin"][1] = flat
        json.dump(p, open(os.path.join(d, "L2_s0", "probe_ckpt_latest.json"), "w"))
        assert probe.rows_report(d)["L2_s0"]["verdict"] == "flat: no window (k = 1, one lookup)"  # not composition
        probe.print_rows(r, 50)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
