"""Tests of the induction diagnostic (looped_lm/diagnostics/induction.py), its metrics in
training, and --init_from.

    python tests/looped_lm/test_induction.py
"""
import dataclasses
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from looped_lm.dataset_generation.vocab import BOS, PAD, VOCAB  # noqa: E402
from looped_lm.diagnostics.induction import (InductionConfig, InductionStream, describe, make_batch,  # noqa: E402
                                             make_sample)
from looped_lm.diagnostics.special_swap import make_probe, matcher_predictor, score, swap_sample  # noqa: E402
from looped_lm.model import LoopedLM, ModelConfig  # noqa: E402
from looped_lm.objective import loss_and_stats  # noqa: E402
from looped_lm.train import TrainConfig, load_task, train  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
CONFIG = os.path.join(ROOT, "looped_lm", "diagnostics", "configs", "induction.json")
LONG = os.path.join(ROOT, "looped_lm", "diagnostics", "configs", "induction_long.json")
LOOKUP = os.path.join(ROOT, "looped_lm", "dataset_generation", "configs", "diag_lookup_q16.json")
TINY = dict(width=32, num_heads=2, head_dim=16, mlp_hidden=64, core_layers=1)


def _spans(mask):
    """(start, end) of the maximal runs of supervised tokens."""
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def test_sample_structure():
    cfg = InductionConfig.load(CONFIG)
    rng = np.random.default_rng(0)
    for _ in range(300):
        s = make_sample(cfg, rng)
        t, m = s["tokens"], s["loss_mask"]
        assert t[0] == BOS and cfg.min_len <= len(t) <= cfg.max_len and not m[0]
        assert ((s["role"] == 1) == m).all() and (s["pred_pos"][m] == np.nonzero(m)[0] - 1).all()
        assert (s["pred_pos"][~m] == -1).all() and (s["query_index"] == -1).all()
        special = (t < VOCAB.first_node) & (t != BOS)
        assert not (special[1:] & special[:-1]).any()            # never two specials in a row
        assert (s["after_special"] == (m & np.concatenate([[False], special[:-1]]))).all()
        # Every supervised token is determined by the context: it continues an earlier occurrence of
        # its (one or two) preceding tokens, which ends in a name; and every such occurrence agrees.
        for p in np.nonzero(m)[0]:
            k = 2 if special[p - 1] else 1
            assert not special[p - k], "the matched context must end in a name"
            ctx = tuple(t[p - k:p])
            nxt = {int(t[q + k]) for q in range(1, p - k) if tuple(t[q:q + k]) == ctx}
            assert nxt == {int(t[p])}, (p, ctx, nxt)
        # The repeat's first token is unsupervised: it occurred earlier (a name), but nothing announces it
        for a, b in _spans(m):
            assert not m[a - 1] and VOCAB.is_node(t[a - 1]) and (t[:a - 1] == t[a - 1]).sum() >= 1
        # Names outside repeats are unique: an unsupervised name seen before starts a repeat (the next
        # token is supervised), or is a repeat cut to one token by the end of the sample
        seen = set()
        for p in range(1, len(t)):
            if not m[p] and VOCAB.is_node(t[p]):
                if int(t[p]) in seen:
                    assert p == len(t) - 1 or m[p + 1], p
                seen.add(int(t[p]))


def test_segment_offset_and_special_swap():
    """segment/offset identify the copied token; the special-swap probe separates a matcher of the
    name alone (unaffected) from a matcher of the name and the special (no match after the swap)."""
    cfg = InductionConfig.load(CONFIG)
    rng = np.random.default_rng(1)
    for _ in range(100):
        s = make_sample(cfg, rng)
        same = {}
        for t, g, o in zip(s["tokens"], s["segment"], s["offset"]):
            assert same.setdefault((int(g), int(o)), int(t)) == int(t)
        swapped, pos = swap_sample(s, rng)
        assert ((swapped != s["tokens"]) <= s["loss_mask"]).all()          # only repeat tokens change
        changed = np.nonzero(swapped != s["tokens"])[0]
        assert all(VOCAB.first_node > swapped[q] != BOS for q in changed)
        assert set(pos.tolist()) == {q + 1 for q in changed if q + 1 < len(swapped) and s["loss_mask"][q + 1]}
    probe = make_probe(cfg, 200)
    name, pair = score(matcher_predictor(False), probe), score(matcher_predictor(True), probe)
    assert name["swapped_accuracy"] == name["control_accuracy"] == 1.0 and name["n"] > 1000
    assert pair["control_accuracy"] == 1.0 and pair["swapped_accuracy"] == 0.0


def test_length_per_batch_and_long_config():
    """induction_long: one length per batch (no padding), lengths over 100-1600 across batches, the
    same supervised fraction and after-special share as the short config."""
    cfg = InductionConfig.load(LONG)
    assert cfg.length_per_batch and (cfg.min_len, cfg.max_len) == (100, 1600)
    lengths = []
    for j in range(40):
        b = make_batch(cfg, 0, j, 8)
        assert (b["length"] == b["length"][0]).all() and b["tokens"].shape[1] == int(b["length"][0])
        assert (b["tokens"] != PAD).all()
        lengths.append(int(b["length"][0]))
    assert min(lengths) < 500 and max(lengths) > 1100
    d = describe(cfg, num=200)
    assert 0.45 <= d["supervised_fraction_mean"] <= 0.58 and d["after_special_share"] >= 0.2, d
    short = InductionConfig.load(CONFIG)
    assert not short.length_per_batch
    assert len({int(n) for n in make_batch(short, 0, 0, 16)["length"]}) > 1   # per sample, as before


def test_statistics():
    d = describe(InductionConfig.load(CONFIG), num=500)
    assert 0.45 <= d["supervised_fraction_mean"] <= 0.55, d
    assert d["after_special_share"] >= 0.2, d
    assert 100 <= d["mean_length"] <= 300


def test_stream_deterministic_and_worker_independent():
    cfg = InductionConfig.load(CONFIG)
    a, b = make_batch(cfg, 3, 5, 8), make_batch(cfg, 3, 5, 8)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(make_batch(cfg, 4, 5, 8)["tokens"][:, :50], a["tokens"][:, :50])
    L = a["tokens"].shape[1]
    assert L == int(a["length"].max())
    for i, n in enumerate(a["length"].tolist()):
        assert (a["tokens"][i, n:] == PAD).all() and not a["loss_mask"][i, n:].any()
    one = [x["tokens"] for _, x in zip(range(6), DataLoader(InductionStream(cfg, 3, 8, start=2), batch_size=None))]
    two = [x["tokens"] for _, x in zip(range(6), DataLoader(InductionStream(cfg, 3, 8, start=2), batch_size=None,
                                                             num_workers=2))]
    assert all(torch.equal(x, y) for x, y in zip(one, two))
    assert torch.equal(one[0], make_batch(cfg, 3, 2, 8)["tokens"])


class NextTokenOracle(torch.nn.Module):
    """Stub: the hidden state at position p is the one-hot of the token at p + 1, the head the identity."""

    def forward(self, tokens):
        return 30.0 * F.one_hot(torch.roll(tokens, -1, dims=1), VOCAB.size).float()

    def head(self, h):
        return h


def test_objective_alignment_and_split():
    batch = make_batch(InductionConfig.load(CONFIG), 0, 0, 6)
    loss, st = loss_and_stats(NextTokenOracle(), batch)
    n = int(batch["loss_mask"][:, 1:].sum())
    assert int(st["final_n"]) == int(st["final_correct"]) == n and float(loss) < 1e-3
    assert int(st["after_special_n"]) == int(batch["after_special"].sum()) > 0
    assert int(st["after_special_n"]) + int(st["other_n"]) == n
    assert int(st["after_special_correct"]) + int(st["other_correct"]) == n


def _cfg(d, name, data, **kw):
    base = dict(steps=4, warmup_steps=2, batch_size=4, num_workers=0, log_interval=2, eval_interval=0,
                ckpt_interval=0, keep_interval=0, wandb="off", device="cpu")
    return TrainConfig(run_name=name, out_dir=d, data_config=data, **dict(base, **kw))


def test_training_and_init_from():
    with tempfile.TemporaryDirectory() as d:
        # Phase 1: the induction stream, with its metrics
        p1 = _cfg(d, "p1", CONFIG)
        assert isinstance(load_task(p1), InductionConfig)
        assert train(p1, ModelConfig(**TINY))["step"] == 4
        rows = [json.loads(l) for l in open(os.path.join(d, "p1", "metrics.jsonl"))]
        logs = [r for r in rows if "train/final_accuracy" in r]
        assert len(logs) == 2
        for k in ("after_special_accuracy", "other_accuracy", "after_special_share", "supervised_fraction"):
            assert all(f"train/{k}" in r for r in logs), k
        assert all(0.2 < r["train/supervised_fraction"] < 0.8 for r in logs)
        assert not any(k.startswith("train/first_query_accuracy_") for r in logs for k in r)  # no d, b here
        assert not any("exact_match" in k for r in logs for k in r)  # no queries here
        ckpt = os.path.join(d, "p1", "ckpt_latest.pt")
        w1 = torch.load(ckpt, weights_only=False)["model"]

        # Phase 2: the graph task from the phase 1 weights, fresh optimizer and schedule
        p2 = _cfg(d, "p2", LOOKUP, init_from=ckpt)
        train(dataclasses.replace(p2, steps=1), ModelConfig(**TINY))
        saved = torch.load(os.path.join(d, "p2", "ckpt_latest.pt"), weights_only=False)
        assert saved["step"] == 1 and saved["train_config"]["init_from"] == ckpt
        assert len(saved["optimizer"]["state"]) > 0 and all(int(s["step"]) == 1 for s in saved["optimizer"]["state"].values())
        rows = [json.loads(l) for l in open(os.path.join(d, "p2", "metrics.jsonl"))]
        assert rows[0]["step"] == 0 and "num_params" in rows[0]
        assert json.load(open(os.path.join(d, "p2", "config.json")))["train"]["init_from"] == ckpt
        assert not any("after_special" in k for r in rows for k in r)

        # The weights loaded are phase 1's: with lr 0 one step changes nothing
        p0 = _cfg(d, "p0", LOOKUP, init_from=ckpt, lr=0.0, steps=1)
        train(p0, ModelConfig(**TINY))
        w0 = torch.load(os.path.join(d, "p0", "ckpt_latest.pt"), weights_only=False)["model"]
        assert all(torch.equal(w0[k], w1[k]) for k in w1)

        # A different model config is refused
        try:
            train(_cfg(d, "bad", LOOKUP, init_from=ckpt), ModelConfig(**dict(TINY, core_layers=2)))
        except ValueError as e:
            assert "core_layers" in str(e)
        else:
            raise AssertionError("mismatched init_from must be refused")

        # Resuming wins over init_from: p2 continues from its own step-1 checkpoint
        out = train(dataclasses.replace(p2, steps=3), ModelConfig(**TINY))
        assert out["step"] == 3
        assert int(torch.load(os.path.join(d, "p2", "ckpt_latest.pt"), weights_only=False)["step"]) == 3


def test_init_from_larger_vocabulary():
    """--init_from a 2059-token checkpoint into a 2061-token model (terminal edges): every old
    embedding row unchanged (with lr 0, after a step), the two new rows Normal(0, embed_init_std)
    from the run's seed, every other weight unchanged; a smaller vocabulary, or a larger one with
    another difference, is refused; terminal-edge data needs the larger vocabulary."""
    from looped_lm.dataset_generation.config import TaskConfig as Task
    from looped_lm.dataset_generation.vocab import TERM_VOCAB, VOCAB
    term_task = Task(targets_mode="fixed", depth={"range": [1, 2]}, branching={"range": [1, 2]}, num_queries=1,
                     num_targets={"range": [2, 3]}, total_edges={"range": [12, 16]}, terminal_edges=True,
                     answer_format="dfs_term")
    big = ModelConfig(**dict(TINY, vocab_size=TERM_VOCAB.size))
    assert ModelConfig(**TINY).vocab_size == VOCAB.size == 2059 and big.vocab_size == 2061
    with tempfile.TemporaryDirectory() as d:
        train(_cfg(d, "p1", CONFIG, steps=2), ModelConfig(**TINY))
        ckpt = os.path.join(d, "p1", "ckpt_latest.pt")
        old = torch.load(ckpt, weights_only=False)["model"]
        cfg = _cfg(d, "t", CONFIG, init_from=ckpt, lr=0.0, steps=1, seed=7)
        train(cfg, big, term_task)
        new = torch.load(os.path.join(d, "t", "ckpt_latest.pt"), weights_only=False)["model"]
        assert new["embed.weight"].shape == (2061, TINY["width"])
        assert torch.equal(new["embed.weight"][:2059], old["embed.weight"])
        expected = torch.randn(2, TINY["width"], generator=torch.Generator().manual_seed(7)) * big.embed_init_std
        assert torch.equal(new["embed.weight"][2059:], expected) and abs(big.embed_init_std - TINY["width"] ** -0.5) < 1e-12
        assert all(torch.equal(new[k], old[k]) for k in old if k != "embed.weight")
        # Refused: a smaller vocabulary; a larger one with another difference; terminal data at 2059
        bad = [(ckpt, ModelConfig(**dict(TINY, vocab_size=2061, core_layers=2)), "core_layers"),
               (os.path.join(d, "t", "ckpt_latest.pt"), ModelConfig(**TINY), "vocab_size")]
        for i, (path, mc, msg) in enumerate(bad):
            try:
                train(_cfg(d, f"bad{i}", CONFIG, init_from=path), mc, term_task if mc.vocab_size > 2059 else None)
            except ValueError as e:
                assert msg in str(e), str(e)
            else:
                raise AssertionError(msg)
        try:
            train(_cfg(d, "small", CONFIG, steps=1), ModelConfig(**TINY), term_task)
        except ValueError as e:
            assert "--vocab_size 2061" in str(e), str(e)
        else:
            raise AssertionError("terminal-edge data with a 2059-token model must be refused")


def test_init_from_term_to_stride_vocabulary():
    """--init_from a 2061-token checkpoint (terminal edges) into a 2069-token model (strides): every
    old embedding row unchanged after a step at lr 0, the 8 new rows (>1 ... >8) Normal(0,
    embed_init_std) from the run's seed, every other weight unchanged; strided data with a
    2061-token model is refused with the option to pass."""
    from looped_lm.dataset_generation.config import TaskConfig as Task
    from looped_lm.dataset_generation.vocab import STRIDE_VOCAB, TERM_VOCAB
    term_task = Task(targets_mode="fixed", depth={"range": [1, 3]}, branching=1, num_queries=1,
                     num_targets={"range": [2, 3]}, total_edges={"range": [16, 20]}, terminal_edges=True,
                     answer_format="dfs_term")
    stride_task = term_task.replace(absorbing_terminals=True, stride_mix={">": 0.25, ">1": 0.25, ">2": 0.5})
    term, stride = (ModelConfig(**dict(TINY, vocab_size=v.size)) for v in (TERM_VOCAB, STRIDE_VOCAB))
    assert (term.vocab_size, stride.vocab_size) == (2061, 2069)
    with tempfile.TemporaryDirectory() as d:
        train(_cfg(d, "t", CONFIG, steps=2), term, term_task)
        ckpt = os.path.join(d, "t", "ckpt_latest.pt")
        old = torch.load(ckpt, weights_only=False)["model"]
        train(_cfg(d, "s", CONFIG, init_from=ckpt, lr=0.0, steps=1, seed=5), stride, stride_task)
        new = torch.load(os.path.join(d, "s", "ckpt_latest.pt"), weights_only=False)["model"]
        assert new["embed.weight"].shape == (2069, TINY["width"])
        assert torch.equal(new["embed.weight"][:2061], old["embed.weight"])
        expected = torch.randn(8, TINY["width"], generator=torch.Generator().manual_seed(5)) * stride.embed_init_std
        assert torch.equal(new["embed.weight"][2061:], expected)
        assert all(torch.equal(new[k], old[k]) for k in old if k != "embed.weight")
        try:
            train(_cfg(d, "small", CONFIG, steps=1), term, stride_task)
        except ValueError as e:
            assert "--vocab_size 2069" in str(e), str(e)
        else:
            raise AssertionError("strided data with a 2061-token model must be refused")


def test_gate():
    """--gate_step: a failing gate stops the run at that step without a checkpoint, writes
    gate.json, exits with status 3 and is not restarted; a passing gate lets the run finish. The
    gate measures first-query accuracy, or on the induction task the supervised-token accuracy."""
    from looped_lm.train import GATE_FAILED, main
    with tempfile.TemporaryDirectory() as d:
        ok = _cfg(d, "ok", LOOKUP, steps=6, gate_step=4, gate_threshold=-1.0)
        out = train(ok, ModelConfig(**TINY))
        assert out["step"] == 6 and not out["gate_failed"]
        gate = json.load(open(os.path.join(d, "ok", "gate.json")))
        assert gate["passed"] and gate["step"] == 4

        bad = _cfg(d, "bad", LOOKUP, steps=6, gate_step=4, gate_threshold=1.0)  # accuracy is never above 1
        out = train(bad, ModelConfig(**TINY))
        assert out["step"] == 4 and out["gate_failed"]
        assert not os.path.exists(os.path.join(d, "bad", "ckpt_latest.pt"))
        gate = json.load(open(os.path.join(d, "bad", "gate.json")))
        assert not gate["passed"] and gate["step"] == 4 and gate["metric"] == "first_query_accuracy"
        assert 0.0 <= gate["first_query_accuracy"] <= 1.0 and gate["threshold"] == 1.0
        rows = [json.loads(l) for l in open(os.path.join(d, "bad", "metrics.jsonl"))]
        assert [r["gate/passed"] for r in rows if "gate/passed" in r] == [0]
        assert max(r["step"] for r in rows) == 4
        # Submitting it again does not restart it, and the command line exits with status 3
        argv = ["--run_name", "bad", "--out_dir", d, "--data_config", LOOKUP, "--steps", "6", "--gate_step", "4",
                "--gate_threshold", "1.0", "--log_interval", "2", "--eval_interval", "0", "--num_workers", "0",
                "--wandb", "off", "--device", "cpu", "--width", "32", "--num_heads", "2", "--head_dim", "16",
                "--mlp_hidden", "64", "--core_layers", "1", "--batch_size", "4"]
        assert main(argv) == GATE_FAILED
        assert max(json.loads(l)["step"] for l in open(os.path.join(d, "bad", "metrics.jsonl"))) == 4

        # Record-only: the gate is written and logged, the run continues, and it can be resubmitted
        rec = _cfg(d, "rec", LOOKUP, steps=6, gate_step=4, gate_threshold=1.0, gate_enforce=False)
        out = train(rec, ModelConfig(**TINY))
        assert out["step"] == 6 and not out["gate_failed"]
        gate = json.load(open(os.path.join(d, "rec", "gate.json")))
        assert not gate["passed"] and not gate["enforced"]
        rows = [json.loads(l) for l in open(os.path.join(d, "rec", "metrics.jsonl"))]
        assert [r["gate/passed"] for r in rows if "gate/passed" in r] == [0] and max(r["step"] for r in rows) == 6
        assert train(dataclasses.replace(rec, steps=8), ModelConfig(**TINY))["step"] == 8

        for kw in (dict(gate_step=3), dict(gate_step=8)):  # not a multiple of log_interval 2; beyond steps
            try:
                train(_cfg(d, "x", LOOKUP, steps=6, **kw), ModelConfig(**TINY))
            except ValueError:
                pass
            else:
                raise AssertionError(kw)

        # On the induction task (no queries) the gate measures the accuracy on supervised tokens
        ind = _cfg(d, "ind", CONFIG, steps=6, gate_step=4, gate_threshold=1.0)
        out = train(ind, ModelConfig(**TINY))
        assert out["step"] == 4 and out["gate_failed"]
        assert not os.path.exists(os.path.join(d, "ind", "ckpt_latest.pt"))
        gate = json.load(open(os.path.join(d, "ind", "gate.json")))
        assert gate["metric"] == "final_accuracy" and not gate["passed"]
        rows = [json.loads(l) for l in open(os.path.join(d, "ind", "metrics.jsonl"))]
        logged = [r for r in rows if "gate/passed" in r]
        train_at_4 = [r for r in rows if r["step"] == 4 and "train/final_accuracy" in r]
        assert len(logged) == 1 and logged[0]["gate/final_accuracy"] == gate["final_accuracy"]
        assert train_at_4[0]["train/final_accuracy"] == gate["final_accuracy"]
        ok = _cfg(d, "ind_ok", CONFIG, steps=6, gate_step=4, gate_threshold=-1.0)
        assert train(ok, ModelConfig(**TINY))["step"] == 6


def test_end_criterion():
    """--end_logs: the run ends end_extra steps after the gate metric has been above the threshold
    (strictly) for end_logs consecutive logs; a log at or below it resets the count. The end
    saves model_step_N.pt and end.json, and the run is not restarted; one that reaches --steps
    first (also when the extra steps would pass it) fails with exit status 6. Resuming keeps the
    count, and a checkpoint of a run without the criterion is refused."""
    from looped_lm.train import END_FAILED, end_after_log, end_initial_state, main
    state = end_initial_state(TrainConfig(end_logs=3, end_threshold=0.95, end_extra=2000, steps=15000),
                              "final_accuracy")
    values = [0.96, 0.97, 0.94, 0.96, 0.96, 0.95, 0.96, 0.97, 0.98, 0.5]
    met = [end_after_log(state, 50 * (i + 1), v) for i, v in enumerate(values)]
    assert met == [False] * 8 + [True, False]
    assert (state["status"], state["crossing_step"], state["met_step"], state["end_step"]) == ("met", 350, 450, 2450)

    def ended(d, name):
        return json.load(open(os.path.join(d, name, "end.json")))

    with tempfile.TemporaryDirectory() as d:
        # Always above (threshold -1), logs every 2 steps: met at step 6 (from step 2), ends at 10
        kw = dict(steps=20, end_logs=3, end_threshold=-1.0, end_extra=4)
        out = train(_cfg(d, "ok", CONFIG, **kw), ModelConfig(**TINY))
        assert out["step"] == 10 and out["end"] == "completed" and not out["interrupted"]
        e = ended(d, "ok")
        assert (e["status"], e["metric"], e["crossing_step"], e["met_step"], e["end_step"], e["cap"]) == \
            ("completed", "final_accuracy", 2, 6, 10, 20)
        assert os.path.exists(os.path.join(d, "ok", "model_step_10.pt"))
        w_ok = torch.load(os.path.join(d, "ok", "ckpt_latest.pt"), weights_only=False)
        assert w_ok["step"] == 10 and w_ok["end_state"]["status"] == "completed"
        assert max(json.loads(l)["step"] for l in open(os.path.join(d, "ok", "metrics.jsonl"))) == 10
        assert train(_cfg(d, "ok", CONFIG, **kw), ModelConfig(**TINY)) == {"step": 10, "losses": [], "end": "completed"}

        # Interrupted at step 4 (two logs above) and resumed: the same end and the same weights
        out = train(_cfg(d, "res", CONFIG, **kw), ModelConfig(**TINY), stop_after=4)
        assert out["step"] == 4 and ended(d, "res")["status"] == "running"
        assert torch.load(os.path.join(d, "res", "ckpt_latest.pt"), weights_only=False)["end_state"]["run"] == 2
        assert train(_cfg(d, "res", CONFIG, **kw), ModelConfig(**TINY))["step"] == 10
        assert ended(d, "res") == ended(d, "ok")
        w_res = torch.load(os.path.join(d, "res", "ckpt_latest.pt"), weights_only=False)["model"]
        assert all(torch.equal(w_res[k], w_ok["model"][k]) for k in w_res)

        # Never above (threshold 1.0): fails at the cap with a checkpoint; exit status 6, not restarted
        argv = ["--run_name", "bad", "--out_dir", d, "--data_config", CONFIG, "--steps", "6", "--end_logs", "3",
                "--end_threshold", "1.0", "--end_extra", "4", "--log_interval", "2", "--eval_interval", "0",
                "--ckpt_interval", "0", "--keep_interval", "0", "--num_workers", "0", "--wandb", "off",
                "--device", "cpu", "--width", "32", "--num_heads", "2", "--head_dim", "16", "--mlp_hidden", "64",
                "--core_layers", "1", "--batch_size", "4", "--warmup_steps", "2"]
        assert main(argv) == END_FAILED
        e = ended(d, "bad")
        assert e["status"] == "failed" and e["met_step"] is None and e["run"] == 0
        assert torch.load(os.path.join(d, "bad", "ckpt_latest.pt"), weights_only=False)["step"] == 6
        n = len(open(os.path.join(d, "bad", "metrics.jsonl")).readlines())
        assert main(argv) == END_FAILED and len(open(os.path.join(d, "bad", "metrics.jsonl")).readlines()) == n

        # Met at step 6, but the extra steps would end at 16, past the cap of 8: failed at 8
        out = train(_cfg(d, "late", CONFIG, steps=8, end_logs=3, end_threshold=-1.0, end_extra=10), ModelConfig(**TINY))
        assert out["step"] == 8 and out["end"] == "failed"
        e = ended(d, "late")
        assert (e["status"], e["met_step"], e["end_step"]) == ("failed", 6, 16)

        # A run without the criterion is not resumed with it
        train(_cfg(d, "plain", CONFIG, steps=4), ModelConfig(**TINY))
        try:
            train(_cfg(d, "plain", CONFIG, **kw), ModelConfig(**TINY))
        except ValueError as err:
            assert "end_logs" in str(err)
        else:
            raise AssertionError("a checkpoint without the end criterion must be refused")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
