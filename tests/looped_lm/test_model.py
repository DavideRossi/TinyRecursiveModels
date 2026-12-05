"""Tests of the looped LM model, objective, evaluation and training loop (CPU, tiny models).

    python tests/looped_lm/test_model.py
"""
import dataclasses
import math
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from looped_lm.dataset_generation.config import TaskConfig  # noqa: E402
from looped_lm.dataset_generation.dataset import collate, to_item  # noqa: E402
from looped_lm.dataset_generation.generate import make_sample  # noqa: E402
from looped_lm.dataset_generation.vocab import (ARROW, BACKTRACK, CLOSE, DEAD_END, OPEN, PAD,  # noqa: E402
                                                STRIDE_TOKENS, STRIDE_VOCAB, TARGET_END, TERM_VOCAB, VOCAB)
from looped_lm.evaluation import evaluate_set, wilson  # noqa: E402
from looped_lm.model import LoopedLM, ModelConfig  # noqa: E402
from looped_lm.objective import loss_and_stats  # noqa: E402
from looped_lm.train import TrainConfig, hop_metrics, lr_at, train  # noqa: E402

TINY = dict(width=32, num_heads=2, head_dim=16, mlp_hidden=64, core_layers=2, max_positions=512)
# A small task: one query, 2-3 targets, short chains; worst case 1 x 4 + 2 chains x 2 = 8 edges
TASK = TaskConfig(targets_mode="fixed", depth={"range": [1, 2]}, branching={"range": [1, 2]}, num_queries=1,
                  num_targets={"range": [2, 3]}, total_edges={"range": [8, 12]})
MULTI = TaskConfig(targets_mode="fixed", depth={"range": [1, 3]}, branching={"range": [1, 2]}, num_queries=2,
                   num_targets=4, total_edges=30)


def tiny_model(seed=0, **kw):
    torch.manual_seed(seed)
    return LoopedLM(ModelConfig(**dict(TINY, **kw)))


def batch_of(task, n, seed=0):
    return collate([to_item(make_sample(task, seed, i), i) for i in range(n)])


def test_parameter_counts():
    for kw in (dict(core_layers=2), dict(core_layers=16), dict(core_layers=8, width=512, num_heads=8, mlp_hidden=1408),
               dict(prelude_layers=1, core_layers=2, coda_layers=3), dict(TINY), dict(TINY, num_heads=3)):
        cfg = ModelConfig(**kw)
        d, a, m, L = cfg.width, cfg.num_heads * cfg.head_dim, cfg.mlp_hidden, cfg.num_layers
        formula = VOCAB.size * d + d + L * (4 * d * a + 3 * d * m + 2 * d)
        assert LoopedLM(cfg).num_params() == cfg.expected_num_params() == formula, kw
    assert ModelConfig(core_layers=2).expected_num_params() == 2_134_016
    assert ModelConfig(core_layers=8, width=512, num_heads=8, mlp_hidden=1408).expected_num_params() == 26_753_024
    # Looping shares the core's weights: the count doesn't depend on n_loops
    plain = ModelConfig(**dict(TINY, core_layers=8)).expected_num_params()  # 8 distinct layers
    for n in (1, 2, 4):
        cfg = ModelConfig(**dict(TINY, prelude_layers=2, core_layers=4, coda_layers=2, n_loops=n))
        assert LoopedLM(cfg).num_params() == cfg.expected_num_params() == plain, n


def test_structure_and_initialization():
    for bad in (dict(n_loops=0), dict(n_loops=2, core_layers=0, prelude_layers=1)):
        try:
            ModelConfig(**dict(TINY, **bad))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} must be refused")
    m = LoopedLM(ModelConfig(width=256, core_layers=8, prelude_layers=1, coda_layers=1))
    assert len(m.prelude) == 1 and len(m.core) == 8 and len(m.coda) == 1
    # Output projections scaled by the effective depth P + n_loops * C + K: 10, and 1 + 2 * 8 + 1 = 18
    for n_loops, depth in ((1, 10), (2, 18)):
        m = LoopedLM(ModelConfig(width=256, core_layers=8, prelude_layers=1, coda_layers=1, n_loops=n_loops))
        assert m.config.effective_depth == depth and m.config.num_layers == 10
        out_std = 0.02 / math.sqrt(2 * depth)
        blocks = list(m.prelude) + list(m.core) + list(m.coda)
        o = torch.cat([b.attn.o_proj.weight.flatten() for b in blocks] + [b.mlp.down_proj.weight.flatten() for b in blocks])
        q = torch.cat([b.attn.qkv_proj.weight.flatten() for b in blocks])
        assert abs(o.std().item() - out_std) / out_std < 0.02 and abs(q.std().item() - 0.02) / 0.02 < 0.02, n_loops
    m = LoopedLM(ModelConfig(width=256, core_layers=8, prelude_layers=1, coda_layers=1))
    # The embedding: 1 / sqrt(width) by default, or the given std; the config saves the value used
    assert m.config.embed_init_std == 1 / 16 and ModelConfig.from_dict(m.config.to_dict()).embed_init_std == 1 / 16
    assert abs(m.embed.weight.std().item() - 1 / 16) < 0.001
    assert abs(LoopedLM(ModelConfig(width=512, num_heads=8, mlp_hidden=1408, core_layers=1)).embed.weight.std().item()
               - 512 ** -0.5) < 0.001
    assert abs(LoopedLM(ModelConfig(**dict(TINY, embed_init_std=0.02))).embed.weight.std().item() - 0.02) < 0.001
    norms = m.embed_norms()
    assert abs(norms["embed_norm_mean"] - 1.0) < 0.02 and norms["embed_norm_names_max"] <= norms["embed_norm_max"]
    assert all(torch.equal(p, torch.ones_like(p)) for n, p in m.named_parameters() if n.endswith("norm.weight"))
    assert not any(isinstance(x, torch.nn.Linear) and x.bias is not None for x in m.modules())
    # Tied head: logits are hidden states times the embedding
    tokens = torch.randint(0, VOCAB.size, (2, 7))
    assert torch.allclose(m.logits(tokens), m(tokens) @ m.embed.weight.t())


class PlainStack(torch.nn.Module):
    """A frozen copy of the model before looping (n_loops = 1 only): the same modules in the same
    order, the output projections scaled by 1 / sqrt(2 * (P + C + K)), the layers applied in turn."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        from looped_lm.model.layers import Block, RMSNorm, RotaryEmbedding

        def stack(n):
            return torch.nn.ModuleList(Block(c.width, c.num_heads, c.head_dim, c.mlp_hidden, c.norm_eps)
                                       for _ in range(n))
        self.c = c
        self.embed = torch.nn.Embedding(c.vocab_size, c.width)
        self.prelude, self.core, self.coda = stack(c.prelude_layers), stack(c.core_layers), stack(c.coda_layers)
        self.final_norm = RMSNorm(c.width, c.norm_eps)
        self.rotary = RotaryEmbedding(c.head_dim, c.max_positions, c.rope_base)
        out_std = c.init_std / math.sqrt(2 * (c.prelude_layers + c.core_layers + c.coda_layers))
        for name, p in self.named_parameters():
            if name.endswith("norm.weight"):
                torch.nn.init.ones_(p)
            elif name == "embed.weight":
                torch.nn.init.normal_(p, 0.0, c.embed_init_std)
            elif name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                torch.nn.init.normal_(p, 0.0, out_std)
            else:
                torch.nn.init.normal_(p, 0.0, c.init_std)

    def forward(self, tokens):
        cos, sin = self.rotary(tokens.shape[1])
        x = self.embed(tokens)
        for block in list(self.prelude) + list(self.core) + list(self.coda):
            x = block(x, cos, sin)
        return self.final_norm(x)


def test_n_loops_1_is_the_plain_stack():
    """n_loops = 1 is bit for bit the model before looping: the same weights at the same seed, the
    same outputs (float32 and bf16 autocast), the same state_dict keys; and P2 C4 K2 equals P0 C8 K0."""
    tokens = torch.randint(0, VOCAB.size, (3, 40))
    for kw in (dict(core_layers=8), dict(prelude_layers=2, core_layers=4, coda_layers=2),
               dict(prelude_layers=1, core_layers=2, coda_layers=3)):
        cfg = ModelConfig(**dict(TINY, **kw))
        torch.manual_seed(5)
        ref = PlainStack(cfg).eval()
        torch.manual_seed(5)
        m = LoopedLM(cfg).eval()
        assert list(ref.state_dict()) == list(m.state_dict()), kw
        assert all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), m.state_dict().values())), kw
        with torch.no_grad():
            assert torch.equal(ref(tokens), m(tokens)), kw
            with torch.autocast("cpu", dtype=torch.bfloat16):
                assert torch.equal(ref(tokens), m(tokens)), kw
        m.load_state_dict(ref.state_dict(), strict=True)
    torch.manual_seed(5)
    a = LoopedLM(ModelConfig(**dict(TINY, prelude_layers=2, core_layers=4, coda_layers=2))).eval()
    torch.manual_seed(5)
    b = LoopedLM(ModelConfig(**dict(TINY, core_layers=8))).eval()
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    with torch.no_grad():
        assert torch.equal(a(tokens), b(tokens))


def test_loop_with_input_injection():
    """n_loops = 2 and 4 compute s_0 = 0, s_{i+1} = core(s_i + e) with e the prelude's output, then
    the coda; n_loops changes the output."""
    tokens = torch.randint(0, VOCAB.size, (2, 30))
    outs = []
    for n in (1, 2, 4):
        m = tiny_model(prelude_layers=1, core_layers=2, coda_layers=1, n_loops=n).eval()
        with torch.no_grad():
            cos, sin = m.rotary(tokens.shape[1])
            e = m.embed(tokens)
            for blk in m.prelude:
                e = blk(e, cos, sin)
            s = torch.zeros_like(e)
            for _ in range(n):
                s = s + e
                for blk in m.core:
                    s = blk(s, cos, sin)
            for blk in m.coda:
                s = blk(s, cos, sin)
            out = m(tokens)
        assert torch.equal(out, m.final_norm(s)), n
        outs.append(out)
    # The same weights (n_loops only changes the init scale: re-load n = 1's weights)
    m1 = tiny_model(prelude_layers=1, core_layers=2, coda_layers=1).eval()
    m4 = tiny_model(prelude_layers=1, core_layers=2, coda_layers=1, n_loops=4).eval()
    m4.load_state_dict(m1.state_dict())
    with torch.no_grad():
        assert not torch.allclose(m1(tokens), m4(tokens))


def core_states(m, tokens):
    """The state after each iteration of the core (s_1 ... s_n), via a hook on its last block."""
    states = []
    h = m.core[-1].register_forward_hook(lambda mod, inp, out: states.append(out))
    try:
        final = m.logits(tokens)
    finally:
        h.remove()
    assert len(states) == m.config.n_loops
    return states, final


def test_causality():
    """The logits, and the state after every iteration of the core, at positions <= t don't change
    when the tokens after t do (n_loops = 1, 2, 4)."""
    tokens = torch.randint(0, VOCAB.size, (3, 40))
    for kw in (dict(), dict(prelude_layers=1, core_layers=2, coda_layers=1, n_loops=2),
               dict(prelude_layers=1, core_layers=2, coda_layers=1, n_loops=4)):
        m = tiny_model(**kw).eval()
        with torch.no_grad():
            ref_states, ref = core_states(m, tokens)
            for t in (0, 10, 25, 38):
                changed = tokens.clone()
                changed[:, t + 1:] = torch.randint(0, VOCAB.size, (3, 40 - t - 1))
                states, out = core_states(m, changed)
                assert torch.allclose(out[:, :t + 1], ref[:, :t + 1], atol=1e-5), (kw, t)
                assert not torch.allclose(out[:, t + 1:], ref[:, t + 1:])
                for i, (s, r) in enumerate(zip(states, ref_states)):
                    assert torch.allclose(s[:, :t + 1], r[:, :t + 1], atol=1e-5), (kw, t, i)


def test_gradients_reach_the_prelude_through_every_iteration():
    """The prelude's output e gets gradient through each injection: with iteration 1's input (e
    itself) replaced by a detached copy of the same value, e's gradient is exactly the sum of the
    gradients at the core inputs s_i + e of iterations 2 ... n, each nonzero. Every parameter, the
    prelude's included, gets gradient."""
    tokens = torch.randint(0, VOCAB.size, (2, 30))
    for n in (2, 4):
        m = tiny_model(prelude_layers=1, core_layers=2, coda_layers=1, n_loops=n)
        saved = {"inputs": []}

        def grab_e(mod, args, out):
            out.retain_grad()
            saved["e"] = out

        def grab_input(mod, args):
            x = args[0]
            if not saved["inputs"]:  # iteration 1: e -> the same value, with no path back to e
                x = x.detach().requires_grad_()
            x.retain_grad()
            saved["inputs"].append(x)
            return (x,) + args[1:]
        hooks = [m.prelude[-1].register_forward_hook(grab_e), m.core[0].register_forward_pre_hook(grab_input)]
        m.logits(tokens)[:, -5:].logsumexp(-1).sum().backward()
        for h in hooks:
            h.remove()
        assert len(saved["inputs"]) == n
        for i, x in enumerate(saved["inputs"][1:]):
            assert x.grad.abs().sum() > 0, (n, i)
        injected = sum(x.grad for x in saved["inputs"][1:])
        assert saved["e"].grad is not None and torch.allclose(saved["e"].grad, injected, atol=1e-6), n
        m.zero_grad()
        m.logits(tokens)[:, -5:].logsumexp(-1).sum().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()), n


def test_loss_only_on_masked_positions():
    m = tiny_model()
    batch = batch_of(TASK, 4)
    loss, stats = loss_and_stats(m, batch)
    # The same as the cross-entropy of the full logits at the masked positions (targets shifted by one)
    logits = m.logits(batch["tokens"])
    mask = batch["loss_mask"][:, 1:]
    manual = F.cross_entropy(logits[:, :-1][mask], batch["tokens"][:, 1:][mask])
    assert torch.allclose(loss, manual, atol=1e-5)
    assert int(stats["loss_tokens"]) == int(batch["loss_mask"].sum())
    assert int(stats["final_n"]) == int((batch["role"] == 1).sum()) and int(stats["end_n"]) == int((batch["role"] == 5).sum())
    assert int(stats["first_n"]) == 4  # one first query per sample
    # Unmasking one answer removes exactly its term
    b, t = (batch["role"] == 1).nonzero()[0].tolist()
    fewer = dict(batch, loss_mask=batch["loss_mask"].clone())
    fewer["loss_mask"][b, t] = False
    mask2 = fewer["loss_mask"][:, 1:]
    manual2 = F.cross_entropy(logits[:, :-1][mask2], batch["tokens"][:, 1:][mask2])
    assert torch.allclose(loss_and_stats(m, fewer)[0], manual2, atol=1e-5)
    # Padding never contributes: arbitrary tokens in place of <pad> leave the loss unchanged
    pad = batch["tokens"] == PAD
    assert pad.any()
    noisy = dict(batch, tokens=torch.where(pad, torch.randint(0, VOCAB.size, pad.shape), batch["tokens"]))
    assert torch.allclose(loss_and_stats(m, noisy)[0], loss, atol=1e-6)
    # Nor does the batch it is padded in: each sample alone gives the same per-token terms
    alone = sum(float(loss_and_stats(m, batch_of_one(batch, i))[1]["loss_sum"]) for i in range(4))
    assert abs(alone - float(stats["loss_sum"])) < 1e-4


def batch_of_one(batch, i):
    L = int(batch["length"][i])
    return {k: (v[i:i + 1, :L] if torch.is_tensor(v) and v.dim() == 2 else v) for k, v in batch.items()}


class NextTokenOracle(torch.nn.Module):
    """Stub model: the hidden state at position p is the one-hot of the token at p + offset, and the
    head is the identity. offset 1: correct predictions at pred_pos; offset 0: correct only if read
    at the answer's own position."""

    def __init__(self, offset=1, wrong_rows=()):
        super().__init__()
        self.offset, self.wrong_rows = offset, set(wrong_rows)

    def forward(self, tokens):
        shifted = torch.roll(tokens, -self.offset, dims=1) if self.offset else tokens.clone()
        for r in self.wrong_rows:
            shifted[r] = (shifted[r] + 1) % VOCAB.size
        return 30.0 * F.one_hot(shifted, VOCAB.size).float()

    def head(self, h):
        return h


def loaded(task, n):
    batch = batch_of(task, n)
    batch["num_targets"] = torch.tensor([make_sample(task, 0, i).num_targets for i in range(n)])
    return {"batches": [batch], "config": task, "num_samples": n, "tokens_mean": 0.0}


def test_evaluation_uses_pred_pos():
    data = loaded(MULTI, 6)
    r = evaluate_set(NextTokenOracle(offset=1), data, "cpu")
    assert r["n"] == 12 and r["correct"] == 12 and r["accuracy"] == 1.0  # 2 queries x 6 samples
    assert r["first_query_n"] == 6 and r["first_query_correct"] == 6
    assert abs(r["chance"] - 0.25) < 1e-12 and r["loss"] < 1e-3
    # Read at the answer's own position, the same oracle would be right; the evaluation must not be
    r0 = evaluate_set(NextTokenOracle(offset=0), data, "cpu")
    assert r0["correct"] == 0
    # Wrong answers in two samples: 4 of 12 wrong; the interval is Wilson's; per (d, b) counts add up
    r2 = evaluate_set(NextTokenOracle(offset=1, wrong_rows=(1, 4)), data, "cpu")
    assert r2["correct"] == 8 and (r2["ci_low"], r2["ci_high"]) == wilson(8, 12)
    assert r2["first_query_n"] == 6 and r2["first_query_correct"] == 4  # rows 1 and 4 wrong in both queries
    assert sum(s["n"] for s in r2["by_db"].values()) == 12 and sum(s["correct"] for s in r2["by_db"].values()) == 8
    lo, hi = wilson(8, 12)
    assert 0.39 < lo < 0.40 and 0.86 < hi < 0.87  # 8/12: [0.391, 0.862]
    # First queries by depth and by branching: the queries of each value, adding up to the first queries
    first = [(int(batch_d), int(batch_b), row) for row, (batch_d, batch_b) in enumerate(first_query_db(data["batches"][0]))]
    for key, col, prefix in (("first_query_by_depth", 0, "d"), ("first_query_by_branching", 1, "b")):
        split = r2[key]
        values = sorted({q[col] for q in first})
        assert len(values) > 1 and sorted(split) == sorted(f"{prefix}{v}" for v in values), (key, split.keys())
        for v in values:
            rows = [q[2] for q in first if q[col] == v]
            assert split[f"{prefix}{v}"]["n"] == len(rows)
            assert split[f"{prefix}{v}"]["correct"] == sum(row not in (1, 4) for row in rows)
    # A set whose first queries all have one d and b gets no split
    one = TaskConfig(targets_mode="fixed", depth=2, branching=2, num_queries=1, num_targets=3, total_edges=12)
    r1 = evaluate_set(NextTokenOracle(offset=1), loaded(one, 4), "cpu")
    assert "first_query_by_depth" not in r1 and "first_query_by_branching" not in r1


def first_query_db(batch):
    """(d, b) of each sample's first query, by row."""
    out = []
    for row in range(batch["tokens"].shape[0]):
        m = (batch["role"][row] == 1) & (batch["query_index"][row] == 0)
        d, b = batch["depth"][row][m].unique(), batch["branching"][row][m].unique()
        assert len(d) == 1 and len(b) == 1
        out.append((int(d), int(b)))
    return out


class WrongAt(NextTokenOracle):
    """The next-token oracle, wrong at the given (row, token position) targets only."""

    def __init__(self, cells):
        super().__init__(offset=1)
        self.cells = cells

    def forward(self, tokens):
        shifted = torch.roll(tokens, -1, dims=1)
        for r, t in self.cells:
            shifted[r, t - 1] = (shifted[r, t - 1] + 1) % VOCAB.size
        return 30.0 * F.one_hot(shifted, VOCAB.size).float()


def _intermediate_cells(batch, query):
    """(row, position) of one intermediate answer token of the given query in each row that has one."""
    out = []
    for r in range(batch["tokens"].shape[0]):
        pos = ((batch["role"][r] == 2) & (batch["query_index"][r] == query)).nonzero().flatten()
        if len(pos):
            out.append((r, int(pos[0])))
    return out


def test_exact_match():
    """Exact match: a query counts only if every answer token is right. In the path format, a wrong
    intermediate node leaves the final answer right but the query wrong, in the objective and in
    the evaluation alike; in the direct format exact match is the final answer's accuracy."""
    path = MULTI.replace(answer_format="path")
    data = loaded(path, 8)
    batch = data["batches"][0]
    db = first_query_db(batch)
    cells = _intermediate_cells(batch, 0)[:2] + _intermediate_cells(batch, 1)[:1]
    assert len(cells) == 3 and len({r for r, _ in cells}) >= 2
    rows0 = {r for r, t in cells if int(batch["query_index"][r, t]) == 0}
    oracle = WrongAt(cells)
    _, stats = loss_and_stats(oracle, batch)
    assert int(stats["final_correct"]) == int(stats["final_n"]) == 16  # every final answer right
    assert int(stats["exact_n"]) == 16 and int(stats["exact_correct"]) == 13
    assert int(stats["first_exact_correct"]) == 8 - len(rows0) and int(stats["first_correct"]) == 8
    for v in range(1, 4):
        assert int(stats["first_exact_correct_by_depth"][v]) == sum(q[0] == v and r not in rows0 for r, q in enumerate(db))
    assert int(stats["exact_n_by_depth"].sum()) == 16 and int(stats["exact_correct_by_depth"].sum()) == 13
    r = evaluate_set(oracle, data, "cpu")
    assert r["accuracy"] == 1.0 and r["first_query_accuracy"] == 1.0
    assert abs(r["exact_match"] - 13 / 16) < 1e-12 and abs(r["first_query_exact_match"] - (8 - len(rows0)) / 8) < 1e-12
    by = r["first_query_exact_match_by_depth"]
    assert sum(s["n"] for s in by.values()) == 8 and sum(s["correct"] for s in by.values()) == 8 - len(rows0)
    assert sum(s["correct"] for s in r["exact_match_by_depth"].values()) == 13
    # Direct format: exact match = final-answer accuracy, in the objective and the evaluation
    direct = loaded(MULTI, 6)
    wrong = NextTokenOracle(offset=1, wrong_rows=(1, 4))
    _, st = loss_and_stats(wrong, direct["batches"][0])
    assert int(st["exact_correct"]) == int(st["final_correct"]) and int(st["first_exact_correct"]) == int(st["first_correct"])
    r = evaluate_set(wrong, direct, "cpu")
    assert r["exact_match"] == r["accuracy"] and r["first_query_exact_match"] == r["first_query_accuracy"]


class Predicts(NextTokenOracle):
    """The next-token oracle, except that it predicts the given token for the given (row, position)."""

    def __init__(self, cells):
        super().__init__(offset=1)
        self.cells = cells

    def forward(self, tokens):
        shifted = torch.roll(tokens, -1, dims=1)
        for (r, t), tok in self.cells.items():
            shifted[r, t - 1] = tok
        return 30.0 * F.one_hot(shifted, VOCAB.size).float()


def test_frontier_levels():
    """Bracket levels of frontier answers: two children swapped at level 1 make level 1 wrong but
    its set right; a wrong node at level 2 makes level 2 wrong, set included; the other levels and
    the final selection stay right; exact match fails for both queries. The direct format has no
    levels."""
    fr = MULTI.replace(answer_format="frontier", branching=2)
    data = loaded(fr, 8)
    batch = data["batches"][0]
    tok = batch["tokens"]
    q0 = [qs[0] for qs in batch["queries"]]
    deep = [r for r, q in enumerate(q0) if q["depth"] >= 2]
    assert len(deep) >= 2
    rs, rw = deep[0], deep[1]
    a = q0[rs]["answer_start"]  # "[ n1 n2 ]" at a .. a + 3
    assert int(tok[rs, a]) == OPEN and int(tok[rs, a + 3]) == CLOSE
    a2 = q0[rw]["answer_start"] + 4  # level 2 of rw: "[ m1 m2 ]" from a2
    assert int(tok[rw, a2]) == OPEN
    cells = {(rs, a + 1): int(tok[rs, a + 2]), (rs, a + 2): int(tok[rs, a + 1]),
             (rw, a2 + 1): (int(tok[rw, a2 + 1]) + 1) % VOCAB.size}
    r = evaluate_set(Predicts(cells), data, "cpu")
    assert r["first_query_accuracy"] == 1.0 and abs(r["first_query_exact_match"] - 6 / 8) < 1e-12
    levels = r["first_query_levels"]
    for dk, v in levels.items():
        d = int(dk[1:])
        rows = [i for i, q in enumerate(q0) if q["depth"] == d]
        assert v["n"] == len(rows) and len(v["level"]) == d and v["final"] == 1.0
        n = len(rows)
        for k in range(1, d + 1):
            bad = (rs in rows and k == 1) + (rw in rows and k == 2)
            bad_set = rw in rows and k == 2
            assert abs(v["level"][k - 1] - (n - bad) / n) < 1e-12, (dk, k, v)
            assert abs(v["level_set"][k - 1] - (n - bad_set) / n) < 1e-12, (dk, k, v)
    # With nothing wrong, every level is right; the direct format has no levels
    clean = evaluate_set(NextTokenOracle(offset=1), data, "cpu")["first_query_levels"]
    assert all(x == 1.0 for v in clean.values() for x in v["level"] + v["level_set"])
    assert "first_query_levels" not in evaluate_set(NextTokenOracle(offset=1), loaded(MULTI, 4), "cpu")


def test_dfs_token_kinds():
    """dfs and dfs_sep answers: token accuracy by kind (successor, backtrack, branch_start, and the
    ">" separators of dfs_sep) per depth of the first queries, against kinds recomputed from the
    query records; an error at one token of each kind lowers that kind only. Branch starts and
    backtracks also by their offset within the answer. Direct and frontier answers have no kinds."""
    for fmt, kinds_of_fmt in (("dfs", ("successor", "backtrack", "branch_start")),
                              ("dfs_sep", ("successor", "backtrack", "branch_start", "separator"))):
        data = loaded(MULTI.replace(answer_format=fmt, branching=2), 12)
        batch = data["batches"][0]
        tok = batch["tokens"]
        q0 = [qs[0] for qs in batch["queries"]]
        kinds = {}  # (row, position) -> kind, first queries only
        sep_pos = {}  # (row, position) of a ">" -> the index within its branch of the node before it
        for r, q in enumerate(q0):
            nodes = 0
            for t in range(q["answer_start"], q["answer_end"]):
                if int(tok[r, t]) == BACKTRACK:
                    kinds[(r, t)] = "backtrack"
                    nodes = 0
                elif int(tok[r, t]) == ARROW:
                    kinds[(r, t)] = "separator"
                    sep_pos[(r, t)] = nodes
                elif t == q["answer_start"] or int(tok[r, t - 1]) == BACKTRACK:
                    kinds[(r, t)] = "branch_start"
                else:
                    kinds[(r, t)] = "successor"
                    if fmt == "dfs_sep":
                        assert int(tok[r, t - 1]) == ARROW
                if int(tok[r, t]) not in (BACKTRACK, ARROW):
                    nodes += 1
        assert set(kinds.values()) == set(kinds_of_fmt), fmt
        pick = {}
        for kind in kinds_of_fmt:
            cells = [rt for rt, k in kinds.items() if k == kind and rt[0] not in {x[0] for x in pick.values()}
                     and (kind != "branch_start" or int(tok[rt[0], rt[1] - 1]) == BACKTRACK)]
            assert cells, (fmt, kind)
            pick[kind] = cells[0]
        wrong = {rt: (int(tok[rt]) + 1) % VOCAB.size for rt in pick.values()}
        r = evaluate_set(Predicts(wrong), data, "cpu")
        got = r["first_query_token_kinds"]
        for d in sorted({q["depth"] for q in q0}):
            for kind in ("successor", "backtrack", "branch_start", "separator"):
                cells = [rt for rt, k in kinds.items() if k == kind and q0[rt[0]]["depth"] == d]
                if not cells:
                    assert kind not in got[f"d{d}"]
                    continue
                bad = sum(rt in wrong for rt in cells)
                assert got[f"d{d}"][kind]["n"] == len(cells)
                assert abs(got[f"d{d}"][kind]["accuracy"] - (len(cells) - bad) / len(cells)) < 1e-12, (fmt, d, kind)
        assert abs(r["first_query_exact_match"] - (12 - len(kinds_of_fmt)) / 12) < 1e-12, fmt
        # branch starts and backtracks by their offset within the answer
        assert pick["branch_start"][1] - q0[pick["branch_start"][0]]["answer_start"] > 0
        for kind in ("branch_start", "backtrack"):
            by_off = r[f"first_query_{kind}_by_offset"]
            for d in sorted({q["depth"] for q in q0}):
                off = {}
                for rt, k in kinds.items():
                    if k == kind and q0[rt[0]]["depth"] == d:
                        off.setdefault(rt[1] - q0[rt[0]]["answer_start"], []).append(rt)
                got_d = by_off[f"d{d}"]
                assert got_d["offset"] == sorted(off), (fmt, kind, d)
                for o, n, acc in zip(got_d["offset"], got_d["n"], got_d["accuracy"]):
                    bad = sum(rt in wrong for rt in off[o])
                    assert n == len(off[o]) and abs(acc - (n - bad) / n) < 1e-12, (fmt, kind, d, o)
                if fmt == "dfs_sep":  # branch k starts at (k - 1) * 2d, its <bt> at k * 2d - 1
                    step = 2 * d
                    assert all(o % step == (0 if kind == "branch_start" else step - 1) for o in off), (kind, d)
        # dfs_sep: separators by the index of the node before them in its branch (1 ... d - 1)
        if fmt == "dfs":
            assert "first_query_separator_by_position" not in r
            continue
        by_pos = r["first_query_separator_by_position"]
        assert sep_pos[pick["separator"]] >= 1
        for d in sorted({q["depth"] for q in q0}):
            cells = [rt for rt in sep_pos if q0[rt[0]]["depth"] == d]
            assert len(by_pos[f"d{d}"]["n"]) == (d - 1 if cells else 0)
            for i in range(1, d):
                at = [rt for rt in cells if sep_pos[rt] == i]
                assert by_pos[f"d{d}"]["n"][i - 1] == len(at) > 0
                bad = sum(rt in wrong for rt in at)
                assert abs(by_pos[f"d{d}"]["accuracy"][i - 1] - (len(at) - bad) / len(at)) < 1e-12, (d, i)
    for fmt in ("direct", "frontier"):
        assert "first_query_token_kinds" not in evaluate_set(NextTokenOracle(offset=1),
                                                             loaded(MULTI.replace(answer_format=fmt), 4), "cpu")


class TermPredicts(Predicts):
    """Predicts, over the vocabulary with the terminal tokens."""

    def forward(self, tokens):
        shifted = torch.roll(tokens, -1, dims=1)
        for (r, t), tok in self.cells.items():
            shifted[r, t - 1] = tok
        return 30.0 * F.one_hot(shifted, TERM_VOCAB.size).float()


def test_dfs_term_token_kinds_and_exact_match_by_branching():
    """dfs_term answers: the kinds successor, separator, terminal (⊥, ★), backtrack, branch_start
    and end (the token after the answer) per depth of the first queries, against kinds recomputed
    from the tokens; an error at one token of each kind lowers that kind only; a wrong ⊥ or ★
    (with the target right) fails the query's exact match, a wrong end token doesn't; the end
    kind counts either end token (; or EOS) as right; separators by position run to d (">"
    before the terminal token). Exact match by branching on a set mixing branchings, adding up
    to the first queries."""
    task = MULTI.replace(answer_format="dfs_term", branching=2, terminal_edges=True)
    data = loaded(task, 12)
    batch = data["batches"][0]
    tok, role = batch["tokens"], batch["role"]
    q0 = [qs[0] for qs in batch["queries"]]
    kinds, sep_pos, level = {}, {}, {}  # level: the position within its branch, by kind
    for r, q in enumerate(q0):
        nodes = 0
        for t in range(q["answer_start"], q["answer_end"]):
            x = int(tok[r, t])
            if x == BACKTRACK:
                kinds[(r, t)] = "backtrack"
                nodes = 0
            elif x == ARROW:
                kinds[(r, t)] = "separator"
                sep_pos[(r, t)] = nodes
            elif x in (DEAD_END, TARGET_END):
                kinds[(r, t)] = "terminal"
                level[(r, t)] = nodes
                assert int(tok[r, t - 1]) == ARROW and int(tok[r, t + 1]) in ((BACKTRACK,) if x == DEAD_END else (1, 2, 10))
            elif t == q["answer_start"] or int(tok[r, t - 1]) == BACKTRACK:
                kinds[(r, t)] = "branch_start"
            else:
                kinds[(r, t)] = "successor"
                assert int(tok[r, t - 1]) == ARROW
                level[(r, t)] = nodes + 1
            if VOCAB.is_node(x):
                nodes += 1
        kinds[(r, q["answer_end"])] = "end"
    all_kinds = ("successor", "backtrack", "branch_start", "separator", "terminal", "end")
    assert set(kinds.values()) == set(all_kinds)
    pick, used = {}, set()
    for kind in all_kinds:
        cells = [rt for rt, k in kinds.items() if k == kind and rt[0] not in used and int(role[rt]) != 1
                 and (kind != "branch_start" or int(tok[rt[0], rt[1] - 1]) == BACKTRACK)]
        assert cells, kind
        pick[kind] = cells[0]
        used.add(cells[0][0])
    wrong = {rt: int(tok[rt]) + 1 if int(tok[rt]) < TARGET_END else BACKTRACK for rt in pick.values()}
    r = evaluate_set(TermPredicts(wrong), data, "cpu")
    assert r["first_query_accuracy"] == 1.0  # no final answer (the target) among the errors
    assert abs(r["first_query_exact_match"] - (12 - 5) / 12) < 1e-12  # every error but the end token's
    got = r["first_query_token_kinds"]
    for d in sorted({q["depth"] for q in q0}):
        for kind in all_kinds:
            cells = [rt for rt, k in kinds.items() if k == kind and q0[rt[0]]["depth"] == d]
            if not cells:
                assert kind not in got[f"d{d}"]
                continue
            bad = sum(rt in wrong for rt in cells)
            assert got[f"d{d}"][kind]["n"] == len(cells)
            assert abs(got[f"d{d}"][kind]["accuracy"] - (len(cells) - bad) / len(cells)) < 1e-12, (d, kind)
        cells = [rt for rt in sep_pos if q0[rt[0]]["depth"] == d]
        by_pos = r["first_query_separator_by_position"][f"d{d}"]
        assert len(by_pos["n"]) == d and all(by_pos["n"][i - 1] == sum(sep_pos[rt] == i for rt in cells) > 0
                                             for i in range(1, d + 1))
        # successors at levels 2 ... d, terminals at level d; each error counted at its own level
        for kind in ("successor", "terminal"):
            got_pos = r[f"first_query_{kind}_by_position"][f"d{d}"]
            at_d = [rt for rt, k in kinds.items() if k == kind and q0[rt[0]]["depth"] == d]
            assert len(got_pos["n"]) == (d if at_d else 0), (kind, d)
            for i in range(1, len(got_pos["n"]) + 1):
                at = [rt for rt in at_d if level[rt] == i]
                assert got_pos["n"][i - 1] == len(at), (kind, d, i)
                assert at or kind == "terminal" or i == 1
                if at:
                    bad = sum(rt in wrong for rt in at)
                    assert abs(got_pos["accuracy"][i - 1] - (len(at) - bad) / len(at)) < 1e-12, (kind, d, i)
            if kind == "terminal" and at_d:
                assert all(level[rt] == d for rt in at_d) and got_pos["n"][d - 1] == len(at_d)
    # The end kind is right for either end token: ; for EOS and EOS for ; at every first query
    swapped = {rt: (2 if int(tok[rt]) == 10 else 10) for rt, k in kinds.items() if k == "end"}
    r2 = evaluate_set(TermPredicts(swapped), data, "cpu")
    assert all(v["end"]["accuracy"] == 1.0 for v in r2["first_query_token_kinds"].values())
    assert r2["first_query_exact_match"] == 1.0
    # Exact match by branching (b = 1 or 2 here), one wrong terminal token in each of two rows
    mixed = loaded(MULTI.replace(answer_format="dfs_term", terminal_edges=True), 12)
    b0 = mixed["batches"][0]
    q0 = [qs[0] for qs in b0["queries"]]
    rows = [0, 1]
    cells = {}
    for r in rows:
        t = q0[r]["answer_end"] - 1  # ★
        assert int(b0["tokens"][r, t]) == TARGET_END
        cells[(r, t)] = DEAD_END
    res = evaluate_set(TermPredicts(cells), mixed, "cpu")
    by_b = res["first_query_exact_match_by_branching"]
    assert sorted(by_b) == sorted(f"b{b}" for b in {q["branching"] for q in q0})
    for bk, s in by_b.items():
        n = sum(q["branching"] == int(bk[1:]) for q in q0)
        bad = sum(q0[r]["branching"] == int(bk[1:]) for r in rows)
        assert s["n"] == n and s["correct"] == n - bad, (bk, s)
    assert sum(s["n"] for s in res["exact_match_by_branching"].values()) == 24  # 2 queries x 12


class StridePredicts(Predicts):
    """Predicts, over the vocabulary with the stride tokens."""

    def forward(self, tokens):
        shifted = torch.roll(tokens, -1, dims=1)
        for (r, t), tok in self.cells.items():
            shifted[r, t - 1] = tok
        return 30.0 * F.one_hot(shifted, STRIDE_VOCAB.size).float()


def test_strided_hops_and_exact_match():
    """Strided dfs_term (a written set, through load_set): stride tokens are given (no loss, not
    scored, outside exact match: a wrong prediction there changes nothing); the token after a
    stride token is a successor or a terminal, never a branch start; first_query_hops has, per step
    token and depth, the counts of storage.hop_metadata for each kind of landing; with the oracle
    every hop is right, and with one wrong node equal to the 1-hop successor and one equal to
    another node, the node accuracy, node_wrong and node_wrong_is_hop1 follow, as do the query's
    exact match and the edge-order split (after + before = the nodes of a >2 step)."""
    from looped_lm.dataset_generation.storage import hop_metadata, write_set
    from looped_lm.evaluation import load_set
    task = TaskConfig(targets_mode="fixed", depth={"range": [1, 5]}, branching={"range": [1, 2]}, num_queries=2,
                      num_targets=4, total_edges=60, terminal_edges=True, absorbing_terminals=True,
                      stride_mix={">": 0.3, ">1": 0.3, ">2": 0.4}, answer_format="dfs_term")
    with tempfile.TemporaryDirectory() as d:
        write_set(os.path.join(d, "s"), task, 40, seed=2, stream=5, readable=0)
        data = load_set(os.path.join(d, "s"))
    assert len(data["batches"]) == 1
    batch = data["batches"][0]
    tok, role, mask = batch["tokens"], batch["role"], batch["loss_mask"]
    stride = torch.isin(tok, torch.tensor(STRIDE_TOKENS))
    assert stride.any() and (role[stride] == 7).all() and not mask[stride].any()
    q0 = [qs[0] for qs in batch["queries"]]
    expected, starts = {}, 0
    for r, q in enumerate(q0):
        n = int(batch["length"][r])
        hm = hop_metadata(tok[r, :n].numpy(), batch["queries"][r])
        for t in range(q["answer_start"], q["answer_end"]):
            if hm["hop_k"][t]:
                key = (">%d" % hm["hop_k"][t] if hm["hop_given"][t] else ">", q["depth"], int(hm["hop_kind"][t]))
                expected.setdefault(key, []).append((r, t))
            if t == q["answer_start"] or int(tok[r, t - 1]) == BACKTRACK:
                starts += 1
    names = {1: "node", 2: "terminal_exact", 3: "terminal_absorbed"}
    r0 = evaluate_set(StridePredicts({}), data, "cpu")
    assert r0["first_query_exact_match"] == 1.0
    assert sum(v.get("branch_start", {}).get("n", 0) for v in r0["first_query_token_kinds"].values()) == starts
    hops = r0["first_query_hops"]
    assert {k[0] for k in expected} == set(hops) == {">", ">1", ">2"}
    for (step, depth, kind), cells in expected.items():
        e = hops[step][f"d{depth}"][names[kind]]
        assert e["n"] == len(cells) and e["accuracy"] == 1.0, (step, depth, kind)
    # Two wrong 2-hop nodes in different rows: one equal to the 1-hop successor, one to the source;
    # and a "wrong" prediction at a stride token, which must count nowhere
    nodes = [rt for (step, depth, kind), cells in expected.items() if step == ">2" and kind == 1 for rt in cells]
    (ra, ta), (rb, tb) = nodes[0], next(rt for rt in nodes if rt[0] != nodes[0][0])
    hop1 = int(hop_metadata(tok[ra].numpy(), batch["queries"][ra])["hop1"][ta])
    rs, ts = next(rt for rt in zip(*stride.nonzero(as_tuple=True)) if int(rt[0]) not in (ra, rb))
    cells = {(ra, ta): hop1, (rb, tb): q0[rb]["source"], (int(rs), int(ts)): ARROW}
    r1 = evaluate_set(StridePredicts(cells), data, "cpu")
    assert abs(r1["first_query_exact_match"] - (40 - 2) / 40) < 1e-12
    for depth in {q0[ra]["depth"], q0[rb]["depth"]}:
        e = r1["first_query_hops"][">2"][f"d{depth}"]
        cnt = len(expected[(">2", depth, 1)])
        bad = [rt for rt in ((ra, ta), (rb, tb)) if q0[rt[0]]["depth"] == depth]
        assert e["node"]["n"] == cnt and abs(e["node"]["accuracy"] - (cnt - len(bad)) / cnt) < 1e-12
        assert e["node_wrong"] == len(bad)
        assert e["node_wrong_is_hop1"] == sum(rt == (ra, ta) for rt in bad) / len(bad)
        assert e["node_edge_after"]["n"] + e["node_edge_before"]["n"] == cnt
    assert all(e.get("node_wrong", 0) == 0 for step in (">", ">1") for e in r1["first_query_hops"][step].values())
    # The flat metrics of the periodic evaluation (several depths here: with the depth in the name)
    flat = hop_metrics(r1, "eval/s/first_query_")
    d = q0[ra]["depth"]
    assert flat[f"eval/s/first_query_d{d}_stride2_node"] == r1["first_query_hops"][">2"][f"d{d}"]["node"]["accuracy"]
    assert {k.rsplit("_", 1)[0].split("_")[-1] for k in flat if k.endswith("_node")} == {"step", "stride1", "stride2"}


def test_logit_lens():
    """The logit lens (diagnostics/logit_lens.py): one reading after the embedding and after every
    block applied (P + n_loops x C + K), labelled in order; the last reading is the model's own
    top prediction; probe_set counts the >2 node positions of the first queries (n as in the hop
    metrics), and at the last layer its share of 2-hop hits is the evaluation's 2-hop node
    accuracy."""
    from looped_lm.dataset_generation.storage import write_set
    from looped_lm.diagnostics.logit_lens import layer_labels, lens_top, probe_set
    from looped_lm.evaluation import load_set
    task = TaskConfig(targets_mode="fixed", depth={"range": [3, 5]}, branching=1, num_queries=2, num_targets=4,
                      total_edges=40, terminal_edges=True, absorbing_terminals=True, stride_mix={">2": 1},
                      answer_format="dfs_term")
    with tempfile.TemporaryDirectory() as d:
        write_set(os.path.join(d, "s"), task, 12, seed=1, stream=2, readable=0)
        data = load_set(os.path.join(d, "s"))
    for kw in (dict(core_layers=2), dict(prelude_layers=1, core_layers=1, coda_layers=1, n_loops=3)):
        model = tiny_model(vocab_size=STRIDE_VOCAB.size, **kw).eval()
        c = model.config
        labels = layer_labels(model)
        assert len(labels) == 1 + c.effective_depth and labels[0] == "embed"
        tok = data["batches"][0]["tokens"]
        rows, pos = torch.tensor([0, 1, 2]), torch.tensor([20, 30, 40])
        top = lens_top(model, tok, rows, pos)
        with torch.no_grad():
            assert torch.equal(top[-1], model.head(model(tok))[rows, pos].argmax(-1))
        r = probe_set(model, data, 2, 1)
        res = evaluate_set(model, data, "cpu")
        node = [e["node"] for e in res["first_query_hops"][">2"].values()]
        assert r["n"] == sum(x["n"] for x in node) > 0 and r["layers"] == labels
        assert abs(r["top_is_hop2"][-1] - sum(x["n"] * x["accuracy"] for x in node) / r["n"]) < 1e-9


def test_edge_isolation():
    """Prompt isolation (diagnostics/edge_isolation.py): the mask is causal everywhere; within the
    edge list (after BOS, before T:) each position sees only BOS and the earlier tokens of its own
    3-token edge; in mode isolated, each position of the target list (T: up to the first Q:) only
    BOS and the earlier target-list positions; queries and answers see everything before them
    (checked against an explicit construction). An explicit causal mask gives the model's default
    output; mode full is the model. With edges isolated, changing one edge's tokens leaves the
    other edges' hidden states unchanged; the target list sees the change in mode edges and not in
    mode isolated; the queries see it in both."""
    from looped_lm.diagnostics.edge_isolation import Restricted, prompt_mask
    data = loaded(MULTI, 4)
    tok = data["batches"][0]["tokens"]
    for iso in (False, True):
        m = prompt_mask(tok, isolate_targets=iso)
        for b in range(tok.shape[0]):
            L = int(data["batches"][0]["length"][b])
            t_pos = int((tok[b] == 4).nonzero()[0])  # T:
            q_pos = int((tok[b] == 5).nonzero()[0])  # the first Q:
            for q in range(L):
                for k in range(L):
                    if k > q:
                        ok = False
                    elif 1 <= q < t_pos:
                        ok = k == 0 or (1 <= k < t_pos and (k - 1) // 3 == (q - 1) // 3)
                    elif iso and t_pos <= q < q_pos:
                        ok = k == 0 or k >= t_pos
                    else:
                        ok = True
                    assert bool(m[b, 0, q, k]) == ok, (iso, b, q, k)
    model = tiny_model().eval()
    S = tok.shape[1]
    causal = torch.ones(S, S, dtype=torch.bool).tril()[None, None]
    with torch.no_grad():
        assert torch.allclose(model(tok, attn_mask=causal), model(tok), atol=1e-5)
        assert torch.equal(Restricted(model, "full")(tok), model(tok))
        t_pos = int((tok[0] == 4).nonzero()[0])
        q_pos = int((tok[0] == 5).nonzero()[0])
        changed = tok.clone()
        changed[0, 1] = (int(tok[0, 1]) + 1 - 11) % 2048 + 11  # another node name as edge 0's source
        for mode, targets_see in (("edges", True), ("isolated", False)):
            r = Restricted(model, mode)
            h0, h1 = r(tok), r(changed)
            assert torch.allclose(h0[0, 4:t_pos], h1[0, 4:t_pos], atol=1e-6)  # edges 1, 2, ...: unchanged
            assert not torch.allclose(h0[0, 1:4], h1[0, 1:4])  # edge 0 itself changes
            assert torch.allclose(h0[0, t_pos:q_pos], h1[0, t_pos:q_pos], atol=1e-6) != targets_see
            assert not torch.allclose(h0[0, q_pos:], h1[0, q_pos:])  # the queries see it


def test_first_query_counts_by_depth_and_branching():
    """The objective's first-query counts by d and b: the first queries of each value, adding up to
    first_n / first_correct; bin 0 stays empty on the graph task."""
    batch = batch_of(MULTI, 8)
    db = first_query_db(batch)
    _, stats = loss_and_stats(NextTokenOracle(offset=1, wrong_rows=(2, 5)), batch)
    for key, col in (("depth", 0), ("branching", 1)):
        n, k = stats[f"first_n_by_{key}"].tolist(), stats[f"first_correct_by_{key}"].tolist()
        assert sum(n) == int(stats["first_n"]) == 8 and sum(k) == int(stats["first_correct"]) == 6
        assert n[0] == 0
        for v in range(1, len(n)):
            assert n[v] == sum(q[col] == v for q in db)
            assert k[v] == sum(q[col] == v and row not in (2, 5) for row, q in enumerate(db))


def test_learning_rate_schedule():
    cfg = TrainConfig(lr=1e-3, warmup_steps=10, steps=110, min_lr_ratio=0.1)
    assert abs(lr_at(0, cfg) - 1e-4) < 1e-12 and abs(lr_at(9, cfg) - 1e-3) < 1e-12
    assert abs(lr_at(10, cfg) - 1e-3) < 1e-12 and abs(lr_at(60, cfg) - 0.55e-3) < 1e-12
    assert abs(lr_at(110, cfg) - 1e-4) < 1e-12


def test_tiny_model_overfits_one_batch():
    m = tiny_model(width=64, num_heads=2, head_dim=32, mlp_hidden=128)
    batch = batch_of(TASK, 4)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(300):
        loss, _ = loss_and_stats(m, batch)
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert float(loss) < 0.05, float(loss)


def test_resume_reproduces_uninterrupted_run():
    common = dict(steps=12, warmup_steps=3, batch_size=4, num_workers=0, eval_interval=0, ckpt_interval=0,
                  keep_interval=0, log_interval=4, wandb="off", device="cpu", lr=3e-3)
    model_cfg = ModelConfig(**TINY)
    with tempfile.TemporaryDirectory() as d:
        full = train(TrainConfig(run_name="full", out_dir=d, **common), model_cfg, TASK, record_losses=True)
        first = train(TrainConfig(run_name="split", out_dir=d, **common), model_cfg, TASK, stop_after=6,
                      record_losses=True)
        assert first["step"] == 6 and os.path.exists(os.path.join(d, "split", "ckpt_latest.pt"))
        second = train(TrainConfig(run_name="split", out_dir=d, **common), model_cfg, TASK, record_losses=True)
        assert second["step"] == 12 and len(second["losses"]) == 6
        assert np.allclose(first["losses"], full["losses"][:6], rtol=0, atol=1e-7)
        assert np.allclose(second["losses"], full["losses"][6:], rtol=0, atol=1e-6), (second["losses"], full["losses"][6:])
        # Training logs first-query accuracy by d and b (TASK: d, b in 1-2), never a bin 0
        import json
        rows = [json.loads(l) for l in open(os.path.join(d, "full", "metrics.jsonl"))]
        split = [{k: v for k, v in r.items() if k.startswith("train/first_query_accuracy_")} for r in rows
                 if "train/loss" in r]
        assert split and all(s for s in split)
        assert {k for s in split for k in s} <= {f"train/first_query_accuracy_{p}{v}" for p in "db" for v in (1, 2)}
        assert all(0.0 <= v <= 1.0 for s in split for v in s.values())
        # A different model or data stream refuses to resume
        try:
            train(TrainConfig(run_name="split", out_dir=d, **dict(common, steps=20, seed=1)), model_cfg, TASK)
        except ValueError as e:
            assert "different seed" in str(e)
        else:
            raise AssertionError("resuming with another seed must fail")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
