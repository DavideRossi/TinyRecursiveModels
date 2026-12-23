"""Stage E, using the fact: test 4 of docs/Bounded_Latent_Reasoning_plan.md (the reference: the lock as
tokens, the block, the scoring, the criteria and the reading rule). The stage A walker stays frozen.

    python -m looped_lm.extrap.lock_use --arm main --walker checkpoints/extrap/blrA_s0 --seed 0 --run_name blrE_main_s0
    python -m looped_lm.extrap.lock_use ... --bench_steps 200   (the step time; nothing written)
    python -m looped_lm.extrap.lock_use --report RUN_DIR [RUN_DIR ...] [--checks RUN_DIR]

The graphs: retention_data.py with listing=True (stage C2's sample and the lock's listing order). One sample:
- Walk 1, O, the step record with the key K_{k*} on the marked hop's entry (where visited), the feedback head
  and the gated update: stage C2's (retention.py). The record is then discarded.
- The lock, after O: "lock:" and four entries "K_sigma[c] > exits[c]" in the edge format, entry c at slot s
  where listing[s] = c. Edge isolation: each entry sees BOS and its own earlier tokens, "lock:" BOS and
  itself; nothing before the lock sees it, and it sees nothing of the prompt or O. Every entry takes the
  position ids of the edge list's last edge (3 edges - 2 ... 3 edges), "lock:" the "T:" slot's (3 edges + 1).
  The frozen prelude and core run once over it (iteration 1); the block reads the core outputs. The K tokens'
  input embeddings are the trainable K1-K4 rows (the record's keys); "lock:" has a trainable embedding.
- The block at the decision position D (embedding e_D; not through the frozen network): two layers, one head,
  pre-norm, no MLP, no positions, over [o'; the 13 lock positions]: x_l = x_{l-1} + sum_j a_lj W_vl norm(s_j),
  a_l = softmax((W_ql norm(x_{l-1})) . (W_kl norm(s_j)) / sqrt(W)), x_0 = e_D.
- The decision: logit_i = (W_o norm(x_2)) . E(e_i) / sqrt(W) over the four exits in the candidate order
  (independent of the listing), E the walker's frozen embeddings. Cross-entropy on the correct exit over the
  visited samples (the oracle: all). Walk 2 from the chosen exit (scored, not trained).
Arms: main (above) and oracle (no record, no merge: o' = o + rms(o) unit(K_{k*}), o from e_O fixed at the "?"
row; K1-K4, e_D, "lock:", the block and W_o train).
--layers 1 (fallback (i), the second attempt): one layer, its query W_q norm(o') over the 13 lock positions only
(not O); x_1 = e_D + sum_j a_j W_v norm(s_j); the decision as above. Logged in both: each layer's attention
entropy and logit scale (the std of q . k / sqrt(W) over the attended positions), the gradient norm reaching W_q
and W_k (each logged training step, before clipping), accuracy per key, the last layer's mass on the other
entries by token, the first check at or above 0.98.
--wf_init o_rms (the third attempt, main): W_f's initial draw multiplied by mean rms(o) / mean rms(g * W_f f) over the
step-0 batch, so the update starts at about o's RMS (the factor and both RMS values saved in config.json). Logged
at every check, detached from training: linear probes for K on o' and on f (4-way logistic regression, fit on half
the check's labelled samples, scored on the other half). Reported: no collapse through step 1,000 (entropy above
1 at the checks, the gradient norm reaching W_q above 1e-4 at the logged steps), the probe on o' above 0.9 by then.
--attn qknorm (the fourth attempt, main, with --layers 1 --wf_init o_rms): QK-norm in the block and in the feedback
head: q and k scaled to unit length, the logits TAU * cos(q, k) with TAU fixed at 5 (in place of q . k / sqrt(W)),
so no logit leaves [-5, 5]. Reported over main's seeds: the gradient norm reaching W_q above 1e-4 through step
1,000, and the probe for K on o' above 0.9 by step 2,000.

Training: a fixed 10,000 steps; checks every check_interval steps on split eval seed EVAL_SEED (check_samples
per w, the drawn mapping), logged only; the final weights scored on split eval seed score_seed (90123),
score_samples per w = 1 ... 4, with the 24-mapping sweep: o' saved once per sample, the lock rebuilt under each
of the 24 mappings (the sample's own listing order), each choice inverted to the key it implies. Per run: the
accuracy over the sweep (the share of the 24 implying k*, over the visited samples; the oracle: all: the
criterion), the drawn mapping's accuracy, consistency (the share of the 24 implying the modal key: its
distribution, median, and how often the modal key is k*), layer 1's mass on O, layer 2's mass on the correct
entry by token (K, >, e), on the other entries, on O and on "lock:"; the visit rate, the loss split, end to end
and its ceiling; per w and per (w, j). A main run passes with the sweep's accuracy >= 0.90, an oracle run with
>= 0.98. --report: test 4 holds if main passes in >= 2 of 3 seeds; main is read only if the oracle passes in
3 of 3.
"""
import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import ARROW, ASK, BOS, NODE_POOL, TARGETS
from ..model.layers import RMSNorm
from .cot import listed_targets
from .data import EVAL_SEED, isolation
from .exclusion import O_FAILURE, _f, _unit, load_walker, outcome_of, outer_state, record_mask, walk
from .frozen import rms
from .retention import (MAPPINGS, Heads, _rate, _verdict, attach_key, lr_at, param_groups, visited_of,
                        walk2_ok)
from .retention_data import DEPTHS, EXITS, FIRST_NODE, LockStream, lock_batch, lock_set

ARMS = ("main", "oracle")
LAYERS = (1, 2)
WF_INITS = ("default", "o_rms")
ATTNS = ("dot", "qknorm")
CONTEXTS = ("lock", "full")  # full (stage E4): the block also attends to the prompt's iteration-1 states
TAU = 5.0                  # qknorm: the logits TAU * cos(q, k)
COLLAPSE_BY, MIN_ENTROPY, MIN_GRAD_Q, PROBE_LINE = 1000, 1.0, 1e-4, 0.9
QK_PROBE_BY = 2000         # qknorm: the probe on o' above PROBE_LINE by this step (the prediction)
SCORE_SEED = 90123
LINE, ORACLE_LINE, SEEDS_NEEDED = 0.90, 0.98, 2
FULL_SHARE = 0.95          # the consistency prediction: >= this share of states at 24 of 24 (reported, not gated)
LOCK = 1 + 3 * EXITS       # the lock's positions: "lock:" and four entries of three tokens
NM = len(MAPPINGS)
BINS = (("24", 24, 24), ("18-23", 18, 23), ("12-17", 12, 17), ("6-11", 6, 11))
EPS = 1e-9


@dataclasses.dataclass
class LockUseConfig:
    walker: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    arm: str = "main"
    seed: int = 0
    walker_step: int = 0      # 0: exclusion.WALKER_STEPS by the walker's directory name
    steps: int = 10000
    batch_size: int = 128
    lr: float = 1e-3
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    check_interval: int = 500
    check_samples: int = 1000
    score_samples: int = 2000
    score_seed: int = SCORE_SEED
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    bench_steps: int = 0
    eval_bs: int = 256
    layers: int = 2           # 1: fallback (i), the query from o' over the lock only
    wf_init: str = "default"  # o_rms: W_f scaled so the update starts at o's RMS (main)
    attn: str = "dot"         # qknorm: TAU * cos(q, k) in the block and the feedback head (main)

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def validate(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if not self.walker:
            raise ValueError("--walker is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.layers not in LAYERS:
            raise ValueError(f"layers must be one of {LAYERS}, got {self.layers}")
        if self.wf_init not in WF_INITS or (self.wf_init != "default" and self.arm != "main"):
            raise ValueError(f"wf_init must be one of {WF_INITS} (o_rms: main only), got {self.wf_init!r}")
        if self.attn not in ATTNS or (self.attn != "dot" and self.arm != "main"):
            raise ValueError(f"attn must be one of {ATTNS} (qknorm: main only), got {self.attn!r}")
        if self.score_seed == EVAL_SEED:
            raise ValueError(f"score_seed must differ from the checks' seed {EVAL_SEED}")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval "
                             f"({self.check_interval})")


# ---------------------------------------------------------------- the pieces

class LockHeads(Heads):
    """Stage C2's pieces without its readout (retention.Heads, variant c2: main, or the oracle's e_O buffer and
    keys), plus e_D, the "lock:" embedding, the block and W_o. K1-K4 start as random directions at key_scale
    (the walker's embedding RMS). layers 2: the block at D over [o'; lock], the first query from e_D; layers 1:
    one layer, its query from o', over the lock only. attn qknorm: the block's and (main) the feedback head's
    logits TAU * cos(q, k) (stage E's runs: main only; stage E2's: both arms). context full (stage E4, two layers):
    forward hands the block the prompt's iteration-1 states too (no new parameters). o_bias (stage E5, two layers): a
    constant the training loop sets, added to layer 1's logit for O before the softmax (0: the block unchanged)."""

    def __init__(self, arm: str, width: int, e_init: torch.Tensor, d_init: torch.Tensor, h_init: torch.Tensor,
                 key_scale: float, eps: float = 1e-5, layers: int = 2, attn: str = "dot", context: str = "lock"):
        if arm not in ARMS or layers not in LAYERS or attn not in ATTNS or context not in CONTEXTS:
            raise ValueError(f"arm must be one of {ARMS}, layers one of {LAYERS}, attn one of {ATTNS} and context one "
                             f"of {CONTEXTS}, got {arm!r}, {layers}, {attn!r}, {context!r}")
        if context == "full" and layers != 2:
            raise ValueError("context full needs the two-layer block")
        super().__init__("c2", arm, width, e_init, eps)
        del self.r_norm, self.r_q, self.r_k
        W = width
        self.layers, self.attn, self.context = layers, attn, context
        self.o_bias = 0.0          # stage E5's head start: added to layer 1's logit for O (two layers; not a parameter)
        with torch.no_grad():
            self.keys.weight.copy_(_unit(self.keys.weight) * float(key_scale))
        self.e_d = nn.Parameter(d_init.detach().clone().float())
        self.e_lock = nn.Parameter(h_init.detach().clone().float())
        self.n_x = nn.ModuleList([RMSNorm(W, eps) for _ in range(layers)])
        self.n_s = nn.ModuleList([RMSNorm(W, eps) for _ in range(layers)])
        self.b_q = nn.ModuleList([nn.Linear(W, W, bias=False) for _ in range(layers)])
        self.b_k = nn.ModuleList([nn.Linear(W, W, bias=False) for _ in range(layers)])
        self.b_v = nn.ModuleList([nn.Linear(W, W, bias=False) for _ in range(layers)])
        self.o_norm = RMSNorm(W, eps)
        self.w_o = nn.Linear(W, W, bias=False)
        for mod in (self.b_q, self.b_k, self.b_v, self.w_o):
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0.0, 0.02)

    def logits(self, k: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """[B, L]: q . k / sqrt(W) (dot) or TAU * cos(q, k) (qknorm), k [B, L, W], q [B, W]."""
        if self.attn == "qknorm":
            return TAU * (F.normalize(k.float(), dim=-1) @ F.normalize(q.float(), dim=-1)[..., None])[..., 0]
        return (k @ q[..., None])[..., 0] / math.sqrt(q.shape[-1])

    def feedback(self, o: torch.Tensor, u: torch.Tensor, hs: torch.Tensor, rmask: torch.Tensor,
                 return_attn: bool = False):
        """Stage C2's feedback head (retention.Heads.feedback); qknorm: its logits TAU * cos(q, k)."""
        if self.attn == "dot":
            return super().feedback(o, u, hs, rmask, return_attn)
        rec = torch.cat([self.fb_norm(hs.float()), u[:, None]], 1)                    # [B, n + 1, W]
        valid = torch.cat([rmask, torch.ones_like(rmask[:, :1])], 1)
        q = self.fb_q(torch.cat([_unit(o), u], -1))
        a = self.logits(self.fb_k(rec), q).masked_fill(~valid, float("-inf")).softmax(-1)
        f = (a[..., None] * self.fb_v(rec)).sum(1)
        return (f, a) if return_attn else f

    def block(self, o2: torch.Tensor, lock: torch.Tensor, o2_layers: list = None, return_states: bool = False,
              prompt: torch.Tensor = None, prompt_valid: torch.Tensor = None) -> tuple:
        """(the last layer's x [B, W], per layer the weights a [B, 1 + LOCK (+ P)], per layer the logits (self.logits)
        [B, 1 + LOCK (+ P)], -inf where not attended; with return_states, per layer x): over [o'; lock [B, LOCK, W]]
        (O first), then (stage E4) the prompt's states prompt [B, P, W], each attended where prompt_valid [B, P]
        (default all). layers 1: the query from o', O not attended (its weight 0). o2_layers: per layer the o' it
        reads (the swap test; default o2 in every layer)."""
        o2l = [o2.float()] * self.layers if o2_layers is None else [t.float() for t in o2_layers]
        lock = lock.float()
        tail = [] if prompt is None else [prompt.float()]
        P = 0 if prompt is None else prompt.shape[1]
        valid = torch.ones(lock.shape[0], 1 + lock.shape[1] + P, dtype=torch.bool, device=lock.device)
        if self.layers == 1:
            valid[:, 0] = False
        if prompt_valid is not None:
            valid[:, 1 + lock.shape[1]:] = prompt_valid
        x = self.e_d.expand(len(lock), -1)
        attn, logits, xs = [], [], []
        for li, (q_, k_, v_, nx, ns) in enumerate(zip(self.b_q, self.b_k, self.b_v, self.n_x, self.n_s)):
            s = ns(torch.cat([o2l[li][:, None], lock] + tail, 1))
            q = q_(nx(o2l[li] if self.layers == 1 else x))
            z = self.logits(k_(s), q).masked_fill(~valid, float("-inf"))
            if li == 0 and self.layers == 2 and self.o_bias:
                z = torch.cat([z[:, :1] + self.o_bias, z[:, 1:]], 1)
            a = z.softmax(-1)
            x = x + (a[..., None] * v_(s)).sum(1)
            attn.append(a)
            logits.append(z)
            xs.append(x)
        return (x, attn, logits, xs) if return_states else (x, attn, logits)

    def decide(self, x2: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        """The decision's logits [B, 4]: (W_o norm(x_2)) . E(e_i) / sqrt(W), cand [B, 4, W] the exits' embeddings."""
        q = self.w_o(self.o_norm(x2))
        return (cand.float() @ q[..., None])[..., 0] / math.sqrt(q.shape[-1])


def key_scale_of(model) -> float:
    """The walker's embedding RMS over the node names (the scale K1-K4 start at)."""
    return float(rms(model.embed.weight[FIRST_NODE:FIRST_NODE + NODE_POOL].detach()).mean())


def new_heads(model, arm: str, layers: int = 2, attn: str = "dot", context: str = "lock") -> LockHeads:
    E = model.embed.weight
    return LockHeads(arm, model.config.width, E[ASK], E[ASK], E[TARGETS], key_scale_of(model), layers=layers,
                     attn=attn, context=context)


def lock_positions(edges: int) -> tuple:
    """(the position ids every entry takes: the edge list's last edge, the "lock:" position id: "T:"'s slot)."""
    return (3 * edges - 2, 3 * edges - 1, 3 * edges), 3 * edges + 1


def run_frozen(model, x: torch.Tensor, pos) -> torch.Tensor:
    """The frozen prelude and core once (iteration 1) over input embeddings x [N, L, W] with causal attention
    and position ids pos [L]: the core outputs [N, L, W]."""
    pos = torch.as_tensor(pos, device=x.device)
    cos, sin = model.rotary(int(pos.max()) + 1)
    cos, sin = cos[pos], sin[pos]
    for block in model.prelude:
        x = block(x, cos, sin, None)
    for block in model.core:
        x = block(x, cos, sin, None)
    return x


def entry_states(model, kv: torch.Tensor, exits: torch.Tensor, edges: int) -> torch.Tensor:
    """[N, 3, W]: the core outputs of the entries "K > e" (K's input embedding kv [N, W], e = exits [N]), each
    isolated (BOS and its own tokens) at the last edge's position ids."""
    E = model.embed.weight
    N = len(exits)
    x = torch.stack([E[BOS].expand(N, -1).float(), kv.float(), E[ARROW].expand(N, -1).float(), E[exits].float()], 1)
    return run_frozen(model, x, (0,) + lock_positions(edges)[0])[:, 1:]


def header_state(model, heads: LockHeads, edges: int) -> torch.Tensor:
    """[W]: the core output of "lock:" (BOS and itself, at "T:"'s position id)."""
    x = torch.stack([model.embed.weight[BOS].float(), heads.e_lock.float()])[None]
    return run_frozen(model, x, (0, lock_positions(edges)[1]))[0, 1]


def entry_table(model, heads: LockHeads, exits: torch.Tensor, edges: int, detach_keys: bool = False) -> torch.Tensor:
    """[B, 4 candidates, 4 keys, 3, W]: every entry a sample's lock can hold (each candidate's exit under each key
    symbol), so a lock under any mapping is a gather."""
    B = len(exits)
    kw = heads.keys.weight.detach() if detach_keys else heads.keys.weight
    keys = torch.arange(EXITS, device=exits.device).repeat(B * EXITS)
    ex = exits[:, :, None].expand(B, EXITS, EXITS).reshape(-1)
    return entry_states(model, kw[keys], ex, edges).view(B, EXITS, EXITS, 3, -1)


def lock_of(table: torch.Tensor, header: torch.Tensor, sigma: torch.Tensor, listing: torch.Tensor) -> torch.Tensor:
    """[B, LOCK, W]: "lock:" then slot s's entry, candidate listing[s] under its key sigma[listing[s]]."""
    B = len(table)
    b = torch.arange(B, device=table.device)[:, None]
    ent = table[b, listing, sigma.gather(1, listing)]                          # [B, 4, 3, W]
    return torch.cat([header.expand(B, 1, -1).to(ent.dtype), ent.flatten(1, 2)], 1)


def forward(model, heads: LockHeads, bt: dict, n: int, isolate, num_targets: int, amp: bool, edges: int,
            force_visit: bool = False, mask_keyed: bool = False, gate_off: bool = False, detach: str = None,
            sigma: torch.Tensor = None, listing: torch.Tensor = None, prompt_valid: torch.Tensor = None) -> dict:
    """Walk 1 (no gradient), the arm's o', the lock and the block: {scores [B, 4], choice [B] (a candidate),
    visited, labelled, outcome, node, stop, o, f, o2, a1, a2 [B, 1 + LOCK] (the first and the last layer's
    weights: the same layer with layers 1), z1, z2 (their logits), table, header, cand, x2 (the block's output),
    x1 (D's state after the first layer), lock, prompt (context full: the prompt's iteration-1 core outputs [B, p0 + 1,
    W], else None), prompt_valid (the prompt positions attended, [B, p0 + 1], None: all), fb_attn (main: the feedback
    head's weights [B, n + 1], else None)}. prompt_valid: with the full context, only these prompt positions are
    attended (lock_expand.py). Tests:
    force_visit, mask_keyed (the keyed entry left out of the record), gate_off (o' = o), detach ("record": the
    key's gradient through the record cut; "lock": through the lock's tokens), sigma and listing (the lock
    built under these instead of the sample's)."""
    tok = bt["tok"]
    p0 = tok.shape[1] - 1
    keep = {}
    with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
        dec, hs = walk(model, tok, p0, n, isolate, keep)
        o = outer_state(model, heads.e_o, keep, p0, len(tok))
    o = o.float()
    out3, node, stop = outcome_of(dec, listed_targets(tok, num_targets))
    visited = torch.ones_like(stop, dtype=torch.bool) if force_visit else visited_of(dec, bt, stop)
    k = heads.keys(bt["kstar"])
    if detach == "record":
        k = k.detach()
    f = fa = None
    if heads.arm == "oracle":
        o2 = o + rms(o) * _unit(k)
        labelled = torch.ones_like(visited)
    else:
        rec = attach_key(hs, bt["j"], visited, k)
        rmask = record_mask(stop, n)
        keyed = torch.zeros_like(rmask)
        keyed[torch.arange(len(tok), device=tok.device), bt["j"]] = True
        if force_visit:
            rmask = rmask | keyed
        if mask_keyed:
            rmask = rmask & ~(keyed & visited[:, None])
        f, fa = heads.feedback(o, heads.u(out3), rec, rmask, return_attn=True)
        o2 = o if gate_off else heads.merge(o, f)
        labelled = visited
    with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
        table = entry_table(model, heads, bt["exits"], edges, detach_keys=detach == "lock")
        header = header_state(model, heads, edges)
    table, header = table.float(), header.float()
    lock = lock_of(table, header, bt["sigma"] if sigma is None else sigma, bt["listing"] if listing is None else listing)
    prompt = keep["context"].float() if getattr(heads, "context", "lock") == "full" else None
    x2, attn, z, xs = heads.block(o2, lock, return_states=True, prompt=prompt, prompt_valid=prompt_valid)
    cand = model.embed.weight.detach().float()[bt["exits"]]
    scores = heads.decide(x2, cand)
    return {"scores": scores, "choice": scores.argmax(-1), "visited": visited, "labelled": labelled,
            "outcome": out3, "node": node, "stop": stop, "dec": dec, "o": o, "f": f, "o2": o2, "a1": attn[0],
            "a2": attn[-1], "z1": z[0], "z2": z[-1], "table": table, "header": header, "cand": cand, "x2": x2,
            "x1": xs[0], "lock": lock, "prompt": prompt, "prompt_valid": prompt_valid, "fb_attn": fa}


def decision_loss(r: dict, bt: dict) -> torch.Tensor:
    """Cross-entropy on the correct exit, over the labelled samples (0 with none)."""
    nll = F.cross_entropy(r["scores"].float(), bt["istar"], reduction="none")
    m = r["labelled"].float()
    return (nll * m).sum() / m.sum().clamp(min=1)


def sweep(heads: LockHeads, r: dict, bt: dict) -> torch.Tensor:
    """[B, 24]: per mapping, the key the choice implies (the chosen exit's key under that mapping), from the saved
    o' and the entry table: the lock rebuilt under each mapping with the sample's own listing order."""
    out = []
    for m in MAPPINGS:
        s = torch.tensor(m, device=r["o2"].device).expand(len(r["o2"]), -1)
        x2, _, _ = heads.block(r["o2"], lock_of(r["table"], r["header"], s, bt["listing"]))
        out.append(s.gather(1, heads.decide(x2, r["cand"]).argmax(-1)[:, None])[:, 0])
    return torch.stack(out, 1)


def _entropy(a: torch.Tensor) -> torch.Tensor:
    return -torch.special.xlogy(a, a).sum(-1)


def _scale(z: torch.Tensor) -> torch.Tensor:
    """The std of the logits over the attended positions (z -inf elsewhere)."""
    ok = torch.isfinite(z)
    zz = torch.where(ok, z, torch.zeros_like(z))
    n = ok.sum(-1, keepdim=True).clamp(min=1)
    mean = zz.sum(-1, keepdim=True) / n
    return (torch.where(ok, (zz - mean).square(), torch.zeros_like(zz)).sum(-1, keepdim=True) / n).sqrt()[..., 0]


def attention_stats(a1: torch.Tensor, a2: torch.Tensor, sstar: torch.Tensor, z1: torch.Tensor = None,
                    z2: torch.Tensor = None) -> dict:
    """Per sample: the first layer's mass on O, on "lock:", on the lock (its 13 tokens) and on the prompt; the last
    layer's on the correct entry's K, > and e tokens, on the other entries (in all, and by token), on O, on "lock:"
    and on the prompt (positions: O, "lock:", then slot s's tokens at 2 + 3 s + t, then (stage E4) the prompt); each
    layer's entropy and, given the logits, its logit scale."""
    B = len(a2)
    i = torch.arange(B, device=a2.device)
    first = 2 + 3 * sstar
    k, ar, e = a2[i, first], a2[i, first + 1], a2[i, first + 2]
    ents = a2[:, 2:1 + LOCK]
    by_tok = ents.reshape(B, EXITS, 3).sum(1)                                     # [B, 3]: K, >, e over all entries
    r = {"l1_o": a1[:, 0], "l1_header": a1[:, 1], "l1_lock": a1[:, 1:1 + LOCK].sum(-1),
         "l1_prompt": a1[:, 1 + LOCK:].sum(-1), "l2_prompt": a2[:, 1 + LOCK:].sum(-1), "l2_k": k, "l2_arrow": ar,
         "l2_e": e, "l2_other": ents.sum(-1) - k - ar - e, "l2_o": a2[:, 0], "l2_header": a2[:, 1],
         "l2_other_k": by_tok[:, 0] - k, "l2_other_arrow": by_tok[:, 1] - ar, "l2_other_e": by_tok[:, 2] - e,
         "ent_1": _entropy(a1), "ent_2": _entropy(a2)}
    if z1 is not None:
        r["scale_1"], r["scale_2"] = _scale(z1), _scale(z2)
    return r


ATTN = ("l1_o", "l1_header", "l2_k", "l2_arrow", "l2_e", "l2_other", "l2_o", "l2_header", "l2_other_k",
        "l2_other_arrow", "l2_other_e", "ent_1", "ent_2", "scale_1", "scale_2")


@torch.no_grad()
def wf_scale(model, heads: LockHeads, bt: dict, n: int, isolate, num_targets: int, amp: bool, edges: int) -> dict:
    """W_f multiplied by mean rms(o) / mean rms(g * W_f f) over the batch bt (g doesn't depend on W_f, so the update
    then starts at about o's RMS): {factor, rms_o, rms_update_before, rms_update_after}."""
    def update():
        r = forward(model, heads, bt, n, isolate, num_targets, amp, edges)
        o, f = r["o"], r["f"]
        g = torch.sigmoid(heads.gate(torch.cat([_unit(o), f], -1)))
        return float(rms(o).mean()), float(rms(g * heads.w_f(f)).mean())
    ro, before = update()
    factor = ro / before
    heads.w_f.weight.mul_(factor)
    return {"factor": factor, "rms_o": ro, "rms_update_before": before, "rms_update_after": update()[1]}


def linear_probe(x: torch.Tensor, y: torch.Tensor, steps: int = 100, l2: float = 1e-3, confusion: bool = False):
    """The accuracy of a 4-way logistic regression for y from x [N, D] (standardized on the fit half, L2 l2, LBFGS
    from zero), fit on the even-indexed samples and scored on the odd ones; None with fewer than 2 in either.
    confusion: instead, the scored half's counts [4 true, 4 predicted] (a list of lists)."""
    fit = torch.arange(len(x), device=x.device) % 2 == 0
    if int(fit.sum()) < 2 or int((~fit).sum()) < 2:
        return None
    with torch.enable_grad():
        x = x.double()
        mu, sd = x[fit].mean(0), x[fit].std(0).clamp_min(1e-6)
        x = (x - mu) / sd
        W = torch.zeros(x.shape[1], EXITS, dtype=torch.float64, device=x.device, requires_grad=True)
        b = torch.zeros(EXITS, dtype=torch.float64, device=x.device, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(x[fit] @ W + b, y[fit]) + l2 * W.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
    with torch.no_grad():
        pred = (x[~fit] @ W + b).argmax(-1)
        if confusion:
            return torch.bincount(y[~fit] * EXITS + pred, minlength=EXITS * EXITS).view(EXITS, EXITS).tolist()
        return float((pred == y[~fit]).double().mean())


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate_set(model, heads: LockHeads, batch: dict, n: int, isolate, num_targets: int, amp: bool, edges: int,
                 bs: int, full: bool, states: bool = False) -> dict:
    """Per sample: w, j, visited, labelled, correct (the drawn mapping), the loss, the attention; with full, the
    sweep (hits: how many of the 24 imply k*; top: the modal key's count; modal_ok: k* the strict mode), end to
    end and the ceiling; with states, o' and (main) f, for the probes."""
    was = heads.training
    heads.eval()
    dev = heads.e_d.device
    rows = []
    for i in range(0, len(batch["tok"]), bs):
        bt = {k: v[i:i + bs].to(dev) for k, v in batch.items()}
        r = forward(model, heads, bt, n, isolate, num_targets, amp, edges)
        row = {"w": bt["w"], "j": bt["j"], "kstar": bt["kstar"], "visited": r["visited"], "labelled": r["labelled"],
               "correct": r["choice"] == bt["istar"], "outcome": r["outcome"],
               "loss": F.cross_entropy(r["scores"].float(), bt["istar"], reduction="none"),
               **attention_stats(r["a1"], r["a2"], bt["sstar"], r["z1"], r["z2"])}
        if states:
            row["o2"] = r["o2"].float()
            if r["f"] is not None:
                row["f"] = r["f"].float()
        if full:
            imp = sweep(heads, r, bt)
            counts = torch.stack([(imp == k).sum(1) for k in range(EXITS)], 1)          # [B, 4]
            hits = counts.gather(1, bt["kstar"][:, None])[:, 0]
            others = counts.masked_fill(F.one_hot(bt["kstar"], EXITS).bool(), -1).max(1).values
            row.update(hits=hits, top=counts.max(1).values, modal_ok=hits > others,
                       end_to_end=walk2_ok(model, bt, r["choice"], n, isolate, num_targets, amp),
                       ceiling=walk2_ok(model, bt, bt["istar"], n, isolate, num_targets, amp))
        rows.append({k: v.cpu() for k, v in row.items()})
    heads.train(was)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def summarize(s: dict) -> dict:
    """The scores of a set of samples (evaluate_set's arrays, any selection); the accuracies, the sweep and the
    attention over the labelled samples (main: visited; oracle: all)."""
    vis, lab, ok = s["visited"], s["labelled"], s["correct"]
    r = {"n": len(vis), "visit_rate": _rate(vis), "conditional": _rate(ok[lab]), "overall": _rate(ok),
         "failure_rate": _rate(s["outcome"] == O_FAILURE), "loss": _rate(s["loss"]),
         "loss_visited": _rate(s["loss"][vis]), "loss_unvisited": _rate(s["loss"][~vis]), "n_unvisited": int((~vis).sum()),
         **{k: _rate(s[k][lab]) for k in ATTN}}
    r["by_key"] = {}
    for key in range(EXITS):
        sel = lab & (s["kstar"] == key)
        r["by_key"][str(key)] = {"n": int(sel.sum()), "conditional": _rate(ok[sel])}
        if "hits" in s:
            r["by_key"][str(key)]["sweep"] = _rate(s["hits"][sel].float() / NM)
    if "hits" in s:
        top = s["top"][lab]
        r.update(sweep=_rate(s["hits"][lab].float() / NM),
                 consistency_median=float(top.float().median()) if len(top) else None,
                 consistency={name: _rate((top >= lo) & (top <= hi)) for name, lo, hi in BINS},
                 modal_ok=_rate(s["modal_ok"][lab]), end_to_end=_rate(s["end_to_end"]), ceiling=_rate(s["ceiling"]))
    return r


def score(model, heads: LockHeads, seed: int, samples: int, edges: int, num_targets: int, n: int, isolate, amp: bool,
          bs: int, full: bool, probes: bool = False) -> dict:
    """{"by_w": {w: summarize}, "by_wj": {"w,j": the cell's accuracies}, "pooled": summarize over the w; with probes,
    "probes": the linear probes for K on o' and f over the pooled labelled samples}."""
    per = {w: evaluate_set(model, heads, lock_set(seed, w, samples, edges, num_targets, listing=True), n, isolate,
                           num_targets, amp, edges, bs, full, probes) for w in DEPTHS}
    pooled = {k: torch.cat([p[k] for p in per.values()]) for k in next(iter(per.values()))}
    extra = {}
    if probes:
        lab = pooled["labelled"]
        extra["probes"] = {k: linear_probe(pooled[k][lab], pooled["kstar"][lab]) if k in pooled else None
                           for k in ("o2", "f")}
        for p in list(per.values()) + [pooled]:
            p.pop("o2", None)
            p.pop("f", None)
    by_wj = {}
    for w, p in per.items():
        for j in range(1, w + 1):
            sel = p["labelled"] & (p["j"] == j)
            c = {"n": int(sel.sum()), "conditional": _rate(p["correct"][sel])}
            if full:
                c["sweep"] = _rate(p["hits"][sel].float() / NM)
            by_wj[f"{w},{j}"] = c
    return {"seed": seed, "samples": samples, "by_w": {str(w): summarize(p) for w, p in per.items()},
            "by_wj": by_wj, "pooled": summarize(pooled), **extra}


def collapse_measures(rows: list, layers: int, probe_by: int = COLLAPSE_BY) -> dict:
    """From a run's metrics rows, through step COLLAPSE_BY: the lowest attention entropy (the last layer) at the
    checks, the lowest gradient norm reaching the last layer's W_q at the logged steps, whether that gradient stays
    above MIN_GRAD_Q, no collapse (both above their lines); the first check with the probe for K on o' above
    PROBE_LINE, and whether it is by step probe_by."""
    checks = [r for r in rows if "check" in r]
    ent = [r["check"]["pooled"].get("ent_2") for r in checks if r["step"] <= COLLAPSE_BY]
    gq = [r.get(f"grad/q{layers}") for r in rows if "train/loss" in r and r["step"] <= COLLAPSE_BY]
    ent = [x for x in ent if x is not None]
    gq = [x for x in gq if x is not None]
    first = next((r["step"] for r in checks if ((r["check"].get("probes") or {}).get("o2") or 0) > PROBE_LINE), None)
    return {"min_entropy": min(ent) if ent else None, "min_grad_q": min(gq) if gq else None,
            "grad_ok": bool(gq and min(gq) > MIN_GRAD_Q),
            "no_collapse": bool(ent and gq and min(ent) > MIN_ENTROPY and min(gq) > MIN_GRAD_Q),
            "first_probe_above": first, "probe_by_step": probe_by, "probe_by": first is not None and first <= probe_by}


def run_case(arm: str, s: dict) -> dict:
    """The criterion (the sweep's accuracy >= 0.90 for main, >= 0.98 for the oracle) and, for the record, the
    consistency prediction (median 24 of 24, >= FULL_SHARE of the states at 24 of 24; reported, not gated)."""
    p = s["pooled"]
    line = ORACLE_LINE if arm == "oracle" else LINE
    v = p.get("sweep")
    pred = (p.get("consistency_median") == NM and p.get("consistency", {}).get("24") is not None
            and p["consistency"]["24"] >= FULL_SHARE - EPS)
    return {"case": "pass" if v is not None and v >= line - EPS else "fail",
            "criterion": f"accuracy over the sweep >= {line}", "consistency_prediction": pred}


# ---------------------------------------------------------------- training

def train(cfg: LockUseConfig, stop_after: int = None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after: save and return at this step
    (an interruption, in tests)."""
    cfg.validate()
    bench = cfg.bench_steps > 0
    result_path = os.path.join(cfg.run_dir, "result.json")
    if not bench and os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    torch.manual_seed(cfg.seed)
    heads = new_heads(model, cfg.arm, cfg.layers, cfg.attn).to(device)
    opt = torch.optim.AdamW(param_groups(heads, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    num_params = sum(p.numel() for p in heads.parameters())
    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    if not bench:
        os.makedirs(cfg.run_dir, exist_ok=True)
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            heads.load_state_dict(ck["heads"])
            opt.load_state_dict(ck["optimizer"])
            step = ck["step"]
            print(f"resumed {cfg.run_dir} at step {step}", flush=True)
        else:
            wf = None
            if cfg.wf_init == "o_rms":
                b0 = {k: v.to(device) for k, v in lock_batch("train", cfg.seed, 0, cfg.batch_size, edges, nt,
                                                            listing=True).items()}
                wf = wf_scale(model, heads, b0, n, isolate, nt, amp, edges)
                print(f"W_f at o's scale (the step-0 batch): factor {wf['factor']:.3f}, rms(o) {wf['rms_o']:.4f}, the "
                      f"update's rms {wf['rms_update_before']:.4f} before, {wf['rms_update_after']:.4f} after", flush=True)
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"lock_use": dataclasses.asdict(cfg), "walker_step": wstep, "n_max": n,
                           "num_params": num_params, "wf_scale": wf}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: using the fact, arm {cfg.arm}, attention {cfg.attn}, {num_params:,} trainable parameters; walker "
          f"{cfg.walker} (step {wstep}, frozen), n_max {n}", flush=True)

    def save():
        if bench:
            return
        ck = {"heads": heads.state_dict(), "optimizer": opt.state_dict(), "step": step,
              "config": dataclasses.asdict(cfg), "walker_step": wstep}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        if not bench:
            with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    loader = DataLoader(LockStream(cfg.seed, cfg.batch_size, step, edges, nt, listing=True), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses, accs, times, grads = [], [], [], []
    heads.train()
    total = cfg.bench_steps if bench else cfg.steps
    while step < total:
        t0 = time.time()
        bt = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        r = forward(model, heads, bt, n, isolate, nt, amp, edges)
        loss = decision_loss(r, bt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads.append([float(m[layer].weight.grad.norm()) if m[layer].weight.grad is not None else 0.0
                      for layer in range(cfg.layers) for m in (heads.b_q, heads.b_k)])
        torch.nn.utils.clip_grad_norm_(heads.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        losses.append(loss.item())
        accs.append(_rate((r["choice"] == bt["istar"])[r["labelled"]]) or 0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            g = {f"grad/{nm}{layer + 1}": statistics.mean(x[2 * layer + c] for x in grads)
                 for layer in range(cfg.layers) for c, nm in enumerate(("q", "k"))}
            log({"step": step, "train/loss": statistics.mean(losses), "train/acc": statistics.mean(accs),
                 "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times), **g})
            losses, accs, times, grads = [], [], [], []
        if step % cfg.check_interval == 0:
            c = score(model, heads, EVAL_SEED, cfg.check_samples, edges, nt, n, isolate, amp, cfg.eval_bs, False, True)
            p = c["pooled"]
            log({"step": step, "check": c})
            print(f"step {step}: check conditional {_f(p['conditional'])} overall {_f(p['overall'])} (visit rate "
                  f"{_f(p['visit_rate'])}, loss {_f(p['loss'])}: visited {_f(p['loss_visited'])}, unvisited "
                  f"{_f(p['loss_unvisited'])} over {p['n_unvisited']}; layer 1 on O {_f(p['l1_o'])}; the last layer on "
                  f"the correct entry K {_f(p['l2_k'])} > {_f(p['l2_arrow'])} e {_f(p['l2_e'])}, entropy "
                  f"{_f(p['ent_2'])}, logit scale {_f(p['scale_2'])}; the probes for K on o' "
                  f"{_f(c['probes']['o2'])}, on f {_f(c['probes']['f'])}) ["
                  + " ".join(f"w{w} {_f(d['conditional'], 2)}" for w, d in c["by_w"].items()) + "]", flush=True)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {step} steps, arm {cfg.arm}, median step {ms:.1f} ms over the last {len(half)}; batch "
              f"{cfg.batch_size}", flush=True)
        return {"step_ms": ms}
    save()
    s = score(model, heads, cfg.score_seed, cfg.score_samples, edges, nt, n, isolate, amp, cfg.eval_bs, True)
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    with open(os.path.join(cfg.run_dir, "config.json")) as f:
        wf = json.load(f).get("wf_scale")
    checks = [r for r in rows if "check" in r]
    first = next((c["step"] for c in checks if (c["check"]["pooled"]["conditional"] or 0) >= ORACLE_LINE - EPS), None)
    res = {"run": cfg.run_name, "kind": "lock_use", "arm": cfg.arm, "layers": cfg.layers, "seed": cfg.seed,
           "walker": cfg.walker, "walker_step": wstep, "status": "completed", "end_step": step,
           "num_params": num_params, "n_max": n, "first_check_at_line": first, "wf_init": cfg.wf_init,
           "attn": cfg.attn, "wf_scale": wf,
           "collapse": collapse_measures(rows, cfg.layers, QK_PROBE_BY if cfg.attn == "qknorm" else COLLAPSE_BY),
           "last_check_probes": checks[-1]["check"].get("probes") if checks else None,
           "last_check": checks[-1]["check"]["pooled"] if checks else None, "score": s, **run_case(cfg.arm, s)}
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the report

def _e(x) -> str:
    return "–" if x is None else f"{x:.1e}"


def print_run(r: dict) -> None:
    s = r["score"]
    p = s["pooled"]
    layers = r.get("layers", 2)
    over = "visited" if r["arm"] == "main" else "all"
    qk = f", QK-norm (TAU {TAU:g})" if r.get("attn") == "qknorm" else ""
    print(f"## {r['run']} (using the fact, arm {r['arm']}, {layers} layer{'s' if layers > 1 else ''}{qk}, seed {r['seed']}; "
          f"walker {r['walker']} at step {r['walker_step']}; step {r['end_step']}; {r['num_params']:,} trainable "
          f"parameters; split eval seed {s['seed']}, {s['samples']} per w; accuracies over the {over} samples)\n")
    print("| w | n | visit rate | over the sweep | the drawn mapping | overall | consistency, median | at 24/24 | "
          "modal key correct | end to end | ceiling | loss, visited | loss, unvisited (n) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for w, d in list(s["by_w"].items()) + [("all", p)]:
        print(f"| {w} | {d['n']} | {_f(d['visit_rate'])} | {_f(d.get('sweep'))} | {_f(d['conditional'])} | "
              f"{_f(d['overall'])} | {_f(d.get('consistency_median'), 0)} | {_f(d.get('consistency', {}).get('24'))} | "
              f"{_f(d.get('modal_ok'))} | {_f(d.get('end_to_end'))} | {_f(d.get('ceiling'))} | {_f(d['loss_visited'])} | "
              f"{_f(d['loss_unvisited'])} ({d['n_unvisited']}) |")
    print("\nthe accuracy over the sweep by w (rows) and the marked hop j (columns):\n")
    print("| w | j = 1 | 2 | 3 | 4 |")
    print("|---|---|---|---|---|")
    for w in DEPTHS:
        print(f"| {w} | " + " | ".join(_f(s["by_wj"].get(f"{w},{j}", {}).get("sweep")) for j in range(1, 5)) + " |")
    if "by_key" in p:
        print("\nby key k* (K1 ... K4):\n")
        print("| | " + " | ".join(f"K{int(k) + 1}" for k in p["by_key"]) + " |")
        print("|---|" + "---|" * len(p["by_key"]))
        for name, key in (("n", "n"), ("the drawn mapping", "conditional"), ("over the sweep", "sweep")):
            print(f"| {name} | " + " | ".join(str(v[key]) if key == "n" else _f(v.get(key)) for v in p["by_key"].values())
                  + " |")
    print()
    if "consistency" in p:
        print("- consistency (the share of the 24 mappings implying the modal key), the states by count of 24: "
              + ", ".join(f"{name} {_f(p['consistency'][name])}" for name, _, _ in BINS))
    last = "layer 2" if layers == 2 else "the layer (query from o', over the lock)"
    if layers == 2:
        print(f"- layer 1: on O {_f(p['l1_o'])}, on \"lock:\" {_f(p['l1_header'])}, on the entries "
              f"{_f(None if p['l1_o'] is None else 1 - p['l1_o'] - p['l1_header'])}; entropy {_f(p.get('ent_1'))} "
              f"(uniform {_f(math.log(1 + LOCK))}), logit scale {_f(p.get('scale_1'))}")
    print(f"- {last}, on the correct entry: K {_f(p['l2_k'])}, > {_f(p['l2_arrow'])}, e {_f(p['l2_e'])}; the other "
          f"entries {_f(p['l2_other'])} (K {_f(p.get('l2_other_k'))}, > {_f(p.get('l2_other_arrow'))}, e "
          f"{_f(p.get('l2_other_e'))}), O {_f(p['l2_o'])}, \"lock:\" {_f(p['l2_header'])}; entropy "
          f"{_f(p.get('ent_2'))} (uniform {_f(math.log(LOCK + (layers == 2)))}), logit scale {_f(p.get('scale_2'))}")
    if "first_check_at_line" in r:
        print(f"- the first check at or above {ORACLE_LINE}: {r['first_check_at_line'] or 'none'}")
    if r.get("wf_scale"):
        w = r["wf_scale"]
        print(f"- W_f at o's scale (the step-0 batch): factor {w['factor']:.3f}; rms(o) {w['rms_o']:.4f}, the update's "
              f"rms {w['rms_update_before']:.4f} before and {w['rms_update_after']:.4f} after")
    if r.get("collapse"):
        c = r["collapse"]
        print(f"- through step {COLLAPSE_BY}: the lowest entropy {_f(c['min_entropy'])} (line {MIN_ENTROPY}), the lowest "
              f"gradient norm on W_q {_e(c['min_grad_q'])} (line {MIN_GRAD_Q}): "
              f"{'no collapse' if c['no_collapse'] else 'collapse'}; the probe for K on o' first above {PROBE_LINE} at "
              f"{c['first_probe_above'] or 'none'}" + (f" (by step {c['probe_by_step']}: {'yes' if c['probe_by'] else 'no'})"
                                                        if "probe_by_step" in c else ""))
    lc = r.get("last_check_probes")
    if lc:
        print(f"- the probes at the last check: K on o' {_f(lc.get('o2'))}, on f {_f(lc.get('f'))}")
    if r["arm"] == "main":
        print(f"- the consistency prediction (median 24/24, >= {FULL_SHARE} at 24/24; reported, not gated): "
              f"{'met' if r['consistency_prediction'] else 'not met'}")
    print(f"- the run ({r['criterion']}): **{r['case']}**\n")


def print_checks(run_dir: str) -> None:
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    train = {row["step"]: row for row in rows if "train/loss" in row}
    last = 2 if any("grad/q2" in row for row in train.values()) else 1
    print(f"### {os.path.basename(run_dir.rstrip('/'))}: each check (split eval seed {EVAL_SEED}, the drawn mapping; "
          "the last layer's entropy, logit scale and gradient norms on W_q, W_k; the probes for K)\n")
    print("| step | visit rate | conditional | overall | loss | loss, visited | loss, unvisited (n) | layer 1 on O | "
          "last on K | on > | on e | entropy | logit scale | grad W_q | grad W_k | probe o' | probe f |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        if "check" not in row:
            continue
        p = row["check"]["pooled"]
        g = train.get(row["step"], {})
        print(f"| {row['step']} | {_f(p['visit_rate'])} | {_f(p['conditional'])} | {_f(p['overall'])} | {_f(p['loss'])} | "
              f"{_f(p['loss_visited'])} | {_f(p['loss_unvisited'])} ({p['n_unvisited']}) | {_f(p['l1_o'])} | "
              f"{_f(p['l2_k'])} | {_f(p['l2_arrow'])} | {_f(p['l2_e'])} | {_f(p.get('ent_2'))} | {_f(p.get('scale_2'))} | "
              f"{_e(g.get(f'grad/q{last}'))} | {_e(g.get(f'grad/k{last}'))} | "
              f"{_f((row['check'].get('probes') or {}).get('o2'))} | {_f((row['check'].get('probes') or {}).get('f'))} |")
    print()


def compare(runs: list) -> dict:
    """The oracle's precondition (3 of 3 at >= 0.98) and test 4 (main passes in >= SEEDS_NEEDED of 3), read only
    if the precondition holds; how many oracle runs reached 0.98 at a check by step 2,000 (fallback (i)'s
    prediction). Runs of one attempt only (one number of layers; among main runs, one W_f initialization and one
    attention)."""
    if len({r.get("layers", 2) for r in runs}) > 1:
        raise ValueError("the runs mix attempts (1 and 2 layers): report each attempt separately")
    if len({(r.get("wf_init", "default"), r.get("attn", "dot")) for r in runs if r["arm"] == "main"}) > 1:
        raise ValueError("the main runs mix attempts (W_f initializations or attention): report each attempt "
                         "separately")
    arms = {a: {r["seed"]: r for r in runs if r["arm"] == a} for a in ARMS}
    orc = arms["oracle"]
    o_passed = sum(r["case"] == "pass" for r in orc.values())
    if o_passed < len(orc):
        oracle = "fails"
    elif len(orc) >= 3:
        oracle = "holds"
    else:
        oracle = "incomplete"
    passed, verdict = _verdict({s: r["case"] for s, r in arms["main"].items()})
    reading = {"holds": verdict, "fails": "not read", "incomplete": "pending"}[oracle]
    by2000 = sum(r.get("first_check_at_line") is not None and r["first_check_at_line"] <= 2000 for r in orc.values())
    passing = [r for r in arms["main"].values() if r["case"] == "pass"]
    return {"main_passing_no_collapse": sum(bool((r.get("collapse") or {}).get("no_collapse")) for r in passing),
            "main_passing_probe_by": sum(bool((r.get("collapse") or {}).get("probe_by")) for r in passing),
            "main_wf": sorted({r.get("wf_init", "default") for r in arms["main"].values()}),
            "main_attn": sorted({r.get("attn", "dot") for r in arms["main"].values()}),
            "main_grad_ok": sum(bool((r.get("collapse") or {}).get("grad_ok")) for r in arms["main"].values()),
            "main_probe_by": sum(bool((r.get("collapse") or {}).get("probe_by")) for r in arms["main"].values()),
            "oracle_passed": o_passed, "oracle_runs": len(orc), "oracle": oracle, "main_passed": passed,
            "main_runs": len(arms["main"]), "verdict": verdict, "test4": reading, "oracle_by_2000": by2000,
            "consistency_met": sum(bool(r.get("consistency_prediction")) for r in arms["main"].values())}


def report(run_dirs: list) -> dict:
    runs = []
    for d in run_dirs:
        path = os.path.join(d, "result.json")
        if not os.path.exists(path):
            print(f"{d}: no result.json\n")
            continue
        with open(path) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: (ARMS.index(r["arm"]), r["seed"]))
    for r in runs:
        print_run(r)
    c = compare(runs)
    if c["oracle_runs"]:
        print(f"**The oracle (the precondition, >= {ORACLE_LINE} in 3 of 3): {c['oracle']}** ({c['oracle_passed']} of "
              f"{c['oracle_runs']} seeds; at or above {ORACLE_LINE} by step 2,000 in {c['oracle_by_2000']})")
    if c["main_runs"]:
        print(f"**Main:** passes in {c['main_passed']} of {c['main_runs']} seeds ({c['verdict']}); the consistency "
              f"prediction met in {c['consistency_met']} of {c['main_runs']}")
        print(f"**Test 4: {c['test4']}**" + (" (the oracle below its line: main says nothing about use)"
                                             if c["test4"] == "not read" else ""))
        if c["main_attn"] == ["qknorm"]:
            print(f"**Over main's seeds ({c['main_runs']}):** the gradient norm on W_q above {MIN_GRAD_Q} through step "
                  f"{COLLAPSE_BY} in {c['main_grad_ok']}, the probe for K on o' above {PROBE_LINE} by step {QK_PROBE_BY} "
                  f"in {c['main_probe_by']}")
        elif c["main_wf"] != ["default"]:
            print(f"**In main's passing seeds ({c['main_passed']}):** no collapse through step {COLLAPSE_BY} in "
                  f"{c['main_passing_no_collapse']}, the probe for K on o' above {PROBE_LINE} by then in "
                  f"{c['main_passing_probe_by']}")
    return c


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--checks", nargs="+", default=None)
    for f in dataclasses.fields(LockUseConfig):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report or a.checks:
        if a.report:
            report(a.report)
        for d in a.checks or []:
            print_checks(d)
        return
    train(LockUseConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(LockUseConfig)}))


if __name__ == "__main__":
    sys.exit(main())
