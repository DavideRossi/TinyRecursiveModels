"""Stage C, retention: test 2 of docs/Bounded_Latent_Reasoning_plan.md (the reference: the graph, the
pieces, the scoring and the criteria). The stage A walker stays frozen; only the pieces below train.

    python -m looped_lm.extrap.retention --precondition --walker checkpoints/extrap/blrA_s0 --run_name blrCpre_s0
    python -m looped_lm.extrap.retention --variant c1 --arm main --walker checkpoints/extrap/blrA_s0 --seed 0 \
        --run_name blrC1_main_s0 [--steps 10000]
    python -m looped_lm.extrap.retention ... --bench_steps 200   (the step time; nothing written)
    python -m looped_lm.extrap.retention --report RUN_DIR [RUN_DIR ...] [--checks RUN_DIR]

The graphs: retention_data.py (the lock, the marked hop, the key). One sample:
- Walk 1: the frozen walker on "Q: x try b1 ?" at slot p0 (exclusion.walk: the hard handoff on its own
  argmax, ⊥ included, n_max = 10); the outcome by rule (exclusion.outcome_of).
- The outer position O (slot p0 + 1): as in stage B (exclusion.outer_state), o its core output.
- The step record: h_1 ... h_stop (all n_max without a stop) and u(outcome). The key is added to entry
  j + 1 (the iteration that decodes b_{j+1}) only if the walk crossed the marked edge (visited: iteration
  j decoded b_j and iteration j + 1 decoded b_{j+1}): h + rms(h) unit(k), k = E(e*) (C1: the walker's
  frozen embedding of the correct exit) or K_{k*} (C2: one of four trainable key embeddings). A crossing
  after the walk's stop isn't part of the walk: not visited.
- The merge (main): f = the feedback head (stage B's: one attention, query from [rms(o); u(outcome)],
  over the record); g = sigmoid(W_g [rms(o); f] + b_g); o' = o + g * W_f f. The record is then discarded.
- The decision: a 4-way choice among the locked fork's exits, supplied by the harness in a random order:
  score_i = (W_q norm(o')) . (W_k v_i) / sqrt(W), v_i = E(e_i) (C1) or K_{sigma_i} (C2: entry i of the
  mapping, key symbol sigma_i, its value exit i). Cross-entropy on the correct candidate over the visited
  samples. Chance is exactly 0.25.
- Walk 2 (scored, not trained): "Q: a1 try e ?" for the chosen exit e, computed as query 0's slots rerun
  with a1 and e in place of x and b1 (as stage B's walk after a switch).
Arms: main (above); oracle (no record, no merge: o' = o + rms(o) unit(k); o from e_O fixed at the "?"
row; the readout and, C2, the keys train); pooling (the feedback head replaced by W_v of the mean of
the record's normed entries; only for a variant whose main arm passes).

Training: a fixed number of steps (10,000), no early stop; checks every check_interval steps on split
eval seed EVAL_SEED (check_samples per w), logged only. The final weights are scored on split eval
seed score_seed (78901), score_samples per w = 1 ... 4: the visit rate, the conditional accuracy (the
correct exit chosen, over the visited samples), the overall accuracy, end to end (walk 2 from the
chosen exit halts on the correct exit's target) and its ceiling (walk 2 from the correct exit), per w,
per j and per the distance from the keyed entry to the stop; the loss also split by visited and unvisited
samples (at the checks too). A main or pooling run passes if its
conditional accuracy is >= 0.90; an oracle run if its accuracy is >= 0.98. --report: per run, then
per variant: test 2 holds if main passes in >= 2 of 3 seeds.

--precondition (no training): the frozen walker on stage C graphs with w = d = h (split eval seed
pre_seed, 67890, pre_samples graphs per h): walk 1 (the failure side) and walk 2 from each of the four
exits (the success side, "Q: a1 try e ?" from a parent with four children), scored to stage A's gate
(walker.walker_set and walker.run_gate: every hop cell and halting on each side >= 0.98).
"""
import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time
from itertools import permutations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import ASK
from ..model.layers import RMSNorm
from .cot import listed_targets
from .data import EVAL_SEED, isolation
from .exclusion import O_FAILURE, _f, _unit, load_walker, outcome_of, outer_state, record_mask, walk
from .frozen import rms
from .retention_data import DEPTHS, EXITS, LockStream, lock_set
from . import walker as walker_gate

VARIANTS = ("c1", "c2")
ARMS = ("main", "oracle", "pooling")
SCORE_SEED = 78901
PRE_SEED = 67890
LINE, ORACLE_LINE, SEEDS_NEEDED = 0.90, 0.98, 2
EPS = 1e-9
MAPPINGS = [list(p) for p in permutations(range(EXITS))]


@dataclasses.dataclass
class RetentionConfig:
    walker: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    variant: str = "c1"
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
    precondition: bool = False
    pre_samples: int = 2000
    pre_seed: int = PRE_SEED

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    def validate(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {self.variant!r}")
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if not self.walker:
            raise ValueError("--walker is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if EVAL_SEED in (self.score_seed, self.pre_seed) or self.score_seed == self.pre_seed:
            raise ValueError(f"score_seed, pre_seed and the checks' seed {EVAL_SEED} must differ")
        if self.steps < 1 or self.check_interval < 1 or self.steps % self.check_interval:
            raise ValueError(f"steps ({self.steps}) must be a positive multiple of check_interval "
                             f"({self.check_interval})")


# ---------------------------------------------------------------- the trainable pieces

class Heads(nn.Module):
    """The trainable pieces of one (variant, arm), width W (module docstring)."""

    def __init__(self, variant: str, arm: str, width: int, e_init: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        if variant not in VARIANTS or arm not in ARMS:
            raise ValueError(f"variant must be one of {VARIANTS} and arm one of {ARMS}, got {variant!r}, {arm!r}")
        self.variant, self.arm, W = variant, arm, width
        if arm == "oracle":
            self.register_buffer("e_o", e_init.detach().clone().float())
        else:
            self.e_o = nn.Parameter(e_init.detach().clone().float())
            self.u = nn.Embedding(3, W)                   # success, failure, unresolved
            self.gate = nn.Linear(2 * W, W)               # W_g, b_g
            self.w_f = nn.Linear(W, W, bias=False)
            self.fb_norm = RMSNorm(W, eps)
            self.fb_v = nn.Linear(W, W, bias=False)
            if arm == "main":
                self.fb_q = nn.Linear(2 * W, W, bias=False)
                self.fb_k = nn.Linear(W, W, bias=False)
        if variant == "c2":
            self.keys = nn.Embedding(EXITS, W)            # K1 ... K4: the record's key and the mapping's
        self.r_norm = RMSNorm(W, eps)
        self.r_q = nn.Linear(W, W, bias=False)
        self.r_k = nn.Linear(W, W, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def feedback(self, o: torch.Tensor, u: torch.Tensor, hs: torch.Tensor, rmask: torch.Tensor,
                 return_attn: bool = False):
        """f [B, W] over the record [h_1 ... h_n, u] (rmask: the valid hop entries): main, one attention with
        its query from [rms(o); u]; pooling, W_v of the mean of the normed valid entries. return_attn: (f, the
        weights [B, n + 1], the outcome entry last)."""
        rec = torch.cat([self.fb_norm(hs.float()), u[:, None]], 1)                    # [B, n + 1, W]
        valid = torch.cat([rmask, torch.ones_like(rmask[:, :1])], 1)
        if self.arm == "pooling":
            a = valid.float() / valid.float().sum(1, keepdim=True)
        else:
            q = self.fb_q(torch.cat([_unit(o), u], -1))
            s = (self.fb_k(rec) @ q[..., None])[..., 0] / math.sqrt(q.shape[-1])
            a = s.masked_fill(~valid, float("-inf")).softmax(-1)
        f = (a[..., None] * self.fb_v(rec)).sum(1)
        return (f, a) if return_attn else f

    def merge(self, o: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """o' = o + g * W_f f, g = sigmoid(W_g [rms(o); f] + b_g)."""
        o = o.float()
        g = torch.sigmoid(self.gate(torch.cat([_unit(o), f], -1)))
        return o + g * self.w_f(f)

    def readout(self, o2: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        """The decision's scores [B, 4]: (W_q norm(o')) . (W_k v_i) / sqrt(W) over the candidates cand [B, 4, W]."""
        q = self.r_q(self.r_norm(o2.float()))
        return (self.r_k(cand.float()) @ q[..., None])[..., 0] / math.sqrt(q.shape[-1])


def key_vectors(model, heads: Heads, bt: dict) -> tuple:
    """(the correct key k [B, W], the candidates' vectors v [B, 4, W]): C1 the walker's frozen embeddings
    of the correct exit and of the four exits; C2 the key embeddings of k* and of the mapping's entries."""
    if heads.variant == "c1":
        E = model.embed.weight.detach().float()
        return E[bt["exits"].gather(1, bt["istar"][:, None])[:, 0]], E[bt["exits"]]
    return heads.keys(bt["kstar"]), heads.keys(bt["sigma"])


def visited_of(dec: torch.Tensor, bt: dict, stop: torch.Tensor) -> torch.Tensor:
    """[B] bool: the walk crossed the marked edge (iteration j decoded b_j, iteration j + 1 b_{j+1}) within
    its record (no stop, or j + 1 <= stop: iterations after the stop aren't part of the walk)."""
    j = bt["j"]
    prev = dec.gather(1, (j - 1)[:, None])[:, 0]
    cur = dec.gather(1, j[:, None])[:, 0]
    return (prev == bt["mark_src"]) & (cur == bt["mark_dst"]) & ((stop == 0) | (j + 1 <= stop))


def attach_key(hs: torch.Tensor, j: torch.Tensor, visited: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """The record's hop entries [B, n, W] with the key added to entry j + 1 (index j) where visited:
    h + rms(h) unit(k)."""
    hs = hs.float()
    at = torch.zeros(hs.shape[:2], dtype=torch.bool, device=hs.device)
    at[torch.arange(len(hs), device=hs.device), j] = True
    at &= visited[:, None]
    add = rms(hs) * _unit(k)[:, None]
    return torch.where(at[..., None], hs + add, hs)


def forward(model, heads: Heads, bt: dict, n: int, isolate, num_targets: int, amp: bool,
            force_visit: bool = False, mask_keyed: bool = False, gate_off: bool = False, f_override=None) -> dict:
    """Walk 1 (no gradient), the record and the arm's pieces: {scores [B, 4], choice [B] (a candidate
    index), visited, outcome, node, stop, dec, o, f, o2 (o'), labelled (the loss's samples: visited; oracle:
    all)}. Tests: force_visit (the key attached as if every walk crossed the marked edge), mask_keyed (the
    keyed entry left out of the record), gate_off (o' = o), f_override (f given). force_visit also keeps the
    keyed entry in the record when the walk stopped before it."""
    tok = bt["tok"]
    p0 = tok.shape[1] - 1
    keep = {}
    dev = tok.device.type
    with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
        dec, hs = walk(model, tok, p0, n, isolate, keep)
        o = outer_state(model, heads.e_o, keep, p0, len(tok))
    o = o.float()
    out3, node, stop = outcome_of(dec, listed_targets(tok, num_targets))
    visited = torch.ones_like(stop, dtype=torch.bool) if force_visit else visited_of(dec, bt, stop)
    k, cand = key_vectors(model, heads, bt)
    f = None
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
        f = heads.feedback(o, heads.u(out3), rec, rmask) if f_override is None else f_override
        o2 = o if gate_off else heads.merge(o, f)
        labelled = visited
    scores = heads.readout(o2, cand)
    return {"scores": scores, "choice": scores.argmax(-1), "visited": visited, "labelled": labelled,
            "outcome": out3, "node": node, "stop": stop, "dec": dec, "o": o, "f": f, "o2": o2}


def decision_loss(r: dict, bt: dict) -> torch.Tensor:
    """Cross-entropy on the correct candidate, over the labelled samples (0 with none)."""
    nll = F.cross_entropy(r["scores"].float(), bt["istar"], reduction="none")
    m = r["labelled"].float()
    return (nll * m).sum() / m.sum().clamp(min=1)


def implied_keys(heads: Heads, o2: torch.Tensor) -> torch.Tensor:
    """[B, 24]: per mapping, the key symbol C2's choice implies (the chosen entry's key, by inverting the
    mapping), from saved o' (tests: exactly the same under every mapping with this readout)."""
    out = []
    for sigma in MAPPINGS:
        s = torch.tensor(sigma, device=o2.device).expand(len(o2), -1)
        choice = heads.readout(o2, heads.keys(s)).argmax(-1)
        out.append(s.gather(1, choice[:, None])[:, 0])
    return torch.stack(out, 1)


# ---------------------------------------------------------------- evaluation

def walk2_ok(model, bt: dict, exit_idx: torch.Tensor, n: int, isolate, num_targets: int, amp: bool) -> torch.Tensor:
    """[B] bool: walk 2, "Q: a1 try e ?" from candidate exit_idx (query 0's slots rerun with a1 and e),
    halts on the correct exit's target."""
    tok = bt["tok"].clone()
    p0 = tok.shape[1] - 1
    tok[:, p0 - 3] = bt["a1"]
    tok[:, p0 - 1] = bt["exits"].gather(1, exit_idx[:, None])[:, 0]
    with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
        dec, _ = walk(model, tok, p0, n, isolate)
    _, node, stop = outcome_of(dec, listed_targets(tok, num_targets))
    return (stop > 0) & (node == bt["exit_targets"].gather(1, bt["istar"][:, None])[:, 0])


@torch.no_grad()
def evaluate_set(model, heads: Heads, batch: dict, n: int, isolate, num_targets: int, amp: bool, bs: int,
                 second: bool) -> dict:
    """Per sample: w, j, d, visited, correct (the correct exit chosen), stop, outcome, the loss; with second,
    end to end (walk 2 from the choice) and the ceiling (walk 2 from the correct exit)."""
    was = heads.training
    heads.eval()
    dev = heads.r_q.weight.device
    rows = []
    for i in range(0, len(batch["tok"]), bs):
        bt = {k: v[i:i + bs].to(dev) for k, v in batch.items()}
        r = forward(model, heads, bt, n, isolate, num_targets, amp)
        row = {"w": bt["w"], "j": bt["j"], "d": bt["d"], "visited": r["visited"], "correct": r["choice"] == bt["istar"],
               "stop": r["stop"], "outcome": r["outcome"],
               "loss": F.cross_entropy(r["scores"].float(), bt["istar"], reduction="none")}
        if second:
            row["end_to_end"] = walk2_ok(model, bt, r["choice"], n, isolate, num_targets, amp)
            row["ceiling"] = walk2_ok(model, bt, bt["istar"], n, isolate, num_targets, amp)
        rows.append({k: v.cpu() for k, v in row.items()})
    heads.train(was)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def _rate(x: torch.Tensor):
    return float(x.float().mean()) if len(x) else None


def summarize(s: dict) -> dict:
    """The scores of a set of samples (evaluate_set's arrays, any selection)."""
    vis, ok = s["visited"], s["correct"]
    dist = s["stop"] - (s["j"] + 1)
    r = {"n": len(vis), "visit_rate": _rate(vis), "conditional": _rate(ok[vis]), "overall": _rate(ok),
         "unvisited": _rate(ok[~vis]), "failure_rate": _rate(s["outcome"] == O_FAILURE), "loss": _rate(s["loss"]),
         "loss_visited": _rate(s["loss"][vis]), "loss_unvisited": _rate(s["loss"][~vis]), "n_unvisited": int((~vis).sum()),
         "by_j": {str(j): {"n": int((vis & (s["j"] == j)).sum()), "conditional": _rate(ok[vis & (s["j"] == j)])}
                  for j in DEPTHS if bool((s["j"] == j).any())},
         "by_distance": {str(k): {"n": int((vis & (dist == k)).sum()), "conditional": _rate(ok[vis & (dist == k)])}
                         for k in sorted(set(dist[vis & (s["stop"] > 0)].tolist()))}}
    if "end_to_end" in s:
        r["end_to_end"], r["ceiling"] = _rate(s["end_to_end"]), _rate(s["ceiling"])
    return r


def score(model, heads: Heads, seed: int, samples: int, edges: int, num_targets: int, n: int, isolate, amp: bool,
          bs: int, second: bool) -> dict:
    """{"by_w": {w: summarize}, "by_wj": {"w,j": conditional}, "pooled": summarize over the w}."""
    per = {w: evaluate_set(model, heads, lock_set(seed, w, samples, edges, num_targets), n, isolate, num_targets,
                           amp, bs, second) for w in DEPTHS}
    pooled = {k: torch.cat([p[k] for p in per.values()]) for k in next(iter(per.values()))}
    by_wj = {}
    for w, p in per.items():
        for j in range(1, w + 1):
            m = p["visited"] & (p["j"] == j)
            by_wj[f"{w},{j}"] = {"n": int(m.sum()), "conditional": _rate(p["correct"][m])}
    return {"seed": seed, "samples": samples, "by_w": {str(w): summarize(p) for w, p in per.items()},
            "by_wj": by_wj, "pooled": summarize(pooled)}


def run_case(arm: str, pooled: dict) -> dict:
    """main and pooling: conditional accuracy >= LINE; oracle: accuracy >= ORACLE_LINE."""
    key, line = ("overall", ORACLE_LINE) if arm == "oracle" else ("conditional", LINE)
    v = pooled[key]
    return {"case": "pass" if v is not None and v >= line - EPS else "fail", "criterion": f"{key} >= {line}"}


# ---------------------------------------------------------------- the precondition

def precondition_batch(seed: int, h: int, size: int, edges: int, num_targets: int) -> dict:
    """The precondition's set at h (w = d = h): per graph, walk 1 ("Q: x try b1 ?", the failure side) and
    walk 2 from each exit ("Q: a1 try e_i ?", the success side), as one query each, in walker.walker_set's
    format (tokens, pos, walk [N, 1, h + 1], outcome, target)."""
    bt = lock_set(seed, h, size, edges, num_targets, same_depth=True)
    tok, N = bt["tok"], len(bt["tok"])
    p0 = tok.shape[1] - 1
    toks, walks, outs, tgts = [tok], [bt["walk1"][:, :h + 1]], [torch.zeros(N, dtype=torch.long)], [bt["walk1"][:, h]]
    for i in range(EXITS):
        t2 = tok.clone()
        t2[:, p0 - 3], t2[:, p0 - 1] = bt["a1"], bt["exits"][:, i]
        toks.append(t2)
        walks.append(bt["walk2"][:, i, :h + 1])
        outs.append(torch.ones(N, dtype=torch.long))
        tgts.append(bt["walk2"][:, i, h])
    tokens = torch.cat(toks)
    return {"tokens": tokens, "pos": torch.full((len(tokens), 1), p0, dtype=torch.long),
            "walk": torch.cat(walks)[:, None], "outcome": torch.cat(outs)[:, None], "target": torch.cat(tgts)[:, None]}


def run_precondition(cfg: RetentionConfig) -> dict:
    """The precondition of one walker (module docstring); writes result.json."""
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    out = {"run": cfg.run_name, "kind": "precondition", "walker": cfg.walker, "walker_step": wstep, "seed": cfg.pre_seed,
           "samples": cfg.pre_samples, "n_max": n, "n_long": 4 * n, "depths": {}}
    for h in DEPTHS:
        b = precondition_batch(cfg.pre_seed, h, cfg.pre_samples, t["edges"], data.num_targets)
        out["depths"][str(h)] = walker_gate.walker_set(model, b, h, n, 4 * n, device, amp, isolation(t),
                                                       data.num_targets, cfg.eval_bs)
    out["gate"] = walker_gate.run_gate(out)
    os.makedirs(cfg.run_dir, exist_ok=True)
    with open(os.path.join(cfg.run_dir, "result.json"), "w") as f:
        json.dump(out, f, indent=1)
    print_precondition(out)
    return out


# ---------------------------------------------------------------- training

def lr_at(step: int, cfg: RetentionConfig) -> float:
    return cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)


def param_groups(heads: Heads, weight_decay: float) -> list:
    no_decay = lambda name, p: p.ndim < 2 or name.startswith(("u.", "keys."))  # noqa: E731
    named = list(heads.named_parameters())
    return [{"params": [p for nm, p in named if not no_decay(nm, p)], "weight_decay": weight_decay},
            {"params": [p for nm, p in named if no_decay(nm, p)], "weight_decay": 0.0}]


def train(cfg: RetentionConfig, stop_after: int = None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after: save and return at this step
    (an interruption, in tests)."""
    cfg.validate()
    if cfg.precondition:
        return run_precondition(cfg)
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
    heads = Heads(cfg.variant, cfg.arm, model.config.width, model.embed.weight[ASK]).to(device)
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
            with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
                json.dump({"retention": dataclasses.asdict(cfg), "walker_step": wstep, "n_max": n,
                           "num_params": num_params}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name or 'bench'}: variant {cfg.variant}, arm {cfg.arm}, {num_params:,} trainable parameters; "
          f"walker {cfg.walker} (step {wstep}, frozen), n_max {n}", flush=True)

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

    loader = DataLoader(LockStream(cfg.seed, cfg.batch_size, step, edges, nt), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses, accs, times = [], [], []
    heads.train()
    total = cfg.bench_steps if bench else cfg.steps
    while step < total:
        t0 = time.time()
        bt = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        r = forward(model, heads, bt, n, isolate, nt, amp)
        loss = decision_loss(r, bt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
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
            log({"step": step, "train/loss": statistics.mean(losses), "train/acc": statistics.mean(accs),
                 "lr": lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses, accs, times = [], [], []
        if step % cfg.check_interval == 0:
            c = score(model, heads, EVAL_SEED, cfg.check_samples, edges, nt, n, isolate, amp, cfg.eval_bs, False)
            p = c["pooled"]
            log({"step": step, "check": c})
            print(f"step {step}: check conditional {_f(p['conditional'])} overall {_f(p['overall'])} (visit rate "
                  f"{_f(p['visit_rate'])}, loss {_f(p['loss'])}: visited {_f(p.get('loss_visited'))}, unvisited "
                  f"{_f(p.get('loss_unvisited'))} over {p.get('n_unvisited', '–')}) ["
                  + " ".join(f"w{w} {_f(d['conditional'], 2)}" for w, d in c["by_w"].items()) + "]", flush=True)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {step} steps, variant {cfg.variant}, arm {cfg.arm}, median step {ms:.1f} ms over the last "
              f"{len(half)}; batch {cfg.batch_size}", flush=True)
        return {"step_ms": ms}
    save()
    s = score(model, heads, cfg.score_seed, cfg.score_samples, edges, nt, n, isolate, amp, cfg.eval_bs, True)
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        checks = [json.loads(line) for line in f if '"check"' in line]
    res = {"run": cfg.run_name, "kind": "train", "variant": cfg.variant, "arm": cfg.arm, "seed": cfg.seed,
           "walker": cfg.walker, "walker_step": wstep, "status": "completed", "end_step": step,
           "num_params": num_params, "n_max": n, "last_check": checks[-1]["check"]["pooled"] if checks else None,
           "score": s, **run_case(cfg.arm, s["pooled"])}
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the report

def print_precondition(r: dict) -> None:
    g = r["gate"]
    print(f"## {r['run']} (precondition; walker {r['walker']} at step {r['walker_step']}; split eval seed {r['seed']}, "
          f"{r['samples']} graphs per h, w = d = h; n_max {r['n_max']})\n")
    print("| h | walk 2 (success side): hops k1 ... k(h+1), t > t | walk 1 (failure side): hops, ⊥ > ⊥ | "
          "halting: walk 2 / walk 1 |")
    print("|---|---|---|---|")
    for h, x in r["depths"].items():
        q, hh = x["q0"], int(h)
        hop = q["hop"]
        print(f"| {h} | " + " ".join(_f(v) for v in hop["success"][:hh + 2]) + " | "
              + " ".join(_f(v) for v in hop["failure"][:hh + 2]) + f" | {_f(q['halt']['success']['correct'])} / "
              f"{_f(q['halt']['failure']['correct'])} |")
    print(f"\n- the gate's standard: **{g['case']}** (lowest hop cell {_f(g['min_cell'])}, lowest halting "
          f"{_f(g['min_halt'])}); failing: {sorted(g['failing_cells']) + sorted(g['failing_halt']) or 'none'}\n")


def print_run(r: dict) -> None:
    s = r["score"]
    print(f"## {r['run']} (variant {r['variant']}, arm {r['arm']}, seed {r['seed']}; walker {r['walker']} at step "
          f"{r['walker_step']}; step {r['end_step']}; {r['num_params']:,} trainable parameters; split eval seed "
          f"{s['seed']}, {s['samples']} per w)\n")
    print("| w | n | visit rate | conditional | overall | end to end | ceiling | walk 1 failure rate |")
    print("|---|---|---|---|---|---|---|---|")
    for w, d in list(s["by_w"].items()) + [("all", s["pooled"])]:
        print(f"| {w} | {d['n']} | {_f(d['visit_rate'])} | {_f(d['conditional'])} | {_f(d['overall'])} | "
              f"{_f(d.get('end_to_end'))} | {_f(d.get('ceiling'))} | {_f(d['failure_rate'])} |")
    print("\nconditional accuracy by w (rows) and the marked hop j (columns):\n")
    print("| w | j = 1 | 2 | 3 | 4 |")
    print("|---|---|---|---|---|")
    for w in DEPTHS:
        print(f"| {w} | " + " | ".join(_f(s["by_wj"].get(f"{w},{j}", {}).get("conditional")) for j in DEPTHS) + " |")
    p = s["pooled"]
    print("\n- by the distance from the keyed entry to the stop: "
          + ", ".join(f"{k}: {_f(v['conditional'])} ({v['n']})" for k, v in p["by_distance"].items()))
    print(f"- the run ({r['criterion']}): **{r['case']}**\n")


def print_checks(run_dir: str) -> None:
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f if '"check"' in line]
    print(f"### {os.path.basename(run_dir.rstrip('/'))}: each check (split eval seed {EVAL_SEED})\n")
    print("| step | visit rate | conditional | overall | loss | loss, visited | loss, unvisited (n) |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        p = row["check"]["pooled"]
        print(f"| {row['step']} | {_f(p['visit_rate'])} | {_f(p['conditional'])} | {_f(p['overall'])} | {_f(p['loss'])} | "
              f"{_f(p.get('loss_visited'))} | {_f(p.get('loss_unvisited'))} ({p.get('n_unvisited', '–')}) |")
    print()


def _verdict(cases: dict) -> tuple:
    """(passed, verdict) of one arm's cases per seed: holds with >= SEEDS_NEEDED passes of 3."""
    passed = sum(c == "pass" for c in cases.values())
    if passed >= SEEDS_NEEDED:
        return passed, "holds"
    if len(cases) >= 3 or len(cases) - passed > 3 - SEEDS_NEEDED:
        return passed, "doesn't hold"
    return passed, "incomplete"


def compare(runs: list) -> dict:
    """Per variant: each arm's cases per seed; test 2 holds for a variant if main passes in >= SEEDS_NEEDED
    seeds (the oracle's result says whether a failure is informative); the same rule for uniform pooling."""
    out = {}
    for v in VARIANTS:
        rs = [r for r in runs if r["variant"] == v]
        if not rs:
            continue
        arms = {a: {r["seed"]: r["case"] for r in rs if r["arm"] == a} for a in ARMS}
        passed, verdict = _verdict(arms["main"])
        pp, pv = _verdict(arms["pooling"])
        out[v] = {"arms": arms, "main_passed": passed, "main_runs": len(arms["main"]), "verdict": verdict,
                  "oracle_passed": sum(c == "pass" for c in arms["oracle"].values()),
                  "oracle_runs": len(arms["oracle"]),
                  "pooling_passed": pp, "pooling_runs": len(arms["pooling"]),
                  "pooling_verdict": pv if arms["pooling"] else None}
    return out


def report(run_dirs: list) -> dict:
    runs, pre = [], []
    for d in run_dirs:
        path = os.path.join(d, "result.json")
        if not os.path.exists(path):
            print(f"{d}: no result.json\n")
            continue
        with open(path) as f:
            r = json.load(f)
        (pre if r.get("kind") == "precondition" else runs).append(r)
    for r in pre:
        print_precondition(r)
    if pre:
        o = walker_gate.overall(pre)
        print(f"**The precondition: {o['verdict']}** ({o['passed']} of {o['runs']} walkers pass)\n")
    runs.sort(key=lambda r: (VARIANTS.index(r["variant"]), ARMS.index(r["arm"]), r["seed"]))
    for r in runs:
        print_run(r)
    c = compare(runs)
    for v, x in c.items():
        if x["main_runs"]:
            print(f"**Test 2, {v.upper()}: {x['verdict']}** (main passes in {x['main_passed']} of {x['main_runs']} "
                  f"seeds; the oracle in {x['oracle_passed']} of {x['oracle_runs']})")
        if x["pooling_runs"]:
            print(f"**Uniform pooling, {v.upper()}: {x['pooling_verdict']}** (passes in {x['pooling_passed']} of "
                  f"{x['pooling_runs']} seeds)")
    return {"precondition": walker_gate.overall(pre) if pre else None, "test2": c}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--checks", nargs="+", default=None)
    for f in dataclasses.fields(RetentionConfig):
        if f.type in (bool, "bool"):
            p.add_argument(f"--{f.name}", action="store_true")
        else:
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
    cfg = RetentionConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(RetentionConfig)})
    train(cfg)


if __name__ == "__main__":
    sys.exit(main())
