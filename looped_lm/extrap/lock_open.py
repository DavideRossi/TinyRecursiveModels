"""Stage E2, an open-vocabulary objective (docs/Bounded_Latent_Reasoning_plan.md, stage E2): stage E (lock_use.py)
with one change. The decision vector W_o norm(x_1) is scored against all NODE_POOL node embeddings with stage E's
formula, (W_o norm(x_1)) . E(n) / sqrt(W); cross-entropy on the correct exit's vocabulary index; decoded over all
node names, a prediction outside the four exits a failure. Everything else as stage E's fourth attempt: the lock,
the frozen walkers, W_f scaled to o's RMS (main), the one-layer block (its query from o'), the schedule, the scoring
set (split eval seed 90123), the 24-mapping sweep. Fresh heads. --attn qknorm: QK-norm in the block (both arms) and
the feedback head (main).

    python -m looped_lm.extrap.lock_open --arm main --attn qknorm --walker checkpoints/extrap/blrA_s0 --seed 0 \\
        --run_name blrE2_main_qk_s0
    python -m looped_lm.extrap.lock_open --report RUN_DIR [RUN_DIR ...] [--checks RUN_DIR]

Measured (over the labelled samples: main visited, the oracle all): the loss (against ln NODE_POOL and ln 4), the
exits' total probability mass, accuracy within the four exits (the argmax over their logits) and over the full
vocabulary, the off-list rate (the argmax over all node names not an exit). The sweep at the score: per mapping the
argmax over all node names; an exit implies its key under the mapping, an off-list prediction is invalid. The
accuracy over the sweep (the share of the 24 implying k*, an invalid one a failure: the criterion), the same within
the four exits, the invalid share, consistency over the valid predictions (the share of the valid mappings implying
the modal key). The retrieval/elimination z-scores and decomposition (lock_mech.py): at the score over the sweep, at
every check on the drawn mapping. Checks every dense_interval (100) steps up to dense_until (2,000), every
check_interval (500) after, on split eval seed EVAL_SEED: attention entropy and logit scale, the gradient norms on
W_q and W_k (the training rows), the probes for K on o' and f.

The criteria, per attention type: the oracle's precondition, the open-vocabulary accuracy over the sweep >= 0.98 in
3 of 3; main passes with it >= 0.90 in >= 2 of 3, read only if that type's oracle holds 3 of 3. The predictions and
the reading: the plan.

Stage E3 (--layers 2 --early_checks 10,25,50): a later position uses the revised state. D starts from e_D (the "?"
row) and passes through stage E's two-layer block over [o'; the 13 lock tokens] (layer 1's query from e_D, layer 2's
from x_1); everything else as E2. Added: checks at steps 10, 25 and 50; the probe for K on D's state after layer 1
(x_1); layer 1's mass on O and entropy; per check, the gradient norms on each layer's W_q and W_k (the mean over the
steps since the previous check). At the end, the swap test with exact donors (the same sample with another key,
drawn uniformly from the other three; everything else, the tokens and the lock included, is the sample's own): the
donor's o' given to layer 1 only, to layer 2 only, and to both; per swap, how often the open-vocabulary decision
follows the donor's key (the exit whose key under the sample's mapping is the donor's) and how often it is
unchanged. --report ... --baseline E2_RUN_DIR ...: each run's first check at or above 0.98 against E2's run of the
same arm, attention and seed.

Stage E4 (--layers 2 --context full --early_checks 10,25,50): the revised state in the full context. E3 with one
change: both layers of the block attend over every position present after the merge, the prompt (slots 0 ... p0, its
frozen iteration-1 core outputs, the kind of state the lock's tokens are), O (o') and the 13 lock tokens. In the
block's sequence the prompt comes last, so O is position 0, "lock:" 1 and the lock's entries 2 ... 13 as in E3; with
the prompt masked the block is E3's. Added, at every check and at the end: layer 1's mass on O, on the lock and on the
prompt; layer 2's mass on the prompt, on the correct exit's own tokens in the prompt and on the other three exits'
(the drawn mapping); the feedback head's mass on the keyed step (main), by key. The decomposition gives the prompt's
positions one summed term. --report ... --baseline E3_RUN_DIR ...: the first check at or above 0.98 against E3's run
of the same arm, attention and seed; prediction 4 adds layer 2's mass mostly on the lock's correct e (>= 0.5, and
above its mass on the exits' tokens in the prompt).

Stage E5 (--layers 2 --context full --early_checks 10,25,50 --head_start 1): E4 with a faded head start on O. During
training, layer 1's logit for O gets HEAD_START = ln(508/13) added before the softmax (with equal logits elsewhere,
O's share of the 509 positions is then 1/14, E3's initial share): the full value through step HEAD_HOLD (500), fading
linearly to 0 at step HEAD_END (1,000), 0 after. No new parameters; everything else as E4, the final score with the
head start removed (0 by then anyway). Added: a check at step 0, and every check from step 0 through HEAD_END scored
twice, with the head start at its current value ("check") and with it removed ("check_off"); the report gives both side
by side (accuracy over the visited samples, layer 1's mass on O, the probe for K on x_1) and each run's reading
(head_start_reading). --report: E5's predictions over the passing runs (layer 1 on O >= 0.5, layer 2 on the lock's
correct e >= 0.9, the layer-1 swap followed and the layer-2 swap unchanged >= 0.9).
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
from torch.utils.data import DataLoader

from ..dataset_generation.vocab import NODE_POOL
from . import lock_mech as lm
from .data import EVAL_SEED, isolation
from .exclusion import _f, load_walker
from .lock_use import (ARMS, ATTNS, CONTEXTS, LINE, LOCK, ORACLE_LINE, LockUseConfig, _e, attention_stats,
                       collapse_measures, forward, linear_probe, lock_of, new_heads, wf_scale)
from .retention import MAPPINGS, _rate, _verdict, lr_at, param_groups, walk2_ok
from .retention_data import DEPTHS, EXITS, FIRST_NODE, LockStream, lock_batch, lock_set

LN_V, LN_4 = math.log(NODE_POOL), math.log(EXITS)
MASS_LINE, ACC4_LINE = 0.9, 0.5            # E2's prediction 2
FIRST_LINE = 0.98                          # E3's prediction 3: the first check at or above this (open vocabulary)
SWAP_LINE = 0.9                            # E3's prediction 4: the layer-1 swap followed, the layer-2 swap unchanged
LOCK_E_LINE = 0.5                          # E4's prediction 4: layer 2's mass on the lock's correct e
HEAD_START = math.log(508 / 13)            # E5: O's logit + this gives O 1/14 of 509 positions (E3's initial share)
HEAD_HOLD, HEAD_END = 500, 1000            # E5: the full head start through HEAD_HOLD, linearly to 0 at HEAD_END
HS_LINE = 0.5                              # E5's readings: accuracy over the visited samples at the checks
E5_L1_O, E5_LOCK_E = 0.5, 0.9              # E5's prediction 3: layer 1 on O, layer 2 on the lock's correct e
SWAP_SEED = 4242
SWAPS = {"layer1": (True, False), "layer2": (False, True), "both": (True, True)}   # which layers read the donor's o'
STALL_MASS, STALL_TOL = 0.95, 0.1          # the reading: exit mass near 1, the loss near ln 4
NM = len(MAPPINGS)
EPS = 1e-9
SUMMED = ("loss", "exit_mass", "acc4", "acc_open", "offlist", "l2_k", "l2_arrow", "l2_e", "l2_other", "l2_header",
          "l2_other_k", "l2_other_arrow", "l2_other_e", "ent_2", "scale_2", "l1_o", "l1_header", "ent_1", "l1_lock",
          "l1_prompt", "l2_prompt", "l2_prompt_correct", "l2_prompt_other", "fb_keyed", "l2_o")


@dataclasses.dataclass
class LockOpenConfig(LockUseConfig):
    layers: int = 1            # 2: stage E3, the two-layer block
    dense_until: int = 2000    # checks every dense_interval steps up to here, every check_interval after
    dense_interval: int = 100
    early_checks: str = ""     # extra check steps, comma-separated (stage E3: "10,25,50")
    context: str = "lock"      # full: stage E4, the block also attends to the prompt (two layers)
    head_start: int = 0        # 1: stage E5, the faded head start on layer 1's logit for O (the full context)

    def __post_init__(self):
        self.wf_init = "o_rms" if self.arm == "main" else "default"    # W_f at o's RMS: main (the oracle has none)

    def validate(self) -> None:
        if self.arm not in ARMS or self.attn not in ATTNS:
            raise ValueError(f"arm must be one of {ARMS} and attn one of {ATTNS}, got {self.arm!r}, {self.attn!r}")
        if not self.walker:
            raise ValueError("--walker is required")
        if not self.run_name and not self.bench_steps:
            raise ValueError("--run_name is required")
        if self.layers not in (1, 2):
            raise ValueError(f"layers must be 1 (stage E2) or 2 (stage E3), got {self.layers}")
        if self.context not in CONTEXTS or (self.context == "full" and self.layers != 2):
            raise ValueError(f"context must be one of {CONTEXTS}, full with --layers 2 (stage E4), got {self.context!r}")
        if self.head_start not in (0, 1) or (self.head_start and self.context != "full"):
            raise ValueError(f"head_start must be 0 or 1 (1: with --context full), got {self.head_start}")
        try:
            early = [int(x) for x in self.early_checks.split(",") if x.strip()]
        except ValueError:
            raise ValueError(f"early_checks must be comma-separated steps, got {self.early_checks!r}") from None
        if any(x < 1 or x > self.steps for x in early):
            raise ValueError(f"early_checks must lie in 1 ... steps, got {self.early_checks!r}")
        if self.score_seed == EVAL_SEED:
            raise ValueError(f"score_seed must differ from the checks' seed {EVAL_SEED}")
        if (self.steps < 1 or self.check_interval < 1 or self.dense_interval < 1 or self.steps % self.check_interval
                or self.dense_until % self.dense_interval or self.dense_until % self.check_interval):
            raise ValueError("steps and dense_until must be multiples of check_interval, dense_until of dense_interval")


def is_check(cfg: LockOpenConfig, step: int) -> bool:
    if str(step) in {x.strip() for x in cfg.early_checks.split(",")}:
        return True
    return step % (cfg.dense_interval if step <= cfg.dense_until else cfg.check_interval) == 0


def head_start_at(cfg: LockOpenConfig, step: int) -> float:
    """Stage E5's head start after `step` optimizer steps (the value the next step trains with and a check at `step`
    scores with): HEAD_START through HEAD_HOLD, linearly to 0 at HEAD_END, 0 after; 0 without --head_start."""
    if not cfg.head_start or step >= HEAD_END:
        return 0.0
    return HEAD_START * min(1.0, (HEAD_END - step) / (HEAD_END - HEAD_HOLD))


def scored_twice(heads, score_fn, h: float) -> tuple:
    """(score_fn() with the head start h, score_fn() with it removed); heads.o_bias left at h."""
    heads.o_bias = h
    c = score_fn()
    heads.o_bias = 0.0
    c_off = score_fn()
    heads.o_bias = h
    return c, c_off


def head_start_reading(rows: list) -> dict:
    """Stage E5's reading from the checks through HEAD_END (accuracy over the visited samples, acc_open_visited): both
    rise (without the head start >= HS_LINE at a check by HEAD_HOLD); dependent (with it >= HS_LINE by HEAD_HOLD, without
    it below at every check to HEAD_HOLD), the gap closing if accuracy at HEAD_END (no head start there) is >= HS_LINE;
    neither (with it below HS_LINE at every check through HEAD_END); otherwise none of the three."""
    rows = [r for r in rows if "check" in r and r["step"] <= HEAD_END]
    acc = lambda r, off: (r.get("check_off") if off and r.get("check_off") else r["check"])["pooled"].get(  # noqa: E731
        "acc_open_visited") or 0.0
    first = lambda off, until: next((r["step"] for r in rows if r["step"] <= until and acc(r, off) >= HS_LINE - EPS),  # noqa: E731
                                    None)
    w, wo = first(False, HEAD_HOLD), first(True, HEAD_HOLD)
    end = next((acc(r, False) for r in rows if r["step"] == HEAD_END), None)
    if wo is not None:
        reading = "both rise"
    elif w is not None:
        reading = ("dependent; the gap closes by step 1,000 (the support worked, later)" if end is not None
                   and end >= HS_LINE - EPS else "dependent; the gap doesn't close (the reader stayed dependent)")
    elif first(False, HEAD_END) is None:
        reading = "neither"
    else:
        reading = "none of the three (with the head start first at the line after step 500)"
    return {"reading": reading, "first_with": first(False, HEAD_END), "first_without": first(True, HEAD_END),
            "at_end": end}


def open_logits(heads, x2: torch.Tensor, E_nodes: torch.Tensor) -> torch.Tensor:
    """[B, NODE_POOL]: (W_o norm(x)) . E(n) / sqrt(W) for every node name (heads.decide's formula)."""
    q = heads.w_o(heads.o_norm(x2)).float()
    return q @ E_nodes.T / math.sqrt(q.shape[-1])


def gold_of(bt: dict) -> torch.Tensor:
    """[B]: the correct exit's index among the node names."""
    return bt["exits"].gather(1, bt["istar"][:, None])[:, 0] - FIRST_NODE


def open_loss(logits: torch.Tensor, bt: dict, labelled: torch.Tensor) -> torch.Tensor:
    nll = F.cross_entropy(logits.float(), gold_of(bt), reduction="none")
    m = labelled.float()
    return (nll * m).sum() / m.sum().clamp(min=1)


def implied_keys(node: torch.Tensor, exits: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """[B]: the key the prediction (node [B], an index among the node names) implies under sigma [B, 4]: the key of
    the exit it names, -1 (invalid) if it names none."""
    hit = (exits - FIRST_NODE) == node[:, None]
    c = hit.float().argmax(1)
    return torch.where(hit.any(1), sigma.gather(1, c[:, None])[:, 0], torch.full_like(node, -1))


def open_sweep(heads, r: dict, bt: dict, E_nodes: torch.Tensor) -> tuple:
    """([B, 24] the key each mapping's open-vocabulary prediction implies, -1 invalid; [B, 24] the same within the
    four exits): o' and the entry table saved, the lock rebuilt under each mapping (the sample's own listing)."""
    ex = bt["exits"] - FIRST_NODE
    out, four = [], []
    for m in MAPPINGS:
        s = torch.tensor(m, device=r["o2"].device).expand(len(r["o2"]), -1)
        x2, _, _ = heads.block(r["o2"], lock_of(r["table"], r["header"], s, bt["listing"]), prompt=r.get("prompt"),
                               prompt_valid=r.get("prompt_valid"))
        lo = open_logits(heads, x2, E_nodes)
        out.append(implied_keys(lo.argmax(-1), bt["exits"], s))
        four.append(s.gather(1, lo.gather(1, ex).argmax(-1)[:, None])[:, 0])
    return torch.stack(out, 1), torch.stack(four, 1)


def sweep_stats(imp: torch.Tensor, kstar: torch.Tensor) -> dict:
    """Per sample, from the implied keys [B, 24] (-1 invalid): hits (of the 24, implying k*), the invalid share,
    consistency over the valid ones (nan if none), modal_ok (k* the strict mode among the valid)."""
    counts = torch.stack([(imp == k).sum(1) for k in range(EXITS)], 1)            # [B, 4]
    valid = counts.sum(1)
    hits = counts.gather(1, kstar[:, None])[:, 0]
    others = counts.masked_fill(F.one_hot(kstar, EXITS).bool(), -1).max(1).values
    cons = torch.where(valid > 0, counts.max(1).values.float() / valid.clamp(min=1).float(),
                       torch.full_like(hits, float("nan"), dtype=torch.float))
    return {"hits": hits, "invalid": (NM - valid).float() / NM, "cons_valid": cons, "modal_ok": (hits > others) & (hits > 0)}


def prompt_exit_mass(a: torch.Tensor, bt: dict) -> tuple:
    """([B] the mass of a [B, 1 + LOCK + P] on the prompt's tokens naming the correct exit (the drawn mapping's), [B]
    on those naming the other three exits)."""
    pa = a[:, 1 + LOCK:]
    tok = bt["tok"][:, :pa.shape[1]]
    ce = bt["exits"].gather(1, bt["istar"][:, None])
    is_c = tok == ce
    is_ex = (tok[:, :, None] == bt["exits"][:, None, :]).any(-1)
    return (pa * is_c).sum(-1), (pa * (is_ex & ~is_c)).sum(-1)


def keyed_mass(fa: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """[B]: the feedback head's weight on the keyed step (record entry j, the hop j + 1)."""
    return fa[torch.arange(len(j), device=j.device), j]


def donor_keys(kstar: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """[B]: a key drawn uniformly from the three other than k*."""
    return (kstar + 1 + torch.randint(0, EXITS - 1, kstar.shape, generator=gen).to(kstar.device)) % EXITS


def donor_exit(bt: dict, kd: torch.Tensor) -> torch.Tensor:
    """[B]: the exit (an index among the node names) whose key under the sample's mapping is the donor's kd."""
    return bt["exits"].gather(1, (bt["sigma"] == kd[:, None]).float().argmax(1)[:, None])[:, 0] - FIRST_NODE


def swap_decisions(heads, r: dict, o2_donor: torch.Tensor, E_nodes: torch.Tensor) -> dict:
    """{swap: [B] the open-vocabulary decision (an index among the node names) with the donor's o' in the swap's
    layers and the sample's own elsewhere}, the lock the sample's own (r["lock"])."""
    out = {}
    for name, (l1, l2) in SWAPS.items():
        o2l = [o2_donor if use else r["o2"] for use in (l1, l2)][:heads.layers]
        x2, _, _ = heads.block(r["o2"], r["lock"], o2_layers=o2l, prompt=r.get("prompt"), prompt_valid=r.get("prompt_valid"))
        out[name] = open_logits(heads, x2, E_nodes).argmax(-1)
    return out


@torch.no_grad()
def evaluate_set(model, heads, batch: dict, n: int, isolate, num_targets: int, amp: bool, edges: int, bs: int,
                 full: bool, E_nodes: torch.Tensor, states: bool = False, gen: torch.Generator = None) -> tuple:
    """(per sample: w, j, kstar, visited, labelled, the loss, the exit mass, acc4, acc_open, offlist, the attention;
    with full, the sweep's stats, end to end and the ceiling, and with two layers the swap test (gen: the donors'
    keys); with states, o', (main) f and (two layers) x_1), (per unit, lock_mech's measures: with full over the 24
    mappings, else on the drawn mapping)."""
    was = heads.training
    heads.eval()
    dev = heads.e_d.device
    rows, mech = [], []
    for i in range(0, len(batch["tok"]), bs):
        bt = {k: v[i:i + bs].to(dev) for k, v in batch.items()}
        r = forward(model, heads, bt, n, isolate, num_targets, amp, edges)
        lo = open_logits(heads, r["x2"], E_nodes)
        ex = bt["exits"] - FIRST_NODE
        gold = gold_of(bt)
        top = lo.argmax(-1)
        on = (ex == top[:, None]).any(1)
        row = {"w": bt["w"], "j": bt["j"], "kstar": bt["kstar"], "visited": r["visited"], "labelled": r["labelled"],
               "loss": F.cross_entropy(lo, gold, reduction="none"), "exit_mass": lo.softmax(-1).gather(1, ex).sum(1),
               "acc4": (r["choice"] == bt["istar"]).float(), "acc_open": (top == gold).float(), "offlist": (~on).float(),
               **attention_stats(r["a1"], r["a2"], bt["sstar"], r["z1"], r["z2"])}
        if r.get("prompt") is not None:
            row["l2_prompt_correct"], row["l2_prompt_other"] = prompt_exit_mass(r["a2"], bt)
        if r.get("fb_attn") is not None:
            row["fb_keyed"] = keyed_mass(r["fb_attn"], bt["j"])
        if states:
            row["o2"] = r["o2"].float()
            if r["f"] is not None:
                row["f"] = r["f"].float()
            if heads.layers == 2:
                row["x1"] = r["x1"].float()
        if full and heads.layers == 2:
            kd = donor_keys(bt["kstar"], gen)
            rd = forward(model, heads, {**bt, "kstar": kd}, n, isolate, num_targets, amp, edges)
            follow_node = donor_exit(bt, kd)
            for name, dec in swap_decisions(heads, r, rd["o2"], E_nodes).items():
                row[f"swap_{name}_follow"] = (dec == follow_node).float()
                row[f"swap_{name}_same"] = (dec == top).float()
        if full:
            imp, four = open_sweep(heads, r, bt, E_nodes)
            st = sweep_stats(imp, bt["kstar"])
            pick = (ex == top[:, None]).float().argmax(1)
            row.update(st, hits4=(four == bt["kstar"][:, None]).sum(1),
                       end_to_end=walk2_ok(model, bt, pick, n, isolate, num_targets, amp) & on,
                       ceiling=walk2_ok(model, bt, bt["istar"], n, isolate, num_targets, amp))
        mech.append(lm.mech_batch(model, heads, bt, n, isolate, num_targets, amp, edges, E_nodes, r=r,
                                  sigmas=None if full else [bt["sigma"]]))
        rows.append({k: v.cpu() for k, v in row.items()})
    heads.train(was)
    return ({k: torch.cat([r[k] for r in rows]) for k in rows[0]}, {k: torch.cat([m[k] for m in mech]) for k in mech[0]})


def summarize(s: dict) -> dict:
    """Over the labelled samples (main: visited; the oracle: all)."""
    lab = s["labelled"]
    out = {"n": len(lab), "n_labelled": int(lab.sum()), "visit_rate": _rate(s["visited"]),
           "acc_open_visited": _rate(s["acc_open"][s["visited"]]) if "acc_open" in s else None}
    for k in SUMMED:
        out[k] = _rate(s[k][lab]) if k in s else None
    for k in s:
        if k.startswith("swap_"):
            out[k] = _rate(s[k][lab])
    if "fb_keyed" in s:
        for k in range(EXITS):
            out[f"fb_keyed_k{k}"] = _rate(s["fb_keyed"][lab & (s["kstar"] == k)])
    if "hits" in s:
        cv = s["cons_valid"][lab]
        cv = cv[~torch.isnan(cv)]
        out.update(sweep=_rate(s["hits"][lab].float() / NM), sweep4=_rate(s["hits4"][lab].float() / NM),
                   invalid=_rate(s["invalid"][lab]), consistency_valid_median=float(cv.median()) if len(cv) else None,
                   consistency_valid_full=_rate((cv >= 1 - EPS).float()) if len(cv) else None,
                   no_valid=_rate(torch.isnan(s["cons_valid"][lab]).float()), modal_ok=_rate(s["modal_ok"][lab].float()),
                   end_to_end=_rate(s["end_to_end"][lab].float()), ceiling=_rate(s["ceiling"][lab].float()))
    return out


def mech_summary(u: dict) -> dict:
    """lock_mech's summary of the units (the readings), or None without units."""
    if not len(u.get("rank", [])):
        return None
    return lm.summarize(u)


def score(model, heads, seed: int, samples: int, edges: int, num_targets: int, n: int, isolate, amp: bool, bs: int,
          full: bool, E_nodes: torch.Tensor, probes: bool = False) -> dict:
    """{"by_w": {w: summarize}, "pooled": summarize, "mech": lock_mech's summary over the pooled units; with probes,
    "probes": K on o' and f}."""
    per, units = {}, []
    gen = torch.Generator().manual_seed(SWAP_SEED)
    for w in DEPTHS:
        per[w], u = evaluate_set(model, heads, lock_set(seed, w, samples, edges, num_targets, listing=True), n, isolate,
                                 num_targets, amp, edges, bs, full, E_nodes, probes, gen)
        units.append(u)
    pooled = {k: torch.cat([p[k] for p in per.values()]) for k in next(iter(per.values()))}
    extra = {}
    if probes:
        lab = pooled["labelled"]
        extra["probes"] = {k: linear_probe(pooled[k][lab], pooled["kstar"][lab]) if k in pooled else None
                           for k in ("o2", "f", "x1")}
        for p in list(per.values()) + [pooled]:
            for k in ("o2", "f", "x1"):
                p.pop(k, None)
    u = {k: torch.cat([x[k] for x in units]) for k in units[0]}
    return {"seed": seed, "samples": samples, "by_w": {str(w): summarize(p) for w, p in per.items()},
            "pooled": summarize(pooled), "mech": mech_summary(u), **extra}


def first_at(checks: list, key: str, line: float):
    return next((c["step"] for c in checks if (c["check"]["pooled"].get(key) or 0) >= line - EPS), None)


def run_case(arm: str, s: dict) -> dict:
    v = s["pooled"].get("sweep")
    line = ORACLE_LINE if arm == "oracle" else LINE
    return {"case": "pass" if v is not None and v >= line - EPS else "fail",
            "criterion": f"open-vocabulary accuracy over the sweep >= {line}"}


def stalled(p: dict) -> bool:
    """The reading set before results: exit mass near 1 and the loss near ln 4 (found the candidates, never used
    the key)."""
    return (p.get("exit_mass") is not None and p["exit_mass"] >= STALL_MASS - EPS and p.get("loss") is not None
            and abs(p["loss"] - LN_4) <= STALL_TOL + EPS)


# ---------------------------------------------------------------- training

def train(cfg: LockOpenConfig, stop_after: int = None, after_step=None) -> dict:
    """Train (or resume) a run; returns result.json's content. stop_after: save and return at this step (tests,
    lock_split.py). after_step: called as after_step(step, model, heads) after every optimizer step (lock_split.py)."""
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
    E_nodes = lm.node_embeddings(model)
    torch.manual_seed(cfg.seed)
    heads = new_heads(model, cfg.arm, cfg.layers, cfg.attn, cfg.context).to(device)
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
                json.dump({"lock_open": dataclasses.asdict(cfg), "walker_step": wstep, "n_max": n,
                           "num_params": num_params, "wf_scale": wf}, f, indent=1)
            open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    stage = ("E5 (the full context, the head start)" if cfg.head_start else "E4 (the full context)"
             if cfg.context == "full" else ("E3 (two layers)" if cfg.layers == 2 else "E2"))
    print(f"{cfg.run_name or 'bench'}: stage {stage}, open vocabulary, arm {cfg.arm}, attention {cfg.attn}, "
          f"{num_params:,} trainable parameters; walker {cfg.walker} (step {wstep}, frozen), n_max {n}", flush=True)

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

    def check(step):
        """A check at `step`: scored with the head start at its current value; stage E5 through HEAD_END also with
        it removed (check_off)."""
        nonlocal since
        h = head_start_at(cfg, step)
        sc = lambda: score(model, heads, EVAL_SEED, cfg.check_samples, edges, nt, n, isolate, amp, cfg.eval_bs,  # noqa: E731
                           False, E_nodes, True)
        if cfg.head_start and step <= HEAD_END:
            c, c_off = scored_twice(heads, sc, h)
        else:
            heads.o_bias = h
            c, c_off = sc(), None
        p, m = c["pooled"], c["mech"] or {}
        c["grads"] = {f"{nm}{li + 1}": statistics.mean(x[2 * li + ci] for x in since)
                      for li in range(cfg.layers) for ci, nm in enumerate(("q", "k"))} if since else None
        since = []
        log({"step": step, "check": c, **({"head_start": h, "check_off": c_off} if c_off is not None else {})})
        print(f"step {step}: check loss {_f(p['loss'])} (ln 2048 {LN_V:.3f}, ln 4 {LN_4:.3f}), exit mass "
              f"{_f(p['exit_mass'])}, within four {_f(p['acc4'])}, open {_f(p['acc_open'])}, off-list "
              f"{_f(p['offlist'])}; entropy {_f(p['ent_2'])}, logit scale {_f(p['scale_2'])}; z correct "
              f"{_f((m.get('z_correct') or [None] * 3)[1], 2)}, z wrong {_f((m.get('z_wrong') or [None] * 3)[1], 2)}; "
              f"the probes for K on o' {_f(c['probes']['o2'])}, on f {_f(c['probes']['f'])}"
              + (f", on x_1 {_f(c['probes']['x1'])}; layer 1 on O {_f(p['l1_o'])}" if cfg.layers == 2 else "")
              + (f", on the prompt {_f(p['l1_prompt'])}; layer 2 on the prompt {_f(p['l2_prompt'])}"
                 if cfg.context == "full" else "")
              + (f"; the feedback head on the keyed step {_f(p['fb_keyed'])}" if p.get("fb_keyed") is not None else "")
              + (f"; the head start {h:.3f}: open over the visited {_f(p['acc_open_visited'])} with, "
                 f"{_f(c_off['pooled']['acc_open_visited'])} without; layer 1 on O {_f(p['l1_o'])} / "
                 f"{_f(c_off['pooled']['l1_o'])}; the probe on x_1 {_f(c['probes']['x1'])} / "
                 f"{_f(c_off['probes']['x1'])}" if c_off is not None else ""),
              flush=True)

    loader = DataLoader(LockStream(cfg.seed, cfg.batch_size, step, edges, nt, listing=True), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses, accs, opens, times, grads, since = [], [], [], [], [], []
    heads.train()
    total = cfg.bench_steps if bench else cfg.steps
    if cfg.head_start and step == 0 and not bench:
        check(0)
    while step < total:
        t0 = time.time()
        bt = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        heads.o_bias = head_start_at(cfg, step)
        r = forward(model, heads, bt, n, isolate, nt, amp, edges)
        lo = open_logits(heads, r["x2"], E_nodes)
        loss = open_loss(lo, bt, r["labelled"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads.append([float(m[li].weight.grad.norm()) if m[li].weight.grad is not None else 0.0
                      for li in range(cfg.layers) for m in (heads.b_q, heads.b_k)])
        since.append(grads[-1])
        torch.nn.utils.clip_grad_norm_(heads.parameters(), cfg.grad_clip)
        opt.step()
        step += 1
        lab = r["labelled"]
        losses.append(loss.item())
        accs.append(_rate((r["choice"] == bt["istar"])[lab]) or 0.0)
        opens.append(_rate((lo.argmax(-1) == gold_of(bt))[lab]) or 0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if bench:
            continue
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": statistics.mean(losses), "train/acc4": statistics.mean(accs),
                 "train/acc_open": statistics.mean(opens), "lr": lr_at(step - 1, cfg),
                 "time/step_ms": 1000 * statistics.median(times),
                 **{f"grad/{nm}{li + 1}": statistics.mean(x[2 * li + c] for x in grads)
                    for li in range(cfg.layers) for c, nm in enumerate(("q", "k"))}})
            losses, accs, opens, times, grads = [], [], [], [], []
        if is_check(cfg, step):
            check(step)
        if step % cfg.ckpt_interval == 0:
            save()
        if after_step is not None:
            after_step(step, model, heads)
        if stop_after is not None and step >= stop_after and step < total:
            save()
            return {"interrupted_at": step}
    if bench:
        half = times[len(times) // 2:]
        ms = 1000 * statistics.median(half)
        print(f"bench: {step} steps, arm {cfg.arm}, median step {ms:.1f} ms over the last {len(half)}", flush=True)
        return {"step_ms": ms}
    save()
    heads.o_bias = 0.0                                                      # E5: scored with the head start removed
    s = score(model, heads, cfg.score_seed, cfg.score_samples, edges, nt, n, isolate, amp, cfg.eval_bs, True, E_nodes)
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    with open(os.path.join(cfg.run_dir, "config.json")) as f:
        wf = json.load(f).get("wf_scale")
    checks = [r for r in rows if "check" in r]
    fm, fa = first_at(checks, "exit_mass", MASS_LINE), first_at(checks, "acc4", ACC4_LINE)
    fo = first_at(checks, "acc_open", FIRST_LINE)
    pred2 = None if fa is None else (fm is not None and fm <= fa)
    res = {"run": cfg.run_name, "kind": "lock_open", "arm": cfg.arm, "attn": cfg.attn, "layers": cfg.layers,
           "context": cfg.context, "head_start": cfg.head_start,
           "head_start_reading": head_start_reading(rows) if cfg.head_start else None,
           "seed": cfg.seed, "walker": cfg.walker, "walker_step": wstep, "status": "completed", "end_step": step,
           "num_params": num_params, "n_max": n, "wf_init": cfg.wf_init, "wf_scale": wf,
           "first_mass_at": fm, "first_acc4_at": fa, "prediction2": pred2, "first_open_at": fo,
           "early_checks": cfg.early_checks,
           "collapse": collapse_measures(rows, 1),
           "stalled": stalled(s["pooled"]), "last_check_probes": checks[-1]["check"].get("probes") if checks else None,
           "score": s, **run_case(cfg.arm, s)}
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the report

def print_run(r: dict) -> None:
    s = r["score"]
    p = s["pooled"]
    over = "visited" if r["arm"] == "main" else "all"
    full = r.get("context", "lock") == "full"
    stage = ("E5, two layers, the full context, the head start" if r.get("head_start") else
             "E4, two layers, the full context" if full else ("E3, two layers" if r.get("layers", 1) == 2 else "E2"))
    print(f"## {r['run']} (stage {stage}, open vocabulary; arm {r['arm']}, attention {r['attn']}, seed {r['seed']}; walker "
          f"{r['walker']} at step {r['walker_step']}; step {r['end_step']}; {r['num_params']:,} trainable parameters; "
          f"split eval seed {s['seed']}, {s['samples']} per w; over the {over} samples)\n")
    print(f"| w | n | visit rate | over the sweep (open) | within four | invalid | consistency over valid, median | "
          f"all valid agree | drawn: open | within four | off-list | exit mass | loss (ln 2048 {LN_V:.2f}, ln 4 "
          f"{LN_4:.2f}) | end to end | ceiling |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for w, d in list(s["by_w"].items()) + [("all", p)]:
        print(f"| {w} | {d['n']} | {_f(d['visit_rate'])} | {_f(d.get('sweep'))} | {_f(d.get('sweep4'))} | "
              f"{_f(d.get('invalid'))} | {_f(d.get('consistency_valid_median'))} | {_f(d.get('consistency_valid_full'))} | "
              f"{_f(d['acc_open'])} | {_f(d['acc4'])} | {_f(d['offlist'])} | {_f(d['exit_mass'])} | {_f(d['loss'])} | "
              f"{_f(d.get('end_to_end'))} | {_f(d.get('ceiling'))} |")
    print()
    m = s.get("mech")
    if m:
        d = m["decomposition"]
        print(f"- the mechanism (over the sweep): rank of the correct exit {lm._qs(m['rank'], 0)}, full-vocabulary "
              f"top-1 {_f(m['top1'])}; z correct {lm._qs(m['z_correct'])}, z wrong exits {lm._qs(m['z_wrong'])}, z walk "
              f"and query {lm._qs(m['z_walk'])}, z other graph nodes {lm._qs(m['z_other'])}; the correct exit from its "
              f"own e {_f(d['c_correct_e'], 2)}, a wrong exit from its own e {_f(d['w_own_e'], 2)} (below 0 in "
              f"{_f(d['w_own_e_negative'])}); **{m['reading']}**")
        if "c_prompt" in d:
            print(f"- the prompt's part of the score (z units): the correct exit {_f(d['c_prompt'], 2)}, a wrong exit "
                  f"{_f(d['w_prompt'], 2)}")
        if "c_layer2" in d:
            print(f"- each layer's part of the score (z units): the correct exit, layer 1 {_f(d['c_layer1'], 2)}, layer 2 "
                  f"{_f(d['c_layer2'], 2)}; a wrong exit, layer 1 {_f(d['w_layer1'], 2)}, layer 2 {_f(d['w_layer2'], 2)}")
    print(f"- the attention, on the correct entry: K {_f(p['l2_k'])}, > {_f(p['l2_arrow'])}, e {_f(p['l2_e'])}; the "
          f"other entries {_f(p['l2_other'])} (K {_f(p['l2_other_k'])}, > {_f(p['l2_other_arrow'])}, e "
          f"{_f(p['l2_other_e'])}); \"lock:\" {_f(p['l2_header'])}; entropy {_f(p['ent_2'])}"
          + ("" if full else f" (uniform {_f(math.log(13))})") + f", logit scale {_f(p['scale_2'])}")
    if full:
        print(f"- layer 2 on the prompt {_f(p.get('l2_prompt'))}: on the correct exit's tokens there "
              f"{_f(p.get('l2_prompt_correct'))}, on the other exits' {_f(p.get('l2_prompt_other'))}; on O "
              f"{_f(p.get('l2_o'))}")
    if r.get("layers", 1) == 2:
        print(f"- layer 1 (query from e_D): on O {_f(p['l1_o'])}, on \"lock:\" {_f(p['l1_header'])}"
              + (f", on the lock {_f(p.get('l1_lock'))}, on the prompt {_f(p.get('l1_prompt'))}" if full else "")
              + f"; entropy {_f(p['ent_1'])}" + ("" if full else f" (uniform {_f(math.log(14))})"))
        print("- the swap test (exact donors: the same sample, another key; the drawn mapping): " + "; ".join(
            f"donor's o' in {nm.replace('layer', 'layer ')}{' only' if nm != 'both' else ' layers'}: follows the donor "
            f"{_f(p.get(f'swap_{nm}_follow'))}, unchanged {_f(p.get(f'swap_{nm}_same'))}" for nm in SWAPS))
    if p.get("fb_keyed") is not None:
        print(f"- the feedback head on the keyed step: {_f(p['fb_keyed'])}; by key " + ", ".join(
            f"K{k + 1} {_f(p.get(f'fb_keyed_k{k}'))}" for k in range(EXITS)))
    if r.get("wf_scale"):
        w = r["wf_scale"]
        print(f"- W_f at o's scale (the step-0 batch): factor {w['factor']:.3f}; rms(o) {w['rms_o']:.4f}, the update's "
              f"rms {w['rms_update_before']:.4f} before and {w['rms_update_after']:.4f} after")
    c = r.get("collapse") or {}
    print(f"- through step 1000: the lowest entropy {_f(c.get('min_entropy'))}, the lowest gradient norm on W_q "
          f"{_e(c.get('min_grad_q'))}; the probe for K on o' first above 0.9 at {c.get('first_probe_above') or 'none'}")
    lc = r.get("last_check_probes") or {}
    print(f"- the probes at the last check: K on o' {_f(lc.get('o2'))}, on f {_f(lc.get('f'))}"
          + (f", on x_1 {_f(lc.get('x1'))}" if r.get("layers", 1) == 2 else ""))
    print(f"- the first check at or above {FIRST_LINE} (open vocabulary, the drawn mapping): {r.get('first_open_at') or 'none'}")
    pred2 = {None: "within four never reached 0.5", True: "met", False: "not met"}[r["prediction2"]]
    print(f"- the first check with exit mass >= {MASS_LINE}: {r['first_mass_at'] or 'none'}; with within-four "
          f"accuracy >= {ACC4_LINE}: {r['first_acc4_at'] or 'none'} (prediction 2: {pred2})")
    print(f"- found the candidates but never used the key (exit mass >= {STALL_MASS}, the loss within {STALL_TOL} of "
          f"ln 4): {'yes' if r['stalled'] else 'no'}")
    hs = r.get("head_start_reading")
    if hs:
        print(f"- the head start (accuracy over the visited samples, line {HS_LINE}): first at the line with it "
              f"{hs['first_with'] or 'none'}, without it {hs['first_without'] or 'none'}; at step {HEAD_END} "
              f"{_f(hs['at_end'])}; **{hs['reading']}**")
    print(f"- the run ({r['criterion']}): **{r['case']}**\n")


def print_checks(run_dir: str) -> None:
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    train_rows = {row["step"]: row for row in rows if "train/loss" in row}
    two = any("x1" in (row["check"].get("probes") or {}) for row in rows if "check" in row)
    full = any((row["check"]["pooled"].get("l2_prompt_correct") is not None) for row in rows if "check" in row)
    fb = any((row["check"]["pooled"].get("fb_keyed") is not None) for row in rows if "check" in row)
    print(f"### {os.path.basename(run_dir.rstrip('/'))}: each check (split eval seed {EVAL_SEED}, the drawn mapping; "
          f"the loss against ln 2048 {LN_V:.3f} and ln 4 {LN_4:.3f})\n")
    print("| step | loss | exit mass | within four | open | off-list | z correct | z wrong | top-1 (all) | correct from "
          "its e | wrong from its e | on the correct e | entropy | logit scale | grad W_q | grad W_k | probe o' | probe f |"
          + (" layer 1 on O | layer 1 entropy | layer 2 on K / > / e (correct entry) | grad W_q1 | grad W_q2 | probe x_1 |"
             if two else "")
          + (" layer 1 on the lock / the prompt | layer 2 on the prompt / its correct-exit tokens / other exits' |"
             if full else "")
          + (" feedback on the keyed step: K1 / K2 / K3 / K4 |" if fb else ""))
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" * 6 if two else "")
          + ("---|---|" if full else "") + ("---|" if fb else ""))
    for row in rows:
        if "check" not in row:
            continue
        p, m = row["check"]["pooled"], row["check"].get("mech") or {}
        d = m.get("decomposition") or {}
        g = train_rows.get(row["step"], {})
        pr = row["check"].get("probes") or {}
        print(f"| {row['step']} | {_f(p['loss'])} | {_f(p['exit_mass'])} | {_f(p['acc4'])} | {_f(p['acc_open'])} | "
              f"{_f(p['offlist'])} | {_f((m.get('z_correct') or [None] * 3)[1], 2)} | "
              f"{_f((m.get('z_wrong') or [None] * 3)[1], 2)} | {_f(m.get('top1'))} | {_f(d.get('c_correct_e'), 2)} | "
              f"{_f(d.get('w_own_e'), 2)} | {_f(p['l2_e'])} | {_f(p['ent_2'])} | {_f(p['scale_2'])} | "
              f"{_e(g.get('grad/q1'))} | {_e(g.get('grad/k1'))} | {_f(pr.get('o2'))} | {_f(pr.get('f'))} |"
              + (f" {_f(p.get('l1_o'))} | {_f(p.get('ent_1'))} | {_f(p['l2_k'])} / {_f(p['l2_arrow'])} / {_f(p['l2_e'])} | "
                 f"{_e((row['check'].get('grads') or {}).get('q1'))} | {_e((row['check'].get('grads') or {}).get('q2'))} | "
                 f"{_f(pr.get('x1'))} |" if two else "")
              + (f" {_f(p.get('l1_lock'))} / {_f(p.get('l1_prompt'))} | {_f(p.get('l2_prompt'))} / "
                 f"{_f(p.get('l2_prompt_correct'))} / {_f(p.get('l2_prompt_other'))} |" if full else "")
              + (" " + " / ".join(_f(p.get(f"fb_keyed_k{k}")) for k in range(EXITS)) + " |" if fb else ""))
    print()
    dual = [row for row in rows if row.get("check_off")]
    if dual:
        print(f"### {os.path.basename(run_dir.rstrip('/'))}: the checks through step {HEAD_END} scored with the head "
              f"start at its current value and with it removed (from step {HEAD_END} on, one scoring: the table "
              f"above)\n")
        print("| step | head start | open over the visited: with / without | layer 1 on O: with / without | the probe "
              "for K on x_1: with / without |")
        print("|---|---|---|---|---|")
        for row in dual:
            a, b = row["check"], row["check_off"]
            print(f"| {row['step']} | {row['head_start']:.3f} | {_f(a['pooled'].get('acc_open_visited'))} / "
                  f"{_f(b['pooled'].get('acc_open_visited'))} | {_f(a['pooled'].get('l1_o'))} / "
                  f"{_f(b['pooled'].get('l1_o'))} | {_f((a.get('probes') or {}).get('x1'))} / "
                  f"{_f((b.get('probes') or {}).get('x1'))} |")
        print()


def group_of(r: dict) -> str:
    """The report's group: the attention type (E2), with ", two layers" for E3, ", two layers, the full context" for
    E4."""
    return (r.get("attn", "dot") + (", two layers" if r.get("layers", 1) == 2 else "")
            + (", the full context" if r.get("context", "lock") == "full" else "")
            + (", the head start" if r.get("head_start") else ""))


def compare(runs: list, baseline: list = None) -> dict:
    """Per group (attention type and number of layers): the oracle's precondition (3 of 3) and main's verdict (>=
    SEEDS_NEEDED of 3), read only if the precondition holds; prediction 1 (E2) / 4 (E3) over the passing runs
    (positive retrieval or hybrid), E2's prediction 2 over the runs; for E3, the swap lines over the passing runs and
    prediction 3 (each passing run's first check at or above FIRST_LINE later than its baseline's: the baseline run
    of the same arm, attention and seed in another group, E2 for E3, E3 for E4); for E4, prediction 4's lock line
    (layer 2's mass on the lock's correct e >= LOCK_E_LINE and above its mass on the exits' tokens in the prompt)."""
    base = {}
    for b in baseline or []:
        base.setdefault(group_of(b), {})[(b["arm"], b.get("attn", "dot"), b["seed"])] = b
    out = {}
    for key in sorted({group_of(r) for r in runs}):
        rs = [r for r in runs if group_of(r) == key]
        arms = {a: {r["seed"]: r for r in rs if r["arm"] == a} for a in ARMS}
        orc = arms["oracle"]
        o_passed = sum(r["case"] == "pass" for r in orc.values())
        oracle = "fails" if o_passed < len(orc) else ("holds" if len(orc) >= 3 else "incomplete")
        passed, verdict = _verdict({s: r["case"] for s, r in arms["main"].items()})
        passing = [r for r in rs if r["case"] == "pass"]
        retr = sum((r["score"].get("mech") or {}).get("reading") in ("positive retrieval", "hybrid") for r in passing)
        c = {"oracle_passed": o_passed, "oracle_runs": len(orc), "oracle": oracle, "main_passed": passed,
             "main_runs": len(arms["main"]), "verdict": verdict,
             "reading": {"holds": verdict, "fails": "not read", "incomplete": "pending"}[oracle],
             "passing": len(passing), "passing_retrieval": retr,
             "pred2_met": sum(r.get("prediction2") is True for r in rs),
             "pred2_not_met": sum(r.get("prediction2") is False for r in rs),
             "pred2_na": sum(r.get("prediction2") is None for r in rs),
             "stalled": sorted(r["run"] for r in rs if r.get("stalled")), "layers": rs[0].get("layers", 1)}
        if c["layers"] == 2:
            sp = lambda r, k: (r["score"]["pooled"].get(k) or 0)  # noqa: E731
            c["swap1_follow"] = sum(sp(r, "swap_layer1_follow") >= SWAP_LINE - EPS for r in passing)
            c["swap2_same"] = sum(sp(r, "swap_layer2_same") >= SWAP_LINE - EPS for r in passing)
            later = {}
            for r in passing:
                b = next((g[(r["arm"], r.get("attn", "dot"), r["seed"])] for gk, g in base.items()
                          if gk != key and (r["arm"], r.get("attn", "dot"), r["seed"]) in g), None)
                if b is not None:
                    e3, e2 = r.get("first_open_at"), b.get("first_open_at")
                    later[r["run"]] = {"e3": e3, "e2": e2, "later": e3 is not None and e2 is not None and e3 > e2}
            c["first_vs_e2"] = later
            c["pred3_met"] = sum(v["later"] for v in later.values())
            c["context"] = rs[0].get("context", "lock")
            if c["context"] == "full":
                def lock_e(r):
                    q = r["score"]["pooled"]
                    e, pc, po = q.get("l2_e") or 0, q.get("l2_prompt_correct") or 0, q.get("l2_prompt_other") or 0
                    return e >= LOCK_E_LINE - EPS and e > pc + po
                c["lock_e"] = sum(lock_e(r) for r in passing)
            c["head_start"] = bool(rs[0].get("head_start"))
            if c["head_start"]:
                def e5(r):
                    q = r["score"]["pooled"]
                    return {"l1_o": (q.get("l1_o") or 0) >= E5_L1_O - EPS, "lock_e": (q.get("l2_e") or 0) >= E5_LOCK_E - EPS,
                            "swap1": (q.get("swap_layer1_follow") or 0) >= SWAP_LINE - EPS,
                            "swap2": (q.get("swap_layer2_same") or 0) >= SWAP_LINE - EPS}
                c["e5"] = {k: sum(e5(r)[k] for r in passing) for k in ("l1_o", "lock_e", "swap1", "swap2")}
                c["e5"]["all"] = sum(all(e5(r).values()) for r in passing)
                c["head_start_readings"] = {r["run"]: (r.get("head_start_reading") or {}).get("reading") for r in rs}
        out[key] = c
    return out


def first_open_from(run_dir: str):
    """A run's first check at or above FIRST_LINE (open vocabulary), from its metrics (E2's results predate the
    field)."""
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        checks = [r for r in (json.loads(line) for line in f) if "check" in r]
    return first_at(checks, "acc_open", FIRST_LINE)


def load_results(run_dirs: list) -> list:
    runs = []
    for d in run_dirs or []:
        path = os.path.join(d, "result.json")
        if not os.path.exists(path):
            print(f"{d}: no result.json\n")
            continue
        with open(path) as f:
            r = json.load(f)
        if r.get("kind") != "lock_open":                  # e.g. lock_keys' output matched by a run glob
            print(f"{d}: not a lock_open run (kind {r.get('kind')!r}); skipped\n")
            continue
        if r.get("first_open_at") is None:
            r["first_open_at"] = first_open_from(d)
        runs.append(r)
    return runs


def report(run_dirs: list, baseline_dirs: list = None) -> dict:
    runs = load_results(run_dirs)
    runs.sort(key=lambda r: (r.get("layers", 1), CONTEXTS.index(r.get("context", "lock")), r.get("head_start", 0),
                             ATTNS.index(r.get("attn", "dot")), ARMS.index(r["arm"]), r["seed"]))
    for r in runs:
        print_run(r)
    c = compare(runs, load_results(baseline_dirs) if baseline_dirs else None)
    for key, v in c.items():
        line = (f"**{key}: the oracle (>= {ORACLE_LINE} in 3 of 3): {v['oracle']}** ({v['oracle_passed']} of "
                f"{v['oracle_runs']}); **main: passes in {v['main_passed']} of {v['main_runs']} ({v['verdict']}); read: "
                f"{v['reading']}**. ")
        if v.get("head_start"):
            e = v["e5"]
            line += (f"Prediction 3, over the {v['passing']} passing runs (at the end, the head start gone): layer 1 on "
                     f"O >= {E5_L1_O} in {e['l1_o']}; layer 2 on the lock's correct e >= {E5_LOCK_E} in {e['lock_e']}; "
                     f"the layer-1 swap followed >= {SWAP_LINE} in {e['swap1']}; the layer-2 swap unchanged >= "
                     f"{SWAP_LINE} in {e['swap2']}; all four in {e['all']}. Positive retrieval or hybrid in "
                     f"{v['passing_retrieval']}. The head start's readings: "
                     + "; ".join(f"{k} {x}" for k, x in v["head_start_readings"].items()) + ". ")
        elif v["layers"] == 1:
            line += (f"Prediction 1: positive retrieval or hybrid in {v['passing_retrieval']} of {v['passing']} passing "
                     f"runs. Prediction 2: met in {v['pred2_met']}, not met in {v['pred2_not_met']}, within four never "
                     f"at 0.5 in {v['pred2_na']}. ")
        else:
            pairs = ", ".join(f"{k} {x['e3'] or 'none'} vs {x['e2'] or 'none'}" for k, x in v["first_vs_e2"].items())
            prev = "E3's" if v.get("context") == "full" else "E2's"
            line += (f"Prediction 3 (the first check at or above {FIRST_LINE} later than {prev}, same arm and seed): "
                     f"{v['pred3_met']} of {len(v['first_vs_e2'])} passing runs with a baseline ({pairs or 'no baseline'}). "
                     f"Prediction 4, over the {v['passing']} passing runs: positive retrieval or hybrid in "
                     f"{v['passing_retrieval']}; the layer-1 swap followed >= {SWAP_LINE} in {v['swap1_follow']}; the "
                     f"layer-2 swap unchanged >= {SWAP_LINE} in {v['swap2_same']}"
                     + (f"; layer 2 mostly on the lock's correct e (>= {LOCK_E_LINE}, above the prompt's exit tokens) in "
                        f"{v['lock_e']}" if v.get("context") == "full" else "") + ". ")
        line += f"Found the candidates, never used the key: {', '.join(v['stalled']) or 'none'}"
        print(line)
    return c


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--checks", nargs="+", default=None)
    p.add_argument("--baseline", nargs="+", default=None)
    for f in dataclasses.fields(LockOpenConfig):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report or a.checks:
        if a.report:
            report(a.report, a.baseline)
        for d in a.checks or []:
            print_checks(d)
        return
    train(LockOpenConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(LockOpenConfig)}))


if __name__ == "__main__":
    sys.exit(main())
