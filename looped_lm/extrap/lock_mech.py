"""Stage E, a mechanism check (no training): did the passing models read the lock by different algorithms?
Main s0 puts 0.946 of its attention on the correct exit's token, main s2 0.004 there and 0.764 on the other
three exits. The hypothesis: s0 retrieves the correct exit, s2 suppresses the wrong ones.

    python -m looped_lm.extrap.lock_mech --runs RUN_DIR [RUN_DIR ...] --out OUT_DIR
    python -m looped_lm.extrap.lock_mech --report OUT_DIR

Fallback (i)'s one-layer block (x = e_D + sum_j a_j W_v norm(s_j)) or the two-layer block (stage E3: x = e_D + the
two layers' sums), the decision (W_o norm(x)) . E(n) / sqrt(W). With two layers each position's terms are summed over
the layers, and each layer's total part is reported alongside (c_layer1, c_layer2, w_...). On the held-out set (split eval seed 90123, 2,000 per w), over the full 24-mapping sweep (o', the lock's
states and the attention as in the trained model; the lock rebuilt under each mapping with the sample's own listing
order), each (sample, mapping) is a unit, over the labelled samples (main: visited; the oracle: all):
1. The decision vector scored against every node name (NODE_POOL of them), as the exits are scored.
2. The nodes grouped per unit: the correct exit (the one whose key under the mapping is k*), the three wrong exits,
   the walk and query nodes (x, a1, b_1 ... b_w), the other nodes in the sample's tokens, the absent nodes.
3. Per run: the correct exit's rank among all node names (1 the highest; median and quartiles); full-vocabulary
   top-1 (the correct exit the single highest); per unit, each group's mean z-score against the absent nodes'
   scores (mean and std over the absent nodes), its median and quartiles. The accuracy over the sweep (the argmax
   over the four exits), a check against lock_use's report.
4. The decomposition: norm(x) = g * x / r with r = sqrt(mean(x^2) + eps) one scalar per unit, so a node's score is
   exactly sum_t (W_o (g * c_t) / r) . E(n) / sqrt(W) over the terms c_t: the residual e_D, and a_j W_v norm(s_j) for
   each position j (O, which a one-layer block never attends; "lock:"; slot s's K, > and e). In z units (each term
   minus its mean over the absent nodes, over the absent nodes' std) the terms sum to the candidate's z. Averaged by
   role: the correct exit's score from the correct entry's K, >, e, the wrong entries' K, >, e, "lock:", O and the
   residual; a wrong exit's score from its own entry's K, >, e, the correct entry's, the other two wrong entries',
   "lock:", O and the residual (averaged over the three wrong exits). With the attention mass on each group, and
   how often a wrong exit's own e token lowers that exit's score (its term below 0).

The readings, set before results (on the medians over units):
- positive retrieval: the correct exit's z >= 3 and full-vocabulary top-1 >= 0.5;
- elimination: the wrong exits' z <= -3 and |the correct exit's z| < 1;
- hybrid: positive retrieval's two conditions and the wrong exits' z <= -3 (both readings' conditions on the
  correct exit can't hold at once, so "both" is read as retrieval plus the suppression of the wrong exits);
- neither: otherwise.
The predictions: main s0 and oracle s1 positive retrieval; main s2 and oracles s0 and s2 elimination; main s1
(at chance) neither.
"""
import argparse
import json
import math
import os
import sys

import torch

from ..dataset_generation.vocab import NODE_POOL
from .data import isolation
from .exclusion import load_walker
from .lock_use import LOCK, SCORE_SEED, forward, lock_of, new_heads
from .retention import MAPPINGS
from .retention_data import DEPTHS, EXITS, FIRST_NODE, lock_set

GROUPS = ("correct", "wrong", "walk", "other", "absent")
TOKENS = ("K", ">", "e")
Z_LINE, TOP1_LINE, Z_FLAT = 3.0, 0.5, 1.0
PREDICTED = {("main", 0): "positive retrieval", ("main", 2): "elimination", ("main", 1): "neither",
             ("oracle", 0): "elimination", ("oracle", 1): "positive retrieval", ("oracle", 2): "elimination"}
# the decomposition's terms, in order: the residual e_D, then the block's positions (O, "lock:", slot s's K, >, e)
RESIDUAL, O_POS, HEADER = 0, 1, 2


def node_embeddings(model) -> torch.Tensor:
    """[NODE_POOL, W]: the walker's frozen embeddings of every node name."""
    return model.embed.weight.detach().float()[FIRST_NODE:FIRST_NODE + NODE_POOL]


def terms_of(heads, o2: torch.Tensor, lock: torch.Tensor, prompt: torch.Tensor = None,
             prompt_valid: torch.Tensor = None) -> tuple:
    """(the terms [B, 2 + LOCK (+ 1), W]: (W_o (g * c_t)) / r for the residual e_D, O, "lock:", the lock's tokens and
    (stage E4, prompt [B, P, W] given) the prompt's positions summed into one term (each position's terms summed over
    the layers), summing to the decision vector W_o norm(x); the last layer's attention [B, 1 + LOCK (+ P)]; x [B, W];
    per layer its total term [B, layers, W])."""
    x, attn, _ = heads.block(o2, lock, prompt=prompt, prompt_valid=prompt_valid)
    s_all = torch.cat([o2.float()[:, None], lock.float()] + ([] if prompt is None else [prompt.float()]), 1)
    per = [a[..., None] * heads.b_v[li](heads.n_s[li](s_all)) for li, a in enumerate(attn)]   # [B, 1 + LOCK (+ P), W]
    rinv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + heads.o_norm.eps)  # [B, 1]
    g = heads.o_norm.weight.float()
    proj = lambda c: heads.w_o(c * g) * rinv[..., None] if c.dim() == 3 else heads.w_o(c * g) * rinv  # noqa: E731
    tot = sum(per)
    parts = [heads.e_d.float().expand(len(x), -1)[:, None], tot[:, :1 + LOCK]]
    if prompt is not None:
        parts.append(tot[:, 1 + LOCK:].sum(1, keepdim=True))
    c = torch.cat(parts, 1)
    return proj(c), attn[-1], x, proj(torch.stack([p.sum(1) for p in per], 1))


def node_masks(bt: dict) -> tuple:
    """([B, NODE_POOL] masks: in the sample's tokens, the walk and query nodes (x, a1, b_1 ... b_w))."""
    B = len(bt["tok"])
    dev = bt["tok"].device
    tok = bt["tok"] - FIRST_NODE
    ok = (tok >= 0) & (tok < NODE_POOL)
    in_tok = torch.zeros(B, NODE_POOL, dtype=torch.bool, device=dev)
    in_tok.scatter_(1, tok.clamp(0, NODE_POOL - 1), ok)
    walk = torch.zeros_like(in_tok)
    nodes = torch.cat([bt["x"][:, None], bt["a1"][:, None], bt["b"]], 1) - FIRST_NODE
    walk.scatter_(1, nodes.clamp(0, NODE_POOL - 1), nodes >= 0)
    return in_tok, walk


def unit_stats(scores: torch.Tensor, exits: torch.Tensor, cstar: torch.Tensor, in_tok: torch.Tensor,
               walk: torch.Tensor) -> dict:
    """Per unit, from the scores [B, NODE_POOL] of every node name: the absent nodes' mean and std, the correct
    exit's rank, top-1, and each group's mean z."""
    B = len(scores)
    i = torch.arange(B, device=scores.device)
    ex = exits - FIRST_NODE                                                       # [B, 4]
    is_exit = torch.zeros_like(in_tok)
    is_exit.scatter_(1, ex, True)
    absent = ~in_tok
    other = in_tok & ~is_exit & ~walk
    na = absent.sum(-1)
    mu = (scores * absent).sum(-1) / na
    sd = (((scores - mu[:, None]) * absent).square().sum(-1) / na).sqrt()
    z = (scores - mu[:, None]) / sd[:, None]
    sc = scores[i, ex[i, cstar]]
    zx = z.gather(1, ex)                                                          # [B, 4]
    wrong = torch.ones_like(zx, dtype=torch.bool)
    wrong[i, cstar] = False
    gmean = lambda m: (z * m).sum(-1) / m.sum(-1).clamp(min=1)                    # noqa: E731
    return {"mu": mu, "sd": sd, "rank": (scores > sc[:, None]).sum(-1) + 1,
            "z_correct": zx[i, cstar], "z_wrong": (zx * wrong).sum(-1) / (EXITS - 1),
            "z_walk": gmean(walk & ~is_exit), "z_other": gmean(other)}


def roles(contrib_z: torch.Tensor, a: torch.Tensor, listing: torch.Tensor, cstar: torch.Tensor) -> dict:
    """Per unit, the decomposition by role (module docstring, 4): contrib_z [B, 2 + LOCK (+ 1), 4 candidates] (z
    units; the last term the prompt's, stage E4), a [B, 1 + LOCK (+ P)]. Returns {name: [B]}: the correct exit's
    terms; the wrong exits' (the mean over the three); the attention mass on each group (for the wrong exits' own
    entry: the mean over the three)."""
    B = len(a)
    i = torch.arange(B, device=a.device)
    ent = contrib_z[:, 3:2 + LOCK].reshape(B, EXITS, 3, EXITS)                   # [B, slot, token, candidate]
    am = a[:, 2:1 + LOCK].reshape(B, EXITS, 3)                                    # [B, slot, token]
    slot_of = listing.argsort(1)                                                  # [B, candidate] -> slot
    sstar = slot_of[i, cstar]
    own = torch.stack([ent[i, slot_of[:, c], :, c] for c in range(EXITS)], 1)    # [B, candidate, token]
    corr = torch.stack([ent[i, sstar, :, c] for c in range(EXITS)], 1)
    alle = ent.sum(1).transpose(1, 2)                                             # [B, candidate, token]
    a_own = torch.stack([am[i, slot_of[:, c]] for c in range(EXITS)], 1)          # [B, candidate, token]
    wrong = torch.ones(B, EXITS, dtype=torch.bool, device=a.device)
    wrong[i, cstar] = False
    def wmean(t):                                                                 # [B, candidate, ...] -> [B, ...]
        return (t * wrong.view(B, EXITS, *([1] * (t.dim() - 2)))).sum(1) / (EXITS - 1)
    r = {}
    for k, t in enumerate(TOKENS):
        r[f"c_correct_{t}"] = own[i, cstar, k]
        r[f"c_wrongents_{t}"] = alle[i, cstar, k] - own[i, cstar, k]
        r[f"w_own_{t}"] = wmean(own[..., k])
        r[f"w_correct_{t}"] = wmean(corr[..., k])
        r[f"w_otherwrong_{t}"] = wmean(alle[..., k] - own[..., k] - corr[..., k])
        r[f"a_correct_{t}"] = am[i, sstar, k]
        r[f"a_wrongents_{t}"] = am[:, :, k].sum(1) - am[i, sstar, k]
        r[f"a_ownwrong_{t}"] = wmean(a_own[..., k])
    for nm, pos in (("header", HEADER), ("o", O_POS), ("residual", RESIDUAL)):
        r[f"c_{nm}"] = contrib_z[i, pos, cstar]
        r[f"w_{nm}"] = wmean(contrib_z[:, pos])
    r["a_header"] = a[:, 1]
    if contrib_z.shape[1] > 2 + LOCK:                                             # the prompt's term (stage E4)
        r["c_prompt"] = contrib_z[i, 2 + LOCK, cstar]
        r["w_prompt"] = wmean(contrib_z[:, 2 + LOCK])
        r["a_prompt"] = a[:, 1 + LOCK:].sum(-1)
    r["w_own_e_negative"] = wmean((own[..., 2] < 0).float())
    return r


@torch.no_grad()
def mech_batch(model, heads, bt: dict, n: int, isolate, num_targets: int, amp: bool, edges: int, E_nodes,
               r: dict = None, sigmas: list = None) -> dict:
    """Per unit (the labelled samples x the 24 mappings) of one batch: unit_stats, roles, the sweep's hit. r: the
    batch's forward (else computed); sigmas: the mappings, each [B, 4] (else the 24; stage E2's checks: the drawn
    one)."""
    if r is None:
        r = forward(model, heads, bt, n, isolate, num_targets, amp, edges)
    lab = r["labelled"]
    in_tok, walk = node_masks(bt)
    absent = (~in_tok).float()
    e_bar = absent @ E_nodes / absent.sum(-1, keepdim=True)                       # [B, W]: the absent nodes' mean
    E_ex = E_nodes[bt["exits"] - FIRST_NODE]                                      # [B, 4, W]
    sq = math.sqrt(E_nodes.shape[1])
    out = []
    if sigmas is None:
        sigmas = [torch.tensor(m, device=lab.device).expand(len(lab), -1) for m in MAPPINGS]
    for sig in sigmas:
        cstar = (sig == bt["kstar"][:, None]).float().argmax(1)
        terms, a, x, lt = terms_of(heads, r["o2"], lock_of(r["table"], r["header"], sig, bt["listing"]), r.get("prompt"),
                                   r.get("prompt_valid"))
        q = terms.sum(1)
        scores = q @ E_nodes.T / sq                                               # [B, NODE_POOL]
        u = unit_stats(scores, bt["exits"], cstar, in_tok, walk)
        contrib = torch.einsum("btw,bcw->btc", terms, E_ex) / sq                  # [B, 2 + LOCK (+ 1), 4]
        base = torch.einsum("btw,bw->bt", terms, e_bar) / sq                      # [B, 2 + LOCK (+ 1)]
        cz = (contrib - base[..., None]) / u["sd"][:, None, None]
        lz = (torch.einsum("blw,bcw->blc", lt, E_ex) - torch.einsum("blw,bw->bl", lt, e_bar)[..., None]) / sq \
            / u["sd"][:, None, None]                                              # [B, layers, 4]: each layer's part
        i = torch.arange(len(cstar), device=cstar.device)
        wrong = torch.ones_like(lz[:, 0], dtype=torch.bool)
        wrong[i, cstar] = False
        layer_parts = {}
        for li in range(lz.shape[1]):
            layer_parts[f"c_layer{li + 1}"] = lz[i, li, cstar]
            layer_parts[f"w_layer{li + 1}"] = (lz[:, li] * wrong).sum(-1) / (EXITS - 1)
        row = {**u, **roles(cz, a, bt["listing"], cstar), **layer_parts,
               "hit": (scores.gather(1, bt["exits"] - FIRST_NODE).argmax(-1) == cstar).float()}
        out.append({k: v[lab].float().cpu() for k, v in row.items()})
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def _q(x: torch.Tensor) -> list:
    """[q1, median, q3]."""
    return [float(v) for v in torch.quantile(x.double(), torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))]


def reading(z_correct: float, z_wrong: float, top1: float) -> str:
    """The reading set before results, from the medians over units (module docstring)."""
    retrieval = z_correct >= Z_LINE and top1 >= TOP1_LINE
    suppress = z_wrong <= -Z_LINE
    if retrieval and suppress:
        return "hybrid"
    if retrieval:
        return "positive retrieval"
    if suppress and abs(z_correct) < Z_FLAT:
        return "elimination"
    return "neither"


def summarize(u: dict) -> dict:
    s = {"units": len(u["rank"]), "sweep_accuracy": float(u["hit"].mean()), "top1": float((u["rank"] == 1).float().mean()),
         "rank": _q(u["rank"].float())}
    for g in ("correct", "wrong", "walk", "other"):
        s[f"z_{g}"] = _q(u[f"z_{g}"])
    s["decomposition"] = {k: float(v.mean()) for k, v in u.items() if k[:2] in ("c_", "w_", "a_")}
    s["reading"] = reading(s["z_correct"][1], s["z_wrong"][1], s["top1"])
    return s


def run_one(run_dir: str, device, samples: int, seed: int, bs: int, sets: dict) -> dict:
    """One trained stage E run (its config.json and ckpt_latest.pt): summarize over the held-out set."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    lu, wstep = cfg.get("lock_open") or cfg["lock_use"], cfg["walker_step"]
    model, t, data, n, _ = load_walker(lu["walker"], device, wstep)
    heads = new_heads(model, lu["arm"], lu.get("layers", 2), lu.get("attn", "dot"), lu.get("context", "lock")).to(device)
    ck = torch.load(os.path.join(run_dir, "ckpt_latest.pt"), map_location=device, weights_only=False)
    heads.load_state_dict(ck["heads"])
    heads.eval()
    amp = device.type == "cuda"
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E_nodes = node_embeddings(model)
    parts = []
    for w in DEPTHS:
        key = (edges, nt, w)
        if key not in sets:
            sets[key] = lock_set(seed, w, samples, edges, nt, listing=True)
        batch = sets[key]
        for i in range(0, len(batch["tok"]), bs):
            bt = {k: v[i:i + bs].to(device) for k, v in batch.items()}
            parts.append(mech_batch(model, heads, bt, n, isolate, nt, amp, edges, E_nodes))
    u = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    s = summarize(u)
    pred = PREDICTED.get((lu["arm"], lu["seed"]))
    return {"run": os.path.basename(run_dir.rstrip("/")), "arm": lu["arm"], "seed": lu["seed"],
            "attn": lu.get("attn", "dot"), "step": ck.get("step"), "samples": samples, "score_seed": seed,
            **s, "predicted": pred, "prediction_met": None if pred is None else s["reading"] == pred}


def _f(x, k=3) -> str:
    return "–" if x is None else f"{x:.{k}f}"


def _qs(q: list, k=2) -> str:
    return f"{_f(q[1], k)} [{_f(q[0], k)}, {_f(q[2], k)}]"


def print_report(res: dict) -> None:
    runs = res["runs"]
    print(f"## Stage E, the mechanism check (split eval seed {res['score_seed']}, {res['samples']} per w, the "
          f"24-mapping sweep; units: labelled samples x mappings; z against the absent node names)\n")
    print("| run | units | sweep accuracy | rank of the correct exit (of 2048) | full-vocab top-1 | z correct | "
          "z wrong exits | z walk and query | z other graph nodes | reading | predicted |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        print(f"| {r['run']} | {r['units']} | {_f(r['sweep_accuracy'])} | {_qs(r['rank'], 0)} | {_f(r['top1'])} | "
              f"{_qs(r['z_correct'])} | {_qs(r['z_wrong'])} | {_qs(r['z_walk'])} | {_qs(r['z_other'])} | "
              f"**{r['reading']}** | {r['predicted'] or '–'} ({'met' if r['prediction_met'] else 'not met'}) |")
    print("\nmedian [q1, q3] over units. The decomposition, the mean over units in z units (the terms sum to the "
          "candidate's z); the attention mass on each group in parentheses:\n")
    print("| run | score | from: correct entry K / > / e | wrong entries K / > / e | lock: | O | residual e_D | sum |")
    print("|---|---|---|---|---|---|---|---|")
    for r in runs:
        d = r["decomposition"]
        tri = lambda p, a=None: " / ".join(  # noqa: E731
            _f(d[f"{p}_{t}"], 2) + (f" ({_f(d[f'{a}_{t}'], 3)})" if a else "") for t in TOKENS)
        c_sum = sum(d[f"c_{g}_{t}"] for g in ("correct", "wrongents") for t in TOKENS) + d["c_header"] + d["c_o"] + d["c_residual"] + d.get("c_prompt", 0.0)
        print(f"| {r['run']} | correct exit | {tri('c_correct', 'a_correct')} | {tri('c_wrongents', 'a_wrongents')} | "
              f"{_f(d['c_header'], 2)} ({_f(d['a_header'], 3)}) | {_f(d['c_o'], 2)} | {_f(d['c_residual'], 2)} | {_f(c_sum, 2)} |")
    print("\n| run | score | from: own entry K / > / e | correct entry K / > / e | the other two wrong entries K / > / e | "
          "lock: | O | residual e_D | sum | own e term < 0 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        d = r["decomposition"]
        tri = lambda p, a=None: " / ".join(  # noqa: E731
            _f(d[f"{p}_{t}"], 2) + (f" ({_f(d[f'{a}_{t}'], 3)})" if a else "") for t in TOKENS)
        w_sum = sum(d[f"w_{g}_{t}"] for g in ("own", "correct", "otherwrong") for t in TOKENS) + d["w_header"] + d["w_o"] + d["w_residual"] + d.get("w_prompt", 0.0)
        print(f"| {r['run']} | a wrong exit (mean of 3) | {tri('w_own', 'a_ownwrong')} | {tri('w_correct')} | "
              f"{tri('w_otherwrong')} | {_f(d['w_header'], 2)} | {_f(d['w_o'], 2)} | {_f(d['w_residual'], 2)} | "
              f"{_f(w_sum, 2)} | {_f(d['w_own_e_negative'])} |")
    print()


def evaluate(run_dirs: list, out_dir: str, device: str = "cuda", samples: int = 2000, seed: int = SCORE_SEED,
             bs: int = 256) -> dict:
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    sets = {}
    runs = []
    for d in run_dirs:
        print(f"{d} ...", flush=True)
        runs.append(run_one(d, dev, samples, seed, bs, sets))
    res = {"kind": "lock_mech", "samples": samples, "score_seed": seed, "runs": runs}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print_report(res)
    return res


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--out", default="")
    p.add_argument("--report", default="")
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=SCORE_SEED)
    p.add_argument("--eval_bs", type=int, default=256)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        with open(os.path.join(a.report, "result.json")) as f:
            print_report(json.load(f))
        return
    if not a.runs or not a.out:
        raise SystemExit("--runs and --out are required (or --report OUT_DIR)")
    evaluate(a.runs, a.out, a.device, a.samples, a.seed, a.eval_bs)


if __name__ == "__main__":
    sys.exit(main())
