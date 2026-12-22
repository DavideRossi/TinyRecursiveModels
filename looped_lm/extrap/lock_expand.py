"""Stage E4's diagnosis, 1: context expansion (no training). Does an established reader, trained in E3 on O and the
lock only, handle the prompt's positions as distractors? docs/Bounded_Latent_Reasoning_plan.md (stage E4, the
diagnosis) has the reading, set before results.

    python -m looped_lm.extrap.lock_expand --runs RUN_DIR [RUN_DIR ...] --out OUT_DIR
    python -m looped_lm.extrap.lock_expand --report OUT_DIR

Each E3 run's weights are loaded into the same heads with the full context (no new parameters). Both layers of the
block attend to O, the lock and a nested random subset of the prompt's positions (its iteration-1 core outputs, as in
stage E4): per sample, a permutation of the prompt's positions drawn once (EXPAND_SEED), the first k of it attended,
for k in SIZES (0: E3's computation exactly; all: E4's context). On the scoring set (split eval seed 90123, 2,000 per
w), over the labelled samples (main: visited; the oracle: all), per size: the open-vocabulary accuracy over the
24-mapping sweep (an off-list prediction a failure), layer 1's mass on O, on the lock and on the prompt, layer 2's on
the prompt, and the swap test with exact donors (lock_open's: the same sample with another key, SWAP_SEED; the
donor's o' in layer 1 only, then layer 2 only): how often the decision follows the donor's key and how often it is
unchanged. The walk and the donor's walk run once per batch; per size only the block is recomputed.

The reading, set before results: an established reader handles the distractors if, at the full prompt, the accuracy
over the sweep is >= 0.90 and the layer-1 swap is followed in >= 0.9.
"""
import argparse
import json
import os
import sys

import torch

from . import lock_mech as lm
from .data import isolation
from .exclusion import load_walker
from .lock_open import SWAP_SEED, donor_exit, donor_keys, open_logits, open_sweep, sweep_stats, swap_decisions
from .lock_use import LOCK, SCORE_SEED, forward, new_heads
from .retention import MAPPINGS
from .retention_data import DEPTHS, lock_set

SIZES = (0, 16, 64, 256, 495)
EXPAND_SEED = 777
ACC_LINE, SWAP_LINE = 0.90, 0.9
NM = len(MAPPINGS)
MEASURES = ("sweep", "l1_o", "l1_lock", "l1_prompt", "l2_prompt", "swap_layer1_follow", "swap_layer1_same",
            "swap_layer2_follow", "swap_layer2_same")


def nested_masks(B: int, P: int, sizes, gen: torch.Generator) -> dict:
    """{k: [B, P] bool}: per sample a random permutation of the P prompt positions, the first min(k, P) attended;
    nested (each size's positions include the smaller sizes')."""
    perm = torch.stack([torch.randperm(P, generator=gen) for _ in range(B)])          # [B, P]
    rank = perm.argsort(1)                                                            # position -> its place in perm
    return {k: rank < min(k, P) for k in sizes}


@torch.no_grad()
def measure_batch(model, heads, bt: dict, n: int, isolate, num_targets: int, amp: bool, edges: int, E_nodes,
                  sizes, gen_swap: torch.Generator, gen_mask: torch.Generator) -> dict:
    """{k: {measure: [B]}} and "labelled" [B] for one batch."""
    r = forward(model, heads, bt, n, isolate, num_targets, amp, edges)
    kd = donor_keys(bt["kstar"], gen_swap)
    rd = forward(model, heads, {**bt, "kstar": kd}, n, isolate, num_targets, amp, edges)
    follow = donor_exit(bt, kd)
    masks = nested_masks(len(bt["tok"]), r["prompt"].shape[1], sizes, gen_mask)
    out = {"labelled": r["labelled"].cpu(), "P": r["prompt"].shape[1]}
    for k, m in masks.items():
        m = m.to(r["o2"].device)
        rk = {**r, "prompt_valid": m}
        x2, attn, _ = heads.block(r["o2"], r["lock"], prompt=r["prompt"], prompt_valid=m)
        top = open_logits(heads, x2, E_nodes).argmax(-1)
        imp, _ = open_sweep(heads, rk, bt, E_nodes)
        hits = sweep_stats(imp, bt["kstar"])["hits"]
        sw = swap_decisions(heads, rk, rd["o2"], E_nodes)
        a1, a2 = attn[0], attn[-1]
        row = {"sweep": hits.float() / NM, "l1_o": a1[:, 0], "l1_lock": a1[:, 1:1 + LOCK].sum(-1),
               "l1_prompt": a1[:, 1 + LOCK:].sum(-1), "l2_prompt": a2[:, 1 + LOCK:].sum(-1)}
        for nm in ("layer1", "layer2"):
            row[f"swap_{nm}_follow"] = (sw[nm] == follow).float()
            row[f"swap_{nm}_same"] = (sw[nm] == top).float()
        out[k] = {key: v.float().cpu() for key, v in row.items()}
    return out


def reading(acc, follow) -> str:
    ok = acc is not None and follow is not None and acc >= ACC_LINE and follow >= SWAP_LINE
    return "handles the distractors" if ok else "doesn't handle the distractors"


def run_one(run_dir: str, device, samples: int, seed: int, bs: int, sets: dict, sizes=SIZES) -> dict:
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    lc, wstep = cfg.get("lock_open") or cfg["lock_use"], cfg["walker_step"]
    if lc.get("layers", 2) != 2 or lc.get("context", "lock") != "lock":
        raise ValueError(f"{run_dir}: context expansion takes an E3 run (two layers, the lock context)")
    model, t, data, n, _ = load_walker(lc["walker"], device, wstep)
    heads = new_heads(model, lc["arm"], 2, lc.get("attn", "dot"), "full").to(device)
    ck = torch.load(os.path.join(run_dir, "ckpt_latest.pt"), map_location=device, weights_only=False)
    heads.load_state_dict(ck["heads"])                                    # the same parameters as E3's heads
    heads.eval()
    amp = device.type == "cuda"
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E_nodes = lm.node_embeddings(model)
    gen_swap, gen_mask = torch.Generator().manual_seed(SWAP_SEED), torch.Generator().manual_seed(EXPAND_SEED)
    parts = []
    for w in DEPTHS:
        key = (edges, nt, w)
        if key not in sets:
            sets[key] = lock_set(seed, w, samples, edges, nt, listing=True)
        batch = sets[key]
        for i in range(0, len(batch["tok"]), bs):
            bt = {k: v[i:i + bs].to(device) for k, v in batch.items()}
            parts.append(measure_batch(model, heads, bt, n, isolate, nt, amp, edges, E_nodes, sizes, gen_swap,
                                       gen_mask))
    lab = torch.cat([p["labelled"] for p in parts])
    by_size = {}
    for k in sizes:
        by_size[str(k)] = {m: (float(torch.cat([p[k][m] for p in parts])[lab].mean()) if lab.any() else None)
                           for m in MEASURES}
    full = by_size[str(max(sizes))]
    return {"run": os.path.basename(run_dir.rstrip("/")), "arm": lc["arm"], "seed": lc["seed"], "step": ck.get("step"),
            "samples": samples, "score_seed": seed, "n_labelled": int(lab.sum()), "sizes": list(sizes),
            "prompt_len": parts[0]["P"], "by_size": by_size,
            "reading": reading(full["sweep"], full["swap_layer1_follow"])}


def _f(x, k=3) -> str:
    return "–" if x is None else f"{x:.{k}f}"


def print_report(res: dict) -> None:
    print(f"## Stage E4's diagnosis, 1: context expansion on the E3 checkpoints (no training; split eval seed "
          f"{res['score_seed']}, {res['samples']} per w, over the labelled samples; the prompt subset nested, seed "
          f"{EXPAND_SEED})\n")
    print("| run | prompt positions | over the sweep (open) | layer 1 on O / lock / prompt | layer 2 on the prompt | "
          "layer-1 swap: follows / unchanged | layer-2 swap: follows / unchanged |")
    print("|---|---|---|---|---|---|---|")
    for r in res["runs"]:
        for k in r["sizes"]:
            b = r["by_size"][str(k)]
            print(f"| {r['run']} | {k} | {_f(b['sweep'])} | {_f(b['l1_o'])} / {_f(b['l1_lock'])} / {_f(b['l1_prompt'])} | "
                  f"{_f(b['l2_prompt'])} | {_f(b['swap_layer1_follow'])} / {_f(b['swap_layer1_same'])} | "
                  f"{_f(b['swap_layer2_follow'])} / {_f(b['swap_layer2_same'])} |")
    print()
    n_ok = sum(r["reading"] == "handles the distractors" for r in res["runs"])
    for r in res["runs"]:
        print(f"- {r['run']} ({r['prompt_len']} prompt positions): **{r['reading']}** (at {max(r['sizes'])}: accuracy >= {ACC_LINE} and the layer-1 swap "
              f"followed >= {SWAP_LINE})")
    print(f"\n**Handles the distractors: {n_ok} of {len(res['runs'])}**\n")


def evaluate(run_dirs: list, out_dir: str, device: str = "cuda", samples: int = 2000, seed: int = SCORE_SEED,
             bs: int = 256, sizes=SIZES) -> dict:
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    sets, runs = {}, []
    for d in run_dirs:
        print(f"{d} ...", flush=True)
        runs.append(run_one(d, dev, samples, seed, bs, sets, sizes))
    res = {"kind": "lock_expand", "samples": samples, "score_seed": seed, "runs": runs}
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
