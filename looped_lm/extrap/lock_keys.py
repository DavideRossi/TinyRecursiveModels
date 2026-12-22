"""Stage E3, a key check (no training): where did main s0's key merge, and does main s2's layer-1 split encode the key?
docs/Bounded_Latent_Reasoning_plan.md (stage E3, the key check) has the readings, set before results.

    python -m looped_lm.extrap.lock_keys --runs RUN_DIR [RUN_DIR ...] --out OUT_DIR
    python -m looped_lm.extrap.lock_keys --report OUT_DIR

Per run (a stage E2 or E3 run: its config.json and ckpt_latest.pt), on the scoring set (split eval seed 90123, 2,000
per w, w = 1 ... 4), over the labelled samples (main: visited; the oracle: all):
- the key embeddings K1-K4: their pairwise cosine similarities and their norms;
- the confusion matrix of implied keys over the 24-mapping sweep (lock_open.open_sweep: the open-vocabulary argmax,
  an exit inverted to its key under the mapping, an off-list prediction invalid): rows the sample's key k*, columns
  the implied key and "invalid", counts over (sample, mapping) units;
- per-key linear probes for k* on o' and (main) f: lock_use's 4-way probe (fit on the even-indexed samples, scored on
  the odd ones), its confusion matrix on the scored half (rows k*, columns the predicted key);
- two layers: layer 1's attention on O and on "lock:" per k* (the drawn mapping): the mean mass on each, and the share
  of samples with more on "lock:" than on O.

The pairings: a confusion matrix pairs keys when each key's most-confused other key (its row's largest off-diagonal
share, over all five columns) is mutual, giving two pairs, and in every row that partner holds >= PARTNER_MIN of the
row and the diagonal and the partner together >= PAIR_SHARE. The key embeddings form two pairs when the matching of the four keys into two pairs with the
largest summed cosine has both within-pair cosines >= COS_PAIR; they are distinct when every off-diagonal |cosine| is
below COS_DISTINCT.

The readings, set before results:
- the merge is in the key embeddings: K1-K4 form two pairs, and the sweep's confusion matrix pairs the same keys;
- the merge is in the feedback/gate path: K1-K4 distinct, and the sweep's confusion matrix still pairs keys;
- neither reading: otherwise;
- two layers: the split encodes the key when exactly one key has its mean mass on "lock:" above MOST and each of the
  other three its mean mass on O above MOST; otherwise it doesn't (by this rule).
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

from . import lock_mech as lm
from .data import isolation
from .exclusion import load_walker
from .lock_open import open_sweep
from .lock_use import SCORE_SEED, forward, linear_probe, new_heads
from .retention_data import DEPTHS, EXITS, lock_set

COS_PAIR, COS_DISTINCT, PAIR_SHARE, PARTNER_MIN, MOST = 0.9, 0.5, 0.9, 0.25, 0.5
MATCHINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
READ_EMB, READ_PATH, READ_NONE = "the key embeddings", "the feedback/gate path", "neither reading"
SPLIT_YES, SPLIT_NO = "the split encodes the key", "the split doesn't encode the key"


def key_cosines(heads) -> list:
    """[4, 4]: the pairwise cosine similarities of K1-K4."""
    k = F.normalize(heads.keys.weight.detach().float(), dim=-1)
    return (k @ k.T).tolist()


def cos_matching(cos: list) -> tuple:
    """(the matching of the four keys into two pairs with the largest summed cosine, its two within-pair cosines)."""
    best = max(MATCHINGS, key=lambda m: sum(cos[a][b] for a, b in m))
    return best, [cos[a][b] for a, b in best]


def cos_pairs(cos: list):
    """The two pairs (as cos_matching gives them) when both within-pair cosines are >= COS_PAIR, else None."""
    m, v = cos_matching(cos)
    return m if min(v) >= COS_PAIR else None


def distinct(cos: list) -> bool:
    return all(abs(cos[a][b]) < COS_DISTINCT for a in range(EXITS) for b in range(EXITS) if a != b)


def conf_pairs(counts: list):
    """The two pairs a confusion matrix (rows: the true key; columns: the four keys, then optionally "invalid") shows,
    sorted, or None: each row's largest off-diagonal key share is mutual, and per row that partner holds >= PARTNER_MIN
    of the row (all its columns) and the diagonal and the partner together >= PAIR_SHARE."""
    c = torch.tensor(counts, dtype=torch.float64)
    tot = c.sum(1)
    if bool((tot == 0).any()):
        return None
    share = c[:, :EXITS] / tot[:, None]
    off = share.clone()
    off.fill_diagonal_(-1.0)
    partner = off.argmax(1).tolist()
    if any(partner[partner[i]] != i for i in range(EXITS)):
        return None
    if any(float(share[i, partner[i]]) < PARTNER_MIN or float(share[i, i] + share[i, partner[i]]) < PAIR_SHARE
           for i in range(EXITS)):
        return None
    return tuple(sorted(tuple(sorted((i, partner[i]))) for i in range(EXITS) if i < partner[i]))


def merge_reading(cos: list, sweep_counts: list) -> str:
    cp, sp = cos_pairs(cos), conf_pairs(sweep_counts)
    if cp is not None and sp is not None and tuple(sorted(cp)) == sp:
        return READ_EMB
    if distinct(cos) and sp is not None:
        return READ_PATH
    return READ_NONE


def split_reading(by_key: list) -> str:
    """by_key: per key {"o": mean mass on O, "header": mean mass on "lock:"}."""
    above = lambda v: v is not None and v > MOST  # noqa: E731
    to_header = [k for k, b in enumerate(by_key) if above(b["header"])]
    if len(to_header) == 1 and all(above(b["o"]) for k, b in enumerate(by_key) if k != to_header[0]):
        return SPLIT_YES
    return SPLIT_NO


@torch.no_grad()
def collect(model, heads, batch: dict, n: int, isolate, num_targets: int, amp: bool, edges: int, bs: int,
            E_nodes: torch.Tensor) -> dict:
    """Per sample: kstar, labelled, the implied keys over the sweep [24] (-1 invalid), o', (main) f, (two layers)
    layer 1's mass on O and on "lock:" (the drawn mapping)."""
    dev = heads.e_d.device
    rows = []
    for i in range(0, len(batch["tok"]), bs):
        bt = {k: v[i:i + bs].to(dev) for k, v in batch.items()}
        r = forward(model, heads, bt, n, isolate, num_targets, amp, edges)
        imp, _ = open_sweep(heads, r, bt, E_nodes)
        row = {"kstar": bt["kstar"], "labelled": r["labelled"], "implied": imp, "o2": r["o2"].float()}
        if r["f"] is not None:
            row["f"] = r["f"].float()
        if heads.layers == 2:
            row["l1_o"], row["l1_header"] = r["a1"][:, 0], r["a1"][:, 1]
        rows.append({k: v.cpu() for k, v in row.items()})
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def sweep_confusion(kstar: torch.Tensor, implied: torch.Tensor) -> list:
    """[4 true, 5]: counts of (sample, mapping) units by k* and the implied key (columns 0-3), invalid last."""
    col = torch.where(implied < 0, torch.full_like(implied, EXITS), implied)                 # [B, 24]
    idx = kstar[:, None] * (EXITS + 1) + col
    return torch.bincount(idx.reshape(-1), minlength=EXITS * (EXITS + 1)).view(EXITS, EXITS + 1).tolist()


def layer1_by_key(kstar: torch.Tensor, o: torch.Tensor, header: torch.Tensor) -> list:
    out = []
    for k in range(EXITS):
        m = kstar == k
        out.append({"n": int(m.sum()), "o": float(o[m].mean()) if m.any() else None,
                    "header": float(header[m].mean()) if m.any() else None,
                    "header_over_o": float((header[m] > o[m]).float().mean()) if m.any() else None})
    return out


def run_one(run_dir: str, device, samples: int, seed: int, bs: int, sets: dict) -> dict:
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    lc, wstep = cfg.get("lock_open") or cfg["lock_use"], cfg["walker_step"]
    model, t, data, n, _ = load_walker(lc["walker"], device, wstep)
    heads = new_heads(model, lc["arm"], lc.get("layers", 2), lc.get("attn", "dot"), lc.get("context", "lock")).to(device)
    ck = torch.load(os.path.join(run_dir, "ckpt_latest.pt"), map_location=device, weights_only=False)
    heads.load_state_dict(ck["heads"])
    heads.eval()
    amp = device.type == "cuda"
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E_nodes = lm.node_embeddings(model)
    parts = []
    for w in DEPTHS:
        key = (edges, nt, w)
        if key not in sets:
            sets[key] = lock_set(seed, w, samples, edges, nt, listing=True)
        parts.append(collect(model, heads, sets[key], n, isolate, nt, amp, edges, bs, E_nodes))
    s = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    lab = s["labelled"]
    kstar = s["kstar"][lab]
    cos = key_cosines(heads)
    sweep = sweep_confusion(kstar, s["implied"][lab])
    probes = {}
    for k in ("o2", "f"):
        if k in s:
            c = linear_probe(s[k][lab].to(device), kstar.to(device), confusion=True)
            probes[k] = {"confusion": c, "pairs": None if c is None else conf_pairs(c)}
    res = {"run": os.path.basename(run_dir.rstrip("/")), "arm": lc["arm"], "seed": lc["seed"],
           "layers": lc.get("layers", 2), "attn": lc.get("attn", "dot"), "step": ck.get("step"),
           "samples": samples, "score_seed": seed, "n_labelled": int(lab.sum()),
           "key_cos": cos, "key_norm": heads.keys.weight.detach().float().norm(dim=-1).tolist(),
           "cos_matching": [list(p) for p in cos_matching(cos)[0]], "cos_within": cos_matching(cos)[1],
           "cos_pairs": cos_pairs(cos), "distinct": distinct(cos),
           "sweep_confusion": sweep, "sweep_pairs": conf_pairs(sweep), "probes": probes,
           "merge_reading": merge_reading(cos, sweep)}
    if "l1_o" in s:
        bk = layer1_by_key(kstar, s["l1_o"][lab], s["l1_header"][lab])
        res["layer1_by_key"] = bk
        res["split_reading"] = split_reading(bk)
    return res


def _f(x, k=3) -> str:
    return "–" if x is None else f"{x:.{k}f}"


def _pairs(p) -> str:
    return "none" if p is None else ", ".join(f"K{a + 1}–K{b + 1}" for a, b in p)


def _rows(counts: list, cols: int) -> list:
    """The rows of a counts matrix as shares of each row (its first cols columns shown)."""
    out = []
    for r in counts:
        t = sum(r)
        out.append([None if t == 0 else v / t for v in r[:cols]])
    return out


def print_report(res: dict) -> None:
    print(f"## Stage E3, the key check (split eval seed {res['score_seed']}, {res['samples']} per w; over the "
          f"labelled samples)\n")
    for r in res["runs"]:
        print(f"### {r['run']} (arm {r['arm']}, {r['layers']} layer(s), attention {r['attn']}, seed {r['seed']}; "
              f"step {r['step']}; {r['n_labelled']} labelled)\n")
        print("The key embeddings' cosine similarities (norms in the last column):\n")
        print("| | K1 | K2 | K3 | K4 | norm |")
        print("|---|---|---|---|---|---|")
        for i, row in enumerate(r["key_cos"]):
            print(f"| K{i + 1} | " + " | ".join(_f(v) for v in row) + f" | {_f(r['key_norm'][i])} |")
        m = r["cos_matching"]
        print(f"\n- the best pairing by cosine: {_pairs(m)} (within-pair cosines "
              f"{', '.join(_f(v) for v in r['cos_within'])}); two pairs (both >= {COS_PAIR}): "
              f"{'yes' if r['cos_pairs'] is not None else 'no'}; distinct (every |cosine| < {COS_DISTINCT}): "
              f"{'yes' if r['distinct'] else 'no'}\n")
        print("The implied keys over the sweep (rows: k*; shares of each row's (sample, mapping) units):\n")
        print("| k* | K1 | K2 | K3 | K4 | invalid | units |")
        print("|---|---|---|---|---|---|---|")
        for i, (row, cnt) in enumerate(zip(_rows(r["sweep_confusion"], EXITS + 1), r["sweep_confusion"])):
            print(f"| K{i + 1} | " + " | ".join(_f(v) for v in row) + f" | {sum(cnt)} |")
        print(f"\n- the sweep's pairs: {_pairs(r['sweep_pairs'])}")
        for k, p in r["probes"].items():
            name = "o'" if k == "o2" else k
            if p["confusion"] is None:
                print(f"- the probe on {name}: too few samples")
                continue
            c = p["confusion"]
            acc = sum(c[i][i] for i in range(EXITS)) / max(1, sum(map(sum, c)))
            rows = "; ".join(f"K{i + 1}: " + " / ".join(_f(v, 2) for v in row) for i, row in enumerate(_rows(c, EXITS)))
            print(f"- the probe on {name}: accuracy {_f(acc)}; rows k*, shares predicted K1 / K2 / K3 / K4: {rows}; "
                  f"pairs: {_pairs(p['pairs'])}")
        print(f"- **the merge: {r['merge_reading']}**")
        if "layer1_by_key" in r:
            print("\nLayer 1's attention by k* (the drawn mapping):\n")
            print("| k* | samples | on O | on lock: | more on lock: than on O |")
            print("|---|---|---|---|---|")
            for i, b in enumerate(r["layer1_by_key"]):
                print(f"| K{i + 1} | {b['n']} | {_f(b['o'])} | {_f(b['header'])} | {_f(b['header_over_o'])} |")
            print(f"\n- **{r['split_reading']}**")
        print()


def evaluate(run_dirs: list, out_dir: str, device: str = "cuda", samples: int = 2000, seed: int = SCORE_SEED,
             bs: int = 256) -> dict:
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    sets = {}
    runs = []
    for d in run_dirs:
        print(f"{d} ...", flush=True)
        runs.append(run_one(d, dev, samples, seed, bs, sets))
    res = {"kind": "lock_keys", "samples": samples, "score_seed": seed, "runs": runs}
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
