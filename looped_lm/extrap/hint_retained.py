"""Can the walker revise a choice using a retained requirement? (docs/Retained_requirement_proposal.md, draft 2, the
reference; looped_lm/extrap/README.md, "Hintable walker, step 9": the decisions, the scores, the cost split, the
diagnostics, the predictions and the parity table).

    python -m looped_lm.extrap.hint_retained --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \\
        --pool checkpoints/extrap/blrSpool_s0 --seed 0 --replicate 0 --run_name blrT_s0_r0
    python -m looped_lm.extrap.hint_retained --report RUN_DIR [RUN_DIR ...]

Training: step 7's job (hint_value.train: the own record, step 7's stored handoff, the batches, the initialization, the
schedule) with four head sets, all with independent merges, the main arm and J_new at H:
    stageA_ref   A·O    the stage A record (the tensor path), the oracle's o' (step 6's stageA_oracle_main_indep)
    stageA_ret   A·C1   the stage A record (the tensor path), C1's o' (step 6's stageA_c1_main_indep)
    own_v3_c1    V3·O   the own keys (h1 + e1, h2, h3), values (c1, h2, h3) (a KV), the oracle's o' (step 8's V3)
    own_v3_ret   V3·C1  V3·O's keys and values, C1's o'
C1's o' is recomputed in every batch and set from C1's frozen merge and the requirement walk (hint_pilot.first_merge),
as in steps 5-8. Scored as step 7 on the score trees (the flips and the coin splits included); added:
- diagnostic 1, C1 on a single type: C1's frozen readout given only the observed type, its raw score for the four
  (requirement, observed type) pairs per visited tree; one threshold chosen on the check trees for balanced accuracy
  (candidates: the observed scores; ties to the smallest), written to c1_threshold.json before the score trees'
  single-type scores are computed; on the score trees, the ROC AUC and the balanced accuracy at that threshold; the
  scale of the scores across trees; the two-candidate readout kept.
- diagnostic 2, the requirement swaps: per cell and condition, the query and the state supplied to the gate and the
  residual each take o' or its opposite-requirement counterpart (2 x 2); the change in each merge copy's feedback heads'
  attention on entry 1 and in the favorite's mass on A, per kind. Checks: "original" gives the normal output and "both"
  the opposite requirement's ordinary output, bit for bit; the gate-only swap leaves the attention unchanged (else no
  result is written).
"""
import argparse
import dataclasses
import json
import os

import torch

from .exclusion import _f
from .retention_data import FIRST_NODE
from . import hint_data as hd
from . import hint_learned as hl
from . import hint_own as ho
from . import hint_pilot as hp
from . import hint_stoch as hs
from . import hint_value as hv

AO, AC, VO, VC = "stageA_ref", "stageA_ret", "own_v3_c1", "own_v3_ret"
CELLS = (AO, AC, VO, VC)
LABEL = {AO: "A·O", AC: "A·C1", VO: "V3·O", VC: "V3·C1"}
RECORDS = {"A": (AO, AC), "V3": (VO, VC)}                       # per record: (oracle, C1)
STEP6_CELL = {AO: "stageA_oracle_main_indep", AC: "stageA_c1_main_indep"}
STEP5_CELL = {AO: hs.hs_name(("oracle", "main", "indep", "new", "H")), AC: hs.hs_name(("c1", "main", "indep", "new", "H"))}
STEP8_CELL = STEP7_CELL = "own_v3_c1"
PARITY = 0.01                                                   # one point of expected overall at H
RESIDUAL = 1e-12                                                # the cost split against Delta (separate roundings)
THRESHOLD_JSON = "c1_threshold.json"
SWAP_ROWS = {"original": (False, False), "query": (True, False), "gate": (False, True), "both": (True, True)}
MATCH = hv.MATCH
EPS = hv.EPS
SECONDARY_WALKER = hv.SECONDARY_WALKER


@dataclasses.dataclass
class RetainedConfig(hv.ValueConfig):
    step8_fmt: str = "checkpoints/extrap/blrR_s{s}_r{r}"
    step7_fmt: str = "checkpoints/extrap/blrV_s{s}_r{r}"


# ---------------------------------------------------------------- diagnostic 1: C1 on a single type

@torch.no_grad()
def single_scores(c1, feats: list, E: torch.Tensor) -> dict:
    """On the visited trees of a set (feats: [(batch, features)]): C1's readout given only the observed type, the raw
    score [N, 4] per condition (hint_pilot.CONDS: C1's o' for r, the candidate the type a), in double; the two-candidate
    readout (both types; argmax == r) [N, 2] as set_checks computes it; the two-candidate decision from the raw scores
    (the required type's score above the other's) [N, 2]."""
    S, two, vis = [], [], []
    for bt, fe in feats:
        cand = E[bt["types"] - FIRST_NODE]                                              # [B, 2, W]
        S.append(torch.stack([c1.readout(fe["o1"][("c1", r)], cand[:, a:a + 1])[:, 0] for r, a in hp.CONDS],
                             1).double().cpu())
        two.append(torch.stack([c1.readout(fe["o1"][("c1", r)], cand).argmax(-1) == r for r in (0, 1)], 1).cpu())
        vis.append(fe["visited"].cpu())
    v = torch.cat(vis).bool()
    S = torch.cat(S)[v]
    raw = torch.stack([S[:, 2 * r + r] > S[:, 2 * r + 1 - r] for r in (0, 1)], 1)
    return {"scores": S, "two": torch.cat(two)[v], "raw_two": raw}


def choose_threshold(S: torch.Tensor) -> dict:
    """The threshold on the raw scores S [N, 4] (a match predicted at or above it) with the highest balanced accuracy:
    the candidates are the observed scores, ties go to the smallest (the comparison in integers, tp N + tn P)."""
    pos, neg = S[:, MATCH].flatten().sort().values, S[:, ~MATCH].flatten().sort().values
    P, N = len(pos), len(neg)
    cand = torch.unique(torch.cat([pos, neg]))                                           # ascending
    tp = P - torch.searchsorted(pos, cand)                                               # pos >= t
    tn = torch.searchsorted(neg, cand)                                                   # neg < t
    key = tp * N + tn * P
    i = int(torch.argmax(key))                                                           # the first maximum: smallest t
    n_best = int((key == key[i]).sum())
    return {"threshold": float(cand[i]), "balanced_accuracy": float(key[i]) / (2 * P * N), "n_candidates": len(cand),
            "n_tied": n_best}


def evaluate_single(S: torch.Tensor, t: float) -> dict:
    """At the threshold t on the scores S [N, 4]: the balanced accuracy (and the true positive and negative rates), the
    ROC AUC pooled over the trees (ties a half), the scale across trees (the share of trees whose matched scores both
    exceed both mismatched; the SD over trees of a tree's mean score; the median and the SD of a tree's matched minus
    mismatched mean)."""
    pos, neg = S[:, MATCH].flatten(), S[:, ~MATCH].flatten()
    tpr, tnr = float((pos >= t).double().mean()), float((neg < t).double().mean())
    y = MATCH[None].expand_as(S).flatten()
    gap = S[:, MATCH].mean(1) - S[:, ~MATCH].mean(1)
    return {"n": len(S), "balanced_accuracy": (tpr + tnr) / 2, "tpr": tpr, "tnr": tnr, "auc": ho.auc(S.flatten(), y),
            "within_tree": float((S[:, MATCH].min(1).values > S[:, ~MATCH].max(1).values).double().mean()),
            "sd_tree_mean": float(S.mean(1).std()), "gap_median": float(gap.median()), "gap_sd": float(gap.std()),
            "mean_match": float(pos.mean()), "mean_mismatch": float(neg.mean())}


def single_type(c1, check_feats: list, score_feats: list, E: torch.Tensor, run_dir: str) -> dict:
    """Diagnostic 1: the threshold from the check trees alone, written to run_dir/c1_threshold.json before the score
    trees' single-type scores are computed; then the score trees at that threshold; the two-candidate readout."""
    ck = single_scores(c1, check_feats, E)
    th = choose_threshold(ck["scores"])
    rec = {"threshold": th, "check": evaluate_single(ck["scores"], th["threshold"])}
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, THRESHOLD_JSON + ".tmp"), "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(os.path.join(run_dir, THRESHOLD_JSON + ".tmp"), os.path.join(run_dir, THRESHOLD_JSON))
    sc = single_scores(c1, score_feats, E)
    return {**rec, "score": evaluate_single(sc["scores"], th["threshold"]),
            "two_candidate": {"accuracy": float(sc["two"].double().mean()),
                              "raw_agrees": int((sc["raw_two"] == sc["two"]).sum()), "n": sc["two"].numel()}}


# ---------------------------------------------------------------- diagnostic 2: the requirement swaps

@torch.no_grad()
def split_merge(h, oq: torch.Tensor, og: torch.Tensor, rec) -> tuple:
    """TwinHintHeads.merge with its two uses of o' apart: per merge copy, the feedback and the attention from the query
    oq, then o'' = og + gate(og, f) W_f f (Merge.merge's computation). (o'' [B, 2, W], attention [B, 2, 2, 5])."""
    outs, atts = [], []
    for m in h.merges:
        f, att = m.heads(oq, rec)
        outs.append(og.float() + m.gate_of(og, f) * m.w_f(f))
        atts.append(att)
    return torch.stack(outs, 1), torch.stack(atts, 1)


@torch.no_grad()
def requirement_swaps(h, feats: list, E: torch.Tensor, src: str) -> dict:
    """Diagnostic 2 on one cell (src its requirement's source): per condition, o' (requirement r) and its counterpart
    (1 - r), the same record and observed type; the four rows of SWAP_ROWS. Per kind of the original condition: the
    favorite's mass on A and each copy's and head's attention on entry 1, the original's and each row's change; the
    h1 head per copy (the larger original attention on entry 1 over all conditions); the checks."""
    was = h.training
    h.eval()
    fav = {k: [] for k in SWAP_ROWS}
    att = {k: [] for k in SWAP_ROWS}
    vis = []
    chk = {"original_equal": True, "both_equal": True, "gate_attention_equal": True}
    for bt, fe in feats:
        pf = {k: [] for k in SWAP_ROWS}
        pa = {k: [] for k in SWAP_ROWS}
        for r, a in hp.CONDS:
            o, ot, rec = fe["o1"][(src, r)], fe["o1"][(src, 1 - r)], fe["rec"][a]
            lp_n = hl.class_lp(h, o, rec, E, bt, False)[1]
            lp_o = hl.class_lp(h, ot, rec, E, bt, False)[1]
            for k, (q, g) in SWAP_ROWS.items():
                o2, at = split_merge(h, ot if q else o, ot if g else o, rec)
                lp = hp.collapse(h.logits(o2, E), bt["nodes"])
                pf[k].append(lp.exp()[:, 0, hd.A].double())
                pa[k].append(at[..., 1])                                                  # [B, 2 copies, 2 heads]
                if k == "original":
                    chk["original_equal"] = chk["original_equal"] and bool(torch.equal(lp, lp_n))
                if k == "both":
                    chk["both_equal"] = chk["both_equal"] and bool(torch.equal(lp, lp_o))
            chk["gate_attention_equal"] = chk["gate_attention_equal"] and bool(torch.equal(pa["gate"][-1],
                                                                                           pa["original"][-1]))
        for k in SWAP_ROWS:
            fav[k].append(torch.stack(pf[k], 1).cpu())                                   # [B, 4]
            att[k].append(torch.stack(pa[k], 1).double().cpu())                          # [B, 4, 2, 2]
        vis.append(fe["visited"].cpu())
    h.train(was)
    v = torch.cat(vis).bool()
    F = {k: torch.cat(x)[v] for k, x in fav.items()}
    A = {k: torch.cat(x)[v] for k, x in att.items()}
    h1 = [int(A["original"][:, :, c, :].mean((0, 1)).argmax()) for c in range(2)]
    out = {"n": int(v.sum()), "checks": chk, "h1_head": {"favorite": h1[0], "disfavorite": h1[1]}}
    for kind, sel in (("match", MATCH), ("mismatch", ~MATCH)):
        fo, ao = float(F["original"][:, sel].mean()), A["original"][:, sel].mean((0, 1))
        out[kind] = {"fav_A": fo, "attention": ao.tolist(),
                     "change": {k: {"fav_A": float(F[k][:, sel].mean()) - fo,
                                    "attention": (A[k][:, sel].mean((0, 1)) - ao).tolist()}
                                for k in SWAP_ROWS if k != "original"}}
    return out


def make_extra(cfg: RetainedConfig):
    """train's extra: diagnostic 1 (once per job: C1's o' doesn't depend on the cell), diagnostic 2 in every cell
    (refusing to write a result if a check fails), the earlier runs compared."""
    def extra(heads: dict, cell_feats, E: torch.Tensor, res: dict, ctx: dict) -> dict:
        f = lambda x: x.format(s=cfg.seed, r=cfg.replicate)  # noqa: E731
        out = {"kind": "retained", "step8_run": f(cfg.step8_fmt), "step7_run": f(cfg.step7_fmt),
               "single_type": single_type(ctx["c1"], ctx["check"](AO), cell_feats(AO), E, ctx["run_dir"]),
               "swaps": {c: requirement_swaps(heads[c], cell_feats(c), E, hv.source(c)) for c in CELLS}}
        bad = [(c, k) for c, x in out["swaps"].items() for k, ok in x["checks"].items() if not ok]
        if bad:
            raise RuntimeError(f"the requirement swaps' checks fail: {bad}")
        return out
    return extra


def train(cfg: RetainedConfig, stop_after: int = None) -> dict:
    return hv.train(cfg, stop_after, cells=CELLS, extra=make_extra(cfg))


# ---------------------------------------------------------------- the scores, the criteria, the predictions

def overall(r: dict, c: str) -> float:
    return r["eval"][c]["H"]["expected"]["overall"]


def cost_split(r: dict, rec: str) -> dict:
    """Delta (oracle - C1 in expected overall at H) for a record, and its split: q dM / 4 (matched) + q dU / 2
    (mismatched), q the visited valid trees' share of the scoring denominator; the residual Delta - the sum."""
    o, c = RECORDS[rec]
    eo, ec = r["eval"][o]["H"]["expected"], r["eval"][c]["H"]["expected"]
    q = r["n_score"] / (r["n_score"] + r["n_invalid"])
    d, dm, du = eo["overall"] - ec["overall"], eo["match"] - ec["match"], eo["mismatch"] - ec["mismatch"]
    m, u = q * dm / 4, q * du / 2
    return {"delta": d, "q": q, "dM": dm, "dU": du, "matched": m, "mismatched": u, "residual": d - (m + u)}


READ_PARITY = {"parity": "Practical parity on this walker",
               "more": "V3 pays more for replacing the oracle",
               "less": "V3 pays less for replacing the oracle"}


def parity_row(mean_d: float) -> str:
    """The parity table's row (draft 2): within ±1 point inclusive, above +1, below -1."""
    if abs(mean_d) <= PARITY + EPS:
        return "parity"
    return "more" if mean_d > 0 else "less"


def compare(runs: list, refs: dict = None) -> dict:
    """From the runs' result.json and the earlier runs (refs: {"step6" | "step8" | "step7" | "step5": {run name:
    result.json}}): per walker the scores, Delta_A, Delta_V3 and D per seed with their means, the parity row, the
    opposing seed effects; the cost split; the criteria per cell; the swap test; the seeds of V3·C1 passing both on long
    s1; the reproduction; diagnostic 1 across replicates; predictions 1-5."""
    refs = refs or {}
    by = {}
    for r in runs:
        by.setdefault(r["seed"], []).append(r)
    walkers = sorted(by)
    rs_ = {w: sorted(by[w], key=lambda r: r["replicate"]) for w in walkers}
    ref = lambda key, r: refs.get(key, {}).get(os.path.basename((r.get(f"{key}_run") or "").rstrip("/")))  # noqa: E731
    crit, sec, primary, split, single = {}, {}, {}, {}, {}
    for w in walkers:
        for c in CELLS:
            ms = [hv.meets(r, c) for r in rs_[w]]
            crit[(w, c)] = {"meets": ms, "count": sum(ms), "met": sum(ms) >= hs.SEEDS_NEEDED,
                            "margins": [ho.margins(r, c) for r in rs_[w]]}
            sm = [hv.swap_meets(r, c) for r in rs_[w]]
            sec[(w, c)] = {"meets": sm, "count": sum(sm), "met": sum(sm) >= hs.SEEDS_NEEDED,
                           "loss": [r["eval"][c]["H"]["swap"]["loss"]["mismatch"] for r in rs_[w]],
                           "C": [r["eval"][c]["H"]["swap"]["reference"]["mismatch"] for r in rs_[w]],
                           "read": w == SECONDARY_WALKER}
        seeds = []
        for r in rs_[w]:
            dA, dV = overall(r, AO) - overall(r, AC), overall(r, VO) - overall(r, VC)
            seeds.append({"replicate": r["replicate"], "S": {c: overall(r, c) for c in CELLS}, "delta_A": dA,
                          "delta_V3": dV, "D": dV - dA})
        n = len(seeds)
        mean = {k: sum(s[k] for s in seeds) / n for k in ("delta_A", "delta_V3", "D")}
        opposing = any(s["D"] > PARITY + EPS for s in seeds) and any(s["D"] < -PARITY - EPS for s in seeds)
        row = parity_row(mean["D"])
        primary[w] = {"seeds": seeds, "mean": mean, "row": row, "reading": READ_PARITY[row], "opposing": opposing}
        sp = {rec: [cost_split(r, rec) for r in rs_[w]] for rec in RECORDS}
        split[w] = {rec: {"seeds": x, "mean": {k: sum(y[k] for y in x) / n for k in ("delta", "matched", "mismatched")},
                          "max_residual": max(abs(y["residual"]) for y in x)} for rec, x in sp.items()}
        th = [r["single_type"]["threshold"]["threshold"] for r in rs_[w]]
        single[w] = {"thresholds": th, "agree": all(t == th[0] for t in th), "spread": max(th) - min(th),
                     "devices": [r["device"] for r in rs_[w]], "runs": [r["single_type"] for r in rs_[w]]}
    both_s1 = ([r["replicate"] for r in rs_[SECONDARY_WALKER] if hv.meets(r, VC) and hv.swap_meets(r, VC)]
               if SECONDARY_WALKER in walkers else None)
    repro = []
    for r in runs:
        s6, s8, s7, s5 = (ref(k, r) for k in ("step6", "step8", "step7", "step5"))
        repro.append({"run": r["run"],
                      AO: hv.reproduces(r, s6, AO, STEP6_CELL[AO], False) if s6 else None,
                      AC: hv.reproduces(r, s6, AC, STEP6_CELL[AC], False) if s6 else None,
                      VO: hv.reproduces(r, s8, VO, STEP8_CELL, False) if s8 else None,
                      "reported": {"V3·O step 7": hv.reproduces(r, s7, VO, STEP7_CELL, False) if s7 else None,
                                   "A·O step 5": hv.reproduces(r, s5, AO, STEP5_CELL[AO], True) if s5 else None,
                                   "A·C1 step 5": hv.reproduces(r, s5, AC, STEP5_CELL[AC], True) if s5 else None}})
    P = {}
    xs = [x[c] for x in repro for c in (AO, AC, VO)]
    P["1_reproduces"] = {"met": None if any(x is None for x in xs) else all(x["holds"] for x in xs)}
    P["2_parity"] = {"rows": {w: primary[w]["row"] for w in walkers},
                     "met": all(primary[w]["row"] == "parity" for w in walkers)}
    if SECONDARY_WALKER in walkers:
        P["3_swap_s1"] = {"count": sec[(SECONDARY_WALKER, VC)]["count"], "met": sec[(SECONDARY_WALKER, VC)]["met"]}
        P["4_useful_s1"] = {"count": crit[(SECONDARY_WALKER, VC)]["count"], "met": crit[(SECONDARY_WALKER, VC)]["met"]}
    else:
        P["3_swap_s1"] = {"count": None, "met": None}
        P["4_useful_s1"] = {"count": None, "met": None}
    p5 = {w: {"matched": split[w]["V3"]["mean"]["matched"], "mismatched": split[w]["V3"]["mean"]["mismatched"]}
          for w in walkers}
    for x in p5.values():
        x["holds"] = x["matched"] > x["mismatched"] + EPS
    P["5_matched_cost"] = {"walkers": p5, "met": all(x["holds"] for x in p5.values())}
    composition = {"useful": {w: crit[(w, VC)]["met"] for w in walkers},
                   "swap_s1": sec[(SECONDARY_WALKER, VC)]["met"] if SECONDARY_WALKER in walkers else None,
                   "both_s1": both_s1}
    return {"criterion": {f"s{w} {c}": x for (w, c), x in crit.items()},
            "secondary": {f"s{w} {c}": x for (w, c), x in sec.items()}, "primary": primary, "cost_split": split,
            "residual_ok": all(split[w][rec]["max_residual"] <= RESIDUAL for w in walkers for rec in RECORDS),
            "single_type": single, "composition": composition, "reproduction": repro, "predictions": P,
            "devices": {r["run"]: r["device"] for r in runs}}


# ---------------------------------------------------------------- the report

def print_diagnostics(r: dict) -> None:
    st = r["single_type"]
    t, ck, sc, two = st["threshold"], st["check"], st["score"], st["two_candidate"]
    print(f"Diagnostic 1, C1 on a single type (the raw score; a match at or above the threshold): threshold "
          f"{t['threshold']:+.6f} from the check trees ({ck['n']} visited; balanced accuracy {ck['balanced_accuracy']:.4f}"
          f", {t['n_tied']} tied candidate(s)); on the score trees ({sc['n']} visited): ROC AUC {_f(sc['auc'], 4)}, "
          f"balanced accuracy {sc['balanced_accuracy']:.4f} (TPR {sc['tpr']:.4f}, TNR {sc['tnr']:.4f}); both matched above "
          f"both mismatched in a tree {sc['within_tree']:.4f}; SD of a tree's mean score {sc['sd_tree_mean']:.4f}, the "
          f"matched - mismatched gap's median {sc['gap_median']:.4f} (SD {sc['gap_sd']:.4f}); the two-candidate readout "
          f"{two['accuracy']:.4f}, the raw scores agree on {two['raw_agrees']} of {two['n']}")
    print("Diagnostic 2, the requirement swaps (per kind of the original condition: the favorite's mass on A, the change "
          "from the original; attention on entry 1 per copy (favorite, disfavorite) and feedback head (0, 1), h1 head "
          "marked *):")
    print("| head set | kind | row | favorite's mass on A | attention on entry 1: fav 0 / fav 1 / dis 0 / dis 1 |")
    print("|---|---|---|---|---|")
    for c, x in r["swaps"].items():
        mk = [x["h1_head"]["favorite"], x["h1_head"]["disfavorite"]]
        fa = lambda v: " / ".join(f"{v[cp][hh]:+.4f}" + ("*" if mk[cp] == hh else "")  # noqa: E731
                                  for cp in range(2) for hh in range(2))
        for kind in ("match", "mismatch"):
            y = x[kind]
            print(f"| {LABEL[c]} | {kind} | original | {y['fav_A']:.4f} | {fa(y['attention'])} |")
            for k, z in y["change"].items():
                print(f"| {LABEL[c]} | {kind} | {k} − original | {z['fav_A']:+.4f} | {fa(z['attention'])} |")
        print(f"- {LABEL[c]}: checks " + ", ".join(f"{k} {'yes' if ok else 'no'}" for k, ok in x["checks"].items()))


def _load(path: str):
    return hv._load(path) if path else None


def report(dirs: list) -> dict:
    runs = [r for r in (_load(d) for d in dirs) if r is not None]
    for d in dirs:
        if _load(d) is None:
            print(f"{d}: no result.json")
    if not runs:
        return {}
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        hv.print_run(r)
        print_diagnostics(r)
    refs = {}
    for r in runs:
        for key in ("step6", "step8", "step7", "step5"):
            p = r.get(f"{key}_run")
            x = _load(p)
            if x is not None:
                refs.setdefault(key, {})[os.path.basename(p.rstrip("/"))] = x
    c = compare(runs, refs)
    P = c["predictions"]
    met = lambda x: "–" if x is None else ("met" if x else "missed")  # noqa: E731

    def rp(x):
        if x is None:
            return "not found"
        if x["holds"] is None:
            return f"different device ({x['device']}): not compared"
        return (f"{'same' if x['same_device'] else 'different'} device ({x['device']}), "
                + ("equal" if x["equal"] else format(x["difference"], "+.5f")) + f": {'holds' if x['holds'] else 'fails'}")
    print("\n**Devices:** " + "; ".join(f"{k} {v}" for k, v in c["devices"].items()))
    print("\n**The primary comparison** (S: expected overall at H; Delta_A = S_A·O - S_A·C1, Delta_V3 = S_V3·O - "
          "S_V3·C1, D = Delta_V3 - Delta_A; the means from unrounded values):")
    for w, x in c["primary"].items():
        for s in x["seeds"]:
            print(f"- long s{w} r{s['replicate']}: S " + ", ".join(f"{LABEL[k]} {v:.4f}" for k, v in s["S"].items())
                  + f"; Delta_A {s['delta_A']:+.5f}, Delta_V3 {s['delta_V3']:+.5f}, D {s['D']:+.5f}")
        m = x["mean"]
        print(f"- long s{w} mean: Delta_A {m['delta_A']:+.5f}, Delta_V3 {m['delta_V3']:+.5f}, D {m['D']:+.5f} — "
              f"{x['reading']}" + (" — **opposing seed effects** (a seed's D above +0.01 and another's below -0.01)"
                                    if x["opposing"] else ""))
    print("\n**Where the cost falls** (per record: Delta = q dM / 4 + q dU / 2; q the visited valid trees' share of the "
          "denominator):")
    for w, x in c["cost_split"].items():
        for rec, y in x.items():
            print(f"- long s{w} {rec}: " + "; ".join(
                f"r{i} Delta {z['delta']:+.5f} = {z['matched']:+.5f} + {z['mismatched']:+.5f} (q {z['q']:.4f}, dM "
                f"{z['dM']:+.4f}, dU {z['dU']:+.4f})" for i, z in enumerate(y["seeds"]))
                  + f"; mean {y['mean']['matched']:+.5f} matched, {y['mean']['mismatched']:+.5f} mismatched; largest "
                    f"residual {y['max_residual']:.1e}")
    print(f"- the split adds up to Delta within {RESIDUAL:.0e}: {'yes' if c['residual_ok'] else '**no**'}")
    print(f"\n**Usefulness** (at H: expected overall >= {hs.LINE} and the favorite-off drop on matched retries >= G / 2 "
          f"in the same seed, in at least {hs.SEEDS_NEEDED} of 3 seeds; within {ho.NEAR_LINE} of a line: marked *):")
    for k, x in c["criterion"].items():
        w, cell = k.split(" ")
        print(f"- {w} {LABEL[cell]}: " + " / ".join(("yes" if m else "no") + ("*" if g["near"] else "")
                                                    for m, g in zip(x["meets"], x["margins"]))
              + f" ({x['count']}): {'meets' if x['met'] else 'does not meet'}")
    print(f"\n**Conditioning, the swap test** (the swap lowers mismatched acceptance by >= C / 2 in at least "
          f"{hs.SEEDS_NEEDED} of 3 seeds; read on long s1, s0 reported):")
    for k, x in c["secondary"].items():
        w, cell = k.split(" ")
        print(f"- {w} {LABEL[cell]}: loss " + ", ".join(f"{a:+.4f}" for a in x["loss"]) + " against C / 2 "
              + ", ".join(f"{b / 2:.4f}" for b in x["C"]) + f" ({x['count']}): {'meets' if x['met'] else 'does not meet'}"
              + ("" if x["read"] else " (reported)"))
    cp = c["composition"]
    print("\n**Composition:** V3·C1 useful on " + "; ".join(f"long s{w} {'yes' if v else 'no'}"
                                                           for w, v in cp["useful"].items())
          + f"; the s1 swap test {met(cp['swap_s1'])}; the long s1 seeds passing both: "
          + ("–" if cp["both_s1"] is None else (", ".join(f"r{i}" for i in cp["both_s1"]) or "none")))
    print("\n**Diagnostic 1 across replicates** (the threshold doesn't depend on the head seed):")
    for w, x in c["single_type"].items():
        print(f"- long s{w}: thresholds " + ", ".join(f"{t:+.6f}" for t in x["thresholds"])
              + f" on {', '.join(x['devices'])}: " + ("equal" if x["agree"] else f"spread {x['spread']:.2e}"))
    print(f"\n**The reproduction** (equal where the device names match exactly, else within {hv.REPRO} in expected "
          "overall at H; step 5 compared only on the same device):")
    for x in c["reproduction"]:
        print(f"- {x['run']}: A·O {rp(x[AO])}; A·C1 {rp(x[AC])}; V3·O against step 8 {rp(x[VO])}; reported: "
              + "; ".join(f"{k} {rp(y)}" for k, y in x["reported"].items()))
    print(f"\n1. A·O and A·C1 reproduce step 6, V3·O step 8: {met(P['1_reproduces']['met'])}")
    print("2. Parity on both walkers: " + "; ".join(f"long s{w} {READ_PARITY[k].lower()}"
                                                    for w, k in P["2_parity"]["rows"].items())
          + f" — {met(P['2_parity']['met'])}")
    p3, p4 = P["3_swap_s1"], P["4_useful_s1"]
    print("3. V3·C1 passes the s1 swap test: " + ("–" if p3["count"] is None else f"{p3['count']} of 3")
          + f" — {met(p3['met'])}")
    print("4. V3·C1 passes the usefulness criterion on s1: " + ("–" if p4["count"] is None else f"{p4['count']} of 3")
          + f" — {met(p4['met'])}")
    print("5. For V3, the mean matched contribution exceeds the mean mismatched one on each walker: " + "; ".join(
        f"long s{w} {x['matched']:+.5f} against {x['mismatched']:+.5f}" for w, x in P["5_matched_cost"]["walkers"].items())
        + f" — {met(P['5_matched_cost']['met'])}")
    return c


# ---------------------------------------------------------------- the command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    for f in dataclasses.fields(RetainedConfig):
        typ = {"int": int, "float": float}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
        p.add_argument(f"--{f.name}", type=typ, default=None)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    train(RetainedConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(RetainedConfig)
                            if getattr(a, f.name) is not None}))


if __name__ == "__main__":
    main()
