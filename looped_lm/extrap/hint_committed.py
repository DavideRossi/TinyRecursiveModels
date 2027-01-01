"""What does the first key need? (docs/Committed_key_proposal.md, draft 2, the reference; looped_lm/extrap/README.md,
"Hintable walker, step 10": the design, the scores, the permutation, the reported measures, the predictions and the
readings).

    python -m looped_lm.extrap.hint_committed --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \\
        --pool checkpoints/extrap/blrSpool_s0 --seed 0 --replicate 0 --run_name blrK_s0_r0
    python -m looped_lm.extrap.hint_committed --report RUN_DIR [RUN_DIR ...]

Training: step 7's job (hint_value.train: the own record, step 7's stored handoff, the batches, the initialization, the
schedule) with six head sets, all with independent merges, the main arm and J_new at H, values (c1, h2, h3) and the
keys of entries 2 and 3 (h2, h3); they differ in entry 1's key and in o':
    own_v3_c1   V3·O   h1 + rms(h1) unit(E_A(type)), the oracle's o' (step 9's V3·O)
    own_v3_ret  V3·C1  the same key, C1's o' (step 9's V3·C1)
    own_v5_c1   V5·O   c1 + rms(c1) unit(E_A(type)) (key_entry1 on c1), the oracle's o'
    own_v5_ret  V5·C1  the same key, C1's o'
    own_v6_c1   V6·O   rms(c1) unit(E_A(type)) alone (V5's observation term), the oracle's o'
    own_v6_ret  V6·C1  the same key, C1's o'
C1's o' is recomputed in every batch and set from C1's frozen merge and the requirement walk (hint_pilot.first_merge).
Scored as step 7 on the score trees (the flips and the coin splits included), with step 9's requirement swaps in every
cell; added:
- the permutation of the commitment in V5's key, on the frozen V5·O and V5·C1: across the visited score trees, each
  tree's c1 in entry 1's key replaced by a donor's, rescaled to the recipient's RMS; the observation term (the
  recipient's rms(c1) unit(E_A(type))), the values, entries 2 and 3, the outcome entry and o' kept. DRAWS derangements
  (hint_raw.derangement, a CPU generator seeded PERM_SEED + draw), the same for both cells, the four conditions and the
  replicates of a walker (a hash of the donors recorded). Per draw: the drop in expected success at H (normal -
  permuted; overall, matched, mismatched) and each slot's change in probability on the tree's A (permuted - normal;
  the mean and the mean absolute change, per kind); the share of donors with the same A. Check: the identity
  permutation, through the same gather, rescaling, key_entry1 and KV, gives both slots' class probabilities and argmax
  classes as the normal evaluation does, bit for bit (else no result is written).
- V6's first key after the head's normalization (the favorite's merge's fb_norm): the largest difference between two
  visited trees with the same observed type; the range of rms(c1).
"""
import argparse
import copy
import dataclasses
import hashlib
import os

import torch

from .frozen import rms
from .retention_data import FIRST_NODE
from . import hint_data as hd
from . import hint_learned as hl
from . import hint_own as ho
from . import hint_pilot as hp
from . import hint_raw as hr
from . import hint_retained as ht
from . import hint_stoch as hs
from . import hint_value as hv

V3O, V3C, V5O, V5C, V6O, V6C = "own_v3_c1", "own_v3_ret", "own_v5_c1", "own_v5_ret", "own_v6_c1", "own_v6_ret"
CELLS = (V3O, V3C, V5O, V5C, V6O, V6C)
LABEL = {V3O: "V3·O", V3C: "V3·C1", V5O: "V5·O", V5C: "V5·C1", V6O: "V6·O", V6C: "V6·C1"}
VARIANTS = {"V3": (V3O, V3C), "V5": (V5O, V5C), "V6": (V6O, V6C)}   # per variant: (oracle, C1)
NEW = ("V5", "V6")
PERMUTED = (V5O, V5C)
STEP9_CELL = {V3O: "own_v3_c1", V3C: "own_v3_ret"}
STEP9_A = (ht.AO, ht.AC)                                         # step 9's stage A cells: (oracle, C1)
PERM_SEED = 10000
DRAWS = 5
PARITY = 0.01                                                    # one point of expected overall at H
RESIDUAL = 1e-12                                                 # the cost split against Delta (separate roundings)
P5_DROP, P5_SLOT = 0.01, 0.05                                    # prediction 5
SLOTS = ("favorite", "avoid")
KINDS = (("match", hv.MATCH), ("mismatch", ~hv.MATCH))
QUANTITIES = ("V5 g_C1", "V5 g_O", "V5 E", "V6 g_C1", "V6 g_O", "V6 E", "V6-V5 O", "V6-V5 C1")
EPS = hv.EPS
SECONDARY_WALKER = hv.SECONDARY_WALKER
H_KEYS = ["t_H0", "t_H1"]


@dataclasses.dataclass
class CommittedConfig(hv.ValueConfig):
    step9_fmt: str = "checkpoints/extrap/blrT_s{s}_r{r}"


# ---------------------------------------------------------------- the permutation of the commitment

def donors_hash(idx: torch.Tensor, pi: torch.Tensor) -> str:
    """A short hash of (the recipients, their donors), positions in the score set."""
    x = torch.stack([idx, idx[pi]]).to(torch.int64).contiguous().numpy().tobytes()
    return hashlib.sha256(x).hexdigest()[:16]


def permuted_c1(C: torch.Tensor, idx: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    """c1 [N, W] with each recipient idx[i] given its donor idx[pi[i]]'s c1 rescaled to the recipient's RMS (the
    scale computed first: 1.0 exactly under the identity); the other rows kept."""
    Cp = C.clone()
    i_, s_ = idx.to(C.device), idx[pi].to(C.device)
    Cp[i_] = C[s_] * (rms(C[i_]) / rms(C[s_]))
    return Cp


@torch.no_grad()
def commitment_permutations(h, feats: list, E: torch.Tensor, Ts: list, n_invalid: int, src: str, draws: int = DRAWS,
                            seed: int = PERM_SEED) -> dict:
    """The commitment in entry 1's key permuted across the visited trees (feats: [(batch, features)] of a V5 cell; src
    its requirement's source), on the four conditions: per draw, the drop in expected success at H (Ts: the H tables;
    n_invalid as the scoring's), each slot's change in probability on the tree's A per kind (the mean; the mean absolute
    change per tree and condition), the share of donors with the same A, the donors' hash; the mean, min and max over the
    draws. The identity permutation must reproduce the normal outputs bit for bit (identity_equal)."""
    for _, fe in feats:
        if not isinstance(fe["rec"][0], hp.KV) or not torch.equal(fe["vals"][0], fe["vals"][1]):
            raise ValueError("the permutation needs a value-split cell whose values carry no type")
    sizes = [len(fe["vals"][0]) for _, fe in feats]
    C = torch.cat([fe["vals"][0][:, 0] for _, fe in feats])                          # c1 [N, W]
    vis = torch.cat([fe["visited"].cpu() for _, fe in feats]).bool()
    node_A = torch.cat([bt["nodes"][:, 0].cpu() for bt, _ in feats])
    idx = vis.nonzero().squeeze(1)
    n = len(idx)
    normal = hs.head_outputs(h, feats, src, hv.ARM, E)                              # (P, entries, classes, visited)
    was = h.training
    h.eval()

    def moved(pi: torch.Tensor) -> list:
        return list(torch.split(permuted_c1(C, idx, pi), sizes))

    def run(parts: list) -> tuple:
        P, ce, cc = [], [], []
        for i, (bt, fe) in enumerate(feats):
            kt = E[bt["types"] - FIRST_NODE]
            p, e, c = [], [], []
            for r, a in hp.CONDS:
                base = fe["vals"][a]                                                 # (c1, h2, h3)
                hop = torch.cat([parts[i][:, None], base[:, 1:]], 1)
                key = hp.key_entry1(hop, kt[:, a], ref=base[:, :1])                  # the recipient's rms(c1)
                lg, lp = hl.class_lp(h, fe["o1"][(src, r)], hp.KV(key, base), E, bt, False)
                p.append(lp.double().exp())
                e.append(hp.hint_classes(lg, bt["nodes"])[0])
                c.append(lp.argmax(-1))
            P.append(torch.stack(p, 1).cpu())
            ce.append(torch.stack(e, 1).cpu())
            cc.append(torch.stack(c, 1).cpu())
        return torch.cat(P), torch.cat(ce), torch.cat(cc)

    ident = run(moved(torch.arange(n)))
    identity = all(torch.equal(x, y) for x, y in zip(ident, normal[:3]))
    en = hs.rule_scores(*normal[:3], Ts, vis, n_invalid)["expected"]
    Pn = normal[0][vis][:, :, :, hd.A]                                               # [n, 4, 2]
    rows = []
    for d in range(draws):
        s = seed + d
        pi = hr.derangement(n, s)
        Pp, cep, ccp = run(moved(pi))
        ep = hs.rule_scores(Pp, cep, ccp, Ts, vis, n_invalid)["expected"]
        dP = Pp[vis][:, :, :, hd.A] - Pn
        row = {"seed": s, "donors": donors_hash(idx, pi),
               "same_A": float((node_A[idx] == node_A[idx[pi]]).double().mean())}
        row.update({f"drop_{k}": en[k] - ep[k] for k in ("overall", "match", "mismatch")})
        for si, slot in enumerate(SLOTS):
            for kind, sel in KINDS:
                row[f"{slot}_{kind}"] = float(dP[:, sel, si].mean())
                row[f"{slot}_{kind}_abs"] = float(dP[:, sel, si].abs().mean())
        rows.append(row)
    h.train(was)
    keys = [k for k in rows[0] if k not in ("seed", "donors")]
    agg = {k: {"mean": sum(r[k] for r in rows) / len(rows), "min": min(r[k] for r in rows),
               "max": max(r[k] for r in rows)} for k in keys}
    return {"source": src, "n": n, "identity_equal": identity,
            "normal": {**{k: en[k] for k in ("overall", "match", "mismatch")},
                       **{f"{slot}_{kind}": float(Pn[:, sel, si].mean()) for si, slot in enumerate(SLOTS)
                          for kind, sel in KINDS}},
            "draws": rows, "summary": agg}


@torch.no_grad()
def v6_key(h, feats: list) -> dict:
    """V6's first key after the head's normalization (the favorite's merge's fb_norm), on the visited trees and both
    observed types: the largest absolute difference between two trees with the same observed type, the largest absolute
    entry; the range of rms(c1)."""
    norm = h.merges[0].fb_norm
    X, T, R = [], [], []
    for bt, fe in feats:
        v = fe["visited"].bool()
        for a in (0, 1):
            X.append(norm(fe["keys"][a][:, 0].float())[v].double().cpu())
            T.append(bt["types"][:, a][v].cpu())
        R.append(rms(fe["vals"][0][:, 0])[v][:, 0].cpu())
    X, T, R = torch.cat(X), torch.cat(T), torch.cat(R)
    diff = 0.0
    for t in T.unique():
        x = X[T == t]
        diff = max(diff, float((x.max(0).values - x.min(0).values).max()))
    return {"n_types": int(len(T.unique())), "max_diff": diff, "max_abs": float(X.abs().max()) if len(X) else 0.0,
            "rms_c1": {"min": float(R.min()), "median": float(R.median()), "max": float(R.max())} if len(R) else None}


def make_extra(cfg: CommittedConfig):
    """train's extra: step 9's requirement swaps in every cell, the permutations on V5·O and V5·C1, V6's key (refusing to
    write a result if a check fails); the step 9 run, no step 6 or step 5 run."""
    def extra(heads: dict, cell_feats, E: torch.Tensor, res: dict, ctx: dict = None) -> dict:
        out = {"kind": "committed", "step9_run": cfg.step9_fmt.format(s=cfg.seed, r=cfg.replicate), "step6_run": None,
               "step5_run": None,
               "swaps": {c: ht.requirement_swaps(heads[c], cell_feats(c), E, hv.source(c)) for c in CELLS}}
        bad = [(c, k) for c, x in out["swaps"].items() for k, ok in x["checks"].items() if not ok]
        if bad:
            raise RuntimeError(f"the requirement swaps' checks fail: {bad}")
        Ts = hs.set_tables(cell_feats(PERMUTED[0]), H_KEYS)
        out["permutations"] = {c: commitment_permutations(heads[c], cell_feats(c), E, Ts, res["n_invalid"],
                                                          hv.source(c)) for c in PERMUTED}
        bad = [c for c, x in out["permutations"].items() if not x["identity_equal"]]
        if bad:
            raise RuntimeError(f"the identity permutation does not reproduce the normal output: {bad}")
        out["v6_key"] = v6_key(heads[V6O], cell_feats(V6O))
        return out
    return extra


def train(cfg: CommittedConfig, stop_after: int = None) -> dict:
    return hv.train(cfg, stop_after, cells=CELLS, extra=make_extra(cfg))


# ---------------------------------------------------------------- the scores, the criteria, the predictions

def overall(r: dict, c: str) -> float:
    return r["eval"][c]["H"]["expected"]["overall"]


def cost_split(r: dict, o: str, c: str) -> dict:
    """Delta = S_o - S_c (expected overall at H) and its split in three: q dM_off / 4 (matched retries with the favorite
    off), q d(drop) / 4 (the favorite's contribution on matched retries: M - M_off), q dU / 2 (mismatched retries); q the
    visited valid trees' share of the scoring denominator; the residual Delta - the sum."""
    eo, ec = r["eval"][o]["H"], r["eval"][c]["H"]
    q = r["n_score"] / (r["n_score"] + r["n_invalid"])
    d = eo["expected"]["overall"] - ec["expected"]["overall"]
    off = q * (eo["fav_off"]["match"] - ec["fav_off"]["match"]) / 4
    fav = q * (eo["drop_match"] - ec["drop_match"]) / 4
    mis = q * (eo["expected"]["mismatch"] - ec["expected"]["mismatch"]) / 2
    return {"delta": d, "q": q, "matched_off": off, "favorite": fav, "mismatched": mis, "residual": d - (off + fav + mis)}


def seed_scores(r: dict) -> dict:
    """One seed's S per cell, each variant's cost of C1 (S_O - S_C1), the gains, E and V6 - V5 (QUANTITIES)."""
    S = {c: overall(r, c) for c in CELLS}
    q = {}
    for v in NEW:
        o, c = VARIANTS[v]
        q[f"{v} g_C1"], q[f"{v} g_O"] = S[c] - S[V3C], S[o] - S[V3O]
        q[f"{v} E"] = q[f"{v} g_O"] - q[f"{v} g_C1"]
    q["V6-V5 O"], q["V6-V5 C1"] = S[V6O] - S[V5O], S[V6C] - S[V5C]
    return {"replicate": r["replicate"], "S": S, "cost": {v: S[o] - S[c] for v, (o, c) in VARIANTS.items()}, "q": q}


READ_VARIANT = {
    "helps": "Removing the deliberation from the first key helps with the retained requirement and costs nothing with "
             "the exact one.",
    "no_removal": "This key does not remove V3's extra cost with C1.",
    "deliberation": "The deliberation in the key helped with the exact requirement. Any gain with C1 is read against "
                    "that loss, through $E$.",
    "other": "Any other pattern is recorded and examined before it is read."}
READ_BETWEEN = {
    "within": "The first key needs the observation, not the identity of the action.",
    "below": "The action's identity in the key helps.",
    "above": "The observation alone makes a stronger key, possibly because it has the whole key to itself."}


def variant_rows(g_c1: float, g_o: float) -> list:
    """Every row of the first reading table that matches the means (inclusive at ±PARITY); ["other"] when none does."""
    rows = []
    if g_c1 >= PARITY - EPS and abs(g_o) <= PARITY + EPS:
        rows.append("helps")
    if abs(g_c1) <= PARITY + EPS:
        rows.append("no_removal")
    if g_o <= -PARITY + EPS:
        rows.append("deliberation")
    return rows or ["other"]


def between_row(d: float) -> str:
    """The second reading table's row for the mean of S_V6·C1 - S_V5·C1: within ±PARITY (inclusive), below, above."""
    if abs(d) <= PARITY + EPS:
        return "within"
    return "below" if d < 0 else "above"


def permutation_summary(rs: list, c: str) -> dict:
    """A walker's permutation for one V5 cell: per seed the means over the draws; their mean over the seeds; prediction
    5's checks (the mean drop in expected overall <= P5_DROP, one-sided; |the mean signed change| <= P5_SLOT for each
    slot and kind); whether the donors agree across the replicates."""
    seeds = [{k: x["mean"] for k, x in r["permutations"][c]["summary"].items()} for r in rs]
    keys = list(seeds[0])
    mean = {k: sum(s[k] for s in seeds) / len(seeds) for k in keys}
    slots = {f"{slot}_{kind}": abs(mean[f"{slot}_{kind}"]) <= P5_SLOT + EPS for slot in SLOTS for kind, _ in KINDS}
    drop_ok = mean["drop_overall"] <= P5_DROP + EPS
    donors = [[d["donors"] for d in r["permutations"][c]["draws"]] for r in rs]
    return {"seeds": seeds, "mean": mean, "drop_ok": drop_ok, "slots_ok": slots,
            "holds": drop_ok and all(slots.values()), "donors_agree": all(x == donors[0] for x in donors),
            "n": [r["permutations"][c]["n"] for r in rs]}


def verdicts(c: dict) -> dict:
    """The verdicts a reproduction miss could change: predictions 2-6, the readings, the parity marks, usefulness and
    the swap test per cell."""
    return {"predictions": {k: x["met"] for k, x in c["predictions"].items() if k != "1_reproduces"},
            "readings": {w: {"variants": x["readings"], "between": x["between"]} for w, x in c["primary"].items()},
            "parity": {w: x["parity"] for w, x in c["primary"].items()},
            "usefulness": {k: x["met"] for k, x in c["criterion"].items()},
            "swap": {k: x["met"] for k, x in c["secondary"].items()}}


def compare(runs: list, refs: dict = None, substitute: bool = True) -> dict:
    """From the runs' result.json and step 9's runs (refs: {"step9": {run name: result.json}}): per walker the scores,
    the gains, E and V6 - V5 per seed with their means, parity marks and opposing seed effects; the readings; the cost
    splits; each variant's cost against step 9's stage A cost; the criteria per cell; the swap test; the permutation;
    the reproduction; predictions 1-6. If a reproduction check fails (substitute): the verdicts recomputed with step 9's
    V3 scores in place of the job's, and the verdicts that change."""
    refs = refs or {}
    by = {}
    for r in runs:
        by.setdefault(r["seed"], []).append(r)
    walkers = sorted(by)
    rs_ = {w: sorted(by[w], key=lambda r: r["replicate"]) for w in walkers}
    ref = lambda r: refs.get("step9", {}).get(os.path.basename((r.get("step9_run") or "").rstrip("/")))  # noqa: E731
    crit, sec, primary, split, hist, perm = {}, {}, {}, {}, {}, {}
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
        seeds = [seed_scores(r) for r in rs_[w]]
        n = len(seeds)
        mean = {k: sum(s["q"][k] for s in seeds) / n for k in QUANTITIES}
        mean_cost = {v: sum(s["cost"][v] for s in seeds) / n for v in VARIANTS}
        parity = {k: abs(m) <= PARITY + EPS for k, m in mean.items()}
        opposing = {k: any(s["q"][k] > PARITY + EPS for s in seeds) and any(s["q"][k] < -PARITY - EPS for s in seeds)
                    for k in QUANTITIES}
        readings = {v: variant_rows(mean[f"{v} g_C1"], mean[f"{v} g_O"]) for v in NEW}
        primary[w] = {"seeds": seeds, "mean": mean, "mean_cost": mean_cost, "parity": parity, "opposing": opposing,
                      "readings": readings, "between": between_row(mean["V6-V5 C1"])}
        sp = {v: [cost_split(r, o, c) for r in rs_[w]] for v, (o, c) in VARIANTS.items()}
        split[w] = {v: {"seeds": x, "mean": {k: sum(y[k] for y in x) / n
                                             for k in ("delta", "matched_off", "favorite", "mismatched")},
                        "max_residual": max(abs(y["residual"]) for y in x)} for v, x in sp.items()}
        hs_ = []
        for r, s in zip(rs_[w], seeds):
            s9 = ref(r)
            if s9 is None:
                hs_.append({"replicate": r["replicate"], "found": False})
                continue
            z = cost_split(s9, *STEP9_A)
            hs_.append({"replicate": r["replicate"], "found": True, "device": r["device"], "step9_device": s9["device"],
                        "same_device": r["device"] == s9["device"], "delta_A": z["delta"], "split_A": z,
                        "minus_A": {v: s["cost"][v] - z["delta"] for v in VARIANTS}})
        found = [x for x in hs_ if x["found"]]
        hist[w] = {"seeds": hs_, "mean": ({"delta_A": sum(x["delta_A"] for x in found) / len(found),
                                           **{v: sum(x["minus_A"][v] for x in found) / len(found) for v in VARIANTS}}
                                          if found else None)}
        perm[w] = {c: permutation_summary(rs_[w], c) for c in PERMUTED}
    repro = []
    for r in runs:
        s9 = ref(r)
        repro.append({"run": r["run"], **{c: hv.reproduces(r, s9, c, STEP9_CELL[c], False) if s9 else None
                                          for c in (V3O, V3C)}})
    P = {}
    xs = [x[c] for x in repro for c in (V3O, V3C)]
    P["1_reproduces"] = {"met": None if any(x is None for x in xs) else all(x["holds"] for x in xs)}
    p2 = {w: {v: primary[w]["mean"][f"{v} g_O"] for v in NEW} for w in walkers}
    P["2_oracle_parity"] = {"means": p2, "met": all(abs(m) <= PARITY + EPS for x in p2.values() for m in x.values())}
    p3 = {w: primary[w]["mean"]["V5 g_C1"] for w in walkers}
    P["3_v5_c1"] = {"means": p3, "met": all(m >= PARITY - EPS for m in p3.values())}
    p4 = {w: primary[w]["mean"]["V6-V5 C1"] for w in walkers}
    P["4_v6_vs_v5"] = {"means": p4, "met": all(m >= -PARITY - EPS for m in p4.values())}
    P["5_permutation"] = {"checks": {f"s{w} {c}": perm[w][c]["holds"] for w in walkers for c in PERMUTED},
                          "met": all(perm[w][c]["holds"] for w in walkers for c in PERMUTED)}
    if SECONDARY_WALKER in walkers:
        m5, m6 = sec[(SECONDARY_WALKER, V5C)]["met"], sec[(SECONDARY_WALKER, V6C)]["met"]
        P["6_swap_s1"] = {"V5·C1": m5, "V6·C1": m6, "met": m5 and m6}
    else:
        P["6_swap_s1"] = {"V5·C1": None, "V6·C1": None, "met": None}
    out = {"criterion": {f"s{w} {c}": x for (w, c), x in crit.items()},
           "secondary": {f"s{w} {c}": x for (w, c), x in sec.items()}, "primary": primary, "cost_split": split,
           "residual_ok": all(split[w][v]["max_residual"] <= RESIDUAL for w in walkers for v in VARIANTS),
           "historical": hist, "permutation": perm, "reproduction": repro, "predictions": P,
           "devices": {r["run"]: r["device"] for r in runs}, "substituted": None}
    if substitute and any(x is not None and x["holds"] is False for x in xs):
        sub = []
        for r in runs:
            s9 = ref(r)
            x = copy.deepcopy(r)
            if s9 is not None:
                for c in (V3O, V3C):
                    x["eval"][c] = copy.deepcopy(s9["eval"][STEP9_CELL[c]])
            sub.append(x)
        alt = compare(sub, refs, substitute=False)
        a, b = verdicts(out), verdicts(alt)
        changed = {k: {"job": a[k], "step9": b[k]} for k in a if a[k] != b[k]}
        out["substituted"] = {"verdicts": b, "changed": changed}
    return out


# ---------------------------------------------------------------- the report

def print_measures(r: dict) -> None:
    """Per cell: the matched retry success with the favorite off, the avoid slot's mass on A on matched failures,
    attention on entry 1 and the requirement swaps (step 9's rows); the permutation; V6's key."""
    print("Per cell (at H): the matched retry success with the favorite off; the avoid slot's mass on A on matched "
          "failures:")
    print("| head set | matched retry, favorite off | avoid slot's mass on A, matched |")
    print("|---|---|---|")
    for c in CELLS:
        cm = r["classes"][c]["disfavorite"]
        av = sum(cm[i]["A"] for i in range(4) if bool(hv.MATCH[i])) / int(hv.MATCH.sum())
        print(f"| {LABEL[c]} | {r['eval'][c]['H']['fav_off']['match']:.4f} | {av:.4f} |")
    print("The requirement swaps (per kind of the original condition: the favorite's mass on A, the change from the "
          "original; attention on entry 1 per copy (favorite, disfavorite) and feedback head (0, 1), h1 head marked *):")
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
    print("- checks: " + "; ".join(f"{LABEL[c]} " + ", ".join(f"{k} {'yes' if ok else 'no'}"
                                                             for k, ok in x["checks"].items())
                                   for c, x in r["swaps"].items()))
    print(f"The permutation of the commitment in V5's key (mean [min, max] over {DRAWS} draws; drop = normal - "
          "permuted expected success at H; a slot's change = permuted - normal probability on the tree's A, the mean "
          "absolute change per tree and condition in parentheses):")
    for c, x in r["permutations"].items():
        s = x["summary"]
        g = lambda k: f"{s[k]['mean']:+.5f} [{s[k]['min']:+.5f}, {s[k]['max']:+.5f}]"  # noqa: E731
        print(f"- {LABEL[c]} ({x['n']} trees; identity {'bit for bit' if x['identity_equal'] else '**differs**'}; "
              f"normal S {x['normal']['overall']:.4f}): drop overall {g('drop_overall')}, matched {g('drop_match')}, "
              f"mismatched {g('drop_mismatch')}; "
              + "; ".join(f"{slot} {kind} {g(f'{slot}_{kind}')} ({s[f'{slot}_{kind}_abs']['mean']:.5f})"
                          for slot in SLOTS for kind, _ in KINDS)
              + f"; same A {s['same_A']['mean']:.4f}; donors " + ", ".join(d["donors"] for d in x["draws"]))
    k = r["v6_key"]
    rc = k["rms_c1"]
    print(f"V6's first key after the head's normalization: largest difference within an observed type "
          f"{k['max_diff']:.2e} ({k['n_types']} types; largest entry {k['max_abs']:.3f}); rms(c1) "
          + ("–" if rc is None else f"{rc['min']:.4f} / {rc['median']:.4f} / {rc['max']:.4f} (min / median / max)"))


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
        print_measures(r)
    refs = {}
    for r in runs:
        p = r.get("step9_run")
        x = _load(p)
        if x is not None:
            refs.setdefault("step9", {})[os.path.basename(p.rstrip("/"))] = x
    c = compare(runs, refs)
    P = c["predictions"]
    met = lambda x: "–" if x is None else ("met" if x else "missed")  # noqa: E731
    pm = lambda k, w: ("parity" if c["primary"][w]["parity"][k] else "outside ±1 point") + (  # noqa: E731
        "; **opposing seed effects**" if c["primary"][w]["opposing"][k] else "")

    def rp(x):
        if x is None:
            return "not found"
        return (f"{'same' if x['same_device'] else 'different'} device ({x['device']}), "
                + ("equal" if x["equal"] else format(x["difference"], "+.5f")) + f": {'holds' if x['holds'] else 'fails'}")
    print("\n**Devices:** " + "; ".join(f"{k} {v}" for k, v in c["devices"].items()))
    print(f"\n**The reproduction** (V3·O and V3·C1 against step 9's: equal where the device names match exactly, else "
          f"within {hv.REPRO} in expected overall at H):")
    for x in c["reproduction"]:
        print(f"- {x['run']}: V3·O {rp(x[V3O])}; V3·C1 {rp(x[V3C])}")
    print("\n**The scores** (S: expected overall at H; g_C1 = S_v·C1 - S_V3·C1, g_O = S_v·O - S_V3·O, E = g_O - g_C1; "
          "the means from unrounded values; parity: a mean within ±1 point, inclusive; opposing: a seed above +1 point "
          "and another below -1):")
    for w, x in c["primary"].items():
        for s in x["seeds"]:
            print(f"- long s{w} r{s['replicate']}: S " + ", ".join(f"{LABEL[k]} {v:.4f}" for k, v in s["S"].items())
                  + "; " + ", ".join(f"{k} {v:+.5f}" for k, v in s["q"].items()))
        print(f"- long s{w} means: " + "; ".join(f"{k} {x['mean'][k]:+.5f} ({pm(k, w)})" for k in QUANTITIES))
    print("\n**The readings** (per walker and new variant, on the means; every row that matches):")
    for w, x in c["primary"].items():
        for v, rows in x["readings"].items():
            print(f"- long s{w} {v}: " + " / ".join(READ_VARIANT[k] for k in rows))
        print(f"- long s{w}, V6 against V5 with C1 ({x['mean']['V6-V5 C1']:+.5f}): {READ_BETWEEN[x['between']]}")
    print("\n**The cost of C1 per variant, split in three** (Delta = S_O - S_C1 = matched with the favorite off + the "
          "favorite's contribution on matched retries + mismatched):")
    for w, x in c["cost_split"].items():
        for v, y in x.items():
            print(f"- long s{w} {v}: " + "; ".join(
                f"r{i} {z['delta']:+.5f} = {z['matched_off']:+.5f} + {z['favorite']:+.5f} + {z['mismatched']:+.5f}"
                for i, z in enumerate(y["seeds"]))
                  + f"; mean {y['mean']['delta']:+.5f} = {y['mean']['matched_off']:+.5f} + {y['mean']['favorite']:+.5f} + "
                    f"{y['mean']['mismatched']:+.5f}; largest residual {y['max_residual']:.1e}")
    print(f"- the split adds up to Delta within {RESIDUAL:.0e}: {'yes' if c['residual_ok'] else '**no**'}")
    print("\n**Against step 9's stage A cost** (reported, across jobs: Delta_A = S_A·O - S_A·C1 in step 9's job of the "
          "same walker and replicate; each variant's cost minus Delta_A; a different device flagged):")
    for w, x in c["historical"].items():
        for y in x["seeds"]:
            if not y["found"]:
                print(f"- long s{w} r{y['replicate']}: step 9's run not found")
                continue
            z = y["split_A"]
            print(f"- long s{w} r{y['replicate']}: Delta_A {y['delta_A']:+.5f} = {z['matched_off']:+.5f} + "
                  f"{z['favorite']:+.5f} + {z['mismatched']:+.5f}; " + ", ".join(f"{v} {m:+.5f}"
                                                                          for v, m in y["minus_A"].items())
                  + (f" (same device, {y['device']})" if y["same_device"] else
                     f" (**different devices**: {y['device']} here, {y['step9_device']} in step 9)"))
        if x["mean"]:
            print(f"- long s{w} mean: Delta_A {x['mean']['delta_A']:+.5f}; " + ", ".join(
                f"{v} {x['mean'][v]:+.5f}" for v in VARIANTS))
    print(f"\n**Usefulness** (at H: expected overall >= {hs.LINE} and the favorite-off drop on matched retries >= G / 2 "
          f"in the same seed, in at least {hs.SEEDS_NEEDED} of 3 seeds; within {ho.NEAR_LINE} of a line: marked * with "
          "the margins):")
    for k, x in c["criterion"].items():
        w, cell = k.split(" ")
        print(f"- {w} {LABEL[cell]}: " + " / ".join(
            ("yes" if m else "no") + (f"* ({g['overall']:+.8f}, {g['drop']:+.8f})" if g["near"] else "")
            for m, g in zip(x["meets"], x["margins"])) + f" ({x['count']}): {'meets' if x['met'] else 'does not meet'}")
    print(f"\n**Conditioning, the swap test** (the swap lowers mismatched acceptance by >= C / 2 in at least "
          f"{hs.SEEDS_NEEDED} of 3 seeds; read on long s1, s0 reported):")
    for k, x in c["secondary"].items():
        w, cell = k.split(" ")
        print(f"- {w} {LABEL[cell]}: loss " + ", ".join(f"{a:+.4f}" for a in x["loss"]) + " against C / 2 "
              + ", ".join(f"{b / 2:.4f}" for b in x["C"]) + f" ({x['count']}): {'meets' if x['met'] else 'does not meet'}"
              + ("" if x["read"] else " (reported)"))
    print(f"\n**The permutation across replicates** (per walker and V5 cell: the mean over the seeds of the means over "
          f"the draws; prediction 5: the drop <= {P5_DROP}, |each slot's mean change| <= {P5_SLOT} per kind):")
    for w, x in c["permutation"].items():
        for cell, y in x.items():
            m = y["mean"]
            print(f"- long s{w} {LABEL[cell]}: drop {m['drop_overall']:+.5f} (matched {m['drop_match']:+.5f}, "
                  f"mismatched {m['drop_mismatch']:+.5f}); "
                  + "; ".join(f"{slot} {kind} {m[f'{slot}_{kind}']:+.5f} (mean absolute {m[f'{slot}_{kind}_abs']:.5f})"
                              for slot in SLOTS for kind, _ in KINDS)
                  + f"; same A {m['same_A']:.4f}; donors {'agree' if y['donors_agree'] else '**differ**'} across the "
                    f"replicates (n {', '.join(str(n) for n in y['n'])}): {'holds' if y['holds'] else 'fails'}")
    print("\n**The predictions:**")
    print(f"1. V3·O and V3·C1 reproduce step 9: {met(P['1_reproduces']['met'])}")
    print("2. Oracle parity (the mean of g_O within ±1 point for V5 and V6 on both walkers): " + "; ".join(
        f"long s{w} " + ", ".join(f"{v} {m:+.5f}" for v, m in x.items()) for w, x in P["2_oracle_parity"]["means"].items())
        + f" — {met(P['2_oracle_parity']['met'])}")
    print("3. V5 helps with C1 (the mean of V5's g_C1 >= +1 point on both walkers): " + "; ".join(
        f"long s{w} {m:+.5f}" for w, m in P["3_v5_c1"]["means"].items()) + f" — {met(P['3_v5_c1']['met'])}")
    print("4. V6 at least matches V5 with C1 (the mean of S_V6,C1 - S_V5,C1 >= -1 point on both walkers): " + "; ".join(
        f"long s{w} {m:+.5f}" for w, m in P["4_v6_vs_v5"]["means"].items()) + f" — {met(P['4_v6_vs_v5']['met'])}")
    print("5. The permutation has little effect: " + "; ".join(
        f"long {k.split(' ')[0]} {LABEL[k.split(' ')[1]]} {'holds' if v else 'fails'}"
        for k, v in P["5_permutation"]["checks"].items())
          + f" — {met(P['5_permutation']['met'])}")
    p6 = P["6_swap_s1"]
    print(f"6. V5·C1 and V6·C1 pass the swap test on long s1: V5·C1 {met(p6['V5·C1'])}, V6·C1 {met(p6['V6·C1'])} — "
          f"{met(p6['met'])}")
    if c["substituted"] is not None:
        ch = c["substituted"]["changed"]
        print("\n**A reproduction check fails:** the verdicts recomputed with step 9's V3 scores "
              + ("change: " + "; ".join(f"{k}: {v['job']} -> {v['step9']}" for k, v in ch.items()) if ch
                 else "are the same"))
    return c


# ---------------------------------------------------------------- the command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    for f in dataclasses.fields(CommittedConfig):
        typ = {"int": int, "float": float}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
        p.add_argument(f"--{f.name}", type=typ, default=None)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    train(CommittedConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(CommittedConfig)
                             if getattr(a, f.name) is not None}))


if __name__ == "__main__":
    main()
