"""Deliberation or commitment in the value of the first decision? (docs/Deliberation_and_commitment.md, discussion
draft 3, the reference; looped_lm/extrap/README.md, "Hintable walker, step 7": the decisions, the handoff job and its
checks, the criteria, the predictions and the readings).

    python -m looped_lm.extrap.hint_value --mode handoff --walker_seeds 0,1
        (one job: per walker, the hintable walker's own first walk recomputed on step 5's pool, score and check trees
         with the handoff after the step that decodes A captured (c1, own_handoff.pt beside own.pt); the checks against
         the own record and the handoff's definition; cos(E_hw(A), E_A(A)); the head-form probe for A at c1 and at
         c1 + e1 (own_handoff.json); the gate)
    python -m looped_lm.extrap.hint_value --handoff_report checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
    python -m looped_lm.extrap.hint_value --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \\
        --pool checkpoints/extrap/blrSpool_s0 --seed 0 --replicate 0 --run_name blrV_s0_r0
    python -m looped_lm.extrap.hint_value --report RUN_DIR [RUN_DIR ...]

c1: the vector the hintable walker hands to its next iteration after iteration 2 (the step that decodes A): its own
embedding of A rescaled to rms(s1) (frozen.handoff_vector, hard handoff), the first argument of inject_input at
iteration 3, whose output W_inj [c1; e_q] is that iteration's input.

Training (one job per walker and head seed; step 6's pool permutation, initialization, schedule and clipping; all head
sets on the same batches, independent merges, the oracle requirement, the main arm, J_new at H): four head sets whose
keys are step 6's (h1 + e1, h2, h3: e1 = rms(h1) unit(E_A(type)), hint_pilot.key_entry1) and whose values differ only
at the first entry:
    stageA_ref   the stage A record, values = keys (step 6's stageA_oracle_main_indep)
    own_v1_h1e1  the own record, values = keys (step 6's own_oracle_main_indep)
    own_v2_c1e1  the own keys; values (c1 + e1, h2, h3), e1 = rms(c1) unit(E_A(type))
    own_v3_c1    the own keys; values (c1, h2, h3)
The reference and variant 1 run the original head unchanged (one record for keys and values); variants 2 and 3 a
hint_pilot.KV. Scored on the 2,000 score trees (step 6's scores and the swap test, with G and C), with the key-only
flip (every cell) and the value-only flip (the cells whose value carries the type), and the coin split of the
favorite's mass on A and of the matched retry success.

Step 8 (hint_raw.py) trains three of these cells and a fourth, own_v4_h1 (the own keys; values (h1, h2, h3), the raw
h1), through train's cells and extra arguments; with their defaults, step 7's job is unchanged. Step 9
(hint_retained.py) adds two cells that read C1's o' instead of the oracle's (SOURCE_OF): stageA_ret (stageA_ref's
record, step 6's stageA_c1_main_indep) and own_v3_ret (own_v3_c1's keys and values); every other cell reads the
oracle's. Step 10 (hint_committed.py) adds four cells whose keys differ from own_v3_c1's at the first entry alone
(KEYED), values (c1, h2, h3): own_v5_c1 and own_v5_ret (entry 1's key c1 + rms(c1) unit(E_A(type)), key_entry1 on c1)
and own_v6_c1 and own_v6_ret (rms(c1) unit(E_A(type)) alone), the _ret cells with C1's o'.
"""
import argparse
import dataclasses
import json
import os
import statistics
import sys
import time

import torch
from torch.utils.data import DataLoader

from .data import isolation
from .exclusion import _f, _unit, load_walker
from .frozen import frozen_readout, handoff_vector, rms, walk_ids
from .retention_data import FIRST_NODE, collate
from . import hint_data as hd
from . import hint_forest as hf
from . import hint_indep as hi
from . import hint_learned as hl
from . import hint_merge as hm
from . import hint_own as ho
from . import hint_pilot as hp
from . import hint_stoch as hs
from . import hint_walker as hw

CELLS = ("stageA_ref", "own_v1_h1e1", "own_v2_c1e1", "own_v3_c1")
SPLIT = {"stageA_ref": False, "own_v1_h1e1": False, "own_v2_c1e1": True, "own_v3_c1": True,   # a KV record
         "own_v4_h1": True, "stageA_ret": False, "own_v3_ret": True,
         "own_v5_c1": True, "own_v5_ret": True, "own_v6_c1": True, "own_v6_ret": True}
VALUE_TYPED = {"stageA_ref": True, "own_v1_h1e1": True, "own_v2_c1e1": True, "own_v3_c1": False, "own_v4_h1": False,
               "stageA_ret": True, "own_v3_ret": False,
               "own_v5_c1": False, "own_v5_ret": False, "own_v6_c1": False, "own_v6_ret": False}
STAGE_A = ("stageA_ref", "stageA_ret")                          # the cells on the stage A record
SOURCE, ARM = "oracle", "main"
SOURCE_OF = {"stageA_ret": "c1", "own_v3_ret": "c1",             # step 9: C1's o' (hint_pilot.first_merge, variant c1)
             "own_v5_ret": "c1", "own_v6_ret": "c1"}             # step 10
KEYED = {"own_v5_c1": "v5", "own_v5_ret": "v5", "own_v6_c1": "v6", "own_v6_ret": "v6"}   # step 10: entry 1's key


def source(cell: str) -> str:
    """The requirement a cell's o' carries: C1's retained state for step 9's two cells, else the oracle's."""
    return SOURCE_OF.get(cell, SOURCE)
STEP6_CELL = {"stageA_ref": "stageA_oracle_main_indep", "own_v1_h1e1": "own_oracle_main_indep"}
STEP5_CELL = hs.hs_name(("oracle", "main", "indep", "new", "H"))
HANDOFF_PT, HANDOFF_JSON = "own_handoff.pt", "own_handoff.json"
GATE = 0.9
PROBE_SETTINGS = ("c1", "c1_e1")                                 # the raw handoff, the type added as the head sees it
P3_GAIN = 0.05
H_CUT = ho.H_CUT
EPS = 1e-9
MATCH = ho.MATCH
REPRO = ho.REPRO_OVERALL


# ---------------------------------------------------------------- the handoff job

@torch.no_grad()
def handoff_walks(wm, prompt: torch.Tensor, X: torch.Tensor, n: int, iso: bool, amp: bool, bs: int, dev) -> dict:
    """The first walk (query X, empty, empty) as hint_own.own_walks computes it (the same calls, in chunks of bs), with
    the handoff after iteration 2 captured at inject_input: {dec [N, n] tokens, hs [N, 3, W] (h1-h3, as own_walks'),
    c1 [N, W] fp32, tok [N] (the token handed over: iteration 2's decode), and per tree c1_equal (c1 equals the walker's
    embedding of tok rescaled to rms(s1) in the dtype of the iteration-2 state, handoff_vector's computation
    recomputed: bit for bit), input_equal
    (inject_input(c1, e_q), recomputed, equals iteration 3's input: bit for bit), the largest absolute differences}."""
    if n < max(ho.OWN_ITERS):
        raise ValueError(f"n_max = {n}: the record needs {max(ho.OWN_ITERS)} iterations")
    q0 = torch.stack([X, torch.full_like(X, hf.HINT_EMPTY), torch.full_like(X, hf.HINT_EMPTY)], -1)[:, None]
    wids = walk_ids(wm.config.vocab_size, dev, True)
    out = {k: [] for k in ("dec", "hs", "c1", "tok", "c1_equal", "input_equal", "c1_diff", "input_diff")}
    orig = wm.inject_input
    for i0 in range(0, len(prompt), bs):
        tok, qpos = hf.with_queries(prompt[i0:i0 + bs], q0[i0:i0 + bs])
        tok = tok.to(dev)
        lps, hk, calls, keep = [], [], [], {}

        def readout(k, h):
            lps.append(wm.head(h)[..., wids].float().log_softmax(-1))
            if k in ho.OWN_ITERS:
                hk.append(h[:, 0].float())

        def capture(v, e):
            x = orig(v, e)
            calls.append((v, e, x))
            return x
        pos = qpos.to(tok.device)[None].expand(len(tok), -1)
        wm.inject_input = capture
        try:
            with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
                frozen_readout(wm, tok, pos, n, readout, hf.query_mask(tok, iso), "hard", None, keep=keep,
                               dead_end=True)
        finally:
            del wm.inject_input
        lp = torch.stack(lps, 2)                                                    # [B, 1, n, V]
        dec = wids[lp.argmax(-1)][:, 0]                                             # [B, n]
        v, e, x3 = calls[1]                                                         # iteration 3's input
        s1, s2 = keep["states"][0], keep["states"][1]
        with torch.autocast(device_type=tok.device.type, dtype=torch.bfloat16, enabled=amp):
            # as frozen_readout calls it after iteration 2: scaled to rms(s1), cast to the dtype of s2, the state it
            # hands over from (bf16 under autocast, while s1 is fp32)
            ref = handoff_vector(wm, "hard", s2, None, rms(s1).detach(), teacher=dec[:, 1, None, None], k=1,
                                 dead_end=True)
            x3r = wm.inject_input(ref, e)
        out["dec"].append(dec.cpu())
        out["hs"].append(torch.stack(hk, 1).cpu())
        out["c1"].append(v[:, 0].float().cpu())
        out["tok"].append(dec[:, 1].cpu())
        out["c1_equal"].append((v == ref).flatten(1).all(1).cpu())
        out["input_equal"].append((x3 == x3r).flatten(1).all(1).cpu())
        out["c1_diff"].append((v.float() - ref.float()).abs().flatten(1).amax(1).cpu())
        out["input_diff"].append((x3.float() - x3r.float()).abs().flatten(1).amax(1).cpu())
    return {k: torch.cat(x) for k, x in out.items()}


def handoff_checks(H: dict, R: dict) -> dict:
    """One tree set's checks (H: handoff_walks' output; R: the own record's set, own.pt): the trees whose decodes differ
    from the record's (none allowed), whose handed-over token isn't the record's A on a valid first walk (none), whose
    c1 or iteration-3 input isn't reproduced bit for bit (none); the record's states recomputed (equal, or the largest
    difference)."""
    v = R["valid"]
    dd = int((H["dec"].long() != R["dec"].long()).any(1).sum())
    ad = int((H["tok"][v].long() != R["nodes"][v, 0].long()).sum())
    hsd = float((H["hs"] - R["hs"]).abs().max()) if len(R["hs"]) else 0.0
    out = {"n": len(v), "n_valid": int(v.sum()), "dec_differ": dd, "A_differ": ad,
           "c1_unequal": int((~H["c1_equal"]).sum()), "c1_max_diff": float(H["c1_diff"].max()) if len(v) else 0.0,
           "input_unequal": int((~H["input_equal"]).sum()),
           "input_max_diff": float(H["input_diff"].max()) if len(v) else 0.0,
           "hs_equal": bool(torch.equal(H["hs"], R["hs"])), "hs_max_diff": hsd}
    out["exact"] = out["dec_differ"] == 0 and out["A_differ"] == 0 and out["c1_unequal"] == 0 and \
        out["input_unequal"] == 0
    return out


@dataclasses.dataclass
class HandoffConfig:
    walker_seeds: str = "0,1"
    hint_walker_fmt: str = "checkpoints/extrap/blrW_long_s{s}"
    walker_fmt: str = "checkpoints/extrap/blrA_s{s}"
    pool_fmt: str = "checkpoints/extrap/blrSpool_s{s}"
    walker_step: int = 0
    cutoff: float = H_CUT
    pool_trees: int = 100000
    fit_bs: int = 1024
    max_epochs: int = 50
    fit_lr: float = 1e-3
    stop_tol: float = 1e-4
    l2: float = 1e-3
    perm_seed: int = 0
    num_workers: int = 4
    device: str = "cuda"
    eval_bs: int = 256

    def seeds(self) -> list:
        return [int(s) for s in self.walker_seeds.split(",") if s.strip()]

    def diag(self) -> ho.DiagConfig:
        """The probe's fit settings (step 6's head-form probe, target A)."""
        return ho.DiagConfig(pool_trees=self.pool_trees, fit_bs=self.fit_bs, max_epochs=self.max_epochs,
                             fit_lr=self.fit_lr, stop_tol=self.stop_tol, l2=self.l2, perm_seed=self.perm_seed,
                             target="A")


def handoff_probes(c1_score: torch.Tensor, sc: dict, c1_pool: torch.Tensor, pl: dict, E: torch.Tensor, W: int,
                   cfg: HandoffConfig, dev) -> dict:
    """The head-form probe for A at c1 (raw) and at c1 + e1 (A's type added as key_entry1 adds it), against the stage A
    name embeddings E with A among the tree's seven names: fit on the pool trees (pl, c1_pool), scored on the score trees
    (sc, c1_score); errors split by the coin."""
    dc = cfg.diag()
    ti = ho.TARGET_INDEX["A"]
    out = {}
    for st in PROBE_SETTINGS:
        typed = st == "c1_e1"
        X, C, tree = ho.rows_of(c1_score, sc["types"], sc["nodes"], sc["x"], E, E, typed)

        def make(ix, typed=typed):
            ix = ix.to(dev)
            return ho.rows_of(c1_pool[ix], pl["types"][ix], pl["nodes"][ix], pl["x"][ix], E, E, typed)
        P, info = ho.pool_fit(make, len(pl["x"]), W, dc, dev)
        with torch.no_grad():
            loss_s, scs = ho.ce_of(P, X, C, dc.l2, ti)
        out[st] = {**ho.split_errors(scs.argmax(-1) == ti, sc["coin"][tree]), **info, "loss_score": float(loss_s)}
    return out


def pool_rows(seed: int, n: int, Pool: dict, c1_pool: torch.Tensor, edges: int, nt: int, cfg: HandoffConfig, dev):
    """The pool trees 0 ... n - 1 with a valid first walk (their episodes regenerated as in training): ({types, nodes,
    x} on dev, c1 [M, W] on dev)."""
    parts, got = {"types": [], "nodes": [], "x": [], "c1": []}, {}
    loader = DataLoader(ho.IndexChunks(seed, n, cfg.eval_bs, edges, nt), batch_size=None, num_workers=cfg.num_workers,
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    for bt in loader:
        idx = bt.pop("index")
        if not torch.equal(bt["x"].long(), Pool["x"][idx]):
            raise ValueError("the pool's trees and the regenerated episodes differ")
        keep = Pool["valid"][idx]
        bb = hl.relabel(bt, Pool["nodes"][idx], Pool["valid"][idx])
        got[int(idx[0])] = (bb["types"][keep], bb["nodes"][keep], bb["x"][keep].long(), c1_pool[idx][keep])
    for j in sorted(got):
        for k, x in zip(("types", "nodes", "x", "c1"), got[j]):
            parts[k].append(x)
    pl = {k: torch.cat(x).to(dev) for k, x in parts.items()}
    return {k: pl[k] for k in ("types", "nodes", "x")}, pl["c1"].float()


def cosines(Ehw: torch.Tensor, EA: torch.Tensor, A: torch.Tensor) -> dict:
    """cos(E_hw(A), E_A(A)) over the trees (A: their A tokens): the mean, the smallest, the largest; and over the node
    names."""
    c = torch.nn.functional.cosine_similarity(Ehw[A - FIRST_NODE].double(), EA[A - FIRST_NODE].double(), dim=-1)
    a = torch.nn.functional.cosine_similarity(Ehw.double(), EA.double(), dim=-1)
    st = lambda x: {"n": len(x), **({k: float(getattr(x, k)()) if len(x) else None for k in ("mean", "min", "max")})}  # noqa: E731
    return {"trees": st(c), "names": st(a)}


def build_handoff(cfg: HandoffConfig) -> dict:
    """Per walker seed: own_handoff.pt (c1 and its token for the pool's, score and check trees) and own_handoff.json
    (the checks, the cosines, the probes, the gate) in step 5's pool run; then the tables, printed."""
    dev = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    amp = dev.type == "cuda"
    out = {}
    for s in cfg.seeds():
        pd = cfg.pool_fmt.format(s=s)
        rp = os.path.join(pd, HANDOFF_JSON)
        if os.path.exists(rp):
            print(f"{pd}: handoff done ({rp})", flush=True)
            with open(rp) as f:
                out[s] = json.load(f)
            continue
        t0 = time.time()
        P = torch.load(os.path.join(pd, "pool.pt"), map_location="cpu", weights_only=False)
        SETS = torch.load(os.path.join(pd, "sets.pt"), map_location="cpu", weights_only=False)
        OWN, info = ho.load_own(pd, int(P["meta"]["size"]))
        m = P["meta"]
        hwd = cfg.hint_walker_fmt.format(s=s)
        if os.path.basename(m["hint_walker"].rstrip("/")) != os.path.basename(hwd.rstrip("/")) or m["seed"] != s:
            raise ValueError(f"{pd}: built with {m['hint_walker']} (seed {m['seed']}), not {hwd} (seed {s})")
        wm, n, iso, t, data, _ = hl.load_hint_walker(hwd, dev)
        edges, nt = t["edges"], data.num_targets
        pool_bs, walker_bs, size = m["config"]["pool_bs"], m["config"]["walker_bs"], m["size"]
        loader = DataLoader(hd.EpisodeStream(s, pool_bs, 0, edges, nt, "deterministic"), batch_size=None,
                            num_workers=cfg.num_workers, prefetch_factor=4 if cfg.num_workers > 0 else None)
        it = iter(loader)
        parts = {}
        nb = size // pool_bs
        for j in range(nb):
            b = next(it)
            if not torch.equal(b["x"].long(), P["x"][j * pool_bs:(j + 1) * pool_bs]):
                raise ValueError(f"{pd}: the pool's trees and the regenerated batch {j} differ")
            for k, x in handoff_walks(wm, hf.pilot_prompt(b["tok"]), b["x"].long(), n, iso, amp, walker_bs, dev).items():
                parts.setdefault(k, []).append(x)
            if (j + 1) % max(1, nb // 16) == 0 or j + 1 == nb:
                print(f"handoff s{s}: {(j + 1) * pool_bs:,} of {size:,} trees, {(time.time() - t0) / 60:.1f} min",
                      flush=True)
        Hs = {"pool": {k: torch.cat(v) for k, v in parts.items()}}
        trees = {}
        for key in ("score", "check"):
            st = SETS[key]
            trees[key] = hd.episode_set(st["seed"], st["size"], edges, nt, "deterministic")
            Hs[key] = handoff_walks(wm, hf.pilot_prompt(trees[key]["tok"]), trees[key]["x"].long(), n, iso, amp,
                                    walker_bs, dev)
        walk_minutes = (time.time() - t0) / 60
        checks = {k: handoff_checks(Hs[k], OWN[k]) for k in ho.SET_NAMES}
        Ehw = hp.name_embeddings(wm)
        del wm
        model, ta, _, _, wstep = load_walker(cfg.walker_fmt.format(s=s), dev, cfg.walker_step)
        EA = hp.name_embeddings(model)
        vp = OWN["pool"]["valid"]
        cos = cosines(Ehw.cpu(), EA.cpu(), OWN["pool"]["nodes"][vp, 0].long())
        # the probe: fit on the pool trees 0 ... pool_trees - 1 with a valid first walk, scored on the score trees'
        S = SETS["score"]
        v = S["valid"]
        tr = hl.relabel(trees["score"], S["nodes"], v)
        sc = {"types": tr["types"][v].to(dev), "nodes": tr["nodes"][v].to(dev), "x": tr["x"][v].long().to(dev),
              "coin": (S["share"][v, ho.COIN_PID] < cfg.cutoff).to(dev)}
        npool = min(cfg.pool_trees, size)
        pl, c1p = pool_rows(s, npool, P, Hs["pool"]["c1"], edges, nt, cfg, dev)
        if len(pl["x"]) and bool(v.any()):
            probes = handoff_probes(Hs["score"]["c1"][v].to(dev), sc, c1p, pl, EA, model.config.width, cfg, dev)
            gate = all(x["accuracy"] >= GATE - EPS for x in probes.values())
        else:                                                    # no valid first walk to fit or score: no probe
            probes, gate = None, False
        meta = {"run": os.path.basename(pd.rstrip("/")), "seed": s, "hint_walker": hwd,
                "stage_a_walker": cfg.walker_fmt.format(s=s), "walker_step": wstep, "n_max": n, "device": gpu,
                "record_device": info["device"], "pool_device": m["device"], "walk_minutes": walk_minutes,
                "pool_size": size, "pool_bs": pool_bs, "walker_bs": walker_bs, "config": dataclasses.asdict(cfg)}
        torch.save({**{k: {"c1": Hs[k]["c1"], "tok": Hs[k]["tok"].to(torch.int16), "x": OWN[k]["x"]}
                       for k in ho.SET_NAMES}, "meta": meta}, os.path.join(pd, HANDOFF_PT + ".tmp"))
        os.replace(os.path.join(pd, HANDOFF_PT + ".tmp"), os.path.join(pd, HANDOFF_PT))
        res = {**{k: x for k, x in meta.items() if k != "config"}, "config": meta["config"], "checks": checks,
               "exact": all(x["exact"] for x in checks.values()), "cos": cos, "n_score": int(v.sum()),
               "n_pool": len(pl["x"]), "pool_trees": npool, "probes": probes, "gate": gate,
               "minutes": (time.time() - t0) / 60}
        with open(rp + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(rp + ".tmp", rp)
        out[s] = res
        print(f"{pd}: handoff written ({size:,} pool trees, {res['minutes']:.1f} min on {gpu})", flush=True)
        del model, pl, c1p
    print_handoff(out)
    return out


def print_handoff(results: dict) -> dict:
    """The checks, the cosines, the probes and the gate ({walker seed: own_handoff.json})."""
    yn = lambda x: "yes" if x else "no"  # noqa: E731
    print("\n**The checks** (the first walk recomputed with the handoff after iteration 2 captured; against the own "
          "record, own.pt, and against the handoff's definition):")
    print("| walker | trees | n | valid | decodes differ | token ≠ A | c1 ≠ E_hw(A) rescaled to rms(s1) (max diff) | "
          "input ≠ W_inj [c1; e_q] (max diff) | h1-h3 equal the record's (max diff) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s, r in sorted(results.items()):
        for k, x in r["checks"].items():
            print(f"| long s{s} | {k} | {x['n']:,} | {x['n_valid']:,} | {x['dec_differ']} | {x['A_differ']} | "
                  f"{x['c1_unequal']} ({x['c1_max_diff']:.2e}) | {x['input_unequal']} ({x['input_max_diff']:.2e}) | "
                  f"{yn(x['hs_equal'])} ({x['hs_max_diff']:.2e}) |")
    for s, r in sorted(results.items()):
        print(f"- long s{s}: {r['walk_minutes']:.1f} min for the walks, {r['minutes']:.1f} in all, on {r['device']} (the "
              f"own record on {r['record_device']}); exact: {yn(r['exact'])}")
    print("\n**cos(E_hw(A), E_A(A))** (the hintable walker's and the stage A walker's embeddings of A; the pool's valid "
          "first walks; and over the node names): mean / min / max")
    for s, r in sorted(results.items()):
        c = r["cos"]
        print(f"- long s{s}: trees ({c['trees']['n']:,}) {_f(c['trees']['mean'], 4)} / {_f(c['trees']['min'], 4)} / "
              f"{_f(c['trees']['max'], 4)}; names ({c['names']['n']}) {_f(c['names']['mean'], 4)} / "
              f"{_f(c['names']['min'], 4)} / {_f(c['names']['max'], 4)}")
    print("\n**The head-form probe for A** (as the head sees each, against the stage A name embeddings, A among the tree's "
          "seven names; fit on the pool trees, scored on the score trees; error where the coin fires / where it "
          "doesn't):")
    print("| walker | at | accuracy | its errors | epochs (stop) | loss: fit / score |")
    print("|---|---|---|---|---|---|")
    for s, r in sorted(results.items()):
        if r["probes"] is None:
            print(f"| long s{s} | – | no valid first walk to fit or score | – | – | – |")
            continue
        for st, b in r["probes"].items():
            print(f"| long s{s} | {'c1 + e1' if st == 'c1_e1' else 'c1'} | {b['accuracy']:.4f} | {_f(b['error_fires'], 3)} / "
                  f"{_f(b['error_calm'], 3)} | {b['epochs']} ({'stop' if b['stopped'] else 'cap'}) | "
                  f"{b['loss_fit']:.4f} / {b['loss_score']:.4f} |")
        print(f"- long s{s}: {r['n_pool']:,} pool trees of {r['pool_trees']:,}, {r['n_score']:,} score trees")
    gate = bool(results) and all(r["gate"] for r in results.values())
    exact = bool(results) and all(r["exact"] for r in results.values())
    print(f"\n**The gate** (A at c1 and at c1 + e1 >= {GATE} on both walkers; below: stop before training, the variants "
          "would test the embedding space, not commitment): "
          + "; ".join(f"long s{s} {'passes' if r['gate'] else 'fails'}" for s, r in sorted(results.items()))
          + f" — {'passes' if gate else 'fails'}")
    print(f"**The checks:** {'exact on every set of both walkers' if exact else 'not exact: training refuses'}")
    return {"gate": gate, "exact": exact}


def handoff_report(dirs: list) -> dict:
    res = {}
    for d in dirs:
        with open(os.path.join(d, HANDOFF_JSON)) as f:
            r = json.load(f)
        res[r["seed"]] = r
    return print_handoff(res)


def load_handoff(pool: str, own: dict) -> tuple:
    """(own_handoff.pt, own_handoff.json) of a pool run; refused unless its checks are exact and its gate passes, and
    unless its trees are the own record's."""
    rp, pp = os.path.join(pool, HANDOFF_JSON), os.path.join(pool, HANDOFF_PT)
    if not os.path.exists(rp) or not os.path.exists(pp):
        raise FileNotFoundError(f"{pool}: no handoff (hint_value --mode handoff)")
    with open(rp) as f:
        info = json.load(f)
    if not info["exact"]:
        raise ValueError(f"{pool}: the handoff's checks aren't exact ({info['checks']})")
    if not info["gate"]:
        raise ValueError(f"{pool}: the handoff's gate fails (A at c1 or c1 + e1 below {GATE}): no training")
    C = torch.load(pp, map_location="cpu", weights_only=False)
    for k in ho.SET_NAMES:
        if not torch.equal(C[k]["x"], own[k]["x"]):
            raise ValueError(f"{pool}: the handoff's {k} trees differ from the own record's")
    return C, info


# ---------------------------------------------------------------- the head sets

def cell_features(F: dict, bt: dict, E: torch.Tensor, conds: bool, cells: tuple = CELLS) -> dict:
    """{cell: features} for the cells: F {stageA: hint_pilot.frozen_features, own: hint_own.own_features}; per cell rec
    (the head's input per observed type: a tensor, or a KV for the value-split cells), keys and vals (per observed type,
    for the flips). bt carries own_hs [B, 3, W] and own_c1 [B, W]. own_v4_h1's values are own_hs as stored. Step 10's
    cells (KEYED) take own_v3_c1's value tensors and their own keys: entry 1 c1 + e1 (V5, key_entry1 on c1) or e1 =
    rms(c1) unit(E_A(type)) alone (V6, key_entry1's observation term), entries 2 and 3 (h2, h3)."""
    ats = (0, 1) if conds else ("a",)
    kt = E[bt["types"] - FIRST_NODE]
    ar = torch.arange(len(kt), device=kt.device)
    pick = lambda which: kt[:, which] if which in (0, 1) else kt[ar, bt[which]]  # noqa: E731
    base = torch.cat([bt["own_c1"].float()[:, None], bt["own_hs"].float()[:, 1:]], 1)        # (c1, h2, h3)
    vals = {"own_v2_c1e1": {a: hp.key_entry1(base, pick(a)) for a in ats}, "own_v3_c1": {a: base for a in ats}}
    vals["own_v3_ret"] = vals["own_v3_c1"]                                                    # the same tensors
    if "own_v4_h1" in cells:
        raw = bt["own_hs"].float()                                                                # (h1, h2, h3)
        vals["own_v4_h1"] = {a: raw for a in ats}
    kk = {}                                                      # step 10: (c1 + e1, h2, h3) and (e1, h2, h3)
    if any(KEYED.get(c) == "v5" for c in cells):
        kk["v5"] = {a: hp.key_entry1(base, pick(a)) for a in ats}
    if any(KEYED.get(c) == "v6" for c in cells):
        kk["v6"] = {a: torch.cat([rms(base[:, :1]) * _unit(pick(a))[:, None], base[:, 1:]], 1) for a in ats}
    for c in KEYED:
        vals[c] = vals["own_v3_c1"]                                                           # V3's value tensors
    out = {}
    for cell in cells:
        fe = F["stageA"] if cell in STAGE_A else F["own"]
        keys = kk[KEYED[cell]] if cell in KEYED else {a: fe["rec"][a] for a in ats}
        if SPLIT[cell]:
            vs = vals[cell]
            out[cell] = {**fe, "rec": {a: hp.KV(keys[a], vs[a]) for a in ats}, "keys": keys, "vals": vs}
        else:
            out[cell] = {**fe, "rec": keys, "keys": keys, "vals": keys}
    return out


def initialize(heads: dict, head_seed: int, W: int, f0: dict, device, cells: tuple = CELLS) -> dict:
    """Step 6's initialization per cell (hint_own.initialize): torch.manual_seed(head_seed), a HintHeads, W_f scaled on
    the step-0 batch with the cell's own input (f0: {cell: features}; o' the cell's source), its twin."""
    wf = {}
    for cell in cells:
        torch.manual_seed(head_seed)
        h = hp.HintHeads(W).to(device)
        wf[cell] = hp.wf_scale(h, *hp.headset_input(f0[cell], source(cell), ARM, "r", "a"))
        heads[cell].load_state_dict(hm.twin_state(h.state_dict()))
    return wf


# ---------------------------------------------------------------- the new measurements

@torch.no_grad()
def flips(h, feats: list, E: torch.Tensor, value_typed: bool, src: str = SOURCE) -> dict:
    """On the visited trees and the four conditions, the favorite's mean mass on A normally, with the observed type
    flipped in the key alone (keys typed with the other type, values as they are), and, where the value carries the
    type, in the value alone; per kind (matched, mismatched); the changes (flipped - normal). Check: flipping both
    equals the other observed type's output bit for bit. src: the requirement's source (o' per r)."""
    was = h.training
    h.eval()
    acc = {k: [] for k in ("normal", "key", "value")}
    vis, both_equal = [], True
    for bt, fe in feats:
        per = {k: [] for k in acc}
        for r, a in hp.CONDS:
            o1 = fe["o1"][(src, r)]
            fav = lambda x: hl.class_lp(h, o1, x, E, bt, False)[1].exp()[:, 0, hd.A].double()  # noqa: E731
            per["normal"].append(fav(fe["rec"][a]))
            per["key"].append(fav(hp.KV(fe["keys"][1 - a], fe["vals"][a])))
            if value_typed:
                per["value"].append(fav(hp.KV(fe["keys"][a], fe["vals"][1 - a])))
            p_both = hl.class_lp(h, o1, hp.KV(fe["keys"][1 - a], fe["vals"][1 - a]), E, bt, False)[1]
            p_other = hl.class_lp(h, o1, fe["rec"][1 - a], E, bt, False)[1]
            both_equal = both_equal and bool(torch.equal(p_both, p_other))
        for k, x in per.items():
            if x:
                acc[k].append(torch.stack(x, 1).cpu())
        vis.append(fe["visited"].cpu())
    h.train(was)
    v = torch.cat(vis).bool()
    M = {k: torch.cat(x)[v] for k, x in acc.items() if x}
    out = {"n": int(v.sum()), "both_equal": both_equal, "value_typed": value_typed}
    for kind, sel in (("match", MATCH), ("mismatch", ~MATCH)):
        nm = float(M["normal"][:, sel].mean())
        out[kind] = {"normal": nm, "key": float(M["key"][:, sel].mean()) - nm,
                     "value": float(M["value"][:, sel].mean()) - nm if "value" in M else None}
    return out


def retry_coin(P: torch.Tensor, Ts: list, vis: torch.Tensor, coin: torch.Tensor) -> dict:
    """The matched retry success (the retry reaches A2 on a matched failure; the tie tables averaged, as rule_scores)
    per visited tree, its mean where the coin fires under (empty, A1) at H and where it doesn't, and over all (equal to
    rule_scores' expected acceptable match)."""
    pf, pd = P[:, :, 0], P[:, :, 1]
    L = torch.stack([hs.leaves(pf, pd, T) for T in Ts]).mean(0)
    per = hs.accept(L)[vis][:, MATCH].mean(1)
    c = coin[vis].bool()
    return {"fires": float(per[c].mean()) if bool(c.any()) else None,
            "calm": float(per[~c].mean()) if bool((~c).any()) else None, "all": float(per.mean()),
            "n_fires": int(c.sum()), "n_calm": int((~c).sum())}


# ---------------------------------------------------------------- training

@dataclasses.dataclass
class ValueConfig:
    mode: str = "train"
    walker: str = ""
    c1: str = ""                                    # C1's frozen merge (frozen_features needs it), as step 6
    pool: str = ""
    run_name: str = ""
    out_dir: str = "checkpoints/extrap"
    seed: int = 0
    replicate: int = 0
    cutoff: float = H_CUT
    step6_fmt: str = "checkpoints/extrap/blrO_s{s}_r{r}"
    step5_fmt: str = "checkpoints/extrap/blrS_s{s}_r{r}"
    walker_step: int = 0
    c1_step: int = hp.C1_STEPS
    steps: int = 10000
    batch_size: int = 128
    lr: float = 1e-3
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    first_check: int = 100
    check_interval: int = 500
    probe_interval: int = 2000
    log_interval: int = 100
    ckpt_interval: int = 1000
    num_workers: int = 4
    device: str = "cuda"
    eval_bs: int = 256

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, self.run_name)

    @property
    def head_seed(self) -> int:
        return self.seed + hl.REPLICATE_OFFSET * self.replicate

    def validate(self) -> None:
        ho.OwnConfig(**{f.name: getattr(self, f.name) for f in dataclasses.fields(ho.OwnConfig)
                        if hasattr(self, f.name)}).validate()


def train(cfg: ValueConfig, stop_after: int = None, cells: tuple = CELLS, extra=None) -> dict:
    """Train (or resume) one walker and head seed's head sets (cells: step 7's four by default); returns result.json's
    content. stop_after: save and return at this step (an interruption, in tests). extra(heads, cell_feats, E, res,
    ctx): called on the final weights and the score trees before result.json is written (cell_feats(cell): the score
    trees' [(batch, features)]; ctx: {"c1": C1's frozen merge, "check": cell -> the check trees' [(batch, features)],
    "run_dir"}); its dict updates the result."""
    CELLS = cells                                                # noqa: N806 (step 7's code below, over these cells)
    cfg.validate()
    result_path = os.path.join(cfg.run_dir, "result.json")
    if os.path.exists(result_path):
        print(f"{cfg.run_dir}: done ({result_path})", flush=True)
        with open(result_path) as f:
            return json.load(f)
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    amp = device.type == "cuda"
    model, t, data, n, wstep = load_walker(cfg.walker, device, cfg.walker_step)
    c1m = hp.load_c1(cfg.c1, model, cfg.walker, device, cfg.c1_step)
    isolate, edges, nt = isolation(t), t["edges"], data.num_targets
    E = hp.name_embeddings(model)
    W = model.config.width
    P, SETS = hs.load_pool(hs.StochConfig(walker=cfg.walker, pool=cfg.pool, seed=cfg.seed, batch_size=cfg.batch_size),
                           edges, nt)
    size = int(P["meta"]["size"])
    OWN, info = ho.load_own(cfg.pool, size)
    HO, hinfo = load_handoff(cfg.pool, OWN)
    cut = cfg.cutoff
    heads = {c: hm.TwinHintHeads(W).to(device) for c in CELLS}

    def optimizers():
        return {c: torch.optim.AdamW(hm.groups(h, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
                for c, h in heads.items()}

    ckpt_path = os.path.join(cfg.run_dir, "ckpt_latest.pt")
    step = 0
    clipped = {c: 0 for c in CELLS}
    no_pair = {c: 0 for c in CELLS}
    sets = {}

    def pool_batch(bt: dict) -> dict:
        idx = bt.pop("index")
        if not bool((P["x"][idx] == bt["x"]).all()) or not bool((OWN["pool"]["x"][idx] == bt["x"]).all()):
            raise ValueError("the pool's trees, the own record's and the regenerated episodes differ")
        b = hl.relabel(bt, P["nodes"][idx], P["valid"][idx])
        sub = {k: P[k][idx] for k in ("share", "lead_low", "g_ext", "f_ext", "g_atx", "f_atx")}
        b["t_H0"], b["t_H1"] = hs.rule_tables(sub, cut)
        b["own_hs"] = OWN["pool"]["hs"][idx]
        b["own_c1"] = HO["pool"]["c1"][idx]
        return b

    def features(fe: dict, bt: dict, conds: bool) -> dict:
        out = cell_features({"stageA": fe, "own": ho.own_features(fe, bt["own_hs"], bt, E, conds)}, bt, E, conds, CELLS)
        if not any(c in CELLS for c in STAGE_A):
            out["_stageA"] = fe                                  # the identity checks' input, without a stage A cell
        return out

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        opts = optimizers()
        for c in CELLS:
            heads[c].load_state_dict(ck["heads"][c])
            opts[c].load_state_dict(ck["optimizer"][c])
        step, clipped, no_pair = ck["step"], ck["clipped"], ck["no_pair"]
        print(f"resumed {cfg.run_dir} at step {step}", flush=True)
    else:
        idx = hl.pool_indices(cfg.head_seed, size, cfg.batch_size, 0)
        b0 = collate([hd.episode("train", cfg.seed, int(i), edges, nt, policy="deterministic", failure_only=True)
                      for i in idx])
        b0["index"] = torch.as_tensor(idx)
        b0 = {k: x.to(device) for k, x in pool_batch(b0).items()}
        f0 = features(hp.frozen_features(model, c1m, b0, n, isolate, nt, amp, E, conds=False), b0, False)
        wf = initialize(heads, cfg.head_seed, W, f0, device, CELLS)
        opts = optimizers()
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
            json.dump({"hint_value": dataclasses.asdict(cfg), "head_seed": cfg.head_seed, "device": gpu, "cutoff": cut,
                       "walker_step": wstep, "n_max": n, "wf_scale": wf, "cells": list(CELLS),
                       "num_params": {c: sum(p.numel() for p in heads[c].parameters()) for c in CELLS},
                       "pool": {"dir": cfg.pool, "size": size, "device": P["meta"]["device"],
                                "hint_walker": P["meta"]["hint_walker"]},
                       "own_record": {"device": info["device"], "iterations": info["iterations"]},
                       "handoff": {"device": hinfo["device"], "gate": hinfo["gate"], "exact": hinfo["exact"]}},
                      f, indent=1)
        open(os.path.join(cfg.run_dir, "metrics.jsonl"), "w").close()
    print(f"{cfg.run_name}: seed {cfg.seed}, replicate {cfg.replicate} (head seed {cfg.head_seed}), {len(CELLS)} head "
          f"sets on {gpu}; cutoff {cut:.2f}; pool {cfg.pool} ({size:,} trees, built on {P['meta']['device']}; own record "
          f"on {info['device']}; handoff on {hinfo['device']})", flush=True)

    def save():
        ck = {"heads": {c: heads[c].state_dict() for c in CELLS}, "optimizer": {c: opts[c].state_dict() for c in CELLS},
              "step": step, "clipped": clipped, "no_pair": no_pair, "config": dataclasses.asdict(cfg)}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def log(row):
        with open(os.path.join(cfg.run_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def labeled(key: str):
        if key not in sets:
            feats, ninv = ho.set_features(model, c1m, SETS[key], OWN[key], key, edges, nt, n, isolate, amp, E, cut,
                                          cfg.eval_bs, device, extra={"own_c1": HO[key]["c1"]})
            sets[key] = ([(bt, features(F["stageA"], bt, True)) for bt, F in feats], ninv)
        return sets[key]

    def of(feats: list, cell: str) -> list:
        return [(bt, C[cell]) for bt, C in feats]

    rule_keys = {"H": ["t_H0", "t_H1"], "greedy": ["table7"]}

    def check(at: int):
        feats, ninv = labeled("check")
        Ts = hs.set_tables(feats, rule_keys["H"])
        coin = torch.cat([bt["coin"].cpu() for bt, _ in feats])
        row = {"step": at, "check": {}, "clipped": {c: clipped[c] / max(1, at) for c in CELLS},
               "no_pair_train": dict(no_pair)}
        for c in CELLS:
            Pk, ce, cc, vis = hs.head_outputs(heads[c], of(feats, c), source(c), ARM, E)
            s = hs.rule_scores(Pk, ce, cc, Ts, vis, ninv)
            row["check"][c] = {"overall": s["expected"]["overall"], "match": s["expected"]["match"],
                               "mismatch": s["expected"]["mismatch"], "drop_match": s["drop_match"],
                               "fav_A": hs.fav_A(Pk, vis), "coin": ho.coin_split(Pk, vis, coin)}
        if at % cfg.probe_interval == 0:
            row["probes"] = {c: hi.probe_slim(hi.probes(heads[c], of(feats, c), source(c), E)) for c in CELLS}
        log(row)
        print(f"step {at}: " + "; ".join(f"{c} {_f(s['overall'])} (match {_f(s['match'])}, drop {_f(s['drop_match'])})"
                                         for c, s in row["check"].items()), flush=True)

    if step == 0:
        check(0)
    stream = hl.PoolStream(cfg.seed, cfg.head_seed, cfg.batch_size, step, edges, nt, size)
    loader = DataLoader(stream, batch_size=None, num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if cfg.num_workers > 0 else None)
    it = iter(loader)
    losses = {c: [] for c in CELLS}
    times = []
    for h in heads.values():
        h.train()
    while step < cfg.steps:
        raw = next(it)
        t0 = time.time()
        bt = {k: x.to(device, non_blocking=True) for k, x in pool_batch(raw).items()}
        fe = hp.frozen_features(model, c1m, bt, n, isolate, nt, amp, E, conds=False)
        F = features(fe, bt, False)
        vis = fe["visited"] & bt["walker_valid"]
        match = bt["r"] == bt["a"]
        for c in CELLS:
            h, opt = heads[c], opts[c]
            for g in opt.param_groups:
                g["lr"] = hl.lr_at(step, cfg)
            o1, hs_ = hp.headset_input(F[c], source(c), ARM, "r", "a")
            _, lp = hl.class_lp(h, o1, hs_, E, bt, False)
            tm = hp.target_mask(ARM, match)
            J, ok = hs.objective_two(lp, bt["t_H0"], bt["t_H1"], tm, "new")
            lab_ = (vis & ok).float()
            loss = -(J * lab_).sum() / lab_.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(h.parameters(), cfg.grad_clip)
            clipped[c] += int(float(gn) > cfg.grad_clip)
            no_pair[c] += int((vis & ~ok).sum())
            opt.step()
            losses[c].append(loss.item())
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        if step % cfg.log_interval == 0:
            log({"step": step, "train/loss": {k: statistics.mean(x) for k, x in losses.items()},
                 "lr": hl.lr_at(step - 1, cfg), "time/step_ms": 1000 * statistics.median(times)})
            losses = {c: [] for c in CELLS}
            times = []
        if step == cfg.first_check or step % cfg.check_interval == 0:
            check(step)
        if step % cfg.ckpt_interval == 0:
            save()
        if stop_after is not None and step >= stop_after and step < cfg.steps:
            save()
            return {"interrupted_at": step}
    save()
    res = {"run": cfg.run_name, "kind": "value", "seed": cfg.seed, "replicate": cfg.replicate,
           "head_seed": cfg.head_seed, "walker": cfg.walker, "c1": cfg.c1, "pool": cfg.pool,
           "hint_walker": P["meta"]["hint_walker"], "pool_device": P["meta"]["device"], "record_device": info["device"],
           "handoff_device": hinfo["device"], "device": gpu, "cutoff": cut, "walker_step": wstep,
           "status": "completed", "end_step": step,
           "step6_run": cfg.step6_fmt.format(s=cfg.seed, r=cfg.replicate),
           "step5_run": cfg.step5_fmt.format(s=cfg.seed, r=cfg.replicate),
           "clipped": {c: clipped[c] / step for c in CELLS}, "no_pair_train": no_pair}
    feats, ninv = labeled("score")
    Ts = {r: hs.set_tables(feats, ks) for r, ks in rule_keys.items()}
    vis_all = torch.cat([C[CELLS[0]]["visited"].cpu() for _, C in feats]).bool()
    coin = torch.cat([bt["coin"].cpu() for bt, _ in feats])
    res["n_score"], res["n_invalid"] = int(vis_all.sum()), ninv
    res["coin_visited"] = {"n_fires": int((coin & vis_all).sum()), "n_calm": int((~coin & vis_all).sum())}
    res["rows"] = {r: hs.rows_of(T, vis_all) for r, T in Ts.items()}
    for k in ("eval", "coin", "retry_coin", "classes", "flips", "probes_final"):
        res[k] = {}
    for c in CELLS:
        fc = of(feats, c)
        Pk, ce, cc, vis = hs.head_outputs(heads[c], fc, source(c), ARM, E)
        res["eval"][c] = {r: hs.rule_scores(Pk, ce, cc, T, vis, ninv) for r, T in Ts.items()}
        res["coin"][c] = ho.coin_split(Pk, vis, coin)
        res["retry_coin"][c] = retry_coin(Pk, Ts["H"], vis, coin)
        res["classes"][c] = hs.class_mass(Pk, vis)
        res["flips"][c] = flips(heads[c], fc, E, VALUE_TYPED[c], source(c))
        res["probes_final"][c] = hi.probes(heads[c], fc, source(c), E)
    res["identity"] = hp.set_checks(model, c1m, of(feats, next((c for c in STAGE_A if c in CELLS), "_stageA")), E)
    if extra is not None:
        ctx = {"c1": c1m, "check": lambda c: of(labeled("check")[0], c), "run_dir": cfg.run_dir}
        res.update(extra(heads, lambda c: of(feats, c), E, res, ctx))
    with open(os.path.join(cfg.run_dir, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    res["checks"] = [{"step": r["step"], **r["check"]} for r in rows if "check" in r]
    res["probe_checks"] = [{"step": r["step"], **r["probes"]} for r in rows if "probes" in r]
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)
    print_run(res)
    return res


# ---------------------------------------------------------------- the criteria, the predictions, the readings

def meets(r: dict, c: str) -> bool:
    """The primary criterion's per-seed condition (step 5's, at H): expected overall >= 0.70 and the favorite-off drop
    on matched retries >= G / 2, G on the job's score trees."""
    e = r["eval"][c]["H"]
    return bool(e["expected"]["overall"] >= hs.LINE - EPS and e["drop_match"] >= r["rows"]["H"]["G"] / 2 - EPS)


def swap_meets(r: dict, c: str) -> bool:
    """The secondary criterion's per-seed condition (step 5's threshold): the swap lowers mismatched acceptance by at
    least C / 2, C the collision cost (empty, A) to (A, A) on the job's score trees at H."""
    sw = r["eval"][c]["H"]["swap"]
    return bool(sw["loss"]["mismatch"] >= sw["reference"]["mismatch"] / 2 - EPS)


def reproduces(r: dict, ref: dict, cell: str, ref_cell: str, require_device: bool) -> dict:
    """A cell against an earlier run's head set (the same walker and replicate): whether the scores are equal (H and
    greedy, hint_own.STEP5_FIELDS) and the difference in expected overall at H; holds: equal where the device names
    match exactly, else within REPRO (or, with require_device, compared only on the same device)."""
    same = r["device"] == ref["device"]
    get = lambda e, a, b: e[a] if b is None else e[a][b]  # noqa: E731
    eq = all(get(r["eval"][cell][q], a, b) == get(ref["eval"][ref_cell][q], a, b) for q in ("H", "greedy")
             for a, b in ho.STEP5_FIELDS)
    d = r["eval"][cell]["H"]["expected"]["overall"] - ref["eval"][ref_cell]["H"]["expected"]["overall"]
    holds = eq if same else (None if require_device else bool(abs(d) <= REPRO + EPS))
    return {"run": ref["run"], "device": ref["device"], "same_device": same, "equal": eq, "difference": d,
            "holds": holds}


READ_PRIMARY = {(True, True): "Either value supports useful retries. The swap judges whether the favorite uses the "
                              "observation.",
                (True, False): "Keeping the observation in the value helped in these runs.",
                (False, True): "Adding the observation to the value may interfere with reading the action.",
                (False, False): "Changing the first value was insufficient. The keys and the remaining entries are "
                                "still open questions."}
READ_SWAP = {"v3": "the observation reaches the favorite through the key alone, and the design above stands.",
             "v2": "the favorite uses the observation only when the value carries it.",
             "neither": "the favorite doesn't condition in these runs. The stage A reference shows whether the setup "
                        "still produces conditioning."}
SECONDARY_WALKER = 1                                             # long s1: the only walker read (C 10.16 points there)


def compare(runs: list, step6: dict = None, step5: dict = None) -> dict:
    """The criteria per walker and cell, the reproduction checks, predictions 1-4 and the readings, from the runs'
    result.json, step 6's and step 5's runs ({run name: result.json})."""
    by = {}
    for r in runs:
        by.setdefault(r["seed"], []).append(r)
    walkers = sorted(by)
    rs_ = {w: sorted(by[w], key=lambda r: r["replicate"]) for w in walkers}
    crit, sec = {}, {}
    for w in walkers:
        for c in CELLS:
            ms = [meets(r, c) for r in rs_[w]]
            crit[(w, c)] = {"meets": ms, "count": sum(ms), "learned": sum(ms) >= hs.SEEDS_NEEDED,
                            "margins": [ho.margins(r, c) for r in rs_[w]]}
            sm = [swap_meets(r, c) for r in rs_[w]]
            sec[(w, c)] = {"meets": sm, "count": sum(sm), "met": sum(sm) >= hs.SEEDS_NEEDED,
                           "loss": [r["eval"][c]["H"]["swap"]["loss"]["mismatch"] for r in rs_[w]],
                           "C": [r["eval"][c]["H"]["swap"]["reference"]["mismatch"] for r in rs_[w]],
                           "read": w == SECONDARY_WALKER}
    # the reproduction: variant 1 against step 6's own cell (prediction 1); the reference against step 6's stage A cell
    # and step 5's (a check)
    repro = []
    for r in runs:
        nm6 = os.path.basename(r["step6_run"].rstrip("/"))
        nm5 = os.path.basename(r["step5_run"].rstrip("/"))
        s6, s5 = (step6 or {}).get(nm6), (step5 or {}).get(nm5)
        repro.append({"run": r["run"],
                      "v1_step6": reproduces(r, s6, "own_v1_h1e1", STEP6_CELL["own_v1_h1e1"], False) if s6 else None,
                      "ref_step6": reproduces(r, s6, "stageA_ref", STEP6_CELL["stageA_ref"], False) if s6 else None,
                      "ref_step5": reproduces(r, s5, "stageA_ref", STEP5_CELL, True) if s5 else None})
    P = {}
    v1 = [x["v1_step6"] for x in repro]
    P["1_reproduces"] = {"met": None if any(x is None for x in v1) else all(x["holds"] for x in v1)}
    checks = [x[k] for x in repro for k in ("ref_step6", "ref_step5") if x[k] is not None and x[k]["holds"] is not None]
    ref_ok = all(x["holds"] for x in checks) if checks else None
    both = lambda c: all(crit[(w, c)]["learned"] for w in walkers)  # noqa: E731
    P["2_primary"] = {"met": both("own_v2_c1e1")}
    p3 = {}
    for w in walkers:
        g = [r["eval"]["own_v3_c1"]["H"]["expected"]["overall"] - r["eval"]["own_v1_h1e1"]["H"]["expected"]["overall"]
             for r in rs_[w]]
        p3[w] = {"gains": g, "holds": sum(x >= P3_GAIN - EPS for x in g) >= hs.SEEDS_NEEDED}
    P["3_v3_over_v1"] = {"walkers": p3, "met": all(x["holds"] for x in p3.values())}
    if SECONDARY_WALKER in walkers:
        m2, m3 = sec[(SECONDARY_WALKER, "own_v2_c1e1")]["met"], sec[(SECONDARY_WALKER, "own_v3_c1")]["met"]
        P["4_secondary"] = {"v2": m2, "v3": m3, "met": m2 and m3}
    else:
        P["4_secondary"] = {"v2": None, "v3": None, "met": None}
    p2, p3_ = both("own_v2_c1e1"), both("own_v3_c1")
    readings = {"primary": READ_PRIMARY[(p2, p3_)]}
    passing = [v for v, ok in (("v2", p2), ("v3", p3_)) if ok]
    if not passing or SECONDARY_WALKER not in walkers:
        readings["swap"] = "not read (no variant passes the primary criterion)" if not passing else "not read (long s1 " \
                                                                                                    "missing)"
    else:
        met = {v for v in passing
               if sec[(SECONDARY_WALKER, "own_v2_c1e1" if v == "v2" else "own_v3_c1")]["met"]}
        readings["swap"] = READ_SWAP["v3" if "v3" in met else ("v2" if "v2" in met else "neither")]
    return {"criterion": {f"s{w} {c}": x for (w, c), x in crit.items()},
            "secondary": {f"s{w} {c}": x for (w, c), x in sec.items()}, "reproduction": repro,
            "reference_check": ref_ok, "predictions": P, "readings": readings,
            "passes": {"own_v2_c1e1": p2, "own_v3_c1": p3_}, "devices": {r["run"]: r["device"] for r in runs}}


def print_run(r: dict) -> None:
    print(f"\n{r['run']}: walker s{r['seed']}, replicate {r['replicate']}, {r['end_step']} steps on {r['device']} (pool "
          f"on {r['pool_device']}, own record on {r['record_device']}, handoff on {r['handoff_device']}); cutoff "
          f"{r['cutoff']:.2f}; the score trees: "
          + "; ".join(f"{q}: G {x['G']:+.4f}, collision C {x['collision']:+.4f}" for q, x in r["rows"].items())
          + f"; visited trees where the coin fires {r['coin_visited']['n_fires']}, not {r['coin_visited']['n_calm']}")
    print("| head set | rule | expected overall | retries match / mismatch | drop: matched / overall | learned the match | "
          "swap loss match / mismatch (fraction of G / C) | meets | clipped |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c, ev in r["eval"].items():
        for q in ("H", "greedy"):
            e = ev[q]
            sw = e["swap"]
            fr = lambda k: "–" if sw["fraction"][k] is None else f"{sw['fraction'][k]:.2f}"  # noqa: E731
            print(f"| {c} | {q} | {_f(e['expected']['overall'])} | {_f(e['expected']['match'])} / "
                  f"{_f(e['expected']['mismatch'])} | {_f(e['drop_match'])} / {_f(e['drop_overall'])} | "
                  f"{'yes' if e['learned_match'] else 'no'} | {_f(sw['loss']['match'], 4)} ({fr('match')}) / "
                  f"{_f(sw['loss']['mismatch'], 4)} ({fr('mismatch')}) | "
                  + (("yes" if meets(r, c) else "no") if q == "H" else "–") + f" | {_f(r['clipped'][c], 2)} |")
    print("Reported: the flips (the favorite's mass on A, matched / mismatched: normal; key-only flip - normal; "
          "value-only flip - normal), the coin split at H (where the coin fires / where it doesn't: the favorite's mass "
          "on A on matched failures; the matched retry success):")
    print("| head set | normal | key flip | value flip | both flipped = the other type | mass on A: fires / not | "
          "matched retry: fires / not |")
    print("|---|---|---|---|---|---|---|")
    for c in r["eval"]:
        x, k, rc = r["flips"][c], r["coin"][c], r["retry_coin"][c]
        vf = (f"{x['match']['value']:+.4f} / {x['mismatch']['value']:+.4f}" if x["value_typed"] else "–")
        print(f"| {c} | {x['match']['normal']:.4f} / {x['mismatch']['normal']:.4f} | {x['match']['key']:+.4f} / "
              f"{x['mismatch']['key']:+.4f} | {vf} | {'yes' if x['both_equal'] else 'no'} | {_f(k['fires'], 4)} / "
              f"{_f(k['calm'], 4)} | {_f(rc['fires'], 4)} / {_f(rc['calm'], 4)} |")


def _load(path: str):
    p = os.path.join(path, "result.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def report(dirs: list) -> dict:
    runs = [r for r in (_load(d) for d in dirs) if r is not None]
    for d in dirs:
        if _load(d) is None:
            print(f"{d}: no result.json")
    if not runs:
        return {}
    for r in sorted(runs, key=lambda r: (r["seed"], r["replicate"])):
        print_run(r)
    step6, step5 = {}, {}
    for r in runs:
        for key, store in (("step6_run", step6), ("step5_run", step5)):
            x = _load(r[key])
            if x is not None:
                store[os.path.basename(r[key].rstrip("/"))] = x
    c = compare(runs, step6, step5)
    P = c["predictions"]
    met = lambda x: "–" if x is None else ("met" if x else "missed")  # noqa: E731
    yn = lambda x: "yes" if x else "no"  # noqa: E731

    def rp(x):
        if x is None:
            return "not found"
        if x["holds"] is None:
            return f"different device ({x['device']}): not compared"
        return (f"{'same' if x['same_device'] else 'different'} device ({x['device']}), "
                + ("equal" if x["equal"] else format(x["difference"], "+.5f")) + f": {'holds' if x['holds'] else 'fails'}")
    print("\n**Devices:** " + "; ".join(f"{k} {v}" for k, v in c["devices"].items()))
    print(f"\n**The primary criterion** (at H: expected overall >= {hs.LINE} and the favorite-off drop on matched retries "
          f">= G / 2 in the same seed, in at least {hs.SEEDS_NEEDED} of 3 seeds per walker; within {ho.NEAR_LINE} of a "
          "line: marked *):")
    for k, x in c["criterion"].items():
        print(f"- {k}: " + " / ".join(("yes" if m else "no") + ("*" if g["near"] else "")
                                      for m, g in zip(x["meets"], x["margins"]))
              + f" ({x['count']}): {'meets' if x['learned'] else 'does not meet'}")
    print(f"\n**The secondary criterion** (the swap lowers mismatched acceptance by >= C / 2 in at least "
          f"{hs.SEEDS_NEEDED} of 3 seeds; read on long s1 only):")
    for k, x in c["secondary"].items():
        print(f"- {k}: loss " + ", ".join(f"{a:+.4f}" for a in x["loss"]) + " against C / 2 "
              + ", ".join(f"{b / 2:.4f}" for b in x["C"]) + f" ({x['count']}): {'meets' if x['met'] else 'does not meet'}"
              + ("" if x["read"] else " (reported, not read)"))
    print("\n**The reproduction** (equal where the device names match exactly, else within "
          f"{REPRO} in expected overall at H; step 5 compared only on the same device):")
    for x in c["reproduction"]:
        print(f"- {x['run']}: variant 1 against step 6's own cell {rp(x['v1_step6'])}; the reference against step 6's "
              f"stage A cell {rp(x['ref_step6'])}, against step 5's {rp(x['ref_step5'])}")
    if c["reference_check"] is False:
        print("**The reference's check fails: the run is examined before anything is read.**")
    print(f"\n1. Variant 1 reproduces step 6's own cell: {met(P['1_reproduces']['met'])}")
    print(f"2. Variant 2 meets the primary criterion on both walkers: {met(P['2_primary']['met'])}")
    print(f"3. Variant 3's expected overall exceeds variant 1's in the same seed by >= {P3_GAIN}, in >= 2 of 3 seeds, on "
          "both walkers: " + "; ".join(f"long s{w} " + ", ".join(f"{g:+.4f}" for g in x["gains"]) + f" ({yn(x['holds'])})"
                                       for w, x in P["3_v3_over_v1"]["walkers"].items())
          + f" — {met(P['3_v3_over_v1']['met'])}")
    p4 = P["4_secondary"]
    print(f"4. On long s1, variant 2 meets the secondary criterion: {met(p4['v2'])}; variant 3: {met(p4['v3'])} — "
          f"{met(p4['met'])}")
    print("\n**The readings:**")
    print(f"- Primary (variant 2 {'passes' if c['passes']['own_v2_c1e1'] else 'fails'}, variant 3 "
          f"{'passes' if c['passes']['own_v3_c1'] else 'fails'}): {c['readings']['primary']}")
    print(f"- The swap, on long s1, for the variants that pass: {c['readings']['swap']}")
    return c


# ---------------------------------------------------------------- the command line

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs="+", default=None)
    p.add_argument("--handoff_report", nargs="+", default=None)
    seen = set()
    for C in (ValueConfig, HandoffConfig):
        for f in dataclasses.fields(C):
            if f.name in seen:
                continue
            seen.add(f.name)
            typ = {"int": int, "float": float}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            p.add_argument(f"--{f.name}", type=typ, default=None)
    return p.parse_args(argv)


def _cfg(C, a):
    return C(**{f.name: getattr(a, f.name) for f in dataclasses.fields(C) if getattr(a, f.name) is not None})


def main(argv=None):
    a = parse_args(argv)
    if a.report:
        report(a.report)
        return
    if a.handoff_report:
        handoff_report(a.handoff_report)
        return
    if a.mode == "handoff":
        build_handoff(_cfg(HandoffConfig, a))
        return
    train(_cfg(ValueConfig, a))


if __name__ == "__main__":
    main(sys.argv[1:])
