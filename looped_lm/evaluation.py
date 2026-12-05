"""Teacher-forced evaluation of final answers on stored sets (used by evaluate.py and by the
periodic evaluation in train.py).

A final answer is a token with role 1; its prediction is the argmax of the logits at its pred_pos
(the position before it). One forward pass per batch scores every query of every sample.
"""
import math
import os
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .dataset_generation.dataset import collate, to_item
from .dataset_generation.storage import HOP_KINDS, StoredSet, hop_metadata
from .dataset_generation.vocab import ARROW, BACKTRACK, CLOSE, DEAD_END, EOS, OPEN, SEP, STRIDE_TOKENS, TARGET_END
from .objective import ANSWER_ROLES, MAX_DEPTH, ROLE_END, ROLE_FINAL, query_exact, to_device

ROLE_INTERMEDIATE, ROLE_BACKTRACK, ROLE_STRIDE = 2, 4, 7
# kinds of answer tokens and of the end token after an answer: see score_batch
TOKEN_KINDS = ("successor", "backtrack", "branch_start", "separator", "terminal", "end")
KIND_FORMATS = ("dfs", "dfs_sep", "dfs_term", "path")
NOT_NODES = (ARROW, BACKTRACK, OPEN, CLOSE, DEAD_END, TARGET_END) + STRIDE_TOKENS  # answer tokens that are not nodes
HOP_KEYS = ("hop_k", "hop_given", "hop_kind", "hop1", "hop_order")  # storage.hop_metadata, strided sets only
HOP_FILL = {"hop_k": 0, "hop_given": 0, "hop_kind": 0, "hop1": -1, "hop_order": -1}


def step_name(k: int, given: int) -> str:
    """The step token of a hop: ">" (k = 1, not given) or ">k"."""
    return f">{k}" if given else ">"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    """95% Wilson score interval of a proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def score_batch(model, batch: dict) -> Dict[str, np.ndarray]:
    """Per final answer: correct (argmax at pred_pos == answer token), its cross-entropy, exact
    (every answer token of its query correct, objective.query_exact), the query's d and b, its index
    among the sample's queries, and the sample's row in the batch. Answer tokens other than the
    final one are predicted at their position - 1. Also, per answer token and per end token after
    an answer (tok_*; the end tokens after all the answer tokens): correct, its query's index and
    depth, and its kind (index into TOKEN_KINDS): backtrack (<bt>), separator (">" inside an
    answer: dfs_sep, dfs_term), branch_start (the answer's first token or the token after <bt>: the
    next child of the source to try), terminal (⊥ or ★: dfs_term), end (the ; or EOS after the
    answer: right when an end token is predicted, either one, since which one depends on whether
    more queries follow) or successor (every other token, the final answer included: the successor of the node
    before, which in dfs_sep and dfs_term is the token before the ">"). The stride tokens of strided
    dfs_term answers (role 7) are given, not scored; the token after one is a successor or a
    terminal. With hop metadata in the batch (strided sets, load_set), also per answer token:
    tok_hop_k, tok_hop_given, tok_hop_kind, tok_hop_order (storage.hop_metadata) and tok_is_hop1
    (the prediction is the 1-hop successor of the node the step starts from)."""
    tokens, role = batch["tokens"], batch["role"]
    answer = role == ROLE_FINAL
    for r in ANSWER_ROLES:
        answer |= (role == r) & (batch["query_index"] >= 0)
    in_answer = answer | ((role == ROLE_STRIDE) & (batch["query_index"] >= 0))  # stride tokens too
    hidden = model(tokens)
    b, t = answer.nonzero(as_tuple=True)
    final = role[b, t] == ROLE_FINAL
    p = torch.where(final, batch["pred_pos"][b, t], t - 1)
    logits = model.head(hidden[b, p]).float()
    target = tokens[b, t]
    pred = logits.argmax(-1)
    correct = pred == target
    exact = query_exact(batch, b, t, correct)
    level_ok, level_set = bracket_levels(b.cpu().numpy(), batch["query_index"][b, t].cpu().numpy(),
                                         role[b, t].cpu().numpy(), target.cpu().numpy(), pred.cpu().numpy(),
                                         correct.cpu().numpy())
    fin = final.cpu().numpy()
    level_ok, level_set = level_ok[fin], level_set[fin]
    starts = ~in_answer[b, t - 1] | (tokens[b, t - 1] == BACKTRACK)
    terminal = (tokens[b, t] == DEAD_END) | (tokens[b, t] == TARGET_END)
    kind = torch.where(role[b, t] == ROLE_BACKTRACK, 1,
                       torch.where(tokens[b, t] == ARROW, 3, torch.where(terminal, 4, torch.where(starts, 2, 0))))
    tok = {"tok_kind": kind.cpu().numpy(), "tok_correct": correct.cpu().numpy(),
           "tok_depth": batch["depth"][b, t].cpu().numpy(), "tok_query_index": batch["query_index"][b, t].cpu().numpy()}
    tok["tok_branch_pos"] = branch_positions(b.cpu().numpy(), tok["tok_query_index"], target.cpu().numpy())
    tok["tok_offset"] = answer_offsets(b.cpu().numpy(), tok["tok_query_index"])
    for k in HOP_KEYS:
        tok[f"tok_{k}"] = (batch[k][b, t].cpu().numpy() if k in batch
                           else np.full(len(b), HOP_FILL[k], dtype=np.int64))
    tok["tok_is_hop1"] = (pred == batch["hop1"][b, t]).cpu().numpy() if "hop1" in batch else np.zeros(len(b), bool)
    # The end tokens after the answers, appended to the tok_* arrays with kind "end": right when the
    # prediction is an end token, ; or EOS, whichever it is (which one depends on whether more
    # queries follow, which nothing before it tells)
    be, te = ((role == ROLE_END) & (batch["query_index"] >= 0)).nonzero(as_tuple=True)
    end_pred = model.head(hidden[be, te - 1]).float().argmax(-1)
    end_ok = ((end_pred == SEP) | (end_pred == EOS)).cpu().numpy()
    tok = {"tok_kind": np.concatenate([tok["tok_kind"], np.full(len(be), TOKEN_KINDS.index("end"))]),
           "tok_correct": np.concatenate([tok["tok_correct"], end_ok]),
           "tok_depth": np.concatenate([tok["tok_depth"], batch["depth"][be, te].cpu().numpy()]),
           "tok_query_index": np.concatenate([tok["tok_query_index"], batch["query_index"][be, te].cpu().numpy()]),
           "tok_branch_pos": np.concatenate([tok["tok_branch_pos"], np.zeros(len(be), dtype=np.int64)]),
           "tok_offset": np.concatenate([tok["tok_offset"], np.full(len(be), -1, dtype=np.int64)]),
           **{f"tok_{k}": np.concatenate([tok[f"tok_{k}"], np.full(len(be), HOP_FILL[k], dtype=np.int64)])
              for k in HOP_KEYS},
           "tok_is_hop1": np.concatenate([tok["tok_is_hop1"], np.zeros(len(be), bool)])}
    b, t, logits, target, correct, exact = b[final], t[final], logits[final], target[final], correct[final], exact[final]
    return {"correct": correct.cpu().numpy(), "exact": exact.cpu().numpy(), "level_ok": level_ok, "level_set": level_set,
            "loss": F.cross_entropy(logits, target, reduction="none").cpu().numpy(),
            "depth": batch["depth"][b, t].cpu().numpy(), "branching": batch["branching"][b, t].cpu().numpy(),
            "query_index": batch["query_index"][b, t].cpu().numpy(), "row": b.cpu().numpy(), **tok}


def branch_positions(rows, queries, targets):
    """Per answer token (row-major order, the tokens of a query contiguous), its position within
    the current branch of a dfs, dfs_sep or dfs_term answer: for a node its level (1 = the branch's
    first node), for ">", "⊥", "★" and "<bt>" the level of the node before it. A branch starts at
    the answer's first token and after each <bt>."""
    n = len(rows)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    is_node = ~np.isin(targets, NOT_NODES)
    start = np.ones(n, dtype=bool)
    start[1:] = (rows[1:] != rows[:-1]) | (queries[1:] != queries[:-1]) | (targets[:-1] == BACKTRACK)
    cs = np.cumsum(is_node)
    before = cs - is_node
    return cs - before[np.maximum.accumulate(np.where(start, np.arange(n), 0))]


def answer_offsets(rows, queries):
    """Per answer token (row-major order, the tokens of a query contiguous), its offset within its
    query's answer: 0 for the answer's first token. In dfs_sep, branch k starts at offset
    (k - 1) * 2d and its <bt> is at offset k * 2d - 1."""
    n = len(rows)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    start = np.ones(n, dtype=bool)
    start[1:] = (rows[1:] != rows[:-1]) | (queries[1:] != queries[:-1])
    idx = np.arange(n)
    return idx - np.maximum.accumulate(np.where(start, idx, 0))


def bracket_levels(rows, queries, roles, targets, preds, correct):
    """Per answer token (in row-major order, as nonzero returns them; the tokens of a query are
    contiguous), for answers with brackets (frontier): at the query's final token, row k - 1 of
    level_ok says whether every token of bracket level k ([, its nodes, ]) is right under teacher
    forcing, and of level_set whether its nodes' predictions are the right nodes as a multiset
    (right set, any order). -1 elsewhere and for answers without brackets. Level k is the k-th
    bracket of the answer (the nodes at distance k from the source)."""
    n = len(rows)
    level_ok = np.full((n, MAX_DEPTH), -1, dtype=np.int8)
    level_set = np.full((n, MAX_DEPTH), -1, dtype=np.int8)
    if n == 0:
        return level_ok, level_set
    starts = np.flatnonzero((np.diff(rows) != 0) | (np.diff(queries) != 0)) + 1
    for g in np.split(np.arange(n), starts):
        if queries[g[0]] < 0:
            continue
        lvl = np.cumsum(targets[g] == OPEN)
        fin = g[roles[g] == ROLE_FINAL]
        if lvl[-1] == 0 or len(fin) != 1:
            continue
        inner = roles[g] != ROLE_FINAL
        nodes = inner & (roles[g] == ROLE_INTERMEDIATE)
        for k in range(1, min(int(lvl[-1]), MAX_DEPTH) + 1):
            m = inner & (lvl == k)
            level_ok[fin[0], k - 1] = bool(correct[g][m].all())
            mk = nodes & (lvl == k)
            level_set[fin[0], k - 1] = bool(np.array_equal(np.sort(preds[g][mk]), np.sort(targets[g][mk])))
    return level_ok, level_set


def length_batches(lengths: List[int], max_tokens: int, max_batch: int = 256) -> List[List[int]]:
    """Indices grouped by length (sorted), each group with at most max_tokens padded tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    groups, cur = [], []
    for i in order:
        if cur and ((len(cur) + 1) * lengths[i] > max_tokens or len(cur) >= max_batch):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def load_set(path: str, num: Optional[int] = None, max_tokens: int = 131072) -> dict:
    """The first `num` samples (all if None) of a stored set, collated into length batches on the CPU,
    with each sample's number of targets; for strided sets (stride_mix), also the hop metadata
    (storage.hop_metadata) as [B, L] tensors."""
    st = StoredSet(path)
    n = len(st) if num is None else min(num, len(st))
    recs = [st.get(i) for i in range(n)]
    hops = st.config.stride_mix is not None and st.config.answer_format == "dfs_term"
    batches = []
    for g in length_batches([len(r["tokens"]) for r in recs], max_tokens):
        batch = collate([to_item(recs[i], i) for i in g])
        batch["num_targets"] = torch.tensor([recs[i]["num_targets"] for i in g])
        if hops:
            L = batch["tokens"].shape[1]
            for k in HOP_KEYS:
                batch[k] = torch.full((len(g), L), HOP_FILL[k], dtype=torch.long)
            for row, i in enumerate(g):
                hm = hop_metadata(recs[i]["tokens"], recs[i]["queries"])
                for k in HOP_KEYS:
                    batch[k][row, :len(hm[k])] = torch.as_tensor(hm[k].astype(np.int64))
        batches.append(batch)
    return {"name": path, "config": st.config, "batches": batches, "num_samples": n,
            "tokens_mean": float(np.mean([len(r["tokens"]) for r in recs])),
            "tokens_max": int(max(len(r["tokens"]) for r in recs))}


@torch.no_grad()
def evaluate_set(model, loaded: dict, device, amp: bool = True, by_db: Optional[bool] = None) -> dict:
    """Accuracy of final answers with a 95% interval, number of answers, chance (mean 1 / #targets),
    mean loss on final answers; the same for each sample's first query only (first_query_*: no
    earlier answer in the context, so the elimination heuristic can't help); for sets with several
    queries per sample, also by the query's (d, b); for sets whose first queries have several
    depths (branchings), first-query results by depth (first_query_by_depth["d1"], ...) and by
    branching (first_query_by_branching["b1"], ...). Exact match (every answer token right, see
    objective.query_exact; the final answer's accuracy in the direct format): exact_match and
    first_query_exact_match, and for sets mixing depths, exact_match_by_depth["d1"] and
    first_query_exact_match_by_depth["d1"], ... (summaries like the others), likewise by
    branching for sets mixing branchings (exact_match_by_branching["b1"], ...). For answers with
    brackets (frontier), first_query_levels["d<d>"] per depth of the first queries: n, level[k - 1]
    (bracket level k entirely right under teacher forcing), level_set[k - 1] (its nodes right as a
    set, in any order) and final (the final selection, given the correct brackets). For dfs and
    path answers, first_query_token_kinds["d<d>"][kind] per depth of the first queries: n and
    accuracy of the answer tokens of each kind (score_batch: successor, backtrack, branch_start,
    separator, terminal, end), and for dfs_sep and dfs_term first_query_separator_by_position["d<d>"]:
    n[i - 1] and accuracy[i - 1] of the separators after node i of a branch (i = 1 ... d - 1 in
    dfs_sep, ... d in dfs_term, where ">" also follows the branch's end); likewise
    first_query_successor_by_position (the node at level i of its branch, i = 2 ... d; n is 0 at
    i = 1, a branch start) and, in dfs_term, first_query_terminal_by_position (⊥ or ★ after the
    node at level i: i = d). For dfs, dfs_sep and
    dfs_term, also first_query_branch_start_by_offset["d<d>"] and first_query_backtrack_by_offset:
    the offsets within the answer at which tokens of that kind occur (answer_offsets), with n and
    accuracy at each. For strided dfs_term sets, first_query_hops[step]["d<d>"] (hop_summary): the
    token after each step token by the kind of landing, wrong nodes equal to the 1-hop successor,
    and nodes by the order of the two hops' edges."""
    was_training = model.training
    model.eval()
    tok_keys = ("tok_kind", "tok_correct", "tok_depth", "tok_query_index", "tok_branch_pos", "tok_offset",
                "tok_is_hop1") + tuple(f"tok_{k}" for k in HOP_KEYS)
    cols = {k: [] for k in ("correct", "exact", "level_ok", "level_set", "loss", "depth", "branching", "query_index",
                            "chance") + tok_keys}
    for batch in loaded["batches"]:
        dev = to_device(batch, device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                            enabled=amp and torch.device(device).type == "cuda"):
            s = score_batch(model, dev)
        for k in ("correct", "exact", "level_ok", "level_set", "loss", "depth", "branching", "query_index") + tok_keys:
            cols[k].append(s[k])
        cols["chance"].append(1.0 / batch["num_targets"].numpy()[s["row"]])
    model.train(was_training)
    c = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}

    def summary(m, col="correct"):
        n, k = int(m.sum()), int(c[col][m].sum())
        lo, hi = wilson(k, n)
        return {"n": n, "correct": k, "accuracy": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi,
                "chance": float(c["chance"][m].mean()) if n else float("nan"),
                "loss": float(c["loss"][m].mean()) if n else float("nan")}
    out = summary(np.ones(len(c["correct"]), dtype=bool))
    out.update({f"first_query_{k}": v for k, v in summary(c["query_index"] == 0).items()})
    first = c["query_index"] == 0
    for key, col, prefix in (("first_query_by_depth", "depth", "d"), ("first_query_by_branching", "branching", "b")):
        values = sorted(set(c[col][first].tolist()))
        if len(values) > 1:
            out[key] = {f"{prefix}{int(v)}": summary(first & (c[col] == v)) for v in values}
    everything = np.ones(len(c["correct"]), dtype=bool)
    out["exact_match"] = summary(everything, "exact")["accuracy"]
    out["first_query_exact_match"] = summary(first, "exact")["accuracy"]
    for col, prefix in (("depth", "d"), ("branching", "b")):  # sets mixing depths (branchings) only
        values = sorted(set(c[col].tolist()))
        if len(values) > 1:
            for key, m in ((f"exact_match_by_{col}", everything), (f"first_query_exact_match_by_{col}", first)):
                out[key] = {f"{prefix}{int(v)}": summary(m & (c[col] == v), "exact") for v in values}
    lv, ls = c["level_ok"], c["level_set"]
    if lv.ndim == 2 and (lv >= 0).any():
        out["first_query_levels"] = {}
        for d in sorted(set(c["depth"][first].tolist())):
            m = first & (c["depth"] == d)
            levels = [k for k in range(MAX_DEPTH) if (lv[m, k] >= 0).any()]
            out["first_query_levels"][f"d{int(d)}"] = {
                "n": int(m.sum()), "final": float(c["correct"][m].mean()),
                "level": [float(lv[m, k][lv[m, k] >= 0].mean()) for k in levels],
                "level_set": [float(ls[m, k][ls[m, k] >= 0].mean()) for k in levels]}
    if loaded["config"].answer_format in KIND_FORMATS:
        tf = c["tok_query_index"] == 0
        out["first_query_token_kinds"] = {}
        for d in sorted(set(c["tok_depth"][tf].tolist())):
            entry = {}
            for i, kind in enumerate(TOKEN_KINDS):
                m = tf & (c["tok_depth"] == d) & (c["tok_kind"] == i)
                if m.any():
                    entry[kind] = {"n": int(m.sum()), "accuracy": float(c["tok_correct"][m].mean())}
            out["first_query_token_kinds"][f"d{int(d)}"] = entry
        for kind in ("separator", "successor", "terminal"):  # by position within the branch
            if kind == "successor" and loaded["config"].answer_format not in ("dfs_sep", "dfs_term"):
                continue
            if not (c["tok_kind"] == TOKEN_KINDS.index(kind)).any():
                continue
            key = f"first_query_{kind}_by_position"
            out[key] = {}
            for d in sorted(set(c["tok_depth"][tf].tolist())):
                m = tf & (c["tok_depth"] == d) & (c["tok_kind"] == TOKEN_KINDS.index(kind))
                pos = range(1, int(c["tok_branch_pos"][m].max()) + 1) if m.any() else []
                ms = [m & (c["tok_branch_pos"] == i) for i in pos]
                out[key][f"d{int(d)}"] = {
                    "n": [int(x.sum()) for x in ms],
                    "accuracy": [float(c["tok_correct"][x].mean()) if x.any() else float("nan") for x in ms]}
        if (c["tok_kind"] == TOKEN_KINDS.index("backtrack")).any():  # dfs and dfs_sep
            for kind in ("branch_start", "backtrack"):
                key = f"first_query_{kind}_by_offset"
                out[key] = {}
                for d in sorted(set(c["tok_depth"][tf].tolist())):
                    m = tf & (c["tok_depth"] == d) & (c["tok_kind"] == TOKEN_KINDS.index(kind))
                    offsets = sorted(set(c["tok_offset"][m].tolist()))
                    ms = [m & (c["tok_offset"] == o) for o in offsets]
                    out[key][f"d{int(d)}"] = {"offset": [int(o) for o in offsets], "n": [int(x.sum()) for x in ms],
                                              "accuracy": [float(c["tok_correct"][x].mean()) for x in ms]}
    if (c["tok_hop_k"] > 0).any():  # strided dfs_term sets
        out["first_query_hops"] = hop_summary(c)
    out["num_samples"] = loaded["num_samples"]
    out["tokens_mean"] = loaded["tokens_mean"]
    if "tokens_max" in loaded:
        out["tokens_max"] = loaded["tokens_max"]
    if by_db is None:
        by_db = loaded["config"].num_queries.max > 1
    if by_db:
        out["by_db"] = {f"d{d}_b{b}": dict(summary((c["depth"] == d) & (c["branching"] == b)), depth=int(d),
                                           branching=int(b))
                        for d, b in sorted(set(zip(c["depth"].tolist(), c["branching"].tolist())))}
    return out


def hop_summary(c: dict) -> dict:
    """First queries of a strided set: for each step token (">", ">1", ">2", ...) and depth, the
    accuracy of the token after it by the kind of landing (node; terminal_exact: the branch's
    terminal reached at the last hop; terminal_absorbed: reached earlier, the last hops on the
    absorbing edge), each {n, accuracy}; for nodes also node_wrong (wrong node predictions) and
    node_wrong_is_hop1 (their share equal to the 1-hop successor of the node the step starts
    from), and for steps of 2 or more hops node_edge_after / node_edge_before: nodes whose
    second hop's edge comes after / before the first hop's in the edge list."""
    tf = (c["tok_query_index"] == 0) & (c["tok_hop_k"] > 0)
    out = {}

    def acc(m):
        return {"n": int(m.sum()), "accuracy": float(c["tok_correct"][m].mean()) if m.any() else float("nan")}
    for k, given in sorted(set(zip(c["tok_hop_k"][tf].tolist(), c["tok_hop_given"][tf].tolist()))):
        ms = tf & (c["tok_hop_k"] == k) & (c["tok_hop_given"] == given)
        entry = {}
        for d in sorted(set(c["tok_depth"][ms].tolist())):
            md = ms & (c["tok_depth"] == d)
            e = {name: acc(md & (c["tok_hop_kind"] == kind)) for kind, name in HOP_KINDS.items()
                 if (md & (c["tok_hop_kind"] == kind)).any()}
            node = md & (c["tok_hop_kind"] == 1)
            if node.any():
                wrong = node & ~c["tok_correct"].astype(bool)
                e["node_wrong"] = int(wrong.sum())
                e["node_wrong_is_hop1"] = float(c["tok_is_hop1"][wrong].mean()) if wrong.any() else float("nan")
                if k >= 2:
                    e["node_edge_after"] = acc(node & (c["tok_hop_order"] == 1))
                    e["node_edge_before"] = acc(node & (c["tok_hop_order"] == 0))
            entry[f"d{int(d)}"] = e
        out[step_name(k, given)] = entry
    return out


def find_sets(suite_dir: str, only: Optional[Iterable[str]] = None, skip: Optional[Iterable[str]] = None) -> List[str]:
    """Names (paths relative to suite_dir) of the stored sets, selected by name prefixes."""
    names = sorted(os.path.relpath(dp, suite_dir) for dp, _, files in os.walk(suite_dir) if "meta.json" in files)
    if only:
        names = [n for n in names if any(n.startswith(p) for p in only)]
    if skip:
        names = [n for n in names if not any(n.startswith(p) for p in skip)]
    return names
