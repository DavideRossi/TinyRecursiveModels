"""Answer formats. A component's branches are given in canonical order (by the position of each
branch's first edge in the edge list) as lists of node token ids: branch[k] is the node at level
k + 1, and branch[-1] is its end (the target or a dead end)."""
from typing import Callable, List, Optional, Sequence, Tuple

from .vocab import ARROW, BACKTRACK, CLOSE, DEAD_END, OPEN, TARGET_END, hops

# Token roles (per-token metadata). terminal: "⊥" / "★" in dfs_term answers. stride: a stride token
# ">k" in a dfs_term answer, given (not predicted: no loss, not part of exact match).
(ROLE_OTHER, ROLE_FINAL, ROLE_INTERMEDIATE, ROLE_BRACKET, ROLE_BACKTRACK, ROLE_END, ROLE_TERMINAL,
 ROLE_STRIDE) = range(8)
ROLE_NAMES = ["other", "final", "intermediate", "bracket", "backtrack", "end", "terminal", "stride"]


def answer_tokens(fmt: str, branches: Sequence[Sequence[int]], target_branch: int,
                  source: int = -1, step: Optional[Callable[[], int]] = None) -> Tuple[List[int], List[int]]:
    """(token ids, roles) of the answer to a query, without the end token (; or EOS). source: the
    queried node (needed by "copy" only). step: (dfs_term) draws each step token of a branch after
    its first node, ">" (role bracket) or a stride token ">k" (role stride); None: always ">"."""
    path = list(branches[target_branch])
    target = path[-1]
    if fmt == "copy":  # pipeline check: the answer is the queried name itself
        if source < 0:
            raise ValueError("answer format 'copy' needs the source")
        ids = [source]
        roles = [ROLE_FINAL]
    elif fmt == "direct":
        ids = [target]
        roles = [ROLE_FINAL]
    elif fmt == "path":
        ids = path
        roles = [ROLE_INTERMEDIATE] * (len(path) - 1) + [ROLE_FINAL]
    elif fmt == "frontier":
        ids, roles = [], []
        for level in range(len(path)):
            ids += [OPEN] + [b[level] for b in branches] + [CLOSE]
            roles += [ROLE_BRACKET] + [ROLE_INTERMEDIATE] * len(branches) + [ROLE_BRACKET]
        ids.append(target)
        roles.append(ROLE_FINAL)
    elif fmt == "dfs":
        ids, roles = [], []
        for k, b in enumerate(branches):
            if k == target_branch:
                ids += list(b)
                roles += [ROLE_INTERMEDIATE] * (len(b) - 1) + [ROLE_FINAL]
                break
            ids += list(b) + [BACKTRACK]
            roles += [ROLE_INTERMEDIATE] * len(b) + [ROLE_BACKTRACK]
    elif fmt == "dfs_sep":  # dfs with the nodes of a branch joined by ">" (role bracket: a structural token)
        ids, roles = [], []
        for k, b in enumerate(branches):
            for i, node in enumerate(b):
                if i:
                    ids.append(ARROW)
                    roles.append(ROLE_BRACKET)
                ids.append(node)
                roles.append(ROLE_INTERMEDIATE)
            if k == target_branch:
                roles[-1] = ROLE_FINAL
                break
            ids.append(BACKTRACK)
            roles.append(ROLE_BACKTRACK)
    elif fmt == "dfs_term":  # dfs_sep with each branch's terminal edge: "c > x > ⊥ <bt> c' > t > ★"
        # With strides, each step ">k x" writes the node k hops ahead of the last node written, or
        # the branch's terminal once the walk reaches it ("c1 >2 x3 >2 ★"). The final role is on the
        # target when it is written, on ★ when a stride skips it.
        ids, roles = [], []
        for k, b in enumerate(branches):
            ids.append(b[0])
            roles.append(ROLE_INTERMEDIATE)
            i, last = 0, len(ids) - 1  # level index of the last node written, its position
            while True:
                s = step() if step is not None else ARROW
                ids.append(s)
                roles.append(ROLE_BRACKET if s == ARROW else ROLE_STRIDE)
                i += hops(s)
                if i < len(b):
                    ids.append(b[i])
                    roles.append(ROLE_INTERMEDIATE)
                    last = len(ids) - 1
                else:
                    ids.append(TARGET_END if k == target_branch else DEAD_END)
                    roles.append(ROLE_TERMINAL)
                    break
            if k == target_branch:
                if ids[last] == b[-1]:
                    roles[last] = ROLE_FINAL
                else:
                    roles[-1] = ROLE_FINAL
                break
            ids.append(BACKTRACK)
            roles.append(ROLE_BACKTRACK)
    elif fmt == "dfs_dead":  # dfs_sep with "> ⊥" after each dead end: "b1 > b2 > ⊥ <bt> a1 > a2 > t"
        ids, roles = [], []
        for k, b in enumerate(branches):
            for i, node in enumerate(b):
                if i:
                    ids.append(ARROW)
                    roles.append(ROLE_BRACKET)
                ids.append(node)
                roles.append(ROLE_INTERMEDIATE)
            if k == target_branch:
                roles[-1] = ROLE_FINAL
                break
            ids += [ARROW, DEAD_END, BACKTRACK]
            roles += [ROLE_BRACKET, ROLE_TERMINAL, ROLE_BACKTRACK]
    else:
        raise ValueError(f"unknown answer format {fmt!r}")
    return ids, roles



def dfs_dead_tree(kids: dict, source: int, target: int):
    """dfs_dead on a fork tree (fork_tree.py): depth first from the source, each node's children in
    edge order (kids: node -> ordered children). Nodes joined by ">"; a dead leaf adds "> ⊥ <bt>",
    and the next node written (the next child of the latest fork with one left) follows without ">".
    Ends at the target. With every fork at the source it is answer_tokens' dfs_dead."""
    ids, roles = [], []

    def write(v):
        if ids and ids[-1] != BACKTRACK:
            ids.append(ARROW)
            roles.append(ROLE_BRACKET)
        ids.append(v)
        roles.append(ROLE_INTERMEDIATE)

    def explore(u) -> bool:
        for v in kids.get(u, []):
            write(v)
            if v == target:
                roles[-1] = ROLE_FINAL
                return True
            if v not in kids:
                ids.extend([ARROW, DEAD_END, BACKTRACK])
                roles.extend([ROLE_BRACKET, ROLE_TERMINAL, ROLE_BACKTRACK])
            elif explore(v):
                return True
        return False
    if not explore(source):
        raise ValueError("the target is not in the tree")
    return ids, roles


def max_answer_length(fmt: str, depth: int, branching: int) -> int:
    """Answer tokens (without the end token) in the worst case for one query."""
    return {"copy": 1, "direct": 1, "path": depth, "frontier": depth * (branching + 2) + 1,
            "dfs": branching * depth + branching - 1, "dfs_sep": 2 * branching * depth - 1,
            "dfs_term": 2 * branching * depth + 2 * branching - 1,
            "dfs_dead": 2 * branching * depth + 2 * (branching - 1) - 1}[fmt]
