"""The shared vocabulary: special tokens, then one token per node name, then (TERM_VOCAB and
STRIDE_VOCAB) the two terminal tokens, then (STRIDE_VOCAB only) the stride tokens.

Every set (training stream, evaluation sets) uses the same vocabulary of NODE_POOL node names, so
token ids mean the same thing everywhere. A configuration may draw names from a smaller pool (the
first pool_size names), for debugging only.

VOCAB is the vocabulary of every set without terminal edges (2,059 tokens). TERM_VOCAB appends the
terminal tokens of terminal_edges (README, "Terminal edges") after the node names: "⊥" (DEAD_END,
the successor of a dead end) and "★" (TARGET_END, the successor of a target). Every id of VOCAB
means the same in TERM_VOCAB, and VOCAB (its tokens and fingerprint) is unchanged.

STRIDE_VOCAB (2,069 tokens) appends the stride tokens ">1" ... ">8" (ids 2061 ... 2068) after the
terminals, for absorbing terminal edges and strided dfs_term answers (dataset README, "Strides"):
">k x" says that x is k hops ahead of the node written before. ">1" means the same as ">" (one hop)
but is a different token. TERM_VOCAB and its fingerprint are unchanged.

PROPOSE_VOCAB (2,070 tokens) appends one token after the strides, "try" (PROPOSE, id 2069), for the
proposal prompts "Q: x try c ?" (TaskConfig.proposal: the query names the child of x the walk
starts from). STRIDE_VOCAB and every id before it are unchanged.
"""
import hashlib
import json
from typing import Iterable, List, Sequence

PAD, BOS, EOS, ARROW, TARGETS, QUERY, ASK, OPEN, CLOSE, BACKTRACK, SEP = range(11)
SPECIALS = ["<pad>", "<bos>", "<eos>", ">", "T:", "Q:", "?", "[", "]", "<bt>", ";"]
NODE_POOL = 2048
TERMINALS = ["⊥", "★"]
DEAD_END, TARGET_END = len(SPECIALS) + NODE_POOL, len(SPECIALS) + NODE_POOL + 1  # 2059, 2060
MAX_STRIDE = 8
STRIDES = [f">{k}" for k in range(1, MAX_STRIDE + 1)]
STRIDE_BASE = TARGET_END + 1  # 2061: the id of ">1"; ">k" is STRIDE_BASE + k - 1
STRIDE_TOKENS = tuple(range(STRIDE_BASE, STRIDE_BASE + MAX_STRIDE))
PROPOSE_NAME = "try"
PROPOSE = STRIDE_BASE + MAX_STRIDE  # 2069: the proposal token, after the strides


def stride_token(k: int) -> int:
    """Token id of ">k"."""
    if not 1 <= k <= MAX_STRIDE:
        raise ValueError(f"stride {k} outside 1..{MAX_STRIDE}")
    return STRIDE_BASE + k - 1


def hops(step: int) -> int:
    """Hops of a step token: 1 for ">", k for ">k"."""
    if step == ARROW:
        return 1
    if step in STRIDE_TOKENS:
        return step - STRIDE_BASE + 1
    raise ValueError(f"token {step} is not a step token (> or >k)")


class Vocab:
    def __init__(self, node_pool: int = NODE_POOL, terminals: bool = False, strides: bool = False,
                 propose: bool = False):
        if node_pool < 1:
            raise ValueError(f"node_pool must be positive, got {node_pool}")
        if terminals and node_pool != NODE_POOL:
            raise ValueError("the terminal tokens follow the full pool of node names")
        if strides and not terminals:
            raise ValueError("the stride tokens follow the terminal tokens")
        if propose and not strides:
            raise ValueError("the proposal token follows the stride tokens")
        self.node_pool = int(node_pool)
        self.terminals = bool(terminals)
        self.strides = bool(strides)
        self.propose = bool(propose)
        self.tokens: List[str] = (SPECIALS + [f"n{i}" for i in range(self.node_pool)] + (TERMINALS if terminals else [])
                                  + (STRIDES if strides else []) + ([PROPOSE_NAME] if propose else []))
        self.ids = {t: i for i, t in enumerate(self.tokens)}

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def first_node(self) -> int:
        return len(SPECIALS)

    def node(self, name_index: int) -> int:
        """Token id of node name n<name_index>."""
        if not 0 <= name_index < self.node_pool:
            raise ValueError(f"node name index {name_index} outside the pool of {self.node_pool}")
        return self.first_node + int(name_index)

    def is_node(self, token: int) -> bool:
        return self.first_node <= int(token) < self.first_node + self.node_pool

    def is_terminal(self, token: int) -> bool:
        return self.terminals and int(token) in (DEAD_END, TARGET_END)

    def is_stride(self, token: int) -> bool:
        return self.strides and int(token) in STRIDE_TOKENS

    def decode(self, ids: Iterable[int]) -> List[str]:
        return [self.tokens[int(i)] for i in ids]

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.ids[t] for t in tokens]

    def to_text(self, ids: Iterable[int], pretty: bool = True) -> str:
        """Readable string. pretty: one line for the edges, the targets and each query."""
        words = self.decode(ids)
        if not pretty:
            return " ".join(words)
        out, line = [], []
        for w in words:
            if w in ("T:", "Q:") and line:
                out.append(" ".join(line))
                line = []
            line.append(w)
            if w in ("<bos>",):
                out.append(" ".join(line))
                line = []
        if line:
            out.append(" ".join(line))
        return "\n".join(out)

    def to_json(self) -> dict:
        out = {"node_pool": self.node_pool, "specials": SPECIALS}
        if self.terminals:  # VOCAB's file stays as it was
            out["terminals"] = TERMINALS
        if self.strides:
            out["strides"] = STRIDES
        if self.propose:
            out["propose"] = [PROPOSE_NAME]
        out["tokens"] = self.tokens
        return out

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.tokens).encode()).hexdigest()[:16]

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=1)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path) as f:
            data = json.load(f)
        vocab = cls(data["node_pool"], terminals=bool(data.get("terminals")), strides=bool(data.get("strides")),
                    propose=bool(data.get("propose")))
        if data["tokens"] != vocab.tokens:
            raise ValueError(f"{path} does not match the vocabulary of this code version")
        return vocab


VOCAB = Vocab()
TERM_VOCAB = Vocab(terminals=True)
STRIDE_VOCAB = Vocab(terminals=True, strides=True)
PROPOSE_VOCAB = Vocab(terminals=True, strides=True, propose=True)


def vocab_for(terminal_edges: bool, absorbing_terminals: bool = False, proposal: bool = False) -> Vocab:
    """The vocabulary a set or stream needs: PROPOSE_VOCAB with proposal prompts, STRIDE_VOCAB with
    absorbing terminal edges (the configurations of strided answers), TERM_VOCAB with terminal
    edges, VOCAB otherwise."""
    if proposal:
        return PROPOSE_VOCAB
    if absorbing_terminals:
        return STRIDE_VOCAB
    return TERM_VOCAB if terminal_edges else VOCAB
