"""p-hop induction data (README.md), independent of the graph task.

Definition (Sanford et al. 2024, Definition 4.1; Saunshi et al. 2025, Definition A.1), with
positions 1 ... n:

    find^1(i) = max({0} ∪ {j <= i : x_{j-1} = x_i})     the position after the most recent
                                                        earlier occurrence of x_i
    find^p(i) = find^1(find^{p-1}(i))                   (find^1(0) = 0)
    hop_p(x)_i = x_{find^p(i)} if find^p(i) != 0, else ⊥ (undefined)

Here positions are 0-based (find is -1 when undefined) and the target of an undefined hop is -1
(masked). hop_0 is the identity. j = i is allowed by the definition (when x_{i-1} = x_i, a fixed
point); the samplers never repeat a symbol twice in a row, so it never occurs in the data.

A sample is a pure function of (config, split, seed, index): its symbols come from a generator
seeded by those alone. Samplers:
    norepeat: x_1 uniform, then each symbol uniform among the others (Sanford et al.)
    saunshi:  norepeat, drawn again until hop_p at the last position is defined (an approximation
              of Saunshi et al.'s construction, which places a p-hop chain and fills around it)
Targets: "all", hop_p at every position (undefined: -1); "last", at the last position only.
"""
import dataclasses
from typing import Tuple

import numpy as np

SPLITS = {"train": 0, "eval": 1}
SAMPLERS = ("norepeat", "saunshi")
TARGETS = ("all", "last")
MAX_DRAWS = 1000  # saunshi: draws before giving up


@dataclasses.dataclass
class PhopConfig:
    p: int = 16
    alphabet: int = 4
    length: int = 256
    sampler: str = "norepeat"
    target: str = "all"
    train_size: int = 0  # 0: every training sample new; else the training set is indices 0 ... train_size - 1

    def __post_init__(self):
        if self.p < 0 or self.alphabet < 2 or self.length < 2:
            raise ValueError("p >= 0, alphabet >= 2 and length >= 2 required")
        if self.sampler not in SAMPLERS or self.target not in TARGETS:
            raise ValueError(f"sampler in {SAMPLERS}, target in {TARGETS}")
        if self.train_size < 0:
            raise ValueError("train_size must be >= 0")


def find1(x: np.ndarray) -> np.ndarray:
    """find^1 for each sequence of x [B, n] (0-based positions, -1 undefined): one pass with the last
    occurrence of each symbol."""
    B, n = x.shape
    out = np.full((B, n), -1, dtype=np.int64)
    last = np.full((B, int(x.max()) + 1), -1, dtype=np.int64)
    rows = np.arange(B)
    for i in range(n):
        prev = last[rows, x[:, i]]
        out[:, i] = np.where(prev >= 0, prev + 1, -1)
        last[rows, x[:, i]] = i
    return out


def hops(x: np.ndarray, p: int) -> Tuple[np.ndarray, np.ndarray]:
    """(find^p, hop_p) for each sequence of x [B, n]; -1 where undefined."""
    f = find1(x)
    ptr = np.broadcast_to(np.arange(x.shape[1]), x.shape).copy()
    for _ in range(p):
        ptr = np.where(ptr >= 0, np.take_along_axis(f, np.maximum(ptr, 0), axis=1), -1)
    return ptr, np.where(ptr >= 0, np.take_along_axis(x, np.maximum(ptr, 0), axis=1), -1)


def _rng(split: str, seed: int, index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([7000 + SPLITS[split], int(seed), int(index)]))


def _norepeat(rng: np.random.Generator, cfg: PhopConfig) -> np.ndarray:
    steps = rng.integers(1, cfg.alphabet, size=cfg.length - 1)  # 1 ... alphabet - 1: never the same symbol
    first = rng.integers(cfg.alphabet)
    return (first + np.concatenate([[0], np.cumsum(steps)])) % cfg.alphabet


def sample(cfg: PhopConfig, split: str, seed: int, index: int) -> np.ndarray:
    """The symbols of one sample [n] (int64)."""
    return batch(cfg, split, seed, [index])[0][0]


def batch(cfg: PhopConfig, split: str, seed: int, indices) -> Tuple[np.ndarray, np.ndarray]:
    """(symbols [B, n], targets [B, n]) of the samples with these indices: the target is hop_p, -1
    where undefined, and with target "last" -1 everywhere but the last position. Each sample's
    draws come from its own generator; saunshi draws a sample again (from that generator) until its
    last position's hop is defined, so a sample is the same whatever batch it is in."""
    rngs = [_rng(split, seed, i) for i in indices]
    x = np.stack([_norepeat(r, cfg) for r in rngs])
    f, y = hops(x, cfg.p)
    if cfg.sampler == "saunshi":
        for b in np.flatnonzero(f[:, -1] < 0):
            for _ in range(MAX_DRAWS - 1):
                x[b] = _norepeat(rngs[b], cfg)
                fb, yb = hops(x[b:b + 1], cfg.p)
                if fb[0, -1] >= 0:
                    y[b] = yb[0]
                    break
            else:
                raise RuntimeError(f"no sequence with a defined {cfg.p}-hop at the last position in {MAX_DRAWS} draws")
    if cfg.target == "last":
        y[:, :-1] = -1
    return x, y


def train_indices(cfg: PhopConfig, step: int, batch_size: int) -> np.ndarray:
    """The training indices of batch `step`: consecutive samples, cycling through the training set if
    it is finite."""
    idx = np.arange(step * batch_size, (step + 1) * batch_size, dtype=np.int64)
    return idx % cfg.train_size if cfg.train_size else idx
