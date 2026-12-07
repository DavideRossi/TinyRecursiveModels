"""Model configuration: every hyperparameter of the model family, saved as JSON with each run."""
import dataclasses
import json
import math

from ..dataset_generation.vocab import VOCAB

INJECTIONS = ("add", "linear")
POSITIONS = ("rope", "learned")


@dataclasses.dataclass
class ModelConfig:
    """embedding -> prelude (P layers) -> core (C layers) x n_loops -> coda (K layers) -> RMSNorm -> head

    The core's weights are shared across its n_loops iterations, with the prelude's output e
    injected at each: s_0 = 0, s_{i+1} = core(s_i + e).
    width: residual stream size d; num_heads x head_dim: attention size (= width by default)
    mlp_hidden: SwiGLU hidden size m; init_std: std of every weight at initialization except the
    embedding (the output projections of attention and MLP get init_std / sqrt(2 * effective_depth));
    embed_init_std: std of the (tied) embedding, 0 for 1 / sqrt(width), resolved at construction
    so that the saved config holds the value used.
    input_injection: inject e before every core iteration after the first (the default); false:
    plain repetition, s_{i+1} = core(s_i) with s_1 = core(e) (the (k x L) looping of Saunshi et al.
    2025).
    injection: how e is injected. "add": s_{i+1} = core(s_i + e); the core's residual stream keeps
    every injected copy, so the state holds i copies of e after i iterations. "linear":
    s_{i+1} = core(W [s_i ; e]), W a learned map from 2 * width to width, shared across iterations
    and initialized to [I, I] / 2 (Huginn-style; nothing accumulates). Only with input_injection
    and n_loops > 1.
    positions: "rope" (rotary embeddings on queries and keys in every layer, the default) or
    "learned" (a learned absolute position embedding added to the token embedding, Normal(0,
    init_std) at init, and no rotary: as GPT-2 and Sanford et al.).
    input_injection, injection and positions are left out of the saved config at their defaults,
    so existing configs are unchanged."""
    vocab_size: int = VOCAB.size
    width: int = 256
    num_heads: int = 4
    head_dim: int = 64
    mlp_hidden: int = 704
    prelude_layers: int = 0
    core_layers: int = 8
    coda_layers: int = 0
    n_loops: int = 1
    max_positions: int = 8192
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    init_std: float = 0.02
    embed_init_std: float = 0.0
    input_injection: bool = True
    injection: str = "add"
    positions: str = "rope"

    def __post_init__(self):
        if self.injection not in INJECTIONS:
            raise ValueError(f"injection must be one of {INJECTIONS}, got {self.injection!r}")
        if self.positions not in POSITIONS:
            raise ValueError(f"positions must be one of {POSITIONS}, got {self.positions!r}")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even (rotary embeddings)")
        for k in ("vocab_size", "width", "num_heads", "head_dim", "mlp_hidden", "max_positions"):
            if getattr(self, k) < 1:
                raise ValueError(f"{k} must be >= 1")
        if min(self.prelude_layers, self.core_layers, self.coda_layers) < 0 or self.num_layers < 1:
            raise ValueError("layer counts must be >= 0, with at least one layer")
        if self.n_loops < 1:
            raise ValueError("n_loops must be >= 1")
        if self.n_loops > 1 and self.core_layers < 1:
            raise ValueError("n_loops > 1 needs at least one core layer")
        if self.embed_init_std < 0:
            raise ValueError("embed_init_std must be >= 0 (0: 1 / sqrt(width))")
        if self.embed_init_std == 0:
            self.embed_init_std = 1.0 / math.sqrt(self.width)

    @property
    def num_layers(self) -> int:
        """Distinct layers (P + C + K): what the parameter count depends on."""
        return self.prelude_layers + self.core_layers + self.coda_layers

    @property
    def effective_depth(self) -> int:
        """Layers applied in a forward pass (P + n_loops * C + K): the depth used to scale the
        output projections."""
        return self.prelude_layers + self.n_loops * self.core_layers + self.coda_layers

    @property
    def linear_injection(self) -> bool:
        """Whether the model has the injection map W (injection "linear", used)."""
        return self.input_injection and self.injection == "linear" and self.n_loops > 1

    def expected_num_params(self) -> int:
        """V*d (tied embedding) + d (final norm) + per layer: q, k, v, o + SwiGLU + 2 norm gains;
        + 2 d^2 for the injection map W."""
        d, a, m = self.width, self.num_heads * self.head_dim, self.mlp_hidden
        per_layer = 4 * d * a + 3 * d * m + 2 * d
        return (self.vocab_size * d + d + self.num_layers * per_layer + (2 * d * d if self.linear_injection else 0)
                + (self.max_positions * d if self.positions == "learned" else 0))

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        if self.input_injection:
            del out["input_injection"]  # the configs of existing checkpoints are unchanged
        if self.injection == "add":
            del out["injection"]
        if self.positions == "rope":
            del out["positions"]
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1)
