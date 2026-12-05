"""The looped LM family:

    embedding -> prelude (P layers) -> core (C layers) x n_loops -> coda (K layers) -> RMSNorm -> head

The core is one module list applied n_loops times (shared weights), with input injection: e is
the prelude's output, s_0 = 0 and s_{i+1} = core(s_i + e), so the first iteration sees exactly e
and n_loops = 1 is the plain stack of P + C + K layers. Every iteration runs over the whole
sequence with causal attention; gradients flow through all iterations. The head is tied to the
input embedding.
"""
import math

import torch
from torch import nn

from .config import ModelConfig
from .layers import Block, RMSNorm, RotaryEmbedding


class LoopedLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = c = config

        def stack(n):
            return nn.ModuleList(Block(c.width, c.num_heads, c.head_dim, c.mlp_hidden, c.norm_eps) for _ in range(n))
        self.embed = nn.Embedding(c.vocab_size, c.width)
        self.prelude = stack(c.prelude_layers)
        self.core = stack(c.core_layers)
        self.coda = stack(c.coda_layers)
        self.final_norm = RMSNorm(c.width, c.norm_eps)
        self.rotary = RotaryEmbedding(c.head_dim, c.max_positions, c.rope_base)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Normal(0, init_std) everywhere except the embedding, Normal(0, embed_init_std); attention
        and MLP output projections scaled by 1 / sqrt(2 * effective_depth) (P + n_loops * C + K);
        norm gains 1."""
        std, out_std = self.config.init_std, self.config.init_std / math.sqrt(2 * self.config.effective_depth)
        for name, p in self.named_parameters():
            if name.endswith("norm.weight"):
                nn.init.ones_(p)
            elif name == "embed.weight":
                nn.init.normal_(p, 0.0, self.config.embed_init_std)
            elif name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, 0.0, out_std)
            else:
                nn.init.normal_(p, 0.0, std)

    def forward(self, tokens: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        """tokens [B, S] -> final hidden states [B, S, d] (after the final norm). Use head() for logits.
        attn_mask: None (causal attention), or a boolean mask [B, 1, S, S] used by every attention
        layer instead (True: may attend; diagnostics)."""
        S = tokens.shape[1]
        if S > self.config.max_positions:
            raise ValueError(f"sequence of {S} tokens, more than max_positions = {self.config.max_positions}")
        cos, sin = self.rotary(S)
        e = self.embed(tokens)
        for block in self.prelude:
            e = block(e, cos, sin, attn_mask)
        x = e  # iteration 1: s_0 + e = e
        for i in range(self.config.n_loops):
            if i and self.config.input_injection:
                x = x + e  # input injection
            for block in self.core:
                x = block(x, cos, sin, attn_mask)
        for block in self.coda:
            x = block(x, cos, sin, attn_mask)
        return self.final_norm(x)

    def head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Logits from hidden states (any leading shape), with the tied embedding."""
        return hidden @ self.embed.weight.to(hidden.dtype).t()

    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """Full logits [B, S, V] (tests and inspection; training computes the head at loss positions only)."""
        return self.head(self(tokens))

    @torch.no_grad()
    def embed_norms(self) -> dict:
        """Mean and maximum L2 norm of the embedding rows (= the head's rows, tied), over the
        whole vocabulary and over the node names only."""
        from ..dataset_generation.vocab import VOCAB
        norms = self.embed.weight.float().norm(dim=1)
        names = torch.tensor([VOCAB.is_node(i) for i in range(len(norms))], device=norms.device)
        return {"embed_norm_mean": norms.mean().item(), "embed_norm_max": norms.max().item(),
                "embed_norm_names_mean": norms[names].mean().item(), "embed_norm_names_max": norms[names].max().item()}

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
