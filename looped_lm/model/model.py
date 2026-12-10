"""The looped LM family:

    embedding -> prelude (P layers) -> core (C layers) x n_loops -> coda (K layers) -> RMSNorm -> head

The core is one module list applied n_loops times (shared weights), with input injection: e is
the prelude's output, s_1 = core(e) and s_{i+1} = core(s_i + e) (injection "add"; the residual
stream keeps every copy of e) or core(W [s_i ; e]) (injection "linear", W initialized to
[I, I] / 2), so the first iteration sees exactly e and n_loops = 1 is the plain stack of
P + C + K layers. Every iteration runs over the whole
sequence with causal attention; gradients flow through all iterations (unless forward's grad_last
truncates them). The iteration count can be set per call (forward's n_loops), and readout_states
reads the answer after every iteration. The head is tied to the input embedding.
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
        if c.linear_injection:
            self.inject = nn.Linear(2 * c.width, c.width, bias=False)  # W [s ; e]
        if c.positions == "learned":
            self.pos_embed = nn.Embedding(c.max_positions, c.width)  # Normal(0, init_std), as GPT-2's
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Normal(0, init_std) everywhere except the embedding, Normal(0, embed_init_std); attention
        and MLP output projections scaled by 1 / sqrt(2 * effective_depth) (P + n_loops * C + K);
        norm gains 1; the injection map W = [I, I] / 2."""
        std, out_std = self.config.init_std, self.config.init_std / math.sqrt(2 * self.config.effective_depth)
        for name, p in self.named_parameters():
            if name == "inject.weight":
                with torch.no_grad():
                    eye = torch.eye(self.config.width, dtype=p.dtype, device=p.device)
                    p.copy_(torch.cat([eye, eye], dim=1) / 2)
            elif name.endswith("norm.weight"):
                nn.init.ones_(p)
            elif name == "embed.weight":
                nn.init.normal_(p, 0.0, self.config.embed_init_std)
            elif name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, 0.0, out_std)
            else:
                nn.init.normal_(p, 0.0, std)

    def forward(self, tokens: torch.Tensor, attn_mask: torch.Tensor = None, n_loops: int = None,
                grad_last: int = None) -> torch.Tensor:
        """tokens [B, S] -> final hidden states [B, S, d] (after the final norm). Use head() for logits.
        attn_mask: None (causal attention), or a boolean mask [B, 1, S, S] used by every attention
        layer instead (True: may attend; diagnostics, and extrap's edge isolation). n_loops: the number of core iterations
        (default: the config's). grad_last: None (gradients through every iteration), or k >= 1:
        only the last k iterations are differentiated (truncated backpropagation; the earlier ones
        run without gradients)."""
        return self._run(tokens, attn_mask, n_loops=n_loops, grad_last=grad_last)[0]

    def _run(self, tokens: torch.Tensor, attn_mask: torch.Tensor = None, states: bool = False,
             n_loops: int = None, grad_last: int = None, readout=None):
        """(final hidden states, e, [s_1 ... s_n] if states else None). readout: None, or a function
        called after every iteration i = 1 ... n as readout(i, coda(s_i) after the final norm), the
        hidden states the head would read if the loop stopped there."""
        S = tokens.shape[1]
        if S > self.config.max_positions:
            raise ValueError(f"sequence of {S} tokens, more than max_positions = {self.config.max_positions}")
        n = self.config.n_loops if n_loops is None else int(n_loops)
        if n < 1 or (n > 1 and not self.core):
            raise ValueError(f"n_loops = {n}: must be >= 1, and > 1 needs core layers")
        if grad_last is not None and grad_last < 1:
            raise ValueError("grad_last must be None or >= 1")
        e, cos, sin = self.inputs(tokens)
        for block in self.prelude:
            e = block(e, cos, sin, attn_mask)
        x, kept = e, []  # iteration 1 sees e
        grad = torch.is_grad_enabled()
        for i in range(n):
            with torch.set_grad_enabled(grad and (grad_last is None or i >= n - grad_last)):
                if i:
                    x = self.inject_input(x, e)
                for block in self.core:
                    x = block(x, cos, sin, attn_mask)
            if states:
                kept.append(x)
            if readout is not None:
                readout(i + 1, self._coda(x, cos, sin, attn_mask))
        if readout is not None:
            return None, e, (kept if states else None)
        return self._coda(x, cos, sin, attn_mask), e, (kept if states else None)

    def _coda(self, x, cos, sin, attn_mask=None):
        for block in self.coda:
            x = block(x, cos, sin, attn_mask)
        return self.final_norm(x)

    def readout_states(self, tokens: torch.Tensor, n_loops: int, readout, attn_mask: torch.Tensor = None) -> None:
        """Run n_loops iterations and call readout(i, hidden states) after each (see _run): the
        answer at every iteration count 1 ... n_loops in one pass. attn_mask: as forward's."""
        self._run(tokens, attn_mask, n_loops=n_loops, readout=readout)

    def inputs(self, tokens: torch.Tensor):
        """(the embedded tokens, cos, sin): with positions "rope" the token embedding and the rotary
        tables; with "learned" the token embedding plus a learned position embedding, and cos = 1,
        sin = 0, under which the rotary rotation is the identity."""
        S = tokens.shape[1]
        cos, sin = self.rotary(S)
        e = self.embed(tokens)
        if self.config.positions == "learned":
            e = e + self.pos_embed.weight[:S].to(e.dtype)
            cos, sin = torch.ones_like(cos), torch.zeros_like(sin)
        return e, cos, sin

    def inject_input(self, s: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """The core's input at iterations 2, 3, ...: s + e ("add"), W [s ; e] ("linear"), s (none)."""
        if not self.config.input_injection:
            return s
        if self.config.linear_injection:
            return self.inject(torch.cat([s, e], dim=-1))
        return s + e

    def loop_states(self, tokens: torch.Tensor):
        """(e, [s_1 ... s_n]): the prelude's output and the state after each core iteration."""
        _, e, kept = self._run(tokens, states=True)
        return e, kept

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
