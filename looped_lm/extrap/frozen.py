"""Frozen context and the handoff at the query positions (README.md, "Frozen context and a handoff
format").

Iteration 1 runs over every position, as LoopedLM does: the prelude, the core, and the coda with the
final norm (the readout). Every core and coda layer's keys and values are kept. From iteration 2 on,
only the query positions (pos: each query's "?", the same in every sample) iterate: in every core
and coda layer each attends to the kept keys and values of the other positions (the rows of the
iteration-1 mask at the query positions, without the query columns) and to itself at the current
iteration, never to another query position or to its own earlier iterations. The context is
computed once; gradients reach it from every iteration (nothing is detached).

Between iterations, after the readout h_k (coda and final norm) of iteration k, the query's next
core input is the injection W [v ; e] (e: the prelude's output at the query), with v the handoff:
- latent: the state s_k (the core's output);
- soft: softmax(head(h_k) over the node tokens) @ the node embeddings, trained end to end; with a
  teacher (the batch's frontier [B, Q, P, F], branching 2: README "Branching 2"), the even mix of
  the embeddings of the true frontier F_{k-1} instead (⊥ is never in it: not a node token), or with
  teacher weights [B, Q, P, F] (frontier_weights: graded training) their weighted mix;
- hard: the embedding of one node: the true current node walk[k - 1] when a teacher (the batch's
  walk) is given (training with teacher forcing), else the argmax of head(h_k) over the node tokens,
  in training too without teacher forcing. The argmax is discrete, so no gradient reaches earlier
  iterations through it; the embedding row handed over still trains, as the teacher's does. With
  dead_end (runs with the edge "⊥ > ⊥", absorbing_dead_end) the argmax is over the node tokens and
  ⊥ (walk_ids), so a walk can reach ⊥ and stay there.
v is rescaled to the RMS of the query's own s_1, with no gradient through that scale, so that the
core sees the same scale at every iteration (for every handoff, latent included).

Diagnostics only (branch_diag.py): snap = tau with the soft handoff and no teacher hands over the even
mix of the nodes whose probability is >= tau (the argmax node if none), rescaled the same way; probe
= {"k": k} receives under "attn" the attention probabilities of iteration k >= 2 at the query
positions, one [B, H, Q, S + Q] tensor per core layer, then per coda layer (columns: the context,
then the query positions; a query sees only itself among them).
"""
import math

import torch
import torch.nn.functional as F

from ..dataset_generation.vocab import DEAD_END, VOCAB
from ..model.layers import apply_rotary_pos_emb

HANDOFFS = ("latent", "soft", "hard")
_NODE_IDS = {}
_WALK_IDS = {}


def node_ids(vocab_size: int, device) -> torch.Tensor:
    """The token ids of the node names (cached per vocabulary size and device)."""
    key = (vocab_size, str(device))
    if key not in _NODE_IDS:
        _NODE_IDS[key] = torch.tensor([i for i in range(vocab_size) if VOCAB.is_node(i)], device=device)
    return _NODE_IDS[key]


def walk_ids(vocab_size: int, device, dead_end: bool = False) -> torch.Tensor:
    """The tokens the hard handoff decodes to: the node names (node_ids), and ⊥ after them with
    dead_end (the vocabulary must hold it)."""
    if not dead_end:
        return node_ids(vocab_size, device)
    if DEAD_END >= vocab_size:
        raise ValueError(f"dead_end: the vocabulary of {vocab_size} tokens has no ⊥ ({DEAD_END})")
    key = (vocab_size, str(device))
    if key not in _WALK_IDS:
        _WALK_IDS[key] = torch.cat([node_ids(vocab_size, device), torch.tensor([DEAD_END], device=device)])
    return _WALK_IDS[key]


def query_positions(pos: torch.Tensor) -> torch.Tensor:
    """The query positions [Q], which must be the same in every sample of the batch."""
    if not bool((pos == pos[:1]).all()):
        raise ValueError("frozen context needs the query positions to be the same in every sample")
    return pos[0]


def _qkv(block, x, cos, sin):
    a = block.attn
    B, S, _ = x.shape
    q, k, v = a.qkv_proj(block.attn_norm(x)).view(B, S, 3, a.num_heads, a.head_dim).unbind(2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return tuple(t.transpose(1, 2) for t in (q, k, v))  # [B, H, S, D]


def _finish(block, x, out):
    a = block.attn
    B, S, _ = x.shape
    x = x + a.o_proj(out.transpose(1, 2).reshape(B, S, a.num_heads * a.head_dim))
    return x + block.mlp(block.mlp_norm(x))


def full_block(block, x, cos, sin, attn_mask=None):
    """Block.forward over the whole sequence, also returning its keys and values ([B, H, S, D])."""
    q, k, v = _qkv(block, x, cos, sin)
    if attn_mask is None:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return _finish(block, x, out), (k, v)


def query_block(block, xq, cos_q, sin_q, kv, ctx_mask, probs_out: list = None):
    """The block on the query states xq [B, Q, W] (rotary tables of their positions [Q, D]): each
    attends to the kept keys and values kv where ctx_mask [B, 1, Q, S] allows, and to itself.
    probs_out: a list that receives the attention probabilities [B, H, Q, S + Q] (float32)."""
    q, k, v = _qkv(block, xq, cos_q, sin_q)
    keys, values = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)
    B, Q = xq.shape[:2]
    own = torch.eye(Q, dtype=torch.bool, device=xq.device).expand(B, 1, Q, Q)
    mask = torch.cat([ctx_mask, own], dim=-1)
    out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
    if probs_out is not None:  # SDPA's default scale, 1 / sqrt(head_dim)
        scores = (q.float() @ keys.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        probs_out.append(scores.masked_fill(~mask, float("-inf")).softmax(-1))
    return _finish(block, xq, out)


def context_mask(B: int, S: int, qpos: torch.Tensor, attn_mask=None) -> torch.Tensor:
    """[B, 1, Q, S]: the iteration-1 mask's rows at the query positions (causal without a mask),
    without the query columns."""
    if attn_mask is None:
        rows = torch.arange(S, device=qpos.device)[None, :] <= qpos[:, None]  # [Q, S]
        rows = rows[None, None].expand(B, 1, -1, -1).clone()
    else:
        rows = attn_mask.expand(B, 1, S, S)[:, :, qpos, :].clone()
    rows[..., qpos] = False
    return rows


def rms(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Root mean square over the last dimension, [..., 1], in float32 (eps small: a flat soft mix
    of node embeddings has an RMS of about 1e-3)."""
    return x.float().square().mean(-1, keepdim=True).add(eps).sqrt()


def snap_support(model, h, tau: float) -> torch.Tensor:
    """[B, Q, nodes] boolean: the node tokens (node_ids order) whose probability under
    softmax(head(h) over the node tokens) is >= tau; the argmax node alone where none is."""
    ids = node_ids(model.config.vocab_size, h.device)
    p = torch.softmax(model.head(h)[..., ids].float(), dim=-1)
    top = F.one_hot(p.argmax(-1), len(ids)).bool()
    sel = p >= tau
    return torch.where(sel.any(-1, keepdim=True), sel, top)


def frontier_weights(front: torch.Tensor, alpha: torch.Tensor = None, start: int = 1) -> torch.Tensor:
    """[B, Q, P, F]: weights over each frontier's slots (front [B, Q, P, F], -1: none), summing to 1
    over the valid ones. alpha None: even. alpha [B, Q] (graded training, README "Graded handoff
    training"): from frontier index start on, alpha on slot 0 (the path) and 1 - alpha on each
    other slot (the dead end; one with branching 2), renormalized over the valid slots, so a
    frontier with the path node alone (the dead end has ended) puts 1 on it; even before start."""
    valid = (front >= 0).float()
    w = valid
    if alpha is not None:
        F_ = front.shape[-1]
        a = alpha.float()[..., None]
        slot = torch.cat([a, (1 - a).expand(*a.shape[:-1], F_ - 1)], -1)  # [B, Q, F]
        graded = (torch.arange(front.shape[2], device=front.device) >= start)[:, None]  # [P, 1]
        w = torch.where(graded, slot[:, :, None, :], torch.ones_like(slot)[:, :, None, :]) * valid
    return w / w.sum(-1, keepdim=True).clamp(min=1e-30)


def handoff_vector(model, handoff: str, s, h, scale, teacher=None, k: int = 1, snap: float = None,
                   weights=None, dead_end: bool = False):
    """v for the iteration after k (module docstring), rescaled to `scale` (the RMS of s_1, [B, Q, 1],
    no gradient). s: the state s_k [B, Q, W]; h: the readout h_k; teacher: the batch's walk [B, Q, P]
    (hard handoff in training; an entry -1 hands over the iteration's own argmax instead), its frontier [B, Q, P, F] (soft handoff in training, the frontier
    teacher: the mean of the embeddings of F_{k-1}'s nodes, -1 slots left out; with weights [B, Q, P,
    F], from frontier_weights, their weighted sum) or None. snap (soft handoff without a teacher; a
    diagnostic): the even mix of snap_support(h, snap). dead_end (hard handoff): the argmax over
    walk_ids, ⊥ included."""
    if handoff == "latent":
        v = s
    elif handoff in ("soft", "hard"):
        ids = node_ids(model.config.vocab_size, s.device)
        if handoff == "hard" and teacher is not None:
            t = teacher[:, :, min(k - 1, teacher.shape[-1] - 1)]
            if bool((t < 0).any()):                              # a partial teacher: -1 hands over the own argmax
                wids = walk_ids(model.config.vocab_size, s.device, dead_end)
                t = torch.where(t >= 0, t, wids[model.head(h)[..., wids].float().argmax(-1)])
            v = model.embed(t)
        elif handoff == "soft" and teacher is not None:
            f = teacher[:, :, min(k - 1, teacher.shape[2] - 1)]  # [B, Q, F]
            if weights is None:
                valid = (f >= 0).to(s.dtype)
                e = model.embed(f.clamp(min=0)).to(s.dtype) * valid[..., None]
                v = e.sum(-2) / valid.sum(-1, keepdim=True).clamp(min=1)
            else:
                w = weights[:, :, min(k - 1, weights.shape[2] - 1)].to(s.dtype)  # [B, Q, F]
                v = (model.embed(f.clamp(min=0)).to(s.dtype) * w[..., None]).sum(-2)
        elif handoff == "soft" and snap is not None:
            sel = snap_support(model, h, snap).to(s.dtype)
            v = (sel @ model.embed.weight[ids].to(s.dtype)) / sel.sum(-1, keepdim=True)
        elif handoff == "soft":
            logits = model.head(h)[..., ids].float()
            v = torch.softmax(logits, dim=-1).to(s.dtype) @ model.embed.weight[ids].to(s.dtype)
        else:
            wids = walk_ids(model.config.vocab_size, s.device, dead_end)
            v = model.embed(wids[model.head(h)[..., wids].float().argmax(-1)])
    else:
        raise ValueError(f"handoff must be one of {HANDOFFS}, got {handoff!r}")
    return (v.float() * (scale.detach() / rms(v))).to(s.dtype)


def frozen_readout(model, tokens: torch.Tensor, pos: torch.Tensor, n: int, readout=None, attn_mask=None,
                   handoff: str = "latent", teacher=None, keep: dict = None, inject_perm=None,
                   snap: float = None, probe: dict = None, teacher_weights=None, dead_end: bool = False) -> torch.Tensor:
    """n iterations with frozen context (module docstring); readout(k, h_k) after every iteration
    k = 1 ... n, h_k [B, Q, W] the final-norm hidden states at the query positions (pos [B, Q]).
    Returns h_n. keep: a dict that receives the kept keys and values ("core", "coda": per layer),
    the query states ("states": s_1 ... s_n) and the core's iteration-1 outputs at every position
    ("context" [B, S, W]). inject_perm [B] (a diagnostic, handoff_diag.py):
    from iteration 2 on, sample i's queries are injected with sample inject_perm[i]'s e; the context
    and the handoff stay sample i's own. snap, probe: diagnostics (module docstring). teacher_weights
    (soft handoff with a frontier teacher): the frontier's weights (frontier_weights), else even.
    dead_end (hard handoff): the argmax handed over may be ⊥ (walk_ids)."""
    c = model.config
    if c.positions != "rope":
        raise ValueError("frozen context supports rotary positions only")
    if handoff not in HANDOFFS:
        raise ValueError(f"handoff must be one of {HANDOFFS}, got {handoff!r}")
    if snap is not None and (handoff != "soft" or teacher is not None):
        raise ValueError("snap needs the soft handoff without a teacher")
    if teacher_weights is not None and (handoff != "soft" or teacher is None):
        raise ValueError("teacher_weights need the soft handoff with a frontier teacher")
    if dead_end and handoff != "hard":
        raise ValueError("dead_end needs the hard handoff")
    if n < 1 or (n > 1 and not model.core):
        raise ValueError(f"n = {n}: must be >= 1, and > 1 needs core layers")
    B, S = tokens.shape
    qpos = query_positions(pos)
    e, cos, sin = model.inputs(tokens)
    for block in model.prelude:
        e = block(e, cos, sin, attn_mask)
    x, kv_core, kv_coda = e, [], []
    for block in model.core:
        x, kv = full_block(block, x, cos, sin, attn_mask)
        kv_core.append(kv)
    context = x
    y = x
    for block in model.coda:
        y, kv = full_block(block, y, cos, sin, attn_mask)
        kv_coda.append(kv)
    s, h = x[:, qpos], model.final_norm(y)[:, qpos]
    states = [s]
    if readout is not None:
        readout(1, h)
    if n > 1:
        ctx = context_mask(B, S, qpos, attn_mask)
        cos_q, sin_q, e_q = cos[qpos], sin[qpos], e[:, qpos]
        if inject_perm is not None:
            e_q = e_q[inject_perm]
        scale = rms(s).detach()
        for k in range(2, n + 1):
            v = handoff_vector(model, handoff, s, h, scale, teacher, k - 1, snap, teacher_weights, dead_end)
            x = model.inject_input(v, e_q)
            probs = None
            if probe is not None and probe.get("k") == k:
                probs = probe.setdefault("attn", [])
            for block, kv in zip(model.core, kv_core):
                x = query_block(block, x, cos_q, sin_q, kv, ctx, probs)
            s = y = x
            for block, kv in zip(model.coda, kv_coda):
                y = query_block(block, y, cos_q, sin_q, kv, ctx, probs)
            h = model.final_norm(y)
            states.append(s)
            if readout is not None:
                readout(k, h)
    if keep is not None:
        keep.update(core=kv_core, coda=kv_coda, states=states, context=context)
    return h
