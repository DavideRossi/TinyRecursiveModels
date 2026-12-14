"""The chain-of-thought side of the cost comparison (README.md, "Cost: a looped walk against chain of
thought"): the looped LM at n_loops = 1, a plain stack of prelude + core + coda (the looped model's
parameters except the injection map W, which only the loop uses), trained on path_sep answers (a_1 > a_2 > ... > t, then ";"), and its greedy
decoding.

Decoding (decode): the prompt up to the first query's "?" is run once (the prefill), which predicts
a_1. Each later step feeds the node just written together with ">", two tokens in one forward
pass: the prediction at the node is ">" (the path goes on) or anything else (the end; the node is
the answer), and the prediction at ">" is the next node. That is the computation of generating ">"
and then the next node, in one pass, since ">" is the only token that continues a path. A depth-d
answer that ends where it should takes 1 + d forward passes and writes 2d tokens (2d - 1 answer
tokens and the end token). The oracle stop (stop_at, the cost comparison's perfect halting) ends a
query at the first node it writes that the prompt lists as a target, without the pass that would
predict the end: d passes. With cache=True (the default) every pass after the prefill runs on the
two new tokens only, attending to the cached keys and values of every layer; cache=False recomputes
the whole sequence (the reference the tests compare it with).

dfs_dead traces (README "Branching 2": every branch of the queried source in edge order, a dead end
as "b_1 > ... > b_l > ⊥ <bt>", the target's branch as "a_1 > ... > t", then the end token):
decode_trace writes one token per pass, greedily, until an end token (";" or <eos>): a trace of N
tokens (the end included) takes N passes, the prefill included. The answer is the last node written
before the end. The prompt (and the training pass) can carry the run's mask (data.attention_mask);
the trace's own tokens attend causally, as the mask's rows after the first query do.
"""
import torch
import torch.nn.functional as F

from ..dataset_generation.vocab import ARROW, EOS, SEP, TARGETS, VOCAB
from ..model.layers import apply_rotary_pos_emb


def plain_blocks(model) -> list:
    """The blocks of one pass at n_loops = 1: prelude, core once (no injection), coda."""
    if model.config.positions != "rope":
        raise ValueError("decode supports rotary positions only")
    return list(model.prelude) + list(model.core) + list(model.coda)


def cot_loss(model, batch: dict, isolate=False):
    """(mean cross-entropy over every answer token and end token of every query, first query's
    answer entirely right under teacher forcing [B]): one pass at n_loops = 1, with the mask isolate
    (data.attention_mask)."""
    from .data import attention_mask
    tok, lm_pos, lm_tgt = batch["tokens"], batch["lm_pos"], batch["lm_tgt"]
    hidden = model(tok, attn_mask=attention_mask(tok, isolate), n_loops=1)
    rows = torch.arange(len(tok), device=tok.device)[:, None]
    logits = model.head(hidden[rows, lm_pos]).float()  # [B, N, V]
    loss = F.cross_entropy(logits.flatten(0, 1), lm_tgt.flatten(), ignore_index=-100)
    first = (lm_tgt != -100) & (lm_pos < batch["pos"][:, 1:2]) if batch["pos"].shape[1] > 1 else lm_tgt != -100
    ok = ((logits.argmax(-1) == lm_tgt) | ~first).all(-1)
    return loss, ok


def _block_step(block, x, cos, sin, kv: list, i: int, attn_mask=None):
    """One block on the new positions x [B, S, W] (rotary tables of their absolute positions),
    attending to the cached keys and values of block i and to the new positions causally (the
    prefill: with attn_mask [B, 1, S, S] if given); appends the new keys and values to the cache."""
    a = block.attn
    B, S, _ = x.shape
    q, k, v = a.qkv_proj(block.attn_norm(x)).view(B, S, 3, a.num_heads, a.head_dim).unbind(2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H, S, D]
    if kv[i] is not None:
        k, v = torch.cat([kv[i][0], k], dim=2), torch.cat([kv[i][1], v], dim=2)
    kv[i] = (k, v)
    T = k.shape[2]
    if T == S and attn_mask is not None:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    elif T == S:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:  # new position j (absolute T - S + j) sees every key up to itself
        mask = torch.ones(S, T, dtype=torch.bool, device=x.device).tril(T - S)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + a.o_proj(out.transpose(1, 2).reshape(B, S, a.num_heads * a.head_dim))
    return x + block.mlp(block.mlp_norm(x))


def cached_pass(model, blocks: list, tokens: torch.Tensor, kv: list, start: int, attn_mask=None) -> torch.Tensor:
    """Hidden states (after the final norm) of tokens [B, S] at absolute positions start ... start + S - 1,
    with the cache kv (one entry per block, None before the prefill) extended in place; attn_mask:
    the prefill's mask (start 0 only)."""
    S = tokens.shape[1]
    cos, sin = model.rotary(start + S)
    cos, sin = cos[start:], sin[start:]
    x = model.embed(tokens)
    for i, block in enumerate(blocks):
        x = _block_step(block, x, cos, sin, kv, i, attn_mask)
    return model.final_norm(x)


def listed_targets(prompts: torch.Tensor, k: int) -> torch.Tensor:
    """The k targets the prompt lists after its TARGETS token [B, k]."""
    at = (prompts == TARGETS).int().argmax(1)
    if not bool((prompts[torch.arange(len(prompts), device=prompts.device), at] == TARGETS).all()):
        raise ValueError("a prompt without a target list")
    return prompts.gather(1, at[:, None] + 1 + torch.arange(k, device=prompts.device)[None])


@torch.no_grad()
def decode(model, prompts: torch.Tensor, max_nodes: int, cache: bool = True, stop_at: torch.Tensor = None) -> dict:
    """Greedy decoding of path_sep answers (module docstring) for prompts [B, P] that end with the
    query's "?". Returns nodes [B, max_nodes] (the nodes written, -1 after the end), length [B] (the
    nodes written before the end; 0 if it never ended), answer [B] (the last node written, -1 if it
    never ended), passes (the forward passes run, the prefill included), row_passes [B] (the passes
    each query needed: up to the one that ended it, or all of them) and row_tokens [B] (the tokens
    each query wrote: nodes, ">" and the end token).

    stop_at [B, K] (the oracle stop): a query also ends, with no further pass, at the first node it
    writes that is in its row of stop_at (the listed targets: listed_targets). A depth-d path then
    takes d passes and writes 2d - 1 tokens (no end token). The model's own end still applies."""
    B, P = prompts.shape
    blocks = plain_blocks(model)
    kv = [None] * len(blocks)
    seq = prompts
    h = cached_pass(model, blocks, prompts, kv, 0) if cache else model(prompts, n_loops=1)
    node = model.head(h[:, -1]).argmax(-1)  # a_1
    dev = prompts.device
    nodes = torch.full((B, max_nodes), -1, dtype=torch.long, device=dev)
    length = torch.zeros(B, dtype=torch.long, device=dev)
    ended = torch.zeros(B, dtype=torch.bool, device=dev)
    row_passes = torch.zeros(B, dtype=torch.long, device=dev)
    row_tokens = torch.zeros(B, dtype=torch.long, device=dev)
    passes = 1
    for t in range(max_nodes):
        nodes[~ended, t] = node[~ended]
        if stop_at is not None:  # the external stop: no pass for the end
            hit = ~ended & (stop_at == node[:, None]).any(-1)
            length[hit], row_passes[hit], row_tokens[hit] = t + 1, passes, 2 * t + 1
            ended |= hit
            if bool(ended.all()):
                break
        feed = torch.stack([node, torch.full_like(node, ARROW)], dim=1)  # the node, then ">"
        if cache:
            h = cached_pass(model, blocks, feed, kv, P + 2 * t)
        else:
            seq = torch.cat([seq, feed], dim=1)
            h = model(seq, n_loops=1)[:, -2:]
        passes += 1
        pred = model.head(h).argmax(-1)  # [B, 2]: after the node, after ">"
        stop = ~ended & (pred[:, 0] != ARROW)
        length[stop], row_passes[stop], row_tokens[stop] = t + 1, passes, 2 * (t + 1)
        ended |= stop
        if bool(ended.all()):
            break
        node = pred[:, 1]
    row_passes[~ended] = passes
    row_tokens[~ended] = 2 * max_nodes - 1
    answer = torch.where(ended, nodes.gather(1, (length - 1).clamp(min=0)[:, None])[:, 0], torch.full_like(length, -1))
    return {"nodes": nodes, "length": length, "answer": answer, "passes": passes,
            "row_passes": row_passes, "row_tokens": row_tokens}


@torch.no_grad()
def cot_accuracy(model, batch: dict, device, amp: bool, max_nodes: int, bs: int = 256, oracle_targets: int = 0) -> dict:
    """Greedy decoding of the first query of every sample of a held-out set (one depth): acc (the
    answer is the target and the decoding ended there), exact (the whole path, ended at depth d),
    ended (the fraction that ended within max_nodes nodes), and over those that ended mean_nodes
    (nodes written), mean_passes (forward passes, the prefill included) and mean_tokens (tokens
    written). oracle_targets k > 0: the oracle stop at the prompt's k listed targets (decode)."""
    was = model.training
    model.eval()
    P = int(batch["pos"][0, 0]) + 1
    if not bool((batch["pos"][:, 0] + 1 == P).all()):
        raise ValueError("first-query prompts of different lengths")
    acc = exact = ended = nodes_sum = passes_sum = tokens_sum = 0
    N = len(batch["tokens"])
    for i in range(0, N, bs):
        prompts = batch["tokens"][i:i + bs, :P].to(device)
        tgt = batch["target"][i:i + bs, 0].to(device)
        depth = batch["depth"][i:i + bs].to(device)
        path = batch["walk"][i:i + bs, 0, 1:].to(device)  # a_1 ... (the target repeated past depth d)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            stop_at = listed_targets(prompts, oracle_targets) if oracle_targets else None
            r = decode(model, prompts, max_nodes, stop_at=stop_at)
        done = r["length"] > 0
        acc += int((done & (r["answer"] == tgt)).sum())
        ended += int(done.sum())
        nodes_sum += int(r["length"][done].sum())
        passes_sum += int(r["row_passes"][done].sum())
        tokens_sum += int(r["row_tokens"][done].sum())
        k = min(max_nodes, path.shape[1])
        same = (r["nodes"][:, :k] == path[:, :k]) | (torch.arange(k, device=device)[None] >= depth[:, None])
        exact += int((done & (r["length"] == depth) & same.all(-1)).sum())
    model.train(was)
    return {"acc": acc / N, "exact": exact / N, "ended": ended / N,
            "mean_nodes": nodes_sum / ended if ended else None, "mean_passes": passes_sum / ended if ended else None,
            "mean_tokens": tokens_sum / ended if ended else None, "samples": N}


def trace_budget(depth: int) -> int:
    """The most tokens a dfs_dead trace decode may write at a depth: the worst trace (a dead end of
    depth - 1 first: 2 (depth - 1) + 2, then 2 depth - 1, then the end token) and 4 more."""
    return 4 * depth + 5


@torch.no_grad()
def decode_trace(model, prompts: torch.Tensor, max_tokens: int, isolate=False, cache: bool = True) -> dict:
    """Greedy decoding of dfs_dead traces (module docstring) for prompts [B, P] that end with the
    query's "?", one token per pass, with the run's mask on the prompt (isolate). Returns tokens
    [B, max_tokens] (written, -1 after the end), length [B] (tokens written, the end included; 0 if
    it never ended), answer [B] (the last node written before the end, -1 if none or never ended)
    and passes (run; a query of N tokens took N)."""
    from .data import attention_mask
    B, P = prompts.shape
    blocks = plain_blocks(model)
    kv = [None] * len(blocks)
    mask = attention_mask(prompts, isolate)
    if cache:
        h = cached_pass(model, blocks, prompts, kv, 0, mask)[:, -1]
    else:
        h = model(prompts, attn_mask=mask, n_loops=1)[:, -1]
    dev = prompts.device
    out = torch.full((B, max_tokens), -1, dtype=torch.long, device=dev)
    length = torch.zeros(B, dtype=torch.long, device=dev)
    answer = torch.full((B,), -1, dtype=torch.long, device=dev)
    ended = torch.zeros(B, dtype=torch.bool, device=dev)
    is_node = torch.tensor([VOCAB.is_node(i) for i in range(model.config.vocab_size)], device=dev)
    seq, passes = prompts, 1
    for t in range(max_tokens):
        tok = model.head(h).argmax(-1)
        out[~ended, t] = tok[~ended]
        node = ~ended & is_node[tok]
        answer[node] = tok[node]
        stop = ~ended & ((tok == SEP) | (tok == EOS))
        length[stop] = t + 1
        ended |= stop
        if bool(ended.all()) or t + 1 == max_tokens:
            break
        if cache:
            h = cached_pass(model, blocks, tok[:, None], kv, P + t)[:, -1]
        else:
            seq = torch.cat([seq, tok[:, None]], dim=1)
            full = attention_mask(seq, isolate)
            h = model(seq, attn_mask=full, n_loops=1)[:, -1]
        passes += 1
    answer[~ended] = -1
    return {"tokens": out, "length": length, "answer": answer, "passes": passes}


@torch.no_grad()
def trace_accuracy(model, batch: dict, device, amp: bool, max_tokens: int, bs: int = 256, isolate=False) -> dict:
    """Greedy dfs_dead decoding of the first query of every sample of a held-out set (one depth):
    acc (ended, and the answer is the target), exact (the whole trace and its end, as the data's),
    ended, and over those that ended mean_tokens (written, the end included) and mean_passes (the
    same: one per token); ref_tokens: the data's trace length (the end included), over every sample.
    With ell in the batch, also acc and mean_tokens by the dead end's length (by_ell)."""
    was = model.training
    model.eval()
    P = int(batch["pos"][0, 0]) + 1
    if not bool((batch["pos"][:, 0] + 1 == P).all()):
        raise ValueError("first-query prompts of different lengths")
    N = len(batch["tokens"])
    acc = exact = ended = tokens_sum = ref_sum = 0
    by = {}
    for i in range(0, N, bs):
        prompts = batch["tokens"][i:i + bs, :P].to(device)
        tgt = batch["target"][i:i + bs, 0].to(device)
        lm_pos, lm_tgt = batch["lm_pos"][i:i + bs].to(device), batch["lm_tgt"][i:i + bs].to(device)
        first = (lm_tgt != -100) & (lm_pos < batch["pos"][i:i + bs, 1:2].to(device) if batch["pos"].shape[1] > 1
                                    else lm_tgt != -100)
        ref_len = first.sum(-1)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            r = decode_trace(model, prompts, max_tokens, isolate=isolate)
        done = r["length"] > 0
        ok = done & (r["answer"] == tgt)
        acc += int(ok.sum())
        ended += int(done.sum())
        tokens_sum += int(r["length"][done].sum())
        ref_sum += int(ref_len.sum())
        for j in range(len(prompts)):
            L = int(ref_len[j])
            if bool(done[j]) and int(r["length"][j]) == L and L <= max_tokens:
                exact += int(bool((r["tokens"][j, :L] == lm_tgt[j][first[j]]).all()))
        if "ell" in batch:
            ell = batch["ell"][i:i + bs, 0]
            for e in ell.unique().tolist():
                m = (ell == e).to(device)
                x = by.setdefault(str(e), {"n": 0, "acc": 0, "ended": 0, "tokens": 0})
                x["n"] += int(m.sum())
                x["acc"] += int((ok & m).sum())
                x["ended"] += int((done & m).sum())
                x["tokens"] += int(r["length"][done & m].sum())
    model.train(was)
    out = {"acc": acc / N, "exact": exact / N, "ended": ended / N,
           "mean_tokens": tokens_sum / ended if ended else None, "mean_passes": tokens_sum / ended if ended else None,
           "ref_tokens": ref_sum / N, "samples": N}
    if by:
        out["by_ell"] = {e: {"samples": x["n"], "acc": x["acc"] / x["n"],
                             "mean_tokens": x["tokens"] / x["ended"] if x["ended"] else None}
                         for e, x in sorted(by.items(), key=lambda kv: int(kv[0]))}
    return out
