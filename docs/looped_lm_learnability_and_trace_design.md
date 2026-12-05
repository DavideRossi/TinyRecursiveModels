# Looped LM testbed: learnability and the design of reasoning traces

Findings from building a controlled testbed for comparing fixed-depth and looped causal
transformers on multi-hop graph search. Most of the work so far went into making the task
learnable at all. The lessons are recorded here because they shape every later experiment.
Run-level numbers are in `looped_lm/README.md` §6.

## Setting

**Task.** A random directed graph written as text, followed by queries:

```
k > t ; x > a ; a > k ; x > c ; c > m ; ... T: t r w ; Q: x ? t ;
```

Each queried source reaches exactly one target. Knobs: depth d (hops from the source to the
target), branching b (paths leaving the source, one of which ends at a target), number of
targets T, and total edge count. Each of the following constraints was added after an audit or a
failure:

- **Random edge order and per-sample names** (pool of 2,048), so nothing can be memorized or
  read from position.
- **Length independent of difficulty.** The edge count is drawn per batch, independently of the
  queries' d and b, so sequence length carries no cue that a model, or a later halting head,
  could exploit.
- **A fixed number of targets, with T ≥ b.** Every node has at most one incoming edge, so tracing
  every target back to its root ("backward search") costs T chains of length d, whatever b is.
  With few targets it is cheaper than forward search and b loses its meaning; in the original
  grid the hardest cell had only 2 targets.
- **Distractors drawn like queried components,** and trimmed (distractors only) when the edge
  budget is short, so a question's difficulty never depends on the edge count.
- **Terminal edges** (see §2): every branch end carries `x > ⊥` (dead end) or `t > ★` (target).

**Models.** Decoder-only, pre-norm, rotary position embeddings, SwiGLU, tied embeddings, width
256. Fixed depth: L8, L12, L20. Looped: a 2-layer prelude, a 4-layer core shared over n
iterations (n = 2 or 4; the prelude output is injected at every iteration; no step embedding),
and a 2-layer coda. L8 has the looped models' parameter count; L12 and L20 their effective
depth.

## 1. Learnability

| obstacle | symptom | resolution |
|---|---|---|
| Embedding init std 0.02 with a tied head | stuck at the uniform loss for over 10,000 steps | init std 1/√width. With a tied head the largest logit is about √width × the embedding row norm (≈ 5 at 0.02), too little to concentrate probability on one of 2,048 rare names |
| No marker at the predicting position | "pair syntax" (`x t ;`, answer right after `Q: x`) never left the uniform loss | keep a fixed marker (`?`) where the answer is predicted |
| Sparse supervision (1–16 answers per sample) | lookup learned from scratch in 0 of 6 runs; even MQAR learned in only about half of the seeds, after long, seed-dependent plateaus | dense pretraining of the primitive (below) |
| Elimination | with teacher forcing, earlier answers are visible, so overall accuracy rises without any lookup (ceiling 0.095 on 16-query lookup) | report first-query accuracy |
| Multi-hop from final answers | depth 2 never learned, even with a depth curriculum (stage d1–2 failed in 4 of 4 runs, depth 2 at chance) | explicit reasoning traces (§2) |

**The two-phase recipe.**

1. **Induction pretraining (phase 1).** Sequences of random segments, some repeated later, with
   the loss on every repeated token (about half of all tokens). Special tokens are placed between
   names, so that over 20% of supervised tokens follow a special token, the pattern the graph
   lookup needs. Reliable: 6 of 6 runs above 0.95 within 5,000 steps, at L2 and L8, with a small
   spread between seeds. The tokens after a special token are learned before the rest.
2. **Lookup (phase 2).** Transfer is nearly immediate: first-query accuracy above 0.9 within
   100–150 steps, still during warm-up. 5 of 6 checkpoints transferred. The failure belonged to
   one phase 1 checkpoint (0 of 4 data seeds); the hypothesis that it matched the special token
   together with the name was refuted by a special-swap test.
3. **Gates instead of debugging.** Phase 1 ends when accuracy stays above 0.95, followed by 2,000
   more steps (cap 15,000). Phase 2 must exceed 0.5 first-query accuracy by step 500, otherwise
   the phase 1 checkpoint is discarded and the next seed used.
4. **Then** stage 1 (depth 1, branching 1–4, direct format) and the trace curriculum.

Both phases were later extended to the task's full lengths (about 1,600 tokens), which closed the
length gap at depth 1.

## 2. The trace-design principle

> Every token of a trace should be producible by the one primitive the model reliably has: match
> the token(s) just written against an earlier occurrence in the input, and copy what follows.
> Write each step in the input's own syntax, and make every decision depend on the **presence**
> of a pattern, never on its absence.

Each trace format failed exactly where it broke this rule:

| format | answer (one query) | what failed | why |
|---|---|---|---|
| direct | `t` | depth ≥ 2 | intermediate nodes are never written; nothing rewards the first hop |
| path | `a k t` | not run | with b > 1 the first token needs the whole search (the path-star problem, Bachmann & Nagarajan 2024) |
| frontier | `[a c] [k m] [t v] t` | level 2 at b > 1 | writing node j of a level requires finding node j of the previous bracket, a position offset that depends on b |
| dfs | `a k t`, with `<bt>` at dead ends | successors (about 0.06 at depth 2) | the model stands on the node it just wrote; matching it finds `a > k` and copies `>`, not k |
| dfs_sep | `c1 > x1 <bt> c2 > x2 > t` | backtracks, for deeper and looped models (5 of 14 runs completed) | ending a branch requires establishing that a node has no outgoing edge |
| dfs_term | `c1 > x1 > ⊥ <bt> c2 > t > ★` | none | every decision is a lookup: after `x >` comes a node, `⊥` or `★`; `<bt>` and the end token follow mechanically |

Supporting observations:

- **The lookup was there before the format exposed it.** With dfs_sep, successors were already
  copied correctly at the end of the depth-1 stage, before any multi-hop training: 0.92–0.95 at
  depth 2 in two of three runs (0.32 in the third), 0.81–0.93 at depth 8. In plain dfs, from the
  same checkpoints, they were at 0.000.
- **Terminal edges equalized the architectures.** With dfs_term, all lookup decisions reach 1.00
  in every architecture, and 13 of 14 runs completed the curriculum; the two exceptions succeeded
  with a new seed or on a rerun.
- **Consolidated models are solid in distribution.** After 10,000 steps on the full mixture, all
  15 models (3 seeds × 5 types) are at 0.98–1.00 first-query exact match at every depth (1–8) and
  branching (1–4) of the training distribution.

The absence explanation is a hypothesis supported by the effect of the fix, not a direct
measurement of the mechanism.

## 3. Curriculum and evaluation hygiene

- **Check every level a stage trains.** A check at the stage's deepest level only was passed by
  a counting shortcut: "follow every branch for exactly d_max nodes", right at d_max and wrong at
  every shallower depth. Models find counting before edge checking; the loss would eventually
  correct it, but a max-depth check ends the stage first.
- **Audit shortcuts with explicit heuristics,** including inverse ones (a heuristic far below
  chance is exploitable by exclusion), per evaluation cell.
- **Keep length and difficulty independent** wherever a model could learn from the correlation.
- **Report distributions over seeds.** The same checkpoint and seed can follow different
  trajectories (GPU nondeterminism), and outside the training distribution the spread between
  seeds exceeds the differences between architectures.

## 4. Generalization of the consolidated models

- **Lookup steps generalize to depth 32** (training: up to 8). Successors, separators, terminals
  and backtracks stay at 0.99–1.00; separator accuracy is flat over the position in the branch,
  so the models check edges rather than count.
- **Branch starts have a learned distance limit.** Starting a new branch requires looking back to
  the query. It works up to the furthest offset seen in training and fails beyond it: dfs_sep is
  usable up to offset 48 and fails from 64; dfs_term is usable up to 54 and fails from 68. The
  limit moved with the training maximum, so it is learned. It also appears within training
  lengths (for example at depth 32, branching 2), so it is not about sequence length. It is a
  property of explicit traces, whose length grows with the search.
- **Branching beyond training (b8) degrades branch starts with the branch index,** even at short
  offsets. Choosing the source's next child by edge order is the one step that is not a presence
  lookup, and it is the only step that fails out of distribution.

## 5. Looped versus fixed

- **Looping slows the formation of the primitive.** In phase 1, L8, L12 and L20 cross 0.95 by
  about step 4,700; the looped models take 5,250–6,850 steps, and one had not crossed by step
  6,000 (it did at 6,400 when allowed more time). Since deeper fixed models are not slower, the
  cause is weight sharing, not effective depth.
- **With the trace fix, reliability is equal** across the five types.
- **Cost:** training time and activation memory follow effective depth. At inference, looped
  models store only their distinct layers, but each iteration needs its own key/value cache
  entries, so the cache follows effective depth.

## 6. Open items and next steps

- **Depth internalization:** stride tokens (`>k`, k hops per written step), measuring the largest
  stride each architecture absorbs, at matched parameters and matched compute; absorbing terminal
  edges (`⊥ > ⊥`, `★ > ★`) so that a stride overshooting a branch end stays a lookup.
- **Branching internalization:** answers without dead-end branches, the plural-state test;
  supervision of individual iterations.
- **Per-token halting** with frozen-state semantics and on-demand filling of the key/value cache.
- **Branch starts as a lookup** (explicit sibling order), if generalization in branching matters.
- **Consolidation used a decaying learning rate;** a constant-rate run would separate the effect
  of more steps from that of the schedule.

## References

- G. Bachmann, V. Nagarajan, "The Pitfalls of Next-Token Prediction", ICML 2024,
  arXiv:2403.06963.
- S. Arora et al., "Zoology: Measuring and Improving Recall in Efficient Language Models", 2023
  (the MQAR task).
- N. Saunshi, N. Dikkala, Z. Li, S. Kumar, S. J. Reddi, "Reasoning with Latent Thoughts: On the
  Power of Looped Transformers", ICLR 2025, arXiv:2502.17416.
- Y. Fan, Y. Du, K. Ramchandran, K. Lee, "Looped Transformers for Length Generalization",
  ICLR 2025, arXiv:2409.15647.
- S. McLeish et al., "Teaching Pretrained Language Models to Think Deeper with Retrofitted
  Recurrence", arXiv:2511.07384, 2025.
