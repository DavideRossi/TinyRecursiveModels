# Latent iteration on synthetic tasks: composition within depth, and repeating a step past training

Covers `looped_lm/phop` (p-hop induction), `looped_lm/extrap` (depth-extrapolation pilots 1–5) and a cost comparison of a loop against chain of thought (stage A). Numbers are from the run reports and were checked against both READMEs and the run files. Sections marked *Interpretation* are readings, not results.

## 1. Questions

Thesis context: iterating in latent space, before the softmax, is cheaper than chain of thought (CoT), and it keeps information that sampling discards. This write-up asks two narrower questions:

- **Q1 (p-hop).** When a task needs k dependent lookups, does a transformer of depth d chain them (pointer composition) or cheat with a fixed window of positions? Does a looped model get as far as a fixed stack?
- **Q2 (extrapolation).** When a task is solved by repeating one step, does a looped model trained on up to D repetitions solve deeper problems by iterating more at inference?

## 2. p-hop: composition within a fixed depth

### Task and measure

- **One hop:** from the current position, find the most recent earlier occurrence of its symbol and move one position to the right. Each hop starts where the previous one landed, so k is a count of lookups that must happen in order.
- **Setup:** k = 0–16 is mixed within training and given by a prefix token. Every position is scored, except where the chain runs off the start of the sequence.
- **Hop length:** the alphabet size A sets how far a hop goes back, about 2.9 positions at A = 4 and about 14.6 at A = 16.
- **Models:** fixed stacks L1–L6, and looped models made of one layer applied n times, with no input injection (`loop1xn`).
- **Measure:** accuracy per k and per landing distance. "Solved" means at least 0.9.
  - **At A = 16 (the verdicts below):** 30-position bins, read at the bins holding the 10th, 50th and 90th percentile of that k's distances. A profile counts as flat if accuracy drops by 0.05 or less from the 10th- to the 90th-percentile bin.
  - **At A = 4 (the reaches below):** 10-position bins. The reach is the farthest distance where every bin is at least 0.9 in every seed.
- **Reading:** flat accuracy means composition. Falling accuracy means either a window or a k that is still being learned (see "Order of learning").

### Results

| | |
|---|---|
| A = 4 | **Falling profiles, not established as a window.** At the 50k-step checkpoints, reach is about 20, 40 and 70 positions for depths 2, 3 and 4. L4 with learned positions also falls (reach 40–49), so RoPE alone doesn't explain it. But these runs were still improving at 50k, and read by the A = 16 rule they look like unconverged A = 16 runs. No longer A = 4 runs were trained. |
| A = 16 | **Composition.** Depths 3, 4, 5 and 6, fixed and looped, are flat at their largest k within the bound, in every run where that k is at 0.97 or more. Depth 6 solves k = 16 flat out to 359–449 positions (L6 s1 and s2, loop1x6 s0 and s2); a window would need at least about 230. Depth 2 is flat too, but a single hop is one lookup, not composition. Two 50k-step runs (loop1x2 s2, loop1x3 s0) are "falling, not converged". |
| Doubling bound | Doubling suffices for k = 2^(d−1)−1: 0, 1, 3, 7 and 15 for depths 1–5. Depth 6's bound of 31 lies beyond the largest trained k (16). The fixed L1–L4 land on their bound in every seed at 50k. Looped depth 4 reached 4, 5 and 7 at 50k, and 7, 7 and 7 in the long runs. No run goes past its bound except as in the next row, so "at most" is an observation, not a proof. |
| One past the bound | Depth 4 at k = 8 and depth 5 at k = 16 are solved only when the target lands nearby. Example, L4 s0 at k = 8: 0.95, 0.90 and 0.77 in the 10th-, 50th- and 90th-percentile bins. L4 s2 reaches 0.95 overall, but its accuracy falls with distance too. |
| Looped vs fixed | Looped models learn more slowly but catch up with training budget (up to 200k steps; depth 5 to 300k). Two of three loop1x6 seeds solve every k ≤ 16. Depth 5 at 300k: L5 solves 0–11, 0–14 and 0–15; loop1x5 solves 0–15, 0–13 and 0–10. The bound of 15 is reached in 2 of 6 runs. |
| Order of learning | A partly learned k falls with distance, and in the long runs of the same seeds that k is flat. So k values are learned from short landings outward, and a falling profile at a single checkpoint can mean "still learning". |
| Holes | k values are learned out of order. For example, loop1x6 s1 solves k = 10–15 but not 9. |
| More iterations at inference | These models were trained at a fixed n with no injection. No run gains any k at n+1, n+2 or 2n. At n+1, three of six runs lose solved k. At 2n, three runs solve nothing, two solve only k = 0–1, and loop1x5 s1 solves 0–5 and 7. Robustness past n varies by seed and has nothing to do with accuracy at n: loop1x5 s0, the best run at n, drops to chance on k = 1 at n+1 (0.07) while k = 13 holds 0.70. |

**Caveat.** No A = 16 run was labelled "window". Five 50k-step runs fall with distance and are classed as "falling, not converged". Three of those seeds have long runs (L6 s1, loop1x4 s1, loop1x5 s0), all flat; these are new runs from scratch with the same seed and a constant learning rate, not continuations. loop1x2 s2 and loop1x3 s0 have no longer run. The A = 4 window reading was checked against the same confound on the 50k-step runs only, with the result "not established".

## 3. Repeating a step past training: the extrapolation pilots

### Task and design

- **Task:** chain following in the graph task.
  - The prompt lists edges `s > t` in random order, then a target list `T: …`, then a query `Q: x ?`.
  - The answer is the target at the end of x's chain.
  - Branching is 1, with 8 targets (4 queried, 4 distractors).
  - The metric is first-query accuracy, with chance at 1/8.
- **Controls:**
  - The edge budget is fixed at 128, so every sample is 414 tokens at every depth.
  - Every component of a sample has the same depth.
  - A shortcut audit is at chance on every training and test set.
- **Model:** prelude 1 layer, core 2, coda 1; width 256, linear input injection, 4.85 M parameters.
- **Training:**
  - A depth curriculum from 1 to 4. A stage passes when every depth reaches 0.9 at every trained iteration count, with a limit of 30k steps per stage.
  - A random iteration count per batch, over a range starting at the stage depth (from pilot 3 on, at the stage depth plus one).
  - Loss at the last iteration, with full backpropagation. Pilots 4 and 5 add a per-iteration loss with weight 0.5.
- **Evaluation:** a grid of depth 1–12 by iteration count 1–32, with the answer read after every iteration.
- **Causal attention:** edge positions can't see the query, and information flows only forward through the listing. So the walk happens at the query and target-list positions. This tests a single-stream walk, not a parallel flood fill.

### Pilots

| pilot | change | outcome |
|---|---|---|
| 1 | trained from scratch | The depth-1 lookup never forms (30k steps, 3 seeds). Loss stays just above ln 8: the model learns "answer one of the targets", not which one. |
| 2 | starts from phase-1 induction weights | The lookup forms within 1k steps. Seeds pass depths 3, 3 and 1. In s0 and s2, the n = d cell sticks at about 0.5 while n = d+1 is solved (0.97–0.99); s1 sits at 0.82 at every count. Every stage first sits at about 0.5 for 5k–25k steps. Holding: the last count at 0.9 or above is n = 11–13, 10–14 and 6–7; from n = 19–23, 20–30 and 12–13, accuracy is at 0.02 or below, under chance. No extrapolation (best: depth 5 at 0.65). |
| edge-order diagnostic | none, analysis only | **The 0.5 is a shortcut.** When the edge before the last one is listed after the last one, it sees that edge and joins the final two hops ahead of time. At n = d: 91 vs 10 (s0) and 97 vs 13 (s2), depending on that one pair. s1 needs a reversed pair among its last two edges, which caps it at 0.82. |
| 3 | edges masked from each other; one setup iteration; self-loops on targets | The shortcut is gone, and plateaus are now at chance. Depth 2 took 5k–17k steps; depth 3 was never learned in 2 seeds. s2 is unstable at depth 4 and ends with depths 1–3 at 0.79, 0.38 and 0.12. Holding lasts to n = 24 in s0, which was trained to 7. No extrapolation. |
| 4 | supervise the current node after every iteration | **First completed run (s1).** Plateaus are shorter in two seeds (2k–2.5k steps). s0 never learns hop 3, and s2 needs two iterations for hop 4. s1 extrapolates at half speed, from 0.85 at depth 5 down to 0.35 at depth 12 (chance 0.125). The predictions set in advance failed. |
| walk diagnostic | none, analysis only | **s1 runs two walks.** Hops 1–4 take one iteration each; after that, one hop every two iterations, with 65–80% of samples surviving each slow hop. Even at trained depths, the state changes by about 100% of its norm per iteration until k = 2d. **A failed or unfinished hop** decodes as a guess from the target list in s0 (from k = 4) and s2 (from k = 5). In s1's in-between iterations, about a third decode as nodes off the path (d = 12, k = 11: another target 44%, off the path 37%). **Holding at d = 1, k = 3–9:** no state is at a fixed point. s2's relative change stays at 0.75–1.0 and s0's at 0.17–0.23; s1's drops to about 0.55 right after k = 2d and to 0.06 by k = 32. **Probe:** a linear probe reads the iteration count from the state (0.93–1.00, including s0, which never learned hop 3). That shows k is readable, not that the step uses it. From the norm alone, the probe gets 0.22–0.39 (chance 0.14). |
| 5 | 4-layer core (new phase 1; 6.95 M parameters) | **Worse.** Two seeds never learn hop 2. s1 completes slowly (depth 4 took 23.5k steps). Extrapolation: 0.79 at depth 5, 0.42 at 6, 0.17 at 7, 0.14 at 8, and near chance (0.12–0.13) from depth 9. The track was closed by its stopping rule. |

### Results that hold across the pilots

- **Inside the trained range, random iteration counts mostly work.** Once a depth is learned, it is typically solved at every trained count from the first one it needs, and then held. From pilot 3 on, that first count is d+1: one hop per iteration plus one setup iteration. The exceptions are all within the trained range:
  - pilot 2's n = d cell (s0 and s2 at about 0.5, s1 at 0.82 at every count);
  - pilot 4 s2 at depth 4 and n = 5 (0.10);
  - pilot 3 s2, which lost depths it had learned.
- **Beyond the trained range, no seed completes a walk deeper than it was trained on.** Pilot 4's s1 extrapolates only partially, at half speed.
- **Most new depths behave like separate skills, each with its own plateau,** though not all:
  - **Plateaus:** pilot 3's depth 2 took 5k–17k steps and depth 3 was never learned in two seeds; pilot 4 s0 spent 15.5k steps on depth 2 and all of stage 3 on depth 3; pilot 5's s0 and s2 never learned hop 2.
  - **Counter-examples:** pilot 5 s1 passed stage 3 in 1,500 steps, and pilot 4's s1 and s2 had no long plateau after stage 2.
  - **Iteration dependence:** with identical weights, the hop works at some iterations and not at others. Pilot 4 s0 hops at iterations 2 and 3, never at 4.

### Interpretation

- **A shared step is not automatically a reusable step.** Identical weights carry out the hop at some iterations and not at others, and deeper walks mostly have to be learned stage by stage. So the state entering a late iteration must differ from the states entering earlier ones in ways that matter to the step.
  - **What that difference is isn't established.** The iteration count can be read from the state, but readable isn't the same as used. A current node stored in a format that later iterations don't share would produce the same behaviour.
  - **Training doesn't penalize either.** It uses only a handful of counts, so neither a counter nor an unshared format costs anything.
- **A general step seems to exist but costs two iterations of the 2-layer core per hop,** judging by pilot 4 s1. When training asks for one hop per iteration, the model meets the demand with iteration-specific shortcuts, and those don't extend past training. Pilot 5 tested more layers per iteration and didn't support this as a fix.
- **Framing for the thesis.** CoT resets the state to a token embedding at every step, the same format each time: sampling loses information, but it also standardizes the state. A latent loop keeps the information, but it must learn a stable format for its own state. Only per-iteration supervision (pilots 4 and 5) asked for one, and it helped partially.

## 4. What this means for the thesis

- **Composition in latent space is real.** The doubling bound is met at depths 2–4, and by 300k steps at depth 5 in 2 of 6 runs; deeper bounds lie beyond the trained k. A single looped layer matches a fixed stack with a fraction of the parameters, given more training.
- **Extrapolating in iterations is not free.** Expect looped models to work within their trained range of iteration counts.
  - **The loopedqwen retrofit points the same way** (Qwen3.8-27B, by their own small-sample reports). It is trained at T ∈ {2, 3, 4} and used at T = 2–3. A zero-shot T = 5 is stable, but no better than T = 4. Stability comes from rescaling the state at each pass and from pass-specific parameters clamped to the last trained slot.
- **The economy argument holds for latency, not for compute or training** (section 6). Per extra step, a loop costs fewer serial layers (core depth instead of full depth) and keeps no cache. But it re-runs every prompt position at every iteration, and it is far harder to train than chain of thought.
- **The missing ingredient is a training signal that rewards the same step from any starting state.**
- **Two ends of a range.** p-hop with a fixed n is close to the worst case: the task needs a counter, n is fixed and there's no injection. The walk with every fix applied is close to the best-designed case we could build, and it still mostly failed.

## 5. Lessons on method

- **Sparse supervision (a few answer tokens per sequence) doesn't build a lookup from scratch.** Dense next-token pretraining (phase 1) does.
- **Causal attention plus listing order leaks precomputation between input items.** No ordering prevents it; only an attention mask does.
- **Holding past the trained counts failed with and without self-loops.** Without them, pilot 2 held within its trained counts. With them, holding helped in one seed (pilot 3 s0, to three times its trained maximum) but still fell past the trained counts elsewhere (pilot 4 s0 to about 0.12 by n ≈ 25; pilot 5 s1 after n = 11–13). Self-loops make "stay" the same operation as "hop", but the data don't show they are needed or enough.
- **Read the answer after every iteration, not only at the trained count.** That is what separated lookup from holding, exposed the n = d shortcut and showed the two-speed walk.
- **Set predictions and thresholds in advance, tight enough to fail.**
- **Silent plateaus can be very long.** In p-hop, loop1x5 s0 had k = 14 and 15 at chance from step 60k to 286k (about 226k steps), then solved both within 2k. Results from runs stopped by a no-progress window are lower bounds.

## 6. Cost: a loop against chain of thought, inside the trained range (stage A)

### Setup

- **Data:** the walk task at depths 1–4, with 1,000 held-out prompts per depth, cut after the first query's `?` (397 tokens). Every cell compared is at 0.9 accuracy or above.
- **Loop:** two existing checkpoints, both 4.85 M parameters:
  - pilot 2 s0, trained on the answer only, without the mask (the main model);
  - pilot 4 s1, trained with the mask and per-iteration supervision.
- **CoT:** the same network run once (4 layers; 4.72 M parameters, the same weights minus the injection map, which only the loop uses). It starts from the same phase-1 checkpoints and writes the path `a1 > a2 > … > t`, then an end token. Each separator is fed in with its node, so depth d takes d+1 forward passes.
- **Main comparison:** the loop at one iteration count for all depths (n = 5), against CoT deciding for itself when to stop.
- **Oracle comparison:** both with perfect halting. The loop runs at each depth's own count; CoT is stopped at the first listed target it writes.
- **Hardware:** one A100 node, eager mode, bf16.

### Inference

| | loop | CoT |
|---|---|---|
| serial layers per extra hop | 2 | about 4 |
| compute per extra hop | 2.09 GFLOP | about 0.02 GFLOP |
| batch-1 latency per extra hop | about 1.7 ms | 3.8–4.3 ms |
| compute per query (n = 5) | 12.3 GFLOP | 4.0–4.1 GFLOP |
| batch-1 latency, main, d = 1 / d = 4 | 10.2 / 10.2 ms (pilot 2 s0) | 7.5–7.8 / 19.1–20.0 ms |
| batch-1 latency, oracle, d = 1 / d = 4 | 5.2 / 10.2 ms | 4.1–4.2 / 16.2–16.9 ms |
| KV cache per query | none (4.9 MB if it kept generating) | 1.6 MB |
| throughput at batch 1,024 | 3,250 queries/s (pilot 2 s0) | 5,400–7,000 queries/s, a lower bound (static batching) |

On latency, CoT is faster only at depth 1 in the main comparison. With both oracles, it is faster at depth 1, about equal at depth 2, and slower from depth 3.

### Training

| | supervision | seeds passing | steps to pass |
|---|---|---|---|
| CoT | every path token and the end token | 3 of 3 | 2,000–2,500 |
| loop, pilot 2 setting | answer only | 0 of 3 (s0 would have passed at about step 27,500 under the n ≥ d+1 check used from pilot 3 on) | – |
| loop, pilot 4 setting | answer plus the current node after every iteration, with the mask | 1 of 3 | 18,500 |

### What carries over

- **Portable:** the slopes in serial layers and compute.
- **Not portable:** absolute milliseconds. The same latent rows took 4.0 ms on an L40S and 10.2 ms on the A100. At this size, latency is mostly kernel-launch and host overhead, and CoT's synchronization on every pass inflates its side.
- **Latency in large models:** decoding is limited by reading weights from memory, so the portable proxy is the number of layers read per step. For a loop vs CoT, that is the ratio of full depth to core depth: 2 here, 4 for loopedqwen's 16-layer core in a 64-layer model.

### Interpretation

- **Per step, a loop buys latency and costs compute.** The latency factor is full depth over core depth. The compute penalty comes from re-running every prompt position at every iteration: about 100× CoT's compute per extra hop here, and 3× per query.
- **Halting is worth up to about 2× in latency on shallow inputs** for the loop (10.2 to 5.2 ms at depth 1), and nothing at the deepest trained depth. CoT gets its halting for the price of one pass.
- **Training is the largest cost.** Per-iteration supervision on the same intermediate nodes CoT is trained on (pilot 4) still needed about 8× the steps, and only one seed in three passed. The mask confounds this, so it isn't a clean control. It fits the framing in section 3: CoT feeds each decoded node back as a token, so every step starts from a standard format at a fresh position, while the loop has to keep its own format.

## 7. Open questions and next steps

- **Standard format vs keeping information.** Keep the loop, but between iterations replace the state with the embedding of the decoded node: either the argmax (hard, like CoT without writing tokens) or the probability-weighted mix of embeddings (soft, which keeps several candidates). Against the plain loop, this separates "a standard format" from "keeping information before the softmax". At branching 2, the soft version is the plural-states claim.
- **Stage B of the cost comparison:** fresh latent seeds, only if a question needs them.

**Other open directions:**
- **TRM's recipe on the walk task:** supervision at every step from detached states, plus a separate answer state. It's the closest existing recipe to "the same step from any start", and it would also settle the H/L question.
- **Gates and norm control at each iteration boundary, as in the loopedqwen adapter.** A gated layer can write almost nothing, which makes holding a natural state. This is a small architectural test of holding and stationarity.
- **Halting per input or per token.** Random-length training is its prerequisite.
- **Reverse edge order without the mask.** Every edge then sees the edges after it in its chain, so the model can jump to the chain's end in about log d iterations. With self-loops, that step is the same every time.
- **A bidirectional prompt (prefix-LM).** It brings back flood fill across positions, but moves away from causal LLMs.
- **Hybrid layers** (linear attention plus softmax, as in Qwen3.8): mainly a change in the cost accounting, since extra passes add KV cache only in the softmax layers.
- **Shelved:**
  - per-layer decoding of the doubling table in p-hop;
  - scoring stride traces by meaning in the graph task;
  - longer A = 4 p-hop runs, to settle the window reading.
