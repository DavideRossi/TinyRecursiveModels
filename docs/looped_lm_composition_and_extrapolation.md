# Latent iteration on synthetic tasks: composition within depth, and repeating a step past training

Covers `looped_lm/phop` (p-hop induction), `looped_lm/extrap` (depth-extrapolation pilots 1–5) a cost comparison of a loop against chain of thought (stage A), a standard handoff format between iterations, and branching 2. Numbers are from the run reports. Sections 2–6 were checked against both READMEs and the run files; sections 7 and 8 have not been checked yet. Sections marked *Interpretation* are readings, not results.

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
- **Extrapolating in iterations is not free, but it is possible.** A plain latent loop works only within its trained range of iteration counts. Handing the next iteration a token embedding over a frozen context makes the step repeatable (section 7):
  - **H** walked three times its trained depth and held its answer four times past its trained counts.
  - **Chain of thought** stopped at its trained length.
  - **The loopedqwen retrofit points the same way** (Qwen3.8-27B, by their own small-sample reports). It is trained at T ∈ {2, 3, 4} and used at T = 2–3. A zero-shot T = 5 is stable, but no better than T = 4. Stability comes from rescaling the state at each pass and from pass-specific parameters clamped to the last trained slot.
- **The economy argument holds for latency, not for compute or training** (section 6). Per extra step, a loop costs fewer serial layers (core depth instead of full depth) and keeps no cache. But it re-runs every prompt position at every iteration, and it is far harder to train than chain of thought.
- **What made the step repeatable:** a standard format for the state passed between iterations, plus teacher forcing on that format. Training on its own outputs reached the same quality in only one seed of three.
- **Keeping several candidates pays off at a fork** (section 8). Carrying both branches as a blend, and snapping it to a balanced set, resolves a fork without backtracking. At depth 3, where both loops trained, accuracy is 0.95–0.96 with snapping and 0.77–0.78 when committing to one branch. At depth 4, accuracy is:
  - 0.90–0.92 with snapping;
  - 0.65–0.67 when committing to one branch;
  - 0.94–0.96 for chain of thought, which takes about twice as many serial steps.

  The committing loop never trained at depth 4.
- **Two ends of a range.** p-hop with a fixed n is close to the worst case: the task needs a counter, n is fixed and there's no injection. The walk with every fix applied is close to the best-designed case we could build, and it still mostly failed.

## 5. Lessons on method

- **Sparse supervision (a few answer tokens per sequence) doesn't build a lookup from scratch.** Dense next-token pretraining (phase 1) does.
- **Causal attention plus listing order leaks precomputation between input items.** No ordering prevents it; only an attention mask does.
- **Holding past the trained counts failed with and without self-loops.** Without them, pilot 2 held within its trained counts. With them, holding helped in one seed (pilot 3 s0, to three times its trained maximum) but still fell past the trained counts elsewhere (pilot 4 s0 to about 0.12 by n ≈ 25; pilot 5 s1 after n = 11–13). Self-loops make "stay" the same operation as "hop", but the data don't show they are needed or enough.
- **Read the answer after every iteration, not only at the trained count.** That is what separated lookup from holding, exposed the n = d shortcut and showed the two-speed walk.
- **Set predictions and thresholds in advance, tight enough to fail.**
- **Silent plateaus can be very long.** In p-hop, loop1x5 s0 had k = 14 and 15 at chance from step 60k to 286k (about 226k steps), then solved both within 2k. Results from runs stopped by a no-progress window are lower bounds.
- **Train the step on what it will see at inference.** S at branching 2 was trained only on exactly balanced mixes and failed on its own uneven ones; snapping to balanced sets fixed it. The stage-1 shortcut (section 7) is the same lesson in another form: at depth 1, the holding steps can be answered without a general hop.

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

## 7. A standard handoff format (frozen context, branching 1)

### Design

- **Frozen context:** iteration 1 runs over all positions. From iteration 2 on, only the query positions iterate, reading the keys and values computed in iteration 1. The target list is part of the context too.
- **Handoff:** between iterations, the query's state goes through the coda and head, and is replaced by:
  - **L:** the core's own state, passed through;
  - **S:** the probability-weighted mix of node embeddings, trained end to end;
  - **H:** one node's embedding: the true current node in training (teacher forcing), the argmax at inference.

  All three are rescaled to the query's size after iteration 1.
- **Everything else** is pilot 4's setting: the mask, self-loops, one setup iteration, per-iteration supervision, phase-1 initialization and the curriculum to depth 4.

### Results (3 seeds each)

Error per hop is measured with the true node handed over. Measured instead as the ratio of successive accuracies, S's s1 and s2 lose 2–3% per hop.

| condition | seeds passing | steps to pass | error per hop | beyond the trained depth |
|---|---|---|---|---|
| H: hard, teacher-forced | 3 of 3 | 2,000–2,500 | about 0.5% | complete walks to d = 12 (0.94–0.95); holds to n = 36 |
| H on its own argmax | 2 of 3 | 2,500 / 6,000 | 0.5% (s0); 1–2.5% (s2) | s0 like H; s2 solves to d = 8 |
| S: soft, end to end | 3 of 3 | 13,500–25,000 | 0.5% (s0); 1.5–2.5% (s1, s2) | 0.74–0.96 at d = 12 |
| L-frozen | 0 of 3 | – | – | – |

- **H's errors are independent.** Its accuracy at each depth matches the product of its per-hop accuracies to within 0.006.
- **S is no better with its soft mix than with the argmax.** Its weaker seeds learned a weaker step even when handed the true node, and their soft outputs never sharpened.
- **The failed seed of H on its own argmax learned a rule that fits all of stage 1 without a general hop.** Handed x, it outputs x's successor; handed anything else, it outputs a listed target. At depth 1 every holding step's answer can be predicted from x. Lesson: without teacher forcing, stage 1 should mix depths 1 and 2.
- **Stage A's chain of thought stops by length,** on correct path nodes, after about the number of steps it was trained on. s0 and s2 stop past depth 4. s1 solves depths 5–7 (0.92 / 0.72 / 0.89) and stops after about 7 nodes. H walks to depth 12.

### Interpretation

- **The handoff format made the step repeatable; the frozen context alone did not.** A token embedding handed over at every iteration, over a fixed context, is a Markov step: there is no clock, and the target is a fixed point.
- **Teacher forcing buys reliability.** Training on its own outputs, hard or soft, reached H's quality in one seed of three.
- **Halting by state extrapolates; halting by length doesn't.** H holds the target as a fixed point; chain of thought learns to stop after a number of steps. That holds in this setting, where chain of thought got no help with length generalization.

## 8. Branching 2: keeping two candidates

### Design

- **The fork:** one branch point at the start.
  - One branch leads to the target at depth d.
  - The other is a dead end of length ℓ, uniform on 1 … d−1, ending in ⊥.
  - The true frontier holds two nodes until the dead end ends, then one.
- **No backward route:** the target list can't see the edges.
- **Edge budget:** covers depths up to 8.
- **Conditions,** 3 seeds each:
  - **H-TF:** teacher-forced on the path node, so it has to commit at the fork.
  - **S-TF:** teacher-forced on the even mix of the true frontier, with the uniform distribution over the frontier as the per-iteration target.
  - **Chain of thought:** writes a depth-first trace with ⊥ at dead ends.

### Results

| condition | accuracy at d = 4 | at d = 8 | serial steps at d = 4 |
|---|---|---|---|
| H-TF (commits) | 0.65–0.67 | 0.59–0.60 | 5 iterations |
| S-TF, own handoff (first run) | 0.59 | 0.54–0.55 | 5 iterations |
| S-TF, snapped handoff (resumed) | 0.90–0.92 | 0.77–0.78 | 5 iterations |
| chain of thought | 0.94–0.96 | ≤ 0.003 (s0, s1); 0.26 (s2) | 10.6–10.8 tokens |

- **H looks one hop ahead and guesses otherwise.** Its accuracy tracks the audit's one-hop heuristic, within about 0.02. H-TF never passed stage 3, so it never trained at depth 4.
- **S-TF's first run stopped at depth 2.** Teacher-forced it was near perfect. Running on its own outputs, it failed at the hop where the dead end ends.
- **The diagnostic suggests why:**
  - Per sample, S's split is far from even: the path's share is below 0.3 in about 20% of samples and above 0.7 in another 20%.
  - The lookup amplifies the imbalance: in core layer 1, the path edge's share of attention rises 1.36–1.43 times as fast as the path's share in the mix.
  - A reading, not tested: when the mix leans to the dead end, the lookup mostly retrieves the dead end's ⊥, and the path is lost.
  - Corrected by the later sweep (see "The blend's dynamics" below): near balance, core 1's attention moves only gently, and the switch happens after it.
- **Snapping repairs depth 2.** The snapped handoff is the even mix over the nodes with readout probability ≥ τ. It scores 0.97–0.98 at τ = 0.1, against 0.98–0.99 with the exact teacher mix. τ = 0.1 was chosen after these results; at 0.2, the snapped support drops a true frontier node in about 20% of samples.
- **Resumed from depth 2 with snapping in the checks and at inference,** with training unchanged, all three seeds passed depths 3 and 4 in 1,000–3,000 steps each.
  - **Beyond depth 4,** accuracy falls by about 0.03 per depth.
  - **Support match is lowest while the dead end is open** (0.66–0.69 on two-node hops at d = 8). Some mismatches do no harm, such as dropping the dead-end node.

### Interpretation

- **The first positive evidence for keeping several candidates.** Carrying both branches and snapping to the set beats committing from depth 3 on:
  - 0.95–0.96 vs 0.77–0.78 at depth 3, where both trained;
  - 0.90–0.92 vs 0.65–0.67 at depth 4;
  - 0.775 vs 0.596 at depth 8 (seed means).

  It uses the same d+1 iterations and no backtracking. At depth 2, committing is slightly better (0.997–0.999 vs 0.990–0.997).
- **Against chain of thought:**
  - **At the trained depths:** similar accuracy (0.90–0.92 vs 0.94–0.96 at depth 4) in about half the steps, and each step is shorter (3 layers per iteration including the readout, against 4 per token).
  - **Beyond the trained depths:** the loop degrades gradually, while chain of thought collapses.
- **What made it work:** the step's inference input was made to match its training input, a balanced set, by snapping. The snap is a hand-designed set projection; the clean version is a dedicated feedback block (section 9).
- **Caveats:**
  - one branch point, so a frontier of at most two nodes;
  - τ chosen after the fact;
  - narrow margins at the stage checks (0.90–0.92);
  - the first run's 30k steps at depth 2 before the resume, which make training costs hard to compare;
  - H-TF never trained at depth 4, while the resumed S did; depth 3 is the fair comparison point;
  - no length-generalization help for chain of thought.

### More forks (not yet fact-checked)

- **Shapes:** each sample is a binary tree with 2–4 leaves. At every fork, a coin picks which child the path takes, so dead ends fork with the same statistics as the path (decoy forks), and no fork reveals the path locally. The frontier is up to 4 wide.
- **Training:** S-TF and chain of thought were continued from their single-fork checkpoints, with a fixed step budget per stage instead of the 0.9 gate.
- **Primary test:** survival of the path node at the hop after the fork at x (d = 4, k = 3), by frontier width. After 12k, 24k and 36k steps of stage 4:

  | width | 12k | 24k | 36k |
  |---|---|---|---|
  | 2 | 0.904 | 0.961 | 0.973 |
  | 3 | 0.670 | 0.765 | 0.805 |
  | 4 | 0.529 | 0.575 | 0.621 |

  Wider frontiers cost more. The cost appears only where a node inside the blend branches on the path side; widening after a decoy fork is harmless.
- **The mechanism is not "one successor per branching component".** Both children of a node that branches inside a blend get shrunk shares (0.08 each against 0.71 for the other child, at 12k), and both fall under τ together. With training, the shares move toward even, but slowly.
- **Training stopped at 36k steps:**
  - the path-side gains halved (+0.224, then +0.102);
  - width 4 rose only +0.046 per extension;
  - the mass outside the frontier at width 4 fell by 0.067, then by only 0.014.

  This is treated as a practical limit of a single blended vector at this size.

### The blend's dynamics (no-training sweep, not yet fact-checked)

- **Setup:** at the first two-node hop, the model is handed a controlled mix α of the two branches. Three kinds of feedback are compared at the following hops: its own soft readout (U); its readout restricted to the two true nodes (R); and the true frontier, evenly weighted (B).
- **Results:**
  - **B succeeds** (0.99+).
  - **U and R fail** even at α = 0.5 (U: 0.52–0.53 at d = 8). They succeed only when the path holds at least 0.7 of the blend.
  - **Leakage is small,** 4–5% outside the frontier, the same under B.
- **The one-step map is a near-step function.** The output share goes from about 0.08 at α = 0.4 to about 0.92 at α = 0.6, much steeper than the amplification curve α²/(α² + (1−α)²). Even at α = 0.5, the share per sample ranges from 0.1 to 0.9.
- **Each sample commits to one branch within about two hops,** about equally often to either. Pairs started at 0.49 and 0.51 end on opposite branches.
- **The switch is not in the lookup.** Near balance, core 1's attention moves gently (0.42 → 0.58 for α 0.4 → 0.6); the sharpening happens after it.
- **Interpretation:**
  - Left to its own soft dynamics, the loop destroys uncertainty, and it does so almost at once. Snapping kept both branches alive by re-equalizing them at every hop, which keeps whether each branch is possible but discards how likely it is.
  - Training only ever showed the step pure (0 or 1) or exactly even (0.5) inputs, and a steep switch is compatible with that. So this shows what the network does when never asked to keep graded weights, not what it can do.
  - The next test is training it to carry graded weights handed in only through the handoff.

### Carrying graded weights (not yet fact-checked)

- **Graded handoff training:** starting from the single-fork S checkpoints, 18k steps. At each two-node hop, the teacher hands over the true frontier weighted α : 1−α, with α drawn per query from [0.05, 0.95]. The per-iteration targets carry the same weights. α enters only through the handoff, never through the context.
- **Result (control cell, d = 4): the switch is gone.**
  - The local slope at α = 0.5 fell from about 2 to 0.3–0.5.
  - The median output tracks α from 0.2 to 0.8.
  - Accuracy from an even mix rose from 0.57 to 0.82–0.84.
- **What remains is spread from sample to sample:** at α = 0.5, the per-sample output ranges from about 0.15 to 0.85 (q10–q90). The rule's verdict is "switch persists", because the tightness and uncommitted checks fail. Over training, the median check and the uncommitted fraction improve but slow down; the tails stay flat.
- **The per-sample offset:**
  - Each sample's output follows the order of α (median Spearman 1.00).
  - Each sample has an offset of about ±0.25, strongest near α = 0.5.
  - The offset isn't explained by summaries of the four nodes' embeddings, by edge positions, by the injected input or by the handoff scale.
  - Swapping the two edges' positions leaves it unchanged, so it comes from their content, not their positions.
- **How the lookup handles two candidates:**
  - In the lookup layer, the heads work in pairs. Each head attends almost entirely to one of the two edges, and the two heads of a pair split the edges between them, in a way that depends on node identity.
  - The small imbalance left after the pairs cancel explains about a quarter to a third of the offset's variance; the rest arises later.
- **Interpretation:**
  - When trained to, the loop stops destroying uncertainty and carries the order of graded weights, but not their per-sample calibration.
  - The network handles several candidates by assigning them to heads, so the heads act as slots, and confidence leaks through which head takes which candidate.
  - **Hypothesis, untested:** the number of heads limits how many candidates a blend can carry, which would explain why wider frontiers cost more.

## 9. Open questions and next steps

- **Heads as slots.** Does the cost of wider frontiers fall with more heads in the lookup layer? If the heads act as slots for candidates, a model with more heads should carry wider frontiers, and LLMs, with dozens of heads per layer, would have room for plural states.
- **A confidence channel.** The learned head below, aimed specifically at per-sample calibration: separating each candidate's confidence from which head takes it.
- **LATER: a dedicated feedback block.** The handoff now goes through the coda and head, whose softmax over the vocabulary exists only because they are the model's output stage. A dedicated block could:
  - decode to a learned codebook, keeping a fixed alphabet without requiring states that have token names;
  - keep the fed-back state separate from the answer readout, as TRM separates z from y;
  - use slots, one vector per candidate, so that no lookup sees a blend. Slots with a rule for allocating them amount to a beam search in latent space, and they can't be retrofitted into an existing architecture. They are useful only as a reference for what is achievable. Their accuracy can be estimated from measured numbers without building them: H's per-hop accuracy (about 0.995), and the single-node fork readout at k = 2 (0.99+).

  The version that could be retrofitted is a learned head at the loop boundary that writes a structured handoff into the latent vector, possibly into a few added dimensions. That would be an adapter on a frozen base, in the place loopedqwen puts its gated workspace adapter. It would separate the candidates' identities from their confidence without leaving the single-vector format.

  Teacher forcing stays possible whenever the true intermediate state is known: an encoder of that state gives the target code. To revisit once branching 2 is settled.
- **More branch points:** a frontier larger than two nodes, to see whether lookups on blends and snapping to sets scale.
- **Cost at branching 2:** the snapped loop against chain of thought's search, using the stage A harness.
- **Stage B of the cost comparison:** fresh latent seeds, only if a question needs them.

**Other open directions:**
- **LATER: a less enforced way to get a repeatable step.** The handoff plus teacher forcing works because we dictate the internal algorithm: the format of the state, and the correct state at every hop. That shows a loop can carry out a repeatable latent step when it is shown one. It doesn't show that a loop finds one. This is not the same as learning without traces: traces could still supervise what the model outputs, while the internal format is left free. The candidates are inductive biases rather than dictated states:
  - a capacity-limited or discrete bottleneck between iterations, or noise in the feedback;
  - training from the model's own states at random iteration counts;
  - staged relaxation from a teacher-forced model.

  To return to after the current threads.
- **TRM's recipe:** supervision at every step from detached states, plus a separate answer state. For the walk, the handoff with teacher forcing does this job more directly. It matters again when the working state has no token name, or when every position must keep being refined in parallel, as in Sudoku, where a frozen context doesn't apply. It is also a natural candidate for the less enforced route above.
- **Gates and norm control at each iteration boundary, as in the loopedqwen adapter.** A gated layer can write almost nothing, which makes holding a natural state, and norm control removes size as a clock. For the walk the handoff covers both; they matter again for a latent working state.
- **Halting per input or per token.** Random-length training is its prerequisite.
- **Reverse edge order without the mask.** Every edge then sees the edges after it in its chain, so the model can jump to the chain's end in about log d iterations. With self-loops, that step is the same every time.
- **A bidirectional prompt (prefix-LM).** It brings back flood fill across positions, but moves away from causal LLMs.
- **Hybrid layers** (linear attention plus softmax, as in Qwen3.8): mainly a change in the cost accounting, since extra passes add KV cache only in the softmax layers.
- **Shelved:**
  - per-layer decoding of the doubling table in p-hop;
  - scoring stride traces by meaning in the graph task;
  - longer A = 4 p-hop runs, to settle the window reading.
