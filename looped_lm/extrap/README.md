# Depth extrapolation on graph reachability

**Question.** A looped transformer is trained with input injection and a random number of
iterations. Does it solve deeper reachability problems than it was trained on by iterating more?

The p-hop study (`../phop/README.md`, Step 3e) found that fixed-n models without injection
don't extend their reach when given more iterations at inference. Those models were never
trained for that; this experiment trains for it. Status: **pilot 1 (from scratch) failed at
depth 1; pilot 2 (from phase 1 induction weights) failed at depth 4 (2 seeds) and 2 (1 seed),
relying on adjacent edges seeing each other; pilot 3 (edge-isolation mask) failed at depth 3
(2 seeds) and 4 (1 seed); pilot 4 (per-iteration supervision): 1 of 3 seeds passed every
stage, the others failed at depth 3 and 4; pilot 5 (a 4-layer core): 1 of 3 seeds passed every
stage, the others failed at depth 2. Its predictions were not met, and by its stopping rule the
track is closed.** Cost against chain of thought inside the trained range (stage A):
- Chain of thought trained in 2,000–2,500 steps (3 of 3 seeds).
- At equal accuracy and batch 1, the loop is faster from d = 2 at one n, and from d = 3 when
  both sides halt perfectly.
- Per extra hop, the loop adds 2 serial layers and 2.1 GFLOP; chain of thought adds 4 layers and
  about 0.02 GFLOP.

Frozen context with a handoff format (only the queries iterate, each handed a node format):
- **H** (one node embedding, teacher-forced): every stage passed in 3 of 3 seeds, in 2,000–2,500
  steps. Complete walks and n_start = d + 1 to d = 12 (3 × D_train), at 0.94–0.95 there.
- **S** (a soft mix of node embeddings): 3 of 3 seeds passed, in 13,500–25,000 steps. One seed
  extrapolates like H; two solve only to d = 4–5. Read with the argmax handoff, the same weights
  do as well or better. The two short seeds have a weaker step even when handed the true node.
- **L-frozen** (the latent state): 0 of 3.
- **H on its own argmax** (no teacher forcing): 2 of 3, in 2,500 and 6,000 steps. One seed
  matches H; one has a weaker step; one never learned the second hop. That seed's step reads the
  handoff, not the injection, with a rule that fits all of stage 1 (handed x: succ(x); otherwise
  a listed target).

Branching 2 (plural states: H-TF, S-TF with the frontier, chain of thought with backtracking):
- **H-TF** 0 of 3, stuck at d = 3. Its branch choice has a 1-hop lookahead, as the audit's 1-hop
  heuristic.
- **S-TF** 0 of 3, stuck at d = 2.
- **Chain of thought** 3 of 3, in 2,500–3,500 steps, at about 2d + ℓ + 1 tokens; no extrapolation
  past d = 4.

The diagnostic on the S-TF checkpoints (no training):
- **At d = 2, S-TF's trained depth,** snapping the handoff to the predicted support (τ = 0.1, fixed
  after these results) gives 0.970–0.979 in 3 of 3 seeds. Its own soft handoff gives 0.835–0.867,
  the exact teacher mix 0.983–0.993.
- **S's split is even only on average,** and core layer 1's lookup amplifies the imbalance away
  from balance. Near balance it changes gently, and the switch comes after it (the α sweep).
- **Stage A's chain of thought stops by length,** on correct path nodes, while H walks to d = 12.

S-TF resumed at stage 2 with the snapped handoff in its checks and grid (training unchanged):
- **3 of 3 seeds pass stages 2–4,** in 3,000–6,000 steps in all. Stage 2 passes at its first check.
- **Snapped:** 0.901–0.916 at d = 4, 0.769–0.784 at d = 8 (untrained past d = 4). Own soft
  handoff: 0.696–0.731 and 0.598–0.618.
- **The support goes wrong while the dead end is open:** at d = 8 it matches the frontier on
  0.66–0.69 of those hops, against 0.86–0.87 of the one-node hops.

Halting by fixed point, and the path node in the snapped support (no training):
- **H at b = 1 halts at its fixed point** within 0.002 of the oracle count at every d to 12.
- **The snapped S at b = 2 halts at or above the oracle count** (d = 8: 0.788–0.794); its errors
  are mostly wrong fixed points.
- **Keeping the path node at every hop accounts for the accuracy** (within 0.016). The exact
  support match does not.

More forks (fork trees: forks along the path and decoy forks in the dead ends, frontiers of up to
four nodes; S-TF snapped and chain of thought):
- **Wider frontiers cost more per hop** (3 of 3). At d = 4, the hop after the fork at x keeps the
  path node at 0.904 into two nodes, 0.670 into three and 0.529 into four (pooled).
- **S-TF misses the single-fork prediction** by 0.18–0.19 at d = 4 and 0.07–0.09 at d = 8. Its
  accuracy at n = d + 1 is 0.68–0.69 at d = 4 and 0.59–0.61 at d = 8. No tilt toward either child.
- **Chain of thought** is 0.66–0.84 at d = 4 and at most 0.035 from d = 5 (it stops by length).
- **By side, the width-3 cost is all where the path node has a sibling:** kept 0.231, with neither
  of the two kept in 0.619; it is not one successor per branching component. **12,000 more steps**
  raise it to 0.455 (too little training, by the stated reading), the cell to 0.961 / 0.765 / 0.575,
  and accuracy at n = d + 1 by 0.05–0.08 (d = 8: within 0.01 of the prediction). **12,000 more**
  (36,000): the path side 0.557 (+0.102: still learning, 0.002 over the line), the width-4 cell
  0.621 (+0.046); accuracy at n = d + 1 0.76–0.78 at d = 4, at the prediction from d = 7.
- **The blend at the fork** (single-fork S-TF, no training): the step from a blend is close to a
  switch. Fed back its own readout (U), it keeps the path in about half the samples starting from
  the exact teacher mix (accuracy 0.52–0.59 at α = 0.5); with the even mix handed over (B),
  0.99–1.00. R fails too. By the stated reading, sensitivity to relative weights.
- **Graded handoff training** (18,000 steps from those checkpoints, the teacher's blend graded):
  by the rule, the switch persists ((a) passes, (b) and (c) fail in every seed). But the
  amplification is gone: the slope at 0.5 goes from about 2 to about 0.4, the median r_3 tracks α
  from 0.2 to 0.8, and U's accuracy at α = 0.5 rises from 0.57–0.59 to 0.82–0.84. What fails is the
  spread per sample.
- **The per-sample offset** (no training, the graded runs' control cell): by the rule, "not
  monotone". But the order of α is carried (median Spearman 1.00, no sample decreasing overall);
  each sample has an offset (sd about 0.25), stable near α = 0.5 and fading toward the ends, and
  unexplained by any measured feature, linear or trees.
- **Interventions on the offset** (no training): by the rule, "none: the source remains unknown".
  The injection swap and the fixed scale were weak tests (those inputs barely vary across
  samples); restricting the step's context to BOS and the two relevant edges changes r_3 a lot
  and keeps about half of b_s.
- **The offset at the lookup** (no training; the offset thread closes here): by the rule, seed 0
  not attributed to the lookup, seeds 1 and 2 created at it, all near the 0.5 line; the edges'
  content drives it, not position, in every seed. Core 1's heads work in pairs, each head
  committing to one edge; the pair's residual imbalance explains a quarter to a third of b_s.
- **Heads as slots** (8 heads × 32 against 4 × 64, the same width and parameters): by the rule,
  heads aren't the binding limit. The width-3 gap is unchanged (0.197 against 0.197 pooled), the
  width-4 gap down by 0.033, far from halved; the committed heads cover fewer candidates as the
  frontier widens.
  - **The check that followed** (no training): heads commit to a parent in F_1 (parent coverage
    ≥ 1.8 in 5 of 6 runs; 8 heads seed 2's heads herd).
  - **The readout under-weights a forking parent's children, even relative to probability flow,
    in all 6 runs:** the ratio is 0.19–0.28 against flow's 0.5. On the path side this puts a_2's
    median below τ, hence its 0.40–0.48 survival.
  - **Hypothesis (untested):** viability and confidence compete in one softmax.
  - **The thread is closed:** a single blended state did not learn to keep the alternatives while
    committing to a line.
- **Bounded latent reasoning, stage A** (`docs/Bounded_Latent_Reasoning_plan.md`): the walker, a
  hard-handoff loop walking the branch a proposal names to the target or to an absorbing ⊥. First
  attempt, by the rule: the gate doesn't hold, 2 of 3 seeds (seed 0 at 0.978 in one halting cell).
  Every hop ≥ 0.993; the runs stopped at the first check at the gate's own line. Second attempt
  (a fixed 5,000 more steps, the final checkpoint, a held-out set the checks never read), by the
  rule: **the gate holds, 3 of 3** (lowest hop cell 0.996, lowest halting 0.987), as predicted.
- **Bounded latent reasoning, stage B** (exclusion, test 1): a protected outer state, revised by the
  frozen walker's outcome, decides keep or switch through a pointer over the edges. First attempt, by
  the rule: test 1 doesn't hold, the main arm passes in 0 of 3 seeds. Every run keeps (0.957–1.000)
  and none switches (0.000); on failures the main and flag arms' pointer goes flat, read as o′ lacking
  x. Second attempt (the pointer in two hops), by the rule: doesn't hold, main 0 of 3; hop 1 never
  found the edge ending at c. Third attempt (the decision binary, keep or switch), by the rule:
  **test 1 holds**, main 3 of 3 and the flag arm within 0.01 in 3 of 3, as predicted. Stage B done.
- **Bounded latent reasoning, stage C** (retention, test 2): a key met only on the failed branch, kept
  through the merge, decides which of a locked fork's four exits to take. The precondition holds (3 of
  3 walkers on a four-child fork); by the rule, **test 2 holds for C1 and C2**, main 3 of 3 each
  (conditional accuracy 0.998–1.000), the oracles 3 of 3, as predicted. Caveats: the key is injected
  into the record's copy of one step, only one step carries a key (selection isn't tested), and the
  harness matches the key against the candidates. Uniform pooling also holds for both, 3 of 3 each, as
  predicted: with one keyed step, carrying the key doesn't need selection.
- **Bounded latent reasoning, stage D** (selection, test 3): every step of the dead end carries a key,
  and the step that matters is named only at the end. By the rule, **test 3 holds**, main 3 of 3
  (conditional accuracy 0.997–0.999, 0.996–0.999 of the attention on the cued step); uniform pooling
  at chance (0.354–0.360, against 1/w pooled at 0.361), so by the reading rule main's pass counts as
  selection. Both predictions met. Caveat: the cue is in the walker's own output code, so the step it
  names already scores highest before any training; the head used a working address, it didn't find one.
- **Bounded latent reasoning, stage E** (using the fact, test 4): the mapping comes as tokens after the
  merge, and a two-layer block reads o′ and the lock and outputs the exit; the harness no longer matches
  the key. First attempt: **the oracle passes in 1 of 3 seeds, so test 4 isn't read**; main is at chance
  in 3 of 3. The passing oracle (0.995) shows the block can read the lock from tokens; the failures look
  like a plateau that only some seeds leave (a guess, untested). Second attempt, fallback (i), a
  one-layer block with its query from o′: the oracle holds in 3 of 3, so **test 4 is read, and it
  doesn't hold**: main passes in 0 of 3, at chance, its attention collapsing within the first 500
  steps. Third attempt, main with W_f initialized at o's scale: 0 of 3, at chance, the same collapse,
  every prediction missed. Fourth attempt, QK-norm (logits 5·cos) in the block and the feedback head:
  **test 4 holds**, main 2 of 3 (s0 reads the correct entry's exit; s2 ends on the oracles' elimination
  pattern; s1 saturates inside the cap). Reading the lock is easy when the key is clean; retaining and
  using the key together, from the use signal alone, trained in 2 of 3 seeds, only with capped attention.
  A mechanism check (no training) shows two algorithms, as predicted: main s0 and oracle s1 retrieve
  the correct exit (z 6.6–6.8, top-1 among all 2,048 node names in every unit); main s2 and oracles s0
  and s2 eliminate (each attended wrong exit pushed down to z −3.7 to −4.0, the correct exit at z ≈ 0).
- **Bounded latent reasoning, stage E2** (an open-vocabulary objective): stage E with the decision
  scored over all 2,048 node names, so elimination alone can't pass; main and oracle × {ordinary
  attention, QK-norm} × 3 seeds. **The criterion holds for both attention types:** main 3 of 3 each,
  the oracles 3 of 3, all by retrieval, the first check at or above 0.98 at step 100–300. This revises
  stage E's reading (a dated note there): the fragility belonged to the four-way objective, not to
  retaining and using the key as such.
- **Bounded latent reasoning, stage E3** (a later position uses the revised state): E2 with D
  starting from a learned embedding and a two-layer block over o′ and the lock (layer 1 to fetch the
  key, layer 2 to find the exit); main and oracle × 3 seeds, with a swap test per layer. **The
  criterion holds:** the oracle 3 of 3, main 2 of 3 (s1, s2), by retrieval with the predicted division
  of labour (the layer-1 swap followed in 0.998–1.000, the layer-2 swap unchanged in 0.999–1.000).
  Main s0 is stuck at 0.50, the key lost upstream of the block. A key check (no training): s0 merges
  K1–K3 and keeps K4 (3 + 1, not pairs), already in f, with the key embeddings distinct; main s2's
  layer-1 split encodes the key (K2 to `lock:`, the others to O).
- **Bounded latent reasoning, stage E4** (the revised state in the full context): E3 with the
  block attending over the whole prompt too (509 positions); main and oracle × 3 seeds. **The
  precondition fails:** the oracle passes 1 of 3 (s2), so main isn't read; main is at chance in 3 of 3.
  Five runs settle on copying the four lock exits without the key; in main the feedback head drops the
  keyed step and the key leaves o′ (untested reading: the full context brings back the
  candidates-without-the-key minimum that E2's open objective had removed).

```
extrap/data.py          the task: configs, batches, held-out sets, iteration counts
extrap/train_extrap.py  training of one run: python -m looped_lm.extrap.train_extrap
extrap/grid.py          the (d, n) grid of a run, and its report: python -m looped_lm.extrap.grid eval | report
extrap/audit.py         the shortcut audit of the data: python -m looped_lm.extrap.audit
extrap/edge_order.py    accuracy by listing order of the queried chain: python -m looped_lm.extrap.edge_order
extrap/walk_diag.py     decode identity per iteration, and the clock test: python -m looped_lm.extrap.walk_diag
extrap/cot.py           chain of thought: the path_sep loss, greedy decoding with a KV cache
extrap/cost.py          a looped walk against chain of thought, per query: python -m looped_lm.extrap.cost
extrap/frozen.py        frozen context: only the query positions iterate, and their handoff (latent, soft, hard)
extrap/soft_diag.py     soft-handoff runs read with the argmax handoff, and their soft distribution: python -m looped_lm.extrap.soft_diag
extrap/handoff_diag.py  hard-handoff runs: does the decode follow the handoff or the injection: python -m looped_lm.extrap.handoff_diag
extrap/branch_diag.py   branching-2 S-TF runs (snapped and oracle handoffs, attention, mass by category), stage A's chain of thought to d = 12: python -m looped_lm.extrap.branch_diag
extrap/halt_diag.py     halting by fixed point (b = 1 H, b = 2 snapped S), the path node in the snapped support: python -m looped_lm.extrap.halt_diag
extrap/alpha_sweep.py   single-fork S-TF: the blend handed over after the fork swept, three feedbacks after it; graded runs' prediction and trend: python -m looped_lm.extrap.alpha_sweep
extrap/offset_diag.py   single-fork S-TF: r_3 per sample over the sweep's alphas; monotonicity, the offset's stability, what explains it (linear and boosted trees), the reading; --interventions (swap, scale, restrict); --lookup (the lookup asymmetry, the position swap): python -m looped_lm.extrap.offset_diag
extrap/head_slots.py    fork-tree S runs: per head of the lookup layer, which candidate it commits to, the coverage by width; --verdict (heads as slots): python -m looped_lm.extrap.head_slots
extrap/walker.py        proposal runs (stage A of docs/Bounded_Latent_Reasoning_plan.md): per-hop accuracy, halting outcome, the gate (--eval_seed: a held-out set the checks never read): python -m looped_lm.extrap.walker
extrap/exclusion.py     stage B of docs/Bounded_Latent_Reasoning_plan.md (exclusion, test 1): the outer position, the feedback head, the gate and the pointer readout on a frozen walker; training, scoring, the report: python -m looped_lm.extrap.exclusion
extrap/retention_data.py stage C's graphs: the locked fork, the marked hop, the key, the mapping; stage D's (select=True): every dead-end step keyed, the cued step; stage E's (listing=True): the lock's listing order
extrap/retention.py     stage C of docs/Bounded_Latent_Reasoning_plan.md (retention, test 2): the precondition, the key in the record, the 4-way decision, the oracle and pooling arms; training, scoring and the report: python -m looped_lm.extrap.retention
extrap/selection.py     stage D (selection, test 3): every dead-end step keyed, the cue in the outcome entry, the main and pooling arms; training, scoring (the attention, the walker's own match) and the report: python -m looped_lm.extrap.selection
extrap/lock_use.py      stage E (using the fact, test 4): the lock as edge-isolated tokens after O, the two-layer block at D scoring the four exits, the main and oracle arms; --layers 1 (fallback (i)): one layer, its query from o′; --wf_init o_rms (the third attempt): W_f at o's scale, with probes for K on o′ and f at each check; --attn qknorm (the fourth attempt): logits 5·cos(q, k) in the block and the feedback head; training, scoring (the 24-mapping sweep, consistency, the attention by token, entropy, logit scale, accuracy per key) and the report: python -m looped_lm.extrap.lock_use
extrap/lock_mech.py     stage E's mechanism check (no training): the one-layer models' decision scored against every node name over the 24-mapping sweep, z-scores by node group against the absent nodes, the exact decomposition of each exit's score by attended position, and the readings (retrieval, elimination, hybrid, neither): python -m looped_lm.extrap.lock_mech
extrap/lock_expand.py   stage E4's diagnosis, context expansion (no training): E3 checkpoints in the full-context block with a nested random subset of the prompt attended (0 to 495 positions); per size the accuracy over the sweep, layer 1's mass on O, the swaps; the reading: python -m looped_lm.extrap.lock_expand
extrap/lock_split.py    stage E4's diagnosis, the gradient split: E4's and E3's oracles rerun to step 200; the loss split into -log P(any exit) and -log P(correct | any exit), each term's gradient on layer 1's logit for O; the reading: python -m looped_lm.extrap.lock_split
extrap/lock_keys.py     stage E3's key check (no training): K1–K4's cosine similarities, the confusion matrix of implied keys over the sweep, per-key probes on o′ and f with their confusion matrices, layer 1's attention on O and on lock: by key, and the readings (where the key merged; whether a layer-1 split encodes the key): python -m looped_lm.extrap.lock_keys
extrap/lock_open.py     stage E2 (an open-vocabulary objective): stage E's one-layer models trained with cross-entropy over all 2,048 node names, decoded over all of them (off-list a failure); the exit mass, accuracy within the four exits and over the vocabulary, the sweep with off-list predictions invalid, the mechanism's z-scores and decomposition at every check (every 100 steps to 2,000, every 500 after) and at the end, the report per attention type; --layers 2 --early_checks 10,25,50 (stage E3): the two-layer block at D, the probe on x₁, per-layer gradients at each check, the swap test with exact donors, the comparison with E2 (--baseline); --context full (stage E4): the block also over the prompt's iteration-1 states, layer 1's and layer 2's mass on the prompt and on the exits' tokens there, the feedback head's mass on the keyed step by key, the comparison with E3; --head_start 1 (stage E5): ln(508/13) added to layer 1's logit for O, faded from step 500 to 0 at 1,000, a step-0 check and the checks through 1,000 scored with and without it, the reading: python -m looped_lm.extrap.lock_open
extrap/hint_data.py     the hintable walker's pilot, the episodes: C1's requirement sample, the two-level tree in stage C's prompt shape, the types, the latents; the procedural walkers' retry tables and the enumerations of optimal policies
extrap/hint_pilot.py    the hintable walker's pilot: the frozen walker teacher-forced along the first path, C1's frozen merge (or the oracle), the second merge with two heads and null entries, the two hint projections over all names plus empty, the 49-pair objective; 8 head sets per (walker, seed); the score, the causal check, ablation, the learned policy, probes, the report: python -m looped_lm.extrap.hint_pilot
extrap/hint_forest.py   the hintable walker, steps 2 and 3, the data: forests in stage C's prompt shape (160 edges, 8 listed leaves, branching 2–3, depth up to 3), 4 starts × 4 hint variants per prompt, the hint table, the eligible-set rule, the reference variants, the query mask (each query sees the prompt and itself), the pilot's trees in the walker's format
extrap/hint_walker.py   the hintable walker, steps 2 and 3: the stage A walker with an empty hint token, trained on the eligible-set loss plus the consistency term (--cons_weight) and the commitment term (--commit_weight, the entropy over the eligible set), or continued from another run (--resume_from); the gate (valid walks, eligible choices per fork, stability) on held-out forests and the pilot's trees, how probability splits among eligible children, step 3's retry with hand-supplied hints, the report: python -m looped_lm.extrap.hint_walker
extrap/hint_margin.py   the hintable walker, steps 2 and 3, the margin check (no training; run at the end of each hint_walker job, or alone): stability binned by the reference variant's top share among eligible children, step 3's deterministic keep binned by the empty-hint walk's share at X, the fraction of flips below 0.7: python -m looped_lm.extrap.hint_margin
extrap/hint_pairs.py    the hintable walker, the 49 hint pairs (no training; run at the end of each hint_walker job, or alone): on the pilot's trees, the greedy retry for each (favorite, disfavorite) pair over empty, A, B, A1, A2, B1, B2; the fraction of failures some pair makes acceptable, the best fixed policy (one pair for match cases, one for mismatch), held out, the intended pairs; --restricted: the best fixed policies over {empty, A, A1} and {empty, A, A1, A2}, exactly, and the rule choosing step 4's walkers; --outcomes: each tree's path class under the 49 pairs (and 64 with an outside class); --signal: step 4's slopes and logit gradients for favoring A at step 0 and at the avoid-only state: python -m looped_lm.extrap.hint_pairs
extrap/hint_merge.py    does the shared merge keep A from the favorite: the staged probes along the second merge (--stages; A and A1 per kind, the RMS per kind); TwinHintHeads (a merge per slot); the clone from the pilot's step 10,000 with the continue replica (--mode clone); the 2 x 2 of {shared, independent} merge x {original, balanced} mix from the pilot's step 0 (--mode fresh); the criterion, the readings, the report: python -m looped_lm.extrap.hint_merge
extrap/hint_learned.py  step 4, learned named hints with the learned walker: the walker's first attempt relabels the pilot's trees; P_W per failure from its greedy retry under the 49 pairs (the harness mapping; 64 with an outside class, the two head sets without the mapping); a pool of the training stream's trees per walker (--mode pool); three replicates per walker; the checks with the plateau, check 1's quantities and the staged probes with A2; the criterion by the revised rule, the predictions, the report; --ceilings: the walker's ceilings with a perfect head; --diagnose: the favorite's class probabilities and the class-argmax decode on the final weights; --precheck: the favorite replaced, the learned disfavorite kept, expected scores: python -m looped_lm.extrap.hint_learned
extrap/hint_indep.py    step 4 with independent merges: the shared and independent main head sets and the independent controls on step 4's pools, walkers and replicates; the criterion on the expected success; the favorite's class probabilities, the staged probes per merge copy, the pre-check's rows at the end; the report with prediction 3's form from step 4's precheck.json; --fixed_mass: the best fixed mass on A on the final weights, the disfavorite kept: python -m looped_lm.extrap.hint_indep
extrap/hint_assign.py   the uniform walker's objective over its defaults: the uniform pilot repeated from step 0 (--source, the pilot's run) with 14 head sets per job, {shared, independent} x {oracle, C1} x {old, new objective} and the independent controls under the new one; the new objective the mean over the eight default assignments (hint_data.assignment_tables) of the log of the retry's success; the expected success, the slot ablations on it, both argmax decodes, each slot's class probabilities, the match, the staged probes per merge copy, the device's name; the bench with the job's estimate; the criterion, the predictions, the readings, the report; the feedback heads of the shared new-objective cells from result.json (--heads): python -m looped_lm.extrap.hint_assign
extrap/hint_stoch.py    step 5, the stochastic walker: the retry's choice at X randomized below a cutoff (the two most probable outputs, the runner-up handed over by a partial teacher); one pool job for the walkers (step 4's trees with the greedy and the forced walks, the leader's share, the check, score and calibration trees' tables, the reproduction check against step 4's pools, the pre-check and the choice of L and H: --mode pool, --precheck); one training job per walker and head seed, L and H together (J_old and J_new over the two tie tables, shared and independent merges, the controls, the greedy baselines); the cross-evaluation under greedy, L and H execution, the swap test, the criterion, the predictions, the readings, the report; a post-hoc check from the pools, no training (a best pair common to both tie outcomes, the rule policy at both maxima: --optimum): python -m looped_lm.extrap.hint_stoch
extrap/hint_own.py      step 6, the walker's own states: the record from the hintable walker's own greedy first walk (iterations 2-4 by role: h1 decodes A, h2 has E(A) as input, h3 E(A1)); one record job for the walkers (own.pt beside step 5's pool, the check against step 5's first walks and paths, the pre-check for both records and the gate: --mode record, --precheck; the revised gate and condition: --mode revise, --revised; the diagnostic and the decision rule: --mode diagnose, --diagnosed; A at h2: --mode diagnose_h2, --diagnosed_h2; the diagnostic on the training runs' final weights, the mass on A2 by the own walker's margin at A, the amendment's decision rule, the head-form probe for B at h1: --mode inspect, --inspected); one training job per walker and head seed (14 head sets: {stage A, own} x {shared, independent} x {oracle, C1} under J_new at H, the own record's controls); step 5's scores at H, the favorite's mass on A split by the coin, greedy execution reported; the criterion, the predictions, the readings, the report: python -m looped_lm.extrap.hint_own
extrap/hint_value.py    step 7, the walker's committed action in the first value: the handoff job (c1, the hintable walker's own handoff after the step that decodes A, captured at inject_input on step 5's pool, score and check trees; own_handoff.pt beside own.pt; the checks against the own record and the handoff's definition; cos(E_hw(A), E_A(A)); the head-form probe for A at c1 and c1 + e1, the gate: --mode handoff, --handoff_report); one training job per walker and head seed (4 head sets, independent merges, oracle, J_new at H: step 6's stage A cell as the reference, the own keys with the values h1 + e1, c1 + e1, c1 at entry 1); step 5's scores and swap test, the key-only and value-only flips, the coin splits; the reproduction of step 6 (and step 5), the criteria, the predictions, the readings, the report: python -m looped_lm.extrap.hint_value
extrap/hint_raw.py      step 8, does the feedback head need the committed action: step 7's training (hint_value.train) with three head sets (the own keys; values h1 + e1, c1, raw h1 at entry 1: V1, V3, V4); step 5's scores and swap test, the key-only flip, the coin splits, the value permutations on V3 and V4 (entry 1, then h2; derangements of the visited score trees, 5 seeded draws, the identity check); the paired differences, the reproduction of step 7, the criteria, predictions 1-5, the readings, the report: python -m looped_lm.extrap.hint_raw
extrap/hint_retained.py step 9, can the walker revise a choice using a retained requirement: step 7's training (hint_value.train) with four head sets (A·O, A·C1: the stage A record with the oracle's or C1's o'; V3·O, V3·C1: V3's keys and values with either); step 5's scores and swap test, the flips, the coin splits; diagnostic 1 (C1's readout on a single type: raw scores, one threshold from the check trees, the AUC and balanced accuracy on the score trees); diagnostic 2 (the requirement swaps: query and gate-plus-residual apart, with checks); Delta_A, Delta_V3, D and the parity row, the cost split, the criteria, the reproduction of steps 6 and 8, predictions 1-5, the report: python -m looped_lm.extrap.hint_retained
extrap/hint_committed.py step 10, what does the first key need: step 7's training (hint_value.train) with six head sets (V3, V5, V6 by the oracle's or C1's o'; entry 1's key h1 + e1, c1 + e1 or e1 alone; values (c1, h2, h3)); step 5's scores and swap test, the flips, the coin splits, step 9's requirement swaps; the permutation of the commitment in V5's key (the identity check; the drop in expected success, each slot's change on A); V6's normalized key; g_C1, g_O, E and V6 - V5 with the parity marks and readings, the three-way cost split, step 9's stage A cost, the criteria, the reproduction of step 9, predictions 1-6, the report: python -m looped_lm.extrap.hint_committed
extrap/hint_acquire.py step 11, can the walker acquire the observation after committing (evaluation only): the lookup job (per score tree one lookup prompt in the walkers' format, 8 disjoint chains, A > type(A) and B > type(B) real, both type assignments from one draw, a reshuffle; the prompt checks; the frozen hintable walker's lookups from A, from B and with the first handoff forced, stored as lookup.pt/lookup.json in the pool run: --mode lookup); the evaluation on step 10's saved V6·O and V6·C1 heads (the reproduction; entry 1's key supplied, decoded or continuous; the error breakdown and its bound; the confidence groups; the swap, the reshuffle, the placebo and its ceiling; section 1's value permutations with step 10's donors; the refusals); the criteria, predictions 1-6, the readings, the report: python -m looped_lm.extrap.hint_acquire
extrap/hint_favorite.py the uniform pilot's unused favorite: check 1 (no training) on the pilot's main head sets, per condition from the 49-pair table, the slope and logit gradient of favoring A, p_A × 2049 per kind, the disfavorite's probabilities, the probe for A on o'' split by match status; check 2, four head sets per seed continued from the pilot's step 10,000 ({C1, oracle} × {continue, reset}; the empty vector split by row, the reset favorite at its step-0 values with its own warmup), the criterion, the readings, the report; --attention: each feedback head's attention split by match status: python -m looped_lm.extrap.hint_favorite
slurm/extrap.sbatch
tests/looped_lm/test_extrap.py
```

## Task

The generator of `../dataset_generation` in `fixed` targets mode, with the direct answer (no
trace): `Q: x ?` is answered by the one target of the list `T: …` reachable from x.

| | pilot | main |
|---|---|---|
| D_train (deepest training depth) | 4 | 8 |
| curriculum stages (maximum depth) | 1, 2, 3, 4 | 1, 2, 4, 6, 8 |
| test depths | 1–12 | 1–24 |
| branching b | 1 | 1 |
| targets T | 8 (4 queried + 4 distractors) | 8 |
| queries per sample | 4, all in the loss; the metric is the first | 4 |
| edges E (every sample, train and test) | 128 | 256 |
| tokens per sample | 414 | 798 |
| node names | the full pool of 2,048 | 2,048 |

**Length doesn't depend on depth.** E is the same for every sample. A deeper sample spends more
of it on the 8 target chains (8 × 12 = 96 of 128 edges at the pilot's deepest test depth) and
less on padding, so every sample has the same length. The pool is the full 2,048 names, not the
512 of the plan: the training stream refuses a smaller pool (generator README §10).

**What makes the answer unpredictable without following edges:**
- **One shape per sample** (`uniform_shape`, a new generator option). Every component has the
  sample's depth d and branching b: the 4 queried chains, the 4 distractors and the target-less
  padding. Only the filler, which takes the remainder, is shorter, and it has no target.
  - Every target is therefore d hops from its root.
  - That removes the depth_match shortcut: mixed depths gave 0.68 against chance 0.12
    (generator README §15).
  - It also removes branching_root.
- **Random edge order:** the other orders have the proximity shortcut at short depths.
- **The audit**, run before any training on every training stage and every test depth (2,000
  samples per set): every heuristic at chance, none flagged.
  - Heuristics: recent, first_listed, in_degree, depth_match, branching_root, proximity,
    random, elimination, not_nearest, not_recent.
  - Flag threshold: Bonferroni over all tests, z > 3.42 (pilot) and 3.58 (main).
  - Largest z: +2.4 (pilot, 16 sets) and +2.8 (main, 29 sets).
  - Command: `python -m looped_lm.extrap.audit --preset pilot|main`.
- **The every-depth check:** a stage passes only when every depth up to its maximum is solved,
  not only the deepest one.
- **The metric is the first query.** Later queries can rule out the targets already answered
  (elimination: chance 1/(T − q)).
- **Self-loops on targets** are a fallback, not used. If they are ever added, they need a
  shortcut check of their own: the answer must not be "the target with a self-loop".

## What causal attention allows

Every position attends only to positions before it, so information flows only forward in
listing order.
- **Edges can't see the query.** The query comes after every edge, so no edge position knows
  which source is asked about.
- **Edges can't compose a chain.** An edge position can read only the edges listed before it.
  In random order, a chain's edges are rarely listed in sequence, so edge positions can't
  compose a chain in parallel. That rules out flood fill or pointer doubling across positions.
- **The walk happens after the edge list,** at positions that see every edge:
  - forward from x at the query's position (`?`);
  - or backward from each target at its position in the target list `T: t1 … t8`, which comes
    after the edges but before the queries, so that walk doesn't depend on the query either.
- **This tests a single-stream walk with a stationary step,** one or a few streams in parallel,
  each advancing by the same step at every iteration. It does not test parallel flood fill
  across positions.

**Prediction:** about one hop per iteration (n ≈ d), or two with the two core layers
(n ≈ d/2). n ≈ log2 d (pointer jumping) is unlikely here, for the reason above.

## Model

The looped LM of `../model`:
- embedding → prelude (1 layer) → core (2 layers) × n → coda (1 layer) → head;
- width 256, 4 heads × 64, SwiGLU 1,024, RoPE;
- **linear injection,** `s_{i+1} = core(W [s_i ; e])` with W = [I, I] / 2 at init. Additive
  injection accumulates copies of e with the iteration count, which would make the step
  non-stationary;
- 4.8 M parameters, 0.5 M of them the embedding of the 2,048 names.

What each part is for:
- **The prelude binds edges.** In `u > v`, v's position learns u, two tokens back. That depends
  only on the input, so it is done once.
- **One hop is then one attention step:** the current node, at the walking position, matches a
  bound source and reads its successor.
- **Two core layers leave slack.** The core can redo the binding if the prelude doesn't learn
  it, or take two hops per iteration.
- **n_loops in the saved config** is the largest training count (2 D_train). It sets only the
  initialization scale; each call sets its own count.

Model changes behind this:
- `forward(tokens, n_loops=n)`: the iteration count per call;
- `grad_last=k`: truncated backpropagation through the last k iterations;
- `readout_states(tokens, n_max, fn)`: the coda and final norm after every iteration, so the
  whole n axis comes from one pass.

## Training

- **Curriculum.** In a stage of maximum depth D_s, each sample's depth is uniform over
  1 … D_s.
  - **The check,** every 500 steps of the stage: first-query accuracy on 1,000 held-out samples
    of every depth 1 … D_s, at every training count of the stage.
  - **A stage passes** when the lowest of these is ≥ 0.9.
  - **A stage fails the run** if it hasn't passed after **30,000 steps**. p-hop runs had
    39k-step flat stretches before progress, and a false "not learnable" is the costly mistake.
  - Each stage has its own data stream.
  - **Every check also records first-query accuracy at every readout count n = 1 … 2 D_s,**
    not only at the trained counts. It goes to `check/acc` in `metrics.jsonl` and is printed
    in the job's log, one line per depth. If a stage stalls, this tells the two failures
    apart, and each points to its own fallback (the decision stays with you; nothing is
    applied automatically):
    - **the lookup hasn't formed** (n = 1 at chance): starting from pretrained weights;
    - **holding breaks it** (n = 1 up, n = 2 down): self-loops on targets.
- **Iteration count per step:** uniform over D_s … 2 D_s. A pure function of (seed, step), so a
  resumed run draws the same counts.
  - Every depth of the stage is reachable at one hop per iteration even at the smallest count.
  - The larger counts train the model to hold its answer once it reaches a target, which has
    no outgoing edge.
- **Loss:** cross-entropy of every query's answer, read once, after the last iteration.
- **Backpropagation: full** (`--bptt full`). At these sizes it is affordable, and it gives the
  exact gradient, so a failure can't be blamed on the gradient approximation.
  - `--bptt truncated:k` backpropagates through the last k iterations only.
  - Keep it for when memory or time becomes the limit (for example D_train = 16).
- **Optimizer:** AdamW, lr 3e-4, warm-up of 1,000 steps then constant, betas (0.9, 0.95),
  weight decay 0.1 on the matrices (not the embedding, norms or W), gradient clipping 1.0.
  bf16 autocast.
- **Compilation** per block: the iteration count varies from step to step, the blocks don't.
- **Batch** 128 (pilot, 53k tokens) or 64 (main, 51k tokens).
- **Run length:** the run ends when the last stage passes (status `completed`) or a stage fails
  (`failed`).
  - Caps: 4 × 30k = 120k steps for the pilot, 5 × 30k = 150k for the main runs.

Files in the run directory:
- `config.json`;
- `metrics.jsonl`: training rows every 100 steps; check rows with the accuracy per depth and
  count;
- `ckpt_latest.pt`: resumed when the run is started again;
- `ckpt_stage<k>.pt`: the weights when stage k passed;
- at the end, `result.json` (status, the stage log) and `grid.json`.

## Evaluation

**The grid.** One fixed held-out set per depth, 1,000 samples (split `eval`, seed 12345,
stream = d). The model runs once to the largest count, with the coda and head applied after
every iteration.
- Pilot: d = 1–12 × n = 1–32. Main: d = 1–24 × n = 1–64 (4 × the largest training count).
- It runs at the end of training, and on any checkpoint with
  `grid eval RUN_DIR --ckpt latest|stage<k>`.

**`grid report RUN_DIR …`** gives, per d:
- where the solved region starts: n_start, the smallest n with first-query accuracy ≥ 0.9;
- whether it stays solved: every larger n at ≥ 0.9; if not, the first n where it drops and the
  lowest accuracy after the start;
- the slope of n_start against d, in three ranges:
  - d ≤ D_train;
  - D_train < d ≤ 2 D_train: deeper than trained, but n_start still inside the trained counts
    if one hop per iteration;
  - d > 2 D_train: beyond the trained counts as well.

How to read the slope: about 1 is one hop per iteration, about 1/2 two, and n_start growing
like log2 d would be pointer jumping. `--cells` prints the whole grid.

**The current-node grid** (from pilot 4 on; every check and grid records it, whatever the loss):
for each (d, k), the fraction of first queries whose decoded node after iteration k is a_{k−1} of
their path (k = 1: the source x; k ≥ d + 1: the target). `walk through k` in the report is the
last k up to which it stays ≥ 0.9, so for d beyond D_train it gives the hop where the walk breaks.

**Caveat:** reading the answer at n below a stage's smallest count (D_s) was never trained. So
n_start at small d, below the last stage's counts, is a probe, not a trained behaviour.

## Cost

These are estimates, not measurements: the looped_lm throughput (about 11 ms per layer at 70k
tokens, compiled) scaled to the token counts and the mean effective depth.

| | step (last stage) | cap per run | 3 seeds, at the cap |
|---|---|---|---|
| pilot (mean n = 6, effective depth 14) | about 130 ms | 120k steps, ≤ 4.3 h | ≤ 13 GPU-h, likely 4–6 |
| main (mean n = 12, effective depth 26) | about 210 ms | 150k steps, ≤ 8.8 h | ≤ 26 GPU-h |

- Earlier stages are cheaper (fewer iterations).
- A run that passes its stages early ends early.
- The checks and the grid add minutes.
- `--bench_steps 200` measures the last stage's step time without writing anything.
- The fixed-n ablation comes only if the result is positive: about the main's cost again.
- **Measured (L40S):** 92 ms per step at the pilot's last stage (`--bench_steps 200`), against
  the 130 ms estimated; about 38 ms per step in stage 1 (30,000 steps in about 19 minutes,
  checks included).
- **Measured, pilot 3 settings** (mask, self-loops, n_offset 1, counts 5–9 in the last stage):
  111 ms per step (`--bench_steps 200`, and the same in seed 2's stage 4). The longer counts
  alone (mean effective depth 16 instead of 14) predict about 105 ms, so the mask costs about 5%.
  Stage 3 took 84–98 ms per step; each run took 1–1.5 h.
- **Measured, pilot 4 settings** (pilot 3's plus the per-iteration readout): 161 ms per step in
  the last stage (`--bench_steps 200`; 162 ms in the runs), against the 150 ms estimated;
  118–140 ms in stage 3.

**Pilot criterion:** at least 2 of 3 seeds pass every stage up to depth 4.

## Pilot 1: from scratch (failed)

Runs `pilot_s0` … `pilot_s2`, the settings above.
- **Result:** the depth-1 lookup was not learned in 30,000 steps in any of the 3 seeds, so every
  run failed at stage 1.
  - The per-n readout stayed at chance at n = 1 (0.11–0.15; chance 1/8), and n = 2 was the same.
  - The training loss was stuck just above ln 8 = 2.08 (2.30 at step 30,000).
- **Consistent with the earlier graph runs,** which all started from phase 1 (induction
  pretraining) weights (`../README.md`, two-phase diagnostic).

## Pilot 2: from phase 1 weights

**Phase 1:** the induction pretraining of the earlier graph work, the pipeline's `p1` stage
(`../README.md`, Pipeline), on this experiment's model.
- **Data:** `induction_long.json`, copying in the graph task's vocabulary, 100–1,600 tokens per
  batch.
- **Settings:** batch 64, lr 3e-4 constant after 1,000 warm-up steps, compiled.
- **End:** 2,000 steps after supervised-token accuracy has been above 0.95 for 3 consecutive
  logs. The cap is 15,000 steps; a run that reaches it without that fails (exit status 6).
- **The model:** prelude 1, core 2, coda 1, linear injection, MLP 1,024.
- **The loop at n ∈ {1, 2},** as in stage 1. `train.py --n_loops_min 1 --n_loops_max 2` draws
  each step's count from (seed, step). The end criterion then reads the training accuracy over
  both counts.
- **The task fits a random count as it is.** It is per-position next-token prediction, which
  any count can be trained on.

**The pilot** then reruns from the phase 1 checkpoint of the same seed
(`--init_from …/ckpt_latest.pt`: the model weights only, with a fresh optimizer, warm-up and
data). Everything else is unchanged. The model configs must match except in `n_loops`, which
only sets the initialization scale.

**Fallbacks not taken,** each a separate decision:
- T = 4;
- self-loops on targets, with the extra shortcut check;
- a 2-layer prelude.

**Phase 1 result:** all 3 seeds ended completed. Supervised-token accuracy was above 0.95 from
steps 3,400–3,650; the runs ended at 5,500–5,750 (about 8 minutes each), at 0.987–0.991.

**Pilot 2 result** (runs `pilot_p1_s0` … `pilot_p1_s2`): all 3 failed.

| seed | stages passed (end step) | failed at | last check | steps |
|---|---|---|---|---|
| 0 | d 1 (500), 2 (21,000), 3 (23,000) | stage 4, d = 4 | 0.50 | 53,000 |
| 1 | d 1 (500), 2 (25,500), 3 (52,500) | stage 4, d = 4 | 0.82 | 82,500 |
| 2 | d 1 (1,000) | stage 2, d = 2 | 0.52 | 31,000 |

- **The n = d cell.** At the last check, first-query accuracy at the stage's maximum depth d by
  n = d, d + 1, …, 2d:
  - seed 0 (d = 4): 0.50, then 0.97–0.98;
  - seed 2 (d = 2): 0.52, then 0.99;
  - seed 1 (d = 4): 0.82, 0.83, 0.83, 0.83, 0.82.
  - Seed 0's n = 4 cell stayed at 0.43–0.52 through the 30,000 steps of stage 4. Depth 1 at
    n = 1 (no longer trained after stage 1) ended at 0.02–0.04.
- **Plateaus at about 0.5.** In every stage after the first, the stage's maximum depth sat
  at about 0.5 at every trained n for 5,000–25,000 steps before rising. Examples: seed 0, d = 2
  at 0.49–0.53 from step 5,000 to 10,000; seed 1, d = 3 at 0.54–0.57 from 25,500 to 50,000. After
  the rise, the n = d cell stayed at about 0.5 in seeds 0 and 2.
- **Holding.** In the grid (n up to 32), the last n with accuracy ≥ 0.9 at the solved trained
  depths is n = 11–13 (seed 0, trained up to n = 8), 10–14 (seed 1, up to 8) and 6–7 (seed 2,
  up to 4). Accuracy then falls to ≤ 0.02, not to chance (1/8), from n = 19–23, 20–30 and 12–13.
- **No depth extrapolation.** Best accuracy over n at the first depth beyond the deepest trained
  one: 0.65 (seed 0, d = 5), 0.30 (seed 1, d = 5), 0.32 (seed 2, d = 3). One depth further and
  beyond, at most 0.17 (chance 0.125).
- Final training loss 0.18, 0.22, 0.32.

## Edge-order diagnostic on pilot 2

`edge_order.py` on each run's last checkpoint, at its last stage's depth d (4, 4, 2), 4,000
held-out samples. "In order" means the chain's edge e_k is listed before e_{k+1}; pair k is
(e_k, e_{k+1}), and pair d − 1 ends at the target.
- **Seeds 0 and 2: at n = d, the last pair alone decides.** First-query accuracy x 100:

  | seed | d | last pair reversed | last pair in order | n = d + 1, every split |
  |---|---|---|---|---|
  | 0 | 4 | 91 | 10 | 95–98 |
  | 2 | 2 | 97 | 13 | 98–100 |

  - In seed 0 the other pairs don't matter: the four patterns ending in a reversed pair score
    90–92, the four ending in order 9–11.
- **The direction is the opposite of the hypothesis** (which predicted that an edge seeing its
  predecessor helps). The model uses the last pair when it is reversed: e_{d−1} is listed after
  e_d, sees its successor and joins the last two hops before the walk. Without that, d hops
  take d + 1 iterations. It is the same mechanism, causal visibility between adjacent edges,
  in the other direction.
- **Seed 1 (d = 4) depends on a reversed pair among the last two,** and more iterations don't
  help: 82 at n = 4, 82–83 at every n from 5 to 8.
  - By pattern of pairs 1–3: `-++` 10, `+++` 8, every other pattern 94–98.
  - 529 of 4,000 samples are unsolved at every n = 1 … 8; 492 of them are `-++` or `+++` (72%
    and 80% of those patterns). Every other pattern has at most 2% unsolved.
- **Decision:** pilot 3 trains with the edge-isolation mask, which blocks this in both
  directions.

## Pilot 3: edge-isolation mask, self-loops, n_offset 1 (failed)

From the same phase 1 weights, in random edge order, with these changes to pilot 2:
- **Counts D_s + 1 … 2 D_s + 1** (`--n_offset 1`), for training and for the stage check (stage 1:
  n ∈ {2, 3}; stage 4: 5 … 9). The model's `n_loops` (initialization scale only) is 9.
- **A self-loop `t > t` on each of the 8 targets** (`--self_loops true`, the generator's
  `target_self_loops`). They count in E = 128, so the padding has 8 edges fewer and the length is
  still 414. The edge budget then holds depths up to 15 (was 16); the test depths are 1–12 as
  before.
- **The edge-isolation mask** (`--edge_isolation true`), decided by the edge-order diagnostic
  above. Every attention layer (prelude, core
  at every iteration, coda) lets a position of the edge list attend only to BOS and the earlier
  tokens of its own edge. The target list and the queries keep causal attention to everything
  before them, and the self-loops are edges like any other.
  - **Why a mask, not an edge order:** under causal attention the later-listed of two adjacent
    edges always sees the earlier one. Reverse order doesn't remove that: it makes it systematic
    forward (the root edge sees its whole chain). Only a mask does.
  - **What survives:** the binding of u to v inside an edge (its v position sees u), so one
    lookup at the query still works. Nothing is composed across edges, at any iteration.
  - **The same mask** is used by the stage check, the grid and the edge-order diagnostic (read
    from the run's config). It is the mask of `../diagnostics/edge_isolation.py`, mode `edges`.

**Audit** (2,000 samples per set, 16 sets, 12 heuristics with the new `self_loop` and
`loop_proximity`; flag above z = 3.47). The audit reads the tokens, so the mask doesn't change it.
- **random order:** nothing flagged, largest z +2.2. `self_loop` and `loop_proximity` at
  0.116–0.131.

**Pilot 3 result** (runs `pilot3_s0` … `pilot3_s2`): all 3 failed.

| seed | stages passed (end step) | failed at | last check | steps |
|---|---|---|---|---|
| 0 | d 1 (500), 2 (17,500) | stage 3, d = 3 | 0.11 | 47,500 |
| 1 | d 1 (500), 2 (5,500) | stage 3, d = 3 | 0.11 | 35,500 |
| 2 | d 1 (500), 2 (12,500), 3 (17,500) | stage 4, d = 4 | 0.11 | 47,500 |

- **Plateaus at chance.** In stage 2, depth 2 stayed at 0.11–0.13 at every n for 5,000 (seed 1),
  12,000 (seed 2) and 17,000 steps (seed 0), then rose to ≥ 0.92 within one check interval. In
  stage 3, depth 3 stayed at 0.09–0.13 at every n for the whole 30,000 steps in seeds 0 and 1
  (training loss flat at about 1.0), with depths 1 and 2 at 0.98–1.00.
- **No n = d cell.** A solved depth was solved from n = d + 1, the stage's smallest count.
- **Seed 2, stage 4: unstable.** Training loss between 0.57 and 3.7; the checks swung with it.
  - At step 30,000, every depth from n = 5: depth 4 at 0.82–0.83 at every count (the stage's
    best check).
  - At steps 32,500 and 46,500, depth d from n ≈ d + 3 (d 1 from 4–5, d 2 from 5–6, d 3 from 6,
    d 4 from 7), at chance below.
  - At the end, depths 1–3 at 0.79, 0.38, 0.12 (best n).
- **Holding.** Last n with accuracy ≥ 0.9: seed 0, n = 24 (d 1) and 23 (d 2), trained up to n = 7;
  at n = 36, 0.27 and 0.19. Seed 1: n = 11 and 9; 0.04 and 0.03 at n = 36. Seed 2 has no depth at
  ≥ 0.9 at the end, and is at about 0 from n ≈ 30.
- **No depth extrapolation.** Best accuracy over n at every depth not solved: 0.12–0.18 (chance
  0.125), except seed 2's depth 3 (0.30).

**Reverse order, a later separate experiment** (not part of pilot 3): each chain's edges listed
after their successors, the chains randomly interleaved (`--edge_order reverse`, the self-loops
placed among the chains like any other edge). The root edge can then see its whole chain and
jump to the chain's end, which predicts about log d iterations. The audit with self-loops flags
`proximity` at d = 2 (0.188, z +17.1) and in the training stages that contain d = 2 (0.182,
0.163, 0.154 for stages 2–4); at chance from d = 3 on (largest z +1.9), everything else at chance
(largest z +2.5).

## Pilot 4: per-iteration supervision (1 of 3 seeds passed)

Pilot 3 with one change (mask, self-loops, n_offset 1, phase 1 weights and curriculum kept):
**a loss after every iteration** (`--walk_supervision true`).
- **The target after iteration k** is the current node on each query's path, k − 1 hops from x:
  iteration 1 → x, iteration 2 → a_1, …, iteration d + 1 onward → the target, held by its
  self-loop. It is read at every query's `?` through the same coda and head as the answer.
- **Loss:** ½ the final answer's + ½ the mean of the n per-iteration losses, equal weights
  (`--walk_weight 0.5`). The final iteration's target is the answer, so the answer weighs
  ½ + ½ / n.
- **Share of the walk terms on nodes before the target** (k ≤ d): about 39% in stage 2 (d 1–2,
  n 3–5) and 37% in stage 4 (d 1–4, n 5–9); the rest is the target, mostly held. So about 19%
  of the loss is on the path's intermediate nodes (x included, readable from the token before
  `?`).
- **Settings it needs** (refused otherwise): n_offset ≥ 1 (at n = d the answer would be the
  target and iteration d's node a_{d−1}); full backpropagation; branching 1 (the path is then the
  only walk from x).
- **Unchanged:** the stage check (the final answer at the training counts) and the grid; both now
  also record the current-node accuracy (Evaluation).

**Predictions, stated before running:**
- **A long plateau** is the newest depth at chance at every trained n for ≥ 2,000 steps
  (4 checks). Pilot 3's shortest was 5,000 steps, so a 5,000-step threshold couldn't separate the
  cases.
- **If a stable state format is what's missing:**
  - no long plateau, and each of stages 2–4 passes within 5,000 steps of entering it;
  - **d = 5–8** (beyond the trained depth, within the trained counts: stage 4 trains n up to 9):
    a complete walk, `walk through k` ≥ d + 1 at ≥ 0.9, for every d ≤ 8. One hop past the
    trained depth (k = 5) is too weak to count.
  - **d = 9–12** (beyond the trained counts too): `walk through k` reported as it is, no
    prediction.
- **If long plateaus persist,** the format isn't the cause.

**Cost:** the coda runs after every iteration, so a step of mean count n̄ has 1 + 3 n̄ layers
instead of 2 + 2 n̄. From the pilot 3 measurements: about 150 ms per step in stage 4 (n̄ = 7,
22 layers instead of 16), 115–130 ms in stage 3. At the 30,000-step limit in every stage, about
3.6 h per run plus checks and grid; pilot 3's runs took 1–1.5 h. The bench measures it (and the
memory: full backpropagation now keeps n coda activations).

**Pilot 4 result** (runs `pilot4_s0` … `pilot4_s2`): seed 1 completed, seeds 0 and 2 failed. The
pilot criterion (2 of 3 seeds) is not met.

| seed | stages passed (steps after entering the stage) | result | steps |
|---|---|---|---|
| 0 | d 1 (500), 2 (16,500) | failed at stage 3, d = 3, last check 0.10 | 47,000 |
| 1 | d 1 (500), 2 (3,500), 3 (4,500), 4 (10,000) | completed | 18,500 |
| 2 | d 1 (500), 2 (4,000), 3 (4,000) | failed at stage 4, d = 4, last check 0.10 | 38,500 |

- **Against the predictions** (chance here: below 0.20 at every trained n):
  - **Long plateaus:** the newest depth at chance in stage 2 for 15,500 steps (seed 0, checks
    1,000–16,500), 2,000 (seed 1, checks 1,000–3,000) and 2,500 (seed 2, checks 1,000–3,500);
    in stage 3, seed 0 for the whole 29,500 steps. None in seeds 1 and 2 after stage 2.
  - **Stages passed within 5,000 steps of entering:** seed 1 stages 2 and 3 (stage 4: 10,000);
    seed 2 stage 3 (stage 2: 4,000, after the plateau; stage 4 not passed); seed 0 none.
  - **d = 5–8, complete walk:** no. `walk through k` is 4 at every d ≥ 5 (seeds 1 and 2) and 3
    at every d ≥ 3 (seed 0).
  - **d = 9–12:** `walk through k` 4 (seeds 1 and 2), 3 (seed 0).
- **Seed 0, the third hop.** At every d ≥ 3, x, a_1, a_2 decoded at 100% after iterations 1–3;
  after iteration 4 and later, 0 (d ≥ 4, an intermediate node expected) or chance (d = 3, the
  target), through the 30,000 steps of stage 3.
- **Seed 2, the fourth hop.** At d = 4 the target is decoded at 10% after iteration 5 and 97%
  after iteration 6. Depth 4 at n = 5 stayed at 0.09–0.11 through the 30,000 steps of stage 4,
  with n = 6–9 at 0.95–0.98 at the end; that cell failed the stage. Beyond: d = 5 first solved at
  n = 8 (best 0.80), d = 6 at n ≈ 10–12 (best 0.38), d ≥ 7 near chance.
- **Seed 1.** Depth d ≤ 4 solved from n = d + 1. For d ≥ 5, a_4 decoded after iteration 5
  (75–81%), a_5 after iteration 6 at 0–2%. The answer first appears at n = 2d − 3:

  | d | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
  |---|---|---|---|---|---|---|---|---|
  | answer first at n | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 |
  | best accuracy | 0.85 | 0.77 | 0.69 | 0.62 | 0.54 | 0.46 | 0.43 | 0.35 |

  At step 18,000 every depth fell to 0.15–0.21 (training loss 1.92) and was back at the next
  check.
- **Holding:** seed 1, d 1 ≥ 0.9 through n = 18, 0.77 at n = 36; seed 0 about 0.12 by n ≈ 25;
  seed 2 about 0.02 at n = 36.
- **What the grid doesn't show:** where the current-node accuracy is 0, which node is decoded
  instead.

**Diagnostics on the pilot 4 checkpoints** (`walk_diag.py`, no training; result below):
- **Decode identity.** For each (d, k), d = 1–12 and k = 1–32, on the grid's held-out sets: the
  node decoded at the first query's `?`, as the expected a_{k−1} (a_d from k = d + 1 on), the
  source x, a node of the path behind it (lag 1, lag 2+) or ahead of it, another target, a node
  off the path, or a non-node token; with the offsets j − e of the path decodes. To read: seed 1
  at d ≥ 5, seed 2 at d = 4, seed 0 at k = 4.
- **Clock test,** at the first query's `?`:
  - the RMS of the state s_k (the core's output, before the coda) for k = 1–32 per depth, and its
    relative change ||s_k − s_{k−1}|| / ||s_{k−1}||;
  - a linear probe for k on s_k at holding iterations only, d = 1 and k = 3–9 (the same task
    content at every k), trained on 2,000 samples and tested on 1,000 others (chance 1/7); the
    same probe on the RMS alone.
  - High accuracy means the state carries an iteration counter the shared step could condition
    on. A state that still moves from one iteration to the next carries k whatever the step does
    with it (a tiny barely trained model in the tests reaches 0.76), so the relative change is
    read with it.

**walk_diag result** (last checkpoints: seed 0 step 47,000, seed 1 18,500, seed 2 38,500; 1,000
samples per depth; percentages of samples, at the first query's `?`):
- **Seed 0, from iteration 4.** At every d ≥ 3, x, a_1, a_2 at 100% after iterations 1–3. From
  iteration 4 on, the decode is a node of the target list: another target 83–89%, the true target
  10–15% (about 1/8), flat through k = 2d + 4; a_3 is never decoded. RMS and relative change
  are the same at every d.
- **Seed 2, the fourth hop.** At d = 4: a_3 97% after iteration 4; after iteration 5, the target
  10%, a_3 7%, another target 75%, off the path 9%; after iteration 6, the target 97%. At d ≥ 5:
  after iteration 5 another target 70–75% and the true target 10–12%; a_4 61–65% after
  iteration 6 and 47–50% after iteration 7; a_5 at most 9% at any k. After that a target at about
  10% for d ≥ 7; d = 5 reaches 75–81% (k = 8–11, a_5 being the target) and d = 6 38% (k = 12).
- **Seed 1, beyond hop 4.** Hops 1–4 one per iteration (a_1 98%, a_2 95%, a_3 93%, a_4
  76–81%). After iteration 6, a_4 again (77–81%). From there one hop per two iterations; at
  d = 12, the node decoded at the even iterations:

  | k | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 21 | 23–28 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | node | a_4 | a_5 | a_6 | a_7 | a_8 | a_9 | a_10 | a_11 | a_12 | a_12 |
  | % | 80 | 51 | 34 | 22 | 16 | 12 | 8.5 | 6.7 | 24 | 34 |

  - At the odd iterations in between, the decode is mostly another target or a node off the
    path (k = 11: 44% and 37%); a non-path token is never decoded (0% at every cell, all seeds).
  - Each slow hop keeps 65–80% of the samples of the previous one. The answer first appears at
    n = 2d − 3, as in the grid.
  - The last step, to the target at k = 21, reaches 24%, more than the 6.7% decoded as a_11 at
    k = 20.
- **Clock probe** (d = 1, k = 3–9, chance 0.143), test accuracy:

  | seed | state | RMS alone |
  |---|---|---|
  | 0 | 0.929 | 0.386 |
  | 1 | 0.992 | 0.217 |
  | 2 | 1.000 | 0.218 |

  - Seed 1's errors are k ↔ k ± 2 (6 ↔ 8, 7 ↔ 9), and its RMS alternates with period 2 (1.32,
    1.33, 1.27, 1.28, 1.24, … from k = 7). Seed 0's errors are between adjacent k and grow with k.
  - **Caveat:** no state is at a fixed point while holding at d = 1, k = 3–9. The relative change
    per iteration goes from 1.16 to 0.19 (seed 0) and 0.79 to 0.29 (seed 1), and stays at about
    1.0–1.1 (seed 2). A state that still moves makes k readable whatever the step does with it
    (0.76 for the barely trained model in the tests), and seed 0, which never learned hop 3,
    reaches 0.93. The probe shows that k is readable, not that the shared step uses it. The
    baseline on untrained weights and a causal swap of states were not run.
- **Relative change by depth:**
  - **Seed 1:** about 0.9–1.0 per iteration up to k = 2d, then 0.54–0.57 at k = 2d + 1, at every
    d = 2–12. That includes the trained depths 2–4, where the decode is right from k = d + 1.
  - **Seed 2:** 0.73–1.32 at every k ≥ 3 and every d, never settling. The RMS grows from about 1.35 to 2.5
    after k ≈ 14 at every d, including d = 1. Holding degrades slowly (d = 4: 97% at k = 6, 91% at
    k = 12).
  - **Seed 0:** 0.17–0.23 after k = 5.

## Pilot 5: a 4-layer core (1 of 3 seeds passed; track closed)

The last training run of this track. Pilot 4 with one change: **a 4-layer core** (prelude 1,
core 4, coda 1; `--core_layers 4`) instead of 2. Kept: the mask, self-loops, n_offset 1, the
walk supervision, the curriculum and the checks.
- **Phase 1 first,** on the new shape, with the same recipe (Pilot 2), into
  `checkpoints/looped_lm/extrap_p1c4_s<seed>`. Pilot 5 starts from the same seed's checkpoint.
  `--init_from` refuses a checkpoint of another shape.
- **Why.** In seed 1, the general step takes two iterations of the 2-layer core per hop. The
  iteration in between decodes no node of the path. Training asks for one hop per iteration,
  which pushes the model to iteration-specific shortcuts (hops 1–4). With 4 layers per
  iteration, the general step can meet that demand.
- **Considered and dropped:** normalizing the state at iteration boundaries. The probe on the RMS
  alone is far below the state's (0.22–0.39 against 0.93–1.00; chance 0.14), so the norm isn't
  the main carrier.
- **Also changes with it:** the parameter count, 4.85 M → 6.95 M. Pilot 5 adds both depth per
  iteration and parameters, and doesn't separate the two.
- **If pilot 5 is positive, the control for that confound** is a 4-layer core with weights tied
  in pairs: the same 2-layer block applied twice per iteration. It has pilot 4's parameters and
  pilot 5's depth per iteration. It is not planned unless pilot 5 is positive.

**Predictions, stated before running:**
- **In at least 2 of 3 seeds:** stages 2–4 each pass within 5,000 steps of entering them, with no
  long plateau (the newest depth at chance at every trained n for ≥ 2,000 steps, as in pilot 4).
  The walks are complete (`walk through k` ≥ d + 1 at ≥ 0.9) for every d ≤ 8.
- **d = 9–12:** reported as it is.
- **If not met,** no further runs in this track.

**Cost** (estimates, scaled from pilot 4's measurements, 7.3 ms per layer per step):
- A step runs 1 + 5 n̄ layers (prelude, core × 4, coda after every iteration) instead of
  1 + 3 n̄.
  - Stage 4 (n̄ = 7): 36 layers instead of 22, about 260 ms per step.
  - Stage 3: 190–230 ms; stage 2 about 150 ms; stage 1 about 100 ms.
- **At the 30,000-step limit in every stage:** about 6 h per run, plus checks and the grid.
- **If the predictions hold:** about 16,000 steps, about 1 h per run.
- **Memory:** activations about 1.6 × pilot 4's (full backpropagation). The bench shows whether
  it fits; it reports the step time, not the memory.
- **Phase 1:** about 1.6 × the layers of the 2-layer phase 1 (which ended in about 8 minutes). The
  cap of 15,000 steps is about 35 minutes.

**Phase 1 result** (`extrap_p1c4_s0` … `s2`, all on A100): all 3 completed. Accuracy was above
0.95 from steps 4,850, 4,500 and 3,550 (the 2-layer phase 1: 3,400–3,650). The runs ended at
6,950, 6,600 and 5,650, in 9–12 minutes each.

**Pilot 5 result** (runs `pilot5_s0` … `pilot5_s2`): seed 1 completed, seeds 0 and 2 failed at
stage 2. The predictions are not met.

| seed | GPU | stages passed (steps after entering the stage) | result | steps |
|---|---|---|---|---|
| 0 | L40S | d 1 (500) | failed at stage 2, d = 2, last check 0.12 | 30,500 |
| 1 | L40S | d 1 (500), 2 (7,500), 3 (1,500), 4 (23,500) | completed | 33,000 |
| 2 | A100 | d 1 (500) | failed at stage 2, d = 2, last check 0.09 | 30,500 |

- **Against the predictions** (chance: below 0.20 at every trained n):
  - **Long plateaus:**
    - In stage 2, the newest depth was at chance for the whole 30,000 steps in seeds 0 and 2.
      Seed 0 was at 0.00 at checks 1,000–4,500, then 0.10–0.13. Seed 1 was at chance for 6,500
      steps (checks 1,000–7,500).
    - In stage 4, seed 1 was at chance for 22,000 steps: d = 4 at 0.10–0.15 at checks
      10,000–31,500, then 0.79, 0.88 and 0.92 at 32,000–33,000.
  - **Stages passed within 5,000 steps of entering:** only seed 1's stage 3 (1,500).
  - **d = 5–8, complete walk:** no. `walk through k` is 2 at every d ≥ 2 in seeds 0 and 2 (a_2
    is never decoded), and 4 at every d ≥ 5 in seed 1.
  - **d = 9–12:** `walk through k` 2 (seeds 0 and 2), 4 (seed 1); best accuracy at most 0.15.
- **Seed 1 beyond the trained depth:**
  - At d = 5–8, a_4 is decoded after iteration 5 in 68–72% of samples, and a_5 after
    iteration 6 in 0–2%.
  - Best answer accuracy over n:

    | d | 5 | 6 | 7 | 8 |
    |---|---|---|---|---|
    | best | 0.79 (n = 11) | 0.42 (n = 13) | 0.17 | 0.14 |

    The answer at d = 5 is first ≥ 0.4 at n = 8 (0.46).
- **Holding:**
  - Seed 1, d = 1–4: ≥ 0.9 from n = d + 1 up to n = 11–13, then down to 0.10–0.14 at n = 32.
  - Seed 0, d = 1: up to n = 10, then down to 0.14.
  - Seed 2, d = 1: up to n = 7, then down to 0.05.
- **Final training loss** (total, final answer, walk): 0.34, 0.46, 0.22 (seed 0); 0.12, 0.13,
  0.10 (seed 1); 1.00, 1.36, 0.65 (seed 2).
- **Measured step time** (median per stage):
  - L40S: 147 ms in stage 2, 199 ms in stage 3, 250 ms in stage 4.
  - A100: 119 ms in stage 2 (seed 2); 200 ms in stage 4 (`--bench_steps 200`).
  - Each run took 1.0–2.1 h.

**The track is closed** by the stopping rule stated with the predictions: no further runs. The
tied-weights control above is left unplanned, since pilot 5 was not positive.

## Cost: a looped walk against chain of thought (stage A)

Inside the trained range only (depths 1–4, no extrapolation): what each side spends per query at
equal accuracy (both ≥ 0.9 at every depth). Stage A trains no new latent model.

**Latent side:** two existing runs, read at their last checkpoints.
- **Main: `pilot_p1_s0`** (pilot 2 seed 0: no mask, no self-loops, phase 1 weights; step 53,000).
  - It failed its check only on the n = d cell of depth 4.
  - Its grid: n_start per depth 2, 4, 3, 5. Depth 2 is 0.76–0.77 at n = 2–3, and depth 3 is
    solved at n = d = 3 (0.94: the adjacent-edge shortcut).
  - At n = 5: 1.00, 0.99, 0.97, 0.97.
- **Second point: `pilot4_s1`** (mask, self-loops, walk supervision; completed).
  - n_start d + 1.
  - At n = 5: 0.98, 0.96, 0.94, 0.91.
  - It is read on its own held-out sets, which have self-loops: the same length, other samples.
- Both are confirmed on the held-out sets by the measurement job before any cost is read.

**Chain-of-thought side:** the same network at n_loops = 1, a plain stack of 4 layers.
- **Parameters:** 4,723,712, the same weights as the latent model except the injection map W
  (131,072), which only the loop uses. The run starts from the phase 1 checkpoint without W, and
  its log says so.
- **Answer:** the path with its nodes joined by `>`, `a_1 > a_2 > … > t`, then `;` (the
  generator's `dfs_sep` at b = 1, `--answer_format path_sep`).
  - Plain one-node-per-token paths failed in the graph work (the successor at chance, Depth
    curriculum in `../README.md`), so they are not informative here.
- **Training:**
  - Seeds 0–2, from the same phase 1 checkpoints as pilot 2. Random order, no mask, no self-loops:
    pilot 2's data.
  - The curriculum and stage limit of the pilots.
  - Loss on every answer token and on the end token.
  - The check: first-query accuracy by greedy decoding at every depth of the stage (the exact path
    is logged too).
- **Decoding** (`cot.py`):
  - The prompt is run once (the prefill), which predicts a_1.
  - Each later pass feeds the node just written and `>` together, with a KV cache. The prediction
    at the node says whether the path goes on (`>`) or ends; the prediction at `>` is the next
    node.
  - That is the computation of generating `>` and then the node, in one pass.
  - A correct depth-d answer takes 1 + d passes and writes 2d tokens, the end included.

**Halting: two comparisons, side by side.**
- **Main: the latent loop at one n for every depth** (n_all, the smallest n with every depth
  ≥ 0.9: 5 for both runs in their grids), against chain of thought **ending by itself**.
  - This is the loop without halting, against a decoder that stops itself.
  - Chain of thought's generated length is reported per depth alongside.
- **Oracle: both sides halt perfectly.**
  - Latent: each depth's n_start.
  - Chain of thought: an external stop at the first node it writes that the prompt lists as a
    target. The components are disjoint, so on a right path that node is the walk's end.
  - The external stop saves the pass that predicts the end: d passes, 4d serial layers instead
    of 4(d + 1), and 2d − 1 tokens.
  - The model's own end still applies.
- On each side, the gap between the two comparisons is what a perfect halting rule would be worth.

**Measured** (`cost.py`, one job, every model on the same GPU; the device name is recorded).
Per model, setting (main or oracle) and depth, on the first query of the 1,000 held-out samples,
cut after its `?` (397 tokens):
- accuracy (and for chain of thought: exact path, nodes and tokens written, forward passes);
- **serial depth:**
  - latent: P + C·n + K layer applications;
  - chain of thought: 4 per pass, times the passes (ending by itself: 1 + the nodes written;
    oracle: the nodes written);
- **FLOPs** per query at batch 1 (`torch.utils.flop_counter`);
- **latency** per query at batch 1: median and 90th percentile over 200 queries after 20 warm-up
  ones, GPU synchronized, the answer read on the host;
- **throughput** at batch 256 and 1,024 (queries per second, best of 5);
- **memory:**
  - the peak allocated beyond the weights;
  - chain of thought's KV cache (4 layers × keys and values × 256 × its tokens, bf16);
  - the latent loop keeps no cache to answer; the cache it would keep to go on generating is
    reported too.
- **Slopes per extra hop**, next to the absolute values: the added serial layers, median latency
  at batch 1 and FLOPs, (value at d = 4 − value at d = 1) / 3.
  - At d ≤ 4 the constants dominate: the prelude, the coda, the first iteration and the end pass.
  - The slopes are the numbers that transfer to longer walks.
- Eager mode and bf16 autocast for both.
- The log ends with the two comparisons side by side, each model's slopes under its rows.

**Expected, before running** (latent at n = 5). The GFLOP rows are counted by `FlopCounterMode` on
the model's shape with random weights, on CPU:
- the plain stack over the 397-token prompt: 4.0;
- each latent iteration (two core layers and the injection): 2.1;
- so the latent query costs 4.0 + 2.1 (n − 1): 6.1, 8.2, 10.3 and 12.3 at n = 2–5;
- each decoding pass of chain of thought: about 0.02.

Serial layers:

| d | 1 | 2 | 3 | 4 | per hop |
|---|---|---|---|---|---|
| main: latent, one n (1 + 2·5 + 1) | 12 | 12 | 12 | 12 | 0 |
| main: chain of thought ending by itself, 4 (d + 1) | 8 | 12 | 16 | 20 | 4 |
| oracle: latent `pilot_p1_s0` (n = 2, 4, 3, 5) | 6 | 10 | 8 | 12 | 2 |
| oracle: latent `pilot4_s1` (n = d + 1) | 6 | 8 | 10 | 12 | 2 |
| oracle: chain of thought, 4d | 4 | 8 | 12 | 16 | 4 |

GFLOP per query:

| d | 1 | 2 | 3 | 4 | per hop |
|---|---|---|---|---|---|
| main: latent, one n | 12.3 | 12.3 | 12.3 | 12.3 | 0 |
| main: chain of thought ending by itself | 4.0 | 4.1 | 4.1 | 4.1 | about 0.02 |
| oracle: latent `pilot_p1_s0` | 6.1 | 10.3 | 8.2 | 12.3 | 2.1 |
| oracle: latent `pilot4_s1` | 6.1 | 8.2 | 10.3 | 12.3 | 2.1 |
| oracle: chain of thought | 4.0 | 4.0 | 4.1 | 4.1 | about 0.02 |

- **Slopes, analytic:**
  - 2 serial layers per hop for the latent loop (one iteration of the 2-layer core);
  - 4 for chain of thought (one pass of the 4-layer stack), in both settings.
  - The latent slope at one n is 0 by construction: n is set by the deepest depth, and each
    extra hop of that depth costs the oracle's 2 layers at every depth.
  - `pilot_p1_s0`'s oracle n is not monotone (n = 4 at d = 2, 3 at d = 3), so its endpoint
    slope hides a bump.
  - FLOPs per hop: one latent iteration recomputes all 397 positions (2.1 GFLOP). A chain of
    thought pass runs on 2 new tokens against the cache (about 0.02).
- **Serial depth:**
  - main: chain of thought is shallower at d = 1, equal at d = 2, and deeper from d = 3;
  - oracle: 6 against 4 at d = 1, equal at d = 2 (8), and chain of thought deeper from d = 3.
  - From d = 3 on, chain of thought's 4 layers per hop exceed the loop's 2. The constants do not
    change that.
- **FLOPs:** with one n, the latent side needs about 3 times more at every depth. With the oracle
  it needs 1.5–3 times more, and the gap grows by about 2.1 GFLOP per hop.
- **Latency at batch 1:** in eager mode it follows the layer count and chain of thought's host
  syncs, one per pass. Per hop: two layers' time over 397 positions for the loop, against one
  4-layer pass on 2 tokens plus a sync for chain of thought.
- **Throughput at large batch:** compute-bound, so it follows the FLOPs.
- **Cache:** chain of thought about 1.6 MB per query; the latent loop none, and about 4.9 MB at
  n = 5 if it went on generating.

**Cost:**
- chain of thought: about 30–35 ms per step (4 layers, about 56k tokens; pilot 1 measured 38 ms
  at a mean of 5 layers).
  - The graph work's `dfs_sep` passed its curriculum in 6,000–7,000 steps, so about 10–20
    minutes per seed.
  - At the 30,000-step limit in every stage: about 1.2 h per seed.
- The measurement job: about 30 minutes, chain of thought measured in both settings.
- **Total:** about 1–1.5 GPU-h expected; at most about 4 (three seeds at the limit in every
  stage, 3.5 h, plus the measurement). No bench.

**Stage A result.**
- **Setup:** one measurement job, every model on one NVIDIA A100 80GB PCIe (torch 2.7.0,
  `checkpoints/extrap/cost_stageA.json`, 4 minutes).
- **The first submission of the chain-of-thought runs failed at start:** the strict load refused
  the phase 1 checkpoint's `inject.weight`. `load_init` now drops it, and the runs were
  resubmitted.
- **Latent models confirmed:** n_start per depth 2, 4, 3, 5 (`pilot_p1_s0`) and 2, 3, 4, 5
  (`pilot4_s1`), as in their grids; n_all = 5 for both.
- **Accuracy ≥ 0.9 in every cell**, so the comparison is at equal accuracy. The lowest cells:
  - `pilot4_s1` at d = 4: 0.914;
  - `pilot_p1_s0`'s oracle n at d = 1 and d = 3: 0.934 and 0.936.

Training cost:

| | supervision | seeds passing | steps per stage | steps to pass | GPU time per run |
|---|---|---|---|---|---|
| chain of thought, `cot_s0`–`s2` | every path token and the end token | 3 of 3 | 500 each (stage 2: 1,000 in seeds 1 and 2) | 2,000, 2,500, 2,500 | 2.2 min (A100) |
| latent `pilot_p1_s0` | the answer only | pilot 2: 0 of 3 | 500, 20,500, 2,000, then 30,000 in stage 4 | did not pass: stage 4's n = d cell at 0.50 | 71 min (L40S) |
| latent `pilot4_s1` | the answer plus the current node per iteration, with the mask | pilot 4: 1 of 3 | 500, 3,500, 4,500, 10,000 | 18,500 | 45 min (L40S) |

- Every chain-of-thought stage passed at its first check, except stage 2 of seeds 1 and 2
  (second check).
- All runs start from the same phase 1 checkpoints (about 8 minutes per seed, L40S), not counted
  above.
- The latent times include the checks and the grid; chain of thought has no grid. The GPUs differ
  (L40S against A100), so the times are not like for like.
- The other latent seeds: pilot 2 seeds 1 and 2, 106 and 30 min; pilot 4 seeds 0 and 2, 94 and
  100 min. All four failed.

Main: the latent loop at one n = 5 against chain of thought ending by itself. Latency at batch 1
in ms, accuracy in brackets; chain of thought gives the range over its three seeds:

| d | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `pilot_p1_s0`, n = 5 (12 layers) | 10.2 (1.000) | 10.1 (0.991) | 10.2 (0.964) | 10.2 (0.973) |
| `pilot4_s1`, n = 5 (12 layers) | 10.9 (0.980) | 11.4 (0.960) | 11.5 (0.939) | 12.1 (0.914) |
| chain of thought, serial layers | 8.0–8.3 | 12.0–12.2 | 15.9–16.2 | 19.7–19.9 |
| chain of thought, ms | 7.5–7.8 | 11.4–11.9 | 15.2–15.6 | 19.1–20.0 |
| chain of thought, accuracy | 0.983–0.995 | 0.973–0.986 | 0.959–0.966 | 0.945–0.970 |
| chain of thought, tokens written | 2.0–2.2 | 4.0–4.1 | 6.0–6.1 | 7.9 |

- Chain of thought is faster at d = 1 only, and about twice as slow at d = 4.
- At d = 2 the serial layers are equal (12), and the loop is still faster (10.1 against
  11.4–11.9 ms).

Oracle: both sides halting perfectly. Latency in ms, accuracy in brackets:

| d | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `pilot_p1_s0` (n = 2, 4, 3, 5) | 5.2 (0.934) | 8.3 (0.992) | 6.9 (0.936) | 10.2 (0.973) |
| `pilot4_s1` (n = d + 1) | 5.9 (0.988) | 7.5 (0.971) | 9.2 (0.938) | 11.1 (0.914) |
| chain of thought, ms | 4.1–4.2 | 8.3–8.7 | 12.7 | 16.2–16.9 |
| chain of thought, accuracy | 0.991–1.000 | 0.981–0.989 | 0.967–0.971 | 0.945–0.970 |

- Chain of thought is faster at d = 1, about equal at d = 2, and slower from d = 3.
- The oracle stop raises chain of thought's accuracy slightly at d ≤ 3 (e.g. 0.982 → 0.988,
  `cot_s0` at d = 2). Ending by itself, it writes 1.01–1.09 nodes at d = 1, so it sometimes
  goes past the target.

Per extra hop, (d = 4 − d = 1) / 3:

| | serial layers | GFLOP | ms at batch 1 |
|---|---|---|---|
| latent, one n | 0 | 0 | 0.00 (`pilot_p1_s0`), +0.40 (`pilot4_s1`) |
| latent, oracle | 2.00 | 2.09 | 1.66 (`pilot_p1_s0`), 1.74 (`pilot4_s1`) |
| chain of thought, ending by itself | 3.84–3.93 | 0.015–0.022 | 3.77–4.15 |
| chain of thought, oracle | 3.94–3.97 | 0.018–0.022 | 4.03–4.28 |

- **Serial layers and FLOPs as predicted.**
  - Latent: 12.34 GFLOP at n = 5.
  - Chain of thought: 3.98–4.07 GFLOP. Its layer slope is just under 4, since a few depth-4
    answers stop early (wrong).
- **Latency per hop:** chain of thought pays about 2.4 times the loop's, more than the 2 times
  of the layer count. That is about 0.85 ms per layer for the loop and about 1 ms for chain of
  thought, the sync included.
- **`pilot4_s1`'s latency rises with depth at a fixed n** (10.9, 11.4, 11.5, 12.1 ms).
  - Unexplained: likely the mask (the run with the edge-isolation mask), not investigated.
  - On the L40S (the failed measurement job of Dec 12, latent rows only) the same rows were
    flat, 4.68–4.70 ms.
- **Cache:** chain of thought keeps 1.63–1.66 MB per query. The loop keeps none, and 4.88 MB at
  n = 5 if it went on generating.
- **Peak memory beyond the weights:**
  - batch 1: 12.2–12.3 MiB for the loop, 15.6 MiB for chain of thought;
  - batch 1,024: 4.7–4.8 GiB for the loop, 7.8 GiB for chain of thought.

Throughput at batch 1,024, queries per second:

| | d = 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `pilot_p1_s0`, n = 5 | 3,262 | 3,264 | 3,257 | 3,259 |
| `pilot_p1_s0`, oracle | 6,561 | 3,916 | 4,912 | 3,252 |
| `pilot4_s1`, n = 5 | 2,857 | 2,854 | 2,850 | 2,844 |
| `pilot4_s1`, oracle | 5,672 | 4,264 | 3,417 | 2,853 |
| `cot_s0`, ending by itself (oracle) | 5,416 (9,949) | 5,414 (5,372) | 7,029 (7,001) | 6,560 (6,509) |
| `cot_s1`, ending by itself (oracle) | 5,755 (5,725) | 5,754 (5,720) | 5,752 (5,714) | 5,746 (5,728) |
| `cot_s2`, ending by itself (oracle) | 7,042 (7,020) | 7,028 (7,022) | 7,039 (6,987) | 7,044 (7,016) |

**Caveats:**
- **Chain of thought's throughput is a lower bound (static batching).**
  - A batch decodes until every row has ended, so one long or unended answer keeps the whole
    batch going, up to `max_nodes` = depth_max + 4 = 8 nodes.
  - Hence `cot_s1` and `cot_s2` are flat at every depth, in both settings, and `cot_s0` is
    faster at d = 3 than at d = 1.
  - Only `cot_s0`'s oracle at d = 1, where every row ends after the prefill, reaches 9,949.
  - The measured 1.7–2.2 times the loop's throughput at n = 5 depends on that cap. It is not the
    3 times of the FLOPs.
  - No per-row early exit was measured.
- **The batch-1 latencies belong to this machine.**
  - In eager mode at batch 1 the time is mostly kernel launches and host overhead.
  - The failed job of Dec 12 measured the same latent rows on an L40S at 4.0 ms (`pilot_p1_s0`,
    n = 5), against 10.2 ms here.
  - Comparisons within this job hold. The absolute ms and the ms per hop do not transfer; the
    layer and FLOP slopes do.

**Stage B** (only if asked after stage A): new latent seeds (`--n_offset 2`, a 60,000-step
stage limit, 6 seeds), keeping the first 3 that pass by seed index, with the pass rate reported.

## Frozen context and a handoff format (H 3 of 3, S 3 of 3, L-frozen 0 of 3)

**Question.** Chain of thought hands each step a standard input, the token it wrote. Does giving
the loop's step such a format make it train like chain of thought and extrapolate? And does a
soft format that keeps several candidates work as well as a hard one?

**Base:** pilot 4's setting.
- Mask, self-loops, n_offset 1, walk supervision, phase 1 weights.
- The curriculum to D_train = 4 and the stage checks.
- The grid to d = 12 and n = 36 (the default, 4 × the largest training count 9), as pilot 4's.

**Change 1: frozen context** (`--frozen_context true`, `frozen.py`).
- **Iteration 1** runs over every position, as before: the prelude, the core, and the coda (the
  readout).
- **From iteration 2 on, only the 4 query positions iterate,** the `?` of each query (396, 401,
  406, 411 in every sample).
  - Each attends, in every core and coda layer, to the keys and values of the other positions,
    computed in iteration 1 at that layer, and to itself at the current iteration.
  - It does not attend to the other query positions, nor to its own earlier iterations.
- **The context is computed once,** like chain of thought's prompt.
  - That covers the edges, the target list (385–393, after the edges), and each query's `Q x`.
  - It also covers the earlier queries' teacher-forced answers and `;`.
  - In pilot 4 every position iterates, so the context the hop reads changes from one iteration to
    the next: a clock built into the input.
- **Gradients flow into the frozen keys and values** from every iteration (computed once, not
  detached), as the prompt's do in chain of thought.

**Change 2: the handoff at the query position between iterations** (`--handoff`). It comes after
the readout h_k through the coda and head; the injection is unchanged, W [v ; e].
- **L** (`latent`): the state s_k.
- **S** (`soft`): the probability-weighted mix of input embeddings, softmax(head(h_k) over the
  node tokens) · their embeddings, trained end to end (gradients through the softmax).
- **H** (`hard`): one input embedding.
  - In training, the true current node (teacher forcing: walk[k − 1] after iteration k);
  - at inference, the argmax over the node tokens.
- **Scale, for all three:** v is rescaled to the RMS of the query's own state after iteration 1,
  s_1, with no gradient through the scale.
  - The core then sees the same scale at every iteration, and the scale the injection map was
    trained on.
  - L, S and H differ only in what is handed over.

**Conditions:** L, S and H, all with frozen context, 3 seeds each (9 runs). Pilot 4 is the
reference for L with an iterating context.

**Predictions, stated before running:**
- **H** passes every stage within 5,000 steps of entering it in 3 of 3 seeds.
  - It gives complete walks, `walk through k` ≥ d + 1 at ≥ 0.9, for every d ≤ 8.
  - Beyond that, accuracy is limited by per-hop errors compounding.
- **Reported for H next to that prediction:** at each depth, the accuracy against the product of
  its per-hop accuracies.
  - The per-hop accuracies are measured with the true node handed over at every iteration (the
    grid's `walk_tf`), so each iteration's step is read alone.
  - At each depth d the report shows the accuracy at n = d + 1 against the product over
    iterations 1 … d + 1 (reading x, then the d hops).
  - It also shows the accuracy at n = 36 against the product over every iteration, holding
    included (`grid.py report`, and `hop_products` in the grid's summary).
  - **Replaced after the runs:** the product to n = 36 counts the hold step's failures up to 35
    times. That step is the same computation at every holding iteration (the target handed over,
    the target read). The report now gives the hold step's accuracy apart (Result).
- **S and L-frozen:** reported as measured, against H and pilot 4.
- **H trained on its own argmax** (no teacher forcing) is not planned. It runs only if S falls
  short of H.

**What the conditions are, and what they confound:**
- **H is a Markov step.**
  - From iteration 2 on, the query's input is the node embedding (rescaled) and e at `?`, the
    same at every iteration, over a fixed context.
  - Nothing tells iterations apart, so there is no clock. Holding at the target is a fixed point,
    the self-loop hop.
  - It is chain of thought with a window of one token: it does not see the path written so far.
    With branching 1 the path is Markov, so nothing is lost.
- **H against S mixes two differences.**
  - H is teacher-forced, so its iterations are trained as independent one-hop problems with no
    gradient across iterations, as chain of thought is.
  - S backpropagates through every iteration, as L does.
  - A difference between them is hardness or teacher forcing; H on its own argmax would
    separate them.
- **L-frozen against pilot 4 differs in three ways:**
  - frozen context (no input clock);
  - the rescaling;
  - the target-list route: the target list attends to every edge and, iterating, could chain
    backwards from the targets.
- **The product of per-hop accuracies equals the accuracy only if the hops' errors are
  independent within a sample.** A gap between the two shows correlated errors.

**The code** (`frozen.py`; `LoopedLM` unchanged):
- **Iteration 1** over the whole sequence keeps every core and coda layer's keys and values.
- **Then, per iteration,** the core and coda run on the [B, 4] query states only.
  - Attention runs over [context keys ; its own key], with the iteration-1 mask's rows at the
    query positions, minus the query columns, plus the diagonal.
  - Rotary positions are the query positions, which must be the same in every sample.
- **The training step, the checks and the grid** read through it.
  - The hard handoff gets the batch's `walk` as its teacher in training, and argmax in the checks
    and the grid.
  - For H the grid adds `walk_tf`.
- **Flags:** `--frozen_context true --handoff latent | soft | hard`.
  - Refused: soft or hard without frozen context; hard without walk supervision; frozen context
    with chain of thought or truncated backpropagation.
  - `walk_diag.py`, `edge_order.py` and `cost.py` refuse frozen runs: they read the plain loop.

**Sizes:**
- The model of pilot 4: 4,854,784 parameters, with W used by all three conditions. S and H add
  no parameters.
- Batch 128; the curriculum stages 1–4 at counts D + 1 … 2D + 1 (5–9 in stage 4); a
  30,000-step stage limit.
- The grid: d 1–12, n 1–36, 1,000 samples; for H it runs twice per depth (with `walk_tf`).

**Cost** (estimates, no bench):
- A step costs about one full 4-layer pass (iteration 1 with the coda), which is chain of
  thought's step: 22 ms on the A100. Add the mask (about 5%) and n small iterations on the
  [128, 4] query states, uncompiled, about 1.5–3 ms each.
- The full pass is uncompiled here too, since its keys and values are kept.
- So about 35–50 ms per step in stage 4 on the A100, 45–65 ms on the L40S, against pilot 4's
  161 ms.
- **Per run:** H, if the prediction holds, under 20 minutes. L and S, if they take pilot 4's
  18,500–47,000 steps, about 15–50 minutes.
- **At the limit in every stage** (120,000 steps): about 2.2 h with the checks and the grid.
- **Total:** about 4 GPU-h expected; at most about 20 (9 runs at the limit).

### Result

**Training.** All runs on the A100 except `frozen_soft_s2` (L40S). Steps per stage at the passing
check (stage limit 30,000).

| run | status | stages 1 / 2 / 3 / 4 | steps | wall clock | ms per step, last stage |
|---|---|---|---|---|---|
| `frozen_hard_s0` | completed | 500 / 500 / 500 / 500 | 2,000 | 4 min | 113 |
| `frozen_hard_s1` | completed | 1,000 / 500 / 500 / 500 | 2,500 | 4 min | 113 |
| `frozen_hard_s2` | completed | 1,000 / 500 / 500 / 500 | 2,500 | 4 min | 113 |
| `frozen_soft_s0` | completed | 500 / 17,500 / 6,500 / 500 | 25,000 | 38 min | 118 |
| `frozen_soft_s1` | completed | 1,000 / 11,000 / 3,000 / 2,500 | 17,500 | 27 min | 112 |
| `frozen_soft_s2` | completed | 1,000 / 8,500 / 1,500 / 2,500 | 13,500 | 20 min (L40S) | 99 |
| `frozen_latent_s0` | failed at stage 3 (0.10) | 500 / 28,500 / failed | 59,000 | 91 min | 100 |
| `frozen_latent_s1` | failed at stage 3 (0.11) | 500 / 5,500 / failed | 36,000 | 62 min | 105 |
| `frozen_latent_s2` | failed at stage 2 (0.11) | 500 / failed | 30,500 | 44 min | 85 |

- **The step cost 85–118 ms, against the 35–50 ms estimated.** Not investigated; the uncompiled
  full pass with the explicit mask is the likely part.
- **About 4.9 GPU-h in all:** L 3.3, S 1.4, H 0.2.
- **For comparison:**
  - chain of thought passed in 2,000–2,500 steps (3 of 3);
  - pilot 4 (L with an iterating context) passed in 18,500 steps in 1 of 3 seeds.

**H against its prediction: met.**
- Every stage passed within 1,000 steps of entering it, in 3 of 3 seeds.
- Complete walks at every depth to 12, not only to 8: `walk through k` = 36 at every depth and
  seed. The walk reaches the target at iteration d + 1 and holds it to n = 36.
- n_start = d + 1 at every depth (slope 1.00 in all three ranges), and every depth stays solved
  to n = 36.

**H: the accuracy against the product of its per-step accuracies** (seeds 0 / 1 / 2).
- The per-step accuracies are measured with the true node handed over (`walk_tf`).
- The hold step is the true-node step at the target, k = d + 2 … 36. Its mean and its lowest are
  equal at every depth and seed: it gives the same prediction at every holding iteration.

| d | accuracy at n = d + 1 | product, k = 1 … d + 1 | hold step |
|---|---|---|---|
| 1 | 0.999 / 0.995 / 0.997 | 0.999 / 0.995 / 0.997 | 0.998 / 1.000 / 0.998 |
| 2 | 0.988 / 0.992 / 0.991 | 0.988 / 0.992 / 0.990 | 0.999 / 1.000 / 0.999 |
| 3 | 0.988 / 0.989 / 0.987 | 0.988 / 0.989 / 0.987 | 1.000 / 1.000 / 0.999 |
| 4 | 0.974 / 0.971 / 0.974 | 0.974 / 0.971 / 0.974 | 1.000 / 0.999 / 0.998 |
| 5 | 0.981 / 0.986 / 0.971 | 0.981 / 0.985 / 0.970 | 1.000 / 1.000 / 0.999 |
| 6 | 0.956 / 0.978 / 0.971 | 0.955 / 0.978 / 0.970 | 1.000 / 0.999 / 0.999 |
| 7 | 0.978 / 0.962 / 0.975 | 0.976 / 0.963 / 0.975 | 1.000 / 1.000 / 0.999 |
| 8 | 0.964 / 0.974 / 0.966 | 0.964 / 0.974 / 0.962 | 0.999 / 1.000 / 1.000 |
| 9 | 0.966 / 0.965 / 0.961 | 0.966 / 0.962 / 0.960 | 1.000 / 0.999 / 0.999 |
| 10 | 0.942 / 0.962 / 0.950 | 0.940 / 0.961 / 0.949 | 0.999 / 1.000 / 1.000 |
| 11 | 0.938 / 0.945 / 0.962 | 0.937 / 0.944 / 0.956 | 1.000 / 0.998 / 0.997 |
| 12 | 0.949 / 0.941 / 0.954 | 0.946 / 0.940 / 0.953 | 1.000 / 1.000 / 0.998 |

- **The product matches the accuracy within 0.006 at every depth and seed.** The hops' errors
  are close to independent within a sample.
- Each step is right at about 0.99–0.998, so depth costs about 0.5% per hop.
- The accuracy at n = 36 is within 0.003 of the accuracy at n = d + 1, as the hold step predicts.

**S** (accuracy at n = d + 1, then `walk through k`; seeds 0 / 1 / 2):

| d | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0 | 0.998 | 0.997 | 0.997 | 0.991 | 0.989 | 0.977 | 0.976 | 0.974 | 0.968 | 0.967 | 0.962 | 0.956 |
| s1 | 0.981 | 0.956 | 0.931 | 0.909 | 0.882 | 0.868 | 0.837 | 0.817 | 0.782 | 0.763 | 0.744 | 0.738 |
| s2 | 0.975 | 0.972 | 0.941 | 0.927 | 0.915 | 0.878 | 0.874 | 0.851 | 0.845 | 0.808 | 0.772 | 0.765 |
| walk through, s0 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 | 36 |
| walk through, s1 | 36 | 36 | 36 | 36 | 5 | 5 | 4 | 4 | 4 | 5 | 5 | 5 |
| walk through, s2 | 36 | 36 | 36 | 36 | 36 | 5 | 6 | 5 | 6 | 5 | 5 | 6 |

- **s0 extrapolates like H:**
  - n_start = d + 1 at every depth, stays solved, and the walk is complete to d = 12;
  - about 0.995 per hop (the ratio of successive current-node accuracies).
- **s1 and s2 lose about 2–3% per hop** (ratios 0.97–0.98).
  - They solve up to d = 4 (s1) and d = 5 (s2), each from n = d + 1, and stay solved.
  - Deeper, the walk falls below 0.9 after 4–6 iterations. The answer is still read at n = d + 1
    (its best n), and is 0.74–0.77 at d = 12.
- At each depth, the accuracy at n = 36 is within 0.02 of the accuracy at n = d + 1.

**L-frozen:**
- **s0** walks x, a_1, a_2, then never a_3. d = 1–2 are solved from n = d + 1; d ≥ 3 is at chance
  (0.10–0.14; walk through 3). Stage 3 sat at 0.10 for 30,000 steps.
- **s2** never decodes a_2. d = 1 is solved; d ≥ 2 is at chance (walk through 2).
- **s1 diverged, as observed (not investigated).**
  - It passed stage 2 at step 6,000.
  - At the stage 3 check of step 7,500 it was at 0.95 / 0.92 / 0.84 (d = 1 / 2 / 3).
  - Between steps 7,500 and 9,000 the training loss rose from 0.6 to 3.4. From the check at step
    10,000 on, every depth was at chance, d = 1 included.
  - No recovery: the loss was still 2.8 at step 36,000.
  - Its final grid is at chance at every depth at n = d + 1, below it at n = 36 (0.01–0.02). Walk
    through 1: x is read, a_1 never.
- **Against pilot 4** (L with an iterating context, 1 of 3, the others failing at depth 3 and 4):
  L-frozen did worse. It differs in frozen context, the rescaling and the target-list route.

**What it says:**
- The step's format decides training here, under frozen context.
  - Handed one node embedding (teacher-forced), the loop trains as fast as chain of thought.
  - It walks one hop per iteration, to 3 × D_train, its errors independent and about 0.5% per hop.
- **S passes every stage, but 5–12× slower than H.** Its per-hop error, and so its reach, varies
  by seed.
- **H against S is not settled.** H is hard and teacher-forced; S is soft and backpropagates
  through every iteration. The two diagnostics below take that apart.

### Diagnostic on the S checkpoints (no training)

`soft_diag.py`, on `frozen_soft_s0`, `_s1` and `_s2`: the grid's held-out sets (d 1–12, n 1–36,
1,000 samples, the first query).

**(a) The argmax handoff at inference** (the same weights; the argmax node's embedding handed
over, rescaled as in training).
- Per depth: the accuracy at every n, the current-node accuracy (`walk through k`), and the
  per-step accuracy with the true node handed over (`walk_tf`, as H's).
- The report sets beside S's own soft grid: the accuracy at n = d + 1, the walk through, the mean
  per-hop accuracy (k = 2 … d + 1), the hop product, and the hold step.
- **H's numbers** are in the table above.
- **What it separates:**
  - If argmax decoding matches or beats soft, the weights hold the one-hop step and the mixing
    is what costs (s1, s2).
  - If it is worse, S relies on the candidates the mix keeps.

**(b) The soft distribution at the query** after every iteration k of the soft forward:
softmax(head(h_k) over the node tokens), the vector the handoff mixes.
- With j = min(k − 1, d), the current node's index on the path a_0 = x, …, a_d = the target, the
  mass is split into categories. Each node counts once, in this order:
  - the current node a_j;
  - the previous path node a_{j−1};
  - the next path node a_{j+1};
  - another path node (added, so that the categories cover every node);
  - another listed target (the target list without a_d);
  - off the path.
- **Reported per depth and k:**
  - k = 1 … d + 1;
  - holding, k = d + 2 … 36, as their mean.
- **Means over every sample, and over the errors** (the samples whose argmax at k is not the
  current node), with their count.

**Cost:** per depth, three passes to n = 36 over 1,000 samples (argmax, true node, soft). A few
minutes per run; one job of 30 minutes for the three.

**Result** (job log; under 2 minutes on the A100 for the three runs).

**(a) The argmax handoff** (accuracy at n = d + 1, soft → argmax):

| d | s0 | s1 | s2 |
|---|---|---|---|
| 1 | 0.998 → 0.998 | 0.981 → 0.980 | 0.975 → 0.976 |
| 4 | 0.991 → 0.990 | 0.909 → 0.915 | 0.927 → 0.941 |
| 6 | 0.977 → 0.976 | 0.868 → 0.866 | 0.878 → 0.912 |
| 8 | 0.974 → 0.979 | 0.817 → 0.823 | 0.851 → 0.896 |
| 12 | 0.956 → 0.965 | 0.738 → 0.762 | 0.765 → 0.849 |

- **Argmax decoding matches soft or beats it.**
  - s0 and s1 are within about 0.01 (s1 up to +0.04 at d ≥ 9).
  - s2 gains up to 0.08 at d = 12. Its walk through goes from 5–6 to 7–8 at d ≥ 8, and it
    solves to d = 7 instead of 5.
- **The per-hop accuracy with the true node handed over** (k = 2 … d + 1), flat across depth in
  each seed:
  - s0: 0.996–0.999, as H's (0.99–0.998);
  - s1: 0.973–0.978;
  - s2: 0.984–0.990.
- **The hop product** matches the argmax accuracy within about 0.015 at every depth: the hops'
  errors are close to independent, as in H.

**(b) The soft distribution** (mean mass over the hop iterations k = 2 … d + 1):

| | on the current node | off the path |
|---|---|---|
| s0 | 0.96–0.995 | 0.5–3% |
| s1 | 0.75–0.89 | 10–21% |
| s2 | 0.80–0.94 | 6–17% |

- **s1 and s2 hand over a blurred vector, also where the argmax is right.**
  - At s1, d = 12, the samples decoded right put about 0.88 on the current node. This is
    estimated from the overall mean and the error count.
  - Already at k = 1, s1 puts 0.934 on x at d = 12, while its argmax reads x right in 993 of
    1,000.
  - s0's distribution is sharp.
- **The errors' mass** (the samples whose argmax at k is not the current node):
  - over the hops, 73–99% off the path and up to 37% on another listed target;
  - at most 0.05 on the previous or the next path node, so no stalling and no skipping ahead;
  - while holding, 30–91% on another listed target.
- **Caveats:**
  - **The error columns describe derailed samples, not each step's own error.** The
    distribution is read on the soft forward itself, so a sample that went wrong at an earlier
    hop stays among the errors at every later k.
  - "Off the path" does not tell the nodes of other chains from the rest.

**What it says:**
- **The format at inference is not what costs:** a clean node embedding does at least as well as
  the mix. Keeping several candidates buys nothing here.
- **S's shortfall against H in s1 and s2 is a weaker learned step:** 2.5% and 1.5% error per hop
  against H's 0.5%, with a soft output that never sharpened.
- **Why soft training ended there is open.** It could be backpropagation through every iteration,
  the blurred training inputs, or the missing teacher forcing. The control separates teacher
  forcing from the rest.

### Control: H on its own argmax (2 of 3 passed)

**What it is:** H with one change, `--teacher_forcing false`. The handoff is the embedding of the
node the query itself decoded (the argmax over the node tokens), in training as at inference.
- **No gradient to earlier iterations:** the argmax index is discrete. Each iteration's loss
  reaches the weights through that iteration and the context's keys and values.
- **The embedding row handed over still trains,** as H's teacher row does (not detached).
- **Unchanged from H:** frozen context, the rescaling, walk supervision (still the per-iteration
  loss), the curriculum, the checks and the grid (with `walk_tf` and the hop products), and 3
  seeds from the same phase 1 checkpoints.

**Against H and S:**
- **Against H**, it removes teacher forcing: it trains on its own errors, as at inference.
- **Against S**, the handoff is hard, with no gradient across iterations.
- **It differs from H only in which node is handed over:** the true node, or its own decode.
  In both, the embedding row handed over trains through the walk loss.

**Sizes:** as H. 4,854,784 parameters; batch 128; stages 1–4 at counts D + 1 … 2D + 1; a
30,000-step stage limit; the grid twice per depth.

**Cost** (from the measured step time, about 113 ms on the A100):
- **Per run:**
  - if it trains like H (about 2,500 steps), about 10 minutes with the checks and the grid;
  - like S (13,500–25,000 steps), 25–50 minutes;
  - at the limit in every stage (120,000 steps), about 3.5–4 h.
- **Total:** 0.5–2.5 GPU-h expected; at most about 12 (3 runs at the limit).
- The time limit is 5 h, for a run at the limit.

**Result.**

| run | status | stages 1 / 2 / 3 / 4 | steps | wall clock |
|---|---|---|---|---|
| `frozen_hardown_s0` | completed | 1,000 / 500 / 500 / 500 | 2,500 | 4.5 min (A100) |
| `frozen_hardown_s1` | failed at stage 2 (0.125) | 1,000 / failed | 31,000 | 50 min (A100) |
| `frozen_hardown_s2` | completed | 1,000 / 4,000 / 500 / 500 | 6,000 | 9 min (L40S) |

About 1.1 GPU-h in all. H passed in 2,000–2,500 steps, S in 13,500–25,000.

**s0 matches H.**
- Complete walks to d = 12; n_start = d + 1 at every depth, and every depth stays solved.
- The per-step accuracy with the true node handed over is 0.987–0.998, flat across hops.
- The accuracy is 0.936 at d = 12 (H: 0.941–0.954).

**s2 has a weaker step.**
- The per-step accuracy is 0.974–0.991, flat across hops.
- It solves to d = 8 (0.910 there).
- At d = 9–12 it reaches 0.856–0.876, short of 0.9 by compounding, not by breaking: the walk
  holds at ≥ 0.9 through 7–8 iterations, and the target, once reached, is held.

**The hop products** match the accuracy within 0.004 (s0) and 0.021 (s2). The hold step is
0.995–1.000 in both.

**s1: a stuck second hop, as observed.**
- It reads x and decodes a_1 (0.998). Stage 2's check sat at 0.10–0.14 from step 2,500 to step
  31,000.
- With the true a_1 handed over, it decodes a_2 at 0.000 at every d ≥ 3.
- At the target iteration (k = d + 1) it is at 0.12–0.14, about 1 in 8, the number of listed
  targets. Handed the target, it reads it back at 0.03–0.04.
- The loss kept falling slowly (the walk term from 1.25 to 0.63) without moving the check.

**What it says** (3 seeds):
- **Without teacher forcing the hard format still trains fast when it trains:** 2,500 and 6,000
  steps, against S's 13,500–25,000. So S's slowness is not the missing teacher forcing. The soft
  mix and the backpropagation through every iteration remain, and are not separated here.
- **Teacher forcing buys reliability and precision.** H passed 3 of 3 at about 0.5% error per hop
  in every seed. The control passed 2 of 3: one seed stuck at the second hop, one with 1–2.5% per
  hop.
- **The control and S agree:** training on its own outputs, hard or soft, reaches H's step in 1
  seed of 3.

### Check: does the control's s1 read the handoff? (no training; rejected)

**Hypothesis:** s1's step ignores the handoff and works from the injection, which carries x at
every iteration (W [v ; e], e the prelude's output at the query's `?`, whose context holds `Q x`).
- Stage 1 is solvable from x alone: the hop and every holding iteration output succ(x) = a_1.
- So such a step passes stage 1 and fails at the second hop, as s1 did.

**The check** (`handoff_diag.py`), on `frozen_hardown_s1` and, for comparison, `frozen_hard_s0`.
- **Data:** the grid's held-out sets (d 1–12, n 1–36, 1,000 samples, the first query).
- **The handoff:** the true path node at every iteration (teacher forcing, as `walk_tf`). After
  iteration k ≥ 2 the handed node is a_{k−2}, and its successor a_{k−1} (the target from
  k = d + 1 on).
- **Each decode** (the argmax over the vocabulary) counts in the first category it matches.

**(1) The sample's own injection:**
- the handed node's successor;
- a_1 (= succ(x));
- x;
- a listed target;
- anything else.

The successor's fraction is the grid's `walk_tf`.

**(2) The injection of another sample.**
- The query's e comes from the next sample in the batch, of the same depth, from iteration 2 on.
- The context and the handoff stay the sample's own.
- Categories:
  - the handed node's successor (the decode follows the handoff);
  - a_1;
  - the other sample's a_1 and x (it follows the injection);
  - x;
  - a listed target;
  - anything else.

**Reported:** per depth, the hops k = 2 … d + 1 one row each, then holding (k = d + 2 … 36) as
the mean.

**Reading:**
- **If the hypothesis holds,** in s1 under (1) the decodes past k = 2 are mostly a_1. Under (2)
  they move to the other sample's a_1 (or x, or anything else, if succ(x′) can't be read
  outside x′'s own graph).
- **H s0 should follow the handoff in both:** the successor near its `walk_tf`, with little
  change under (2).

**Cost:** per depth and run, two teacher-forced passes to n = 36 over 1,000 samples. A few minutes
for both runs; one job of 20 minutes.

**Result** (job log and `handoff_diag.json`; under a minute on the L40S). **The hypothesis is
rejected: the decode follows the handoff, not the injection.**

`frozen_hardown_s1`, the true node handed over (fractions of decodes):

| | handed node's successor | a_1 | x | a listed target | other |
|---|---|---|---|---|---|
| k = 2 (handed x), every d | 0.995–0.998 | 0 | 0 | ≤ 0.002 | ≤ 0.004 |
| k = 3 … d + 1, d = 2 | 0.131 | 0 | 0 | 0.864 | 0.005 |
| k = 3 … d + 1, d = 4 | 0.045 | 0 | 0 | 0.945 | 0.010 |
| k = 3 … d + 1, d = 12 | 0.011 | 0 | 0 | 0.984 | 0.005 |
| holding (handed the target), d ≥ 2 | 0.030–0.040 | 0 | 0 | 0.95–0.97 | ≤ 0.008 |
| holding, d = 1 | 0.997 | 0 | 0 | 0.003 | 0 |

- **After k = 2 it never outputs a_1 or x** (0.000 at every depth).
- **Handed x, it outputs a_1. Handed any other node, it outputs a listed target** (86–98%).
  - That is the right one only where the successor is the target (k = d + 1), and then about 1
    time in 8.
  - Handed the target, it outputs another target 95–97% of the time.
  - Which listed target it picks is not measured.
- **With another sample's injection nothing moves** by more than 0.003. The other sample's a_1
  and x get at most 0.003.
- **H s0 follows the handoff everywhere:**
  - the successor at 0.991–1.000, as its `walk_tf`;
  - a_1, x and listed targets ≤ 0.002;
  - the swap moves nothing by more than 0.001.
- **Neither model reads the query's x from the injection** after iteration 1.
- **Ambiguity at k = 2:** x is both the handed node and in the query's own context (`Q x ?`).
  This check cannot tell which of the two the x → a_1 step reads. From k = 3 on, the decode
  depends on the handed node.

**Reading:**
- **s1's rule fits all of stage 1:** handed x, succ(x); handed anything else, a listed target.
  - At depth 1, every hold step's answer is the target = a_1 = succ(x), predictable from x
    without a general hop.
  - Stage 1 never asks the step to hop from a node other than x, so the rule passes it (d = 1
    holding: 0.997).
  - At stage 2 the rule has no general hop to build on, and it stayed there for 30,000 steps.
- **Lesson for runs without teacher forcing:** stage 1 should mix depths 1 and 2, so that a hop
  from a node other than x is asked for from the start.
  - With teacher forcing the same rule would be wrong on every hold step's training input from
    stage 2 on, as on every hop's.
  - H passed 3 of 3.

## Branching 2: plural states (H-TF 0 of 3, S-TF 0 of 3, chain of thought 3 of 3)

**Question.** When several candidates are open, does a loop that hands over the frontier as a soft
mixture beat one that commits to a single node? And how does it compare with chain of thought,
which serializes the search with backtracking?

**Base:** the frozen-context setting of H and S.
- Frozen context, mask, self-loops, n_offset 1, phase 1 weights.
- The curriculum to D_train = 4 and the stage checks.
- The grid to d = 8 (2 × D_train) and n = 36.
- Branching 2 instead of 1.

### The task at branching 2

**The generator's branching before this:** a component is a source with b equal-length,
non-branching branches, branching only at the root. One branch ends at the target, the others at
dead ends of the same depth. The true frontier then holds a dead end at hop d, next to the target.

**The shapes here** (`--dead_end_shorter true`):
- **Branching at the root only,** as the generator's.
- **One branch is the path** x = a_0 → a_1 → … → a_d = t. The target keeps its self-loop.
- **The other is a dead end** x → b_1 → … → b_ℓ, then `b_ℓ > ⊥`, with ℓ uniform on
  1 … d − 1, drawn per component.
  - Every dead end ends before the target's depth, so the frontier shrinks back to {t} by hop d.
- **At d = 1 no dead end fits** (ℓ ≥ 1 = d), so depth 1 has branching 1. Stage 1 is then the
  task at b = 1, and H and S are the same there.
- **Every component of a sample has the same shape** (uniform_shape): the 4 queried, the 4
  distractors, and the target-less padding. Each draws its own ℓ. The filler takes the
  remainder, its branches ending in `⊥` too.
  - Every target is then at depth d, and every root has 2 branches.
- **Branch order:** the two children of x are ordered by the position of their edge in the
  prompt (random edge order: the path first in half the samples).

**The frontier** F_k is the set of nodes reached from x by walks of exactly k hops.
- **⊥ is never part of the frontier.** A dead end leaves it after b_ℓ. From k = ℓ + 1 on, the
  true frontier is the path node alone, and the mass must move back onto it.
  - ⊥ is excluded from S's handoff distribution (the softmax runs over the node tokens, and ⊥ is
    not one), from its teacher (the even mix of F_{k−1}'s embeddings) and from its soft labels.
- The target stays, by its self-loop.
- Iteration k + 1 reads F_k (iteration 1: F_0 = {x}).
- |F_k| = 2 for k = 1 … ℓ, and 1 from k = ℓ + 1 on.
- So P(|F_k| = 2) = (d − k) / (d − 1) for k = 1 … d − 1, and 0 at k = d.
- On average ℓ = d / 2 hops are open: half the hops at every depth.

| d | P(\|F_k\| = 2), k = 1, 2, … | mean open hops |
|---|---|---|
| 2 | 1 | 1 |
| 3 | 1, ½ | 1.5 |
| 4 | 1, ⅔, ⅓ | 2 |
| 6 | 1, ⅘, …, ⅕ | 3 |
| 8 | 1, 6/7, …, 1/7 | 4 |

**Dead ends end in a terminal edge, `b_ℓ > ⊥`, in every condition** (`--dead_end_terminals true`).
- Chain of thought needs it: its format writes `⊥` by a lookup (below).
- For the loops it makes "no successor" a presence lookup too, so all three read the same
  prompt.
- The target keeps its self-loop and gets no terminal edge.
- ⊥ is one new token (2,060 tokens). Its embedding row is new when the phase 1 weights are
  loaded (`load_init` copies the checkpoint's rows, with a log line).

**Edge budget, sized for d = 8.**
- A component costs d + ℓ + 1 ≤ 2d edges.
- 8 components at d = 8 and the 8 self-loops make 136 edges: **E = 136, 438 tokens at every
  depth** (b = 1: 128 edges, 414 tokens). Phase 1 trained on 100–1,600 tokens.
- ℓ stays uniform on 1 … d − 1.

**The target list sees no edge** (`--isolate_targets true`, mask `diagnostics/edge_isolation.py`).
- Every node has in-degree ≤ 1, so the backward walk from a target never branches.
- With the target list attending to the edges, its positions could chain back from each target
  in iteration 1 and decide the branch without exploring.
- Isolating the target list removes that route and keeps the layout, the prompt and the stop
  test (the target list is still read).
- **What remains:** the query's own tokens (`Q x ?`) still see every edge, so iteration 1 can look
  ahead from x. That is the model's own capacity, measured by H's first hop by ℓ.

### The shortcut audit (passed)

`audit.py` on these data, every training stage and every test depth 1–8, 2,000 samples per set;
flag at z > 3.47 (Bonferroni over the tests).
- **The existing heuristics are at chance** (recent, first_listed, in_degree, depth_match,
  branching_root, random, elimination, not_recent, self_loop, loop_proximity): the largest z
  is +2.3.
- **The branch-point heuristics** (which child of x is on the path; chance ½) are at chance:
  - edge order (the child whose edge comes first), first mention, proximity to a self-loop,
    proximity to a `⊥` edge;
  - |z| ≤ 2.5 in every set. Flagged: none.
- **Lookahead j** (the child whose branch meets no `⊥` within j hops) is right by construction
  when ℓ ≤ j and at chance otherwise. It is never flagged; it measures what a step with j hops of
  lookahead resolves.

| lookahead, by ℓ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| 1 hop | 1.000 | 0.501 | 0.488 | 0.487 | 0.501 | 0.505 | 0.500 |
| 2 hops | 1.000 | 1.000 | 0.508 | 0.512 | 0.503 | 0.506 | 0.513 |
| 3 hops | 1.000 | 1.000 | 1.000 | 0.498 | 0.501 | 0.472 | 0.497 |

| set | 1 hop | 2 hops | 3 hops |
|---|---|---|---|
| d 2 | 1.000 | 1.000 | 1.000 |
| d 3 | 0.757 | 1.000 | 1.000 |
| d 4 | 0.667 | 0.833 | 1.000 |
| d 5 | 0.618 | 0.761 | 0.873 |
| d 8 | 0.576 | 0.657 | 0.719 |

- **Consequence for H:** at the trained depths ℓ ≤ 3, so a 3-hop lookahead in iteration 1
  resolves every trained branch point, and 1 hop resolves all of d = 2. Whether H has that
  lookahead is measured, not assumed (its first hop by ℓ). Branch points that need more than 3
  hops occur only at d ≥ 5.

### Conditions (3 seeds each)

**H-TF:** the hard handoff, teacher-forced on the path node (`--walk_target path --handoff hard`).
- The per-iteration target is the path node a_{k−1}, as H's.
- At inference, the argmax.
- Past a wrong first hop it walks the dead end. At b_ℓ the true next is ⊥, which it never saw in
  training.

**S-TF:** the soft handoff, teacher-forced on the frontier (`--walk_target frontier --handoff soft`).
- **In training,** the vector handed over after iteration k is the even mix of the embeddings of
  F_{k−1}, rescaled as before. The embedding rows get a gradient, as H's teacher row; nothing
  reaches earlier iterations.
- **The per-iteration target** is the uniform distribution over F_{k−1} (⊥ never in it):
  cross-entropy against soft labels over the vocabulary.
  - Its floor is the label's entropy, log 2 where |F| = 2, so its loss values are not comparable
    with H's.
- **The final answer's loss** is unchanged (the target).
- **At inference** it hands over its own distribution, softmax over the node tokens, as S.

**Chain of thought with backtracking** (`--answer_format dfs_dead`): the graph work's `dfs_term`,
adapted to the self-loops.
- **Why `dfs_term`:** it is the one trace format that learned at b ≥ 2 in every architecture
  (`docs/looped_lm_learnability_and_trace_design.md` §2; 13 of 14 runs completed the curriculum).
  - Every decision in it is a lookup of something present: after `x >` comes a node or `⊥`.
  - `dfs_sep`, without terminals, failed at backtracks (5 of 14). Ending a branch there needs the
    absence of an out-edge.
- **The adaptation:** dfs_term puts a terminal edge on every branch end, `t > ★` included. That
  conflicts with the self-loop `t > t`.
  - Here only dead ends have one (`⊥`).
  - The trace ends after the target, as `path_sep`'s self-stop did in stage A (3 of 3).
- **Format** (first query): in edge order, each child's branch is written to its end.
  - A dead end: `b_1 > … > b_ℓ > ⊥ <bt>`.
  - The path: `a_1 > … > t`, then the end token.
  - So `b_1 > b_2 > ⊥ <bt> a_1 > a_2 > a_3 > t ;` when the dead end comes first.
- **Tokens:**
  - with the path first, 2d (end token included);
  - with the dead end first, 2d + 2ℓ + 2;
  - in expectation over the order, 2d + ℓ + 1 (2.5d + 1 over ℓ).
  - Passes with the KV cache: one per token written.
- **The model:** the same network at n = 1 (the looped model's weights except W, as in stage A),
  from the same phase 1 checkpoints. Same prompts and the same mask as the loops (edges isolated,
  target list isolated; the trace keeps causal attention); the loss on every trace token.

### Evaluation

- **Every condition:** the accuracy per depth d = 1–8 (the first query, 1,000 samples).
  - The loops at n = 1 … 36 with n_start, as in the grid.
  - Chain of thought by greedy decoding (at most 4d + 5 tokens).
- **The loops at d ≥ 2** (the grid's branching table, from the model's own forward):
  - the first hop (iteration 2: a_1 against b_1), overall and by ℓ;
  - the accuracy at n = d + 1 given the first hop right, and given it wrong;
  - the guessing baseline: ½ (accuracy given the first hop right) + ½ (given it wrong). The
    second term is the target-guess term: what a wrong first hop still gets right;
  - the mass on the true frontier per k (softmax over the node tokens; its lowest over
    k = 1 … d + 1), and while |F| = 2 its split between the path node and the dead end's node.
- **Chain of thought:** answer accuracy, exact trace, tokens (= passes) per answer next to the
  data's and 2d + ℓ + 1, and S's d + 1 iterations; the accuracy by ℓ.

### Predictions, stated before running

- **H:** at d ≥ 2, accuracy near the guessing baseline (about 0.5 plus the target-guess term) for
  ℓ longer than its measured lookahead; higher only for short ℓ. Reported: H's first hop by ℓ.
- **S:** ≥ 0.9 at every trained depth in ≥ 2 of 3 seeds, with ≥ 0.9 of the mass on the true
  frontier at every hop.
- **Chain of thought (dfs_term, here dfs_dead):** ≥ 0.9 at the trained depths, at about
  2d + ℓ + 1 tokens per answer, against S's d + 1 iterations.

### Plan check: what is ill-defined or confounded

- **Depth 1 has no branch** (above). The stage 1 check is a b = 1 check for every condition.
- **H's lookahead may cover the trained depths** (the audit: ℓ ≤ 3 there, resolved by 3 hops).
  Then H can pass every stage without exploring, and its prediction is tested only where ℓ
  exceeds its lookahead, at d ≥ 5 if the lookahead is 3 hops.
- **H past a wrong first hop:** at b_ℓ its next node is undefined (⊥ was never a training target).
  - If it then guesses a listed target, as the control's s1 did, the baseline gains ½ × ⅛.
  - The accuracy given a wrong first hop shows it.
- **S-TF against H-TF** differs in what is handed over (the frontier against the path node), and
  in the per-iteration label (uniform over the frontier against the path node). Both are
  teacher-forced; neither gets a gradient across iterations.
  - This is the comparison asked for. S-TF is not the earlier S, which backpropagated through
    every iteration with no teacher.
- **Chain of thought explores in edge order** and never needs to hold two candidates. It pays in
  tokens instead: the backtrack and the dead end written out.
- **Chain of thought gets the same mask as the loops,** so only the format differs. In stage A it
  ran with plain causal attention. With the mask, a decode pass reads an edge only through the
  query and trace tokens, as the loops' iterations do.
- **Not comparable with the b = 1 frozen runs:** the edge count, the isolated target list and the
  ⊥ edges all differ.

### Implementation

- **The generator** (`dataset_generation`): `dead_end_shorter` (ℓ uniform on 1 … d − 1; b = 1 at
  d = 1; needs uniform_shape), `dead_end_terminals` (`⊥` on dead ends only, padding and filler
  included; allowed with self-loops, not with terminal_edges), the answer format `dfs_dead`; the
  checker for all three (the target's branch strictly longest, one `⊥` per non-target leaf and
  none elsewhere). Off, both flags leave every earlier config's samples and saved config
  unchanged (the per-component reference test).
- **extrap/data.py:** the vocabulary with ⊥ (`vocab_size`); per query the frontier [B, Q, P, F]
  (the path node in slot 0, −1 padding, ⊥ never) and ℓ; the mask `isolation()`.
- **extrap/train_extrap.py:** `--branching 2 --dead_end_shorter --dead_end_terminals
  --isolate_targets --walk_target path | frontier`; the soft labels; `load_init` growing the
  embedding; chain of thought with dfs_dead (loss and check with the mask).
- **extrap/frozen.py:** the soft handoff's frontier teacher.
- **extrap/cot.py:** `decode_trace` (one token per pass, KV cache), `trace_accuracy`.
- **extrap/grid.py:** the branching table (first hop by ℓ, accuracy given the first hop, the
  frontier mass); the trace grid of dfs_dead runs.
- **extrap/audit.py:** the branch-point heuristics (`--branching --dead_end_shorter
  --dead_end_terminals --edges`).

### Sizes and cost (estimates)

**Sizes:**
- The model of the frozen runs plus the ⊥ row: 4,855,040 parameters.
- Batch 128; E = 136, 438 tokens.
- Stages 1–4 at counts D + 1 … 2D + 1; a 30,000-step stage limit.

**Step time:** 438 tokens against 414 (6% longer), so about the frozen runs' 85–118 ms per step
for the loops and the stage A chain of thought's 22 ms on the A100 (plus the mask). The 200-step
bench measures it.

**Per run:**
- A loop that trains like H (about 2,500 steps): about 5 minutes. Like S (13,500–25,000 steps):
  about 25–50 minutes. At the limit in every stage (120,000 steps): about 4 h.
- Chain of thought: 2,000–20,000 steps, about 1–10 minutes; at the limit about 1 h.

**Total:** about 2–4 GPU-h expected; at most about 27 (every run at the limit).

**Commands:**

```bash
# 0. the shortcut audit (CPU; done, passed); exit status 1 if a heuristic is flagged
python -m looped_lm.extrap.audit --preset pilot --branching 2 --dead_end_shorter true \
    --dead_end_terminals true --self_loops true --edges 136
B2="--preset pilot --branching 2 --dead_end_shorter true --dead_end_terminals true --edges 136 \
    --n_offset 1 --self_loops true --edge_isolation true --isolate_targets true"
# 1. the step time of the last stage, S-TF and chain of thought (writes nothing)
sbatch -p "${PART:-l40s}" -J extrap_b2_bench --time=00:20:00 slurm/extrap.sbatch train_extrap $B2 \
    --walk_supervision true --walk_target frontier --frozen_context true --handoff soft \
    --init_from checkpoints/looped_lm/extrap_p1_s0/ckpt_latest.pt --bench_steps 200
sbatch -p "${PART:-l40s}" -J extrap_b2_bench_cot --time=00:20:00 slurm/extrap.sbatch train_extrap $B2 \
    --answer_format dfs_dead --init_from checkpoints/looped_lm/extrap_p1_s0/ckpt_latest.pt --bench_steps 200
# 2. the 9 runs
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_b2_htf_s$s --time=06:00:00 slurm/extrap.sbatch train_extrap $B2 \
        --run_name b2_htf_s$s --seed $s --walk_supervision true --walk_target path \
        --frozen_context true --handoff hard \
        --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
    sbatch -p "${PART:-l40s}" -J extrap_b2_stf_s$s --time=06:00:00 slurm/extrap.sbatch train_extrap $B2 \
        --run_name b2_stf_s$s --seed $s --walk_supervision true --walk_target frontier \
        --frozen_context true --handoff soft \
        --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
    sbatch -p "${PART:-l40s}" -J extrap_b2_cot_s$s --time=02:00:00 slurm/extrap.sbatch train_extrap $B2 \
        --run_name b2_cot_s$s --seed $s --answer_format dfs_dead \
        --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
done
# 3. the reports (the loops' branching table; chain of thought's trace grid)
python -m looped_lm.extrap.grid report checkpoints/extrap/b2_{htf,stf,cot}_s{0,1,2}
```

A run that hits its time limit resumes from its checkpoint when submitted again.

### Result

**Bench (L40S, the last stage):** S-TF 93.0 ms per step, chain of thought 38.1 ms.

| condition | outcome | stopped at (check) | steps | wall clock |
|---|---|---|---|---|
| H-TF | 0 of 3 | stage 3, d ≤ 3 (0.778 / 0.766 / 0.769) | 38,500 / 37,500 / 47,500 | 60 / 58 / 72 min (L40S) |
| S-TF | 0 of 3 | stage 2, d ≤ 2 (0.868 / 0.855 / 0.834) | 30,500 / 30,500 / 31,000 | 54 / 52 / 48 min (A100) |
| Chain of thought | 3 of 3 | completed | 3,500 / 2,500 / 3,000 | 2–3 min (L40S) |

- H-TF passed stage 2 at steps 8,500 / 7,500 / 17,500. Every loop run then reached the 30,000-step
  stage limit.
- **Total:** about 5.9 GPU-h, above the 2–4 expected, because all six loop runs ran to the limit.
- S-TF trained only to d = 2, so its d ≥ 3 below is beyond its training.

**H-TF: the prediction is met, with a 1-hop lookahead.** Ranges over the 3 seeds (grid, n = d + 1):

| d | accuracy | first hop, ℓ = 1 | first hop, ℓ ≥ 2 | acc, first hop right | acc, first hop wrong | guessing baseline | the audit's 1-hop heuristic |
|---|---|---|---|---|---|---|---|
| 2 | 0.997–0.999 | 1.00 | – | 1.000 | – | – | 1.000 |
| 3 | 0.766–0.778 | 0.98–0.99 | 0.48–0.52 | 0.999–1.000 | 0.031–0.041 | 0.515–0.520 | 0.757 |
| 4 | 0.647–0.670 | 0.99 | 0.44–0.51 | 0.995–1.000 | 0.015–0.038 | 0.505–0.519 | 0.667 |
| 5 | 0.620–0.647 | 0.97–0.99 | 0.47–0.53 | 0.997–1.000 | 0.021–0.045 | 0.510–0.522 | 0.618 |
| 8 | 0.592–0.600 | 0.95–0.98 | 0.44–0.58 | 0.996–1.000 | 0.041–0.054 | 0.520–0.525 | 0.576 |

- **The first hop is right for ℓ = 1 and at chance for ℓ ≥ 2,** at every depth and seed.
  - The 2-hop lookahead that d ≤ 3 needs never appeared in 30,000 steps.
  - The 3-hop lookahead that would resolve every trained branch point (the plan check's concern)
    never appeared either.
- **Past the first hop it walks right** (0.995–1.000 given the first hop right).
- **After a wrong first hop it gets 0.015–0.055,** below the ½ × ⅛ the plan check allowed for a
  guessed listed target.
- **So the accuracy is the guessing baseline for ℓ ≥ 2,** and overall it tracks the audit's 1-hop
  heuristic.
- **Training (teacher-forced) shows nothing of this:** accuracy 0.9996–1.000, final loss
  0.0001–0.0014, walk loss 0.037–0.039. The checks, on its own argmax, are what fail.

**S-TF: the prediction is not met.** Ranges over the 3 seeds (grid, n = d + 1; mass: softmax over
the node tokens):

| d | accuracy | frontier mass, lowest over k = 1 … d + 1 | path mass, open | dead-end mass, open |
|---|---|---|---|---|
| 1 | 1.000 | – | – | – |
| 2 | 0.834–0.868 | 0.818–0.847 | 0.486–0.497 | 0.481–0.492 |
| 3 | 0.639–0.651 | 0.632–0.641 | 0.470–0.486 | 0.468–0.493 |
| 4 | 0.590–0.595 | 0.582–0.588 | 0.462–0.487 | 0.458–0.485 |
| 8 | 0.536–0.551 | 0.533–0.549 | 0.448–0.480 | 0.466–0.511 |

- **Neither threshold is met:** below 0.9 at d = 2 in every seed, and the frontier mass falls to
  0.82–0.85 there.
- **While the dead end is open the mass splits evenly, as trained:** 0.45–0.50 on the path node
  and 0.46–0.51 on the dead end's node.
- **The lowest frontier mass is within 0.02 of the accuracy at every depth.** That suggests it is
  at the final hop, where the frontier is {t} alone and the mass has to come back onto the path.
  The grid does not record which k; the diagnostic below reads it per k.
- **Training (teacher-forced) fits:** accuracy 0.998–0.999, final loss 0.007–0.010, walk loss
  0.113–0.117 (soft labels: its floor is the labels' entropy). The failure shows only on its own
  distribution.
- **The result depends on which way the mix leans.** At d = 2, accuracy is 0.992–0.998 when the
  argmax at iteration 2 is the path node, and 0.68–0.74 when it is the dead end's node. The two
  masses differ only slightly (about 0.49 against 0.48).
  - Reading, not tested: the teacher's mix is always exactly even, so the step never trained on an
    uneven one.
- **The grid's first-hop and guessing-baseline columns are not reported for S-TF.** Its argmax at
  the branch is not a decision: it is trained to split ½ / ½.

**Chain of thought: the prediction is met at the trained depths.** Seeds 0 / 1 / 2:

| d | answer | exact trace | tokens (over the ended) | data's trace | 2d + ℓ + 1 | S's iterations d + 1 |
|---|---|---|---|---|---|---|
| 1 | 0.997 / 0.999 / 0.999 | 0.997 / 0.999 / 0.999 | 2.00 | 2.00 | 2.00 | 2 |
| 2 | 0.953 / 0.973 / 0.971 | 0.927 / 0.958 / 0.951 | 5.86 / 5.92 / 5.97 | 5.97 | 6.00 | 3 |
| 3 | 0.954 / 0.950 / 0.972 | 0.928 / 0.929 / 0.949 | 8.38 / 8.40 / 8.45 | 8.44 | 8.46 | 4 |
| 4 | 0.937 / 0.957 / 0.957 | 0.907 / 0.932 / 0.932 | 10.67 / 10.62 / 10.78 | 10.80 | 10.99 | 5 |

- 96–98% of the traces end at d = 2–4. The tokens are counted over those.

**Beyond d = 4 it does not extrapolate** (answer, the fraction that ended, tokens over the ended):

| d | s0 | s1 | s2 | data's trace |
|---|---|---|---|---|
| 5 | 0.001, 0.971, 10.2 | 0.000, 0.709, 10.6 | 0.003, 0.975, 10.2 | 13.4 |
| 6 | 0.000, 0.975, 9.9 | 0.000, 0.040, 9.9 | 0.116, 0.961, 12.4 | 16.0 |
| 7 | 0.002, 0.961, 9.6 | 0.000, 0.001, 12.0 | 0.226, 0.897, 15.2 | 18.4 |
| 8 | 0.003, 0.925, 9.8 | 0.000, 0.000, – | 0.264, 0.867, 17.2 | 21.0 |

- **s0** ends after about 10 tokens at every d ≥ 5, about the length of a d = 4 trace, with a
  wrong answer.
- **s1** mostly never ends from d = 6 on.
- **s2** reaches 0.12–0.26 at d = 6–8. Why was not examined.

**What it says:**
- **The soft frontier did not train past d = 2.** Teacher-forced on the frontier, S-TF stopped at
  the first depth with a branch. H, committing to one node, passed d = 2, where ℓ = 1 is within
  its 1-hop lookahead, and stopped at d = 3.
- **Chain of thought,** serializing the search in edge order with backtracking, learns the trained
  depths in 2,500–3,500 steps. Its traces do not extend past them.
- **Open:** whether S-TF fails at the lookup of a blended query, or at the final step after the
  frontier shrinks. The diagnostic below separates the two.

### Diagnostic on the S-TF checkpoints, and stage A's chain of thought beyond d = 4 (no training)

`branch_diag.py`, one job. The S-TF parts run on `b2_stf_s0`, `_s1` and `_s2`, on the grid's
held-out sets: d 1–8, n 1–36, 1,000 samples, the first query. Every part uses the same weights.

**(1) The support-snapped handoff at inference.**
- **What is handed over:** at each iteration, the nodes whose readout probability (softmax over
  the node tokens) is ≥ τ, as their even mix rescaled as in training. If no node passes, the
  argmax node alone.
- **τ:** 0.2, plus 0.1 and 0.3.
- **Reported:**
  - the accuracy per depth (n = d + 1 and n = 36), next to S's own (the grid's);
  - per hop k, how often the snapped support equals the true frontier F_{k−1}, pooled over k as
    well, where F_{k−1} has two nodes and where it has one;
  - the mean support size.

**(2) The exact teacher mix handed over (the oracle):** the even mix of F_{k−1}, as in training.
- **Reported:** the accuracy per depth.
- **Also, per k,** the mass on the true frontier, against S's own: the step's accuracy on exact
  inputs.

**(3) Attention at the hop after the branch** (iteration 3, handed iteration 2's mix of a_1 and
b_1), on S's own forward, at every d ≥ 2.
- **Measured:** the query's attention mass on the path edge (`a_1 > a_2`, its three tokens) and on
  the dead end's (`b_1 > b_2`, or `b_1 > ⊥` when ℓ = 1).
  - Per core layer, the coda layer added; heads pooled and each head.
- **Binned by** r = p(a_1) / (p(a_1) + p(b_1)) in the handed-over vector. Bins: 0–0.3, 0.3–0.45,
  0.45–0.5, 0.5–0.55, 0.55–0.7 and 0.7–1.
- **Also:** the least-squares slope of the path edge's share on r, over every sample, and the
  split by ℓ = 1 and ℓ ≥ 2.
- **Reading:**
  - a share proportional to r (slope near 1, intercept near 0) is a superposition lookup;
  - a share collapsing toward the larger is softmax choosing;
  - a flat share is attention that ignores the mix.

**(4) S's own mass per category and k** (softmax over the node tokens and ⊥; with
j = min(k − 1, d), each token counted once, in this order):
- the path node a_j;
- the dead end's node b_j (while j ≤ ℓ);
- ⊥;
- the previous node: a_{j−1}, and b_{j−1} where it exists;
- another node of x's two branches (added, so that the categories cover every token);
- another listed target;
- off the path.

Reported per k = 1 … d + 1, holding (k = d + 2 … 36) as their mean, and at the iteration after the
dead end ends (k = ℓ + 2).

**(5) Stage A's chain of thought** (`cot_s0`–`_s2`: path_sep, b = 1, no mask, no self-loops) on its
own b = 1 held-out sets to d = 12. Greedy decoding, at most 2d + 4 nodes.
- **Reported:**
  - accuracy, exact path, ended;
  - nodes and tokens written;
  - how the others end:
    - past the target (the whole path written, not ended there);
    - short (ended on a path node before t);
    - left the path, then ended on another listed target, on another node, or never;
  - the mean right prefix of the samples not right.
- **Next to it:** H's walk to d = 12 (`frozen_hard_s0`–`_s2`: accuracy at n = d + 1 and walk
  through, from their grids). H's data has self-loops and the edge mask, chain of thought's has
  neither: the same task, other samples.

**How it will be read** (set before submitting):
- **d = 2 is the test.** S-TF trained only to d = 2, so at d ≥ 3 its step is untrained, even with
  exact inputs.
- **The snapped handoff at ≥ 0.95 at d = 2:** the fix on the feedback side works.
  - Next step: resume S-TF's curriculum from its checkpoints, with the snapped handoff in the
    stage checks and at inference. Training stays teacher-forced.
- **Snapping doesn't help, but the teacher mix does:** the predicted support is wrong. Read the
  support-match rates.
- **Neither helps at d = 2:** balance isn't the cause. Read the attention slope: near 1 is
  proportional retrieval, which rules out collapse.

**Cost:** S-TF, per run, 8 depths × 5 handoffs, one pass each to n = 36 over 1,000 samples. The
soft_diag job (108 such passes) took under 2 minutes on the A100. Chain of thought: 12 depths, at
most 28 decoding passes each. Minutes in all; a 45-minute limit.

```bash
sbatch -p "${PART:-l40s}" -J extrap_branch_diag --time=00:45:00 slurm/extrap.sbatch branch_diag \
    --stf checkpoints/extrap/b2_stf_s0 checkpoints/extrap/b2_stf_s1 checkpoints/extrap/b2_stf_s2 \
    --cot checkpoints/extrap/cot_s0 checkpoints/extrap/cot_s1 checkpoints/extrap/cot_s2 \
    --h checkpoints/extrap/frozen_hard_s0 checkpoints/extrap/frozen_hard_s1 checkpoints/extrap/frozen_hard_s2 \
    --out checkpoints/extrap/branch_diag.json
python -m looped_lm.extrap.branch_diag --out checkpoints/extrap/branch_diag.json --report
```

The JSON is rewritten after each run (`"complete": false` until the last). The log has every table.

**Result** (job log; 3 minutes on the A100). Seeds 0 / 1 / 2.

**At d = 2, the test: the snapped handoff at τ = 0.1 passes in 3 of 3 seeds** (accuracy at
n = d + 1):

| handoff | accuracy |
|---|---|
| own (the grid's) | 0.867 / 0.848 / 0.835 |
| the exact teacher mix | 0.989 / 0.993 / 0.983 |
| snap τ = 0.1 | 0.975 / 0.979 / 0.970 |
| snap τ = 0.2 | 0.917 / 0.912 / 0.905 |
| snap τ = 0.3 | 0.817 / 0.820 / 0.793 |

- **By the reading set before submitting,** the first case holds at τ = 0.1 and not at τ = 0.2,
  the value named as main.
- **Why τ matters (measured):** the snapped support equals F_1 = {a_1, b_1} at the branch in
  0.958–0.973 of samples at τ = 0.1, 0.803–0.824 at 0.2 and 0.577–0.588 at 0.3. At the final hop
  (k = 3), it equals {t} in 0.960–0.976 at τ = 0.1.
- **S's own missing mass at d = 2 is all at the final hop:**
  - 0.815–0.845 on t, 0.076–0.092 on another listed target, 0.079–0.091 off the path;
  - while holding, 0.133–0.157 on other targets;
  - ⊥ 0.000 and the previous node ≤ 0.002 at every depth and k.

**S's split is even only on average.** Over the samples, the mean split at the branch is about
0.49 / 0.48, with 0.97–0.98 of the mass on {a_1, b_1}. Per sample,
r = p(a_1) / (p(a_1) + p(b_1)) is below 0.3 in 20–21% of samples and above 0.7 in another 20–22%.

**Core layer 1 does the lookup and amplifies the imbalance; it doesn't take the winner** (the
attention at iteration 3, d ≥ 2, 7,000 samples per seed):
- All four heads put 0.59–0.74 of their mass on the two edges.
- The path edge's share of that mass rises with r with a slope of 1.36–1.43 and an intercept of
  −0.17 to −0.22. At r ≈ 0.2 it is 0.07–0.09; at r ≈ 0.8, 0.92–0.94; near r = 0.5 it tracks r.
  The same holds for ℓ = 1 and ℓ ≥ 2.
- In core layer 0 one head per seed tracks r (shares 0.16–0.84), with 0.02–0.06 of its mass on the
  edges; the other heads are flat. The coda puts about 0 on them.
- Reading, not tested: when the mix leans to b_1, the lookup mostly retrieves `b_1 > ⊥`. ⊥ is
  never in the frontier, so the output leaks to other targets and off the path. An even mix
  (oracle, or snapped) avoids it.
- **Revised by the α sweep** ("The blend at the fork"): "amplifies the imbalance" doesn't hold near
  balance. There the path edge's share goes from about 0.42 to 0.58 for α from 0.4 to 0.6, while the
  readout switches; the switch happens after core layer 1's attention.

**At d ≥ 3** (beyond S-TF's training for every handoff):
- **The exact teacher mix:** 0.992–1.000 at n = d + 1, at every d = 3–8, with a step trained only
  to d = 2.
  - That accuracy reads one step, from the exact F_{d−1} to t.
  - Per k, the oracle's mass on the true frontier averages 0.91–0.95. It is lowest at k = 3, at
    0.80–0.84: the hop from {a_1, b_1} to F_2, which at d = 2 was always {t}.
  - So even with exact inputs, the untrained readouts of the intermediate frontiers leak.
- **The snapped handoff (τ = 0.1) does not carry over:** 0.757–0.776 at d = 3, 0.654–0.672 at
  d = 4, 0.518–0.552 at d = 8 (own: 0.541–0.554).
  - Its support equals F_2 at k = 3 in 0.53–0.58 of samples at d = 3.
  - Pooled over the open hops, 0.29–0.31 at d = 8.
- **S's own readout leaks about 0.2 at the untrained hops.**
  - At d = 3, k = 3: 0.55 on the path node, 0.20–0.23 on the dead end's node (about 0.25
    expected), 0.08–0.09 on other targets, 0.13–0.14 off the path.
  - At the iteration after the dead end ends (d ≥ 3): 0.49–0.59 on the path, 0.19–0.26 on other
    targets, 0.19–0.24 off.
  - While holding: 0.34–0.45 on other targets.

**Stage A's chain of thought stops by length, on correct path nodes** (b = 1, its own held-out sets
to d = 12):

| | trained (d ≤ 4) | beyond |
|---|---|---|
| s0 | 0.945–0.995 | 0.246 at d = 5, ≤ 0.023 from d = 6; it writes 4.2–4.4 nodes |
| s1 | 0.947–0.983 | 0.916 / 0.722 / 0.889 at d = 5 / 6 / 7, ≤ 0.020 from d = 8; it writes about 6.7 nodes |
| s2 | 0.966–0.992 | ≤ 0.001 from d = 5; it writes 3.94–3.98 nodes |

- **Past its reach, 0.94–0.99 of the traces end "short":** they stop on a correct path node
  before t, after about as many nodes as trained (s1: about 7).
  - The right prefix of the samples not right is that long (s0 4.1–4.2, s1 6.6–6.7, s2 3.9).
  - Leaving the path is at most 0.03 at any depth.
- **s1's dip at d = 6 is the reverse:** 0.20 write the whole path and don't end at t.
- **H** (b = 1, frozen, hard handoff) walks every depth: 0.938–0.999 at d = 1–12, with complete
  walks (36 of 36 iterations).
- In this setting the loop, which halts by holding the target as a fixed point, extrapolates, and
  chain of thought, which halts after about its trained length, does not.
  - Chain of thought here had none of the usual help for length generalization.
  - The b = 2 chain of thought's s0 (ending after about 10 tokens past d = 4) fits the same
    pattern.

**τ = 0.1 from now on.**
- It was chosen after these results, for the measured reason: at τ = 0.2 the snapped support drops
  a true frontier node at the branch in about 20% of samples.
- It is not tuned again.

### S-TF resumed with the snapped handoff (3 of 3)

**What follows by the reading above:** resume S-TF's curriculum from its checkpoints, with the
snapped handoff in the stage checks and at inference. No design change.

**Runs:** `b2_stfsnap_s0`–`_s2`.
- **Weights:** each from its S-TF run's last checkpoint (`b2_stf_s<seed>/ckpt_latest.pt`, step
  30,500 / 30,500 / 31,000).
- **Optimizer:** a fresh one with the same warmup (`--init_from`, the trainer's way to start from
  weights).
- **Stages:** 2, 3 and 4 (`--stages 2,3,4`), each with its own new training stream.

**Training is unchanged:** teacher-forced on the even frontier mix, the soft labels, the same
counts, threshold and 30,000-step stage limit.

**The snapped handoff** (`--eval_snap 0.1`, τ = 0.1 fixed) is used in the stage checks and the grid.
- **The grid also holds** the own soft handoff's accuracy, walk and branch table (`own`).
- **Per k, how often the snapped support equals F_{k−1},** to d = 8.
- The report prints the snapped and own accuracy at n = d + 1 side by side, and the support match
  per hop.

**Predictions, stated before running:**
- **Stage 2 (d ≤ 2) passes at its first checks.** The diagnostic's snapped d = 2 is 0.970–0.979 at
  n = 3 and at n = 36. The first check is at step 500, inside the new warmup.
- **Stages 3 and 4 pass within the stage limit in ≥ 2 of 3 seeds.**
- **Reported:** snapped accuracy and support match per hop to d = 8, with the own handoff
  alongside.

**Plan check:**
- **Training at d = 3–4 is what should fix the leak** of the readout at those hops. The diagnostic
  measured it even with exact inputs (oracle frontier mass 0.80–0.84 at k = 3).
- **Training and checks now hand over the same form,** an even mix over a set. Training's set is
  the true frontier, the checks' the predicted support. S's own handoff, an uneven mix, is never
  trained on.
- **Not a clean resume:** the optimizer state and the step count restart, and the batches are new.
  The original runs spent 30,000 steps at stage 2 already.
- **τ is not tuned again,** whatever these runs give.

**Cost** (S-TF: 93 ms per step at the last stage on L40S; about 100 ms per step with the checks on
the A100, from the original runs):
- **Per run:**
  - stage 2 at its first check: about 1 minute;
  - stages 3–4 like the b = 1 soft runs (13,500–25,000 steps): 25–45 minutes;
  - both at the limit: about 1.7 h, plus the two grids (snapped and own, a few minutes).
- **Total:** about 0.5–2.5 GPU-h expected; at most about 7.5 (every stage at the limit, 90,000
  steps a run). The time limit is 4 h.

```bash
B2="--preset pilot --branching 2 --dead_end_shorter true --dead_end_terminals true --edges 136 \
    --n_offset 1 --self_loops true --edge_isolation true --isolate_targets true"
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_b2_stfsnap_s$s --time=04:00:00 slurm/extrap.sbatch train_extrap $B2 \
        --run_name b2_stfsnap_s$s --seed $s --stages 2,3,4 --walk_supervision true --walk_target frontier \
        --frozen_context true --handoff soft --eval_snap 0.1 \
        --init_from checkpoints/extrap/b2_stf_s$s/ckpt_latest.pt
done
python -m looped_lm.extrap.grid report checkpoints/extrap/b2_stfsnap_s{0,1,2}
```

**Result.** Seeds 0 / 1 / 2; 7 / 6 / 4 minutes on an H100, about 0.3 GPU-h in all, below the
estimate.

**Both predictions are met.** Stage checks on the snapped handoff (threshold 0.90):

| stage | passed at step | check |
|---|---|---|
| 2 (d ≤ 2) | 500 / 500 / 500, the first check | 0.994 / 0.989 / 0.987 |
| 3 (d ≤ 3) | 3,000 / 2,500 / 1,500 | 0.900 / 0.912 / 0.902 |
| 4 (d ≤ 4) | 6,000 / 4,500 / 3,000 | 0.916 / 0.905 / 0.901 |

- Stages 3 and 4 took 1,000–3,000 steps each, against the 30,000-step limit.
- Each passed at the first check that reached 0.90, after a steady climb. The margins are small,
  and each run stopped when stage 4 passed.

**Accuracy at n = d + 1** (ranges over the seeds; the earlier rows from the S-TF result and the
diagnostic):

| d | snapped | own soft handoff | S-TF before: own | diagnostic: snapped |
|---|---|---|---|---|
| 2 | 0.990–0.997 | 0.929–0.934 | 0.834–0.868 | 0.970–0.979 |
| 3 | 0.945–0.959 | 0.788–0.804 | 0.639–0.651 | 0.757–0.776 |
| 4 | 0.901–0.916 | 0.696–0.731 | 0.590–0.595 | 0.654–0.672 |
| 5 | 0.846–0.865 | 0.641–0.682 | – | – |
| 6 | 0.816–0.839 | 0.611–0.626 | – | – |
| 7 | 0.771–0.794 | 0.589–0.615 | – | – |
| 8 | 0.769–0.784 | 0.598–0.618 | 0.536–0.551 | 0.518–0.552 |

- **Past d = 4 (untrained)** the snapped accuracy falls about 0.03 per depth. None of d = 5–8
  reaches the threshold.
- **Holding works:** at n = 36, d = 8 gives 0.784–0.792.
- **The own handoff improved too,** but stays 0.14–0.22 below the snapped one from d = 3 on.

**How often the snapped support equals F_{k−1}:**

| d | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | k = 7 | k = 8 | k = 9 | two-node hops | one-node hops |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.993–0.999 | 0.847–0.863 | 0.829–0.855 | 0.899–0.915 | | | | | 0.859–0.878 | 0.950–0.956 |
| 8 | 0.991–0.996 | 0.801–0.820 | 0.696–0.731 | 0.656–0.682 | 0.649–0.671 | 0.677–0.683 | 0.715–0.719 | 0.768–0.784 | 0.664–0.687 | 0.858–0.865 |

- **The match is lowest in the middle hops and recovers at the end.** The errors pile up while the
  dead end is open.
- **At d ≤ 8, the accuracy at n = d + 1 is within 0.01 of the match at the last hop.**
- **At the trained d = 4,** the match at k = 3–4 is 0.83–0.86, while the accuracy is 0.90–0.92.
  So some wrong supports still end at t; a dropped dead-end node, for example, does no harm. The
  exact match is the stricter measure. Which errors do no harm was not measured.

**Not a clean resume,** as planned: the original runs had spent 30,000 steps at stage 2 before
this.

### Halting by fixed point, and the path node kept (no training)

`halt_diag.py`, one job, on the grid's held-out sets (1,000 samples, the first query, one pass to
n = 36 per depth):
- **H** (`frozen_hard_s0`–`_s2`, b = 1), on its own argmax, d = 1–12;
- **S, snapped** (`b2_stfsnap_s0`–`_s2`, b = 2), τ = 0.1 from their config, d = 1–8.

The decoded node at iteration k is the argmax over the node tokens (the node H hands over).

**(1) The path node kept** (S, snapped). Dropping the path node from the support is the harmful
error; dropping the dead end's node is harmless.
- Per k = 1 … d + 1: the rate at which the path node a_{k−1} (x at k = 1, t at k = d + 1) is in
  the snapped support, next to the rate at which the support equals F_{k−1}.
- Both pooled over the hops whose F_{k−1} has two nodes, and over those with one.
- The product of the per-k kept rates over k = 1 … d + 1, against the accuracy at n = d + 1. Also
  the rate at which it is kept at every one of those k in the same sample: the product assumes
  the hops independent.

**(2) Halting by fixed point,** run to n = 36:
- **H:** stop at the first k ≥ 2 whose decoded node equals iteration k − 1's; the answer is that
  node.
- **S, snapped:** stop at the first k ≥ 2 whose snapped support is a single listed target, equal
  to iteration k − 1's; the answer is that target.
- **Neither stops by n = 36:** the answer is the decoded node at n = 36, counted apart.
- **Per depth:**
  - the accuracy, the fraction stopped and the mean stopping iteration over those;
  - the errors split into stopped on a wrong fixed point, and never stopped (and wrong at n = 36);
  - next to them the decoded node's accuracy at the fixed count n = 9 (the largest training count)
    and at n = d + 1 (the oracle count), and the grid's readout (argmax over the vocabulary) at
    n = d + 1.

**Plan check:**
- **A right stop is at k = d + 2:** the fixed point needs one iteration to be confirmed.
- **The fixed count:** for H at d ≥ 9, n = 9 is short of d + 1, so it cannot reach the target.
  S's depths stop at 8, so its fixed count differs from the oracle only by holding.
- **H's rule stops on any repeated node,** a listed target or not. At b = 1 only the targets have
  self-loops, so a right walk repeats no node before t. Derailing onto another listed target
  holds there, a wrong fixed point.
- **S's rule needs a single listed target,** so a support stuck elsewhere runs to n = 36 and
  counts as never stopped.
- **"Kept" ignores extra nodes:** a support with the path node and a wrong node counts as kept.
  The product against the accuracy shows whether the extras cost.

**Cost:** 60 passes (3 runs × 12 depths, 3 × 8) to n = 36 over 1,000 samples. `branch_diag`'s job
(120 such passes, the attention probe and chain of thought's decoding) took 3 minutes on the A100.
Minutes in all; a 30-minute limit.

```bash
sbatch -p "${PART:-l40s}" -J extrap_halt_diag --time=00:30:00 slurm/extrap.sbatch halt_diag \
    --h checkpoints/extrap/frozen_hard_s0 checkpoints/extrap/frozen_hard_s1 checkpoints/extrap/frozen_hard_s2 \
    --snap checkpoints/extrap/b2_stfsnap_s0 checkpoints/extrap/b2_stfsnap_s1 checkpoints/extrap/b2_stfsnap_s2 \
    --out checkpoints/extrap/halt_diag.json
python -m looped_lm.extrap.halt_diag --out checkpoints/extrap/halt_diag.json --report
```

The JSON is rewritten after each run (`"complete": false` until the last). The log has every table.

**Result** (2 minutes on the A100). The decoded node's accuracy at n = d + 1 equals the grid's
readout in every cell.

**H at b = 1: halting by fixed point matches the oracle count.**
- Within 0.002 of the accuracy at n = d + 1, at every depth and seed: 0.937–0.968 at d = 9–12.
- It stops in 0.995–1.000 of samples, at d + 2 within ±0.14 on average.
- The errors are wrong fixed points (0.003–0.062). Never stopped: at most 0.005, never right.
- The fixed count n = 9 equals the oracle within 0.002 to d = 8, and gives 0.000–0.003 at d ≥ 9.

**S, snapped, at b = 2: halting is at or above the oracle count** (ranges over the seeds):

| d | halting | oracle n = d + 1 | fixed n = 9 | stopped | mean stop k − (d + 2) | wrong fixed point | never, wrong |
|---|---|---|---|---|---|---|---|
| 2 | 0.992–0.996 | 0.991–0.997 | 0.992–0.996 | 0.998 | 0.01–0.02 | 0.002–0.008 | 0.000–0.002 |
| 3 | 0.952–0.959 | 0.945–0.958 | 0.951–0.959 | 0.992–0.995 | 0.07–0.14 | 0.035–0.045 | 0.003–0.007 |
| 4 | 0.907–0.921 | 0.902–0.914 | 0.906–0.920 | 0.986–0.992 | 0.13–0.25 | 0.071–0.080 | 0.008–0.014 |
| 5 | 0.863–0.878 | 0.849–0.865 | 0.859–0.873 | 0.979–0.988 | 0.21–0.40 | 0.109–0.125 | 0.009–0.019 |
| 6 | 0.829–0.856 | 0.815–0.844 | 0.821–0.851 | 0.974–0.985 | 0.24–0.54 | 0.131–0.149 | 0.013–0.025 |
| 7 | 0.794–0.807 | 0.774–0.794 | 0.776–0.800 | 0.973–0.980 | 0.21–0.71 | 0.173–0.181 | 0.020–0.025 |
| 8 | 0.788–0.794 | 0.771–0.786 | 0.771–0.786 | 0.979–0.986 | 0.16–0.47 | 0.189–0.197 | 0.013–0.019 |

- **Halting exceeds the oracle by up to 0.020 at d = 5–8:** iterating past d + 1 recovers some
  samples, as the grid's n = 36 showed.
- **The errors are mostly wrong fixed points,** another listed target held. Never stopped and
  right: at most 0.003.

**The path node kept, and a correction.**
- **On the hops whose F_{k−1} has two nodes, the path node is kept more often than the support
  matches:** at d = 8, 0.82–0.84 against 0.66–0.69. On the one-node hops: 0.86–0.87 both.
- **The per-k kept rate is (nearly) cumulative:** a sample that drops the path node mostly stays
  without it.
  - The product of the per-k rates therefore counts each drop again at every later hop. It was
    the wrong measure: 0.21–0.24 at d = 8.
  - The right measure is the rate kept at every hop in the same sample: within 0.016 of the
    accuracy at n = d + 1 at every depth and seed (d = 8: 0.761–0.770 against 0.771–0.786).
- **Not exactly cumulative: some path nodes return.**
  - The kept rate at k = d + 1 exceeds the rate kept at every hop by up to 0.017 (d = 8:
    0.010–0.017).
  - The kept rate rises from k = d to k = d + 1 at every d ≥ 4.
- **Dropping the path node is the harmful error,** as assumed: the rate kept at every hop
  accounts for the accuracy, the exact support match does not.

**Survival per hop: kept at k over kept at k − 1** (ranges over the seeds). This is
P(kept at k | kept at k − 1) only where no path node returns; returns push it up, above 1 at the
last hop.

| d | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | k = 7 | k = 8 | k = 9 |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.995–0.999 | 0.996–0.999 | | | | | | |
| 3 | 0.996–0.998 | 0.949–0.963 | 0.998–1.004 | | | | | |
| 4 | 0.997–0.999 | 0.928–0.939 | 0.969–0.975 | 1.001–1.003 | | | | |
| 5 | 0.995–0.998 | 0.913–0.929 | 0.948–0.952 | 0.982–0.985 | 1.005–1.013 | | | |
| 6 | 0.997–0.999 | 0.913–0.929 | 0.935–0.950 | 0.965–0.971 | 0.988–0.994 | 1.004–1.011 | | |
| 7 | 0.993–0.999 | 0.896–0.918 | 0.921–0.937 | 0.959–0.966 | 0.968–0.981 | 0.986–0.991 | 1.010–1.017 | |
| 8 | 0.995–1.000 | 0.901–0.916 | 0.927–0.938 | 0.953–0.964 | 0.967–0.977 | 0.971–0.996 | 0.986–0.993 | 1.013–1.015 |

**Pooled by hop type:**
- **(a) The hop after the branch** (k = 3, handed the mix of a_1 and b_1). Every sample has it,
  so the cell is the pool:

  | d | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|
  | s0 | 0.996 | 0.955 | 0.939 | 0.913 | 0.915 | 0.896 | 0.916 |
  | s1 | 0.998 | 0.949 | 0.936 | 0.918 | 0.929 | 0.918 | 0.909 |
  | s2 | 0.999 | 0.963 | 0.928 | 0.929 | 0.913 | 0.898 | 0.901 |

  At d = 2, k = 3 is also the last hop, onto {t}.
- **(b) Other hops with two frontier nodes, and (c) hops with one: not separable from this
  JSON.**
  - The cells k = 4 … d mix samples whose dead end is still open with samples whose dead end has
    ended. The JSON keeps the per-k kept rate over all samples, not by frontier size.
  - **Pure cells only:** k = 2 (handed {x}, reading the two nodes of F_1) at 0.993–1.000; k = d + 1
    (reading {t}) at 0.998–1.017, where the returns land.
  - **An estimate, not a measurement:** regressing the ratio on the fraction of samples whose
    F_{k−1} has two nodes, over the cells k = 4 … d of d = 4–8 (15 per seed), gives
    0.897–0.911 for two nodes and 1.004–1.012 for one. The residual SD is 0.005–0.008. It
    assumes that survival depends on the hop type only, and that the open fraction among the
    kept samples is the overall one.
  - The exact pools need per-sample counts by hop type: a small addition to `halt_diag.py` and
    a 2-minute rerun (not done).

## More forks: wider frontiers (wider costs more, 3 of 3)

**Question:** with forks along the path and in the dead ends, the frontier holds up to four nodes.
Does the snapped loop pay per hop for the wider frontier, or only for its forks, as measured at one
fork?

### The shapes: fork trees

**A component is a binary tree** (`--fork_tree true`, `dataset_generation/fork_tree.py`):
- **Four shapes,** with 2–4 leaves: S2 (one fork), S3 (a fork under one child), S4b (a fork under
  each child), S4c (three nested forks). A fork's internal child is one node at the next depth,
  itself a fork, so a shape's forks sit at depths 0, 1, 2 by their level.
- **A fair coin at each fork picks the path's child.** The two children of every path fork are
  alike in distribution: a dead side forks with the same statistics as the path's side, its
  forks being **decoy forks** whose branches all end in ⊥.
- **Leaves:** the target's leaf is a chain to depth d (then its self-loop). A dead leaf leaving a
  fork at depth j has length ℓ uniform on 1 … d − 1 − j, then `> ⊥`: every dead end ends before
  the target's depth.
- **Forks at depths ≤ d − 3 only,** so a path child's successor is never the target (a one-hop cue).
  Feasible shapes, uniform over them: d ≤ 2 a chain (no fork); d = 3 S2; d = 4 S2, S3, S4b; d ≥ 5
  all four.
- **The frontier is at most four nodes.**
- **Unchanged:** `uniform_shape`, random edge order, the masks, ⊥ never in the frontier.

**Hops per query, by type and the width of F_{k−1}** (expected counts, exact over the shapes; hop
types as `halt_diag.py`'s: k2 the hop to x's two children, after the first lookup after a path
fork, multi the other hops reading two or more nodes, one the hops reading one):

| d | k2 | after: 1 / 2 / 3 / 4 | multi: 2 / 3 / 4 | one |
|---|---|---|---|---|
| 3 | 1.00 | 0.50 / 0.50 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 1.00 |
| 4 | 1.00 | 0.21 / 0.49 / 0.43 / 0.38 | 0.19 / 0.04 / 0.00 | 1.26 |
| 5 | 1.00 | 0.11 / 0.41 / 0.67 / 0.38 | 0.54 / 0.24 / 0.11 | 1.55 |
| 6 | 1.00 | 0.07 / 0.37 / 0.69 / 0.43 | 0.93 / 0.43 / 0.17 | 1.91 |
| 7 | 1.00 | 0.06 / 0.35 / 0.69 / 0.47 | 1.29 / 0.64 / 0.26 | 2.25 |
| 8 | 1.00 | 0.04 / 0.33 / 0.69 / 0.50 | 1.65 / 0.85 / 0.35 | 2.59 |

- **Width 3 and 4 first occur at d = 4,** almost all in after hops. At d = 4, the hop after the fork
  at x (k = 3, from the blend {a_1, c_1}) reads F_2 of width 2 (S2, ℓ ≥ 2: 0.28 of the queries),
  3 (S3: 0.28) or 4 (S4b: 0.33). This is the primary test's cell.
- **Forks on the path per query:** d = 3 one; d = 4 one or two (1/2 each); d ≥ 5 one (1/2), two
  (7/16), three (1/16).

**Edge budget, sized for d = 8:**
- A component costs 18.8 edges on average at d = 8 (counting each `> ⊥`), at most 30.
- 8 components at their largest and the 8 self-loops make **E = 248, 774 tokens at every depth**
  (single fork: 136, 438). Phase 1 trained on 100–1,600 tokens.

**Chain of thought's trace** (`dfs_dead` over the tree, `formats.dfs_dead_tree`): depth-first in
edge order, a dead leaf written to its end as `… > ⊥ <bt>`, the walk resuming at the deepest node on
the route with a child not yet visited, ending at the target. Mean tokens per query (300 samples)
1.0 / 3.0 / 7.7 / 12.8 at d = 1–4, 25.8 at d = 8 (single fork at d = 4: 11.0).

### The shortcut audit (passed)

`audit.py --fork_tree true`, every training stage and test depth 1–8, 2,000 samples per set.
- **The existing heuristics** (target choice): none flagged, largest z +2.3 against 3.52.
- **At every fork of the path** (which child is the path's; chance 0.5), all at chance, with the
  heuristics that read one hop: edge order, first mention, loop and dead-end proximity, the child
  with more outgoing edges (`out_edges`, ⊥ and self-loops counted), the child whose successor is a
  target, the child with a self-loop. Largest z +2.6 (self-loop at d = 3, ties).
- **⊥ at one hop** (lookahead_1, not flagged), by the other child's dead-end length: ℓ = 1 1.000,
  ℓ ≥ 2 0.486–0.506, decoy fork 0.499. It is above chance only where the other child's successor
  is ⊥.
- **⊥ at two and three hops** (lookahead_2/3, not flagged) is above chance also at decoy forks
  (0.667, 0.725): the decoy's leaves end in ⊥ within reach, the path's side never does. The same ⊥
  cue at a longer range, as at one fork.

**Right at every fork of a query (per query):** a committing policy that picks the leaf side gains
from a selection effect. Taking a forking child implies another fork ahead on the path, so a policy
choosing leaves wins the short-path queries. Every heuristic is at chance at each fork; per query,
exact over the shapes:

| policy | d = 3 | d = 4 | d = 5–8 |
|---|---|---|---|
| random at every fork | 0.500 | 0.375 | 0.367 |
| the child with fewer outgoing edges | 0.500 | 0.417 | 0.437–0.438 |
| the child with more outgoing edges | 0.500 | 0.333 | 0.281 |

It carries no information about the correct child at any fork. S-TF's teacher is the even
frontier at every hop and chain of thought explores in edge order, so neither trained condition
has an incentive to use it; S's tilt is measured (below).

### H: the committing baselines (analytic, no training)

Right at every fork of the path or the query fails (H-TF after a wrong first hop: 0.015–0.055).
Exact over the shapes:

| d | 1–2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| H: ⊥ at one hop, else a guess | 1.000 | 0.750 | 0.514 | 0.456 | 0.434 | 0.421 | 0.413 |
| H + fewer outgoing edges (the best committing policy on local information) | 1.000 | 0.750 | 0.556 | 0.530 | 0.508 | 0.495 | 0.486 |

### Conditions (3 seeds each)

- **S-TF, snapped:** `b2_mf_stf_s0`–`_s2`, from `b2_stfsnap_s<seed>`. Training unchanged,
  teacher-forced on the even mix of the frontier, now up to four nodes. The checks and the grid use
  the snapped handoff, τ = 0.1, fixed.
- **Chain of thought:** `b2_mf_cot_s0`–`_s2`, from `b2_cot_s<seed>`, `dfs_dead` over the tree.
- **H:** the analytic baselines above.
- **The curriculum:** stages 3 and 4 only (`--stages 3,4`; each samples d = 1 … D_s), D_train = 4,
  the same counts, from the single-fork checkpoints, for both conditions. Stage 3 doubles as a
  warm-up on the longer sequences. Stages 1–2 would hold no fork (d ≤ 2 is a chain).
- **A fixed budget of 6,000 steps per stage** (`--stage_budget true --stage_steps 6000`): the checks
  are logged and do not gate (the prediction itself puts d = 4 below 0.9). The grid is the last
  stage's at the end of its budget.
- **The grid** to d = 8 and n = 36, and for S `halt_diag.py` on the final checkpoints (4,000
  samples per depth): halting by fixed point, survival per hop by type, width and k, the width
  test, the tilt.

### Step 0: the exact single-fork pools (no training; done)

`halt_diag.py` counts per sample, at each hop k, kept at k − 1 and kept at k, by hop type (k2,
after, multi, one), k and width; k = 2 is its own type (0.993–1.000 at one fork, it would bias the
multi pool). Rerun on `b2_stfsnap_s0`–`_s2`, 4,000 samples per depth, n to 36
(`halt_diag_pools.json`, L40S).

**Survival per hop, P(kept at k | kept at k − 1), by type** (the range over the 3 seeds; at one
fork every multi hop reads two nodes):

| d | k2 | after | multi | one |
|---|---|---|---|---|
| 1 | | | | 1.000 |
| 2 | 0.997–0.998 | 0.998 | | |
| 3 | 0.997 | 0.943–0.956 | | 0.998–0.999 |
| 4 | 0.996–0.998 | 0.926–0.936 | 0.905–0.920 | 0.997–0.998 |
| 5 | 0.997–0.999 | 0.912–0.923 | 0.903–0.909 | 0.997–0.999 |
| 6 | 0.996–0.998 | 0.912–0.919 | 0.903–0.918 | 0.998 |
| 7 | 0.994–0.998 | 0.899–0.909 | 0.903–0.918 | 0.997–0.998 |
| 8 | 0.993–0.998 | 0.909–0.912 | 0.913–0.918 | 0.998 |

- Pooled over depths, per seed: k2 0.996–0.998, after 0.931–0.935, multi 0.908–0.916, one 0.998.
- Returns (not kept at k − 1, kept at k): at most 0.0022 of the hops.
- The estimate in "Halting by fixed point" (two-node hops 0.897–0.911, one-node 1.004–1.012, from
  ratios of kept rates) is replaced by these counts: the one-node hops are 0.997–0.999, not above 1.
- At 4,000 samples the single-fork accuracy at n = d + 1 is 0.909 / 0.897 / 0.897 at d = 4 (1,000
  samples: 0.914 / 0.907 / 0.902).

### Tests, stated before running

**Primary: survival per hop by frontier width, inside the multi-fork S model.**
- **The cell:** d = 4, the hop after the fork at x (k = 3): the same depth, iteration and hop type,
  the same two-node blend {a_1, c_1} handed over, F_2 of width 2, 3 or 4. About 1,000–1,300 hops
  per width per seed at 4,000 samples (SE about 0.01 per rate at 0.9).
- **Width 3 and width 4 against width 2,** each per seed and pooled, reported separately:
  - **wider frontiers cost more per hop:** width 3 or width 4 below width 2 by more than 0.03
    pooled, and below it in each of the 3 seeds;
  - **no width cost at this resolution:** both within 0.03 pooled;
  - otherwise unresolved.
- **Next to it:** the path node's mean probability by width (against 1/width, the even mix).
- **Secondary:** later hops with wider inputs, the same widths pooled over d ≤ 4 and over d = 5–8,
  per hop type.

**Secondary: the single-fork-based prediction.** S-TF's accuracy at n = d + 1, per depth and seed,
against the product of its single-fork survival per hop type (step 0, the same depth), mapped onto
the fork-tree hops and averaged exactly over the shapes (`halt_diag.fork_tree_prediction`).
- **More than 0.05 below it:** forks along the path and wider frontiers cost more than their hops
  did at one fork.
- **Numbers** (seeds 0 / 1 / 2), from step 0, next to the single-fork model's own accuracy on its
  own task:

  | d | prediction | single-fork accuracy, n = d + 1 |
  |---|---|---|
  | 1 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
  | 2 | — | 0.995 / 0.996 / 0.994 |
  | 3 | 0.943 / 0.938 / 0.951 | 0.942 / 0.939 / 0.952 |
  | 4 | 0.883 / 0.865 / 0.872 | 0.909 / 0.897 / 0.897 |
  | 5 | 0.805 / 0.794 / 0.804 | 0.857 / 0.858 / 0.857 |
  | 6 | 0.768 / 0.754 / 0.738 | 0.838 / 0.831 / 0.811 |
  | 7 | 0.713 / 0.694 / 0.674 | 0.797 / 0.785 / 0.763 |
  | 8 | 0.680 / 0.665 / 0.674 | 0.773 / 0.766 / 0.768 |

  - **d = 2 has none:** on fork trees it is a chain (one-node hops only), a hop type the
    single-fork task at d = 2 doesn't have. At the other depths one-node hops survive at
    0.997–1.000, so the chain costs little; not filled in.
  - **d = 3 is the single-fork task** (S2, one fork at x), so the prediction and the accuracy agree
    to 0.002 per seed.
  - **The prediction at d = 4 is 0.865–0.883,** below the 0.9 threshold (hence no gate). The earlier
    provisional 0.82 was for the old shapes (forks at x, a_1, a_2).

**S's tilt at fork hops:** at the hop reading a path fork's leaf child and forking child (S3's fork
at x, S4c's first two; d ≥ 4), the mean weight of each in the handed-over (snapped) mix, the mean probability of
each, and the leaf child's share p_leaf / (p_leaf + p_fork); by which child is the path's. Expected
about 0.5. A share away from 0.5 by more than 0.05, the same way in all 3 seeds, would have been
learned from the selection effect; a difference by the path's side would mean S tells the path's
child apart.

**Chain of thought and H:** reported as measured, against the prediction.

### Plan check: what is ill-defined or confounded

- **Stages 1 and 2 would hold no fork.** A fork needs depth ≤ d − 3, so d ≤ 2 is a chain (one fork
  at x in the single-fork task). With the fixed budget they would have trained 12,000 steps on
  chains only, so the runs start at stage 3. Stage 3 holds forks only at d = 3 (a third of its
  samples), stage 4 at d = 3–4 (half).
- **The prediction is biased toward "no extra cost".** It uses the single-fork model's survival;
  the multi-fork runs train 12,000 steps more at d = 3–4. Falling more than 0.05 below it is
  informative, staying within it weak evidence; hence the primary test inside the multi-fork model.
- **Width comes with shape.** In the primary cell width 2 is S2, 3 is S3, 4 is S4b: a wider F_2
  needs a forking node in F_1. The hop is the same, from the same blend size; what follows k = 3
  does not enter it.
- **The threshold is fixed:** τ = 0.1, and an even readout puts 1/width on each node (0.25 at width
  4, 0.5 at width 2). A width cost can come from the snap rather than the lookup; the path node's
  mean probability by width separates them. Nothing is tuned.
- **The selection effect** helps committing policies only (H + fewer outgoing edges); the tilt
  measures whether S picked it up anyway.
- **No gate:** the comparison with the single-fork runs (gated at 0.9) is at a fixed training
  length; a failing check is logged, not acted on.
- **Hop types are classified by the frontier read out** (F_{k−1}), as the halting job's pools; the
  prediction depends on the shapes through their hop counts only.
- **Longer prompts:** 774 tokens against 438, so every step costs more (bench). The query
  positions stay fixed at every depth, as frozen context needs.

### Implementation

All done, with tests:
- **Generator:** `fork_tree` (`fork_tree.py`: the shapes, the draws, the exact outcomes, the edge
  budget), the tree's edges and metadata (the leaves' routes as branches), `dfs_dead_tree`.
- **Extrap data:** the frontier deduplicated over shared prefixes, `forks` (every path fork),
  `fork_kids` (a path fork's leaf child and forking child).
- **The audit:** every fork of the path, the decoy forks, the one-hop heuristics, per-query rates.
- **`halt_diag.py`:** step 0's counts by hop type, k and width, the path node's probability, the
  width test and its primary cell, the tilt, `fork_tree_prediction`.

- **`train_extrap.py`:** `--stage_budget true`, a fixed stage budget (each stage runs `stage_steps`
  steps, a multiple of `check_interval`; checks logged; the next stage at the budget's end, reason
  `budget` with whether the last check reached the threshold; the run completed after the last).
- **The grid:** for fork trees the single-fork entries left out (first hop by ℓ, the accuracy given
  the first hop and its guessing baseline; the trace grid's 2d + ℓ + 1 and accuracy by ℓ), a frontier
  table in their place.

### Cost (estimates; the bench first)

- **Step time:** S-TF 93 ms and chain of thought 38 ms at 438 tokens (L40S); at 774–960, perhaps
  150–170 and 60–70 ms.
- **Per run, 12,000 steps:** S-TF about 30–40 minutes, chain of thought about 15 minutes, with
  checks and the grid.
- **Step 0, halt_diag on the S runs:** about 10–20 minutes each.
- **Total:** about 3–4 GPU-h.

### Commands

```bash
# 0a. step 0: the exact single-fork pools (no training)
sbatch -p "${PART:-l40s}" -J extrap_halt_diag2 --time=01:00:00 slurm/extrap.sbatch halt_diag \
    --snap checkpoints/extrap/b2_stfsnap_s0 checkpoints/extrap/b2_stfsnap_s1 checkpoints/extrap/b2_stfsnap_s2 \
    --samples 4000 --out checkpoints/extrap/halt_diag_pools.json
# 0b. the shortcut audit (CPU; done, passed); exit status 1 if a heuristic is flagged
python -m looped_lm.extrap.audit --preset pilot --branching 2 --fork_tree true --dead_end_shorter true \
    --dead_end_terminals true --self_loops true --edges 248
MF="--preset pilot --branching 2 --fork_tree true --dead_end_shorter true --dead_end_terminals true --edges 248 \
    --n_offset 1 --self_loops true --edge_isolation true --isolate_targets true --stages 3,4 \
    --stage_budget true --stage_steps 6000"
# 1. the step time of the last stage (writes nothing)
sbatch -p "${PART:-l40s}" -J extrap_mf_bench --time=00:20:00 slurm/extrap.sbatch train_extrap $MF \
    --walk_supervision true --walk_target frontier --frozen_context true --handoff soft --eval_snap 0.1 \
    --init_from checkpoints/extrap/b2_stfsnap_s0/ckpt_latest.pt --bench_steps 200
sbatch -p "${PART:-l40s}" -J extrap_mf_bench_cot --time=00:20:00 slurm/extrap.sbatch train_extrap $MF \
    --answer_format dfs_dead --init_from checkpoints/extrap/b2_cot_s0/ckpt_latest.pt --bench_steps 200
# 2. the 6 runs
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_b2_mf_stf_s$s --time=02:00:00 slurm/extrap.sbatch train_extrap $MF \
        --run_name b2_mf_stf_s$s --seed $s --walk_supervision true --walk_target frontier \
        --frozen_context true --handoff soft --eval_snap 0.1 \
        --init_from checkpoints/extrap/b2_stfsnap_s$s/ckpt_latest.pt
    sbatch -p "${PART:-l40s}" -J extrap_b2_mf_cot_s$s --time=01:00:00 slurm/extrap.sbatch train_extrap $MF \
        --run_name b2_mf_cot_s$s --seed $s --answer_format dfs_dead \
        --init_from checkpoints/extrap/b2_cot_s$s/ckpt_latest.pt
done
# 3. halting, survival by width, the tilt (no training), then the reports
sbatch -p "${PART:-l40s}" -J extrap_halt_diag_mf --time=02:00:00 slurm/extrap.sbatch halt_diag \
    --snap checkpoints/extrap/b2_mf_stf_s0 checkpoints/extrap/b2_mf_stf_s1 checkpoints/extrap/b2_mf_stf_s2 \
    --samples 4000 --out checkpoints/extrap/halt_diag_mf.json
python -m looped_lm.extrap.grid report checkpoints/extrap/b2_mf_{stf,cot}_s{0,1,2}
```

The prediction's numbers are written in from step 0 before step 2 is submitted.

### Result

All 6 runs completed 12,000 steps (stages 3 and 4, 6,000 each). Seed 0's runs logged 93 ms (S-TF)
and 38 ms (chain of thought) per step, seeds 1–2 171–172 and 75.5 ms (the bench: 180 and 75.5).

**The checks** (logged, not gating; the lowest over depths and counts):

| run | stage 3, end | stage 4: d = 4 over its 6,000 steps (every 1,000) | stage 4, end |
|---|---|---|---|
| S-TF s0 | 0.931 | 0.641, 0.670, 0.686, 0.703, 0.692, 0.700 | 0.708 |
| S-TF s1 | 0.923 | 0.643, 0.634, 0.668, 0.655, 0.655, 0.686 | 0.678 |
| S-TF s2 | 0.899 | 0.616, 0.641, 0.652, 0.639, 0.661, 0.688 | 0.688 |
| CoT s0 | 0.962 | 0.781, 0.812, 0.790, 0.823, 0.842, 0.836 | 0.661 |
| CoT s1 | 0.979 | 0.740, 0.786, 0.797, 0.817, 0.827, 0.809 | 0.830 |
| CoT s2 | 0.985 | 0.700, 0.814, 0.706, 0.702, 0.770, 0.845 | 0.841 |

S-TF's d = 4 was still rising slowly at the end of the budget.

**Primary: survival per hop by width** (`halt_diag_mf.json`, 4,000 samples per depth). The cell:
d = 4, the hop after the fork at x (k = 3), from the blend {a_1, c_1}. Survival (hops), and the
path node's mean probability:

| width of F_2 | s0 | s1 | s2 | pooled | path node's probability, pooled |
|---|---|---|---|---|---|
| 1 | 0.998 (448) | 0.996 (450) | 1.000 (450) | 0.998 (1,348) | 0.971 |
| 2 | 0.908 (1,060) | 0.892 (1,055) | 0.911 (1,049) | 0.904 (3,164) | 0.452 |
| 3 | 0.671 (1,103) | 0.679 (1,108) | 0.659 (1,104) | 0.670 (3,315) | 0.454 |
| 4 | 0.543 (1,363) | 0.515 (1,359) | 0.527 (1,365) | 0.529 (4,087) | 0.177 |

- **Width 3 against width 2:** −0.237 / −0.213 / −0.252, pooled −0.234.
- **Width 4 against width 2:** −0.365 / −0.377 / −0.384, pooled −0.375.
- **Wider frontiers cost more per hop:** both are below width 2 by far more than 0.03, in all 3 seeds.
- **The path node's mean probability** at width 3 equals width 2's (0.454 against 0.452; the even
  mix would give 1/3 and 1/2). At width 4 it is 0.177 (even: 1/4).
- Width 1 here: S2 with ℓ = 1 (the dead end ended at depth 1).

**Secondary: by type and width, pooled over depths** (seeds 0 / 1 / 2):

| depths | type | width 2 | width 3 | width 4 |
|---|---|---|---|---|
| 1–4 | after | 0.917 / 0.904 / 0.910 | 0.694 / 0.708 / 0.696 | 0.553 / 0.525 / 0.542 |
| 1–4 | multi | 0.941 / 0.938 / 0.947 | 0.912 / 0.952 / 0.980 (146–149 hops) | — |
| 5–8 | after | 0.904 / 0.890 / 0.902 | 0.676 / 0.673 / 0.660 | 0.563 / 0.560 / 0.563 |
| 5–8 | multi | 0.960 / 0.955 / 0.957 | 0.964 / 0.965 / 0.968 | 0.954 / 0.959 / 0.969 |

- **The cost is at the hop after a path fork.** The other hops reading three or four nodes (multi,
  including those after a decoy fork) survive as well as those reading two: 0.954–0.969 at d = 5–8.
- k2 (x's two children): 0.988–0.996 at every depth; one-node hops 0.996–0.999.
- **Not separable from the JSON:** within the after hops of width 3, whether the path node has a
  sibling (the path's child forked) or the dead child forked. The counts are by width, not by side.

**Secondary: the prediction against the accuracy at n = d + 1** (seeds 0 / 1 / 2; `halt_diag`'s
decoded node, 4,000 samples):

| d | accuracy | prediction (step 0) | accuracy − prediction | halting by fixed point |
|---|---|---|---|---|
| 1–2 | 1.000 | 1.000 at d = 1, — at d = 2 | | 1.000 |
| 3 | 0.958 / 0.946 / 0.943 | 0.943 / 0.938 / 0.951 | +0.015 / +0.008 / −0.008 | 0.963 / 0.950 / 0.951 |
| 4 | 0.690 / 0.681 / 0.684 | 0.883 / 0.865 / 0.872 | −0.193 / −0.183 / −0.188 | 0.702 / 0.701 / 0.707 |
| 5 | 0.669 / 0.646 / 0.638 | 0.805 / 0.794 / 0.804 | −0.136 / −0.148 / −0.166 | 0.684 / 0.663 / 0.661 |
| 6 | 0.631 / 0.618 / 0.624 | 0.768 / 0.754 / 0.738 | −0.137 / −0.136 / −0.114 | 0.645 / 0.638 / 0.647 |
| 7 | 0.618 / 0.613 / 0.606 | 0.713 / 0.694 / 0.674 | −0.095 / −0.081 / −0.068 | 0.635 / 0.629 / 0.627 |
| 8 | 0.611 / 0.590 / 0.589 | 0.680 / 0.665 / 0.674 | −0.069 / −0.075 / −0.085 | 0.622 / 0.609 / 0.612 |

- **More than 0.05 below the prediction at every d ≥ 4,** in all 3 seeds. d = 3 (the single-fork
  task) is within 0.015.
- **Halting by fixed point** is above the oracle count: 0.004–0.008 at d = 3, 0.011–0.023 from
  d = 4. Its errors are mostly
  wrong fixed points (0.27–0.35 of the samples at d ≥ 4), never stopped 0.02–0.05.
- **Against H:** above both committing baselines at every depth (d = 4: H 0.514, H + fewer outgoing
  edges 0.556; d = 8: 0.413, 0.486).
- **The grid** (1,000 samples): snapped 0.678–0.708 at d = 4 and 0.589–0.609 at d = 8; the own soft
  handoff 0.532–0.559 and 0.471–0.488.
- **The product of the multi-fork model's own survival per type,** over the shapes, gives
  0.627–0.641 at d = 4, below its accuracy (0.681–0.690): the pooled rates leave out how width and
  shape go together.

**S's tilt at fork hops:** none. At d = 4, at the hop reading a path fork's leaf child and forking
child (1,316 samples per seed):
- **The handed-over mix:** 0.500 / 0.500, 0.500 / 0.500, 0.499 / 0.501 (leaf / forking).
- **The leaf child's share of the two probabilities:** 0.498 in each seed. By the path's side:
  0.494 / 0.502, 0.504 / 0.491, 0.488 / 0.509 (path child the leaf / the forking one). S does not
  tell the path's child apart at this hop.
- At d = 5–8 the share is 0.493–0.513 (0.489–0.515 by side).

**Chain of thought** (trace grid, 1,000 samples; seeds 0 / 1 / 2):

| d | answer | exact trace | ended | mean tokens | data's trace |
|---|---|---|---|---|---|
| 3 | 0.910 / 0.989 / 0.992 | 0.901 / 0.957 / 0.983 | 0.984–0.995 | 8.12 / 8.44 / 8.40 | 8.42 |
| 4 | 0.661 / 0.830 / 0.841 | 0.637 / 0.807 / 0.818 | 0.843–0.854 | 11.39 / 12.21 / 12.28 | 13.92 |
| 5 | 0.008 / 0.003 / 0.013 | ≤ 0.006 | 0.967–0.979 | 11.00–11.04 | 17.59 |
| 8 | 0.018 / 0.017 / 0.026 | ≤ 0.004 | 0.784–0.978 | 11.45–17.98 | 26.60 |

- **It stops by length** past the trained depth: about 10–18 tokens from d = 5, against 17.6–26.6 in
  the data, as stage A's and the single-fork chain of thought did.
- At d = 4 it is below the single-fork chain of thought's 0.937–0.957, after 6,000 steps.


### Follow-ups: the cell by side, and more training (no single successor; too little training)

**(1) The primary cell by side** (no training; `halt_diag --split`, the 12,000-step checkpoints,
16,000 samples at d = 4). The hop after the fork at x (k = 3) by which of x's children fork:
- **width 3, path side:** a_1 forks, so a_2 has a sibling (the other child of a_1); about 450 per
  4,000 samples;
- **width 3, dead side:** the dead child forks; about 660 per 4,000;
- **width 4:** both fork (S4b); about 1,370 per 4,000.

Per case, among the samples with a_1 kept at k = 2: a_2 kept, the sibling kept, both, the sibling
kept with a_2 dropped, the mean probability of a_2, of the sibling and of the rest of F_2, and how
often the sibling's probability is above a_2's.

**(2) Stage 4 extended by 12,000 steps** for the three S-TF runs (`--extend_steps 12000`: resumed
from their final checkpoints with the optimizer, the same settings), then the grid, the primary cell
and the split again at 24,000 steps.

**The reading, stated before the results:**
- **"One successor per branching component" is supported** if, among the samples with a_1 kept at
  k = 2:
  - on the path side at width 3, a_2 is kept in about half the cases, the sibling is kept instead
    in most of the rest, and both are rarely kept;
  - on the dead side, a_2 is kept at about the width-2 rate.
- **Training against structure,** on the path side's kept rate (width 3) at 24,000 steps against its
  value at 12,000 steps:
  - **too little training:** a rise of more than 0.10, toward width 2's level;
  - **a structural limit:** within 0.05 of the 12,000-step value;
  - in between: reported as such.

**Cost:** each split about 5–15 minutes for the 3 runs; the extension about 45–60 minutes per run
(12,000 steps at 171 ms, 93 ms on the faster GPU, with the checks and the grid); `halt_diag` at
24,000 steps about 20–40 minutes. About 3.5–4.5 GPU-h.

**Commands:**

```bash
# 0. keep the 12,000-step weights readable while the extension trains in place (login node)
for s in 0 1 2; do
    cp checkpoints/extrap/b2_mf_stf_s$s/ckpt_stage1.pt checkpoints/extrap/b2_mf_stf_s$s/ckpt_step12000.pt
done
MF="--preset pilot --branching 2 --fork_tree true --dead_end_shorter true --dead_end_terminals true --edges 248 \
    --n_offset 1 --self_loops true --edge_isolation true --isolate_targets true --stages 3,4 \
    --stage_budget true --stage_steps 6000"
# 1. the split at 12,000 steps (no training)
sbatch -p "${PART:-l40s}" -J extrap_halt_split --time=01:00:00 slurm/extrap.sbatch halt_diag --split \
    --snap checkpoints/extrap/b2_mf_stf_s0 checkpoints/extrap/b2_mf_stf_s1 checkpoints/extrap/b2_mf_stf_s2 \
    --ckpt step12000 --samples 16000 --out checkpoints/extrap/halt_diag_split.json
# 2. stage 4 extended by 12,000 steps (resumed in place; --init_from is ignored on resume)
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_b2_mf_stf_x_s$s --time=03:00:00 slurm/extrap.sbatch train_extrap $MF \
        --run_name b2_mf_stf_s$s --seed $s --walk_supervision true --walk_target frontier \
        --frozen_context true --handoff soft --eval_snap 0.1 \
        --init_from checkpoints/extrap/b2_stfsnap_s$s/ckpt_latest.pt --extend_steps 12000
done
# 3. after the extensions: halting and the primary cell, and the split, at 24,000 steps
sbatch -p "${PART:-l40s}" -J extrap_halt_diag_mf_x --time=02:00:00 slurm/extrap.sbatch halt_diag \
    --snap checkpoints/extrap/b2_mf_stf_s0 checkpoints/extrap/b2_mf_stf_s1 checkpoints/extrap/b2_mf_stf_s2 \
    --samples 4000 --out checkpoints/extrap/halt_diag_mf_x.json
sbatch -p "${PART:-l40s}" -J extrap_halt_split_x --time=01:00:00 slurm/extrap.sbatch halt_diag --split \
    --snap checkpoints/extrap/b2_mf_stf_s0 checkpoints/extrap/b2_mf_stf_s1 checkpoints/extrap/b2_mf_stf_s2 \
    --samples 16000 --out checkpoints/extrap/halt_diag_split_x.json
```

The finished 12,000-step run stays on the cluster: `result_step12000.json`, `grid_step12000.json`,
`ckpt_step12000.pt`.

**Result.** All three extensions reopened at step 12,000 and completed at 24,000. 16,000 samples at
d = 4 per seed; the counts below are pooled over the seeds (`of`: a_1 kept at k = 2).

**(1) The cell by side** (kept rates, pooled, seeds 0 / 1 / 2 in brackets):

| side / width | step | of | a_2 kept | sibling only | both | neither | p(a_2) / p(sibling) / p(rest of F_2) |
|---|---|---|---|---|---|---|---|
| neither / 2 | 12,000 | 10,331 | 0.919 [0.927 / 0.911 / 0.919] | — | — | — | 0.464 / — / 0.453 |
| path / 2 (ℓ = 1) | 12,000 | 2,596 | 0.830 [0.843 / 0.803 / 0.843] | 0.159 | 0.688 | 0.011 | 0.439 / 0.449 / — |
| dead / 3 | 12,000 | 8,092 | 0.976 [0.977 / 0.973 / 0.978] | — | — | — | 0.709 / — / 0.153 |
| **path / 3** | 12,000 | 5,211 | **0.231** [0.251 / 0.229 / 0.214] | 0.149 | 0.072 | 0.619 | 0.080 / 0.077 / 0.706 |
| both / 4 | 12,000 | 15,871 | 0.517 [0.522 / 0.508 / 0.520] | 0.269 | 0.253 | 0.214 | 0.174 / 0.176 / 0.344 |
| neither / 2 | 24,000 | 10,374 | 0.974 [0.979 / 0.970 / 0.973] | — | — | — | 0.477 / — / 0.472 |
| path / 2 (ℓ = 1) | 24,000 | 2,618 | 0.911 [0.924 / 0.900 / 0.907] | 0.085 | 0.833 | 0.004 | 0.460 / 0.458 / — |
| dead / 3 | 24,000 | 8,137 | 0.978 [0.978 / 0.974 / 0.983] | — | — | — | 0.590 / — / 0.285 |
| **path / 3** | 24,000 | 5,239 | **0.455** [0.473 / 0.455 / 0.437] | 0.270 | 0.189 | 0.275 | 0.147 / 0.144 / 0.584 |
| both / 4 | 24,000 | 15,944 | 0.586 [0.609 / 0.560 / 0.590] | 0.252 | 0.338 | 0.162 | 0.190 / 0.191 / 0.380 |

"Sibling only": the sibling kept with a_2 dropped; "neither": neither child of a_1 kept.
Width 1 (neither / 1) keeps a_2 at 0.995–0.999.

- **"One successor per branching component" is not supported.**
  - At 12,000 steps, on the path side at width 3, a_2 is kept in 0.231 of the cases, not about half.
    The sibling is kept instead in 0.195 of the rest (0.149 of all), not most. The most common
    outcome is that neither child of a_1 is kept (0.619). Both are kept in 0.072.
  - At 24,000 steps a_2 is kept in 0.455, but the sibling is kept instead in only 0.495 of the rest
    (0.270 of all), and both are kept in 0.189.
  - On the dead side a_2 is kept at 0.976 (12,000) and 0.978 (24,000), above the width-2 rate
    (neither / 2: 0.919 and 0.974).
- **The width-3 cost of the primary cell is all on the path side.** Pooled over the sides it is
  0.693 at 12,000 steps, against 0.670 in the 4,000-sample primary cell.
- **Where the probability goes at width 3:** the child of the non-forking node gets 0.71, and the
  two children of the forking node 0.08 each (path side) or 0.153 together (dead side), at
  12,000 steps. The even mix would give 1/3 each. The same split holds whichever of a_1 and c_1
  forks; a_2 falls under τ = 0.1 when it is one of the two children.
  - At 24,000 steps: 0.584 against 0.147 / 0.144 (path side), 0.590 against 0.285 (dead side).
- **No preference between a_2 and its sibling:** the sibling's probability is above a_2's in
  0.471–0.507 of the cases at widths 2–4, both steps, all seeds.
- **The probability outside F_2 grows with width:** F_2 holds 0.917 / 0.863 / 0.694 of it at
  widths 2 / 3 / 4 (12,000 steps; neither / 2, path / 3, both / 4), 0.949 / 0.875 / 0.761 at
  24,000.

**(2) Training against structure: too little training.** The path side's kept rate at width 3
rose from 0.231 to 0.455 (+0.224 pooled; +0.222 / +0.226 / +0.223), more than 0.10. The gap to
width 2 (neither / 2) narrowed from 0.688 to 0.519.

**The primary cell at 24,000 steps** (`halt_diag`, 4,000 samples; seeds 0 / 1 / 2):

| width | 12,000 steps, pooled | 24,000 steps | pooled | path node's probability |
|---|---|---|---|---|
| 1 | 0.998 | 0.998 / 0.998 / 0.998 | 0.998 | 0.969 |
| 2 | 0.904 | 0.969 / 0.954 / 0.961 | 0.961 | 0.472 |
| 3 | 0.670 | 0.763 / 0.765 / 0.766 | 0.765 | 0.409 |
| 4 | 0.529 | 0.609 / 0.551 / 0.565 | 0.575 | 0.187 |

- **Wider still costs more:** width 3 −0.206 / −0.189 / −0.195 against width 2 (pooled −0.196;
  −0.234 at 12,000); width 4 −0.360 / −0.402 / −0.396 (pooled −0.386; −0.375 at 12,000).
- **By type, pooled over depths:** after hops at d = 5–8 survive at 0.940–0.953 / 0.751–0.773 /
  0.608–0.629 (widths 2 / 3 / 4); multi hops at 0.933–0.978.
- **Tilt:** still none; the leaf child's share is 0.498–0.507 at d = 4, 0.494–0.506 at d = 5–8.

**Accuracy at n = d + 1** (decoded node, 4,000 samples; seeds 0 / 1 / 2):

| d | 12,000 steps | 24,000 steps | 24,000 − prediction (step 0) |
|---|---|---|---|
| 3 | 0.958 / 0.946 / 0.943 | 0.981 / 0.977 / 0.981 | +0.038 / +0.039 / +0.030 |
| 4 | 0.690 / 0.681 / 0.684 | 0.751 / 0.727 / 0.740 | −0.132 / −0.138 / −0.132 |
| 5 | 0.669 / 0.646 / 0.638 | 0.718 / 0.689 / 0.704 | −0.087 / −0.105 / −0.100 |
| 6 | 0.631 / 0.618 / 0.624 | 0.692 / 0.678 / 0.692 | −0.076 / −0.076 / −0.046 |
| 7 | 0.618 / 0.613 / 0.606 | 0.684 / 0.657 / 0.677 | −0.029 / −0.037 / +0.003 |
| 8 | 0.611 / 0.590 / 0.589 | 0.671 / 0.657 / 0.668 | −0.009 / −0.008 / −0.006 |

- **Gains of 0.05–0.08 at every d ≥ 4,** in all 3 seeds. Still more than 0.05 below the prediction
  at d = 4–5; within 0.01 at d = 8.
- **The d = 4 check during the extension:** 0.678–0.708 at step 12,000, rising to 0.731–0.770 at
  20,000, then 0.714–0.777 to the end (0.752 / 0.732 / 0.723 at 24,000). The rise slows over the
  last 4,000 steps; the checks are too noisy to tell whether it stopped.

### Another 12,000 steps: still learning or a plateau (still learning, by 0.002)

Stage 4 of the three S-TF runs extended by another 12,000 steps, to 36,000, with the same settings
(`--extend_steps 24000`: the total extension, so 12,000 more). The 24,000-step checkpoint is kept as
`ckpt_step24000.pt`. Then, at 36,000 steps:
- the primary cell (`halt_diag`, 4,000 samples);
- the split (`halt_diag --split`, 16,000 samples at d = 4);
- the probability on F_2 by side and width (from the split).

**The reading, stated before the results** (pooled over the seeds, against 24,000 steps):
- **The two measures:**
  - the path side's a_2 kept rate at width 3 (split; 0.455 at 24,000 steps);
  - the width-4 primary cell (0.575).
- **Still learning:** either measure rises by more than 0.10.
- **Plateau:** both within 0.05 of their 24,000-step values, and each still at least 0.15 below
  width 2:
  - the path side against width 2 with neither side forking, in the split (0.974 at 24,000; gap
    0.519);
  - the width-4 cell against the width-2 cell (0.961; gap 0.386).

  Read as a capacity limit of a single blended vector at this size. Slots (the LATER feedback block,
  option c: one vector per candidate) become the next step.
- **In between:** reported as such.

**Cost:** the extension about 45–60 minutes per run; `halt_diag` about 20–40 minutes; the split about
5–15 minutes. About 3–4 GPU-h.

**Commands:**

```bash
# 0. keep the 24,000-step weights readable (login node; the extension also copies them when it starts)
for s in 0 1 2; do
    cp checkpoints/extrap/b2_mf_stf_s$s/ckpt_stage1.pt checkpoints/extrap/b2_mf_stf_s$s/ckpt_step24000.pt
done
MF="--preset pilot --branching 2 --fork_tree true --dead_end_shorter true --dead_end_terminals true --edges 248 \
    --n_offset 1 --self_loops true --edge_isolation true --isolate_targets true --stages 3,4 \
    --stage_budget true --stage_steps 6000"
# 1. stage 4 extended to 36,000 steps (resumed in place; --init_from is ignored on resume)
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_b2_mf_stf_x2_s$s --time=03:00:00 slurm/extrap.sbatch train_extrap $MF \
        --run_name b2_mf_stf_s$s --seed $s --walk_supervision true --walk_target frontier \
        --frozen_context true --handoff soft --eval_snap 0.1 \
        --init_from checkpoints/extrap/b2_stfsnap_s$s/ckpt_latest.pt --extend_steps 24000
done
# 2. after the extensions: the primary cell and the split at 36,000 steps
sbatch -p "${PART:-l40s}" -J extrap_halt_diag_mf_x2 --time=02:00:00 slurm/extrap.sbatch halt_diag \
    --snap checkpoints/extrap/b2_mf_stf_s0 checkpoints/extrap/b2_mf_stf_s1 checkpoints/extrap/b2_mf_stf_s2 \
    --samples 4000 --out checkpoints/extrap/halt_diag_mf_x2.json
sbatch -p "${PART:-l40s}" -J extrap_halt_split_x2 --time=01:00:00 slurm/extrap.sbatch halt_diag --split \
    --snap checkpoints/extrap/b2_mf_stf_s0 checkpoints/extrap/b2_mf_stf_s1 checkpoints/extrap/b2_mf_stf_s2 \
    --samples 16000 --out checkpoints/extrap/halt_diag_split_x2.json
```

The 24,000-step run stays on the cluster as `result_step24000.json`, `grid_step24000.json`,
`ckpt_step24000.pt`.

**Result.** All three extensions reopened at step 24,000 and completed at 36,000.

**The reading: still learning, by 0.002.**
- **Path side at width 3,** a_2 kept: 0.455 → 0.557, +0.102 pooled (+0.103 / +0.086 / +0.117).
  This is more than 0.10, the "still learning" line, by 0.002; one seed is below it.
- **The width-4 primary cell:** 0.575 → 0.621, +0.046 (+0.024 / +0.043 / +0.072); within 0.05.
- **The gaps to width 2** (not needed for the verdict): the path side 0.425 below neither / 2
  (0.982); the width-4 cell 0.352 below the width-2 cell (0.973).
- **The rises over the two extensions:** the path side +0.224, then +0.102; the width-4 cell
  +0.046, then +0.046.

**The split at 36,000 steps** (pooled, seeds in brackets; the 24,000-step values in the table above):

| side / width | of | a_2 kept | sibling only | both | neither | p(a_2) / p(sibling) / p(rest of F_2) |
|---|---|---|---|---|---|---|
| neither / 2 | 10,386 | 0.982 [0.986 / 0.979 / 0.981] | — | — | — | 0.477 / — / 0.479 |
| path / 2 (ℓ = 1) | 2,619 | 0.939 [0.939 / 0.938 / 0.938] | 0.055 | 0.871 | 0.006 | 0.462 / 0.457 / — |
| dead / 3 | 8,149 | 0.978 [0.979 / 0.976 / 0.978] | — | — | — | 0.534 / — / 0.347 |
| **path / 3** | 5,247 | **0.557** [0.576 / 0.541 / 0.554] | 0.277 | 0.265 | 0.166 | 0.174 / 0.170 / 0.534 |
| both / 4 | 15,982 | 0.609 [0.616 / 0.592 / 0.619] | 0.247 | 0.360 | 0.144 | 0.193 / 0.196 / 0.387 |

- Width 1 (neither / 1) keeps a_2 at 0.997–0.999.
- **At width 3 the two components move toward even:** the non-forking node's child 0.706 → 0.584 →
  0.534, the forking node's two children 0.157 → 0.291 → 0.344 together (path side; the dead side
  0.709 → 0.590 → 0.534 against 0.153 → 0.285 → 0.347).
- **No preference between a_2 and its sibling:** the sibling above a_2 in 0.467–0.502 of the cases.

**The probability on F_2 by width** (the mean sum over F_2's nodes; pooled):

| width (case) | 12,000 | 24,000 | 36,000 |
|---|---|---|---|
| 1 (neither / 1) | 0.973 | 0.972 | 0.969 |
| 2 (neither / 2) | 0.916 | 0.948 | 0.955 |
| 2 (path / 2) | 0.888 | 0.917 | 0.919 |
| 3 (dead / 3) | 0.863 | 0.875 | 0.881 |
| 3 (path / 3) | 0.863 | 0.875 | 0.879 |
| 4 (both / 4) | 0.694 | 0.761 | 0.775 |

- **Width 4 leaves 0.225 of the probability outside F_2** at 36,000 steps, against 0.045 at width 2
  and 0.12 at width 3. Width 2 and 3 change by at most 0.007 from 24,000 steps, width 4 by 0.014.

**The primary cell** (`halt_diag`, 4,000 samples; seeds 0 / 1 / 2):

| width | 12,000, pooled | 24,000, pooled | 36,000 | pooled | path node's probability |
|---|---|---|---|---|---|
| 1 | 0.998 | 0.998 | 1.000 / 0.998 / 0.998 | 0.999 | 0.967 |
| 2 | 0.904 | 0.961 | 0.969 / 0.977 / 0.973 | 0.973 | 0.472 |
| 3 | 0.670 | 0.765 | 0.806 / 0.790 / 0.818 | 0.805 | 0.390 |
| 4 | 0.529 | 0.575 | 0.633 / 0.594 / 0.637 | 0.621 | 0.192 |

- Width 3 against width 2: −0.168 pooled (−0.196 at 24,000); width 4: −0.352 (−0.386).
- **By type at d = 5–8:** after hops 0.959–0.966 / 0.799–0.807 / 0.632–0.643 (widths 2 / 3 / 4);
  multi hops at widths 3–4 0.926–0.956 (0.933–0.963 at 24,000).
- **Tilt:** still none (the leaf child's share 0.496–0.503 at d = 4, 0.493–0.505 at d = 5–8).

**Accuracy at n = d + 1** (decoded node, 4,000 samples; seeds 0 / 1 / 2):

| d | 24,000 steps | 36,000 steps | 36,000 − prediction (step 0) |
|---|---|---|---|
| 3 | 0.981 / 0.977 / 0.981 | 0.985 / 0.985 / 0.987 | +0.042 / +0.047 / +0.036 |
| 4 | 0.751 / 0.727 / 0.740 | 0.781 / 0.759 / 0.778 | −0.102 / −0.106 / −0.094 |
| 5 | 0.718 / 0.689 / 0.704 | 0.738 / 0.724 / 0.736 | −0.067 / −0.070 / −0.068 |
| 6 | 0.692 / 0.678 / 0.692 | 0.713 / 0.709 / 0.719 | −0.055 / −0.045 / −0.019 |
| 7 | 0.684 / 0.657 / 0.677 | 0.697 / 0.685 / 0.704 | −0.016 / −0.009 / +0.030 |
| 8 | 0.671 / 0.657 / 0.668 | 0.683 / 0.664 / 0.704 | +0.003 / −0.001 / +0.030 |

- **Gains of 0.03–0.04 at d = 4,** 0.007–0.036 at d = 8, smaller than over the first extension
  (0.05–0.08).
- **Against the prediction:** more than 0.05 below at d = 4–5 in all seeds; from d = 7, within
  0.02 below it or above it.
- **The d = 4 check,** mean over 4,000-step windows (20,000–24,000, then three to 36,000), rising
  in every window: seed 0 0.758, 0.767, 0.768, 0.779; seed 1 0.732, 0.741, 0.749, 0.770; seed 2
  0.738, 0.745, 0.761, 0.769. At 36,000: 0.794 / 0.775 / 0.772.

**Decision: stop extending.** The rule's "still learning" rests on +0.102 against a 0.10
threshold, with seed 1 below it (+0.086). The width-4 cell meets the plateau condition (+0.046,
gap 0.352). The path side's gains are halving (+0.224, then +0.102). The probability outside F_2
at width 4 fell by 0.067 over the first extension and only 0.014 over the second (0.306 → 0.239 →
0.225). We stop extending and treat it as a practical limit of a single blended vector at this
size: the imbalance between shares is still being learned, slowly; the leakage at width 4 has
nearly stopped falling.

## The blend at the fork: a no-training sweep (U and R fail, B succeeds; amplification to commitment)

What a single blended vector does with relative weights, on the single-fork S-TF runs
(`b2_stfsnap_s0`–`_s2`, resumed with the snapped handoff; their final checkpoints), with no
training: hand over a chosen blend at the hop after the fork, then follow it under three
feedbacks.

**Cells** (query 0 of held-out samples: the held-out stream read further, keeping the dead-end
lengths asked):
- **main:** d = 8, dead end ℓ ≥ 6 (6 or 7), so both branches continue through k = 3 … 7;
- **in-distribution control:** d = 4, ℓ = 3 (both continue through k = 3 … 4).
- 2,000 samples per cell and run.

**The blend.** Iteration k reads out F_{k−1} and is handed a vector built from F_{k−2}. At k = 3
(the hop after the fork at x) the handoff is α E[a_1] + (1 − α) E[b_1], rescaled as in training
(to the RMS of s_1):
- α ∈ {0.02, 0.05, 0.1, 0.2, …, 0.9, 0.95, 0.98};
- also with α on the dead node, α E[b_1] + (1 − α) E[a_1], to check symmetry;
- also 0.22, 0.49 and 0.51 on the path node, for the paired runs below.

**Feedback at the following hops** (k = 4 … d + 1), three conditions:
- **U, unrestricted soft:** the model's full readout distribution over the node tokens (its own
  handoff);
- **R, restricted soft:** only the two true frontier nodes, with the model's predicted relative
  weights, renormalized (one node once the dead end has ended);
- **B, balanced:** the true frontier with equal weights (the exact teacher mix).

R and B use ground truth: diagnostic interventions only.

**Per hop and condition** (k = 3 … d + 1; the hop's type: two nodes, the dead end's ⊥ hop, or the
path node alone):
- **(a) the lookup,** in each core and coda layer, core layer 1 as the primary one (the layer that
  did the lookup in the earlier diagnostic). On each of the two edges leaving F_{k−2}
  (`a_{k−2} > a_{k−1}`, `b_{k−2} > b_{k−1}` or `> ⊥`, three tokens each):
  - the attention weight (heads averaged);
  - its contribution: attention weight × value norm (‖W_O v‖, summed over heads);
  - its direct logit contribution to the edge's successor through the tied head (the edge's
    p W_O v through the final norm's gain and scale; what later layers do to it is left out);
- **(b) the readout share** r_k = p(succ of a) / (p(succ of a) + p(succ of b));
- **(c) the mass outside the true frontier** (softmax over the node tokens, what U hands over);
- **(d) the path kept** (p ≥ 0.1, the snap threshold), and the final accuracy at n = d + 1, also
  among the samples whose path was kept at every hop.

Per-sample distributions are reported (quantiles 0.05 … 0.95, histograms in 20 bins), not only
means.

**Dynamics:**
- **The one-step map:** r_3, and the lookup shares at k = 3, against α (the α node's share; k = 3
  is the same in every condition). References f(α) = α and g(α) = α² / (α² + (1 − α)²). The slope
  at 0.5 is reported as local only.
- **Perturbation propagation:** paired runs on the same samples from α = 0.49 / 0.51 and
  0.20 / 0.22 (on the path node). Per sample and hop, D_k = (r_k(high) − r_k(low)) / 0.02, per
  condition. D_3 at 0.49 / 0.51 is the map's slope at 0.5. Under B the handoff after k = 3 no
  longer depends on α, so its D_k is 0 from k = 4 (a check).

**Before the results:**
- **Training constrains the map only at 0, 0.5 and 1** (a node alone, the even mix of two, the
  other node alone). Its behaviour in between is how the model generalizes.
- **Attention is trained too, and weights are not contributions:** the attention weight on an edge
  says where the query looks, not what the edge adds; hence the value norm and the direct logit
  contribution beside it.

**The reading, stated before the results:**
- **U fails, R succeeds:** leakage matters.
- **U and R fail, B succeeds:** sensitivity to relative weights matters.
- **All three succeed:** robust under these conditions.
- **All three fail:** a more basic lookup or traversal problem.
- **Succeeds and fails, for U and R** (thresholds added before the run): the final accuracy at
  n = d + 1 against B's at the same α (same side, same samples):
  - within 0.05 of B's, or above it: **succeeds**;
  - more than 0.10 below: **fails**;
  - in between: **partial**.

  Reported per α (and side) and per seed. Summarized at α = 0.5, and over α ∈ [0.2, 0.8] (the
  grid's 0.2, 0.3, …, 0.8, on both sides): the count of each verdict and the mean difference.
- **B's absolute line** (added before the run): B succeeds if its final accuracy at n = d + 1
  with α = 0.5 (the exact teacher mix from k = 3 on) is ≥ 0.90 in both cells, per seed. If B
  fails, the reading is "all three fail: a basic lookup or traversal problem", whatever U and R
  show.
- **Dynamics** (thresholds added before the run): the main cell, D_k at k = 3 … 7 (the hops with
  two nodes in every sample), the median of the per-sample D_k at each hop, per pair and
  condition (U and R; B's is 0 from k = 4 by construction):
  - within [0.8, 1.25] at every hop: **preservation**;
  - above 1.25 at every hop: **amplification**;
  - below 0.8 at every hop: **equalization**;
  - anything else: **mixed**.

**Implementation:** `alpha_sweep.py`.
- Iteration 1 (the full forward) is computed once per batch and shared by every setting. Query 0
  iterates alone, which equals `frozen_readout` (the tests check it). It runs in float32, so that
  the paired differences aren't bf16 noise.
- 29 settings (16 on the path node, 13 on the dead node) × 3 conditions per cell.
- The JSON (`branch_diag_alpha.json`, fetched with the other `branch_diag*.json`) holds every
  setting's distributions per hop and type. The lookup is in full for core layer 1, as
  n / mean / median for the other layers. The log prints the map, the outcomes per setting, r and
  the mass outside per hop, the lookup per hop, and D_k (per-hop tables at α = 0.2, 0.5, 0.8),
  then the reading's verdicts with the thresholds above, computed from the JSON (`--report` prints
  them again).

**Cost:** on CPU, 64 samples of the main cell take 30 seconds at this model's size; 2,000 samples
per cell, two cells and three runs on a GPU should take minutes. A 1-hour limit.

```bash
sbatch -p "${PART:-l40s}" -J extrap_alpha_sweep --time=01:00:00 slurm/extrap.sbatch alpha_sweep \
    --runs checkpoints/extrap/b2_stfsnap_s0 checkpoints/extrap/b2_stfsnap_s1 checkpoints/extrap/b2_stfsnap_s2 \
    --out checkpoints/extrap/branch_diag_alpha.json
python -m looped_lm.extrap.alpha_sweep --out checkpoints/extrap/branch_diag_alpha.json --report
```

The JSON is rewritten after each run (`"complete": false` until the last).

**Result** (job log; 3 minutes on an L40S; 2,000 samples per cell; seeds 0 / 1 / 2 at steps
6,000 / 4,500 / 3,000 of their snapped resumption).

**B's absolute line: B succeeds** in every seed: 0.998 / 0.998 / 0.998 (main) and 0.992 / 0.998 /
0.993 (control).

**U and R against B: both fail, in every seed and both cells.**

| cell | α = 0.5: U / R / B (seeds 0 / 1 / 2) | α ∈ [0.2, 0.8], 14 settings: U | R |
|---|---|---|---|
| main | 0.526 / 0.530 / 0.522; 0.771 / 0.775 / 0.766; 0.998 (all) | fails 10 / 10 / 10, succeeds 4 | fails 8, partial 2, succeeds 4 (each seed) |
| control | 0.586 / 0.577 / 0.571; 0.591 / 0.584 / 0.570; 0.992 / 0.998 / 0.993 | fails 10 / 10 / 8, partial 0 / 0 / 2, succeeds 4 | the same as U |

- **The reading: "U and R fail, B succeeds": sensitivity to relative weights matters.**
- **U and R succeed only when the path node has at least 0.7 of the blend** (path side α = 0.7,
  0.8; dead side 0.2, 0.3): within 0.027 of B there. At α = 0.6 U is 0.109–0.150 below B (main)
  and 0.090–0.120 (control).
- **R's lead over U in the main cell is not R's weights.** R reads the truth once the dead end has
  ended: for ℓ = 6 (1,003 of the 2,000 samples) the handoff into k = 9 is a_7 alone. R's accuracy
  at α ≤ 0.2 is 0.508–0.520, about the ℓ = 6 share; U's is 0.020–0.043. In the control (no such
  hop) R equals U within 0.007 at every α.
- **Leakage is small:** the mass outside F_2 at k = 3 has median 0.04–0.05 (q90 0.14–0.19) at
  α = 0.5, and B's is the same at every two-node hop.

**The one-step map is a steep switch.** r_3, the α node's share (main; median [q10, q90]):

| α | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|
| seed 0 | 0.00 [0.00, 0.11] | 0.08 [0.00, 0.59] | 0.50 [0.11, 0.89] | 0.93 [0.42, 1.00] | 1.00 [0.88, 1.00] |
| seed 1 | 0.00 [0.00, 0.09] | 0.09 [0.00, 0.61] | 0.51 [0.11, 0.90] | 0.91 [0.40, 1.00] | 1.00 [0.90, 1.00] |
| seed 2 | 0.00 [0.00, 0.06] | 0.07 [0.00, 0.56] | 0.51 [0.10, 0.91] | 0.93 [0.48, 1.00] | 1.00 [0.96, 1.00] |
| g(α) | 0.16 | 0.31 | 0.50 | 0.69 | 0.84 |

- **Steeper than g:** at α ≤ 0.2 and ≥ 0.8 the median is 0.00 and 1.00. The control's medians
  are within 0.03 of the main cell's.
- **Even from the exact teacher mix (α = 0.5), the split per sample is wide:** q10 0.10–0.12, q90
  0.88–0.91.
- **The slope at 0.5** (local only): median 1.99–2.24 (main) and 1.70–2.14 (control); mean
  3.7–4.2.
- **Symmetric:** α on the dead node gives the path side's medians within 0.016 (main) and 0.038
  (control).
- **The mechanism: core 1's attention changes gently near 0.5, so the switch happens after it.**
  - The path edge's share goes from about 0.42 to 0.58 for α from 0.4 to 0.6 (0.41–0.44 and
    0.56–0.59, main), while r goes from 0.07–0.09 to 0.91–0.93.
  - Attention × value norm gives the same shares within 0.03.
  - Further out the attention saturates: 0.02–0.06 at α = 0.2, 0.94–0.98 at 0.8.
  - The earlier reading, "core layer 1's lookup amplifies the imbalance" (the diagnostic on the
    S-TF checkpoints), doesn't hold near balance.

**Dynamics: by the thresholds, mixed (0.49 / 0.51) and equalization (0.20 / 0.22), in every seed,
U and R.**
- **0.49 / 0.51:** the median D_3 is 2.02 / 1.99 / 2.24, then ≤ 0.01 at k = 4 … 7 (main; control
  1.70–2.14, then 0.01).
- **0.20 / 0.22:** 0.00 at every hop.
- **Why the medians are 0:** r saturates at 0 or 1; it doesn't return to 0.5. Past k = 3 most
  samples' r is at 0 or 1 at both ends of the pair. At 0.20 r_3 is already 0.00.
  - At 0.49 / 0.51 under U, q90 of D_k rises from 9.6–11.3 at k = 3 to 50 (1 / 0.02: the pair on
    opposite branches) by k = 6–7 in seeds 0 and 2 (seed 1: 16.2 at k = 4, then 0 by k = 7). The
    mean is 3.7–4.2 at k = 3 and 4.0–5.8 after.
  - Under U at α = 0.5, the path is kept at k = 3 in 0.89–0.90 of the samples, at k = 4 in
    0.60–0.62, and in 0.51–0.53 from k = 6 (main): each sample commits to one branch within two
    hops, about as often to either.
- **Saturation-aware statistics,** added to the report (table (5b)): per hop, the fraction of
  samples still uncommitted (r ∈ [0.1, 0.9]), and uncommitted at every hop so far; for the paired
  runs, the fraction of pairs on opposite branches (one r below 0.1, the other above 0.9).
  - The per-hop fraction, from this run's r histograms (bins of 0.05; U, main): at α = 0.5, 0.80–0.82
    at k = 3, 0.18–0.22 at k = 4, 0.04–0.06 at k = 5, 0.0095–0.015 at k = 6 and at most 0.007 at
    k = 7. At α = 0.3 and 0.7, 0.06–0.11 at k = 3 and at most 0.02 after. R is the same within 0.01.
  - The other two need the per-sample pairs: they come with the sweep rerun (below).
- **Reading: amplification to commitment.** The map pushes every sample's share away from balance,
  and within two hops nearly every sample has committed to one branch.

## Graded handoff training (the switch persists, by the rule; the amplification is gone)

Training constrained the step only at α = 0, 0.5 and 1, and in between the model switches. This
trains it in between: the teacher hands over graded mixes, and the targets carry the same grades.

**Design** (from the resumed single-fork S checkpoints, `b2_stfsnap_s0`–`_s2`, final):
- **The teacher, at each two-node hop,** hands over the true frontier with weights α on the path
  node and 1 − α on the dead end's node, rescaled as now.
  - α is drawn per query, uniformly from [0.05, 0.95]: four independent draws per sample, one α for
    all of a query's two-node hops.
  - It enters only through the handoff, never the context.
- **The per-iteration targets** have the same weights.
- **When the dead end ends,** the handoff and the target are the path node alone, as now.
- **Otherwise the same training:**
  - teacher-forced, walk supervision (weight 0.5) with the answer loss;
  - stage 4: depths 1–4, counts 5–9;
  - a fixed budget of 18,000 steps (`--stages 4 --stage_budget true --stage_steps 18000`), the
    weights also kept at 6,000 and 12,000 (`--save_steps 6000,12000`);
  - checks logged with the own soft handoff (no snapping).
- **Then the sweep, U only** (the run's own distribution fed back, no snapping), on all three
  checkpoints (6,000, 12,000, 18,000): the same cells (d = 4 with ℓ = 3; d = 8 with ℓ 6–7) and the
  same α.

**Prediction, stated before running.** Condition U, α on the path side.

*Primary: the control cell* (d = 4, ℓ = 3, in distribution; two-node hops k = 3, 4):
- **(a)** the median r_3 within 0.1 of α at α = 0.1, 0.2, …, 0.9;
- **(b)** the q10–q90 range of r_3 within ±0.15 of α at α = 0.3, 0.5 and 0.7;
- **(c)** at least 0.8 of the samples uncommitted at every two-node hop, at α = 0.3 and at
  α = 0.7: r in [0.1, 0.9] at k = 3 and at k = 4, the same samples at both (the report's
  "uncommitted through" at the last two-node hop).

**All three in every seed, at 18,000 steps: preservation.** Otherwise the switch persists.

*Secondary: the main cell* (d = 8, ℓ 6–7): (a), (b), and (c) through k = 7. It is reported as
extrapolation in duration: training's dead ends are at most 3 long, so k = 5 … 7 are two-node
hops that training never had.

**If the switch persists at 18,000 steps,** read the trend over 6,000 / 12,000 / 18,000:
- **moving toward α: still learning;**
- **flat: the vector can't carry graded weights under this training.**

The report's trend table gives, per run and checkpoint:
- the largest |median r_3 − α| over 0.1 … 0.9;
- r_3 at 0.3, 0.5 and 0.7 (median, q10, q90);
- the fraction uncommitted through the last two-node hop at 0.3 and 0.7;
- U's accuracy at α = 0.5.

For reference, today's runs in both cells:
- the median r_3 is 0.00 at α = 0.1–0.3, 0.07–0.11 at 0.4, 0.90–0.93 at 0.6 and 1.00 at 0.7–0.9;
- at α = 0.5 the median is 0.48–0.51, q10 0.10–0.12, q90 0.88–0.91;
- (b) fails at 0.3 and 0.7 by the q10 or q90 alone;
- uncommitted 0.06–0.11 at k = 3 at α = 0.3 and 0.7 (main cell, from the histograms; the rerun,
  step 0 below, gives both cells' statistics).

**Plan check:**
1. **The fork's own readout can't see α.** Iteration 2 reads F_1 = {a_1, b_1} handed x alone, and
   α isn't in the context. An α-weighted target there has the same expected loss as the even one
   (cross-entropy is linear in the target, and α is uniform around 0.5), only noisier.
   - Plan: the even target at k = 2, α-weighted from k = 3, the first iteration handed an
     α-weighted mix.
2. **α per query.** The four queries iterate independently (none sees another's iterations), and
   each query's α reaches only its own handoff and targets. So four draws per sample cost nothing.
3. **The draw is a pure function of (seed, step):** one array [batch, queries] per step, so a
   resumed run draws the same α.
4. **α = 0.5 is today's teacher exactly,** handoff and targets. A test checks the loss.
5. **The sweep's 0.02, 0.05, 0.95 and 0.98** are outside or at the edge of the training range.
   They are reported but not in the prediction, which reads 0.1 … 0.9.
6. **Budget.** `--stages 4` with 18,000 steps at a fixed budget.
   - `--init_from` starts a fresh optimizer and schedule: 1,000 warmup steps, then a constant rate.
   - Steps count from 0 in the new run, so `ckpt_step6000.pt` is 6,000 graded steps.
   - The 18,000-step weights are `ckpt_latest.pt`; the kept ones are weights only.
7. **Depth.** The primary cell is in distribution (d = 4, its dead end ℓ = 3, the longest
   trained). The main cell's k = 5 … 7 are not, so its (c) is extrapolation in duration, read
   apart.
8. **The baseline is today's runs under U.** The rerun (step 0) gives their saturation statistics,
   computed the same way.
9. **The training checks use the own soft handoff** (no `--eval_snap`). They aren't comparable with
   `b2_stfsnap`'s snapped checks; the sweep is the reading.

**Implementation** (built, with tests):
- **`train_extrap --graded_alpha 0.05,0.95`** (off by default).
  - It needs walk_target frontier (with it the soft handoff, frozen context, teacher forcing, walk
    supervision), branching 2 and no fork trees.
  - α is drawn per (sample, query) by `data.alpha_for_step` (seed, step).
- **`frozen.frontier_weights`:** weights over the frontier's slots.
  - α on the path slot and 1 − α on the dead end's where both are present, 1 where one node is;
  - from F_1 on for the handoff (`frozen_readout(..., teacher_weights=)`), from F_2 on for the
    targets (`walk_loss`);
  - even before.
- **`train_extrap --save_steps 6000,12000`:** the weights also at those steps, as
  `ckpt_step<S>.pt`.
- **`alpha_sweep`:**
  - `--conditions` (default U R B); without B the verdicts against B and B's line are left out;
  - `--ckpt` takes several checkpoints, each swept in full;
  - on graded runs, the prediction's checks per run, checkpoint and cell, the trend table, and the
    verdict on each run's last checkpoint.

**Cost:**
- **Training:** stage 4 ran at 63–70 ms per step on the H100 (the `b2_stfsnap` logs).
  - 18,000 steps take about 20 minutes, 25–30 with the checks and the grid.
  - Perhaps twice that on an L40S.
  - A 2-hour limit.
- **The sweep:** U only is about a third of a three-condition sweep; nine of them (three runs, three
  checkpoints) take about three times the rerun's 3 minutes. A 1-hour limit.
- **About 2–3 GPU-h in all.**

**Commands:**

```bash
# 0. today's runs again, for the saturation statistics (the same JSON, rewritten; 3 minutes)
sbatch -p "${PART:-l40s}" -J extrap_alpha_sweep --time=01:00:00 slurm/extrap.sbatch alpha_sweep \
    --runs checkpoints/extrap/b2_stfsnap_s0 checkpoints/extrap/b2_stfsnap_s1 checkpoints/extrap/b2_stfsnap_s2 \
    --out checkpoints/extrap/branch_diag_alpha.json
# 1. graded handoff training
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_b2_graded_s$s --time=02:00:00 slurm/extrap.sbatch train_extrap \
        --preset pilot --branching 2 --dead_end_shorter true --dead_end_terminals true --edges 136 \
        --n_offset 1 --self_loops true --edge_isolation true --isolate_targets true \
        --walk_supervision true --walk_target frontier --frozen_context true --handoff soft \
        --stages 4 --stage_budget true --stage_steps 18000 --save_steps 6000,12000 \
        --graded_alpha 0.05,0.95 \
        --run_name b2_graded_s$s --seed $s --init_from checkpoints/extrap/b2_stfsnap_s$s/ckpt_latest.pt
done
# 2. after the three runs: the sweep, U only, on the three checkpoints
sbatch -p "${PART:-l40s}" -J extrap_alpha_sweep_graded --time=01:00:00 slurm/extrap.sbatch alpha_sweep \
    --conditions U --ckpt step6000 step12000 latest \
    --runs checkpoints/extrap/b2_graded_s0 checkpoints/extrap/b2_graded_s1 checkpoints/extrap/b2_graded_s2 \
    --out checkpoints/extrap/branch_diag_alpha_graded.json
# the tables again, from the JSON
python -m looped_lm.extrap.alpha_sweep --out checkpoints/extrap/branch_diag_alpha_graded.json --report
```

**Result** (the training: 31–39 minutes per run, at a median 98–124 ms per step, not the 63–70
projected; the sweep: 4 minutes on an L40S; 2,000 samples per cell; seeds
0 / 1 / 2; condition U, α on the path side).

**The verdict, as the rule produced it: the switch persists.** In the control cell at 18,000
steps, (a) passes and (b) and (c) fail, in every seed.

| control cell | today (`b2_stfsnap`) | 6,000 | 12,000 | 18,000 |
|---|---|---|---|---|
| (a) the largest abs(median r_3 − α), α = 0.1 … 0.9 (≤ 0.1) | 0.30–0.32 | 0.14 / 0.14 / 0.18 | 0.099 / 0.099 / 0.12 | 0.098 / 0.098 / 0.099 |
| (b) α = 0.3: q10 / q90 (≥ 0.15 / ≤ 0.45) | 0.00 / 0.05–0.16 | 0.00–0.01 / 0.69–0.75 | 0.01–0.02 / 0.70–0.75 | 0.02 / 0.68–0.72 |
| (b) α = 0.5: q10 / q90 (≥ 0.35 / ≤ 0.65) | 0.10–0.12 / 0.88–0.90 | 0.10–0.12 / 0.89–0.90 | 0.12–0.15 / 0.85–0.89 | 0.15–0.16 / 0.82–0.86 |
| (c) uncommitted at k = 3 and 4, α = 0.3 (≥ 0.8) | 0.01–0.03 | 0.39 / 0.35 / 0.28 | 0.50 / 0.48 / 0.39 | 0.53 / 0.54 / 0.46 |
| (c) the same, α = 0.7 | 0.01–0.02 | 0.39 / 0.35 / 0.29 | 0.50 / 0.48 / 0.37 | 0.52 / 0.55 / 0.49 |
| U's accuracy at α = 0.5 | 0.571–0.586 | 0.734–0.786 | 0.780–0.831 | 0.818–0.842 |

- **(a) passes at its edge.** The largest distance is at the ends of the range: the median r_3 is
  still 0.00 at α = 0.1 and 1.00 at α = 0.9 (distance 0.098–0.099).

**What the numbers show: the amplification is gone, and what fails is the spread per sample.**
- **The slope at 0.5:** from about 2 to about 0.4. The per-sample median goes from 1.70–2.14 to
  0.28–0.46 (control), the mean from 3.7–4.2 to 0.70–0.84.
- **The median r_3 tracks α from 0.2 to 0.8.**
  - At 18,000 steps (control): 0.12–0.15 at 0.2, 0.27–0.33 at 0.3, 0.38–0.42 at 0.4, 0.48–0.49 at
    0.5, 0.57–0.60 at 0.6, 0.67–0.72 at 0.7, 0.85–0.88 at 0.8.
  - α on the dead node gives the same within 0.035.
- **U's accuracy at α = 0.5 rises from 0.57–0.59 to 0.82–0.84** (control).
- **The commitment is slower.** Uncommitted at α = 0.5: 0.87–0.90 at k = 3 and 0.60–0.64 at
  k = 4 (control).
- **The spread per sample barely narrows.**
  - At α = 0.5, r_3 per sample was close to uniform over [0, 1] before training (q10 0.10–0.12,
    q90 0.88–0.90), and it still is, slightly narrower (0.15–0.16, 0.82–0.86).
  - At α = 0.3, today's runs had 87–93% of the samples at r_3 < 0.1. At 18,000 steps it is 22–24%,
    and the rest are spread over the interval (q90 0.68–0.72).
  - The population's median is graded; a single sample's r_3 is α plus a wide offset of its own.
    That is what (b) and (c) fail on.

**The trend over 6,000 / 12,000 / 18,000, without a verdict** (no line was set between moving
and flat):
- **(a) and (c): moving, and slowing.**
  - (a) 0.14–0.18 → 0.10–0.12 → 0.10.
  - (c) gains 0.11–0.13 in the first 6,000 steps and 0.03–0.07 in the last 6,000, ending 0.25–0.34
    short of 0.8.
- **(b)'s tails: flat.** At α = 0.3, q10 is 0.00–0.02 at every checkpoint (0.15 asked). At
  α = 0.5 the q10–q90 range narrows from 0.77–0.80 to 0.66–0.71.

**The main cell (secondary, extrapolation in duration, through k = 7), at 18,000 steps:**

| main cell | seed 0 | seed 1 | seed 2 | today |
|---|---|---|---|---|
| uncommitted through k = 7, α = 0.3 / 0.7 | 0.17 / 0.17 | 0.02 / 0.02 | 0.09 / 0.09 | 0.00 |
| the largest abs(median r_3 − α) | 0.098 | 0.19 | 0.099 | 0.31–0.33 |
| U's accuracy at α = 0.5 | 0.611 | 0.440 | 0.559 | 0.522–0.530 |

- **Seed 1 diverges in the main cell after 6,000 steps,** while it improves in the control like the
  others.
  - Its medians are pushed back out: 0.01 at α = 0.2 and 0.99 at 0.8, at 12,000 and 18,000.
  - Uncommitted through k = 7 falls from 0.06 to 0.02.
  - U's accuracy at 0.5 falls from 0.544 to 0.519 to 0.440, below today's.
  - Uncommitted at α = 0.5 is already 0.61 at k = 3, against 0.80–0.90 in the other seeds and in
    its own control.
- **Seeds 0 and 2 improve** (uncommitted through k = 7: 0.07 → 0.14 → 0.17 and 0.02 → 0.03 →
  0.09).

## The per-sample offset (no training; not monotone, by the rule; the order is carried)

The graded runs' median r_3 tracks α, but a single sample's r_3 is α plus a wide offset of its own.
This asks what that offset is: whether α is carried per sample at all, whether the offset is the
same at every α, and what it follows.

**Setup.** `offset_diag.py` on the 18,000-step graded checkpoints (`b2_graded_s0`–`_s2`, final),
the control cell (d = 4, ℓ = 3: the sweep's 2,000 samples).
- **r_3 per sample** at the sweep's 16 path-side α values (0.02 … 0.98, with 0.22, 0.49, 0.51).
  It is computed as the sweep computes it: condition U, iteration 3 handed
  α E[a_1] + (1 − α) E[b_1], r_3 = sigmoid(logit a_2 − logit b_2).
- The sweep's JSON holds distributions only, so the module computes r_3 itself, iterating only to
  k = 3; a test checks that it equals the sweep's.

**Measures:**
1. **Monotonicity:** per sample, the Spearman correlation of r_3 with α over the 16 values; the
   fraction of samples monotone (r_3 never decreasing with α by more than 0.01).
2. **Offset stability:** b_s = r_3(0.5) − 0.5, and the residuals r_3(α) − α.
   - Across samples, the correlation between the residuals at two α values in [0.2, 0.8], mean
     over the pairs; and the correlation of each α's residual with b_s.
   - The share of the residuals' variance over [0.2, 0.8] that is between samples.
3. **What explains b_s:** R² of a linear fit, in sample and 5-fold cross-validated, per feature and
   per group:
   - **embeddings:** cos(E[a_1], E[b_1]); the norms of E[a_1], E[b_1], E[a_2], E[b_2];
   - **positions:** the list index of the edges a_1 > a_2 and b_1 > b_2 (the two read at k = 3),
     their signed and absolute distance, and whether the path's edge is listed first;
   - **all features together,** linear and with a **small nonlinear fit** (gradient-boosted
     regression trees: 100 trees of depth 3, learning rate 0.1, at least 20 samples per leaf; the
     same 5 folds), so that "neither" isn't an artifact of linearity.

**Thresholds, stated before running** (per seed):
- **monotone:** at least 0.9 of the samples monotone with the 0.01 tolerance;
- **stable offset:** the mean pair correlation ≥ 0.7;
- **a group's cross-validated R²:** ≥ 0.5 explained, 0.2–0.5 partly explained, below 0.2 not
  explained.

**The reading, five cases:**
1. **Not monotone:** α isn't carried per sample.
2. **Monotone, not stable:** the order is carried, noisily (precision).
3. **Monotone, stable, explained by the embeddings:** identity and confidence interfere. A separate
   confidence channel is the targeted fix.
4. **Monotone, stable, explained by the positions:** a context artifact.
5. **Monotone, stable, neither:** a stable bias from elsewhere, source unknown.

Two edges of the cases:
- If both groups explain b_s, both cases are reported.
- "Neither" also needs the trees' cross-validated R² below 0.5. If the trees explain b_s while
  neither linear group does, the report says "explained nonlinearly by the features together",
  without a group.

**Cost:** 16 α values × 3 iterations on 2,000 samples per run, and the fits (seconds): a few minutes
in all.

**Commands:**

```bash
sbatch -p "${PART:-l40s}" -J extrap_offset_diag --time=01:00:00 slurm/extrap.sbatch offset_diag \
    --runs checkpoints/extrap/b2_graded_s0 checkpoints/extrap/b2_graded_s1 checkpoints/extrap/b2_graded_s2 \
    --out checkpoints/extrap/branch_diag_offset_graded.json
python -m looped_lm.extrap.offset_diag --out checkpoints/extrap/branch_diag_offset_graded.json --report
```

**Result** (under a minute on an L40S; 2,000 samples; seeds 0 / 1 / 2 at 18,000 steps).

**The verdict, as the rule produced it: not monotone (α isn't carried per sample), in every seed.**
The fraction monotone with the 0.01 tolerance is 0.72 / 0.63 / 0.76, below the 0.9 line. The
offset is also not stable (the mean pair correlation is 0.60 / 0.60 / 0.61, below 0.7), and no group
explains it.

**What the numbers show.**
- **The order of α is carried.**
  - Per sample, the Spearman correlation of r_3 with α has median 1.00 in every seed: q10 0.81 /
    0.76 / 0.87, mean 0.93–0.96.
  - No sample's r_3 decreases with α overall: the Spearman correlation is ≤ 0 in none, and ≥ 0.5
    in 0.99–1.00 of the samples.
  - The non-monotone samples dip by little: the largest drop has median 0.030–0.035 (q90
    0.095–0.142), mostly in the middle of the range (0.22 → 0.3, 0.3 → 0.4, 0.6 → 0.7, 0.7 → 0.8).
  - Extra information (the label unchanged): monotone with a 0.05 tolerance 0.92 / 0.88 / 0.91,
    with 0.10 0.97 / 0.96 / 0.96.
  - The 0.01 tolerance was too strict for a softmax readout: r_3 moves by a few hundredths between
    neighbouring α without reversing the order.
- **Each sample has an offset, about 0.25 in sd, stable near 0.5 and fading toward the ends.**
  - b_s: median −0.02 to −0.01, q10 −0.34 to −0.35, q90 0.32 to 0.36, sd 0.24 / 0.25 / 0.26.
  - Its correlation with the residual r_3(α) − α is 0.87–0.90 at α = 0.4 and 0.6, 0.43–0.48 at
    0.2 and 0.8, and at most 0.04 at 0.02 and 0.98.
  - The share of the residuals' variance over [0.2, 0.8] that is between samples is 0.63–0.65.
  - Not a saturation artifact (computed by hand from the JSON): on ranks the mean pair
    correlation is 0.57, on logit residuals 0.49–0.51, both below 0.7 too.
- **Unexplained by any measured feature, linear or trees.**
  - Cross-validated R² is between −0.008 and 0.007 for the embeddings, the positions and all
    features together (in sample at most 0.015).
  - The boosted trees: −0.058 / −0.024 / −0.042.
  - No single feature correlates with b_s beyond 0.07 in absolute value.

## Interventions on the offset (no training; none, source unknown, by the rule)

The offset b_s is unexplained by the embeddings and the edge positions. These interventions change
one input of the step at a time and watch b_s.

**Setup.** `offset_diag.py --interventions` on the 18,000-step graded checkpoints, the control cell
(the same 2,000 samples), condition U, all 16 α values:
1. **Injection swap:** at iterations ≥ 3 (here: 3, where r_3 is read) the query's injected input
   (the prelude's output at "?") is another sample's: the donor, the previous sample of the batch,
   cyclically. The handoff is unchanged. Reported: the correlation of the new b_s with the
   sample's own b_s and with the donor's.
2. **Fixed handoff scale:** every handoff (iterations 2 and 3) is rescaled to one global RMS, the
   mean over the cell of the per-sample scale, instead of the query's own. Reported: the sd of
   b_s and the mean pair correlation.
3. **Restricted context:** at k = 3, in every core and coda layer, the query attends only to the
   edges a_1 > a_2 and b_1 > b_2 (their six tokens), BOS and itself. Reported: the sd of b_s.

For every intervention the report also gives the sd's ratio to the unchanged one, the mean pair
correlation, the correlation with the unchanged b_s, and the median r_3 per α.

**Added to the regression** (the "injection" group, also in "all" and in the trees): the
per-sample handoff scale, the norm of the injected input, and that input's cosine with E[a_1] and
with E[b_1]. The five cases still read the embedding and position groups; the new group is
reported with its class.

**Lines, stated before running** (per seed):
- **follows the donor:** the correlation of the new b_s with the donor's b_s ≥ 0.5, and higher than
  with the sample's own;
- **the sd of b_s,** as a ratio to the unchanged sd: ≤ 0.5 shrinks; 0.5–0.8 partly shrinks; above
  0.8 unchanged.

**The reading:**
- **b_s follows the donor** under the swap: the injection carries the bias;
- **the sd shrinks under the fixed scale:** the scale;
- **the sd shrinks under the restricted context:** context leakage;
- **if b_s doesn't follow the donor and no intervention shrinks the sd to 0.8 or below:** the source
  remains unknown.

The report applies these per seed; a partial shrink is reported as such. If only the swap's sd
shrinks, without b_s following the donor, the report says so; that case isn't in the reading.

**Command:**

```bash
sbatch -p "${PART:-l40s}" -J extrap_offset_diag --time=01:00:00 slurm/extrap.sbatch offset_diag --interventions \
    --runs checkpoints/extrap/b2_graded_s0 checkpoints/extrap/b2_graded_s1 checkpoints/extrap/b2_graded_s2 \
    --out checkpoints/extrap/branch_diag_offset_interv_graded.json
python -m looped_lm.extrap.offset_diag --out checkpoints/extrap/branch_diag_offset_interv_graded.json --report
```

**Result** (about a minute on an L40S; 2,000 samples; seeds 0 / 1 / 2 at 18,000 steps). Sections
(1)–(4) of the same job repeat the previous analysis, with the same numbers except "all" and the
trees, which now include the injection group (cross-validated R² −0.011 / 0.003 / 0.002; trees
−0.060 / −0.031 / −0.036).

**The verdict, as the rule produced it: none, the source remains unknown, in every seed.** b_s
doesn't follow the donor, and no intervention brings the sd to 0.8 or below.

| seed | swap: corr with own / donor's | swap sd ratio | scale sd ratio | restrict sd ratio | restrict: corr with own | restrict: median r_3 at 0.3 / 0.5 / 0.7 |
|---|---|---|---|---|---|---|
| 0 | 1.00 / 0.02 | 1.00 | 1.00 | 0.95 | 0.71 | 0.41 / 0.49 / 0.57 |
| 1 | 1.00 / −0.01 | 1.00 | 1.00 | 0.87 | 0.63 | 0.42 / 0.51 / 0.60 |
| 2 | 1.00 / 0.02 | 1.00 | 1.00 | 0.94 | 0.73 | 0.29 / 0.48 / 0.71 |

Unchanged: b_s sd 0.243 / 0.253 / 0.259, median r_3 0.30 / 0.48 / 0.69, 0.33 / 0.49 / 0.67,
0.27 / 0.49 / 0.72.

**What the numbers show.**
- **The swap and the fixed scale were weak tests:** the inputs they replace barely vary across
  samples.
  - The injected input's norm has a coefficient of variation of 0.3–1.2% (0.0028 / 0.0121 /
    0.0077); its cosine with E[a_1] has sd about 0.05.
  - The per-sample scale's coefficient of variation is 2–6% (0.032 / 0.022 / 0.059) around the
    global value (4.49 / 5.66 / 3.43).
  - Accordingly r_3 hardly moves (computed from the JSON): mean |Δr_3| over samples and α 0.0006 /
    0.0031 / 0.0011 under the swap, 0.009 / 0.008 / 0.016 under the scale.
  - So they rule out the injection and the scale as sources, but could only have shown them if
    those small differences carried the bias. The injection group's cross-validated R² agrees:
    −0.004 / −0.002 / 0.010, no feature of it beyond 0.006.
- **Restrict changes r_3 substantially and keeps about half of b_s.**
  - Mean |Δr_3| 0.119 / 0.122 / 0.091; mean |Δb_s| 0.12–0.14.
  - b_s's correlation with the unchanged b_s is 0.71 / 0.63 / 0.73: 0.51 / 0.39 / 0.54 of its
    variance kept. The rest is replaced by new variance of about the same size, so the sd ratio
    stays at 0.87–0.95.
  - In seeds 0 and 1 the restriction also flattens the tracking of α (median r_3 0.41–0.42 at 0.3,
    0.57–0.60 at 0.7; monotone with the 0.01 tolerance 0.41 in both); seed 2 tracks α almost as
    before (0.82 monotone).
- **What the restriction removes, and what it keeps.** At k = 3 it removes every context position
  but BOS and the edges a_1 > a_2 and b_1 > b_2. It doesn't remove those edges' contents:
  - the frozen context's keys and values are iteration 1's under the runs' mask (edge isolation
    and isolated targets), so each edge's depend only on its own tokens, BOS and its positions,
    not on the rest of the prompt;
  - at k = 3 the handoff is the blend itself (no dependence on h_2), and the only other inputs are
    the injected input and the scale, both ruled out above.
  - So under the restriction r_3, and the b_s with sd 0.22–0.24 it still has, are a function of
    a_1, b_1, the two edges' six tokens and their positions (with the nearly constant injected
    input and scale): an offset of about the same size arises from the lookup on the two edges
    alone. The full context changes which offset a sample gets by about half.


## The offset at the lookup (no training; partly at the lookup, near the line; content, not position)

The last check on the offset; the thread closes after it. The restriction above left an offset of
about the same size with only the two relevant edges in view, so these look at that lookup.

**0. Does the edge-isolation mask apply in iteration 1 of the frozen context? Yes.**
- `alpha_sweep.context` builds iteration 1 with the run's mask (`attention_mask(tok, isolation(t))`)
  in the prelude, core and coda, and keeps those keys and values for every later iteration. The
  graded runs have `edge_isolation` and `isolate_targets`.
- So each edge's kept keys and values depend only on its own three tokens, BOS and its positions
  (the keys carry the rotary position).
- Checked in the test on a tiny run with the same mask: exchanging the two relevant edges leaves
  every other edge's keys and values unchanged (they change without the mask). With the restricted
  context at k = 3 and the injected input and scale held, moving two other edges changes the
  step's output by exactly 0. The run below records the same check on the real checkpoints (the
  largest change of any other edge's keys and values under the position swap).

**Setup.** `offset_diag.py --lookup` on the 18,000-step graded checkpoints, the control cell (the
same 2,000 samples), condition U:
1. **Lookup asymmetry:** at α = 0.5, iteration 3, in the lookup layer (core 1), per head:
   - the path edge's attention logit minus the dead end's. An edge's logit is the logsumexp of its
     three tokens' logits (pre-softmax, SDPA's scale);
   - the path edge's attention share minus the dead end's. An edge's share is its three tokens'
     probabilities summed.

   Each per head and summed over heads; reported: the correlation with b_s, and the summed
   asymmetry's median and q10–q90. Positive: more attention on the path's edge (b_s > 0 is a bias
   toward the path).
2. **Position swap:** the edges a_1 > a_2 and b_1 > b_2 exchanged in the prompt (each edge's three
   tokens at the other's positions, content unchanged), the context recomputed, r_3 at all 16 α
   and b_s again. Reported: the correlation with the original b_s, the sd ratio, the median r_3.
   - Every other edge and the target list are unchanged (isolated). The query's own prompt tokens
     see the edges causally, so their keys and values can change with the order alone; the
     injected input and the scale did not carry the offset.

**The reading, set before running** (per seed):
- **|corr(asymmetry, b_s)| ≥ 0.5:** the offset is created at the lookup. The measure is the largest
  |correlation| over the asymmetries reported (logits and shares, summed and per head); the report
  names which.
- **The position swap's correlation ≤ −0.5:** position (RoPE) drives it; **≥ 0.5:** the edges'
  content drives it; **in between:** mixed.

**Cost:** one more context per batch and 16 α on it, plus one probed step: a few minutes in all.

**Command:**

```bash
sbatch -p "${PART:-l40s}" -J extrap_offset_lookup --time=01:00:00 slurm/extrap.sbatch offset_diag --lookup \
    --runs checkpoints/extrap/b2_graded_s0 checkpoints/extrap/b2_graded_s1 checkpoints/extrap/b2_graded_s2 \
    --out checkpoints/extrap/branch_diag_offset_lookup_graded.json
python -m looped_lm.extrap.offset_diag --out checkpoints/extrap/branch_diag_offset_lookup_graded.json --report
```

**Result** (about a minute; 2,000 samples; seeds 0 / 1 / 2 at 18,000 steps). Point 0 holds on the
real checkpoints: under the position swap no other edge's kept keys or values changed (largest
change 0 in every seed).

**The verdicts, as the rule produced them:**
- **Lookup:** seed 0 not attributed to the lookup (largest |correlation| 0.48), seeds 1 and 2
  created at the lookup (0.58, 0.54). In every seed the largest is the summed share asymmetry,
  and all three are near the 0.5 line: the label splits the seeds on margins of 0.02–0.08.
- **Position swap:** the edges' content drives it, in every seed (correlation with the original
  b_s 1.00 / 1.00 / 0.99).

| seed | corr with b_s: share summed | share per head | logit summed | swap: corr with b_s | swap: sd ratio |
|---|---|---|---|---|---|
| 0 | 0.48 | 0.01 / 0.00 / 0.07 / 0.06 | 0.11 | 1.00 | 1.00 |
| 1 | 0.58 | 0.09 / 0.05 / 0.02 / 0.05 | 0.14 | 1.00 | 1.00 |
| 2 | 0.54 | −0.06 / 0.14 / −0.06 / 0.17 | 0.17 | 0.99 | 1.00 |

**What the numbers show.**
- **Positions play no part.** Exchanging the two edges' slots leaves b_s as it was (correlation
  0.99–1.00, sd ratio 1.00) and the median r_3 within 0.01 at α = 0.3, 0.5 and 0.7.
- **The heads work in pairs** (computed from the JSON's per-sample asymmetries):
  - each head commits to one edge: its share asymmetry exceeds 0.5 in absolute value in 0.88–0.91
    of the samples (sd about 0.9 per head);
  - the four heads form two pairs whose asymmetries correlate at −0.97 to −0.98 (heads 0 and 3, 1
    and 2 in seeds 0 and 2; 0 and 2, 1 and 3 in seed 1): when one head takes the path's edge, its
    partner takes the dead end's;
  - which head takes which edge goes by node identity, not position: each head's asymmetry
    correlates with which edge is listed first, and with their distance, at most 0.04 in absolute
    value;
  - so a single head's asymmetry tells little about b_s (|correlation| at most 0.17), and neither
    do the logits (summed 0.11–0.17; per-head logit gaps of about ±6–8 at q10 / q90 swamp the
    residual). What correlates is the small imbalance left after the pairs cancel: the summed
    share asymmetry, sd 0.28 / 0.31 / 0.32.
- **That residual explains about a quarter to a third of b_s:** cross-validated R² 0.23 / 0.34 /
  0.30 on the summed share asymmetry; the four heads jointly, or with the logits, add nothing
  (0.24 / 0.34 / 0.30).
- **The rest arises later:** in what core 1 reads from the two edges' values, or in the coda.

**Hypothesis (untested):** the heads act as slots for the candidates, one candidate per head of a
pair; their number may bound how many candidates a blend carries.

**The offset thread is closed here.**

## Heads as slots (heads aren't the binding limit, by the rule)

**Question:** does the cost of wider frontiers at the hop after a fork fall with more attention
heads?

**Hypothesis:** heads act as slots for candidates. In the 4-head models of the offset check, the
lookup layer's heads work in pairs, each head committing to one edge and the pair splitting the two
candidates.

**The one change:** 8 heads × 32 dims instead of 4 × 64, in every layer, at width 256.
- **The same parameter count, exactly:** the attention's projections keep their shapes (qkv 768 ×
  256, output 256 × 256) and RoPE has no parameters. The smoke test below gives 4,855,040 for
  both.
- **Confirmed for the existing 4-head models:** `extrap_p1` was built with WIDTH / 64 = 4 heads, and
  the graded models report 4 heads.

### Pipeline

Identical for 4 and 8 heads, seeds 0–2:
1. **Phase 1:** the existing `extrap_p1_s<seed>` (4 heads); for 8 heads, the same recipe into
   `extrap_p1h8_s<seed>` (`HEAD_DIM=32`).
2. **Single fork:** S-TF (frozen context, soft handoff, frontier targets, the mask, self-loops,
   n_offset 1) with the snapped handoff (`--eval_snap 0.1`) in the stage checks from the start,
   stages 1–4, gated (threshold 0.9, 30,000-step stage limit), from phase 1. Runs
   `b2_h{4,8}_stf_s<seed>`.
   - A run that hits a stage limit is flagged, and step 3 continues from its last checkpoint.
3. **Multi-fork:** fork trees, stages 3–4 with a fixed budget, stage 3 6,000 steps and stage 4
   18,000, from step 2's last checkpoint. Runs `b2_h{4,8}_mf_s<seed>`.
   - **Stage 4's 18,000 steps through the extension:** a 6,000 + 6,000 run, then
     `--extend_steps 12000`. The learning rate is constant after warm-up, and the resume restores
     the weights, the optimizer, the step and the data stream (tested equal to an uninterrupted
     run), so this is the 6,000 / 18,000 budget.
   - **The 12,000-step trend** comes with it: the extension keeps `ckpt_step12000.pt`,
     `grid_step12000.json` and `result_step12000.json`.

The existing 4-head runs (`b2_mf_stf`) are not reused: they come from S-TF trained 30,000 steps at
stage 2 on its own handoff, then resumed with the snapped one. Their numbers at the same budget
(24,000 steps: width-3 and width-4 gaps 0.196 and 0.386) are the scale of the effect, not the
comparison.

### Measures

**Primary: path survival at d = 4, k = 3 by the width of F_2 (2 / 3 / 4)**, the primary cell of
"More forks" (`halt_diag`, 4,000 samples), at 24,000 steps and at 12,000 for the trend; with the
same split by side (`halt_diag --split`, 16,000 samples).

**Mechanism** (`head_slots.py`, 4,000 samples at d = 4, the same cell):
- **The input:** the model's snapped forward, kept to the samples whose snapped support at k = 2
  equals F_1 = {a_1, c_1}. The vector handed to k = 3 is then exactly the even mix of a_1 and
  c_1, the same input for both head counts.
- **The candidates:** the nodes of F_2, each read through its edge from its parent in F_1 (three
  tokens). A forking a_1 has two such edges.
- **Per head, in the lookup layer (core 1):** each candidate's share of the head's attention on the
  candidates' edges. The head **commits** to the candidate with the largest share if that share is
  ≥ 0.75 (also reported at 0.6 and 0.9), else to none; and the role of that candidate (a_2, its
  sibling, or one of c_1's children).
- **The pairing structure:** per pair of heads, the fraction committing to the same candidate; at
  width 2 also the correlation of their share differences (a_2's edge minus the other's), as in
  the offset check.
- **Coverage:** the number of distinct candidates the committed heads cover, by width (at most the
  number of heads), and the fraction with every candidate covered.
- **The link to survival:** a_2 kept at k = 3 when a committed head covers a_2, and when none does.
- Reported per width and per side / width, for both head counts.

### The prediction, stated before results

Gaps: gap_w = survival at width 2 − survival at width w, in the primary cell at 24,000 steps. The
4-head reference is pooled over its 3 runs (the seeds aren't paired across head counts: different
initializations sharing only the data stream).
- **Uninformative widths:** where the 4-head pooled gap is below 0.10, halving it is within noise (the
  SE of a gap is about 0.02); that width is reported as uninformative instead of a verdict.
- **The gaps halve:** in at least 2 of the 3 8-head runs, the gap at every informative width (3 and
  4) is at most half the 4-head pooled gap, in the same run.
- **The coverage tracks the width:** the 8-head runs' mean coverage (at 0.75, pooled) is ≥ w − 0.5
  at widths 2, 3 and 4.
- **Heads as slots is supported** if the gaps halve and the coverage tracks.
- **Otherwise:**
  - the gaps halve without the coverage tracking: the width cost falls with more heads, but not
    through slots;
  - the coverage tracks without the gaps halving: the heads cover the candidates, and the loss
    happens downstream;
  - neither: heads aren't the binding limit. Caveat: 32-dim heads may be too narrow; the follow-up
    would be 8 × 64 at width 512.
- **The verdict's scope:** full with both widths informative; partial (on the informative width
  alone, so marked) with one; none with neither.
- **The guard:** a gap can also shrink because width 2 gets worse. If the 8-head width-2 survival
  (pooled) is more than 0.03 below the 4-head one, the report flags it next to the verdict.

`head_slots.py --verdict` applies these from `halt_diag`'s and its own JSONs.

### Plan check: what is ill-defined or confounded

- **Step 2 is gated,** so the training before step 3 can differ between head counts and seeds. The
  steps per stage are reported next to the result; a run that hits a stage limit is flagged.
- **32-dim heads differ in more than their number:** the logits' scale (1 / √32), 16 RoPE frequency
  pairs instead of 32, and less room per query and key for content. The offset check found the
  lookup driven by content, not position, so narrower keys are the likelier cost (the caveat above).
- **Phase 1 ends by its criterion,** not at a fixed length, so 8 heads may train a different number
  of steps there. Reported (the 4-head runs ended at 5,500–5,750).
- **Width comes with shape** (width 2: S2, 3: S3, 4: S4b), as in "More forks". The split by side
  isolates the path side, where all of the width-3 cost was.
- **Commitment is a definition,** set here; coverage is capped at 4 for the 4-head models. Width 4
  can still be covered with 4 heads, so "tracks" doesn't favour 8 heads by construction; the pairs
  seen at 4 heads would cover 2 distinct candidates.
- **τ = 0.1 is fixed:** an even readout gives 1/w per node (0.25 at width 4). A cost from the snap is
  the same for both head counts.
- **The mechanism's samples are a subset:** those whose support at k = 2 equals F_1 (at one fork,
  d = 4, the support matched at k = 2 in 0.993–0.999 of the samples; the fraction is reported). The
  coverage reads the lookup on an exact input; the survival is over every sample of the cell.

### Implementation

- **`slurm/train_looped_lm.sbatch`:** `HEAD_DIM` (default 64), heads = WIDTH / HEAD_DIM.
- **`train_extrap.py`:** unchanged; `--num_heads` and `--head_dim` were already flags, and
  `--init_from` refuses a different model config.
- **`head_slots.py`:** the mechanism and the verdict, with tests. `halt_diag.py` and the grid don't
  depend on the number of heads.
- **The smoke test** (CPU, done): phase 1 for 4 × 64 and 8 × 32 (4 steps each), then S-TF with
  `--eval_snap 0.1` from those weights, stages 1–2 (the ⊥ row added to the embedding, the snapped
  checks and grid); then fork trees, stages 3–4 with the budget and the extension (resumed at the
  budget's end, the earlier checkpoint kept); then `halt_diag`, `head_slots` and `--verdict` on
  them. All ran, for both head counts. The untrained weights keep no sample at k = 2, so the
  mechanism's and the verdict's numbers were empty there (the verdict reports the widths as
  missing); the unit test covers them.

### Cost (estimates)

| part | per run | total |
|---|---|---|
| Phase 1, 8 heads (3 runs) | about 8–20 minutes | about 0.5 GPU-h |
| Step 2, single fork, gated (6 runs) | 10 minutes – 2 h; about 3–6 h at every stage limit | about 3–8 GPU-h; up to about 30 |
| Step 3, fork trees, 24,000 steps (6 runs) | 1.5–2 h (93–171 ms per step at 774 tokens) | about 9–12 GPU-h |
| `halt_diag` (cell and split), 12,000 and 24,000 steps; `head_slots` | | about 2–4 GPU-h |

**Total:** about 15–25 GPU-h expected; up to about 45 if step 2 runs to its stage limits.

### Commands

```bash
# 0. phase 1, 8 heads (the 4-head runs exist)
for s in 0 1 2; do
    RUN_NAME=extrap_p1h8_s$s DEPTH=2 WIDTH=256 HEAD_DIM=32 SEED=$s sbatch -p "${PART:-l40s}" \
        -J looped_lm_extrap_p1h8_s$s --time=01:00:00 slurm/train_looped_lm.sbatch --prelude_layers 1 \
        --coda_layers 1 --mlp_hidden 1024 --n_loops 2 --injection linear --n_loops_min 1 --n_loops_max 2 \
        --data_config looped_lm/diagnostics/configs/induction_long.json --steps 15000 --lr 3e-4 \
        --min_lr_ratio 1.0 --compile true --end_logs 3 --end_threshold 0.95 --end_extra 2000
done

B2="--preset pilot --branching 2 --dead_end_shorter true --dead_end_terminals true --edges 136 \
    --n_offset 1 --self_loops true --edge_isolation true --isolate_targets true"
STF="--walk_supervision true --walk_target frontier --frozen_context true --handoff soft --eval_snap 0.1"
# 1. single fork: the 4-head runs now; the 8-head runs once their phase 1 has ended (end.json completed)
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_b2_h4_stf_s$s --time=08:00:00 slurm/extrap.sbatch train_extrap $B2 $STF \
        --num_heads 4 --head_dim 64 --run_name b2_h4_stf_s$s --seed $s \
        --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
done
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_b2_h8_stf_s$s --time=08:00:00 slurm/extrap.sbatch train_extrap $B2 $STF \
        --num_heads 8 --head_dim 32 --run_name b2_h8_stf_s$s --seed $s \
        --init_from checkpoints/looped_lm/extrap_p1h8_s$s/ckpt_latest.pt
done

MF="--preset pilot --branching 2 --fork_tree true --dead_end_shorter true --dead_end_terminals true --edges 248 \
    --n_offset 1 --self_loops true --edge_isolation true --isolate_targets true --stages 3,4 \
    --stage_budget true --stage_steps 6000"
# 2. fork trees, once step 2 has ended: 6,000 + 6,000, then stage 4 extended by 12,000 (queued behind it)
for h in 4 8; do
    if [ $h = 4 ]; then HD="--num_heads 4 --head_dim 64"; else HD="--num_heads 8 --head_dim 32"; fi
    for s in 0 1 2; do
        A="$MF $STF $HD --run_name b2_h${h}_mf_s$s --seed $s --init_from checkpoints/extrap/b2_h${h}_stf_s$s/ckpt_latest.pt"
        jid=$(sbatch --parsable -p "${PART:-l40s}" -J extrap_b2_h${h}_mf_s$s --time=04:00:00 \
            slurm/extrap.sbatch train_extrap $A)
        sbatch -p "${PART:-l40s}" --dependency=afterok:$jid -J extrap_b2_h${h}_mf_x_s$s --time=04:00:00 \
            slurm/extrap.sbatch train_extrap $A --extend_steps 12000
    done
done

# 3. after the extensions: the cell, the split and the mechanism, at 24,000 and 12,000 steps
for h in 4 8; do
    R="checkpoints/extrap/b2_h${h}_mf_s0 checkpoints/extrap/b2_h${h}_mf_s1 checkpoints/extrap/b2_h${h}_mf_s2"
    for c in latest step12000; do
        sbatch -p "${PART:-l40s}" -J extrap_halt_h${h}_$c --time=02:00:00 slurm/extrap.sbatch halt_diag --snap $R \
            --ckpt $c --samples 4000 --out checkpoints/extrap/halt_diag_h${h}_$c.json
        sbatch -p "${PART:-l40s}" -J extrap_split_h${h}_$c --time=01:00:00 slurm/extrap.sbatch halt_diag --split \
            --snap $R --ckpt $c --samples 16000 --out checkpoints/extrap/halt_diag_split_h${h}_$c.json
        sbatch -p "${PART:-l40s}" -J extrap_head_slots_h${h}_$c --time=01:00:00 slurm/extrap.sbatch head_slots \
            --runs $R --ckpt $c --out checkpoints/extrap/branch_diag_head_slots_h${h}_$c.json
    done
done

# 4. the verdict (locally, after fetching)
python -m looped_lm.extrap.head_slots --verdict \
    --halt4 checkpoints/extrap/halt_diag_h4_latest.json --halt8 checkpoints/extrap/halt_diag_h8_latest.json \
    --slots4 checkpoints/extrap/branch_diag_head_slots_h4_latest.json \
    --slots8 checkpoints/extrap/branch_diag_head_slots_h8_latest.json
```

### Result

All runs completed. Seeds 0 / 1 / 2 throughout.
- **Phase 1, 8 heads:** completed; above 0.95 from steps 3,700 / 4,150 / 4,000, ended at 5,800 /
  6,250 / 6,100 (the 4-head runs: 3,400–3,650, 5,500–5,750).
- **Single fork:** all 6 runs passed stages 1–4, none at a stage limit (nothing to flag); in
  16,000 / 16,500 / 15,500 steps (4 heads) and 16,000 / 13,000 / 20,500 (8 heads).
- **Fork trees:** all 6 ended at 24,000 steps (stage 3 6,000, stage 4 18,000 with the extension).

**The verdict, as the rule produced it: heads aren't the binding limit** (caveat: 32-dim heads may
be too narrow; the follow-up would be 8 × 64 at width 512). Both widths are informative; neither
condition holds. The same verdict at 12,000 steps.

The primary cell (d = 4, k = 3), survival by the width of F_2:

| width | 4 heads, pooled | 8 heads, pooled | 8 heads per run |
|---|---|---|---|
| 1 | 0.998 | 0.999 | 0.998 / 1.000 / 1.000 |
| 2 | 0.966 | 0.960 | 0.960 / 0.965 / 0.956 |
| 3 | 0.769 | 0.762 | 0.763 / 0.754 / 0.770 |
| 4 | 0.564 | 0.591 | 0.558 / 0.616 / 0.598 |

- **Width 3:** the 4-head gap 0.197; the 8-head gaps 0.197 / 0.211 / 0.186: not halved (unchanged).
- **Width 4:** the 4-head gap 0.403; the 8-head gaps 0.403 / 0.349 / 0.358 (pooled 0.370), against a
  halving line of 0.20: not halved.
- **Coverage, 8 heads at 0.75:** 1.51 / 1.04 / 0.35 at widths 2 / 3 / 4: does not track (it falls
  with the width).
- **The guard:** not triggered (width 2: 0.960 against 0.966).
- **12,000 → 24,000 steps** (pooled gaps): width 3 0.237 → 0.197 (4 heads), 0.233 → 0.198 (8);
  width 4 0.402 → 0.403 and 0.379 → 0.370.
- **The new 4-head runs reproduce the earlier ones** at the same budget: 0.966 / 0.769 / 0.564 at
  widths 2 / 3 / 4, against 0.961 / 0.765 / 0.575.

**By side** (a_2 kept, per run):

| case | 4 heads | 8 heads |
|---|---|---|
| path side, width 3 | 0.460 / 0.470 / 0.483 | 0.411 / 0.401 / 0.450 |
| dead side, width 3 | 0.976–0.982 | 0.983–0.989 |
| both fork, width 4 | 0.579–0.586 | 0.570–0.600 |

The path side at width 3, where all the width cost is, is 0.02–0.07 lower with 8 heads.

**The mechanism** (`head_slots.py`; 0.990–0.994 of the samples have the support at k = 2 equal to
F_1):
- **The coverage falls with the width for both head counts:** 4 heads 1.61 / 0.99 / 0.01 at
  widths 2 / 3 / 4 (at 0.75).
  - At width 3 the committed heads go only to the child of the F_1 node that doesn't fork: a_2 on
    the dead side, c_1's child on the path side; never to the forking node's two children. So on
    the path side a_2 is covered in almost no sample.
  - At width 4 (both F_1 nodes fork) almost no head commits (4 heads 0.00; 8 heads 0.00–0.28 per
    head).
- **When a committed head covers a_2 it is kept** in 0.96–0.99 of the samples (width 2, and the
  dead side at width 3).
- **4 heads, at width 2:** every head commits in 0.75–0.78 of the samples, each head's strongest
  partner anti-correlated at −0.92 to −0.94: the pairs of the offset check, in every seed.

**Per-seed head usage, 8 heads** (width 2): the extra heads are not used as more slots.
- **Seed 0:** all 8 heads commit (0.75–0.78 of the samples), in looser pairs: each head's
  strongest partner correlation −0.62 to −0.84.
- **Seed 1:** only 3 of the 8 heads attend to the candidates' edges (mass 0.51–0.65); the other 5
  put about 0.01 there.
- **Seed 2:** the heads mostly commit to the same candidate (two heads agree in 0.67 of the
  samples, against 0.24–0.25 with 4 heads); with neither side forking every candidate is covered in
  only 0.38 of the samples (4 heads: 0.99). No anti-correlated pairs.

**Hypothesis (untested): a head commits to a parent in F_1, not to a candidate.** It attends to one
component of the blend, and splits its attention between that parent's two edges when the parent
forks. That would explain why no head commits to a forking node's children (each gets about
half), why the coverage collapses at width 4, and why more heads don't help: there are two parents
at every width. If so, the slots, if any, are per component of the blend, and a wider 8 × 64 model
would not help either. A commitment measure at the parent level tests it (below).

### Check: the readout by role, and commitment per parent (no training; below probability flow, by the rule; per parent in 5 of 6)

On `b2_h4_mf_s0`–`_s2` and `b2_h8_mf_s0`–`_s2` at 24,000 steps, the same cell and samples as the
mechanism (d = 4, k = 3; the support at k = 2 equal to F_1, so the blend handed over is the even
mix of a_1 and c_1). `head_slots.py --parents`.

**1. The readout by role.** Each F_2 node's readout probability at k = 3 (softmax over the node
tokens): mean and q10 / q50 / q90, per role, in the cells path / 3 (a_1 forks: a_2 and its sibling,
and c_1's child), dead / 3 (c_1 forks: a_2, and c_1's two children) and both / 4. Next to two
predictions:
- **uniform over the frontier,** the training target: 1/3 each at width 3, 1/4 at width 4;
- **probability flow,** the correct belief under the generator's fair coin at every fork: each
  parent keeps its half and splits it among its children. Path side 1/4, 1/4 (a_2, its sibling),
  1/2 (c_1's child); dead side 1/2 (a_2), 1/4, 1/4; width 4 1/4 each (the same as uniform).

**The ratio:** the mean probability of a forking parent's child over the mean probability of the
non-forking parent's child, per cell (width 3); uniform predicts 1.0, probability flow 0.5. The
per-sample median is reported alongside.

**2. Commitment per parent.** A head commits to a parent (a_1 or c_1) if ≥ 0.75 of its attention on
the candidates' edges falls on that parent's edges (also 0.6 and 0.9). The parent coverage is the
number of distinct parents among the committed heads (at most 2), by width over the cells where
both parents have candidates: width 2 with neither side forking, width 3 both sides, width 4.
Path / 2 (c_1's dead end has ended, so one parent only) is reported apart.

**The reading, set before running** (per run):
- **the ratio within 0.1 of 0.5:** the readout follows probability flow;
- **within 0.1 of 1.0:** uniform;
- **below 0.4:** it under-weights the branching parent's children, even relative to probability
  flow;
- otherwise in between. Read per cell (path / 3, dead / 3).
- **Parent coverage near 2 at every width supports the hypothesis** (commitment per parent).
  "Near 2" is set at ≥ 1.8, at 0.75, at widths 2, 3 and 4.

**Cost:** one forward to k = 3 on 4,000 samples per run, as the mechanism: a few minutes per head
count.

```bash
for h in 4 8; do
    R="checkpoints/extrap/b2_h${h}_mf_s0 checkpoints/extrap/b2_h${h}_mf_s1 checkpoints/extrap/b2_h${h}_mf_s2"
    sbatch -p "${PART:-l40s}" -J extrap_head_parents_h$h --time=01:00:00 slurm/extrap.sbatch head_slots --parents \
        --runs $R --out checkpoints/extrap/branch_diag_head_parents_h$h.json
done
python -m looped_lm.extrap.head_slots --out checkpoints/extrap/branch_diag_head_parents_h4.json --report
```

#### Result

All 6 runs at 24,000 steps; 4,000 samples each (path / 3 about 445–449, dead / 3 about 658–661,
both / 4 about 1,355–1,365). Seeds 0 / 1 / 2 throughout.

**The verdicts, as the rule produced them:**
- **The ratio: under-weights the branching parent's children, even relative to probability flow,**
  in all 6 runs, on both sides.
- **Parent coverage supports commitment per parent in 5 of 6 runs.** 8 heads seed 2 does not
  support it.

| run | ratio, path / 3 (median) | ratio, dead / 3 (median) | parent coverage at 0.75, widths 2 / 3 / 4 |
|---|---|---|---|
| 4 heads s0 | 0.269 (0.216) | 0.275 (0.236) | 1.99 / 1.99 / 1.99 |
| 4 heads s1 | 0.239 (0.199) | 0.256 (0.207) | 1.99 / 1.99 / 1.99 |
| 4 heads s2 | 0.267 (0.224) | 0.274 (0.233) | 1.99 / 1.98 / 1.99 |
| 8 heads s0 | 0.234 (0.181) | 0.241 (0.186) | 2.00 / 1.99 / 2.00 |
| 8 heads s1 | 0.192 (0.143) | 0.195 (0.150) | 1.86 / 1.85 / 1.85 |
| 8 heads s2 | 0.217 (0.170) | 0.218 (0.178) | 1.38 / 1.40 / 1.40 |

**The readout by role** (mean readout probability at k = 3, over the 6 runs):

| role | probability flow | measured | uniform |
|---|---|---|---|
| the non-forking parent's child, width 3 | 0.50 | 0.55–0.65 | 0.333 |
| each of the forking parent's children, width 3 | 0.25 | 0.12–0.16 | 0.333 |
| each node, width 4 | 0.25 | 0.18–0.20 | 0.25 |

- **The readout is far from uniform, the training target:** it sharpens toward the
  non-forking parent's single child, above probability flow (4 heads 0.55–0.59, 8 heads
  0.59–0.65), and gives each child of the forking parent about half of probability flow's 0.25.
- **The two sides are symmetric:** the ratios on the path side and the dead side agree within
  0.02 in every run. So the readout depends on the role, not on which node is a_2.
- **F_2 gets less of the total at width 4:** 0.74–0.78 of the readout, against 0.85–0.90 at
  width 3. The rest goes to nodes outside F_2. At width 4 the four nodes get about the
  same mean (0.18–0.20), so there is no role to favour.
- **8 heads under-weight a little more than 4 heads:** ratios 0.19–0.24 against 0.24–0.28. This
  matches the 8-head path side at width 3 being 0.02–0.07 lower in the split.

**How this accounts for the path side's survival:** a_2 is kept at k = 3 exactly when its readout
probability is ≥ τ = 0.1, since the snapped support is the set of nodes at or above τ. On the
path side at width 3, a_2 is a forking parent's child. Its median probability is 0.064–0.090, below
τ, so it is dropped in more than half the samples: 0.40–0.48 kept. On the dead side a_2 is the
non-forking parent's child, with medians 0.58–0.69: 0.98–0.99 kept. At width 4 the medians are
0.11–0.14, just above τ: 0.57–0.60 kept. So the width cost at the hop after a fork is the
readout's under-weighting of a forking parent's children, which pushes them below the snap's
threshold.

**Commitment per parent:**
- **4 heads, and 8 heads seed 0:** coverage per parent is 1.98–2.00 at every width, with both
  parents covered in 0.98–1.00 of the samples. Per candidate it was 1.61 / 0.99 / 0.01 (4 heads).
  So the heads commit to a_1 or c_1, and split their attention between a forking parent's two
  edges.
- **8 heads seed 1:** 1.85–1.86, just above the 1.8 line. Only about 3 heads commit at 0.75
  (2.9–3.8 on average), matching the 5 idle heads found earlier.
- **8 heads seed 2:** 1.38–1.40, flat across the widths, with both parents covered in only
  0.38–0.40 of the samples. Nearly every head commits (7.8 of 8), but most commit to the same
  parent. This is the herding seen at width 2 earlier: the shortfall comes from the heads agreeing,
  not from the width.
- **Path / 2** (one parent only): coverage 1.00, every head committed, in every run.

**Hypothesis (untested): viability and confidence compete in one softmax.** A forking parent
delivers about half-strength evidence to each of its children: the head committed to it splits its
attention between two edges. The readout's softmax turns that half-strength evidence into
probabilities well below half the non-forking child's (ratios 0.19–0.28, not 0.5). One softmax has
to say both which nodes are still viable and which one the walk is on. Committing to a line
pushes the forking parent's children toward zero, and the snap then drops them.

**The thread is closed here.** A single blended state did not learn to keep the alternatives while
committing to a line. No further diagnostics on it.

## Bounded latent reasoning, stage A: the walker (the gate holds, 3 of 3, after a fixed extension; first attempt 2 of 3)

The first stage of the plan in `docs/Bounded_Latent_Reasoning_plan.md` (the reference: the stages,
the criteria). Stage A trains the walker that stages B and C freeze: a hard-handoff loop that walks
one named branch from a fork to its end, the target or a dead end, and settles there. Only what
stage A needs is built; the outer state, the feedback head, the gate and the keys are not.

### The task: proposals (`--proposal`, `--absorbing_dead_end`)

- **The prompt names the branch:** each query is "Q: x try c ?", c one of x's two children (`try`
  is a new token after the strides, id 2069; the vocabulary is 2,070 tokens, every earlier id
  unchanged). The walk starts at c; the answer is where it ends, the target t or ⊥.
- **Absorbing ⊥:** one edge "⊥ > ⊥" per sample, so a walk that reaches ⊥ stays there, as a target
  stays on its self-loop. The hard decoder (`frozen.walk_ids`) then decodes to ⊥ as well as the node
  names; runs without the flag decode as before.
- **Depth is counted from c:** the walk depth h is the hops from c to t (a path branch of h + 1
  nodes) or to ⊥ (a dead end of h nodes and its "> ⊥"). So h = 1 is a genuine hop, with a fork at
  x, from the first stage on.
- **The shapes:** every component has two branches from its source. Each query draws its side with
  probability 1/2 (c heads the target's branch: success; or the dead end: failure); the other
  branch's walk depth is uniform over 1 … 4, independent of the side, so the lengths don't tell
  the outcome (`dead_end_shorter` is off). One h per sample; distractors drawn the same way;
  target-less padding has two dead ends.
- **The walk:** iteration 1 reads c, iterations 2 … h + 1 make the h hops (the last into t or ⊥),
  iteration h + 2 confirms (t > t, ⊥ > ⊥). The per-iteration targets are c, …, the terminal, then
  the terminal again; `outcome` per query says which side.

### Runs

- **The model:** prelude 1, core 2, coda 1, width 256, 4 heads, about 4.86 M parameters, from the
  phase 1 weights `extrap_p1_s{0,1,2}` (the embedding grows by 11 rows: ⊥ and the tail up to `try`).
- **The data:** 160 edges (h up to 12 with the other branch at most 4), 8 targets, 4 queries, batch
  128, learning rate 3e-4, edge isolation with the target list isolated, target self-loops.
- **Training:** the hard handoff, teacher-forced, with supervision at every iteration (walk weight
  0.5). Stages 2, 3, 4 (depths 1 … D_s each), counts D_s + 2 … 2 D_s + 2 (`--n_offset 2`: halting
  takes h + 2 iterations), stage threshold 0.98, at most 30,000 steps per stage.
- **Expected:** 2,000–10,000 steps at about 110 ms: 5–20 minutes per run (H on single chains took
  2,000 steps; H-TF on these graphs walked right after a right first hop, 0.995–1.000). The bench
  first.

### The gate, set before results (`walker.py`)

On the held-out sets of h = 1 … 4 (split eval, 2,000 samples each), query 0 (all queries reported):
- **Per-hop accuracy:** the true node handed over at every iteration; each hop k = 1 … h + 1 (pooled
  over the sides) and the two confirmation hops (t > t, ⊥ > ⊥) apart. With the hard handoff this is
  also each hop's accuracy on the model's own walk where the hop before was right.
- **Halting outcome:** on its own walk, to the largest training count (10): stop at the first k ≥ 2
  that repeats k − 1. A listed target is success, ⊥ failure, anything else or no fixed point
  unresolved. Correct: stopped on the true target (success side) or on ⊥ (failure side).
- **Passes** if every hop cell ≥ 0.98 and halting is correct in ≥ 0.98 on each side at each h, in 3 of
  3 seeds.
- **Fallback, set before results:** if every hop passes except the ⊥ > ⊥ confirmation, no retraining;
  it is reported, and decoding ⊥ is terminal by rule (halting under that rule must pass).
- Reported, not gated: the hops after h + 2, halting at 40 iterations, the grid to h = 12.

### Commands

```bash
A="--stages 2,3,4 --edges 160 --num_targets 8 --num_queries 4 --branching 2 --proposal true \
   --absorbing_dead_end true --dead_end_terminals true --self_loops true --edge_isolation true \
   --isolate_targets true --frozen_context true --handoff hard --walk_supervision true \
   --n_offset 2 --threshold 0.98"
# 0. bench (writes nothing)
sbatch -p "${PART:-l40s}" -J extrap_blrA_bench --time=00:30:00 slurm/extrap.sbatch train_extrap $A \
    --run_name blrA_bench --bench_steps 200
# 1. the 3 runs
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrA_s$s --time=06:00:00 slurm/extrap.sbatch train_extrap $A \
        --run_name blrA_s$s --seed $s --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
done
# 2. the gate, once all three have result.json
sbatch -p "${PART:-l40s}" -J extrap_blrA_gate --time=01:00:00 slurm/extrap.sbatch walker \
    --runs checkpoints/extrap/blrA_s0 checkpoints/extrap/blrA_s1 checkpoints/extrap/blrA_s2 \
    --out checkpoints/extrap/walker_gate.json
python -m looped_lm.extrap.walker --out checkpoints/extrap/walker_gate.json --report
```

### Result: the first attempt

**Bench (L40S, the last stage):** 123.6 ms per step. All three runs passed every stage, in 6–7
minutes each (seeds 1 and 2 were resubmitted after a compile-cache error on one node, before their
first step):

| run | h ≤ 2 passed | h ≤ 3 passed | h ≤ 4 passed (end) |
|---|---|---|---|
| s0 | step 1,500 | 2,000 | 2,500 |
| s1 | 1,500 | 2,000 | 2,500 |
| s2 | 2,000 | 2,500 | 3,000 |

**The gate, as the rule produced it: doesn't hold, 2 of 3 runs pass.** Seed 0 fails one entry:
halting at h = 4 on the success side, 0.978 (962 of 984; the line is 965). Seeds 1 and 2 pass,
their lowest halting 0.984 and 0.982.

| run | lowest hop cell | lowest halting | the case |
|---|---|---|---|
| s0 | 0.993 | 0.978 (h4, success) | fail |
| s1 | 0.993 | 0.984 (h2, success) | pass |
| s2 | 0.993 | 0.982 (h3 and h4, success) | pass |

- **Every hop cell passes in every run** (lowest 0.993). The confirmation hops, t > t and ⊥ > ⊥, are
  0.999–1.000, so the fallback (⊥ terminal by rule) isn't needed; halting under it is the same.
- **Halting is the binding part:** the hops' errors (up to 0.7% each) compound over the walk.
- **The success side is the weaker one:** 0.978–0.998 against 0.989–0.999 on the failure side. Path
  walks fail mostly by ending in ⊥ (0.2–1.2% of them), then on another node (up to 0.8%); a wrong
  target is rare (at most 0.6%).
- **Stopping is on time:** the mean stop is h + 2 (3.00–6.00), and 40 iterations give the same
  correct rates as 10.
- **All queries** (reported, not gated) agree: lowest cell 0.994, success side 0.980–0.997.

**The setup's flaw:** the stage threshold (0.98) was the gate's own line, and a stage ended at its
first check at or above it. So every run stopped training right at the line, with no margin; seed
0's miss is three samples.

**The held-out set:** the gate read split eval, seed 12345, 2,000 samples per depth. The stage checks
read the first 1,000 of the same set, so half the gate's samples were ones the checks had seen
(the checks select when a stage ends, not the weights).

### Second attempt: a fixed extension

The gate unchanged. Set before running:
- **Each run resumes from its final checkpoint** (steps 2,500 / 2,500 / 3,000) and trains a fixed
  5,000 steps at the last stage (h ≤ 4, counts 6–10), with no early stop (`--extend_steps 5000`, now
  also for runs that ended at the threshold: the stage ends with reason "extended"; the earlier
  result, grid and stage checkpoint are kept under their step).
- **The gate is read on the final checkpoint** (`ckpt_latest`, steps 7,500 / 7,500 / 8,000), not the
  best.
- **On a held-out set the stage checks never read:** split eval, seed 23456, the same sizes (2,000
  per depth, h = 1 … 4; `walker.py --eval_seed`).
- **The prediction: 3 of 3 pass.** If a seed still fails, no further extension: its failures are
  reported by depth, as path walks ending in ⊥, on another node, or on a wrong target.
- **Cost:** 5,000 steps at 124 ms, about 10 minutes per run, with the checks and the grid about 15.
- **Output:** `checkpoints/extrap/halt_diag_walker_gate2.json` (fetched with the halt_diag files).

```bash
A="--stages 2,3,4 --edges 160 --num_targets 8 --num_queries 4 --branching 2 --proposal true \
   --absorbing_dead_end true --dead_end_terminals true --self_loops true --edge_isolation true \
   --isolate_targets true --frozen_context true --handoff hard --walk_supervision true \
   --n_offset 2 --threshold 0.98"
J=""
for s in 0 1 2; do
    j=$(sbatch --parsable -p "${PART:-l40s}" -J extrap_blrA_ext_s$s --time=02:00:00 slurm/extrap.sbatch \
        train_extrap $A --run_name blrA_s$s --seed $s --extend_steps 5000)
    J="$J:$j"
done
sbatch -p "${PART:-l40s}" -J extrap_blrA_gate2 --time=01:00:00 --dependency=afterok$J slurm/extrap.sbatch walker \
    --runs checkpoints/extrap/blrA_s0 checkpoints/extrap/blrA_s1 checkpoints/extrap/blrA_s2 \
    --eval_seed 23456 --out checkpoints/extrap/halt_diag_walker_gate2.json
python -m looped_lm.extrap.walker --out checkpoints/extrap/halt_diag_walker_gate2.json --report
```

### Result: the second attempt

All three extensions ran their 5,000 steps (the stage ends "extended"; last checks 0.993 / 0.997 /
0.995). The gate read `ckpt_latest` (steps 7,500 / 7,500 / 8,000) on split eval, seed 23456, which
the stage checks never read.

**The gate, as the rule produced it: holds, 3 of 3 runs pass.** The prediction (3 of 3) is met.

| run | lowest hop cell, first → second | lowest halting, first → second | the case, first → second |
|---|---|---|---|
| s0 | 0.993 → 0.996 | 0.978 (h4, success) → 0.987 (h4, success) | fail → pass |
| s1 | 0.993 → 0.998 | 0.984 (h2, success) → 0.996 (h4, success) | pass → pass |
| s2 | 0.993 → 0.997 | 0.982 (h3 and h4, success) → 0.993 (h2 and h4, success) | pass → pass |

Halting correct, query 0, success side / failure side, first → second:

| run | h = 1 | h = 2 | h = 3 | h = 4 |
|---|---|---|---|---|
| s0 | .998→.999 / .999→.998 | .989→.995 / .993→.996 | .986→.991 / .995→.996 | .978→.987 / .989→.994 |
| s1 | .994→1.000 / .998→1.000 | .984→.999 / .996→.999 | .992→.997 / .996→.997 | .987→.996 / .993→1.000 |
| s2 | .990→.999 / .999→1.000 | .993→.993 / .997→.998 | .982→.997 / .994→.999 | .982→.993 / .996→.998 |

- **Every halting entry rose or held but one,** s0 at h = 1 on the failure side, down 0.001 (.999 →
  .998). Every run's lowest hop cell rose, from 0.993 to 0.996–0.998.
- **The confirmation hops are 0.999–1.000,** so the fallback isn't needed; halting with ⊥ terminal
  by rule is the same.
- **The success side is still the weaker one:** 0.987–1.000 against 0.994–1.000 on the failure
  side, lowest in seed 0 (0.987 at h = 4). Path walks end in ⊥ in at most 0.6% of cases, on another
  node in at most 0.6% (both highest at s0, h = 4), and on a wrong target in at most 0.5% (s2, h = 2).
- **Stopping is on time:** the mean stop is h + 2, within 0.02, and 40 iterations give the same
  correct rates as 10.
- **All queries** (reported, not gated): lowest cell 0.997–0.999, success side 0.989–0.999.

**The comparison mixes two changes.** The attempts read different held-out sets: the first split
eval seed 12345 (half of it seen by the stage checks), the second seed 23456 (never read). So each
first → second change combines the 5,000 extra steps with the change of set. The gate itself is read
only on the new set.

**Then the walkers are frozen:** `blrA_s{0,1,2}`, `ckpt_latest`, play the frozen backbone in stages
B and C.

## Bounded latent reasoning, stage B: exclusion (test 1 holds on the third attempt, a binary decision: main 3 of 3; the first two, a node decision, 0 of 3)

Test 1 of `docs/Bounded_Latent_Reasoning_plan.md`, the reference copy for the setup, the scoring and
the criteria; here the runs. The three stage A walkers (`blrA_s{0,1,2}`, `ckpt_latest`, steps 7,500 /
7,500 / 8,000) stay frozen. After a walk from the proposed child c reaches the target or ⊥, a protected
outer state, revised by the walk's outcome, decides: keep c, or switch to x's other child c′.

### The setup (`exclusion.py`)

- **The sequence:** stage A's samples cut after query 0's "?" (497 slots with O: 160 edges, 8
  targets). The walk at the "?" is the walker's own (hard handoff, ⊥ included, 10 iterations); the
  outcome by rule: success, failure, unresolved.
- **The outer position O** (after the "?"): a trainable embedding (initialized as the "?" row) through
  the frozen prelude and core once, attending to everything before it at iteration 1; o is its core
  output.
- **The merge:** the record is the walk's readouts h_1 … h_stop plus a learned outcome entry; the
  feedback head (one attention, query from o and the outcome) gives f; o′ = o + g ⊙ W_f f, the gate
  g = σ(W_g [o; f] + b). The record is then discarded.
- **The decision, a pointer:** a query from o′, one attention over the 160 edges keyed by their source's
  and destination's embeddings; the decision is the destination with the most mass. The loss is the
  decision only (−log of the mass on the label's edges), with the labels from the observed outcome (c
  after success, c′ after failure; unresolved out of the loss).
- **After a switch,** "Q: x try c′ ?" is walked isolated from query 0 and O, with query 0's position
  ids: exactly a stage A query 0 asking c′.
- **The arms:** main (657,152 trainable parameters); outcome flag only (f = the outcome's embedding,
  394,752); the control without the protected state (the pointer's query from the walker's
  iteration-1 readout at the "?" and the outcome, 263,424).
- **Training:** a fixed 5,000 steps, no early stop; batch 128, AdamW at 1e-3, warm-up 200; checks every
  500 steps on split eval seed 12345 (1,000 per depth, logged only, with the pointer's mass on the
  edges leaving x on failures).
- **Scoring:** the final weights on split eval seed 34567 (2,000 per depth, h = 1 … 4), read by neither
  the checks nor stage A's gate: keeping (over observed successes), switching (over observed
  failures), the unresolved, end to end (the final answer the true target) against the rule pipeline
  (the same walks, keep on success, switch on failure), and the single walk from the right child.

### Criteria and predictions, set before results

- **Test 1 holds** if, in each of the 3 seeds, the main arm keeps and switches at ≥ 0.98 and its end to
  end is within 0.02 of the rule pipeline, and the flag arm is within 0.01 of main on each of keeping,
  switching and end to end. The control is reported against the same 0.01, not gated.
- **Readings at 5,000 steps** (set after a 1,000-step bench that kept on every success and switched
  on no failure; on failures the report gives the mass on x > c′, on x > c and elsewhere, and the
  decision's split over c, c′ and neither, at the end and at each check of main_s0):
  - switching ≥ 0.98: test 1 is scored as planned;
  - failures stay on c: the outcome isn't changing the decision; the flag arm against main locates where;
  - failures mostly "neither": o′ lacks x; the fallback is a second pointer hop (the edge ending at c
    gives its source, which then finds x's other edge). Not built.
- **Predictions:** main passes in 3 of 3; the flag arm within 0.01 of main; the control within 0.01 too.

### Commands (the first attempt)

```bash
# 0. bench (writes nothing): the step time, and the decision loss, keeping and switching on 64 per depth
#    of seed 12345 at step 0 and at the last step (is the decision learning?)
sbatch -p "${PART:-l40s}" -J extrap_blrB_bench --time=00:30:00 slurm/extrap.sbatch exclusion \
    --walker checkpoints/extrap/blrA_s0 --arm main --bench_steps 200
# 1. 3 arms x 3 seeds, seed s on walker s
for s in 0 1 2; do
    for arm in main flag control; do
        sbatch -p "${PART:-l40s}" -J extrap_blrB_${arm}_s$s --time=01:00:00 slurm/extrap.sbatch exclusion \
            --walker checkpoints/extrap/blrA_s$s --arm $arm --seed $s --run_name blrB_${arm}_s$s
    done
done
# 2. the report, from the fetched result.json files
python -m looped_lm.extrap.exclusion --report checkpoints/extrap/blrB_* --checks checkpoints/extrap/blrB_main_s0
```

### Result: the first attempt

**Benches (L40S):** 59–63 ms per step. At 200 steps (all warm-up) the pointer was still flat (decision
loss 5.07 → 4.71; ln 160 = 5.08). At 1,000 steps it kept on every success and switched on no failure
(loss 2.35).

**Test 1, as the rule produced it: doesn't hold.** The main arm passes in 0 of 3 seeds; the flag arm
is within 0.01 of main in 2 of 3. All 9 runs completed their 5,000 steps (about 6 minutes each), scored
on split eval seed 34567, 2,000 per depth.

| run | keeping | switching | failures: c / c′ / neither | failures, the pointer's mass: x > c′ / x > c / else | unresolved |
|---|---|---|---|---|---|
| main s0 | 0.999 | 0.000 | 0.000 / 0.000 / 1.000 | 0.008 / 0.008 / 0.984 | 19 |
| main s1 | 1.000 | 0.000 | 0.000 / 0.000 / 1.000 | 0.008 / 0.008 / 0.984 | 7 |
| main s2 | 0.999 | 0.000 | 0.000 / 0.000 / 1.000 | 0.008 / 0.009 / 0.983 | 3 |
| flag s0 | 0.957 | 0.000 | 0.000 / 0.000 / 1.000 | 0.008 / 0.009 / 0.983 | 19 |
| flag s1 | 1.000 | 0.000 | 0.000 / 0.000 / 1.000 | 0.008 / 0.010 / 0.982 | 7 |
| flag s2 | 1.000 | 0.000 | 0.000 / 0.000 / 1.000 | 0.008 / 0.009 / 0.983 | 3 |
| control s0 | 1.000 | 0.000 | 1.000 / 0.000 / 0.000 | 0.008 / 0.103 / 0.890 | 19 |
| control s1 | 1.000 | 0.000 | 1.000 / 0.000 / 0.000 | 0.007 / 0.098 / 0.894 | 7 |
| control s2 | 1.000 | 0.000 | 0.999 / 0.000 / 0.001 | 0.007 / 0.112 / 0.881 | 3 |

- **The main and flag arms:** the outcome reaches the decision, but only as on or off. After a success
  the pointer finds c (keeping 0.999–1.000; flag s0 0.957); after a failure it goes flat, 0.008 on each
  of x's two edges against 1/160 = 0.006 for an even pointer, and the decision falls on ⊥ (the
  destination of the most edges): "neither" in every failure.
- **main s0's checks:** the failure breakdown is the same at every check from step 500 to 5,000 (0.008
  / 0.008 / 0.984, all "neither"): nothing on failures was learned after the first 500 steps.
- **The control:** its query holds the outcome directly, yet it keeps on failures too (c in
  99.9–100%), with 0.10–0.11 of the mass on x > c.
- **By the reading set before results:** failures mostly "neither", so **o′ lacks x**; the fallback is
  a second pointer hop.
- **End to end, rescored.** The runs' first scoring compared each final answer with the proposed walk's
  own terminal, ⊥ on the failure side, instead of the graph's target (the rule pipeline came out about
  0.50, the control's end to end 0.995 though it never switches). The fix follows the path child's
  chain to its target (`follow`), and the 9 runs were rescored from their final weights (`--rescore`):

  | seed | end to end: main / flag / control | rule pipeline | single walk |
  |---|---|---|---|
  | 0 | 0.502 / 0.481 / 0.503 | 0.992 | 0.994 |
  | 1 | 0.506 / 0.506 / 0.506 | 0.998 | 0.998 |
  | 2 | 0.505 / 0.506 / 0.506 | 0.997 | 0.998 |

  End to end is about the success share (keeping right, every failure wrong), 0.49 below the rule
  pipeline. The rescore reproduced keeping, switching and the masses exactly, but for flag s0's
  keeping (0.957 → 0.958, a sample or two). The verdict is unchanged: test 1 doesn't hold, main 0 of 3;
  the flag arm within 0.01 in 2 of 3 (s0's keeping), the control in 3 of 3.

### Second attempt: two pointer hops

The fallback set before results, as a readout option (`--pointer_hops 2`) for all three arms:
- **Hop 1:** a query from o′ (the control: its own query input) over the edges, reading the attended
  edges' source embeddings. Intended: the edge ending at c, so it reads x.
- **Hop 2:** a query from [o′; hop 1's output] over the edges, as the first attempt's pointer; the
  decision is hop 2's.
- **Trainable parameters:** main 919,808, flag 657,408, control 591,872.
- **Unchanged:** the walkers, the data, the fixed 5,000 steps, the checks, the criteria. **Scored on a
  fresh seed:** split eval seed 45678 (2,000 per depth), not 34567.
- **Reported in addition,** on successes and failures separately: hop 1's mass on the edge ending at
  c; hop 2's on x > c′, x > c and everything else.
- **Predictions, set before results:** the main and flag arms pass test 1 (keeping and switching ≥ 0.98
  per seed, end to end within 0.02 of the rule pipeline); the control is reported.

```bash
# 1. the rescore of the first attempt (end to end against the true target; result.json rewritten, the
#    earlier one kept as result_scoring1.json)
sbatch -p "${PART:-l40s}" -J extrap_blrB_rescore --time=01:00:00 slurm/extrap.sbatch exclusion \
    --rescore checkpoints/extrap/blrB_{main,flag,control}_s{0,1,2}
# 2. the second attempt: 3 arms x 3 seeds, two pointer hops, scored on seed 45678
for s in 0 1 2; do
    for arm in main flag control; do
        sbatch -p "${PART:-l40s}" -J extrap_blrB2_${arm}_s$s --time=01:00:00 slurm/extrap.sbatch exclusion \
            --walker checkpoints/extrap/blrA_s$s --arm $arm --seed $s --run_name blrB2_${arm}_s$s \
            --pointer_hops 2 --score_seed 45678
    done
done
# 3. the reports
python -m looped_lm.extrap.exclusion --report checkpoints/extrap/blrB_*
python -m looped_lm.extrap.exclusion --report checkpoints/extrap/blrB2_* --checks checkpoints/extrap/blrB2_main_s0
```

### Result: the second attempt

**Test 1, as the rule produced it: doesn't hold.** The main arm passes in 0 of 3 seeds; the flag arm is
within 0.01 of main in 2 of 3 (s0's keeping). The prediction (main and flag pass) isn't met. All 9 runs
completed their 5,000 steps, scored on split eval seed 45678, 2,000 per depth.

| run | keeping | switching | end to end / rule | failures: c / c′ / neither |
|---|---|---|---|---|
| main s0 / s1 / s2 | 0.999 / 1.000 / 0.999 | 0.001 / 0.000 / 0.000 | 0.493–0.496 / 0.990–0.998 | 0.000 / ≤ 0.001 / 0.999 |
| flag s0 / s1 / s2 | 0.946 / 1.000 / 0.999 | 0.002 / 0.000 / 0.000 | 0.467–0.496 / 0.990–0.998 | ≤ 0.004 / ≤ 0.002 / 0.995–0.999 |
| control s0 / s1 / s2 | 1.000 / 1.000 / 0.999 | 0.000 / 0.001 / 0.001 | 0.493–0.497 / 0.990–0.998 | 0.56–0.69 / ≤ 0.001 / 0.305–0.440 |

The two hops, pooled per run:

| arm | hop 1: mass on the edge ending at c (successes, failures) | hop 2, successes: x > c′ / x > c / else | hop 2, failures: x > c′ / x > c / else |
|---|---|---|---|
| main | 0.003–0.006, 0.000 | 0.000 / 0.996–1.000 / ≤ 0.004 | 0.009 / 0.008–0.009 / 0.983 |
| flag | 0.000–0.002, 0.000 | ≤ 0.001 / 0.896–0.999 / ≤ 0.103 | 0.009 / 0.009–0.010 / 0.982 |
| control | 0.005, 0.004–0.006 | ≤ 0.001 / 0.939–0.960 / 0.039–0.060 | 0.008 / 0.033–0.036 / 0.956–0.959 |

- **Hop 1 never finds the edge ending at c:** its mass there is 0.000–0.006 on either side, no more than
  an even spread over the 160 edges (0.006). So hop 2 never receives x.
- **Hop 2 behaves as the first attempt's single pointer:** c after success, flat after failure (0.009
  on x > c′). main s0's checks don't move from step 500 to 5,000 (failures all "neither").
- **The control** now splits its failures between c (0.56–0.69) and "neither", where the first attempt
  kept c almost always. **Flag s0** is low on keeping again (0.946; 0.958 in the first attempt).
- **End to end** is about the success share, 0.49, against the rule pipeline's 0.990–0.998.
- **A guess, untested:** hop 1 has no target of its own; its only gradient comes through hop 2's query.
  On successes hop 2 reaches c without it, and on failures hop 2 is flat, so that gradient may be too
  weak to teach hop 1 anything. Where hop 1's attention goes isn't logged, only that it isn't on c's
  edge.
- **And a reading:** on failures the decision acts as if c were drowned out of o′ (hop 2's mass on
  x > c is flat), so hop 1, which queries o′, had no c to look up when it was needed.

### Third attempt: the binary decision

Stage B's decision made binary, which is exactly the plumbing question test 1 asks. A node output also
needs x's other child, a graph lookup unrelated to the claim, and both attempts failed on it.
- **The decision:** a 2-way readout from norm(o′) (the control: from its own query input), keep or
  switch, cross-entropy on the observed outcome's labels (`--decision binary`). After a switch the
  harness appends "Q: x try c′ ?" with x's other child, as before.
- **Trainable parameters:** main 461,058, flag 198,658, control 2,306 (the outcome embeddings and the
  readout).
- **Unchanged:** the three arms, the walkers, the fixed 5,000 steps, the checks, the criteria and the
  scoring rules. **Scored on a fresh seed:** split eval seed 56789. The report adds the mean
  probability of switching after success and after failure; the pointer's masses no longer apply.
- **Prediction, set before results:** all three arms pass test 1.

```bash
for s in 0 1 2; do
    for arm in main flag control; do
        sbatch -p "${PART:-l40s}" -J extrap_blrB3_${arm}_s$s --time=01:00:00 slurm/extrap.sbatch exclusion \
            --walker checkpoints/extrap/blrA_s$s --arm $arm --seed $s --run_name blrB3_${arm}_s$s \
            --decision binary --score_seed 56789
    done
done
python -m looped_lm.extrap.exclusion --report checkpoints/extrap/blrB3_* --checks checkpoints/extrap/blrB3_main_s0
```

### Result: the third attempt

**Test 1, as the rule produced it: holds.** The main arm passes in 3 of 3 seeds and the flag arm is
within 0.01 of main in 3 of 3, as predicted; the control is within 0.01 too (reported). All 9 runs
completed their 5,000 steps (on H100 PCIe nodes, about 5 minutes each), scored on split eval seed
56789, 2,000 per depth.

| seed | keeping (every arm) | switching (every arm) | end to end: main / flag / control | rule | single walk |
|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 0.993 / 0.992 / 0.992 | 0.992 | 0.993 |
| 1 | 1.000 | 1.000 | 0.998 / 0.998 / 0.998 | 0.998 | 0.998 |
| 2 | 1.000 | 1.000 | 0.997 / 0.997 / 0.997 | 0.997 | 0.997 |

- **Every arm decides by the outcome:** the mean probability of switching is 0.000 after success and
  1.000 after failure; on failures the decision is c′ in 1.000 ("neither" 0.000).
- **Learned at once:** main_s0's checks are at c′ 1.000 on failures from the first check (step 500)
  to step 5,000.
- **End to end matches the rule pipeline** within 0.001: the decision reproduces the rule on every
  labelled sample.
- **The unresolved samples** (15 for seed 0, 1 each for seeds 1 and 2) are outside the criteria: main
  switches on them, the flag and control arms keep, in every seed. End to end counts them, hence main
  s0's 0.001 above the other two.
- **What it shows:** the control passing doesn't separate it from main: its query contains u(outcome),
  so a binary decision reads the outcome straight from its input (2,306 parameters). Main is the
  informative arm: its outcome reaches o′ through the record, the feedback head and the gated update,
  and drives the decision; that is test 1's plumbing claim. The record includes an explicit outcome
  entry, so this doesn't show whether the walk's states h_k carry the outcome on their own.

## Bounded latent reasoning, stage C: retention (test 2 holds: C1 and C2, main 3 of 3 each; uniform pooling holds too)

Test 2 of `docs/Bounded_Latent_Reasoning_plan.md` (the reference copy: the graph, the pieces, the
scoring and the criteria). The frozen stage A walkers walk into a dead end that names nothing; a key
attached to one step of that walk must survive the merge into o′ and pick which of a locked fork's
four exits to take.

- **The graph** (`retention_data.py`): stage A's prompt layout (160 edges, 8 listed targets, the `?`
  at slot 494). x > b1 > … > b_w > ⊥ (the dead end the query names, w uniform over 1–4) and x > a1;
  a1 > e1 … e4, each reaching its own listed target in d hops (d uniform over 1–4, the same for all
  four). Four distractor components of stage A's shape, padding, the filler, `⊥ > ⊥`.
- **The key:** the marked edge b_j > b_{j+1}, j uniform over 1 … w (the ⊥ edge included). Only if the
  walk crosses it (within its walk), the key is added to that step's record entry: the correct exit's
  embedding (C1) or one of four trainable symbols K1–K4 (C2). The key comes from its own random
  stream, so the prompt and the walk are the same for every key.
- **The decision:** a 4-way choice among the exits, supplied by the harness: o′ scored against the
  exits' embeddings (C1) or against the mapping entries' key symbols (C2, the mapping uniform over all
  24 permutations, revealed after the merge). With this readout C1 and C2 differ only in the key's
  form, and C2 shows the key is kept, not that it is used for a purpose revealed later. Chance 0.25.
  Then walk 2, `Q: a1 try e ?` from the chosen exit, scored.
- **Arms:** main (the feedback head and the gated update, as stage B's main); the oracle (the correct
  key placed directly in o′; threshold ≥ 0.98); uniform pooling only for a variant whose main arm
  passes. The outcome-flag and final-node arms are at chance by construction (the key enters only the
  record's copy of one step), so a unit test replaces them: with the keyed entry masked, o′ and the
  decision are the same for every key.
- **Trainable parameters:** main C1 591,616, C2 592,640; oracle C1 131,328, C2 132,352; pooling C1
  395,008, C2 396,032.
- **Training and scoring:** a fixed 10,000 steps (batch 128, AdamW, lr 1e-3, warm-up 200), the loss on
  the visited samples; checks every 500 steps on split eval seed 12345, logged only; the final weights
  scored on split eval seed 78901, 2,000 per w: the visit rate, the conditional accuracy (over the
  visited samples: the criterion), the overall accuracy, end to end and its ceiling, per w, per (w, j)
  and per the distance from the keyed entry to the stop.
- **Criteria, set before results:** a variant's main arm passes with conditional accuracy ≥ 0.90; test
  2 holds for the variant in ≥ 2 of 3 seeds. The oracle ≥ 0.98, or that variant's failure says nothing
  about retention.
- **The precondition, first** (no training): each frozen walker on stage C graphs (w = d = h, split
  eval seed 67890, 2,000 graphs per h): walk 1 into the dead end, and walk 2 from each of the four
  exits, `Q: a1 try e ?` from a parent with four children, which stage A never showed; stage A's gate
  (every hop cell and halting on each side ≥ 0.98, each h). If it fails, stop and report.
- **Predictions, set before results:** the precondition holds for all 3 walkers; both oracles ≥ 0.98;
  C2 main passes; C1 main is uncertain (the exit embedding is mixed into a step that also holds the
  walker's node), reported per w and j either way.

```bash
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrCpre_s$s --time=00:30:00 slurm/extrap.sbatch retention \
        --precondition --walker checkpoints/extrap/blrA_s$s --run_name blrCpre_s$s
done
python -m looped_lm.extrap.retention --report checkpoints/extrap/blrCpre_*
```

Only if the precondition holds:

```bash
for s in 0 1 2; do
    for v in c1 c2; do
        for arm in main oracle; do
            sbatch -p "${PART:-l40s}" -J extrap_blrC_${v}_${arm}_s$s --time=01:00:00 slurm/extrap.sbatch retention \
                --variant $v --arm $arm --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrC_${v}_${arm}_s$s
        done
    done
done
python -m looped_lm.extrap.retention --report checkpoints/extrap/blrC_* --checks checkpoints/extrap/blrC_c1_main_s0 checkpoints/extrap/blrC_c2_main_s0
```

### Result: the precondition

**The precondition, as the rule produced it: holds, 3 of 3 walkers,** as predicted. Split eval seed
67890, 2,000 graphs per h (w = d = h); walk 2 from each of the four exits (8,000 walks per h) and walk
1 into the dead end (2,000), to stage A's gate (every hop cell, teacher-forced, and halting on each side
≥ 0.98, at each h). All three jobs ran on the A100 node, about a minute each.

| walker | lowest hop cell | lowest halting: walk 2 / walk 1 | case |
|---|---|---|---|
| blrA_s0 (step 7,500) | 0.996 | 0.989 (h = 4) / 0.996 | pass |
| blrA_s1 (step 7,500) | 0.999 | 0.997 / 0.999 | pass |
| blrA_s2 (step 8,000) | 0.998 | 0.995 / 0.997 | pass |

- The four-child fork, never seen in stage A, costs the walkers nothing measurable: every hop of
  walk 2 is ≥ 0.996. Walk 2's halting is at or a little below walk 1's at every depth, lowest for s0
  at h = 4.

### Result: C1 and C2

**Test 2, as the rule produced it: holds for C1 and for C2.** The main arm passes in 3 of 3 seeds for
each variant and both oracles in 3 of 3; all four predictions are met (C1 main, marked uncertain,
passes). All 12 runs completed their 10,000 steps (about 10–15 minutes each, on A100 and L40S nodes),
scored on split eval seed 78901, 2,000 per w.

| run | visit rate | conditional (≥ 0.90) | overall | end to end / ceiling |
|---|---|---|---|---|
| C1 main s0 / s1 / s2 | 0.996 / 0.998 / 0.998 | 0.999 / 0.998 / 0.998 | 0.996 / 0.997 / 0.997 | 0.989 / 0.995 / 0.993; 0.994 / 0.998 / 0.996 |
| C2 main s0 / s1 / s2 | 0.996 / 0.998 / 0.998 | 1.000 / 1.000 / 1.000 | 0.997 / 0.998 / 0.998 | 0.990 / 0.997 / 0.994; 0.994 / 0.998 / 0.996 |
| C1 oracle s0 / s1 / s2 | – | 1.000 | 1.000 | equal to the ceiling |
| C2 oracle s0 / s1 / s2 | – | 1.000 | 1.000 | equal to the ceiling |

- **No dependence on where the key was:** C2 is 1.000 in every (w, j) cell and at every distance from
  the keyed step to the stop; C1's few errors (lowest cell 0.995) are scattered, with no trend in w, j
  or distance. The cost expected in C1, the exit embedding mixed into a step that also holds the
  walker's node, is almost nothing.
- **Learned quickly:** C2 main_s0's checks are at 1.000 from the first (step 500); C1 main_s0's start
  at 0.988 and stay ≥ 0.997 from step 3,000.
- **The unvisited samples** (18–34 per run, the walk missing the marked edge, so no key in the record)
  score 0.11–0.32, about chance on so few: overall sits slightly below conditional, and without the
  key no run does better than chance. End to end trails its ceiling by at most 0.005, from those
  samples and C1's few errors.
- **C2 main_s0's check loss jumps** from 0.009 to 0.200 at step 6,000 and decays to 0.082 by step
  10,000, while its conditional accuracy stays 1.000. That loss is averaged over all samples, unvisited
  included. **A guess:** the model became confident, and arbitrary, on the few key-less samples. It is
  consistent with the pooling runs, which log the split: there, the same kind of jump comes entirely
  from the unvisited samples (below). Not tested on main_s0 itself: its checks didn't log the split,
  its weights aren't local, and it isn't rerun.
- **Caveats, on what this shows:**
  - the key is injected into the record's copy of one step: the walker never carries it;
  - only one step carries a key, so selecting which observation matters isn't tested;
  - the harness matches the key against the candidates: C1 and C2 differ only in the key's form, and C2
    shows that the key survives the merge into o′, not that the model uses it for a purpose revealed
    later (that needs the two-layer readout).

### Uniform pooling

For each variant whose main arm passed, so both: the feedback head replaced by W_v of the mean of the
record's normed entries (C1 395,008 trainable parameters, C2 396,032), everything else as the main runs
(a fixed 10,000 steps, the same seeds, scored on seed 78901, criterion conditional accuracy ≥ 0.90 in
≥ 2 of 3 seeds). The checks and the score now also log the loss split by visited and unvisited
samples.
- **Prediction, set before results:** pooling passes for both variants, since only one step carries a
  key.

```bash
for s in 0 1 2; do
    for v in c1 c2; do
        sbatch -p "${PART:-l40s}" -J extrap_blrC_${v}_pooling_s$s --time=01:00:00 slurm/extrap.sbatch retention \
            --variant $v --arm pooling --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrC_${v}_pooling_s$s
    done
done
python -m looped_lm.extrap.retention --report checkpoints/extrap/blrC_* --checks checkpoints/extrap/blrC_c1_pooling_s0 checkpoints/extrap/blrC_c2_pooling_s0
```

### Result: uniform pooling

**Uniform pooling, as the rule produced it: holds for C1 and for C2,** 3 of 3 seeds each, as
predicted. All 6 runs completed their 10,000 steps (about 12–15 minutes each, five on an L40S node, one
on the A100 node), scored on split eval seed 78901, 2,000 per w. The losses are means per sample, in
nats, at the score.

| run | conditional (≥ 0.90) | overall | end to end / ceiling | loss, visited | loss, unvisited (n) |
|---|---|---|---|---|---|
| C1 pooling s0 / s1 / s2 | 0.995 / 0.996 / 0.995 | 0.992 / 0.994 / 0.994 | 0.986 / 0.992 / 0.990; 0.994 / 0.998 / 0.996 | 0.014 / 0.014 / 0.016 | 4.05 (34) / 7.07 (18) / 4.26 (19) |
| C2 pooling s0 / s1 / s2 | 1.000 / 1.000 / 1.000 | 0.997 / 0.998 / 0.998 | 0.990 / 0.997 / 0.994; 0.994 / 0.998 / 0.996 | 0.000 / 0.000 / 0.000 | 9.66 (34) / 21.76 (18) / 31.31 (19) |

C1's conditional accuracy by w, pooling against main (s0 / s1 / s2):

| w | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| pooling | 1.000 / 1.000 / 1.000 | 0.999 / 0.998 / 0.999 | 0.994 / 0.996 / 0.993 | 0.987 / 0.988 / 0.989 |
| main | 1.000 / 0.999 / 0.999 | 1.000 / 0.999 / 0.997 | 0.999 / 0.998 / 0.998 | 0.998 / 0.997 / 0.999 |

- **With one keyed step, carrying the key doesn't need selection.** C2 pooling equals main: 1.000 in
  every (w, j) cell and at every distance to the stop. C1 pooling dilutes slightly with w, from 1.000
  at w = 1 to 0.987–0.989 at w = 4, where main stays at 0.997–0.999: the key's share of a uniform
  mean falls as the record grows, and C1's key is an ordinary node embedding among the walker's
  nodes. C1 pooling also starts slower (0.80–0.88 at step 500, against main_s0's 0.988).
- **The split losses:** on the visited samples C2's loss is 0.000 and C1's 0.014–0.016; on the
  unvisited ones (no key in the record) both are confident and arbitrary, C2 more so (9.7–31.3 nats a
  sample, against C1's 4.1–7.1). The total loss is dominated by those few samples.
- **C2 pooling s0's check loss moves the way C2 main_s0's did:** it reaches 0.272 at step 5,000, then
  falls to 0.045 at step 10,000, while its conditional accuracy stays 1.000; the visited loss is
  at most 0.002 at every check from step 1,000 (0.000 at step 5,000), and the 15 unvisited samples average 72.6 nats at step 5,000.
- **What this leaves untested:** which of several observations matters. Stage C's single keyed step
  can be carried by any summary of the record, so the feedback head's attention isn't shown to select.

## Bounded latent reasoning, stage D: selection (test 3 holds: main 3 of 3; uniform pooling at chance)

Test 3 of `docs/Bounded_Latent_Reasoning_plan.md` (the reference copy: the graph, the pieces, the
scoring, the criteria and the reading rule). Stage C's single keyed step was carried as well by uniform
pooling; here every step of the dead end carries a key, and which step matters is revealed only at the
end: can the feedback head select it?

- **The graph** (`retention_data.py`, `select=True`): stage C's lock with w uniform over 2–4.
- **The keys:** every dead-end step carries one of C2's four trainable symbols, distinct within the
  sample (the first w of a random permutation). Step b_i is the iteration that decodes b_i; its record
  entry gets h_i + rms(h_i)·unit(K), only if the walk reached it. No key on the ⊥ step.
- **The cue:** m uniform over 1 … w; E(b_m), the walker's frozen embedding of that step's node, added
  RMS-matched to the outcome entry: u′ = u(outcome) + rms(u)·unit(E(b_m)). u′ is the record's outcome
  entry and the outcome part of the feedback head's query, which is otherwise unchanged. The label is
  the exit the mapping pairs with the key at step m. The keys, the cue and the mapping come from the key
  stream, so the prompt and the walk are the same whatever they are.
- **Visited:** the walk reached every keyed step; the loss is on the visited samples.
- **Arms:** main and uniform pooling, 3 seeds each. No-cue is capped at 1/w by construction (the label
  is then uniform over the w keys present), so a unit test replaces the run. Pooling keeps which keys are
  present but nearly forgets which step held which; run as the contrast. No oracle: the decision is
  stage C's C2 decision exactly (its oracle 1.000 in 3 of 3).
- **Trainable parameters:** C2's: main 592,640, pooling 396,032.
- **Training and scoring:** a fixed 10,000 steps (batch 128, AdamW, lr 1e-3, warm-up 200); checks every
  500 steps on split eval seed 12345, logged only; the final weights scored on a fresh split eval seed,
  89012, 2,000 per w = 2, 3, 4: the visit rate, the conditional accuracy (the criterion), the overall
  accuracy, 1/w, end to end and its ceiling, per w and per (w, m); the loss split by visited and
  unvisited samples; the feedback head's mass on the cued entry and how often it is the argmax, per w
  and m (with the mass on the other keyed entries, the unkeyed hop entries and the outcome entry); the
  errors by the chosen key's step; **the walker's own match in every report:** how often the entry with
  the highest E(b_m)·h_i (the walker's own logit for b_m, the head being tied) is entry m, and how often
  m + 1.
- **Criteria, set before results:** a main run passes with conditional accuracy ≥ 0.90; test 3 holds if
  main passes in ≥ 2 of 3 seeds. **The reading rule:** main's pass counts as evidence that the head
  selects only if every pooling seed stays below 0.90; if pooling reaches 0.90, main's pass is reported
  as not showing selection.
- **Predictions, set before results:** main passes; pooling within 0.05 of 1/w at each w (0.50, 0.33,
  0.25), failing the 0.90 line.
- **If main fails,** in order: the walker's own match; attention near uniform with accuracy near 1/w;
  the argmax on entry m + 1 (the step's input node matched, not the decoded one); the argmax right but
  the answer wrong (the value path); accuracy falling with w.

```bash
for s in 0 1 2; do
    for arm in main pooling; do
        sbatch -p "${PART:-l40s}" -J extrap_blrD_${arm}_s$s --time=01:00:00 slurm/extrap.sbatch selection \
            --arm $arm --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrD_${arm}_s$s
    done
done
python -m looped_lm.extrap.selection --report checkpoints/extrap/blrD_* --checks checkpoints/extrap/blrD_main_s0 checkpoints/extrap/blrD_pooling_s0
```

### Result: selection

**Test 3, as the rule produced it: holds,** main 3 of 3 seeds; uniform pooling below 0.90 in 3 of 3,
so by the reading rule main's pass counts as evidence that the head selects. Both predictions are met:
main passes, and pooling is within 0.05 of 1/w at every w in 3 of 3 seeds. All 6 runs completed their
10,000 steps (13–15 minutes each, four on the A100 node, two on an L40S node), scored on split eval
seed 89012, 2,000 per w.

| run, s0 / s1 / s2 | conditional (≥ 0.90) | w = 2 | w = 3 | w = 4 | mass on the cued entry | the cued entry the argmax | end to end / ceiling |
|---|---|---|---|---|---|---|---|
| main | 0.997 / 0.999 / 0.999 | 0.999 / 0.998 / 0.998 | 0.996 / 0.999 / 0.999 | 0.996 / 0.999 / 0.998 | 0.996 / 0.999 / 0.999 | 0.997 / 0.999 / 0.999 | 0.988 / 0.996 / 0.993; 0.992 / 0.997 / 0.996 |
| pooling | 0.354 / 0.360 / 0.355 | 0.487 / 0.503 / 0.487 | 0.324 / 0.326 / 0.333 | 0.252 / 0.252 / 0.244 | – | – | 0.353 / 0.359 / 0.353; 0.992 / 0.997 / 0.996 |

1/w: 0.500 / 0.333 / 0.250, pooled over w = 2–4 0.361. Visit rate 0.996–0.998 per run.

- **The walker's own match: 1.000 in every (w, m) cell, for every walker; entry m + 1 never.** On
  every visited sample, the entry with the highest E(b_m)·h_i is the step that decoded b_m, never the
  step whose input was b_m.
- **Main selects, and learns it fast:** at main_s0's first check (step 500) the cued entry is the
  argmax 0.996 of the time (mass 0.884). At the score the other keyed entries get 0.001 of the mass
  and the outcome entry 0.000–0.003. No trend in w or m (the lowest cell 0.994: s0, w = 3, m = 3).
- **Main's few errors show no off-by-one:** 16 / 6 / 8 (s0 / s1 / s2), spread over offsets −3 … +3, and 2 keys
  absent from the walk (s0).
- **Pooling is exactly the no-cue optimum:** its loss on the visited samples is ln w (0.70 / 1.10 /
  1.39, against 0.693 / 1.099 / 1.386), a uniform guess among the keys present; nothing tied a key to
  its step. Its errors spread over the other keyed steps as uniform guessing predicts.
- **Caveat, on what this shows:** the cue is in the walker's own output code (the head is tied to the
  embedding), so E(b_m)·h_i picks the step before any training, as the own match shows. The head used
  that working address to pick one entry among several keyed ones; it didn't have to find one. A head
  that has to find the cue in the record itself stays a "Later" item.
- **A display flaw, fixed after the runs:** `--checks` printed a mass on the cued entry (0.170) and
  its argmax (0.362) for pooling. Pooling's weights are uniform by definition, so these meant nothing
  (the "argmax" is the first entry, and 0.362 is the share of m = 1). The per-run report already hid
  them; `--checks` now prints "–" in both columns for pooling. Only the display changed, and the
  metrics files are as produced.

## Bounded latent reasoning, stage E: using the fact (test 4 holds on the fourth attempt, capped attention: main 2 of 3; the first three, 0 of 3)

Test 4 of `docs/Bounded_Latent_Reasoning_plan.md` (the reference copy: the lock, the block, the
scoring, the criteria and the reading rule). In C2 the harness scored o′ against the mapping entries'
key symbols and turned the matched key into its exit. Here the mapping comes as tokens after the merge,
and the model outputs the exit: can it use the retained key for a purpose revealed only then?

- **Reused from C2, unchanged:** the frozen walkers, the graph (w uniform over 1–4, one keyed step at the
  marked hop j), K1–K4, O, the record, the feedback head, the gated update, visited (the marked edge
  crossed), walk 2; σ uniform over all 24 in training and evaluation.
- **The lock as tokens, after O:** `lock:` and four entries `K_σ(e) > e` in the edge format, listed in a
  random order per sample (`retention_data.py`, `listing=True`: from the key stream after σ, so the
  prompt and the walk are unchanged). Edge isolation: each entry sees BOS and its own earlier tokens,
  `lock:` BOS and itself; nothing before the lock sees it, and it sees nothing of the prompt or O.
  Every entry takes the position ids of the edge list's last edge (478–480), `lock:` the `T:` slot's
  (481): edges were trained only at slots 1–480, and shared ids make an entry's states independent of
  its place in the listing. The frozen prelude and core run once over the lock; the K tokens use the
  trainable K1–K4 rows (the record's keys), `lock:` a trainable embedding.
- **The block at D** (scaffolding; attending over the full context is a later variant): e_D, two layers
  of one-head attention (pre-norm, no MLP, no positions) over [o′; the 13 lock positions]. The decision
  scores the four exits in the candidate order (independent of the listing): logit_i = (W_o
  norm(x₂))·E(e_i)/√W, E the walker's frozen embeddings; chance 0.25. No key/value split and no grouping
  of positions into entries from the harness.
- **Arms,** 3 seeds each: main; the oracle (o′ = o + rms(o)·unit(K_{k*}), no record), which tests whether
  the block can read the lock from tokens.
- **Trainable parameters:** main 921,856 (C2's pieces without its readout, plus e_D, `lock:`, the block
  and W_o), the oracle 461,568. K1–K4 start at the walker's embedding RMS.
- **Training and scoring:** a fixed 10,000 steps (batch 128, AdamW, lr 1e-3, warm-up 200); checks every
  500 steps on split eval seed 12345 (the drawn mapping), logged only; the final weights scored on a
  fresh split eval seed, 90123, 2,000 per w = 1 … 4, with **the 24-mapping sweep:** o′ saved once per
  sample (exact: nothing before the lock sees it), the lock rebuilt under each mapping with the sample's
  own listing order, each choice inverted to the key it implies. Reported: the accuracy over the sweep
  (the criterion) and on the drawn mapping; consistency per state (the share of the 24 implying the
  modal key: its distribution, median, and how often the modal key is k*); layer 1's mass on O; layer
  2's mass on the correct entry by token (K, `>`, e), on the other entries, on O and on `lock:`; the
  visit rate, the loss split, end to end and its ceiling; per w and per (w, j).
- **Criteria, set before results:** the oracle ≥ 0.98 over the sweep in 3 of 3 seeds, a precondition
  for reading main. A main run passes with accuracy over the sweep ≥ 0.90 (visited samples); test 4
  holds if main passes in ≥ 2 of 3 seeds.
- **The reading rule, set before results:** layer 2's mass on the correct entry by token type. On the
  correct e token: it read the binding. On the correct K token with accuracy near chance: it found the
  key but couldn't read the exit.
- **Predictions, set before results:** both arms pass; main's consistency near 1 (median 24/24, ≥ 0.95
  of visited states at 24/24; reported, not gated). Less certain than earlier stages: the composition,
  and the frozen network binding symbols it has never seen.
- **If they fail,** in order: the oracle fails: a one-layer block with its query from o′, then the lock
  as vectors E(K)+E(e); the oracle passes and main fails: a linear probe for K on main's o′ against the
  oracle's, and layer 1's mass on O.

```bash
for s in 0 1 2; do
    for arm in main oracle; do
        sbatch -p "${PART:-l40s}" -J extrap_blrE_${arm}_s$s --time=01:00:00 slurm/extrap.sbatch lock_use \
            --arm $arm --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrE_${arm}_s$s
    done
done
python -m looped_lm.extrap.lock_use --report checkpoints/extrap/blrE_* --checks checkpoints/extrap/blrE_main_s0 checkpoints/extrap/blrE_oracle_s0
```

### Result: the first attempt (the oracle 1 of 3; test 4 not read)

As produced (`--report`, split eval seed 90123, 2,000 per w; accuracies over the visited samples, the
oracle's over all):

| run | over the sweep | drawn mapping | consistency, median | at 24/24 | layer 1 on O | layer 2 on the correct entry (K / > / e) | other entries / O / `lock:` |
|---|---|---|---|---|---|---|---|
| oracle s0 | 0.250 | 0.250 | 6 | 0.000 | 0.000 | 0.251 / 0 / 0 | 0.749 / 0 / 0 |
| **oracle s1** | **0.995** | 0.995 | 24 | 0.953 | 0.750 | 0.055 / 0.044 / 0.007 | 0.805 / 0.024 / 0.066 |
| oracle s2 | 0.436 | 0.442 | 6 | 0.249 | 0.000 | 0 / 0 / 0.249 | 0 / 0.751 / 0 |
| main s0 | 0.250 | 0.249 | 6 | 0.000 | 0.000 | 0.086 / 0.078 / 0.052 | 0.649 / 0.037 / 0.098 |
| main s1 | 0.250 | 0.249 | 6 | 0.000 | 0.000 | 0 / 0 / 0 | 0 / 1.000 / 0 |
| main s2 | 0.250 | 0.259 | 6 | 0.000 | 0.000 | 0.251 / 0 / 0 | 0.749 / 0 / 0 |

- **By the rule:** the oracle fails its precondition (1 of 3), so **test 4 isn't read**. Main passes in
  0 of 3, at chance; its consistency prediction is met in 0 of 3.
- **The walks were fine:** visit rate 0.996–0.998, end to end within 0.006 of its ceiling
  (0.990–0.999). No run shows a trend with w or j. About 14 minutes a run.
- **Over training:**
  - oracle s1: 0.51 at steps 500–1,000, 0.67 at 1,500, 0.978 at 2,000, 0.987–0.996 from step 2,500
    on; layer 1's mass on O 0.75 from step 500;
  - oracle s2: at chance until step 8,500, then 0.44 from step 9,000 to the end (training loss 1.07 at
    the end);
  - oracle s0 and every main run: training loss ln 4 = 1.386 throughout; in the main runs, layer 1's
    mass on O is 0.000 at every check.
- **s1's reading fits neither reading set before results.** It is correct 0.995 of the time with only
  0.007 of layer 2's mass on the correct e and 0.055 on the correct K; 0.805 sits on the other three
  entries. One possible mechanism, untested: reading the other entries' exits and choosing the
  remaining one (which still reads the binding).
- **s2's split:** 0.249 of its states are at 24/24 with the correct modal key, the rest at 6/24, as a
  fixed exit would be: 0.249 × 1 + 0.751 × 0.25 = 0.437, against the measured 0.436. Layer 2's mass
  splits the same way (0.249 on the correct e, 0.751 on O). A guess, untested: one of the four keys
  solved (no breakdown by key was logged, and the checkpoints aren't fetched).
- **The plateau guess, untested:** in the failed runs the attention is close to one-hot on a single
  token type, and the type changes between checks (oracle s0 moves among K, `>` and e). This looks
  like saturated attention on a plateau that only some seeds leave (s1 at about step 1,500, s2 at about
  8,500, s0 never), rather than something the block can't do: s1 shows that the two-layer block can
  read the lock from tokens.

### Fallback (i): a one-layer block with its query from o′

Removes the composition, and nothing else (the plan's stage E section has the details).

- **The block:** one layer, its query W_q norm(o′), over the 13 lock positions only (not O);
  x₁ = e_D + Σ_j a_j W_v norm(s_j); the decision as before. The decision sees the lock only through the
  attention, and o′ only through the query.
- **Unchanged:** the lock, the arms, the initialization scheme, the seeds, 10,000 steps, the criteria
  and the scoring. Main 724,736 parameters, the oracle 264,448.
- **Added logging:** each layer's attention entropy and logit scale (the std of q·k/√W), the gradient
  norm reaching W_q and W_k at each logged training step, accuracy per key, the last layer's mass on the
  other entries by token type, and the first check at or above 0.98.
- **Predictions, set before results:** the oracle passes in 3 of 3 and is past 0.98 by step 2,000; main
  passes in ≥ 2 of 3, with consistency near 24/24.
- **If it still stalls in some seeds,** the next step is starting the attention near uniform (small
  initial query and key weights), not the lock as vectors E(K)+E(e): oracle s1 showed the frozen
  binding can be read.

```bash
for s in 0 1 2; do
    for arm in main oracle; do
        sbatch -p "${PART:-l40s}" -J extrap_blrE1_${arm}_s$s --time=01:00:00 slurm/extrap.sbatch lock_use \
            --layers 1 --arm $arm --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrE1_${arm}_s$s
    done
done
python -m looped_lm.extrap.lock_use --report checkpoints/extrap/blrE1_* --checks checkpoints/extrap/blrE1_main_s0 checkpoints/extrap/blrE1_oracle_s0
```

### Result: fallback (i) (the oracle 3 of 3; test 4 read, doesn't hold: main 0 of 3)

As produced (`--report`, split eval seed 90123, 2,000 per w; one layer, its query from o′):

| run | over the sweep | drawn mapping | consistency, median | at 24/24 | first check ≥ 0.98 | entropy (uniform 2.565) | logit scale | on the correct entry (K / > / e) | other entries (K / > / e) | `lock:` |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle s0 | **0.996** | 0.995 | 24 | 0.957 | 1,500 | 2.045 | 1.07 | 0.033 / 0.021 / 0.005 | 0.108 / 0.084 / 0.694 | 0.055 |
| oracle s1 | **1.000** | 1.000 | 24 | 1.000 | 500 | 0.000 | 9.54 | 0 / 0 / **1.000** | 0 / 0 / 0 | 0 |
| oracle s2 | **0.991** | 0.991 | 24 | 0.916 | 1,000 | 2.124 | 1.23 | 0.009 / 0.006 / 0.005 | 0.137 / 0.168 / 0.623 | 0.051 |
| main s0 | 0.250 | 0.251 | 6 | 0.000 | none | 0.000 | 11.51 | 0 / 0.249 / 0 | 0 / 0.751 / 0 | 0 |
| main s1 | 0.250 | 0.246 | 6 | 0.000 | none | 0.000 | 5.15 | 0 / 0 / 0 | 0 / 0 / 0 | 1.000 |
| main s2 | 0.250 | 0.256 | 6 | 0.000 | none | 0.001 | 6.06 | 0.250 / 0 / 0 | 0.750 / 0 / 0 | 0 |

- **By the rule:** the oracle holds in 3 of 3, past 0.98 by step 1,500 (its prediction, 3 of 3 by step
  2,000, is met). **Test 4 is read, and it doesn't hold:** main passes in 0 of 3, at chance, with
  consistency at 6 of 24 (its prediction is not met). Per key, the oracle is at 0.985–1.000 for every
  key, main at about 0.25.
- **The walks were fine:** visit rate 0.996–0.998; the oracles' end to end within 0.009 of its ceiling.
- **Main's collapse, from the new logging:**
  - the gradient norm reaching W_q: 3–5e-3 at step 100; 4e-6 to 5e-5 at step 300; 7e-6 / 8e-9 / 1e-8 at
    step 500; between 1e-7 and 1e-11 after that;
  - the attention entropy at most 0.004 from the first check (step 500) on; the logit scale 8.6 / 16.1
    / 8.6 at step 500, up to 32 (s0 at step 1,000), then shrinking under weight decay to 11.5 / 5.2 /
    6.1 at the end;
  - all the mass on a single position that isn't the correct entry (s0 an arrow, s1 `lock:`, s2 a K
    token; in s0 the position moves between checks); the loss at ln 4 throughout.
- **The oracles' attention:** s1 attends one-hot to the correct entry's e token from step 500, so it
  read the binding (the first reading set before results). s0 and s2 spread their attention (entropy
  2.05 / 2.12), with 0.69 / 0.62 on the other entries' e tokens and at most 0.03 on the correct entry:
  neither reading set before results, the first attempt's s1 pattern, consistent with elimination (read
  the other three exits, choose the remaining one). The mechanism is untested. Their gradient norms on
  W_q stay at 0.3–0.8.
- **The reading, untested:** in main, o′ carries the key only weakly at first: W_f starts at N(0, 0.02),
  so the merge adds little, while the oracle's key sits at o's full RMS. Main's query is then nearly the
  same for every sample; the attention can't use it, Adam's fixed-size steps grow the logits until the
  softmax saturates, and after that almost no gradient reaches the query, the merge or the feedback head.
- **Near-uniform initial attention, the revised second fallback, is dropped:** the attention already
  starts near uniform (an initial logit scale of about 0.10 and an entropy of about 2.560 of 2.565,
  simulated with random unit-RMS inputs), and the collapse happens during training.

### The third attempt: W_f at o's scale (main only)

Tests the reading above with one change.

- **W_f is initialized so that the update g ⊙ W_f f starts at about o's RMS:** its initial draw is
  multiplied by mean rms(o) / mean rms(g ⊙ W_f f) over the first training batch (g doesn't depend on
  W_f, so the ratio is exact). The factor and both RMS values are printed and saved with the run.
- **Unchanged:** fallback (i)'s one-layer block and everything else, the seeds, 10,000 steps, the
  criteria and the scoring. Main only: the oracle has no W_f, and fallback (i)'s oracle runs (3 of 3)
  stand.
- **Added logging, detached from training:** at every check, a linear probe for K on o′ and on f
  (4-way logistic regression, fit on half the check's visited samples, scored on the other half).
- **Predictions, set before results:** main passes in ≥ 2 of 3, with consistency near 24/24; in the
  passing seeds, no collapse (attention entropy above 1 and the gradient norm reaching W_q above 1e-4
  through step 1,000), and the probe for K on o′ above 0.9 by step 1,000.
- **Next steps, set now:** if main still collapses, a soft cap on the attention logits with the same
  W_f initialization; if that also fails, the auxiliary arm decoding K from o′ (a training benefit only).

```bash
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrE1w_main_s$s --time=01:00:00 slurm/extrap.sbatch lock_use \
        --layers 1 --wf_init o_rms --arm main --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrE1w_main_s$s
done
python -m looped_lm.extrap.lock_use --report checkpoints/extrap/blrE1_oracle_* checkpoints/extrap/blrE1w_main_* --checks checkpoints/extrap/blrE1w_main_s0
```

### Result: the third attempt (main 0 of 3; every prediction missed)

As produced (`--report` and `--checks`, split eval seed 90123, 2,000 per w; fallback (i)'s oracle runs
alongside, unchanged):

| run | over the sweep | consistency, median | W_f factor | rms(o) | grad W_q at 100 / 300 / lowest ≤ 1,000 | entropy at 500 | logit scale at 500 / highest / end | probe o′ at 500 / 1,000 / end | probe f at 500 / 1,000 / end | final attention |
|---|---|---|---|---|---|---|---|---|---|---|
| main s0 | 0.250 | 6 | 22.9 | 0.62 | 3.4e-3 / 1.1e-4 / 3.9e-9 | 0.000 | 10.8 / 10.8 / 5.7 | 0.688 / 0.634 / 0.801 | 0.693 / 0.633 / 0.838 | a K token |
| main s1 | 0.251 | 6 | 79.5 | 2.01 | 2.6e-3 / 2.1e-4 / 1.2e-18 | 0.000 | 30.8 / 69.1 / 55.4 | 0.255 / 0.262 / 0.250 | 0.258 / 0.260 / 0.253 | an e token |
| main s2 | 0.250 | 6 | 26.6 | 0.74 | 4.6e-3 / 2.1e-6 / 9.8e-8 | 0.002 | 5.7 / 18.1 / 8.9 | 0.819 / 0.267 / 0.240 | 0.849 / 0.237 / 0.237 | an arrow (a K token at 500) |

- **By the rule:** main passes in 0 of 3, at chance (consistency 6 of 24, about 0.25 for every key), so
  test 4 still doesn't hold. **All four predictions are missed:** ≥ 2 of 3 (0 of 3); consistency near
  24/24 (6 of 24); no collapse through step 1,000 (collapse in every seed); the probe for K on o′ above
  0.9 by step 1,000 (never above 0.9 in any seed). The walks were fine (visit rate 0.996–0.998).
- **The scaling did its job:** the update's RMS went from 0.025–0.028 to rms(o). W_f's default draw had
  left it at 1/23 to 1/80 of o.
- **The collapse came as in fallback (i):** the gradient reaching W_q fell by one to three orders of
  magnitude by step 300, with brief returns to 1e-4–8e-4 later; the entropy was at most 0.002 at the
  first check (step 500) and at most 0.006 at every check (uniform 2.565). Each sample's attention
  sits on one position, always of one token type, on the correct entry in about a quarter of the
  samples. The loss stayed at ln 4.
- **f loses the key in s1 and s2.** In s2 its probe fell from 0.849 at step 500 to 0.237 at step 1,000
  and stayed at exactly 0.237 at every later check, as if f no longer varies with K. In s1 it rose to
  0.535 by step 4,000 and fell to 0.253 at step 4,500, the check where the logit scale jumped from 13.9
  to 37.7. In s0 it rose slowly to 0.838 while the accuracy stayed at chance.
- **The reading from fallback (i) isn't supported:** with the update at o's RMS, the collapse still came
  by step 300–500, while o′ carried the key at 0.69 (s0) and 0.82 (s2). The caveat: o′ never reached the
  predicted 0.9, so it isn't a clean refutation.
- **The reading now, untested:** early on, the gradient reaching W_q and W_k is mostly noise. Adam's
  steps have a fixed size whatever the gradient's consistency, so they grow the logits (logit scales of
  6–69 at the checks) while the loss stays flat at ln 4; the softmax saturates, and after that the
  gradient dies. The oracle escapes because its gradient is consistent from step 0.

### The fourth attempt: QK-norm (main only)

The pre-set next step, a cap on the attention logits, in this form.

- **QK-norm in the block and in the feedback head:** q and k scaled to unit length, the logits τ·cos(q, k)
  with τ fixed at 5 (in place of q·k/√W). No logit leaves [−5, 5]; one position can still take up to
  about 0.9995 of the mass over the 13 lock positions, but the logits can't run away. No parameters are
  added (724,736).
- **Not a tanh soft cap:** it loses its slope once the raw logits run away, the same dead end.
- **Unchanged:** W_f at o's RMS (the factor computed with QK-norm in place), fallback (i)'s one-layer
  block, the seeds, 10,000 steps, the criteria and the scoring, both probes. Main only: the oracle
  doesn't use the merge, and fallback (i)'s oracle runs (3 of 3) stand.
- **Predictions, set before results:** main passes in ≥ 2 of 3, with consistency near 24/24; the gradient
  norm reaching W_q stays above 1e-4 through step 1,000; the probe for K on o′ is above 0.9 by step
  2,000 (the last two counted over main's three seeds).
- **The stopping rule:** if this fails, the auxiliary arm decoding K from o′ (a training benefit only);
  if that also fails, stage E stops and is written up as: the lock can be read when the key is clean
  (the oracle, 3 of 3), but retention and use didn't train together in this setup.

```bash
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrE1q_main_s$s --time=01:00:00 slurm/extrap.sbatch lock_use \
        --layers 1 --wf_init o_rms --attn qknorm --arm main --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrE1q_main_s$s
done
python -m looped_lm.extrap.lock_use --report checkpoints/extrap/blrE1_oracle_* checkpoints/extrap/blrE1q_main_* --checks checkpoints/extrap/blrE1q_main_s0
```

### Result: the fourth attempt (test 4 holds: main 2 of 3)

As produced (`--report` and `--checks`, split eval seed 90123, 2,000 per w; fallback (i)'s oracle runs
alongside, 3 of 3):

| run | over the sweep | consistency, median | at 24/24 | first check ≥ 0.98 | W_f factor | lowest grad W_q ≤ 1,000 | lowest entropy ≤ 1,000 | probe o′ first > 0.9 | probes at the end (o′ / f) | final attention: correct entry (K / > / e) | other entries' e | entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main s0 | **1.000** | 24 | 1.000 | 1,500 | 22.556 | 1.4e-3 | 1.218 | 1,000 | 1.000 / 1.000 | 0.006 / 0.007 / **0.946** | 0.005 | 0.333 |
| main s1 | 0.250 | 6 | 0.000 | none | 79.037 | 1.2e-6 | 0.013 | none (highest 0.830) | 0.675 / 0.710 | 0 / 0.251 / 0 | 0 | 0.014 |
| main s2 | **0.994** | 24 | 0.956 | 3,000 | 26.150 | 4.1e-5 | 0.846 | 1,500 | 1.000 / 1.000 | 0.008 / 0.002 / 0.004 | **0.764** | 1.821 |

- **By the rule: test 4 holds.** Main passes in 2 of 3 (s0, s2); the oracle holds in 3 of 3 (fallback
  (i)'s runs). Per key, s0 is at 1.000 and s2 at 0.992–0.997 for every key; s1 at about 0.25. The walks
  were fine (visit rate 0.996–0.998).
- **The predictions:** main passes in ≥ 2 of 3: met. Consistency near 24/24: met in both passing seeds.
  The gradient on W_q above 1e-4 through step 1,000: partly met, 1 of 3 (s0; s2 dipped to 4.1e-5 at
  step 700 and recovered). The probe for K on o′ above 0.9 by step 2,000: partly met, 2 of 3 (s0 at
  1,000, s2 at 1,500).
- **s0:** the loss falls from step 300–400, the checks read 0.358 / 0.899 / 1.000 at steps 500 / 1,000 /
  1,500, and the probe on o′ is 1.000 from step 1,000. By the reading rule it **read the binding**: 0.946
  on the correct entry's e token. Its gradient on W_q falls to about 1e-8 after step 1,500 with the loss
  at 0.000: convergence, not a collapse.
- **s2:** a near-collapse first (entropy 0.846 at step 500, the gradient down to 4.1e-5 at step 700);
  the loss falls from step 1,400 as the probe on o′ passes 0.9 (0.937 at step 1,500); the checks read
  0.461 at 1,500, 0.962 at 2,500 and 0.99 from 3,000. It ends spread over the other entries' e tokens
  (0.764), the pattern of fallback (i)'s oracles s0 and s2.
- **s1:** near one-hot on one arrow per sample from step 500 (entropy at most 0.15 at every check),
  the logit scale about 2.5, the gradient 1e-7 from step 1,500, the loss at ln 4. The key is in o′
  (0.79–0.83 through step 1,500) but isn't read; the probe on o′ then drifts down to 0.463 at step 6,500
  and ends at 0.675 (0.710 on f).
- **The unvisited samples** (34 in s0, 18 in s2; no key in the record, outside the loss and the
  criteria) get confident wrong answers in the passing seeds: loss 16.8 and 8.2.
- **Untested:**
  - the cap likely made the difference against the third attempt: the same seeds, W_f initialization and
    block, QK-norm the only change;
  - s1 saturated inside the cap: τ = 5 still allows about 0.9995 of the mass on one position;
  - s2 escaped a near-collapse and ended on the elimination pattern (the mechanism untested);
  - the unvisited samples' confident wrong answers: nothing in training asks for uncertainty when the
    record carries no key.
- **The reading:** reading the lock is easy when the key is clean (the oracle, 3 of 3). Retaining and
  using the key together, from the use signal alone, trained in 2 of 3 seeds, only with capped
  attention, after three failed attempts.
- **A dated note (2026-12-22, after stage E2), revising the reading above:** with the open-vocabulary
  objective (stage E2), retention and use trained in 12 of 12 runs (main 3 of 3 with ordinary attention
  and 3 of 3 with QK-norm, the oracles likewise). They trained at least 5× faster: the first check at
  or above 0.98 came at step 100 in 11 of 12 runs and at step 300 in the twelfth, against steps 1,500
  and 3,000 for stage E's passing main seeds (stage E checked only every 500 steps). They trained
  without the cap, and only by retrieval. So the fragility seen in stage E belongs to the four-way
  objective, which gives the value path no early gradient, not to retaining and using the key as such
  (the mechanism untested).
- **The stopping rule is not triggered:** this attempt passed.

### Mechanism check: retrieval or elimination? (no training; two algorithms: main s0 and oracle s1 retrieve, main s2 and oracles s0, s2 eliminate)

Did the passing models learn different algorithms for reading the lock? Main s0 puts 0.946 of its
attention on the correct exit's token; main s2 puts 0.004 there and 0.764 on the other three exits.
The hypothesis: s0 retrieves the correct exit, s2 suppresses the wrong ones.

- **Models:** main s0 and s2 (the fourth attempt); fallback (i)'s oracles s0, s1 and s2 (the same
  one-layer block); main s1 (the fourth attempt) as the at-chance reference.
- **Procedure,** on the held-out set (split eval seed 90123, 2,000 per w), over the full 24-mapping
  sweep, with the lock, o′ and the attention as the trained model computes them. A unit is a (sample,
  mapping) pair, over the labelled samples (main: visited; the oracle: all):
  1. the decision vector scored against all 2,048 node names, as the exits are scored:
     (W_o norm(x))·E(n)/√W;
  2. the nodes grouped per unit: the correct exit (its key under the mapping is k*), the three wrong
     exits, the walk and query nodes (x, a1, b_1 … b_w), the other nodes in the sample's tokens, the
     absent nodes;
  3. per model: the correct exit's rank among all node names (median and quartiles); full-vocabulary
     top-1; per unit, each group's mean z-score against the absent nodes' scores (median and
     quartiles); the accuracy over the sweep, as a check against `lock_use`'s report;
  4. the decomposition: norm(x) = g ⊙ x / r with r one scalar per unit, so each score splits exactly
     into a term from the residual e_D and one from each attended position (a_j W_v norm(s_j)). In z
     units (each term minus its mean over the absent nodes, over the absent nodes' std) the terms sum
     to the candidate's z. Averaged by role:
     - the correct exit's score: from the correct entry's K, > and e, the wrong entries' K, > and e,
       `lock:`, O (never attended by a one-layer block) and the residual;
     - a wrong exit's score (the mean over the three): from its own entry's K, > and e, the correct
       entry's, the other two wrong entries', `lock:`, O and the residual;
     - the attention mass on each group, and how often a wrong exit's own e term is below 0. The key
       question: does attending to a wrong exit's token lower that exit's own score?
- **Readings, set before results** (the medians over units):
  - positive retrieval: the correct exit's z ≥ 3 and full-vocabulary top-1 ≥ 0.5;
  - elimination: the wrong exits' z ≤ −3, with |the correct exit's z| < 1;
  - hybrid: retrieval's two conditions and the wrong exits' z ≤ −3. Taken literally, "both" can't
    happen, because the two readings' conditions on the correct exit (≥ 3 and < 1) exclude each other;
  - neither: otherwise.
- **Predictions:** main s0 and oracle s1 show positive retrieval; main s2 and oracles s0 and s2 show
  elimination; main s1 shows neither.

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrE_mech --time=01:00:00 slurm/extrap.sbatch lock_mech \
    --runs checkpoints/extrap/blrE1q_main_s0 checkpoints/extrap/blrE1q_main_s2 checkpoints/extrap/blrE1_oracle_s0 \
           checkpoints/extrap/blrE1_oracle_s1 checkpoints/extrap/blrE1_oracle_s2 checkpoints/extrap/blrE1q_main_s1 \
    --out checkpoints/extrap/blrE_mech
python -m looped_lm.extrap.lock_mech --report checkpoints/extrap/blrE_mech
```

#### Result

As produced (`--report`; 191,184–192,000 units per model, the labelled samples × 24 mappings; median
[q1, q3] over units, z against the absent node names):

| run | sweep accuracy | rank of the correct exit (of 2,048) | full-vocab top-1 | z correct | z wrong exits | z walk and query | z other graph nodes | reading (predicted) |
|---|---|---|---|---|---|---|---|---|
| main s0 | 1.000 | 1 [1, 1] | 1.000 | **6.61** [6.47, 6.76] | 0.01 [−0.39, 0.40] | 0.01 [−0.32, 0.33] | −0.00 [−0.06, 0.06] | **positive retrieval** (met) |
| oracle s1 | 1.000 | 1 [1, 1] | 1.000 | **6.77** [6.66, 6.90] | 0.01 [−0.38, 0.40] | −0.00 [−0.33, 0.33] | 0.00 [−0.06, 0.06] | **positive retrieval** (met) |
| main s2 | 0.994 | 1,078 [553, 1,576] | 0.000 | −0.07 [−0.75, 0.62] | **−3.73** [−3.96, −3.48] | −0.01 [−0.33, 0.32] | −0.00 [−0.06, 0.06] | **elimination** (met) |
| oracle s0 | 0.996 | 1,082 [561, 1,588] | 0.001 | −0.08 [−0.77, 0.61] | **−3.99** [−4.23, −3.74] | −0.01 [−0.33, 0.32] | 0.00 [−0.06, 0.06] | **elimination** (met) |
| oracle s2 | 0.991 | 1,101 [578, 1,597] | 0.000 | −0.10 [−0.79, 0.58] | **−3.73** [−3.98, −3.49] | −0.01 [−0.33, 0.32] | −0.00 [−0.06, 0.06] | **elimination** (met) |
| main s1 | 0.250 | 1,023 [503, 1,542] | 0.000 | 0.01 [−0.66, 0.69] | 0.00 [−0.39, 0.40] | −0.01 [−0.33, 0.31] | −0.00 [−0.06, 0.06] | **neither** (met) |

The decomposition (the mean over units, z units; the attention mass in parentheses). Only the e tokens'
terms are away from 0: every other term (K, >, `lock:`, O, the residual e_D) is within 0.01 of 0 in
every model.

| run | the correct exit: from its own e | a wrong exit (mean of 3): from its own e | own e term < 0 | from the other two wrong entries' e | from the correct entry's e |
|---|---|---|---|---|---|
| main s0 | **+6.61** (0.946) | +0.01 (0.002) | 0.000 | −0.00 | −0.01 |
| oracle s1 | **+6.79** (1.000) | 0.00 (0.000) | 0.000 | 0.00 | 0.00 |
| main s2 | −0.06 (0.004) | **−3.78** (0.255) | **1.000** | +0.05 | −0.00 |
| oracle s0 | −0.09 (0.005) | **−4.04** (0.231) | **1.000** | +0.06 | 0.00 |
| oracle s2 | −0.09 (0.005) | **−3.78** (0.208) | **1.000** | +0.05 | −0.00 |
| main s1 | 0.00 (0.000) | 0.00 (0.000) | 0.498 | −0.00 | 0.00 |

- **By the readings: all six predictions are met.** Main s0 and oracle s1 show positive retrieval;
  main s2 and oracles s0 and s2 show elimination; main s1 shows neither. No model is a hybrid. The
  sweep accuracies match `lock_use`'s report (1.000 / 0.994 / 0.996 / 1.000 / 0.991 / 0.250).
- **Retrieval (main s0, oracle s1):** the correct exit is the single highest of all 2,048 node names in
  every unit, at z 6.6–6.8. That z comes entirely from the attended correct e token (+6.61, +6.79);
  the wrong exits sit at z ≈ 0, like any absent node.
- **Elimination (main s2, oracles s0 and s2):**
  - the three wrong exits are pushed down to z −3.7 to −4.0, each by its own attended e token (−3.78
    to −4.04);
  - that term is negative in every unit (1.000), so attending to a wrong exit's token lowers that
    exit's own score;
  - the attention is spread about evenly over the three wrong e tokens (0.21–0.26 each);
  - a wrong exit's score barely moves with the other wrong entries' e tokens (+0.05 to +0.06) or with
    the correct entry's (≈ 0).
- **The correct exit is never raised in elimination models.** It stays at z ≈ −0.1, a median rank of
  about 1,080 of 2,048, and is top-1 among all node names in at most 0.001 of the units. It wins only
  because the choice is restricted to the four exits.
- **Main s1:** its attention sits on the arrows (0.251 on the correct entry's, 0.748 on the others'),
  whose terms are 0. Its decision vector carries no exit, and every group sits at z ≈ 0.
- **Nothing leaks to other nodes:** the walk and query nodes and the other graph nodes sit at z ≈ 0 in
  every model.
- **Untested reading:** the block's value path maps an attended e token to a vector along its exit's
  embedding, with a positive sign in the retrieval models and a negative sign in the elimination
  models. The K, > and `lock:` tokens contribute nothing through the values, so they act only through
  where the attention goes.

## Bounded latent reasoning, stage E2: an open-vocabulary objective (holds for both attention types: main 3 of 3 each, by retrieval)

Stage E with one change, set in `docs/Bounded_Latent_Reasoning_plan.md` (stage E2). In stage E the
elimination models won only because the choice was restricted to the four exits: the correct exit sat
at a median rank of about 1,080 of 2,048 node names. Here it has to be the highest of all of them.

- **The change:** the existing decision vector is scored against all 2,048 node embeddings with the
  existing formula, (W_o norm(x₁))·E(n)/√W, with cross-entropy on the correct exit's vocabulary index.
  Decoding is over all node names; a prediction outside the four exits is a failure.
- **Unchanged:** the lock, the frozen walkers, W_f scaled to o's RMS (main), the one-layer block (its
  query from o′), the schedule, the scoring set (split eval seed 90123, 2,000 per w), the 24-mapping
  sweep. Fresh heads.
- **Runs (12):** main and oracle × {ordinary attention, QK-norm τ = 5} × seeds 0–2. With QK-norm, the
  oracle's block uses it too; it has no feedback head.
- **The criteria, per attention type:** main passes with open-vocabulary accuracy over the sweep, on
  visited samples, ≥ 0.90 in ≥ 2 of 3 seeds, read only if that type's oracle reaches ≥ 0.98 in 3 of 3.
- **The sweep:** an off-list prediction can't be inverted through the mapping, so it is invalid and
  counts as a failure. Consistency is over the valid predictions, with the invalid share alongside.
- **Measured:**
  - the exits' total probability mass; accuracy within the four exits and over the full vocabulary;
    the off-list rate;
  - the retrieval/elimination z-scores and decomposition (`lock_mech.py`): at the end over the sweep,
    and at every check on the drawn mapping;
  - attention entropy, the gradient norms on W_q and W_k, the probes for K on o′ and f, and the loss
    against ln 2048 = 7.625 and ln 4 = 1.386.
- **Checks:** every 100 steps for the first 2,000, every 500 after (36), on split eval seed 12345
  (1,000 per w).
- **Predictions, set before results:**
  1. passing runs show positive retrieval (correct exit z ≥ 3, full-vocabulary top-1 ≥ 0.5),
     possibly with elimination too (wrong exits z ≤ −3);
  2. the first check with exit mass ≥ 0.9 comes no later than the first check with within-four
     accuracy ≥ 0.5;
  3. QK-norm: main passes in ≥ 2 of 3;
  4. ordinary attention: main passes in ≥ 2 of 3 (the least certain).
- **The reading, set now:** a run with exit mass near 1 (≥ 0.95) and the loss stalled near ln 4
  (within 0.1) found the candidates but never used the key.

```bash
for s in 0 1 2; do
    for arm in main oracle; do
        sbatch -p "${PART:-l40s}" -J extrap_blrE2_${arm}_dot_s$s --time=01:00:00 slurm/extrap.sbatch lock_open \
            --arm $arm --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrE2_${arm}_dot_s$s
        sbatch -p "${PART:-l40s}" -J extrap_blrE2_${arm}_qk_s$s --time=01:00:00 slurm/extrap.sbatch lock_open \
            --arm $arm --attn qknorm --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrE2_${arm}_qk_s$s
    done
done
python -m looped_lm.extrap.lock_open --report checkpoints/extrap/blrE2_* --checks checkpoints/extrap/blrE2_main_qk_s0
```

### Result (the criterion holds for both attention types: main 3 of 3 each, the oracles 3 of 3)

As produced (`--report` and `--checks`; split eval seed 90123, 2,000 per w):

| runs | open-vocab accuracy over the sweep | invalid; off-list | exit mass | consistency over valid, median | z correct (median) | z wrong exits | full-vocab top-1 | final attention on the correct e | first check ≥ 0.98 | within four ≥ 0.5 / exit mass ≥ 0.9 |
|---|---|---|---|---|---|---|---|---|---|---|
| main, ordinary (s0 / s1 / s2) | 1.000 / 1.000 / 1.000 | 0.000; 0.000 | 1.000 | 1.000 | 7.29 / 7.09 / 6.82 | −0.00 to 0.01 | 1.000 | 0.999 / 1.000 / 0.994 | 100 / 300 / 100 | 100 / 600 |
| oracle, ordinary | 1.000 / 1.000 / 1.000 | 0.000; 0.000 | 1.000 | 1.000 | 7.36 / 7.18 / 6.85 | 0.02–0.03 | 1.000 | 0.973 / 0.977 / 0.990 | 100 / 100 / 100 | 100 / 600 |
| main, QK-norm | 1.000 / 1.000 / 1.000 | 0.000; 0.000 | 1.000 | 1.000 | 7.36 / 7.18 / 6.90 | 0.03–0.05 | 1.000 | 0.908 / 0.950 / 0.717 | 100 / 100 / 100 | 100 / 600 |
| oracle, QK-norm | 1.000 / 1.000 / 1.000 | 0.000; 0.000 | 1.000 | 1.000 | 7.37 / 7.20 / 6.90 | 0.03–0.04 | 1.000 | 0.902 / 0.881 / 0.697 | 100 / 100 / 100 | 100 / 600 |

- **By the rule: the criterion holds for both attention types.** Main passes in 3 of 3 with ordinary
  attention and 3 of 3 with QK-norm; each type's oracle holds in 3 of 3. The walks were fine (visit
  rate 0.996–0.998, end to end equal to its ceiling).
- **The predictions:**
  1. passing runs show positive retrieval: met, 12 of 12, none a hybrid;
  2. exit mass ≥ 0.9 no later than within-four accuracy ≥ 0.5: not met, 12 of 12, reversed in every
     run (within four at step 100, exit mass at step 600);
  3. QK-norm, main ≥ 2 of 3: met (3 of 3);
  4. ordinary attention, main ≥ 2 of 3: met (3 of 3).
  The reading set before results (found the candidates, never used the key) applies to no run.
- **The mechanism: retrieval in all 12.** The correct exit is top-1 among all 2,048 node names in
  every unit, its score from its own attended e token (+6.83 to +7.39 in z units); the wrong exits sit
  at z ≈ 0, and a wrong exit's own e term is never below 0. Ordinary attention ends one-hot on the
  correct e (entropy 0.000–0.175); QK-norm spreads more (entropy 0.31–0.74), with 0.26–0.28 on
  `lock:` in both s2 runs.
- **The course: ranking first, scale second.**
  - At the first check (step 100) the correct exit is already the argmax over all node names in
    0.755–1.000 of the checked samples (11 runs at 0.983–1.000; main, ordinary, s1 at 0.755), at z
    5.25–5.83, with 0.75–0.99 of the attention on the correct e. Yet the exit mass is 0.0022–0.0024,
    about the uniform 4/2048, and the loss 7.00–7.25 (ln 2048 = 7.625): ordered but small logits.
  - From step 100 to step 600 the loss falls to 0.019–0.036 and the exit mass rises to about 0.97,
    the ranking fixed and the scale growing. The wrong exits sit at z ≈ 0 from the first check on
    (main, ordinary, s1: 0.25 at step 100, about 0 from step 300), so the mass that grows is the correct
    exit's alone.
  - The probe for K on o′ is above 0.9 at the first check in every run. The gradient norm reaching W_q
    falls below 1e-4 before step 1,000, but only after the loss is near 0 (about 0.001 by step 800):
    convergence, not stage E's collapse.
- **Against stage E:** ordinary attention, which gave main 0 of 3 with the four-way objective (the
  same block, W_f scaling and seeds), now trains in 3 of 3. The first check at or above 0.98 comes at
  step 100–300, against 1,500 and 3,000 for stage E's passing main seeds.
- **Untested:**
  - why the open objective avoids stage E's plateau: raising all four exits against the other 2,044
    names lowers the open loss but cancels in a four-way softmax, so the value path can learn from step
    0, with a consistent gradient, to copy the attended e token's exit. Once it copies, attention on
    the correct e moves the correct logit directly, so the query gets a consistent gradient too;
  - the caveat: the checks start at step 100, and by then the copying was already selective, so a
    non-selective phase, if there was one, isn't seen;
  - prediction 2's failure: the exit mass tracks the logits' scale, not candidate identification.

## Bounded latent reasoning, stage E3: a later position uses the revised state (holds: the oracle 3 of 3, main 2 of 3, by retrieval)

E2 with one change, set in `docs/Bounded_Latent_Reasoning_plan.md` (stage E3). In E2 the query came
from o′ itself. Here the decision position D starts from a learned embedding and has to fetch the key
from o′ before it can find the exit.

- **The change:** D starts from e_D (initialized as the `?` row) and passes through a two-layer block,
  ordinary attention, one head per layer, each over [o′; the 13 lock tokens]. Layer 1's query is
  W_q norm(e_D), the same for every sample; layer 2's is W_q norm(x₁). Layer 1 is meant to fetch the key
  from o′, layer 2 to find the matching exit. This is stage E's first-attempt block, now with E2's
  open-vocabulary decision.
- **Unchanged from E2:** the frozen walkers, W_f scaled to o's RMS (main), cross-entropy over all 2,048
  node names, the schedule, the scoring set (seed 90123), the 24-mapping sweep. Fresh heads.
- **Runs (6):** main and oracle × seeds 0–2. **The criterion, as E2:** main ≥ 0.90 open-vocabulary
  accuracy over the sweep (visited samples) in ≥ 2 of 3, read only if the oracle reaches ≥ 0.98 in 3 of 3.
- **Measured:**
  - checks at steps 10, 25, 50, 100, then every 100 to 2,000, then every 500 (39);
  - at each check: the ranking and the probability mass; the probes for K on o′, f and x₁ (D's state
    after layer 1); layer 1's mass on O and its entropy; layer 2's mass by token type; each layer's
    W_q and W_k gradient norms (the mean since the previous check);
  - at the end: the decomposition as in E2, with each layer's part;
  - the swap test, with exact donors (the same sample, another key drawn from the other three): the
    donor's o′ in layer 1 only, then in layer 2 only (and in both, as a reference); how often the
    decision follows the donor's key and how often it is unchanged.
- **Predictions, set before results:**
  1. the oracle passes 3 of 3;
  2. main passes in ≥ 2 of 3;
  3. in every passing seed, the first check at ≥ 0.98 comes later than E2's for the same seed (E2's
     ordinary-attention run, same arm);
  4. passing seeds use positive retrieval (correct exit z ≥ 3, full-vocabulary top-1 ≥ 0.5); the
     layer-1 swap is followed ≥ 0.9; the layer-2 swap leaves ≥ 0.9 unchanged.
- **The fallback, set now:** if main fails while the oracle passes, read the layer-1 probe and its mass
  on O first, then rerun main with QK-norm (τ = 5). If the oracle fails, main isn't read.

```bash
for s in 0 1 2; do
    for arm in main oracle; do
        sbatch -p "${PART:-l40s}" -J extrap_blrE3_${arm}_s$s --time=01:00:00 slurm/extrap.sbatch lock_open \
            --layers 2 --early_checks 10,25,50 --arm $arm --walker checkpoints/extrap/blrA_s$s --seed $s \
            --run_name blrE3_${arm}_s$s
    done
done
python -m looped_lm.extrap.lock_open --report checkpoints/extrap/blrE3_main_s* checkpoints/extrap/blrE3_oracle_s* \
    --baseline checkpoints/extrap/blrE2_main_dot_* checkpoints/extrap/blrE2_oracle_dot_* \
    --checks checkpoints/extrap/blrE3_main_s0
```

### Result (the criterion holds: the oracle 3 of 3, main 2 of 3)

As produced (`--report` with the E2 baseline, and `--checks`; split eval seed 90123, 2,000 per w):

| run | open-vocab accuracy over the sweep | z correct / z wrong exits | full-vocab top-1 | layer 1 on O | layer 2 on the correct e | layer-1 swap: follows / unchanged | layer-2 swap: follows / unchanged | first check ≥ 0.98 (E3 vs E2) | probes at the end: o′ / f / x₁ |
|---|---|---|---|---|---|---|---|---|---|
| main s0 | **0.499** (fail) | 4.43 / 2.74 | 0.499 | 0.253 | 0.358 | 0.504 / 0.504 | 0.175 / 0.896 | none vs 100 | 0.487 / 0.482 / 0.504 |
| main s1 | **1.000** | 7.12 / 0.01 | 1.000 | 0.989 | 0.999 | 0.998 / 0.000 | 0.000 / 0.999 | 200 vs 300 | 1.000 / 1.000 / 1.000 |
| main s2 | **1.000** | 6.23 / 0.00 | 1.000 | 0.750 | 1.000 | 1.000 / 0.000 | 0.000 / 1.000 | 200 vs 100 | 1.000 / 1.000 / 1.000 |
| oracle s0 | **1.000** | 7.29 / 0.01 | 1.000 | 0.971 | 0.987 | 1.000 / 0.000 | 0.000 / 1.000 | 200 vs 100 | 1.000 / – / 1.000 |
| oracle s1 | **1.000** | 7.12 / 0.01 | 1.000 | 1.000 | 0.998 | 1.000 / 0.000 | 0.000 / 1.000 | 100 vs 100 | 1.000 / – / 1.000 |
| oracle s2 | **1.000** | 6.75 / 0.01 | 1.000 | 1.000 | 0.995 | 1.000 / 0.000 | 0.000 / 1.000 | 200 vs 100 | 1.000 / – / 1.000 |

- **By the rule: the criterion holds.** The oracle passes 3 of 3; main passes 2 of 3 (s1, s2). The
  walks were fine (visit rate 0.996–0.998; in the passing runs end to end equals its ceiling,
  0.992–0.998). The fallback isn't triggered.
- **The predictions:**
  1. the oracle passes 3 of 3: met;
  2. main passes in ≥ 2 of 3: met;
  3. the first check at ≥ 0.98 later than E2's in every passing seed: not met. It is later in only 3
     of 5 passing runs (main s2, oracles s0 and s2: 200 vs 100), earlier in main s1 (200 vs 300) and
     equal in oracle s1 (100 vs 100);
  4. positive retrieval, the layer-1 swap followed ≥ 0.9, the layer-2 swap unchanged ≥ 0.9: met in 5 of
     5. The donor's o′ in both layers is followed in 1.000.
- **A division of labour in every passing run.** Layer 1 fetches the key from o′: the decision follows
  a donor's o′ there. Layer 2's own read of o′ is unused: a donor's o′ there changes nothing. The whole
  score comes from layer 2 (the correct exit +6.23 to +7.30 in z units); layer 1's direct part is
  0.00, so it acts only through layer 2's query. Layer 2 ends on the correct e (0.987–1.000): retrieval,
  as in E2. Layer 1 ends on O (0.971–1.000) in four runs; main s2's ends 0.750 on O and 0.250 on
  `lock:`, entropy 0.000.
- **The course:**
  - Steps 10–25: nothing moves (loss 7.623–7.625, attention near uniform). Yet the probe for K on x₁ is
    already 0.975–1.000 at step 10 in every run.
  - Step 50: the loss starts to fall (7.598–7.616); the probe on x₁ dips in main (s0 0.259, s1 0.66,
    s2 0.748; the oracles 0.96–1.00).
  - Steps 100–200: the passing runs reach ≥ 0.98, the probe on x₁ back at 0.99–1.00. The loss is below
    0.01 by step 700 in all five.
  - Layer 1's mass on O stays low while the task is learned (0.05–0.25 at steps 100–500). It first
    reaches 0.9 only after the loss is near 0: step 900 (main s1, oracle s0), 1,000 (oracle s1), 1,800
    (oracle s2); never in main s2.
  - Main s2: layer 1's mass on O rose to 0.69 at step 800 and fell to 0.18 by step 1,600. At step 1,700
    the loss jumped to 1.464 (accuracy 0.916); from then on layer 1 holds 0.70–0.76 on O and 0.16–0.30
    on `lock:`, its entropy 0.000 at the end.
- **Main s0, stuck at half:**
  - the probes for K on o′ and f are 1.000 at steps 10–25 (o′ 0.996 at step 50, f 0.996 at step 100).
    The probe on o′ falls to 0.624 at step 100 and to 0.483 at step 200, f to 0.483 at step 200. Both
    stay there to the end (o′ 0.47–0.53, f 0.482 at every check from step 300), as does x₁ (0.49–0.51
    from step 200);
  - accuracy (open and within four) 0.48–0.51 from step 200 to the end; the exit mass grows to 0.873,
    the loss falls to 1.29;
  - at the end, over the sweep: the correct exit's median rank 2, z 4.43 against 2.74 for the wrong
    exits (reading: neither). Layer 2 puts 0.358 on the correct e and 0.270 on the other entries' e
    tokens; layer 1 0.21–0.31 on O from step 200 on, entropy 2.04;
  - the gradients stay large (W_q after step 300: layer 1 0.21–0.66, layer 2 0.55–1.96): not stage E's
    collapse. The fallback's first step reads 0.504 for the layer-1 probe and 0.253 for its mass on O,
    but the key is already lost in o′.
- **Untested:**
  - s0's failure: a 4-way probe stuck near 0.5 in o′, f and x₁ together fits the four keys having
    merged into two indistinguishable pairs; training would then split the mass between the correct
    exit and its pair-mate. K1–K4 are shared between the record and the lock, so merged key embeddings
    would blur both at once. If so, QK-norm on the block (the pre-set fallback) wouldn't address it
    (the key check below: not pairs but a 3 + 1 merge, with the embeddings distinct);
  - main s2's 0.750 / 0.250 split in layer 1 may encode the key: one key of four sending layer 1 to
    `lock:`, the others to O;
  - layer 1 needs little mass on O: at the start its near-uniform attention (about 1/14 on O) already
    puts the key in x₁, so layer 2 can use it before layer 1 concentrates;
  - prediction 3: the step-100 resolution is too coarse to show a cost of 2 steps reliably.

### Key check: where did s0's key merge? (no training; s0: a 3 + 1 merge in f, the embeddings distinct; s2: the split encodes the key)

Set in `docs/Bounded_Latent_Reasoning_plan.md` (stage E3, the key check). One evaluation job
(`lock_keys.py`) on the existing checkpoints: E3 main s0 and s2, with E2 main s0 (ordinary attention)
as the reference. On the scoring set (split eval seed 90123, 2,000 per w), over the labelled samples.

- **Measured, per run:**
  - the pairwise cosine similarities of K1–K4 (and their norms);
  - the 4×4 confusion matrix of implied keys over the 24-mapping sweep (rows k*, columns the implied
    key, the invalid share alongside);
  - per-key 4-way probes for K on o′ and f (stage E's probe), with their confusion matrices: which keys
    the probe confuses;
  - two layers: layer 1's attention on O and on `lock:` per key (the drawn mapping), with the share of
    samples putting more on `lock:` than on O.
- **The pairings, fixed now:** a confusion matrix *pairs keys* when each key's most-confused other key
  is mutual (two pairs), that partner holds ≥ 0.25 of the row, and the diagonal plus the partner ≥ 0.9.
  K1–K4 *form two pairs* when the pairing with the largest summed cosine has both within-pair cosines
  ≥ 0.9; they are *distinct* when every off-diagonal |cosine| < 0.5.
- **Readings, set before results:**
  - s0: if K1–K4 form two pairs and the sweep's confusion matrix shows the same pairs, the merge is in
    the key embeddings. If K1–K4 are distinct but the confusion still pairs keys, the merge is in the
    feedback/gate path. Otherwise neither reading applies;
  - s2: if one key sends layer 1 mostly to `lock:` (mean mass > 0.5) and the other three mostly to O
    (each > 0.5), the split encodes the key.

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrE3_keys --time=00:30:00 slurm/extrap.sbatch lock_keys \
    --runs checkpoints/extrap/blrE3_main_s0 checkpoints/extrap/blrE3_main_s2 checkpoints/extrap/blrE2_main_dot_s0 \
    --out checkpoints/extrap/blrE3_keys
python -m looped_lm.extrap.lock_keys --report checkpoints/extrap/blrE3_keys
```

### Result: the key check (s0: neither reading, by the rule, a 3 + 1 merge with distinct embeddings; s2: the split encodes the key)

As produced (`--report`; split eval seed 90123, 2,000 per w; over the labelled samples):

| run | K1–K4 cosines, off-diagonal | the best pairing (within-pair cosines) | key norms | the sweep: implied keys, rows k* = K1 / K2 / K3 (shares K1 / K2 / K3 / K4 / invalid) | row k* = K4 | probe on o′ | probe on f |
|---|---|---|---|---|---|---|---|
| E3 main s0 | −0.053 to 0.189 | K1–K3, K2–K4 (0.189, −0.053) | 1.91–2.24 | 0.268 / 0.333 / 0.396 / 0.000 / 0.004; 0.268 / 0.333 / 0.396 / 0.000 / 0.004; 0.266 / 0.334 / 0.397 / 0.000 / 0.003 | K4 1.000 | 0.504: K1–K3 each predicted 0.33 / 0.27–0.28 / 0.39–0.40, K4 1.00 | 0.500: K1–K3 all predicted K3 (1.00), K4 1.00 |
| E3 main s2 | −0.048 to 0.216 | K1–K4, K2–K3 (0.216, 0.020) | 1.50–1.58 | diagonal 1.000 | 1.000 | 1.000, diagonal | 1.000, diagonal |
| E2 main s0 (reference) | 0.071 to 0.454 | K1–K2, K3–K4 (0.454, 0.126) | 1.47–1.60 | diagonal 1.000 | 1.000 | 1.000, diagonal | 1.000, diagonal |

Layer 1's attention by k* (the drawn mapping; mean mass on O / on `lock:` / share of samples with more on
`lock:` than on O):

| run | K1 | K2 | K3 | K4 |
|---|---|---|---|---|
| E3 main s0 | 0.086 / 0.090 / 0.999 | 0.086 / 0.090 / 1.000 | 0.086 / 0.090 / 1.000 | 0.753 / 0.024 / 0.000 |
| E3 main s2 | 1.000 / 0.000 / 0.000 | 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |

- **s0, by the rule: neither reading.** K1–K4 are distinct (every |cosine| < 0.5, the largest 0.189),
  but the confusion doesn't pair keys: it merges three. K4 is kept exactly (its row 1.000 on K4, and no
  other key implies K4); K1, K2 and K3 are confused with each other, each row the same spread (about
  0.27 / 0.33 / 0.40), independent of which of the three is the sample's key. That is 0.25 · 1 + 0.75 ·
  1/3 = 0.50, s0's accuracy: the "stuck at half" is a 3 + 1 merge, not two pairs.
- **Where s0's key is lost:** already in f. The probe on f predicts K3 for every sample keyed K1, K2 or
  K3, and K4 for K4: f carries one bit, K4 or not. The probe on o′ shows the same 3 + 1 split. Layer 1
  shows it too: with K4 it puts 0.753 on O, with the other three 0.086.
- **s2: the split encodes the key, by the rule.** With K2, layer 1 attends to `lock:` (1.000); with
  K1, K3 and K4, to O (1.000). The 0.750 / 0.250 split at the end of training is this, one key in four.
- **The reference:** E2 main s0's keys are closer together than E3 s0's (its largest cosine 0.454,
  against 0.189), yet it decodes every key exactly.
- **Untested:**
  - my reading recorded with stage E3's result (two merged pairs, in the key embeddings) is wrong on
    both counts: the merge is 3 + 1, and the embeddings are distinct. The pattern fits the
    feedback/gate path, the second reading's location, but that reading was set for pairs, so by the
    rule it doesn't apply;
  - how f lost three keys: the probes on o′ and f were 1.000 at steps 10–25 and fell at steps 100–200,
    so training removed the distinction, while the embeddings stayed apart. Which piece (the feedback
    head's attention, W_v, the gate or W_f) isn't measured;
  - s2's K2 code: with K2, layer 1 reads only `lock:`, a token the same in every sample, so x₁ for K2
    is a constant. The key is then recognizable as "none of the other three", an exclusion code at
    layer 1 feeding retrieval at layer 2.

## Bounded latent reasoning, stage E4: the revised state in the full context (the precondition fails: the oracle 1 of 3; main not read)

E3 with one change, set in `docs/Bounded_Latent_Reasoning_plan.md` (stage E4). In E3 the block at D
attended only to O and the lock. Here it also sees the whole prompt, so O is one position among 509.

- **The change:** both layers attend over every position present after the merge: the prompt (slots
  0–494, its frozen iteration-1 core outputs, the kind of state the lock's tokens already are), O (o′),
  `lock:` and the 12 lock tokens. No new parameters. The prompt comes last in the block's sequence, so
  O, `lock:` and the entries keep E3's positions; with the prompt masked, the block is E3's (a test).
- **Unchanged from E3:** ordinary attention, open-vocabulary cross-entropy, W_f scaled to o's RMS
  (main), fresh heads, the schedule, the scoring set (seed 90123), the 24-mapping sweep, the swap test
  with exact donors (the prompt doesn't depend on the key), the checks (steps 10, 25, 50, 100, every 100
  to 2,000, every 500 after).
- **Runs (6):** main and oracle × seeds 0–2. **The criterion, as E3:** main ≥ 0.90 over the sweep in
  ≥ 2 of 3, read only if the oracle reaches ≥ 0.98 in 3 of 3.
- **Added measurements** (every check and the end): layer 1's mass on O, on the lock and on the prompt;
  layer 2's on the lock's correct e, on the other lock tokens, on the prompt and on the exits' own
  tokens in the prompt (the correct exit's and the other three's); the feedback head's mass on the keyed
  step (main), by key, to test the guess for E3 main s0 (the head finds the keyed step only for some
  keys); the prompt's summed term in the decomposition.
- **Predictions, set before results:**
  1. the oracle passes 3 of 3;
  2. main passes in ≥ 2 of 3;
  3. in every passing seed, the first check at ≥ 0.98 comes later than E3's (same arm and seed;
     dilution: O starts at about 1/509 of layer 1);
  4. passing seeds use retrieval from the lock: correct exit z ≥ 3, full-vocabulary top-1 ≥ 0.5,
     layer 2's mass mostly on the lock's correct e (≥ 0.5, and above its mass on the exits' tokens in
     the prompt); the layer-1 swap followed ≥ 0.9; the layer-2 swap unchanged ≥ 0.9.
- **The fallback, set now:** if main fails while the oracle passes, read layer 1's mass on O over
  training first, then rerun main with QK-norm (τ = 5).

```bash
for s in 0 1 2; do
    for arm in main oracle; do
        sbatch -p "${PART:-l40s}" -J extrap_blrE4_${arm}_s$s --time=02:00:00 slurm/extrap.sbatch lock_open \
            --layers 2 --context full --early_checks 10,25,50 --arm $arm --walker checkpoints/extrap/blrA_s$s \
            --seed $s --run_name blrE4_${arm}_s$s
    done
done
python -m looped_lm.extrap.lock_open --report checkpoints/extrap/blrE4_* \
    --baseline checkpoints/extrap/blrE3_main_s* checkpoints/extrap/blrE3_oracle_s* \
    --checks checkpoints/extrap/blrE4_main_s0
```

`--report` skips result files of another kind (such as `blrE3_keys`, which `blrE3_*` also matches).

### Result (the precondition fails: the oracle 1 of 3; main not read, at chance in 3 of 3)

As produced (`--report` with the E3 baseline, and the check timelines; split eval seed 90123, 2,000
per w):

| run | open-vocab accuracy over the sweep | z correct / z wrong exits | layer 1: O / lock / prompt | layer 2: lock's correct e / other lock e / prompt (its exit tokens) | layer-1 swap followed / layer-2 swap unchanged | probes at the end: o′ / f / x₁ | first check ≥ 0.98 (E4 vs E3) |
|---|---|---|---|---|---|---|---|
| main s0 | 0.240 | 3.66 / 3.65 | 0.000 / 0.945 / 0.055 | 0.235 / 0.703 / 0.062 (0.000) | 0.249 / 1.000 | 0.274 / 0.248 / 0.241 | none |
| main s1 | 0.242 | 3.57 / 3.53 | 0.000 / 0.860 / 0.140 | 0.250 / 0.750 / 0.000 (0.000) | 0.247 / 1.000 | 0.244 / 0.236 / 0.249 | none |
| main s2 | 0.239 | 3.45 / 3.41 | 0.000 / 1.000 / 0.000 | 0.223 / 0.670 / 0.076 (0.001) | 0.235 / 1.000 | 0.273 / 0.451 / 0.264 | none |
| oracle s0 | 0.245 | 3.68 / 3.64 | 0.000 / 0.924 / 0.076 | 0.251 / 0.749 / 0.000 (0.000) | 0.247 / 1.000 | 1.000 / – / 0.247 | none |
| oracle s1 | 0.499 | 4.33 / 2.58 | 0.143 / 0.679 / 0.178 | 0.412 / 0.342 / 0.229 (0.002) | 0.493 / 0.978 | 1.000 / – / 0.498 | none |
| oracle s2 | **1.000** | 6.09 / 0.00 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 (0.000) | 1.000 / 1.000 | 1.000 / – / 1.000 | 1,700 vs 200 |

- **By the rule: the precondition fails.** The oracle passes 1 of 3 (s2), so main isn't read. Main is at
  chance in 3 of 3 (0.239–0.242 over the sweep). The walks were fine (visit rate 0.996–0.998). The
  fallback (QK-norm for main) was set for main failing while the oracle passes, so it isn't triggered.
- **The predictions:**
  1. the oracle passes 3 of 3: not met (1 of 3);
  2. main passes in ≥ 2 of 3: not read (main 0 of 3);
  3. the first check at ≥ 0.98 later than E3's: met only in oracle s2, the one passing run (1,700 vs 200);
  4. retrieval from the lock and the swap lines: met only in oracle s2 (correct exit z 6.09,
     full-vocabulary top-1 1.000; layer 2 1.000 on the lock's correct e, 0.000 on the prompt; the
     layer-1 swap followed in 1.000, the layer-2 swap unchanged in 1.000).
- **The course:**
  - Steps 10–50: layer 1 is near uniform, about 0.97 on the prompt and 0.002 on O (about 1/509). The
    key is weak in x₁: its probe at step 10 is 0.36–0.54 in main and 0.90–0.97 in the oracles (E3:
    0.975–1.000).
  - By step 200: layer 1 is on the lock in five runs (0.93–1.00), on the prompt in oracle s2 (1.000);
    O gets 0.000 in all six, and the probe on x₁ is at chance (0.23–0.27).
  - Then layer 2 spreads over the lock's four e tokens, about 1/4 on the correct one (0.22–0.25 at the
    end, 0.67–0.75 on the others). The exit mass grows to 0.58–0.68 and the loss falls to 2.4–3.0, while
    accuracy stays at about 0.25. The prompt's exit tokens get at most 0.002.
  - Oracle s2: layer 1 sat on the prompt (0.75–1.00) from step 200 to 1,500. Between steps 1,600 and
    1,700 it escaped (O 0.391, accuracy 0.999 at 1,700; O 0.994 at 2,000).
  - Oracle s1: at chance through step 9,000; at step 9,500 accuracy 0.497, layer 1 0.128 on O.
  - Oracle s0 never left chance. The oracles' probe on o′ is 1.000 throughout.
- **Main loses the key upstream.** The feedback head's mass on the keyed step falls to 0.00 for every
  key: from step 200 in s1, from step 300 in s2, from step 2,500 in s0. The probes on o′ and f fall to
  chance with it (s1 0.24 / 0.24 at step 200, s2 0.26 / 0.24 at step 300, s0 0.25 / 0.25 at step 2,500;
  s2's f 0.451 at the end).
- **Main s0's interlude (steps 800–2,000):** accuracy 0.46–0.50; layer 1 0.17–0.23 on O; the probes on
  o′, f and x₁ about 0.50 (o′ 0.50–0.53 and f 0.50–0.53 from step 900; 0.70 and 0.74 at step 800). The
  feedback head attends to the keyed step for K1 only: 0.77–1.00 for K1, 0.00–0.12 for K2–K4. One key
  of four retained gives 0.25 · 1 + 0.75 · 1/3 = 0.50. By step 2,500 it is back at chance: layer 1
  0.000 on O, the head's keyed mass 0.00 for every key.
- **Untested:**
  - the shortcut is the plateau: with O at about 1/509, layer 1's early gradient favours the lock, and
    copying the four lock exits without the key takes the loss from 7.6 to about 2.5–3. Once layer 1
    ignores O, almost no gradient reaches o′. In main the feedback head then drops the keyed step and
    the key leaves o′ and f, which makes the plateau permanent; the oracle's o′ keeps the key by
    construction, so it can still escape, late and only sometimes (s2 at step 1,700, s1 starting at
    9,500);
  - the full context brings back the candidates-without-the-key minimum that E2's open objective had
    removed;
  - main s0's interlude shows the feedback head finding the keyed step for one key only, with accuracy
    at the 3 + 1 value. It is a different run from E3 main s0, so it shows the mechanism exists, not that
    it is E3 s0's.

### Diagnosis: context expansion and the gradient split (no new training)

Set in `docs/Bounded_Latent_Reasoning_plan.md` (stage E4's diagnosis). Two measurements before any new
training.

1. **Context expansion (`lock_expand.py`, no training).** The passing E3 checkpoints (main s1 and s2,
   oracles s0–s2), loaded unchanged into the full-context block. Both layers attend to O, the lock
   and a nested random subset of the prompt's positions (per sample, the first k of a permutation drawn
   once), k = 0, 16, 64, 256, 495; k = 0 is E3's computation and reproduces its recorded score. On the
   scoring set (seed 90123), per size: open-vocabulary accuracy over the sweep, layer 1's mass on O, on
   the lock and on the prompt, layer 2's on the prompt, and the layer-1 / layer-2 swaps with E3's exact
   donors.
   - **The reading, set before results:** an established reader handles the distractors if, at 495,
     accuracy is ≥ 0.90 and the layer-1 swap is followed in ≥ 0.9.
2. **The gradient split (`lock_split.py`).** E4's and E3's oracles (seeds 0–2) rerun from their own
   configs for the first 200 steps (in `OUT/runs/`, the regular checks off). After steps 10, 25, 50, 100
   and 200, on the checks' set (seed 12345, 1,000 per w), the loss is split into A = −log P(any exit)
   and B = −log P(correct exit | any exit). Per sample, each term's gradient on layer 1's attention
   logit for O (positive: descent lowers O's score): its batch mean, std and share above 0; with layer
   1's mass on O and on the lock, and the mass on O the original run logged at the same check (a
   reproduction check).
   - **The reading, set before results:** the competition hypothesis is supported if, in E4, A's
     gradient lowers O's score (a positive batch mean) and outweighs B's (a larger batch mean in size)
     at each of steps 10, 25, 50 and 100, while in E3 B's is the larger at each of them; in 3 of 3 runs
     of each stage.

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrE4_expand --time=01:00:00 slurm/extrap.sbatch lock_expand \
    --runs checkpoints/extrap/blrE3_main_s1 checkpoints/extrap/blrE3_main_s2 checkpoints/extrap/blrE3_oracle_s0 \
    checkpoints/extrap/blrE3_oracle_s1 checkpoints/extrap/blrE3_oracle_s2 --out checkpoints/extrap/blrE4_expand
sbatch -p "${PART:-l40s}" -J extrap_blrE4_split --time=01:00:00 slurm/extrap.sbatch lock_split \
    --runs checkpoints/extrap/blrE4_oracle_s0 checkpoints/extrap/blrE4_oracle_s1 checkpoints/extrap/blrE4_oracle_s2 \
    checkpoints/extrap/blrE3_oracle_s0 checkpoints/extrap/blrE3_oracle_s1 checkpoints/extrap/blrE3_oracle_s2 \
    --out checkpoints/extrap/blrE4_split
python -m looped_lm.extrap.lock_expand --report checkpoints/extrap/blrE4_expand
python -m looped_lm.extrap.lock_split --report checkpoints/extrap/blrE4_split
```

### Result: the diagnosis (expansion: 0 of 5 handle the distractors; the split: the competition hypothesis not supported)

**1. Context expansion,** as produced (`lock_expand --report`; split eval seed 90123, 2,000 per w, over
the labelled samples; the subsets nested, seed 777):

| run | prompt positions | over the sweep (open) | layer 1 on O / lock / prompt | layer 2 on the prompt | layer-1 swap: follows / unchanged | layer-2 swap: follows / unchanged |
|---|---|---|---|---|---|---|
| main s1 | 0 | 1.000 | 0.989 / 0.011 / 0.000 | 0.000 | 0.998 / 0.000 | 0.000 / 0.999 |
| main s1 | 16 | 0.388 | 0.936 / 0.009 / 0.055 | 0.637 | 0.385 / 0.023 | 0.003 / 1.000 |
| main s1 | 64 | 0.155 | 0.843 / 0.006 / 0.151 | 0.871 | 0.156 / 0.015 | 0.002 / 1.000 |
| main s1 | 256 | 0.013 | 0.703 / 0.003 / 0.295 | 0.991 | 0.012 / 0.007 | 0.001 / 1.000 |
| main s1 | 495 | 0.002 | 0.619 / 0.002 / 0.380 | 0.999 | 0.003 / 0.006 | 0.001 / 1.000 |
| main s2 | 0 | 1.000 | 0.750 / 0.250 / 0.000 | 0.000 | 1.000 / 0.000 | 0.000 / 1.000 |
| main s2 | 16 | 0.941 | 0.750 / 0.173 / 0.077 | 0.051 | 0.937 / 0.009 | 0.005 / 1.000 |
| main s2 | 64 | 0.803 | 0.749 / 0.063 / 0.188 | 0.197 | 0.801 / 0.016 | 0.008 / 1.000 |
| main s2 | 256 | 0.553 | 0.747 / 0.005 / 0.249 | 0.472 | 0.548 / 0.013 | 0.005 / 1.000 |
| main s2 | 495 | 0.407 | 0.743 / 0.001 / 0.256 | 0.621 | 0.409 / 0.011 | 0.004 / 1.000 |
| oracle s0 | 0 | 1.000 | 0.971 / 0.029 / 0.000 | 0.000 | 1.000 / 0.000 | 0.000 / 1.000 |
| oracle s0 | 16 | 0.224 | 0.927 / 0.028 / 0.045 | 0.821 | 0.223 / 0.063 | 0.005 / 1.000 |
| oracle s0 | 64 | 0.008 | 0.814 / 0.023 / 0.163 | 0.995 | 0.008 / 0.041 | 0.004 / 1.000 |
| oracle s0 | 256 | 0.002 | 0.533 / 0.013 / 0.453 | 1.000 | 0.001 / 0.045 | 0.002 / 1.000 |
| oracle s0 | 495 | 0.001 | 0.353 / 0.008 / 0.640 | 1.000 | 0.001 / 0.067 | 0.001 / 1.000 |
| oracle s1 | 0 | 1.000 | 1.000 / 0.000 / 0.000 | 0.000 | 1.000 / 0.000 | 0.000 / 1.000 |
| oracle s1 | 16 | 0.494 | 0.986 / 0.000 / 0.014 | 0.535 | 0.491 / 0.012 | 0.004 / 1.000 |
| oracle s1 | 64 | 0.259 | 0.942 / 0.000 / 0.058 | 0.759 | 0.257 / 0.019 | 0.009 / 1.000 |
| oracle s1 | 256 | 0.082 | 0.778 / 0.000 / 0.222 | 0.899 | 0.079 / 0.028 | 0.018 / 1.000 |
| oracle s1 | 495 | 0.043 | 0.580 / 0.000 / 0.420 | 0.921 | 0.041 / 0.033 | 0.024 / 1.000 |
| oracle s2 | 0 | 1.000 | 1.000 / 0.000 / 0.000 | 0.000 | 1.000 / 0.000 | 0.000 / 1.000 |
| oracle s2 | 16 | 0.480 | 0.972 / 0.000 / 0.028 | 0.586 | 0.477 / 0.018 | 0.003 / 1.000 |
| oracle s2 | 64 | 0.114 | 0.909 / 0.000 / 0.091 | 0.910 | 0.117 / 0.020 | 0.004 / 1.000 |
| oracle s2 | 256 | 0.007 | 0.764 / 0.000 / 0.236 | 0.994 | 0.006 / 0.006 | 0.004 / 1.000 |
| oracle s2 | 495 | 0.003 | 0.660 / 0.000 / 0.340 | 0.998 | 0.002 / 0.005 | 0.001 / 1.000 |

- **By the rule: 0 of 5 handle the distractors.** At 495, accuracy is 0.001–0.043 in four runs and
  0.407 in main s2; the layer-1 swap is followed in 0.001–0.409.
- **k = 0 reproduces E3:** accuracy 1.000 in all five, and layer 1's mass on O and both swaps equal
  E3's recorded values.
- **Accuracy falls at every size, already at 16** (0.224–0.494 in four runs, 0.941 in main s2).
- **Layer 1 stays mostly on O:** 0.58–0.74 at 495 in four runs, 0.353 in oracle s0 (0.640 on the
  prompt). The lock's share goes to the prompt (≤ 0.008 at 495).
- **Layer 2 goes to the prompt:** 0.92–1.000 at 495 in four runs (0.54–0.82 already at 16), 0.621 in
  main s2.
- **The swaps:**
  - the layer-1 swap is followed about as often as the decision is correct (within 0.005 at every
    size);
  - it leaves the recipient's decision unchanged in at most 0.067. So a donor's o′ in layer 1 still
    changes almost every decision, but changes it to the donor's exit only about as often as the
    decision is correct;
  - a donor's o′ in layer 2 changes nothing: unchanged in ≥ 0.999 at every size.
- **Main s2 degrades least:**
  - with E3's 0.75 / 0.25 split on O and `lock:`, layer 1's mass on O holds at 0.743–0.750 at every
    size, and the quarter on `lock:` moves to the prompt (0.256 at 495);
  - layer 2's mass on the prompt rises more slowly (0.051 at 16, 0.621 at 495).
- **Untested:** the readings below are mine.
  - In these readers the distractors act at layer 2, not by moving layer 1 off O: layer 2 reads the
    prompt instead of the lock's e. Which prompt positions it reads isn't measured;
  - main s2's slower decline may come from its layer-1 split: a quarter of its samples (one key) read
    only `lock:` in E3.

**2. The gradient split,** as produced (`lock_split --report`; split eval seed 12345, 1,000 per w,
4,000 samples; d/dz_O > 0 means descent lowers O's score in layer 1):

| run | step | A | B | dA/dz_O: mean (std; share > 0) | dB/dz_O: mean (std; share > 0) | layer 1 on O / lock / prompt | on O, the original run | condition |
|---|---|---|---|---|---|---|---|---|
| E4 oracle s0 | 10 | 6.239 | 1.387 | −5.21e-07 (3.67e-05; 0.489) | +3.65e-07 (6.34e-05; 0.499) | 0.0020 / 0.025 / 0.973 | 0.0020 | not met |
| E4 oracle s0 | 25 | 6.238 | 1.387 | −4.53e-07 (3.51e-05; 0.487) | +1.97e-07 (6.05e-05; 0.498) | 0.0020 / 0.024 / 0.974 | 0.0020 | not met |
| E4 oracle s0 | 50 | 6.239 | 1.387 | −1.76e-07 (2.79e-05; 0.494) | +2.88e-07 (4.77e-05; 0.497) | 0.0020 / 0.019 / 0.979 | 0.0020 | not met |
| E4 oracle s0 | 100 | 6.239 | 1.388 | −1.50e-07 (1.68e-05; 0.490) | +1.60e-07 (2.91e-05; 0.502) | 0.0018 / 0.026 / 0.972 | 0.0018 | not met |
| E4 oracle s0 | 200 | 6.171 | 1.391 | −1.81e-26 (8.21e-25; 0.368) | −2.58e-26 (3.55e-24; 0.500) | 0.0000 / 0.935 / 0.065 | 0.0000 | – |
| E4 oracle s1 | 10 | 6.239 | 1.386 | −4.48e-07 (2.56e-05; 0.491) | −5.05e-08 (4.46e-05; 0.505) | 0.0017 / 0.026 / 0.973 | 0.0017 | not met |
| E4 oracle s1 | 25 | 6.238 | 1.387 | −4.41e-07 (2.41e-05; 0.493) | −1.27e-07 (4.19e-05; 0.507) | 0.0016 / 0.026 / 0.973 | 0.0016 | not met |
| E4 oracle s1 | 50 | 6.239 | 1.388 | −3.57e-07 (1.92e-05; 0.490) | −1.07e-07 (3.34e-05; 0.506) | 0.0015 / 0.030 / 0.969 | 0.0015 | not met |
| E4 oracle s1 | 100 | 6.239 | 1.388 | −4.40e-08 (3.64e-06; 0.490) | +1.95e-08 (6.41e-06; 0.513) | 0.0004 / 0.042 / 0.958 | 0.0004 | not met |
| E4 oracle s1 | 200 | 6.108 | 1.407 | +5.99e-06 (2.68e-04; 0.640) | −1.16e-06 (1.67e-04; 0.490) | 0.0003 / 0.980 / 0.019 | 0.0003 | – |
| E4 oracle s2 | 10 | 6.238 | 1.387 | +3.50e-08 (4.40e-05; 0.487) | −1.46e-06 (7.82e-05; 0.498) | 0.0019 / 0.022 / 0.976 | 0.0019 | not met |
| E4 oracle s2 | 25 | 6.238 | 1.387 | +2.34e-08 (4.26e-05; 0.486) | −1.55e-06 (7.57e-05; 0.496) | 0.0018 / 0.021 / 0.977 | 0.0018 | not met |
| E4 oracle s2 | 50 | 6.238 | 1.387 | +2.35e-07 (3.12e-05; 0.492) | −8.77e-07 (5.56e-05; 0.497) | 0.0018 / 0.028 / 0.970 | 0.0018 | not met |
| E4 oracle s2 | 100 | 6.238 | 1.387 | −7.38e-08 (5.13e-06; 0.503) | +7.50e-08 (9.33e-06; 0.509) | 0.0001 / 0.011 / 0.989 | 0.0001 | not met |
| E4 oracle s2 | 200 | 6.238 | 1.387 | −2.40e-18 (1.12e-16; 0.508) | +7.13e-18 (4.15e-16; 0.504) | 0.0000 / 0.000 / 1.000 | 0.0000 | – |
| E3 oracle s0 | 10 | 6.238 | 1.387 | −6.80e-06 (1.04e-03; 0.489) | +1.27e-05 (1.80e-03; 0.498) | 0.0736 / 0.926 / 0.000 | 0.0736 | met |
| E3 oracle s0 | 25 | 6.237 | 1.387 | +1.32e-05 (8.99e-04; 0.501) | +4.37e-06 (1.54e-03; 0.496) | 0.0639 / 0.936 / 0.000 | 0.0639 | not met |
| E3 oracle s0 | 50 | 6.229 | 1.387 | +2.91e-05 (4.63e-04; 0.515) | −2.47e-05 (7.98e-04; 0.482) | 0.0321 / 0.968 / 0.000 | 0.0321 | not met |
| E3 oracle s0 | 100 | 6.117 | 1.261 | +2.16e-02 (1.25e-02; 0.995) | −2.02e-02 (2.11e-02; 0.131) | 0.2434 / 0.757 / 0.000 | 0.2447 | not met |
| E3 oracle s0 | 200 | 5.228 | 0.320 | +3.99e-03 (7.88e-03; 0.752) | −4.74e-03 (8.65e-03; 0.196) | 0.1252 / 0.875 / 0.000 | 0.1260 | – |
| E3 oracle s1 | 10 | 6.238 | 1.386 | −1.37e-05 (8.86e-04; 0.495) | −4.58e-07 (1.54e-03; 0.505) | 0.0588 / 0.941 / 0.000 | 0.0588 | not met |
| E3 oracle s1 | 25 | 6.237 | 1.386 | −3.91e-06 (9.34e-04; 0.502) | +1.23e-07 (1.63e-03; 0.508) | 0.0643 / 0.936 / 0.000 | 0.0643 | not met |
| E3 oracle s1 | 50 | 6.211 | 1.387 | +4.26e-04 (1.49e-03; 0.616) | −2.46e-04 (2.63e-03; 0.476) | 0.0740 / 0.926 / 0.000 | 0.0740 | not met |
| E3 oracle s1 | 100 | 6.075 | 1.064 | +9.33e-03 (1.07e-02; 0.905) | −8.77e-03 (1.78e-02; 0.224) | 0.2054 / 0.795 / 0.000 | 0.2054 | not met |
| E3 oracle s1 | 200 | 5.099 | 0.282 | +7.35e-03 (4.80e-02; 0.844) | −2.16e-02 (1.15e-01; 0.398) | 0.0885 / 0.912 / 0.000 | 0.0885 | – |
| E3 oracle s2 | 10 | 6.238 | 1.387 | −1.02e-07 (9.73e-04; 0.493) | −2.99e-05 (1.73e-03; 0.501) | 0.0732 / 0.927 / 0.000 | 0.0732 | met |
| E3 oracle s2 | 25 | 6.237 | 1.386 | +1.64e-05 (9.34e-04; 0.499) | −2.68e-05 (1.66e-03; 0.500) | 0.0730 / 0.927 / 0.000 | 0.0730 | met |
| E3 oracle s2 | 50 | 6.226 | 1.387 | +2.15e-04 (9.57e-04; 0.604) | −8.35e-05 (1.66e-03; 0.489) | 0.0491 / 0.951 / 0.000 | 0.0491 | not met |
| E3 oracle s2 | 100 | 6.086 | 1.267 | +3.27e-02 (1.52e-02; 0.991) | −3.19e-02 (3.68e-02; 0.178) | 0.2198 / 0.780 / 0.000 | 0.2198 | not met |
| E3 oracle s2 | 200 | 5.132 | 0.284 | +1.57e-03 (4.36e-03; 0.656) | −2.10e-03 (5.02e-03; 0.279) | 0.0503 / 0.950 / 0.000 | 0.0503 | – |

- **By the rule: the competition hypothesis is not supported.** The E4 condition holds at no step in
  any run. The E3 condition holds in none either: it is met only at step 10 in s0 and at steps 10–25 in
  s2.
- **The reproduction check holds:** each rerun's layer-1 mass on O equals the original's at every step
  to 4 decimals, except E3 oracle s0 at steps 100 and 200 (0.2434 vs 0.2447, 0.1252 vs 0.1260).
- **E4, steps 10–100: no gradient on O's score in either direction.**
  - The loss hasn't moved: A = 6.238 (ln 512) and B = 1.387 (ln 4), which is uniform over the 2,048
    names.
  - Layer 1 is near uniform at step 10 (O 0.0017–0.0020, the prompt 0.973–0.976). By step 100, O is
    at 0.0001–0.0018.
  - Every mean gradient is within 1.3 standard errors of 0 (std/√4,000), with the share above 0 at
    0.486–0.513.
  - The spread is 22–35 times smaller than E3's for the same seed (std 2.6–7.8e-05 vs 0.89–1.80e-03
    at step 10). Layer 1's mass on O is 35–39 times smaller (0.0017–0.0020 vs 0.059–0.074).
- **E4, by step 200:** layer 1 is on the lock in s0 and s1 (0.935, 0.980) and on the prompt in s2
  (1.000), with 0.0000–0.0003 on O. A has started to fall in s0 and s1 (6.171, 6.108); s2's loss
  hasn't moved.
- **E3: the competition is there, but A wins, not B.**
  - Steps 10–25: the means are within 1.1 standard errors of 0.
  - Steps 50–100: A's gradient lowers O's score (positive, 4–136 standard errors) and B's raises it
    (negative, 2–61 standard errors) in all three runs. At step 100 they are nearly equal in size, and A
    is the larger by 2–7% in all three (2.16e-02 vs 2.02e-02; 9.33e-03 vs 8.77e-03; 3.27e-02 vs
    3.19e-02). Per sample, A's is positive in 0.905–0.995 and B's in 0.131–0.224.
  - Step 200: B's is the larger in all three. Layer 1's mass on O went from 0.03–0.07 at step 50 to
    0.21–0.24 at step 100 and back to 0.05–0.13 at step 200.
- **Against my E4 reading:** it said "layer 1's early gradient favours the lock". On O, there is no
  early gradient at all: none is measurable through step 100, and layer 1 leaves O between steps 100
  and 200. The gradient on the lock's scores wasn't measured.
- **Untested:** my reading is that E4's early phase is a flat start rather than a competition. With
  layer 1 near uniform over 509 positions, the softmax's derivative scales with O's mass, so the
  gradient on O's score starts about 35 times weaker than in E3, where the loss starts to fall at step
  50. In E3 both terms act on O, in opposite directions.

## Bounded latent reasoning, stage E5: a faded head start on O (the precondition fails: the oracle 0 of 3; main not read; the E line stops)

E4 with one change, set in `docs/Bounded_Latent_Reasoning_plan.md` (stage E5), from
`docs/Stage_E4_discussion.md`. The diagnosis found a flat start: the gradient reaching O's score
scales with the attention O already has, about 1/509 in E4. E5 gives layer 1 E3's starting share on O,
then takes it away.

- **The change:** during training, layer 1's attention logit for O gets ln(508/13) ≈ 3.67 added before
  the softmax (`--head_start 1`). With equal logits elsewhere, O then holds 1/14 of the 509 positions,
  E3's initial share. The full value through step 500, fading linearly to 0 at step 1,000, 0 after. No
  new parameters; both arms. Layer 2 and the one-layer block are untouched (tests).
- **Unchanged from E4:** everything else: the seeds, the schedule, the loss, fresh heads, the checks,
  the scoring set (seed 90123) and the 24-mapping sweep, scored with the head start removed (0 by then).
- **Runs (6):** main and oracle × seeds 0–2. **The criterion, as E4:** main ≥ 0.90 over the sweep in
  ≥ 2 of 3, read only if the oracle reaches ≥ 0.98 in 3 of 3.
- **Predictions, set before results:**
  1. the oracle passes 3 of 3;
  2. main passes in ≥ 2 of 3;
  3. in passing runs, at the end: layer 1's mass on O ≥ 0.5; layer 2's on the lock's correct e ≥ 0.9;
     the layer-1 swap followed ≥ 0.9 and the layer-2 swap unchanged ≥ 0.9, as in E3.
- **The added measurement:** a check at step 0, and every check from step 0 through 1,000 scored twice,
  with the head start at its current value and with it removed. Side by side (`--checks`): accuracy on
  visited samples (the drawn mapping, open vocabulary), layer 1's mass on O, and the probe for K on x₁.
  From step 1,000 on the head start is 0, so one scoring.
- **Readings, set before results** (accuracy on visited samples at the checks, the line 0.5 inclusive):
  - **both rise:** without the head start ≥ 0.5 at a check by step 500;
  - **dependent:** with it ≥ 0.5 by step 500, without it below at every check to step 500. The head
    start is 0 at step 1,000, so the two scorings coincide there: the gap closes (the support worked,
    later) if accuracy at step 1,000 is ≥ 0.5, otherwise the reader stayed dependent;
  - **neither:** with the head start below 0.5 at every check through step 1,000. A dilute start
    doesn't explain the failure on its own;
  - otherwise (with the head start first at 0.5 between steps 500 and 1,000): none of the three.
- **If the oracle fails,** the E line stops here; the question moves to a pretrained model.

```bash
for s in 0 1 2; do
    for arm in main oracle; do
        sbatch -p "${PART:-l40s}" -J extrap_blrE5_${arm}_s$s --time=02:00:00 slurm/extrap.sbatch lock_open \
            --layers 2 --context full --early_checks 10,25,50 --head_start 1 --arm $arm \
            --walker checkpoints/extrap/blrA_s$s --seed $s --run_name blrE5_${arm}_s$s
    done
done
python -m looped_lm.extrap.lock_open --report checkpoints/extrap/blrE5_main_s* checkpoints/extrap/blrE5_oracle_s* \
    --checks checkpoints/extrap/blrE5_main_s* checkpoints/extrap/blrE5_oracle_s*
```

### Result (the precondition fails: the oracle 0 of 3; main not read; the E line stops)

As produced (`--report` and `--checks`; split eval seed 90123, 2,000 per w):

| run | open-vocab accuracy over the sweep | z correct / z wrong exits | full-vocab top-1 | layer 1 on O / lock / prompt | layer 2 on the correct e / the prompt / O | layer-1 swap: follows / unchanged | layer-2 swap: follows / unchanged | first check ≥ 0.98 | probes at the end: o′ / f / x₁ | the head start's reading |
|---|---|---|---|---|---|---|---|---|---|---|
| main s0 | **1.000** | 6.99 / −0.00 | 1.000 | 0.749 / 0.251 / 0.000 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 | 0.000 / 1.000 | 1,700 | 1.000 / 1.000 / 1.000 | neither |
| main s1 | **1.000** | 6.33 / 0.22 | 1.000 | 0.496 / 0.443 / 0.061 | 0.750 / 0.001 / 0.249 | 0.663 / 0.165 | 0.165 / 0.656 | 6,500 | 1.000 / 1.000 / 0.760 | neither |
| main s2 | **0.497** (fail) | 4.16 / 2.65 | 0.497 | 0.000 / 0.999 / 0.001 | 0.216 / 0.078 / 0.243 | 0.167 / 1.000 | 0.496 / 0.504 | none | 0.514 / 0.518 / 0.269 | neither |
| oracle s0 | **0.245** (fail) | 3.64 / 3.61 | 0.245 | 0.000 / 1.000 / 0.000 | 0.227 / 0.091 / 0.000 | 0.245 / 1.000 | 0.245 / 1.000 | none | 1.000 / – / 0.256 | neither |
| oracle s1 | **0.239** (fail) | 3.57 / 3.55 | 0.239 | 0.001 / 0.757 / 0.242 | 0.196 / 0.208 / 0.001 | 0.236 / 0.997 | 0.235 / 0.999 | none | 1.000 / – / 0.264 | neither |
| oracle s2 | **0.495** (fail) | 4.13 / 2.34 | 0.495 | 0.176 / 0.756 / 0.069 | 0.500 / 0.000 / 0.000 | 0.502 / 0.497 | 0.165 / 1.000 | none | 1.000 / – / 0.496 | neither |

- **By the rule: the precondition fails.** The oracle passes 0 of 3 (0.245, 0.239, 0.495), so main
  isn't read, although it passes 2 of 3 (s0 and s1, 1.000; s2 0.497). The walks were fine (visit
  rate 0.996–0.998). By the rule set before results, the E line stops here: a fresh reader didn't learn
  to use the revised state in the full context, even with a head start.
- **The predictions:**
  1. the oracle passes 3 of 3: not met (0 of 3);
  2. main passes in ≥ 2 of 3: not read (main 2 of 3);
  3. over the two passing runs, at the end: all four lines met in main s0 (layer 1 0.749 on O, layer 2
     1.000 on the lock's correct e, the layer-1 swap followed 1.000, the layer-2 swap unchanged 1.000).
     None met in main s1 (layer 1 0.496 on O; layer 2 0.750 on the correct e and 0.249 on O; the swaps
     0.663 and 0.656).
- **The head start's readings: neither, in 6 of 6.** With the head start, accuracy stays below 0.5 at
  every check through step 1,000 (at most 0.493). A dilute start doesn't explain the failure on its own.

The checks through step 1,000, side by side (split eval seed 12345, 1,000 per w; at step 1,000 the head
start is 0, one scoring):

**accuracy on visited samples (open vocabulary, the drawn mapping), with / without the head start:**

| step | head start | main s0 | main s1 | main s2 | oracle s0 | oracle s1 | oracle s2 |
|---|---|---|---|---|---|---|---|
| 0 | 3.67 | 0.001 / 0.002 | 0.001 / 0.000 | 0.001 / 0.001 | 0.001 / 0.001 | 0.000 / 0.001 | 0.001 / 0.001 |
| 10 | 3.67 | 0.001 / 0.001 | 0.001 / 0.001 | 0.001 / 0.001 | 0.001 / 0.000 | 0.001 / 0.001 | 0.001 / 0.001 |
| 25 | 3.67 | 0.000 / 0.001 | 0.001 / 0.001 | 0.001 / 0.001 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| 50 | 3.67 | 0.001 / 0.001 | 0.000 / 0.000 | 0.000 / 0.000 | 0.001 / 0.001 | 0.000 / 0.000 | 0.001 / 0.001 |
| 100 | 3.67 | 0.001 / 0.001 | 0.000 / 0.000 | 0.001 / 0.000 | 0.000 / 0.000 | 0.000 / 0.001 | 0.001 / 0.001 |
| 200 | 3.67 | 0.189 / 0.189 | 0.247 / 0.247 | 0.214 / 0.214 | 0.209 / 0.209 | 0.112 / 0.112 | 0.001 / 0.001 |
| 300 | 3.67 | 0.175 / 0.175 | 0.228 / 0.228 | 0.288 / 0.288 | 0.243 / 0.243 | 0.240 / 0.240 | 0.244 / 0.244 |
| 400 | 3.67 | 0.197 / 0.197 | 0.215 / 0.215 | 0.443 / 0.443 | 0.189 / 0.189 | 0.199 / 0.202 | 0.248 / 0.248 |
| 500 | 3.67 | 0.211 / 0.211 | 0.220 / 0.220 | 0.466 / 0.466 | 0.183 / 0.183 | 0.230 / 0.231 | 0.248 / 0.245 |
| 600 | 2.93 | 0.225 / 0.225 | 0.233 / 0.233 | 0.480 / 0.480 | 0.211 / 0.211 | 0.238 / 0.238 | 0.480 / 0.460 |
| 700 | 2.20 | 0.229 / 0.229 | 0.230 / 0.230 | 0.489 / 0.489 | 0.217 / 0.217 | 0.238 / 0.238 | 0.489 / 0.489 |
| 800 | 1.47 | 0.220 / 0.220 | 0.243 / 0.243 | 0.490 / 0.490 | 0.225 / 0.225 | 0.242 / 0.241 | 0.490 / 0.490 |
| 900 | 0.73 | 0.239 / 0.239 | 0.244 / 0.244 | 0.485 / 0.485 | 0.222 / 0.222 | 0.244 / 0.244 | 0.492 / 0.492 |
| 1,000 | 0.00 | 0.232 | 0.250 | 0.487 | 0.231 | 0.246 | 0.493 |

**layer 1's mass on O, with / without the head start:**

| step | head start | main s0 | main s1 | main s2 | oracle s0 | oracle s1 | oracle s2 |
|---|---|---|---|---|---|---|---|
| 0 | 3.67 | 0.068 / 0.002 | 0.075 / 0.002 | 0.076 / 0.002 | 0.071 / 0.002 | 0.061 / 0.002 | 0.069 / 0.002 |
| 10 | 3.67 | 0.068 / 0.002 | 0.074 / 0.002 | 0.073 / 0.002 | 0.073 / 0.002 | 0.061 / 0.002 | 0.067 / 0.002 |
| 25 | 3.67 | 0.072 / 0.002 | 0.070 / 0.002 | 0.059 / 0.002 | 0.058 / 0.002 | 0.063 / 0.002 | 0.066 / 0.002 |
| 50 | 3.67 | 0.047 / 0.001 | 0.030 / 0.001 | 0.071 / 0.002 | 0.045 / 0.001 | 0.061 / 0.002 | 0.063 / 0.002 |
| 100 | 3.67 | 0.000 / 0.000 | 0.010 / 0.000 | 0.050 / 0.001 | 0.051 / 0.001 | 0.586 / 0.057 | 0.004 / 0.000 |
| 200 | 3.67 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| 300 | 3.67 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| 400 | 3.67 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.014 / 0.000 | 0.080 / 0.002 |
| 500 | 3.67 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.010 / 0.000 | 0.036 / 0.003 |
| 600 | 2.93 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.006 / 0.000 | 0.244 / 0.214 |
| 700 | 2.20 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.002 / 0.000 | 0.245 / 0.228 |
| 800 | 1.47 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.002 / 0.000 | 0.234 / 0.200 |
| 900 | 0.73 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.001 / 0.000 | 0.240 / 0.232 |
| 1,000 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.200 |

**the probe for K on x₁, with / without the head start:**

| step | head start | main s0 | main s1 | main s2 | oracle s0 | oracle s1 | oracle s2 |
|---|---|---|---|---|---|---|---|
| 0 | 3.67 | 0.998 / 0.379 | 0.999 / 0.542 | 0.998 / 0.439 | 1.000 / 0.897 | 1.000 / 0.976 | 1.000 / 0.931 |
| 10 | 3.67 | 0.998 / 0.364 | 0.999 / 0.528 | 0.996 / 0.428 | 1.000 / 0.902 | 1.000 / 0.977 | 1.000 / 0.926 |
| 25 | 3.67 | 0.998 / 0.346 | 0.997 / 0.476 | 0.994 / 0.366 | 1.000 / 0.807 | 1.000 / 0.974 | 1.000 / 0.922 |
| 50 | 3.67 | 0.362 / 0.260 | 0.943 / 0.300 | 0.988 / 0.314 | 1.000 / 0.608 | 1.000 / 0.922 | 1.000 / 0.905 |
| 100 | 3.67 | 0.246 / 0.246 | 0.246 / 0.249 | 0.823 / 0.305 | 1.000 / 0.679 | 1.000 / 1.000 | 0.653 / 0.243 |
| 200 | 3.67 | 0.257 / 0.257 | 0.234 / 0.234 | 0.256 / 0.256 | 0.255 / 0.255 | 0.255 / 0.254 | 0.241 / 0.241 |
| 300 | 3.67 | 0.253 / 0.252 | 0.265 / 0.265 | 0.264 / 0.264 | 0.261 / 0.261 | 0.254 / 0.254 | 0.265 / 0.256 |
| 400 | 3.67 | 0.263 / 0.263 | 0.267 / 0.268 | 0.267 / 0.267 | 0.260 / 0.260 | 0.945 / 0.265 | 1.000 / 0.926 |
| 500 | 3.67 | 0.254 / 0.254 | 0.270 / 0.270 | 0.267 / 0.267 | 0.259 / 0.259 | 0.785 / 0.260 | 0.391 / 0.287 |
| 600 | 2.93 | 0.255 / 0.255 | 0.266 / 0.266 | 0.269 / 0.269 | 0.264 / 0.264 | 0.482 / 0.255 | 0.500 / 0.491 |
| 700 | 2.20 | 0.269 / 0.270 | 0.258 / 0.258 | 0.269 / 0.269 | 0.265 / 0.265 | 0.307 / 0.269 | 0.486 / 0.487 |
| 800 | 1.47 | 0.263 / 0.263 | 0.262 / 0.262 | 0.261 / 0.261 | 0.264 / 0.264 | 0.268 / 0.254 | 0.487 / 0.488 |
| 900 | 0.73 | 0.255 / 0.255 | 0.256 / 0.256 | 0.260 / 0.260 | 0.267 / 0.267 | 0.259 / 0.258 | 0.495 / 0.494 |
| 1,000 | 0.00 | 0.256 | 0.257 | 0.268 | 0.265 | 0.267 | 0.495 |

- **The head start worked at the start:** at steps 0–25 layer 1 put 0.058–0.076 on O with it (E3's
  oracles at step 10: 0.059–0.074), 0.002 without. The probe for K on x₁ was 0.994–1.000 with it; without it,
  0.35–0.54 in main and 0.81–0.98 in the oracles.
- **Layer 1 left O while the head start was at full value.** By step 200, layer 1's mass on O is 0.000
  in all six runs, with or without the head start. The loss hadn't moved yet: 7.624–7.627 through step
  100 in every run. At step 100 the mass on O was 0.000–0.010 in main s0, s1 and oracle s2, 0.050–0.051
  in main s2 and oracle s0, and 0.586 in oracle s1. From step 200 on, accuracy with and without the head
  start agrees within 0.003, except oracle s2 at step 600 (0.480 / 0.460).
- **Then, as in E4:** layer 1 on the lock (0.88–0.99 at step 200 in five runs; oracle s2 1.000 on the
  prompt), accuracy about 0.2–0.25 (main s2 and oracle s2 below) and the loss falling: the four lock
  exits copied without the key.
- **Main s0 escaped at step 1,500.** The feedback head found the keyed step before it did (K1–K4: 0.06 /
  0.92 / 0.59 / 0.15 at step 1,000, 0.19 / 0.89 / 0.84 / 0.70 at 1,400, 0.99–1.00 at 1,500). The probes
  on o′ and f dipped (o′ 0.30–0.32 at steps 600–900, f 0.36 at 900) and recovered (0.84–0.88 at 1,200–
  1,400). At 1,500 accuracy was 0.755 with layer 1 0.440 on O; at 1,700, 0.999 (O 0.693). It ends with
  E3 main s2's split: 0.755 on O, 0.245 on the lock.
- **Main s1 lost the key and got it back.** From step 200 to 4,000: the feedback head 0.000 on the keyed
  step for every key, the probes on o′ and f at chance (0.25–0.30), accuracy 0.21–0.25. At step 4,500
  the head was back (1.00 / 1.00 / 0.84 / 0.50 by key) with the probes at 0.96–0.97, accuracy 0.751
  and layer 1 0.487 on O; 1.000 from step 6,500. Its reader uses o′ in both layers (layer 2 0.249 on O;
  the layer-1 swap followed 0.663, the layer-2 swap 0.165).
- **Main s2 stops at half:** from step 400, accuracy 0.44–0.50. The feedback head attends to the keyed
  step for K4 only (1.00; K1–K3 0.00 to 0.11), so f and o′ carry "K4 or not" (probes 0.51–0.52):
  0.25 + 0.75 · 1/3 = 0.50, the pattern of E3 main s0 and E4 main s0's interlude. Layer 1 is on the lock
  (0.999); the decision follows o′ through layer 2 (0.243 on O; the layer-2 swap followed 0.496).
- **The oracles:** s0 and s1 at chance throughout (0.11–0.25 at every check from step 200). Oracle s1's layer 1 came
  back to O briefly with the head start (0.014 and 0.010 at steps 400 and 500, the probe on x₁ 0.945
  and 0.785 with it, 0.265 and 0.260 without) and lost it again by step 700 (0.002). Oracle s2 stops at half
  from step 600 (0.480–0.500): layer 1 0.15–0.25 on O, layer 2 0.492 on the correct e, its attention on
  the lock's e tokens one-hot per sample (entropy 0.000) and right in half of them. The oracles' probe
  on o′ stays 1.000.
- **Against my recorded readings:**
  - the diagnosis's "E4's early phase is a flat start": with E3's starting share restored, layer 1 still
    left O in all six runs within 100–200 steps, before the loss moved. The flat start doesn't explain
    the failure on its own (the "neither" reading);
  - E4's "in main the feedback head then drops the keyed step and the key leaves o′ and f, which makes
    the plateau permanent": in main s1 the head dropped the keyed step and the probes fell to chance
    for 3,800 steps, and both came back. Not permanent here.
- **Untested:** my readings are these.
  - What drives layer 1 off O isn't measured. The split measured O's gradient only without the head
    start (E4), where it was too weak to show; with E3's share restored, O's score fell by more than
    the head start within about 100 steps, which fits a force against O that the dilution was hiding;
  - main passing 2 of 3 while every oracle fails fits the feedback head's learned key being easier for
    the block to read than the oracle's rms(o) · unit(K) added to o.
- **The loss split wasn't logged in E5.** The runs logged the total loss, the exits' mass and each
  layer's W_q / W_k gradient norms at the checks, not −log P(any exit) and −log P(correct | any exit)
  or either term's gradient on layer 1's score for O; no new runs. So this reading stays untested: the
  "any exit" term pushes O's score down, because with the lock at 13/509 of layer 1, finding and
  copying the four exits is the first key-free gain.

## Hintable walker, step 1: the pilot with procedural walkers (deterministic: the oracle passes 3 of 3, C1's merge 0 of 3; uniform: 0 of 3)

The question, the criteria and the predictions are in `docs/Hintable_walker_proposal.md` (the
reference for this line). This section records how the pilot is built, the decisions the proposal
leaves open, and the predictions added before results. Code: `hint_data.py` (the episodes),
`hint_pilot.py` (the pieces, training, scoring, the report).

**One episode.**
- **The requirement:** C1's sample exactly (`retention_data.lock_sample`, its own streams), walked by
  the frozen stage A walker `blrA_s` (walk 1 to `⊥`, n_max 10). One of the two types is required;
  its embedding E(type) is added to entry j + 1 if the walk crossed the marked edge, at the entry's
  RMS (C1's `attach_key`, the key E(type) in place of E(e*)). C1's merge (`blrC_c1_main_s`, frozen:
  e_O, u, the feedback head, the gate, W_f) gives o′.
  - **The oracle variant:** o′ = o + rms(o) · unit(E(type)), with o from C1 main's frozen e_O on the
    same requirement prompt, so the two variants differ only in the merge.
  - **C1's readout** (frozen) also scores the two types as candidates on o′: the fraction choosing
    the required one is the direct check of C1's merge on absent names.
- **The tree:** stage C's prompt shape (160 edges, 8 listed targets, "?" at slot 494): X > A, X > B,
  A > A₁, A > A₂, B > B₁, B > B₂, a self-loop on each leaf, the four leaves listed as targets; four
  distractor components of stage A's proposal shape, padding, the filler chain and `⊥ > ⊥`; the
  query "Q: X try A ?" for the first path's child A. Types and leaf status are never in the tokens,
  so one walker pass serves all 16 combinations of a tree.
- **Types:** two distinct node names absent from both graphs (the tree's and the requirement's).
  A fixed set H of 256 names is never drawn as a type in training; the held-out set draws both types
  from H. H's names can still be graph nodes.

**The record** (the stage A walker teacher-forced along X → A → A₁, the hard handoff): iteration 1
(the prompt pass at "?") decodes A, copied from the query; iteration 2 has E(A) as input and decodes
a guess at A's child (a fork the walker never saw); iteration 3 has E(A₁) as input and decodes A₁,
its self-loop, the stop. The record is [h₁, h₂, h₃, outcome]: stop = 3 from the path, not from the
decodes, so every record has the same length. A is identifiable from h₁, A₁ only from h₃.
- **A's type** goes on entry 1, the step that decodes A (C1's convention: the key on the step that
  decodes the marked hop's arrival): h₁ + rms(h₁) · unit(E(type of A)).
- **The outcome entry:** failure, the second merge's own learned embedding (by stage A's rule the walk
  would count as a success, A₁ being a listed target; the experiment supplies failure). Constant,
  because only failures are merged; kept so the record has C1's form.
- **The identity check,** before training and at the score: h₁ decodes A, h₃ decodes A₁; h₂'s mass on
  A₁, on A₂ and elsewhere, reported.

**The procedural walkers.** At a fork: the favorite if it is a child; otherwise any child but the
disfavorite; if both slots name the same node, the disfavorite wins; a name that is no child of the
fork has no effect there.
- **Uniform:** uniform over the eligible children.
- **Deterministic:** the first eligible child in a fixed order: the children ranked by where their
  edge appears in the prompt's edge list, earliest first (the edges are shuffled, so A is uniform
  over X's children). Labels follow the order: A is X's first child, A₁ A's first, B₁ B's first.
- **The first path:** the deterministic walker's by the order; the uniform walker's by a coin at X and
  one at the chosen branch, drawn per tree, the same for all 16 combinations.
- **Retries are exact, not sampled:** one table per walker, P(retry ends at leaf t | favorite,
  disfavorite) over 7 × 7 hint classes and the 4 leaves, the same for every tree.
- **Training data:** the latents (the required type, which type is on A, each branch's working leaf)
  drawn uniformly, failures kept (rejection); on a match the first attempt fails half the time, so a
  third of the failures are matches.

**The second merge** (one per arm and variant; the walker and C1's pieces get no gradient):
- **Two heads:** head i's query fb_q,i([unit(o′); u(failure)]), its keys and values over
  [null_i; RMSNorm(h₁, h₂, h₃); u(failure)]; the null entry a learned key with value 0.
- **Gate:** g = sigmoid(W_g [unit(o′); f₁; f₂] + b_g); o″ = o′ + g ⊙ W_f [f₁; f₂].
- **W_f's initialization:** E's `o_rms`: the N(0, 0.02) draw multiplied by mean rms(o′) / mean
  rms(g · W_f f) on the step-0 batch, so the update starts at about o′'s RMS (the factor and both RMS
  values in config.json); every arm, every arm having the merge.
- **The projections,** one per slot: score(v) = (W_q,s RMSNorm_s(o″)) · (W_k,s E(v)) / √W over the
  2,048 node names (the walker's frozen embeddings) and empty (a learned vector in place of E(v)),
  softmax over 2,049. Each slot collapses to seven classes: A, B, A₁, A₂, B₁, B₂, and empty, which
  also takes X, the distractors' names and every other name that is no child.
- **The objective:** J = log Σ over the 49 pairs (c_f, c_d) of P_f(c_f) P_d(c_d) · (1/|T|) Σ_{t ∈ T}
  P_W(t | c_f, c_d), in log space; −J averaged over the failures. T: main, {A₂} on a match and
  {B₁, B₂} on a mismatch; every control, {A₂, B₁, B₂}.

**Arms:** main; the required type withheld (C1 variant: the requirement record without the key;
oracle variant: o′ = o); the observed type withheld (A's entry without the type); both withheld.
Each with the oracle and with C1's merge, for both walkers: 4 × 2 × 2 × 3 seeds = 48 head sets.
Seed s uses `blrA_s`, `blrC_c1_main_s` and data seed s.
- **One job per (walker, seed),** training its 8 head sets on the same batches: everything up to the
  record and o′ is frozen and shared, so the arms see matched data, at about an eighth of the walker
  passes. Each head set has its own optimizer, gradient clip and subdirectory; the same
  initialization seed.
- **Requirement walks that miss the marked edge** (about 0.3% in C1: no key) stay out of the loss in
  every head set, and are reported separately at the score.
- **C1's settings:** 10,000 steps, batch 128 failures, AdamW at 1e-3, 200 warmup steps, weight decay
  0.1, clip 1.0; checks every 500 steps on 1,000 trees, logged only.

**Scoring** (the final weights; 2,000 held-out trees per seed, all 16 combinations each):
- **Hints:** each slot's argmax over the 2,049 entries, collapsed to its class; the expected success
  under the full softmax (the objective's value) is reported too.
- **Overall:** per tree, (first-attempt successes + the exact retry success on the 12 failures) / 16;
  mean ± SE over trees. Also retries alone and each of the four (required, observed) conditions.
- **The causal check:** A₁ defective. With the requirement graph and the record fixed per tree, a swap
  of o′, of A's type or of both lands on the tree's other three conditions, so a matched group is one
  tree, passing if all four conditions make the acceptable revision (keep: X → A → A₂; revise: X → B →
  B₁ or B₂; whole paths). The deterministic walker gives one path; the uniform walker's condition
  counts as acceptable only if all its path probability is on acceptable paths. No cross-tree donors.
- **Slot ablation:** each slot set to empty at inference; overall.
- **The learned policy:** the argmax hint pairs per condition (7 × 7 counts), matched against the
  optimal policies enumerated from the tables, over all seven classes (24 uniform, 120
  deterministic) and over the names the record can supply: {empty, A, A₁}, 3 and 9; with A₂ added,
  4 and 20. Any hint naming A₂, B or a leaf under B is reported.
- **Probes** (fit on even trees, scored on odd): the match, 2-way logistic regression on o″; A and A₁,
  a ridge map from o″ into the embedding space, scored by the nearest name among the tree's seven
  nodes (chance 1/7) and among all 2,048. The floor on o′, the ceiling on h₁ (A) and h₃ (A₁).
- **Held-out types:** a second set of 2,000 trees per seed with both types from H, reported separately.
- **C1's merge against the oracle:** main's overall with each, and C1's readout on o′.
- **The criterion** (the proposal's): per walker and variant, in at least 2 of 3 seeds, overall ≥ 0.70
  and the acceptable revision in all four conditions for ≥ 90% of matched groups. A control reliably
  above 0.50 overall: check for leakage before interpreting.

**Decisions on points the proposal leaves open:** the type on entry 1; stop from the path; the
uniform walker's whole-path rule (all its probability on acceptable paths); types absent from both
graphs, H out of the type draws only; "invalid walks count as failures" has no case (a procedural
walker can't make one); retraining the first merge with held-out types, if C1's merge falls short,
is conditional and not built here.

**Predictions,** set before results (the proposal's table, plus these):

| | Prediction |
|---|---|
| The pilot, either walker | Pass; report which optimal policy the head learned |
| C1's merge on absent names | Within 0.02 of the oracle (main's overall) |
| Held-out types | Within 0.02 of trained types |
| The identity check | Passes: h₁ decodes A and h₃ decodes A₁ in ≥ 0.98 of trees |
| Every control | Within 0.02 of 0.50 overall |
| Slot ablation, a record-reachable policy | Deterministic 75% (favorite disabled) / 25% (disfavorite disabled); uniform 62.5% / 50% or 37.5% |

**A note on the last row, from the enumeration (not a change to it):** over {empty, A, A₁} every
optimal policy gives those numbers. With A₂ added, two of the deterministic walker's five optimal
match pairs differ: (favor A₂, empty) gives 50% / 50%, and (favor A₂, avoid A₁) gives 75% / 50%.
The uniform walker's numbers are the same over both sets.

The report reads the ablation row as met when both values are within 0.02 of a predicted one (the
numbers are the table's for the learned policy only if every tree uses it).

**Commands** (bench first; the bench writes nothing and gives the step time of one job's 8 head sets):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrH_bench --time=00:20:00 slurm/extrap.sbatch hint_pilot \
    --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 --policy deterministic --bench_steps 200
for s in 0 1 2; do
    for p in uniform deterministic; do
        sbatch -p "${PART:-l40s}" -J extrap_blrH_${p}_s$s --time=02:00:00 slurm/extrap.sbatch hint_pilot \
            --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s --policy $p --seed $s \
            --run_name blrH_${p}_s$s
    done
done
python -m looped_lm.extrap.hint_pilot --report checkpoints/extrap/blrH_*
```

### Result (deterministic walker: the oracle passes 3 of 3, C1's merge 0 of 3 on the matched groups; uniform walker: 0 of 3 with either)

All six jobs completed their 10,000 steps (22–23 minutes each, L40S), scored on split eval seed 89012,
2,000 trees per seed (and 2,000 with held-out types). As produced (`hint_pilot --report`), main:

| walker, merge | overall (≥ 0.70), s0 / s1 / s2 | matched groups (≥ 0.90) | match / mismatch retry success | favorite off / disfavorite off | learned policy (match; mismatch), the modal pair |
|---|---|---|---|---|---|
| deterministic, oracle | 0.738 / 0.742 / 0.735 | 0.928 / 0.947 / 0.911 | 0.967 / 0.493; 0.974 / 0.497; 0.952 / 0.495 | 0.737 / 0.258; 0.740 / 0.257; 0.734 / 0.259 | favor A₁, avoid A₁; favor A, avoid A (all three) |
| deterministic, C1 | 0.726 / 0.731 / 0.715 | 0.835 / 0.867 / 0.791 | 0.945 / 0.479; 0.961 / 0.481; 0.906 / 0.478 | 0.726 / 0.250; 0.731 / 0.251; 0.715 / 0.259 | favor empty, avoid A₁; favor empty, avoid A (s2: favor A₁, avoid A₁ on a match) |
| uniform, oracle | 0.496 / 0.497 / 0.496 | 0.000 / 0.000 / 0.000 | 0.483 / 0.251; 0.486 / 0.250; 0.484 / 0.251 | 0.496 / 0.438 (each) | favor empty, avoid A₁ in both conditions |
| uniform, C1 | 0.600 / 0.598 / 0.605 | 0.000 / 0.001 / 0.000 | 0.457 / 0.472; 0.456 / 0.468; 0.462 / 0.480 | 0.600 / 0.437; 0.598 / 0.437; 0.605 / 0.437 | favor empty, avoid A₁; favor empty, avoid A |

- **The criterion:** deterministic walker, the oracle holds (3 of 3), C1's merge doesn't (0 of 3:
  overall ≥ 0.70 in every seed, the matched groups 0.79–0.87). Uniform walker: 0 of 3 with either.
- **The controls** (all 36): overall 0.494–0.500. Each learned a constant policy worth 0.50 (avoid A₁
  everywhere, or avoid A everywhere); the match probe on their o″ is 0.500.
- **The identity check:** h₁ decodes A and h₃ decodes A₁ in 1.000 of trees, every seed; iteration 2,
  at the fork it never saw, splits about evenly (0.40–0.46 on A₁, 0.38–0.47 on A₂). The requirement's
  visit rate 0.997–0.999.
- **C1's merge on absent names:** C1's frozen readout picks the required type of the two on C1's o′ in
  0.999–1.000 (on the oracle's o′, 0.48–0.51: that readout was trained on C1's code, not on the
  injection).
- **The learned policies, deterministic:** every main head set learned an optimal policy within
  {empty, A, A₁} (trees with all four pairs optimal: oracle 0.90–0.93, C1 0.78–0.86). The oracle's names
  the same node in both slots (favor A₁, avoid A₁; favor A, avoid A) and relies on the disfavorite
  winning the collision; C1's is the intended one (s2: the collision form on a match). Disabling the
  favorite leaves overall unchanged in all six (within 0.002); disabling the disfavorite gives
  0.250–0.259.
- **Uniform: the favorite slot never carries A.** The keep revision on a match (favor A, avoid A₁) is
  made in 0.000–0.002 of trees in every uniform main head set. With C1's merge the head uses the match
  through the disfavorite alone (revise on a mismatch in 0.87–0.93), the disfavorite-only policy,
  whose ceiling is 62.5%; it reached 0.60. With the oracle it learned no use of the match at all: the
  constant policy (0.50), the match probe on o″ 0.501 / 0.500 / 0.501, and neither feedback head
  attends to h₁ (the entry carrying A and its type: 0.00–0.02), both on h₂ and h₃.
- **Trajectory, uniform s0 (checks):** every head set at 0.438 at step 0 (no feedback); oracle main
  rose to 0.49–0.50 from step 5,000; C1 main passed 0.50 at step 2,500 and was at 0.595–0.603 from step
  6,000.
- **Hints:** the argmax of an empty-class hint was never the learned empty entry (0.000 in every main
  head set): it was always a name outside the tree. A₂ was named in 0.3–2.2% of hints; B, B₁, B₂ in at
  most 0.1%.
- **Probes on o″, main** (fit on even trees, scored on odd): the match 0.93–0.96 (deterministic, both
  merges; uniform with C1), 0.50 (uniform, oracle); A₁ among the tree's seven 0.91–0.98; A among the
  seven 0.55–0.59 deterministic, 0.52–0.54 uniform with C1, 0.14–0.27 uniform with the oracle, while
  the deterministic head sets make the revise hint (avoid A) in 0.96–0.99 of mismatched trees: the
  linear probe understates what the projection reads. Floor (A on o′) 0.14–0.16, chance 1/7; ceilings
  (A on h₁, A₁ on h₃) 1.000.
- **Held-out types, main:** deterministic −0.010 to −0.021, uniform −0.005 to +0.000.

**The predictions,** as the rules produced them:

| | Prediction | Result |
|---|---|---|
| The pilot, either walker | Pass | **Missed:** deterministic passes with the oracle only; uniform fails |
| C1's merge on absent names | Within 0.02 of the oracle | Deterministic **met** (−0.013, −0.011, −0.020); uniform **missed** (+0.101 to +0.109, the oracle having learned no use of the match) |
| Held-out types | Within 0.02 of trained types | Deterministic **missed** (oracle s1 −0.021; the others −0.010 to −0.015); uniform **met** |
| The identity check | ≥ 0.98 | **Met** (1.000) |
| Every control | Within 0.02 of 0.50 | **Met** (0.494–0.500) |
| Slot ablation, record-reachable | Deterministic 75% / 25%; uniform 62.5% / 50% or 37.5% | Deterministic: **met in 4 of 6** by the report's rule; uniform: **not read** (no main head set learned an optimal policy) |

**A flag on my ablation rule:** it compares the measured values with the table's for a perfect head.
C1 s0 (0.726 / 0.250) and s2 (0.715 / 0.259) are "missed" only because those heads are below 0.75
overall to begin with; in all six, disabling the favorite changes nothing and disabling the
disfavorite drops to 0.25, the pattern the prediction describes.

**Untested,** readings:
- **why the uniform walker fails (the order in which the slots learn):** before the head detects the
  match, favoring A helps on a match (1/2 against 1/4 with no hint) but hurts on a mismatch (0 against
  1/4), and mismatches are twice as common among failures, so the favorite's probability on A sinks
  early. Avoiding A₁ or A never hurts on average, so the disfavorite slot learns first. Once it has,
  favoring A would help (on a mismatch, where the disfavorite names A, the collision rule makes it
  harmless), but its probability is already tiny and the softmax gradient scales with it. The
  deterministic walker never needs the favorite slot. This fits the caution from the tiny-walker check
  before the runs (empty hints already earn a uniform walker 1 in 4, so naming gains less);
- C1's merge falls short on the matched groups, not on overall: each condition is 0.90–0.96, and a
  matched group needs all four.

**The decision.** By the proposal's rule (if the pilot fails, read the probes on o″), the probes put
the match and A₁ in o″, so the failure lies in naming, not in the merge. The learned walker (steps 2
and 3) goes ahead on the deterministic walker's pass with the oracle (3 of 3), its reference. As
measured, for the record: the match and A₁ read from o″ in the uniform runs with C1's merge (0.93–0.94,
0.91–0.92); with the oracle the uniform head's o″ has no match (probe 0.50) and its feedback heads don't
attend to h₁; A reads 0.52–0.54 by the linear probe, which understates what the projections read (the
deterministic heads name A in 0.96–0.99 of trees with the probe at 0.55–0.59).

**Corrected later** (step 1 revisited, below): the uniform C1 heads' pooled probe for A was a mixture
(0.14 on matched failures, 0.90–0.94 on mismatched ones), not a probe that understates; and for the
favorite the failure does lie in the merge: on matched failures o″ doesn't carry A.

**The proposal changed after the pilot** (`docs/Hintable_walker_proposal.md`, step 4): P_W is computed
from the learned walker's greedy retry, not its soft probabilities. Its training fixes only the mass on
eligible children, not how that mass is split among them, and a near-even split would make the
objective behave like the uniform walker's. Step 5 is unchanged.

## Hintable walker, steps 2 and 3: the learned walker and the retry with hand-supplied hints (the gate fails in 0 of 3; step 3's deterministic column 0 of 3)

`docs/Hintable_walker_proposal.md`, steps 2 and 3, is the reference. This section records how they are
built, the decisions and the predictions set before results. Code: `hint_forest.py` (the forests, the
hint semantics, the query mask, the pilot's trees in the walker's format), `hint_walker.py` (the model,
training, the gate, the retry, the report).

**Fixed interfaces.** Every record still comes from the frozen stage A walker (`blrA_s`), teacher-forced.
The hints are two tokens in the query before "?", "Q: s f d ?" (f the favorite, d the disfavorite), each
a node name or a learned empty token; continuous hints (step 5) later replace those two embeddings.
Leaves have self-loops; the walk halts by fixed point; hints don't apply at a leaf.

**The model.** For seed s, a copy of `blrA_s` at its gated step (the same LoopedLM: prelude 1, core 2,
coda 1, width 256, frozen context, the hard handoff, the head tied to the embedding), all of it trained.
- **The empty token:** one new token (id 2070, vocabulary 2,071), its row a random draw at the RMS of
  the node-name rows; never decoded (the walk's outputs stay the 2,048 names and ⊥). "try" stays,
  unused. 4,857,856 parameters (`blrA_s`'s 4,857,600 plus the row).
- **Stage A's convention:** iteration k decodes the current node a_{k−1}. Iteration 1 copies the start s
  from the query; iteration k ≥ 2, handed E(a_{k−2}), decodes the next node, so every decision, the first
  included, is made by an iteration handed the fork's node. A walk from s at depth h halts by iteration
  h + 2 (the leaf decoded twice); n = 10 iterations, as stage A's n_max.
- **The query mask:** stage A's mask lets a query attend causally to the queries before it. Here each
  query attends to the prompt (the edges and the target list, isolated as in stage A) and to its own
  tokens only, so every query behaves like the pilot's single query 0, and several share a prompt pass.

**The forests** (stage C's shape: 160 edges, 8 listed targets, `⊥ > ⊥`):
- **Trees:** every internal node has 2 or 3 children (never 1: a disfavorite naming an only child would
  leave nothing eligible); below the root a child is internal with probability 0.6 up to tree depth 3,
  else a leaf. Every leaf has a self-loop and is listed: the trees hold the 8 listed leaves together
  (trees drawn while 2 or more leaves are left, a draw over the budget redrawn, 32 failures in a row
  giving a two-leaf tree; one leaf left: one stage A proposal-shape component). Then stage C's padding
  (a source with two dead-end chains into ⊥) and the filler chain.
- **Queries:** 4 starts per prompt, each a uniformly drawn internal node of any tree (walk depth 1–3),
  each run as 4 queries (below): 16 queries, 80 tokens after the target list.

**The hints** (each slot drawn independently, given the start s):

| | favorite | disfavorite |
|---|---|---|
| empty | 0.25 | 0.25 |
| a descendant of s (half of these a child of s) | 0.45 | 0.50 |
| s itself | 0.05 | – |
| in the tree, not a descendant (an ancestor, another branch; off-tree if none) | 0.10 | 0.10 |
| off the tree, a node of another component | 0.08 | 0.08 |
| a name absent from the prompt | 0.07 | 0.07 |

Then with probability 0.05 the disfavorite is set equal to a non-empty favorite (a collision).
- **Eligible set at x:** the favorite alone if it is a child of x and not also the disfavorite; else
  x's children minus the disfavorite; at a leaf, {leaf}. At iteration 1, {s}.

**Training.**
- **The eligible-set loss** at every iteration k: −log Σ_{v ∈ A} p(v) over the walk's outputs (the 2,048
  names and ⊥), A the iteration's eligible set; mean over iterations and queries.
- **Teacher forcing:** the next input is E(u), u uniform over the eligible set (the hard handoff, as
  stage A's).
- **The consistency term:** each start runs as 4 queries in the same prompt: the original and three
  variants (favorite emptied, disfavorite emptied, both), all teacher-forced along the original's path.
  At each iteration k ≥ 2 where some slot names a non-child of the current node (at a leaf, any
  non-empty slot), the reference is the variant with exactly those slots emptied:
  KL(stop-grad(p_ref) ‖ p_orig) over the walk's outputs, weight 1. There the reference's eligible set
  is the original's; the variants carry no eligible-set loss (elsewhere the original's path need not be
  valid for them).
- **Settings:** a fixed 10,000 steps, no early stop; batch 128 prompts; AdamW at 3e-4 (stage A's), 200
  warmup steps, weight decay 0.1, clip 1.0; checks every 500 steps on 500 held-out forests, logged only.

**The gate** (the final checkpoint; 2,000 held-out forests per seed, and the pilot's 2,000 two-level
trees in the walker's format, "Q: X f d ?" with hints from the same distribution, the start X):
1. **Valid walks with empty hints:** the greedy walk copies s, follows edges, reaches a leaf and halts
   by fixed point within 10 iterations. Reported by the start's height.
2. **Eligible choices per fork with hints:** at each fork on the greedy walk (an iteration handed an
   internal node), the argmax is eligible; a walk that leaves the edges ends there (its later forks
   uncounted). Three cells, each ≥ 0.98: all forks, three-way forks, a favorite at its own node (the
   favorite names the fork). Every fork tag reported (favorite applies, disfavorite applies, both, a
   collision on a child, non-child hints only, nothing).
3. **Stability:** at each fork on the greedy walk where some slot names a non-child, the greedy choice
   equals the reference variant's, teacher-forced along the same walk. Off-tree and in-tree hints
   reported separately.

Each part ≥ 0.98 on the held-out forests and on the pilot's trees.

**How the walker splits probability among eligible children** (reported, decides nothing): at forks
with two or more eligible children on the greedy walk, the top child's share of the eligible mass
(mean; histogram 0.5–0.6, …, 0.9–0.99, ≥ 0.99), the entropy within the eligible set, the mass outside
it; by fork type, on the forests, and at X and at A on the pilot's trees.

**Step 3, the retry with hand-supplied hints** (the walker frozen; the pilot's 2,000 held-out trees per
seed, `hint_data`'s score sets, all 16 combinations):
- **The first attempt:** the walker's greedy walk from X with empty hints; its own choices define A and
  A₁ (they may differ from `hint_data`'s edge order). An invalid first walk counts as a failure of every
  combination of its tree, and is reported.
- **The retry:** the deterministic column (avoid A₁ on a match, avoid A on a mismatch) and the uniform
  column (favor A and avoid A₁; avoid A), each a greedy walk. Whole paths: keep, X → A → A₂ halted;
  revise, X → B → B₁ or B₂ halted; anything else (A₁ again, invalid, no halt) wrong.
- **Scored over the 12 failures per tree** (4 on a match, 8 on a mismatch), per condition, and overall
  success (0.75 if every retry is acceptable). **Passes:** the deterministic column ≥ 0.98; the uniform
  column reported beside it (it also tests a favorite at its own node: the favorite A at the fork A).

**Decisions:** step 3 gated on the deterministic column, the uniform column reported; 8 listed leaves
(the pilot's prompt shape); three-way forks and a favorite at its own node separate ≥ 0.98 cells; a
fixed 10,000 steps, the gate read on the final checkpoint; the consistency term as above. **For later
(no change now):** step 4 scores names in `blrA`'s frozen embedding space, as the pilot did, and hands
the walker discrete tokens; step 5 learns its projection into the walker's own space (the walker's name
embeddings train here, so they drift from `blrA`'s).

**One job per seed** runs training, the gate and step 3. A failed gate means step 3 isn't interpreted,
not that it isn't run.

**Predictions,** set before results:

| | Prediction |
|---|---|
| The gate | Passes in 3 of 3; stability the least certain part |
| Step 3, the deterministic column | ≥ 0.98 in 3 of 3 |
| How the walker splits probability among eligible children | No prediction |

**Commands** (bench first; the bench writes nothing and gives the step time):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrW_bench --time=00:20:00 slurm/extrap.sbatch hint_walker \
    --init checkpoints/extrap/blrA_s0 --bench_steps 200
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrW_s$s --time=02:00:00 slurm/extrap.sbatch hint_walker \
        --init checkpoints/extrap/blrA_s$s --seed $s --run_name blrW_s$s
done
python -m looped_lm.extrap.hint_walker --report checkpoints/extrap/blrW_*
```

### Result (the gate fails in 0 of 3; step 3's deterministic column ≥ 0.98 in 0 of 3)

All three jobs completed their 10,000 steps (about 32 minutes each; the bench 186.8 ms per step).
The gate on 2,000 held-out forests (split eval seed 91234) and the pilot's 2,000 trees (89012). As
produced (`hint_walker --report`; each cell's line is ≥ 0.98, misses in bold):

| seed | set | valid walks | eligible: all / three-way / favorite at its own node | stability: all / in-tree / off-tree | forks (three-way, own node, stability) |
|---|---|---|---|---|---|
| s0 | held-out forests | 0.989 | 0.986 / **0.970** / 0.986 | **0.946** / 0.939 / 0.956 | 10338 (3727, 811, 6726) |
| s0 | the pilot's trees | 0.999 | 0.996 / – / 0.996 | **0.950** / 0.946 / 0.956 | 3996 (0, 472, 3204) |
| s1 | held-out forests | 0.992 | 0.986 / **0.978** / 0.991 | **0.948** / 0.944 / 0.953 | 10353 (3736, 797, 6747) |
| s1 | the pilot's trees | 0.993 | 0.993 / – / 0.996 | **0.949** / 0.940 / 0.965 | 3994 (0, 466, 3194) |
| s2 | held-out forests | 0.993 | **0.957** / **0.950** / 0.990 | **0.876** / 0.872 / 0.882 | 10249 (3715, 793, 6639) |
| s2 | the pilot's trees | 0.995 | 0.981 / – / 0.994 | **0.889** / 0.879 / 0.908 | 3992 (0, 470, 3202) |

(The pilot's trees are binary: no three-way forks.)

- **Step 3** (the pilot's 2,000 trees; 12 failures per tree), s0 / s1 / s2:

  | | s0 | s1 | s2 |
  |---|---|---|---|
  | the deterministic column (≥ 0.98) | **0.976** ± 0.002 | **0.966** ± 0.003 | **0.909** ± 0.004 |
  | the uniform column | 0.993 | 0.981 | 0.958 |
  | keep: deterministic / uniform | 0.945 / 0.995 | 0.936 / 0.982 | 0.814 / 0.960 |
  | revise | 0.992 | 0.980 | 0.957 |
  | first walks valid | 0.998 | 0.992 | 0.996 |
  | overall: deterministic / uniform (ceiling 0.75) | 0.734 / 0.746 | 0.727 / 0.739 | 0.692 / 0.728 |

- **Valid walks by the start's height** (forests): 0.983–0.995 at every height, every seed.
- **Eligible by fork tag** (forests), s0 / s1 / s2: favorite applies 0.972 / 0.964 / 0.904; a
  collision on a child 0.975 / 0.975 / 0.775; disfavorite applies 0.997 / 0.995 / 0.981; both 0.992 /
  0.989 / 0.986; non-child hints only 0.985 / 0.991 / 0.986; nothing 0.996 / 0.997 / 0.988.
- **How the walker splits probability among eligible children** (no prediction), forests with empty
  hints, s0 / s1 / s2: the top child's mean share 0.889 / 0.878 / 0.854 (two-way 0.904 / 0.896 /
  0.867, three-way 0.860 / 0.844 / 0.831), the mass outside the eligible set 0.018 / 0.019 / 0.024;
  share ≥ 0.99 at 36% / 31% / 21% of forks, below 0.7 at 14% / 16% / 19% (counting the 108 / 131 /
  145 three-way forks below 0.5, which the report's histogram leaves out: its first bin starts at 0.5). With hints, about the same
  (0.887 / 0.879 / 0.859). On the pilot's trees, at X 0.900 / 0.892 / 0.865, at A 0.904 / 0.891 / 0.869.
- **Trajectory** (checks on 500 forests, stability / eligible, all forks, at steps 2,000, 6,000,
  10,000): s0 0.872 / 0.932, 0.900 / 0.956, 0.942 / 0.984; s1 0.865 / 0.934, 0.903 / 0.975, 0.951 /
  0.977; s2 0.890 / 0.928, 0.879 / 0.949, 0.882 / 0.961. s0 and s1 were still rising at the end, s2
  flat; by decision 4 the gate reads the final checkpoint.

**The predictions:**

| | Prediction | Result |
|---|---|---|
| The gate | Passes in 3 of 3; stability the least certain part | **Missed:** 0 of 3. Stability fails on every seed and both sets (0.876–0.951); three-way forks on every seed (0.950–0.978); s2 also eligible at all forks (0.957). Valid walks and a favorite at its own node pass |
| Step 3, the deterministic column | ≥ 0.98 in 3 of 3 | **Missed:** 0 of 3 (0.976, 0.966, 0.909) |
| How the walker splits probability among eligible children | No prediction | Mean top share 0.85–0.89 |

**Readings:**
- **Step 3's deterministic shortfall is the stability failure.** On a match the deterministic hints
  are (empty, A₁); at X, A₁ is not a child, so A and B are both eligible, and the walk keeps X → A only
  if the non-child hint leaves the walker's own choice unchanged, which is what stability measures. The
  keep rates track forest stability: 0.945 / 0.946, 0.936 / 0.948, 0.814 / 0.876. In the uniform
  column the favorite A leaves A alone eligible at X, so nothing rests on stability (keep 0.960–0.995);
  revise, which needs the disfavorite only, holds at 0.957–0.992.
- **Untested: why stability fails (margins).** The eligible-set loss never asks the walker to commit
  among eligible children (mean top share 0.85–0.89), so near-ties are common, and a near-tie's greedy
  choice flips under any small push from an irrelevant hint; the consistency term brings the
  distributions close, not their argmaxes equal.

### The margin check (s2 meets the second reading; s0 and s1 meet neither, a gap the rule had no case for)

One evaluation job on the three trained walkers (`ckpt_latest.pt`, step 10,000), on the gate's own
sets (the 2,000 held-out forests and the pilot's 2,000 trees). Code: `hint_margin.py`.

- **Stability by margin:** at every fork in the stability measurement (the same forks as the gate's:
  a fork on the original query's greedy walk where a slot names a non-child), the reference variant's
  top share among the eligible children (its probabilities, teacher-forced along the original's walk,
  renormalized over the eligible set), and whether the greedy choice flipped. Stability binned by that
  share (0.5–0.6, 0.6–0.7, 0.7–0.8, 0.8–0.9, 0.9–0.99, ≥ 0.99), with counts, and the fraction of all
  flips at forks below 0.7. Two rows added: below 0.5 (possible at three-way forks with three eligible
  children; counted as below 0.7), and forks with one eligible child (share 1 by definition, so not a
  margin; reported apart, their flips counted in the fraction's denominator, not its numerator).
- **Step 3's keep cases** (trees with a valid first walk): the deterministic keep binned by the
  empty-hint walk's top share at X (that walk is the match hints' reference at X), with counts, the
  fraction of keep failures below 0.7, and where the failures left X → A → A₂ (at X, at A, other); the
  uniform keep by bin beside it.
- **A check of the checkpoint:** stability and keep recomputed, printed beside `result.json`'s.

**Readings,** set before results:
- if at least 0.8 of flips fall at forks with top share below 0.7, the instability is a margin
  problem; the next run adds a commitment term (the entropy of the walker's distribution renormalized
  over the eligible set, weight 0.1), everything else unchanged;
- if the flips are spread across confident forks, irrelevant hints actively push the walker; the next
  run raises the consistency term's weight to 5 instead.

Either way the gate is unchanged, and the run waits for a go.

**Command:**

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrW_margin --time=00:30:00 slurm/extrap.sbatch hint_margin \
    checkpoints/extrap/blrW_s0 checkpoints/extrap/blrW_s1 checkpoints/extrap/blrW_s2
python -m looped_lm.extrap.hint_margin --report checkpoints/extrap/blrW_*
```

**Result.** One job, the three walkers' final checkpoints (a first submission failed at import, before
the code reached the cluster). The check of the checkpoint holds: stability and keep recomputed equal
`result.json`'s on every seed. As produced (`hint_margin`), stability by the reference's top share
among eligible children on the held-out forests (n / stability / flips):

| top share | s0 | s1 | s2 |
|---|---|---|---|
| < 0.5 | 55 / 0.545 / 25 | 54 / 0.519 / 26 | 52 / 0.385 / 32 |
| 0.5–0.6 | 335 / 0.579 / 141 | 381 / 0.612 / 148 | 433 / 0.550 / 195 |
| 0.6–0.7 | 322 / 0.792 / 67 | 379 / 0.805 / 74 | 422 / 0.692 / 130 |
| 0.7–0.8 | 493 / 0.882 / 58 | 500 / 0.910 / 45 | 614 / 0.749 / 154 |
| 0.8–0.9 | 526 / 0.962 / 20 | 609 / 0.959 / 25 | 726 / 0.833 / 121 |
| 0.9–0.99 | 1446 / 0.979 / 31 | 1480 / 0.989 / 17 | 1600 / 0.939 / 98 |
| ≥ 0.99 | 1755 / 0.998 / 3 | 1546 / 1.000 / 0 | 1004 / 0.987 / 13 |
| one eligible child | 1794 / 0.991 / 17 | 1798 / 0.989 / 19 | 1788 / 0.955 / 80 |
| all | 6726 / 0.946 / 362 | 6747 / 0.948 / 354 | 6639 / 0.876 / 823 |

- **The fraction of flips below 0.7** (the readings' line 0.8), s0 / s1 / s2: forests 0.644 / 0.701 /
  0.434; the pilot's trees 0.652 / 0.756 / 0.439 (stability by bin there as on the forests: 0.57–0.60
  at 0.5–0.6, 0.998–0.999 at ≥ 0.99 on s0 and s1; 0.573 and 0.989 on s2).
- **Step 3's deterministic keep by the empty-hint walk's share at X** (keep rate; s0 / s1 / s2):
  0.5–0.6 0.667 / 0.599 / 0.500; 0.6–0.7 0.784 / 0.817 / 0.638; 0.7–0.8 0.898 / 0.925 / 0.693; 0.8–0.9
  0.971 / 0.986 / 0.792; 0.9–0.99 0.998 / 0.995 / 0.917; ≥ 0.99 0.992 / 0.986 / 0.946. Keep failures
  below 0.7: 0.705 / 0.721 / 0.399. Where they left X → A → A₂: at X 99 / 95 / 291, at A 6 / 16 / 71,
  other 0 / 0 / 1. The uniform keep 0.96–1.00 in every bin.

**The diagnosis, by the rule as written:** s2 meets the second reading: its flips are spread across
confident forks (0.43–0.44 below 0.7; stability 0.939 at 0.9–0.99, and 80 flips at forks with one
eligible child, where no margin is involved). s0 and s1 meet neither: 0.64 and 0.70 of their flips fall
below 0.7, short of the first reading's 0.8, yet stability rises steeply with the share (0.58–0.61 at
0.5–0.6, 0.998–1.000 at ≥ 0.99), not flips spread across confident forks. **A flaw in the rule:** it had
no case for the gap between its two readings.

### Three arms: a commitment term, a stronger consistency term, both (no arm passes the gate on any seed)

Steps 2 and 3 rerun from the same `blrA` checkpoints with the same seeds (the same forests in the same
order and the same empty-token row: the arms differ only in the loss), a fixed 10,000 steps, everything
else as above; the gate and step 3 unchanged, read on the final checkpoint; the margin check
(`hint_margin`) run on each final checkpoint at the end of the same job (`margins.json`).

| arm | consistency weight | commitment weight | runs |
|---|---|---|---|
| commit | 1 | 0.1 | `blrW_commit_s{0,1,2}` |
| consist | 5 | 0 | `blrW_consist_s{0,1,2}` |
| both | 5 | 0.1 | `blrW_both_s{0,1,2}` |

**The commitment term:** the entropy of the walker's distribution renormalized over the eligible set,
at the eligible-set loss's positions (the original queries, teacher-forced) with two or more eligible
children, averaged over those positions. Elsewhere the entropy is 0 by definition (a leaf, or one
eligible child); those positions are 92% of the eligible loss's (788 of 10,240 on a batch of 256
forests have two or more), and averaging over them would cut the weight to about 0.008 in effect.

**Predictions,** set before results:
- both passes the stability cell in ≥ 2 of 3 seeds, with s2 the likeliest miss;
- commit alone raises stability on s0 and s1 to about 0.98 at most (if it removed every flip below
  0.7, s0 would reach 0.981 and s1 0.984), and leaves s2 below 0.98;
- consist alone helps s2 more than commit does;
- the three-way eligibility cell, which neither change targets, stays the likeliest miss on s0 and s1.

**Commands** (nine jobs; the step costs as before, so no bench):

```bash
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrW_commit_s$s --time=02:00:00 slurm/extrap.sbatch hint_walker \
        --init checkpoints/extrap/blrA_s$s --seed $s --run_name blrW_commit_s$s --commit_weight 0.1
    sbatch -p "${PART:-l40s}" -J extrap_blrW_consist_s$s --time=02:00:00 slurm/extrap.sbatch hint_walker \
        --init checkpoints/extrap/blrA_s$s --seed $s --run_name blrW_consist_s$s --cons_weight 5
    sbatch -p "${PART:-l40s}" -J extrap_blrW_both_s$s --time=02:00:00 slurm/extrap.sbatch hint_walker \
        --init checkpoints/extrap/blrA_s$s --seed $s --run_name blrW_both_s$s --cons_weight 5 --commit_weight 0.1
done
python -m looped_lm.extrap.hint_walker --report checkpoints/extrap/blrW_*
python -m looped_lm.extrap.hint_margin --report checkpoints/extrap/blrW_*
```

**Result.** All nine jobs completed their 10,000 steps, the margin check at the end of each. As
produced (`hint_walker --report`, `main` the first runs):

| arm | seed | valid walks | eligible: all / three-way / own node | stability: forests / pilot's trees | step 3, deterministic / uniform |
|---|---|---|---|---|---|
| main | s0 | 0.989 | 0.986 / 0.970 / 0.986 | 0.946 / 0.950 | 0.976 / 0.993 |
| main | s1 | 0.992 | 0.986 / 0.978 / 0.991 | 0.948 / 0.949 | 0.966 / 0.981 |
| main | s2 | 0.993 | 0.957 / 0.950 / 0.990 | 0.876 / 0.889 | 0.909 / 0.958 |
| commit | s0 | 0.991 | 0.974 / 0.964 / 0.987 | 0.936 / 0.944 | 0.927 / 0.943 |
| commit | s1 | 0.988 | 0.977 / 0.960 / 0.989 | 0.959 / 0.968 | 0.969 / 0.974 |
| commit | s2 | 0.994 | 0.971 / 0.956 / 0.985 | 0.938 / 0.953 | 0.955 / 0.967 |
| consist | s0 | 0.972 | 0.894 / 0.897 / 0.943 | 0.941 / 0.946 | 0.561 / 0.581 |
| consist | s1 | 0.986 | 0.884 / 0.872 / 0.948 | 0.926 / 0.938 | 0.641 / 0.654 |
| consist | s2 | 0.979 | 0.876 / 0.856 / 0.948 | 0.925 / 0.931 | 0.662 / 0.683 |
| both | s0 | 0.982 | 0.874 / 0.873 / 0.948 | 0.933 / 0.940 | 0.550 / 0.561 |
| both | s1 | 0.976 | 0.880 / 0.866 / 0.962 | 0.925 / 0.936 | 0.603 / 0.619 |
| both | s2 | 0.984 | 0.871 / 0.863 / 0.951 | 0.938 / 0.949 | 0.590 / 0.595 |

No arm passes the gate on any seed; the stability cell passes in 0 of 9.

- **The margin check** (the fraction of flips below 0.7: forests / the pilot's trees / step 3's keep
  failures): commit 0.30 / 0.37 / 0.24, 0.29 / 0.28 / 0.33, 0.18 / 0.26 / 0.22; consist 0.54 / 0.66 /
  0.16, 0.59 / 0.66 / 0.26, 0.62 / 0.65 / 0.29; both 0.48 / 0.53 / 0.14, 0.53 / 0.58 / 0.22, 0.43 /
  0.44 / 0.12. Under commit the mean top share among eligible children (empty hints) rose from
  0.85–0.89 to 0.96–0.98, more than half the stability forks at ≥ 0.99 (3,494 / 3,904 / 3,801), and the
  flips there and at 0.9–0.99 are 116 / 78 / 165 (of 432 / 274 / 416).
- **Eligible by fork tag** (forests): consist and both: favorite applies 0.67–0.70 (consist s0 0.899),
  disfavorite applies 0.83–0.87, a collision on a child 0.42–0.68; non-child hints only and nothing
  0.97–0.99. Main: favorite applies 0.90–0.97, disfavorite applies 0.98–1.00.
- **Step 3's keep failures, where they left X → A → A₂** (at X / at A): main 99 / 6, 95 / 16, 291 / 71;
  commit 68 / 86, 32 / 18, 67 / 54; consist 123 / 821, 122 / 620, 159 / 584; both 103 / 757, 156 / 673,
  121 / 717. Commit s0's step 3 fell from 0.976 to 0.927 (keep failures at A 6 → 86; the uniform column
  0.993 → 0.943).
- **The final training loss on the eligible set:** main 0.010–0.021, commit 0.017–0.018, consist
  0.047–0.052, both 0.065–0.075.

**The predictions:**

| | Prediction | Result |
|---|---|---|
| both | Passes the stability cell in ≥ 2 of 3, s2 the likeliest miss | **Missed:** 0 of 3 (0.925–0.938 on the forests) |
| commit | Raises s0 and s1 to about 0.98 at most; s2 below 0.98 | **Partly met:** s0 fell (0.946 → 0.936); s1 rose to 0.959, within the bound; s2 below (0.938) |
| consist | Helps s2 more than commit | **Missed:** s2 0.925 / 0.931 under consist, 0.938 / 0.953 under commit (main 0.876 / 0.889) |
| three-way eligibility | Stays the likeliest miss on s0 and s1 | **Mixed:** it was never the lowest cell in main (stability was); under commit stability stays the lowest on both (s1 0.959 against 0.960); three-way is the lowest in consist s1, both s0, both s1; consist s0's lowest is eligible at all forks (0.894 against 0.897). Below 0.98 in every run |

**Readings:**
- **Under commit, flips moved to confident forks,** so the instability is mainly hints pushing the
  walker, not the margin.
- **Untested: why a consistency weight of 5 breaks the hints that should act.** At X the KL penalizes
  any effect of A₁ (not X's child); at A the same token must act. At weight 5, ignoring the hint tokens
  is cheaper than making their effect depend on the current node.

### The long runs and the 49 hint pairs (no long run passes the gate; main's best fixed policy ≥ 0.98 on s0 and s1)

**1. The long runs** (`blrW_long_s{0,1,2}`): main's three walkers resumed from their final checkpoints
(`blrW_s*`, step 10,000: the weights and the optimizer state) for 20,000 more steps, 30,000 in all.
The original recipe, nothing else changed (`--resume_from`, refused if any recipe field differs: the
learning rate is constant after warm-up, and the forests continue where step 10,000 left them, as in
one uninterrupted run). Checks (stability and eligibility on 500 forests) every 2,000 steps; the gate,
step 3, the margin check and the 49 pairs on the final checkpoint, at the end of the same job.

**2. The 49 hint pairs** (`hint_pairs.py`; no training), on main's walkers and on the long runs' final
checkpoints: on the pilot's 2,000 trees per seed, all 12 failures per tree, the greedy retry from X
for each of the 49 (favorite, disfavorite) pairs over the classes empty, A, B, A₁, A₂, B₁, B₂ (names
that are never children, X or names outside the tree, mapped to empty). The first attempt and its
labels as step 3's (the walker's own A and A₁; B₁, B₂ in edge order); the whole-path classes as step
3's (on a match keep is acceptable, on a mismatch revise); an invalid first walk fails all 12.
Reported: (a) the fraction of failures for which some pair gives an acceptable retry; (b) the best
fixed policy: the single pair for match cases and the single pair for mismatch cases that maximize
acceptable retries, with their rate ((4 keep + 8 revise) / 12) and overall success ((4 first walk valid
+ 4 keep + 4 revise) / 16). Also: the best fixed policy chosen on the even trees and scored on the odd
ones (the choice over 49 pairs is made on the trees it is scored on); the intended pairs (empty, A₁) and
(empty, A), which reproduce step 3's deterministic column up to the query's slot (16 queries to a
prompt, each seeing the prompt and itself, the last ending at slot 570 as in training).

**Predictions,** set before results:
- the long runs pass the gate on s0 and s1, not s2;
- the best fixed policy reaches ≥ 0.98 acceptable retries on s0 and s1 with main's walkers.

**Decision rule,** set now:
- if a long run passes the gate, step 4 uses that walker as planned;
- if not, but a walker's best fixed policy reaches ≥ 0.98, step 4 goes ahead with that walker under a
  revised step 3, recorded as a revision with its reason: the walker carries out the revision with some
  hint policy, not necessarily the intended one, and the deterministic-replay reading is dropped;
- if neither, the learned-walker line stops and the pilot's result stands.

**Commands** (the long runs; then, independent of them, the pairs on main's walkers):

```bash
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrW_long_s$s --time=03:00:00 slurm/extrap.sbatch hint_walker \
        --init checkpoints/extrap/blrA_s$s --seed $s --run_name blrW_long_s$s \
        --resume_from checkpoints/extrap/blrW_s$s --steps 30000 --check_interval 2000
done
sbatch -p "${PART:-l40s}" -J extrap_blrW_pairs --time=00:30:00 slurm/extrap.sbatch hint_pairs \
    checkpoints/extrap/blrW_s0 checkpoints/extrap/blrW_s1 checkpoints/extrap/blrW_s2
python -m looped_lm.extrap.hint_walker --report checkpoints/extrap/blrW_s? checkpoints/extrap/blrW_long_s?
python -m looped_lm.extrap.hint_pairs --report checkpoints/extrap/blrW_s? checkpoints/extrap/blrW_long_s?
```

#### Result

**1. The long runs,** as produced (`hint_walker --report`, the final checkpoint at step 30,000; each
cell's line is ≥ 0.98, misses in bold):

| seed | set | valid walks | eligible: all / three-way / favorite at its own node | stability: all / in-tree / off-tree | step 3, deterministic / uniform |
|---|---|---|---|---|---|
| s0 | held-out forests | 0.995 | 0.992 / 0.983 / 0.998 | **0.976** / 0.972 / 0.982 | 0.988 / 0.995 |
| s0 | the pilot's trees | 0.999 | 0.998 / – / 0.998 | **0.976** / 0.975 / 0.978 | |
| s1 | held-out forests | 0.994 | 0.990 / 0.982 / 0.995 | **0.963** / 0.959 / 0.968 | **0.979** / 0.990 |
| s1 | the pilot's trees | 0.995 | 0.996 / – / 0.994 | **0.962** / 0.959 / 0.968 | |
| s2 | held-out forests | 0.995 | 0.983 / **0.973** / 0.996 | **0.943** / 0.941 / 0.946 | **0.966** / 0.976 |
| s2 | the pilot's trees | 0.992 | 0.992 / – / 0.991 | **0.962** / 0.961 / 0.962 | |

- **The gate passes in 0 of 3.** Stability fails on every seed and both sets; s2 also fails three-way
  forks. Against step 10,000, stability on the forests rose from 0.946 / 0.948 / 0.876 to 0.976 /
  0.963 / 0.943, and step 3's deterministic column from 0.976 / 0.966 / 0.909 to 0.988 / 0.979 / 0.966.
- **The checks every 2,000 steps** (stability / eligible at all forks, on 500 forests): s0 0.956 /
  0.985 at 12,000 to 0.976 / 0.993 at 30,000; s1 0.945 / 0.986 to 0.947 / 0.989, between 0.944 and
  0.962 throughout; s2 0.895 / 0.953 to 0.956 / 0.983, still rising.

**2. The 49 hint pairs on main's walkers** (step 10,000), as produced (`hint_pairs --report`):

| seed | (a) some pair acceptable | (b) best fixed policy: keep / revise; rate (≥ 0.98) / overall | held out (even → odd) | intended pairs (step 3's deterministic column) |
|---|---|---|---|---|
| s0 | 0.998 | 0.992 / 0.996; **0.994** / 0.746 | 0.993 | 0.975 (0.976) |
| s1 | 0.992 | 0.983 / 0.990; **0.987** / 0.741 | 0.993 | 0.963 (0.966) |
| s2 | 0.994 | 0.954 / 0.992; 0.979 / 0.735 | 0.979 | 0.907 (0.909) |

- **The best fixed policy is the same on all three seeds,** and the same when chosen on the even trees:
  on a match, favor A and avoid A₁ (the keep revision); on a mismatch, favor B and avoid A.
- **The intended pairs** (favor empty; avoid A₁ on a match, A on a mismatch) reproduce step 3's
  deterministic column within 0.003. Their loss is mostly on matches: keep 0.941 / 0.930 / 0.808,
  against 0.992 / 0.983 / 0.954 when the favorite names A.

**The predictions:**

| | Prediction | Result |
|---|---|---|
| The long runs | Pass the gate on s0 and s1, not s2 | **Missed:** 0 of 3 (stability 0.976 / 0.963 / 0.943 on the forests) |
| The best fixed policy, main's walkers | ≥ 0.98 on s0 and s1 | **Met:** 0.994, 0.987 (s2 0.979) |

**By the decision rule,** no long run passes, and main's walkers on s0 and s1 reach ≥ 0.98 with a best
fixed policy: the second branch.

**Choosing step 4's walkers,** a tightening of the decision rule above, set before the long runs' pairs
were read. The long runs' `pairs.json` were already local when this rule was set: the fetch filter
added for this section brought them in, and `hint_pairs --report` printed them in the session that
recorded the main results. They weren't recorded, summarized or read for this rule.
- **Only hints the head can produce:** step 3 counts only hints the head can produce from its inputs,
  so the best fixed policy is computed over names from the failed walk, favorite and disfavorite each
  in {empty, A, A₁} (9 pairs per kind), and also reported with A₂ added ({empty, A, A₁, A₂}, 16 pairs;
  A₂ may enter through the step at A). Computed exactly from all 49 pairs' rates, not from the top-5
  lists (`hint_pairs --restricted`).
- **Per seed:** step 4 uses the long walker if its restricted best policy ({empty, A, A₁}) reaches
  ≥ 0.98; otherwise main's walker if its restricted best
  policy does; otherwise the seed is left out.
- **The criterion stays "at least two seeds pass":** with two qualifying seeds, both must pass; with
  fewer than two, the learned-walker line stops.
- **The revised step 3 gives its reason:** the walker carries out the revision with some hint policy,
  not necessarily the intended one, and the deterministic-replay reading is dropped.

**3. The 49 hint pairs on the long walkers** (step 30,000; computed at the end of each long run's job),
as produced (`hint_pairs --report`), recorded after the rule above:

| seed | (a) some pair acceptable | (b) best fixed policy: keep / revise; rate / overall | held out (even → odd) | intended pairs (step 3's deterministic column) |
|---|---|---|---|---|
| s0 | 0.999 | 0.996 / 0.997; 0.997 / 0.748 | 0.998 | 0.987 (0.988) |
| s1 | 0.995 | 0.991 / 0.993; 0.992 / 0.745 | 0.995 | 0.976 (0.979) |
| s2 | 0.990 | 0.975 / 0.987; 0.983 / 0.738 | 0.982 | 0.965 (0.966) |

- **The best fixed policy:** on a match, favor A and avoid A₁ on all three seeds; on a mismatch, favor
  B₁ and avoid A on s0 and s1, favor B and avoid A on s2. The same pairs when chosen on the even trees.
- **The intended pairs:** keep 0.973 / 0.949 / 0.944, revise 0.994 / 0.989 / 0.976.
- **Top 5 on a mismatch** (all avoid A; the favorite varies): s0 B₁ 0.997, B 0.996, B₂ 0.996, A₂
  0.995, empty 0.994; s1 B₁ 0.993, B₂ 0.991, empty 0.989, B 0.988, A₁ 0.987; s2 B 0.987, empty 0.976,
  B₂ 0.975, A₂ 0.975, B₁ 0.975. **On a match:** s0 (A, A₁) 0.996, (A₂, B) 0.989, (empty, A₁) 0.973, (A₂,
  B₁) 0.965, (A₂, B₂) 0.961; s1 (A, A₁) 0.991, (A₂, B) 0.972, (empty, A₁) 0.949, (B₁, A₁) 0.930, (A₂, B₁)
  0.929; s2 (A, A₁) 0.975, (empty, A₁) 0.944, (A₁, A₁) 0.918, (A₂, B) 0.911, (B₁, A₁) 0.910 (pairs as
  (favorite, disfavorite)).

These best policies use B, B₁ or B₂ on a mismatch, outside {empty, A, A₁}; the rule reads the restricted
ones, computed by the job below.

**Commands** (the restricted best policies on the six walkers; one job, nothing trained):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrW_restricted --time=01:00:00 slurm/extrap.sbatch hint_pairs \
    --restricted checkpoints/extrap/blrW_s0 checkpoints/extrap/blrW_s1 checkpoints/extrap/blrW_s2 \
    checkpoints/extrap/blrW_long_s0 checkpoints/extrap/blrW_long_s1 checkpoints/extrap/blrW_long_s2
python -m looped_lm.extrap.hint_pairs --report checkpoints/extrap/blrW_s? checkpoints/extrap/blrW_long_s?
```

The job decodes again; its file keeps the recomputed unrestricted best beside pairs.json's as a check.

**The restricted best policies,** as produced (`hint_pairs --report`; rate = (4 keep + 8 revise) / 12):

| walker | {empty, A, A₁}: keep / revise; rate (≥ 0.98) | held out | {empty, A, A₁, A₂}: rate | held out | all 49, recomputed (pairs.json) |
|---|---|---|---|---|---|
| main s0 | 0.992 / 0.992; **0.992** | 0.993 | 0.992 | 0.993 | 0.994 (0.994) |
| long s0 | 0.996 / 0.994; **0.995** | 0.997 | 0.995 | 0.997 | 0.997 (0.997) |
| main s1 | 0.983 / 0.980; **0.981** | 0.985 | 0.981 | 0.985 | 0.987 (0.987) |
| long s1 | 0.991 / 0.989; **0.990** | 0.993 | 0.990 | 0.993 | 0.992 (0.992) |
| main s2 | 0.954 / 0.957; 0.956 | 0.959 | 0.960 | 0.963 | 0.979 (0.979) |
| long s2 | 0.975 / 0.976; 0.976 | 0.977 | 0.976 | 0.977 | 0.983 (0.983) |

- **Over {empty, A, A₁} the policy is the same for all six walkers:** on a match, favor A and avoid A₁;
  on a mismatch, favor empty and avoid A. With A₂ added, only the mismatch choice changes, to favor A₂
  and avoid A, in long s0 (0.995 against 0.994) and main s2 (0.963 against 0.957).
- **The recomputed unrestricted best equals pairs.json's** in all six (the same pairs and rates).

**The rule applied:** seed 0 uses the long walker (`blrW_long_s0`, 0.995); seed 1 the long walker
(`blrW_long_s1`, 0.990); seed 2 is left out (long 0.976, main 0.956). Two qualifying seeds: step 4 goes
ahead with both, and both must pass.

**A bug in the first report, fixed:** it read the long-walker flag from the top level of config.json,
where hint_walker keeps it under `hint_walker`, so every walker counted as main's, and the rule's
choice came out right only because each long walker was read after its main and replaced it. The
report now reads the flag from the config (tested on a resumed run's config); the choice above is the
fixed report's.

## Hintable walker, step 1 revisited: why the uniform head never used the favorite (blocked: every arm 0 of 3; o″ carries A only on mismatched failures)

The reference is `docs/Unused_favorite_discussion.md` (draft 4); this section records its design, criterion,
readings and predictions before any result. Independent of steps 4 and 5. With the uniform walker and C1's
merge, the pilot's head used only the disfavorite (avoid A₁ on a match, avoid A on a mismatch; A the
disfavorite's argmax on 0.890 / 0.872 / 0.919 of mismatched conditions) and disabling the favorite changed
nothing: the avoid-only policy, ceiling 62.5%, where both slots reach 75%. The question is why.

The doc names nodes as the hybrid walker proposal does; in this README's names (and the code's classes)
its B, C, D, E, F, G are A, B, A₁, A₂, B₁, B₂, so the doc's "favor B" is favoring A here, and p_B is p_A.

Three explanations: (1) the saved favorite was stuck, its probability on A far below 1/2049, where the
softmax gradient barely registers the incentive; (2) too little training; (3) the favorite can't use the
match: its projection reads only o″, which may carry A only where the disfavorite needed it.

**Check 1** (`hint_favorite.py --check1`; no training; a diagnostic, no gate). On the final checkpoints of
`blrH_uniform_s{0,1,2}` (step 10,000, with the optimizer state; refused otherwise), main head sets (C1 and
the oracle), on the pilot's 2,000 score trees (score seed 89012, trained types), from the 49-pair table:
- R_f, the retry's success with the favorite's class fixed at f, averaged over the current disfavorite
  distribution and the targets (A₂ on a match; B₁ and B₂ on a mismatch); R = Σ_f p_f R_f, J = log R as in
  training;
- the slope (R_A − R_∅)/R, for moving probability from empty to favoring A, and the logit gradient
  ∂J/∂z_A = p_A (R_A/R − 1), z_A the favorite's score for A.

The head's input depends only on the tree and the condition (required type, observed type), so a tree's 12
failures reduce to its four conditions, weighted 2 per match and 4 per mismatch; trees whose requirement walk
missed the marked edge are left out, as in the pilot. Where R < 10⁻⁶ the slope is unstable: those conditions
are left out of the slope and the gradient, and counted. Reported:
- the means on matched and on mismatched failures, and two summaries: favoring A everywhere (the matched
  mean × ⅓ + the mismatched mean × ⅔) and on matches only (⅓ × the matched mean);
- p_A × 2049 on each kind of failure, the arithmetic mean (what enters the mean gradient) with the geometric
  mean beside it, and the ratio of the arithmetic means between the kinds;
- the disfavorite's probability on A on mismatched failures, and on A₁ on matched ones;
- the pilot's ridge probe for A on o″, split by match status (fit on even trees, scored on odd; on all
  trees, as the pilot's, whose pooled value it reproduces). A low value is weak evidence for explanation 3
  (the deterministic heads named A in 0.96–0.99 of mismatched trees with the probe at 0.55–0.59); a high
  value on matched failures rules out the version where the merge doesn't carry A there.

Written to `favorite_check.json` in each pilot directory, with the overall, retry and slot-ablation scores
recomputed beside result.json's. How to read it: a positive matched slope with a tiny logit gradient on
matched failures is the signature of a stuck favorite; p_A about equal on both kinds means the favorite
doesn't condition on the match; a negative "everywhere" slope means its unconditional direction is still
pushed away from A, which can hold it down even in the continue arm.

**Check 2** (`hint_favorite.py --source`; `blrF_s{0,1,2}`). Per seed, one job trains four head sets on the
same batches, {C1, oracle} × {continue, reset}, for 10,000 steps from the saved step 10,000 (the stream from
step 10,000 on):
- in both arms the shared `empty` parameter [2, W] is first split into the favorite's and the
  disfavorite's, each row keeping its saved AdamW moments and the step;
- **continue:** weights and optimizer state as saved. The pilot's learning rate is constant after warmup
  and its batches are a pure function of the step, so this is the pilot trained to 20,000 steps (the split
  changes no update);
- **reset:** the favorite's projection (its RMSNorm, W_q, W_k and empty vector) restarts as at step 0: the
  pilot's own initial values for that seed (`torch.manual_seed(seed)`, a fresh head set built on the CPU, as
  the pilot builds them), no optimizer state, and the pilot's 200-step warmup, in their own parameter groups
  (with and without weight decay, as the pilot's rule); nothing else warms up.

Everything else as in the pilot: the original mix, the uniform walker's exact table, batch 128, AdamW at
1e-3; the second merge and the disfavorite keep training in both arms. Logged on the pilot's 1,000 check
trees at the restart, after 100 steps and every 500 steps: check 1's quantities, the retry's success on each
kind of failure and overall success; check 1 also at the restart on the 2,000 score trees. The final weights
are scored as in the pilot (the slot ablation, probes, held-out types), and check 1 is computed again on the
2,000 score trees for a before-and-after comparison.

No arm resets only the optimizer state: with β₁ = 0.9 and β₂ = 0.95 the saved moments weigh 0.9¹⁰⁰ ≈ 3·10⁻⁵
and 0.95¹⁰⁰ ≈ 0.006 after 100 steps, so the continue arm clears its own history within about a hundred
steps; for the same reason neither the state dropped in the reset arm nor its 200 steps of warmup can
explain a difference between the arms at the end, only the weights can.

**The criterion,** set now; hints scored at their argmax with uniform retries. An arm passes if at least 2 of
3 C1 seeds each meet all three conditions:
- the retry's success on matched failures ≥ 0.75 (the pilot's C1 head: 0.457 / 0.456 / 0.462; avoiding A₁
  alone gives ½, the keep revision 1);
- the retry's success on mismatched failures ≥ that seed's pilot value − 0.03: the pilot's C1 values are
  0.472 / 0.468 / 0.480, the thresholds **0.442 / 0.438 / 0.450** (the oracle's: **0.221 / 0.220 / 0.221**,
  a nearly empty condition). This guards against favoring A and avoiding A₁ everywhere, which solves every
  match and fails every mismatch;
- disabling the favorite lowers overall success by ≥ 0.05 (under uniform retries this nearly follows from
  the first; kept as a check).

**The readings** (the C1 head sets):

| Continue | Reset | Reading | Next |
|---|---|---|---|
| Fails | Passes | The saved favorite was stuck, in its weights | Fresh training with the favorite's probability logged from step 0 shows when and why |
| Passes | Passes, with p_A at the restart below a tenth of 1/2049 | Stuck, then freed within the extra steps (by the gradient or by weight decay) | As in the first row |
| Passes | Passes, with p_A at the restart at least a tenth of 1/2049 | Too little training | Longer training; the mix doesn't matter |
| Fails | Fails | Blocked, most likely because the favorite can't use the match | Check 1's probe split and its per-kind probabilities say where; reweighting won't help |
| Passes | Fails | None of the three: the saved state helped | Record it and look before reading anything |

p_A at the restart is check 1's arithmetic mean on matched failures, C1, below a tenth of 1/2049 in at least 2
of 3 seeds. Weight decay alone can free a stuck favorite in the continue arm (0.1 at 1e-3 shrinks W_q and W_k
by about e⁻¹ over 10,000 steps when nothing opposes it), which is why the second row splits on it. The oracle
head sets are a control for conditioning: their o″ carries no match (probe 0.50), so their favorite can only
favor A everywhere, which costs (−⅓ with their constant avoid A₁); it should stay unlearned in both arms. If
the oracle improves, check whether it learned to tell the types apart before reading anything.

**Predictions** (the doc's), set before results:
- **Check 1, C1:** the "everywhere" slope is positive in all three seeds, with the disfavorite's probability
  on A on mismatched failures ≥ 0.8 on average; p_A on matched failures (arithmetic mean) is below a tenth of
  1/2049. Read in all three seeds. The probe split and the ratio of p_A between the kinds are readings, with
  no prediction.
- **A sanity check, not a prediction:** the matched slope is ≥ 0.9 in all three seeds (nearly an identity:
  it holds whenever the favorite sits on empty).
- **Check 1, oracle:** the "everywhere" slope is negative in all three seeds.
- **Check 2, C1:** continue fails and reset passes; the reset arm also reaches ≥ 0.70 overall (in at least 2
  of 3 seeds; a prediction, not part of the criterion).
- **Check 2, oracle:** neither arm passes.

**Commands** (check 1; the bench; the three jobs, independent of check 1):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrF_check1 --time=00:30:00 slurm/extrap.sbatch hint_favorite \
    --check1 checkpoints/extrap/blrH_uniform_s0 checkpoints/extrap/blrH_uniform_s1 checkpoints/extrap/blrH_uniform_s2
sbatch -p "${PART:-l40s}" -J extrap_blrF_bench --time=00:20:00 slurm/extrap.sbatch hint_favorite \
    --source checkpoints/extrap/blrH_uniform_s0 --bench_steps 200
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrF_s$s --time=01:30:00 slurm/extrap.sbatch hint_favorite \
        --source checkpoints/extrap/blrH_uniform_s$s --run_name blrF_s$s
done
python -m looped_lm.extrap.hint_favorite --report checkpoints/extrap/blrH_uniform_s? checkpoints/extrap/blrF_s?
```

### Result (every arm fails in 0 of 3: the fourth reading, blocked)

All three jobs completed their 10,000 steps; check 1 ran on all three pilots (optimizer step 10,000 in
both head sets). No condition had R < 10⁻⁶; check 1's overall scores equal result.json's.

**Check 1,** as produced (`hint_favorite --report`; pilot step 10,000, the 2,000 score trees; p_A × 2049
the arithmetic mean, the geometric mean in parentheses):

| head set | slope, match / mismatch | everywhere | logit gradient, match / mismatch | p_A × 2049, match / mismatch; ratio | disfavorite: on A (mismatch), on A₁ (match) | probe A: pooled / match / mismatch |
|---|---|---|---|---|---|---|
| C1 s0 | +1.000 / −0.124 | +0.251 | 7.2e-4 / −6.3e-5 | 2.93 (0.14) / 1.56 (0.30); 1.88 | 0.859, 0.833 | 0.535 / 0.144 / 0.920 |
| C1 s1 | +0.998 / −0.137 | +0.242 | 1.07e-3 / −8.0e-5 | 5.59 (0.14) / 2.25 (0.32); 2.48 | 0.852, 0.831 | 0.519 / 0.138 / 0.900 |
| C1 s2 | +1.003 / −0.089 | +0.275 | 3.8e-4 / −2.8e-5 | 0.79 (0.22) / 0.59 (0.33); 1.34 | 0.896, 0.851 | 0.538 / 0.136 / 0.941 |
| oracle s0 | +1.000 / −0.996 | −0.331 | 1.4e-4 / −1.4e-4 | 0.30 (0.03) / 0.30 (0.03); 1.00 | 0.003, 0.920 | 0.265 / 0.266 / 0.266 |
| oracle s1 | +1.045 / −0.998 | −0.317 | 2.4e-4 / −2.4e-4 | 0.48 (0.10) / 0.48 (0.10); 1.00 | 0.001, 0.926 | 0.247 / 0.249 / 0.245 |
| oracle s2 | +1.000 / −0.998 | −0.332 | 4.2e-4 / −4.4e-4 | 0.90 (0.17) / 0.90 (0.16); 1.00 | 0.002, 0.925 | 0.140 / 0.141 / 0.140 |

**Check 2,** as produced (the 2,000 score trees at step 20,000; overall / matched retries (≥ 0.75) /
mismatched retries (≥ the seed's threshold)):

| head set | s0 | s1 | s2 | p_A × 2049 on matches, restart → end (s0 / s1 / s2) |
|---|---|---|---|---|
| C1 continue | 0.601 / 0.447 / 0.478 | 0.607 / 0.461 / 0.483 | 0.606 / 0.466 / 0.480 | 2.93 → 4.78 / 5.59 → 8.13 / 0.79 → 3.54 |
| C1 reset | 0.603 / 0.455 / 0.479 | 0.606 / 0.460 / 0.483 | 0.605 / 0.465 / 0.478 | 1.00 → 4.39 / 1.00 → 6.61 / 1.00 → 1.34 |
| oracle continue | 0.497 / 0.485 / 0.251 | 0.498 / 0.490 / 0.251 | 0.613 / 0.473 / 0.490 | 0.30 → 0.34 / 0.48 → 0.43 / 0.90 → 2.50 |
| oracle reset | 0.496 / 0.485 / 0.251 | 0.497 / 0.487 / 0.251 | 0.614 / 0.474 / 0.491 | 1.00 → 0.36 / 1.00 → 0.43 / 1.00 → 1.19 |

- **Every arm meets the criterion in 0 of 3 seeds.** Disabling the favorite changes nothing in all
  twelve head sets (drop 0.000); its argmax is empty everywhere. The matched retries stay at
  0.44–0.47 at every check in all four C1 head sets.
- **The restart's p_A** (C1, check 1's arithmetic mean on matched failures) is 2.93 / 5.59 / 0.79
  × 1/2049, not below a tenth of 1/2049 in any seed.

**Check 1 on the final weights** (step 20,000, the 2,000 score trees), the probe for A on o″ split by
match status, pooled / match / mismatch:

| head set | s0 | s1 | s2 |
|---|---|---|---|
| C1 continue | 0.547 / 0.171 / 0.935 | 0.546 / 0.153 / 0.942 | 0.519 / 0.151 / 0.931 |
| C1 reset | 0.545 / 0.143 / 0.926 | 0.542 / 0.152 / 0.944 | 0.520 / 0.145 / 0.921 |
| oracle continue | 0.247 / 0.245 / 0.247 | 0.220 / 0.223 / 0.221 | 0.532 / 0.136 / 0.966 |
| oracle reset | 0.265 / 0.266 / 0.264 | 0.209 / 0.208 / 0.207 | 0.529 / 0.136 / 0.963 |

The split is unchanged by 10,000 more steps, in both arms: in every C1 head set and in the oracle on
s2, A reads on mismatched failures (0.92–0.97) and at about chance on matched ones (0.14–0.17, chance
1/7). The mismatched slope at the end is −0.08 to −0.10 (C1) and −0.04 to −0.05 (the oracle on s2).

**The predictions:** four of seven met, three missed; the sanity check held.

| | Prediction | Result |
|---|---|---|
| Check 1, C1 | The "everywhere" slope is positive | **Met:** +0.251 / +0.242 / +0.275 |
| Check 1, C1 | The disfavorite on A on mismatched failures ≥ 0.8 on average | **Met:** 0.859 / 0.852 / 0.896 |
| Check 1, C1 | p_A on matched failures below a tenth of 1/2049 | **Missed:** 2.93 / 5.59 / 0.79 × 1/2049 (geometric 0.14 / 0.14 / 0.22) |
| Sanity check | The matched slope ≥ 0.9 | **Held:** 1.000 / 0.998 / 1.003 |
| Check 1, oracle | The "everywhere" slope is negative | **Met:** −0.331 / −0.317 / −0.332 |
| Check 2, C1 | Continue fails and reset passes | **Missed:** both fail, 0 of 3 |
| Check 2, C1 | Reset reaches ≥ 0.70 overall | **Missed:** 0.603 / 0.606 / 0.605 |
| Check 2, oracle | Neither arm passes | **Met** |

**The reading,** the fourth row: blocked. o″ carries A on mismatched failures (probe 0.90–0.94) and not
on matched ones (0.14, chance 1/7). So the favorite can name A only where favoring it costs (slope −0.09
to −0.14), not where it pays (+1). A fresh favorite doesn't learn either (the reset arm), so the saved
weights aren't what holds it.

**Untested,** a reading of the mechanism: the merge follows the disfavorite's needs (A on a mismatch,
where the disfavorite avoids it; A₁ on a match), and the push to carry A on matches comes through the
favorite's logit for A, so it scales with p_A (≈ 10⁻³).

**Two corrections** to the pilot's record (step 1, above):
- **The pooled probe for A** with C1's merge under the uniform walker (0.52–0.54) was a mixture of 0.14
  on matched failures and 0.90–0.94 on mismatched ones, not a probe that understates what the
  projection reads. (The deterministic heads' probes weren't split.)
- **"The failure lies in naming, not in the merge"** is wrong for the favorite: on matched failures,
  where favoring A pays, o″ doesn't carry A.

**The oracle on s2 learned the match** in both arms: the reset arm between steps 14,000 and 15,000
(overall 0.510 → 0.602), the continue arm between 14,500 and 16,000 (0.497 → 0.601). Its match probe on
o″ went from 0.50 in the pilot to 0.90 / 0.91 at the end, and one feedback head now attends to h₁
(0.45, against 0.00–0.02 in the pilot; C1's: 0.46). It then made the avoid-only policy (avoid A₁ on a
match in 0.90, A on a mismatch in 0.95–0.96), overall 0.613 / 0.614, with the favorite unused (drop
0.000). The oracle on s0 and s1 stayed at the constant policy (match probe 0.50).

**A discrepancy, which changes no reading:** on s1, check 1 (its own job) gives C1's p_A × 2049 on
matched failures as 5.587, and the training job's restart gives 5.349 for the same weights. On s1 and s2
every other check 1 quantity, in both head sets, differs between the two jobs in the third or fourth
digit; on s0 they are identical. On the CPU the test makes them equal exactly, so this looks like GPU
numerics differing between the jobs (the GPU types weren't checked); the arithmetic mean magnifies it,
being dominated by a few conditions with large p_A. The report uses check 1's value.

### A mechanism check: attention to h₁ by match status (the prediction holds in all eleven head sets)

From existing weights, no training (`hint_favorite --attention`). Each feedback head's attention to h₁
(the entry carrying A and its type), split by match status: the mean over the visited score trees'
matched conditions and over their mismatched ones, all five entries (null, h₁, h₂, h₃, the outcome)
reported. For the uniform C1 heads (the pilot's at step 10,000 and both arms at step 20,000, s0–s2) and
the oracle on s2 at step 20,000 (both arms); the other head sets are computed and kept in the file,
not read.

**Prediction,** set before computing: for the head that attends to h₁ (of the two, the one with the
larger attention to h₁ over all conditions), attention to h₁ is below 0.1 on matched failures and above 0.8 on mismatched ones. If so, that is the routing behind the probe
split (A reaches o″ through h₁ only on mismatches). Recorded either way.

**Commands** (one job; the pooled attention is checked against result.json's):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrF_attention --time=00:45:00 slurm/extrap.sbatch hint_favorite \
    --attention checkpoints/extrap/blrF_s0 checkpoints/extrap/blrF_s1 checkpoints/extrap/blrF_s2
python -m looped_lm.extrap.hint_favorite --report checkpoints/extrap/blrF_s?
```

**Result,** as produced (`hint_favorite --report`; the 2,000 score trees; the head on h₁: all / match /
mismatch; the other head: all four conditions):

| head set | s0 | s1 | s2 | the other head on h₁ |
|---|---|---|---|---|
| C1, the pilot (step 10,000) | 0.441 / 0.005 / 0.877 | 0.431 / 0.003 / 0.858 | 0.463 / 0.012 / 0.914 | 0.007–0.015 |
| C1 continue (step 20,000) | 0.453 / 0.011 / 0.896 | 0.465 / 0.012 / 0.917 | 0.459 / 0.006 / 0.911 | 0.011–0.012 |
| C1 reset (step 20,000) | 0.454 / 0.011 / 0.897 | 0.463 / 0.011 / 0.914 | 0.455 / 0.007 / 0.902 | 0.012–0.018 |
| oracle continue (step 20,000) | | | 0.449 / 0.002 / 0.896 | 0.011 |
| oracle reset (step 20,000) | | | 0.452 / 0.002 / 0.903 | 0.007 |

- **The prediction holds in all eleven:** attention to h₁ is 0.002–0.012 on matched failures and
  0.858–0.917 on mismatched ones. The head on h₁ is head 1 for C1 on s0 and s1 and head 0 on s2; head 1
  for the oracle on s2.
- **On matched failures that head attends to the null entry:** 0.88–0.96 for C1; 0.76 / 0.80 for the
  oracle on s2, with 0.18 / 0.20 on the outcome. On mismatched failures null takes 0.08–0.12.
- **The other head doesn't depend on the match:** it attends to h₃ and h₂ (h₃ 0.82–0.89 for C1) with
  the same weights on both kinds (within 0.003).
- **Not read** (computed, in the file): the oracle on s0 and s1, where neither head attends to h₁
  (0.003–0.016) in the pilot or either arm.
- **Checked:** the pooled attention equals result.json's within 2·10⁻⁷ for the pilot's head sets and s0's
  arms, and within 4·10⁻⁴ for s1's and s2's arms, the same seeds whose check 1 values differed between
  jobs (GPU numerics, as above).

So the routing behind the probe split is this: one feedback head reads h₁, the entry carrying A, only
on mismatched failures, and on matched ones it goes to null. A enters o″ only where the disfavorite
avoids it. The oracle on s2 learned the same routing when it learned the match.

## Hintable walker, step 1 revisited, 2: does the shared merge keep A from the favorite? (section 1 met in 11 of 11; the clone fails, 1 of 3, by another mechanism; the 2 × 2 missed, two design faults; step 4's signal met)

The reference is `docs/Shared_merge_discussion.md` (draft 3); this section records its design, criteria,
readings and predictions before any result. The pre-check found o″ carrying A on mismatched failures only
(probe 0.90–0.94, against 0.14 on matched ones, chance 1/7), routed by the feedback head on h₁, which on
matched failures attends to null. Favoring A pays where o″ lacks A (+1 on matches) and costs where it
has it (−0.09 to −0.14). Two accounts of that absence:
- **Sharing:** one merge serves both slots and its routing follows the disfavorite; a slot's score for a
  name is bilinear in o″, so the routing by match has to happen in the merge. A merge of its own would let
  the favorite route A where it pays.
- **Sign:** a slot learns to score A-content only where A is in its input, and under the original mix the
  gradient there is negative throughout (−⅓ at the start; later A is present only where it costs). An
  independent merge doesn't remove this; the balanced mix removes the early cost (slope 0).

Four pieces (`hint_merge.py`, sections 1–3; `hint_pairs.py`, section 4).

**1. Staged probes** (`hint_merge --stages`; no training; the pilot's 2,000 score trees). Along the second
merge: the record's entries h₁, h₂, h₃ (S0, probed separately), o′ (the residual into o″, the floor), each
head's output f₁, f₂ and both together (S1), W_f [f₁; f₂] (S2), g ⊙ W_f [f₁; f₂] (S3), o″ raw (S4) and
RMS-normalized (what the projections read). At each, the pilot's ridge probe for A and for A₁ on matched and
on mismatched failures (the nearest of the tree's seven names; fit on even trees, scored on odd), with the
stage's mean RMS per kind beside it: a head sending 0.002–0.012 of its attention to h₁ has an output near
zero in which a probe can still find A's direction. At S4 also the match probe; each head's attention split
by kind. **Read** on eleven head sets: the uniform C1 main head sets at step 10,000 and both C1 arms at step
20,000 (three seeds), and the oracle on s2 at step 20,000 (both arms); the other head sets are computed and
kept in `stages.json`, not read. **Reads** means ≥ 0.8 (≥ 0.9 at S0), **at chance** ≤ 0.2. A probe at chance
is evidence that a slot can't name A, not proof: a slot's score is linear in its RMS-normalized o″, the
probe regresses raw o″ onto the names' embeddings, similar function classes but not the same.

**2. The clone** (`hint_merge --mode clone`, `blrMc_s{0,1,2}`). From the uniform pilot's C1 main head set at
step 10,000: every parameter of the second merge (u, the record's norm, both heads' W_q, W_k, W_v, the null
keys, the gate, W_f) is copied into two merges, the favorite reading o″ from one and the disfavorite from the
other; each copy gets its own clone of the saved AdamW state (moments and step); the projections and their
state as saved, `empty` split by row as in the pre-check. At the restart the head computes what the saved
head did. Weight decay follows the pilot's rule on the parameter's name without its copy prefix (u, the null
keys, the empty vectors and 1-D tensors undecayed). Training: 10,000 steps with the pre-check's batches,
objective and learning rate; clipping per head set over all its parameters, the fraction of steps clipped
reported. A replica of the pre-check's continue arm trains in the same job, so the comparison is paired
within the job.

**3. Fresh training from the pilot's step 0** (`hint_merge --mode fresh`, `blrMf_s{0,1,2}`): a 2 × 2 of
{shared, independent} merge × {original, balanced} mix, one job per seed with four head sets, shared +
original the pilot's replica. Every cell starts from the pilot's own step-0 head set for that seed
(`torch.manual_seed(seed)`, a HintHeads on the CPU, W_f scaled on the step-0 batch with C1 main's input);
the independent cells copy that merge, after the scaling, into both. The balanced mix: loss weights 3/2 per
matched failure and 3/4 per mismatched one, divided by the number of visited failures as the pilot's loss
(the two kinds' total weights equal and the mean weight 1 in expectation; a batch's share of matches
varies). At the start, favoring A and avoiding A then have slope 0, favoring A₁ −½, avoiding A₁ +½.
Everything else as in the pilot: the stream from step 0, 10,000 steps, the uniform walker, C1 main.

**Logged in 2 and 3:** on the pilot's 1,000 check trees, at the start, after 100 steps and every 500, the
scores, check 1's quantities (p_A per kind among them) and the fraction of steps clipped; at the start and
every 1,000 steps, the staged probes and the attention split of each merge (a twin's two copies; a shared
head). On the score trees at the end: the scores with the criterion, held-out types, check 1, the staged
probes and the attention of each merge, and how often the favorite names A on mismatched failures.

**The criterion** (2 and 3): the pre-check's three conditions, the retry's success on matched failures ≥ 0.75,
on mismatched failures ≥ the pilot's C1 value − 0.03 (**0.442 / 0.438 / 0.450**), disabling the favorite
lowering overall success by ≥ 0.05; a head set passes if at least 2 of 3 seeds meet all three.

**Readings, the clone:** by the criterion only a pass is diagnostic, and it counts for sharing. A failure is
read through the trajectories, on the final weights' o″ (score trees): the **sign signature** is the
favorite's copy below 0.5 on A on mismatched failures with the disfavorite's copy ≥ 0.8; the **sharing
signature** is the favorite's copy above 0.2 on A on matched failures.

**Readings, the 2 × 2** (made on the three new cells; pass or fail by the criterion; the clone column says
only what each account allows):

| Account | Independent, original | Shared, balanced | Independent, balanced | Clone |
|---|---|---|---|---|
| Sharing alone | Pass | Fail | Pass | Pass or fail |
| The early push of the mix alone | Fail | Pass | Pass | Fail |
| Sign: sharing and the mix together | Fail | Fail | Pass | Fail |
| Something else | Fail | Fail | Fail | Fail |

Any other pattern is recorded and examined before it is read.

**4. Step 4's signal** (`hint_pairs --outcomes` on the six learned walkers, GPU; `hint_pairs --signal`, CPU).
The 49-pair path class of each tree's retry is saved (each tree's 4 matched failures accept keep, its 8
mismatched ones revise). At two head states, per failure, check 1's slope (R ≥ 10⁻⁶) and logit gradient
for favoring A, p_A (R_A/R − 1), in float64 whenever R > 0 (it lies between −p_A and 1 − p_A); failures with
R = 0 counted:
- **step 0:** both slots uniform over the 2,049 entries;
- **the avoid-only state:** the disfavorite on A₁ with 0.84 on matches and on A with 0.87 on mismatches
  (the means of check 1's three C1 seeds), the favorite on A at 1/2049, the rest on empty.

Under the harness mapping (a name that is never a child counts as empty), as step 4 trains; the reading uses
it. A variant, reported and not read, adds an outside class (one name absent from the prompt per tree; 64
pairs), which takes the empty class's mass but for the empty entry and X (2 of 2,043). Matched failures by
class: stable ((∅, A₁) and (A, A₁) keep), rescue ((∅, A₁) fails, (A, A₁) keeps), neither, other; mismatched
ones: blocked ((∅, A) revises, (A, A) doesn't), unblocked, neither; the fraction whose empty-hint retry
succeeds. The same means with the uniform walker's table at the same states, for scale (matched: 4.9·10⁻⁴
at both). Read on step 4's walkers, long s0 and long s1; the other four are reported, not read.

**Checks, not predictions:**
- the replicas reproduce their controls: the continue replica the pre-check's continue arm (`blrF_s*`), the
  pilot replica the pilot's result.json, overall within 0.005 (GPU numerics between jobs);
- at the avoid-only state, step 4's matched mean is at least the rescue fraction minus terms of order p_A, and
  the recorded pairs bound that fraction by keep(A, A₁) − keep(∅, A₁): 2.3% on long s0, 4.2% on long s1, so
  ≥ 47 times the uniform walker's.

**Predictions,** set before results:
- **1, in all eleven head sets read:** A reads on both kinds at S0 (h₁, ≥ 0.9); A on matched failures is at
  chance (≤ 0.2) at S1 in the output of the head that reads h₂ (the head not on h₁) and stays there (S2, S3,
  S4 raw and normalized); A on mismatched failures reads at every stage (≥ 0.8 at [f₁; f₂], S2, S3, S4 raw and
  normalized); A₁ on matched failures reads at every stage (≥ 0.9 on h₃; ≥ 0.8 at [f₁; f₂], S2, S3, S4 raw and
  normalized).
- **2:** the clone fails the criterion.
- **3:** the sign row, with low to moderate confidence: independent + balanced passes, independent + original
  and shared + balanced fail. Its signature, in at least 2 of 3 seeds: at step 5,000, A in the favorite's
  o″ at chance (≤ 0.2) on both kinds under independent + original, and still reading ≥ 0.5 on both kinds
  under independent + balanced; at the end, independent + balanced's favorite names A on at least half of
  the mismatched failures (it favors A everywhere, not only on matches).
- **4:** at step 0, on long s0 and long s1, the mean logit gradient on matched failures is at least 10 times
  the uniform walker's at step 0, under the harness mapping.

**Commands** (the benches first; sections 1 and 4 need no training; the six jobs are independent):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrM_bench_clone --time=00:15:00 slurm/extrap.sbatch hint_merge \
    --mode clone --source checkpoints/extrap/blrH_uniform_s0 --bench_steps 200
sbatch -p "${PART:-l40s}" -J extrap_blrM_bench_fresh --time=00:15:00 slurm/extrap.sbatch hint_merge \
    --mode fresh --source checkpoints/extrap/blrH_uniform_s0 --bench_steps 200
sbatch -p "${PART:-l40s}" -J extrap_blrM_stages --time=00:20:00 slurm/extrap.sbatch hint_merge \
    --stages checkpoints/extrap/blrF_s0 checkpoints/extrap/blrF_s1 checkpoints/extrap/blrF_s2
sbatch -p "${PART:-l40s}" -J extrap_blrW_outcomes --time=00:20:00 slurm/extrap.sbatch hint_pairs \
    --outcomes checkpoints/extrap/blrW_s0 checkpoints/extrap/blrW_s1 checkpoints/extrap/blrW_s2 \
    checkpoints/extrap/blrW_long_s0 checkpoints/extrap/blrW_long_s1 checkpoints/extrap/blrW_long_s2
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrMc_s$s --time=00:45:00 slurm/extrap.sbatch hint_merge \
        --mode clone --source checkpoints/extrap/blrH_uniform_s$s --run_name blrMc_s$s
    sbatch -p "${PART:-l40s}" -J extrap_blrMf_s$s --time=01:00:00 slurm/extrap.sbatch hint_merge \
        --mode fresh --source checkpoints/extrap/blrH_uniform_s$s --run_name blrMf_s$s
done
# after the fetch (CPU)
python -m looped_lm.extrap.hint_pairs --signal checkpoints/extrap/blrW_s? checkpoints/extrap/blrW_long_s?
python -m looped_lm.extrap.hint_pairs --report checkpoints/extrap/blrW_s? checkpoints/extrap/blrW_long_s?
python -m looped_lm.extrap.hint_merge --report checkpoints/extrap/blrF_s? checkpoints/extrap/blrMc_s? checkpoints/extrap/blrMf_s?
```

**Cost:** sections 1 and 4 about a minute each; the clone jobs about 15–20 minutes each (the pre-check's
four head sets ran at 87–118 ms per step); the 2 × 2 jobs about 20–30 minutes each; about 2 GPU-hours in all.

### Result (section 1 met in 11 of 11; the clone fails, 1 of 3, by another mechanism; the 2 × 2 missed, two design faults; step 4's signal met)

All ten jobs completed (the benches: the clone 82 ms per step, the 2 × 2 98 ms); the signal ran on the CPU.
Output of `hint_merge --report` and `hint_pairs --signal`, as produced.

**Section 1, the staged probes: the prediction holds in all eleven head sets.** Ranges over the eleven
(matched / mismatched; the score trees):

| stage | A | A₁ | RMS |
|---|---|---|---|
| h₁ | 0.999–1.000 / 0.999–1.000 | 0.128–0.131 | 2.61–2.87 |
| h₃ | 0.131–0.135 | 1.000 / 1.000 | 1.84–2.03 |
| the head on h₁ | 0.151–0.186 / 0.927–0.996 | 0.212–0.493 / 0.117–0.147 | 0.082–0.237 / 1.92–2.45 |
| the head reading h₂ | 0.124–0.184 / 0.127–0.185 | 0.891–0.944 / 0.891–0.943 | 1.04–1.44 on both |
| [f₁; f₂] | 0.138–0.194 / 0.908–0.985 | 0.891–0.944 / 0.894–0.943 | |
| S4 normalized | 0.136–0.172 / 0.905–0.973 | 0.896–0.951 / 0.766–0.923 | 1 |

A is lost at the attention. The head on h₁ has an output RMS of 0.082–0.237 on matched failures (0.237 on
s1's pilot head set, the others 0.082–0.126), against 1.92–2.45 on mismatched ones, so its output on matches
is near zero. The head reading h₂ carries no A on either kind; it carries A₁. Nothing downstream adds A back.

**Section 2, the clone fails the criterion, 1 of 3; the prediction met.** The 2,000 score trees at step
20,000; overall / matched retries (≥ 0.75) / mismatched retries (≥ the seed's threshold); the drop with the
favorite off; the favorite naming A on mismatched failures; the fraction of steps clipped; A in o″ (S4):

| seed | head set | overall / match / mismatch | drop | meets | names A (mismatch) | clipped | A in o″: match / mismatch |
|---|---|---|---|---|---|---|---|
| s0 | clone | 0.610 / 0.480 / 0.480 | 0.006 | no | 0.057 | 0.241 | favorite 0.400 / 0.394; disfavorite 0.155 / 0.942 |
| s0 | continue | 0.603 / 0.456 / 0.478 | 0.000 | no | 0.002 | 0.235 | 0.158 / 0.933 |
| s1 | clone | 0.608 / 0.469 / 0.482 | 0.002 | no | 0.022 | 0.230 | favorite 0.398 / 0.403; disfavorite 0.147 / 0.945 |
| s1 | continue | 0.607 / 0.461 / 0.483 | 0.000 | no | 0.004 | 0.223 | 0.153 / 0.942 |
| s2 | clone | 0.691 / 0.811 / 0.475 | 0.082 | **yes** | 0.532 | 0.273 | favorite 0.987 / 0.987; disfavorite 0.148 / 0.943 |
| s2 | continue | 0.606 / 0.466 / 0.480 | 0.000 | no | 0.002 | 0.208 | 0.151 / 0.931 |

The mechanism given for the failure was wrong. Under the sign account the favorite's copy keeps A out of
o″ on matched failures; it carried A there above chance in all three seeds (0.40 / 0.40 / 0.99 at the end).
On s2 it learned to favor A everywhere: A in both kinds' o″, and A named on 53% of mismatched failures. Both signatures as defined hold on s0 and s1 (the sign
signature on s0 and s1, the sharing signature on all three), so they don't separate the accounts.

Trajectories (the 1,000 check trees; A in each copy's o″, matched / mismatched):

| seed | the favorite's copy: step 10,000 / 11,000 / 12,000 / 14,000 / 16,000 / 20,000 | the disfavorite's copy on mismatched failures |
|---|---|---|
| s0 | 0.13/0.89, 0.22/0.64, 0.26/0.25, 0.22/0.22, 0.27/0.27, 0.31/0.32 | 0.89–0.94 throughout |
| s1 | 0.16/0.89, 0.25/0.67, 0.25/0.37, 0.20/0.22, 0.26/0.25, 0.27/0.26 | 0.93–0.95 |
| s2 | 0.13/0.89, 0.15/0.23, 0.19/0.17, 0.50/0.50, 0.86/0.86, 0.96/0.94 | 0.86–0.91 |

In every seed the favorite's copy lost A on mismatched failures within 2,000 steps (to 0.23 on s2 within
1,000) and from then on carried it equally on both kinds, so its A was never routed by match. On s0 and s1
it stayed at 0.2–0.33. On s2 it rose from step 13,000–14,000 to 0.96. The matched retries followed
with a lag: 0.46 through step 13,000, then 0.51 at 16,000, 0.65 at 18,000 and 0.79 at 20,000 (check
trees), with the favorite-off drop 0.077.

The continue replica minus its control (`blrF_s*`'s continue arm): s0 +0.0023 overall (matched +0.0086), s1
and s2 0.0000. The check holds.

**Section 3, the 2 × 2: the sign row and its signatures missed.** By the criterion only independent + original
on s2 meets all three conditions; no cell passes (≥ 2 of 3). The report's reading is "something else"
(F, F, F), and the sign signatures hold in 0 of 3 seeds. Neither result can be read as designed, because of
two faults in the design:

- **The balanced mix zeroed the start slope for avoiding A, which removed the push that starts the match.**
  The plan stated the slope (favoring A and avoiding A 0 at the start) but didn't follow it to the
  disfavorite. All six balanced head sets stayed on the no-match plateau (mismatched retries 0.250–0.251;
  A in the disfavorite's or the shared o″ 0.14–0.24 on both kinds at the end), so that column doesn't test
  the favorite.
- **The fresh replica failed its check on s0 and on s1.** s0 never learned the match: mismatched retries
  0.250–0.252 at every check from step 0 to 10,000, where the pilot on s0 left the plateau between steps
  1,000 and 4,000. It is −0.104 overall from the pilot (matched +0.027, mismatched −0.222). s1 is +0.0081
  overall, beyond the 0.005 tolerance; s2 is −0.0010 and holds. None of s0's four cells learned the match,
  so seed 0 compares nothing.

Per cell and seed: "learned the match" means mismatched retries off the 0.25 plateau (0.47–0.48 against
0.250–0.251, no case between) with A in the disfavorite's or the shared o″ on mismatched failures ≥ 0.9
at the end (0.919–0.951, against 0.14–0.28). The scores are on the score trees at step 10,000. A in the
favorite's o″ (the shared o″ in the shared cells; S4; the check trees), matched / mismatched, is given at
steps 0 / 2,000 / 5,000 / 10,000:

| seed | cell | learned the match | overall / match / mismatch | meets | clipped | A in the favorite's o″ |
|---|---|---|---|---|---|---|
| s0 | shared, original | no | 0.496 / 0.484 / 0.251 | no | 0.024 | 0.64/0.63, 0.20/0.21, 0.22/0.22, 0.21/0.20 |
| s0 | shared, balanced | no | 0.496 / 0.484 / 0.250 | no | 0.048 | 0.64/0.63, 0.18/0.17, 0.18/0.18, 0.16/0.16 |
| s0 | independent, original | no | 0.495 / 0.481 / 0.251 | no | 0.024 | 0.64/0.63, 0.23/0.23, 0.61/0.62, 0.71/0.68 |
| s0 | independent, balanced | no | 0.497 / 0.488 / 0.250 | no | 0.048 | 0.64/0.63, 0.26/0.27, 0.39/0.38, 0.36/0.35 |
| s1 | shared, original | yes | 0.606 / 0.459 / 0.483 | no | 0.202 | 0.28/0.28, 0.18/0.70, 0.18/0.94, 0.17/0.95 |
| s1 | shared, balanced | no | 0.496 / 0.482 / 0.251 | no | 0.054 | 0.28/0.28, 0.17/0.17, 0.19/0.17, 0.19/0.20 |
| s1 | independent, original | yes | 0.607 / 0.466 / 0.481 | no | 0.203 | 0.28/0.28, 0.32/0.32, 0.26/0.26, 0.29/0.30 |
| s1 | independent, balanced | no | 0.497 / 0.487 / 0.251 | no | 0.058 | 0.28/0.28, 0.18/0.20, 0.26/0.25, 0.68/0.70 |
| s2 | shared, original | yes | 0.604 / 0.469 / 0.474 | no | 0.189 | 0.54/0.56, 0.18/0.45, 0.12/0.87, 0.17/0.87 |
| s2 | shared, balanced | no | 0.496 / 0.483 / 0.251 | no | 0.043 | 0.54/0.56, 0.14/0.14, 0.16/0.16, 0.13/0.13 |
| s2 | independent, original | yes | 0.681 / 0.788 / 0.468 | **yes** (drop 0.077) | 0.236 | 0.54/0.56, 0.65/0.66, 0.84/0.83, 0.95/0.93 |
| s2 | independent, balanced | no | 0.496 / 0.485 / 0.250 | no | 0.041 | 0.54/0.56, 0.42/0.41, 0.46/0.45, 0.38/0.35 |

The two cells that learned the match and have an independent favorite behave like the clone:
- On s2 the favorite carries A on both kinds and names it on 56% of mismatched failures.
- On s1 it carries A on neither kind (0.26–0.32).

The cells on the plateau favor A where they can't use it (the independent favorite at 0.68–0.71 on both
kinds on s0 and s1, with no match to exploit). Clipping follows the match: 0.19–0.24 in the cells that
learned it, 0.02–0.06 in the others.

**GPU types** (from the node each job ran on, as the slurm logs record it; the logs have no device line):

| jobs | GPU |
|---|---|
| the uniform pilot (`blrH_uniform_s0/s1/s2`) | L40S, all three |
| the 2 × 2 (`blrMf_s*`) and the clone (`blrMc_s*`) | H100 PCIe, all six |
| the pre-check (`blrF_s*`) | L40S on s0; H100 PCIe on s1 and s2 |

The replicas track this:
- The continue replica is exact where it ran on its control's GPU type (s1, s2) and +0.0023 where it
  didn't (s0).
- Every fresh replica ran on a type other than the pilot's, and all three differ from it (one by falling
  into the other basin).

This is consistent with GPU numerics deciding the match-learning fork, not a demonstration of it.

**Section 4, step 4's signal: the prediction met; the check holds.** The harness mapping; the logit gradient
on matched failures × the uniform walker's (4.9·10⁻⁴); the rescue fraction against its lower bound from the
pairs:

| walker | step 0 | avoid-only state | step 0, outside variant | avoid-only, outside | rescue (bound) | R = 0 at step 0 |
|---|---|---|---|---|---|---|
| long s0 (read) | **19.1×** | **52.5×** | 12.3× | 54.5× | 2.5% (≥ 2.3%) | 3 |
| long s1 (read) | **32.1×** | **89.9×** | 22.5× | 80.1× | 4.3% (≥ 4.2%) | 10 |
| main s0 | 40.0× | 114.4× | 27.5× | 108.5× | 5.6% | 5 |
| main s1 | 52.5× | 118.8× | 37.5× | 118.9× | 5.7% | 16 |
| main s2 | 93.1× | 328.2× | 78.9× | 276.0× | 15.4% | 21 |
| long s2 | 24.4× | 78.4× | 23.3× | 89.4× | 3.7% | 19 |

The outside variant is reported, not read. On mismatched failures the mean logit gradient is −2.6·10⁻⁴ and
−2.7·10⁻⁴ at step 0 on the read walkers. The empty-hint retry revises 0.1% or less of mismatched failures.
The re-decoded outcomes reproduce pairs.json's best fixed policy exactly on four walkers (s2 0.979 against
0.9792, long s2 0.9832 against 0.9827) and the 49 pairs' rates within 0.005 of pairs_restricted.json.

**The tally:**
- Sections 1, 2 and 4: met (section 2 with its mechanism wrong).
- Section 3: the sign row and its signatures missed.
- The checks: the continue replica held; the fresh replica failed on two seeds; the avoid-only signal held
  (≥ 47×).

## Hintable walker, step 4: learned named hints with the learned walker (the criterion fails on both seeds; predictions 1, 4, 5 met; the fork did not appear)

`docs/Hintable_walker_proposal.md`, step 4, is the reference. This section records the design, the revision of the rule
for step 4's walkers, the criterion and the predictions, before any result. Code: `hint_learned.py`.

**The rule, revised before any result: three replicates per walker.** Step 4 uses `blrW_long_s0` and `blrW_long_s1`
under the recorded rule (seed 2 left out). Each walker trains three replicates of the head, head seeds s, s + 100 and
s + 200; replicate 0 starts from the pilot's initialization (`torch.manual_seed(s)`, then W_f scaled on the run's
step-0 batch with each head set's input, as the pilot did on its own). A walker seed passes if at least 2 of its 3
replicates meet the criterion; both walker seeds must pass. **The reason:** the 2 × 2's replicas showed the
match-learning fork. The fresh replica on s0 never left the no-match plateau where the pilot on s0 did, from the same
initialization, and the two runs differed in the GPU they ran on. With one run per seed, the fork could decide the
criterion. All step-4 jobs run on L40S, the pilot's type; each records its device's name in config.json and refuses
to run on another GPU.

**The head and the walker.** The pilot's head (the stage A walker and C1's merge frozen; the second merge and the two
projections trained; the pilot's 8 head sets, {oracle, C1} × {main, req_off, obs_off, both_off}; its schedule, AdamW,
clipping, 10,000 steps, batch 128). The learned walker, frozen, does the retry:
- **The labels.** The learned walker's first attempt (its greedy walk from X with empty hints) defines A and A₁, as in
  step 3; B is X's other child, A₂ A's other child, B₁ and B₂ B's children in edge order. The record is the stage A
  walker teacher-forced along X → A → A₁, with the query naming that A. A tree whose first walk is invalid has no
  record. It is out of the loss, and in the scores it is a failure of all 16 combinations.
- **P_W from the greedy retry under the harness mapping.** Each name that is no child of the tree's six (X among them)
  maps to empty. For each of the 49 class pairs, P_W is 1 for the leaf the retry reaches when its whole path is keep
  (X → A → A₂) or revise (X → B → B₁ or B₂), and 0 otherwise. The objective is the pilot's, J = log Σ P_f P_d
  mean_{t∈T} P_W(t | pair), with T by the arm, now with a table per failure. A failure where no pair reaches T has no
  finite J for any head: it is out of the loss and counted.
- **Without the mapping (reported, not read).** Two more head sets, oracle main and C1 main, train on 8 classes: the
  outside class O (every name but the tree's six, X and the empty entry) stands on one outside name per tree, through
  the 64 pairs' greedy retries; the empty class is the empty entry and X. The outside name is fixed per pool tree
  (`hint_pairs.outside_name`), not redrawn each step as planned: the pool fixes it. At the end, every head set's
  argmax hints also go through the walker as they are (a name as its token, the empty entry as the empty hint),
  scored as under the mapping.

**The pool.** The outcomes job ran 6 walkers × 2,000 trees × 65 queries in 59 s on an H100 PCIe, loading included:
at least 13,000 queries per second. A training step needs 128 × 50 queries (the first attempt and the 49 pairs; 65 with
the outside class), about 0.5 s on that GPU, against the pilot's whole step of 0.13 s on L40S. Computed live, the
retries would dominate, so they are computed once per walker on a fixed pool:
- the first 262,144 episodes of the pilot's training stream for the seed (failures, `hint_data`): the walker's first
  attempt and its greedy retries under the 49 + 15 pairs. This is exact, since the greedy retry depends only on the
  tree and the pair;
- one pool per walker (`blrLpool_s0`, `blrLpool_s1`), shared by its three replicates;
- training draws batches from it, a permutation per epoch seeded by the replicate's head seed. Each failure is used
  10,000 × 128 / 262,144 ≈ 4.9 times (with the same latents, types and requirement each time).

The bench (live tables) measures the L40S throughput and projects the pool's time.

**Logged** (the 1,000 check trees, relabeled by the walker):
- at the start, after 100 steps and every 500: per head set, the scores under the mapping, the class each slot names
  per condition (A₂ among them), whether it has left the no-match plateau, the fraction of steps clipped, and check 1's
  quantities on the per-tree tables (the favorite's p_A × 2049 per kind, the slope and the logit gradient);
- at the start and every 1,000 steps: the staged probes of the main head sets (section 1's stages, A, A₁ and A₂ per
  kind with the RMS) and the attention split by match status.

At the end (the 2,000 score trees, and as many with held-out types): the same, the criterion, the slot ablations,
the modal policy, and the run without the mapping. A₂ (at S0, h₂ among the stages, and in the class counts) is
reported, with no prediction.

**Leaving the no-match plateau,** set before training from the outcome tables (`pairs_outcomes.json`, the score
trees). On these walkers the empty-hint replay fails on mismatches: (empty, empty) revises 0.0005 / 0.0000 of trees.
Avoiding A₁ keeps 0.971 / 0.949 and revises 0.025 / 0.043; avoiding A revises 0.994 / 0.989 and keeps 0.000. A head
whose hints don't depend on the match uses the same mixture of pairs on both kinds. So its fraction of matched failures
whose retry keeps, plus its fraction of mismatched failures whose retry revises, is at most the best single pair's
keep + revise: **0.997** (long s0) and **0.993** (long s1). A head that uses the match reaches about 1.98.
- A head set **has left the plateau** at the first check (argmax hints, check trees) where that sum is ≥ 1.5.
- A main head set that hasn't left it by step 3,000 is classified "no match". It is reported, it counts against the
  criterion, and it is out of predictions 2–4, where the question isn't posed.

**Pre-check: the walker's ceilings with a perfect head** (`hint_learned --ceilings`; `pairs_outcomes.json`, the
re-decoded score trees, whose pair rates differ from `pairs_restricted.json` by up to 0.005). Retries are (4 keep +
8 revise) / 12; overall is (4 valid + 4 keep + 4 revise) / 16; a matched group keeps under the match pair and revises
under the mismatch pair, and an invalid first walk fails. Long s0 / long s1:

| policy | match; mismatch | retries | overall | matched groups |
|---|---|---|---|---|
| best over {empty, A, A₁} | favor A, avoid A₁; favor empty, avoid A | 0.9947 / 0.9897 | 0.7471 / 0.7438 | 0.9915 / 0.9850 |
| best over {empty, A, A₁}, the favorite not A | favor empty, avoid A₁; favor empty, avoid A | 0.9863 / 0.9755 | 0.7409 / 0.7331 | 0.9665 / 0.9430 |
| best over {empty, A, A₁, A₂} | favor A, avoid A₁; favor A₂ (s0) or empty (s1), avoid A | 0.9953 / 0.9897 | 0.7474 / 0.7438 | 0.9925 / 0.9850 |
| best over {empty, A, A₁, A₂}, the favorite not A | favor empty, avoid A₁; favor A₂ (s0) or empty (s1), avoid A | 0.9870 / 0.9755 | 0.7411 / 0.7331 | 0.9675 / 0.9430 |
| avoid-only | favor empty, avoid A₁; favor empty, avoid A | 0.9863 / 0.9755 | 0.7409 / 0.7331 | 0.9665 / 0.9430 |
| favor A₂, avoid A₁ on matches; avoid A | favor A₂, avoid A₁; favor empty, avoid A | 0.9785 / 0.9633 | 0.7350 / 0.7240 | 0.9430 / 0.9060 |

First walks valid: 0.9985 / 0.9950. The walker allows the criterion without the favorite: avoid-only reaches matched
groups 0.97 / 0.94 and overall 0.74 / 0.73. Favoring A₂ on matches is worse than favoring nothing on both walkers.
The restricted best's matched-group ceiling is ≥ 0.92 on both, so prediction 6 stands as planned.

**The criterion,** read separately on oracle main and C1 main: overall ≥ 0.70 and matched groups ≥ 0.90, an invalid
first walk counted as a failure; by the revised rule above. The controls: if one reliably exceeds 0.50, check for
leakage before interpreting.

**Predictions,** set before results. A prediction about main head sets is evaluated per (walker, head set) by the
majority of its replicates; for 2–4, among the replicates that left the plateau. It is met if it holds for every
(walker, head set).
1. Every main head set (oracle main, C1 main) in every replicate leaves the no-match plateau by step 2,000. Under
   the 0/1 tables the empty-hint retry revises ≤ 0.1% of mismatched failures, so avoiding A carries close to the whole
   gradient on mismatched failures from step 0.
2. **The block survives the larger signal** (low confidence). In oracle main and C1 main:
   - the favorite names A on fewer than 10% of matched failures at the end;
   - A in o″ on matched failures is at chance (≤ 0.2) at every probe from step 2,000 on;
   - the head on h₁ has an output RMS on matched failures below a quarter of its RMS on mismatched ones (section 1:
     0.04–0.12 of it).

   **An earlier reading predicted the opposite** (the favorite names A on matched failures). The fresh-cell table
   undercuts that reading. A entered the favorite's own merge with zero
   or negative gain (independent + original on s0, independent + balanced on s1, both kinds at 0.68–0.71 with no match
   to use), and it stayed low on s1 with the match learned (0.26–0.32).
3. Low confidence: the favorite's p_A × 2049 on matched failures rises above its step-0 value at some check by step
   1,000, before the disfavorite's routing forms, and ends (step 10,000) below that maximum.
4. C1 main: disabling the favorite lowers overall by ≤ 0.01.
5. C1 main: overall ≥ 0.70 and matched groups < 0.90 on both seeds. This repeats the pilot's deterministic C1 result
   (0.79–0.87), now times the walker's own shortfall.
6. Oracle main (low confidence): overall ≥ 0.70 and matched groups ≥ 0.90 on both seeds.
7. Every control within 0.02 of 0.50 overall; held-out types within 0.02 of trained types (oracle main, C1 main), in
   every run.
8. The run without the mapping: reported, with no prediction.

**Commands** (the bench first; the two pools; the six training jobs once both pools are complete). Every job refuses a
GPU other than L40S, so submit with `PART` unset or set to `l40s`:

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrL_bench --time=00:20:00 slurm/extrap.sbatch hint_learned \
    --walker checkpoints/extrap/blrA_s0 --c1 checkpoints/extrap/blrC_c1_main_s0 \
    --hint_walker checkpoints/extrap/blrW_long_s0 --seed 0 --bench_steps 50
for s in 0 1; do
    sbatch -p "${PART:-l40s}" -J extrap_blrLpool_s$s --time=01:30:00 slurm/extrap.sbatch hint_learned \
        --mode pool --hint_walker checkpoints/extrap/blrW_long_s$s --seed $s --run_name blrLpool_s$s
done
# once both pools have written pool.pt
for s in 0 1; do for r in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrL_s${s}_r$r --time=01:30:00 slurm/extrap.sbatch hint_learned \
        --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
        --hint_walker checkpoints/extrap/blrW_long_s$s --pool checkpoints/extrap/blrLpool_s$s \
        --seed $s --replicate $r --run_name blrL_s${s}_r$r
done; done
# after the fetch (CPU)
python -m looped_lm.extrap.hint_learned --report checkpoints/extrap/blrL_s?_r?
```

**Cost** (to be corrected by the bench):
- The pool: 262,144 trees × 65 queries ≈ 17 million queries, 22–44 minutes per walker at 6,500–13,000 queries per
  second.
- Training: the pilot's 8 head sets took 22–23 minutes on L40S; 10 head sets, the probes and the final scoring make
  it about 35–45 minutes per job.
- In all, about 5 GPU-hours.

### Result (the criterion fails on both seeds; predictions 1, 4, 5 met; the fork did not appear)

The first submissions: five jobs (the bench, pool s1 and four training jobs) landed on an H100 NVL node and were
refused at startup; resubmitted, all ran on L40S. The bench never ran. The pools took 11.1 and
11.3 minutes (about 25,500 and 25,150 walker queries per second; first walks valid 0.9975 and 0.9961), the training
jobs 28–31.5 minutes. Output of `hint_learned --report`, as produced.

**The criterion fails for oracle main and C1 main on both walker seeds** (prediction 6 missed). The score trees,
an invalid first walk counted as a failure; overall / matched groups (≥ 0.70 / ≥ 0.90). The unassisted head sets
are reported, not read:

| seed | replicate | oracle main | C1 main | oracle unassisted | C1 unassisted |
|---|---|---|---|---|---|
| s0 | r0 | 0.729 / 0.896 | 0.714 / 0.797 | 0.732 / 0.909 | 0.717 / 0.804 |
| s0 | r1 | 0.729 / 0.896 | 0.714 / 0.791 | 0.734 / 0.918 | 0.717 / 0.804 |
| s0 | r2 | 0.729 / 0.899 | 0.713 / 0.781 | 0.732 / 0.910 | 0.717 / 0.807 |
| s1 | r0 | 0.715 / 0.844 | 0.702 / 0.770 | 0.724 / 0.884 | 0.713 / 0.803 |
| s1 | r1 | 0.714 / 0.840 | 0.703 / 0.778 | 0.726 / 0.893 | 0.711 / 0.793 |
| s1 | r2 | 0.714 / 0.843 | 0.698 / 0.737 | 0.727 / 0.8999 | 0.713 / 0.805 |

Oracle main on s0 misses the matched-group line by 0.001–0.004 in every replicate; the perfect head's ceiling is
0.9915 / 0.9850. **The fork did not appear:** the replicates of a walker are within about 0.01 of each other on
every line, and every main head set left the plateau.

**Predictions:**
1. **Met.** Every main head set left the no-match plateau at the first check after step 100: step 500, or 1,000
   (C1 main on s0 r2, s1 r0 and s1 r1).
2. **Missed by its rule, on one of its three parts.** A in o″ on matched failures went above 0.2 at 1–6 of the 9
   probes from step 2,000, peaking at 0.202–0.258 (mismatched 0.95–0.99). The other two parts held: the favorite
   named A on 0.1–1.1% of matched failures, and the h₁ head's RMS ratio was 0.028–0.076.
3. **Met on s0, missed on s1.** In all 12 trajectories the favorite's p_A × 2049 on matched failures rises by step
   1,000 (to 1.73–2.46), keeps rising to a peak at steps 1,500–2,500 (one at 8,500), then falls. On s1 it ends
   (1.96–2.79) above its maximum up to step 1,000. p_A stays about 0.001 throughout.
4. **Met.** Disabling the favorite doesn't lower C1 main's overall; it raises it in every run, by 0.002–0.013
   (oracle main by 0.003–0.012; the trees with a valid first walk).
5. **Met**, by majority on each seed (s1 r2's C1 main at 0.698 overall).
7. **The controls half met** (0.491–0.498). **The held-out half missed:** held-out types score 0.011–0.020 below
   trained ones; s1 r0's oracle main at −0.02005 against 0.02.
8. Without the mapping: within 0.004 overall of the mapped scores, matched groups within 0.011.

A₂ (no prediction): the favorite names it on 0.7–1.4% of matched failures.

**What the favorite names on matched failures** (the class of its argmax entry; the score trees). In the main head
sets, A₁, the name the disfavorite avoids, on 72.5–81.3% (empty 16.9–26.5%); in the unassisted ones, empty on 97–100%. The
walker's outcome tables (score trees, avoiding A₁) rank the favorites: A₁ keeps 0.955 / 0.902 (s0 / s1), empty
0.973 / 0.953, A 0.9975 / 0.996. The main heads' modal favorite is worse than naming nothing, as prediction 4's
signs show.

### The diagnostic on the saved weights (the reading confirmed, 12 of 12; reported, not read: the criterion's verdict stands)

`hint_learned --diagnose`, on each run's final weights and the score trees, for oracle main and C1 main (diag.json
in the run directory):
- on matched failures, the favorite's mean probability on A₁, on A and on the empty class (under the mapping: the
  never-child names, X among them, and the empty entry), and the share where p(A₁) > 0.5; where its argmax entry is
  A₁, the share whose class argmax is empty, p(A₁), p(empty) and the largest single never-child entry;
- the scores with each slot decoded as the argmax over the seven classes instead of over the 2,049 entries; the
  expected success under the full softmax (the objective's quantity) per kind, and the objective J per kind;
- matched groups with the favorite disabled, under both decodes.

The entries' decode recomputes the run's scores; the difference from result.json is reported.

**The reading to check:** the favorite's mass is mostly on the empty class, and A₁ wins the argmax over entries only
because it beats each single never-child name; the objective, which works on classes, barely sees it. Set before
the result, per run and read head set, the reading holds if, on matched failures, the favorite's mean probability on
the empty class is > 0.5 and above its mean on A₁, and where the argmax entry is A₁ the class argmax is empty on more
than half of them. It is confirmed if it holds in all 12 (6 runs × 2 head sets).

Commands (L40S, as the runs; the job refuses another GPU):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrL_diag --time=00:30:00 slurm/extrap.sbatch hint_learned \
    --diagnose checkpoints/extrap/blrL_s0_r0 checkpoints/extrap/blrL_s0_r1 checkpoints/extrap/blrL_s0_r2 \
    checkpoints/extrap/blrL_s1_r0 checkpoints/extrap/blrL_s1_r1 checkpoints/extrap/blrL_s1_r2
# after the fetch (CPU; printed from diag.json)
python -m looped_lm.extrap.hint_learned --diagnose checkpoints/extrap/blrL_s?_r?
```

**Result (the reading confirmed in 12 of 12).** One job on L40S, 70 seconds. The entries' decode reproduces
result.json's scores exactly in all 12. Output of `hint_learned --diagnose`, as produced; ranges over the six runs
(oracle main / C1 main):

| | oracle main | C1 main |
|---|---|---|
| the favorite on matched failures: p(empty) / p(A₁) / p(A) | 0.886–0.942 / 0.054–0.110 / 0.001 | 0.968–0.983 / 0.013–0.028 / 0.001 |
| p(A₁) > 0.5 | 0.05–2.9% | 0% |
| argmax entry A₁: share | 72.6–79.5% | 72.5–81.3% |
| of those, class argmax empty | 96.3–99.9% | 100% |
| of those, p(A₁) / p(empty) / the largest single never-child entry | 0.068–0.133 / 0.864–0.928 / 0.017–0.024 | 0.017–0.033 / 0.964–0.981 / 0.006–0.009 |

The favorite's mass on matched failures is on the empty class, spread over the never-child names. A₁ wins the argmax
over entries because it beats each single one of them (its mean probability 3.9–5.5 times the largest single one's in oracle main, 2.6–3.5 times in C1 main), not because it holds the mass.

The scores (overall / matched groups):

| seed | replicate | oracle main: entries / classes / favorite off | C1 main: entries / classes / favorite off |
|---|---|---|---|
| s0 | r0 | 0.729 / 0.896, 0.731 / 0.898, 0.732 / 0.909 | 0.714 / 0.797, 0.715 / 0.796, 0.718 / 0.809 |
| s0 | r1 | 0.729 / 0.896, 0.732 / 0.907, 0.733 / 0.912 | 0.714 / 0.791, 0.713 / 0.781, 0.716 / 0.801 |
| s0 | r2 | 0.729 / 0.899, 0.732 / 0.906, 0.733 / 0.913 | 0.713 / 0.781, 0.713 / 0.774, 0.716 / 0.794 |
| s1 | r0 | 0.715 / 0.844, 0.726 / 0.893, 0.727 / 0.897 | 0.702 / 0.770, 0.713 / 0.808, 0.715 / 0.820 |
| s1 | r1 | 0.714 / 0.840, 0.725 / 0.891, 0.726 / 0.895 | 0.703 / 0.778, 0.713 / 0.816, 0.716 / 0.830 |
| s1 | r2 | 0.714 / 0.843, 0.725 / 0.893, 0.725 / 0.897 | 0.698 / 0.737, 0.708 / 0.772, 0.710 / 0.785 |

(The favorite off under the entries' decode; under the classes' decode it changes overall by at most 0.0001: the
class argmax already names empty.) The expected success under the full softmax: oracle main 0.725–0.729 overall
(match 0.917–0.939, mismatch 0.488–0.491), C1 main 0.704–0.709 (0.868–0.896, 0.467–0.474), close to the classes'
decode. The objective J: match −0.28 to −0.40 (oracle main), −0.53 to −0.73 (C1 main); mismatch −0.76 to −0.97
(log 0.5 = −0.69 is its ceiling, the B leaf averaged).

The classes' decode gains most on s1, where the entries' decode lost most: matched groups +0.049 to +0.051 (oracle
main), +0.036 to +0.038 (C1 main); on s0 −0.010 to +0.011. Under it, oracle main reaches the criterion's lines on
s0 r1 and r2 (0.907 / 0.906; r0 0.898) and misses on s1 (0.891–0.893). With the favorite off, oracle main reaches
them on all three s0 replicates (0.909–0.913) and misses on s1 (0.895–0.897); it is the highest of the three
columns in 12 of 12. Its gain over the classes' decode comes from the disfavorite's decode, since the classes'
decode already turns the favorite off.

### Pre-check for independent merges: the favorite replaced, the learned disfavorite kept (neither rule fires on either seed; the first expectation met by count, below its size; the second missed)

No training. On step 4's six runs (final weights; oracle main and C1 main, the shared merge) and the score trees,
each head's learned disfavorite is kept with its full class distribution, and only the favorite is replaced:

1. the learned favorite, with its full distribution (the baseline);
2. always empty (the cost of the current favorite);
3. always A (whether unconditional retention suffices);
4. A on matched failures, empty on mismatched ones, by the true match (correctly conditioned retention);
5. A where the disfavorite judges a match (more mass on A₁ than on A), empty elsewhere (retention conditioned on the
   head's own judgment);
6. per failure, the favorite class that maximizes the expected retry success over the seven classes, given the
   disfavorite (a diagnostic upper bound).

**Scored on the expected success, exactly from the per-failure tables** (the walker's greedy retry under the 49
class pairs, the harness mapping). Hints are drawn independently per failure: the favorite's class from the row's
distribution, the disfavorite's from its own.
- **Overall:** step 4's (`hint_pilot.per_tree`, over the 16 combinations; a revise succeeds half the time, the B
  leaf averaged), with the retry's leaf probabilities in place of the argmax hints' leaves.
- **Matched groups:** the probability that all four conditions' retries are acceptable (on a match the whole path
  keeps, X > A > A₂; on a mismatch it revises, X > B > B₁ or B₂). With independent draws it is the product of the
  four conditions' acceptance probabilities.
- Both over the valid trees whose requirement is visited, plus the invalid first walks counted as 0 (step 4's
  criterion values).
- With 0/1 tables, the class that maximizes a failure's retry success also maximizes its acceptance probability.
  Row 6 is therefore the upper bound over favorites, given the disfavorite, on both values.
- Row 1 reproduces result.json's expected success (reported as a check).

Reported per run and as the range per seed.

**Expectations, recorded before computing:**
- row 4 brings oracle main to ≥ 0.90 matched groups on both seeds (about 0.92–0.94);
- row 6 leaves C1 main below 0.90 on both seeds.

Commands (L40S, as the runs):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrL_precheck --time=00:30:00 slurm/extrap.sbatch hint_learned \
    --precheck checkpoints/extrap/blrL_s0_r0 checkpoints/extrap/blrL_s0_r1 checkpoints/extrap/blrL_s0_r2 \
    checkpoints/extrap/blrL_s1_r0 checkpoints/extrap/blrL_s1_r1 checkpoints/extrap/blrL_s1_r2
# after the fetch (CPU; printed from precheck.json)
python -m looped_lm.extrap.hint_learned --precheck checkpoints/extrap/blrL_s?_r?
```

**The rules, recorded before the result.** They fix the form of prediction 3 of step 4 with independent merges:
- if row 6 is below 0.90 matched groups for C1 main on a seed, prediction 3's C1 part follows from arithmetic on that
  seed; it is recorded as such, not as a test;
- if row 4 is below 0.90 for oracle main on a seed, prediction 3's oracle part changes to "fails" on that seed; it is
  recorded as a change, with its reason;
- both apply by the criterion's count: a rule fires on a seed when the row is below 0.90 in at least 2 of its 3
  replicates;
- the rows use step 4's disfavorite, and the experiment retrains it. They estimate the headroom; they don't
  guarantee it.

### Result: the pre-check (neither rule fires on either seed)

One job on L40S, as recorded in each precheck.json. Row 1 reproduces result.json's expected success (largest
difference 7.1e-09).

Expected overall / matched groups, per run:

| row | oracle main s0 r0 | s0 r1 | s0 r2 | s1 r0 | s1 r1 | s1 r2 |
|---|---|---|---|---|---|---|
| 1 learned | 0.727 / 0.871 | 0.728 / 0.880 | 0.728 / 0.878 | 0.722 / 0.864 | 0.721 / 0.860 | 0.721 / 0.863 |
| 2 empty | 0.727 / 0.874 | 0.729 / 0.884 | 0.728 / 0.883 | 0.723 / 0.870 | 0.722 / 0.867 | 0.722 / 0.870 |
| 3 A | 0.732 / 0.893 | 0.733 / 0.901 | 0.733 / 0.899 | 0.723 / 0.873 | 0.723 / 0.871 | 0.722 / 0.873 |
| 4 A by the true match | 0.733 / 0.897 | 0.734 / 0.906 | 0.734 / 0.904 | 0.733 / 0.911 | 0.733 / 0.909 | 0.732 / 0.912 |
| 5 A by the disfavorite | 0.733 / 0.897 | 0.734 / 0.906 | 0.734 / 0.904 | 0.733 / 0.911 | 0.733 / 0.908 | 0.732 / 0.911 |
| 6 best per failure | 0.744 / 0.971 | 0.745 / 0.971 | 0.744 / 0.965 | 0.743 / 0.971 | 0.742 / 0.967 | 0.742 / 0.965 |

| row | C1 main s0 r0 | s0 r1 | s0 r2 | s1 r0 | s1 r1 | s1 r2 |
|---|---|---|---|---|---|---|
| 1 learned | 0.707 / 0.739 | 0.705 / 0.729 | 0.704 / 0.717 | 0.705 / 0.757 | 0.705 / 0.761 | 0.700 / 0.723 |
| 2 empty | 0.707 / 0.740 | 0.705 / 0.730 | 0.704 / 0.718 | 0.706 / 0.760 | 0.706 / 0.764 | 0.700 / 0.726 |
| 3 A | 0.711 / 0.755 | 0.709 / 0.744 | 0.708 / 0.733 | 0.706 / 0.764 | 0.707 / 0.770 | 0.701 / 0.729 |
| 4 A by the true match | 0.712 / 0.759 | 0.710 / 0.748 | 0.709 / 0.737 | 0.716 / 0.798 | 0.716 / 0.802 | 0.711 / 0.763 |
| 5 A by the disfavorite | 0.712 / 0.758 | 0.710 / 0.748 | 0.709 / 0.737 | 0.716 / 0.796 | 0.716 / 0.801 | 0.710 / 0.761 |
| 6 best per failure | 0.737 / 0.913 | 0.735 / 0.902 | 0.735 / 0.899 | 0.738 / 0.934 | 0.736 / 0.926 | 0.733 / 0.897 |

**The rules, by the count:**
- **Oracle main, row 4:** below 0.90 in 1 of 3 on s0 (r0, 0.8969; r1 0.9057, r2 0.9041) and 0 of 3 on s1
  (0.9085–0.9116). The rule doesn't fire: prediction 3's oracle part stays "meets the criterion" on both seeds. On s0
  the margin is under 0.006 in the two replicates above the line.
- **C1 main, row 6:** below 0.90 in 1 of 3 on s0 (r2, 0.8986; r0 0.9132, r1 0.9020) and 1 of 3 on s1 (r2, 0.8969;
  r0 0.9336, r1 0.9260). The rule doesn't fire on either seed: prediction 3's C1 part is a test on both seeds, not
  arithmetic.

**The expectations, as produced:**
- "Row 4 brings oracle main to ≥ 0.90 on both seeds (about 0.92–0.94)": met by the count, not in size. Row 4 is
  0.897–0.906 on s0 and 0.909–0.912 on s1, below 0.92 in all six.
- "Row 6 leaves C1 main below 0.90 on both seeds": missed. Row 6 is 0.899–0.913 on s0 and 0.897–0.934 on s1, below
  0.90 in 1 of 3 on each.

**The differences between rows** (matched groups, per run):
- **Rows 4 and 5 agree within 0.0023 in all twelve.** Where the disfavorite puts more mass on A₁ than on A, it tracks
  the true match as well as the truth does, for this choice of favorite. The gap between rows 4 and 5 is the
  match-detection part.
- **Row 4 over row 1:** oracle main +0.026 on s0, +0.047–0.049 on s1; C1 main +0.019–0.021 on s0, +0.040–0.041 on s1.
- **Row 6 over row 4:** oracle main +0.054–0.074; C1 main +0.124–0.162. For C1 main, A on the true match leaves
  0.737–0.802; the best per failure needs classes other than A on many failures, given step 4's disfavorite.
- **Rows 2 and 3:** always empty is above the learned favorite in all twelve (+0.001–0.008); always A is above
  always empty, by 0.014–0.019 on s0 and 0.002–0.005 on s1.

## Hintable walker, step 4 with independent merges (the criterion fails on both seeds; predictions 1 and 4 met, 2 and 3 missed)

This section records the design, the decisions, the criterion and the predictions before any result. The predictions
take the form the pre-check fixes. Code: `hint_indep.py`; `hint_learned.score_headset` now also returns the expected
success over all trees and the class-argmax decode.

**The question.** In step 4 the favorite and the disfavorite share the second merge, and the favorite names A on at
most 1.1% of matched failures. Section 1 of "does the shared merge keep A from the favorite" found A lost at the
attention. Here each slot gets its own merge from step 0 (`hint_merge.TwinHintHeads`), under step 4's learned walker
and objective. Does the favorite then carry A on matched failures, and do the head sets meet the criterion?

**Unchanged from step 4:**
- the pools (`blrLpool_s0`, `blrLpool_s1`);
- the walkers (long s0, long s1) and the three replicates (head seeds s, s + 100, s + 200);
- L40S (each job records its device and refuses another GPU), 10,000 steps, the objective, the schedule;
- the criterion lines: overall ≥ 0.70 and matched groups ≥ 0.90, an invalid first walk counted as a failure. A walker
  seed passes if at least 2 of its 3 replicates meet them, and both seeds must pass. The criterion is read separately
  on oracle main and C1 main.

**The head sets** (10 per job):
- oracle main and C1 main with the shared merge, step 4's head sets from the same initialization. They reproduce step
  4's runs of the same seed and replicate (prediction 1).
- the same two with independent merges. Per arm: `torch.manual_seed(head seed)`, step 4's HintHeads, W_f scaled on the
  step-0 batch with the arm's input; that merge is then copied into both slots (`hint_merge.twin_state`). At step 0
  each independent head set equals its shared one.
- the independent controls (requirement off, observation off, both off; oracle and C1).
- no unassisted head sets, and no run without the mapping.

**Read on the expected success** (a change from step 4, which read the argmax decode over the 2,049 entries). The
criterion uses `hint_learned.expected_scores` under the full softmax: overall, and matched groups as the probability
that all four conditions' retries are acceptable with hints drawn independently per failure. **The reason:**
- the entries' decode overcounts a small bump on one name. In step 4, A₁ won the argmax over entries while the
  empty class held the mass (the diagnostic);
- the class decode overcounts thinly spread mass;
- only the expected success matches the objective.

The decodes over the entries and over the classes are reported, not read.

**Logged** (the 1,000 check trees; at the start, after 100 steps and every 500):
- per head set: the expected scores and both decodes, whether it has left the no-match plateau, the fraction of steps
  clipped;
- on the main head sets (shared and independent): p_A per kind (check 1's quantities), the favorite's mean probability
  on each class per condition, and the share of matched failures where its p(A) > 0.5;
- every 1,000 steps, on the main head sets per merge copy: the staged probes (A and A₁ per kind, with the RMS; S4n is
  S4 RMS-normalized) and the attention split.

At the end (the 2,000 score trees, and as many with held-out types): the same, plus the pre-check's six favorite rows
on each main head set's final weights, its own disfavorite kept.

**Decisions, recorded before the pre-check ran:**
1. The line stays at 0.90 expected matched groups.
2. A replicate that never leaves the no-match plateau (by step 3,000) is out of prediction 2, as in step 4. "Left the
   plateau" keeps step 4's definition, on the decoded acceptance.
3. Prediction 3's "not limited by the favorite" means the final independent C1 main's row 6 is below 0.90 expected
   matched groups. Its rows 4 and 5 are also reported; their gap is the match-detection part.
4. C1 main has no separate reading. Its read on the merge question is prediction 2; its scores are reported.
5. Held-out types: reported, with no prediction.
6. Prediction 2's quantities are read on the score trees at step 10,000, with S4 RMS-normalized (S4n) on the
   favorite's copy.
7. Step 4's pools are reused.

**The pre-check's form** (its result above, by the count, at least 2 of 3 replicates):
- oracle main's row 4 is at or above 0.90 on both seeds, so prediction 3's oracle part stays "meets the criterion" on
  both;
- C1 main's row 6 is at or above 0.90 on both seeds, so prediction 3's C1 part is a test on both seeds, not
  arithmetic.

**Predictions,** set before results. Each prediction about the main head sets is read per (walker seed, head set) by
the majority of its replicates; it is met if it holds for every one.
1. The shared head sets reproduce step 4: within 0.005 overall on the entries' decode (against step 4's result.json),
   and their expected overall within 0.005 of the pre-check's row 1.
2. **The favorite carries A with its own merge** (low to moderate confidence). In independent oracle main and C1 main,
   at step 10,000:
   - the favorite's p(A) > 0.5 on at least 50% of matched failures;
   - A in the favorite's o″ (S4n, its own copy) on matched failures ≥ 0.8.

   Both must hold, in at least 2 of the replicates that left the plateau per seed (at least 2 must have left it).
3. Independent oracle main meets the criterion on both seeds. Independent C1 main fails on both (matched groups below
   0.90): it is limited by match detection, not the favorite, read as its final row 6 below 0.90 by the count. At
   step 4's weights, rows 4 and 5 agree within 0.0023 and row 6 is at or above 0.90 in 2 of 3 on each seed, so the
   pre-check doesn't support this part. It is kept as planned, as a test on both seeds.
4. Every independent control is within 0.02 of 0.50 expected overall, in every run.

**Reading for oracle main:**
- independent passes and prediction 2 met: the shared merge was the block;
- independent fails and prediction 2 met: something else limits the score; compare its rows 4–6;
- prediction 2 missed: an own merge doesn't help under the strong signal, so the block isn't only the sharing.

**Commands** (six jobs, L40S; submit with `PART` unset or set to `l40s`):

```bash
for s in 0 1; do for r in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrI_s${s}_r$r --time=01:30:00 slurm/extrap.sbatch hint_indep \
        --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
        --hint_walker checkpoints/extrap/blrW_long_s$s --pool checkpoints/extrap/blrLpool_s$s \
        --seed $s --replicate $r --run_name blrI_s${s}_r$r
done; done
# after the fetch (CPU; reads step 4's result.json and precheck.json of the same seed and replicate)
python -m looped_lm.extrap.hint_indep --report checkpoints/extrap/blrI_s?_r?
```

**Cost:** step 4's jobs took 28–31 minutes on L40S with 10 head sets. The twins' second merge and the probes on four
main head sets (two copies each on the independent ones) make it about 35–45 minutes per job, about 4 GPU-hours in all.

### Result (the criterion fails on both seeds; predictions 1 and 4 met, 2 and 3 missed)

Six jobs on L40S, 29–31 minutes each. **The verdict:** read on the expected success, the criterion fails for every
head set on both seeds. Overall is at least 0.70 everywhere; matched groups is below 0.90 everywhere. Predictions 1 and
4 are met; 2 and 3 are missed.

| head set | run | expected: overall / matched groups | entries | classes | p(A) > 0.5, matched | A in the favorite's o″ (S4n): match / mismatch | left the plateau at |
|---|---|---|---|---|---|---|---|
| oracle main indep | s0 r0 | 0.729 / 0.879 | 0.735 / 0.915 | 0.731 / 0.905 | 0.058 | 0.908 / 0.913 | 500 |
| oracle main indep | s0 r1 | 0.729 / 0.882 | 0.735 / 0.919 | 0.732 / 0.907 | 0.060 | 0.980 / 0.978 | 500 |
| oracle main indep | s0 r2 | 0.729 / 0.879 | 0.736 / 0.919 | 0.732 / 0.903 | 0.072 | 0.988 / 0.984 | 500 |
| oracle main indep | s1 r0 | 0.722 / 0.858 | 0.726 / 0.877 | 0.724 / 0.884 | 0.041 | 0.968 / 0.966 | 500 |
| oracle main indep | s1 r1 | 0.722 / 0.869 | 0.727 / 0.896 | 0.726 / 0.895 | 0.000 | 0.952 / 0.952 | 500 |
| oracle main indep | s1 r2 | 0.724 / 0.872 | 0.729 / 0.898 | 0.726 / 0.898 | 0.031 | 0.950 / 0.947 | 500 |
| oracle main shared | s0 r0 | 0.727 / 0.871 | 0.729 / 0.896 | 0.731 / 0.898 | 0.000 | 0.153 / 0.992 | 500 |
| oracle main shared | s0 r1 | 0.728 / 0.880 | 0.729 / 0.896 | 0.732 / 0.907 | 0.000 | 0.157 / 0.997 | 500 |
| oracle main shared | s0 r2 | 0.728 / 0.878 | 0.729 / 0.899 | 0.732 / 0.906 | 0.000 | 0.151 / 0.998 | 500 |
| oracle main shared | s1 r0 | 0.722 / 0.864 | 0.715 / 0.844 | 0.726 / 0.893 | 0.000 | 0.203 / 0.997 | 500 |
| oracle main shared | s1 r1 | 0.721 / 0.860 | 0.714 / 0.840 | 0.725 / 0.891 | 0.000 | 0.186 / 0.996 | 500 |
| oracle main shared | s1 r2 | 0.721 / 0.863 | 0.714 / 0.843 | 0.725 / 0.893 | 0.000 | 0.202 / 0.998 | 500 |
| c1 main indep | s0 r0 | 0.708 / 0.751 | 0.717 / 0.808 | 0.716 / 0.805 | 0.000 | 0.254 / 0.251 | 500 |
| c1 main indep | s0 r1 | 0.705 / 0.737 | 0.715 / 0.801 | 0.713 / 0.792 | 0.000 | 0.397 / 0.399 | 500 |
| c1 main indep | s0 r2 | 0.706 / 0.739 | 0.717 / 0.807 | 0.714 / 0.788 | 0.000 | 0.776 / 0.766 | 500 |
| c1 main indep | s1 r0 | 0.704 / 0.745 | 0.714 / 0.804 | 0.712 / 0.796 | 0.000 | 0.973 / 0.972 | 1000 |
| c1 main indep | s1 r1 | 0.703 / 0.743 | 0.709 / 0.780 | 0.710 / 0.792 | 0.000 | 0.407 / 0.385 | 500 |
| c1 main indep | s1 r2 | 0.703 / 0.742 | 0.709 / 0.783 | 0.710 / 0.788 | 0.000 | 0.298 / 0.296 | 500 |
| c1 main shared | s0 r0 | 0.707 / 0.739 | 0.714 / 0.797 | 0.715 / 0.796 | 0.000 | 0.188 / 0.981 | 500 |
| c1 main shared | s0 r1 | 0.705 / 0.729 | 0.714 / 0.791 | 0.713 / 0.781 | 0.000 | 0.197 / 0.986 | 500 |
| c1 main shared | s0 r2 | 0.704 / 0.717 | 0.713 / 0.781 | 0.713 / 0.774 | 0.000 | 0.213 / 0.984 | 1000 |
| c1 main shared | s1 r0 | 0.705 / 0.757 | 0.702 / 0.770 | 0.713 / 0.808 | 0.000 | 0.199 / 0.982 | 1000 |
| c1 main shared | s1 r1 | 0.705 / 0.761 | 0.703 / 0.778 | 0.713 / 0.816 | 0.000 | 0.195 / 0.985 | 1000 |
| c1 main shared | s1 r2 | 0.700 / 0.723 | 0.698 / 0.737 | 0.708 / 0.772 | 0.000 | 0.216 / 0.982 | 500 |

**Predictions:**
1. **Met, exactly.** The shared head sets reproduce step 4: the difference is 0.0000 on the entries' overall (against
   step 4's result.json) and on the expected overall (against the pre-check's row 1), in all 12 comparisons.
2. **Missed.** The favorite's p(A) > 0.5 on 0.000–0.072 of matched failures (oracle main), 0.000 (C1 main), against
   the line of 0.5. The second part, A in the favorite's o″ (S4n) on matched failures ≥ 0.8, holds for oracle main
   in 6 of 6 (0.908–0.988) and for C1 main in 1 of 6 (s0 0.254, 0.397, 0.776; s1 0.973, 0.407, 0.298).
3. **Missed.** Independent oracle main fails on both seeds (matched groups 0.879–0.882 on s0, 0.858–0.872 on s1),
   where the pre-check's form was "meets". Independent C1 main fails the criterion, but its final row 6 is at or
   above 0.90 in 6 of 6 (0.914–0.933), so the part "not limited by the favorite" is missed.
4. **Met.** Every independent control is at 0.491–0.498 expected overall.

**The reading, by the rule recorded beforehand:** prediction 2 is missed, so an own merge doesn't help under the
strong signal, and the block isn't only the sharing.

**Under it, the details** (oracle main independent at the end):
- **A gets in.** The second part of prediction 2 holds in 6 of 6: A reaches the favorite's own o″ on matched failures
  (0.91–0.99). The match-dependent attention split is gone in the favorite's copy (the head on h₁ has the same output
  RMS on both kinds, ratio 1.00), while the disfavorite's copy keeps it (0.03–0.05; A in its o″ 0.16–0.21 on matched
  failures, 0.995–0.998 on mismatched ones).
- **The favorite doesn't condition on the match.** It puts the same mass on A on both kinds: 0.13–0.16 in five runs,
  0.007 in s1 r1. The rest is mostly on the empty class. The shared favorite's A₁ mass on matched failures (0.05–0.11)
  falls to 0.001–0.009.
- **The rows at the end:** row 4 (A by the true match) is 0.901–0.920. With the disfavorite it learned, a favorite
  that names A on matches would clear the line.
- So getting A in was solved by the own merge; conditioning on the match was not learned.

| run | favorite: empty / A / A₁, matched | empty / A / A₁, mismatched | A in o″ (S4n), favorite's copy: match / mismatch; h₁ RMS ratio | disfavorite's copy |
|---|---|---|---|---|
| s0 r0 | 0.855 / 0.134 / 0.009 | 0.856 / 0.133 / 0.009 | 0.908 / 0.913; 1.00 | 0.173 / 0.995; 0.03 |
| s0 r1 | 0.845 / 0.153 / 0.001 | 0.846 / 0.152 / 0.001 | 0.980 / 0.978; 1.00 | 0.181 / 0.996; 0.03 |
| s0 r2 | 0.834 / 0.164 / 0.001 | 0.834 / 0.163 / 0.001 | 0.988 / 0.984; 1.00 | 0.161 / 0.995; 0.05 |
| s1 r0 | 0.862 / 0.134 / 0.002 | 0.864 / 0.131 / 0.002 | 0.968 / 0.966; 1.00 | 0.190 / 0.995; 0.05 |
| s1 r1 | 0.990 / 0.007 / 0.001 | 0.990 / 0.007 / 0.001 | 0.952 / 0.952; 1.00 | 0.206 / 0.998; 0.04 |
| s1 r2 | 0.869 / 0.125 / 0.003 | 0.874 / 0.120 / 0.004 | 0.950 / 0.947; 1.00 | 0.191 / 0.995; 0.05 |

The pre-check's rows on the final weights (expected matched groups; the favorite replaced, the head's own disfavorite
kept):

| run | oracle main independent: rows 1 / 2 / 3 / 4 / 5 / 6 | C1 main independent: rows 1 / 4 / 5 / 6 |
|---|---|---|
| s0 r0 | 0.879 / 0.881 / 0.898 / 0.903 / 0.903 / 0.973 | 0.751 / 0.769 / 0.769 / 0.917 |
| s0 r1 | 0.882 / 0.883 / 0.899 / 0.904 / 0.904 / 0.968 | 0.737 / 0.757 / 0.757 / 0.914 |
| s0 r2 | 0.879 / 0.880 / 0.896 / 0.901 / 0.901 / 0.965 | 0.739 / 0.761 / 0.760 / 0.923 |
| s1 r0 | 0.858 / 0.867 / 0.867 / 0.904 / 0.904 / 0.965 | 0.745 / 0.783 / 0.781 / 0.933 |
| s1 r1 | 0.869 / 0.871 / 0.871 / 0.910 / 0.910 / 0.967 | 0.743 / 0.780 / 0.779 / 0.920 |
| s1 r2 | 0.872 / 0.879 / 0.881 / 0.920 / 0.919 / 0.976 | 0.742 / 0.779 / 0.778 / 0.923 |

**Correction, recorded as such: prediction 3's C1 part was wrong.** C1 main's final row 6 is 0.914–0.933, so C1 main
is not limited by its match detection alone. Rows 4 and 5 agree within 0.002 (0.757–0.783).

**The decodes** (reported, not read): the decodes over entries (matched groups 0.915–0.919) and over classes
(0.903–0.907) would pass independent oracle main on s0. The read was fixed on the expected success before the runs,
for the reason recorded above.

**Also reported:**
- Every main head set left the no-match plateau by step 1,000.
- Steps clipped: oracle main independent 0.71–0.72, C1 main independent 0.91–0.93.
- Held-out types, expected overall: independent oracle main 0.698–0.711, C1 main 0.687–0.691.

### A check on the final weights: the best fixed mass on A (the prediction missed, 0 of 6; the fixed-mass reading refuted)

No training. This tests a reading of the result above; it is reported as a test, not read against the criterion.

**The reading:** the favorite settles at the best fixed mass on A for a slot that doesn't condition on the match.
Rescue trees reward A, with diminishing returns under the log; collision failures on mismatches charge for it.

**The prediction,** recorded before computing: for independent oracle main, the optimal fixed mass q* is within 0.05
of the learned favorite's mean mass on A in at least 4 of the 6 runs.

**The computation** (`hint_indep --fixed_mass`), on each final main head set with independent merges (oracle main and
C1 main), on the score trees:
- the head's disfavorite is kept with its full class distribution; the favorite is set to "A with probability q on
  every failure, empty otherwise";
- the training objective: the mean over failures of log R, R = Σ_f Σ_d P_f P_d m(f, d), with m the retry's
  probability of the targets (A₂ on a match, the mean of B₁ and B₂ on a mismatch), from the per-failure tables. Log R
  is the log of a linear function of q, so the mean is concave in q, and q* is found by bisection on its derivative;
- the natural mix: in the training stream a match fails only when A₁ is defective, so failures are 1/3 matched and
  2/3 mismatched. Each of the score trees' two matched conditions weighs 1/6, each mismatched one 1/3;
- out of the mean: the failures no pair rescues (out of the loss in training), and those where neither empty nor A as
  the favorite reaches a target under the disfavorite (log R is −∞ for every q). Both are counted;
- the learned favorite's mean mass on A over the same failures and weights (and per kind), and the objective at the
  learned favorite and at q*;
- the expected overall and matched groups at q* (as in the pre-check). As checks, q = 0 and q = 1 reproduce rows 2
  and 3 of result.json.

**Also reported:** rows 2 and 3 (always empty, always A) at the end for independent oracle main, rows 4 and 5 for
independent C1 main; and, from each walker's `pairs_outcomes.json`, the revise rate of (A, A) against (empty, A), the
pairs a mismatched failure meets when the disfavorite avoids A.

**Commands** (one job on L40S, the runs' type: the score trees' features are recomputed with the saved weights):

```bash
PART=l40s
sbatch -p "${PART:-l40s}" -J extrap_blrI_fixedmass --time=00:30:00 slurm/extrap.sbatch hint_indep \
    --fixed_mass checkpoints/extrap/blrI_s0_r0 checkpoints/extrap/blrI_s0_r1 checkpoints/extrap/blrI_s0_r2 \
    checkpoints/extrap/blrI_s1_r0 checkpoints/extrap/blrI_s1_r1 checkpoints/extrap/blrI_s1_r2
# after the fetch (CPU; printed from fixed_mass.json)
python -m looped_lm.extrap.hint_indep --fixed_mass checkpoints/extrap/blrI_s?_r?
```

#### Result (the prediction missed, 0 of 6; the fixed-mass reading refuted)

One job on L40S. In all 12 head sets, q = 0 and q = 1 reproduce result.json's rows 2 and 3 exactly (difference 0).
No failure is out for lack of a pair; 22 (s0) and 36 (s1) of about 7,950 are out because neither empty nor A as the
favorite reaches a target under the disfavorite.

| head set (independent) | run | q* | learned mass on A (match / mismatch) | objective: q* / learned favorite | expected at q*: overall / matched groups | row 1 | rows 2 / 3 (oracle main); rows 4 / 5 (C1 main) |
|---|---|---|---|---|---|---|---|
| oracle main | s0 r0 | 0.668 | 0.133 (0.134 / 0.133) | -0.5687 / -0.5723 | 0.731 / 0.886 | 0.879 | 0.881 / 0.898 |
| oracle main | s0 r1 | 0.674 | 0.152 (0.153 / 0.152) | -0.5771 / -0.5734 | 0.731 / 0.888 | 0.882 | 0.883 / 0.899 |
| oracle main | s0 r2 | 0.679 | 0.164 (0.164 / 0.163) | -0.5710 / -0.5717 | 0.731 / 0.885 | 0.879 | 0.880 / 0.896 |
| oracle main | s1 r0 | 0.343 | 0.132 (0.134 / 0.131) | -0.5887 / -0.5868 | 0.722 / 0.850 | 0.858 | 0.867 / 0.867 |
| oracle main | s1 r1 | 0.348 | 0.007 (0.007 / 0.007) | -0.5582 / -0.6026 | 0.723 / 0.853 | 0.869 | 0.871 / 0.871 |
| oracle main | s1 r2 | 0.348 | 0.122 (0.125 / 0.120) | -0.5576 / -0.5708 | 0.724 / 0.862 | 0.872 | 0.879 / 0.881 |
| C1 main | s0 r0 | 0.663 | 0.002 (0.002 / 0.002) | -0.9322 / -0.8231 | 0.711 / 0.756 | 0.751 | 0.769 / 0.769 |
| C1 main | s0 r1 | 0.652 | 0.002 (0.002 / 0.002) | -0.9479 / -0.8454 | 0.708 / 0.743 | 0.737 | 0.757 / 0.757 |
| C1 main | s0 r2 | 0.638 | 0.001 (0.001 / 0.001) | -1.0128 / -0.8535 | 0.709 / 0.745 | 0.739 | 0.761 / 0.760 |
| C1 main | s1 r0 | 0.354 | 0.029 (0.029 / 0.029) | -0.8779 / -0.8040 | 0.704 / 0.733 | 0.745 | 0.783 / 0.781 |
| C1 main | s1 r1 | 0.350 | 0.005 (0.006 / 0.005) | -0.8722 / -0.8215 | 0.703 / 0.731 | 0.743 | 0.780 / 0.779 |
| C1 main | s1 r2 | 0.350 | 0.002 (0.002 / 0.002) | -0.9009 / -0.8294 | 0.704 / 0.731 | 0.742 | 0.779 / 0.778 |

**The prediction is missed: 0 of 6** (|q* − learned mass on A| ≤ 0.05 in none), **and the fixed-mass reading is
refuted.** The facts:
- q* is 0.668–0.679 on s0 and 0.343–0.348 on s1 (oracle main), against a learned mass on A of 0.13–0.16 (0.007 in
  s1 r1). C1 main: q* 0.638–0.663 on s0 and 0.350–0.354 on s1, against 0.001–0.029.
- The learned favorite's objective beats the best fixed mass in 2 of 6 oracle runs (s0 r1, s1 r0) and 6 of 6 C1 runs
  (by 0.05–0.16). So it varies its mass on A per failure, on something other than the match (its mass on A is the
  same on both kinds); what it varies on is unknown.
- q* tracks the walkers' collision cost. On the score trees, (empty, A) against (A, A) revises 0.9955 / 0.9905 on
  long s0 and 0.9940 / 0.9538 on long s1: A costs 0.5% of mismatches on s0 and 4% on s1.
- On s0, the learned favorite's objective is within 0.004 of the objective at q* (oracle main: 0.0036, 0.0037,
  0.0007). The favorite's objective is nearly flat in its mass on A. (The objective at a fixed q equal to the learned
  mass was not computed; the comparison is between the learned favorite and the best fixed mass.)
- Oracle main, rows 2 and 3 (always empty, always A): 0.880–0.883 and 0.896–0.899 on s0; 0.867–0.879 and 0.867–0.881
  on s1. C1 main, rows 4 and 5: 0.757–0.783, agreeing within 0.002.

**Correction, recorded as such:** the collision share assumed when the reading was formed (about 5–6%) was a guess,
not taken from the tables. The measured cost is 0.5% on s0 and 4% on s1.

**The conclusion of the step with independent merges is unchanged.** The recorded reading stands (an own merge
doesn't help under the strong signal; the block isn't only the sharing). A reaches the favorite's own o″, but it isn't
named conditionally on the match. The favorite's objective is nearly flat in A, so its signal is weak.

**This closes the hintable walker's learned-walker line; nothing else is run.**

## Hintable walker, step 1 revisited, 3: the uniform walker's objective over its defaults (learned in 3 of 4 new-objective cells, 0 of 4 old; predictions 1, 3, 5 met, 2 and 4 missed)

The reference is `docs/Uniform_walker_objective_proposal.md` (draft 3). This section records the design, the
decisions, the criterion and the predictions before any result. Code: `hint_assign.py`;
`hint_data.assignment_tables`.

**The question.** In the uniform pilot the favorite went unused. Would it learn if the objective rewarded it along
the way? The experiment repeats the uniform pilot from step 0 and changes one thing in the training objective: where
the average over the walker's choices sits relative to the logarithm. The walker the head is tested on, and the best
policy, stay as they are.

**The objective.** Enumerate the eight equally likely assignments of a default child to each fork: X (A or B), A (A₁
or A₂), B (B₁ or B₂). The defaults are independent of the first walk and hidden from the head. Each assignment gives
a deterministic table over the 49 pairs, built from `hint_data._fork` with the default first in the walker's order:
- a favorite that is a child, and not also the disfavorite, wins;
- otherwise the first eligible child, which is the default unless the default is avoided;
- avoidance wins a collision.

For each failure, R_i is the retry's success under assignment i, averaged over both full hint distributions and the
compatible targets (main: {A₂} on a match, {B₁, B₂} on a mismatch; the controls {A₂, B₁, B₂}). Then:
- **old** (the pilot's): J = log((1/8) Σᵢ Rᵢ), computed by `hint_pilot.objective` with the uniform table, unchanged;
- **new:** J = (1/8) Σᵢ log Rᵢ.

−J averaged over the visited failures, as in the pilot. Checked before any run: the eight tables average to
`retry_table("uniform")` for all 49 pairs; favor A with avoid A₁ keeps in all eight on a match, and avoid A revises
in all eight on a mismatch; avoid-only (avoid A₁) keeps in the four where X defaults to A. At both slots uniform
over the 2,049 entries, the favor-A logit gradient is +0.000488 (old) and +0.249695 (new) on a match, −0.000488 and
−0.000366 on a mismatch, −0.000163 and +0.082988 on the natural mix. The disfavorite gets gradients of the same size
under the new objective: +0.249756 for avoid A₁ and for avoid B on a match, +0.249878 for avoid A on a mismatch.

**The head sets** (14 per job, one job per seed, all on the same batches):
- **the eight main cells:** {shared, independent} merge × {oracle, C1} × {old, new}. Each starts from the pilot's
  own step-0 head for its source (`torch.manual_seed(seed)`, a HintHeads, W_f scaled on the step-0 batch with the
  source's input). The shared cells take that head; the independent cells its twin (`hint_merge.TwinHintHeads`),
  copied after the scaling, as in the 2 × 2. The shared old cells are the pilot's replicas.
- **the controls:** requirement off, observation off, both off, per source; independent merges, the new objective.

**As in the pilot** (read from the source run, `blrH_uniform_s{0,1,2}`): the walker `blrA_s`, C1 `blrC_c1_main_s`,
the uniform walker, the records, the data seed, 10,000 steps of 128 failures, AdamW at 1e-3 with 200 warmup steps,
weight decay 0.1 by the pilot's groups (independent: the same rule on the stripped name), the clip at 1.0 per head
set, no hint labels.

**GPU.** The pilot ran on L40S, and the shared old cells are its replicas only on the same GPU type (the 2 × 2's
fresh replicas, on H100 PCIe, differed from the pilot on all three seeds). The jobs go to the l40s partition; each
records its device's name in config.json and result.json, and nothing is refused (step 4's refusal killed five
jobs). The report flags a run on another type. The 2 × 2's independent cells ran on H100, so they serve as
comparisons for nothing here.

**The measurements** (the final weights, the pilot's 2,000 score trees per seed, the visited trees):
- **the read:** expected two-attempt success under the uniform walker and the full hint distributions (overall, as
  the pilot's "expected");
- the expected retries per kind (matched, mismatched);
- each slot's class probabilities per condition: the favorite's mass on A and on A₂ per kind, the disfavorite's on
  B, A and A₁ per kind;
- both argmax decodes: over the 2,049 entries (the pilot's) and over the seven classes; overall and matched groups;
- the slot ablations on expected success: the favorite set to empty with the disfavorite's full distribution kept,
  and the reverse (the pilot's argmax ablations are reported too);
- on each main head set, per merge copy: the staged probes for A and A₁ per kind (`hint_merge.merge_report`), the
  match probe at S4, the attention split;
- whether each main head set learned the match (below);
- both objectives' values per head set and the fraction of steps clipped.

Held-out types are not scored. **Logged** on the pilot's 1,000 check trees, not read: at steps 0 and 100 and every
500 the expected success, the retries per kind, the favorite-off drop, the favorite's mass on A per kind, the match,
both objectives, the clip fraction; at step 0 and every 2,000 the probes on the main head sets.

**Learned the match:** the matched and the mismatched expected retries both ≥ 0.40. A policy blind to the match
can't exceed ⅓ on both: P(A₂) on a match caps the mismatched retry at (1 − P(A₂))/2. The 2 × 2's form (A in the
disfavorite's, or the shared, o″ at S4 ≥ 0.9 on mismatched failures) is reported beside it.

**The criterion** (set before results; the draft's). The favorite counts as learned in a cell when, in the same
seed, expected overall success is ≥ 0.70 and disabling the favorite (set to empty, the disfavorite's full
distribution kept) lowers it by ≥ 0.05, in at least 2 of 3 seeds. The avoid-only policy reaches 0.625; the ceiling
is 0.75.

**Predictions** (set before results):
1. **A check:** the shared old cells reproduce the pilot within 0.005 on every seed, both on the pilot's argmax
   decode and on expected success. The pilot's values (overall / expected): oracle 0.4960 / 0.4947, 0.4966 / 0.4948,
   0.4963 / 0.4950; C1 0.6004 / 0.5959, 0.5980 / 0.5946, 0.6053 / 0.6012 (s0, s1, s2).
2. **Under the new objective, the favorite is learned in all four cells:** shared and independent, oracle and C1.
   Confidence moderate for the independent cells, lower for the shared ones.
3. **Under the new objective, every main head set learns the match** on all three seeds, oracle included.
4. **Under the new objective, the favorite is unconditional:** its mass on A (the mean class probability under the
   full softmax) on mismatched failures is within 0.1 of its mass on matched ones. Read only on the head sets whose
   favorite meets the criterion's per-seed condition; elsewhere not read.
5. **Under the old objective, the favorite is learned in at most 1 of 3 seeds** in each cell.

**A check, not a prediction:** the controls are within 0.02 of 0.50 on expected overall. It holds by construction:
the controls' targets are A₂, B₁ and B₂, so any policy with no mass on A₁ scores exactly 0.50.

**Readings, per source** (oracle, C1); any pattern not listed is recorded and examined before it is read:
- **learned under the new objective with both merges:** the missing incentive along the way was the block, and
  sharing blocked only weak signals;
- **learned only with independent merges:** sharing still matters with a strong signal;
- **learned with neither:** a stronger gradient at the output wasn't enough; the merge can't use it.

A favorite learned but unconditional (prediction 4) is a useful favorite. Whether a favorite can learn to condition
on the match stays open.

**Decisions on points the draft left open:**
1. **Two pairs force on a match:** favor A with avoid A₁, and favor A₂ with avoid B (R_i = 1 in all eight). The
   favorite's mass on A₂ and the disfavorite's on B are reported per kind; a favorite learned on A₂ (more mass on A₂
   than on A on matched failures, the per-seed condition met) is recorded and examined. A note on the draft's "neither
   name is in the record": A₂ is partly there. Iteration 2, with E(A) as input, puts 0.38–0.47 of its mass on A₂ in
   the pilot's identity check.
2. **Learned the match** as above, the 2 × 2's form beside it.
3. **Prediction 4** read only where the per-seed condition holds.
4. **Readings per source.**
5. **Prediction 1** on both decodes, every seed, against the pilot's values above.
6. **The clip stays at 1.0.** The new objective's gradients are several hundred times larger at the start, so the clip
   will bind far more often; the clip fraction is reported beside every new-objective result.
7. **Held-out types** not scored; the controls' 0.50 is a check.

The criterion needs both conditions in the same seed.

**Commands** (the bench first: it writes nothing and gives the step time, a check's and a probe round's time, and the
job's estimate; the bench sets the time limit):

```bash
PART=l40s
sbatch -p "${PART:-l40s}" -J extrap_blrU_bench --time=00:20:00 slurm/extrap.sbatch hint_assign \
    --source checkpoints/extrap/blrH_uniform_s0 --bench_steps 200
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_blrU_s$s --time=01:00:00 slurm/extrap.sbatch hint_assign \
        --source checkpoints/extrap/blrH_uniform_s$s --run_name blrU_s$s
done
python -m looped_lm.extrap.hint_assign --report checkpoints/extrap/blrU_s?
```

**Cost:** the bench on s0 (L40S): median step 172.4 ms, a check 0.8 s, a probe round 7.8 s; the job (10,000
steps, 22 checks, 6 probe rounds, the score) about 30 minutes, the frozen features not counted; the limit 1 hour.
About 1.5 GPU-hours in all.

### Result (learned in 3 of 4 new-objective cells, 0 of 4 old; predictions 1, 3, 5 met, 2 and 4 missed)

Three jobs on L40S (the device recorded in each run). Output of `hint_assign --report`, as produced; the table below
is from the three result.json files.

**The criterion** (expected overall ≥ 0.70 and the favorite-off drop ≥ 0.05 in the same seed, 2 of 3 seeds):
- **learned** in 3 of the 4 new-objective cells: oracle shared, oracle independent, C1 independent (3 of 3 seeds each);
- **C1 shared, new objective: not learned.** Overall 0.688–0.699, short of 0.70 by 0.001–0.012; the favorite-off
  drop 0.092–0.098, clearing its bar in all three seeds;
- **none of the 4 old-objective cells** learned it (0 of 3 each).

| head set | seed | expected overall | favorite-off drop | retries: match / mismatch | favorite on A: match / mismatch | disfavorite: A₁ match / A mismatch | J old / new | clipped |
|---|---|---|---|---|---|---|---|---|
| oracle main shared new | s0 | 0.734 | 0.117 | 0.949 / 0.493 | 0.986 / 0.026 | 0.94 / 0.98 | -0.41 / -0.43 | 0.80 |
| oracle main shared new | s1 | 0.734 | 0.117 | 0.948 / 0.494 | 0.984 / 0.022 | 0.93 / 0.98 | -0.41 / -0.43 | 0.83 |
| oracle main shared new | s2 | 0.732 | 0.116 | 0.949 / 0.489 | 0.978 / 0.063 | 0.93 / 0.96 | -0.41 / -0.44 | 0.85 |
| oracle main independent new | s0 | 0.740 | 0.120 | 0.969 / 0.495 | 0.990 / 0.499 | 0.96 / 0.99 | -0.38 / -0.40 | 0.58 |
| oracle main independent new | s1 | 0.739 | 0.120 | 0.967 / 0.495 | 0.993 / 0.628 | 0.96 / 0.99 | -0.39 / -0.41 | 0.58 |
| oracle main independent new | s2 | 0.736 | 0.118 | 0.960 / 0.493 | 0.987 / 0.508 | 0.95 / 0.98 | -0.39 / -0.42 | 0.62 |
| c1 main shared new | s0 | 0.699 | 0.098 | 0.860 / 0.467 | 0.935 / 0.170 | 0.83 / 0.91 | -0.53 / -0.63 | 0.97 |
| c1 main shared new | s1 | 0.688 | 0.092 | 0.816 / 0.468 | 0.927 / 0.262 | 0.78 / 0.92 | -0.60 / -0.71 | 0.97 |
| c1 main shared new | s2 | 0.693 | 0.095 | 0.851 / 0.460 | 0.913 / 0.219 | 0.82 / 0.89 | -0.56 / -0.68 | 0.98 |
| c1 main independent new | s0 | 0.719 | 0.110 | 0.922 / 0.478 | 0.959 / 0.338 | 0.91 / 0.94 | -0.46 / -0.54 | 0.88 |
| c1 main independent new | s1 | 0.718 | 0.107 | 0.906 / 0.483 | 0.944 / 0.491 | 0.90 / 0.96 | -0.47 / -0.54 | 0.89 |
| c1 main independent new | s2 | 0.714 | 0.107 | 0.905 / 0.475 | 0.941 / 0.341 | 0.89 / 0.93 | -0.46 / -0.56 | 0.91 |
| oracle main shared old | s0 | 0.495 | 0.000 | 0.477 / 0.251 | 0.000 / 0.000 | 0.92 / 0.00 | -1.08 / -5.63 | 0.02 |
| oracle main shared old | s1 | 0.495 | 0.000 | 0.478 / 0.250 | 0.000 / 0.000 | 0.93 / 0.00 | -1.08 / -5.14 | 0.02 |
| oracle main shared old | s2 | 0.495 | 0.000 | 0.479 / 0.250 | 0.000 / 0.000 | 0.92 / 0.00 | -1.07 / -5.08 | 0.02 |
| oracle main independent old | s0 | 0.495 | 0.000 | 0.478 / 0.250 | 0.000 / 0.000 | 0.92 / 0.00 | -1.07 / -5.58 | 0.02 |
| oracle main independent old | s1 | 0.493 | 0.000 | 0.471 / 0.251 | 0.000 / 0.000 | 0.90 / 0.00 | -1.09 / -5.75 | 0.03 |
| oracle main independent old | s2 | 0.494 | 0.000 | 0.476 / 0.251 | 0.000 / 0.000 | 0.92 / 0.00 | -1.08 / -5.32 | 0.01 |
| c1 main shared old | s0 | 0.596 | 0.000 | 0.454 / 0.465 | 0.001 / 0.001 | 0.83 / 0.86 | -0.82 / -3.25 | 0.19 |
| c1 main shared old | s1 | 0.595 | 0.000 | 0.453 / 0.463 | 0.003 / 0.001 | 0.83 / 0.85 | -0.83 / -3.27 | 0.21 |
| c1 main shared old | s2 | 0.601 | -0.000 | 0.457 / 0.474 | 0.000 / 0.000 | 0.85 / 0.90 | -0.82 / -3.07 | 0.20 |
| c1 main independent old | s0 | 0.495 | 0.000 | 0.478 / 0.250 | 0.000 / 0.000 | 0.93 / 0.00 | -1.08 / -6.23 | 0.02 |
| c1 main independent old | s1 | 0.600 | 0.001 | 0.451 / 0.475 | 0.006 / 0.006 | 0.82 / 0.90 | -0.83 / -2.82 | 0.20 |
| c1 main independent old | s2 | 0.619 | 0.019 | 0.534 / 0.472 | 0.183 / 0.170 | 0.84 / 0.90 | -0.76 / -2.02 | 0.19 |

The masses are mean class probabilities under the full softmax; the clipped column is the fraction of steps on which
the clip at 1.0 bound.

**Predictions:**
1. **Met, exactly.** The shared old cells reproduce the pilot: +0.0000 on the argmax overall and on the expected
   overall, both sources, all three seeds.
2. **Missed, on C1 shared.** The favorite is learned in oracle shared, oracle independent and C1 independent; C1
   shared misses the overall line as above.
3. **Met.** Every new main head set learns the match, 12 of 12: matched retries 0.816–0.969, mismatched 0.460–0.495;
   the 2 × 2's form holds in all 12 (A in the disfavorite's or the shared o″ at S4 on mismatched failures
   0.975–0.999).
4. **Missed.** On the 9 head sets meeting the per-seed condition, the favorite's mass on A on matched / mismatched
   failures: oracle shared 0.978–0.986 / 0.022–0.063, oracle independent 0.987–0.993 / 0.499–0.628, C1 independent
   0.941–0.959 / 0.338–0.491. None within 0.1.
5. **Met.** The old-objective cells: 0 of 3 in each.

**Correction, recorded as such: prediction 4 predicted a value for a quantity the objective barely constrains.** On
a mismatch with the disfavorite on A, the favorite on A and the favorite on empty give the same result (R_i = 0.5) in
all eight assignments: avoidance wins the collision. The learned disfavorite puts 0.89–0.99 on A on mismatched
failures, so the favorite's mass on A there is nearly free. Its miss says little about conditioning.

**The controls' check holds:** expected overall 0.497–0.500 in all 18.

**Decision 1:** no favorite learned on A₂ (its mass on A₂ on matched failures 0.00 in every main head set).

**The readings, per source, by the rule recorded beforehand:**
- **oracle: learned with both merges.** The missing incentive along the way was the block, and sharing blocked only
  weak signals.
- **C1: learned only with independent merges.** Sharing still matters with a strong signal. This rests on a gap of
  at most 0.012 on the overall line (C1 shared 0.688–0.699), with the favorite-off drop clearing its bar in all three
  seeds (0.092–0.098).

**Reported, not read:**
- **The mismatched mass as an unconstrained direction.** With the disfavorite's mass on A on mismatched failures at
  0.89–0.99, the favorite's mismatched mass on A is nearly free (above). The independent cells leave it at
  0.338–0.628; the shared cells condition anyway (oracle 0.022–0.063, C1 0.170–0.262).
- **J_old of the new-objective heads is above that of the old-objective heads** trained on it: oracle −0.38 to −0.41
  against −1.07 to −1.09, C1 −0.46 to −0.60 against −0.76 to −1.08. So the old objective's failure is one of
  optimization: the policy the new objective finds is better under the old objective too.
- **Under the old objective, A in the independent favorite's merge without mass on A.** A in the favorite's o″ (S4n),
  matched / mismatched: oracle s0 0.24 / 0.25, s1 1.00 / 0.99, s2 0.69 / 0.68; C1 s0 0.27 / 0.28, s1 0.93 / 0.94,
  s2 0.99 / 0.99. The favorite's mass on A: oracle 0.000 on all three, C1 s0 0.000, s1 0.006, s2 0.183 / 0.170.
- **C1 independent old varies across seeds:** s0 stays on the oracle's plateau (0.495; the match not learned), s1 and
  s2 reach 0.600 and 0.619, close to C1 shared old (0.595–0.601).
- **The clip fractions:** new-objective cells 0.58–0.98 (oracle independent 0.58–0.62, oracle shared 0.80–0.85, C1
  independent 0.88–0.91, C1 shared 0.97–0.98); old-objective cells 0.01–0.21; the controls 0.00–0.06.

### A diagnostic from the final weights: the feedback heads of the shared new-objective cells (reported, not read)

**The question.** The shared oracle favorite names A on matched failures (0.978–0.986) and not on mismatched ones
(0.022–0.063), through one merge and a projection bilinear in o″. How does the one merge let it? Two quantities, for
the shared new-objective cells (oracle and C1), on each seed:
- each feedback head's attention per entry (null, h1, h2, h3, outcome), split by match status;
- A per kind at S1, in each head's own output (f1 for head 0, f2 for head 1); A₁ beside it.

No job: each run's result.json holds the staged report of every main head set on its final weights
(`hint_merge.merge_report`: the attention on the visited score trees; the ridge probes on the 2,000 score trees, fit
on even trees and scored on odd). `hint_assign --heads` reads it. Output, as produced:

| run | head set | head | attention, matched: null / h1 / h2 / h3 / outcome | mismatched | A at S1: match / mismatch | A1 at S1: match / mismatch |
|---|---|---|---|---|---|---|
| blrU_s0 | oracle_main_shared_new | 1 (on h1) | 0.001 / 0.999 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 | 0.138 / 0.138 |
| blrU_s0 | oracle_main_shared_new | 0 (other) | 0.025 / 0.070 / 0.274 / 0.401 / 0.230 | 0.003 / 0.880 / 0.036 / 0.055 / 0.026 | 0.435 / 0.992 | 0.973 / 0.155 |
| blrU_s0 | c1_main_shared_new | 1 (on h1) | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 | 0.139 / 0.139 |
| blrU_s0 | c1_main_shared_new | 0 (other) | 0.002 / 0.086 / 0.359 / 0.441 / 0.112 | 0.000 / 0.813 / 0.073 / 0.094 / 0.020 | 0.471 / 0.936 | 0.938 / 0.226 |
| blrU_s1 | oracle_main_shared_new | 0 (on h1) | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 | 0.132 / 0.132 |
| blrU_s1 | oracle_main_shared_new | 1 (other) | 0.008 / 0.080 / 0.283 / 0.419 / 0.210 | 0.001 / 0.912 / 0.028 / 0.042 / 0.017 | 0.369 / 0.995 | 0.979 / 0.109 |
| blrU_s1 | c1_main_shared_new | 0 (on h1) | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 | 0.123 / 0.123 |
| blrU_s1 | c1_main_shared_new | 1 (other) | 0.000 / 0.111 / 0.375 / 0.490 / 0.024 | 0.000 / 0.862 / 0.057 / 0.078 / 0.003 | 0.414 / 0.944 | 0.933 / 0.126 |
| blrU_s2 | oracle_main_shared_new | 1 (on h1) | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 | 0.133 / 0.133 |
| blrU_s2 | oracle_main_shared_new | 0 (other) | 0.002 / 0.041 / 0.241 / 0.526 / 0.190 | 0.000 / 0.924 / 0.018 / 0.046 / 0.012 | 0.368 / 0.986 | 0.983 / 0.144 |
| blrU_s2 | c1_main_shared_new | 0 (on h1) | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.999 / 0.999 | 0.123 / 0.124 |
| blrU_s2 | c1_main_shared_new | 1 (other) | 0.000 / 0.047 / 0.325 / 0.607 / 0.021 | 0.000 / 0.885 / 0.034 / 0.079 / 0.002 | 0.371 / 0.934 | 0.953 / 0.184 |

**Over the six head sets** (2 cells × 3 seeds):
- **the head on h1** (head 1 on s0 and on oracle s2, head 0 otherwise): attention to h1 0.999–1.000 on both kinds;
  in its output, A 0.999–1.000 on both kinds, A₁ 0.123–0.139 on both kinds;
- **the other head:**
  - attention on matched failures: h1 0.041–0.111, h2 0.241–0.375, h3 0.401–0.607; outcome 0.190–0.230 (oracle),
    0.021–0.112 (C1); null 0.000–0.025;
  - attention on mismatched failures: h1 0.880–0.924 (oracle), 0.813–0.885 (C1); every other entry ≤ 0.094;
  - in its output, A 0.368–0.435 (oracle) and 0.371–0.471 (C1) on matched failures, 0.986–0.995 and 0.934–0.944 on
    mismatched ones; A₁ 0.933–0.983 matched, 0.109–0.226 mismatched.

## Hintable walker, step 5: the stochastic walker (J_new learns the favorite at H in 3 of 4 cells on both walkers, at L only with the independent oracle; J_old in no cell; predictions 1, 2, 3, 5 met, 4 missed)

The reference is `docs/Stochastic_walker_proposal.md` (draft 3). Code: `hint_stoch.py`; the partial teacher in
`frozen.handoff_vector`; `hint_walker.greedy_walks` with `top2_at` and `teacher`. This section records the design and
the pool job first. The pre-check's table and the choice of L and H are recorded below after the pool job, before any
training. The criterion, the predictions and the decisions follow, before any training result.

**The question.** With the uniform walker, moving the logarithm inside the walker's randomness got the favorite
learned. Can the favorite become useful often enough to learn with a learned walker, one that has to obey the hints
itself? And does a head trained under a walker that sometimes tosses a coin keep its benefit when the walker stops?
This walker also charges for collisions, so the experiment can test whether the favorite learns to condition on the
match when that pays.

**The tie rule.** Step 4's long s0 and s1 walkers stay frozen, and the first walk stays greedy. Only the retry's
choice at X is randomized (the walker's second output; the first copies X):
- the two most probable of the walker's outputs (the node names and ⊥, the set the greedy decode argmaxes over);
- if the leader's share of their combined probability is below the cutoff, each with probability 1/2; otherwise the
  greedy choice;
- the rule never checks the graph or whether a hint applies;
- the chosen node is handed to the next iteration (a partial teacher: −1 hands over the iteration's own argmax), and
  the walk finishes greedily; a walk that is not a complete, correctly halted path is a failure.

**The two tables.** Per tree and hint pair, the pool stores:
- the greedy walk and the walk with the runner-up forced at X: the path (keep, revise, X > A > A₁, or invalid) and
  the choice at X (A, B or other);
- the leader's share, and whether the leader has the lower token ID.

At a cutoff, one table breaks ties toward the lower token ID and the other toward the higher. The preference is fixed
across hint pairs, so each tree carries a hidden coin, the same for all 49 pairs. Where the coin doesn't fire both
tables are greedy; at a cutoff of 0 both are step 4's table. The pool doesn't depend on the cutoff.

**The pool job** (one job, both walkers, the l40s partition). Per walker:
- **the pool:** step 4's 262,144 trees in the same order. The greedy pass is step 4's call (the same 64 queries in
  the same chunks, the same batch sizes), then the forced pass over the 49 pairs;
- **the score trees** (step 4's 2,000), **the check trees** (1,000 at the checks' seed) and **the calibration trees**
  (2,000, `episode_set` with seed 67891, apart from the pools, the check and the score trees): the same tables;
- **the reproduction check, the only part that needs L40S:** the pool's greedy codes, valid first walks, nodes,
  outside names and trees against step 4's `blrLpool_s{0,1}/pool.pt`, the count of differing trees. It must be 0 before
  any training;
- **the pre-check** on the calibration trees (no training), in the pool run's result.json.

The training jobs read every table from the pool directory and never load the hint walker. The tie decisions are fixed
once, and the training jobs can run on any GPU (recorded, never refused).

**The pre-check.** At greedy (cutoff 0) and at cutoffs of 60, 70, 75, 80, 90, 95 and 99%, on the valid calibration
trees, both tie outcomes averaged:
- the four rows: keep under (empty, A₁) and under (A, A₁); revise under (empty, A) and under (A, A);
- the invalid walks per row and their rise over greedy;
- G = row 2 − row 1, with rescues and reversals separately, and those decided at X (the two walks differ in their
  choice at X);
- S: the share of trees where (empty, A₁) keeps under exactly one tie outcome and (A, A₁) keeps under both;
- the collision cost, row 3 − row 4;
- the starting gradient on the favorite's logit for A under J_old and J_new, both slots uniform over the 2,049
  entries, per kind and on the natural mix (a third matched);
- the share of trees where the coin fires, per row.

**Eligible cutoffs** meet these on both walkers: G ≥ 0.10; rows 2 and 3 ≥ 0.95; the invalid walks rise by at most one
percentage point over greedy on each row.

**Choosing L and H.** Among pairs of eligible cutoffs (L < H), the four increases from L to H (G and S on each
walker); the pair whose smallest increase is largest; ties to the larger sum of the four increases, then the lower L.
A smallest increase below 0.02 is reported as a limitation. One eligible cutoff: the single-cutoff experiment, training
at that cutoff only. None: the trade-off reported, no training.

**Commands** (the pool job; no bench, the limit from step 4's pools, about 11 minutes per walker for the greedy pass):

```bash
PART=l40s
sbatch -p "${PART:-l40s}" -J extrap_blrSpool --time=02:00:00 slurm/extrap.sbatch hint_stoch --mode pool --walker_seeds 0,1
# after the fetch (CPU): the pre-check's table and the choice of L and H
python -m looped_lm.extrap.hint_stoch --precheck checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
```

### The pool job and the pre-check (L = 0.90, H = 0.99; recorded before any training)

One job on L40S, 38 minutes: the pools took 18.1 and 18.3 minutes. First walks valid: 0.9975 (long s0) and 0.9961
(long s1), as in step 4.

**The reproduction check is exact on both walkers.** No tree differs from step 4's pools in its trees, first walks,
nodes, codes (the 49 and the 15 outside pairs) or outside names. Both step 4's pools and these ran on L40S.

**The pre-check,** as produced (`hint_stoch --precheck`; the 2,000 calibration trees per walker, rows over the valid
ones, both tie outcomes averaged; the gradients with both slots uniform over the 2,049 entries):
**long s0** (checkpoints/extrap/blrW_long_s0; pool on NVIDIA L40S; first walks valid 0.9975; the calibration trees: 1999 valid, 1 invalid first walks). Reproduction against step 4's pool: 0 trees differ ({'x': 0, 'valid': 0, 'nodes': 0, 'codes': 0, 'extra': 0, 'outside': 0}; codes differing 0; step 4's pool on NVIDIA L40S)
| cutoff | (empty, A1) / (A, A1) / (empty, A) / (A, A) | invalid per row (rise) | G | rescues (at X) | reversals (at X) | S | collision | coin fires per row | gradient favor A, J_old: match / mismatch / mix | J_new | eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 0.9765 / 0.9975 / 0.9970 / 0.9925 | 0.0020 (+0.0000) / 0.0020 (+0.0000) / 0.0025 (+0.0000) / 0.0025 (+0.0000) | +0.0210 | 0.0220 (0.0215) | 0.0010 (0.0000) | 0.0000 | +0.0045 | 0.000 / 0.000 / 0.000 / 0.000 | +0.00756 / -0.00025 / +0.00235 | +0.00756 / -0.00025 / +0.00235 | – |
| 0.60 | 0.9712 / 0.9975 / 0.9970 / 0.9917 | 0.0020 (+0.0000) / 0.0020 (+0.0000) / 0.0025 (+0.0000) / 0.0028 (+0.0003) | +0.0263 | 0.0273 (0.0268) | 0.0010 (0.0000) | 0.0365 | +0.0053 | 0.037 / 0.000 / 0.000 / 0.005 | +0.00445 / -0.00026 / +0.00131 | +0.00877 / -0.00026 / +0.00275 | no |
| 0.70 | 0.9567 / 0.9975 / 0.9970 / 0.9912 | 0.0018 (-0.0003) / 0.0020 (+0.0000) / 0.0025 (+0.0000) / 0.0025 (+0.0000) | +0.0408 | 0.0418 (0.0413) | 0.0010 (0.0000) | 0.0765 | +0.0058 | 0.077 / 0.000 / 0.000 / 0.007 | +0.00391 / -0.00027 / +0.00112 | +0.01379 / -0.00026 / +0.00442 | no |
| 0.75 | 0.9420 / 0.9975 / 0.9970 / 0.9905 | 0.0020 (+0.0000) / 0.0020 (+0.0000) / 0.0025 (+0.0000) / 0.0025 (+0.0000) | +0.0555 | 0.0563 (0.0558) | 0.0008 (0.0000) | 0.1086 | +0.0065 | 0.109 / 0.000 / 0.001 / 0.008 | +0.00378 / -0.00028 / +0.00108 | +0.01861 / -0.00026 / +0.00603 | no |
| 0.80 | 0.9252 / 0.9975 / 0.9965 / 0.9902 | 0.0023 (+0.0003) / 0.0020 (+0.0000) / 0.0028 (+0.0003) / 0.0025 (+0.0000) | +0.0723 | 0.0730 (0.0725) | 0.0008 (0.0000) | 0.1441 | +0.0063 | 0.145 / 0.000 / 0.002 / 0.010 | +0.00375 / -0.00029 / +0.00106 | +0.02607 / -0.00023 / +0.00854 | no |
| 0.90 | 0.8909 / 0.9972 / 0.9962 / 0.9872 | 0.0023 (+0.0003) / 0.0020 (+0.0000) / 0.0028 (+0.0003) / 0.0035 (+0.0010) | +0.1063 | 0.1071 (0.1066) | 0.0008 (0.0000) | 0.2131 | +0.0090 | 0.214 / 0.001 / 0.005 / 0.018 | +0.00372 / -0.00031 / +0.00104 | +0.04256 / -0.00028 / +0.01400 | yes |
| 0.95 | 0.8534 / 0.9972 / 0.9952 / 0.9847 | 0.0025 (+0.0005) / 0.0020 (+0.0000) / 0.0035 (+0.0010) / 0.0053 (+0.0028) | +0.1438 | 0.1446 (0.1441) | 0.0008 (0.0000) | 0.2881 | +0.0105 | 0.289 / 0.001 / 0.007 / 0.025 | +0.00393 / -0.00032 / +0.00110 | +0.06054 / -0.00028 / +0.01999 | yes |
| 0.99 | 0.7774 / 0.9972 / 0.9902 / 0.9730 | 0.0043 (+0.0023) / 0.0020 (+0.0000) / 0.0060 (+0.0035) / 0.0095 (+0.0070) | +0.2199 | 0.2206 (0.2201) | 0.0008 (0.0000) | 0.4402 | +0.0173 | 0.441 / 0.001 / 0.017 / 0.050 | +0.00431 / -0.00035 / +0.00120 | +0.09877 / -0.00030 / +0.03272 | yes |

**long s1** (checkpoints/extrap/blrW_long_s1; pool on NVIDIA L40S; first walks valid 0.9961; the calibration trees: 1995 valid, 5 invalid first walks). Reproduction against step 4's pool: 0 trees differ ({'x': 0, 'valid': 0, 'nodes': 0, 'codes': 0, 'extra': 0, 'outside': 0}; codes differing 0; step 4's pool on NVIDIA L40S)
| cutoff | (empty, A1) / (A, A1) / (empty, A) / (A, A) | invalid per row (rise) | G | rescues (at X) | reversals (at X) | S | collision | coin fires per row | gradient favor A, J_old: match / mismatch / mix | J_new | eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 0.9544 / 0.9945 / 0.9935 / 0.9383 | 0.0035 (+0.0000) / 0.0030 (+0.0000) / 0.0030 (+0.0000) / 0.0040 (+0.0000) | +0.0401 | 0.0426 (0.0411) | 0.0025 (0.0000) | 0.0000 | +0.0551 | 0.000 / 0.000 / 0.000 / 0.000 | +0.01411 / -0.00027 / +0.00452 | +0.01411 / -0.00027 / +0.00452 | – |
| 0.60 | 0.9514 / 0.9945 / 0.9940 / 0.9396 | 0.0038 (+0.0003) / 0.0030 (+0.0000) / 0.0030 (+0.0000) / 0.0038 (-0.0003) | +0.0431 | 0.0454 (0.0439) | 0.0023 (0.0000) | 0.0586 | +0.0544 | 0.059 / 0.000 / 0.001 / 0.018 | +0.00988 / -0.00028 / +0.00310 | +0.01742 / -0.00028 / +0.00562 | no |
| 0.70 | 0.9353 / 0.9945 / 0.9937 / 0.9381 | 0.0038 (+0.0003) / 0.0030 (+0.0000) / 0.0030 (+0.0000) / 0.0038 (-0.0003) | +0.0591 | 0.0614 (0.0599) | 0.0023 (0.0000) | 0.1048 | +0.0556 | 0.105 / 0.000 / 0.003 / 0.035 | +0.00881 / -0.00029 / +0.00274 | +0.02312 / -0.00028 / +0.00752 | no |
| 0.75 | 0.9221 / 0.9945 / 0.9935 / 0.9371 | 0.0040 (+0.0005) / 0.0030 (+0.0000) / 0.0030 (+0.0000) / 0.0038 (-0.0003) | +0.0724 | 0.0747 (0.0732) | 0.0023 (0.0000) | 0.1404 | +0.0564 | 0.141 / 0.000 / 0.003 / 0.044 | +0.00831 / -0.00030 / +0.00257 | +0.02925 / -0.00028 / +0.00956 | no |
| 0.80 | 0.9020 / 0.9945 / 0.9930 / 0.9356 | 0.0043 (+0.0008) / 0.0030 (+0.0000) / 0.0028 (-0.0003) / 0.0038 (-0.0003) | +0.0925 | 0.0947 (0.0932) | 0.0023 (0.0000) | 0.1845 | +0.0574 | 0.185 / 0.000 / 0.005 / 0.061 | +0.00825 / -0.00031 / +0.00254 | +0.03782 / -0.00029 / +0.01241 | no |
| 0.90 | 0.8574 / 0.9945 / 0.9932 / 0.9268 | 0.0043 (+0.0008) / 0.0030 (+0.0000) / 0.0028 (-0.0003) / 0.0045 (+0.0005) | +0.1371 | 0.1393 (0.1381) | 0.0023 (0.0000) | 0.2757 | +0.0664 | 0.278 / 0.000 / 0.008 / 0.096 | +0.00870 / -0.00034 / +0.00268 | +0.05764 / -0.00030 / +0.01901 | yes |
| 0.95 | 0.8080 / 0.9945 / 0.9915 / 0.9148 | 0.0050 (+0.0015) / 0.0030 (+0.0000) / 0.0030 (+0.0000) / 0.0048 (+0.0008) | +0.1865 | 0.1887 (0.1875) | 0.0023 (0.0000) | 0.3744 | +0.0767 | 0.377 / 0.000 / 0.011 / 0.131 | +0.00916 / -0.00036 / +0.00282 | +0.08281 / -0.00031 / +0.02740 | yes |
| 0.99 | 0.7226 / 0.9942 / 0.9850 / 0.8759 | 0.0068 (+0.0033) / 0.0033 (+0.0003) / 0.0040 (+0.0010) / 0.0060 (+0.0020) | +0.2717 | 0.2734 (0.2727) | 0.0018 (0.0000) | 0.5439 | +0.1090 | 0.550 / 0.001 / 0.025 / 0.230 | +0.01007 / -0.00039 / +0.00309 | +0.12978 / -0.00034 / +0.04303 | yes |

**Eligible on every walker:** 0.90, 0.95, 0.99
- L 0.90, H 0.95: increases G_0 +0.0375, S_0 +0.0750, G_1 +0.0494, S_1 +0.0987; smallest +0.0375, sum +0.2607
- L 0.90, H 0.99: increases G_0 +0.1136, S_0 +0.2271, G_1 +0.1346, S_1 +0.2682; smallest +0.1136, sum +0.7434
- L 0.95, H 0.99: increases G_0 +0.0760, S_0 +0.1521, G_1 +0.0852, S_1 +0.1694; smallest +0.0760, sum +0.4828
**The choice:** L = 0.90, H = 0.99 (smallest increase +0.1136)

**The choice: L = 0.90, H = 0.99.** Three cutoffs are eligible on both walkers: 0.90, 0.95 and 0.99. The pair
(0.90, 0.99) has the largest smallest increase (+0.1136), above 0.02, so no limitation.

**Also reported, not read:**
- **At H the coin fires often.** Under (empty, A₁) it fires on 0.441 (long s0) and 0.550 (long s1) of the trees;
  under (A, A) on 0.050 and 0.230. Under (A, A₁) it fires on at most 0.001: the forcing hint makes the walker
  confident, as the draft expects.
- **S is about twice G at every cutoff.** Nearly all rescues are decided at X, and no reversal is.
- **The starting gradient on matched failures** under J_new against J_old: +0.0426 against +0.0037 (s0) and +0.0576
  against +0.0087 (s1) at L; +0.0988 against +0.0043 and +0.1298 against +0.0101 at H. At greedy the two are equal
  (+0.0076, +0.0141). On mismatched failures both are about −0.0003 at every cutoff.
- **The score trees** (from the same job; all valid trees), G / S / the collision cost: long s0 at greedy
  0.0235 / 0 / 0.0050, at L 0.1009 / 0.2008 / 0.0103, at H 0.2133 / 0.4251 / 0.0213; long s1 at greedy
  0.0422 / 0 / 0.0407, at L 0.1332 / 0.2668 / 0.0555, at H 0.2761 / 0.5538 / 0.1020. The criterion and the swap test
  take G and the collision cost from each training job's own score trees (the visited ones).
- **A discrepancy with the record.** At greedy, the score trees reproduce the earlier revise rates of (empty, A) and
  (A, A) on long s0 (0.9955 / 0.9905) and of (empty, A) on long s1 (0.9940). (A, A) on long s1 is 0.9533 here against
  0.9538 in `pairs_outcomes.json` (`hint_pairs`, another call path): one tree of 1,990.
- **The calibration trees' collision cost on long s1 at greedy** is 0.0551 against 0.0407 on the score trees: another
  set of 2,000 trees.

### The training jobs, the criterion, the predictions and the decisions (recorded before any training result)

**The jobs.** There is one job per walker (long s0, long s1) and head seed: step 4's replicates r0–r2, head seed =
seed + 100·r. That makes 6 jobs, all at L = 0.90 and H = 0.99. Each job:
- uses step 4's pool permutation for its head seed, with every head set on the same batches;
- starts from step 4's initialization per arm: `torch.manual_seed(head seed)`, a HintHeads, W_f scaled on the step-0
  batch with the arm's input. The shared head sets take that head, the independent ones its twin.

It trains 32 head sets:
- **16 main:** {shared, independent} × {oracle, C1} × {J_old, J_new} × {L, H};
- **12 controls:** requirement off, observation off, both off, per source; independent merges; J_new; at L and at H;
- **4 greedy baselines:** {shared, independent} × {oracle, C1}, step 4's objective on the greedy table (where J_old =
  J_new).

Every comparison the readings make, L against H included, is within one job and one GPU. The rest is as in step 4:
10,000 steps of 128, AdamW at 1e-3, warmup 200, weight decay 0.1, the clip at 1.0, no hint labels. A failure where
either table has no successful pair is out of the loss and counted. The device is recorded, and none is refused. The
greedy shared cells train as step 4's head sets of the same seed and replicate. On a tiny run on one device they are
bit-for-bit equal; on another GPU type they are this job's baselines, not a reproduction.

**The objectives.** For a failure, R_i is the retry's success under table i, averaged over both hint distributions
and the compatible targets. J_old = log((R₀ + R₁)/2); J_new = (log R₀ + log R₁)/2.

**The evaluation.** Every head set is scored on its walker's 2,000 score trees (step 4's) under greedy, L and H
execution. Only the retry's decision at X changes between rules, and the hint distributions are averaged under every
rule. In each cell:
- the expected two-attempt success (an invalid first walk counted as a failure) and the retries per kind;
- the favorite set to empty, the disfavorite's full distribution kept: the drop on matched retries and on overall;
- rescues and reversals on matched failures: per failure and tie outcome, the mean of max(0, R − R_off) and of
  max(0, R_off − R);
- both argmax decodes (over the 2,049 entries, over the seven classes);
- whether the head set learned the match: matched and mismatched expected retries both ≥ 0.40 (the pilot's units, a
  mismatched retry at most 0.5);
- the swap test.

For the main and greedy head sets, also:
- each slot's class probabilities per condition;
- the probes for A, A₁ and A₂ per kind on each merge copy, and the attention split.

The clip fraction is reported for every head set. Held-out types are not scored. **Logged, not read:** at steps 0 and
100 and every 500, on the 1,000 check trees under each head set's own rule: the expected overall, the retries per
kind, the drop on matched retries, the favorite's mass on A per kind, the clip fraction. Every 2,000 steps, the probes
on the main and greedy head sets.

**The swap test.** Within one tree, the matched and the mismatched case that share A's type exchange their favorite
distributions, each keeping its own avoid distribution. The pairs are (r, a) = (0, 0) with (1, 0), and (1, 1) with
(0, 1). The loss is in acceptance: keep on a matched retry, revise on a mismatched one. It is reported on each kind,
under each rule, raw and as a fraction of its **reference**, the ideal conditional head's loss on the same trees. That
head favors A with avoid A₁ on matches and favors empty with avoid A on mismatches, so the reference is G on matched
retries and the collision cost on mismatched ones. The reference is not a bound: a head can lose more than it, or
gain.

**The criterion** (the draft's, set before results) applies only where the training and execution cutoffs match. For
each walker, a cell learns the favorite when at least 2 of 3 head seeds meet both conditions in the same seed:
- the expected two-attempt success is ≥ 0.70;
- disabling the favorite lowers matched retry success by ≥ G/2, with G (row 2 − row 1) measured on the job's score
  trees at that cutoff.

The earlier 0.05 drop in overall success is reported beside it.

**Predictions** (draft 3's, set before the pool job and the results):
1. **Pre-check:** at least two common cutoffs are eligible, the lowest above 75%. *The pre-check has already run;
   result: met (0.90, 0.95, 0.99 eligible; the lowest 0.90).*
2. **Learnability, the primary read:** under J_new at H, independent merges pass for both sources on both walkers,
   and the shared oracle passes as well. Shared C1 is less reliable and is reported, not predicted. No prediction at
   L. Met when independent oracle, independent C1 and shared oracle are each learned under J_new at H on both
   walkers.
3. **J_old** learns the favorite in no cell, at either cutoff.
4. **Transfer to greedy execution:** for the independent J_new heads trained at H, under greedy execution:
   - matched retry success exceeds the paired greedy-trained baseline by ≥ 0.01;
   - with the favorite disabled in both, the difference is within 0.005;
   - the gain in overall success is at most 0.01.

   The paired baseline is the same job's independent greedy head set of the same source. For each walker and source,
   the three conditions must hold in the same seed in at least 2 of 3 seeds; the prediction is met when all four
   (walker, source) pairs hold.
5. **Conditioning:** in the shared J_new oracle cells trained at H, under execution at H on long s1, the swap loss on
   mismatched retries is at least half of its reference (the collision cost), in at least 2 of 3 seeds.

**Readings,** per walker, source, merge and cutoff. Any other pattern is recorded and examined before it is read.
- **The primary read:**
  - both objectives pass: the added uncertainty alone suffices;
  - only J_new passes: rewarding success on each tie outcome separately is what makes the favorite learnable with a
    learned walker;
  - neither passes: a favorite that decides about G of the matched retries is not enough, even with the log moved.

  The comparison between the objectives is read together with S: where S is small, the two are expected to agree.
  On the score trees, S is 0.20 and 0.27 at L, and 0.43 and 0.55 at H.
- **L against H** (per walker, source, merge and objective): a pass at H but not at L says learnability depends on the
  size of the signal between those two values of G and S. It does not locate a threshold.
- **Transfer:** a greedy advantage that vanishes with the favorite disabled is transfer through the favorite. Whether
  it survives the collision costs overall is reported, not predicted beyond prediction 4.
- **Conditioning:** swap losses near their references mean useful conditioning; losses near zero mean an
  unconditional favorite.

Option A (sampling at the walker's own probabilities) is not run.

**Decisions** on points the draft left open:
1. **The output set** of the tie rule: the node names and ⊥.
2. **The partial teacher** in `frozen.handoff_vector`, with the full test suite passing and the pool job's
   reproduction check exact before any training (both hold: above).
3. **"Decided at X":** the two walks differ in their choice at X.
4. **What hides the tie outcome:** the objective averages both tables. The head does see the node names.
5. **The swap test:** raw losses and their fractions of the ideal conditional head's losses, called references, not
   bounds.
6. **The tie-break for L and H:** the larger sum of the four increases, then the lower L (not needed: above).
7. **The starting gradient:** both slots uniform over the 2,049 entries, per kind and on the natural mix.
8. **"Untouched":** no cutoff choice uses the score trees.
9. **L and H trained in the same job**, with the greedy baselines inside each job. Training goes to any GPU; only the
   pool job needed L40S.
10. **No bench.**
11. **Also fixed here:** the reading of predictions 2 and 4 as stated above; rescues and reversals as defined in the
    evaluation; held-out types not scored; the criterion's G taken from each job's own score trees (the visited ones).

**Commands** (the partition left to PART):

```bash
for s in 0 1; do
    for r in 0 1 2; do
        sbatch -p "${PART:-l40s}" -J extrap_blrS_s${s}_r${r} --time=04:00:00 slurm/extrap.sbatch hint_stoch \
            --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
            --pool checkpoints/extrap/blrSpool_s$s --seed $s --replicate $r --cutoffs 0.90,0.99 \
            --run_name blrS_s${s}_r${r}
    done
done
# after the fetch (CPU)
python -m looped_lm.extrap.hint_stoch --report checkpoints/extrap/blrS_s?_r?
```

**Cost.** The pool job took 38 minutes on L40S. A training job has 32 head sets against step 4's 10 (28–31 minutes on
L40S), plus the evaluation under three rules, the swap test and the probes: about 1.5–2 hours on L40S. The limit is 4
hours, because another GPU type may be slower; a preempted job resumes from its checkpoint when resubmitted. In all,
about 10–12 GPU-hours.

### Result (J_new learns the favorite at H in 3 of 4 cells on both walkers, at L only with the independent oracle; J_old in no cell; predictions 1, 2, 3, 5 met, 4 missed)

Six jobs: blrS_s0_r0, s0_r2, s1_r0 and s1_r2 on L40S; blrS_s0_r1 on A100-PCIE-40GB, blrS_s1_r1 on A100 80GB PCIe (the
device recorded in each run; the pool on L40S). About 58–86 minutes each, from the files' times; the median step
311–509 ms. Output of `hint_stoch --report`, as produced; the table below is from the six result.json files.

**The score trees** (identical in the three replicates of each walker, the A100 runs included):

| walker | greedy: G / collision cost | L: G / S / collision cost | H: G / S / collision cost |
|---|---|---|---|
| long s0 | +0.0236 / +0.0050 | +0.1008 / 0.2005 / +0.0103 | +0.2128 / 0.4241 / +0.0214 |
| long s1 | +0.0423 / +0.0407 | +0.1333 / 0.2671 / +0.0551 | +0.2764 / 0.5543 / +0.1016 |

**The criterion** (expected overall ≥ 0.70 and the favorite-off drop on matched retries ≥ G/2 in the same seed, in at
least 2 of 3 seeds per walker, at the cell's own cutoff); seeds meeting it, of 3:

| cell | long s0, L | long s0, H | long s1, L | long s1, H |
|---|---|---|---|---|
| oracle, independent, J_new | 3: learned | 3: learned | 3: learned | 3: learned |
| oracle, shared, J_new | 0 | 3: learned | 0 | 2: learned |
| C1, independent, J_new | 0 | 2: learned | 1 | 3: learned |
| C1, shared, J_new | 0 | 0 | 0 | 0 |
| each J_old cell (8 per walker) | 0 | 0 | 0 | 0 |

The J_new main head sets at their own cutoff, per seed:

| cell (J_new) | walker | cutoff | seed | expected overall | drop on matched retries (G/2) | meets | retries: match / mismatch | favorite on A: match / mismatch | swap fraction: match / mismatch | clipped |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle independent | long s0 | L | r0 | 0.7293 | 0.077 (0.050) | yes | 0.945 / 0.488 | 0.77 / 0.39 | 0.36 / 0.43 | 0.71 |
| oracle independent | long s0 | L | r1 | 0.7286 | 0.077 (0.050) | yes | 0.938 / 0.491 | 0.79 / 0.41 | 0.37 / 0.48 | 0.72 |
| oracle independent | long s0 | L | r2 | 0.7276 | 0.077 (0.050) | yes | 0.936 / 0.489 | 0.77 / 0.39 | 0.36 / 0.43 | 0.71 |
| oracle independent | long s1 | L | r0 | 0.7228 | 0.103 (0.067) | yes | 0.932 / 0.487 | 0.80 / 0.19 | 0.59 / 0.63 | 0.71 |
| oracle independent | long s1 | L | r1 | 0.7228 | 0.100 (0.067) | yes | 0.934 / 0.486 | 0.78 / 0.18 | 0.57 / 0.60 | 0.69 |
| oracle independent | long s1 | L | r2 | 0.7241 | 0.096 (0.067) | yes | 0.937 / 0.487 | 0.74 / 0.15 | 0.58 / 0.61 | 0.71 |
| oracle independent | long s0 | H | r0 | 0.7293 | 0.183 (0.106) | yes | 0.949 / 0.486 | 0.88 / 0.26 | 0.59 / 0.74 | 0.69 |
| oracle independent | long s0 | H | r1 | 0.7274 | 0.185 (0.106) | yes | 0.946 / 0.484 | 0.89 / 0.27 | 0.60 / 0.78 | 0.70 |
| oracle independent | long s0 | H | r2 | 0.7293 | 0.186 (0.106) | yes | 0.948 / 0.487 | 0.90 / 0.30 | 0.58 / 0.73 | 0.69 |
| oracle independent | long s1 | H | r0 | 0.7236 | 0.244 (0.138) | yes | 0.942 / 0.484 | 0.91 / 0.09 | 0.79 / 0.84 | 0.68 |
| oracle independent | long s1 | H | r1 | 0.7210 | 0.239 (0.138) | yes | 0.929 / 0.485 | 0.89 / 0.08 | 0.79 / 0.83 | 0.67 |
| oracle independent | long s1 | H | r2 | 0.7201 | 0.230 (0.138) | yes | 0.928 / 0.484 | 0.86 / 0.06 | 0.77 / 0.82 | 0.68 |
| oracle shared | long s0 | L | r0 | 0.7113 | 0.008 (0.050) | no | 0.866 / 0.492 | 0.09 / 0.09 | -0.01 / 0.01 | 0.69 |
| oracle shared | long s0 | L | r1 | 0.7089 | 0.008 (0.050) | no | 0.861 / 0.489 | 0.09 / 0.08 | 0.01 / 0.01 | 0.69 |
| oracle shared | long s0 | L | r2 | 0.7113 | 0.008 (0.050) | no | 0.867 / 0.491 | 0.10 / 0.09 | -0.00 / 0.03 | 0.69 |
| oracle shared | long s1 | L | r0 | 0.7014 | 0.016 (0.067) | no | 0.838 / 0.491 | 0.14 / 0.03 | 0.09 / 0.11 | 0.71 |
| oracle shared | long s1 | L | r1 | 0.7038 | 0.015 (0.067) | no | 0.850 / 0.490 | 0.14 / 0.03 | 0.09 / 0.11 | 0.70 |
| oracle shared | long s1 | L | r2 | 0.6999 | 0.016 (0.067) | no | 0.834 / 0.490 | 0.15 / 0.03 | 0.09 / 0.12 | 0.70 |
| oracle shared | long s0 | H | r0 | 0.7095 | 0.115 (0.106) | yes | 0.863 / 0.490 | 0.59 / 0.04 | 0.50 / 0.60 | 0.75 |
| oracle shared | long s0 | H | r1 | 0.7089 | 0.117 (0.106) | yes | 0.862 / 0.489 | 0.58 / 0.05 | 0.51 / 0.60 | 0.76 |
| oracle shared | long s0 | H | r2 | 0.7093 | 0.121 (0.106) | yes | 0.861 / 0.490 | 0.61 / 0.04 | 0.54 / 0.60 | 0.77 |
| oracle shared | long s1 | H | r0 | 0.6999 | 0.159 (0.138) | no | 0.836 / 0.489 | 0.62 / 0.02 | 0.56 / 0.61 | 0.87 |
| oracle shared | long s1 | H | r1 | 0.7072 | 0.199 (0.138) | yes | 0.869 / 0.487 | 0.77 / 0.02 | 0.70 / 0.77 | 0.86 |
| oracle shared | long s1 | H | r2 | 0.7044 | 0.180 (0.138) | yes | 0.857 / 0.487 | 0.68 / 0.02 | 0.63 / 0.66 | 0.87 |
| C1 independent | long s0 | L | r0 | 0.6992 | 0.043 (0.050) | no | 0.863 / 0.469 | 0.46 / 0.41 | 0.05 / 0.09 | 0.94 |
| C1 independent | long s0 | L | r1 | 0.7015 | 0.045 (0.050) | no | 0.878 / 0.466 | 0.46 / 0.40 | 0.06 / 0.09 | 0.94 |
| C1 independent | long s0 | L | r2 | 0.6981 | 0.044 (0.050) | no | 0.860 / 0.468 | 0.47 / 0.42 | 0.05 / 0.08 | 0.94 |
| C1 independent | long s1 | L | r0 | 0.7011 | 0.082 (0.067) | yes | 0.879 / 0.470 | 0.67 / 0.18 | 0.45 / 0.50 | 0.93 |
| C1 independent | long s1 | L | r1 | 0.6971 | 0.070 (0.067) | no | 0.871 / 0.466 | 0.56 / 0.21 | 0.33 / 0.34 | 0.93 |
| C1 independent | long s1 | L | r2 | 0.6962 | 0.069 (0.067) | no | 0.862 / 0.468 | 0.55 / 0.19 | 0.34 / 0.36 | 0.92 |
| C1 independent | long s0 | H | r0 | 0.7015 | 0.150 (0.106) | yes | 0.886 / 0.462 | 0.74 / 0.27 | 0.45 / 0.77 | 0.93 |
| C1 independent | long s0 | H | r1 | 0.7013 | 0.155 (0.106) | yes | 0.882 / 0.464 | 0.78 / 0.34 | 0.42 / 0.66 | 0.94 |
| C1 independent | long s0 | H | r2 | 0.6983 | 0.145 (0.106) | no | 0.866 / 0.465 | 0.73 / 0.29 | 0.42 / 0.66 | 0.94 |
| C1 independent | long s1 | H | r0 | 0.7018 | 0.224 (0.138) | yes | 0.888 / 0.466 | 0.87 / 0.10 | 0.71 / 0.82 | 0.93 |
| C1 independent | long s1 | H | r1 | 0.7033 | 0.219 (0.138) | yes | 0.899 / 0.464 | 0.83 / 0.08 | 0.71 / 0.82 | 0.92 |
| C1 independent | long s1 | H | r2 | 0.7000 | 0.210 (0.138) | yes | 0.874 / 0.470 | 0.81 / 0.08 | 0.69 / 0.77 | 0.92 |
| C1 shared | long s0 | L | r0 | 0.6917 | 0.002 (0.050) | no | 0.832 / 0.469 | 0.03 / 0.07 | -0.04 / -0.04 | 0.93 |
| C1 shared | long s0 | L | r1 | 0.6915 | 0.003 (0.050) | no | 0.826 / 0.472 | 0.04 / 0.08 | -0.05 / -0.04 | 0.93 |
| C1 shared | long s0 | L | r2 | 0.6897 | 0.003 (0.050) | no | 0.813 / 0.475 | 0.05 / 0.08 | -0.04 / -0.04 | 0.94 |
| C1 shared | long s1 | L | r0 | 0.6844 | 0.003 (0.067) | no | 0.798 / 0.477 | 0.05 / 0.04 | -0.01 / 0.02 | 0.93 |
| C1 shared | long s1 | L | r1 | 0.6819 | 0.003 (0.067) | no | 0.800 / 0.471 | 0.05 / 0.04 | -0.00 / 0.01 | 0.92 |
| C1 shared | long s1 | L | r2 | 0.6832 | 0.002 (0.067) | no | 0.792 / 0.477 | 0.05 / 0.03 | -0.01 / 0.01 | 0.93 |
| C1 shared | long s0 | H | r0 | 0.6836 | 0.095 (0.106) | no | 0.791 / 0.474 | 0.51 / 0.07 | 0.38 / 0.52 | 0.96 |
| C1 shared | long s0 | H | r1 | 0.6853 | 0.096 (0.106) | no | 0.800 / 0.473 | 0.50 / 0.08 | 0.37 / 0.54 | 0.96 |
| C1 shared | long s0 | H | r2 | 0.6854 | 0.101 (0.106) | no | 0.798 / 0.474 | 0.54 / 0.08 | 0.40 / 0.57 | 0.96 |
| C1 shared | long s1 | H | r0 | 0.6806 | 0.126 (0.138) | no | 0.786 / 0.475 | 0.49 / 0.04 | 0.42 / 0.46 | 0.97 |
| C1 shared | long s1 | H | r1 | 0.6782 | 0.123 (0.138) | no | 0.776 / 0.475 | 0.50 / 0.04 | 0.41 / 0.47 | 0.96 |
| C1 shared | long s1 | H | r2 | 0.6771 | 0.129 (0.138) | no | 0.768 / 0.477 | 0.52 / 0.04 | 0.43 / 0.48 | 0.97 |

The masses are mean class probabilities under the full softmax on the visited score trees; the swap fractions are the
swap test's losses over their references at the cell's own cutoff; the clipped column is the fraction of steps on which
the clip at 1.0 bound. The J_old head sets: expected overall 0.681–0.710 at L and 0.648–0.683 at H, the favorite-off
drop on matched retries −0.003 to +0.002. The greedy baselines under greedy execution: expected overall 0.700–0.729.

**Predictions:**
1. **Met** (recorded with the pre-check): 0.90, 0.95 and 0.99 eligible.
2. **Met.** Under J_new at H, independent oracle, independent C1 and shared oracle are each learned on both walkers.
   Shared C1, reported, not predicted: learned on neither (its drop 0.095–0.101 against 0.106 on long s0, 0.123–0.129
   against 0.138 on long s1; overall 0.677–0.685).
3. **Met.** J_old learns the favorite in no cell, at either cutoff.
4. **Missed, on the favorite-off condition.** Under greedy execution, the independent J_new heads trained at H against
   the paired greedy baseline; per seed, the matched gain / the favorite-off difference / the overall gain:

   | walker, source | r0 | r1 | r2 | held |
   |---|---|---|---|---|
   | long s0, oracle | +0.0299 / +0.0121 / +0.0073 | +0.0244 / +0.0056 / +0.0044 | +0.0267 / +0.0105 / +0.0062 | no |
   | long s0, C1 | +0.0280 / +0.0101 / +0.0042 | +0.0336 / +0.0157 / +0.0050 | +0.0092 / −0.0072 / +0.0031 | no |
   | long s1, oracle | +0.0325 / +0.0002 / +0.0092 | +0.0342 / +0.0024 / +0.0083 | +0.0248 / −0.0054 / +0.0053 | yes |
   | long s1, C1 | +0.0185 / −0.0153 / +0.0041 | +0.0446 / +0.0114 / +0.0086 | +0.0230 / −0.0114 / +0.0063 | no |

   **Post hoc: a measurement made after the results, not a prediction.** The favorite's added contribution under
   greedy execution: the matched gain minus the favorite-off difference, which is the stochastic head's favorite-off
   drop on matched retries minus the greedy baseline's. Its ratio to the greedy G on the score trees (0.0236 on long
   s0, 0.0423 on long s1), and the overall gain beside it:

   | walker, source | seed | matched gain | favorite-off difference | added contribution (drops: stochastic / baseline) | over greedy G | overall gain |
   |---|---|---|---|---|---|---|
   | long s0, oracle | r0 | +0.0299 | +0.0121 | +0.0178 (+0.0204 / +0.0026) | 0.75 | +0.0073 |
   | long s0, oracle | r1 | +0.0244 | +0.0056 | +0.0188 (+0.0212 / +0.0024) | 0.79 | +0.0044 |
   | long s0, oracle | r2 | +0.0267 | +0.0105 | +0.0162 (+0.0201 / +0.0039) | 0.69 | +0.0062 |
   | long s0, C1 | r0 | +0.0280 | +0.0101 | +0.0179 (+0.0173 / −0.0006) | 0.76 | +0.0042 |
   | long s0, C1 | r1 | +0.0336 | +0.0157 | +0.0179 (+0.0176 / −0.0004) | 0.76 | +0.0050 |
   | long s0, C1 | r2 | +0.0092 | −0.0072 | +0.0164 (+0.0160 / −0.0004) | 0.69 | +0.0031 |
   | long s1, oracle | r0 | +0.0325 | +0.0002 | +0.0323 (+0.0376 / +0.0053) | 0.76 | +0.0092 |
   | long s1, oracle | r1 | +0.0342 | +0.0024 | +0.0318 (+0.0373 / +0.0056) | 0.75 | +0.0083 |
   | long s1, oracle | r2 | +0.0248 | −0.0054 | +0.0302 (+0.0348 / +0.0046) | 0.71 | +0.0053 |
   | long s1, C1 | r0 | +0.0185 | −0.0153 | +0.0338 (+0.0344 / +0.0007) | 0.80 | +0.0041 |
   | long s1, C1 | r1 | +0.0446 | +0.0114 | +0.0332 (+0.0341 / +0.0009) | 0.79 | +0.0086 |
   | long s1, C1 | r2 | +0.0230 | −0.0114 | +0.0344 (+0.0337 / −0.0007) | 0.81 | +0.0063 |

   The added contribution is +0.0162 to +0.0188 on long s0 and +0.0302 to +0.0344 on long s1. That is 0.69–0.81 of
   the greedy G in all 12 runs. The greedy baselines' own favorite-off drop is −0.0007 to +0.0056. The overall gain
   is +0.0031 to +0.0092.

5. **Met.** The shared J_new oracle at H, executed at H on long s1: the swap loss on mismatched retries +0.0623,
   +0.0785, +0.0675 against the reference +0.1016 (fractions 0.61, 0.77, 0.66).

**The readings, by the rule recorded beforehand:**
- **At H,** only J_new passes for oracle independent, oracle shared and C1 independent, on both walkers: rewarding
  success on each tie outcome separately is what makes the favorite learnable with a learned walker. C1 shared:
  neither passes.
- **At L,** only J_new passes for oracle independent, on both walkers; every other (source, merge): neither passes.
- **L against H:** oracle shared J_new and C1 independent J_new pass at H but not at L, on both walkers: by the
  recorded reading, learnability depends on the size of the signal between those values of G and S (not a
  threshold). Oracle independent J_new passes at both; every J_old cell and C1 shared J_new at neither.

**The controls:** expected overall 0.490–0.498 in all 72 (12 per job); the favorite-off drop on matched retries −0.001
to +0.051 at their own cutoffs; clipped 0.00–0.30. The largest drop is blrS_s1_r1's (long s1, head seed 101, A100)
`oracle_req_off_indep_new_H`: the oracle source, the requirement withheld, J_new, trained and executed at H. Drop
0.0505 (G/2 there is 0.138), expected overall 0.4908. Its favorite's mass on A is 0.1825 on matched failures and 0.1825
on mismatched ones (per condition 0.1829 / 0.1821 / 0.1829 / 0.1821; the rest on empty, 0.81); it cannot see the
requirement, so it cannot condition on the match. **Recorded as a favorite that pays without the match** (favoring A
everywhere), not as leakage. The next two are of the same kind, on blrS_s1_r0 at H: oracle 0.025, C1 0.044, overall
0.491–0.492.

**Reported, not read:**
- **The 0.70 line is harder at H.** The tie rule lowers the attainable overall success: the J_old heads reach
  0.648–0.683 at H against 0.681–0.710 at L. Three cell verdicts would change with the line moved by 0.004, all on
  seeds whose drop clears G/2: C1 independent J_new at H on long s0 (0.7015, 0.7013, 0.6983: learned), at H on long s1
  (0.7018, 0.7033, 0.7000: learned), at L on long s1 (0.7011, 0.6971, 0.6962: not learned). Oracle shared J_new at H
  on long s1, r0, fails at 0.6999 with its drop clearing; the cell is learned on the other two seeds.
- **The L-against-H reading rests on different grounds by cell:**
  - shared oracle J_new fails at L on the favorite: drop 0.008 (long s0) and 0.015–0.016 (long s1) against G/2 0.050
    and 0.067;
  - independent C1 J_new on long s1 fails at L on the overall line (0.6962–0.7011), with its drop clearing G/2 in
    every seed (0.069–0.082 against 0.067);
  - independent C1 J_new on long s0 fails at L on both, narrowly: drop 0.043–0.045 against 0.050, overall
    0.6981–0.7015.

  So "learnability depends on the size of the signal" holds cleanly for shared oracle only.
- **Prediction 4, missed on the favorite-off condition.** The matched gain under greedy execution is real (+0.009 to
  +0.045, ≥ 0.01 in 11 of 12), but with the favorite disabled in both, the heads still differ by up to ±0.016. So
  stochastic training changed more of the head than the favorite.
- **The independent favorites' mismatched mass on A tracks the collision cost across walkers:** at H, 0.26–0.34 on
  long s0 (oracle 0.26–0.30, C1 0.27–0.34; collision cost 0.021) against 0.06–0.10 on long s1 (0.10); at L,
  0.39–0.42 on long s0 (0.010) against 0.15–0.21 on long s1 (0.055).
- **The J_new favorites condition on the match.** Shared oracle at H puts 0.58–0.77 on A on matched failures and
  0.02–0.05 on mismatched ones. The mismatched swap fractions at H: 0.66–0.84 in the independent cells, 0.60–0.77 for
  the shared oracle.
- **Shared oracle at L barely uses the favorite:** drop 0.008–0.016 and mass on A 0.09–0.15 on matched failures,
  against 0.077–0.103 and 0.74–0.80 for the independent oracle at L.
- **The tables are GPU-independent:** G, S and the collision cost are identical across the three replicates of each
  walker, the A100 runs included. The head training differs by device, as expected.
- **The clip fractions:** J_new main cells 0.67–0.97 (oracle independent 0.67–0.72, oracle shared 0.69–0.87, C1
  independent 0.92–0.94, C1 shared 0.92–0.97); J_old 0.62–0.91; the greedy baselines 0.67–0.92; the controls
  0.00–0.30.

### A check from the pools: a best pair common to both tie outcomes (post hoc, no training)

**Post hoc: a measurement made after the results, not a prediction.** Per walker, under greedy, L and H execution, on
the score trees and on the pool: the share of failures where no single hint pair (of the 49) is best under both tie
outcomes. That is, max R₀ and max R₁ are not reached by the same pair. Here R_i is a pair's success under table i:
keep on matched failures, revise on mismatched ones. A table with no successful pair has every pair at its maximum.
Where the share is 0, the two objectives share their optimum per failure. The check is reported per kind of failure,
on the valid first walks. Beside it:
- the share of failures in the loss (both tables with a successful pair);
- the first share among those failures.

Under greedy execution the two tables are one, so the share there is 0 by construction.

The pools' tensors (pool.pt, sets.pt) stay on the cluster, so the check runs as one short job (`hint_stoch
--optimum`: no walker, no training), any GPU. It writes optimum.json in each pool run and prints the table.

**Result** (job 78930, as produced; the counts from optimum.json). The share is 0 in every cell on the score trees.
On the pool it is at most 16 failures of about 261,000:

| walker | trees | rule | failures with no common best pair: matched / mismatched | not in the loss: matched / mismatched |
|---|---|---|---|---|
| long s0 | score (1,997 valid) | greedy | 0 / 0 | 0 / 0 |
| long s0 | score | L (0.90) | 0 / 0 | 0 / 0 |
| long s0 | score | H (0.99) | 0 / 0 | 1 / 0 |
| long s0 | pool (261,490 valid) | greedy | 0 / 0 | 14 / 8 |
| long s0 | pool | L | 0 / 0 | 37 / 20 |
| long s0 | pool | H | 3 / 16 | 64 / 50 |
| long s1 | score (1,990 valid) | greedy | 0 / 0 | 0 / 0 |
| long s1 | score | L | 0 / 0 | 1 / 0 |
| long s1 | score | H | 0 / 0 | 1 / 1 |
| long s1 | pool (261,122 valid) | greedy | 0 / 0 | 90 / 45 |
| long s1 | pool | L | 1 / 1 | 217 / 61 |
| long s1 | pool | H | 1 / 14 | 368 / 135 |

By the check's definition, J_old and J_new share their optimum on every failure of the score trees. On the pool they
share it on all but at most 16 failures (0.006%), at H on mismatched failures.

**The limit.** The check lets each failure take its own best pair. The head cannot: its favorite and its disfavorite
are factorized and shared across failures. So a common optimum per failure does not show that the two objectives have
the same optimum over the head's parameters.

**The rule policy's count** (post hoc, from the same tables), against that limit. The rule policy is (A, A₁) on a
match and (empty, A) on a mismatch: names in the record, conditioned only on the match, so the head can express it.
The count is the share of failures where the rule policy reaches the per-failure maximum in both tables, per walker,
rule, tree set and kind. Where that share is 1, the rule policy maximizes every term of both objectives: it is a
common optimum the head can express, which answers the limit for those failures. Where it is below 1, the shares are
listed and the limit stands. `hint_stoch --optimum` computes it beside the check, recomputing an optimum.json written
before it:

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrSopt2 --time=00:30:00 slurm/extrap.sbatch hint_stoch \
    --optimum checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1 --cutoffs 0.90,0.99
# after the fetch (CPU; reads optimum.json)
python -m looped_lm.extrap.hint_stoch --optimum checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
```

**The count** (jobs 78933 and 78934, the same command submitted twice, identical output; as produced). Per cell, the
share of failures where the rule policy reaches the maximum of both tables, with the failures where it doesn't:

| walker | trees | rule | matched | mismatched |
|---|---|---|---|---|
| long s0 | score (1,997 valid) | greedy | 0.9975 (5) | 0.9955 (9) |
| long s0 | score | L (0.90) | 0.9975 (5) | 0.9930 (14) |
| long s0 | score | H (0.99) | 0.9975 (5) | 0.9850 (30) |
| long s0 | pool (261,490 valid) | greedy | 0.9979 (555) | 0.9967 (860) |
| long s0 | pool | L | 0.9979 (560) | 0.9938 (1,622) |
| long s0 | pool | H | 0.9975 (652) | 0.9861 (3,625) |
| long s1 | score (1,990 valid) | greedy | 0.9960 (8) | 0.9940 (12) |
| long s1 | score | L | 0.9960 (8) | 0.9869 (26) |
| long s1 | score | H | 0.9960 (8) | 0.9784 (43) |
| long s1 | pool (261,122 valid) | greedy | 0.9954 (1,201) | 0.9939 (1,586) |
| long s1 | pool | L | 0.9953 (1,237) | 0.9884 (3,020) |
| long s1 | pool | H | 0.9952 (1,264) | 0.9749 (6,557) |

The share is below 1 in every cell, so the limit stands throughout. The shares are 0.9952–0.9979 on matched
failures and 0.9749–0.9967 on mismatched ones; the mismatched share falls from greedy to L to H on both walkers and
both tree sets. Under greedy execution the misses equal the score trees' (A, A₁) and (empty, A) rows: 1 − 0.9975 and
1 − 0.9955 on long s0, 1 − 0.9960 and 1 − 0.9940 on long s1.

## Hintable walker, step 6: the walker's own states (the own cells learned in no cell on either walker; the stage A cells reproduce step 5; predictions 1 and 2 missed, 3 met, 4 not read; the diagnostic's rule fails: B gains 0.22–0.48 of what A loses; the revised reading: the head takes its names from h₁)

The reference is `docs/Own_states_proposal.md` (discussion draft, 30 December 2026). Code: `hint_own.py`;
`hint_walker.first_labels` (first_attempt's labels from a first walk). This section records the design and the record
job first. The reproduction count, the pre-check's table and the gate are recorded below after the record job, before
any training. The criterion, the predictions and the decisions follow, before any training result.

**The own record.** The hintable walker's greedy first walk with empty hints (query X, empty, empty) is the walk that
defined A and A₁ in step 5. Its iteration 1 decodes X, so by role the entries are iteration 2 (input E(X), decodes A:
h₁), iteration 3 (input E(A), decodes A₁: h₂) and iteration 4 (input E(A₁): h₃); the stage A record's are its
iterations 1–3. The states are the final-norm states at the "?", as `forced_record`'s. A's observed type is added to h₁
by `key_entry1`, with the stage A walker's name embeddings, as for the stage A record. The outcome entry, o′ (the oracle,
or C1's frozen merge on stage A states) and the rest are step 5's.

**The record job** (one job on L40S, both walkers): the first walk on step 5's pool, score and check trees, computed as
`hint_walker.greedy_walks` computes it, in step 5's batches (1,024 trees, the walker on 64 at a time), with the states
kept: `own.pt` beside `pool.pt` and `sets.pt` (fp32, about 0.8 GB per walker), nothing existing overwritten. The check
against step 5: per tree set, the trees whose X, validity or labels (A, B, A₁, A₂, B₁, B₂) differ; training refuses a
record that isn't exact. Reported beside it, on the trees valid in both: the choice at X and the leader's share against
pair (empty, empty) in step 5 (the same query, computed there among 64).

**The pre-check** (the score trees' valid first walks, per walker, both records): the staged probe (`probe_kinds`: ridge
to the name embedding, the nearest of the tree's seven names, fit on even trees and scored on odd) for A at h₁ and A₁
at h₂ and h₃, per kind. The record's entries don't depend on the requirement, so the matched and the mismatched
conditions hold the same entries and the two kinds share their data; both are reported. From h₁ (keyed per condition,
grouped by tree): a logistic probe for whether the coin fires under (empty, A₁) at H, scored by AUC (the read); a ridge
probe for the first walk's leader share at X, its R² with the share's quartiles beside it. **The gate:** A ≥ 0.9 from
the own h₁ on both kinds, on both walkers; otherwise the probes are reported and nothing is trained. **The secondary
read's condition:** the own h₁'s AUC ≥ 0.7, per walker.

**Commands** (the record job; no bench, the limit from step 5's pool job, 18 minutes per walker for 113 queries per tree;
the first walk is one):

```bash
PART=l40s
sbatch -p "${PART:-l40s}" -J extrap_blrOrec --time=01:00:00 slurm/extrap.sbatch hint_own --mode record --walker_seeds 0,1
# after the fetch (CPU): the reproduction counts, the pre-check's table and the gate
python -m looped_lm.extrap.hint_own --precheck checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
```

### The record job and the pre-check (the gate fails on both walkers: no training; recorded before any training)

One job on L40S (job 79079), 8 minutes; each walker's pool took 3.6 minutes. Output of `hint_own --precheck`, as
produced.

**Reproduction.** The own first walks equal step 5's on every tree of every set: no tree's X, validity or labels
differ. Reported beside it, on the trees valid in both, the choice at X and the leader's share against pair (empty,
empty) in step 5, the same query computed there among 64:

| walker | trees | n | valid | differ (X / valid / labels) | choice at X differs | share: max / mean difference |
|---|---|---|---|---|---|---|
| long s0 | pool | 262,144 | 261,490 | 0 (0 / 0 / 0) | 99 | 6.15e-02 / 3.61e-04 |
| long s0 | score | 2,000 | 1,997 | 0 (0 / 0 / 0) | 1 | 3.12e-02 / 3.41e-04 |
| long s0 | check | 1,000 | 996 | 0 (0 / 0 / 0) | 1 | 3.12e-02 / 3.82e-04 |
| long s1 | pool | 262,144 | 261,122 | 0 (0 / 0 / 0) | 44 | 6.22e-02 / 1.76e-04 |
| long s1 | score | 2,000 | 1,990 | 0 (0 / 0 / 0) | 0 | 3.12e-02 / 2.01e-04 |
| long s1 | check | 1,000 | 997 | 0 (0 / 0 / 0) | 0 | 2.78e-02 / 1.03e-04 |

**The pre-check** (the score trees' valid first walks; the staged probe per kind, matched / mismatched, the two kinds
on the same data; from h₁, the coin under (empty, A₁) at H by AUC, the first walk's leader share at X by R²):

| walker | record | A at h₁ | A₁ at h₂ | A₁ at h₃ | coin AUC | share R² |
|---|---|---|---|---|---|---|
| long s0 | stage A | 1.000 / 1.000 | 0.514 / 0.514 | 1.000 / 1.000 | 0.529 | −0.171 |
| long s0 | own | 0.685 / 0.685 | 0.830 / 0.830 | 1.000 / 1.000 | 0.525 | −0.174 |
| long s1 | stage A | 1.000 / 1.000 | 0.532 / 0.532 | 1.000 / 1.000 | 0.518 | −0.158 |
| long s1 | own | 0.655 / 0.655 | 0.699 / 0.699 | 1.000 / 1.000 | 0.507 | −0.165 |

- long s0: 1,997 valid score trees; the coin fires on 853 (0.427), not on 1,144. The leader share's quantiles (0, ¼,
  ½, ¾, 1): 0.5000, 0.9325, 0.9954, 0.9998, 1.0000.
- long s1: 1,990 valid score trees; the coin fires on 1,107 (0.556), not on 883. Quantiles: 0.5000, 0.8808, 0.9841,
  0.9988, 1.0000.

**The gate fails on both walkers:** A from the own h₁ reads 0.685 on long s0 and 0.655 on long s1, below 0.9 on both
kinds. As set, the probes are reported and nothing is trained.

**The secondary read's condition is not met on either walker:** the own h₁'s AUC is 0.525 and 0.507, below 0.7.

**Prediction 1 missed.** Its parts:
- A ≥ 0.9 from the own h₁: missed on both walkers (above);
- A₁ ≥ 0.9 from the own h₂ or h₃: met (h₃, 1.000 on both);
- the own h₁'s AUC ≥ 0.7: missed (0.525, 0.507);
- the stage A h₁'s AUC ≤ 0.6: met (0.529, 0.518).

### A revision of the gate and of the secondary read's condition (recorded before computing them)

The gate fired as set; its result and prediction 1's miss stand as recorded above. Both instruments were wrong for the
walker's own states:
- **The gate's probe.** The ridge probe onto A's embedding is pulled toward the runner-up on close calls, while the
  walker's own readout (bilinear, tied to the embeddings, the form the head's projections use) decodes A on every tree.
- **The condition's probe.** The coin depends on the gap between two tree-specific logits, which no fixed linear map
  from h₁ can express.

The thresholds stay: 0.9 for the gate, 0.7 for the secondary read's condition. One short job, no training, on the score
trees' valid first walks, per walker:
1. **The revised gate.** A probe in the head's form: each of the tree's seven names (X, A, B, A₁, A₂, B₁, B₂) scored
   as (P · RMSNorm(h₁)) · E(name). P is a learned W × W matrix, from zero. RMSNorm divides by the RMS, without a gain.
   E holds the stage A walker's name embeddings (the head's). h₁ is as the head sees it: A's type added, one row per
   condition, grouped by tree. P is fit by cross-entropy over the seven on even trees, with L2 1e-3 on the sum of
   squares, LBFGS with up to 100 iterations (`hint_pilot.logistic_probe`'s settings), and scored on odd trees: the
   argmax is A. Per kind, the two kinds on the same data. **Gate:** ≥ 0.9 from the own h₁ on both kinds, on both
   walkers. Reported beside it:
   - the walker's own readout: its tied head on its own h₁, the argmax among the seven (1.0 by construction);
   - the same probe on the stage A h₁.
2. **The revised condition for the secondary read.** The AUC of the first walk's own leader share at X (stored by the
   record job) used directly as the score, one row per tree, for whether the coin fires on the retry under (empty, A₁)
   at H. The score is oriented as 1 − share, since a lower share predicts a firing coin; the AUC of the share itself is
   1 minus this. **Condition:** ≥ 0.7 per walker. Reported beside it: the same AUC from the stage A walker's share at
   its h₁, read through its own head (the leader's share of its two most probable outputs, by the same formula).
3. **Reported, post hoc:** the staged ridge probe's error rate on the own h₁ (as recorded above), split by whether the
   coin fires, per kind.

If the revised gate passes, the criterion, the four predictions (prediction 1 missed, as recorded) and the decisions
are recorded before any training result. Training doesn't depend on either instrument. Prediction 4's secondary read is
read where the revised condition holds.

**Command** (one short job; any GPU, the device recorded; no bench, the score trees only):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrOrev --time=00:30:00 slurm/extrap.sbatch hint_own --mode revise --walker_seeds 0,1
# after the fetch (CPU)
python -m looped_lm.extrap.hint_own --revised checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
```

### Result of the revision (the revised gate fails on both walkers: no training; the revised condition met on both)

One job on L40S (job 79196), under a minute. Output of `hint_own --revised`, as produced.

**The revised gate** (the score trees' valid first walks; the bilinear probe in the head's form, fit on even trees and
scored on odd, per kind, matched / mismatched, the two kinds on the same data):

| walker | trees | own h₁ | stage A h₁ | the walker's own readout on its h₁ |
|---|---|---|---|---|
| long s0 | 1,997 | 0.683 / 0.683 | 1.000 / 1.000 | 0.9975 |
| long s1 | 1,990 | 0.661 / 0.661 | 1.000 / 1.000 | 0.9965 |

**The revised condition** (the AUC of 1 − the leader share at X, one row per tree, for whether the coin fires under
(empty, A₁) at H):

| walker | coin fires / not | own first walk's share | stage A walker's share at its h₁ |
|---|---|---|---|
| long s0 | 853 / 1,144 | 0.993 | 0.517 |
| long s1 | 1,107 / 883 | 0.985 | 0.511 |

**Post hoc: the staged ridge probe on the own h₁** (its accuracy as recorded above; the error rate on the odd trees'
rows where the coin fires, and where it doesn't):

| walker | accuracy | error where the coin fires (rows) | error where it doesn't (rows) |
|---|---|---|---|
| long s0 | 0.685 | 0.441 (868) | 0.218 (1,128) |
| long s1 | 0.655 | 0.425 (1,110) | 0.243 (880) |

The two kinds give the same values (the same data).

**The revised gate fails on both walkers:** the bilinear probe reads A from the own h₁ at 0.683 on long s0 and 0.661 on
long s1, below 0.9. Nothing is trained.

**The revised condition is met on both walkers:** 0.993 and 0.985, against 0.517 and 0.511 from the stage A walker's
share at its h₁.

**Reported, not read:**
- The walker's own readout is 0.9975 and 0.9965, not 1.0 as stated in the revision. It is computed in fp32 on the stored
  states; the walk computed it under bf16 autocast. That difference is the likely cause; it has not been checked.
- The probe and the readout differ in two ways: the probe reads h₁ with A's type added at h₁'s RMS, and scores against
  the stage A walker's name embeddings; the readout reads the raw h₁ against the walker's own embeddings. This job
  doesn't separate those from the fit itself.

### A diagnostic (post hoc) and a decision rule (recorded before computing)

**The rule.** Training proceeds only if the probe in the head's exact setting, fit on pool trees and scored on the
score trees, reads A ≥ 0.9 from the own h₁ on both walkers. The head's exact setting is h₁ with A's type added as the
head sees it, scored against the stage A name embeddings. Otherwise the draft is revised before any training.

**The reason.** The revised gate's probe was faithful to the head's inputs, but it was fit on about 1,000 trees for
about 65,000 parameters. So its failure doesn't separate a property of the states from too little data.

**The diagnostic** (one short job, no training, per walker, on the own and the stage A h₁):
1. **The walker's own readout:** each record's walker (the hintable walker for the own h₁, the stage A walker for its
   h₁), its tied head on its h₁, the argmax among the tree's seven names. On the raw h₁ and on the type-added h₁.
2. **The head-form probe,** (P · RMSNorm(h₁)) · E(name) over the tree's seven names, P a learned W × W matrix from zero.
   Four settings: {raw h₁, type-added h₁} × {the stage A walker's name embeddings, the hintable walker's own}.
   - **Rows.** The type is added as the head sees it: at h₁'s RMS, with the stage A walker's embedding of the type,
     in all four settings. A type-added h₁ gives two rows per tree, one per observed type. Each kind of failure holds
     exactly these two rows, so one value is reported per probe. A raw h₁ gives one row per tree.
   - **Each setting is fit two ways.**
     - On the score trees, as the revised gate: fit on even trees, scored on odd. The objective is the mean
       cross-entropy over the seven plus 1e-3 times the sum of P², with LBFGS up to 100 iterations.
     - On 100,000 pool trees, scored on all the score trees' valid first walks. These are pool indices 0–99,999 in
       step 5's pool, those with a valid first walk, their episodes regenerated as in training. The objective is the
       same. Adam (lr 1e-3, from zero) on minibatches of 1,024 trees, shuffled per epoch with seed 0. It runs up to 50
       epochs, stopping when an epoch's mean loss falls by less than 1e-4 from the previous epoch's. Reported: the
       epochs, whether the stop or the cap ended the fit, the loss on the fit trees in a full pass, and the loss on the
       score trees.
3. **Every probe's error rate** on its scored rows, split by whether the coin fires on the retry under (empty, A₁)
   at H.
4. **The rule's outcome.**

A check: the score-tree fit in the head's exact setting on the own h₁ is the revised gate's probe, so it should give
0.683 and 0.661 again.

**Command** (one short job; any GPU, the device recorded; no bench):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrOdiag --time=01:30:00 slurm/extrap.sbatch hint_own --mode diagnose --walker_seeds 0,1
# after the fetch (CPU)
python -m looped_lm.extrap.hint_own --diagnosed checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
```

### Result of the diagnostic (the rule fails on both walkers: the draft is revised before any training)

One job on an A100-PCIE-40GB (job 79200), 1.4 minutes per walker. Output of `hint_own --diagnosed`, as produced. The
pool fits used 99,767 (long s0) and 99,603 (long s1) of the first 100,000 pool trees, those with a valid first walk;
the score trees are 1,997 and 1,990.

**The walkers' own readouts** (the tied head on h₁, the argmax among the seven names), raw / type-added:

| walker | stage A walker on its h₁ | hintable walker on its own h₁ |
|---|---|---|
| long s0 | 1.0000 / 0.9997 | 0.9975 / 0.7977 |
| long s1 | 1.0000 / 1.0000 | 0.9965 / 0.7633 |

**The head-form probe** (A among the seven). The score-tree fit is scored on the odd trees, the pool fit on all the
score trees. The errors are where the coin fires / where it doesn't. Every pool fit ended by the stop rule:

| walker | h₁ | setting | score fit | its errors | pool fit | its errors | epochs | loss: fit / score |
|---|---|---|---|---|---|---|---|---|
| long s0 | stage A | type-added, stage A emb. | 1.0000 | 0.000 / 0.000 | 1.0000 | 0.000 / 0.000 | 16 | 0.0440 / 0.0448 |
| long s0 | stage A | type-added, own emb. | 0.9995 | 0.000 / 0.001 | 1.0000 | 0.000 / 0.000 | 16 | 0.0327 / 0.0335 |
| long s0 | stage A | raw, stage A emb. | 1.0000 | 0.000 / 0.000 | 1.0000 | 0.000 / 0.000 | 15 | 0.0234 / 0.0236 |
| long s0 | stage A | raw, own emb. | 1.0000 | 0.000 / 0.000 | 1.0000 | 0.000 / 0.000 | 13 | 0.0165 / 0.0166 |
| long s0 | own | type-added, stage A emb. | 0.6829 | 0.439 / 0.223 | 0.8297 | 0.317 / 0.061 | 14 | 0.4275 / 0.5108 |
| long s0 | own | type-added, own emb. | 0.7445 | 0.379 / 0.160 | 0.8635 | 0.271 / 0.036 | 13 | 0.3165 / 0.3943 |
| long s0 | own | raw, stage A emb. | 0.7234 | 0.417 / 0.168 | 0.9089 | 0.208 / 0.004 | 14 | 0.2646 / 0.3122 |
| long s0 | own | raw, own emb. | 0.7956 | 0.355 / 0.089 | 0.9464 | 0.125 / 0.000 | 15 | 0.1721 / 0.2008 |
| long s1 | stage A | type-added, stage A emb. | 1.0000 | 0.000 / 0.000 | 1.0000 | 0.000 / 0.000 | 16 | 0.0394 / 0.0397 |
| long s1 | stage A | type-added, own emb. | 1.0000 | 0.000 / 0.000 | 1.0000 | 0.000 / 0.000 | 15 | 0.0316 / 0.0324 |
| long s1 | stage A | raw, stage A emb. | 1.0000 | 0.000 / 0.000 | 1.0000 | 0.000 / 0.000 | 14 | 0.0212 / 0.0213 |
| long s1 | stage A | raw, own emb. | 1.0000 | 0.000 / 0.000 | 1.0000 | 0.000 / 0.000 | 13 | 0.0161 / 0.0163 |
| long s1 | own | type-added, stage A emb. | 0.6608 | 0.429 / 0.226 | 0.7882 | 0.326 / 0.069 | 12 | 0.4600 / 0.5683 |
| long s1 | own | type-added, own emb. | 0.7131 | 0.381 / 0.168 | 0.8249 | 0.286 / 0.036 | 9 | 0.3672 / 0.4669 |
| long s1 | own | raw, stage A emb. | 0.7095 | 0.387 / 0.168 | 0.8774 | 0.217 / 0.005 | 14 | 0.3019 / 0.3795 |
| long s1 | own | raw, own emb. | 0.7518 | 0.348 / 0.123 | 0.9161 | 0.151 / 0.000 | 15 | 0.2073 / 0.2690 |

The check holds: the score-tree fit in the head's exact setting on the own h₁ gives 0.6829 and 0.6608, the revised
gate's 0.683 and 0.661.

**The rule fails on both walkers.** The probe in the head's exact setting (type-added, stage A embeddings), fit on pool
trees, reads A from the own h₁ at 0.8297 on long s0 and 0.7882 on long s1, below 0.9. The draft is revised before any
training.

**The four settings on the own h₁, pool fit, ≥ 0.9:**
- type-added, stage A embeddings: neither walker;
- type-added, own embeddings: neither walker (0.8635, 0.8249);
- raw, stage A embeddings: long s0 only (0.9089; long s1 0.8774);
- raw, own embeddings: both walkers (0.9464, 0.9161).

### A at h₂, and the decision (recorded before computing)

**The reason.** Every gate so far asked whether A is readable from h₁. But the record also carries A at h₂, whose input
is E(A), and the type isn't added there. The question the gate was meant to answer is whether the record makes A
readable to the head.

**The decision, fixed now:**
- **(a)** If A reads ≥ 0.9 from the own h₂ on both walkers, train the draft as written, with the original head
  unchanged. The probe is the head's exact setting: h₂ as the head sees it (no type added), scored against the stage A
  name embeddings, the head-form probe fit on the pool and scored on the score trees.
- **(b)** Otherwise, revise the draft before training:
  - A's type goes into h₁'s attention key but not into its value.
  - Names are scored against the embeddings of the walker that produced the record: the hintable walker's own for the
    own record, stage A's for the stage A record.
  - Both record sources use the revised head, so the stage A cells no longer replicate step 5.
  - The revised head's content path is the raw h₁, which the diagnostic already reads at 0.9464 / 0.9161 against the
    own embeddings. Its gate is met by that measurement, and is recorded as such.

**The job** (one short job, no training): the head-form probe for A at the own h₂ and at the stage A h₂, pool fit as in
the diagnostic, scored on the score trees, against the stage A embeddings (the decision) and, reported only, against
the own embeddings. Each probe's error is split by whether the coin fires.

**Command** (one short job; any GPU, the device recorded; no bench):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrOh2 --time=01:00:00 slurm/extrap.sbatch hint_own --mode diagnose_h2 --walker_seeds 0,1
# after the fetch (CPU)
python -m looped_lm.extrap.hint_own --diagnosed_h2 checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
```

### Result: A at h₂ (A reads ≥ 0.9 from the own h₂ on both walkers: branch (a), the draft trained as written)

One job on L40S (job 79223), 1.3 and 1.0 minutes. Output of `hint_own --diagnosed_h2`, as produced. The pool fits are
as in the diagnostic, on 99,767 and 99,603 pool trees, scored on 1,997 and 1,990 score trees. The errors are where the
coin fires / where it doesn't. Every fit ended by the stop rule:

| walker | h₂ | embeddings | pool fit | its errors | epochs | loss: fit / score |
|---|---|---|---|---|---|---|
| long s0 | stage A | stage A (the decision) | 0.9995 | 0.001 / 0.000 | 10 | 0.1307 / 0.1367 |
| long s0 | stage A | own (reported) | 0.9960 | 0.005 / 0.003 | 11 | 0.1876 / 0.1935 |
| long s0 | own | stage A (the decision) | 1.0000 | 0.000 / 0.000 | 10 | 0.1746 / 0.1810 |
| long s0 | own | own (reported) | 1.0000 | 0.000 / 0.000 | 9 | 0.0837 / 0.0867 |
| long s1 | stage A | stage A (the decision) | 0.9995 | 0.001 / 0.000 | 9 | 0.1192 / 0.1240 |
| long s1 | stage A | own (reported) | 0.9975 | 0.002 / 0.003 | 11 | 0.1595 / 0.1659 |
| long s1 | own | stage A (the decision) | 0.9995 | 0.000 / 0.001 | 10 | 0.1416 / 0.1453 |
| long s1 | own | own (reported) | 1.0000 | 0.000 / 0.000 | 9 | 0.0758 / 0.0769 |

**Branch (a).** A reads from the own h₂ in the head's exact setting at 1.0000 on long s0 and 0.9995 on long s1, ≥ 0.9
on both walkers. The draft is trained as written, with the original head unchanged.

### The training jobs, the criterion, the predictions and the decisions (recorded before any training result)

**The jobs.** One job per walker and replicate, six in all. The head seed is s + 100 r, as in step 5. Any GPU; each job
records its device.
- **14 head sets per job,** all under J_new at H (0.99):
  - 8 main cells: {stage A record, own record} × {shared, independent} × {oracle, C1};
  - 6 controls: the own record with independent merges, withholding the requirement, the observation, or both, for
    oracle and C1.
- **The head is the original one.** A's type is added to h₁ by `key_entry1` with the stage A walker's name embeddings,
  for both records, and names are scored against the stage A embeddings.
- **The own record** comes from `own.pt`, indexed by each batch's pool index. o′, the outcome entry, the visited mask
  and the tables are step 5's.
- **The same batches and initialization as step 5:**
  - the same pool permutation for the head seed;
  - `torch.manual_seed(head seed)`, one HintHeads per record and arm, its twin for the independent cells;
  - W_f scaled on the step-0 batch with each head set's own input (the pilot's rule). So an own cell starts from its
    stage A pair's weights except for W_f's scale.
- **Step 5's schedule:**
  - 10,000 steps of 128, AdamW at lr 1e-3 with warmup 200, weight decay 0.1, betas (0.9, 0.95), the clip at 1.0;
  - a failure where either tie table has no successful pair is out of the loss and counted;
  - checks on the check trees at step 100 and every 500 steps, probes every 2,000;
  - resumes from its checkpoint.

**Scoring,** on the 2,000 score trees' valid first walks, under H execution (step 5's scores):
- expected two-attempt success and the retries per kind;
- the favorite-off drop on matched retries;
- each slot's class probabilities per condition;
- both argmax decodes;
- whether each head set learned the match;
- the swap test with its references;
- for the main cells, the staged probes per merge copy and the attention split;
- the clip fraction.

**New:** on matched failures, the favorite's mean mass on A where the coin fires under (empty, A₁) at H and where it
doesn't, the difference, and the visited trees in each group. **Reported, not read:** every head set under greedy
execution from the existing tables:
- expected overall, the matched retries and the favorite-off drop;
- the favorite's mass on A on matched failures against the first walk's leader share at X: the trees and the mean mass
  per quartile bin of the share, and Pearson's r.

**The criterion** is step 5's, at H: expected overall ≥ 0.70 and the favorite-off drop on matched retries ≥ G / 2 in the
same seed, in at least 2 of 3 seeds per walker. G is taken from each job's own score trees at H.

**The predictions** (from the draft, with the decisions settled in the plan):
1. **The pre-check: missed,** as recorded above (A from the own h₁ by the staged probe, and the own h₁'s AUC).
2. **Parity, the primary read.** Each own cell's verdict equals its stage A pair's in the same jobs, on both walkers.
   Step 5's verdicts are the expectation: learned for the independent oracle, the shared oracle and the independent
   C1; not learned for the shared C1. Moderate confidence. Where either cell's per-seed condition lies within 0.004 of
   a line (expected overall against 0.70, or the drop against G / 2), parity is reported as hinging on that margin.
3. **A check.** The stage A cells reproduce step 5's same head sets (J_new at H, the same walker and replicate):
   - bit for bit where the device names match exactly;
   - within 0.005 expected overall at H otherwise.

   Step 5's devices: L40S for r0 and r2 on both walkers, an A100-PCIE-40GB for long s0 r1, an A100 80GB PCIe for long
   s1 r1.
4. **The secondary read.** In each own cell that is learned, the favorite's mass on A on matched failures is higher
   where the coin fires than where it doesn't, by ≥ 0.1, in at least 2 of 3 seeds. In those cells' stage A pairs, the
   difference is below 0.05 in absolute value in at least 2 of 3 seeds. It is read where the revised condition holds,
   which is on both walkers (0.993, 0.985).

**Readings,** per walker and cell (the draft's):
- **Parity holds:** the head learns from the walker's own states as well as from the reconstruction, and the recorder
  scaffold can go.
- **Own cells fail where stage A cells pass:** the reconstruction carried something the own states don't make readable
  to the merge; the probes say what.
- **Own cells pass where stage A cells fail** (shared C1 is the candidate): the walker's own states carry more than the
  reconstruction.
- **The secondary read met:** the head uses the walker's confidence, which the reconstruction could not give it.

Any other pattern is recorded and examined before it is read. The controls are reported.

**Commands** (any GPU; no bench, the limit from step 5's jobs, 58–86 minutes with 32 head sets):

```bash
for s in 0 1; do
    for r in 0 1 2; do
        sbatch -p "${PART:-l40s}" -J extrap_blrO_s${s}_r${r} --time=03:00:00 slurm/extrap.sbatch hint_own \
            --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
            --pool checkpoints/extrap/blrSpool_s$s --seed $s --replicate $r --run_name blrO_s${s}_r${r}
    done
done
# after the fetch (CPU)
python -m looped_lm.extrap.hint_own --report checkpoints/extrap/blrO_s?_r?
```

### Result (the own cells learned in no cell on either walker, the stage A cells reproduce step 5; predictions 1 and 2 missed, 3 met, 4 not read)

Six jobs (79228–79233): blrO_s0_r0 and blrO_s1_r1 on an A100 80GB PCIe, the other four on an A100-PCIE-40GB (the device
recorded in each run; the pool and the own record on L40S). About 51–53 minutes each, from the files' times; the median
step 291–318 ms. Output of `hint_own --report`, as produced; the tables below are from the six result.json files.

**The score trees** (identical in the three replicates of each walker): long s0 1,990 visited trees (3 invalid), the
coin fires on 848 and not on 1,142; long s1 1,988 (10 invalid), 1,107 and 881. At H: G +0.2128 and +0.2764 (G / 2
0.106 and 0.138); greedy: G +0.0236 and +0.0423.

**The main cells at H:**

| walker | head set | expected overall r0 / r1 / r2 | retries match / mismatch (range) | drop on matched r0 / r1 / r2 | learned the match | mass on A, matched: coin fires − not (r0 / r1 / r2) | clipped |
|---|---|---|---|---|---|---|---|
| long s0 | stageA_oracle_main_shared | 0.710 / 0.709 / 0.711 | 0.862–0.867 / 0.489–0.490 | +0.121 / +0.117 / +0.118 | 3 of 3 | +0.003 / +0.012 / −0.001 | 0.75–0.76 |
| long s0 | stageA_oracle_main_indep | 0.726 / 0.727 / 0.727 | 0.938–0.946 / 0.484–0.487 | +0.182 / +0.185 / +0.181 | 3 of 3 | +0.008 / +0.003 / +0.001 | 0.69–0.70 |
| long s0 | stageA_c1_main_shared | 0.683 / 0.685 / 0.682 | 0.784–0.800 / 0.473–0.475 | +0.095 / +0.096 / +0.101 | 3 of 3 | −0.013 / +0.001 / +0.005 | 0.96 |
| long s0 | stageA_c1_main_indep | 0.697 / 0.701 / 0.698 | 0.852–0.882 / 0.464–0.471 | +0.139 / +0.155 / +0.141 | 3 of 3 | +0.003 / −0.001 / +0.008 | 0.94 |
| long s0 | own_oracle_main_shared | 0.590 / 0.589 / 0.592 | 0.732–0.742 / 0.310–0.319 | −0.004 / −0.000 / −0.004 | 0 of 3 | −0.058 / −0.059 / −0.068 | 0.98 |
| long s0 | own_oracle_main_indep | 0.649 / 0.646 / 0.642 | 0.708–0.722 / 0.432–0.440 | −0.033 / −0.032 / −0.034 | 3 of 3 | −0.075 / −0.065 / −0.067 | 0.94–0.95 |
| long s0 | own_c1_main_shared | 0.557 / 0.557 / 0.556 | 0.646–0.663 / 0.284–0.293 | −0.043 / −0.041 / −0.042 | 0 of 3 | −0.045 / −0.040 / −0.049 | 0.98 |
| long s0 | own_c1_main_indep | 0.597 / 0.552 / 0.581 | 0.631–0.643 / 0.284–0.378 | −0.056 / −0.077 / −0.060 | 0 of 3 | −0.037 / −0.030 / −0.041 | 0.97 |
| long s1 | stageA_oracle_main_shared | 0.702 / 0.707 / 0.702 | 0.845–0.869 / 0.487–0.488 | +0.165 / +0.199 / +0.170 | 3 of 3 | +0.013 / +0.001 / +0.001 | 0.86–0.88 |
| long s1 | stageA_oracle_main_indep | 0.722 / 0.721 / 0.724 | 0.929–0.942 / 0.481–0.485 | +0.245 / +0.239 / +0.240 | 3 of 3 | −0.004 / +0.007 / +0.010 | 0.67–0.69 |
| long s1 | stageA_c1_main_shared | 0.677 / 0.678 / 0.678 | 0.767–0.776 / 0.475–0.477 | +0.123 / +0.123 / +0.128 | 3 of 3 | +0.001 / +0.001 / +0.011 | 0.96–0.97 |
| long s1 | stageA_c1_main_indep | 0.702 / 0.703 / 0.703 | 0.884–0.899 / 0.464–0.470 | +0.223 / +0.219 / +0.211 | 3 of 3 | +0.018 / +0.001 / +0.011 | 0.92 |
| long s1 | own_oracle_main_shared | 0.590 / 0.591 / 0.590 | 0.756–0.760 / 0.306–0.308 | +0.076 / +0.079 / +0.073 | 0 of 3 | −0.072 / −0.083 / −0.091 | 0.97 |
| long s1 | own_oracle_main_indep | 0.576 / 0.572 / 0.620 | 0.673–0.684 / 0.308–0.409 | −0.013 / −0.017 / −0.011 | 1 of 3 | −0.062 / −0.054 / −0.061 | 0.89–0.90 |
| long s1 | own_c1_main_shared | 0.551 / 0.552 / 0.552 | 0.647–0.658 / 0.281–0.285 | +0.011 / +0.015 / +0.013 | 0 of 3 | −0.058 / −0.044 / −0.063 | 0.98 |
| long s1 | own_c1_main_indep | 0.583 / 0.586 / 0.578 | 0.621–0.631 / 0.351–0.366 | −0.016 / −0.016 / −0.017 | 0 of 3 | −0.045 / −0.039 / −0.049 | 0.97 |

**The criterion** (per seed, r0 / r1 / r2; * within 0.004 of a line):
- **Stage A cells:**
  - oracle shared: s0 yes / yes / yes, learned; s1 yes* / yes / yes*, learned;
  - oracle independent: learned on both walkers, 3 of 3;
  - C1 shared: not learned on either walker, 0 of 3 (expected overall 0.677–0.685);
  - C1 independent: s0 no* / yes* / no*, not learned (1 of 3); s1 yes* / yes* / yes*, learned.
- **Own cells:** not learned in any cell on either walker, 0 of 3 everywhere. Expected overall 0.551–0.649, every seed
  below the line by 0.05 or more; the drop on matched retries −0.077 to +0.079, every seed below G / 2.
- **The controls** (own record, independent merges): 0 of 3 everywhere; expected overall 0.485–0.497 on long s0 and
  0.472–0.494 on long s1.

**The predictions:**
1. **The pre-check: missed,** as recorded above.
2. **Parity: missed.** The own cell fails where its stage A pair passes in five of eight cell-walker pairs: oracle shared
   and oracle independent on both walkers, C1 independent on long s1. Parity holds only where neither learned: C1
   shared on both walkers and C1 independent on long s0. Against step 5's verdicts (the expectation): long s0 C1
   independent's stage A cell is not learned (step 5: learned), on margins within 0.004 in all three seeds; long s1
   oracle shared and C1 independent are learned on margins within 0.004 (r0 and r2; all three).
3. **The check: met.** Where the device matched step 5's (s0 r1 on the A100-PCIE-40GB, s1 r1 on the A100 80GB PCIe),
   the four stage A cells equal step 5's bit for bit. The other four jobs ran on A100s where step 5's ran on L40S;
   their stage A cells differ from step 5's in expected overall at H by −0.0043 to +0.0035, within ±0.0043.
4. **The secondary read: not read** (no learned own cell).

**Reported, not read:**
- **Learned the match** (as in step 5's tables): own oracle independent on long s0 in 3 of 3, on long s1 in 1 of 3;
  no other own cell. Every stage A cell in 3 of 3.
- **The swap loss on matched failures** (fraction of the reference): stage A cells 0.079–0.218 (0.37–0.79); own shared
  cells 0.026–0.095 (0.11–0.34); own independent cells −0.0014 to +0.0018 (−0.01 to 0.01).
- **The favorite's mass on A on matched failures, coin fires / not:** stage A cells 0.50–0.92 with the difference
  −0.013 to +0.018; own cells 0.21–0.49 where the coin fires and 0.25–0.57 where it doesn't, the difference −0.091
  to −0.030 in every seed of every own cell: less mass on A where the coin fires.
- **Greedy execution:** stage A cells 0.700–0.734 expected overall, the drop on matched retries +0.010 to +0.038; own
  cells 0.559–0.673, the drop −0.162 to −0.058. Pearson's r between the favorite's mass on A on matched failures and the
  first walk's leader share at X: stage A cells −0.046 to +0.039, own cells +0.050 to +0.139 (main cells); the
  controls −0.047 to +0.042.
- **The clip fraction:** own main cells 0.89–0.98; stage A cells 0.67–0.97; the controls 0.04–0.43.

**The readings** (the report's, per walker and cell): where the stage A cell passes and the own fails, "the
reconstruction carried something the own states don't make readable to the merge (the probes say what)"; elsewhere
"parity holds (neither learned)"; the secondary read: no learned own cell.

### A diagnostic on the saved weights, and a candidate revision with its gate (recorded before computing)

**The diagnostic** (reported, not read). One job, no training, on each run's final weights (`ckpt_latest.pt`, step
10,000). It covers the four own main cells, with their stage A pairs beside them. Everything is on the 2,000 score
trees' valid first walks, with the features rebuilt as in training's scoring (the four conditions, c = 2 r + a: (0, 0)
and (1, 1) matched, (0, 1) and (1, 0) mismatched). Items 1–3 are on the visited trees; the probes (item 4) on all the
valid score trees, as in step 5's scoring.
1. **The match and the retries:** whether each head set learned the match, and the expected retries per kind at H,
   recomputed from the weights. Each is reported beside result.json's value and the difference; the job may run on
   another device.
2. **The class masses:** each slot's (favorite, disfavorite) mean mass per condition on empty, A, B, A₁, A₂ and the
   rest (B₁ + B₂). Split by whether the coin fires under (empty, A₁) at H, with the trees in each group.
3. **The attention:** each feedback head's mean attention per entry (null, h₁, h₂, h₃, outcome), on the matched and
   the mismatched conditions, per merge copy (`attention_split`).
4. **The staged probes:** A, A₁ and B per kind, per merge copy (the shared merge; the independent favorite's and
   disfavorite's). The ridge probe to the stage A name embedding, the nearest of the tree's seven names, fit on even
   trees and scored on odd (`probe_kinds`). Taken at S1 (each head's output, f₁ and f₂, and both together) and at S4
   (o″ raw).

**The candidate revision, decided now.** It applies if the diagnostic shows A routed from h₁ with the errors
concentrated on close calls. "Routed from h₁" is read from the attention per entry and from A at S1 in the output of
the head on h₁. The close calls are the trees where the coin fires under (empty, A₁) at H; the errors are read from the
class masses on matched failures split by the coin. If it applies, the next draft attaches A's type to h₂ (the step
whose input is A) instead of h₁, and keeps h₁ untyped in the record.

**Its gate:** the head-form probe for A at the own h₂ with the type added as the head would see it. That means
`key_entry1` at h₂'s RMS with the stage A name embeddings, a row per observed type. The probe is scored against the
stage A name embeddings, fit on the pool as in the diagnostic (100,000 pool trees, the same fit and stop rule) and
scored on the score trees. It must reach ≥ 0.9 on both walkers. It is computed in the same job and reported, with its
errors split by the coin; the stage A h₂ with the type added is reported beside it. No training happens until the draft
is approved.

**Command** (one job; any GPU, the device recorded; no bench, the limit from the diagnostic's 1.4 minutes per walker
and step 6's scoring):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrOinsp --time=01:30:00 slurm/extrap.sbatch hint_own --mode inspect --walker_seeds 0,1
# after the fetch (CPU)
python -m looped_lm.extrap.hint_own --inspected checkpoints/extrap/blrO_s?_r?
```

### An amendment: the candidate revision withdrawn, the reading to test and its rule (recorded before any diagnostic result)

The text above stays as recorded. When this amendment was fixed, the diagnostic job had not run: it had been neither
pushed nor submitted. The rule below was therefore fixed before the job ran, and the job runs with this amendment.

**Withdrawn: the candidate revision** (A's type on h₂, h₁ kept untyped).
- **The reason.** It was built on the reading that A is blurred in the own h₁. But A reads ≥ 0.9 from the own h₂, so
  the record did contain a clean A.
- **What the own record adds** is the walker's runner-up at each choice: B in h₁, which the stage A record never
  carried, and A₂ in h₂ on close calls at A. Moving the type leaves B in h₁ and puts the type on the entry that
  carries A₂.
- **Its gate probe is no longer a gate.** It had not been computed, and it is dropped from the job.

**The reading to test instead:** B, readable in the own h₁, leaks into the name projections. Mass on B changes the
retry:
- avoiding B sends a mismatched retry back into A;
- favoring B sends a matched retry away from A.

**The decision rule, fixed now:**
- **Where it is measured:** the own oracle cells (shared and independent), where the coin fires, averaged over the
  three replicates.
- **What is compared:** each cell against its stage A pair, in the slot where B hurts, pooled over the two kinds. That
  slot is the disfavorite on mismatched failures (conditions (0, 1) and (1, 0)) and the favorite on matched failures
  ((0, 0) and (1, 1)); the four condition-slot entries have the same trees, so pooling is their mean.
- **The two quantities:** the mass B gains (own − stage A) and the mass A loses (stage A − own).
- **The rule:** if B gains at least half of what A loses, on both walkers and both merges, the reading holds and the
  next step is a draft. Otherwise the reading fails, and it is revised before anything else.

The rule reads item 2's class masses (above).

**Two added measurements** (no training; in the diagnostic job, in place of the withdrawn gate probe):
- **The head-form probe for B** at the own h₁ and at the stage A h₁, each as the head sees it: A's type added by
  `key_entry1` with the stage A name embeddings, a row per observed type. It is scored against the stage A name
  embeddings, B the true one among the tree's seven names. It is fit on the pool as in the diagnostic (100,000 pool
  trees, the same fit and stop rule) and scored on the score trees, with the errors split by whether the coin fires.
- **The mass on A₂ in both slots,** per condition, split by the coin as in item 2 and also by the own walker's
  first-walk margin at A. The margin is the leader's share of the two most probable outputs at the iteration that
  decodes A (iteration 2), below 0.90 or at least 0.90. It isn't stored in `own.pt`, so the job recomputes the first
  walk on the score trees, as the record job computed it. The trees whose decodes differ from the record's are
  counted and reported.

**Command** (it replaces the one above; one job, any GPU, the device recorded; no bench):

```bash
sbatch -p "${PART:-l40s}" -J extrap_blrOinsp --time=02:00:00 slurm/extrap.sbatch hint_own --mode inspect --walker_seeds 0,1
# after the fetch (CPU)
python -m looped_lm.extrap.hint_own --inspected checkpoints/extrap/blrO_s?_r?
```

### Result of the diagnostic (the amendment's rule fails on both walkers and both merges: the reading is revised before anything else)

One job on an A100-PCIE-40GB (job 79253), about 4 minutes. The probe for B took 1.1 minutes per walker, and each run's
diagnostic 0.2–0.3 minutes. The amendment was committed before the job ran (above).
- **Recomputed scores:** the retries recomputed from the weights equal result.json's exactly in every cell. That
  includes the two runs trained on an A100 80GB PCIe.
- **The first walk:** recomputed on the score trees, it decodes exactly as the record does in every run, 0 trees
  differing.

Output of `hint_own --inspected`, as produced. The class masses and the A₂ masses are in collapsed blocks, 64 rows per
walker each.

**1. The match and the retries per kind at H** (per replicate r0 / r1 / r2; the largest difference from result.json beside):
| walker | head set | learned the match | retries matched | retries mismatched | max abs difference from result.json |
|---|---|---|---|---|---|
| long s0 | own_oracle_main_shared | no / no / no | 0.742 / 0.732 / 0.735 | 0.310 / 0.313 / 0.319 | 0.00e+00 |
| long s0 | stageA_oracle_main_shared | yes / yes / yes | 0.862 / 0.862 / 0.867 | 0.490 / 0.489 / 0.490 | 0.00e+00 |
| long s0 | own_oracle_main_indep | yes / yes / yes | 0.722 / 0.708 / 0.708 | 0.439 / 0.440 / 0.432 | 0.00e+00 |
| long s0 | stageA_oracle_main_indep | yes / yes / yes | 0.938 / 0.946 / 0.939 | 0.484 / 0.484 / 0.487 | 0.00e+00 |
| long s0 | own_c1_main_shared | no / no / no | 0.646 / 0.663 / 0.647 | 0.293 / 0.284 / 0.289 | 0.00e+00 |
| long s0 | stageA_c1_main_shared | yes / yes / yes | 0.785 / 0.800 / 0.784 | 0.475 / 0.473 / 0.475 | 0.00e+00 |
| long s0 | own_c1_main_indep | no / no / no | 0.634 / 0.643 / 0.631 | 0.378 / 0.284 / 0.349 | 0.00e+00 |
| long s0 | stageA_c1_main_indep | yes / yes / yes | 0.857 / 0.882 / 0.852 | 0.468 / 0.464 / 0.471 | 0.00e+00 |
| long s1 | own_oracle_main_shared | no / no / no | 0.760 / 0.759 / 0.756 | 0.306 / 0.308 / 0.307 | 0.00e+00 |
| long s1 | stageA_oracle_main_shared | yes / yes / yes | 0.845 / 0.869 / 0.848 | 0.488 / 0.487 / 0.488 | 0.00e+00 |
| long s1 | own_oracle_main_indep | no / no / yes | 0.681 / 0.684 / 0.673 | 0.316 / 0.308 / 0.409 | 0.00e+00 |
| long s1 | stageA_oracle_main_indep | yes / yes / yes | 0.942 / 0.929 / 0.940 | 0.481 / 0.485 / 0.485 | 0.00e+00 |
| long s1 | own_c1_main_shared | no / no / no | 0.647 / 0.658 / 0.653 | 0.285 / 0.281 / 0.282 | 0.00e+00 |
| long s1 | stageA_c1_main_shared | yes / yes / yes | 0.767 / 0.776 / 0.774 | 0.477 / 0.475 / 0.476 | 0.00e+00 |
| long s1 | own_c1_main_indep | no / no / no | 0.631 / 0.621 / 0.621 | 0.357 / 0.366 / 0.351 | 0.00e+00 |
| long s1 | stageA_c1_main_indep | yes / yes / yes | 0.884 / 0.899 / 0.888 | 0.469 / 0.464 / 0.470 | 0.00e+00 |

**2. The class masses** (each slot's mean mass per condition (r, a): empty / A / B / A1 / A2 / rest; where the coin fires under (empty, A1) at H, and where it doesn't; the mean of the three replicates):

<details><summary>The class masses, all main cells (128 rows)</summary>

long s0 (visited trees: coin fires 848, not 1142):
| head set | slot | condition | coin fires: empty / A / B / A1 / A2 / rest | coin doesn't fire: empty / A / B / A1 / A2 / rest |
|---|---|---|---|---|---|
| own_oracle_main_shared | favorite | (0, 0) matched | 0.536 / 0.317 / 0.136 / 0.010 / 0.001 / 0.001 | 0.531 / 0.376 / 0.083 / 0.008 / 0.001 / 0.001 |
| own_oracle_main_shared | favorite | (0, 1) mismatched | 0.480 / 0.286 / 0.228 / 0.004 / 0.001 / 0.000 | 0.486 / 0.357 / 0.148 / 0.008 / 0.001 / 0.001 |
| own_oracle_main_shared | favorite | (1, 0) mismatched | 0.468 / 0.294 / 0.229 / 0.007 / 0.001 / 0.000 | 0.491 / 0.357 / 0.147 / 0.004 / 0.001 / 0.001 |
| own_oracle_main_shared | favorite | (1, 1) matched | 0.537 / 0.319 / 0.134 / 0.009 / 0.001 / 0.001 | 0.525 / 0.383 / 0.079 / 0.010 / 0.001 / 0.001 |
| own_oracle_main_shared | disfavorite | (0, 0) matched | 0.049 / 0.004 / 0.001 / 0.939 / 0.008 / 0.000 | 0.040 / 0.007 / 0.000 / 0.945 / 0.008 / 0.000 |
| own_oracle_main_shared | disfavorite | (0, 1) mismatched | 0.365 / 0.403 / 0.194 / 0.038 / 0.000 / 0.000 | 0.268 / 0.629 / 0.055 / 0.048 / 0.001 / 0.000 |
| own_oracle_main_shared | disfavorite | (1, 0) mismatched | 0.373 / 0.392 / 0.195 / 0.039 / 0.001 / 0.000 | 0.280 / 0.620 / 0.054 / 0.044 / 0.001 / 0.001 |
| own_oracle_main_shared | disfavorite | (1, 1) matched | 0.048 / 0.003 / 0.001 / 0.939 / 0.009 / 0.000 | 0.044 / 0.007 / 0.000 / 0.940 / 0.009 / 0.000 |
| stageA_oracle_main_shared | favorite | (0, 0) matched | 0.374 / 0.593 / 0.000 / 0.032 / 0.000 / 0.000 | 0.368 / 0.592 / 0.000 / 0.039 / 0.000 / 0.000 |
| stageA_oracle_main_shared | favorite | (0, 1) mismatched | 0.955 / 0.040 / 0.000 / 0.003 / 0.000 / 0.001 | 0.958 / 0.036 / 0.001 / 0.003 / 0.001 / 0.001 |
| stageA_oracle_main_shared | favorite | (1, 0) mismatched | 0.957 / 0.038 / 0.000 / 0.003 / 0.001 / 0.001 | 0.956 / 0.039 / 0.001 / 0.003 / 0.000 / 0.001 |
| stageA_oracle_main_shared | favorite | (1, 1) matched | 0.369 / 0.599 / 0.000 / 0.031 / 0.000 / 0.000 | 0.366 / 0.591 / 0.000 / 0.042 / 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (0, 0) matched | 0.040 / 0.009 / 0.000 / 0.936 / 0.015 / 0.000 | 0.030 / 0.008 / 0.000 / 0.953 / 0.009 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (0, 1) mismatched | 0.009 / 0.987 / 0.000 / 0.004 / 0.000 / 0.000 | 0.009 / 0.985 / 0.000 / 0.006 / 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (1, 0) mismatched | 0.012 / 0.984 / 0.000 / 0.004 / 0.000 / 0.000 | 0.009 / 0.988 / 0.000 / 0.003 / 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (1, 1) matched | 0.035 / 0.009 / 0.000 / 0.943 / 0.013 / 0.000 | 0.029 / 0.008 / 0.000 / 0.955 / 0.008 / 0.000 |
| own_oracle_main_indep | favorite | (0, 0) matched | 0.623 / 0.213 / 0.158 / 0.005 / 0.001 / 0.001 | 0.618 / 0.281 / 0.094 / 0.005 / 0.001 / 0.001 |
| own_oracle_main_indep | favorite | (0, 1) mismatched | 0.634 / 0.205 / 0.152 / 0.007 / 0.001 / 0.001 | 0.626 / 0.271 / 0.089 / 0.011 / 0.002 / 0.001 |
| own_oracle_main_indep | favorite | (1, 0) mismatched | 0.630 / 0.206 / 0.153 / 0.009 / 0.001 / 0.001 | 0.627 / 0.267 / 0.090 / 0.013 / 0.001 / 0.001 |
| own_oracle_main_indep | favorite | (1, 1) matched | 0.626 / 0.212 / 0.157 / 0.003 / 0.000 / 0.001 | 0.620 / 0.283 / 0.092 / 0.004 / 0.001 / 0.001 |
| own_oracle_main_indep | disfavorite | (0, 0) matched | 0.026 / 0.013 / 0.000 / 0.955 / 0.006 / 0.000 | 0.022 / 0.021 / 0.000 / 0.950 / 0.007 / 0.000 |
| own_oracle_main_indep | disfavorite | (0, 1) mismatched | 0.107 / 0.818 / 0.027 / 0.047 / 0.000 / 0.000 | 0.061 / 0.880 / 0.004 / 0.054 / 0.001 / 0.000 |
| own_oracle_main_indep | disfavorite | (1, 0) mismatched | 0.118 / 0.794 / 0.029 / 0.058 / 0.001 / 0.000 | 0.069 / 0.868 / 0.007 / 0.056 / 0.000 / 0.000 |
| own_oracle_main_indep | disfavorite | (1, 1) matched | 0.026 / 0.013 / 0.000 / 0.955 / 0.005 / 0.000 | 0.024 / 0.021 / 0.000 / 0.948 / 0.007 / 0.000 |
| stageA_oracle_main_indep | favorite | (0, 0) matched | 0.110 / 0.890 / 0.000 / 0.000 / 0.000 / 0.000 | 0.114 / 0.886 / 0.000 / 0.000 / 0.000 / 0.000 |
| stageA_oracle_main_indep | favorite | (0, 1) mismatched | 0.720 / 0.278 / 0.000 / 0.000 / 0.001 / 0.001 | 0.730 / 0.268 / 0.000 / 0.000 / 0.000 / 0.001 |
| stageA_oracle_main_indep | favorite | (1, 0) mismatched | 0.722 / 0.276 / 0.000 / 0.000 / 0.001 / 0.001 | 0.745 / 0.254 / 0.000 / 0.000 / 0.000 / 0.001 |
| stageA_oracle_main_indep | favorite | (1, 1) matched | 0.108 / 0.892 / 0.000 / 0.000 / 0.000 / 0.000 | 0.111 / 0.889 / 0.000 / 0.000 / 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (0, 0) matched | 0.019 / 0.003 / 0.000 / 0.962 / 0.016 / 0.000 | 0.019 / 0.002 / 0.000 / 0.969 / 0.011 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (0, 1) mismatched | 0.013 / 0.981 / 0.000 / 0.006 / 0.000 / 0.000 | 0.012 / 0.983 / 0.000 / 0.005 / 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (1, 0) mismatched | 0.018 / 0.977 / 0.000 / 0.005 / 0.000 / 0.000 | 0.014 / 0.979 / 0.000 / 0.007 / 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (1, 1) matched | 0.019 / 0.003 / 0.000 / 0.961 / 0.017 / 0.000 | 0.018 / 0.003 / 0.000 / 0.968 / 0.011 / 0.000 |
| own_c1_main_shared | favorite | (0, 0) matched | 0.567 / 0.248 / 0.177 / 0.006 / 0.001 / 0.001 | 0.583 / 0.289 / 0.121 / 0.005 / 0.001 / 0.001 |
| own_c1_main_shared | favorite | (0, 1) mismatched | 0.510 / 0.249 / 0.232 / 0.007 / 0.002 / 0.000 | 0.531 / 0.305 / 0.154 / 0.008 / 0.002 / 0.001 |
| own_c1_main_shared | favorite | (1, 0) mismatched | 0.499 / 0.261 / 0.232 / 0.006 / 0.001 / 0.000 | 0.528 / 0.306 / 0.159 / 0.005 / 0.001 / 0.001 |
| own_c1_main_shared | favorite | (1, 1) matched | 0.573 / 0.241 / 0.177 / 0.008 / 0.001 / 0.001 | 0.588 / 0.289 / 0.114 / 0.007 / 0.001 / 0.001 |
| own_c1_main_shared | disfavorite | (0, 0) matched | 0.087 / 0.013 / 0.005 / 0.881 / 0.014 / 0.000 | 0.077 / 0.019 / 0.002 / 0.888 / 0.013 / 0.000 |
| own_c1_main_shared | disfavorite | (0, 1) mismatched | 0.370 / 0.341 / 0.178 / 0.109 / 0.002 / 0.000 | 0.283 / 0.533 / 0.052 / 0.129 / 0.003 / 0.000 |
| own_c1_main_shared | disfavorite | (1, 0) mismatched | 0.366 / 0.332 / 0.173 / 0.125 / 0.003 / 0.000 | 0.282 / 0.532 / 0.051 / 0.132 / 0.003 / 0.001 |
| own_c1_main_shared | disfavorite | (1, 1) matched | 0.091 / 0.013 / 0.005 / 0.877 / 0.014 / 0.000 | 0.076 / 0.021 / 0.001 / 0.885 / 0.017 / 0.000 |
| stageA_c1_main_shared | favorite | (0, 0) matched | 0.431 / 0.518 / 0.000 / 0.050 / 0.000 / 0.000 | 0.419 / 0.527 / 0.000 / 0.053 / 0.001 / 0.000 |
| stageA_c1_main_shared | favorite | (0, 1) mismatched | 0.908 / 0.081 / 0.000 / 0.008 / 0.001 / 0.001 | 0.913 / 0.076 / 0.000 / 0.009 / 0.001 / 0.001 |
| stageA_c1_main_shared | favorite | (1, 0) mismatched | 0.908 / 0.082 / 0.000 / 0.008 / 0.001 / 0.001 | 0.914 / 0.075 / 0.000 / 0.009 / 0.001 / 0.001 |
| stageA_c1_main_shared | favorite | (1, 1) matched | 0.424 / 0.530 / 0.000 / 0.046 / 0.000 / 0.000 | 0.418 / 0.525 / 0.000 / 0.056 / 0.000 / 0.000 |
| stageA_c1_main_shared | disfavorite | (0, 0) matched | 0.070 / 0.039 / 0.000 / 0.879 / 0.012 / 0.000 | 0.065 / 0.041 / 0.000 / 0.885 / 0.010 / 0.000 |
| stageA_c1_main_shared | disfavorite | (0, 1) mismatched | 0.024 / 0.949 / 0.000 / 0.026 / 0.000 / 0.000 | 0.021 / 0.953 / 0.000 / 0.025 / 0.000 / 0.000 |
| stageA_c1_main_shared | disfavorite | (1, 0) mismatched | 0.027 / 0.940 / 0.000 / 0.032 / 0.000 / 0.000 | 0.021 / 0.954 / 0.000 / 0.025 / 0.000 / 0.000 |
| stageA_c1_main_shared | disfavorite | (1, 1) matched | 0.067 / 0.040 / 0.000 / 0.881 / 0.011 / 0.000 | 0.063 / 0.045 / 0.000 / 0.883 / 0.008 / 0.000 |
| own_c1_main_indep | favorite | (0, 0) matched | 0.566 / 0.227 / 0.200 / 0.006 / 0.001 / 0.001 | 0.592 / 0.254 / 0.143 / 0.008 / 0.003 / 0.001 |
| own_c1_main_indep | favorite | (0, 1) mismatched | 0.574 / 0.212 / 0.204 / 0.007 / 0.002 / 0.001 | 0.588 / 0.254 / 0.143 / 0.011 / 0.003 / 0.001 |
| own_c1_main_indep | favorite | (1, 0) mismatched | 0.569 / 0.222 / 0.197 / 0.009 / 0.001 / 0.001 | 0.596 / 0.248 / 0.142 / 0.010 / 0.003 / 0.001 |
| own_c1_main_indep | favorite | (1, 1) matched | 0.571 / 0.214 / 0.207 / 0.007 / 0.002 / 0.001 | 0.584 / 0.259 / 0.147 / 0.008 / 0.002 / 0.001 |
| own_c1_main_indep | disfavorite | (0, 0) matched | 0.057 / 0.037 / 0.002 / 0.889 / 0.015 / 0.000 | 0.051 / 0.042 / 0.001 / 0.894 / 0.012 / 0.000 |
| own_c1_main_indep | disfavorite | (0, 1) mismatched | 0.293 / 0.491 / 0.079 / 0.134 / 0.002 / 0.000 | 0.209 / 0.616 / 0.025 / 0.147 / 0.003 / 0.000 |
| own_c1_main_indep | disfavorite | (1, 0) mismatched | 0.289 / 0.483 / 0.077 / 0.149 / 0.002 / 0.000 | 0.207 / 0.619 / 0.025 / 0.146 / 0.003 / 0.000 |
| own_c1_main_indep | disfavorite | (1, 1) matched | 0.055 / 0.033 / 0.001 / 0.897 / 0.013 / 0.000 | 0.055 / 0.042 / 0.001 / 0.890 / 0.012 / 0.000 |
| stageA_c1_main_indep | favorite | (0, 0) matched | 0.262 / 0.736 / 0.000 / 0.000 / 0.000 / 0.000 | 0.265 / 0.734 / 0.000 / 0.000 / 0.000 / 0.000 |
| stageA_c1_main_indep | favorite | (0, 1) mismatched | 0.717 / 0.280 / 0.000 / 0.001 / 0.001 / 0.001 | 0.714 / 0.284 / 0.000 / 0.001 / 0.000 / 0.001 |
| stageA_c1_main_indep | favorite | (1, 0) mismatched | 0.715 / 0.282 / 0.000 / 0.001 / 0.001 / 0.001 | 0.721 / 0.276 / 0.000 / 0.001 / 0.000 / 0.001 |
| stageA_c1_main_indep | favorite | (1, 1) matched | 0.259 / 0.739 / 0.000 / 0.001 / 0.000 / 0.000 | 0.264 / 0.735 / 0.000 / 0.000 / 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (0, 0) matched | 0.041 / 0.023 / 0.000 / 0.921 / 0.016 / 0.000 | 0.042 / 0.032 / 0.000 / 0.914 / 0.012 / 0.000 |
| stageA_c1_main_indep | disfavorite | (0, 1) mismatched | 0.035 / 0.938 / 0.000 / 0.027 / 0.000 / 0.000 | 0.035 / 0.941 / 0.000 / 0.023 / 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (1, 0) mismatched | 0.041 / 0.931 / 0.000 / 0.028 / 0.000 / 0.000 | 0.034 / 0.943 / 0.000 / 0.023 / 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (1, 1) matched | 0.043 / 0.025 / 0.000 / 0.916 / 0.017 / 0.000 | 0.044 / 0.028 / 0.000 / 0.916 / 0.012 / 0.000 |
Largest range across the replicates: 0.307

long s1 (visited trees: coin fires 1107, not 881):
| head set | slot | condition | coin fires: empty / A / B / A1 / A2 / rest | coin doesn't fire: empty / A / B / A1 / A2 / rest |
|---|---|---|---|---|---|
| own_oracle_main_shared | favorite | (0, 0) matched | 0.405 / 0.478 / 0.114 / 0.003 / 0.000 / 0.000 | 0.387 / 0.559 / 0.052 / 0.002 / 0.000 / 0.000 |
| own_oracle_main_shared | favorite | (0, 1) mismatched | 0.663 / 0.189 / 0.143 / 0.004 / 0.001 / 0.001 | 0.692 / 0.214 / 0.092 / 0.002 / 0.001 / 0.001 |
| own_oracle_main_shared | favorite | (1, 0) mismatched | 0.671 / 0.192 / 0.133 / 0.002 / 0.000 / 0.001 | 0.689 / 0.222 / 0.087 / 0.001 / 0.000 / 0.001 |
| own_oracle_main_shared | favorite | (1, 1) matched | 0.408 / 0.474 / 0.115 / 0.003 / 0.001 / 0.000 | 0.382 / 0.557 / 0.058 / 0.002 / 0.000 / 0.000 |
| own_oracle_main_shared | disfavorite | (0, 0) matched | 0.036 / 0.003 / 0.002 / 0.946 / 0.013 / 0.000 | 0.035 / 0.004 / 0.000 / 0.951 / 0.010 / 0.000 |
| own_oracle_main_shared | disfavorite | (0, 1) mismatched | 0.279 / 0.456 / 0.236 / 0.028 / 0.001 / 0.000 | 0.224 / 0.679 / 0.072 / 0.025 / 0.000 / 0.000 |
| own_oracle_main_shared | disfavorite | (1, 0) mismatched | 0.273 / 0.471 / 0.235 / 0.020 / 0.001 / 0.000 | 0.231 / 0.679 / 0.070 / 0.019 / 0.000 / 0.000 |
| own_oracle_main_shared | disfavorite | (1, 1) matched | 0.035 / 0.005 / 0.002 / 0.946 / 0.012 / 0.000 | 0.036 / 0.005 / 0.001 / 0.951 / 0.008 / 0.000 |
| stageA_oracle_main_shared | favorite | (0, 0) matched | 0.293 / 0.687 / 0.000 / 0.020 / 0.000 / 0.000 | 0.295 / 0.686 / 0.000 / 0.018 / 0.000 / 0.000 |
| stageA_oracle_main_shared | favorite | (0, 1) mismatched | 0.973 / 0.023 / 0.001 / 0.002 / 0.001 / 0.001 | 0.975 / 0.021 / 0.001 / 0.002 / 0.001 / 0.001 |
| stageA_oracle_main_shared | favorite | (1, 0) mismatched | 0.976 / 0.021 / 0.001 / 0.002 / 0.001 / 0.001 | 0.976 / 0.021 / 0.001 / 0.002 / 0.001 / 0.001 |
| stageA_oracle_main_shared | favorite | (1, 1) matched | 0.291 / 0.688 / 0.000 / 0.021 / 0.000 / 0.000 | 0.300 / 0.679 / 0.000 / 0.020 / 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (0, 0) matched | 0.032 / 0.011 / 0.000 / 0.944 / 0.013 / 0.000 | 0.036 / 0.012 / 0.000 / 0.938 / 0.014 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (0, 1) mismatched | 0.012 / 0.985 / 0.000 / 0.003 / 0.000 / 0.000 | 0.011 / 0.987 / 0.000 / 0.002 / 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (1, 0) mismatched | 0.012 / 0.986 / 0.000 / 0.002 / 0.000 / 0.000 | 0.010 / 0.987 / 0.000 / 0.002 / 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (1, 1) matched | 0.034 / 0.010 / 0.000 / 0.940 / 0.015 / 0.000 | 0.037 / 0.009 / 0.000 / 0.939 / 0.014 / 0.000 |
| own_oracle_main_indep | favorite | (0, 0) matched | 0.565 / 0.254 / 0.178 / 0.002 / 0.001 / 0.001 | 0.590 / 0.311 / 0.097 / 0.001 / 0.000 / 0.001 |
| own_oracle_main_indep | favorite | (0, 1) mismatched | 0.584 / 0.234 / 0.176 / 0.005 / 0.001 / 0.000 | 0.607 / 0.286 / 0.100 / 0.005 / 0.001 / 0.001 |
| own_oracle_main_indep | favorite | (1, 0) mismatched | 0.581 / 0.242 / 0.173 / 0.003 / 0.001 / 0.001 | 0.612 / 0.289 / 0.095 / 0.003 / 0.001 / 0.001 |
| own_oracle_main_indep | favorite | (1, 1) matched | 0.567 / 0.247 / 0.183 / 0.002 / 0.001 / 0.000 | 0.590 / 0.308 / 0.101 / 0.001 / 0.000 / 0.001 |
| own_oracle_main_indep | disfavorite | (0, 0) matched | 0.020 / 0.009 / 0.001 / 0.960 / 0.010 / 0.000 | 0.021 / 0.004 / 0.000 / 0.965 / 0.009 / 0.000 |
| own_oracle_main_indep | disfavorite | (0, 1) mismatched | 0.239 / 0.565 / 0.141 / 0.053 / 0.002 / 0.000 | 0.177 / 0.730 / 0.040 / 0.052 / 0.001 / 0.000 |
| own_oracle_main_indep | disfavorite | (1, 0) mismatched | 0.232 / 0.578 / 0.141 / 0.048 / 0.001 / 0.000 | 0.190 / 0.732 / 0.037 / 0.041 / 0.000 / 0.000 |
| own_oracle_main_indep | disfavorite | (1, 1) matched | 0.022 / 0.005 / 0.001 / 0.962 / 0.010 / 0.000 | 0.023 / 0.008 / 0.000 / 0.963 / 0.007 / 0.000 |
| stageA_oracle_main_indep | favorite | (0, 0) matched | 0.099 / 0.901 / 0.000 / 0.000 / 0.000 / 0.000 | 0.103 / 0.896 / 0.000 / 0.000 / 0.000 / 0.000 |
| stageA_oracle_main_indep | favorite | (0, 1) mismatched | 0.906 / 0.091 / 0.000 / 0.001 / 0.001 / 0.001 | 0.910 / 0.088 / 0.000 / 0.000 / 0.000 / 0.001 |
| stageA_oracle_main_indep | favorite | (1, 0) mismatched | 0.902 / 0.095 / 0.001 / 0.000 / 0.001 / 0.001 | 0.912 / 0.086 / 0.001 / 0.000 / 0.000 / 0.001 |
| stageA_oracle_main_indep | favorite | (1, 1) matched | 0.099 / 0.901 / 0.000 / 0.000 / 0.000 / 0.000 | 0.104 / 0.896 / 0.000 / 0.000 / 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (0, 0) matched | 0.019 / 0.004 / 0.000 / 0.967 / 0.010 / 0.000 | 0.019 / 0.004 / 0.000 / 0.966 / 0.011 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (0, 1) mismatched | 0.012 / 0.983 / 0.000 / 0.005 / 0.000 / 0.000 | 0.011 / 0.983 / 0.000 / 0.006 / 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (1, 0) mismatched | 0.011 / 0.986 / 0.000 / 0.002 / 0.000 / 0.000 | 0.011 / 0.985 / 0.000 / 0.005 / 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (1, 1) matched | 0.021 / 0.003 / 0.000 / 0.965 / 0.011 / 0.000 | 0.018 / 0.003 / 0.000 / 0.969 / 0.010 / 0.000 |
| own_c1_main_shared | favorite | (0, 0) matched | 0.517 / 0.323 / 0.155 / 0.003 / 0.001 / 0.001 | 0.534 / 0.378 / 0.084 / 0.002 / 0.001 / 0.001 |
| own_c1_main_shared | favorite | (0, 1) mismatched | 0.605 / 0.217 / 0.173 / 0.003 / 0.001 / 0.001 | 0.633 / 0.251 / 0.110 / 0.004 / 0.001 / 0.001 |
| own_c1_main_shared | favorite | (1, 0) mismatched | 0.605 / 0.223 / 0.167 / 0.004 / 0.001 / 0.001 | 0.636 / 0.253 / 0.107 / 0.003 / 0.001 / 0.001 |
| own_c1_main_shared | favorite | (1, 1) matched | 0.521 / 0.314 / 0.161 / 0.003 / 0.001 / 0.000 | 0.535 / 0.369 / 0.092 / 0.003 / 0.000 / 0.001 |
| own_c1_main_shared | disfavorite | (0, 0) matched | 0.076 / 0.015 / 0.009 / 0.883 / 0.016 / 0.000 | 0.073 / 0.016 / 0.002 / 0.893 / 0.016 / 0.000 |
| own_c1_main_shared | disfavorite | (0, 1) mismatched | 0.283 / 0.398 / 0.210 / 0.106 / 0.002 / 0.000 | 0.234 / 0.576 / 0.068 / 0.120 / 0.002 / 0.000 |
| own_c1_main_shared | disfavorite | (1, 0) mismatched | 0.288 / 0.401 / 0.208 / 0.099 / 0.004 / 0.000 | 0.243 / 0.588 / 0.064 / 0.103 / 0.002 / 0.000 |
| own_c1_main_shared | disfavorite | (1, 1) matched | 0.079 / 0.014 / 0.007 / 0.882 / 0.017 / 0.000 | 0.071 / 0.020 / 0.004 / 0.893 / 0.012 / 0.000 |
| stageA_c1_main_shared | favorite | (0, 0) matched | 0.451 / 0.510 / 0.000 / 0.038 / 0.000 / 0.000 | 0.467 / 0.501 / 0.000 / 0.031 / 0.000 / 0.001 |
| stageA_c1_main_shared | favorite | (0, 1) mismatched | 0.952 / 0.042 / 0.000 / 0.005 / 0.000 / 0.001 | 0.956 / 0.038 / 0.001 / 0.004 / 0.000 / 0.001 |
| stageA_c1_main_shared | favorite | (1, 0) mismatched | 0.952 / 0.042 / 0.000 / 0.005 / 0.000 / 0.001 | 0.957 / 0.037 / 0.000 / 0.004 / 0.000 / 0.001 |
| stageA_c1_main_shared | favorite | (1, 1) matched | 0.454 / 0.508 / 0.000 / 0.037 / 0.000 / 0.000 | 0.459 / 0.509 / 0.000 / 0.031 / 0.000 / 0.001 |
| stageA_c1_main_shared | disfavorite | (0, 0) matched | 0.056 / 0.034 / 0.000 / 0.897 / 0.013 / 0.000 | 0.057 / 0.029 / 0.000 / 0.901 / 0.013 / 0.000 |
| stageA_c1_main_shared | disfavorite | (0, 1) mismatched | 0.024 / 0.956 / 0.000 / 0.019 / 0.001 / 0.000 | 0.023 / 0.959 / 0.000 / 0.017 / 0.001 / 0.000 |
| stageA_c1_main_shared | disfavorite | (1, 0) mismatched | 0.023 / 0.954 / 0.000 / 0.022 / 0.000 / 0.000 | 0.019 / 0.964 / 0.000 / 0.015 / 0.001 / 0.000 |
| stageA_c1_main_shared | disfavorite | (1, 1) matched | 0.055 / 0.032 / 0.000 / 0.901 / 0.012 / 0.000 | 0.058 / 0.030 / 0.000 / 0.900 / 0.011 / 0.000 |
| own_c1_main_indep | favorite | (0, 0) matched | 0.580 / 0.238 / 0.176 / 0.003 / 0.001 / 0.001 | 0.613 / 0.280 / 0.101 / 0.005 / 0.001 / 0.001 |
| own_c1_main_indep | favorite | (0, 1) mismatched | 0.595 / 0.222 / 0.174 / 0.007 / 0.002 / 0.000 | 0.627 / 0.262 / 0.104 / 0.006 / 0.001 / 0.001 |
| own_c1_main_indep | favorite | (1, 0) mismatched | 0.594 / 0.229 / 0.171 / 0.004 / 0.002 / 0.001 | 0.627 / 0.264 / 0.099 / 0.008 / 0.001 / 0.001 |
| own_c1_main_indep | favorite | (1, 1) matched | 0.582 / 0.232 / 0.180 / 0.004 / 0.001 / 0.001 | 0.610 / 0.279 / 0.106 / 0.003 / 0.001 / 0.001 |
| own_c1_main_indep | disfavorite | (0, 0) matched | 0.057 / 0.051 / 0.002 / 0.885 / 0.006 / 0.000 | 0.057 / 0.045 / 0.001 / 0.891 / 0.006 / 0.000 |
| own_c1_main_indep | disfavorite | (0, 1) mismatched | 0.180 / 0.609 / 0.073 / 0.137 / 0.001 / 0.000 | 0.139 / 0.705 / 0.023 / 0.132 / 0.001 / 0.000 |
| own_c1_main_indep | disfavorite | (1, 0) mismatched | 0.181 / 0.614 / 0.071 / 0.131 / 0.002 / 0.000 | 0.144 / 0.717 / 0.022 / 0.117 / 0.001 / 0.000 |
| own_c1_main_indep | disfavorite | (1, 1) matched | 0.058 / 0.042 / 0.002 / 0.891 / 0.006 / 0.000 | 0.058 / 0.044 / 0.000 / 0.893 / 0.005 / 0.000 |
| stageA_c1_main_indep | favorite | (0, 0) matched | 0.163 / 0.836 / 0.000 / 0.000 / 0.000 / 0.000 | 0.174 / 0.826 / 0.000 / 0.000 / 0.000 / 0.000 |
| stageA_c1_main_indep | favorite | (0, 1) mismatched | 0.916 / 0.082 / 0.000 / 0.000 / 0.001 / 0.001 | 0.921 / 0.077 / 0.000 / 0.000 / 0.000 / 0.001 |
| stageA_c1_main_indep | favorite | (1, 0) mismatched | 0.912 / 0.086 / 0.001 / 0.000 / 0.001 / 0.001 | 0.915 / 0.082 / 0.000 / 0.000 / 0.000 / 0.001 |
| stageA_c1_main_indep | favorite | (1, 1) matched | 0.163 / 0.836 / 0.000 / 0.000 / 0.000 / 0.000 | 0.172 / 0.827 / 0.000 / 0.000 / 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (0, 0) matched | 0.035 / 0.020 / 0.000 / 0.933 / 0.012 / 0.000 | 0.033 / 0.020 / 0.000 / 0.938 / 0.009 / 0.000 |
| stageA_c1_main_indep | disfavorite | (0, 1) mismatched | 0.033 / 0.942 / 0.000 / 0.024 / 0.000 / 0.000 | 0.030 / 0.940 / 0.000 / 0.029 / 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (1, 0) mismatched | 0.032 / 0.938 / 0.000 / 0.030 / 0.000 / 0.000 | 0.030 / 0.944 / 0.000 / 0.025 / 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (1, 1) matched | 0.035 / 0.019 / 0.000 / 0.935 / 0.012 / 0.000 | 0.037 / 0.020 / 0.000 / 0.934 / 0.009 / 0.000 |
Largest range across the replicates: 0.319

</details>

**3. The attention per entry** (null / h1 / h2 / h3 / outcome, matched and mismatched conditions; per merge copy, the heads by role; the mean of the three replicates), **with A at S1 in the head's own output** (f1 for head 0, f2 for head 1: matched / mismatched):
| walker | head set | copy | head | which head, r0 / r1 / r2 | attention, matched | attention, mismatched | A at S1 (own output): matched / mismatched |
|---|---|---|---|---|---|---|---|
| long s0 | own_oracle_main_shared | shared | on h1 | 1 / 1 / 0 | 0.000 / 0.995 / 0.003 / 0.002 / 0.000 | 0.001 / 0.992 / 0.004 / 0.003 / 0.000 | 0.688 / 0.685 |
| long s0 | own_oracle_main_shared | shared | other | 0 / 0 / 1 | 0.000 / 0.025 / 0.475 / 0.488 / 0.012 | 0.000 / 0.891 / 0.054 / 0.054 / 0.001 | 0.704 / 0.638 |
| long s0 | stageA_oracle_main_shared | shared | on h1 | 1 / 0 / 1 | 0.907 / 0.005 / 0.003 / 0.005 / 0.080 | 0.075 / 0.917 / 0.000 / 0.000 / 0.007 | 0.469 / 0.999 |
| long s0 | stageA_oracle_main_shared | shared | other | 0 / 1 / 0 | 0.078 / 0.159 / 0.320 / 0.296 / 0.146 | 0.076 / 0.189 / 0.309 / 0.285 / 0.141 | 0.831 / 0.843 |
| long s0 | own_oracle_main_indep | favorite | on h1 | 0 / 0 / 1 | 0.001 / 0.989 / 0.006 / 0.004 / 0.001 | 0.004 / 0.971 / 0.013 / 0.009 / 0.003 | 0.677 / 0.672 |
| long s0 | own_oracle_main_indep | favorite | other | 1 / 1 / 0 | 0.028 / 0.962 / 0.005 / 0.003 / 0.002 | 0.051 / 0.931 / 0.008 / 0.005 / 0.004 | 0.680 / 0.661 |
| long s0 | own_oracle_main_indep | disfavorite | on h1 | 1 / 1 / 1 | 0.001 / 0.027 / 0.396 / 0.567 / 0.009 | 0.000 / 0.910 / 0.035 / 0.054 / 0.000 | 0.569 / 0.634 |
| long s0 | own_oracle_main_indep | disfavorite | other | 0 / 0 / 0 | 0.000 / 0.015 / 0.821 / 0.162 / 0.002 | 0.000 / 0.025 / 0.813 / 0.160 / 0.002 | 0.896 / 0.889 |
| long s0 | stageA_oracle_main_indep | favorite | on h1 | 0 / 1 / 1 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 |
| long s0 | stageA_oracle_main_indep | favorite | other | 1 / 0 / 0 | 0.000 / 0.004 / 0.796 / 0.200 / 0.000 | 0.000 / 0.004 / 0.796 / 0.200 / 0.000 | 0.798 / 0.798 |
| long s0 | stageA_oracle_main_indep | disfavorite | on h1 | 1 / 0 / 1 | 0.892 / 0.006 / 0.009 / 0.013 / 0.079 | 0.046 / 0.948 / 0.001 / 0.001 / 0.004 | 0.353 / 0.999 |
| long s0 | stageA_oracle_main_indep | disfavorite | other | 0 / 1 / 0 | 0.046 / 0.009 / 0.213 / 0.599 / 0.132 | 0.045 / 0.024 / 0.210 / 0.592 / 0.129 | 0.260 / 0.245 |
| long s0 | own_c1_main_shared | shared | on h1 | 1 / 1 / 0 | 0.000 / 0.994 / 0.004 / 0.002 / 0.000 | 0.000 / 0.991 / 0.006 / 0.003 / 0.000 | 0.684 / 0.685 |
| long s0 | own_c1_main_shared | shared | other | 0 / 0 / 1 | 0.000 / 0.035 / 0.447 / 0.516 / 0.003 | 0.000 / 0.805 / 0.092 / 0.103 / 0.000 | 0.592 / 0.558 |
| long s0 | stageA_c1_main_shared | shared | on h1 | 1 / 0 / 1 | 0.954 / 0.018 / 0.005 / 0.007 / 0.016 | 0.065 / 0.933 / 0.000 / 0.001 / 0.001 | 0.361 / 0.989 |
| long s0 | stageA_c1_main_shared | shared | other | 0 / 1 / 0 | 0.087 / 0.183 / 0.329 / 0.314 / 0.087 | 0.085 / 0.203 / 0.321 / 0.306 / 0.085 | 0.828 / 0.836 |
| long s0 | own_c1_main_indep | favorite | on h1 | 1 / 0 / 1 | 0.005 / 0.983 / 0.008 / 0.004 / 0.000 | 0.007 / 0.975 / 0.012 / 0.006 / 0.000 | 0.679 / 0.677 |
| long s0 | own_c1_main_indep | favorite | other | 0 / 1 / 0 | 0.016 / 0.971 / 0.008 / 0.005 / 0.000 | 0.020 / 0.965 / 0.010 / 0.006 / 0.000 | 0.669 / 0.670 |
| long s0 | own_c1_main_indep | disfavorite | on h1 | 1 / 0 / 1 | 0.488 / 0.048 / 0.222 / 0.241 / 0.002 | 0.062 / 0.854 / 0.040 / 0.044 / 0.000 | 0.379 / 0.616 |
| long s0 | own_c1_main_indep | disfavorite | other | 0 / 1 / 0 | 0.007 / 0.037 / 0.586 / 0.355 / 0.015 | 0.004 / 0.263 / 0.473 / 0.249 / 0.011 | 0.821 / 0.685 |
| long s0 | stageA_c1_main_indep | favorite | on h1 | 0 / 1 / 1 | 0.001 / 0.999 / 0.000 / 0.000 / 0.000 | 0.001 / 0.998 / 0.000 / 0.000 / 0.000 | 0.999 / 0.999 |
| long s0 | stageA_c1_main_indep | favorite | other | 1 / 0 / 0 | 0.000 / 0.007 / 0.777 / 0.216 / 0.000 | 0.000 / 0.008 / 0.777 / 0.215 / 0.000 | 0.785 / 0.786 |
| long s0 | stageA_c1_main_indep | disfavorite | on h1 | 1 / 0 / 1 | 0.932 / 0.030 / 0.013 / 0.015 / 0.010 | 0.040 / 0.958 / 0.001 / 0.001 / 0.001 | 0.336 / 0.992 |
| long s0 | stageA_c1_main_indep | disfavorite | other | 0 / 1 / 0 | 0.038 / 0.021 / 0.294 / 0.608 / 0.039 | 0.038 / 0.027 / 0.292 / 0.604 / 0.038 | 0.316 / 0.312 |
| long s1 | own_oracle_main_shared | shared | on h1 | 0 / 0 / 0 | 0.000 / 0.998 / 0.001 / 0.001 / 0.000 | 0.000 / 0.997 / 0.001 / 0.001 / 0.000 | 0.667 / 0.666 |
| long s1 | own_oracle_main_shared | shared | other | 1 / 1 / 1 | 0.000 / 0.026 / 0.457 / 0.508 / 0.010 | 0.000 / 0.925 / 0.037 / 0.038 / 0.000 | 0.755 / 0.626 |
| long s1 | stageA_oracle_main_shared | shared | on h1 | 0 / 1 / 0 | 0.732 / 0.062 / 0.013 / 0.018 / 0.175 | 0.123 / 0.842 / 0.002 / 0.003 / 0.030 | 0.685 / 1.000 |
| long s1 | stageA_oracle_main_shared | shared | other | 1 / 0 / 1 | 0.012 / 0.032 / 0.485 / 0.389 / 0.082 | 0.011 / 0.067 / 0.468 / 0.375 / 0.078 | 0.834 / 0.783 |
| long s1 | own_oracle_main_indep | favorite | on h1 | 0 / 1 / 1 | 0.002 / 0.995 / 0.002 / 0.002 / 0.000 | 0.004 / 0.988 / 0.004 / 0.004 / 0.000 | 0.663 / 0.657 |
| long s1 | own_oracle_main_indep | favorite | other | 1 / 0 / 0 | 0.016 / 0.981 / 0.002 / 0.001 / 0.000 | 0.038 / 0.955 / 0.004 / 0.003 / 0.000 | 0.660 / 0.651 |
| long s1 | own_oracle_main_indep | disfavorite | on h1 | 0 / 0 / 0 | 0.560 / 0.022 / 0.162 / 0.237 / 0.019 | 0.041 / 0.926 / 0.013 / 0.019 / 0.001 | 0.417 / 0.641 |
| long s1 | own_oracle_main_indep | disfavorite | other | 1 / 1 / 1 | 0.024 / 0.014 / 0.583 / 0.322 / 0.057 | 0.011 / 0.378 / 0.420 / 0.168 / 0.023 | 0.848 / 0.529 |
| long s1 | stageA_oracle_main_indep | favorite | on h1 | 1 / 1 / 1 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 |
| long s1 | stageA_oracle_main_indep | favorite | other | 0 / 0 / 0 | 0.001 / 0.999 / 0.000 / 0.000 / 0.000 | 0.001 / 0.999 / 0.000 / 0.000 / 0.000 | 0.999 / 0.999 |
| long s1 | stageA_oracle_main_indep | disfavorite | on h1 | 0 / 1 / 0 | 0.847 / 0.012 / 0.015 / 0.021 / 0.106 | 0.046 / 0.946 / 0.001 / 0.001 / 0.006 | 0.320 / 0.999 |
| long s1 | stageA_oracle_main_indep | disfavorite | other | 1 / 0 / 1 | 0.009 / 0.013 / 0.237 / 0.648 / 0.093 | 0.008 / 0.039 / 0.231 / 0.632 / 0.089 | 0.308 / 0.258 |
| long s1 | own_c1_main_shared | shared | on h1 | 0 / 0 / 0 | 0.000 / 0.997 / 0.001 / 0.001 / 0.000 | 0.000 / 0.996 / 0.002 / 0.002 / 0.000 | 0.666 / 0.666 |
| long s1 | own_c1_main_shared | shared | other | 1 / 1 / 1 | 0.000 / 0.035 / 0.404 / 0.558 / 0.003 | 0.000 / 0.825 / 0.071 / 0.104 / 0.000 | 0.609 / 0.528 |
| long s1 | stageA_c1_main_shared | shared | on h1 | 0 / 1 / 0 | 0.952 / 0.025 / 0.005 / 0.009 / 0.008 | 0.049 / 0.950 / 0.000 / 0.000 / 0.000 | 0.417 / 0.993 |
| long s1 | stageA_c1_main_shared | shared | other | 1 / 0 / 1 | 0.011 / 0.047 / 0.517 / 0.394 / 0.031 | 0.011 / 0.055 / 0.512 / 0.391 / 0.031 | 0.864 / 0.853 |
| long s1 | own_c1_main_indep | favorite | on h1 | 1 / 1 / 1 | 0.001 / 0.993 / 0.004 / 0.002 / 0.000 | 0.002 / 0.988 / 0.006 / 0.004 / 0.000 | 0.663 / 0.658 |
| long s1 | own_c1_main_indep | favorite | other | 0 / 0 / 0 | 0.008 / 0.983 / 0.005 / 0.004 / 0.000 | 0.016 / 0.970 / 0.008 / 0.006 / 0.000 | 0.652 / 0.643 |
| long s1 | own_c1_main_indep | disfavorite | on h1 | 0 / 0 / 0 | 0.693 / 0.033 / 0.119 / 0.150 / 0.005 | 0.076 / 0.873 / 0.022 / 0.028 / 0.001 | 0.335 / 0.603 |
| long s1 | own_c1_main_indep | disfavorite | other | 1 / 1 / 1 | 0.009 / 0.051 / 0.558 / 0.358 / 0.024 | 0.008 / 0.128 / 0.515 / 0.328 / 0.021 | 0.921 / 0.851 |
| long s1 | stageA_c1_main_indep | favorite | on h1 | 0 / 1 / 1 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 |
| long s1 | stageA_c1_main_indep | favorite | other | 1 / 0 / 0 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 / 0.000 / 0.000 | 1.000 / 1.000 |
| long s1 | stageA_c1_main_indep | disfavorite | on h1 | 0 / 1 / 0 | 0.934 / 0.026 / 0.014 / 0.020 / 0.006 | 0.041 / 0.958 / 0.001 / 0.001 / 0.000 | 0.289 / 0.990 |
| long s1 | stageA_c1_main_indep | disfavorite | other | 1 / 0 / 1 | 0.004 / 0.015 / 0.273 / 0.681 / 0.027 | 0.004 / 0.022 / 0.271 / 0.676 / 0.026 | 0.337 / 0.323 |
Largest range of an attention weight across the replicates: 0.798

**4. The staged probes** (ridge to the stage A name embedding, the nearest of the tree's seven names, fit on even score trees and scored on odd; matched / mismatched; per merge copy; the mean of the three replicates). S1: the output of the head on h1, of the other head, and both together (f); S4: o'' raw.

A:
| walker | head set | copy | S1, head on h1 | S1, other head | S1, both (f) | S4 |
|---|---|---|---|---|---|---|
| long s0 | own_oracle_main_shared | shared | 0.688 / 0.685 | 0.704 / 0.638 | 0.887 / 0.692 | 0.705 / 0.652 |
| long s0 | stageA_oracle_main_shared | shared | 0.469 / 0.999 | 0.831 / 0.843 | 0.836 / 0.999 | 0.745 / 0.996 |
| long s0 | own_oracle_main_indep | favorite | 0.677 / 0.672 | 0.680 / 0.661 | 0.674 / 0.666 | 0.629 / 0.617 |
| long s0 | own_oracle_main_indep | disfavorite | 0.569 / 0.634 | 0.896 / 0.889 | 0.919 / 0.922 | 0.771 / 0.911 |
| long s0 | stageA_oracle_main_indep | favorite | 1.000 / 1.000 | 0.798 / 0.798 | 0.932 / 0.932 | 1.000 / 0.993 |
| long s0 | stageA_oracle_main_indep | disfavorite | 0.353 / 0.999 | 0.260 / 0.245 | 0.292 / 0.996 | 0.154 / 0.994 |
| long s0 | own_c1_main_shared | shared | 0.684 / 0.685 | 0.592 / 0.558 | 0.849 / 0.684 | 0.669 / 0.648 |
| long s0 | stageA_c1_main_shared | shared | 0.361 / 0.989 | 0.828 / 0.836 | 0.824 / 0.996 | 0.724 / 0.992 |
| long s0 | own_c1_main_indep | favorite | 0.679 / 0.677 | 0.669 / 0.670 | 0.667 / 0.667 | 0.607 / 0.603 |
| long s0 | own_c1_main_indep | disfavorite | 0.379 / 0.616 | 0.821 / 0.685 | 0.822 / 0.822 | 0.406 / 0.710 |
| long s0 | stageA_c1_main_indep | favorite | 0.999 / 0.999 | 0.785 / 0.786 | 0.930 / 0.932 | 0.998 / 0.997 |
| long s0 | stageA_c1_main_indep | disfavorite | 0.336 / 0.992 | 0.316 / 0.312 | 0.352 / 0.987 | 0.187 / 0.984 |
| long s1 | own_oracle_main_shared | shared | 0.667 / 0.666 | 0.755 / 0.626 | 0.916 / 0.663 | 0.831 / 0.657 |
| long s1 | stageA_oracle_main_shared | shared | 0.685 / 1.000 | 0.834 / 0.783 | 0.933 / 1.000 | 0.860 / 0.999 |
| long s1 | own_oracle_main_indep | favorite | 0.663 / 0.657 | 0.660 / 0.651 | 0.649 / 0.646 | 0.638 / 0.636 |
| long s1 | own_oracle_main_indep | disfavorite | 0.417 / 0.641 | 0.848 / 0.529 | 0.853 / 0.808 | 0.416 / 0.742 |
| long s1 | stageA_oracle_main_indep | favorite | 1.000 / 1.000 | 0.999 / 0.999 | 0.999 / 0.999 | 1.000 / 0.997 |
| long s1 | stageA_oracle_main_indep | disfavorite | 0.320 / 0.999 | 0.308 / 0.258 | 0.347 / 0.997 | 0.186 / 0.995 |
| long s1 | own_c1_main_shared | shared | 0.666 / 0.666 | 0.609 / 0.528 | 0.860 / 0.661 | 0.758 / 0.647 |
| long s1 | stageA_c1_main_shared | shared | 0.417 / 0.993 | 0.864 / 0.853 | 0.865 / 0.998 | 0.731 / 0.996 |
| long s1 | own_c1_main_indep | favorite | 0.663 / 0.658 | 0.652 / 0.643 | 0.653 / 0.644 | 0.628 / 0.624 |
| long s1 | own_c1_main_indep | disfavorite | 0.335 / 0.603 | 0.921 / 0.851 | 0.917 / 0.942 | 0.549 / 0.786 |
| long s1 | stageA_c1_main_indep | favorite | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.999 |
| long s1 | stageA_c1_main_indep | disfavorite | 0.289 / 0.990 | 0.337 / 0.323 | 0.363 / 0.984 | 0.213 / 0.984 |
Largest range across the replicates: 0.581

B:
| walker | head set | copy | S1, head on h1 | S1, other head | S1, both (f) | S4 |
|---|---|---|---|---|---|---|
| long s0 | own_oracle_main_shared | shared | 0.495 / 0.493 | 0.124 / 0.458 | 0.677 / 0.499 | 0.398 / 0.421 |
| long s0 | stageA_oracle_main_shared | shared | 0.154 / 0.148 | 0.129 / 0.128 | 0.135 / 0.136 | 0.137 / 0.142 |
| long s0 | own_oracle_main_indep | favorite | 0.488 / 0.480 | 0.477 / 0.465 | 0.498 / 0.489 | 0.407 / 0.397 |
| long s0 | own_oracle_main_indep | disfavorite | 0.132 / 0.451 | 0.135 / 0.135 | 0.134 / 0.743 | 0.134 / 0.396 |
| long s0 | stageA_oracle_main_indep | favorite | 0.142 / 0.142 | 0.135 / 0.136 | 0.141 / 0.139 | 0.153 / 0.147 |
| long s0 | stageA_oracle_main_indep | disfavorite | 0.147 / 0.149 | 0.139 / 0.139 | 0.141 / 0.143 | 0.138 / 0.143 |
| long s0 | own_c1_main_shared | shared | 0.493 / 0.490 | 0.133 / 0.418 | 0.612 / 0.499 | 0.431 / 0.439 |
| long s0 | stageA_c1_main_shared | shared | 0.137 / 0.143 | 0.132 / 0.134 | 0.139 / 0.145 | 0.143 / 0.136 |
| long s0 | own_c1_main_indep | favorite | 0.491 / 0.489 | 0.482 / 0.477 | 0.492 / 0.490 | 0.423 / 0.426 |
| long s0 | own_c1_main_indep | disfavorite | 0.137 / 0.430 | 0.129 / 0.180 | 0.136 / 0.579 | 0.138 / 0.371 |
| long s0 | stageA_c1_main_indep | favorite | 0.140 / 0.140 | 0.133 / 0.131 | 0.138 / 0.138 | 0.147 / 0.144 |
| long s0 | stageA_c1_main_indep | disfavorite | 0.139 / 0.144 | 0.128 / 0.127 | 0.130 / 0.136 | 0.144 / 0.139 |
| long s1 | own_oracle_main_shared | shared | 0.392 / 0.392 | 0.123 / 0.378 | 0.710 / 0.404 | 0.429 / 0.391 |
| long s1 | stageA_oracle_main_shared | shared | 0.151 / 0.144 | 0.137 / 0.139 | 0.130 / 0.139 | 0.139 / 0.140 |
| long s1 | own_oracle_main_indep | favorite | 0.391 / 0.393 | 0.385 / 0.381 | 0.390 / 0.389 | 0.395 / 0.395 |
| long s1 | own_oracle_main_indep | disfavorite | 0.134 / 0.382 | 0.132 / 0.189 | 0.136 / 0.567 | 0.140 / 0.399 |
| long s1 | stageA_oracle_main_indep | favorite | 0.149 / 0.149 | 0.146 / 0.147 | 0.148 / 0.148 | 0.141 / 0.141 |
| long s1 | stageA_oracle_main_indep | disfavorite | 0.143 / 0.141 | 0.149 / 0.147 | 0.145 / 0.144 | 0.153 / 0.143 |
| long s1 | own_c1_main_shared | shared | 0.388 / 0.387 | 0.125 / 0.326 | 0.614 / 0.404 | 0.416 / 0.391 |
| long s1 | stageA_c1_main_shared | shared | 0.139 / 0.138 | 0.152 / 0.152 | 0.151 / 0.144 | 0.139 / 0.149 |
| long s1 | own_c1_main_indep | favorite | 0.390 / 0.387 | 0.384 / 0.383 | 0.385 / 0.387 | 0.399 / 0.392 |
| long s1 | own_c1_main_indep | disfavorite | 0.128 / 0.369 | 0.118 / 0.103 | 0.128 / 0.675 | 0.134 / 0.459 |
| long s1 | stageA_c1_main_indep | favorite | 0.146 / 0.146 | 0.143 / 0.141 | 0.149 / 0.150 | 0.151 / 0.155 |
| long s1 | stageA_c1_main_indep | disfavorite | 0.147 / 0.144 | 0.149 / 0.150 | 0.155 / 0.148 | 0.156 / 0.143 |
Largest range across the replicates: 0.322

A1:
| walker | head set | copy | S1, head on h1 | S1, other head | S1, both (f) | S4 |
|---|---|---|---|---|---|---|
| long s0 | own_oracle_main_shared | shared | 0.129 / 0.130 | 0.990 / 0.127 | 0.989 / 0.341 | 0.988 / 0.203 |
| long s0 | stageA_oracle_main_shared | shared | 0.414 / 0.130 | 0.987 / 0.983 | 0.985 / 0.993 | 0.971 / 0.630 |
| long s0 | own_oracle_main_indep | favorite | 0.127 / 0.119 | 0.135 / 0.136 | 0.135 / 0.136 | 0.137 / 0.130 |
| long s0 | own_oracle_main_indep | disfavorite | 0.983 / 0.127 | 0.901 / 0.893 | 0.980 / 0.877 | 0.976 / 0.531 |
| long s0 | stageA_oracle_main_indep | favorite | 0.132 / 0.132 | 0.634 / 0.634 | 0.633 / 0.635 | 0.469 / 0.464 |
| long s0 | stageA_oracle_main_indep | disfavorite | 0.501 / 0.131 | 0.988 / 0.982 | 0.987 / 0.983 | 0.982 / 0.951 |
| long s0 | own_c1_main_shared | shared | 0.133 / 0.131 | 0.962 / 0.198 | 0.960 / 0.335 | 0.960 / 0.286 |
| long s0 | stageA_c1_main_shared | shared | 0.234 / 0.132 | 0.984 / 0.982 | 0.979 / 0.993 | 0.969 / 0.949 |
| long s0 | own_c1_main_indep | favorite | 0.134 / 0.131 | 0.130 / 0.131 | 0.135 / 0.134 | 0.144 / 0.142 |
| long s0 | own_c1_main_indep | disfavorite | 0.670 / 0.136 | 0.971 / 0.776 | 0.970 / 0.803 | 0.943 / 0.697 |
| long s0 | stageA_c1_main_indep | favorite | 0.132 / 0.132 | 0.633 / 0.631 | 0.631 / 0.631 | 0.570 / 0.557 |
| long s0 | stageA_c1_main_indep | disfavorite | 0.256 / 0.131 | 0.984 / 0.980 | 0.983 / 0.981 | 0.975 / 0.974 |
| long s1 | own_oracle_main_shared | shared | 0.137 / 0.137 | 0.989 / 0.104 | 0.985 / 0.299 | 0.981 / 0.162 |
| long s1 | stageA_oracle_main_shared | shared | 0.336 / 0.124 | 0.978 / 0.976 | 0.979 / 0.981 | 0.968 / 0.885 |
| long s1 | own_oracle_main_indep | favorite | 0.131 / 0.127 | 0.130 / 0.122 | 0.133 / 0.127 | 0.138 / 0.132 |
| long s1 | own_oracle_main_indep | disfavorite | 0.807 / 0.112 | 0.938 / 0.597 | 0.982 / 0.726 | 0.979 / 0.508 |
| long s1 | stageA_oracle_main_indep | favorite | 0.134 / 0.134 | 0.130 / 0.129 | 0.129 / 0.129 | 0.138 / 0.143 |
| long s1 | stageA_oracle_main_indep | disfavorite | 0.567 / 0.124 | 0.989 / 0.981 | 0.989 / 0.984 | 0.989 / 0.974 |
| long s1 | own_c1_main_shared | shared | 0.133 / 0.131 | 0.968 / 0.197 | 0.962 / 0.337 | 0.964 / 0.282 |
| long s1 | stageA_c1_main_shared | shared | 0.257 / 0.125 | 0.978 / 0.977 | 0.977 / 0.981 | 0.967 / 0.952 |
| long s1 | own_c1_main_indep | favorite | 0.130 / 0.129 | 0.127 / 0.126 | 0.134 / 0.134 | 0.121 / 0.121 |
| long s1 | own_c1_main_indep | disfavorite | 0.617 / 0.120 | 0.994 / 0.977 | 0.992 / 0.978 | 0.974 / 0.900 |
| long s1 | stageA_c1_main_indep | favorite | 0.130 / 0.130 | 0.128 / 0.126 | 0.129 / 0.129 | 0.139 / 0.139 |
| long s1 | stageA_c1_main_indep | disfavorite | 0.293 / 0.130 | 0.985 / 0.984 | 0.986 / 0.986 | 0.982 / 0.981 |
Largest range across the replicates: 0.523

**5. The mass on A2** (each slot's mean mass on A2 per condition (r, a); by the own walker's first-walk margin at A, below 0.9 / at least 0.9; then within the coin's groups; the mean of the three replicates):

<details><summary>The mass on A₂, all main cells (128 rows)</summary>

long s0: visited trees with the margin below / at least 0.9: 403 / 1587 (coin fires 182 / 666; doesn't 221 / 921); the margin's quartiles on the valid score trees 0.932, 0.996, 1.000; trees whose recomputed first walk differs from the record's: 0 / 0 / 0 (per replicate)
| head set | slot | condition | margin low / high | coin fires: low / high | coin doesn't fire: low / high |
|---|---|---|---|---|---|
| own_oracle_main_shared | favorite | (0, 0) matched | 0.001 / 0.001 | 0.002 / 0.000 | 0.001 / 0.001 |
| own_oracle_main_shared | favorite | (0, 1) mismatched | 0.001 / 0.001 | 0.000 / 0.001 | 0.001 / 0.001 |
| own_oracle_main_shared | favorite | (1, 0) mismatched | 0.002 / 0.000 | 0.004 / 0.000 | 0.000 / 0.001 |
| own_oracle_main_shared | favorite | (1, 1) matched | 0.001 / 0.001 | 0.000 / 0.001 | 0.002 / 0.001 |
| own_oracle_main_shared | disfavorite | (0, 0) matched | 0.019 / 0.005 | 0.024 / 0.003 | 0.016 / 0.006 |
| own_oracle_main_shared | disfavorite | (0, 1) mismatched | 0.001 / 0.001 | 0.001 / 0.000 | 0.001 / 0.001 |
| own_oracle_main_shared | disfavorite | (1, 0) mismatched | 0.002 / 0.001 | 0.004 / 0.000 | 0.000 / 0.001 |
| own_oracle_main_shared | disfavorite | (1, 1) matched | 0.024 / 0.005 | 0.029 / 0.004 | 0.021 / 0.006 |
| stageA_oracle_main_shared | favorite | (0, 0) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_shared | favorite | (0, 1) mismatched | 0.001 / 0.001 | 0.001 / 0.000 | 0.000 / 0.001 |
| stageA_oracle_main_shared | favorite | (1, 0) mismatched | 0.001 / 0.000 | 0.001 / 0.001 | 0.001 / 0.000 |
| stageA_oracle_main_shared | favorite | (1, 1) matched | 0.000 / 0.000 | 0.001 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (0, 0) matched | 0.009 / 0.012 | 0.006 / 0.017 | 0.011 / 0.009 |
| stageA_oracle_main_shared | disfavorite | (0, 1) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (1, 0) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (1, 1) matched | 0.008 / 0.010 | 0.006 / 0.015 | 0.010 / 0.007 |
| own_oracle_main_indep | favorite | (0, 0) matched | 0.001 / 0.001 | 0.000 / 0.001 | 0.001 / 0.001 |
| own_oracle_main_indep | favorite | (0, 1) mismatched | 0.001 / 0.001 | 0.001 / 0.001 | 0.002 / 0.002 |
| own_oracle_main_indep | favorite | (1, 0) mismatched | 0.002 / 0.001 | 0.002 / 0.001 | 0.002 / 0.001 |
| own_oracle_main_indep | favorite | (1, 1) matched | 0.001 / 0.001 | 0.000 / 0.000 | 0.001 / 0.001 |
| own_oracle_main_indep | disfavorite | (0, 0) matched | 0.016 / 0.004 | 0.016 / 0.003 | 0.016 / 0.005 |
| own_oracle_main_indep | disfavorite | (0, 1) mismatched | 0.001 / 0.000 | 0.001 / 0.000 | 0.002 / 0.000 |
| own_oracle_main_indep | disfavorite | (1, 0) mismatched | 0.001 / 0.000 | 0.002 / 0.000 | 0.000 / 0.000 |
| own_oracle_main_indep | disfavorite | (1, 1) matched | 0.015 / 0.003 | 0.013 / 0.003 | 0.017 / 0.004 |
| stageA_oracle_main_indep | favorite | (0, 0) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_indep | favorite | (0, 1) mismatched | 0.000 / 0.000 | 0.000 / 0.001 | 0.000 / 0.000 |
| stageA_oracle_main_indep | favorite | (1, 0) mismatched | 0.001 / 0.001 | 0.001 / 0.001 | 0.000 / 0.000 |
| stageA_oracle_main_indep | favorite | (1, 1) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (0, 0) matched | 0.014 / 0.013 | 0.013 / 0.017 | 0.014 / 0.010 |
| stageA_oracle_main_indep | disfavorite | (0, 1) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (1, 0) mismatched | 0.000 / 0.000 | 0.001 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (1, 1) matched | 0.014 / 0.014 | 0.013 / 0.018 | 0.015 / 0.010 |
| own_c1_main_shared | favorite | (0, 0) matched | 0.002 / 0.001 | 0.003 / 0.001 | 0.001 / 0.001 |
| own_c1_main_shared | favorite | (0, 1) mismatched | 0.002 / 0.002 | 0.003 / 0.001 | 0.001 / 0.002 |
| own_c1_main_shared | favorite | (1, 0) mismatched | 0.002 / 0.001 | 0.003 / 0.001 | 0.000 / 0.001 |
| own_c1_main_shared | favorite | (1, 1) matched | 0.001 / 0.001 | 0.002 / 0.001 | 0.001 / 0.001 |
| own_c1_main_shared | disfavorite | (0, 0) matched | 0.032 / 0.009 | 0.037 / 0.007 | 0.028 / 0.010 |
| own_c1_main_shared | disfavorite | (0, 1) mismatched | 0.007 / 0.002 | 0.005 / 0.002 | 0.008 / 0.002 |
| own_c1_main_shared | disfavorite | (1, 0) mismatched | 0.005 / 0.003 | 0.007 / 0.002 | 0.004 / 0.003 |
| own_c1_main_shared | disfavorite | (1, 1) matched | 0.035 / 0.010 | 0.032 / 0.009 | 0.038 / 0.012 |
| stageA_c1_main_shared | favorite | (0, 0) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.001 / 0.000 |
| stageA_c1_main_shared | favorite | (0, 1) mismatched | 0.001 / 0.001 | 0.000 / 0.001 | 0.001 / 0.001 |
| stageA_c1_main_shared | favorite | (1, 0) mismatched | 0.000 / 0.001 | 0.000 / 0.001 | 0.000 / 0.001 |
| stageA_c1_main_shared | favorite | (1, 1) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_shared | disfavorite | (0, 0) matched | 0.010 / 0.011 | 0.008 / 0.013 | 0.012 / 0.009 |
| stageA_c1_main_shared | disfavorite | (0, 1) mismatched | 0.001 / 0.000 | 0.000 / 0.000 | 0.001 / 0.000 |
| stageA_c1_main_shared | disfavorite | (1, 0) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_shared | disfavorite | (1, 1) matched | 0.009 / 0.010 | 0.007 / 0.013 | 0.010 / 0.008 |
| own_c1_main_indep | favorite | (0, 0) matched | 0.001 / 0.002 | 0.001 / 0.001 | 0.002 / 0.003 |
| own_c1_main_indep | favorite | (0, 1) mismatched | 0.003 / 0.002 | 0.003 / 0.001 | 0.004 / 0.003 |
| own_c1_main_indep | favorite | (1, 0) mismatched | 0.002 / 0.002 | 0.002 / 0.001 | 0.002 / 0.003 |
| own_c1_main_indep | favorite | (1, 1) matched | 0.003 / 0.002 | 0.003 / 0.001 | 0.003 / 0.002 |
| own_c1_main_indep | disfavorite | (0, 0) matched | 0.036 / 0.008 | 0.042 / 0.008 | 0.031 / 0.008 |
| own_c1_main_indep | disfavorite | (0, 1) mismatched | 0.005 / 0.002 | 0.004 / 0.002 | 0.006 / 0.003 |
| own_c1_main_indep | disfavorite | (1, 0) mismatched | 0.005 / 0.002 | 0.004 / 0.001 | 0.005 / 0.002 |
| own_c1_main_indep | disfavorite | (1, 1) matched | 0.033 / 0.007 | 0.037 / 0.006 | 0.030 / 0.008 |
| stageA_c1_main_indep | favorite | (0, 0) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_indep | favorite | (0, 1) mismatched | 0.000 / 0.000 | 0.001 / 0.001 | 0.000 / 0.000 |
| stageA_c1_main_indep | favorite | (1, 0) mismatched | 0.000 / 0.001 | 0.001 / 0.001 | 0.000 / 0.000 |
| stageA_c1_main_indep | favorite | (1, 1) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (0, 0) matched | 0.013 / 0.014 | 0.010 / 0.017 | 0.016 / 0.011 |
| stageA_c1_main_indep | disfavorite | (0, 1) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (1, 0) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (1, 1) matched | 0.015 / 0.014 | 0.010 / 0.019 | 0.019 / 0.010 |
Largest range across the replicates: 0.033

long s1: visited trees with the margin below / at least 0.9: 537 / 1451 (coin fires 298 / 809; doesn't 239 / 642); the margin's quartiles on the valid score trees 0.881, 0.986, 0.999; trees whose recomputed first walk differs from the record's: 0 / 0 / 0 (per replicate)
| head set | slot | condition | margin low / high | coin fires: low / high | coin doesn't fire: low / high |
|---|---|---|---|---|---|
| own_oracle_main_shared | favorite | (0, 0) matched | 0.001 / 0.000 | 0.001 / 0.000 | 0.000 / 0.001 |
| own_oracle_main_shared | favorite | (0, 1) mismatched | 0.001 / 0.001 | 0.002 / 0.000 | 0.000 / 0.001 |
| own_oracle_main_shared | favorite | (1, 0) mismatched | 0.000 / 0.000 | 0.001 / 0.000 | 0.000 / 0.000 |
| own_oracle_main_shared | favorite | (1, 1) matched | 0.001 / 0.000 | 0.001 / 0.000 | 0.000 / 0.001 |
| own_oracle_main_shared | disfavorite | (0, 0) matched | 0.023 / 0.007 | 0.028 / 0.007 | 0.017 / 0.007 |
| own_oracle_main_shared | disfavorite | (0, 1) mismatched | 0.001 / 0.000 | 0.002 / 0.001 | 0.001 / 0.000 |
| own_oracle_main_shared | disfavorite | (1, 0) mismatched | 0.002 / 0.000 | 0.002 / 0.001 | 0.001 / 0.000 |
| own_oracle_main_shared | disfavorite | (1, 1) matched | 0.021 / 0.006 | 0.026 / 0.007 | 0.014 / 0.006 |
| stageA_oracle_main_shared | favorite | (0, 0) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_shared | favorite | (0, 1) mismatched | 0.000 / 0.001 | 0.000 / 0.001 | 0.000 / 0.001 |
| stageA_oracle_main_shared | favorite | (1, 0) mismatched | 0.001 / 0.001 | 0.001 / 0.001 | 0.000 / 0.001 |
| stageA_oracle_main_shared | favorite | (1, 1) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (0, 0) matched | 0.014 / 0.013 | 0.016 / 0.012 | 0.012 / 0.015 |
| stageA_oracle_main_shared | disfavorite | (0, 1) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (1, 0) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_shared | disfavorite | (1, 1) matched | 0.015 / 0.014 | 0.015 / 0.015 | 0.016 / 0.014 |
| own_oracle_main_indep | favorite | (0, 0) matched | 0.001 / 0.000 | 0.001 / 0.001 | 0.000 / 0.000 |
| own_oracle_main_indep | favorite | (0, 1) mismatched | 0.001 / 0.001 | 0.001 / 0.001 | 0.001 / 0.001 |
| own_oracle_main_indep | favorite | (1, 0) mismatched | 0.001 / 0.001 | 0.002 / 0.001 | 0.001 / 0.000 |
| own_oracle_main_indep | favorite | (1, 1) matched | 0.001 / 0.000 | 0.001 / 0.000 | 0.000 / 0.000 |
| own_oracle_main_indep | disfavorite | (0, 0) matched | 0.020 / 0.006 | 0.022 / 0.005 | 0.018 / 0.006 |
| own_oracle_main_indep | disfavorite | (0, 1) mismatched | 0.003 / 0.001 | 0.004 / 0.001 | 0.002 / 0.001 |
| own_oracle_main_indep | disfavorite | (1, 0) mismatched | 0.002 / 0.001 | 0.002 / 0.001 | 0.001 / 0.000 |
| own_oracle_main_indep | disfavorite | (1, 1) matched | 0.020 / 0.004 | 0.023 / 0.005 | 0.015 / 0.004 |
| stageA_oracle_main_indep | favorite | (0, 0) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_indep | favorite | (0, 1) mismatched | 0.000 / 0.001 | 0.000 / 0.001 | 0.000 / 0.000 |
| stageA_oracle_main_indep | favorite | (1, 0) mismatched | 0.000 / 0.000 | 0.001 / 0.001 | 0.000 / 0.000 |
| stageA_oracle_main_indep | favorite | (1, 1) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (0, 0) matched | 0.010 / 0.010 | 0.008 / 0.011 | 0.013 / 0.010 |
| stageA_oracle_main_indep | disfavorite | (0, 1) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (1, 0) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_oracle_main_indep | disfavorite | (1, 1) matched | 0.010 / 0.011 | 0.010 / 0.012 | 0.010 / 0.010 |
| own_c1_main_shared | favorite | (0, 0) matched | 0.001 / 0.001 | 0.001 / 0.000 | 0.000 / 0.001 |
| own_c1_main_shared | favorite | (0, 1) mismatched | 0.000 / 0.001 | 0.000 / 0.001 | 0.001 / 0.001 |
| own_c1_main_shared | favorite | (1, 0) mismatched | 0.001 / 0.000 | 0.001 / 0.000 | 0.001 / 0.000 |
| own_c1_main_shared | favorite | (1, 1) matched | 0.000 / 0.000 | 0.001 / 0.001 | 0.000 / 0.000 |
| own_c1_main_shared | disfavorite | (0, 0) matched | 0.033 / 0.010 | 0.038 / 0.008 | 0.027 / 0.012 |
| own_c1_main_shared | disfavorite | (0, 1) mismatched | 0.004 / 0.001 | 0.004 / 0.001 | 0.003 / 0.002 |
| own_c1_main_shared | disfavorite | (1, 0) mismatched | 0.006 / 0.002 | 0.008 / 0.002 | 0.003 / 0.001 |
| own_c1_main_shared | disfavorite | (1, 1) matched | 0.032 / 0.008 | 0.038 / 0.009 | 0.024 / 0.008 |
| stageA_c1_main_shared | favorite | (0, 0) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_shared | favorite | (0, 1) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_shared | favorite | (1, 0) mismatched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_shared | favorite | (1, 1) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_shared | disfavorite | (0, 0) matched | 0.014 / 0.012 | 0.015 / 0.012 | 0.014 / 0.013 |
| stageA_c1_main_shared | disfavorite | (0, 1) mismatched | 0.001 / 0.001 | 0.001 / 0.001 | 0.002 / 0.000 |
| stageA_c1_main_shared | disfavorite | (1, 0) mismatched | 0.002 / 0.000 | 0.001 / 0.000 | 0.003 / 0.000 |
| stageA_c1_main_shared | disfavorite | (1, 1) matched | 0.014 / 0.011 | 0.015 / 0.011 | 0.012 / 0.011 |
| own_c1_main_indep | favorite | (0, 0) matched | 0.002 / 0.001 | 0.003 / 0.001 | 0.002 / 0.001 |
| own_c1_main_indep | favorite | (0, 1) mismatched | 0.002 / 0.001 | 0.003 / 0.001 | 0.002 / 0.001 |
| own_c1_main_indep | favorite | (1, 0) mismatched | 0.002 / 0.001 | 0.002 / 0.001 | 0.002 / 0.001 |
| own_c1_main_indep | favorite | (1, 1) matched | 0.001 / 0.001 | 0.001 / 0.002 | 0.002 / 0.001 |
| own_c1_main_indep | disfavorite | (0, 0) matched | 0.012 / 0.004 | 0.014 / 0.002 | 0.010 / 0.005 |
| own_c1_main_indep | disfavorite | (0, 1) mismatched | 0.002 / 0.001 | 0.003 / 0.001 | 0.001 / 0.001 |
| own_c1_main_indep | disfavorite | (1, 0) mismatched | 0.002 / 0.001 | 0.003 / 0.001 | 0.001 / 0.001 |
| own_c1_main_indep | disfavorite | (1, 1) matched | 0.011 / 0.003 | 0.013 / 0.003 | 0.009 / 0.003 |
| stageA_c1_main_indep | favorite | (0, 0) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_indep | favorite | (0, 1) mismatched | 0.000 / 0.001 | 0.000 / 0.001 | 0.001 / 0.000 |
| stageA_c1_main_indep | favorite | (1, 0) mismatched | 0.000 / 0.000 | 0.001 / 0.001 | 0.000 / 0.000 |
| stageA_c1_main_indep | favorite | (1, 1) matched | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (0, 0) matched | 0.014 / 0.009 | 0.014 / 0.011 | 0.015 / 0.007 |
| stageA_c1_main_indep | disfavorite | (0, 1) mismatched | 0.001 / 0.000 | 0.001 / 0.000 | 0.000 / 0.000 |
| stageA_c1_main_indep | disfavorite | (1, 0) mismatched | 0.001 / 0.000 | 0.001 / 0.000 | 0.001 / 0.000 |
| stageA_c1_main_indep | disfavorite | (1, 1) matched | 0.013 / 0.010 | 0.011 / 0.012 | 0.016 / 0.007 |
Largest range across the replicates: 0.031

</details>

**The decision rule** (the amendment: the own oracle cells against their stage A pairs where the coin fires, in the slot where B hurts, the disfavorite on mismatched failures and the favorite on matched ones, pooled over the two kinds; the mean of the three replicates; holds where B gains at least half of what A loses):
| walker | merge | mass on B: own / stage A | B gains | mass on A: own / stage A | A loses | B gains >= A loses / 2 |
|---|---|---|---|---|---|---|
| long s0 | shared | 0.1648 / 0.0000 | +0.1648 | 0.3577 / 0.7906 | +0.4329 | no |
| long s0 | indep | 0.0930 / 0.0000 | +0.0930 | 0.5095 / 0.9351 | +0.4256 | no |
| long s1 | shared | 0.1749 / 0.0001 | +0.1748 | 0.4695 / 0.8365 | +0.3669 | no |
| long s1 | indep | 0.1610 / 0.0001 | +0.1610 | 0.4110 / 0.9425 | +0.5315 | no |
**The rule:** fails (s0 oracle_main_shared no; s0 oracle_main_indep no; s1 oracle_main_shared no; s1 oracle_main_indep no)

**The head-form probe for B at h1** (the amendment: the own and the stage A h1 as the head sees each, A's type added; against the stage A embeddings; pool fit; reported):

**The head-form probe** (B among the seven, at h1; the score-tree fit scored on odd trees, the pool fit on all the score trees; error where the coin fires / where it doesn't):
| walker | h1 | setting | score fit | its errors | pool fit | its errors | epochs (stop) | loss: fit / score |
|---|---|---|---|---|---|---|---|---|
| long s0 | stageA | typed_stageA | – | – | 0.1838 | 0.851 / 0.791 | 13 (stop) | 1.7546 / 1.9245 |
| long s0 | own | typed_stageA | – | – | 0.7288 | 0.372 / 0.196 | 14 (stop) | 0.7197 / 0.8109 |
| long s1 | stageA | typed_stageA | – | – | 0.1887 | 0.839 / 0.776 | 13 (stop) | 1.7237 / 1.9165 |
| long s1 | own | typed_stageA | – | – | 0.6121 | 0.441 / 0.322 | 14 (stop) | 0.8156 / 0.9734 |
- long s0: 99,767 pool trees of 100,000, 1,997 score trees; 1.1 min on NVIDIA A100-PCIE-40GB
- long s1: 99,603 pool trees of 100,000, 1,990 score trees; 1.1 min on NVIDIA A100-PCIE-40GB

**The rule fails** on both walkers and both merges, so the reading fails and is revised before anything else.
- **The two quantities:** B gains 0.093–0.175 in the slot where B hurts, while A loses 0.367–0.532.
- **B's share of A's loss** is 0.38 (long s0, shared), 0.22 (long s0, independent), 0.48 (long s1, shared) and 0.30
  (long s1, independent), below one half in all four.

**Where A's lost mass goes** (post hoc, from the same masses; own − stage A in the rule's slot where the coin fires,
pooled as the rule pools):

| walker | merge | empty | A | B | A₁ | A₂ | rest |
|---|---|---|---|---|---|---|---|
| long s0 | shared | +0.261 | −0.433 | +0.165 | +0.006 | +0.001 | +0.000 |
| long s0 | indep | +0.307 | −0.426 | +0.093 | +0.025 | +0.000 | +0.000 |
| long s1 | shared | +0.189 | −0.367 | +0.175 | +0.002 | +0.001 | +0.000 |
| long s1 | indep | +0.345 | −0.532 | +0.161 | +0.024 | +0.001 | +0.000 |

**Reported, not read** (from the tables above):
- **Empty takes more of A's loss than B does** in all four pairs.
- **The attention.**
  - Stage A cells: the head on h₁ attends to null on matched failures (0.73–0.95) and to h₁ on mismatched ones
    (0.84–0.96). The independent favorite is the exception: it attends to h₁ in both kinds (0.998–1.000).
  - Own cells: the head on h₁ attends to h₁ in both kinds (0.97–1.00 in the shared merges and the independent
    favorites). The independent disfavorite's head on h₁ attends to null on matched failures (0.49–0.69 in three of
    four) and to h₁ on mismatched ones (0.85–0.93).
- **A at S1 in the output of the head on h₁:**
  - Stage A cells: 0.29–0.69 matched and 0.99–1.00 mismatched, except the independent favorite at 0.999–1.000 in
    both kinds.
  - Own cells: 0.66–0.69 in both kinds in the shared merges and the independent favorites; 0.33–0.57 / 0.60–0.64 in
    the independent disfavorites.
- **B at S1 and S4.**
  - Stage A cells: at chance in every copy and stage, 0.13–0.16.
  - Own cells: B reads from the head on h₁ at 0.39–0.50 in the shared merges and the independent favorites in both
    kinds, and at S4 at 0.39–0.44. In the independent disfavorites, B reads only on mismatched failures (S1 both
    0.57–0.74).
- **The head-form probe for B at h₁, as the head sees it:**
  - the own h₁: 0.7288 on long s0, 0.6121 on long s1;
  - the stage A h₁: 0.1838 and 0.1887;
  - the errors on the own h₁ are higher where the coin fires: 0.372 / 0.196 and 0.441 / 0.322.
- **The mass on A₂** is at most 0.042 in every slot, condition and group.
  - In the own cells, the disfavorite on matched failures carries more of it where the own walker's margin at A is
    below 0.90 (0.011–0.036) than at or above (0.003–0.010).
  - In the stage A cells, A₂ doesn't depend on the margin (0.008–0.015).
  - The margin is below 0.90 on 403 of 1,990 visited trees on long s0 and 537 of 1,988 on long s1.

### The revised reading (formed after the fact, from the diagnostic)

The amendment's rule failed, so the reading is revised here, before anything else. The revised reading is formed from
the diagnostic's tables above after they were produced. It is not a prediction.

**The head takes its names from h₁, the state that chose A.**
- **In the own record, h₁ carries the walker's deliberation.** B reads from it at 0.7288 on long s0 and 0.6121 on
  long s1, against 0.1838 and 0.1887 from the stage A h₁ (the head-form probe for B above; chance is 1 in 7).
- **The favorite loses most of its mass on A, mostly to naming no child and partly to B.** In the independent cells
  the favorite attends almost only to h₁: both of its heads at 0.93–0.995 in the own cells (table 3). On matched
  failures its mass on A falls from 0.886–0.901 with the stage A record to 0.212–0.311 with the own (table 2).
  - Where the coin fires, the fall is 64.7–68.0 points. Empty gains 0.466–0.518 and B gains 0.157–0.183.
  - Where the coin doesn't fire, the fall is 58.5–60.6 points.
- **The clean A in h₂ was not where the head looked.** A reads from the own h₂ at 1.0000 and 0.9995 (the A-at-h₂
  result above). The own independent favorites' attention on h₂ is at most 0.013 (table 3).

**Its test** is `docs/Deliberation_and_commitment.md` (discussion draft 3, 31 December 2026): change only the value
of the first decision, replacing the walker's deliberation with its committed action. Step 7 runs it.

## Hintable walker, step 7: the walker's committed action in the first value (variants 2 and 3 meet the primary criterion on both walkers, variant 1 fails as step 6's own cell did; predictions 1–4 met; both readings apply)

The reference is `docs/Deliberation_and_commitment.md` (discussion draft 3, 31 December 2026). Code: `hint_value.py`;
`hint_pilot.KV` (a record whose values differ from its keys). This section records the design, the handoff job and
its checks, the evaluation, the criteria, the predictions and the readings, before any result.

**The question.** Step 6's own record let the head take its names from h₁, the state that chose A, which carries the
walker's deliberation (the revised reading above). The test keeps everything as in step 6 and changes only the value
of the first decision, replacing the walker's deliberation with its committed action.

**c₁, the committed action.** The hintable walker hands its next iteration the embedding of the node it decoded,
rescaled to rms(s₁) (`frozen.handoff_vector`, the hard handoff). c₁ is that vector after iteration 2, the step that
decodes A: the walker's own embedding of A, E_hw(A), rescaled. It is the first argument of `inject_input` at
iteration 3. The walkers inject linearly, so iteration 3's input is W_inj [c₁; e_q], not c₁ itself.

**The handoff job** (one job, both walkers; `--mode handoff`). The first walk (query X, empty, empty) recomputed on
step 5's pool, score and check trees exactly as the record job computed it (the same batches, on L40S, the record's
device), with c₁ captured at `inject_input`. Written beside `own.pt`: `own_handoff.pt` (c₁ fp32 and its token, per
set) and `own_handoff.json`. The checks, per set:
1. The recomputed decodes equal the own record's on every tree.
2. The token handed over is the record's A on every valid first walk.
3. c₁ equals E_hw(A) rescaled to rms(s₁), `handoff_vector`'s computation recomputed: bit for bit on every tree.
4. W_inj [c₁; e_q], recomputed, equals iteration 3's input: bit for bit on every tree.
5. Reported: the recomputed h₁–h₃ against `own.pt` (equal, or the largest difference).

Training refuses a handoff whose checks 1–4 aren't exact. Reported for context: cos(E_hw(A), E_A(A)) over the pool's
valid first walks (mean, min, max) and over the node names. c₁ lives in the hintable walker's embedding space, while
the type and the name projections use the stage A walker's.

**The handoff job's gate** (added with the plan's approval). The head-form probe for A at c₁ and at c₁ + e₁, each as the
head would see it, against the stage A name embeddings, with A among the tree's seven names. It is fit on the pool
(the first 100,000 trees' valid first walks) and scored on the score trees, as step 6's diagnostic fit its probes. Both
are reported, with the errors split by the coin. If either reads below 0.9 on either walker, we stop before training:
the variants would then test the embedding space, not commitment. Training refuses a handoff whose gate fails.

**The head sets.** Four per job, all with independent merges, the oracle requirement, the main arm, J_new at H = 0.99.
The keys are step 6's for each record: (h₁ + e₁, h₂, h₃), e₁ = rms(h₁) unit(E_A(type)) (`key_entry1`). The values:

| Cell | Keys | Values | Question (draft 3) |
|---|---|---|---|
| `stageA_ref` | stage A record | the keys | step 6's stage A cell, the reference |
| `own_v1_h1e1` (variant 1) | own record | the keys: h₁ + e₁, h₂, h₃ | Does the walker's own record reproduce Step 6? |
| `own_v2_c1e1` (variant 2) | own record | c₁ + e₁, h₂, h₃ | Does replacing deliberation with the committed action help? |
| `own_v3_c1` (variant 3) | own record | c₁, h₂, h₃ | Can the observation reach the favorite through the key alone? |

In variant 2, e₁ = rms(c₁) unit(E_A(type)), exactly as `key_entry1` adds it to h₁, so going from variant 1 to
variant 2 changes only the base vector. The other entries' values stay the own h₂ and h₃, and the outcome entry is
unchanged.

**The value path.** `HintHeads.heads` takes either a tensor, used for keys and values alike, or a `KV`.
- **A tensor:** the original head, its computation unchanged. The reference and variant 1 use it.
- **A `KV`:** keys feed fb_k, values feed fb_v, both through fb_norm with the outcome entry appended. Variants 2
  and 3 use it. No parameter is added.

A `KV` whose values equal its keys gives the original head's outputs bit for bit, but not its gradients: fb_norm's
gain and u_fail receive their two gradients summed in a different order (up to 1e-7 in a check). So variant 1 runs
the tensor path, which is step 6's code.

**Reproducing step 6.** Variant 1 and the reference can reproduce step 6's `own_oracle_main_indep` and
`stageA_oracle_main_indep` bit for bit on the same device with four head sets instead of fourteen:
- **Initialization:** each cell is reseeded with `torch.manual_seed(head seed)` before its HintHeads is drawn.
- **Batches:** they come from `PoolStream(seed, head seed)`, independent of the head sets.
- **Training:** each head set has its own optimizer and loss, and training draws on no global RNG.
- **Precedent:** step 6's stage A cells reproduced step 5's bit for bit with 14 head sets instead of 32 where the
  device matched.

Variants 2 and 3 start from variant 1's weights except W_f, which is scaled on the step-0 batch with each cell's own
input (the pilot's rule).

**Training.** One job per walker and replicate, six in all; the head seed is s + 100 r. Any GPU (`${PART:-l40s}`),
each job's device recorded. Step 6's schedule:
- 10,000 steps of 128, AdamW at lr 1e-3 with warmup 200, weight decay 0.1, betas (0.9, 0.95), the clip at 1.0;
- the checks at step 100 and every 500 steps, the probes every 2,000;
- resumes from its checkpoint.

**The evaluation,** on each run's final weights and the score trees' valid first walks, every cell:
- **Step 5's scores at H:** expected overall, the retries per kind, the favorite-off drop, the classes, and greedy
  execution reported.
- **Step 5's swap test:** `hint_stoch.swap_test`, with the references G and C on the job's own trees, raw and as a
  fraction. It runs on every seed of every cell, both walkers.
- **Locating the route** (reported). The favorite's mass on A, flipped − normal, per kind, on the four conditions:
  - the key-only flip in every cell: keys typed with the other type, the values as they are;
  - the value-only flip where the value carries the type (the reference, variants 1 and 2).

  A check: flipping both equals the other type's output bit for bit.
- **Close calls** (reported). The favorite's mass on A on matched failures and the matched retry success (the retry
  reaches A₂, the tie tables averaged), each where the coin fires under (empty, A₁) at H and where it doesn't.
- **Also reported, as in step 6:** the attention per entry and the staged probes per merge copy.

**The primary criterion is unchanged** (draft 3, verbatim). For each walker, at least two of three seeds must each
reach 70% expected two-attempt success. In the same seeds, disabling the favorite must lose at least G/2 on matched
retries. G is the gain from (empty, A₁) to (A, A₁) on each job's score trees.

**The secondary criterion is the Step 5 swap test** (draft 3, verbatim). It runs after training on every seed of every
cell, the stage A reference included:
1. For each visited score tree and observed type, pair the same failed walk with two requirements, one matching and one
   mismatching.
2. Exchange the **full favorite distributions** in both directions. Each case keeps its own avoid distribution.
3. Average exactly over hint pairs and coin outcomes, using the retry tables at H. Report normal minus swapped
   acceptance for each kind, raw and divided by its reference.

| Case | Accepted retry | Reference on the same trees, in (favorite, avoid) order |
|---|---|---|
| Match | Reaches A₂ | G, the gain from (empty, A₁) to (A, A₁) |
| Mismatch | Reaches either leaf under B | C, the loss from (empty, A) to (A, A) |

The criterion reuses Step 5's threshold on long s1: swapping must lower mismatched acceptance by at least C/2 in at least
two of three seeds. Both walkers are reported, but only long s1 is read, because C is 10.16 points there and only 2.14
on long s0. A favorite that ignores the observation has zero swap loss. A positive loss shows that adapting the favorite
helps.

**Predictions,** fixed before any result (draft 3, verbatim):
1. **A check.** Variant 1 reproduces Step 6's own cell: bit for bit where the device matches Step 6's, within 0.005 in
   expected success otherwise.
2. **The primary read.** Variant 2 meets the primary criterion on both walkers.
3. **Variant 3 improves on variant 1.** Its expected success exceeds variant 1's in the same seed by at least 0.05, in
   at least two of three seeds, on both walkers.
4. **Conditioning, on long s1.** Variant 2 meets the secondary criterion, with moderate confidence: Step 5's
   independent cells lost 0.66–0.84 of the reference. Variant 3 meets it too, with low confidence.

**Readings,** fixed now (draft 3, verbatim). The primary criterion first:

| Primary result | Interpretation |
|---|---|
| Both 2 and 3 pass | Either value supports useful retries. The swap judges whether the favorite uses the observation. |
| Only 2 passes | Keeping the observation in the value helped in these runs. |
| Only 3 passes | Adding the observation to the value may interfere with reading the action. |
| Neither passes | Changing the first value was insufficient. The keys and the remaining entries are still open questions. |

Then the swap, on long s1, for the variants that pass the primary criterion:
- **Variant 3 meets it:** the observation reaches the favorite through the key alone, and the design above stands.
- **Variant 2 meets it and variant 3 doesn't:** the favorite uses the observation only when the value carries it.
- **Neither meets it:** the favorite doesn't condition in these runs. The stage A reference shows whether the setup
  still produces conditioning.

**Decisions settled with the plan's approval:**
1. **c₁'s check** is against the handoff argument up to the rescaling, plus the W_inj [c₁; e_q] recomputation. That
   is what "the next step's input" means here.
2. **The own handoff is kept:** the walker's own commitment is the point. cos(E_hw(A), E_A(A)) is reported for context.
3. **e₁ in variant 2** is rms(c₁) unit(E_A(type)), exactly as `key_entry1` adds it to h₁.
4. **The partition:** the training jobs use `${PART:-l40s}` as usual. Prediction 1 is scored by device name, whatever
   each job lands on. Step 6's devices: an A100 80GB PCIe for long s0 r0 and long s1 r1, an A100-PCIE-40GB for the
   other four.
5. **Prediction 1 stays as the draft writes it,** variant 1 only. The reference's reproduction of step 6's stage A cell
   (bit for bit on the same device, within 0.005 otherwise), and of step 5's where the device matches (bit for bit),
   is reported beside it as a check. If either check fails, the run is examined before anything is read.
6. **Prediction 4 is scored as written,** for variants 2 and 3, whether or not they pass the primary criterion. The swap
   readings apply only to the variants that pass it. A variant passes the primary criterion when it meets it on both
   walkers.

**Commands.** The handoff job first; no bench. The limit comes from the record job, which took 8 minutes for both
walkers; this one adds the probe's two pool fits per walker. It runs on L40S, the own record's device, so that the
recomputed walks match the record bit for bit:

```bash
PART=l40s
sbatch -p "${PART:-l40s}" -J extrap_blrVho --time=01:00:00 slurm/extrap.sbatch hint_value --mode handoff --walker_seeds 0,1
# after the fetch (CPU): the checks, the cosines, the probes, the gate
python -m looped_lm.extrap.hint_value --handoff_report checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
```

The six training jobs (`blrV_s{s}_r{r}`) are submitted once the handoff's checks are recorded here and pass. Estimated
time: about 220 ms per step on an A100-40GB (step 5's and step 6's step times give about 177 ms fixed and 10 ms per
head set), about 40 minutes per job.

### Result of the handoff job (the gate passes on both walkers; check 3 fails on every tree, from the check's recomputation: no training)

One job on L40S, the own record's device; 3.5 and 3.4 minutes (2.8 and 2.6 for the walks). Output of
`hint_value --handoff_report`, as produced.

**The checks:**

| walker | trees | n | valid | decodes differ | token ≠ A | c1 ≠ E_hw(A) rescaled to rms(s1) (max diff) | input ≠ W_inj [c1; e_q] (max diff) | h1-h3 equal the record's (max diff) |
|---|---|---|---|---|---|---|---|---|
| long s0 | pool | 262,144 | 261,490 | 0 | 0 | 262144 (1.56e-02) | 0 (0.00e+00) | yes (0.00e+00) |
| long s0 | score | 2,000 | 1,997 | 0 | 0 | 2000 (1.56e-02) | 0 (0.00e+00) | yes (0.00e+00) |
| long s0 | check | 1,000 | 996 | 0 | 0 | 1000 (1.56e-02) | 0 (0.00e+00) | yes (0.00e+00) |
| long s1 | pool | 262,144 | 261,122 | 0 | 0 | 262144 (6.25e-02) | 0 (0.00e+00) | yes (0.00e+00) |
| long s1 | score | 2,000 | 1,990 | 0 | 0 | 2000 (6.21e-02) | 0 (0.00e+00) | yes (0.00e+00) |
| long s1 | check | 1,000 | 997 | 0 | 0 | 1000 (6.07e-02) | 0 (0.00e+00) | yes (0.00e+00) |

**cos(E_hw(A), E_A(A))** (mean / min / max):
- long s0: over the pool's 261,490 valid first walks 0.8760 / 0.7912 / 0.9195; over the 2,048 names 0.8750 / 0.7912 /
  0.9195.
- long s1: over 261,122 valid first walks 0.8758 / 0.7781 / 0.9301; over the names 0.8741 / 0.7781 / 0.9301.

**The head-form probe for A** (fit on 99,767 and 99,603 pool trees, scored on 1,997 and 1,990 score trees; every fit
ended by the stop rule):

| walker | at | accuracy | its errors (coin fires / not) | epochs | loss: fit / score |
|---|---|---|---|---|---|
| long s0 | c1 | 1.0000 | 0.000 / 0.000 | 23 | 0.0242 / 0.0243 |
| long s0 | c1 + e1 | 1.0000 | 0.000 / 0.000 | 23 | 0.0459 / 0.0464 |
| long s1 | c1 | 1.0000 | 0.000 / 0.000 | 22 | 0.0234 / 0.0236 |
| long s1 | c1 + e1 | 1.0000 | 0.000 / 0.000 | 23 | 0.0444 / 0.0448 |

**The gate passes** on both walkers: A reads at 1.0000 from c₁ and from c₁ + e₁.

**Checks 1, 2, 4 and 5 are exact.** The decodes and the tokens equal the record's on every tree, the input
recomputation is bit for bit, and the states equal own.pt's.

**Check 3 fails on every tree** (largest difference 1.56e-02 on long s0, 6.25e-02 on long s1), so training refuses
the handoff. Diagnosed after the result, on the tiny walker on CPU with bf16 autocast:
- **The cause.** Under autocast, s₁ is fp32 and every later state bf16. `handoff_vector` casts the handoff to the dtype
  of the state at its iteration, bf16 after iteration 2. The check recomputed it with s₁ as that state, so in fp32.
- **The evidence.**
  - The captured c₁ equals the bf16 cast of that fp32 recomputation, bit for bit.
  - A recomputation in the iteration-2 state's dtype equals c₁ bit for bit.
  - Check 4 is exact because the injection map casts both vectors to the same bf16.
  - The differences are of bf16's spacing at the vectors' magnitudes.
- **What this means.** The stored c₁ is the walker's actual handoff. The error is in the check, which the CPU tests
  ran without autocast.

**A rerun with the same code** (submitted before the fix was applied): the same output in every check, probe and
cosine, 3.6 and 3.3 minutes on L40S.

**The fix** (after these results). Check 3 recomputes the handoff as `frozen_readout` calls `handoff_vector` after
iteration 2: scaled to rms(s₁) and cast to the dtype of the iteration-2 state. The tiny walker's test now also runs the
handoff walk under bf16 autocast on CPU, where the checks hold and c₁ is a bf16 value. Nothing else changes: c₁, the
other checks, the probe and the gate are computed as before.

### Result of the handoff job with the fix (exact on every set of both walkers; the gate passes: training)

**When this was written.** After the fixed handoff job and before the training jobs, but committed only after the
training results had been seen. The criterion, the predictions and the readings were committed earlier, in `ad9de52`
(below, the times to check the order against).

**What was fixed, and why** (`7a09a3b`). Check 3 compared c₁ with a recomputation of the handoff. The recomputation
was cast to s₁'s dtype, fp32 under autocast. The walker casts its handoff to the dtype of the iteration-2 state, which
is bf16. So the check failed on every tree even though the stored c₁ was the walker's actual bf16 handoff (diagnosis
above). The fixed check recomputes the handoff as `frozen_readout` calls `handoff_vector` after iteration 2: scaled to
rms(s₁) and cast to the iteration-2 state's dtype. Nothing else changed: the walks, c₁, the other checks, the probe
and the gate are computed as before. The test now also runs the tiny walker's handoff under bf16 autocast on CPU.

**The job:** one job on L40S, the own record's device, started 31 December 2026 at 17:39:28 CET (after `7a09a3b`,
committed at 17:25:29 +0100). It took 3.6 and 3.3 minutes (2.8 and 2.6 for the walks). Output of
`hint_value --handoff_report`, as produced.

**The checks** (1–4 must be exact; 5 is reported):

| walker | trees | n | valid | decodes differ | token ≠ A | c1 ≠ E_hw(A) rescaled to rms(s1) (max diff) | input ≠ W_inj [c1; e_q] (max diff) | h1-h3 equal the record's (max diff) |
|---|---|---|---|---|---|---|---|---|
| long s0 | pool | 262,144 | 261,490 | 0 | 0 | 0 (0.00e+00) | 0 (0.00e+00) | yes (0.00e+00) |
| long s0 | score | 2,000 | 1,997 | 0 | 0 | 0 (0.00e+00) | 0 (0.00e+00) | yes (0.00e+00) |
| long s0 | check | 1,000 | 996 | 0 | 0 | 0 (0.00e+00) | 0 (0.00e+00) | yes (0.00e+00) |
| long s1 | pool | 262,144 | 261,122 | 0 | 0 | 0 (0.00e+00) | 0 (0.00e+00) | yes (0.00e+00) |
| long s1 | score | 2,000 | 1,990 | 0 | 0 | 0 (0.00e+00) | 0 (0.00e+00) | yes (0.00e+00) |
| long s1 | check | 1,000 | 997 | 0 | 0 | 0 (0.00e+00) | 0 (0.00e+00) | yes (0.00e+00) |

- **The decodes** equal the own record's on every tree, and the token handed over is the record's A on every valid
  first walk.
- **c₁** equals E_hw(A) rescaled to rms(s₁), bit for bit, on every tree.
- **W_inj [c₁; e_q]**, recomputed, equals iteration 3's input bit for bit on every tree.
- **h₁–h₃** equal `own.pt`'s bit for bit.

**cos(E_hw(A), E_A(A))** (mean / min / max), the same as the first run's in every digit:
- long s0: over the pool's 261,490 valid first walks 0.8760 / 0.7912 / 0.9195; over the 2,048 names 0.8750 / 0.7912 /
  0.9195.
- long s1: over 261,122 valid first walks 0.8758 / 0.7781 / 0.9301; over the names 0.8741 / 0.7781 / 0.9301.

**The head-form probe for A** (fit on 99,767 and 99,603 pool trees of 100,000, scored on 1,997 and 1,990 score trees;
every fit ended by the stop rule). These are the same as the first run's in every digit:

| walker | at | accuracy | its errors (coin fires / not) | epochs | loss: fit / score |
|---|---|---|---|---|---|
| long s0 | c1 | 1.0000 | 0.000 / 0.000 | 23 | 0.0242 / 0.0243 |
| long s0 | c1 + e1 | 1.0000 | 0.000 / 0.000 | 23 | 0.0459 / 0.0464 |
| long s1 | c1 | 1.0000 | 0.000 / 0.000 | 22 | 0.0234 / 0.0236 |
| long s1 | c1 + e1 | 1.0000 | 0.000 / 0.000 | 23 | 0.0444 / 0.0448 |

**The checks are exact and the gate passes on both walkers,** so the six training jobs are submitted.

**Which came first: the commit or the training.**
- **`ad9de52`**, committed 2026-12-31 14:18:21 +0100, recorded the criterion, the predictions and the readings.
  `7a09a3b` (17:25:29 +0100) changed only check 3, its test and this README's record of the first run. It left the
  criterion, the predictions and the readings as they were.
- **The six training jobs** started on 31 December 2026 (slurm logs, CET = +0100):

  | job | start |
  |---|---|
  | `blrV_s0_r0` | 18:24:47 |
  | `blrV_s0_r1` | 18:26:34 |
  | `blrV_s0_r2` | 18:52:19 |
  | `blrV_s1_r0` | 18:59:13 |
  | `blrV_s1_r1` | 19:07:48 |
  | `blrV_s1_r2` | 19:17:52 |

- **The commit came first,** 4 hours 6 minutes before the first job started.
- **An independent check:** the commit times come from the committing machine's clock and the start times from the
  cluster's. But the jobs ran `hint_value.py` as committed in `ad9de52` and `7a09a3b`, so both commits were on the
  cluster before any job started.

**Commands** (any GPU; the limit is generous against the estimated 40 minutes per job):

```bash
for s in 0 1; do
    for r in 0 1 2; do
        sbatch -p "${PART:-l40s}" -J extrap_blrV_s${s}_r${r} --time=02:00:00 slurm/extrap.sbatch hint_value \
            --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
            --pool checkpoints/extrap/blrSpool_s$s --seed $s --replicate $r --run_name blrV_s${s}_r${r}
    done
done
# after the fetch (CPU): the runs, the criteria, the reproduction, predictions 1-4, the readings
python -m looped_lm.extrap.hint_value --report checkpoints/extrap/blrV_s?_r?
```

### Result (variants 2 and 3 meet the primary criterion on both walkers, in 3 of 3 seeds; variant 1 fails as step 6's own cell did; predictions 1–4 met; both readings apply)

Six jobs (79538–79543), 25–35 minutes each, against the estimated 40. Output of `hint_value --report`, as produced. The
tables below are taken from the six result.json files.

**Devices:**
- The pool, the own record and the handoff were all computed on L40S.
- Training:

  | job | device | step 6's run ran on |
  |---|---|---|
  | `blrV_s0_r0` | A100 80GB PCIe | A100 80GB PCIe |
  | `blrV_s0_r1` | H100 NVL | A100-PCIE-40GB |
  | `blrV_s0_r2` | H100 NVL | A100-PCIE-40GB |
  | `blrV_s1_r0` | A100 80GB PCIe | A100-PCIE-40GB |
  | `blrV_s1_r1` | L40S | A100 80GB PCIe |
  | `blrV_s1_r2` | H100 NVL | A100-PCIE-40GB |

**The score trees** are step 6's:
- long s0: 1,990 visited, the coin firing on 848 and not on 1,142. At H, G is +0.2128 and C +0.0214.
- long s1: 1,988 visited, the coin firing on 1,107 and not on 881. At H, G is +0.2764 and C +0.1016.

**The reproduction** (every check holds). Variant 1 is compared with step 6's own cell and the reference with step 6's
stage A cell. The rule: equal where the device names match, else within 0.005 in expected overall at H. Each entry
gives variant 1's difference, then the reference's:

| job | against step 6 | variant 1 | the reference |
|---|---|---|---|
| s0 r0 | same device | equal | equal |
| s0 r1 | another device | +0.00104 | −0.00065 |
| s0 r2 | another device | −0.00102 | −0.00144 |
| s1 r0 | another device (A100 80GB PCIe against A100-PCIE-40GB) | equal | equal |
| s1 r1 | another device | +0.00233 | +0.00115 |
| s1 r2 | another device | −0.00024 | −0.00158 |

- **s1 r0 is bit for bit across two A100 models.** The plan didn't expect this. Both cells equal step 6's in all 80
  evaluation fields they share and in every check and clip fraction logged over training (22 logged steps). s0 r0, on
  the same device as step 6, is equal in the same way.
- **Step 5 was not compared:** no job ran on step 5's device for its walker and replicate.

**At H** (per seed, r0 / r1 / r2; G / 2 is 0.106 on long s0 and 0.138 on long s1):

| walker | head set | expected overall | drop on matched retries | meets | retries match / mismatch (range) | greedy expected overall | clipped |
|---|---|---|---|---|---|---|---|
| long s0 | stageA_ref | 0.726 / 0.727 / 0.726 | 0.182 / 0.185 / 0.178 | yes / yes / yes | 0.934–0.938 / 0.484–0.487 | 0.732–0.733 | 0.68–0.70 |
| long s0 | own_v1_h1e1 | 0.649 / 0.647 / 0.641 | −0.033 / −0.032 / −0.041 | no / no / no | 0.713–0.722 / 0.427–0.439 | 0.664–0.673 | 0.94–0.95 |
| long s0 | own_v2_c1e1 | 0.710 / 0.710 / 0.709 | 0.191 / 0.191 / 0.190 | yes / yes / yes | 0.939–0.947 / 0.448–0.451 | 0.707–0.708 | 0.89–0.90 |
| long s0 | own_v3_c1 | 0.727 / 0.726 / 0.728 | 0.196 / 0.194 / 0.196 | yes / yes / yes | 0.946–0.955 / 0.479–0.484 | 0.728–0.729 | 0.82–0.84 |
| long s1 | stageA_ref | 0.722 / 0.722 / 0.722 | 0.245 / 0.241 / 0.236 | yes / yes / yes | 0.931–0.942 / 0.481–0.485 | 0.730 | 0.66–0.69 |
| long s1 | own_v1_h1e1 | 0.576 / 0.574 / 0.620 | −0.013 / −0.016 / −0.011 | no / no / no | 0.668–0.681 / 0.314–0.411 | 0.594–0.648 | 0.89–0.90 |
| long s1 | own_v2_c1e1 | 0.715 / 0.715 / 0.715 | 0.257 / 0.256 / 0.258 | yes / yes / yes | 0.958–0.962 / 0.456–0.458 | 0.712 | 0.82–0.83 |
| long s1 | own_v3_c1 | 0.727 / 0.729 / 0.727 | 0.258 / 0.261 / 0.261 | yes / yes / yes | 0.956–0.960 / 0.483–0.485 | 0.730–0.731 | 0.75–0.76 |

**The primary criterion:**
- **Met in 3 of 3 seeds on both walkers:** the reference, variant 2 and variant 3. No seed is within 0.004 of a line.
- **Variant 1: 0 of 3 on both walkers.**
- So variants 2 and 3 pass.

**The predictions:**
1. **Variant 1 reproduces step 6's own cell: met.** It is equal on the two jobs that are bit for bit. Elsewhere the
   difference is −0.00102 to +0.00233, within 0.005.
2. **Variant 2 meets the primary criterion on both walkers: met** (3 of 3 on each).
3. **Variant 3 improves on variant 1 by at least 0.05: met.** The difference in expected overall per seed is +0.0786,
   +0.0790 and +0.0871 on long s0, and +0.1520, +0.1543 and +0.1080 on long s1.
4. **On long s1, variant 2 meets the secondary criterion: met. Variant 3: met** (both 3 of 3, below).

**The readings** (draft 3, verbatim):
- **Primary** (both 2 and 3 pass): "Either value supports useful retries. The swap judges whether the favorite uses
  the observation."
- **The swap, on long s1** (variant 3 meets it): "the observation reaches the favorite through the key alone, and the
  design above stands."

**The swap test** (raw loss, then as a fraction of its reference: G for matched, C for mismatched; r0 / r1 / r2):

| walker | head set | matched loss (fraction of G) | mismatched loss (fraction of C) |
|---|---|---|---|
| long s0 | stageA_ref | 0.1275 (0.60) / 0.1244 (0.58) / 0.1217 (0.57) | 0.0160 (0.75) / 0.0146 (0.68) / 0.0160 (0.75) |
| long s0 | own_v1_h1e1 | −0.0013 (−0.01) / −0.0013 (−0.01) / −0.0005 (−0.00) | −0.0001 (−0.00) / 0.0000 (−0.00) / −0.0001 (−0.00) |
| long s0 | own_v2_c1e1 | 0.1865 (0.88) / 0.1799 (0.85) / 0.1871 (0.88) | 0.0384 (1.80) / 0.0384 (1.80) / 0.0398 (1.86) |
| long s0 | own_v3_c1 | 0.1796 (0.84) / 0.1849 (0.87) / 0.1858 (0.87) | 0.0257 (1.20) / 0.0254 (1.19) / 0.0243 (1.14) |
| long s1 | stageA_ref | 0.2153 (0.78) / 0.2190 (0.79) / 0.2164 (0.78) | 0.0834 (0.82) / 0.0852 (0.84) / 0.0838 (0.82) |
| long s1 | own_v1_h1e1 | 0.0018 (0.01) / 0.0018 (0.01) / 0.0013 (0.00) | 0.0016 (0.02) / 0.0024 (0.02) / 0.0018 (0.02) |
| long s1 | own_v2_c1e1 | 0.2528 (0.91) / 0.2544 (0.92) / 0.2547 (0.92) | 0.1116 (1.10) / 0.1136 (1.12) / 0.1127 (1.11) |
| long s1 | own_v3_c1 | 0.2538 (0.92) / 0.2564 (0.93) / 0.2566 (0.93) | 0.0985 (0.97) / 0.1010 (0.99) / 0.1014 (1.00) |

- **The secondary criterion on long s1** (mismatched loss ≥ C / 2 = 0.0508): met by the reference and variants 2 and 3,
  3 of 3 each; variant 1 0 of 3. Long s0 is reported, not read.
- **Variant 2's mismatched loss is above its reference,** 1.10–1.12 C on long s1 and 1.80–1.86 C on long s0. It is
  also above the stage A reference cell's loss on both walkers. Variant 3 is 0.97–1.00 C on long s1 and 1.14–1.20 C on
  long s0. This is reported: C is the loss from (empty, A) to (A, A), a reference from fixed hints, not a bound on what
  exchanging the favorite distributions can lose.

**Reported, not read:**
- **The flips:** the change in the favorite's mass on A, flipped − normal, matched / mismatched. Flipping both equals
  the other type's output in every seed of every cell.

  | walker | head set | normal | key-only flip | value-only flip |
  |---|---|---|---|---|
  | long s0 | stageA_ref | 0.867–0.901 / 0.254–0.291 | −0.0001 to +0.0002 / 0.0000 to +0.0001 | −0.635 to −0.605 / +0.606 to +0.636 |
  | long s0 | own_v1_h1e1 | 0.242–0.259 / 0.235–0.251 | −0.0059 to −0.0047 / +0.0026 to +0.0039 | −0.0078 to −0.0045 / +0.0020 to +0.0062 |
  | long s0 | own_v2_c1e1 | 0.926–0.930 / 0.016–0.049 | −0.891 to −0.810 / +0.338 to +0.411 | −0.539 to −0.503 / +0.023 to +0.067 |
  | long s0 | own_v3_c1 | 0.951–0.960 / 0.051–0.077 | −0.909 to −0.874 / +0.874 to +0.909 | – |
  | long s1 | stageA_ref | 0.879–0.918 / 0.071–0.113 | −0.0003 to 0.0000 / 0.0000 to +0.0001 | −0.821 to −0.805 / +0.805 to +0.821 |
  | long s1 | own_v1_h1e1 | 0.263–0.284 / 0.246–0.268 | −0.0040 to −0.0024 / +0.0023 to +0.0032 | −0.0152 to −0.0132 / +0.0124 to +0.0147 |
  | long s1 | own_v2_c1e1 | 0.944–0.960 / 0.011–0.017 | −0.933 to −0.910 / +0.451 to +0.479 | −0.479 to −0.467 / +0.012 to +0.018 |
  | long s1 | own_v3_c1 | 0.953–0.969 / 0.015–0.019 | −0.950 to −0.938 / +0.938 to +0.950 | – |

- **The coin split at H** (where the coin fires under (empty, A₁) / where it doesn't):

  | walker | head set | mass on A, matched failures | matched retry success |
  |---|---|---|---|
  | long s0 | stageA_ref | 0.867–0.903 / 0.867–0.899 | 0.896–0.911 / 0.957–0.965 |
  | long s0 | own_v1_h1e1 | 0.206–0.215 / 0.269–0.291 | 0.502–0.510 / 0.869–0.881 |
  | long s0 | own_v2_c1e1 | 0.923–0.932 / 0.928 | 0.918–0.926 / 0.955–0.964 |
  | long s0 | own_v3_c1 | 0.950–0.960 / 0.952–0.960 | 0.928–0.941 / 0.958–0.966 |
  | long s1 | stageA_ref | 0.883–0.916 / 0.874–0.920 | 0.904–0.923 / 0.964–0.967 |
  | long s1 | own_v1_h1e1 | 0.236–0.259 / 0.296–0.319 | 0.507–0.520 / 0.871–0.885 |
  | long s1 | own_v2_c1e1 | 0.947–0.959 / 0.940–0.962 | 0.944–0.949 / 0.971–0.981 |
  | long s1 | own_v3_c1 | 0.952–0.971 / 0.955–0.968 | 0.949–0.954 / 0.963–0.972 |

- **Learned the match** (as in step 5's tables): 3 of 3 in every cell on both walkers except variant 1 on long s1, in
  1 of 3 (r2). Step 6's own cell had the same counts.
- **The favorite's attention.** The five entries are null, h₁, h₂, h₃ and the outcome. "The head on h₁" is the head
  with more attention on entry 1 overall; the other is "the other head":
  - **The reference:** the head on h₁ puts 1.00 on h₁ on both kinds. The other head is on h₂ + h₃ (1.00) on long s0
    and on h₁ (1.00) on long s1, also on both kinds.
  - **Variant 1:** both heads are on h₁ on both kinds, 0.92–1.00.
  - **Variant 2:** on matched failures both heads are on h₁, 0.64–0.98. On mismatched failures h₁ gets 0.07–0.53; the
    rest goes to the outcome entry (up to 0.88) or to null (up to 0.68).
  - **Variant 3:** on matched failures h₁ gets 0.76–0.99. On mismatched failures it gets 0.03–0.34; the outcome entry
    gets up to 0.93 and null up to 0.52.
  - **The disfavorite, in every cell:** on mismatched failures its head on h₁ puts 0.85–0.96 there. On matched
    failures that head goes mostly to null in the reference and in variants 2 and 3 (0.53–0.92). In variant 1 it goes
    to h₂ + h₃ on long s0 (0.96–0.97) and is split between null and h₂ + h₃ on long s1. The other head is mostly on
    h₂ + h₃ (0.82–0.98).
- **The staged probes** (score trees, matched / mismatched, ranges over the three seeds):

  | walker | head set | favorite: A at S4n | favorite: the match probe at S4 | disfavorite: A₁ at S4n |
  |---|---|---|---|---|
  | long s0 | stageA_ref | 0.999–1.000 / 0.989–0.995 | 0.929–0.942 | 0.979–0.984 / 0.949–0.957 |
  | long s0 | own_v1_h1e1 | 0.617–0.635 / 0.611–0.627 | 0.559–0.564 | 0.979–0.982 / 0.505–0.560 |
  | long s0 | own_v2_c1e1 | 0.995–0.996 / 0.269–0.460 | 0.942–0.966 | 0.972–0.981 / 0.235–0.279 |
  | long s0 | own_v3_c1 | 0.998–1.000 / 0.468–0.523 | 0.956–0.978 | 0.984–0.990 / 0.420–0.438 |
  | long s1 | stageA_ref | 1.000 / 0.995 | 0.972–0.978 | 0.981–0.989 / 0.966–0.970 |
  | long s1 | own_v1_h1e1 | 0.629–0.643 / 0.625–0.635 | 0.585–0.586 | 0.953–0.983 / 0.368–0.649 |
  | long s1 | own_v2_c1e1 | 0.997–0.999 / 0.268–0.328 | 0.976–0.983 | 0.982–0.989 / 0.239–0.318 |
  | long s1 | own_v3_c1 | 0.999–1.000 / 0.378–0.445 | 0.983–0.990 | 0.989–0.992 / 0.483–0.497 |

  - **A from the first key entry:** 0.685 on long s0 and 0.655 on long s1 in the own cells, 1.000 in the reference.
  - **A from h₂:** 1.000 in every cell.

## Hintable walker, step 8: does the feedback head need the committed action? (V3 meets the primary criterion on both walkers, V1 and V4 on neither; predictions 3 and 4 met, 1, 2 and 5 missed, 1 by a difference between devices; long s0 stays near V1, long s1 partial recovery)

The reference is `docs/Deliberation_and_commitment_V4.md` (draft 2, 1 January 2027). Code: `hint_raw.py`, which runs
step 7's training (`hint_value.train`) over three cells. This section records the design, the evaluation, the
permutation procedure, the criterion, the predictions and the readings, before any result.

**The question** (draft 2). Step 7 showed that the feedback head can use the observed type through the attention key
alone. The question now is whether removing the type from the value is enough for the head to recover the chosen
branch from the walker's deliberation. The test applies only to greedy first walks, where the state fixes the action
through an argmax.

**The head sets.** Three per job, all with independent merges, the oracle requirement, the main arm, J_new at H = 0.99.
The keys are step 7's own keys in every cell: (h₁ + e₁, h₂, h₃), e₁ = rms(h₁) unit(E_A(type)). Only the first value
differs:

| Cell | Path | Values | Draft 2 |
|---|---|---|---|
| `own_v1_h1e1` (V1) | tensor (the original head) | the keys: h₁ + e₁, h₂, h₃ | step 7's variant 1 |
| `own_v3_c1` (V3) | `KV` | c₁, h₂, h₃ | step 7's variant 3 |
| `own_v4_h1` (V4) | `KV` | h₁ (raw), h₂, h₃ | new: the deliberative state without the type |

**V4 − V1** measures the gain from removing the type from the deliberative value. **V3 − V4** measures the remaining
advantage of supplying the action explicitly. V4's h₁ is the own record's, as stored in `own.pt`. c₁ is step 7's
stored handoff (`own_handoff.pt`), reused and not recomputed: training loads it through `load_handoff`, which refuses
a handoff whose checks weren't exact or whose gate failed. Step 7's variant 2 is shown beside the results for context,
from step 7's result.json; it is not trained again.

Everything else is step 7's:
- the own record, the pool, the score and check trees;
- the batches (`PoolStream(seed, head seed)`) and the initialization (per cell, `torch.manual_seed(head seed)`, then
  W_f scaled on the step-0 batch with the cell's own input), so V4 starts from V1's initial weights except W_f;
- 10,000 steps of 128, AdamW at lr 1e-3, warmup 200, weight decay 0.1, betas (0.9, 0.95), the clip at 1.0; the checks
  at step 100 and every 500, the probes every 2,000; resume from the checkpoint.

**How V4 enters the code,** with step 7's cells unchanged:
- `hint_value.py` threads a `cells` argument, defaulting to step 7's four, through `cell_features`, `initialize` and
  `train`. `cell_features` builds V4's values only when V4 is asked for. `SPLIT` and `VALUE_TYPED` have an entry for
  V4 (a `KV`, values untyped).
- Without a stage A cell, `train` takes the visited mask from the first cell (the same tensor in every cell) and the
  identity checks from the stage A features directly. An optional `extra` hook runs on the final weights before
  result.json is written; without it, nothing changes.
- `hint_raw.py`: the configuration (`step7_fmt`, the run names), the permutations through the hook, the paired
  differences, the criterion, the predictions, the readings and the report.

**The one-time check of the old code against the new.** Before the change, a tiny four-cell step-7 run (the tests'
oracle walker, on CPU) was trained with the committed code (`hint_value.py` as of `2fb4a49`). It was trained twice, and
the two runs were identical. After the change, the same run with the new code was compared with it: **result.json
(apart from the run name), every weight of the four cells and config.json are equal, bit for bit.**

**Reproducing step 7.** V1 and V3 can reproduce step 7's cells bit for bit on the same device with three head sets
instead of four. Each cell is reseeded before its initialization; V3's W_f scale depends only on its own step-0 input;
the batches don't depend on the cells; each cell has its own optimizer and loss; training draws on no global RNG. Step
7 reproduced step 6 this way with 4 head sets instead of 14. The tests train V1 and V3 in three head sets and in
step 7's four on the same pool: the weights, the scores, the flips, the coin splits and the classes are equal. Step
7's devices: an A100 80GB PCIe for s0 r0 and s1 r0, an H100 NVL for s0 r1, s0 r2 and s1 r2, an L40S for s1 r1.

**Training.** One job per walker and replicate, six in all (`blrR_s{s}_r{r}`); the head seed is s + 100 r. Any GPU
(`${PART:-l40s}`), each job's device recorded.

**The evaluation,** on each run's final weights and the score trees' visited trees, every cell:
- **Step 5's scores at H** (greedy reported) and **step 5's swap test** (raw, and as fractions of G and C), on every
  seed of every cell.
- **The paired differences** per seed, in expected overall at H: V4 − V1 and V3 − V4.
- **The key-only flip** in every cell: the change in the favorite's mass on A when the observed type is flipped in the
  keys alone. The value-only flip exists only where the value carries the type, in V1.
- **The favorite's mass on A** on matched and on mismatched failures.
- **The coin split** of the favorite's mass on A on matched failures and of the matched retry success, where the coin
  fires under (empty, A₁) at H and where it doesn't.
- **The value permutations** on V3 and V4 (below).

**The permutation procedure** (reported, not read):
1. **What is permuted:** one value entry at a time, first entry 1 (c₁ in V3, h₁ in V4), then entry 2 (h₂). The keys
   and the outcome flag stay the tree's own.
2. **Across which failures:** all the score trees' visited trees, gathered across the evaluation batches and permuted
   as one set. V3's and V4's values carry no type, so the same permutation applies in all four conditions.
3. **The permutation:** a derangement, so no tree keeps its own value: a random order σ, each tree in it taking the
   next tree's value, cyclically.
4. **Seeds and draws:** 5 draws, each from a CPU generator seeded 8000 + 100 · entry + draw. V3 and V4 get the same
   permutations, and so do the three replicates of a walker, whose score trees are identical.
5. **Reported per cell and entry:** the drop in the favorite's mass on A (normal − permuted) on matched failures, as
   draft 2 compares, and on mismatched failures; on matched failures, the drop where the coin fires and where it
   doesn't; the mean over the draws with its min and max; the share of trees whose donor has the same A.
6. **The check:** the identity permutation, through the same gather, scatter and rebuilt `KV`, gives the favorite's
   log-probabilities bit for bit in every batch and condition. If it doesn't, the job writes no result.

**The check, the primary criterion and conditioning** (draft 2, verbatim):
- **A check.** V1 and V3 reproduce Step 7's cells: bit for bit where the device matches Step 7's, within 0.005 in
  expected success otherwise.
- **Primary.** On each walker, at least two of three seeds must each reach 70% expected two-attempt success and lose
  at least G/2 on matched retries when the favorite is disabled. G is the gain from favoring A while avoiding A₁. The
  thresholds are 10.64 and 13.82 percentage points on s0 and s1.
- **Conditioning.** Run the favorite swap on every seed. For the same failed walk and observed type, exchange the full
  favorite distributions between matching and mismatching requirements. Keep each avoid distribution fixed. On s1,
  swapping must reduce the probability of reaching either B leaf on mismatches by at least 5.08 points in at least two
  of three seeds. Report s0 separately.

**Reported, as in Step 7** (draft 2, verbatim), to tell apart the ways V4 can fail. Variant 1 showed that an
unreliable value can stop the favorite from conditioning at all. So a weak V4 could fail at reading A from the value,
or at learning the key route.
- **The key-only flip** in every cell: the change in the favorite's mass on A when the observed type is flipped in the
  keys alone.
- **The favorite's mass on A** on matched and on mismatched failures.
- **Close calls:** the favorite's mass on A and the matched retry success, split by whether the coin fires under
  (empty, A₁).
- **Where the head reads A,** on every seed of V4 and V3. At evaluation, permute one value at a time across the
  matched failures, holding the keys fixed: first the first decision's value, then h₂'s. Compare the drops in the
  favorite's mass on A. The head could read A from h₁ or switch to h₂, where A is already recoverable.

**Predictions before training** (draft 2, verbatim). The Step 6 probe recovered A from raw h₁, in the setting V4's
value is read in, on 88–91% of trees. Its error rate was about 21% where the coin fires and below 1% elsewhere.
1. **A check.** V1 and V3 reproduce Step 7, as above.
2. **Partial recovery.** On each walker, at least two of three seeds show both a gain of at least 3 points over V1 and
   a gap of at least 2 points below V3 in expected two-attempt success, in the same seed.
3. **Long s1.** V4 misses the primary criterion on long s1. Close calls are more common there (the coin fires on 56% of
   score trees, against 43% on long s0), and the probe reads lower (0.877 against 0.909). No prediction on long s0.
4. **Close calls.** On both walkers, averaged over seeds, V3's advantage over V4 in the favorite's mass on A on
   matched failures is larger where the coin fires than where it doesn't, by at least 0.05.
5. **Conditioning.** V4 meets the secondary criterion on long s1, with low to moderate confidence. The swap loss
   roughly tracks how much more mass the favorite puts on A on matched failures than on mismatched ones. That gap was
   about zero for V1, whose favorite was the same on both kinds, and about 0.94 for V3, whose loss was about C. A V4
   that recovers partially and conditions through the key should lose more than C/2.

The draft's numbers against the records: G/2 is 0.1064 and 0.1382 and C/2 is 0.0508 on long s1 (step 7's score
trees); the coin fires on 1,107 of 1,988 and 848 of 1,990 score trees; 88–91% is step 6's pool fit in the setting "raw,
stage A emb." on the own h₁ (0.9089 and 0.8774), with errors 0.208 / 0.004 and 0.217 / 0.005; V3's mismatched swap loss
was 0.97–1.00 C on long s1 and its gap between the two kinds' mass on A about 0.94 there.

**Readings, fixed now** (draft 2, verbatim). Per walker:

| Result | Reading |
|---|---|
| **V4 approaches V3:** V3 − V4 below 1 point in at least two of three seeds | For greedy walks, the type in the value was the whole problem. The deliberative state names the chosen branch well enough, and the explicit handoff is redundant here. The value permutations say whether the head reads A from h₁ or from h₂. |
| **V4 stays near V1:** V4 − V1 below 3 points in at least two of three seeds | Removing the type is not enough, and the committed action is needed. The key-only flip says whether the key route was learned. |
| **Otherwise: partial recovery** | Both the type in the value and the deliberation cost something. The committed action supplies the rest. |

Any other pattern is recorded and examined before it is read.

**Decisions settled with the plan's approval:**
1. **The readings are signed as written.** V4 above V3 counts as "approaches V3", and V4 below V1 as "stays near V1".
   If both hold on a walker, it is "any other pattern": recorded and examined before it is read.
2. **Thresholds:** every threshold in points is in expected overall at H (one point = 0.01); "at least" is inclusive
   and "below" is strict. Prediction 4's 0.05 is in mass on A: on each walker, the mean over the three seeds of
   (V3 − V4 where the coin fires) − (V3 − V4 where it doesn't).
3. **The permutations as above,** with the drops also split by the coin (reported, not read).
4. **V1 is not permuted,** as in the draft: its value carries the type, so permuting it would also move the type.
5. **The reproduction is against step 7's `blrV` runs only.**

Also settled in the plan: the primary criterion is step 7's (`hint_value.meets`) and the secondary step 7's
(`hint_value.swap_meets`), read on long s1; prediction 3 is met when V4 meets the primary criterion in fewer than two
of three seeds on long s1; prediction 5 when it meets the secondary there.

**Commands.** No bench. Step 7 ran at 197 ms per step on an A100 80GB with four head sets and step 6 at 314 ms with 14:
about 12 ms per head set, so about 185 ms per step with three. Estimated time per job: about 31–33 minutes on an A100
80GB, 24 on an H100 NVL, 28 on an L40S, perhaps 35 on an A100-40GB; the permutations add seconds.

```bash
for s in 0 1; do
    for r in 0 1 2; do
        sbatch -p "${PART:-l40s}" -J extrap_blrR_s${s}_r${r} --time=01:30:00 slurm/extrap.sbatch hint_raw \
            --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
            --pool checkpoints/extrap/blrSpool_s$s --seed $s --replicate $r --run_name blrR_s${s}_r${r}
    done
done
# after the fetch (CPU): the runs, the permutations, the criteria, the reproduction, predictions 1-5, the readings
python -m looped_lm.extrap.hint_raw --report checkpoints/extrap/blrR_s?_r?
```

### Result (V3 meets the primary criterion on both walkers, V1 and V4 on neither; predictions 3 and 4 met, 1, 2 and 5 missed, 1 by a difference between devices; the readings: long s0 stays near V1, long s1 partial recovery)

Six jobs (79646–79651), 23–37 minutes each, the median step 130–219 ms. Output of `hint_raw --report`, as produced;
the tables below are from the six result.json files.

**Devices:**
- The pool, the own record and the handoff were computed on L40S.
- Training:

  | job | device | step 7's job ran on |
  |---|---|---|
  | `blrR_s0_r0` | L40S | A100 80GB PCIe |
  | `blrR_s0_r1` | A100-PCIE-40GB | H100 NVL |
  | `blrR_s0_r2` | H100 NVL | H100 NVL |
  | `blrR_s1_r0` | H100 NVL | A100 80GB PCIe |
  | `blrR_s1_r1` | L40S | L40S |
  | `blrR_s1_r2` | A100-PCIE-40GB | H100 NVL |

**The score trees** are step 7's: at H, G +0.2128 and C +0.0214 on long s0, G +0.2764 and C +0.1016 on long s1.

**At H** (per seed, r0 / r1 / r2; G / 2 is 0.106 on long s0 and 0.138 on long s1):

| walker | head set | expected overall | drop on matched retries | meets | retries match / mismatch (range) | greedy expected overall | clipped |
|---|---|---|---|---|---|---|---|
| long s0 | V1 `own_v1_h1e1` | 0.648 / 0.646 / 0.641 | −0.031 / −0.032 / −0.041 | no / no / no | 0.708–0.725 / 0.427–0.440 | 0.664–0.672 | 0.94–0.95 |
| long s0 | V3 `own_v3_c1` | 0.727 / 0.728 / 0.728 | 0.194 / 0.193 / 0.196 | yes / yes / yes | 0.946–0.950 / 0.481–0.486 | 0.729–0.731 | 0.83–0.84 |
| long s0 | V4 `own_v4_h1` | 0.656 / 0.655 / 0.657 | −0.016 / −0.015 / −0.015 | no / no / no | 0.737–0.745 / 0.443–0.444 | 0.675–0.676 | 0.87 |
| long s1 | V1 `own_v1_h1e1` | 0.569 / 0.574 / 0.620 | −0.014 / −0.016 / −0.011 | no / no / no | 0.673–0.686 / 0.301–0.409 | 0.589–0.648 | 0.89–0.90 |
| long s1 | V3 `own_v3_c1` | 0.728 / 0.729 / 0.729 | 0.259 / 0.261 / 0.264 | yes / yes / yes | 0.960–0.967 / 0.483–0.485 | 0.731 | 0.74–0.76 |
| long s1 | V4 `own_v4_h1` | 0.659 / 0.658 / 0.647 | 0.035 / 0.036 / 0.005 | no / no / no | 0.693–0.733 / 0.453–0.461 | 0.675–0.676 | 0.81–0.82 |

**The primary criterion:** V3 meets it in 3 of 3 seeds on both walkers; V1 and V4 in 0 of 3 on both. No seed is
within 0.004 of a line.

**The secondary criterion on long s1** (mismatched swap loss ≥ C / 2 = 0.0508): V3 meets it in 3 of 3 (0.1007,
0.1010, 0.1000); V4 in 1 of 3 (0.0501, 0.0538, 0.0159: r0 misses the line by 0.0007); V1 in 0 of 3. Long s0 is
reported, not read: V3 3 of 3, V1 and V4 0 of 3.

**The paired differences** (expected overall at H; step 7's V2 for context):

| walker | seed | V4 − V1 | V3 − V4 | step 7's V2 |
|---|---|---|---|---|
| long s0 | r0 | +0.0076 | +0.0713 | 0.7097 |
| long s0 | r1 | +0.0093 | +0.0728 | 0.7096 |
| long s0 | r2 | +0.0160 | +0.0710 | 0.7093 |
| long s1 | r0 | +0.0897 | +0.0696 | 0.7147 |
| long s1 | r1 | +0.0840 | +0.0703 | 0.7146 |
| long s1 | r2 | +0.0270 | +0.0826 | 0.7148 |

**The predictions:**
1. **V1 and V3 reproduce step 7: missed.** Flagged:
   - **The miss.** V1 on long s1 r0 differs from step 7 by −0.00643, on an H100 NVL where step 7's job ran on an A100
     80GB PCIe. V3 in the same job: +0.00089.
   - **Where the device matched** (s0 r2 on the H100 NVL, s1 r1 on the L40S), V1 and V3 equal step 7's bit for bit. So
     the code reproduces step 7, and the miss is between devices. The other checks hold, within 0.0021 (V1 −0.00089,
     −0.00104, +0.00024; V3 −0.00058, +0.00207, +0.00188).
   - **A computed check.** With step 7's V1 value for s1 r0 (0.5755, against 0.5691 here), V4 − V1 there is +0.0833
     instead of +0.0897. Prediction 2 still counts 2 of 3 seeds on long s1 (and 0 of 3 on long s0), so it is still
     missed; the long s1 reading is still partial recovery (V4 − V1 below 3 points in 1 of 3 seeds, V3 − V4 at least
     +0.070 in all three). V1's primary verdict is unchanged (0.576 is below 0.70). No verdict changes.
   - **A note for later steps, not applied here.** The 0.005 tolerance was calibrated on stage A cells that learned.
     V1 on long s1 is a failing cell whose replicates already spread by 0.046 (0.574–0.620 in step 7), so device
     differences can grow larger there.
2. **Partial recovery on each walker: missed.** The seeds with V4 − V1 ≥ 0.03 and V3 − V4 ≥ 0.02: long s0 0 of 3 (V4
   − V1 +0.008 to +0.016); long s1 2 of 3 (r0 and r1; r2's V4 − V1 is +0.027).
3. **V4 misses the primary criterion on long s1: met** (0 of 3 seeds meet it).
4. **Close calls: met.** (V3 − V4 where the coin fires) − (V3 − V4 where it doesn't), in the mass on A on matched
   failures: long s0 0.150, 0.142, 0.132 (mean 0.142); long s1 0.205, 0.206, 0.133 (mean 0.181).
5. **V4 meets the secondary criterion on long s1: missed** (1 of 3).

**The readings** (draft 2, verbatim):
- **Long s0: V4 stays near V1** (V4 − V1 below 3 points in 3 of 3 seeds; V3 − V4 +0.071 to +0.073): "Removing the
  type is not enough, and the committed action is needed. The key-only flip says whether the key route was learned."
- **Long s1: otherwise, partial recovery** (V4 − V1 below 3 points in 1 of 3; V3 − V4 below 1 point in none): "Both the
  type in the value and the deliberation cost something. The committed action supplies the rest."

**The swap test** (raw loss, then as a fraction of its reference: G for matched, C for mismatched; r0 / r1 / r2):

| walker | head set | matched loss (fraction of G) | mismatched loss (fraction of C) |
|---|---|---|---|
| long s0 | V1 | 0.0000 (0.00) / −0.0008 (−0.00) / −0.0005 (−0.00) | 0.0002 (0.01) / 0.0002 (0.01) / −0.0001 (−0.00) |
| long s0 | V3 | 0.1826 (0.86) / 0.1833 (0.86) / 0.1858 (0.87) | 0.0249 (1.17) / 0.0222 (1.04) / 0.0243 (1.14) |
| long s0 | V4 | −0.0009 (−0.00) / −0.0001 (−0.00) / −0.0007 (−0.00) | 0.0000 (−0.00) / 0.0004 (0.02) / −0.0001 (−0.00) |
| long s1 | V1 | 0.0010 (0.00) / 0.0018 (0.01) / 0.0014 (0.01) | 0.0014 (0.01) / 0.0024 (0.02) / 0.0017 (0.02) |
| long s1 | V3 | 0.2543 (0.92) / 0.2564 (0.93) / 0.2514 (0.91) | 0.1007 (0.99) / 0.1010 (0.99) / 0.1000 (0.98) |
| long s1 | V4 | 0.0500 (0.18) / 0.0534 (0.19) / 0.0118 (0.04) | 0.0501 (0.49) / 0.0538 (0.53) / 0.0159 (0.16) |

**Reported, not read:**
- **Learned the match:** 3 of 3 in every cell on both walkers, except V1 on long s1 in 1 of 3 (r2), as in step 7.
- **The flips:** the change in the favorite's mass on A, flipped − normal, matched / mismatched, r0 / r1 / r2.
  Flipping both equals the other type's output in every seed of every cell.

  | walker | head set | normal | key-only flip | value-only flip |
  |---|---|---|---|---|
  | long s0 | V1 | 0.258 / 0.247, 0.257 / 0.247, 0.242 / 0.235 | −0.0063 / +0.0039, −0.0067 / +0.0048, −0.0047 / +0.0026 | −0.0072 / +0.0048, −0.0051 / +0.0031, −0.0045 / +0.0024 |
  | long s0 | V3 | 0.944 / 0.055, 0.935 / 0.045, 0.960 / 0.051 | −0.889 / +0.889, −0.890 / +0.890, −0.909 / +0.909 | – |
  | long s0 | V4 | 0.420 / 0.410, 0.415 / 0.401, 0.414 / 0.404 | −0.0103 / +0.0103, −0.0131 / +0.0131, −0.0100 / +0.0100 | – |
  | long s1 | V1 | 0.288 / 0.271, 0.284 / 0.266, 0.261 / 0.244 | −0.0042 / +0.0040, −0.0033 / +0.0029, −0.0033 / +0.0028 | −0.0124 / +0.0122, −0.0152 / +0.0147, −0.0138 / +0.0133 |
  | long s1 | V3 | 0.958 / 0.020, 0.966 / 0.018, 0.976 / 0.043 | −0.938 / +0.938, −0.948 / +0.948, −0.933 / +0.933 | – |
  | long s1 | V4 | 0.535 / 0.125, 0.546 / 0.125, 0.367 / 0.233 | −0.409 / +0.409, −0.422 / +0.422, −0.135 / +0.135 | – |

- **The coin split at H** (where the coin fires under (empty, A₁) / where it doesn't; ranges over the seeds):

  | walker | head set | mass on A, matched failures | matched retry success |
  |---|---|---|---|
  | long s0 | V1 | 0.206–0.220 / 0.269–0.292 | 0.502–0.511 / 0.861–0.885 |
  | long s0 | V3 | 0.938–0.960 / 0.934–0.959 | 0.931–0.934 / 0.957–0.964 |
  | long s0 | V4 | 0.334–0.338 / 0.470–0.484 | 0.545–0.555 / 0.880–0.886 |
  | long s1 | V1 | 0.234–0.259 / 0.295–0.326 | 0.508–0.522 / 0.881–0.892 |
  | long s1 | V3 | 0.957–0.977 / 0.959–0.975 | 0.951–0.962 / 0.967–0.973 |
  | long s1 | V4 | 0.309–0.453 / 0.440–0.664 | 0.536–0.594 / 0.892–0.908 |

- **The value permutations** (the drop in the favorite's mass on A, normal − permuted, mean over the 5 draws;
  matched / mismatched; on matched failures where the coin fires / where it doesn't; r0 / r1 / r2):

  | walker | head set | entry | drop: matched / mismatched | drop on matched: fires / not |
  |---|---|---|---|---|
  | long s0 | V3 | 1 (c₁) | 0.943 / 0.054, 0.935 / 0.044, 0.959 / 0.050 | 0.943 / 0.942, 0.937 / 0.932, 0.960 / 0.958 |
  | long s0 | V4 | 1 (h₁) | 0.419 / 0.409, 0.414 / 0.401, 0.413 / 0.403 | 0.333 / 0.483, 0.335 / 0.472, 0.338 / 0.469 |
  | long s1 | V3 | 1 (c₁) | 0.957 / 0.020, 0.965 / 0.017, 0.976 / 0.043 | 0.956 / 0.959, 0.963 / 0.968, 0.977 / 0.975 |
  | long s1 | V4 | 1 (h₁) | 0.534 / 0.125, 0.546 / 0.124, 0.367 / 0.232 | 0.442 / 0.649, 0.452 / 0.664, 0.309 / 0.440 |

  - **Entry 1** removes nearly all of the favorite's mass on A in both cells: the permuted mass is at most 0.0025 on
    matched failures, at most 0.0018 on mismatched, in every draw.
  - **Entry 2 (h₂):** every draw's drop lies between −0.0016 and +0.0010, in both cells, on both walkers, in every
    group.
  - **The draws** agree within 0.004 for every entry-1 drop.
  - **The share of donors with the same A:** 0.0009 (entry 1) and 0.0003 (h₂) on long s0, 0.0005 and 0.0010 on long s1.
  - **The identity check** reproduces the normal output bit for bit in every cell, entry and seed.

### Where V4 gained on long s1

*Post hoc analysis of step 8, 1 January 2027.* The [paired scores](https://github.com/DavideRossi/TinyRecursiveModels/blob/98a7293fc83114392515ab85df19a41a6a7302c7/looped_lm/extrap/README.md#L10336-L10363)
show a larger improvement over V1 on long s1 than on long s0. V4 itself reached almost the same mean
on both walkers, 65.6% on s0 and 65.5% on s1. **Most of the gain on long s1 came from switching away
from the wrong branch.**

For a valid first walk, one quarter of cases succeed immediately, one quarter fail with the right type
and half fail with the wrong type. Let M and U be the matched and mismatched retry success rates. U
already includes the one-half chance of finding the working product after switching to B. The
[per-tree score](https://github.com/DavideRossi/TinyRecursiveModels/blob/c523dd0116317cdc900358544582207a02eb4922/looped_lm/extrap/hint_pilot.py#L423-L433) is therefore (1 + M + 2U) / 4.
[Invalid first walks](https://github.com/DavideRossi/TinyRecursiveModels/blob/c523dd0116317cdc900358544582207a02eb4922/looped_lm/extrap/hint_learned.py#L1202-L1217) count as zero and are identical across variants.

- The three paired V4 − V1 gains on long s1 average **6.69 percentage points**.
- Across seeds, M ranged from 0.673 to 0.686 for V1 and 0.693 to 0.733 for V4. Even pairing the highest
  V4 rate with the lowest V1 rate gives (0.733 − 0.673) / 4 = 0.015, or about **1.5 points** overall.
- Allowing for rounding, the matched contribution is below 1.53 points. Thus **more than three quarters**
  of the overall gain came from mismatches. Both hints can affect those retries, so this calculation
  leaves each slot's share of the gain open.

**V3 gained most on the other case, keeping the right branch.** On long s1, matched retry success rose
from 69.3–73.3% in V4 to 96.0–96.7% in V3. When the favorite was disabled, matched retry success fell
by 2.5 points on average in V4 and 26.1 in V3. Even in the two V4 runs where the key flip moved the
favorite's probability on A by over 40 points, the favorite added only 3.5 and 3.6 points. The
[comparison across walkers](../../docs/Hintable_walker_results.md#what-v4-recovered) separates the
response to the observation from the ability to name the branch reliably.

## Hintable walker, step 9: can the walker revise a choice using a retained requirement? (V3 pays more for replacing the oracle on both walkers; V3·C1 conditions on the requirement but is useful on neither; predictions 1, 3 and 5 met, 2 and 4 missed)

The reference is `docs/Retained_requirement_proposal.md` (draft 2, 1 January 2027). Code: `hint_retained.py`, which
runs step 7's training (`hint_value.train`) over four cells. This section records the design, the scores, the cost
split, both diagnostics, the flips, the predictions and the parity table, before any result. The passages marked
"draft 2, verbatim" are the draft's text; only its reference-style links are written inline and its headings as bold
labels.

**The question** (draft 2, verbatim).

After X → A → A₁ fails, the head must decide whether to keep A and avoid A₁, or avoid A and switch branches. [V3](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L10316-L10363) passed on both walkers with an oracle supplying the required type. **Does replacing the oracle with C1's learned memory cost V3 more than it costs the stage A reconstruction?**

We will also check whether the favorite still helps and responds to the requirement. Two records can incur the same cost while supporting very different retry behavior.

**Four conditions in six jobs** (draft 2, verbatim).

| Failed walk's record | Oracle requirement | Retained requirement |
|---|---|---|
| Stage A reconstruction | A·O | A·C1 |
| Walker's own record, V3 | V3·O | **V3·C1** |

Only V3·C1 is new. The [oracle](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L5873-L5881) adds the required type's embedding directly to the outer state. C1 uses a separate stage A walk. The experiment adds the required type to a visited step and C1's frozen merge produces the retained state $o'$. Both records still receive A's observed type after commitment.

In V3 the first key uses the decision state plus the observation, $h_1+e_1$. Its value is the actual handoff $c_1$. Later entries stay unchanged. [Earlier flips](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L10090-L10103) showed that the stage A favorite with the oracle used the observation in the value. [Attention with C1](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L9323-L9374) suggests a similar route. We will test that directly.

Follow [step 8](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L10149-L10217). Use long s0 and s1 with three head seeds each. Train four independent head sets per job on the same trees and batches, with paired seeds and the same initialization procedure as before. Keep the walkers and C1 frozen. Keep the greedy first attempt, independent merges for the two slots, the main arm, 10,000 steps and $J_{\mathrm{new}}$ at $H=0.99$.

**The head sets.** Four per job, all with independent merges, the main arm, J_new at H = 0.99:

| Cell | Label | Record and path | o′ | Reproduces |
|---|---|---|---|---|
| `stageA_ref` | A·O | the stage A record, tensor (the original head) | the oracle's | step 6's `stageA_oracle_main_indep` |
| `stageA_ret` | A·C1 | the stage A record, tensor (the original head) | C1's | step 6's `stageA_c1_main_indep` |
| `own_v3_c1` | V3·O | the own keys (h₁ + e₁, h₂, h₃), values (c₁, h₂, h₃), `KV` | the oracle's | step 8's V3 |
| `own_v3_ret` | V3·C1 | V3·O's keys and values, the same tensors, `KV` | C1's | new |

- **C1's o′** is recomputed in every batch and every scored set, as in steps 5–8. It comes from C1's frozen merge
  (`--c1 blrC_c1_main_s{s}`) and the requirement walk, through `hint_pilot.first_merge` with variant c1. It is not
  stored in step 5's pool.
- **The pool** supplies the trees, the own record and step 7's stored handoff c₁ (`own_handoff.pt`). Training loads
  the handoff through `load_handoff`, which refuses a handoff whose checks weren't exact or whose gate failed.
- **Everything else is step 7's:**
  - the score and check trees;
  - the batches (`PoolStream(seed, head seed)`);
  - the initialization: per cell, `torch.manual_seed(head seed)`, then W_f scaled on the step-0 batch with the
    cell's own input, so A·C1 starts from A·O's weights except W_f, and V3·C1 from V3·O's;
  - 10,000 steps of 128, AdamW at lr 1e-3, warmup 200, weight decay 0.1, betas (0.9, 0.95), the clip at 1.0;
  - the checks at step 100 and every 500, the probes every 2,000; resume from the checkpoint.

**How the new cells enter the code,** with every existing cell unchanged:
- `hint_value.py`:
  - `SOURCE_OF` maps `stageA_ret` and `own_v3_ret` to C1's o′. `source(cell)` returns the oracle for every other
    cell.
  - Everything that chose o′ by the fixed oracle source now asks `source(cell)`: the initialization, the training
    loop, the checks, the probes, the final scoring and the flips (`flips` takes the source, defaulting to the
    oracle).
  - `cell_features` builds `stageA_ret` from the stage A features and `own_v3_ret` from V3·O's value tensors.
    `SPLIT` and `VALUE_TYPED` have entries for both.
  - The `extra` hook also receives a context: C1's frozen merge, the check trees' features, and the run directory.
    `hint_raw.py`'s hook accepts it and ignores it.
- `hint_retained.py`: the configuration (`step8_fmt`, `step7_fmt`, the run names), both diagnostics through the hook,
  the scores, the cost split, the criteria, the reproduction, predictions 1–5 and the report.

**The one-time check of the old code against the new.** Before the change, two tiny runs were each trained twice with
the committed code (`hint_value.py` and `hint_raw.py` as of `b42c4a5`), on the tests' oracle walker on CPU:
- a four-cell step-7 run;
- a three-cell step-8 run.

Each pair was identical. After the change, the same two runs with the new code were compared with them. For both,
**result.json (apart from the run name), every weight and config.json are equal, bit for bit.**

**Reproducing steps 6 and 8 with four head sets.** Bit-for-bit reproduction is possible on the same device:
- Each cell is reseeded before its initialization, and its W_f scale depends only on its own step-0 input.
- The batches don't depend on the cells, the frozen features are computed once per batch, and each cell has its own
  optimizer and loss. Training draws on no global RNG.
- The number of head sets already made no difference: step 7 (four head sets) matched step 6 (14) bit for bit, and
  step 8 (three) matched step 7 on the same devices.
- The tests check it directly: A·O and A·C1 equal `hint_own.train`'s two stage A cells, trained on the same pool. V3·O
  equals step 8's V3 and step 7's variant 3. A·O and V3·O trained in a two-cell job equal the four-cell job's.

Whether a job can match bit for bit depends on its device. The earlier jobs ran on:

| job | step 6 (A·O, A·C1) | step 8 (V3·O) | step 7 (V3·O, reported) | step 5 (A·O, A·C1, reported) |
|---|---|---|---|---|
| s0 r0 | A100 80GB PCIe | L40S | A100 80GB PCIe | L40S |
| s0 r1 | A100-PCIE-40GB | A100-PCIE-40GB | H100 NVL | A100-PCIE-40GB |
| s0 r2 | A100-PCIE-40GB | H100 NVL | H100 NVL | L40S |
| s1 r0 | A100-PCIE-40GB | H100 NVL | A100 80GB PCIe | L40S |
| s1 r1 | A100 80GB PCIe | L40S | L40S | A100 80GB PCIe |
| s1 r2 | A100-PCIE-40GB | A100-PCIE-40GB | H100 NVL | L40S |

- All three reference cells can match bit for bit only for s0 r1 and s1 r2, on an A100-PCIE-40GB.
- On s0 r0, an A100 80GB PCIe matches both stage A cells and, reported only, V3·O against step 7.
- For s0 r2, s1 r0 and s1 r1, no single device matches both step 6 and step 8.
- The jobs run on any GPU, so most comparisons will use the 0.005 tolerance, which is unchanged. The note recorded
  after step 8 applies: the tolerance was calibrated on stage A cells that learned. A·C1 learned in step 6, and its
  three seeds spread by 0.0041 on long s0 and 0.0014 on long s1.

**Training.** One job per walker and replicate, six in all (`blrT_s{s}_r{r}`). The head seed is s + 100 r. Any GPU
(`${PART:-l40s}`), each job's device recorded.

**The scores,** on each run's final weights and the score trees' visited trees:
- **S per cell:** expected overall at H (step 5's scores; greedy reported).
- **Per seed:** Δ_A = S_A·O − S_A·C1, Δ_V3 = S_V3·O − S_V3·C1, and D = Δ_V3 − Δ_A. The three paired values of each
  are reported, with their means per walker, computed from unrounded values.
- **The parity row** per walker, from the mean of D:
  - within ±0.01 inclusive: parity;
  - above +0.01: V3 pays more;
  - below −0.01: V3 pays less.
- **Opposing seed effects** are flagged on a walker when at least one seed's D is above +0.01 and another's is below
  −0.01.
- **Usefulness:** `hint_value.meets` per cell, in at least two of three seeds. Margins within 0.004 of either line are
  flagged (`hint_own.margins`).
- **The swap test:** `hint_value.swap_meets` in every seed of every cell, read on long s1 and reported on long s0.
- **Composition:** whether V3·C1 is useful on both walkers and passes the s1 swap test, and the long s1 seeds where it
  passes both.

**The cost split,** per record (A, V3) and seed:
- ΔM and ΔU are oracle minus C1 in `expected.match` and `expected.mismatch` at H.
- q = n_score / (n_score + n_invalid), the visited valid trees' share of the scoring denominator. It is the same for
  every cell in a job.
- The matched contribution is q·ΔM/4 and the mismatched q·ΔU/2.
- `hint_pilot.per_tree` gives ¼ + M/4 + U/2 per tree, so the two contributions add up to Δ. The check is
  |Δ − (q·ΔM/4 + q·ΔU/2)| ≤ 1e-12, because the terms are rounded separately. The largest residual is reported.

**Diagnostic 1, C1 on a single type** (no training):
- **The raw scores.** On each visited valid tree, C1's frozen readout is given only the observed type. For each of the
  four (requirement r, observed type a) pairs, it scores C1's o′ for r against the embedding of type a, before the
  softmax.
- **The threshold** is chosen in the job, from the check trees alone (1,000 per walker; their visited valid trees).
  - The candidates are the observed check-set scores.
  - The threshold is the candidate with the highest balanced accuracy, with a match predicted at or above it. Ties go
    to the smallest threshold.
  - It is written to `c1_threshold.json` in the run directory before the score trees' single-type scores are
    computed.
  - It doesn't depend on the head seed. The report checks that the three replicates of a walker agree, with equality
    expected on the same device, and gives the spread otherwise.
- **On the score trees:**
  - the ROC AUC pooled over the trees, ties counting a half;
  - the balanced accuracy at the frozen threshold, with its true positive and negative rates;
  - the scale of the scores across trees, always reported: the share of trees whose two matched scores both exceed both
    mismatched ones; the SD over trees of a tree's mean score; the median and SD of a tree's matched minus mismatched
    mean.
- **The two-candidate check** is kept: `set_checks`' readout, and how often the raw scores give the same decision.

**Diagnostic 2, the requirement swaps** (no training), in every cell, on the score trees' visited trees and all four
conditions:
- o′ is the cell's o′ for requirement r, and õ′ its o′ for 1 − r. The record, the observed type and the weights are
  the same.
- In each merge copy, the feedback and the attention come from the query input. Then o″ = s + gate(s, f)·W_f f, where
  s is the state supplied to the gate and the residual. This is `Merge.merge` with its two inputs apart.
- The four rows:
  - original: query o′, gate and residual o′;
  - query only: õ′, o′;
  - gate and residual only: o′, õ′;
  - both: õ′, õ′.
- **The checks:**
  - "Original" equals the normal output, and "both" the ordinary opposite-requirement output, bit for bit in the
    log-probabilities.
  - The gate-only row leaves the attention unchanged.
  - If any check fails, the job writes no result.
- **Reported** by the kind of the original condition (matched, mismatched):
  - the favorite's mass on A, and its change from the original in each row;
  - the attention on entry 1 for each of the four series (two merge copies, favorite and disfavorite, by two feedback
    heads), and its change in each row.
  - The h1 head of each copy is marked: the head with the larger original attention on entry 1 over all four
    conditions.

**The flips and the coin split,** as in steps 7 and 8, each cell with its own o′:
- the key-only flip in every cell, and the value-only flip in A·O and A·C1, whose values carry the type;
- the check that flipping both equals the other observed type;
- the favorite's mass on A and the matched retry success, split by whether the coin fires under (empty, A₁) at H.

**What counts as a result** (draft 2, verbatim).

**Reproduction.** Compare A·O and A·C1 with [step 6](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L8997-L9010), and V3·O with [step 8](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L10316-L10363). Expect bit-for-bit reproduction on matching devices. Otherwise allow 0.005 in expected overall success. Flag misses and check whether they change any conclusion.

**Primary comparison.** Let $S$ be expected two-attempt success at H. Within each job compute

$$
\Delta_A=S_{A,O}-S_{A,C1},\qquad
\Delta_{V3}=S_{V3,O}-S_{V3,C1},\qquad
D=\Delta_{V3}-\Delta_A.
$$

Report all three paired values of each quantity and their means separately for each walker. Use unrounded values to classify the mean of $D$. Flag opposing seed effects that cancel in the mean.

| Mean difference in C1 cost | Interpretation |
|---|---|
| Within ±1 percentage point, inclusive | Practical parity on this walker |
| Above +1 point | V3 pays more for replacing the oracle |
| Below −1 point | V3 pays less for replacing the oracle |

**Usefulness.** For each condition and walker, at least two of three seeds must each reach 70% overall and lose at least $G/2$ on matched retries when the favorite is disabled. $G$ is the gain from adding “favor A” to “avoid A₁”. The drop thresholds are 10.64 points on s0 and 13.82 on s1. Flag margins within 0.4 points of either line.

**Conditioning.** Run the [favorite swap](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/hint_stoch.py#L582-L611) in every seed. For the same failed walk and observed type, exchange the full favorite distributions between opposite requirements. Keep each avoid distribution fixed. On s1, at least two seeds must lose 5.08 points or more in the probability of reaching either B leaf on mismatches. This is half the collision cost of favoring A while avoiding it. Report s0 separately.

Report parity, usefulness and conditioning separately. To assess composition, show whether V3·C1 retains a useful favorite on both walkers and passes the s1 swap test. List the seeds that pass both checks on s1. A parity result alone leaves that question open.

**Two diagnostics without further training** (draft 2, verbatim).

*Can C1 recognize a single observed type?*

C1's [frozen readout](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/retention.py#L185-L188) chose the required type from two candidates on [99.9–100% of visited pilot trees](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L6030-L6032). A correct ranking within each tree can coexist with overlapping match and mismatch scores across trees.

Keep the two-candidate check. For each visited tree, evaluate all four requirement and observation pairs. Give the frozen readout only the observed type and retain its **raw score before softmax**. A one-candidate softmax always returns one.

Choose one threshold per walker on the check set to maximize balanced accuracy. Predict a match at or above the threshold. Freeze it before evaluation. Report the threshold, ROC AUC pooled across score trees, and balanced accuracy on that same score set. If ranking is strong but the fixed threshold performs poorly, check for variation in the scale of the scores across trees.

*Where does the head use the requirement?*

For every condition, pair the two requirements on the same failed walk with the same observed type. Let $o'$ be the original state and $\tilde{o}'$ its counterpart. Keep the record, outcome and weights fixed. Run both directions through the [feedback head](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/hint_pilot.py#L270-L298).

| Evaluation | Query input | State supplied to gate and residual |
|---|---|---|
| Original | $o'$ | $o'$ |
| Query only | $\tilde{o}'$ | $o'$ |
| Gate and residual only | $o'$ | $\tilde{o}'$ |
| Both | $\tilde{o}'$ | $\tilde{o}'$ |

Recompute attention and feedback for the selected query. Always feed the resulting feedback into the gate. The last row must reproduce the ordinary opposite-requirement output. Report changes from the original in each head's attention on entry 1 and the favorite's probability on A, separately for matches and mismatches. If the query swap alone reproduces most of the full change, the query carries much of the effect. A large response to the complementary swap points to the gate or residual. The effects can interact.

Keep the complementary observation flips with the requirement fixed. Flip the type in the key alone in all four conditions and in the value alone for stage A. Report the favorite's probability on A by failure kind, and split matched probability and retry success by whether the coin fires under (empty, A₁).

**Where the cost falls** (draft 2, verbatim).

For each record, let $\Delta M$ and $\Delta U$ be oracle minus C1 in matched and mismatched retry success. $U$ already includes the one-half chance of finding the working leaf under B. The [per-tree score](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/hint_pilot.py#L423-L433) is $(1+M+2U)/4$. To reconcile the two contributions with [overall scoring](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/hint_learned.py#L1202-L1217), multiply each by $q$, the share of visited valid trees in the scoring denominator.

$$
\Delta=q\,\Delta M/4+q\,\Delta U/2,\qquad
q=\frac{N_{\mathrm{visited}}}{N_{\mathrm{visited}}+N_{\mathrm{invalid}}}.
$$

**Predictions before training** (draft 2, verbatim).

The last column is a projection assuming **equal costs**, calculated as V3·O − A·O + A·C1 from the published per-seed scores in steps 6 and 8. Round only after averaging. The new comparison will use the controls trained in the same jobs.

| Walker | A·O | A·C1 | V3·O | V3·C1 projection |
|---|---:|---:|---:|---:|
| long s0 | 72.7% | 69.9% | 72.8% | 70.0% |
| long s1 | 72.2% | 70.3% | 72.9% | 70.9% |

1. The three reference conditions reproduce their earlier results.
2. Expect parity on both walkers, with low to moderate confidence. The clean handoff may give V3 a small advantage within that band.
3. V3·C1 passes the s1 swap test. Confidence is moderate. The earlier [independent C1 heads](https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L8366-L8403) lost 0.77–0.82 of the collision cost there.
4. V3·C1 passes the usefulness criterion on s1. Expect a borderline result on s0, with no pass or fail prediction there.
5. For V3, the matched contribution to the cost exceeds the mismatched contribution on average on each walker.

**Scope.** This tests whether learned retention and revision work together. The experiment still supplies both type embeddings. A later test could let the walker acquire the branch type after committing, then use the same operation to acquire the requirement. Sharing the merges is a separate question.

**The draft's numbers against the records:**
- The projection table matches steps 6 and 8's per-seed scores. The unrounded means per walker, in percent:

  | Walker | A·O | A·C1 | V3·O | V3·C1 projection |
  |---|---:|---:|---:|---:|
  | long s0 | 72.67 | 69.87 | 72.77 | 69.97 |
  | long s1 | 72.23 | 70.29 | 72.88 | 70.93 |

- G/2 is 0.1064 on long s0 and 0.1382 on long s1. C/2 is 0.0508 on long s1 and 0.0107 on long s0 (step 6's score
  trees).
- In step 6, A·C1 met the usefulness criterion on long s0 in one of three seeds: expected overall 0.6972, 0.7013 and
  0.6976.

**Decisions settled with the plan's approval:**
1. **C1's o′** is recomputed from `blrC_c1_main_s{s}` and the requirement walk, as in steps 5–8. It is not stored in
   step 5's pool.
2. **Diagnostic 1's threshold** is computed in the job on the check set and recorded before the score set is touched,
   with the check that the replicates agree.
3. **The threshold candidates** are the observed check-set scores; ties go to the smallest threshold.
4. **The opposing-effects flag** fires when at least one seed's D is above +0.01 and another's is below −0.01.
5. **Diagnostic 2's attention** is reported in all four series (two copies by two feedback heads), with the h1 head
   marked.
6. **Prediction 5 is signed and strict:** on each walker, the mean over seeds of V3's matched contribution must exceed
   the mean of its mismatched contribution.
7. **Reported only, outside prediction 1:** V3·O against step 7 (`blrV`), and A·O and A·C1 against step 5 (`blrS`)
   where the device matches.

Also settled:
- **If a reproduction check misses,** the miss is recorded as produced, with a computation of whether it changes any
  verdict, as in step 8.
- **Prediction 1** holds when A·O and A·C1 reproduce step 6 and V3·O reproduces step 8, in all six jobs: bit for bit
  where the device names match exactly, otherwise within 0.005 in expected overall at H.
- **Prediction 2** holds when the parity row is "parity" on both walkers.
- **Prediction 3** holds when V3·C1 meets the swap test on long s1 in at least two of three seeds.
- **Prediction 4** holds when V3·C1 meets the usefulness criterion on long s1 in at least two of three seeds. Long s0
  is reported without a prediction.
- **Thresholds:** "at least" is inclusive, "above" and "below" are strict, and the parity band is inclusive at ±0.01.

**Commands.** No bench. Step 7 trained four head sets in 29–34 minutes per job (197 ms per step on an A100 80GB, 175
on an L40S). Step 9 trains four as well, and the diagnostics add forward passes only. Estimated time per job: about 35
minutes.

```bash
for s in 0 1; do
    for r in 0 1 2; do
        sbatch -p "${PART:-l40s}" -J extrap_blrT_s${s}_r${r} --time=02:00:00 slurm/extrap.sbatch hint_retained \
            --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
            --pool checkpoints/extrap/blrSpool_s$s --seed $s --replicate $r --run_name blrT_s${s}_r${r}
    done
done
# after the fetch (CPU): the runs, both diagnostics, the scores, the cost split, the criteria, the reproduction,
# predictions 1-5
python -m looped_lm.extrap.hint_retained --report checkpoints/extrap/blrT_s?_r?
```

### Result (V3 pays more for replacing the oracle on both walkers; V3·C1 conditions on the requirement but is useful on neither walker; predictions 1, 3 and 5 met, 2 and 4 missed)

Six jobs (`blrT_s{s}_r{r}`), 25–31 minutes each from config.json to result.json, the median step 139–180 ms. This
is the output of `hint_retained --report`, as produced; the tables below are from the six result.json files. The fetch
didn't include `c1_threshold.json`; each result.json holds the same record (`single_type.threshold` and `.check`).

**Devices:**
- The pool, the own record and the handoff were computed on L40S.
- Training, with the devices of the earlier jobs each cell is compared with:

| job | device | step 6 | step 8 | step 7 | step 5 |
|---|---|---|---|---|---|
| `blrT_s0_r0` | L40S | A100 80GB PCIe | L40S | A100 80GB PCIe | L40S |
| `blrT_s0_r1` | L40S | A100-PCIE-40GB | A100-PCIE-40GB | H100 NVL | A100-PCIE-40GB |
| `blrT_s0_r2` | L40S | A100-PCIE-40GB | H100 NVL | H100 NVL | L40S |
| `blrT_s1_r0` | L40S | A100-PCIE-40GB | H100 NVL | A100 80GB PCIe | L40S |
| `blrT_s1_r1` | L40S | A100 80GB PCIe | L40S | L40S | A100 80GB PCIe |
| `blrT_s1_r2` | H100 NVL | A100-PCIE-40GB | A100-PCIE-40GB | H100 NVL | L40S |

**The reproduction.** Prediction 1 is **met**: all 18 checks hold.

| job | A·O vs step 6 | A·C1 vs step 6 | V3·O vs step 8 | V3·O vs step 7 (reported) | A·O vs step 5 (reported) | A·C1 vs step 5 (reported) |
|---|---|---|---|---|---|---|
| `blrT_s0_r0` | +0.00353 (different device): holds | +0.00428 (different device): holds | equal (same device): holds | -0.00058 (different device): holds | equal (same device): holds | equal (same device): holds |
| `blrT_s0_r1` | -0.00071 (different device): holds | -0.00129 (different device): holds | +0.00140 (different device): holds | +0.00347 (different device): holds | not compared (different device) | not compared (different device) |
| `blrT_s0_r2` | +0.00232 (different device): holds | +0.00065 (different device): holds | -0.00117 (different device): holds | -0.00117 (different device): holds | equal (same device): holds | equal (same device): holds |
| `blrT_s1_r0` | +0.00117 (different device): holds | -0.00017 (different device): holds | -0.00224 (different device): holds | -0.00135 (different device): holds | equal (same device): holds | equal (same device): holds |
| `blrT_s1_r1` | +0.00115 (different device): holds | +0.00045 (different device): holds | equal (same device): holds | equal (same device): holds | not compared (different device) | not compared (different device) |
| `blrT_s1_r2` | -0.00158 (different device): holds | -0.00346 (different device): holds | -0.00188 (different device): holds | equal (same device): holds | not compared (different device) | not compared (different device) |

- No job ran on its step 6 job's device, so no stage A comparison against step 6 is bit for bit. The largest
  difference is A·C1's +0.00428 on s0 r0.
- V3·O equals step 8 bit for bit on the two jobs that ran on step 8's device (s0 r0 and s1 r1, L40S).
- Reported only: V3·O equals step 7 bit for bit on s1 r1 (L40S) and s1 r2 (H100 NVL), and is within the tolerance
  elsewhere. A·O and A·C1 equal step 5 bit for bit on the three jobs that ran on step 5's device (s0 r0, s0 r2, s1 r0);
  the other three are not compared.
- **A flag, not a miss:** A·C1 sits at the 0.70 line, so differences within the tolerance move its per-seed verdicts.
  In step 6, A·C1 met the usefulness criterion in seeds r1 of long s0 and r0, r1, r2 of long s1. Here it meets it in r0
  and r1 of long s0 and r0 and r1 of long s1. On long s0 the count goes from 1 of 3 to 2 of 3, so A·C1 meets the
  criterion here where it didn't in step 6. No prediction depends on A·C1's usefulness.

**The primary comparison** (S: expected overall at H; Δ_A = S_A·O − S_A·C1, Δ_V3 = S_V3·O − S_V3·C1,
D = Δ_V3 − Δ_A; the means from unrounded values):

| walker | seed | A·O | A·C1 | V3·O | V3·C1 | Δ_A | Δ_V3 | D |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| long s0 | r0 | 0.7293 | 0.7015 | 0.7268 | 0.6795 | +0.0278 | +0.0474 | +0.0196 |
| long s0 | r1 | 0.7267 | 0.7000 | 0.7297 | 0.6753 | +0.0267 | +0.0544 | +0.0277 |
| long s0 | r2 | 0.7293 | 0.6983 | 0.7268 | 0.6770 | +0.0310 | +0.0498 | +0.0187 |
| long s0 | mean | | | | | +0.0285 | +0.0505 | **+0.0220** |
| long s1 | r0 | 0.7236 | 0.7018 | 0.7261 | 0.6810 | +0.0218 | +0.0451 | +0.0233 |
| long s1 | r1 | 0.7222 | 0.7038 | 0.7285 | 0.6873 | +0.0184 | +0.0412 | +0.0229 |
| long s1 | r2 | 0.7220 | 0.6998 | 0.7275 | 0.6876 | +0.0222 | +0.0399 | +0.0178 |
| long s1 | mean | | | | | +0.0208 | +0.0421 | **+0.0213** |

- The mean D is **+0.0220 on long s0** (unrounded 0.0219933) and **+0.0213 on long s1** (0.0213111). Both are above
  +0.01: on both walkers the row is **"V3 pays more for replacing the oracle"**.
- Every seed's D is positive (+0.0178 to +0.0277): **no opposing seed effects.**

**Predictions:**
1. **The reference conditions reproduce: met** (above).
2. **Parity on both walkers: missed.** V3 pays more on both, by 2.2 and 2.1 points in mean D.
3. **V3·C1 passes the s1 swap test: met,** in 3 of 3 seeds.
4. **V3·C1 passes the usefulness criterion on s1: missed,** 0 of 3. It is also 0 of 3 on long s0, where no prediction
   was made.
5. **For V3, the matched contribution to the cost exceeds the mismatched one on average on each walker: met.** The
   means are +0.0329 against +0.0176 on long s0, and +0.0283 against +0.0138 on long s1.

**Usefulness** (at H: expected overall ≥ 0.70 and the favorite-off drop on matched retries ≥ G/2 in the same seed, in
at least two of three seeds; G/2 is 0.1064 on long s0 and 0.1382 on long s1; the margins in brackets; * within 0.004
of a line):

| walker | cell | expected overall (margin) | drop on matched (margin to G/2) | meets |
|---|---|---|---|---|
| long s0 | A·O | 0.7293 (+0.0293), 0.7267 (+0.0267), 0.7293 (+0.0293) | 0.1832 (+0.0768), 0.1839 (+0.0775), 0.1861 (+0.0797) | yes / yes / yes (3): meets |
| long s0 | A·C1 | 0.7015 (+0.0015), 0.7000 (+0.0000), 0.6983 (-0.0017) | 0.1499 (+0.0435), 0.1522 (+0.0458), 0.1452 (+0.0388) | yes* / yes* / no* (2): meets |
| long s0 | V3·O | 0.7268 (+0.0268), 0.7297 (+0.0297), 0.7268 (+0.0268) | 0.1941 (+0.0877), 0.1964 (+0.0900), 0.1966 (+0.0902) | yes / yes / yes (3): meets |
| long s0 | V3·C1 | 0.6795 (-0.0205), 0.6753 (-0.0247), 0.6770 (-0.0230) | 0.1425 (+0.0361), 0.1481 (+0.0417), 0.1500 (+0.0436) | no / no / no (0): does not meet |
| long s1 | A·O | 0.7236 (+0.0236), 0.7222 (+0.0222), 0.7220 (+0.0220) | 0.2445 (+0.1063), 0.2408 (+0.1026), 0.2361 (+0.0979) | yes / yes / yes (3): meets |
| long s1 | A·C1 | 0.7018 (+0.0018), 0.7038 (+0.0038), 0.6998 (-0.0002) | 0.2238 (+0.0856), 0.2247 (+0.0865), 0.2099 (+0.0717) | yes* / yes* / no* (2): meets |
| long s1 | V3·O | 0.7261 (+0.0261), 0.7285 (+0.0285), 0.7275 (+0.0275) | 0.2586 (+0.1204), 0.2608 (+0.1226), 0.2611 (+0.1229) | yes / yes / yes (3): meets |
| long s1 | V3·C1 | 0.6810 (-0.0190), 0.6873 (-0.0127), 0.6876 (-0.0124) | 0.2050 (+0.0668), 0.2162 (+0.0780), 0.2145 (+0.0763) | no / no / no (0): does not meet |

- **V3·C1 fails on expected overall alone,** in every seed: 0.675–0.680 on long s0 and 0.681–0.688 on long s1. Its
  drop clears G/2 in every seed, by 0.036–0.044 on long s0 and 0.067–0.078 on long s1.
- **A·C1's six margins are all flagged,** all on expected overall (its drops clear G/2 by 0.039–0.086). Exactly, from
  the unrounded expected overall:

  | walker | seed | expected overall | margin to 0.70 | meets |
  |---|---|---|---|---|
  | long s0 | r0 | 0.70149120 | +0.00149120 | yes |
  | long s0 | r1 | 0.70000712 | +0.00000712 | yes, by 7e-6 |
  | long s0 | r2 | 0.69829412 | −0.00170588 | no |
  | long s1 | r0 | 0.70181007 | +0.00181007 | yes |
  | long s1 | r1 | 0.70380000 | +0.00380000 | yes |
  | long s1 | r2 | 0.69981673 | −0.00018327 | no |

**Conditioning, the swap test** (the swap lowers the probability of reaching either B leaf on mismatches by at least
C/2; read on long s1, long s0 reported):

| walker | cell | mismatched swap loss per seed | C/2 | meets |
|---|---|---|---|---|
| long s0 | A·O | 0.0158, 0.0157, 0.0156 | 0.0107 | 3 of 3: meets (reported) |
| long s0 | A·C1 | 0.0165, 0.0141, 0.0140 | 0.0107 | 3 of 3: meets (reported) |
| long s0 | V3·O | 0.0249, 0.0251, 0.0223 | 0.0107 | 3 of 3: meets (reported) |
| long s0 | V3·C1 | 0.0262, 0.0271, 0.0264 | 0.0107 | 3 of 3: meets (reported) |
| long s1 | A·O | 0.0858, 0.0852, 0.0838 | 0.0508 | 3 of 3: meets |
| long s1 | A·C1 | 0.0836, 0.0847, 0.0798 | 0.0508 | 3 of 3: meets |
| long s1 | V3·O | 0.0987, 0.1010, 0.1014 | 0.0508 | 3 of 3: meets |
| long s1 | V3·C1 | 0.0889, 0.0926, 0.0937 | 0.0508 | 3 of 3: meets |

**Composition.** V3·C1 passes the s1 swap test in all three seeds but is useful on neither walker, so **no long s1
seed passes both checks.**

**Where the cost falls** (per record and seed: Δ = q·ΔM/4 + q·ΔU/2; q = 1,990 / 1,993 on long s0 and 1,988 / 1,998 on
long s1):

| walker | record | seed | Δ | q·ΔM/4 | q·ΔU/2 | ΔM | ΔU | q |
|---|---|---|---:|---:|---:|---:|---:|---:|
| long s0 | A | r0 | +0.0278 | +0.0157 | +0.0121 | +0.0631 | +0.0241 | 0.9985 |
| long s0 | A | r1 | +0.0267 | +0.0167 | +0.0100 | +0.0670 | +0.0200 | 0.9985 |
| long s0 | A | r2 | +0.0310 | +0.0205 | +0.0106 | +0.0820 | +0.0212 | 0.9985 |
| long s0 | A | mean | +0.0285 | +0.0176 | +0.0109 | | | |
| long s0 | V3 | r0 | +0.0474 | +0.0344 | +0.0130 | +0.1379 | +0.0260 | 0.9985 |
| long s0 | V3 | r1 | +0.0544 | +0.0339 | +0.0205 | +0.1358 | +0.0410 | 0.9985 |
| long s0 | V3 | r2 | +0.0498 | +0.0304 | +0.0193 | +0.1219 | +0.0387 | 0.9985 |
| long s0 | V3 | mean | +0.0505 | +0.0329 | +0.0176 | | | |
| long s1 | A | r0 | +0.0218 | +0.0133 | +0.0085 | +0.0534 | +0.0171 | 0.9950 |
| long s1 | A | r1 | +0.0184 | +0.0106 | +0.0078 | +0.0426 | +0.0156 | 0.9950 |
| long s1 | A | r2 | +0.0222 | +0.0164 | +0.0058 | +0.0659 | +0.0116 | 0.9950 |
| long s1 | A | mean | +0.0208 | +0.0134 | +0.0073 | | | |
| long s1 | V3 | r0 | +0.0451 | +0.0315 | +0.0135 | +0.1268 | +0.0272 | 0.9950 |
| long s1 | V3 | r1 | +0.0412 | +0.0273 | +0.0139 | +0.1098 | +0.0280 | 0.9950 |
| long s1 | V3 | r2 | +0.0399 | +0.0260 | +0.0139 | +0.1047 | +0.0279 | 0.9950 |
| long s1 | V3 | mean | +0.0421 | +0.0283 | +0.0138 | | | |

- **The split adds up to Δ** in every record and seed. The largest residual is 1.3e-16 (A) and 1.1e-16 (V3) on long
  s0, and 1.3e-16 (A) and 2.6e-16 (V3) on long s1, within the 1e-12 check.
- **V3's extra cost is mostly on matched retries.** Its ΔM is 0.122–0.138 on long s0 and 0.105–0.127 on long s1,
  against A's 0.063–0.082 and 0.043–0.066. Its ΔU is 0.026–0.041 and 0.027–0.028, against A's 0.020–0.024 and
  0.012–0.017.

**Reported, not read.**

*Matched and mismatched retry success* (M and U at H, per seed), the inputs to the cost split:

| walker | cell | matched retry success M | mismatched U |
|---|---|---|---|
| long s0 | A·O | 0.9489, 0.9429, 0.9484 | 0.4863, 0.4841, 0.4866 |
| long s0 | A·C1 | 0.8859, 0.8759, 0.8665 | 0.4622, 0.4642, 0.4655 |
| long s0 | V3·O | 0.9504, 0.9537, 0.9422 | 0.4807, 0.4847, 0.4846 |
| long s0 | V3·C1 | 0.8125, 0.8179, 0.8203 | 0.4547, 0.4437, 0.4459 |
| long s1 | A·O | 0.9417, 0.9360, 0.9315 | 0.4836, 0.4836, 0.4855 |
| long s1 | A·C1 | 0.8884, 0.8934, 0.8656 | 0.4665, 0.4680, 0.4739 |
| long s1 | V3·O | 0.9513, 0.9596, 0.9558 | 0.4839, 0.4846, 0.4844 |
| long s1 | V3·C1 | 0.8245, 0.8499, 0.8511 | 0.4567, 0.4566, 0.4565 |

*Diagnostic 1, C1 on a single type.* The threshold comes from the 996 visited valid check trees of each walker. On
the score trees (1,990 and 1,988 visited valid trees), each tree gives 2 matched and 2 mismatched pairs:

| job | threshold | check: balanced accuracy | score: ROC AUC | balanced accuracy (TPR / TNR) | both matched above both mismatched | SD of a tree's mean | gap median (SD) | two-candidate | raw agree |
|---|---:|---:|---:|---|---:|---:|---|---:|---|
| `blrT_s0_r0` | 9.113489 | 0.9782 | 0.9966 | 0.9742 (0.9701 / 0.9784) | 0.9955 | 2.689 | 16.275 (4.314) | 0.9997 | 3980 of 3980 |
| `blrT_s0_r1` | 9.113489 | 0.9782 | 0.9966 | 0.9742 (0.9701 / 0.9784) | 0.9955 | 2.689 | 16.275 (4.314) | 0.9997 | 3980 of 3980 |
| `blrT_s0_r2` | 9.113489 | 0.9782 | 0.9966 | 0.9742 (0.9701 / 0.9784) | 0.9955 | 2.689 | 16.275 (4.314) | 0.9997 | 3980 of 3980 |
| `blrT_s1_r0` | 9.079220 | 0.9641 | 0.9943 | 0.9643 (0.9640 / 0.9645) | 0.9970 | 2.876 | 15.287 (4.041) | 0.9987 | 3976 of 3976 |
| `blrT_s1_r1` | 9.079220 | 0.9641 | 0.9943 | 0.9643 (0.9640 / 0.9645) | 0.9970 | 2.876 | 15.287 (4.041) | 0.9987 | 3976 of 3976 |
| `blrT_s1_r2` | 9.080400 | 0.9641 | 0.9943 | 0.9643 (0.9640 / 0.9645) | 0.9970 | 2.877 | 15.289 (4.041) | 0.9987 | 3976 of 3976 |

- **The threshold:** on long s0 two candidates tied for the best balanced accuracy and the smaller was taken; on long
  s1 the best was unique. It is equal across the three
  replicates of long s0 (all L40S). On long s1 the two L40S jobs agree and the H100 NVL job's threshold is 0.00118
  higher (9.080400 against 9.079220); the score-tree balanced accuracy agrees to four decimals.
- **Ranking and threshold agree:** an AUC of 0.9966 and 0.9943, a balanced accuracy at the frozen threshold of 0.9742
  and 0.9643. The SD over trees of a tree's mean score (2.69 and 2.88) is small beside the median matched − mismatched
  gap (16.27 and 15.29).
- **The two-candidate readout** is 0.9997 on long s0 and 0.9987 on long s1, and the raw single-type scores give the
  same decision on every one of the 3,980 and 3,976 (tree, requirement) pairs.

*Diagnostic 2, the requirement swaps.* **The checks hold in every cell and job:** "original" equals the normal output
and "both" the ordinary opposite-requirement output, bit for bit; the gate-only row leaves every attention weight
unchanged. The favorite's mass on A, and its change from the original in each row (per seed):

| walker | cell | kind | favorite's mass on A | query only | gate and residual only | both |
|---|---|---|---|---|---|---|
| long s0 | A·O | matched | 0.8794, 0.8870, 0.8997 | +0.0001, -0.0004, +0.0000 | -0.6195, -0.6149, -0.6022 | -0.6196, -0.6149, -0.6021 |
| long s0 | A·O | mismatched | 0.2598, 0.2720, 0.2976 | +0.0001, -0.0000, -0.0001 | +0.6197, +0.6145, +0.6021 | +0.6196, +0.6149, +0.6021 |
| long s0 | A·C1 | matched | 0.7441, 0.7732, 0.7344 | +0.0002, -0.0001, -0.0002 | -0.4761, -0.4276, -0.4490 | -0.4761, -0.4276, -0.4489 |
| long s0 | A·C1 | mismatched | 0.2680, 0.3456, 0.2855 | +0.0000, -0.0000, -0.0001 | +0.4763, +0.4275, +0.4487 | +0.4761, +0.4276, +0.4489 |
| long s0 | V3·O | matched | 0.9438, 0.9490, 0.9644 | -0.8889, -0.9223, -0.9180 | +0.0001, -0.0000, +0.0000 | -0.8890, -0.9222, -0.9181 |
| long s0 | V3·O | mismatched | 0.0548, 0.0268, 0.0463 | +0.8891, +0.9221, +0.9181 | +0.0001, -0.0001, +0.0001 | +0.8890, +0.9222, +0.9181 |
| long s0 | V3·C1 | matched | 0.7701, 0.8089, 0.8072 | -0.6855, -0.6939, -0.6912 | +0.0005, +0.0005, -0.0003 | -0.6864, -0.6939, -0.6914 |
| long s0 | V3·C1 | mismatched | 0.0837, 0.1149, 0.1157 | +0.6870, +0.6944, +0.6912 | +0.0009, +0.0000, +0.0002 | +0.6864, +0.6939, +0.6914 |
| long s1 | A·O | matched | 0.9137, 0.9014, 0.8786 | +0.0000, +0.0000, -0.0001 | -0.8204, -0.8205, -0.8079 | -0.8204, -0.8205, -0.8080 |
| long s1 | A·O | mismatched | 0.0933, 0.0809, 0.0707 | +0.0000, +0.0000, +0.0000 | +0.8204, +0.8205, +0.8079 | +0.8204, +0.8205, +0.8080 |
| long s1 | A·C1 | matched | 0.8651, 0.8702, 0.8322 | -0.0000, +0.0001, -0.0004 | -0.7653, -0.7715, -0.7533 | -0.7653, -0.7715, -0.7534 |
| long s1 | A·C1 | mismatched | 0.0998, 0.0986, 0.0789 | +0.0000, +0.0000, +0.0001 | +0.7653, +0.7716, +0.7530 | +0.7653, +0.7715, +0.7534 |
| long s1 | V3·O | matched | 0.9661, 0.9655, 0.9688 | -0.9291, -0.9477, -0.9498 | +0.0000, -0.0001, -0.0001 | -0.9292, -0.9478, -0.9497 |
| long s1 | V3·O | mismatched | 0.0369, 0.0178, 0.0191 | +0.9292, +0.9477, +0.9496 | +0.0001, +0.0000, -0.0001 | +0.9292, +0.9478, +0.9497 |
| long s1 | V3·C1 | matched | 0.8583, 0.8811, 0.8634 | -0.7896, -0.8118, -0.8098 | -0.0000, -0.0003, -0.0002 | -0.7899, -0.8118, -0.8095 |
| long s1 | V3·C1 | mismatched | 0.0684, 0.0693, 0.0538 | +0.7899, +0.8114, +0.8094 | +0.0003, -0.0001, -0.0002 | +0.7899, +0.8118, +0.8095 |

- **Stage A cells (A·O, A·C1): the requirement acts through the gate and the residual.** Swapping the query moves the
  favorite's mass on A by at most 0.0004; swapping the gate and residual moves it by 0.43–0.62 on long s0 and 0.75–0.82
  on long s1.
- **V3 cells (V3·O, V3·C1): the requirement acts through the query.** Swapping the gate and residual moves the
  favorite's mass on A by at most 0.0009; swapping the query moves it by 0.89–0.92 (V3·O) and 0.69 (V3·C1) on long s0,
  and 0.93–0.95 (V3·O) and 0.79–0.81 (V3·C1) on long s1.

Attention on entry 1 (h₁) per merge copy and feedback head, on matched → mismatched failures (the original rows; *
the h1 head of the copy). A query-only swap gives each kind the other kind's original attention (to 2.2e-16), so its
change is the difference between the two columns' values; the gate-only swap changes nothing:

| walker | cell | seed | favorite, head 0 | favorite, head 1 | disfavorite, head 0 | disfavorite, head 1 |
|---|---|---|---|---|---|---|
| long s0 | A·O | r0 | 1.000 → 1.000 * | 0.001 → 0.001 | 0.011 → 0.027 | 0.006 → 0.947 * |
| long s0 | A·O | r1 | 0.001 → 0.001 | 0.998 → 0.998 * | 0.005 → 0.941 * | 0.008 → 0.021 |
| long s0 | A·O | r2 | 0.004 → 0.004 | 1.000 → 1.000 * | 0.008 → 0.021 | 0.006 → 0.955 * |
| long s0 | A·C1 | r0 | 1.000 → 1.000 * | 0.013 → 0.013 | 0.017 → 0.022 | 0.018 → 0.938 * |
| long s0 | A·C1 | r1 | 0.013 → 0.012 | 0.999 → 0.999 * | 0.026 → 0.957 * | 0.015 → 0.019 |
| long s0 | A·C1 | r2 | 0.006 → 0.006 | 1.000 → 1.000 * | 0.016 → 0.022 | 0.026 → 0.949 * |
| long s0 | V3·O | r0 | 0.971 → 0.241 * | 0.946 → 0.065 | 0.020 → 0.463 | 0.015 → 0.860 * |
| long s0 | V3·O | r1 | 0.952 → 0.173 * | 0.964 → 0.037 | 0.015 → 0.470 | 0.017 → 0.865 * |
| long s0 | V3·O | r2 | 0.984 → 0.072 | 0.933 → 0.235 * | 0.033 → 0.886 * | 0.019 → 0.487 |
| long s0 | V3·C1 | r0 | 0.875 → 0.100 | 0.891 → 0.126 * | 0.084 → 0.896 * | 0.025 → 0.442 |
| long s0 | V3·C1 | r1 | 0.924 → 0.112 | 0.906 → 0.309 * | 0.016 → 0.432 | 0.099 → 0.893 * |
| long s0 | V3·C1 | r2 | 0.939 → 0.160 * | 0.925 → 0.171 | 0.084 → 0.883 * | 0.017 → 0.423 |
| long s1 | A·O | r0 | 1.000 → 1.000 * | 1.000 → 1.000 | 0.012 → 0.949 * | 0.010 → 0.036 |
| long s1 | A·O | r1 | 1.000 → 1.000 * | 1.000 → 1.000 | 0.012 → 0.036 | 0.011 → 0.944 * |
| long s1 | A·O | r2 | 1.000 → 1.000 * | 0.998 → 0.998 | 0.012 → 0.951 * | 0.010 → 0.032 |
| long s1 | A·C1 | r0 | 1.000 → 1.000 * | 0.999 → 0.999 | 0.010 → 0.013 | 0.024 → 0.952 * |
| long s1 | A·C1 | r1 | 1.000 → 1.000 * | 0.998 → 0.998 | 0.016 → 0.023 | 0.026 → 0.959 * |
| long s1 | A·C1 | r2 | 0.999 → 0.998 | 1.000 → 1.000 * | 0.046 → 0.969 * | 0.018 → 0.024 |
| long s1 | V3·O | r0 | 0.989 → 0.065 | 0.941 → 0.258 * | 0.020 → 0.500 | 0.029 → 0.900 * |
| long s1 | V3·O | r1 | 0.876 → 0.191 * | 0.969 → 0.035 | 0.018 → 0.485 | 0.019 → 0.895 * |
| long s1 | V3·O | r2 | 0.936 → 0.213 * | 0.987 → 0.045 | 0.026 → 0.897 * | 0.016 → 0.492 |
| long s1 | V3·C1 | r0 | 0.949 → 0.060 | 0.913 → 0.321 * | 0.099 → 0.917 * | 0.028 → 0.465 |
| long s1 | V3·C1 | r1 | 0.968 → 0.240 * | 0.953 → 0.084 | 0.030 → 0.467 | 0.084 → 0.906 * |
| long s1 | V3·C1 | r2 | 0.873 → 0.353 * | 0.942 → 0.053 | 0.076 → 0.901 * | 0.031 → 0.463 |

- In the stage A cells, the favorite attends to h₁ with weight about 1.00 on both kinds; the disfavorite's h1 head
  attends to it on mismatched failures (0.938–0.969) and not on matched ones (0.005–0.046).
- In the V3 cells, both of the favorite's heads attend to h₁ on matched failures (0.873–0.989) and much less on
  mismatched ones (0.035–0.353); the disfavorite's heads attend to it on mismatched failures (0.423–0.917).

*The flips* (the favorite's mass on A on matched / mismatched failures, normal; the changes when the observed type is
flipped in the keys alone and, where the value carries it, in the values alone; per seed):

| walker | cell | mass on A, matched / mismatched | key-only flip − normal | value-only flip − normal | both flipped = other type |
|---|---|---|---|---|---|
| long s0 | A·O | 0.8794 / 0.2598, 0.8870 / 0.2720, 0.8997 / 0.2976 | +0.0000 / -0.0001, -0.0004 / -0.0003, -0.0001 / +0.0001 | -0.6197 / +0.6197, -0.6152 / +0.6145, -0.6020 / +0.6020 | yes |
| long s0 | A·C1 | 0.7441 / 0.2680, 0.7732 / 0.3456, 0.7344 / 0.2855 | -0.0001 / +0.0005, -0.0002 / +0.0004, +0.0003 / +0.0002 | -0.4756 / +0.4760, -0.4272 / +0.4273, -0.4488 / +0.4492 | yes |
| long s0 | V3·O | 0.9438 / 0.0548, 0.9490 / 0.0268, 0.9644 / 0.0463 | -0.8890 / +0.8890, -0.9222 / +0.9222, -0.9181 / +0.9181 | – | yes |
| long s0 | V3·C1 | 0.7701 / 0.0837, 0.8089 / 0.1149, 0.8072 / 0.1157 | -0.6864 / +0.6864, -0.6939 / +0.6939, -0.6914 / +0.6914 | – | yes |
| long s1 | A·O | 0.9137 / 0.0933, 0.9014 / 0.0809, 0.8786 / 0.0707 | -0.0000 / +0.0000, -0.0000 / +0.0000, -0.0003 / +0.0001 | -0.8204 / +0.8204, -0.8205 / +0.8205, -0.8079 / +0.8076 | yes |
| long s1 | A·C1 | 0.8651 / 0.0998, 0.8702 / 0.0986, 0.8322 / 0.0789 | -0.0003 / -0.0000, -0.0004 / -0.0000, -0.0005 / +0.0001 | -0.7653 / +0.7650, -0.7716 / +0.7711, -0.7532 / +0.7529 | yes |
| long s1 | V3·O | 0.9661 / 0.0369, 0.9655 / 0.0178, 0.9688 / 0.0191 | -0.9292 / +0.9292, -0.9478 / +0.9478, -0.9497 / +0.9497 | – | yes |
| long s1 | V3·C1 | 0.8583 / 0.0684, 0.8811 / 0.0693, 0.8634 / 0.0538 | -0.7899 / +0.7899, -0.8118 / +0.8118, -0.8095 / +0.8095 | – | yes |

- The stage A cells read the observed type through the value (key-only flip at most 0.0005; value-only 0.43–0.82), the
  V3 cells through the key (0.69–0.95), as in steps 7 and 8.
- C1's requirement lowers the favorite's mass on A on matched failures in both records: 0.73–0.77 (A·C1) and 0.77–0.81
  (V3·C1) on long s0 against 0.88–0.96 with the oracle, and 0.83–0.87 and 0.86–0.88 on long s1 against 0.88–0.97. On
  mismatched failures it is 0.05–0.12 in V3·C1 against 0.02–0.05 in V3·O, and 0.08–0.35 in A·C1 against 0.07–0.30
  in A·O.

*The coin split* (where the coin fires under (empty, A₁) at H and where it doesn't; on 848 and 1,142 of long s0's
visited score trees, 1,107 and 881 of long s1's; per seed):

| walker | cell | mass on A on matched failures: fires / not | matched retry success: fires / not |
|---|---|---|---|
| long s0 | A·O | 0.8808 / 0.8784, 0.8855 / 0.8881, 0.9017 / 0.8982 | 0.9149 / 0.9741, 0.9161 / 0.9629, 0.9182 / 0.9709 |
| long s0 | A·C1 | 0.7420 / 0.7457, 0.7721 / 0.7740, 0.7378 / 0.7319 | 0.8223 / 0.9331, 0.8145 / 0.9216, 0.7968 / 0.9182 |
| long s0 | V3·O | 0.9436 / 0.9439, 0.9494 / 0.9487, 0.9666 / 0.9627 | 0.9322 / 0.9640, 0.9388 / 0.9648, 0.9312 / 0.9504 |
| long s0 | V3·C1 | 0.7699 / 0.7703, 0.8063 / 0.8108, 0.8105 / 0.8047 | 0.7534 / 0.8565, 0.7653 / 0.8569, 0.7754 / 0.8537 |
| long s1 | A·O | 0.9107 / 0.9174, 0.9001 / 0.9031, 0.8825 / 0.8738 | 0.9221 / 0.9664, 0.9140 / 0.9636, 0.9041 / 0.9659 |
| long s1 | A·C1 | 0.8670 / 0.8626, 0.8700 / 0.8704, 0.8312 / 0.8335 | 0.8621 / 0.9214, 0.8641 / 0.9302, 0.8268 / 0.9143 |
| long s1 | V3·O | 0.9651 / 0.9673, 0.9634 / 0.9683, 0.9710 / 0.9660 | 0.9420 / 0.9631, 0.9536 / 0.9673, 0.9503 / 0.9628 |
| long s1 | V3·C1 | 0.8567 / 0.8603, 0.8811 / 0.8810, 0.8624 / 0.8646 | 0.7871 / 0.8717, 0.8180 / 0.8899, 0.8225 / 0.8870 |

- The favorite's mass on A doesn't depend on the coin in any cell (the two groups within 0.009).
- The matched retry success is lower where the coin fires in every cell, most in V3·C1 (by 0.08–0.10 on long s0 and
  0.06–0.08 on long s1) and A·C1 (0.11–0.12 and 0.06–0.09), least in V3·O (0.01–0.03).

## Hintable walker, step 10: what does the first key need? (V6 helps with C1 on both walkers and V6·C1 is useful on both; V5 doesn't help; predictions 1, 4, 5 and 6 met, 2 and 3 missed)

The reference is `docs/Committed_key_proposal.md` (draft 2, 1 January 2027). Code: `hint_committed.py`, which runs
step 7's training (`hint_value.train`) over six cells. This section records the design, the scores, the permutation,
the reported measures, the predictions and both reading tables, before any result. The passages marked "draft 2,
verbatim" are the draft's text; only its reference-style links are written inline and its headings as bold labels.

**The question** (draft 2, verbatim).

After a failed walk through A, the feedback head must decide whether to keep A and try its other child, or abandon A. The requirement tells it what to look for. Which entry it reads is chosen by the keys. **Does the first key need the walker's deliberation, the action it committed to, or only the observation?**

[Step 9](https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10779) replaced the oracle with C1's retained requirement. V3 paid about twice what the stage A record paid: 5.05 and 4.21 points of expected overall success on average, against 2.85 and 2.08, with the difference positive in every seed. C1's memory still separates matches from mismatches almost perfectly: its frozen readout reached a [ROC AUC of 0.994–0.997](https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10936-L10956) from the observed type alone. So the extra cost lies in how V3 reads the requirement, not in what C1 keeps.

**Where the extra cost appeared** (draft 2, verbatim).

The following is read after the fact, from step 9's recorded [retries](https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10923-L10934) and [favorite-off drops](https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10847-L10860).

- **The largest part appeared with the favorite turned off.** With only the avoid distribution, the two oracle cells succeeded on matched retries about equally often (0.69–0.77). With C1, V3 fell to 0.62–0.67, against 0.66–0.74 for the stage A record. In overall success, that part is about 54% of V3's extra cost on long s0 and 38% on long s1. Mismatched retries account for about 30% on each walker, and the favorite's own contribution on matched retries for the rest.
- **The avoid slot switches through attention in both records.** On mismatched failures its h₁ head attends to entry 1; on matched failures it shouldn't. In V3·C1 that head put 0.076–0.099 of its attention on entry 1 on matched failures, against 0.018–0.046 in A·C1 ([attention](https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10988-L11019)). With the oracle the leaks were 0.015–0.033 in V3 and 0.005–0.012 in the stage A record. Entry 1's value in V3 is the clean action c₁, so a leak there tells the avoid slot to avoid A on a retry that should keep it.
- **The two C1 cells differ in their first key.** Attention depends only on the query and the keys. Both C1 cells build the query from C1's o′, but their first keys differ. The stage A record's h₁ is a clean copy of A. V3's h₁ is the walker's deliberation, from which B, the branch it turned down, [reads at 0.73 and 0.61](https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L9674).

**A possible account, untested.** The switch needs a margin between the query and the key. The oracle's query is strong enough to switch cleanly over either key. C1's softer query switches cleanly over a clean key but leaks over a deliberative one.

**Three first keys** (draft 2, verbatim).

| Variant | First key | First value | Requirement sources |
|---|---|---|---|
| V3 | $h_1+e_1$ · deliberation and observation | $c_1$ | Oracle and C1 |
| **V5** | $c_1+e_1$ · commitment and observation | $c_1$ | Oracle and C1 |
| **V6** | $e_1$ · observation alone | $c_1$ | Oracle and C1 |

V5 adds $e_1$ to $c_1$ as V3 adds it to $h_1$: $c_1+\mathrm{rms}(c_1)\,\mathrm{unit}(E(\text{type}))$. V6 uses V5's observation term alone, with the same key normalization. After the head's normalization, V6's first key is the same for every tree with the same observed type. Both new keys omit the walker's deliberation at the first decision. Both keep the actual handoff $c_1$ as the value and all the walker's later states.

Six head sets per job: V3, V5 and V6, each with the oracle and with C1. V3 is the paired control. Everything else follows [step 9's protocol](https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10474-L10599): the keys of entries 2 and 3, the outcome entry, independent merges, the main arm, $J_{\mathrm{new}}$ at $H=0.99$, the batches, the initialization procedure, 10,000 steps, and C1's o′ recomputed by its frozen merge. Six jobs, long s0 and s1 with three head seeds each, on any GPU with the device recorded. Step 9's stage A scores serve as historical references, with device differences flagged.

**The head sets.** Six per job, all with independent merges, the main arm, J_new at H = 0.99, values (c₁, h₂, h₃)
and the keys of entries 2 and 3 (h₂, h₃):

| Cell | Label | Entry 1's key | o′ | Reproduces |
|---|---|---|---|---|
| `own_v3_c1` | V3·O | h₁ + rms(h₁)·unit(E_A(type)) | the oracle's | step 9's V3·O |
| `own_v3_ret` | V3·C1 | the same | C1's | step 9's V3·C1 |
| `own_v5_c1` | V5·O | c₁ + rms(c₁)·unit(E_A(type)) | the oracle's | new |
| `own_v5_ret` | V5·C1 | the same | C1's | new |
| `own_v6_c1` | V6·O | rms(c₁)·unit(E_A(type)) | the oracle's | new |
| `own_v6_ret` | V6·C1 | the same | C1's | new |

- **V5's first key** is `hint_pilot.key_entry1` applied to c₁, as it is applied to h₁ in V3. It equals step 7's V2
  value, bit for bit.
- **V6's first key** is V5's observation term alone, rms(c₁)·unit(E_A(type)). The head's `fb_norm` normalizes each
  key entry, so the scale rms(c₁) drops out, apart from the norm's eps (1e-5) and rounding.
- **C1's o′** is recomputed in every batch and every scored set from C1's frozen merge (`--c1 blrC_c1_main_s{s}`) and
  the requirement walk, through `hint_pilot.first_merge`, as in steps 5–9.
- **The handoff c₁** is step 7's stored one (`own_handoff.pt` in the pool), loaded through `load_handoff`.
- **Everything else is step 9's:**
  - the score and check trees;
  - the batches (`PoolStream(seed, head seed)`);
  - the initialization: per cell, `torch.manual_seed(head seed)`, then W_f scaled on the step-0 batch with the
    cell's own input, so every cell starts from V3·O's weights except W_f;
  - 10,000 steps of 128, AdamW at lr 1e-3, warmup 200, weight decay 0.1, betas (0.9, 0.95), the clip at 1.0;
  - the checks at step 100 and every 500, the probes every 2,000; resume from the checkpoint.
- Step 9's stage A cells are not rerun. Their scores are historical references, read from step 9's jobs
  (`blrT_s{s}_r{r}`).

**How V5 and V6 enter the code,** with every existing cell unchanged:
- `hint_value.py`:
  - `SPLIT`, `VALUE_TYPED` and `SOURCE_OF` get entries for the four new cells. They are `KV` cells whose values carry
    no type, and the `_ret` cells read C1's o′.
  - `KEYED` maps each new cell to its first key. `cell_features` builds V5's and V6's keys only when such a cell is in
    the job, as it builds V4's values. The `_ret` cells share their oracle twin's tensors, and all four take V3's value
    tensors. V3's keys still come from the own record's features.
- `hint_pilot.key_entry1` takes an optional `ref`, the entry whose RMS scales the type. It defaults to entry 1 itself,
  so every existing call computes what it did. The permutation passes the recipient's own c₁.
- `hint_committed.py`: the configuration (`step9_fmt`, the run names), the swaps, the permutation and V6's key check
  through the `extra` hook, the scores, the cost splits, the criteria, the reproduction, predictions 1–6, the readings
  and the report.

**The one-time check of the old code against the new.** Three tiny runs were trained with the committed code
(`looped_lm` as of `daa5949`) and with the new code, from the same pool, on the tests' oracle walker on CPU:
- a four-cell step-7 run;
- a three-cell step-8 run;
- a four-cell step-9 run.

For all three, **result.json (apart from the run name), every weight and config.json are equal, bit for bit.**

**The tests** (`test_hint_committed_runs`) check, on one tiny job:
- V3·O and V3·C1 equal step 9's code's cells bit for bit: the weights, the scores, the flips, the coin splits, the
  classes, the probes and the swaps.
- V5 and V6 differ from V3 only in entry 1's key. Entries 2 and 3 of their keys equal V3's. Their values are V3's
  value tensors. Entry 1 is exactly c₁ + rms(c₁)·unit(E) for V5 and rms(c₁)·unit(E) for V6. Every cell starts from
  V3·O's weights except W_f.
- V6's normalized first key is the same for every tree with the same observed type, within a tolerance.
- The permutation: the rescaling, the key's observation term kept, the identity check, the same donors for both
  sources, the seeds and the summaries. A failing identity check or swap check writes no result.
- The three-way cost split adds up, resume equals an uninterrupted run, and the report prints.
- On edited runs: every matching reading row, the parity band inclusive, the opposing flags strict, predictions 2–6,
  and a reproduction miss recomputed with step 9's V3 scores.

**Reproducing step 9 with six head sets.** Bit-for-bit reproduction is possible on the same device:
- Each cell is reseeded before its initialization, and its W_f scale depends only on its own step-0 input.
- The batches don't depend on the cells, the frozen features are computed once per batch, and each cell has its own
  optimizer and loss. Training draws on no global RNG.
- The number of head sets already made no difference: step 9's V3·O (four head sets) equals step 8's (three) bit for
  bit on the two jobs that ran on step 8's device.
- The tests check it directly, against step 9's code on the same pool.

Whether a job can match bit for bit depends on its device. Step 9's jobs ran on:

| job | step 9 (V3·O, V3·C1) |
|---|---|
| s0 r0 | L40S |
| s0 r1 | L40S |
| s0 r2 | L40S |
| s1 r0 | L40S |
| s1 r1 | L40S |
| s1 r2 | H100 NVL |

The jobs run on any GPU, so a job on another device is compared within the 0.005 tolerance.

**Training.** One job per walker and replicate, six in all (`blrK_s{s}_r{r}`). The head seed is s + 100 r. Any GPU
(`${PART:-l40s}`), each job's device recorded.

**The scores,** on each run's final weights and the score trees' visited trees:
- **S per cell:** expected overall at H (step 5's scores; greedy reported).
- **Per seed, for v in {V5, V6}:** g_C1 = S_v·C1 − S_V3·C1, g_O = S_v·O − S_V3·O, and E = g_O − g_C1.
- **V6 − V5 per seed,** under each source: S_V6·O − S_V5·O and S_V6·C1 − S_V5·C1.
- **Means per walker,** from unrounded values. A mean within ±0.01, inclusive, is parity.
- **Opposing seed effects** are flagged for each of these quantities on a walker when at least one seed is above
  +0.01 and another below −0.01.
- **Usefulness:** `hint_value.meets` per cell, in at least two of three seeds. Margins within 0.004 of either line are
  flagged (`hint_own.margins`), and the report gives them exactly.
- **The swap test:** `hint_value.swap_meets` in every seed of every cell, read on long s1 and reported on long s0.
- **Against step 9's stage A cost** (reported, a comparison across jobs): each variant's cost of C1, Δ_v = S_v·O −
  S_v·C1, against Δ_A = S_A·O − S_A·C1 in step 9's job of the same walker and replicate. Per seed and mean, with both
  jobs' devices; a different device is flagged.

**The cost split,** per variant (V3, V5, V6) and seed, and for step 9's stage A cells:
- Δ = S_O − S_C1 = q·ΔM_off/4 + q·Δdrop/4 + q·ΔU/2. The three terms are:
  - matched retries with the favorite off (`fav_off.match`);
  - the favorite's contribution on matched retries (`drop_match`, M − M_off);
  - mismatched retries (`expected.mismatch`).
- q = n_score / (n_score + n_invalid), as in step 9.
- The check is |Δ − the sum| ≤ 1e-12, because the terms are rounded separately. The largest residual is reported.

**Permute the commitment in V5's key** (draft 2, verbatim).

At evaluation, freeze the trained V5 heads for both requirement sources and change **only the action in the first key**.

1. Reuse [step 8's permutation procedure](https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10220-L10233) across the visited score trees: five derangements, with the same donors across conditions and replicates. Each tree receives another tree's commitment, rescaled to the recipient's original commitment RMS.
2. Keep the recipient's observation term, first value, requirement and the rest of the record fixed. Verify that the identity permutation reproduces both hint distributions exactly; otherwise the job writes no result.
3. Report normal minus permuted expected success, and the change in each slot's probability on the original A. Split retries by match and mismatch. Give the mean and range across draws, and the share of donors naming the same A.

V6 tests whether the head can learn without the action in the key. The permutation tests whether a trained V5 uses the action's identity. A drop would suggest that V5 relies on consistency between the key and the rest of the record.

**The permutation procedure** (the draft's three points, in the code):
1. **Across which trees:** all the score trees' visited trees, gathered across the evaluation batches and permuted as
   one set. V5's commitment carries no type, so the same permutation applies in all four conditions.
2. **The permutation:** a derangement (`hint_raw.derangement`, step 8's), so no tree keeps its own commitment.
3. **Seeds and draws:** 5 draws, each from a CPU generator seeded 10000 + draw. V5·O and V5·C1 get the same
   permutations, and so do the three replicates of a walker. Each draw's donors are recorded as a hash of (recipients,
   donors), and the report checks that the replicates agree.
4. **The new first key:** c₁[donor] · (rms(c₁[recipient]) / rms(c₁[donor])) + rms(c₁[recipient])·unit(E_A(type)).
   The scale is computed first, so it is exactly 1 under the identity. The values, entries 2 and 3, the outcome entry,
   o′ and the tree are the recipient's own.
5. **Reported per source, per draw, with the mean, min and max over the draws:**
   - the drop in expected success at H (normal − permuted), overall and split into matched and mismatched retries;
   - each slot's change in probability on the tree's original A (permuted − normal), by kind: the mean, and beside it
     the mean absolute change per tree and condition;
   - the share of donors naming the same A.
6. **The check:** the identity permutation, through the same gather, rescaling, `key_entry1` and `KV`, gives both
   slots' class probabilities and argmax classes as the normal evaluation does, bit for bit. If it doesn't, the job
   writes no result.

**Reported, per cell** (not read):
- the matched retry success with the favorite off;
- the avoid slot's mass on A on matched failures, the direct measure of the leak;
- the attention on entry 1 per merge copy (favorite, disfavorite) and feedback head, by kind, with the h1 head
  marked;
- the three-way cost split above, per variant, with its check;
- the requirement swaps (query alone, gate and residual alone, both) with step 9's three checks: "original" equals the
  normal output and "both" the opposite requirement's, bit for bit, and the gate-only row leaves the attention
  unchanged. If a check fails, the job writes no result;
- the key-only flip in every cell, with the check that flipping both equals the other observed type, and the coin
  split;
- V6's first key after the favorite copy's `fb_norm`: the largest difference between two visited trees with the same
  observed type, and the range of rms(c₁).

Step 9's diagnostic 1 (C1 on a single type) is not rerun. It doesn't depend on the head sets.

**What counts as a result** (draft 2, verbatim).

**Reproduction.** V3·O and V3·C1 reproduce step 9: bit for bit where the device matches, within 0.005 in expected overall success otherwise. Flag any miss and check whether it changes a conclusion.

**The gains.** Let $S$ be expected two-attempt success at H. For each new variant $v$ (V5 and V6), within each job and seed:

$$
g_{C1}=S_{v,C1}-S_{V3,C1},\qquad g_O=S_{v,O}-S_{V3,O},\qquad E=g_O-g_{C1}.
$$

$g_{C1}$ and $E$ are the primary reads. $E$ equals the change in the cost of C1 relative to V3: a negative $E$ means $v$ pays less for C1. $g_{C1}$ comes first because a smaller cost could also come from a weaker oracle score. Also compare V6 with V5 directly, under each requirement source. Report every per-seed value and each walker's mean, from unrounded values. A mean within ±1 point (inclusive) counts as parity. Flag opposing seed effects: one seed above +1 point and another below −1.

**Usefulness and conditioning,** as in step 9, for every cell. The swap test is read on long s1.

**Reported:**

- each variant's cost of C1 against step 9's stage A cost, as a historical comparison across jobs;
- matched retry success with the favorite off, per cell;
- the avoid slot's mass on A on matched failures, per cell: the direct measure of the leak;
- attention on entry 1 per merge copy and feedback head, by kind;
- each cost split three ways: matched retries with the favorite off, the favorite's contribution on matched retries, and mismatched retries;
- the requirement swaps (query alone, gate and residual alone, both), with step 9's checks;
- the key-only flip in every cell, and the coin split.

**Predictions before training** (draft 2, verbatim).

1. **Reproduction.** V3·O and V3·C1 reproduce step 9.
2. **Oracle parity.** For V5 and for V6, the mean of $g_O$ lies within ±1 point on both walkers.
3. **V5 helps with C1.** The mean of V5's $g_{C1}$ is at least +1 point on both walkers.
4. **V6 at least matches V5 with C1.** The mean of $S_{V6,C1}-S_{V5,C1}$ is at least −1 point on both walkers. This is the prediction held with the lowest confidence.
5. **The permutation has little effect.** For V5 under both sources, the mean drop in expected success is at most 1 point, and each slot's probability on the original A changes by at most 0.05 on average, on both walkers.
6. **Conditioning.** V5·C1 and V6·C1 pass the swap test on long s1.

No prediction is made on the usefulness verdicts.

**Readings, fixed now** (draft 2, verbatim).

Per walker and per new variant:

| Result | Reading |
|---|---|
| $g_{C1}$ at least +1 point, $g_O$ within ±1 | Removing the deliberation from the first key helps with the retained requirement and costs nothing with the exact one. |
| $g_{C1}$ within ±1 point | This key does not remove V3's extra cost with C1. |
| $g_O$ at most −1 point | The deliberation in the key helped with the exact requirement. Any gain with C1 is read against that loss, through $E$. |

Between the two new keys, with C1:

| Result | Reading |
|---|---|
| V6 within ±1 point of V5 | The first key needs the observation, not the identity of the action. |
| V6 more than 1 point below V5 | The action's identity in the key helps. |
| V6 more than 1 point above V5 | The observation alone makes a stronger key, possibly because it has the whole key to itself. |

If the permutation breaks prediction 5, V5 uses the action's identity in its key. If neither V5 nor V6 gains with C1, the cause of V3's extra cost lies elsewhere, most likely in how the query reads C1's requirement. The favorite's value route (V2 with C1) or a different query input would come next.

Any other pattern is recorded and examined before it is read.

**Scope.** V6 gives the observation the entire key, so a win could reflect a stronger type signal. Both new keys give up the walker's states at the first decision and keep them at the later ones. If either works, the next question is whether the walker can acquire the observation itself after committing. The experiment still supplies it, along with the requirement's type.

**The draft's numbers against the records** (step 9's six jobs, `blrT_s{s}_r{r}`):
- The mean costs of C1 are Δ_V3 = +0.0505 and +0.0421 against Δ_A = +0.0285 and +0.0208, on long s0 and s1. D is
  positive in every seed (+0.0187 to +0.0277). Diagnostic 1's ROC AUC is 0.9966 on long s0 and 0.9943 on long s1.
- Matched retry success with the favorite off: A·O 0.759–0.766 and 0.695–0.697, V3·O 0.746–0.757 and 0.693–0.699;
  A·C1 0.721–0.736 and 0.656–0.669; V3·C1 0.670 on every long s0 seed and 0.620–0.637 on long s1.
- D split in three, as above (the mean over seeds of V3's split minus A's):
  - long s0, D = +0.0220: favorite off +0.0119 (54%), the favorite on matched retries +0.0034 (15%), mismatched
    +0.0067 (31%);
  - long s1, D = +0.0213: favorite off +0.0081 (38%), the favorite on matched retries +0.0068 (32%), mismatched
    +0.0064 (30%).
- The disfavorite's h1 head's attention on entry 1 on matched failures: V3·C1 0.076–0.099, A·C1 0.018–0.046, V3·O
  0.015–0.033, A·O 0.005–0.012.
- B reads from the own h₁ at 0.7288 on long s0 and 0.6121 on long s1 (step 6's revised reading). The draft's link
  points at that section's heading, a few lines above the numbers.

**Decisions settled with the plan's approval:**
1. **Prediction 5's slot bound** is read per slot (favorite, avoid) and per kind (matched, mismatched). The absolute
   value of the mean signed change in probability on the original A, averaged over trees, draws and replicates, must
   be at most 0.05. The mean absolute per-tree change is reported beside it, outside the prediction.
2. **Prediction 5's drop** is one-sided (a rise passes). The mean drop in expected overall at H, averaged over
   replicates and draws, must be at most 0.01. It is checked per source and walker, and all four checks must pass,
   together with the slot bounds.
3. **The first reading table:** every row that matches is printed. When none does, "Any other pattern is recorded and
   examined before it is read."
4. **Diagnostic 1 is dropped.**
5. **The donors:** if the donor hashes disagree across the replicates of a walker, it is flagged, and each job keeps
   its own donors.

Also settled:
- **If a reproduction check misses,** the miss is recorded as produced, and the verdicts are recomputed with step 9's
  V3 scores in place of the job's. The report lists every verdict that changes.
- **Prediction 1** holds when V3·O and V3·C1 reproduce step 9's in all six jobs: bit for bit where the device names
  match exactly, otherwise within 0.005 in expected overall at H.
- **Prediction 2** holds when all four means of g_O (V5 and V6, both walkers) lie within ±0.01.
- **Prediction 3** holds when the mean of V5's g_C1 is at least +0.01 on both walkers. **Prediction 4** holds when the
  mean of S_V6·C1 − S_V5·C1 is at least −0.01 on both walkers.
- **Prediction 6** holds when V5·C1 and V6·C1 each meet the swap test on long s1 in at least two of three seeds.
- **The second reading table** uses the mean of S_V6·C1 − S_V5·C1: within ±0.01 inclusive, more than 0.01 below, or
  more than 0.01 above.
- **Thresholds:** "at least" and "at most" are inclusive, "above", "below" and "more than" are strict, and the parity
  band is inclusive at ±0.01.
- **The reading tables** are read on the means per walker, for each new variant.

**Commands.** No bench. Step 9 trained four head sets in 25–31 minutes per job (median step 139–180 ms); step 8's
three took 23–37. The frozen features dominate each step, and the swaps and permutations add forward passes only.
Estimated time per job: 30–50 minutes.

```bash
for s in 0 1; do
    for r in 0 1 2; do
        sbatch -p "${PART:-l40s}" -J extrap_blrK_s${s}_r${r} --time=02:00:00 slurm/extrap.sbatch hint_committed \
            --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
            --pool checkpoints/extrap/blrSpool_s$s --seed $s --replicate $r --run_name blrK_s${s}_r${r}
    done
done
# after the fetch (CPU; step 9's runs blrT_s?_r? in place): the runs, the scores, the readings, the cost splits, the
# permutation, the criteria, the reproduction, predictions 1-6
python -m looped_lm.extrap.hint_committed --report checkpoints/extrap/blrK_s?_r?
```

### Result (V6 helps with C1 on both walkers and V6·C1 is useful on both; V5 doesn't help; predictions 1, 4, 5 and 6 met, 2 and 3 missed)

Six jobs (`blrK_s{s}_r{r}`), 28–34 minutes each from config.json to result.json, the median step 158–192 ms. This
is the output of `hint_committed --report`, as produced; the tables below are from the six result.json files. Every
job's checks passed (the requirement swaps, the permutation's identity, the V6 key), so each wrote its result. No
reproduction check missed, so no verdict was recomputed with step 9's V3 scores.

**Devices:** the pool, the own record and the handoff were computed on L40S. Training ran on L40S for long s0 and on
H100 NVL for all three long s1 jobs (flag 1 below).

**The reproduction.** Prediction 1 is **met**: all 12 checks hold.

| job | device | step 9's device | V3·O against step 9 | V3·C1 against step 9 |
|---|---|---|---|---|
| `blrK_s0_r0` | L40S | L40S | equal (same device): holds | equal (same device): holds |
| `blrK_s0_r1` | L40S | L40S | equal (same device): holds | equal (same device): holds |
| `blrK_s0_r2` | L40S | L40S | equal (same device): holds | equal (same device): holds |
| `blrK_s1_r0` | H100 NVL | L40S | +0.00224 (different device): holds | -0.00006 (different device): holds |
| `blrK_s1_r1` | H100 NVL | L40S | -0.00139 (different device): holds | -0.00153 (different device): holds |
| `blrK_s1_r2` | H100 NVL | H100 NVL | equal (same device): holds | equal (same device): holds |

- V3·O and V3·C1 equal step 9's bit for bit on the four jobs that ran on step 9's device (long s0, and s1 r2 on H100
  NVL).
- s1 r0 and r1 ran on H100 NVL where step 9's ran on L40S. They are compared within 0.005; the largest difference is
  V3·O's +0.00224 on s1 r0.

**The scores** (S: expected overall at H; g_C1 = S_v·C1 − S_V3·C1, g_O = S_v·O − S_V3·O, E = g_O − g_C1; the means
from unrounded values; one point is 0.01):

| walker | seed | V3·O | V3·C1 | V5·O | V5·C1 | V6·O | V6·C1 |
|---|---|---:|---:|---:|---:|---:|---:|
| long s0 | r0 | 0.7268 | 0.6795 | 0.7220 | 0.6695 | 0.7385 | 0.7163 |
| long s0 | r1 | 0.7297 | 0.6753 | 0.7228 | 0.6675 | 0.7391 | 0.7198 |
| long s0 | r2 | 0.7268 | 0.6770 | 0.7206 | 0.6689 | 0.7379 | 0.7188 |
| long s1 | r0 | 0.7284 | 0.6810 | 0.7300 | 0.6565 | 0.7348 | 0.7193 |
| long s1 | r1 | 0.7272 | 0.6858 | 0.7318 | 0.6727 | 0.7367 | 0.7193 |
| long s1 | r2 | 0.7275 | 0.6876 | 0.7271 | 0.6726 | 0.7326 | 0.7178 |

| walker | seed | V5 g_C1 | V5 g_O | V5 E | V6 g_C1 | V6 g_O | V6 E | V6-V5 O | V6-V5 C1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| long s0 | r0 | -0.0100 | -0.0048 | +0.0052 | +0.0368 | +0.0117 | -0.0251 | +0.0165 | +0.0468 |
| long s0 | r1 | -0.0078 | -0.0068 | +0.0009 | +0.0445 | +0.0094 | -0.0351 | +0.0163 | +0.0523 |
| long s0 | r2 | -0.0081 | -0.0062 | +0.0019 | +0.0418 | +0.0112 | -0.0306 | +0.0174 | +0.0499 |
| long s0 | mean | **-0.0086** | **-0.0060** | **+0.0027** | **+0.0410** | **+0.0108** | **-0.0303** | **+0.0167** | **+0.0497** |
| long s1 | r0 | -0.0244 | +0.0016 | +0.0261 | +0.0383 | +0.0064 | -0.0319 | +0.0048 | +0.0627 |
| long s1 | r1 | -0.0131 | +0.0046 | +0.0177 | +0.0335 | +0.0096 | -0.0239 | +0.0050 | +0.0466 |
| long s1 | r2 | -0.0150 | -0.0003 | +0.0146 | +0.0303 | +0.0051 | -0.0251 | +0.0055 | +0.0452 |
| long s1 | mean | **-0.0175** | **+0.0020** | **+0.0195** | **+0.0340** | **+0.0070** | **-0.0270** | **+0.0051** | **+0.0515** |

- **No opposing seed effects:** no quantity has one seed above +1 point and another below −1.
- Near the parity band: V6's mean g_O on long s0 is +0.0107659, above +0.01 by 0.0008 (its seeds +0.0117, +0.0094,
  +0.0112). V5's g_C1 on long s0 r0 is −0.00999.

**Predictions:**
1. **Reproduction: met** (above).
2. **Oracle parity: missed.** V5's means of g_O are −0.0060 (long s0) and +0.0020 (long s1), and V6's +0.0070 on long
   s1, all within ±1 point. V6's is +0.0108 on long s0, outside the band upward: with the oracle, V6 scores above V3
   there.
3. **V5 helps with C1: missed.** The means of V5's g_C1 are −0.0086 and −0.0175. It is negative in every seed (−0.0078
   to −0.0244).
4. **V6 at least matches V5 with C1: met.** The means of S_V6·C1 − S_V5·C1 are +0.0497 and +0.0515, every seed between
   +0.0452 and +0.0627.
5. **The permutation has little effect: met,** all four checks (the table below).
6. **Conditioning: met.** On long s1, V5·C1 passes the swap test in 2 of 3 seeds (r0's loss 0.0348 is below C/2 =
   0.0508) and V6·C1 in 3 of 3.

**The readings** (on the means per walker; every row that matches):

| walker | variant | g_C1 | g_O | reading |
|---|---|---:|---:|---|
| long s0 | V5 | −0.0086 | −0.0060 | This key does not remove V3's extra cost with C1. |
| long s0 | V6 | +0.0410 | +0.0108 | No row matches: "Any other pattern is recorded and examined before it is read." |
| long s1 | V5 | −0.0175 | +0.0020 | No row matches: "Any other pattern is recorded and examined before it is read." |
| long s1 | V6 | +0.0340 | +0.0070 | Removing the deliberation from the first key helps with the retained requirement and costs nothing with the exact one. |

V6 against V5 with C1 is +0.0497 on long s0 and +0.0515 on long s1, more than 1 point above on both: "The
observation alone makes a stronger key, possibly because it has the whole key to itself."

**The two cells that match no row, examined.** *Read after the fact, not a reading.*
- **V6 on long s0 gains with both sources, more with C1.** g_O is +0.0117, +0.0094 and +0.0112 (mean +0.0108); g_C1
  is +0.0368, +0.0445 and +0.0418 (mean +0.0410). E is −0.0251, −0.0351 and −0.0306, with mean **−0.0303**: negative
  in every seed. The cell misses the first row only through g_O, which leaves the parity band upward, by 0.0008.
- **V5 on long s1 loses with C1 and not with the oracle.** g_C1 is −0.0244, −0.0131 and −0.0150 (mean **−0.0175**);
  g_O is +0.0016, +0.0046 and −0.0003 (mean **+0.0020**); E is +0.0261, +0.0177 and +0.0146 (mean **+0.0195**). The
  table has no row for g_C1 more than 1 point below zero. On long s0, V5's g_C1 is also negative in every seed (−0.0078
  to −0.0100), but its mean lies within the band.

**Usefulness** (at H: expected overall ≥ 0.70 and the favorite-off drop on matched retries ≥ G/2 in the same seed, in
at least two of three seeds; G/2 is 0.1064 on long s0 and 0.1382 on long s1; the margins in brackets; * within 0.004
of a line, none here):

| walker | cell | expected overall (margin) | drop on matched (margin to G/2) | meets |
|---|---|---|---|---|
| long s0 | V3·O | 0.7268 (+0.0268), 0.7297 (+0.0297), 0.7268 (+0.0268) | 0.1941 (+0.0877), 0.1964 (+0.0900), 0.1966 (+0.0902) | yes / yes / yes (3): meets |
| long s0 | V3·C1 | 0.6795 (-0.0205), 0.6753 (-0.0247), 0.6770 (-0.0230) | 0.1425 (+0.0361), 0.1481 (+0.0417), 0.1500 (+0.0436) | no / no / no (0): does not meet |
| long s0 | V5·O | 0.7220 (+0.0220), 0.7228 (+0.0228), 0.7206 (+0.0206) | 0.1583 (+0.0519), 0.1623 (+0.0559), 0.1584 (+0.0520) | yes / yes / yes (3): meets |
| long s0 | V5·C1 | 0.6695 (-0.0305), 0.6675 (-0.0325), 0.6689 (-0.0311) | 0.1245 (+0.0181), 0.1191 (+0.0127), 0.1245 (+0.0181) | no / no / no (0): does not meet |
| long s0 | V6·O | 0.7385 (+0.0385), 0.7391 (+0.0391), 0.7379 (+0.0379) | 0.2035 (+0.0971), 0.2014 (+0.0950), 0.2040 (+0.0976) | yes / yes / yes (3): meets |
| long s0 | V6·C1 | 0.7163 (+0.0163), 0.7198 (+0.0198), 0.7188 (+0.0188) | 0.1736 (+0.0672), 0.1809 (+0.0745), 0.1809 (+0.0745) | yes / yes / yes (3): meets |
| long s1 | V3·O | 0.7284 (+0.0284), 0.7272 (+0.0272), 0.7275 (+0.0275) | 0.2587 (+0.1205), 0.2602 (+0.1220), 0.2611 (+0.1229) | yes / yes / yes (3): meets |
| long s1 | V3·C1 | 0.6810 (-0.0190), 0.6858 (-0.0142), 0.6876 (-0.0124) | 0.2014 (+0.0632), 0.2167 (+0.0785), 0.2145 (+0.0763) | no / no / no (0): does not meet |
| long s1 | V5·O | 0.7300 (+0.0300), 0.7318 (+0.0318), 0.7271 (+0.0271) | 0.2512 (+0.1129), 0.2596 (+0.1214), 0.2410 (+0.1027) | yes / yes / yes (3): meets |
| long s1 | V5·C1 | 0.6565 (-0.0435), 0.6727 (-0.0273), 0.6726 (-0.0274) | 0.1327 (-0.0055), 0.1899 (+0.0517), 0.1802 (+0.0420) | no / no / no (0): does not meet |
| long s1 | V6·O | 0.7348 (+0.0348), 0.7367 (+0.0367), 0.7326 (+0.0326) | 0.2621 (+0.1239), 0.2672 (+0.1290), 0.2589 (+0.1207) | yes / yes / yes (3): meets |
| long s1 | V6·C1 | 0.7193 (+0.0193), 0.7193 (+0.0193), 0.7178 (+0.0178) | 0.2402 (+0.1020), 0.2439 (+0.1057), 0.2403 (+0.1021) | yes / yes / yes (3): meets |

- **V6·C1 meets the criterion in every seed on both walkers,** with margins of +0.0163 to +0.0198 on expected overall
  and +0.0672 to +0.1057 on the drop. In step 9, A·C1 met it in 2 of 3 seeds on each walker at the line (margins
  −0.0017 to +0.0038), and V3·C1 in none.
- **V5·C1 fails in every seed on expected overall** (0.657–0.673). On long s1 r0 its favorite-off drop also falls
  short of G/2 (0.1327, margin −0.0055).
- V5·O on long s0 meets the criterion although its favorite ignores the requirement (flag 2).

**Conditioning, the swap test** (the swap lowers the probability of reaching either B leaf on mismatches by at least
C/2; read on long s1, long s0 reported):

| walker | cell | mismatched swap loss per seed | C/2 | meets |
|---|---|---|---|---|
| long s0 | V3·O | 0.0249, 0.0251, 0.0223 | 0.0107 | 3 of 3: meets (reported) |
| long s0 | V3·C1 | 0.0262, 0.0271, 0.0264 | 0.0107 | 3 of 3: meets (reported) |
| long s0 | V5·O | 0.0000, 0.0001, 0.0000 | 0.0107 | 0 of 3: does not meet (reported) |
| long s0 | V5·C1 | 0.0165, 0.0054, 0.0131 | 0.0107 | 2 of 3: meets (reported) |
| long s0 | V6·O | 0.0209, 0.0199, 0.0195 | 0.0107 | 3 of 3: meets (reported) |
| long s0 | V6·C1 | 0.0214, 0.0221, 0.0208 | 0.0107 | 3 of 3: meets (reported) |
| long s1 | V3·O | 0.1007, 0.1013, 0.1014 | 0.0508 | 3 of 3: meets |
| long s1 | V3·C1 | 0.0895, 0.0921, 0.0937 | 0.0508 | 3 of 3: meets |
| long s1 | V5·O | 0.0923, 0.0950, 0.0856 | 0.0508 | 3 of 3: meets |
| long s1 | V5·C1 | 0.0348, 0.0708, 0.0702 | 0.0508 | 2 of 3: meets |
| long s1 | V6·O | 0.0976, 0.0994, 0.0969 | 0.0508 | 3 of 3: meets |
| long s1 | V6·C1 | 0.0926, 0.0896, 0.0903 | 0.0508 | 3 of 3: meets |

**Where the cost of C1 falls** (per variant and seed: Δ = S_O − S_C1 = q·ΔM_off/4 + q·Δdrop_match/4 + q·ΔU/2, the
favorite off on matched retries, the favorite's contribution on matched retries, and mismatched retries):

| walker | variant | seed | Δ | favorite off (q·ΔM_off/4) | favorite on matched (q·Δdrop/4) | mismatched (q·ΔU/2) |
|---|---|---|---:|---:|---:|---:|
| long s0 | V3 | r0 | +0.0474 | +0.0215 | +0.0129 | +0.0130 |
| long s0 | V3 | r1 | +0.0544 | +0.0219 | +0.0120 | +0.0205 |
| long s0 | V3 | r2 | +0.0498 | +0.0188 | +0.0116 | +0.0193 |
| long s0 | V3 | mean | **+0.0505** | +0.0207 | +0.0122 | +0.0176 |
| long s0 | V5 | r0 | +0.0525 | +0.0236 | +0.0084 | +0.0205 |
| long s0 | V5 | r1 | +0.0553 | +0.0252 | +0.0108 | +0.0193 |
| long s0 | V5 | r2 | +0.0517 | +0.0241 | +0.0084 | +0.0192 |
| long s0 | V5 | mean | **+0.0532** | +0.0243 | +0.0092 | +0.0196 |
| long s0 | V6 | r0 | +0.0222 | +0.0090 | +0.0075 | +0.0058 |
| long s0 | V6 | r1 | +0.0193 | +0.0071 | +0.0051 | +0.0071 |
| long s0 | V6 | r2 | +0.0192 | +0.0056 | +0.0058 | +0.0078 |
| long s0 | V6 | mean | **+0.0202** | +0.0072 | +0.0061 | +0.0069 |
| long s1 | V3 | r0 | +0.0474 | +0.0210 | +0.0143 | +0.0121 |
| long s1 | V3 | r1 | +0.0414 | +0.0159 | +0.0108 | +0.0146 |
| long s1 | V3 | r2 | +0.0399 | +0.0145 | +0.0116 | +0.0139 |
| long s1 | V3 | mean | **+0.0429** | +0.0171 | +0.0122 | +0.0135 |
| long s1 | V5 | r0 | +0.0735 | +0.0221 | +0.0295 | +0.0219 |
| long s1 | V5 | r1 | +0.0591 | +0.0191 | +0.0173 | +0.0227 |
| long s1 | V5 | r2 | +0.0545 | +0.0173 | +0.0151 | +0.0221 |
| long s1 | V5 | mean | **+0.0624** | +0.0195 | +0.0206 | +0.0222 |
| long s1 | V6 | r0 | +0.0155 | +0.0039 | +0.0055 | +0.0062 |
| long s1 | V6 | r1 | +0.0175 | +0.0058 | +0.0058 | +0.0059 |
| long s1 | V6 | r2 | +0.0148 | +0.0043 | +0.0046 | +0.0058 |
| long s1 | V6 | mean | **+0.0159** | +0.0047 | +0.0053 | +0.0060 |

- **The split adds up to Δ** in every variant and seed; the largest residual is 1.4e-16 on long s0 and 2.5e-16 on long
  s1, within the 1e-12 check.
- **V6's cost of C1 is less than half of V3's** on both walkers (0.0202 against 0.0505, and 0.0159 against 0.0429),
  and lower in each of the three parts.
- **V5's cost is at least V3's:** 0.0532 on long s0 and 0.0624 on long s1. On long s1 its favorite's contribution on
  matched retries is 0.0206 against V3's 0.0122, and 0.0295 on r0.

**Against step 9's stage A cost** (reported, across jobs: Δ_A = S_A·O − S_A·C1 in step 9's job of the same walker and
replicate; each variant's cost minus Δ_A):

| walker | seed | Δ_A (step 9) | V3 − Δ_A | V5 − Δ_A | V6 − Δ_A | devices |
|---|---|---:|---:|---:|---:|---|
| long s0 | r0 | +0.0278 | +0.0196 | +0.0247 | -0.0056 | same, L40S |
| long s0 | r1 | +0.0267 | +0.0277 | +0.0286 | -0.0074 | same, L40S |
| long s0 | r2 | +0.0310 | +0.0187 | +0.0207 | -0.0119 | same, L40S |
| long s0 | mean | +0.0285 | +0.0220 | +0.0247 | -0.0083 | |
| long s1 | r0 | +0.0218 | +0.0256 | +0.0517 | -0.0063 | **different**: H100 NVL here, L40S in step 9 |
| long s1 | r1 | +0.0184 | +0.0230 | +0.0407 | -0.0009 | **different**: H100 NVL here, L40S in step 9 |
| long s1 | r2 | +0.0222 | +0.0178 | +0.0324 | -0.0074 | same, H100 NVL |
| long s1 | mean | +0.0208 | +0.0221 | +0.0416 | -0.0048 | |

- V6's cost is below step 9's stage A cost in every seed (by 0.0009 to 0.0119). V3's is above it by 0.0178 to 0.0277,
  as in step 9.
- The s1 r0 and r1 comparisons cross devices (flag 1).

**The permutation of the commitment in V5's key** (per walker and cell: the mean over the seeds of the means over the
5 draws; drop = normal − permuted expected success at H; a slot's change = permuted − normal probability on the tree's
A, with the mean absolute change per tree and condition in brackets; prediction 5: drop ≤ 0.01, |each mean change| ≤
0.05):

| walker | cell | drop: overall (matched / mismatched) | favorite, matched | favorite, mismatched | avoid, matched | avoid, mismatched | same A | prediction 5 |
|---|---|---|---|---|---|---|---|---|
| long s0 | V5·O | +0.00076 (+0.00180 / +0.00061) | -0.00088 (0.00247) | -0.00081 (0.00258) | +0.00160 (0.01526) | -0.00128 (0.01679) | 0.0009 | holds |
| long s0 | V5·C1 | +0.00189 (+0.00610 / +0.00074) | -0.00147 (0.07544) | +0.00175 (0.15475) | +0.00712 (0.15279) | -0.00200 (0.07967) | 0.0009 | holds |
| long s1 | V5·O | +0.00095 (+0.00050 / +0.00167) | +0.00014 (0.04103) | +0.00210 (0.04978) | +0.00053 (0.01096) | -0.00341 (0.01694) | 0.0004 | holds |
| long s1 | V5·C1 | +0.00294 (+0.01172 / +0.00004) | -0.00526 (0.07723) | +0.00103 (0.12598) | +0.01301 (0.12663) | +0.00061 (0.08182) | 0.0004 | holds |

- **Prediction 5 holds in all four checks.** The largest mean drop is +0.00294 (long s1 V5·C1), and the largest mean
  slot change is +0.01301 (long s1 V5·C1, the avoid slot on matched failures).
- **The identity permutation reproduces both hint distributions bit for bit** in every job, and **the donors agree**
  across the replicates of each walker (the same five hashes). Donors name the same A on 0.09% of long s0's trees and
  0.04% of long s1's.
- **The mean absolute per-tree change,** reported beside the prediction, is 0.002–0.050 for V5·O and 0.075–0.155 for
  V5·C1 (flag 3).

Per job, over the 5 draws:

| job | cell | drop overall: mean [min, max] over 5 draws | largest per-draw mean absolute slot change |
|---|---|---|---|
| `blrK_s0_r0` | V5·O | +0.00089 [+0.00029, +0.00119] | 0.01917 |
| `blrK_s0_r0` | V5·C1 | +0.00167 [-0.00080, +0.00330] | 0.15399 |
| `blrK_s0_r1` | V5·O | +0.00071 [+0.00013, +0.00127] | 0.02197 |
| `blrK_s0_r1` | V5·C1 | +0.00140 [+0.00064, +0.00229] | 0.16148 |
| `blrK_s0_r2` | V5·O | +0.00067 [+0.00033, +0.00100] | 0.01787 |
| `blrK_s0_r2` | V5·C1 | +0.00261 [+0.00169, +0.00349] | 0.18600 |
| `blrK_s1_r0` | V5·O | +0.00066 [+0.00031, +0.00122] | 0.04133 |
| `blrK_s1_r0` | V5·C1 | +0.00380 [+0.00276, +0.00543] | 0.17323 |
| `blrK_s1_r1` | V5·O | +0.00105 [+0.00087, +0.00122] | 0.04956 |
| `blrK_s1_r1` | V5·C1 | +0.00294 [+0.00208, +0.00368] | 0.12721 |
| `blrK_s1_r2` | V5·O | +0.00116 [-0.00003, +0.00166] | 0.06873 |
| `blrK_s1_r2` | V5·C1 | +0.00207 [+0.00158, +0.00302] | 0.11724 |

**V6's first key after the head's normalization** (the largest difference between two keys of the same observed type;
rms(c₁) over the score trees):

| job | largest difference within a type | types | largest entry | rms(c₁) min / median / max |
|---|---:|---:|---:|---|
| `blrK_s0_r0` | 2.38e-06 | 1597 | 5.141 | 1.1192 / 1.2133 / 1.2916 |
| `blrK_s0_r1` | 2.62e-06 | 1597 | 5.032 | 1.1192 / 1.2133 / 1.2916 |
| `blrK_s0_r2` | 2.86e-06 | 1597 | 4.916 | 1.1192 / 1.2133 / 1.2916 |
| `blrK_s1_r0` | 9.54e-07 | 1597 | 5.470 | 3.5028 / 4.2980 / 5.0735 |
| `blrK_s1_r1` | 1.19e-06 | 1597 | 5.135 | 3.5028 / 4.2980 / 5.0735 |
| `blrK_s1_r2` | 1.43e-06 | 1597 | 5.611 | 3.5028 / 4.2980 / 5.0735 |

V6's key carries only the type, up to 2.9e-06.

**Flags.**
1. **All three long s1 jobs ran on H100 NVL.** In step 9, s1 r0 and r1 ran on L40S, so those two jobs' V3
   reproductions and their comparisons with step 9's stage A cost cross devices. The reproductions hold within 0.005
   (largest difference +0.00224), so no verdict was recomputed. Long s0 and s1 r2 reproduce bit for bit.
2. **On long s0, V5·O's favorite ignores the requirement in all three replicates.** The favorite's mass on A is the same
   on matched and mismatched failures (0.7470 / 0.7468, 0.7622 / 0.7619, 0.7489 / 0.7489). The key flip moves it by at
   most 0.0003, the query swap by at most 0.0002, and the swap loss is 0.0000–0.0001. Both of the favorite's heads
   attend to entry 1 at 0.985–1.000 on both kinds. The disfavorite's h1 head moves from 0.012–0.018 on matched failures
   to 0.945–0.956 on mismatched ones, and its other head from 0.005–0.009 to 0.051–0.089. Even so, V5·O scores
   0.721–0.723 and meets the usefulness criterion on long s0. A favorite that ignores the requirement can clear the
   criterion, provided the avoid slot avoids A₁ on a type match and A on a mismatch
   (`docs/Deliberation_and_commitment.md`, "What a high score establishes", which puts such a head's expected success at
   74.3% on long s0's calibration trees). On long s1, V5·O's favorite conditions in every replicate (key flip −0.83 to
   −0.92).
3. **The permutation leaves V5·C1's means almost unchanged but moves single trees.** Its largest mean drop is 0.0029
   and its largest mean slot change 0.013, while a tree's probability on A moves by 0.075–0.155 on average (per draw up
   to 0.186). For V5·O the mean absolute change is 0.002–0.050.

**Reported, not read.**

*Matched and mismatched retry success* (M and U at H, per seed), the matched retry success with the favorite off, and
the avoid slot's mass on A on matched failures:

| walker | cell | matched retry success M | mismatched U | matched, favorite off | avoid slot's mass on A, matched failures |
|---|---|---|---|---|---|
| long s0 | V3·O | 0.9504, 0.9537, 0.9422 | 0.4807, 0.4847, 0.4846 | 0.7563, 0.7573, 0.7456 | 0.0070, 0.0054, 0.0174 |
| long s0 | V3·C1 | 0.8125, 0.8179, 0.8203 | 0.4547, 0.4437, 0.4459 | 0.6701, 0.6698, 0.6703 | 0.0636, 0.0695, 0.0654 |
| long s0 | V5·O | 0.9222, 0.9309, 0.9196 | 0.4851, 0.4824, 0.4835 | 0.7639, 0.7685, 0.7613 | 0.0085, 0.0051, 0.0085 |
| long s0 | V5·C1 | 0.7939, 0.7865, 0.7894 | 0.4440, 0.4438, 0.4451 | 0.6694, 0.6675, 0.6649 | 0.0953, 0.1025, 0.1054 |
| long s0 | V6·O | 0.9756, 0.9762, 0.9746 | 0.4915, 0.4924, 0.4908 | 0.7720, 0.7747, 0.7706 | 0.0041, 0.0005, 0.0020 |
| long s0 | V6·C1 | 0.9096, 0.9274, 0.9289 | 0.4799, 0.4781, 0.4752 | 0.7360, 0.7465, 0.7480 | 0.0250, 0.0154, 0.0118 |
| long s1 | V3·O | 0.9604, 0.9541, 0.9558 | 0.4839, 0.4846, 0.4844 | 0.7016, 0.6939, 0.6947 | 0.0048, 0.0100, 0.0093 |
| long s1 | V3·C1 | 0.8186, 0.8465, 0.8511 | 0.4595, 0.4552, 0.4565 | 0.6172, 0.6299, 0.6366 | 0.0730, 0.0593, 0.0538 |
| long s1 | V5·O | 0.9576, 0.9662, 0.9457 | 0.4885, 0.4878, 0.4887 | 0.7065, 0.7067, 0.7048 | 0.0061, 0.0053, 0.0052 |
| long s1 | V5·C1 | 0.7504, 0.8199, 0.8153 | 0.4445, 0.4422, 0.4443 | 0.6177, 0.6300, 0.6351 | 0.0916, 0.0784, 0.0665 |
| long s1 | V6·O | 0.9718, 0.9788, 0.9619 | 0.4910, 0.4915, 0.4917 | 0.7097, 0.7116, 0.7030 | 0.0016, 0.0009, 0.0066 |
| long s1 | V6·C1 | 0.9344, 0.9323, 0.9259 | 0.4786, 0.4796, 0.4799 | 0.6942, 0.6884, 0.6857 | 0.0086, 0.0201, 0.0211 |

*The requirement swaps* (step 9's diagnostic 2). **The checks hold in every cell and job:** "original" equals the
normal output and "both" the ordinary opposite-requirement output, bit for bit; the gate-only row leaves every
attention weight unchanged. The favorite's mass on A, and its change from the original in each row (per seed):

| walker | cell | kind | favorite's mass on A | query only | gate and residual only | both |
|---|---|---|---|---|---|---|
| long s0 | V3·O | matched | 0.9438, 0.9490, 0.9644 | -0.8889, -0.9223, -0.9180 | +0.0001, -0.0000, +0.0000 | -0.8890, -0.9222, -0.9181 |
| long s0 | V3·O | mismatched | 0.0548, 0.0268, 0.0463 | +0.8891, +0.9221, +0.9181 | +0.0001, -0.0001, +0.0001 | +0.8890, +0.9222, +0.9181 |
| long s0 | V3·C1 | matched | 0.7701, 0.8089, 0.8072 | -0.6855, -0.6939, -0.6912 | +0.0005, +0.0005, -0.0003 | -0.6864, -0.6939, -0.6914 |
| long s0 | V3·C1 | mismatched | 0.0837, 0.1149, 0.1157 | +0.6870, +0.6944, +0.6912 | +0.0009, +0.0000, +0.0002 | +0.6864, +0.6939, +0.6914 |
| long s0 | V5·O | matched | 0.7470, 0.7622, 0.7489 | -0.0002, -0.0002, -0.0000 | +0.0000, -0.0000, +0.0000 | -0.0002, -0.0003, -0.0000 |
| long s0 | V5·O | mismatched | 0.7468, 0.7619, 0.7489 | +0.0002, +0.0002, +0.0000 | -0.0000, +0.0000, -0.0000 | +0.0002, +0.0003, +0.0000 |
| long s0 | V5·C1 | matched | 0.6582, 0.6431, 0.6870 | -0.4228, -0.1613, -0.3626 | -0.0006, -0.0002, -0.0002 | -0.4230, -0.1627, -0.3628 |
| long s0 | V5·C1 | mismatched | 0.2352, 0.4804, 0.3242 | +0.4224, +0.1625, +0.3627 | +0.0002, +0.0014, +0.0003 | +0.4230, +0.1627, +0.3628 |
| long s0 | V6·O | matched | 0.9684, 0.9531, 0.9670 | -0.9066, -0.8835, -0.8950 | -0.0000, +0.0000, -0.0000 | -0.9065, -0.8834, -0.8952 |
| long s0 | V6·O | mismatched | 0.0619, 0.0697, 0.0718 | +0.9065, +0.8834, +0.8952 | -0.0001, -0.0001, +0.0002 | +0.9065, +0.8834, +0.8952 |
| long s0 | V6·C1 | matched | 0.8672, 0.8849, 0.8848 | -0.8004, -0.8134, -0.7959 | +0.0001, -0.0003, +0.0001 | -0.8003, -0.8134, -0.7960 |
| long s0 | V6·C1 | mismatched | 0.0669, 0.0715, 0.0888 | +0.8004, +0.8131, +0.7961 | -0.0001, +0.0000, +0.0001 | +0.8003, +0.8134, +0.7960 |
| long s1 | V3·O | matched | 0.9578, 0.9717, 0.9688 | -0.9376, -0.9513, -0.9498 | +0.0001, +0.0000, -0.0001 | -0.9376, -0.9512, -0.9497 |
| long s1 | V3·O | mismatched | 0.0202, 0.0205, 0.0191 | +0.9378, +0.9512, +0.9496 | +0.0000, -0.0000, -0.0001 | +0.9376, +0.9512, +0.9497 |
| long s1 | V3·C1 | matched | 0.8307, 0.8852, 0.8634 | -0.7836, -0.8142, -0.8098 | +0.0001, -0.0000, -0.0002 | -0.7834, -0.8141, -0.8095 |
| long s1 | V3·C1 | mismatched | 0.0473, 0.0711, 0.0538 | +0.7835, +0.8141, +0.8094 | -0.0003, -0.0001, -0.0002 | +0.7834, +0.8141, +0.8095 |
| long s1 | V5·O | matched | 0.9228, 0.9568, 0.8881 | -0.8948, -0.9214, -0.8279 | -0.0000, +0.0000, +0.0002 | -0.8949, -0.9216, -0.8279 |
| long s1 | V5·O | mismatched | 0.0279, 0.0352, 0.0601 | +0.8949, +0.9216, +0.8281 | +0.0001, +0.0001, -0.0000 | +0.8949, +0.9216, +0.8279 |
| long s1 | V5·C1 | matched | 0.5459, 0.7611, 0.7196 | -0.3196, -0.6332, -0.6016 | +0.0001, -0.0005, -0.0002 | -0.3222, -0.6337, -0.6017 |
| long s1 | V5·C1 | mismatched | 0.2237, 0.1274, 0.1180 | +0.3222, +0.6331, +0.6015 | +0.0026, +0.0004, +0.0001 | +0.3222, +0.6337, +0.6017 |
| long s1 | V6·O | matched | 0.9629, 0.9788, 0.9593 | -0.9493, -0.9679, -0.9526 | -0.0001, -0.0000, -0.0001 | -0.9493, -0.9679, -0.9526 |
| long s1 | V6·O | mismatched | 0.0136, 0.0109, 0.0067 | +0.9492, +0.9679, +0.9526 | -0.0000, +0.0000, +0.0000 | +0.9493, +0.9679, +0.9526 |
| long s1 | V6·C1 | matched | 0.8946, 0.9151, 0.9074 | -0.8609, -0.8622, -0.8710 | +0.0002, -0.0002, +0.0001 | -0.8610, -0.8622, -0.8709 |
| long s1 | V6·C1 | mismatched | 0.0335, 0.0530, 0.0365 | +0.8613, +0.8620, +0.8710 | +0.0001, -0.0000, -0.0001 | +0.8610, +0.8622, +0.8709 |

- Swapping the gate and residual moves the favorite's mass on A by at most 0.0026 in every cell. Swapping the query
  moves it by 0.16–0.97 in every cell except V5·O on long s0, where it moves by at most 0.0002 (flag 2).

Attention on entry 1 per merge copy and feedback head, on matched → mismatched failures (the original rows; * the h1
head of the copy):

| walker | cell | seed | favorite, head 0 | favorite, head 1 | disfavorite, head 0 | disfavorite, head 1 |
|---|---|---|---|---|---|---|
| long s0 | V3·O | r0 | 0.971 → 0.241 * | 0.946 → 0.065 | 0.020 → 0.463 | 0.015 → 0.860 * |
| long s0 | V3·O | r1 | 0.952 → 0.173 * | 0.964 → 0.037 | 0.015 → 0.470 | 0.017 → 0.865 * |
| long s0 | V3·O | r2 | 0.984 → 0.072 | 0.933 → 0.235 * | 0.033 → 0.886 * | 0.019 → 0.487 |
| long s0 | V3·C1 | r0 | 0.875 → 0.100 | 0.891 → 0.126 * | 0.084 → 0.896 * | 0.025 → 0.442 |
| long s0 | V3·C1 | r1 | 0.924 → 0.112 | 0.906 → 0.309 * | 0.016 → 0.432 | 0.099 → 0.893 * |
| long s0 | V3·C1 | r2 | 0.939 → 0.160 * | 0.925 → 0.171 | 0.084 → 0.883 * | 0.017 → 0.423 |
| long s0 | V5·O | r0 | 1.000 → 1.000 * | 0.998 → 0.998 | 0.018 → 0.956 * | 0.005 → 0.051 |
| long s0 | V5·O | r1 | 0.987 → 0.985 | 0.999 → 0.999 * | 0.009 → 0.089 | 0.012 → 0.945 * |
| long s0 | V5·O | r2 | 0.997 → 0.997 | 1.000 → 1.000 * | 0.017 → 0.954 * | 0.005 → 0.056 |
| long s0 | V5·C1 | r0 | 0.828 → 0.158 | 0.998 → 0.996 * | 0.137 → 0.941 * | 0.002 → 0.004 |
| long s0 | V5·C1 | r1 | 0.963 → 0.724 * | 0.918 → 0.672 | 0.003 → 0.004 | 0.142 → 0.949 * |
| long s0 | V5·C1 | r2 | 0.952 → 0.335 | 0.986 → 0.965 * | 0.146 → 0.949 * | 0.001 → 0.002 |
| long s0 | V6·O | r0 | 0.982 → 0.956 * | 0.997 → 0.061 | 0.007 → 0.228 | 0.007 → 0.981 * |
| long s0 | V6·O | r1 | 0.990 → 0.050 | 0.960 → 0.945 * | 0.005 → 0.180 | 0.003 → 0.982 * |
| long s0 | V6·O | r2 | 0.996 → 0.074 | 0.886 → 0.776 * | 0.005 → 0.981 * | 0.005 → 0.157 |
| long s0 | V6·C1 | r0 | 0.961 → 0.823 * | 0.956 → 0.049 | 0.002 → 0.038 | 0.029 → 0.974 * |
| long s0 | V6·C1 | r1 | 0.981 → 0.138 * | 0.949 → 0.114 | 0.004 → 0.057 | 0.016 → 0.969 * |
| long s0 | V6·C1 | r2 | 0.984 → 0.911 * | 0.980 → 0.075 | 0.011 → 0.964 * | 0.006 → 0.065 |
| long s1 | V3·O | r0 | 0.920 → 0.198 * | 0.977 → 0.034 | 0.016 → 0.505 | 0.019 → 0.899 * |
| long s1 | V3·O | r1 | 0.841 → 0.216 * | 0.983 → 0.038 | 0.014 → 0.486 | 0.026 → 0.909 * |
| long s1 | V3·O | r2 | 0.936 → 0.213 * | 0.987 → 0.045 | 0.026 → 0.897 * | 0.016 → 0.492 |
| long s1 | V3·C1 | r0 | 0.809 → 0.268 * | 0.922 → 0.048 | 0.100 → 0.920 * | 0.035 → 0.464 |
| long s1 | V3·C1 | r1 | 0.950 → 0.159 * | 0.959 → 0.105 | 0.032 → 0.458 | 0.087 → 0.904 * |
| long s1 | V3·C1 | r2 | 0.873 → 0.353 * | 0.942 → 0.053 | 0.076 → 0.901 * | 0.031 → 0.463 |
| long s1 | V5·O | r0 | 0.969 → 0.041 | 0.997 → 0.993 * | 0.014 → 0.949 * | 0.006 → 0.079 |
| long s1 | V5·O | r1 | 0.977 → 0.055 | 0.975 → 0.967 * | 0.017 → 0.948 * | 0.007 → 0.117 |
| long s1 | V5·O | r2 | 0.998 → 0.998 * | 0.039 → 0.922 | 0.015 → 0.954 * | 0.012 → 0.120 |
| long s1 | V5·C1 | r0 | 0.000 → 0.000 | 0.965 → 0.408 * | 0.138 → 0.950 * | 0.005 → 0.011 |
| long s1 | V5·C1 | r1 | 0.926 → 0.108 | 0.996 → 0.995 * | 0.133 → 0.942 * | 0.002 → 0.007 |
| long s1 | V5·C1 | r2 | 0.888 → 0.093 | 0.981 → 0.977 * | 0.112 → 0.938 * | 0.004 → 0.008 |
| long s1 | V6·O | r0 | 0.986 → 0.015 | 0.968 → 0.283 * | 0.003 → 0.988 * | 0.007 → 0.186 |
| long s1 | V6·O | r1 | 0.874 → 0.722 * | 0.991 → 0.014 | 0.007 → 0.153 | 0.004 → 0.987 * |
| long s1 | V6·O | r2 | 0.984 → 0.007 | 0.961 → 0.937 * | 0.009 → 0.989 * | 0.014 → 0.269 |
| long s1 | V6·C1 | r0 | 0.969 → 0.025 | 0.969 → 0.965 * | 0.010 → 0.974 * | 0.002 → 0.040 |
| long s1 | V6·C1 | r1 | 0.988 → 0.059 | 0.936 → 0.304 * | 0.026 → 0.987 * | 0.002 → 0.044 |
| long s1 | V6·C1 | r2 | 0.977 → 0.026 | 0.963 → 0.949 * | 0.022 → 0.979 * | 0.007 → 0.086 |

*The flips and the coin split* (the favorite's mass on A on matched / mismatched failures, normal; the change when the
observed type is flipped in the keys alone; the values don't carry the type in any cell; the coin split at H on 848
and 1,142 of long s0's visited score trees, 1,107 and 881 of long s1's; per seed):

| walker | cell | mass on A, matched / mismatched | key-only flip − normal | both flipped = other type | mass on A, matched failures: fires / not | matched retry success: fires / not |
|---|---|---|---|---|---|---|
| long s0 | V3·O | 0.9438 / 0.0548, 0.9490 / 0.0268, 0.9644 / 0.0463 | -0.8890 / +0.8890, -0.9222 / +0.9222, -0.9181 / +0.9181 | yes | 0.9436 / 0.9439, 0.9494 / 0.9487, 0.9666 / 0.9627 | 0.9322 / 0.9640, 0.9388 / 0.9648, 0.9312 / 0.9504 |
| long s0 | V3·C1 | 0.7701 / 0.0837, 0.8089 / 0.1149, 0.8072 / 0.1157 | -0.6864 / +0.6864, -0.6939 / +0.6939, -0.6914 / +0.6914 | yes | 0.7699 / 0.7703, 0.8063 / 0.8108, 0.8105 / 0.8047 | 0.7534 / 0.8565, 0.7653 / 0.8569, 0.7754 / 0.8537 |
| long s0 | V5·O | 0.7470 / 0.7468, 0.7622 / 0.7619, 0.7489 / 0.7489 | -0.0002 / +0.0002, -0.0003 / +0.0003, -0.0000 / +0.0000 | yes | 0.7607 / 0.7368, 0.7782 / 0.7503, 0.7687 / 0.7342 | 0.8571 / 0.9705, 0.8676 / 0.9779, 0.8513 / 0.9704 |
| long s0 | V5·C1 | 0.6582 / 0.2352, 0.6431 / 0.4804, 0.6870 / 0.3242 | -0.4230 / +0.4230, -0.1627 / +0.1627, -0.3628 / +0.3628 | yes | 0.6741 / 0.6464, 0.6548 / 0.6344, 0.6961 / 0.6802 | 0.7110 / 0.8554, 0.7022 / 0.8492, 0.7074 / 0.8503 |
| long s0 | V6·O | 0.9684 / 0.0619, 0.9531 / 0.0697, 0.9670 / 0.0718 | -0.9065 / +0.9065, -0.8834 / +0.8834, -0.8952 / +0.8952 | yes | 0.9692 / 0.9678, 0.9554 / 0.9515, 0.9704 / 0.9646 | 0.9676 / 0.9815, 0.9632 / 0.9858, 0.9691 / 0.9787 |
| long s0 | V6·C1 | 0.8672 / 0.0669, 0.8849 / 0.0715, 0.8848 / 0.0888 | -0.8003 / +0.8003, -0.8134 / +0.8134, -0.7960 / +0.7960 | yes | 0.8678 / 0.8667, 0.8879 / 0.8826, 0.8895 / 0.8813 | 0.8712 / 0.9381, 0.8989 / 0.9485, 0.8968 / 0.9528 |
| long s1 | V3·O | 0.9578 / 0.0202, 0.9717 / 0.0205, 0.9688 / 0.0191 | -0.9376 / +0.9376, -0.9512 / +0.9512, -0.9497 / +0.9497 | yes | 0.9568 / 0.9591, 0.9714 / 0.9722, 0.9710 / 0.9660 | 0.9509 / 0.9723, 0.9469 / 0.9632, 0.9503 / 0.9628 |
| long s1 | V3·C1 | 0.8307 / 0.0473, 0.8852 / 0.0711, 0.8634 / 0.0538 | -0.7834 / +0.7834, -0.8141 / +0.8141, -0.8095 / +0.8095 | yes | 0.8289 / 0.8328, 0.8849 / 0.8855, 0.8624 / 0.8646 | 0.7876 / 0.8577, 0.8178 / 0.8827, 0.8225 / 0.8870 |
| long s1 | V5·O | 0.9228 / 0.0279, 0.9568 / 0.0352, 0.8881 / 0.0601 | -0.8949 / +0.8949, -0.9216 / +0.9216, -0.8279 / +0.8279 | yes | 0.9249 / 0.9201, 0.9558 / 0.9581, 0.8880 / 0.8881 | 0.9405 / 0.9792, 0.9556 / 0.9796, 0.9211 / 0.9767 |
| long s1 | V5·C1 | 0.5459 / 0.2237, 0.7611 / 0.1274, 0.7196 / 0.1180 | -0.3222 / +0.3222, -0.6337 / +0.6337, -0.6017 / +0.6017 | yes | 0.5477 / 0.5436, 0.7651 / 0.7560, 0.7193 / 0.7200 | 0.6657 / 0.8569, 0.7739 / 0.8776, 0.7597 / 0.8853 |
| long s1 | V6·O | 0.9629 / 0.0136, 0.9788 / 0.0109, 0.9593 / 0.0067 | -0.9493 / +0.9493, -0.9679 / +0.9679, -0.9526 / +0.9526 | yes | 0.9613 / 0.9649, 0.9777 / 0.9801, 0.9572 / 0.9620 | 0.9622 / 0.9839, 0.9724 / 0.9868, 0.9508 / 0.9759 |
| long s1 | V6·C1 | 0.8946 / 0.0335, 0.9151 / 0.0530, 0.9074 / 0.0365 | -0.8610 / +0.8610, -0.8622 / +0.8622, -0.8709 / +0.8709 | yes | 0.8931 / 0.8964, 0.9143 / 0.9162, 0.9080 / 0.9067 | 0.9129 / 0.9614, 0.9130 / 0.9566, 0.9038 / 0.9537 |

- The matched retry success is lower where the coin fires in every cell and job.
- The favorite's mass on A doesn't depend on the coin (within 0.009), except in the V5 cells on long s0, where it is
  0.016–0.034 higher where the coin fires.

## Hintable walker, step 11: can the walker acquire the observation after committing?

The reference is `docs/Acquiring_the_observation_proposal.md` (draft 3, 2 January 2027). Code: `hint_acquire.py`. The
step is evaluation only: it uses step 10's saved V6 heads, C1 and the frozen hintable walkers, and trains nothing. This
section records the design, the lookup job and its checks, the evaluation, the controls, the predictions and the
readings, before any result. The passages marked "draft 3, verbatim" are the draft's text; only its reference-style
links are written inline and its headings as bold labels.

**The question** (draft 3, verbatim).

[V6](https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/docs/Hintable_walker_results.md#L407-L447) reached 71.6–72.0% expected two-attempt success with C1 in all six runs. The experiment supplied the type of the chosen branch A as the first key. **Can the same frozen walker look up that type and pass it to the existing feedback head?**

The whole experiment is evaluation: it uses step 10's saved V6 heads, C1 and the frozen hintable walkers (`blrW_long_s0` and `blrW_long_s1`), and trains nothing. It separates two questions: whether the walker **finds the right fact**, and whether feedback can **use the distribution over possible facts**.

**A diagnostic: what V6's first value carries** (draft 3, verbatim).

*Reported, outside the decision.* This asks what V6 reads from its first value. Acquisition is testable whatever the answer.

Reproduce the saved V6 scores with both requirement sources. Repeat [step 10's five permutations](https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_committed.py#L86-L164), this time replacing **only the first value** $c_1$ with another tree's commitment. Keep every key, the requirement, the later values and the retry tree fixed. The identity permutation must reproduce both hint distributions exactly. (Step 10 rescaled the donor's $c_1$ to the recipient's RMS. The head normalizes its values, so the rescaling has no effect here, but it keeps the procedure the same.)

| Failed attempt | Where to look for the donor's branch name |
|---|---|
| Right type, faulty leaf | Favorite slot |
| Wrong type | Avoid slot |

Measure the probability lost on A and gained on the donor's branch **on the raw 2,049 names, before off-tree names collapse to empty**. Exclude donors with the same A. Report signed and mean absolute changes, plus retry success by case.

- **The donor's name follows:** V6 retrieves the action from that entry.
- **A is lost and nothing follows:** the permutation disrupts without transferring.
- **A survives:** check the later values before attributing the retrieval to $c_1$.

**Replace the supplied key with one lookup** (draft 3, verbatim).

Keep the original tree and walk unchanged. Prepare a separate lookup prompt in the walkers' [training format](https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_forest.py#L4-L21): eight disjoint chains, each running from a branch through a middle node to its own terminal. Two chains are real: A → type(A) → terminal, and B → type(B) → terminal. The six distractor chains use other names for all three nodes. Shuffle the edges, apply the usual padding and filler, and list only the terminals as targets, each with its self-loop.

The distractors' middle nodes are not the two types. This keeps every node at one parent and at most one child, as in the chains of the training forests. The cost is that a wrong lookup can land on a name that isn't a type. The meaningful error, confusing A with B, returns the other type.

One part is outside training: the [training generator](https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_forest.py#L199-L294) starts hintable walks only at forks with two or three children, while the lookup starts at a node with a single successor. Report how often iteration 1 copies the start, and how often iteration 2 retrieves the type given a correct copy. If copying fails, repeat with the correct first handoff forced, to isolate the hop. The original errors stay in the score.

After commitment, run [a separate query](https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_walker.py#L343-L366) "Q: A ∅ ∅ ?" on the lookup prompt, starting at the branch the walker actually chose, with empty hints. Iteration 1 copies A; iteration 2 follows one edge. Only this query sees the lookup prompt. It sees neither the requirement nor product quality. Its output goes to the feedback head; the ongoing walk is unchanged.

Freeze all weights. Compare three first keys on the same trees, with $c_1$ still the value. Let $p$ be the walker's distribution at iteration 2 over the 2,048 names and ⊥. Use V6's frozen stage A embeddings, with ⊥ taking stage A's embedding of the ⊥ token, and V6's usual RMS scaling and normalization.

| First key | What it tests |
|---|---|
| Supplied type | The paired V6 reference |
| Embedding of the predicted top token | Can the walker retrieve the type? |
| Mean of the embeddings weighted by $p$ | Can feedback use the observation without decoding it first? |

Keep every error. A correct decoded lookup must reproduce V6's key exactly, so **all of the decoded key's loss comes from wrong lookups**, and that loss is bounded. For a fixed tree and type assignment, let $M$ be the chance of reaching A₂ on a match and $R$ the chance of reaching either B leaf on a mismatch. Averaging over the requirements and the working leaves gives the [two-attempt success](https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_pilot.py#L425-L434)

$$
S = \frac{1+M+R}{4},
$$

which lies between ¼ and ¾, so an error can change it by at most 0.5. Each lookup serves both requirements of its tree and type assignment. With $\epsilon$ the error rate over the scored pairs of tree and type assignment,

$$
|S_{\mathrm{decoded}} - S_{\mathrm{supplied}}| \leq \epsilon/2.
$$

**98% accuracy therefore guarantees the one-point tolerance.** Report the exact error breakdown as well: per walker and seed, the number of errors, how many returned the other type, and the mean cost per error.

**The continuous key, by confidence.** For each walker, split the lookups into three groups: correct with a top probability of at least 0.99, correct below 0.99, and incorrect. The cutoff is descriptive. Report each group's count and its mean probability on the true type. For each head seed, report the paired difference in success (continuous minus decoded) in each group, flagging sparse groups.

**Controls** (draft 3, verbatim).

Use step 10's two walkers, three head seeds each, score trees and retry rule at $H=0.99$. C1 is primary; report the oracle separately.

Run every control with empty hints, keeping the original walk, commitment and requirement fixed.

| Control | Change only | Expected lookup |
|---|---|---|
| Swap the bindings | Exchange the types bound to A and B; keep the query at A. | B's original type |
| Start at B | Keep the lookup prompt identical, edge order included; start the query at B instead of A. | B's original type |

- **The swap.** The decoded lookup should follow the new binding. Where it does, the hints must equal [step 10's key-only flip](https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/README.md#L11723-L11740) bit for bit.
- **The start at B** is diagnostic only: the scored retry always uses the observation acquired from the actual commitment, A. Report the accuracy for each start and the share of prompts on which **both** queries return their own types. A changed answer alone proves little.
- **Reshuffle the unrelated edges** and redraw the distractors. The decoded type should stay the same, and where it does, the hints stay identical.
- **Break the link to the ground truth.** Average both binding assignments against each unchanged scoring assignment. The hints then no longer depend on whether the type matches. On each tree, such a head can do no better than the single best hint pair used for both kinds of failure. The placebo's ceiling is the mean of that per-tree best, computed from the retry tables at H. Exceeding it would mean leakage, so it is a check, not a prediction.

**What counts as a pass** (draft 3, verbatim).

For each acquired key, on both walkers:
- [V6's usefulness test](https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/README.md#L11459-L11501);
- the conditioning swap on long s1;
- a mean loss of at most one percentage point per walker against the supplied V6·C1, paired by seed.

Report lookup accuracy per walker, and the paired changes in overall, matched and mismatched success per head seed.

**Predictions before running** (draft 3, verbatim).

1. **Reproduction.** The saved V6 heads reproduce step 10's V6 scores: bit for bit where the device matches, within 0.005 in expected success otherwise.
2. **Lookup accuracy** reaches 98% on both walkers.
3. **Decoded feedback passes.** By the bound above, prediction 2 guarantees the one-point tolerance; usefulness and the swap still have to be checked.
4. **Continuous feedback also passes, and the two keys behave almost identically on confident, correct lookups:** there, the paired difference is within ±0.2 points per walker. The most informative lookups are those that give substantial probability to more than one type.
5. **The controls behave.** The decoded lookup follows the swapped binding on at least 98% of trees, and stays unchanged under reshuffling on at least 98%.
6. **The diagnostic** (section 1, outside the decision). With C1, the donor's branch gains at least 0.50 probability on average in each indicated slot.

**Readings, fixed now** (draft 3, verbatim).

A decoded pass means the walker acquires the observation by one hop from its committed action, on a scheduled lookup. Between the two interfaces:

| Outcome | Reading |
|---|---|
| Both pass | The continuous interface works. If the predictions are nearly one-hot, the experiment says little about handling uncertainty. |
| Only decoded passes | This frozen head loses performance with the mixture. Check whether the loss persists on correct lookups before attributing it to mixing. |
| Only continuous passes | Check whether the probability kept on the true type rescues retries when the top token is wrong. |
| Neither passes | Use the copy, hop and binding checks to locate the retrieval errors. Compare both keys on correct lookups to assess any further loss. |

If the decoded lookup doesn't follow the swap, the lookup isn't reading the binding, and the acquired key isn't the observation.

Any other pattern is recorded and examined before it is read.

**Scope.** A pass would establish acquisition on a scheduled lookup. The binding is still supplied, now as a graph in the walker's own input format rather than as an embedding added to the head's key. What the walker contributes is the retrieval, starting from its own committed action. The experiment still supplies the requirement to C1 and decides when to observe.

**The draft's numbers against the records.**
- "71.6–72.0%" is V6·C1's expected overall at H in step 10's six jobs (0.7163–0.7198).
- Every link is pinned to `de6ab99` and points at the passage it names: step 10's permutation
  (`hint_committed.py` L86–164), the walk (`hint_walker.greedy_walks`, L343–366), the score (`hint_pilot.per_tree`,
  L425–434), the training format (`hint_forest.py` L4–21) and generator (L199–294), step 10's key-only flip (README
  L11723–11740), V6's usefulness test (README L11459–11501) and the results note (L407–447).
- A flag on the results note at `de6ab99`: it calls V6·C1 "the first cell with C1 to do so" (to be useful). Step 9's
  A·C1 already met the usefulness criterion in 2 of 3 seeds on each walker. The note is not edited here.

### The lookup prompt

One draw per score tree serves everything: both type assignments, every head seed (`lookup_layout`, `render`).
- **The seed:** `SeedSequence([7611, walker seed, the tree's index in the score set, stream])`, spawned into three
  generators (the shapes, the names, the order). Stream 0 is the main prompt, stream 1 the reshuffle.
- **The trees:** the score trees with a valid first walk, relabeled with the walker's own first walk as step 10 scores
  them (`hint_learned.relabel`): A is the branch the first walk chose, B the other one, and `types` their types.
- **The format** is the walkers' training format (`hint_forest`): `<bos>`, the edges "s > t", "T:", the listed
  targets. The edge count is the walker's (`t["edges"]`), so the prompt has the training prompts' length. There are 8
  targets, as in the walker's format; the builder refuses any other count.
- **The chains:** 8 disjoint chains root > middle > terminal, each terminal self-looped and listed as a target, and no
  other target. Two are real: A > type(A) > t_A and B > type(B) > t_B. The other six take fresh names for all three
  nodes.
- **The names:** one permutation of the 2,048 names, with A, B and both types left out. t_A and t_B are taken first,
  then the six distractor chains (root, middle, terminal), then the padding.
- **The padding and the filler,** as `hint_forest.forest_sample` draws them, over the edges left after the chains and
  "⊥ > ⊥" (the walker's edges − 3·8 − 1): components (a source and two dead-end chains of 1–4 nodes each) while they
  fit, at most 16 failed attempts in a row, then the rest as one filler chain. Then "⊥ > ⊥".
- **The order:** the edges and the targets are each permuted. The positions of the real chains' six edges and two
  terminals are recorded.
- **Both assignments from one draw:** assignment a binds types[a] to A and types[1 − a] to B. The two prompts differ
  only in the two type tokens, exchanged.
- **The reshuffle** (stream 1): the real chains are kept (their names, terminals, edge positions and target-list
  positions). Everything else is redrawn: the distractors' names (also outside t_A and t_B), the padding, the filler,
  and the order of the other edges and targets over the remaining positions.

**The prompt checks,** on every valid score tree (both assignments; the main and the reshuffled prompt). Each is
counted in failures:
- `edges`, `targets`, `dead_end`: the walker's edge count, 8 distinct targets, "⊥ > ⊥" exactly once;
- `chains`: each target is a self-looped terminal with no other child and one parent, a middle with that one child
  and one parent, a root with that one child and no parent. This is the fix settled with the approval: "one parent and
  at most one child per node" applies to the eight chains, and the padding keeps `forest_sample`'s shapes;
- `real`: A's chain runs through type(A) and B's through type(B);
- `disjoint`: the chains' 24 names are distinct;
- `not_types`: no distractor middle is one of the two types;
- `distractors_fresh`: no distractor node is A, B or a type;
- `assignments_swap`: the two assignments' prompts are equal with the two types exchanged;
- `reshuffle_keeps_real`, `reshuffle_redraws`: the real chains' six edges and two terminals keep their positions in
  the reshuffle, and the other edges change.

### The lookup job

One job on the pools of both walkers (`hint_acquire --mode lookup --walker_seeds 0,1`). For each walker:
- Load the pool run (`blrSpool_s{s}`), check that its meta names `blrW_long_s{s}` and seed s, and load the frozen
  hintable walker (`hint_learned.load_hint_walker`).
- Regenerate the score trees, check them against the pool's (and the own record's against the pool's), and keep the
  valid ones.
- Build the prompts and run the checks above.
- Run the queries with `hint_walker.greedy_walks`, 2 iterations, iteration 2's distribution p over the 2,048 names
  and ⊥:
  - **main:** on both assignments' prompts, "Q: A ∅ ∅ ?" and, on the same prompt, "Q: B ∅ ∅ ?" (the start at B);
  - **forced:** the same, with the first handoff forced to the start (the teacher). The decodes stay each iteration's
    own argmax;
  - **reshuffle:** "Q: A ∅ ∅ ?" on both assignments' reshuffled prompts.
- Store `lookup.pt` in the pool run:
  - the trees (the index in the score set, x, A, B, the types);
  - per run, the decodes of both iterations, p on the true type, the top two tokens and their probabilities;
  - the full p of query A, in fp32, for the main and reshuffled prompts;
  - the meta: the device, the prompt length, and a hash of the main and of the reshuffled prompts.
- Store `lookup.json`: the checks (failures per check), `ok` (every check passes on every prompt), and the summary
  over the valid trees' pairs of tree and assignment:
  - the copy (iteration 1 returns the start), the hop given a correct copy, the accuracy (iteration 2 returns A's
    type);
  - the errors by kind: the other type, ⊥, another name;
  - the start at B's copy and accuracy (B's type), and the share of pairs where both starts return their own types;
  - the swap's follow rate, the reshuffle's unchanged and correct rates;
  - the forced run's accuracy, overall and on the copy failures;
  - the confidence groups: the count and the mean p on the true type.
- Print the tables (`hint_acquire --lookup_report` prints them again from the json).

A pair's swap lookup is, by answer 1 below, exactly the other assignment's main lookup. So the swap's follow rate over
pairs equals the accuracy over pairs.

**The evaluation runs only if the lookup checks pass.** The evaluation refuses a pool whose `lookup.json` isn't `ok`,
whose trees differ from the score trees, or whose prompts, regenerated in the evaluation, hash differently.

### The evaluation

One job per walker and head seed (`blrQ_s{s}_r{r}`), on step 10's job of the same walker and replicate:
- **The setup is step 10's** (`hint_value.train`'s, with nothing trained): the stage A walker, C1's frozen merge, the
  pool, the own record and the handoff; the score trees' features (`hint_own.set_features`, `cell_features` with V6·O
  and V6·C1); the H tables (both tie outcomes) and the greedy table.
- **The heads:** V6·O (`own_v6_c1`) and V6·C1 (`own_v6_ret`) from step 10's `ckpt_latest.pt`, refused unless its step
  is the run's final step.
- **The reproduction:** each cell's scores (`hint_stoch.rule_scores` at H and greedy) against step 10's result.json
  (`hint_value.reproduces`): equal where the device names match exactly, else within 0.005 in expected overall at H.
- **The lookups** come from `lookup.pt`, aligned with the features' trees (A, B and the types are checked).

**The keys.** Only entry 1's key changes; the values (c₁, h₂, h₃), entries 2 and 3 of the key, the outcome entry and
o′ are V6's own. With Ē the stage A walker's name embeddings (`hint_pilot.name_embeddings`) followed by its embedding
of the ⊥ token (row 2,048 = ⊥'s token − the first name's):
- **supplied:** step 10's, rms(c₁)·unit(E_A(type));
- **decoded:** rms(c₁)·unit(Ē[the top token of iteration 2]);
- **continuous:** rms(c₁)·unit(p Ē), p over the 2,048 names and ⊥.

The keys are built with the same operations as `hint_value.cell_features`, so a correct decoded lookup gives V6's key
bit for bit.

**The scores,** per cell and key, on the visited score trees: `rule_scores` at H (both tables averaged). The paired
changes from supplied in expected overall, matched and mismatched, per head seed. Per pair of tree and assignment a,
S = (1 + M + R)/4, from the two conditions (r, a) as `hint_pilot.per_tree` weighs them (`pair_success`).

**The error breakdown,** per cell, over the scored pairs (visited trees × 2 assignments):
- ε, the number of decoded errors, and how many returned the other type and ⊥;
- the loss S_supplied − S_decoded against ε/2;
- the mean cost per error (S_supplied − S_decoded per wrong pair). The loss equals q·ε·the mean cost, with q = n_score
  / (n_score + n_invalid).

**The confidence groups,** per walker, over the scored pairs: correct with a top probability ≥ 0.99, correct below
0.99, incorrect. Each gets its count and mean p on the true type, and per head seed the mean paired difference
continuous − decoded in pair S. A group below 20 pairs is flagged sparse.

**The controls,** per cell and acquired key:
- **the swap:** assignment a scored with assignment 1 − a's lookup (decoded: its token; continuous: its p). It
  reports the scores; a decoded swap that follows (it returns types[1 − a]) gives step 10's key-only flip (the supplied
  key of the other type), checked bit for bit;
- **the start at B:** from the lookup job, as above (diagnostic only);
- **the reshuffle:** scored with the reshuffled prompt's lookup; the change in expected overall, the mean absolute
  change in the hints, and where the decoded type is unchanged, the hints identical, checked bit for bit;
- **the placebo:** the 50/50 mixture of both binding assignments' hints against each unchanged scoring assignment,
  1/2(S_main + S_swap) (the leaf probabilities averaged, the same by linearity). Its ceiling: per visited tree, the best
  single hint pair (f, d) used on all four conditions (both tables averaged), its expected overall, summed over the
  visited trees over (visited + invalid). Exceeding the ceiling is a check failure.

**Section 1** (reported, outside the decision), per cell:
- The first value c₁ is permuted across the visited score trees with step 10's five derangements (seeds 10000 + draw,
  `hint_raw.derangement`), each donor rescaled to the recipient's RMS (`hint_committed.permuted_c1`). Every key, o′,
  the later values and the tree stay the recipient's.
- Reported extra: h₂ and h₃ permuted together, with the same donors, each rescaled to the recipient's RMS.
- On the raw 2,049 entries (softmax of the logits over the names and empty, before the collapse), per slot (favorite,
  avoid) and kind (matched, mismatched), over the trees whose donor has another A: the change in probability on A, and
  the gain on the donor's A, each with the mean absolute change per tree and condition beside the mean.
- The normal and permuted expected success and the drop, overall, matched and mismatched (the retry success by case);
  the share of donors with the same A, and of donors whose A is one of the recipient's six labeled nodes (A, B and
  their children).
- The donors' hashes, checked against step 10's (`permutations` of V5·O in step 10's result.json).
- The identity permutation must give both slots' class probabilities and argmax classes bit for bit.

**The refusals.** The job writes no result unless every check holds:
- the supplied key rebuilt through the new code equals V6's keys and hints;
- correct decoded lookups give V6's keys and hints bit for bit;
- the decoded swap's hints equal the key-only flip's where the swap follows;
- the reshuffle's hints are identical where the decoded type is unchanged;
- |S_decoded − S_supplied| ≤ ε/2, and the loss equals q·ε·the mean cost (within 1e-12);
- each placebo equals the mixture of its two scores (within 1e-12) and stays at or below the ceiling;
- section 1's identity permutations;
- the lookup store: `ok`, the trees and the prompt hashes (above).

### The criteria, the predictions and the readings in the code

- **The pass,** per acquired key (decoded, continuous) and cell; C1 is primary, the oracle reported:
  - usefulness on both walkers: `hint_value.meets` at H (expected overall ≥ 0.70 and the favorite-off drop on matched
    retries ≥ G/2) in at least 2 of 3 seeds;
  - the swap test (`hint_value.swap_meets`) on long s1 in at least 2 of 3 seeds;
  - the mean loss against the supplied cell (V6·C1, or V6·O for the oracle), paired by seed, at most 0.01 on each
    walker.
- **Prediction 1** holds when V6·O and V6·C1 reproduce step 10's in all six jobs.
- **Prediction 2** holds when the lookup accuracy over the scored pairs is at least 0.98 on both walkers.
- **Prediction 3** holds when the decoded key passes with C1.
- **Prediction 4** holds when the continuous key passes with C1 and, on each walker, the mean over head seeds of the
  paired difference continuous − decoded on confident correct pairs lies within ±0.002.
- **Prediction 5** holds when, on both walkers, the swap's follow rate and the reshuffle's unchanged rate over the
  scored pairs are each at least 0.98.
- **Prediction 6** holds when, with C1, the donor's A gains at least 0.50 on average in each indicated slot (favorite
  on matched failures, avoid on mismatched), on both walkers: the mean over head seeds of the means over the draws.
- **The readings:** the table's row by which keys pass with C1 (both, only decoded, only continuous, neither). The
  binding sentence is added when the swap's follow rate is below 0.98 on either walker.
- **Section 1's bullets:** "the donor's name follows" when the donor's gain is at least 0.50 in an indicated slot, as in
  prediction 6. The other two bullets ("A is lost and nothing follows", "A survives") are printed as numbers and read
  after the fact.
- **Thresholds:** "at least" and "at most" are inclusive; "within ±" is inclusive; "below" is strict.

**Decisions settled with the plan's approval:**
1. Both type assignments share one draw (names and edge order), with only the types swapped in the two real chains.
2. The reshuffle keeps the real chains (names, terminals, edge and target-list positions) fixed and redraws
   everything else.
3. The placebo is the 50/50 mixture, 1/2(S_main + S_swap).
4. Section 1: "follows" means a donor gain of at least 0.50, as in prediction 6; the other two readings are printed as
   numbers, read after the fact. h₂ and h₃ are also permuted together with the same donors, as a reported extra.
5. A confidence group below 20 pairs is flagged sparse; the swap reading's line is at 98%.
6. The evaluation runs on the default partition, with the 0.005 tolerance for a device other than step 10's.

Also settled: the structural check "one parent and at most one child per node" applies to the eight chains; the
padding components keep `forest_sample`'s shapes.

**No shared code changes.** `hint_acquire.py` is new and only calls the existing modules, so no one-time check of old
code against new is needed.

**The tests** (`test_hint_acquire_runs`) check, on one tiny step 10 job:
- the lookup prompt: the format, the chains and the real bindings, one draw for both assignments, the reshuffle
  keeping the real chains; a broken prompt fails its check (a distractor middle made a type, a target listed twice, a
  root pointed at A's terminal, A reused); another target count or repeated names are refused;
- a one-hot p gives the decoded key, and Ē's last row is ⊥'s embedding;
- the lookup job with a fake walker reading the prompt (copy failures, ⊥, unsure hops, the other type): the stored
  decodes and p, the summary against the stored decodes, the forced handoff, the swap equal to the accuracy, done once;
- the evaluation: step 10's V6 scores equal; every check holds; the error breakdown; the placebo below its ceiling;
  the confidence groups; section 1's identity, seeds and step 10's donors; V6's key rebuilt by hand;
- the refusals: a lookup store not `ok`, a changed prompt hash, a failing check (no result written), step 10's
  checkpoint at another step;
- the report prints; on edited runs: the four reading rows and the binding sentence, predictions 2–6 at their
  thresholds (inclusive), usefulness in 2 of 3 seeds, the swap on long s1 only, the replicates' lookups and step 10's
  donors compared.

**Commands.** No bench. The lookup job runs three passes of two walker iterations over the valid score trees of
each walker (1,997 and 1,990 of 2,000), two prompts per tree; step 7's handoff job walked 262,144 pool trees per
walker in about 3.5 minutes on L40S. The evaluation adds forward passes of the heads to the score trees'
features; step 10 evaluated its six cells in about 12 seconds after training. An hour covers both jobs.

```bash
# the lookup job (both walkers; on L40S, as the pools)
PART=l40s
sbatch -p "$PART" -J extrap_blrQlookup --time=01:00:00 slurm/extrap.sbatch hint_acquire --mode lookup --walker_seeds 0,1
# after the fetch: the prompt checks and the lookups, from lookup.json
python -m looped_lm.extrap.hint_acquire --lookup_report checkpoints/extrap/blrSpool_s0 checkpoints/extrap/blrSpool_s1
```

### Result of the lookup job (every prompt check passes on both walkers: the evaluation runs)

One job on L40S: 0.3 minutes for long s0, 0.2 for long s1. The output of `hint_acquire --lookup_report`, as produced,
from the two lookup.json files. The walkers' format has 160 edges and 8 targets, so each lookup prompt has 490 tokens.

**The prompt checks** (failures per check over the valid score trees; for each tree, both assignments' main and
reshuffled prompts):

| walker | trees | edges | targets | dead_end | chains | real | disjoint | not_types | distractors_fresh | assignments_swap | reshuffle_keeps_real | reshuffle_redraws | all pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long s0 | 1,997 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | yes |
| long s1 | 1,990 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | yes |

The prompt hashes are `852898b9713e81d9` (main) and `994158c33f9b0d0d` (reshuffle) on long s0, and
`8e1af59260c87799` and `2e3e97273f569d01` on long s1. The evaluation regenerates the prompts and checks them against
these hashes.

**The lookups** (over the valid score trees' pairs of tree and assignment; iteration 1 copies the start, iteration 2
hops):

| walker | pairs | copy | hop given copy | accuracy | errors: other type / ⊥ / other name | start at B | both starts | swap follows | reshuffle unchanged | reshuffle accuracy | forced: accuracy (on copy failures) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long s0 | 3,994 | 1.0000 | 0.9985 | 0.9985 | 0 / 0 / 6 | 0.9985 | 0.9970 | 0.9985 | 0.9972 | 0.9987 | 0.9985 (– of 0) |
| long s1 | 3,980 | 1.0000 | 0.9987 | 0.9987 | 0 / 0 / 5 | 0.9975 | 0.9962 | 0.9987 | 0.9982 | 0.9990 | 0.9987 (– of 0) |

**The confidence groups** (count, mean p on the true type):

| walker | confident (correct, top ≥ 0.99) | unsure (correct, top < 0.99) | incorrect |
|---|---|---|---|
| long s0 | 3,978 (1.0000) | 10 (0.9282) | 6 (0.0413) |
| long s1 | 3,967 (1.0000) | 8 (0.9236) | 5 (0.1214) |

The mean p on the true type is 0.9984 on long s0 and 0.9987 on long s1.

What the job shows, before the evaluation:
- **These rates cover every valid score tree.** Predictions 2 and 5 are read in the evaluation, over the scored pairs
  (the visited trees). Step 10 visited 1,990 of the 1,997 valid trees on long s0 and 1,988 of 1,990 on long s1, so
  the rates can differ slightly; the evaluation reports its own.
- **Iteration 1 copied the start on every prompt** of both walkers, from A and from B. The forced first handoff
  therefore changes nothing (no copy failures); its accuracy equals the main run's.
- **Every error returned another name:** none was the other type, and none was ⊥. lookup.json doesn't say which names;
  the top two tokens are in lookup.pt, which stays on the cluster.
- **The unsure and incorrect groups are sparse** (below 20 pairs) on both walkers. The lookups are nearly one-hot, so
  the confidence split will say little about the continuous key under uncertainty (the first reading row's caveat).
- The reshuffle changed the top token on 11 and 7 pairs, yet its accuracy is slightly higher than the main
  prompt's.

**The evaluation commands** (the default partition; a device other than step 10's is compared within 0.005):

```bash
for s in 0 1; do
    for r in 0 1 2; do
        sbatch -p "${PART:-l40s}" -J extrap_blrQ_s${s}_r${r} --time=01:00:00 slurm/extrap.sbatch hint_acquire \
            --walker checkpoints/extrap/blrA_s$s --c1 checkpoints/extrap/blrC_c1_main_s$s \
            --pool checkpoints/extrap/blrSpool_s$s --seed $s --replicate $r --run_name blrQ_s${s}_r${r}
    done
done
# after the fetch (CPU; step 10's runs blrK_s?_r? in place): the runs, the reproduction, the lookups, the criteria, the
# confidence groups, section 1, predictions 1-6, the reading
python -m looped_lm.extrap.hint_acquire --report checkpoints/extrap/blrQ_s?_r?
```

## Open directions

**LATER: dedicated feedback block.** Not planned now; revisit after the branching-2 diagnostics.

The handoff currently goes through the coda and head, whose softmax over the vocabulary exists
because they are the model's output stage. A dedicated feedback block could:
- **(a) decode to a learned codebook instead of the vocabulary:** a fixed alphabet (standard format
  and snapping) without requiring states that have token names;
- **(b) decouple the fed-back state from the answer readout** (as TRM's z vs y), e.g. carry the
  whole frontier while the answer head stays sharp;
- **(c) use slots, one vector per candidate,** so each lookup has an unblended query.

Teacher forcing remains possible whenever the true intermediate state is known: an encoder of the
true state gives the target code.

**LATER: a less enforced way to get a repeatable step.** Not planned now; return to it after the
current threads.

The handoff with teacher forcing works because we dictate the internal algorithm: the format of
the state, and the right state at every hop.
- **What it shows:** a loop can carry out a repeatable latent step when it is shown one.
- **What it doesn't show:** that a loop finds one.
- **Not the same as learning without traces:** traces could still supervise what the model
  outputs, while the internal format is left free.

The candidates are inductive biases rather than dictated states:
- a capacity-limited or discrete bottleneck between iterations, or noise in the feedback;
- training from the model's own states at random iteration counts;
- staged relaxation from a teacher-forced model.

## Commands

From the repo root on the cluster. Pilot 1 (from scratch):

```bash
# optional: the step time of the last stage (writes nothing)
sbatch -J extrap_bench --time=00:20:00 slurm/extrap.sbatch train_extrap --preset pilot --bench_steps 200
for s in 0 1 2; do
    sbatch -J extrap_pilot_s$s --time=06:00:00 slurm/extrap.sbatch train_extrap --preset pilot \
        --run_name pilot_s$s --seed $s
done
```

Pilot 2. First phase 1, into `checkpoints/looped_lm/extrap_p1_s<seed>`:

```bash
for s in 0 1 2; do
    RUN_NAME=extrap_p1_s$s DEPTH=2 WIDTH=256 SEED=$s sbatch -J looped_lm_extrap_p1_s$s --time=01:00:00 \
        slurm/train_looped_lm.sbatch --prelude_layers 1 --coda_layers 1 --mlp_hidden 1024 \
        --n_loops 2 --injection linear --n_loops_min 1 --n_loops_max 2 \
        --data_config looped_lm/diagnostics/configs/induction_long.json --steps 15000 --lr 3e-4 \
        --min_lr_ratio 1.0 --compile true --end_logs 3 --end_threshold 0.95 --end_extra 2000
done
```

Then, once those have ended (`end.json` with status `completed`), the pilot from them:

```bash
for s in 0 1 2; do
    sbatch -J extrap_pilot_p1_s$s --time=04:00:00 slurm/extrap.sbatch train_extrap --preset pilot \
        --run_name pilot_p1_s$s --seed $s --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
done
```

Submitting a run again resumes it from its checkpoint, or does nothing if `result.json` exists.
Locally, after fetching:

```bash
python -m looped_lm.extrap.grid report checkpoints/extrap/pilot_p1_s0 checkpoints/extrap/pilot_p1_s1 \
    checkpoints/extrap/pilot_p1_s2 --cells
```

`metrics.jsonl` and `result.json` give each stage's start and end step and its last check.

The edge-order diagnostic (no training), on a run's last checkpoint at its last stage's depth:
first-query accuracy at n = d and d + 1 split by which adjacent edges of the queried chain are
listed in chain order, and the samples unsolved at every n. It writes `RUN_DIR/edge_order.json`.

```bash
sbatch -J extrap_edge_order --time=00:20:00 slurm/extrap.sbatch edge_order \
    checkpoints/extrap/pilot_p1_s0 checkpoints/extrap/pilot_p1_s1 checkpoints/extrap/pilot_p1_s2
```

Pilot 3. The bench times a step of the last stage (n 5–9) with the mask:

```bash
python -m looped_lm.extrap.audit --preset pilot --self_loops true
sbatch -J extrap_bench_iso --time=00:20:00 slurm/extrap.sbatch train_extrap --preset pilot --bench_steps 200 \
    --n_offset 1 --self_loops true --edge_isolation true
for s in 0 1 2; do
    sbatch -J extrap_pilot3_s$s --time=06:00:00 slurm/extrap.sbatch train_extrap --preset pilot \
        --run_name pilot3_s$s --seed $s --n_offset 1 --self_loops true --edge_isolation true \
        --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
done
```

Pilot 4. The bench first (step time and memory with the per-iteration readout):

```bash
sbatch -J extrap_bench_walk --time=00:20:00 slurm/extrap.sbatch train_extrap --preset pilot --bench_steps 200 \
    --n_offset 1 --self_loops true --edge_isolation true --walk_supervision true
for s in 0 1 2; do
    sbatch -J extrap_pilot4_s$s --time=06:00:00 slurm/extrap.sbatch train_extrap --preset pilot \
        --run_name pilot4_s$s --seed $s --n_offset 1 --self_loops true --edge_isolation true \
        --walk_supervision true --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
done
```

The report then also gives `walk through k` per depth; `--cells` adds the current-node grid.

The decode-identity and clock diagnostics on the three pilot 4 checkpoints, one job (writes
`RUN_DIR/walk_diag.json`; the log has every table):

```bash
sbatch -J extrap_walk_diag --time=00:45:00 slurm/extrap.sbatch walk_diag \
    checkpoints/extrap/pilot4_s0 checkpoints/extrap/pilot4_s1 checkpoints/extrap/pilot4_s2
```

Pilot 5. Phase 1 on the 4-layer core (`DEPTH=4` sets `--core_layers`), into
`checkpoints/looped_lm/extrap_p1c4_s<seed>`; the bench can run alongside it. Every job goes to
partition `$PART` (`l40s` if unset; `../../slurm/README.md`). The cost estimates above are for
L40S, and the bench should run on the same partition as the runs:

```bash
for s in 0 1 2; do
    RUN_NAME=extrap_p1c4_s$s DEPTH=4 WIDTH=256 SEED=$s sbatch -p "${PART:-l40s}" -J looped_lm_extrap_p1c4_s$s \
        --time=01:00:00 slurm/train_looped_lm.sbatch --prelude_layers 1 --coda_layers 1 --mlp_hidden 1024 \
        --n_loops 2 --injection linear --n_loops_min 1 --n_loops_max 2 \
        --data_config looped_lm/diagnostics/configs/induction_long.json --steps 15000 --lr 3e-4 \
        --min_lr_ratio 1.0 --compile true --end_logs 3 --end_threshold 0.95 --end_extra 2000
done
sbatch -p "${PART:-l40s}" -J extrap_bench_c4 --time=00:20:00 slurm/extrap.sbatch train_extrap --preset pilot --bench_steps 200 \
    --core_layers 4 --n_offset 1 --self_loops true --edge_isolation true --walk_supervision true
```

Then, once all three phase 1 runs have ended with `end.json` status `completed`:

```bash
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_pilot5_s$s --time=08:00:00 slurm/extrap.sbatch train_extrap --preset pilot \
        --run_name pilot5_s$s --seed $s --core_layers 4 --n_offset 1 --self_loops true \
        --edge_isolation true --walk_supervision true \
        --init_from checkpoints/looped_lm/extrap_p1c4_s$s/ckpt_latest.pt
done
```

Cost stage A. The chain-of-thought runs from the phase 1 checkpoints of pilot 2,
with an optional bench first:

```bash
sbatch -p "${PART:-l40s}" -J extrap_bench_cot --time=00:20:00 slurm/extrap.sbatch train_extrap --preset pilot \
    --bench_steps 200 --answer_format path_sep
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_cot_s$s --time=03:00:00 slurm/extrap.sbatch train_extrap --preset pilot \
        --run_name cot_s$s --seed $s --answer_format path_sep \
        --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
done
```

Then, once all three have `result.json` with status `completed`, the measurement, in one job so
that every model runs on the same GPU. It writes `checkpoints/extrap/cost_stageA.json`, and the
log has a line per model and depth.
- It refuses to start, measuring nothing, if any run's `ckpt_latest.pt` is missing.
- It rewrites the JSON after each model (`"complete": false` until the last one), so a later
  failure keeps the finished models.

```bash
sbatch -p "${PART:-l40s}" -J extrap_cost_stageA --time=01:00:00 slurm/extrap.sbatch cost \
    --latent checkpoints/extrap/pilot_p1_s0 checkpoints/extrap/pilot4_s1 \
    --cot checkpoints/extrap/cot_s0 checkpoints/extrap/cot_s1 checkpoints/extrap/cot_s2 \
    --out checkpoints/extrap/cost_stageA.json
```

Frozen context and handoff: the 9 runs, L, S and H by 3 seeds, from the phase 1 checkpoints. No
bench; the time limit leaves room for the step-time estimate being off.

```bash
for h in latent soft hard; do
    for s in 0 1 2; do
        sbatch -p "${PART:-l40s}" -J extrap_frozen_${h}_s$s --time=04:00:00 slurm/extrap.sbatch train_extrap \
            --preset pilot --run_name frozen_${h}_s$s --seed $s \
            --n_offset 1 --self_loops true --edge_isolation true --walk_supervision true \
            --frozen_context true --handoff $h \
            --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
    done
done
```

The report, with the hard handoff's accuracy against the product of its per-step accuracies:

```bash
python -m looped_lm.extrap.grid report checkpoints/extrap/frozen_*_s? --cells
```

The diagnostic on the S checkpoints, (a) and (b), into `checkpoints/extrap/soft_diag.json` (the
tables in the log; `--report` prints them again from the JSON):

```bash
sbatch -p "${PART:-l40s}" -J extrap_soft_diag --time=00:30:00 slurm/extrap.sbatch soft_diag \
    checkpoints/extrap/frozen_soft_s0 checkpoints/extrap/frozen_soft_s1 checkpoints/extrap/frozen_soft_s2 \
    --out checkpoints/extrap/soft_diag.json
python -m looped_lm.extrap.soft_diag checkpoints/extrap/frozen_soft_s? --out checkpoints/extrap/soft_diag.json --report
```

The control, H on its own argmax:

```bash
for s in 0 1 2; do
    sbatch -p "${PART:-l40s}" -J extrap_frozen_hardown_s$s --time=05:00:00 slurm/extrap.sbatch train_extrap \
        --preset pilot --run_name frozen_hardown_s$s --seed $s \
        --n_offset 1 --self_loops true --edge_isolation true --walk_supervision true \
        --frozen_context true --handoff hard --teacher_forcing false \
        --init_from checkpoints/looped_lm/extrap_p1_s$s/ckpt_latest.pt
done
python -m looped_lm.extrap.grid report checkpoints/extrap/frozen_hardown_s? --cells
```

The check of the control's s1, with H s0 for comparison, into `checkpoints/extrap/handoff_diag.json`
(the tables in the log; `--report` prints them again from the JSON):

```bash
sbatch -p "${PART:-l40s}" -J extrap_handoff_diag --time=00:20:00 slurm/extrap.sbatch handoff_diag \
    checkpoints/extrap/frozen_hardown_s1 checkpoints/extrap/frozen_hard_s0 \
    --out checkpoints/extrap/handoff_diag.json
python -m looped_lm.extrap.handoff_diag checkpoints/extrap/frozen_hardown_s1 checkpoints/extrap/frozen_hard_s0 \
    --out checkpoints/extrap/handoff_diag.json --report
```

## Tests

`python tests/looped_lm/test_extrap.py` (CPU, about 3 minutes). It covers:
- **`uniform_shape`:**
  - every component at the sample's depth, and 414 tokens at every depth;
  - the answer d hops from the queried source, no other target reachable from it, every target
    d hops from its root;
  - the refused configs;
  - left out of the saved config when off.
- **The audit at chance** on a small preset; with self-loops, the loop heuristics too.
- **`target_self_loops`:** one self-loop on each target and none elsewhere, the same length,
  accepted by the checker in random and reverse order, refused configs.
- **The edge-isolation mask** on this task's samples, self-loops included: edge positions see only
  BOS and their own edge, the rest is causal; changing one edge leaves the other edges' hidden
  states unchanged at every iteration and changes the target list's and the queries'; the
  readout with the mask equals forward with it; a tiny run with it trains, checks, writes its
  grid and runs the diagnostic.
- **Batches:** `pos` at the `?` before each answer, targets are names, held-out sets fixed,
  iteration counts a pure function of (seed, step) covering D_s … 2 D_s.
- **The model:**
  - `forward(n_loops=n)` equals a model built with n iterations;
  - the readout after iteration i equals `forward(n_loops=i)`;
  - `grad_last ≥ n` gives the full gradient;
  - `grad_last = 1` gives the gradient of the last iteration alone, checked against the loop
    written out.
- **Stage logic:** pass, completion, failure at the stage limit.
- **The grid summary:** n_start, stays and first drop, slopes per range.
- **Presets and options.**
- **The loss** memorizes one fixed batch at random counts.
- **A tiny run:**
  - stage checkpoints, result and grid written;
  - a finished run isn't redone;
  - an interrupted run resumed from its checkpoint ends with the same weights and losses as an
    uninterrupted one;
  - a stage that never passes fails the run at its limit;
  - `--n_offset 1` moves the training and check counts to D_s + 1 … 2 D_s + 1, and the grid's
    run settings (self-loops, order) are read back from the checkpoint.
- **Walk supervision:**
  - the per-iteration targets: a_0 is the token before `?`, each step follows an edge of the
    sample, a_d is the answer and is then repeated (it has a self-loop);
  - `walk_loss` equals the per-iteration cross-entropies written out with `forward(n_loops=k)`,
    its final term equals `answer_loss`, gradients reach the core; the refused settings;
  - a small model memorizes one batch, decoding the current node at every iteration;
  - a tiny run with it logs both loss terms, and writes the current-node accuracy in the checks
    and the grid.
- **The walk diagnostics:** hand-made decodes land in their categories with their offsets; on a
  tiny run, "expected" equals the grid's current-node accuracy and the categories sum to 1; the
  probe separates separable classes and stays near chance on noise; the relative change is 0 at
  k = 1.
- **The edge-order diagnostic:** the pattern is all in order with `edge_order` forward, none
  with reverse, each pair about half the time with random; it runs on a finished tiny run.
- **Phase 1 with random counts:** `train.py`'s count per step is a pure function of (seed, step),
  both counts occur, and it reaches the loss. The phase 1 checkpoint initializes an extrap run
  with its exact weights, and a different model config is refused.
- **Chain of thought:**
  - path_sep data: every answer token and end token with the position predicting it, padding in
    mixed-depth batches, the same prompts and targets as the direct sets, branching 2 refused;
  - the cached pass equals the full pass, and decoding with and without the cache agree;
  - a small model fitted to one batch writes every path, ends after the target and answers right
    by greedy decoding, in 1 + d passes and 2d tokens;
  - the oracle stop: the prompt's listed targets hold every query's target, and the fitted model
    gives the same path and answer in d passes and 2d − 1 tokens (with and without the cache);
  - a tiny run trains at n = 1 and checks by decoding, with no grid; the mask is accepted; walk
    supervision is refused, and so are path_sep at branching 2 and dfs_dead without `⊥`;
  - a run started from a looped checkpoint takes every weight but the injection map, with a log
    line. A looped model is still refused a checkpoint without the map.
- **The cost harness:** the prompt cut after the first `?` gives the grid's first-query state,
  with and without the mask; on a tiny latent run and a tiny chain-of-thought run every field is
  written, with each side's serial layers, chain of thought in both settings, and the slopes per
  extra hop (checked on hand-made rows too).
  - A missing checkpoint is refused before anything is written.
  - A later failure leaves the finished model in the JSON, marked incomplete.
- **Frozen context:**
  - at n = 1 the frozen forward equals the model's at the query positions, with and without the
    mask, for every handoff;
  - the latent handoff over 4 iterations equals a slow reference written with the model's own
    blocks (each query alone, appended as one extra position that sees the context's mask row and
    itself), with and without the mask;
  - from iteration 2 on a query's outputs don't depend on the nodes handed to another query, and
    iteration k depends only on the node handed to it;
  - the loss of a late iteration has a gradient on the context's kept keys and values;
  - the handoff vectors: latent (s_1 unchanged at iteration 2), soft (the probability-weighted
    node embedding at the RMS of s_1, with a gradient through the softmax), hard (the teacher's
    embedding or the argmax node's, each with a gradient into the embedding);
  - a small model trained with the hard handoff on one batch walks to the target by iteration
    d + 1 on its own argmax and holds it;
  - without teacher forcing the walk loss is the one of the forward on its own argmax;
  - a tiny run of each handoff (and an answer-only one) trains, checks and writes the grid; the
    hard one's grid has `walk_tf` and the hop products with the hold step apart, and the report
    prints them;
  - a tiny run of the hard handoff on its own argmax trains and writes `walk_tf`;
  - `soft_diag.py` on the tiny soft run: the argmax handoff's grid, and per depth and k a soft
    distribution whose categories sum to 1; the categories on a hand-made path (previous, next,
    holding); a run that isn't soft refused;
  - `handoff_diag.py` on the tiny hard run: with the sample's own injection the successor's
    fraction is `walk_tf`; every row sums to 1, with the injection swapped too; a soft run refused.
    The categories take the first match. `inject_perm`: the identity changes nothing; another
    permutation leaves iteration 1 alone and changes later ones;
  - the refused settings (also teacher forcing off except for the hard handoff), and `walk_diag.py`
    refusing a frozen run.
- **Branching 2:**
  - the generator at d = 1–8: 438 tokens and 136 edges at every depth, the target's branch of
    length d and a dead end of length 1 … d − 1 (every length occurring), its last node's only
    edge `> ⊥`, branches in the order of their first edge, the checker accepting the samples and
    refusing equal-length branches and dead ends without `⊥`; dfs_dead answers; refused configs;
  - the frontier (the path node in slot 0, the dead end's node while k ≤ ℓ, never ⊥) and the
    `targets` mask (the target list sees BOS and itself only, the rest as the edge mask);
  - the soft handoff's frontier teacher (the even mix of F_{k−1}'s embeddings, with a gradient
    into the embedding); the frontier walk loss equal to the soft-label cross-entropy written
    out; the refused settings;
  - dfs_dead: decoding with and without the cache agree; a small model fitted to one batch writes
    every trace exactly and answers right;
  - tiny runs of H-TF, S-TF and chain of thought from a branching-1 checkpoint (the embedding
    grows by the ⊥ row, with a log line): the grid's branching table and the trace grid, and the
    report prints them;
  - the branch audit: j-hop lookahead right for ℓ ≤ j and at chance beyond, the other branch
    heuristics not flagged.
  - the diagnostics' additions to `frozen.py`:
    - the snapped handoff is the argmax node's embedding when no node reaches τ, and the even mix
      of every node at τ = 0, rescaled as the others;
    - a forward with τ above 1 equals the hard handoff on its own argmax, and snap with a teacher
      is refused;
    - the probe's attention probabilities sum to 1, are 0 where masked, and times the values give
      the block's output;
  - `branch_diag.py`:
    - the categories on a hand-made path and dead end, at the branch, while open, after the dead
      end ends and holding; the edge found from its source;
    - on a tiny S-TF run, the own handoff's accuracy equals the grid's at every n, the oracle at
      d = 1 equals the hard handoff with the true node, and every handoff's categories sum to 1 at
      every k;
    - the snapped support's agreement is a fraction, and the attention bins count every sample of
      d ≥ 2;
    - on a tiny path_sep run the endings and the accuracy sum to 1; the report prints from the
      JSON; a hard run and a non-path_sep run are refused.
  - `--eval_snap`: an S-TF run started from another's weights (stages 2, 3) checks with the
    snapped handoff; its grid equals `branch_diag.py`'s snapped read (accuracy and the support's
    agreement per k), and its `own` entry equals the own read; the report prints both; refused
    without the soft handoff and outside [0, 1].
  - `halt_diag.py`:
    - on scripted decodes, H's four cases (stopped right, stopped on a wrong fixed point, never
      stopped and wrong, never stopped and right) and the snapped handoff's, a wrong stop on another
      listed target and a repeated node that isn't listed (no stop); the path node kept and the
      support's agreement per k, pooled, their product and the joint rate, all by hand;
    - on a tiny b = 1 H run and a tiny S run with eval_snap, every count equals a per-sample
      reference over the whole decode; the support's agreement equals `branch_diag.py`'s; the
      report prints; each kind refuses the other's run.
  - `alpha_sweep.py`:
    - the cell's samples have the asked depth and dead-end length and are the held-out stream's,
      in order; each edge span holds (source, `>`, successor), ⊥ after the dead end's last node;
    - on the shared context, the U handoff equals `frozen_readout`'s own soft handoff at every
      iteration, B the frontier teacher's, and B with the blend at α = 0.5 too; R equals B where
      the frontier has one node;
    - every position's p W_O v plus the query's own term sums to the attention output, and each
      edge's |c| is at most its attention × value norm;
    - α on the dead end equals 1 − α on the path;
    - the verdicts at their thresholds' edges (accuracy against B: −0.05, −0.10; D_k: 0.8, 1.25;
      B's line: 0.90 in every cell);
    - the saturation statistics: uncommitted at every hop so far never rises with k and equals the
      per-hop fraction at k = 3; pairs on opposite branches are a fraction, and 0 under B after
      k = 3;
    - on a tiny S-TF run: k = 3 the same in every condition, B's D_k 0 after k = 3, the counts
      add up, the JSON written and the report printed with the verdicts; a hard-handoff run
      refused.
  - graded handoff training (`--graded_alpha`, `--save_steps`):
    - the frontier's weights: α on the path and 1 − α on the dead end from the given index on,
      even before, 1 on the path node once the dead end has ended (they follow ℓ), summing to 1;
      at α = 0.5 the even ones;
    - the weighted teacher is α E[a] + (1 − α) E[b], rescaled; at α = 0.5 the loss equals the
      even one, and otherwise its walk term is the cross-entropy against the weighted labels (even
      at F_1);
    - the draw: one α per sample and query in [lo, hi], a pure function of (seed, step);
    - refused settings (the range, the walk target, branching, fork trees, `--save_steps`);
    - a tiny graded run from an S-TF run keeps `ckpt_step<S>.pt` (weights only), resumes to the
      same weights, and is swept with U only on two checkpoints: no verdicts against B and no B
      line, the graded prediction and its trend printed, a missing checkpoint refused;
    - the prediction's thresholds at their edges (0.1, 0.15, 0.8), the main cell left out of the
      verdict, and the verdict read on each run's last checkpoint.
  - `offset_diag.py`:
    - r_3 per sample equals `alpha_sweep.py`'s (U, path side) at each of the 16 alphas;
    - the features: the embeddings' cosine and norms, and the list indices of the two edges read at
      k = 3 (each holds a_1 > a_2 or b_1 > b_2), their distance and order;
    - on known inputs: Spearman (ties averaged, NaN when constant), monotonicity, R² in sample and
      cross-validated (1 for an exact linear target, about 0 for noise), and a stable offset (pair
      correlations 1, all of the variance between samples);
    - the boosted trees fit a nonlinear target the linear fit misses, give about 0 on noise, and
      keep at least 20 samples per leaf;
    - the reading at its thresholds' edges (0.9, 0.7, 0.5, 0.2) and its five cases, with both
      groups and with the trees against "neither";
    - the injection features: the scale is the RMS of the query's s_1 and the injected input the
      prelude's output at "?", recomputed by hand;
    - the interventions: their identity versions (the own input, the own scale, the full mask)
      equal the unchanged walk and the real ones change it; the restricted mask holds exactly BOS
      and the two edges' six tokens, within the original mask; the donors are the batch's previous
      samples, cyclically; the global scale is the cell's mean; a batch of one sample refused; the
      summary's correlations and sd ratios on known inputs;
    - the interventions' reading at its lines (the donor: 0.5 and above its own; the sd ratio: 0.5,
      0.8) and its cases, "unknown" included;
    - the lookup check: the probe's logits give `query_block`'s probabilities and change nothing; the
      asymmetry (logsumexp and shares) on hand-made logits, a masked edge refused; the position
      swap exchanges exactly the two edges (twice: the identity); with the runs' mask the other
      edges' keys and values don't change under it (they do without the mask), and with the
      restricted context moving two other edges leaves the step unchanged; the summary on known
      inputs and the reading at its lines (0.5; −0.5 and 0.5); a lookup layer past the core
      refused;
    - on a tiny S-TF run, the CLI writes the JSON and the report prints with the reading, with
      `--interventions` the interventions' table and with `--lookup` the lookup's; a hard-handoff
      run and a cell with dead ends shorter than 2 refused.
  - `head_slots.py`:
    - the candidates' edges: each F_2 node's edge from its parent in F_1 (parent, `>`, the node);
    - on a tiny fork-tree S run with eval_snap, with 2 × 16 and 4 × 8 heads (the same parameter
      count): per sample the width, the roles (a_2 once, its sibling where it has one), the
      snapped support at k = 2 against F_1, a_2 kept at k = 3 and each head's share of each
      candidate's edge in core 1, all against a direct reference; the sides give `halt_diag`'s split
      counts;
    - the commitments (at 0.75 exactly), the coverage and the summary on known inputs (per head,
      the roles, the pairs, the share differences' correlation, kept when a_2 is covered or not);
    - the verdict at its lines (0.10 uninformative, halving at exactly 0.5, 2 of 3 runs, w − 0.5,
      the guard at 0.03) and its cases, partial and none included; the CLI, the report and the
      verdict print; a single-fork run and a lookup layer past the core refused;
    - `--parents`: each candidate's parent and readout probability against a direct reference;
      commitment per parent against per candidate on known shares; the readout by role, the ratio
      (0.5 under probability flow, 1.0 uniform, on both sides) and the reading at its lines (0.4,
      0.6, 0.9, 1.1; coverage 1.8); the CLI and the report.
- **Proposals (stage A):**
  - the generator: `try` after the strides (STRIDE_VOCAB unchanged), 518 tokens with 160 edges at
    every h, one "⊥ > ⊥", "Q: x try c ?" with c a child of x, the walk from c reaching its terminal
    in exactly h hops and staying, the answer and the outcome, both sides and other-branch depths
    1 … 4, refused configs;
  - the batch (walk, target, outcome, no frontier); `walk_ids` with and without ⊥; the hard handoff
    handing over ⊥ only with `dead_end`;
  - `walker.halt_outcome` on scripted walks (success, a wrong target, failure, other, none; ⊥
    terminal by rule) and the halting summary;
  - a tiny proposal run from a branching-1 checkpoint (11 new embedding rows) trains and writes its
    grid; its own walk reproduced exactly with its own decoded nodes handed over as the teacher;
    `walker.py`'s summaries, CLI and report; the gate at 0.98, the fallback and the fail cases;
    `--eval_seed` (another seed, another set; the report says the checks never read it); refused
    configs and runs;
  - `--extend_steps` on a run that ended at the threshold: a fixed number of steps from the step it
    completed at, no early stop, reason "extended", the earlier result and stage checkpoint kept,
    once per total; refused with stage_budget or off the check interval.
- **Exclusion (stage B):**
  - on a tiny random walker: query 0 with queries 1–3 dropped gives the four-query walk's decoded
    nodes and readouts; o equals a full pass with the outer slot appended (embedding e_O);
  - the decision reads o′: with g = 0 it is the pointer on o, and scaling W_f changes it;
  - the walk after a switch (query 0 rerun with c′) equals the appended query isolated from query 0
    and O, with query 0's position ids; c′ is the generator's other child of x;
  - the record mask, the outcome classes, the pointer's decision by summed mass; gradients reach
    every piece of each arm and never the walker, whose weights stay bit-identical; unresolved
    samples carry no loss;
  - end to end equals the rule pipeline when the decisions are the rule's; the run's case at its
    lines; the walker's gated step enforced;
  - a run interrupted and resumed, scored on a seed the checks never read, the three arms in the
    report and the per-seed comparison; the bench; refused configs;
  - end to end on real targets: the true target (`follow`) is the generator's; with an oracle walker
    (the graph's own walks) the rule pipeline and the single walk are 1.0 and end to end counts the
    right decisions;
  - two pointer hops: hop 1 attending fully to x > c returns E(x), which hop 2's query reads;
    gradients reach both hops in every arm; with one hop the first attempt's pieces and readout;
  - `--rescore` from the final weights (also of a run saved before `pointer_hops`), the earlier result
    kept once; a two-hop run's report; no comparison across hop counts;
  - the binary decision: keep decides c and switch c′, the cross-entropy on the observed labels,
    gradients to every piece of each arm and none to the walker, each arm learning keep and switch on
    a fixed batch; a binary run's report; refused with two hops; the decision split's c clamped at 0.
- **Retention (stage C):**
  - the generator: stage A's prompt layout; x's children b1 and a1, a1's the four exits, each reaching
    its own listed target in d hops, the dead end reaching ⊥ in w hops, one `⊥ > ⊥`; the marked edge on
    the dead end, j uniform over 1 … w; distractor marks on other dead ends, never in the tokens; the
    tokens the same for every key; the correct candidate uniform, the mapping uniform over all 24;
    deterministic; the eval and precondition sets; the training stream;
  - on a tiny random walker: the visit (a crossing after the stop isn't one); the key added to its
    entry only where visited, at the entry's RMS; the walk the same for every key; with the keyed entry
    masked, o′ and the decision the same for every key (the outcome-flag and final-node arms at chance
    by construction); the decision reads o′ (g = 0, W_f); the matched feedback swap; the candidates'
    order permutes the scores; C2's implied key the same under all 24 mappings; gradients reach every
    piece of each arm and never the walker; the pieces and their sizes at width 256; main and the
    oracle learn the lock on a fixed batch; walk 2 against an explicit walk; the precondition's sets;
  - a run interrupted and resumed, the oracle and pooling arms, the precondition (stage A's gate on
    stage C graphs), the bench, the report with the verdicts per variant (and for pooling) and the
    checks, the loss split by visited and unvisited samples, refusals.
- **Selection (stage D):**
  - the generator: stage C's samples unchanged (pinned hashes); w over 2–4; the keys an injection of
    the four, padded; m uniform over 1 … w; the cue b_m; the label the candidate the mapping pairs with
    the cued step's key; the tokens the same for every key stream; the eval sets and the training stream;
  - on a tiny random walker: a step reached (a prefix of the dead end, within the stop) and visited;
    each key on its step's entry only where reached, at the entry's RMS; the cue at u's RMS, in the
    query and the record's last entry; without the cue the scores are the same for every cued step (the
    1/w cap); pooling forgets the entries' order; the attention statistics, the error offsets and the
    walker's own match on hand-set inputs; stage C's feedback call unchanged; gradients reach every
    piece of each arm and never the walker; the sizes at width 256; main learns a fixed batch;
  - a run interrupted and resumed, the bench, the report (test 3's verdict, pooling against 0.90 and
    the prediction, the reading rule) and the checks, refusals.
- **Using the fact (stage E):**
  - the generator: stage C's samples unchanged (pinned hashes); the listing a permutation of the
    candidates, the correct entry's slot; every other field as C2's; the tokens the same for every key
    stream; the eval sets and the training stream; select and listing refused together;
  - on a tiny random walker: the lock's states from isolated entries at the last edge's position ids
    equal a full pass with the lock appended after O under edge isolation, whatever the prompt; o′
    doesn't depend on the lock; the entry table's gather equals each entry computed directly; shuffling
    the listing leaves the exit distribution unchanged (to float rounding) and permutes layer 2's entry
    masses; the sweep on saved o′ equals recomputing everything under each of the 24 mappings; the
    oracle's o′; with the keyed entry masked the decision is the same for every key; with g = 0, o′ = o;
    gradients reach every piece of each arm, K through the record and through the lock tokens
    separately, never the walker; the attention statistics on hand-set weights; the sizes at width 256;
    main learns a fixed batch;
  - fallback (i), one layer: its query from o′, O never attended, e_D only the residual base; the
    shuffle, the sweep and the gradients as for two layers; the sizes; the attention's entropy and logit
    scale on hand-set weights;
  - a run interrupted and resumed, a one-layer run, the bench, the report (the oracle's precondition and
    how many reached 0.98 by step 2,000, test 4 read only if it holds 3 of 3, attempts not mixed),
    accuracy per key, the gradient norms on W_q and W_k, the checks, refusals;
  - the third attempt: W_f scaled so the update starts at o's RMS (the factor saved with the run); the
    linear probe (separable data near 1, unrelated features near chance); the collapse measures; the
    probes at each check; the report refusing to mix W_f initializations among main runs; refusals
    (o_rms for the oracle);
  - the fourth attempt: QK-norm's logits are τ·cos and bounded by τ, the block's computed by hand; the
    block's and the feedback head's attention unchanged by scaling W_q and W_k (unlike the dot product);
    gradients reach every piece; a run (the probe counted by step 2,000), the report's counts over
    main's seeds, the report refusing to mix attention types among main runs; refusals (qknorm for the
    oracle);
  - the mechanism check: the terms sum to the decision vector; full-vocabulary scoring of the four
    exits reproduces the trained logits; the decomposition by position sums to each exit's score, and
    in z units to its z; the roles sum to the correct exit's z and the wrong exits' mean z, the
    attention groups to 1; the node groups; rank and top-1 on hand-set scores; the readings on
    hand-set medians; the sweep's accuracy equals `lock_use`'s on a trained run; the report;
    two-layer runs refused;
  - stage E2: full-vocabulary scores of the four exits equal the trained logits restricted to them;
    the loss is the cross-entropy on the correct exit's index over the labelled samples; an off-list
    prediction is invalid in the sweep and an exit implies its key, as recomputing each mapping gives;
    the sweep's stats (hits, the invalid share, consistency over the valid ones) on hand-set values;
    the check schedule (36 checks); runs of both arms and both attention types, an interruption and
    resume, the checks, the report per attention type; refusals;
  - stage E3: the block with the same o′ in both layers is the block; the swap code with the sample's
    own o′ as the donor reproduces the unswapped decision in every swap, and with the donor's o′ in both
    layers gives the donor's own decision; a layer-2 swap leaves layer 1 untouched; the donors' keys
    differ from k*; the early checks (39 in 10,000 steps) and a run's check steps; a two-layer run (the
    probe on x₁, per-layer gradients at each check, the swap test, each layer's part of the score), the
    report against an E2 baseline, prediction 3 and the swap lines; the decomposition with two layers
    (the terms sum to the decision vector, the positions' parts to the layers' parts);
  - stage E3's key check: the pairings and readings on hand-set cosine and confusion matrices (an
    accurate matrix with small mutual errors doesn't pair; an invalid share counts against a row); the
    sweep's confusion matrix by k* with the invalid column; the probe's confusion matrix agrees with its
    accuracy; layer 1's attention by key; runs evaluated end to end (the cosines are the checkpoint's
    keys', the sweep's diagonal equals `lock_open`'s sweep accuracy, a main run with no visited sample,
    a one-layer run), the report.
  - stage E4: the prompt's states are the iteration-1 core outputs of the prompt under the walker's
    mask; with the prompt masked, the block (the same weights) reproduces E3's computation, its states,
    weights and logits; unmasked it differs; per layer the masses on O, the lock and the prompt sum to
    1; layer 2's mass on the exits' tokens in the prompt by hand; the feedback head's mass on the keyed
    step and its per-key summary; the decomposition with the prompt's term sums to the decision vector
    and, in z units, to the correct and wrong exits' z; the sweep and the swap code with the prompt (the
    prompt doesn't depend on the key); runs, the report against an E3 baseline, the checks; prediction
    4's lock line in compare; refusals (the full context with one layer);
  - stage E4's diagnosis: the nested masks; forward's prompt mask is the block's, and the sweep and the
    decomposition keep it; at 0 prompt positions the expansion reproduces the E3 run's recorded score
    (the sweep, layer 1's mass on O, the swaps); the masses sum to 1; E4 runs refused; the reading. The
    split: A + B is the loss and the terms' gradients on O's logit add up to the loss's; the rerun
    reproduces the original runs exactly on CPU (layer 1's mass on O at their logged checks) and refuses
    an existing checkpoint; the run conditions and the verdict on hand-set values; the reports;
  - stage E5: the head start's schedule; it reaches layer 1's logit for O only (not layer 2's, not the
    one-layer block), and with all logits equal it gives O e^b / (e^b + N − 1), 1/14 at 509 positions;
    with the head start at 0 the two scorings are identical, above 0 they differ; the readings on
    hand-set checks; refusals; a run: the step-0 check, the checks scored twice, the reading in the
    result, the report, the side-by-side table, prediction 3's counts.
  - the hintable walker's pilot: the episodes (stage C's prompt shape with the tree, the leaves listed
    and self-looped, the query; the deterministic labels by edge order, the uniform walker's coins, the
    same graph for both; the types absent from both graphs and from the tokens, outside the held-out
    names in training and inside them in the held-out sets; the requirement is C1's sample on its own
    stream; failures only, about a third matches); the tables reproduce the proposal's numbers (the
    ceilings, the slots, no feedback, the intended hints' ablation, 24 / 120, 3 / 9 and 4 / 20 optimal
    policies, the ablation ranges, the record-reachable predictions and the A₂ exceptions, log(P(B)/2));
    the pieces on a tiny walker (the forced record's dependence on the path; A's type on entry 1 at h₁'s
    RMS; the first merge reproduces C1's forward with E(type) as the key, the oracle's formula; withheld
    means unkeyed; the null entry's value is 0; W_f's scale; the collapse and the classes; T per arm; no
    gradient into the walker or C1; a deterministic head set learns a fixed batch; load_c1's refusals);
    tiny runs of both walkers (the checks, the 8 head sets scored, resume equal to an uninterrupted run,
    refusals, the report) and compare on hand-set results.
  - the hintable walker, steps 2 and 3: the forests (570 tokens, 16 queries, query 0's "?" at 494; internal
    nodes with 2 or 3 children, the 8 leaves self-looped and listed; starts internal, of height 1 to 3; a
    pure function; the hint kinds' shares, collisions, absent names absent; the eligible set, the non-child
    slots, the reference variant and the fork tags on hand cases; the teacher path eligible at every step,
    the targets and references; the variants' tokens; the pilot's trees in the walker's format; the query
    mask); the model on a tiny walker (vocabulary 2,071, the empty row at the names' RMS and never decoded,
    every other weight the stage A walker's; a query's outputs independent of another query's tokens and
    equal to a single-query prompt's; the eligible-set loss by hand; the consistency term 0 when the
    variants equal the original, no gradient into the reference; the losses fit a fixed batch);
    walk_check; the gate's analysis on oracle decodes (every cell 1.0) and on decodes that ignore the
    disfavorite or change under non-child hints; step 3 with oracle walkers (both columns 1.0, overall
    0.75) and with one that ignores the disfavorite; tiny runs (the checks, the gate on forests and on the
    pilot's trees, step 3, resume equal to an uninterrupted run, refusals, the report).
  - the margin check: its forks are the gate's stability forks (oracle decodes, and a walker that flips
    under non-child hints), the reference's share among eligible children by hand; the bins, the
    one-child row, the fraction of flips below 0.7 on hand rows; step 3's per-tree rows with oracle
    walkers (all kept) and with walkers failing at X or at A; a tiny run evaluated, stability and keep
    equal to result.json's; refusals (no checkpoint, a checkpoint short of the final step); the report.
  - the arms: the commitment term by hand (the entropy renormalized over the eligible set, at positions
    with two or more eligible children), it trains down on a fixed batch; the arm labels; a tiny run of
    the both arm records its weights, logs the entropy, writes margins.json; the report by arm; negative
    weights refused.
  - a run started from another's final checkpoint (resume_from) equals one uninterrupted run of the
    same recipe; its start step and checks; refusals (a recipe that differs, no more steps, the source
    not completed, its own directory). The 49 hint pairs: the queries; (a), the best fixed policy, the
    held-out choice, the intended pairs on hand tables; with an oracle walker everything 1.0 (overall
    0.75); a walker that ignores the disfavorite fails the intended pairs but keeps by favoring A₂ and
    revises by favoring B; the restricted best policies on hand tables whose global best lies outside
    the sets (exact over 9 and 16 pairs); the rule choosing step 4's walkers (the long walker first,
    then main's, at least two seeds); a tiny run evaluated (the restricted file's unrestricted best
    equal to pairs.json's), refusals, the report.
  - the unused favorite: the split heads compute the pilot's function; the split leaves the continue
    arm's updates unchanged (equal to the unsplit parameter's, gradient clipping triggered), each row
    keeping its moments and step, and two arms from one saved state share no optimizer tensor; the
    reset (the favorite's tensors as a fresh head set after manual_seed(seed), their state dropped, the
    rest as saved, the warmup reaching only them, near uniform: p × 2049 about 1); check 1's slopes on
    hand-set distributions (b = 0.2: −0.11 everywhere, +⅓ on matches only; the doc's table), the logit
    gradient against autograd, R < 10⁻⁶ left out and counted, the means of p_A; the readings; tiny runs
    (check 1's scores equal result.json's and its pooled probe the pilot's; check 2's checks, its
    restart equal to check 1, the continue arm equal to the pilot trained straight to the same step,
    resume equal to an uninterrupted run, the criterion's conditions, refusals, the report; the
    attention check: the pooled attention equal to result.json's, the two kinds averaging back to it,
    the head on h₁ and the prediction as defined, a missing checkpoint refused) and compare on hand-set
    results.
  - the shared merge: the clone computes the saved head's function (o″ per slot, both copies equal), the
    copies' gradients sum to the shared merge's, each copy holds its own clone of the saved AdamW state
    (step included, nothing shared), weight decay by the stripped name; independent merges from a step-0
    head equal the shared head; the balanced loss (half per kind on a batch with a third matches, mean
    weight 1; the original as the pilot's); the stages (S4 = o′ + S3 = the merge's o″; the probe per kind
    equal to the pre-check's split; an A planted in one kind read there only); section 1's predictions on
    hand reports; tiny runs: the clone's replica equal to the pre-check's continue arm, the fresh replica
    equal to the pilot trained from step 0, the four cells equal at step 0, resume equal to an uninterrupted
    run, section 1's S4 split equal to check 1's, refusals, the report; the readings and signatures on
    hand-set results. Step 4's signal on hand tables: a rescue at the avoid-only state 1 − p_A, a stable
    failure 0, the uniform walker's matched p_A (R_A/R − 1), a mismatched flip, a step-0 table by hand, the
    logit gradient against autograd over 2,049 entries, R = 0 counted, the classes; on a tiny run, the
    outcomes reproducing the 49 pairs' rates, the 64-pair variant holding them, the signal and its report.
  - step 4 (`hint_learned.py`):
    - the parts: the vectorized path codes equal `hint_walker.classify` on oracle and corrupted decodes; the oracle
      walker's per-tree tables reproduce the deterministic walker's objective, scores and whole-path rule; the 8-class
      collapse sums to one and merges back into the 7 classes; the class objective equals the brute-force sum over all
      2,049 × 2,049 entries, with the mapping and with the outside class; a failure no pair rescues is out of the
      loss with finite gradients; check 1's quantities with per-tree tables equal those with one table; the pool's
      permutation covers every index once per epoch, by the head seed; the relabeling; the scores with invalid first
      walks and the plateau's flag; the ceilings and the no-match bound on hand codes; the diagnostic on a hand head
      (A₁ the largest single entry, the empty class holding the mass: the probabilities, the two decodes, the
      expected success, the favorite off, the reading); the pre-check's expected scores against a brute-force sum over
      the four conditions' joint hint draws (49⁴ per tree) on random 0/1 tables, and its rows (A by the true match and
      by the disfavorite's judgment; the best per failure at least as good as every row on each failure).
    - tiny runs with the oracle walker: the pool's trees are the stream's and its codes the live tables'; the score
      trees' tables equal `hint_pairs --outcomes`; two replicates (different heads); checks, probes with A₂, the
      scores, the run without the mapping equal to the mapping's (the oracle ignores non-children), held-out types; an
      interrupted run resumed equals an uninterrupted one; the bench; refusals (a GPU other than the required one, a
      pool for another seed); the report; the diagnostic (the entries' decode reproduces the run's scores, the expected
      success and the favorite off; the probabilities and shares sum to one; read back from diag.json); the pre-check
      (the learned row reproduces the run's expected success, the best row bounds the others; read back).
    - the criterion by the revised rule and the predictions on hand-set results (2 of 3 replicates; a replicate that
      never left the plateau out of predictions 2–4).
  - step 4 with independent merges (`hint_indep.py`): the expected matched groups on a hand case (the product of the
    four conditions' acceptance probabilities); tiny runs with the oracle walker: the shared head sets equal step 4's
    run of the same seed and replicate (weights and scores), each independent head set equal to its shared one at step
    0, an interrupted run resumed equals an uninterrupted one, refusals (--mode pool, --bench_steps), the report against step
    4's run and pre-check; prediction 3's form and the predictions on hand-set results (a rule firing in 2 of 3
    replicates, row 6 at or above 0.90, the plateau's exclusions, predictions 1 and 4 failing).
    The best fixed mass on A: the bisection on hand cases (1/3 log q + 2/3 log(1 − q) peaks at 1/3; the endpoints); on
    the tiny run, q = 0 and q = 1 reproduce the run's rows 2 and 3, q* at least as good as a grid of q, the expected
    scores at q*, read back from fixed_mass.json; the pairs' revise rates from a hand outcomes file; the prediction's
    count.
  - the uniform walker's objective over its defaults (`hint_assign.py`): the eight assignment tables average to the pilot's
    table for all 49 pairs; both forcing pairs keep in all eight, avoid A revises in all eight on a mismatch, avoid-only
    keeps in the four where X defaults to A; the new objective equals the old when the eight tables are equal (and is
    below it with the real ones); at both slots uniform, the favor-A logit gradients are the draft's (±1e-6); the matched
    groups on a hand case. Tiny runs: the shared old cells equal the pilot's c1_main and oracle_main trained from step 0
    (weights and scores); at step 0 the four main cells of a source give the same logits and a twin's copies are equal;
    the checks and probes where set; an interrupted run resumed equals an uninterrupted one; the bench (nothing
    written); refusals; the report; compare on hand-set results (the criterion in 1 of 3 seeds, the four readings,
    prediction 4 not read, each prediction missing, the controls' check, a run on another GPU, favorites on A2); the feedback heads: both, the one on h1 first, the attention summing to 1, A at S1 from the head's own output).
  - the stochastic walker (`hint_stoch.py`): the path codes against `hint_walker.walk_check`; the two tables average to
    the tie rule's expected success, and at a cutoff of 0 both equal step 4's table; J_new = J_old = step 4's J with
    equal tables; G, S, rescues and reversals (and those decided at X), the collision cost and the invalid walks on
    hand-built cases; the starting gradient against `hint_learned.quantities`; the swap test on hand-set heads (an
    unconditional favorite loses 0, the ideal conditional head loses each reference); the choice of L and H (a pair, the
    tie-break, the limitation, one cutoff, none); the post-hoc check (no best pair common to both tables, the
    rule policy's count) on a hand-built case. The partial teacher on the tiny walker (all −1 and forcing the own
    choice equal greedy; top two's first is the argmax). Tiny runs with an oracle walker: the pool's step-4 fields equal
    step 4's pool (the reproduction check exact); the set tables equal the live ones; the pre-check's rows; the
    post-hoc check on the pool run (0 under greedy; written and read back; a file without the rule policy's count
    recomputed); one training
    job (32 head sets; the greedy shared cells equal step 4's head sets trained on the same pool; the cells of an arm
    equal at step 0; the evaluation under three rules; the probes); an interrupted run resumed equals an uninterrupted
    one; refusals; the reports; compare on hand-set results (the criterion, predictions 1–5, the readings, L against H).
  - the walker's own states (`hint_own.py`): the AUC (ties a half) and the binary probe on separable data; the ridge
    R² on a linear target and on noise; the own record keyed as `frozen_features` keys the stage A one; the coin split
    and the mass against the leader share on hand-set heads; the gate; compare on hand-set results (the criterion with
    the margins, parity, the stage A cells against step 5 on the same and another device, the secondary read and its
    condition, the readings, each prediction missing). On the real tiny hintable walker: the own first walk equals
    `hint_walker`'s (decodes, the two outputs at X, labels), each kept state decodes the next output, and the record
    job's first walks equal step 5's pool and sets exactly. With an oracle walker: the record job (paths exact, own.pt,
    own_record.json read back) and one training job (14 head sets; the stage A cells equal `hint_stoch`'s J_new H head
    sets trained on the same pool, weights and scores; the own cells start from their pair's weights but W_f; the coin
    split, the greedy scores, the probes); an interrupted run resumed equals an uninterrupted one; refusals (a record
    that differs from step 5's, a missing one, the wrong size, bad configs); the reports. The revision: the bilinear
    probe learns a rotated readout on a hand case; the ridge probe's per-row errors equal `ridge_probe`'s accuracy; the
    leader's share of the two most probable outputs; the revised condition replaces the first in compare; the job on
    the tiny pool (the ridge probe's accuracy equals the pre-check's; written and read back). The diagnostic: the
    minibatch fit reaches a rotated readout and stops by its rule; the error split; the rows (a type-added h₁ a row per
    observed type, as `key_entry1`); the job on the tiny pool (the score-tree fit in the head's exact setting equals the
    revised gate's probe; written and read back; the rule); A at h₂ (the preset: no type added, the pool fit only,
    its own file). The diagnostic on the saved weights (on the training job): the scores recomputed from the weights
    equal result.json's; the class masses sum to one per group and recombine to result.json's classes; the attention
    and the staged probes equal `probes_final`'s; the mass on A₂ by the margin at A recombines to the classes and to
    the coin's groups, the first walk recomputed equals the record's; the amendment's rule against its terms by hand
    (one walker: it cannot hold); the head-form probe for B at h₁ (the preset: B the target, no rule, its own file); a
    missing run refused; the report.
  - the committed action in the first value (`hint_value.py`, `hint_pilot.KV`): the original head (a tensor record)
    equals the pre-step-7 code bit for bit, outputs and every parameter's gradient; a `KV` whose values equal its keys
    gives the same outputs bit for bit; a `KV`'s attention is its keys' alone; `stage_tensors` reads a `KV`'s keys; the
    matched retry success split by the coin recombines to `rule_scores`' acceptance. On the real tiny hintable walker:
    the handoff walk decodes and keeps the states as `own_walks` does, bit for bit, c₁ points along E_hw(A), its checks
    hold with and without bf16 autocast, the capture is removed after; the handoff job on a pool built with the real walker is exact on every set (written, read back).
    With an oracle walker: one training job (the reference and variant 1 equal step 6's stage A and own independent
    oracle cells trained on the same pool, weights and scores, and the reference step 5's; variants 2 and 3 start from
    variant 1's weights but W_f, their values differ from the keys at entry 1 only, as defined); the flips (both flipped
    equals the other type; the normal mass equals the classes'), the coin splits recombine; the report (prediction 1 and
    the reference's checks on the same device; another device within the tolerance, step 5 not compared); an
    interrupted run resumed equals an uninterrupted one; refusals (the gate failing, inexact checks, a missing
    handoff, bad configs).
  - does the feedback head need the committed action (`hint_raw.py`): with the oracle walker, V1 and V3 trained in
    three head sets equal step 7's variants 1 and 3 trained in four on the same pool (weights, scores, flips, coin
    splits, classes, checks); `hint_value.cell_features` with step 7's default cells is unchanged, with step 8's
    cells V4's keys are V1's and its values the own record's raw (h₁, h₂, h₃); V4 starts from V1's weights but W_f;
    the derangement (a permutation without a fixed point, reproducible from its seed; refused for one position); the
    value permutations (the identity check, the seeds, the summaries over the draws, the coin groups recombining, draw 0
    of entry 1 on V4 recomputed by hand; refused for a cell whose values carry the type; a failing identity check
    writes no result); an interrupted run resumed equals an uninterrupted one; the report against step 7's run
    (prediction 1 on the same device); on edited runs, the readings (approaches, stays near, partial, both: another
    pattern; signed), "at least" inclusive and "below" strict at exact thresholds, prediction 2's counts, prediction 4
    averaged over seeds, predictions 3 and 5 on long s1.
  - can the walker revise a choice using a retained requirement (`hint_retained.py`): with the oracle walker, one
    training job. A·O and A·C1 equal `hint_own.train`'s stage A oracle and C1 cells on the same pool (weights, scores,
    coin splits, W_f scales) and step 5's at H. V3·O equals step 8's V3 and step 7's variant 3. A·O and V3·O trained in
    a two-cell job equal the four-cell job's (weights, scores, flips, coin splits, classes, probes). V3·C1 and A·C1
    differ from V3·O and A·O only in o′: the same features otherwise, the same initial weights but W_f, and V3·O's
    weights on V3·C1's features with the oracle's o′ give V3·O's output. Diagnostic 1: the threshold by hand (ties to
    the smallest), the balanced accuracy, the AUC and the scale on a hand-made example; the threshold's file written
    before the score trees' scores are computed; the two-candidate readout equal to `set_checks`'. Diagnostic 2: the
    checks hold, the gate-only row leaves the attention unchanged, "both" moves the favorite's mass on A to the other
    kind's, `split_merge` with equal inputs is `merge`; a failing check writes no result. The cost split adds up. An
    interrupted run resumed equals an uninterrupted one. The report: prediction 1 and the reported comparisons on the
    same device. On edited runs: the parity rows inclusive at the band, the opposing flag strict, prediction 5 signed
    and strict, predictions 3 and 4 on long s1, the seeds passing both, diagnostic 1's agreement across replicates.
  - what does the first key need (`hint_committed.py`): with the oracle walker, one training job next to step 9's.
    V3·O and V3·C1 equal step 9's code's cells bit for bit (weights, scores, flips, coin splits, classes, probes,
    swaps). V5 and V6 differ from V3 only in entry 1's key: entries 2 and 3 of the keys equal V3's, the values are
    V3's value tensors, entry 1 is exactly c₁ + rms(c₁)·unit(E) or rms(c₁)·unit(E), and every cell starts from V3·O's
    weights but W_f. V6's normalized first key is the same per observed type within a tolerance. The permutation:
    `permuted_c1` rescales the donor to the recipient's RMS and keeps the other rows, the identity gives c₁ back bit
    for bit, the key keeps the recipient's observation term, the identity check holds, both sources get the same
    donors and seeds, the summaries match the draws; a failing identity or swap check writes no result. The three-way
    cost split adds up. An interrupted run resumed equals an uninterrupted one. The report: prediction 1 on the same
    device, step 9's stage A cost. On edited runs: every matching reading row (two rows at once, none), the second
    table's rows, the parity band inclusive, the opposing flags strict, predictions 2-6 (prediction 5 one-sided in the
    drop, inclusive at its bounds), the donors' agreement, and a reproduction miss recomputed with step 9's V3 scores.
  - can the walker acquire the observation after committing (`hint_acquire.py`): on one tiny step 10 job, evaluation
    only. The lookup prompt: the walkers' format, 8 self-looped listed terminals and "⊥ > ⊥", the real chains A >
    type(A) and B > type(B), one draw for both assignments (the types exchanged), the reshuffle keeping the real
    chains' edges and terminals at their positions; each broken prompt fails its check (a distractor middle made a
    type, a target listed twice, a root pointed at A's terminal, A reused), another target count or repeated names are
    refused. A one-hot p gives the decoded key. The lookup job with a fake walker reading the prompt (copy failures, ⊥,
    unsure hops, the other type): the stored decodes and p, the summary against them, the forced handoff, the swap's
    follow rate equal to the accuracy, done once. The evaluation: step 10's V6·O and V6·C1 scores equal; every check
    holds (the supplied key rebuilt, correct decoded lookups give V6's keys and hints, the swap's equal the key-only
    flip, the reshuffle's identical, the bound, the error identity, the placebo as the mixture below its ceiling,
    section 1's identities); section 1's seeds and step 10's donors; V6's key rebuilt by hand. The refusals: a lookup
    store not `ok`, a changed prompt hash, a failing check (no result), step 10's checkpoint at another step. The
    report; on edited runs: the four reading rows and the binding sentence, predictions 2-6 inclusive at their
    thresholds, usefulness in 2 of 3 seeds, the swap on long s1 only, the replicates' lookups, step 10's donors.
