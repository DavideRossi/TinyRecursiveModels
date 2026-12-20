# Plan proposal: recovery from a failed branch

*Companion to discussion draft 4. 17 December 2026, revised 18 December after review. For a plan check before any code.*

## Questions

1. **Exclusion.** After a tentative branch reaches `⊥`, can the model recover from a protected outer state and still reach the target?
2. **Retention.** Can a fact met only inside a failed attempt survive the merge and decide a later choice? A second arm asks whether it survives as a fact, kept before its use is known.

**Out of scope for now:** learning when to start an exploration; inferring what to try next from *how* a branch failed; selecting which of several observations to keep (see "Later"); the retrofit at LLM scale.

## Setting (reused)

- **Task:** the `looped_lm/extrap` fork graphs with one branch point. Dead ends end in `⊥`; targets carry self-loops.
- **Context:** edge isolation, a target list isolated from the edges, and a frozen context.
- **Model:** phase-1 initialization, prelude 1, core 2, coda 1, width 256, 4 heads.
- **The walker:** the hard handoff. Only the decoded node's embedding passes to the next hop, teacher-forced in training. It is the only handoff that extrapolated in all three seeds; one of three soft-handoff seeds also did.
- **Halting** by fixed point.

## New components

| component | role | trained in |
|---|---|---|
| Absorbing `⊥` (`⊥ > ⊥`) | a failed walk settles: a repeated listed target means success (correct only if it is the true target), a repeated `⊥` failure, anything else or the budget running out `unresolved`. The hard decoder must include `⊥`; it currently decodes only node names | stage A |
| Proposal in the prompt (`Q: x try b1 ?`) | names the tentative branch; it comes before the `?` because attention is causal | stages A–B |
| Outer state: a dedicated position after the query | holds the question and the tentative choice; frozen during the walk. o is its core output, from a trainable embedding | stage B |
| Step record | each hop's vector before decoding, plus the outcome; discarded after the merge | – |
| Feedback head | attention from the outer state and the outcome over the step record | stages B–C |
| Gated update | o′ = o + g ⊙ W h. The decision's query is formed from o′ directly; no later position reads O, so its keys and values aren't recomputed (see "Later") | stages B–C |
| Decision readout | asked after the merge, whatever the outcome: test 1, keep or switch: a 2-way readout from o′; test 2, the exit: a pointer with its query from o′, over the context's edges in C1, over the mapping entries in C2 | stages B–C |

## Stages

**Stage A: the walker** (backbone trainable)
- **Data:** single-fork graphs. Walks start at the child of x named by the proposal, either branch, and run to the target (self-loop) or to `⊥` (absorbing).
- **Depth is counted from the proposed child,** so the curriculum includes genuine two-hop walks from the start. The existing generator has no fork at depth 1.
- **The other branch's length is drawn independently (1–4),** so branch length doesn't reveal the outcome.
- **Training:** teacher-forced handoff with supervision at every hop, `⊥` and its self-loop included. Depths 1 and 2 are mixed from the start, with a curriculum to depth 4.
- **After the last stage passes, training continues for a fixed 5,000 steps.** The gate is read on the final checkpoint, on a held-out set the stage checks never used. The first attempt stopped at the first check at or above 0.98, the gate's own line, and passed in 2 of 3 seeds.
- **Gate:** per-hop accuracy ≥ 0.98, and halting outcome (success or failure) ≥ 0.98, at the trained depths, in 3 of 3 seeds. CC's stage A plan pins the definitions: the minimum over every depth and hop, and each side separately.
- **Fallback, set before results:** if only the `⊥ > ⊥` hop misses the gate, decoding `⊥` is treated as terminal by rule rather than retraining.
- **Then freeze the walker.** This plays the role of the frozen backbone.

**Stage B: exclusion (test 1)**
- **Trained:** the outer position's embedding, the outcome embeddings, the feedback head, the gate and the decision readout. The walker stays frozen.
- **Data:** the proposal names the dead end in half the samples and the path in the other half.
- **One query per sample** in stages B–C, with the other components kept as distractors. Query 0 never saw later queries, so it is unaffected.
- **The decision is asked after success and failure alike:** keep the proposed branch after success, switch to the other after failure. Keeping and switching are scored separately. If only failures led to a decision, always switching would pass.
- **The sequence:** stage A's samples, cut after query 0's `?`, so the graphs are exactly stage A's and the other queried components become distractors. The outer position O follows the `?`; it runs once, with the context, and attends to everything before it (the `?` at iteration 1, never the walk). o is O's core output, from a trainable embedding initialized as the `?` row.
- **The step record:** each hop's final-norm readout h_k, k = 1 … the halting stop (all n_max = 10 hops without one), plus one entry for the outcome (success, failure, unresolved: learned embeddings). The feedback head's query is formed from o and the outcome.
- **The decision is binary, keep or switch** (from the third attempt on): a 2-way readout from norm(o′) (the control: from its own query input), cross-entropy on the observed outcome's labels. After a switch the harness appends `Q: x try c′ ?` with x's other child, as before.
  - **Why:** keep or switch is exactly the plumbing question test 1 asks. A node output also needs x's other child, a graph lookup unrelated to the claim, and the first two attempts failed on it (below).
  - **The first two attempts' decision output a node** (c after success, x's other child after failure) through a pointer: a query formed from o′, one attention over the context's 160 edges, each keyed by its source's and destination's embeddings; the decision the destination with the most attention mass, the loss −log of the mass on the label's edges. Keeping needs only c (one edge ends at c); switching also needs x.
  - **C1 keeps the pointer:** it needs no x, because one edge ends at the exit.
- **After a switch, a new query `Q: x try c′ ?` is appended.** O comes before it, so O can't see it. Q′ in turn sees only the prompt up to the target list (not query 0's tokens, not O) and takes query 0's position ids, so the frozen walker computes it exactly as a stage A query 0 asking c′ (in code, query 0's five positions rerun with c′).
- **Training:** a fixed 5,000 steps, no early stop (batch 128, AdamW, lr 1e-3, warm-up 200). Checks every 500 steps on split eval seed 12345, logged only. The final checkpoint is scored on seed 34567 (2,000 per depth, h = 1 … 4), which neither the checks nor stage A's gate read.
- **Scoring:**
  - success and failure are the walk's observed halting outcome. Keeping is scored on observed successes, switching on observed failures; both are the decision's labels too;
  - unresolved outcomes (stopped on an unlisted node, or no fixed point by 10) are left out of the loss and of keeping and switching, reported with their rate, and counted in end to end;
  - end to end: the final answer is the true target (keep: the first walk's halting node; switch: Q′'s; any output other than c or the other child is wrong);
  - the walker's own accuracy is the rule pipeline: the same frozen walks, with the decision made by rule (keep on success, switch on failure, unresolved wrong);
  - every criterion per seed, in 3 of 3 seeds.
- **Reading set before results (the first attempt):** keeping needs only c (one edge ends at c); switching needs x. On failure samples, the pointer's mass on x > c′, on x > c and on every other edge, and the decision's distribution over c, c′ and neither, are reported for each run's final checkpoint and at each check of main_s0. At 5,000 steps (set after a 1,000-step bench kept on every success and switched on no failure):
  - switching ≥ 0.98: test 1 is scored as planned;
  - failures stay on c: the outcome isn't changing the decision; the flag arm against main locates where;
  - failures mostly "neither": o′ lacks x. The fallback is a second pointer hop: the first finds the edge ending at c and reads its source; the second, with that source in the query, finds x's other edge. Not built yet.
- **Predictions:** the main arm passes in 3 of 3 seeds (keeping and switching ≥ 0.98 per seed, end to end within 0.02 of the rule pipeline); the outcome-flag arm is within 0.01 of the main arm; the control is within 0.01 too (reported, not gated).
- **First attempt, as produced:** test 1 doesn't hold, the main arm 0 of 3. Every run keeps; none switches. On failures the main and flag arms' pointer goes flat ("neither" in every failure): by the reading, o′ lacks x. The control stays on c.
- **Second attempt: the fallback, two pointer hops** (`pointer_hops 2`, all three arms). Hop 1: a query from o′ (the control: its own query input) over the edges, reading the attended edge's source embedding; intended: the edge ending at c, so it reads x. Hop 2: a query from [o′ ; hop 1's output] over the edges, as the first pointer; the decision is hop 2's. Everything else unchanged (a fixed 5,000 steps, the criteria), scored on a fresh seed, 45678. Reported in addition, on successes and failures separately: hop 1's mass on the edge ending at c; hop 2's on x > c′, x > c and everything else. **Predictions:** the main and flag arms pass test 1; the control is reported.
- **Second attempt, as produced:** test 1 doesn't hold, the main arm 0 of 3; the flag arm within 0.01 in 2 of 3. Hop 1 never found the edge ending at c (its mass there at most 0.006, an even spread's 1/160); hop 2 behaved as the first attempt's pointer: c after success, flat after failure.
- **Third attempt: the binary decision** (`decision binary`, all three arms), a fixed 5,000 steps, the criteria and scoring rules unchanged, scored on a fresh seed, 56789. **Prediction:** all three arms pass test 1.
- **Third attempt, as produced: test 1 holds; stage B is done.** The main arm passes in 3 of 3 seeds (keeping and switching 1.000, end to end within 0.001 of the rule pipeline), the flag arm within 0.01 in 3 of 3, the control within 0.01 too, as predicted. Every arm learned it by the first check (step 500). The control passing doesn't separate it from main: with a binary decision it reads u(outcome) straight from its query. Main's outcome reaches the decision through the record, the feedback head and the gated update; the record includes an explicit outcome entry, so this doesn't show the walk's states carry the outcome on their own.
- **End to end compares the final answer with the graph's target** (the end of the path child's chain), not the proposed walk's terminal.
- **Loss:** the decision only. The final answer is scored, not trained: the walker is frozen and receives a discrete node, so no gradient reaches the trainable parts from it.
- **Control without the protected state:** the decision reads the prompt and the outcome directly: its query is formed from the walker's iteration-1 readout at the `?` and the outcome. The proposal is written in the prompt, so we expect this control to match. Test 1 is therefore a plumbing test: it checks that the outcome reaches the decision, not that the protected state is needed.

**Stage C: retention (test 2)**
- **C1 and C2 run independently.** They differ in more than the timing of the mapping: the kind of key (a node embedding vs a dedicated symbol), the readout, and the mapping itself. Either could prove easier, and a difference in their accuracy can't isolate the effect of delaying the mapping.
- **The graph:** x branches into the dead end the proposal names (b1 → … → ⊥, with one marked edge) and the path's a1. a1 is a locked fork with exits e1–e4.
  - **All four exits lead to listed targets at the same depth,** so nothing in the graph shows which exit is correct.
  - **Distractor chains also contain marked nodes,** for the keys-visible control.
  - **The mark is generator bookkeeping:** it says where the key gets attached, never which key. It isn't written in the prompt, except in the keys-visible control.
- **Common to both arms:**
  - the key is drawn uniformly per sample, independently of the graph;
  - it is attached to the step record **only if the walker actually crosses the marked edge**, and never written into the context. We report the visit rate;
  - the walk (its nodes, length and outcome) is identical for every key;
  - after the merge, the step record is discarded. The decision readout, a pointer (a query from o′ over the context's edges, as in stage B's first attempt), picks an exit e, and the frozen walker walks from it through a new query `Q: a1 try e ?`, as in stage B. Chance is 1/4;
  - the loss is cross-entropy on the exit. The second walk is deterministic once the exit is chosen.
- **C1, direct.** The key is the correct exit itself: its node embedding, rescaled to the step vector's RMS as the handoff is, is added to the record. The decision readout is a pointer: a query from o′ over the context's edges, the exit read as the destination of the one edge ending at it (a1 > e). Unlike stage B's switch, it needs no x: one attention suffices, the query comes from o′, and the value it reads is the exit itself.
  - **Trained:** the feedback head, the gate and the decision readout. The walker and backbone stay frozen.
  - **Known cost:** the exit is an ordinary node token, so the record holds it together with the walker's current node, and the model must learn which of the two is the key.
- **C2, the box.** The key is one of four fresh symbols, K1–K4. After the merge, the mapping is appended as four entries (e.g. `lock: K3 > e1  K1 > e2  K4 > e3  K2 > e4`): a fresh random permutation of the keys onto the exits.
  - **What it adds:** in C1, storing the fact and storing the decision are the same thing. Here the key's meaning arrives only after the merge, so the model must keep the fact itself before knowing what it is for.
  - **The readout:** the query is formed from o′, and each mapping entry has its key symbol as its attention key and its exit as its value. In the walker the current node is in the querying position's own input before attention; here the key is in o′, so the query has to come from o′. Building the entries this way also removes two possible failures unrelated to retention: a two-step composition (read o′, then query the mapping), and the frozen prelude binding symbols it has never seen.
  - **Trained:**
    - four key embeddings, shared by the record and the mapping entries;
    - the feedback head and the gate;
    - the decision readout.
  - **Oracle-key check, before C2's result is read:** train the readout with the correct key placed directly in o′. It must solve the lock; otherwise a C2 failure says nothing about retention.
  - **Withheld mappings:** 6 of the 24 permutations are never used in training, and their results are reported separately.
  - **Auxiliary arm, only if C2 fails:** also decode the key from o′. If it helps, report it as a training benefit; whether it is necessary stays open.

## Evaluation

- **Loop disabled, keys visible:** each marked node shows its key in the prompt (C1 `b3 [e3]`, C2 `b3 [K3]`). Distractor marks carry decoy keys from the same set (in C1, the other exits), so the lookup is non-trivial. Measures whether the task can be solved directly.
- **Chain of thought:** the same network writing a trace with the same observations and reveal order (the walk, the key at the marked hop, then in C2 the mapping). Accuracy, tokens and serial steps.
- **Outcome flag only:** the feedback head replaced by the outcome. Expected at chance on retention.
- **Final node embedding only:** always `⊥`, so expected at chance. A leakage check.
- **Uniform pooling, if either arm succeeds:** retrain with the feedback head replaced by uniform pooling over the record, under the same conditions. Only one visited step carries a key, and distractors never enter the record, so we expect pooling to match. Stage C tests retention, not selection.
- **C2, all 24 mappings:**
  1. For each held-out graph and each of the four keys, run the walk and the merge once. Save o′ and everything before it; discard the step record.
  2. Reuse that state under all 24 permutations. This is exact: attention is causal and the mapping comes after the merge, so nothing saved depends on it.
  3. For each predicted exit, invert the displayed mapping to recover the implied key.
  4. Report, per seed: exit accuracy over the sweep; per state, consistency (the share of the 24 that imply the same key) and whether that key is correct; and the fraction of states correct under all 24. Withheld permutations are reported separately.
  - **Reading:** a state holding the key implies it under every mapping (consistency 1). A state holding a fixed exit implies each key 6 times (consistency 0.25). A consistent but wrong key means the state holds a definite fact, but the wrong one; scattered keys mean no definite key, or a faulty lookup. The strict all-24 fraction is harsh: at 0.97 per decision, with independent errors, about 0.48 of states would pass it.
- **Cross-graph feedback swap (optional):** give a recipient the donor's feedback, on a different graph with its own mapping. Tests whether the key's encoding still works in another context.
- **Reporting:** 3 seeds, held-out graphs, per seed.

## Criteria, set before results (proposed)

| test | supported if |
|---|---|
| Stage A | the gate above |
| Test 1 | keeping after success ≥ 0.98 and switching after failure ≥ 0.98, scored separately (success and failure as observed); end-to-end accuracy within 0.02 of the walker's own (the rule pipeline); the outcome-flag arm within 0.01 (absolute, on each of keeping, switching and end to end); each per seed, in 3 of 3 seeds. The control without the protected state is expected within 0.01 too, reported, not gated |
| Test 2, each arm | exit accuracy ≥ 0.90, conditional on the marked edge being visited, in ≥ 2 of 3 seeds (C2: over the full 24-mapping sweep); overall accuracy and the visit rate reported; the outcome-only and final-embedding-only arms within 0.03 of chance (0.25) |

**Readings if test 2 fails:**
- **C1 fails:** the gated update or the readout can't carry the fact. One check: attach the exit as a separate record entry instead of adding it to the hop's vector. If that passes, the problem was telling the key apart from the walker's current node.
- **C2 fails:** first the oracle-key check. If the readout solves the lock there, probe the feedback vector h and o′ for the key:
  - **In h but not in o′:** the gated update loses it.
  - **In neither:** the feedback head doesn't carry it.
  - **In o′:** the readout fails on learned states though not on the oracle's; compare the two states.

## Risks and checks

- **The walker isn't disturbed by the key.** The key is attached to the record, not fed into the walker, so the frozen walker is unaffected.
- **The decision must read the revised state.** A unit test checks that with g = 0 the decision equals the decision from o, and that changing W changes it.
- **Matched feedback swap, as an implementation check:** with the same graph, mapping and outer state, swapping the feedback must reproduce the donor's decision exactly. It isn't evidence: after the swap, the recipient's input to the decision is the donor's.
- **Stage B's decision combines two sources:** x, c and the outcome from o′, and x's children from the edges. One attention with its query from o′ suffices if o′ holds x and c, signed by the outcome. o is the frozen network's state at a new position, so nothing guarantees it holds x. Keeping needs only c, switching needs x: keeping ≥ 0.98 with switching failing reads as o′ lacking x, and the fallback is a second layer (the reading in stage B).
- **Shortcuts:**
  - the key is never in the context;
  - in C2, the mapping is fresh per sample and revealed only after the merge;
  - the return time is identical across keys;
  - the step record is discarded before the decision;
  - an audit checks that the exit can't be predicted without the key.
- **Teacher forcing only in stage A.** Stages B and C run the frozen walker on its own predictions, which stage A's gate makes reliable.

## Order, decision points and cost

1. **Stage A:** 3 runs, about 10–30 minutes each. Continue only if the gate holds.
2. **Stage B:** 3 arms (main, outcome flag only, the control) × 3 seeds, one per frozen walker: 9 runs of about 5 minutes. Continue only if test 1 holds. **Done:** test 1 holds on the third attempt (the binary decision).
3. **Stage C:** C1 and C2 independently, 3 runs each, plus the oracle-key check, the arms and the evaluations.

A few GPU-hours in total; CC's plan check should firm this up.

## Later

- **Retrospective selection:** several visited steps carry candidate keys, and which observation matters is revealed only near the end of the walk. This tests a separate ability from using a retained key once the lock appears.
- **A two-layer readout at a later position,** reading o′ through attention as a retrofit's later positions would. It needs O's keys and values recomputed from o′ (in the coda: O's prelude and core keys and values precede o and don't depend on it), and a unit test that later positions read o′, not o: a later position's output equals that of a full pass in which O's core output is replaced by o′.
- **Feeding the key into the walker's input:** the walk must stay stable while it carries the key.

## Code to scope (for the plan check)

- **Generator:** proposal tokens, absorbing `⊥`, depth counted from the proposed child, marks and keys, the locked fork, the mapping entries (C2), and the chain-of-thought trace variant.
- **Model:** `⊥` in the hard decoder, the outer position, the step record (the key attached only when the marked edge is crossed), the feedback head, the gate, and the decision readout (stage B: a 2-way readout from o′; a pointer with its query from o′ over the edges in C1, over the entries in C2).
- **Training:** flags for stages A–C, the withheld permutations, and the oracle-key check.
- **Evaluation:** a harness for the comparisons, including the 24-mapping sweep on saved states, uniform pooling and the probes.
- **Tests:** for all of the above.
