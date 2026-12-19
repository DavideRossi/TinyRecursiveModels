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
| Outer state: a dedicated position after the query | holds the question and the tentative choice; frozen during the walk | stage B |
| Step record | each hop's vector before decoding, plus the outcome; discarded after the merge | – |
| Feedback head | attention from the outer state and the outcome over the step record | stages B–C |
| Gated update | o′ = o + g ⊙ W h; the outer position's keys and values are then recomputed from o′, so later positions read the revised state | stages B–C |
| Decision readout | asked after the merge, whatever the outcome: test 1, keep or switch; test 2, the exit | stages B–C |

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
- **Trained:** the outer readout, the feedback head, the gate and the decision readout. The walker stays frozen.
- **Data:** the proposal names the dead end in half the samples and the path in the other half.
- **One query per sample** in stages B–C, with the other components kept as distractors. Query 0 never saw later queries, so it is unaffected.
- **The decision is asked after success and failure alike:** keep the proposed branch after success, switch to the other after failure. Keeping and switching are scored separately. If only failures led to a decision, always switching would pass.
- **The decision outputs a node:** c after success, the other child of x after failure. Its readout is built like C2's: a query formed from o′, one attention over the context's edges. o′ holds x and c by design, and the feedback must supply keep or switch.
- **After a switch, a new query `Q: x try c′ ?` is appended,** hidden from the outer and decision positions, so the frozen walker stays in distribution.
- **Loss:** the decision only. The final answer is scored, not trained: the walker is frozen and receives a discrete node, so no gradient reaches the trainable parts from it.
- **Control without the protected state:** the decision reads the prompt and the outcome directly. The proposal is written in the prompt, so we expect this control to match. Test 1 is therefore a plumbing test: it checks that the outcome reaches the decision, not that the protected state is needed.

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
  - after the merge, the step record is discarded. The decision readout picks an exit e from o′, and the frozen walker walks from it through a new query `Q: a1 try e ?`, as in stage B. Chance is 1/4;
  - the loss is cross-entropy on the exit. The second walk is deterministic once the exit is chosen.
- **C1, direct.** The key is the correct exit itself: its node embedding, rescaled to the step vector's RMS as the handoff is, is added to the record. The decision readout reads o′ and outputs the exit. One attention layer suffices: the query only has to find o′, and the value it reads is the exit itself.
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
| Test 1 | keeping after success ≥ 0.98 and switching after failure ≥ 0.98, scored separately; end-to-end accuracy within 0.02 of the walker's own; the outcome-flag arm within 0.01. The control without the protected state is expected within 0.01 too |
| Test 2, each arm | exit accuracy ≥ 0.90, conditional on the marked edge being visited, in ≥ 2 of 3 seeds (C2: over the full 24-mapping sweep); overall accuracy and the visit rate reported; the outcome-only and final-embedding-only arms within 0.03 of chance (0.25) |

**Readings if test 2 fails:**
- **C1 fails:** the gated update or the readout can't carry the fact. One check: attach the exit as a separate record entry instead of adding it to the hop's vector. If that passes, the problem was telling the key apart from the walker's current node.
- **C2 fails:** first the oracle-key check. If the readout solves the lock there, probe the feedback vector h and o′ for the key:
  - **In h but not in o′:** the gated update loses it.
  - **In neither:** the feedback head doesn't carry it.
  - **In o′:** the readout fails on learned states though not on the oracle's; compare the two states.

## Risks and checks

- **The walker isn't disturbed by the key.** The key is attached to the record, not fed into the walker, so the frozen walker is unaffected.
- **The revised state must reach later positions.** A unit test checks that later positions read o′ and not o.
- **Matched feedback swap, as an implementation check:** with the same graph, mapping and outer state, swapping the feedback must reproduce the donor's decision exactly. It isn't evidence: after the swap, the recipient's input to the decision is the donor's.
- **Stage B's decision combines two sources:** x, c and the outcome from o′, and x's children from the edges. One attention with its query from o′ suffices if o′ holds x and c, signed by the outcome. If stage B's decision fails, the fallbacks are a probe for x and c on o′, and a second layer.
- **Shortcuts:**
  - the key is never in the context;
  - in C2, the mapping is fresh per sample and revealed only after the merge;
  - the return time is identical across keys;
  - the step record is discarded before the decision;
  - an audit checks that the exit can't be predicted without the key.
- **Teacher forcing only in stage A.** Stages B and C run the frozen walker on its own predictions, which stage A's gate makes reliable.

## Order, decision points and cost

1. **Stage A:** 3 runs, about 10–30 minutes each. Continue only if the gate holds.
2. **Stage B:** 3 runs, minutes each. Continue only if test 1 holds.
3. **Stage C:** C1 and C2 independently, 3 runs each, plus the oracle-key check, the arms and the evaluations.

A few GPU-hours in total; CC's plan check should firm this up.

## Later

- **Retrospective selection:** several visited steps carry candidate keys, and which observation matters is revealed only near the end of the walk. This tests a separate ability from using a retained key once the lock appears.
- **A two-layer readout at a later position,** reading o′ through attention as a retrofit's later positions would.
- **Feeding the key into the walker's input:** the walk must stay stable while it carries the key.

## Code to scope (for the plan check)

- **Generator:** proposal tokens, absorbing `⊥`, depth counted from the proposed child, marks and keys, the locked fork, the mapping entries (C2), and the chain-of-thought trace variant.
- **Model:** `⊥` in the hard decoder, the outer position, the step record (the key attached only when the marked edge is crossed), the feedback head, the gate, recomputing the outer keys and values, and the decision readout (C2: a query from o′ over the entries).
- **Training:** flags for stages A–C, the withheld permutations, and the oracle-key check.
- **Evaluation:** a harness for the comparisons, including the 24-mapping sweep on saved states, uniform pooling and the probes.
- **Tests:** for all of the above.
