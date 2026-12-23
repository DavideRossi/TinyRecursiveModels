# Plan proposal: recovery from a failed branch

*Companion to discussion draft 5. 17 December 2026, revised 18 December after review. For a plan check before any code.*

## Questions

1. **Exclusion.** After a tentative branch reaches `⊥`, can the model recover from a protected outer state and still reach the target?
2. **Retention.** Can a fact met only inside a failed attempt survive the merge and decide a later choice? A second arm asks whether it survives as a fact, kept before its use is known.
3. **Selection** (stage D, added after stage C). When several steps of a failed walk carry keys, and which one matters is revealed only at the end, can the feedback head select the right step?
4. **Using the fact** (stage E, added after stage D). Can the model use a retained key for a purpose revealed after the merge, reading the lock itself rather than having the harness match it?

**Out of scope for now:** learning when to start an exploration; inferring what to try next from *how* a branch failed; a feedback head that has to find the cue in the record itself (see "Later"); a decision block that attends over the full context (see "Later"); the retrofit at LLM scale.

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
| Feedback head | attention from the outer state and the outcome over the step record | stages B–E |
| Gated update | o′ = o + g ⊙ W h. The decision's query is formed from o′ directly; no later position reads O, so its keys and values aren't recomputed (see "Later") | stages B–E |
| Decision readout | asked after the merge, whatever the outcome: test 1, keep or switch: a 2-way readout from o′; test 2, the exit: a 4-way choice among the locked fork's exits, supplied by the harness: o′ matched against the four exits' embeddings in C1, against the four mapping entries in C2 | stages B–C |
| Lock tokens and the decision block | stage E: the mapping as tokens after O (`lock:` and four `K > e` entries, edge-isolated, through the frozen network); a two-layer attention block at a decision position D over o′ and the lock, scoring the four exits | stage E |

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
  - **Stage C needs no pointer either:** the harness supplies the locked fork's four exits as the candidates.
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
- **C1 and C2 run independently, and with this readout they differ only in the key's form:** C1's key is the correct exit's node embedding (the walker's, frozen), C2's one of four trainable symbols K1–K4. In both, the decision scores o′ against four candidate vectors (C1 the exits' embeddings, C2 the mapping entries' key symbols), so the harness matches the retained key against the candidates. C2 therefore shows that the fact is kept, not that the model uses it for a purpose revealed later; that is stage E.
- **The graph** (`retention_data.py`): stage A's prompt layout, cut after query 0's `?` (160 edges in random order, `T:` and 8 listed targets in random order, `Q: x try b1 ?`; the `?` at slot 494 in every sample).
  - **The lock:** x > b1 > … > b_w > ⊥, the dead end the query names (w uniform over 1–4, the walk depth from b1), and x > a1; a1 > e1 … e4, each e_i reaching its own listed target t_i in d hops (d uniform over 1–4, independent of w, the same for all four exits), with t_i > t_i. w + 4d + 10 edges.
  - **All four exits lead to listed targets at the same depth,** so nothing in the graph shows which exit is correct.
  - **The rest, as in stage A:** 4 distractor components of stage A's proposal shape (never queried), then target-less padding (a source and two dead ends) while it fits, the filler with the rest, and `⊥ > ⊥`.
  - **The marked hop is drawn uniformly along the dead end:** j uniform over 1 … w, the marked edge b_j > b_{j+1} (b_{w+1} = ⊥, so the ⊥ edge is markable and w = 1 has its cell), so the key isn't at a fixed record index. The walk from b1 crosses it at iteration j + 1 (iteration 1 decodes b1).
  - **Distractor marks:** one marked edge on every other dead end, drawn the same way, with a decoy key uniform over all four keys (decoys from only the other three would give the key away by elimination). Generator bookkeeping, never in the prompt, used only by the keys-visible comparison.
- **The key** is drawn from its own random stream, so the prompt is identical for every key: the four exits in a random candidate order, the correct candidate uniform over the four, and C2's mapping σ uniform over **all 24 permutations, in training and evaluation** (no withheld permutations: with this readout they would score exactly as the trained ones).
- **Common to both variants:**
  - the key is attached to the step record **only if the walker actually crosses the marked edge** within its walk (iteration j decodes b_j and iteration j + 1 decodes b_{j+1}, at or before the stop), and never written into the context: h_{j+1} + rms(h_{j+1})·unit(k). The visit rate is reported;
  - the walk (its nodes, length and outcome) is identical for every key;
  - O, the record, the feedback head and the gated update as in stage B; the record is then discarded;
  - **the decision is a 4-way choice among the locked fork's exits, supplied by the harness:** score_i = (W_q norm(o′)) · (W_k v_i) / √W, v_i the exit's embedding (C1) or entry i's key symbol (C2, its value the exit). The frozen walker then walks from the chosen exit e through `Q: a1 try e ?`, as in stage B (query 0's slots rerun with a1 and e). Chance is exactly 0.25;
  - **the loss is cross-entropy on the correct candidate, over the visited samples** (unvisited samples are scored, not trained). The second walk is scored, not trained.
- **Trained** (both variants, from a fresh start, not from stage B's heads): the outer position's embedding e_O, the outcome embeddings, the feedback head, the gate, the decision readout; in C2 also the four key embeddings, shared by the record and the mapping entries. Main: C1 591,616 parameters, C2 592,640.
- **Precondition, before any training:** the frozen walkers on stage C graphs with w = d = h, split eval seed 67890, 2,000 graphs per h: walk 1 (`Q: x try b1 ?`, the failure side) and walk 2 from each of the four exits (`Q: a1 try e ?` from a parent with four children, which stage A never showed; the success side), to the stage A gate's standard and definitions (every hop cell, teacher-forced, and halting on each side ≥ 0.98, at each h). **If it fails for a walker:** stop and report; a fallback (continuing stage A with four-child forks in the data, under a new gate) would be decided then.
- **C1, direct.** The key is the correct exit itself: its node embedding, rescaled to the step vector's RMS as the handoff is, added to the record.
  - **Known cost:** the exit is an ordinary node token, so the record holds it together with the walker's current node, and the model must learn which of the two is the key.
- **C2, the box.** The key is one of four fresh symbols, K1–K4. After the merge, the mapping (e.g. `lock: K3 > e1  K1 > e2  K4 > e3  K2 > e4`, a fresh random permutation of the keys onto the exits) is supplied as four entries, each with its key symbol as its attention key and its exit as its value; never tokens, never through the walker.
  - **The readout:** the query is formed from o′. In the walker the current node is in the querying position's own input before attention; here the key is in o′, so the query has to come from o′. Building the entries this way also removes two possible failures unrelated to retention: a two-step composition (read o′, then query the mapping), and the frozen prelude binding symbols it has never seen.
  - **Auxiliary arm, only if C2 fails:** also decode the key from o′. If it helps, report it as a training benefit; whether it is necessary stays open.
- **Oracle arms, C1 and C2:** no record and no merge: o′ = o + rms(o)·unit(k), the correct key placed directly in o′ (o from e_O fixed at the `?` row); only the readout (and C2's keys) train: C1 131,328 parameters, C2 132,352. **Threshold ≥ 0.98:** below it, a failure of that variant's main arm says nothing about retention.
- **No outcome-flag or final-node runs: they are at chance by construction.** The key is added only to the record's copy of h_{j+1}, and the walk is identical across keys, so any arm that doesn't read the keyed entry sees identical inputs for every key. A unit test replaces both: with the keyed entry masked, o′ and the decision are identical across keys.
- **Training:** a fixed 10,000 steps, no early stop (batch 128, AdamW, lr 1e-3, warm-up 200). Checks every 500 steps on split eval seed 12345, logged only. The final checkpoint is scored on split eval seed 78901 (2,000 per w), which neither the checks nor the precondition read.
- **Scoring, per run:** the visit rate; **the conditional accuracy** (the correct exit chosen, over the visited samples: the criterion); the overall accuracy; end to end (walk 2 from the chosen exit halts on the correct exit's target) and its ceiling (walk 2 from the correct exit); each per w, per (w, j) and per the distance from the keyed entry to the stop. A walk-1 error (success or unresolved) is scored by whether the marked edge was visited, whatever the outcome. End to end and its ceiling are reported, not gated.
- **First batch:** the 3 precondition jobs; only if they hold, C1 and C2, main and oracle × 3 seeds (12 runs). Uniform pooling only for a variant whose main arm passes.
- **Predictions, set before results:** the precondition holds for all 3 walkers; both oracles ≥ 0.98; C2 main passes (conditional accuracy ≥ 0.90 in ≥ 2 of 3 seeds); C1 main is uncertain, because the exit embedding is mixed into a step that also holds the walker's node. C1 is reported per w and j either way.
- **The precondition, as produced: holds, 3 of 3 walkers.** Lowest hop cell 0.996 / 0.999 / 0.998, lowest halting 0.989 / 0.997 / 0.995 (s0 / s1 / s2; the lowest halting on walk 2, s0 at h = 4).
- **C1 and C2, as produced: test 2 holds for both.** Main passes in 3 of 3 seeds for each variant (conditional accuracy C1 0.998–0.999, C2 1.000), both oracles in 3 of 3 (1.000); every prediction met, C1 included. Visit rate 0.996–0.998; the unvisited samples score about chance; end to end within 0.005 of its ceiling. No trend with w, j or the distance to the stop; C2 main_s0 at 1.000 from the first check. C2 main_s0's check loss jumps at step 6,000 (0.009 to 0.200, then down to 0.082) while its accuracy stays 1.000; a guess: confident, arbitrary outputs on the key-less samples, which the loss averages in. It is consistent with the pooling runs, where the same kind of jump comes entirely from the unvisited samples; not tested on main_s0 itself (no split logged, no rerun).
  - **Caveats:** the key is injected into the record's copy of one step (the walker never carries it); only one step carries a key, so selection isn't tested; the harness matches the key against the candidates, so C2 shows the key survives the merge, not that it is used for a purpose revealed later.
- **Uniform pooling:** for both variants (both main arms passed), 3 seeds each, as the main runs; the checks and the score log the loss split by visited and unvisited samples. **Prediction, set before results:** pooling passes for both variants (conditional accuracy ≥ 0.90 in ≥ 2 of 3 seeds), since only one step carries a key.
- **Uniform pooling, as produced: holds for both variants, 3 of 3 seeds each,** as predicted. Conditional accuracy C1 0.995 / 0.996 / 0.995, C2 1.000 each. The loss on visited samples C1 0.014–0.016, C2 0.000; on the unvisited samples (18–34 per run) C1 4.1–7.1 and C2 9.7–31.3 nats a sample, confident and arbitrary. C2 pooling s0's check loss jumps too (0.272 at step 5,000), from the unvisited samples alone (visited 0.000).
  - **Reading:** with one keyed step, carrying the key doesn't need selection. C2 pooling equals main (1.000 in every cell); C1 pooling dilutes slightly with w (0.987–0.989 at w = 4, against main's 0.997–0.999). Selection is the next question (stage D).

**Stage D: selection (test 3)**
- **The question:** with every step of the dead end keyed and the step that matters named only at the end, does the feedback head select the right step? Stage C's single keyed step was carried as well by uniform pooling, so it didn't test this.
- **What is reused, unchanged:** the frozen stage A walkers (`blrA_s{0,1,2}`), stage C's graph and prompt (`retention_data.py`), C2's key form (four trainable symbols K1–K4) and its readout (o′ scored against the four mapping entries' key symbols, the mapping σ uniform over all 24 permutations, revealed after the merge), O, the step record, the feedback head (its query from [unit(o); u]), the gated update, walk 2.
- **The graph:** stage C's, with w uniform over 2–4 (w = 1 would key a single step). The rest of the lock (x > a1, the four exits at depth d uniform over 1–4) as in stage C.
- **Every dead-end step carries a key, distinct within the sample:** κ, a random injection of the steps 1 … w into K1–K4 (the first w of a random permutation). **Step b_i is the iteration that decodes b_i** (iteration i; stage C's convention: the key on the entry that decodes the node). Its entry is h_i + rms(h_i)·unit(K_{κ_i}), only if the walk reached it: iterations 1 … i decoded b_1 … b_i, at or before the stop. No key on the ⊥ step or later.
- **The cue:** m uniform over 1 … w; the cue is E(b_m), the walker's frozen embedding of the cued step's node, added RMS-matched to the outcome entry: u′ = u(outcome) + rms(u)·unit(E(b_m)). u′ is both the record's outcome entry and the outcome part of the feedback head's query, so the cue is in the record and in the query. **The label** is the exit the mapping pairs with κ_m: candidate i with σ_i = κ_m. The keys, the cue and the mapping come from the key stream, so the prompt and the walk are the same whatever they are.
- **Visited:** the walk reached every keyed step (iterations 1 … w decoded b_1 … b_w, and no stop or stop ≥ w). The loss is cross-entropy on the correct candidate over the visited samples; the others are scored, not trained.
- **The feedback head is unchanged:** the cue reaches it through u′. A head that has to find the cue in the record itself is a "Later" item.
- **Arms:** main and uniform pooling (stage C's: W_v of the mean of the record's normed entries, the cue included in the mean as part of u′), 3 seeds each, one per frozen walker.
  - **No-cue arm: no run, capped at 1/w by construction.** m is independent of everything else the model sees, so without the cue the label is uniform over the w keys present: at most 1/w (pooled over w = 2–4, about 0.36). A unit test checks that without the cue the scores are the same for every m.
  - **Pooling is near 1/w almost by construction:** the mean keeps which keys are present (so 1/w, not 1/4) but nearly forgets which key sat on which step; only the normalization of each entry and the gate's nonlinearity couple a key to its step. Run as the contrast.
  - **No oracle arm:** the decision is stage C's C2 decision exactly (a key in o′ matched against the four mapping entries), whose oracle scored 1.000 in 3 of 3.
- **Trained:** C2's pieces, from a fresh start: e_O, the outcome embeddings, the feedback head, the gate, the readout and K1–K4. The cue uses the walker's frozen embedding and adds nothing. Main 592,640 parameters, pooling 396,032 (as C2).
- **Training:** a fixed 10,000 steps, no early stop (batch 128, AdamW, lr 1e-3, warm-up 200). Checks every 500 steps on split eval seed 12345 (1,000 per w), logged only. The final weights are scored on a fresh split eval seed, 89012 (2,000 per w = 2, 3, 4; stage C's 78901 would give stage C's graphs again). If main is still rising at 10,000 steps, it is reported as still learning, and not extended unless decided then.
- **Scoring, per run:**
  - the visit rate; **the conditional accuracy** (the correct exit chosen, over the visited samples: the criterion); the overall accuracy; 1/w alongside; end to end and its ceiling (reported, not gated); each per w and per (w, m);
  - the loss split by visited and unvisited samples, at the checks and the score;
  - **the feedback head's attention (main):** the mass on the cued entry and how often it is the argmax of the record, per w and m; the mass on the other keyed entries, on the unkeyed hop entries and on the outcome entry. Reported, no line;
  - the errors: the chosen key read as the step it sits on (offset from m) or as a key absent from the walk;
  - **the walker's own match, in every report:** per visited sample, the record entry with the highest E(b_m)·h_i over the walk's entries (the head is tied to the embedding, so this is the walker's own logit for b_m at each step), how often it is entry m, and how often m + 1, per (w, m). It doesn't depend on the trained pieces.
- **Criteria, set before results:** a main run passes with conditional accuracy ≥ 0.90; test 3 holds if main passes in ≥ 2 of 3 seeds. **The reading rule:** main's pass counts as evidence that the head selects only if pooling stays below 0.90 (every pooling seed's conditional accuracy below 0.90); if pooling reaches 0.90, main's pass is reported as not showing selection.
- **Predictions, set before results:** main passes; pooling within 0.05 of 1/w at each w (0.50, 0.33, 0.25), failing the 0.90 line.
- **If main fails, in order:**
  1. the walker's own match: if E(b_m)·h_i isn't highest at entry m, the cue doesn't name the step on the walker's side, and the failure says nothing about the head;
  2. attention near uniform with accuracy near 1/w (a plateau like pooling's): the head never moved from its start; the check curves show it;
  3. the argmax on entry m + 1: the head matches the step's input node (b_m enters iteration m + 1), not the decoded one;
  4. the argmax right but the answer wrong: the value path blurs the key; the mass on the other keyed entries, and whether the errors go to keys present or absent. A run with the attention forced onto entry m would decide it, planned only then;
  5. accuracy falling with w: w = 2 against w = 4.
- **As produced: test 3 holds,** main 3 of 3 seeds (conditional accuracy 0.997 / 0.999 / 0.999; 0.996–0.999 of the attention on the cued entry, the argmax 0.997–0.999, no trend in w or m); pooling below 0.90 in 3 of 3 (0.354 / 0.360 / 0.355), so by the reading rule main's pass counts as evidence that the head selects. Both predictions met: pooling within 0.05 of 1/w at every w in 3 of 3, its loss on visited samples ln w (a uniform guess among the keys present). The walker's own match is 1.000 in every (w, m) cell, never m + 1. Main's errors (16 / 6 / 8) show no off-by-one.
  - **Caveat:** the cue is in the walker's own output code, so the step it names already scores highest before any training; the head used a working address, it didn't have to find one (a head that finds the cue in the record itself: "Later").

**Stage E: using the fact (test 4)**
- **The question:** can the model use a retained key for a purpose revealed after the merge, reading the lock itself? In C2 the harness scored o′ against the mapping entries' key symbols and turned the matched key into its exit. Here the mapping comes as tokens, and the model outputs the exit.
- **What is reused, unchanged:** stage C2: the frozen stage A walkers, the graph and prompt (`retention_data.py`, w uniform over 1–4, one keyed step at the marked hop j), K1–K4, O, the step record, the feedback head, the gated update, visited (the marked edge crossed), walk 2. σ uniform over **all 24 permutations, in training and evaluation**; no withheld permutations.
- **The lock as tokens, after O:** `lock:` and four entries in the graph's edge format, `K_σ(e) > e`, one per exit, **listed in a random order per sample** (drawn from the key stream after σ, independent of σ; the prompt and the walk are unchanged).
  - **Masks:** edge isolation. Each entry sees BOS and its own earlier tokens; `lock:` sees BOS and itself. Nothing before the lock sees it, and the lock sees nothing of the prompt or O.
  - **Positions:** every entry gets the position ids of the edge list's last edge (3·edges − 2 … 3·edges: 478–480); `lock:` gets the `T:` slot's (481). Edges were trained only at slots 1–480, and shared ids make each entry's states independent of its place in the listing.
  - **The frozen network** runs the prelude and core once over the lock (iteration 1, as for O and the context). The block reads their core outputs, the space o lives in.
  - **Embeddings:** the K tokens use the trainable K1–K4 rows, the same rows that key the record; `>` and the exits use the walker's frozen embeddings; `lock:` has a trainable embedding initialized as the `T:` row.
- **The decision position D and the block** (scaffolding; attending over the full context is a later variant):
  - D has a trainable embedding e_D (initialized as the `?` row). It enters only the block, not the frozen network.
  - The block: two layers, one head each, width 256, pre-norm, no MLP, no positional encoding, each attending over [o′; the 13 lock positions]. Layer ℓ: x_ℓ = x_{ℓ−1} + Σ_j a_ℓj W_vℓ norm(s_j), with a_ℓ = softmax_j((W_qℓ norm(x_{ℓ−1}))·(W_kℓ norm(s_j))/√W) and x_0 = e_D.
  - Intended: layer 1 fetches the key from O; layer 2 finds the entry with that key and reads its exit. The harness supplies no key/value split and doesn't group positions into entries.
- **The decision is a 4-way choice among the four exits,** in stage C's candidate order (independent of the listing): logit_i = (W_o norm(x₂))·E(e_i)/√W, E the walker's frozen embeddings. Chance is exactly 0.25. Cross-entropy on the correct exit, over the visited samples (the oracle: all). Walk 2 from the chosen exit, as in stage C (scored, not trained).
- **Arms,** 3 seeds each, one per frozen walker:
  - **main:** as above;
  - **oracle:** no record and no merge: o′ = o + rms(o)·unit(K_{k*}), o from e_O fixed at the `?` row (C2's oracle). It tests whether the block can read the lock from tokens; a precondition for reading main.
- **Trained,** from a fresh start: main, C2's pieces without its readout (e_O, the outcome embeddings, the feedback head, the gate, W_f, K1–K4), plus e_D, the `lock:` embedding, the block and W_o: 921,856 parameters. Oracle: K1–K4, e_D, `lock:`, the block and W_o: 461,568.
  - K1–K4 start as random directions at the walker's embedding RMS: they now enter the frozen network, where the scale matters (C2's record normalized them).
  - Gradients reach K through the record and, through the frozen prelude and core, through the lock tokens. None reach the walker.
- **Training:** a fixed 10,000 steps, no early stop (batch 128, AdamW, lr 1e-3, warm-up 200). Checks every 500 steps on split eval seed 12345 (1,000 per w), logged only, on the drawn mapping. The final weights are scored on a fresh split eval seed, 90123 (2,000 per w = 1 … 4). If main is still rising at 10,000 steps, it is reported as still learning, and not extended unless decided then.
- **Scoring, per run:**
  - **the 24-mapping sweep:** o′ is saved once per sample. This is exact: the lock comes after the merge, and nothing before it sees it. For each of the 24 mappings, with the sample's own listing order, the chosen exit is inverted to the key it implies. **The accuracy over the sweep** (the criterion): the share of the 24 implying k*, averaged over the visited samples (the oracle: all). The drawn mapping's accuracy alongside;
  - **consistency** per state: the share of the 24 implying its modal key. Its distribution (24/24, 18–23, 12–17, 6–11), its median, and how often the modal key is k*. A state that kept the key implies it every time; one that kept a fixed exit implies each key 6 times in 24;
  - **the attention:** layer 1's mass on O; layer 2's mass on the correct entry by token (K, `>`, e), on the other entries, on O and on `lock:`;
  - the visit rate, the loss split by visited and unvisited samples, end to end and its ceiling (reported, not gated); each per w, and the accuracies per (w, j).
- **Criteria, set before results:** the oracle ≥ 0.98 over the sweep in 3 of 3 seeds, a precondition for reading main (below it, main says nothing about use). A main run passes with conditional accuracy over the sweep ≥ 0.90; test 4 holds if main passes in ≥ 2 of 3 seeds.
- **The reading rule, set before results:** layer 2's mass on the correct entry, by token type. Mass on the correct e token: it read the binding. Mass on the correct K token with accuracy near chance: it found the key but couldn't read the exit.
- **Predictions, set before results:** both arms pass; main's consistency near 1 (median 24/24, ≥ 0.95 of visited states at 24/24; reported, not gated). Less certain than earlier stages: the composition (fetch the key, then match it and read the exit), and the frozen network binding symbols it has never seen.
- **If they fail, in order:**
  1. **The oracle fails:** rerun it with a one-layer block whose query comes from o′ (this removes the composition). If that fails too, give the lock as vectors E(K)+E(e), one per entry (this removes the frozen binding). *Revised after the first attempt; see below.*
  2. **The oracle passes, main fails:** a linear 4-way probe for K on main's o′ (fit on 4,000 states, tested on another 4,000), with the oracle's o′ as the reference; and layer 1's mass on O.
- **First attempt, as produced: the oracle passes in 1 of 3 seeds, so test 4 isn't read; main is at chance in 3 of 3.**
  - **The oracle:** accuracy over the sweep 0.250 / 0.995 / 0.436 (s0 / s1 / s2).
  - **Main:** 0.250 / 0.250 / 0.250, consistency median 6 of 24 in every run (each key implied equally often, as a fixed exit would). The consistency prediction was met in 0 of 3.
  - **The walks were fine:** visit rate 0.996–0.998, end to end within 0.006 of its ceiling (0.990–0.999). No run shows a trend with w or j.
  - **Over training:**
    - oracle s1: 0.51 at steps 500–1,000, 0.67 at 1,500, 0.978 at 2,000, 0.987–0.996 from step 2,500 on; layer 1's mass on O 0.75 from step 500;
    - oracle s2: at chance until step 8,500, then 0.44 from step 9,000 to the end (training loss 1.07 at the end);
    - oracle s0 and every main run: training loss ln 4 = 1.386 throughout; main's layer 1 mass on O 0.000 at every check.
  - **s1's reading fits neither reading set before results:** 0.995 with layer 2's mass on the correct entry at K 0.055, `>` 0.044, e 0.007, and 0.805 on the other three entries. One possible mechanism, untested: reading the other entries' exits and choosing the remaining one (which still reads the binding).
  - **s2's split:** 0.249 of its states at 24/24 with the correct modal key, the rest at 6/24 (a fixed exit): 0.249 × 1 + 0.751 × 0.25 = 0.437, against the measured 0.436. Layer 2's mass splits the same way: 0.249 on the correct e, 0.751 on O. A guess, untested: one of the four keys solved (no breakdown by key was logged).
  - **The plateau guess, untested:** in the failed runs the attention is close to one-hot on a single token type, and the type changes between checks (oracle s0 moves among K, `>` and e). This looks like saturated attention on a plateau that only some seeds leave (s1 at about step 1,500, s2 at about 8,500, s0 never), rather than something the block can't do.
- **Fallback (i), the second attempt:** removes the composition, and nothing else.
  - **The block:** one layer, its query W_q norm(o′), over the 13 lock positions only (not O). x₁ = e_D + Σ_j a_j W_v norm(s_j); the decision as before, logit_i = (W_o norm(x₁))·E(e_i)/√W. The residual base stays e_D, so the decision sees the lock only through the attention, and o′ only through the query.
  - **Unchanged:** the lock, its masks and positions, the arms, the initialization scheme (weights N(0, 0.02), K at the walker's embedding RMS, e_D the `?` row, `lock:` the `T:` row), the seeds (0, 1, 2), 10,000 steps, the criteria and the scoring. The values drawn at initialization differ from the first attempt's, because one layer fewer is drawn.
  - **Sizes:** main 724,736 parameters, the oracle 264,448.
  - **Both arms in one batch;** main is read only if the oracle passes in 3 of 3.
  - **Added logging,** at the checks and the score unless stated: each layer's attention entropy (nats; uniform is ln 13 over the lock, ln 14 with O); the logit scale (the std of q·k/√W over the attended positions); at each logged training step, the gradient norm reaching W_q and W_k (before clipping); accuracy per key k* (the drawn mapping, and the sweep at the score); the last layer's mass on the other entries split by K, `>` and e; the first check at or above 0.98.
  - **Predictions, set before results:** the oracle passes in 3 of 3 and is past 0.98 by step 2,000 (the check at step 2,000); main passes in ≥ 2 of 3, with consistency near 24/24 (median 24/24, ≥ 0.95 of visited states at 24/24).
- **The second fallback, revised before the second attempt's results:** oracle s1 showed that the frozen binding can be read (0.995 with the lock as tokens). So if (i) still stalls in some seeds, the next step is starting the attention near uniform (small initial query and key weights), not the lock as vectors E(K)+E(e).
- **Fallback (i), as produced: the oracle holds in 3 of 3, so test 4 is read, and it doesn't hold: main passes in 0 of 3, at chance.**
  - **The oracle:** accuracy over the sweep 0.996 / 1.000 / 0.991 (s0 / s1 / s2), consistency median 24/24 (0.957 / 1.000 / 0.916 of states at 24/24), 0.985–1.000 for every key; the first check at or above 0.98 at steps 1,500 / 500 / 1,000. Its prediction (3 of 3, past 0.98 by step 2,000) is met.
  - **Main:** 0.250 over the sweep in every seed, consistency median 6 of 24, about 0.25 for every key. Its prediction (≥ 2 of 3, consistency near 24/24) is not met.
  - **The walks were fine:** visit rate 0.996–0.998; the oracles' end to end within 0.009 of its ceiling.
  - **Main's collapse, from the new logging:**
    - the gradient norm reaching W_q: 3–5e-3 at step 100; 4e-6 to 5e-5 at step 300; 7e-6 / 8e-9 / 1e-8 at step 500; between 1e-7 and 1e-11 after that;
    - the attention entropy at most 0.004 from the first check (step 500) on, against 2.565 for uniform; the logit scale 8.6 / 16.1 / 8.6 at step 500, up to 32 (s0 at step 1,000), then shrinking under weight decay to 11.5 / 5.2 / 6.1 at the end;
    - all the mass on a single position that isn't the correct entry (s0 an arrow, s1 `lock:`, s2 a K token; in s0 the position moves between checks); the loss at ln 4 throughout.
  - **The oracles' attention:**
    - s1: one-hot on the correct entry's e token (1.000, entropy 0.000) from step 500: it read the binding, the first reading set before results;
    - s0 and s2: spread (entropy 2.05 / 2.12), 0.69 / 0.62 on the other entries' e tokens and at most 0.03 on the correct entry. This fits neither reading set before results; it is the first attempt's s1 pattern, consistent with elimination (read the other three exits, choose the remaining one). The mechanism is untested;
    - gradient norms on W_q of 0.3–0.8 in s0 and s2 throughout; the loss falls from step 200.
  - **The reading, untested:** in main, o′ carries the key only weakly at first. W_f starts at N(0, 0.02), so the merge adds little, while the oracle's key sits at o's full RMS. Main's query is then nearly the same for every sample; the attention can't use it, Adam's fixed-size steps grow the logits until the softmax saturates, and after that almost no gradient reaches the query, the merge or the feedback head.
  - **The revised second fallback is dropped:** the attention already starts near uniform (an initial logit scale of about 0.10 and an entropy of about 2.560 of 2.565, simulated with random unit-RMS inputs through N(0, 0.02) projections at width 256), and the collapse happens during training.
- **The third attempt: W_f at o's scale,** testing the reading. Main only (the oracle has no W_f; fallback (i)'s oracle runs stand).
  - **The one change:** W_f initialized so that the update g ⊙ W_f f starts at about o's RMS. The scale is picked from a step-0 batch (the first training batch): W_f's initial draw is multiplied by mean rms(o) / mean rms(g ⊙ W_f f) over that batch (g doesn't depend on W_f, so the ratio is exact), and the factor and both RMS values are reported.
  - **Unchanged:** the one-layer block of fallback (i), everything else in it, the seeds (0, 1, 2), 10,000 steps, the criteria and the scoring. Main is read against fallback (i)'s oracle (3 of 3).
  - **Added logging, detached from training:** at every check, a linear probe for K on o′ and the same probe on f (4-way logistic regression with a small L2 penalty, fit on half the check's visited samples and scored on the other half).
  - **Predictions, set before results:** main passes in ≥ 2 of 3, with consistency near 24/24; in the passing seeds, no collapse (the attention entropy above 1 and the gradient norm reaching W_q above 1e-4 through step 1,000), and the probe for K on o′ above 0.9 by step 1,000.
  - **Next steps, set now:** if main still collapses, cap the attention logits (a soft cap) with the same W_f initialization. If that also fails, the auxiliary arm decoding K from o′, counted as a training benefit only.
- **The third attempt, as produced: main passes in 0 of 3, at chance; all four predictions are missed.**
  - **Main:** 0.250 / 0.251 / 0.250 over the sweep (s0 / s1 / s2), consistency median 6 of 24, 0.237–0.263 for every key. The four predictions: main passes in ≥ 2 of 3 (0 of 3); consistency near 24/24 (6 of 24); no collapse through step 1,000 (collapse in every seed, so in no passing seed); the probe for K on o′ above 0.9 by step 1,000 (never above 0.9 in any seed).
  - **The walks were fine:** visit rate 0.996–0.998, the ceiling 0.992–0.998.
  - **The W_f factors** (from the step-0 batch): 22.9 / 79.5 / 26.6. rms(o) is 0.62 / 2.01 / 0.74; the update's RMS was 0.027 / 0.025 / 0.028 before the scaling and equal to rms(o) after. W_f's default draw had left the update at 1/23 to 1/80 of o.
  - **The collapse timeline, as in fallback (i):**
    - the gradient norm reaching W_q: 3.4e-3 / 2.6e-3 / 4.6e-3 at step 100; 1.1e-4 / 2.1e-4 / 2.1e-6 at step 300; the lowest through step 1,000 3.9e-9 / 1.2e-18 / 9.8e-8, with brief returns to 1e-4–8e-4 (s0 at step 700; s2 at steps 400, 600 and 1,000; s1 at steps 6,000 and 9,000);
    - the attention entropy at most 0.002 at the first check (step 500) and at most 0.006 at every check, against 2.565 for uniform;
    - the logit scale 10.8 / 30.8 / 5.7 at step 500, at most 10.8 / 69.1 / 18.1 over the checks, 5.7 / 55.4 / 8.9 at the end;
    - all the mass on one position per sample, always of one token type, on the correct entry in about a quarter of the samples: a K token (s0), an e token (s1), an arrow (s2; a K token at step 500); the loss at ln 4 throughout.
  - **The probes for K** (half the check's visited samples fit, half scored; chance 0.25):
    - on o′: 0.688 / 0.255 / 0.819 at step 500, 0.634 / 0.262 / 0.267 at step 1,000, 0.801 / 0.250 / 0.240 at the end; the highest 0.801 (s0, the end), 0.361 (s1, step 4,000), 0.819 (s2, step 500);
    - on f: 0.693 / 0.258 / 0.849 at step 500, 0.838 / 0.253 / 0.237 at the end.
  - **f loses the key in s1 and s2:**
    - s2: 0.849 at step 500, 0.237 at step 1,000 and exactly 0.237 at every later check, as if f no longer varies with K;
    - s1: up to 0.535 at step 4,000, then 0.253 at step 4,500, the check where the logit scale jumps from 13.9 to 37.7; about 0.25 after that;
    - s0, for comparison: f's probe rises slowly from 0.63 to 0.84 while the accuracy stays at chance.
  - **The reading from fallback (i) isn't supported.** The update at o's RMS didn't prevent the collapse, which came by step 300–500 as before while o′ carried the key at 0.69 (s0) and 0.82 (s2). The caveat: o′ never reached the predicted 0.9, so this isn't a clean refutation.
  - **The reading now, untested:** early on, the gradient reaching W_q and W_k is mostly noise. Adam's steps have a fixed size whatever the gradient's consistency, so they grow the logits (logit scales of 6–69 at the checks) while the loss stays flat at ln 4. The softmax saturates on some position, and after that the gradient dies. The oracle escapes because its gradient is consistent from step 0: its key sits at o's full RMS in every sample.
- **The fourth attempt: QK-norm,** the pre-set next step (a cap on the attention logits) in this form. Main only: the oracle doesn't use the merge, and fallback (i)'s oracle runs (3 of 3) stand.
  - **The change:** in the block and in the feedback head, q and k are scaled to unit length, and the logits are τ·cos(q, k) with τ fixed at 5, in place of q·k/√W. No logit leaves [−5, 5]: over the 13 lock positions, one position can still take up to 1 / (1 + 12 e^−10) ≈ 0.9995 of the mass, but the logits can't run away. No parameters are added (main 724,736).
  - **Why not a tanh soft cap:** c·tanh(z/c) loses its slope once the raw logits run away, which is the same dead end as the saturated softmax.
  - **Unchanged:** the W_f initialization at o's RMS (computed with QK-norm in place), fallback (i)'s one-layer block, the seeds (0, 1, 2), 10,000 steps, the criteria and the scoring, both probes. The logged logit scale is now the std of τ·cos.
  - **Predictions, set before results:** main passes in ≥ 2 of 3, with consistency near 24/24; the gradient norm reaching W_q stays above 1e-4 through step 1,000; the probe for K on o′ is above 0.9 by step 2,000. The last two are counted over main's three seeds.
  - **The stopping rule:** if this attempt fails, the auxiliary arm decoding K from o′ (counted as a training benefit only). If that also fails, stage E stops and is written up as: the lock can be read when the key is clean (the oracle, 3 of 3), but retention and use didn't train together in this setup.
- **The fourth attempt, as produced: test 4 holds.** Main passes in 2 of 3 (s0, s2); the oracle holds in 3 of 3 (fallback (i)'s runs).
  - **Main:** 1.000 / 0.250 / 0.994 over the sweep (s0 / s1 / s2); consistency median 24 / 6 / 24 of 24, with 1.000 / 0.000 / 0.956 of the visited states at 24/24; the drawn mapping 1.000 for every key in s0, 0.992–0.997 in s2, 0.243–0.254 in s1. The first check at or above 0.98 at steps 1,500 (s0) and 3,000 (s2). The walks were fine (visit rate 0.996–0.998).
  - **The W_f factors:** 22.556 / 79.037 / 26.150 (close to the third attempt's; the feedback head's attention now uses QK-norm).
  - **The predictions:**
    - main passes in ≥ 2 of 3: met (s0, s2);
    - consistency near 24/24: met in both passing seeds;
    - the gradient norm reaching W_q above 1e-4 through step 1,000: partly met, 1 of 3 (s0, lowest 1.4e-3). s2 dipped to 4.1e-5 (the interval ending at step 700) and recovered; s1 fell to 1.2e-6;
    - the probe for K on o′ above 0.9 by step 2,000: partly met, 2 of 3 (s0 at step 1,000, s2 at step 1,500; s1 never, its highest 0.830).
  - **s0:** the training loss falls from step 300–400 and the training accuracy reaches 0.98 by step 1,100; the checks read 0.358 at step 500, 0.899 at 1,000 and 1.000 from 1,500 on. The lowest entropy through step 1,000 is 1.218. By the reading rule it **read the binding**: 0.946 of the attention on the correct entry's e token (entropy 0.333). The probe for K on o′ is 0.868 at step 500 and 1.000 from step 1,000. Its gradient on W_q falls to about 1e-8 after step 1,500, with the loss at 0.000: convergence, not a collapse.
  - **s2:** a near-collapse first (entropy 0.846 at step 500, the gradient on W_q down to 4.1e-5 at step 700), then the loss falls from step 1,400, as the probe on o′ passes 0.9 (0.937 at step 1,500). The checks read 0.461 at step 1,500, 0.962 at 2,500 and 0.99 from 3,000. Its final attention is spread (entropy 1.821): 0.764 on the other entries' e tokens and about 0.01 on the correct entry, the pattern of fallback (i)'s oracles s0 and s2.
  - **s1:** near one-hot on one arrow per sample from step 500 (entropy 0.032 at step 500, at most 0.15 at every check), the logit scale about 2.5, the gradient on W_q 1e-7 from step 1,500, the loss at ln 4 throughout. The key is in o′ (0.79–0.83 through step 1,500) but isn't read; the probe on o′ then drifts down to 0.463 at step 6,500 and back to 0.64–0.71, ending at 0.675 (o′) and 0.710 (f).
  - **The unvisited samples** (34 in s0, 18 in s2; no key in the record, outside the loss and the criteria) get confident wrong answers in the passing seeds: loss 16.8 (s0) and 8.2 (s2).
  - **Untested:**
    - the cap likely made the difference against the third attempt: the same seeds, the same W_f initialization and the same block, QK-norm the only change;
    - s1 saturated inside the cap: τ = 5 still allows about 0.9995 of the mass on one position;
    - s2 escaped a near-collapse and ended on the elimination pattern (reading the other entries' exits and choosing the remaining one; the mechanism is untested);
    - the unvisited samples' confident wrong answers: nothing in training asks for an uncertain answer when the record carries no key.
  - **The reading:** reading the lock is easy when the key is clean (the oracle, 3 of 3). Retaining and using the key together, from the use signal alone, trained in 2 of 3 seeds, only with capped attention, after three failed attempts.
  - **A dated note (2026-12-22, after stage E2), revising the reading above:** with the open-vocabulary objective (stage E2), retention and use trained in 12 of 12 runs (main 3 of 3 with ordinary attention and 3 of 3 with QK-norm, the oracles likewise). They trained at least 5× faster: the first check at or above 0.98 came at step 100 in 11 of 12 runs and at step 300 in the twelfth, against steps 1,500 and 3,000 for stage E's passing main seeds (stage E checked only every 500 steps). They trained without the cap, and only by retrieval. So the fragility seen in stage E belongs to the four-way objective, which gives the value path no early gradient, not to retaining and using the key as such (the mechanism untested).
  - **The stopping rule is not triggered:** this attempt passed.

**Stage E2: an open-vocabulary objective**
- **The question:** does stage E's result hold when the decision isn't restricted to the four exits? The mechanism check found two algorithms in stage E. Main s0 and oracle s1 retrieve the correct exit (top-1 among all 2,048 node names). Main s2 and oracles s0 and s2 eliminate the wrong ones: the correct exit wins only because the choice is restricted to four.
- **The one change:** the existing decision vector is scored against all 2,048 node embeddings with the existing formula, (W_o norm(x₁))·E(n)/√W, with cross-entropy on the correct exit's vocabulary index. Decoding is over all node names, and a prediction outside the four exits is a failure.
- **Unchanged:** the lock, the frozen walkers, W_f scaled to o's RMS (main; the oracle has no W_f), fallback (i)'s one-layer block (its query from o′), the schedule (10,000 steps), the scoring set (split eval seed 90123, 2,000 per w), the 24-mapping sweep. Fresh heads.
- **Runs (12):** main and oracle × {ordinary attention, QK-norm τ = 5} × seeds 0–2. With QK-norm, the oracle's block uses it too; it has no feedback head.
- **The criteria, per attention type:**
  - the oracle's precondition: its open-vocabulary accuracy over the sweep is ≥ 0.98 in 3 of 3 seeds (stage E's line);
  - main passes with open-vocabulary accuracy over the sweep, on visited samples, ≥ 0.90 in ≥ 2 of 3 seeds;
  - main is read only if that type's oracle passes 3 of 3.
- **The sweep:** an off-list prediction can't be inverted through the mapping, so it is recorded as invalid and counts as a failure for the accuracy. Consistency is computed over the valid predictions (per sample, the share of its valid mappings implying the modal key), with the invalid share alongside.
- **Measurements:**
  - the exits' total probability mass; accuracy within the four exits (the argmax over their logits) and over the full vocabulary; the off-list rate;
  - the retrieval/elimination z-scores and decomposition (stage E's mechanism check): at the end over the sweep, and at every check on the drawn mapping;
  - attention entropy and logit scale; the gradient norms on W_q and W_k; the probes for K on o′ and f; the loss against both reference levels, ln 2048 = 7.625 and ln 4 = 1.386.
- **The checks:** every 100 steps for the first 2,000, every 500 after (36 checks), on split eval seed 12345 (1,000 per w, the drawn mapping).
- **Predictions, set before results:**
  1. passing runs show positive retrieval (correct exit z ≥ 3, full-vocabulary top-1 ≥ 0.5), possibly with elimination too (wrong exits z ≤ −3): the reading is positive retrieval or hybrid;
  2. the first check with exit mass ≥ 0.9 comes no later than the first check with within-four accuracy ≥ 0.5. If within-four accuracy never reaches 0.5, it is reported as such;
  3. QK-norm: main passes in ≥ 2 of 3;
  4. ordinary attention: main passes in ≥ 2 of 3 (the least certain).
- **The reading, set now:** a run with exit mass near 1 (≥ 0.95) and the loss stalled near ln 4 (within 0.1) found the candidates but never used the key. It is read on the final score's drawn mapping.
- **Stage E2, as produced: the criterion holds for both attention types.** Main passes in 3 of 3 with ordinary attention and 3 of 3 with QK-norm; each type's oracle holds in 3 of 3.
  - **Every run:** 1.000 open-vocabulary accuracy over the sweep (s0 / s1 / s2 alike), no invalid predictions, no off-list predictions, exit mass 1.000, consistency over the valid predictions 1.000 (median); the walks fine (visit rate 0.996–0.998, end to end equal to its ceiling, 0.992–0.998).
  - **The mechanism:** positive retrieval in all 12. The correct exit's median z is 6.82–7.37, it is top-1 among all 2,048 node names in every unit, and its score comes from its own attended e token (+6.83 to +7.39). The wrong exits sit at z −0.00 to 0.05, and a wrong exit's own e term is never below 0.
  - **The final attention on the correct entry's e token:** 0.994–1.000 with ordinary attention for main (entropy 0.000–0.043), 0.973–0.990 for the oracle (entropy 0.068–0.175); 0.717–0.950 for main with QK-norm and 0.697–0.902 for the oracle (entropy 0.31–0.74), with 0.26–0.28 on `lock:` in both QK-norm s2 runs.
  - **The predictions:**
    1. passing runs show positive retrieval: met, 12 of 12 (none a hybrid);
    2. the first check with exit mass ≥ 0.9 no later than the first with within-four accuracy ≥ 0.5: not met, 12 of 12, reversed in every run (within-four accuracy ≥ 0.5 at step 100, exit mass ≥ 0.9 at step 600);
    3. QK-norm, main ≥ 2 of 3: met (3 of 3);
    4. ordinary attention, main ≥ 2 of 3: met (3 of 3).
  - **The reading set before results** (found the candidates, never used the key) applies to no run.
  - **The course: ranking first, scale second.**
    - At the first check (step 100): the correct exit is the argmax over all node names in 0.755–1.000 of the checked samples (11 runs at 0.983–1.000, main with ordinary attention s1 at 0.755), at z 5.25–5.83; 0.75–0.99 of the attention is on the correct e. Yet the exit mass is 0.0022–0.0024, about the uniform 4/2048 = 0.0020, and the loss 7.00–7.25 (ln 2048 = 7.625): the logits are ordered but small.
    - From step 100 to step 600 the loss falls to 0.019–0.036 and the exit mass rises to about 0.97, while the ranking stays fixed and the logits' scale grows.
    - The wrong exits sit at z ≈ 0 from the first check on (main with ordinary attention s1: 0.25 at step 100, about 0 from step 300), so the mass that grows is the correct exit's alone.
    - The first check at or above 0.98 (open vocabulary): step 100 in 11 runs, step 300 in main with ordinary attention s1. Training accuracy reaches 1.00 by step 200 (step 400 in that run). The probe for K on o′ is above 0.9 at the first check in every run.
    - The gradient norm reaching W_q falls below 1e-4 before step 1,000 in every run, but only after the loss is near 0 (about 0.001 by step 800): convergence, not stage E's collapse.
  - **Untested:**
    - why the open objective avoids stage E's plateau: raising all four exits against the other 2,044 names lowers the open loss but cancels in a four-way softmax, so the value path can learn from step 0, with a consistent gradient, to copy the attended e token's exit. Once it copies, attention on the correct e moves the correct logit directly, so the query gets a consistent gradient too;
    - the caveat: the checks start at step 100, and by then the copying was already selective (the wrong exits at z ≈ 0), so a non-selective phase, if there was one, isn't seen;
    - prediction 2's failure: the exit mass tracks the logits' scale, not candidate identification.

**Stage E3: a later position uses the revised state**
- **The question:** can a later position, not o′ itself, carry out the use? In E2 the query came from o′. Here the decision position D starts from a learned embedding and has to fetch the key from o′ before finding the exit.
- **The one change from E2:** D starts from a learned embedding e_D (initialized as the `?` row) and passes through a two-layer block, ordinary attention, one head per layer, each layer over [o′; the 13 lock tokens]. This is stage E's first-attempt block: layer 1's query is W_q norm(e_D), the same for every sample, and layer 2's is W_q norm(x₁). Layer 1 is meant to fetch the key from o′, layer 2 to find the matching exit. The decision is (W_o norm(x₂))·E(n)/√W over all 2,048 node names.
- **Unchanged from E2:** the frozen walkers, W_f scaled to o's RMS (main), open-vocabulary cross-entropy, the schedule (10,000 steps), the scoring set (split eval seed 90123, 2,000 per w), the 24-mapping sweep. Fresh heads.
- **Runs (6):** main and oracle × seeds 0–2.
- **The criterion, as E2:** the oracle's open-vocabulary accuracy over the sweep ≥ 0.98 in 3 of 3 (the precondition); main passes with it ≥ 0.90 on visited samples in ≥ 2 of 3; main is read only if the oracle passes 3 of 3.
- **Measurements:**
  - checks at steps 10, 25, 50 and 100, then every 100 to 2,000, then every 500 (39 checks), on split eval seed 12345 (1,000 per w, the drawn mapping);
  - at each check: the ranking (correct exit z, full-vocabulary top-1) and the probability mass; the probes for K on o′, on f and on D's state after layer 1 (x₁); layer 1's mass on O and its entropy; layer 2's mass by token type and its entropy; the gradient norms on each layer's W_q and W_k (the mean over the training steps since the previous check);
  - at the end: the retrieval/elimination decomposition as in E2, each position's terms summed over the two layers, with each layer's total part alongside;
  - the swap test at the end, on the scoring set's labelled samples under the drawn mapping, with exact donors. A donor is the same sample with another key, drawn uniformly from the other three (a fixed generator); the tokens, the lock and the mapping are the sample's own. The donor's o′ goes to layer 1 only, then to layer 2 only (and to both, as a reference). Reported per swap: how often the open-vocabulary decision follows the donor's key (names the exit whose key under the sample's mapping is the donor's) and how often it is unchanged (equals the sample's own unswapped decision).
- **Predictions, set before results:**
  1. the oracle passes 3 of 3;
  2. main passes in ≥ 2 of 3;
  3. in every passing seed, the first check with open-vocabulary accuracy ≥ 0.98 comes later than E2's for the same seed (E2's run with ordinary attention, the same arm). E2's checks started at step 100, so equal at step 100 counts as not later;
  4. passing seeds use positive retrieval (correct exit z ≥ 3, full-vocabulary top-1 ≥ 0.5); the layer-1 swap is followed ≥ 0.9; the layer-2 swap leaves ≥ 0.9 unchanged. Counted over the passing runs of both arms.
- **The fallback, set now:** if main fails while the oracle passes, read the layer-1 probe and layer 1's mass on O first, then rerun main with QK-norm (τ = 5). If the oracle fails, main isn't read.
- **Stage E3, as produced: the criterion holds.** The oracle passes 3 of 3 (1.000 each); main passes 2 of 3 (s1 and s2 at 1.000, s0 at 0.499). The walks were fine (visit rate 0.996–0.998; in the passing runs end to end equals its ceiling, 0.992–0.998). The fallback isn't triggered.
  - **The predictions:**
    1. the oracle passes 3 of 3: met;
    2. main passes in ≥ 2 of 3: met (s1, s2);
    3. the first check at ≥ 0.98 later than E2's in every passing seed: not met. It is later in only 3 of 5 passing runs (main s2 200 vs 100, oracle s0 200 vs 100, oracle s2 200 vs 100), earlier in main s1 (200 vs 300) and equal in oracle s1 (100 vs 100);
    4. positive retrieval, the layer-1 swap followed ≥ 0.9, the layer-2 swap unchanged ≥ 0.9: met in 5 of 5. Correct exit z 6.23–7.29, full-vocabulary top-1 1.000, the wrong exits at z 0.00–0.01; the layer-1 swap followed in 0.998–1.000; the layer-2 swap unchanged in 0.999–1.000 (followed 0.000); the donor's o′ in both layers followed in 1.000.
  - **A division of labour in every passing run:** layer 1's direct part of the correct exit's score is 0.00 (z units), layer 2's +6.23 to +7.30; layer 2 ends on the correct e (0.987–1.000). Layer 1 ends on O (0.971–1.000) in four runs; main s2's layer 1 ends 0.750 on O and 0.250 on `lock:`, entropy 0.000.
  - **The course:**
    - Steps 10–25: nothing moves (loss 7.623–7.625, near-uniform attention). Yet the probe for K on x₁ is already 0.975–1.000 at step 10 in every run.
    - Step 50: the loss starts to fall (7.598–7.616); the probe on x₁ dips in main (s0 0.259, s1 0.66, s2 0.748; the oracles 0.96–1.00).
    - Steps 100–200: the passing runs reach ≥ 0.98 open-vocabulary accuracy, x₁'s probe back at 0.99–1.00; the loss is below 0.01 by step 700 in all five.
    - Layer 1's mass on O stays low while the task is learned: 0.05–0.25 at steps 100–500. It first reaches 0.9 only after the loss is near 0: step 900 (main s1, oracle s0), 1,000 (oracle s1), 1,800 (oracle s2); never in main s2.
    - Main s2: layer 1's mass on O rose to 0.69 at step 800 and fell to 0.18 by 1,600. At step 1,700 the loss jumped to 1.464 (accuracy 0.916); from then on layer 1 holds 0.70–0.76 on O and 0.16–0.30 on `lock:`, its entropy falling to 0.000 at the end.
  - **Main s0, stuck at half:**
    - the probes for K on o′ and f are 1.000 at steps 10–25 (o′ 0.996 at step 50, f 0.996 at step 100). The probe on o′ falls to 0.624 at step 100 and to 0.483 at step 200; f to 0.483 at step 200. Both stay near there to the end (o′ 0.47–0.53, f 0.482 at every check from step 300), as does x₁ (0.49–0.51 from step 200);
    - accuracy (open and within four) 0.48–0.51 from step 200 to the end. The exit mass grows to 0.873 and the loss falls to 1.29;
    - at the end, over the sweep: the correct exit's median rank 2, z 4.43 against 2.74 for the wrong exits (reading: neither). Layer 2 puts 0.358 on the correct e and 0.270 on the other entries' e tokens; layer 1 0.21–0.31 on O from step 200 on (0.253 at the end), entropy 2.04;
    - the swap test: layer 1 followed 0.504, unchanged 0.504; layer 2 followed 0.175, unchanged 0.896;
    - the gradients stay large (W_q after step 300: layer 1 0.21–0.66, layer 2 0.55–1.96), so this isn't stage E's collapse. The fallback's first step reads 0.504 for the layer-1 probe and 0.253 for its mass on O, but the key is already lost in o′.
  - **Untested:**
    - s0's failure: a 4-way probe stuck near 0.5 in o′, f and x₁ together fits the four keys having merged into two indistinguishable pairs. Training would then split the mass between the correct exit and its pair-mate. K1–K4 are shared between the record and the lock, so merged key embeddings would blur both at once. If so, QK-norm on the block (the pre-set fallback) wouldn't address it (the key check: not pairs but a 3 + 1 merge, with the embeddings distinct);
    - main s2's 0.750 / 0.250 split in layer 1 may encode the key: one key of four sending layer 1 to `lock:`, the others to O;
    - layer 1 needs little mass on O: at the start its near-uniform attention (about 1/14 on O) already puts the key in x₁, so layer 2 can use it before layer 1 concentrates;
    - prediction 3: the step-100 resolution is too coarse to show a cost of 2 steps reliably.

**Stage E3, the key check (no training)**
- **The question:** where did main s0's key merge, and does main s2's layer-1 split encode the key?
- **One evaluation job** on the existing checkpoints: E3 main s0, E3 main s2, and E2 main s0 (ordinary attention) as the reference. On the scoring set (split eval seed 90123, 2,000 per w), over the labelled samples.
- **Measured, per run:**
  - the pairwise cosine similarities of K1–K4 (and their norms);
  - the 4×4 confusion matrix of implied keys over the 24-mapping sweep (rows the sample's key, columns the implied key, with the invalid share alongside);
  - per-key 4-way probes for K on o′ and f (stage E's probe, fit on half, scored on the other half), with their confusion matrices: which keys the probe confuses;
  - two layers: layer 1's attention on O and on `lock:` per key (the drawn mapping), with the share of samples putting more on `lock:` than on O.
- **The pairings, fixed now:**
  - a confusion matrix *pairs keys* when each key's most-confused other key is mutual (two pairs), that partner holds ≥ 0.25 of the row, and the diagonal plus the partner ≥ 0.9;
  - K1–K4 *form two pairs* when the pairing with the largest summed cosine has both within-pair cosines ≥ 0.9;
  - they are *distinct* when every off-diagonal |cosine| < 0.5.
- **Readings, set before results:**
  - s0: if K1–K4 form two pairs (cosine ≥ 0.9 within a pair) and the sweep's confusion matrix shows the same pairs, the merge is in the key embeddings. If K1–K4 are distinct (all |cosine| < 0.5) but the confusion still pairs keys, the merge is in the feedback/gate path. Otherwise neither reading applies;
  - s2: if one key sends layer 1 mostly to `lock:` (mean mass > 0.5) and the other three mostly to O (each > 0.5), the split encodes the key.
- **The key check, as produced:**
  - **s0, by the rule: neither reading.** K1–K4 are distinct (off-diagonal cosines −0.053 to 0.189; norms 1.91–2.24), but the sweep's confusion merges three keys instead of pairing them. K4 is kept exactly (its row 1.000 on K4; no other key implies it). Rows K1, K2 and K3 have the same spread over K1 / K2 / K3, about 0.27 / 0.33 / 0.40 (invalid 0.003–0.004), whichever of the three is the sample's key. So accuracy is 0.25 · 1 + 0.75 · 1/3 = 0.50: a 3 + 1 merge, not two pairs.
  - **Where s0's key is lost: already in f.** The probe on f predicts K3 for every sample keyed K1–K3 and K4 for K4 (0.500), so f carries one bit, K4 or not. The probe on o′ shows the same 3 + 1 split (0.504). Layer 1 shows it too: 0.753 on O with K4, 0.086 with the other three.
  - **s2: the split encodes the key, by the rule.** With K2, layer 1 puts 1.000 on `lock:`; with K1, K3 and K4, 1.000 on O. The 0.750 / 0.250 split is one key in four. Its keys are distinct (cosines −0.048 to 0.216) and decoded exactly.
  - **The reference, E2 main s0:** cosines 0.071 to 0.454, every key decoded exactly. E3 s0's keys are further apart than these.
  - **Untested:**
    - my recorded reading for s0 (two merged pairs, in the key embeddings) is wrong on both counts. The pattern fits the feedback/gate path, but that reading was set for pairs, so by the rule it doesn't apply;
    - how f lost three keys: the probes on o′ and f were 1.000 at steps 10–25 and fell at steps 100–200, so training removed the distinction while the embeddings stayed apart. Which piece (the feedback head's attention, W_v, the gate or W_f) isn't measured;
    - s2's K2 code: with K2, layer 1 reads only `lock:`, the same token in every sample, so x₁ is constant for K2 and the key is recognizable as "none of the other three". That is an exclusion code at layer 1 feeding retrieval at layer 2.

**Stage E4: the revised state in the full context**
- **The question:** does the use survive when the decision position also sees the whole prompt? In E3 the block attended only to O and the lock; here O is one position among about 509.
- **The one change from E3:** both layers of the block attend over every position present after the merge: the prompt (slots 0–494, its frozen iteration-1 core outputs, the same kind of state the block already uses for the lock's tokens), O (o′), `lock:` and the 12 lock tokens: 509 positions. No new parameters. In the block's sequence the prompt comes last, so O, `lock:` and the lock's entries keep E3's positions; with the prompt masked out, the block computes exactly E3's block.
- **Unchanged from E3:** ordinary attention, open-vocabulary cross-entropy, W_f scaled to o's RMS (main), fresh heads, the schedule (10,000 steps), the scoring set (split eval seed 90123), the 24-mapping sweep, the swap test with exact donors (the prompt is the sample's own in every swap; it doesn't depend on the key), the checks (steps 10, 25, 50, 100, then every 100 to 2,000, then every 500).
- **Runs (6):** main and oracle × seeds 0–2.
- **The criterion, as E3:** the oracle ≥ 0.98 over the sweep in 3 of 3; main ≥ 0.90 on visited samples in ≥ 2 of 3, read only if the oracle passes 3 of 3.
- **Added measurements, at every check and at the end:**
  - layer 1's mass on O, on the lock (`lock:` and its 12 tokens) and on the prompt;
  - layer 2's mass on the lock's correct e token, on the other lock tokens, on the prompt, and on the exits' own tokens in the prompt (the correct exit's and the other three's, the drawn mapping);
  - the feedback head's attention mass on the keyed step (main), by key. This tests the guess for E3 main s0: the head finds the keyed step only for some keys;
  - the decomposition gives the prompt's positions one summed term.
- **Predictions, set before results:**
  1. the oracle passes 3 of 3;
  2. main passes in ≥ 2 of 3;
  3. in every passing seed, the first check at ≥ 0.98 comes later than E3's for the same seed and arm (dilution: O starts at about 1/509 of layer 1);
  4. passing seeds use retrieval from the lock: the correct exit z ≥ 3, full-vocabulary top-1 ≥ 0.5, and layer 2's mass mostly on the lock's correct e (≥ 0.5, and above its mass on the exits' tokens in the prompt); the layer-1 swap followed ≥ 0.9; the layer-2 swap unchanged ≥ 0.9.
- **The fallback, set now:** if main fails while the oracle passes, read layer 1's mass on O over training first, then rerun main with QK-norm (τ = 5).
- **Stage E4, as produced: the precondition fails.** The oracle passes 1 of 3 (s2 1.000; s1 0.499; s0 0.245), so main isn't read. Main is at chance in 3 of 3 (0.239–0.242 over the sweep). The walks were fine (visit rate 0.996–0.998). The fallback was set for main failing while the oracle passes, so it isn't triggered.
  - **The predictions:**
    1. the oracle passes 3 of 3: not met (1 of 3);
    2. main passes in ≥ 2 of 3: not read (main 0 of 3);
    3. later than E3: met only in oracle s2, the one passing run (1,700 vs 200);
    4. retrieval from the lock and the swap lines: met only in oracle s2 (correct exit z 6.09, top-1 1.000; layer 2 1.000 on the lock's correct e, 0.000 on the prompt; the layer-1 swap followed 1.000, the layer-2 swap unchanged 1.000).
  - **The course:**
    - Steps 10–50: layer 1 near uniform, about 0.97 on the prompt and 0.002 on O. The key is weak in x₁: its probe at step 10 is 0.36–0.54 in main and 0.90–0.97 in the oracles (E3: 0.975–1.000).
    - By step 200: layer 1 on the lock in five runs (0.93–1.00), on the prompt in oracle s2 (1.000); O at 0.000 in all six; the probe on x₁ at chance (0.23–0.27).
    - Then layer 2 spreads over the lock's four e tokens, about 1/4 on the correct one (0.22–0.25 at the end). The exit mass grows to 0.58–0.68 and the loss falls to 2.4–3.0, accuracy about 0.25. The prompt's exit tokens get at most 0.002.
    - Oracle s2 sat on the prompt (0.75–1.00) from step 200 to 1,500 and escaped between steps 1,600 and 1,700 (O 0.391, accuracy 0.999 at 1,700; O 0.994 at 2,000). Oracle s1 was at chance through step 9,000, at 0.497 from step 9,500 (O 0.128). Oracle s0 never left chance. The oracles' probe on o′ stays 1.000.
  - **Main loses the key upstream:** the feedback head's mass on the keyed step falls to 0.00 for every key (s1 from step 200, s2 from 300, s0 from 2,500), and the probes on o′ and f fall to chance with it (s2's f 0.451 at the end).
  - **Main s0's interlude (steps 800–2,000):** accuracy 0.46–0.50; layer 1 0.17–0.23 on O; the probes on o′, f and x₁ about 0.50. The feedback head attends to the keyed step for K1 only (0.77–1.00 for K1, 0.00–0.12 for K2–K4): one key of four gives 0.25 + 0.75 · 1/3 = 0.50. By step 2,500 it is back at chance, the head's keyed mass 0.00 for every key.
  - **Untested:**
    - the shortcut is the plateau: with O at about 1/509, layer 1's early gradient favours the lock, and copying the four lock exits without the key takes the loss from 7.6 to about 2.5–3. Once layer 1 ignores O, almost no gradient reaches o′. In main the feedback head then drops the keyed step and the key leaves o′ and f, which makes the plateau permanent; the oracle keeps the key by construction and can still escape, late and only sometimes;
    - the full context brings back the candidates-without-the-key minimum that E2's open objective had removed;
    - main s0's interlude shows the head finding the keyed step for one key only, at the 3 + 1 accuracy. It is a different run from E3 main s0: it shows the mechanism exists, not that it is E3 s0's.

**Stage E4's diagnosis: two measurements before any new training**
1. **Context expansion (no training).** The passing E3 checkpoints (main s1 and s2, oracles s0–s2), loaded unchanged into the full-context block (no new parameters). Both layers attend to O, the lock and a nested random subset of the prompt's positions: per sample, a permutation drawn once (a fixed seed), its first k positions attended, k = 0, 16, 64, 256, 495. At k = 0 this is E3's computation, and it must reproduce E3's recorded score. On the scoring set (seed 90123), over the labelled samples, at each size: open-vocabulary accuracy over the sweep, layer 1's mass on O (and on the lock and the prompt), and the layer-1 / layer-2 swaps with exact donors (E3's donors). The walk runs once per batch; only the block is recomputed per size.
   - **The reading, set before results:** an established reader handles the distractors if, at 495, accuracy is ≥ 0.90 and the layer-1 swap is followed in ≥ 0.9.
2. **The gradient split.** E4's and E3's oracles (seeds 0–2) rerun from their own configs (same seed, initialization, data stream and schedule) for the first 200 steps; the regular checks are off (they don't touch training). After steps 10, 25, 50, 100 and 200, on the checks' set (seed 12345, 1,000 per w), the loss is split into A = −log P(any exit) and B = −log P(correct exit | any exit), A + B the loss. Per sample, each term's gradient on layer 1's attention logit for O (before the softmax); a positive value means gradient descent lowers O's score. Reported: each gradient's batch mean, std and share above 0; layer 1's mass on O and on the lock; and layer 1's mass on O as the original run logged it at the same check (a reproduction check; GPU runs aren't bit-exact).
   - **The reading, set before results:** the competition hypothesis is supported if, in E4, A's gradient lowers O's score and outweighs B's at steps 10–100, while in E3 B's dominates. Fixed now: "lowers" is a positive batch-mean gradient; "outweighs" and "dominates" compare the batch means' sizes; each must hold at every one of steps 10, 25, 50 and 100, in 3 of 3 runs of that stage.
- **Stage E4's diagnosis, as produced:**
  - **Context expansion: 0 of 5 handle the distractors.**
    - At k = 0 it reproduces E3: accuracy 1.000, with layer 1's mass on O and the swaps as recorded.
    - Accuracy falls at every size, already at 16 (0.224–0.494 in four runs, 0.941 in main s2). At 495 it is 0.001–0.043 in four runs and 0.407 in main s2.
    - Layer 1 stays mostly on O (0.58–0.74 at 495 in four runs, 0.353 in oracle s0), and the lock's share goes to the prompt.
    - Layer 2 goes to the prompt (0.92–1.000 at 495 in four runs, 0.621 in main s2).
    - The layer-1 swap is followed about as often as the decision is correct (within 0.005); the layer-2 swap leaves every decision unchanged (≥ 0.999).
    - Main s2 degrades least: its layer-1 mass on O holds at 0.743–0.750, and E3's quarter on `lock:` moves to the prompt.
  - **The gradient split: the competition hypothesis is not supported.** The E4 condition holds at no step in any run; the E3 condition holds in no run (only at step 10 in s0 and steps 10–25 in s2). The reruns reproduce the original runs' layer-1 mass on O (to 4 decimals; 0.2434 vs 0.2447 at most).
    - **E4, steps 10–100:** the loss hasn't moved (A = ln 512, B = ln 4: uniform over the 2,048 names). Every mean gradient on O's score is within 1.3 standard errors of 0. The spread is 22–35 times smaller than E3's, and layer 1's mass on O is 35–39 times smaller (0.002 vs 0.06–0.07).
    - **E4, by step 200:** layer 1 is on the lock in s0 and s1 (0.935, 0.980), on the prompt in s2 (1.000), and on O at 0.0000–0.0003.
    - **E3:** both terms act on O from step 50, in opposite directions. A lowers O's score and B raises it, nearly equal in size, with A the larger by 2–7% at step 100 in all three runs and B the larger at step 200.
  - **Against my E4 reading** ("layer 1's early gradient favours the lock"): on O, no early gradient is measurable through step 100, and layer 1 leaves O between steps 100 and 200. The gradient on the lock's scores wasn't measured.
  - **Untested, my readings:**
    - in the established readers, the distractors act at layer 2, which reads the prompt instead of the lock's e, rather than by moving layer 1 off O;
    - E4's early phase is a flat start rather than a competition: near uniform over 509 positions, the gradient on O's score starts about 35 times weaker than in E3.

**Stage E5: a faded head start on O** (from `docs/Stage_E4_discussion.md`, draft 2)
- **The question:** does a reader that starts with some attention on O learn to use the revised state in the full context, ignoring the distractors E3's readers never learned to ignore? The diagnosis found a flat start: the gradient reaching O's score scales with the attention O already has, about 1/509 in E4.
- **The one change from E4:** during training, layer 1's attention logit for O gets ln(508/13) ≈ 3.67 added before the softmax. With equal logits elsewhere this gives O 1/14 of the 509 positions, E3's initial share. The full value through step 500, fading linearly to 0 at step 1,000, 0 after. No new parameters; both arms. Hiding the lock from layer 1 is dropped (it targeted a competition the split didn't find).
- **Unchanged from E4:** everything else: the seeds, the schedule (10,000 steps), the loss, fresh heads, the checks, the scoring set (seed 90123) and the 24-mapping sweep, scored with the head start removed (it is 0 by then anyway).
- **Runs (6):** main and oracle × seeds 0–2.
- **The criterion, as E4:** the oracle ≥ 0.98 over the sweep in 3 of 3; main ≥ 0.90 on visited samples in ≥ 2 of 3, read only if the oracle passes 3 of 3.
- **Predictions, set before results:**
  1. the oracle passes 3 of 3;
  2. main passes in ≥ 2 of 3;
  3. in passing runs, after the fade (at the end): layer 1's mass on O ≥ 0.5; layer 2's on the lock's correct e ≥ 0.9 (so at most 0.1 on the prompt); the layer-1 swap followed ≥ 0.9 and the layer-2 swap unchanged ≥ 0.9, as in E3.
- **The added measurement: is the reader still leaning on the head start?** A check at step 0 is added. Every check from step 0 through 1,000 is scored twice, with the head start at its current value and with it removed: accuracy on visited samples (the drawn mapping, open vocabulary; the oracle too over its visited samples), layer 1's mass on O, and the probe for K on x₁, side by side. From step 1,000 on the head start is 0 and the two are identical, so one scoring is reported.
- **Readings, set before results** (accuracy on visited samples at the checks, the line 0.5 inclusive):
  - **both rise:** without the head start ≥ 0.5 at a check by step 500;
  - **dependent:** with it ≥ 0.5 by step 500, without it below at every check to step 500. Fixed now: the head start is 0 at step 1,000, so the two scorings coincide there; "the gap closes by step 1,000" is read as accuracy at step 1,000 ≥ 0.5 (the support worked, later), below it as "the reader stayed dependent";
  - **neither:** with the head start below 0.5 at every check through step 1,000. A dilute start doesn't explain the failure on its own;
  - a run that fits none of them (with the head start first at 0.5 between steps 500 and 1,000) is reported as such.
- **Unit test:** with the head start at 0, the two scorings are identical.
- **If the oracle fails,** the E line stops here: a fresh reader didn't learn to use the revised state in the full context, even with a head start. The question then moves to a pretrained model.
- **Stage E5, as produced: the precondition fails.** The oracle passes 0 of 3 (0.245, 0.239, 0.495), so main isn't read, although it passes 2 of 3 (s0 and s1 1.000, s2 0.497). The walks were fine (visit rate 0.996–0.998). **By the rule, the E line stops here.**
  - **The predictions:** 1 not met (0 of 3); 2 not read (main 2 of 3); 3, over the two passing runs: all four lines in main s0 (layer 1 0.749 on O, layer 2 1.000 on the lock's correct e, the swaps 1.000 and 1.000), none in main s1 (layer 1 0.496 on O, layer 2 0.750 on the correct e and 0.249 on O, the swaps 0.663 and 0.656).
  - **The head start's readings: neither, in 6 of 6.** With the head start, accuracy on visited samples stays below 0.5 at every check through step 1,000 (at most 0.493).
  - **The head start worked at the start:** at steps 0–25 layer 1 put 0.058–0.076 on O with it, 0.002 without; the probe for K on x₁ 0.994–1.000 with it (without: 0.35–0.54 in main, 0.81–0.98 in the oracles).
  - **Layer 1 left O while the head start was at full value:** 0.000 on O by step 200 in all six runs, before the loss moved (7.624–7.627 through step 100). From step 200 on, accuracy with and without the head start agrees within 0.003, except oracle s2 at step 600 (0.480 / 0.460). Then, as in E4, layer 1 on the lock (oracle s2: the prompt) and the four lock exits copied without the key.
  - **Main s0** escaped at step 1,500 (≥ 0.98 at 1,700) after its feedback head found the keyed step, and ends with 0.755 on O and 0.245 on the lock. **Main s1** lost the key (the head 0.000 on the keyed step, the probes on o′ and f at chance, steps 200–4,000) and got it back at step 4,500; ≥ 0.98 from 6,500. **Main s2** stops at half: the head finds the keyed step for K4 only (the 3 + 1 pattern of E3 main s0).
  - **The oracles:** s0 and s1 at chance throughout; s2 at half from step 600, layer 2's attention on the lock's e one-hot per sample and right in half.
  - **Against my recorded readings:** the diagnosis's flat start: with E3's starting share restored, layer 1 still left O within 100–200 steps, so the flat start doesn't explain the failure on its own. E4's "makes the plateau permanent": main s1 lost the key for 3,800 steps and recovered it.
  - **Untested, my readings:** what drives layer 1 off O isn't measured; with E3's share restored, O's score fell by more than the head start within about 100 steps, which fits a force against O that the dilution was hiding. Main passing while every oracle fails fits the feedback head's learned key being easier for the block to read than the oracle's rms(o) · unit(K).
  - **The loss split wasn't logged in E5** (the runs logged the total loss, the exits' mass and the W_q / W_k gradient norms, not −log P(any exit), −log P(correct | any exit) or their gradients on layer 1's score for O); no new runs. Untested, then: the "any exit" term pushes O's score down, because with the lock at 13/509 of layer 1, finding and copying the four exits is the first key-free gain. The E line stops per the rule.

## Evaluation

- **Loop disabled, keys visible:** each marked node shows its key in the prompt (C1 `b3 [e3]`, C2 `b3 [K3]`). Distractor marks carry decoy keys from the same set (in C1, the other exits), so the lookup is non-trivial. Measures whether the task can be solved directly.
- **Chain of thought:** the same network writing a trace with the same observations and reveal order (the walk, the key at the marked hop, then in C2 the mapping). Accuracy, tokens and serial steps.
- **Outcome flag only, final node embedding only:** chance by construction in stage C (see stage C); a unit test (the keyed entry masked: o′ and the decision identical across keys) replaces both runs.
- **Uniform pooling, if either arm succeeds:** retrain with the feedback head replaced by uniform pooling over the record, under the same conditions. Only one visited step carries a key, and distractors never enter the record, so we expect pooling to match. Stage C tests retention, not selection. **Done:** pooling holds for C1 and C2, 3 of 3 each (stage C).
- **C2, all 24 mappings:** with this readout the implied key is the same under every mapping by construction (the entries are scored by their key symbol only), so the sweep is a unit test of that exact invariance, not an evaluation. It becomes informative in stage E, where the model reads the lock itself.
- **Cross-graph feedback swap (optional):** give a recipient the donor's feedback, on a different graph with its own mapping. Tests whether the key's encoding still works in another context.
- **Reporting:** 3 seeds, held-out graphs, per seed.

## Criteria, set before results (proposed)

| test | supported if |
|---|---|
| Stage A | the gate above |
| Test 1 | keeping after success ≥ 0.98 and switching after failure ≥ 0.98, scored separately (success and failure as observed); end-to-end accuracy within 0.02 of the walker's own (the rule pipeline); the outcome-flag arm within 0.01 (absolute, on each of keeping, switching and end to end); each per seed, in 3 of 3 seeds. The control without the protected state is expected within 0.01 too, reported, not gated |
| Test 2, each variant | the main arm's exit accuracy ≥ 0.90, conditional on the marked edge being visited, in ≥ 2 of 3 seeds; overall accuracy, the visit rate, end to end and its ceiling reported; the oracle arm ≥ 0.98, or a failure of that variant says nothing about retention |
| Test 3 (stage D) | the main arm's exit accuracy ≥ 0.90, conditional on every keyed step being visited, in ≥ 2 of 3 seeds. Main's pass counts as evidence of selection only if every pooling seed stays below 0.90; otherwise it is reported as not showing selection |
| Test 4 (stage E) | the oracle arm ≥ 0.98 over the 24-mapping sweep in 3 of 3 seeds (a precondition for reading main); the main arm's exit accuracy over the sweep ≥ 0.90, conditional on the marked edge being visited, in ≥ 2 of 3 seeds |

**Readings if test 2 fails:**
- **C1 fails:** first the oracle arm. If it holds, the gated update or the readout can't carry the fact. One check: attach the exit as a separate record entry instead of adding it to the hop's vector. If that passes, the problem was telling the key apart from the walker's current node.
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
3. **Stage C:** first the precondition (3 evaluation jobs, no training). Only if it holds, C1 and C2 with the main and oracle arms × 3 seeds: 12 runs of a fixed 10,000 steps, about 10 minutes each. **Done:** the precondition holds (3 of 3), and test 2 holds for C1 and C2 (main 3 of 3 each); uniform pooling holds for both too (3 of 3 each). The outcome-flag and final-node arms and the 24-mapping sweep are unit tests. Uniform pooling only for a variant whose main arm passes. The keys-visible and chain-of-thought comparisons come after, and only if an arm passes.
4. **Stage D (selection):** main and uniform pooling × 3 seeds: 6 runs of a fixed 10,000 steps, about 15 minutes each. **Done:** test 3 holds (main 3 of 3), pooling at chance.
5. **Stage E (using the fact):** main and oracle × 3 seeds: 6 runs of a fixed 10,000 steps, all submitted together; main is read only if the oracle holds in 3 of 3. **First attempt:** the oracle 1 of 3, test 4 not read; main at chance. **Second attempt:** fallback (i), the one-layer block with its query from o′, both arms × 3 seeds: the oracle 3 of 3; test 4 read, doesn't hold (main 0 of 3, at chance). **Third attempt:** main only, W_f initialized at o's scale: main 0 of 3, at chance; the collapse unchanged. **Fourth attempt:** main only, QK-norm (τ = 5) in the block and the feedback head. **Done:** test 4 holds (main 2 of 3, s0 and s2; the oracle 3 of 3 from fallback (i)); the stopping rule is not triggered.
6. **Stage E2 (an open-vocabulary objective):** main and oracle × {ordinary attention, QK-norm} × 3 seeds: 12 runs of a fixed 10,000 steps, all submitted together; per attention type, main is read only if its oracle holds 3 of 3. **Done:** the criterion holds for both attention types (main 3 of 3 each, the oracles 3 of 3), by retrieval in every run.
7. **Stage E3 (a later position uses the revised state):** main and oracle × 3 seeds: 6 runs of a fixed 10,000 steps, all submitted together; main is read only if the oracle holds 3 of 3. **Done:** the criterion holds (the oracle 3 of 3, main 2 of 3: s1 and s2), by retrieval with the division of labour predicted; prediction 3 not met.
8. **Stage E3's key check (no training):** one evaluation job on E3 main s0 and s2, with E2 main s0 as the reference. **Done:** s0, neither reading by the rule (a 3 + 1 merge, already in f, the embeddings distinct); s2, the split encodes the key.
9. **Stage E4 (the revised state in the full context):** main and oracle × 3 seeds: 6 runs of a fixed 10,000 steps, all submitted together; main is read only if the oracle holds 3 of 3. **Done:** the precondition fails (the oracle 1 of 3, s2), main not read (at chance in 3 of 3); the fallback not triggered.
10. **Stage E4's diagnosis (before any new training):** context expansion on the passing E3 checkpoints (one evaluation job), and the gradient split over the first 200 steps of E4's and E3's oracles (one job). **Done:** the expansion, 0 of 5 handle the distractors (layer 2 goes to the prompt); the split, the competition hypothesis not supported (no measurable gradient on O in E4 through step 100; in E3 both terms act on O, A the larger at step 100).
11. **Stage E5 (a faded head start on O):** main and oracle × 3 seeds: 6 runs of a fixed 10,000 steps, all submitted together; main is read only if the oracle holds 3 of 3. If the oracle fails, the E line stops. **Done:** the precondition fails (the oracle 0 of 3), main not read (2 of 3: s0, s1); the head start's readings neither in 6 of 6; the E line stops.

A few GPU-hours in total; CC's plan check should firm this up.

## Later

- **Retrospective selection:** now stage D.
- **A feedback head that finds the cue in the record itself:** stage D puts the cue in the head's query (through u′); here the query would come from o alone, so the head has to find the cue among the record's entries before it can select.
- **A two-layer readout at a later position:** stage E builds it as scaffolding (a block at D over o′ and the lock only, with the 24-mapping sweep). **Later:** the block attending over the full context, reading o′ as a retrofit's later positions would. That needs O's keys and values recomputed from o′ (in the coda: O's prelude and core keys and values precede o and don't depend on it), and a unit test that later positions read o′, not o: a later position's output equals that of a full pass in which O's core output is replaced by o′.
- **Feeding the key into the walker's input:** the walk must stay stable while it carries the key.

## Code to scope (for the plan check)

- **Generator:** proposal tokens, absorbing `⊥`, depth counted from the proposed child, marks and keys, the locked fork, the mapping entries (C2), and the chain-of-thought trace variant.
- **Model:** `⊥` in the hard decoder, the outer position, the step record (the key attached only when the marked edge is crossed), the feedback head, the gate, and the decision readout (stage B: a 2-way readout from o′; stage C: a 4-way choice, o′ matched against the four exits' embeddings in C1, against the four mapping entries in C2).
- **Training:** flags for stages A–C, the precondition, and the oracle arms; stage D (`selection.py`); stage E (`lock_use.py`).
- **Evaluation:** a harness for the comparisons, uniform pooling and the probes (the 24-mapping sweep: a unit test, with this readout).
- **Tests:** for all of the above.
