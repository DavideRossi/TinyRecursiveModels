# Does the shared merge keep A from the favorite?

*Latent reasoning project · Discussion draft 3 · 27 December 2026*

**Proposal.** The favorite pre-check found that o″ carries A only on
mismatched failures, where favoring A costs. Four pieces follow, all cheap:

1. **Staged probes,** no training: where along the second merge A drops out
   on matched failures.
2. **The clone:** from step 10,000, each hint slot gets its own copy of the
   trained merge, and training continues as the pre-check's continue arm did.
3. **Fresh training from the pilot's step 0,** crossing a shared or
   independent merge with the original or a balanced failure mix; the pilot
   is one of the four cells. It runs alongside the clone, because the clone's
   likely negative result can't separate the accounts below.
4. **Step 4's signal:** the favorite's logit gradient from the learned
   walker's per-failure 49-pair tables.

Names follow the code: the tree is X; A and B under X; A₁, A₂ under A; B₁,
B₂ under B. The first attempt is X → A → A₁. (The earlier discussion drafts'
B and D are A and A₁ here.)

## Where things stand

The pre-check ([precheck]) found the favorite neither stuck nor short of
training. The probe split explains why:

- **o″ carries A on mismatched failures only:** the probe reads A at
  0.90–0.94 there, and at chance on matched failures (0.14; chance is 1/7).
  Ten thousand more steps changed nothing in either arm (0.92–0.97 against
  0.14–0.17, [split]).
- **The oracle on s2, which learned the match late, built the same split**
  (0.96 against 0.14, [oracle]).
- **The routing is in the attention.** The feedback head that attends to h₁
  (the entry carrying A and its type) does so on mismatched failures
  (0.86–0.92). On matched failures it attends to the null entry instead (h₁
  at 0.002–0.012). This holds in all nine C1 head sets and in the oracle on
  s2 (recorded in the README after the pre-check). The other head reads h₂
  and h₃ with the same weights on both kinds of failure.
- **Favoring A pays only where o″ lacks A:** +1 on matches, against −0.09 to
  −0.14 on mismatches.

With A in o″ on every failure, the favorite wouldn't need the match at all.
"Favor A everywhere", together with the collision rule (a node named in both
slots goes to the disfavorite), reaches the 75% ceiling, and its slope at the
pilot's end state is +0.24 to +0.28. What blocks the favorite is A's absence
on matched failures, not any difficulty using the match.

**Two accounts of that absence.**

- **Sharing.** One merge serves both slots, and its routing follows the
  disfavorite, which needs A on mismatches and A₁ on matches. A slot's score
  for a name is bilinear in o″ ([merge]), so a slot can't make its use of A
  depend on the match by itself: that routing has to happen in the merge. A
  merge of its own would let the favorite route A where it pays.
- **Sign.** A slot learns how to score A-content only where A is present in
  its input, and the gradient there sets the sign. Under the original mix
  that gradient is negative throughout: early on, favoring A costs everywhere
  (−⅓); later, A is present only on mismatches, where it still costs. An
  independent merge doesn't remove this. Early on, the favorite's own merge
  would learn to drop A, or the favorite to score it down, before the
  disfavorite is sharp enough to make favoring A everywhere pay. The balanced
  mix removes the early cost (slope 0).

The accounts predict different results for the clone and for the fresh
training (section 3).

## 1. Staged probes, on existing weights

The second merge in stages ([merge], [record]):

- **S0, the annotated record:**
  - h₁ decodes A, with A's type added;
  - h₂ has E(A) as its input and decodes A₁;
  - h₃ has E(A₁) as its input;
  - u is the outcome entry.

  The record differs between the kinds of failure only by the type on h₁, so
  it serves as the baseline.
- **S1, each attention head's output** f₁ and f₂, with its attention weights
  over the entries.
- **S2, the projected feedback before gating,** W_f [f₁; f₂].
- **S3, the gated feedback,** g ⊙ W_f [f₁; f₂]. This stage isolates the gate.
- **S4, o″** = o′ + g ⊙ W_f [f₁; f₂], raw and RMS-normalized (what the
  projections read).
- **o′ alone,** the residual into o″, as the floor.

At S0 the three entries are probed separately; at S1 each head's output
separately, and the two together.

At each stage, probe A and A₁ separately on matched and on mismatched
failures, using the pilot's ridge probe (nearest of the seven names), fit on
even trees and scored on odd ones. Report each stage's RMS per kind beside
the probe. A head that sends 0.002–0.012 of its attention to h₁ has an output
near zero, in which a probe can still find A's direction; the RMS keeps a
negligible signal from reading as present. **Reads** means ≥ 0.8 (≥ 0.9 at
S0), **at chance** means ≤ 0.2 (chance is 1/7).

A probe at chance is evidence that a slot can't name A, not proof. For a
given name, a slot's score is linear in its RMS-normalized o″, while the
probe regresses raw o″ onto the names' embeddings: similar function classes,
not the same one.

**Weights:** the uniform C1 main head sets at step 10,000 (three seeds), both
C1 arms at step 20,000, and the oracle on s2 at step 20,000.

The attention split is already in: on matched failures, the head that
attends to h₁ attends to the null entry. So on matched failures A has only
one way into o″: through the other head, which reads h₂ (E(A) as its input)
on both kinds. The probes say where along that path A is lost: at the head's
value projection (S1), at W_f (S2) or at the gate (S3).

**Predictions:**
- A reads on both kinds at S0 (≥ 0.9);
- A on matched failures falls to chance at S1, in the output of the head
  that reads h₂, and stays there;
- A on mismatched failures reads at every stage;
- A₁ on matched failures reads at every stage.

## 2. The clone, from step 10,000

For each seed, starting from the uniform C1 main head set at step 10,000:

- **Every parameter of the second merge** is cloned into two copies, each
  with the saved optimizer state: u, the record's norm, both heads' W_q, W_k
  and W_v, the null keys, the gate and W_f.
- **Each slot reads its own copy:** the favorite reads o″ from one, the
  disfavorite from the other.
- **The projections and their optimizer state are kept,** with `empty`
  split as in the pre-check.

At the restart, the head computes exactly what the saved head did. Training
runs 10,000 steps with the continue arm's batches, objective and learning
rate. A replica of the continue arm trains in the same job, so the
comparison is paired within the job, which avoids the GPU numerics seen
between jobs. Clipping stays per head set, over all of its parameters. The
two copies' gradients add differently from the shared merge's, so report how
often clipping triggers in each head set.

**Logged:**
- check 1's quantities, the retries and overall success, as in the
  pre-check;
- the staged probes on each copy every 1,000 steps (check trees) and at the
  end (score trees);
- each copy's attention, split by kind.

**Criterion:** the pre-check's three conditions, met in at least 2 of 3
seeds.

**What it can show.**
- **A positive result:** a merge of its own lets the favorite re-route A, so
  sharing kept A out. It wouldn't separate a conflict between the slots'
  gradients from swamping: the favorite's copy has its own AdamW second
  moments, so its small gradients get full-size steps.
- **A negative result doesn't count against sharing.** The copy starts with A
  on mismatches only, where the favorite's gradient is negative. On matches,
  the push to route A through the merge scales with how the favorite scores
  A-content, and only the mismatches teach that, with a negative sign. So I
  predict that the clone fails under both accounts.
- **The probe trajectories still separate them.** Under the sign account, the
  favorite's copy drops A on mismatched failures as well (below 0.5 by step
  20,000), while the disfavorite's copy keeps it (≥ 0.8). Under the sharing
  account, the favorite's copy starts carrying A on matched failures (above
  0.2).

So by the criterion only a pass is diagnostic, and it counts for sharing; a
failure is read through the trajectories.

## 3. Fresh training from the pilot's step 0

A 2 × 2 design, crossing a shared or independent merge with the original or
a balanced failure mix. The shared merge with the original mix is the pilot
itself.

- **Independent merges:** at step 0, the pilot's own initial merge for that
  seed, taken after the pilot's W_f scaling on the step-0 batch, is copied
  into both slots' merges, so they start identical.
- **Balanced mix:** loss weights of 3/2 per matched failure and 3/4 per
  mismatched failure, giving the two kinds equal total weight with a mean
  weight of 1. Batches are unchanged, so the balance holds in expectation (a
  batch's share of matches varies). At the start, favoring A and avoiding A
  then both have slope 0, favoring A₁ −½ and avoiding A₁ +½ (the hybrid
  proposal's balanced row).
- **Everything else as in the pilot:** the same batches (the stream from step
  0), 10,000 steps, the uniform walker, C1 main.
- **The jobs:** one per seed, with four head sets: the three new cells plus a
  replica of the pilot's cell. Head sets have their own optimizers and
  clipping, so the replica must reproduce the pilot.
- **Logging, as for the clone:** the probability of favoring A per kind, the
  retries, the staged probes on each merge every 1,000 steps, and the
  attention split by kind.
- **The criterion:** the three conditions against the pilot's values (on
  mismatched failures, the pilot's C1 value minus 0.03), met in at least 2 of
  3 seeds.

**What each account predicts** (pass or fail by the criterion):

| Account | Independent, original | Shared, balanced | Independent, balanced | Clone |
|---|---|---|---|---|
| Sharing alone | Pass | Fail | Pass | Pass or fail |
| The early push of the mix alone | Fail | Pass | Pass | Fail |
| Sign: sharing and the mix together | Fail | Fail | Pass | Fail |
| Something else | Fail | Fail | Fail | Fail |

Each row is a reading, made on the three new cells; the clone column only
says what each account allows (section 2). Any other pattern gets recorded
and examined before it is read.

**My prediction is the sign row, with low to moderate confidence.** Its
signature in the logs:
- with independent merges and the original mix, A in the favorite's o″ is
  at chance (≤ 0.2) on both kinds of failure by step 5,000;
- with independent merges and the balanced mix, A in the favorite's o″ still
  reads ≥ 0.5 on both kinds at step 5,000. At the end, the favorite names A
  on at least half of the mismatched failures too: it favors A everywhere,
  rather than only on matches.

## 4. Step 4's signal

The step 4 rule has chosen its walkers: the long runs on s0 and s1, with
restricted best policies of 0.995 and 0.990. s2 is left out (long 0.976,
main 0.956), so step 4 runs on two seeds and both must pass. On all six
walkers, the restricted best policy is the same: favor A and avoid A₁ on a
match, avoid A on a mismatch. So step 4's best policy needs exactly what the
uniform pilot never learned, the favorite on matched failures.

For each learned walker (main's and the long runs, three seeds), on
`hint_pairs`' trees ([pairs]):

- **Save the 49-pair outcomes per failure:** for each failure, the path
  class of the greedy retry under each of the 49 pairs. `pairs.json` holds
  only summaries now. Step 4 trains with the harness mapping (a name that is
  never a child counts as empty), so the reading uses it. As a variant,
  reported but not read, add one off-tree class (a fixed outside name per
  tree, 64 pairs): the learned walker sees such names as names, and at step
  0 most of each slot's mass is on them.
- **Compute check 1's slope and logit gradient per failure** at two head
  states:
  - **step 0:** both slots uniform over the 2,049 entries;
  - **the avoid-only state:** the disfavorite at the pilot's measured
    sharpness (A₁ with 0.84 on matches, A with 0.87 on mismatches, the rest
    on empty; the means of check 1's three C1 seeds), the favorite at
    p_A = 1/2049, the rest on empty.
- **Classify matched failures:**
  - stable: (∅, A₁) and (A, A₁) both keep;
  - rescue: (∅, A₁) fails and (A, A₁) keeps;
  - neither: both fail;
  - other.
- **Classify mismatched failures** by whether favoring A blocks a revision.
- **Report:**
  - the fraction of failures in each class;
  - the mean slope and logit gradient per class and per kind;
  - the same means computed with the uniform walker's table at the same
    states, for scale.

**Why the log objective matters here.** On a failure where only favoring A
succeeds, R ≈ p_A · (the disfavorite's mass on A₁). The logit gradient
p_A (R_A/R − 1) then comes to 1 − p_A: the log cancels the softmax's factor
of p_A. A uniform walker never has such failures: favoring A doubles R
(R_A = 2R_∅), and the logit gradient is p_A.

**The arithmetic** (a script on the two tables):

| Failure at the avoid-only state | Logit gradient for favoring A |
|---|---|
| Matched, uniform walker | 4.9·10⁻⁴ (check 1 measured 3.8·10⁻⁴ to 1.07·10⁻³) |
| Matched, greedy walker, stable | 0 |
| Matched, greedy walker, would flip at X (rescue) | 1.0 |
| Mismatched, greedy walker, stable (the empty-hint retry repeats A) | 0 |
| Mismatched, greedy walker, would flip at X (the empty-hint retry revises) | −6·10⁻⁵ |

So on matched failures the mean is about the rescue fraction, and on
mismatched failures the cost scales with p_A. At step 0, R depends on the
whole table (other pairs, such as favoring A₂ with B avoided, can also
keep), so the step-0 values come from the real tables only.

On a rescue R can be tiny (about p_A times the disfavorite's mass on A₁,
below check 1's 10⁻⁶ cutoff at step 0). The logit gradient is bounded,
between −p_A and 1 − p_A, so it is computed in float64 whenever R > 0; the
cutoff applies to the slope only, and failures with R = 0 are counted.

**A check, not a prediction:** at the avoid-only state, the matched mean is
at least the rescue fraction minus terms of order p_A. The recorded pairs
already bound the rescue fraction from below by keep(A, A₁) − keep(∅, A₁):
2.3% on long s0 and 4.2% on long s1. That makes the mean at least 47 times
the uniform walker's.

**Prediction:** at step 0, on both of step 4's walkers (long s0 and long
s1), the mean logit gradient on matched failures is at least 10 times the
uniform walker's at step 0, under the harness mapping. The other four
walkers and the off-tree variant are reported, not read.

**What it doesn't settle is the routing.** A strong signal from step 0, while
the merge still carries A on every failure, could teach the favorite to
score A up before the merge specializes; whether it does is step 4's own
question. The head can't tell rescues from stable trees, because its record
comes from the stage A walker. So what the signal teaches is "favor A on
every match", which costs nothing on stable trees, or on mismatches by the
collision rule. Step 4 stays on the table, with its predictions set once this
estimate is in.

## Order and cost

All predictions are recorded before any result.

- **Sections 1 and 4:** no training, minutes each. Section 4 needs
  `hint_pairs` to save per-failure outcomes.
- **Section 2:** three jobs with two head sets each (the clone and the
  continue replica), under 20 minutes each.
- **Section 3:** three jobs with four head sets each, about the pilot's 22
  minutes each.
- **Total:** about 2 GPU-hours.

## Scope

This stays with the named-hint head and the uniform walker. What it is
after is more general: what decides which content a shared latent state
carries, when several consumers read it and only one of them shaped it early.
That is the duty-assignment question from E4, and the one a retrofitted
feedback state with several readers would face.

[precheck]: https://github.com/DavideRossi/TinyRecursiveModels/blob/fd4f574f0ff991de9b78735f379c6df624bf5132/looped_lm/extrap/README.md#L6665
[split]: https://github.com/DavideRossi/TinyRecursiveModels/blob/fd4f574f0ff991de9b78735f379c6df624bf5132/looped_lm/extrap/README.md#L6698
[oracle]: https://github.com/DavideRossi/TinyRecursiveModels/blob/fd4f574f0ff991de9b78735f379c6df624bf5132/looped_lm/extrap/README.md#L6741
[merge]: https://github.com/DavideRossi/TinyRecursiveModels/blob/fd4f574f0ff991de9b78735f379c6df624bf5132/looped_lm/extrap/hint_pilot.py#L238-L290
[record]: https://github.com/DavideRossi/TinyRecursiveModels/blob/fd4f574f0ff991de9b78735f379c6df624bf5132/looped_lm/extrap/hint_pilot.py#L16-L17
[pairs]: https://github.com/DavideRossi/TinyRecursiveModels/blob/fd4f574f0ff991de9b78735f379c6df624bf5132/looped_lm/extrap/hint_pairs.py#L1-L20
