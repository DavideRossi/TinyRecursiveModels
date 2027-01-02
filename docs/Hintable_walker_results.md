# What kept the feedback head from using both hints?

*Latent reasoning project · Results · 1 January 2027*

A failed walk gives the feedback head two jobs. It has to work out
whether the first choice was worth keeping, then name the branch to
favor or avoid on the retry. The experiments exposed two obstacles.

**The objective had to reward a hint that matters only sometimes.**
In the early experiments the head learned to avoid a node but left the
favorite unused. Averaging success over the walker's random choices
before taking the log hid the cost of a bad choice. The new objective
takes the log of expected retry success for each fixed draw of the
walker's randomness, then averages those logs. With a record rebuilt
by the frozen stage A walker, the new objective taught the favorite in
three of four configurations, against none with the old objective.
That result held with both the
[procedural walker][objective] and the [learned walker][stoch].

**Recording the action helped the walker keep a good decision.** The
next experiments replaced the rebuilt record with the learned walker's
own states ([step 9][own]) and tested which part of the record to read
([step 10][value], [step 11][raw]). Using the raw state that weighed A
against B gave about 65.5% expected two-attempt success on both walkers.
Using the embedding of the chosen branch restored the reference's
performance, about 72.8%. [The largest difference](#what-v4-recovered)
came when the walker had chosen the right branch and a faulty product.
It had to keep the branch and change the leaf.

**A learned memory of the requirement cost the walker's own record
twice as much.** When C1's retained requirement replaced the oracle
([step 12][ret]), V3 lost 4.21–5.05 points on average against 2.08–2.85
for the rebuilt record, and fell below 70%. It still conditioned on the
requirement. The largest part of the extra cost appeared with the
favorite turned off, in the avoid slot: about half on s0 and 38% on s1.

**A first key that carries only the observation removed that extra
cost.** With C1, a first key holding the observed type alone (V6,
[step 13][key]) beat V3 by 3.4–4.1 points, cleared the criterion in every
seed, and paid less for C1 than the rebuilt record. Keeping the committed
action in the key beside the observation (V5) did not help.

## The task

The tree is X; A and B under X; A₁ and A₂ under A; B₁ and B₂ under B. A
first attempt X → A → A₁ has failed. Two cases follow
([proposal][proposal]):

| Case | Share of failures | Hints that fix it | Best retry success |
|---|---:|---|---:|
| Match: A has the required type, A₁ is faulty | ⅓ | favor A, avoid A₁ | 100% |
| Mismatch: A has the wrong type | ⅔ | avoid A | 50% |

The head's inputs:
- **o′:** the retained requirement, from C1's frozen merge, or injected
  directly in the oracle.
- **The failed walk's record:** h₁ decodes A and carries A's observed type;
  h₂ and h₃ carry A₁; the last entry is the outcome. In steps 1–8 the
  record is rebuilt by the frozen stage A walker, teacher-forced along the
  path; steps 9–13 use the learned walker's own states.

A second merge combines o′ and the record into o″. Two projections score
2,049 names each, one for the favorite and one for the disfavorite. When
both slots name the same node, the avoid slot wins. With a walker that
picks uniformly among eligible children, the ceiling on two-attempt success
is 75%; using only the avoid slot, it is 62.5%.

## What happened

**1. The pilot, with procedural walkers** ([result][pilot]).
- **Deterministic walker:** the oracle head passed on all three seeds
  (0.735–0.742 overall). It used the favorite only to repeat the avoid
  slot's node, which adds nothing.
- **Uniform walker:** the favorite never carried A.
  - With C1, the head learned the avoid-only policy (0.598–0.605).
  - With the oracle, it never learned to tell matches from mismatches
    (0.496–0.497).

**2. The learned walker** ([steps 2 and 3][walker], [three arms][arms],
[long runs and pairs][long]).
- **The walker trained to obey hints failed its gate on stability:**
  irrelevant hints flipped its choices at 5–12% of forks. Three loss fixes
  and 30,000-step runs didn't reach 0.98 (0.976 / 0.963 / 0.943).
- **But it could carry out a revision with some hint pair** on 99.2–99.8%
  of failures, and one fixed policy reached 0.994 / 0.987 / 0.979: favor A
  and avoid A₁ on a match, favor B and avoid A on a mismatch.
- **The walkers for step 4,** chosen by a rule set before reading the
  results: the long runs on s0 and s1. Their best policies over the names
  the head can produce reach 0.995 and 0.990; s2 was left out.

**3. Why the favorite went unused** ([pre-check][precheck],
[attention][attention]).
- **The favorite was neither stuck nor short of training.** Its probability
  on A had not collapsed. Continuing the pilot for 10,000 steps, with or
  without resetting the favorite, changed nothing (0 of 3 in either arm).
- **The cause was in the merge's output.** o″ carried A only on mismatched
  failures: the probe read 0.90–0.94 there, and 0.14 on matched ones, which
  is chance. The feedback head that reads h₁ did so on mismatches
  (0.86–0.92), and turned to the empty null entry on matches (0.002–0.012).
- **So the favorite could see A only where favoring it costs,** and never
  where it pays.

**4. Does sharing the merge cause it?** ([result][shared])
- **A is lost at the attention,** stage by stage, in all eleven head sets.
- **Giving each slot its own copy of the trained merge** worked on 1 seed
  of 3. On that seed the favorite learned to favor A everywhere, which the
  collision rule makes harmless on mismatches.
- **The fresh 2 × 2 had two design faults.** The balanced mix removed the
  push that starts the disfavorite learning the match, and replicas fell on
  either side of a fork in learning it.
- **Own merges brought A to the favorite on matched failures in 2 of 5
  usable runs.**

**5. Step 4: the learned walker** ([result][step4],
[diagnostic][diagnostic]).
- **The objective was already a log per tree:** each failure's success
  under the greedy walker, a 0 or 1 per hint pair. The favorite decided the
  outcome only where the walker would flip at X: 2.5–4.3% of matched
  failures. Its signal was 19–32 times the uniform pilot's.
- **The block survived.** The favorite named A on 0.1–1.1% of matched
  failures.
- **Decoding cost oracle s0 its pass.** On matched failures the favorite
  put 89–98% of its mass on "empty", but A₁ beat each of the 2,000-odd
  outside names one at a time. So taking the argmax over entries turned
  that small bump into a collision.

**6. Step 4 with independent merges** ([result][indep],
[fixed-mass check][fixedmass]).
- **A reached the favorite's own o″ on matched failures** (0.91–0.99), and
  its copy of the merge stopped switching on the match.
- **But the favorite put the same small mass on A on both kinds:** 0.13–0.16
  in five runs.
- **A favorite naming A on true matches would have cleared the line**
  (0.90–0.92), but this one didn't. The proposed account of the 0.15, an
  optimal fixed mass, was refuted: the optimum is 0.67 on s0 and 0.35 on s1.
- **The objective barely moved with the favorite's mass on A:** on s0, by
  at most 0.004 between 0.15 and the optimum.

**7. The objective** ([proposal][objdoc], [result][objective],
[heads][heads]). The uniform walker's choices can be written as eight
equally likely assignments of a default child at X, A and B. Let R_i be the
retry's success under assignment i. The pilot trained on
log(mean_i R_i); the new objective is mean_i log R_i.
- **Both have the same best policy.** Favoring A and avoiding A₁ succeeds in
  all eight assignments. But the avoid-only policy scores −∞ under the new
  objective, because it fails outright in the four where X defaults to B.
- **At the start, the favor-A gradient on a matched failure** is 0.25 under
  the new objective, against 0.0005 under the old.
- **The result:**
  - the favorite is learned in 3 of the 4 new-objective cells, 3 of 3 seeds
    each, and in none of the 4 old-objective cells;
  - oracle reaches 0.732–0.740 overall, against a ceiling of 0.75, and
    disabling the favorite costs 0.12;
  - C1 with independent merges reaches 0.714–0.719. C1 with the shared
    merge misses the 0.70 line by at most 0.012, though its favorite works
    (disabling it costs 0.09).
- **The old objective's failure was one of optimization.** Heads trained on
  the new objective score better on the old one than the heads trained on
  it directly (oracle: −0.38 to −0.41 against −1.07 to −1.09).
- **The shared merge reorganized.** One feedback head now reads h₁ on every
  failure, so A is in o″ on both kinds. The other switches: A₁ on matches,
  A on mismatches. The shared oracle favorite names A on 98% of matched
  failures and on 2–6% of mismatched ones.

**8. A learned walker that tosses a coin on close calls** ([proposal][stochdoc],
[pre-check][stochpre], [result][stoch]). This is the README's step 5. The
learned walker's retry is randomized at X only: when the leader's share of
its top two outputs is below a cutoff, a coin decides between them. A rule
set before training chose two cutoffs, L = 0.90 and H = 0.99. Which cells
learned the favorite, by the criterion, on both walkers:

| Training | Independent oracle | Shared oracle | Independent C1 | Shared C1 |
|---|---|---|---|---|
| Greedy | – | – | – | – |
| L, J_old | – | – | – | – |
| H, J_old | – | – | – | – |
| L, J_new | learned | – | – | – |
| H, J_new | learned | learned | learned | – |

Making the walker less predictable did very little by itself. Rewarding the
head for hints that overcome the unpredictability changed what it learned.

- **How decisive the favorite becomes.** On the score trees, adding "favor
  A" to "avoid A₁" gains 0.10 and 0.13 of matched retries at L, and 0.21 and
  0.28 at H (long s0 and long s1). Under greedy execution it gained 0.02 and
  0.04.
- **The collision cost rises with the coin.** Favoring A on a mismatch costs
  0.021 and 0.102 of revisions at H, against 0.005 and 0.041 under greedy
  execution.
- **The objectives:** the tie preference is fixed per tree and hidden from
  the head, which gives two tables per tree. J_old is the log of their mean
  success, J_new the mean of their logs.
- **At H, J_new teaches the favorite** to the independent oracle, the
  independent C1 and the shared oracle, on both walkers. J_old teaches it
  nowhere: disabling its favorite changes matched retries by −0.003 to
  +0.002.
- **At L, only the independent oracle learns it.** The shared oracle barely
  uses its favorite (a drop of 0.008–0.016 against 0.077–0.103 for the
  independent oracle).
- **The favorite conditions on the match.** Swapping the favorite's
  distribution between the match and the mismatch of the same walk costs the
  shared oracle, at H on long s1, 61–77% of what an ideal conditional head
  would lose on mismatches. The independent cells' fractions are 0.66–0.84.
  The independent favorites' mass on A on mismatches tracks the collision
  cost: 0.26–0.34 on long s0 against 0.06–0.10 on long s1, where a collision
  costs five times more.
- **Under greedy execution, the favorite's usefulness survives** (a post hoc
  measurement, [table][posthoc]). The independent J_new heads trained at H beat their
  greedy-trained baselines on matched retries by 0.009–0.045. With the
  favorite disabled in both, they still differ by up to ±0.016, which is why
  prediction 4 missed: training under the coin changed more of the head than
  the favorite. Subtracting the second difference from the first isolates
  the favorite's own added contribution:
  - it is positive in all 12 runs: 1.6–1.9 points of matched retries on long
    s0, 3.0–3.4 on long s1;
  - that is 0.69–0.81 of what an ideal favorite adds under greedy execution
    (0.024 and 0.042), about three quarters on average;
  - overall success rises by 0.3–0.9 points, 0.60 on average, positive in
    every run.
- **Shared C1 acquired the favorite without the criterion's reliability.**
  At H, disabling its favorite costs 0.095–0.129 of matched retries, just
  under the G/2 line (0.106–0.138), and its swap fractions are 0.37–0.57.
  The mechanism emerged; what it lacks is reliability. Its overall success
  (0.677–0.685) sits furthest below the 0.70 line, with the lowest matched
  retries of any J_new cell at H (0.77–0.80).
- **A control that cannot see the requirement learned to favor A
  everywhere** (0.18 of its mass on A on both kinds). It pays at H without
  the match, and it is not leakage.

**9. The walker's own states** ([proposal][owndoc], [result][own],
[revised reading][ownread]). This is the README's step 6. It gave the head
the learned walker's own states from its greedy first walk, with everything
else as in step 8 at H and the stage A record trained beside it in the same
jobs.
- **The gate was revised twice before any training,** each revision
  recorded before computing. Its probes for A at the own h₁ read 0.685 and
  0.655, then 0.683 and 0.661 in the head's form, then 0.830 and 0.788 when
  fit on the pool. Adding A's type at h₁ alone drops the walker's own
  readout of A there from 0.997 to 0.76–0.80. But the record also carries A
  at h₂, whose input carries A's embedding, and A read from there at 1.000
  and 0.9995 ([A at h₂][h2]). The head was trained as designed.
- **The own cells learned in no cell,** 0 of 3 seeds everywhere, with
  expected overall 0.551–0.649. The stage A cells in the same jobs
  reproduced step 8: bit for bit where the device matched, within 0.0043
  elsewhere. The primary prediction, parity between the two records,
  missed.
- **The first account was refuted.** It held that B, the option the walker
  turned down, leaks from the own h₁ into the hints. A rule set before
  computing required B to take at least half of the mass A lost; it took
  0.22–0.48 ([diagnostic][owndiag]).
- **The revised reading, formed after the fact:** the head takes its names
  from h₁, and in the own record h₁ is the state that was still weighing
  the options. B reads from it at 0.73 and 0.61, against 0.18–0.19 from the
  stage A h₁ (chance is 1 in 7). The independent favorites attend to h₁ at
  0.93–0.995. Their mass on A on matched failures fell from 0.89–0.90 to
  0.21–0.31, mostly to naming no child. The clean A in h₂ got at most 0.013
  of their attention.

**10. Deliberation and commitment** ([proposal][dcdoc],
[handoff check][handoff], [result][value]). This is the README's step 7.
Only the value of the first decision changed. The keys, the objective, the
retry rule and the other entries stayed as in step 9, with the oracle
requirement and independent merges. c₁ is the handoff: the embedding of A
that the walker passed to its next step.

| Value of the first decision | Seeds meeting the criterion, s0 / s1 | Expected overall |
|---|---|---|
| The stage A record (the reference) | 3 of 3 / 3 of 3 | 0.722–0.727 |
| Variant 1: the own state with the observation, h₁ + e₁ | 0 of 3 / 0 of 3 | 0.57–0.65 |
| Variant 2: the handoff with the observation, c₁ + e₁ | 3 of 3 / 3 of 3 | 0.709–0.715 |
| Variant 3: the handoff alone, c₁ | 3 of 3 / 3 of 3 | 0.726–0.729 |

- **All four predictions were met.** Variant 1 reproduced step 9's own
  cell, bit for bit on two jobs and within 0.0024 elsewhere. Variant 3, the
  proposal's design (key from the state plus the observation, value from
  the action), matched the reference.
- **A high score alone doesn't show conditioning.** A favorite that always
  names A clears the criterion: 74.3% on long s0 and 71.8% on long s1 on
  the [calibration trees][cal]. So the swap test was the secondary
  criterion. On long s1, swapping the favorite between the match and the
  mismatch of the same walk cost variant 3 0.97–1.00 of the collision cost,
  and variant 2 1.10–1.12. The observation reached the favorite through
  the key alone.
- **The route depends on the record** (reported; read after the fact).
  Flipping the observed type in the key moved variant 3's favorite mass on
  A by 0.87–0.95. In the reference it moved it by at most 0.0003, while
  flipping the type in the value moved it by 0.60–0.82. Variant 2, with the
  type in both, relied mostly on the key.
- **Close calls carry most of the cost** (reported). Step 9's favorite
  lost its mass on A almost everywhere: by 64.7–68.0 points where the coin
  fires and 58.5–60.6 elsewhere. But the cost in retries fell mostly where
  the coin fires. There, variant 1's matched retries succeed on 0.50–0.52,
  against 0.92–0.95 for variants 2 and 3; elsewhere, on 0.87–0.89 against
  0.96–0.98.
- **Variant 2 trailed variant 3** by 0.012–0.019 in expected overall,
  mostly on mismatched retries (0.448–0.458 against 0.479–0.485). No
  reading was set for this.

**11. Does the head need the committed action?** ([proposal][v4doc],
[result][raw]). This is the README's step 8. It completed the comparison
with V4: the raw deliberative state h₁ as the first value, with the type in
the key alone. V1 and V3 were trained again beside it in the same jobs, as
paired controls.

| Value of the first decision | Seeds meeting the criterion, s0 / s1 | Expected overall, s0 / s1 |
|---|---|---|
| V1: the state with the observation, h₁ + e₁ | 0 of 3 / 0 of 3 | 0.641–0.648 / 0.569–0.620 |
| V4: the raw state, h₁ | 0 of 3 / 0 of 3 | 0.655–0.657 / 0.647–0.659 |
| V3: the handoff, c₁ | 3 of 3 / 3 of 3 | 0.727–0.728 / 0.728–0.729 |

- **V3 led V4 in all six paired runs**, by 7.0–8.3 percentage points.
  Removing the type from the value gained 0.8–1.6 points on long s0 and
  2.7–9.0 on long s1. By the rules set before training, V4 stayed near V1
  on long s0 and recovered part of the gap on long s1.
- **Predictions 3 and 4 held.** As predicted, V4 missed the primary
  criterion on long s1. V3's advantage in the favorite's probability on
  A was larger on close calls by 14 and 18 percentage points on s0
  and s1 respectively.
- **Predictions 1, 2 and 5 missed.** Only s1 showed partial recovery
  in two of three seeds, and only one s1 seed passed the swap test.
  The reproduction check missed once. On a different device, V1 on
  long s1 r0 differed from step 10 by 0.0064. Where the device matched,
  V1 and V3 reproduced step 10 bit for bit. No verdict depends on the
  miss.
- **The favorite depended on the first value.** Permuting it across trees
  left at most 0.0025 probability on the original A on matched failures
  for both V3 and V4. Permuting the second value, h₂, changed that
  probability by at most 0.0016, even though a [probe][h2] could recover
  A from h₂ almost perfectly.

### What V4 recovered

*Post hoc analysis of the [paired runs][raw].* The table averages the
three head seeds per walker at H. The last two columns give the change
in matched retry success, in percentage points, from enabling the
favorite while holding the avoid distribution fixed.

| First value | Overall s0 | Overall s1 | Favorite on matches, s0 | Favorite on matches, s1 |
|---|---:|---:|---:|---:|
| V1 · h₁ + e₁ | 64.5% | 58.8% | −3.5 points | −1.4 points |
| V4 · h₁ | 65.6% | 65.5% | −1.5 points | +2.5 points |
| V3 · c₁ | 72.8% | 72.9% | +19.4 points | +26.1 points |

**V4 reached almost the same score on both walkers.** Its larger gain on
s1 reflects how far V1 fell there. Of the 6.7 points V4 gained on s1,
[more than three quarters](../looped_lm/extrap/README.md#where-v4-gained-on-long-s1)
came from wrong-type retries.

**The handoff helped most when A was right and A₁ faulty.** The retry
had to keep A and try A₂. On s1, V4 succeeded on 69–73% of these retries
and V3 on 96–97%. On close calls the gap widened to 54–59% for V4
against 95–96% for V3.

**The favorite could respond to the type and still struggle to name A.**
On s1, flipping the type in the key changed V4's probability on A by
41, 42 and 14 percentage points across the three seeds. Swapping the
favorite between matches and mismatches reduced the chance of switching
to B by 5.01, 5.38 and 1.59 points. Only one seed cleared the 5.08-point
threshold. Two seeds showed a substantial response to the observation,
yet even in those runs the favorite added only 3.5–3.6 points on matched
retries. On s0, V4 assigned A about 40–42% on both kinds of failure.
The flip moved that probability by about one point and the swap had
almost no effect. In V3 the flip moved it by 89–95 points on both walkers.

**12. A retained requirement** ([proposal][rrdoc], [result][ret]). This
is the README's step 9. C1's frozen merge replaced the oracle as the source
of the requirement, for the stage A record and for V3, with all four cells
in the same jobs. Expected overall at H, and the mean cost of replacing
the oracle:

| Record | Oracle, s0 / s1 | C1, s0 / s1 | Cost of C1, s0 / s1 |
|---|---|---|---|
| Stage A record | 0.7267–0.7293 / 0.7220–0.7236 | 0.6983–0.7015 / 0.6998–0.7038 | 2.85 / 2.08 points |
| V3 | 0.7268–0.7297 / 0.7261–0.7285 | 0.6753–0.6795 / 0.6810–0.6876 | 5.05 / 4.21 points |

- **V3 paid about twice the stage A cost.** The difference D was +1.8 to
  +2.8 points in every seed, with means of +2.2 on long s0 and +2.1 on
  long s1: the row "V3 pays more for replacing the oracle". Predictions 1,
  3 and 5 were met; 2 (parity) and 4 (usefulness on long s1) missed.
- **The two learned pieces still worked together, below the line.** V3·C1
  conditioned on the requirement: on long s1 the swap cost it 0.089–0.094
  against a threshold of 0.051, in every seed. Its favorite cleared G/2 in
  every seed. But its expected overall stayed at 67.5–68.8%, so no long s1
  seed passed both checks. A·C1 sat on the line, meeting the criterion in
  2 of 3 seeds on each walker, once by 7e-6.
- **C1's memory holds the requirement cleanly** (reported). Given only the
  observed type and one fixed threshold per walker, C1's frozen readout
  separated matches from mismatches with a ROC AUC of 0.994–0.997.
- **The two records read the requirement by different routes**
  (reported). Swapping the requirement in the attention query alone moved
  the stage A favorite's mass on A by at most 0.0004; swapping it in the
  gate and residual moved it by 0.43–0.82. V3 was the reverse: 0.69–0.95
  through the query, at most 0.0009 through the gate and residual.
- **The largest part of V3's extra cost appeared with the favorite off**
  (read after the fact). With the favorite disabled, the oracle cells of
  the two records succeeded on matched retries about equally often
  (0.69–0.77). With C1, V3 fell to 0.62–0.67 against 0.66–0.74 for the
  stage A record: C1 cost V3's avoid slot 8.3 and 6.6 points of matched
  retries, against 3.5 and 3.3. In overall success, that part is about 54%
  of V3's extra cost on long s0 and 38% on long s1. Mismatched retries
  account for about 30% on each walker, and the favorite's own contribution
  on matched retries for the rest: it fell by 4.9 and 4.8 points in V3,
  against 3.5 and 2.1. The avoid slot switches through attention in both
  records. On matched failures, its h₁ head put 0.076–0.099 of its
  attention on entry 1 in V3·C1, against 0.018–0.046 in A·C1.

**13. What the first key needs** ([proposal][ckdoc], [result][key]). This
is the README's step 10. It compared three first keys under both sources
of the requirement, all with the value c₁: V3's h₁ + e₁, the committed
action with the observation (V5, c₁ + e₁), and the observation alone (V6,
e₁). Expected overall at H:

| First key | Oracle, s0 / s1 | C1, s0 / s1 | Cost of C1, s0 / s1 | Useful with C1, s0 / s1 |
|---|---|---|---|---|
| V3: h₁ + e₁ | 0.7268–0.7297 / 0.7272–0.7284 | 0.6753–0.6795 / 0.6810–0.6876 | 5.05 / 4.29 points | 0 of 3 / 0 of 3 |
| V5: c₁ + e₁ | 0.7206–0.7228 / 0.7271–0.7318 | 0.6675–0.6695 / 0.6565–0.6727 | 5.32 / 6.24 points | 0 of 3 / 0 of 3 |
| V6: e₁ | 0.7379–0.7391 / 0.7326–0.7367 | 0.7163–0.7198 / 0.7178–0.7193 | 2.02 / 1.59 points | 3 of 3 / 3 of 3 |

- **The observation alone worked; the action did not help.** With C1, V6
  beat V3 by 4.1 and 3.4 points on average and cleared the criterion in
  every seed, the first cell with the walker's own record and C1 to do
  so. Its cost of C1 was less
  than half of V3's, lower in each of the three parts, and below step 12's
  stage A cost in every seed, by 0.1–1.2 points (a comparison across
  jobs). V5 lost 0.9 and 1.8 points to V3 with C1, negative in every seed.
- **Predictions 1, 4, 5 and 6 were met; 2 and 3 missed.** Prediction 2
  missed upward: with the oracle, V6 beat V3 on long s0 by 1.08 points,
  just outside the parity band. The readings: V6 on long s1 "helps with the
  retained requirement and costs nothing with the exact one"; V5 on long
  s0 "does not remove V3's extra cost with C1". Two cells matched no row:
  V6 on long s0 gained with both sources, more with C1 (E −3.0 points),
  and V5 on long s1 lost with C1 (g_C1 −1.75 points). Between the keys,
  on both walkers: "the observation alone makes a stronger key, possibly
  because it has the whole key to itself."
- **The leak fell with V6 and grew with V5** (reported). The avoid slot's
  mass on A on matched failures was 0.009–0.025 in V6·C1, against
  0.054–0.073 in V3·C1 and 0.067–0.105 in V5·C1. On matched failures, the
  avoid slot's h₁ head put at most 0.029 of its attention on entry 1 in
  V6·C1, against 0.076–0.100 in V3·C1 and 0.112–0.146 in V5·C1.
- **V5 did not use the action in its key, but the action disturbed it**
  (reported; read after the fact). Replacing the action in V5's first key
  with another tree's, with the heads frozen, changed mean success by at
  most 0.3 points and each slot's mean probability on A by at most 0.013.
  But a single tree's probability on A moved by 0.075–0.155 on average with
  C1, against 0.002–0.050 with the oracle.
- **With the oracle on long s0, V5's favorite ignored the requirement** in
  all three seeds and still cleared the criterion, as the constant favorite
  of step 10 can. On long s1 it conditioned.

## Lessons

**1. Where the log sits decides whether a hint that rarely matters gets a
gradient.**
- **Log of success averaged over the walker's choices:** the gradient for a
  hint that matters only when the walker would choose wrong scales with
  that hint's own probability. At the start it was about 1/2049, and
  negative on average.
- **Log inside the walker's randomness:** the same hint gets a gradient of
  order 1 wherever it decides the outcome.
- **With the procedural walker, the best policy is the same under both;**
  only the path to it differs. With the learned walker and its two tables,
  this holds only where one hint pair is best under both tie outcomes.
  Otherwise J_new prefers hints that are safe under both, and its optimum
  can differ. A post hoc check from the tables ([check][optimum]) found such
  a pair on every failure of the score trees, and on all but at most 16 of
  about 261,000 pool failures. The policy the head can express, (A, A₁) on
  a match and (empty, A) on a mismatch, reaches that best in both tables on
  99.5–99.8% of matched failures and 97.5–99.7% of mismatched ones. So the
  two objectives share an optimum the head can reach on nearly every
  failure. On the remaining 0.2–2.5%, mostly mismatches at H, they could
  trade failures off differently.
- **It generalizes:** any walker whose randomness can be held fixed for an
  episode allows it, by evaluating every hint under the same noise. A
  language model's sampling noise is the obvious case.
- **It holds on a learned walker too:** with the coin at H, J_new taught the
  favorite in 3 of 4 cells and J_old in none.

**2. The signal grows with how often the hint decides the outcome.** Three
levels have now been tried:
- **Step 4, greedy:** the favorite decided 2.5–4.3% of matched failures.
  Not learned.
- **The coin at L:** 10–13%. Learned only by the independent oracle.
- **The coin at H:** 21–28%. Learned in 3 of 4 cells, as with the uniform
  walker, where it decided half.

Two cutoffs bracket the signal needed; they don't locate a threshold.

**3. A shared state carries what its readers have an incentive to need.**
- **Under the old objective,** the merge routed A only where the
  disfavorite needed it.
- **Under the new one,** it devoted a head to A on every failure and kept
  a switching head.
- **A favorite whose score is bilinear in o″ can then condition, by
  subtraction:** score A up through the constant head's part of o″ and
  down through the switching head's part. The two cancel on mismatches and
  leave A on matches. This is a reading, not tested.
- **If it holds,** a shared state gave the favorite structure it wouldn't
  have built alone: the independent favorite, which had no switch to reuse,
  didn't condition (0.50–0.63 of its mass on A on mismatches).
- **Sharing raises the signal a reader needs.** With the coin at L, the
  shared oracle barely used its favorite while the independent one learned
  it; at H both did. The shared oracle then conditioned sharply (0.02–0.05
  of its mass on A on mismatches).

**4. The read has to match the objective.**
- **Over entries,** the argmax turned a small bump on one name into a
  hint.
- **Over classes,** it turned thinly spread mass into "empty".
- **Only the expected success under the full softmax** reads what the
  objective trained.

**5. A favorite conditions on the match when favoring A everywhere costs
something.** With the uniform walker, a collision always went to the avoid
slot, so conditioning was free to skip. With the learned walker and its
coin, collisions cost 0.02–0.10 of revisions at H. The favorites conditioned
(swap fractions 0.60–0.84), and more where the cost was higher.

**6. A favorite trained under a walker that samples stays useful when the
walker decodes greedily, though training changes more than the favorite.**
Under greedy execution, the favorite's own contribution, against
greedy-trained heads, grew in every run, by about three quarters of what an
ideal favorite adds there (a post hoc measurement). With the favorite
disabled, the heads still differed from their baselines, so the rest of the
head changed too.

**7. Bind the action to the evidence from that decision.** After a failed
walk, the head has two questions to answer. Should the retry keep this
branch? Which branch did the walker take? In V3 the first key combined
the decision state h₁ with the observed type e₁, and the value supplied
the action c₁. This let the head use the observation to select the same
entry that named the branch. A was also recoverable one step later, but
the favorite made little use of that value. Recording the action helped
even though the first walk was greedy and the state determined the
choice. Step 13 sharpened the rule: the key worked best with the evidence
alone. Neither the walker's deliberation (V3) nor the action's identity
(V5) helped in the key. With C1's requirement both cost the head, while
the observation alone paid less for C1 than the rebuilt record. That run
doesn't separate the absence of other content from the observation's
larger share of the key.

**8. A useful hint isn't necessarily a conditional one.** A favorite that
ignores the observation can clear the usefulness criterion. Whether it
conditions needs its own test, such as the swap, and which input carries
the condition needs an intervention: mean attention can't establish the
route.

**9. A record that reads an exact input well can lose more with a learned
one.** With the oracle, V3 matched the rebuilt record. With C1's retained
requirement, which still separates matches from mismatches almost
perfectly, V3 lost twice as much. The two records read the requirement by
different routes, so a comparison made with one source of the requirement
doesn't carry over to another.

## Predictions that missed

- **The gate on the learned walker:** predicted to pass 3 of 3; it passed 0.
- **A favorite stuck by an early push** (the "trap"): refuted by the
  pre-check, which found its probability on A intact.
- **The "sign" account:** refuted. And the balanced mix added to test it
  had a fault of its own: it removed the disfavorite's push toward learning
  the match.
- **The clone's mechanism:** it failed by the criterion, as predicted, but
  not for the predicted reason.
- **Step 4 with independent merges:** it was predicted that an own merge
  plus a strong signal would make the favorite commit to A; it didn't.
- **The fixed-mass account of the 0.15:** built on a collision share that
  was guessed instead of measured.
- **The uniform-objective experiment's prediction 4:** it predicted a value
  for a quantity the objective barely constrains.
- **Step 5's prediction 4, transfer to greedy execution:** the gain on
  matched retries was real, but the heads also differed with the favorite
  disabled (up to ±0.016 against 0.005 allowed), so the gain isn't carried
  by the favorite alone. A post hoc measurement (step 8) shows the
  favorite's own contribution grew in all 12 runs.
- **Step 9's pre-check and parity:** the pre-check's probes didn't read A
  from the own h₁, and the own cells failed wherever their stage A pairs
  passed.
- **The B account of step 9's failure,** a reading tested by a rule set
  beforehand: B took 0.22–0.48 of the mass A lost, not the half required.
- **Step 11's reproduction, partial recovery and conditioning:** V1 missed
  the reproduction tolerance once, across devices; partial recovery held on
  long s1 only; V4's swap loss reached the line in 1 of 3 seeds.
- **Step 12's parity and usefulness:** V3 paid 2.1–2.2 points more than the
  stage A record for the retained requirement, and V3·C1 stayed under 70%
  on long s1.
- **Step 13's oracle parity and V5's gain:** V6 beat V3 with the oracle on
  long s0 by 1.08 points, just outside the parity band, and V5 lost to V3
  with C1 on both walkers instead of gaining.

Each of these is recorded in the README as produced, with its correction.

## Candidate next tests

*For discussion.*

- **Absence of content, or a larger share?** V6 gives the observation the
  whole first key, while in V5 the observation term is about as large as
  the action. Scaling up the observation term in V5, to
  c₁ + k·rms(c₁)·unit(E(type)) with k well above 1, would separate the two.
- **Acquiring the observation.** V6's first key is the observation and
  nothing else, and the experiment still supplies it. The next scaffold is
  letting the walker acquire the branch type itself after committing.

## Open questions

- **What in the key disturbs the head?** With the oracle, the
  deliberation in the key added nothing measurable, and with C1 it cost
  the head (step 13). So did the action's identity. Whether such content
  hurts because it varies from tree to tree or because it dilutes the
  observation is not established.
- **Acquiring the two facts.** Steps 9–13 still supply both type
  embeddings, and in V6 the observation is the whole first key. A later test could let the walker discover the
  branch type after committing to A, then use the same operation to
  acquire the requirement. Keep the two facts separate until feedback.
- **Commitment without discrete actions.** c₁ came free with the hard
  handoff, as a language model's sampled token would. A loop that stays
  continuous has no such record, and what should count as its commitment is
  open. Step 11 suggests the deliberative state is no substitute, even when
  walks are greedy.
- **Why did V4 respond more strongly to the type on s1?** With the
  handoff, the favorite responded strongly on both walkers. One possible
  explanation for the split with the raw value is that favoring A while
  avoiding it costs 10.16 points of revisions on long s1 and only 2.14 on
  long s0. An unreliable name may need that extra incentive.
- **Conditioning when it costs little.** On long s0 a collision costs 0.021
  of revisions at H, and the independent favorites still put 0.26–0.34 of
  their mass on A on mismatches. How small a cost conditioning responds to
  is not established.
- **The subtraction reading.** Removing each head's contribution to o″ and
  checking the favorite's mass on A would test it, for the uniform walker
  and for the shared oracle under the coin.
- **C1 with the shared merge: capability without reliability.** It falls
  short with the uniform walker (by 0.012 on the overall line) and with the
  coin at both cutoffs. At H its favorite works and conditions (a drop of
  0.095–0.129 against G/2 of 0.106–0.138; swap fractions 0.37–0.57), but
  its overall success stays at 0.677–0.685. It is the most-clipped cell in
  both experiments (0.92–0.98 of steps). What limits its reliability is not
  established.
- **The signal needed.** Between the greedy walker's 2.5–4.3% and the coin's
  10–28%, where learning starts, and how much sharing moves that point, is
  bracketed, not measured.
- **For retrofitting:** a frozen language model is a walker with
  randomness. A feedback head trained on the log of success averaged over
  its samples would meet the same flat start. Holding the sampling noise
  fixed and taking the log per noise draw is the direct translation. But
  the toy enumerates its 49 hint pairs and computes the expectation over the
  head's hints exactly. With unrestricted latent feedback, that inner
  expectation has to be estimated, and the log of an estimate is biased:
  carrying the objective over is a research problem in its own right. A head
  trained under sampling kept part of its gain when the walker decoded
  greedily. Training also changed how the head used the other hint.
  Steps 9–13 suggest a test for language models that generate discrete
  tokens. Store the embedding of each generated token as a value, keyed by
  what was observed after generating it, then measure how much that
  record helps the model revise an attempt.

[proposal]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/docs/Hintable_walker_proposal.md
[pilot]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L6013
[walker]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L6233
[arms]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L6365
[long]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L6458
[precheck]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L6750
[attention]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L6840
[shared]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L7032
[step4]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L7318
[diagnostic]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L7366
[indep]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L7641
[fixedmass]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L7733
[objdoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/docs/Uniform_walker_objective_proposal.md
[objective]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L7952
[heads]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L8037
[stochdoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/docs/Stochastic_walker_proposal.md
[stochpre]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L8147
[stoch]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L8342
[posthoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L8440
[optimum]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L8517
[owndoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/docs/Own_states_proposal.md
[own]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L8987
[h2]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L8882
[owndiag]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L9149
[ownread]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L9675
[dcdoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/docs/Deliberation_and_commitment.md
[handoff]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L9915
[value]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L10000
[cal]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L8157-L8179
[v4doc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/docs/Deliberation_and_commitment_V4.md
[raw]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L10318
[rrdoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/docs/Retained_requirement_proposal.md
[ret]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L10780
[ckdoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/docs/Committed_key_proposal.md
[key]: https://github.com/DavideRossi/TinyRecursiveModels/blob/5e900b934d9446b7ad69dee83ec2ba289259d3ac/looped_lm/extrap/README.md#L11372
