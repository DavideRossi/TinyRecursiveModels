# What kept the feedback head from using both hints?

*Latent reasoning project · Results · 29 December 2026*

**In short.** The hintable walker asks a feedback head to turn a failed
attempt and a retained requirement into two hints for a retry: a node to
favor and a node to avoid. Over six experiments, the head learned to avoid
and left the favorite unused. Each architectural explanation that was
tested proved partly true, and none was the cause. The cause was the training objective.
It averaged the retry's success over the walker's choices before taking the
log, and that hid the value of a hint that matters only when the walker
would otherwise choose wrong. Moving the log inside the walker's randomness
asks for hints that work however the walker chooses. With that one change,
the favorite was learned in 3 of 4 cells, against 0 of 4 with the old
objective, through a shared merge as well as through independent ones
([result][objective]). The result carries over to a learned walker that
tosses a coin on close calls ([step 5][stoch]). There, the new objective
taught the favorite in 3 of 4 cells and the old one in none, and the
favorite learned to condition on the match wherever favoring A everywhere
cost something.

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
  h₂ and h₃ carry A₁; the last entry is the outcome.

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

Each of these is recorded in the README as produced, with its correction.

## Open questions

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
  trained under sampling also kept part of its gain when the walker decoded
  greedily, but the change was not confined to the hint it targets.

[proposal]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/docs/Hintable_walker_proposal.md
[pilot]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L6008
[walker]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L6228
[arms]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L6360
[long]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L6453
[precheck]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L6745
[attention]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L6835
[shared]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L7027
[step4]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L7313
[diagnostic]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L7361
[indep]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L7636
[fixedmass]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L7728
[objdoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/docs/Uniform_walker_objective_proposal.md
[objective]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L7947
[heads]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L8032
[stochdoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/docs/Stochastic_walker_proposal.md
[stochpre]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L8142
[stoch]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L8337
[posthoc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L8435
[optimum]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L8512
