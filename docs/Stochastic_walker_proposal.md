# Can a learned walker revisit a close choice?

*Latent reasoning project · Discussion draft 3 · 29 December 2026*

Adding "favor A" to "avoid A₁" rescued [2.5–4.3% of matched retries][results]
with the greedy learned walker, and 50% with the uniform walker. Moving the
logarithm inside the walker's randomness got the favorite learned with the
uniform walker ([result][uniform]). Can the favorite become useful often
enough to learn with a learned walker, one that has to obey the hints
itself? And if a head learns under a walker that sometimes tosses a coin,
does the benefit survive when the walker stops tossing it?

This walker also charges for collisions. On mismatches, (A, A) revises less
often than (empty, A): 0.9905 against 0.9955 on long s0, and 0.9538 against
0.9940 on long s1 ([collision cost][collisions]). So favoring A everywhere
is no longer free, and the experiment can test whether the favorite learns
to condition on the match when that pays. Under the uniform walker the
question didn't arise: the avoid slot always won a collision.

## Change one decision

Freeze [step 4's long s0 and s1 walkers][step4]. The first walk stays greedy:
its choices define X → A → A₁. After a failure, the feedback head combines
the retained requirement and the walk's record into two hints. If A has the
required type, the retry should reach A₂. Otherwise it should switch to B,
whose working leaf is unknown.

Randomize **only the retry's first fork, at X**:
- take the top two outputs over the full vocabulary;
- if the leader's share of their combined probability is below the cutoff,
  give each a 50% chance; otherwise keep the greedy choice;
- the tie rule never checks the graph or whether a hint applies;
- feed back the chosen node and finish greedily; invalid paths count as
  failures.

A forcing hint makes the walker confident, so the coin rarely fires under
one. With no hint deciding X, a close call goes either way. That is the
uniform walker's structure inside a learned walker, and a closer model of a
sampling language model, which goes wrong exactly where it is unsure.

## Pre-check: choosing two cutoffs before training

On 2,000 separate calibration trees per walker, compare greedy decoding with
cutoffs of 60%, 70%, 75%, 80%, 90%, 95% and 99%. Average both tie outcomes.
Require complete, correctly halted paths.

| Hints (favorite, avoid) | Failures | Measure |
|---|---|---|
| (empty, A₁) | matched | Baseline probability of reaching A₂ |
| (A, A₁) | matched | Probability of reaching A₂ with the favorite |
| (empty, A) | mismatched | Probability of switching to B and reaching either leaf |
| (A, A) | mismatched | The same, with the favorite also on A: the cost of favoring A unconditionally |

Two quantities describe the favorite's value on matched failures:
- **G** is the second row minus the first: the net gain from adding "favor
  A". Rescues and reversals are reported separately, and those decided at X
  identified.
- **S** is the share of matched trees where "avoid A₁" alone reaches A₂
  under exactly one tie outcome and adding "favor A" reaches it under both.

The two can diverge. A ten-point G can come from rescuing both outcomes on
10% of trees or one outcome on 20%. Only the second kind, S, is where
averaging before the log hides the favorite. On trees where "avoid A₁"
alone fails under both outcomes, the old objective's gradient is already of
order 1, as in step 4. So the comparison between the objectives has power
only where S is large.

**Eligible cutoffs** meet these conditions on both walkers:
- G ≥ 0.10, and success ≥ 95% on the second and third rows;
- invalid walks rise by at most one percentage point over greedy on each
  row.

**Choosing L and H.** Among pairs of eligible cutoffs (L < H), compute the
increase from L to H in G and in S on each walker, four increases in all.
Choose the pair whose smallest increase is largest. If that smallest
increase is below 0.02, report the limitation. If only one cutoff is
eligible, run the single-cutoff experiment, training at that cutoff only.
If none is, report the trade-off and stop before training.

Record, at every cutoff: G, S, the collision cost (the third row minus the
fourth), the invalid walks, and the starting gradient for "favor A" under
both objectives. The table and the choice of L and H are recorded before any
training. Two cutoffs test sensitivity to the size of the signal; they
cannot locate a learning threshold.

## Compare the objectives exactly

Build two [49-pair retry tables][tables] per tree. One breaks ties toward
the lower token ID, the other toward the higher. That preference stays fixed
across hint pairs and is hidden from the head. Node names are random per
tree, so it acts as a hidden coin per tree, the same for every hint pair.
For each failure, let R_i be the success under table i, averaged over both
hint distributions and the compatible targets:

$$
J_{\rm old}=\log\frac{R_0+R_1}{2}
\qquad
J_{\rm new}=\frac{\log R_0+\log R_1}{2}
$$

The new objective rewards hints that also work on the unlucky draw. On a
tree counted in S, under (empty, A₁), one table succeeds and the other
fails. Under J_old that gives R = ½, and favoring A raises it to 1: the
uniform walker's structure, where the gradient scales with the favorite's
own probability. Under J_new, the failing table contributes log R ≈ log p_A,
which gives the favorite a gradient of order 1. With greedy training there
is one table, and the two objectives coincide. If either table has no
successful pair, count the case, leave it out of both training losses and
keep it in evaluation.

## Training and cross-evaluation

**Training.** For each walker and three head seeds: a shared or an
independent merge; the requirement injected directly (oracle) or retained
by C1; trained at L and at H, each with J_old and with J_new. Step 4's
controls, each withholding one input, train under J_new with independent
merges at each cutoff. The greedy-trained baselines are step 4's heads
(shared merge) and the heads from step 4 with independent merges, provided
the new pools are step 4's own trees in the same order, with the two tables
added. Otherwise the baselines are retrained on the new pools. All runs:
10,000 steps, no hint labels, initial weights and batches matched across
rows, on L40S.

**Evaluation.** Every head is scored under each of the three retry rules,
on the same 2,000 untouched trees per walker. Only the retry's decision at
X changes between rules. Even under greedy execution, the hint
distributions are averaged.

| Training | Greedy retry | Retry at L | Retry at H |
|---|---|---|---|
| Greedy | Baseline | Baseline at L | Baseline at H |
| L, J_old and J_new separately | Greedy transfer | Draft 2's criterion | Transfer to H |
| H, J_old and J_new separately | Greedy transfer | Transfer to L | Draft 2's criterion |

Comparing down a column isolates the effect of training; comparing across a
row measures the effect of execution. Reported in every cell:
- expected two-attempt success and retries per kind;
- the drop with the favorite disabled;
- rescues and reversals on matched failures.

Also reported, for the heads in the criterion cells:
- the favorite's class probabilities per condition;
- both argmax decodes;
- probes for A and A₁ per kind on each merge, and the attention split;
- whether each head set learned the match (matched and mismatched retries
  both ≥ 0.40);
- the clip fraction.

**The swap test for conditioning.** For each head, on the same failed walk,
change only the required type, so the walk is once a match and once a
mismatch. Exchange the two cases' favorite distributions in both
directions, keeping each receiving case's avoid distribution. Measure the
loss on each kind of retry under each execution rule, against its bound:
- on mismatched retries, the bound is the collision cost under that rule;
- on matched retries, it is G under that rule.

An unconditional favorite loses nothing when swapped. A perfectly
conditional one loses the full bound on both sides. Each loss is reported
as a fraction of its bound. This replaces draft 2's comparison between
walker seeds as the test of useful conditioning.

## Criterion, predictions and readings

**The criterion,** applied only where the training and evaluation cutoffs
match. For each walker, at least two of three head seeds meet both
conditions in the same seed:
- expected two-attempt success reaches 70%;
- disabling the favorite lowers matched retry success by at least half of
  G, measured again on the score trees at that cutoff.

The earlier five-point drop in overall success ([criterion][pilot]) is also
reported. Matched failures occur on one first attempt in four, so G = 0.10
amounts to only 2.5 points overall if mismatches are unchanged.

**Predictions,** set before results:
1. **Pre-check:** at least two common cutoffs are eligible, the lowest above
   75%.
2. **Learnability, the primary read:** under J_new at H, independent merges
   pass for both sources on both walkers. The shared oracle passes as well;
   shared C1 is less reliable. No prediction at L.
3. **J_old** learns the favorite in no cell, at either cutoff.
4. **Transfer to greedy execution:** for the independent J_new heads trained
   at H, greedy matched retry success exceeds the paired greedy-trained
   baseline by ≥ 0.01, in at least 2 of 3 seeds per walker. With the
   favorite disabled in both, the difference is within 0.005. The gain in
   overall greedy success is at most 0.01.
5. **Conditioning:** in the shared J_new oracle cells trained at H, under
   execution at H on long s1, the swap loss on mismatched retries is at
   least half of the collision cost, in at least 2 of 3 seeds.

**Readings,** per source and per walker:
- **The primary read,** at each cutoff:
  - both objectives pass: the added uncertainty alone suffices;
  - only J_new passes: rewarding success on each tie outcome separately is
    what makes the favorite learnable with a learned walker;
  - neither passes: a favorite that decides about G of the matched retries
    is not enough, even with the log moved.

  The comparison between the objectives is read together with S: where S
  is small, the two are expected to agree.
- **L against H:** a pass at H but not at L says learnability depends on the
  size of the signal between those two values of G and S. It does not
  locate a threshold.
- **Transfer:** a greedy advantage that vanishes with the favorite disabled
  is transfer through the favorite. Whether it survives the collision costs
  overall is reported, not predicted beyond prediction 4.
- **Conditioning:** swap losses near their bounds mean useful conditioning;
  losses near zero mean an unconditional favorite.

Any other pattern is recorded and examined before it is read.

**Cost.** Two cutoffs double draft 2's training: per walker and seed, two
jobs of 8 main head sets and 6 controls. That's twelve jobs, about 8–10
GPU-hours, plus the new pools and any retrained greedy baselines.

## Option A, marked: sample at the walker's own probabilities

Instead of the cutoff rule, sample at X from the walker's distribution over
its top two, possibly at a temperature.
- **The case for it:** no jump at the cutoff, and it is literally how a
  language model would execute. J_new stays exact: draw one uniform u per
  tree, shared across the 49 pairs. R(u) changes only at the pairs' share
  breakpoints, so the integral of log R(u) is a short sum.
- **The cost:** the knob becomes a temperature, and at temperature 1 G may
  fall short of 0.10. Main's walkers give their top child 0.87–0.90 of the
  probability at X ([split][split]).

[results]: https://github.com/DavideRossi/TinyRecursiveModels/blob/4c6d0221cf928ec11efd6fd4d009dd60a3545789/docs/Hintable_walker_results.md#L153-L156
[uniform]: https://github.com/DavideRossi/TinyRecursiveModels/blob/4c6d0221cf928ec11efd6fd4d009dd60a3545789/looped_lm/extrap/README.md#L7946
[collisions]: https://github.com/DavideRossi/TinyRecursiveModels/blob/4c6d0221cf928ec11efd6fd4d009dd60a3545789/looped_lm/extrap/README.md#L7796-L7797
[step4]: https://github.com/DavideRossi/TinyRecursiveModels/blob/4c6d0221cf928ec11efd6fd4d009dd60a3545789/looped_lm/extrap/README.md#L7167
[tables]: https://github.com/DavideRossi/TinyRecursiveModels/blob/4c6d0221cf928ec11efd6fd4d009dd60a3545789/looped_lm/extrap/hint_learned.py#L232-L251
[pilot]: https://github.com/DavideRossi/TinyRecursiveModels/blob/4c6d0221cf928ec11efd6fd4d009dd60a3545789/looped_lm/extrap/README.md#L7883-L7886
[split]: https://github.com/DavideRossi/TinyRecursiveModels/blob/4c6d0221cf928ec11efd6fd4d009dd60a3545789/looped_lm/extrap/README.md#L6264
