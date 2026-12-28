# Does averaging over the walker's choices hide the value of a hint?

*Latent reasoning project · Discussion draft 3 · 28 December 2026*

In the [uniform procedural pilot][pilot], C1 reached about 60% success, and
disabling the favorite cost nothing. Everything since has been about why the
favorite went unused ([pre-check][precheck], [shared merge][twobytwo],
[step 4][step4], [step 4 with independent merges][indep]). **Would the
favorite learn if training rewarded it along the way?** The change proposed
here moves one logarithm. It keeps the best policy, and the uniform walker
the head is tested on, exactly as they are; only the path to that policy
changes.

## Why move the logarithm?

After a failed walk X → A → A₁, keep the natural distribution of failures.

| What the head can infer | Frequency | Useful hints | Best retry success |
|---|---:|---|---:|
| A has the required type. A₁ is faulty. | ⅓ | Favor A, avoid A₁ | 100% |
| A has the wrong type. Either leaf under B could work. | ⅔ | Avoid A | 50% |

On a match, suppose the head correctly avoids A₁ and favors A with
probability p, leaving the favorite empty otherwise. If the walker would
choose A by default, success is certain. If it would choose B, success
depends entirely on the favorite. The [current objective][objective] gives
log((1+p)/2); the proposed objective gives ½ log p. When p is tiny, lucky
choices no longer mask failure on the other half of the retries.

**The destination is the same; the path is not.** Both objectives have the
same best policy, because the forcing hints succeed whatever the walker does:

| Policy | Match: success in each of the 8 assignments below | Mismatch |
|---|---|---|
| Forcing: favor A, avoid A₁ (on a mismatch, avoid A) | 1 in all 8 | ½ in all 8 |
| Avoid-only: avoid A₁ (on a mismatch, avoid A) | 0 in the 4 where X defaults to B | ½ |

A second pair also forces on a match: favor A₂ with avoid B. Neither name
is in the record (the first walk is X → A → A₁), so the head isn't expected
to reach it; the masses on A₂ and B are reported.

The pilot's head learned the avoid-only policy. Under the current objective
that policy is merely suboptimal. Under the proposed one it scores −∞ on
matched failures, so the head can't settle there. The incentive to favor A
was always there at the best policy. What the head lacked was an incentive
along the way: at the start, the favorite's mean gradient is negative, and
later it is small and reachable only through routing.

## Exact comparison

Enumerate the eight equally likely assignments of a default child to each
fork X, A and B. Keep these defaults independent of the first walk and
hidden from the head. Within each assignment, reuse them across all 49
effective hint pairs. Apply the [usual rules][rules], with avoidance winning
a collision.

For each failure, let R_i be the retry's success under assignment i,
averaged over both full hint distributions and all compatible targets. Keep
those averages **inside the logarithm**. Move only the average over the eight
assignments:

$$
J_{\rm old}=\log\left(\frac{1}{8}\sum_{i=1}^{8}R_i\right)
\qquad
J_{\rm new}=\frac{1}{8}\sum_{i=1}^{8}\log R_i
$$

The eight tables average exactly to the pilot's table for all 49 pairs
(checked by script). With both slots uniform over 2,049 entries, the
derivative of J with respect to the **favor A logit** is:

| Failures | Current | Proposed |
|---|---:|---:|
| Match | +0.000488 | +0.249695 |
| Mismatch | −0.000488 | −0.000366 |
| Natural mix | −0.000163 | +0.082988 |

The matched signal grows about 512-fold, and the mean changes sign before
either slot has learned anything. These are gradients at the output; the
experiment asks whether the merge can use them.

## Why this isn't a trick

- **It is the objective for a walker whose choices are fixed within an
  episode but unknown.** The log goes inside the walker's randomness, and
  the head's own choices are averaged inside the log. It asks for hints
  that work whatever the walker does: hints that force.
- **It generalizes.** Any walker whose randomness can be held fixed per
  episode allows it: evaluate every hint under the same noise. A language
  model's sampling noise is the obvious case.
- **Step 4 already used it.** Its per-tree tables for the greedy learned
  walker were exactly this objective, with rescues on 2.5–4.3% of matched
  failures. Here, rescues are half of them. So this experiment links the
  pilot to step 4 and varies only how much of the signal the favorite gets.

## What it can and cannot show

Under the procedural rules a collision goes to the avoid slot, so favoring A
everywhere is optimal: on a mismatch, the disfavorite's "avoid A" overrides
it. Success will most likely come that way. That would show a useful
favorite while leaving the type comparison entirely to the avoid slot. It
tests whether a strong, early incentive gets the favorite learned, not
whether the favorite learns to condition on the match. Conditioning needs a
walker where favoring A unconditionally costs something, such as the learned
walker's mishandled collisions; that is a later question.

## Runs

**The design.** Repeat the uniform pilot from step 0:

- **Cells:** one shared merge or one merge per hint slot; the required type
  supplied directly (oracle) or through the frozen C1 merge; the current or
  the proposed objective.
- **Each job** (one per seed) trains the eight main head sets on identical
  initial weights and batches. The independent merges are copied from the
  shared head after the W_f scaling, as in the [2 × 2][twobytwo]. The
  controls (requirement off, observation off, both off) train under the
  proposed objective with independent merges.
- **As in the pilot:** the pilot's records, the uniform walker, 10,000 steps
  of 128 failures, and no hint labels.
- **Everything on L40S, the pilot's GPU type.** The current-objective cells
  are then replicas: the shared cells must reproduce the pilot. The
  2 × 2's independent cells ran on H100, so they can't serve as
  comparisons.

**The measurements.** On 2,000 held-out trees per seed, the read is the
expected two-attempt success under the uniform walker and the full hint
distributions: the task's own objective, the same for every cell. Reported:
- the retries per kind;
- the favorite's class probabilities per condition, including its mass on A
  on mismatched failures;
- both argmax decodes;
- the slot ablations, on expected success;
- the probes for A and A₁ per kind on each merge, and the attention split;
- whether each head set learned the match, meaning matched and mismatched
  expected retries both ≥ 0.40. A policy blind to the match can't do better
  than ⅓ on both, since P(A₂) on matches caps the mismatched retry at
  (1 − P(A₂))/2. In the 2 × 2, learning the match [went either
  way][twobytwo] under the current objective.

## The criterion and the predictions

Set before results. **The favorite counts as learned in a cell** when, in
the same seed, expected overall success is ≥ 0.70 and disabling the
favorite (setting it to empty, with the disfavorite's full distribution
kept) lowers it by ≥ 0.05, in at least 2 of 3 seeds. The avoid-only policy
reaches 0.625; the ceiling is 0.75.

1. **A check:** the current-objective shared cells reproduce the pilot
   within 0.005 on every seed, both on the pilot's argmax decode and on
   expected success.
2. **Under the proposed objective, the favorite is learned in all four
   cells:** shared and independent, oracle and C1. Confidence: moderate for
   the independent cells, lower for the shared ones. The favorite's signal
   is now about as large as the disfavorite's and present from step 0,
   while the shared merge still carries A on every failure.
3. **Under the proposed objective, every main head set learns the match** on
   all three seeds, oracle included. The objective gives the disfavorite
   deterministic-sized gradients too, and the deterministic pilot's oracle
   learned the match on all three seeds.
4. **Under the proposed objective, the favorite is unconditional:** its mass
   on A (the mean class probability under the full softmax) on mismatched
   failures is within 0.1 of its mass on matched ones. Read only on the head
   sets whose favorite meets the criterion's per-seed condition; elsewhere
   not read.
5. **Under the current objective, the favorite is learned in at most 1 of 3
   seeds** in each cell, as before.

**A check:** the controls are within 0.02 of 0.50 on expected overall. It
holds by construction (the controls' targets are A₂, B₁ and B₂, so any
policy with no mass on A₁ scores exactly 0.50), so it is not a prediction.

**Reading,** per source (oracle, C1). Any pattern not listed here is
recorded and examined before it is read.
- **The favorite is learned under the proposed objective with both merges:**
  the missing incentive along the way was the block, and sharing blocked
  only weak signals.
- **It is learned only with independent merges:** sharing still matters
  with a strong signal.
- **It is learned with neither:** a stronger gradient at the output wasn't
  enough; the merge can't use it.

A favorite that is learned but unconditional (prediction 4) is a useful
favorite. Whether a favorite can learn to condition on the match stays open.

[pilot]: https://github.com/DavideRossi/TinyRecursiveModels/blob/e5b6105d40b4ff3c3212f2390ffe798a57d76e63/looped_lm/extrap/README.md#L6006
[precheck]: https://github.com/DavideRossi/TinyRecursiveModels/blob/e5b6105d40b4ff3c3212f2390ffe798a57d76e63/looped_lm/extrap/README.md#L6743
[twobytwo]: https://github.com/DavideRossi/TinyRecursiveModels/blob/e5b6105d40b4ff3c3212f2390ffe798a57d76e63/looped_lm/extrap/README.md#L7025
[step4]: https://github.com/DavideRossi/TinyRecursiveModels/blob/e5b6105d40b4ff3c3212f2390ffe798a57d76e63/looped_lm/extrap/README.md#L7311
[indep]: https://github.com/DavideRossi/TinyRecursiveModels/blob/e5b6105d40b4ff3c3212f2390ffe798a57d76e63/looped_lm/extrap/README.md#L7634
[objective]: https://github.com/DavideRossi/TinyRecursiveModels/blob/e5b6105d40b4ff3c3212f2390ffe798a57d76e63/looped_lm/extrap/hint_pilot.py#L325-L328
[rules]: https://github.com/DavideRossi/TinyRecursiveModels/blob/e5b6105d40b4ff3c3212f2390ffe798a57d76e63/looped_lm/extrap/hint_data.py#L162-L181
