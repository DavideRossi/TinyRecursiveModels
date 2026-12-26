# Did the uniform head have no reason to use the favorite?

*Latent reasoning project · Discussion draft 4 · 26 December 2026*

**Proposal.** Before changing how the feedback head is trained, find out why
the uniform pilot's head never used the favorite slot. First, measure on the
saved heads what the training objective rewards: favoring B on every failure,
and favoring B on matches only. Then resume each uniform head for 10,000 more
steps, twice: once as saved, once with only the favorite's projection
re-initialized. If only the reset run learns the favorite, the saved favorite
was stuck. If both do, the pilot stopped too early. If neither does,
something blocks it, possibly the favorite's ability to use the match at all.

Names follow the hybrid walker proposal: the tree is X; B and C under X; D, E
under B; F, G under C. The first attempt is X → B → D. The README calls these
X; A, B; A₁, A₂; B₁, B₂.

## What the pilot showed

With the uniform walker and C1's merge, the head reached 0.600 / 0.598 / 0.605
overall ([pilot]). It used only the disfavorite slot: avoid D on a match,
avoid B on a mismatch (B was the disfavorite's top name in 87–92% of
mismatched conditions). The keep revision on a match, favor B and avoid D,
appeared in 0.000–0.002 of trees, and disabling the favorite changed nothing
([favorite]). That is the avoid-only policy, with a ceiling of 62.5%; using
both slots would reach 75%.

With the oracle in place of C1's merge, the head never told matches from
mismatches (0.496–0.497; the match probe on o″ 0.50) and avoided D everywhere.

## Is "no incentive" enough?

Take one failure and ask what a hint changes, given the rest of the head's
policy. The slope below is the change in log retry success per unit of
probability moved from empty to that hint, averaged over failures (a third
matches, two thirds mismatches).

"No incentive" is the full answer in three places:

- **The deterministic walker.** Its retry replays B, so favoring B changes
  nothing: slope 0. Both deterministic heads left the favorite empty or
  repeated the disfavorite's node.
- **The uniform oracle head.** It never told matches apart and avoids D
  everywhere. Favoring B then doubles a matched failure's retry (½ → 1) but
  sends every mismatched failure down the wrong branch (¼ → 0): slope −⅓.
- **The uniform C1 head early in training.** Before it compares types, the
  same arithmetic gives −⅓ ([reading]).

The C1 head at the end of training is different: it compares types, and its
disfavorite names B on a mismatch. By the collision rule, a node named in
both slots goes to the disfavorite, so favoring B is harmless on a mismatch.
With the hints at their argmax, the incentive matches the one the disfavorite
learned from at step 0:

| | "Avoid D", step 0 | "Favor B", end of training, argmax hints |
|---|---|---|
| Matched failure (a third) | ¼ → ½ | ½ → 1 |
| Mismatched failure (two thirds) | ¼ → ¼ | ½ → ½ |
| Slope | +⅓ | +⅓ |
| Probability when the incentive appeared | 1/2049 | 1/2049, unless it had fallen |
| Learned? | Yes: past the constant policy's 0.50 by step 2,500 (s0) | No: 0.595–0.603 from step 6,000 to 10,000 (s0) |

The objective ([objective]) sees probabilities, not argmax hints. On a
mismatched failure whose disfavorite puts probability b on B, the rest of its
mass leaves the favorite free to send the retry down the wrong branch, and
favoring B has slope −(1 − b)/(1 + b). On a matched failure, favoring B
doubles the retry's success for any disfavorite the head actually uses (D, B
or empty): slope +1. What the head gains therefore depends on whether it
favors B everywhere or only on matches:

| Disfavorite's probability on B, mismatches | 1 | 0.8 | 0.5 | ⅓ | 0.2 |
|---|---:|---:|---:|---:|---:|
| Favoring B on every failure | +0.33 | +0.26 | +0.11 | 0 | −0.11 |
| Favoring B on matched failures only | +0.33 | +0.33 | +0.33 | +0.33 | +0.33 |

Favoring B everywhere is discouraged once b falls below ⅓. Favoring B on
matches only is rewarded whatever b is, and the C1 head can tell matches
apart: the match reads from its o″ with a probe at 0.93–0.94 ([probes]). So at
the end of training there was an incentive for a favorite that conditions on
the match, and the head faced it for at least the last 4,000 steps without
moving.

"No incentive" survives in one precise form. If the favorite can't make its
choice depend on the match, the only direction it can move is "favor B
everywhere", and with a soft disfavorite that direction is discouraged. That
is explanation 3 below; whether the favorite can exploit the match is one of
the questions this check is for.

## Three explanations

1. **The saved favorite was stuck.** At some point its probability on B fell
   far below 1/2049; the softmax gradient on a class scales with that
   class's probability, so the incentive barely registered. The README's
   untested reading names a cause: the early −⅓ push. The continuations can
   show that the saved weights were stuck, not when or why they got that way.
   Two things work against it: AdamW rescales small gradients, and its weight
   decay (0.1 at a learning rate of 1e-3) shrinks the favorite's W_q and W_k by
   about e⁻¹ over 10,000 steps when nothing opposes it, pulling the slot back
   toward uniform.
2. **Too little training.** The probability didn't fall far; the favorite just
   needed more steps than were left. The first table argues against this, but
   Adam's state and the shared merge make the two phases less alike than the
   table suggests.
3. **The favorite can't use the match.** Its projection reads only o″,
   through a bilinear score ([projections]). To name B on matches and not on
   mismatches, o″ must carry B in a form that differs between the two. The
   merge can produce one: its attention queries come from o′, which carries
   the required type, and h₁ carries B's type. The disfavorite already relies
   on match-dependent content (B on a mismatch, D on a match). But the merge
   may carry B only where the disfavorite needed it, on mismatches. The linear
   probe for B on o″ was 0.52–0.54 (chance 1/7), pooled over all trees.

## Check 1: what the objective rewards, on the saved heads

The pilot's checks logged only overall success, the matched groups and the
loss ([checks]), so the favorite's probabilities during training are lost.
The final checkpoints keep the heads and the optimizer state ([save]).

From each uniform main head set (C1 and oracle, three seeds), on the pilot's
2,000 held-out trees (all 16 combinations, the 12 failures each), compute for
each failure, from the existing 49-pair table:

- **R_f:** the retry's success with the favorite's class fixed at f, averaged
  over the current disfavorite distribution and the targets (E on a match; F
  and G on a mismatch). R = Σ_f p_f R_f and J = log R, as in training.
- **The slope:** (R_B − R_∅)/R, for moving probability from empty to
  favoring B.
- **The logit gradient:** ∂J/∂z_B = p_B (R_B/R − 1), with z_B the favorite's
  score for B.

The head's input depends only on the tree and the condition (required type,
observed type), so a tree's 12 failures reduce to its four conditions,
weighted 2 per match and 4 per mismatch. Trees whose requirement walk missed
the marked edge are left out, as in the pilot. Where R < 10⁻⁶ the slope is
unstable: those conditions are left out and counted.

Report the means on matched and on mismatched failures, and two summaries:
- **favoring B everywhere:** the average weighted ⅓ and ⅔;
- **favoring B on matches only:** ⅓ times the matched mean.

Also report:
- p_B as a multiple of 1/2049, on each kind of failure: the arithmetic mean
  (what enters the mean gradient), with the geometric mean beside it, and the
  ratio of the arithmetic means between the two kinds;
- the disfavorite's probability on B on mismatched failures, and on D on
  matched ones.

The same quantities are computed again on check 2's final weights, on the same
trees, for a before-and-after comparison.

**Probe B's identity in o″,** split by match status: the pilot's ridge probe,
fit on even trees and scored on odd. The linear probe understates what a
projection reads (the deterministic heads named B in 0.96–0.99 of mismatched
trees with the probe at 0.55–0.59), so a low value is weak evidence for
explanation 3. A high value on matched failures rules out the version where
the merge doesn't carry B there.

**How to read it.** Check 1 is a diagnostic; check 2 runs whatever it shows.
- A positive matched slope with a tiny logit gradient on matched failures is
  the signature of a stuck favorite.
- p_B about equal on matched and mismatched failures means the favorite
  doesn't condition on the match at all.
- A negative "everywhere" slope means the favorite's unconditional direction
  is still pushed away from B, which can hold it down even in the continue
  arm.

## Check 2: continue against reset

For each seed, two continuations of the uniform main head sets (C1 and
oracle), 10,000 more steps each:

- **Continue:** weights and optimizer state as saved. The pilot's learning
  rate is constant after warmup ([lr]), so this is the pilot trained to 20,000
  steps.
- **Reset:** the same, except that the favorite's projection (its RMSNorm,
  W_q, W_k and empty vector) restarts as at step 0: the pilot's own initial
  values for that seed, no optimizer state, and the pilot's 200-step warmup,
  applied to those parameters only.

Both empty vectors live in one parameter with one AdamW step count ([slots]).
In both arms, split it into the favorite's and the disfavorite's, carrying
each row's saved moments and the step over, before any reset. The arms then
differ only in the favorite's projection.

**Why there is no arm that resets only the optimizer state:** the pilot's
AdamW uses β₁ = 0.9 and β₂ = 0.95. After 100 steps the saved moments carry
weights of 0.9¹⁰⁰ ≈ 3·10⁻⁵ and 0.95¹⁰⁰ ≈ 0.006, so the continue arm clears its
own optimizer history within about a hundred steps. Over 10,000 steps, an arm
that clears it at the start would be the continue arm. For the same reason,
neither the state dropped in the reset arm nor its 200 steps of warmup can
explain a difference between the arms at the end; only the weights can.

Everything else stays as in the pilot ([settings]): the original mix, the
uniform walker's exact table, batch 128, AdamW at 1e-3. Both arms see the same
batches (the stream from step 10,000 on). The second merge and the
disfavorite keep training in both arms, so the merge can start carrying B on
matched failures if the favorite's gradient asks for it. Log check 1's
quantities, the retry's success on each kind of failure and overall success
at the restart, after 100 steps and every 500 steps after that. Score the
final weights as in the pilot, with the slot ablation. Cost: three jobs of
four head sets, each under the pilot's 22–23 minutes on an L40S.

## The decision rule and the predictions

Set before results. Hints are scored at their argmax with uniform retries.

**The criterion.** An arm passes if at least two of three C1 seeds each meet
all three conditions:

- the retry's success on matched failures reaches ≥ 0.75 (the pilot's C1
  head: 0.456–0.462; avoiding D alone gives ½, the keep revision 1);
- the retry's success on mismatched failures stays at or above that seed's
  pilot value minus 0.03: the pilot's C1 values are 0.472 / 0.468 / 0.480, so
  the thresholds are 0.442 / 0.438 / 0.450 (for the oracle, 0.221 / 0.220 /
  0.221, a nearly empty condition). This guards against favoring B and
  avoiding D everywhere, which solves every match and fails every mismatch;
- disabling the favorite lowers overall success by ≥ 0.05. Under uniform
  retries this nearly follows from the first condition, since nothing but
  favoring B lifts a matched failure above ½; it is kept as a check.

| Continue | Reset | Reading | Next |
|---|---|---|---|
| Fails | Passes | The saved favorite was stuck, in its weights | Fresh training with the favorite's probability logged from step 0 shows when and why |
| Passes | Passes, with p_B at the restart below a tenth of 1/2049 | Stuck, then freed within the extra steps (by the gradient or by weight decay) | As in the first row |
| Passes | Passes, with p_B at the restart at least a tenth of 1/2049 | Too little training | Longer training; the mix doesn't matter |
| Fails | Fails | Blocked, most likely because the favorite can't use the match | Check 1's probe split and its per-kind probabilities say where; reweighting won't help |
| Passes | Fails | None of the three: the saved state helped | Record it and look before reading anything |

p_B at the restart is check 1's arithmetic mean on matched failures, C1,
read in at least 2 of 3 seeds. Weight decay alone can free a stuck favorite
in the continue arm (see explanation 1), which is why the second row splits
on it.

The rule reads the C1 head sets. The oracle head sets are a control for
conditioning: their o″ carries no match (probe 0.50), so their favorite can
only favor B everywhere, which costs (−⅓ with their constant avoid D). It
should stay unlearned in both arms. If the oracle improves, check whether it
learned to tell the types apart before reading anything.

**My predictions:**

- **Check 1, C1:** the "everywhere" slope is positive in all three seeds,
  with the disfavorite's probability on B on mismatched failures ≥ 0.8 on
  average; p_B on matched failures (arithmetic mean) is below a tenth of
  1/2049. The probe split and the ratio of p_B between the two kinds of
  failure are readings, with no prediction.
- **A sanity check, not a prediction:** the matched slope is ≥ 0.9 in all
  three seeds. It is nearly an identity, holding whenever the favorite sits on
  empty.
- **Check 1, oracle:** the "everywhere" slope is negative in all three seeds.
- **Check 2, C1:** continue fails and reset passes. The reset arm also
  reaches ≥ 0.70 overall (a prediction, not part of the criterion).
- **Check 2, oracle:** neither arm passes.

Confidence is moderate: AdamW works against a stuck favorite, and a favorite
that can't use the match is a live alternative.

## What follows

**If the saved favorite was stuck,** the next step is fresh training, which
can show when the favorite sank and test a fix. Compare the original,
balanced and reversed failure mixes, with the favorite's and the
disfavorite's probabilities logged from step 0. A generic fix is the one to
want. The reversed mix (matches weighted 2, mismatches ½) gives avoiding B a
slope of −⅓ at the start, the same push that sank the favorite, so the
prediction for it is the mirror image: the favorite learned, the mismatch
revision lost. Balanced classes give both B hints a zero slope, and need
nothing from this tree. Reweighting can't change where a head that compares
types ends up, only the path it takes.

**If the favorite can't use the match,** the mix doesn't matter for the
favorite, and the question becomes architectural: how the merge and the
projections let a slot's choice depend on the match. The hybrid walker
proposal's other question remains in any case: whether hints learned from the
neural walker's own records transfer back to that walker.

**Scope.** This concerns how the named-hint head trains against a walker that
doesn't replay its first attempt. The trap exists only there: with the greedy
learned walker, favoring B costs almost nothing on a mismatch, because the
walker returns to B anyway. A retry that doesn't replay is the realistic case
for a model that samples, which is why this is worth settling. It leaves open
whether the hint channel should be designed by hand at all.

[pilot]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/README.md#L6002
[favorite]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/README.md#L6030
[reading]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/README.md#L6066
[probes]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/README.md#L6078
[projections]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/README.md#L5917
[settings]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/README.md#L5935
[objective]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/hint_pilot.py#L325-L328
[checks]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/hint_pilot.py#L733-L735
[save]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/hint_pilot.py#L635-L642
[lr]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/hint_pilot.py#L577-L578
[slots]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/hint_pilot.py#L252-L255
