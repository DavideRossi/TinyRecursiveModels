# Why did the favorite go unused?

*Latent reasoning project · Proposed changes to the pre-check · 26 December 2026*

Keep the uniform pilot and its original failure mix. After a failed
`X → B → D` walk, **could the head still learn to favor B when B had the
right type?**

## 1. Measure the incentive before resuming training

On mismatches, [87–93%][pilot] measures how often B ranked first in the
disfavorite slot. The [training objective][objective] depends on how much
probability B received. Only the probability assigned to avoiding B
protects the head from favoring the wrong branch.

For each failure, use the existing 49-pair table. Let $R_f$ be retry success
with favorite $f$ fixed, averaged over the current disfavorite distribution
and possible targets. Write $p_f$ for the favorite probabilities,
$R=\sum_f p_f R_f$ and $z_B$ for B’s favorite logit. Compute both slopes
for $J=\log R$ before averaging.

| What changes? | Effect on log success |
|---|---|
| Move probability from an empty hint to favor B | $(R_B-R_{\emptyset})/R$ per unit of probability |
| Increase B’s favorite logit | $\partial J/\partial z_B=p_B(R_B/R-1)$ |

On 2,000 held-out trees per seed, report means separately for matches
and mismatches, then weight them ⅓ and ⅔. Include $p_B$ relative to
$1/2049$ and the probability of avoiding B. A positive first slope with
a tiny logit gradient would be consistent with suppression.

**Probe B’s identity in `o″` before training resumes.** Split held-out
accuracy by match status. The pooled 52–54% could hide poor access to B
precisely when the favorite needs it.

## 2. Separate optimizer history from projection weights

From each C1 and oracle checkpoint, run three paired continuations for
10,000 steps on identical batches. Keep the pilot learning rate and
continue training the merge and disfavorite in every arm.

| Arm | Favorite projection | Its AdamW moments and step |
|---|---|---|
| Continue | Keep | Keep |
| Reset optimizer only | Keep | Clear |
| Reset projection | Reinitialize | Clear |

The [two empty vectors][slots] share one parameter and AdamW step.
Split them in all arms, preserving each row’s saved moments and step
before applying resets. Log the diagnostics at restart, after 100 steps
and every 500 steps thereafter.

## 3. Require a useful favorite

Always favoring B and avoiding D solves every match and fails every
mismatch. Score argmax hints with uniform retries. An arm passes if
**at least two of three C1 seeds each meet all three conditions**.

- Retry success on matches reaches at least 0.75.
- Retry success on mismatches stays at or above that seed’s pilot score minus 0.03.
- Disabling the favorite reduces overall two-attempt success by at least 0.05.

Keep 0.70 overall as a prediction. If the oracle improves, recheck whether
it learned to distinguish the types before interpreting its slope.

## 4. Interpret the continuations

| Result | What it supports |
|---|---|
| Continue passes | Extra training suffices. If resetting hurts, the saved state was useful. |
| Continue fails, optimizer-only reset passes | Clearing the favorite’s optimizer history suffices. |
| Only the projection reset passes | Reinitializing the weights helped beyond clearing optimizer history. |
| No arm passes | Late resets were insufficient. Use the probe and gradients to guide fresh training. |

These runs cannot establish when suppression began. Fresh training can
still compare the original, balanced and reversed mixes. The hybrid
experiment separately tests whether hints learned from a neural walker’s
own choices transfer back to that walker.

[pilot]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/README.md#L6002
[objective]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/hint_pilot.py#L325-L328
[slots]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b93e163014295fb5555de40f8877543af08e3fe8/looped_lm/extrap/hint_pilot.py#L252-L255
