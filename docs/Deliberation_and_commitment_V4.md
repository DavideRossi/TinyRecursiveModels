# V4 · Does the feedback head need the committed action?

*Latent reasoning project · Experiment proposal · Draft 2 · 1 January 2027*

[Step 7][results] showed that the feedback head can use the observed type through the attention key alone. The question now is whether removing the type from the value is enough for the head to recover the chosen branch from the walker's deliberation.

Draft 3 of the [discussion][dc] left this arm out. Without the type in the value, the favorite might also lose its only route to the match, so a raw-state value would have confounded interference with that route. Variant 3 then learned the route through the key. A raw-state value now changes one thing.

The test applies only to greedy first walks, where the state fixes the action through an argmax. Under sampling, the same state can lead to either branch, and no reading of it can say which one was taken.

## Complete the comparison

After the failed walk X → A → A₁, $h_1$ is the state that chose A, $c_1$ is the embedding actually handed to the next hop, and $e_1$ encodes A's observed type. Keep the first key input $h_1+e_1$ in every variant. Only the first value input varies.

| Source of the value | Type added to the value | Type in the key alone |
|---|---|---|
| Deliberative state | V1 · $h_1+e_1$ | **V4 · $h_1$** |
| Committed action | V2 · $c_1+e_1$ | V3 · $c_1$ |

**V4 − V1** measures the gain from removing the type from the deliberative value. **V3 − V4** measures the remaining advantage of supplying the action explicitly. Report both differences by seed.

## Run and score

Train V4 from scratch alongside V1 and V3 in the same jobs, as paired controls. Use the existing V2 results for context. Follow [Step 7][design] for both frozen walkers, long s0 and s1, with three head seeds each. Keep the greedy first walk, the keys, the later entries, the oracle requirement, independent merges, batch order, initialization procedure, 10,000 steps and $J_{\mathrm{new}}$ at $H=0.99$.

- **A check.** V1 and V3 reproduce Step 7's cells: bit for bit where the device matches Step 7's, within 0.005 in expected success otherwise.
- **Primary.** On each walker, at least two of three seeds must each reach 70% expected two-attempt success and lose at least $G/2$ on matched retries when the favorite is disabled. $G$ is the gain from favoring A while avoiding A₁. The thresholds are 10.64 and 13.82 percentage points on s0 and s1.
- **Conditioning.** Run the [favorite swap][swap] on every seed. For the same failed walk and observed type, exchange the full favorite distributions between matching and mismatching requirements. Keep each avoid distribution fixed. On s1, swapping must reduce the probability of reaching either B leaf on mismatches by at least 5.08 points in at least two of three seeds. Report s0 separately.

**Reported, as in Step 7,** to tell apart the ways V4 can fail. Variant 1 showed that an unreliable value can stop the favorite from conditioning at all. So a weak V4 could fail at reading A from the value, or at learning the key route.

- **The key-only flip** in every cell: the change in the favorite's mass on A when the observed type is flipped in the keys alone.
- **The favorite's mass on A** on matched and on mismatched failures.
- **Close calls:** the favorite's mass on A and the matched retry success, split by whether the coin fires under (empty, A₁).
- **Where the head reads A,** on every seed of V4 and V3. At evaluation, permute one value at a time across the matched failures, holding the keys fixed: first the first decision's value, then $h_2$'s. Compare the drops in the favorite's mass on A. The head could read A from $h_1$ or switch to $h_2$, where [A is already recoverable][next].

## Predictions before training

The [Step 6 probe][probe] recovered A from raw $h_1$, in the setting V4's value is read in, on 88–91% of trees. Its error rate was about 21% where the coin fires and below 1% elsewhere.

1. **A check.** V1 and V3 reproduce Step 7, as above.
2. **Partial recovery.** On each walker, at least two of three seeds show both a gain of at least 3 points over V1 and a gap of at least 2 points below V3 in expected two-attempt success, in the same seed.
3. **Long s1.** V4 misses the primary criterion on long s1. Close calls are more common there (the coin fires on 56% of score trees, against 43% on long s0), and the probe reads lower (0.877 against 0.909). No prediction on long s0.
4. **Close calls.** On both walkers, averaged over seeds, V3's advantage over V4 in the favorite's mass on A on matched failures is larger where the coin fires than where it doesn't, by at least 0.05.
5. **Conditioning.** V4 meets the secondary criterion on long s1, with low to moderate confidence. The swap loss roughly tracks how much more mass the favorite puts on A on matched failures than on mismatched ones. That gap was about zero for V1, whose favorite was the same on both kinds, and about 0.94 for V3, whose loss was about C. A V4 that recovers partially and conditions through the key should lose more than C/2.

## Readings, fixed now

Per walker:

| Result | Reading |
|---|---|
| **V4 approaches V3:** V3 − V4 below 1 point in at least two of three seeds | For greedy walks, the type in the value was the whole problem. The deliberative state names the chosen branch well enough, and the explicit handoff is redundant here. The value permutations say whether the head reads A from $h_1$ or from $h_2$. |
| **V4 stays near V1:** V4 − V1 below 3 points in at least two of three seeds | Removing the type is not enough, and the committed action is needed. The key-only flip says whether the key route was learned. |
| **Otherwise: partial recovery** | Both the type in the value and the deliberation cost something. The committed action supplies the rest. |

Any other pattern is recorded and examined before it is read.

[results]: https://github.com/DavideRossi/TinyRecursiveModels/blob/2fb4a4924cd5d25504471896ec172112cf53bf0d/looped_lm/extrap/README.md#L10037-L10115
[dc]: https://github.com/DavideRossi/TinyRecursiveModels/blob/2fb4a4924cd5d25504471896ec172112cf53bf0d/docs/Deliberation_and_commitment.md
[design]: https://github.com/DavideRossi/TinyRecursiveModels/blob/2fb4a4924cd5d25504471896ec172112cf53bf0d/looped_lm/extrap/README.md#L9726-L9782
[swap]: https://github.com/DavideRossi/TinyRecursiveModels/blob/2fb4a4924cd5d25504471896ec172112cf53bf0d/looped_lm/extrap/README.md#L9784-L9800
[probe]: https://github.com/DavideRossi/TinyRecursiveModels/blob/2fb4a4924cd5d25504471896ec172112cf53bf0d/looped_lm/extrap/README.md#L8814-L8834
[next]: https://github.com/DavideRossi/TinyRecursiveModels/blob/2fb4a4924cd5d25504471896ec172112cf53bf0d/looped_lm/extrap/README.md#L10132-L10146

## Follow-up after training

*1 January 2027 · Post hoc interpretation*

**Most of V4's gain on long s1 came from switching branches.** Only long s1 met the rule for partial recovery. V4 reached 65.6% on s0 and 65.5% on s1, while V3 reached 72.8% and 72.9%. Wrong-type retries accounted for more than three quarters of the 6.7 points V4 gained over V1 on s1. When A was right and A₁ faulty, the favorite added only 2.5 percentage points to matched retry success on s1, against 26.1 for V3.

The conditioning prediction missed. V4's swap losses on s1 were 5.01, 5.38 and 1.59 points against a 5.08-point threshold. The first two seeds responded strongly to the type flip, but only one cleared the swap threshold. See the [experiment record](https://github.com/DavideRossi/TinyRecursiveModels/blob/98a7293fc83114392515ab85df19a41a6a7302c7/looped_lm/extrap/README.md#L10316-L10444) for all five predictions and the [results overview](Hintable_walker_results.md#what-v4-recovered) for the comparison across walkers.
