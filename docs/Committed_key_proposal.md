# V5 and V6 · What does the first key need?

*Latent reasoning project · Experiment proposal · Draft 2 · 1 January 2027*

After a failed walk through A, the feedback head must decide whether to keep A and try its other child, or abandon A. The requirement tells it what to look for. Which entry it reads is chosen by the keys. **Does the first key need the walker's deliberation, the action it committed to, or only the observation?**

[Step 9][step9] replaced the oracle with C1's retained requirement. V3 paid about twice what the stage A record paid: 5.05 and 4.21 points of expected overall success on average, against 2.85 and 2.08, with the difference positive in every seed. C1's memory still separates matches from mismatches almost perfectly: its frozen readout reached a [ROC AUC of 0.994–0.997][diag1] from the observed type alone. So the extra cost lies in how V3 reads the requirement, not in what C1 keeps.

## Where the extra cost appeared

The following is read after the fact, from step 9's recorded [retries][retries] and [favorite-off drops][useful].

- **The largest part appeared with the favorite turned off.** With only the avoid distribution, the two oracle cells succeeded on matched retries about equally often (0.69–0.77). With C1, V3 fell to 0.62–0.67, against 0.66–0.74 for the stage A record. In overall success, that part is about 54% of V3's extra cost on long s0 and 38% on long s1. Mismatched retries account for about 30% on each walker, and the favorite's own contribution on matched retries for the rest.
- **The avoid slot switches through attention in both records.** On mismatched failures its h₁ head attends to entry 1; on matched failures it shouldn't. In V3·C1 that head put 0.076–0.099 of its attention on entry 1 on matched failures, against 0.018–0.046 in A·C1 ([attention][attn]). With the oracle the leaks were 0.015–0.033 in V3 and 0.005–0.012 in the stage A record. Entry 1's value in V3 is the clean action c₁, so a leak there tells the avoid slot to avoid A on a retry that should keep it.
- **The two C1 cells differ in their first key.** Attention depends only on the query and the keys. Both C1 cells build the query from C1's o′, but their first keys differ. The stage A record's h₁ is a clean copy of A. V3's h₁ is the walker's deliberation, from which B, the branch it turned down, [reads at 0.73 and 0.61][deliberation].

**A possible account, untested.** The switch needs a margin between the query and the key. The oracle's query is strong enough to switch cleanly over either key. C1's softer query switches cleanly over a clean key but leaks over a deliberative one.

## Three first keys

| Variant | First key | First value | Requirement sources |
|---|---|---|---|
| V3 | $h_1+e_1$ · deliberation and observation | $c_1$ | Oracle and C1 |
| **V5** | $c_1+e_1$ · commitment and observation | $c_1$ | Oracle and C1 |
| **V6** | $e_1$ · observation alone | $c_1$ | Oracle and C1 |

V5 adds $e_1$ to $c_1$ as V3 adds it to $h_1$: $c_1+\mathrm{rms}(c_1)\,\mathrm{unit}(E(\text{type}))$. V6 uses V5's observation term alone, with the same key normalization. After the head's normalization, V6's first key is the same for every tree with the same observed type. Both new keys omit the walker's deliberation at the first decision. Both keep the actual handoff $c_1$ as the value and all the walker's later states.

Six head sets per job: V3, V5 and V6, each with the oracle and with C1. V3 is the paired control. Everything else follows [step 9's protocol][design]: the keys of entries 2 and 3, the outcome entry, independent merges, the main arm, $J_{\mathrm{new}}$ at $H=0.99$, the batches, the initialization procedure, 10,000 steps, and C1's o′ recomputed by its frozen merge. Six jobs, long s0 and s1 with three head seeds each, on any GPU with the device recorded. Step 9's stage A scores serve as historical references, with device differences flagged.

## Permute the commitment in V5's key

At evaluation, freeze the trained V5 heads for both requirement sources and change **only the action in the first key**.

1. Reuse [step 8's permutation procedure][perm] across the visited score trees: five derangements, with the same donors across conditions and replicates. Each tree receives another tree's commitment, rescaled to the recipient's original commitment RMS.
2. Keep the recipient's observation term, first value, requirement and the rest of the record fixed. Verify that the identity permutation reproduces both hint distributions exactly; otherwise the job writes no result.
3. Report normal minus permuted expected success, and the change in each slot's probability on the original A. Split retries by match and mismatch. Give the mean and range across draws, and the share of donors naming the same A.

V6 tests whether the head can learn without the action in the key. The permutation tests whether a trained V5 uses the action's identity. A drop would suggest that V5 relies on consistency between the key and the rest of the record.

## What counts as a result

**Reproduction.** V3·O and V3·C1 reproduce step 9: bit for bit where the device matches, within 0.005 in expected overall success otherwise. Flag any miss and check whether it changes a conclusion.

**The gains.** Let $S$ be expected two-attempt success at H. For each new variant $v$ (V5 and V6), within each job and seed:

$$
g_{C1}=S_{v,C1}-S_{V3,C1},\qquad g_O=S_{v,O}-S_{V3,O},\qquad E=g_O-g_{C1}.
$$

$g_{C1}$ and $E$ are the primary reads. $E$ equals the change in the cost of C1 relative to V3: a negative $E$ means $v$ pays less for C1. $g_{C1}$ comes first because a smaller cost could also come from a weaker oracle score. Also compare V6 with V5 directly, under each requirement source. Report every per-seed value and each walker's mean, from unrounded values. A mean within ±1 point (inclusive) counts as parity. Flag opposing seed effects: one seed above +1 point and another below −1.

**Usefulness and conditioning,** as in step 9, for every cell. The swap test is read on long s1.

**Reported:**

- each variant's cost of C1 against step 9's stage A cost, as a historical comparison across jobs;
- matched retry success with the favorite off, per cell;
- the avoid slot's mass on A on matched failures, per cell: the direct measure of the leak;
- attention on entry 1 per merge copy and feedback head, by kind;
- each cost split three ways: matched retries with the favorite off, the favorite's contribution on matched retries, and mismatched retries;
- the requirement swaps (query alone, gate and residual alone, both), with step 9's checks;
- the key-only flip in every cell, and the coin split.

## Predictions before training

1. **Reproduction.** V3·O and V3·C1 reproduce step 9.
2. **Oracle parity.** For V5 and for V6, the mean of $g_O$ lies within ±1 point on both walkers.
3. **V5 helps with C1.** The mean of V5's $g_{C1}$ is at least +1 point on both walkers.
4. **V6 at least matches V5 with C1.** The mean of $S_{V6,C1}-S_{V5,C1}$ is at least −1 point on both walkers. This is the prediction held with the lowest confidence.
5. **The permutation has little effect.** For V5 under both sources, the mean drop in expected success is at most 1 point, and each slot's probability on the original A changes by at most 0.05 on average, on both walkers.
6. **Conditioning.** V5·C1 and V6·C1 pass the swap test on long s1.

No prediction is made on the usefulness verdicts.

## Readings, fixed now

Per walker and per new variant:

| Result | Reading |
|---|---|
| $g_{C1}$ at least +1 point, $g_O$ within ±1 | Removing the deliberation from the first key helps with the retained requirement and costs nothing with the exact one. |
| $g_{C1}$ within ±1 point | This key does not remove V3's extra cost with C1. |
| $g_O$ at most −1 point | The deliberation in the key helped with the exact requirement. Any gain with C1 is read against that loss, through $E$. |

Between the two new keys, with C1:

| Result | Reading |
|---|---|
| V6 within ±1 point of V5 | The first key needs the observation, not the identity of the action. |
| V6 more than 1 point below V5 | The action's identity in the key helps. |
| V6 more than 1 point above V5 | The observation alone makes a stronger key, possibly because it has the whole key to itself. |

If the permutation breaks prediction 5, V5 uses the action's identity in its key. If neither V5 nor V6 gains with C1, the cause of V3's extra cost lies elsewhere, most likely in how the query reads C1's requirement. The favorite's value route (V2 with C1) or a different query input would come next.

Any other pattern is recorded and examined before it is read.

**Scope.** V6 gives the observation the entire key, so a win could reflect a stronger type signal. Both new keys give up the walker's states at the first decision and keep them at the later ones. If either works, the next question is whether the walker can acquire the observation itself after committing. The experiment still supplies it, along with the requirement's type.

[step9]: https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10779
[diag1]: https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10936-L10956
[retries]: https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10923-L10934
[useful]: https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10847-L10860
[attn]: https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10988-L11019
[deliberation]: https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L9674
[design]: https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10474-L10599
[perm]: https://github.com/DavideRossi/TinyRecursiveModels/blob/833e1a7f6d1f8dcce12f93fc9f614bab0ba42c38/looped_lm/extrap/README.md#L10220-L10233
