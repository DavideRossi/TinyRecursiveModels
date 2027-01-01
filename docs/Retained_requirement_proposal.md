# V3 + C1 · Can the walker revise a choice using a retained requirement?

*Latent reasoning project · Experiment proposal · Draft 2 · 1 January 2027*

After X → A → A₁ fails, the head must decide whether to keep A and avoid A₁, or avoid A and switch branches. [V3][step8] passed on both walkers with an oracle supplying the required type. **Does replacing the oracle with C1's learned memory cost V3 more than it costs the stage A reconstruction?**

We will also check whether the favorite still helps and responds to the requirement. Two records can incur the same cost while supporting very different retry behavior.

## Four conditions in six jobs

| Failed walk's record | Oracle requirement | Retained requirement |
|---|---|---|
| Stage A reconstruction | A·O | A·C1 |
| Walker's own record, V3 | V3·O | **V3·C1** |

Only V3·C1 is new. The [oracle][req] adds the required type's embedding directly to the outer state. C1 uses a separate stage A walk. The experiment adds the required type to a visited step and C1's frozen merge produces the retained state $o'$. Both records still receive A's observed type after commitment.

In V3 the first key uses the decision state plus the observation, $h_1+e_1$. Its value is the actual handoff $c_1$. Later entries stay unchanged. [Earlier flips][flips] showed that the stage A favorite with the oracle used the observation in the value. [Attention with C1][attn] suggests a similar route. We will test that directly.

Follow [step 8][design]. Use long s0 and s1 with three head seeds each. Train four independent head sets per job on the same trees and batches, with paired seeds and the same initialization procedure as before. Keep the walkers and C1 frozen. Keep the greedy first attempt, independent merges for the two slots, the main arm, 10,000 steps and $J_{\mathrm{new}}$ at $H=0.99$.

## What counts as a result

**Reproduction.** Compare A·O and A·C1 with [step 6][stepA], and V3·O with [step 8][step8]. Expect bit-for-bit reproduction on matching devices. Otherwise allow 0.005 in expected overall success. Flag misses and check whether they change any conclusion.

**Primary comparison.** Let $S$ be expected two-attempt success at H. Within each job compute

$$
\Delta_A=S_{A,O}-S_{A,C1},\qquad
\Delta_{V3}=S_{V3,O}-S_{V3,C1},\qquad
D=\Delta_{V3}-\Delta_A.
$$

Report all three paired values of each quantity and their means separately for each walker. Use unrounded values to classify the mean of $D$. Flag opposing seed effects that cancel in the mean.

| Mean difference in C1 cost | Interpretation |
|---|---|
| Within ±1 percentage point, inclusive | Practical parity on this walker |
| Above +1 point | V3 pays more for replacing the oracle |
| Below −1 point | V3 pays less for replacing the oracle |

**Usefulness.** For each condition and walker, at least two of three seeds must each reach 70% overall and lose at least $G/2$ on matched retries when the favorite is disabled. $G$ is the gain from adding “favor A” to “avoid A₁”. The drop thresholds are 10.64 points on s0 and 13.82 on s1. Flag margins within 0.4 points of either line.

**Conditioning.** Run the [favorite swap][swap] in every seed. For the same failed walk and observed type, exchange the full favorite distributions between opposite requirements. Keep each avoid distribution fixed. On s1, at least two seeds must lose 5.08 points or more in the probability of reaching either B leaf on mismatches. This is half the collision cost of favoring A while avoiding it. Report s0 separately.

Report parity, usefulness and conditioning separately. To assess composition, show whether V3·C1 retains a useful favorite on both walkers and passes the s1 swap test. List the seeds that pass both checks on s1. A parity result alone leaves that question open.

## Two diagnostics without further training

### Can C1 recognize a single observed type?

C1's [frozen readout][reader] chose the required type from two candidates on [99.9–100% of visited pilot trees][pilot]. A correct ranking within each tree can coexist with overlapping match and mismatch scores across trees.

Keep the two-candidate check. For each visited tree, evaluate all four requirement and observation pairs. Give the frozen readout only the observed type and retain its **raw score before softmax**. A one-candidate softmax always returns one.

Choose one threshold per walker on the check set to maximize balanced accuracy. Predict a match at or above the threshold. Freeze it before evaluation. Report the threshold, ROC AUC pooled across score trees, and balanced accuracy on that same score set. If ranking is strong but the fixed threshold performs poorly, check for variation in the scale of the scores across trees.

### Where does the head use the requirement?

For every condition, pair the two requirements on the same failed walk with the same observed type. Let $o'$ be the original state and $\tilde{o}'$ its counterpart. Keep the record, outcome and weights fixed. Run both directions through the [feedback head][head].

| Evaluation | Query input | State supplied to gate and residual |
|---|---|---|
| Original | $o'$ | $o'$ |
| Query only | $\tilde{o}'$ | $o'$ |
| Gate and residual only | $o'$ | $\tilde{o}'$ |
| Both | $\tilde{o}'$ | $\tilde{o}'$ |

Recompute attention and feedback for the selected query. Always feed the resulting feedback into the gate. The last row must reproduce the ordinary opposite-requirement output. Report changes from the original in each head's attention on entry 1 and the favorite's probability on A, separately for matches and mismatches. If the query swap alone reproduces most of the full change, the query carries much of the effect. A large response to the complementary swap points to the gate or residual. The effects can interact.

Keep the complementary observation flips with the requirement fixed. Flip the type in the key alone in all four conditions and in the value alone for stage A. Report the favorite's probability on A by failure kind, and split matched probability and retry success by whether the coin fires under (empty, A₁).

## Where the cost falls

For each record, let $\Delta M$ and $\Delta U$ be oracle minus C1 in matched and mismatched retry success. $U$ already includes the one-half chance of finding the working leaf under B. The [per-tree score][score] is $(1+M+2U)/4$. To reconcile the two contributions with [overall scoring][overall], multiply each by $q$, the share of visited valid trees in the scoring denominator.

$$
\Delta=q\,\Delta M/4+q\,\Delta U/2,\qquad
q=\frac{N_{\mathrm{visited}}}{N_{\mathrm{visited}}+N_{\mathrm{invalid}}}.
$$

## Predictions before training

The last column is a projection assuming **equal costs**, calculated as V3·O − A·O + A·C1 from the published per-seed scores in steps 6 and 8. Round only after averaging. The new comparison will use the controls trained in the same jobs.

| Walker | A·O | A·C1 | V3·O | V3·C1 projection |
|---|---:|---:|---:|---:|
| long s0 | 72.7% | 69.9% | 72.8% | 70.0% |
| long s1 | 72.2% | 70.3% | 72.9% | 70.9% |

1. The three reference conditions reproduce their earlier results.
2. Expect parity on both walkers, with low to moderate confidence. The clean handoff may give V3 a small advantage within that band.
3. V3·C1 passes the s1 swap test. Confidence is moderate. The earlier [independent C1 heads][stoch] lost 0.77–0.82 of the collision cost there.
4. V3·C1 passes the usefulness criterion on s1. Expect a borderline result on s0, with no pass or fail prediction there.
5. For V3, the matched contribution to the cost exceeds the mismatched contribution on average on each walker.

**Scope.** This tests whether learned retention and revision work together. The experiment still supplies both type embeddings. A later test could let the walker acquire the branch type after committing, then use the same operation to acquire the requirement. Sharing the merges is a separate question.

[step8]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L10316-L10363
[req]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L5873-L5881
[flips]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L10090-L10103
[attn]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L9323-L9374
[design]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L10149-L10217
[stepA]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L8997-L9010
[swap]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/hint_stoch.py#L582-L611
[reader]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/retention.py#L185-L188
[pilot]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L6030-L6032
[head]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/hint_pilot.py#L270-L298
[score]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/hint_pilot.py#L423-L433
[overall]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/hint_learned.py#L1202-L1217
[stoch]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dc8b124b6eeed1fdb5b7f53b5d68516549c53679/looped_lm/extrap/README.md#L8366-L8403
