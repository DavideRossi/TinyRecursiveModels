# Can the walker acquire the observation after committing?

*Latent reasoning project · Experiment proposal · Draft 3 · 2 January 2027*

[V6][results] reached 71.6–72.0% expected two-attempt success with C1 in all six runs. The experiment supplied the type of the chosen branch A as the first key. **Can the same frozen walker look up that type and pass it to the existing feedback head?**

The whole experiment is evaluation: it uses step 10's saved V6 heads, C1 and the frozen hintable walkers (`blrW_long_s0` and `blrW_long_s1`), and trains nothing. It separates two questions: whether the walker **finds the right fact**, and whether feedback can **use the distribution over possible facts**.

## 1. A diagnostic: what V6's first value carries

*Reported, outside the decision.* This asks what V6 reads from its first value. Acquisition is testable whatever the answer.

Reproduce the saved V6 scores with both requirement sources. Repeat [step 10's five permutations][perm], this time replacing **only the first value** $c_1$ with another tree's commitment. Keep every key, the requirement, the later values and the retry tree fixed. The identity permutation must reproduce both hint distributions exactly. (Step 10 rescaled the donor's $c_1$ to the recipient's RMS. The head normalizes its values, so the rescaling has no effect here, but it keeps the procedure the same.)

| Failed attempt | Where to look for the donor's branch name |
|---|---|
| Right type, faulty leaf | Favorite slot |
| Wrong type | Avoid slot |

Measure the probability lost on A and gained on the donor's branch **on the raw 2,049 names, before off-tree names collapse to empty**. Exclude donors with the same A. Report signed and mean absolute changes, plus retry success by case.

- **The donor's name follows:** V6 retrieves the action from that entry.
- **A is lost and nothing follows:** the permutation disrupts without transferring.
- **A survives:** check the later values before attributing the retrieval to $c_1$.

## 2. Replace the supplied key with one lookup

Keep the original tree and walk unchanged. Prepare a separate lookup prompt in the walkers' [training format][format]: eight disjoint chains, each running from a branch through a middle node to its own terminal. Two chains are real: A → type(A) → terminal, and B → type(B) → terminal. The six distractor chains use other names for all three nodes. Shuffle the edges, apply the usual padding and filler, and list only the terminals as targets, each with its self-loop.

The distractors' middle nodes are not the two types. This keeps every node at one parent and at most one child, as in the chains of the training forests. The cost is that a wrong lookup can land on a name that isn't a type. The meaningful error, confusing A with B, returns the other type.

One part is outside training: the [training generator][forest] starts hintable walks only at forks with two or three children, while the lookup starts at a node with a single successor. Report how often iteration 1 copies the start, and how often iteration 2 retrieves the type given a correct copy. If copying fails, repeat with the correct first handoff forced, to isolate the hop. The original errors stay in the score.

After commitment, run [a separate query][walk] "Q: A ∅ ∅ ?" on the lookup prompt, starting at the branch the walker actually chose, with empty hints. Iteration 1 copies A; iteration 2 follows one edge. Only this query sees the lookup prompt. It sees neither the requirement nor product quality. Its output goes to the feedback head; the ongoing walk is unchanged.

Freeze all weights. Compare three first keys on the same trees, with $c_1$ still the value. Let $p$ be the walker's distribution at iteration 2 over the 2,048 names and ⊥. Use V6's frozen stage A embeddings, with ⊥ taking stage A's embedding of the ⊥ token, and V6's usual RMS scaling and normalization.

| First key | What it tests |
|---|---|
| Supplied type | The paired V6 reference |
| Embedding of the predicted top token | Can the walker retrieve the type? |
| Mean of the embeddings weighted by $p$ | Can feedback use the observation without decoding it first? |

Keep every error. A correct decoded lookup must reproduce V6's key exactly, so **all of the decoded key's loss comes from wrong lookups**, and that loss is bounded. For a fixed tree and type assignment, let $M$ be the chance of reaching A₂ on a match and $R$ the chance of reaching either B leaf on a mismatch. Averaging over the requirements and the working leaves gives the [two-attempt success][score]

$$
S = \frac{1+M+R}{4},
$$

which lies between ¼ and ¾, so an error can change it by at most 0.5. Each lookup serves both requirements of its tree and type assignment. With $\epsilon$ the error rate over the scored pairs of tree and type assignment,

$$
|S_{\mathrm{decoded}} - S_{\mathrm{supplied}}| \leq \epsilon/2.
$$

**98% accuracy therefore guarantees the one-point tolerance.** Report the exact error breakdown as well: per walker and seed, the number of errors, how many returned the other type, and the mean cost per error.

**The continuous key, by confidence.** For each walker, split the lookups into three groups: correct with a top probability of at least 0.99, correct below 0.99, and incorrect. The cutoff is descriptive. Report each group's count and its mean probability on the true type. For each head seed, report the paired difference in success (continuous minus decoded) in each group, flagging sparse groups.

## 3. Controls

Use step 10's two walkers, three head seeds each, score trees and retry rule at $H=0.99$. C1 is primary; report the oracle separately.

Run every control with empty hints, keeping the original walk, commitment and requirement fixed.

| Control | Change only | Expected lookup |
|---|---|---|
| Swap the bindings | Exchange the types bound to A and B; keep the query at A. | B's original type |
| Start at B | Keep the lookup prompt identical, edge order included; start the query at B instead of A. | B's original type |

- **The swap.** The decoded lookup should follow the new binding. Where it does, the hints must equal [step 10's key-only flip][flip] bit for bit.
- **The start at B** is diagnostic only: the scored retry always uses the observation acquired from the actual commitment, A. Report the accuracy for each start and the share of prompts on which **both** queries return their own types. A changed answer alone proves little.
- **Reshuffle the unrelated edges** and redraw the distractors. The decoded type should stay the same, and where it does, the hints stay identical.
- **Break the link to the ground truth.** Average both binding assignments against each unchanged scoring assignment. The hints then no longer depend on whether the type matches. On each tree, such a head can do no better than the single best hint pair used for both kinds of failure. The placebo's ceiling is the mean of that per-tree best, computed from the retry tables at H. Exceeding it would mean leakage, so it is a check, not a prediction.

## What counts as a pass

For each acquired key, on both walkers:
- [V6's usefulness test][criteria];
- the conditioning swap on long s1;
- a mean loss of at most one percentage point per walker against the supplied V6·C1, paired by seed.

Report lookup accuracy per walker, and the paired changes in overall, matched and mismatched success per head seed.

## Predictions before running

1. **Reproduction.** The saved V6 heads reproduce step 10's V6 scores: bit for bit where the device matches, within 0.005 in expected success otherwise.
2. **Lookup accuracy** reaches 98% on both walkers.
3. **Decoded feedback passes.** By the bound above, prediction 2 guarantees the one-point tolerance; usefulness and the swap still have to be checked.
4. **Continuous feedback also passes, and the two keys behave almost identically on confident, correct lookups:** there, the paired difference is within ±0.2 points per walker. The most informative lookups are those that give substantial probability to more than one type.
5. **The controls behave.** The decoded lookup follows the swapped binding on at least 98% of trees, and stays unchanged under reshuffling on at least 98%.
6. **The diagnostic** (section 1, outside the decision). With C1, the donor's branch gains at least 0.50 probability on average in each indicated slot.

## Readings, fixed now

A decoded pass means the walker acquires the observation by one hop from its committed action, on a scheduled lookup. Between the two interfaces:

| Outcome | Reading |
|---|---|
| Both pass | The continuous interface works. If the predictions are nearly one-hot, the experiment says little about handling uncertainty. |
| Only decoded passes | This frozen head loses performance with the mixture. Check whether the loss persists on correct lookups before attributing it to mixing. |
| Only continuous passes | Check whether the probability kept on the true type rescues retries when the top token is wrong. |
| Neither passes | Use the copy, hop and binding checks to locate the retrieval errors. Compare both keys on correct lookups to assess any further loss. |

If the decoded lookup doesn't follow the swap, the lookup isn't reading the binding, and the acquired key isn't the observation.

Any other pattern is recorded and examined before it is read.

**Scope.** A pass would establish acquisition on a scheduled lookup. The binding is still supplied, now as a graph in the walker's own input format rather than as an embedding added to the head's key. What the walker contributes is the retrieval, starting from its own committed action. The experiment still supplies the requirement to C1 and decides when to observe.

[results]: https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/docs/Hintable_walker_results.md#L407-L447
[perm]: https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_committed.py#L86-L164
[forest]: https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_forest.py#L199-L294
[walk]: https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_walker.py#L343-L366
[flip]: https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/README.md#L11723-L11740
[criteria]: https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/README.md#L11459-L11501
[score]: https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_pilot.py#L425-L434
[format]: https://github.com/DavideRossi/TinyRecursiveModels/blob/de6ab99e069650423195eb031ad5195d544fee2a/looped_lm/extrap/hint_forest.py#L4-L21
