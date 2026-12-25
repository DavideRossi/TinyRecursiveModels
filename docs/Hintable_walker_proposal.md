# Can one exploration guide the next?

*Latent reasoning project · Discussion draft 4 · 24 December 2026*

A first walk reveals which type of component we need. A second walk
tries a component and fails. **Should we try another of the same type
or switch to a different type?** The answer depends on both walks.

[Stage C][c] showed that the model could retain a supplied fact from a
failed walk. In [stage B][b], it learned to keep or switch but struggled
to name the alternative. In [E4][e4] and [E5][e5], a freshly trained reader
did not find the revised state in the full context. We therefore split the
work. The feedback head compares what was required with what was seen and
points back into the failed attempt. A walker trained to follow hints finds
the alternative. The budget allows one retry and no written reasoning.

## Three short walks

The root X has two branches, A and B, each with two leaves. Draw two
distinct types, say K3 and K7, and assign them randomly, one to each
branch. Types are the walker’s frozen embeddings of node names absent from
the sample’s graph. Independently choose one working leaf per branch by a
fair coin flip. **Only the working leaf of the required type succeeds.**

1. **Retain a requirement.** Choose one of the two types uniformly. As in
   stage C1, add its embedding to one saved step of a separate walk ending
   at `⊥`. The first merge updates `o` to `o′`, and the record is discarded.
2. **Try a component.** Start at X with empty hints. The walker cannot read
   or change `o′`. Suppose it takes `X → A → A₁`. Add A’s actual type to the
   saved step for A. At the leaf, return only success or failure. On
   failure, the second merge combines the record with `o′` into `o″`, and
   the record is discarded.
3. **Retry from X.** Two projections of `o″` fill a favorite slot and a
   disfavorite slot. Each names a node or stays empty. Only these hints pass
   to the walker, which chooses the next node at each fork.

Keep types and leaf status out of the prompt and its cache. Both failures
take the same time and return the same signal. The experiment supplies
the two observations. The model must infer whether they match.

**The two merges.** The first reuses C1’s trained feedback head and gate,
frozen; C1 already stores the walker’s frozen node embeddings ([code][c1code]).
The second has two new feedback heads and a gate. Each head can attend to a
null entry, and training decides how the heads divide the work. Sharing
weights between the two merges is a separate question, kept for later.

**The records.** Every record comes from the stage A walker that C1 was
trained with, teacher-forced along whichever path was taken, whatever
walker took it. C1’s frozen merge then sees the records it knows, and the
second merge reads the same kind of record in every stage. The pilot
therefore needs no trained walker, and it differs from the learned-walker
stages only in who picks the path and runs the retry. The cost is that in
those stages the record is not the walking network’s own states.

**Hint semantics.** At each fork, if a child is the favorite, choose it.
Otherwise choose any child except the disfavorite. If both slots name the
same node, the disfavorite wins. A hint that names no child of the current
fork has no effect there.

**What the retry needs depends on the walker.** A walker that samples
uniformly among eligible children forgets its first choice, so on a match
it must be told to keep A. A deterministic walker replays its first choice
wherever no hint applies, so avoiding A₁ is enough. Keeping what worked
then comes free, and the head only has to say what to avoid.

| Required earlier | Observed at A | Intended retry | Hints, uniform walker | Hints, deterministic walker |
|---|---|---|---|---|
| K3 | K3 | Try A₂ | Favor A, avoid A₁ | Avoid A₁ |
| K7 | K3 | Explore B | Avoid A | Avoid A |
| K3 | K7 | Explore B | Avoid A | Avoid A |
| K7 | K7 | Try A₂ | Favor A, avoid A₁ | Avoid A₁ |

These hints serve to check the implementation. No arm is trained on them.

## What would count as evidence?

Count a success on either component attempt. The requirement walk is
separate. The first component attempt succeeds 25% of the time. These are
theoretical ceilings.

| Information after failure | Best overall | Best on retries alone |
|---|---:|---:|
| Failed path alone | 50% | 33⅓% |
| Path and required type only | 50% | 33⅓% |
| Path and observed type only | 50% | 33⅓% |
| Path and both types | 75% | 66⅔% |

After failure, either type alone leaves three equally likely targets.
With both, we can always solve the half of cases where the first branch
matches. In the other half, two leaves remain equally likely. With no
feedback, deterministic replay scores 25% overall and independent
uniform attempts score 43.75%.

With both types known, the ceiling also depends on which slots the walker
can use:

| Hints available | Uniform walker | Deterministic walker |
|---|---:|---:|
| Favorite and disfavorite | 75% | 75% |
| Disfavorite only | 62.5% | 75% |

**Proposed test.** Use 2,000 held-out trees per seed with fresh node
names and shuffled edges. Fix the first component path across all 16
combinations of requirement, branch types and working leaves. Train
separate controls withholding each observation in turn and then both.
Count invalid walks as failures. Estimate uncertainty by tree. Hold out a
set of type names from the second merge’s training and report them
separately. C1’s merge has stored every name as a key, so the held-out
types test only the comparison.

**Causal check.** Use cases where A₁ is defective, so every intervention
preserves failure. Swap just `o′` between requirements, then just the type
in A’s record, then both. Either single swap should reverse the revision.
Swapping both should restore it. Classify each retry by its whole path:

| Revision | Acceptable retry |
|---|---|
| Keep the first choice | `X → A → A₂` |
| Revise the first choice | `X → B → B₁` or `X → B → B₂` |

Any other path, such as returning to `A₁`, counts as wrong.

**Proposed criterion.** In at least two of three seeds, reach 70% overall
and make the acceptable revision in all four conditions for at least 90% of
matched groups. For valid walks, 70% overall requires 60% on retries. If a
control reliably exceeds 50% overall, check for leakage before interpreting
the result.

**Diagnostics.** Probe `o″` for the identities of A and A₁. Disable each
hint slot at inference, and with named hints, read the hints themselves.
Under the intended hints, disabling a slot gives:

| Walker | Favorite disabled | Disfavorite disabled |
|---|---:|---:|
| Uniform | 62.5% | 50% |
| Deterministic | 75% | 25% |

The intended hints are only one optimal policy. For a fixed failed path
there are 24 optimal policies for the uniform walker and 120 for the
deterministic one. One uniform optimum favors A in both conditions and
relies on the disfavorite winning a collision. Across all optimal policies,
disabling a slot gives 37.5–62.5% with the uniform walker and 25–75% with
the deterministic one, so the ablation identifies which policy was learned.
A policy that names A₂ or a leaf under B uses nodes the failed walk never
visited, the ability stage B lacked. Report it if it appears.

## Training objective

For each failed attempt, let *T* be the set of targets consistent with what
the arm was given: one leaf on a match, two on a mismatch, three when an
observation is withheld. The posterior is uniform over *T* in every arm.
Train to maximize the log of the retry’s success averaged over *T*. For named
hints *h*, scored over all node names plus empty:

$$
\mathcal J=\log\sum_h P_\theta(h\mid o'')\,\frac{1}{|T|}\sum_{t\in T}P_W(t\mid G,h)
$$

For continuous hints *v*, $\mathcal J=\log\frac{1}{|T|}\sum_{t\in T}P_W(t\mid G,v)$,
where $P_W(t\mid G,v)$ is the teacher-forced probability of the path to *t*.

The head never sees the target or receives hint labels. We do not use the
log-likelihood of the actual target. On a mismatch, a deterministic walker
told to avoid A always reaches B₁, so that loss would punish the best
possible revision half the time and push the head to name B₁ or B₂, nodes
it never saw. Averaging over *T* gives log(P(B)/2) whatever the walker does
at B. Expected success without the log would also avoid this, but its
gradient shrinks with the path’s probability, which is tiny wherever the
frozen walker starts out confident in the wrong direction. The same
objective serves named and continuous hints, so their comparison is fair.

## How to run it

**Test the feedback head with procedural walkers first.** Invest in a
learned walker only if the pilot shows that evidence from a failed walk
improves the retry. Steps 2 and 3 are then gates for both learned-walker
arms. After them, named and continuous hints run in parallel, each read
against the gates of the components it uses. A failed gate means a result
is not interpreted, not that it is not run.

1. **Pilot with procedural walkers.** Use a uniform walker and a
   deterministic one that follows a fixed child order; the deterministic
   walker is the reference for the learned walker, whose greedy choices are
   deterministic too. Train the second merge with named hints and the
   objective above. First inject the requirement directly into `o′`, then
   use the frozen C1 merge. If C1’s merge falls short of the injected
   requirement, retrain the first merge with held-out types. Any name that
   is never a child (X, or a name outside the tree) acts as empty, so each
   slot collapses to seven classes and the sum over hints is exact over 49
   pairs. If the pilot fails, read the probes on `o″` before deciding. If
   `o″` encodes the match and the identities of A and A₁, the failure lies
   in naming, and the continuous arm may still justify a learned walker.
2. **Train the walker.** First teach it to reach any leaf by following
   edges from an arbitrary internal node in a forest. Then add the two hint
   slots, each naming one node or empty, with the semantics above. Include
   three-way forks, to separate favoring one child from excluding another,
   and a favorite at its own node: the walker must move on even where
   repeating that node would look like a stop signal. Include hints that
   name non-children, both names outside the tree and tree nodes elsewhere.
   At each internal node, reward total probability on the eligible children
   $A(x)$ using the full node vocabulary.

   $$
   \mathcal L(x) = -\log\sum_{v\in A(x)}p_\theta(v\mid x,\text{prompt},\text{hints})
   $$

   During teacher forcing, feed the embedding of a uniformly sampled
   eligible child into the next step. This loss alone lets a hint that
   applies nowhere change the walker’s choice at no cost. Add a consistency
   term: at each fork, the prediction with non-child hints should match the
   prediction with them removed.

   **Gate,** on held-out forests, at least 0.98 for each:
   - valid walks with empty hints;
   - eligible choices per fork with hints, including three-way forks and a
     favorite at its own node;
   - stability: the greedy choice is unchanged when a hint names a
     non-child.
3. **Retry with hints supplied by hand.** Freeze the walker and give it the
   intended hints from the table. It must make the acceptable revision in at
   least 0.98 of failures. This shows the frozen walker can carry out the
   revision before any failure of the feedback is interpreted.
4. **Learned named hints.** Keep the walker frozen and train the second
   merge and the projections. Greedy stability does not make the walker’s
   distributions match, so the sum over 49 pairs is exact only if the
   harness maps names that are never children to empty before the walker
   sees them. This stage always uses that mapping, recorded as harness
   assistance. The mapping also closes a channel through which a walker
   could communicate with irrelevant names. An unassisted run is reported
   separately. Compute $P_W$ from the walker's greedy retry, not its soft
   probabilities: for each of the 49 pairs, $P_W(t\mid G,h)$ is 1 for the leaf
   the greedy retry reaches and 0 for the others. The walker's training fixes
   only the mass on eligible children, not how that mass is split among them,
   and a near-even split would make the objective behave like the uniform
   walker's, which failed in the pilot.
5. **Continuous hints,** in parallel with step 4. Write vectors directly
   into the same two slots. Fix them before the retry. During training,
   teacher-force each target path in *T* and propagate gradients through the
   frozen walker. Evaluate without teacher input.

## Predictions

| Stage | Prediction |
|---|---|
| Pilot, either procedural walker | Pass; report which optimal policy the head learned |
| C1’s merge on absent names | Within 0.02 of the injected requirement |
| Held-out types | Within 0.02 of trained types |
| Walker gate | Pass; stability is the least certain part |
| Retry with hints supplied by hand | Pass |
| Learned named hints, with the mapping | Probably pass, if the walker passed the stability gate |
| Learned named hints, unassisted | Reported only |
| Continuous hints | Genuinely uncertain |
| Shared merge weights (later) | Considerably less confident |

## What a pass would establish

A pass would show that a retained fact changes how the model uses a later
observation to guide a short latent search. The feedback head learns to
improve the next exploration without being told what to communicate, even
where the right answer remains uncertain. With a deterministic walker it
would also show that the head need only say what to avoid, because the
walker’s replay keeps what worked.

Continuous hints could do better than named ones, though not past 75%: the
head never sees the target, so no hint can beat the information it has. A
code unlike favorite and disfavorite would still answer the original
question, provided the gain survives the causal check and requires both the
retained fact and the new observation. If only named hints work, the
remaining question is how to communicate through vectors.

Reserved hint slots bypass the difficulty of locating the revised state in
E4 and E5. To measure the benefit of protection itself, we would need an
equally informed comparison in which the outer state changes during the
walk.

[b]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4165
[c]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4482
[c1code]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/retention.py#L185-L197
[e4]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5442
[e5]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5713
