# What should an inner loop remember about its own decisions?

*Latent reasoning project · Discussion draft 3 · 31 December 2026*

Imagine sampling twice from the same internal state. The model gives A a 51% chance and B a 49% chance. One attempt takes A, the other B. The state that produced the choice is identical in both, so it cannot say **which branch was explored.** Only a record of what actually happened can.

Greedy decoding doesn't remove the problem. The action is then a function of the state, but it is a threshold on what may be a small margin. Reading the action back from the state is hardest on exactly the close calls.

Conversely, two attempts can follow the same path, one after a close call and one with high confidence. They agree on what happened. They differ in which choices might be worth revisiting.

## Three kinds of information

| Information | What it records | Lifetime |
|---|---|---|
| **Protected outer state** | What has been established, and what remains to be resolved | Held fixed during exploration. Updated when control returns. |
| **Deliberative state** | What the model was weighing when it made each choice | Written at each step. Read at feedback, then discarded. |
| **Committed trajectory** | Which actions the model actually took, and in what order | Appended as each action is taken. Read at feedback, then discarded. |

Commitment is local to the attempt. Taking A establishes that A was tried. Whether A was a good choice remains open.

The [two-state architecture][bounded] can accommodate all three roles. The trajectory records the [handoffs the inner loop already makes][handoff]. Its length is bounded by the exploration budget. The feedback head selects what should survive in the outer state. Longer searches can still pass to written reasoning.

## A possible feedback mechanism

Suppose the task requires a working product of a particular type. The walker chooses branch A, learns its type, then tries product A₁ and finds it faulty. If the type matches the protected requirement, the feedback head should favor A and avoid A₁ on the retry. Otherwise it should avoid A.

Pair each decision state $h_i$ with the actual handoff $c_i$ and any observation $e_i$ made on taking that action, with $e_i=0$ when there is none. One possible attention design is

$$
k_i=W_K(h_i+e_i), \qquad v_i=W_V c_i.
$$

The outer state and outcome supply the query. The key helps select a relevant step, and it can draw on everything the model was weighing there. The value identifies the action taken. In the graph walker, $c_i$ is the node embedding handed to the next hop, which is also the next step's input.

This design suffices to name actions in principle. Retaining a newly discovered fact may also require a value carrying the observation itself.

## What Step 6 showed

In Step 6, the feedback head was trained on the walker's own record of its greedy first attempt. A [probe][probe] identified A from the next step's state, whose input is A's embedding, among the tree's seven names with over 99.9% accuracy on both walkers. Yet the head [missed its criterion][result] in every run using the walker's own record.

A [diagnostic][diagnostic] on the trained heads, read after the fact, points to the state that chose A, $h_1$:

- **It carries the rejected option.** B reads from the walker's own $h_1$ at 0.73 and 0.61 on the two walkers, against 0.18–0.19 from the stage A record, which is near chance (1 in 7).
- **The favorite takes its name from there.** In the independent oracle cells, the favorite's merge attends almost only to $h_1$ ([attention][attention]). Its mass on A on matched failures falls from 0.89–0.90 with the stage A record to 0.21–0.31 with the walker's own ([masses][masses]).
- **The loss is broad.** The fall is 64.7–68.0 points where the retry's coin fires and 58.5–60.6 points elsewhere, so close calls account for only a little more of it.

The record held a clean A in the next state, but the head was not looking there.

With the stage A record, the favorite's attention is the same on both kinds of failure, with one head fully on $h_1$. That points to the favorite reading the match from the type carried in $h_1$'s value, against the requirement. The disfavorite uses attention instead: one of its heads attends to the null key on matched failures and to $h_1$ on mismatched ones. Mean attention cannot establish a route, so the test below checks it directly.

## What a high score establishes

After X → A → A₁ fails, a head that **always favors A** can clear both of Step 6's thresholds, provided it avoids A₁ on a type match and A on a mismatch. When both slots name A, avoidance usually wins. On the [valid calibration trees][cal] at H, this gives an expected two-attempt success of **74.3% on long s0 and 71.8% on long s1.** Disabling the favorite then costs the full gain on matched retries, even though the favorite ignores the observation.

So the criterion shows that retries are useful, not that the favorite uses the observation. It does require A's identity, which even a constant favorite needs and which the own record didn't deliver. It also requires the observation to reach at least one slot. A head that ignores it in both slots uses the same hints on both kinds of failure, and every fixed hint pair that helps one kind hurts the other. That holds such a head near 50%. Whether the favorite itself uses the observation is the separate question the swap test asks.

## The test

Keep independent merges, the oracle requirement, Step 6's training at $H=0.99$, the keys, the objective, the retry rule and the other entries. Each job also trains Step 6's stage A cell as a reference. Vary only the value of the decision that chose A:

| Variant | Value input | Question |
|---|---|---|
| 1 | $h_1+e_1$ | Does the walker's own record reproduce Step 6? |
| 2 | $c_1+e_1$ | Does replacing deliberation with the committed action help? |
| 3 | $c_1$ | Can the observation reach the favorite through the key alone? |

Each variant changes one thing from the one before. A raw-state value is left out, for two reasons:

- **It would confound two things.** Taking the observation out of the value also removes the route the stage A favorite appears to use for the match. A raw state would mix interference with that route.
- **The interference looks like a symptom of deliberation.** Adding the type drops the walker's own readout of its $h_1$ from above 0.996 to 0.76–0.80. The stage A $h_1$, a clean copy of A, still reads A at 0.9997 or better with the type added ([readout][readout]).

**The primary criterion is unchanged.** For each walker, at least two of three seeds must each reach 70% expected two-attempt success. In the same seeds, disabling the favorite must lose at least $G/2$ on matched retries. $G$ is the gain from (empty, A₁) to (A, A₁) on each job's score trees.

**The secondary criterion is the [Step 5 swap test][swap].** It runs after training on every seed of every cell, the stage A reference included:

1. For each visited score tree and observed type, pair the same failed walk with two requirements, one matching and one mismatching.
2. Exchange the **full favorite distributions** in both directions. Each case keeps its own avoid distribution.
3. Average exactly over hint pairs and coin outcomes, using the retry tables at $H$. Report normal minus swapped acceptance for each kind, raw and divided by its reference.

| Case | Accepted retry | Reference on the same trees, in (favorite, avoid) order |
|---|---|---|
| Match | Reaches A₂ | $G$, the gain from (empty, A₁) to (A, A₁) |
| Mismatch | Reaches either leaf under B | $C$, the loss from (empty, A) to (A, A) |

The criterion reuses [Step 5's threshold][rule] on long s1: swapping must lower mismatched acceptance by at least $C/2$ in at least two of three seeds. Both walkers are reported, but only long s1 is read, because $C$ is [10.16 points there and only 2.14 on long s0][collision]. A favorite that ignores the observation has zero swap loss. A positive loss shows that adapting the favorite helps.

**Locating the route** (reported). Hold the requirement fixed, flip the observed type in the key alone, and measure the change in the favorite's mass on A. Where the value also carries the type (variants 1 and 2 and the stage A reference), flip it in the value alone as well.

**Close calls** (reported). The favorite's mass on A and the matched retry success, split by whether the coin fires under (empty, A₁).

**Predictions,** fixed before any result:

1. **A check.** Variant 1 reproduces Step 6's own cell: bit for bit where the device matches Step 6's, within 0.005 in expected success otherwise.
2. **The primary read.** Variant 2 meets the primary criterion on both walkers.
3. **Variant 3 improves on variant 1.** Its expected success exceeds variant 1's in the same seed by at least 0.05, in at least two of three seeds, on both walkers.
4. **Conditioning, on long s1.** Variant 2 meets the secondary criterion, with moderate confidence: Step 5's independent cells [lost 0.66–0.84 of the reference][swapfrac]. Variant 3 meets it too, with low confidence.

**Readings,** fixed now. The primary criterion first:

| Primary result | Interpretation |
|---|---|
| Both 2 and 3 pass | Either value supports useful retries. The swap judges whether the favorite uses the observation. |
| Only 2 passes | Keeping the observation in the value helped in these runs. |
| Only 3 passes | Adding the observation to the value may interfere with reading the action. |
| Neither passes | Changing the first value was insufficient. The keys and the remaining entries are still open questions. |

Then the swap, on long s1, for the variants that pass the primary criterion:

- **Variant 3 meets it:** the observation reaches the favorite through the key alone, and the design above stands.
- **Variant 2 meets it and variant 3 doesn't:** the favorite uses the observation only when the value carries it.
- **Neither meets it:** the favorite doesn't condition in these runs. The stage A reference shows whether the setup still produces conditioning.

**Open question for language models.** When a loop operates entirely in continuous space, what should count as a commitment, and how should the model learn to record it?

[bounded]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/docs/Bounded_Latent_Reasoning_v6.md#L58-L81
[handoff]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/frozen.py#L161-L200
[probe]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L8878-L8896
[result]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L8983-L9023
[diagnostic]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L9628-L9669
[attention]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L9321-L9372
[masses]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L9177-L9319
[readout]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L8806-L8833
[cal]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L8153-L8175
[swap]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L8248-L8254
[rule]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L8280-L8281
[collision]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L8344-L8349
[swapfrac]: https://github.com/DavideRossi/TinyRecursiveModels/blob/26a0dfd3d13ae8be1f3105ca4c2ffec2ec3ef571/looped_lm/extrap/README.md#L8502-L8504

## Follow-up after the V4 runs

*1 January 2027 · Post hoc interpretation*

**Keep the evidence and the action in the same record entry.** Suppose X → A → A₁ fails. The type learned on entering A tells the head whether to keep that branch. When A was right, the head also needs its name to send the walker back to A and try A₂.

In the [paired comparison](Hintable_walker_results.md#what-v4-recovered), V3 and V4 used the same first key, $h_1+e_1$. Using the committed action $c_1$ as the value (V3) raised two-attempt success by 7.0–8.3 percentage points over using the raw state $h_1$ (V4) across the six paired runs. Permuting the first value almost erased the favorite's probability on A. Permuting the second value barely changed it, even though A could be decoded there.

This supports recording the action at the step that produced it, even on greedy walks. How much the deliberative state contributes to the key beyond the observation remains open.
