# Learning from a failed line of reasoning

*Latent reasoning project, discussion draft 4, 17 December 2026*

**Can a language model abandon a line of reasoning and still use a fact it
discovered along the way?** Dividing *x*² = 3*x* by *x* yields *x* = 3 but
excludes zero. A complete solution keeps *x* = 3 and recognizes that the
division calls for a separate check of *x* = 0. Our first experiments isolate
**recovering from a dead end** and then **retaining a fact for later use**.

We propose a bounded inner loop between generated tokens. The loop can
commit to one branch while a protected outer state preserves the alternatives.
A feedback head selects what to keep from the attempt.

## What the graph experiments showed

**Following a chain.** [Five early pilots][pilots] struggled to extend walks
by adding iterations. With [prompt representations held fixed][handoff], a
loop trained through four hops reached **94–95% accuracy at 12 hops** across
three seeds. Each hop received the correct node’s embedding in training
and the predicted node’s embedding at inference. Soft mixtures passed training
in all three seeds but extrapolated less consistently. With raw hidden
states, **0 of 3** passed.

**Keeping two candidates.** At a fork, [checks on the model’s own soft
predictions][fork] stalled at two hops despite accurate teacher-forced
steps. Giving equal weight to all nodes with predicted probability ≥ 0.1
(“snapping”) yielded [about 95% accuracy at three hops and 90–92% at four][snap].
We chose the threshold after seeing the initial results.

**How quickly does one candidate take over?** The [α sweep][sweep] tracked
two live branches on 2,000 graphs per seed. The models trained only on
equal mixtures at forks. Starting at 50/50, we fed back their own soft
predictions. A sample counted as uncommitted when each branch held at
least 10% of the probability mass assigned to the pair.

| Hops after the initial mix | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncommitted at that hop (range across seeds) | 80–82% | 18–22% | 4–6% | ≤1% | ≤1% |

On some graphs, changing the initial weight from 0.49 to 0.51 reversed
the eventual choice.
[Training on graded weights][graded] removed the amplification near 50/50
and slowed commitment. In the four-hop control, 60–64% were uncommitted
after two hops. For a 50/50 input, the [first-hop error in branch share][offset]
still had a standard deviation of about 0.25 across graphs.

These results motivate a protected outer state. None of the walks required
learning from a failed attempt. The sweep and follow-up figures remain
provisional pending checks against the raw runs.

## What passes between steps

We borrow the two-state design from the [Tiny Recursive Model][trm] and
reuse a middle block as in [loopedqwen][qwen]. The proposed retrofit freezes
the backbone, embeddings and output head. Only adapters for the repeated
block, the feedback head and the gate are trainable.

```mermaid
flowchart TD
    outer["Protected outer state"] -->|Tentative choice| loop["Inner walk"]
    loop -->|Decoded node embedding| loop
    loop -->|Step vectors and outcome| head["Feedback head"]
    outer --> head
    head -->|Selected evidence| merge["Gated update"]
    outer --> merge
    merge --> resume["Resume generation"]
```

For graphs, **only the decoded node’s embedding passes to the next hop**.
We save each step’s vector before decoding. At return, the feedback head
uses the outer state and outcome to attend to those vectors. The gate
updates the outer state once, then we discard the record.

**When to return.** On single chains through 12 hops, the loop stopped
when it decoded the same node twice in a row. Its [accuracy][halt] came
within 0.2 percentage points of an oracle that knew the walk length.
Confirming the target’s self-loop took one extra iteration. Some walks
settled on a wrong node.

Making the dead end (`⊥`) absorbing too would let us run the graph tests
without a learned controller. A repeated target signals success and repeated
`⊥` signals failure. Any other fixed point or exhaustion of the budget returns
`unresolved` and hands off to written reasoning. For open-ended text, train
a controller on the teacher’s start and return points.

## How to train the revision

[Training on the model’s own predictions][self] matched teacher-forced
quality in only one of three seeds. Another seed [solved the first stage
without learning a general hop][shortcut].

1. **Teach the walk.** Supervise each step using the teacher’s exploration
   passage, including failed attempts. Mix one- and two-hop walks from the
   outset. Start with correct nodes and introduce predicted nodes gradually.
   Keep step supervision until the model walks reliably on its own across
   depths and seeds.
2. **Teach the feedback head and gate.** Hide the exploration passage from
   the written context. Train on several tokens of the teacher’s continuation,
   then taper step supervision. Compare with training on the continuation
   alone. At evaluation, a checker accepts any valid solution.

## Two tests of recovery

1. **Exclusion.** Try one of two branches, reach `⊥` and recover from the
   saved fork. Knowing which branch failed suffices. Ask for the decision
   after success as well, so that always switching cannot pass.
2. **Retention.** The failed branch and distractor paths contain marked
   nodes. After saving the outer state, draw the correct exit of a locked
   fork uniformly from its *m* exits. This key enters only the inner
   trajectory, attached to the step at the marked node, and never the
   written context. Keep the graph, outcome and return time identical
   across keys. After the merge, the model must choose the exit; chance is
   1/*m*. If this works, a second version makes the key one of *m* fresh
   symbols and, **only after the merge**, reveals a fresh random permutation
   mapping keys to exits. The model can then neither reread the key nor
   turn it into a choice in advance: it must keep the fact itself, before
   knowing what it is for. In the planned readout, though, the harness
   matches the retained key against the mapping, so the second version
   shows that the fact is kept, not that the model uses it for a purpose
   revealed later.

## What would count as evidence?

| Comparison | What it tests |
| --- | --- |
| Full graph with keys visible, loop disabled | Can the model solve the visible task directly? |
| Written chain of thought with the same observations and reveal order | How accurate is explicit reasoning, and what does it cost? |
| Failure signal alone versus learned feedback | Does feedback convey more than exclusion? |
| Final node embedding alone | Every matched failure returns the same embedding of `⊥`. Above-chance accuracy would indicate leakage. |
| Last hidden state versus all steps, if raw-state walks become reliable | Can a recurrent hidden state carry the key by itself? |
| Uniform pooling over the steps instead of the feedback head | Only one visited step carries a key, so a match would show the test measures retention, not selection. |

Swapping feedback between matched attempts only recreates the donor’s
input, so it serves as an implementation check rather than evidence.

Later tests could give several visited steps candidate keys and reveal
which one matters only near the end of the walk, testing selection. A
two-layer readout, in which the model itself reads the mapping after the
merge, would make the second version's strongest test informative: with
four keys there are 24 mappings, so save each merged state once and
evaluate it under all 24. Inverting each mapping recovers the key the
choice implies, which should be the same, and correct, every time; a
state that kept a fixed exit instead would imply each key equally often.
With the planned readout this holds by construction. They
could also vary *how* a branch fails and ask the model to infer which case
to check next, as the division by *x* suggests checking zero.

A companion plan (`Bounded_Latent_Reasoning_plan.md`) describes the
implementation, the stages and the criteria set before results.

[pilots]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L3
[handoff]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L21
[fork]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L33
[snap]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L2052
[sweep]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L3041
[graded]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L3216
[offset]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L3342
[halt]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L2144
[self]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L1333
[shortcut]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ea141d217cd9a720d1fdf403b4766dcd4652a949/looped_lm/extrap/README.md#L1418
[trm]: https://arxiv.org/pdf/2510.04871#page=5
[qwen]: https://github.com/jasontitus/loopedqwen/blob/24e130a42d1dab0196c242be71f6c8ae3f6ffb43/docs/V4_OPEN_CHANNEL_SCORECARD.md
