# Learning from a failed line of reasoning

*Latent reasoning project, discussion draft 6, 23 December 2026*

**Can a language model abandon a line of reasoning and still use a fact it
discovered along the way?** Dividing *x*² = 3*x* by *x* yields *x* = 3 but
excludes zero. A complete solution keeps *x* = 3 and recognizes that the
division calls for a separate check of *x* = 0. After training a walker,
four tests on graphs have now examined **recovering from a dead end**,
**keeping a fact met along the way**, **selecting the one that matters** and
**using it for a purpose revealed later**. Each passed in a simplified form.
A later position used the revised state when it saw only that state and the
lock; with the whole context in view, a freshly trained reader did not find
it.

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
(“snapping”) lifted those models to 76–78% at three hops and 65–67% at four.
Models trained further on three and four hops and checked with snapping
reached [about 95% at three hops and 90–92% at four][snap]. We chose the
threshold after seeing the initial results.

**How quickly does one candidate take over?** The [α sweep][sweep] tracked
two live branches on 2,000 depth-8 graphs per seed. The models trained only
on equal mixtures at forks. Starting at 50/50, we fed back their own soft
predictions. A sample counted as uncommitted when each branch held at
least 10% of the probability mass assigned to the pair.

| Hops after the initial mix | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncommitted at that hop (range across seeds) | 80–82% | 18–22% | 4–6% | 1–2% | ≤1% |

On some graphs, changing the initial weight from 0.49 to 0.51 reversed
the eventual choice.
[Training on graded weights][graded] removed the amplification near 50/50
and slowed commitment. In the four-hop control, 60–64% were uncommitted
after two hops. For a 50/50 input, the [first-hop error in branch share][offset]
still had a standard deviation of about 0.25 across graphs.

These results motivate a protected outer state. None of the walks required
learning from a failed attempt.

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
The outer state is a dedicated token after the question, computed once
before the walk; the walk can neither see nor change it. We save the
vector each step decodes from. At return, the feedback head uses the outer
state and outcome to attend to those vectors, and the gate adds what it
brings back: o′ = o + g ⊙ W f. The record is then discarded.

**When to return.** On single chains through 12 hops, the loop stopped
when it decoded the same node twice in a row. Its [accuracy][halt] came
within 0.2 percentage points of an oracle that knew the walk length.
Confirming the target’s self-loop took one extra iteration. Some walks
settled on a wrong node.

Making the dead end (`⊥`) absorbing too let us run the graph tests without
a learned controller. Repeating a listed target signals success (correct
only if it is the right target), and repeating `⊥` signals failure. Any
other fixed point or exhaustion of the budget returns `unresolved` and hands
off to written reasoning. For open-ended text, train a controller on the
teacher’s start and return points.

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

## Four tests of recovery

The prompt names a tentative branch (`Q: x try b1 ?`). A frozen walker
follows it to a target or to `⊥`, and the outer state is revised once at
return.

1. **Exclusion.** Try one of two branches, reach `⊥` and recover from the
   saved fork. Knowing which branch failed suffices. The decision is asked
   after success as well, so that always switching cannot pass.
2. **Retention.** The proposal always names a dead end. One step of it
   carries a key, which enters only the record of the walk, never the
   written context; the graph, the walk and the outcome are identical for
   every key. After the merge the model must open a locked fork with four
   identical exits; chance is 1/4. In C1 the key is the correct exit
   itself. In C2 it is one of four fresh symbols, and a random mapping from
   keys to exits appears only after the merge, so the model must keep the
   fact before knowing what it is for.
3. **Selection.** Every step of the dead end carries a different key. A cue
   added to the failure outcome names the step that matters, by its node.
   The model must bring back that step’s key. With *w* keyed steps, a model
   that doesn’t select can reach at most 1/*w*.
4. **Use.** As in retention, with four fresh key symbols, but the lock now
   arrives as tokens after the merge (`K3 > e1`, …), in random order. A
   decision position must read the lock itself and name the exit. Each
   merged state is scored under all 24 mappings: the same retained key
   should give the right exit under every one.

## What the tests showed

The walker was trained first and then frozen. Each later stage trained
only the outer token’s embedding, the feedback head, the gate, a small
readout and a few embeddings: under 0.6M parameters, against 4.86M frozen. Criteria and
predictions were set before every run, on three seeds.

| Test | Result, as the rule produced it | What the harness supplied |
| --- | --- | --- |
| Walker (stage A) | [Gate held in 3 of 3][stageA] on the second attempt | Teacher-forced steps in training |
| Exclusion (B) | [Node output: 0 of 3, twice][stageB]; binary keep or switch: 3 of 3 | The decision’s two options |
| Retention (C) | [C1 and C2: 3 of 3 each][stageC] | The key, and the match to the lock |
| Selection (D) | [Main: 3 of 3; pooling at chance][selection] | The cue, in the head’s query |
| Use, four exits (E) | [Main: 2 of 3][stageE] on the fourth attempt, with capped attention | The four candidates; the reader sees only o′ and the lock |
| Use, all node names (E2) | [Main: 3 of 3 for each attention type][stageE2] | The reader sees only o′ and the lock |
| Use, by a later position (E3) | [Main: 2 of 3; oracle 3 of 3][stageE3] | The reader sees only o′ and the lock |
| Use, full context (E4, E5) | Oracle [1 of 3][stageE4], then [0 of 3][stageE5]: not read | Nothing beyond the key and the lock |

**The walker** must stop on the target or on `⊥`. Every hop reached at
least 0.996 and every halting outcome at least 0.987, stopping on schedule.
The first attempt passed in only two seeds: training had stopped at the
first check above the gate’s own line. A fixed extension and a fresh
held-out set fixed it. An unseen four-child fork cost [nothing
measurable][precondition].

**Exclusion** passed only once the decision became binary. Asked to name the
next branch, the model kept almost perfectly after success but never switched:
after failure its pointer [went flat][stageB1], at 0.008 on each of x’s two
edges against 0.006 for an even spread. The outcome reached the decision,
but switching meant finding x’s other child, and the outer state, as the
frozen network built it, held the proposed child but not x. A [learned
first hop][stageB2] never found it either. Keep or switch then [passed in
every arm][stageB3]. Exclusion needs only the outcome, so the control without
a protected state passed too; the evidence is the main arm, where the
outcome travels from the record through the feedback head and the gate.

**Retention** passed with either key form. Conditional on the walk crossing
the keyed step, C1 chose the right exit 0.998–0.999 of the time and C2
1.000, with no trend in where the key sat. The few walks that missed the
key scored at chance, a check against leaks. But [uniform pooling][pooling]
over the record did as well, or nearly, because a single key survives any
summary.
The test shows the fact survives the merge, not that the head selects.

**Selection** [separated the two][selection]. The head put 0.996–0.999 of its attention
on the cued step, and conditional accuracy was 0.997–0.999, with no trend
in *w* or *m*. Uniform pooling scored 0.354–0.360 against 1/*w* pooled at 0.361; its
loss equals ln *w*, a uniform guess among the keys present. The cue,
though, is written in the walker’s own output code: before any training,
the step that decoded the cued node already scores highest in every case.
The head used a working address. It did not have to find one.

**Use, with four candidates,** took four attempts. The decision scored the
four exits, and the reader’s query came from o′. An oracle, given the key
directly in o′, read the lock in 3 of 3 seeds, so the frozen network’s own
binding of each key to its exit can be read. Learning to keep the key and
use it together failed three times: the attention locked onto one
key-independent position within a few hundred steps, and its gradient
vanished. With the attention scores bounded (QK-norm), it passed in 2 of 3.

**Two algorithms solved the lock.** Scoring the decision against all 2,048
node names [told them apart][mechanism]. Two models *retrieve*: they attend
to the exit bound to the key and add its embedding, so the correct exit
ranks first among all names. Three *eliminate*: they attend to the three
exits not bound to the key and subtract them, so the wrong exits sink to
z ≈ −4 while the correct one sits near rank 1,080 of 2,048. Elimination wins
only because the choice was limited to four, and a language model chooses
from its whole vocabulary.

**Scoring over all node names fixed both problems.** With no shortlist,
[every run passed][stageE2]: 12 of 12, with ordinary attention or QK-norm,
and all by retrieval. Runs reached 0.98 by steps 100–300, against 1,500–3,000
for stage E’s passing seeds. With four candidates, copying an exit’s
embedding earns nothing until the choice is right, because raising all four
together cancels out. Over the whole vocabulary it pays from the start.

**A later position can fetch the key.** In [E3][stageE3], a decision position
with its own embedding reads o′ and the lock through two attention layers.
Swapping o′ between matched samples that differ only in the key showed the
division of labour: a swap at layer 1 moved the decision to the donor’s
key in 0.998–1.000 of samples, and a swap at layer 2 changed nothing. The
seed that failed kept only one bit of the key: its feedback output
[told one key apart from the other three][keys], though the four key
embeddings stayed distinct.

**In the full context, a fresh reader did not find o′.** With the whole
prompt in view, about 509 positions, only one oracle seed passed in
[E4][stageE4]. Within a few hundred steps most runs settled on copying the
four exits from the lock, which lowers the loss without the key, and
layer 1 left `O`. Readers trained in E3 [failed too][diagnosis] when the
prompt was added, because layer 2 drifted onto it. A head start restoring
E3’s initial attention on `O` did not help: in [E5][stageE5], layer 1 left
`O` by step 200 with the head start at full strength, and no oracle
passed. By the rule set before results, this line of tests stops here.

**What these results don’t show.** Each pass is a simplified form of its
question. The walker never produced a key; the harness injected one. The
cue was handed to the head. The model did use the fact itself, but only
with a reader that sees nothing except the revised state and the lock.
Whether a pretrained model’s attention reaches the revised state before the
key-free shortcut takes over can’t be answered in this toy.

## What would count as evidence?

| Comparison | What it tests | Status |
| --- | --- | --- |
| Full graph with keys visible, loop disabled | Can the model solve the visible task directly? | Deferred |
| Written chain of thought with the same observations and reveal order | How accurate is explicit reasoning, and what does it cost? | Deferred |
| Failure signal alone versus learned feedback | Does feedback convey more than exclusion? | Equal in exclusion; in retention the outcome is constant, so chance by construction |
| Final node embedding alone | Every matched failure returns the same embedding of `⊥`. Above-chance accuracy would indicate leakage. | Chance by construction; a unit test checks it |
| Last hidden state versus all steps, if raw-state walks become reliable | Can a recurrent hidden state carry the key by itself? | Not run |
| Uniform pooling over the steps instead of the feedback head | Does the head select? | Matched the head with one key; at chance with several |
| One merged state under all 24 mappings | Does the same retained key drive every choice? | Yes in every passing run of E2 and E3 (median 24 of 24) |
| o′ swapped in one reader layer at a time | Which layer reads the revised state? | Layer 1 fetches the key; layer 2’s view of o′ is unused |

Swapping feedback between matched attempts only recreates the donor’s
input, so it serves as an implementation check rather than evidence.

Two lessons carry beyond the graphs. **A shortlist can change what is
learned:** limiting the output to four candidates removed the early
gradient and allowed a solution, elimination, that fails over a full
vocabulary. **A key-free shortcut can arrive first:** when the candidates
are easier to find than the revised state, a fresh reader settles on them
and stops reading the state.

The question the toy hands on is whether a pretrained model’s attention
reaches the revised state before that shortcut takes over. Other next steps
would take away more of the harness’s help:

- **Find the cue.** Place the cue in the record’s last step instead of the
  head’s query, so the head must read it before selecting.
- **Carry the fact through the walk,** instead of attaching it to a copy of
  one step.
- **Infer the cue from how the branch failed,** as the division by *x*
  suggests checking zero.

The comparisons with chain of thought and with a single pass come after
these.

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
[stageA]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4124
[precondition]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4465
[stageB]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4165
[stageB1]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4232
[stageB2]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4313
[stageB3]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4372
[stageC]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4482
[pooling]: https://github.com/DavideRossi/TinyRecursiveModels/blob/f97ed90a8f683f6976a547692ec2e37d445dc74e/looped_lm/extrap/README.md#L4539
[selection]: https://github.com/DavideRossi/TinyRecursiveModels/blob/b1630a82835e9ab407e76753c252a9cd56cd46e1/looped_lm/extrap/README.md#L4627
[stageE]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L4704
[mechanism]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5009
[stageE2]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5157
[stageE3]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5254
[keys]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5354
[stageE4]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5442
[diagnosis]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5539
[stageE5]: https://github.com/DavideRossi/TinyRecursiveModels/blob/dff2ceaa70bc0a22599121c19142b678f3cbe5dd/looped_lm/extrap/README.md#L5713
[trm]: https://arxiv.org/pdf/2510.04871#page=5
[qwen]: https://github.com/jasontitus/loopedqwen/blob/24e130a42d1dab0196c242be71f6c8ae3f6ffb43/docs/V4_OPEN_CHANNEL_SCORECARD.md
