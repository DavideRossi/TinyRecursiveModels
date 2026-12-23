# Stage E4 — Why does the reader lose the key?

*Latent reasoning project · Discussion draft 2 · 23 December 2026*

**Recommendation.** Give layer 1 a brief head start on `O`, then fade it.
Two measurements without new training found a flat start, not a lost
competition: in the full context, almost no gradient reaches `O` early
on.

## What E4 established

After a failed walk, the revised state `o′` at position `O` should retain a key.
A later decision position `D` must use a fresh mapping of four keys to
four exits (the lock) to predict one of 2,048 node names.

In [E3][e3], both reader layers saw only `O` and 13 lock tokens. All three
oracle seeds passed with the key supplied directly, as did two of three
main seeds with learned feedback. [E4][e4] added 495 prompt positions.
Only one oracle passed, so the main runs tell us little about retention.

The timing matters. Over steps 10–50, a probe decoded the oracle key from
`D` after layer 1 with 82–97% accuracy. By step 200 it was at chance, and
five of six runs had focused layer 1 on the lock. Raising the scores of all
four exits lowers the loss without using the key. **Did learning to find
the exits interfere with learning to choose among them?**

## Two measurements, without new training

1. **Trained readers in a growing context.** The five passing E3 checkpoints
   were given more and more prompt positions. None handled them. Accuracy
   fell already at 16 positions (0.22–0.49 in four runs, 0.94 in main s2) and
   reached 0.00–0.04 at 495 (0.41 in main s2). Layer 1 mostly stayed on `O`
   (0.58–0.74 in four runs); layer 2 moved to the prompt (0.92–1.00 in four
   runs). The weak point is layer 2’s reading of the lock. These readers
   never saw distractors in training, so this does not show that a reader
   trained from scratch must fail.
2. **The loss split during the first 200 steps.** We split the loss into
   `−log P(any exit)` and `−log P(correct exit | any exit)` and measured each
   term’s gradient on layer 1’s score for `O`. In E4, no gradient on `O`
   could be measured through step 100; its spread was 22–35 times smaller
   than in E3, matching `O`’s attention share (about 0.002 against
   0.06–0.07). Layer 1 left `O` between steps 100 and 200. In E3 the two
   terms did compete from step 50, the first slightly ahead at step 100,
   and E3 learned anyway.

**So E4’s early phase is a flat start.** The gradient reaching a position’s
score scales with the attention it already receives. With `O` at 1/509,
learning to read it barely starts before the reader settles elsewhere.

## What changes

- **Hiding the lock from layer 1 is dropped.** It targeted a competition in
  layer 1 that the split did not find, and it left layer 2 free to copy all
  four exits.
- **The head start on `O` is kept.** Add `ln(508/13) ≈ 3.67` to layer 1’s
  attention score for `O` for 500 steps, then fade it linearly to zero by
  step 1,000. With equal scores elsewhere, this restores E3’s initial 1/14
  share.
- **Positional encoding would not help on its own.** However `O`’s score is
  computed, the gradient reaching it still scales with `O`’s small starting
  share.
- **For a retrofit,** pretrained attention is far from uniform: it already
  favours recent and structurally marked positions. The faded head start
  stands in for that prior. A pass would mean that a reader starting with
  some attention on the revised state learns to use it in the full context,
  ignoring the distractors that E3’s readers never learned to ignore.

## How to judge the result

Keep E4’s seeds, schedule and loss. Score all 24 mappings with the head
start removed. Require ≥ 98% in all three oracle seeds before interpreting
main (≥ 90% on marked-edge visits in at least two seeds).

**Predictions.** The oracle passes in 3 of 3; main passes in at least 2 of 3.
In passing runs, after the fade, layer 1 keeps ≥ 0.5 of its attention on
`O`, layer 2 puts ≥ 0.9 on the lock’s correct exit rather than the prompt,
and the layer-1 and layer-2 swaps behave as in E3.

**Is the reader still leaning on the head start?** Until step 1,000, every
check is scored twice, with the head start and without it. On accuracy over
visited samples:

- **Both rise together** (without the head start ≥ 0.5 by step 500): the
  head start triggered learning that stands on its own.
- **Only the run with the head start rises** (≥ 0.5 by step 500, the other
  below): the reader is leaning on it. The fade then decides. If the gap
  closes by step 1,000, the support worked, only later; if not, the reader
  stayed dependent.
- **Neither rises** (with the head start below 0.5 through step 1,000): a
  dilute start does not explain the failure on its own.

**If the oracle fails,** the E line stops here: a fresh reader did not learn
to use the revised state in the full context, even with a head start. The
question then moves to a pretrained model.

[e3]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ddb07aa1227684cf7f0c964a780afd1de0ab506f/looped_lm/extrap/README.md#L5252
[e4]: https://github.com/DavideRossi/TinyRecursiveModels/blob/ddb07aa1227684cf7f0c964a780afd1de0ab506f/looped_lm/extrap/README.md#L5440
