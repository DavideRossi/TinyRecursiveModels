# TRM on Sudoku-Extreme: halting at inference, extended recursion and latent dynamics

Findings from experiments on the Tiny Recursive Model (Jolicoeur-Martineau, 2025) trained with
the reference Sudoku-Extreme recipe. All numbers come from the per-step capture and the analysis
script and report notebook in this repository.

## Setup

- **Model:** TRM, attention-free variant (sequence-axis MLP mixing), reference recipe: up to 16
  supervision steps, deep supervision, ACT halting during training only. The halting head
  (`q_head`) is a linear readout of the first prefix position of z_H, trained with binary
  cross-entropy to predict "the current answer is entirely correct" (`no_ACT_continue: True`).
- **Reference evaluation protocol:** every puzzle runs all 16 steps; the halting head is unused.
- **Per-step capture:** for every test puzzle and step, the halt logit, the all-cells-correct
  flag, the number of wrong cells, a hash of the predicted grid, and the relative change of z_H
  and z_L.
- **Analysis:** 422,786 test puzzles, split at random into a selection split (20%), used only to
  choose thresholds, and a report split (338,029 puzzles), on which everything below is reported
  unless stated otherwise. Confidence intervals are bootstraps over puzzles.
- **Operational curve:** for a threshold t, each puzzle stops at the first step whose halt logit
  is at least t, or at the step limit. The curve plots the share of puzzles correct at their own
  stopping step against the mean stopping step. The **oracle** stops each puzzle at the first
  step where its answer is correct (it needs the ground truth and is a bound, not a method).

## 1. The halting head works at inference

Accuracy @ mean steps, report split:

| step limit | all steps | oracle | head, t = 0 | head, selected t ≈ 5.27 |
|---|---|---|---|---|
| 16 | 0.871 @ 16 | 0.871 @ 4.98 | 0.850 @ 4.96 | 0.871 @ 5.06 |
| 32 | 0.914 @ 32 | 0.914 @ 6.66 | 0.892 @ 6.62 | 0.914 @ 6.73 |
| 64 | 0.941 @ 64 | 0.941 @ 8.91 | 0.919 @ 8.85 | 0.941 @ 8.97 |
| 128 | 0.957 @ 128 | 0.957 @ 12.09 | 0.935 @ 11.96 | 0.957 @ 12.12 |

- **The head is at the oracle.** At the selected threshold, its mean stopping step is within
  0.03–0.08 steps of the oracle's at every limit, at the same accuracy to three decimals: it
  loses about 13–14 puzzles out of 338,029 (about 4 × 10⁻⁵), a small difference that the
  bootstrap interval nonetheless separates from zero.
- **The training threshold is too permissive.** t = 0 (probability 0.5) costs about 2 points at
  every limit: the head calls some wrong intermediate answers solved. The selected threshold
  corresponds to a probability of about 0.995, which fits the asymmetric costs: stopping wrongly
  costs a wrong answer, continuing wrongly costs one step. The same threshold is selected at
  every step limit.
- **Practical consequence:** with the head and a limit of 128 steps, the model reaches 95.7% at
  12.1 steps on average, against 87.1% at 16 steps under the reference protocol.
- **Why it isn't part of the reference protocol:** TRM's evaluation code, inherited from HRM,
  forces all steps "to guarantee the same halting steps inside a batch", a batching convenience,
  and the TRM paper reports accuracy at 16 steps. Adaptive halting itself isn't new: HRM's
  Figure 5 reports the mean compute steps under ACT. What this analysis adds is the head's
  operating curve against the oracle, a threshold calibrated on held-out puzzles, and its
  behavior beyond the training limit.
- **Well below the oracle point the head is worse than a fixed step count.** It only answers
  "solved now", so unsolved puzzles always run to the limit. At the 128-step limit, the head's
  curve falls below the fixed-step curve under about 11.4 mean steps (between 11.4 and 12.1 it
  still wins, e.g. 0.850 against 0.841 at 11.4), and at the selected threshold the puzzles that
  run to the limit account for about 45% of the total compute.

## 2. Extended recursion

- Trained with 16 steps, the model keeps solving puzzles when the recursion continues: 87.1%,
  91.4%, 94.1% and 95.7% at 16, 32, 64 and 128 steps.
- Each doubling of the limit removes about 30% of the remaining failures. The share of
  still-unsolved puzzles solved at a given step falls from about 4% at step 16 to about 0.35%
  at step 128: a heavy tail, not a constant rate.
- Solved puzzles stay solved: at most one puzzle out of 338,029 goes from correct to wrong.
- **Prior and independent evidence.** HRM (Wang et al., 2025, Figure 5) already showed a form of
  this: a model trained with M_max = 8 keeps gaining accuracy when run with M_max = 16. Krishna
  et al. (2026) report the same on 1,000 hard puzzles extended to 512 steps.

## 3. Latent dynamics

- **Solved puzzles settle, unsolved ones keep moving.** At long horizons, a solved puzzle's
  state changes by about 2.7% per step (z_H) and 1.6% (z_L); an unsolved puzzle's by about 27%
  and 58%, flat from about step 8 onward. So the stability of a solved answer lies in the latent
  state itself, not only in the readout.
- **Unsolved puzzles are far from the solution and finish abruptly.** The median unsolved puzzle
  has about 31 wrong cells out of 81 and changes about 8 cells per step. Chance of being solved
  at the next step, given the number of wrong cells (pooled over steps, range over limits
  16–128):

  | wrong cells | 1 | 2 | 3–4 | 5–8 | 9+ |
  |---|---|---|---|---|---|
  | solved at the next step | 0.9999 | 0.999 | 0.999 | 0.93–0.96 | 0.06–0.15 |

- **Few puzzles get stuck.** About 130 puzzles freeze by step 4 and never change again (in the
  128-step capture, 127 of the 146 puzzles classified as frozen first repeat their grid at steps
  2–4). The detection rule inflates both the frozen and the cycling counts: a first repeat at
  the last step trivially "holds to the end" (10 of the 146 frozen puzzles repeat only there),
  and most apparent cycles are of this kind. Among puzzles still unsolved at the end, the share
  that revisit an earlier grid grows from 3.7% at 16 steps to 58% at 128.
- **Reading:** the recursion behaves like a search that wanders until it lands on the solution,
  which is absorbing.

## 4. Perturbations and restarts

- **The dynamics of unsolved puzzles are effectively chaotic.** In a first trial on 402 retried
  puzzles (from a subset that was probably not random: its 32-step accuracy is 89.7%, against
  91.4% on the report split), Gaussian noise on the state, from 0.1% to 100% of its norm, left
  the share solved in 32 extra steps about unchanged (means per noise scale 28–30%, single seeds
  25.6–33.1%, against 28.6% for plain continuation) but changed which puzzles got solved.
  Restarted attempts almost always end on distinct grids (7.7 of 8 attempts on average).
- **For the 16-step model, restarting is about as good as continuing.** In a random sample of
  50,000 test puzzles (40,204 in the report split), 3,453 were not accepted by the head after 32
  steps; continuation solves 32.1% of them in 32 more steps. With the same extra budget, three of
  four sequential noisy-restart variants solve 1.9 to 4.3 points more (best: 4 attempts of 8
  steps at noise 0.3, +4.3 points [+2.4, +6.1]); the fourth (8 attempts of 4 steps at noise 0.1)
  does not beat continuation (−1.2 [−3.1, +0.8]). The best variant raises overall accuracy on
  the sample by about 0.4 points (94.1% to 94.5%). These gains are net of false acceptances,
  which noisy restarts introduce: 28 and 56 wrong answers accepted out of 3,453 in the two
  variants at noise 0.3, against 1 for continuation.
- **Unfamiliar states break the head.** Restarting from the initial state plus noise at full
  scale led to about 174 of 402 retried puzzles being accepted with wrong answers, while
  mid-trajectory noise of the same size caused none. The model has only ever seen one starting
  state. This is the clearest instance of the head's overconfidence outside its training
  distribution; the false acceptances at noise 0.3 above are a milder form of it.

## 5. The training horizon

- **A model trained with 4 supervision steps** solves more puzzles at step 1 (27.9% against
  15.8%), matches the 16-step model through step 4, then falls behind: 87.4% against 91.4% at 32
  steps. Its per-step solving rate is about a quarter lower at steps 5–11 (0.75–0.77 of the
  16-step model's) and 28–41% lower at steps 12–32 (0.59–0.72), the gap widening. Its unsolved
  states also move more (a median of 13 cells changed per step against 8; z_H change 33% against
  27%).
- **Short restarts recover about half of the gap.** In the same 50,000-puzzle sample, on
  puzzles not accepted after 32 steps, 8 noisy restarts of 4 steps (noise 0.3), which keep the
  4-step model inside its trained horizon, solve 37.7% against 21.4% for continuation (+16.2
  points [+14.7, +17.8]); the same strategy gives the 16-step model +3.0 points. At a 64-step
  budget, the 4-step model goes from 89.8% to 91.9% overall, closing 49% of its gap to the
  16-step model with plain continuation (45% if that model restarts too). So about half of its
  deficit is in handling recirculated state rather than in Sudoku knowledge.
- **Supervising late states directly does not help.** A run that delays supervision by a random
  number of unsupervised warm-up steps (warm-up probability 0.5, solved puzzles released at the
  end of warm-up, supervised volume matched to the 4-step run) reaches 79.2% at 32 steps against
  87.4%, and is less stable (12 solved puzzles later lost, against 0–1 in every other run). An
  earlier version was inconclusive: it had about 30% less supervised volume, and about 61% of
  the sequences reaching the end of their warm-up were already solved, so little of the late
  supervision went to unsolved puzzles (from training logs not kept in this repository). Two
  readings remain open: gradients from wandering late states interfere with what the network
  learns for early steps, or the 16-step model's advantage comes from supervision along
  continuous trajectories from step 1, which warm-up removes.

## 6. Methodological notes

- **A detached copy of an attached head measures nothing about the backbone.** Detaching blocks
  the copy's gradient into the backbone, not the benefit it draws from a backbone shaped by the
  attached head. With the same initialization, inputs, target and an element-wise optimizer, the
  two heads should follow the same trajectory; in practice their training losses matched to four
  or five significant digits, and their captured halt logits agree in 99.4% of entries, the rest
  within bf16 rounding. Comparing head designs fairly needs a backbone trained without any
  halting loss, or one run per attached head.
- **GPU nondeterminism is amplified by the chaotic dynamics:** tiny numerical differences change
  which unsolved puzzles get solved.
- **Thresholds are model-specific:** the 4-step model's selected threshold is 7.05, against 5.27.

## 7. Open questions

- **Head-free halting** from the latent dynamics: stopping when the state settles, as in the
  convergence-based exit of recurrent-depth language models (Geiping et al., 2025), or right
  after the large z_H update that Krishna et al. observe at the solving step. The capture already
  holds the data to compare these with the head.
- **An uncertainty veto** (per-cell output entropy or margin) as an external check on the head,
  tested on the out-of-distribution restart states where the head fails.
- **Failures and difficulty:** whether the unsolved puzzles are those a classical solver needs
  more backtracking for. On their 1,000 puzzles, Krishna et al. find that never-solved puzzles
  are not harder by solver rating, if anything easier (median rating 20 against 27 for puzzles
  solved early; ρ = +0.095, p = 0.003, between rating and ever being solved).
- **A randomized training horizon** with supervision from step 1, to separate the two readings
  of the warm-up result.

## References

- A. Jolicoeur-Martineau, "Less is More: Recursive Reasoning with Tiny Networks",
  arXiv:2510.04871, 2025.
- G. Wang et al., "Hierarchical Reasoning Model", arXiv:2506.21734, 2025.
- H. Krishna, S. Singh, S. Ebert, H.-Y. Sun, "When Recursive Models Finish Computing",
  arXiv:2609.26487, 2026.
- J. Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth
  Approach", arXiv:2502.05171, NeurIPS 2025.
