# Can the feedback head read the walker's own states?

*Latent reasoning project · Discussion draft · 30 December 2026*

Every feedback head so far has read a reconstructed record. The hintable
walker makes the first attempt, but the record of that attempt comes from
the frozen stage A walker, teacher-forced along the path the hintable walker
chose, with its query naming that choice ([record][record],
[features][features]). The question at the start of this line was whether
two walkers with different weights carry the same information. **Can the
head learn from the hintable walker's actual internal states instead?** If
it can, one scaffold goes, and the head may gain something the
reconstruction cannot give it: the walker's own confidence.

## One change

The failed walk's record comes from the hintable walker's own greedy first
walk, with empty hints. Its entries are taken at the same steps as before:
- **h₁:** the step at X that decodes A, with A's observed type added, as now;
- **h₂:** the step with E(A) as input, which decodes A₁;
- **h₃:** the step with E(A₁) as input;
- **u:** the outcome entry.

The path, and so the labels A, A₁ and B, are unchanged; only the
representation differs.

**What stays:**
- **The requirement episode.** o′ still comes from C1's frozen merge, which
  was trained on stage A states; giving it the hintable walker's states
  would make two changes at once. C1's dependence on stage A is the next
  scaffold to remove, in a later step.
- **Everything else from step 5 at H** ([result][step5]): the walkers (long
  s0 and long s1), the pools and their two tables per tree, J_new, the tie
  rule at 0.99, the criterion and the scoring.

## What the reconstruction cannot carry

The stage A walker copies a choice it was told; it doesn't make one. The
hintable walker's state at X should record how close its own choice was.
In step 5 that closeness decides whether the coin fires on the retry ([coin
rates][precheck]): under (empty, A₁) at H, it fires on 44% of trees on long
s0 and 55% on long s1. The [margin check][margin] already found that the
walker's flips follow its margin.

So with its own states, a head could favor A where the walker was unsure,
and leave the favorite empty where it was sure. That would cut its exposure
to collisions on mismatches.

## Pre-check before training

On the score trees, per walker, both record sources:
- **Names:** the [staged probe][probes] for A at h₁ and for A₁ at h₂ and h₃,
  fit and scored within each kind of failure (even and odd trees).
- **Confidence:** a logistic probe from h₁ to whether the coin fires under
  (empty, A₁) at H, fit on even trees and scored on odd ones by AUC. Also a
  ridge probe from h₁ to the leader's share at X in the first walk, with
  its R².

**The gate.** Training goes ahead only if A reads ≥ 0.9 from the own h₁ on
both kinds of failure, on both walkers. Otherwise the head couldn't name A
from the walker's own states: report the probes and stop.

**The secondary read is read only if** the confidence probe's AUC from the
own h₁ is ≥ 0.7. Below that, the information isn't there to use.

## Training

- **Each job trains both record sources side by side,** on the same batches:
  {stage A record, own record} × {shared, independent} × {oracle, C1}, under
  J_new at H. The controls, each withholding one input, train for the own
  record with independent merges. That's 14 head sets per job.
- **The stage A cells replicate step 5,** same initialization and batches,
  which gives a check for free.
- **The jobs:** one per walker and head seed (step 5's replicates, head
  seeds s, s+100, s+200): 6 jobs.
- **The own records are computed once,** in one job pinned to L40S, for the
  pool, score and check trees, beside the existing tables. Training never
  runs the hintable walker, and the records don't depend on the GPU the
  training lands on. Size: about 0.8 GB per walker in fp32.
- **Cost:** about 6 GPU-hours, plus the record job.

## Measurements

As in step 5, at H, on the score trees:
- expected two-attempt success and retries per kind;
- the favorite-off drop on matched retries, against G/2;
- the favorite's class probabilities per condition;
- the swap test;
- probes for A and A₁ per kind on each merge, and the attention split;
- whether each head set learned the match.

New: on matched failures, the favorite's mean mass on A where the coin
fires under (empty, A₁) and where it doesn't, and the difference between the
two.

## Predictions and readings

Set before results.

1. **Pre-check:** A reads ≥ 0.9 from the own h₁ on both kinds and both
   walkers, and A₁ ≥ 0.9 from the own h₂ or h₃. The confidence probe's AUC
   is ≥ 0.7 from the own h₁, and ≤ 0.6 from the stage A h₁.
2. **Parity, the primary read:** each own-record cell's verdict under step
   5's criterion equals its stage A pair's, on both walkers. That is,
   learned for the independent oracle, the shared oracle and the independent
   C1; not learned for the shared C1. Moderate confidence.
3. **A check:** the stage A cells reproduce step 5 within 0.005 expected
   overall where they run on the same GPU type as step 5's job; elsewhere,
   the difference is reported.
4. **The secondary read:** in the own-record cells that pass, the favorite's
   mass on A on matched failures is higher where the coin fires than where
   it doesn't, by ≥ 0.1. In the stage A cells, the difference is below 0.05.

**Readings,** per source and per walker:
- **Parity holds:** the head learns from the walker's own states as well as
  from the reconstruction, and the recorder scaffold can go.
- **Own-record cells fail where stage A cells pass:** the reconstruction
  carried something the own states don't make readable to the merge. The
  probes say what.
- **Own-record cells pass where stage A cells fail** (shared C1 is the
  candidate): the walker's own states carry more than the reconstruction.
- **The secondary read met:** the head uses the walker's confidence, which
  the reconstruction could not give it.

Any other pattern is recorded and examined before it is read.

## The scaffolding that remains

After this step, if it succeeds:
- C1's merge, trained on stage A states, for the requirement;
- the observed type, injected into h₁ rather than seen by the walker;
- the outcome entry, supplied by the harness;
- the fixed, named hint slots;
- the exact enumeration of 49 hint pairs, which the objective depends on.

The first two are the natural next candidates.

[record]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/hint_learned.py#L19-L25
[features]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/hint_pilot.py#L215-L233
[step5]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L8337
[precheck]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L8185-L8188
[margin]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L6291
[probes]: https://github.com/DavideRossi/TinyRecursiveModels/blob/1432e5864beccf89fde6fbb51cd8f09d19335bd1/looped_lm/extrap/README.md#L7027
