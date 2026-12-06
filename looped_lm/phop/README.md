# p-hop induction

How depth and looping trade against the number of sequential lookups, on a task with a known
depth law, separate from the graph task: a generator, per-position training of the looped LM of
`looped_lm/model` from scratch, a validation, and a grid over effective depth and p. The validation
was first against Saunshi et al. (2025); that target is dropped (their construction is
unspecified and their code unreleased, Step 1), and the study moves to Sanford et al.'s (2024)
protocol.

```
phop/data.py        the task: hops, samplers, batches (pure functions of (seed, index))
phop/train_phop.py  training and evaluation of one run: python -m looped_lm.phop.train_phop
phop/grid.py        the grid: python -m looped_lm.phop.grid run MODEL P | report
slurm/phop.sbatch, slurm/phop_grid.sh
tests/looped_lm/test_phop.py
```

## Task

Sanford, Hsu & Telgarsky (2024), Definition 4.1 (Saunshi et al. 2025, Definition A.1), positions
1 … n:

- find¹(i) = max({0} ∪ {j ≤ i : x_{j−1} = x_i}): the position after the most recent earlier
  occurrence of x_i (one hop is an induction-head step);
- findᵖ(i) = find¹(findᵖ⁻¹(i)), with find¹(0) = 0;
- hopₚ(x)_i = x at findᵖ(i), or ⊥ (undefined) when findᵖ(i) = 0.

Sanford et al. compute hopₚ at every position and leave out the ⊥ positions from the error; Saunshi
et al. only at the last position. The definition allows j = i when x_{i−1} = x_i (a fixed point);
both samplers here never repeat a symbol twice in a row (as Sanford et al.), so it never occurs.

**Here** (`data.py`): 0-based positions, find = −1 and target −1 (masked) when undefined, hop₀ the
identity.
- **Samplers:** `norepeat` (Sanford et al.'s distribution: x₁ uniform, then each symbol uniform
  among the others); `saunshi`, the same drawn again until the last position's hop is defined.
  Despite its name, `saunshi` is **not** an approximation of Saunshi et al.'s construction, which
  plants the chain among filler tokens (below): it is uniform strings conditioned on a defined last
  hop. At n = 256 and p = 16 that condition always holds (16,384 of 16,384 eval sequences), so it
  is the `norepeat` distribution there.
- **Targets:** `all` (hopₚ at every position, ⊥ masked) or `last` (the last position only).
- **Training set:** infinite (every sample new), or `train_size` samples cycled (Saunshi et al.'s
  4M).
- **Defined targets** at n = 256 with the alphabet of 4 (each hop goes back about 3 positions):
  98% of positions at p = 1, 95% at p = 4, 81% at p = 16, 62% at p = 32; the last position always.
- A sample is a pure function of (split, seed, index); the held-out set is split `eval`, seed
  12345, indices 0 … eval_samples − 1, the same for every run.

## Training (`train_phop.py`)

The model reads the symbols (vocabulary = the alphabet, no special tokens) and predicts hopₚ at
each position with its tied head: classification per position, not next-token prediction. The
loss is the cross-entropy over the positions with a target. Evaluation every `eval_interval`
steps: accuracy over the positions with a defined hop (`acc_all`) and at the last position
(`acc_last`); the run's metric is `acc_last` for target `last`, else `acc_all`. Options: AdamW or
Adafactor (`torch.optim.Adafactor`), warm-up then cosine to `min_lr_ratio`, early stop
(`stop_extra` steps after `stop_logs` consecutive evaluations at ≥ `stop_threshold`),
`--bench_steps N` (time N steps, write nothing). A run writes `config.json`, `metrics.jsonl`,
`ckpt_latest.pt` (resumed when started again) and at the end `result.json`: the final metric,
`success` (≥ 0.9), the first steps at 0.9 and 0.99, whether it stopped early, the training loss
trend over the last 2,000 steps (`loss_rel_drop`, `loss_decreasing` if > 1%) and `abort_reason`.
A run with `result.json` is done. Input injection in loops is a model option
(`--input_injection`, on by default).

- **Adafactor step (`--adafactor_scale`, false by default):** torch's Adafactor steps by
  max(1e-3, RMS(parameter)) × min(lr, 1/√t), i.e. lr scaled by the parameter's size. Our weights
  start at RMS ≈ 0.02, so lr 1e-3 became steps of about 2e-5, and the first validation (below) sat
  at chance for 200,000 steps. With `adafactor_scale false` the floor is 1 and every step is lr
  (for parameters with RMS ≤ 1, all of ours); `true` restores torch's default.
- **Abort rule (`--abort_step 20000 --abort_tolerance 0.02`):** a long run whose training loss (mean
  of the last 1,000 steps) is within 2% of chance, ln 4 = 1.386, at step 20,000 ends there, with the
  reason logged and in `result.json` (`status`: "aborted: inconclusive, investigate"). An abort is
  not a failed run: it says the optimization never started, which needs a look before any
  conclusion. 2%, because the failed first validation plateaued at 1.365, 1.5% below ln 4. Not
  applied when the cap is at or before `abort_step` (the grid).
- **Smoke test (`--stop_after N`):** the run's real schedule, stopped at step N with a checkpoint
  and `smoke.json`: the run's metric and `passed` (≥ 0.9), the training loss over the last 200
  steps against ln 4 (`left_chance`), and the evaluation; no `result.json`.

## Saunshi et al.'s setup (Section 2.1, Appendix A.1, Table 1)

Alphabet 4, n = 256, p ∈ {16, 32}; 4M training examples, 262k validation and test; width 128, MLP
hidden 512, 8 heads, rotary positions; Adafactor, 200,000 steps, batch 256, lr 1e-3, linear
warm-up (length not stated) and cosine decay; the target at the last position. (k⊗L) is a k-layer
block looped L times; input injection is not mentioned. Accuracy at the last position (chance
25%):

| model | p = 16 | p = 32 |
|---|---|---|
| 6⊗1 | 99.9 | 99.6 |
| 1⊗1 | 48.9 | 49.0 |
| 1⊗6 | 99.9 | 99.5 |
| 2⊗1 | 68.8 | 59.4 |
| 2⊗3 | 99.9 | 99.8 |
| 3⊗1 | 97.2 | 73.0 |
| 3⊗2 | 99.9 | 99.5 |

**Their sequences** (Appendix A.1, the whole description): "we sample instances randomly while
enforcing that there always exists p-hops present in the input sequence. We do this by first
picking the sequence of p-hops randomly and then shuffling them around in a sequence with filler
tokens to be filled by the remaining characters. After the shuffle, we sample the remaining
characters to occur in place of the filler tokens while respecting the p-hop order." So the chain
is planted; the sequences are not uniform strings. Not specified: how the chain's symbols and
positions are drawn, whether neighbours may repeat, how the filler is kept from breaking the
chain, the filler distribution, the answer format and loss masking, the warm-up length and final
lr, and whether p-hop (like their addition task) reports the best of 3 seeds. No code is released
(no link in the arXiv or ICLR PDFs, none found on GitHub or OpenReview). **Dropped as a validation
target** for that reason.

Sanford et al.: a transformer of ⌊log₂ k⌋ + 2 layers computes hop_k (Theorem 4.2, pointer doubling)
and, under a conjecture, depth Ω(log k) is needed (Corollary 4.3). Their code
(github.com/chsanford/hop-induction-heads, commit 5735bca) adds what the paper omits:
- **data:** 98 symbols, alphabet 4, no repeated neighbours, preceded by a token giving k; one model
  for all k, k uniform in 0 … 16 per sequence, fresh samples every step; a target at every position
  (hop_k of that position's symbol), undefined hops as a token `~` in the loss, excluded from the
  error;
- **model:** GPT-2, width 128, 4 heads, GELU MLP 512, learned positions, dropout 0.1 (the default),
  L = 2 … 6, no output head (the logits are the final normed 128-d hidden state);
- **training:** AdamW lr 1e-4, weight decay 0.01, batch 32, 100,001 steps, linear warm-up 1,000 and
  linear decay to 0; one run per configuration (the torch seed is never set);
- **result** (`local/errors.json`, token error per k, 100 sequences per k): the boundary is soft. At
  the headline points the accuracy is L4 k = 4: 0.985, L5 k = 8: 0.963, L6 k = 16: 0.938; one step
  past it, L4 k = 8: 0.784, L5 k = 16: 0.586. No "solved" threshold is stated; with ours (0.9),
  4 layers solve k ≤ 6 (k = 6: 0.938, k = 7: 0.891), 5 layers k ≤ 9 (k = 9: 0.942, k = 10: 0.897),
  6 layers every k ≤ 16 (lowest 0.938 at k = 16). Their accuracy per k:

  | k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | L4 | .999 | .997 | .995 | .985 | .966 | .938 | .891 | .784 | .722 | .641 | .605 | .533 | .470 | .467 | .421 | .388 |
  | L5 | .999 | .999 | .999 | .997 | .988 | .985 | .983 | .963 | .942 | .897 | .852 | .782 | .720 | .661 | .624 | .586 |
  | L6 | 1.000 | 1.000 | .999 | .998 | .997 | .997 | .993 | .994 | .993 | .990 | .989 | .988 | .979 | .973 | .965 | .938 |

**Our deviations:** pre-norm RMSNorm and SwiGLU with hidden size 512, so the MLP has about 1.5× the
parameters of theirs (three 128 × 512 matrices against, probably, two); the tied head; warm-up
2,000 steps (theirs not stated) and cosine to 0; Adafactor with steps of lr, not scaled by the
parameter size (their implementation is not stated; torch's default scaling failed, above);
uniform strings (the `saunshi` sampler) instead of their planted chain; a held-out set of 16,384
sequences in the validation.

## Step 0: step times

Measured on the cluster (width 128, batch 256, compiled): L1 9.1 ms, L8 40.6 ms, a 1-layer core × 8
34.6 ms per step; the first validation logged 30 ms (6⊗1), 26 ms (1⊗6) and 11 ms (2⊗1).

```bash
for m in "--core_layers 1" "--core_layers 8" "--core_layers 1 --n_loops 8"; do
  sbatch -J phop_bench slurm/phop.sbatch train_phop --bench_steps 300 --p 16 --width 128 --num_heads 8 \
      --head_dim 16 --mlp_hidden 512 --batch_size 256 $m
done
```

## Step 1: validation (Saunshi et al., p = 16, last position)

Four runs: 6⊗1, 1⊗6 and 2⊗1 without input injection (their setup), and 1⊗6 with injection.
**Acceptance:** 6⊗1 and 1⊗6 ≥ 99%; 2⊗1 clearly partial (well below 99%, above chance). Their
construction being underspecified, 68.8 is not expected exactly. The grid uses injection, unless
the fourth run shows that it hurts.

```bash
V="--p 16 --target last --sampler saunshi --train_size 4000000 --steps 200000 --batch_size 256 \
   --optimizer adafactor --adafactor_scale false --lr 1e-3 --warmup_steps 2000 --min_lr_ratio 0 --width 128 \
   --num_heads 8 --head_dim 16 --mlp_hidden 512 --eval_interval 5000 --eval_samples 16384 --stop_logs 0"
declare -A M=([val_6x1]="--core_layers 6" [val_1x6]="--core_layers 1 --n_loops 6 --input_injection false"
              [val_2x1]="--core_layers 2" [val_1x6inj]="--core_layers 1 --n_loops 6")
# positive controls: each architecture at p = 1, the same optimizer and schedule, 5,000 steps;
# pass: last-position accuracy >= 0.9 (smoke.json: passed)
for r in "${!M[@]}"; do
  sbatch -J phop_smoke_${r#val_} -t 00:30:00 slurm/phop.sbatch train_phop $V --p 1 --out_dir checkpoints/phop_smoke \
      --stop_after 5000 --eval_interval 1000 --run_name ${r}_p1 ${M[$r]}
done
# then the long runs
for r in "${!M[@]}"; do
  sbatch -J phop_${r} --time=10:00:00 slurm/phop.sbatch train_phop $V --out_dir checkpoints/phop_val2 --run_name $r ${M[$r]}
done
```

A run that hits the time limit resumes from its checkpoint when submitted again.

**First attempt (`checkpoints/phop_val`, torch's Adafactor scaling): all four failed.** Last-position
accuracy 0.316–0.318 (chance 0.25) for all 200,000 steps, training loss about 1.365 from step 20,000
on, identical to three decimals across the four models: the optimizer barely moved the weights
(steps of lr × RMS ≈ 2e-5). On a small CPU problem (p = 1, 1,500 steps) torch's Adafactor reached
0.48, AdamW and Adafactor with steps of lr 0.995 by step 500. The rerun uses `--adafactor_scale
false` (the default now), in `checkpoints/phop_val2`, after a positive control of each
architecture: p = 1, last position, the same optimizer and schedule, 5,000 steps (`--stop_after
5000`, in `checkpoints/phop_smoke`), passing at last-position accuracy ≥ 0.9. (A 2,000-step smoke
test at p = 16 could only be inconclusive: the warm-up ends at step 2,000.)

**Second attempt (`checkpoints/phop_val2`, steps of lr): inconclusive, and the target dropped.** The
positive controls passed (`checkpoints/phop_smoke`, last-position accuracy at step 5,000: 6⊗1
0.9998, 1⊗6 0.9997, 1⊗6 with injection 0.9994, 2⊗1 0.9905). At p = 16 all four long runs aborted at
step 20,000: last-position accuracy 0.311–0.314 (1⊗6 with injection 0.250), training loss flat at
about 1.367 from step 3,000. The plateau is a positional shortcut: 16 hops go back 47.5 ± 9.7
positions (each hop about 3), so the last hop lands at positions 189–222 (5–95%; 70% in 200–219),
and the most frequent symbol in positions 190–224 scores 0.312. The same shortcut exists with
per-position targets (the majority symbol 30–65 positions back: 0.306 at p = 16). It comes from
uniform strings, not from the redraw, which never fires here. Saunshi et al.'s planted chain may
not have it, so these runs cannot be compared with their Table 1; the 200k-step reruns were not
submitted, and Saunshi et al. are dropped as a target (above).

## Step 2: the grid (`grid.py`, `slurm/phop_grid.sh`)

- **Models:** two ladders, so that every effective depth from 2 to 8 has a fixed and a looped
  model: L1 … L8 (fixed depth) and loop1x2 … loop1x8 (P = K = 0, a 1-layer core looped n times,
  with input injection). Optional, last: loop2x2, loop2x4.
- **p ∈ {1, 2, 4, 8, 16, 32};** predicted thresholds ⌊log₂ p⌋ + 2 = 2, 3, 4, 5, 6, 7 (L5 and L7 are
  needed to test the law). 5 seeds.
- **Every run:** width 128, 8 heads of 16, SwiGLU 512, n = 256, alphabet 4, `norepeat`, per-position
  targets, Adafactor lr 1e-3, warm-up 2,000, cosine over a 20,000-step cap, batch 256, evaluation
  every 500 steps on 4,096 sequences, early stop 2,000 steps after 3 evaluations at ≥ 0.99.
- **Skip-larger-p rule:** one job per (model, p) runs its 5 seeds one after the other; the jobs of a
  model are chained in increasing p, and a job skips its runs (`skip.json`) when every seed at the
  previous p failed (final accuracy < 0.9) or was skipped.
- **Failing runs** record whether the training loss was still decreasing at the cap
  (`loss_decreasing`), to be rerun longer.

```bash
slurm/phop_grid.sh                     # the two ladders (15 models x 6 p, chained per model)
slurm/phop_grid.sh loop2x2 loop2x4     # optional, last
python -m looped_lm.phop.grid report --out_dir checkpoints/phop --json phop_grid.json
```

**Report:** success rates (seeds ≥ 0.9) per (effective depth, p), fixed and looped side by side, with
the predicted threshold marked; per model the largest p solved (a majority of seeds) and with any
seed, steps to 0.9; the fixed ladder against Sanford et al.'s thresholds (4 layers p ≤ 4, 5 layers
p ≤ 8, 6 layers p ≤ 16); whether the largest p solved grows about linearly with depth (one layer
per hop) or exponentially (pointer doubling); the failing runs whose loss was still decreasing.

## Tests (`tests/looped_lm/test_phop.py`, CPU)

- hopₚ (fast) equals a brute-force implementation of the definition on random sequences with
  repeated neighbours allowed (the fixed point included), alphabets 2–5, p = 0 … 10; Sanford et
  al.'s example (`baebcabebdea`, 2-hop: c);
- samples are pure functions of (split, seed, index); no repeated neighbours; `saunshi` always has
  the last hop defined, also after redraws, the same sample in a batch and alone; targets `all` and
  `last`; a finite training set cycles; the training stream is the same for 0 and 2 workers;
- input injection off: n_loops = 1 unchanged, n_loops = 3 the core applied three times without e;
  absent from the saved config when on;
- a short run writes its files and result, is not redone, and resumed after an interruption ends at
  the same weights; the loss covers exactly the positions with a target; target `last` reports
  `acc_last`; `summarize` (steps to the thresholds, loss trend) and early stop;
- the grid: the two ladders' effective depths, the thresholds 2 … 7, the options of a run, the
  skip rule (not after a p where one seed succeeded; after all failed; propagated), the report;
- Adafactor: the first step moves each element of a 1-D parameter by exactly lr
  (`adafactor_scale false`), by lr × RMS with `true`; the abort rule (aborts within the tolerance,
  not with 0, not at the cap; reason logged and in `result.json`); a smoke test writes `smoke.json`
  and no result.
