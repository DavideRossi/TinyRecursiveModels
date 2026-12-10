# p-hop induction

How depth and looping trade against the number of sequential lookups, on a task with a known
depth law, separate from the graph task: a generator, per-position training of the looped LM of
`looped_lm/model` from scratch, a validation, and a grid over effective depth. The validation
was first against Saunshi et al. (2025), one p per run; that target is dropped (their construction
is unspecified and their code unreleased, Step 1), and the whole study now follows Sanford et
al.'s (2024) protocol (one model per architecture and seed, trained on a mixture of k with k as a
prefix token, evaluated per k), so that validation and grid are the same runs (Steps 3 and 4).

```
phop/data.py        the task: hops, samplers, batches (pure functions of (seed, index))
phop/train_phop.py  training and evaluation of one run: python -m looped_lm.phop.train_phop
phop/grid.py        validation and grid: python -m looped_lm.phop.grid run MODEL | report | compare
phop/loop_stats.py  the core's states of a checkpoint (injection): python -m looped_lm.phop.loop_stats CKPT
phop/probe.py       accuracy per k and landing distance, in distribution and long-hop OOD: python -m looped_lm.phop.probe CKPT ...
                    (--report RUN_DIR: the reach and the cells per k, over seeds;
                     --rows RUN_DIR: per run, the rows of the decision rule and the verdict;
                     --loops n n+1 2n CKPT ...: a looped checkpoint at other iteration counts;
                     --loops_report RUN_DIR)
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
- **Mixed k (`k_max ≥ 0`, Sanford et al.'s protocol):** each sample draws k uniformly from
  0 … k_max (from its own generator, before its symbols) and is the token `alphabet + k` followed
  by n symbols (`norepeat`); the targets are −1 at the k token and hopₖ of every symbol after it
  (⊥ masked: a deviation from their `~` target, which is in their loss but not their error). The
  vocabulary is the alphabet and the k_max + 1 k tokens. Defined targets at n = 256: 100% at
  k = 0, 98% at 1, 90% at 8, 81% at 16, 71% at 24, 62% at 32.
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
(`--input_injection`, on by default; `--injection add|linear`, below).

**Mixed k (`--k_max K`):** the loss and the predictions use the alphabet's logits only (a k token is
never predicted). Each evaluation adds `acc_k{k}` and `n_k{k}`: the accuracy over the defined
positions of the held-out sequences with that k, pooled (Sanford et al.'s metric). `result.json`
adds `acc_per_k` (final), `largest_k_solved` (the largest k such that every k′ ≤ k is at ≥ 0.9; −1
if k = 0 fails), `first_step_solved_k` (per k, the first evaluation where the largest k solved was
≥ k) and `success` (every k solved). AdamW's betas are options (`--beta1 0.9 --beta2 0.999`, torch's
defaults and Sanford et al.'s; the AdamW parameter groups decay neither the embedding, the norm
gains nor the injection map). **Looped models** (n_loops > 1) write `loop_stats.json`: for each
iteration i, RMS(sᵢ), RMS(sᵢ)/RMS(e) and the mean cosine between sᵢ and e, on 64 held-out
sequences, at initialization and at the end (also in `result.json`); `phop/loop_stats.py`
computes the same for any checkpoint.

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

**Our deviations (the Saunshi validation, Steps 1–2):** pre-norm RMSNorm and SwiGLU with hidden size 512, so the MLP has about 1.5× the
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

## Step 2: dense single-p checks (`checkpoints/phop_val3`)

The setting of the original grid (one p per run, per-position targets, `norepeat`, n = 256, the
Adafactor recipe above, 20,000 steps), at p = 16, one seed each:

| run | left the 0.31 plateau | final acc_all | training loss at 20k | still decreasing |
|---|---|---|---|---|
| 6⊗1 | about step 12,500 | 0.547 | 0.967 | yes (5.9% over the last 2,000 steps) |
| 1⊗6, no injection | about step 11,000 | 0.426 | 1.185 | yes (2.3%) |
| 1⊗6, additive injection | never | 0.313 | 1.362 | no (flat from step 3,000) |

Per-position targets let the models leave the positional shortcut, but only after about 11,000
steps, and the cosine schedule (lr → 0 at the 20,000-step cap) stopped them while they were
improving: a single p with that cap would have recorded failures that are budget limits. With
additive injection 1⊗6 never left the plateau here or with last-position targets (Step 1). Hence
the move to Sanford et al.'s protocol (mixed k, budget from the validation curves) and the
injection test below.

## Injection

**Accumulation.** With `injection add` the core's input at iteration i + 1 is sᵢ + e, and the core
is pre-norm residual, so its output keeps that e: after i iterations the state holds i copies of
e. Measured at initialization (1-layer core × 6, width 128, 4 heads of 32, SwiGLU 512, 64 sequences
of 99 tokens):

| after iteration | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| RMS(sᵢ)/RMS(e), additive | 1.00 | 2.01 | 3.01 | 4.02 | 5.02 | 6.02 |
| cos(sᵢ, e), additive | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 |
| RMS(sᵢ)/RMS(e), none | 1.01 | 1.03 | 1.05 | 1.09 | 1.14 | 1.19 |
| cos(sᵢ, e), none | 0.995 | 0.980 | 0.958 | 0.930 | 0.897 | 0.862 |

(With additive injection, sᵢ − i·e has RMS 0.007 per iteration against 0.09 for e.) Every
iteration's normed input is then almost the same direction e, and a feature written by an early
iteration is diluted by the copies of e added after it. `injection linear` (Huginn-style)
replaces the sum with sᵢ₊₁ = core(W [sᵢ ; e]), W a learned 2d → d map shared across iterations,
initialized to [I, I] / 2 and not weight-decayed: nothing accumulates. Every looped run records
`loop_stats.json` (init and end); `phop/loop_stats.py` measures a checkpoint after the fact:

```bash
python -m looped_lm.phop.loop_stats checkpoints/phop_val3/val_1x6inj_all/ckpt_latest.pt
```

The graph-task looped models (P2C4K2) used the additive injection, so the finding there that the
looped models reach phase 1's criterion later (README §6, "Pipeline") may be confounded with it.

**After training.** Under the earlier Adafactor recipe (lr 1e-3, steps of lr), the additive state
exploded: RMS(sᵢ)/RMS(e) about 925–1,000 at every iteration for 1⊗6 with per-position targets
(`phop_val3/val_1x6inj_all`, cos 0.14–0.18) and 1.0e5–3.6e5 with the last-position target
(`phop_val2/val_1x6inj`, cos about 0.11), against 21–43 without injection (`val_1x6_all`). So the
earlier "injection hurts" result (Steps 1–2: 1⊗6 with injection never left the plateau) is
confounded with that recipe. Under the adopted recipe (AdamW 3e-4, Step 3) nothing exploded: the
additive state peaks early (64–178× RMS(e) at step 1,000), then settles at 20–25× after the 6th
iteration with cos(s, e) about 0.03, so the core's own features dominate the copies of e; the
linear variant peaks at 57–74× at step 1,000, settles at 3 by step 5,000 and ends at 6–7 (bounded,
so no RMSNorm after W); without injection the ratio grows steadily to 9–10 at the end.

**Decision: no injection for the grid**, by the rule fixed before Step 3. The three variants tied
at the ceiling (every seed solved k ≤ 16, mean largest k 16.0 for each), so the tie is
uninformative; speed points the same way: k ≤ 16 first solved at steps 4,000–5,000 without
injection (like L6, 3,000–7,000), 6,000–11,000 with the linear map, 9,000–10,000 with additive
injection.

## Protocol (Sanford et al.'s, adopted for Steps 3 and 4)

One model per (architecture, seed), trained on k uniform in 0 … k_max with k as a prefix token;
per-position targets; undefined hops masked; accuracy per k. Every run (`grid.COMMON`): width 128,
4 heads of 32, SwiGLU 512, alphabet 4, `norepeat`, AdamW lr 3e-4 (their 1e-4 at batch 32, scaled
for batch 256), betas (0.9, 0.999), weight decay 0.01, warm-up 1,000, cosine to 10%, batch 256, no
early stop, evaluation every 1,000 steps on 8,192 held-out sequences (about 480 per k at
k_max = 16, 250 at 32). **Deviations from their code:** our model (pre-norm RMSNorm, RoPE instead
of learned positions, SwiGLU 512 with about 1.5× their MLP parameters, the tied head where they
have none, no dropout where theirs is 0.1); ⊥ masked instead of their `~` target; batch 256 and
the lr above instead of batch 32 and 1e-4; cosine to 10% instead of linear to 0; 3 or 5 seeds
where they ran one.

**Theory marker:** depth d suffices for k ≤ 2^(d−1) − 1 (d ≥ ⌊log₂ k⌋ + 2): L4 → 7, L5 → 15,
L6 → 31, L7 → 63.

## Step 3: validation (Sanford et al.'s setting)

N = 98 symbols, k = 0 … 16, 50,000 steps (12.8M sequences, 4× theirs): L4, L5, L6, and loop1x6 in
the three injection variants (`loop1x6` additive, `loop1x6_noinj`, `loop1x6_lin`), 3 seeds each, 18
runs. **Acceptance (one-sided):** for every k ≤ 16, our mean over 3 seeds ≥ Sanford et al.'s
accuracy − 0.05 (L4, L5, L6; doing better is fine). **Sanity flag, not a criterion:** a run solving
k beyond its depth's bound is investigated before the grid. **Injection rule (fixed before the
runs):** the loop1x6 variant with the largest mean `largest_k_solved` over its 3 seeds; on a tie,
no injection. The grid's step budget is set from where the validation's per-k curves flatten.
The report (`--validation`) also gives the three variants next to L6 (largest k per seed, mean
accuracy per k), their loop stats at the end per iteration, the largest RMS ratio seen at any
evaluation (looped runs log `loop/rms_ratio` and `loop/cos_e` at every evaluation) and the loss
spikes (`loss_spikes` in `result.json`: logged 100-step windows after step 1,000 whose mean loss
is more than 20% **and** more than 0.05 nats above the previous window's, with the largest
single-step loss, `train/loss_max`). "Still decreasing" needs a drop over the last 2,000 steps of
more than 1% **and** more than 0.01 nats. (Without the absolute floors, both fired on noise at
losses near 1e-4: 129–155 "spikes" per run. The report recomputes both from `metrics.jsonl`, so
the floors apply to finished runs.)

```bash
VALIDATION=1 SEEDS="0 1 2" OUT_DIR=checkpoints/phop_sanford \
    slurm/phop_grid.sh L4 L5 L6 loop1x6 loop1x6_noinj loop1x6_lin
python -m looped_lm.phop.grid report --out_dir checkpoints/phop_sanford --validation
```

**Result (`checkpoints/phop_sanford`): passes, and the sanity flag fires.** Every run of every
model solved every k ≤ 16 (all 18 runs; 6–8.5 ms per step, 7–15 minutes per run):

| k | 4 | 8 | 12 | 16 | k ≤ 16 first solved |
|---|---|---|---|---|---|
| L4, ours (mean of 3) | 1.000 | 1.000 | 1.000 | 0.992 | steps 9,000–13,000 |
| L4, Sanford | 0.985 | 0.784 | 0.533 | 0.388 | |
| L5, ours | 1.000 | 1.000 | 1.000 | 1.000 | 3,000–5,000 |
| L5, Sanford | 0.997 | 0.963 | 0.782 | 0.586 | |
| L6, ours | 1.000 | 1.000 | 1.000 | 1.000 | 3,000–7,000 |
| L6, Sanford | 0.998 | 0.994 | 0.988 | 0.938 | |

No real loss spikes and no run still decreasing (with the floors). L4 and L5 solve beyond their
bounds (7 and 15) on every seed. Nothing proven is contradicted (2^(d−1) − 1 is what pointer
doubling is shown to reach; the lower bound is conditional and asymptotic), but the depth law the
grid is meant to test does not show at this N. Two explanations: (1) a window strategy: on 4
symbols each hop goes back about 3 positions, the 16th lands 46 ± 10 back (97% within 64), and a
model with relative (RoPE) attention could read a window of recent symbols and look the answer up;
(2) Sanford et al.'s models were held back (dropout 0.1, learned absolute positions, linear decay
to 0, 3.2M sequences — about what our L4 needed to solve k ≤ 16). **The grid waits** for:

1. **the ladder below L4** in the validation setting (L1, L2, L3, 3 seeds): if L2 or L3 solve k = 16
   too, this N and alphabet cannot test the law;
2. **accuracy per landing distance** (`phop/probe.py`): per k and per 10-position bin of
   i − findᵏ(i); a window model loses accuracy beyond its window, a pointer-following one does not;
3. **a long-hop OOD set** (`sampler skewed`, symbol weights 0.45/0.45/0.05/0.05, no repeated
   neighbours, the same N and k): chains through the rare symbols jump far back (8.7% of the k = 16
   targets land more than 60 positions back, against about 3% in distribution; the mean distance
   is shorter, 35 against 46, since the frequent pair alternates). If L6 fails it too, the test is
   inconclusive (the shift itself is to blame). `probe.py` evaluates both sets.

If 2–3 point to a window strategy, the task is redesigned with a larger alphabet before the grid
(the hop distance grows with the alphabet, so distance and hop count can be varied
independently).

```bash
VALIDATION=1 SEEDS="0 1 2" OUT_DIR=checkpoints/phop_sanford slurm/phop_grid.sh L1 L2 L3
python -m looped_lm.phop.probe checkpoints/phop_sanford/{L4,L5,L6,loop1x6_noinj}_s{0,1,2}/ckpt_latest.pt
```

**Result of the checks: the depth law cannot be tested at alphabet 4, N = 98.**

1. *The ladder below L4* (3 seeds each, largest k solved per seed; mean accuracy at k = 4 / 8 / 16):

   | depth | bound 2^(d−1) − 1 | largest k solved | k = 4 / 8 / 16 |
   |---|---|---|---|
   | L1 | 0 | 1 1 1 | 0.46 / 0.32 / 0.28 |
   | L2 | 1 | 6 5 6 | 0.98 / 0.76 / 0.42 |
   | L3 | 3 | 13 13 13 | 1.00 / 0.99 / 0.81 |
   | L4 | 7 | 16 16 16 | 1.00 / 1.00 / 0.99 |

   Two layers solve 5–6 hops and three layers 13, where doubling allows 1 and 3: the shallow
   models are not composing pointers by doubling. Our curves run about two layers ahead of Sanford
   et al.'s: our L2 is close to their L4 (k = 4: 0.984 against 0.985; k = 8: 0.763 against 0.784;
   k = 16: 0.424 against 0.388), our L3 above their L5.
2. *Accuracy per (k, landing distance), in distribution* (the deciding cells; distance and k are
   correlated, so the pooled distance table is not used; cells with fewer than 100 targets are
   not read). At fixed k, L4 is perfect up to about 60 positions back and falls beyond, on every
   seed: at k = 16, 0.989–0.994 at 50–59 (n 5,798), 0.947–0.969 at 60–69 (n 1,629), 0.852–0.891 at
   70–79 (n 256); at k = 13, 14, 15, 0.964–0.991 at 60–69 (n 356–1,014) and at k = 15 0.771–0.893 at
   70–79 (n 131). L5, L6 and loop1x6 (no injection) stay ≥ 0.988 in every cell up to 79 back (the
   farthest with n ≥ 100). A window of about 60 positions fits L4; L5 and L6 reach past where
   in-distribution chains land.
3. *The long-hop OOD set: inconclusive.* Every model, L6 included, degrades with distance on the
   skewed set (k = 16, 80–89, n 297: L4 0.54–0.57, L5 0.61–0.71, L6 0.67–0.70, loop1x6 0.52–0.63),
   and all lose a little at short distances too (the shift itself). The ordering at long distances
   (L4 below L5 and L6 in about every cell, k = 8 … 16) fits a reach growing with depth but
   decides nothing.

Read together: the reach grows with depth (L2 solves k ≈ 5–6, L3 k ≈ 13, L4 degrades past about 60
positions back), and what matters is the chain's span (k × the mean hop distance) against the
model's reach, not k alone. Hence a redesign of the task (larger alphabet, Step 3b) before the grid.
Two follow-ups, and a check from the logs:

- the probe on L2 and L3 (the reach per depth, measured);
- **L4 with learned absolute positions** (`L4_abs`: `--positions learned`, a learned position
  embedding added to the tokens and no rotary, as Sanford et al.), validation setting, 3 seeds.
  Hypothesis: relative positions (RoPE) make the window strategy easy, which is why our curves
  exceed theirs; if learned positions bring back doubling-like thresholds, that explains the
  discrepancy;
- L4_abs at Sanford et al.'s budget (3.2M sequences), from its `metrics.jsonl`: if it is close to
  their L4, the gap is mostly training budget.

```bash
python -m looped_lm.phop.probe checkpoints/phop_sanford/{L2,L3,L4_abs}_s{0,1,2}/ckpt_latest.pt
VALIDATION=1 SEEDS="0 1 2" OUT_DIR=checkpoints/phop_sanford slurm/phop_grid.sh L4_abs
python -m looped_lm.phop.probe --report checkpoints/phop_sanford
```

**Results of the follow-ups.**

1. *The reach per depth, measured* (`probe.py --report`: the last 10-position bin of the pooled
   profile, k ≥ 1, at ≥ 0.9 in every seed, every earlier bin too; the 3 seeds agree in every row):

   | model | reach | the next bin |
   |---|---|---|
   | L2 | 10–19 | 0.76 at 20–29 |
   | L3 | 30–39 | 0.89 at 40–49 |
   | L4 | 60–69 | 0.87 at 70–79 |
   | L5, L6, loop1x6 (no injection) | ≥ 70–79 | the data stop at 80 |

   About 20, 40 and 70 positions; with three points and 10-position bins, linear and doubling
   growth cannot be told apart. At fixed k the accuracy falls with distance at every depth (the
   window signature): L3 at k = 12, 0.973 (30–39), 0.906 (40–49), 0.655 (50–59), 0.398 (60–69);
   L2 at k = 6, 0.961 (10–19), 0.805 (20–29), 0.428 (30–39). L2 also loses accuracy with k at a
   fixed distance (10–19: 0.998 at k = 2, 0.961 at k = 6, 0.799 at k = 12); part of that may be
   larger k landing farther back within the bin.
2. *L4 with learned positions: not the explanation.* Largest k solved 15, 16, 15 (RoPE L4: 16, 16,
   16); mean accuracy at k = 16 0.908 (RoPE 0.992); the final k first reached at steps
   33,000–39,000 (RoPE 9,000–13,000). Still far beyond the bound (7) and Sanford et al.'s L4 (k ≤ 6
   at 0.9, 0.388 at k = 16). RoPE makes the task easier and faster to learn; learned positions do
   not bring back doubling-like thresholds. *Its accuracy at fixed k also falls with distance,
   more steeply than with RoPE: the window strategy is not a RoPE artifact.* Reach 40–49 (per seed
   40–49, 50–59, 40–49; RoPE L4 60–69 in every seed); at k = 16, 0.964 (30–39), 0.938 (40–49),
   0.869 (50–59), 0.725 (60–69), 0.569 (70–79, n 256), where RoPE L4 has 0.999, 0.998, 0.992, 0.962,
   0.874; at k = 12, 0.995, 0.986, 0.943, 0.792 (30–39 … 60–69) against 1.000, 1.000, 0.997, 0.972.
   Learned positions shorten the window; they do not replace it.
3. *At Sanford et al.'s budget: budget explains only part of the gap.* 3.2M sequences (their 100,001 steps
   of 32) is step 12,500 at batch 256; from `metrics.jsonl`, the mean of the evaluations at 12,000
   and 13,000, mean over 3 seeds; largest k from the mean curve:

   | k | 4 | 6 | 8 | 10 | 12 | 14 | 16 | largest k |
   |---|---|---|---|---|---|---|---|---|
   | L4_abs, 3.2M sequences | 0.999 | 0.987 | 0.958 | 0.907 | 0.830 | 0.734 | 0.655 | 10 |
   | L4_abs, 12.8M (the end) | 1.000 | 1.000 | 1.000 | 0.998 | 0.991 | 0.964 | 0.908 | 16 |
   | L4 (RoPE), 3.2M | 1.000 | 1.000 | 0.999 | 0.997 | 0.992 | 0.975 | 0.921 | 16 |
   | Sanford L4, 3.2M | 0.985 | 0.938 | 0.784 | 0.641 | 0.533 | 0.467 | 0.388 | 6 |
   | Sanford L5, 3.2M | 0.997 | 0.985 | 0.963 | 0.897 | 0.782 | 0.661 | 0.586 | 9 |

   At equal data L4_abs is 0.17–0.30 above their L4 at k ≥ 8, close to their L5: about one layer
   ahead. Of the gap at the end of our training, 50–80% (k = 16 … 8) is already there at equal data;
   the extra training accounts for the rest. The comparison favours them: at step 12,500 our lr is
   still about 0.88 × the peak (cosine over 50,000 steps), theirs has decayed to 0. **Conclusion:
   budget explains only part of the gap; at their 3.2M sequences L4_abs is still about a layer
   ahead of their L4. The rest of the gap is unexplained** (the remaining differences are the
   deviations listed under Protocol; none was tested on its own). The budget does show one thing: L4_abs's largest k grows
   from 10 at 3.2M sequences to 15–16 at 12.8M, so on our models the largest k solved at a fixed
   depth is a snapshot of training, not a limit. Whether theirs would also have kept improving is
   not known (they did not train longer), so their phase transitions may be snapshots too, but
   that is not shown.

**Caveat on the A = 4 window reading (added after Step 3d): not established.** At A = 16 a k just
past 0.9 and still improving falls with distance and later turns flat (Step 3d, "falling, not
converged"). Whether the A = 4 reach had stopped growing cannot be told from what exists:
- only the final checkpoints (step 50,000) were probed, at the end of a cosine schedule (lr at
  0.19 of the peak at 40,000, 0.10 at the end);
- the ks the reading rests on were still rising at the end and are ks just past 0.9. Over the
  last 10,000 (20,000) steps: L2 k = 6 at 0.875–0.914, +0.004–0.006 (+0.014–0.018); L3 k = 12 at
  0.944–0.953, +0.004–0.009 (+0.022–0.029); L4_abs k = 16 at 0.895–0.932, +0.014–0.021
  (+0.045–0.065). `grid report` calls all nine runs still improving (last progress 33,000–50,000);
- read as at A = 16 (`probe --rows`, over the bulk) they fall: L2 k = 6 0.97 / 0.97 / 0.82 (drop
  0.14), L3 k = 12 0.99 / 0.97 / 0.90 (0.09), L4_abs k = 16 0.95 / 0.93 / 0.86 (0.08), the same
  shape as the unconverged A = 16 cases;
- L4 (RoPE) had converged (k = 16 at 0.99, +0.003–0.005 over the last 10,000 steps, last
  progress 18,000–23,000), but its fall is beyond 60 positions, past the 90th percentile of k =
  16's landing distances; over the bulk (30–59) it is flat (1.00 / 1.00 / 0.99, drop 0.01). At
  A = 16 converged, flat ks also decline past their 90th percentile (L4 s0 of Step 3c, ended on
  the window: k = 7 at 0.88 at 240–269, n 280, and 0.78 at 270–299, n 76), so a decline in the
  tail does not separate the two strategies either.

So the A = 4 reaches (about 20, 40, 70) are what the 50,000-step checkpoints show, not shown
limits, and the "window" reading of L2, L3 and L4_abs may be ks still being learned, as at
A = 16. The conclusion that A = 4, N = 98 cannot test the depth law stands: there the chains are
too short to separate the strategies (L4's bulk ends at 59 positions).

## Step 3b: the redesign at alphabet 16

A = 16, N = 512, k = 0 … 16 mixed, dense targets, no repeated neighbours; the model and recipe of
Step 3; L1 … L6 and loop1x2 … loop1x6 (no injection), 3 seeds, 33 runs (`grid run --preset a16`).
At A = 16 a hop goes back 14.6 positions on average (2.9 at A = 4); at N = 512 the 16th lands 227
back (95th percentile 324) and is defined at 53% of positions: the A = 4, N = 98 setting scaled by
5 in distance, so the same k range fits.

**Step time and budget.** Measured at N = 512 (L40S, batch 256, compiled, 7 loader workers):
L1 12.7 ms, L6 54.2 ms, loop1x6 56.0 ms per step, about 4.4 + 8.3·d ms at effective depth d. The
loader keeps up (one worker makes a batch in 61 ms, so 7 make about 115 a second; L1 needs 79).
At A = 4 the deep models solved every k by 3,000–13,000 steps (L4 9,000–13,000, L5, L6 and loop1x6
3,000–7,000), the shallow ones were still gaining until 33,000–41,000 (L2, L3, L4_abs). The cap
stays 50,000, with an **early stop**: once every k is at ≥ 0.99 for 3 consecutive evaluations,
2,000 more steps (with mixed k the stop value is the lowest accuracy over k). A run whose loss is
still decreasing at the cap is extended on its own. Cost: about 17 GPU-h if every run reaches the
cap, about 9 if the deep half (L4 … L6, loop1x4 … loop1x6) stops near 15,000; the longest job
(L6, loop1x6) about 50 minutes.

```bash
PRESET=a16 SEEDS="0 1 2" OUT_DIR=checkpoints/phop_a16 TIME_PHOP=01:15:00 \
    slurm/phop_grid.sh L1 L2 L3 L4 L5 L6 loop1x{2,3,4,5,6}_noinj
python -m looped_lm.phop.grid report --out_dir checkpoints/phop_a16 --looped _noinj
python -m looped_lm.phop.grid compare checkpoints/phop_sanford checkpoints/phop_a16   # largest k per (depth, A)
python -m looped_lm.phop.probe --bin 30 checkpoints/phop_a16/*/ckpt_latest.pt         # no skewed set at A = 16
python -m looped_lm.phop.probe --report checkpoints/phop_a16
```

**Predictions (stated before the runs).**

| | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|
| window: largest k ≈ reach / 14.6 (reach at A = 4: about 15, 38, 60, ≥ 80 positions) | about 1 | 2–3 | about 4 | ≥ 5 | ≥ 5 |
| pointer composition: largest k at most the doubling bound, possibly below | ≤ 1 | ≤ 3 | ≤ 7 | ≤ 15 | all k ≤ 16 |

A window also predicts accuracy at fixed k falling with the landing distance (and it may shrink
faster than 1/A: a windowed position carries 4 bits instead of 2); pointer composition predicts
accuracy at fixed k independent of distance. (The A = 4 results cannot stand for pointer
composition: they came from a window strategy.) The window row's reaches were estimates from the
mean distance per k; measured afterwards (Step 3, follow-up 1), about 20, 40, 70 and ≥ 80
positions, they give largest k about 1, 2–3, 4–5, ≥ 5 (L4 slightly above the estimate).

**Decision rule (fixed before the runs).**
- Per-(k, distance) cells at fixed k (cells with fewer than 100 targets not read): flat → pointer
  composition; falling with distance → window.
- L5 or L6 solving k = 16 with a flat distance profile → pointer composition (a window would need
  a reach of at least about 230 positions).
- Largest k alone is not used to decide for L2 … L4, where the two predictions overlap.

**Result (`checkpoints/phop_a16`; the verdict: Step 3d).** All 33 runs reached the cap
(no run had every k at ≥ 0.99; 17.0 GPU-h, the longest job 50 minutes). Largest k solved per seed,
next to A = 4 (`grid compare`):

| depth | bound 2^(d−1) − 1 | fixed, A = 4 | fixed, A = 16 | looped (no injection), A = 16 |
|---|---|---|---|---|
| 1 | 0 | 1 1 1 | 0 0 0 | – |
| 2 | 1 | 6 5 6 | 1 1 1 | 1 0 1 |
| 3 | 3 | 13 13 13 | 3 3 3 | 2 3 3 |
| 4 | 7 | 16 16 16 | 7 7 7 | 4 5 7 |
| 5 | 15 | 16 16 16 | 11 13 11 | 7 3 9 |
| 6 | 31 | 16 16 16 | 14 9 10 | 3 9 13 (A = 4: 16 16 16) |

- **Per seed, the accuracy per k is a step:** about 1.00 up to the largest k solved, partial one k
  past it (L2 k = 2: 0.59–0.66; L3 k = 4: 0.52–0.77; L4 k = 8: 0.69–0.84), then near chance (0.10–
  0.15; chance 1/16). The means over seeds show plateaus at about 0.4 and 0.7 only because one or
  two of the three seeds solved that k.
- **L1 … L4 sit exactly at the bound in every seed** (0, 1, 3, 7), where the window row predicted
  about 1, 2–3, 4–5. By the rule this does not decide for L2 … L4; the per-(k, distance) cells do.
- **Ks are learned in steps, often in pairs, and still being learned at the cap.** Pairs solved at
  the same or the next evaluation: k = 6, 7 (L4 seeds 0–2 at 25–26, 9, 7 thousand steps; L5 s0 at
  17; L6 s2 at 12; L5 s2 solved k = 5, 6, 7 together at 6), k = 9, 10 (L5 s0 and s2 at 34). New k still arrived late: L5 s1 k = 13 at 32,000; L6 s1
  k = 9 at 43,000; loop1x4 s1 k = 4, 5 at 42,000 and 46,000; loop1x5 s0 k = 6, 7 at 47,000. So for
  L5, L6 and the looped models 50,000 steps is a snapshot, not convergence. The loss-trend detector
  flags only 2 runs (L6 s1, loop1x5 s0): between steps the loss is flat, so it misses staircase
  learning.
- **The plateaus before a step are silent.** Accuracy on the next k sits at about 0.11 for up to
  36,000 steps (loop1x5 s0: k = 6 at chance from 11,000 to 47,000), and the eval loss moves 0.000–
  0.010 nats per 10,000 steps there, no more than in finished runs (L4: about 0.012). A no-progress
  rule (largest k, or some k's accuracy by > 0.05, over a window) applied to these runs stops 4
  looped runs before a later step with a 10,000-step window (loop1x4 s1 at 20,000 with k = 3, later
  5; loop1x4 s2 at 20,000, 3 → 7; loop1x5 s0 at 21,000, 5 → 7; loop1x5 s2 at 26,000, 7 → 9), 3 with
  15,000 or 20,000, 1 with 30,000, none with 40,000. Step 3c uses 40,000.
- **Looped below fixed** at equal effective depth from d = 3, with a wide spread across seeds
  (loop1x6: 3, 9, 13); at A = 4 loop1x6 solved every k ≤ 16. Given the late arrivals, this may be
  slower learning rather than a lower limit. (Step 3c: with up to 200,000 steps the looped models
  mostly catch up.)

## Step 3c: longer runs at alphabet 16

To tell slow learning from a limit: L4, L5, L6, loop1x4, loop1x5 and loop1x6 (no injection), 3
seeds, 18 runs (`grid run --preset a16_long`, `checkpoints/phop_a16_long`): the A = 16 setting with
a **constant lr** after warm-up (3e-4, `--min_lr_ratio 1`), so that a run can be extended, and a
cap of 200,000 steps. L4 is the bridge: it should still reach 7 (the schedule changes from cosine
to constant).

**Stops.** (1) *All solved:* every k ≤ 16 at ≥ 0.99 for 3 evaluations, then 2,000 steps. (2) *No
progress for 40,000 steps* (`--plateau_window 40000 --plateau_delta 0.05`): progress is an
evaluation whose largest k solved differs from the anchor's or where some k's accuracy differs
from the anchor's by more than 0.05; the anchor is the first evaluation, then each progress
evaluation (a slow drift counts once it adds up to 0.05). The window is the shortest with no
false stop on the 50,000-step runs (Step 3b; with this anchored rule as with the window comparison:
4 false stops at 10,000, 3 at 20,000, 1 at 30,000, none at 40,000); those plateaus were measured under a cosine
schedule and over at most 50,000 steps, so longer ones are possible. (3) *The cap.* **L4 and L5
cannot meet the all-solved stop** (bounds 7 and 15 < 16): unless they solve beyond their bound
(the report flags it, `*`), they end by the plateau stop or the cap. A run that ended at its cap is
extended by submitting it again with a larger `--steps` (`EXTRA="--steps 300000"`); one that ended
on the plateau stop, with a larger `--steps` and the window off (`EXTRA="--plateau_window 0"`; a
window longer than the steps it had been flat also works, the same window is refused, since it
would stop again at once). With a decaying lr extension is refused, since the schedule depends on
`--steps`. `result.json` lists the earlier ends (`extended_from`).

**Report** (`grid report`), per run: how it ended (`all_solved`, `plateau`, `cap`, `aborted`; the
earlier ends of an extended run in brackets), the **set of k solved** (accuracy ≥ 0.9, as ranges,
e.g. `0-8,10-15`: holes exist, so the largest k can understate a run), the step of its last
progress and the steps flat since, recomputed from `metrics.jsonl` (so also for the runs of Step
3b), and the beyond-bound flag (`*`: any solved k above the bound). Two lists before it: runs
solving some k beyond their bound, and runs with holes. On the Step 3b runs every run but loop1x6 s0
(flat since 6,000) had progressed within the last 40,000 steps: at 50,000 steps the rule cannot yet
call a run finished.

**Cost.** Step times at N = 512 (L4 and L5 interpolated, loop1x4 and loop1x5 interpolated from
loop1x6): L4 37.6, L5 45.9, L6 54.2, loop1x4 about 39.5, loop1x5 about 47.8, loop1x6 56.0 ms. At the
cap, 3 seeds: 6.3, 7.7, 9.0, 6.6, 8.0, 9.3 GPU-h, about 48 with evaluation; likely 30–40 (L4 should
stop near 50,000–70,000, the others run most of the way). The longest job (L6, loop1x6 to 200,000)
about 3.3 h.

```bash
PRESET=a16_long SEEDS="0 1 2" OUT_DIR=checkpoints/phop_a16_long TIME_PHOP=04:00:00 \
    slurm/phop_grid.sh L4 L5 L6 loop1x{4,5,6}_noinj
python -m looped_lm.phop.grid report --out_dir checkpoints/phop_a16_long --looped _noinj
python -m looped_lm.phop.grid compare checkpoints/phop_sanford checkpoints/phop_a16_long
```

**Result (`checkpoints/phop_a16_long`; the verdict: Step 3d).** 32.4 GPU-h of training
(the longest job 3.0 h). Ends: 2 all solved (L6 s1, s2), 5 at the cap, 11 on the window. These
are new runs from scratch (the same seeds, a constant lr), not continuations of Step 3b's. The k
solved (accuracy ≥ 0.9) per seed, next to Step 3b's 50,000 steps (long: as the runs ended, at most
200,000 steps; depth 5 then extended to 300,000, below):

| depth (bound) | fixed, 50k | fixed, long | looped, 50k | looped, long |
|---|---|---|---|---|
| 4 (7) | 0–7, 0–7, 0–7 | 0–7, 0–7, 0–8 | 0–4, 0–5, 0–7 | 0–7, 0–7, 0–7 |
| 5 (15) | 0–11, 0–13, 0–11 | 0–11, 0–14, 0–13 | 0–7, 0–3, 0–9 | 0–13, 0–13, 0–8 |
| 5 (15), 300k | | 0–11, 0–14, 0–15 | | 0–15, 0–13, 0–10 |
| 6 (31) | 0–14, 0–9, 0–10 | 0–15, 0–16, 0–16 | 0–3, 0–9, 0–13 | 0–16, 0–8 and 10–15, 0–16 |

- **The looped models catch up with budget.** At 50,000 steps they were below the fixed ones from
  depth 3 (Step 3b); here loop1x4 reaches the bound in every seed, as L4 does, and two loop1x6
  seeds solve every k ≤ 16 (s0 by 27,000 steps, s2 by 126,000), as two L6 seeds do (by 70,000 and
  63,000). Step 3b's "looped below fixed" was mostly slower learning. Depth 5 reached its bound
  (15) in no run by 200,000 steps, fixed (11–14) or looped (8–13); by 300,000, in one fixed and
  one looped run (below).
- **Depth 4: at the bound, and one k past it partly.** All six runs solve k ≤ 7; k = 8 is at 0.95
  in L4 s2 (flagged beyond its bound, solved at 63,000 steps), 0.85–0.87 in L4 s0, s1 and loop1x4
  s0, 0.45–0.46 in loop1x4 s1, s2; k = 9 at 0.35–0.74. For L4 the same shape as at 50,000 steps
  (k = 8: 0.69–0.84), higher. Whether k = 8 comes
  from targets with short landings is for the probe.
- **Holes: ks are not learned in order.** L5 s1 solved k = 10 at 17,000 steps and k = 12 at
  22,000, before k = 9 (27,000) and k = 11 (108,000); loop1x5 s1 k = 8 at 56,000 before k = 7 at
  66,000; loop1x6 s1 ends with k = 10–15 at ≥ 0.98 and k = 9 at 0.36, so its largest k solved (8)
  understates it. The report now shows the set of k solved per run.
- **The 40,000-step window is borderline.** The longest flat stretches that were followed by
  progress: 39,000 steps twice (loop1x4 s2, k = 8 from 0.37 to 0.43; loop1x6 s2, k = 16 from 0.12
  to 0.17 at 85,000, the start of a step completed by 126,000), 35,000 twice (L4 s2, L5 s2). So
  the window would have cut loop1x6 s2 before it solved k = 16 had the step come 1,000 steps later.
  loop1x5 s2 ended on the window with every k ≥ 9 at chance (0.10–0.11) from 22,000 to 62,000
  steps, one of the silent plateaus. **The results of window-stopped runs are lower bounds**, not
  limits: a run that ended on the window had not learned more in 40,000 steps, which the silent
  plateaus show is no evidence that it would not. Of the 11 window-stopped runs, those at or
  above their bound (L4, loop1x4 s1, s2, loop1x6 s0, s2) are read as reaching it; the four below
  it are all at depth 5, which was extended (below).

**Depth 5 at 300,000 steps (the final budget: no further extensions).** All six depth-5 runs
(L5 and loop1x5, seeds 0–2) were continued to 300,000 steps with the window off, from the cap
(s1) or from their window stop (s0, s2); 11.6 GPU-h, the longest job 3.0 h. Reached by 300k, with
the change over the last 40,000 steps (260,000 → 300,000; "none": no k moved by more than 0.05):

| run | by 200k (or its window stop) | reached by 300k | k = 16 (bound + 1) | last 40k |
|---|---|---|---|---|
| L5 s0 | 0–11 (178k) | 0–11 | 0.13 | none (k = 12 at 0.65) |
| L5 s1 | 0–14 | 0–14 | 0.44 | k = 15 0.80 → 0.86, k = 16 0.38 → 0.44 |
| L5 s2 | 0–13 (140k) | **0–15** (k = 14, 15 at 143k) | 0.82 | none |
| loop1x5 s0 | 0–13 (103k) | **0–15** (k = 14, 15 at 288k) | 0.20 | k = 14, 15 0.12 → 0.99 |
| loop1x5 s1 | 0–13 | 0–13 | 0.12 | none (k = 14 at 0.54) |
| loop1x5 s2 | 0–8 (62k) | 0–10 (k = 9, 10 at 83k, 87k) | 0.11 | none (k = 11 at 0.16) |

- **Depth 5 reaches its bound in 2 of 6 runs by 300k**, one fixed and one looped; L5 s1 is one k
  short and still rising. The other three sit at 0–10 … 0–13 with no movement in the last 40,000
  steps, which, given the next point, does not make them limits.
- **The silent plateaus are much longer than 40,000 steps.** loop1x5 s0 had k = 14 and 15 at
  chance (0.10–0.13) from 60,000 to 286,000 steps, then solved both within 2,000 steps
  (0.13 → 0.97). L5 s2 had k = 14 at 0.83–0.84 from 120,000 to its window stop at 140,000, and
  solved k = 14 and 15 between 142,000 and 143,000, 3,000 steps after the resume (the training
  loss and the accuracies run on unchanged across the resume, 0.187–0.189 at 139,000–142,000, so
  the resume did not cause it). Both were window stops: the window cost L5 s2 its last two ks by
  3,000 steps.
- **One k past the bound is partly solved, as at depth 4:** k = 16 at 0.82 in L5 s2, 0.44 in L5
  s1, 0.20 in loop1x5 s0, chance elsewhere.

```bash
PRESET=a16_long SEEDS="0 1 2" OUT_DIR=checkpoints/phop_a16_long TIME_PHOP=04:00:00 \
    EXTRA="--steps 300000 --plateau_window 0" slurm/phop_grid.sh L5 loop1x5_noinj
```

## Step 3d: the verdict at alphabet 16 (window or pointers?)

The probe (`--bin 30`) of every final checkpoint: the 33 runs of Step 3b (50,000 steps) and the
18 of Step 3c (depth 5 at 300,000), read by the decision rule of Step 3b.

**How the rule is read** (`probe --rows`; the tolerance and the bulk were fixed here, the rule
itself said only flat or falling). Per run, the rows k = its largest k solved, the first unsolved
k, the top solved k at a hole, and bound + 1 = 2^(d−1); cells accuracy (n) per 30-position bin,
those with n < 50 not read. A row's **bulk** is the bins holding the 10th, 50th and 90th
percentiles of that k's landing distances (80% of its targets); **drop** = accuracy at the 10th
percentile's bin − at the 90th's: **flat** if ≤ 0.05, **falling** if more, **chance** if no bulk
cell reaches 0.2. In the solved rows every bulk cell has at least 11,924 targets (standard error
≤ 0.003), so 0.05 is far above noise. The **verdict** comes from the run's largest k solved
within its bound (2^(d−1) − 1): flat → pointer composition (at k = 1, a single lookup: no
window, but not composition), falling → window only if the run has converged (below); a k
solved beyond the bound is read separately. Reach: the last bin's upper edge with every readable
bin up to it at ≥ 0.9.

```bash
python -m looped_lm.phop.probe --rows checkpoints/phop_a16
python -m looped_lm.phop.probe --rows checkpoints/phop_a16_long
```

**Verdict: composition up to the bound, short landings beyond it.** Pointer composition at
depths 3, 4, 5 and 6, fixed and looped (no injection), in every run whose largest k within the
bound is solved at ≥ 0.97. At depth 2 the solved k = 1 is flat, which rules out a window, but
one hop is a single content lookup, not composition. Depth 1 has nothing to read. **No A = 16
run is a window:** the runs whose largest k falls are all ks just past 0.9 at 50,000 steps, not
converged ("falling, not converged" below). Beyond the bound (k = 8 at depth 4, k = 16 at depth
5) the accuracy comes from the shorter landings (below).

| depth | runs | k read | accuracy at the bulk bins (p10 / p50 / p90) | drop | reach | verdict |
|---|---|---|---|---|---|---|
| 1 | L1 s0–s2 (50k) | k = 0 only solved (every target at distance 0) | – | – | – | none |
| 2 | L2 s0–s2, loop1x2 s0 (50k) | 1 | 1.00 / 1.00 / 1.00 | 0.00 | 89–119 | flat: no window (one lookup, not composition) |
| 2 | loop1x2 s2 (50k) | 1 (0.94) | 1.00 / 1.00 / 0.59 | 0.40 | 29 | falling, not converged |
| 3 | L3 s0–s2, loop1x3 s1, s2 (50k) | 3 | 1.00 / 1.00 / 0.99–1.00 | 0.00 | 119–179 | pointer composition |
| 3 | loop1x3 s0 (50k) | 2 (0.92) | 1.00 / 1.00 / 0.93 | 0.07 | 59 | falling, not converged |
| 4 | L4 s0–s2, loop1x4 s0–s2 (long) | 7 | 1.00 / 1.00 / 0.98–1.00 | 0.00–0.02 | 209–299 | pointer composition |
| 5 | L5 s2, loop1x5 s0 (300k) | 15 | 0.99–1.00 / 0.99 / 0.98–0.99 | 0.01–0.02 | 389–419 | pointer composition |
| 5 | L5 s0, s1, loop1x5 s1, s2 (300k) | 11, 14, 13, 10 | 0.99–1.00 / 0.98–1.00 / 0.94–1.00 | 0.00–0.05 | 299–389 | pointer composition |
| 6 | L6 s1, s2, loop1x6 s0, s2 (long) | 16 | 0.99–1.00 / 0.98–1.00 / 0.95–1.00 | 0.00–0.04 | 359–449 | pointer composition |
| 6 | L6 s0 (long) | 15 | 1.00 / 1.00 / 0.99 | 0.00 | 419 | pointer composition |
| 6 | loop1x6 s1 (long) | 8; top solved 15 | 1.00 / 1.00 / 1.00; 0.99 / 0.99 / 0.97 | 0.00; 0.03 | 299; 359 | pointer composition |

L5 s1's k = 14 is at the threshold (drop 0.05: 0.99 / 0.98 / 0.94).

- **Depth 6 meets the second rule:** four runs (L6 s1, s2, loop1x6 s0, s2) solve k = 16 with a
  flat profile, 0.95–1.00 at the bin of the 90th percentile (270–299 positions) and ≥ 0.9 out to
  359–449 positions. A window would have needed a reach of at least about 230.
- **Depths 2–4: flat far beyond the A = 4 reaches.** At A = 4 the reach was about 20, 40 and 70
  positions for L2, L3, L4 (Step 3, follow-up 1); here the solved ks hold ≥ 0.9 out to 89,
  149–179 and 239–299. At A = 4 the same depths were read as windows (see the caveat there).
- **Depth 1** (bound 0) solves no k ≥ 1: k = 1 is at 0.50–0.52 in the first bin (0–29) and 0.08–0.09
  in the next, a single hop over short distances only.
- **Falling, not converged.** Five runs have a falling largest k, all at 50,000 steps and all
  with that k just past 0.9: the two in the table (loop1x2 s2, k = 1 at 0.94; loop1x3 s0, k = 2 at
  0.92) and three superseded by Step 3c (L6 s1, k = 9 at 0.96, drop 0.07; loop1x4 s1, k = 5 at
  0.92, drop 0.09; loop1x5 s0, k = 7 at 0.97, drop 0.07). The three superseded ones are flat in
  Step 3c's runs of the same seeds (L6 s1 up to k = 16, loop1x4 s1 k = 7, loop1x5 s0 k = 15). The
  two in the table have no longer run; their last progress was 11,000 and 13,000 steps before
  the end (still improving by Step 3c's 40,000-step rule). Every partially solved k falls with
  distance (first-unsolved rows: drop 0.15–0.70), and every k at chance stays at chance at every
  distance. So ks are learned from short landings outward, and a falling profile at one
  checkpoint marks a k still being learned; read as a window only in a run that has stopped
  improving, and no A = 16 run's largest k is such a case.
- **Holes are composition too:** loop1x6 s1's top solved k (15, beyond its hole at 9) is flat; the
  hole is falling (0.46 / 0.34 / 0.26), like any partially learned k.

**Bound + 1: the accuracy comes from the shorter landings.** Depth 4 at k = 8 and depth 5 at
k = 16. Most of these runs have stopped improving: L4 s0–s2 and loop1x4 s1, s2 ended on the
40,000-step window, and L5 s2 moved no k by more than 0.05 over its last 40,000 steps. Three
were still moving at their end: loop1x4 s0 (cap, last progress at 194,000), L5 s1 (k = 16 from
0.38 to 0.44 over the last 40,000 steps) and loop1x5 s0 (k = 16 from 0.11 to 0.20, after k = 14
and 15 arrived at 288,000). In all six depth-4 runs of Step 3c, k = 8 falls with distance while
k = 7, in the same runs, is flat to 209–299 positions:

| run | k = 7 at its bulk (30–59 / 90–119 / 150–179) | k = 8 at its bulk (60–89 / 90–119 / 150–179) | k = 8 overall | k = 8 reach (k = 7) |
|---|---|---|---|---|
| L4 s0 | 1.00 / 1.00 / 1.00 | 0.95 / 0.90 / 0.77 | 0.87 | 119 (239) |
| L4 s1 | 1.00 / 1.00 / 1.00 | 0.94 / 0.89 / 0.76 | 0.86 | 89 (269) |
| L4 s2 | 1.00 / 1.00 / 1.00 | 0.99 / 0.97 / 0.90 | 0.95 | 149 (299) |
| loop1x4 s0 | 1.00 / 1.00 / 0.99 | 0.94 / 0.88 / 0.74 | 0.85 | 89 (239) |
| loop1x4 s1 | 1.00 / 1.00 / 0.98 | 0.56 / 0.50 / 0.35 | 0.47 | – (209) |
| loop1x4 s2 | 1.00 / 1.00 / 0.99 | 0.57 / 0.46 / 0.31 | 0.45 | 29 (239) |

L4 s2's k = 8 solved "beyond the bound" (0.95 overall) is this distance-limited accuracy at its
best: ≥ 0.9 out to 149 positions, then 0.85 at 180–209, 0.79 at 210–239, 0.60 at 270–299, while
its k = 7 holds ≥ 0.9 to 299. It passes 0.9 overall because 90% of k = 8 targets land within 180
positions. k = 8 at depth 4 is distance-limited, not composition past the bound: **the bound
holds.** The same at 50,000 steps (L4 k = 8: drop 0.20–0.28).

Depth 5 at k = 16 (300,000 steps), next to its bound k = 15; bins 150–179 / 210–239 / 270–299 for
both:

| run | k = 15 at its bulk | k = 16 at its bulk | k = 16 overall | k = 16 reach (k = 15) |
|---|---|---|---|---|
| L5 s2 | 1.00 / 0.99 / 0.99 | 0.89 / 0.82 / 0.74 | 0.82 | 149 (419) |
| loop1x5 s0 | 0.99 / 0.99 / 0.98 | 0.26 / 0.19 / 0.15 | 0.20 | – (389) |
| L5 s1 | 0.96 / 0.87 / 0.71 (unsolved) | 0.60 / 0.45 / 0.30 | 0.44 | – (209) |

In the other three depth-5 runs k = 16 is at chance (0.10–0.14 in every bulk bin). Where the
bound is reached (L5 s2, loop1x5 s0) k = 15 is flat and k = 16 falls, as k = 7 and k = 8 at
depth 4. What sets the reach beyond the bound (89–149 positions) is not known: the probe bins
the total landing distance, not the length of each hop.

## Step 3e: more iterations at inference

Does more latent iteration at inference extend the k a looped model solves? The final
checkpoints of loop1x4 and loop1x5 (no injection, Step 3c, 3 seeds each) evaluated with the core
applied n, n + 1, n + 2 and 2n times (the same weights; `probe --loops`, in-distribution set; the
count-n results equal the probe's). k solved (accuracy ≥ 0.9):

| run | n | n + 1 | n + 2 | 2n |
|---|---|---|---|---|
| loop1x4 s0 | 0–7 | 0–2, 4–7 | 0–1, 4–6 | none |
| loop1x4 s1 | 0–7 | 0–7 | 0–7 | 0–1 |
| loop1x4 s2 | 0–7 | 0–7 | 0–7 | 0–1 |
| loop1x5 s0 | 0–15 | none | none | none |
| loop1x5 s1 | 0–13 | 0–13 | 0–11 | 0–5, 7 |
| loop1x5 s2 | 0–10 | 0–1, 5–10 | 0–1, 10 | none |

**No.** No run gains a k at any count, and the first unsolved k also falls (loop1x4 s0 k = 8:
0.85, 0.78, 0.66 at n, n + 1, n + 2; loop1x5 s1 k = 14: 0.54, 0.46, 0.34). This rules out
extrapolation in depth for these models, trained with a fixed n and no input injection; it says
nothing about looped models trained for it (e.g. a random n in training, or with injection).

Two observations:
- Robustness past n varies by seed and is unrelated to accuracy at n: loop1x5 s0, the best at n
  (0–15), solves no k at n + 1 (k = 0 at 0.89); loop1x5 s1 (0–13 at n) still solves k = 0–5 at 2n.
- Small-to-mid ks tend to break before the large ks near the bound: loop1x5 s0 at n + 1 has k = 1
  at 0.07 (chance 1/16) and k = 13 at 0.70; loop1x5 s2 at n + 1 loses k = 2–4 (0.62, 0.24, 0.74)
  and keeps 5–10; loop1x4 s0 at n + 1 loses k = 3 (0.75) and keeps 4–7. loop1x5 s1 is the
  exception: it loses its largest ks first (k = 12, 13 at n + 2).

```bash
python -m looped_lm.phop.probe --bin 30 checkpoints/phop_a16_long/loop1x{4,5}_noinj_s*/ckpt_latest.pt --loops n n+1 n+2 2n
python -m looped_lm.phop.probe --loops_report checkpoints/phop_a16_long
```

## Step 4: the grid (`grid.py`, `slurm/phop_grid.sh`)

N = 256, k = 0 … 32, 5 seeds; the fixed ladder L1 … L8 and the looped ladder loop1x2 … loop1x8
(P = K = 0, a 1-layer core looped n times) in the injection variant chosen at Step 3 only (not
all three); one GPU job per (model, seed). The step budget (50,000 in `grid.COMMON`) is set from
Step 3.

```bash
V=_noinj   # the suffix chosen at Step 3 (no injection, by the rule)
slurm/phop_grid.sh L1 L2 L3 L4 L5 L6 L7 L8 $(for n in 2 3 4 5 6 7 8; do echo loop1x${n}${V}; done)
python -m looped_lm.phop.grid report --out_dir checkpoints/phop --looped "${V}" --json phop_grid.json
```

**Report:** the largest k solved (every k′ ≤ k at ≥ 0.9) per (effective depth, seed), fixed and
looped side by side, with the bound 2^(d−1) − 1; the mean accuracy per k per model; runs beyond
their bound; runs whose loss was still decreasing at the end; the looped models' RMS(s)/RMS(e) and
cos(s, e) after the last iteration, at init and at the end.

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
- mixed k: the k token then the symbols, k uniform, targets −1 at the k token and hopₖ (as `hops`)
  after it, pure functions of (split, seed, index), `saunshi` refused; `skewed` has no repeated
  neighbours, rare symbols rare, bad weights refused, and `find_mixed`'s pointers give its targets;
  a mixed-k run's vocabulary and positions, acc_k{k} equal to a direct count, `acc_per_k`,
  `largest_k_solved` (stops at the first k below 0.9), `first_step_solved_k`, `loop_stats.json` at
  init and at the end (and `loop/rms_ratio` at every evaluation); the probe's accuracy per k equals
  the training evaluation's on the same set, and its distance bins add up; loss spikes need the
  absolute rise (a doubling at 1e-3 is not one);
- linear injection: W = [I, I] / 2 at init, not weight-decayed, 2d² more parameters, in the saved
  config; the forward pass equals the loop written out; `loop_states`; with additive injection the
  state is about i × e at init, and `loop_stats` reports it;
- learned positions: a position embedding added to the tokens (max_positions × d more parameters,
  in the saved config), no rotation (the forward pass equals the blocks with cos = 1, sin = 0),
  the same token at two positions gives different outputs; the grid's `L<d>_abs`;
- the grid: the ladders' effective depths (three injection variants), the bound 2^(d−1) − 1, a
  run's options (COMMON, the validation and a16 presets, `--preset` and `--validation` on the
  command line, overrides after the preset), the report over hand-written results (largest k per
  seed, the solved sets, beyond-bound flags from any solved k, holes, the one-sided validation
  against Sanford et al.), `compare` (largest
  k per depth and alphabet);
- mixed-k early stop: the stop value is the lowest accuracy over k, so one k at 0.98 holds a run
  to the cap and every k at 0.995 stops it stop_extra steps after the third evaluation;
- the plateau stop: the anchored progress rule (0.03 from the anchor is not progress, 0.06 is, a
  change of largest k is), the evaluation history one row per step (a resumed run's last), a run
  stopping plateau_window steps after its last progress with stop_reason, last_progress_step and
  flat_steps; stop_reason for older results; extension: a run that ended at its cap goes on to
  a larger --steps (its config updated, the evaluations continuing), not with a decaying lr; a
  run that ended on the plateau stop not with the same window, but with the window off (to the
  cap, its last progress and steps flat carried over), `extended_from` listing each earlier end;
  `extendable` (a window longer than the steps flat also continues; a --steps not above the end
  does not); the solved set (holes included) and its ranges; the a16_long preset;
- the probe: the skewed set skipped when the alphabet is not the number of weights; `--report`'s
  reach (the first failing bin ends it, as does a bin with too few targets) and cells per k (the
  smallest count over seeds, accuracy averaged over seeds); `--rows`: the bulk (the bins of the
  10th / 50th / 90th percentiles), the drop over it, the shapes (flat, falling, chance from the
  bulk cells only, unread), the reach starting at the first readable bin, the rows (largest
  solved, within the bound when beyond it, first unsolved, top solved at a hole, bound + 1), the
  verdict from the largest solved k within the bound (k = 1 flat: no window, one lookup; falling
  not called a window); `--loops`: counts relative to the trained n (`n+1`, `2n`, ...; repeats
  dropped), n reproduces the probe's accuracy per k, a count N applies the same core N times (the
  forward pass equals the loop written out), `--loops_report`'s ks lost and gained against n;
- Adafactor: the first step moves each element of a 1-D parameter by exactly lr
  (`adafactor_scale false`), by lr × RMS with `true`; the abort rule (aborts within the tolerance,
  not with 0, not at the cap; reason logged and in `result.json`); a smoke test writes `smoke.json`
  and no result.
