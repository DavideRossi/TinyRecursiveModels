# Looped LM: model, training and evaluation

A decoder-only causal transformer family trained on the graph-reachability task of
[`dataset_generation/`](dataset_generation/README.md), with a training and evaluation pipeline.
The first use is the **fixed-depth baseline** (n_loops = 1), to calibrate the difficulty of the
task against depth and width. `looped_lm` depends on numpy and torch only (wandb optionally) and
has no link to the TRM code in this repository.

```
looped_lm/
  dataset_generation/   the data (see its README)
  model/                ModelConfig, LoopedLM, layers
  objective.py          the training loss (cross-entropy at loss_mask positions), exact match
  evaluation.py         teacher-forced scoring of final answers on stored sets
  train.py              training loop: python -m looped_lm.train
  curriculum.py         curricula of data stages for train.py (--curriculum)
  configs/              curriculum files (curriculum_depth.json)
  pipeline.py           the full recipe as a chain of runs: python -m looped_lm.pipeline (§6)
  evaluate.py           evaluation of a checkpoint: python -m looped_lm.evaluate
  diagnostics/          MQAR and induction pretraining, checks of the training stack, logit lens (§6)
  phop/                 p-hop induction, separate from the graph task (phop/README.md)
  extrap/               depth extrapolation: random iteration counts, deeper graphs at test (extrap/README.md)
  data/                 written evaluation suites (ignored by git)
slurm/train_looped_lm.sbatch, slurm/bench_looped_lm.sbatch, slurm/pipeline_looped_lm.sh, slurm/eval_looped_lm.sbatch,
slurm/phop.sbatch, slurm/phop_grid.sh, slurm/extrap.sbatch
tests/looped_lm/: test_model.py, test_curriculum.py, test_mqar.py, test_induction.py, test_pipeline.py, test_phop.py,
test_extrap.py
```

## 1. Model (`model/`)

```
tokens -> embedding -> prelude (P layers) -> core (C layers) x n_loops -> coda (K layers)
       -> final RMSNorm -> head (tied to the embedding) -> logits
```

- **Layer** (the same everywhere): pre-norm RMSNorm → causal multi-head attention → residual;
  RMSNorm → SwiGLU MLP → residual. No biases, no dropout.
  - **Attention:** `torch.nn.functional.scaled_dot_product_attention` with `is_causal=True`, and
    rotary position embeddings on queries and keys in every layer. Batches are right-padded,
    so real tokens never attend to padding and no padding mask is needed.
  - **RMSNorm** has a learnable gain (initialized to 1), computed in float32.
  - **SwiGLU:** `down(silu(gate(x)) * up(x))` with hidden size m.
- **Loops:** the core is one `ModuleList` applied `n_loops` times (shared weights), with input
  injection. With e the prelude's output, s₀ = 0 and sᵢ₊₁ = core(sᵢ + e); the coda reads s_n.
  The first iteration sees exactly e, so `n_loops = 1` is the plain stack of P + C + K layers,
  bit for bit. No step embedding. `input_injection false` drops the injection (plain repetition,
  sᵢ₊₁ = core(sᵢ)), as in Saunshi et al.'s (k⊗L) models (phop/README.md); on by default, and then
  absent from the saved config. The additive injection accumulates: the core is pre-norm
  residual, so its output keeps the injected e, and after i iterations the state holds i copies
  of e (at initialization RMS(sᵢ) = i × RMS(e), cos(sᵢ, e) = 0.997; phop/README.md), against which
  the core's own features shrink. `injection linear` replaces it with sᵢ₊₁ = core(W [sᵢ ; e]), W a
  learned 2d → d map shared across iterations, initialized to [I, I] / 2 and excluded from weight
  decay (Huginn-style; nothing accumulates); `injection add` (the default) is absent from the
  saved config. `loop_states(tokens)` returns e and the state after each iteration.
  `positions learned` replaces RoPE with a learned absolute position embedding added to the
  token embedding (as GPT-2; phop/README.md); `rope` (the default) is absent from the saved config.
  `forward(tokens, attn_mask)` takes an optional boolean mask that
  replaces the causal one in every attention layer (diagnostics: edge isolation, §6). Every iteration runs over the whole sequence with causal
  attention, the number of iterations is fixed (no halting), and gradients flow through all of
  them. For the depth-extrapolation experiment (extrap/README.md), `forward` also takes
  `n_loops` (the iteration count of this call, instead of the config's) and `grad_last=k`
  (backpropagation through the last k iterations only), and `readout_states(tokens, n, fn,
  attn_mask=None)` calls `fn(i, hidden)` with the coda's output after every iteration
  i = 1 … n. `train.py
  --n_loops_min a --n_loops_max b` trains with a count drawn per step, uniform over a … b
  (phase 1 for that experiment).
- **Head:** tied to the input embedding (`logits = h @ E^T`). Training applies it only at the
  positions that predict loss tokens; `model.logits(tokens)` gives the full logits.
- **Initialization:** the embedding normal with std 1/√d (`embed_init_std`; 0.0625 at width 256,
  0.044 at 512), so each row starts with norm about 1; every other weight normal with std 0.02;
  the output projections of attention (`o_proj`) and MLP (`down_proj`) with std
  0.02 / √(2 × (P + n_loops·C + K)), the effective depth; norm gains 1.
  - **Why the embedding is larger than 0.02:** with the tied head, a logit is the final-normed
    hidden state (norm about √d) times an embedding row, so the largest logit the model can give
    a token is about √d × that row's norm. At std 0.02 and width 256 that is about 5, too little
    to concentrate the probability on one of 2,048 names, and the rows can only grow when their
    names occur, which is rarely: every node name is a rare token. With 0.02 the model stayed at
    the uniform loss for thousands of steps, even on a task that only asks to copy the queried
    name; with 1/√d a small model learned that copy in about 400 steps (CPU probe, width 128).
    The mean and maximum row norms (all tokens, and node names only) are logged at step 0 and at
    every evaluation as `model/embed_norm_*`.
- **Vocabulary:** from the dataset package (2,059 tokens: 11 specials and 2,048 node names).
- **Rotary embeddings:** `rotate_half`, `apply_rotary_pos_emb` and `RotaryEmbedding` are copied
  from the TRM code (`models/layers.py`), so this package doesn't import it. Everything else is
  written here.

**`ModelConfig`** (saved with every run):

| field | default | meaning |
|---|---|---|
| `vocab_size` | 2059 | from `dataset_generation.vocab` |
| `width` | 256 | residual stream d |
| `num_heads`, `head_dim` | 4, 64 | attention heads |
| `mlp_hidden` | 704 | SwiGLU hidden size m (1,408 at width 512) |
| `prelude_layers`, `core_layers`, `coda_layers` | 0, 8, 0 | P, C, K; the baseline uses P = K = 0, C = L |
| `n_loops` | 1 | iterations of the core (≥ 1; > 1 needs C ≥ 1); the parameter count doesn't depend on it |
| `max_positions` | 8192 | longest sequence (rotary table); the companion sets reach 4,623 tokens |
| `rope_base` | 10000 | |
| `norm_eps` | 1e-5 | |
| `init_std` | 0.02 | every weight except the embedding |
| `embed_init_std` | 1/√width | 0 in the config means 1/√width; the saved config holds the value |

**Parameters:** V·d + d + L·(4·d·(heads × head_dim) + 3·d·m + 2·d), checked by a test:

| model | parameters |
|---|---:|
| L = 2, width 256 | 2,134,016 |
| L = 8, width 256 | 6,953,984 |
| L = 16, width 256 | 13,380,608 |
| L = 8, width 512 (8 heads, m = 1,408) | 26,753,024 |

The embedding is 527k of these at width 256.

## 2. Training (`train.py`)

```bash
python -m looped_lm.train --run_name NAME --core_layers 8 --width 256 --seed 0 [--steps 50000 ...]
```

Every field of `TrainConfig` and `ModelConfig` is an option (`--field value`; booleans take
`true`/`false`).

- **Data:** `TrainStream` of `dataset_generation` on `configs/train.json` (`--data_config`),
  with the config's answer format unless `--answer_format` overrides it, batches of 64 built in the stream (one edge count per
  batch), a `DataLoader` with `batch_size=None` and `num_workers` workers (default 7). The stream
  seed is `data_seed`, or `seed` when `data_seed` is −1 (the default), so two seeds differ in both
  initialization and data.
  The stream refuses configs drawing names from fewer than the 2,048 names (`pool_size`) unless
  `--allow_small_pool true` is given: diagnostics only (the evaluation suite uses the full pool,
  so names outside the small pool are never trained).
- **Loss:** next-token cross-entropy on the positions where `loss_mask` is true: the logits at
  t − 1 predict the token at t. These are the answer tokens and the end token (`;` / `<eos>`)
  after each answer, about 5 per sample in the direct format. The loss is the mean over the loss
  tokens of the batch.
- **Optimization:** bf16 autocast on GPU; AdamW, betas (0.9, 0.95), weight decay 0.1 on the
  2-D weights of the layers (not on norm gains or the embedding); peak learning rate 1e-3,
  linear warm-up over 1,000 steps, cosine decay to 10% of the peak at the last step; gradient
  clipping at 1.0.
- **`--compile true`:** `torch.compile` of the model; batches are then padded to a multiple of
  128 tokens (`pad_multiple`) to limit recompilation over varying lengths. Padding after the
  real tokens changes nothing under causal attention.

**Run directory** `out_dir/run_name` (default `checkpoints/looped_lm/<run_name>`):

| file | content |
|---|---|
| `config.json` | model, training and task configs |
| `metrics.jsonl` | every logged metric, one JSON line per log, with `step` |
| `ckpt_latest.pt` | model, optimizer, step and configs: everything to resume (every `ckpt_interval` = 2,000 steps, at the end, and on a signal) |
| `model_step_N.pt` | weights and configs only, every `keep_interval` = 10,000 steps and at the end, for evaluation along training |
| `gate.json`, `end.json`, `curriculum.json` | the gate's result (`--gate_step`), the end criterion's state (`--end_logs`), the curriculum's stage log (`--curriculum`) |
| `wandb/`, `wandb_id.txt` | the wandb run (offline unless `WANDB_MODE` says otherwise) |

**Resuming:** starting a run whose directory has `ckpt_latest.pt` resumes it: model, optimizer,
schedule step, and the data position. Batch j of the stream is a pure function of
(data seed, j), so the stream simply restarts at the saved step; nothing is skipped or repeated.
A resumed run must have the same model config, task config, batch size, seeds and answer
format, or it refuses to start. `steps` may change (e.g. to extend a run; the cosine then
follows the new length). **SIGUSR1 or SIGTERM** saves `ckpt_latest.pt` at the end of the
current step and stops; the Slurm script forwards Slurm's time-limit signal.

**`--init_from PATH`** (`ckpt_latest.pt` or `model_step_N.pt` of another run): the new run
starts from that checkpoint's model weights only; the optimizer, the schedule (warm-up
included) and the data stream start fresh. The model configs must agree, or the run refuses to
start. A run directory that already has `ckpt_latest.pt` resumes from it and ignores
`init_from`, so a requeued job continues its own run. `init_from` is saved in `config.json`.
One difference is allowed: a larger `vocab_size` than the checkpoint's (2061 for terminal edges,
from a 2059-token checkpoint, §6 "Terminal edges"). The checkpoint's embedding rows are copied
and the new rows drawn from Normal(0, `embed_init_std`), 1/√width by default as at
initialization, with a generator seeded by `--seed`; the head is tied to the embedding. A run
on data with terminal edges (training data, evaluation or check sets) refuses a model with
`vocab_size` < 2061; the default stays 2059. Likewise 2069 for absorbing terminal edges and
strides (the stride tokens `>1` … `>8`, ids 2061 … 2068), from a 2061-token checkpoint (§6,
"Strides"); data with them refuses a model below 2069.

**`--gate_step N --gate_threshold 0.9`** (off by default): at step N (a multiple of
`log_interval`), the run continues only if the gate metric over the last log interval is above
the threshold. The metric is `train/first_query_accuracy`, or on the induction task (no
queries) `train/final_accuracy`, the accuracy on supervised tokens. Otherwise the run stops
there, without a checkpoint, and exits with status 3, so a Slurm job ends as FAILED. Either way
it writes `gate.json` (step, metric and its value, threshold, passed, `init_from`) in the run
directory and logs `gate/<metric>` and `gate/passed`. Submitting a run that failed its gate
again does nothing (exit status 3). It costs N steps; see the two-phase recipe in §6.
**`--gate_enforce false`** only records the gate (`gate.json` with `"enforced": false`,
`gate/passed`) and never stops the run, to calibrate the gate step.

**End criterion: `--end_logs K --end_threshold 0.95 --end_extra 2000`** (off by default): the
run ends `end_extra` steps after the gate metric (as above) has been above the threshold for K
consecutive logs; a log at or below it starts the count again. `--steps` is then only a cap: a
run that hasn't ended by it fails, with a checkpoint, and exits with status 6 (also when the
criterion was met but the extra steps would pass the cap). The end saves `ckpt_latest.pt` and
`model_step_N.pt`. `end.json` in the run directory holds the state, written at the start, when
the criterion is met and at the end: `status` (running | met | completed | failed), the metric,
threshold, K, `end_extra` and cap, `crossing_step` (the first of the K logs), `met_step` (the
K-th) and `end_step`. Resuming keeps the count. A run that has ended (completed or failed) is not
restarted. The schedule's cosine still runs over `--steps`; with a criterion, a constant lr
(`--min_lr_ratio 1.0`) keeps the learning rate independent of where the run ends.

**Curriculum: `--curriculum FILE`** (`curriculum.py`; off by default). The file lists stages,
each a set of overrides of `--data_config` and a check set of the suite (`check_set`: a set
name, or a list of them), plus `threshold`, `check_metric` (default `first_query_exact_match`),
`check_interval`, `check_samples` and `max_stage_steps`. The run starts in stage 1. Every
`check_interval` steps within a stage it evaluates the check metric on the first
`check_samples` samples of each of the stage's check sets, in order, stopping at the first one
below the threshold. When every check set reaches the threshold (≥), the next stage starts from
the next step. The model, optimizer
and learning-rate schedule carry on; only the data change. The run ends when the last stage
passes ("completed"), or when a stage has run `max_stage_steps` steps without passing
("failed": exit status 4, so the Slurm job fails). Either way it saves `ckpt_latest.pt` and
`model_step_N.pt` and runs the periodic evaluation. `--steps` is only a cap. Every stage
advance also saves `model_step_N.pt`: the weights that passed the stage, to start other runs
from. After a completed run, `ckpt_latest.pt` holds the final weights, so a follow-up job can be
chained with `--dependency=afterok` and `--init_from RUN_DIR/ckpt_latest.pt`.
- **Data:** stage k draws batch j (its j-th step) from stream k of the training split, so the
  data are a pure function of (seed, stage, step within stage), and stages never share batches.
- **Resuming** restores the stage and its start step, and refuses another curriculum file. A run
  whose curriculum has ended is not restarted (exit status 4 again if it failed).
- **Logged:** `curriculum/stage` (1-based) and `curriculum/stage_step` every `log_interval`;
  `curriculum/check` (the lowest value over the check sets evaluated) and
  `curriculum/check_stage` at every check, and for frontier answers the check set's bracket
  levels (`curriculum/check_level<k>`, `_level<k>_set`, `curriculum/check_final`, see §3). With
  several check sets, also each evaluated set's value, `curriculum/check/<set>` (and its levels
  under `curriculum/check/<set>_`). The periodic evaluation also runs at every stage change.
- **`curriculum.json`** in the run directory, rewritten at every change: `status` (running |
  completed | failed), the current stage and its start step, and per stage started its name,
  `start_step`, `end_step`, `reason` (advanced | completed | max_steps | running), the last
  check value and, with several check sets, `checks`: the last value of each set evaluated.
- **`configs/curriculum_depth.json`** (§6, "Depth curriculum") grows the depth of train.json:
  stage 1 depth 1, then depths 1–2, 1–4 and 1–8. Each stage gives half its queries to the
  depths new in it and half to the earlier ones, uniform within each: 1/2 each in stage 2, which
  makes stages 3 and 4 uniform over their depths. Stage 4 is therefore train.json itself.
  Branching 1–4, T 5–12 and 192–512 edges per batch are those of train.json in every stage.
  Each stage is checked at every depth from 1 to its maximum, on `cfg/train_d1` to `_d8`
  (threshold 0.9 at each, every 250 steps, 1,000 samples, at most 10,000 steps per stage).
  Earlier runs checked only the stage's maximum depth, which a model counting to that depth
  passes: the dfs_sep runs of the looped-model sanity check ended at about 0.9 at d8 and 0.5 at
  d1–d6. Their `config.json` and `curriculum.json` keep the curriculum they ran with.

**Logged every `log_interval` = 50 steps** (averages over the interval): `train/loss`,
`train/final_loss` (final answers only), `train/final_accuracy` (role 1, argmax),
`train/first_query_accuracy` (the final answers of each sample's first query only: with
teacher forcing, later queries see the earlier answers and can rule those targets out, the
`elimination` heuristic, so only the first query has a clean chance level),
`train/first_query_accuracy_d<d>` and `_b<b>` (the same by the first query's depth and by its
branching, for the values present in the interval; graph tasks only),
`train/exact_match` and `train/first_query_exact_match` (a query is right when every token of
its answer is right; also `_d<d>` by depth), `train/end_accuracy` (role 5),
`train/grad_norm` (before clipping), `train/clip_fraction`
(share of the interval's steps whose norm exceeded `grad_clip`, i.e. were clipped), `train/lr`,
`train/tokens_per_s` (real tokens; `padded_tokens_per_s` with padding), `train/step_time`,
`train/data_wait` (time per step spent waiting for the DataLoader; if it approaches the step
time, add workers).

**Periodic evaluation** every `eval_interval` = 1,000 steps (and at the end) on the first
`eval_samples` = 200 samples of each set in `eval_sets`, from the stored suite
(`looped_lm/data/eval_suite`): `grid/d1_b1`, `grid/d2_b2`, `grid/d4_b2`, `grid/d8_b1`,
`grid/d8_b4`, `grid/d16_b4` (d = 16 is outside the training depths 1–8) and
`mixed/q4_in_distribution`. Per set it logs `eval/<set>/accuracy`, `eval/<set>/loss` (mean
cross-entropy on final answers), `eval/<set>/chance`, `eval/<set>/n`, and
`eval/<set>/first_query_accuracy` / `eval/<set>/first_query_chance` (first queries only), and
for sets that mix depths (branchings) `eval/<set>/first_query_accuracy_d<d>` (`_b<b>`), and
`eval/<set>/exact_match` / `first_query_exact_match` (with `_d<d>` for sets mixing depths and
`_b<b>` for sets mixing branchings), and
for frontier answers `eval/<set>/first_query_level<k>`, `_level<k>_set` and `_final` (§3; with
`d<d>_` before `level` for sets mixing depths), and for dfs, dfs_sep, dfs_term and path answers
`eval/<set>/first_query_successor`, `_backtrack`, `_branch_start`, `_end`, (dfs_sep, dfs_term)
`_separator` and (dfs_term) `_terminal` (with `d<d>_` for sets mixing depths). **Watch the loss as well
as the accuracy:** on these tasks accuracy can sit at chance and then jump, and the loss usually
moves first. The run fails at start if a set is missing (write the suite first, §4). At step 0
and at every evaluation it also logs the mean and maximum L2 norm of the embedding rows, over
the whole vocabulary (`model/embed_norm_mean`, `model/embed_norm_max`) and over the node names
(`model/embed_norm_names_mean`, `model/embed_norm_names_max`), to follow the logit scale (§1).

**Held-out sets of a training config (`cfg/<name>`):** the `configs` section of
`configs/eval_suite.json` turns a training config into a fixed set of the same distribution
(the eval split, so never a sample of the training stream). It holds `cfg/lookup_q16` and
`cfg/lookup_long` (1,000 samples each of `diag_lookup_q16.json` and `diag_lookup_long.json`)
and `cfg/train` (2,000 samples of `train.json`, about 250 first queries per depth), and
`cfg/train_d1`, `_d2`, `_d3`, `_d4`, `_d6`, `_d8` (1,000 samples each of `train.json` with the
depth fixed, for the depth curriculum); add one entry per training config used. Write only these
sets with `cli write --suite looped_lm/dataset_generation/configs/eval_suite.json --only cfg/`
(seconds; the other sets are untouched), and evaluate on them with e.g.
`--eval_sets cfg/lookup_q16,grid/d1_b1 --eval_samples 1000`.

**Benchmark mode** (`--benchmark true --steps 300`): no evaluation, logs or checkpoints; prints
one JSON line with the median step time (after 30 untimed steps), the median data wait and the
peak GPU memory.

## 3. Evaluation (`evaluate.py`)

```bash
python -m looped_lm.evaluate --checkpoint checkpoints/looped_lm/RUN [--skip companion/ diag/]
python -m looped_lm.evaluate --checkpoint checkpoints/looped_lm/RUN/model_step_20000.pt --only grid/ mixed/
```

- **Teacher-forced, one forward pass per batch:** a final answer (role 1) is correct when the
  argmax of the logits at its `pred_pos` (the position before it) is the answer token. Every
  query of every sample is scored in the same pass.
- **Per set:** accuracy with a 95% Wilson interval, the number of answers, chance (the mean of
  1 / #targets over the answers), the mean loss on final answers, the number of samples and
  their mean length; the same for each sample's first query only (`first_query_*`, free of the
  elimination heuristic: in a sample with q queries and T targets, ruling out the earlier
  answers alone reaches (1/T + … + 1/(T − q + 1)) / q, e.g. 0.095 for 16 queries over 20
  targets, against chance 0.05). For sets with several queries per sample (the mixed sets), the same by the
  query's (d, b).
- **Exact match** (`exact_match`, `first_query_exact_match`, and by depth for sets mixing
  depths, by branching for sets mixing branchings: `_by_depth["d<d>"]`, `_by_branching["b<b>"]`):
  a query is right when every token of its answer (roles 1–4 and 6: final, intermediate,
  bracket, backtrack, terminal; not the end token) is right under teacher forcing. That is exactly when
  greedy decoding reproduces the answer. In the direct format it equals the final answer's
  accuracy. In the path, frontier and dfs formats it is the measure to use: the final answer
  alone is predicted with the path so far given, so its accuracy measures one step only.
- **Bracket levels** (frontier answers; `first_query_levels` in the JSON, per depth of the first
  queries). Level k is the k-th bracket, `[` then the nodes at distance k from the source in
  canonical branch order then `]`. Each token there is a one-hop lookup from the previous
  bracket; at level 1, the source's children in the order of their edges.
  - `level[k-1]`: level k entirely right under teacher forcing.
  - `level_set[k-1]`: its nodes predicted as the right multiset, in any order. Where `level`
    fails but `level_set` holds, the nodes are right and only their order is wrong.
  - `final`: the final selection, the target among the last bracket's nodes, given the correct
    brackets (= `first_query_accuracy`).
  Answers are d·(b + 2) + 1 tokens plus the end token: 7 at d1 b4, 25 at d4 b4, 49 at d8 b4.
  Samples of train.json are 5% longer than in the direct format (1,112 tokens on average at
  depths 1–8, at most about 1,700).
- **Token kinds** (dfs, dfs_sep, dfs_term and path answers; `first_query_token_kinds` in the
  JSON, per depth of the first queries). Accuracy of the answer tokens of each kind, and of the
  end token after the answer, under teacher forcing:
  - `successor`: the successor of the node just written, the final answer included (in dfs_sep
    and dfs_term, the node after a `>`);
  - `separator` (dfs_sep, dfs_term): `>` after a node (in dfs_sep: a node that has a successor;
    in dfs_term every node);
  - `terminal` (dfs_term): `⊥` or `★` after a `>`, the destination of a branch end's terminal edge;
  - `backtrack`: `<bt>` after a dead end (it is a dead end, not a target; in dfs_term it follows `⊥`);
  - `branch_start`: the answer's first token or the token after `<bt>`, the source's next child
    in canonical order;
  - `end`: an end token after the answer (in dfs_term after `★`): right when the prediction is
    `;` or `<eos>`, either one. Which of the two comes depends on whether more queries follow,
    which nothing before it tells: scoring the exact token, always predicting `;` reaches 0.766
    on the first queries of train_term.json (23% of samples have one query), and the dfs_term
    runs sat at that ceiling (0.73–0.76).
  dfs answers average 1,060 tokens per train.json sample (at most about 1,630), as the direct format;
  dfs_sep adds about 15 (at most about 1,660).
- **Separator by position** (dfs_sep, dfs_term; `first_query_separator_by_position["d<d>"]`):
  `n` and `accuracy` of the `>` after node i of a branch, i = 1 … d − 1 in dfs_sep, … d in
  dfs_term (lists indexed i − 1). Errors only past the training depths point to counting; errors
  spread over all i, to the check of whether the node has a successor. Likewise
  `first_query_successor_by_position` (dfs_sep, dfs_term: the node at level i, i = 2 … d; n = 0
  at i = 1, where the node is a branch start) and `first_query_terminal_by_position` (dfs_term:
  `⊥` or `★`, always after level d).
- **Branch starts and backtracks by offset** (dfs, dfs_sep, dfs_term;
  `first_query_branch_start_by_offset["d<d>"]`, `first_query_backtrack_by_offset`): `offset`,
  `n` and `accuracy` at each offset within the answer (0 = its first token) where a token of that
  kind occurs. In dfs_sep, branch k starts at (k − 1)·2d and its `<bt>` is at k·2d − 1; the
  latest branch start in training is at 48 (d8 b4, branch 4).
- **Hops** (strided dfs_term sets, `stride_mix`; `first_query_hops[step]["d<d>"]`, step `>`,
  `>1`, `>2`, …). The stride tokens `>k` are given: no loss, not scored, outside exact match; the
  token after one counts as a successor or a terminal in the token kinds. For the token after each
  step token, from the sample's own edge list (`storage.hop_metadata`), `n` and `accuracy` by the
  kind of landing: `node` (the node k hops ahead), `terminal_exact` (the branch's terminal reached
  at hop k), `terminal_absorbed` (reached earlier, the last hops on `⊥ > ⊥` or `★ > ★`); for
  nodes also `node_wrong` and `node_wrong_is_hop1` (the share of wrong nodes that are the 1-hop
  successor of the node the step starts from), and for steps of 2 or more hops `node_edge_after`
  and `node_edge_before`: nodes whose second hop's edge comes after the first hop's in the edge
  list (the composition can be prepared while reading the edges) or before. Logged during
  training as `eval/<set>/first_query_<step>_<kind>`, with `<step>` `step` for `>` and
  `stride<k>` for `>k`. In strided answers the by-position metrics count written nodes, not
  levels.
- **Lengths:** `tokens_mean` and `tokens_max` per set (also printed), to compare with the
  longest training samples (position extrapolation versus depth).
- **Output:** `<run>/eval/<checkpoint>_step<N>.json` (all results, configs and paths) and `.csv`
  (one row per set, plus one per (d, b) with the `depth` and `branching` columns filled), for
  comparing runs in a notebook. `--out` changes the directory.
- **Options:** `--suite` (default `looped_lm/data/eval_suite`), `--only` / `--skip` by name
  prefix, `--num N` (first N samples of each set), `--max_tokens` (padded tokens per batch;
  batches are grouped by length), `--device`.
- **Lengths:** the grid, diagnostic and mixed sets (≤ 1,566 tokens) are within the training
  lengths (588–1,570 tokens). The companion pairs (2,319–4,623 tokens) are not: their results
  include rotary-embedding extrapolation to unseen positions, so read them as out of distribution
  in length.

## 4. On the cluster

1. **Get the evaluation suite to the cluster** once (it is not in git; 162 MB). Generation is
   deterministic, so either copy a suite written elsewhere:
   ```bash
   ssh <cluster> "mkdir -p <repo>/looped_lm/data"
   rsync -a looped_lm/data/eval_suite/ <cluster>:<repo>/looped_lm/data/eval_suite/
   ```
   or write it on a compute node (apptainer isn't available on the login node), from the repo
   root:
   ```bash
   srun --partition=l40s --cpus-per-task=4 --mem=8G --time=00:30:00 \
       apptainer exec --bind /scratch.hpc/$USER --pwd "$PWD" /scratch.hpc/$USER/trm.sif \
           python -m looped_lm.dataset_generation.cli write \
               --suite looped_lm/dataset_generation/configs/eval_suite.json --check
   ```
   `--bind` makes the repo (under `/scratch.hpc`) visible in the container and `--pwd "$PWD"`
   starts there; without them the container starts in your home directory and `looped_lm` is
   not found. Add `--only cfg/` to write only the held-out sets of training configs (§2).
   Writing takes a few minutes on the CPU and creates `looped_lm/data/eval_suite/`.
2. **Benchmark:** `sbatch slurm/bench_looped_lm.sbatch` times L = 2 and L = 16 at width 256 and
   L = 8 at width 512, each with and without `torch.compile`, 300 steps each. `SPECS` sets
   other models, `"P C K n_loops width"` separated by `;`, and `COMPILES` the modes (see the
   script).
3. **Pilot:** L = 8, width 256, 50,000 steps, evaluated every 1,000 steps:
   ```bash
   RUN_NAME=pilot_L8_w256_s0 DEPTH=8 WIDTH=256 SEED=0 sbatch slurm/train_looped_lm.sbatch \
       --steps 50000 --compile true
   ```
   About 1.6 h (§5). The step count of the sweep follows from where the pilot's evaluation loss
   and accuracy flatten.
4. **Sweep** (STEPS from the pilot):
   ```bash
   for L in 2 4 6 8 12 16; do for S in 0 1; do
       C=$([ $L -ge 4 ] && echo true || echo false)    # compile is slower at L = 2 (§5)
       RUN_NAME=base_L${L}_w256_s${S} DEPTH=$L WIDTH=256 SEED=$S sbatch slurm/train_looped_lm.sbatch \
           --steps $STEPS --compile $C
   done; done
   for S in 0 1; do
       RUN_NAME=base_L8_w512_s${S} DEPTH=8 WIDTH=512 SEED=$S sbatch slurm/train_looped_lm.sbatch \
           --steps $STEPS --compile true
   done
   ```
5. **Evaluate** each run: `apptainer exec --nv ... python -m looped_lm.evaluate --checkpoint
   checkpoints/looped_lm/<run>`.

`slurm/train_looped_lm.sbatch` takes `RUN_NAME`, `DEPTH`, `WIDTH` and `SEED` from the environment
(width W gives W/64 heads of 64 and m = 11W/4), passes any further arguments to `looped_lm.train`,
and logs to wandb offline unless `WANDB_API_KEY` is set (`wandb sync <run>/wandb/offline-run-*`
later). Slurm signals it 5 minutes before the time limit (12 h by default); the run saves its
checkpoint and stops, and **submitting the same command again resumes it**. A run stopped that
way before its end exits with status 5, so the job fails and a job chained after it with
`--dependency=afterok` doesn't start from an unfinished run. The full recipe for one model and
seed is a chain of such jobs: `slurm/pipeline_looped_lm.sh` (§6, "Pipeline").
`slurm/eval_looped_lm.sbatch` runs `evaluate.py` (§3) on a list of checkpoints in one GPU job
(`CHECKPOINTS`, `SUITE`, `OUT_NAME`; further arguments go to evaluate.py), writing to
`<run>/eval/<OUT_NAME>/`; checkpoints already evaluated there are skipped, so resubmitting
finishes the rest.

## 5. Throughput (measured)

`slurm/bench_looped_lm.sbatch` on one **L40** (the L40S nodes were busy), batch 64 (about 70k
tokens per step), bf16 autocast, median over steps 31–300:

| model | parameters | eager | `--compile true` | peak memory (eager / compiled) | 50k steps, faster mode |
|---|---:|---:|---:|---:|---:|
| L = 2, width 256 | 2.13 M | **52 ms** | 68 ms | 3.2 / 2.6 GB | 0.7 h |
| L = 16, width 256 | 13.4 M | 344 ms | **175 ms** | 21.5 / 17.2 GB | 2.4 h |
| L = 8, width 512 | 26.8 M | 388 ms | **187 ms** | 22.2 / 17.8 GB | 2.6 h |

- **Compile halves the step time of the larger models** and is slower at L = 2, where the step is
  dominated by fixed per-step overhead (kernel launches) rather than arithmetic; it also pads to a
  multiple of 128 tokens. Use it for L ≥ 4. L = 4 was not measured; by linear interpolation both
  modes are close there (about 83 ms compiled, 94 ms eager).
- **Data generation is not a bottleneck:** the median wait for a batch is under 0.5 ms with 7
  workers, for every model.
- **Memory** peaks at 22 GB of the 48 GB (the same on the L40 and the L40S), so batch 64 fits
  every model of the sweep.
- **Against the FLOP count** (0.93, 7.5 and 12.9 TFLOP per step, forward and backward), compiled
  L = 16 runs at about 43 TFLOPS and compiled L = 8 at width 512 at about 69 TFLOPS, 24% and 38%
  of the L40's 181 TFLOPS dense bf16 peak.
- **On an L40S** (the same chip, memory and bandwidth; 362 TFLOPS dense bf16, twice the L40's)
  the matrix products can run up to twice as fast, while the memory-bound operations (norms,
  activations, softmax) and the per-step overhead do not change. So the times above are an
  upper bound: the larger models should be faster by somewhat less than 2×, L = 2 about the same,
  and the advantage of compile is likely larger, since what it fuses is the part that doesn't
  speed up. Runs may land on either GPU; this changes their speed, not their results.

Interpolating linearly in L between the compiled measurements (an estimate, not measured):

| L at width 256 | 2 | 4 | 6 | 8 | 12 | 16 | L = 8, width 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| step time | 52 ms | ~83 ms | ~98 ms | ~114 ms | ~144 ms | 175 ms | 187 ms |
| 50k steps | 0.7 h | 1.2 h | 1.4 h | 1.6 h | 2.0 h | 2.4 h | 2.6 h |

At 50k steps the whole sweep (7 models × 2 seeds) is about 24 L40 GPU-hours, less on L40S nodes,
and every run fits in the 12 h limit. The periodic evaluation adds little (7 sets × 200 samples every 1,000 steps).

## 6. Diagnostics (`diagnostics/`)

### MQAR

Multi-query associative recall (Arora et al. 2023, "Zoology"), to check that the training stack
can learn plain recall, and a ladder of single changes from it towards the graph task.

```
<bos> k1 v1 k2 v2 ... k16 v16   _ _ k7 v7 _ k2 v2 _ _ k9 v9 ...      (160 tokens)
```

Keys from the first half of the node names, values from the second half, all distinct; then
every key once, in random order, at random slots among filler (`<pad>`, as the original's 0),
each followed by its value. The loss is on each queried value, predicted at its key's position;
no markers and no end tokens. Chance (copying a random value) is 1/16. The configs in
`diagnostics/configs/` add one change each, cumulatively:

| config | change |
|---|---|
| `mqar_base` | the original format |
| `mqar_a` | keys and values from one shared vocabulary |
| `mqar_ab` | pairs written `k > v` |
| `mqar_abc` | queries written `Q: k ? v`, the value predicted at `?` |
| `mqar_abcd` | `T:` and the values in random order, after the pairs |

All have 16 pairs and 160 tokens (`mqar_abcd` needs about 130). The next step towards the task
is the component structure and random edge order of the generator itself
(`dataset_generation/configs/diag_lookup_q16.json`), which differs from `mqar_abcd` in more
than one way (filler edges, unqueried targets, end tokens). Train with
`--data_config looped_lm/diagnostics/configs/mqar_base.json` (the JSON's `"kind": "mqar"`
selects the stream); the periodic evaluation on the suite is skipped (MQAR samples never repeat,
so the training metrics are held-out), but the embedding norms are still logged every
`eval_interval` steps. Use `--pad_multiple 32` with compile, so batches stay at 160 tokens.

### Two-phase diagnostic: induction pretraining, then the task

Phase 1 trains copying in the vocabulary of the graph task
(`diagnostics/induction.py`, `diagnostics/configs/induction.json`); phase 2 trains the graph
task from those weights (`--init_from`), with a fresh optimizer and schedule. A phase 1
sample is `<bos>` and segments, up to a length drawn from 100–300 tokens:

```
<bos> n1098 n1377 n1901 n1135 n667 ... T: n868 ; n1611 n562  [T: n868 ; n1611]  n1901 [n1135 n667] ...
                                                                  ^ repeat of a fresh segment ^ fragment
```

- **Fresh segments** of 4–16 tokens: node names, unique within the sample, and special tokens
  (`>`, `T:`, `Q:`, `?`, `[`, `]`, `<bt>`, `;`) placed between names, never first, last or
  next to another special (each interior slot after a name with probability 0.33).
- **Repeats** (probability 0.65 per segment once a fresh one exists): an earlier fresh segment,
  whole or (half the time) from a random offset on a name to its end, at least 3 tokens.
  Fragments run to the end so that every copy of a segment ends where the segment does; a copy
  ending mid-segment would give its last name a second continuation in the context.
- **Loss** on every token of a repeat but its first (in brackets above; role 1, so
  `train/final_accuracy` is the accuracy on supervised tokens), about half the tokens.
- **After-special tokens**: supervised tokens whose predecessor is a special token, which
  recurs all over the sample; only the name before it identifies the span, as `x` identifies `t`
  in `x > t`. The others need only one-token induction (a name occurs in one segment and its
  copies). Logged separately: `train/after_special_accuracy`, `train/other_accuracy`,
  `train/after_special_share`, `train/supervised_fraction` (supervised / real tokens).

Measured over 5,000 samples: supervised fraction per sample 0.50 on average (5–95%:
0.33–0.66), after-special share 0.226 of the supervised tokens, special-token density 0.20, mean
length 200. The after-special share is about the density of specials in the copied
text (each such token needs its own special before it), so the 20% target needs about 20%
specials. `python -m looped_lm.diagnostics.induction CONFIG` prints these statistics and an
example.

**Long contexts: `induction_long.json`** is the same with lengths 100–1,600 (the graph task's
train.json spans about 620–1,500 tokens), drawn once per batch (`length_per_batch`), so batches
carry no padding, as the graph stream draws one edge count per batch. Mean length 842,
supervised fraction 0.52, after-special share 0.227. Its phase 2 is
`dataset_generation/configs/diag_lookup_long.json`: depth 1, branching 1, 4 queries, T 5–12,
192–512 edges (1,058 tokens on average, as train.json), held out as `cfg/lookup_long`.

**Special-swap probe** (`diagnostics/special_swap.py`, no training, CPU). An after-special token
`t` in a copy of `x s t` can be found by matching the name `x` alone (names are unique) or the
pair `x s`; only the first transfers to `Q: x ?` against `x > t`. The probe makes phase 1
samples, replaces each special of every repeat by another special (never one already seen at
that place of the segment), and scores the token after it, against the same positions unswapped:

```bash
python -m looped_lm.diagnostics.special_swap checkpoints/looped_lm/RUN/model_step_5000.pt [...] [--references]
```

`--references` also scores the two symbolic matchers: matching the name gives 1.0 on both,
matching the pair gives 0.0 swapped and 1.0 unswapped.

**Recipe, with the gates.** Either phase can fail for a seed, and each has a gate that stops
a failing run early (`--gate_step`, `--gate_threshold`, §2).

- **Phase 2: step 500, threshold 0.5 on first-query accuracy.** Phase 2 from a phase 1
  checkpoint sometimes fails although phase 1 converged: in the first lookup round, 1 of 6
  checkpoints (L2, seed 2) failed with all 4 data seeds, staying at chance (first-query
  accuracy 0.04–0.06) for 10,000 steps, while the other 5 reached 0.9 by step 100–150 with
  every data seed. The outcome is a property of the checkpoint, not of the data order, and the
  special-swap probe does not predict it. On long contexts (`diag_lookup_long`, record-only
  gate) all 5 checkpoints succeeded, but the slowest (L8, seed 2) was at 0.73 at step 500 and
  crossed 0.9 only at step 850; the others were above 0.97 at step 500. A threshold of 0.5 at
  step 500 separates the two cases with a wide margin on both sides.
- **Phase 1: step 6,000, threshold 0.9 on supervised-token accuracy** (`induction_long.json`,
  10,000 steps). In the long round, 5 of 6 runs crossed 0.95 by step 3,400–4,800 and were
  above 0.95 at step 6,000; the sixth (L2, seed 0) was at 0.51 at step 6,000 and stalled at
  0.56, failing on the longer batches.

A run that fails its gate is discarded, and the next seed is used. With Slurm the fallback can
be chained, as the gate's exit status fails the job:

```bash
P2="--steps 10000 --lr 3e-4 --compile true --gate_step 500 --gate_threshold 0.5 --data_config CONFIG"
j0=$(RUN_NAME=p2_s0 SEED=0 sbatch --parsable slurm/train_looped_lm.sbatch $P2 --init_from P1_s0/model_step_10000.pt)
j1=$(RUN_NAME=p2_s1 SEED=1 sbatch --parsable --dependency=afternotok:$j0 slurm/train_looped_lm.sbatch $P2 \
     --init_from P1_s1/model_step_10000.pt)
```

Phase 1 is chained the same way with `--gate_step 6000 --gate_threshold 0.9`, and its phase 2
with `--dependency=afterok` on it. `afternotok` also starts the fallback after a crash or a
time-out, so check `gate.json` of the first run. A run that passed its gate is unaffected by
it.

### Depth curriculum

**Why.** train.json directly does not work from the two-phase weights (20,000 steps, lr 3e-4,
5 seeds, from the phase 2 long checkpoints and from the phase 1 long checkpoints). The lookup
skill transfers as "copy a successor of the source": at depth 1, first-query accuracy starts
at about 0.5, the mean of 1/b over branching 1–4. But depths 2–8, 7/8 of the queries, are
confidently wrong at the start (final loss 14–17). Within 750–3,000 steps the model falls to
choosing among the listed targets at chance, depth 1 included. Only 2 of 3 L8 runs from the
phase 2 checkpoints came back at depth 1 (grid d1_b1 0.85–0.90 at step 20,000); no run passed
chance at depth 2 or beyond. From the phase 1 checkpoints, every run stayed at chance.

**The curriculum** `configs/curriculum_depth.json` (§2) starts at depth 1 with branching 1–4,
where the model has to pick, among the source's children, the one that is a target. It then
adds depths 2, 3–4 and 5–8. In the runs of this section, each stage had to reach first-query
exact match 0.9 at its maximum depth (`cfg/train_d<d>`); the file now checks every depth of
the stage (§2). At most 10,000 steps per stage. The learning rate is constant
after warm-up (`--min_lr_ratio 1.0`), since the run length is not known in advance. Write the
check sets with `cli write --only cfg/train_d` (§2), then:

```bash
RUN_NAME=curr_L8_s0 DEPTH=8 WIDTH=256 SEED=0 sbatch --time=02:00:00 slurm/train_looped_lm.sbatch \
    --curriculum looped_lm/configs/curriculum_depth.json --steps 40000 --lr 3e-4 --min_lr_ratio 1.0 \
    --compile true --eval_interval 1000 --eval_samples 1000 \
    --eval_sets cfg/train_d1,cfg/train_d2,cfg/train_d3,cfg/train_d4,cfg/train_d6,cfg/train_d8 \
    --init_from checkpoints/looped_lm/PHASE2_RUN/model_step_10000.pt
```

`curriculum.json` in the run directory then gives the steps spent in each stage and where the
run ended.

**Result (direct format, L8 seeds 0–2 and L2 seeds 1–2, from the phase 2 long checkpoints).**
Stage 1 passed in 4 of 5 runs: L8 at steps 2,250–3,250, L2 s1 at 9,500. L2 s2 reached 0.868 in
10,000 steps. Stage 2 failed in all 4 runs that reached it. Depth 2 stayed at chance (first-query
exact match 0.06–0.13) for 10,000 steps, while depth 1 held at 0.85–0.97. The direct format
gives no signal at depth 2.

### Frontier format

**Why frontier, not path.** With branching above 1, the first token of a path answer already
needs the whole d-hop search (which child leads to a target), and every later token is a
trivial successor. Under teacher forcing that is the path-star failure (Bachmann & Nagarajan,
2024). In the frontier format every token is a one-hop lookup from the previous bracket, and
the final token selects among the last bracket (§3, "Bracket levels").

**Recipe:** frontier evaluation sets in their own directory, the same graphs as the direct
ones. A stage-1 run in the direct format is chained to the depth curriculum in the frontier
format:

```bash
python -m looped_lm.dataset_generation.cli write --suite looped_lm/dataset_generation/configs/eval_suite.json \
    --answer_format frontier --only grid/ cfg/train --check      # -> looped_lm/data/eval_suite_frontier
j=$(RUN_NAME=s1_L8_s0 DEPTH=8 WIDTH=256 SEED=0 sbatch --parsable slurm/train_looped_lm.sbatch \
    --curriculum looped_lm/configs/curriculum_depth_stage1.json --steps 10000 --lr 3e-4 --min_lr_ratio 1.0 \
    --compile true --init_from PHASE2_RUN/model_step_10000.pt)
RUN_NAME=fr_L8_s0 DEPTH=8 WIDTH=256 SEED=0 sbatch --dependency=afterok:$j slurm/train_looped_lm.sbatch \
    --curriculum looped_lm/configs/curriculum_depth.json --answer_format frontier \
    --eval_suite looped_lm/data/eval_suite_frontier --steps 40000 --lr 3e-4 --min_lr_ratio 1.0 --compile true \
    --init_from checkpoints/looped_lm/s1_L8_s0/ckpt_latest.pt
```

**Result (L8 seeds 0–2, from stage-1 reruns at steps 2,000 / 2,750 / 4,000).**
- Frontier stage 1 passed in 2 of 3 runs, at steps 8,000 and 9,250. The third never learned
  level 1 (0.03): it wrote one of the targets at random in the child slots.
- Stage 2 failed in both runs that reached it, and **the failure is at level 2**. Level 1 was
  at 0.97 with exact = set, so wrong children, not wrong order; the final selection at 1.00.
  Level 2 was at 0.27 and 0.04, again exact = set. One run solved level 2 at branching 1 (grid
  d2_b1 0.99) and not at b4 (0.00); 0.27 is about the share of b1 queries.
- Node j of level 2 is the successor of node j of level 1, b + 2 tokens back. At b = 1 the
  offset is fixed; at b > 1 the model has to align positions across brackets. The hypothesis is
  that this hidden counting step is what fails.

**dfs**, the same curriculum, from the same stage-1 checkpoints:

```bash
python -m looped_lm.dataset_generation.cli write --suite looped_lm/dataset_generation/configs/eval_suite.json \
    --answer_format dfs --only grid/ cfg/train --check           # -> looped_lm/data/eval_suite_dfs
RUN_NAME=dfs_L8_s0 ... --curriculum looped_lm/configs/curriculum_depth.json --answer_format dfs \
    --eval_suite looped_lm/data/eval_suite_dfs --init_from checkpoints/looped_lm/s1_L8_s0/model_step_N.pt
```

Each dfs token is the successor of the token just written, a `<bt>` at a dead end (a membership
check), or the source's next child after the one tried before. None needs counting. The token
kinds (§3) show which step fails.

**Result (L8 seeds 0–2, from the same stage-1 checkpoints).** Stage 1 passed at steps 2,500,
3,500 and 2,500; stage 2 failed in all three (depth-2 first-query exact match 0.045–0.059 after
10,000 steps; 0 at depths 3–8). **The failing step is the successor.** At depth 2, the final
checkpoints had branch starts (the source's children, in order) at 0.96–0.99 and backtracks at
1.00, but successors at 0.055–0.060; at the stage-1 checkpoints successors were at exactly 0
(the depth-1 habit: a branch ends after one node). On grid d2_b1, where the successor is the
final answer, it reached 0.085–0.120, about chance (0.125): the model learned that the last
node is a target, not which one. The model finds a node's children only when that node is the
queried one, which is also the step that fails in the direct format (the intermediate node is
internal) and in the frontier format (level 2 starts from the nodes of level 1).

**dfs_sep**, the same curriculum, from the same stage-1 checkpoints: the dfs answer with the
nodes of a branch joined by `>` (`c1 > x1 > x2 <bt> c2 > x3 > t`; branch starts after `<bt>`
unchanged). Rationale: every successor is then predicted right after a (node, `>`) pair, the
same pattern as an edge, which is the lookup phase 1 trained ("match the last pair, copy the
next token"), and the lookup of a query (`Q: x ?` mirrors `x > t`). In plain dfs the model
stands on the node itself, and matching that single token finds `c > x` and copies `>`, not x.

```bash
python -m looped_lm.dataset_generation.cli write --suite looped_lm/dataset_generation/configs/eval_suite.json \
    --answer_format dfs_sep --only grid/ cfg/train --check       # -> looped_lm/data/eval_suite_dfs_sep
RUN_NAME=dfs_sep_L8_s0 ... --curriculum looped_lm/configs/curriculum_depth.json --answer_format dfs_sep \
    --eval_suite looped_lm/data/eval_suite_dfs_sep --init_from checkpoints/looped_lm/s1_L8_s0/model_step_N.pt
```

**Result (L8 seeds 0–2): every stage passed**, in 6,000–7,000 steps in total.

| stage | s0 | s1 | s2 |
|---|---|---|---|
| d1 | 4,000 | 3,500 | 2,500 |
| d1-2 | 1,750 | 1,500 | 1,250 |
| d1-4 | 1,000 | 250 | 2,000 |
| d1-8 | 250 | 750 | 1,000 |

- **Final first-query exact match:** 0.90–0.96 at every depth 1–8. On the grid, 0.86–1.00 at
  b1 and b2 at every depth, but 0.62–0.84 at b4, d1 included (already 0.70–0.72 at the d1
  advance). The b4 errors are branch starts (0.94–0.98 at the end; every other kind ≥ 0.98):
  choosing the source's next child, not depth.
- **The separator fixed the successor.** At the d1 advance, before any depth-2 data, successors
  were already at 0.32 / 0.92 / 0.95 at d2 (plain dfs from the same checkpoints: 0.000), and at
  0.99–1.00 at every depth from the d1-2 advance on: with the `>` given, the model copies the
  successor without training on it.
- **The separator is the new bottleneck: first by counting.** At the d1-2 advance, separator
  accuracy at depth d was 1/(d − 1) in all three runs (d3 0.50, d4 0.33, d6 0.20, d8 0.14): the
  first `>` of a branch right, every later one replaced by `<bt>`, a branch length of 2 learned
  as a count. The count also overrode depth 1 (backtracks at d1 down to 0.38, d1 exact match
  0.52). At the d1-4 advance one run counted to 4 (d6 0.60 = 3/5, d8 0.43 = 3/7), the other two
  were above the counting values. At the end, separators and backtracks were at 0.98–1.00 at
  every depth.

**Depth generalization** (the final checkpoints on the grid at d12, d16, d24 and d32, b1, b2 and
b4; 1,000 samples per cell, first queries). The longest training samples were 1,706 / 1,700 /
1,686 tokens (s0 / s1 / s2, from a replay of each run's stream).

| cell | b1 | b2 | b4 | tokens mean / max (b1, b2, b4) |
|---|---|---|---|---|
| d12 | 0.89–0.97 | 0.85–0.94 | 0.45–0.56 | 1,573 / 1,573, 1,585 / 1,597, 1,609 / 1,645 |
| d16 | 0.86–0.95 | 0.79–0.87 | 0.22–0.41 | 1,581 / 1,581, 1,597 / 1,613, 1,629 / 1,677 |
| d24 | 0.81–0.87 | 0.68–0.76 | 0.21–0.34 | 1,597 / 1,597, 1,619 / 1,645, 1,669 / 1,741 |
| d32 | 0.73–0.78 | 0.39–0.42 | 0.18–0.19 | 1,613 / 1,613, 1,643 / 1,677, 1,709 / 1,805 |

(exact match, range over the three runs). Only d24 b4 and d32 b4 have samples longer than any
in training.

- **The model checks for a successor; it doesn't count.** Separator accuracy is flat over the
  position within the branch, 1 to 31: after nodes 1–7 (the training range) 0.996 / 0.999 /
  0.998, after nodes 8–31 0.993 / 0.989 / 0.998; no position below 0.979 in any cell.
  Successors are at 0.98–1.00 in every cell.
- **b1 declines by accumulation.** A b1 answer has only successors and separators (63 tokens at
  d32); per-token errors of about 0.5% compound to the observed exact match (s0 d32 b1: product
  of the per-token accuracies 0.72, measured 0.736).
- **Branch starts have a hard limit on their offset within the answer**, the same in all three
  runs: at offsets up to 48, the training maximum, they stay usable; at every offset from 64 on
  they fail (0.00–0.09), at any depth and branching.

  | branch start | offsets ≤ 48 | offsets ≥ 64 |
  |---|---|---|
  | s0 | 0.70–0.99 | 0.00–0.09 |
  | s1 | 0.74–0.99 | 0.00–0.01 |
  | s2 | 0.64–0.99 (but 0.11–0.14 at d16 b4 and d24 b4) | 0.00–0.02 |

  d32 b2 shows it within the training lengths: its second branch start, at offset 64, is at
  0.07 / 0.00 / 0.01, while d24 b2's, at 48, is at 0.94 / 0.94 / 0.87. d12 b4's fourth branch
  start, at offset 72, fails (0.00 in all runs) though the previous branch start is only 24
  tokens back: the limit is the distance from the start of the answer (the query, where the
  source is), not from the previous branch. Below 48, later branches are harder at the same
  offset (offset 48: 0.70 / 0.74 / 0.64 as d12 b4's third branch, 0.94 / 0.94 / 0.87 as d24
  b2's second). s2 also fails earlier at b4 (offset 32 at d16 b4: 0.11, against 0.99 at d16
  b2), so offset isn't the only factor there.
- **Backtracks depend on the run.** s1: ≥ 0.99 at every offset. s0: a gradual decline, 0.94–0.96 at
  offset 63 and 0.77–0.81 from 71 on. s2: the same cutoff as its branch starts, 0.83–0.84 at
  63, 0.14 at 71, 0.00–0.05 from 95 on. A backtrack depends only on the node just written (it
  has no successor and isn't a target, which takes a look at the target list) and not on
  anything earlier in the answer, and s1 shows it needn't degrade with distance.
- **Exact match is explained by these limits.** With every branch start past offset 48 failing
  and the target branch uniform among the b branches, the predicted exact match is 0.65 at d32
  b2 (observed 0.66–0.69), 0.79 at d12 b4 (0.74–0.80), 0.62 at d16 and d24 b4 (0.62–0.65; s2
  0.43) and 0.35 at d32 b4 (0.39–0.41).

**No fix for now.** Within depths 1–8 the dfs_sep model is the chain-of-thought baseline. The
distance limit on branch starts is recorded as a property of explicit traces: the trace grows
with the search, and the step that must look back to the query fails once the trace is longer
than any seen in training.

### Pipeline

`looped_lm/pipeline.py` holds the full recipe for one model config and seed: four runs, each
from the previous one's weights, with the settings of the L8 baseline runs.

| stage | run | data | length, gate | the next stage starts from |
|---|---|---|---|---|
| `p1` | phase 1 | `induction_long.json` | until supervised-token accuracy has been above 0.95 for 3 consecutive logs (150 steps), then 2,000 more steps; constant lr; fails at the cap of 15,000 steps | `ckpt_latest.pt` (the final weights) |
| `p2` | phase 2 | `diag_lookup_long.json` | 10,000 steps, cosine; gate at step 500: first-query accuracy > 0.5; evaluation every 500 steps | `model_step_10000.pt` |
| `st1` | curriculum stage 1, direct format | `train.json`, depth 1 | until the stage passes (at most 10,000 steps), constant lr | `ckpt_latest.pt` (the weights that passed) |
| `dfssep` | depth curriculum, dfs_sep | `train.json`, d1 → d1-8 | until the last stage passes, each stage checked at every one of its depths (at most 10,000 steps per stage) | — |

Every stage uses lr 3e-4 and `--compile true`. Run names are `NAME_<stage>_s<SEED>`. Phase 1
ended at a fixed 10,000 steps (cosine) with a gate at step 6,000 (supervised-token accuracy >
0.9) until the sanity runs of the looped models, which reached 0.95 later than the fixed-depth
ones (steps 5,250–6,850 against 3,200–4,700). Caveat: every looped model of the graph task
(P2C4K2) used the additive injection, whose residual stream keeps every injected copy of e (§1;
measured in phop/README.md: the state is i × e after i iterations at initialization), so "looping
slows phase 1" may be confounded with that accumulation. Runs of that version count as done
(`model_step_10000.pt`, from their own `config.json`), and the next stage starts from their
`ckpt_latest.pt`, which holds the same weights.
`slurm/pipeline_looped_lm.sh` submits the stages still to run as a chain of
`train_looped_lm.sbatch` jobs, each starting when the previous one succeeded, then a small CPU
job that writes the record. From the repo root, on the login node:

```bash
slurm/pipeline_looped_lm.sh loop_P2C4K2_n4 0 --prelude_layers 2 --core_layers 4 --coda_layers 2 --n_loops 4
slurm/pipeline_looped_lm.sh fixed_L12 0 --core_layers 12
```

- **Model options** go to every stage. Width 256 by default; set `WIDTH` for another, as for
  `train_looped_lm.sbatch`.
- **Failures:** a failed gate (exit status 3), a curriculum stage at its step limit (4), an
  interrupted run (5), phase 1 at its cap (6) or a crash fails its job, and the jobs after it
  are cancelled (`--kill-on-invalid-dep=yes`). The record job runs in any case.
- **Resuming:** submitting the same command again skips the stages that are done and resumes an
  interrupted one from its checkpoint. After a failed stage it submits nothing; to run a failed
  stage again, move its run directory away first.
- **Record:** `python -m looped_lm.pipeline status NAME SEED` prints each stage's state (done,
  incomplete, not started, gate failed, criterion failed, curriculum failed, or `steps_cap`:
  still in the curriculum at the run's last step), with the gate values, phase 1's end steps
  (first of the 3 logs, criterion met, end) and the steps of each curriculum stage. It writes `checkpoints/looped_lm/NAME_s<SEED>_pipeline.json`: the overall status
  (`not_started`, `in_progress`, `completed`, `failed`), the failed stage, every stage's state
  and the model config. `plan` prints the stages still to run.
- **Time limits:** `TIME_P1`, `TIME_P2`, `TIME_ST1`, `TIME_DFSSEP` (default 3, 3, 3 and 8 hours).
- **Other recipes:** `RECIPE=term INIT_FROM=<phase 2 checkpoint>` submits the terminal-edge
  stages instead ("Terminal edges" below); `RECIPE=stride INIT_FROM=<termconsol checkpoint>` the
  stride run ("Strides" below, `TIME_STRIDE`).
- `looped_lm/pipeline.py` uses only the standard library, so the script runs it with the login
  node's `python3` (`PYTHON` overrides it).

### Terminal edges

**Why.** In dfs_sep every step of the trace is a lookup except one: writing `<bt>` at a dead
end requires establishing that the node has **no** outgoing edge, and that it isn't a target.
That is an absence check, which attention handles poorly: there is no key to match, only the
lack of one. The deeper and looped models stall on exactly that decision. With the every-depth
curriculum check, 9 of the 14 dfs_sep reruns from the stage-1 checkpoints failed (L8 3/3
completed; P2C4K2 ×2 1/3, L12 1/3, P2C4K2 ×4 0/2, L20 0/3), 8 of them at stage d1-2 with
depth-1 exact match flat at 0.51–0.52 for most of the 10,000 steps: depth-1 backtracks at
0.38–0.61 (0.85 in one run), against branch starts at 0.96–0.99. The model writes `>` where a
depth-1 dead end ends, as if counting to the stage's maximum depth.

**The change.** Making branch ends explicit turns that decision into the same lookup as every
other step: with `terminal_edges` every leaf has one outgoing edge, `x > ⊥` (dead end) or
`t > ★` (target), and the `dfs_term` answer copies it: `c1 > x1 > ⊥ <bt> c2 > x2 > t > ★`.
Every node of the trace is followed by `>`, the token after `>` is the destination of the node's
edge (a node, `⊥` or `★`), and `<bt>` after `⊥` and the end token after `★` follow from the token
copied before. The data side (the budget, the vocabulary, the checker, lengths, trimming and the
audit, which finds no new shortcut) is in dataset_generation/README.md §6, §7 and §15.

**The runs** (`pipeline.py`, recipe `term`): from an existing phase 2 checkpoint, three stages
(the third, `termconsol`, added after the first results below).

| stage | run | data | settings | starts from |
|---|---|---|---|---|
| `st1term` | curriculum stage 1, direct format | `train_term.json`, depth 1; checks on `eval_suite_term` | as `st1` | the given phase 2 checkpoint |
| `dfsterm` | depth curriculum, dfs_term | `train_term.json`, d1 → d1-8; checks and evaluation on `eval_suite_term_dfs_term` | as `dfssep`: every-depth check, 10,000 steps per stage; evaluation every 1,000 steps on `cfg/train_d1` … `_d8` and the grid d1/2/4/8 × b1/2/4 | `st1term`'s `ckpt_latest.pt` |
| `termconsol` | consolidation, dfs_term | `train_term.json` (the full d1-8 mixture) | a fixed 10,000 steps, no advancement check; warm-up, then cosine to 0.1 × lr (as phase 2); evaluated as `dfsterm` | `dfsterm`'s `ckpt_latest.pt` |

Both stages pass `--vocab_size 2061`: the phase 2 checkpoint (2,059 tokens) is loaded with the
two new embedding rows (§2, `--init_from`). Run names are `NAME_st1term_s<SEED>` and
`NAME_dfsterm_s<SEED>`; the record is `NAME_s<SEED>_term_pipeline.json`. Write the two suites
first (CPU, `cfg/` and `grid/` only), then submit each chain:

```bash
python -m looped_lm.dataset_generation.cli write --suite looped_lm/dataset_generation/configs/eval_suite_term.json --only cfg/ grid/
python -m looped_lm.dataset_generation.cli write --suite looped_lm/dataset_generation/configs/eval_suite_term.json --only cfg/ grid/ --answer_format dfs_term
RECIPE=term INIT_FROM=checkpoints/looped_lm/fixed_L12_p2_s0/model_step_10000.pt \
    slurm/pipeline_looped_lm.sh fixed_L12 0 --core_layers 12
```

Time limits `TIME_ST1TERM`, `TIME_DFSTERM` and `TIME_TERMCONSOL` (3, 8 and 3 hours). Recipe
`fullterm` (`RECIPE=fullterm`, no `INIT_FROM`) runs phases 1 and 2 of the main recipe first, for
a new seed, then the three term stages, `st1term` from phase 2's `model_step_10000.pt`.
`configs/curriculum_depth_20k.json` is `curriculum_depth.json` with a 20,000-step stage limit.

**Result: terminal edges remove the stall.** The five types (L8, P2C4K2 ×2, L12, P2C4K2 ×4,
L20), seeds 0–2, from their phase 2 checkpoints: **13 of the 14 dfs_term curricula completed**,
against 5 of the same 14 in dfs_sep with the same every-depth check (×4 s2 had no stage-1
checkpoint for either). Steps per stage:

| run | st1term | d1 | d1-2 | d1-4 | d1-8 | dfs_term total |
|---|---:|---:|---:|---:|---:|---:|
| L8 s0 / s1 / s2 | 2,000 / 3,000 / 4,250 | 2,000 / 2,250 / 3,500 | 2,000 / 1,500 / 1,500 | 1,250 / 500 / 2,000 | 250 / 1,000 / 500 | 5,500 / 5,250 / 7,500 |
| ×2 s0 / s1 / s2 | 3,250 / 2,750 / 4,000 | 5,500 / 6,000 / 5,500 | 1,750 / 1,250 / 3,000 | 1,750 / 500 / 750 | 1,250 / 250 / 1,750 | 10,250 / 8,000 / 11,000 |
| L12 s0 / s1 / s2 | 1,500 / 5,250 / 5,250 | 3,000 / 2,250 / 3,500 | 2,000 / 500 / 5,250 | 1,000 / 500 / 3,250 | 750 / 750 / 1,250 | 6,750 / 4,000 / 13,250 |
| ×4 s0 / s1 | 3,500 / 2,750 | 3,000 / 3,000 | 2,750 / 2,250 | 1,000 / 500 | 250 / 1,500 | 7,000 / 7,250 |
| L20 s0 / s1 | 2,250 / 1,750 | 5,250 / 3,000 | 2,750 / 1,500 | 1,250 / 750 | 500 / 500 | 9,750 / 5,750 |

The two failures are not the backtrack decision:
- **×4 s2** failed stage 1 (direct format, depth 1) again: 0.51 for about 4,000 steps, then up
  to 0.885 and 0.853 at the limit (0.78 without terminal edges). Both stage-1 failures of this
  seed came from **the one phase 1 checkpoint trained with the end criterion and constant
  learning rate** (§6, "Pipeline": crossing at 6,400, end at 8,500); every other stage-1 run
  then had started from a 10,000-step cosine phase 1. **Counterexample:** a new seed, ×4 s3,
  run through the whole pipeline (recipe `fullterm`) with the same phase 1 rule (crossing at
  6,000, end at 8,100) passed stage 1 in 1,750 steps and the dfs_term curriculum in 3,750, the
  fastest of all runs. The rule doesn't break stage 1; s2 is one bad seed, not investigated.
- **L20 s2** timed out in stage d1-2 while still learning depth 2: for about 7,000 steps it
  closed every branch after one node (d2 successors at 0.00–0.04, as if counting to depth 1),
  then learned d2, reaching 0.899 at a check (threshold 0.9) and 0.82 at the limit. Its
  backtracks were at 1.00 throughout. **Rerun** from the same stage-1 checkpoint with the same
  seed and a 20,000-step stage limit (`curriculum_depth_20k.json`, run `fixed_L20_dfsterm20k_s2`),
  it completed in 21,750 steps: d1 6,250 (4,500 before), d1-2 9,750, within the old limit. Same
  checkpoint, same seed, same data, a different trajectory from the first stage on: the runs are
  not deterministic on the GPU, and a stage that sits near its threshold at the step limit can
  pass or fail by chance. **So results are reported per type over seeds**, never from a single
  run.

**Every lookup decision is solved.** At the end of the 13 completed runs, on `cfg/train_d1` …
`_d8` (first queries): successor, separator, terminal and backtrack at 1.00 at every depth
(0.99–1.00 for one run's terminals), against depth-1 backtracks at 0.38–0.61 in the failed
dfs_sep runs. Exact match is 0.90–0.96 at every depth (by construction: the curriculum stops
when every depth passes 0.9).

**What remains is the branch start**, the choice of the source's next child in canonical
order: 0.94–0.98 per token, no better than in the completed dfs_sep runs (0.95–0.99). It is a
judgement about edge positions (the source's next edge after the one tried), not a presence
lookup. Each branch tried is another branch start, so exact match falls with b:

| | b1 | b2 | b3 | b4 |
|---|---|---|---|---|
| first-query exact match, mean of d1–d8, 13 runs | 0.97–1.00 | 0.97–0.99 | 0.92–0.95 | 0.76–0.82 |

On the grid at b4 (d1, d2, d4, d8), exact match is 0.69–0.82 in dfs_term and 0.67–0.87 in the
completed dfs_sep runs.

**Consolidation fixes the branch starts.** The `termconsol` stage (10,000 steps on the full
d1–8 mixture, no check) from each completed dfs_term curriculum, 14 runs (L8, ×2, L12 s0–s2;
×4 s0, s1, s3; L20 s0, s1), on `cfg/train_d1` … `_d8` and the grid (first queries), before →
after:

| per type (3 seeds; L20: 2) | exact match d1–d8 | b1 | b2 | b3 | b4 | branch start (mean d1–8) | grid b4 (d1, d2, d4, d8) |
|---|---|---|---|---|---|---|---|
| L8 | 0.90–0.94 → 0.99–1.00 | 0.98–1.00 → 1.00 | 0.97–0.99 → 1.00 | 0.93–0.94 → 1.00 | 0.76–0.81 → 0.99–1.00 | 0.949–0.961 → 0.998–1.000 | 0.69–0.77 → 0.98–1.00 |
| ×2 | 0.90–0.94 → 1.00 | 0.99 → 1.00 | 0.98 → 1.00 | 0.94 → 1.00 | 0.79–0.80 → 0.99–1.00 | 0.957–0.961 → 0.999–1.000 | 0.68–0.82 → 0.98–1.00 |
| L12 | 0.90–0.93 → 1.00 | 0.98–1.00 → 1.00 | 0.97–0.99 → 1.00 | 0.92–0.94 → 1.00 | 0.76–0.78 → 0.99–1.00 | 0.952–0.956 → 0.999–1.000 | 0.69–0.79 → 0.98–1.00 |
| ×4 | 0.90–0.96 → 1.00 | 0.97–0.99 → 1.00 | 0.97–0.98 → 1.00 | 0.94–0.95 → 1.00 | 0.77–0.82 → 1.00 | 0.954–0.964 → 1.000 | 0.70–0.82 → 0.99–1.00 |
| L20 | 0.91–0.95 → 1.00 | 0.99 → 1.00 | 0.98 → 1.00 | 0.94–0.95 → 1.00 | 0.78–0.81 → 1.00 | 0.957–0.960 → 1.000 | 0.73–0.79 → 0.99–1.00 |

After consolidation every token kind is at 1.000 at every depth in every run (successor,
separator, terminal, backtrack, end), branch starts at 0.997–1.000. The gain is gradual over the
10,000 steps (mean over the 14 runs):

| step | 1,000 | 3,000 | 5,000 | 7,000 | 9,000 | 10,000 |
|---|---|---|---|---|---|---|
| exact match b4 (mean of d1–8) | 0.81 | 0.85 | 0.92 | 0.97 | 0.99 | 0.997 |
| branch start | 0.962 | 0.970 | 0.985 | 0.995 | 0.999 | 0.999 |

**Caveat: the learning rate decays on a cosine through the stage** (to 0.1 × lr at step 10,000),
so these runs don't tell more training on the full mixture from a lower learning rate; a
constant-lr consolidation would. Everything above is within the training distribution (d ≤ 8,
b ≤ 4).

### Strides

**Question.** Can a trace-trained model compose two lookups in one forward pass, and do looped
and fixed architectures differ? In dfs_term every written node is one lookup away from the node
before it. A stride token makes the step skip nodes: `x >2 y` asks for y, two hops ahead of x,
with the node in between never written, so the two lookups have to happen inside the model.

**Data** (dataset_generation/README.md §6, §7, §12):
- **Absorbing terminal edges:** one `⊥ > ⊥` and one `★ > ★` per sample, shuffled and counted in
  the edge count, so a stride past a branch's end lands on its terminal (`c1 >2 h3 >2 ★` at d = 3
  and at d = 4).
- **Steps:** after a branch's first node, each step is `>` (predicted, with its loss, as in
  dfs_term), `>1` or `>2` (given: no loss, outside exact match), drawn independently.
  - `>1` means one hop, like `>`, but is a new token. Lookups match the pair (node, `>`), and
    the special-swap probe (§6, "Two-phase diagnostic") showed checkpoints that depend on the
    separator token itself, so a new token at the lookup position could break even the first hop.
    `>1` is the control for that, separating it from composition.
  - Branch starts, `<bt>` and the end token are unchanged; the final answer moves to `★` when a
    stride skips the target.
- **Training data:** `train_stride2_b1.json`, train_term.json with branching 1 (queries and
  distractors), absorbing edges, and steps `>` 0.25, `>1` 0.25, `>2` 0.5. With b1 every query
  branch ends in `★`; `⊥` appears only in other components.
- **Evaluation:** `eval_suite_stride.json` (`looped_lm/data/eval_suite_stride`), 1,000 samples per
  set at d1 … d8, three families on the same graphs (one seed stream per depth): `stride1/dD`
  (all `>`), `stride1tok/dD` (all `>1`), `stride2/dD` (all `>2`). In stride 2, nodes after `>2`
  exist from d3 on: at d2 the step lands exactly on `★`, at d1 through `★ > ★`.
- **Vocabulary:** `STRIDE_VOCAB`, 2069 tokens (`>1` … `>8` after `⊥`, `★`; later strides need no
  change); the 2061-token checkpoints grow by 8 rows (§2).

**Runs** (recipe `stride`, one stage `stride2`): from each of the 15 consolidated checkpoints
(`NAME_termconsol_s<SEED>/model_step_10000.pt`: L8, ×2, L12, L20 s0–s2; ×4 s0, s1, s3), 10,000
steps, lr 3e-4 constant after the warm-up, `--vocab_size 2069`, evaluated every 500 steps on
`stride2/d2`, `d3`, `d4`, `d8`, `stride1tok/d4` and `stride1/d4`. Run names
`NAME_stride2_s<SEED>`, records `NAME_s<SEED>_stride_pipeline.json`, time limit `TIME_STRIDE`
(2 hours).

```bash
python -m looped_lm.dataset_generation.cli write --suite looped_lm/dataset_generation/configs/eval_suite_stride.json --check
RECIPE=stride INIT_FROM=checkpoints/looped_lm/fixed_L12_termconsol_s0/model_step_10000.pt \
    slurm/pipeline_looped_lm.sh fixed_L12 0 --core_layers 12
```

**Success** (per run): 2-hop node accuracy (the token after `>2` when it is a node) ≥ 0.9 at every
depth d3 … d8 of `stride2`, on the final checkpoint. The steps to 0.5 and to 0.9 are the first
evaluation at which d3, d4 and d8 are all at the threshold (500-step resolution). Reported per type
over seeds, with the final hop metrics on every stride set (the terminal kinds, exactly at hop 2
and through the absorbing edge, separately; they are not part of the criterion), `>1` against `>`,
the share of wrong 2-hop nodes equal to the 1-hop successor, 2-hop nodes by edge order, stride-1
exact match at the end, and exact match on the dfs_term `cfg/train_d1` … `_d8` (b1–b4) to check
what training on b1 cost.

**Result: 1 of 15 runs learned the 2-hop step.** All 15 runs completed (28–53 minutes each).

| type | `>2` learned (2-hop node accuracy ≥ 0.9, d3–d8) | steps to 0.5 / 0.9 | `>1` learned (node accuracy ≥ 0.9) |
|---|---|---|---|
| L8 | 0/3 | — | 3/3 (by step 500–1,500) |
| P2C4K2 ×2 | 0/3 | — | 0/3 |
| L12 | 1/3 (s1) | 1,000 / 1,000 | 2/3 |
| P2C4K2 ×4 | 0/3 | — | 2/3 |
| L20 | 0/3 | — | 1/3 (s2, at step 2,500) |

- **L12 s1 composes two lookups in one pass.** It was at 0.00 at step 500 and 0.92–0.93 at
  step 1,000 (a sudden transition, as in the lookup plateaus of this section), 0.99 at every
  depth d3–d8 at the end (stride-2 exact match 0.97–0.99), with no dependence on the edge order
  (0.993 when the second hop's edge comes after the first in the edge list, 0.990 before).
- **The other 14 stayed at 0.00 for all 10,000 steps.** Their terminals after `>2` are at
  0.99–1.00 (exactly at hop 2 and through the absorbing edge), none of their wrong nodes is the
  1-hop successor, and their training loss is flat at about 1.35–1.40 from step 1,000 on (L12 s1:
  0.11). Everything fits **★ as a default answer after `>2`**: at b1 every branch ends in ★, which
  is the token after `>2` in 41% of training steps, the most likely single token. (Inferred: the
  evaluation did not store the predicted tokens.)
- **The `>1` control failed in 7 of 15 runs** (node accuracy 0.01–0.13 after `>1`, against
  0.98–1.00 after `>` in every run). Only the token changed: in those runs the lookup works after
  `>` itself and not after a new token at the same place, as the special-swap probe suggested.
  For them, the `>2` failure says nothing about composition; of the 8 runs that handle `>1`, only
  L12 s1 learned `>2`.
- **Training on b1 destroyed dfs_term at b ≥ 2.** On `cfg/train_d1` … `_d8` (0.99–1.00 before),
  first-query exact match by branching: b1 0.95–1.00, b2 0.13–0.26, b3 0.04–0.12, b4 0.02–0.06.
  Backtracks fell to 0.00 in 13 runs (`<bt>` never occurs in b1 answers), and terminals to
  0.58–0.59, the share of ★ among these sets' terminals (1/1.75): every terminal is now written
  as ★. At b1, "every branch ends in ★" is always true, and that rule replaced the terminal-edge
  lookup.

**Lesson: never train on a distribution where a lookup's answer is predictable without the
lookup.** At b1 the terminal is always ★, so the terminal-edge lookup was dropped (and with it
every b ≥ 2 answer), and ★ became the cheapest answer after `>2`, a default that 14 of 15 runs
settled into instead of learning the composition. The question this round was meant to answer
(can the models compose, and do looped and fixed differ) is therefore open: one fixed-depth run
shows that composition can be learned within 1,000 steps; the others never left the default.

**Logit lens** (`diagnostics/logit_lens.py`, CPU, no training): at the positions that predict a
node after `>2` (and, for comparison, after `>` where the answer's successor is a node), the
residual after the embedding and after every block applied goes through the final norm and the
head; per layer, the share of positions whose top prediction is the 1-hop node and the 2-hop
node. On L12 s1's final checkpoint it shows where the intermediate node appears and where the
answer replaces it. Output: `<run>/eval/lens/<checkpoint>.json`.

```bash
python -m looped_lm.diagnostics.logit_lens checkpoints/looped_lm/fixed_L12_stride2_s1/model_step_10000.pt
```

Result (2,400 `>2` and 4,200 `>` positions, d3–d8): after `>2` the top prediction is the 2-hop node
at 0.00 up to layer 8, 0.82 at layer 9 and 0.99 from layer 10; the 1-hop node is never the top
prediction (≤ 0.01 at every layer). After `>`, the answer (the 1-hop node) is at 0.41 at layer 9,
0.85 at layer 10, 1.00 from layer 11. The intermediate node never surfaces in the head's space, and
the composed answer is readable no later than the single-hop one, which suggested the composition
is prepared in the prompt (a pointer composed at the later edge of each pair, in either order)
rather than computed at the query; the edge-order split of the hop metrics cannot tell the two
apart. Prompt isolation (below) tested this and refuted it: L12 s1 composes at the query, and the
lens timing reflects when the answer becomes readable, not where it is computed.

**Prompt isolation** (`diagnostics/edge_isolation.py`, CPU, no training): in mode `isolated`, every
position of the edge list attends only to BOS and the earlier tokens of its own edge (src, >, dst),
and every position of the target list (`T:` and the targets) only to BOS and the earlier positions
of the target list; queries and answers keep full causal attention (`LoopedLM.forward(tokens,
attn_mask)`; mode `edges` isolates the edges only, `full` is the model). Nothing can then be
composed across edges, or along a chain in the target list, before the queries, while a single
lookup at the query (a node and its successor share an edge) still works. Reported with and without
isolation: node accuracy after `>2` (also split by whether the 2-hop node is in the target list;
in the b1 stride sets that is exactly when it is the branch's last node, so the split also separates
landing on the branch end from landing inside it) and after `>` (stride suite, d3–d8), and
first-query exact match on the plain dfs_term `cfg/train_d1` … `_d8`. If L12 s1 precomputes, `>2`
collapses and `>` holds; an L8 consolidated checkpoint (no stride training) on the plain sets checks
that the isolation itself leaves ordinary lookups intact. Output:
`<run>/eval/edge_isolation/<checkpoint>.json`.

```bash
python -m looped_lm.diagnostics.edge_isolation checkpoints/looped_lm/fixed_L12_stride2_s1/model_step_10000.pt
python -m looped_lm.diagnostics.edge_isolation checkpoints/looped_lm/L8_termconsol_s0/model_step_10000.pt --no_stride
```

Result (`--modes full edges isolated`, 200 samples per set, first queries): **the precomputation
hypothesis is refuted.** Node accuracy on L12 s1 after `>` (1-hop) and after `>2` (2-hop):

| d | 1-hop full | 1-hop edges | 1-hop isolated | 2-hop full | 2-hop edges | 2-hop isolated | (1-hop isolated)² |
|---|---|---|---|---|---|---|---|
| 3 | 1.000 | 0.823 | 0.818 | 0.995 | 0.685 | 0.675 | 0.668 |
| 4 | 1.000 | 0.842 | 0.840 | 0.980 | 0.705 | 0.710 | 0.706 |
| 5 | 1.000 | 0.834 | 0.836 | 0.993 | 0.703 | 0.700 | 0.699 |
| 6 | 0.999 | 0.823 | 0.824 | 0.990 | 0.672 | 0.675 | 0.679 |
| 7 | 0.999 | 0.822 | 0.821 | 0.992 | 0.682 | 0.682 | 0.674 |
| 8 | 1.000 | 0.823 | 0.822 | 0.993 | 0.688 | 0.688 | 0.676 |

(n: 400–1,400 1-hop and 200–600 2-hop positions per depth.) With the prompt isolated, the 2-hop
accuracy equals the square of the 1-hop accuracy within 0.012 at every depth: two lookups at the
query, each degraded alike by the isolation. A model that read composed pointers from the prompt
would fall far below that. The 2-hop nodes inside the branch (never targets, so the target list
cannot help them), d ≥ 5 pooled, n = 1,600: 0.992 full, 0.693 edges, 0.691 isolated, the same as all
2-hop nodes. Isolating the target list on top of the edges changes nothing (within 0.01), so the
target list is not used either.

The L8 control (no stride training, plain `cfg/train_d1` … `_d8`): first-query exact match falls
from 1.000 to 0.75 (d1) … 0.05 (d8) under isolation, but its single lookups survive (successor
accuracy 0.97–0.99 at d2–d8). What breaks is `separator` (0.65–0.69 at d5–d8) and `branch_start`
(about 0.8), tokens that need information gathered across edges. So the isolation does not damage a
plain lookup, and exact match is the wrong control metric. L12 s1's lookups lean on other edges more
than L8's: 0.82–0.84 under isolation against 0.97–0.99.

## 7. Tests

```bash
python tests/looped_lm/test_model.py       # 19 tests, CPU, under a minute
python tests/looped_lm/test_curriculum.py  # 9 tests
python tests/looped_lm/test_mqar.py        # 5 tests
python tests/looped_lm/test_induction.py   # 11 tests
python tests/looped_lm/test_pipeline.py    # 7 tests
python tests/looped_lm/test_phop.py        # 13 tests (p-hop induction, injection, positions; phop/README.md)
```

- **Pipeline:** from scratch, the plan has the four stages in order with the baseline's
  settings, each from the previous stage's checkpoint, and every stage's options parse with
  train.py's and name existing files. On run directories built stage by stage: the plan starts
  at the first stage not done (an interrupted one included, and phase 1 within its 2,000 steps
  after the criterion), stops at a failed gate, phase 1 at its cap, a failed curriculum or a
  curriculum still running at the step cap, and is empty when every stage is done (a completed
  curriculum without its checkpoint is not done); the record has the overall status, the failed
  stage, the gate values, phase 1's end steps and the curriculum steps. A phase 1 run of the
  earlier recipe is done at `model_step_10000.pt` (the next stage starts from its
  `ckpt_latest.pt`), and fails the pipeline if it failed its gate. A run stopped by SIGUSR1
  before its end exits with status 5 and resumes from its checkpoint when started again. The
  `term` recipe: stage 1 from the given phase 2 checkpoint (required), then dfs_term from its
  `ckpt_latest.pt`, both on train_term.json with `vocab_size` 2061, the terminal-edge suites and
  the 20 evaluation sets; resume and status as in the main recipe, with its own record file,
  and the main recipe unaffected. Its third stage, the consolidation, starts from dfsterm's
  `ckpt_latest.pt`: train_term.json in dfs_term for a fixed 10,000 steps, no curriculum, cosine
  to 0.1; it is all that's left once dfsterm is done, resumes when interrupted, is done at
  `model_step_10000.pt`, and never runs after a failed dfsterm. `fullterm`: phases 1 and 2 are
  the main recipe's (the same runs), then the term stages, stage 1 from phase 2's
  `model_step_10000.pt`, without `init_from`; its own record file. `curriculum_depth_20k.json`
  is `curriculum_depth.json` with a 20,000-step stage limit. `stride`: one stage from the given
  checkpoint (required), train_stride2_b1.json in dfs_term with `vocab_size` 2069, 10,000 steps
  at a constant lr after the warm-up, evaluated every 500 steps on the six stride sets; done at
  `model_step_10000.pt`, resumed when interrupted; its own record file.

- **Curriculum:** the depth curriculum's stages are train.json with only the depth changed,
  with half the probability on the depths new in each stage and half on the earlier ones,
  each half uniform; the check sets are every depth from 1 to the stage's maximum and exist in
  the suite as train.json with that depth. A stage's stream is deterministic in (seed, stage,
  step within stage), differs from other stages and seeds, and has the stage's depth mix. The
  stage logic advances, completes and fails at the step limit, and rejects invalid files; with
  several check sets it passes only when every set was evaluated and reached the threshold, and
  records each set's value. A model with the count-to-max profile (exact match 1.0 at the
  stage's maximum depth, 0.5 below) passes a stage checked at its maximum depth alone but fails
  one checked at every depth at its step limit, each check stopping at d1; a model above the
  threshold at every depth passes, with every set evaluated and logged. A
  run with checks that always pass goes through the stages at the expected steps, logs the
  stage, writes `curriculum.json`, a `model_step_N.pt` at every stage advance and at the end,
  and is not restarted. With frontier answers, the checks and the periodic evaluation log the
  bracket levels of each depth. A run
  interrupted mid-stage and resumed (across a stage change) gives the same losses as an
  uninterrupted one. A run doesn't resume under another curriculum file. A stage that never
  passes stops the run at its limit, with a checkpoint, the stage log and exit status 4, and
  is not restarted. A missing check set fails at the start.

- **Induction:** every supervised token is determined by the context (each earlier occurrence
  of its one or two preceding tokens, ending in a name, is followed by it); never two specials in
  a row; the first token of a repeat is unsupervised; names outside repeats are unique; `segment`
  and `offset` identify the copied token; the special-swap probe gives 1.0 / 0.0 for the two
  symbolic matchers;
  `after_special` marks exactly the supervised tokens after a special; the supervised fraction
  and after-special share are in range; the stream is deterministic and worker-independent; the
  oracle stub gets every supervised token right and the after-special / other split adds up; a
  short run logs the split metrics (and no first-query accuracy by depth); `--init_from` loads the weights exactly (with lr 0 one step
  changes nothing), starts a fresh optimizer at step 0, refuses another model config, and
  yields to resuming. The gate: a passing gate lets the run finish; a failing one stops at
  the gate step without a checkpoint, writes `gate.json`, logs `gate/passed` 0, is not
  restarted when submitted again, and the command line exits with status 3; on the induction
  task the gate measures the supervised-token accuracy (the logged `train/final_accuracy` at
  the gate step); a gate step that is not a multiple of `log_interval` or beyond `steps` is
  refused; a record-only gate (`gate_enforce false`) is written and logged but the run continues.
  The end criterion (`--end_logs`): on a sequence of logged values, the count resets at a value
  at or below the threshold and the criterion is met at the third consecutive value above it;
  a run always above ends `end_extra` steps after its third log, with `end.json` and
  `model_step_N.pt`, and is not restarted; interrupted before the criterion and resumed, it ends
  at the same step with the same weights; a run never above, or one whose extra steps would pass
  `--steps`, fails at `--steps` with a checkpoint and exit status 6 and is not restarted; a
  checkpoint without the criterion is not resumed with it. The
  long config draws one length per batch (no padding) over 100–1,600 tokens, with the same
  supervised fraction and after-special share; the short config keeps one length per sample.
  `--init_from` into a larger vocabulary (2059 → 2061, a run on terminal-edge data): every old
  embedding row unchanged after a step at lr 0, the two new rows exactly Normal(0, 1/√width)
  draws from the run's seed, every other weight unchanged; a smaller vocabulary, or a larger one
  with another config difference, is refused, and terminal-edge data with a 2059-token model is
  refused with the option to pass. Likewise 2061 → 2069 (a run on strided data): the 8 new rows
  from the run's seed, everything else unchanged, and strided data with a 2061-token model
  refused with the option to pass.

- **MQAR:** the layout of every ladder config (pairs, target list, every key queried once with
  its value, filler elsewhere, disjoint halves in `mqar_base`); consecutive configs differ by one
  flag; the stream is deterministic and the same for any number of workers; an oracle stub
  reading one position ahead gets every answer and every first query right (the loss and
  prediction positions agree with the objective); a short training run logs the first-query
  accuracy and the embedding norms without evaluation sets.

- **Causality:** the logits at position t, and the state after every iteration of the core,
  don't change when the tokens after t change (n_loops 1, 2 and 4).
- **First queries by d and b:** the objective's counts by depth and by branching match the
  first queries of each value and add up to `first_n` / `first_correct`; a short training run
  logs `train/first_query_accuracy_d<d>` / `_b<b>` for the task's values only.
- **Loss:** equal to the cross-entropy of the full logits at the masked positions (so the head
  at loss positions only is exact); unmasking one answer removes exactly its term; padding never
  contributes (arbitrary tokens in place of `<pad>`, or each sample alone, give the same loss).
- **Exact match:** in the path format, a wrong intermediate node leaves every final answer
  right but its query wrong, in the objective's counts (all queries, first queries, by depth)
  and in the evaluation alike; in the direct format, exact match equals final-answer accuracy.
- **Bracket levels (frontier):** with two level-1 children swapped, level 1 is wrong but its
  set is right; with a wrong node at level 2, level 2 is wrong, set included; every other level
  and the final selection stay right, and exact match fails for both queries; a clean oracle
  gets every level; the direct format has no levels.
- **Token kinds (dfs, dfs_sep):** token accuracy by kind and depth matches kinds recomputed from
  the query records, and one error at a `<bt>`, one at a branch start, one at a successor and
  (dfs_sep) one at a `>` each lower their own kind only; in dfs_sep every successor follows a
  `>`; separator accuracy by position within the branch matches positions recomputed from the
  answers, the error lowering its own position only; branch starts and backtracks by offset
  within the answer match offsets recomputed from the query records (in dfs_sep, branch starts
  at multiples of 2d, backtracks at 2d − 1 past them), the errors lowering their own offsets
  only; direct and frontier answers have no kinds.
- **Token kinds (dfs_term) and exact match by branching:** the six kinds (successor, separator,
  terminal, backtrack, branch start, end) by depth match kinds recomputed from the tokens (every
  successor after a `>`, every `⊥` followed by `<bt>`, every `★` by the end token), one error
  at each lowering its own kind only; a wrong `⊥` or `★` with the target right fails exact match,
  a wrong end token doesn't; the end kind counts either end token as right (`;` predicted for
  `<eos>` and the reverse); separators by position run to d; successors by position match their
  levels (2 … d) and terminals sit at level d, each error counted at its own level. Exact match by branching on a set
  mixing b = 1, 2 counts each value's first queries, with the wrong rows where they are.
- **Prompt isolation:** the mask is causal; within the edge list each position sees only BOS and
  the earlier tokens of its own edge, and in mode isolated each target-list position only BOS and
  the earlier target-list positions (against an explicit construction); an explicit causal mask
  gives the default output; changing one edge's tokens leaves the other edges' hidden states
  unchanged, reaches the target list in mode edges but not in mode isolated, and reaches the
  queries in both.
- **Logit lens:** one reading after the embedding and after every block applied (P + n_loops × C
  + K, labelled in order), for a plain and a looped model; the last reading is the model's own top
  prediction; the positions probed after `>2` are those of the hop metrics, and the last layer's
  2-hop share is the evaluation's 2-hop node accuracy.
- **Hops (strided dfs_term, a set written and read with `load_set`):** stride tokens have role 7
  and no loss; branch starts are only the answers' first tokens and the tokens after `<bt>`, never
  a token after a stride token; per step token and depth, the counts of each kind of landing
  match `hop_metadata`; the oracle gets every hop and every query right; one wrong 2-hop node
  equal to the 1-hop successor and one equal to the source lower the node accuracy of their
  depths, give `node_wrong` and `node_wrong_is_hop1` (1/2 when both are at one depth) and fail
  their queries' exact match, a wrong prediction at a stride token changes nothing, and nodes
  after + before in edge order add up to the nodes of `>2`; the flat metrics of the periodic
  evaluation carry the depth when the set mixes depths.
- **Evaluation:** with an oracle stub whose hidden state at position p encodes the token at
  p + 1, every answer is correct, chance and the Wilson interval are right, and the (d, b)
  breakdown adds up; the first-query results by depth and by branching count each value's first
  queries and add up, and a set with a single d and b has none; the same oracle shifted to the answer's own position scores 0, so
  `pred_pos` is what is used.
- **Parameter counts** match the formula (also with prelude and coda, and heads × head_dim ≠
  width) and the figures above, and don't depend on `n_loops`.
- **Structure and initialization:** `n_loops = 0`, and `n_loops > 1` without a core, are
  refused; layer counts; standard deviations of the embedding (1/√width by default, or the given
  value, saved in the config), the projections and the output projections scaled by the
  effective depth (n_loops 1 and 2); norm gains 1; no biases; tied head; the logged embedding
  norms.
- **Loops:** `n_loops = 1` equals a frozen copy of the model before looping, bit for bit (the
  same weights at the same seed, outputs in float32 and bf16 autocast, state_dict keys), and
  P2 C4 K2 equals P0 C8 K0. `n_loops = 2` and 4 match s₀ = 0, sᵢ₊₁ = core(sᵢ + e) computed by
  hand. With iteration 1's input replaced by a detached copy, the prelude's output gets exactly
  the sum of the gradients at the later iterations' core inputs, each nonzero: the prelude gets
  gradient through every injection. Every parameter gets gradient. (The linear injection and
  `loop_states` are tested in test_phop.py.)
- **Learning-rate schedule** values at the warm-up, the middle and the end.
- **Overfitting:** a tiny model reaches a loss below 0.05 on one fixed batch.
- **Resuming:** a run stopped at step 6 and resumed gives the same losses on steps 7–12 as an
  uninterrupted run; resuming with another seed is refused.
