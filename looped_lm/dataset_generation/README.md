# Graph-reachability data for the looped causal transformer

This package generates a synthetic reasoning task for a looped causal language model, written as
plain token sequences. A sample describes a directed graph as a list of edges, lists the target
nodes, and asks queries: *from this source, which target can you reach?* Answering requires
following the graph from the queried source for d hops through b competing branches.
Optionally, the model writes the search out (path, frontier or depth-first answers).

The package depends only on numpy and torch and has no link to the TRM code in this repository.

```
looped_lm/dataset_generation/
  vocab.py      the shared vocabulary (special tokens + 2048 node names)
  config.py     TaskConfig: every knob; Dist: integer distributions
  generate.py   make_sample(): one sample, a pure function of (config, seed, index, split, stream)
  formats.py    the four answer formats and the token roles
  dataset.py    TrainStream (infinite, on the fly), GeneratedDataset, StoredDataset, collate
  storage.py    fixed sets on disk (flat .npy arrays + meta.json + readable samples.jsonl)
  suite.py      evaluation suites: a (d, b) grid, companion pairs, a T-versus-b diagnostic and mixed sets
  checker.py    independent validation from token ids alone
  audit.py      shortcut audit and length statistics
  cli.py        command line
  configs/      train.json (training stream), eval_suite.json (evaluation sets); train_term.json and
                eval_suite_term.json: the same with terminal edges
looped_lm/data/            default output of `write` (ignored by git, like every data/ directory)
```

Contents: [1. The task](#1-the-task) · [2. Quick start](#2-quick-start) ·
[3. How a sample is built](#3-how-a-sample-is-built) · [4. Component shapes](#4-component-shapes-and-trimming) ·
[5. Backward search](#5-backward-search-and-the-number-of-targets) · [6. Tokens and layout](#6-tokens-and-layout) ·
[7. Answer formats](#7-answer-formats) · [8. What a sample contains](#8-what-a-sample-contains) ·
[9. Configuration reference](#9-configuration-reference) · [10. Determinism and seeds](#10-determinism-and-seeds) ·
[11. PyTorch access](#11-pytorch-access) · [12. Evaluation suites and files on disk](#12-evaluation-suites-and-files-on-disk) ·
[13. Command line](#13-command-line) · [14. Validation](#14-validation-checker-audit-statistics) ·
[15. Known properties](#15-known-properties-of-the-data) · [16. Tests](#16-tests)

## 1. The task

A real sample with depth d = 3 and branching b = 3, one query, one distractor and no padding
(T = 2 targets). The answer format changes only the text after `?`:

```
<bos>
n16 > n22 n32 > n14 n23 > n32 n28 > n38 n1 > n4 n24 > n39 n4 > n25 n26 > n21 n2 > n28 n11 > n7 n16 > n2 n22 > n26 n11 > n23 n8 > n24 n16 > n1 n27 > n19 n11 > n8 n7 > n27
T: n25 n14
Q: n11 ? n14 <eos>                                                   direct
Q: n11 ? n23 n32 n14 <eos>                                           path
Q: n11 ? [ n7 n23 n8 ] [ n27 n32 n24 ] [ n19 n14 n39 ] n14 <eos>     frontier
Q: n11 ? n7 n27 n19 <bt> n23 n32 n14 <eos>                           dfs
Q: n11 ? n7 > n27 > n19 <bt> n23 > n32 > n14 <eos>                   dfs_sep
```

The queried source `n11` has three branches of three edges each:
- `n7 > n27 > n19` ends at a dead end;
- `n23 > n32 > n14` ends at the target `n14`;
- `n8 > n24 > n39` ends at a dead end.

The distractor `n16` has the same shape, and its branch `n1 > n4 > n25` ends at the other target.

Seen from the target list, `n14` and `n25` look alike. Only following the edges from `n11`
tells them apart.

The same graph, drawn from the edge list:

```mermaid
flowchart TB
    subgraph QC["queried component: Q: n11 ?"]
        direction LR
        n11(["n11<br/>queried source"]) --> n7 --> n27 --> n19["n19<br/>dead end"]
        n11 ==> n23 ==> n32 ==> n14(["n14<br/>TARGET, reachable:<br/>the answer"])
        n11 --> n8 --> n24 --> n39["n39<br/>dead end"]
    end
    subgraph DC["distractor component: not queried"]
        direction LR
        n16(["n16<br/>distractor source"]) --> n22 --> n26 --> n21["n21<br/>dead end"]
        n16 --> n2 --> n28 --> n38["n38<br/>dead end"]
        n16 --> n1 --> n4 --> n25(["n25<br/>TARGET, not reachable<br/>from n11"])
    end
    classDef source fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#000
    classDef target fill:#fde68a,stroke:#b45309,stroke-width:3px,color:#000
    classDef dead fill:#e5e7eb,stroke:#6b7280,color:#000
    class n11,n16 source
    class n14,n25 target
    class n19,n39,n21,n38 dead
```

- **Yellow:** the two nodes listed after `T:`.
- **Thick arrows:** the path from the queried source to its target, which is the `path` answer
  `n23 n32 n14`.
- **Branch order:** each source's branches are drawn top to bottom in the order in which the
  source's edges appear in the list (the canonical order, §4). The `frontier`, `dfs` and
  `dfs_sep` answers follow this order: `dfs` tries `n7` first, backtracks, then finds the
  target through `n23`.

**Guarantees, verified by the checker on every sample:**
- **No cycles and no merges.** No node has two incoming edges, and no node is shared between
  components.
- **Every queried source reaches exactly one target,** and every target is reached from exactly
  one source.
- **Every branch has the same length d,** and no branch has a fork after the source.
- **Every target has an incoming path.** A target can't be identified without following the
  graph.
- **Every sample has at least 2 targets,** exactly T in `fixed` mode (§3). Components without a
  target (padding) are allowed; all their branches end at dead ends.

## 2. Quick start

Everything runs from the repository root.

```bash
# Look at a few samples of a configuration (any field can be overridden with JSON values)
python -m looped_lm.dataset_generation.cli show --config looped_lm/dataset_generation/configs/train.json \
    --override depth=3 branching=3 total_edges=60 answer_format='"dfs"' --num 2

# Length statistics of the training stream, in batches of 64 as training makes them (with the
# padding fraction per batch), and of every evaluation set
python -m looped_lm.dataset_generation.cli stats --config looped_lm/dataset_generation/configs/train.json --batch-size 64
python -m looped_lm.dataset_generation.cli stats --suite looped_lm/dataset_generation/configs/eval_suite.json

# Shortcut audit of every evaluation set (per grid cell, with its number of targets, and pooled)
python -m looped_lm.dataset_generation.cli audit --suite looped_lm/dataset_generation/configs/eval_suite.json

# Write the evaluation sets (vocabulary included) to looped_lm/data/eval_suite/ and validate
# every written sample
python -m looped_lm.dataset_generation.cli write --suite looped_lm/dataset_generation/configs/eval_suite.json --check
```

In training code:

```python
from torch.utils.data import DataLoader
from looped_lm.dataset_generation import TaskConfig, TrainStream, StoredDataset, collate

cfg = TaskConfig.load("looped_lm/dataset_generation/configs/train.json")
train = DataLoader(TrainStream(cfg, seed=0, batch_size=64), batch_size=None, num_workers=4)
for batch in train:
    tokens, mask = batch["tokens"], batch["loss_mask"]   # [B, L] each
    # logits = model(tokens[:, :-1]); loss on mask[:, 1:] against tokens[:, 1:]
    ...

grid_cell = StoredDataset("looped_lm/data/eval_suite/grid/d16_b4")
eval_loader = DataLoader(grid_cell, batch_size=64, collate_fn=collate)
```

`TrainStream(..., stream=k)` draws from another stream of the same (config, seed): streams never
share samples (the looped_lm curriculum gives each stage its own).

`write` writes to `looped_lm/data/<suite file name>` unless `--out` says otherwise. Every `data/`
directory is ignored by git, so generated sets stay out of the repository.

## 3. How a sample is built

`generate.make_sample(config, seed, index, split, stream)` works in five steps.

**1. Components.** A component is a source with b non-branching paths (branches) of d edges
each. Every component has at most one target. There are two modes, set by `targets_mode`; the
shipped configs use `fixed`.

**`targets_mode: "fixed"`** (§4 explains why):
- **Queried components:** `num_queries` of them. Each draws its own d and b from `depth` and
  `branching`. One branch, chosen at random, ends at a target; the other b − 1 end at dead ends.
- **Distractors:** T − `num_queries` of them, with T drawn from `num_targets`. Their d and b
  come from `distractor_depth` / `distractor_branching`, which default to the query
  distributions, so queried and distractor components are drawn identically. Each has exactly
  one target.
- **The edge count** E comes from `total_edges`:
  - **in the training stream, one E per batch,** drawn by the batch's own generator and shared
    by all its samples (§11);
  - **in map-style sets** (evaluation sets, `show`, `stats` without `--batch-size`, `audit`), E is
    the sample's own draw.
- **Trimming,** if the queried components and the distractors need more than E edges (or more
  than `trim_edges`, when set): one dead-end branch is removed from a randomly chosen distractor
  with b > 1, again and again, until they fit. A queried component is never trimmed, a depth is
  never changed, and no distractor goes below one branch. If even single-chain distractors don't
  fit, E is raised to that minimum in map-style sets; the training stream refuses such configs
  (§11).
- **Padding:** target-less components of distractor shapes fill the remaining edges while they
  fit (until 16 consecutive draws don't); a last **filler** takes the exact remainder r, with a
  shape d′ × b′ = r as close to the distractor distributions as possible (a chain is the
  fallback). Padding and filler carry no target, so every sample has **exactly T targets** and
  exactly E edges.
- **Separate generators.** Shapes, trimming, padding, names, edge order and the query/target
  permutations each use their own generator, derived from the sample's seed. Changing a later
  step leaves the earlier ones untouched: the queried shapes and the query order don't depend on
  E, and the companion pairs (§12) share their queried component.

**`targets_mode: "per_component"`** (the original mode, the default of `TaskConfig`, kept so that
old configs reproduce exactly the same samples):
- queried components as above, plus `num_distractors` distractors with a target each;
- padding components up to E **each carry a target too**, and only the filler has none; so the
  number of targets grows with E (in a grid cell, T = floor(E / (d·b)));
- no trimming: if the components need more than E edges, E is raised.

**2. Node names.** The names are drawn without replacement from the first `pool_size` names of
the vocabulary, at random for every sample. A name means nothing across samples, so the model
can't memorize roles. `TaskConfig` checks at construction that the worst-case node count of the
configuration fits in the pool (number of nodes = edges + components). The generator asserts it
again per sample.

**3. Edges.** Every branch contributes its d edges, the first from the source. `edge_order` sets
the order:
- **`random`** (default): all edges are shuffled.
- **`reverse`:** within each branch, every edge appears *after* its successor (the target end
  first). This allows composition while reading: by the time `s > a` is read, the rest of the
  path from `a` is already known.
- **`forward`:** within each branch, every edge appears before its successor.

For `reverse` and `forward`, the branches are interleaved by a uniformly random merge, which
keeps each branch's internal order. Components are therefore never written as contiguous blocks.

**4. Canonical branch order.** The branches of a source are ordered by where their **first
edge** (from the source) appears in the edge list. The `frontier` and `dfs` formats use this
order, so the model can determine it from the input.

**5. Targets and queries.**
- **The target list** holds the target of every component that has one (T in fixed mode), shuffled.
- **The queries** come in a random order, independent of the components' positions in the edge
  list, and each asks about a different source.

## 4. Component shapes and trimming

In `fixed` mode, queried and distractor components are drawn from the same shape distribution,
and only distractors are trimmed when the edge budget is short.

**Why only distractors.** A question's difficulty is set by the queried component's d and b. Those
are drawn before the edge count and never changed, so the difficulty of a question never depends
on the edge count E: a batch with few edges asks the same questions as one with many, and the
correlation between E and the queried d, b, d·b is zero (a test checks it on 12,000 samples). When
the budget is short, the distractors pay for it, one dead-end branch at a time.

**Why trimmed distractors are not a shortcut.** Branching occurs only at roots, so identifying a
component's shape requires tracing back to its root, which already reveals whether it is the
queried source. A model that finds "the target whose component has b branches" has done the
backward search of §5. The audit's `branching_root` heuristic measures exactly this, and is
reported but not counted as a shortcut.

**How often trimming happens** (share of samples with a trimmed distractor, and share of
distractors trimmed):

| set | samples trimmed | distractors trimmed | note |
|---|---:|---:|---|
| `configs/train.json`, edges 192–512 | 0.017% | ≈ 0 | untrimmed samples need 96 edges on average, 182 at the 99th percentile |
| same, edges 224–512 | 0.0006% | ≈ 0 | |
| same, edges 256–512 | < 0.0001% | 0 | |
| grid cells with d·b ≤ 64 (26 of 32) | 0 | 0 | 8 × d·b ≤ 512 |
| `grid/d12_b8`, `d16_b8`, `d24_b4`, `d24_b8`, `d32_b4`, `d32_b8` | 100% | 84–100% | d and b fixed, so every sample needs 8 × d·b > 512 edges |
| `mixed/q4_in_distribution`, `mixed/q4_deep` | 0 | 0 | 8 × 32 = 256 and 8 × 64 = 512 fit exactly |
| `diag/*` (512 edges) | 0, except `b8_t9` and `b8_t12`: 100% | 66% and 95% in those two | §12 |
| `configs/train_term.json`, edges 216–512 (terminal edges) | 0.1% | ≈ 0 | as train.json |
| grid cells with terminal edges | 0 in 23 cells, 100% in 9 | | the six above plus `d8_b8`, `d16_b4`, `d32_b2`: 8 × (d + 1)·b > 512 (§15) |

In the six always-trimmed grid cells, the untrimmed subset of the audit is empty. The **companion
pairs** (§12) compare trimmed and untrimmed distractors at the same length instead.

## 5. Backward search and the number of targets

Every node has in-degree ≤ 1, so from a target the graph is a single chain back to its source. A
model can therefore answer a query **backwards**: trace every target back to its root (d steps
each, T × d in all) and pick the target whose root is the queried source. Its cost grows with
the number of targets T, not with the branching b. **Forward** search from the queried source
explores its b branches (b × d steps) and is indifferent to T.

So b measures how many alternatives a model must consider only while T ≥ b. With fewer targets
than branches, backward search is cheaper and b no longer measures plurality.

- **In `per_component` mode** the grid cells had T = floor(E / (d·b)) targets: 2 at d32_b8, where
  b = 8 then meant nothing, and 512 at d1_b1, with sequences longer than any training sample.
- **In `fixed` mode** every grid cell has T = 8, so T ≥ b for every b ≤ 8, chance is 1/8 in
  every cell, and every cell has exactly 1,551 tokens. `TaskConfig` warns when `num_targets`
  can be smaller than the configuration's maximum branching.

**The T-versus-b diagnostic** (`diag/bB_tT` in the suite, §12) separates the two strategies: at
d = 8 and one query, b ∈ {1, 2, 4, 8} is crossed with T ∈ {6, 9, 12}, without the cells where
T < b. **A model that searches forward should get worse with b and be indifferent to T; one that
searches backward, the opposite.** Distractor trimming in these cells changes neither cost:
forward search never enters a distractor, and backward search walks each target's chain of d
edges whatever its root's branching.

`depth_match` (does the target's chain have the query's d?) and `branching_root` (does the
target's root branch?) are backward-search heuristics: they need a trace from every target to
its root. The audit reports them and doesn't count them as shortcuts (§14).

## 6. Tokens and layout

Vocabulary (`vocab.json`, the same for every set): 11 special tokens, then the node names
`n0` … `n2047`, 2059 tokens in total. Sets with terminal edges (below) use the same vocabulary
with two tokens appended, 2061 in all (`TERM_VOCAB`); every other id is unchanged, and sets
without terminal edges keep the 2059-token vocabulary and its fingerprint. Sets with absorbing
terminal edges (below) append the stride tokens `>1` … `>8`, 2069 in all (`STRIDE_VOCAB`), and
`TERM_VOCAB` keeps its fingerprint too.

| id | token | use |
|---:|---|---|
| 0 | `<pad>` | padding (collate) |
| 1 | `<bos>` | start of sample |
| 2 | `<eos>` | after the last answer |
| 3 | `>` | edge: `src > dst` (arrow syntax); between the nodes of a branch (dfs_sep) |
| 4 | `T:` | starts the target list |
| 5 | `Q:` | starts a query |
| 6 | `?` | ends the query prompt; the answer follows (arrow syntax) |
| 7, 8 | `[`, `]` | frontier levels |
| 9 | `<bt>` | backtrack marker (dfs) |
| 10 | `;` | query separator: after every answer except the last; in pair syntax also ends each edge |
| 11 … 2058 | `n0` … `n2047` | node names |
| 2059, 2060 | `⊥`, `★` | terminal edges only: the successor of a dead end, of a target |
| 2061 … 2068 | `>1` … `>8` | strided dfs_term answers only: the next node is k hops ahead (§7) |

Layout with `targets_position="after"` (the default):

```
<bos> s1 > d1 s2 > d2 ... T: t1 t2 ... Q: x ? <answer> ; Q: y ? <answer> ; ... Q: z ? <answer> <eos>
```

With `targets_position="before"`, the `T: …` block comes right after `<bos>`.

**Pair syntax** (`syntax="pair"`; the default is `"arrow"`, above): edges are written `s d ;` and
query prompts `Q: x`, with the answer right after the queried name:

```
<bos> s1 d1 ; s2 d2 ; ... T: t1 t2 ... Q: x <answer> ; Q: y <answer> ; ... Q: z <answer> <eos>
```

Why: in arrow syntax one lookup (edge `x > t`, prompt `Q: x ?`) needs a three-part circuit: the
key at t must encode the token two positions back, and the predicting position (`?`) must first
fetch x from its predecessor before matching. In pair syntax the answer's predicting position
is x itself, and the destination of the edge `x t` has x as its predecessor: the classic
two-part induction circuit (`… A B … A` → B). With deeper graphs a node that is both a
destination and a source appears before `;` in one edge and before its successor in another;
telling the two apart is part of the chase. Pair syntax needs `targets_position="after"`
(a target list followed by pairs would have no boundary). Same samples otherwise: the same
graph, edge order, targets and queries as arrow syntax, and the same number of tokens per edge;
each prompt is one token shorter.

**Terminal edges** (`terminal_edges=true`; off by default, and then absent from the saved config,
so existing configs, samples and sets are unchanged). Every branch end of every component
(queried, distractor, padding, filler) gets one more edge: `x > ⊥` for a dead end, `t > ★` for a
target. Every leaf of the graph then has exactly one outgoing edge, so that "this node has no
successor" becomes "this node's successor is `⊥`", a lookup like any other (the reason for the
option: looped_lm/README.md §6, "Terminal edges").
- **Ordinary edges:** shuffled with the others in random order; in forward and reverse order a
  terminal edge is the last edge of its branch. They count toward the edge count, so a branch
  costs d + 1 edges and a component (d + 1)·b. The worst-case check (`check_batch_edges`)
  counts them: `configs/train.json` needs 216 edges with them (4 queries × 36 + 8 single-chain
  distractors × 9), so `configs/train_term.json` (train.json with terminal edges) draws 216–512.
- **Unchanged:** d (edges from the source to the branch end, the terminal edge excluded), b,
  the target list and the queries.
- **A remainder of 1 edge:** no component has fewer than 2 edges, so padding never takes a
  component that would leave exactly 1 edge, and when the required components alone leave 1, the
  filler is an isolated node with its terminal edge, `x > ⊥` (not a source: never queried, no
  target). With padding avoiding it, this never happened in 2,000 samples of train_term.json.

**Absorbing terminal edges** (`absorbing_terminals=true`, needs terminal edges; off by default
and then absent from the saved config). Each sample gets exactly one `⊥ > ⊥` and one `★ > ★`,
shuffled with the other edges (in forward and reverse order, placed like a branch of their own)
and counted in the edge count: the components get the count minus 2, and the worst case
(`max_required_edges`) adds 2. A walk along a branch past its end then stays on the branch's
terminal, which is what a stride overshooting the end needs (§7). The sets use `STRIDE_VOCAB`.
The rest of the graph is drawn as without them.

## 7. Answer formats

Throughout, `b_1 … b_b` are the source's branches in canonical order, and `b_k[l]` is the node
at level l of branch k (level 1 = first node after the source; level d = the end of the branch).

| format | answer | length |
|---|---|---|
| `direct` | `t` | 1 |
| `copy` | `x`, the queried name itself (a pipeline check, not a task) | 1 |
| `path` | the target branch's nodes, levels 1 … d (the last is `t`) | d |
| `frontier` | for each level l = 1 … d: `[ b_1[l] … b_b[l] ]`; then `t` | d·(b + 2) + 1 |
| `dfs` | branches in canonical order. A dead-end branch is written out in full (levels 1 … d), then `<bt>`. The target branch is written out (its last node is `t`), and the answer stops there. | k·(d + 1) + d, where k = dead-end branches before the target branch |
| `dfs_sep` | `dfs` with the nodes of a branch joined by `>`: `b_1[1] > … > b_1[d] <bt> … > t` (arrow syntax only) | k·2d + 2d − 1 |
| `dfs_term` | `dfs_sep` with each branch closed by its terminal edge: `b_1[1] > … > b_1[d] > ⊥ <bt> … > t > ★` (needs terminal edges; arrow syntax only) | k·(2d + 2) + 2d + 1 |

**Frontier.** Every hop is written out explicitly. The last bracket holds the target and the
b − 1 dead ends, so the final token is a pure selection among the last bracket. Nodes keep their
branch's rank at every level.

**DFS.** Branches after the target branch are never visited. With the target branch first, the
dfs answer is the same as the path answer.

**dfs_sep.** Each successor is predicted right after a (node, `>`) pair, the pattern of an edge
`x > t`, so it is found by the lookup of a query (§6). The `>` tokens have role 3 (bracket) and
are in the loss: writing `>` instead of `<bt>` or the end token says the node has a successor.

**dfs_term.** Every node of the answer is followed by `>`, since every node now has an outgoing
edge, and the token after it is that edge's destination: the next node, `⊥` or `★`, each a
lookup. `<bt>` follows `⊥` and the end token follows `★`, both fixed by the token copied before.
`⊥` and `★` have role 6 (terminal); the final answer (role 1, its predicting position in
`pred_pos`) is still the target t, three tokens before the end.

**Strides** (`stride_mix`, dfs_term with absorbing terminal edges). After a branch's first node,
each step is drawn from `stride_mix`, `{step: probability}` over `>` and `>1` … `>8`: `>k x`
writes x, the node k hops ahead of the node written before, or the branch's terminal once the
walk reaches it, exactly at hop k or earlier with the last hops on the absorbing edge. With d = 4
and stride 2 the target branch is `c1 >2 h3 >2 ★`; with d = 3, `c1 >2 h3 >2 ★` as well, the second
step through `★ > ★`. `>` keeps its role (3) and its loss; `>1` means one hop like `>` but is a
token of its own (a control for the token at the lookup position). The stride tokens `>1` … `>8`
are given, not predicted: role 7 (stride), no loss, not part of exact match. Branch starts,
`<bt>` and the end token are unchanged. The final answer is t when it is written, and `★` when a
stride skips it. The steps are drawn with a generator of their own (`generate.stride_rng`), so
configs that differ only in `stride_mix` have the same graphs and queries sample for sample, and
`{">": 1}` with absorbing edges gives the plain dfs_term answers. The length bound is dfs_term's
(a strided step is two tokens, as a plain one).

After every answer, the model must produce `;`, or `<eos>` after the last query. That token is
in the loss, so the model learns to signal that an answer is complete (variable length in
`path`, `frontier`, `dfs`, `dfs_sep` and `dfs_term`).

## 8. What a sample contains

`make_sample` returns a `Sample`. `StoredSet.get(i)` returns a dict with the same fields, and
the datasets return them as tensors.

| field | shape / type | meaning |
|---|---|---|
| `tokens` | int [L] | token ids |
| `loss_mask` | bool [L] | true on answer tokens (including intermediate nodes, brackets and `<bt>`) and on the `;` / `<eos>` ending each answer; false on `<bos>`, edges, the target list and query prompts (`Q: x ?`) |
| `query_index` | int [L] | the token's query (from its `Q:` to its end token), −1 elsewhere |
| `depth`, `branching` | int [L] | d and b of the token's query, 0 elsewhere |
| `role` | int [L] | 0 other, 1 final answer, 2 intermediate node, 3 bracket, 4 backtrack marker, 5 end (`;` / `<eos>` after an answer), 6 terminal (`⊥` / `★` in dfs_term) |
| `pred_pos` | int [L] | at a final answer: the position whose output predicts it (its position − 1); −1 elsewhere |
| `queries` | list of dicts | per query, in query order: `source`, `target`, `path` (levels 1 … d, ending at the target), `depth`, `branching`, `branch_order` (first node of each branch, canonical order), `prompt_pos` (position of `Q:`), `answer_start`, `answer_end` (position of the end token; the answer is `tokens[answer_start:answer_end]`) |
| `num_edges`, `num_components`, `num_targets` | int | sample-level counts |
| `trimmed` | bool | some distractor lost branches to fit the edge budget (`fixed` mode, §4) |
| `branches_removed` | int | dead-end branches removed from the distractors |
| `distractors` | list of dicts | per unqueried component with a target, in generation order: `depth`, `drawn_branching`, `branching` (after trimming). In `per_component` mode the target-carrying padding components are included, untrimmed. `None` for sets written before format version 3 |

`role`, `depth`, `branching` and `query_index` let you compute metrics per role (e.g. final-answer
accuracy, or intermediate-step accuracy) and per (d, b) within mixed batches. Every node token
in an answer that isn't the final one has role "intermediate", including the dead ends in
frontier and dfs.

**Next-token convention:** the logits at position t − 1 predict token t. To score final answers,
compare the argmax at `pred_pos[t]` with `tokens[t]` wherever `role == 1`.

## 9. Configuration reference

`TaskConfig` (in `config.py`) is a dataclass, read from and written to JSON. Its fields:

| field | default | sampled | meaning |
|---|---|---|---|
| `name` | `"default"` | | label (set names in suites) |
| `depth` | 4 | per query | d: edges from the source to the end of each branch (d − 1 intermediate nodes) |
| `branching` | 2 | per query | b: branches leaving the source |
| `targets_mode` | `"per_component"` | | `fixed`: T targets per sample, distractors trimmed when short of edges, target-less padding (§3, §4). `per_component`: the original mode, every padding component with a target. The shipped configs use `fixed` |
| `num_queries` | 1 | per sample | queried sources |
| `num_targets` | `null` | per sample | `fixed` only, required: T, the targets per sample (queried + distractors); T ≥ `num_queries` + 1 |
| `num_distractors` | `null` (= 1) | per sample | `per_component` only: unqueried components with a target, before padding. An error in `fixed` mode |
| `distractor_depth` | `null` | per distractor | `null`: same as `depth` |
| `distractor_branching` | `null` | per distractor | `null`: same as `branching` |
| `total_edges` | `null` | per sample; per batch in `TrainStream` | `null`: no padding (and no trimming). Otherwise the edge count to reach with padding components; the larger of this and what the sample needs (in `fixed` mode: with distractors trimmed to chains). `TrainStream` requires it, with a minimum that fits the worst case (§11). |
| `trim_edges` | `null` | | `fixed` only: the budget the distractors are trimmed to, if smaller than the edge count; the rest is padding. Used by the companion sets B (§12) |
| `edge_order` | `"random"` | | `random`, `reverse` or `forward` (§3) |
| `targets_position` | `"after"` | | `after` or `before` the edges |
| `answer_format` | `"direct"` | | `direct`, `path`, `frontier`, `dfs`, `dfs_sep`, `dfs_term` (needs `terminal_edges`) or `copy` (§7) |
| `syntax` | `"arrow"` | | `arrow` (`s > d`, `Q: x ?`) or `pair` (`s d ;`, `Q: x`; needs `targets_position="after"`) (§6) |
| `pool_size` | 2048 | | names are drawn from `n0 … n{pool_size−1}` |
| `terminal_edges` | `false` | | every branch end gets an edge to `⊥` (dead end) or `★` (target), counted in the edge count (§6); left out of the saved config when false |
| `absorbing_terminals` | `false` | | needs `terminal_edges`: one `⊥ > ⊥` and one `★ > ★` per sample, counted in the edge count; the sets use `STRIDE_VOCAB` (§6); left out when false |
| `stride_mix` | `null` | per step | needs `absorbing_terminals`; used by `dfs_term` (ignored by the other formats): `{step: probability}` over `">"`, `">1"` … `">8"` (§7); left out when null |
| `uniform_shape` | `false` | | `fixed` only: one (d, b) per sample, drawn from `depth` and `branching`, for every component (queried, distractors, padding; the filler takes the remainder, without a target). Every target is then d hops from its root, so `depth_match` and `branching_root` are at chance by construction (§15). Needs `distractor_depth` and `distractor_branching` unset, no `trim_edges`, and `total_edges` at least the untrimmed worst case (nothing is trimmed). Used by the depth-extrapolation experiment (`looped_lm/extrap`); left out when false |
| `target_self_loops` | `false` | | `fixed` only, one `num_targets` value, no `terminal_edges`: one edge `t > t` on every target, so a walk past a target stays on it. Each is a one-edge sequence placed like the absorbing edges (anywhere with `random` order; interleaved among the branches with `forward` / `reverse`), counted in the edge count (padding gets `num_targets` edges fewer). The audit adds `self_loop` and `loop_proximity` (§14). Used by `looped_lm/extrap`; left out when false |

**Distributions** (`Dist`), for every field marked "sampled":
- `4`: always 4;
- `[1, 2, 4]`: uniform over the list;
- `{"range": [1, 8]}`: uniform over 1 … 8 inclusive;
- `{"values": [1, 2, 4], "probs": [0.5, 0.25, 0.25]}`: explicit probabilities.

**Validation** at construction raises `ValueError` when:
- a field has an unknown value;
- d, b or the number of queries is < 1;
- `per_component`: `num_queries + num_distractors` < 2 (at least two targets);
- `fixed`: `num_targets` missing, `num_targets` < `num_queries` + 1 in some sample,
  `num_distractors` set, or `trim_edges` without `total_edges`, above its minimum or below the
  worst case;
- `num_targets` or `trim_edges` given in `per_component` mode;
- `pool_size` exceeds the vocabulary;
- the worst-case node count exceeds `pool_size`.

It **warns** (Python `UserWarning`) when `num_targets` can be smaller than the largest branching:
backward search is then cheaper than forward search (§5).

`TaskConfig.check_batch_edges()` is the extra check of the training stream (§11); `TrainStream`
calls it at construction.

## 10. Determinism and seeds

A sample's random generator is seeded with `SeedSequence([split, seed, stream, index])`:

- **`split`** is `train` (0), `eval` (1) or `debug` (2):
  - the training stream always uses `train`;
  - written evaluation sets use `eval`;
  - `show`, `stats` and `audit` use `debug`.

  **The same seed number therefore gives unrelated samples in different splits,** so
  evaluation sets never replay the training stream. Duplicates between splits are not removed,
  but with random names over 2048 nodes, an exact duplicate is astronomically unlikely.
- **`stream`** separates the sets of a suite. Each set uses the CRC32 of its name, e.g.
  `grid/d8_b4`.
- **`index`** is the sample's number within the stream.

**In `fixed` mode** the sample's `SeedSequence` is split (`spawn`) into six independent
generators: shapes (queried and distractor d and b, T, the edge count), trimming (and each
distractor's target branch), padding, names, edge order, and the target-list and query
permutations. A step that changes (a different E, trimming or not) leaves the others' draws
unchanged. `per_component` mode keeps its single generator, so it reproduces the samples of the
code before `fixed` mode bit for bit (a test checks this against stored fingerprints).

**Batches** have their own generator, `SeedSequence([1000 + split, seed, stream, batch])`, used
only to draw the batch's edge count. The 1000 keeps it apart from every sample's generator.

`make_sample` is a pure function of these arguments and the config, and `make_batch` of
(config, seed, batch index, batch size, split, stream). Nothing depends on global
state, on the number of DataLoader workers, or on iteration order.

**Training must draw names from the full pool.** If training used a smaller pool than
evaluation, the unused names' embeddings would never be trained, and the evaluation would
measure that rather than reasoning. `TrainStream` therefore refuses a config with
`pool_size != 2048` unless `allow_small_pool=True`, which is meant for debugging only.

## 11. PyTorch access

**`TrainStream(config, seed=0, batch_size=None, start=0, rank=0, world_size=1)`** is an
`IterableDataset` that generates the infinite training stream on the fly (split `train`).
- With `batch_size=None`, it yields samples `start, start + 1, …`.
- With `batch_size=B`, it yields collated batches; batch j holds samples j·B … j·B + B − 1.
- **One edge count per batch.** Batch j's edge count E_j is drawn from `total_edges` by the
  batch's own generator (seeded from the seed and j, §10), and every sample of the batch is padded
  to it. All the other draws (depths, branchings, queries, names, orders) are the sample's own,
  from (seed, sample index). Without `batch_size`, every sample is a batch of one.
  - **Why:** with an edge count per sample, the samples of a batch have very different lengths.
    With `configs/train.json` and B = 64, the mean padding is 30.6% of the batch with
    per-sample counts and 1.1% with one count per batch. The rest comes from the target list and
    the answers, whose lengths still vary; `collate` pads it.
  - **E_j is independent of the samples' depths and branchings,** otherwise sequence length
    would be a cue for difficulty. So nothing is resampled or rejected. Instead, the config must
    guarantee that every E in the range fits every sample. `TaskConfig.max_required_edges()`
    is the worst case:
    - `fixed`: the queried components at maximum size plus all distractors as single chains of
      maximum depth (trimming handles everything above that): max over the draws of q × max(d·b)
      + (T − q) × max(distractor d);
    - `per_component`: `num_queries.max` × max(d·b) + `num_distractors.max` × max(d·b of
      distractors).

    `TrainStream` checks `total_edges.min` against it at construction
    (`TaskConfig.check_batch_edges`) and fails with the numbers otherwise; it also refuses
    `total_edges: null`.
  - **`configs/train.json`** (T from 5 to 12, up to 4 queries, d ≤ 8, b ≤ 4): 4 queries × 32 + 8
    chains × 8 = **192**, its minimum edge count. Untrimmed, a sample needs at most 12 × 32 = 384
    edges, 96 on average; trimming is rare (§4).
- Use it with `DataLoader(stream, batch_size=None, num_workers=W)`:
  - worker w makes items w, w + W, w + 2W, …;
  - the DataLoader returns workers' items in turn;
  - so the order is 0, 1, 2, … whatever W is.
- **Batch inside the stream (`batch_size=B`), not in the DataLoader.** A DataLoader with
  `batch_size` set would build each batch from one worker's samples, and the batch composition
  would then depend on W.
- **Several ranks:** rank r of R takes items r, r + R, … of the global stream, i.e. batches
  r, r + R, … with `batch_size`, so the ranks together see the same global batch sequence.
- **Generation speed:** about 1.1 ms per sample of `configs/train.json` per process (about 900
  samples/s), so a few workers keep up with a small model.

**`GeneratedDataset(config, size, seed, split="eval", stream=0, offset=0)`** is a map-style
dataset. Item i is sample offset + i, generated on access.

**`StoredDataset(path)`** is map-style access to a set written by the CLI.

**`collate(items)`** right-pads with `<pad>` to the longest sample in the batch. The padding
values are: `loss_mask` false, `query_index` −1, `pred_pos` −1, `role` 0, `depth` and
`branching` 0. It returns `[B, L]` tensors plus:
- `length` [B];
- `index` [B], the sample indices;
- `queries`, a list per sample of its query dicts;
- `trimmed` [B] (bool) and `branches_removed` [B];
- `distractors`, a list per sample of its distractor dicts.

## 12. Evaluation suites and files on disk

**`configs/eval_suite_term.json`** is the same suite with terminal edges: `terminal_edges` in
the base, and its `cfg/train`, `cfg/train_d1` … `_d8` sets drawn from `configs/train_term.json`
(no lookup sets). It writes to `looped_lm/data/eval_suite_term` (direct) and, with
`--answer_format dfs_term`, `eval_suite_term_dfs_term`. Its sets record `TERM_VOCAB`.

**`configs/eval_suite_stride.json`** (written without `--answer_format`, to
`looped_lm/data/eval_suite_stride`) holds the stride families of `configs/train_stride2_b1.json`
(train_term.json with branching 1 for queries and distractors, absorbing terminal edges, dfs_term,
and `stride_mix` `{">": 0.25, ">1": 0.25, ">2": 0.5}`), 1,000 samples each, at depths 1 … 8:
`stride1/dD` (`{">": 1}`), `stride1tok/dD` (`{">1": 1}`) and `stride2/dD` (`{">2": 1}`). It uses
the suite section `variants` (below): the three families of a depth share their seed stream, so
sample i has the same graph and queries in all three, and only the steps differ. Its sets record
`STRIDE_VOCAB`.

A suite JSON describes every fixed set, as in `configs/eval_suite.json`:

```json
{
 "seed": 1,
 "base": {"targets_mode": "fixed", "num_targets": 8, "edge_order": "random",
          "targets_position": "after", "answer_format": "direct", "pool_size": 2048},
 "grid": {"depths": [1, 2, 4, 8, 12, 16, 24, 32], "branchings": [1, 2, 4, 8],
          "num_samples": 1000, "total_edges": 512},
 "companions": {"num_samples": 200, "cells": "trimmed"},
 "diag": {"depth": 8, "branchings": [1, 2, 4, 8], "num_targets": [6, 9, 12],
          "num_samples": 1000, "total_edges": null},
 "mixed": [{"name": "q4_in_distribution", "num_samples": 2000,
            "overrides": {"depth": {"range": [1, 8]}, "branching": {"range": [1, 4]},
                          "num_queries": 4, "total_edges": 256}},
           {"name": "q4_deep", "num_samples": 2000,
            "overrides": {"depth": {"range": [9, 16]}, "branching": {"range": [1, 4]},
                          "num_queries": 4, "total_edges": 512}}],
 "configs": [{"name": "lookup_q16", "config": "diag_lookup_q16.json", "num_samples": 1000},
             {"name": "lookup_long", "config": "diag_lookup_long.json", "num_samples": 1000}],
 "readable_samples": 5
}
```

Token lengths below are with the `direct` format; the other formats add their answers.

**Grid cells (`grid/d{d}_b{b}`), 32 sets of 1,000:**
- `base` and the grid's `overrides`, with one query per sample, d and b fixed, and distractors
  of the same shape (the `distractor_*` fields are reset).
- **T = 8 and 512 edges in every cell,** so chance is 1/8 everywhere and every sample has
  exactly 1,551 tokens, within the training lengths. (`total_edges: null` would take the
  smallest count that fits every cell.)
- **Six cells always trim** (d12_b8, d16_b8, d24_b4, d24_b8, d32_b4, d32_b8): 8 × d·b > 512, so
  their distractors lose branches in every sample (§4). In the other 26 cells, nothing is
  trimmed and the rest of the 512 edges is target-less padding.

**Companion pairs (`companion/d{d}_b{b}_A` and `_B`), 200 samples each,** for the grid cells that
trim (`"cells": "trimmed"`, or a list of `[d, b]`). Both sets of a pair have the edge count that
fits every component untrimmed, 8 × d·b, T = 8 and one query:
- **A ("untrimmed"):** distractors at their drawn shapes, no trimming, no padding;
- **B ("trimmed_matched"):** distractors trimmed exactly as in the 512-edge grid cell
  (`trim_edges: 512`, the same procedure), the freed edges filled with target-less padding up to
  the same edge count as A.

A and B share their seed stream (the pair's name), and each generation step has its own
generator (§10), so **sample i of A and sample i of B have the same queried component, with the
same names, the same answer and token positions, and (in `random` edge order) the same edge
positions; they differ only in the distractors.** A test checks this. The pairs are longer than
any training sample:

| pair | edges | tokens (A and B) |
|---|---:|---:|
| d12_b8 | 768 | 2,319 |
| d24_b4 | 768 | 2,319 |
| d16_b8 | 1,024 | 3,087 |
| d32_b4 | 1,024 | 3,087 |
| d24_b8 | 1,536 | 4,623 |
| d32_b8 | 2,048 | not generated |

**d32_b8 has no pair; it was dropped.** Untrimmed, its 8 components need 8 × (1 + 256) = 2,056
node names, more than the 2,048 the pool holds. The other five pairs cover that corner of the
grid (d ≥ 12 with b = 8, and d ≥ 24 with b = 4). The suite skips the pair with a warning.

**T-versus-b diagnostic (`diag/b{b}_t{T}`), 11 sets of 1,000** (§5): d = 8, one query, every
branching in `branchings` crossed with every T in `num_targets`, without the cells where T < b
(here `b8_t6`). All cells have **512 edges**, like the grid, so their lengths match the grid's
and lie inside the training range:

| cell | b1_t6 | b1_t9 | b1_t12 | b2_t6 | b2_t9 | b2_t12 | b4_t6 | b4_t9 | b4_t12 | b8_t9 | b8_t12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tokens | 1,549 | 1,552 | 1,555 | 1,549 | 1,552 | 1,555 | 1,549 | 1,552 | 1,555 | 1,552 | 1,555 |
| samples trimmed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100% | 100% |
| distractors trimmed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 66% | 95% |

Only the b = 8 cells trim (T × 64 > 512); their distractors keep enough branches that
`branching_root` stays at chance. With `total_edges: null` the section would instead take the
smallest count that fits every cell, 8 × 8 + 11 chains × 8 = 152 (469–475 tokens, shorter than any
training sample, with up to 100% of distractors trimmed); 768 edges would avoid trimming
altogether but exceed the training lengths (2,317–2,323 tokens).

**Mixed sets (`mixed/<name>`):** `base` plus the set's `overrides`, here 4 queries and T = 8 (4
distractors). They never trim: 8 × 32 = 256 and 8 × 64 = 512 edges fit exactly. 798 and 1,566
tokens.

**Held-out sets of training configs (`cfg/<name>`):** each entry of `configs` names a TaskConfig
JSON (path relative to the suite file) and optional `overrides`; `base` does not apply. The set
has the training config's distribution, from the eval split, so it never contains a sample of
the training stream: a fixed measure of the training distribution. `cfg/lookup_q16` and
`cfg/lookup_long`: 1,000 samples each, 246 and 1,072 tokens on average; `cfg/train`: 2,000
samples of `train.json`, 1,085 tokens on average, 227–280 first queries per depth;
`cfg/train_d1`, `_d2`, `_d3`, `_d4`, `_d6`, `_d8`: 1,000 samples each of `train.json` with
the depth fixed (`overrides`), 1,064–1,085 tokens on average (the check sets of the depth
curriculum, looped_lm/README.md §2).

**Paired variants (`<variant>/d<d>`):** the section `variants` names a TaskConfig JSON
(`config`), `depths`, `num_samples`, optional common `overrides`, and `variants`, a map
`{name: overrides}`. Each (variant, depth) is a set: the config with the common overrides, then the
variant's, at that depth. **The variants of a depth share one seed stream** (`variants/d<d>`), so
when they differ only in what has a generator of its own (`stride_mix`), sample i is the same
graph with the same queries in every variant: the comparison between variants is paired.
`configs/eval_suite_stride.json` uses it (above); its sets have 1,129–1,158 tokens on average
and at most 1,574–1,630 (216–512 edges, as train_term.json; b1 answers of at most 2d + 1 tokens).

**Skipping sections:** `write`, `stats` and `audit` take `--skip companion/ diag/` (any name
prefixes) to leave sets out; `--only` selects instead (`write --only cfg/` writes only the
held-out sets, leaving the others on disk as they are).

**The answer format** belongs to the written sets: write one suite directory per format you
train with. `write --answer_format frontier` overrides the format of every set it writes and
puts them, unless `--out` says otherwise, in `looped_lm/data/<suite>_frontier/`. The graphs are
the same as in the direct sets: only the answers differ, so results compare sample for sample.
Without the option, a copy of the suite with another `"answer_format"` does the same.

**Layout written by `write --suite S [--out DIR]`** (DIR defaults to `looped_lm/data/<S without .json>`):

```
DIR/vocab.json          the shared vocabulary
DIR/suite.json          a copy of the suite
DIR/grid/d8_b4/         one directory per set:
    meta.json           config, split, seed, stream, sample count, vocabulary fingerprint, length
                        stats, share of trimmed samples
    samples.jsonl       the first few samples, readable (text, queries with names, answers)
    tokens.npy          uint16, all samples' tokens concatenated
    offsets.npy         int64 [N + 1]: sample i is tokens[offsets[i]:offsets[i+1]]
    num_edges.npy, num_components.npy, num_targets.npy        int32 [N]
    trimmed.npy (uint8 [N]), branches_removed.npy (int32 [N])
    d_offsets.npy       int64 [N + 1]: the distractors of sample i are d_offsets[i] ... d_offsets[i+1] - 1
    d_depth.npy, d_drawn_branching.npy, d_branching.npy       int16 [D]
    q_offsets.npy       int64 [N + 1]: the queries of sample i are q_offsets[i] ... q_offsets[i+1] - 1
    q_source.npy, q_target.npy                                uint16 [Q]
    q_depth.npy, q_branching.npy                              int16 [Q]
    q_prompt_pos.npy, q_answer_start.npy, q_answer_end.npy    int32 [Q]
    q_path.npy, q_path_offsets.npy                            path tokens of every query, flattened
    q_branch_order.npy, q_branch_order_offsets.npy            branch orders, flattened
```

- **The per-token metadata is not stored.** It follows from the tokens and the query positions,
  and `StoredSet.get` rebuilds it, so a stored sample is identical to the generated one (a test
  checks this).
- **Size:** the default suite (55 sets, 49,000 samples) takes 162 MB.
- **Loading:** arrays open with `mmap`.
- **Version checks:** `meta.json` records a format version (3) and a vocabulary fingerprint, and
  loading fails on a mismatch. Version 2 sets (before the trimming fields) are still readable:
  their samples read as untrimmed, with `distractors` `None`.

## 13. Command line

`python -m looped_lm.dataset_generation.cli <command>`. Every command that generates samples takes `--seed`
(default 0).

| command | what it does |
|---|---|
| `vocab OUT_DIR` | writes `OUT_DIR/vocab.json` |
| `show --config C [--override K=JSON …] [--num 3]` | prints readable samples and their queries |
| `stats (--config C \| --suite S [--only/--skip PREFIX …]) [--num 2000] [--batch-size B]` | tokens (mean, min, max), edges, targets, nodes and answer lengths per configuration, and the trimming shares: samples with a trimmed distractor, and distractors trimmed. With `--batch-size`, the samples come in batches as `TrainStream` makes them (one edge count per batch), and a last column gives the mean padding fraction per batch, 1 − Σ lengths / (B × longest) |
| `audit (--config C \| --suite S [--only/--skip PREFIX …]) [--num 2000]` | shortcut audit per configuration, on all samples and on the untrimmed ones, with the number of targets and the share of trimmed samples of each set; for a suite, also the grid cells pooled, and a closing table of the exclusion heuristics, one row per set (§14) |
| `write --suite S [--out DIR] [--num N] [--check] [--skip PREFIX …]` | writes every set of the suite, the vocabulary and the suite to DIR (default `looped_lm/data/<S without .json>`); `--num` overrides the sample counts; `--check` runs the checker on everything written (including the exact number of targets in `fixed` mode); `--skip companion/ diag/` leaves those sections out |
| `check DIR [--num N]` | runs the checker on every set under DIR (all samples, or the first N per set); exits with status 1 on any invalid sample |

`--override` takes JSON values, e.g. `depth='{"range": [2, 6]}'` or `answer_format='"path"'`.
`--only grid/d32` restricts a suite to the sets whose name starts with the prefix; `--skip`
leaves them out. Building a suite with a companion pair that doesn't fit the name pool prints a
warning (d32_b8, §12).

## 14. Validation: checker, audit, statistics

### Checker (`checker.py`)

The checker validates a sample from its **token ids alone**. It imports only the vocabulary,
never the generator or `formats.py`, so a generator bug can't hide itself. It:

1. **Parses** `<bos>`, the edges, the target list (before or after the edges), and the queries
   with their answers and end tokens. The syntax (arrow or pair) is read from the first edge,
   and every edge and prompt must follow it. Anything else is an error, e.g. tokens after `<eos>` other
   than padding, or a last query not ended by `<eos>`.
2. **Checks the graph structure:**
   - no self-loops and no duplicate edges;
   - no merges (in-degree ≤ 1) and no cycles (topological sort);
   - every component is a root whose branches all have the same depth (the component's d) and
     never branch: **branching occurs only at roots**;
   - at most one target per component; components without a target are allowed;
   - every target is the end of a path with one incoming edge, and is reached from exactly one
     source;
   - at least 2 targets, no duplicates in the list, and **exactly T** when given
     (`num_targets`; `check` and `write --check` pass each sample's own count and require it to
     be in the config's `num_targets`).
3. **Checks every query by its own graph search** (breadth-first from the source):
   - the source is a root;
   - exactly one target is reachable;
   - the path is rebuilt from parent pointers;
   - d = its length, b = the source's out-degree;
   - the canonical branch order is rebuilt from the edge positions;
   - the expected answer in the configured format is rebuilt and compared token by token.
4. **Checks the metadata** against what it derived, when given a full sample:
   - loss mask, query index, d, b, roles and predicting positions per token;
   - source, target, path, d, b, branch order and positions per query;
   - the distractors: their (depth, branching) must be exactly the shapes of the unqueried
     target-carrying components in the graph, with 1 ≤ branching ≤ drawn branching, and
     `branches_removed` and `trimmed` must agree with them.

   Optionally it also checks the edge order (each edge before or after its successor), the
   target-list position, and the edge count.
5. **Checks terminal edges**, when the sample has any (`terminal_edges=True` requires them,
   `False` forbids them). They are kept out of the graph of step 2:
   - exactly one terminal edge from every leaf (a node without a successor), and none from a
     node with a successor;
   - `★` iff the leaf is in the target list;
   - `⊥` and `★` only as edge destinations: never a source, in the target list or queried;
   - a node whose only edge is `x > ⊥` (the isolated filler) is allowed and is not a source;
   - in forward and reverse order, a terminal edge counts as the successor of its branch's
     last edge; `dfs_term` answers need terminal edges.
6. **Checks absorbing edges and strides.** A terminal token is the source of an edge only in
   `⊥ > ⊥` and `★ > ★`, each at most once, both or neither (`absorbing_terminals=True` requires
   them, `False` forbids them, and they need terminal edges); they are left out of the graph and
   of the edge-order check. In a dfs_term answer the step tokens are read from the answer, since
   they are drawn at random: each must be one of the allowed steps (`steps`, from the config's
   `stride_mix`; `>` alone by default), and each `>k x` must land k hops ahead, on the branch's
   node or its terminal, past the terminal only through its absorbing edge. The expected roles
   (stride tokens 7, the final answer on t or on `★`) and the loss mask (none on stride tokens)
   follow.
7. **Checks target self-loops.** An edge `x > x` between nodes only on a target, at most once
   each, on every target or none (`target_self_loops=True` requires them, `False` forbids them;
   never with terminal edges). They are left out of the graph and of the edge-order check.

`check_sample(sample, fmt, edge_order, targets_position, num_edges, num_targets, syntax,
terminal_edges, absorbing_terminals, steps, target_self_loops)` raises `CheckError` with the
first problem found.
`check` and `write --check` pass the config's options.

### Audit (`audit.py`)

The audit uses samples of the debug split. For each query, each heuristic picks one target
without following the graph from the source; ties are broken at random. Every heuristic sees
the same parsed tokens. Every heuristic is reported **on all samples and on the untrimmed
subset** (samples where no distractor was trimmed; the subset is empty in the six grid cells
that always trim, and equal to all samples where nothing trims).

| heuristic | picks | chance |
|---|---|---|
| `recent` | the target mentioned last in the graph description (edges and target list) | 1 / #targets |
| `first_listed` | the first target of the list | 1 / #targets |
| `in_degree` | the target with the most incoming edges | 1 / #targets |
| `depth_match` | a target whose path length (walked backwards to its source) equals the query's d; **backward search, not counted as a shortcut** | 1 / #targets |
| `branching_root` | a target whose root (walked backwards) has out-degree > 1; any target if none; **backward search, not counted as a shortcut** | 1 / #targets |
| `proximity` | the target whose incoming edge is nearest, in the edge list, to one of the source's edges; **queries with d ≥ 2 only** | 1 / #targets |
| `elimination` | a target not already answered by an earlier query of the sample | 1 / (#targets − earlier queries) |
| `random` | any target (calibration: must be at chance) | 1 / #targets |
| `not_nearest` | uniform among all targets except the one `proximity` picks; **queries with d ≥ 2 only** | 1 / #targets (ceiling 1 / (#targets − 1)) |
| `not_recent` | uniform among all targets except the one `recent` picks | 1 / #targets (ceiling 1 / (#targets − 1)) |
| `self_loop` | a target with a self-loop; any target if none (`target_self_loops` only) | 1 / #targets |
| `loop_proximity` | the target whose self-loop is nearest, in the edge list, to one of the source's edges (`target_self_loops` only) | 1 / #targets |

With `target_self_loops` the graph the heuristics walk leaves the self-loops out, and a
self-loop `t > t` is a mention of t for `recent`.

**`depth_match` and `branching_root` are backward search** (§5): each needs a trace from every
target to its root, which costs as much as answering backwards and already reveals which root
is the queried source. They are above chance wherever the components' depths differ
(`depth_match`) or where only some roots branch, e.g. when distractors are trimmed or chains
(`branching_root`). The audit reports them, marks them "backward search, not a shortcut", and
leaves them out of its count of flags.

**The exclusion heuristics** (`not_nearest`, `not_recent`) ask whether ruling out one candidate
helps, which matters most when there are few targets: with T targets, excluding one can raise
the accuracy from 1/T to at most 1/(T − 1), i.e. from 1/2 to 1 when T = 2.
- **Their accuracy is computed exactly,** not sampled: per query, 1/(T − 1) if the excluded
  target isn't the answer, else 0.
- **Chance is 1/T:** that's what they score when the excluded target is the answer as often as any
  other target, i.e. when the base heuristic is at chance. The **ceiling** 1/(T − 1) is reached
  when the excluded target is never the answer. The audit prints both.
- An exclusion heuristic is above chance exactly when its base heuristic is below chance; the
  exclusion turns that into the accuracy a model could gain.

**Why `proximity` excludes d = 1:** at d = 1 the target's incoming edge *is* an edge of the
source, so "nearest" means following the one edge, the base case of the task, not a shortcut.
With d = 1 included, `proximity` scores 0.18 against a chance of 0.05 in a mixed set. Without it,
it's at chance.

**The z-score** of each heuristic is (hits − Σ chance) / √Σ var, with var the variance of a
query's hit at chance: chance·(1 − chance) for a heuristic that picks one target, and
1/(T²(T − 1)) for the exact hits of an exclusion heuristic (1/(T − 1) with probability
(T − 1)/T, else 0). That variance is small, so even a small advantage of an exclusion heuristic
gets a large z: read its accuracy against the chance and ceiling columns.
- The CLI flags it when |z| exceeds a Bonferroni threshold over all the tests of the run (5%
  family error, never below 3). For the default suite, 2 subsets × (55 sets + the pooled grid)
  × 10 heuristics = 1,120 tests and a threshold of 3.92.
- **Per grid cell and pooled:** every set is reported with its number of targets (fixed in a grid
  cell, a range in the other sets). With a suite, the grid cells are also pooled (sums of hits,
  chance and variance over all cells), and a closing table lists the two exclusion heuristics
  with accuracy, chance, ceiling and z, and the share of trimmed samples, one row per set.
- `ABOVE CHANCE` is a shortcut.
- `below chance` means the heuristic is anti-correlated with the answer. Its inverse could then
  be a shortcut, so check it (see §15).

**Results with 2,000 samples per configuration** (`fixed` mode):
- **The default evaluation suite** (`random` order, all 55 sets): no shortcut flag, above or
  below chance, on all samples or on the untrimmed subset. The largest |z| of a shortcut
  heuristic is 3.0 (`elimination` in `grid/d12_b4`). The backward-search heuristics behave as
  expected:
  - `depth_match` is at chance in every grid cell (all components have depth d) and at 0.65–0.67
    against 0.125 in the mixed sets (mixed depths);
  - `branching_root` is at chance where every root branches alike, and above it where distractors
    are trimmed or chains: 0.52 against 0.125 in `grid/d32_b8`, 0.24–0.27 in `d24_b8` and
    `d32_b4` and their B companions; it is at chance in every diagnostic cell at 512 edges.
- **`configs/train.json`** in `random` order: nothing flagged but `depth_match` (0.68 against
  0.12); the largest other |z| is 1.1. In `reverse` and `forward`, `proximity` is below chance and
  `not_nearest` above it (§15). `not_recent` is at chance in every order (|z| ≤ 0.7).
- **The grid and mixed sets in `reverse` or `forward` order:** `proximity` is above chance in the
  d = 2 cells with b ≤ 2 and below chance in `q4_in_distribution` (§15). `not_recent` is at
  chance everywhere (|z| ≤ 2.1).

### Statistics

`stats` gives the mean, maximum and minimum of the token count, edges, components, targets, nodes
and answer length, and the trimming shares. Use it to choose `total_edges` and the model's
context length. With `--batch-size B`, it makes the batches as `TrainStream` does and also
reports the mean padding fraction per batch: 1.1% for `configs/train.json` at B = 64 (30.6% if
each sample had its own edge count). Current values (`direct` format):

| set | tokens | edges | targets | trimmed samples |
|---|---|---|---|---:|
| `configs/train.json` (batches of 64) | 588–1,570, mean 1,087 | 192–512, mean 355 | 5–12, mean 8.5 | 0.017% |
| grid cells | 1,551 | 512 | 8 | 0 or 100% (§12) |
| companion pairs | 2,319–4,623 | 768–1,536 | 8 | A 0, B 100% |
| `diag/*` | 1,549–1,555 | 512 | 6, 9, 12 | 0, or 100% in `b8_t9` and `b8_t12` |
| `mixed/q4_in_distribution` | 798 | 256 | 8 | 0 |
| `mixed/q4_deep` | 1,566 | 512 | 8 | 0 |

## 15. Known properties of the data

Measured in `fixed` mode, 2,000 samples per set.

- **`depth_match` beats chance whenever depths are mixed within a sample:** 0.68 against 0.12 in
  `configs/train.json`, 0.65–0.67 against 0.125 in the mixed sets. Knowing the query's d narrows
  the candidates to the targets at that path length. It is inherent to mixing depths, and it is
  backward search (§5): a model can only use it by tracing every target back to its root. In the
  grid cells all components have depth d (trimming never changes a depth, and padding carries no
  target), so `depth_match` is at chance there.
- **`branching_root` beats chance where only some roots branch:** in the six always-trimmed grid
  cells (most at d·b ≥ 96; 0.52 against 0.125 at d32_b8, where 6 of the 7 distractors are chains),
  and their B companions. (With all distractors trimmed to chains, e.g. `diag/b8_t12` at 152
  edges, it reaches 1.0: the only branching root is the query's.)
  Also backward search: the shape of a component is only visible from its root. Where the
  distractors are untrimmed (`train.json`, the untrimmed grid cells, the A companions, the mixed
  sets), it is at chance.
- **Proximity in path orders (`reverse`, `forward`).** In `random` order, `proximity` and
  `not_nearest` are at chance everywhere. In the path orders they aren't, in two ways (accuracy
  against chance; the ceiling for the exclusion heuristic; the target position doesn't change
  these numbers):

  | set | targets | `proximity` | `not_nearest` (ceiling) | advantage of `not_nearest` |
  |---|---|---|---|---|
  | `configs/train.json`, reverse | 5–12 | 0.088 vs 0.127 (z −7.9) | 0.1335 vs 0.1271 (0.1478), z 7.6 | +0.006 |
  | `configs/train.json`, forward | 5–12 | 0.092 vs 0.127 (z −7.0) | 0.1328 vs 0.1271 (0.1478), z 6.7 | +0.006 |
  | `mixed/q4_in_distribution`, reverse | 8 | 0.085 vs 0.125 (z −10.2) | 0.1307 vs 0.1250 (0.1429), z 10.2 | +0.006 |
  | `mixed/q4_in_distribution`, forward | 8 | 0.089 vs 0.125 (z −9.0) | 0.1301 vs 0.1250 (0.1429), z 9.0 | +0.005 |
  | `mixed/q4_deep`, either | 8 | at chance | at chance (\|z\| ≤ 0.5) | none |
  | `grid/d2_b1`, reverse / forward | 8 | **0.193** vs 0.125 (z 9.2 / 9.1) | below chance | none: `proximity` itself is the cue |
  | `grid/d2_b2`, reverse / forward | 8 | **0.166 / 0.162** vs 0.125 (z 5.5 / 4.9) | below chance | none: `proximity` itself is the cue |
  | `grid/d2_b4`, `d2_b8` | 8 | 0.126–0.138 (\|z\| ≤ 1.8) | at chance | none |
  | every other grid cell, and the pooled grid | 8 | no flag (pooled 0.128, z ≤ 2.6) | no flag | none |

  - **Mixed shapes (the training config, `q4_in_distribution`):** the nearest target is the
    answer about 70% as often as chance. Excluding it gains about +0.006 in absolute accuracy,
    about 5% of chance and a third of the most that excluding one target can give (1/(T − 1) −
    1/T). With T ≈ 8 this is larger than it was with 25–30 targets in `per_component` mode.
  - **Short chains (`d2_b1`, `d2_b2`):** `proximity` itself is above chance; see the next item.
  - `not_recent` is at chance in every set and order (|z| ≤ 2.1).
- **A proximity shortcut at d = 2, in the path orders only.** In `reverse` and `forward` edge
  order, the target whose incoming edge is nearest to the queried source's edges is the answer
  more often than chance in the d = 2 grid cells with few branches:

  | cell (T = 8, chance 0.125) | `reverse` | `forward` |
  |---|---|---|
  | `grid/d2_b1` | 0.193 (z 9.2) | 0.193 (z 9.1) |
  | `grid/d2_b2` | 0.166 (z 5.5) | 0.162 (z 4.9) |
  | `grid/d2_b4` | 0.130 (z 0.6) | 0.138 (z 1.8) |
  | `grid/d2_b8` | 0.138 (z 1.8) | 0.126 (z 0.1) |

  The same with the target list before or after the edges. It is the one sizeable shortcut
  found, 1.5× chance at `d2_b1`. **It only affects the path orders, which neither
  `configs/train.json` nor the default suite uses** (both are `random`, where `proximity` is at
  chance everywhere); the generator is unchanged for now. A likely mechanism: within a branch the
  target's incoming edge comes first in `reverse` (last in `forward`), so target edges crowd one
  end of the list and source edges the other, and near a source edge there are fewer competing
  target edges than average. At larger d the edges of a branch spread apart, and the effect
  turns into the below-chance results of the mixed-shape sets. Check it before training with a
  path order.
- **Trimmed distractors are smaller than queried components,** by construction, in the cells
  that trim. Telling them apart takes a trace to the root (`branching_root` above). Padding and
  filler carry no target in `fixed` mode, so their shapes don't bias any target heuristic.
- **Grid lengths:** every grid cell has 512 edges, 8 targets and 1,551 tokens.
- **Training lengths:** `total_edges` is drawn once per batch, independently of the samples' d
  and b, over 192–512 edges, up to the evaluation grid's 512. So the model sees long sequences
  with easy queries as well as shorter ones, covering positions up to the grid's lengths. The
  minimum, 192, is the worst case of the per-sample draws (§11), so no sample ever needs more
  edges than its batch's count, and the count never depends on what the samples drew. Trimming
  is negligible at these counts (0.017% of samples, §4). The companion pairs (2,319–4,623 tokens)
  are longer than any training sample; the grid and the diagnostic (1,549–1,555 tokens) are
  inside the training range.

### With terminal edges

`configs/train_term.json` against `configs/train.json` (4,000 samples each), and the grid
cells of `configs/eval_suite_term.json` against those of `eval_suite.json` (1,000 samples per
cell). The suite is `eval_suite.json` with `terminal_edges` in the base and its `cfg/train*`
sets drawn from train_term.json (§12).

**Lengths.** The edge count is the same budget, so a prompt has the same tokens; the graphs
have fewer real (node-to-node) edges, and the dfs answers grow by `> ⊥` per branch tried
(`> ★` for the target's).

| | tokens, direct (mean / max) | real edges (mean) | padding components per sample | samples trimmed | dfs answer tokens, dfs_sep → dfs_term (mean / max) | tokens, dfs answers (mean / max) |
|---|---|---|---|---|---|---|
| train.json | 1,070 / 1,570 | 349 | 24.7 | 0.1% | 14.7 / 63 (dfs_sep) | 1,104 / 1,690 |
| train_term.json | 1,107 / 1,570 | 294 | 19.5 | 0.1% | 18.2 / 71 (dfs_term) | 1,150 / 1,684 |

train_term.json draws 216–512 edges instead of 192–512, so its direct samples are 37 tokens
longer on average; its longest sample is unchanged (512 edges).

**Grid cells:** 512 edges and 1,551 tokens in direct format in every cell, as before. Real edges
per sample, and padding components per sample (the filler included) before → with terminal
edges:

| d | b1 | b2 | b4 | b8 |
|---:|---|---|---|---|
| 1 | 256 · 504 → 248 | 256 · 248 → 120 | 256 · 120 → 56 | 256 · 56 → 24 |
| 2 | 341 · 248 → 163 | 341 · 120 → 78 | 340 · 56 → 35 | 342 · 24 → 14 |
| 4 | 409 · 120 → 95 | 409 · 56 → 44 | 408 · 24 → 18 | 408 · 8 → 5 |
| 8 | 455 · 56 → 49 | 454 · 24 → 21 | 452 · 8 → 7 | 454 · 0 → 1 |
| 12 | 472 · 35 → 32 | 472 · 14 → 12 | 472 · 3 → 2 | 472 · 1 → 1 |
| 16 | 481 · 24 → 23 | 481 · 8 → 8 | 481 · 0 → 1 | 481 · 0 → 1 |
| 24 | 491 · 14 → 13 | 490 · 3 → 3 | 488 · 1 → 1 | 489 · 1 → 1 |
| 32 | 496 · 8 → 8 | 496 · 0 → 1 | 496 · 0 → 1 | 496 · 0 → 1 |

At d = 1 half the edges are terminal edges (256 real edges of 512); at d = 32, 3%.
**Trimming:** 9 cells are trimmed in every sample, the six of §4 plus `d8_b8`, `d16_b4` and
`d32_b2`, where 8 × (d + 1)·b > 512; the other 23 never are. In a trimmed cell the remainder after
trimming is no longer a multiple of the branch size, so it gets a filler (1 padding component
instead of 0). The companion pairs follow the trimmed cells: 6 pairs (d16_b4 and d32_b2 added,
d32_b8 still skipped for the name pool).

First-query dfs answer tokens, dfs_sep → dfs_term, mean (max): + 2 per branch tried.

| d | b1 | b2 | b4 | b8 |
|---:|---|---|---|---|
| 1 | 1.0 → 3.0 (1 → 3) | 2.0 → 5.0 (3 → 7) | 4.0 → 8.8 (7 → 15) | 8.0 → 16.4 (15 → 31) |
| 2 | 3.0 → 5.0 (3 → 5) | 5.0 → 7.9 (7 → 11) | 8.8 → 14.1 (15 → 23) | 16.4 → 26.2 (31 → 47) |
| 4 | 7.0 → 9.0 (7 → 9) | 10.9 → 13.9 (15 → 19) | 18.8 → 23.2 (31 → 39) | 35.6 → 43.8 (63 → 79) |
| 8 | 15.0 → 17.0 (15 → 17) | 22.8 → 26.3 (31 → 35) | 39.2 → 44.2 (63 → 71) | 71.8 → 80.7 (127 → 143) |
| 12 | 23.0 → 25.0 (23 → 25) | 35.3 → 38.0 (47 → 51) | 58.6 → 64.9 (95 → 103) | 107.8 → 116.8 (191 → 207) |
| 16 | 31.0 → 33.0 (31 → 33) | 46.0 → 49.2 (63 → 67) | 79.3 → 84.4 (127 → 135) | 146.1 → 150.5 (255 → 271) |
| 24 | 47.0 → 49.0 (47 → 49) | 69.9 → 73.7 (95 → 99) | 117.4 → 125.0 (191 → 199) | 217.6 → 225.4 (383 → 399) |
| 32 | 63.0 → 65.0 (63 → 65) | 93.9 → 98.2 (127 → 131) | 159.8 → 162.7 (255 → 263) | 293.0 → 295.1 (511 → 527) |

The longest dfs_term grid sample has 2,077 tokens (d32_b8), against 2,061 in dfs_sep.

**Audit.** `★` marks the targets in the edge list, which the target list already does, so no
heuristic should change. None does:
- **train_term.json vs train.json,** 16,000 samples each (4 seeds): every shortcut heuristic at
  chance in both (|z| ≤ 1.5); `depth_match` 0.6455 vs 0.6450 (chance 0.127; backward search);
  `branching_root` 0.1289 vs 0.1280 (z 1.0 vs 0.5). With 4,000 samples, `branching_root` read
  z 3.1 vs 1.3: noise, gone on the larger sample.
- **The grid, pooled over the 32 cells:** every shortcut heuristic at chance with and without
  terminal edges (|z| ≤ 2.2), and no shortcut heuristic flagged in any cell with terminal edges
  (Bonferroni threshold 3.6 over 320 tests; without them, `proximity` in d8_b1 at 4.9 and
  `in_degree` in d16_b4 at 3.7 on this sample). `branching_root` (backward search) is above
  chance in the trimmed cells, as before, more so because there are more of them: pooled 0.159
  vs 0.140 (chance 0.125), and below chance on the untrimmed queries in both.
- The heuristics walk the graph without the terminal edges (as the checker does) and count
  `t > ★` as a mention of t (for `recent`); on data without terminal edges they are unchanged.

## 16. Tests

```bash
python tests/looped_lm/test_checker.py      # the checker on hand-written graphs (20 tests)
python tests/looped_lm/test_generator.py    # generator, datasets, storage, suites, audit (35 tests)
```

`uniform_shape` is tested with the experiment that uses it (`tests/looped_lm/test_extrap.py`):
every component at the sample's depth, the same length at every depth, the answer d hops from the
queried source, the refused configs, and the audit at chance. So is `target_self_loops`: one
self-loop per target and on nothing else, the same length, the checker's acceptance (random and
reverse order) and refusal, the refused configs, and the audit with the loop heuristics.

`tests/looped_lm/per_component_reference.json` holds fingerprints of `per_component` samples
written by the code before `fixed` mode existed (`per_component_reference.py write`); don't
rewrite it unless the old mode is meant to change.

They run standalone (no pytest needed) and also under pytest. They cover:

- **The checker:** valid samples in all formats. Each of these is rejected:
  - cycles;
  - merges;
  - two reachable targets;
  - a target without an incoming path, or not at a path end;
  - unequal branches, or a fork inside a branch;
  - wrong answers in every format;
  - malformed sequences;
  - wrong metadata, of each kind;
  - wrong edge order and wrong target position.
- **Canonical order:** in the checker, from hand-written edge orders; in the generator, against
  the edge positions, for every format and order.
- **Determinism:**
  - identical samples for identical arguments, and different ones for a different index, seed,
    split or stream;
  - the same stream and batches with 0, 1, 2 and 3 DataLoader workers;
  - ranks partition the stream, and with batches each rank takes its own batches of the same
    global sequence;
  - map-style access is independent of the order.
- **The loss mask:** exactly the answers plus their end tokens; never the edges, the targets or
  the prompts; roles and `pred_pos` consistent with it.
- **Edge counts, targets per component, query order independent of the graph, pool checks**
  (including the refusal of a small pool in training).
- **Storage:** a written set is identical to the generated samples and passes the checker;
  collate pads correctly.
- **One edge count per batch** (these tests use `per_component` configs; the `fixed`-mode
  versions are listed below):
  - every sample of a batch has the batch's edge count, for any number of workers, and without
    `batch_size` every sample is a batch of one;
  - the rest of a sample is its own draw (same queries as the map-style sample of that index);
  - over 3,000 batches of 4, the whole range of counts occurs, and the count is uncorrelated
    with each sample's mean d, mean b, total d·b of its queries and number of queries
    (|r| < 4/√12,000 ≈ 0.037), while it is correlated with the sample's length (r > 0.5), which
    shows the test can see a dependence;
  - the configuration check accepts a minimum that fits the worst case exactly, rejects one edge
    less, one distractor more, and `total_edges: null`, and accepts `configs/train.json`.
- **The audit:** at chance on a clean configuration (all 10 heuristics), also with terminal
  edges (targets after and before the edges), and it flags a planted shortcut (the answer moved
  to the front of the target list).
- **The old mode reproduces previous samples exactly:** tokens, per-token metadata, queries and
  counts of `per_component` samples in all formats, orders and target positions, map-style and
  in batches, against the stored fingerprints.
- **`fixed` mode:**
  - the checker accepts hand-written graphs with a trimmed distractor (a single chain) and
    target-less components (with b > 1, and a chain), and rejects: the wrong number of targets
    (both ways), unequal depths in a distractor and in a target-less component, branching below
    a root, and a merge;
  - in every format, order and target position, every sample passes the checker with exactly
    T targets and E edges; T, the queried shapes and the drawn distractor shapes are identical to
    those of the same sample with a budget that never trims; trimming leaves every distractor at
    ≥ 1 branch, fits the budget, and stops at the first fit (the last branch removed would not
    fit back); between 20% and 100% of the samples of a tight config are trimmed;
  - validation: T < `num_queries` + 1, `num_distractors` set, `num_targets` missing, and
    `num_targets` in `per_component` mode are refused; T below the maximum branching warns;
  - the batch check accepts the new worst case exactly (3 × 24 + 4 chains × 6 = 96), refuses one
    edge less with the expected explanation, and `configs/train.json` has 4 × 32 + 8 × 8 = 192;
  - in batches of a config that trims 5–95% of samples, the edge count is uncorrelated with each
    sample's queried d, b and d·b (|r| < 4/√12,000), and a sample's queried shapes are the same
    whatever the edge count;
  - the trimming metadata is checked (a wrong `branches_removed`, `trimmed`, branching or depth
    is rejected), stored and read back, and collated;
  - `branching_root` on a hand-built sample where only the answer's root branches;
  - the suite: 32 grid cells at T = 8 and 512 edges; the trimming cells are exactly the six with
    d·b > 64; companion pairs for five of them (d32_b8 skipped with a warning); 11 diagnostic
    cells at 512 edges (152 with `total_edges: null`), without b8_t6; paired companion samples with the same queries, edge
    count, T and query-edge positions, A untrimmed and B trimmed to 512; `depth_match` at chance
    (1/8) in an untrimmed and a trimmed grid cell.
- **The exclusion heuristics on a hand-built sample** with 3 targets: when the nearest and most
  recent target is the answer, both score 0; when they're another target, both score 1/2. And
  over the T possible excluded targets, the mean is exactly 1/T.
- **Terminal edges:**
  - off by default and absent from the saved config; `VOCAB` and its fingerprint unchanged;
    `TERM_VOCAB` = `VOCAB` + `⊥`, `★` (ids 2059, 2060, not node names); both vocabulary files
    round-trip; a set records `VOCAB` without terminal edges and `TERM_VOCAB` with them, reads
    back identical to the generated samples (dfs_term roles and `pred_pos` rebuilt), and a
    terminal-edge set is refused as `VOCAB`; `dfs_term` without terminal edges is refused;
  - every format, order and target position passes the checker with and without terminal
    edges (1,950 samples); in fixed, per-component and tight trimming configs and every order,
    `★` count = T, the exact edge count, trimming no more than needed at d + 1 edges per branch,
    and dfs_term answers: `> ★` then the end token at the target, `<bt>` after every `⊥`, `>`
    after every node, the length bound reached when the target branch is last;
  - `configs/train_term.json` is train.json with terminal edges and 216–512 edges (its worst
    case); train.json's 192 is refused with the explanation; batches of train_term.json have the
    batch's edge count and pass the checker;
  - `configs/eval_suite_term.json`: terminal edges in every set; its cfg/ sets are
    train_term.json at each depth; its 32 grid cells are those of eval_suite.json (same streams)
    with terminal edges, 512 edges, 8 targets, and trimming in exactly the 9 cells with
    8 × (d + 1)·b > 512;
  - a remainder of 1 edge gives the isolated filler `x > ⊥`; padding never leaves 1; filler shapes
    have (d + 1)·b = r edges; the isolated filler is rare in train_term.json;
  - the checker (hand-written graphs): a valid dfs_term sample with its metadata (and a final
    answer misplaced onto `★` rejected); the isolated filler accepted and not a source; rejected:
    a leaf without a terminal edge, two terminal edges, `★` on a dead end, `⊥` on a target, a
    terminal edge from an inner node, a terminal token as a source, in the target list or
    queried, terminal edges where they're forbidden or missing where required, dfs_term without
    them, dfs_term answers missing `> ⊥` or `> ★`, and a terminal edge before its branch in
    forward order.
- **Absorbing edges and strides:**
  - `STRIDE_VOCAB` = `TERM_VOCAB` + `>1` … `>8` (ids 2061 … 2068, neither nodes nor terminals);
    the fingerprints of `VOCAB` and `TERM_VOCAB` unchanged; the file round-trips; both options off
    by default and absent from the saved config; invalid settings refused (absorbing without
    terminal edges, strides without absorbing edges, an unknown step, a negative or empty mix);
    **configs without them generate exactly the samples of the code before them** (hashes of 200
    samples of train.json, train_term.json in dfs_term and a per-component config);
  - `train_stride2_b1.json` (b1, worst case 110 edges): 200 samples in batches pass the checker
    with the config's steps, with the batch's edge count, exactly one `⊥ > ⊥` and one `★ > ★` in
    varying positions; step frequencies within 0.04 of the mix; stride tokens with role 7 and no
    loss; the final role on t when written, else on `★`; the four variants (`>`, `>1`, `>2`, the
    mix) of a sample have the same prompt and queries, `>` gives the plain dfs_term answer, `>1`
    the same with `>1` for `>`, `>2` the nodes at odd levels then `★`; strides up to `>3` in
    fixed and per-component configs and every edge order pass the checker;
  - a strided set records `STRIDE_VOCAB` and reads back as generated; the suite's variants are
    `stride1/dD`, `stride1tok/dD`, `stride2/dD` for D = 1 … 8, one stream per depth (the same
    prompts across variants), distinct across depths; `hop_metadata` agrees with a walk along each
    query's path (hops, kind of landing, 1-hop successor, order of the two edges), with all three
    kinds present;
  - the checker (hand-written graph): absorbing edges accepted and left out of the forward-order
    check; rejected: `⊥ > ★`, one absorbing edge only, one twice, missing where required,
    present where forbidden, without terminal edges; strided answers (exactly at hop 2 with the
    target skipped, past `★` through `★ > ★`, mixed with `>`) accepted with their roles, with
    the metadata rebuilt by storage, and a loss on a stride token rejected; rejected: a step past
    the end without the absorbing edge, a stride landing on the wrong token, strides not allowed,
    `>3` outside the steps.
