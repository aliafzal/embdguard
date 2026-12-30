# EmbedGuard foundation: design

Status: draft, awaiting approval. Covers the first stretch only, up to the first PyPI release.

## Intent

Give teams that train recommenders with TorchRec a package that watches embedding tables during training and names the rows being poisoned. It must work on sharded models, because that is how TorchRec is used in production.

The package is separate from TorchRec and depends on it. Users add this package to a supported TorchRec version, without a fork.

## Goals

1. `pip install` works, `import embedguard` works, and the README example runs as written.
2. The guard works on both a plain `EmbeddingBagCollection` and a `ShardedEmbeddingBagCollection`.
3. When the guard cannot observe a table, it raises an error that names the table. It never reports "no alerts" for something it is not watching.
4. A benchmark that a sceptical reader would accept, with every README number reproduced by one command.
5. At least one detector that beats a simple popularity baseline on that benchmark, by the rule fixed under Benchmark.
6. A first release on PyPI under BSD-3-Clause.

## Non-goals for this stretch

- Integrity-aware training (TorchRec-MOO) and the wider evaluation suite (RiskEval). They come later and build on this.
- Changes inside TorchRec. Small upstream pull requests may follow once we know what is missing.
- GPU overhead claims. The first stretch checks that the package works on GPUs, but does not publish overhead figures for them.
- `EmbeddingCollection` (unpooled), cross-domain transfer attacks, sequential attacks, and attacks optimised against a surrogate model such as DLAttack.
- Defenses. See Defenses below.

## Anti-goals

- Publishing a target as if it were a result. The long-term targets are 85-95% precision, recall and F1, and under 1% overhead. We publish what we measure, including misses.
- Benchmarks tuned until the detectors look good.

## What exists today (measured 2026-12-29)

- 67 unit tests pass, all on the pure-PyTorch fallback, none on real TorchRec.
- The built wheel installs `guard.py`, `detectors/` and so on at the top level. `import embdguard` fails.
- On a simulated sharded layout, the guard attaches without error, captures nothing and raises no alerts at 80% poisoning. In TorchRec, a sharded collection's `embedding_bags` holds bare `nn.Module()` placeholders whose `forward` never runs.
- With popularity-skewed (Zipf) traffic, `AccessFrequencyDetector` alerts on every step after warm-up with no attack present. `GradientAnomalyDetector` never fires. `EmbeddingDriftDetector` and `GradientDistributionDetector` alert about as often with no attack as at 1% poisoning. `TemporalAccessDetector` appears to work but does not: it receives sorted, de-duplicated IDs, so its "top 5" is just the five lowest IDs. It names the target in 22 of 25 attack steps when the target is item 42, and in about 0 to 1 of 25 when it is item 500, 1000 or 1900.
- So no current detector reliably finds the target on popularity-skewed traffic.
- The current harness counts any alert during the attack phase as a true positive, and sets recall to 1.0 if there is at least one.
- CPU overhead is 4-14% for hooks alone and about 53% with all five detectors.

## Approaches considered

| Approach | Trade-off |
|---|---|
| **Separate package depending on TorchRec (chosen)** | We control releases and users keep their TorchRec. It relies on TorchRec's extension points staying stable. |
| Build inside TorchRec | Deepest integration, but Meta's review sets the pace and there is nothing to show yet. |
| Fork TorchRec | Full control, but users must switch, and TorchRec's main branch moves by about 150 commits a month. |

The project owner chose the first.

## Design

### Package

- Import name and distribution name: `embedguard`, matching the project's name in its longer-term plan. The owner checks that the name is free on PyPI before release. If it is taken, use `embedguard-torchrec` for the distribution and keep the import name.
- Layout: `src/embedguard/` holds today's `src/` contents. Imports become `from embedguard import EmbedGuard`. There are no users to keep compatible, so no `src` alias remains.
- Python 3.10 or later, matching TorchRec.
- Dependency: `torchrec>=1.9,<1.10` for 0.1.0. TorchRec 1.10.0 does not pin `fbgemm-gpu`, whose latest release is 1.9.0, so an open range would install a pair we have not tested. Raise the cap when a matching build is out.
- PyPI's `fbgemm-gpu` wheels are Linux x86_64 only, so the requirement carries a marker for that platform. Elsewhere the detectors and benchmark metrics install and test without TorchRec. Creating a guard there raises an error saying which platform TorchRec needs.
- The pure-PyTorch stand-ins for `EmbeddingBagCollection` and `KeyedJaggedTensor` are removed. They hid the sharding failure.
- The sample models (`TwoTower`, `DLRM`) move to `embedguard.examples`. They are not the product.
- `dlattack_research/` keeps working on the owner's Mac, which has no TorchRec. It gets its own copy of the sample models and stand-ins in place of today's shim. Notebooks that import `src.` are updated, except those with uncommitted local edits, which the owner commits or discards first.

### Observing a model

One small interface, `TableObserver`, yields for each table and step the row IDs looked up and the gradient that reached the lookup output.

- **Plain collection:** the existing forward and backward hooks.
- **Sharded collection:** `register_post_lookup_tracker_fn`, a public method on TorchRec's sharded embedding modules, present in 1.5, 1.7 and 1.9.2. It receives the features and the looked-up embeddings. Gradients come from a tensor hook on those embeddings, which also works when the optimizer runs inside the backward pass.
- **The slot holds one callback.** TorchRec replaces an existing one with only a log warning, and its own model trackers use the same slot. The observer wraps any callback it finds, calls it first, and restores it on detach. A callback registered after ours displaces us, so the guard checks each step that it is still installed, and raises if not.
- **Row numbers need converting.** Under row-wise sharding, TorchRec's source indicates IDs are local to the shard. The observer adds the shard's row offset so alerts name the global row. The first sharded test plants a known row on the second shard and checks the ID reported.
- **Real lookup counts.** The observer passes on how many times each row was looked up, not only which rows.
- **Sharding types:** table-wise, row-wise and column-wise. Column-wise puts each row on several ranks, so only the rank holding the first column slice counts it. Any other type raises an error naming the table and its sharding type.
- **Across ranks:** each rank watches the rows it counts. Every `sync_interval` steps, ranks combine only their top candidate rows and summary totals, never full tables. Rank 0 returns the combined alerts.

### Detectors

Each detector must name rows, not just say that something is wrong. They score a row against its own history, since popular items are always popular.

1. Popularity baseline: the most accessed rows. This is what the others must beat.
2. Access surge: a row's recent share of lookups against its own long-run share.
3. Temporal access: redesigned to use real lookup counts, looking for rows that stay unusually busy across consecutive steps.
4. Drift: movement of rows looked up in this step, compared with rows of similar popularity. It no longer copies and scans the whole table.

`GradientAnomalyDetector`, `GradientDistributionDetector` and `TIADetector` move to `embedguard.experimental` until they pass the benchmark.

A row with no history, such as a new user, is compared with other new rows rather than with itself.

Per-row counters use bounded memory (a fixed-size sketch plus a top-candidates list), so cost does not grow with table size.

### Defenses

Defenses are not part of 0.1.0's supported features. `RowFreezeDefense` and `GradientClipDefense` hook the table weight's gradient, which TorchRec's fused optimizers are not expected to produce, so on a sharded model they would probably do nothing without saying so. All three move to `embedguard.experimental` and raise an error on sharded models. The README stops advertising them. Acting on alerts also makes little sense until the alerts are trustworthy.

### Benchmark

- **Data:** synthetic Zipf traffic for tests. Yambda-50M for published results (10,000 users, 934,057 items, 46 million listens, Apache 2.0, with user and item IDs). A time-ordered subset is acceptable if it is documented.
- **Not Criteo.** It documents no user or item IDs, so fake users cannot be expressed. It may serve later for scale and overhead.
- **Attacks:** Yambda has listens, not ratings, so attacks differ only in how fake users pick the filler items they hide behind. Random: any item, equally. Popularity: in proportion to real popularity. Bandwagon: only the most popular items. Copied profile: a real user's history plus the target.
- **Attack size:** fake users at 0.5%, 1%, 3% and 5% of real users. Each interacts with the target once and has the median real user's activity for the period. Injection is spread evenly over the attack period.
- **Targets:** at least 20 per setting, drawn at random from across the ID range and from rare, medium and popular items. A single fixed target hid the temporal detector's fault.
- **Attack code is written here from the papers.** RecAD and SDLib are GPL-3.0, and ARLib has no license, so none of their code can be copied into a BSD-3 package.
- **Scoring is per row, and each row counts once per run.** In the item table, a target row flagged after injection starts is a true positive, and any other flagged row is a false positive. The user table is scored separately, where fake users' rows are the true positives. The item table is the headline. Report precision, recall, F1, steps to detection, and false alarms per 1,000 clean steps.
- **Every result includes a no-attack control,** at least five seeds, and the spread.
- **No tuning on the test:** thresholds are chosen on one time period and reported on a later one.
- **Beating the baseline, fixed in advance:** the baseline flags its N most accessed rows, with N chosen on the tuning period. A detector beats it if its item-table F1 is higher at 1% and at 3% fake users, averaged over the four attacks, and the 95% bootstrap interval of the paired difference is above zero at both.
- **If a setting is undetectable, say so.** At 0.5% there are about 50 fake users among 46 million listens, and that may be too few.
- Release the script that produces poisoned data and labels, not a copy of the dataset.

### Testing

GitHub Actions on Linux runs on every pull request:

- unit tests without TorchRec
- integration tests with the CPU builds of TorchRec 1.9.2, unsharded
- two-process sharded tests over gloo, for table-wise, row-wise and column-wise sharding
- build the wheel, install it in a clean environment, and run the README example

Before release, the owner runs the README example and the sharded tests on two real GPUs. CI has no GPU, and CPU tests over gloo do not exercise TorchRec's GPU kernels or NCCL. A two-GPU Kaggle notebook is enough. If this has not been done, the release notes say GPU use is untested.

TorchRec 1.10.0 joins the matrix once a matching `fbgemm-gpu` is published. As of 2026-12-29 the latest is 1.9.0.

## Order of work

1. Package rename, license, wheel test and CI
2. Real TorchRec in CI, unsharded, with the stand-ins removed
3. Sharded observer, with the row-numbering test first
4. Benchmark harness and scoring, then attacks, then Yambda loader
5. Detectors, measured against the baseline
6. README rewritten from measured results, two-GPU check, then release 0.1.0

Until step 6, the README carries a short note that its detection scores are being replaced and should not be relied on.

## Done when

- A new user on Linux installs from PyPI and runs the README example on a sharded model.
- One command reproduces every number in the README.
- If no detector beats the popularity baseline, the release says so and ships as an observation and benchmark tool.

## Left to the builder

Module boundaries inside the package, sketch type and size, default thresholds, sync interval, CI caching, and test names.
