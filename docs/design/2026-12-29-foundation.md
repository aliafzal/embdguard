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
5. At least one detector that beats two simple baselines and reaches a useful recall at a realistic number of alerts, by the rule fixed under Benchmark.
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
- Python 3.10 to 3.14. PyPI has no `fbgemm-gpu` build for 3.15 yet.
- Dependencies on Linux x86_64 for 0.1.0: `torchrec>=1.9,<1.10`, `fbgemm-gpu>=1.9,<1.10` and `torch>=2.14,<2.15`. TorchRec 1.9 is released for exactly fbgemm-gpu 1.9.0 and PyTorch 2.14.0 but does not pin them, so without these limits pip installs a mismatched set. Raise all three together.
- PyPI's `fbgemm-gpu` also needs the NVIDIA driver's `libnvidia-ml.so.1` to load. On a Linux machine without the driver, users need the CPU builds from PyTorch's own index. The error and the README say so.
- PyPI's `fbgemm-gpu` wheels are Linux x86_64 only, so the requirement carries a marker for that platform. Elsewhere the detectors and benchmark metrics install and test without TorchRec. Creating a guard there raises an error saying which platform TorchRec needs.
- The pure-PyTorch stand-ins for `EmbeddingBagCollection` and `KeyedJaggedTensor` are removed. They hid the sharding failure.
- The sample models (`TwoTower`, `DLRM`) move to `embedguard.examples`. They are not the product.
- `dlattack_research/` keeps working on the owner's Mac, which has no TorchRec. It gets its own copy of the sample models and stand-ins in place of today's shim. Notebooks that import `src.` are updated, except those with uncommitted local edits, which the owner commits or discards first.

### Observing a model

One small interface, `TableObserver`, yields one record per lookup: the table, the global row IDs with their counts, and the training step they belong to. Gradients are optional and off by default, because no supported detector needs them.

- **Plain collection:** hooks on each `nn.EmbeddingBag`. TorchRec calls a bag once per feature, so records are appended, never overwritten, and duplicate IDs are kept.
- **Sharded collection:** a forward hook on each entry of the sharded module's `_lookups`. TorchRec's own callback slot was considered and rejected: it holds one callback, does not say which lookup fired, and is ambiguous when tables share a feature. Tables are matched by key position through `grouped_configs`, not by feature name. `_lookups` is a private attribute, so the TorchRec version is capped, and the guard checks each step that the lookups have not been rebuilt by resharding.
- **All sharding types,** worked out from shard metadata. On two hosts the default planner uses table-row-wise and data-parallel for most tables, so refusing them would exclude typical production jobs. Global row = local ID + the shard's row offset. A shard is counted only if its column offset is 0. Data-parallel tables use offset 0 and sum over all ranks. Virtual-table kernels are refused with an error naming the table. So are tables whose IDs are renumbered before the lookup, because the guard would name the wrong rows. TorchRec's managed collision and ITEP modules do this, plain and sharded. Any TorchRec wrapper not known to keep IDs unchanged is refused.
- **Overlapping steps:** some training pipelines look up batch i+1 before finishing batch i, so a lookup counts as complete when its gradient arrives, and `guard.step()` collects only completed lookups. An older lookup that never gets a gradient is dropped once a newer one completes.
- **Evaluation passes** are ignored: a lookup is not recorded if its output does not require a gradient or its collection is in evaluation mode. The first test alone is not enough: after `model.eval()` without `torch.no_grad()`, outputs still require a gradient.
- **Weights:** drift needs a separate `read_rows(table, local_ids)` for candidate rows only. It is refused on cached or key-value kernels, where weights on the host can be stale. It is not built for 0.1.0, because drift is the only detector that needs it and is left out (see Detectors). Detectors and defenses that need weights or gradients are refused on sharded models.
- **Across ranks:** every `sync_interval` steps, ranks combine only their top candidate rows and summary totals, never full tables, over their own process group. The exchange includes an error flag, so a failure on one rank raises on all of them instead of leaving the others waiting.
- **User-item pairs:** the training loop passes each batch's pairs of user and positive item to the guard. Per-table row IDs lose that pairing. An observer that reads the batch before sharding was planned first, but the collection's input does not say which feature is the user, or which items are negatives. Every rank passes its pairs before every step, empty if it has none. If a detector needs pairs and any call is missing, the guard raises an error on all ranks.
- **Cost:** counting stays on the device with fixed-shape operations. No `unique()`, `.item()` or `.cpu()` on every step. Results are copied without blocking at `sync_interval`, so an alert may arrive a few steps late and carries the step it refers to.

### Detectors

Each detector must name rows, not just say that something is wrong. They score a row against its own history, since popular items are always popular. They work over windows of lookups or time, not single steps: at batch size 4,096, a 1% attack reaches its target about once in 15 steps.

1. Baseline A, popularity: the most accessed rows.
2. Baseline B, surge: a row's lookups in the window against what its own history predicts (Poisson).
3. New accounts: how many of an item's users in the window were first seen in the last 14 windows, 688,128 pairs by default, against the share of such users over all items. Needs user-item pairs. That is two weeks at 50,000 positives a day, but 1.4 days at 500,000, so a window should be set to about a day of the user's own traffic. It does not see accounts that were in use for longer before the attack, and harmless campaigns that bring many new users to one item look the same to it. Every result says so.

Three detectors planned earlier are not built for 0.1.0. Drift is the movement of a row compared with rows of similar popularity. On synthetic data, rows that drift in three windows in a row are a real signal: on the rows a guard could read, it found 61% of targets at 10 flags per million lookups. The new-account detector finds every target in that setting. Drift would help where that one is weak: it found 47% against none with accounts prepared 21 days before, and 69% against 42% with 200 harmless campaigns. On synthetic data alone, that does not yet justify reading weights from every kind of shard. It is measured again on real data before anyone builds it. See [`drift.md`](../research/drift.md). `EmbeddingDriftDetector`, which compares a row with all others, moves to `embedguard.experimental`.

The other two are distinct users per item, and surges sustained over several windows. On synthetic data they found almost no target at 10 flags per million lookups, like the surge baseline, because natural surges also bring many users and also last for days. See [`detectors.md`](../research/detectors.md). The temporal access detector moves to `embedguard.experimental`.

Surge detection is a known method, and we claim no novelty for any of these signals. We cite earlier work once it can be read. What is new here is running them inside sharded TorchRec training.

`GradientAnomalyDetector`, `GradientDistributionDetector` and `TIADetector` move to `embedguard.experimental` until they pass the benchmark.

Per-row counters use bounded memory (a fixed-size sketch plus a top-candidates list), so cost does not grow with table size.

### Defenses

Defenses are not part of 0.1.0's supported features. `RowFreezeDefense` and `GradientClipDefense` hook the table weight's gradient, which TorchRec's fused optimizers are not expected to produce, so on a sharded model they would probably do nothing without saying so. All three move to `embedguard.experimental` and raise an error on sharded models. The README stops advertising them. Acting on alerts also makes little sense until the alerts are trustworthy.

### Benchmark

**Threat model.** The attacker wants one item recommended to more people. They control fake accounts and what those accounts do, know public item popularity, and cannot see the model or its training data. Attacks optimised against a model are out of scope, and results must say so.

- **Data:** synthetic Zipf traffic for tests, Yambda-50M for published results (10,000 users, 934,057 items, 46 million listens, Apache 2.0). Not Criteo: it documents no user or item IDs, so fake users cannot be expressed. It may serve later for scale and overhead.
- **Training:** one pass in time order, without shuffling, because shuffling destroys the signal. The published configuration states model, batch size and negative sampling. Lookups caused by negative samples are reported separately if the pipeline can tell them apart.
- **Attack factors:** fake users at 0.5%, 1%, 3% and 5% of real users; duration 1, 7 and 30 days; about 30 filler items, and separately as many as the median real user. Fake accounts copy the activity level and timing of real new users. Accounts first used 7 and 21 days before the attack are tried as well, outside the headline.
- **New real users:** in the synthetic stream, 1% of the active users are replaced by new accounts each day. Without them, any detector of new accounts would look better than it is. Streams with harmless campaigns are reported beside the headline.
- **Fillers:** random; in proportion to popularity; bandwagon, from a fixed pool of 500 popular items; copied from a real user's history.
- **Attack success is always measured:** HR@10 and HR@100 of the target with and without the attack. Settings where the attack gives no lift are labelled ineffective and left out of the headline, because detecting a harmless attack proves little. An attack counts as effective when HR@100 rises by at least 0.01 for at least half of its rare and medium targets, the ones the pass mark covers. Popular and new targets are judged separately. A mean rise above zero is not enough, because a few tiny rises would satisfy it. HR@10 is reported beside it: in a small trial it stayed at 0 even where HR@100 rose.
- **Replay:** detectors that read only rows are scored by replaying lookups, without a model. They get what the guard passes on for a sharded model, not full counts. Training is needed only for attack success and for detectors that read weights. Each attacked run restarts from a checkpoint taken at the start of the attack, which gives the same weights as training straight through.
- **Targets:** at least 100 each of rare, medium, popular and brand-new items, drawn at random. Separate targets are used for tuning. A single fixed target hid the temporal detector's fault.
- **Headline measure:** recall when the detector may flag 1, 10 or 100 items per million lookups, plus the target's rank among all flagged items. F1 is reported but is not the headline: with one target among 934,057 items, it can favour a useless detector.
- **What counts:** a target is credited only if the matching clean run does not flag it. Filler items that surge are reported separately, as neither right nor wrong. False alarms are split into new and existing items, because natural surges are the main source of them.
- **User table:** reported separately, with "first seen in this window" as its baseline. That simple rule already scores well here, because few real users are new.
- **Statistics:** use several test windows: different streams for synthetic data, different attack dates for Yambda. Targets in one window compete with the same natural surges, so they are not independent. Bootstrap over windows, then over targets within them, paired across detectors. Widen intervals for the number of detectors compared (98.3% for three). Model seeds matter only for detectors that read weights. Thresholds are chosen on an earlier period than the one reported.
- **Passing, fixed in advance:** with 3% fake users over 7 days, on rare and medium targets, a detector finds at least 50% of targets at 10 flagged items per million lookups, and beats both baselines with the interval of the difference above zero.
- **Attack code is written here from the papers.** RecAD and SDLib are GPL-3.0, and ARLib has no license, so none of their code can be copied into a BSD-3 package.
- Release the script that produces poisoned data and labels, not a copy of the dataset.

### Testing

GitHub Actions on Linux runs on every pull request:

- unit tests without TorchRec
- integration tests with the CPU builds of TorchRec 1.9.2, unsharded
- two-process sharded tests over gloo, for each sharding type that can run there. Sharding plans are written by hand, because the planner leaves out row-wise on CPU. Use SGD or Adagrad, because the CPU kernels lack Adam
- one job that installs from plain PyPI, to catch a mismatched dependency set
- build the wheel, install it in a clean environment, and run the README example

Before release, the owner runs the README example and the sharded tests on two real GPUs. CI has no GPU, and CPU tests over gloo do not exercise TorchRec's GPU kernels or NCCL. A two-GPU Kaggle notebook is enough. If this has not been done, the release notes say GPU use is untested.

TorchRec 1.10.0 joins the matrix once a matching `fbgemm-gpu` is published. As of 2026-12-29 the latest is 1.9.0.

## Order of work

1. Package rename, license, wheel test and CI
2. Real TorchRec in CI, unsharded, with the stand-ins removed
3. Sharded observer, with the row-numbering test first
4. Benchmark harness and scoring, then attacks, then Yambda loader
5. Detectors, measured against both baselines
6. README rewritten from measured results, two-GPU check, then release 0.1.0

Until step 6, the README carries a short note that its detection scores are being replaced and should not be relied on.

## Done when

- A new user on Linux installs from PyPI and runs the README example on a sharded model.
- One command reproduces every number in the README.
- If no detector passes, the release says so and ships as an observation and benchmark tool.

## Left to the builder

Module boundaries inside the package, sketch type and size, default thresholds, sync interval, CI caching, and test names.
