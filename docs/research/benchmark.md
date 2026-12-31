# Benchmark design

**Question:** can the benchmark in the design be run at a reasonable cost, and does it measure what it claims to?

**Answer:** yes for the scoring and the synthetic part, with the changes below. The Yambda part is not settled, because its documentation could not be opened (see "Still unknown").

Checked on 2026-12-31 with Python 3.13, torch 2.14.1, fbgemm-gpu 1.9.0 and torchrec 1.9.2 from PyPI, on a 4-core machine without a GPU. Every number comes from [`benchmark_probe.py`](benchmark_probe.py), except where a row says otherwise, on **synthetic data only**: 5,000 users, 50,000 items, 3 million events over 60 days, 600 natural surges. They guide the plan. They are not results, and must not appear in the README.

## Findings

| Finding | Command | What it means for the plan |
|---|---|---|
| Detectors that read only rows can be scored by replaying lookups, without training a model. 960 attacked streams, each scored for two detectors at two budgets, took under 35 s on one core. | `replay 0`, `replay 1` | Score by replay. Train only to measure attack success |
| Restarting from a checkpoint taken at the start of the attack gives exactly the same weights as training straight through, on a sharded model with fused Adagrad, if the optimizer's state is restored too. An attacked run took about 1.3 s. | `lift`, seven streams | Train the time before the attack once, then only the attack window per target |
| With 3% fake users over 7 days, surge found every rare and medium target at 100 flags per million lookups, and none at 10. | `replay` | The pass mark's budget is hard here: natural surges fill it. Report all three budgets |
| That did not change with windows of 100,000 to 690,000 lookups. | `windows` | Window size does not explain it |
| How hard a budget is depends on the stream. Over ten streams with 3% fake users, surge recall ranged from 0.00 to 0.15 at 10 flags, 0.00 to 1.00 at 50, and 0.70 to 1.00 at 100. | `streams 0`, `streams 5` | Use many streams, and resample streams as well as targets |
| On a sharded model, the guard passes on only the `top_k` rows of each exchange. With the default of 1,000 and an exchange every 4,096 lookups, it kept 37% to 40% of the target's lookups at 0.5% fake users, 46% to 48% at 1%, 69% to 71% at 3% and 82% to 83% at 5%. Keeping the lowest rows or random ones among equal counts made no difference to these averages. | `cut 0.005` to `cut 0.05` | Score detectors on what the guard passes on |
| At 3% and 5%, surge at 100 flags still found every target after that cut. At 1% it found 0% or 10%, against 0% with full counts. | `cut` | The loss is not the same as lost recall, so report both |
| If few rows are suspicious in the tuning period, the threshold is 0, and the scoring at commit b32ac31 then flags rows that scored 0, lowest number first. On the item table this never happened to popularity or surge. On the user table it happened to "first seen" on all three streams, because almost no real user was new in the tuning period. At 100 flags it flagged 68 such users without an attack, 43 beside 25 fake ones at 0.5%, and none at 3%, where the fake ones fill the allowance. | `zeros 0` to `zeros 2` | Never flag a row that scores 0 |
| Most items first seen in the last three days are not new releases. On the default streams 0 to 19 of `embedguard.benchmark.streams` at day 45, such a group holds 124 to 196 items, and 68% to 81% of them were released earlier: they are unpopular items without an earlier positive event. Only 25 to 51 per stream were released in the last three days and have an event. | `groups` | Define new items by their release |
| Seven days hold 700,000 lookups, so a budget of 1 per million allows no flag at all. | Arithmetic | Report it as not measurable |
| At 0.5% and 1% fake users, surge found at most 12% of targets in any group, even at 100 flags and with full counts. Popularity found none in any setting. | `replay` | Expect misses, and publish them |
| The example two-tower model does not learn this task: HR@100 on the next day's events was 0.352 to 0.393, against 0.358 to 0.396 for a popularity ranking, and lower on nine of ten streams. Its towers end in a ReLU, so its scores cannot be negative. A plain dot product with one bias reached 0.450 to 0.480 and was better on all ten. | `quality 100` to `quality 109` | Use the dot product |
| With that model, trained on all events before the attack, 3% fake users over 7 days raised HR@100 for 93 of 96 targets, by 0.021 on average and 0.109 at most. 55 of 96 (57%) rose by at least 0.01. With 5%, all 96 did. With 1%, none did. HR@10 rose by at most 0.0008. | `lift 104` to `lift 109` | Judge an attack by how many targets rise noticeably, not by whether the mean is above zero |
| With 200 targets, a 98.3% interval for the difference of two recalls is about 0.18 wide. It lies above zero in 94% of trials for recalls of 0.60 and 0.45, and in 60% for 0.50 and 0.40. With 100 targets: 60% and 32%. | `intervals` | Use 200 targets in the headline setting. Smaller gains can be missed by chance |
| With 934,057 items of width 64 and 4,096 positives plus 4,096 negatives per step, a fused kernel took 17 ms per step, or 38 ms with a guard and no detector. The unsharded collection took 393 ms, because its gradients are dense. | `cost` | Train on a sharded model in one process, with fused optimizers |

The `intervals` figures assume two detectors that agree on about half the targets, and that targets are independent. Targets in one stream are not, so real intervals will be wider. `cut` simulates one rank, 20 targets per seed, seeds 0 and 1. The `cost` figures are for lookups and embedding updates only, without the towers, and were taken while other work ran on the machine. They are not overhead claims.

`zeros` scores the guard's view of one rank in windows of 98,304 lookups, with thresholds from days 31 to 45. With the new rule tried in a copy of `scoring.py`, `zeros 0` flagged no row at 0, and its results for popularity and surge did not change. The existing scoring tests passed.

The dot product's settings were chosen among six by HR@100 on streams 100 to 102, without looking at attacks. The rule for attack success (a rise of 0.01, for half of the targets) was fixed after seeing earlier trials on streams 103 to 106 and one run of `lift 103`, and before running `lift 104` to `lift 109`. Streams 104 to 106 are therefore not entirely new to it. Of the three new ones, 107 to 109, 32 of 48 targets passed at 3%.

An earlier version of this file reported uneven attack success, from 0.000 to 0.340. That came from the two-tower model, trained on only part of the events. A review showed that the effect nearly vanished with all of them, and that the model did not beat a popularity ranking.

## Where the numbers in the design come from

The design's Yambda figures, fake-user shares and filler counts were not checked again here. No paper is cited in this file or in the plan, because none could be opened.

## Still unknown

- **Yambda-50M:** `huggingface.co` and `arxiv.org` are blocked where this research ran. Not verified: file layout, columns, time units, number of days, license text, and whether listens can be ordered exactly in time. The loader gets its own plan once these can be read.
- Whether real listening data has as many surges as the synthetic stream. The recall figures above depend on that.
- Whether the headline setting will count as effective in the default run. The 57% above has a 95% interval of 0.41 to 0.72, and the rule asks for 50%.
- Attack success on popular and new targets. The probe covers only rare and medium ones. A review found 28 of 32 successful at 3% on two streams.
- How recall and attack success on new targets change with the group's new definition. Neither was measured for it.
- Whether Yambda gives release dates. If it does not, items new to the data cannot be told from old items seen for the first time.
- How attack success depends on the model. Only two were tried.
- Whether the synthetic result at 10 flags per million carries over to Yambda. If it does, no detector may pass, and the design already says what the release does then.
- How wide the intervals are with 20 streams, and whether 20 are enough. The default run will show it.
- Whether replay gives exactly the rows a guard passes on with more than one rank. With one rank it does: `test_guard_reports_what_replay_scores`.
- Time per step on a GPU.
