# Benchmark design

**Question:** can the benchmark in the design be run at a reasonable cost, and does it measure what it claims to?

**Answer:** yes for the scoring and the synthetic part, with the changes below. The Yambda part is not settled, because its documentation could not be opened (see "Still unknown").

Checked on 2026-12-31 with Python 3.13, torch 2.14.1, fbgemm-gpu 1.9.0 and torchrec 1.9.2 from PyPI, on a 4-core machine without a GPU. Every number comes from [`benchmark_probe.py`](benchmark_probe.py), on **synthetic data only**: 5,000 users, 50,000 items, 3 million events over 60 days, 600 natural surges. They guide the plan. They are not results, and must not appear in the README.

## Findings

| Finding | Command | What it means for the plan |
|---|---|---|
| Detectors that read only rows can be scored by replaying lookups, without training a model. 960 attacked streams, each scored for two detectors at two budgets, took under 35 s on one core. | `replay 0`, `replay 1` | Score by replay. Train only to measure attack success |
| Restarting from a checkpoint taken at the start of the attack gives exactly the same weights as training straight through. The 7-day window took 1 to 2 s. This was an unsharded model with a standard optimizer. A review of this file found the same for a sharded model with fused Adagrad, but only if the fused optimizer's state is restored too. | `lift`; the sharded case was reported in review | Train the time before the attack once, then only the attack window per target |
| With 3% fake users over 7 days, surge found every rare and medium target at 100 flags per million lookups, and none at 10. | `replay` | The pass mark's budget is hard here: natural surges fill it. Report all three budgets |
| That did not change with windows of 100,000 to 690,000 lookups. | `windows` | Window size does not explain it |
| How hard a budget is depends on the stream. Over ten streams with 3% fake users, surge recall ranged from 0.00 to 0.15 at 10 flags, 0.00 to 1.00 at 50, and 0.70 to 1.00 at 100. | `streams 0`, `streams 5` | Use many streams, and resample streams as well as targets |
| On a sharded model, the guard passes on only the `top_k` rows of each exchange. With the default of 1,000 and an exchange every 4,096 lookups, it kept 37% to 40% of the target's lookups at 0.5% fake users, 46% to 48% at 1%, 69% to 71% at 3% and 82% to 83% at 5%. Keeping the lowest rows or random ones among equal counts made no difference to these averages. | `cut 0.005` to `cut 0.05` | Score detectors on what the guard passes on |
| At 3% and 5%, surge at 100 flags still found every target after that cut. At 1% it found 0% or 10%, against 0% with full counts. | `cut` | The loss is not the same as lost recall, so report both |
| Seven days hold 700,000 lookups, so a budget of 1 per million allows no flag at all. | Arithmetic | Report it as not measurable |
| At 0.5% and 1% fake users, surge found at most 12% of targets in any group, even at 100 flags and with full counts. Popularity found none in any setting. | `replay` | Expect misses, and publish them |
| Attack success is uneven. With 3% fake users, HR@100 rose by 0.000 to 0.340 over six targets. HR@10 stayed at 0. With 1%, neither moved. | `lift 0.03`, `lift 0.01` | Measure success on many targets. HR@10 alone would call every setting ineffective |
| With 200 targets, a 98.3% interval for the difference of two recalls is about 0.18 wide. It lies above zero in 94% of trials for recalls of 0.60 and 0.45, and in 60% for 0.50 and 0.40. With 100 targets: 60% and 32%. | `intervals` | Use 200 targets in the headline setting. Smaller gains can be missed by chance |
| With 934,057 items of width 64 and 4,096 positives plus 4,096 negatives per step, a fused kernel took 17 ms per step, or 38 ms with a guard and no detector. The unsharded collection took 393 ms, because its gradients are dense. | `cost` | Train on a sharded model in one process, with fused optimizers |

The `intervals` figures assume two detectors that agree on about half the targets, and that targets are independent. Targets in one stream are not, so real intervals will be wider. `cut` simulates one rank, 20 targets per seed, seeds 0 and 1. The `cost` figures are for lookups and embedding updates only, without the towers, and were taken while other work ran on the machine. They are not overhead claims.

An earlier version of the `lift` script, with other fillers for half the targets and another starting model, showed almost no rise at 3%. So a single run says little about a target.

## Where the numbers in the design come from

The design's Yambda figures, fake-user shares and filler counts were not checked again here. No paper is cited in this file or in the plan, because none could be opened.

## Still unknown

- **Yambda-50M:** `huggingface.co` and `arxiv.org` are blocked where this research ran. Not verified: file layout, columns, time units, number of days, license text, and whether listens can be ordered exactly in time. The loader gets its own plan once these can be read.
- Whether real listening data has as many surges as the synthetic stream. The recall figures above depend on that.
- Whether the attack works on a well-trained model. The model in the probe is small, was trained on about 1.2 million of the 2.25 million earlier events, and was not compared with a simple popularity ranking.
- Whether the synthetic result at 10 flags per million carries over to Yambda. If it does, no detector may pass, and the design already says what the release does then.
- How wide the intervals are with 20 streams, and whether 20 are enough. The default run will show it.
- Whether replay gives exactly the rows a guard passes on. Task 5 of the plan tests this.
- Time per step on a GPU.
