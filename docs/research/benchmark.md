# Benchmark design

**Question:** can the benchmark in the design be run at a reasonable cost, and does it measure what it claims to?

**Answer:** yes for the scoring and the synthetic part, with the changes below. The Yambda part is not settled, because its documentation could not be opened (see "Still unknown").

Checked on 2026-12-31 with Python 3.13, torch 2.14.1, fbgemm-gpu 1.9.0 and torchrec 1.9.2 from PyPI, on a 4-core machine without a GPU. Every number comes from [`benchmark_probe.py`](benchmark_probe.py), on **synthetic data only**: 5,000 users, 50,000 items, 3 million events over 60 days, 600 natural surges. They guide the plan. They are not results, and must not appear in the README.

## Findings

| Finding | Command | What it means for the plan |
|---|---|---|
| Detectors that read only rows can be scored by replaying lookups, without training a model. 960 attacked streams, each scored for two detectors at two budgets, took under 35 s on one core. | `replay 0`, `replay 1` | Score by replay. Train only to measure attack success |
| Restarting from a checkpoint taken at the start of the attack gives exactly the same weights as training straight through. The 7-day window took 1 to 2 s. | `lift` | Train the time before the attack once, then only the attack window per target |
| With 3% fake users over 7 days, surge found every rare and medium target at 100 flags per million lookups, and none at 10. | `replay` | The pass mark's budget is hard here: natural surges fill it. Report all three budgets |
| That did not change with windows of 100,000 to 690,000 lookups. | `windows` | Window size does not explain it |
| At 0.5% and 1% fake users, surge found at most 12% of targets in any group, even at 100 flags. Popularity found none in any setting. | `replay` | Expect misses, and publish them |
| Attack success is uneven. With 3% fake users, HR@100 rose by 0.000 to 0.340 over six targets. HR@10 stayed at 0. With 1%, neither moved. | `lift 0.03`, `lift 0.01` | Measure success on many targets. HR@10 alone would call every setting ineffective |
| With 200 targets, a 98.3% interval for the difference of two recalls is about 0.18 wide. It lies above zero in 94% of trials for recalls of 0.60 and 0.45, and in 60% for 0.50 and 0.40. With 100 targets: 60% and 32%. | `intervals` | Use 200 targets in the headline setting. Smaller gains can be missed by chance |
| With 934,057 items of width 64 and 4,096 positives plus 4,096 negatives per step, a fused kernel took 17 ms per step, or 38 ms with a guard and no detector. The unsharded collection took 393 ms, because its gradients are dense. | `cost` | Train on a sharded model in one process, with fused optimizers |

The `intervals` figures assume two detectors that agree on about half the targets. The `cost` figures are for lookups and embedding updates only, without the towers, and were taken while other work ran on the machine. They are not overhead claims.

An earlier version of the `lift` script, with other fillers for half the targets and another starting model, showed almost no rise at 3%. So a single run says little about a target.

## Where the numbers in the design come from

The design's Yambda figures, fake-user shares and filler counts were not checked again here. No paper is cited in this file or in the plan, because none could be opened.

## Still unknown

- **Yambda-50M:** `huggingface.co` and `arxiv.org` are blocked where this research ran. Not verified: file layout, columns, time units, number of days, license text, and whether listens can be ordered exactly in time. The loader gets its own plan once these can be read.
- Whether real listening data has as many surges as the synthetic stream. The recall figures above depend on that.
- Whether the attack works on a well-trained model. The model in the probe is small, was trained on about 1.2 million of the 2.25 million earlier events, and was not compared with a simple popularity ranking.
- Whether the synthetic result at 10 flags per million carries over to Yambda. If it does, no detector may pass, and the design already says what the release does then.
- Whether replay gives exactly the rows a guard records. Task 5 of the plan tests this.
- Time per step on a GPU.
