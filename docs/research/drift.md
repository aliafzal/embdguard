# Whether to build a drift detector

**Question:** does the movement of an item's row in the embedding table name attacked items, above all where the new-account detector fails?

**Answer:** not well enough. With 3% fake users, the best score found 29% of targets at 10 flags per million lookups, 18% if the accounts were prepared 21 days before, and 31% with 200 harmless campaigns. The pass mark is 50%. A guard would do no better, because the test let drift read the whole table. It is not built for 0.1.0.

Checked on 2026-12-31 with Python 3.13, torch 2.14.0, fbgemm-gpu 1.9.0 and torchrec 1.9.2, on a 4-core machine without a GPU, at commit 458680e. Every number comes from [`drift_probe.py`](drift_probe.py), on **synthetic data only**. They guide the plan. They are not results, and must not appear in the README.

## How it was measured

The benchmark's default stream, attacks, model, thresholds and flag limits, with 30 proportional fillers over 7 days, on 6 rare and 6 medium targets per stream. The model was trained once per attacked stream, with model seed 0. The item table was read after every window of 49,152 positives.

Each score compares a row with 200 rows for which a fit predicts a similar value, in robust deviations, over the last 1 or 3 windows:

- **Drift, by past lookups:** how far the row moved, against rows with as many lookups before. This is the design's detector 4.
- **Drift, by past and present:** the same, but the lookups in the window count in the prediction too. What is left is movement that lookups do not explain.
- **Sideways:** the same for the part of the movement at right angles to the row, which changes who the item is recommended to.
- **Surge x sideways:** the surge score times the sideways score.
- **Lookups, by past lookups:** the control. The formula of the first score, applied to lookups and not to weights.

Streams 220 and 221 were used to try the scores and correct the script. It was then fixed, and run on 222 to 227. Afterwards only a check for small spreads was added, and four of the runs were repeated with the same results. The rule was the design's pass mark, which was set long before. The benchmark's own streams, 0 to 19, were not used.

## Findings

Targets found on streams 222 to 227, or 222 to 225 for 1%. Windows in brackets:

| Score | 3%: at 10 flags | at 100 | 3%, prepared 21 days: at 10 | at 100 | 3%, 200 campaigns: at 10 | at 100 | 1%: at 10 | at 100 |
|---|---|---|---|---|---|---|---|---|
| Drift, by past lookups (1) | 21 of 72 | 69 | 13 of 72 | 67 | 22 of 72 | 71 | 1 of 48 | 21 |
| Drift, by past lookups (3) | 12 | 70 | 6 | 64 | 10 | 67 | 0 | 25 |
| Drift, by past and present (1) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| Drift, by past and present (3) | 0 | 0 | 0 | 1 | 0 | 3 | 0 | 1 |
| Sideways (1) | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 |
| Sideways (3) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Surge x sideways (1) | 4 | 49 | 10 | 52 | 20 | 54 | 1 | 32 |
| Surge x sideways (3) | 0 | 72 | 0 | 72 | 0 | 72 | 0 | 1 |
| Control: lookups, by past lookups (1) | 0 | 69 | 0 | 66 | 0 | 61 | 0 | 0 |
| Control: lookups, by past lookups (3) | 0 | 54 | 0 | 49 | 0 | 28 | 0 | 0 |
| Surge, in the guard's view | 0 | 67 | 0 | 64 | 0 | 63 | 0 | 0 |
| New accounts, all pairs | 72 | 72 | 0 | 0 | 12 | 72 | 48 | 48 |

- **The weights do carry something that lookups do not.** At 10 flags, drift by past lookups finds some targets on almost every stream, and the control finds none. It is too little: at most 6 of 12 targets on any one stream, and never 50% over a setting.
- **Movement that lookups do not explain is useless alone.** An attacked row moves about as far as any row looked up that often.
- **At 100 flags, drift adds little at 3%,** because surge already finds 88% to 93% of these targets. Surge x sideways over three windows found all 216, but surge needs no weights and comes close.
- **At 1%, where surge finds nothing, surge x sideways (1) finds 32 of 48 at 100 flags.** The new-account detector finds all 48, at 10 flags too, unless the accounts were prepared.

A real detector would see less. It could read only the rows the guard passes on, on every rank that holds a part of them, and could not read cached or key-value tables at all.

## A mistake that was corrected

The first version of the control found up to 9 of 12 targets at 10 flags, as many as at 100. Many rows have the same number of lookups, so the spread of some groups was 0 and any difference looked enormous. The spread of counts is now at least the noise of a Poisson count. Drift was not affected: its lowest spread on stream 221 was 0.21. The script now stops if one comes near 0.

## Still unknown

- **Accounts prepared 21 days before, with 1% fake users.** The combination was not measured. New accounts miss prepared accounts, and surge found none at 1%, so probably only the drift scores could find any.
- One model, one seed per model, one learning rate. Another model may move differently.
- Popular and new targets, other fillers, and attacks of 1 or 30 days.
- Real data. `huggingface.co` and `arxiv.org` are still blocked where this research ran, so no paper is cited and no novelty is claimed.
- Whether a score trained on several of these signals would pass. Tuning one on synthetic data would mostly learn how that data was made.
