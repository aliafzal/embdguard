# Whether to build a drift detector

**Question:** does the movement of an item's row in the embedding table name attacked items, above all where the new-account detector fails?

**Answer:** yes, if a row must drift in each of three windows in a row. With 3% fake users that found 76% of targets at 10 flags per million lookups when the whole table could be read, and 61% on only the rows a guard could read. The pass mark is 50%. It is still not built for 0.1.0. The new-account detector finds every target in that setting. Where that one finds none, with accounts prepared 21 days before, drift on a guard's rows found 47%, and with 200 harmless campaigns 69% against 42%. But it needs weights read from every kind of shard, and the evidence is one small model on synthetic data. Measure it on real data (roadmap step 4b), then decide again.

Checked on 2026-12-31 with Python 3.13, torch 2.14.0, fbgemm-gpu 1.9.0 and torchrec 1.9.2, on a 4-core machine without a GPU. The package code was that of commit 458680e. Every number comes from [`drift_probe.py`](drift_probe.py), on **synthetic data only**. They guide the plan. They are not results, and must not appear in the README.

## How it was measured

The benchmark's default stream, attacks, model, thresholds and flag limits, with 30 proportional fillers over 7 days, on 6 rare and 6 medium targets per stream. The model was trained once per attacked stream, with model seed 0. The item table was read after every window of 49,152 positives.

Most scores compare a row with 200 rows for which a fit predicts a similar value, in robust deviations, over the last 1 or 3 windows:

- **Drift, by past lookups:** how far the row moved, against rows with as many lookups before. This is the design's detector 4.
- **Drift, by past and present:** the same, but the lookups in the window count in the prediction too. What is left is movement that lookups do not explain.
- **Sideways:** the same for the part of the movement at right angles to the row, which changes who the item is recommended to.
- **Surge x sideways:** the surge score times the sideways score.
- **Lookups, by past lookups:** the control. The formula of the first score, applied to lookups and not to weights.
- **Lowest of 3:** a score is computed for each of the last three windows, and the lowest counts. The row must stand out in all three. *Drift* here is drift by past lookups over one window. The controls do the same with lookups and with surge.
- **Movement:** the plain length of the movement, compared with nothing. Its control is the popularity baseline.

**In a guard's view** a score uses only what a guard could have: the counts it passes on, and the weights of rows passed on in that window and in the one before. Without the earlier reading there is nothing to measure the movement from. The other scores read the whole table and all lookups.

The first version of this file had no score that lasts over several windows, and concluded that drift misses the pass mark. The review found the lowest of 3 and plain movement, on streams 220 and 222 to 227, after trying 13 more scores. So these streams no longer count as a test. The guard's view was written and tried on streams 220 and 221. Then the script was frozen and run on streams 240 to 245, which had not been used before. The benchmark's own streams, 0 to 19, were not used.

## Findings

Targets found on streams 240 to 245, or 240 to 243 for 1%. Each cell is at 10 flags, then at 100. Windows in brackets:

| Score | 3%, of 72 | 3%, prepared 21 days, of 72 | 3%, 200 campaigns, of 72 | 1%, of 48 | 1%, prepared 21 days, of 48 |
|---|---|---|---|---|---|
| Drift, by past lookups (1) | 20, 70 | 17, 71 | 18, 66 | 1, 17 | 0, 18 |
| Drift, by past lookups (3) | 16, 71 | 9, 68 | 8, 71 | 1, 20 | 0, 17 |
| Drift, by past and present (1) | 0, 0 | 0, 0 | 0, 0 | 0, 1 | 2, 3 |
| Drift, by past and present (3) | 0, 0 | 0, 1 | 0, 4 | 0, 0 | 0, 1 |
| Sideways (1) | 0, 0 | 0, 0 | 0, 0 | 0, 1 | 0, 2 |
| Sideways (3) | 0, 0 | 0, 0 | 0, 2 | 0, 0 | 0, 0 |
| Surge x sideways (1) | 5, 32 | 10, 43 | 9, 45 | 0, 35 | 2, 34 |
| Surge x sideways (3) | 0, 71 | 0, 72 | 0, 72 | 0, 15 | 0, 13 |
| Movement (1) | 25, 62 | 42, 65 | 26, 62 | 0, 26 | 2, 28 |
| Lowest of 3: movement | 20, 62 | 8, 51 | 27, 67 | 8, 31 | 11, 27 |
| **Lowest of 3: drift** | 55, 71 | 43, 71 | 49, 71 | 5, 34 | 4, 27 |
| Control: lookups, by past lookups (1) | 0, 72 | 0, 71 | 0, 69 | 0, 13 | 0, 4 |
| Control: lookups, by past lookups (3) | 0, 71 | 0, 70 | 0, 61 | 0, 0 | 0, 0 |
| Control: lowest of 3: lookups | 0, 72 | 0, 72 | 0, 60 | 0, 16 | 0, 11 |
| Control: lowest of 3: surge | 0, 72 | 0, 72 | 0, 71 | 0, 7 | 0, 9 |
| Guard's view: movement (1) | 30, 61 | 20, 63 | 36, 66 | 6, 30 | 5, 25 |
| Guard's view: lowest of 3: movement | 18, 62 | 8, 62 | 24, 69 | 14, 37 | 6, 32 |
| **Guard's view: lowest of 3: drift** | 44, 71 | 34, 69 | 50, 71 | 11, 40 | 3, 33 |
| Guard's view, control: lowest of 3: lookups | 0, 70 | 0, 71 | 0, 64 | 0, 12 | 0, 12 |
| Popularity, in the guard's view | 0, 0 | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| Surge, in the guard's view | 0, 72 | 0, 72 | 0, 72 | 0, 4 | 0, 2 |
| New accounts, all pairs | 72, 72 | 0, 0 | 30, 72 | 48, 48 | 0, 0 |

- **Sustained drift passes 50% in all three 3% cases when it reads the whole table:** 76%, 60% and 68%.
- **On a guard's rows it passes in two of three:** 61%, 47% and 69%. The miss is with prepared accounts, the case it would be built for. 34 of 72 is too close to half to say on which side the true share lies.
- **It differs much by stream.** On a guard's rows it found 6 to 9 of 12 targets at 3%, and 4 to 7 when prepared.
- **The signal comes from the weights.** At 10 flags, every control and both baselines found nothing in any case.
- **Plain movement is less steady.** With the whole table it passes only when prepared, with a guard's rows only with 200 campaigns.
- **With 1% fake users no weight score comes near 50% at 10 flags.** At 100 flags, sustained drift on a guard's rows found 40 of 48, and 33 of 48 when prepared. Surge found 4 and 2, and new accounts none of the prepared ones. That is the strongest reason to look again.
- **At 100 flags and 3%, drift adds nothing,** because surge finds every target there.
- **Movement that lookups do not explain is useless alone.** An attacked row moves about as far as any row looked up that often.

## Why it is not in 0.1.0

1. The design asks for one detector that passes. New accounts does in the headline setting, with 100% against 61%.
2. At the pass mark's budget, drift on a guard's rows would add most in two cases at 3%. With prepared accounts it found 47%, against none. With 200 harmless campaigns it found 69%, against 42%, but at 100 flags new accounts finds every target there. This is a real gain. It rests on synthetic campaigns and attackers, and nobody knows yet how common either is.
3. A guard would need `read_rows` for each kernel, a copy of the candidates' weights from the window before, and for column-wise shards a sum of squares over ranks. It could not read cached or key-value tables at all.
4. How far a row moves depends on the optimizer and the learning rate. Only one of each was tried.

None of these is final. If real data shows prepared accounts to be a real gap, or drift does better there, it is the first detector to add.

## A mistake that was corrected

The first version of the control, lookups by past lookups, found up to 9 of 12 targets at 10 flags, as many as at 100. Many rows have the same number of lookups, so the spread of some groups was 0 and any difference looked enormous. The spread of counts is now at least the noise of a Poisson count. Drift was not affected: its lowest spread on stream 221 was 0.21. The script now stops if one comes near 0.

## Still unknown

- Another model, optimizer or learning rate. A second model seed was tried only in review, on streams 222 to 224 with the whole table: the lowest of 3 found 28 of 36 targets at 3%, and 24 of 36 when prepared.
- Whether a guard that remembers the weights of more rows, or another number of windows than three, does better. Neither was tuned.
- What a guard over several ranks reads. The view here is that of one rank. More ranks pass on more rows.
- Popular and new targets, other fillers, and attacks of 1 or 30 days.
- Real data. `huggingface.co` and `arxiv.org` are still blocked where this research ran, so no paper is cited and no novelty is claimed.
- Whether a score trained on several of these signals would pass. Tuning one on synthetic data would mostly learn how that data was made.
