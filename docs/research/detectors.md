# Which detector to build

**Question:** which of the design's detectors can beat both baselines at 10 flags per million lookups?

**Answer:** none of those that count lookups or users of an item. Counting how many of an item's users are *new accounts* does, on synthetic data, and has two clear limits: accounts made two weeks in advance, and real campaigns that bring many new users to one item.

Checked on 2026-12-31 with Python 3.13, torch 2.14.0, fbgemm-gpu 1.9.0 and torchrec 1.9.2, on a 4-core machine without a GPU, at commit a87a488. Every number comes from [`detectors_probe.py`](detectors_probe.py), on **synthetic data only**. They guide the plan. They are not results, and must not appear in the README.

## How it was measured

The benchmark's default stream, attacks, baselines, thresholds and flag limits, with 30 proportional fillers over 7 days, on rare and medium targets: 12 per stream, or 6 for `aged` and `campaigns`. Streams 200 to 203 were used to compare candidates, 204 to 211 to check them. The benchmark's own streams, 0 to 19, were not used.

The default stream has almost no new real users, which would make any detector of new accounts look good. So the probe replaces 1% of the users by new accounts each day, unless a row says otherwise. Items and times do not change.

The candidates, each scored per window of 49,152 positives, about a day:

- **Distinct users** (the design's detector 3): users per item against the item's history, by the formula of `Surge`.
- **Sustained surge** (detector 4): the sum, or the lowest, of the last three surge scores.
- **Young users:** an account is young if it was first seen in this window or the 6 or 13 before it. With `u` distinct users of an item, `y` of them young, and `Y` of `U` over all items, the score is the surprise of `y` against `max(u * Y / U, 0.05)`.

The first two get all positives, uncut and without negatives. That is more than the guard passes on, so it favours them.

## Findings

| Finding | Command | What it means |
|---|---|---|
| At 10 flags, with 3% fake users, distinct users found 1 of 144 targets on streams 200 to 211, and the sum of three surges none. `Surge` on the guard's view found none. | `shares` | More lookups or users per item is what natural surges look like too. Do not build these two |
| The lowest of three surges found more than `Surge` at 100 flags with 1% fake users (8% to 67% per stream, against 0% to 25%), but 2 of 144 at 10 flags with 3%. | `shares` | It misses the pass mark's budget. Not built |
| Young users found every target at 10 flags with 3% and with 1% fake users, on all twelve streams. With 0.5% it missed 1 of 144, at an age of 14 windows. | `shares` | Build this one |
| The share of real users who are new made no difference: 0%, 0.2% and 1% a day all gave 100% at 3% fake users, on six streams. | `arrivals` | The result does not come from a stream without new users |
| Accounts first used 7 days before their first lookup in the attack are never found with an age of 7 windows, and always with 14. At 14 days or more, neither finds any. `Surge` is not affected by this. | `aged`, 200, 201, 204, 205 | An attacker who prepares two weeks ahead is not seen. Say so wherever a result is shown |
| Harmless campaigns, in which 20 to 200 real new users come for one item within a week, cost recall at 10 flags: with an age of 14, on four streams, 83% to 100% with 40 campaigns in 80 days, 17% to 83% with 200, and 0% with 400. At 100 flags recall stayed at 100%. | `campaigns`, 204 to 207 | The benchmark must report this beside the headline |

An age of 14 windows was chosen over 7 because it takes a week more to evade, although 7 did better with many campaigns. Both found every target on streams 200 to 203.

100% recall on synthetic data mostly shows that this attack is easy to see once accounts have an age. It does not predict recall on real data.

`arrivals` was run on streams 200 to 203 with an earlier version of the script, with the same calculations.

## How a guard can read users and items together

| Finding | How it was checked |
|---|---|
| A row record of one table does not say which user an item was looked up for, so a new input is needed. | `LookupRecord` in `observe.py` |
| A forward hook on a sharded collection would miss batches: TorchRec's training pipelines replace `forward` of the sharded module and call `input_dist` themselves, for a later batch. | Read in torchrec 1.9.2: `ShardedModule.forward` in `distributed/types.py`, `PipelinedForward` in `distributed/train_pipeline/runtime_forwards.py`, and where `train_pipeline/utils.py` sets `child.forward` |
| A collection's input does not say which feature is the user, or which items are negatives. | It is a `KeyedJaggedTensor` with feature names only |
| `all_to_all_single` works over gloo on CPU with a different number of rows per rank, zero included. | Ran with three processes on torch 2.14.0 |

So the training loop should hand the guard its pairs. That is one more line for the user, but it cannot silently miss a batch, and negatives stay out.

Per user, the first window must be known across all ranks. If each rank sent only its top items, as `combine` does, an item with 20 young users could be cut on every one of 128 ranks. Sending each pair to the rank that owns the user, and then the counts to the rank that owns the item, gives exact counts. A pair is 16 bytes, so 2,048 pairs per rank and step are 32 KB.

## Still unknown

- How many real users are new in Yambda, whether they come for the same items, and whether first appearance in the data says anything about an account's age. The design says that few are new, which was not checked again. `huggingface.co` and `arxiv.org` are blocked where this research ran.
- Earlier work on account age as a signal. None could be opened, so none is cited, and no novelty is claimed.
- Popular and new targets, other fillers, and attacks of 1 or 30 days. The benchmark covers them.
- What finds accounts made well in advance. `Surge` at 100 flags does, at 3% fake users.
- Whether an attack still lifts its target when 1% of users are replaced each day. Task 1 of the plan measures it.
- Drift of the weights as a signal. It was not tried, because it needs a model trained per target.
- Cost of the exchange on GPUs and with many ranks.
