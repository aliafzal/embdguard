# Which detector to build

**Question:** which of the design's detectors can beat both baselines at 10 flags per million lookups?

**Answer:** none of those that count lookups or users of an item. Counting how many of an item's users are *new accounts* does, on synthetic data, and has two clear limits: accounts first used 14 windows in advance, two weeks on this stream, and real campaigns that bring many new users to one item.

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
| Accounts first used 7 days before their first lookup in the attack are never found with an age of 7 windows, and always with 14. At 14 days or more, neither finds any. `Surge` is not affected by this. | `aged`, 200, 201, 204, 205 | An attacker who prepares 688,128 pairs ahead, two weeks here, is not seen. Say so wherever a result is shown |
| Harmless campaigns, in which 20 to 200 real new users come for one item within a week, cost recall at 10 flags: with an age of 14, on four streams, 83% to 100% with 40 campaigns in 80 days, 17% to 83% with 200, and 0% with 400. At 100 flags recall stayed at 100%. | `campaigns`, 204 to 207 | The benchmark must report this beside the headline |

An age of 14 windows was chosen over 7 because it takes a week more to evade, although 7 did better with many campaigns. Both found every target on streams 200 to 203.

The age is counted in pairs. On a platform with ten times the traffic, 14 windows of 49,152 pairs last 1.4 days, not two weeks. So the window has to be set to about a day of one's own traffic, and the limit has to be stated in pairs.

100% recall on synthetic data mostly shows that this attack is easy to see once accounts have an age. It does not predict recall on real data.

`arrivals` was first run on streams 200 to 203 with an earlier version of the script. The review ran the committed one on 200 to 205, with the same result.

## How a guard can read users and items together

| Finding | How it was checked |
|---|---|
| A row record of one table does not say which user an item was looked up for, so a new input is needed. | `LookupRecord` in `observe.py` |
| Forward hooks on a sharded collection do see every batch under `TrainPipelineSparseDist`, with that batch's IDs. The pipeline replaces the module's `forward` with a `PipelinedForward`, but PyTorch still runs the hooks around it. An earlier version of this file said the opposite, from reading the source only. | Ran 7 batches with torchrec 1.9.2, one CPU process: a pre-hook and a hook each fired 7 times, in order. Other pipelines were not tried |
| A collection's input does not say which feature is the user, or which items are negatives. | It is a `KeyedJaggedTensor` with feature names only |
| `all_to_all_single` works over gloo on CPU with a different number of rows per rank, zero included. | Ran with three processes on torch 2.14.0 |

So a hook would see the batches, but not know what is in them. The training loop should hand the guard its pairs. That is one more line for the user, and negatives stay out. The user can forget the line, or call it on one rank only, so the guard must check that every rank called it before every step.

Per user, the first window must be known across all ranks. If each rank sent only its top items, as `combine` does, an item with 20 young users could be cut on every one of 128 ranks. Sending each pair to the rank that owns the user, and then the counts to the rank that owns the item, gives exact counts. A pair is 16 bytes, so 2,048 pairs per rank and step are 32 KB.

## Thresholds and training for this detector

| Finding | How it was checked |
|---|---|
| `choose_threshold` at commit 89bea99 stops with an error if the tuning period has no entries, and takes the lowest score if there are fewer than the allowance. The new detector passes on only rows above 0, so it could stop training, or get a higher threshold than with its zeros kept. | Read, and shown by its tests |
| Reading missing entries as zeros solves both, and leaves the replay's other results alone. | Tried in a copy: of the scoring and replay tests, 54 pass, and the 2 that fail are the ones that state the old rule |
| `Trainer` refuses a stream with prepared accounts if its checkpoint is at the start of the attack. With the checkpoint 7 or 21 days earlier it accepts the stream, and its clean model is the same, bit for bit. | Stream 200, model seed 0, one medium target, 150 fakes that each looked up one filler on that earlier day |

In that trial the target's HR@100 rose by 0.045 without preparation. With 7 days it rose by 0.075 or 0.044, depending on the draw of the first fillers. One target says nothing about whether preparation helps an attack.

## Still unknown

- How many real users are new in Yambda, whether they come for the same items, and whether first appearance in the data says anything about an account's age. The design says that few are new, which was not checked again. `huggingface.co` and `arxiv.org` are blocked where this research ran.
- Earlier work on account age as a signal. None could be opened, so none is cited, and no novelty is claimed.
- Popular and new targets, other fillers, and attacks of 1 or 30 days. The benchmark covers them.
- What finds accounts made well in advance. `Surge` at 100 flags does, at 3% fake users.
- Whether an attack still lifts its target when 1% of users are replaced each day. Task 1 of the plan measures it.
- Drift of the weights as a signal. It was not tried, because it needs a model trained per target.
- Cost of the exchange on GPUs and with many ranks.
