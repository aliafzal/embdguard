# New-account detector: implementation plan

**Goal:** a detector that names items reached by unusually many new accounts, that runs on plain and sharded models, and is measured against both baselines, limits included.

**Architecture:** the training loop hands the guard each batch's (user, item) pairs. Every pair goes to the rank that owns the user, which knows when that user was first seen. Counts per item then go to the rank that owns the item, which scores it. The benchmark runs the same code in one process.

**Tech stack:** as in the benchmark plan. No new dependency.

**Spec:** `docs/design/2026-12-29-foundation.md`, "Detectors". **Evidence:** `docs/research/detectors.md`; the script beside it holds a working prototype.

**Start after** task 6 of the benchmark plan.

## Global constraints

- The pass mark, the budgets and the headline setting do not change.
- The benchmark and the guard share the counting and scoring code. No second copy.
- Settings come from the research: windows of 49,152 pairs, an age of 14 windows, a floor of 0.05. Do not tune them on streams 0 to 19.
- Synthetic results are labelled synthetic and stay out of the README.
- Every report of this detector shows its two limits: prepared accounts and campaigns.
- The age is a number of pairs, 14 windows of 49,152 or 688,128 in all. It is two weeks only at the synthetic stream's 50,000 a day. Wherever the limit is stated, state it in pairs first.
- `import embedguard` and `import embedguard.benchmark` work without TorchRec.

## Not in this plan

- Distinct users and sustained surge. They did not beat `Surge` at 10 flags per million.
- Drift and `read_rows`. Decide after this plan's results, in a plan of its own.
- Saving the detector's memory in a checkpoint. After a restart it warms up again, and says so.
- Yambda (step 4b). Overhead figures and the README's results (step 6).

## Review focus

1. A pair is counted once per window, however often it occurs and on whichever ranks. (Task 2)
2. If any rank skips `record_pairs` before any step, every rank raises an error. It never reports "no alerts". (Task 3)
3. During warm-up every user looks new. No alert is raised, and the state is visible. (Tasks 2 and 3)
4. A failure on one rank raises on all, and none hangs. (Task 3)
5. The stream has new real users, so the detector is not helped by their absence. (Task 1)
6. Fake users stay a share of the *active* users when accounts come and go. (Task 1)
7. The report shows where the detector fails. (Task 4)
8. A quiet calibration gives a threshold of 0. It neither stops training nor leaves a detector that can never alert. (Tasks 2 and 3)

## File structure

```
src/embedguard/
  pairs.py                     counting pairs across ranks, and the score (task 2)
  detectors/new_accounts.py    alerts (task 3)
  guard.py                     record_pairs (task 3)
  benchmark/streams.py         arrivals and campaigns (task 1)
  benchmark/attacks.py         prepared accounts (task 1)
  benchmark/training.py        checkpoints before the first prepared event (task 1)
  benchmark/scoring.py         a threshold when few rows are suspicious (task 2)
  benchmark/replay.py, __main__.py   scoring from pairs, limits in the report (task 4)
```

### Task 1: New real users, prepared accounts and campaigns

**Files:** Modify `benchmark/streams.py`, `attacks.py`, `training.py`, `replay.py`; Test `tests/test_benchmark_streams.py`, `test_benchmark_attacks.py`, `test_benchmark_training.py`

**Produces:**

```python
class Events:           # one new field
    active_users: int   # users active at any time; n_users counts every account there ever was
class SyntheticConfig:  # two new fields
    arrivals: float = 0.01      # share of active users replaced by new accounts each day
    campaigns: int = 0          # over the whole stream
class Attack:           # one new field
    prepared: int = 0           # days before `start` on which the accounts are first used
class AttackSetting:    # the same field
    prepared: int = 0
```

- [x] Arrivals follow `with_arrivals` in the probe: an account ends at a random time, and a new one goes on with the same tastes and activity. Times, items and negatives equal those of `arrivals=0` with the same seed, so draw the arrivals from a generator of their own.
- [x] A campaign follows `with_campaigns`: 20 to 200 real new users, within 7 days, each look up one item once, plus 30 proportional items. The item is drawn in proportion to popularity. Campaign users are real: they are not in the mask of fake events. `active_users` does not include them.
- [x] `inject` takes `share` of `active_users`, and so does everything else that turns a share into a number. With `n_users`, 3% would be about 270 fakes instead of 150.
- [x] With `prepared`, each fake user also looks up one filler on day `start - prepared`, chosen from what was public then. It never looks up the target before `start`. Raise `ValueError` if that day is before day 0. Replay takes its history from before the attack out of the attacked stream then, because the two streams no longer agree up to `start`.
- [x] Training restarts prepared attacks from an earlier checkpoint. `success_table` makes one `Trainer` per pair of `days` and `prepared`, with `start=ATTACK_START - prepared` and the same `end`. The first prepared event falls on that day, so the check that the streams agree up to the checkpoint stays as it is. The clean model does not depend on where the checkpoint was, so `quality` still has one row per duration, computed once.
- [x] Attack success and quality use only real users with an event in the 7 days before the time of measurement. Accounts that have ended would otherwise dilute both.
- [x] Write the failing tests:

```python
def test_arrivals_change_only_the_users(): ...
def test_arrival_rate():            # 1% of 5,000 users over 80 days: 4,000 new accounts, within 5%
def test_account_that_ended_never_returns(): ...
def test_share_counts_active_users():   # 3% of 5,000 is 150 with any arrival rate
def test_campaign_users_are_not_fake(): ...
def test_prepared_accounts_are_seen_early_and_spare_the_target(): ...
def test_prepared_accounts_use_no_later_information(): ...
def test_ended_accounts_do_not_count_for_success(): ...
def test_success_of_prepared_attacks():
    # success_table with prepared=0 and prepared=7 on a small stream: both give a finite rise,
    # and the clean models of the two trainers are equal, bit for bit
```

- [x] Verify: run the default benchmark again. State in the pull request whether the headline setting is still effective and whether the model still beats popularity, beside the earlier values. If the setting is no longer effective, add needs-owner and do not change `arrivals` to repair it.
- [x] Commits: `Let real accounts come and go in the synthetic stream`, `Add prepared accounts and harmless campaigns`

### Task 2: Count new accounts per item

**Files:** Create `src/embedguard/pairs.py`; Modify `benchmark/scoring.py`; Test `tests/test_pairs.py`, `tests/test_benchmark_scoring.py`

**Produces:**

```python
WINDOW_PAIRS, AGE, FLOOR = 49_152, 14, 0.05

@dataclass(frozen=True)
class ItemScores:               # one closed window, the same on every rank
    index: int                  # 0 for the first window
    rows: torch.Tensor          # highest score first, ties by row number
    scores: torch.Tensor
    users: torch.Tensor         # distinct users of each row
    young: torch.Tensor         # of those, first seen in this window or the AGE - 1 before
    n_pairs: int                # recorded in the window, duplicates included

def surprise(count, expected): ...   # tensors; the formula of the benchmark's Surge

class NewAccounts:
    def __init__(self, window_pairs=WINDOW_PAIRS, age=AGE, slots=2**22, keep=1_000, group=None): ...
    def add(self, users: torch.Tensor, rows: torch.Tensor, error: str | None = None) -> ItemScores | None: ...
        # None while the window is open
    @property
    def warm(self) -> bool: ...      # at least `age` windows are closed
```

- [x] `add` is a collective call. It first shares an error flag, as `combine` does. Move `_raise_if_any_failed` and `_gather` out of `sync.py`'s private names if both need them.
- [x] Each pair goes to rank `_mix(user, 0) % world_size` with `all_to_all_single`: first the numbers of pairs, then the pairs. Without a group, or with one rank, nothing is sent.
- [x] A window closes at the first `add` after which it holds at least `window_pairs` pairs over all ranks. All pairs of that call belong to it. Every rank learns the total from an `all_reduce`, so all close it together.
- [x] The owner of a user keeps the window's distinct pairs, and the window in which each user was first seen, in an `int32` tensor of `slots` entries addressed by a second mix of the user. Users who share a slot share the earlier window, so a collision can hide a new account but never invent one. The docstring says to have at least eight slots per user a rank owns.
- [x] On closing, owners send (item, users, young) to rank `_mix(item, 1) % world_size`, which adds them up. The score is `surprise(young, max(users * Y / U, FLOOR))`, with `Y` and `U` summed over all items and ranks, and 0 if `young` is not above that. Each rank then shares its `keep` best rows above 0, and the best `keep` of all are returned.
- [x] Rows that score 0 are therefore missing from the result, so `choose_threshold` must read missing entries as zeros: if there are fewer entries than the allowance, the threshold is 0, also if there are none. This replaces its rule that the lowest score is the threshold when all entries fit, and its error for an empty period. An allowance below 1 still gives `None`. The guard and the benchmark both call this one function. Popularity and surge do not change, because replay keeps rows that score 0. Update the two tests that hold the old rule, `test_threshold_is_the_lowest_score_if_all_entries_fit` and the last case of `test_scores_must_be_complete`.
- [x] Refuse users and rows of different lengths, floating point values and negative IDs with `ValueError`.
- [x] Write the failing tests:

```python
def test_counts_match_a_plain_python_version(): ...  # random pairs, several windows
def test_pair_repeated_in_a_window_counts_once(): ...
def test_user_is_young_for_age_windows():   # young in windows k to k + 13, not in k + 14
def test_ranks_agree_with_one_process():
    # run_ranks with 2 and 3 ranks, the same pairs dealt out unevenly, one rank with none:
    # every rank returns exactly what one process returns
def test_pair_seen_on_two_ranks_counts_once(): ...
def test_collision_never_makes_a_user_young(): ...   # slots=8
def test_error_on_one_rank_raises_on_all(): ...
def test_surprise_equals_the_benchmarks_surge(): ...
# in test_benchmark_scoring.py
def test_threshold_is_zero_if_entries_do_not_fill_the_allowance(): ...  # none, and one at 0.7
def test_threshold_does_not_depend_on_whether_zeros_are_kept(): ...
```

- [x] Verify: 49,152 pairs in 24 calls, with 50,000 items, take under 1 second in one process.
- [x] Commit: `Count new accounts per item across ranks`

### Task 3: The detector and `record_pairs`

**Files:** Create `detectors/new_accounts.py`; Modify `guard.py`, `detectors/__init__.py`, `examples/sharded.py`; Move `detectors/temporal_access.py` to `experimental/detectors/`; Test `tests/test_new_accounts.py`, `tests/test_sharded_guard.py`, and the tests that import the moved detector

**Produces:**

```python
class EmbedGuard:
    def record_pairs(self, table: str, users: torch.Tensor, rows: torch.Tensor) -> None: ...

class NewAccountDetector(BaseDetector):
    needs = frozenset({"pairs"})
    def __init__(self, table: str, threshold: float | None = None, budget: float = 10,
                 calibration: int = 14, **counting): ...
```

- [ ] `record_pairs` is called before `guard.step()`, with the positives of the batch whose update has just finished, one user per row. It keeps a copy and never raises on a sharded model; the next check raises instead. It refuses what `NewAccounts.add` refuses, and rows at or above the table's `num_embeddings`. (A sharded collection has no `embedding_bag_configs()` in torchrec 1.9.2, but holds the configurations in `_table_name_to_config`.) With a pipeline that looks ahead, the loop must pass the finished batch, not the one just loaded. The docstring says so.
- [ ] `needs` may now hold "pairs", which a sharded model offers too. Update `BaseDetector` and `_check_needs`. `add_detector` refuses a `table` that is not watched.
- [ ] Every rank calls `record_pairs` at least once before every `step()`, for each table that a detector needs pairs of. A rank without positives in a batch passes empty tensors. `step()` notes on each rank whether the call was made, also on the steps between two checks. If one was missing, on any rank and at any step since the last check, the next check raises `RuntimeError` on every rank and names the table and `record_pairs`. The missing call is passed on as the `error` of `NewAccounts.add`, so no rank is left waiting. The docstring warns not to put the call under `if rank == 0`.
- [ ] Alerts carry the step at which the window closed, `row_id`, the score, and the numbers of users and new accounts. The message states these numbers and no probability. One alert per row and window.
- [ ] A given `threshold` starts after `age` windows. Without one, the threshold comes from the next `calibration` windows, by `choose_threshold` with `budget`. Its allowance counts two lookups per pair, as in the benchmark; say so. An attack during calibration raises the threshold: the docstring warns of it. If the threshold is 0, only rows above 0 are flagged. The allowance uses `window_pairs`, not the pairs a window holds beyond it, so that it is known in advance. Import `scoring` inside the function, so that detectors do not load the benchmark.
- [ ] Without a given threshold, creating the detector raises `ValueError` if that allowance is below 1, because no threshold could then be chosen, or above `keep`, because missing entries could then be rows that were cut instead of zeros. The message gives the smallest `calibration` that works, or the `keep` needed.
- [ ] Until then `check` returns no alert, and `detector.state` is "warming up", "calibrating" or "watching". Warn once, on global rank 0, that nothing is detected yet and for how many pairs. The same warning says how many pairs the age covers, `age * window_pairs`, and that accounts used for longer than that before an attack are not seen.
- [ ] The docstring says that `window_pairs` should be about a day of the user's own positives, over all ranks. With the default, 14 windows are 1.4 days at 500,000 positives a day, and an attacker need only prepare that far ahead.
- [ ] `TemporalAccessDetector` moves to `embedguard.experimental`, because the design found that it does not work and its successor is not built. README and docstrings follow.
- [ ] Write the failing tests:

```python
def test_target_of_new_accounts_is_named(): ...      # plain model, small windows
def test_item_that_surges_among_old_users_is_not_named(): ...
def test_no_pairs_raises(): ...                       # plain, and on all of 2 ranks
def test_rank_that_passes_empty_pairs_is_fine(): ...
def test_rank_that_never_calls_raises_on_all(): ...
def test_skipped_step_within_an_interval_raises(): ...    # check_interval=10, one call missing
def test_quiet_calibration_gives_a_threshold_of_zero():
    # no new account during calibration: no error, and a target attacked later is named
def test_settings_without_an_allowance_are_refused(): ...   # window_pairs=1000; and keep too low
def test_warning_states_the_age_in_pairs(): ...
def test_no_alert_and_a_warning_during_warm_up(): ...
def test_threshold_equals_choose_threshold(): ...
def test_all_ranks_raise_the_same_alerts(): ...       # 2 ranks, table-wise and row-wise
def test_bad_pairs_on_one_rank_raise_on_all(): ...
def test_batch_memory_can_be_reused(): ...
```

- [ ] Verify: `examples/sharded.py` calls `record_pairs` and still runs under `torchrun`.
- [ ] Commits: `Hand the guard its user and item pairs`, `Detect items reached by many new accounts`, `Move the temporal detector to experimental`

### Task 4: Measure it

**Files:** Modify `benchmark/replay.py`, `__main__.py`, `docs/ROADMAP.md`, `README.md`; Test `tests/test_benchmark_replay.py`, `test_benchmark_command.py`

**Produces:**

```python
class PairScorer(Protocol):     # beside RowScorer
    name: str
    def windows(self, events: Events, start: int, end: int) -> Scores: ...
        # positions of events; feeds the events before `end` in order, and scores from `start`
```

- [ ] `NewAccountScorer` wraps `NewAccounts` in one process, in steps of 2,048 pairs. Its windows are aligned with the replay's, so both kinds of detector have the same number of lookups and the same allowance. A period does not start at a multiple of 49,152 pairs, so each period gets a run of its own, which leaves out the first `start % 49_152` pairs of the stream. This is a guard that was attached less than one window late. `start` is the replay's, a multiple of 2,048. State in the report that it reads pairs, which the guard gets in full, while the others read the guard's view.
- [ ] The state at the start of the attack is computed once per stream and copied for each target, unless accounts were prepared earlier.
- [ ] `recall_table` accepts both kinds. Thresholds, flag limits, credit and intervals are those of the baselines.
- [ ] The default run adds the settings `prepared=7` and `prepared=21`, and the headline setting again on streams with 40 and with 200 campaigns, with one target per group and stream. The report has a section "Where this detector fails", which holds these rows whatever they show, next to the headline. A detector that passes is reported as "passes on synthetic data, for accounts first used less than 688,128 pairs, 14 days of this stream, before".
- [ ] Refuse negative scores of a `RowScorer` in the same place as NaN, before `keep` is applied.
- [ ] Write the failing tests:

```python
def test_scorer_equals_the_guard():
    # EmbedGuard with record_pairs on a small stream: scores per window equal NewAccountScorer's
def test_copied_state_equals_a_full_run(): ...
def test_new_account_scorer_finds_a_known_target(): ...     # 1% fakes at budget 100, small stream
def test_long_prepared_accounts_are_missed(): ...           # 21 days: found neither at 10 nor 100
def test_limits_are_in_the_report(): ...
def test_negative_score_outside_keep_is_refused(): ...
```

- [ ] Expected, from the probe on other streams: recall near 1 at 10 flags in the headline setting, 0 for `prepared=21`, and between 0.1 and 0.9 with 200 campaigns. A very different result is a reason to look for a mistake, not to change a setting.
- [ ] Verify: `--quick` still takes under 2 minutes in CI. State in the pull request how long the default run took and everything it found.
- [ ] README: describe the detector, `record_pairs`, the warm-up and the two limits. Give the age in pairs, and say how to set `window_pairs` for one's own traffic. Publish no recall figure.
- [ ] Commits: `Score detectors that read user and item pairs`, `Report where the new-account detector fails`
