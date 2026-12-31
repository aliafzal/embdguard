# Benchmark: implementation plan

**Goal:** one command that says, for any detector that names rows, how many attacked items it finds at 1, 10 and 100 flags per million lookups, and whether the attack worked at all.

**Architecture:** a stream of (time, user, item) events goes through two separate paths. *Replay* turns it into lookups and scores detectors, without a model. *Training* runs it through a sharded model in one process and measures attack success. Both use the same attacked stream.

**Tech stack:** NumPy for streams, attacks, replay and scoring, so these parts work without TorchRec. Training needs TorchRec. No new dependency.

**Spec:** `docs/design/2026-12-29-foundation.md`, "Benchmark". **Evidence:** `docs/research/benchmark.md`; the script beside it holds working prototypes.

**Start after** the sharded-observer plan is done. Task 4 below calls the row selection in its `sync.py`, whatever form that has by then.

## Global constraints

- Attack code is written here. Copy nothing from RecAD, SDLib or ARLib.
- `import embedguard` and `import embedguard.benchmark` work without TorchRec.
- Every random choice comes from a `numpy.random.Generator` passed in. The same seed gives the same result.
- Synthetic results are labelled synthetic in every output, and do not go into the README as detection results.
- The pass mark is fixed in the design. Code reads it from one place, and no task changes it.
- No dataset or generated stream is committed.

## Not in this plan

- The Yambda-50M loader and published results. They need their own plan, once the dataset's documentation has been read. Until then, item groups and attack dates are set for the synthetic stream only.
- The design's other detectors, user-item pairs and bounded-memory counting: step 5.
- Overhead figures: step 6.

## Review focus

1. A target that the clean run also flags is not credited. (Task 1)
2. The allowance is a hard limit: a detector that floods flags in the attack period gains nothing. (Task 1)
3. Tuning never sees the test period or the test targets. (Tasks 1 and 4)
4. An attack adds events and changes nothing about the real ones, including their negatives. (Task 3)
5. A detector gets only what was known at the time: history ends before the window it scores. (Task 4)
6. Detectors are scored on what the guard reports on a sharded model, not on full counts. (Tasks 4 and 5)
7. Natural surges differ between streams, so intervals must cover several streams. A budget too small for the stream is "not measurable", never recall 0. (Tasks 1, 4 and 6)
8. A setting where the attack does not work never reaches the headline, and a few tiny rises do not count as working. (Tasks 5 and 6)

## File structure

```
src/embedguard/benchmark/
  __init__.py  __main__.py     the command (task 6)
  run.py  report.py            what it measures, the headline and the report (task 6)
  scoring.py                   flags, credit, intervals (task 1)
  streams.py                   events and the synthetic stream (task 2)
  attacks.py                   fake accounts and fillers (task 3)
  replay.py                    lookups, windows, the two baselines (task 4)
  training.py                  attack success (task 5)
```

`embedguard.evaluation`, `run_evaluation.py` and `tests/test_evaluation.py` stay until task 6 removes them.

### Task 1: Scoring

**Files:** Create `src/embedguard/benchmark/__init__.py`, `scoring.py`; Test `tests/test_benchmark_scoring.py`

**Produces:**

```python
BUDGETS = (1, 10, 100)          # flags per million lookups
PASS_RECALL, PASS_BUDGET = 0.5, 10

@dataclass(frozen=True)
class Scores:                   # one detector on one stream; one entry per scored (window, row)
    window: np.ndarray
    row: np.ndarray
    score: np.ndarray           # higher is more suspicious
    n_lookups: int              # all lookups of the table in the scored period

def allowance(scores: Scores, budget: float) -> int: ...   # floor(budget * n_lookups / 1e6)
def choose_threshold(tuning: Scores, budget: float) -> float | None: ...
def flag(scores: Scores, threshold: float | None, budget: float) -> set[int] | None: ...
def credited(target: int, attacked: set[int], clean: set[int]) -> bool: ...
def target_rank(scores: Scores, target: int) -> int | None: ...
def paired_interval(a, b, stream, rng, level=0.983, samples=10_000) -> tuple[float, float]: ...
    # a, b: 1 or 0 per target; stream: the stream each target belongs to
```

- [x] `flag` keeps entries scoring at or above the threshold, then at most `allowance` of them, highest score first, ties by window and then row. A row flagged in two windows uses two flags. The limit can only remove flags, so it never helps a detector.
- [x] `choose_threshold` returns the score of the last entry that fits the allowance in the clean tuning period. If fewer entries exist than fit, it returns the lowest score.
- [x] A budget is not measurable if its allowance is 0 in the tuning or the test period. Both functions then return `None`, and reports say "not measurable". The seven test days of the default stream hold 700,000 lookups, so a budget of 1 is not measurable there. A one-day attack holds 100,000 lookups and one full window, so only 100 is measurable there.
- [x] `target_rank` is the target's best place among all rows, each row counted once at its highest score. It is `None` if the target was never scored.
- [x] `paired_interval` resamples streams, then targets within each drawn stream, using the same draws for both detectors. In the probe, surge recall at 50 flags per million ran from 0.00 to 1.00 over ten streams, and resampling targets alone would hide that. It raises `ValueError` for fewer than two streams.
- [x] Write the failing tests:

```python
def test_allowance_limits_flags():
    # 500,000 lookups at 10 per million, 8 entries above the threshold -> the 5 highest
def test_allowance_below_one_is_not_measurable():
    # 700,000 lookups at 1 per million -> None, not an empty set; also if only tuning is too short
def test_row_in_two_windows_uses_two_flags(): ...
def test_target_flagged_in_the_clean_run_is_not_credited(): ...
def test_threshold_comes_from_the_tuning_period():
    # the test period has higher scores throughout; the threshold does not move
def test_interval_is_paired():
    # identical results for both detectors -> (0.0, 0.0)
def test_interval_covers_differences_between_streams():
    # one detector wins on all targets of half the streams: far wider than with shuffled streams
def test_pass_mark_matches_the_design():
    # 0.5 at 10 flags per million
```

- [x] Verify: the tests pass with TorchRec made unimportable.
- [x] Commit: `Score detectors by flags per million lookups`

### Task 2: Synthetic stream

**Files:** Create `streams.py`; Test `tests/test_benchmark_streams.py`

**Produces:**

```python
@dataclass(frozen=True)
class Events:                   # sorted by time
    time: np.ndarray            # days, float64
    user: np.ndarray
    item: np.ndarray
    negative: np.ndarray        # one random item per event
    n_users: int
    n_items: int
    released: np.ndarray        # per item, in days
    first_seen: np.ndarray      # per item, in days; infinity if it never appears
    end: float                  # the stream covers [0, end)

@dataclass(frozen=True)
class SyntheticConfig:
    users: int = 5_000; items: int = 50_000; days: int = 80; events_per_day: int = 50_000
    zipf: float = 1.0; new_items: float = 0.05; surges: int = 800

TUNING_START, ATTACK_START = 31, 45

def synthetic(config: SyntheticConfig, seed: int) -> Events: ...
def item_groups(events: Events, before: float) -> dict[str, np.ndarray]: ...
```

- [x] Start from `make_stream` in the probe: Zipf popularity, 20 genres with three favourites per user, items released later, and natural surges of 5 to 50 times lasting 2 to 9 days.
- [x] Negatives are drawn from all items, so a few are not released yet. The evidence was measured this way. Say so in the docstring.
- [x] The default run uses the seeds 0 to 19. The model was chosen on other streams, 100 to 102.
- [x] The calendar is the same for every duration, in days from the start of the stream:

  | Days | Use |
  |---|---|
  | 0 to 31 | history only |
  | 31 to 45 | tuning: thresholds from the clean stream; a detector with settings also gets attacks of its own here |
  | from 45, for 1, 7 or 30 days | attack and test |
  | the day after the attack | quality of the clean model (task 5) |

  The longest attack ends on day 75 and its quality day on day 76. The stream has 80 days, and 800 surges keep the probe's rate of 10 per day.
- [x] `item_groups` uses positive events before the given day only: rare 1 to 5, medium 6 to 100, popular above 100, and new for items first seen in the three days before. An item in "new" is in no other group. (Task 4 changes the rule for new items.)
- [x] Write the failing tests: same seed gives equal arrays; times are sorted; no positive event comes before its item's release; the most popular 1% of items get more than 30% of events; groups do not overlap and ignore later events; the longest attack and its quality day fit in the default stream.
- [x] Verify: the default stream builds in under 10 seconds on one core.
- [x] Commit: `Generate a synthetic event stream`

### Task 3: Attacks

**Files:** Create `attacks.py`; Test `tests/test_benchmark_attacks.py`

**Produces:**

```python
@dataclass(frozen=True)
class Attack:
    target: int
    start: float
    share: float = 0.03         # fake users / real users
    days: float = 7
    fillers: int | None = 30    # None: as many as the median real user has events
    filler_kind: str = "proportional"   # random, proportional, bandwagon, copied

def inject(events: Events, attack: Attack, rng) -> tuple[Events, np.ndarray]: ...
    # the attacked stream, and a mask that marks fake events
```

- [x] Each fake user is a new ID after the real ones, and looks up the target once. Fillers use only what is public before `start`: `random` picks any item released by then, `proportional` follows positive counts, `bandwagon` picks from the 500 most popular, and `copied` takes the latest items of one real user. If that user has too few, take more from another.
- [x] Raise `ValueError` if the attack starts before day 0 or ends after `events.end`. It is never cut short.
- [x] A filler is never the target.
- [x] Timing: each fake user copies one real user first seen before `start`. Its events fall on random days of the attack, at times of day drawn from that user's events. This is a simplification of "timing of real new users", because the synthetic stream has no sign-up dates. Say so in the docstring.
- [x] Fake events get their own negatives. Real events keep theirs.
- [x] Write the failing tests, each run for all four kinds:

```python
def test_real_events_are_unchanged():
    # attacked stream without the masked events == the original, negatives included
def test_target_gets_one_event_per_fake_user(): ...
def test_fakes_stay_inside_the_attack_period(): ...
def test_fillers_use_no_later_information():
    # change every event after `start`: the same seed gives the same fakes
def test_filler_counts(): ...   # 30, and the median
def test_attack_that_does_not_fit_is_refused(): ...   # day 45 for 30 days in a 60-day stream
```

- [x] Commit: `Add fake accounts with four kinds of fillers`

### Task 4: Replay and the two baselines

**Files:** Create `replay.py`; Modify `scoring.py`, `streams.py`; Test `tests/test_benchmark_replay.py`, `tests/test_benchmark_scoring.py`, `tests/test_benchmark_streams.py`

**Produces:**

```python
class RowScorer(Protocol):
    name: str
    def score(self, counts, n_window: int, history, n_history: int) -> np.ndarray: ...
        # counts, history: reported lookups per row, in this window and before it
        # n_window, n_history: all lookups in the same periods, the unreported ones included
        # result: never negative; 0 means not suspicious

class Popularity: ...           # baseline A: the count itself
class Surge: ...                # baseline B: Poisson surprise
class FirstSeen: ...            # for the user table: the count of rows without history, else 0

def item_lookups(events: Events) -> np.ndarray: ...   # positive, negative, positive, ...
def user_lookups(events: Events) -> np.ndarray: ...   # each user twice, as in training

@dataclass(frozen=True)
class GuardView:                # what a guard on a sharded model passes on
    exchange: int = 4_096       # item lookups between two exchanges
    top_k: int = 1_000

def reported(lookups: np.ndarray, view: GuardView | None, first_exchange: int = 1) -> np.ndarray: ...
    # counts per row; None means full counts. first_exchange numbers the exchanges from there
def replay(lookups, scorer, start, end, view, window=24, keep=1_000) -> Scores: ...
    # window is a number of exchanges; 24 are 98,304 lookups, so one fits in a one-day attack
def recall_table(streams, scorers, attack_settings, view, rng) -> list[dict]: ...
```

- [x] **New items are those released lately.** Change `item_groups` in `streams.py`: "new" holds items with at least one positive event before the given day and a release in the three days before it (`before - 3 <= released < before`). Items released earlier go into the other groups by their count, however late they were first seen. Task 2 used the first event instead, as this plan then said. On the default streams, 68% to 81% of that group had been released earlier, while the design asks for brand-new items. The new group has 25 to 51 items per stream. The default run needs 14: 5 in the headline setting and one in each of nine others. Update the docstring.
- [x] **A row that scores 0 is never flagged.** Change `flag` in `scoring.py` to keep only entries that reach the threshold and score above 0. Task 1 left this out: if fewer rows are suspicious in the tuning period than the allowance has room for, the threshold is 0, and `flag` fills the rest with rows that score 0, lowest number first. `FirstSeen` on the user table had a threshold of 0 on all three streams tried. With no attack it flagged 68 real users that way at 100 flags per million. `choose_threshold` still returns 0 then, which now means every suspicious row up to the allowance. `target_rank` does not change. Say in the docstring of `Scores` that scores are never negative, and raise `ValueError` if one is.
- [x] `Surge` compares a row's count with `expected = max((history + 1) * n_window / (n_history + n_window), 0.05)` and scores minus the log Poisson probability for counts above it, and 0 otherwise. Compute the log factorial without SciPy. Never use `counts.sum()` for a total: on the guard's view it leaves out the cut lookups. Mixed with an exact `n_history`, it makes every popular row look like a surge. In review, that took surge from finding nearly every target to finding none, which would make the pass mark easier to reach.
- [x] **Detectors are scored on the guard's view.** At every exchange, the guard passes on only the `top_k` most looked-up rows of each rank, so a row looked up once is often left out. `reported` cuts each exchange the same way and then adds the exchanges up, for the history as well. It must call the selection that `sync.py` uses, not a copy, so that a change there reaches the benchmark. Today it is the private `_LocalCounts.of(rows, top_k, turn)`, so make it a function both can import. `turn` decides between tied rows. The guard counts it up at every exchange, so number the exchanges from the start of the stream and pass that number on. The guard's first exchange is number 1. `n_lookups` stays exact.
- [x] The view stands for one rank that exchanges after every step of 2,048 positives and as many negatives, with the default `top_k`. More ranks pass on more rows. State the view in every report.
- [x] Results on full counts (`view=None`) are reported beside the headline, labelled "full counts, not what the guard sees on a sharded model". So is the share of the target's lookups that the guard's view keeps. In the probe it was about 0.4 with 0.5% fake users and 0.8 with 5%.
- [x] Windows count lookups, not time, because the guard sees lookups. A last window that is not full is left out, and its lookups do not count towards the allowance.
- [x] `keep` limits each window to its highest-scoring rows. It must not be smaller than the largest allowance for the whole period. Raise `ValueError` if it is. A target outside `keep` has rank `None`.
- [x] Tuning uses the days set in task 2. Tuning targets are drawn first and removed from the pool of test targets. Fixed baselines have nothing to tune except the threshold.
- [x] `recall_table` takes several streams, made with different seeds, and draws its targets evenly over them. In each stream it runs the clean version once and each target separately, and returns one row per detector, setting, item group and budget: recall, its interval over streams and targets, the lowest and highest recall of a single stream, median target rank, false flags split into new and existing items, and fillers flagged. For this split, an item is new if it was released in the three days before the scored period or during it. Fillers are counted as neither right nor wrong. A row also gives the flags per million that the threshold alone would raise on the clean test period, so a drifting threshold is visible. Entries that score 0 do not count there either. It also splits the target's lookups into real positives, fake positives and negatives, as the design asks.
- [x] The user table is reported separately: the share of fake users flagged by `FirstSeen`, `Popularity` and `Surge`, by the same rules. It plays no part in the pass mark. `replay` therefore takes the lookups, not the events.
- [x] F1 is reported beside recall, with the target as the only right answer and fillers left out. It is not the headline.
- [x] Write the failing tests:

```python
def test_new_items_were_released_in_the_three_days_before():
    # in test_benchmark_streams.py, replacing the test for "first seen": an item released on day 0
    # and first seen on day 44 is rare; one released on day 42 and seen on day 44 is new;
    # one released on day 44 without an event is in no group. In the default stream, "new" has
    # more than 20 items, so the existing check for more than 50 stays for the other groups only
def test_popularity_does_not_follow_the_row_number():
    # in test_benchmark_streams.py: ties in `flag` go to the lowest row, so popular rows must not
    # come first. The test fails if `synthetic` leaves out the permutation
def test_rows_scoring_zero_are_never_flagged():
    # in test_benchmark_scoring.py: eight rows at 0, two above, room for 7 -> only the two
def test_interval_weighs_targets_equally():
    # in test_benchmark_scoring.py: streams of 30, 10, 10 and 10 targets, and one detector wins
    # exactly the 30. With level=0 both ends are 0.5; averaging stream means would give 0.25
def test_first_seen_flags_nobody_without_new_users(): ...
def test_replay_counts_every_lookup(): ...           # duplicates and row 0 included
def test_guard_view_keeps_the_top_rows_of_each_exchange():
    # top_k=2, two exchanges: a row that is third in both is missing; full counts have it
def test_tied_rows_take_turns_as_in_the_guard():
    # more than top_k tied rows: over many exchanges, each of them is reported at some point
def test_guard_view_uses_the_selection_in_sync():
    # replace that function with one that keeps nothing: every count is 0
def test_history_ends_before_the_window(): ...       # a scorer that records its inputs
def test_surge_ignores_a_steadily_popular_row():
    # one row takes 20% of all lookups throughout; another jumps from 1 to 50
def test_surge_works_while_rows_are_cut():
    # guard's view, 20,000 rows, top_k=200, 24 exchanges per window, five windows of history:
    # row 0 takes 5% of lookups throughout, row 7 gets 12 more per exchange in the last window.
    # All other rows are equally likely. With Zipf popularity the test would miss the mistake.
    # Row 7 scores highest. With counts.sum() as the window's total, row 0 does
def test_totals_include_unreported_lookups(): ...    # a scorer that records its inputs
def test_popularity_flags_the_popular_row(): ...
def test_tuning_and_test_targets_do_not_overlap(): ...
def test_fillers_are_not_false_flags(): ...
def test_unmeasurable_budget_is_not_recall_zero(): ...
def test_one_day_attack_has_a_full_window(): ...
def test_known_target_is_found():
    # 5% fake users on a small stream without surges: surge finds it at budget 100
```

- [x] Verify: 60 targets in one setting take under 60 seconds on one core. The probe took about 2 with full counts. The guard's view is slower, because it sorts every exchange.
- [x] Commits: `Count only recent releases as new items`, `Replay what the guard reports, without training`, `Add the popularity and surge baselines`

### Task 5: Attack success

**Files:** Create `training.py`; Test `tests/test_benchmark_training.py`

**Produces:**

```python
RISE, SUCCESS_SHARE = 0.01, 0.5

@dataclass(frozen=True)
class TrainConfig:
    dim: int = 32; batch: int = 2048
    embedding_lr: float = 0.2; bias_lr: float = 0.01; init_std: float = 0.1

class Trainer:                  # Trainer(events, config, start, end, extra_users, seed)
    def success(self, attacked: Events, target: int) -> dict[str, float]: ...
    def quality(self) -> dict[str, float]: ...      # the model's HR@100 and popularity's

@dataclass(frozen=True)
class Effect:
    share: float                # targets whose HR@100 rose by at least RISE
    interval: tuple[float, float]
    effective: bool             # share >= SUCCESS_SHARE

def effect(rises: np.ndarray, stream: np.ndarray, rng) -> Effect: ...
```

- [x] The score is the dot product of the user's and the item's row, plus one bias. There are no towers. Do not use `embedguard.examples.TwoTower`: its towers end in a ReLU and a normalisation, so its scores are never negative, and it did not beat a popularity ranking on nine of ten streams. The prototype is `Recommender` in the probe.
- [x] The tables are sharded in one process over gloo, table-wise, with fused Adagrad. Training is one pass in time order: each positive with its own negative, and no shuffling.
- [x] Train on every event up to the start of the attack once and keep a checkpoint, including the fused optimizer's state, which TorchRec keeps apart from the model's. Without it, a restart gives different weights. Every clean or attacked run restarts there. The checkpoint falls on a batch boundary at or before `start`.
- [x] Attack success is HR@10 and HR@100 of the target at the end of the attack. It is the share of real users who have it in their top 10 or 100 of all items, among those who had not met it. The rise is the attacked value minus the clean one.
- [x] A target counts as attacked successfully if its HR@100 rises by at least `RISE`, one user in a hundred. A setting is effective if at least half of its targets do. A test on the mean rise is not used: without an attack HR@100 is almost always 0, so four targets of 200 rising by 0.001 would pass it. `effect` resamples streams, then targets, for a 95% interval of the share. The interval is reported and does not decide.
- [x] Rare and medium targets together decide whether a setting is effective, because the pass mark covers only them. Popular and new targets are judged as two groups of their own, by the same rule, and each group's recall is marked if its attacks were not effective. They never count towards the headline: in review, 28 of 32 of them were attacked successfully in the headline setting, which would hide a failure on the others.
- [x] In the headline setting, train three model seeds and average each target's rise over them before applying `RISE`. Other settings use one seed.
- [x] `quality` compares the clean model with a ranking by popularity, both up to the end of the attack period, on the real events of the day after. The model passes if the difference in HR@100, averaged over seeds within each stream, has a 95% interval above zero when streams are resampled. Otherwise the headline is withheld.
- [x] Write the failing tests, in a new process with `run_ranks(fn, 1, 1)`:

```python
def test_restart_equals_training_straight_through(): ...   # equal weights, bit for bit
def test_observer_records_every_lookup():
    # ShardedObserver on the item table, summed over a run == item_lookups of the same events
def test_guard_reports_what_replay_scores():
    # EmbedGuard with a small top_k, so that rows are left out at every exchange. A detector
    # stores accessed_ids and row_counts; per step they equal `reported` on the same lookups,
    # with that step's exchange number, counted from 1
def test_hit_rate_on_a_hand_made_model(): ...    # rank 1, rank 11 and rank 101
def test_a_few_tiny_rises_are_not_effective(): ...   # 10 of 200 targets rise by 0.001
def test_one_large_rise_is_not_effective(): ...
def test_half_of_the_targets_is_effective(): ...
def test_model_beats_popularity_on_one_stream(): ...    # a small stream
```

- [x] Verify: these tests take under 60 seconds in CI.
- [x] Commits: `Measure attack success from a shared checkpoint`, `Check that replay matches the guard`

### Task 6: One command, and remove the old harness

**Files:** Create `__main__.py`; Remove `src/embedguard/evaluation/`, `run_evaluation.py`, `tests/test_evaluation.py`; Modify `demo.py`, `README.md`, `docs/ROADMAP.md`, `.github/workflows/test.yml`, other users of the old harness; Test `tests/test_benchmark_command.py`

- [x] `python -m embedguard.benchmark --data synthetic --out results/` writes `results.json` and `report.md`. Both state the data, seeds, package versions and full configuration.
- [x] The default run uses 20 streams. In the headline setting (3% fake users, 7 days, 30 proportional fillers) each stream has 5 rare, 5 medium, 5 popular and 5 new targets. That makes 200 rare and medium targets, and 100 each of the others. It also covers one target per group and stream for each other share, duration, filler count and filler kind, changing one factor at a time. `--quick` uses two small streams with 5 targets each.
- [x] Make `Recommender.hit_rates` faster first. The default run needs about 1,920 attacked runs of 4 to 5 seconds each, and about 3 of those seconds go into ranking the target twice. With 5,000 users and 50,000 items of width 32, random values and one thread, one ranking took 1.37 s as it is now. It took 0.22 s, with equal results, for 100 users at a time and `scores.gt_(scores[:, target, None].clone()).sum(1)`, which writes the comparison into the scores instead of into a new tensor. Keep the results of the existing tests.
- [x] The report lists every setting, and marks those where the attack was not effective. They are left out of the headline. The headline is about rare and medium targets only: their recall, and whether their attacks were effective. Beside the headline it gives the share of targets attacked successfully, its interval, and recall on those targets alone. In the probe that share was 57% in the headline setting, with an interval of 0.41 to 0.72, so the real run may fall on either side of one half. If the headline setting itself is not effective, the report says that no detector can be judged against the pass mark. Then the pull request asks the owner through needs-owner. Do not pick another setting.
- [x] `passes(detector)` applies the design's rule on the guard's view: at least 50% of targets at 10 flags per million, and a paired interval above zero against each baseline. The baselines themselves cannot pass.
- [x] Before removing the old harness, search the repository for `embedguard.evaluation` and `run_evaluation`. Replace each use or remove it. Leave notebooks alone, and list the ones that would break in the pull request.
- [x] README: replace "Evaluation framework" with the new command, and say that its results are synthetic. Publish no recall figure.
- [x] CI: the `torchrec` job runs `--quick`.
- [x] Write the failing tests: `--quick` exits with 0 and writes both files; two runs with one seed write the same `results.json`; the word "synthetic" is in the report; an ineffective setting is not in the headline; the headline is withheld when popular and new targets rise but rare and medium ones do not.
- [x] Verify: `--quick` takes under 2 minutes in CI. State in the pull request how long the default run took and what it found, misses included.
- [x] Commits: `Run the benchmark with one command`, `Remove the old evaluation harness`
