# Benchmark: implementation plan

**Goal:** one command that says, for any detector that names rows, how many attacked items it finds at 1, 10 and 100 flags per million lookups, and whether the attack worked at all.

**Architecture:** a stream of (time, user, item) events goes through two separate paths. *Replay* turns it into lookups and scores detectors, without a model. *Training* runs it through a sharded model in one process and measures attack success. Both use the same attacked stream.

**Tech stack:** NumPy for streams, attacks, replay and scoring, so these parts work without TorchRec. Training needs TorchRec. No new dependency.

**Spec:** `docs/design/2026-12-29-foundation.md`, "Benchmark". **Evidence:** `docs/research/benchmark.md`; the script beside it holds working prototypes.

**Start after** the sharded-observer plan is done.

## Global constraints

- Attack code is written here. Copy nothing from RecAD, SDLib or ARLib.
- `import embedguard` and `import embedguard.benchmark` work without TorchRec.
- Every random choice comes from a `numpy.random.Generator` passed in. The same seed gives the same result.
- Synthetic results are labelled synthetic in every output, and do not go into the README as detection results.
- The pass mark is fixed in the design. Code reads it from one place, and no task changes it.
- No dataset or generated stream is committed.

## Not in this plan

- The Yambda-50M loader and published results. They need their own plan, once the dataset's documentation has been read. Until then, item groups and attack dates are set for the synthetic stream only.
- Detectors 3 to 5 of the design, the batch view and bounded-memory counting: step 5.
- Overhead figures: step 6.

## Review focus

1. A target that the clean run also flags is not credited. (Task 1)
2. The allowance is a hard limit: a detector that floods flags in the attack period gains nothing. (Task 1)
3. Tuning never sees the test period or the test targets. (Tasks 1 and 4)
4. An attack adds events and changes nothing about the real ones, including their negatives. (Task 3)
5. A detector gets only what was known at the time: history ends before the window it scores. (Task 4)
6. Replay and the guard agree on every row. (Task 5)
7. A setting where the attack does not work never reaches the headline. (Tasks 5 and 6)

## File structure

```
src/embedguard/benchmark/
  __init__.py  __main__.py     the command (task 6)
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

def choose_threshold(tuning: Scores, budget: float) -> float: ...
def flag(scores: Scores, threshold: float, budget: float) -> set[int]: ...
def credited(target: int, attacked: set[int], clean: set[int]) -> bool: ...
def target_rank(scores: Scores, target: int) -> int | None: ...
def paired_interval(a, b, rng, level=0.983, samples=10_000) -> tuple[float, float]: ...
```

- [ ] `flag` keeps entries scoring at or above the threshold, then at most `floor(budget * n_lookups / 1e6)` of them, highest score first, ties by window and then row. A row flagged in two windows uses two flags. The limit can only remove flags, so it never helps a detector.
- [ ] `choose_threshold` returns the score of the last entry that fits the allowance in the clean tuning period. It returns infinity if the allowance is 0.
- [ ] `target_rank` is the target's best place among all rows, each row counted once at its highest score. It is `None` if the target was never scored.
- [ ] `paired_interval` resamples targets, using the same draw for both detectors.
- [ ] Write the failing tests:

```python
def test_allowance_limits_flags():
    # 500,000 lookups at 10 per million, 8 entries above the threshold -> the 5 highest
def test_allowance_below_one_flags_nothing(): ...
def test_row_in_two_windows_uses_two_flags(): ...
def test_target_flagged_in_the_clean_run_is_not_credited(): ...
def test_threshold_comes_from_the_tuning_period():
    # the test period has higher scores throughout; the threshold does not move
def test_interval_is_paired():
    # identical results for both detectors -> (0.0, 0.0)
def test_pass_mark_matches_the_design():
    # 0.5 at 10 flags per million
```

- [ ] Verify: the tests pass with TorchRec made unimportable.
- [ ] Commit: `Score detectors by flags per million lookups`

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
    first_seen: np.ndarray      # per item, in days; infinity if it never appears

@dataclass(frozen=True)
class SyntheticConfig:
    users: int = 5_000; items: int = 50_000; days: int = 60; events_per_day: int = 50_000
    zipf: float = 1.0; new_items: float = 0.05; surges: int = 600

def synthetic(config: SyntheticConfig, seed: int) -> Events: ...
def item_groups(events: Events, before: float) -> dict[str, np.ndarray]: ...
```

- [ ] Start from `make_stream` in the probe: Zipf popularity, 20 genres with three favourites per user, items released later, and natural surges of 5 to 50 times lasting 2 to 9 days.
- [ ] `item_groups` uses positive events before the given day only: rare 1 to 5, medium 6 to 100, popular above 100, and new for items first seen in the three days before. An item in "new" is in no other group.
- [ ] Write the failing tests: same seed gives equal arrays; times are sorted; no item appears before its release; the most popular 1% of items get more than 30% of events; groups do not overlap and ignore later events.
- [ ] Verify: the default stream builds in under 10 seconds on one core.
- [ ] Commit: `Generate a synthetic event stream`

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

- [ ] Each fake user is a new ID after the real ones, and looks up the target once. Fillers use only what is public before `start`: `random` picks any item released by then, `proportional` follows positive counts, `bandwagon` picks from the 500 most popular, and `copied` takes the latest items of one real user. If that user has too few, take more from another.
- [ ] A filler is never the target.
- [ ] Timing: each fake user copies one real user first seen before `start`. Its events fall on random days of the attack, at times of day drawn from that user's events. This is a simplification of "timing of real new users", because the synthetic stream has no sign-up dates. Say so in the docstring.
- [ ] Fake events get their own negatives. Real events keep theirs.
- [ ] Write the failing tests, each run for all four kinds:

```python
def test_real_events_are_unchanged():
    # attacked stream without the masked events == the original, negatives included
def test_target_gets_one_event_per_fake_user(): ...
def test_fakes_stay_inside_the_attack_period(): ...
def test_fillers_use_no_later_information():
    # change every event after `start`: the same seed gives the same fakes
def test_filler_counts(): ...   # 30, and the median
```

- [ ] Commit: `Add fake accounts with four kinds of fillers`

### Task 4: Replay and the two baselines

**Files:** Create `replay.py`; Test `tests/test_benchmark_replay.py`

**Produces:**

```python
class RowScorer(Protocol):
    name: str
    def score(self, counts: np.ndarray, history: np.ndarray, n_history: int) -> np.ndarray: ...
        # lookups per row in this window; per row before it; total before it

class Popularity: ...           # baseline A: the count itself
class Surge: ...                # baseline B: Poisson surprise

def item_lookups(events: Events) -> np.ndarray: ...   # positive, negative, positive, ...
def replay(events, scorer, start, end, window=100_000, keep=1_000) -> Scores: ...
def recall_table(events, scorers, attack_settings, targets, tuning, rng) -> list[dict]: ...
```

- [ ] `Surge` compares a row's count with `expected = max((history + 1) * window / (n_history + window), 0.05)` and scores minus the log Poisson probability for counts above it, and 0 otherwise. Compute the log factorial without SciPy.
- [ ] Windows count lookups, not time, because the guard sees lookups. A last window that is not full is left out, and its lookups do not count towards the allowance.
- [ ] `keep` limits each window to its highest-scoring rows. It must not be smaller than the largest allowance for the whole period. Raise `ValueError` if it is. A target outside `keep` has rank `None`.
- [ ] The tuning period lies before the attack starts. Tuning targets are drawn first and removed from the pool of test targets. Fixed baselines have nothing to tune except the threshold.
- [ ] `recall_table` runs the clean stream once and each target separately, and returns one row per detector, setting, item group and budget: recall, its interval, median target rank, false flags split into new and existing items, and fillers flagged. Fillers are counted as neither right nor wrong. A row also gives the flags per million that the threshold alone would raise on the clean test period, so a drifting threshold is visible.
- [ ] Write the failing tests:

```python
def test_replay_counts_every_lookup(): ...           # duplicates and row 0 included
def test_history_ends_before_the_window(): ...       # a scorer that records its inputs
def test_surge_ignores_a_steadily_popular_row():
    # one row takes 20% of all lookups throughout; another jumps from 1 to 50
def test_popularity_flags_the_popular_row(): ...
def test_tuning_and_test_targets_do_not_overlap(): ...
def test_fillers_are_not_false_flags(): ...
def test_known_target_is_found():
    # 5% fake users on a small stream without surges: surge finds it at budget 100
```

- [ ] Verify: 60 targets in one setting take under 10 seconds on one core. The probe took about 2.
- [ ] Commits: `Replay lookups without training`, `Add the popularity and surge baselines`

### Task 5: Attack success

**Files:** Create `training.py`; Test `tests/test_benchmark_training.py`

**Produces:**

```python
@dataclass(frozen=True)
class TrainConfig:
    dim: int = 32; layers: tuple[int, ...] = (32,); batch: int = 2048
    embedding_lr: float = 0.05; tower_lr: float = 0.01; judges: int = 1_000

class Trainer:                  # Trainer(events, config, start, extra_users, seed)
    def success(self, attacked: Events, target: int) -> dict[str, float]: ...
    def quality(self) -> dict[str, float]: ...

def effective(clean: np.ndarray, attacked: np.ndarray, rng) -> bool: ...
```

- [ ] The model is the example two-tower model, sharded in one process over gloo with table-wise fused Adagrad. Training is one pass in time order: each positive with its own negative, and no shuffling.
- [ ] Train up to the start of the attack once and keep a checkpoint, optimizer state included. Every clean or attacked run restarts there. The checkpoint falls on a batch boundary at or before `start`.
- [ ] Attack success is HR@10 and HR@100 of the target at the end of the attack. It is the share of `judges` who have it in their top 10 or 100 of all items, among real users who had not met it.
- [ ] `effective` is true when the mean rise in HR@100 over the targets is positive and its 95% bootstrap interval lies above zero. Report HR@10 beside it. Repeat with three model seeds and average per target first, because one run says little.
- [ ] `quality` compares the clean model with a ranking by popularity, on the real events of the day after the attack. If the model is not better on HR@100, the report says that attack success was measured on a weak model, and the headline is withheld.
- [ ] Write the failing tests, in a new process with `run_ranks(fn, 1, 1)`:

```python
def test_restart_equals_training_straight_through(): ...   # equal weights, bit for bit
def test_guard_records_what_replay_counts():
    # ShardedObserver on the item table, summed over a run == item_lookups of the same events
def test_hit_rate_on_a_hand_made_model(): ...    # rank 1, rank 11 and rank 101
def test_effective_needs_more_than_one_lucky_target(): ...
```

- [ ] Verify: these tests take under 60 seconds in CI.
- [ ] Commits: `Measure attack success from a shared checkpoint`, `Check that replay matches the guard`

### Task 6: One command, and remove the old harness

**Files:** Create `__main__.py`; Remove `src/embedguard/evaluation/`, `run_evaluation.py`, `tests/test_evaluation.py`; Modify `demo.py`, `README.md`, `docs/ROADMAP.md`, `.github/workflows/test.yml`, other users of the old harness; Test `tests/test_benchmark_command.py`

- [ ] `python -m embedguard.benchmark --data synthetic --out results/` writes `results.json` and `report.md`. Both state the data, seeds, package versions and full configuration.
- [ ] The default run covers 200 targets (100 rare, 100 medium) in the headline setting: 3% fake users, 7 days, 30 proportional fillers. It also covers 100 popular and 100 new targets there, and 20 per group for each other share, duration, filler count and filler kind, changing one factor at a time. `--quick` uses 10 targets and a small stream.
- [ ] The report lists every setting, and marks those where the attack was not effective. They are left out of the headline. If the headline setting itself is not effective, the report says that no detector can be judged against the pass mark. Then the pull request asks the owner through needs-owner. Do not pick another setting.
- [ ] `passes(detector)` applies the design's rule: at least 50% of targets at 10 flags per million, and a paired interval above zero against each baseline. The baselines themselves cannot pass.
- [ ] Before removing the old harness, search the repository for `embedguard.evaluation` and `run_evaluation`. Replace each use or remove it. Leave notebooks alone, and list the ones that would break in the pull request.
- [ ] README: replace "Evaluation framework" with the new command, and say that its results are synthetic. Publish no recall figure.
- [ ] CI: the `torchrec` job runs `--quick`.
- [ ] Write the failing tests: `--quick` exits with 0 and writes both files; two runs with one seed write the same `results.json`; the word "synthetic" is in the report; an ineffective setting is not in the headline.
- [ ] Verify: `--quick` takes under 2 minutes in CI. State in the pull request how long the default run took and what it found, misses included.
- [ ] Commits: `Run the benchmark with one command`, `Remove the old evaluation harness`
