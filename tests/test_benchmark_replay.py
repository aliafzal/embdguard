"""Replay: what the guard reports, windows and history, the baselines, and the tables."""
import inspect
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from embedguard import EmbedGuard, sync
from embedguard.benchmark import replay as replay_module
from embedguard.benchmark.replay import (
    WINDOW, AttackSetting, FirstSeen, GuardView, NewAccountScorer, Popularity, Surge, describe,
    draw_targets, item_lookups, plan_attacks, recall_table, replay, reported, user_lookups,
    user_table,
)
from embedguard.benchmark.scoring import choose_threshold, flag, target_rank
from embedguard.benchmark.streams import (
    ATTACK_START, TUNING_START, Events, SyntheticConfig, item_groups, synthetic,
)
from embedguard.detectors.new_accounts import NewAccountDetector
from embedguard.pairs import AGE, WINDOW_PAIRS

from tests.helpers import examples

# 10,000 lookups a day, and windows of 9,600
SMALL = SyntheticConfig(
    users=2_000, items=10_000, days=60, events_per_day=5_000, surges=0, new_items=0.3
)
SMALL_VIEW = GuardView(exchange=400, top_k=100)
STRONG = AttackSetting(share=0.05, targets=2)


@pytest.fixture(scope="module")
def small():
    return [synthetic(SMALL, seed) for seed in range(2)]


def table(streams, settings=(STRONG,), view=SMALL_VIEW, scorers=None, seed=0, **options):
    scorers = scorers or [Popularity(), Surge()]
    return recall_table(streams, scorers, settings, view, np.random.default_rng(seed), **options)


@pytest.fixture(scope="module")
def small_table(small):
    return table(small)


class Recorder:
    """Keeps its inputs, and scores each row by its count."""

    name = "recorder"

    def __init__(self):
        self.calls = []

    def score(self, counts, n_window, history, n_history):
        self.calls.append((counts.copy(), n_window, history.copy(), n_history))
        counts[:], history[:] = 0, -1  # must not reach the next window
        return self.calls[-1][0].astype(float)


class Fixed:
    """Scores these rows, and 0 for all others."""

    name = "fixed"

    def __init__(self, scores):
        self.scores = scores

    def score(self, counts, n_window, history, n_history):
        result = np.zeros(len(counts))
        for row, value in self.scores.items():
            result[row] = value
        return result


# What a guard reports


def test_lookups_of_both_tables():
    events = Events(
        np.array([0.0, 1.0]), np.array([5, 6]), np.array([1, 2]), np.array([3, 4]),
        7, 5, np.zeros(5), np.zeros(5), 2.0, 7,
    )
    assert item_lookups(events).tolist() == [1, 3, 2, 4]
    assert user_lookups(events).tolist() == [5, 5, 6, 6]


@pytest.mark.parametrize("view", [None, GuardView(exchange=4, top_k=3)])
def test_replay_counts_every_lookup(view):
    # Duplicates and row 0 count. No exchange has more than three distinct rows.
    lookups = np.array([0, 0, 2, 5, 0, 5, 5, 5, 2, 2, 0, 0])
    assert reported(lookups, view).tolist() == [5, 0, 3, 0, 0, 4]
    assert reported(lookups, view, n_rows=8).tolist() == [5, 0, 3, 0, 0, 4, 0, 0]
    assert reported(lookups[:0], view, n_rows=2).tolist() == [0, 0]


def test_guard_view_keeps_the_top_rows_of_each_exchange():
    lookups = np.array([1, 1, 1, 2, 2, 3, 4, 4, 4, 2, 2, 3])
    assert reported(lookups, GuardView(exchange=6, top_k=2)).tolist() == [0, 3, 4, 0, 3]
    assert reported(lookups, None).tolist() == [0, 3, 4, 2, 3]


def test_tied_rows_take_turns_as_in_the_guard():
    exchange, view = np.arange(10), GuardView(exchange=10, top_k=3)
    each = [reported(exchange, view, turn, n_rows=10) for turn in range(1, 41)]
    assert all(counts.sum() == 3 for counts in each)
    assert (np.sum(each, axis=0) > 0).all()
    # One long run numbers its exchanges in the same way
    assert np.array_equal(reported(np.tile(exchange, 40), view), np.sum(each, axis=0))
    assert np.array_equal(reported(np.tile(exchange, 30), view, 11), np.sum(each[10:], axis=0))


def test_guard_view_uses_the_selection_in_sync(monkeypatch):
    real = sync.select_top

    def keeps_nothing(rows, top_k, turn):
        distinct, counts, top = real(rows, top_k, turn)
        return distinct, counts, top[:0]

    monkeypatch.setattr(sync, "select_top", keeps_nothing)
    lookups = np.array([1, 1, 2, 3])
    assert reported(lookups, GuardView(exchange=2, top_k=1)).tolist() == [0, 0, 0, 0]
    # The guard goes through the same function
    assert len(sync._LocalCounts.of(torch.from_numpy(lookups), 2, 1).top) == 0


def test_default_view_matches_the_guard():
    assert GuardView().top_k == inspect.signature(EmbedGuard).parameters["top_k"].default
    assert "1,000" in describe(GuardView()) and "4,096" in describe(GuardView())
    assert describe(None) == "full counts, not what the guard sees on a sharded model"
    with pytest.raises(ValueError, match="at least 1"):
        GuardView(exchange=0)


# Windows and history


def test_history_ends_before_the_window():
    lookups = np.random.default_rng(0).integers(50, size=1_000)
    view, recorder = GuardView(exchange=10, top_k=4), Recorder()
    scores = replay(lookups, recorder, 300, 995, view, window=20)
    # Three full windows of 200. The last 95 lookups are left out, of the allowance too.
    assert scores.n_lookups == 600 and set(scores.window.tolist()) == {0, 1, 2}
    assert len(recorder.calls) == 3
    for i, (counts, n_window, history, n_history) in enumerate(recorder.calls):
        first = 300 + 200 * i
        assert (n_window, n_history) == (200, first)
        turn = first // 10 + 1
        window = lookups[first : first + 200]
        assert np.array_equal(counts, reported(window, view, turn, 50))
        assert np.array_equal(history, reported(lookups[:first], view, n_rows=50))


def test_windows_start_with_an_exchange():
    # Lookup 305 belongs to the exchange that began at 300
    lookups = np.random.default_rng(0).integers(50, size=1_000)
    view = GuardView(exchange=10, top_k=4)
    recorders = Recorder(), Recorder()
    for recorder, start in zip(recorders, (300, 305)):
        replay(lookups, recorder, start, 1_000, view, window=20)
    for a, b in zip(*(recorder.calls for recorder in recorders), strict=True):
        assert np.array_equal(a[0], b[0]) and a[3] == b[3]


def test_totals_include_unreported_lookups():
    lookups = np.random.default_rng(0).integers(5_000, size=40_000)
    recorder = Recorder()
    scores = replay(lookups, recorder, 20_000, 40_000, GuardView(1_000, 50), window=10)
    counts, n_window, history, n_history = recorder.calls[0]
    assert (n_window, n_history, scores.n_lookups) == (10_000, 20_000, 20_000)
    assert counts.sum() < n_window / 2 and history.sum() < n_history / 2


def test_a_period_shorter_than_a_window_is_not_measurable():
    scores = replay(np.zeros(100, int), Popularity(), 0, 99, GuardView(10, 5), window=10)
    assert (len(scores.row), scores.n_lookups) == (0, 0)
    assert choose_threshold(scores, 100) is None


def test_keep_limits_each_window():
    lookups = np.array([3, 3, 1, 1, 0, 2, 4, 4, 4, 2, 2, 0])
    scores = replay(lookups, Popularity(), 0, 12, GuardView(6, 10), window=1, keep=2)
    assert list(zip(scores.window, scores.row, scores.score)) == [
        (0, 1, 2), (0, 3, 2), (1, 2, 2), (1, 4, 3),
    ]
    assert target_rank(scores, 0) is None
    one = replay(lookups, Popularity(), 0, 6, GuardView(6, 10), window=1, keep=1)
    assert one.row.tolist() == [1]  # ties go to the lowest row


def test_keep_must_cover_the_allowance():
    # 40,000 lookups allow 4 flags at the largest budget
    lookups = np.arange(40_000) % 10
    options = dict(start=0, end=40_000, view=GuardView(1_000, 10), window=10)
    assert len(replay(lookups, Popularity(), keep=4, **options).row) == 16
    with pytest.raises(ValueError, match="keep is 3"):
        replay(lookups, Popularity(), keep=3, **options)


@pytest.mark.parametrize("value, message", [(np.nan, "NaN"), (-1.0, "negative")])
def test_impossible_scores_are_refused(value, message):
    with pytest.raises(ValueError, match=message):
        replay(np.arange(10), Fixed({3: value}), 0, 10, GuardView(10, 5), window=1)


def test_negative_score_outside_keep_is_refused():
    # Row 3 would be cut before the scores are put together
    with pytest.raises(ValueError, match="fixed.*negative"):
        replay(np.arange(10), Fixed({3: -1.0, 5: 1.0}), 0, 10, GuardView(10, 5), window=1, keep=1)


def test_a_scorer_must_score_every_row():
    class OnlyReported(Popularity):
        def score(self, counts, *others):
            return counts[counts > 0].astype(float)

    lookups = np.array([0, 2, 2, 9])
    with pytest.raises(ValueError, match="popularity.*3 scores for 10 rows"):
        replay(lookups, OnlyReported(), 0, 4, GuardView(4, 5), window=1)


# The baselines


def test_popularity_flags_the_popular_row():
    lookups = np.random.default_rng(0).integers(1_000, size=100_000)
    lookups[::5] = 123
    scores = replay(lookups, Popularity(), 0, 100_000, GuardView(1_000, 100), window=100)
    assert flag(scores, 0, 10) == {123}


def test_surge_is_the_poisson_surprise():
    # (9 + 1) * 100 / (900 + 100) = 1 lookup is expected of row 0, and 0.1 of the others
    counts, history = np.array([3, 0, 1]), np.array([9, 0, 0])
    score = Surge().score(counts, 100, history, 900)
    assert score == pytest.approx([1 + np.log(6), 0, 0.1 - np.log(0.1)])
    # The expected count is never below 0.05
    assert Surge().score(np.array([1]), 1, np.array([0]), 1_000) == pytest.approx(
        [0.05 - np.log(0.05)]
    )


def test_surge_ignores_a_steadily_popular_row():
    # Windows of 4,096 lookups, after a history of 39 of them
    r, start, end = np.random.default_rng(0), 39 * 4_096, 40 * 4_096
    lookups = r.integers(2, 20_000, size=end)
    lookups[r.random(end) < 0.2] = 0
    lookups[1_000] = 1
    lookups[r.choice(np.arange(start, end), 50, replace=False)] = 1
    options = dict(start=start, end=end, view=None, window=1)
    scores = replay(lookups, Surge(), **options)
    assert target_rank(scores, 1) == 1
    assert scores.score[scores.row == 1] > 10 * scores.score[scores.row == 0].max(initial=0)
    assert target_rank(replay(lookups, Popularity(), **options), 0) == 1


def test_surge_works_while_rows_are_cut():
    r, exchange, n_exchanges = np.random.default_rng(0), 4_096, 144
    # All other rows are equally likely, so nearly all of them are cut most of the time
    lookups = r.integers(1, 20_000, size=(n_exchanges, exchange))
    lookups[r.random(lookups.shape) < 0.05] = 0
    lookups[-24:, :12] = 7
    lookups = r.permuted(lookups, axis=1).ravel()

    class ReportedTotal(Surge):
        """The mistake: the window's total without the lookups that were cut."""

        def score(self, counts, n_window, history, n_history):
            return super().score(counts, counts.sum(), history, n_history)

    def first(scorer):
        scores = replay(
            lookups, scorer, 120 * exchange, len(lookups), GuardView(exchange, 200)
        )
        return scores.row[scores.order()][0]

    assert first(Surge()) == 7
    assert first(ReportedTotal()) == 0


def test_first_seen_flags_nobody_without_new_users():
    # One user is new in the tuning period and nobody in the test period, so the threshold
    # has room for users who are not new
    r = np.random.default_rng(0)
    lookups = np.concatenate([np.arange(100), r.integers(100, size=299_900)])
    lookups[150_000] = 100
    view = GuardView(1_000, 200)
    tuning = replay(lookups, FirstSeen(), 100_000, 200_000, view, window=100)
    threshold = choose_threshold(tuning, 100)
    assert threshold == 0 and flag(tuning, threshold, 100) == {100}
    calm = replay(lookups, FirstSeen(), 200_000, 300_000, view, window=100)
    assert flag(calm, threshold, 100) == set()


# Targets and attacks


def test_tuning_and_test_targets_do_not_overlap(small):
    # So many that they would overlap by chance
    tuning, test = draw_targets(small[0], 40, 40, np.random.default_rng(0))
    assert set(tuning) == set(test) == {"rare", "medium", "popular", "new"}
    for targets, before in ((tuning, TUNING_START), (test, ATTACK_START)):
        groups = item_groups(small[0], before)
        for name, rows in targets.items():
            assert len(rows) == 40 and np.isin(rows, groups[name]).all()
    rows = np.concatenate([*tuning.values(), *test.values()])
    assert len(np.unique(rows)) == len(rows) == 320


def test_tuning_targets_leave_the_pool_of_every_group(small):
    # Most popular items stay popular, so the ones used for tuning are missing on day 45
    size = len(item_groups(small[0], ATTACK_START)["popular"]) - 10
    with pytest.raises(ValueError, match="popular targets are needed on day 45"):
        draw_targets(small[0], 40, size, np.random.default_rng(0))


def test_planned_attacks_use_each_target_once(small, monkeypatch):
    used = []
    real = replay_module.draw_targets

    def recording(*args):
        used.append(real(*args))
        return used[-1]

    monkeypatch.setattr(replay_module, "draw_targets", recording)
    settings = [AttackSetting(targets=3), AttackSetting(days=1, filler_kind="copied", targets=1)]
    planned = plan_attacks(small[0], settings, np.random.default_rng(0))
    tuning, test = used[0]
    targets = [p.attack.target for p in planned]
    assert len(targets) == len(set(targets)) == 16
    assert set(targets) == set(np.concatenate(list(test.values())).tolist())
    assert not set(targets) & set(np.concatenate(list(tuning.values())).tolist())
    assert [p.setting for p in planned] == [0, 0, 0, 1] * 4
    assert {p.attack.start for p in planned} == {ATTACK_START}
    assert planned[3].attack.days == 1 and planned[3].attack.filler_kind == "copied"
    assert planned == plan_attacks(small[0], settings, np.random.default_rng(0))


# The tables


def test_known_target_is_found():
    # Few new items, because their first days look like surges too
    config = replace(SMALL, events_per_day=10_000, new_items=0.05)
    streams = (synthetic(config, seed) for seed in range(2))
    rows = [
        row for row in table(streams, view=GuardView(exchange=800, top_k=200))
        if (row["detector"], row["budget"]) == ("surge", 100)
    ]
    assert [row["group"] for row in rows] == ["rare", "medium", "popular", "new"]
    for row in rows:
        assert row["measurable"] and row["recall"] == 1.0 and row["found"] == [1] * 4
        assert row["lowest"] == row["highest"] == 1.0 and row["interval"] == (1.0, 1.0)
        assert row["median_rank"] < 10


def test_table_has_a_row_per_detector_group_and_budget(small_table):
    keys = [(row["detector"], row["group"], row["budget"]) for row in small_table]
    assert len(keys) == len(set(keys)) == 2 * 4 * 3
    for row in small_table:
        assert row["view"] == describe(SMALL_VIEW)
        assert row["setting"]["share"] == 0.05
        assert row["streams"] == [0, 0, 1, 1] and len(row["targets"]) == 4
    json.dumps(small_table)  # no NumPy values, for the report


def test_unmeasurable_budget_is_not_recall_zero(small_table):
    # 67,200 lookups allow 6 flags at 100 per million, and none at 1 or 10
    for row in small_table:
        assert row["measurable"] == (row["budget"] == 100)
        for name in ("recall", "interval", "lowest", "f1", "false_new", "found"):
            assert (row[name] is None) == (row["budget"] < 100), name
        assert row["real_positives"] is not None  # does not depend on the budget


def test_table_is_reproducible_and_attacks_do_not_depend_on_the_view(small, small_table):
    # A generator of streams is read once
    assert table(iter(small)) == small_table
    full = table(small, view=None, window=2)
    assert [row["targets"] for row in full] == [row["targets"] for row in small_table]
    assert all(row["view"].startswith("full counts, not") for row in full)
    assert all(row["reported_share"] == 1.0 for row in full)
    assert all(0 < row["reported_share"] < 1 for row in small_table)


def test_target_lookups_are_split_by_source(small):
    rows = table(small, view=None, window=2, scorers=[Popularity()])
    # Windows of 8,192 lookups, over the seven days of each attack
    planned = {}
    plan_rng = replay_module._child(np.random.default_rng(0))
    for events in small:
        for p in plan_attacks(events, [STRONG], replay_module._child(plan_rng)):
            attacked, fake = p.inject(events)
            begin, end = 2 * np.searchsorted(attacked.time, [45, 52])
            begin -= begin % 4_096
            end = begin + (end - begin) // 8_192 * 8_192
            hit = attacked.item[begin // 2 : end // 2] == p.attack.target
            fake = fake[begin // 2 : end // 2]
            negative = attacked.negative[begin // 2 : end // 2] == p.attack.target
            planned.setdefault(p.group, []).append(
                [(hit & ~fake).sum(), (hit & fake).sum(), negative.sum()]
            )
    for row in rows:
        split = [row[name] for name in ("real_positives", "fake_positives", "negatives")]
        assert split == np.mean(planned[row["group"]], axis=0).tolist()
        assert 80 < row["fake_positives"] <= 100  # some fall after the last full window


def fixed_run(small, monkeypatch, scores_of, setting=replace(STRONG, targets=1)):
    """One table with a scorer that flags chosen rows, given each stream's attack."""
    scorer = Fixed({})
    real = replay_module.PlannedAttack.inject

    def inject(self, events):
        attacked, fake = real(self, events)
        scorer.scores = scores_of(self.attack.target, events, attacked, fake)
        return attacked, fake

    monkeypatch.setattr(replay_module.PlannedAttack, "inject", inject)
    rows = table(small, settings=[setting], scorers=[scorer])
    return [row for row in rows if row["budget"] == 100]


def test_fillers_are_not_false_flags(small, monkeypatch):
    def scores_of(target, events, attacked, fake):
        fillers = np.setdiff1d(attacked.item[fake], target)
        others = np.setdiff1d(np.arange(events.n_items), attacked.item[fake])
        fresh = others[(events.released[others] >= 42) & (events.released[others] < 52)]
        old = others[events.released[others] < 42]
        later = others[events.released[others] >= 52]
        return {int(rows[0]): 1.0 for rows in (fillers, fresh, old, later)}

    rows = fixed_run(small, monkeypatch, scores_of)
    for row in rows:
        # Room for six flags: all four rows in the first window, and two again in the second
        assert (row["false_new"], row["false_existing"], row["fillers_flagged"]) == (1, 2, 1)
        assert row["recall"] == 0.0


def test_f1_counts_misses_and_false_flags(small, monkeypatch):
    def scores_of(target, events, attacked, fake):
        others = np.setdiff1d(np.arange(events.n_items), attacked.item[fake])
        return {target: 1.0, int(others[0]): 1.0}

    # The clean run is scored after the first attack is made, so that target is not credited
    rows = fixed_run(small, monkeypatch, scores_of)
    first, *rest = rows
    assert first["recall"] == 0.0 and first["f1"] == 0.0
    for row in rest:
        assert row["recall"] == 1.0
        assert row["f1"] == pytest.approx(2 * 2 / (2 * 2 + 2))  # two hits, two false flags


@pytest.mark.parametrize("before", [3, 0])
def test_clean_flags_show_a_drifting_threshold(small, before):
    class Drifting:
        """Thirty rows are suspicious from the attack period on, and few or none before it.

        With none, the threshold is 0, and rows that score 0 must not count.
        """

        name = "drifting"

        def score(self, counts, n_window, history, n_history):
            result = np.zeros(len(counts))
            result[: before if n_history < 449_000 else 30] = 1.0
            return result

    row = table(small, scorers=[Drifting()])[2]
    assert row["budget"] == 100
    assert row["clean_flags_per_million"] == pytest.approx(30 / 9_600 * 1e6)


def test_history_and_thresholds_match_a_plain_replay(small):
    # The table keeps the counts before the attack. A replay of the whole stream must agree.
    scorers = [Popularity(), Surge()]
    events = small[0]
    kept = replay_module._Table(events, item_lookups, events.n_items, scorers, SMALL_VIEW, 24)
    planned = plan_attacks(events, [STRONG], np.random.default_rng(0))[0]
    attacked, _ = planned.inject(events)
    for stream, scores in ((events, kept.clean(7)), (attacked, kept.attacked(attacked, 7)[1])):
        tuning, start, end = 2 * np.searchsorted(stream.time, [31, 45, 52])
        for i, scorer in enumerate(scorers):
            again = replay(item_lookups(stream), scorer, start, end, SMALL_VIEW)
            for name in ("window", "row", "score"):
                assert np.array_equal(getattr(scores[i], name), getattr(again, name)), name
            assert scores[i].n_lookups == again.n_lookups
            before = replay(item_lookups(stream), scorer, tuning, start, SMALL_VIEW)
            assert kept.thresholds[i][100] == choose_threshold(before, 100)


def test_prepared_attack_matches_a_plain_replay(small):
    # Its fake events before the attack belong to the history and move all later ones
    events, scorers = small[0], [Popularity(), Surge()]
    setting = replace(STRONG, share=0.2, prepared=7)  # 400 fakes, which move two exchanges
    planned = plan_attacks(events, [setting], np.random.default_rng(0))[0]
    assert planned.attack.prepared == 7
    attacked, _ = planned.inject(events)
    for lookups_of, n_rows in (
        (item_lookups, events.n_items), (user_lookups, events.n_users)
    ):
        kept = replay_module._Table(events, lookups_of, n_rows, scorers, SMALL_VIEW, 24)
        n_fake = attacked.n_users - events.n_users if lookups_of is user_lookups else 0
        period, scores = kept.attacked(attacked, 7, n_fake, prepared=True)
        start, end = 2 * np.searchsorted(attacked.time, [45, 52])
        expected = reported(lookups_of(attacked)[: period.begin], SMALL_VIEW)
        assert np.array_equal(period.history[: len(expected)], expected)
        for i, scorer in enumerate(scorers):
            again = replay(lookups_of(attacked), scorer, start, end, SMALL_VIEW)
            for name in ("window", "row", "score"):
                assert np.array_equal(getattr(scores[i], name), getattr(again, name)), name


def test_tables_take_the_history_of_prepared_attacks_from_the_attacked_stream(small):
    settings = [replace(STRONG, prepared=7)]
    recorder = Recorder()
    table(small, settings, scorers=[recorder])
    expected = []
    for planned in plan_attacks(small[0], settings, replay_module._child(
        replay_module._child(np.random.default_rng(0))
    )):
        attacked, _ = planned.inject(small[0])
        begin = 2 * np.searchsorted(attacked.time, ATTACK_START) // 400 * 400
        expected.append(reported(item_lookups(attacked)[:begin], SMALL_VIEW, n_rows=10_000))
    histories = {history.tobytes() for _, _, history, _ in recorder.calls}
    assert all(history.tobytes() in histories for history in expected)

    # Every fake account is known by then, so none is seen for the first time
    # With full counts, and windows of 8,192 lookups
    rows = user_table(
        small, [FirstSeen()], settings, None, np.random.default_rng(0), window=2
    )
    assert [row["fakes_flagged"] for row in rows if row["budget"] == 100] == [0]


def test_one_day_attack_has_a_full_window():
    events = synthetic(SyntheticConfig(), seed=0)
    start, end = 2 * np.searchsorted(events.time, [ATTACK_START, ATTACK_START + 1])
    scores = replay(item_lookups(events), Popularity(), start, end, GuardView())
    assert scores.n_lookups == 98_304 and set(scores.window.tolist()) == {0}
    assert flag(scores, 0.0, 100) is not None and flag(scores, 0.0, 10) is None


def test_new_real_users_compete_with_fake_ones_for_first_seen(small):
    rows = user_table(small, [FirstSeen()], [STRONG], SMALL_VIEW, np.random.default_rng(0))
    row = next(row for row in rows if row["budget"] == 100)
    assert row["real_users_flagged"] > 0
    assert row["fakes_flagged"] < row["most_possible"]


def test_user_table_reports_the_share_of_fake_users():
    # Without new real users, which `FirstSeen` would flag too
    small = [synthetic(replace(SMALL, arrivals=0), seed) for seed in range(2)]
    scorers = [FirstSeen(), Popularity(), Surge()]
    settings = [replace(STRONG, share=0.002), STRONG]
    rows = user_table(small, scorers, settings, SMALL_VIEW, np.random.default_rng(0))
    assert len(rows) == 3 * 2 * 3
    json.dumps(rows)
    for row in rows:
        assert row["table"] == "user" and row["measurable"] == (row["budget"] == 100)
        assert (row["fakes_flagged"] is None) == (row["budget"] < 100)
    found = {(r["detector"], r["setting"]["share"]): r for r in rows if r["budget"] == 100}
    # Room for 6 flags, against 4 and 100 fake users
    assert found["first seen", 0.002]["most_possible"] == 1.0
    assert found["first seen", 0.05]["most_possible"] == pytest.approx(0.06, abs=0.011)
    few = found["first seen", 0.05]
    assert few["fakes_flagged"] == pytest.approx(few["most_possible"], abs=0.03)
    for row in found.values():
        assert 0 <= row["fakes_flagged"] <= row["most_possible"]
        assert row["interval"][0] <= row["fakes_flagged"] <= row["interval"][1]


# Detectors that read pairs

# 10,000 pairs a day. A window is 24 exchanges in either kind of detector: 9,600 pairs
PAIRS = replace(SMALL, events_per_day=10_000)
PAIRS_VIEW = GuardView(exchange=800, top_k=200)
NEW_ACCOUNTS = NewAccountScorer(window_pairs=9_600, step=400)


@pytest.fixture(scope="module")
def pair_streams():
    return [synthetic(PAIRS, seed) for seed in range(2)]


@pytest.fixture(scope="module")
def pair_table(pair_streams):
    settings = [
        AttackSetting(share=0.01, targets=2), AttackSetting(share=0.01, targets=2, prepared=21)
    ]
    return table(
        pair_streams, settings, PAIRS_VIEW, [Popularity(), Surge(), NEW_ACCOUNTS]
    )


def equal(a, b):
    return a.n_lookups == b.n_lookups and all(
        np.array_equal(getattr(a, name), getattr(b, name)) for name in ("window", "row", "score")
    )


def test_default_scorer_has_the_guards_settings():
    scorer = NewAccountScorer()
    assert (scorer.window_pairs, scorer.age) == (WINDOW_PAIRS, AGE)
    assert scorer.name == NewAccountDetector("t_item_id").name
    # The replay's window and exchange. An exchange has a negative for each positive
    assert 2 * scorer.window_pairs == WINDOW * GuardView().exchange
    assert 2 * scorer.step == GuardView().exchange


def test_scorer_equals_the_guard():
    examples()
    from embedguard.examples import TwoTower, TwoTowerTrainTask, build_ebc

    events = synthetic(replace(PAIRS, items=2_000, days=30, new_items=0), 3)
    start, end = 171_600, 250_000  # not a multiple of the window
    scores = NEW_ACCOUNTS.windows(events, start, end)
    assert set(scores.window.tolist()) == set(range(8)) and scores.n_lookups == 8 * 2 * 9_600

    model = TwoTowerTrainTask(TwoTower(build_ebc(events.n_users, events.n_items, 4)))
    with pytest.warns(UserWarning, match="detects nothing in the first"):
        guard = EmbedGuard(model).add_detector(NewAccountDetector(
            "t_item_id", threshold=0.0, window_pairs=9_600, slots=2**22,
        ))
    found = []
    for i in range(start % 9_600, end, 400):
        part = slice(i, i + 400)
        users, rows = torch.from_numpy(events.user[part]), torch.from_numpy(events.item[part])
        guard.record_pairs("t_item_id", users, rows)
        for alert in guard.step():
            if i >= start:
                window = alert.details["window"] - start // 9_600
                found.append((window, alert.details["row_id"], alert.details["score"]))
    assert found == list(zip(scores.window, scores.row, scores.score)) and len(found) > 100


def test_copied_state_equals_a_full_run(pair_streams):
    events = pair_streams[0]
    start = int(np.searchsorted(events.time, ATTACK_START)) // 400 * 400
    state = NEW_ACCOUNTS.state(events, start)
    end = start + 70_000
    clean = NEW_ACCOUNTS.windows(events, start, end)
    assert len(clean.row) and equal(clean, NEW_ACCOUNTS.windows(events, start, end, state))
    # An attacked run must not leave its accounts in the state
    planned = plan_attacks(events, [STRONG], np.random.default_rng(0))[0]
    attacked, _ = planned.inject(events)
    full = NEW_ACCOUNTS.windows(attacked, start, end)
    assert not equal(full, clean)
    for _ in range(2):
        assert equal(full, NEW_ACCOUNTS.windows(attacked, start, end, state))
    assert equal(clean, NEW_ACCOUNTS.windows(events, start, end, state))
    for other in (start - 9_600, start + 400):
        with pytest.raises(ValueError, match=f"state .* {start}, not {other}"):
            NEW_ACCOUNTS.windows(events, other, end, state)


def test_pair_scores_in_the_table_match_a_plain_run(pair_streams):
    events = pair_streams[0]
    kept = replay_module._Table(
        events, item_lookups, events.n_items, [NEW_ACCOUNTS], PAIRS_VIEW, 24
    )
    for prepared in (0, 7):
        setting = replace(STRONG, share=0.3, prepared=prepared)  # 600 fakes move an exchange
        planned = plan_attacks(events, [setting], np.random.default_rng(0))[0]
        attacked, _ = planned.inject(events)
        start, end = np.searchsorted(attacked.time, [45, 52])
        period, [scores] = kept.attacked(attacked, 7, prepared=prepared > 0)
        assert equal(scores, NEW_ACCOUNTS.windows(attacked, start // 400 * 400, end))
        assert scores.n_lookups == period.n_lookups
    tuning, start = np.searchsorted(events.time, [31, 45])
    before = NEW_ACCOUNTS.windows(events, tuning // 400 * 400, start)
    assert kept.thresholds[0][100] == choose_threshold(before, 100)


def test_state_is_computed_once_unless_accounts_were_prepared(pair_streams, monkeypatch):
    starts = []
    real = NewAccountScorer.state

    def counting(self, events, start):
        starts.append(start)
        return real(self, events, start)

    monkeypatch.setattr(NewAccountScorer, "state", counting)
    settings = [replace(STRONG, targets=1)]
    table(pair_streams[:1] * 2, settings, PAIRS_VIEW, [NEW_ACCOUNTS])
    # For each of the two streams: tuning, and one for all targets and the clean run
    assert len(starts) == 4
    starts.clear()
    table(pair_streams[:1] * 2, [replace(settings[0], prepared=7)], PAIRS_VIEW, [NEW_ACCOUNTS])
    assert len(starts) == 2 * (2 + 4)  # one more for each of four targets


def test_new_account_scorer_finds_a_known_target(pair_table):
    rows = [
        row for row in pair_table
        if row["detector"] == "new_accounts" and row["budget"] == 100
        and row["setting"]["prepared"] == 0 and row["group"] in ("rare", "medium")
    ]
    assert [row["found"] for row in rows] == [[1] * 4] * 2
    assert all(row["view"] == "all pairs of user and item" for row in rows)
    assert all(row["age_pairs"] == 14 * 9_600 for row in rows)


def test_long_prepared_accounts_are_missed(pair_table):
    rows = [
        row for row in pair_table
        if row["detector"] == "new_accounts" and row["setting"]["prepared"] == 21
        and row["budget"] in (10, 100) and row["group"] in ("rare", "medium")
    ]
    assert [row["found"] for row in rows] == [[0] * 4] * 4


def test_both_kinds_are_scored_on_the_same_attacks(pair_table):
    by_detector = {}
    for row in pair_table:
        shared = [row[k] for k in ("setting", "group", "budget", "targets", "measurable",
                                   "real_positives", "fake_positives", "reported_share")]
        by_detector.setdefault(row["detector"], []).append(shared)
    assert by_detector["popularity"] == by_detector["surge"] == by_detector["new_accounts"]
    assert all(row["age_pairs"] is None for row in pair_table if row["detector"] == "surge")
    json.dumps(pair_table)


def test_windows_of_both_kinds_must_have_the_same_length(pair_streams):
    with pytest.raises(ValueError, match="new_accounts.*windows"):
        table(pair_streams[:1], view=PAIRS_VIEW, scorers=[NewAccountScorer(4_800, 400)])


def test_pair_scorer_refuses_what_it_cannot_line_up(pair_streams):
    events = pair_streams[0]
    with pytest.raises(ValueError, match="multiple of step"):
        NewAccountScorer(window_pairs=1_000, step=300)
    with pytest.raises(ValueError, match="multiple of 400"):
        NEW_ACCOUNTS.windows(events, 200_100, 250_000)
    # Only 13 windows have passed, so every user would still look new
    with pytest.raises(ValueError, match="14 windows"):
        NEW_ACCOUNTS.windows(events, 13 * 9_600, 250_000)
    assert len(NEW_ACCOUNTS.windows(events, 14 * 9_600, 250_000).row)
    short = NEW_ACCOUNTS.windows(events, 200_000, 209_000)
    assert (len(short.row), short.n_lookups) == (0, 0)
    with pytest.raises(ValueError, match="keep is 3"):
        NewAccountScorer(9_600, 400, keep=3).windows(events, 200_000, 230_000)


def test_user_table_refuses_a_detector_of_pairs(pair_streams):
    with pytest.raises(ValueError, match="new_accounts.*items"):
        user_table(pair_streams, [NEW_ACCOUNTS], [STRONG], PAIRS_VIEW, np.random.default_rng(0))
