"""Replay: what the guard reports, windows and history, and the baselines."""
import inspect

import numpy as np
import pytest
import torch

from embedguard import EmbedGuard, sync
from embedguard.benchmark.replay import (
    FirstSeen, GuardView, Popularity, Surge, describe, item_lookups, replay, reported, user_lookups,
)
from embedguard.benchmark.scoring import choose_threshold, flag, target_rank
from embedguard.benchmark.streams import ATTACK_START, Events, SyntheticConfig, synthetic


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
        7, 5, np.zeros(5), np.zeros(5), 2.0,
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


def test_one_day_attack_has_a_full_window():
    events = synthetic(SyntheticConfig(), seed=0)
    start, end = 2 * np.searchsorted(events.time, [ATTACK_START, ATTACK_START + 1])
    scores = replay(item_lookups(events), Popularity(), start, end, GuardView())
    assert scores.n_lookups == 98_304 and set(scores.window.tolist()) == {0}
    assert flag(scores, 0.0, 100) is not None and flag(scores, 0.0, 10) is None
