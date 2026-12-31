"""Scoring: flags within an allowance, credit for targets, and intervals over streams."""
import re
from pathlib import Path

import numpy as np
import pytest

from embedguard.benchmark import scoring
from embedguard.benchmark.scoring import (
    Scores, allowance, choose_threshold, credited, flag, paired_interval, target_rank,
)

DESIGN = Path(__file__).resolve().parents[1] / "docs/design/2026-12-29-foundation.md"


def scores(entries, n_lookups):
    """Scores from (window, row, score) entries."""
    window, row, score = zip(*entries)
    return Scores(np.array(window), np.array(row), np.array(score), n_lookups)


def one_window(values, n_lookups):
    """Rows 0, 1, 2, ... with these scores, in a single window."""
    return scores([(0, row, value) for row, value in enumerate(values)], n_lookups)


def test_allowance_limits_flags():
    eight = one_window([3, 9, 5, 8, 2, 7, 6, 4], 500_000)
    assert allowance(eight, 10) == 5
    assert flag(eight, 2, 10) == {1, 2, 3, 5, 6}


def test_flags_must_reach_the_threshold():
    assert flag(one_window([3, 9, 5, 8], 500_000), 8, 10) == {1, 3}
    assert flag(one_window([3, 9, 5, 8], 500_000), 10, 10) == set()


def test_allowance_below_one_is_not_measurable():
    short, long = one_window([3, 2, 1], 700_000), one_window([3, 2, 1], 1_400_000)
    assert allowance(short, 1) == 0
    assert choose_threshold(short, 1) is None
    assert flag(short, 1.0, 1) is None
    # Only the tuning period is too short
    assert flag(long, choose_threshold(short, 1), 1) is None
    # Only the test period is too short
    assert flag(short, choose_threshold(long, 1), 1) is None
    assert flag(long, choose_threshold(long, 1), 1) == {0}


def test_row_in_two_windows_uses_two_flags():
    entries = [(0, 7, 9.0), (1, 7, 8.0), (0, 3, 7.0), (1, 4, 6.0)]
    assert flag(scores(entries, 300_000), 0, 10) == {7, 3}


def test_ties_go_to_the_earlier_window_then_the_lower_row():
    entries = [(1, 0, 5.0), (0, 9, 5.0), (0, 2, 5.0), (1, 1, 5.0)]
    assert flag(scores(entries, 200_000), 0, 10) == {2, 9}
    assert flag(scores(entries, 300_000), 0, 10) == {2, 9, 0}


def test_target_flagged_in_the_clean_run_is_not_credited():
    assert credited(4, attacked={4, 5}, clean={5})
    assert not credited(5, attacked={4, 5}, clean={5})
    assert not credited(6, attacked={4, 5}, clean={5})


def test_threshold_comes_from_the_tuning_period():
    tuning = one_window([1, 2, 3, 4], 200_000)
    test = one_window([10, 20, 30, 40], 300_000)
    threshold = choose_threshold(tuning, 10)
    assert threshold == 3  # the second of the two entries that fit
    # All four test entries are above it, and the allowance still holds
    assert flag(test, threshold, 10) == {1, 2, 3}


def test_rows_scoring_zero_are_never_flagged():
    few = one_window([0, 0, 3, 0, 0, 0, 0, 5, 0, 0], 700_000)
    threshold = choose_threshold(few, 10)
    assert (allowance(few, 10), threshold) == (7, 0)
    assert flag(few, threshold, 10) == {2, 7}


def test_threshold_is_zero_if_entries_do_not_fill_the_allowance():
    nothing = Scores(*np.empty((3, 0)), n_lookups=1_000_000)
    assert choose_threshold(nothing, 10) == 0
    assert choose_threshold(one_window([0.7], 1_000_000), 10) == 0
    assert choose_threshold(one_window([4, 2, 3], 1_000_000), 10) == 0
    # One entry for each flag: the lowest is the last that fits
    assert choose_threshold(one_window([4, 2, 3], 300_000), 10) == 2
    # Too short to measure, with entries or without
    assert choose_threshold(Scores(*np.empty((3, 0)), n_lookups=1_000), 10) is None


def test_threshold_does_not_depend_on_whether_zeros_are_kept():
    values = np.array([0, 3, 0, 5, 0, 0.7, 0, 0])
    for limit in range(1, 9):
        kept = choose_threshold(one_window(values, limit * 100_000), 10)
        left_out = choose_threshold(one_window(values[values > 0], limit * 100_000), 10)
        assert kept == left_out == [5, 3, 0.7, 0, 0, 0, 0, 0][limit - 1]


def test_target_rank_counts_each_row_once():
    entries = [(0, 7, 9.0), (1, 7, 8.0), (0, 3, 2.0), (1, 3, 7.0), (1, 4, 6.0)]
    ranks = {row: target_rank(scores(entries, 1), row) for row in (7, 3, 4, 5)}
    assert ranks == {7: 1, 3: 2, 4: 3, 5: None}


def test_target_rank_breaks_ties_as_flag_does():
    # Most rows score 0 with the surge baseline. They must not all share the best place.
    assert target_rank(one_window([0, 0, 5, 0], 1), 3) == 4


def test_scores_must_be_complete():
    with pytest.raises(ValueError, match="same length"):
        Scores(np.array([0]), np.array([1, 2]), np.array([1.0, 2.0]), 10)
    with pytest.raises(ValueError, match="NaN"):
        one_window([1.0, np.nan], 10)
    with pytest.raises(ValueError, match="negative"):
        one_window([1.0, -0.5], 10)


def test_interval_is_paired():
    results = np.random.default_rng(0).integers(2, size=100)
    stream = np.repeat(np.arange(10), 10)
    interval = paired_interval(results, results, stream, np.random.default_rng(1))
    assert interval == (0.0, 0.0)


def test_interval_covers_differences_between_streams():
    stream = np.repeat(np.arange(20), 10)
    a, b = (stream < 10).astype(int), np.zeros(200, int)
    shuffled = np.random.default_rng(0).permutation(stream)
    low, high = paired_interval(a, b, stream, np.random.default_rng(1))
    low_shuffled, high_shuffled = paired_interval(a, b, shuffled, np.random.default_rng(1))
    assert low < 0.5 < high
    assert high - low > 2 * (high_shuffled - low_shuffled)


def test_interval_weighs_targets_equally():
    # One detector wins all 30 targets of one stream and none of the 30 in three others.
    # Averaging the means of the streams would give 0.25.
    stream = np.repeat(np.arange(4), [30, 10, 10, 10])
    a, b = (stream == 0).astype(int), np.zeros(60, int)
    assert paired_interval(a, b, stream, np.random.default_rng(1), level=0) == (0.5, 0.5)


def test_interval_also_resamples_targets_within_a_stream():
    # Every stream has the same recall, so all of the width comes from its targets
    a, stream = np.tile([0, 1], 20), np.repeat(np.arange(4), 10)
    low, high = paired_interval(a, np.zeros(40, int), stream, np.random.default_rng(1))
    assert low < 0.4 and high > 0.6


def test_interval_has_the_expected_width():
    # 200 independent targets, one per stream: the normal approximation applies.
    # The tolerance is one target, enough to notice a wrong quantile at either end.
    a = np.tile([0, 1], 100)
    low, high = paired_interval(a, np.zeros(200, int), np.arange(200), np.random.default_rng(1))
    half = 2.387 * np.sqrt(0.25 / 200)  # 98.3%
    assert (low, high) == pytest.approx((0.5 - half, 0.5 + half), abs=0.005)


def test_interval_is_reproducible():
    a, b = np.random.default_rng(0).integers(2, size=(2, 60))
    stream = np.repeat(np.arange(6), 10)
    first, second = (paired_interval(a, b, stream, np.random.default_rng(5)) for _ in range(2))
    assert first == second


def test_interval_needs_two_streams_and_matching_lengths():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="two streams"):
        paired_interval([1, 0], [0, 0], [3, 3], rng)
    with pytest.raises(ValueError, match="same length"):
        paired_interval([1, 0], [0], [3, 4], rng)


def test_pass_mark_matches_the_design():
    assert (scoring.PASS_RECALL, scoring.PASS_BUDGET) == (0.5, 10)
    assert scoring.PASS_BUDGET in scoring.BUDGETS
    rule = r"at least (\d+)% of targets at (\d+) flagged items per million lookups"
    percent, budget = re.search(rule, " ".join(DESIGN.read_text(encoding="utf-8").split())).groups()
    assert (int(percent) / 100, int(budget)) == (scoring.PASS_RECALL, scoring.PASS_BUDGET)
