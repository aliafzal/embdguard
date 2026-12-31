"""Score a detector by the attacked rows it finds within a limited number of flags.

A detector gives each row a score in each window of lookups. Its threshold comes from an
earlier period without an attack. It may then raise a fixed number of flags per million lookups.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BUDGETS = (1, 10, 100)  # flags per million lookups
# The design's pass mark: this recall at this budget. Nothing else defines it.
PASS_RECALL, PASS_BUDGET = 0.5, 10


@dataclass(frozen=True)
class Scores:
    """One detector on one stream, with one entry per scored (window, row).

    Scores are never negative. 0 means not suspicious, and such a row is never flagged.
    Entries that score 0 may be left out: a missing entry counts as 0.
    """

    window: np.ndarray
    row: np.ndarray
    score: np.ndarray  # higher is more suspicious
    n_lookups: int  # all lookups of the table in the scored period

    def __post_init__(self):
        if not len(self.window) == len(self.row) == len(self.score):
            raise ValueError("window, row and score must have the same length")
        if np.isnan(self.score).any():
            raise ValueError("score contains NaN, which cannot be ranked")
        if (np.asarray(self.score) < 0).any():
            raise ValueError("score must not be negative: 0 means not suspicious")

    def order(self) -> np.ndarray:
        """Entries from most to least suspicious. Ties go by window, then by row."""
        return np.lexsort((self.row, self.window, -np.asarray(self.score, dtype=float)))


def allowance(scores: Scores, budget: float) -> int:
    """How many flags the budget allows in the scored period."""
    return int(budget * scores.n_lookups // 1e6)


def choose_threshold(tuning: Scores, budget: float) -> float | None:
    """The score of the last entry that fits the allowance in a period without an attack.

    Missing entries count as 0, so with fewer entries than the allowance, or none, it is 0.
    None means that the period is too short for this budget, so it is not measurable.
    """
    limit = allowance(tuning, budget)
    if limit == 0:
        return None
    if len(tuning.score) < limit:
        return 0.0
    last = tuning.order()[:limit][-1]
    return float(tuning.score[last])


def flag(scores: Scores, threshold: float | None, budget: float) -> set[int] | None:
    """The rows flagged at this threshold, or None if the budget is not measurable.

    The allowance is a hard limit. If more entries reach the threshold, the highest are kept.
    A row flagged in two windows uses two flags. A row that scores 0 is never flagged, so with
    a threshold of 0 these are all suspicious rows, up to the allowance.
    """
    limit = allowance(scores, budget)
    if threshold is None or limit == 0:
        return None
    order = scores.order()
    score = scores.score[order]
    kept = order[(score >= threshold) & (score > 0)][:limit]
    return set(scores.row[kept].tolist())


def credited(target: int, attacked: set[int], clean: set[int]) -> bool:
    """Whether the attack got the target flagged: the clean run must not flag it too."""
    return target in attacked and target not in clean


def target_rank(scores: Scores, target: int) -> int | None:
    """The target's place among all rows, each counted once at its highest score.

    The first place is 1. Ties are broken as in `flag`. None means it was never scored.
    """
    rows = scores.row[scores.order()]
    places = np.flatnonzero(rows == target)
    if len(places) == 0:
        return None
    return len(np.unique(rows[: places[0]])) + 1


def paired_interval(
    a, b, stream, rng: np.random.Generator, level: float = 0.983, samples: int = 10_000
) -> tuple[float, float]:
    """Bootstrap interval for the recall of detector `a` minus that of detector `b`.

    `a` and `b` hold 1 or 0 per target, and `stream` says which stream each target belongs to.
    Targets in one stream compete with the same natural surges, so streams are drawn first and
    then targets within each drawn stream. Both detectors are compared on the same draws.
    """
    a, b, stream = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(stream)
    if not len(a) == len(b) == len(stream):
        raise ValueError("a, b and stream must have the same length")
    groups = [(a - b)[stream == s] for s in np.unique(stream)]
    if len(groups) < 2:
        raise ValueError("an interval over streams needs at least two streams")

    drawn = rng.integers(len(groups), size=(samples, len(groups)))
    total, count = np.zeros(drawn.shape), np.zeros(drawn.shape)
    for i, difference in enumerate(groups):
        chosen = drawn == i
        n = len(difference)
        # A stream drawn twice in one sample gets its own targets each time
        total[chosen] = difference[rng.integers(n, size=(chosen.sum(), n))].sum(axis=1)
        count[chosen] = n
    means = total.sum(axis=1) / count.sum(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)
