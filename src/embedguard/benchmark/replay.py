"""Score detectors by replaying the lookups of a stream, without training a model.

A guard on a sharded model does not see every lookup. At each exchange it passes on only the
most looked-up rows of each rank. Detectors are scored on what is left, which is the guard's
view. Full counts are for comparison only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from embedguard import sync

from .scoring import BUDGETS, Scores, allowance
from .streams import Events

WINDOW = 24  # exchanges
KEEP = 1_000  # rows per window


class RowScorer(Protocol):
    """A detector that says how suspicious each row is in one window of lookups."""

    name: str

    def score(
        self, counts: np.ndarray, n_window: int, history: np.ndarray, n_history: int
    ) -> np.ndarray:
        """One score per row, never negative. 0 means not suspicious.

        `counts` and `history` hold the reported lookups per row, in this window and before it.
        `n_window` and `n_history` are all lookups in the same periods. The guard cuts rows, so
        `counts.sum()` can be far lower than `n_window`.
        """


class Popularity:
    """Baseline A: the most looked-up rows."""

    name = "popularity"

    def score(self, counts, n_window, history, n_history):
        return counts.astype(float)


class Surge:
    """Baseline B: rows looked up more often than their own history predicts.

    The score is minus the log Poisson probability of the count, or 0 if the count is not above
    the expected one.
    """

    name = "surge"

    def score(self, counts, n_window, history, n_history):
        expected = np.maximum((history + 1) * n_window / (n_history + n_window), 0.05)
        log_factorial = np.cumsum(np.log(np.maximum(np.arange(counts.max() + 1), 1)))
        surprise = expected - counts * np.log(expected) + log_factorial[counts]
        return np.where(counts > expected, surprise, 0)


class FirstSeen:
    """For the user table: the lookups of rows that were never reported before."""

    name = "first seen"

    def score(self, counts, n_window, history, n_history):
        return np.where(history == 0, counts, 0).astype(float)


def item_lookups(events: Events) -> np.ndarray:
    """The item table's lookups: each positive item, then its negative."""
    return np.column_stack([events.item, events.negative]).ravel()


def user_lookups(events: Events) -> np.ndarray:
    """The user table's lookups: each user twice, for the positive and the negative item."""
    return np.repeat(events.user, 2)


@dataclass(frozen=True)
class GuardView:
    """What a guard on a sharded model passes on to its detectors.

    The default stands for one rank that exchanges after every step of 2,048 positives and as
    many negatives. More ranks pass on more rows.
    """

    exchange: int = 4_096  # lookups of the table between two exchanges
    top_k: int = 1_000

    def __post_init__(self):
        if self.exchange < 1 or self.top_k < 1:
            raise ValueError("exchange and top_k must be at least 1")


def describe(view: GuardView | None) -> str:
    """The view in words, for reports."""
    if view is None:
        return "full counts, not what the guard sees on a sharded model"
    return (
        f"what the guard passes on for a sharded model: one rank, the {view.top_k:,} most "
        f"looked-up rows of every {view.exchange:,} lookups"
    )


def reported(
    lookups: np.ndarray, view: GuardView | None, first_exchange: int = 1, n_rows: int = 0
) -> np.ndarray:
    """How often each row is reported, summed over the exchanges. None means full counts.

    The exchanges are numbered from `first_exchange`, because the number decides between rows
    that tie. The guard's first exchange is number 1. The result has at least `n_rows` entries.
    """
    n_rows = max(n_rows, int(lookups.max()) + 1 if len(lookups) else 0)
    if view is None:
        return np.bincount(lookups, minlength=n_rows)
    total = np.zeros(n_rows, dtype=np.int64)
    for turn, begin in enumerate(range(0, len(lookups), view.exchange), first_exchange):
        part = torch.from_numpy(lookups[begin : begin + view.exchange])
        rows, counts, top = sync.select_top(part, view.top_k, turn)
        total[rows[top].numpy()] += counts[top].numpy()  # the rows are distinct
    return total


def replay(
    lookups: np.ndarray, scorer: RowScorer, start: int, end: int, view: GuardView | None,
    window: int = WINDOW, keep: int = KEEP,
) -> Scores:
    """Score the full windows between two positions in the lookups of one table.

    A window is a number of exchanges. With full counts it has the same length as in the default
    view. Exchanges run from the start of the stream, so the first window begins with the
    exchange that `start` falls in, a little before `start` itself. A last window that is not
    full is left out, and its lookups do not count towards the allowance.

    Only the `keep` highest-scoring rows of each window are returned. Ties go to the lowest row.
    """
    n_rows = int(lookups.max()) + 1 if len(lookups) else 0
    begin = _exchange_start(start, view)
    history = reported(lookups[:begin], view, n_rows=n_rows)
    return _score(_count(lookups, begin, end, view, window, history), scorer, keep)


@dataclass(frozen=True)
class _Period:
    """The reported counts of consecutive full windows, and of all lookups before them."""

    begin: int  # position of the first lookup
    size: int  # lookups per window
    counts: np.ndarray  # window, row
    history: np.ndarray

    @property
    def end(self) -> int:
        return self.begin + self.n_lookups

    @property
    def n_lookups(self) -> int:
        return len(self.counts) * self.size


def _exchange_size(view: GuardView | None) -> int:
    return (view or GuardView()).exchange


def _exchange_start(position: int, view: GuardView | None) -> int:
    return position - position % _exchange_size(view)


def _count(
    lookups: np.ndarray, begin: int, end: int, view: GuardView | None, window: int,
    history: np.ndarray,
) -> _Period:
    """Count the full windows from `begin`, which is the start of an exchange, up to `end`."""
    if window < 1:
        raise ValueError("a window must have at least 1 exchange")
    size, n_rows = window * _exchange_size(view), len(history)
    counts = np.empty((max(end - begin, 0) // size, n_rows), dtype=np.int64)
    for i in range(len(counts)):
        first = begin + i * size
        turn = first // _exchange_size(view) + 1
        counts[i] = reported(lookups[first : first + size], view, turn, n_rows)
    return _Period(begin, size, counts, history)


def _score(period: _Period, scorer: RowScorer, keep: int) -> Scores:
    windows, rows, values = [], [], []
    history = period.history.copy()
    for i, counts in enumerate(period.counts):
        # The scorer gets copies, so it can neither change these counts nor see later ones
        score = scorer.score(
            counts.copy(), period.size, history.copy(), period.begin + i * period.size
        )
        score = np.asarray(score, dtype=float)
        kept = _highest(score, keep)
        windows.append(np.full(len(kept), i))
        rows.append(kept)
        values.append(score[kept])
        history += counts
    empty = np.empty(0, dtype=np.int64)
    scores = Scores(
        np.concatenate([empty, *windows]), np.concatenate([empty, *rows]),
        np.concatenate([np.empty(0), *values]), period.n_lookups,
    )
    if keep < allowance(scores, max(BUDGETS)):
        raise ValueError(
            f"keep is {keep}, but {max(BUDGETS)} flags per million lookups allow "
            f"{allowance(scores, max(BUDGETS))} flags in this period"
        )
    return scores


def _highest(score: np.ndarray, keep: int) -> np.ndarray:
    """The rows with the `keep` highest scores, in order of row. Ties go to the lowest row."""
    if np.isnan(score).any():
        raise ValueError("score contains NaN, which cannot be ranked")
    if keep >= len(score):
        return np.arange(len(score))
    cutoff = np.partition(score, len(score) - keep)[len(score) - keep]
    above = np.flatnonzero(score > cutoff)
    return np.sort(np.concatenate([above, np.flatnonzero(score == cutoff)[: keep - len(above)]]))
