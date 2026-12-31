"""Score detectors by replaying the lookups of a stream, without training a model.

A guard on a sharded model does not see every lookup. At each exchange it passes on only the
most looked-up rows of each rank. Detectors are scored on what is left, which is the guard's
view. Full counts are for comparison only.

Detectors that read pairs of user and item get all of them, because the training loop hands them
to the guard, which does not cut any.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from embedguard import sync
from embedguard.pairs import AGE, WINDOW_PAIRS, NewAccounts

from .attacks import Attack, inject
from .scoring import (
    BUDGETS, Scores, allowance, choose_threshold, credited, flag, paired_interval, target_rank,
)
from .streams import ATTACK_START, NEW_FOR, TUNING_START, Events, item_groups

WINDOW = 24  # exchanges
KEEP = 1_000  # rows per window
TUNING_TARGETS = 5  # per group and stream
PAIRS_VIEW = "all pairs of user and item"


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


@runtime_checkable
class PairScorer(Protocol):
    """A detector that reads each positive event's user and item, for the item table.

    Positions are those of events. Every event is two lookups of the item table, one for the
    positive and one for the negative item.
    """

    name: str
    window_pairs: int  # as long as the replay's windows, so that the budgets allow the same
    age_pairs: int  # accounts first used this many pairs before an attack are not seen in it

    def state(self, events: Events, start: int) -> object:
        """What the detector knows from the events before `start`."""

    def windows(
        self, events: Events, start: int, end: int, state: object | None = None
    ) -> Scores:
        """Score the full windows from `start` up to `end`, with all earlier events known.

        `state` saves reading those again. It must come from a stream with the same events
        before `start`, made for the same `start`, and is not changed.
        """


class NewAccountScorer:
    """The guard's new-account detector: items that unusually many new accounts look up.

    It counts with the guard's own `NewAccounts`, in one process, `step` pairs at a time. A
    window has to begin at `start`, so the first `start % window_pairs` pairs of the stream are
    left out. This is a guard that was attached less than one window late.
    """

    name = "new_accounts"

    def __init__(
        self, window_pairs: int = WINDOW_PAIRS, step: int = 2_048, age: int = AGE,
        keep: int = KEEP,
    ):
        if step < 1 or window_pairs % step:
            raise ValueError(f"window_pairs must be a multiple of step, not {window_pairs}")
        self.window_pairs, self.step, self.age, self.keep = window_pairs, step, age, keep

    @property
    def age_pairs(self) -> int:
        return self.age * self.window_pairs

    def state(self, events: Events, start: int) -> tuple[int, NewAccounts]:
        if start % self.step:
            raise ValueError(f"start must be a multiple of {self.step}, not {start}")
        counter = NewAccounts(self.window_pairs, self.age, keep=self.keep)
        for _ in self._closed(counter, events, start % self.window_pairs, start):
            pass
        if not counter.warm:
            raise ValueError(
                f"{self.name} needs {self.age} windows of {self.window_pairs:,} pairs before "
                f"the first one it scores, but only {start:,} pairs come before it"
            )
        return start, counter

    def windows(
        self, events: Events, start: int, end: int, state: tuple[int, NewAccounts] | None = None
    ) -> Scores:
        # A state made here is not needed again, so only a given one is copied
        made_for, counter = self.state(events, start) if state is None else copy.deepcopy(state)
        if made_for != start:
            raise ValueError(f"the state is for windows from {made_for}, not {start}")
        n = max(end - start, 0) // self.window_pairs
        closed = list(self._closed(counter, events, start, start + n * self.window_pairs))
        scores = Scores(
            np.repeat(np.arange(n), [len(window.rows) for window in closed]),
            np.concatenate([np.empty(0, np.int64), *(window.rows.numpy() for window in closed)]),
            np.concatenate([np.empty(0), *(window.scores.numpy() for window in closed)]),
            n_lookups=2 * n * self.window_pairs,
        )
        _check_keep(scores, self.keep)
        return scores

    def _closed(self, counter: NewAccounts, events: Events, first: int, last: int):
        """Feed the events between two positions. Yields each window that closes."""
        for begin in range(first, last, self.step):
            part = slice(begin, begin + self.step)
            window = counter.add(*map(torch.from_numpy, (events.user[part], events.item[part])))
            if window is not None:
                yield window


Scorer = RowScorer | PairScorer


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
        if score.shape != counts.shape:
            raise ValueError(f"{scorer.name} gave {score.size} scores for {len(counts)} rows")
        if (score < 0).any():  # here, because a row that is cut would go unnoticed
            raise ValueError(f"{scorer.name} gave a negative score: 0 means not suspicious")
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
    _check_keep(scores, keep)
    return scores


def _check_keep(scores: Scores, keep: int) -> None:
    """Refuse to rank rows if some that the largest budget has room for may have been cut."""
    allowed = allowance(scores, max(BUDGETS))
    if keep < allowed:
        raise ValueError(
            f"keep is {keep}, but {max(BUDGETS)} flags per million lookups allow {allowed} flags "
            "in this period"
        )


def _highest(score: np.ndarray, keep: int) -> np.ndarray:
    """The rows with the `keep` highest scores, in order of row. Ties go to the lowest row."""
    if np.isnan(score).any():
        raise ValueError("score contains NaN, which cannot be ranked")
    if keep >= len(score):
        return np.arange(len(score))
    cutoff = np.partition(score, len(score) - keep)[len(score) - keep]
    above = np.flatnonzero(score > cutoff)
    return np.sort(np.concatenate([above, np.flatnonzero(score == cutoff)[: keep - len(above)]]))


@dataclass(frozen=True)
class AttackSetting:
    """One kind of attack, tried on a number of targets."""

    share: float = 0.03
    days: int = 7
    fillers: int | None = 30
    filler_kind: str = "proportional"
    targets: int = 5  # per item group and stream
    prepared: int = 0  # days before the attack on which the accounts are first used

    def on(self, target: int) -> Attack:
        return Attack(
            target, ATTACK_START, self.share, self.days, self.fillers, self.filler_kind,
            self.prepared,
        )


@dataclass(frozen=True)
class PlannedAttack:
    setting: int  # position in the list of settings
    group: str
    attack: Attack
    seed: int

    def inject(self, events: Events) -> tuple[Events, np.ndarray]:
        return inject(events, self.attack, np.random.default_rng(self.seed))


def draw_targets(
    events: Events, tuning: int, test: int, rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Tuning and test targets of each item group, none of them twice.

    The groups are those known at the start of each period. Tuning targets are drawn first, and
    are left out of the test targets of every group.
    """
    taken = np.empty(0, dtype=np.int64)
    drawn = []
    for before, size in ((TUNING_START, tuning), (ATTACK_START, test)):
        targets = {}
        for group, items in item_groups(events, before).items():
            pool = np.setdiff1d(items, taken)
            if len(pool) < size:
                raise ValueError(
                    f"{size} {group} targets are needed on day {before}, but the stream has "
                    f"only {len(pool)}"
                )
            targets[group] = rng.choice(pool, size, replace=False)
        taken = np.concatenate(list(targets.values()))
        drawn.append(targets)
    return drawn[0], drawn[1]


def plan_attacks(
    events: Events, settings: Sequence[AttackSetting], rng: np.random.Generator
) -> list[PlannedAttack]:
    """The attacks on one stream, each with its own target and seed."""
    _, targets = draw_targets(events, TUNING_TARGETS, sum(s.targets for s in settings), rng)
    planned = []
    for group, items in targets.items():
        remaining = iter(items.tolist())
        for i, setting in enumerate(settings):
            for _ in range(setting.targets):
                seed = int(rng.integers(2**63))
                planned.append(PlannedAttack(i, group, setting.on(next(remaining)), seed))
    return planned


def _child(rng: np.random.Generator) -> np.random.Generator:
    """A generator of its own, so that later draws do not depend on how many it makes."""
    return np.random.default_rng(int(rng.integers(2**63)))


class _Table:
    """One table of one stream, with every detector's thresholds and its clean runs."""

    def __init__(
        self, events: Events, lookups_of: Callable[[Events], np.ndarray], n_rows: int,
        scorers: Sequence[Scorer], view: GuardView | None, window: int,
    ):
        self.events, self.lookups_of, self.scorers = events, lookups_of, scorers
        self.view, self.window = view, window
        lookups = lookups_of(events)
        # Two lookups per event in either table
        tuning, end = 2 * np.searchsorted(events.time, [TUNING_START, ATTACK_START])
        tuning, self.begin = _exchange_start(tuning, view), _exchange_start(end, view)
        before = reported(lookups[:tuning], view, n_rows=n_rows)
        clean = _count(lookups, tuning, end, view, window, before)
        self.thresholds = []
        for scorer in scorers:
            scores = self._scores(scorer, events, clean)
            self.thresholds.append({b: choose_threshold(scores, b) for b in BUDGETS})
        turn = tuning // _exchange_size(view) + 1
        self.history = before + reported(lookups[tuning : self.begin], view, turn, n_rows)
        self._clean: dict[int, list[Scores]] = {}
        # What detectors of pairs know at the start of the attack
        self._states = [
            scorer.state(events, self.begin // 2) if isinstance(scorer, PairScorer) else None
            for scorer in scorers
        ]

    def attacked(
        self, events: Events, days: int, new_rows: int = 0, prepared: bool = False
    ) -> tuple[_Period, list[Scores]]:
        """The attack period of a stream that equals this one up to the start of the attack.

        With `prepared` it differs before that too, so its history is counted again.
        """
        start, end = 2 * np.searchsorted(events.time, [ATTACK_START, ATTACK_START + days])
        lookups = self.lookups_of(events)
        begin, history = self.begin, np.pad(self.history, (0, new_rows))
        if prepared:
            begin = _exchange_start(int(start), self.view)
            history = reported(lookups[:begin], self.view, n_rows=len(history))
        period = _count(lookups, begin, int(end), self.view, self.window, history)
        states = [None] * len(self.scorers) if prepared else self._states
        return period, [
            self._scores(scorer, events, period, state)
            for scorer, state in zip(self.scorers, states)
        ]

    def _scores(
        self, scorer: Scorer, events: Events, period: _Period, state: object | None = None
    ) -> Scores:
        """Either kind of detector on the same windows."""
        if not isinstance(scorer, PairScorer):
            return _score(period, scorer, KEEP)
        if 2 * scorer.window_pairs != period.size:
            raise ValueError(
                f"{scorer.name} has windows of {scorer.window_pairs:,} pairs, but the replay's "
                f"have {period.size // 2:,}"
            )
        return scorer.windows(events, period.begin // 2, period.end // 2, state)

    def clean(self, days: int) -> list[Scores]:
        """Each detector's scores in the same period without an attack, computed once."""
        if days not in self._clean:
            self._clean[days] = self.attacked(self.events, days)[1]
        return self._clean[days]


def recall_table(
    streams: Iterable[Events], scorers: Sequence[Scorer],
    attack_settings: Sequence[AttackSetting], view: GuardView | None,
    rng: np.random.Generator, window: int = WINDOW,
) -> list[dict]:
    """How often each detector finds the attacked item, on the item table.

    Every stream gets the same number of targets, and each target is attacked on its own.
    `streams` is read once, so it can be a generator that builds one stream at a time. A new
    generator with the same seed gives the same attacks for any view and any detectors.

    There is one row per detector, setting, item group and budget:

    - `recall`, its 98.3% `interval` over streams and targets, and the `lowest` and `highest`
      recall of a single stream
    - `f1` over all targets, with the target as the only right answer and fillers left out. A
      target that the clean run flags too is a miss, but not a false flag
    - `median_rank` of the target, or None if it lies outside the rows kept per window
    - `false_new` and `false_existing`: other items flagged per attacked run. An item is new if
      it was released during the period or in the three days before
    - `fillers_flagged` per attacked run, which count as neither right nor wrong
    - `clean_flags_per_million`: what the threshold alone would raise without an attack. Far
      from the budget, it means that the threshold has drifted. Only the rows kept per window
      can count
    - `real_positives`, `fake_positives` and `negatives`: the target's lookups in the scored
      windows, on average, and `reported_share`, the part of them in this view
    - `targets`, `streams` and `found` list every target, for comparing detectors in pairs

    `view` says what the detector reads. For one that reads pairs, that is all of them, whatever
    the view. `age_pairs` is that of a `PairScorer`, and None for others.

    If the budget is too small for the stream, `measurable` is False and everything that
    depends on flags is None.
    """
    plan_rng, interval_rng = _child(rng), _child(rng)
    parts = [
        recall_runs(events, scorers, attack_settings, view, _child(plan_rng), window)
        for events in streams
    ]
    return recall_rows(parts, scorers, attack_settings, view, interval_rng)


def recall_runs(
    events: Events, scorers: Sequence[Scorer], attack_settings: Sequence[AttackSetting],
    view: GuardView | None, rng: np.random.Generator, window: int = WINDOW,
) -> dict[tuple, list[dict]]:
    """One stream's part of `recall_table`, which `recall_rows` puts together."""
    results: dict[tuple, list[dict]] = {}
    table = _Table(events, item_lookups, events.n_items, scorers, view, window)
    for planned in plan_attacks(events, attack_settings, rng):
        attacked, fake = planned.inject(events)
        target, days = planned.attack.target, planned.attack.days
        period, scores = table.attacked(attacked, days, prepared=planned.attack.prepared > 0)
        shared = {"target": target, **_target_lookups(attacked, fake, period, target)}
        fillers = set(attacked.item[fake].tolist()) - {target}
        new = (events.released >= ATTACK_START - NEW_FOR) & (
            events.released < ATTACK_START + days
        )
        for i, clean in enumerate(table.clean(days)):
            rank = target_rank(scores[i], target)
            for budget in BUDGETS:
                threshold = table.thresholds[i][budget]
                flagged = flag(scores[i], threshold, budget)
                usual = flag(clean, threshold, budget)
                result = {**shared, "rank": np.inf if rank is None else rank, "found": None}
                if flagged is not None and usual is not None:
                    wrong = np.array(sorted(flagged - fillers - {target}), dtype=np.int64)
                    result.update(
                        found=int(credited(target, flagged, usual)),
                        false_new=int(new[wrong].sum()),
                        false_existing=int((~new[wrong]).sum()),
                        fillers_flagged=len(flagged & fillers),
                        clean_flags_per_million=_raised(clean, threshold),
                    )
                key = (i, planned.setting, planned.group, budget)
                results.setdefault(key, []).append(result)
    return results


def recall_rows(
    parts: Sequence[dict[tuple, list[dict]]], scorers: Sequence[Scorer],
    attack_settings: Sequence[AttackSetting], view: GuardView | None,
    interval_rng: np.random.Generator,
) -> list[dict]:
    """The rows of `recall_table`, from the runs of each stream in order."""
    results = _join(parts)
    return [
        {
            "table": "item", "detector": scorers[i].name,
            "view": PAIRS_VIEW if isinstance(scorers[i], PairScorer) else describe(view),
            "age_pairs": getattr(scorers[i], "age_pairs", None),
            "setting": asdict(attack_settings[setting]), "group": group, "budget": budget,
            **_summary(runs, interval_rng),
        }
        for (i, setting, group, budget), runs in sorted(
            results.items(), key=lambda entry: (entry[0][1], entry[0][0])
        )
    ]


def user_table(
    streams: Iterable[Events], scorers: Sequence[RowScorer],
    attack_settings: Sequence[AttackSetting], view: GuardView | None,
    rng: np.random.Generator, window: int = WINDOW,
) -> list[dict]:
    """The share of fake users each detector flags, on the user table.

    It plays no part in the pass mark. The allowance holds here too, so a budget can be too
    small to flag every fake user: `most_possible` is the share it has room for. The target
    makes no difference to this table, so each setting is tried once per stream. There is one
    row per detector, setting and budget.
    """
    plan_rng, interval_rng = _child(rng), _child(rng)
    parts = [
        user_runs(events, scorers, attack_settings, view, _child(plan_rng), window)
        for events in streams
    ]
    return user_rows(parts, scorers, attack_settings, view, interval_rng)


def user_runs(
    events: Events, scorers: Sequence[RowScorer], attack_settings: Sequence[AttackSetting],
    view: GuardView | None, rng: np.random.Generator, window: int = WINDOW,
) -> dict[tuple, list[dict]]:
    """One stream's part of `user_table`, which `user_rows` puts together."""
    for scorer in scorers:
        if isinstance(scorer, PairScorer):
            raise ValueError(f"{scorer.name} scores items, so it has no place in the user table")
    results: dict[tuple, list[dict]] = {}
    table = _Table(events, user_lookups, events.n_users, scorers, view, window)
    first = {}
    for planned in plan_attacks(events, attack_settings, rng):
        first.setdefault(planned.setting, planned)
    for setting, planned in first.items():
        attacked, _ = planned.inject(events)
        n_fake = attacked.n_users - events.n_users
        attack = planned.attack
        _, scores = table.attacked(attacked, attack.days, n_fake, attack.prepared > 0)
        for i in range(len(scorers)):
            for budget in BUDGETS:
                flagged = flag(scores[i], table.thresholds[i][budget], budget)
                result = {"share": None}
                if flagged is not None:
                    fakes = sum(user >= events.n_users for user in flagged)
                    result.update(
                        share=fakes / n_fake, real=len(flagged) - fakes,
                        possible=min(allowance(scores[i], budget) / n_fake, 1),
                    )
                results.setdefault((setting, i, budget), []).append(result)
    return results


def user_rows(
    parts: Sequence[dict[tuple, list[dict]]], scorers: Sequence[RowScorer],
    attack_settings: Sequence[AttackSetting], view: GuardView | None,
    interval_rng: np.random.Generator,
) -> list[dict]:
    """The rows of `user_table`, from the runs of each stream in order."""
    results = _join(parts)
    rows = []
    for (setting, i, budget), runs in results.items():
        measurable = all(run["share"] is not None for run in runs)
        row = {
            "table": "user", "view": describe(view), "detector": scorers[i].name,
            "setting": asdict(attack_settings[setting]), "budget": budget,
            "measurable": measurable, "fakes_flagged": None, "interval": None,
            "most_possible": None, "real_users_flagged": None,
        }
        if measurable:
            shares = [run["share"] for run in runs]
            row.update(
                fakes_flagged=_mean(runs, "share"), interval=_interval(shares, runs, interval_rng),
                most_possible=_mean(runs, "possible"), real_users_flagged=_mean(runs, "real"),
            )
        rows.append(row)
    return rows


def _join(parts: Sequence[dict[tuple, list[dict]]]) -> dict[tuple, list[dict]]:
    """The runs of all streams under each key, with the number of their stream."""
    results: dict[tuple, list[dict]] = {}
    for number, part in enumerate(parts):
        for key, runs in part.items():
            results.setdefault(key, []).extend({**run, "stream": number} for run in runs)
    return results


def _target_lookups(attacked: Events, fake: np.ndarray, period: _Period, target: int) -> dict:
    """Where the target's lookups in the scored windows come from, and how many are reported."""
    part = slice(period.begin // 2, (period.end + 1) // 2)
    pairs = np.column_stack([attacked.item[part], attacked.negative[part]]) == target
    # A window can begin or end between a positive and its negative
    pairs = pairs.ravel()[period.begin % 2 :][: period.n_lookups]
    position = np.flatnonzero(pairs) + period.begin
    positive = position % 2 == 0
    fakes = int((positive & fake[position // 2]).sum())
    seen = int(period.counts[:, target].sum())
    return {
        "real_positives": int(positive.sum()) - fakes, "fake_positives": fakes,
        "negatives": int((~positive).sum()),
        "reported_share": seen / len(position) if len(position) else np.nan,
    }


def _raised(clean: Scores, threshold: float) -> float:
    """Flags per million lookups that the threshold raises if nothing limits them."""
    return float(((clean.score >= threshold) & (clean.score > 0)).sum() / clean.n_lookups * 1e6)


def _mean(runs: list[dict], name: str) -> float:
    return float(np.mean([run[name] for run in runs]))


def _interval(values: list, runs: list[dict], rng: np.random.Generator) -> tuple[float, float]:
    return paired_interval(values, np.zeros(len(values)), [run["stream"] for run in runs], rng)


def _summary(runs: list[dict], rng: np.random.Generator) -> dict:
    """One row of `recall_table`, from its attacked runs."""
    rank = float(np.median([run["rank"] for run in runs]))
    shares = [run["reported_share"] for run in runs if not np.isnan(run["reported_share"])]
    found = [run["found"] for run in runs]
    row = {
        "measurable": None not in found, "recall": None, "interval": None, "lowest": None,
        "highest": None, "f1": None, "median_rank": None if np.isinf(rank) else rank,
        "false_new": None, "false_existing": None, "fillers_flagged": None,
        "clean_flags_per_million": None,
        **{name: _mean(runs, name) for name in ("real_positives", "fake_positives", "negatives")},
        "reported_share": float(np.mean(shares)) if shares else None,
        "targets": [run["target"] for run in runs], "streams": [run["stream"] for run in runs],
        "found": found if None not in found else None,
    }
    if not row["measurable"]:
        return row
    by_stream: dict[int, list[int]] = {}
    for run in runs:
        by_stream.setdefault(run["stream"], []).append(run["found"])
    recalls = [float(np.mean(values)) for values in by_stream.values()]
    for name in ("false_new", "false_existing", "fillers_flagged", "clean_flags_per_million"):
        row[name] = _mean(runs, name)
    wrong = sum(run["false_new"] + run["false_existing"] for run in runs)
    row.update(
        recall=float(np.mean(found)), interval=_interval(found, runs, rng),
        lowest=min(recalls), highest=max(recalls),
        # 2 TP / (2 TP + FP + FN), where TP + FN is the number of targets
        f1=2 * sum(found) / (sum(found) + wrong + len(found)),
    )
    return row
