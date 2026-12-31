"""New-account detector: names items that unusually many new accounts look up.

Fake accounts that push an item are often created for that purpose. An item whose users are
new far more often than those of other items may be such a target.
"""
import math

import numpy as np

from embedguard.alerts import Alert
from embedguard.detectors import BaseDetector
from embedguard.pairs import ItemScores, NewAccounts
from embedguard.sync import warn_on_rank_zero

LOOKUPS_PER_PAIR = 2  # the benchmark counts a positive and a negative item for each pair


class NewAccountDetector(BaseDetector):
    """Alerts on rows of ``table`` that unusually many new accounts look up.

    The training loop passes the pairs of user and item to ``guard.record_pairs`` before every
    ``guard.step()``, on every rank::

        guard.add_detector(NewAccountDetector("t_item_id"))
        ...
        optimizer.step()
        guard.record_pairs("t_item_id", users[positive], items[positive])
        alerts = guard.step()

    Pairs are counted in windows of ``window_pairs``, over all ranks. A user is a new account in
    the window in which they are first seen and in the ``age`` - 1 windows after it. When a
    window closes, each row gets a score that says how surprising its number of new accounts is,
    given how many there are among all users. A row that reaches the threshold gives one alert
    per window. Keep the pairs between two checks well below ``window_pairs``, because a window
    can only close at a check.

    **It detects nothing at first.** For ``age`` windows every user looks new, and ``state`` is
    "warming up". A given ``threshold`` is used from then on. Without one, the detector is
    "calibrating" for the next ``calibration`` windows and then chooses the threshold that
    ``budget`` flags per million lookups would have allowed in them. As in the benchmark, a pair
    counts as two lookups, one for the item and one for a sampled negative. After that ``state``
    is "watching". An attack during the calibration raises the threshold, so that the detector
    may miss that attack and later ones. After a restart, all of this starts again.

    **It does not see prepared accounts.** Accounts that were first used ``age * window_pairs``
    pairs before an attack, or earlier, no longer count as new. With the default that is 688,128
    pairs. Set ``window_pairs`` to about a day of your own positives, over all ranks. With the
    default and 500,000 positives a day, 14 windows last only 1.4 days, and an attacker need
    only prepare that far ahead.

    **It also flags harmless campaigns**, if they bring many new users to one item.

    ``counting`` takes the other settings of ``embedguard.pairs.NewAccounts``: ``window_pairs``,
    ``age``, ``slots`` and ``keep``. If ``slots`` is less than eight times the number of users
    per rank, new accounts can be overlooked.
    """

    needs = frozenset({"pairs"})

    def __init__(
        self,
        table: str,
        threshold: float | None = None,
        budget: float = 10,
        calibration: int = 14,
        **counting,
    ):
        self.table = table
        self._counting = counting
        self._counter = NewAccounts(**counting, group=None)
        self._threshold = threshold
        self._budget = budget
        self._calibration = calibration
        self._windows: list[ItemScores] = []  # of the calibration
        self._alerts: list[Alert] = []  # not yet returned by check()
        self._started = False
        if threshold is None:
            self._check_allowance()
        elif not 0 <= threshold < math.inf:
            raise ValueError(f"threshold must be a number of at least 0, got {threshold}")

    @property
    def name(self) -> str:
        return "new_accounts"

    @property
    def state(self) -> str:
        """"warming up", "calibrating" or "watching". Only the last one can raise alerts."""
        if not self._counter.warm:
            return "warming up"
        return "calibrating" if self._threshold is None else "watching"

    @property
    def threshold(self) -> float | None:
        """The lowest score that is flagged, or None until it is chosen. 0 is never flagged."""
        return self._threshold

    def start(self, group) -> None:
        if self._started:
            raise ValueError(
                "This NewAccountDetector was already added to a guard. Create one for each."
            )
        window_pairs, age = self._counter.window_pairs, self._counter.age
        quiet = age + (self._calibration if self._threshold is None else 0)
        warn_on_rank_zero(
            f"NewAccountDetector detects nothing in the first {quiet * window_pairs:,} pairs of "
            f"table {self.table}, while it learns which users are new. After that, it does not "
            f"see accounts that were first used more than {age * window_pairs:,} pairs before "
            "an attack.",
            stacklevel=3,
        )
        if group is not None:
            self._counter = NewAccounts(**self._counting, group=group)
        self._started = True

    def add_pairs(self, step, users, rows, error=None) -> None:
        window = self._counter.add(users, rows, error)
        if window is None or window.index < self._counter.age:
            return
        if self._threshold is not None:
            self._alerts += self._flag(step, window)
            return
        self._windows.append(window)
        if len(self._windows) == self._calibration:
            self._threshold = self._choose_threshold()
            self._windows = []

    def check(self, step, table_stats, model) -> list[Alert]:
        alerts, self._alerts = self._alerts, []
        return alerts

    def _flag(self, step: int, window: ItemScores) -> list[Alert]:
        columns = (window.rows, window.scores, window.users, window.young)
        return [
            Alert(
                step=step,
                detector=self.name,
                severity="warning",
                table=self.table,
                message=(
                    f"Row {row}: {young} of its {users} users in the last window are new "
                    f"accounts (score {score:.1f}, threshold {self._threshold:.1f})"
                ),
                details={
                    "row_id": row,
                    "score": score,
                    "threshold": self._threshold,
                    "users": users,
                    "new_accounts": young,
                    "window": window.index,
                    "window_pairs": window.n_pairs,
                },
            )
            for row, score, users, young in zip(*(column.tolist() for column in columns))
            if score >= self._threshold and score > 0
        ]

    def _calibration_scores(self, windows: list[ItemScores], calibration: int):
        """Return the benchmark's `Scores` of a calibration of this many windows.

        The number of lookups is that of `window_pairs`, not the few more that a window can
        hold, so that the allowance is known in advance.
        """
        from embedguard.benchmark.scoring import Scores  # detectors do not load the benchmark

        def join(parts, dtype):
            return np.concatenate([np.empty(0, dtype), *parts])

        return Scores(
            window=join([np.full(len(w.rows), w.index) for w in windows], np.int64),
            row=join([w.rows.cpu().numpy() for w in windows], np.int64),
            score=join([w.scores.cpu().numpy() for w in windows], np.float64),
            n_lookups=LOOKUPS_PER_PAIR * self._counter.window_pairs * calibration,
        )

    def _choose_threshold(self) -> float:
        from embedguard.benchmark.scoring import choose_threshold

        scores = self._calibration_scores(self._windows, self._calibration)
        return choose_threshold(scores, self._budget)

    def _check_allowance(self) -> None:
        """Refuse settings with which no threshold could be chosen, or only a wrong one."""
        from embedguard.benchmark.scoring import allowance

        if self._calibration < 1:
            raise ValueError(f"calibration must be at least 1, got {self._calibration}")
        if not 0 < self._budget < math.inf:
            raise ValueError(f"budget must be a number above 0, got {self._budget}")

        def allowed(calibration):
            return allowance(self._calibration_scores([], calibration), self._budget)

        flags = allowed(self._calibration)
        if flags < 1:
            per_window = self._budget * LOOKUPS_PER_PAIR * self._counter.window_pairs
            needed = math.ceil(1e6 / per_window)
            needed += allowed(needed) < 1  # if rounding made it one too few
            raise ValueError(
                f"A budget of {self._budget} flags per million lookups allows none in "
                f"{self._calibration} windows of {self._counter.window_pairs} pairs, so no "
                f"threshold could be chosen. Set calibration to at least {needed}, or give a "
                "threshold."
            )
        if flags > self._counter.keep:
            # A row that was cut could then be among the flags, and would be taken for a 0
            raise ValueError(
                f"The calibration allows {flags} flags, but only the {self._counter.keep} "
                f"highest rows of a window are kept. Set keep to at least {flags}."
            )
