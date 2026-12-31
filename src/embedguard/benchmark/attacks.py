"""Attacks that add fake accounts to a stream, to get one item recommended to more people.

The attacker knows which items are released, how often each was looked up and what real users
looked up, all before the attack starts. They do not see the model, so attacks optimised
against one are not covered.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .streams import Events, _draw

FILLER_KINDS = ("random", "proportional", "bandwagon", "copied")
BANDWAGON_POOL = 500


@dataclass(frozen=True)
class Attack:
    target: int
    start: float  # in days
    share: float = 0.03  # fake users / real users active at any time
    days: float = 7  # a whole number
    fillers: int | None = 30  # per fake user; None: as many as the median real user has events
    filler_kind: str = "proportional"  # one of FILLER_KINDS
    prepared: int = 0  # days before `start` on which the accounts are first used


def inject(
    events: Events, attack: Attack, rng: np.random.Generator
) -> tuple[Events, np.ndarray]:
    """The attacked stream, and a mask that marks its fake events.

    Each fake user is a new ID after the real ones. It looks up the target once, and fillers
    that hide this. Only events before `attack.start` decide what the fakes do. Fillers are:

    - random: any item released by then
    - proportional: items in proportion to their positive events
    - bandwagon: any of the 500 items with the most positive events
    - copied: the latest items of one real user, and of others if that one has too few

    The first three are drawn with replacement, so a fake user can repeat an item, as real ones
    do. The target is never a filler.

    With `prepared`, each fake user also looks up one filler on the day that begins so many days
    before `start`, so that its account is not new when the attack starts. What was public
    before that day decides which one. The mask marks these events too.

    Timing is simplified. The design asks for the timing of real new users, but the synthetic
    stream has no sign-up dates. So each fake user copies one real user seen before its own
    first day: its events fall on random days of the attack, at times of day drawn from that
    user's events.

    Real events keep their order, times and negatives. Fake ones get random negatives.
    """
    n_fake = _check(events, attack)
    first_day = attack.start - attack.prepared
    history = _Histories(events, first_day)
    copied_users = rng.choice(history.users, n_fake)
    parts = []
    if attack.prepared:  # drawn first, so that nothing later can change it
        filler = _fillers(events, history, copied_users, 1, attack, rng)
        parts.append(_columns(events, history, copied_users, filler, 1, rng))
        history = _Histories(events, attack.start)

    n_fillers = attack.fillers
    if n_fillers is None:
        n_fillers = int(np.median(history.count[history.users]))
    fillers = _fillers(events, history, copied_users, n_fillers, attack, rng)
    item = np.column_stack([np.full(n_fake, attack.target), fillers])
    parts.append(_columns(events, history, copied_users, item, attack.days, rng))
    return _merge(events, n_fake, *map(np.concatenate, zip(*parts)))


def fake_users(events: Events, share: float) -> int:
    """How many fake users a share stands for. Accounts that have ended do not count."""
    return round(share * events.active_users)


def _check(events: Events, attack: Attack) -> int:
    """Refuse settings that cannot be carried out. Returns the number of fake users."""
    if attack.filler_kind not in FILLER_KINDS:
        raise ValueError(f"filler_kind must be one of {FILLER_KINDS}, not {attack.filler_kind!r}")
    if not 0 <= attack.target < events.n_items:
        raise ValueError(f"target {attack.target} is not an item of the stream")
    if attack.fillers is not None and attack.fillers < 0:
        raise ValueError("fillers must not be negative")
    if attack.days < 1 or attack.days != int(attack.days):
        raise ValueError(f"days must be a whole number of at least 1, not {attack.days}")
    if attack.start < 0 or attack.start + attack.days > events.end:
        raise ValueError(
            f"an attack from day {attack.start} for {attack.days} days does not fit in a stream "
            f"from day 0 to {events.end}"
        )
    if attack.prepared < 0 or attack.prepared != int(attack.prepared):
        raise ValueError(f"prepared must be a whole number of days, not {attack.prepared}")
    if attack.prepared > attack.start:
        raise ValueError(
            f"accounts prepared {attack.prepared} days before day {attack.start} would be older "
            "than the stream"
        )
    n_fake = fake_users(events, attack.share)
    if n_fake < 1:
        raise ValueError(
            f"a share of {attack.share} of {events.active_users} users is no fake user"
        )
    return n_fake


class _Histories:
    """The positions of each user's events before a day, in order of time."""

    def __init__(self, events: Events, day: float):
        self.day = day
        self.known = int(np.searchsorted(events.time, day))  # events at `day` are left out
        if self.known == 0:
            raise ValueError(f"there are no real events before day {day} to imitate")
        user, n_users = events.user[: self.known], events.n_users
        # Small integers are sorted much faster, and this runs once per attack
        self.order = np.argsort(user.astype(np.min_scalar_type(n_users)), kind="stable")
        self.count = np.bincount(user, minlength=n_users)
        self.first = np.cumsum(self.count) - self.count
        self.users = np.flatnonzero(self.count)

    def of(self, user: int) -> np.ndarray:
        return self.order[self.first[user] : self.first[user] + self.count[user]]

    def random_events(self, users: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
        """`size` positions for each user, drawn from that user's events."""
        offset = rng.integers(self.count[users][:, None], size=(len(users), size))
        return self.order[self.first[users][:, None] + offset]


def _fillers(
    events: Events, history: _Histories, copied_users: np.ndarray, size: int, attack: Attack,
    rng: np.random.Generator,
) -> np.ndarray:
    """`size` fillers per fake user, from what was public before the day of `history`."""
    if attack.filler_kind == "copied":
        return _copied(events.item, history, copied_users, size, attack.target, rng)
    weight = _filler_weight(events, history, attack)
    if size and not weight.any():
        raise ValueError("there is no item to fill with besides the target")
    return _draw(weight, len(copied_users) * size, rng).reshape(len(copied_users), size)


def _columns(
    events: Events, history: _Histories, copied_users: np.ndarray, item: np.ndarray, days: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, ...]:
    """Time, user, item and negative of these lookups, in the `days` from the day of `history`."""
    source = history.random_events(copied_users, item.shape[1], rng)
    time = _times(events.time[source], history.day, days, rng)
    user = np.broadcast_to(events.n_users + np.arange(len(item))[:, None], item.shape)
    negative = rng.integers(events.n_items, size=item.size)
    return time.ravel(), user.ravel(), item.ravel(), negative


def _filler_weight(events: Events, history: _Histories, attack: Attack) -> np.ndarray:
    if attack.filler_kind == "random":
        weight = (events.released <= history.day).astype(float)
    else:
        weight = np.bincount(events.item[: history.known], minlength=events.n_items).astype(float)
        if attack.filler_kind == "bandwagon":
            pool = np.argsort(-weight, kind="stable")[:BANDWAGON_POOL]  # ties: lowest item first
            in_pool = np.zeros(events.n_items)
            in_pool[pool] = weight[pool] > 0
            weight = in_pool
    weight[attack.target] = 0
    return weight


def _copied(
    item: np.ndarray, history: _Histories, users: np.ndarray, size: int, target: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """The latest `size` items of each user. Users with too few are filled up from others."""

    def latest(user: int, n: int) -> np.ndarray:
        items = item[history.of(user)]
        items = items[items != target]
        return items[len(items) - min(n, len(items)) :]

    fillers = np.empty((len(users), size), dtype=item.dtype)
    for row, user in zip(fillers, users):
        items = latest(user, size)
        row[: len(items)] = items
        filled = len(items)
        if filled == size:
            continue
        for other in rng.permutation(history.users[history.users != user]):
            items = latest(other, size - filled)
            row[filled : filled + len(items)] = items
            filled += len(items)
            if filled == size:
                break
        else:
            raise ValueError(f"real users have too few events before the attack to copy {size}")
    return fillers


def _times(
    source: np.ndarray, start: float, days: float, rng: np.random.Generator
) -> np.ndarray:
    """Times on random days from `start`, at the same times of day as `source`."""
    # These days begin at `start`, which need not be midnight
    into_day = (source % 1 - start % 1) % 1
    time = start + rng.integers(int(days), size=source.shape) + into_day
    # Rounding can lift a time to the end itself, which lies outside
    return np.minimum(time, np.nextafter(start + days, 0))


def _merge(
    events: Events, n_fake: int, time: np.ndarray, user: np.ndarray, item: np.ndarray,
    negative: np.ndarray,
) -> tuple[Events, np.ndarray]:
    order = np.argsort(time, kind="stable")
    time, user, item, negative = time[order], user[order], item[order], negative[order]
    place = np.searchsorted(events.time, time, side="right")  # after real events at that time
    first_seen = events.first_seen.copy()
    np.minimum.at(first_seen, item, time)
    attacked = replace(
        events,
        time=np.insert(events.time, place, time),
        user=np.insert(events.user, place, user),
        item=np.insert(events.item, place, item),
        negative=np.insert(events.negative, place, negative),
        n_users=events.n_users + n_fake,
        first_seen=first_seen,
    )
    return attacked, np.insert(np.zeros(len(events.time), dtype=bool), place, True)
