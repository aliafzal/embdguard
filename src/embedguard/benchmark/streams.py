"""Streams of (time, user, item) events, and a synthetic one with natural surges.

Days count from the start of the stream. The calendar is the same for every attack duration:

    0 to 31                     history only
    31 to 45                    tuning, on the clean stream or with separate attacks
    from 45, for 1, 7 or 30     attack and test
    the day after the attack    quality of the clean model
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TUNING_START, ATTACK_START = 31, 45

GENRES, FAVOURITES = 20, 3
FAVOURITE_SHARE = 0.8  # of a user's events; the rest follow popularity over all genres
NEW_FOR = 3  # days since an item's release


@dataclass(frozen=True)
class Events:
    """Positive events in order of time, each with one negative item."""

    time: np.ndarray  # days
    user: np.ndarray
    item: np.ndarray
    negative: np.ndarray  # one random item per event
    n_users: int
    n_items: int
    released: np.ndarray  # per item, in days
    first_seen: np.ndarray  # per item, its first positive event in days; infinity if none
    end: float  # the stream covers [0, end)

    def __post_init__(self):
        if not len(self.time) == len(self.user) == len(self.item) == len(self.negative):
            raise ValueError("time, user, item and negative must have the same length")
        if (np.diff(self.time) < 0).any():
            raise ValueError("events must be sorted by time")


@dataclass(frozen=True)
class SyntheticConfig:
    users: int = 5_000
    items: int = 50_000
    days: int = 80
    events_per_day: int = 50_000
    zipf: float = 1.0  # popularity is 1 / rank ** zipf
    new_items: float = 0.05  # share of items released after the first day
    surges: int = 800  # items that become 5 to 50 times as popular for 2 to 9 days


def synthetic(config: SyntheticConfig, seed: int) -> Events:
    """A stream with skewed popularity, tastes, new items and natural surges.

    Negatives are drawn evenly from all items, so a few are not released yet. The evidence in
    docs/research/benchmark.md was measured this way.

    The default run of the benchmark uses the seeds 0 to 19. The model it trains was chosen on
    other streams, 100 to 102.
    """
    rng = np.random.default_rng(seed)
    n_items, n_days, per_day = config.items, config.days, config.events_per_day

    genre = rng.integers(GENRES, size=n_items)
    popularity = rng.permutation(np.arange(1, n_items + 1) ** -float(config.zipf))
    is_new = rng.random(n_items) < config.new_items
    released = np.where(is_new, rng.integers(1, n_days, size=n_items), 0).astype(float)
    if released.all():
        raise ValueError("no item is released on the first day: lower new_items or add items")

    activity = rng.lognormal(0, 1, config.users)
    activity /= activity.sum()
    favourites = rng.integers(GENRES, size=(config.users, FAVOURITES))  # may repeat a genre

    surging = rng.choice(n_items, config.surges, replace=False)
    surge_start = rng.integers(1, n_days, size=config.surges)
    surge_end = surge_start + rng.integers(2, 10, size=config.surges)
    surge_factor = rng.uniform(5, 50, size=config.surges)

    times, users, items = [], [], []
    for day in range(n_days):
        weight = popularity * (released <= day)
        active = (surge_start <= day) & (day < surge_end)
        weight[surging[active]] *= surge_factor[active]

        user = rng.choice(config.users, per_day, p=activity)
        wanted = favourites[user, rng.integers(FAVOURITES, size=per_day)]
        any_genre = rng.random(per_day) >= FAVOURITE_SHARE
        item = np.empty(per_day, dtype=np.int64)
        for g in range(GENRES):
            in_genre = weight * (genre == g)
            if not in_genre.any():  # nothing released in this genre yet
                any_genre |= wanted == g
                continue
            chosen = (wanted == g) & ~any_genre
            item[chosen] = _draw(in_genre, chosen.sum(), rng)
        item[any_genre] = _draw(weight, any_genre.sum(), rng)

        times.append(day + np.sort(rng.random(per_day)))
        users.append(user)
        items.append(item)

    time, item = np.concatenate(times), np.concatenate(items)
    return Events(
        time=time,
        user=np.concatenate(users),
        item=item,
        negative=rng.integers(n_items, size=len(item)),
        n_users=config.users,
        n_items=n_items,
        released=released,
        first_seen=_first_seen(time, item, n_items),
        end=float(n_days),
    )


def item_groups(events: Events, before: float) -> dict[str, np.ndarray]:
    """Items by what was known just before a day: rare, medium, popular and new.

    Rare items have 1 to 5 positive events, medium 6 to 100 and popular more. New items were
    released in the three days before, and are in no other group. An item released earlier is
    not new, however late its first event came. Items without an event yet are in no group.
    """
    known = np.searchsorted(events.time, before)  # events at `before` itself are left out
    count = np.bincount(events.item[:known], minlength=events.n_items)
    released = events.released
    new = (count > 0) & (before - NEW_FOR <= released) & (released < before)
    members = {
        "rare": (count >= 1) & (count <= 5) & ~new,
        "medium": (count >= 6) & (count <= 100) & ~new,
        "popular": (count > 100) & ~new,
        "new": new,
    }
    return {name: np.flatnonzero(member) for name, member in members.items()}


def _draw(weight: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Indices drawn in proportion to their weight, never one with weight 0."""
    cumulative = np.cumsum(weight)
    # Rounding can lift a draw to the total itself, which lies past the last item
    point = np.minimum(rng.random(size) * cumulative[-1], np.nextafter(cumulative[-1], 0))
    return np.searchsorted(cumulative, point, side="right")


def _first_seen(time: np.ndarray, item: np.ndarray, n_items: int) -> np.ndarray:
    first = np.full(n_items, np.inf)
    items, position = np.unique(item, return_index=True)  # the first place, so the earliest time
    first[items] = time[position]
    return first
