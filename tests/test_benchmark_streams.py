"""The synthetic stream: its order, popularity, releases, surges and item groups."""
from dataclasses import fields, replace

import numpy as np
import pytest

from embedguard.benchmark.streams import (
    ATTACK_START, TUNING_START, Events, SyntheticConfig, item_groups, synthetic,
)

SMALL = SyntheticConfig(users=200, items=2_000, days=10, events_per_day=5_000, surges=20)
LONGEST_ATTACK = 30


@pytest.fixture(scope="module")
def default():
    return synthetic(SyntheticConfig(), seed=0)


@pytest.fixture(scope="module")
def small():
    return synthetic(SMALL, seed=0)


@pytest.fixture(scope="module")
def default_without_arrivals():
    return synthetic(SyntheticConfig(arrivals=0), seed=0)


def make_events(time, item, n_items, released=None):
    """Events of one user with these times and items. By default, all items are there on day 0."""
    time, item = np.asarray(time, dtype=float), np.asarray(item)
    first_seen = np.full(n_items, np.inf)
    np.minimum.at(first_seen, item, time)
    zeros = np.zeros(len(item), dtype=int)
    released = np.zeros(n_items) if released is None else np.asarray(released, dtype=float)
    return Events(time, zeros, item, zeros, 1, n_items, released, first_seen, 60.0, 1)


def daily_counts(events, n_days):
    """Positive events per item and day."""
    return np.stack([
        np.bincount(events.item[events.time.astype(int) == day], minlength=events.n_items)
        for day in range(n_days)
    ], axis=1)


def test_same_seed_gives_the_same_stream(small):
    again, other = synthetic(SMALL, seed=0), synthetic(SMALL, seed=1)
    for field in fields(Events):
        assert np.array_equal(getattr(small, field.name), getattr(again, field.name)), field.name
    for name in ("time", "user", "item", "negative", "released"):
        assert not np.array_equal(getattr(small, name), getattr(other, name)), name


def test_times_are_sorted_and_inside_the_stream(small):
    assert (np.diff(small.time) >= 0).all()
    assert small.time[0] >= 0 and small.time[-1] < small.end == SMALL.days
    per_day = np.bincount(small.time.astype(int))
    assert per_day.tolist() == [SMALL.events_per_day] * SMALL.days


def test_ids_are_in_range(small):
    assert (small.active_users, small.n_items) == (SMALL.users, SMALL.items)
    for ids, n in ((small.user, small.n_users), (small.item, SMALL.items), (small.negative, SMALL.items)):
        assert len(ids) == len(small.time)
        assert ids.min() >= 0 and ids.max() < n


# With 30 items, some genres are empty or not released yet
@pytest.mark.parametrize("items, surges", [(2_000, 20), (30, 0)])
def test_no_event_before_the_release(items, surges):
    config = replace(SMALL, items=items, surges=surges, new_items=0.5)
    for seed in range(5):
        events = synthetic(config, seed)
        assert (events.released > 0).any()
        assert (events.time >= events.released[events.item]).all()


def test_a_stream_without_items_on_the_first_day_is_refused():
    with pytest.raises(ValueError, match="first day"):
        synthetic(replace(SMALL, new_items=1.0), seed=0)


def test_share_of_new_items(default):
    assert 0.045 < (default.released > 0).mean() < 0.055
    assert default.released.max() < default.end


def test_popular_items_get_most_events(default):
    counts = np.sort(np.bincount(default.item, minlength=default.n_items))[::-1]
    assert counts[: default.n_items // 100].sum() > 0.3 * len(default.item)


def test_popularity_does_not_follow_the_row_number(small):
    # Ties in `flag` go to the lowest row, which would help if popular rows came first
    counts = np.bincount(small.item, minlength=small.n_items)
    top = np.argsort(-counts)[:100]
    assert 0.35 < top.mean() / small.n_items < 0.65


def test_some_items_surge_for_at_most_nine_days():
    # During a surge of 5 to 50 times, an item stands far above its median day
    calm = replace(SMALL, days=40, surges=0, new_items=0)

    def days_far_above_usual(config):
        counts = daily_counts(synthetic(config, seed=0), config.days)
        usual = np.median(counts, axis=1, keepdims=True)
        days = ((usual >= 5) & (counts > 4 * usual)).sum(axis=1)
        return days[days > 0]

    assert len(days_far_above_usual(calm)) == 0
    surges = days_far_above_usual(replace(calm, surges=400))
    assert len(surges) > 10
    assert 5 < surges.max() <= 9


def test_users_prefer_a_few_genres():
    # All items equally popular: one user's favourites, at most 3 of 20 genres, get over 80%
    config = replace(SMALL, users=1, zipf=0, surges=0, new_items=0)
    counts = np.sort(np.bincount(synthetic(config, seed=0).item, minlength=config.items))[::-1]
    assert counts[: config.items // 5].sum() > 0.8 * counts.sum()


def test_negatives_ignore_popularity_and_release(small):
    # 50,000 draws over 2,000 items: 25 each, whether popular, rare or not released yet
    counts = np.bincount(small.negative, minlength=small.n_items)
    assert abs(counts.mean() - 25) < 1e-9 and counts.max() < 60
    assert (small.time < small.released[small.negative]).any()


def test_first_seen_is_the_first_positive_event(small):
    for item in range(small.n_items):
        times = small.time[small.item == item]
        assert small.first_seen[item] == (times[0] if len(times) else np.inf)
    assert np.isinf(small.first_seen).any()


def test_arrivals_change_only_the_users(default, default_without_arrivals):
    for field in fields(Events):
        same = np.array_equal(
            getattr(default, field.name), getattr(default_without_arrivals, field.name)
        )
        assert same == (field.name not in ("user", "n_users")), field.name
    # Before anyone has left, the users are the same too
    assert (default.user == default_without_arrivals.user)[:1_000].mean() > 0.99


def test_arrival_rate(default, default_without_arrivals):
    assert SyntheticConfig().arrivals == 0.01
    assert default.active_users == default_without_arrivals.active_users == 5_000
    assert default_without_arrivals.n_users == 5_000
    # 1% of 5,000 users on each of 80 days
    assert default.n_users - 5_000 == pytest.approx(4_000, rel=0.05)
    assert default.user.max() < default.n_users
    # They arrive throughout. The first ten days are left out, because rare users come late anyway
    ids, first = np.unique(default.user, return_index=True)
    days = default.time[first[ids >= 5_000]]
    early, late = ((days > 10) & (days < 40)).sum(), (days > 50).sum()
    assert early == pytest.approx(late, rel=0.15)


def test_account_that_ended_never_returns(default, default_without_arrivals):
    person, account = default_without_arrivals.user, default.user
    # Each account belongs to one person, whose tastes and activity it has
    pairs = np.unique(np.column_stack([account, person]), axis=0)
    assert len(pairs) == len(np.unique(account))
    # In order of time, a person changes accounts once less than the number of accounts
    order = np.argsort(person, kind="stable")
    changes = np.diff(account[order]) != 0
    assert changes.sum() == len(pairs) - 1  # one person's last account to the next one's first
    assert len(pairs) > 7_000


@pytest.mark.parametrize("arrivals", [-0.1, float("nan")])
def test_impossible_arrivals_are_refused(arrivals):
    with pytest.raises(ValueError, match="arrivals"):
        synthetic(replace(SMALL, arrivals=arrivals), seed=0)


def test_campaigns_bring_new_users_to_one_item():
    config = replace(SMALL, days=20)
    calm, busy = synthetic(config, 0), synthetic(replace(config, campaigns=3), 0)
    assert busy.active_users == calm.active_users == 200
    added = busy.user >= calm.n_users
    for name in ("time", "user", "item", "negative"):
        assert np.array_equal(getattr(busy, name)[~added], getattr(calm, name)), name

    known = set(calm.item[calm.time < 1].tolist())
    users = np.arange(calm.n_users, busy.n_users)
    items = {user: busy.item[busy.user == user] for user in users.tolist()}
    assert {len(looked_up) for looked_up in items.values()} == {31}
    # Users of one campaign have consecutive IDs, and exactly one item that all of them look up
    found, first = [], 0
    while first < len(users):
        common, last = set(items[users[first]].tolist()), first
        while last < len(users) and common & set(items[users[last]].tolist()):
            common &= set(items[users[last]].tolist())
            last += 1
        found.append((common, last - first))
        times = busy.time[np.isin(busy.user, users[first:last])]
        assert times.min() >= 1 and times.max() - times.min() < 7
        first = last
    assert len(found) == 3
    for common, size in found:
        assert len(common) == 1 and common <= known and 20 <= size <= 200


def test_campaigns_that_do_not_fit_are_refused():
    for changes in (dict(campaigns=-1), dict(campaigns=1, days=8)):
        with pytest.raises(ValueError, match="campaigns"):
            synthetic(replace(SMALL, **changes), seed=0)


def test_groups_follow_the_counts():
    # Items 0 to 4 have 1, 5, 6, 100 and 101 events on day 1, item 5 has none
    counts = [1, 5, 6, 100, 101]
    item = np.repeat(np.arange(5), counts)
    groups = item_groups(make_events(np.ones(len(item)), item, 6), before=45)
    assert {name: rows.tolist() for name, rows in groups.items()} == {
        "rare": [0, 1], "medium": [2, 3], "popular": [4], "new": [],
    }


def test_new_items_were_released_in_the_three_days_before():
    # Item 0 is old but seen late, item 3 has no event yet, and item 5 comes out on the day itself
    released = [0, 42, 41, 44, 44, 45]
    events = make_events([44, 44, 44, 44.9, 45, 45], [0, 1, 2, 4, 3, 5], 6, released)
    groups = item_groups(events, before=45)
    assert groups["new"].tolist() == [1, 4]
    assert groups["rare"].tolist() == [0, 2]
    assert len(groups["medium"]) == len(groups["popular"]) == 0


def test_a_new_item_is_in_no_other_group_however_popular():
    events = make_events(np.full(150, 44.0), np.zeros(150, int), 1, [43])
    groups = item_groups(events, before=45)
    assert groups["new"].tolist() == [0] and len(groups["popular"]) == 0


def test_groups_do_not_overlap_and_ignore_later_events(default):
    groups = item_groups(default, ATTACK_START)
    assert set(groups) == {"rare", "medium", "popular", "new"}
    rows = np.concatenate(list(groups.values()))
    assert len(rows) == len(np.unique(rows))
    assert min(len(groups[name]) for name in ("rare", "medium", "popular")) > 50
    assert len(groups["new"]) > 20

    known = default.time < ATTACK_START
    assert set(rows) == set(default.item[known])
    later = np.where(known, default.item, 0)
    changed = item_groups(make_events(default.time, later, default.n_items, default.released), ATTACK_START)
    for name, group in groups.items():
        assert np.array_equal(group, changed[name]), name


def test_the_calendar_fits_in_the_default_stream(default):
    assert 0 < TUNING_START < ATTACK_START
    assert ATTACK_START + LONGEST_ATTACK + 1 <= default.end


def test_events_out_of_order_are_refused():
    with pytest.raises(ValueError, match="sorted"):
        make_events([2.0, 1.0], [0, 0], 1)


def test_columns_of_different_length_are_refused(small):
    with pytest.raises(ValueError, match="length"):
        replace(small, negative=small.negative[1:])
