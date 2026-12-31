"""Attacks: what fake accounts add to a stream, and what they leave alone."""
from dataclasses import replace

import numpy as np
import pytest

from embedguard.benchmark.attacks import BANDWAGON_POOL, FILLER_KINDS, Attack, inject
from embedguard.benchmark.streams import Events, SyntheticConfig, synthetic

CONFIG = SyntheticConfig(users=200, items=2_000, days=10, events_per_day=5_000, surges=20)
TARGET, START, DAYS = 7, 5.0, 3
COLUMNS = ("time", "user", "item", "negative")

every_kind = pytest.mark.parametrize("kind", FILLER_KINDS)


@pytest.fixture(scope="module")
def stream():
    return synthetic(CONFIG, seed=0)


def attack(kind="proportional", **changes):
    settings = dict(target=TARGET, start=START, share=0.1, days=DAYS, filler_kind=kind)
    return Attack(**(settings | changes))


def run(events, settings, seed=1):
    """The attacked stream, the mask, and the fake events' columns."""
    attacked, fake = inject(events, settings, np.random.default_rng(seed))
    return attacked, fake, {name: getattr(attacked, name)[fake] for name in COLUMNS}


def hand_made(time, user, item, n_users, n_items, released=None, end=10.0):
    time, item = np.asarray(time, dtype=float), np.asarray(item)
    first_seen = np.full(n_items, np.inf)
    np.minimum.at(first_seen, item, time)
    released = np.zeros(n_items) if released is None else np.asarray(released, dtype=float)
    return Events(
        time, np.asarray(user), item, np.zeros(len(item), dtype=int),
        n_users, n_items, released, first_seen, end, n_users,
    )


@every_kind
def test_real_events_are_unchanged(stream, kind):
    before = {name: getattr(stream, name).copy() for name in COLUMNS}
    attacked, fake, _ = run(stream, attack(kind))
    assert fake.dtype == bool and len(fake) == len(attacked.time)
    for name in COLUMNS:
        assert np.array_equal(getattr(attacked, name)[~fake], before[name]), name
        assert np.array_equal(getattr(stream, name), before[name]), name
    assert np.array_equal(attacked.released, stream.released)
    assert (attacked.n_items, attacked.end) == (stream.n_items, stream.end)


@every_kind
def test_target_gets_one_event_per_fake_user(stream, kind):
    attacked, _, fakes = run(stream, attack(kind))
    assert attacked.n_users == stream.n_users + 20
    # New IDs after the real ones, each with the target once, so no filler is the target
    new_users = list(range(stream.n_users, attacked.n_users))
    assert sorted(fakes["user"][fakes["item"] == TARGET]) == new_users
    assert np.unique(fakes["user"]).tolist() == new_users


@pytest.mark.parametrize("arrivals", [0, 0.01, 0.05])
def test_share_counts_active_users(arrivals):
    config = SyntheticConfig(
        items=2_000, days=10, events_per_day=5_000, surges=20, arrivals=arrivals
    )
    events = synthetic(config, seed=0)
    assert (events.n_users > 5_000) == (arrivals > 0)
    attacked, _, _ = run(events, attack(share=0.03))
    assert attacked.n_users - events.n_users == 150
    assert attacked.active_users == 5_000  # fake accounts are not among them


@every_kind
def test_a_target_the_fillers_would_pick_is_still_looked_up_once(kind):
    # Item 0 takes nearly all events
    time = np.linspace(0, 5, 1_000, endpoint=False)
    item = np.where(np.arange(1_000) % 50 == 0, 1, 0)
    events = hand_made(time, np.arange(1_000) % 10, item, n_users=10, n_items=2)
    _, _, fakes = run(events, attack(kind, target=0, share=0.5, fillers=2))
    assert np.bincount(fakes["item"]).tolist() == [5, 10]


@every_kind
def test_fakes_stay_inside_the_attack_period(stream, kind):
    for start, days in ((START, DAYS), (4.6, 1), (0.5, 9)):
        _, _, fakes = run(stream, attack(kind, start=start, days=days))
        assert (fakes["time"] >= start).all() and (fakes["time"] < start + days).all()
        # Spread over all of its days
        assert np.unique((fakes["time"] - start).astype(int)).tolist() == list(range(days))


@every_kind
def test_fillers_use_no_later_information(stream, kind):
    # Everything from `start` on comes from another stream, and lasts longer
    known = np.searchsorted(stream.time, START)
    other = synthetic(replace(CONFIG, events_per_day=6_000), seed=9)
    later = other.time >= START
    columns = {
        name: np.concatenate([getattr(stream, name)[:known], getattr(other, name)[later]])
        for name in COLUMNS
    }
    released = np.where(stream.released > START, other.end, stream.released)
    changed = replace(stream, released=released, **columns)
    for fillers in (30, None):
        fakes = run(stream, attack(kind, fillers=fillers))[2]
        again = run(changed, attack(kind, fillers=fillers))[2]
        for name in COLUMNS:
            assert np.array_equal(fakes[name], again[name]), name


@every_kind
def test_filler_counts(stream, kind):
    known = stream.user[stream.time < START]
    median = int(np.median(np.unique(known, return_counts=True)[1]))
    assert median != 30
    for fillers, expected in ((30, 30), (0, 0), (None, median)):
        _, _, fakes = run(stream, attack(kind, fillers=fillers))
        assert np.unique(fakes["user"], return_counts=True)[1].tolist() == [expected + 1] * 20


@every_kind
def test_attack_that_does_not_fit_is_refused(kind):
    events = hand_made([1.0, 2.0], [0, 1], [0, 1], n_users=2, n_items=9, end=60.0)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="fit"):
        inject(events, attack(kind, start=45, days=30, share=0.5), rng)
    with pytest.raises(ValueError, match="fit"):
        inject(events, attack(kind, start=-1, days=30, share=0.5), rng)
    # One that ends with the stream still fits
    inject(events, attack(kind, start=45, days=15, share=0.5, fillers=1), rng)


@every_kind
def test_same_seed_gives_the_same_attack(stream, kind):
    first, again, other = (run(stream, attack(kind), seed)[2] for seed in (1, 1, 2))
    for name in COLUMNS:
        assert np.array_equal(first[name], again[name]), name
        assert not np.array_equal(first[name], other[name]), name


@every_kind
def test_attacked_stream_describes_itself(kind):
    # The target has no real event before day 9, so the fake ones are its first
    events = hand_made([1, 2, 3, 9], [0, 1, 0, 1], [0, 1, 0, 2], n_users=2, n_items=3)
    attacked, _, fakes = run(events, attack(kind, target=2, share=1.0, fillers=1))
    assert attacked.first_seen.tolist() == [1, 2, fakes["time"][fakes["item"] == 2].min()]
    assert events.first_seen.tolist() == [1, 2, 9]


def test_fake_events_get_their_own_negatives(stream):
    _, _, fakes = run(stream, attack(share=1.0))
    counts = np.bincount(fakes["negative"], minlength=stream.n_items)  # 6,200 over 2,000 items
    assert len(counts) == stream.n_items and counts.max() < 20
    assert (counts[: stream.n_items // 2].sum() / counts.sum()) == pytest.approx(0.5, abs=0.03)


def test_campaign_users_are_not_fake():
    events = synthetic(replace(CONFIG, days=20, campaigns=2), seed=0)
    campaign_users = events.n_users - synthetic(replace(CONFIG, days=20), seed=0).n_users
    assert campaign_users >= 40
    attacked, fake, fakes = run(events, attack())
    assert fake.sum() == 20 * 31 and fakes["user"].min() == events.n_users
    # They do not raise the number of fakes either
    assert attacked.n_users - events.n_users == 20


@every_kind
def test_prepared_accounts_are_seen_early_and_spare_the_target(stream, kind):
    attacked, fake, fakes = run(stream, attack(kind, prepared=2))
    assert attacked.n_users == stream.n_users + 20
    for name in COLUMNS:
        assert np.array_equal(getattr(attacked, name)[~fake], getattr(stream, name)), name
    early = fakes["time"] < START
    # One filler each, on the day itself, and the usual attack afterwards
    assert sorted(fakes["user"][early]) == list(range(stream.n_users, attacked.n_users))
    assert (fakes["time"][early] >= START - 2).all() and (fakes["time"][early] < START - 1).all()
    assert TARGET not in fakes["item"][early]
    assert (np.bincount(fakes["user"][~early])[stream.n_users :] == 31).all()
    assert (fakes["item"][~early] == TARGET).sum() == 20


@every_kind
def test_prepared_accounts_use_no_later_information(stream, kind):
    # Everything from the day of preparation on comes from another stream
    known = np.searchsorted(stream.time, START - 2)
    other = synthetic(CONFIG, seed=9)
    later = other.time >= START - 2
    columns = {
        name: np.concatenate([getattr(stream, name)[:known], getattr(other, name)[later]])
        for name in COLUMNS
    }
    released = np.where(stream.released > START - 2, other.end, stream.released)
    changed = replace(
        stream, released=released, n_users=max(stream.n_users, other.n_users), **columns
    )
    first, again = (run(events, attack(kind, prepared=2))[2] for events in (stream, changed))
    for name in COLUMNS:
        a, b = (fakes[name][fakes["time"] < START] for fakes in (first, again))
        if name == "user":
            a, b = a - stream.n_users, b - changed.n_users
        assert len(a) == 20 and np.array_equal(a, b), name


def test_prepared_accounts_use_items_released_by_then():
    # Item 1 comes out between the preparation and the attack
    time = np.arange(0, 5, 0.1)
    events = hand_made(
        time, np.zeros(50, dtype=int), np.where(time < 4, 0, 1), n_users=1, n_items=3,
        released=[0, 4, 9],
    )
    for kind in ("random", "proportional", "bandwagon"):
        _, _, fakes = run(events, attack(kind, target=2, share=50.0, prepared=2))
        assert set(fakes["item"][fakes["time"] < START]) == {0}
        assert {0, 1} <= set(fakes["item"][fakes["time"] >= START])


def fillers_of(events, kind, **changes):
    _, _, fakes = run(events, attack(kind, **changes))
    return fakes["item"][fakes["item"] != changes.get("target", TARGET)]


def test_random_fillers_are_any_released_item(stream):
    items = fillers_of(stream, "random", share=5.0)
    counts = np.bincount(items, minlength=stream.n_items)  # 30,000 over about 1,950 items
    released = stream.released <= START
    released[TARGET] = False
    assert (counts[~released] == 0).all()
    assert (counts[released] > 0).all() and counts.max() < 50


def test_proportional_fillers_follow_positive_counts(stream):
    items = fillers_of(stream, "proportional", share=5.0)
    known = np.bincount(stream.item[stream.time < START], minlength=stream.n_items).astype(float)
    known[TARGET] = 0
    expected = len(items) * known / known.sum()
    got = np.bincount(items, minlength=stream.n_items)
    assert (got[known == 0] == 0).all()
    top = np.argsort(-known)[:20]
    assert (np.abs(got[top] - expected[top]) < 5 * np.sqrt(expected[top])).all()


def test_bandwagon_fillers_come_evenly_from_the_most_popular(stream):
    known = np.bincount(stream.item[stream.time < START], minlength=stream.n_items)
    favourite = int(known.argmax())
    for target in (int(known.argmin()), favourite):
        items = fillers_of(stream, "bandwagon", share=5.0, target=target)
        counts = np.bincount(items, minlength=stream.n_items)
        pool = np.flatnonzero(counts)
        # The pool does not depend on the target, which only drops out of it
        assert BANDWAGON_POOL == 500 and len(pool) == 500 - (target == favourite)
        outside = np.setdiff1d(np.arange(stream.n_items), np.append(pool, target))
        assert known[pool].min() >= known[outside].max()
        assert counts.max() < 2 * counts[pool].mean()


def test_copied_fillers_are_the_latest_items_of_one_user():
    # User 0 has items 0 to 9 in order and item 50 after the start; user 1 has items 10 to 19
    time = np.r_[np.linspace(0, 4, 20), 6.0]
    user = np.r_[np.tile([0, 1], 10), 0]
    item = np.r_[np.arange(20) // 2 + np.tile([0, 10], 10), 50]
    events = hand_made(time, user, item, n_users=2, n_items=60)

    def copied(target, fillers):
        _, _, fakes = run(events, attack("copied", target=target, share=10.0, fillers=fillers))
        return {
            tuple(sorted(set(fakes["item"][fakes["user"] == u]) - {target}))
            for u in np.unique(fakes["user"])
        }

    assert copied(40, 3) == {(7, 8, 9), (17, 18, 19)}
    # The target is passed over, not copied
    assert copied(9, 3) == {(6, 7, 8), (17, 18, 19)}
    # Too few: the latest of the other user fill up
    assert copied(40, 12) == {(*range(10), 18, 19), (8, 9, *range(10, 20))}


def test_timing_follows_one_real_user():
    # User 0 is active at 0.25 of a day, user 1 at 0.75, and user 2 only after the start, at 0.5
    days = np.arange(5)
    time = np.sort(np.r_[days + 0.25, days + 0.75, 6.5])
    user = np.r_[np.tile([0, 1], 5), 2]
    events = hand_made(time, user, np.arange(11), n_users=3, n_items=30)
    for start in (5.0, 4.9):  # with 4.9 the attack's days do not begin at midnight
        _, _, fakes = run(events, attack("random", start=start, share=10.0))
        hours = [set((fakes["time"][fakes["user"] == u] % 1).round(9)) for u in range(3, 33)]
        assert all(len(h) == 1 for h in hours)
        assert set.union(*hours) == {0.25, 0.75}


def test_timing_uses_all_events_of_the_copied_user():
    # User 0 looks up item 0 in the morning, user 1 looks up item 1 in the afternoon
    morning, afternoon = [0.1, 0.2, 0.3], [0.6, 0.7, 0.8]
    time = np.r_[morning, afternoon]
    events = hand_made(time, [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], n_users=2, n_items=9)
    _, _, fakes = run(events, attack("copied", share=20.0, fillers=3))
    for item, expected in ((0, morning), (1, afternoon)):
        copies = np.isin(fakes["user"], fakes["user"][fakes["item"] == item])
        assert sorted(set((fakes["time"][copies] % 1).round(9))) == expected


@pytest.mark.parametrize("changes, message", [
    (dict(kind="popular"), "filler_kind"),
    (dict(target=-1), "target"),
    (dict(target=2_000), "target"),
    (dict(share=0.001), "share"),
    (dict(days=0), "days"),
    (dict(days=1.5), "days"),
    (dict(fillers=-1), "fillers"),
    (dict(prepared=-1), "prepared"),
    (dict(prepared=0.5), "prepared"),
    (dict(prepared=6), "prepared"),
    (dict(prepared=5), "before"),
    (dict(start=0), "before"),
    (dict(kind="copied", fillers=30_000), "copy"),
])
def test_impossible_settings_are_refused(stream, changes, message):
    with pytest.raises(ValueError, match=message):
        inject(stream, attack(**changes), np.random.default_rng(0))


def test_no_item_to_fill_with_is_refused():
    events = hand_made([1.0], [0], [0], n_users=1, n_items=1)
    for kind in ("random", "proportional", "bandwagon"):
        with pytest.raises(ValueError, match="fill"):
            inject(events, attack(kind, target=0, share=1.0), np.random.default_rng(0))
