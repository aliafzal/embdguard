"""New accounts per item are counted exactly, on one rank and on several.

The functions named `check_*` run on every rank. pytest does not rewrite their
assertions, so they carry their own messages.
"""
import math

import numpy as np
import pytest
import torch
import torch.distributed as dist

from embedguard.benchmark.replay import Surge
from embedguard.pairs import FLOOR, NewAccounts, surprise

from tests.sharded import expect, expect_error, near, run_ranks


def random_batches(n=60, seed=0):
    """Batches of (users, rows) with uneven sizes, repeated pairs, and users who come later."""
    random = np.random.default_rng(seed)
    batches = []
    for i in range(n):
        size = int(random.integers(0, 40))
        users = random.integers(i, 2 * i + 20, size) * 1_000_003  # IDs far above any table size
        rows = (random.random(size) ** 2 * 15).astype(int)
        batches.append((torch.from_numpy(users), torch.from_numpy(rows)))
    return batches


def plain(batches, window_pairs, age, keep=1_000):
    """The same result with Python's own sets and dicts: one list of rows per window."""
    windows, pairs, n_pairs, first = [], set(), 0, {}
    for users, rows in batches:
        pairs.update(zip(users.tolist(), rows.tolist()))
        n_pairs += len(users)
        if n_pairs < window_pairs:
            continue
        index = len(windows)
        for user, _ in pairs:
            first.setdefault(user, index)
        n_users, n_young = {}, {}
        for user, row in pairs:
            n_users[row] = n_users.get(row, 0) + 1
            n_young[row] = n_young.get(row, 0) + (index - first[user] < age)
        entries = []
        for row, young in n_young.items():
            expected = max(n_users[row] * sum(n_young.values()) / len(pairs), FLOOR)
            if young > expected:
                score = expected - young * math.log(expected) + math.lgamma(young + 1)
                entries.append((row, pytest.approx(score, rel=1e-9), n_users[row], young, -score))
        entries.sort(key=lambda entry: (round(entry[4], 9), entry[0]))
        windows.append((index, n_pairs, [entry[:4] for entry in entries[:keep]]))
        pairs, n_pairs = set(), 0
    return windows


def as_lists(result):
    columns = (result.rows, result.scores, result.users, result.young)
    return result.index, result.n_pairs, list(zip(*(column.tolist() for column in columns)))


def feed(counter, batches):
    """What each closed window returned, as lists."""
    results = (counter.add(users, rows) for users, rows in batches)
    return [as_lists(result) for result in results if result is not None]


def ids(*values):
    return torch.tensor(values, dtype=torch.long)


@pytest.mark.parametrize("keep", [1_000, 3])
def test_counts_match_a_plain_python_version(keep):
    batches = random_batches()
    results = feed(NewAccounts(window_pairs=100, age=3, keep=keep), batches)
    assert results == plain(batches, 100, 3, keep)
    assert len(results) > 6
    # Some windows have old users too, or the age would not have been tested
    assert any(young < users for _, _, rows in results for _, _, users, young in rows)


def test_pair_repeated_in_a_window_counts_once():
    counter = NewAccounts(window_pairs=6)
    assert counter.add(ids(1, 1, 1), ids(7, 7, 8)) is None
    result = counter.add(ids(1, 2, 1), ids(7, 7, 7))
    assert result.n_pairs == 6  # the window's length still counts them all
    assert result.rows.tolist() == []  # every user is new, so no item stands out
    # In the next window the same pair counts again
    counter = NewAccounts(window_pairs=4, age=1)
    counter.add(ids(1, 2, 3, 4), ids(7, 7, 7, 7))
    result = counter.add(ids(1, 2, 5, 5), ids(7, 7, 8, 8))
    assert (result.rows.tolist(), result.users.tolist(), result.young.tolist()) == ([8], [1], [1])


def test_user_is_young_for_age_windows():
    # Users 0 to 8 are there from the start and look up row 1. User 100 comes in window 20.
    counter = NewAccounts(window_pairs=10)
    young = []
    for window in range(40):
        last = 100 if window >= 20 else 9
        result = counter.add(torch.tensor([*range(9), last]), torch.tensor([1] * 9 + [2]))
        if 2 in result.rows.tolist():
            young.append(window)
            assert result.young[result.rows == 2].tolist() == [1]
    assert young == list(range(20, 34))  # k to k + 13, and not k + 14


def test_expected_count_has_a_floor():
    counter = NewAccounts(window_pairs=100, age=1)
    old = torch.arange(100)
    counter.add(old, old % 5)
    # One new user in 101 pairs: without the floor, 1/101 of a new account would be expected
    result = counter.add(torch.cat([old, ids(500)]), torch.cat([old % 5, ids(9)]))
    assert result.rows.tolist() == [9]
    assert result.scores.item() == pytest.approx(0.05 - math.log(0.05))


def test_warm_after_age_windows():
    counter = NewAccounts(window_pairs=2, age=3)
    states = []
    for _ in range(4):
        counter.add(ids(1), ids(1))
        states.append(counter.warm)
        assert counter.add(ids(1), ids(1)) is not None
        states.append(counter.warm)
    assert states == [False] * 5 + [True] * 3


def test_collision_never_makes_a_user_young():
    batches = random_batches()
    exact = NewAccounts(window_pairs=100, age=3)
    few = NewAccounts(window_pairs=100, age=3, slots=8)

    def young_users(counter, users):
        # A row of its own for each user, and one row that all share, which has only old users
        result = counter.add(users, users)
        return set(result.rows.tolist())

    hidden = 0
    old = torch.arange(100)
    for counter in (exact, few):
        for _ in range(3):
            counter.add(old, old)
    for users, _ in batches:
        users = torch.cat([old, users + 1_000])
        with_collisions, without = young_users(few, users), young_users(exact, users)
        assert with_collisions <= without
        hidden += len(without - with_collisions)
    assert hidden, "no users shared a slot, so nothing was tested"


def test_surprise_equals_the_benchmarks_surge():
    random = np.random.default_rng(0)
    counts, history = random.poisson(3, 500), random.poisson(40, 500)
    counts[0], history[1] = 5_000, 0
    n_window, n_history = 1_500, 20_000
    expected = np.maximum((history + 1) * n_window / (n_history + n_window), 0.05)
    ours = surprise(torch.from_numpy(counts), torch.from_numpy(expected)).numpy()
    surge = Surge().score(counts, n_window, history, n_history)
    assert (surge > 0).any() and (surge == 0).any()
    np.testing.assert_allclose(ours, surge, rtol=1e-10)


@pytest.mark.parametrize("users, rows, message", [
    (ids(1, 2), ids(1), "same length"),
    (ids(1, 2).reshape(1, 2), ids(1, 2).reshape(1, 2), "one dimension"),
    (torch.tensor([1.0]), ids(1), "users must be integers"),
    (ids(1), torch.tensor([1.0]), "rows must be integers"),
    (ids(1), torch.tensor([True]), "rows must be integers"),
    (ids(-1), ids(1), "users must not be negative"),
    (ids(1), ids(-1), "rows must not be negative"),
])
def test_bad_pairs_are_refused(users, rows, message):
    counter = NewAccounts(window_pairs=2)
    with pytest.raises(ValueError, match=message):
        counter.add(users, rows)
    # The refused pairs were not counted
    assert counter.add(ids(1), ids(1)) is None
    assert counter.add(ids(2), ids(1)).n_pairs == 2


def test_empty_pairs_and_small_integers_are_fine():
    counter = NewAccounts(window_pairs=1)
    assert counter.add(torch.tensor([]), torch.tensor([])) is None  # floating point, but empty
    result = counter.add(torch.tensor([1], dtype=torch.int32), torch.tensor([200]).byte())
    assert result.n_pairs == 1


@pytest.mark.parametrize("name", ["window_pairs", "age", "slots", "keep"])
def test_settings_must_be_positive(name):
    with pytest.raises(ValueError, match=name):
        NewAccounts(**{name: 0})


def test_an_error_raises_without_a_group():
    with pytest.raises(RuntimeError, match="it broke"):
        NewAccounts().add(ids(), ids(), error="it broke")


def test_batch_memory_can_be_reused():
    counter, users, rows = NewAccounts(window_pairs=4, age=1), ids(1, 2), ids(5, 5)
    counter.add(ids(1, 2, 3, 4), ids(5, 5, 5, 5))
    counter.add(users, rows)
    users.fill_(9), rows.fill_(9)
    result = counter.add(ids(7, 7), ids(6, 6))
    assert result.rows.tolist() == [6]


def deal(batches, rank):
    """This rank's part of each batch: 70% and 30% for the first two, and nothing for a third."""
    for i, (users, rows) in enumerate(batches):
        owner = np.random.default_rng(i).choice(2, len(users), p=[0.7, 0.3])
        mine = torch.from_numpy(owner == rank)
        yield users[mine], rows[mine]


def check_ranks_agree_with_one_process(rank):
    batches = random_batches()
    for keep in (1_000, 3):
        settings = dict(window_pairs=100, age=3, keep=keep)
        alone = feed(NewAccounts(**settings), batches)
        assert len(alone) > 6, "too few windows closed"
        alone = [
            (index, n_pairs, [(row, near(score), *counts) for row, score, *counts in rows])
            for index, n_pairs, rows in alone
        ]
        together = NewAccounts(**settings, group=dist.group.WORLD)
        expect(feed(together, deal(batches, rank)), alone, f"keep={keep}")


@pytest.mark.parametrize("world_size", [2, 3])
def test_ranks_agree_with_one_process(world_size):
    run_ranks(check_ranks_agree_with_one_process, world_size, world_size)


def check_pair_seen_on_two_ranks_counts_once(rank):
    counter = NewAccounts(window_pairs=8, age=1, group=dist.group.WORLD)
    counter.add(ids(1, 2, 3, 4), ids(7, 7, 7, 7))
    result = counter.add(ids(5, 5, 1, 2), ids(8, 8, 7, 7))  # on both ranks
    index, n_pairs, [(row, _, users, young)] = as_lists(result)
    expect((index, n_pairs, row, users, young), (1, 8, 8, 1, 1), "the window")


def test_pair_seen_on_two_ranks_counts_once():
    run_ranks(check_pair_seen_on_two_ranks_counts_once, 2, 2)


def check_error_on_one_rank_raises_on_all(rank):
    counter = NewAccounts(window_pairs=4, age=1, group=dist.group.WORLD)
    good, bad = ids(1, 2), ids(-1, 2)

    def failing(users=good, error=None):
        return lambda: counter.add(users, good, error)

    mine = ["it broke"] if rank == 1 else []
    expect_error(RuntimeError, ["rank 1", *mine], failing(error="it broke" if rank else None))
    expect_error(RuntimeError, ["rank 1"], failing(error="" if rank else None))
    # The rank with bad pairs says what is wrong with them
    if rank == 1:
        expect_error(ValueError, ["users", "negative"], failing(bad))
    else:
        expect_error(RuntimeError, ["rank 1"], failing())
    # A failure while the window closes. The pairs are kept, and the next call closes it.
    if rank == 1:
        first, counter._first = counter._first, None
        expect_error(TypeError, ["NoneType"], failing())
        counter._first = first
    else:
        expect_error(RuntimeError, ["rank 1"], failing())
    result = counter.add(ids(), ids())
    expect((result.index, result.n_pairs), (0, 4), "after the errors")


def test_error_on_one_rank_raises_on_all():
    run_ranks(check_error_on_one_rank_raises_on_all, 2, 2)
