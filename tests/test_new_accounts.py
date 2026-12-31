"""The new-account detector in a guard, on a plain model and on several ranks.

The functions named `check_*` run on every rank. pytest does not rewrite their
assertions, so they carry their own messages.
"""
import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch

from embedguard import EmbedGuard
from embedguard.benchmark.scoring import Scores, choose_threshold
from embedguard.detectors.new_accounts import NewAccountDetector
from embedguard.pairs import NewAccounts

from tests.sharded import build_sharded, expect, expect_error, near, run_ranks

WINDOW = 200
TARGET = 77  # t_item_id has 100 rows, and traffic() uses the first 70
# A window of 200 pairs and a warm-up of 3 windows. 5,000 flags per million lookups allow 6 in
# a calibration of 3 windows.
SMALL = dict(window_pairs=WINDOW, age=3, slots=2**16)
CALIBRATED = dict(SMALL, budget=5_000, calibration=3)

pytestmark = pytest.mark.filterwarnings("ignore:NewAccountDetector detects nothing")


def ids(*values):
    return torch.tensor(values, dtype=torch.long)


def traffic(window, n_new=5, n_items=70):
    """One window of pairs: 100 old users, who are always there, and `n_new` new accounts."""
    random = np.random.default_rng(window)
    users = np.resize(np.arange(100), WINDOW)
    users[:n_new] = 1_000 * (window + 1) + np.arange(n_new)
    return torch.from_numpy(users), torch.from_numpy(random.integers(0, n_items, WINDOW))


def attacked(window, users=20):
    """The same, but new accounts look up TARGET in the last pairs. They stay the same."""
    pairs = traffic(window)
    pairs[0][-users:] = torch.arange(users) + 10**6
    pairs[1][-users:] = TARGET
    return pairs


def surging(window):
    """Old users look up TARGET as often as the fake ones do in `attacked`."""
    users, rows = traffic(window)
    rows[-20:] = TARGET
    return users, rows


def run(guard, batches, table="t_item_id"):
    alerts = []
    for users, rows in batches:
        guard.record_pairs(table, users, rows)
        alerts += guard.step()
    return alerts


def test_target_of_new_accounts_is_named(small_model):
    detector = NewAccountDetector("t_item_id", threshold=10.0, **SMALL)
    guard = EmbedGuard(small_model).add_detector(detector)
    assert run(guard, map(traffic, range(6))) == []
    [alert] = run(guard, [attacked(6)])
    assert (alert.step, alert.detector, alert.table) == (7, "new_accounts", "t_item_id")
    assert alert.details["row_id"] == TARGET
    assert alert.details["users"] == alert.details["new_accounts"] == 20
    assert alert.details["score"] >= 10
    assert "20 of its 20 users" in alert.message and f"Row {TARGET}" in alert.message
    # The same accounts are still new in the next window, which gives an alert of its own
    [again] = run(guard, [attacked(7)])
    assert (again.step, again.details["row_id"]) == (8, TARGET)


def test_accounts_older_than_the_age_are_not_seen(small_model):
    detector = NewAccountDetector("t_item_id", threshold=10.0, **SMALL)
    guard = EmbedGuard(small_model).add_detector(detector)
    run(guard, map(traffic, range(6)))
    named = [bool(run(guard, [attacked(window)])) for window in range(6, 11)]
    assert named == [True, True, True, False, False]


def test_item_that_surges_among_old_users_is_not_named(small_model):
    detector = NewAccountDetector("t_item_id", threshold=10.0, **SMALL)
    guard = EmbedGuard(small_model).add_detector(detector)
    assert run(guard, map(traffic, range(6))) == []
    assert run(guard, [surging(6)]) == []


def test_window_closes_at_the_check_that_fills_it(small_model):
    detector = NewAccountDetector("t_item_id", threshold=10.0, **SMALL)
    guard = EmbedGuard(small_model, check_interval=2).add_detector(detector)
    batches = [
        (users[i::5], rows[i::5])
        for users, rows in [*map(traffic, range(6)), attacked(6), traffic(7)]
        for i in range(5)
    ]
    alerts = run(guard, batches)
    # The attack is in steps 31 to 35. Every window takes three checks of 80 pairs.
    assert {alert.details["row_id"] for alert in alerts} == {TARGET}
    assert [alert.step for alert in alerts] == [36]
    assert alerts[0].details["window_pairs"] == 240


def test_no_pairs_raises(small_model):
    guard = EmbedGuard(small_model).add_detector(NewAccountDetector("t_item_id", 1.0, **SMALL))
    with pytest.raises(RuntimeError, match="t_item_id.*record_pairs"):
        guard.step()


@pytest.mark.parametrize("threshold", [None, 10.0])
def test_no_alert_and_a_warning_during_warm_up(small_model, threshold):
    detector = NewAccountDetector("t_item_id", threshold, **CALIBRATED)
    quiet = 3 if threshold else 6
    with pytest.warns(UserWarning, match=f"nothing in the first {quiet * WINDOW:,} pairs") as seen:
        guard = EmbedGuard(small_model).add_detector(detector)
        states = []
        for window in range(quiet):
            states.append(detector.state)
            assert run(guard, [attacked(window)]) == []
    assert len([w for w in seen if "NewAccountDetector" in str(w.message)]) == 1
    assert seen[0].filename == __file__
    assert states == ["warming up"] * 3 + ["calibrating"] * (quiet - 3)
    assert detector.state == "watching"


def test_warning_states_the_age_in_pairs(small_model):
    with pytest.warns(UserWarning, match="first used more than 688,128 pairs before"):
        EmbedGuard(small_model).add_detector(NewAccountDetector("t_item_id"))


def test_warning_as_an_error_does_not_add_the_detector(small_model):
    guard, detector = EmbedGuard(small_model), NewAccountDetector("t_item_id")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning):
            guard.add_detector(detector)
    assert guard.step() == []
    guard.add_detector(detector)


def test_threshold_equals_choose_threshold(small_model):
    detector = NewAccountDetector("t_item_id", **CALIBRATED)
    guard = EmbedGuard(small_model).add_detector(detector)
    windows = [traffic(window, n_new=30) for window in range(12)]
    counter = NewAccounts(**SMALL)
    results = [counter.add(*pairs) for pairs in windows]

    assert run(guard, windows[:6]) == []
    calibration = results[3:6]
    scores = Scores(
        window=np.concatenate([np.full(len(r.rows), r.index) for r in calibration]),
        row=np.concatenate([r.rows.numpy() for r in calibration]),
        score=np.concatenate([r.scores.numpy() for r in calibration]),
        n_lookups=2 * 3 * WINDOW,
    )
    assert len(scores.score) > 6
    assert detector.threshold == choose_threshold(scores, 5_000) > 0

    alerts = run(guard, windows[6:])
    expected = [
        (result.index, row, score)
        for result in results[6:]
        for row, score in zip(result.rows.tolist(), result.scores.tolist())
        if score >= detector.threshold
    ]
    assert expected
    found = [(a.details["window"], a.details["row_id"], a.details["score"]) for a in alerts]
    assert found == expected


def test_quiet_calibration_gives_a_threshold_of_zero(small_model):
    detector = NewAccountDetector("t_item_id", **CALIBRATED)
    guard = EmbedGuard(small_model).add_detector(detector)
    assert run(guard, [traffic(window, n_new=0) for window in range(8)]) == []
    assert (detector.state, detector.threshold) == ("watching", 0)
    alerts = run(guard, [attacked(8)])
    assert TARGET in {alert.details["row_id"] for alert in alerts}
    assert all(alert.details["score"] > 0 for alert in alerts)


def test_settings_without_an_allowance_are_refused():
    # 10 flags per million lookups are 0.02 per window of 1,000 pairs
    with pytest.raises(ValueError, match="calibration to at least 50"):
        NewAccountDetector("t", window_pairs=1_000)
    NewAccountDetector("t", window_pairs=1_000, calibration=50)
    with pytest.raises(ValueError, match="calibration to at least 50"):
        NewAccountDetector("t", window_pairs=1_000, calibration=49)
    NewAccountDetector("t", threshold=1.0, window_pairs=1_000)  # needs no calibration
    # The default allows 13 flags
    with pytest.raises(ValueError, match="keep to at least 13"):
        NewAccountDetector("t", keep=12)
    NewAccountDetector("t", keep=13)


@pytest.mark.parametrize("settings, message", [
    (dict(threshold=-1.0), "threshold"),
    (dict(threshold=float("nan")), "threshold"),
    (dict(budget=0), "budget"),
    (dict(calibration=0), "calibration"),
    (dict(age=0), "age"),
])
def test_bad_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        NewAccountDetector("t", **settings)


def test_detector_belongs_to_one_guard(small_model):
    detector = NewAccountDetector("t_item_id")
    EmbedGuard(small_model).add_detector(detector)
    with pytest.raises(ValueError, match="already added"):
        EmbedGuard(small_model).add_detector(detector)


def test_batch_memory_can_be_reused(small_model):
    detector = NewAccountDetector("t_item_id", threshold=10.0, **SMALL)
    guard = EmbedGuard(small_model, check_interval=2).add_detector(detector)
    users, rows = torch.empty(WINDOW // 2, dtype=torch.long), torch.empty(WINDOW // 2).long()
    alerts = []
    for all_users, all_rows in [*map(traffic, range(6)), attacked(6)]:
        for half in (slice(None, WINDOW // 2), slice(WINDOW // 2, None)):
            users.copy_(all_users[half]), rows.copy_(all_rows[half])
            guard.record_pairs("t_item_id", users, rows)
            users.fill_(0), rows.fill_(0)
            alerts += guard.step()
    assert [alert.details["row_id"] for alert in alerts] == [TARGET]


def test_detector_does_not_load_the_benchmark():
    code = (
        "import sys, embedguard.detectors.new_accounts\n"
        "assert not [name for name in sys.modules if name.startswith('embedguard.benchmark')]"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# On several ranks. t_a has 11 rows, so these streams use fewer items.


def small_traffic(window, rank, target=False):
    """This rank's part of a window: rank 0 has three quarters of the pairs."""
    users, rows = traffic(window, n_items=9)
    if target:
        users[-40:], rows[-40:] = torch.arange(40) + 10**6, 10
    mine = (torch.arange(WINDOW) % 4 == 3) == (rank == 1)
    return users[mine], rows[mine]


def guarded(sharding="row_wise", threshold=10.0, **settings):
    detector = NewAccountDetector("t_a", threshold, **{**SMALL, **settings})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return EmbedGuard(build_sharded(sharding)).add_detector(detector), detector


def check_all_ranks_raise_the_same_alerts(rank):
    for sharding in ("table_wise", "row_wise"):
        for threshold in (10.0, None):
            settings = {} if threshold else dict(budget=5_000, calibration=3)
            guard, detector = guarded(sharding, threshold, **settings)
            alerts = run(guard, [small_traffic(w, rank) for w in range(6)], "t_a")
            expect(alerts, [], f"{sharding}: alerts before the attack")
            alerts = run(guard, [small_traffic(6, rank, target=True)], "t_a")
            named = [(a.step, a.details["row_id"], a.details["new_accounts"]) for a in alerts]
            expect(named[0], (7, 10, 40), f"{sharding}, threshold {threshold}: the target")

            # One process that gets all pairs says the same
            alone = NewAccountDetector("t_a", threshold, **SMALL, **settings)
            expected = []
            for w in range(7):
                alone.add_pairs(w + 1, *map(torch.cat, zip(
                    *(small_traffic(w, r, target=w == 6) for r in range(2))
                )))
                expected += alone.check(w + 1, {}, None)
            expect(detector.threshold, near(alone.threshold), f"{sharding}: the threshold")
            expect(
                [(a.step, a.message, a.details) for a in alerts],
                [(a.step, a.message, near(a.details)) for a in expected],
                f"{sharding}, threshold {threshold}: alerts",
            )


def test_all_ranks_raise_the_same_alerts():
    run_ranks(check_all_ranks_raise_the_same_alerts, 2, 2)


def check_missing_calls(rank):
    words = ["t_a", "record_pairs"]
    good = ids(1, 2), ids(3, 4)

    guard, _ = guarded()
    expect_error(RuntimeError, words, guard.step)  # no rank called it

    # Only rank 0 calls it, as under `if rank == 0`
    if rank == 0:
        guard.record_pairs("t_a", *good)
    expect_error(RuntimeError, [*words, "rank 1"], guard.step)

    # A rank without positives is fine, also after an error
    guard.record_pairs("t_a", *(good if rank == 0 else (torch.tensor([]), torch.tensor([]))))
    expect(guard.step(), [], "alerts")

    # A call that is missing at a step without a check. No rank may raise before the check.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        guard = EmbedGuard(build_sharded("row_wise"), check_interval=10)
        guard.add_detector(NewAccountDetector("t_a", 1.0, **SMALL))
    for step in range(1, 10):
        if (rank, step) != (1, 4):
            guard.record_pairs("t_a", *good)
        expect(guard.step(), [], f"step {step}")
    guard.record_pairs("t_a", *good)
    mine = ["step 4"] if rank == 1 else []
    expect_error(RuntimeError, [*words, "rank 1", *mine], guard.step)


def test_rank_that_misses_calls_raises_on_all():
    run_ranks(check_missing_calls, 2, 2)


def check_bad_pairs_on_one_rank_raise_on_all(rank):
    guard, _ = guarded()
    good = ids(1, 2), ids(3, 4)
    bad = {
        "same length": (ids(1), ids(3, 4)),
        "negative": (ids(-1, 2), ids(3, 4)),
        "integers": (torch.tensor([0.5]), ids(3)),
        "11 rows": (ids(1), ids(11)),
        "AttributeError": (None, None),
    }
    for words, pairs in bad.items():
        guard.record_pairs("t_a", *(pairs if rank == 1 else good))  # does not raise
        mine = [words] if rank == 1 else []
        expect_error(RuntimeError, ["t_a", "rank 1", *mine], guard.step)
    # Also for tables whose pairs no detector needs
    for table, words in (("t_b", "13 rows"), ("t_c", "t_c")):
        guard.record_pairs("t_a", *good)
        guard.record_pairs(table, ids(1), ids(13 if rank == 1 else 3))
        mine = [words] if rank == 1 or table == "t_c" else []
        expect_error(RuntimeError, ["rank", *mine], guard.step)
    guard.record_pairs("t_a", *good)
    expect(guard.step(), [], "after the errors")


def test_bad_pairs_on_one_rank_raise_on_all():
    run_ranks(check_bad_pairs_on_one_rank_raise_on_all, 2, 2)


def check_only_rank_zero_warns(rank):
    guard = EmbedGuard(build_sharded("row_wise"))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        guard.add_detector(NewAccountDetector("t_a"))
    expect(["688,128" in str(w.message) for w in seen], [True] * (rank == 0), "warnings")
    # As an error it is raised everywhere, or one rank would go on alone
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        add = lambda: guard.add_detector(NewAccountDetector("t_a"))  # noqa: E731
        expect_error(UserWarning, ["688,128"], add)


def test_only_rank_zero_warns():
    run_ranks(check_only_rank_zero_warns, 2, 2)
