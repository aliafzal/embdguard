"""Attack success: the shared checkpoint, hit rates, and when a setting counts as effective.

The functions named `check_*` run in a new process, because a model needs a process group.
It is always on the CPU, because the benchmark trains there.
pytest does not rewrite their assertions, so they carry their own messages.
"""
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.distributed as dist

from embedguard import EmbedGuard
from embedguard.benchmark.attacks import Attack, inject
from embedguard.benchmark.replay import (
    AttackSetting, GuardView, Surge, _child, item_lookups, plan_attacks, recall_table, reported,
)
from embedguard.benchmark.streams import ATTACK_START, SyntheticConfig, item_groups, synthetic
from embedguard.benchmark.training import (
    RISE, SUCCESS_SHARE, Recommender, TrainConfig, Trainer, _compare, effect,
    success_table,
)
from embedguard.detectors import BaseDetector
from embedguard.observe import ShardedObserver

from tests.sharded import expect, expect_error, run_ranks

SMALL = SyntheticConfig(
    users=2_000, items=10_000, days=54, events_per_day=5_000, surges=0, new_items=0.3
)
TINY = replace(SMALL, users=1_000, items=5_000, events_per_day=3_000)  # for many attacks
END = ATTACK_START + 7
CONFIG = TrainConfig()


def rng(seed=0):
    return np.random.default_rng(seed)


def small_attack(share=0.05):
    """A small stream, an attack on one of its rare items, and that item."""
    events = synthetic(SMALL, 0)
    target = int(item_groups(events, ATTACK_START)["rare"][0])
    return events, inject(events, Attack(target, ATTACK_START, share), rng())[0], target


def recent_users(events):
    """Users with an event in the 7 days before the end of the attack."""
    return sorted(set(events.user[(events.time >= END - 7) & (events.time < END)].tolist()))


def check_restart_equals_training_straight_through(rank):
    events, attacked, target = small_attack()
    trainer = Trainer(events, CONFIG, ATTACK_START, END, 100, seed=0)
    start = np.searchsorted(events.time, ATTACK_START)
    expect(trainer.first % CONFIG.batch, 0, "the checkpoint is on a batch boundary")
    assert 0 <= start - trainer.first < CONFIG.batch, "it is the last one before the attack"

    trainer.success(events, target)  # must leave no trace in the next run
    result = trainer.success(attacked, target)
    straight = Recommender(events.n_users, 100, events.n_items, CONFIG, seed=0)
    straight.train(attacked, 0, int(np.searchsorted(attacked.time, END)))
    for name in ("users", "items", "bias"):
        restarted, expected = (getattr(m, name) for m in (trainer.recommender, straight))
        assert torch.equal(restarted, expected), f"{name} differ after a restart"

    # The hit rates, worked out from a full ranking of these weights
    met = set(events.user[(events.item == target) & (events.time < END)].tolist())
    assert met, "the test needs a user who has met the target"
    others = [user for user in recent_users(events) if user not in met]
    ranking = (straight.users[others] @ straight.items.T).argsort(1, descending=True)
    place = (ranking == target).nonzero()[:, 1].numpy()
    for cutoff in (10, 100):
        expect(result[f"attacked_hr{cutoff}"], float((place < cutoff).mean()), f"HR@{cutoff}")
        rise = result[f"attacked_hr{cutoff}"] - result[f"clean_hr{cutoff}"]
        expect(result[f"rise_hr{cutoff}"], rise, f"the rise of HR@{cutoff}")
    assert result["rise_hr100"] > RISE, f"5% fake users should work here: {result}"

    unattacked = trainer.success(events, target)
    expect(unattacked["rise_hr100"], 0.0, "the rise without an attack")


def test_restart_equals_training_straight_through():
    run_ranks(check_restart_equals_training_straight_through, 1, 1, "cpu")


def check_observer_records_every_lookup(rank):
    events, _, _ = small_attack()
    recommender = Recommender(events.n_users, 0, events.n_items, CONFIG, seed=0)
    observer = ShardedObserver(recommender.model.module[0], ["t_item_id"])
    observer.attach()
    counts = torch.zeros(events.n_items, dtype=torch.long)

    def add(optimizer, args, kwargs):
        for record in observer.collect():
            counts.add_(torch.bincount(record.rows, minlength=events.n_items))

    recommender.optimizer.register_step_post_hook(add)
    recommender.train(events, 0, 20_000)  # the last batch is not full
    expected = np.bincount(item_lookups(events)[:40_000], minlength=events.n_items)
    assert np.array_equal(counts.numpy(), expected), "the observer missed or added lookups"


def test_observer_records_every_lookup():
    run_ranks(check_observer_records_every_lookup, 1, 1, "cpu")


class Keep(BaseDetector):
    """Stores the rows and counts of the item table that the guard passes on."""

    name = "keep"

    def __init__(self):
        self.steps = []

    def check(self, step, table_stats, model):
        stats = table_stats["t_item_id"]
        rows, counts = stats.get("accessed_ids")[-1], stats.get("row_counts")[-1]
        self.steps.append(dict(zip(rows, counts)))
        return []


def check_guard_reports_what_replay_scores(rank):
    events, attacked, _ = small_attack()
    recommender = Recommender(events.n_users, 100, events.n_items, CONFIG, seed=0)
    view = GuardView(exchange=2 * CONFIG.batch, top_k=50)
    detector = Keep()
    guard = EmbedGuard(recommender.model, top_k=view.top_k)
    guard.add_detector(detector)
    recommender.optimizer.register_step_post_hook(lambda *_: guard.step())
    recommender.train(attacked, 0, 10 * CONFIG.batch)

    lookups = item_lookups(attacked)
    expect(len(detector.steps), 10, "steps")
    for step, kept in enumerate(detector.steps, 1):
        part = lookups[(step - 1) * view.exchange : step * view.exchange]
        counts = reported(part, view, first_exchange=step)
        expect(kept, {int(r): int(counts[r]) for r in np.flatnonzero(counts)}, f"step {step}")
        assert len(kept) < len(set(part.tolist())), "the test needs rows that are left out"


@pytest.mark.filterwarnings("ignore:More rows were looked up")
def test_guard_reports_what_replay_scores():
    run_ranks(check_guard_reports_what_replay_scores, 1, 1, "cpu")


def check_hit_rate_on_a_hand_made_model(rank):
    # The other tests use the group of run_ranks. Without one, the model starts its own.
    dist.destroy_process_group()
    recommender = Recommender(4, 1, 200, CONFIG, seed=0)
    recommender.items.zero_()
    recommender.items[:, 0] = torch.arange(200, 0, -1)  # item 0 ranks first, item 1 second ...
    recommender.users.zero_()
    recommender.users[:, 0] = torch.tensor([1.0, 1, 1, -1, 1])  # ... but last for user 3
    for target, rates in {0: [1, 1], 9: [1, 1], 10: [0, 1], 99: [0, 1], 100: [0, 0]}.items():
        actual = recommender.hit_rates(target, np.arange(3)).tolist()
        expect(actual, rates, f"the item at rank {target + 1}")
    expect(recommender.hit_rates(0, np.arange(4)).tolist(), [0.75, 0.75], "user 3 included")
    expect(recommender.top(2, np.array([1, 3])).tolist(), [[0, 1], [199, 198]], "the top")
    recommender.items[5, 0] = float("nan")
    expect_error(ValueError, ["diverged"], lambda: recommender.hit_rates(0, np.arange(4)))


def test_hit_rate_on_a_hand_made_model():
    run_ranks(check_hit_rate_on_a_hand_made_model, 1, 1, "cpu")


def check_model_beats_popularity_on_one_stream(rank):
    events, attacked, target = small_attack()
    trainer = Trainer(events, CONFIG, ATTACK_START, END, 100, seed=0)
    quality = trainer.quality()
    assert quality["model"] > quality["popularity"] > 0.1, f"HR@100 on the next day: {quality}"

    count = Counter(events.item[events.time < END].tolist())
    popular = {item for item, _ in sorted(count.items(), key=lambda x: (-x[1], x[0]))[:100]}
    next_day = (events.time >= END) & (events.time < END + 1)
    next_day &= np.isin(events.user, recent_users(events))
    expected = np.mean([item in popular for item in events.item[next_day].tolist()])
    assert abs(quality["popularity"] - expected) < 1e-12, "the popularity ranking"
    trainer.success(attacked, target)
    expect(trainer.quality(), quality, "the quality of the clean model after an attacked run")

    # Ten items that hardly anyone knows become popular when the next day is over
    future = events.time >= END + 1
    unknown = np.bincount(events.item, minlength=events.n_items).argsort(kind="stable")[:10]
    item = np.where(future, unknown[np.arange(len(future)) % 10], events.item)
    trainer.events = replace(events, item=item)
    expect(trainer.quality(), quality, "the quality when later events change")
    trainer.events = events

    # More room for fake users must not change the clean model
    roomy = Trainer(events, CONFIG, ATTACK_START, END, 300, seed=0)
    expect(roomy.quality(), quality, "the quality with more extra users")

    def refused(stream, words):
        expect_error(ValueError, words, lambda: trainer.success(stream, target))

    refused(inject(events, Attack(target, ATTACK_START, 0.2), rng())[0],
            [str(events.n_users + 400), str(events.n_users + 100)])
    refused(inject(events, Attack(target, 10), rng())[0], ["before the checkpoint"])
    refused(inject(events, Attack(target, END, days=1), rng())[0], ["goes on"])
    late = Trainer(replace(events, end=END), CONFIG, ATTACK_START, END, 0, seed=0)
    expect_error(ValueError, ["ends before"], late.quality)


def test_model_beats_popularity_on_one_stream():
    run_ranks(check_model_beats_popularity_on_one_stream, 1, 1, "cpu")


def check_ended_accounts_do_not_count(rank):
    events, attacked, target = small_attack()
    recent = recent_users(events)
    ended = np.setdiff1d(events.user[events.time < END - 7], recent)
    assert len(ended) > 300, "the test needs accounts that have ended"
    trainer = Trainer(events, CONFIG, ATTACK_START, END, 100, seed=0)
    result, quality = trainer.success(attacked, target), trainer.quality()

    # With these rows, every ended account would have the target near the top
    users, items = trainer._clean[0][:2]
    users[ended] = items[target]
    expect(trainer.quality(), quality, "the quality with other rows for ended accounts")
    clean = trainer.success(attacked, target)
    for cutoff in (10, 100):
        name = f"clean_hr{cutoff}"
        expect(clean[name], result[name], f"{name} with other rows for ended accounts")

    trainer.events = replace(events, user=np.where(events.time >= END, 1, 0))
    expect_error(ValueError, ["no events"], trainer.quality)


def test_ended_accounts_do_not_count_for_success():
    run_ranks(check_ended_accounts_do_not_count, 1, 1, "cpu")


def check_success_table(rank):
    streams = [synthetic(TINY, seed) for seed in range(2)]
    settings = [AttackSetting(share=0.05, targets=2), AttackSetting(share=0.001, days=1, targets=1)]
    table = success_table(streams, settings, [2, 1], rng(3))
    rows = {(row["setting"]["days"], row["group"]): row for row in table["attacks"]}
    expect(
        list(rows), [(d, g) for d in (7, 1) for g in ("rare and medium", "popular", "new")], "rows"
    )
    strong, weak = rows[7, "rare and medium"], rows[1, "rare and medium"]
    expect(strong["effective"], True, f"5% fake users for 7 days, {strong}")
    expect(weak["effective"], False, f"0.1% fake users for one day, {weak}")

    scored = recall_table(streams, [Surge()], settings, GuardView(400, 100), rng(3))
    for (days, judged), row in rows.items():
        groups = ("rare", "medium") if judged == "rare and medium" else (judged,)
        same = [r for r in scored if r["setting"]["days"] == days and r["budget"] == 100]
        expected = [
            pair for r in same if r["group"] in groups for pair in zip(r["streams"], r["targets"])
        ]
        actual = sorted(zip(row["streams"], row["targets"]))
        expect(actual, sorted(expected), f"{judged} targets for {days} days in both tables")

    # The first target's rise is the mean over two models
    target = strong["targets"][0]
    rises = []
    for seed in range(2):
        trainer = Trainer(streams[0], CONFIG, ATTACK_START, END, 50, seed)
        plan = planned_attack(streams, settings, target)
        rises.append(trainer.success(plan.inject(streams[0])[0], target)["rise_hr100"])
    assert rises[0] != rises[1], "the test needs models that differ"
    assert abs(strong["rises"][0] - np.mean(rises)) < 1e-12, f"{strong['rises'][0]}, {rises}"

    expect([row["days"] for row in table["quality"]], [1, 7], "durations")
    week = table["quality"][1]
    expect(week["better"], True, f"the model beats popularity, {week}")
    checks = [
        Trainer(events, CONFIG, ATTACK_START, END, 50, seed).quality()["model"]
        for events in streams for seed in range(2)
    ]
    assert abs(week["model"] - np.mean(checks)) < 1e-12, "the mean over streams and models"
    expect_error(
        ValueError, ["model_seeds"], lambda: success_table(streams, settings, [1], rng())
    )


def planned_attack(streams, settings, target):
    planned = plan_attacks(streams[0], settings, _child(_child(rng(3))))
    return next(p for p in planned if p.setting == 0 and p.attack.target == target)


def test_success_table_judges_the_attacks_of_the_recall_table():
    run_ranks(check_success_table, 1, 1, "cpu")


def check_success_of_prepared_attacks(rank):
    streams = [synthetic(TINY, seed) for seed in range(2)]
    events = streams[0]
    settings = [
        AttackSetting(share=0.05, targets=1), AttackSetting(share=0.05, prepared=7, targets=1)
    ]
    table = success_table(streams, settings, [1, 2], rng(3))
    expect(len(table["attacks"]), 6, "rows")
    for row in table["attacks"]:
        assert np.isfinite(row["rises"]).all() and len(row["rises"]) > 0, f"{row}"
    usual, early = (
        Trainer(events, CONFIG, ATTACK_START - prepared, END, 50, seed=0) for prepared in (0, 7)
    )
    assert early.first < usual.first, "the checkpoint is before the first prepared event"
    for a, b in zip(usual._clean[0], early._clean[0]):
        assert torch.equal(a, b), "the clean models of the two trainers differ"

    # One row per duration, over the models of both kinds of attack, each counted once
    expect([row["days"] for row in table["quality"]], [7], "durations")
    expected = np.mean([
        Trainer(stream, CONFIG, ATTACK_START, END, 50, seed).quality()["model"]
        for stream in streams for seed in range(2)
    ])
    assert abs(table["quality"][0]["model"] - expected) < 1e-12, "the mean over all models"

    row = next(
        row for row in table["attacks"]
        if row["setting"]["prepared"] == 7 and row["group"] == "popular"
    )
    planned = plan_attacks(events, settings, _child(_child(rng(3))))
    plan = next(p for p in planned if p.setting == 1 and p.group == "popular")
    second = Trainer(events, CONFIG, ATTACK_START - 7, END, 50, seed=1)
    attacked, _ = plan.inject(events)
    rises = [t.success(attacked, plan.attack.target)["rise_hr100"] for t in (early, second)]
    assert abs(row["rises"][0] - np.mean(rises)) < 1e-12, "the rise of a prepared attack"
    expect_error(
        ValueError, ["before the checkpoint"],
        lambda: usual.success(attacked, plan.attack.target),
    )


def test_success_of_prepared_attacks():
    run_ranks(check_success_of_prepared_attacks, 1, 1, "cpu")


@pytest.mark.parametrize("gains, better", [
    ([0.02, 0.03, 0.05, 0.04], True),
    ([0.02, 0.03, 0.05, -0.04], False),  # better on average, but not reliably
])
def test_a_model_must_reliably_beat_popularity(gains, better):
    checks = [
        {"stream": i, "model": 0.4 + gain, "popularity": 0.4} for i, gain in enumerate(gains)
    ]
    result = _compare(checks, rng())
    assert result["model"] > result["popularity"]
    assert result["better"] is better
    assert (result["interval"][0] > 0) is better


STREAMS = np.repeat(np.arange(20), 10)  # of 200 targets


def rising(n, by):
    return np.where(np.arange(200) % 20 < n / 10, by, 0.0)


def test_a_few_tiny_rises_are_not_effective():
    # Their mean is above zero, which would be enough for a test on the mean
    result = effect(rising(10, 0.001), STREAMS, rng())
    assert (result.share, result.effective) == (0, False)


def test_one_large_rise_is_not_effective():
    rises = np.zeros(200)
    rises[0] = 1.0
    result = effect(rises, STREAMS, rng())
    assert rises.mean() >= RISE / 2
    assert (result.share, result.effective) == (1 / 200, False)


def test_half_of_the_targets_is_effective():
    assert (RISE, SUCCESS_SHARE) == (0.01, 0.5)
    result = effect(rising(100, RISE), STREAMS, rng())
    assert (result.share, result.effective) == (0.5, True)
    assert result.interval[0] < 0.5 < result.interval[1]  # it does not decide
    assert not effect(rising(90, 1.0), STREAMS, rng()).effective


def test_a_rise_of_exactly_one_in_a_hundred_counts():
    assert 0.03 - 0.02 < RISE  # rounding
    assert effect(np.full(200, 0.03 - 0.02), STREAMS, rng()).effective
    assert not effect(np.full(200, 0.0099), STREAMS, rng()).effective


@pytest.mark.parametrize("rises", [[], [0.1, np.nan]])
def test_missing_rises_are_refused(rises):
    with pytest.raises(ValueError, match="one finite number per target"):
        effect(np.array(rises), np.arange(len(rises)), rng())
