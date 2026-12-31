"""Small experiments behind the detectors plan, on synthetic data only.

    python docs/research/detectors_probe.py arrivals STREAM   recall by how many real users are new
    python docs/research/detectors_probe.py shares STREAM     recall by share of fake users
    python docs/research/detectors_probe.py aged STREAM       fake accounts made in advance
    python docs/research/detectors_probe.py campaigns STREAM  real new users who come for one item

STREAM is a seed of `embedguard.benchmark.streams`. Candidates were compared on streams 200 to
203 and checked on 204 to 211, some on fewer. The benchmark's own streams, 0 to 19, were not used.
Each command takes about a minute on one CPU core, and `arrivals` nearly two.
"""
import sys
from dataclasses import replace

import numpy as np

from embedguard.benchmark.attacks import Attack, inject
from embedguard.benchmark.replay import (
    KEEP, GuardView, Popularity, Surge, _highest, _Table, draw_targets, item_lookups,
)
from embedguard.benchmark.scoring import Scores, choose_threshold, flag
from embedguard.benchmark.streams import ATTACK_START, TUNING_START, SyntheticConfig, synthetic

WINDOW = 24 * 4_096 // 2  # events, so the same windows as the replay's
USERS = 5_000  # active at any time
AGES = (3, 7, 14)  # windows of about a day


def with_arrivals(events, per_day, rng):
    """Replace a share of the users by new accounts each day.

    An account ends at a random time, and a new one goes on with the same tastes and activity.
    Items and times do not change, so nothing else about the stream does.
    """
    if per_day == 0:
        return events
    n = rng.poisson(per_day * events.end * events.n_users)
    who, when = rng.integers(events.n_users, size=n), rng.random(n) * events.end
    order = np.lexsort((when, who))
    key = who[order] * 1_000.0 + when[order]  # one sorted list of (user, time)
    place = np.searchsorted(key, events.user * 1_000.0 + events.time, side="right")
    first = np.searchsorted(who[order], events.user)
    user = np.where(place > first, events.n_users + place - 1, events.user)
    return replace(events, user=user, n_users=events.n_users + n)


def with_campaigns(events, n, rng):
    """Add harmless campaigns: 20 to 200 real new users come for one item within 7 days.

    They behave exactly like fake users with proportional fillers, so only their number and
    the item differ. This is the hardest case for a detector that counts new users.
    """
    for _ in range(n):
        item = int(rng.choice(events.item[: 50_000]))
        start, size = int(rng.integers(1, events.end - 7)), int(rng.integers(20, 201))
        attack = Attack(item, start, size / events.n_users, 7, 30, "proportional")
        events, _ = inject(events, attack, rng)
    return events


def surprise(count, expected):
    log_factorial = np.cumsum(np.log(np.maximum(np.arange(count.max() + 1), 1)))
    value = expected - count * np.log(expected) + log_factorial[count]
    return np.where(count > expected, value, 0)


class Pairs:
    """What a batch view could give: per window and item, positives, users and young users."""

    def __init__(self, events, begin, end, first_seen):  # positions of events
        n, self.positives, self.users = events.n_items, [], []
        self.young = {age: [] for age in AGES}
        for j in range(begin, end - WINDOW + 1, WINDOW):
            user, item = events.user[j : j + WINDOW], events.item[j : j + WINDOW]
            distinct = np.unique(item * events.n_users + user)
            u, i = distinct % events.n_users, distinct // events.n_users
            self.positives.append(np.bincount(item, minlength=n))
            self.users.append(np.bincount(i, minlength=n))
            for age in AGES:
                # Not known from later lookups: a user's first one is never after this window
                recent = first_seen[u] >= j - (age - 1) * WINDOW
                self.young[age].append(np.bincount(i[recent], minlength=n))


def first_positions(user, n_users):
    first = np.full(n_users, len(user))
    ids, position = np.unique(user, return_index=True)
    first[ids] = position
    return first


def candidates(pairs, begin, before):
    """Each candidate's score per window. `before` holds positives and users up to `begin`."""
    out = {}
    for name in ("positives", "users"):
        history, n_history, rows, total = before[name].copy(), begin, [], 0
        for counts in getattr(pairs, name):
            expected = np.maximum((history + 1) * WINDOW / (n_history + WINDOW), 0.05)
            rows.append(surprise(counts, expected))
            history, n_history = history + counts, n_history + WINDOW
        out[{"positives": "surge, all positives", "users": "distinct users"}[name]] = rows
        if name == "positives":
            out["sustained surge"] = [sum(rows[max(k - 2, 0) : k + 1]) for k in range(len(rows))]
            lowest = [np.min(rows[max(k - 2, 0) : k + 1], 0) for k in range(len(rows))]
            out["lowest of 3 surges"] = lowest
    for age in AGES:
        rows, summed = [], []
        for k, (users, young) in enumerate(zip(pairs.users, pairs.young[age])):
            rows.append(surprise(young, np.maximum(users * young.sum() / users.sum(), 0.05)))
            summed.append(sum(rows[max(k - 6, 0) : k + 1]))
        out[f"young users, {age}"] = rows
        out[f"young users, {age}, 7 windows"] = summed
    return out


def as_scores(rows):
    window, row, value = [], [], []
    for i, score in enumerate(rows):
        kept = _highest(score, KEEP)
        window.append(np.full(len(kept), i))
        row.append(kept)
        value.append(score[kept])
    return Scores(*map(np.concatenate, (window, row, value)), len(rows) * 2 * WINDOW)


class Stream:
    def __init__(self, seed, per_day, campaigns=0):
        self.rng = np.random.default_rng(seed + 7)
        e = with_arrivals(synthetic(SyntheticConfig(), seed), per_day, self.rng)
        self.events = e = with_campaigns(e, campaigns, self.rng)
        self.table = _Table(e, item_lookups, e.n_items, [Popularity(), Surge()], GuardView(), 24)
        self.begin = self.table.begin // 2
        tuning = np.searchsorted(e.time, TUNING_START)
        self.tuning = tuning - tuning % 2_048
        first = first_positions(e.user, e.n_users)
        clean = self.score(e, self.tuning, self.begin, first)
        self.thresholds = {
            name: {b: choose_threshold(s, b) for b in (10, 100)} for name, s in clean.items()
        }
        self.clean = self.score(e, self.begin, np.searchsorted(e.time, ATTACK_START + 7), first)

    def score(self, e, begin, end, first):
        before = {  # distinct users per window add up, so count them per window in history too
            "positives": np.bincount(e.item[:begin], minlength=e.n_items),
            "users": self.users_before(e, begin),
        }
        scores = candidates(Pairs(e, begin, end, first), begin, before)
        return {name: as_scores(rows) for name, rows in scores.items()}

    def users_before(self, e, begin):
        """Summed over windows. The real events before the attack are the same in every run."""
        cache = self.__dict__.setdefault("cache", {})
        if begin not in cache:
            total = np.zeros(e.n_items, dtype=np.int64)
            for j in range(begin % WINDOW, begin, WINDOW):
                key = np.unique(e.item[j : j + WINDOW] * e.n_users + e.user[j : j + WINDOW])
                total += np.bincount(key // e.n_users, minlength=e.n_items)
            cache[begin] = total
        return cache[begin]

    def found(self, target, share, kind, age=0):
        e = self.events
        attack = Attack(target, ATTACK_START, share * USERS / e.n_users, 7, 30, kind)
        attacked, _ = inject(e, attack, self.rng)
        first = first_positions(attacked.user, attacked.n_users)
        first[e.n_users :] -= int(age * 50_000)  # as if each had looked something up before
        end = np.searchsorted(attacked.time, ATTACK_START + 7)
        result = {}
        for name, s in self.score(attacked, self.begin, end, first).items():
            for b, threshold in self.thresholds[name].items():
                usual = flag(self.clean[name], threshold, b)
                result[name, b] = target in flag(s, threshold, b) - usual
        scores = self.table.attacked(attacked, 7)[1]
        for i, name in enumerate(("popularity, guard", "surge, guard")):
            for b in (10, 100):
                threshold = self.table.thresholds[i][b]
                usual = flag(self.table.clean(7)[i], threshold, b)
                result[name, b] = target in flag(scores[i], threshold, b) - usual
        return result


def report(label, results):
    for name in dict.fromkeys(name for name, _ in results[0]):
        line = "  ".join(f"@{b} {np.mean([r[name, b] for r in results]):.2f}" for b in (10, 100))
        print(f"{label}  {name:28}{line}  n {len(results)}", flush=True)


def rare_and_medium(s, n_targets=6):
    targets = draw_targets(s.events, 0, n_targets, s.rng)[1]
    return np.concatenate([targets["rare"], targets["medium"]]).tolist()


def arrivals(seed):
    for rate in (0, 0.002, 0.01):
        s = Stream(seed, rate)
        results = [s.found(t, 0.03, "proportional") for t in rare_and_medium(s)]
        report(f"stream {seed}  arrivals {rate:.1%} a day", results)


def shares(seed):
    s = Stream(seed, 0.01)
    targets = rare_and_medium(s)
    for share in (0.005, 0.01, 0.03):
        results = [s.found(t, share, "proportional") for t in targets]
        report(f"stream {seed}  fakes {share:.1%}", results)


def aged(seed):
    s = Stream(seed, 0.01)
    targets = rare_and_medium(s, 3)
    for age in (0, 3, 7, 14, 21):
        results = [s.found(t, 0.03, "proportional", age) for t in targets]
        report(f"stream {seed}  accounts {age} days old", results)


def campaigns(seed):
    for n in (40, 200, 400):
        s = Stream(seed, 0.01, n)
        results = [s.found(t, 0.03, "proportional") for t in rare_and_medium(s, 3)]
        report(f"stream {seed}  {n} campaigns in 80 days", results)


if __name__ == "__main__":
    commands = {f.__name__: f for f in (arrivals, shares, aged, campaigns)}
    commands[sys.argv[1]](int(sys.argv[2]))
