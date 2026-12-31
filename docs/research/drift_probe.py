"""Does the movement of an item's row name attacked items? Evidence for docs/research/drift.md.

Synthetic data only. Run from the repository folder, with TorchRec installed:

    python docs/research/drift_probe.py headline 220    # 3% fake users
    python docs/research/drift_probe.py weak 220        # 1%
    python docs/research/drift_probe.py prepared 220    # 3%, accounts first used 21 days before
    python docs/research/drift_probe.py campaigns 220   # 3%, with 200 harmless campaigns
    python docs/research/drift_probe.py weak-prepared 220   # 1%, accounts first used 21 days before

Each takes a minute or two on one core. The model is the benchmark's. Most scores read its whole
item table after every window, which is more than a guard could do and favours drift. Those
marked "guard" read only what a guard could: see `sustained_scores`.
"""
import sys
import time

import numpy as np
import torch

from embedguard.benchmark.attacks import Attack, fake_users, inject
from embedguard.benchmark.replay import (
    KEEP, GuardView, NewAccountScorer, Popularity, Surge, _highest, _Table, draw_targets,
    item_lookups, reported,
)
from embedguard.benchmark.scoring import Scores, choose_threshold, flag
from embedguard.benchmark.streams import (
    ATTACK_START, TUNING_START, SyntheticConfig, synthetic,
)
from embedguard.benchmark.training import Recommender, TrainConfig

BATCH, WINDOW, DAYS, PREPARED = 2_048, 49_152, 7, 21
BUDGETS = (10, 100)
GROUP = 200  # rows that a row is compared with
SPANS = (1, 3)  # windows over which a row's movement is measured
LASTING = 3  # windows in each of which a row has to stand out, for the sustained scores
# Windows before the first scored one. The guard needs one more, to have read a row before it moves
SPARE = max(*SPANS, LASTING)


def unusual(value, *features, counted=False):
    """How far each value lies above what the features predict, in robust deviations.

    log(value) is fitted with a quadratic in the features. The spread is that of 200 rows with
    a similar prediction. Counts often tie, which would make it 0, so for them it is at least
    the noise of a Poisson count.
    """
    y, x = np.log(value + 1e-9), [np.log(f + 1.0) for f in features]
    columns = [np.ones(len(y)), *x, *(a * b for i, a in enumerate(x) for b in x[i:])]
    design = np.column_stack(columns)
    predicted = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    rest, order = y - predicted, np.argsort(predicted, kind="stable")
    first = np.minimum(np.arange(0, len(y), GROUP), len(y) - GROUP)  # the last may overlap
    groups = rest[order[first[:, None] + np.arange(GROUP)]]
    middle = np.median(groups, 1)
    spread = 1.4826 * np.median(abs(groups - middle[:, None]), 1)
    of = np.empty(len(y), dtype=np.int64)
    of[order] = np.arange(len(y)) // GROUP
    noise = np.exp(-predicted / 2) if counted else 0
    if not counted and spread.min() < 0.05:
        raise ValueError("a spread near 0 would make its rows look unusual")
    return np.maximum((rest - middle[of]) / np.maximum(spread[of], noise), 0)


def drift_scores(weights, counts, history, first):
    """Every candidate's score per window, from window `first` on.

    `weights` has one entry more than `counts`: the table before each window and after the last.
    """
    out = {}
    before = history + np.concatenate([[np.zeros_like(history)], np.cumsum(counts, 0)[:-1]])
    for k in range(first, len(counts)):
        for span in SPANS:
            j = k + 1 - span
            n, past = counts[j : k + 1].sum(0), before[j]
            seen = np.flatnonzero(n)
            old, move = weights[j][seen], weights[k + 1][seen] - weights[j][seen]
            length = np.linalg.norm(old, axis=1) + 1e-9
            along = (move * old).sum(1) / length
            size = np.linalg.norm(move, axis=1)
            aside = np.sqrt(np.maximum(size**2 - along**2, 0))
            surge = Surge().score(n, span * 2 * WINDOW, past, past.sum())[seen]
            found = {
                "drift, by past lookups": unusual(size, past[seen]),
                # The control: the same formula without the weights
                "lookups, by past lookups": unusual(n[seen], past[seen], counted=True),
                "drift, by past and present": unusual(size, past[seen], n[seen]),
                "sideways, by past and present": unusual(aside, past[seen], n[seen]),
                "surge x sideways": surge * unusual(aside, past[seen], n[seen]),
                "surge, all lookups": surge,
            }
            for name, value in found.items():
                score = np.zeros(len(n))
                score[seen] = value
                out.setdefault(f"{name}, {span}", []).append(score)
    return {name: as_scores(rows) for name, rows in out.items()}


def sustained_scores(weights, counts, passed, history, passed_history, first):
    """Scores of rows that stand out in each of the last `LASTING` windows, by the lowest.

    `passed` and `passed_history` are the counts that a guard passes on. In its view a row is
    scored in a window only if it was passed on in that window and in the one before, because
    otherwise its weights were not read when the window began. The rows it is compared with, and
    its past lookups, are limited in the same way.
    """
    single = {}
    before = history + np.concatenate([[np.zeros_like(history)], np.cumsum(counts, 0)[:-1]])
    known = passed_history + np.concatenate(
        [[np.zeros_like(history)], np.cumsum(passed, 0)[:-1]]
    )

    def add(name, seen, value):
        score = np.zeros(len(history))
        score[seen] = value
        single.setdefault(name, []).append(score)

    for k in range(first - LASTING + 1, len(counts)):
        size = np.linalg.norm(weights[k + 1] - weights[k], axis=1)
        seen = np.flatnonzero(counts[k])
        n, past = counts[k][seen], before[k][seen]
        add("drift", seen, unusual(size[seen], past))
        add("movement", seen, size[seen])
        add("lookups", seen, unusual(n, past, counted=True))
        add("surge", seen, Surge().score(counts[k], 2 * WINDOW, before[k], before[k].sum())[seen])
        seen = np.flatnonzero((passed[k] > 0) & (passed[k - 1] > 0))
        n, past = passed[k][seen], known[k][seen]
        add("drift, guard", seen, unusual(size[seen], past))
        add("movement, guard", seen, size[seen])
        add("lookups, guard", seen, unusual(n, past, counted=True))
    out = {}
    for name, scores in single.items():
        out[f"lowest of {LASTING}: {name}"] = [
            np.minimum.reduce(scores[i - LASTING + 1 : i + 1])
            for i in range(LASTING - 1, len(scores))
        ]
        if name.startswith("movement"):
            out[f"{name}, 1"] = scores[LASTING - 1 :]
    return {name: as_scores(rows) for name, rows in out.items()}


def as_scores(rows):
    kept = [_highest(score, KEEP) for score in rows]
    return Scores(
        np.repeat(np.arange(len(rows)), [len(k) for k in kept]), np.concatenate(kept),
        np.concatenate([score[k] for score, k in zip(rows, kept)]), len(rows) * 2 * WINDOW,
    )


class Stream:
    def __init__(self, seed, campaigns=0):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(seed + 7)
        self.events = e = synthetic(SyntheticConfig(campaigns=campaigns), seed)
        self.scorers = [Popularity(), Surge(), NewAccountScorer()]
        self.table = _Table(e, item_lookups, e.n_items, self.scorers, GuardView(), 24)
        self.model = Recommender(
            e.n_users, fake_users(e, 0.03), e.n_items, TrainConfig(), seed=0
        )
        # The checkpoint for prepared accounts, then the tuning period, then the attack
        self.early = self.position(e, ATTACK_START - PREPARED)
        self.model.train(e, 0, self.early)
        self.early_state = self.model.save()
        begin, end = self.position(e, TUNING_START), self.position(e, ATTACK_START)
        self.model.train(e, self.early, begin - SPARE * WINDOW)
        n = (end - begin) // WINDOW
        clean = self.follow(e, begin - SPARE * WINDOW, n + SPARE)
        self.model.restore(self.early_state)  # the windows need not end where the attack starts
        self.model.train(e, self.early, end - SPARE * WINDOW)
        self.state, self.start = self.model.save(), end - SPARE * WINDOW
        self.thresholds = {
            name: {b: choose_threshold(s, b) for b in BUDGETS} for name, s in clean.items()
        }
        self.clean = self.attack_period(e)

    @staticmethod
    def position(events, day):
        at = int(np.searchsorted(events.time, day))
        return at - at % BATCH

    def follow(self, events, first, n):
        """Train on `n` windows from `first` and score all but the spare ones."""
        rows = item_lookups(events)
        history = np.bincount(rows[: 2 * first], minlength=events.n_items)
        weights, counts, passed = [self.model.items.numpy().copy()], [], []

        def view(begin, end):  # in lookups. Exchanges are as long as a batch, so none is split
            turn = begin // GuardView().exchange + 1
            return reported(rows[begin:end], GuardView(), turn, events.n_items)

        for j in range(first, first + n * WINDOW, WINDOW):
            self.model.train(events, j, j + WINDOW)
            weights.append(self.model.items.numpy().copy())
            counts.append(np.bincount(rows[2 * j : 2 * (j + WINDOW)], minlength=events.n_items))
            passed.append(view(2 * j, 2 * (j + WINDOW)))
        counts, passed = np.array(counts), np.array(passed)
        return {
            **drift_scores(weights, counts, history, SPARE),
            **sustained_scores(weights, counts, passed, history, view(0, 2 * first), SPARE),
        }

    def attack_period(self, events, prepared=False):
        """Scores from the start of the attack. The model must have been trained up to it."""
        begin = self.position(events, ATTACK_START)
        first = begin - SPARE * WINDOW
        if prepared:
            self.model.restore(self.early_state)
            self.model.train(events, self.early, first)
        else:
            assert first == self.start
            self.model.restore(self.state)
        n = (int(np.searchsorted(events.time, ATTACK_START + DAYS)) - begin) // WINDOW
        return self.follow(events, first, n + SPARE)

    def found(self, target, share, prepared=0):
        attack = Attack(target, ATTACK_START, share, DAYS, 30, "proportional", prepared)
        attacked, _ = inject(self.events, attack, self.rng)
        result = {}
        for name, scores in self.attack_period(attacked, prepared > 0).items():
            for b, threshold in self.thresholds[name].items():
                usual = flag(self.clean[name], threshold, b)
                result[name, b] = target in flag(scores, threshold, b) - usual
        scores = self.table.attacked(attacked, DAYS, prepared=prepared > 0)[1]
        for i, scorer in enumerate(self.scorers):
            for b in BUDGETS:
                threshold = self.table.thresholds[i][b]
                usual = flag(self.table.clean(DAYS)[i], threshold, b)
                result[f"{scorer.name}, guard", b] = target in flag(scores[i], threshold, b) - usual
        return result


def report(label, results):
    for name in dict.fromkeys(name for name, _ in results[0]):
        line = "  ".join(f"@{b} {sum(r[name, b] for r in results):2}" for b in BUDGETS)
        print(f"{label}  {name:34}{line}  of {len(results)}", flush=True)


def targets(s, per_group):
    drawn = draw_targets(s.events, 0, per_group, s.rng)[1]
    return np.concatenate([drawn["rare"], drawn["medium"]]).tolist()


def attacks(seed, share=0.03, prepared=0, campaigns=0):
    s = Stream(seed, campaigns)
    label = f"stream {seed}  {share:.0%} prepared {prepared:2} campaigns {campaigns:3}"
    report(label, [s.found(t, share, prepared) for t in targets(s, 6)])


COMMANDS = {
    "headline": {}, "weak": {"share": 0.01}, "prepared": {"prepared": PREPARED},
    "campaigns": {"campaigns": 200}, "weak-prepared": {"share": 0.01, "prepared": PREPARED},
}


if __name__ == "__main__":
    began = time.monotonic()
    attacks(int(sys.argv[2]), **COMMANDS[sys.argv[1]])
    print(f"{time.monotonic() - began:.0f} s", file=sys.stderr)
