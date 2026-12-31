"""Measure everything the benchmark reports, on several streams side by side.

This is apart from the command, because a new process cannot import a package's `__main__`.
"""
from __future__ import annotations

import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace

import numpy as np
import torch

from .replay import (
    WINDOW, AttackSetting, FirstSeen, GuardView, NewAccountScorer, Popularity, Scorer, Surge,
    _child, recall_rows, recall_runs, user_rows, user_runs,
)
from .report import HEADLINE, ONE_EACH, headline, limits
from .streams import SyntheticConfig, synthetic
from .training import TrainConfig, success_rows, success_runs

BASELINES = (Popularity(), Surge())
USER_DETECTORS = (FirstSeen(), Popularity(), Surge())

# The headline setting first, then the others, which change one factor each
SETTINGS = (
    HEADLINE,
    *(AttackSetting(share=share, targets=1) for share in (0.005, 0.01, 0.05)),
    *(AttackSetting(days=days, targets=1) for days in (1, 30)),
    AttackSetting(fillers=None, targets=1),
    *(AttackSetting(filler_kind=kind, targets=1) for kind in ("random", "bandwagon", "copied")),
    *(AttackSetting(prepared=days, targets=1) for days in (7, 21)),
)


@dataclass(frozen=True)
class Configuration:
    """Everything a run depends on, apart from its seed and the package versions."""

    stream: SyntheticConfig = SyntheticConfig()
    stream_seeds: tuple[int, ...] = tuple(range(20))
    settings: tuple[AttackSetting, ...] = SETTINGS
    model_seeds: tuple[int, ...] = (3,) + (1,) * (len(SETTINGS) - 1)  # models per setting
    training: TrainConfig = TrainConfig()
    view: GuardView = GuardView()
    window: int = WINDOW  # exchanges
    # The headline setting is tried again on streams with this many harmless campaigns
    campaigns: tuple[int, ...] = (40, 200)

    def detectors(self) -> tuple[Scorer, ...]:
        """The baselines, and the new-account detector with windows as long as theirs."""
        step = self.view.exchange // 2  # each positive comes with a negative
        return (*BASELINES, NewAccountScorer(self.window * step, step))


DEFAULT = Configuration()
# Small streams have few lookups, so the exchanges are shorter too. A window then fits in a day.
QUICK = Configuration(
    stream=SyntheticConfig(
        users=1_000, items=10_000, events_per_day=8_000, new_items=0.3, surges=160
    ),
    stream_seeds=(0, 1),
    view=GuardView(exchange=512, top_k=125),
)


def _run_stream(configuration: Configuration, position: int, seed: int) -> dict:
    """Everything that is measured on one stream. `seed` decides its attacks."""
    torch.set_num_threads(1)  # the streams are what runs side by side
    c = configuration
    events = synthetic(c.stream, c.stream_seeds[position])

    def rng():  # a new one per table, so that all have the same attacks
        return np.random.default_rng(seed)

    # Full counts are windows of default exchanges. These hold as many lookups as the view's.
    full_window = c.window * c.view.exchange // GuardView().exchange

    def with_campaigns(n):
        busy = synthetic(replace(c.stream, campaigns=n), c.stream_seeds[position])
        return recall_runs(busy, c.detectors(), [ONE_EACH], c.view, rng(), c.window)

    return {
        "item": recall_runs(events, c.detectors(), c.settings, c.view, rng(), c.window),
        # Only the baselines, because a detector of pairs reads the same in both
        "item_full_counts": recall_runs(events, BASELINES, c.settings, None, rng(), full_window),
        "user": user_runs(events, USER_DETECTORS, c.settings, c.view, rng(), c.window),
        "success": success_runs(events, c.settings, c.model_seeds, rng(), c.training),
        "campaigns": {n: with_campaigns(n) for n in c.campaigns},
    }


def run(configuration: Configuration, seed: int, jobs: int) -> dict:
    """All tables and the headline. `jobs` streams run at the same time."""
    c = configuration
    rng = np.random.default_rng(seed)
    plan_rng, interval_rng = _child(rng), _child(rng)
    seeds = [int(plan_rng.integers(2**63)) for _ in c.stream_seeds]
    parts: list[dict] = [{} for _ in seeds]
    began = time.monotonic()
    # New processes rather than forks, because PyTorch's threads do not survive a fork
    with ProcessPoolExecutor(jobs, multiprocessing.get_context("spawn")) as pool:
        waiting = {pool.submit(_run_stream, c, i, s): i for i, s in enumerate(seeds)}
        for done, future in enumerate(as_completed(waiting), 1):
            parts[waiting[future]] = future.result()
            minutes = (time.monotonic() - began) / 60
            print(f"{done} of {len(seeds)} streams done after {minutes:.1f} min", file=sys.stderr)

    def of(name):
        return [part[name] for part in parts]

    success = success_rows(of("success"), c.settings, c.model_seeds, _child(interval_rng))
    results = {
        "item": recall_rows(of("item"), c.detectors(), c.settings, c.view, _child(interval_rng)),
        "item_full_counts": recall_rows(
            of("item_full_counts"), BASELINES, c.settings, None, _child(interval_rng)
        ),
        "user": user_rows(of("user"), USER_DETECTORS, c.settings, c.view, _child(interval_rng)),
        **success,
    }
    found = headline(results, _child(interval_rng))
    results["campaigns"] = [
        {"campaigns": n, **row}
        for n in c.campaigns
        for row in recall_rows(
            [part[n] for part in of("campaigns")], c.detectors(), [ONE_EACH], c.view,
            _child(interval_rng),
        )
    ]
    return {"headline": found, "limits": limits(results, _child(interval_rng)), **results}
