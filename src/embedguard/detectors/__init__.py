"""Base detector interface for embedding anomaly detection."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch.distributed import ProcessGroup

from embedguard.alerts import Alert
from embedguard.stats import StatAccumulator


class BaseDetector(ABC):
    """Abstract base class for anomaly detectors.

    Subclasses implement ``check()`` which receives the current step,
    per-table stat accumulators, and the model. Returns a list of
    Alert objects (empty if nothing anomalous).

    ``needs`` says what ``check()`` reads: "rows" for lookup statistics, "weights" for
    the model's embedding weights, "gradients" for gradient statistics, "pairs" for the
    pairs of user and row that the training loop passes to ``EmbedGuard.record_pairs``.
    A sharded model offers only "rows" and "pairs", and the guard refuses detectors that
    need more there.

    A detector that needs pairs names their table in ``table`` and implements
    ``add_pairs()``. The guard calls that just before every scheduled ``check()``.
    """

    needs: frozenset[str] = frozenset({"rows"})
    table: str | None = None

    def start(self, group: ProcessGroup | None) -> None:
        """Called once when a detector that needs pairs is added to a guard.

        ``group`` holds the ranks that train a sharded model, and is None for a plain one.
        """

    def add_pairs(
        self, step: int, users: torch.Tensor, rows: torch.Tensor, error: str | None = None
    ) -> None:
        """Take this rank's pairs since the last check.

        On a sharded model all ranks call this together. ``error`` says why this rank's pairs
        are incomplete. If any rank has one, this must raise RuntimeError on all of them.
        """
        raise NotImplementedError(f"{type(self).__name__} needs pairs but has no add_pairs()")

    @abstractmethod
    def check(
        self,
        step: int,
        table_stats: dict[str, StatAccumulator],
        model,
    ) -> list[Alert]:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...
