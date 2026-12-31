"""Base detector interface for embedding anomaly detection."""
from abc import ABC, abstractmethod

from embedguard.alerts import Alert
from embedguard.stats import StatAccumulator


class BaseDetector(ABC):
    """Abstract base class for anomaly detectors.

    Subclasses implement ``check()`` which receives the current step,
    per-table stat accumulators, and the model. Returns a list of
    Alert objects (empty if nothing anomalous).

    ``needs`` says what ``check()`` reads: "rows" for lookup statistics, "weights" for
    the model's embedding weights, "gradients" for gradient statistics. A sharded model
    offers only "rows", and the guard refuses detectors that need more there.
    """

    needs: frozenset[str] = frozenset({"rows"})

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
