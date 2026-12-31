"""Ring-buffer statistics accumulator for per-step embedding metrics."""
import collections
import numpy as np


class StatAccumulator:
    """Fixed-size ring buffer for per-step statistics.

    Stores the last ``window_size`` values for each stat name.
    Supports efficient rolling mean, std, and z-score computation.
    """

    def __init__(self, window_size: int = 100):
        self._window_size = window_size
        self._buffers: dict[str, collections.deque] = {}
        self._since_check: list[dict] = []
        self._count = 0

    def push(self, stats: dict, *, continues: bool = False) -> None:
        """Record one step's statistics.

        ``continues`` means the detectors have not run since the previous push, so
        ``since_check`` keeps the earlier values too.
        """
        if not continues:
            self._since_check = []
        self._since_check.append(dict(stats))
        for name, value in stats.items():
            if name not in self._buffers:
                self._buffers[name] = collections.deque(maxlen=self._window_size)
            try:
                self._buffers[name].append(float(value))
            except (TypeError, ValueError):
                # Non-numeric values (e.g. list of accessed_ids) stored as-is
                self._buffers[name].append(value)
        self._count += 1

    def get(self, stat_name: str):
        """Return array of recent values for a stat (oldest first).

        Returns np.ndarray for numeric stats, or list for non-numeric
        (e.g. variable-length accessed_ids lists).
        """
        if stat_name not in self._buffers:
            return np.array([])
        try:
            return np.array(self._buffers[stat_name])
        except ValueError:
            return list(self._buffers[stat_name])

    def since_check(self, stat_name: str) -> list:
        """Return the values pushed since the detectors last ran, oldest first.

        Steps without the stat are left out, so the list is empty if no step had it.
        Unlike ``get``, it holds no value that an earlier check has already used.
        """
        return [stats[stat_name] for stats in self._since_check if stat_name in stats]

    def rolling_mean(self, stat_name: str, n: int = None) -> float:
        """Mean of last n values (default: all in window)."""
        arr = self.get(stat_name)
        if len(arr) == 0:
            return 0.0
        if n is not None:
            arr = arr[-n:]
        return float(arr.mean())

    def rolling_std(self, stat_name: str, n: int = None) -> float:
        """Standard deviation of last n values."""
        arr = self.get(stat_name)
        if len(arr) < 2:
            return 0.0
        if n is not None:
            arr = arr[-n:]
        return float(arr.std())

    def z_score(self, stat_name: str) -> float:
        """Z-score of the most recent value vs the rolling distribution."""
        arr = self.get(stat_name)
        if len(arr) < 2:
            return 0.0
        mean = arr[:-1].mean()
        std = arr[:-1].std()
        if std < 1e-10:
            return 0.0
        return float((arr[-1] - mean) / std)

    def percentile(self, stat_name: str, q: float) -> float:
        """Return the q-th percentile of buffered values."""
        arr = self.get(stat_name)
        if len(arr) == 0:
            return 0.0
        return float(np.percentile(arr, q))

    def ema(self, stat_name: str, alpha: float = 0.1) -> float:
        """Exponential moving average of buffered values."""
        arr = self.get(stat_name)
        if len(arr) == 0:
            return 0.0
        result = arr[0]
        for v in arr[1:]:
            result = alpha * v + (1 - alpha) * result
        return float(result)

    def kurtosis(self, stat_name: str) -> float:
        """Excess kurtosis of buffered values."""
        arr = self.get(stat_name)
        if len(arr) < 4:
            return 0.0
        mean = arr.mean()
        var = arr.var()
        if var < 1e-10:
            return 0.0
        m4 = ((arr - mean) ** 4).mean()
        return float(m4 / (var ** 2) - 3)

    @property
    def stat_names(self) -> list[str]:
        return list(self._buffers.keys())

    def __len__(self) -> int:
        return self._count
