"""EmbedGuard orchestrator — the main entry point for embedding instrumentation."""
from collections import Counter

import torch
import torch.nn as nn

from embedguard._torchrec import torchrec_import_error
from embedguard.errors import UnobservableTableError
from embedguard.hooks import EBCHooks
from embedguard.observe import LookupRecord, PlainObserver, ShardedObserver, TableObserver
from embedguard.stats import StatAccumulator
from embedguard.log import JSONLLogger


def _collection_types() -> tuple[type, ...]:
    """Return TorchRec's unsharded and sharded collection classes, or () without TorchRec."""
    try:
        from torchrec.distributed.embeddingbag import ShardedEmbeddingBagCollection
        from torchrec.modules.embedding_modules import EmbeddingBagCollection
    except ImportError:
        return ()
    except OSError as error:
        raise torchrec_import_error(error) from error
    return EmbeddingBagCollection, ShardedEmbeddingBagCollection


def _is_sharded(collection: nn.Module) -> bool:
    return isinstance(collection, _collection_types()[1:])


def _find_ebcs(model: nn.Module) -> dict[str, nn.Module]:
    """Find all modules in the model tree that hold tables in `embedding_bags`."""
    types = _collection_types()
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, types)
        or isinstance(getattr(module, "embedding_bags", None), nn.ModuleDict)
    }


def _select_tables(ebcs: dict, table_names: list[str] | None) -> dict[str, list[str]]:
    """Map each collection to its tables to watch, refusing any that cannot be observed."""
    types = _collection_types()
    selected = {}
    unobservable = []
    for ebc_name, ebc in ebcs.items():
        names = [n for n in ebc.embedding_bags if not table_names or n in table_names]
        if not isinstance(ebc, types):
            unobservable += names
        elif not _is_sharded(ebc):
            # Hooks only see lookups that run through an nn.EmbeddingBag
            unobservable += [
                n for n in names if not isinstance(ebc.embedding_bags[n], nn.EmbeddingBag)
            ]
        if names:
            selected[ebc_name] = names

    found = {n for names in selected.values() for n in names}
    missing = [n for n in table_names or [] if n not in found]
    if missing:
        raise ValueError(f"No embedding table named {', '.join(missing)} in the model.")
    if unobservable:
        raise UnobservableTableError(
            f"Cannot observe embedding tables: {', '.join(unobservable)}. "
            "Their module is not a TorchRec EmbeddingBagCollection, plain or sharded, or it "
            "does not look them up through an nn.EmbeddingBag."
        )

    counts = Counter(n for names in selected.values() for n in names)
    duplicates = [n for n, count in counts.items() if count > 1]
    if duplicates:
        raise ValueError(
            f"More than one collection has a table named {', '.join(duplicates)}. "
            "Their statistics would be mixed, so give each table its own name."
        )
    return selected


def _lookup_stats(records: list[LookupRecord]) -> dict[str, dict]:
    """Summarise one step's records per table. Tables without a record are left out."""
    rows_by_table: dict[str, list[torch.Tensor]] = {}
    for record in records:
        rows_by_table.setdefault(record.table, []).append(record.rows)

    stats = {}
    for table, parts in rows_by_table.items():
        rows = torch.cat(parts)
        accessed_ids = rows.unique().tolist()  # sorted
        stats[table] = {
            "n_lookups": rows.numel(),  # duplicates included
            "n_accessed": len(accessed_ids),
            "accessed_ids": accessed_ids,
        }
    return stats


class EmbedGuard:
    """Embedding-level robustness instrumentation for TorchRec models.

    Usage::

        guard = EmbedGuard(model)
        guard.add_detector(AccessFrequencyDetector())

        for batch in dataloader:
            loss = model(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            alerts = guard.step()

        guard.detach()

    On a sharded model, each rank reports only the lookups that its own shards receive.
    The ranks' counts are not combined yet.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        table_names: list[str] | None = None,
        log_path: str | None = None,
        window_size: int = 100,
        check_interval: int = 1,
    ):
        self._model = model
        self._window_size = window_size
        self._check_interval = check_interval
        self._step_count = 0
        self._detectors = []
        self._defenses = []
        self._table_stats: dict[str, StatAccumulator] = {}

        # Find EBCs and attach hooks
        self._hooks_list: list[EBCHooks] = []
        ebcs = _find_ebcs(model)
        if not ebcs:
            raise ValueError(
                "No EmbeddingBagCollection found in model. "
                "EmbedGuard requires a model with TorchRec EBC modules."
            )

        # Check everything before attaching, so a refused model is left untouched
        selected = _select_tables(ebcs, table_names)
        self._observers: list[TableObserver] = [
            (ShardedObserver if _is_sharded(ebcs[name]) else PlainObserver)(ebcs[name], tables)
            for name, tables in selected.items()
        ]
        self._logger = JSONLLogger(log_path) if log_path else None

        for observer in self._observers:
            observer.attach()
        for ebc_name, names in selected.items():
            if not _is_sharded(ebcs[ebc_name]):  # sharded tables get no gradient hooks
                hooks = EBCHooks(ebcs[ebc_name], table_names=names)
                hooks.attach()
                self._hooks_list.append(hooks)
            for tname in names:
                self._table_stats[tname] = StatAccumulator(window_size)

    def add_detector(self, detector) -> "EmbedGuard":
        """Register a detector. Returns self for chaining."""
        self._detectors.append(detector)
        return self

    def add_defense(self, defense) -> "EmbedGuard":
        """Register a defense. Installs hooks and returns self for chaining."""
        defense.apply(self._model)
        self._defenses.append(defense)
        return self

    def step(self) -> list:
        """Call after optimizer.step(). Collects stats, runs detectors.

        Returns list of Alert objects (empty if nothing anomalous).
        """
        self._step_count += 1

        step_stats: dict[str, dict] = {table: {} for table in self._table_stats}
        for observer in self._observers:
            for table, stats in _lookup_stats(observer.collect()).items():
                step_stats[table].update(stats)
        for hooks in self._hooks_list:
            for table, stats in hooks.collect().items():
                step_stats[table].update(stats)
        # Keep every step's lookups until the next scheduled check has run
        checked_last_step = (self._step_count - 1) % self._check_interval == 0
        for table, stats in step_stats.items():
            self._table_stats[table].push(stats, continues=not checked_last_step)

        # Log only what this step measured
        if self._logger:
            snapshot = {
                table: {s: float(v) for s, v in stats.items() if s != "accessed_ids"}
                for table, stats in step_stats.items()
            }
            self._logger.log_stats(self._step_count, snapshot)

        # Run detectors on schedule
        alerts = []
        if self._step_count % self._check_interval == 0:
            for detector in self._detectors:
                new_alerts = detector.check(
                    self._step_count, self._table_stats, self._model
                )
                alerts.extend(new_alerts)

        # Activate defenses for flagged rows
        if alerts and self._defenses:
            for alert in alerts:
                row_id = alert.details.get("row_id", alert.details.get("hottest_row"))
                if row_id is not None:
                    for defense in self._defenses:
                        defense.activate(alert.table, [int(row_id)])

        # Step all defenses (decrement durations, expire)
        for defense in self._defenses:
            defense.step()

        # Log alerts
        if self._logger and alerts:
            for alert in alerts:
                self._logger.log_alert(alert)
            self._logger.flush()

        return alerts

    def run_detector(self, detector) -> list:
        """Run a specific detector immediately (outside normal schedule).

        The built-in access detectors get the lookups since the last scheduled check
        that they have not had yet. Other detectors still get those lookups too.
        """
        return detector.check(self._step_count, self._table_stats, self._model)

    def get_stats(self, table_name: str) -> StatAccumulator:
        """Access raw stat history for a specific embedding table."""
        return self._table_stats[table_name]

    def summary(self) -> dict:
        """Return a summary dict of all collected stats across tables."""
        result = {}
        for tname, acc in self._table_stats.items():
            result[tname] = {
                "steps": len(acc),
                "stats": {
                    s: {
                        "mean": acc.rolling_mean(s),
                        "std": acc.rolling_std(s),
                        "latest": float(acc.get(s)[-1]) if len(acc.get(s)) > 0 else None,
                    }
                    for s in acc.stat_names if s != "accessed_ids"
                },
            }
        return result

    def detach(self) -> None:
        """Remove all hooks from the model."""
        for hooks in self._hooks_list:
            hooks.detach()
        self._hooks_list.clear()
        for observer in self._observers:
            observer.detach()
        self._observers.clear()
        for defense in self._defenses:
            defense.remove()
        self._defenses.clear()
        if self._logger:
            self._logger.close()
            self._logger = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()

    @property
    def step_count(self) -> int:
        return self._step_count
