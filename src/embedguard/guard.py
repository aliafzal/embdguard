"""EmbedGuard orchestrator — the main entry point for embedding instrumentation."""
import warnings
from collections import Counter

import torch
import torch.distributed as dist
import torch.nn as nn

from embedguard._torchrec import torchrec_import_error
from embedguard.detectors import BaseDetector
from embedguard.errors import UnobservableTableError
from embedguard.hooks import EBCHooks
from embedguard.observe import (
    LookupRecord, PlainObserver, ShardedObserver, TableObserver, process_group_of
)
from embedguard.stats import StatAccumulator
from embedguard.sync import TableTotals, combine, exchange_device
from embedguard.log import JSONLLogger

# Statistics that are lists with one entry per row, not one number per step
_ROW_STATS = ("accessed_ids", "row_counts")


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


def _has_sharded_tables(model: nn.Module) -> bool:
    if not _collection_types():
        return False
    from torchrec.distributed.types import ShardedModule

    return any(isinstance(module, ShardedModule) for module in model.modules())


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


def _renumbering_class(module: nn.Module) -> type | None:
    """Return the TorchRec class that may make this module replace IDs, or None.

    TorchRec's managed collision and ITEP modules replace the IDs before the collection
    they contain looks them up. Only wrappers known to keep the IDs are accepted, so one
    that is not known here is refused. A user's subclass is judged by what it inherits.
    """
    from torchrec.distributed.fp_embeddingbag import (
        ShardedFeatureProcessedEmbeddingBagCollection,
    )
    from torchrec.distributed.model_parallel import DistributedModelParallel
    from torchrec.modules.fp_embedding_modules import FeatureProcessedEmbeddingBagCollection

    keeps_ids = (
        DistributedModelParallel,
        FeatureProcessedEmbeddingBagCollection,
        ShardedFeatureProcessedEmbeddingBagCollection,
    )
    classes = [c for c in type(module).__mro__ if issubclass(c, nn.Module)]
    accepted = tuple(
        c for c in classes if c in keeps_ids or c.__module__.startswith("torchrec.models.")
    )
    for cls in classes:
        # What an accepted class inherits is accepted with it
        related = issubclass(cls, accepted) or any(issubclass(a, cls) for a in accepted)
        if cls.__module__.startswith("torchrec.") and not related:
            return cls
    return None


def _refuse_renumbered_tables(model: nn.Module, ebcs: dict, selected: dict) -> None:
    """Refuse selected tables whose IDs a module around their collection may replace.

    The guard would name the wrong rows.
    """
    for path, module in model.named_modules():
        cls = _renumbering_class(module)
        if cls is None:
            continue
        inside = set(module.modules()) - {module}
        tables = [n for name, names in selected.items() if ebcs[name] in inside for n in names]
        if tables:
            kind = type(module).__name__
            if cls is not type(module):
                kind += f", a {cls.__name__}"
            raise UnobservableTableError(
                f"Cannot observe embedding tables: {', '.join(tables)}. They are inside "
                f"{path or 'the model'} ({kind}), a TorchRec module that may replace IDs "
                "before the lookup, so the guard could name the wrong rows."
            )


def _refuse_unwatched_tables(model: nn.Module, ebcs: dict) -> None:
    """Refuse a model that holds embedding tables outside the watched collections."""
    from torchrec.distributed.types import ShardedModule
    from torchrec.modules.embedding_modules import (
        EmbeddingBagCollectionInterface,
        EmbeddingCollectionInterface,
    )

    collections = set(ebcs.values())
    watched = {module for collection in collections for module in collection.modules()}
    kinds = (
        EmbeddingBagCollectionInterface,
        EmbeddingCollectionInterface,
        ShardedModule,
        nn.EmbeddingBag,
    )
    unwatched = [
        f"{path or 'the model'} ({type(module).__name__})"
        for path, module in model.named_modules()
        if isinstance(module, kinds)
        and module not in watched
        # A sharded wrapper of a watched collection is left to _refuse_renumbered_tables
        and not (isinstance(module, ShardedModule) and collections & set(module.modules()))
    ]
    if unwatched:
        raise UnobservableTableError(
            "The model holds embedding tables that would not be watched: "
            f"{', '.join(unwatched)}. "
            "To watch only some tables, name them in table_names."
        )


def _rows_by_table(records: list[LookupRecord]) -> dict[str, torch.Tensor]:
    """Join the rows of each table. Tables without a record are left out."""
    parts: dict[str, list[torch.Tensor]] = {}
    for record in records:
        parts.setdefault(record.table, []).append(record.rows)
    return {table: torch.cat(rows) for table, rows in parts.items()}


def _lookup_stats(records: list[LookupRecord]) -> dict[str, dict]:
    """Summarise one step's records per table. Tables without a record are left out."""
    stats = {}
    for table, rows in _rows_by_table(records).items():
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

    The guard watches the tables in EmbeddingBagCollection modules, plain or sharded, and
    refuses a model whose other embedding modules it would miss, unless ``table_names`` says
    which tables to watch. Plain nn.Embedding layers are neither watched nor reported,
    because models also use them for other things, such as positions.

    On a sharded model, create the guard on every rank, with the same arguments. Every
    ``check_interval``-th step, the ranks combine their lookups since the last check, and all
    of them get the same alerts. Each rank sends the ``top_k`` rows of each table that it saw
    most often, and rows that tie for the last places take turns from check to check. A row
    outside the top rows of every rank is not reported at that check, although ``n_lookups``
    includes it. The statistic ``missed_at_most`` says how many lookups such a row can have
    had, and is 0 if no row was left out. The first time a table loses rows, global rank 0
    warns. Raise ``top_k`` to leave out fewer.

    Statistics are kept per check instead of per step. AccessFrequencyDetector and
    TemporalAccessDetector note only which rows each entry holds, not ``row_counts``, so on
    a sharded model they get weaker as ``check_interval`` grows: over a long interval, most
    rows appear in every check. Keep it at 1 for them.

    Only global rank 0 writes to ``log_path``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        table_names: list[str] | None = None,
        log_path: str | None = None,
        window_size: int = 100,
        check_interval: int = 1,
        top_k: int = 1000,
    ):
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, not {top_k}.")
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
        _refuse_renumbered_tables(model, ebcs, selected)
        if not table_names:
            _refuse_unwatched_tables(model, ebcs)
        self._observers: list[TableObserver] = [
            (ShardedObserver if _is_sharded(ebcs[name]) else PlainObserver)(ebcs[name], tables)
            for name, tables in selected.items()
        ]
        self._sharded = _has_sharded_tables(model)
        if self._sharded:
            self._top_k = top_k
            self._group = process_group_of(model, self._observers)
            self._records: list[LookupRecord] = []  # since the last exchange
            self._error: str | None = None  # why this rank can no longer record lookups
            self._warned: set[str] = set()  # tables whose left-out rows were reported
        writes_log = log_path and (not self._sharded or dist.get_rank() == 0)
        self._logger = JSONLLogger(log_path) if writes_log else None

        for observer in self._observers:
            observer.attach()
        for ebc_name, names in selected.items():
            # On a sharded model, gradient statistics are not collected, also not those of an
            # unsharded collection in it, because they would differ between ranks
            if not self._sharded:
                hooks = EBCHooks(ebcs[ebc_name], table_names=names)
                hooks.attach()
                self._hooks_list.append(hooks)
            for tname in names:
                self._table_stats[tname] = StatAccumulator(window_size)

    def add_detector(self, detector) -> "EmbedGuard":
        """Register a detector. Returns self for chaining.

        On a sharded model, raises ValueError for a detector that needs weights or gradients.
        """
        self._check_needs(detector)
        self._detectors.append(detector)
        return self

    def add_defense(self, defense) -> "EmbedGuard":
        """Register a defense. Installs hooks and returns self for chaining.

        On a sharded model, always raises ValueError.
        """
        if self._sharded:
            raise ValueError(
                f"The defense {defense.name} does not work on a sharded model, where the "
                "gradient hooks that defenses use never run."
            )
        defense.apply(self._model)
        self._defenses.append(defense)
        return self

    def _check_needs(self, detector) -> None:
        missing = sorted(getattr(detector, "needs", BaseDetector.needs) - {"rows"})
        if self._sharded and missing:
            raise ValueError(
                f"The detector {detector.name} needs {' and '.join(missing)}, which the guard "
                "cannot read on a sharded model."
            )

    def step(self) -> list:
        """Call after optimizer.step(). Collects stats, runs detectors.

        Returns list of Alert objects (empty if nothing anomalous).

        On a sharded model, every rank must call this the same number of times. The ranks
        wait for each other at every ``check_interval``-th call. If one of them could not
        record its lookups, that call raises RuntimeError on all of them.
        """
        self._step_count += 1
        checks_now = self._step_count % self._check_interval == 0

        if self._sharded:
            self._keep_records()
            if not checks_now:
                return []
            step_stats = self._exchange()
        else:
            step_stats = self._local_stats()
        # Keep every step's lookups until the next scheduled check has run
        checked_last_step = self._sharded or (self._step_count - 1) % self._check_interval == 0
        for table, stats in step_stats.items():
            self._table_stats[table].push(stats, continues=not checked_last_step)

        # Log only what this step measured
        if self._logger:
            snapshot = {
                table: {s: float(v) for s, v in stats.items() if s not in _ROW_STATS}
                for table, stats in step_stats.items()
            }
            self._logger.log_stats(self._step_count, snapshot)

        # Run detectors on schedule
        alerts = []
        if checks_now:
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

    def _local_stats(self) -> dict[str, dict]:
        """Summarise what this process looked up in one step."""
        step_stats: dict[str, dict] = {table: {} for table in self._table_stats}
        for observer in self._observers:
            for table, stats in _lookup_stats(observer.collect()).items():
                step_stats[table].update(stats)
        for hooks in self._hooks_list:
            for table, stats in hooks.collect().items():
                step_stats[table].update(stats)
        return step_stats

    def _keep_records(self) -> None:
        """Hold this step's lookups, or the error, until the next exchange.

        Raising here would leave the other ranks waiting for this one.
        """
        try:
            for observer in self._observers:
                self._records += observer.collect()
        except Exception as error:
            self._error = self._error or str(error) or repr(error)

    def _exchange(self) -> dict[str, dict]:
        """Combine the lookups of all ranks since the last exchange."""
        rows = {table: torch.empty(0, dtype=torch.long) for table in self._table_stats}
        try:
            rows.update(_rows_by_table(self._records))
        except Exception as error:  # such as too little memory
            self._error = self._error or str(error) or repr(error)
        self._records = []
        device = exchange_device(self._group)
        totals = combine(
            rows, self._error, self._top_k, self._group, device, turn=self._step_count
        )
        self._warn_about_missed_rows(totals)
        stats = {}
        for table, total in totals.items():
            stats[table] = {}
            if total.n_lookups:
                by_row = total.rows.argsort()
                stats[table] = {
                    "n_lookups": total.n_lookups,
                    "missed_at_most": total.missed_at_most,
                    "accessed_ids": total.rows[by_row].tolist(),
                    "row_counts": total.counts[by_row].tolist(),
                }
        return stats

    def _warn_about_missed_rows(self, totals: dict[str, TableTotals]) -> None:
        """Warn once per table that detectors do not see all of its rows.

        Only global rank 0 shows the warning. If the user turned warnings into errors, all
        ranks raise it, because raising on one would leave the others waiting for it.
        """
        missed = {
            table: total.missed_at_most
            for table, total in totals.items()
            if total.missed_at_most and table not in self._warned
        }
        self._warned.update(missed)
        if not missed:
            return
        tables = ", ".join(f"{table} (up to {n} lookups)" for table, n in missed.items())
        message = (
            f"More rows were looked up than top_k={self._top_k} lets each rank report, so "
            f"detectors did not see all rows of: {tables}. No alert does not mean that the "
            "rows left out are normal. Raise top_k to see more rows. The statistic "
            "missed_at_most keeps track of this at every check."
        )
        if dist.get_rank() == 0:
            warnings.warn(message, stacklevel=4)
        else:
            # Hides a warning, but still raises it if it is an error
            with warnings.catch_warnings(record=True):
                warnings.warn(message, stacklevel=4)

    def run_detector(self, detector) -> list:
        """Run a specific detector immediately (outside normal schedule).

        The built-in access detectors get the lookups since the last scheduled check
        that they have not had yet. Other detectors still get those lookups too.
        On a sharded model, lookups after the last check are not available yet.
        Refuses the same detectors as ``add_detector``.
        """
        self._check_needs(detector)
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
                    for s in acc.stat_names if s not in _ROW_STATS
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
