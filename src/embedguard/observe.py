"""Observers: record which embedding rows a model looks up while it trains."""
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed import ProcessGroup
from torch.nn.parallel import DistributedDataParallel

from embedguard.errors import UnobservableTableError


@dataclass(frozen=True)
class LookupRecord:
    """The rows one lookup read from one table."""

    table: str
    rows: torch.Tensor  # global row numbers, duplicates kept, on the lookup's device


class TableObserver(Protocol):
    """Turns the lookups of one collection into records."""

    tables: list[str]

    def attach(self) -> None: ...

    def collect(self) -> list[LookupRecord]:
        """Return the lookups completed since the last call, oldest first."""
        ...

    def detach(self) -> None: ...


@dataclass
class _Lookup:
    records: list[LookupRecord]
    completed: bool = False


class _LookupQueue:
    """Holds lookups from the forward pass until their gradient arrives.

    Some pipelines look up the next batch before the backward pass of this one, so
    a lookup belongs to the step in which its gradient arrives.
    """

    def __init__(self):
        self._lookups: list[_Lookup] = []  # in the order of the forward passes

    def add(self, records: list[LookupRecord], output: torch.Tensor) -> None:
        """Hold the records of one lookup, whose result is `output`."""
        lookup = _Lookup(records)

        def complete(grad):
            lookup.completed = True

        output.register_hook(complete)
        self._lookups.append(lookup)

    def collect(self) -> list[LookupRecord]:
        """Return completed lookups, and drop older ones that never completed."""
        done = [i for i, lookup in enumerate(self._lookups) if lookup.completed]
        if not done:
            return []
        records = [record for i in done for record in self._lookups[i].records]
        self._lookups = self._lookups[done[-1] + 1:]
        return records

    def clear(self) -> None:
        self._lookups.clear()


class PlainObserver:
    """Records the lookups of an unsharded EmbeddingBagCollection.

    TorchRec calls a table's nn.EmbeddingBag once per feature, and each call is one
    record. A lookup counts only if it trains the table: the collection is in training
    mode, the output requires a gradient, and that gradient arrives.
    """

    def __init__(self, collection: nn.Module, tables: list[str]):
        self.tables = list(tables)
        self._collection = collection
        self._queue = _LookupQueue()
        self._handles: list = []

    def attach(self) -> None:
        if self._handles:
            return
        for table in self.tables:
            bag = self._collection.embedding_bags[table]
            self._handles.append(
                bag.register_forward_hook(self._make_hook(table), with_kwargs=True)
            )

    def collect(self) -> list[LookupRecord]:
        return self._queue.collect()

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._queue.clear()

    def _make_hook(self, table: str):
        def hook(bag, args, kwargs, output):
            if self._collection.training and output.requires_grad:
                rows = args[0] if args else kwargs["input"]
                # Copy them, because the caller may reuse the batch's memory
                rows = rows.detach().clone().flatten()
                self._queue.add([LookupRecord(table, rows)], output)

        return hook


@dataclass(frozen=True)
class _Key:
    """What one key of a sharded lookup's input reads."""

    table: str
    feature: str
    row_offset: int  # add it to a row number of the shard to get the global one
    counted: bool


class ShardedObserver:
    """Records the lookups of a ShardedEmbeddingBagCollection on this rank.

    One lookup reads this rank's shards of several tables, and becomes one record per key
    of its input. Row numbers are global. Each lookup of the model is recorded on one rank,
    except that column-wise shards of the same rows all receive it, so only the shard that
    starts at column 0 is counted. Summing over ranks gives the lookups of all batches.
    The rules for what trains a table are those of PlainObserver.

    A hook never raises, because that would leave the other ranks waiting for this one.
    collect() raises its error instead.
    """

    def __init__(self, collection: nn.Module, tables: list[str]):
        self.tables = list(tables)
        self._collection = collection
        self._refuse_virtual_tables()
        self._lookups = list(collection._lookups)
        self._keys = [self._keys_of(lookup) for lookup in self._lookups]
        self._queue = _LookupQueue()
        self._handles: list = []
        self._error: Exception | None = None

    @property
    def process_group(self) -> ProcessGroup:
        """The ranks that train the model, including all replicas under 2D parallelism."""
        return self._collection._env.process_group

    def attach(self) -> None:
        if self._handles:
            return
        for lookup, keys in zip(self._lookups, self._keys):
            # Hook the DistributedDataParallel wrapper, not the lookup inside it
            self._handles.append(
                lookup.register_forward_hook(self._make_hook(keys), with_kwargs=True)
            )

    def collect(self) -> list[LookupRecord]:
        if self._error is not None:
            raise RuntimeError(
                f"Could not record a lookup of a sharded model: {self._error}"
            ) from self._error
        # Resharding keeps the list but replaces its entries, and the hooks go with the old ones
        current = self._collection._lookups
        if len(current) != len(self._lookups) or any(
            new is not old for new, old in zip(current, self._lookups)
        ):
            raise RuntimeError(
                "TorchRec replaced the lookups of a sharded model, so they are no longer "
                "watched. The model was resharded and needs a new guard."
            )
        return self._queue.collect()

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._queue.clear()

    def _refuse_virtual_tables(self) -> None:
        """Refuse tables whose row numbers are not positions in a table of fixed size.

        Every rank knows the collection's table configs and its sharding plan, so every rank
        refuses. grouped_configs would not do: it is empty on a rank that holds no tables,
        and that rank would go on to wait for the others.
        """
        plan = self._collection.module_sharding_plan
        virtual = {
            config.name
            for config in self._collection._embedding_bag_configs
            if config.use_virtual_table
            or plan[config.name].compute_kernel.endswith("_virtual_table")
        }
        refused = [table for table in self.tables if table in virtual]
        if refused:
            raise UnobservableTableError(
                f"Cannot observe embedding tables: {', '.join(refused)}. "
                "They are virtual tables, which are not supported."
            )

    def _keys_of(self, lookup: nn.Module) -> list[_Key]:
        """List what each key of the lookup's input reads, in the order of the keys."""
        if isinstance(lookup, DistributedDataParallel):
            lookup = lookup.module
        if not hasattr(lookup, "grouped_configs"):
            raise UnobservableTableError(
                f"Cannot observe embedding tables: {', '.join(self.tables)}. The lookup "
                f"{type(lookup).__name__} has no grouped_configs, so its tables are unknown."
            )
        plan = self._collection.module_sharding_plan
        keys = []
        for group in lookup.grouped_configs:
            for table in group.embedding_tables:
                watched = table.name in self.tables
                shard = table.local_metadata
                if shard is not None:
                    row_offset, column_offset = shard.shard_offsets
                elif not watched or plan[table.name].sharding_type == "data_parallel":
                    row_offset, column_offset = 0, 0  # every rank holds the whole table
                else:
                    raise UnobservableTableError(
                        f"Cannot observe embedding table {table.name}: its shard has no "
                        "metadata, so global row numbers are unknown."
                    )
                counted = watched and column_offset == 0
                keys += [
                    _Key(table.name, feature, row_offset, counted)
                    for feature in table.feature_names
                ]
        return keys

    def _make_hook(self, keys: list[_Key]):
        def hook(lookup, args, kwargs, output):
            try:
                if self._collection.training and output.requires_grad:
                    features = args[0] if args else next(iter(kwargs.values()))
                    records = self._records(keys, features)
                    if records:
                        self._queue.add(records, output)
            except Exception as error:
                self._error = self._error or error

        return hook

    @staticmethod
    def _records(keys: list[_Key], features) -> list[LookupRecord]:
        if not any(key.counted for key in keys):
            return []
        expected = [key.feature for key in keys]
        if features.keys() != expected:
            raise ValueError(f"it has the features {features.keys()}, not {expected}")
        ends = features.offset_per_key()
        values = features.values().detach()
        # The addition also copies the rows, because the caller may reuse the batch's memory
        return [
            LookupRecord(key.table, values[ends[i]:ends[i + 1]].long() + key.row_offset)
            for i, key in enumerate(keys)
            if key.counted
        ]


def process_group_of(model: nn.Module, observers: list[TableObserver]) -> ProcessGroup:
    """Return the ranks that train a model with sharded tables.

    Taken from the watched sharded collections, or from any sharded module if only
    unsharded collections are watched.
    """
    groups = [o.process_group for o in observers if isinstance(o, ShardedObserver)]
    if not groups:
        environments = [getattr(module, "_env", None) for module in model.modules()]
        groups = [getattr(env, "process_group", None) for env in environments]
        groups = [group for group in groups if group is not None][:1]
    if not groups:
        raise ValueError("The sharded model has no process group, so its ranks are unknown.")
    if len({tuple(dist.get_process_group_ranks(group)) for group in groups}) > 1:
        raise ValueError(
            "The watched collections are sharded over different ranks. "
            "Watch each of them with its own guard, using table_names."
        )
    return groups[0]
