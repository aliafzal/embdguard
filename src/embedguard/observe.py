"""Observers: record which embedding rows a model looks up while it trains."""
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn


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
    record: LookupRecord
    completed: bool = False


class _LookupQueue:
    """Holds lookups from the forward pass until their gradient arrives.

    Some pipelines look up the next batch before the backward pass of this one, so
    a lookup belongs to the step in which its gradient arrives.
    """

    def __init__(self):
        self._lookups: list[_Lookup] = []  # in the order of the forward passes

    def add(self, record: LookupRecord, output: torch.Tensor) -> None:
        lookup = _Lookup(record)

        def complete(grad):
            lookup.completed = True

        output.register_hook(complete)
        self._lookups.append(lookup)

    def collect(self) -> list[LookupRecord]:
        """Return completed lookups, and drop older ones that never completed."""
        done = [i for i, lookup in enumerate(self._lookups) if lookup.completed]
        if not done:
            return []
        records = [self._lookups[i].record for i in done]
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
                self._queue.add(LookupRecord(table, rows), output)

        return hook
