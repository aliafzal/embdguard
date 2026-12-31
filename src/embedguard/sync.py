"""Combine the lookups that each rank of a sharded model recorded."""
import warnings
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup


@dataclass(frozen=True)
class TableTotals:
    """The lookups of one table, summed over all ranks."""

    rows: torch.Tensor  # most looked-up rows, highest count first, ties by row number
    counts: torch.Tensor  # exact counts over all ranks
    n_lookups: int  # exact, all rows
    missed_at_most: int  # no row outside `rows` has a higher count than this


def select_top(
    rows: torch.Tensor, top_k: int, turn: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Choose the `top_k` most looked-up rows, which are the ones a rank passes on.

    Returns the distinct rows in order, their counts, and the positions of the chosen ones.
    `turn` decides between rows that tie. The benchmark calls this too, so that detectors are
    scored on the same selection.
    """
    distinct, counts = rows.long().unique(return_counts=True)
    # Often more than top_k rows tie. A stable sort keeps equal counts in this order.
    order = mix(distinct, turn).argsort()
    order = order[counts[order].argsort(descending=True, stable=True)]
    return distinct, counts, order[:top_k]


@dataclass(frozen=True)
class _LocalCounts:
    rows: torch.Tensor  # distinct, sorted
    counts: torch.Tensor
    top: torch.Tensor  # positions of the most looked-up rows in `rows`

    @classmethod
    def of(cls, rows: torch.Tensor, top_k: int, turn: int) -> "_LocalCounts":
        return cls(*select_top(rows, top_k, turn))

    @property
    def missed_at_most(self) -> int:
        """No row left out of `top` has a higher count than this. 0 if none is left out."""
        return int(self.counts[self.top[-1]]) if len(self.top) < len(self.rows) else 0

    def count(self, rows: torch.Tensor) -> torch.Tensor:
        """Return this rank's counts of `rows`, which are sorted, distinct and on any device."""
        rows = rows.to(self.rows.device)
        result = torch.zeros_like(rows)
        known = torch.isin(rows, self.rows)
        result[known] = self.counts[torch.isin(self.rows, rows)]
        return result


def mix(rows: torch.Tensor, turn: int) -> torch.Tensor:
    """Give each row a number that looks random, changes with `turn`, and is never shared.

    It depends on nothing else, so all ranks put the same rows first. These are the steps of
    the SplitMix64 generator, on signed numbers that wrap around.
    """
    mixed = rows + turn * 0x9E3779B9
    for shift, factor in ((30, -0x40A7B892E31B1A47), (27, -0x6B2FB644ECCEEE15), (31, 1)):
        # The mask clears the copies of the sign bit that >> puts in front. With them, two
        # rows could get the same number.
        mixed = (mixed ^ ((mixed >> shift) & (2 ** (64 - shift) - 1))) * factor
    return mixed


def exchange_device(group: ProcessGroup) -> torch.device:
    """Return a device whose tensors the group can exchange: the CPU if possible."""
    # For example "cpu:gloo,cuda:gloo" or "cuda:nccl"
    types = [entry.split(":")[0] for entry in dist.get_backend_config(group).split(",")]
    return torch.device("cpu" if "cpu" in types else types[0])


def combine(
    local: dict[str, torch.Tensor],
    error: str | None,
    top_k: int,
    group: ProcessGroup,
    device: torch.device,
    turn: int = 0,
) -> dict[str, TableTotals]:
    """Sum the row counts of all ranks in `group`, for the most looked-up rows of each table.

    `local` maps every watched table to the rows this rank looked up, duplicates kept. Every
    rank must call this with the same tables, in the same order, and the same `top_k` and
    `turn`. All of them get the same result.

    When more rows tie than fit in `top_k`, `turn` decides which of them a rank sends. Pass
    another number each time, or the same rows would be left out every time.

    `error` says what went wrong on this rank, if anything did. If any rank has an error,
    every rank raises RuntimeError, so none is left waiting for the others.

    A table's result holds every row that is among the `top_k` of some rank, so it can have
    more than `top_k` rows.
    """
    counted: list[_LocalCounts] = []
    top = torch.full((len(local), 2, top_k), -1, dtype=torch.long)  # rows, then counts
    if error is None:
        try:
            for i, rows in enumerate(local.values()):
                table = _LocalCounts.of(rows, top_k, turn)
                top[i, 0, :len(table.top)] = table.rows[table.top].cpu()
                top[i, 1, :len(table.top)] = table.counts[table.top].cpu()
                counted.append(table)
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
    raise_if_any_failed(error, group, device)

    every_top = gather(top.to(device), group)  # rank, table, rows or counts, position
    candidates = [rows[rows >= 0].unique() for rows in every_top[:, :, 0].unbind(1)]

    # One vector: the counts of each table's candidates, then two numbers per table
    numbers = [[len(rows), table.missed_at_most] for rows, table in zip(local.values(), counted)]
    sums = torch.cat([
        *(table.count(rows).to(device) for rows, table in zip(candidates, counted)),
        torch.tensor(numbers, dtype=torch.long, device=device).flatten(),
    ])
    dist.all_reduce(sums, group=group)
    *counts, numbers = sums.split([*map(len, candidates), 2 * len(local)])

    totals = {}
    for i, table in enumerate(local):
        order = counts[i].argsort(descending=True, stable=True)
        n_lookups, missed_at_most = numbers[2 * i:2 * i + 2].tolist()
        totals[table] = TableTotals(
            candidates[i][order], counts[i][order], n_lookups, missed_at_most
        )
    return totals


def gather(tensor: torch.Tensor, group: ProcessGroup) -> torch.Tensor:
    """Stack the tensors of all ranks, which must have the same shape."""
    parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, tensor, group=group)
    return torch.stack(parts)


def warn_on_rank_zero(message: str, stacklevel: int) -> None:
    """Show a warning on global rank 0 only. All ranks must call this.

    If the user turned warnings into errors, all ranks raise it, because raising on one would
    leave the others waiting for it. Without a process group, every process shows it.
    """
    if not dist.is_initialized() or dist.get_rank() == 0:
        warnings.warn(message, stacklevel=stacklevel + 1)
    else:
        # Hides a warning, but still raises it if it is an error
        with warnings.catch_warnings(record=True):
            warnings.warn(message, stacklevel=stacklevel + 1)


def raise_if_any_failed(error: str | None, group: ProcessGroup, device: torch.device) -> None:
    """Raise RuntimeError on every rank if `error` is not None on any. All must call this."""
    flags = gather(torch.tensor([int(error is not None)], device=device), group)
    failed = [
        str(dist.get_global_rank(group, i))
        for i, flag in enumerate(flags.flatten().tolist())
        if flag
    ]
    if failed:
        message = (
            f"The guard failed on rank{'s' if len(failed) > 1 else ''} {', '.join(failed)}, "
            "so what the ranks recorded could not be combined."
        )
        if error is not None:
            message += f" On this rank: {error}"
        raise RuntimeError(message)
