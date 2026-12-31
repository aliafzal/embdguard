"""Count how many of each item's users are new accounts, over all ranks.

Each pair of user and item goes to the rank that owns the user, which knows when that user was
first seen. Counts per item then go to the rank that owns the item, which scores it. The guard
and the benchmark both use this code.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from embedguard.sync import exchange_device, gather, mix, raise_if_any_failed

WINDOW_PAIRS = 49_152
AGE = 14  # windows
FLOOR = 0.05  # the fewest new accounts expected of an item

_NEVER = torch.iinfo(torch.int32).max


@dataclass(frozen=True)
class ItemScores:
    """The suspicious items of one closed window, the same on every rank.

    An item that is missing scored 0, or was not among the `keep` highest.
    """

    index: int  # 0 for the first window
    rows: torch.Tensor  # highest score first, ties by row number
    scores: torch.Tensor
    users: torch.Tensor  # distinct users of each row
    young: torch.Tensor  # of those, first seen in this window or the `age` - 1 before
    n_pairs: int  # recorded in the window, duplicates included


def surprise(count: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Minus the log Poisson probability of `count`, or 0 where it is not above `expected`.

    This is the formula of the benchmark's `Surge`.
    """
    expected = expected.double()
    value = expected - count * expected.log() + torch.lgamma(count.double() + 1)
    return torch.where(count > expected, value, 0.0)


class NewAccounts:
    """Scores items by how many of their users are new, in windows of `window_pairs` pairs.

    A user is young in the window in which they are first seen and in the `age` - 1 windows
    after it. An item's score is the surprise of its young users against the share of young
    users over all items. Accounts that were first used `age` windows before an attack, or
    earlier, are not young in it, so they are not seen.

    The window in which each user was first seen is kept in `slots` entries of 4 bytes on every
    rank. Users who share an entry share the earlier window, so a collision can hide a new
    account but never invent one. Have at least eight slots per user that a rank owns, which is
    about the number of users divided by the number of ranks. Which users share an entry depends
    on the number of ranks. Apart from that, the counts do not.

    With a `group`, all its ranks must create this with the same settings and call `add`
    together. Without one, this process counts alone.
    """

    def __init__(
        self,
        window_pairs: int = WINDOW_PAIRS,
        age: int = AGE,
        slots: int = 2**22,
        keep: int = 1_000,
        group: ProcessGroup | None = None,
    ):
        settings = {"window_pairs": window_pairs, "age": age, "slots": slots, "keep": keep}
        for name, value in settings.items():
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        self._window_pairs = window_pairs
        self._age = age
        self._keep = keep
        self._group = group
        self._n_ranks = 1 if group is None else dist.get_world_size(group)
        self._device = torch.device("cpu") if group is None else exchange_device(group)
        self._first = torch.full((slots,), _NEVER, dtype=torch.int32, device=self._device)
        self._n_closed = 0
        # Of the open window: the pairs of the users this rank owns, and all ranks' number
        self._pairs: list[torch.Tensor] = []
        self._n_pairs = 0

    @property
    def warm(self) -> bool:
        """Whether at least `age` windows are closed. Before that, every user looks new."""
        return self._n_closed >= self._age

    def add(
        self, users: torch.Tensor, rows: torch.Tensor, error: str | None = None
    ) -> ItemScores | None:
        """Count one user and one row per pair. Every rank must call this, if only with no pairs.

        Returns None while the window is open. The first call after which it holds at least
        `window_pairs` pairs over all ranks closes it, and all pairs of that call belong to it.

        `error` says what went wrong on this rank, if anything did. If any rank has an error or
        passes bad pairs, every rank raises and no pairs of this call are counted. A rank with
        bad pairs raises ValueError, and the others RuntimeError. If closing the window fails,
        every rank raises too, but the pairs are kept, and the next call closes it.
        """
        with self._raising_on_all_ranks(error):
            if error is None:
                pairs = checked_pairs(users, rows, self._device)
                owner = mix(pairs[:, 0], 0) % self._n_ranks
        self._pairs.append(self._send(pairs, owner))
        self._n_pairs += int(self._sum(torch.tensor([len(pairs)], device=self._device)))
        return self._close() if self._n_pairs >= self._window_pairs else None

    def _close(self) -> ItemScores:
        with self._raising_on_all_ranks():
            counts = self._count_users()
            owner = mix(counts[:, 0], 1) % self._n_ranks
        counts = self._send(counts, owner)
        rows, place = counts[:, 0].unique(return_inverse=True)
        # Users and young users per row, from all owners of users
        numbers = counts.new_zeros(len(rows), 2).index_add_(0, place, counts[:, 1:])
        n_users, n_young = self._sum(numbers.sum(0)).tolist()

        def best(rows, numbers):  # `rows` in ascending order
            users, young = numbers.unbind(1)
            scores = surprise(young, (users.double() * n_young / n_users).clamp(min=FLOOR))
            order = scores.argsort(descending=True, stable=True)[:self._keep]
            order = order[scores[order] > 0]
            return rows[order], scores[order], users[order], young[order]

        found = best(rows, numbers)
        if self._n_ranks > 1:
            mine = numbers.new_full((self._keep, 3), -1)
            mine[:len(found[0])] = torch.stack([found[0], found[2], found[3]], 1)
            every = gather(mine, self._group).flatten(0, 1)
            every = every[every[:, 0] >= 0]
            every = every[every[:, 0].argsort()]  # each row has one owner, so none is there twice
            found = best(every[:, 0], every[:, 1:])
        result = ItemScores(self._n_closed, *found, self._n_pairs)
        self._pairs, self._n_pairs = [], 0
        self._n_closed += 1
        return result

    def _count_users(self) -> torch.Tensor:
        """Return (row, distinct users, young users) of the window, for the users owned here."""
        users, rows = torch.cat(self._pairs).unbind(1)
        users, user = users.unique(return_inverse=True)
        rows, row = rows.unique(return_inverse=True)
        n = max(len(users), 1)
        distinct = (row * n + user).unique()  # small numbers, so this cannot overflow
        row, user = distinct // n, distinct % n

        slot = mix(users, 1) % len(self._first)
        first = self._first[slot].clamp(max=self._n_closed)  # now, if never seen before
        young = first > self._n_closed - self._age
        self._first[slot] = first
        return torch.stack([
            rows,
            row.bincount(minlength=len(rows)),
            row[young[user]].bincount(minlength=len(rows)),
        ], 1)

    def _send(self, values: torch.Tensor, owner: torch.Tensor) -> torch.Tensor:
        """Send each line of `values` to the rank `owner` names, and return those for this rank."""
        if self._n_ranks == 1:
            return values
        n_out = owner.bincount(minlength=self._n_ranks)
        n_in = torch.empty_like(n_out)
        dist.all_to_all_single(n_in, n_out, group=self._group)
        received = values.new_empty(int(n_in.sum()), values.shape[1])
        dist.all_to_all_single(
            received, values[owner.argsort()], n_in.tolist(), n_out.tolist(), group=self._group
        )
        return received

    def _sum(self, numbers: torch.Tensor) -> torch.Tensor:
        if self._n_ranks > 1:
            dist.all_reduce(numbers, group=self._group)
        return numbers

    @contextmanager
    def _raising_on_all_ranks(self, error: str | None = None):
        """If the block or `error` fails on any rank, raise on all, so that none is left waiting."""
        failure = None
        try:
            yield
        except Exception as raised:
            failure = raised
            error = f"{type(raised).__name__}: {raised}"
        try:
            if self._n_ranks > 1:
                raise_if_any_failed(error, self._group, self._device)
            elif error is not None:
                raise RuntimeError(f"The pairs could not be counted. {error}")
        except RuntimeError:
            if failure is not None:
                raise failure from None
            raise


def checked_pairs(users: torch.Tensor, rows: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return a copy with one line (user, row) per pair, or raise ValueError."""
    if users.dim() != 1 or rows.dim() != 1:
        raise ValueError(
            f"users and rows must have one dimension, got {users.dim()} and {rows.dim()}"
        )
    if len(users) != len(rows):
        raise ValueError(
            f"users and rows must have the same length, got {len(users)} and {len(rows)}"
        )
    if len(users):  # an empty tensor is floating point unless told otherwise
        for name, values in (("users", users), ("rows", rows)):
            if values.is_floating_point() or values.is_complex() or values.dtype == torch.bool:
                raise ValueError(f"{name} must be integers, got {values.dtype}")
    pairs = torch.stack([users.to(device).long(), rows.to(device).long()], 1)
    if len(pairs):
        for name, lowest in zip(("users", "rows"), pairs.amin(0).tolist()):
            if lowest < 0:
                raise ValueError(f"{name} must not be negative, got {lowest}")
    return pairs
