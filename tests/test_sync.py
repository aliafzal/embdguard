"""Ranks combine their row counts, and all of them see the same result.

The functions named `check_*` run on every rank. pytest does not rewrite their
assertions, so they carry their own messages.
"""
from collections import Counter

import torch
import torch.distributed as dist

from embedguard.observe import ShardedObserver
from embedguard.sync import combine, exchange_device

from tests.sharded import build_sharded, expect, expect_error, look_up, over_ranks, run_ranks

CPU = torch.device("cpu")


def on_every_rank(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def counts_of(totals):
    return dict(zip(totals.rows.tolist(), totals.counts.tolist()))


def check_row_split_across_ranks_is_summed(rank):
    model = build_sharded("data_parallel")
    observer = ShardedObserver(model.module[0], ["t_a", "t_b"])
    observer.attach()
    look_up(model, f0=[7] * (3 + rank) + [rank]).backward()
    records = observer.collect()
    local = {
        table: torch.cat([r.rows for r in records if r.table == table])
        for table in observer.tables
    }
    group = observer.process_group
    totals = combine(local, None, 10, group, exchange_device(group))
    expect(list(totals), ["t_a", "t_b"], "tables")
    # highest count first, and equal counts by row number
    expect(totals["t_a"].rows.tolist(), [7, 0, 1], "rows")
    expect(totals["t_a"].counts.tolist(), [7, 1, 1], "counts")
    expect((totals["t_a"].n_lookups, totals["t_a"].missed_at_most), (9, 0), "t_a")
    expect((counts_of(totals["t_b"]), totals["t_b"].n_lookups), ({}, 0), "a table without lookups")


def test_row_split_across_ranks_is_summed():
    run_ranks(check_row_split_across_ranks_is_summed, 2, 2)


def check_missed_at_most_holds(rank):
    random = torch.Generator().manual_seed(rank)
    top_k = 2
    left_out = 0
    for trial in range(50):
        # Skewed to low rows. Some ranks have few rows or none, and then send all of them.
        n = int(torch.randint(0, 60, (1,), generator=random)) if trial % 3 else 2 * rank
        rows = (torch.rand(n, generator=random) ** 3 * 12).long()
        mine = Counter(rows.tolist())
        true = over_ranks(mine)
        smallest = sorted(mine.values())[-top_k] if len(mine) > top_k else 0

        local = {"t_a": rows, "t_b": rows[:1]}
        totals = combine(local, None, top_k, dist.group.WORLD, CPU)["t_a"]
        found = counts_of(totals)
        expect(found, {row: true[row] for row in found}, "counts are exact")
        order = sorted(found, key=lambda row: (-found[row], row))
        expect(totals.rows.tolist(), order, "order")
        expect(totals.n_lookups, sum(true.values()), "all lookups")
        expect(totals.missed_at_most, sum(on_every_rank(smallest)), "missed_at_most")
        missed = [count for row, count in true.items() if row not in found]
        assert max(missed, default=0) <= totals.missed_at_most, "a missed row has a higher count"
        left_out += len(missed)
    assert left_out, "no row was ever left out, so the bound was not tested"


def test_missed_at_most_holds():
    run_ranks(check_missed_at_most_holds, 2, 2)


def check_error_on_one_rank_raises_on_all(rank):
    def failing(rows, error, group=dist.group.WORLD):
        return lambda: combine({"t_a": rows}, error, 10, group, CPU)

    rows = torch.tensor([1, 2])
    mine = ["it broke"] if rank == 1 else []
    expect_error(RuntimeError, ["rank 1", *mine], failing(rows, "it broke" if rank else None))
    # An empty message is still an error
    expect_error(RuntimeError, ["rank 1"], failing(rows, "" if rank else None))
    expect_error(RuntimeError, ["ranks 0, 1", f"mine {rank}"], failing(rows, f"mine {rank}"))
    # Rows that cannot be counted
    mine = ["NoneType"] if rank == 1 else []
    expect_error(RuntimeError, ["rank 1", *mine], failing(None if rank else rows, None))
    # The error names global ranks, also in a smaller group
    group = dist.new_group([1])
    if rank == 1:
        expect_error(RuntimeError, ["rank 1"], failing(rows, "it broke", group))
    # Nothing was left waiting in the group
    totals = combine({"t_a": rows}, None, 10, dist.group.WORLD, CPU)
    expect(counts_of(totals["t_a"]), {1: 2, 2: 2}, "after the errors")


def test_error_on_one_rank_raises_on_all():
    run_ranks(check_error_on_one_rank_raises_on_all, 2, 2)
