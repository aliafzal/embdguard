"""Ranks combine their row counts, and all of them see the same result.

The functions named `check_*` run on every rank. pytest does not rewrite their
assertions, so they carry their own messages.
"""
import copy
import json
import os
import tempfile
import warnings
from collections import Counter

import torch
import torch.distributed as dist
import torch.nn as nn

from embedguard import Alert, BaseDetector, EmbedGuard
from embedguard.observe import ShardedObserver, process_group_of
from embedguard.sync import combine, exchange_device, mix

from tests.helpers import examples
from tests.sharded import (
    build_sharded, expect, expect_error, look_up, over_ranks, rank_device, run_ranks
)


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
        totals = combine(local, None, top_k, dist.group.WORLD, rank_device())["t_a"]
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
        return lambda: combine({"t_a": rows}, error, 10, group, rank_device())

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
    totals = combine({"t_a": rows}, None, 10, dist.group.WORLD, rank_device())
    expect(counts_of(totals["t_a"]), {1: 2, 2: 2}, "after the errors")


def test_error_on_one_rank_raises_on_all():
    run_ranks(check_error_on_one_rank_raises_on_all, 2, 2)


class TopRowDetector(BaseDetector):
    """Flags the most looked-up row of each table."""

    name = "top_row"

    def check(self, step, table_stats, model):
        alerts = []
        for table, stats in table_stats.items():
            rows = stats.unread("accessed_ids", self)
            counts = stats.unread("row_counts", self)
            if rows:
                count, row = max(zip(counts[-1], rows[-1]))
                details = {"row_id": row, "count": count}
                alerts.append(Alert(step, self.name, "warning", table, "top row", details))
        return alerts


def seen(alerts):
    """What the alerts say, without the time at which each rank created them."""
    return [(a.step, a.detector, a.table, a.details) for a in alerts]


def check_all_ranks_return_the_same_alerts(rank):
    model = build_sharded("table_wise")  # only rank 1 holds the tables
    with EmbedGuard(model, check_interval=2) as guard:
        guard.add_detector(TopRowDetector())
        look_up(model, f0=[5, 5, 9]).backward()
        expect(guard.step(), [], "a step without a check")
        expect(len(guard.get_stats("t_a").get("accessed_ids")), 0, "nothing is combined yet")

        look_up(model, f0=[1 + rank] * 3 + [5], f1=[3]).backward()
        alerts = seen(guard.step())
        # Row 5 of t_a is looked up three times by each rank's two batches
        expected = [
            (2, "top_row", "t_a", {"row_id": 5, "count": 6}),
            (2, "top_row", "t_b", {"row_id": 3, "count": 2}),
        ]
        expect(alerts, expected, "alerts")
        stats = guard.get_stats("t_a")
        expect(list(stats.get("accessed_ids")[-1]), [1, 2, 3, 5, 9], "rows")
        expect(list(stats.get("row_counts")[-1]), [3, 3, 2, 6, 2], "row counts")
        expect(stats.get("n_lookups").tolist(), [16], "n_lookups")
        assert "n_accessed" not in stats.stat_names, "distinct rows cannot be summed over ranks"
        expect(list(guard.summary()["t_a"]["stats"]), ["n_lookups", "missed_at_most"], "summary")

        # A check without lookups, and then lookups that are counted once
        guard.step()
        expect(guard.step(), [], "no lookups since the last check")
        look_up(model, f0=[2]).backward()
        guard.step()
        expect(
            seen(guard.step()), [(6, "top_row", "t_a", {"row_id": 2, "count": 2})], "later alerts"
        )

    # Only the top rows of each rank are exchanged
    with EmbedGuard(model, top_k=1) as guard:
        look_up(model, f0=[5, 5, 9]).backward()
        guard.step()
        expect(list(guard.get_stats("t_a").get("accessed_ids")[-1]), [5], "top_k=1")
        expect(guard.get_stats("t_a").get("n_lookups").tolist(), [6], "all lookups, top_k=1")
    expect_error(ValueError, ["top_k"], lambda: EmbedGuard(model, top_k=0))


def test_all_ranks_return_the_same_alerts():
    run_ranks(check_all_ranks_return_the_same_alerts, 2, 2)


def check_plain_collections_are_summed_too(rank):
    # In a sharded model, each rank looks up its own batch in an unsharded collection
    mixed = nn.ModuleDict(
        {"sharded": build_sharded("row_wise"), "plain": examples().build_ebc(5, 5, 4)}
    )
    kjt = examples().make_kjt(torch.tensor([rank]), torch.tensor([4]))
    for table_names in (None, ["t_user_id", "t_item_id"]):
        with EmbedGuard(mixed, table_names=table_names) as guard:
            mixed["plain"](kjt).values().sum().backward()
            guard.step()
            for table, rows, counts in (("t_user_id", [0, 1], [1, 1]), ("t_item_id", [4], [2])):
                stats = guard.get_stats(table)
                expect(list(stats.get("accessed_ids")[-1]), rows, f"{table}: rows")
                expect(list(stats.get("row_counts")[-1]), counts, f"{table}: counts")
                # Gradient statistics would differ between ranks
                hooks = mixed["plain"].embedding_bags[table]._backward_hooks
                expect(len(hooks), 0, f"{table}: gradient hooks")

    # Counts of collections that are trained by different ranks cannot be summed together
    collections = [mixed["sharded"].module[0], build_sharded("row_wise").module[0]]
    alone = [dist.new_group([r]) for r in range(2)][rank]
    observers = [ShardedObserver(collection, ["t_a"]) for collection in collections]
    process_group_of(mixed, observers)
    collections[1]._env = copy.copy(collections[1]._env)
    collections[1]._env.process_group = alone
    expect_error(ValueError, ["different ranks"], lambda: process_group_of(mixed, observers))


def test_plain_collections_in_a_sharded_model_are_summed_too():
    run_ranks(check_plain_collections_are_summed_too, 2, 2)


def check_guard_raises_on_all_ranks(rank):
    model = build_sharded("table_wise")
    collection = model.module[0]
    look_up(model, f0=[1]).backward()  # TorchRec sets up the order of the input here
    if rank == 1:  # the rank that holds the tables
        table = collection._lookups[0].grouped_configs[0].embedding_tables[0]
        table.feature_names = table.feature_names[::-1]
    mine = ["features"] if rank == 1 else []
    with EmbedGuard(model, check_interval=2) as guard:
        for _ in range(2):  # the guard stays broken, and no rank hangs
            look_up(model, f0=[1]).backward()
            expect(guard.step(), [], "rank 1 waits for the exchange to raise its error")
            look_up(model, f0=[1]).backward()
            expect_error(RuntimeError, ["rank 1", *mine], guard.step)


def test_an_error_in_a_hook_raises_on_all_ranks():
    run_ranks(check_guard_raises_on_all_ranks, 2, 2)


def check_one_rank_writes_the_log(rank):
    paths = [tempfile.mkdtemp() if rank == 0 else None]
    dist.broadcast_object_list(paths)
    path = os.path.join(paths[0], "log.jsonl")
    model = build_sharded("row_wise")
    with EmbedGuard(model, log_path=path, check_interval=2) as guard:
        guard.add_detector(TopRowDetector())
        for _ in range(4):
            look_up(model, f0=[1, 9], f1=[3]).backward()
            guard.step()
    dist.barrier()
    with open(path) as file:
        lines = [json.loads(line) for line in file]
    written = [(line["type"], line["step"], line["table"]) for line in lines]
    expected = [
        (kind, step, table)
        for step in (2, 4)
        for kind in ("stats", "alert")
        for table in ("t_a", "t_b")
    ]
    expect(written, expected, "log lines")
    expect(lines[0]["data"], {"n_lookups": 12, "missed_at_most": 0}, "logged statistics")


def test_one_rank_writes_the_log():
    run_ranks(check_one_rank_writes_the_log, 2, 2)


def check_tied_rows_take_turns(rank):
    # Both ranks see the same 60 rows once, and send 6 of them
    rows = torch.arange(60)
    turns = [
        combine({"t_a": rows}, None, 6, dist.group.WORLD, rank_device(), turn)["t_a"]
        for turn in range(100)
    ]
    seen_rows = Counter(row for totals in turns for row in totals.rows.tolist())
    expect(sorted(seen_rows), rows.tolist(), "rows that were seen at least once")
    for part in (range(30), range(30, 60)):  # half of the 600 places each
        share = sum(seen_rows[row] for row in part)
        assert 240 <= share <= 360, f"rows {part} got {share} of 600 places"
    for totals in turns:
        # The ranks choose the same rows, so the counts of tied rows add up
        expect(totals.counts.tolist(), [2] * 6, "counts")
        expect(totals.rows.tolist(), sorted(totals.rows.tolist()), "order of the result")
        expect(totals.missed_at_most, 2, "missed_at_most")
    # A higher count always goes first
    more = torch.cat([rows, torch.tensor([59])])
    for turn in range(20):
        totals = combine({"t_a": more}, None, 6, dist.group.WORLD, rank_device(), turn)["t_a"]
        expect(int(totals.rows[0]), 59, "the most looked-up row")


def test_tied_rows_take_turns():
    run_ranks(check_tied_rows_take_turns, 2, 2)


def check_guard_tells_when_rows_are_left_out(rank):
    paths = [tempfile.mkdtemp() if rank == 0 else None]
    dist.broadcast_object_list(paths)
    path = os.path.join(paths[0], "log.jsonl")
    model = build_sharded("data_parallel")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with EmbedGuard(model, top_k=3, log_path=path) as guard:
            named = set()
            for step in range(30):
                # In t_b, three rows fit
                look_up(model, f0=[3, 4, 5, 6, 7], f1=[0, 1, 2]).backward()
                guard.step()
                named.update(guard.get_stats("t_a").get("accessed_ids")[-1])
            missed = guard.get_stats("t_a").get("missed_at_most")
            assert (missed > 0).all(), f"t_a left rows out, but missed_at_most is {missed}"
            expect(set(guard.get_stats("t_b").get("missed_at_most")), {0}, "t_b")
            expect(named, set(range(8)), "rows of t_a seen over all checks")
    # One warning in all, and it names only the table that lost rows
    messages = [str(w.message) for w in caught if "top_k" in str(w.message)]
    expect(len(messages), 1 if rank == 0 else 0, "warnings")
    if rank == 0:
        assert "t_a" in messages[0] and "t_b" not in messages[0], messages[0]
    dist.barrier()
    with open(path) as file:
        logged = {}
        for line in map(json.loads, file):
            logged.setdefault(line["table"], set()).add(line["data"]["missed_at_most"] > 0)
    expect(logged, {"t_a": {True}, "t_b": {False}}, "logged missed_at_most above 0")


def test_the_guard_tells_when_rows_are_left_out():
    run_ranks(check_guard_tells_when_rows_are_left_out, 2, 2)


def test_mix_follows_splitmix64():
    # The generator's published steps, on unsigned numbers of 64 bits
    def expected(row, turn):
        x = (row + turn * 0x9E3779B9) % 2**64
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 % 2**64
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB % 2**64
        return x ^ (x >> 31)

    rows = [0, 1, 2, 999, 2**40, *range(5000, 5100)]
    for turn in (0, 1, 1_000_000):
        mixed = [number % 2**64 for number in mix(torch.tensor(rows), turn).tolist()]
        assert mixed == [expected(row, turn) for row in rows]


def check_warning_as_error_raises_on_all_ranks(rank):
    model = build_sharded("data_parallel")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*top_k")
        with EmbedGuard(model, top_k=1) as guard:
            look_up(model, f0=[1, 2]).backward()
            expect_error(UserWarning, ["t_a", "top_k"], guard.step)


def test_a_warning_turned_into_an_error_raises_on_all_ranks():
    run_ranks(check_warning_as_error_raises_on_all_ranks, 2, 2)
