"""ShardedObserver: global row numbers for every sharding type, on several processes.

The functions named `check_*` run on every rank. pytest does not rewrite their
assertions, so they carry their own messages.
"""
from collections import Counter

import pytest
import torch
import torch.distributed as dist

from embedguard.errors import UnobservableTableError
from embedguard.observe import ShardedObserver

from tests.helpers import examples
from tests.sharded import ROWS, build_sharded, run_ranks


def observe(model, tables=("t_a", "t_b")):
    observer = ShardedObserver(model.module[0], list(tables))
    observer.attach()
    return observer


def batch(f0, f1=()):
    """Two bags per feature: all the feature's rows, then none."""
    return examples().KeyedJaggedTensor(
        keys=["f0", "f1"],
        values=torch.tensor([*f0, *f1], dtype=torch.long),
        lengths=torch.tensor([len(f0), 0, len(f1), 0]),
    )


def look_up(model, f0, f1=()):
    return model(batch(f0, f1)).values().sum()


def over_ranks(counts):
    """Sum a Counter over all ranks."""
    every_rank = [None] * dist.get_world_size()
    dist.all_gather_object(every_rank, counts)
    return sum(every_rank, Counter())


def collected(observer):
    """Count the collected rows over all ranks, as {(table, row): lookups}."""
    return over_ranks(
        Counter((r.table, row) for r in observer.collect() for row in r.rows.tolist())
    )


def expect(actual, expected, what):
    assert actual == expected, f"{what}: got {actual}, expected {expected}"


def expect_error(error_type, words, fn):
    try:
        fn()
    except error_type as error:
        for word in words:
            assert word in str(error), f"{word!r} is not in {str(error)!r}"
    else:
        raise AssertionError(f"{error_type.__name__} was not raised")


def check_rows_match_the_batches(rank):
    shardings = [
        ("table_wise", "dense"),
        ("column_wise", "dense"),
        ("row_wise", "dense"),
        ("row_wise", "fused"),
        ("table_row_wise", None),
        ("data_parallel", None),
        # tables with different sharding types are looked up by different lookups
        ({"t_a": "row_wise", "t_b": "data_parallel"}, "fused"),
    ]
    if dist.get_world_size() == 4:
        shardings.append(("grid", None))
    random = torch.Generator().manual_seed(rank)
    for sharding, kernel in shardings:
        model = build_sharded(sharding, kernel)
        observer = observe(model)
        true = Counter()
        for _ in range(3):
            lengths = torch.randint(0, 4, (10,), generator=random)
            rows = torch.randint(0, ROWS["t_a"], (int(lengths.sum()),), generator=random)
            f1 = rows[int(lengths[:5].sum()):]
            true.update(("t_a", row) for row in rows.tolist())
            true.update(("t_b", row) for row in f1.tolist())
            kjt = examples().KeyedJaggedTensor(keys=["f0", "f1"], values=rows, lengths=lengths)
            model(kjt).values().sum().backward()
        expect(collected(observer), over_ranks(true), f"{sharding}, {kernel}")


@pytest.mark.parametrize("world_size, ranks_per_host", [(2, 2), (4, 2)])
def test_rows_match_the_batches(world_size, ranks_per_host):
    run_ranks(check_rows_match_the_batches, world_size, ranks_per_host)


def check_only_training_lookups_are_recorded(rank):
    # Every rank looks up the same rows, so each row counts twice. Rows 2 and 9 are on
    # different ranks.
    model = build_sharded("row_wise", "fused")
    observer = observe(model)

    model.eval()
    look_up(model, f0=[2, 9]).backward()
    expect(collected(observer), {}, "evaluation mode with gradients on")
    model.train()

    with torch.no_grad():
        look_up(model, f0=[2, 9])
    look_up(model, f0=[3]).backward()
    expect(collected(observer), {("t_a", 3): 2}, "no_grad, then a training step")

    first, second = look_up(model, f0=[2, 9]), look_up(model, f0=[3], f1=[9])
    first.backward()
    expect(collected(observer), {("t_a", 2): 2, ("t_a", 9): 2}, "first of two batches")
    second.backward()
    expect(
        collected(observer),
        {("t_a", 3): 2, ("t_a", 9): 2, ("t_b", 9): 2},
        "second of two batches",
    )

    look_up(model, f0=[2, 9])
    look_up(model, f0=[3]).backward()
    expect(collected(observer), {("t_a", 3): 2}, "a forward pass without a backward pass")
    expect(collected(observer), {}, "nothing since the last call")

    pending = look_up(model, f0=[2, 9])
    observer.detach()
    pending.backward()
    look_up(model, f0=[3]).backward()
    expect(collected(observer), {}, "after detach")


def test_only_training_lookups_are_recorded():
    run_ranks(check_only_training_lookups_are_recorded, 2, 2)


def check_records(rank):
    # Only the selected table is recorded, although the lookup also holds t_a
    model = build_sharded("row_wise")
    observer = observe(model, tables=["t_b"])
    look_up(model, f0=[1], f1=[2, 2, 9]).backward()
    expect(collected(observer), {("t_b", 2): 4, ("t_b", 9): 2}, "one selected table")

    # With one feature per table, in order, a data-parallel lookup reads the batch's own
    # memory, which may be reused. A feature of two tables would make TorchRec copy it.
    model = build_sharded("data_parallel", features={"t_a": ["f0"], "t_b": ["f1"]})
    observer = observe(model)
    observer.attach()  # attaching twice must not count twice
    inputs = []
    model.module[0]._lookups[0].register_forward_hook(
        lambda lookup, args, output: inputs.append(args[0].values())
    )
    kjt = batch([1, 1, 2], [3])
    model(kjt).values().sum().backward()
    kjt.copy_(batch([7, 8, 9], [10]))
    assert inputs[0].tolist() == [7, 8, 9, 10], "the lookup must share the batch's memory"
    expect(
        collected(observer),
        {("t_a", 1): 4, ("t_a", 2): 2, ("t_b", 3): 2},
        "a reused batch",
    )


def test_records_hold_the_selected_table_and_keep_their_rows():
    run_ranks(check_records, 2, 2)


def check_a_hook_error_is_raised_by_collect(rank):
    model = build_sharded("table_wise")
    collection = model.module[0]
    look_up(model, f0=[1]).backward()  # TorchRec sets up the order of the input here
    if rank == 1:  # the rank that holds the tables
        table = collection._lookups[0].grouped_configs[0].embedding_tables[0]
        table.feature_names = table.feature_names[::-1]
    observer = observe(model)
    look_up(model, f0=[1]).backward()  # finishes on both ranks
    if rank == 1:
        for _ in range(2):
            expect_error(RuntimeError, ["features", "f0"], observer.collect)
    else:
        assert observer.collect() == [], "a rank without tables has nothing to record"


def test_a_hook_error_is_raised_by_collect():
    run_ranks(check_a_hook_error_is_raised_by_collect, 2, 2)


def check_refusals(rank):
    def refused(model, words, tables=("t_a", "t_b")):
        expect_error(
            UnobservableTableError, words, lambda: ShardedObserver(model.module[0], list(tables))
        )

    # Only rank 1 holds the tables, and rank 0 must refuse them too
    model = build_sharded("table_wise")
    model.module[0]._embedding_bag_configs[1].use_virtual_table = True
    refused(model, ["t_b", "virtual"])
    ShardedObserver(model.module[0], ["t_a"])  # a table that is not watched does not matter

    for kernel in ("ssd_virtual_table", "dram_virtual_table", "dram_ssd_virtual_table"):
        model = build_sharded("table_wise")
        model.module[0].module_sharding_plan["t_a"].compute_kernel = kernel
        refused(model, ["t_a", "virtual"])

    model = build_sharded("row_wise")
    model.module[0]._lookups[0].grouped_configs[0].embedding_tables[0].local_metadata = None
    refused(model, ["t_a", "metadata"])

    model = build_sharded("row_wise")
    del model.module[0]._lookups[0].grouped_configs
    refused(model, ["t_a", "t_b", "grouped_configs"])


def test_tables_that_cannot_be_observed_are_refused():
    run_ranks(check_refusals, 2, 2)


def check_resharding_is_detected(rank):
    # Only rank 1 holds the tables, and rank 0 must notice too
    model = build_sharded("table_wise")
    collection = model.module[0]
    observer = observe(model)
    look_up(model, f0=[1]).backward()
    expect(collected(observer), {("t_a", 1): 2}, "before resharding")

    # What update_shards does to the lookups. The full call hangs on gloo.
    lookups = collection._lookups
    collection._softcopy_lookups()
    collection._create_lookups()
    assert collection._lookups is lookups, "the list is the same, only its entries change"
    for _ in range(2):
        expect_error(RuntimeError, ["resharded", "new guard"], observer.collect)

    observer.detach()
    assert ShardedObserver(collection, ["t_a"]).collect() == [], "a new observer works"


def test_resharding_is_detected():
    run_ranks(check_resharding_is_detected, 2, 2)
