"""EmbedGuard on sharded models, on several processes.

The functions named `check_*` run on every rank. pytest does not rewrite their
assertions, so they carry their own messages.
"""
from collections import Counter

from embedguard import EmbedGuard

from tests.sharded import build_sharded, expect, expect_error, look_up, over_ranks, run_ranks


def rows_of_last_step(guard):
    """Count, over all ranks, on how many ranks each (table, row) was looked up."""
    counts = Counter()
    for table in guard.summary():
        steps = guard.get_stats(table).get("accessed_ids")
        if len(steps):
            counts.update((table, int(row)) for row in steps[-1])
    return over_ranks(counts)


def check_lookups_reach_the_guard(rank):
    for sharding in ("table_wise", "row_wise", "data_parallel"):
        model = build_sharded(sharding)
        with EmbedGuard(model) as guard:
            expect(list(guard.summary()), ["t_a", "t_b"], f"{sharding}: watched tables")
            look_up(model, f0=[1, 1, 9], f1=[3]).backward()
            guard.step()
            lookups = sum(guard.get_stats("t_a").get("n_lookups"))
            expect(over_ranks(Counter(t_a=int(lookups))), {"t_a": 8}, f"{sharding}: lookups")
            holders = 2 if sharding == "data_parallel" else 1
            expect(
                rows_of_last_step(guard),
                dict.fromkeys([("t_a", 1), ("t_a", 3), ("t_a", 9), ("t_b", 3)], holders),
                f"{sharding}: rows",
            )

    with EmbedGuard(build_sharded("row_wise"), table_names=["t_b"]) as guard:
        expect(list(guard.summary()), ["t_b"], "one selected table")
    expect_error(ValueError, ["t_missing"], lambda: EmbedGuard(model, table_names=["t_missing"]))


def test_lookups_of_a_sharded_model_reach_the_guard():
    run_ranks(check_lookups_reach_the_guard, 2, 2)


def check_a_refused_model_is_left_untouched(rank):
    model = build_sharded("row_wise")
    collection = model.module[0]
    collection._embedding_bag_configs[1].use_virtual_table = True
    expect_error(ValueError, ["t_b", "virtual"], lambda: EmbedGuard(model))
    hooks = [len(lookup._forward_hooks) for lookup in collection._lookups]
    expect(hooks, [0] * len(hooks), "hooks after a refusal")


def test_a_refused_sharded_model_is_left_untouched():
    run_ranks(check_a_refused_model_is_left_untouched, 2, 2)
