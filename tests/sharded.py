"""Helpers for tests on sharded models: several processes on this machine, over gloo."""
import os
import sys
import tempfile
import time
from collections import Counter

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.helpers import examples

ROWS = {"t_a": 11, "t_b": 13}  # not divisible by the number of ranks, on purpose
TIME_LIMIT = 90  # seconds


def run_ranks(fn, world_size, ranks_per_host):
    """Call fn(rank) in `world_size` new processes, acting as hosts of `ranks_per_host` each.

    Fails the test if a rank fails, or if the ranks are not done within TIME_LIMIT.
    `fn` must be a module-level function, because the new processes import it.
    """
    examples()  # skips the test if TorchRec does not load
    with tempfile.TemporaryDirectory() as folder:
        deadline = time.monotonic() + TIME_LIMIT
        ranks = mp.spawn(
            _run_rank,
            args=(fn, world_size, ranks_per_host, os.path.join(folder, "store")),
            nprocs=world_size,
            join=False,
        )
        try:
            # join() stops the other ranks and raises as soon as one of them fails
            while not ranks.join(timeout=max(deadline - time.monotonic(), 0)):
                if time.monotonic() >= deadline:
                    pytest.fail(f"The ranks were not done after {TIME_LIMIT} seconds.")
        finally:
            for process in ranks.processes:
                if process.is_alive():
                    process.kill()
                process.join()


def _run_rank(rank, fn, world_size, ranks_per_host, store):
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_RANK=str(rank % ranks_per_host),
        LOCAL_WORLD_SIZE=str(ranks_per_host),
    )
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size
    )
    fn(rank)
    dist.destroy_process_group()
    # Leave without shutting Python down. A gloo thread may still be freeing a tensor, and
    # when it then asks for Python's lock, the process aborts although the test passed.
    # A failed rank does not get here.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def build_sharded(sharding, kernel="dense", features=None, feature_processed=False):
    """Return a sharded model, whose collection is `model.module[0]`.

    Table `t_a` has the features f0 and f1, and `t_b` has f1, unless `features` gives
    a dict with a list per table. `sharding` is the name of a
    sharding type, or a dict with one name per table. `kernel` applies to table-wise,
    column-wise and row-wise tables. TorchRec picks the kernel of the others.
    With `feature_processed`, `model.module[0]` wraps the collection and weights its rows.
    """
    from torchrec.distributed import sharding_plan as sp
    from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
    from torchrec.distributed.fp_embeddingbag import FeatureProcessedEmbeddingBagCollectionSharder
    from torchrec.distributed.model_parallel import DistributedModelParallel
    from torchrec.distributed.types import ShardingEnv, ShardingPlan
    from torchrec.modules.feature_processor_ import PositionWeightedModule
    from torchrec.modules.fp_embedding_modules import FeatureProcessedEmbeddingBagCollection

    ex = examples()
    world_size = dist.get_world_size()
    ranks_per_host = int(os.environ["LOCAL_WORLD_SIZE"])
    hosts = world_size // ranks_per_host
    generators = {
        "table_wise": lambda: sp.table_wise(rank=world_size - 1, compute_kernel=kernel),
        "column_wise": lambda: sp.column_wise(ranks=[0, 1], compute_kernel=kernel),
        "row_wise": lambda: sp.row_wise(compute_kernel=kernel),
        "table_row_wise": lambda: sp.table_row_wise(host_index=hosts - 1),
        "data_parallel": sp.data_parallel,
        # needs two hosts, because TorchRec cannot split a table by column within one
        "grid": lambda: sp.grid_shard(host_indexes=list(range(hosts))),
    }
    if isinstance(sharding, str):
        sharding = dict.fromkeys(ROWS, sharding)

    features = features or {"t_a": ["f0", "f1"], "t_b": ["f1"]}
    collection = ex.EmbeddingBagCollection(
        tables=[
            ex.EmbeddingBagConfig(
                name=table, num_embeddings=rows, embedding_dim=256, feature_names=features[table]
            )
            for table, rows in ROWS.items()
        ],
        device=torch.device("meta"),
        is_weighted=feature_processed,
    )
    sharder = EmbeddingBagCollectionSharder(fused_params={"learning_rate": 0.1})
    if feature_processed:
        processors = {name: PositionWeightedModule(max_feature_length=9) for name in ("f0", "f1")}
        collection = FeatureProcessedEmbeddingBagCollection(collection, processors)
        sharder = FeatureProcessedEmbeddingBagCollectionSharder(sharder)
    plan = sp.construct_module_sharding_plan(
        collection,
        {table: generators[name]() for table, name in sharding.items()},
        sharder=sharder,
        local_size=ranks_per_host,
        world_size=world_size,
        device_type="cpu",
    )
    return DistributedModelParallel(
        torch.nn.Sequential(collection),
        env=ShardingEnv.from_process_group(dist.group.WORLD),
        device=torch.device("cpu"),
        plan=ShardingPlan({"0": plan}),
        sharders=[sharder],
    )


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
