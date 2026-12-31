"""Helpers for tests on sharded models: several processes on this machine.

They run on the CPU over gloo. With EMBEDGUARD_TEST_DEVICE=cuda, each rank has a GPU of its
own and they use NCCL.
"""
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


def _check_device(device, source):
    if device not in ("cpu", "cuda"):
        raise ValueError(f"{source} is {device!r}, but must be 'cpu' or 'cuda'")


DEVICE = os.environ.get("EMBEDGUARD_TEST_DEVICE", "cpu")
_check_device(DEVICE, "EMBEDGUARD_TEST_DEVICE")
# Seconds. Every process has to start CUDA, which takes longer. How much longer is a guess.
TIME_LIMIT = 300 if DEVICE == "cuda" else 90


def rank_device() -> torch.device:
    """The device of this rank: the CPU, or the GPU with the number of its rank."""
    # Not LOCAL_RANK, which starts again on each "host", while all of them share this machine
    if DEVICE == "cuda":
        return torch.device("cuda", int(os.environ["RANK"]))
    return torch.device("cpu")


def near(value):
    """What a number, or a dict of numbers, computed on the CPU must equal on this rank's device.

    On the CPU that is the value itself. A GPU may round logarithms differently.
    """
    return pytest.approx(value, rel=1e-9) if DEVICE == "cuda" else value


def run_ranks(fn, world_size, ranks_per_host, device=None):
    """Call fn(rank) in `world_size` new processes, acting as hosts of `ranks_per_host` each.

    Fails the test if a rank fails, or if the ranks are not done within TIME_LIMIT.
    `fn` must be a module-level function, because the new processes import it.
    `device` is "cpu" or "cuda", and DEVICE if it is None.

    With "cuda", the test fails if there are fewer than two GPUs or TorchRec does not load,
    so that a check that could not run never looks like one that passed. It is skipped if it
    needs more ranks than there are GPUs, or acts as more than one host.
    """
    device = DEVICE if device is None else device
    _check_device(device, "device")
    if device == "cuda":
        _require_gpus(world_size, ranks_per_host)
    else:
        examples()  # skips the test if TorchRec does not load
    with tempfile.TemporaryDirectory() as folder:
        deadline = time.monotonic() + TIME_LIMIT
        ranks = mp.spawn(
            _run_rank,
            args=(fn, world_size, ranks_per_host, os.path.join(folder, "store"), device),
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


def _require_gpus(world_size, ranks_per_host):
    n_gpus = torch.cuda.device_count()
    if n_gpus < 2:
        pytest.fail(f"The tests should run on GPUs and need two, but this machine has {n_gpus}.")
    try:
        examples()
    except pytest.skip.Exception as skipped:
        pytest.fail(f"The tests should run on GPUs, but TorchRec does not load: {skipped}")
    if n_gpus < world_size:
        # NCCL is not expected to allow two ranks on one GPU
        pytest.skip(f"needs a GPU for each of its {world_size} ranks, and there are {n_gpus} GPUs")
    if ranks_per_host < world_size:
        # TorchRec numbers the GPUs of each host from 0, but these "hosts" share one machine,
        # where rank_device() numbers them by rank. The sharding plan would name other GPUs.
        hosts = world_size // ranks_per_host
        pytest.skip(f"acts as {hosts} hosts, which on GPUs needs a machine for each")


def _join_group(rank, world_size, ranks_per_host, store, device):
    """Make this process rank `rank`, on `device`."""
    global DEVICE
    DEVICE = device
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_RANK=str(rank % ranks_per_host),
        LOCAL_WORLD_SIZE=str(ranks_per_host),
    )
    if device == "cuda":
        torch.cuda.set_device(rank_device())
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=f"file://{store}", rank=rank, world_size=world_size,
    )


def _run_rank(rank, fn, world_size, ranks_per_host, store, device):
    torch.set_num_threads(1)
    _join_group(rank, world_size, ranks_per_host, store, device)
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
        device_type=rank_device().type,
    )
    return DistributedModelParallel(
        torch.nn.Sequential(collection),
        env=ShardingEnv.from_process_group(dist.group.WORLD),
        device=rank_device(),
        plan=ShardingPlan({"0": plan}),
        sharders=[sharder],
    )


def batch(f0, f1=()):
    """Two bags per feature: all the feature's rows, then none."""
    return examples().KeyedJaggedTensor(
        keys=["f0", "f1"],
        values=torch.tensor([*f0, *f1], dtype=torch.long, device=rank_device()),
        lengths=torch.tensor([len(f0), 0, len(f1), 0], device=rank_device()),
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
