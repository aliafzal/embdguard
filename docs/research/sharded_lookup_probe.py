"""Checks that row counts rebuilt from TorchRec's sharded lookups match the batches.

    python docs/research/sharded_lookup_probe.py WORLD_SIZE RANKS_PER_HOST

Runs on CPU over gloo. Needs torch 2.14.0, fbgemm-gpu 1.9.0 and torchrec 1.9.2.
Prints one line per sharding type (grid needs two hosts), and exits with 1 if any of them fails.
"""
import collections
import os
import socket
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROWS = {"t_a": 11, "t_b": 13}  # not divisible by the number of ranks, on purpose


def unwrap(lookup):
    """Data-parallel lookups are wrapped in DistributedDataParallel."""
    while not hasattr(lookup, "grouped_configs"):
        lookup = lookup.module
    return lookup


def key_map(lookup):
    """One (table, feature, row offset, counted) per key of the lookup's input."""
    keys = []
    for group in unwrap(lookup).grouped_configs:
        for table in group.embedding_tables:
            shard = table.local_metadata  # None for data-parallel tables
            row, col = shard.shard_offsets if shard else (0, 0)
            keys += [(table.name, f, row, col == 0) for f in table.feature_names]
    return keys


def watch(lookup, counts, finished):
    keys = key_map(lookup)

    def hook(module, args, kwargs, output):
        kjt = args[0] if args else next(iter(kwargs.values()))
        if output.requires_grad:
            output.register_hook(lambda grad: finished.append(1))
        if not keys:
            return
        assert kjt.keys() == [feature for _, feature, _, _ in keys]
        ends = kjt.offset_per_key()
        for i, (table, _, offset, counted) in enumerate(keys):
            if counted:
                for row in kjt.values()[ends[i]:ends[i + 1]].tolist():
                    counts[table, row + offset] += 1

    lookup.register_forward_hook(hook, with_kwargs=True)


def run(rank, world, local, port):
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
        WORLD_SIZE=str(world), LOCAL_RANK=str(rank % local), LOCAL_WORLD_SIZE=str(local),
    )
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from torchrec import EmbeddingBagCollection, EmbeddingBagConfig, KeyedJaggedTensor
    from torchrec.distributed import sharding_plan as sp
    from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
    from torchrec.distributed.model_parallel import DistributedModelParallel
    from torchrec.distributed.types import ShardingEnv, ShardingPlan

    hosts = world // local
    shardings = {
        "table_wise": sp.table_wise(rank=world - 1, compute_kernel="dense"),
        "column_wise": sp.column_wise(ranks=[0, 1], compute_kernel="dense"),
        "row_wise": sp.row_wise(compute_kernel="dense"),
        "row_wise, fused": sp.row_wise(compute_kernel="fused"),
        "table_row_wise": sp.table_row_wise(host_index=hosts - 1),
        "data_parallel": sp.data_parallel(),
    }
    if hosts > 1:  # TorchRec cannot split a table by column within one host
        shardings["grid"] = sp.grid_shard(host_indexes=list(range(hosts)))
    failed = False
    for name, sharding in shardings.items():
        # t_a has two features, and f1 is looked up in both tables
        model = torch.nn.Sequential(EmbeddingBagCollection(
            device=torch.device("meta"),
            tables=[
                EmbeddingBagConfig(name="t_a", num_embeddings=ROWS["t_a"], embedding_dim=256,
                                   feature_names=["f0", "f1"]),
                EmbeddingBagConfig(name="t_b", num_embeddings=ROWS["t_b"], embedding_dim=256,
                                   feature_names=["f1"]),
            ],
        ))
        sharder = EmbeddingBagCollectionSharder(fused_params={"learning_rate": 0.1})
        plan = sp.construct_module_sharding_plan(
            model[0], {"t_a": sharding, "t_b": sharding}, sharder=sharder,
            local_size=local, world_size=world, device_type="cpu",
        )
        model = DistributedModelParallel(
            model, env=ShardingEnv.from_process_group(dist.group.WORLD),
            device=torch.device("cpu"), plan=ShardingPlan({"0": plan}), sharders=[sharder],
        )
        seen, true, finished = collections.Counter(), collections.Counter(), []
        lookups = model.module[0]._lookups
        for lookup in lookups:
            watch(lookup, seen, finished)
        random = torch.Generator().manual_seed(rank)
        for _ in range(3):
            lengths = torch.randint(0, 4, (10,), generator=random)
            rows = torch.randint(0, ROWS["t_a"], (int(lengths.sum()),), generator=random)
            for row in rows.tolist():
                true["t_a", row] += 1
            for row in rows[int(lengths[:5].sum()):].tolist():
                true["t_b", row] += 1
            batch = KeyedJaggedTensor(keys=["f0", "f1"], values=rows, lengths=lengths)
            model(batch).values().sum().backward()
        every_rank = [None] * world
        dist.all_gather_object(every_rank, (seen, true, len(finished) == 3 * len(lookups)))
        seen = sum((s for s, _, _ in every_rank), collections.Counter())
        true = sum((t for _, t, _ in every_rank), collections.Counter())
        good = seen == true and all(f for _, _, f in every_rank)
        failed |= not good
        if rank == 0:
            print(f"{name:16} {'ok' if good else 'FAILED'}: "
                  f"{sum(seen.values())} of {sum(true.values())} lookups", flush=True)
    dist.destroy_process_group()
    sys.exit(failed)


if __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]
    mp.spawn(run, (int(sys.argv[1]), int(sys.argv[2]), free_port), nprocs=int(sys.argv[1]))
