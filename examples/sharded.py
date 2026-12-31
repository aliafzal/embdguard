"""Train a sharded two-tower model on random data, watched by EmbedGuard.

    torchrun --nproc_per_node 2 examples/sharded.py

Each process is one rank. It uses a GPU if the machine has one for every rank, and the CPU
otherwise. The data contains no attack, so any alert is a false alarm.
"""
import os
import sys

import torch
import torch.distributed as dist
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.sharding_plan import construct_module_sharding_plan, row_wise
from torchrec.distributed.types import ShardingEnv, ShardingPlan

from embedguard import EmbedGuard
from embedguard.detectors.access_frequency import AccessFrequencyDetector
from embedguard.detectors.new_accounts import NewAccountDetector
from embedguard.examples import TwoTower, TwoTowerTrainTask, build_ebc, make_kjt

N_USERS, N_ITEMS, BATCH_SIZE, STEPS = 500, 1000, 64, 30


def build_model(device: torch.device) -> DistributedModelParallel:
    """Build the two-tower model and split the rows of both its tables over all ranks."""
    # On the meta device, the full tables take no memory. TorchRec creates the shards.
    collection = build_ebc(N_USERS, N_ITEMS, embedding_dim=16, device=torch.device("meta"))
    model = TwoTowerTrainTask(TwoTower(collection, device=device))
    # With the fused kernel, TorchRec trains the tables during the backward pass, using SGD
    sharder = EmbeddingBagCollectionSharder(fused_params={"learning_rate": 0.1})
    plan = construct_module_sharding_plan(
        collection,
        {name: row_wise(compute_kernel="fused") for name in ("t_user_id", "t_item_id")},
        sharder=sharder,
        local_size=int(os.environ["LOCAL_WORLD_SIZE"]),
        world_size=dist.get_world_size(),
        device_type=device.type,
    )
    return DistributedModelParallel(
        model,
        env=ShardingEnv.from_process_group(dist.group.WORLD),
        device=device,
        plan=ShardingPlan({"two_tower.ebc": plan}),
        sharders=[sharder],
    )


def main() -> None:
    if torch.cuda.device_count() >= int(os.environ["LOCAL_WORLD_SIZE"]):
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.manual_seed(rank)  # every rank trains on its own batches

    model = build_model(device)
    # The other layers need an optimizer of their own
    layers = [p for name, p in model.named_parameters() if "embedding_bags" not in name]
    optimizer = torch.optim.Adam(layers)

    # Create the guard on every rank, after sharding
    guard = EmbedGuard(model)
    guard.add_detector(AccessFrequencyDetector())
    # Windows this short only suit so short a run. Leave out these settings in real training,
    # or set window_pairs to about a day of positives. Then the detector finds its own threshold.
    guard.add_detector(NewAccountDetector("t_item_id", threshold=10.0, window_pairs=200, age=5))

    n_alerts = 0
    for _ in range(STEPS):
        users = torch.randint(N_USERS, (BATCH_SIZE,), device=device)
        items = torch.randint(N_ITEMS, (BATCH_SIZE,), device=device)
        labels = torch.randint(2, (BATCH_SIZE,), device=device).float()

        loss, _ = model(make_kjt(users, items), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # The pairs of user and item that this batch was trained on as positives, on every rank
        positive = labels == 1
        guard.record_pairs("t_item_id", users[positive], items[positive])
        n_alerts += len(guard.step())  # on every rank, and all get the same alerts

    guard.detach()
    if rank == 0:
        print(f"{n_alerts} alerts in {STEPS} steps on {dist.get_world_size()} ranks")
        print(f"Backend {dist.get_backend()}, device {device.type}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
    # Leave without shutting Python down. On the CPU, a thread of PyTorch's gloo backend may
    # still be freeing a tensor, which sometimes aborts the process although all went well.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
