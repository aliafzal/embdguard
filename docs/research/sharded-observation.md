# Observing lookups in sharded TorchRec models

**Question:** can the guard recover, from outside TorchRec, exactly which global rows a sharded model looks up, for every sharding type?

**Answer:** yes, for all six sharding types on CPU. A forward hook on each entry of `_lookups` gave the same row counts as the input batches. GPU use is not tested.

Checked on 2026-12-31 with Python 3.12, torch 2.14.0, fbgemm-gpu 1.9.0 and torchrec 1.9.2 from PyPI, on a machine without a GPU. File names below are inside the [torchrec 1.9.2 wheel](https://pypi.org/project/torchrec/1.9.2/), under `torchrec/distributed/`.

"Run" means an experiment showed it. "Read" means it comes from the source only.

## How lookups are laid out

| Finding | How checked |
|---|---|
| Each lookup is called as a module in `compute_and_output_dist` (`embeddingbag.py`), so forward hooks fire. | Run |
| `_lookups` is a plain list, so lookups do not appear in `model.modules()`. Find the `ShardedEmbeddingBagCollection` first, then read its list. | Run |
| The input's keys follow `grouped_configs`: each group, each table in it, each of that table's features. | Run, including two features on one table and one feature in two tables |
| Row-wise, table-row-wise and grid lookups receive row numbers local to the shard. Global row = local row + `local_metadata.shard_offsets[0]`. | Run, with row counts that do not divide evenly |
| Column-wise and grid shards of the same rows each receive the same IDs. Counting only shards with column offset 0 counts each lookup once. | Run |
| Data-parallel lookups are wrapped in `DistributedDataParallel` and their tables have `local_metadata=None`. Each rank sees its own batch, so counts are summed over ranks. | Run |
| A rank that holds none of the tables still has a lookup, with no groups. | Run |

To reproduce: `python docs/research/sharded_lookup_probe.py 4 2` (four processes acting as two hosts) and `... 2 2`. Every sharding type prints `ok`: 303 of 303 lookups with four processes, 156 of 156 with two. Grid runs only with four, because it needs two hosts.

## Telling training from everything else

| Finding | How checked |
|---|---|
| Under `torch.no_grad()`, the output of a lookup that holds tables does not require a gradient. | Run |
| After `model.eval()` without `no_grad()`, it still does. The collection's `training` flag is then `False`. | Run |
| A hook on the output tensor fires during backward, for the dense, fused and data-parallel kernels. | Run |
| With two forward passes before the first backward, gradients arrive in the order of the backward passes, each on its own lookup. | Run, fused and data-parallel |
| A forward pass with no backward never fires the gradient hook. | Run |
| `TrainPipelineSemiSync` looks up batch i+1 before the backward pass of batch i (`train_pipeline/train_pipelines.py`, `progress`). | Read. The pipeline itself needs a GPU stream and would not run here |

## What must be refused or detected

| Finding | How checked |
|---|---|
| Resharding (`update_shards`) keeps the same `_lookups` list but replaces its entries, so existing hooks stop firing without an error. Compare the entries, not the list. | Run, by calling the two methods it uses to replace them. The full `update_shards` call hung on gloo while moving weights |
| Managed collision modules replace each ID with a slot number, and a slot can later go to another ID. | Run, unsharded: today's guard attached and recorded row 7 for both ID 900 and ID 901. Read, sharded (`mc_embedding_modules.py`, `compute`) |
| ITEP modules renumber IDs before calling the inner collection. | Read, plain (`../modules/itep_embedding_modules.py`) and sharded (`itep_embeddingbag.py`). Run: today's guard attaches to the plain one |
| Today's guard attaches without an error to a model that also holds an `EmbeddingCollection` or a bare `nn.EmbeddingBag`, and ignores them. | Run |
| The two general rules in task 3 of the plan refuse managed collision, ITEP, `EmbeddingCollection`, both fused collections and a bare `nn.EmbeddingBag`. They accept a plain collection, one inside a user's module, a feature-processed one, TorchRec's `DLRM`, and a sharded model. A user's subclass is treated like its TorchRec parent: managed collision is refused, `DLRM` and feature-processed are accepted. | Run, with a prototype. Not run on sharded managed collision or ITEP |
| `fbgemm-gpu` raises the same `OSError` for a missing driver library and for mismatched versions. Its cause names `libnvidia-ml.so.1` only in the first case. | Run for the missing library. The mismatch was reported in review, with torch 2.16.0 |
| Virtual-table kernels are marked by `use_virtual_table` and by `compute_kernel`. | Read |
| With a fused optimizer, a gradient hook on the table's `weight` never fires, although the weights change. `RowFreezeDefense` and `GradientClipDefense` rely on such a hook, so they would do nothing. | Run |

## Faults found in the current code

- **A table with two features loses data on real, unsharded TorchRec.** The bag is called once per feature and each call overwrites the last. For lookups of rows 1, 1, 2 (first feature) and 9 (second), the guard recorded only row 9. Run.
- **Without an NVIDIA driver, creating a guard fails with an unclear `OSError`.** PyPI's `fbgemm-gpu` needs `libnvidia-ml.so.1`, which pip does not install, and the guard catches only `ImportError`. Run. The experiments here used a stand-in library that defines the `nvml*` functions and reports "library not found".

## Still unknown

- Behaviour on real GPUs, with NCCL, and with cached (UVM) kernels.
- The semi-sync and prefetch pipelines end to end. The plan relies on gradients arriving in order, which was shown only for hand-ordered passes.
- A full reshard, for the reason above.
- 2D parallelism (`ShardingEnv2D`). From the source, each replica group trains on its own batches, so counts should be summed over all ranks.
- Variable batch sizes per feature. The hook uses `offset_per_key()`, which should cover them, but this was not run.
- The time the hooks add.
- Whether GitHub's standard Linux machines have `libnvidia-ml.so.1`. The plan assumes they may not.
