# Observe sharded models: implementation plan

**Goal:** the guard watches plain and sharded `EmbeddingBagCollection` models, reports global row numbers, and gives every rank the same alerts.

**Architecture:** a `TableObserver` turns lookups into records of (table, global rows). One implementation hooks each `nn.EmbeddingBag`, the other hooks each entry of a sharded collection's `_lookups`. On sharded models, ranks combine their most looked-up rows whenever the detectors run.

**Tech stack:** as in the package-and-ci plan. Sharded tests run on CPU, over gloo, in two and four processes.

**Spec:** `docs/design/2026-12-29-foundation.md`, "Observing a model". **Evidence:** `docs/research/sharded-observation.md`; the script beside it shows the hook and the row numbering working for every sharding type.

**Start after** task 7 of the package-and-ci plan, which puts real TorchRec in CI.

## Global constraints

- `_lookups`, `grouped_configs` and `_env` are private to TorchRec. Use them only in `observe.py`, and keep the `torchrec<1.10` limit.
- `import embedguard` still works without TorchRec.
- No `unique()`, `.item()` or `.cpu()` in a hook. Do that work in `guard.step()`, and on sharded models only when detectors run.
- An exception inside a hook on one rank leaves the others waiting. Sharded hooks catch errors and keep them for the next exchange (task 4).
- Sharded tests write their sharding plans by hand and use SGD.

## Not in this plan

- `read_rows` for drift, bounded-memory counting and the batch view: step 5, with the detectors that use them.
- Overhead figures and GPU tests: steps 4 and 6.

## Review focus

1. A table has two features: lookups from both are counted, duplicates included. Today the second overwrites the first. (Task 1)
2. `model.eval()` without `torch.no_grad()`: nothing is recorded. (Tasks 1 and 2)
3. Two forward passes come before the first backward: each lookup lands in the step that trains on it. (Tasks 1 and 2)
4. The model is resharded while the guard is attached: the next `step()` raises. (Task 2)
5. One rank fails: every rank raises, and none hangs. (Task 4)
6. The model renumbers IDs before the lookup, or holds a table the guard does not watch: refused, naming the table or module. The rules cover TorchRec classes this plan does not list. (Task 3)

---

### Task 1: Record every lookup of a plain collection

**Files:** Create `src/embedguard/observe.py`; Modify `hooks.py`, `guard.py`; Test `tests/test_observe.py`

**Produces:**

```python
@dataclass(frozen=True)
class LookupRecord:
    table: str
    rows: torch.Tensor   # global row numbers, duplicates kept, on the lookup's device

class TableObserver(Protocol):
    tables: list[str]
    def attach(self) -> None: ...
    def collect(self) -> list[LookupRecord]: ...   # completed since the last call, oldest first
    def detach(self) -> None: ...

class PlainObserver:   # PlainObserver(collection, tables)
```

A lookup is recorded when its output requires a gradient and `collection.training` is true. It completes when a hook on its output tensor first fires. `collect()` returns completed records and drops any older one that never completed. Newer incomplete ones stay for the next call.

- [x] Write the failing tests, on a table `t` with features `f0` and `f1`. They need TorchRec:

```python
def test_both_features_of_a_table_are_recorded():
    # f0 looks up rows 1, 1, 2 and f1 looks up row 9; one forward and backward pass
    assert rows_by_table(observer.collect()) == {"t": [1, 1, 2, 9]}

def test_eval_mode_is_not_recorded_even_with_gradients_on(): ...
def test_no_grad_is_not_recorded(): ...

def test_overlapping_batches_land_in_their_own_step():
    first, second = forward(rows=[1]), forward(rows=[2])
    first.backward()
    assert rows_by_table(observer.collect()) == {"t": [1]}
    second.backward()
    assert rows_by_table(observer.collect()) == {"t": [2]}

def test_forward_without_backward_is_dropped():
    forward(rows=[1])
    forward(rows=[2]).backward()
    assert rows_by_table(observer.collect()) == {"t": [2]}
    assert observer.collect() == []
```

- [x] `EBCHooks` keeps only its backward hook, for the experimental gradient detectors. The guard takes `accessed_ids` (sorted, distinct) and `n_accessed` from the records, and gains a stat `n_lookups`, which counts duplicates.
- [x] A step with no completed lookup pushes no lookup stats for that table.
- [x] Verify: `pytest tests/` passes, and the first test fails on the old code.
- [x] Commit: `Count every feature of a table`

### Task 2: Record lookups of a sharded collection

**Files:** Modify `observe.py`; Create `tests/sharded.py` (helpers), `tests/test_sharded_observer.py`

**Produces:** `class ShardedObserver` (same interface, built as `ShardedObserver(collection, tables)`), and in `tests/sharded.py`: `run_ranks(fn, world_size, ranks_per_host)`, which starts processes over gloo and fails the test if any rank fails or if 90 seconds pass, and `build_sharded(sharding, kernel="dense")`, which returns a sharded model with tables `t_a` (11 rows, features `f0` and `f1`) and `t_b` (13 rows, feature `f1`), both 256 wide.

- [x] For each lookup, unwrap `DistributedDataParallel`, then list one (table, row offset, counted) per input key by walking `grouped_configs`. Offsets come from `local_metadata.shard_offsets`. A shard is counted when its column offset is 0. Data-parallel tables have no metadata: use offset 0 and count them. Hook the wrapped lookup, not the inner one.
- [x] In the hook, check that the input's keys equal the expected features, then slice `values()` with `offset_per_key()`.
- [x] Write the failing test. Run all sharding types in one `run_ranks` call, because starting processes takes most of the time:

```python
@pytest.mark.parametrize("world_size, ranks_per_host", [(2, 2), (4, 2)])
def test_rows_match_the_batches(world_size, ranks_per_host):
    # table-wise, column-wise, row-wise (dense and fused), table-row-wise, data-parallel,
    # and grid with four processes: three random batches per rank
    # counts from the records, summed over ranks == counts from the batches, for both tables
```

- [x] Repeat task 1's evaluation, overlap and dropped-forward tests on a fused row-wise model.
- [x] Refuse virtual tables in `__init__` with `UnobservableTableError`, naming them. Read `use_virtual_table` from the collection's own table configs and the `*_virtual_table` kernels from its `module_sharding_plan`, not from `grouped_configs`. Every rank has those, so every rank refuses. `grouped_configs` is empty on a rank that holds no tables, and that rank would go on to wait for the others.
- [x] Also refuse a table that is not data-parallel and has no `local_metadata`, and a lookup without `grouped_configs`. Test each refusal by editing the config of a sharded model.
- [x] `collect()` raises `RuntimeError` when the entries of `_lookups` are not the ones that were hooked. The message says the model was resharded and a new guard is needed. Test it by calling `_softcopy_lookups()` and `_create_lookups()`, as TorchRec's `update_shards` does. The full call hangs on gloo.
- [x] Verify: the `torchrec` CI job passes with 0 skipped.
- [x] Commits: `Observe sharded lookups with global row numbers`, `Refuse sharded tables that cannot be observed`, `Detect resharding`

### Task 3: Accept sharded models in the guard

**Files:** Modify `guard.py`, `detectors/__init__.py`, `detectors/embedding_drift.py`, `experimental/detectors/*.py`; Test `tests/test_unobservable.py`, `tests/test_sharded_guard.py`

- [x] `EmbedGuard` picks `ShardedObserver` for a `ShardedEmbeddingBagCollection` and `PlainObserver` for an `EmbeddingBagCollection`. Anything else that has `embedding_bags` is refused, as today. The checks for unknown and duplicate table names stay.
- [x] **Renumbered IDs.** Some TorchRec modules replace IDs before calling the collection they wrap, so the guard would name the wrong rows. Managed collision and ITEP both do this, plain and sharded. For each selected table, look at the modules that contain its collection. Refuse the table if any of them is a TorchRec class (module name starts with `torchrec.`) other than `DistributedModelParallel`, `FeatureProcessedEmbeddingBagCollection`, its sharded form, or a class in `torchrec.models`. An unknown wrapper is therefore refused. Apply the module-name test to every `nn.Module` class in `type(module).__mro__`, and test the allowed classes with `isinstance`. A user's subclass of a managed-collision module is then refused, and a subclass of `DLRM` is accepted. The error names the tables and the wrapper.
- [x] **Tables nobody watches.** When `table_names` is not given, refuse the model if it holds any of these outside a watched collection: `EmbeddingBagCollectionInterface`, `EmbeddingCollectionInterface`, `ShardedModule` or `nn.EmbeddingBag`. The two interfaces also cover the fused collections, and `ShardedModule` covers every sharded embedding module. A `ShardedModule` that contains a watched collection is left to the previous rule. The error names the module path. With `table_names` given, ignore them.
- [x] Plain `nn.Embedding` layers are not checked, because models use them for other things, such as positions. Say so in the `EmbedGuard` docstring.
- [x] `BaseDetector` gets `needs: frozenset[str] = frozenset({"rows"})`. The drift detector adds `"weights"`. The experimental detectors add `"gradients"` or `"weights"`, matching what they read. On a model with a sharded collection, `add_detector` raises `ValueError` for anything beyond `"rows"`, and `add_defense` always raises: the defenses' gradient hooks never fire there.

```python
def test_accepted_models_stay_accepted():
    # plain, inside a user's own module, feature-processed, torchrec.models.dlrm.DLRM, sharded

def test_managed_collision_is_refused(): ...      # unsharded, on CPU; the error names the table
def test_itep_is_refused(): ...                   # unsharded, on CPU
def test_unknown_torchrec_wrapper_is_refused(): ...  # a test class with __module__ = "torchrec.new"
def test_user_subclass_of_a_renumbering_module_is_refused(): ...  # and a subclass of DLRM is accepted

@pytest.mark.parametrize("other", ["EmbeddingCollection", "FusedEmbeddingCollection", "nn.EmbeddingBag"])
def test_unwatched_tables_are_refused_unless_tables_are_named(other):
    # FusedEmbeddingCollection must be built on the "meta" device; it does not support CPU
def test_drift_is_refused_on_a_sharded_model(): ...
def test_defense_is_refused_on_a_sharded_model(): ...
```

- [x] Verify: `pytest tests/` passes.
- [x] Commits: `Watch sharded models`, `Refuse models with renumbered or unwatched tables`, `Refuse detectors and defenses that do not work on sharded models`

### Task 4: Combine ranks

**Files:** Create `src/embedguard/sync.py`; Modify `guard.py`; Test `tests/test_sync.py`

**Produces:**

```python
@dataclass(frozen=True)
class TableTotals:
    rows: torch.Tensor      # most looked-up rows, highest count first, ties by row number
    counts: torch.Tensor    # exact counts over all ranks
    n_lookups: int          # exact, all rows
    missed_at_most: int     # no row outside `rows` has a higher count than this

def combine(local: dict[str, torch.Tensor], error: str | None, top_k: int,
            group: ProcessGroup, device: torch.device) -> dict[str, TableTotals]
```

- [x] `local` maps every watched table to the rows this rank recorded since the last exchange, in the same table order on all ranks. The exchange has three stages:
  1. Gather one error flag per rank. If any is set, every rank raises `RuntimeError` naming the failed ranks. A failed rank includes its own message.
  2. Gather each rank's `top_k` rows and counts in fixed-size tensors, padded with row -1. Rows that tie at the cut take turns from one exchange to the next, or high row numbers would never be sent.
  3. Sum, over ranks, the exact local counts for the union of those rows, plus the total number of lookups.
- [x] `missed_at_most` is the sum over ranks of the smallest count each rank sent, using 0 for a rank that sent all its rows.
- [x] Use the collection's `_env.process_group`, which covers all replicas under 2D parallelism, and a tensor device that suits its backend.
- [x] `EmbedGuard` gains `top_k: int = 1000`. On a sharded model, `step()` stores records, and on every `check_interval`-th step it combines them, pushes `accessed_ids` (sorted), `row_counts` (in the same order), `n_lookups` and `missed_at_most`, then runs the detectors. All ranks then hold the same input and return the same alerts. An alert's step is the step of the exchange. `n_accessed` is not reported, because distinct rows cannot be summed over ranks.
- [x] Warn once per table, on global rank 0, when `missed_at_most` is above 0. If warnings are errors, every rank raises.
- [x] With `log_path` set on a sharded model, only global rank 0 opens and writes the file. All ranks hold the same totals and alerts, so nothing is lost. Test that two ranks given the same path write each line once.
- [x] Every rank must call `guard.step()` the same number of times. Say so in its docstring.
- [x] Write the failing tests, with two processes:

```python
def test_row_split_across_ranks_is_summed():
    # data-parallel table: row 7 is looked up 3 times on rank 0 and 4 times on rank 1
    # both ranks get count 7 for row 7

def test_missed_at_most_holds():
    # top_k=2 on random skewed rows: no row left out has a higher true count

def test_error_on_one_rank_raises_on_all(): ...

def test_all_ranks_return_the_same_alerts():
    # table-wise plan, so only one rank sees lookups; a detector that flags the top row
```

- [x] Verify: `pytest tests/` passes, and no sharded test comes near its 90-second limit.
- [x] Commits: `Combine row counts across ranks`, `Give every rank the same alerts`

### Task 5: Sharded example and docs

**Files:** Create `examples/sharded.py`; Modify `README.md`, `docs/ROADMAP.md`, `.github/workflows/test.yml`; Test `tests/test_sharded_example.py`

- [x] `examples/sharded.py` runs under `torchrun --nproc_per_node 2`, on CPU with gloo when there is no GPU. It shards the example two-tower model row-wise, trains 30 steps on random data with `AccessFrequencyDetector`, and rank 0 prints the number of alerts.
- [x] Test: run it with `subprocess` through `torchrun`, and assert exit code 0 and that the output contains `alerts`.
- [x] README: replace "Sharded TorchRec models are not supported yet" with what works, and list what is refused: virtual tables, tables whose IDs are renumbered (managed collision and ITEP), other embedding modules unless `table_names` is given, and weight or gradient detectors. Say that plain `nn.Embedding` layers are not watched and not reported. Say that sharded support is tested on CPU only.
- [x] Measure how long the sharded tests take in CI and state it in the pull request. If they add more than 5 minutes, run them in their own job.
- [x] Verify: all CI jobs are green, and the `torchrec` job reports 0 skipped.
- [x] Commits: `Add a sharded training example`, `Describe sharded support in the README`
