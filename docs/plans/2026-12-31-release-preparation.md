# Release preparation: implementation plan

**Goal:** the owner can check the package on two GPUs with one notebook, and the drift detector no longer looks supported.

**Architecture:** the sharded tests get their device from one place, `tests/sharded.py`. An environment variable switches them from the CPU and gloo to GPUs and NCCL. A notebook installs the package from PyPI's dependencies, then runs the README example, the sharded example and those tests.

**Tech stack:** as before. No new dependency.

**Spec:** `docs/design/2026-12-29-foundation.md`, "Detectors" and "Testing". **Evidence:** `docs/research/drift.md` for task 1. For task 2, a reading of the tests and of `examples/sharded.py`. Nothing in this plan was tried on a GPU, because none was available.

## Global constraints

- Without the variable, every test does exactly what it does today, and CI still reports 0 skipped in the `torchrec` job.
- A check that could not run on the GPU never looks like one that passed.
- No GPU speed or overhead is measured or claimed.
- Only the owner runs the notebook, judges its result and decides on a release.
- The existing notebooks, under `notebooks/` and `kaggle/`, are left alone.

## Not in this plan

- The README rewritten from measured results, and the release: step 6b. They wait for step 4b.
- `AccessFrequencyDetector`. It is close to the popularity baseline and stays until step 6b decides what the README example shows.
- `read_rows` and any new drift detector. The design says why.

## Review focus

1. The drift detector is still refused on sharded models after the move. (Task 1)
2. On GPUs, a tensor left on the CPU, or a test that quietly ran over gloo, would make the check worthless. (Task 2)
3. NCCL is not expected to allow two ranks on one GPU, so a test with more ranks than GPUs is skipped with a reason that gives both numbers. It is never run on fewer ranks. (Task 2)
4. Asking for GPUs on a machine without them is an error, not a skip. (Task 2)
5. The notebook shows failures: no step hides an exit code. (Task 3)

### Task 1: Move the drift detector to experimental

**Files:** Move `src/embedguard/detectors/embedding_drift.py` to `src/embedguard/experimental/detectors/embedding_drift.py`; Modify `README.md`, `demo.py`, `eval_movielens.py`, `docs/ROADMAP.md`; Test `tests/test_package.py`, `tests/test_new_detectors.py`, `tests/test_sharded_guard.py`

- [x] Add `embedding_drift` to the detectors in `test_unvalidated_parts_live_in_experimental` first, and see it fail.
- [x] Move the file with `git mv`. Change only imports. Leave no alias behind: there are no users to keep compatible.
- [x] README: move the row to the table under "Experimental", with "Not validated" as for the others. Correct the list of what is refused on sharded models, and the project structure.
- [x] `notebooks/validate_movielens.ipynb` and `kaggle/embdguard-movielens.ipynb` import the old path. Both are broken already, because they also import `embedguard.evaluation`, which was removed. Say so in the pull request, and do not change them.
- [x] Expected: `grep -rn "embedguard.detectors.embedding_drift" --include=*.py .` finds nothing.
- [x] Verify: `pytest tests/ -rs` passes, with as many tests as before.
- [x] Commit: `Move the drift detector to experimental`

### Task 2: Let the sharded tests run on GPUs

**Files:** Modify `tests/sharded.py`, `tests/test_sharded_observer.py`, `tests/test_sync.py`, `tests/test_pairs.py`, `tests/test_new_accounts.py`, `tests/test_sharded_guard.py`; Test `tests/test_run_ranks.py`

**Produces**, in `tests/sharded.py`:

```python
DEVICE = os.environ.get("EMBEDGUARD_TEST_DEVICE", "cpu")   # "cpu" or "cuda"

def rank_device() -> torch.device:
    """The device of this rank: the CPU, or the GPU with the number of its rank."""
```

- [x] Any other value of the variable raises `ValueError` that names both allowed values.
- [x] With `cuda`, `run_ranks` starts the group with `nccl` and calls `torch.cuda.set_device` first. GPUs are numbered by global rank, because all "hosts" of a test are on one machine, while `LOCAL_RANK` starts again on each. With `cpu`, nothing changes.
- [x] With `cuda` and fewer than two GPUs, `run_ranks` fails with a message that says how many there are. With two or more, but fewer than `world_size`, it skips.
- [x] With `cuda`, `run_ranks` also fails if TorchRec does not load. Today it calls `examples()` first, which skips.
- [x] `build_sharded` passes the device to `device_type`, `DistributedModelParallel` and nothing else. The collection stays on `meta`. `batch` and the `KeyedJaggedTensor` in `check_rows_match_the_batches` are created on `rank_device()`.
- [x] Look for tensors that the other files pass to the guard, `combine` or `NewAccounts`. The code moves pairs and rows to the exchange's device itself, and a test that passes CPU tensors to it checks that, so leave those as they are. `CPU` in `test_sync.py` must become `rank_device()` wherever it reaches `combine`, because NCCL cannot exchange CPU tensors.
- [x] `TIME_LIMIT` is 300 seconds with `cuda`, because starting CUDA in every process takes longer. This number is a guess.
- [x] `test_benchmark_training.py` stays on the CPU: the benchmark trains there by design. It calls `run_ranks` with one rank, so give `run_ranks` a parameter `device: str | None = None`, where None means `DEVICE`, and pass `"cpu"` there.
- [x] Write the failing tests. They run without a GPU, by replacing `torch.cuda.device_count`:

```python
def test_gpus_are_asked_for_but_missing(monkeypatch):
    # DEVICE "cuda" and 0 or 1 GPUs: pytest.fail.Exception that contains the number
def test_torchrec_that_does_not_load_fails_with_cuda(monkeypatch):
    # DEVICE "cuda" and examples() skips: pytest.fail.Exception. With "cpu" it still skips
def test_more_ranks_than_gpus_is_skipped(monkeypatch):
    # DEVICE "cuda", 2 GPUs, world_size 4: pytest.skip.Exception that contains "4" and "2"
def test_unknown_device_is_refused(): ...
```

- [x] Expected with two GPUs: `test_rows_match_the_batches[4-2]` and `test_ranks_agree_with_one_process[3]` are skipped, so grid sharding is not checked on GPUs. The notebook and the README must not claim it.
- [x] Verify: `pytest tests/ -rs` passes with 0 skipped where TorchRec is installed. State in the pull request that the `cuda` path was not run.
- [x] Commit: `Let the sharded tests run on GPUs`

### Task 2b: Skip the tests with two hosts on GPUs

Found while task 2 was built. It does not depend on task 3 and can be done before or after it, in a pull request of its own.

With `cuda` and four GPUs, `test_rows_match_the_batches[4-2]` is expected to fail for a reason that is not the package's. It acts as two hosts of two ranks. TorchRec 1.9.2 numbers the GPUs of each host from 0 (`placement` in `torchrec/distributed/sharding_plan.py` uses `rank % local_size`), but the tests number them by global rank, because all their "hosts" share one machine. A `cuda` sharding plan for 4 ranks on 2 hosts, built without a GPU, places ranks 2 and 3 on `cuda:0` and `cuda:1`, both row-wise and in a grid. Their tensors would be on `cuda:2` and `cuda:3`, and PyTorch's `ShardedTensor` raises `ValueError` when the two differ. The failure itself was not seen, because no GPU was available.

The tests skip this case. Correcting the placements after the sharding plan is built was considered and left out: it would change what TorchRec made, nobody could check it on a GPU, and the check this plan prepares uses two GPUs.

**Files:** Modify `tests/sharded.py`; Test `tests/test_run_ranks.py`

- [x] Write the failing test: with `DEVICE` "cuda", 4 GPUs and `mp.spawn` replaced, `run_ranks(fn, 4, 2)` raises `pytest.skip.Exception` that names the 2 hosts and starts no rank, while `run_ranks(fn, 4, 4)` does start them.
- [x] `_require_gpus` also takes `ranks_per_host`, and skips if it is smaller than `world_size`. This comes last: missing GPUs and a TorchRec that does not load still fail, and too few GPUs still give both numbers. With `cpu`, nothing changes.
- [x] In `tests/test_run_ranks.py`, where a failure is expected, a skip must fail the test. Today `pytest.raises(pytest.fail.Exception)` lets it through, and the test counts as skipped.
- [x] Expected: grid sharding is not checked on GPUs, whatever their number. The notebook and the README must not claim it.
- [x] Verify: `pytest tests/ -rs` passes with 0 skipped where TorchRec is installed.
- [x] Commit: `Skip the tests with two hosts on GPUs`

### Task 3: A notebook for the two-GPU check

**Files:** Create `kaggle/two-gpu-check/two-gpu-check.ipynb`, `kaggle/two-gpu-check/README.md`; Modify `README.md`, `docs/ROADMAP.md`; Test `tests/test_two_gpu_notebook.py`

The old `kaggle/gpu-test` checks plain PyTorch and the stand-ins of `dlattack_research`, not this package. It stays, because it belongs to a notebook of the owner's.

- [x] Cells, in this order. Each runs its command with `subprocess.run(..., check=True)`, so that the notebook stops at the first failure:
  1. Stop with a clear message unless `nvidia-smi -L` lists two GPUs.
  2. Clone the repository. Print the commit.
  3. Create a new virtual environment and install `.[dev]` there, so that what the machine already has cannot mix with it. Print the versions of Python, torch, torchrec and fbgemm-gpu.
  4. In that environment, stop unless `torch.cuda.is_available()` is true and `torch.cuda.device_count()` is at least 2. Nothing else belongs in this cell, because a check without a GPU leaves it out.
  5. Run the first Python block of the README, taken out as in the `wheel` job of `test.yml`.
  6. Run `torchrun --nproc_per_node 2 examples/sharded.py`. It picks NCCL by itself if there are two GPUs.
  7. Run the files of task 2 with `EMBEDGUARD_TEST_DEVICE=cuda` and `pytest -rs`.
  8. Print a summary to copy into an issue: the commit, the versions, the GPU names, and the last line of each step, skipped tests included.
- [x] `examples/sharded.py` says at the end which backend and device it used, so that cell 6 cannot pass on the CPU unnoticed. The notebook checks for `nccl` in the output. The existing test accepts the new line and checks for `gloo`.
- [x] `kaggle/two-gpu-check/README.md`: how to run it in five lines. It needs the accelerator with two GPUs, and internet access. Kaggle's Python version and driver were not checked. If Python is not 3.10 to 3.14, the install fails, and that is not a fault of the package.
- [x] Test, without a GPU: the notebook is valid JSON without stored outputs, every code cell compiles, every test file it names exists, and the check for CUDA is in a cell without any other command.
- [x] README: keep "tested on CPU only". Only the owner's result changes that sentence. Link to the notebook for whoever wants to check.
- [x] Set step 6a in the roadmap to "Waits for the owner to run the notebook".
- [x] Verify: `pytest tests/ -rs` passes. The Reviewer runs cells 2, 3 and 5 as a script on the CPU, with the stand-in driver library. Cells 1 and 4 must fail there, each with its message: check that too, on its own. The notebook has no switch to leave them out.
- [x] Commits: `Say which backend the sharded example uses`, `Add a notebook that checks two GPUs`
