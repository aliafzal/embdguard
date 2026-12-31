# Package and CI: implementation plan

**Goal:** `pip install` gives a working `embedguard` package, every pull request is tested against real TorchRec, and the guard refuses models it cannot observe.

**Architecture:** Move the existing code into `src/embedguard/` without changing detector behaviour. Unproven parts go to `embedguard.experimental`. TorchRec becomes a real dependency once CI proves it installs, and the pure-PyTorch stand-ins are then deleted.

**Tech stack:** Python 3.10+, PyTorch, TorchRec 1.9.x, setuptools, pytest, GitHub Actions.

**Spec:** `docs/design/2026-12-29-foundation.md`, steps 1 and 2 of its order of work. Later steps get their own plans.

## Global constraints

- Distribution and import name `embedguard`; main class `EmbedGuard`; no `src` alias.
- License BSD-3-Clause. Copyright holder: aliafzal. Year 2026.
- `requires-python = ">=3.10"`.
- Work on a branch. One task is one or more small commits, and the tests pass at every commit.
- Do not change files under `dlattack_research/` except where a task says so.
- Do not touch `notebooks/amazon_embdguard_colab.ipynb`, `notebooks/amazon_dlattack_colab.ipynb`, `dlattack_research/amazon_main.py`, `dlattack_research/src/amazon_dataset.py` or `dlattack_research/src/detect.py`. The owner has unpublished edits to them.
- Never publish a number that a command in the repo does not reproduce.

## Review focus

1. Row 0 is flagged: defenses must act on it. Today `row_id or hottest_row` in `guard.py` treats 0 as missing. (Task 4)
2. A model has two embedding collections that share a table name: raise an error naming the table, instead of mixing their statistics. (Task 5)
3. `log_path` points into a folder that does not exist: create the folder. (Task 3)
4. The package is imported outside the repo folder: it works from the installed wheel. (Task 6)
5. The package is imported on a Mac, without TorchRec: `import embedguard` works, and the examples raise an error saying TorchRec needs Linux x86_64. (Task 7)

---

### Task 1: Correct the README's claims

**Files:** Modify `README.md`

- [x] Add this note directly under the title:

> **Status: early development.** Earlier versions of this README reported detection scores from a synthetic test with one fixed target and equally popular items. Those scores do not hold on realistic traffic and have been removed. Do not rely on the current detectors. Sharded TorchRec models are not supported yet. Results will return with a reproducible benchmark.

- [x] Delete the "Detection results" section, including the plot, and the results table under "Evaluation framework". Leave `demo_plot.png` in the repo.
- [x] Verify: `grep -nE '0\.99|1\.0 +\||12\.8x|demo_plot' README.md` prints nothing.
- [x] Commit: `Remove detection scores that do not hold on realistic traffic`

### Task 2: Make `dlattack_research` self-contained

**Files:** Modify `dlattack_research/src/model.py`; Test `tests/test_research_isolation.py`

**Produces:** `dlattack_research/src/model.py` exporting, from its own code: `EmbeddingBagConfig, EmbeddingBagCollection, KeyedJaggedTensor, build_ebc, make_kjt, _build_mlp, TwoTower, TwoTowerTrainTask, make_optimizer, DLRM, DLRMTrainTask, make_dlrm_optimizer`

- [x] Write the failing test:

```python
def test_research_model_does_not_import_the_package():
    text = (ROOT / "dlattack_research/src/model.py").read_text()
    assert "src.models" not in text
    assert "sys.path" not in text
```

- [x] Replace the shim with the combined contents of `src/models/common.py`, `two_tower.py` and `dlrm.py`, stand-ins included. It must still run on Python 3.9 without TorchRec.
- [x] Verify: `cd dlattack_research && python test_model.py` ends with `model forward pass OK`, and `pytest tests/` passes.
- [x] Commit: `Give the DLAttack replication its own copy of the models`

### Task 3: Rename and package

**Files:**
- Move: `src/{alerts,guard,hooks,log,stats}.py`, `src/detectors/`, `src/defenses/`, `src/evaluation/` into `src/embedguard/`; `src/models/` to `src/embedguard/examples/`
- Delete: `src/model.py`, `src/__init__.py`
- Create: `src/embedguard/__init__.py`, `LICENSE`, `tests/test_package.py`
- Modify: `pyproject.toml`, `.gitignore`, `tests/*.py`, `demo.py`, `run_evaluation.py`, `eval_movielens.py`, `notebooks/demo.ipynb`, `notebooks/validate_movielens.ipynb`, `kaggle/embdguard-movielens.ipynb`, `kaggle/gpu-test/gpu-test.ipynb`

**Produces:** `from embedguard import EmbedGuard, Alert, BaseDetector, __version__`; `embedguard.examples` with the names `src.models` exported

- [x] Write the failing tests:

```python
def test_public_names():
    import embedguard
    assert {"EmbedGuard", "Alert", "BaseDetector", "__version__"} <= set(embedguard.__all__)

def test_no_old_imports_remain():
    for path in tracked_python_files(exclude="dlattack_research"):   # git ls-files '*.py'
        assert not re.search(r"^\s*(from|import) src\b(?!\.(dataset|train|attack|evaluate)\b)", path.read_text(), re.M), path

def test_log_path_creates_missing_folder(tmp_path):
    JSONLLogger(str(tmp_path / "new" / "log.jsonl")).close()
    assert (tmp_path / "new" / "log.jsonl").exists()
```

- [x] Move files with `git mv` so history follows. Commit the move, imports and tests together so every commit passes.
- [x] `pyproject.toml`: name `embedguard`, version `0.1.0.dev0`, `license = "BSD-3-Clause"`, `readme`, repository URL, `requires-python = ">=3.10"`, dependencies `torch>=2.0` and `numpy>=1.20`, `[tool.setuptools.packages.find] where = ["src"]`, and `setuptools>=77` (needed for the license field). TorchRec is added in Task 7.
- [x] `.gitignore`: add `.venv/`, `build/`, `dist/`, `*.egg-info/`.
- [x] `tests/conftest.py`: remove the `sys.path` insertion. Tests run against `pip install -e ".[dev]"`.
- [x] `eval_movielens.py`: only `dlattack_research` uses the name `src` now, so delete the module-swapping block and keep one `sys.path` insertion for it.
- [x] In the four notebooks, change imports only. Do not change saved outputs.
- [x] Verify: `pytest tests/` passes; `python run_evaluation.py --detectors access_frequency` prints a table.
- [x] Commits: `Move the code into an embedguard package`, `Add the BSD-3-Clause license`, `Update notebooks to the new package name`

### Task 4: Separate unproven parts

**Files:** Move detectors `gradient_anomaly.py`, `gradient_distribution.py`, `tia.py` to `src/embedguard/experimental/detectors/`, and all of `defenses/` to `src/embedguard/experimental/defenses/`; Modify `guard.py`; Test `tests/test_defenses.py`

- [x] Write the failing test. `FlagRow(n)` is a test detector whose alert has `details={"row_id": n}` for table `t_item_id`:

```python
def test_row_zero_is_defended(small_model, sample_kjt, sample_labels):
    guard = EmbedGuard(small_model).add_detector(FlagRow(0))
    defense = RowFreezeDefense()
    guard.add_defense(defense)
    train_one_step(small_model, sample_kjt, sample_labels)
    guard.step()
    assert defense.active_rows["t_item_id"] == [0]
```

- [x] In `guard.py`, pick `row_id` when the key is present, otherwise `hottest_row`.
- [x] `embedguard/experimental/__init__.py` docstring: `Not validated. These may change or be removed in any release.`
- [x] Verify: `pytest tests/` passes.
- [x] Commits: `Fix defenses skipping row 0`, `Move unvalidated detectors and defenses to experimental`

### Task 5: Refuse models the guard cannot observe

**Files:** Create `src/embedguard/errors.py`; Modify `guard.py`; Test `tests/test_unobservable.py`

**Produces:** `class UnobservableTableError(ValueError)`, raised by `EmbedGuard.__init__`, exported from `embedguard`

- [x] Write the failing tests. `ShardedLike` holds `embedding_bags = nn.ModuleDict({"t_item_id": nn.Module()})` with a `weight` parameter registered on the placeholder, which is how TorchRec lays out a sharded collection:

```python
def test_sharded_layout_is_refused():
    with pytest.raises(UnobservableTableError, match="t_item_id"):
        EmbedGuard(ShardedLike())

def test_duplicate_table_names_are_refused():
    model = nn.ModuleList([build_ebc(5, 5, 4), build_ebc(5, 5, 4)])
    with pytest.raises(ValueError, match="t_user_id"):
        EmbedGuard(model)
```

- [x] A table is observable when its entry in `embedding_bags` is an `nn.EmbeddingBag`. The message names each unobservable table and says sharded models are not supported yet. Only tables selected by `table_names` are checked.
- [x] Verify: `pytest tests/` passes.
- [x] Commits: `Raise an error for tables the guard cannot observe`, `Refuse two collections that share a table name`

### Task 6: README example, wheel test and CI

**Files:** Modify `README.md`; Create `.github/workflows/test.yml`, `tests/test_readme.py`

- [ ] Rewrite the README's install and usage sections. The first Python block must run as written: build the example two-tower model, train 30 steps on random data with `AccessFrequencyDetector`, and print the number of alerts. Remove the Defenses section and the test count. Keep the status note.
- [ ] Write the failing test: `test_first_readme_example_runs(tmp_path)` extracts the first Python block, runs it with `subprocess` in `tmp_path`, and asserts exit code 0 and that the output contains `alerts`.
- [ ] Workflow, on pull requests and pushes to `main`, with `permissions: contents: read`:
  - `unit`: `ubuntu-latest`, Python 3.10 and 3.12, CPU PyTorch, `pip install -e ".[dev]"`, `pytest tests/`
  - `wheel`: `python -m build`, install the wheel in a new environment, then from an empty folder run `python -c "import embedguard"` and the README example
- [ ] Verify: both jobs are green on the pull request.
- [ ] Commits: `Make the README example runnable`, `Test every pull request on GitHub Actions`, `Test the built wheel outside the repo`

### Task 7: Depend on real TorchRec

**Files:** Modify `pyproject.toml`, `src/embedguard/examples/common.py`, `.github/workflows/test.yml`, tests that build models; Create `tests/test_torchrec_plain.py`

- [ ] Add a `torchrec` CI job, Linux and Python 3.12, installing `torch==2.14.0`, `fbgemm-gpu==1.9.0` and `torchrec==1.9.2` from `https://download.pytorch.org/whl/cpu`. TorchRec's release notes name this set. A mismatch shows up as an error loading `fbgemm_gpu_py.so`.
- [ ] Write the tests, which skip when TorchRec is missing:

```python
def test_examples_use_real_torchrec():
    assert type(build_ebc(10, 20, 8)).__module__.startswith("torchrec.")

def test_guard_records_lookups_on_real_torchrec():
    # one training step on users [0, 1, 2] and items [10, 20, 30]
    assert guard.get_stats("t_item_id").get("n_accessed")[-1] == 3
```

- [ ] When that job is green, delete the stand-ins from `examples/common.py`. Importing `embedguard.examples` without TorchRec raises `ImportError` with `TorchRec requires Linux on x86_64`. `import embedguard` still works everywhere.
- [ ] PyPI's `fbgemm-gpu` 1.9.0 needs `libnvidia-ml.so.1`, which comes with the NVIDIA driver and not from pip. Without it, importing TorchRec raises `OSError`, not `ImportError` (see `docs/research/sharded-observation.md`). In `guard.py` and `examples/common.py`, turn an `OSError` into an `ImportError`, keeping the original as its cause. If the `OSError` or its cause names `libnvidia-ml.so.1`, say to install the NVIDIA driver, or the CPU builds from `https://download.pytorch.org/whl/cpu`. Otherwise say that the `torch` and `fbgemm-gpu` versions probably do not match, and name the supported set. Test both by replacing the import with one that raises each error. Say the same in the README's install section.
- [ ] Add dependencies `torchrec>=1.9,<1.10`, `fbgemm-gpu>=1.9,<1.10` and `torch>=2.14,<2.15`, each with the marker `sys_platform == "linux" and platform_machine == "x86_64"`. Other platforms keep `torch>=2.0`. Set `requires-python = ">=3.10,<3.15"`.
- [ ] Add a `pypi` CI job that installs the package from plain PyPI, with no extra index, and imports `torchrec`. GitHub's standard machines have no GPU, so if `libnvidia-ml.so.1` is missing, the job first builds a stand-in for it: a C file defining the `nvml*` functions that the installed `fbgemm_gpu` and `torch` libraries import, each returning 12 (library not found), compiled with `gcc -shared -fPIC -Wl,-soname,libnvidia-ml.so.1` and put on `LD_LIBRARY_PATH`. This checks that the versions match. It does not show that the package works on a GPU.
- [ ] Tests that need example models skip without TorchRec. The `torchrec` job must fail if any of those tests are skipped, so a broken install cannot pass quietly.
- [ ] Verify: all four jobs are green, and the `torchrec` job reports 0 skipped.
- [ ] Commits: `Test against real TorchRec`, `Depend on TorchRec on Linux`, `Remove the TorchRec stand-ins`
