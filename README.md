# EmbedGuard

> **Status: early development.** Earlier versions of this README reported detection scores from a synthetic test with one fixed target and equally popular items. Those scores do not hold on realistic traffic and have been removed. Do not rely on the current detectors. Sharded TorchRec models are supported, but tested on CPU only. Results will return with a reproducible benchmark.

EmbedGuard watches the embedding tables of a TorchRec recommender model during training and looks for rows that are being poisoned. It attaches PyTorch hooks to `EmbeddingBagCollection` modules, records access and gradient statistics at each step, and passes them to detectors that raise alerts.

## Install

```bash
git clone https://github.com/aliafzal/embdguard.git
cd embdguard
pip install .
```

On Linux x86_64 with Python 3.10 to 3.14, this also installs TorchRec 1.9, `fbgemm-gpu` 1.9 and PyTorch 2.14, which only work together. PyPI's `fbgemm-gpu` needs the NVIDIA driver to load. On a machine without a GPU, install the CPU builds first:

```bash
pip install torch==2.14.0 fbgemm-gpu==1.9.0 torchrec==1.9.2 \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple
pip install .
```

`fbgemm-gpu` has no builds for other platforms, such as a Mac. There the package installs without TorchRec: `import embedguard` works, but the example below does not run.

## Usage

This example builds a small two-tower model, trains it for 30 steps on random data, and counts the alerts:

```python
import torch

from embedguard import EmbedGuard
from embedguard.detectors.access_frequency import AccessFrequencyDetector
from embedguard.examples import TwoTower, TwoTowerTrainTask, build_ebc, make_kjt, make_optimizer

n_users, n_items, batch_size = 500, 1000, 64
model = TwoTowerTrainTask(TwoTower(build_ebc(n_users, n_items, embedding_dim=16)))
optimizer = make_optimizer(model)

guard = EmbedGuard(model)
guard.add_detector(AccessFrequencyDetector())

n_alerts = 0
for _ in range(30):
    users = torch.randint(n_users, (batch_size,))
    items = torch.randint(n_items, (batch_size,))
    labels = torch.randint(2, (batch_size,)).float()

    loss, _ = model(make_kjt(users, items), labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    for alert in guard.step():  # call once per step, after optimizer.step()
        n_alerts += 1
        print(alert)

guard.detach()
print(f"{n_alerts} alerts in 30 steps")
```

The data is random and contains no attack, so any alert here is a false alarm.

To watch your own model, pass it to `EmbedGuard` and call `guard.step()` after each optimizer step.

What the guard does and does not watch today:

- It watches the tables inside each `EmbeddingBagCollection`, plain or sharded.
- It refuses a model with other embedding modules, such as an `EmbeddingCollection` or a separate `nn.EmbeddingBag`, and names them in the error. To watch only the tables it can, list them in `table_names`.
- It refuses tables whose IDs are renumbered before the lookup, because it would name the wrong rows. TorchRec's managed collision and ITEP modules do this. Any other TorchRec wrapper that is not known to keep the IDs is refused too.
- Plain `nn.Embedding` layers are not watched and not reported, because models also use them for other things, such as positions.
- It records only lookups that train the table. Evaluation passes, and forward passes without a backward pass, are not counted. If a newer batch finishes its backward pass before an older one and `guard.step()` runs in between, the older batch is not counted either.

So "no alerts" says nothing about tables or lookups the guard does not watch.

## Sharded models

Shard the model first, then create the guard on every rank with the same arguments, and call `guard.step()` on every rank after each optimizer step. [`examples/sharded.py`](examples/sharded.py) is a complete example, which trains the two-tower model on two processes. Run it from the repository folder:

```bash
torchrun --nproc_per_node 2 examples/sharded.py
```

What works:

- Tables sharded table-wise, column-wise, row-wise, table-row-wise, by grid or data-parallel.
- Alerts name global row numbers, not positions within a shard.
- The ranks combine their lookups, so all of them return the same alerts. With `log_path` set, one rank writes the log.

What to know:

- Each rank reports only its `top_k` most looked-up rows per table, 1000 by default. The guard warns the first time a table has more rows than that. Raise `top_k` to see more of them.
- `AccessFrequencyDetector` works, and so does the experimental `TemporalAccessDetector`. Keep `check_interval` at 1 for them, because they get weaker as it grows.
- If the model is resharded, `guard.step()` raises an error. Create a new guard.

What is refused with an error, besides the cases above:

- Virtual tables.
- Detectors that need weights or gradients: all the experimental ones except `TemporalAccessDetector`.
- All experimental defenses.

Sharded support is tested on CPU only, with two and four processes. It has not been tested on GPUs. To check it on two GPUs yourself, run the notebook in [`kaggle/two-gpu-check`](kaggle/two-gpu-check/README.md).

## Detectors

Each is in its own module under `embedguard.detectors`, as in the example above.

| Detector | Signal | What it catches |
|----------|--------|-----------------|
| `AccessFrequencyDetector` | Max/mean access count ratio | One item accessed disproportionately often |
| `NewAccountDetector` | New accounts among an item's users, against their share over all items | Items pushed by accounts created for that purpose |

### New accounts

`NewAccountDetector` needs to know which user looked up which item, so the training loop passes each batch's positive pairs to the guard. It works on plain and sharded models:

```python
from embedguard.detectors.new_accounts import NewAccountDetector

guard.add_detector(NewAccountDetector("t_item_id"))
...
optimizer.step()
guard.record_pairs("t_item_id", users[positive], items[positive])
alerts = guard.step()
```

Call `record_pairs` before every `guard.step()`, on every rank. A rank without positives passes empty tensors. If a call is missing, the guard raises an error.

- **It detects nothing at first.** It counts pairs in windows of 49,152, over all ranks of a sharded model. For 14 windows every user looks new. In the next 14 it chooses its threshold, unless you give one. That is 1,376,256 pairs before the first possible alert, and it starts again after a restart. `detector.state` says "warming up", "calibrating" or "watching".
- **It misses accounts prepared in advance.** An account counts as new for 14 windows, 688,128 pairs. If the fake accounts were first used longer ago than that, the detector does not see them. The closer they come to that age, the less it sees.
- **It flags harmless campaigns.** Many real new users who come for one item look the same as an attack. If there are many campaigns, they also raise the threshold and hide attacks.

Set `window_pairs` to about a day of your own positive pairs, over all ranks. The age is counted in pairs, not days: with the default and 500,000 positives a day, 14 windows last only 1.4 days, and an attacker need only prepare that far ahead. For 500,000 a day:

```python
NewAccountDetector("t_item_id", window_pairs=500_000)
```

## Experimental

`embedguard.experimental` holds parts that are not validated. They may change or be removed in any release.

| Detector | Signal | What it looks for |
|----------|--------|-------------------|
| `EmbeddingDriftDetector` | Per-row L2 drift from reference | Slow-and-steady weight shifts on target items |
| `GradientAnomalyDetector` | Z-score of gradient norm | Sudden gradient spikes from poisoned batches |
| `GradientDistributionDetector` | Gradient kurtosis + concentration | Gradient energy concentrated in few rows |
| `TIADetector` | User profile similarity to target | Fake users with anomalous interaction profiles |
| `TemporalAccessDetector` | Jaccard overlap + burst score | Same item looked up every step. Known not to work: it favours low row numbers |

## Benchmark

The benchmark adds fake accounts to a stream of events, in which real accounts also come and go, and measures how many attacked items a detector finds within a limited number of flags. It also trains a small model to check whether each attack works at all:

```bash
python -m embedguard.benchmark --data synthetic --out results/
```

This writes `report.md` and `results.json`. The data is synthetic, so the results say nothing about real traffic. It scores `NewAccountDetector` and two simple baselines, but not the other detectors above. The report also shows where `NewAccountDetector` fails: with accounts prepared in advance, and on streams with harmless campaigns.

The full run took 32 minutes with `--jobs 4` on four CPU cores. `--jobs` sets how many streams run at the same time, with one core each. `--quick` runs two small streams in about a minute, to check that everything works. The benchmark needs TorchRec.

## Logging

With `log_path` set, EmbedGuard writes JSONL — one line per event:

```jsonl
{"type": "stats", "step": 1, "table": "t_user_id", "data": {"n_lookups": 128.0, "n_accessed": 116.0, "grad_norm": 0.0887, "grad_max": 0.0091}}
{"type": "alert", "step": 33, "detector": "access_frequency", "severity": "warning", "table": "t_item_id", "message": "Row 42 accessed 5.5x above mean (count=11, mean=2.0)"}
```

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -rs
```

Tests that need TorchRec are skipped where it is not available.

## DLAttack pipeline

The `dlattack_research/` directory contains a full DLAttack replication (Huang et al., NDSS 2021) on MovieLens-1M with a TorchRec Two-Tower model:

```bash
cd dlattack_research
python main.py --phase all --epochs 30 --rounds 5
```

## Project structure

```
src/embedguard/
  guard.py                EmbedGuard orchestrator + defense integration
  observe.py              Records of which rows are looked up in training
  sync.py                 Combines the lookups of all ranks of a sharded model
  pairs.py                Counts new accounts per item over all ranks
  hooks.py                Gradient stats for the experimental detectors
  stats.py                StatAccumulator ring buffer
  alerts.py               Alert dataclass
  log.py                  JSONL structured logger
  detectors/
    __init__.py            BaseDetector ABC
    access_frequency.py    Access concentration detection
    new_accounts.py        Items that many new accounts look up
  experimental/            Not validated, may change or be removed
    detectors/
      embedding_drift.py        Weight drift from reference snapshot
      gradient_anomaly.py       Z-score gradient spike detection
      gradient_distribution.py  Gradient shape analysis (kurtosis + concentration)
      temporal_access.py        Temporal access patterns (Jaccard + burst)
      tia.py                    Target Item Analysis detection
    defenses/
      __init__.py               BaseDefense ABC
      gradient_clip.py          Per-row gradient clipping
      row_freeze.py             Zero gradients on flagged rows
      interaction_filter.py     Batch-level item filtering
  benchmark/
    __main__.py            The command
    run.py                 What is measured, on several streams side by side
    report.py              The headline, the pass mark and the report
    scoring.py             Flags per million lookups, recall and intervals
    streams.py             Synthetic streams of events
    attacks.py             Fake accounts and what they look up
    replay.py              Scores detectors on what the guard passes on
    training.py            Whether an attack works on a trained model
  examples/                Two-Tower and DLRM sample models
examples/
  sharded.py               Training a sharded model with the guard
tests/
eval_movielens.py          MovieLens-1M evaluation script
demo.py                    Detection + defense demo
notebooks/
  demo.ipynb               Jupyter notebook demo with plots
  validate_movielens.ipynb MovieLens-1M validation notebook
dlattack_research/
```

## License

[BSD-3-Clause](LICENSE)
