# EmbedGuard

> **Status: early development.** Earlier versions of this README reported detection scores from a synthetic test with one fixed target and equally popular items. Those scores do not hold on realistic traffic and have been removed. Do not rely on the current detectors. Sharded TorchRec models are not supported yet. Results will return with a reproducible benchmark.

Real-time embedding-level poisoning detection and defense for TorchRec recommender systems. Attaches PyTorch hooks to `EmbeddingBagCollection` modules, captures per-step gradient and access statistics, runs pluggable anomaly detectors, and activates defenses during training.

## Setup

```bash
git clone https://github.com/aliafzal/embdguard.git
cd embdguard
pip install -e ".[dev]"
```

## Usage

```python
from embedguard import EmbedGuard
from embedguard.experimental.detectors.gradient_anomaly import GradientAnomalyDetector
from embedguard.detectors.access_frequency import AccessFrequencyDetector
from embedguard.detectors.embedding_drift import EmbeddingDriftDetector
from embedguard.detectors.temporal_access import TemporalAccessDetector
from embedguard.experimental.defenses.row_freeze import RowFreezeDefense

guard = EmbedGuard(model, log_path="embdguard_log.jsonl")
guard.add_detector(GradientAnomalyDetector(threshold_z=3.0, min_steps=20))
guard.add_detector(AccessFrequencyDetector(concentration_threshold=5.0, min_steps=10))
guard.add_detector(EmbeddingDriftDetector(drift_threshold_z=3.0, min_steps=10))
guard.add_detector(TemporalAccessDetector(burst_window=5, burst_threshold=0.8, min_steps=10))
guard.add_defense(RowFreezeDefense())

for batch in dataloader:
    loss = model(batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    alerts = guard.step()  # collects stats, runs detectors, activates defenses
    for alert in alerts:
        print(alert)

guard.detach()
```

## Detectors

Each is in its own module under `embedguard.detectors`, as in the example above.

| Detector | Signal | What it catches |
|----------|--------|-----------------|
| `AccessFrequencyDetector` | Max/mean access count ratio | One item accessed disproportionately often |
| `EmbeddingDriftDetector` | Per-row L2 drift from reference | Slow-and-steady weight shifts on target items |
| `TemporalAccessDetector` | Jaccard overlap + burst score | Same item appearing in top-K every step |

## Experimental

`embedguard.experimental` holds parts that are not validated. They may change or be removed in any release.

| Detector | Signal | What it looks for |
|----------|--------|-------------------|
| `GradientAnomalyDetector` | Z-score of gradient norm | Sudden gradient spikes from poisoned batches |
| `GradientDistributionDetector` | Gradient kurtosis + concentration | Gradient energy concentrated in few rows |
| `TIADetector` | User profile similarity to target | Fake users with anomalous interaction profiles |

| Defense | Mechanism | Use case |
|---------|-----------|----------|
| `GradientClipDefense` | Clips per-row gradients to max_norm | Reduce attacker influence while allowing some updates |
| `RowFreezeDefense` | Zeros gradients on flagged rows | Completely block suspicious weight updates |
| `InteractionFilterDefense` | Removes flagged items from batch | Prevent poisoned data from reaching the model |

All defenses auto-expire after a configurable duration and integrate with EmbedGuard via `guard.add_defense()`.

## Evaluation framework

Compare detector performance on synthetic attack scenarios:

```bash
python run_evaluation.py --detectors all
```

Run parameter sweeps:

```bash
python run_evaluation.py --sweep access_frequency
```

## Logging

With `log_path` set, EmbedGuard writes JSONL — one line per event:

```jsonl
{"type": "stats", "step": 1, "table": "t_user_id", "data": {"n_accessed": 116.0, "grad_norm": 0.0887, "grad_max": 0.0091}}
{"type": "alert", "step": 33, "detector": "access_frequency", "severity": "warning", "table": "t_item_id", "message": "Row 42 accessed 5.5x above mean (count=11, mean=2.0)"}
```

## Tests

```bash
pytest tests/
```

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
  hooks.py                EBC hook attachment (gradients + access stats)
  stats.py                StatAccumulator ring buffer
  alerts.py               Alert dataclass
  log.py                  JSONL structured logger
  detectors/
    __init__.py            BaseDetector ABC
    access_frequency.py    Access concentration detection
    embedding_drift.py     Weight drift from reference snapshot
    temporal_access.py     Temporal access patterns (Jaccard + burst)
  experimental/            Not validated, may change or be removed
    detectors/
      gradient_anomaly.py       Z-score gradient spike detection
      gradient_distribution.py  Gradient shape analysis (kurtosis + concentration)
      tia.py                    Target Item Analysis detection
    defenses/
      __init__.py               BaseDefense ABC
      gradient_clip.py          Per-row gradient clipping
      row_freeze.py             Zero gradients on flagged rows
      interaction_filter.py     Batch-level item filtering
  evaluation/
    __init__.py
    harness.py             EvalRun + EvalResult metrics
    sensitivity.py         Parameter sweep analysis
    compare.py             Detector comparison framework
  examples/                Two-Tower and DLRM sample models
tests/
run_evaluation.py          Top-level evaluation script
eval_movielens.py          MovieLens-1M evaluation script
demo.py                    Detection + defense demo
notebooks/
  demo.ipynb               Jupyter notebook demo with plots
  validate_movielens.ipynb MovieLens-1M validation notebook
dlattack_research/
```

## License

[BSD-3-Clause](LICENSE)
