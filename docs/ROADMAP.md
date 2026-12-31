# Roadmap

The first stretch ends with release 0.1.0. Design: [`docs/design/2026-12-29-foundation.md`](design/2026-12-29-foundation.md).

Work goes in order. A step without a plan needs one, reviewed and merged, before any code is written for it.

| Step | Plan | Status |
|---|---|---|
| 1. Package, license, CI | [package-and-ci](plans/2026-12-29-package-and-ci.md), tasks 1-6 | Done |
| 2. Real TorchRec in CI | [package-and-ci](plans/2026-12-29-package-and-ci.md), task 7 | Done |
| 3. Observe sharded models | [sharded-observer](plans/2026-12-31-sharded-observer.md) | Done |
| 4a. Benchmark on synthetic data | [benchmark](plans/2026-12-31-benchmark.md) | Done |
| 4b. Yambda-50M loader and published results | To be written, once the dataset's documentation can be read | Waits for access to `huggingface.co` |
| 5a. New-account detector, measured against both baselines | [detectors](plans/2026-12-31-detectors.md) | Done |
| 5b. Drift detector | [Not in 0.1.0](research/drift.md). Decide again on real data, after step 4b | Done |
| 6a. Two-GPU check, drift detector to `experimental` | [release-preparation](plans/2026-12-31-release-preparation.md) | Waits for the owner to run [the notebook](../kaggle/two-gpu-check/README.md). Task 2b is open |
| 6b. README from measured results, release 0.1.0 | To be written after step 4b | |

After 0.1.0: integrity-aware training, then the wider evaluation suite.
