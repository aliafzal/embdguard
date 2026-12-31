# Roadmap

The first stretch ends with release 0.1.0. Design: [`docs/design/2026-12-29-foundation.md`](design/2026-12-29-foundation.md).

Work goes in order. A step without a plan needs one, reviewed and merged, before any code is written for it.

| Step | Plan | Status |
|---|---|---|
| 1. Package, license, CI | [package-and-ci](plans/2026-12-29-package-and-ci.md), tasks 1-6 | Done |
| 2. Real TorchRec in CI | [package-and-ci](plans/2026-12-29-package-and-ci.md), task 7 | Done |
| 3. Observe sharded models | [sharded-observer](plans/2026-12-31-sharded-observer.md) | Done |
| 4a. Benchmark on synthetic data | [benchmark](plans/2026-12-31-benchmark.md) | Tasks 1 to 4 of 6 done |
| 4b. Yambda-50M loader and published results | To be written, once the dataset's documentation can be read | |
| 5a. New-account detector, measured against both baselines | [detectors](plans/2026-12-31-detectors.md) | Starts after step 4a |
| 5b. Drift detector | To be decided after step 5a | |
| 6. README from measured results, two-GPU check, release 0.1.0 | To be written | |

After 0.1.0: integrity-aware training, then the wider evaluation suite.
