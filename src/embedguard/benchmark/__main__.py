"""Run the benchmark: python -m embedguard.benchmark --data synthetic --out results/

It writes results.json, which holds every number, and report.md. The same seed and versions give
the same files, whatever the number of processes.
"""
from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from .report import render
from .run import DEFAULT, QUICK, run

PACKAGES = ("embedguard", "numpy", "torch", "torchrec", "fbgemm-gpu")


def _jobs(text: str) -> int:
    jobs = int(text)
    if jobs < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return jobs


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m embedguard.benchmark",
        description="Measure how many attacked items each detector finds, and whether the "
        "attacks work. Needs TorchRec.",
    )
    parser.add_argument("--data", choices=["synthetic"], default="synthetic")
    parser.add_argument("--out", type=Path, default=Path("results"), help="folder for the results")
    parser.add_argument("--seed", type=int, default=0, help="for the attacks and the intervals")
    parser.add_argument(
        "--jobs", type=_jobs, default=1, help="streams to run at the same time, one core each"
    )
    parser.add_argument(
        "--quick", action="store_true", help="two small streams, to check that everything works"
    )
    options = parser.parse_args(arguments)

    import embedguard.examples  # noqa: F401  explains a missing TorchRec before the long run

    options.out.mkdir(parents=True, exist_ok=True)
    configuration = QUICK if options.quick else DEFAULT
    results = {
        "data": options.data,
        "quick": options.quick,
        "seed": options.seed,
        "versions": {
            "python": platform.python_version(),
            **{name: metadata.version(name) for name in PACKAGES},
        },
        "configuration": asdict(configuration),
        **run(configuration, options.seed, options.jobs),
    }
    text = json.dumps(results, indent=1, allow_nan=False)
    (options.out / "results.json").write_text(text + "\n", encoding="utf-8")
    (options.out / "report.md").write_text(render(results), encoding="utf-8")
    print(f"Wrote {options.out / 'results.json'} and {options.out / 'report.md'}")


if __name__ == "__main__":
    main()
