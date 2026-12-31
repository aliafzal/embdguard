"""The sharded example must run under torchrun, as its docstring says."""
import os
import re
import subprocess
import sys
from pathlib import Path

from tests.helpers import examples

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sharded.py"


def test_sharded_example_runs(tmp_path):
    examples()
    result = subprocess.run(
        [
            sys.executable, "-m", "torch.distributed.run",  # what torchrun runs
            "--standalone", "--nproc_per_node", "2", str(EXAMPLE),
        ],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},  # the same run on every machine
    )
    assert result.returncode == 0, result.stderr
    # One line, because only rank 0 prints
    assert len(re.findall(r"^\d+ alerts in 30 steps on 2 ranks$", result.stdout, re.M)) == 1, (
        result.stdout
    )
    # Says what it ran on, so that a run on the CPU cannot pass for one on GPUs
    assert re.findall(r"^Backend .*$", result.stdout, re.M) == ["Backend gloo, device cpu"]
