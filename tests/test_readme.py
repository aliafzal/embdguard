"""The README's first example must run exactly as written."""
import re
import subprocess
import sys
from pathlib import Path

from tests.helpers import examples

README = Path(__file__).resolve().parents[1] / "README.md"


def test_first_readme_example_runs(tmp_path):
    examples()
    block = re.search(r"^```python\n(.*?)^```", README.read_text(encoding="utf-8"), re.M | re.S)
    assert block, "README.md has no Python example"

    result = subprocess.run(
        [sys.executable, "-c", block.group(1)],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "alerts" in result.stdout
