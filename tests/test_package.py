"""The package's public surface, and no leftovers from its old layout."""
import re
import subprocess
from pathlib import Path

from embedguard.log import JSONLLogger

ROOT = Path(__file__).resolve().parents[1]


def tracked_python_files(exclude):
    names = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    assert names, "git ls-files found no Python files"
    return [ROOT / n for n in names if not n.startswith(exclude + "/")]


def test_public_names():
    import embedguard

    assert {"EmbedGuard", "Alert", "BaseDetector", "__version__"} <= set(embedguard.__all__)
    assert all(hasattr(embedguard, name) for name in embedguard.__all__)


def test_no_old_imports_remain():
    # Only dlattack_research has a `src` package now. eval_movielens.py imports four of its modules.
    old = re.compile(r"^\s*(from|import) src\b(?!\.(dataset|train|attack|evaluate)\b)", re.M)
    for path in tracked_python_files(exclude="dlattack_research"):
        assert not old.search(path.read_text()), path


def test_log_path_creates_missing_folder(tmp_path):
    JSONLLogger(str(tmp_path / "new" / "log.jsonl")).close()
    assert (tmp_path / "new" / "log.jsonl").exists()
