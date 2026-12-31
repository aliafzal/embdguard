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


def test_unvalidated_parts_live_in_experimental():
    import importlib.util

    detectors = (
        "embedding_drift", "gradient_anomaly", "gradient_distribution", "temporal_access", "tia"
    )
    for name in detectors:
        assert importlib.util.find_spec(f"embedguard.experimental.detectors.{name}")
        assert not importlib.util.find_spec(f"embedguard.detectors.{name}")
    for name in ("gradient_clip", "row_freeze", "interaction_filter"):
        assert importlib.util.find_spec(f"embedguard.experimental.defenses.{name}")
        assert not (ROOT / f"src/embedguard/defenses/{name}.py").exists()


def test_supported_code_does_not_import_experimental():
    package = ROOT / "src/embedguard"
    for path in package.rglob("*.py"):
        if "experimental" not in path.relative_to(package).parts:
            assert not re.search(r"^\s*(from|import) .*\bexperimental\b", path.read_text(), re.M), path
