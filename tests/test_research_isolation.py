"""The DLAttack replication must run without the package next to it."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_research_model_does_not_import_the_package():
    text = (ROOT / "dlattack_research/src/model.py").read_text()
    assert "src.models" not in text
    assert "sys.path" not in text
