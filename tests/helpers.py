"""Helpers shared by the tests."""
import pytest


def examples():
    """Return embedguard.examples, or skip the calling test if TorchRec does not load."""
    return pytest.importorskip("embedguard.examples", exc_type=ImportError)
