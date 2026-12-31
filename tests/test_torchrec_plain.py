"""The guard on real, unsharded TorchRec. Skipped where TorchRec is not installed."""
import pytest

pytest.importorskip("torchrec")

from embedguard import EmbedGuard  # noqa: E402
from embedguard.examples import build_ebc  # noqa: E402


def test_examples_use_real_torchrec():
    assert type(build_ebc(10, 20, 8)).__module__.startswith("torchrec.")


def test_guard_records_lookups_on_real_torchrec(small_model, sample_kjt, sample_labels):
    with EmbedGuard(small_model) as guard:
        loss, _ = small_model(sample_kjt, sample_labels)
        loss.backward()
        guard.step()

        assert guard.get_stats("t_item_id").get("n_accessed")[-1] == 3
        assert list(guard.get_stats("t_user_id").get("accessed_ids")[-1]) == [0, 1, 2]
        assert list(guard.get_stats("t_item_id").get("accessed_ids")[-1]) == [10, 20, 30]
        assert guard.get_stats("t_item_id").get("grad_norm")[-1] > 0


def test_guard_watches_every_table_of_a_real_collection():
    with EmbedGuard(build_ebc(10, 20, 8)) as guard:
        assert set(guard.summary()) == {"t_user_id", "t_item_id"}
