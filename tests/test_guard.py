"""End-to-end tests for EmbedGuard orchestrator."""
import os
import json
import tempfile
import torch
import pytest
from embedguard.guard import EmbedGuard
from embedguard.detectors import BaseDetector
from embedguard.experimental.detectors.gradient_anomaly import GradientAnomalyDetector
from embedguard.detectors.access_frequency import AccessFrequencyDetector


def test_guard_attaches_to_model(small_model):
    guard = EmbedGuard(small_model)
    assert len(guard._hooks_list) > 0
    assert len(guard._table_stats) > 0
    guard.detach()


def test_guard_rejects_model_without_ebc():
    model = torch.nn.Linear(10, 5)
    with pytest.raises(ValueError, match="No EmbeddingBagCollection"):
        EmbedGuard(model)


def test_step_collects_stats(small_model, sample_kjt, sample_labels):
    guard = EmbedGuard(small_model)

    loss, _ = small_model(sample_kjt, sample_labels)
    loss.backward()
    alerts = guard.step()

    assert guard.step_count == 1
    # Check stats were collected for at least one table
    for tname, acc in guard._table_stats.items():
        if len(acc.get("grad_norm")) > 0:
            assert acc.get("grad_norm")[-1] > 0

    guard.detach()


def test_detector_integration(small_model, sample_kjt, sample_labels):
    """Run enough steps with a low min_steps detector to trigger checks."""
    guard = EmbedGuard(small_model)
    guard.add_detector(GradientAnomalyDetector(min_steps=3, threshold_z=100.0))

    for _ in range(5):
        loss, _ = small_model(sample_kjt, sample_labels)
        loss.backward()
        alerts = guard.step()

    # With threshold_z=100.0, no alerts expected on normal training
    assert isinstance(alerts, list)
    guard.detach()


def test_add_detector_chaining(small_model):
    guard = EmbedGuard(small_model)
    result = guard.add_detector(GradientAnomalyDetector())
    assert result is guard  # returns self for chaining
    guard.detach()


def test_summary(small_model, sample_kjt, sample_labels):
    guard = EmbedGuard(small_model)
    for _ in range(3):
        loss, _ = small_model(sample_kjt, sample_labels)
        loss.backward()
        guard.step()

    summary = guard.summary()
    assert isinstance(summary, dict)
    for tname, info in summary.items():
        assert "steps" in info
        assert "stats" in info

    guard.detach()


def test_context_manager(small_model, sample_kjt, sample_labels):
    with EmbedGuard(small_model) as guard:
        loss, _ = small_model(sample_kjt, sample_labels)
        loss.backward()
        guard.step()
    # After exit, hooks should be detached
    assert len(guard._hooks_list) == 0


def test_logging(small_model, sample_kjt, sample_labels):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        log_path = f.name

    try:
        guard = EmbedGuard(small_model, log_path=log_path)
        loss, _ = small_model(sample_kjt, sample_labels)
        loss.backward()
        guard.step()
        guard.detach()

        with open(log_path) as f:
            lines = [json.loads(line) for line in f if line.strip()]
        assert len(lines) > 0
        assert lines[0]["type"] == "stats"
    finally:
        os.unlink(log_path)


def test_get_stats(small_model, sample_kjt, sample_labels):
    guard = EmbedGuard(small_model)
    loss, _ = small_model(sample_kjt, sample_labels)
    loss.backward()
    guard.step()

    # Should be able to get stats for known table names
    for tname in guard._table_stats:
        acc = guard.get_stats(tname)
        assert acc is guard._table_stats[tname]

    guard.detach()


def test_check_interval(small_model, sample_kjt, sample_labels):
    """Detectors should only run every check_interval steps."""
    guard = EmbedGuard(small_model, check_interval=3)
    det = GradientAnomalyDetector(min_steps=1, threshold_z=0.001)
    guard.add_detector(det)

    all_alerts = []
    for i in range(6):
        loss, _ = small_model(sample_kjt, sample_labels)
        loss.backward()
        alerts = guard.step()
        if alerts:
            all_alerts.append(guard.step_count)

    # Detectors only checked at steps 3, 6 (every check_interval=3)
    for step in all_alerts:
        assert step % 3 == 0

    guard.detach()


class PairCollector(BaseDetector):
    """Keeps what the guard hands over at each check, and raises if it is told of an error."""

    needs = frozenset({"pairs"})
    name = "collector"

    def __init__(self, table="t_item_id"):
        self.table = table
        self.received = []

    def add_pairs(self, step, users, rows, error=None):
        if error is not None:
            raise RuntimeError(error)
        self.received.append((step, users.tolist(), rows.tolist()))

    def check(self, step, table_stats, model):
        return []


def test_pairs_reach_the_detector_at_each_check(small_model):
    detector = PairCollector()
    guard = EmbedGuard(small_model, check_interval=2).add_detector(detector)
    users, rows = torch.tensor([1, 2]), torch.tensor([5, 6], dtype=torch.int32)
    guard.record_pairs("t_item_id", users, rows)
    users.fill_(9), rows.fill_(9)  # the caller may reuse the batch's memory
    guard.record_pairs("t_item_id", torch.tensor([3]), torch.tensor([99]))
    guard.record_pairs("t_user_id", users, rows)  # nobody needs these
    guard.step()
    assert detector.received == []
    guard.record_pairs("t_item_id", torch.tensor([]), torch.tensor([]))
    guard.step()
    assert detector.received == [(2, [1, 2, 3], [5, 6, 99])]
    for _ in range(2):
        guard.record_pairs("t_item_id", torch.tensor([4]), torch.tensor([0]))
        guard.step()
    assert detector.received[1:] == [(4, [4, 4], [0, 0])]


def test_missing_record_pairs_raises_at_the_next_check(small_model):
    detector = PairCollector()
    guard = EmbedGuard(small_model, check_interval=3).add_detector(detector)

    def step(record=True):
        if record:
            guard.record_pairs("t_item_id", torch.tensor([1]), torch.tensor([2]))
        return guard.step()

    step(), step(record=False)
    with pytest.raises(RuntimeError, match="t_item_id.*record_pairs.*step 2"):
        step()
    # The pairs of that interval are gone, and the next one starts afresh
    step(), step(), step()
    assert detector.received == [(6, [1, 1, 1], [2, 2, 2])]


@pytest.mark.parametrize("table, users, rows, message", [
    ("t_item_id", [1, 2], [1], "same length"),
    ("t_item_id", [1.0], [1], "integers"),
    ("t_item_id", [-1], [1], "negative"),
    ("t_item_id", [1], [100], "t_item_id has 100 rows.*100"),
    ("t_user_id", [1], [50], "t_user_id has 50 rows"),
    ("t_other", [1], [1], "t_other"),
])
def test_bad_pairs_raise_at_once_on_a_plain_model(small_model, table, users, rows, message):
    guard = EmbedGuard(small_model)
    with pytest.raises(ValueError, match=message):
        guard.record_pairs(table, torch.tensor(users), torch.tensor(rows))


def test_detector_of_pairs_needs_a_watched_table(small_model):
    guard = EmbedGuard(small_model, table_names=["t_user_id"])
    with pytest.raises(ValueError, match="t_item_id.*not watched"):
        guard.add_detector(PairCollector())
    guard.step()  # it was not added


def test_detector_of_pairs_cannot_run_without_being_added(small_model):
    guard, detector = EmbedGuard(small_model), PairCollector()
    with pytest.raises(ValueError, match="add_detector"):
        guard.run_detector(detector)
    assert guard.add_detector(detector).run_detector(detector) == []
