"""PlainObserver: which lookups of an unsharded collection are recorded, and when."""
import pytest
import torch

from embedguard import EmbedGuard
from embedguard.detectors.access_frequency import AccessFrequencyDetector
from embedguard.experimental.detectors.temporal_access import TemporalAccessDetector
from embedguard.observe import PlainObserver

from tests.helpers import examples


def build_collection():
    """One table, `t`, looked up by two features."""
    ex = examples()
    return ex.EmbeddingBagCollection(
        tables=[
            ex.EmbeddingBagConfig(
                name="t", num_embeddings=10, embedding_dim=4, feature_names=["f0", "f1"]
            )
        ],
        device=torch.device("cpu"),
    )


def look_up(collection, f0, f1=()):
    """Look up two bags per feature: all the feature's rows, then none. Return a loss."""
    kjt = examples().KeyedJaggedTensor(
        keys=["f0", "f1"],
        values=torch.tensor([*f0, *f1], dtype=torch.long),
        lengths=torch.tensor([len(f0), 0, len(f1), 0]),
    )
    return collection(kjt).values().sum()


def rows_by_table(records):
    rows = {}
    for record in records:
        rows.setdefault(record.table, []).extend(record.rows.tolist())
    return rows


@pytest.fixture
def collection():
    return build_collection()


@pytest.fixture
def observer(collection):
    observer = PlainObserver(collection, ["t"])
    observer.attach()
    yield observer
    observer.detach()


def test_both_features_of_a_table_are_recorded(collection, observer):
    look_up(collection, f0=[1, 1, 2], f1=[9]).backward()
    assert rows_by_table(observer.collect()) == {"t": [1, 1, 2, 9]}


def test_eval_mode_is_not_recorded_even_with_gradients_on(collection, observer):
    collection.eval()
    look_up(collection, f0=[1]).backward()
    assert observer.collect() == []


def test_no_grad_is_not_recorded(collection, observer):
    with torch.no_grad():
        look_up(collection, f0=[1])
    look_up(collection, f0=[2]).backward()
    assert rows_by_table(observer.collect()) == {"t": [2]}


def test_overlapping_batches_land_in_their_own_step(collection, observer):
    first, second = look_up(collection, f0=[1]), look_up(collection, f0=[2])
    first.backward()
    assert rows_by_table(observer.collect()) == {"t": [1]}
    second.backward()
    assert rows_by_table(observer.collect()) == {"t": [2]}


def test_forward_without_backward_is_dropped(collection, observer):
    dropped = look_up(collection, f0=[1])
    look_up(collection, f0=[2]).backward()
    assert rows_by_table(observer.collect()) == {"t": [2]}
    assert observer.collect() == []
    dropped.backward()
    assert observer.collect() == []


def test_two_backward_passes_in_one_step_are_both_recorded(collection, observer):
    look_up(collection, f0=[1]).backward()
    look_up(collection, f0=[2]).backward()
    assert rows_by_table(observer.collect()) == {"t": [1, 2]}


def test_a_repeated_backward_pass_does_not_count_the_lookup_twice(collection, observer):
    loss = look_up(collection, f0=[1])
    loss.backward(retain_graph=True)
    assert rows_by_table(observer.collect()) == {"t": [1]}
    loss.backward()
    assert observer.collect() == []


def test_nothing_is_recorded_after_detach(collection, observer):
    pending = look_up(collection, f0=[1])
    observer.detach()
    pending.backward()
    look_up(collection, f0=[2]).backward()
    assert observer.collect() == []


def test_attaching_twice_records_each_lookup_once(collection, observer):
    observer.attach()
    look_up(collection, f0=[1]).backward()
    assert rows_by_table(observer.collect()) == {"t": [1]}


def test_guard_counts_every_feature_of_a_table(collection):
    with EmbedGuard(collection) as guard:
        look_up(collection, f0=[2, 1, 1], f1=[9]).backward()
        guard.step()
        stats = guard.get_stats("t")
        assert list(stats.get("accessed_ids")[-1]) == [1, 2, 9]
        assert stats.get("n_accessed")[-1] == 3
        assert stats.get("n_lookups")[-1] == 4
        assert guard.summary()["t"]["steps"] == 1


def test_a_step_without_a_completed_lookup_pushes_no_lookup_stats(collection, tmp_path):
    log_path = tmp_path / "log.jsonl"
    with EmbedGuard(collection, log_path=str(log_path)) as guard:
        look_up(collection, f0=[1]).backward()
        guard.step()
        look_up(collection, f0=[2])
        guard.step()
        for name in ("accessed_ids", "n_accessed", "n_lookups"):
            assert len(guard.get_stats("t").get(name)) == 1
    first, second = log_path.read_text().splitlines()
    assert '"n_lookups": 1.0' in first
    assert "n_lookups" not in second


@pytest.mark.parametrize("no_lookup", ["frozen", "eval", "no_backward"])
def test_detectors_ignore_steps_without_a_completed_lookup(collection, no_lookup):
    frequency = AccessFrequencyDetector(concentration_threshold=1.5, min_steps=1)
    temporal = TemporalAccessDetector(burst_window=3, min_steps=1)
    with EmbedGuard(collection) as guard:
        guard.add_detector(frequency).add_detector(temporal)
        look_up(collection, f0=[1, 2, 3]).backward()
        assert guard.step() == []
        look_up(collection, f0=[1, 4, 5]).backward()
        guard.step()
        counts = dict(frequency._access_counts["t"])
        history = list(temporal._top_k_history["t"])

        if no_lookup == "frozen":
            collection.requires_grad_(False)
        elif no_lookup == "eval":
            collection.eval()
        for _ in range(5):
            loss = look_up(collection, f0=[6])
            if no_lookup == "eval":
                loss.backward()
            assert guard.step() == []

        assert dict(frequency._access_counts["t"]) == counts == {1: 2, 2: 1, 3: 1, 4: 1, 5: 1}
        assert list(temporal._top_k_history["t"]) == history


def train(collection, guard, steps):
    """Run one guard step per list of rows, with no lookup for None. Return the alerts."""
    alerts = []
    for rows in steps:
        if rows is not None:
            look_up(collection, f0=rows).backward()
        alerts += guard.step()
    return alerts


def test_lookups_between_checks_reach_the_detectors(collection):
    # every check falls on a step that does not train the table
    frequency = AccessFrequencyDetector(concentration_threshold=1.5, min_steps=1)
    temporal = TemporalAccessDetector(burst_window=3, min_steps=1)
    with EmbedGuard(collection, check_interval=2) as guard:
        guard.add_detector(frequency).add_detector(temporal)
        alerts = train(collection, guard, [[7, 1], None, [7, 2], None, [7, 3], None])
    assert frequency._access_counts["t"] == {7: 3, 1: 1, 2: 1, 3: 1}
    assert {a.detector for a in alerts} == {"access_frequency", "temporal_access"}
    named = {a.details.get("hottest_row", a.details.get("row_id")) for a in alerts}
    assert named == {7}


@pytest.mark.parametrize("check_interval", [2, 3, 6])
def test_check_interval_does_not_change_what_the_detectors_have_seen(
    collection, check_interval
):
    steps = [[1, 7], [2, 7, 7], None, [3, 7], [7], [4, 5]]
    seen = []
    for interval in (1, check_interval):
        frequency, temporal = AccessFrequencyDetector(), TemporalAccessDetector()
        with EmbedGuard(collection, check_interval=interval) as guard:
            guard.add_detector(frequency).add_detector(temporal)
            train(collection, guard, steps)
        seen.append(
            (frequency._access_counts, temporal._prev_ids, temporal._top_k_history)
        )
    assert seen[0] == seen[1]
    assert seen[0][0]["t"][7] == 4


def test_a_check_reports_each_row_and_signal_once(collection):
    temporal = TemporalAccessDetector(burst_window=2, min_steps=1)
    with EmbedGuard(collection, check_interval=6) as guard:
        guard.add_detector(temporal)
        alerts = train(collection, guard, [[7]] * 6)
    assert sorted(a.details["signal"] for a in alerts) == ["burst", "jaccard"]


def test_overlap_between_checks_is_reported(collection):
    temporal = TemporalAccessDetector(min_steps=1)
    with EmbedGuard(collection, check_interval=4) as guard:
        guard.add_detector(temporal)
        alerts = train(collection, guard, [[1, 2], [1, 2], [3], [4]])
    assert [a.details["signal"] for a in alerts] == ["jaccard"]


def test_a_detector_run_by_hand_sees_each_lookup_once(collection):
    frequency, temporal = AccessFrequencyDetector(), TemporalAccessDetector()
    with EmbedGuard(collection, check_interval=4) as guard:
        for row in [1, 2, 3, 4, 5]:
            look_up(collection, f0=[row]).backward()
            guard.step()
            for detector in (frequency, temporal):
                guard.run_detector(detector)
                guard.run_detector(detector)
    assert frequency._access_counts["t"] == {1: 1, 2: 1, 3: 1, 4: 1, 5: 1}
    assert list(temporal._top_k_history["t"]) == [{1}, {2}, {3}, {4}, {5}]


def test_running_a_registered_detector_by_hand_neither_repeats_nor_takes_lookups(collection):
    by_hand, scheduled = AccessFrequencyDetector(), AccessFrequencyDetector()
    with EmbedGuard(collection, check_interval=4) as guard:
        guard.add_detector(by_hand).add_detector(scheduled)
        for step, row in enumerate([1, 2, 3, 4], start=1):
            look_up(collection, f0=[row]).backward()
            guard.step()
            if step == 2:
                guard.run_detector(by_hand)
                assert by_hand._access_counts["t"] == {1: 1, 2: 1}
                assert "t" not in scheduled._access_counts
    assert by_hand._access_counts["t"] == {1: 1, 2: 1, 3: 1, 4: 1}
    assert scheduled._access_counts["t"] == {1: 1, 2: 1, 3: 1, 4: 1}


def test_a_check_reports_the_highest_score(collection):
    temporal = TemporalAccessDetector(jaccard_threshold=0.2, min_steps=1)
    with EmbedGuard(collection, check_interval=4) as guard:
        guard.add_detector(temporal)
        alerts = train(collection, guard, [[1, 2, 3], [1, 2, 4], [1, 2, 4], [1, 2, 5]])
    assert [a.details["jaccard"] for a in alerts] == [1.0]


def test_reusing_the_batch_buffer_does_not_change_a_record(collection, observer):
    def batch(rows):
        return examples().KeyedJaggedTensor(
            keys=["f0", "f1"], values=torch.tensor(rows), lengths=torch.tensor([3, 0])
        )

    kjt = batch([1, 1, 2])
    collection(kjt).values().sum().backward()
    kjt.copy_(batch([7, 8, 9]))
    assert kjt.values().tolist() == [7, 8, 9]
    assert rows_by_table(observer.collect()) == {"t": [1, 1, 2]}


def test_guard_detach_leaves_no_hooks(collection):
    guard = EmbedGuard(collection)
    bag = collection.embedding_bags["t"]
    assert bag._forward_hooks and bag._backward_hooks
    guard.detach()
    assert not bag._forward_hooks and not bag._backward_hooks
