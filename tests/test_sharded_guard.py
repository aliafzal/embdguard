"""EmbedGuard on sharded models, on several processes.

The functions named `check_*` run on every rank. pytest does not rewrite their
assertions, so they carry their own messages.
"""
import torch.nn as nn

from embedguard import EmbedGuard, UnobservableTableError
from embedguard.detectors.access_frequency import AccessFrequencyDetector
from embedguard.experimental.defenses.gradient_clip import GradientClipDefense
from embedguard.experimental.defenses.interaction_filter import InteractionFilterDefense
from embedguard.experimental.defenses.row_freeze import RowFreezeDefense
from embedguard.experimental.detectors.embedding_drift import EmbeddingDriftDetector
from embedguard.experimental.detectors.gradient_anomaly import GradientAnomalyDetector
from embedguard.experimental.detectors.gradient_distribution import GradientDistributionDetector
from embedguard.experimental.detectors.temporal_access import TemporalAccessDetector

from tests.helpers import examples
from tests.sharded import build_sharded, expect, expect_error, look_up, run_ranks


def other_sharded():
    """A sharded module that is neither a collection nor a wrapper of one."""
    from torchrec.distributed.types import ShardedModule

    # Leave out the abstract methods, which the guard never calls
    init = {"__init__": lambda self: nn.Module.__init__(self)}
    cls = type("OtherSharded", (ShardedModule,), init)
    cls.__abstractmethods__ = frozenset()
    return cls()


def counts_of_last_step(guard):
    """Return {(table, row): lookups over all ranks}, as this rank sees it."""
    return {
        (table, int(row)): int(count)
        for table in guard.summary()
        for stats in [guard.get_stats(table)]
        for row, count in zip(stats.get("accessed_ids")[-1], stats.get("row_counts")[-1])
    }


def check_lookups_reach_the_guard(rank):
    for sharding in ("table_wise", "row_wise", "data_parallel"):
        model = build_sharded(sharding)
        with EmbedGuard(model) as guard:
            expect(list(guard.summary()), ["t_a", "t_b"], f"{sharding}: watched tables")
            look_up(model, f0=[1, 1, 9], f1=[3]).backward()
            guard.step()
            expect(
                guard.get_stats("t_a").get("n_lookups").tolist(), [8], f"{sharding}: lookups"
            )
            expect(
                counts_of_last_step(guard),
                {("t_a", 1): 4, ("t_a", 3): 2, ("t_a", 9): 2, ("t_b", 3): 2},
                f"{sharding}: rows",
            )

    with EmbedGuard(build_sharded("row_wise"), table_names=["t_b"]) as guard:
        expect(list(guard.summary()), ["t_b"], "one selected table")
    expect_error(ValueError, ["t_missing"], lambda: EmbedGuard(model, table_names=["t_missing"]))


def test_lookups_of_a_sharded_model_reach_the_guard():
    run_ranks(check_lookups_reach_the_guard, 2, 2)


def check_modules_around_a_sharded_collection(rank):
    model = build_sharded("row_wise", feature_processed=True)
    with EmbedGuard(model) as guard:
        look_up(model, f0=[1, 1, 9], f1=[3]).backward()
        guard.step()
        expect(
            counts_of_last_step(guard),
            {("t_a", 1): 4, ("t_a", 3): 2, ("t_a", 9): 2, ("t_b", 3): 2},
            "feature-processed: rows",
        )

    wrapper = type("NewWrapper", (nn.Sequential,), {"__module__": "torchrec.new"})
    expect_error(
        UnobservableTableError, ["t_a", "t_b", "NewWrapper"], lambda: EmbedGuard(wrapper(model))
    )

    # A sharded module of another kind holds tables that nobody watches
    other = nn.ModuleDict({"watched": build_sharded("row_wise"), "other": other_sharded()})
    expect_error(UnobservableTableError, ["other", "table_names"], lambda: EmbedGuard(other))
    EmbedGuard(other, table_names=["t_a"]).detach()


def test_modules_around_a_sharded_collection():
    run_ranks(check_modules_around_a_sharded_collection, 2, 2)


def check_a_refused_model_is_left_untouched(rank):
    model = build_sharded("row_wise")
    collection = model.module[0]
    collection._embedding_bag_configs[1].use_virtual_table = True
    expect_error(ValueError, ["t_b", "virtual"], lambda: EmbedGuard(model))
    hooks = [len(lookup._forward_hooks) for lookup in collection._lookups]
    expect(hooks, [0] * len(hooks), "hooks after a refusal")


def test_a_refused_sharded_model_is_left_untouched():
    run_ranks(check_a_refused_model_is_left_untouched, 2, 2)


def check_what_needs_weights_or_gradients_is_refused(rank):
    from embedguard.experimental.detectors.tia import TIADetector  # needs pandas

    model = build_sharded("row_wise")
    weights = [EmbeddingDriftDetector(), TIADetector(watch_items=[1], train_df=None)]
    gradients = [GradientAnomalyDetector(), GradientDistributionDetector()]
    with EmbedGuard(model) as guard:
        for need, detectors in (("weights", weights), ("gradients", gradients)):
            for detector in detectors:
                for use in (guard.add_detector, guard.run_detector):
                    words = [detector.name, need, "sharded"]
                    expect_error(ValueError, words, lambda: use(detector))
        for defense in (GradientClipDefense(), RowFreezeDefense(), InteractionFilterDefense()):
            expect_error(ValueError, [defense.name, "sharded"], lambda: guard.add_defense(defense))

        guard.add_detector(AccessFrequencyDetector()).add_detector(TemporalAccessDetector())
        look_up(model, f0=[1]).backward()
        expect(guard.step(), [], "no refused detector or defense was added")

    # Also when the guard watches only the unsharded collection of the model
    mixed = nn.ModuleDict({"sharded": model, "plain": examples().build_ebc(5, 5, 4)})
    with EmbedGuard(mixed, table_names=["t_item_id"]) as guard:
        expect_error(ValueError, ["weights"], lambda: guard.add_detector(weights[0]))


def test_drift_gradient_detectors_and_defenses_are_refused_on_a_sharded_model():
    run_ranks(check_what_needs_weights_or_gradients_is_refused, 2, 2)
