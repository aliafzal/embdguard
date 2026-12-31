"""The guard refuses models it cannot observe, instead of silently reporting no alerts."""
import pytest
import torch
import torch.nn as nn

from embedguard import EmbedGuard, UnobservableTableError

from tests.helpers import examples


class OtherCollection(nn.Module):
    """Has embedding_bags like TorchRec's collections, but holds placeholders that never run."""

    def __init__(self, *table_names):
        super().__init__()
        self.embedding_bags = nn.ModuleDict()
        for name in table_names or ("t_item_id",):
            placeholder = nn.Module()
            placeholder.register_parameter("weight", nn.Parameter(torch.zeros(4, 2)))
            self.embedding_bags[name] = placeholder


def build_ebc(*args):
    return examples().build_ebc(*args)


def hook_count(model):
    return sum(
        len(m._forward_pre_hooks) + len(m._forward_hooks) + len(m._backward_hooks)
        for m in model.modules()
    )


def test_a_collection_that_is_not_from_torchrec_is_refused():
    with pytest.raises(UnobservableTableError, match="t_item_id"):
        EmbedGuard(OtherCollection())


def test_a_lookalike_with_real_embedding_bags_is_refused_too():
    model = OtherCollection()
    model.embedding_bags["t_real"] = nn.EmbeddingBag(4, 2)
    with pytest.raises(UnobservableTableError, match="t_real"):
        EmbedGuard(model)


def test_error_names_every_unobservable_table_and_the_reason():
    model = nn.ModuleList([OtherCollection("t_a", "t_b"), OtherCollection("t_c")])
    with pytest.raises(UnobservableTableError) as error:
        EmbedGuard(model)
    for text in ("t_a", "t_b", "t_c", "is not a TorchRec EmbeddingBagCollection"):
        assert text in str(error.value)


def test_only_selected_tables_are_checked():
    model = nn.ModuleList([build_ebc(5, 5, 4), OtherCollection("t_other")])
    with pytest.raises(UnobservableTableError, match="t_other"):
        EmbedGuard(model)
    with EmbedGuard(model, table_names=["t_item_id"]) as guard:
        assert list(guard.summary()) == ["t_item_id"]


def test_unknown_table_name_is_refused():
    with pytest.raises(ValueError, match="t_missing"):
        EmbedGuard(build_ebc(5, 5, 4), table_names=["t_item_id", "t_missing"])


def test_refused_model_is_left_untouched(tmp_path):
    model = nn.ModuleList([build_ebc(5, 5, 4), OtherCollection("t_other")])
    log_path = tmp_path / "log.jsonl"
    with pytest.raises(UnobservableTableError):
        EmbedGuard(model, log_path=str(log_path))
    assert hook_count(model) == 0
    assert not log_path.exists()


def test_duplicate_table_names_are_refused():
    model = nn.ModuleList([build_ebc(5, 5, 4), build_ebc(5, 5, 4)])
    with pytest.raises(ValueError, match="t_user_id"):
        EmbedGuard(model)
    assert hook_count(model) == 0


def test_duplicate_name_is_allowed_when_not_selected():
    extra = build_ebc(5, 5, 4)
    extra.embedding_bags["t_extra"] = nn.EmbeddingBag(5, 4)
    model = nn.ModuleList([build_ebc(5, 5, 4), extra])
    with EmbedGuard(model, table_names=["t_extra"]) as guard:
        assert list(guard.summary()) == ["t_extra"]


def test_one_collection_used_in_two_places_is_not_a_duplicate():
    ebc = build_ebc(5, 5, 4)
    with EmbedGuard(nn.ModuleList([ebc, ebc])) as guard:
        assert set(guard.summary()) == {"t_user_id", "t_item_id"}


def feature_processed(ebc=None):
    """A feature-processed collection. It weights the rows of a bag, and keeps their numbers."""
    from torchrec.modules.feature_processor_ import PositionWeightedModule
    from torchrec.modules.fp_embedding_modules import FeatureProcessedEmbeddingBagCollection

    ex = examples()
    ebc = ebc or ex.EmbeddingBagCollection(
        tables=[
            ex.EmbeddingBagConfig(
                name="t_item_id", num_embeddings=5, embedding_dim=4, feature_names=["item_id"]
            )
        ],
        is_weighted=True,
    )
    return FeatureProcessedEmbeddingBagCollection(
        ebc, {"item_id": PositionWeightedModule(max_feature_length=3)}
    )


def dlrm(cls=None):
    examples()  # skips the test if TorchRec does not load
    from torchrec.models.dlrm import DLRM

    return (cls or DLRM)(
        embedding_bag_collection=build_ebc(5, 5, 4),
        dense_in_features=2,
        dense_arch_layer_sizes=[4],
        over_arch_layer_sizes=[4, 1],
    )


def managed_collision(cls=None):
    """Replaces the IDs of both tables before looking them up."""
    examples()  # skips the test if TorchRec does not load
    from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingBagCollection
    from torchrec.modules.mc_modules import (
        LFU_EvictionPolicy, ManagedCollisionCollection, MCHManagedCollisionModule
    )

    ebc = build_ebc(5, 5, 4)
    configs = ebc.embedding_bag_configs()
    modules = {
        config.name: MCHManagedCollisionModule(
            zch_size=config.num_embeddings,
            device=torch.device("cpu"),
            eviction_policy=LFU_EvictionPolicy(),
            eviction_interval=1,
            input_hash_size=1000,
        )
        for config in configs
    }
    return (cls or ManagedCollisionEmbeddingBagCollection)(
        ebc, ManagedCollisionCollection(modules, configs)
    )


class OwnModel(nn.Module):
    """A user's model, which holds modules at `inner` and `other`."""

    def __init__(self, inner, other=None):
        super().__init__()
        self.inner = inner
        self.other = other


def test_accepted_models_stay_accepted():
    examples()
    from torchrec.models.dlrm import DLRM

    class OwnDLRM(DLRM):
        pass

    for model in (
        build_ebc(5, 5, 4),
        OwnModel(build_ebc(5, 5, 4)),
        OwnModel(feature_processed()),
        dlrm(),
        dlrm(OwnDLRM),
        OwnModel(build_ebc(5, 5, 4), other=nn.Embedding(5, 4)),  # not checked, by design
    ):
        with EmbedGuard(model) as guard:
            assert "t_item_id" in guard.summary()


def test_managed_collision_is_refused():
    model = OwnModel(managed_collision(), other=nn.EmbeddingBag(5, 4))
    for table_names in (None, ["t_item_id"]):
        with pytest.raises(UnobservableTableError) as error:
            EmbedGuard(model, table_names=table_names)
        for text in ("t_item_id", "inner", "ManagedCollisionEmbeddingBagCollection"):
            assert text in str(error.value)
        assert ("t_user_id" in str(error.value)) == (table_names is None)
    assert hook_count(model) == 0


def test_a_renumbered_table_that_is_not_selected_does_not_matter():
    model = nn.ModuleList([managed_collision(), feature_processed()])
    model[1]._embedding_bag_collection.embedding_bags["t_plain"] = nn.EmbeddingBag(5, 4)
    with EmbedGuard(model, table_names=["t_plain"]) as guard:
        assert list(guard.summary()) == ["t_plain"]


def test_itep_is_refused():
    examples()
    from torchrec.modules.itep_embedding_modules import ITEPEmbeddingBagCollection
    from torchrec.modules.itep_modules import GenericITEPModule

    itep = GenericITEPModule({"t_user_id": 10, "t_item_id": 10}, enable_pruning=False)
    model = ITEPEmbeddingBagCollection(build_ebc(5, 5, 4), itep)
    with pytest.raises(UnobservableTableError, match="t_item_id.*ITEPEmbeddingBagCollection"):
        EmbedGuard(model)


def test_unknown_torchrec_wrapper_is_refused():
    wrapper = type("NewWrapper", (OwnModel,), {"__module__": "torchrec.new"})
    with pytest.raises(UnobservableTableError, match="t_item_id.*NewWrapper"):
        EmbedGuard(OwnModel(wrapper(build_ebc(5, 5, 4))))
    # A wrapper that only stands beside the collection does not matter
    with EmbedGuard(OwnModel(build_ebc(5, 5, 4), other=wrapper(nn.Linear(2, 2)))):
        pass


def test_user_subclass_of_a_renumbering_module_is_refused():
    examples()
    from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingBagCollection

    class OwnManagedCollision(ManagedCollisionEmbeddingBagCollection):
        pass

    with pytest.raises(UnobservableTableError, match="t_item_id.*OwnManagedCollision"):
        EmbedGuard(managed_collision(OwnManagedCollision))


def test_inheriting_an_accepted_class_does_not_excuse_a_renumbering_one():
    examples()
    from torchrec.modules.fp_embedding_modules import FeatureProcessedEmbeddingBagCollection
    from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingBagCollection

    class Both(FeatureProcessedEmbeddingBagCollection, ManagedCollisionEmbeddingBagCollection):
        def __init__(self):
            nn.Module.__init__(self)
            self.inner = build_ebc(5, 5, 4)

    with pytest.raises(UnobservableTableError, match="t_item_id.*Both, a ManagedCollision"):
        EmbedGuard(Both())


@pytest.mark.parametrize(
    "other", ["EmbeddingCollection", "FusedEmbeddingCollection", "nn.EmbeddingBag"]
)
def test_unwatched_tables_are_refused_unless_tables_are_named(other):
    examples()
    from torchrec.modules.embedding_configs import EmbeddingConfig
    from torchrec.modules.embedding_modules import EmbeddingCollection
    from torchrec.modules.fused_embedding_modules import FusedEmbeddingCollection

    tables = [EmbeddingConfig(name="t_c", num_embeddings=5, embedding_dim=4, feature_names=["c"])]
    build = {
        "EmbeddingCollection": lambda: EmbeddingCollection(tables=tables),
        # It does not support the CPU
        "FusedEmbeddingCollection": lambda: FusedEmbeddingCollection(
            tables=tables,
            optimizer_type=torch.optim.SGD,
            optimizer_kwargs={"lr": 0.1},
            device=torch.device("meta"),
        ),
        "nn.EmbeddingBag": lambda: nn.EmbeddingBag(5, 4),
    }
    model = OwnModel(build_ebc(5, 5, 4), other=nn.Sequential(build[other]()))
    with pytest.raises(UnobservableTableError, match=r"other\.0") as error:
        EmbedGuard(model)
    assert "table_names" in str(error.value)
    assert "inner" not in str(error.value)
    assert hook_count(model) == 0
    with EmbedGuard(model, table_names=["t_user_id", "t_item_id"]) as guard:
        assert set(guard.summary()) == {"t_user_id", "t_item_id"}
