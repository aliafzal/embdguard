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
