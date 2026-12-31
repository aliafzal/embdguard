"""Shared model utilities: build_ebc(), make_kjt(), _build_mlp()."""
import torch
import torch.nn as nn

from embedguard._torchrec import torchrec_import_error

try:
    from torchrec.modules.embedding_configs import EmbeddingBagConfig
    from torchrec.modules.embedding_modules import EmbeddingBagCollection
    from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
except (ImportError, OSError) as error:
    raise torchrec_import_error(error) from error


# ── Shared builders ─────────────────────────────────────────────────────

def build_ebc(
    n_users: int,
    n_items: int,
    embedding_dim: int,
    device: torch.device = None,
) -> EmbeddingBagCollection:
    """Construct a single EBC with user and item embedding tables."""
    if device is None:
        device = torch.device("cpu")
    return EmbeddingBagCollection(
        tables=[
            EmbeddingBagConfig(
                name="t_user_id",
                num_embeddings=n_users,
                embedding_dim=embedding_dim,
                feature_names=["user_id"],
            ),
            EmbeddingBagConfig(
                name="t_item_id",
                num_embeddings=n_items,
                embedding_dim=embedding_dim,
                feature_names=["item_id"],
            ),
        ],
        device=device,
    )


def make_kjt(user_ids: torch.Tensor, item_ids: torch.Tensor) -> KeyedJaggedTensor:
    """Build a KeyedJaggedTensor from user and item ID tensors.

    Each ID is a single-element bag (length=1), so offsets is [0, 1, 2, ...].
    """
    n = len(user_ids)
    values = torch.cat([user_ids, item_ids])
    offsets = torch.arange(2 * n + 1, dtype=torch.long, device=user_ids.device)
    return KeyedJaggedTensor(
        keys=["user_id", "item_id"],
        values=values,
        offsets=offsets,
    )


def _build_mlp(in_dim: int, layer_sizes: list) -> nn.Sequential:
    layers = []
    cur = in_dim
    for h in layer_sizes:
        layers += [nn.Linear(cur, h), nn.ReLU()]
        cur = h
    return nn.Sequential(*layers)
