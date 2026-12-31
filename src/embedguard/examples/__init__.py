"""
embedguard.examples — Sample TorchRec models. Importing them needs TorchRec.

Usage:
    from embedguard.examples import TwoTower, DLRM, build_ebc, make_kjt
"""
from .common import (
    EmbeddingBagConfig,
    EmbeddingBagCollection,
    KeyedJaggedTensor,
    build_ebc,
    make_kjt,
    _build_mlp,
)
from .two_tower import TwoTower, TwoTowerTrainTask, make_optimizer
from .dlrm import DLRM, DLRMTrainTask, make_dlrm_optimizer
