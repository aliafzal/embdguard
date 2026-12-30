"""
embedguard.examples — Re-exports all public model names.

Usage:
    from embedguard.examples import TwoTower, DLRM, build_ebc, make_kjt
"""
from .common import (
    EmbeddingBagConfig,
    EmbeddingBagCollection,
    KeyedJaggedTensor,
    _TORCHREC_AVAILABLE,
    build_ebc,
    make_kjt,
    _build_mlp,
)
from .two_tower import TwoTower, TwoTowerTrainTask, make_optimizer
from .dlrm import DLRM, DLRMTrainTask, make_dlrm_optimizer
