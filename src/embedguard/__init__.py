"""Watch TorchRec embedding tables during training and flag rows that look poisoned."""
from embedguard.alerts import Alert
from embedguard.detectors import BaseDetector
from embedguard.errors import UnobservableTableError
from embedguard.guard import EmbedGuard

__version__ = "0.1.0.dev0"

__all__ = ["Alert", "BaseDetector", "EmbedGuard", "UnobservableTableError", "__version__"]
