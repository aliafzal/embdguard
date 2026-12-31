"""Hook attachment for TorchRec EmbeddingBagCollection modules.

Attaches backward hooks to the nn.EmbeddingBag modules inside an EBC, for the
experimental gradient detectors. Lookups are recorded in observe.py.
"""
import warnings
import torch
import torch.nn as nn


class EBCHooks:
    """Captures per-step gradient statistics via PyTorch hooks.

    Hooks are attached to each nn.EmbeddingBag inside the EBC's
    ``embedding_bags`` ModuleDict. Statistics are buffered internally
    and harvested via ``collect()``.

    Captured stats per table per step:
        grad_norm:          L2 norm of gradient on embedding output
        grad_max:           max absolute gradient value
        grad_kurtosis:      excess kurtosis of the per-row gradient norms
        grad_concentration: largest per-row gradient norm divided by the median
    """

    def __init__(self, ebc, table_names: list[str] | None = None):
        self._ebc = ebc
        self._table_names = table_names or list(ebc.embedding_bags.keys())
        self._handles: list = []
        self._backward_buffers: dict[str, dict] = {}
        self._attached = False

    def attach(self) -> None:
        if self._attached:
            return
        for name in self._table_names:
            eb = self._ebc.embedding_bags[name]
            self._backward_buffers[name] = {}

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                bwd_handle = eb.register_full_backward_hook(
                    self._make_backward_hook(name)
                )
            self._handles.append(bwd_handle)

        self._attached = True

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._backward_buffers.clear()
        self._attached = False

    def collect(self) -> dict[str, dict]:
        """Harvest stats from the last forward+backward pass.

        Returns {table_name: {stat_name: value}}.
        Resets internal buffers for next step.
        """
        result = {}
        for name in self._table_names:
            result[name] = self._backward_buffers.get(name, {})
            self._backward_buffers[name] = {}
        return result

    def _make_backward_hook(self, table_name: str):
        def hook(module, grad_input, grad_output):
            if grad_output and grad_output[0] is not None:
                g = grad_output[0]
                stats = {
                    "grad_norm": g.norm().item(),
                    "grad_max": g.abs().max().item(),
                }

                # Per-row gradient analysis for distribution detectors
                if g.dim() == 2:
                    row_norms = g.norm(dim=1)
                    if row_norms.numel() > 1:
                        mean = row_norms.mean()
                        var = row_norms.var()
                        if var > 1e-12:
                            # Excess kurtosis: m4/m2^2 - 3
                            m4 = ((row_norms - mean) ** 4).mean()
                            stats["grad_kurtosis"] = (m4 / (var ** 2) - 3).item()
                        else:
                            stats["grad_kurtosis"] = 0.0
                        median = row_norms.median()
                        if median > 1e-12:
                            stats["grad_concentration"] = (row_norms.max() / median).item()
                        else:
                            stats["grad_concentration"] = 0.0

                self._backward_buffers[table_name] = stats
        return hook

    @property
    def attached(self) -> bool:
        return self._attached
