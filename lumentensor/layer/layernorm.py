import torch.nn as nn
import torch
from ..ops import fused_add_rmsnorm as _fused_add_rmsnorm
from ..ops import rmsnorm as _rmsnorm


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps=1e-06):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(
            self,
            hidden_state: torch.Tensor,
            residual: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if residual is None:
            return _rmsnorm(hidden_state, self.weight, self.eps), hidden_state
        _fused_add_rmsnorm(hidden_state, residual, self.weight, self.eps)
        return hidden_state, residual
