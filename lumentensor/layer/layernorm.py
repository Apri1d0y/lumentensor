import torch.nn as nn

import torch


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
        original_type = hidden_state.dtype
        hidden_state32 = hidden_state.float()

        if residual is not None:
            hidden_state32 = residual.float() + hidden_state32
            residual = hidden_state32.to(original_type)

        rms = torch.rsqrt(hidden_state32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        norm = hidden_state32 * rms
        out32 = self.weight * norm
        out = out32.to(original_type)

        return (out, residual) if residual is not None else out
