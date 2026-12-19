import torch.nn as nn
import torch

import torch.nn.functional as F


class SiluAndMul(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, gate_up: torch.Tensor) -> torch.Tensor:
        return torch.ops.vllm.silu_and_mul(gate_up)
