import torch.nn as nn
import torch


class RopeEmbedding(nn.Module):
    def __init__(self, head_size: int, rotary_dim: int, max_embedding_pos: int, theta: float):
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_embedding_pos = max_embedding_pos
        self.theta = theta

        m = 1.0 / (self.theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        t = torch.arange(max_embedding_pos, dtype=torch.float32)

        value = t[:, None] * m[None, :]
        self.register_buffer("cos_sin_cache", torch.cat((value.cos(), value.sin()), dim=-1), persistent=False)

    def _apply(self, fn, recurse=True):
        cache = self.cos_sin_cache
        super()._apply(fn, recurse)
        self.cos_sin_cache = cache.to(device=self.cos_sin_cache.device)
        return self

    @classmethod
    def from_config(cls, config):
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        max_embedding_pos = getattr(config, "max_position_embeddings", 40960)
        theta = getattr(config, "rope_theta", 1_000_000)

        return cls(head_dim, head_dim, max_embedding_pos, theta)

    def forward(
            self,
            position: torch.Tensor,
            query: torch.Tensor,
            key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache.index_select(0, position.reshape(-1)).to(query.dtype)
        cos, sin = cos_sin.chunk(2, dim=-1)
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)

        def rotary(v: torch.Tensor):
            original_shape = v.shape
            v = v.reshape(position.numel(), -1, self.head_size)
            x1, x2 = v[..., :self.rotary_dim].chunk(2, dim=-1)
            y1 = x1 * cos - x2 * sin
            y2 = x1 * sin + x2 * cos
            y = torch.cat((y1, y2), dim=-1)
            return torch.cat((y, v[..., self.rotary_dim:]), dim=-1).reshape(original_shape)

        return rotary(query), rotary(key)
