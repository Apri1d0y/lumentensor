import torch.nn as nn
import torch

from lumentensor.layer.layernorm import RMSNorm
from lumentensor.layer.activation import SiluAndMul
from lumentensor.layer.attention import Attention
from lumentensor.layer.rope import RopeEmbedding


class Qwen3Attention(nn.Module):
    def __init__(self, layer_id: int, config):
        super().__init__()

        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(config, "num_key_value_heads", None) or self.num_heads

        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.num_heads
        self.attention_bias = getattr(config, "attention_bias", False)

        self.qkv_proj = nn.Linear(
            config.hidden_size,
            (self.num_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=self.attention_bias
        )

        self.q_size, self.kv_size = self.head_dim * self.num_heads, self.head_dim * self.num_kv_heads

        self.o_proj = nn.Linear(self.head_dim * self.num_heads, config.hidden_size, bias=self.attention_bias)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)

        self.attn = Attention(layer_id, self.head_dim, self.num_heads, self.num_kv_heads)
        self.rope = RopeEmbedding.from_config(config)

    def forward(self, position: torch.Tensor, hidden_state: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(hidden_state).split((self.q_size, self.kv_size, self.kv_size), dim=-1)

        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))

        q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rope(position, q, k)

        out = self.attn(q, k, v)
        return self.o_proj(out.flatten(2))


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.gate_up_proj = nn.Linear(
            config.hidden_size,
            2 * config.intermediate_size,
            bias=False
        )
        self.gate_up_size = config.intermediate_size

        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = SiluAndMul()

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden_state)
        return self.down_proj(self.act_fn(gate_up))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, layer_id: int, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size)
        self.mlp = Qwen3MLP(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size)
        self.self_attn = Qwen3Attention(layer_id, config)

    def forward(
            self,
            position: torch.Tensor,
            hidden_state: torch.Tensor,
            residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_state, residual = self.input_layernorm(hidden_state), hidden_state
        else:
            hidden_state, residual = self.input_layernorm(hidden_state, residual)

        hidden_state = self.self_attn(position, hidden_state)
        hidden_state, residual = self.post_attention_layernorm(hidden_state, residual)

        return self.mlp(hidden_state), residual


class Qwen3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(i, config) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size)

    def forward(self, position: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_state = self.embed_tokens(input_ids)

        residual = None
        for layer in self.layers:
            hidden_state, residual = layer(position, hidden_state, residual)

        hidden_state, _ = self.norm(hidden_state, residual)
        return hidden_state


class Qwen3CausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = Qwen3Model(config)

        tied = getattr(config, "tie_word_embeddings", False)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device="meta" if tied else None)
        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, position: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(position, input_ids)

    def compute_logits(self, hidden_state) -> torch.Tensor:
        return self.lm_head(hidden_state)
