import torch.nn as nn
import torch

import torch.nn.functional as F
from ..utils import get_context, ContextForward


class Attention(nn.Module):
    def __init__(
            self,
            layer_id,
            head_dim,
            num_heads,
            num_kv_heads
    ):
        super().__init__()
        self.layer_id = layer_id
        self.head_dim = head_dim

        assert num_heads % num_kv_heads == 0
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads

        self.scaling = self.head_dim ** -0.5

    def _sdpa(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            *,
            is_causal: bool,
            attn_mask: torch.Tensor | None = None
    ):
        kwargs: dict = {"scale": self.scaling}
        if attn_mask is not None:
            kwargs["attn_mask"] = attn_mask
        else:
            kwargs["is_causal"] = is_causal
        if q.shape[1] != k.shape[1]:
            kwargs["enable_gqa"] = True

        return F.scaled_dot_product_attention(q, k, v, **kwargs)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # [B,S,H,D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        ctx = get_context()
        if ctx is None:
            return self._sdpa(q, k, v, is_causal=True).transpose(1, 2).contiguous()

        ctx.store.write(self.layer_id, ctx.slots_mapping, k.transpose(1, 2), v.transpose(1, 2))

        if ctx.is_prefill:
            return self._forward_prefill(q, k, v, ctx)

        return self._forward_decode(q, ctx)

    def _forward_prefill(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ctx: ContextForward) -> torch.Tensor:
        cached_lens = ctx.cached_lens[0] if ctx.cached_lens else 0
        if cached_lens == 0:
            return self._sdpa(q, k, v, is_causal=True).transpose(1, 2).contiguous()

        context_lens = ctx.context_lens[0]
        k_c, v_c = ctx.store.gather(self.layer_id, ctx.block_table[0], context_lens)
        k_c, v_c = k_c.unsqueeze(0).transpose(1, 2), v_c.unsqueeze(0).transpose(1, 2)
        query_lens = ctx.query_lens[0]
        device, dtype = q.device, q.dtype
        q_pos = torch.arange(cached_lens, context_lens, device=device, dtype=torch.long)[:, None]
        kv_pos = torch.arange(context_lens, device=device, dtype=torch.long)[None, :]
        attn_mask = torch.ones((query_lens, context_lens), device=device, dtype=dtype)
        attn_mask.masked_fill_(kv_pos > q_pos, torch.finfo(dtype).min)
        return self._sdpa(q, k_c, v_c, is_causal=False, attn_mask=attn_mask).transpose(1, 2).contiguous()

    def _forward_decode(self, q: torch.Tensor, ctx: ContextForward) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for b in range(q.shape[0]):
            k_c, v_c = ctx.store.gather(self.layer_id, ctx.block_table[b], ctx.context_lens[b])
            k_c, v_c = k_c.unsqueeze(0).transpose(1, 2), v_c.unsqueeze(0).transpose(1, 2)
            o = self._sdpa(q[b:b + 1], k_c, v_c, is_causal=False)
            outs.append(o)

        return torch.cat(outs, dim=0).transpose(1, 2).contiguous()
