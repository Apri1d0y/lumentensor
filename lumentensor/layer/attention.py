import torch.nn as nn
import torch

import torch.nn.functional as F
from lumentensor.utils.context import get_context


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

        start = ctx.cached_len
        n = q.shape[2]
        total = ctx.seq_len
        assert total == start + n

        k_c, v_c = ctx.store.gather(self.layer_id, ctx.block_table, total)
        k_c = k_c.unsqueeze(0).transpose(1, 2)
        v_c = v_c.unsqueeze(0).transpose(1, 2)

        if start == 0 and total == n:
            o = self._sdpa(q, k_c, v_c, is_causal=True)

        elif n == 1:
            o = self._sdpa(q, k_c, v_c, is_causal=False)

        else:
            device, dtype = q.device, q.dtype
            q_pos = torch.arange(start, total, device=device, dtype=torch.long)[:, None]
            kv_pos = torch.arange(total, device=device, dtype=torch.long)[None, :]
            attn_mask = torch.ones((n, total), device=device, dtype=dtype)
            attn_mask.masked_fill_(q_pos < kv_pos, torch.finfo(dtype).min)
            o = self._sdpa(q, k_c, v_c, is_causal=False, attn_mask=attn_mask)

        return o.transpose(1, 2).contiguous()
