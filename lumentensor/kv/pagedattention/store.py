import torch

from ..pool import BlockPool


def _adjust_kv_major(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if k.dim() == 4 and v.dim() == 4:
        B, S, H, D = k.shape
        return k.reshape(B * S, H, D), v.reshape(B, S, H, D)
    elif k.dim() == 3 and v.dim() == 3:
        return k, v
    else:
        raise ValueError(f"kv dim is error,k dim: {k.dim()}, v dim: {v.dim()}")


class PagedStore:
    def __init__(self, pool: BlockPool):
        self.pool = pool

    def write(self, layer_id: int, slots_mapping: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        k, v = _adjust_kv_major(k, v)
        n = k.shape[0]
        if n != slots_mapping.numel():
            raise ValueError("slot number mismatch between token number")

        key_cache = self.pool.k_cache[layer_id]
        value_cached = self.pool.v_cache[layer_id]

        flatten_dim = self.pool.num_kv_heads * self.pool.head_dim
        flatten_key = key_cache.reshape(-1, flatten_dim)
        flatten_value = value_cached.reshape(-1, flatten_dim)

        with torch.no_grad():
            flatten_key.index_copy_(0, slots_mapping, k.reshape(-1, flatten_dim).detach())
            flatten_value.index_copy_(0, slots_mapping, v.reshape(-1, flatten_dim).detach())

    def gather(self, layer_id, block_table: list[int], seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert seq_len >= 0

        device = self.pool.k_cache.device
        table = torch.tensor(block_table, dtype=torch.long, device=device)
        block_size = self.pool.block_size

        pos = torch.arange(seq_len, device=device, dtype=torch.long)
        physical = table[pos // block_size]
        offset = pos % block_size

        key_cache = self.pool.k_cache[layer_id, physical, offset]
        value_cached = self.pool.v_cache[layer_id, physical, offset]

        return key_cache, value_cached
