import torch

from lumentensor.kv.pool import BlockPool


class PagedStore:
    def __init__(self, pool: BlockPool):
        self.pool = pool

    def write(self, layer_id: int, slots_mapping: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        k = k[0]
        v = v[0]
        n = k.shape[0]
        if n != slots_mapping.numel():
            raise ValueError("slot number mismatch between token number")

        key_cache = self.pool.k_cache[layer_id]
        value_cached = self.pool.v_cache[layer_id]

        flatten_dim = self.pool.num_kv_heads * self.pool.head_dim
        flatten_key = key_cache.reshape(-1, flatten_dim)
        flatten_value = value_cached.reshape(-1, flatten_dim)

        with torch.no_grad():
            flatten_key.index_copy_(0, slots_mapping, k.reshape(-1, flatten_dim))
            flatten_value.index_copy_(0, slots_mapping, v.reshape(-1, flatten_dim))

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
