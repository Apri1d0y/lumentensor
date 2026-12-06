from dataclasses import dataclass, field

import torch


@dataclass
class _Block:
    token_ids: list[int] = field(default_factory=list)
    hash_value: int = -1
    ref_count = 0

    def update(self, token_ids: list[int], hash_value: int):
        self.token_ids = token_ids
        self.hash_value = hash_value

    def clear_meta(self):
        self.token_ids.clear()
        self.hash_value = -1


class BlockPool:
    def __init__(
            self,
            num_layers: int,
            num_blocks: int,
            block_size: int,
            num_kv_heads: int,
            head_dim: int,
            dtype: torch.dtype,
            device: torch.device
    ):
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.blocks: list[_Block] = [_Block() for _ in range(num_blocks)]
        self.used_ids: set[int] = set()
        self.cached_ids: set[int] = set()
        self.free_ids: set[int] = set(range(num_blocks))

        shape = (num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        self.k_cache = torch.empty(shape, dtype=dtype, device=device)
        self.v_cache = torch.empty(shape, dtype=dtype, device=device)

        self.on_evict = None

    @classmethod
    def allocate(
            cls,
            model,
            *,
            num_blocks: int,
            block_size: int,
            dtype: torch.dtype,
            device: torch.device
    ):
        layers = model.model.layers
        num_layers = len(layers)
        num_kv_heads = layers[0].self_attn.num_kv_heads
        head_dim = layers[0].self_attn.head_dim

        return cls(
            num_layers=num_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device
        )

    def _evict_cached(self, block_id: int):
        if self.on_evict is not None:
            self.on_evict(block_id)

        self.cached_ids.discard(block_id)
        self.blocks[block_id].ref_count = 0
        self.blocks[block_id].clear_meta()
        self.free_ids.add(block_id)

    def allocate_fresh(self):
        if not self.free_ids:
            if not self.cached_ids:
                raise RuntimeError("KV block pool exhausted")
            block_id = next(iter(self.cached_ids))
            self._evict_cached(block_id)

        block_id = self.free_ids.pop()
        self.blocks[block_id].ref_count = 1
        self.used_ids.add(block_id)

        return block_id

    def reclaim_cached(self, block_id: int):
        self.cached_ids.discard(block_id)
        self.used_ids.add(block_id)
        self.blocks[block_id].ref_count = 1

    def release_to_cached_or_free(self, block_id: int, *, keep_cached: bool):
        block = self.blocks[block_id]
        block.ref_count -= 1
        if self.blocks[block_id].ref_count > 0:
            return

        self.used_ids.discard(block_id)
        if keep_cached and block.hash_value != -1:
            self.cached_ids.add(block_id)
        else:
            block.clear_meta()
            self.used_ids.add(block_id)
