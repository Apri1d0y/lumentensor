import torch
from typing import Literal

from lumentensor.kv.pool import BlockPool
from lumentensor.kv.prefix.hash_index import HashPrefixIndex
from lumentensor.kv.prefix.none import NonePrefixIndex
from lumentensor.kv.prefix.radix_index import RadixPredixIndex
from lumentensor.engine.sequence import Sequence
from lumentensor.kv.pagedattention.store import PagedStore


def _make_index(prefix_backend: Literal["none", "radix", "hash"]):
    if prefix_backend == "hash":
        return HashPrefixIndex()
    elif prefix_backend == "radix":
        return RadixPredixIndex()
    else:
        return NonePrefixIndex()


class BlockManager:
    def __init__(
            self,
            model,
            *,
            prefix_backend: Literal["none", "radix", "hash"],
            num_blocks: int,
            block_size: int,
            dtype: torch.dtype,
            device: torch.device
    ):
        self.block_size = block_size
        self.prefix_backend = prefix_backend
        self.pool = BlockPool.allocate(model, num_blocks=num_blocks, block_size=block_size, device=device, dtype=dtype)
        self.index = _make_index(prefix_backend)
        self.pool.on_evict = lambda bid: self.index.invalidate(bid, self.pool)
        self.store = PagedStore(self.pool)

        self._seq_counter = 0
        self.last_num_cached_tokens = 0

    def new_sequence(self, token_ids: list[int]) -> Sequence:
        seq = Sequence(self._seq_counter, token_ids, self.block_size)
        self._seq_counter += 1
        return seq

    def ensure_block(self, seq: Sequence):
        if len(seq.block_table) < seq.num_blocks:
            seq.block_table.append(self.pool.allocate_fresh())

    def allocate(self, seq: Sequence):
        seq.block_table.clear()
        seq.num_cached_tokens = 0
        if seq.num_blocks == 0:
            self.last_num_cached_tokens = 0
            return

        hit = self.index.match(seq, self.pool)
        max_cached = min(len(hit), seq.num_blocks)

        reclaimable = sum(1 for b in hit[:max_cached] if b in self.pool.cached_ids)
        other_cached = len(self.pool.cached_ids) - reclaimable
        new_need = seq.num_blocks - max_cached
        if len(self.pool.free_ids) + other_cached < new_need:
            raise RuntimeError("the block do not meet the need for the sequence")

        for bid in hit[:max_cached]:
            if bid in self.pool.used_ids:
                self.pool.blocks[bid].ref_count += 1
            elif bid in self.pool.cached_ids:
                self.pool.reclaim_cached(bid)
            else:
                raise RuntimeError(f"prefix hit on non-resident block {bid}")

            seq.block_table.append(bid)

        for _ in range(max_cached, seq.num_blocks):
            seq.block_table.append(self.pool.allocate_fresh())

        seq.num_cached_tokens = max_cached * self.block_size
        seq.num_computed_tokens = max_cached * self.block_size
        self.last_num_cached_tokens = seq.num_cached_tokens

    def finish(self, seq: Sequence):
        n_full = min(seq.num_full_blocks(), seq.num_computed_tokens // self.block_size, len(seq.block_table))

        if n_full > 0:
            self.index.publish(seq, n_full, self.pool)

        published = set(seq.block_table[:n_full]) if n_full > 0 else set()

        for bid in list(seq.block_table):
            keep = bid in published and self.prefix_backend != "none"

            if not keep and self.prefix_backend == "hash":
                self.index.invalidate(bid, self.pool)
            self.pool.release_to_cached_or_free(bid, keep_cached=keep)

        seq.block_table.clear()
        seq.num_cached_tokens = 0
        seq.num_computed_tokens = 0
