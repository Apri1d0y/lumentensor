import torch
from typing import Literal

from ..kv import BlockPool, HashPrefixIndex, NonePrefixIndex, RadixPredixIndex, PagedStore
from .sequence import Sequence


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

    def _fit_prefix(self, seq: Sequence) -> int:
        need = seq.num_blocks
        if need == 0:
            return 0

        hit = self.index.match(seq, self.pool)
        max_cached = min(len(hit), need)
        reclaimable = sum(1 for b in hit[max_cached:] if b in self.pool.cached_ids)
        other_cached = len(self.pool.cached_ids) - reclaimable
        new_need = need - max_cached
        if len(self.pool.free_ids) + other_cached >= new_need:
            return max_cached
        return -1

    def can_allocate(self, seq: Sequence) -> bool:
        return self._fit_prefix(seq) >= 0

    def can_append(self, seq: Sequence) -> bool:
        flag = len(seq) % self.block_size == 1
        return not flag or len(self.pool.free_ids) >= 1

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self.pool.allocate_fresh())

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

        max_cached = self._fit_prefix(seq)
        if max_cached < 0:
            raise RuntimeError("not enough kv blocks for the request")

        hit = self.index.match(seq, self.pool)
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
        self.last_num_cached_tokens = seq.num_cached_tokens

        if self.prefix_backend == "radix" and max_cached > 0:
            key = self.index.block_hash(seq, max_cached)
            _, node = self.index.tree.match_prefix(key)
            self.index.tree.inc_ref(node)
            self.index.seq_node[seq.seq_id] = node

    def sync_prefix(self, seq: Sequence):
        n_full = min(seq.num_full_blocks(), seq.num_cached_tokens // self.block_size, len(seq.block_table))
        if n_full >= 0 and self.prefix_backend != "none":
            self.index.publish(seq, n_full, self.pool)

    def deallocate(self, seq: Sequence, *, publish: bool):
        n_full = min(seq.num_full_blocks(), seq.num_cached_tokens // self.block_size, len(seq.block_table))

        if n_full > 0 and publish:
            self.index.publish(seq, n_full, self.pool)

        if self.prefix_backend == "radix":
            self.index.release_seq(seq.seq_id)

        published = set(seq.block_table[:n_full]) if n_full > 0 else set()

        for bid in list(seq.block_table):
            keep = bid in published and self.prefix_backend != "none"

            if not keep and self.prefix_backend == "hash":
                self.index.invalidate(bid, self.pool)
            self.pool.release_to_cached_or_free(bid, keep_cached=keep)

        seq.block_table.clear()
        seq.num_cached_tokens = 0

    def finish(self, seq: Sequence):
        return self.deallocate(seq, publish=True)
