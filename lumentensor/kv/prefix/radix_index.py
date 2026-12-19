from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...engine import Sequence
    from ..pool import BlockPool

from .radix_tree import RadixTree
from ...utils import compute_multi_blocks_hash, compute_single_block_hash


class RadixPrefixIndex:

    def __init__(self):
        self.tree = RadixTree()
        self._seq_node: dict[int, object] = {}

    def publish(self, sequence: Sequence, num_full_blocks: int, pool: BlockPool, *, start: int = 0):
        if num_full_blocks <= 0:
            return

        h = -1
        if start > 0:
            h = pool.blocks[sequence.block_table[start - 1]].hash_value
            if h == -1:
                start = 0
        for i in range(start, num_full_blocks):
            bid = sequence.block_table[i]
            token_ids = sequence.block_token_ids(i)
            h = compute_single_block_hash(token_ids, h)

            pool.blocks[bid].update(token_ids, h)

        key = compute_multi_blocks_hash(sequence, num_full_blocks)
        value = list(sequence.block_table[:num_full_blocks])
        matched_len, last = self.tree.insert(key, value)

        if matched_len > 0:
            tree_ids, _ = self.tree.match_prefix(key)
            for i in range(min(matched_len, len(tree_ids), num_full_blocks)):
                old_bid = sequence.block_table[i]
                new_bid = tree_ids[i]
                if old_bid == new_bid:
                    continue
                pool.release_hit(old_bid)
                pool.acquire_hit(new_bid)
                sequence.block_table[i] = new_bid

        old = self._seq_node.pop(sequence.seq_id, None)
        if old is not None:
            self.tree.dec_ref(old)

        self.tree.inc_ref(last)
        self._seq_node[sequence.seq_id] = last

    def match(self, sequence: Sequence, pool: BlockPool) -> list[int]:
        n_full = sequence.num_full_blocks()
        if n_full <= 0:
            return []

        key = compute_multi_blocks_hash(sequence, n_full)
        cached_ids, _ = self.tree.match_prefix(key)
        hit: list[int] = []

        for i, bid in enumerate(cached_ids):
            if bid < 0 or i > n_full:
                break

            token_ids = sequence.block_token_ids(i)
            block = pool.blocks[bid]

            if block.hash_value != key[i] or block.token_ids != token_ids:
                break
            if bid not in pool.used_ids and bid not in pool.cached_ids:
                break

            hit.append(bid)

        return hit

    def invalidate(self, block_id: int, pool: BlockPool):
        del pool
        self.tree.detach_leaf_for_block(block_id)

    def pin_match(self, sequence: Sequence, num_blocks: int):
        if num_blocks <= 0:
            return
        key = compute_multi_blocks_hash(sequence, num_blocks)
        _ids, node = self.tree.match_prefix(key)
        old = self._seq_node.pop(Sequence.seq_id, None)
        if old is not None:
            self.tree.dec_ref(old)
        self.tree.inc_ref(node)
        self._seq_node[sequence.seq_id] = node

    def release_seq(self, seq_id: int):
        node = self._seq_node.pop(seq_id, None)
        if node is not None:
            self.tree.dec_ref(node)

    def reclaim_pages(self, num_pages: int, pool: BlockPool) -> list[int]:
        if num_pages <= 0:
            return []
        out: list[int] = []
        guard = 0
        while len(out) < num_pages and guard < 64:
            guard += 1
            freed = self.tree.evict(max(1, num_pages - len(out)))
            if not freed:
                break
            for bid in freed:
                if bid in pool.cached_ids:
                    out.append(bid)
        return out
