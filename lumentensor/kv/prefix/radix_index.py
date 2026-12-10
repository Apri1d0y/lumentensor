from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...engine import Sequence
    from ..pool import BlockPool

from .radix_tree import RadixTree
from ...utils import compute_multi_blocks_hash, compute_single_block_hash


class RadixPredixIndex:

    def __init__(self):
        self.tree = RadixTree()
        self.seq_node: dict[int, object] = {}

    def publish(self, sequence: Sequence, num_full_blocks: int, pool: BlockPool):
        if num_full_blocks <= 0:
            return

        h = -1
        for i in range(num_full_blocks):
            bid = sequence.block_table[i]
            token_ids = sequence.block_token_ids(i)
            h = compute_single_block_hash(token_ids, h)

            pool.blocks[bid].update(token_ids, h)

        key = compute_multi_blocks_hash(sequence, num_full_blocks)
        value = list(sequence.block_table[:num_full_blocks])

        last = self.tree.insert(key, value)
        old = self.seq_node.get(sequence.seq_id, None)
        if old is not None:
            self.tree.dec_ref(old)

        self.tree.inc_ref(last)
        self.seq_node[sequence.seq_id] = last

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
        return

    def pin_match(self, sequence: Sequence, num_blocks: int):
        if num_blocks <= 0:
            return
        key = compute_multi_blocks_hash(sequence, num_blocks)
        _, node = self.tree.match_prefix(key)
        self.tree.inc_ref(node)
        self.seq_node[sequence.seq_id] = node

    def release_seq(self, seq_id: int):
        node = self.seq_node.get(seq_id, None)
        if node is not None:
            self.tree.dec_ref(node)
