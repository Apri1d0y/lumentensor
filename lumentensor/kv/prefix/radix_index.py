from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lumentensor.engine.sequence import Sequence
    from lumentensor.kv.pool import BlockPool

from lumentensor.kv.prefix.radix_tree import RadixTree
from lumentensor.utils.hash_utils import compute_block_hash


class RadixPredixIndex:

    def __init__(self):
        self._tree = RadixTree()
        self._seq_node: dict[int, object] = {}

    def _block_hash(self, sequence: Sequence, n: int) -> list[int]:
        h = -1
        out: list[int] = []
        for i in range(n):
            token_ids = sequence.block_token_ids(i)
            h = compute_block_hash(token_ids, h)
            out.append(h)

        return out

    def publish(self, sequence: Sequence, num_full_blocks: int, pool: BlockPool):
        if num_full_blocks <= 0:
            return

        h = -1
        for i in range(num_full_blocks):
            bid = sequence.block_table[i]
            token_ids = sequence.block_token_ids(i)
            h = compute_block_hash(token_ids, h)

            pool.blocks[bid].update(token_ids, h)

        key = self._block_hash(sequence, num_full_blocks)
        value = list(sequence.block_table[:num_full_blocks])

        last = self._tree.insert(key, value)
        old = self._seq_node.get(sequence.seq_id, None)
        if old is not None:
            self._tree.dec_ref(old)

        self._tree.inc_ref(last)
        self._seq_node[sequence.seq_id] = last

    def match(self, sequence: Sequence, pool: BlockPool) -> list[int]:
        n_full = sequence.num_full_blocks()
        if n_full <= 0:
            return []

        key = self._block_hash(sequence, n_full)
        cached_ids, _ = self._tree.match_prefix(key)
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
        key = self._block_hash(sequence, num_blocks)
        _, node = self._tree.match_prefix(key)
        self._tree.inc_ref(node)
        self._seq_node[sequence.seq_id] = node

    def release_seq(self, seq_id: int):
        node = self._seq_node.get(seq_id, None)
        if node is not None:
            self._tree.dec_ref(node)
