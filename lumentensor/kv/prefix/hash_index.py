from lumentensor.engine.sequence import Sequence
from lumentensor.kv.pool import BlockPool
from lumentensor.utils.hash_utils import compute_block_hash


class HashPrefixIndex:
    def __init__(self):
        self._hash_to_block_id: dict[int, int] = {}

    def publish(self, seq: Sequence, num_full_blocks: int, pool: BlockPool):
        if num_full_blocks <= 0:
            return

        h = -1
        for i in range(num_full_blocks):
            bid = seq.block_table[i]
            token_ids = seq.block_token_ids(i)
            h = compute_block_hash(token_ids, h)
            pool.blocks[bid].update(token_ids, h)

            old = self._hash_to_block_id.get(h, -1)
            if old < 0 or pool.blocks[bid].token_ids == token_ids:
                self._hash_to_block_id[h] = bid

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        h = -1
        hit = []
        for i in range(seq.num_full_blocks()):
            token_ids = seq.block_token_ids(i)
            h = compute_block_hash(token_ids, h)
            bid = self._hash_to_block_id.get(h, -1)
            if bid < 0:
                break
            block = pool.blocks[bid]
            if block.token_ids != token_ids:
                break
            if bid not in pool.used_ids and bid not in pool.cached_ids:
                break
            hit.append(bid)

        return hit

    def invalidate(self, block_id: int, pool: BlockPool):
        block = pool.blocks[block_id]
        if block.hash_value != -1 and self._hash_to_block_id[block.hash_value] == block_id:
            del self._hash_to_block_id[block.hash_value]
