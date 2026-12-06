from lumentensor.engine.sequence import Sequence
from lumentensor.kv.pool import BlockPool


class NonePrefixIndex:

    def publish(self, seq: Sequence, num_full_blocks: int, pool: BlockPool):
        return

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        return []

    def invalidate(self, block_id: int, pool: BlockPool):
        return
