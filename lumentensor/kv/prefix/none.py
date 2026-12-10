from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...engine import Sequence

from ..pool import BlockPool


class NonePrefixIndex:

    def publish(self, seq: Sequence, num_full_blocks: int, pool: BlockPool):
        return

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        return []

    def invalidate(self, block_id: int, pool: BlockPool):
        return
