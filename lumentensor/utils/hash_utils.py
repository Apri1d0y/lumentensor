from __future__ import annotations
import struct
import numpy as np
import xxhash
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..engine import Sequence


def compute_single_block_hash(token_ids: list[int], prefix: int = -1) -> int:
    if xxhash is not None:
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little", signed=False))
        arr = np.asarray(token_ids, dtype=np.int32)
        h.update(arr.tobytes())
        return int(h.intdigest())

    import hashlib

    h = hashlib.blake2b(digest_size=8)
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little", signed=False))
    h.update(struct.pack(f"<{len(token_ids)}i", *token_ids))
    return int.from_bytes(h.digest(), "little", signed=False)


def compute_multi_blocks_hash(sequence: Sequence, n: int) -> list[int]:
    h = -1
    out: list[int] = []
    for i in range(n):
        token_ids = sequence.block_token_ids(i)
        h = compute_single_block_hash(token_ids, h)
        out.append(h)

    return out
