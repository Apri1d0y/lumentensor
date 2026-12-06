from dataclasses import dataclass
from lumentensor.kv.pagedattention.store import PagedStore

import torch


@dataclass(slots=True)
class ContextForward:
    is_prefill: bool
    cached_len: int
    seq_len: int
    block_table: list[int]
    slots_mapping: torch.Tensor
    store: PagedStore


_context_forward: ContextForward | None = None


def set_context(ctx: ContextForward | None):
    global _context_forward
    _context_forward = ctx


def get_context() -> ContextForward | None:
    return _context_forward
