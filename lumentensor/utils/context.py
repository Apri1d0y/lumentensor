from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..kv import PagedStore

import torch


@dataclass(slots=True)
class ContextForward:
    is_prefill: bool
    block_table: list[list[int]]
    slots_mapping: torch.Tensor
    store: PagedStore
    query_lens: list[int]
    context_lens: list[int]
    cached_lens: list[int] = field(default_factory=list)


_context_forward: ContextForward | None = None


def set_context(ctx: ContextForward | None):
    global _context_forward
    _context_forward = ctx


def get_context() -> ContextForward | None:
    return _context_forward
