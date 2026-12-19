from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import count
from copy import copy

from ..utils import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


_SEQ_ID = count(1)


@dataclass(slots=True)
class Sequence:
    seq_id: int
    token_ids: list[int]
    block_size: int
    is_prefill: bool = True
    need_sample: bool = False
    status: SequenceStatus = SequenceStatus.WAITING
    block_table: list[int] = field(default_factory=list)
    num_cached_tokens: int = 0
    num_scheduled_tokens: int = 0
    num_prompt_tokens: int = 0
    last_token: int = -1

    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    max_tokens: int = 128
    ignore_eos: bool = False

    @classmethod
    def from_prompt(cls, token_ids: list[int], *, block_size, sampling_params: SamplingParams | None = None):
        ids = copy(token_ids)
        sp = sampling_params or SamplingParams()
        if not ids:
            raise ValueError("empty prompt")
        return cls(
            seq_id=next(_SEQ_ID),
            token_ids=ids,
            block_size=block_size,
            num_prompt_tokens=len(ids),
            last_token=ids[-1],
            temperature=sp.temperature,
            top_k=sp.top_k,
            top_p=sp.top_p,
            min_p=sp.min_p,
            max_tokens=sp.max_tokens,
            ignore_eos=sp.ignore_eos
        )

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def num_completion_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    def last_block_num_tokens(self) -> int:
        if self.num_blocks == 0:
            return 0
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    def block_token_ids(self, bid: int) -> list[int]:
        assert 0 <= bid < self.num_tokens
        offset = bid * self.block_size
        return self.token_ids[offset:offset + self.block_size]

    def num_full_blocks(self) -> int:
        return len(self.token_ids) // self.block_size

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
