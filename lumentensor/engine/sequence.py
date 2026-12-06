from dataclasses import dataclass, field


@dataclass(slots=True)
class Sequence:
    seq_id: int
    token_ids: list[int]
    block_size: int
    block_table: list[int] = field(default_factory=list)
    num_cached_tokens: int = 0
    num_computed_tokens: int = 0

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    def block_token_ids(self, bid: int):
        assert 0 <= bid < self.num_tokens
        offset = bid * self.block_size
        return self.token_ids[offset:offset + self.block_size]

    def num_full_blocks(self):
        return len(self.token_ids) // self.block_size

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
