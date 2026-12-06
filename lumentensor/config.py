from transformers import AutoConfig, PretrainedConfig
from dataclasses import dataclass, field
from typing import Literal


@dataclass(slots=True)
class Config:
    model_path: str
    hf_config: PretrainedConfig = field(init=False)
    context_len: int = 2048
    dtype: str = "auto"
    enforce_eager: bool = True
    num_blocks: int = -1
    block_size: int = 16
    prefix_backend: Literal["none", "radix", "hash"] = "hash"

    def __post_init__(self):
        self.hf_config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
        if self.prefix_backend not in ("none", "hash", "radix"):
            raise ValueError(f"prefix_backend must be none|hash|radix, got {self.prefix_backend!r}")
        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if self.num_blocks <= 0:
            need = (self.context_len + self.block_size - 1) // self.block_size
            self.num_blocks = max(need * 2, need + 8)
