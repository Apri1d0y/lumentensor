from transformers import AutoConfig, PretrainedConfig
from dataclasses import dataclass, field
from typing import Literal

import os


@dataclass(slots=True)
class Config:
    model_path: str
    hf_config: PretrainedConfig = field(init=False)
    context_len: int = 2048
    dtype: str = "auto"
    enforce_eager: bool = True
    torch_compile: bool = False
    compile_mode: str = "reduce-overhead"
    compile_dynamic: bool = True
    device: str = "cuda:0"
    num_kvcache_blocks: int = 0
    kvcache_block_size: int = 256
    prefix_backend: Literal["none", "radix", "hash"] = "hash"
    gpu_memory_utilization: float = 0.9
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    mixed_prefill_decode: bool = True
    enable_zos: bool = False

    def __post_init__(self):
        self.model_path = os.path.expanduser(self.model_path)
        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(
                f"Model path not found: {self.model_path}. "
                "Use a local directory (e.g. ~/huggingface/Qwen3-0.6B)."
            )
        if self.kvcache_block_size % 256 != 0:
            raise ValueError("kvcache_block_size must be a multiple of 256 (FA2 paged)")
        if self.prefix_backend not in ("none", "hash", "radix"):
            raise ValueError(f"prefix_backend must be none|hash|radix, got {self.prefix_backend!r}")
        self.hf_config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
        self.context_len = min(
            self.context_len, getattr(self.hf_config, "max_position_embeddings", self.context_len)
        )

    @property
    def block_size(self) -> int:
        return self.kvcache_block_size
