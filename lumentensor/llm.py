from lumentensor.config import Config
from lumentensor.utils.load_model import load_model
from lumentensor.utils.sampler import Sampler
from lumentensor.engine.block_manager import BlockManager
from lumentensor.utils.context import set_context, ContextForward
from lumentensor.engine.sequence import Sequence
from lumentensor.kv.pagedattention.slots import slots_tensor

from transformers import AutoTokenizer
from typing import Literal
import torch


class LLM:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = self._get_dtype()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=True)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eos_token_id = self.tokenizer.eos_token_id

        self.model = load_model(self.config, self.dtype, self.device)
        if not self.config.enforce_eager and self.device.type == "cuda":
            self.model = torch.compile(self.model, mode="reduce-overhead")

        self.sampler = Sampler()
        self._init_kv()

        self.last_num_cached_tokens = 0

    def _init_kv(self):
        self.kv = BlockManager(
            self.model,
            prefix_backend=self.config.prefix_backend,
            num_blocks=self.config.num_blocks,
            block_size=self.config.block_size,
            dtype=self.dtype,
            device=self.device
        )

    def reset_kv(self, prefix_backend: Literal["none", "radix", "hash"] | None = None):
        if prefix_backend is not None:
            self.config.prefix_backend = prefix_backend

        old = getattr(self, "kv", None)
        self._init_kv()
        self.last_num_cached_tokens = 0
        if old is not None:
            del old
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def _bind_ctx(self, is_prefill: bool, seq: Sequence, cached_len: int, write_end: int):
        slots = slots_tensor(seq.block_table, cached_len, write_end, self.kv.block_size, device=self.device)
        set_context(
            ContextForward(
                is_prefill=is_prefill,
                cached_len=cached_len,
                seq_len=write_end,
                slots_mapping=slots,
                block_table=seq.block_table,
                store=self.kv.store
            )
        )

    def _get_dtype(self) -> torch.dtype:
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)

        dtype = getattr(self.config.hf_config, "dtype", None) or getattr(self.config.hf_config, "torch_dtype", None)
        return dtype if isinstance(dtype, torch.dtype) else torch.bfloat16

    @torch.inference_mode()
    def generate(
            self,
            prompt: list[int] | str,
            max_new_tokens: int = 256,
            temperature: float = 1.0,
            top_k: int | None = None,
            top_p: float | None = None
    ):
        input_ids = list(prompt) if isinstance(prompt, list) else self.tokenizer.encode(prompt)
        if len(input_ids) > self.config.context_len:
            input_ids = input_ids[-self.config.context_len:]

        max_new_tokens = min(max_new_tokens, self.config.context_len - len(input_ids))

        def pack(v, dtype: torch.dtype):
            return None if v is None else torch.tensor([v], device=self.device, dtype=dtype)

        tem_t = pack(temperature, torch.float)
        top_p_t = pack(top_p, torch.float)
        top_k_t = pack(top_k, torch.long)

        seq = self.kv.new_sequence(input_ids)
        self.kv.allocate(seq)
        self.last_num_cached_tokens = seq.num_cached_tokens
        prompt_len = len(input_ids)
        cached = seq.num_cached_tokens

        try:
            if cached < prompt_len:
                self._bind_ctx(
                    is_prefill=True, seq=seq, cached_len=cached, write_end=prompt_len
                )
                new_ids = torch.tensor([input_ids[cached:]], device=self.device, dtype=torch.long)
                pos = torch.tensor([list(range(cached, prompt_len))], device=self.device, dtype=torch.long)
                h = self.model(pos, new_ids)
                logits = self.model.compute_logits(h[:, -1:]).squeeze(1)

            else:
                self._bind_ctx(
                    is_prefill=False, seq=seq, cached_len=prompt_len - 1, write_end=prompt_len
                )
                new_ids = torch.tensor([[input_ids[-1]]], device=self.device, dtype=torch.long)
                pos = torch.tensor([[prompt_len - 1]], device=self.device, dtype=torch.long)
                h = self.model(pos, new_ids)
                logits = self.model.compute_logits(h[:, -1:]).squeeze(1)

            next_id = int(self.sampler(logits, tem_t, top_k_t, top_p_t).item())
            seq.num_cached_tokens = prompt_len
            yield self.tokenizer.decode(next_id)
            if next_id == self.eos_token_id and self.eos_token_id is not None:
                return

            seq.append_token(next_id)
            self.kv.ensure_block(seq)
            cached_len = prompt_len

            for _ in range(max_new_tokens):
                if cached_len > self.config.context_len:
                    break

                self._bind_ctx(
                    is_prefill=False, seq=seq, cached_len=cached_len, write_end=cached_len + 1
                )
                new_ids = torch.tensor([[next_id]], device=self.device, dtype=torch.long)
                pos = torch.tensor([[cached_len]], device=self.device, dtype=torch.long)
                h = self.model(pos, new_ids)
                logits = self.model.compute_logits(h[:, -1:]).squeeze(1)

                next_id = int(self.sampler(logits, tem_t, top_k_t, top_p_t).item())
                cached_len += 1
                seq.num_cached_tokens = cached_len
                seq.append_token(next_id)
                self.kv.ensure_block(seq)
                yield self.tokenizer.decode(next_id)
                if next_id == self.eos_token_id and self.eos_token_id is not None:
                    break

        finally:
            set_context(None)
            self.kv.finish(seq)
