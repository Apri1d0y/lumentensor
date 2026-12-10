from ..config import Config
from ..utils import load_model, Sampler, SamplingParams
from .sequence import Sequence
from .model_runner import ModelRunner
from .scheduler import Scheduler
from .block_manager import BlockManager

from transformers import AutoTokenizer
from typing import Literal
import torch


class LLMEngine:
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
        self._init()

        self.last_num_cached_tokens = 0

    def _init(self):
        self.block_manager = BlockManager(
            self.model,
            prefix_backend=self.config.prefix_backend,
            num_blocks=self.config.num_blocks,
            block_size=self.config.block_size,
            dtype=self.dtype,
            device=self.device
        )
        self.scheduler = Scheduler(
            self.block_manager,
            max_num_seqs=self.config.max_num_seqs,
            max_num_batched_tokens=self.config.max_num_batched_tokens,
            eos_token_id=self.eos_token_id,
            mix_prefill_decode=self.config.mixed_prefill_decode
        )
        self.model_runner = ModelRunner(self.model, self.block_manager, self.sampler, device=self.device)

    def reset_kv(self, prefix_backend: Literal["none", "radix", "hash"] | None = None):
        if prefix_backend is not None:
            self.config.prefix_backend = prefix_backend

        old = getattr(self, "block_manager", None)
        self._init()
        self.last_num_cached_tokens = 0
        if old is not None:
            del old
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def _get_dtype(self) -> torch.dtype:
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)

        dtype = getattr(self.config.hf_config, "dtype", None) or getattr(self.config.hf_config, "torch_dtype", None)
        return dtype if isinstance(dtype, torch.dtype) else torch.bfloat16

    def add_request(self, prompt: list[int] | str, sample_params: SamplingParams) -> Sequence:
        token_ids = list(prompt) if isinstance(prompt, list) else self.tokenizer.encode(prompt)
        if len(token_ids) > self.config.context_len:
            token_ids = token_ids[-self.config.context_len:]
        seq = Sequence.from_prompt(token_ids, block_size=self.block_manager.block_size, sampling_params=sample_params)
        self.scheduler.add(seq)
        return seq

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        prefills, decodes = self.scheduler.schedule()
        if not prefills and not decodes:
            return [], 0

        self.last_num_cached_tokens = self.block_manager.last_num_cached_tokens

        prefills_tokens = sum(seq.num_scheduled_tokens for seq in prefills)
        metrics = prefills_tokens + len(decodes)

        p_ids, d_ids = self.model_runner.run(prefills, decodes)

        finished: list[Sequence] = []
        if decodes:
            finished.extend(self.scheduler.postprocess(decodes, d_ids, is_prefill=False))
        if prefills:
            finished.extend(self.scheduler.postprocess(prefills, p_ids, is_prefill=True))

        outs = [(seq.seq_id, seq.token_ids[seq.num_prompt_tokens:]) for seq in finished]
        return outs, metrics

    @torch.inference_mode()
    def generate(
            self,
            prompts: list[str | list[int]],
            sample_params: SamplingParams | list[Sequence] | None = None
    ):
        if sample_params is None:
            sps = [SamplingParams() for _ in prompts]
        elif isinstance(sample_params, (list, tuple)):
            sps = list(sample_params)
            if len(sps) != len(prompts):
                raise ValueError("sampling_params length must match prompts")
        else:
            sps = [sample_params for _ in prompts]

        seqs = [self.add_request(prompt, sample_param) for prompt, sample_param in zip(prompts, sps)]
        finished_text: dict[int, str] = {}

        while not self.scheduler.is_finished():
            outs, _ = self.step()
            for seq_id, completion_tokens in outs:
                finished_text[seq_id] = self.tokenizer.decode(completion_tokens)

        return [finished_text[seq.seq_id] for seq in seqs]
