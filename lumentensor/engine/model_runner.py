import torch
import torch.nn as nn

from .sequence import Sequence
from .block_manager import BlockManager
from ..utils import Sampler, set_context, ContextForward
from ..kv import slots_tensor


class ModelRunner:
    def __init__(
            self,
            model: nn.Module,
            block_manager: BlockManager,
            sampler: Sampler,
            *,
            device: torch.device
    ):
        self.model = model
        self.block_manager = block_manager
        self.sampler = sampler
        self.block_size = block_manager.block_size
        self.device = device

    def _create_tensor(self, data, dtype: torch.device = torch.long) -> torch.Tensor:
        return torch.tensor(data, device=self.device, dtype=dtype)

    def _sampling_one(self, logits: torch.Tensor, seq: Sequence) -> int:
        if seq.temperature is not None and seq.temperature <= 0:
            return int(torch.argmax(logits, dim=-1).item())

        def pack(v, dtype: torch.dtype):
            return None if v is None else torch.tensor([v], dtype=dtype, device=self.device)

        token_id = self.sampler(
            logits,
            pack(seq.temperature, torch.float32) if seq.temperature is not None and seq.temperature > 0 else None,
            pack(seq.top_k, torch.long),
            pack(seq.top_p, torch.float32)
        )

        return int(token_id.item())

    def _run_prefill_one(self, seq: Sequence) -> int:
        start = seq.num_cached_tokens
        end = start + seq.num_scheduled_tokens
        token_ids = seq.token_ids[start:end]
        slots_mapping = slots_tensor(seq.block_table, start, end, self.block_size, device=self.device)

        set_context(
            ContextForward(
                is_prefill=True,
                block_table=[seq.block_table],
                slots_mapping=slots_mapping,
                store=self.block_manager.store,
                query_lens=[end - start],
                context_lens=[end],
                cached_lens=[start]
            )
        )

        try:
            ids = self._create_tensor([token_ids])
            pos = self._create_tensor([list(range(start, end))])
            h = self.model(pos, ids)
            logits = self.model.compute_logits(h[:, -1:]).squeeze(1)
            return self._sampling_one(logits, seq)

        finally:
            set_context(None)

    def _run_decode_batch(self, seqs: list[Sequence]) -> list[int]:
        token_ids = [seq.last_token for seq in seqs]
        positions = [len(seq) - 1 for seq in seqs]

        slots_mapping = [
            seq.block_table[-1] * self.block_size + ((len(seq) - 1) % self.block_size)
            for seq in seqs
        ]

        set_context(
            ContextForward(
                is_prefill=False,
                block_table=[list(seq.block_table) for seq in seqs],
                slots_mapping=self._create_tensor(slots_mapping),
                store=self.block_manager.store,
                query_lens=[1] * len(seqs),
                context_lens=[len(seq) for seq in seqs]

            )
        )

        try:
            ids = self._create_tensor(token_ids).unsqueeze(-1)
            pos = self._create_tensor(positions).unsqueeze(-1)
            h = self.model(pos, ids)
            logits = self.model.compute_logits(h[:, -1:]).squeeze(1)

            tokens = [self._sampling_one(logits[i:i + 1], seq) for i, seq in enumerate(seqs)]
            return tokens

        finally:
            set_context(None)

    def run(self, prefills: list[Sequence], decodes: list[Sequence]):
        d_ids = self._run_decode_batch(decodes) if decodes else []
        p_ids = [self._run_prefill_one(seq) for seq in prefills] if prefills else []
        return p_ids, d_ids
