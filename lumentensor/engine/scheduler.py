import torch
from collections import deque

from .sequence import Sequence, SequenceStatus
from .block_manager import BlockManager


class Scheduler:
    def __init__(
            self,
            block_manager: BlockManager,
            *,
            max_num_seqs: int,
            max_num_batched_tokens: int,
            eos_token_id: int,
            mix_prefill_decode: bool = True

    ):
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.eos_token_id = eos_token_id
        self.mixed_prefill_decode = mix_prefill_decode

        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.block_size = self.block_manager.block_size

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], list[Sequence]]:
        if self.mixed_prefill_decode:
            return self._mixed_schedule()
        return self._schedule_prefill_first()

    def _room(self, prefills: list[Sequence], decodes: list[Sequence]) -> bool:
        return len(prefills) + len(decodes) < self.max_num_seqs

    def _mixed_schedule(self) -> tuple[list[Sequence], list[Sequence]]:
        prefills: list[Sequence] = []
        decodes: list[Sequence] = []
        used = self._schedule_decode(prefills, decodes, 0)

        if decodes:
            self._schedule_prefill_chunk(prefills, decodes, used)
            return prefills, decodes

        return self._schedule_prefill_first()

    def _schedule_decode(self, prefills: list[Sequence], decodes: list[Sequence], token_used: int) -> int:
        while self.running and self._room(prefills, decodes):
            if token_used + 1 > self.max_num_batched_tokens:
                break

            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self._preempt(self.running.pop())
                else:
                    self._preempt(seq)
                    break
            else:
                seq.is_prefill = False
                seq.num_scheduled_tokens = 1
                self.block_manager.may_append(seq)
                decodes.append(seq)
                token_used += seq.num_scheduled_tokens

        self.running.extendleft(reversed(decodes))
        return token_used

    def _preempt(self, seq: Sequence):
        if seq.status == SequenceStatus.FINISHED:
            return
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq, publish=False)
        self.waiting.appendleft(seq)

    def _schedule_prefill_chunk(self, prefills: list[Sequence], decodes: list[Sequence], token_used: int) -> int:
        if not self.waiting or not self._room(prefills, decodes):
            return token_used

        remain = self.max_num_batched_tokens - token_used
        if remain <= 0:
            return token_used

        seq = self.waiting[0]
        if not self._try_alloc(seq):
            return token_used

        need = seq.num_blocks - seq.num_cached_tokens
        if need <= 0:
            self._prefill_cached_full(seq)
            return token_used

        chunk = min(remain, need)
        seq.is_prefill = True
        seq.num_scheduled_tokens += chunk
        token_used += chunk
        prefills.append(seq)

        if chunk + seq.num_cached_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)

        return token_used

    def _prefill_cached_full(self, seq: Sequence):
        if not seq.block_table:
            if not self._try_alloc(seq):
                return

        seq.is_prefill = True
        seq.num_scheduled_tokens = 0
        seq.num_cached_tokens = seq.num_tokens - 1
        seq.status = SequenceStatus.RUNNING
        self.waiting.popleft()
        self.running.append(seq)

    def _try_alloc(self, seq: Sequence) -> bool:
        if seq.block_table:
            return True
        if not self.block_manager.can_allocate(seq):
            return False
        self.block_manager.allocate(seq)
        return True

    def _schedule_prefill_first(self) -> tuple[list[Sequence], list[Sequence]]:
        prefills: list[Sequence] = []
        decodes: list[Sequence] = []
        token_used: int = 0

        while self.waiting and self._room(prefills, decodes):
            remain = self.max_num_batched_tokens - token_used
            if remain <= 0:
                break

            seq = self.waiting[0]
            if not self._try_alloc(seq):
                break
            need = seq.num_tokens - seq.num_cached_tokens
            if need <= 0:
                self._prefill_cached_full(seq)
                continue

            if remain < need and prefills:
                break

            chunk = min(remain, need)
            seq.is_prefill = True
            seq.num_scheduled_tokens = chunk
            token_used += chunk
            prefills.append(seq)

            if chunk + seq.num_cached_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            else:
                break

        if prefills:
            return prefills, []

        decodes = self._schedule_decode(prefills, decodes, 0)
        return [], decodes

    def postprocess(self, seqs: list[Sequence], token_ids: torch.Tensor, *, is_prefill: bool) -> list[Sequence]:
        finished: list[Sequence] = []
        for seq, token_id in zip(seqs, token_ids):
            if seq.num_scheduled_tokens > 0:
                seq.num_cached_tokens += seq.num_scheduled_tokens
                self.block_manager.sync_prefix(seq)

            if is_prefill and seq.num_cached_tokens < seq.num_prompt_tokens:
                continue

            seq.append_token(token_id)
            hit_eos = (not seq.ignore_eos) and token_id == self.eos_token_id
            hit_len = seq.num_completion_tokens >= seq.max_tokens
            if hit_eos or hit_len:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq, publish=True)
                if seq in self.running:
                    self.running.remove(seq)
                finished.append(seq)
        return finished
