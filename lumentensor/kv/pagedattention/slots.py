import torch


def slots_tensor(block_table: list[int], cached_len: int, write_end: int, block_size: int, *, device: torch.device):
    if cached_len > write_end:
        raise ValueError("cached_len must be smaller than write_end!")
    slots = [
        block_table[pos // block_size] * block_size + (pos % block_size) for pos in range(cached_len, write_end)
    ]

    return torch.tensor(slots, device=device, dtype=torch.long)
