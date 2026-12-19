def slots_for_range(block_table: list[int], start: int, end: int, block_size: int) -> list[int]:
    n = end - start
    if n == 0:
        return []
    b = start // block_size
    off = start - b * block_size
    if off + n <= block_size:
        base = block_table[b] * block_size
        return list(range(base + off, base + off + n))
    slots: list[int] = []
    last = (end - 1) // block_size
    while b <= last:
        lo = start if b == start // block_size else b * block_size
        hi = end if b == last else (b + 1) * block_size
        base = block_table[b] * block_size
        slots.extend(range(base + lo - b * block_size, base + hi - b * block_size))
        b += 1
    return slots
