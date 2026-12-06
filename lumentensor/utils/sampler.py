import torch


class Sampler:
    def __call__(
            self,
            logits: torch.Tensor,
            temperature: float | None = None,
            top_k: int | None = None,
            top_p: int | None = None
    ) -> torch.Tensor:
        if temperature is None and top_k is None and top_p is None:
            return torch.argmax(logits, dim=-1)

        if temperature is not None and torch.all(temperature == 0):
            return torch.argmax(logits, dim=-1)

        logits = logits.float()
        if temperature is not None:
            temperature = torch.where(temperature <= 0, 1.0, temperature)
            logits = logits / temperature.unsqueeze(1)

        logits = _apply_top_k_top_p(logits, top_k, top_p)
        probs = torch.softmax(logits, dim=-1)

        return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _apply_top_k_top_p(
        logits: torch.Tensor,
        top_k: int | None = None,
        top_p: int | None = None
):
    if top_k is None and top_p is None:
        return logits

    vocab_size = logits.size(-1)
    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)

    if top_k is not None:
        sorted_logits = _apply_top_k(sorted_logits, top_k, vocab_size)
    if top_p is not None:
        sorted_logits = _apply_top_p(sorted_logits, top_p)

    return torch.empty_like(sorted_logits).scatter_(1, sorted_idx, sorted_logits)


def _apply_top_k(sorted_logits: torch.Tensor, top_k: int, vocab_size: int) -> torch.Tensor:
    k = torch.where(top_k <= 0, vocab_size, top_k)
    k = torch.clamp(k, max=vocab_size).to(dtype=torch.long)

    cutoff = sorted_logits.gather(1, (k - 1).unsqueeze(1))
    min_val = torch.finfo(sorted_logits.dtype).min
    return sorted_logits.masked_fill(sorted_logits < cutoff, min_val)


def _apply_top_p(sorted_logits: torch.Tensor, top_p: float) -> torch.Tensor:
    p = torch.where(top_p <= 0, 1.0, top_p)

    probs = sorted_logits.softmax(dim=-1)
    mask = probs.cumsum(dim=-1) > p.unsqueeze(1)

    mask[:, 0] = False
    min_val = torch.finfo(sorted_logits.dtype).min
    return sorted_logits.masked_fill(mask, min_val)
