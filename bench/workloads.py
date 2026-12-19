"""One CPU-visible token clock for LumenTensor, profiling and comparison runs."""

import gc
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import torch

from .common import BLOCK, config_values, describe, mode_flags, summarize, token_ids


@dataclass
class Request:
    seq: object
    limit: int
    start: float
    group: str
    seen: int = 0
    first: float | None = None
    last: float | None = None

    def metrics(self):
        if self.seen != self.limit:
            raise RuntimeError(f"expected {self.limit} output tokens, got {self.seen}")
        return {
            "group": self.group,
            "output_tokens": self.seen,
            "ttft_ms": 1000 * (self.first - self.start),
            "e2e_ms": 1000 * (self.last - self.start),
            "tpot_ms": 1000 * (self.last - self.first) / (self.seen - 1) if self.seen > 1 else None,
        }


def measure(engine, initial, late=(), *, arrival_after=4, decode=False):
    """Each job is a pair of prebuilt token IDs and sampling parameters."""
    requests = []
    controller = getattr(engine, "async_decode", None)
    previous = controller.stats.copy() if controller else {}
    done = engine.scheduler.is_finished if hasattr(engine, "scheduler") else engine.is_finished

    def enqueue(jobs, group):
        for ids, params in jobs:
            submitted = perf_counter()
            seq = engine.add_request(ids, params)
            requests.append(Request(seq, params.max_tokens, submitted, group))

    decode_start = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    enqueue(initial, "initial")
    while not done():
        engine.step()
        now = perf_counter()
        for req in requests:
            count = req.seq.num_completion_tokens
            if count > req.seen:
                if not req.seen:
                    req.first = now
                req.last = now
                req.seen = count

        if decode and decode_start is None and all(r.seen for r in requests):
            if any(r.seen != 1 for r in requests):
                raise RuntimeError("decode timing requires a common first-token boundary")
            torch.cuda.synchronize()
            decode_start = perf_counter()
        if late and all(r.seen >= arrival_after for r in requests):
            enqueue(late, "late")
            late = ()

    torch.cuda.synchronize()
    stop = perf_counter()
    if late:
        raise RuntimeError("initial requests ended before mixed arrival")
    metrics = [r.metrics() for r in requests]
    tokens = [r.seq.token_ids[r.seq.num_prompt_tokens:] for r in requests]
    duration = stop - start
    total = sum(r.seen for r in requests)
    sample = {
        "wall_ms": 1000 * duration, "requests": metrics, "output_tokens": total,
        "request_s": len(requests) / duration, "output_token_s": total / duration,
        "output_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    if decode:
        seconds = stop - decode_start
        sample.update(decode_ms=seconds * 1000,
                      decode_step_ms=seconds * 1000 / (requests[0].limit - 1),
                      decode_output_token_s=(total - len(requests)) / seconds)
    if controller:
        sample["zos_counters"] = {k: v - previous[k] for k, v in controller.stats.items()}
    return sample


@contextmanager
def workload(args, suite, batch, length, mode):
    from lumentensor import LLM, Config, SamplingParams

    mixed = suite == "mixed"
    longest = max(length, args.long_prompt) if mixed else length
    required = longest + args.output_tokens
    capacity = batch * (2 if mixed else 1)
    pages = capacity * ((required + 16 + BLOCK - 1) // BLOCK) + 8
    cfg = Config(
        model_path=str(args.model), dtype=args.dtype, context_len=required + 16,
        max_num_seqs=capacity, max_num_batched_tokens=args.budget,
        kvcache_block_size=BLOCK, num_kvcache_blocks=pages, prefix_backend="none",
        mixed_prefill_decode=suite != "decode" and not args.no_mix, **mode_flags(mode),
    )
    if cfg.context_len < required:
        raise ValueError(f"need {required} positions, model supports {cfg.context_len}")
    sp = SamplingParams(max_tokens=args.output_tokens, ignore_eos=True, temperature=0)
    vocab = cfg.hf_config.vocab_size
    initial = [(token_ids(length, i, vocab), sp) for i in range(batch)]
    late = [(token_ids(args.long_prompt, i + batch, vocab), sp) for i in range(batch)] if mixed else []
    engine = LLM(cfg)

    def sample():
        return measure(engine, initial, late, arrival_after=args.arrival_after, decode=suite == "decode")

    try:
        for _ in range(args.warmup):
            sample()
        yield cfg, sample
    finally:
        engine.destroy()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def run(args, report):
    report.data["method"] = (
        "Fixed token IDs, greedy sampling, EOS ignored, prefix reuse off. "
        "Wall time excludes tokenization, engine startup and warmup. Request clocks start "
        "at submission, with token arrivals recorded on the CPU after step(). "
        "Decode excludes one initial token per request. Summary percentiles pool requests."
    )
    report.data["resolved_configs"] = []
    for batch, length in product(args.batches, args.prompt_lengths):
        expected = None
        for mode in args.modes:
            case = dict(suite=args.suite, mode=mode, batch=batch, prompt_tokens=length)
            print(f"Running {args.suite} mode={mode} batch={batch} prompt={length}", flush=True)
            with workload(args, args.suite, batch, length, mode) as (cfg, sample):
                report.data["resolved_configs"].append(config_values(cfg))
                samples = [sample() for _ in range(args.repeats)]
            row = summarize(case, samples)
            if expected is None:
                expected = samples[0]["output_sha256"]
            matched = all(s["output_sha256"] == expected for s in samples)
            row["summary"]["matches_first_mode"] = matched
            report.save(row)
            describe(row)
            if not matched:
                raise RuntimeError(f"greedy output changed across repeats or modes: {case}, see {args.out}")
