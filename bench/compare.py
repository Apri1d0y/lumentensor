"""Run matched workloads in LumenTensor and official vLLM."""

# (initial batch, input length, output length). Mixed arrivals and prefix priming
# are specified separately because their second batches have different lengths.
CASES = {
    **{f"decode{bs}": (bs, 128, 128) for bs in (1, 8, 17, 32, 64, 128, 256)},
    **{f"prompt{length}": (1, length, 16) for length in (32, 512, 1024, 2048)},
    "decode8long": (8, 2048, 128),
    "prefill8": (8, 2048, 16),
    "mixed8": (8, 128, 128),
    "pressure": (8, 1024, 320),
    "prefix128": (1, 1152, 16),
}


class Local:
    """Collect scheduler counters without changing the engine's scheduling policy."""

    def __init__(self, args, pages):
        import sys
        from .common import BLOCK, mode_flags

        sys.path.insert(0, str(args.source))
        from lumentensor import Config, LLM, SamplingParams

        config = Config(
            model_path=str(args.model), dtype=args.dtype, context_len=4096, max_num_seqs=args.max_seqs,
            max_num_batched_tokens=512, kvcache_block_size=BLOCK, num_kvcache_blocks=pages,
            prefix_backend=args.prefix, gpu_memory_utilization=0.85, **mode_flags(args.mode),
        )
        self.engine = LLM(config)
        self.params = SamplingParams
        self.async_decode = self.engine.async_decode
        self.add_request = self.engine.add_request
        self.is_finished = self.engine.scheduler.is_finished
        self.preemptions = 0
        self.cached = 0
        self.original = self.engine.scheduler.preempt

        def preempt(seq):
            self.preemptions += 1
            self.original(seq)

        self.engine.scheduler.preempt = preempt

    def step(self):
        self.engine.step()
        self.cached = max(self.cached, self.engine.last_num_cached_tokens)

    def close(self):
        self.engine.scheduler.preempt = self.original
        self.engine.destroy()


class Official:
    """Adapter for the optional vLLM offline engine. Run it in its own process."""

    def __init__(self, args, pages):
        from itertools import count
        from vllm import LLM, SamplingParams
        from .common import BLOCK

        self.llm = LLM(
            model=str(args.model), tensor_parallel_size=1, dtype=args.dtype,
            max_num_seqs=args.max_seqs, max_model_len=4096, max_num_batched_tokens=512,
            block_size=BLOCK, num_gpu_blocks_override=pages, gpu_memory_utilization=0.85,
            enable_prefix_caching=args.prefix == "hash", enable_chunked_prefill=True,
            enforce_eager=False, async_scheduling=True, max_cudagraph_capture_size=args.max_seqs,
            skip_tokenizer_init=True, disable_log_stats=True, seed=17,
        )
        self.engine = self.llm.llm_engine
        self.params = SamplingParams
        self.ids = count()
        self.seqs = {}
        self.cached = 0
        self.preemptions = None

    def add_request(self, ids, params):
        from types import SimpleNamespace

        key = str(next(self.ids))
        seq = SimpleNamespace(num_prompt_tokens=0, token_ids=[], num_completion_tokens=0)
        self.seqs[key] = seq
        self.engine.add_request(key, {"prompt_token_ids": ids}, params)
        return seq

    def is_finished(self):
        return not self.engine.has_unfinished_requests()

    def step(self):
        for result in self.engine.step():
            seq = self.seqs[result.request_id]
            seq.token_ids = list(result.outputs[0].token_ids)
            seq.num_completion_tokens = len(seq.token_ids)
            self.cached = max(self.cached, result.num_cached_tokens or 0)
            if result.finished:
                del self.seqs[result.request_id]

    def close(self):
        self.engine.engine_core.shutdown()


def replay(args, name, backend):
    from .common import token_ids
    from .workloads import measure

    options = dict(temperature=args.temperature, ignore_eos=True)
    if args.top_k is not None:
        options["top_k"] = args.top_k
    if args.top_p is not None:
        options["top_p"] = args.top_p
    if args.engine == "vllm":
        options["detokenize"] = False

    def job(row, length, count):
        return token_ids(length, row), backend.params(max_tokens=count, **options)

    batch, length, count = CASES[name]
    if name == "prefix128":
        backend.add_request(*job(0, 1024, 2))
        while not backend.is_finished():
            backend.step()
    initial = [job(i, length, count) for i in range(batch)]
    late = [job(i, 2048, 64) for i in range(batch, batch * 2)] if name == "mixed8" else []
    previous = backend.preemptions
    backend.cached = 0
    sample = measure(backend, initial, late)
    sample["max_cached_tokens_observed"] = backend.cached
    sample["preemptions"] = backend.preemptions - previous if previous is not None else None
    for key in ("ttft_ms", "tpot_ms"):
        sample[key] = [r[key] for r in sample["requests"]]
    return sample


def run(args, report):
    import gc
    from importlib.util import find_spec
    import torch
    from .common import BLOCK, ROOT, mode_flags, source_hashes, summarize

    if args.engine == "vllm" and find_spec("vllm") is None:
        raise SystemExit("Run --engine vllm with a Python environment containing official vLLM.")
    report.data["version"] = args.engine
    report.data["source_sha256"] = source_hashes(ROOT, "bench")
    if args.engine == "lumentensor":
        report.data["source_sha256"].update(source_hashes(args.source, "lumentensor"))
    report.data["config"] = dict(
        dtype=args.dtype, kv_dtype=args.dtype, max_model_len=4096, max_num_seqs=args.max_seqs,
        max_num_batched_tokens=512, block_size=BLOCK, prefix_cache=args.prefix == "hash",
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
        ignore_eos=True, tp=1, **mode_flags(args.mode),
    )
    report.data["method"] = (
        "Whole requests including prefill. Identical token IDs and arrival rule across engines. "
        "Mixed8 adds 8 long prompts after four outputs per initial request. "
        "Prefix128 primes 1024 tokens outside the clock. Pressure uses 40 KV pages."
    )
    backend = None
    active = None
    try:
        for name in args.cases:
            pages = 40 if name == "pressure" else args.pages
            if pages != active:
                if backend is not None:
                    backend.close()
                    backend = None
                    gc.collect()
                    torch.cuda.empty_cache()
                backend = (Official if args.engine == "vllm" else Local)(args, pages)
                active = pages
            for _ in range(args.warmup):
                replay(args, name, backend)
            samples = [replay(args, name, backend) for _ in range(args.repeats)]
            row = summarize({"name": name, "mode": args.mode, "engine": args.engine}, samples)
            stats = row["summary"]
            row.update(name=name, workload=[*CASES[name], name == "mixed8", pages],
                       median_ms=stats["wall_ms"]["p50"], output_token_s=stats["output_token_s"]["p50"],
                       ttft_p50_ms=stats["ttft_ms"]["p50"], tpot_p50_ms=stats["tpot_ms"]["p50"])
            report.save(row)
            print(f"[compare] {args.engine} {name}  {row['output_token_s']:.1f} tok/s"
                  f"  TTFT {row['ttft_p50_ms']:.2f} ms  TPOT {row['tpot_p50_ms']:.3f} ms", flush=True)
    finally:
        if backend is not None:
            backend.close()
