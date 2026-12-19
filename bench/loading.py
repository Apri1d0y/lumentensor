"""Measure the same model load path as LLM, without tokenizer or KV setup."""

import gc
import resource
import statistics
from time import perf_counter

import torch

from .common import config_values


def run(args, report):
    from lumentensor import Config
    from lumentensor.engine.executor import ModelExecutor

    cfg = Config(model_path=str(args.model), dtype=args.dtype)
    report.data["config"] = config_values(cfg)
    report.data["method"] = (
        "Model construction, weights and device transfer only. Same process across repeats. "
        "Filesystem caches may be warm. RSS is the process high-water mark in KiB."
    )
    # Bypass __init__ so there is only one call to _load_model per repeat.
    loader = ModelExecutor.__new__(ModelExecutor)
    loader.config = cfg
    loader.device = torch.device(cfg.device)
    loader.dtype = getattr(torch, args.dtype)
    for i in range(args.repeats):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        model = loader._load_model()
        torch.cuda.synchronize()
        ms = 1e3 * (perf_counter() - start)
        report.data["cases"].append({
            "elapsed_ms": ms, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "parameter_bytes": sum(p.nbytes for p in model.parameters()),
        })
        del model
        median = statistics.median(row["elapsed_ms"] for row in report.data["cases"])
        report.data["median_ms"] = median
        report.save()
        print(f"Load {i + 1}/{args.repeats}  {ms:.2f} ms  median {median:.2f} ms", flush=True)
