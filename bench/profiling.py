"""Diagnostic pass using the same warmed workload as the system benchmarks."""

import torch

from .common import config_values
from .workloads import workload


def run(args, report):
    prof = torch.profiler
    trace = args.out.with_suffix(".trace.json")
    with workload(args, args.workload, args.batch, args.prompt_length, args.mode) as (cfg, sample):
        with prof.profile(
            activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as recording:
            with prof.record_function(f"bench.{args.workload}.{args.mode}"):
                measured = sample()
        trace.parent.mkdir(parents=True, exist_ok=True)
        recording.export_chrome_trace(str(trace))
        ops = recording.key_averages()
        report.data.update(
            config=config_values(cfg),
            trace=str(trace),
            timing="Profiled pass with tracing overhead. Use workload runs for performance.",
            operators=[dict(name=op.key, calls=op.count, cpu_self_us=op.self_cpu_time_total,
                            cuda_self_us=op.self_device_time_total) for op in ops],
        )
        report.save(measured)
        print(ops.table(sort_by="self_device_time_total", row_limit=20))
        print(f"Trace: {trace}")
