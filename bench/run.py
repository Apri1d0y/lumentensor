"""Run reproducible benchmarks on a local Qwen3 checkpoint."""

import argparse
import os
import sys
from importlib import import_module
from pathlib import Path

if not __package__:
    # Expose the package, not bench/kernels.py as the optional HF "kernels" dependency.
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [str(script_dir.parent), *(p for p in sys.path if Path(p).resolve() != script_dir)]

from bench.common import DTYPES, MODES, ROOT, Report
from bench.compare import CASES

SYSTEM = ("e2e", "decode", "mixed")
OPERATIONS = ("rmsnorm", "add_rmsnorm", "silu", "rope", "qk_norm_rope", "kv_write",
              "attention", "mlp", "lm_head", "sampler", "sampling", "inputs")
HELP = {
    "e2e": "Measure complete requests and time to first token",
    "decode": "Measure generation after all requests have produced their first token",
    "mixed": "Inject a second batch of long prompts during decode",
    "kernels": "Compare LumenTensor operators with PyTorch",
    "loading": "Measure checkpoint loading time and memory",
    "reference": "Check logits against Hugging Face Transformers",
    "compare": "Replay a common workload in LumenTensor or official vLLM",
    "profile": "Export a PyTorch CPU/CUDA trace",
}


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return int(value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="suite", required=True)
    for name, help_text in HELP.items():
        p = subs.add_parser(name, help=help_text, description=help_text,
                            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument("--model", type=Path, help="local Qwen3 directory ($MODEL)",
                       default=os.getenv("MODEL") or "~/huggingface/Qwen/Qwen3-0.6B")
        p.add_argument("--out", type=Path, help="JSON report path")
        if name != "reference":
            p.add_argument("--dtype", choices=DTYPES, default="float16")
        if name not in ("profile", "reference"):
            p.add_argument("--repeats", type=positive, default=3 if name == "compare" else 5)
        if name not in ("loading", "reference"):
            p.add_argument("--warmup", type=positive, default=3 if name == "kernels" else 2)
        if name in SYSTEM or name == "profile":
            p.add_argument("--budget", type=positive, default=512, help="max tokens per scheduler step")
            p.add_argument("--output-tokens", type=positive, default=32)
            p.add_argument("--long-prompt", type=positive, default=2048)
            p.add_argument("--arrival-after", type=positive, default=4)
            p.add_argument("--no-mix", action="store_true", help="prefer prefill over decode")
        if name in SYSTEM:
            p.add_argument("--batches", nargs="+", type=positive, default=[1, 8])
            p.add_argument("--prompt-lengths", nargs="+", type=positive, default=[128, 512])
            p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
        elif name == "profile":
            p.add_argument("--mode", choices=MODES, default="zos")
            p.add_argument("--workload", choices=SYSTEM, default="decode")
            p.add_argument("--batch", type=positive, default=8)
            p.add_argument("--prompt-length", type=positive, default=128)
        elif name == "reference":
            p.add_argument("--dtypes", nargs="+", choices=DTYPES, default=list(DTYPES))
            p.add_argument("--tokens", type=positive, default=16)
        elif name == "kernels":
            p.add_argument("--operations", nargs="+", choices=OPERATIONS, default=list(OPERATIONS))
            p.add_argument("--tokens", type=positive, nargs="+", default=[1, 8, 32])
            p.add_argument("--context-tokens", type=positive, default=256)
            p.add_argument("--iterations", type=positive, default=20)
        elif name == "compare":
            p.add_argument("--engine", choices=("lumentensor", "vllm"), default="lumentensor")
            p.add_argument("--source", type=Path, help="optional path to a LumenTensor checkout")
            p.add_argument("--mode", choices=MODES, default="zos")
            p.add_argument("--cases", choices=CASES, nargs="+",
                           default=[k for k in CASES if k != "prefix128"])
            p.add_argument("--max-seqs", type=positive, default=32)
            p.add_argument("--pages", type=positive, default=128, help="KV blocks (pressure uses 40)")
            p.add_argument("--prefix", choices=("hash", "none"), default="none")
            p.add_argument("--temperature", type=float, default=0.0)
            p.add_argument("--top-k", type=positive)
            p.add_argument("--top-p", type=float)

    args = parser.parse_args(argv)
    workload = getattr(args, "workload", args.suite)
    if workload == "decode":
        if args.output_tokens < 2:
            parser.error("decode requires --output-tokens >= 2")
        if args.budget < max(args.batches if args.suite == "decode" else [args.batch]):
            parser.error("decode requires --budget >= batch size")
    if workload == "mixed" and args.arrival_after >= args.output_tokens:
        parser.error("mixed requires --arrival-after < --output-tokens")
    filename = args.suite
    if args.suite == "compare":
        filename += "-" + args.engine
        if "prefix128" in args.cases and args.prefix != "hash":
            parser.error("prefix128 requires --prefix hash")
        if args.temperature < 0 or (args.top_p is not None and not 0 < args.top_p <= 1):
            parser.error("invalid temperature or top-p")
        if args.engine == "vllm" and args.mode != "zos":
            parser.error("official vLLM uses its own graph and asynchronous scheduling defaults")
        if args.engine == "lumentensor":
            args.source = (args.source or ROOT).expanduser().resolve()
            if not (args.source / "lumentensor" / "__init__.py").is_file():
                parser.error(f"cannot find lumentensor in {args.source}, check --source")
    args.model = args.model.expanduser().resolve()
    args.out = (args.out or ROOT / "bench" / "out" / (filename + ".json")).expanduser().resolve()
    if not args.model.is_dir():
        parser.error(f"model directory does not exist: {args.model}")
    return args


def main():
    args = parse_args()
    # A direct /path/to/venv/bin/python invocation should also find ninja and other helpers.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.getenv("PATH", "")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("These benchmarks require a CUDA GPU.")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(17)
    module = "workloads" if args.suite in SYSTEM else args.suite
    if module == "profile":
        module = "profiling"
    report = Report(args)
    import_module("bench." + module).run(args, report)
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
