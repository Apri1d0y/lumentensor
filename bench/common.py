"""Shared report format and measurement utilities. Compatible with Python 3.10."""

import hashlib
import json
import math
import platform
import statistics
import sys
from dataclasses import fields
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ("eager", "graph", "compile", "zos")
DTYPES = ("float16", "bfloat16")
BLOCK = 256


def mode_flags(mode):
    return {
        "enforce_eager": mode == "eager",
        "torch_compile": mode in {"compile", "zos"},
        "enable_zos": mode == "zos",
    }


def config_values(config):
    # Config is a slots dataclass. Exclude the large Transformers object.
    return {f.name: getattr(config, f.name) for f in fields(config) if f.name != "hf_config"}


def token_ids(length, row, vocab_size=150200):
    # Keep the synthetic token stream identical across engines and repeated runs.
    modulus = vocab_size - 200
    offset = 10007 + 97 * row
    return [100 + (offset + 7919 * i) % modulus for i in range(length)]


def source_hashes(root, *folders):
    return {
        str(file.relative_to(root)): hashlib.sha256(file.read_bytes()).hexdigest()
        for folder in folders
        for file in sorted((root / folder).rglob("*.py"))
    }


def distribution(values):
    ordered = sorted(values)
    if ordered:
        return {"p50": statistics.median(ordered), "p95": ordered[math.ceil(.95 * len(ordered)) - 1]}
    return None


def latency_summary(requests):
    return {
        key: distribution(item[key] for item in requests if item[key] is not None)
        for key in ("ttft_ms", "tpot_ms", "e2e_ms")
    }


def summarize(case, samples):
    requests = [request for sample in samples for request in sample["requests"]]
    metrics = ("wall_ms", "output_token_s", "request_s", "decode_step_ms", "decode_output_token_s")
    stats = {key: distribution(s[key] for s in samples if key in s) for key in metrics}
    stats.update(latency_summary(requests))
    stats["output_stable"] = len({s["output_sha256"] for s in samples}) == 1
    groups = {
        name: latency_summary([r for r in requests if r["group"] == name])
        for name in sorted({r["group"] for r in requests})
    }
    return {"case": case, "samples": samples, "groups": groups, "summary": stats}


def describe(row):
    info = row["case"]
    stats = row["summary"]
    rate = stats["decode_output_token_s"] or stats["output_token_s"]
    msg = f"{info['mode']:>7}  B={info['batch']:<3}  prompt={info['prompt_tokens']:<5}"
    if stats["decode_step_ms"]:
        msg += f"  decode {stats['decode_step_ms']['p50']:.3f} ms/step"
    msg += f"  {rate['p50']:9.1f} tok/s  TTFT {stats['ttft_ms']['p50']:.2f} ms"
    if stats["tpot_ms"]:
        msg += f"  TPOT {stats['tpot_ms']['p50']:.3f} ms"
    print(msg, flush=True)
    if "late" in row["groups"]:
        for name, group in row["groups"].items():
            print(f"         {name:<7}  TTFT {group['ttft_ms']['p50']:.2f} ms"
                  f"  TPOT {group['tpot_ms']['p50']:.3f} ms")


class Report:
    def __init__(self, args):
        import torch

        packages = {}
        for name in ("torch", "transformers", "flash-attn", "flashinfer-python", "triton", "vllm"):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        self.path = args.out
        self.data = {
            "schema_version": 1,
            "version": "lumentensor",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "command": sys.argv,
            "args": vars(args).copy(),
            "environment": {
                "python": platform.python_version(), "python_executable": sys.executable,
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(), "seed": 17,
            },
            "packages": packages,
            "source_sha256": source_hashes(ROOT, "lumentensor", "bench"),
            "cases": [],
        }

    def save(self, row=None):
        if row is not None:
            self.data["cases"].append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.data, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        self.path.write_text(text + "\n", encoding="utf-8")
